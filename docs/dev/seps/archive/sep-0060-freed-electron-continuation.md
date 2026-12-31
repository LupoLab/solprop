# SEP 60 — Continuing the freed-electron current after the atomic window

| | |
|---|---|
| **SEP** | 60 |
| **Title** | Continuing the freed-electron current after the atomic window |
| **Author** | John Travers |
| **Drafting agent** | Fable 5.2 (2026-12-15) |
| **Status** | Final |
| **Review status** | Reviewed |
| **Reviewers** | Opus 5.5 (AI); John Travers (human) |
| **Type** | Change |
| **Created** | 2026-12-15 |
| **Resolution** | Accepted 2026-12-15 by John Travers in pull request [#1026](https://github.com/LupoLab/solprop/pull/1026), after the AI review and his own review recorded in Part III. |
| **Requires** | [SEP 20](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0020-hacc-helium-tdse.md) (the coupled-channel provider route, the atomic window and its check L5); [SEP 26](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0026-edge-free-tdse-source.md) (the held, edge-free gated source); [SEP 12](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0012-tdse-nonlinear-response.md) (the single-active-electron response and its completed current); [SEP 56](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0056-argon-tdcis-target.md) (the argon target and the Kerr complement) |
| **Supersedes** | — |
| **Superseded-by** | — |
| **Implementation** | Fable 5.2 (AI) for John Travers, on `feature/sep-0060-freed-electron-continuation`, which starts from the branch of SEP 56's pull request [#986](https://github.com/LupoLab/solprop/pull/986); started 2026-12-15. Phases 1 to 3 in pull request [#1029](https://github.com/LupoLab/solprop/pull/1029), merged 2026-12-24 into the branch of pull request #986, with which they reach `main`. Final 2026-12-24 |
| **Manual pages** | [TDSE response](../../../guide/media/tdse.md#continuing-the-freed-electron-current) (the term, its assumptions, diagnostics and limits), [Resuming](../../../guide/results/resuming.md) (identities), [Output](../../../guide/results/output.md) (the record and the new arrays), [Ionisation](../../../primer/ionisation.md) (the primer) |

## Part I — Proposal

### 1. Abstract

With an atomic window the TDSE response drives the atom over part of the optical lattice
and holds its nonlinear current constant afterwards (SEP 26). The electrons that the
pulse has freed are then no longer accelerated by the field that follows the window, so
the trailing part of the pulse sees no plasma. For an 800 nm pulse in argon the source
of one evaluation therefore depends on the window: on axis, between a 60 fs and an 80 fs
window, it differs by 7.4% over the band (section 2). This SEP adds one term to the
gated source: after the window, the current of the escaped electrons goes on being
driven by the field, with the escaped norm that the atomic provider reports at the
window's end as its coefficient. The term is zero when no electron has escaped, needs
no atomic step, and is opt-in until it is qualified. Success is judged in three ways,
each with its tolerance fixed here: against a reference window that covers the whole
of a short pulse, the source of the default window agrees within the tolerances SEP 20
set for its window check (1% over the active band, 2% in the ultraviolet), and that
of a 40 fs window within 1.5% and 3%; sources from two windows of stored fields agree
within the first pair; and propagated spectra depend on the window no more than they
do today.

### 2. Motivation and scope

**The use.** Argon and helium propagations with the TDSE response, driven near 800 nm
at intensities where a fraction of 10⁻⁴ to 10⁻² of the atoms ionise. The pump itself
lies in the near infrared. The plasma that the leading part of the pulse makes acts on
the trailing part: it shifts it to the blue and defocuses it. A window that ends before
the pulse does removes that action from the part it leaves out.

**The helium record.** SEP 20's window check, L5, compares the source of one plane from
a 60 fs window with that from a 100 fs one, with tolerances of 1% over the active band
and 2% over 90 to 200 nm. It failed over the band. SEP 26 removed the artificial
switch-off at the window's end and reduced the difference from 4.6% to 1.23% of the
band, 3.34% above 900 nm and 0.405% at 90 to 200 nm (its Phase 3 report), which still
fails; the 60 fs default was kept with a recorded exception, and the guide advises a 100
fs window where the near infrared matters. SEP 26 named what remains (its section 4.1):
the current's "variation after the window is dropped, which is the window's
finite-memory error; this SEP does not remove it".

**The argon measurement.** For SEP 56's check 10, the sensitivity of a propagated
result to the atomic window, one argon propagation was repeated with windows of 40, 60
and 80 fs. The drafting agent compared the sources of the first evaluation of the
three runs, which start from the same field: an 800 nm pulse at the entrance of a
capillary segment, on six radial nodes, with $7\times10^{-4}$ of the on-axis atoms
ionised. The basis is that of SEP 56's first runs (particle $l\le14$, gauge radius
20 bohr), not the provider's argon preset. The measure is L5's: on the on-axis row,
the relative norm of the difference between two windows' edge-free sources in a band.
L5's ultraviolet band, 90 to 200 nm, is cut at 125 nm, where this grid ends. The share
of the on-axis field's energy that lies after the window's last sample is 7.6%, 6.2%
and 5.5% for the three windows.

Under the hold, as the source is today:

| Windows | 125–200 nm | 200–400 nm | 400–900 nm | 900–4000 nm | 125–4000 nm |
|---|---|---|---|---|---|
| 40 fs against 60 fs | 2.02% | 0.13% | 13.4% | 27.2% | 8.1% |
| 40 fs against 80 fs | 2.61% | 0.16% | 22.6% | 24.6% | 10.9% |
| 60 fs against 80 fs | 1.70% | 0.11% | 14.3% | 19.8% | 7.4% |

The difference is in the infrared and does not fall as the windows lengthen. Over all
six nodes it is 6.9%, 9.4% and 6.3% of the band. Removing the model's instantaneous
cubic response from both windows leaves it unchanged (over all nodes, 60 fs against
80 fs in 650 to 950 nm: 16.0% becomes 16.1%), so it is not the Kerr share.

With the term of this proposal on both windows:

| Windows | 125–200 nm | 200–400 nm | 400–900 nm | 900–4000 nm | 125–4000 nm |
|---|---|---|---|---|---|
| 40 fs against 60 fs | 2.02% | 0.11% | 0.66% | 1.71% | 0.91% |
| 40 fs against 80 fs | 2.61% | 0.15% | 1.24% | 2.56% | 1.27% |
| 60 fs against 80 fs | 1.70% | 0.10% | 0.84% | 1.73% | 0.84% |

Over all nodes the band figures are 0.84%, 1.13% and 0.76%. The coefficient is the
norm beyond the provider's closure sphere (section 4.4), with nothing fitted. It was
read by repeating the three atomic calls on the stored drives with the same basis; the
repeats reproduce the stored currents to $7\times10^{-8}$ of their peak. The term is
not small: over all nodes, for the 80 fs window, it is 35% of the held source in 650
to 950 nm and 12.5% over the band. Against L5's tolerances the 60 fs window now agrees
with the 80 fs one. The 40 fs window does not: 1.27% over the band, and 2.02% and
2.61% in the ultraviolet, which the term does not touch.

What this does not show:

- It is one plane and one field, on a basis that is not the preset's, and nothing is
  propagated.
- The windows are shown to agree, not to be right. The longest, 80 fs, ends before the
  field does. The escaped norm is the same at the three windows' ends (section 4.4),
  so beyond 80 fs the three continued sources are nearly the same by construction.
  The comparison tests the term only over the stretch between two windows' ends.
- The margin is small. The coefficient that best reproduces the longer window is 4 to
  6% above the norm used (section 4.4). On a term that is 12.5% of the band's source
  that is 0.5 to 0.75% of the band, most of the 0.76% that remains.
- The fields belong to an unpublished study and are not in the repository.

Phase 2 therefore measures the term against a reference that covers its field, on
fields anyone can make, with the provider's preset (section 7.3).

**In scope.**

- One additive term of the gated source, for every model with an atomic window
  (haCC helium, argon TDCIS and the single-active-electron model), under every Kerr
  policy that admits a window for that model.
- The escaped norm as a quantity the provider binding returns, and its record.
- Diagnostics that say when the term's assumptions do not hold.
- The default: the term is on for each model whose criteria of section 7 pass (Q2).

**Out of scope.**

- Ionisation after the window. The atom is not marched there, so electrons the
  trailing field would free are still missing. Diagnostics report how strong the
  field after the window is and whether the escaped norm had settled (section 4.5).
- The memory of the bound electrons after the window: the ringing of the model's
  lines, which the measurement above shows at 125 to 150 nm. The term does not change
  it.
- The Kerr response outside the window. `optmat_complement` and `optmat_cubic` give
  the whole field optmat's Kerr term; `tdse_native` gives the field outside the window
  none. Neither changes.
- Collisions and recombination.
- The rate-model plasma routes and the default window duration.

### 3. Context

**Today.** The guide describes the window and the held source
([the atomic window](../../../guide/media/tdse.md#the-atomic-window),
[the edge-free gated source](../../../guide/media/tdse.md#the-edge-free-gated-source))
and lists the loss under its limitations: "The current after the window is lost."
The modules are:

- `solprop.nonlinear.tdse`: `TDSEAtomicWindow`, whose gate multiplies both the drive
  and the source, and `TDSEDriveBand`;
- `solprop.translate.tdse`: the resolved window, its gate $g$ and the analytic $g'$ in
  the descriptor;
- `solprop.backends.tdse_source`: the host assembly both backends call. It forms the
  gated current and the edge array (`atomic_sources`, `atomic_edge_source`) and
  projects them with the division by $i\omega$ (`project_atomic_sources`);
- `solprop.driver.tdse` and `solprop.driver._pyroraptor`: the result record of one
  evaluation and the provider binding.

**Earlier decisions.** SEP 26 considered "an explicit drift current" and rejected it
(its section 10), because for a collisionless model a steady drift "gives nothing that
the hold does not already give at $\omega\neq0$". That holds, and this SEP keeps the
hold. What it adds is not steady: it is the acceleration of the same electrons by the
field after the window. SEP 26 also rejected a longer default window and fitting a
steady part; section 10 returns to both. `admit_tdse` refuses a rate-model plasma
beside a TDSE response (SEP 26 section 4.7), so that every electron is counted once.
That rule stays: the term's coefficient is the atom's own escaped norm, not a rate
model's.

**Issues.** Found by a search of the open issues on 2026-12-15:

- [#246](https://github.com/LupoLab/solprop/issues/246), qualifying the TDSE
  response. Its first item is "a converged physical time window". This SEP answers
  the part of it that freed electrons cause, and reports there.
- [#247](https://github.com/LupoLab/solprop/issues/247), the cost of a TDSE run. The
  atomic cost is proportional to the window. If a shorter window passes the checks of
  section 7 with the term, the saving belongs there; no default duration changes in
  this SEP.
- [#972](https://github.com/LupoLab/solprop/issues/972), SEP 56. Its Phase 4 reruns
  the window comparison; Q5 below says how the two proposals are ordered.

No open issue must be resolved first.

### 4. Theory

The transforms use solprop's internal FFT convention,
$\tilde f(\omega)=\int f(t)e^{-i\omega t}\,dt$ ([conventions.md](../../conventions.md) §2),
in which $\mathcal F[f']=i\omega\mathcal F[f]$, as SEP 26 does. Quantities are SI.

#### 4.1 What the held source keeps

At a radial node let $E_d(t)$ be the field that the atom may see: the nodal field
after the drive band, on the whole lattice. With a window of gate $g$ (a Planck gate,
one on its plateau, zero outside the window) the atom is driven by $gE_d$ and returns
its total current per atom $J(t)$, in C m/s, on the window's samples. The remainder
$S$ is $J$ less its first order, and less its third order for a cubic replacement. The
edge-free source of SEP 26 is, for $\omega>0$,

$$
\hat S_{\rm ef}(\omega)=\frac{\mathcal F[g\,S'](\omega)}{i\omega}
=\mathcal F[gS](\omega)-\frac{\mathcal F[g'S](\omega)}{i\omega}.
$$

It is the transform of a current whose rate of change is $gS'$: every variation inside
the window is kept with weight $g$, and after the window the current is constant.

#### 4.2 The current of the escaped electrons

Take one electron of charge $-e$ and mass $m_e$ in the ionic potential $V$ and the
field $F(t)$ along the polarisation axis, $H=p^2/2m_e+V+e\,zF$ in the length gauge.
The Heisenberg equation for its velocity along the axis is

$$
m_e\frac{d}{dt}\langle v\rangle=-e\,F(t)\,\langle 1\rangle-\langle\partial_zV\rangle ,
$$

Ehrenfest's theorem [1]. Apply it to the part of the wavefunction beyond a sphere of
radius $R_c$ that encloses the ion's orbitals. The identity then has a surface term, the
momentum carried through the sphere by the probability that crosses it. With $n(t)$ the
norm beyond $R_c$ (the *escaped norm*: the expected number of electrons beyond the
sphere per atom, which for models in which at most one electron leaves the ion is the
probability that it has) and $J_{\rm out}=-e\langle v\rangle_{\rm out}$ the current of
that part,

$$
\frac{dJ_{\rm out}}{dt}=\Phi(t)+\frac{e^2}{m_e}\,n(t)\,F(t)
+\frac{e}{m_e}\langle\partial_zV\rangle_{\rm out},
$$

where $\Phi$ is the surface term. The second term is the acceleration of free charges
by the field, the current of Brunel [2] and of the plasma term of Geissler et al. [3]
(the primer's $J_{\rm free}$, [ionisation](../../../primer/ionisation.md)). The last
term, the pull of the ion on electrons that have left it, falls as $R_c^{-2}$.

A coupled-channel provider with a mixed gauge [4] forms its total current in this way:
the current inside $R_c$ from the wavefunction, and the current beyond it from the
equation above without the last term (the escaped-electron closure, SEP 20 and SEP 56
section 4). The norm $n(t)$ is therefore a quantity the provider already holds at
every sample, and inside the window the rate of the returned current already contains
$(e^2/m_e)\,n(t)\,g(t)E_d(t)$.

The single-active-electron provider completes its current in the same way, with the
box radius $R_0$ as the sphere (SEP 12 section 4.2):
$\dot j_{\rm tot}=-(e/m_e)F_{\rm in}+(e^2/m_e)\,E\,N_0$, in which the force inside
the box is exact and the probability outside it, $N_0-N_{\rm in}(t)$, is accelerated
by the field alone. Its escaped norm is $n=N_0-N_{\rm in}$, and everything below
applies to it with $R_c$ read as $R_0$. Its empirical scale is the remainder scale,
which the term carries once as the current does.

#### 4.3 The continuation

After the window's last sample, $t_w$, the atom is not marched. Three assumptions
give the current of its escaped electrons there:

- **A1, no further escape or return.** $n(t)=n(t_w)$ and $\Phi=0$ for $t>t_w$.
- **A2, free motion.** The ion's pull on the escaped electrons stays neglected, as
  in the provider's closure.
- **A3, the rest is the policy's.** The bound electrons' response after the window is
  what the Kerr policy gives the field there, and the first order is the linear index
  everywhere. Nothing is added for them.

Under A1 and A2 the rate of the escaped current after the window is
$(e^2/m_e)\,n(t_w)\,E_d(t)$. Write $\bar n(t)$ for $n(t)$ inside the window and
$n(t_w)$ after it. The complete rate of the escaped electrons is
$(e^2/m_e)\,\bar n\,E_d$. The window keeps it with weight $g$ on a drive $gE_d$, that
is with weight $g^2$, because the gate multiplies both the drive and the source. The
missing weight is $1-g^2$. Let $g_L$ be the gate of a response on the whole lattice:
the grid's fine temporal collar, which every descriptor records. Section 5 requires
the window to lie inside its plateau, so $g_L=1$ wherever $g>0$. The continuation is:

$$
\boxed{\;\hat S_{\rm c}(\omega)=\hat S_{\rm ef}(\omega)
+\frac{e^2}{m_e}\,\frac{\mathcal F[\,c\,\bar n\,E_d\,](\omega)}{i\omega},\qquad
c(t)=g_L(t)\,\bigl(1-g(t)^2\bigr)\,\Theta(t-t_m)\;}
$$

with $t_m$ any time on the window's plateau. The step $\Theta$ removes the leading
side, where $1-g^2$ is not zero but the atom is in its ground state and $n=0$. On
the plateau $c=0$; through the trailing taper it rises as $g$ falls, so the escaped
electrons' rate keeps its full weight there; after the window $c=g_L$, so the
lattice's own collar ends the term and the current is then held, as SEP 26 holds
every current on the lattice. The macroscopic term carries the density and the
remainder scale once, exactly as the current does.

The field in the term is $E_d$, the field after the drive band, and not the whole
field. Inside the window the escaped electrons are driven by $gE_d$; only the same
field in the term makes the two weights add to one through the taper. With the whole
field, a run with a drive band would depend on its window even for free charges.

Properties that follow, each a test of section 7.1:

- **P1.** If $n\equiv0$ the source is $\hat S_{\rm ef}$, exactly.
- **P2.** For an atom whose only response is the escaped current of a norm that is
  constant after a time inside the plateau, $S'=(e^2/m_e)\,n_0\,\Theta(t-t_0)\,gE_d$,
  the source is $(e^2/m_e)\,n_0\,\mathcal F[g_L\,\Theta(t-t_0)E_d]/(i\omega)$ for
  every window whose plateau contains $t_0$: it does not depend on the window, and it
  is the source the same atom gives without a window. A numerical check by the
  drafting agent, with windows of 40, 60 and 80 fs on an 8192-sample lattice and a
  norm that settles during the pulse, gave agreement with the whole-lattice source to
  $10^{-6}$, $10^{-9}$ and $10^{-12}$ of its norm, limited by how constant the norm
  is at the window's end; under the hold alone the same sources differ from it by 30
  to 47%. When the norm is still rising in the trailing taper the property fails in
  proportion: that is A1.
- **P3.** The term is linear in $\bar n$ and in $E_d$.
- **P4.** The term is the current of free charges with no restoring force. For a
  field $E_0\cos\omega_0t$ after the window and a constant norm its current is
  $(e^2/m_e)\,n\,E_0\sin\omega_0t/\omega_0$, a quarter cycle behind the field: the
  polarisation it stands for is $-\varepsilon_0(\omega_p^2/\omega_0^2)E$ with
  $\omega_p^2=\rho\,n\,e^2/(\varepsilon_0m_e)$, the plasma susceptibility of the
  primer, with no gain or loss at the fundamental.

#### 4.4 The coefficient

Three definitions of the coefficient were compared on the argon measurement of
section 2. The figures are the on-axis coefficient at the ends of the 40, 60 and 80 fs
windows, and the difference over 125 to 4000 nm, over all nodes, for the three pairs
of windows in the order of the tables there.

- **The norm beyond the closure sphere at the window's last sample (recommended).**
  It is the coefficient of the same term inside the window (section 4.2), so the
  continuation continues the provider's own current and fits nothing.
  $7.19$, $7.20$ and $7.24\times10^{-4}$: steady once the pulse's peak has passed.
  Differences 0.84%, 1.13% and 0.76%. The sphere's radius was 16 bohr on this basis.
- **The norm beyond the box radius**, 80 bohr here, which the provider's full output
  reports today. It lags, because electrons take femtoseconds to reach the box's
  edge: $6.13$, $6.39$ and $6.43\times10^{-4}$. Differences 1.59%, 2.13% and 1.24%.
- **A fit** of the remainder over the last 10 fs of the plateau to a constant plus a
  coefficient times $\int E\,dt$. $7.3$ and $7.1\times10^{-4}$ for the 40 and 60 fs
  windows, and 6.8 to $7.8\times10^{-4}$ as the span goes from 6 to 15 fs; on the
  40 fs window a 15 fs span reaches the ionising part of the pulse and the fit fails.
  The fit was tested in a different comparison: the term was added to the shorter
  window only, from its end to the longer window's end, and the longer window's held
  source was the reference. There it gave 0.85%, 1.15% and 0.84%.

In that second comparison the coefficient that reproduces the longer window best is
7.5 to $7.7\times10^{-4}$, 4 to 6% above the norm beyond the closure sphere. What
accounts for the gap is not established; section 4.5 gives the candidates, and the
reference check of section 7.3 measures it.

The first definition needs the provider to return a norm it already computes. The
closure sphere lies at the largest element edge below the gauge radius (the guide's
[argon section](../../../guide/media/tdse.md)), so it moves with the basis and the
figures above do not carry over to another one; Phase 2 measures them on the
provider's presets for argon and helium (Q1).

The single-active-electron model has one sphere, its box, so its coefficient is the
norm beyond the box radius. The second definition above is the nearest measurement
of what that costs: the lag of a large sphere left 1.2 to 2.1% where the closure
sphere left 0.8 to 1.1%. Its box is several nanometres wide, so the lag may be
larger; section 7.3 measures it.

#### 4.5 What the term leaves out

- **Ionisation by the field after the window (A1).** The largest omission when the
  window ends inside the pulse. The norm at $t_w$ cannot show it, because the drive
  has been tapered to zero there. The diagnostic is the field itself: $D_2$, the
  largest $|E_d|$ after the plateau's end over the largest inside the plateau, and
  $D_3$, the share of $\int E_d^2\,dt$ that lies after $t_w$.
- **Electrons on their way out (A1).** Electrons already free at $t_w$ that have not
  reached $R_c$, or the box radius for the single-active-electron model, where the
  sphere is far larger and this may be the main omission. The diagnostic is
  $D_1=[n(t_w)-n(o_+)]/n(t_w)$, the growth of the norm through the trailing taper, $o_+$
  being the plateau's end.
- **Loosely bound electrons.** Population left in high Rydberg states by the pulse
  [5] responds to an infrared field almost as free charge does, and lies partly
  inside and partly outside $R_c$. The part inside is not counted.
- **Return (A1).** Electrons that recross $R_c$ after the window.
- **The ion's pull (A2).** On an electron just beyond a 16 bohr sphere it is
  $3.9\times10^{-3}$ atomic units, comparable with a trailing field at a few per
  cent of a peak intensity of $10^{14}$ W/cm² (about $10^{-2}$ atomic units). It falls as
  the electron recedes and varies slowly, so its weight at optical frequencies is
  smaller than that comparison suggests, but this SEP does not bound it. The
  provider's own estimate of what its closure neglects, which the guide puts at about
  a tenth of the peak current on the strongest row of the first argon runs, is
  recorded at $t_w$ beside the term.
- **Bound memory (A3).** The ringing of the model's lines after the window.

Each is part of what the held source already drops; the term removes the largest
part and leaves these. Their sum is what the reference check of section 7.3 measures.

#### 4.6 The discrete definition and rounding

The term uses the lattice, the transform, the crop to the active bins and the
division by $i\omega$ of the edge term (SEP 26 section 4.4): the array
$\rho\,s\,(e^2/m_e)\,c\,\bar n\,E_d$ on the fine lattice, shape `(n_nodes, 1, n_to)`,
is projected and transformed as the edge array is, multiplied by the same
$1/(i\omega)$ and added. $c$ is formed from the two analytic gates on the lattice
times and is never differentiated.

- **Rounding.** The budget of SEP 26 section 4.5 gains one operand of the same form
  as the edge transform's, and the floor and the per-band diagnostics include it.
- **Alias.** SEP 26's certificate tests the identity of a gate with its own
  derivative. The term has no derivative, so that certificate says nothing about it.
  Its discrete error is the alias of the product $c\,\bar n\,E_d$: the tapers of $g^2$
  and $g_L$, the field's bandwidth, and the kink of $\bar n$ at $t_w$, where its slope
  drops to zero. Phase 1 defines the term's own diagnostic: the term's spectrum on the
  active bins from the fine lattice against the same from a lattice refined twofold,
  with the field resampled by zero-padding its spectrum, the gates evaluated
  analytically and $\bar n$ interpolated linearly. Their relative difference by band
  is recorded with the per-band diagnostics.

### 5. Proposed interface

One field on the window, recorded in every configuration:

```text
TDSEAtomicWindow(duration=60e-15, taper=5e-15, continuation="escaped_electrons")
```

- `continuation`: `"none"` (the held source of SEP 26), `"escaped_electrons"` (this
  SEP) or `None`, the default, which is resolved from the model when the response is
  declared, as `duration=None` is resolved from `trange`. It resolves to `"none"` for
  every model through Phases 1 and 2, and from Phase 3 to `"escaped_electrons"` for
  each model whose criteria of section 7 have passed (Q2). The resolved value is
  what is recorded.
- It composes with `tdse_native`, `optmat_cubic` and `optmat_complement`, with or
  without a drive band, on `numpy_ref` and the native CPU build, wherever the model
  admits the window today (for the single-active-electron model, `tdse_native` only).
- Refused, by name:
  - when the response is declared (`MaterialError`): `"escaped_electrons"` with a
    coupled-channel model in the velocity gauge;
  - at translation (`TranslationError`): a window that does not lie inside the
    plateau of the lattice's fine temporal collar (`lattice.time_collar` of the
    descriptor). This rule is new. Today only the order of the collar's breakpoints
    is checked, and section 4.3 relies on it;
  - when the propagation plans are built (`BackendError`): a mixed gauge too small
    for the provider's closure, as today for the cubic replacement, and a provider
    that does not report the escaped norm.
- **The provider's contract.** With each evaluation the provider returns, per row
  and on the samples of the current, the norm at the first sample less the norm
  inside the sphere beyond which its total current treats the electrons as free
  (the closure sphere of a coupled-channel model, the box of the
  single-active-electron model), so that absorbed norm counts as escaped, and the
  sphere's radius. The binding checks the array's shape, that it
  is finite, and that it lies between $-\delta$ and the number of active electrons
  plus $\delta$, with $\delta$ the provider's stated norm rounding. Values are not
  clipped: the term is linear in them.
- **Records.** The configuration records `continuation`, and with it the
  coefficient's definition (Q1), so both enter the identity. The result record of
  one evaluation gains the escaped norm. The TDSE archive stores it beside the gate
  and the currents, with the closure radius, and per node $n(t_w)$, $D_1$, $D_2$,
  $D_3$ and the provider's neglected-current estimate at $t_w$. The per-band source
  diagnostics gain the term's norm and its alias diagnostic beside the edge term's.
- A run warns once when $D_1$ or $D_2$ exceeds the threshold that Phase 2 sets (Q4).

### 6. Implementation strategies

- **A, a third array in the host assembly (recommended).** Beside the gated current
  and the edge array, `solprop.backends.tdse_source` forms the continuation array and
  `project_atomic_sources` adds its transform over $i\omega$. The descriptor in
  `solprop.translate.tdse` supplies $c$ from the two recorded gates. The binding
  returns the escaped norm with the currents. Both backends call this module, so
  `numpy_ref` and the native CPU build gain the term in one change, and nothing is
  added to native code.
- **B, a reduced atomic march after the window.** The provider would go on with a
  smaller model. It could follow escape after the window, which A cannot, but it
  costs atomic steps, needs a qualified reduced model and a provider design. Not
  chosen; it is the natural successor if the diagnostics of section 4.5 show A1 to be
  the limit.
- **C, the rate route's plasma current with a frozen fraction.** `passes.plasma_current`
  forms the same Drude current, but that route gates the polarisation instead of
  holding the current (SEP 26 section 4.7), so its discrete form differs from the
  source it would be added to. Not chosen; used as an oracle in the tests.
- **D, the provider extends the current itself.** The provider does not have the
  field outside the window, and the lattice and the gates are solprop's. Not chosen.

Effects of A:

- **Layers.** Physics record (`nonlinear`), translation (the descriptor), the host
  source module (`backends`) and the driver binding. No route or stepper changes.
- **Kernel contract.** `PropagationProblem` and the stage bundles keep their shape.
  The window's record in the configuration gains a field, so configuration identities
  and resume keys of windowed runs change. The result record of one evaluation and
  the TDSE archive gain an array, with a schema version.
- **Backends.** The source is assembled on the host on both. GPU builds use the same
  host assembly; device qualification follows the standing policy.
- **Provider.** The compact responses of both model families must carry the escaped norm
  under the contract of section 5. No provider release does yet. That release is the
  precondition of Phase 2, and the minimum provider version rises to it; no earlier one
  is supported.
- **Cost.** One more real transform per node and evaluation, and one of twice the
  length for the alias diagnostic, against an atomic march of 10⁵ steps. One more
  `(n_nodes, n_to)` array on the host, and one more history per row in the driver's
  memory estimate of a provider call.
- **Size.** About 200 lines of code, 150 of docstrings and 500 of tests.
- **Dependencies.** None new.

### 7. Verification and validation

Every tolerance is fixed here. A phase report records the measured value beside it
and changes none.

#### 7.1 Analytic and unit tests (default suite)

- T1 (P1): with a zero norm the projected source is bitwise that of `"none"`.
- T2 (P2): a manufactured atom whose remainder is the escaped current of a norm that
  rises inside the plateau and is constant before the trailing taper. Sources from
  windows of different duration agree with each other and with the source of the
  same atom without a window. The tolerance is the sum of the rounding bound and of
  the alias diagnostic of section 4.6, both evaluated on the same case.
- T3: $g^2+c=g_L$ on the trailing side and $c=0$ on the leading side and the
  plateau, to rounding, on every admitted lattice of SEP 26's tests.
- T4 (P3): linearity in the norm and the field; density and remainder scale enter
  once.
- T5 (P4): a manufactured atom with no response inside the window but a constant
  norm, and a field $E_0\cos\omega_0t$ on the lattice. After projection, through
  the same `current_numerator` as every current, the source at $\omega_0$ is that
  of the polarisation $-\varepsilon_0(\omega_p^2/\omega_0^2)E$: sign and magnitude,
  within the rounding bound and the alias diagnostic.
- T6: against option C of section 6. The Drude current of a frozen fraction from
  `passes.plasma_current`, held as SEP 26 section 4.7 holds a current and projected,
  equals the projected term within the quadrature error of that pass.
- T7: the rounding diagnostics bound the term on the cases of SEP 26's budget tests,
  and the alias diagnostic falls at the order of the taper's smoothness when the
  lattice is refined.
- T8 (A1): a manufactured atom whose norm still rises through the trailing taper.
  The departure from the windowless source equals the transform of the missing rate,
  $(e^2/m_e)\,c\,(n-\bar n)\,E_d$, and $D_1$ reports the rise.

#### 7.2 Binding, record and parity tests (default suite)

- The binding returns the provider's norm unchanged, applies the checks of
  section 5 and refuses each case there with the error named.
- `continuation=None` resolves as section 5 says for each model.
- The archive round-trips the new arrays; a snapshot resumes; identities differ
  between the two settings and are stable.
- `numpy_ref` and the native CPU build agree on a manufactured windowed run within
  the summation bound of the existing TDSE parity test.

#### 7.3 The window replay (single planes, atomic calls only)

The quantity is L5's: on the on-axis row, the relative norm of the difference of two
sources in a band. The tolerances are L5's, which SEP 20 set: 1% over the active
band and 2% over the ultraviolet band. One departure: for argon the ultraviolet band
is 125 to 200 nm, because its grid ends at 125 nm. The band above 900 nm and the
figures over all nodes are reported beside them and are not gated.

**Against a reference (the check that the term is right).** The field is a Gaussian
pulse at 800 nm of 25 fs full width at half maximum of the intensity, at two peak
intensities: for argon $1.0\times10^{14}$ and $2.0\times10^{14}$ W/cm², for helium
(haCC(1) and the single-active-electron research configuration) $4\times10^{14}$ and
$8\times10^{14}$ W/cm². The reference is a 90 fs window with a
5 fs taper. After its last sample the pulse holds $1.1\times10^{-5}$ of its energy,
so what the reference itself drops is far below the tolerance. It lies inside the
90 fs march to which SEP 56 limits the provider's argon validity, and the lattice is
chosen so that its collar's plateau holds it. The helium intensities end at the limit
the guide gives for the helium presets. The provider's preset is used for each
model. The single-active-electron model's ultraviolet band is 120 to 200 nm, where
its optical band ends.

- *Criterion, 60 fs.* The 60 fs window with the term agrees with the reference
  within the tolerances above, for each model at both intensities. After its last
  sample the pulse holds 0.24% of its energy.
- *Criterion, 40 fs.* The 40 fs window with the term agrees with the reference
  within 1.5% over the active band and 3% over the ultraviolet band, for each model
  at both intensities. After its last sample the pulse holds 3.0% of its energy.
  These two tolerances are the maintainer's ruling of 2026-12-15, made after seeing
  section 2's figures for 40 fs against 80 fs (1.27% and 2.61%); he reserved the
  right to depart from them on the numerical results of implementation and testing,
  and a departure is recorded in the phase report as his ruling.
- *Reported, not gated.* A window of 30 fs (7.9% of the energy after it), and every
  window without the term, each with $D_1$, $D_2$ and $D_3$. They show where A1
  fails and set the warning threshold (Q4).
- A model passes when both criteria hold for it. One that does not keeps the term
  as an option and `"none"` as its default.
- *The assumptions, in the time domain.* From the reference call: the escaped norm
  after each shorter window's end over its value there (A1); the shorter window's
  $n(t_w)$ over the reference's norm at the same time (the taper's effect); and the
  coefficient that reproduces the reference's source best in 400 to 4000 nm over
  $n(t_w)$, which measures A2 and the loosely bound electrons together.
- *The coefficient (Q1).* The three definitions of section 4.4 on the same calls.

**Between windows (stored fields).** These fields do not end inside any window that
can be marched, so no reference exists for them and the comparison shows agreement
only.

- Helium: SEP 20's two L5 planes, 60 fs against 100 fs, haCC(1), with the term.
  *Criterion:* L5's tolerances, which the hold fails at 1.23% and 1.44% of the band.
- Argon: the first plane of SEP 56's demonstration segment with the provider's
  preset, 60 fs against 80 fs. *Criterion:* the same tolerances. A 40 fs window is
  reported.

#### 7.4 Propagated checks

The quantity is SEP 26's for its segment L6: the relative difference of the exit
spectra of two runs that differ only in the window, over the band, over the
ultraviolet band and above 900 nm. Its noise floor is measured first: the same
quantity between two runs of one window that differ only in the step controller's
tolerance, halved in the second.

- **Helium.** SEP 26's L6 segment with windows of 60 and 100 fs. *Criterion:* in
  each of the three bands the window sensitivity with the term is not above its
  value under the hold (0.091% of the band, 0.087% at 90 to 200 nm, 0.131% above
  0.9 µm) by more than the noise floor.
- **Argon.** SEP 56's Phase 4 segment with windows of 40, 60 and 80 fs, term off and
  on. *Criterion:* for 60 fs against 80 fs, in each of the three bands, the
  sensitivity with the term is not above its value without, by more than the noise
  floor. SEP 56's own criterion for its check 10 is not used: its denominator
  vanishes, and its repair is that SEP's.
- **The single-active-electron model.** SEP 26's control segment for it (its
  section 7.5), with windows of 60 and 100 fs, under the helium criterion. If the
  segment cannot be run on the hardware at hand the report says so, and the model's
  default stays `"none"`.
- **Source work.** SEP 56's check 7, the work the source does on the field per
  evaluation and summed over the segment, is reported with the term off and on. As
  there, the sign is reported and is not a criterion.

These criteria say that the term does not make a propagated result more dependent on
its window. Whether it makes it less so is reported as the ratio of the two
sensitivities; section 2's single-plane figures lead one to expect a large fall in
the infrared for argon, and no fixed factor is promised.

#### 7.5 Benchmarks

The time of `project_atomic_sources` for one evaluation with and without the term,
on a manufactured result with six nodes on an 8192-sample lattice, measured as
[benchmarking.md](../../benchmarking.md) asks and reported in the pull request.

### 8. Documentation

- The TDSE guide: a subsection after "The edge-free gated source" with the equation,
  the assumptions and the diagnostics; the limitations item on the atomic window,
  rewritten from the measured figures; the configuration reference.
- The resuming page (identities) and the output page (the new arrays).
- The primer's ionisation chapter: one sentence where it describes the TDSE response.
- A release-note fragment. No worked example beyond the guide's.

### 9. Compatibility and impact

- **Breaking.** Every windowed TDSE configuration records the new field, so its
  identity and resume key change, also at `"none"`. The archive schema version rises.
  The minimum provider version rises.
- **Results.** At `"none"` every source is bitwise today's (T1 with the field off is
  the existing suite). Where Phase 3 makes the term the default, the infrared part of
  windowed results changes; the recorded L5 and L6 figures of
  SEP 20 and SEP 26 remain the record of the hold.
- **SEP 56.** Its window comparison is rerun with the term (section 7.4, Q5).
- **Luna.** Luna.jl has no atomic response; nothing is added to the differences page.

### 10. Alternatives considered

- **A longer window.** The cost is proportional to the duration, and in the argon
  measurement 5.5% of the field's energy still lies after an 80 fs window's last
  sample.
  A window that covered the field would cost several times today's atomic steps.
- **Fitting the coefficient from the window's last femtoseconds.** Measured in
  section 4.4. It does about as well as the provider's norm on that field but is
  fragile: the fitted value moves by several per cent with the fitting span, fails
  when the span reaches the ionising part of the pulse, and a joint fit cannot tell
  free charge from the cubic response at the fundamental.
- **The norm beyond the box radius.** Section 4.4.
- **A reduced march, the rate route's current, or the provider's own extension.**
  Options B, C and D of section 6.
- **A rate-model plasma outside the window.** It would count electrons a second time
  unless its fraction were set from the atom, which is this proposal; and a rate model
  for escape after the window would mix two ionisation models in one run.
- **A window that starts later.** The atom does little before the pulse, so an
  asymmetric window could cover more of the trailing field for the same steps. It
  changes the window's definition and, for `tdse_native`, removes the Kerr response
  from the leading field. It is complementary and not proposed here.

### 11. Phases

Each phase is reported in Part II. `numpy_ref` and the native CPU build share the
host module, so every phase covers both.

- **Phase 1, the term (opt-in).** The field and its resolution, the descriptor's
  $c$ and the new refusal, the continuation array, the projection, the rounding
  budget, the alias diagnostic and $D_1$ to $D_3$, the record and archive, and tests
  T1 to T8 and section 7.2 with a manufactured provider. It verifies P1 to P4 and
  backend parity.
- **Phase 2, the provider's norm and the replay.** Precondition: a provider release
  that returns the escaped norm under the contract of section 5. The binding, the
  window replay of section 7.3 for the three models, the choice of coefficient (Q1)
  and the warning threshold (Q4). It verifies the criteria of section 7.3 or reports
  by how much they fail.
- **Phase 3, propagation and the default.** The propagated checks of section 7.4,
  the benchmark, the manual, and the default of each model by the rule of Q2. The
  commit that sets Final records which models passed.

### 12. Open questions

- **Q1. Which norm is the coefficient?** Recommended: the norm beyond the closure
  sphere at the window's last sample (section 4.4). Decided in Phase 2 on the
  reference check of section 7.3: the recommended definition stands unless the 60 fs
  window fails the criterion with it and passes with another. The comparison between
  windows is not used for the choice, because a fitted coefficient is favoured there.
- **Q2. Is the term the default?** Decided by the maintainer on 2026-12-15: yes, for
  each model whose criteria of sections 7.3 and 7.4 pass. No further decision is
  needed in Phase 3 unless a criterion fails.
- **Q3. Which field drives the continuation?** Decided in this proposal: $E_d$, the
  field after the drive band (section 4.3), because the property P2 needs the same
  field inside the taper and after it.
- **Q4. The warning thresholds** on $D_1$ and $D_2$. Phase 2 sets each to the largest
  value among the windows of section 7.3 that met the criterion, and records the
  windows that did not.
- **Q5. Order with SEP 56.** Recommended: this SEP's branch starts on SEP 56's open
  pull request, as SEP 0 allows; Phases 1 and 2 come before SEP 56's long runs; and
  SEP 56's window comparison is run once with the term off and once with it on, from
  the same build, each reported in its own SEP. Decided by the maintainer on
  2026-12-15, as recommended.
- **Q6. A shorter window.** A 40 fs window that meets its criterion of section 7.3
  is an accepted window for that model and raises no warning. No entry point's
  default duration changes in this SEP; the measured cost of 40 fs against 60 fs
  goes to [#247](https://github.com/LupoLab/solprop/issues/247).
- **Q7. The single-active-electron model.** In scope, after the maintainer asked on
  2026-12-15 why it was refused. The first draft refused it on the statement that its
  provider has no escaped norm, which was wrong: its completed current accelerates
  the probability outside its box by the field alone (section 4.2). What differs is
  the size of the sphere, which section 7.3 measures.

### 13. References

1. P. Ehrenfest, "Bemerkung über die angenäherte Gültigkeit der klassischen Mechanik
   innerhalb der Quantenmechanik," *Zeitschrift für Physik* **45**, 455–457 (1927).
   doi:10.1007/BF01329203
2. F. Brunel, "Harmonic generation due to plasma effects in a gas undergoing
   multiphoton ionization in the high-intensity limit," *J. Opt. Soc. Am. B* **7**,
   521–526 (1990). doi:10.1364/JOSAB.7.000521
3. M. Geissler, G. Tempea, A. Scrinzi, M. Schnürer, F. Krausz and T. Brabec, "Light
   propagation in field-ionizing media: extreme nonlinear optics," *Phys. Rev. Lett.*
   **83**, 2930 (1999). doi:10.1103/PhysRevLett.83.2930
4. V. P. Majety, A. Zielinski and A. Scrinzi, "Mixed gauge in strong laser-matter
   interaction," *Journal of Physics B* **48**, 025601 (2015).
   doi:10.1088/0953-4075/48/2/025601
5. T. Nubbemeyer, K. Gorling, A. Saenz, U. Eichmann and W. Sandner, "Strong-field
   tunneling without ionization," *Phys. Rev. Lett.* **101**, 233001 (2008).
   doi:10.1103/PhysRevLett.101.233001

## Part II — Implementation record

### Phase 1 — The term (opt-in)

- **Scope:** phase 1 of §11, 2026-12-15. Implemented by Claude Fable 5.2 for
  John Travers on the branch `feature/sep-0060-freed-electron-continuation`, which
  starts from the branch of SEP 56's pull request
  ([#986](https://github.com/LupoLab/solprop/pull/986)) as Q5 decided.
- **Delivered:**
  - Declaration: `src/solprop/nonlinear/tdse.py` (`TDSEAtomicWindow.continuation`,
    its resolution per model when the response is declared, the refusal of a
    coupled-channel model in the velocity gauge or with a gauge radius that leaves
    no closure sphere, and `TDSEGasResponse.escape_radius`, the radius of the sphere
    the basis implies).
  - Translation: `src/solprop/translate/tdse.py` (descriptor schema version 7, the
    recorded definition of the term `CONTINUATION_RECORD`, the refusal of a window
    outside the collar's plateau, `TDSEDescriptor.continuation_weight` on the
    lattice and on the lattice refined twofold, its rounding bound
    `CONTINUATION_WEIGHT_ERROR`, and `TDSEResult.escaped_norm`);
    `src/solprop/translate/tdse_source.py` (`continuation_node_record`: $n(t_w)$ and
    $D_1$ to $D_3$).
  - Source: `src/solprop/backends/tdse_source.py` (`atomic_continuation_source`, the
    third array of the projection, its rounding bound, the alias diagnostic and the
    `continuation` entry of the last-evaluation record), with its two callers,
    `src/solprop/backends/numpy_ref/source.py` and
    `native/src/solprop_native/_host_source.py`. No native code changed.
  - Binding: `src/solprop/driver/tdse.py` (the escaped norm read from each record,
    its checks, the comparison of its radius with the basis's, the refusal of a
    basis or a record without the closure, one more history in the memory estimate,
    and the bound at $t_w$ in the call's record).
  - Archive: `src/solprop/output/tdse_archive.py` (version 2 of each record
    serializer, with `escaped_norm` and `escaped_radius`, used for a continued
    source; the per-node record of each evaluation and
    `ArchivedEvaluation.continuation`).
  - Tests: `tests/backends/test_tdse_continuation.py` (T1, T2 and T4 to T8) and
    `tests/driver/test_tdse_continuation_binding.py` (new);
    `tests/backends/test_tdse_tdcis_source.py` and
    `tests/driver/test_tdse_tdcis_run.py` (the term with each Kerr policy of argon
    and under a drive band, at the seam and through whole runs on both backends);
    `tests/translate/test_tdse_window.py` (T3, the record and the refusals);
    `tests/nonlinear/test_tdse_spec.py`; `tests/backends/test_tdse_native.py`
    (parity); `tests/driver/test_tdse_gated_derivative_run.py` (record, resume and
    identity); `tests/output/test_tdse_archive.py`; the fake providers; and the
    tests that pin identities or name the schema version.
  - Pages: `docs/guide/media/tdse.md` (the subsection "Continuing the freed-electron
    current", the record table, the archive and the limitations item),
    `docs/guide/results/resuming.md`, `docs/guide/results/output.md`,
    `docs/dev/kernel-contract.md`, and two changelog fragments.
- **Deviations from the proposal:**
  - *The collar rule applies to a continued source only.* Section 5 words the new
    `TranslationError` for every window. As implemented a window of a held source
    is admitted as before, because the rule exists for the term (section 4.3) and
    applying it to the hold would refuse configurations that run today.
  - *A provider without the norm is refused at its first evaluation.* Section 5
    places that refusal where the plans are built. The manufactured providers of
    this phase declare no capability, so the binding finds the missing field when it
    reads the first record, and the call is charged as a contract failure. Phase 2
    raises the minimum provider version, which moves the refusal to preparation. A
    gauge radius that leaves no closure sphere is refused earlier than proposed,
    when the response is declared, by the provider's rule read from the record (the
    cubic replacement of SEP 56 is refused there too); the provider's own answer is
    still checked where the plans are built, and a record that arrives without the
    closure is refused before it is used.
  - *The norm's allowance is a constant.* Section 5 bounds the norm by "the number
    of active electrons plus $\delta$, with $\delta$ the provider's stated norm
    rounding". The provider states no such figure, and each of the three models has
    one active electron. The binding admits $[-10^{-9},\,1+10^{-9}]$
    (`ESCAPED_NORM_ROUNDING`), four orders above the rounding seen on the provider's
    models (a few $10^{-13}$ at the first sample) and five below the norms the term
    is used with. The radius must be the one the basis implies, within $10^{-9}$
    of it (`ESCAPE_RADIUS_TOLERANCE`): the closure sphere of a coupled-channel
    model, the largest element edge below the gauge radius, and the box of the
    single-active-electron model. Section 5 asks only for a radius; the comparison
    tells the model's sphere from another edge and metres from bohr.
  - *The term's field is checked against the result.* The assembly refuses a result
    that does not identify the field it is given, as the gated current's assembly
    does. Under a drive band the whole field is another waveform than the one that
    drove the atom, and the window's weights would not add to one with it.
  - *A continued single-active-electron run works today with a raw response archive
    of full records.* The released provider's full record holds the norm beyond the
    box, so the binding reads it there. Without the archive the run asks for compact
    records, which carry the norm only from the provider release of Phase 2.
  - *The archive's file schema does not rise.* Section 9 says it does. The new
    fields are in version 2 of each record serializer, which a file names per
    record, and that version is written only for a continued source, so the files
    of every other run are unchanged and the tag `solprop.tdse-archive.v1` stays.
    The single-active-electron model's full record stores the norm and its radius
    already (`outside` and the plasma's `radius`), keeps its serializer, and is read
    from there.
  - *The tolerances of T2, T4, T5 and T8 count the oracle's rounding.* Section 7.1
    names the rounding budget. T4 and T5 are held to two budgets: the evaluation's
    and one for the oracle, a matched computation of the same expression from the
    same samples (SEP 25, class R). T2 and T8 are held to four per evaluation: those
    two and an allowance of two for the transform pair that builds the manufactured
    current. That allowance is set, not derived, because the pair acts on the
    ungated current, whose norm the budget does not bound. T2 adds the alias
    diagnostic, because the two sources sample the gates differently. The measured
    differences of T2 are four orders below its tolerance (below), so the allowance
    does not decide it. The first implementation used one budget in T4 and T5 and
    two in T2 and T8 without stating the count; every test passed at those too.
  - *T3 runs on one lattice.* Section 7.1 asks for "every admitted lattice of SEP
    26's tests". T3 checks the weight on one lattice with four windows; the other
    tests of the term use refinements of two, four and eight and both transform
    sizes.
  - *T6's oracle is the rate route's scan and its held transform.* Section 7.1 names
    `passes.plasma_current`. The test integrates the frozen fraction with
    `plasma_scan` and transforms it with `held_plasma_spectrum`, the two pieces that
    function is built from, so that the field after the plateau can be passed in.
  - *Every TDSE identity changes.* Section 9 says the identity of every windowed
    response changes. The descriptor's layout name is part of the identity, and it
    rose to version 7, so the identity and the resume key of every TDSE run change,
    with or without a window. The changelog says so.
  - *The alias diagnostic runs at every evaluation.* Section 6 counts it once. It
    costs one more product and transform of the refined term per evaluation, and
    the held norm is formed three times. Neither was timed; Phase 3's benchmark
    (section 7.5) is to time the term with and without the diagnostic.
  - *Documentation.* Section 8 lists the primer's sentence and the limitation's
    measured figures; section 11 assigns the manual to Phase 3, and both wait for
    the measurements of Phase 2.
  - *Size.* About 890 lines in the package with their docstrings and 1,500 of
    tests, against the 350 and 500 estimated in section 6. The archive, the binding's
    checks and the diagnostics account for the difference.
- **Corrections to Part I**, which stands as accepted:
  - Section 4.3 says that A2 neglects the ion's pull "as in the provider's closure".
    The provider's closure keeps the Coulomb force on the norm between its closure
    sphere and the box radius and neglects the nuclear force only beyond the box
    radius. After the window the term neglects it on all of the norm beyond the
    closure sphere. A2 is therefore the stronger assumption; section 4.5 already
    lists the ion's pull as an omission.
- **Verification** (on an Apple M-series laptop; `numpy_ref` and the native CPU
  build):
  - *P1 (T1).* With a zero norm the source is bitwise the held source and the term's
    arrays are exact zeros.
  - *P2 (T2).* For windows of 30, 40 and 50 fs the continued source of a settled
    norm agrees with the windowless source to $1.9\times10^{-16}$,
    $1.8\times10^{-16}$ and $2.1\times10^{-16}$ of its norm, where the tolerance
    was about $2\times10^{-12}$ when these were measured (four orders above; it is
    now twice that). The term is 0.84, 0.75 and 0.66 of that source, and the held
    source alone differs from it by those fractions.
  - *T3.* The weight is zero to the plateau's end, $1-g^2$ through the trailing
    taper and the collar after the window, for four windows.
  - *P3 (T4).* Linear in the norm and in the field within the summed budgets; the
    density and the remainder scale enter once.
  - *P4 (T5, T6).* A constant norm gives the plasma susceptibility at the carrier
    within the budget, a quarter cycle behind the field; the term agrees with the
    rate route's held Drude current of a frozen fraction within the budget and that
    route's quadrature error.
  - *Rounding and alias (T7).* The weight's error against extended precision is
    at most 1.3 units of machine epsilon over every sample after the plateau,
    against the bound of eight. The budget bounds the term at every checked bin for
    both transform sizes. With a 1 fs taper and a settled norm the alias diagnostic
    is $1.7\times10^{-6}$, $2.7\times10^{-8}$ and $5.9\times10^{-11}$ of the term at
    refinements of two, four and eight: faster than fourth order. With a norm still
    rising at the window's end it is $3.8\times10^{-5}$, $9.8\times10^{-6}$ and
    $2.5\times10^{-6}$: second order, whatever the taper, because the held norm has
    a kink at $t_w$ and the refined lattice interpolates the norm linearly. No test
    asserts the second figure. A real norm is of this kind, so Phase 2 should expect
    a diagnostic of this size and set its warning with it in mind.
  - *A1 (T8).* A norm still rising at the window's end leaves the missing rate and
    nothing else, within the budget, and $D_1$ to $D_3$ report it.
  - *Kerr policies and the drive band.* At the seam, with argon's three policies
    (`tdse_native`, `optmat_cubic` and `optmat_complement`; the last two under a
    drive band), the term leaves the policy's own arrays bitwise unchanged, is built
    from the field that drove the atom, and adds to the held source within eight
    units of machine epsilon per bin, where it is 0.76 to 0.88 of the source; the
    whole field in the drive's place is refused. Through whole runs on both
    backends, with a manufactured norm of one half, the term moves the final field
    by $4.4\times10^{4}$ accuracy envelopes for every policy; an all-pass band
    leaves a continued run inside its envelope; and a band inside the grid leaves
    the held run inside its envelope and moves the continued run by
    $4.5\times10^{3}$ envelopes. With either backend's caller changed to pass the
    whole field, that backend's runs under a band fail.
  - *Binding and archive (section 7.2).* The norm reaches the source unchanged for
    the coupled-channel and single-active-electron records, compact and full;
    thirteen malformed or missing cases are refused and charged, among them a radius
    at another edge and one in bohr; a record without the closure is refused;
    rounding outside $[0,1]$ is kept as returned; the archive round-trips the norm, its radius and the per-node
    record; a run saves, resumes and refuses to resume under the other setting; the
    identities of the two settings differ.
  - *Parity (section 7.2).* The startup source of a continued, windowed run is
    bitwise the same on both backends. Over eight steps their fields agree within
    the summation bound of the held run's test ($128\,\varepsilon$), and the term
    moves that field by $5.9\times10^{-8}$, two million times the bound.
  - *Not verified in this phase:* anything against an atomic calculation. Every
    norm above is manufactured. The criteria of section 7.3 are Phase 2's.

### Phase 2 — The provider's norm and the replay

- **Scope:** phase 2 of §11, 2026-12-16. Implemented by Claude Fable 5.2 for
  John Travers on the same branch, which now also holds SEP 56's Phase 3, in
  commits `4f289353`, `2358e3c4`, `39d79277` and `8c9dac7e`, `00df97cf` (the
  answer to the review of this entry, Part III), `016df24e` and the commit that
  records the maintainer's rulings. The
  criteria of section 7.3 are not all met. *Criteria* below says which, by how
  much, and how the maintainer ruled on them. The default of each model is
  Phase 3's to set (Q2).
- **Delivered:**
  - The precondition. The provider returns the escaped norm and its radius with
    its compact records from the merge of its pull request 87 (15 December 2026;
    commit `302e6de` of its main branch), under the contract of section 5. No
    release carries it yet, so the minimum provider version still has no number
    and the route needs a provider built from source.
  - The binding: `src/solprop/driver/_pyroraptor.py` (the worker reports whether
    the record types it returns declare the norm) and `src/solprop/driver/tdse.py`
    (a continued source is refused when the run is prepared, before any atomic
    call, if they do not). The single-active-electron model's full record, which
    holds the norm beyond its box under another name, is still admitted.
  - The warning of Q4: `TDSEContinuationWarning` in `src/solprop/exceptions.py`;
    `CONTINUATION_NORM_RISE_LIMIT`, `CONTINUATION_LATE_FIELD_LIMIT`,
    `CONTINUATION_NODE_SHARE` and `CONTINUATION_NORM_FLOOR` in
    `src/solprop/driver/tdse.py`; and the first evaluation to exceed each limit,
    under `continuation.flags` of the run's execution metadata.
  - The allowance on the norm's range, raised from $10^{-9}$ to $10^{-7}$ and
    renamed from `ESCAPED_NORM_ROUNDING` to `ESCAPED_NORM_ALLOWANCE`, since what it
    admits is not rounding (*The binding's allowance*, below).
  - Tests: `tests/driver/test_tdse_continuation_binding.py` (the refusal at
    preparation, the warning and the admitted drift) and
    `tests/driver/test_tdse_continuation_installed.py` (new: the installed
    provider's norm read through the binding for a small haCC(1) basis and a small
    argon TDCIS basis, equal bit for bit to the provider's own).
  - Pages: the guide's subsection "Continuing the freed-electron current", rewritten
    from the measurements below, and a changelog fragment.
- **How the replay was run.** One atom per call: a capillary problem with one
  radial node is translated and never run, the binding is prepared for it, and one
  atomic call is made per window. Each call's source is formed by the package's own
  assembly (`solprop.backends.tdse_source`) three times: as a run forms it; with
  the same currents under `continuation="none"` (the held source); and with a zero
  remainder (the term alone, which equals the difference of the first two to
  $10^{-16}$ of the source in every call). The quantity is section 7.3's, on the
  collared source spectrum, and the reference is the longest window with the term.
  The provider is its main branch at `302e6de`. The reference check ran on 12 cores
  of two Intel Xeon Gold 6240, the stored fields on 16 cores of an AMD EPYC 7763
  node. The measuring script uses only public interfaces:
  `Simulation.from_capillary` with one radial node,
  `solprop.driver.tdse.prepare_binding`, the binding's `evaluate`, and
  `atomic_sources`, `project_atomic_sources`, `atomic_edge_source` and
  `atomic_continuation_source` of `solprop.backends.tdse_source`. By the
  maintainer's ruling of 16 December 2026 its part for the reference check, whose
  field is analytic, is in the tree as `scripts/research/sep60_window_replay.py`:
  on the stored currents of three cases its report equals the measuring script's
  figure for figure, and run with an installed provider on the
  single-active-electron case at $4\times10^{14}$ W/cm² it gives that case's
  figures again (at 60 fs, 0.469% and 0.356% with the term, 12.391% and 0.358%
  under the hold). The stored fields are not public, and neither is the part
  that embeds them.
- **Against the reference** (a 25 fs pulse at 800 nm, windows against 90 fs; each
  cell is the difference over the active band / over the ultraviolet band):

  | Model, peak intensity | 60 fs held | 60 fs continued | 40 fs held | 40 fs continued | 30 fs continued |
  |---|---|---|---|---|---|
  | argon TDCIS, $1\times10^{14}$ W/cm² | 12.0% / 0.87% | **0.39% / 0.87%** | 37.9% / 10.5% | 2.29% / 10.5% | 6.1% / 17.8% |
  | argon TDCIS, $2\times10^{14}$ | 11.5% / 2.24% | 0.36% / 2.24% | 36.5% / 14.7% | 1.23% / 14.7% | 3.5% / 29.4% |
  | helium haCC(1), $4\times10^{14}$ | 12.2% / 0.13% | **0.10% / 0.12%** | 38.3% / 7.9% | 2.25% / 7.9% | 7.3% / 21.0% |
  | helium haCC(1), $6\times10^{14}$ | 11.5% / 2.61% | 0.11% / 2.61% | 36.4% / 11.4% | 0.39% / 11.4% | 1.2% / 20.2% |
  | helium haCC(1), $8\times10^{14}$ | no result: the provider fails the call (below) | | | | |
  | helium SAE, $4\times10^{14}$ | 12.4% / 0.36% | **0.47% / 0.36%** | 38.6% / 2.7% | 2.88% / 2.7% | 8.6% / 12.1% |
  | helium SAE, $8\times10^{14}$ | 11.3% / 11.3% | 0.37% / 11.3% | 36.0% / 12.1% | 0.66% / 12.1% | 2.5% / 21.0% |

  Bold marks a window that meets its criterion (1% and 2% at 60 fs, 1.5% and 3% at
  40 fs). Above 900 nm, which is reported and not gated, the held source differs
  from the reference by 57 to 88% at 60 fs and by 153 to 250% at 40 fs, and the
  continued source by 0.3 to 2.2% and by 1.2 to 8.3%. The escaped norm at the
  reference's end is $7.4\times10^{-3}$ and 0.176 for argon, $1.3\times10^{-3}$ and
  $1.5\times10^{-2}$ for haCC(1), and $7.5\times10^{-4}$ and $4.1\times10^{-2}$ for the
  single-active-electron model. The reference's own term is 0.9 to 1.0% of its
  source over the band. Without the term the 30 fs window differs by 56 to 58%
  over the band and by 12 to 29% in the ultraviolet. After a 60, 40 and 30 fs
  window the pulse holds 0.23%, 3.0% and 7.6% of its energy ($D_3$), the same in
  every case; $D_1$ and $D_2$ are under *The warning thresholds*.
  - *The term does what it was added for.* At 60 fs it takes the difference over
    the band from 11 to 12% down to 0.10 to 0.47%, in all six cases, and at 40 fs
    from 36 to 39% down to 0.4 to 2.9%.
  - *On this pulse the term has almost no ultraviolet content.* In the
    ultraviolet band it is at most 0.12% of the reference's source at 60 fs and
    0.43% at 30 fs, and the ultraviolet figures with and without it differ by at
    most 0.06 points. Every ultraviolet figure above is a property of the window
    and holds for the held source as well. This belongs to a drive with no
    ultraviolet of its own: the term is the escaped norm times the field after the
    window, and on the stored helium planes, whose fields carry ultraviolet, it
    does change that band (*Between windows*).
  - *What a short window loses in the ultraviolet is emission after the peak.* For
    argon, and for haCC(1) at 40 fs, the reference's own remainder under the shorter
    window's gate (formed here without the collar, so an approximation of a few
    per cent) gives most of the ultraviolet figure (1.9% against the 2.24% of
    argon at $2\times10^{14}$ and 60 fs; for the 40 fs windows 12.2% against 10.5%
    for argon at $1\times10^{14}$, and 4.9% against 7.9% and 10.2% against 11.4%
    for haCC(1)), and more than 85% of that difference's ultraviolet energy lies 10
    to 35 fs after the peak, where the atom still emits and the gate has closed. No term of this
    kind restores it; a longer window does.
  - *At the higher helium intensities the calls themselves depend on the window.*
    For haCC(1) at $6\times10^{14}$ W/cm² and 60 fs the gate gives 0.21% of the
    2.61%. The 60 and 90 fs calls differ inside the plateau they share, where the
    field is the same: by 1.4% of the remainder at 120 to 200 nm and 3.6% at 90 to
    120 nm, from about 5 fs before the peak onwards, and by 0.03% at 400 to
    900 nm. At $4\times10^{14}$ the same figure is 0.015%. Only these two windows
    were run at $6\times10^{14}$, so which of them is nearer a longer one is not
    known. For the single-active-electron configuration at $8\times10^{14}$ W/cm²
    the gate is not the cause either (0.29% with the reference's current under
    the 60 fs gate), and the calls differ by 11.7% of the remainder at 120 to
    200 nm and 0.35% at 400 to 900 nm between 60 and 90 fs. Windows of
    75, 105 and 120 fs were run to see whether it settles: against 120 fs the
    remainder at 120 to 200 nm differs by 10.5% (60 fs), 2.7% (75 fs), 2.0%
    (90 fs) and 0.13% (105 fs). So the 90 fs reference is itself 2% from a longer
    window there, and the 60 fs figure does not depend on which is taken. At
    $4\times10^{14}$ the same comparison between 60 and 90 fs gives 0.36%, and
    for argon 0.19% and 0.57%. What makes these ultraviolet currents depend on
    where the window starts is not established
    ([#1030](https://github.com/LupoLab/solprop/issues/1030)). It is a property of
    each configuration at that intensity, with or without the term, and for
    haCC(1) it appears one step in intensity below the failure reported under
    *Found on the way*. A candidate, which the review of this entry proposed: the
    window switches the field on over its 5 fs taper, where a 60 fs window on
    this pulse starts at 14% of the envelope's peak, and that may leave bound
    coherences that ring in the ultraviolet. It was tested after the review's
    response, with a 12 fs taper on the same two windows: inside the shared
    plateau the difference at 120 to 200 nm falls from 1.4% to 0.39% for haCC(1)
    at $6\times10^{14}$ and from 11.7% to 3.5% for the single-active-electron
    configuration at $8\times10^{14}$, a factor of about 3.4 for both. That
    supports the switch-on as a cause and does not remove the effect. A longer
    taper at the same duration is no remedy: the plateau is shorter, and the
    60 fs window's ultraviolet figure against 90 fs rises to 3.1% and 3.3%.
- **Between windows (stored fields).** Each cell as above.

  | Field | Reference | 60 fs held | 60 fs continued | 40 fs held | 40 fs continued |
  |---|---|---|---|---|---|
  | argon, first plane of SEP 56's segment, on axis | 80 fs | 16.3% / 1.6% | **0.76% / 1.6%** | 18.2% / 2.5% | 1.17% / 2.5% |
  | the same, second radial node | 80 fs | 4.8% / 1.4% | **0.49% / 1.4%** | 5.3% / 1.8% | 0.65% / 1.8% |
  | the same, third radial node | 80 fs | 0.43% / 1.3% | **0.33% / 1.3%** | 0.50% / 1.6% | 0.42% / 1.6% |
  | the same, fourth radial node | 80 fs | 0.16% / 0.08% | **0.16% / 0.08%** | 0.24% / 0.11% | 0.24% / 0.11% |
  | the same, fifth radial node | 80 fs | 0.27% / 0.75% | **0.27% / 0.75%** | 0.33% / 0.79% | 0.33% / 0.79% |
  | the same, sixth radial node | 80 fs | 0.50% / 1.6% | **0.50% / 1.6%** | 0.54% / 1.6% | 0.54% / 1.6% |
  | helium haCC(1), SEP 20's peak-power plane | 100 fs | 1.28% / 0.40% | **0.083% / 0.14%** | 10.3% / 0.47% | 0.14% / 0.16% |
  | helium haCC(1), SEP 20's ultraviolet plane | 100 fs | 1.51% / 0.36% | **0.069% / 0.14%** | 9.4% / 0.45% | 0.11% / 0.17% |

  The escaped norms at the window's end are $7.3\times10^{-4}$,
  $1.4\times10^{-4}$ and $4.5\times10^{-6}$ on the first three argon nodes, and
  $8.4\times10^{-3}$ and $4.7\times10^{-3}$ on the helium planes. On the fourth
  argon node it is 4 to $7\times10^{-9}$, the size of the provider's drift
  (below), so that node holds no measurable escaped norm either. The
  fifth and sixth argon nodes hold no escaped norm, so the term does nothing
  there, and were first refused by the binding (*The binding's allowance*, below);
  their rows were measured with the allowance raised in the measuring script,
  before the constant was changed. The hold's 1.28% and
  1.51% on the helium planes are close to SEP 20's 1.23% and 1.44%, measured here
  through the embedding described under *Deviations*.
  - *Above 900 nm* (reported, not gated). Argon on axis: 24.1% held and 1.5%
    continued at 60 fs, 26.5% and 2.2% at 40 fs; on the second node 9.2% and
    0.5%, 10.2% and 1.3%; on the others 0.2 to 0.6% either way. Helium: 3.6% and
    4.7% held and 0.16% and 0.10% continued at 60 fs; 24% and 25% held and 0.29%
    and 0.20% continued at 40 fs.
  - *Over all six argon nodes*, each counted once: 14.0% held and 0.69% continued
    over the band at 60 fs, 15.7% and 1.04% at 40 fs; 1.6% and 2.4% in the
    ultraviolet with or without the term; 22% and 1.4%, and 24% and 2.0%, above
    900 nm.
  - *On the helium planes the term improves the ultraviolet as well:* from 0.40%
    and 0.36% to 0.14% at 60 fs. Their fields carry ultraviolet after the window,
    and the term is 0.2 to 0.3% of the source in that band.
  - *The field after the window* ($D_3$): the argon plane holds 6.2% of its
    energy after a 60 fs window, 7.6% after a 40 fs one and 5.5% after the 80 fs
    reference itself, against 0.23% and 3.0% for the test pulse. So neither argon
    window holds this field, the reference included, and the comparison shows
    agreement between windows and nothing more, as section 7.3 says. The helium
    planes hold $3\times10^{-5}$ to $3\times10^{-4}$. $D_2$ is 0.17 and 0.22 for
    argon and 0.01 and 0.10 for helium.
  - *The 40 fs windows have no criterion here.* Section 7.3 reports them. Beside
    the 40 fs tolerances of the reference check (1.5% and 3%) they would lie
    within them on every row, which is given for comparison and decides nothing.
- **The assumptions, in the time domain** (60, 40 and 30 fs windows, over the
  six cases of the reference check):
  - *A1.* The reference's norm at its end over its norm at the shorter window's
    end: 0.998 to 1.002, 1.000 to 1.026 and 1.000 to 1.072. The largest are the
    single-active-electron model's, whose sphere is its box: 2.6% and 7.2% of the
    norm arrives after a 40 and a 30 fs window at $4\times10^{14}$ W/cm².
  - *The taper's effect.* The shorter window's $n(t_w)$ over the reference's norm
    at the same time: 0.999 to 1.004, 0.995 to 1.003 and 0.977 to 0.998.
  - *The best coefficient over $n(t_w)$.* The scale of the term that reproduces
    the reference best in 400 nm to the band's long edge: 1.003 to 1.038, 0.991 to
    1.044 and 0.968 to 1.072. At 60 fs the term at $n(t_w)$ is therefore 0.3 to
    3.8% short. Section 7.3 reads this as A2 and the loosely bound electrons
    together (section 4.4 estimated 4 to 6%). That is an inference: with the
    atom's own remainder as the gated quantity, the reference also holds the
    bound response to the field between the two windows' ends (A3), which
    projects on the term with the opposite sign and is not separated here. With that scale the 60 fs difference over the band would
    be 0.05 to 0.36%.
- **The coefficient (Q1): the recommended definition stands.** With the norm
  beyond the closure sphere at the window's last sample the 60 fs window meets the
  band tolerance in all six cases, and no coefficient changes the three cases
  that miss the ultraviolet tolerance: with the scale of the term that is best
  for the ultraviolet band they stay at 2.24%, 2.61% and 11.3%. The fit of section 4.4 (the
  third definition) was evaluated on the same calls: over $n(t_w)$ it is 0.977 to
  1.033 at 60 fs, 0.87 to 0.98 at 40 fs and 0.68 to 0.83 at 30 fs, where its span
  reaches the ionising part of the pulse. Used as the coefficient it gives 0.06 to
  0.43% over the band at 60 fs (better than $n(t_w)$ in five cases and worse for
  haCC(1) at $4\times10^{14}$, 0.33% against 0.10%) and 1.5 to 6.1% at 40 fs
  (worse in all six). The
  second definition, the norm beyond the box radius, was not evaluated. The
  provider's full output reports it, but the replay ran through the binding with
  compact outputs, which return one norm per call. For the
  single-active-electron model the two definitions are the same sphere.
- **The warning thresholds (Q4).** Q4's rule is the largest value among the
  windows of section 7.3 that met their criterion. Those windows are the 60 fs
  windows of the reference check at the lower intensities and the 60 fs windows
  on the stored fields. Among them the largest $D_1$ is 0.0079 (the
  single-active-electron model at $4\times10^{14}$ W/cm²) and the largest $D_2$
  is 0.241 (the 60 fs window on the 25 fs pulse). The limits are those values
  rounded up: `CONTINUATION_NORM_RISE_LIMIT = 0.008` and
  `CONTINUATION_LATE_FIELD_LIMIT = 0.25`.
  - *The 40 fs windows on the stored fields do not count.* They have no criterion
    in section 7.3. An earlier form of this entry counted them, which gave a
    $D_1$ limit of 0.035, and the review of this entry objected (Part III). With
    the literal reading a 40 fs window on the stored argon plane is warned of
    ($D_1$ of 0.016, 0.034 and 0.016 on its first three nodes), in line with Q6,
    by which 40 fs is not an accepted window on this evidence. The 40 fs windows
    on the helium planes are not ($D_1$ at most 0.005, $D_2$ 0.10). Counting them
    is the maintainer's to rule (*Open questions*).
  - *Which nodes are judged* (a choice of this phase; section 5 says only that a
    run warns). A node is judged when its $n(t_w)$ is at least a thousandth of
    the evaluation's largest (`CONTINUATION_NODE_SHARE`) and at least
    $10^{-5}$ (`CONTINUATION_NORM_FLOOR`, a hundred times the allowance on the
    norm). Below that floor a norm may be the provider's drift: $D_1$ was
    $-0.027$ on the fourth argon node, which holds $7\times10^{-9}$.
    Phase 3 changed what is judged of $D_1$ on these nodes, from the largest
    value of an evaluation to a mean (*The norm-rise warning judges a mean*).
  - *How often.* Each diagnostic warns once per binding, so a run can warn twice,
    where section 5 says "a run warns once", and a resumed run warns again. The
    first evaluation over each limit is recorded under `continuation.flags` of
    the execution metadata, which Part I did not specify. The warning is raised
    after the evaluation is archived.
  - *The windows that did not meet their criterion, and what the warning says of
    them.* The 40 fs windows on the 25 fs pulse (six cases, band 0.4 to 2.9%,
    ultraviolet 2.7 to 14.7%) have $D_2=0.57$ and warn; the 30 fs windows have
    0.78. On that pulse $D_1$ of the 40 fs windows is $-4.5\times10^{-3}$ to
    $3\times10^{-4}$ for argon and haCC(1), which does not tell them from the
    windows that passed, and 0.021 and 0.042 for the single-active-electron
    model, which it does. At 30 fs it is 0.006 to 0.017 for argon and haCC(1)
    (0.070 for the haCC(1) call at $8\times10^{14}$ that completed) and 0.094
    and 0.126 for the single-active-electron model, as section 4.5 expected of
    its large sphere. The three 60 fs windows that miss the ultraviolet
    tolerance (argon at $2\times10^{14}$, haCC(1) at $6\times10^{14}$, the
    single-active-electron model at $8\times10^{14}$) have $D_2=0.24$ and raise
    no warning: what they miss is not the term's, and neither diagnostic measures
    it.
  - *The alias diagnostic* is at most $2.1\times10^{-6}$ of the term for argon
    (refinement 1) on every call whose node holds an escaped norm, and up to
    $1.2\times10^{-5}$ of a term that is itself nothing on the nodes that hold
    none. It is $1.7\times10^{-8}$ for haCC(1) (refinement 8) and
    $6\times10^{-9}$ for the single-active-electron model (refinement 32). It
    gets no threshold.
- **The binding's allowance on the norm is corrected.** Phase 1 admitted a norm
  within $10^{-9}$ of $[0,1]$, set from the rounding seen at the first sample. On
  the fifth and sixth nodes of the stored argon plane the binding refused the
  call: the provider's norm reached $-3.4\times10^{-9}$ there. The norm inside the
  closure sphere of the argon preset grows during the march, about as the square
  of the time ($2.4\times10^{-10}$ after 20 fs, $8.6\times10^{-10}$ after 40 fs,
  $2.2\times10^{-9}$ after 60 fs and $3.4\times10^{-9}$ after 80 fs on the sixth
  node), and a node that never ionises shows it undisguised. At the end of a
  60 fs window it is $1.8\times10^{-9}$, so the default window was refused as
  well. The growth needs no field: a call with a pulse of $10^{6}$ W/cm², whose
  peak field is 660 times below that node's, ends an 80 fs window at
  $-4.0\times10^{-9}$, and the first 15 fs of every call with a weak early field
  show the same $-1\times10^{-10}$. Nor does it depend on the sphere: the weak
  row of SEP 56's check 12 ends a 40 fs record at $-4.4\times10^{-10}$ for closure
  spheres of 16, 24 and 32 bohr alike, so it is the model's whole norm that
  grows. Its cause is the provider's to find (its issue 90). On the helium
  models the same figure is at most $2.9\times10^{-13}$. A continued six-node
  run on this plane would have been refused at its first call. The allowance,
  now `ESCAPED_NORM_ALLOWANCE`, is $10^{-7}$: twenty-five times the largest
  measured figure and three orders below the norms the term is used with. It
  is provisional, and returns towards the helium figure when the provider's
  growth is removed (*Handoff*). A norm of that size is harmless to the source:
  the assembly is linear in the norm and takes either sign, the nodes it appears
  on carry $10^{-6}$ of the on-axis term, and at the 90 fs limit of the argon
  march the drift extrapolates to $5\times10^{-9}$. The per-node ratios are
  `None` where the norm is not positive, and no node below the floor above is
  judged.
- **Criteria** (section 7.3, as written):
  - *60 fs against the reference.* Met by argon at $1\times10^{14}$, haCC(1) at
    $4\times10^{14}$ and the single-active-electron model at $4\times10^{14}$ W/cm².
    Not met at the higher intensity of any model: argon at $2\times10^{14}$
    (ultraviolet 2.24% against 2%), haCC(1) at $6\times10^{14}$ (2.61%) and the
    single-active-electron model at $8\times10^{14}$ (11.3%). The band tolerance
    is met in all three (0.36%, 0.11% and 0.37%). Not measured for haCC(1) at
    $8\times10^{14}$, where the provider fails the call.
  - *40 fs against the reference.* Not met by any model: the band tolerance of 1.5%
    is missed in three of the six cases (2.25 to 2.88%) and the ultraviolet
    tolerance of 3% in five (7.9 to 14.7%).
  - *Between windows.* Met for argon at 60 fs against 80 fs on every node, and for
    helium on the substitute described below.
  - By the rule of section 7.3 ("a model passes when both criteria hold for it") no
    model passes, so each keeps `"none"` as its default unless the maintainer rules
    otherwise in Phase 3. Two things bear on that ruling. Every 60 fs failure is in
    the ultraviolet, where the continued and the held source are the same source;
    and by Q6 a 40 fs window is not an accepted window for any model on this
    evidence, although on the stored fields it agrees with the longer window.
  - *The maintainer's rulings on these criteria* (16 December 2026, with the
    figures above before him; section 7.3 records such a departure as his
    ruling). The band criterion decides a model's default, and the ultraviolet
    figures are reported beside it as the window's limit
    ([#1030](https://github.com/LupoLab/solprop/issues/1030)): on the test pulse
    they are the same with the term and without it. All three models meet the
    band tolerance at 60 fs at both intensities, so each may take the continued
    source as its default once its propagated check of section 7.4 passes; the
    default itself is still set in Phase 3. The 40 fs windows on the stored
    fields do not count for the $D_1$ limit, which stays at 0.008: a 40 fs window
    can be used and is warned of where its diagnostics exceed the limits, and it
    is not an accepted window on this evidence.
- **Deviations from the proposal:**
  - *The helium comparison between windows is a substitute.* Section 7.3 asks for
    60 fs against 100 fs on SEP 20's two L5 planes. A continued 100 fs window is
    refused on that plane's 102.5 fs lattice by the collar rule of section 5 (the
    window must lie inside the plateau of the grid's collar), which Part I did not
    notice. The stored fields were instead refined eightfold by zero-padding their
    spectra, ramped to zero over 1 fs at their two ends and set at the centre of a
    150 fs lattice with the same sample spacing, where the 100 fs window is
    admitted.
  - *One Kerr policy and one node.* Every model was run with `tdse_native`, so the
    gated quantity is the atom's own remainder $J-j_1$ and no optmat term enters
    the comparison. Argon's two production policies gate another remainder (the
    cubic replacement gates $J-j_1-j_3$), and the term under them was not
    measured. Each call has one node. The stored argon plane was run node by
    node, and its figure over all nodes is formed from those six calls; the
    reference check has one node by construction.
  - *The warning's node rule, its floor, its frequency and its record* are choices
    of this phase (*The warning thresholds*).
  - *Only the reference check's part of the measuring script is public* (*How the
    replay was run*).
  - *The models' numerics.* Argon and haCC(1) use the provider's presets, as
    section 7.3 says, with the response lattice refined once and eightfold. The
    single-active-electron configuration is the guide's research configuration,
    built here from the provider's production basis with a cut of 400 hartree,
    $l\le29$, an atomic step of $1.158\times10^{-19}$ s, a refinement of 32 and the
    current scale 1.537. No preset of it exists.
  - *The lattice.* A 300 fs grid for the reference check, so that the 90 fs window
    lies inside the collar's plateau.
  - *The second intensity of haCC(1) is $6\times10^{14}$ W/cm², not
    $8\times10^{14}$.* The provider fails the call at the intensity section 7.3
    names (*Found on the way*).
  - *The definition of Q1's second coefficient was not evaluated* (above).
  - *The minimum provider version has no number* (above).
- **Found on the way, outside the term:**
  - *The haCC(1) preset fails on the 25 fs pulse at $8\times10^{14}$ W/cm².* The
    provider reports `norm_growth` for the row: the norm inside its box exceeds
    twice its initial value, 16 to 17 fs after the pulse's peak, in the 60 fs
    window and in the 90 fs one. A 30 fs window ends 15 fs after the peak and
    completes, with a $D_1$ of 0.070, eight times the figure at
    $4\times10^{14}$. On SEP 20's two stored planes, whose peak fields are the
    same within 5% and whose pulses are shorter, the preset ran 100 fs windows.
    The helium presets' stated limit is $8\times10^{14}$ W/cm², qualified on those
    shorter fields. The kind of growth is not established, and it is the
    provider's to resolve (its issue 89). At $7\times10^{14}$ W/cm² the 60 fs call completes
    ($n(t_w)=3.3\times10^{-2}$).
  - On a haCC basis whose closure sphere lies inside the atom (the 2 bohr sphere
    of the smallest test basis) the provider's norm falls below zero, by up to
    $8\times10^{-6}$, as the field polarises the ground state. The binding refuses
    it, as section 5 says. On the presets' spheres (16 bohr for haCC(1), 12 bohr
    for argon) the helium norm is
    never below $-2.9\times10^{-13}$, and the argon norm drifts as described
    under *The binding's allowance*.
  - A coupled-channel helium result depends on the provider's thread count at
    $10^{-10}$, so the installed test compares at one thread count. The provider
    knows it (its issues 40 and 59).
  - For argon and haCC(1), preparing the binding takes three to six times as
    long as the atomic call it prepares, and grows with the window (argon: 9 to
    35 minutes for 30 to 90 fs on the 12 cores above). It is paid once per run.
    Recorded in [#247](https://github.com/LupoLab/solprop/issues/247).
  - The ultraviolet current's dependence on where the window starts, above:
    [#1030](https://github.com/LupoLab/solprop/issues/1030).
- **Verification:**
  - The replay and the stored-field comparisons above: run, on the hardware named.
    Every number in the tables was recomputed on a laptop from the stored currents
    by the same script, and again by the reviewer of this entry.
  - The default-lane tests of the files this phase touches: run on an Apple
    M-series laptop on both backends. The installed-provider test: run on the AMD
    node above with the provider at `302e6de`. The whole suite and its coverage:
    left to CI.
  - The installed-provider test was last run before the review's changes to it
    (one assertion removed) and to the allowance's name; it is not rerun.
  - *Not verified in this phase:* a propagated result (section 7.4, Phase 3); any
    field other than the 25 fs pulse and the two stored planes; the term under
    argon's two production Kerr policies with a real provider; the warning on a
    real run; and the second
    intensity of section 7.3 for haCC(1) ($8\times10^{14}$ W/cm²), nor a window
    longer than 90 fs for haCC(1) at $6\times10^{14}$.
- **Decisions:**
  - Q1: the recommended coefficient, by Part I's rule (it meets the band tolerance
    at 60 fs, so no other definition is needed).
  - Q4: the two limits, by the literal rule.
  - By the maintainer, 16 December 2026: the band criterion decides a model's
    default; the $D_1$ limit stays at 0.008; and the reference check's part of
    the measuring script goes into the tree (*Criteria* and *How the replay was
    run*).
  - Not decided here: the default of each model (Q2), which Phase 3 sets after
    the propagated checks.
- **Sources checked:** none in this phase.
- **Cost:** 11 files. Counted over the phase's commits, so a line rewritten
  twice counts twice: 189 lines added and 36 removed under `src`, 437 and 33
  under `tests`, 98 and 35 in the guide and the changelog fragment, and the
  research script of 578 lines. The atomic calls ran on shared machines at no
  charge.
- **Open questions:**
  1. *The default of each model.* Ruled on 16 December 2026: the band criterion
     decides it (*Criteria*). What is left is the propagated check of each model
     (Phase 3).
  2. *Whether the 40 fs windows on the stored fields count for the $D_1$ limit.*
     Ruled on 16 December 2026: they do not, and the limit stays at 0.008.
  3. *What makes the ultraviolet current depend on where the window starts*
     ([#1030](https://github.com/LupoLab/solprop/issues/1030); the implementer,
     with the provider for haCC(1)).
  4. *Whether the measuring script goes into the public tree, and where.* Ruled
     on 16 December 2026: the reference check's part does, under
     `scripts/research/`.
  5. *The term under argon's production Kerr policies* (Phase 3's propagated
     checks).
- **Handoff:** Phase 3 starts from an opt-in term with a warning, and from the
  ruling that the band criterion decides each model's default once its
  propagated check passes. The allowance on the norm is
  provisional: when the provider's issue 90 is closed it goes back towards the
  helium figure, and `CONTINUATION_NORM_FLOOR` follows it. The haCC(1) preset
  does not complete a 25 fs pulse at $8\times10^{14}$ W/cm² (the provider's
  issue 89), which limits the propagated helium check of section 7.4 to fields
  it completes.

### Phase 3 — Propagation and the default

- **Scope:** phase 3 of §11, from 2026-12-16. Implemented by Claude Fable 5.2 for
  John Travers, who authorised the argon runs that day. The entry was begun
  before any of them had produced a number, and each part says when it was set.
  Commits `d07a84789`, `04f7b0ca4`, `d9a9bc826`, `f6bacab3e`, `f33dc0c4d`,
  `aaad50ef3`, `87f541cbb`, `882ffc6c6`, `6a7feb662`, `9b5b3eb4d` and
  `ca1078203`, and the commit that answers the review of 23 December 2026.
- **The argon runs** are those of SEP 56's Phase 4, whose record lists them with
  their segment, versions and hardware: windows of 40, 60 and 80 fs with the term
  off and on, and the 60 fs run with the term at half the controller's tolerance
  ($5\times10^{-4}$). They are scored as section 7.4 says: the relative
  difference of the exit spectra over the band, over 125 to 200 nm and above
  900 nm; for 60 fs against 80 fs, in each band, the sensitivity with the term
  must not be above its value without by more than the noise floor. The 40 fs
  runs and the source work of SEP 56's check 7, with the term off and on, are
  reported.
- **Deviations:** section 7.4 has the noise floor measured first. It is run beside
  the others, 75 hours each, and all were fixed before any result. It is one
  pair, at 60 fs with the term. Three more are recorded where they arise below:
  the wider lattice of the helium check, the source work evaluated afresh, and
  the norm-rise warning, which judges a mean where section 5 and Q4 have one
  evaluation's value.
- **The helium and single-active-electron runs** (authorised by the maintainer on
  21 December 2026, and fixed here before any of them has produced a number).
  The segment is SEP 20's L6, as SEP 26 ran it: the capillary of SEP 20's
  section 2 from the rate parent's saved plane at 3.969 m to the exit at 4.05 m,
  six field-scale rows, a controller tolerance of $10^{-2}$, a 5 fs taper.
  haCC(1) is the provider's preset in its fast variant with the response lattice
  refined eightfold, as in SEP 26. The single-active-electron model is the
  configuration of Phase 2's reference check (refined 32 times, scale 1.537).
  For each model: windows of 60 and 100 fs with the term off and on, and the
  60 fs run with the term at half the controller's tolerance. solprop is at
  commit `40cb9529`, the provider at `302e6de`, each run on 16 cores of an
  AMD EPYC 7763.
  - *Scoring.* $\lVert a-b\rVert_B/\lVert b\rVert_B$ of the exit spectra, the 60 fs
    run against the 100 fs run, over the whole band, 90 to 200 nm and above
    0.9 µm; the noise floor is the same quantity for the tolerance pair. For
    haCC(1) the criterion is section 7.4's as written, against SEP 26's figures
    under the hold. The hold is also run again here, because the code has
    changed since those figures; its values are reported beside them with the
    verdict against them as well, and if the two verdicts differ the maintainer
    decides. For the single-active-electron model "the helium criterion" is
    read as the same rule against that model's own hold, which is run here:
    SEP 26 has no 100 fs run of it.
  - *The launch field.* SEP 20's stored parent is in an output schema that this
    release no longer reads through its own reader. Its saved plane is read from
    the file's field array directly. The relation of that array to the spectrum
    is taken from a parent computed again with this release on the same pump and
    settings, where it is checked to rounding. That parent is $4.1\times10^{-3}$
    from the stored one at the launch plane and $4.9\times10^{-7}$ at the
    entrance; the launch is the stored plane.
  - *The lattice.* The time grid has 1024 samples, as SEP 20's had. The size
    rule of this release would take 768 for the same request, so the grid is
    built with the power-of-two rule.
  - *Deviation: section 7.4's helium check cannot be run as written.* Section 5
    refuses a continued source whose window does not lie inside the plateau of
    the lattice's temporal collar. L6's lattice is a 60 fs request, so its
    plateau is 60 fs: the 60 fs window lies in it exactly and runs, and the
    100 fs window with the term is refused at translation. Section 7.4 asks for
    both on that lattice. The refusal was met when the run was submitted; the
    build check before submission had covered only two of the ten cases. What
    follows was fixed on 21 December 2026 before any helium number was read
    (only the runs' completion and wall times had been).
    - *On L6's lattice* the two runs under the hold, the 60 fs run with the term
      and its tolerance pair are kept and reported: the hold's sensitivity beside
      SEP 26's figures, and the term against the hold at 60 fs. No criterion is
      evaluated there.
    - *The criterion is evaluated on a wider lattice:* the same case with a
      100 fs request (2048 samples at the same spacing, the period doubled), on
      which the 100 fs window lies in the plateau. The launch is the same plane
      of the rate parent computed on that lattice with this release. The runs
      are the same five for each model. In each band the sensitivity with the
      term (60 fs against 100 fs) must not be above its value under the hold on
      the same lattice by more than that lattice's noise floor. SEP 26's figures
      are not the reference there: they belong to L6's lattice.
    - *The single-active-electron runs* are made on the wider lattice only.
    - The maintainer ruled on 21 December 2026 that the wider lattice stands in
      for section 7.4's helium and single-active-electron checks.
- **Results for helium haCC(1)** (run and scored on 21 December 2026). The nine
  runs that translate reached the exit: eight steps with none rejected at
  $10^{-2}$, nine at half of it, 36 to 58 minutes each on 16 cores. The eight
  steps are at the same positions in every run at $10^{-2}$, because the
  controller's growth limit sets them on this short segment. A difference
  between two windows is therefore a difference of the source alone. The
  half-tolerance run takes the last 5.5 cm in three steps where its pair takes
  two. Relative differences of the exit spectra, in percent:

  | Lattice | Comparison | Whole band | 90 to 200 nm | 0.9 to 1.6 µm |
  |---|---|---|---|---|
  | L6's | noise floor (60 fs with the term) | 0.193 | 1.989 | 0.112 |
  | L6's | hold, 60 fs against 100 fs | 0.0907 | 0.0872 | 0.1311 |
  | L6's | term against hold, both at 60 fs | 0.0870 | 0.0577 | 0.1278 |
  | L6's | term at 60 fs against hold at 100 fs | 0.0082 | 0.0303 | 0.0070 |
  | wider | noise floor (60 fs with the term) | 0.193 | 1.986 | 0.114 |
  | wider | hold, 60 fs against 100 fs | 0.0473 | 0.1342 | 0.0878 |
  | wider | term, 60 fs against 100 fs | 0.0098 | 0.0463 | 0.0098 |
  | wider | term against hold, both at 60 fs | 0.0505 | 0.0904 | 0.0872 |
  | wider | term against hold, both at 100 fs | 0.0187 | 0.0131 | 0.0221 |

  - *The hold on L6's lattice* gives SEP 26's figures (0.091%, 0.087%, 0.131%)
    to the digits that SEP states.
  - *Verdict: the criterion is met* on the wider lattice in each band, and
    without its allowance: the sensitivity with the term is 4.8, 2.9 and 9.0
    times smaller than under the hold on the same lattice. It is also below
    SEP 26's three figures. The factors compare runs that share their step
    positions, so the step sequence does not enter them. The noise floor is
    what a change of that sequence does, and measured by it neither sensitivity
    is resolved; the guide states the result that way.
  - *The noise floor is larger than what it is meant to bound:* two to four
    times the hold's sensitivity over the band and 15 to 23 times it at 90 to
    200 nm. It
    measures a change of the step sequence, not scatter between runs with the
    same steps. With that allowance the criterion as written would also have
    passed a term that made the ultraviolet sensitivity ten times worse, so the
    verdict above does not lean on it.
  - *The band above 0.9 µm* is SEP 20's, 0.9 to 1.6 µm. A first scoring here
    took every wavelength above 0.9 µm and read 0.200% for the hold on L6's
    lattice; the band was corrected on that evidence.
  - *Warnings.* The 100 fs run with the term raised the norm-rise warning at
    its last evaluation: 0.0093 against the limit of 0.008, on the third node
    from the axis, whose escaped norm is 1.6% of the axis node's. Over that
    run's evaluations the same node reads from -0.0004 to 0.0093 and the axis
    node from -0.0030 to 0.0007. At 100 fs the pulse has long passed, so this
    is the scatter of the diagnostic on a weakly ionised node and not an atom
    that is still ionising. No 60 fs run raised it (largest value 0.0021 on the
    nodes that count). The late-field diagnostic is at most 0.006. The 100 fs
    runs lie outside the 60 fs window the provider's preset was tested for, and
    their records are flagged so. On L6's lattice every run also warned that the
    launch reaches the edge of the time window (root guard occupancy
    $1.03\times10^{-3}$ against a budget of $10^{-3}$); no run on the wider
    lattice did.
- **Results for the single-active-electron model** (run on 21 and 22 December
  2026 on the wider lattice, scored on 22 December). The five runs reached the
  exit with the same step positions as the haCC(1) runs, none rejected, in 1.7
  to 3.0 hours each on 16 cores. Relative differences of the exit spectra, in
  percent:

  | Comparison | Whole band | 90 to 200 nm | 0.9 to 1.6 µm |
  |---|---|---|---|
  | noise floor (60 fs with the term) | 0.193 | 2.054 | 0.108 |
  | hold, 60 fs against 100 fs | 0.0447 | 0.1138 | 0.0785 |
  | term, 60 fs against 100 fs | 0.0117 | 0.0376 | 0.0123 |
  | term against hold, both at 60 fs | 0.0468 | 0.0828 | 0.0807 |
  | term against hold, both at 100 fs | 0.0173 | 0.0120 | 0.0205 |

  - *Verdict: the criterion is met* in each band against this model's own hold,
    and without the allowance: the sensitivity with the term is 3.8, 3.0 and 6.4
    times smaller. The noise floor is again far above what it bounds.
  - *Warnings.* None from the continuation: the norm-rise value that the rule
    takes is at most 0.0030 (100 fs) and negative at 60 fs; the late-field value
    is at most 0.004.
- **Results for argon, section 7.4's criterion** (scored on 21 December 2026 from
  the six window runs and the tolerance pair, all at the exit of SEP 56's
  segment at 2.6 m). Relative differences of the exit spectra, in percent:

  | Comparison | Whole band | 125 to 200 nm | Above 900 nm |
  |---|---|---|---|
  | noise floor (60 fs with the term) | 0.192 | 0.527 | 0.106 |
  | hold, 60 fs against 80 fs | 19.05 | 1.346 | 29.55 |
  | term, 60 fs against 80 fs | 1.164 | 1.259 | 1.254 |
  | hold, 40 fs against 80 fs | 29.23 | 2.238 | 38.69 |
  | term, 40 fs against 80 fs | 2.284 | 1.707 | 2.438 |
  | term against hold, both at 60 fs | 42.56 | 0.303 | 32.72 |
  | term against hold, both at 80 fs | 38.43 | 0.214 | 28.87 |

  - *Verdict: the criterion is met* in each band, and without its allowance. The
    sensitivity to the window falls by a factor of 16 over the band and 24 above
    900 nm. At 125 to 200 nm it is 1.26% against 1.35%, the same within the
    noise floor: the term changes that band by 0.2 to 0.3%, less than the
    window does.
  - *The band above 900 nm* is every longer wavelength of the lattice. Ending it
    at 4 µm, the long edge of SEP 56's propagation band, changes no figure by
    more than 0.001 of a percentage point.
  - *The diagnostics* over every evaluation of the runs with the term. The
    norm-rise value that the warning rule takes is above its limit of 0.008 in
    460 of 524 evaluations at 40 fs (largest 0.158), 257 of 527 at 60 fs
    (largest 0.041) and 250 of 527 at 80 fs (largest 0.058). It does not fall
    from 60 to 80 fs, and the largest values sit on the outermost node that
    counts, whose escaped norm is $10^{-5}$ to $5\times10^{-5}$, just above the
    floor. On the axis node it is above the limit in 261, 80 and 78 evaluations
    and takes both signs. The late-field value never passes its limit of 0.25
    (largest 0.249 at 40 fs, 0.174 at 60 and 80 fs). With the helium warning
    above, this says that at 60 fs and longer the norm-rise warning as it stands
    reports the scatter of weakly ionised nodes more than a window that ends too
    early. The limit stays at 0.008 as ruled on 16 December 2026; the evidence
    is here for the maintainer's review of that ruling.
- **Deviation: the source work is not formed from the archives** (set on
  22 December 2026, before any work figure existed). SEP 56's Phase 4 record
  takes it from the archives of the two 60 fs argon runs. An archive of a run
  with a drive band holds the field that drove the atom, which is the pulse
  with its content tapered away between 137 and 124.5 nm, and the work is
  measured against the whole field. It is evaluated afresh instead.
  - *The evaluations.* One atomic evaluation at each saved plane of the two
    finished runs (71 planes, 2 cm apart), launched from that plane's stored
    spectrum with the run's own settings. The output holds every accepted step
    (527 planes), and the 71 at the 2 cm spacing are taken. The evaluations run
    on the reference backend, whose assembly the native CPU build shares: only
    there does a run call the assembly through the functions the measurement
    wraps. The quantity is that of SEP 56's
    Phase 3: $2\,\mathrm{Re}\langle A,S\rangle/\langle A,A\rangle$, the
    fraction of the pulse energy the source adds per metre, with $A$ the modal
    spectrum of the evaluation and $S$ the projected source with the Kerr
    complement's polarisation set to zero. At the planes of the run with the
    term it is formed twice from the same atomic result: with the continuation
    array, and with that array set to zero, which is the held source (the
    projection refuses a continued source that is given no array). It is also
    split over 125 to 200 nm, 200 to 900 nm and above 900 nm.
  - *The substitution was checked on the first evaluations* (22 December 2026,
    a trial of two planes of each run). At the launch plane the two runs have
    the same field, and there the zeroed figure of the run with the term equals
    the figure of the run without it in every digit ($-0.0936741589$ per metre
    over the band).
  - *The sum* is the trapezoid rule over the planes. Its quadrature estimate is
    its difference from the same rule on every other plane. It is set beside
    $\ln(E/E_K)$ at the exit, with $E_K$ the energy of the Kerr-only run from
    the same launch, which has the same linear loss for the same spectrum. Over
    2 cm SEP 56's Phase 3 compared the sum with the relative change itself; over 1.4 m
    the rate integrates to the logarithm.
  - *No criterion,* as section 7.4 says. What had been read before this was
    fixed: the runs' energies against the Kerr-only run at the exit, 33.50%
    lower without the term and 33.58% lower with it.
- **The source work** (evaluated on 22 and 23 December 2026; all 71 planes of
  both runs). The figures are fractions of the pulse energy, summed over the
  1.4 m segment; a negative figure is energy the atom takes from the field.
  The whole band is the whole lattice. Beside the three bands it holds the
  wavelengths below 125 nm, where the field has $6\times10^{-6}$ of its energy
  at the exit and each source's work sums to $+0.00089$ (between $-0.0002$ and
  $+0.0027$ per metre), so the three columns do not add up to the first.

  | Source, and the field it is evaluated on | Whole band | 125 to 200 nm | 200 to 900 nm | Above 900 nm |
  |---|---|---|---|---|
  | Held, on the run without the term | $-0.40980$ | $+0.01971$ | $-0.33407$ | $-0.09633$ |
  | Continued, on the run with the term | $-0.41156$ | $+0.01973$ | $-0.32771$ | $-0.10447$ |
  | Held, on the run with the term | $-0.41024$ | $+0.01973$ | $-0.32396$ | $-0.10689$ |
  | The term alone (second row less third) | $-0.00132$ | $+2\times10^{-7}$ | $-0.00375$ | $+0.00243$ |
  | Quadrature estimate, largest of the rows | $0.00006$ | $0.00009$ | $0.00012$ | $0.00015$ |

  - *The sign.* The whole-band rate is negative at every plane for all three
    sources, between $-0.51$ and $-0.081$ per metre: the atom takes energy from
    the pulse throughout, and nowhere adds to it. Within a band the rate has
    both signs, since the source also moves energy between bands: over 125 to
    200 nm it lies between $-0.049$ and $+0.108$ per metre and sums to $+0.020$,
    the ultraviolet that the atom generates.
  - *What the term changes.* On the same field it takes a further 0.0013 of the
    pulse energy, 0.3% of the sum: 0.0037 more from 200 to 900 nm, and 0.0024
    less from above 900 nm. The ultraviolet's work is unchanged to
    $2\times10^{-7}$. The two runs' sums differ by $-0.00175$; the other
    $-0.00043$ is the held source on the two runs' different fields.
  - *Beside the energy.* $\ln(E/E_K)$ at the exit is $-0.40790$ without the
    term and $-0.40921$ with it, a difference of $-0.00130$ between the runs
    where the sums differ by $-0.00175$: the energies bear out the term's own
    $-0.0013$ to within 0.0005, a third of it, and no better. Each sum is below its
    logarithm, by 0.00190 without the term and 0.00235 with it, about 0.5% of
    the sum and 30 to 38 times its quadrature estimate, so the quadrature does
    not account for it. The gap grows along the segment, from under
    $3\times10^{-5}$ at the plane 20 cm after the launch. The comparison is not a closed balance:
    $\ln(E/E_K)$ also holds whatever else differs between a run and the
    Kerr-only run, chiefly the linear loss of two different spectra. The
    Kerr-only run loses 0.1918 over the segment in the logarithm; a run's own
    energy change less its source work is 0.1899 without the term and 0.1894
    with it, 1.0% and 1.2% smaller. The step error does not explain the gap:
    halving the tolerance moved the exit energy by $1.6\times10^{-4}$ in the
    logarithm. The gap was not separated further.
  - *Cost.* An evaluation took a median of 21 minutes with the term and 22
    without, on 16 cores of a node with two AMD EPYC 7763 processors that other
    jobs shared; these are costs, not timings. The script and the per-plane
    records are kept with the campaign's records, not in this repository.
- **The benchmark (section 7.5).** One evaluation's assembly on a manufactured
  result: six radial nodes, an 8192-sample response lattice (257 frequencies),
  one mode, a 60 fs window with the native remainder. The functions timed are
  those a backend calls: `atomic_sources`, `atomic_edge_source` and
  `atomic_continuation_source` (the assembly), and `project_atomic_sources`.
  - *How.* On an Apple M5 Max laptop under other load (a load average of 5 on
    18 cores), one thread, Python 3.14.5, NumPy 2.5.2, SciPy 1.18.1, commit
    `aaad50ef3` with a clean tree. As [benchmarks.md](../../benchmarks.md) asks
    of a busy machine, it is a same-process comparison whose ratios are read:
    300 rounds after 20 warm-up rounds, the variants called in rotating order
    within each round, and the held source timed twice per round for the A/A
    ratio. Medians, with the 5th to 95th percentile of the projection. A
    second run gave every ratio again to 0.014.

    | Variant | assembly (ms) | projection (ms) | evaluation (ms) | ratio to held |
    |---|---|---|---|---|
    | held | 0.21 | 0.39 (0.37 to 0.46) | 0.60 | 1 |
    | held, timed again | 0.21 | 0.38 (0.37 to 0.45) | 0.59 | 0.99 |
    | continued | 0.39 | 1.35 (1.30 to 1.47) | 1.74 | 2.89 |
    | continued, without the alias diagnostic | 0.39 | 0.64 (0.62 to 0.73) | 1.03 | 1.72 |
    | continued, without its diagnostic entry | 0.39 | 0.52 (0.50 to 0.62) | 0.91 | 1.51 |

  - *Reading.* At this size the term adds 1.1 ms to an evaluation: 0.3 ms for
    the term, 0.1 ms for its record by band and by node, and 0.7 ms for the
    alias diagnostic, which Phase 1 left to be timed. An atomic call at six
    nodes takes minutes (about eight for the argon preset on 16 cores of an
    AMD EPYC 7763), so the diagnostic stays at every evaluation.
  - *The script* is not in the tree. It builds the case with
    `tests/edge_source_cases.py` and removes a diagnostic by replacing the
    module's function for the duration of the call.
- **The default (Q2).** `continuation=None` now resolves to
  `"escaped_electrons"` for argon TDCIS, helium haCC and the
  single-active-electron model (`_CONTINUATION_DEFAULT` in
  `src/solprop/nonlinear/tdse.py`).
  - *The grounds.* Section 7.4's criterion is met by the three models (above).
    Of section 7.3, the band criterion decides and the ultraviolet figures are
    reported, by the maintainer's ruling of 16 December 2026; the 60 fs
    windows met the band tolerance in all six cases of the reference check and
    on the stored fields (Phase 2). Section 7.3 as written is met by no model
    (Phase 2): its ultraviolet criterion fails at each model's higher
    intensity, and its 40 fs criterion fails for every model, so a 40 fs
    window is not an accepted window on this evidence. The default rests on
    that ruling and on section 7.4, not on section 7.3 as written. The message
    of commit `87f541cbb` and the docstring it added said that the models had
    met the criteria of both sections; the docstring is corrected, and the
    message stands as it was written.
  - *haCC(5) takes the default without a check of its own.* A choice of this
    phase, which the maintainer confirmed on 23 December 2026 after the
    review of this phase had marked it as needing his decision. Q2 sets the
    default per model whose
    criteria pass, and every haCC check here used haCC(1). The default is keyed
    by the model family, and haCC(5) has the same record, closure and binding;
    it was not run because one of its propagations costs several times
    haCC(1)'s.
  - *A basis that cannot form the term keeps the held source* (a choice of this
    phase). A coupled-channel basis in the velocity gauge, or with a gauge
    radius below the fourth radial edge, leaves no closure sphere, and Part I
    refuses the term for it by name. With the term the default, `None` resolves
    to `"none"` for such a basis, so that its default declaration still works.
    Asking for the term by name is refused as before, and the resolved value is
    recorded either way.
  - *What the default brings with it.* The collar rule of section 5 now applies
    to a default window. A window of the default duration, the request's
    `trange`, spans the collar's plateau exactly, so the default configuration
    is admitted; this was also tried on 36 lattices (both transform sizings,
    durations of 40 to 300 fs, three bands). A window longer than the requested
    time range, which the held source admits (SEP 20's 100 fs reference on a
    60 fs grid), is now refused unless `continuation="none"` is named. A
    provider that does not return the escaped norm is refused at preparation
    for every windowed run at the default.
  - *Tests.* The tests written for the held source now name it
    (`continuation="none"`, or `HELD_WINDOW` of `tests/hacc_cases.py`) and are
    otherwise unchanged, with their pinned identities and figures. New
    assertions: the default's resolution for each model and its fall-back
    (`tests/nonlinear/test_tdse_spec.py`), the refusal of a default window
    longer than the plateau (`tests/translate/test_tdse_window.py`), the
    capillary entry's resolved window (`tests/driver/test_tdse_entry.py`) and
    two pinned identities of default windows
    (`tests/translate/test_tdse_contract.py`).
  - *What was run.* On the laptop, the test folders of the declaration, the
    translation, the output and the service, and the TDSE files of the
    backends and the driver, about 5,300 tests, with the lint, format, type,
    docstring, release-note and size checks. The whole suite and the coverage
    gate are the pull request's. The three installed-provider files were not
    rerun: two now name the held source and resolve to the window they had
    before, and the third was not changed.
  - *The manual.* The guide's subsection on the continued source (the default,
    the propagated comparison with its noise floors, and how the two
    diagnostics are judged), its limitation on the atomic window,
    the primer's paragraph, and the release-note fragments.
- **The norm-rise warning judges a mean** (ruled by the maintainer on
  22 December 2026, on the evidence of *The diagnostics* above and of this
  entry; the limit stays at 0.008). The maintainer confirmed the count of 128
  and the mean over the last evaluations the same day, after they were
  implemented.
  - *A deviation from section 5 and Q4.* Section 5 warns when $D_1$ is above
    its threshold, and Q4 derived 0.008 from single evaluations on single
    nodes (the largest that met a criterion, 0.0079). The rule below holds
    another statistic to that number: a mean over nodes and over evaluations.
    The limit was kept by the maintainer's ruling and was not derived again
    for the mean.
  - *Why the rule of Phase 2 warned at every window.* That rule took the largest
    $D_1$ among the judged nodes of one evaluation. On the axis node of the
    argon runs the escaped norm moves by about 1% (0.2 to 0.8% rms) over the
    last 12 fs of the window, with periods of 3 to 6 fs and little trend: the
    late field is 0.17 of its largest value, and norm crosses the closure
    sphere both ways. A 5 fs taper samples that movement, so one evaluation's
    $D_1$ takes both signs and its size does not fall from 60 to 80 fs.
  - *The mean over the nodes.* Weighted by $n(t_w)$, the mean of $D_1$ over the
    judged nodes is the share of their summed norm that arrived through the
    taper, and a node weighs as the term it carries. It is above 0.008 in 273
    of 524 evaluations at 40 fs, 73 of 527 at 60 fs (72 if every node is
    weighed and not the judged ones alone) and 69 of 527 at 80 fs
    (the Phase 2 rule: 460, 257 and 250). Over each run its mean is 0.0092,
    0.0013 and 0.0030, and its scatter between evaluations 0.013, 0.0066 and
    0.0052. On the helium and single-active-electron runs it is never above
    0.0018.
  - *The mean over evaluations, and how many.* The proposal put to the
    maintainer was the mean over a run from its eighth evaluation on, which
    warns at the eighth evaluation of the 40 fs argon run and never in the
    others (largest 0.0021 at 60 fs, 0.0045 at 80 fs). Checked on the stored
    records before it was written, that count does not hold for a run that
    starts elsewhere along the fibre, as a resumed run does. The scatter is
    slow: at 60 and 80 fs its correlation is 0.2 to 0.75 after 28 evaluations
    (7 cm of fibre) and gone after 112. Of every eight evaluations in a row, the mean of 48 runs
    in 520 passes the limit at 60 fs and of 36 at 80 fs; of every 64 in a
    row, 11 in 464 at 60 fs (17 in 533 at half the tolerance) and none at
    80 fs; of every 128 in a row, none (largest 0.0072 at 60 fs, 0.0074 at
    half the tolerance, 0.0059 at 80 fs), while 245 of 397 do at 40 fs. The
    count is therefore 128, the smallest power of two that separates the
    windows that met the criterion of section 7.4 from the 40 fs window
    (`CONTINUATION_NORM_RISE_EVALUATIONS`). It is a number of evaluations and
    not a length: these runs make one evaluation per step and 375 per metre,
    so 128 are 0.34 m of fibre here.
  - *The last 128, and not the run so far* (a choice of this phase, confirmed
    by the maintainer with the count above). A mean over the whole run
    dilutes a rise that comes late, when a pulse has lengthened along the
    fibre: after $k$ evaluations without a rise it takes $k$ more at twice the
    limit to pass it. A mean over the last 128 takes 65, whatever came before,
    and holds 128 numbers.
  - *What the rule is now* (`_flag_continuation` of
    `src/solprop/driver/tdse.py`). The nodes that are judged are those of
    Phase 2. $D_2$ is judged as before, the largest among them at every
    evaluation. $D_1$ is their mean weighted by $n(t_w)$, then the mean of
    that over the last 128 evaluations, against 0.008, and it is not judged
    before the binding has made 128; an evaluation with no judged node is not
    counted. Each diagnostic still warns once per binding, and a resumed run
    starts its mean again. The execution metadata gains
    `continuation.norm_rise`, the present mean and the number of evaluations
    it is over, so that a run too short to be judged still reports its value.
  - *What it gives up.* A run of fewer than 128 evaluations is not judged on
    $D_1$: the helium and single-active-electron runs of this phase make 9 or
    10 each (their means are within 0.0023 of zero). The single calls of the
    replay are one evaluation each, so the short single-active-electron
    windows that $D_1$ found there (0.021 to 0.13, Phase 2) would not be
    warned of by it in a single call; all of them have $D_2$ of 0.57 or more
    and are warned of by the field. The 40 fs argon run is warned of at its
    128th evaluation, 0.33 m into a 1.4 m segment, and not at its first.
  - *Replayed.* The stored per-node records of every run of this phase with
    the term were passed, in the order they were made, through the new
    method itself. The 40 fs argon run warns once, at its 128th evaluation
    (mean 0.0105, at 1.53 m). The 60 fs run, the same at half the tolerance
    and the 80 fs run do not warn, and neither does any helium or
    single-active-electron run. No run warns on the field. This checks the
    implementation and not the rule. The count was chosen on these same argon
    records as the smallest power of two that separates the windows (64 does
    not, and 256 would too), so that the 60 and 80 fs runs do not warn holds
    by construction. The margin at 60 fs is 8 to 10%: the largest mean of 128
    is 0.0072, and 0.0074 at half the tolerance, against 0.008 (0.0059 at
    80 fs).
  - *Tests* (`tests/driver/test_tdse_continuation_binding.py`): the warning at
    the 128th evaluation and not before, with the recorded mean; the weights
    over the nodes; a rise that comes after a long start without one; a rise
    and a fall that offset each other; that an evaluation with no judged
    node is not counted; and the field's diagnostic at the first evaluation.
    All but the first shorten the span to eight evaluations.
- **Delivered:**
  - `src/solprop/nonlinear/tdse.py`: the default per model and its fall-back.
  - `src/solprop/driver/tdse.py`: the norm-rise warning on a mean, with
    `CONTINUATION_NORM_RISE_EVALUATIONS`, and the record's `norm_rise` entry.
  - Tests: `tests/nonlinear/test_tdse_spec.py`,
    `tests/translate/test_tdse_window.py`,
    `tests/translate/test_tdse_contract.py`, `tests/driver/test_tdse_entry.py`
    and `tests/driver/test_tdse_continuation_binding.py`; the tests of the held
    source under `tests/backends`, `tests/driver`, `tests/nonlinear` and
    `tests/translate` now name it, with `HELD_WINDOW` of `tests/hacc_cases.py`.
  - `docs/guide/media/tdse.md`, `docs/primer/ionisation.md` and the three
    fragments `changelog.d/sep60-*.md`.
  - This entry: the propagated checks of three models, the benchmark and the
    source work.
- **Verification:**
  - *The default* (`87f541cbb`): as *What was run* above says.
  - *The warning* (`6a7feb662`): on the laptop, the TDSE files of the driver,
    the backends' continuation file and the SEP tests (846 passed), with the
    lint, format, type, docstring, spelling, release-note and size checks. The
    pull request's checks on that commit all passed: the whole suite on every
    lane and the coverage gate.
  - *The pull request's checks on `882ffc6c6`* failed in two jobs, both in one
    test of the output callbacks that fails now and then
    ([#934](https://github.com/LupoLab/solprop/issues/934)) and that this
    phase does not touch.
  - *The review's changes:* the files they touch were run on the laptop, and
    the rest is the pull request's.
  - *Figures.* The independent review recomputed the tables of section 7.4
    for the three models and the source work from the runs' files, and
    compared the norm-rise and benchmark figures with the stored summaries
    (Part III).
  - *Not verified:* haCC(5) with the term; the installed-provider tests under
    the default, which were not rerun (every propagated run of this phase
    names its continuation); the documentation build, which is the pull
    request's.
- **Sources checked:** none in this phase.
- **Cost:** 24 files. Counted over the phase's commits before the review, so a
  line rewritten twice counts twice: 124 lines added and 67 removed under
  `src`, 269 and 67 under `tests`, 108 and 42 in the guide and the primer, and
  435 and 38 in this document. The source work took 57 hours of 16-core jobs
  and the single-active-electron runs 1.7 to 3.0 hours each on 16 cores; the
  argon runs' times belong to SEP 56's Phase 4 record. All ran on shared
  machines at no charge.
- **Open questions:**
  1. *Whether haCC(5) keeps the continued source as its default without a
     check of its own.* Ruled on 23 December 2026: it does.
  2. *What makes the ultraviolet current depend on where the window starts*
     ([#1030](https://github.com/LupoLab/solprop/issues/1030)), carried from
     Phase 2. The implementer, with the provider for haCC(1).
  3. *What the source work leaves beside the energy:* 0.002 of the pulse
     energy over the segment, taken above as mostly the linear loss of two
     different spectra and not separated. It bears on no criterion.
     Moved to [#1072](https://github.com/LupoLab/solprop/issues/1072).
  4. Closed here. Phase 2's first question, the default, is set. Its fifth,
     the term under argon's production Kerr policies, is answered for
     `optmat_complement`, which every argon run of this phase used;
     `optmat_cubic` was not propagated with the term.
- **Handoff:** the continued source is the default for the three models, with
  a warning that judges the field at every evaluation and the norm's rise as a
  mean of 128. SEP 56's Phase 4 reports the same argon runs for its own
  checks. What remains for Final is the maintainer's review and the commit
  that sets the status and moves this document.
- **Completion (2026-12-24).** The maintainer merged pull request
  [#1029](https://github.com/LupoLab/solprop/pull/1029) into the branch of
  SEP 56's pull request #986 and asked for Final; this commit sets it, on that
  branch, so the SEP and its code reach `main` together when that pull request
  is merged.
  - *Which models passed* (section 11). Section 7.4's criterion is met by
    argon TDCIS, by helium haCC(1) and by the single-active-electron model,
    and each has the continued source as its default. haCC(5) has that default
    by the maintainer's ruling, without a check of its own. Section 7.3 as
    written is met by no model; the default rests on the ruling of 16 December
    2026 and on section 7.4 (*The default*, above).
  - *Both backends.* `numpy_ref` and the native CPU build share the host
    module that forms the term, and Phase 1's tests cover both.
  - *Open questions, now issues.* The ultraviolet current's dependence on
    where the window starts:
    [#1030](https://github.com/LupoLab/solprop/issues/1030). What the source
    work leaves beside the energy:
    [#1072](https://github.com/LupoLab/solprop/issues/1072). The cases not run
    (argon with `optmat_cubic` in a propagation, the installed-provider tests
    under the default, haCC(5) with the term):
    [#1073](https://github.com/LupoLab/solprop/issues/1073).
  - *Not done by this commit:* the documentation build and the whole suite,
    which are the pull request's checks.

## Part III — History

- 2026-12-15: Drafted, after the window comparison of SEP 56 showed the infrared
  source to depend on the window and an offline test of the term on its first
  evaluation. Tracking issue: [#1025](https://github.com/LupoLab/solprop/issues/1025).
- 2026-12-15: Independent AI review of Part I by Opus 5.5 (R1 to R12, below), and
  the drafting agent's response with the revisions to Part I.

- 2026-12-15: Reviewed by John Travers (human), who read Part I and accepted it,
  with these decisions: the order of Q5 as recommended; the term on by default where
  it passes (Q2); and a 40 fs window to be accepted under it, at the tolerances of
  section 7.3 (1.5% and 3%), with the right reserved to depart from them on the
  numerical results. He also asked why the single-active-electron model was refused.
- 2026-12-15: Revised for those decisions before the freeze: the 40 fs criterion,
  Q2, Q5 and Q6, and the single-active-electron model brought into scope (Q7), since
  the refusal had rested on a wrong statement. The last change was made after the
  maintainer's reading; merging the pull request is his acceptance of it. Accepted.
- 2026-12-15: Phase 1 implemented (Part II); status In progress. Independent AI
  review of the implementation by Opus 5.5 (I1 to I15, below) and the implementing
  agent's response. Not yet reviewed by the maintainer.
- 2026-12-16: Phase 2 implemented (Part II): the provider's norm, the replay of
  section 7.3 and the warning. The criteria of section 7.3 are not all met, and
  the default of each model waits for the maintainer's ruling in Phase 3.
- 2026-12-16: Independent AI review of Phase 2 by Opus 5.5 (P2-R1 to P2-R15,
  below) and the implementing agent's response. Not yet reviewed by the
  maintainer.
- 2026-12-16: The maintainer ruled on the three questions that Phase 2 left him
  (Part II, *Criteria* and *Open questions*): the band criterion decides a
  model's default, with the ultraviolet figures reported beside it; the 40 fs
  windows on stored fields do not count for the norm-rise limit, which stays at
  0.008; and the reference check's part of the measuring script goes into the
  tree. He has not yet reviewed the implementation.
- 2026-12-16: The maintainer authorised the propagated argon runs. They were
  fixed before any produced a number (Part II, Phase 3, and SEP 56's Phase 4).
- 2026-12-21: The maintainer authorised the propagated runs for helium haCC(1)
  and the single-active-electron model. They were fixed before any produced a
  number (Part II, Phase 3).
- 2026-12-21: Section 7.4's helium check cannot be run as written (section 5's
  collar rule refuses the 100 fs window with the term on L6's lattice). The
  maintainer ruled that the same check on a lattice with a 100 fs request stands
  in for it, for helium and for the single-active-electron model (Part II,
  Phase 3).
- 2026-12-22: The three models met section 7.4's criterion, and the continued
  source became each model's default (Part II, Phase 3).
- 2026-12-22: The maintainer ruled that the norm-rise warning judges a mean
  weighted by the escaped norm, with the limit unchanged, and confirmed the
  mean over the last 128 evaluations.
- 2026-12-23: The source work of the two 60 fs argon runs was evaluated and
  recorded. Independent AI review of Phase 3 by Opus 5.5 (P3-R1 to P3-R13,
  below), and the implementer's response.
- 2026-12-23: The maintainer ruled that haCC(5) keeps the continued source as
  its default without a propagated check of its own (Part II, Phase 3).
- 2026-12-24: The maintainer merged pull request #1029 into the branch of
  SEP 56's pull request #986 and asked for Final. Status set to Final, the
  open points moved to issues #1072 and #1073, and this document moved to the
  archive (Part II, Phase 3, *Completion*).

### AI review — 2026-12-15

Reviewer: Opus 5.5 (AI), in a context of its own, reading the draft, SEP 0, SEP 20,
SEP 26, SEP 56, the guide and the modules named in section 3. It changed nothing.
What it verified: the signs and units of section 4.2 by its own derivation; the
weight $g^2$ in the code (the drive is gated in `solprop.driver.tdse`, the source in
`solprop.backends.tdse_source`, both with the descriptor's `source_gate()`); P2 by
derivation and numerically (windows of 40, 60 and 80 fs against the whole-lattice
source: $3\times10^{-5}$, $10^{-8}$ and $2\times10^{-12}$), with the counterexample
of a 30 fs window whose norm still rises in the taper (8%), which is A1; P3 and P4
by derivation; and the statements about code, earlier SEPs, the guide and issues,
all found accurate except those of R3 and R4. Its points, condensed, each with its
priority (P1 before acceptance, P2 should be fixed, P3 minor):

- **R1 (§7.3, Q1), P1.** The comparison with a reference is the only check that can
  show the term wrong and not merely consistent between windows. It had no pass
  criterion, and its feasibility was not shown: 5.5% of the argon field's energy lies
  after 80 fs, SEP 56 limits the provider's argon validity to a 90 fs march, and the
  window must fit the lattice and the collar. Q1 did not say which comparison decides
  it. Recommended: name the reference for each field and show that it fits, fix its
  tolerances, base Q1 on it, and add a time-domain check of A1 and A2.
- **R2 (§4.5, §5, Q4), P2.** At $t_w$ the drive is tapered to zero, so $\dot n(t_w)$
  cannot see ionisation by the trailing field; the estimate was not a relative error
  and $\tau$ was not defined. Recommended: the norm at the plateau's end against
  $n(t_w)$, and a measure of the trailing field.
- **R3 (§2, §7.3), P2.** L5 is defined on the on-axis row; the draft used all nodes
  and called the tolerances adopted "unchanged" while changing the ultraviolet band.
- **R4 (§2, §4.4, §7.3), P2.** solprop has no "qualified argon preset" (SEP 56: "an
  argon preset does not make the record qualified"), and the closure radius of the
  preset is in no solprop document.
- **R5 (§4.3, §4.4, §4.5), P2.** The ion's pull is probably understated: about
  $1/R_c^2$ on an electron just past the sphere, comparable with a trailing field of
  a few per cent of the energy. The unexplained 4 to 6% of the coefficient is 0.5 to
  0.75 points of the 1% tolerance. Recommended: record the provider's
  neglected-current estimate at $t_w$, estimate the pull, and state the margin.
- **R6 (§5, Q2, Q7), P2.** `TDSEAtomicWindow` is shared with the single-active-electron
  model, so the term cannot become the window's default. Recommended: a value
  resolved by model. Reconcile "no escaped norm" with Q7; say where each refusal
  fires; record the coefficient's definition and $R_c$.
- **R7 (§4.6, T2), P2.** SEP 26's certificate tests a gate with its derivative; the
  term has none, so "extended to $g^2$" meant nothing, and T2's tolerance cited a
  bound that does not bound it. Recommended: a diagnostic of the term itself.
- **R8 (§7.4), P2.** The propagated tolerances were not fixed: no allowance for
  integration noise for helium, and SEP 56's criterion for argon has a vanishing
  denominator.
- **R9 (§4.3, T5, T6), P3.** P4 and T5 covered a case that never occurs, and the
  sign was untested after projection. Recommended: a continuous-wave field after the
  window, which must give the plasma susceptibility through `current_numerator`.
- **R10 (Q3), P3.** Q3 can be decided now: P2 needs the same field in the taper and
  in the term.
- **R11 (§3, §5, §6), P3.** Missing details: the driver's memory estimate, the
  validation of the new array, that $g_L$ is the recorded fine collar and the
  window-inside-plateau rule is new, and the provider release as Phase 2's
  precondition with the norm's contract.
- **R12 (§1, §2, §4.4, §10), P3.** Once the norm is steady much of the agreement
  between windows follows by construction, and the part after 80 fs cancels; the
  abstract's criterion should name the reference check. Unclear: "an earlier form of
  the comparison", and 5.5% in one place against 5.6% in another.

Overall: the theory is sound; Part I is not ready to accept until R1 is answered,
and is ready for a human reviewer once the P1 and P2 points are.

### Response to review — 2026-12-15

By the drafting agent (Fable 5.2). Every point is taken.

- **R1.** Section 7.3 now has a reference that can be run: a 25 fs pulse, for which
  a 90 fs window leaves $1.1\times10^{-5}$ of the energy after it, inside the 90 fs
  validity of SEP 56 and inside the collar of a lattice of 200 fs or more. Its
  criterion is fixed (the 60 fs window within L5's tolerances, both atoms, two
  intensities each); shorter windows are reported and set Q4. The time-domain
  measures of A1 and A2 are added. Q1 is decided on the reference alone. The stored
  fields, for which no reference can be marched, are kept as a separate comparison
  between windows and labelled as that. The abstract names the three criteria.
- **R2.** The rate diagnostic is withdrawn. Section 4.5 defines $D_1$ (growth of the
  norm through the taper), $D_2$ (trailing field over the field in the plateau) and
  $D_3$ (energy share after the window); section 5 records them and Q4 sets the
  thresholds on $D_1$ and $D_2$.
- **R3.** The measure is now the on-axis row in sections 2 and 7.3. The tables of
  section 2 were recomputed on that row from the same calls, with the all-node band
  figures beside them: the 60 fs against 80 fs figure with the term is 0.84% on axis
  (0.76% over all nodes) and the 40 fs comparisons are slightly worse than the first
  draft showed (0.91% and 1.27%, with 2.02% and 2.61% in the ultraviolet). The cut
  of the ultraviolet band at 125 nm is stated as a departure.
- **R4.** The text says "the provider's argon preset". The preset's closure radius
  is removed; section 4.4 gives the rule by which the sphere follows the basis, from
  the guide.
- **R5.** Section 4.5 estimates the pull and says it is not bounded here; the
  provider's neglected-current estimate at $t_w$ is recorded (section 5); section 2
  states the margin.
- **R6.** `continuation=None` is resolved by model when the response is declared
  (section 5, with a test in 7.2). The scope and Q7 now say the same thing about the
  single-active-electron model. Each refusal has its place and error. The
  configuration records the coefficient's definition and the archive the closure
  radius, which only the provider knows.
- **R7.** Section 4.6 withdraws the appeal to SEP 26's certificate and defines the
  term's alias diagnostic by twofold refinement. T2 and T5 take their tolerance from
  it and the rounding bound on the same case; T7 tests that it converges.
- **R8.** Section 7.4 defines the quantity, the noise floor and the criterion for
  each atom, and does not use SEP 56's criterion for its check 10.
- **R9.** P4 is now the plasma susceptibility for a continuous-wave field, and T5
  tests its sign and magnitude after projection. T6 compares projected sources.
- **R10.** Q3 is decided in the proposal, with the reason, in section 4.3.
- **R11.** Sections 4.3, 5 and 6 carry the four details; T8 is added for A1.
- **R12.** Section 2 lists what the measurement does not show, the two comparisons
  of section 4.4 are described, and the energy share is 5.5% after the last sample
  throughout.

One thing the reviewer did not raise was changed with these: the size estimate of
section 6 rose with the added diagnostics.

### AI review — 2026-12-15 — Opus 5.5 (the implementation of Phase 1)

Reviewer: Opus 5.5 (AI), in a context of its own, reading Part I, the Phase 1 record
of Part II and the change set of the phase. It changed nothing in the branch. What it
ran: the new tests of the term and of the binding (all passed); a mutation check of
the assembly at run time (the step function removed, $1-g$ for $1-g^2$, the sign
reversed, the gated field for the driving field, the norm not held, the norm held
from the plateau's end, the density applied twice), each of which a test caught, the
last two by one test each; and its own measurements of T2, the weight's error over
every sample, and the alias diagnostic with a settled and with a rising norm. What
it did not reach: coverage, the type checker, the documentation build, the rest of
the suite, and whether its point I9 can be reached.

It found no defect in the physics or the numerics. Its findings:

- **I1 (should fix).** The guide says the ion's pull is neglected "as it is by the
  provider beyond its closure sphere", which contradicts the correction in Part II.
- **I2 (should fix).** No test combines the term with a drive band or with the
  `optmat_cubic` and `optmat_complement` policies. A caller that passed the whole
  field in place of the field that drove the atom would pass the suite.
- **I3 (should fix).** The header still says Accepted with no implementer, and
  Part III has no entry for the phase.
- **I4 (should fix).** The breaking fragment says "every windowed TDSE run", but the
  layout's version changes the identity of every TDSE run.
- **I5.** Part II overstates two figures: T2's differences are four orders below the
  tolerance, not five, and the weight's error is 1.3 units of machine epsilon over
  every sample, not under one (the test checked every seventh).
- **I6.** With a norm still rising at the window's end the alias diagnostic falls at
  second order; Part II reports only the settled case.
- **I7.** A continued single-active-electron run works today with full records and
  fails without them; the guide and the changelog say that no released provider
  serves the term.
- **I8.** T2 and T8 double the budget without deriving the factor; T4 and T5 leave
  the oracle's transform rounding out.
- **I9.** The assertion that a continued source's bound is present could fire if an
  evaluation returned while the closure was still unknown.
- **I10.** The radius is only checked to be positive and finite; a provider that
  reported bohr would pass.
- **I11.** The term's assembly does not check that the result identifies the field
  it is given.
- **I12.** The refusal of a gauge radius too small for the closure comes after the
  worker has prepared the model; the cubic replacement is refused at declaration.
- **I13.** Two departures are unrecorded: T3 runs on one lattice, and T6 uses the
  scan and the held transform in place of `passes.plasma_current`.
- **I14.** A docstring cites a section that does not exist; another says "zero"
  where the code tests "not positive"; a test named for an empty norm uses a full
  one; the guide says "no escaped norm" for a zero norm.
- **I15.** The cost is above section 6: the alias diagnostic runs at every
  evaluation and the held norm is formed three times.

### Response to review — 2026-12-15 (the implementation of Phase 1)

By the implementing agent (Fable 5.2). Every point is taken; none changes Part I.

- **I1.** The guide now says that the pull is neglected after the window on all of
  the escaped norm, and that this is stronger than the provider's closure.
- **I2.** Tests added at the seam for argon's three Kerr policies, two of them under
  a drive band, and through whole runs on both backends (Part II, "Kerr policies and
  the drive band"). With either backend's caller changed to pass the whole field,
  that backend's runs under a band fail. See also I11.
- **I3.** Header and Part III updated.
- **I4.** The fragment now says every TDSE run, and Part II records the departure
  from section 9.
- **I5.** Both figures corrected. The test of the weight now checks every sample.
- **I6.** Reproduced ($3.8\times10^{-5}$, $9.8\times10^{-6}$ and
  $2.5\times10^{-6}$) and recorded in Part II with what it means for Phase 2.
- **I7.** Kept and documented: the guide, the changelog and Part II now say that
  this one case runs today and why.
- **I8.** The count is stated in each test and in Part II: two budgets where the
  oracle is a matched computation, four where the manufactured current's transform
  pair is also allowed for. The allowance of two for that pair is set, not derived,
  and Part II says so. The tolerances rose by a factor of two; every test had passed
  at the earlier ones.
- **I9.** It could: a record without the bound reached the record's summary before
  any check when the closure was not known. Such a record is now refused by name
  when its diagnostics are validated, and a test forces the case.
- **I10.** The radius must now be the one the basis implies, within $10^{-9}$: the
  closure sphere by the provider's rule, or the box. Tests give another edge and the
  radius in bohr. `TDSEGasResponse.escape_radius` is public.
- **I11.** The assembly now refuses a result that does not identify its field. This
  is what refuses the whole field under a drive band in I2.
- **I12.** A gauge radius below the fourth radial edge is now refused when the
  response is declared. The provider's own answer is still checked at the plans.
- **I13.** Both recorded as deviations.
- **I14.** All four corrected; the test also covers a zero norm, whose rise has no
  denominator.
- **I15.** Recorded as a deviation. Not timed in this phase; assigned to Phase 3's
  benchmark.

### AI review — 2026-12-16 — Opus 5.5 (Phase 2)

Reviewer: Opus 5.5 (AI), a separate agent in a clean context that took no part in
the work. It read Part I, the Phase 2 entry, the phase's four commits, the guide,
the changelog fragment, the contributor rules and SEP 0. It ran no test, as
instructed. On copies of the stored currents it reran the measuring script's
report for every case and made checks of its own. It changed nothing.

What it reproduced: every cell of both tables; the figures above 900 nm, the
escaped norms and the term's shares; A1, the taper's effect, the best scale and
the fitted coefficient with their band figures; the $D_1$ and $D_2$ behind both
thresholds, and those quoted for the windows that failed; the differences inside
shared plateaus; and the drift of the argon norm. It found every verdict of
*Criteria* right by section 7.3 as written, nothing failing reported as passing,
and no private detail in the record, the pages or the commit messages. Its points,
condensed:

- **P2-R1 (blocking).** The $D_1$ limit of 0.035 rested on the 40 fs windows of the
  stored argon plane, which section 7.3 reports without a criterion. Q4's rule
  gives 0.008. With 0.035 a 40 fs window on that plane raised no warning, against
  the entry's own verdict under Q6.
- **P2-R2 (should fix).** The warning judged nodes whose norm is the provider's
  drift whenever the evaluation's largest norm is small. An absolute floor was
  recommended, with tests.
- **P2-R3 (should fix).** "The term does not change the ultraviolet" holds for a
  drive with no ultraviolet. On the stored helium planes the term moves that band
  from 0.40% and 0.36% to 0.14%.
- **P2-R4 (should fix).** The guide's "a window that holds the pulse is short
  enough" was unsupported: the stored argon field holds 5.5% of its energy after
  the 80 fs reference itself, and agreement between two such windows is not
  sufficiency.
- **P2-R5 (should fix).** The docstrings of the two limits contradicted the data
  (the scatter of $D_1$, which windows had more, and why the 40 fs windows fail).
- **P2-R6 (should fix).** "Argon's two production policies differ in terms that the
  window does not touch" is unverified: the cubic replacement gates $J-j_1-j_3$.
- **P2-R7 (should fix).** The report lacked its commits, cost, decisions, sources,
  open questions and handoff, and did not declare the node-share rule, the
  warning's frequency or the metadata record as choices.
- **P2-R8 (should fix).** Missing from what section 7.3 asks: $D_3$ per window, the
  held 30 fs figures, the figures above 900 nm for the stored fields, and the
  figures over all nodes for the stored argon plane.
- **P2-R9 (should fix).** The measurements cannot be remade from the public tree:
  the script is not in it.
- **P2-R10 (should fix).** Three findings had no issue (the ultraviolet's
  dependence on where the window starts, the thread-count dependence, the cost of
  preparing the binding), and `ESCAPED_NORM_ROUNDING` now admits a drift, not
  rounding. It found $10^{-7}$ safe for the source.
- **P2-R11 (minor).** Figures it could not reproduce: the drift after 40 fs
  ($8.6\times10^{-10}$, not 8.8), "four orders" for a field 660 times weaker, the
  helium norm's minimum ($2.9\times10^{-13}$), the fourth node's norm, the alias
  diagnostic on nodes without a norm, the preparation times and their ratio, "SEP
  20's figures again" for figures 4 to 5% higher, and the share of the gate's
  difference after the peak, whose definition was not stated.
- **P2-R12 (minor).** The warning was raised before the evaluation was archived,
  and "once per run" resets on a resume.
- **P2-R13 (minor).** Three weak tests: one asserted only silence, one had a
  comment that did not describe its line, and the installed test's range
  assertion repeated the binding's own refusal. Its argon case still uses a 2 bohr
  sphere.
- **P2-R14 (minor).** The second coefficient of Q1 could have been evaluated from
  the provider's full output. The conclusion holds: the scale that is best for the
  ultraviolet leaves the three misses unchanged.
- **P2-R15 (minor).** The best scale also contains the bound response between the
  windows' ends, so reading it as A2 is an inference. A candidate for the
  ultraviolet's dependence on the window's start: the field switched on over the
  5 fs taper.

### Response to review — 2026-12-16 (Phase 2)

By the implementing agent (Fable 5.2).

- **P2-R1. Accepted.** The limit is 0.008, by Q4's rule as written, and the 40 fs
  windows of the stored fields no longer count. The entry says so in the
  thresholds themselves, and whether to count them is an open question for the
  maintainer.
- **P2-R2. Accepted.** `CONTINUATION_NORM_FLOOR`, a hundred times the allowance,
  with tests of a norm at the drift of either sign and of the floor itself.
- **P2-R3. Accepted.** The entry, the guide and the changelog scope the statement
  to a drive without ultraviolet, and give the helium planes' figure.
- **P2-R4. Accepted.** The guide's bullet is rewritten as agreement between
  windows, with the energy the argon field holds after its reference.
- **P2-R5. Accepted.** Both docstrings are rewritten from the data.
- **P2-R6. Accepted.** The entry says the term under those policies was not
  measured.
- **P2-R7. Accepted.** The entry has its commits, cost, decisions, sources, open
  questions and handoff, and declares the three choices.
- **P2-R8. Accepted.** All four are in the entry. The figure over all nodes counts
  each node once: section 7.3 names no weighting.
- **P2-R9. Accepted in part.** The entry says plainly that the script and the
  stored fields are not public, names the public interfaces the script uses, and
  asks the maintainer whether and where a public copy belongs. No script was
  added with this response: the tree had no place for one, and choosing it was
  his. He ruled the same day, and the reference check's part was added then.
- **P2-R10. Accepted.** The ultraviolet's dependence is
  [#1030](https://github.com/LupoLab/solprop/issues/1030); the cost of preparing
  the binding is recorded in [#247](https://github.com/LupoLab/solprop/issues/247);
  the thread-count dependence was already the provider's (its issues 40 and 59).
  The constant is `ESCAPED_NORM_ALLOWANCE`, documented as provisional, and the
  handoff names what lowers it.
- **P2-R11. Accepted.** Each figure is corrected or its definition stated. The
  gate figure for the single-active-electron model stays at 0.29%: it is the
  reference's remainder under the 60 fs gate without the collar, which the entry
  now says, and the reviewer's 0.08% came from another approximation.
- **P2-R12. Accepted.** The warning is raised after the archive is finished, and
  the docstring and the guide say that a resumed run warns again.
- **P2-R13. Accepted, with one limit.** The three tests are fixed. The argon case
  of the installed test keeps its small basis: a physical sphere for argon needs
  the preset's box and minutes per call, and the replay exercised that sphere.
- **P2-R14. Accepted.** The entry says why the second definition was not
  evaluated and gives the reviewer's check.
- **P2-R15. Accepted.** The entry marks the reading of the best scale as an
  inference and names the candidate. Two calls with a 12 fs taper tested it, and
  their result was added to the entry afterwards: the dependence falls by a
  factor of about 3.4.

### AI review — 2026-12-23 — Opus 5.5 (Phase 3)

Independent review of the Phase 3 entry and of its code, tests and documents, on
the eleven commits the entry names, by a reviewer that had not seen the work. It
changed nothing. It recomputed from the runs' files the three tables of section
7.4, the source-work table with every statement under it, and the benchmark's
split; it compared the norm-rise and benchmark figures with the stored summaries;
it ran the five test files of the phase, the SEP tests and the lint, format and
type checks on the two changed modules; and it found that the order of the
commits supports each statement that a criterion was fixed before its result.
It could not check the installed-provider behaviour under the default, the step
counts and wall times, or the correlation figures of the norm's movement.
No finding was blocking.

- **P3-R1 (should fix).** The release note says the default changes results
  "mostly in the infrared". For argon it changes the exit field by 43% at 60 fs,
  and most between 200 and 900 nm (44%, against 33% above 900 nm). Section 9
  expected the infrared part; the entry reports the figures without comment.
- **P3-R2 (should fix).** A docstring, a test and a commit message say the models
  met the criteria of sections 7.3 and 7.4. Section 7.3 as written was met by no
  model; the default rests on the ruling of 16 December. haCC(5) has no check and
  no recorded decision.
- **P3-R3 (should fix).** The guide's limitation on the window still says the
  current after it is lost and advises a 100 fs window, which the default now
  refuses on a 60 fs grid. The warning's remedy leads into the same refusal.
- **P3-R4 (should fix).** The norm-rise rule holds a mean to a limit that Q4
  derived for single values, and this is not recorded as a deviation. The count
  was chosen on the records the replay then confirms, with a margin of 8 to 10%.
  A docstring gives 0.0074 for the 60 fs run, which is the half-tolerance run's.
- **P3-R5 (should fix).** The entry lacks its commits, what was delivered, the
  verification of the warning's commit, sources, cost, handoff and numbered open
  questions, and Part III stops at 21 December.
- **P3-R6 (minor).** The three band columns of the source work fall 0.00089 short
  of the whole band, and the entry does not say what lies outside them.
- **P3-R7 (minor).** Three ambiguous sentences on the source work: which Phase 3,
  which "1.4 m", and that the energies bear out the term's work only to a third.
- **P3-R8 (minor).** The guide says a window as long as `trange` always fits the
  collar's plateau. It does not on a grid with the collar inside the range.
- **P3-R9 (minor).** The helium result reads as met by a factor in this document
  and as unresolved in the guide.
- **P3-R10 (minor).** The guide implies that a window too short is always warned
  of. The 40 fs argon run is not until its 128th evaluation.
- **P3-R11 (minor).** The primer says the term removes the infrared sensitivity;
  for argon it reduces it.
- **P3-R12 (minor).** The test over 128 evaluations is marked medium and takes
  0.4 s.
- **P3-R13 (minor).** "Every ratio again to 0.01" is 0.014; two stored analyses
  give 72 and 73 for one count; the benchmark and source-work scripts are not in
  the tree; and the guide links this document on the main branch, where it is
  not yet.

### Response to review — 2026-12-23 (Phase 3)

By the implementer, in the commit after the review.

- **P3-R1. Accepted.** Recomputed (43%, 44%, 33% and 0.3% at 60 fs; 38% at
  80 fs). The release note and the guide now give the size and where it lies:
  mostly the shape and phase of the spectrum, with the energy changed by 0.1% or
  less over the band; the held source moves towards the continued one as its
  window grows (47%, 43% and 38% at 40, 60 and 80 fs). This is more than
  section 9 foresaw, which named the infrared part.
- **P3-R2. Accepted.** The docstring, the test and *The grounds* now say what the
  default rests on and that section 7.3 as written was met by no model. The
  commit message cannot be changed and the entry says so. haCC(5) is marked as
  needing the maintainer's decision.
- **P3-R3. Accepted.** The limitation is rewritten for the continued default and
  says that a longer window needs a wider time grid; the warning's text says the
  same.
- **P3-R4. Accepted.** Recorded as a deviation from section 5 and Q4, with the
  statement that the limit was kept by ruling and not derived again. The entry
  says that the replay checks the implementation and not the rule, and gives the
  margin. The docstring is corrected.
- **P3-R5. Accepted.** The entry has them, and Part III its three dates.
- **P3-R6. Accepted.** The remainder is the lattice below 125 nm; its sum and
  range are in the entry.
- **P3-R7. Accepted.** The three sentences are rewritten.
- **P3-R8. Accepted.** The guide limits the statement to a grid built from
  `trange` with the collar outside it.
- **P3-R9. Accepted.** The entry says what the factors rest on and that by the
  noise floor neither sensitivity is resolved.
- **P3-R10. Accepted.** The guide says so beside the 40 fs windows.
- **P3-R11. Accepted.** "Reduces", with argon's range.
- **P3-R12. Accepted.** Timed again at 0.40 s three times; the mark is removed.
- **P3-R13. Accepted in part.** The 0.014 is corrected, and the count is said to
  be over the judged nodes. The two scripts stay out of the tree: the ruling of
  16 December admits the reference check's script alone, and the entry says of
  each that it is not here. The link stays as the guide links every SEP, by its
  address on the main branch, which holds once the pull request is merged.
