# SEP 60 — Continuing the freed-electron current after the atomic window

| | |
|---|---|
| **SEP** | 60 |
| **Title** | Continuing the freed-electron current after the atomic window |
| **Author** | John Travers |
| **Drafting agent** | Fable 5.2 (2026-12-15) |
| **Status** | In progress |
| **Review status** | Reviewed |
| **Reviewers** | Opus 5.5 (AI); John Travers (human) |
| **Type** | Change |
| **Created** | 2026-12-15 |
| **Resolution** | Accepted 2026-12-15 by John Travers in pull request [#1026](https://github.com/LupoLab/solprop/pull/1026), after the AI review and his own review recorded in Part III. |
| **Requires** | [SEP 20](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0020-hacc-helium-tdse.md) (the coupled-channel provider route, the atomic window and its check L5); [SEP 26](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0026-edge-free-tdse-source.md) (the held, edge-free gated source); [SEP 12](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0012-tdse-nonlinear-response.md) (the single-active-electron response and its completed current); [SEP 56](sep-0056-argon-tdcis-target.md) (the argon target and the Kerr complement) |
| **Supersedes** | — |
| **Superseded-by** | — |
| **Implementation** | Fable 5.2 (AI) for John Travers, on `feature/sep-0060-freed-electron-continuation`, which starts from the branch of SEP 56's pull request [#986](https://github.com/LupoLab/solprop/pull/986); started 2026-12-15. Phase 1 in pull request [#1029](https://github.com/LupoLab/solprop/pull/1029); phases 2 and 3 not started |
| **Manual pages** | — |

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
([the atomic window](../../guide/media/tdse.md#the-atomic-window),
[the edge-free gated source](../../guide/media/tdse.md#the-edge-free-gated-source))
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
$\tilde f(\omega)=\int f(t)e^{-i\omega t}\,dt$ ([conventions.md](../conventions.md) §2),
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
(the primer's $J_{\rm free}$, [ionisation](../../primer/ionisation.md)). The last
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
[argon section](../../guide/media/tdse.md)), so it moves with the basis and the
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
[benchmarking.md](../benchmarking.md) asks and reported in the pull request.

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
