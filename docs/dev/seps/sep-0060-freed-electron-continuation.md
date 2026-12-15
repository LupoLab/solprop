# SEP 60 — Continuing the freed-electron current after the atomic window

| | |
|---|---|
| **SEP** | 60 |
| **Title** | Continuing the freed-electron current after the atomic window |
| **Author** | John Travers |
| **Drafting agent** | Fable 5.2 (2026-12-15) |
| **Status** | Draft |
| **Review status** | Not reviewed |
| **Reviewers** | — |
| **Type** | Change |
| **Created** | 2026-12-15 |
| **Resolution** | — |
| **Requires** | [SEP 20](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0020-hacc-helium-tdse.md) (the coupled-channel provider route, the atomic window and its check L5); [SEP 26](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0026-edge-free-tdse-source.md) (the held, edge-free gated source); [SEP 56](sep-0056-argon-tdcis-target.md) (the argon target and the Kerr complement) |
| **Supersedes** | — |
| **Superseded-by** | — |
| **Implementation** | — |
| **Manual pages** | — |

## Part I — Proposal

### 1. Abstract

With an atomic window the TDSE response drives the atom over part of the optical lattice
and holds its nonlinear current constant afterwards (SEP 26). The electrons that the
pulse has freed are then no longer accelerated by the field that follows the window, so
the trailing part of the pulse sees no plasma. For an 800 nm pulse in argon the source
of one evaluation therefore depends on the window: between a 60 fs and an 80 fs window
it differs by 6.3% over the band and by 16% in 650 to 950 nm (section 2). This SEP adds
one term to the gated source: after the window, the current of the escaped electrons
goes on being driven by the field, with the escaped norm that the atomic provider
reports at the window's end as its coefficient. The term is zero when no electron has
escaped, needs no atomic step, and is opt-in until it is qualified. Success is judged by
the window check that SEP 20 set and the held source did not pass (sources from two
windows agree within 1% over the active band and 2% in the ultraviolet), for helium and
for argon, and by propagated spectra that depend on the window no more than they do
today.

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
ionised. The basis is that of SEP 56's earlier runs (particle $l\le14$, gauge radius
20 bohr), not its qualified preset. The measure is L5's: the relative norm, over all
nodes, of the difference between two windows' edge-free sources in a band. The share
of the on-axis field's energy that lies after the window's last sample is 7.6%, 6.2%
and 5.5% for the three windows.

Under the hold, as the source is today:

| Windows | 125–200 nm | 200–400 nm | 400–900 nm | 900–4000 nm | 125–4000 nm |
|---|---|---|---|---|---|
| 40 fs against 60 fs | 1.96% | 0.13% | 10.9% | 24.9% | 6.9% |
| 40 fs against 80 fs | 2.44% | 0.17% | 18.4% | 22.5% | 9.4% |
| 60 fs against 80 fs | 1.63% | 0.11% | 11.6% | 18.1% | 6.3% |

The difference is in the infrared (16% in 650 to 950 nm alone, for 60 fs against
80 fs) and does not fall as the windows lengthen. Removing the model's instantaneous
cubic response from both windows leaves it unchanged (16.0% becomes 16.1% in 650 to
950 nm), so it is not the Kerr share.

With the term of this proposal on both windows:

| Windows | 125–200 nm | 200–400 nm | 400–900 nm | 900–4000 nm | 125–4000 nm |
|---|---|---|---|---|---|
| 40 fs against 60 fs | 1.96% | 0.12% | 0.54% | 1.60% | 0.84% |
| 40 fs against 80 fs | 2.44% | 0.16% | 1.02% | 2.38% | 1.13% |
| 60 fs against 80 fs | 1.63% | 0.11% | 0.69% | 1.58% | 0.76% |

The coefficient is the norm beyond the provider's closure sphere (section 4.4), with
nothing fitted. It was read by repeating the three atomic calls on the stored drives
with the same basis; the repeats reproduce the stored currents to $7\times10^{-8}$ of
their peak. The term is not small: for the 80 fs window it is 35% of the held source
in 650 to 950 nm and 12.5% over the band. Against L5's tolerances (1% over the band,
2% in the ultraviolet) the 60 fs window now agrees with the 80 fs one, and the 40 fs
window does not quite (1.13%, and 2.44% in the ultraviolet, which the term does not
touch).

What this does not show: it is one plane and one field; the longest window, 80 fs, is
itself short of the field's end, so the windows are shown to agree, not to be right;
and nothing is propagated. The fields belong to an unpublished study and are not in
the repository. Phase 2 repeats the measurement on fields that are, on the qualified
preset and against a reference that covers the field (section 7.3).

**In scope.**

- One additive term of the gated source, for whole-atom models (haCC helium, argon
  TDCIS) with an atomic window, under every Kerr policy that admits a window.
- The escaped norm as a quantity the provider binding returns, and its record.
- Diagnostics that say when the term's assumptions do not hold.
- The decision whether the term is on by default, taken on the evidence of Phase 3.

**Out of scope.**

- Ionisation after the window. The atom is not marched there, so electrons the
  trailing field would free are still missing. A diagnostic reports how fast the
  escaped norm is rising when the window ends (section 4.5).
- The memory of the bound electrons after the window: the ringing of the model's
  lines, which the measurement above shows at 125 to 150 nm. The term does not change
  it.
- The Kerr response outside the window. `optmat_complement` and `optmat_cubic` give
  the whole field optmat's Kerr term; `tdse_native` gives the field outside the window
  none. Neither changes.
- Collisions and recombination.
- The single-active-electron model, which has no escaped norm. It is refused with the
  term.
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
missing weight is $1-g^2$. Let $g_L$ be the gate of a response on the whole lattice,
the grid's temporal collar, which is one wherever the window is not zero (section 5).
The continuation is:

$$
\boxed{\;\hat S_{\rm c}(\omega)=\hat S_{\rm ef}(\omega)
+\frac{e^2}{m_e}\,\frac{\mathcal F[\,c\,\bar n\,E_d\,](\omega)}{i\omega},\qquad
c(t)=g_L(t)\,\bigl(1-g(t)^2\bigr)\,\Theta(t-t_m)\;}
$$

with $t_m$ any time on the window's plateau. The step $\Theta$ removes the leading side,
where $1-g^2$ is not zero but the atom is in its ground state and $n=0$. On the plateau
$c=0$; through the trailing taper it rises as $g$ falls, so the escaped electrons' rate
keeps its full weight there; after the window $c=g_L$, so the lattice's own collar ends
the term and the current is then held, as SEP 26 holds every current on the lattice. The
macroscopic term carries the density and the remainder scale once, exactly as the
current does.

Properties that follow, each a test of section 7.1:

- **P1.** If $n\equiv0$ the source is $\hat S_{\rm ef}$, exactly.
- **P2.** For an atom whose only response is the escaped current of a norm that is
  constant after a time inside the plateau, $S'=(e^2/m_e)\,n_0\,\Theta(t-t_0)\,gE_d$,
  the source is $(e^2/m_e)\,n_0\,\mathcal F[g_L\,\Theta(t-t_0)E_d]/(i\omega)$ for
  every window whose plateau contains $t_0$: it does not depend on the window. A
  numerical check by the drafting agent, with windows of 40, 60 and 80 fs on an
  8192-sample lattice and a norm that settles during the pulse, gave agreement with
  the whole-lattice source to $10^{-6}$, $10^{-9}$ and $10^{-12}$ of its norm, limited
  by how constant the norm is at the window's end; under the hold alone the same
  sources differ from it by 30 to 47%.
- **P3.** The term is linear in $\bar n$ and in $E_d$.
- **P4.** The term is the current of free charges with no restoring force. On an
  interval where $c\,\bar n$ is constant the field's work on it,
  $\int J_{\rm c}E_d\,dt$, is the change of $J_{\rm c}^2/(2\kappa)$ with
  $\kappa=(e^2/m_e)\,c\,\bar n$, the charges' kinetic energy: the term returns to the
  field no more energy than the charges hold.

#### 4.4 The coefficient

Three definitions of the coefficient were compared on the argon measurement of
section 2. The figures are the on-axis coefficient at the ends of the 40, 60 and 80 fs
windows, and the difference over 125 to 4000 nm for the three pairs of windows in the
order of the tables there.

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
  In an earlier form of the comparison (the term added to the shorter window only, up
  to the longer window's end) it gave 0.85%, 1.15% and 0.84%.

The coefficient that best reproduces the longer window in that earlier form is 7.5
to $7.7\times10^{-4}$, 4 to 6% above the norm beyond the closure sphere. Section 4.5
lists what could account for it; which does is not established.

The first definition needs the provider to return a norm it already computes. On the
qualified argon preset the closure sphere is at 12 bohr, so the figures above do not
carry over; Phase 2 measures them there and for helium (Q1).

#### 4.5 What the term leaves out

- **Escape after the window (A1).** The norm is frozen at $t_w$. Electrons that are
  free but have not yet reached $R_c$, and electrons the trailing field frees, are not
  counted. The diagnostic is the rate $\dot n(t_w)$ and the product
  $\dot n(t_w)\,\tau$, with $\tau$ the time for which the field outside the window
  holds half of its energy there; it estimates the relative error of the coefficient.
- **Loosely bound electrons.** Population left in high Rydberg states by the pulse
  [5] responds to an infrared field almost as free charge does, and lies partly
  inside and partly outside $R_c$. The part inside is not counted.
- **Return (A1).** Electrons that recross $R_c$ after the window.
- **The ion's pull (A2)**, as in the closure.
- **Bound memory (A3).** The ringing of the model's lines after the window.

None of these is new: each is part of what the held source already drops. The term
removes the largest part and leaves these.

#### 4.6 The discrete definition and rounding

The term uses the lattice, the transform, the crop to the active bins and the
division by $i\omega$ of the edge term (SEP 26 section 4.4): the array
$\rho\,s\,(e^2/m_e)\,c\,\bar n\,E_d$ on the fine lattice, shape `(n_nodes, 1, n_to)`,
is projected and transformed as the edge array is, multiplied by the same
$1/(i\omega)$ and added. $c$ is formed from the two analytic gates on the lattice
times and is never differentiated. Its bandwidth is that of $g^2$; SEP 26's admission
and certificate for $g$ are extended to $g^2$ in Phase 1 or shown to cover it. The
rounding budget of SEP 26 section 4.5 gains one operand of the same form as the edge
transform's, and the floor and the per-band diagnostics include it.

### 5. Proposed interface

One field on the window, recorded in every configuration:

```text
TDSEAtomicWindow(duration=60e-15, taper=5e-15, continuation="escaped_electrons")
```

- `continuation`: `"none"` (the held source of SEP 26) or `"escaped_electrons"` (this
  SEP). The default is `"none"` until Phase 3 decides it (Q2).
- It composes with `tdse_native`, `optmat_cubic` and `optmat_complement`, with or
  without a drive band, on `numpy_ref` and the native CPU build.
- Refused, by name: `"escaped_electrons"` with a single-active-electron model; with a
  basis whose gauge gives the provider no closure; with a provider that does not
  report the escaped norm; and with a window that does not lie inside the plateau of
  the lattice's temporal collar, on which section 4.3 relies.
- Each evaluation's record gains the escaped norm on the window's samples, per node.
  The TDSE archive stores it beside the gate and the currents, and stores per node
  $n(t_w)$, $\dot n(t_w)$ and the estimate of section 4.5. The per-band source
  diagnostics gain the continuation's norm beside the edge term's.
- A run warns once when the estimate of section 4.5 exceeds a threshold that Phase 2
  sets (Q4).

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
- **Provider.** The compact response must carry the escaped norm. The minimum
  provider version rises to the first release that does; no earlier one is supported.
- **Cost.** One more real transform per node and evaluation, against an atomic march
  of 10⁵ steps; one more `(n_nodes, n_to)` array.
- **Size.** About 150 lines of code, 120 of docstrings and 400 of tests.
- **Dependencies.** None new.

### 7. Verification and validation

Every tolerance below is fixed before the run that tests it and recorded in the
phase report.

#### 7.1 Analytic and unit tests (default suite)

- T1 (P1): with a zero norm the projected source is bitwise that of `"none"`.
- T2 (P2): a manufactured atom whose remainder is the escaped current of a norm that
  rises inside the plateau and is then constant. Sources from windows of different
  duration agree. The tolerance is the sum of the rounding bound of section 4.6 and
  the alias bound of the gate's certificate.
- T3: $g^2+c=g_L$ on the trailing side and $c=0$ on the leading side and the
  plateau, to rounding, on every admitted lattice of SEP 26's tests.
- T4 (P3): linearity in the norm and the field; density and remainder scale enter
  once.
- T5 (P4): with $c\,\bar n$ constant from before the field begins, the field's work
  on the term's current over the lattice equals $J_{\rm c}^2/(2\kappa)$ at its end,
  within the quadrature error of the comparison, and is not negative.
- T6: against oracle C. The Drude current of a frozen fraction from
  `passes.plasma_current`, held as SEP 26 section 4.7 holds a current, equals the
  continuation's current within the quadrature error of that pass.
- T7: the rounding diagnostics bound the term on the cases of SEP 26's budget tests.

#### 7.2 Binding, record and parity tests (default suite)

- The binding returns the provider's norm unchanged and refuses the cases of
  section 5.
- The archive round-trips the new arrays; a snapshot resumes; identities differ
  between the two settings and are stable.
- `numpy_ref` and the native CPU build agree on a manufactured windowed run within
  the summation bound of the existing TDSE parity test.

#### 7.3 The window replay (single planes, atomic calls only)

The quantity is L5's: the relative norm of the difference of two windows' sources by
band, over all nodes. The tolerances are L5's, which SEP 20 set and this SEP adopts
unchanged: 1% over the active band and 2% over the ultraviolet band (90 to 200 nm for
helium, 125 to 200 nm for argon, whose grid ends at 125 nm). The band above 900 nm is
reported beside them, as SEP 26 reported it, and is not gated: whether its
single-plane difference matters is what section 7.4 measures.

- **Helium.** SEP 20's two L5 planes, 60 fs against 100 fs, haCC(1), with the term.
- **Argon.** The qualified preset on a 30 fs, 800 nm pulse at 1.0×10¹⁴ and
  2.0×10¹⁴ W/cm² and on the first plane of SEP 56's demonstration segment, with
  windows of 40, 60 and 80 fs.
- **A reference.** For each field, one window long enough that the field's energy
  after it is below 10⁻⁴ of the whole. Each shorter window is compared with it, with
  and without the term. This is the comparison that says whether the term reproduces
  the truth of the model, where the first two only say that windows agree.
- **The coefficient.** The three definitions of section 4.4 on the same calls (Q1).

#### 7.4 Propagated checks

- **Helium.** SEP 26's L6 segment with windows of 60 and 100 fs. The propagated
  window sensitivity, 0.091% of the band and 0.131% above 0.9 µm under the hold, must
  not rise with the term.
- **Argon.** SEP 56's Phase 4 window comparison (40, 60 and 80 fs) with the term on,
  against its criterion for that comparison.
- **Source work.** SEP 56's check 7, the work the source does on the field per
  evaluation and summed over the segment, is reported with the term off and on. As
  there, the sign is reported and is not a criterion.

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
  the existing suite). If Phase 3 makes the term the default, the infrared part of
  windowed helium and argon results changes; the recorded L5 and L6 figures of
  SEP 20 and SEP 26 remain the record of the hold.
- **SEP 56.** Its window comparison is rerun with the term (section 7.4, Q5).
- **Luna.** Luna.jl has no atomic response; nothing is added to the differences page.

### 10. Alternatives considered

- **A longer window.** The cost is proportional to the duration, and in the argon
  measurement 5.6% of the field's energy still lies after an 80 fs window's plateau.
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

- **Phase 1, the term (opt-in).** The field, the descriptor's $c$, the continuation
  array, the projection, the rounding budget and diagnostics, the record and archive,
  the refusals, and tests T1 to T7 and section 7.2 with a manufactured provider. It
  verifies P1 to P4 and backend parity.
- **Phase 2, the provider's norm and the replay.** The binding returns the escaped
  norm from the provider release that reports it. The window replay of section 7.3
  on helium and argon, the choice of coefficient (Q1), and the warning threshold
  (Q4). It verifies L5's tolerances or reports by how much they fail.
- **Phase 3, propagation and the default.** The propagated checks of section 7.4,
  the benchmark, the manual, and the decision on the default (Q2). The commit that
  sets Final records it.

### 12. Open questions

- **Q1. Which norm is the coefficient?** Recommended: the norm beyond the closure
  sphere at the window's last sample (section 4.4). Decided in Phase 2 by the replay:
  the recommended definition stands unless it fails the tolerance where another
  passes.
- **Q2. Is the term the default?** Recommended: yes for whole-atom models, if
  sections 7.3 and 7.4 pass; the maintainer decides in Phase 3.
- **Q3. Which field drives the continuation?** Recommended: $E_d$, the field after
  the drive band, since it is what drives the same electrons inside the window. The
  whole field is the alternative; the two differ only above the band's stop
  frequency, where the plasma response is weakest. Decided before acceptance.
- **Q4. The warning threshold** for escape at the window's end. Phase 2 sets it from
  the replay: the largest estimate at which the window tolerance still held.
- **Q5. Order with SEP 56.** Recommended: this SEP's branch starts on SEP 56's open
  pull request, as SEP 0 allows; Phases 1 and 2 come before SEP 56's long runs; and
  SEP 56's window comparison is run once with the term off and once with it on, from
  the same build, each reported in its own SEP. Decided before acceptance.
- **Q6. A shorter default window.** Not decided here. If the replay shows a 40 fs
  window with the term to be as good as today's 60 fs one, the proposal goes to
  [#247](https://github.com/LupoLab/solprop/issues/247) with the figures.
- **Q7. The single-active-electron model.** Refused. Whether its window can take the
  term from its own outside norm goes to an issue if a use appears.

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

No phase has started.

## Part III — History

- 2026-12-15: Drafted, after the window comparison of SEP 56 showed the infrared
  source to depend on the window and an offline test of the term on its first
  evaluation. Tracking issue: TRACKING_ISSUE.
