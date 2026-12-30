# SEP 63 — The TDSE response over several HE₁ₘ modes of one capillary

| | |
|---|---|
| **SEP** | 63 |
| **Title** | The TDSE response over several HE₁ₘ modes of one capillary |
| **Author** | John Travers |
| **Drafting agent** | Fable 5.2 (2026-12-22) |
| **Status** | Final |
| **Review status** | Reviewed |
| **Reviewers** | GPT-6 (AI); John Travers (human) |
| **Type** | Feature |
| **Created** | 2026-12-22 |
| **Resolution** | Accepted 2026-12-24 by John Travers in pull request [#1070](https://github.com/LupoLab/solprop/pull/1070), after the AI review and his own review recorded in Part III. |
| **Requires** | [SEP 12](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0012-tdse-nonlinear-response.md), [SEP 20](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0020-hacc-helium-tdse.md) and [SEP 26](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0026-edge-free-tdse-source.md) (the TDSE response, its atomic window and its edge-free source); [SEP 49](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0049-tdse-on-native.md) (the response on native: the host source and the provider worker); [SEP 56](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0056-argon-tdcis-target.md) (the drive band and the complement policy, whose assembly this SEP runs at several modes); SEP 60 (the freed-electron current after the atomic window; accepted in pull request [#1026](https://github.com/LupoLab/solprop/pull/1026) and not yet on `main`), for Phase 2 |
| **Supersedes** | — |
| **Superseded-by** | — |
| **Implementation** | Claude Opus 5.6 (AI), for John Travers, on branch `feature/sep-0063-multimode-tdse`, stacked on the branch that takes version 2 of the helium haCC presets into [#986](https://github.com/LupoLab/solprop/pull/986); phases 1 to 3 in pull request [#1080](https://github.com/LupoLab/solprop/pull/1080), 2026-12-25 |
| **Manual pages** | [TDSE response](../../../guide/media/tdse.md#several-modes) (several modes: scope, nodes, walk-off, records), [Radial nodes](../../../guide/waveguides/radial-quadrature.md#several-modes) (the measured counts) |

## Part I — Proposal

### 1. Abstract

Admit the TDSE response on a capillary run of several modes: HE₁₁ to HE₁ₘ of one
untapered Marcatili capillary with one fill, in one linear polarisation, on the
resolved modal route with a radial Gauss or Gauss–Kronrod rule, on `numpy_ref` and the
native CPU build. At every source evaluation the real field at each radial node is
synthesised from all the modes, each node is one atom, and each node's gated,
first-order-subtracted, edge-free current is projected onto every mode through the
maps that the multimode Kerr and plasma route already uses. Nothing in the atomic
binding changes: its rows are nodes today. One-mode runs keep their numbers and their
identities.

The route is offered at research status and judged in two steps. The first needs no
atom. With a manufactured provider: in the limit of a pulse that touches neither
taper, a cubic remainder reproduces the multimode Kerr run; at one evaluation the
projected source of each mode equals an independently normalised overlap integral, in
SI units and with its sign; a gated, band-limited or continued source equals a
reference the test builds itself; and the one-mode machinery (call cap, stop, resume,
archive, domain record) works at several modes. The second is a qualification with
the real atom, whose checks and criteria this proposal fixes and which is run
afterwards on a cluster: a node ladder on stored planes with a stable reference, a
propagated node check against a distinct finer rule, a window check and a cost record.

A first implementation exists on an unpublished branch written on 2026-12-06 against
the commit one merge after v0.4.0 (section 3.2). This SEP is the design record it
lacked, written against the code as it is now and against the two open pull requests
that change the same files.

### 2. Motivation and scope

**The use.** A sub-cycle pulse self-compresses in a helium-filled capillary and emits a
resonant dispersive wave in the vacuum ultraviolet. The TDSE response exists to compute
that wave with the atom's own bound and ionisation response. All TDSE propagations so
far carry HE₁₁ alone, because admission refuses anything else, while the rate model
they are compared with is known to need more modes for this observable:

- solprop's own record ([SEP 6](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0006-dispersive-nonlinearity.md),
  as [#289](https://github.com/LupoLab/solprop/issues/289) summarises it): the
  100–150 nm energy of a helium dispersive wave is 54% larger under the dispersive Kerr
  policies than under the carrier one with one mode, and 30–31% larger with two or four.
  One mode overstates the sensitivity, and why is not explained.
- The proposer's campaign (December 2026; development records, not part of solprop's
  record). A 5 fs, 1.25 mJ pulse at 800 nm in a 4.05 m capillary of 265 µm radius,
  helium at 140, 160, 200 and 260 mbar, launched in HE₁₁. Two laws were run through
  the atomic binding of the unpublished branch: a reduced atom, and a *proxy* of the
  standard model (an instantaneous cubic with optmat's coefficient and optmat's rate).
  No independent rate-model run on the built-in route is among these figures.
  Dispersive-wave energies are recorded to 0.1 µJ.
  - From one mode to four, the reduced atom's dispersive wave changes by +51%, 0%,
    −22% and −27% at the four pressures; the proxy's by a factor 3.4 at 160 mbar and
    by +30% at 200 mbar.
  - Four modes against six, both on 20 Gauss nodes, reduced atom: 32.8 and 32.7,
    57.8 and 57.6, 98.5 and 97.7, 145.3 and 142.4 µJ, which is 0.3%, 0.3%, 0.8% and
    2.04% relative to six. Two modes on 12 nodes are 8% to 19% above four.
  - 12 nodes against 20 at four modes: 32.9 and 32.8, 57.8 and 57.8, 98.6 and 98.5,
    145.3 and 145.3 µJ. The agreement is the record's resolution, 0.3% at 140 mbar.
  - One four-mode haCC(1) run exists (193 mbar, a measured pump, 12 Gauss nodes in
    one call of 12 rows): its dispersive wave is 8% below the one-mode run's, and it
    took 782 accepted steps where the one-mode run took 582.
  - For one haCC source evaluation at one plane, 12 Gauss nodes were within 1% of a
    32-node rule.

A comparison between the atom and the rate model is therefore not like for like until
both run in the same modal model, and the mode count is not a small correction.

**In scope.**

- HE₁₁ to HE₁ₘ, M ≥ 1, in order, all x-polarised, of one constant core radius and one
  fill: one gas and one density path for every mode (section 5).
- The native remainder, `kerr_model="tdse_native"`, for each atomic model, in Phase
  1; argon's `optmat_complement` and `optmat_cubic`, the drive band and the
  continuation in Phase 2, each behind a test of its own (section 7.1).
- The radial rules `"gauss"` and `"gauss_kronrod"`; both backends that run the
  response today.
- Two records that make no safety claim: how much of each mode's field lies outside
  the atomic window, and a per-mode same-row quadrature indicator.
- The qualification checks with the real atom, specified here and run later.

**Out of scope, refused by name.** Modes other than Marcatili HE₁ₘ (HEₙₘ with n ≠ 1,
TE, TM, a second polarisation, tabulated or anti-resonant modes, a subclass that
overrides the profile); a set that is not exactly HE₁₁ to HE₁ₘ in order; modes with
different fills; tapered capillaries; the coherent wall; the general modal, free-space
and Hankel routes; the field-scale rules and a full azimuthal rule at several modes;
the `'modified'` noise model; at several modes, the single-active-electron model's
`optmat_cubic` and `tdse_shadow` policies, which no test here covers.

**Not attempted.** A radial rule built for the HE₁ₘ set (section 10); a moving or
per-mode atomic window; a warning from the window record; a multimode consistency
check (the weak-field check is a property of one atom); an energy balance from the
raw archive (section 5); the TDSE response on the radial free-space grid, which is
SEP 61's (section 3.4).

### 3. Context

#### 3.1 What `main` does today

At `1949f412` (2026-12-20) the TDSE response is one scalar HE₁₁ mode on a field grid
([the manual page](../../../guide/media/tdse.md), "Scope"):

- `solprop.translate.tdse_source.admit_tdse` refuses a state whose first two
  dimensions are not `(1, 1)` ("TDSE requires a scalar one-mode field grid"), a mode
  list that is not one `MarcatiliMode`, any mode but the x-polarised HE₁₁, and a
  tapered capillary; `current_numerator` returns shape `(1, 1, n_omega)`. Its fill
  check, `_material(mode, target)`, compares the species and not the pressure.
- The density the responses are multiplied by is the first mode's:
  `translate.assembly._density` returns an explicit `density` argument if one is
  given and otherwise `modes[0].density`. Nothing requires the modes of a set to share
  a fill on this route. (A planar grid does, at the entrance only: `modes.slab`.)
- `PropagationProblem._tdse_route_departures` lists "more than one mode or
  polarisation", and `_check_tdse` compares the numerator with
  `expected[None, None, :]`. The driver's `_check_tdse_execution` refuses a fixed step
  schedule.
- The shared source assembly, `solprop.backends.tdse_source`, says in its module text
  that the route is one scalar mode, but its functions are written and annotated over
  `(n_modes, 1, n_omega)`. `node_fields` forms the modal time amplitudes in a local
  array and returns only the nodal fields. Its embedded-rule comparison
  (`_projection_comparison`) takes one norm over all modes, and the diagnostic it
  feeds, `tdse_last_evaluation`, is overwritten at every evaluation.
- The native engine allocates the host source's field and source rows as one column
  and refuses any other (`GeneralWorkspace::bind_host_source` in
  `native/src/general/trial_stage.inc`: `problem_.n_columns() != 1`); its Python host
  source reshapes the field to `(1, 1, n_omega)`, and the memory ledger counts one row
  of each.
- The driver's binding works on rows, which are nodes: `prepare_binding` takes
  `problem.transform.n_nodes`, and `_row_chunks` splits them into provider calls of at
  most `TDSEExecution.max_batch_rows` rows (32 by default), each charged separately.
  `_warn_tdse_cost` raises `TDSECostWarning` for any rule that is not a field-scale
  rule.
- The run's identity holds the TDSE descriptor and, separately, the modes and the
  transverse quadrature (`RunMetadata.hashed`). The descriptor (version 6) does not
  hold the mode count.

SEP 12 left multimode propagation as later work and warned that "small higher-mode
energy alone is not a bound on fundamental-mode error"; SEP 20 listed it as a
non-goal; SEP 19's field-scale rules are for one HE₁₁ mode by construction.

#### 3.2 The unpublished first implementation

Five commits on `750ab2ff` (one of them an unrelated docstring correction), with a
draft proposal that took the number 54, which the index has since given to another
proposal. What it does, exactly:

- **Admission** (`translate/tdse_source.py`). A new `_family` check: every mode a
  `MarcatiliMode` labelled `("HE", 1, m, 0.0)` with m its position in the list, its
  `field` method the class's own, a constant core radius equal to the first mode's
  (compared at $z=0$), and a helium fill per mode (the species only). One mode keeps
  its earlier checks and messages. From two modes the quadrature must be radial-only
  polar with `radial_rule` in `MULTIMODE_RADIAL_RULES = ("gauss", "gauss_kronrod")`.
- **The numerator.** `current_numerator(grid, n_modes=1)` returns
  `(n_modes, 1, n_omega)`, the same row for every mode.
- **Radial rule.** Whatever the capillary request names among the two admitted. No
  default was changed, so `modes=4` without `n_r` takes the capillary route's default
  of 33 Gauss–Kronrod nodes. The campaign's runs named `radial_rule="gauss"`, `n_r=12`.
- **Rows and nodes.** Unchanged: row $q$ of every atomic call is node $q$ of the rule.
- **Projection.** Unchanged code: `project_atomic_sources` applies
  `transform.projection` and divides by each mode's power weight.
- **Native.** The host source's two rows become `(n_columns, n_omega)`, the column
  slowest; the span handed to the host covers every column; the Python host source
  reshapes to `problem.shape`; the ledger counts every column.
- **Driver.** `_warn_tdse_cost` is silent for several modes. The archive session's
  context gains `n_modes`, `modal_synthesis` and `modal_projection`.
- **Tests.** A manufactured provider whose first order is optmat's linear response and
  whose remainder is $\epsilon_0\gamma\,\partial_tE^3$ per atom, against
  `KerrResponse(chi3=γ, thg=True)` on the same modes and rule, with no atomic window
  and with the initial and the largest step set equal so that both runs take the same
  steps; two to four modes, both backends. Recorded agreement: $10^{-15}$ to
  $10^{-16}$ of each mode's nonlinear change on `numpy_ref`, $10^{-10}$ to $10^{-16}$
  on native. Also: the change of HE₁₂ and HE₁₃ against $Q_{m111}/Q_{1111}$, allowing
  for normalisation and mismatch ($7\times10^{-6}$ and $1.6\times10^{-5}$ on 16
  nodes); growth laws; a stored one-mode field; cap, resume, SIGTERM, archive and
  domain record at two modes; the refusals; SEP 49's parity tests at two and three
  modes; a capped, resumed two-mode run of a small installed haCC basis.

Its own record says what it did not do: the full gate, the slow lane, coverage, a
review, a node study with the real atom, and any check of the window against walk-off.

#### 3.3 What has changed on `main` since `750ab2ff`

The branch cannot be rebased as it stands; it is re-implemented (section 6).

- **Descriptor version 6** (`changelog.d/tdse-response-fields-recorded.breaking.md`):
  every response records `drive_band` and `cubic_ratio`; version 5 is refused.
- **Argon TDCIS, the drive band and the complement** (SEP 56 Phase 1): admission
  resolves the fill of the response's target (`_material`), where the branch's
  per-mode check is `_helium`; `drive_fields` low-passes the lab-frame spectrum before
  the synthesis; the complement forms a share of optmat's cubic current per node.
- **A periodic window is refused** (`translate.tdse.refine_response_grid`).
- **Native predicates were renamed**: the refusal in `bind_host_source` now tests
  `problem_.has_transverse_grid()`.
- **The output schema is 4**, and pull request
  [#1039](https://github.com/LupoLab/solprop/pull/1039) (open) proposes that a results
  file is read only in the release series that wrote it.

#### 3.4 Relation to other proposals

Every open proposal was checked (the index on `main`, and the proposals that exist
only in pull requests: SEP 50, 58, 60 and 61). Those that touch this one:

| Proposal | Where | What it means here |
|---|---|---|
| SEP 56, argon TDCIS (Accepted on `main`; In progress in [#986](https://github.com/LupoLab/solprop/pull/986), draft, phases 2 to 4) | `main` and #986 | #986 adds the band rule, renames the admission rule to `tdse-target-gas` and reads the provider's closure flag as `total_current_closed`. None of it depends on the mode count. This SEP's admission edits the same function as the rename: whichever merges second resolves a textual conflict. Its check 18, a closed form of the complement's source, is the model for test T8. If #986 were withdrawn nothing here would change. |
| SEP 60, the freed-electron continuation (Accepted in [#1026](https://github.com/LupoLab/solprop/pull/1026); phases 1 to 3 in [#1029](https://github.com/LupoLab/solprop/pull/1029), based on #986) | pull requests only | Changes the source assembly, both backends' callers, the binding, the archive and the descriptor (version 7), and from its Phase 3 makes `"escaped_electrons"` the default for all three models. Its term is formed per node and projected with the current, so it composes (section 4.5), but it has only been run at one mode. **Order:** this SEP's Phase 2 needs #1029 merged, or the branch stacked on it (Q1 of section 12). If SEP 60's default were reverted, Phase 2 would test the term as an option. |
| SEP 61, high-harmonic generation (Draft, In review; [#1033](https://github.com/LupoLab/solprop/pull/1033)) | pull request only | Extends the TDSE response to the radial free-space route and, in a capillary, takes "the atoms of the field-scale rule (SEP 19)" and interpolates the harmonic source in the field scale across the bore, which holds for one mode only. Neither proposal's code exists on `main`, so neither can refuse the other's keyword today. The rule is: whichever of the two merges second adds the refusal of a harmonic band on a TDSE driver of several modes, with its test. |
| SEP 54, sharing one haCC plan (Deferred) | `main` | Its submission is per row; more rows per run change nothing in its design. |
| The external-atom proposal (SEP 64, drafted with this one) | draft | Independent, and neither's first phase needs the other. A law run through SEP 64 at several modes is the cheapest mode and node ladder. The joint test (one law, two modes, both proposals' paths) belongs to whichever merges second. |
| SEP 19, field-scale rules (Final) | `main` | Unchanged; refused at several modes as today. |
| SEP 9, propagation statistics (Draft) | `main` | Proposes fresh nonlinear quadrature residuals; the TDSE route keeps `quadrature_error` unavailable and records the indicator of section 4.6 instead. |

**Issues.** This SEP answers the item "radial and modal convergence beyond one mode"
of [#246](https://github.com/LupoLab/solprop/issues/246) for the admission and
specifies its measurement (which of it stays with #246 is in section 11). It gives
[#289](https://github.com/LupoLab/solprop/issues/289) a route for the comparison its
second box asks for; the sensitivity #289 records stays open (Q3 of section 7.3). It
does not resolve [#250](https://github.com/LupoLab/solprop/issues/250): the same
caution, counts qualified on one waveform, applies to every count quoted here.
[#1030](https://github.com/LupoLab/solprop/issues/1030) (the ultraviolet current
depends on where the window starts) bounds what the window check can show.
[#247](https://github.com/LupoLab/solprop/issues/247) (cost) and
[#785](https://github.com/LupoLab/solprop/issues/785) gain a multimode case each.
[#236](https://github.com/LupoLab/solprop/issues/236) (the spectral collar's removal is
not recorded) is why no energy balance over a real run is proposed here.

### 4. Theory

Nothing new is derived. The section states which existing maps are used, on which
quantities, why the one-mode construction carries over term by term, and where an
identity holds only in a limit.

#### 4.1 The maps and the field at the nodes

Let $e_m(r)$ be mode $m$'s profile, $N_m$ its normalisation, $U_{qm}=e_m(r_q)/\sqrt{N_m}$
its normalised value at node $q$ and $A_q$ the rule's area weight. With the modal
amplitude $a_m(t)$ as a physical time series on the fine lattice, in $\sqrt{\rm W}$
([conventions](../../conventions.md) §4), the field that drives the atom at node $q$ is

$$
E(r_q,t)=\sum_{m=1}^{M}U_{qm}\,a_m(t).
$$

The code holds two arrays (`modes.quadrature.mode_matrix`, `translate.modal`):

$$
\mathsf S=\frac{n_{to}}{n_t}\,U,\qquad \mathsf P_{mq}=\frac{\epsilon_0c}{2}\,A_q\,U_{qm}.
$$

$\mathsf S$ carries the pad scale because `node_fields` applies it to the *raw*
inverse transform of the coarse spectrum placed on the fine bins, which lacks that
factor; applied to a physical amplitude it would count it twice. The source carries
the reciprocal crop scale once, in the numerator below (SEP 12 §4.7). For HE₁ₘ in one
polarisation the profiles are $J_0(u_{0m}r/a)$, real and azimuthally uniform [1], so
one atom per radial node is the complete sampling.

#### 4.2 The source and its projection

At node $q$ the native source is, as for one mode (SEP 12 §4.6, SEP 26),
$J_{\rm NL}(r_q,t)=n_0(z)\,s\,g(t)\,[j_{\rm tot}-j_1](r_q,t)$, and mode $m$ receives

$$
\partial_z a_m \ni -\frac{\mathrm{crop}}{2\epsilon_0c}\;
\frac{\sum_q\mathsf P_{mq}\,\widehat J_{\rm ef}(r_q)}{W_m},
\qquad W_m=\mathrm{Re}\,n_{{\rm eff},m}(\omega,z),
$$

with $\widehat J_{\rm ef}$ the raw edge-free transform of §4.4 on the coarse bins. The
numerator is the same for every mode; the power weight is each mode's own at the
stage. The saved amplitude is $b_m=\sqrt{W_m}\,a_m$. Two consequences used by the
tests:

- For a local cubic remainder and a field in HE₁₁ alone, the source of mode $m$ at a
  bin is that of mode 1 times $(W_1/W_m)\,Q_{m111}/Q_{1111}$, with
  $Q_{abcd}=\int e_ae_be_ce_d\,dA/\sqrt{N_aN_bN_cN_d}$. The ratios are signed:
  0.478542, 0.022135 and −0.002372 for $m=2,3,4$ (HE₁₄ is driven in antiphase).
- These are the maps of the multimode Kerr route, whose polarisation enters through
  the same projection with the factor $i\omega$ that a current already carries.

#### 4.3 The first-order subtraction stays exact

The atom's first-order current at a node is linear in the local drive:
$j_1(r_q)=\mathcal L[E(r_q)]=\sum_mU_{qm}\mathcal L[a_m]$. It is subtracted node by
node, from the same discrete calculation, before any projection. The alternative
order, projecting the total current and subtracting a modal linear term, would leave
a linear cross-mode term wherever the rule is not exactly orthonormal on the mode
set, and is rejected (section 10).

#### 4.4 The gate, the edge term, and when a cubic atom is the Kerr run

- The gate $g$ is one function of $t$ for every node, so the edge-free source
  $\widehat S_{\rm ef}=\mathcal F[gS]-\mathcal F[g'S]/(i\omega)$ (SEP 26 §4.2) is
  linear in the node currents and commutes with the projection.
- The drive band (SEP 56) multiplies the lab-frame spectrum of every mode by one
  weight before the synthesis, so it commutes with the sum of §4.1. The complement
  subtracts $r\,\epsilon_0\chi^{(3)}\partial_tE_d^3$ per node, with $E_d$ the node's
  driven field; the optmat term it complements is formed from the whole field.
- **A cubic atom reproduces the Kerr run only in a limit.** With an atomic window the
  atom is driven by $gE_d$, so its cubic current is $\partial_t(gE_d)^3$, and the
  edge-free operator acts on that; the Kerr route forms $E^3$ from the whole field
  under the lattice's collar. The two sources agree when the field's cube vanishes in
  every taper and no band removes part of the drive. They do not otherwise: for a
  5 fs pulse at 800 nm centred 27.5 fs from the middle of a 60 fs window with 5 fs
  tapers, on a 120 fs lattice, the two source spectra differ by 0.82 in relative
  $L_2$ norm over 90 nm–3.2 µm, and by less than $10^{-14}$ when the pulse is
  centred (the reviewer's figure, reproduced for this revision). The Kerr identity is
  therefore a test of the maps in the localised, unfiltered limit, and nothing more.

#### 4.5 The freed-electron continuation at several modes

SEP 60 §4.3 adds to the source of each node the transform, divided by $i\omega$ on
the active bins, of a current *rate*

$$
\rho\,s\,\frac{e^2}{m_e}\,c(t)\,\bar n(r_q,t)\,E_d(r_q,t),\qquad c=g_L\,(1-g^2)
\ \text{from the window's centre},
$$

where $\bar n$ is the node's escaped norm as the provider returns it up to the
window's last sample, held at that value afterwards, and $E_d$ is the node's driven
field *before* the window's gate. It is linear in the node's norm and in the node's
field and is projected with the current, so at several modes it gives light that
trails the pulse the plasma response of the electrons already freed at that node. It
says nothing about the bound response outside the plateau: under `tdse_native`
nothing supplies one there (SEP 60's assumption A3). SEP 60's property P2 is a
statement about free charges, and is tested here as that (T8).

#### 4.6 The radial rule, and what node convergence requires

**What the rule must integrate.** Products of mode profiles with a function of the
local field. For a cubic response the integrand is a quartic. Its largest error over
*all* index combinations, relative to the largest overlap, for Gauss–Legendre in
$\xi=r/a$ (the rule of `radial_rule="gauss"`), against a 400-node reference:

| Modes | n = 8 | n = 12 | n = 16 | n = 20 | n = 24 |
|---|---|---|---|---|---|
| 2 | 9.3e-4 | 3.8e-8 | 5.5e-14 | rounding | rounding |
| 3 | 5.0e-2 | 3.2e-4 | 4.6e-8 | 6.0e-13 | rounding |
| 4 | 1.9e-1 | 1.8e-2 | 1.2e-4 | 3.3e-8 | 1.3e-12 |
| 6 | 2.3e-1 | 1.7e-1 | 8.8e-2 | 3.6e-3 | 1.7e-5 |

For the sextic of a fifth-order current at four modes: 1.7e-2 at 12 nodes, 5.9e-3 at
16, 2.4e-4 at 20. This worst case is dominated by overlaps of the highest mode with
itself. It is not a relative tolerance for any particular overlap, nor for a weak
mode or an observable with cancellation: at 16 nodes the three ratios of §4.2 are
exact to $10^{-12}$ in absolute terms while the worst case is $1.2\times10^{-4}$.

**What it does not bound.** The atomic current is not a polynomial in the field. The
one-mode study behind the field-scale rules found structure of about 2% along
$\eta^2$ needing 15 to 20 Gauss nodes in $r/a$ for a sub-percent source
([radial nodes](../../../guide/waveguides/radial-quadrature.md)), on one waveform and
one SAE setup (#250). Several modes add the modes' radial oscillation and a waveform
that differs from node to node in shape and not only in scale.

**The requirement.** The route does not choose a node count and cannot certify one.

1. It admits only rules whose convergence is spectral for the polynomial part and
   whose nodes are fixed through a run and recorded.
2. With a Gauss–Kronrod rule it records a same-row indicator: the embedded Gauss
   rule's projection of the same node currents, at no atomic cost. The existing
   comparison is one norm over all modes, in which an error of a weak mode is
   invisible; this SEP makes it per mode, each with its own norm and rounding floor,
   for the complete and the remainder source on the active band (the existing mask).
   `tdse_last_evaluation` keeps the last evaluation only, as today. In addition the
   run's execution record keeps, per mode, the largest relative difference above its
   floor over the evaluations of *accepted* trials of the session, with its position,
   evaluation number and purpose; rejected trials are counted and not ranked; a
   resumed session starts its own. It is an indicator, not a convergence check: both
   projections can miss the same radial feature (SEP 12).
3. It states in the manual that a multimode TDSE result is converged in nodes only
   when the observable has been shown not to move against a larger rule, and gives
   the counts measured in section 7.3 with their fields, preset and window.

Starting points until the qualification is run: 12 Gauss nodes for two to four modes
(the campaign's choice), 16 where the budget allows. Six modes need 20 or more.

#### 4.7 Modal walk-off against the fixed atomic window

The atomic window and the time grid are fixed in one co-moving frame. With
$n_{\rm eff}\approx n_{\rm gas}-u_{0m}^2\lambda^2/(8\pi^2a^2)$ [1], HE₁ₘ trails HE₁₁ by
$(u_{0m}^2-u_{01}^2)\lambda^2/(8\pi^2a^2c)$ per metre: 9.5, 26.6 and 51.3 fs/m for
HE₁₂, HE₁₃ and HE₁₄ at 800 nm and $a=265$ µm. Over 4.05 m that is 38, 108 and 208 fs
against a 60 fs window with a 50 fs plateau; over 8 cm, HE₁₄ slips 4.1 fs. Light in
a higher mode that leaves the plateau keeps its linear propagation, loses its bound
nonlinear response, keeps its plasma response only with the continuation, and is
absorbed at the time grid's collar as in a rate-model run. This is the finite-memory
approximation of SEP 20 §4.6 with a longer reach. The only evidence that it is
harmless is at one mode (the campaign's reduced-atom runs gave the same dispersive
wave on atomic windows of 60 and 120 fs), and nothing in the code checks it.

**What is proposed is a record, with no safety claim and no warning.**

- *At run start,* per mode, the group delay accumulated over the run's own segment,
  integrated along $z$ from the modes' group delays at the reference frequency as
  `_warn_capillary_walkoff` integrates them (so that a pressure gradient is
  followed), given both in the run's frame and relative to HE₁₁, with the segment's
  ends and the window's plateau.
- *At every evaluation,* `window_field_share`: for each mode, the leading and the
  trailing share of $\sum_t a_m(t)^2$ outside the plateau, with $a_m$ the modal time
  amplitude of the *driven* field (after any drive band, before the gate) on the
  fine lattice, and the plateau the samples with $o_-\le t_n\le o_+$, as #1029's
  `continuation_node_record` takes them. It is a field measure, not an energy (an
  energy needs the frequency-dependent weight of conventions §4). The whole field's
  share is the same with $\sum_qA_qE_d(r_q,t)^2$. A mode whose sum is below the
  rounding floor of its transform has `null` (HE₁₂ is exactly empty at an HE₁₁
  launch); a run without a window has no record. The assembly computes it where the
  modal amplitudes exist, in a function beside `node_fields`.

#### 4.8 Cost

Each node is one atom in every evaluation, and an evaluation is
$\lceil n_{\rm nodes}/\mathtt{max\_batch\_rows}\rceil$ provider calls, each charged
against `max_atomic_calls`:

$$
T\approx N_{\rm eval}\sum_{\rm calls}t_{\rm call}(\text{rows}),\qquad
N_{\rm eval}\approx N_{\rm accepted}+N_{\rm rejected}+N_{\rm startup}.
$$

The four-mode default, 33 Gauss–Kronrod nodes, with the default
`TDSEExecution()` is two calls an evaluation, of 32 rows and of one. A run should set
`max_batch_rows` to its node count, as the campaign did, or to a divisor of it.
$t_{\rm call}$ is close to linear in rows on a CPU once the cores are busy. The
campaign's one-mode runs use six field-scale nodes (175 to 237 s a call for the fast
haCC(1) preset on 16 cores of a shared node), and its four-mode run took 1.34 times
the accepted steps. Together about three times a one-mode run for four modes on 12
nodes; the time of a 12-row call was not recorded (Q8 of section 7.3). The optical part is
negligible (0.9 to 1.3 ms an evaluation in the first implementation). The binding's
memory estimate already counts the host histories per node and sample, the transport
copies of the largest chunk, and, from #1029, one more history for the continuation;
the provider's plans are admitted from their measured ledgers, one plan per distinct
chunk size, and a split evaluation therefore holds two.

### 5. Proposed interface

No new public class and no new keyword. `Simulation.from_capillary` and
`prop_capillary` accept `tdse=` with `modes=M`, or a supplied list HE₁₁…HE₁ₘ, and a
`"gauss"` or `"gauss_kronrod"` rule:

```text
simulation = Simulation.from_capillary(
    265e-6, 4.05, "He", fill, wavelength=800e-9, fwhm=5e-15, energy=1.25e-3,
    modes=4, radial_rule="gauss", n_r=12,
    trange=60e-15, wavelength_limits=(9e-8, 3.2e-6), noise=None,
    tdse=response, tdse_execution=TDSEExecution(max_batch_rows=12),
)
```

- **One fill.** At several modes every mode must have the first mode's gas and
  mixture and its density path: the same path object, or two constant paths of equal
  value. Any other pair is refused, whether or not the two happen to agree somewhere,
  with the remedy in the message (build the modes on one shared profile, as the
  capillary constructor does). An explicit response density (the `density` argument
  of `translate.assembly.assemble`) is refused beside a TDSE response of several
  modes: the atoms' density must be the one in the modes' own indices. One mode keeps
  today's behaviour in both respects.
- **Policies.** Section 2: `tdse_native` in Phase 1; argon's two other policies, the
  drive band and the continuation when Phase 2's tests exist; the
  single-active-electron model's `optmat_cubic` and `tdse_shadow` refused at several
  modes by name.
- `current_numerator(grid, n_modes=1)` gains the mode count;
  `MULTIMODE_RADIAL_RULES` names the admitted rules.
- **The cost warning stays, reworded.** For several modes `TDSECostWarning` gives the
  nodes and the calls of an evaluation and points to the node guidance. (The first
  implementation was silent.)
- **Records** (execution record, outside the identity): the group-delay record and
  `window_field_share` of section 4.7; the per-mode indicator and its extrema of
  section 4.6.
- **Archive.** The session context of a run of several modes gains `n_modes`, the
  rule's `modal_profiles` $U$ (the area weights $A$ are there already), and the two
  arrays the code applies under their own names, `transform_synthesis` (which includes the pad
  scale, stored beside it) and `transform_projection`. A one-mode context is
  unchanged. Evaluations stay one row per node. The archive is a history of
  evaluations, predictors and rejected trials included, of a drive that may be
  band-limited. Projecting an archived current onto the modes again needs each
  mode's power weight at the stage, which is a property of the compiled problem and
  not of a position and a density: the problem is rebuilt from the optical file,
  which the archive names by its configuration hash. No energy balance is claimed
  from the archive.
- **Refusals** (`TranslationError`, each naming what it wants): a mode list that is
  not Marcatili HE₁₁…HE₁ₘ in order and x-polarised, with the list in the message; a
  profile subclass; unequal core radii; a taper; a fill that is not the target's or
  not the first mode's; a density override; a rule outside
  `MULTIMODE_RADIAL_RULES` or not radial-only polar; a policy outside the list above.
  A native GPU build refuses the problem as it does at one mode.
- **One mode** keeps its checks, messages, numbers, descriptor identity and
  configuration hash.

### 6. Implementation strategies

**Re-implement, not rebase.** Tried for this draft with `git apply --check` against
`1949f412`: of the branch's eleven source files, six do not apply (the native stage
terms and trial stage, the Python host source, the shared assembly's module text,
`driver/simulation.py` and `translate/assembly.py`), and `translate/tdse_source.py`
applies textually but calls a helper, `_helium`, that `main` has replaced by
`_material(mode, target)`. The design is kept; the code is written again on the
present files, and its tests are ported.

- **Layers.** Translation (admission, the numerator, the departures list), the shared
  assembly (the per-mode indicator, the window record), the driver (the cost warning,
  the archive context, the records) and the native engine's host rows.
- **Admission.** The family check of section 3.2 with the fill rule of section 5 in
  place of its per-mode species check, calling `_material(mode, response.target)`.
- **Native.** The two host rows become `(n_columns, n_omega)`, contiguous with the
  column slowest; the stage's entry and finish kernels index them by column already.
  No seam field changes, so the frozen tables of `tests/backends/test_driver.py` are
  untouched; the kernel contract's sentence on the hook's rows is corrected.
- **Identity.** Nothing is added to the descriptor: the mode set and the rule are in
  the run's identity already.
- **Base branch.** See Q1.
- **Cost in code.** About 250 lines of code, 120 of docstrings and comments and
  1,300 of tests. No dependency.

### 7. Verification and validation

#### 7.1 Tests with the manufactured provider (default and medium lanes)

**Conduct.** No test runs a full-length propagation. A TDSE run refuses a fixed
schedule, so two runs are given the same steps by setting the initial and the
largest step equal (about ten steps of $2^{-20}$ m); every comparison first asserts
that the two accepted sequences of positions are equal and then compares at equal
planes, whatever retries or diagnostic calls differ. Equality bit for bit is asserted
only of copied data and identities (stored maps, row labels, hashes, descriptor
strings). Anything recomputed, a restart included, is held to a rounding bound
derived as [testing.md](../../testing.md) §3 and SEP 25 require.

| | Test | Quantity and acceptance |
|---|---|---|
| T1 | **The Kerr limit.** A cubic remainder $\epsilon_0\gamma\,\partial_tE^3$ against `KerrResponse(chi3=γ, thg=True)` on the same modes, rule and steps, with no atomic window and a pulse whose cube in either taper of the lattice's collar is below $10^{-12}$ of its peak; 2, 3 and 4 modes; both backends; with HE₁₂ launched beside HE₁₁ on a Gauss–Kronrod rule; with the manufactured provider of each atomic model | each mode's field within $10^{-8}$ of that mode's nonlinear change plus the rounding bound. It tests the maps and nothing about gates or bands (§4.4) |
| T2 | **The source in SI, before any propagation.** At the start-up evaluation of an HE₁₁ launch with the cubic remainder, on 16 nodes, at two pad scales (`TDSESampling(1)` and `(2)`): (a) mode 1's projected source against the expression of §4.2 evaluated by the test for the current $n_0\,\epsilon_0\gamma\,\partial_t(U_{q1}a_1)^3$, with $\sum_q\mathsf P_{1q}U_{q1}^3$ replaced by $(\epsilon_0c/2)\,Q_{1111}$ from the test's own 400-point integral of Bessel functions, so that the pad and crop scales, the normalisation and the sign are each checked once; (b) each higher mode's source against $(W_1/W_m)(Q_{m111}/Q_{1111})$ times mode 1's, with the signed ratios of §4.2, HE₁₄'s reversal included | on the bins where mode 1's source exceeds $10^{-6}$ of its largest: (a) within $10^{-9}$ of that largest value; (b) within $10^{-11}$ of mode 1's source at the bin. Both plus the assembly's rounding floor, which is also the absolute floor on the other bins. Set by the three overlaps' own quadrature error at 16 nodes (below $10^{-12}$), not by the worst case of §4.6 |
| T3 | Coherent growth over a segment short against every mismatch length: generated HE₁₂ energy against length and launched energy | exponents 2 and 3 within 1% over a factor four in each |
| T4 | One mode unchanged: the descriptor identity and configuration hash of a pinned one-mode haCC configuration; a stored one-mode field written before the change | equal strings; the field within the rounding bound |
| T5 | Backend parity at two and three modes: SEP 49's tests (start-up evaluation, call sequence and ledgers, eight steps, failures, a held SIGTERM, the memory ledger) | as SEP 49 asserts each at one mode |
| T6 | The machinery at two modes: cap and resume; SIGTERM and resume; archive rows and stored maps; the domain record; a cap that falls before a split evaluation (33 nodes, 32 rows a call), which must be refused before its first chunk; a failure on the last chunk of a split evaluation; with a pressure gradient, each mode's source recomputed from the archived node currents, the stored maps and the live problem's power weights | a resumed run within the rounding bound of the uninterrupted one at equal planes; maps and labels exact; charges and failure records as at one mode; the replayed source within the rounding bound |
| T7 | Every refusal of section 5 by name. For the fill: unequal pressures; two paths equal at the entrance and different beyond; a density override; and one shared gradient, which passes. The cost warning's text | messages; the one-mode checks unchanged |
| T8 | **Composition, against references the test builds itself** (Phase 2). (a) The cubic remainder with an atomic window and a pulse centred in the trailing taper, at two modes: against $\mathcal F[g\,S]-\mathcal F[g'S]/(i\omega)$ with $S=\epsilon_0\gamma\,\partial_t(gE_q)^3$ per node, projected by the test. (b) Argon's complement and cubic replacement with a drive band, a field with a component beyond the band's stop and light in a taper, at two modes: the atom's part from the gated, band-limited drive and the optmat term from the whole field, as SEP 56's check 18 does at one mode. (c) The free-current experiment: escaped norms born at one time inside every plateau, different at each node, with HE₁₂ delayed into the trailing taper so that the field changes sign across the bore; each mode's continued source for windows of 40, 60 and 80 fs against the whole-lattice free-charge solution | within the rounding bound, counted as SEP 60 counts it for its T2, plus for (c) its alias diagnostic. Each case also asserts what would hide an error: (a) differs from the Kerr source by more than 0.1 in relative norm; (b) the rejected component changes the optmat term and not the atom's; (c) the term is above its floor for every scored mode, and the held source alone differs from the reference by more than ten times the tolerance. A mode whose reference is below the floor is compared with the floor |
| T9 | The window record: HE₁₂ launched with a known delay; a mode that is exactly empty; no window | equal to the test's own sums over the same samples within the rounding bound; `null`; absent |
| T10 | The indicator: per mode against the test's own coarse projection of the same rows; an error planted in HE₁₂ that the all-mode norm hides; exact cancellation; a worse evaluation earlier in the run; a rejected trial; a resume | within the rounding bound; the ledger shows no added call; flagged per mode; floor-dominated and so `null`; kept in the extrema with its position; counted and not ranked; a new session's record |
| T11 | A short balance, instrumented in the test: (a) a lossy guide and a linear atom (zero remainder): no nonlinear work; (b) the cubic remainder at two modes: per mode, the work of the source on the field (the sign of SEP 12 §4.9), integrated by the test with the trapezoid rule over the accepted planes from its own evaluation of the law, against the change of modal energy less the linear loss, on a segment where neither collar holds field | (a) the run equals the linear propagation of the same guide within the rounding bound; (b) the defect falls with the square of the step over two halvings (order 2 within 0.3) and at the finest step is below $10^{-4}$ of the mode's energy change, or below the rounding bound for a mode that changes less than that |

#### 7.2 The installed provider (by hand, minutes)

A capped two-mode run of a small custom haCC basis on three nodes, stopped at three
calls and resumed to five, on both backends, compared at equal planes: within
$10^{-9}$ in relative field norm (set, not derived; the first implementation measured
below $10^{-11}$). It shows the plumbing with real provider records, not accuracy.

#### 7.3 Qualification with the real atom (specified here, run later on a cluster)

Criteria are fixed here, before any number is seen; each result is recorded in Part
II, met or not, with the implementation commit, the configuration hashes and the
digests of the input planes.

**Scoring.** Comparisons are on the in-band bins (the requested wavelength limits;
the collars are excluded and nothing is collar-weighted), in three bands: the whole
band, 90–200 nm, and 900 nm to the long limit. In each band the scored quantities
are the total over modes and every mode that holds at least $10^{-3}$ of the
*reference's* quantity in that band. The set is fixed from the reference and not
changed. A quantity below $10^{-6}$ of the reference's whole-band total is reported
and not scored. A source is compared by relative $L_2$ difference, a propagated
plane by spectral energy. The criterion is 1% in the whole band and 2% in each of
the other two.

| | Check | Runs | Criterion |
|---|---|---|---|
| Q1 | **Node ladder on stored planes.** One source evaluation, with `max_batch_rows` equal to the rule, of three planes, on Gauss rules of 8, 12, 16, 24, 32 and 48 nodes; haCC(1) fast preset, the production window. The planes are from a four-mode parent run on the production grid, taken by rule: the saved plane nearest a quarter of the length, the one of largest peak power, and the one with the largest rise of 90–200 nm energy since the plane before. Unless the maintainer decides otherwise (Q2 of section 12) the parent is the built-in rate model, which can be rerun from the commit | 18 evaluations and calls, 420 rows | The reference is the finest rule, and is *stable* if the next finest agrees with it within a fifth of the criterion; if not, the ladder is extended by 16 nodes at a time, and the result is "not converged" at 96. The recommended count is the smallest rule that meets the criterion at all three planes *and* above which every rule of the ladder meets it. It is always below the reference. The guidance is for those fields, that preset and that window |
| Q2 | **Propagated node check.** About 8 cm from the third plane, at the recommended count and at the next finer rule of the ladder, each at the production tolerance and at half of it; identical fields, grid, position and fill, each run from the plane with a fresh history | four short runs | The two rules agree within the criterion at both tolerances. Controller sensitivity, the difference between the two tolerances at one rule, is reported separately and must be below half the criterion for the comparison to count; if it is not, the tolerance is tightened and the four runs repeated. Nothing is subtracted |
| Q3 | **Mode ladder.** Full length at one pressure: the built-in rate model at four and six modes; a law through the atomic binding at four and six (a proxy, reported as one); the real atom at two and four | two atomic runs | the 90–200 nm total at four modes within 3% of six, for the rate model and for the proxy. The real atom's pair is reported without a criterion. This qualifies the two cheap models' mode convergence. It leaves open the real atom beyond four modes and the sensitivity of #289 |
| Q4 | **Window.** A four-mode parent with the rate model on a lattice requested at 100 fs, from the entrance, so that nothing is clipped before the comparison; from its plane 1 m before the exit, the real atom over that metre (HE₁₃ and HE₁₄ slip 27 and 51 fs; HE₁₂'s 9.5 fs is not resolved) with windows of 60 and 100 fs, continuation on, and the 60 fs window again with a 12 fs taper (the record has one taper for both ends, so the leading one cannot be varied alone) | three runs of a quarter length | 60 against 100 fs within the criterion. Every run's window record is reported, for the runs that fail as for those that pass. Whether the shares of passing and failing runs separate is reported and decides nothing here. A failure traced to #1030 is recorded as such |
| Q5 | **Backends.** A capped run of the production preset at two modes on `numpy_ref` and native, compared at equal planes | two capped runs | relative field difference at most $10^{-9}$ (as §7.2) |
| Q6 | **Resume.** The native run of Q5 stopped at the cap and resumed | one | within the same bound of the uninterrupted run at equal planes |
| Q8 | **Cost.** From Q1, seconds per call at 8, 12, 16, 24, 32 and 48 rows; from the production runs, at 6 and at the recommended count; each with the machine, the threads, the provider's set-up time and whether its cache was warm, and start-up and rejected evaluations counted apart | none new | recorded ([#247](https://github.com/LupoLab/solprop/issues/247)) |

There is no Q7: an energy balance over a real run would need the accepted-step
states and the spectral collar's removal (#236), which a run does not save; T11 is
its short, instrumented stand-in. Q1 costs a few hours; Q2 and Q5–Q6 a day; Q4 about
three quarters of a four-mode run; Q3's atomic runs are production runs.

### 8. Documentation

- [The TDSE page](../../../guide/media/tdse.md): the scope and entry-point statements, a
  subsection "Several modes" (what is synthesised and projected, one fill, the
  admitted rules and policies, calls per evaluation, walk-off and what the window
  record is and is not, the continuation's role), and the limitations list.
- [Radial nodes](../../../guide/waveguides/radial-quadrature.md): a multimode row with
  its measured counts, their fields and the warning that they are one case's.
- The `from_capillary` docstring; `kernel-contract.md` (the hook's rows);
  `architecture.md` where it says one mode.
- A changelog fragment (`added`). No gallery example: a multimode TDSE run is hours.

### 9. Compatibility and impact

- No changed default, no output-schema change, no seam change, no new dependency.
- One-mode runs: same numbers within rounding, same descriptor identity, same
  configuration hash (T4). Their identities change when SEP 60 merges, for its own
  reasons.
- A refusal message changes wording: "TDSE requires a scalar one-mode field grid"
  becomes "TDSE requires a scalar field grid".
- `tdse_last_evaluation` gains per-mode entries beside its existing ones; the
  archive's context gains keys for several modes; neither schema string changes.
- Luna.jl has no atomic response; nothing is added to the differences page.

### 10. Alternatives considered

- **A TDSE-specific projection.** Rejected: the Kerr route's maps hold each mode's
  profile, weights and normalisation, and one path keeps the two sources comparable
  where they should agree (T1).
- **Project the total current, then subtract a modal linear term.** Rejected (§4.3).
- **Comparing density paths by value at the entrance,** as the planar grid does. It
  admits two paths that part downstream, and the first mode's would be used.
- **A field-scale rule for several modes.** Not possible as such: the node waveforms
  differ in shape.
- **A Gauss rule in the area coordinate $s=\xi^2$.** The profiles are entire functions
  of $\xi^2$, so such a rule reaches a given polynomial degree in $\xi$ with half the
  nodes. Computed for this draft, the evidence is mixed. At four modes its worst
  quartic error is 2.6e-2 at 12 nodes (against 1.8e-2 for the rule in $\xi$) and
  3.2e-7 at 16 (against 1.2e-4). On a tunnelling-like integrand, $\exp(-b/|E|)$ of
  two illustrative four-mode fields, it was better by factors of 3 to 14 at 12 and 16
  nodes and no better at 20. It would be a new rule to implement and qualify. Not
  proposed here (Q6 of section 12); the stored planes of section 7.3's Q1 are where it
  should be tried.
- **A warning from the window record,** with a threshold taken from the largest
  share among runs that pass. Withdrawn: a short segment cannot exercise walk-off,
  and passing and failing runs may share a value.
- **An energy balance from the raw archive.** Withdrawn (section 5).
- **Requiring an explicit `n_r` at several modes.** Considered instead of the warning
  (Q3 of section 12). **A window that follows each mode.** The atom at a node sees one field.
  **Refusing on native.** Unnecessary: the engine change is a few lines.

### 11. Phases

All on one branch, `feature/sep-0063-multimode-tdse`, in one pull request (SEP 0 §6).
Each phase is runnable alone, on `main` as it then is and without SEP 64.

1. **Admission and the native rows.** `tdse_native` at several modes, the fill rule,
   the cost warning, the per-mode indicator and the window record; tests T1 to T7,
   T9 to T11; the manual pages.
2. **Composition.** Argon's complement and cubic replacement with the drive band;
   the continuation (needs #1029 on `main`, or the branch stacked on it); test T8;
   the installed-provider check of §7.2. If SEP 64 is on `main` by then, the joint
   test of one law at two modes is added here; if not, it is SEP 64's to add.
3. **Qualification record.** Q1, with the manual's node guidance. Whatever else of
   section 7.3 has been run is recorded; the rest moves to #246 with its criteria as
   written here: Q2 (propagated node check), Q3 (mode ladder), Q4 (window), Q5 and Q6
   (backends and resume with the production preset), Q8 (cost), and Q1 repeated on
   planes of a real-atom parent.

### 12. Open questions

These were questions for the maintainers; the Q1 to Q8 of section 7.3 are checks.
John Travers settled Q1 to Q5 on 2026-12-24, each as recommended, and accepted the
criteria of section 7.3 as written.

- **Q1. Base branch.** *Settled:* on top of SEP 60's continuation, so that the
  identities of TDSE runs change once, in one release. #1029 was merged into #986's
  branch on 2026-12-24, so the branch here is stacked on #986, or starts from `main`
  once #986 has merged.
- **Q2. What gates Final, and on which planes.** *Settled:* Final after Q1 on planes
  of a rate-model parent, which anyone can regenerate from the commit; the list of
  section 11 goes to #246, with Q1 on real-atom planes first. The route is then
  released at research status with one node ladder on rate-model fields, and says so.
- **Q3. Warning or refusal for a default rule at several modes?** *Settled:* the
  warning.
- **Q4. Which policies at several modes.** *Settled:* as drafted: the native
  remainder for every model; argon's two others when T8(b) exists; the
  single-active-electron model's two others refused.
- **Q5. One fill by identity.** *Settled:* yes. Two separately built, equal gradient
  paths are refused. The rule can be relaxed later to a comparison of values without
  changing any run it admits today.
- **Q6. A rule in the area coordinate.** *Recommended, not yet decided:* an issue,
  opened when this SEP is accepted, with the numbers of section 10 and a trial on
  Q1's stored planes.

### 13. References

1. E. A. J. Marcatili and R. A. Schmeltzer, "Hollow metallic and dielectric waveguides
   for long distance optical transmission and lasers," *Bell Syst. Tech. J.* **43**, 1783
   (1964). doi:10.1002/j.1538-7305.1964.tb04108.x

## Part II — Implementation record

### Phase 1 — admission and the native rows (2026-12-25)

**What was built.** Section 5 for the native remainder. `translate/tdse_source.py` admits
HE₁₁ to HE₁ₘ of one untapered capillary with one fill, on a radial Gauss or
Gauss–Kronrod rule; one mode keeps its own checks and messages. The node synthesis, the
subtraction, the gate and the projection of `backends/tdse_source.py` already ran over
nodes and modes, so the source needed no new arithmetic. New there are the per-mode
comparison with the embedded rule, its extrema over the accepted trials, and the
window's field share. In the native engine the host source's two rows became one row per
mode column. The driver records each mode's group delay with the integral the
capillary's walk-off warning already used, and the archive's context holds the modes'
profiles and the two maps.

**What was tested.** T1 to T7 and T9 to T11 of section 7.1, on both backends where the
table says so. One mode is unchanged: a one-mode coupled-channel run has the descriptor
identity and the configuration hash it had before this branch, and the final field
stored by the earlier code to the last bit on the machine that wrote it (the test allows
the rounding bound).

**Differences from Part I.**

- Section 5 says that one mode admits an explicit response density and several do not.
  `translate/validation.py` already refuses one beside every TDSE response, so nothing
  was added.
- The per-mode floors are the source's own rounding floors of that mode, so a mode's
  relative difference is `null` exactly when its rows cancel to rounding.

### Phase 2 — composition (2026-12-25)

**What was built.** Argon's `optmat_cubic` and `optmat_complement` are admitted at
several modes, with a drive band. No source code was needed for these or for the
continuation: each is formed node by node before the projection.

**What was tested.** T8 of section 7.1 with references the test assembles itself: (a) a
cubic atom in the closing taper, (b) both argon policies with light beyond the band's stop
and light in a taper, (c) free charges for windows of 40, 60 and 80 fs with HE₁₂ behind
HE₁₁. T1 was added for the manufactured providers of the single-active-electron model and
of argon's. SEP 64 is not on `main`, so the joint test of one law at two modes is its to
add.

### Phase 3 — the node ladder (2026-12-25)

**Q1 is met: 24 Gauss nodes, on rate-model planes.** `scripts/research/sep63_node_ladder.py`
runs the parent, chooses the planes by the rule of section 7.3, evaluates and scores:

```text
uv run python scripts/research/sep63_node_ladder.py --output DIR --cache DIR
```

**The parent** is the built-in rate model on native at 48 Gauss nodes: HE₁₁ to HE₁₄ of a
265 µm capillary 4.05 m long, a uniform 200 mbar of helium, 5 fs and 1.25 mJ at 800 nm,
90 nm to 3.2 µm, 82 saved planes. The lossless collar at the grid's long-wavelength end
removed 1.1e-3 of the launched energy, which the run warns of. Configuration hash
`27e00d1f4a32`.

| Plane | $z$ | Peak power | Energy in HE₁₁, HE₁₂, HE₁₃, HE₁₄ (µJ) | SHA-256 |
|---|---|---|---|---|
| a quarter of the length | 1.00 m | 0.268 TW | 1187, 3.7, 2.1, 0.06 | `b4c999c05c8a` |
| largest peak power | 2.05 m | 0.396 TW | 1047, 7.7, 4.2, 0.20 | `18857c4fa426` |
| largest ultraviolet rise | 3.00 m | 0.334 TW | 821, 28, 8.9, 0.92 | `42721d635fc7` |

**The ladder**: haCC(1) fast, version 2, a 60 fs window with its continuation, one call an
evaluation. An entry is the largest difference from the reference over the total and the
four modes, all of which are scored everywhere, in percent: whole band / 90–200 nm /
900 nm–3.2 µm. The criterion is 1 / 2 / 2.

| Nodes | A quarter | Peak power | Ultraviolet rise | Met |
|---|---|---|---|---|
| 8 | 1.56 / 2.60 / 1.02 | 3.98 / 5.64 / 1.68 | 3.47 / 5.43 / 1.22 | no |
| 12 | 0.98 / 1.70 / 0.42 | 1.51 / 2.36 / 0.78 | 0.16 / 0.25 / 0.14 | no |
| 16 | 1.33 / 2.32 / 0.38 | 0.45 / 0.71 / 0.28 | 0.20 / 0.33 / 0.08 | no |
| 24 | 0.43 / 0.75 / 0.12 | 0.23 / 0.36 / 0.13 | 0.03 / 0.04 / 0.01 | **yes** |
| 32 | 0.49 / 0.86 / 0.11 | 0.23 / 0.37 / 0.10 | 0.02 / 0.03 / < 0.01 | yes |
| 48 | 0.06 / 0.11 / < 0.01 | 0.01 / 0.02 / < 0.01 | < 0.01 | yes |

- **The reference is 64 nodes.** Against 48 the ladder was not yet stable: 32 nodes differed
  from it by 0.54% at the first plane, where a fifth of the criterion is 0.2%. It was
  extended by 16 as specified, and 48 against 64 is stable.
- **The worst mode is HE₁₄** in nearly every entry. The total over modes is within 0.5% at
  12 nodes and 0.17% at 24.
- **The convergence is not steady at the first plane**: 16 nodes are worse than 12, and 32 no
  better than 24. The nodes' escaped norms there lie on one curve for every rule, and the
  slope of the norm at the window's end oscillates along it, so the rules seem to be
  resolving a rapid dependence of the atom on the local intensity, not disagreeing about it.
  This was seen in those records and not tested further.
- **Scoring.** The $10^{-3}$ of section 7.3 is applied to the source's $L_2$ norm, which
  scores more than its square would. Nothing fell below either threshold.
- **The preset.** Every plane exceeds the 2 × 10¹⁴ W/cm² at which version 2's fast variant
  holds for a pulse of any length, and every call was flagged for it. As an extra beyond
  Q1, the standard variant was run at 24 nodes on all three planes: the fast one differs from
  it by at most 1.4e-4, 1.4e-5 and 3.8e-7 at the three planes in any mode and band, far below
  the ladder's own differences. The limit concerns whole pulses, not these fields.

**Q8 in part.** Seconds a call, mean of the three planes, on 32 cores of an AMD EPYC 7763
shared with other jobs: 177 for 8 rows, 125 for 12, 170 for 16, 254 for 24, 410 for 32, 369
for 48 and 476 for 64. An earlier run of the same calls took 77 s for 8 rows and 722 for 64:
the machine's other load weighs as much as the row count, so treat them as an order. The
standard variant took 397 s for 24 rows. Set-up was 220 to 420 s with a warm cache, and 440 s
without one.

**Provenance.** The implementation and the script are at `7bdbe2f8b`, the provider at
Pyroraptor `31ccce5`, the response's descriptor `cc4737899b1c`. Configuration hashes for 8 to
64 nodes: `43bd1a1f2010`, `55209063d233`, `c80bb3d3855a`, `7b73066b1226`, `91b5cba0da48`,
`ca6826e4fcd5`, `5abd88a197d6`. This is the second run of the ladder. The first handed the
saved planes to the source as true-power amplitudes, without the conversion to the engine's
own, which the automated review found. That is 3e-6 of the driving spectrum here: the second
run changed no source by more than 4.3e-5 in any mode and band, and no digit of the table.

**Section 7.2's check passes** with the installed provider: a two-mode run of a small custom
basis on three nodes, stopped at three calls and resumed to five, on both backends, agrees
at equal planes within 10⁻⁹. It is a test (`tests/driver/test_tdse_hacc_installed.py`), which
CI skips for want of the provider.

**Not done here**, and moved to [#246](https://github.com/LupoLab/solprop/issues/246) with
their criteria: Q1 on planes of a real-atom parent, Q2 to Q6, and Q8 in production runs. The
count is therefore for these fields, this preset and this window, and for a source at a
plane, not for a propagated spectrum.

**Completion.** Both backends run the feature, and share the module that forms the source;
section 7.1's tests and section 7.2's check compare them. Section 12's Q6, a rule in the area
coordinate, is [#1076](https://github.com/LupoLab/solprop/issues/1076). This SEP is merged
with the pull requests it is stacked on, #1079 and #986.

## Part III — History

- 2026-12-22: Drafted. An unpublished first implementation of 2026-12-06 and its draft
  proposal (provisionally numbered 54) are described in section 3.2.
- 2026-12-22: Computed for the draft, in NumPy outside the package: the overlap
  quadrature errors of sections 4.6 and 10 (Gauss–Legendre in $r/a$ and in $(r/a)^2$
  against a 400-node rule, profiles $J_0(u_{0m}\xi)/|J_1(u_{0m})|$), and the walk-off
  figures of section 4.7 from reference 1's leading term.

- 2026-12-22: GPT-6 (AI) reviewed Part I, together with the external-atom draft (R1
  to R13, below).
- 2026-12-23: Revised after the review; every point is answered in *Response to
  review* below. Recomputed for the response, in NumPy outside the package: the signed
  overlap ratios and their errors at 16 nodes, the walk-off figures, the call counts
  of the node ladder, and the reviewer's comparison of a windowed cubic current with
  the Kerr source (0.82 at a 27.5 fs delay).
- 2026-12-24: Placed in the repository as SEP 63, with tracking issue
  [#1068](https://github.com/LupoLab/solprop/issues/1068). The review below is
  unchanged: its NN and MM are the placeholders the two drafts carried, for SEP 63
  (several modes) and SEP 64 (an external atom).
- 2026-12-24: John Travers settled questions Q1 to Q5 of section 12, each as
  recommended, and accepted the criteria of section 7.3. Section 12 was rewritten to
  record the answers; nothing else of Part I changed.
- 2026-12-24: Reviewed by John Travers (human), who read Part I and accepted it with
  the answers to section 12 recorded above. Q6 of section 12 (a rule in the area
  coordinate) stays with its recommendation: an issue. Accepted.
- 2026-12-24: Q1 of section 12 reworded before the merge, at the maintainer's
  instruction: #1029 had been merged into #986's branch, so the base is #986.
- 2026-12-25: Implemented in pull request #1080. The gate of section 12's Q2 is met (Part II,
  Phase 3). Status set to Final, the remaining checks moved to #246, and this document moved
  to the archive; merging the pull request is the maintainer's approval.
- 2026-12-25: The automated review of pull request #1080 raised three points, all right and
  all corrected there. The group-delay record took the frame's slope at the grid's reference
  frequency, which is wrong for a frame with a reference of its own. The record of
  evaluations outlived a session on a backend kept for another.
  The node ladder's script did not convert its saved planes to the engine's amplitude, and
  the ladder was run again (Part II, Phase 3).
- 2026-12-30: The haCC basis record gained a field for haCC(5)'s excited-ion channels
  (#1079), so every haCC identity moved. The hashes of Part II are those of the commit it
  names; no numbers changed. The radial-nodes guide now separates the counts for a
  propagated result (8 to 12 nodes) from this SEP's gate (24, for every mode's source).

### AI review — 2026-12-22

GPT-6 (AI), reviewing Part I together with the atomic-provider draft (MM).
I checked `1949f412`, the prototype described in §3.2, and the changes
in [#986](https://github.com/LupoLab/solprop/pull/986) and
[#1029](https://github.com/LupoLab/solprop/pull/1029) at `2d4ab2a5` and `6a7feb66`.
I agree with driving each atom with the coherent sum and subtracting first order
at the node. The native stage kernels already index the host rows by column.
My main questions are about admission, the independent references and the
strength of the qualification claims.

- **R1 (blocking, §§2, 3.2, 5–6, T7). What enforces one fill?**
  I tried `MarcatiliMode(265e-6, "He", p, m=m)` with 0.1 bar for HE₁₁ and
  0.2 bar for HE₁₂. Both pass `_material(mode, "helium")` with densities of about
  $2.47\times10^{24}$ and $4.94\times10^{24}$ m⁻³. With no override,
  `translate.assembly._density` takes the first mode's density. The capillary
  constructor can rebind supplied modes, but the lower-level simulation can
  supply them directly. Require one resolved gas and density path over the
  whole guide. What happens with an explicit density override? Test unequal
  pressures, paths that agree only at the entrance, and a common gradient
  that passes. Preserve the one-mode checks.

- **R2 (high, §§4.1–4.2, 5, T6). Which amplitudes do the maps act on?**
  Write $U_{qm}=e_m(r_q)/\sqrt{N_m}$ and let $A_q$ be the area weight.
  `modes.quadrature.mode_matrix` and `translate.modal` give
  $\mathsf S=(n_{to}/n_t)U$ and $\mathsf P_{mq}=(\epsilon_0 c/2)A_q U_{qm}$
  here. The padded raw inverse needs the synthesis scale. A physical time
  amplitude already has that scale. The source needs the reciprocal crop
  once (SEP 12 §4.7). Please distinguish those quantities, including what
  is stored in the archive. Test a non-unit pad and an absolute source in SI
  against an independently normalised integral. Ratios cancel common errors.

- **R3 (high, §§3.2, 4.6, T2). What is the complex overlap prediction?**
  I reproduced the quartic table against 400 Gauss points. For a pure HE₁₁
  launch the signed $Q_{m111}/Q_{1111}$ for $m=2,3,4$ are about 0.478542,
  0.022135 and **−0.002372**. At 16 points their absolute errors were below
  $7\times10^{-13}$, while the maximum over *all* quartics divided by the
  largest overlap was $1.16\times10^{-4}$. The latter cannot set a relative
  tolerance on a weak mode or an observable with cancellation. For a local
  source at one bin multiply the overlap ratio by $W_1/W_m$ for internal
  $a$, or $\sqrt{W_1/W_m}$ for output $b$, with $W_m=\mathrm{Re}\,n_{{\rm eff},m}$.
  At finite length include phase mismatch and loss. The prototype allowed
  for normalisation and mismatch and checked $m=2,3$. Add HE₁₄'s phase
  reversal, a resolved-bin mask and an absolute floor, or test the derivative
  directly before propagation.

- **R4 (high, §§4.2–4.4, T1/T8, §12 Q4, MM V2). When does Kerr equality hold?**
  The prototype used `atomic_window=None`. With a window the atom sees $gE_d$
  and the edge-free operator acts again on the current. MM review R8 gives
  a delayed pulse for which the spectra differ by 82%. Specify the localised,
  unfiltered limit for T1. For T8 use a rejected spectral component and light
  in a taper. Independently construct the cubic subtraction on the gated,
  band-limited drive and the optmat term on the full field (SEP 56 check 18).
  Exact cancellation within the atom can hide use of the wrong drive twice.
  Which test exercises SAE's third-order shadow and `optmat_cubic` at several
  modes? The argon complement alone does not cover those policies.

- **R5 (high, §4.5, T8, MM V12). Narrow P2 to the free-current experiment.**
  SEP 60 §4.3 adds a rate transformed and divided by $i\omega$ on active
  bins, with the density and calibration factors. Use the instantaneous norm
  through the trailing taper and hold it only afterwards. $E_d$ is the drive
  before temporal gating. A settled norm alone says nothing about the bound
  response outside the plateau. Extend #1029's T2 with a common birth inside
  every plateau, distinct nodal populations and a delayed higher mode that
  changes sign across the bore. Compare each mode to the whole-lattice
  free-charge solution, and show that hold alone misses it. Include aliasing,
  product and rounding errors and a floor for a vanishing projection.
  Window-to-window agreement can also occur with a missing term.

- **R6 (high, §§4.7, 5, T9). What exactly is a window share?**
  The proposed sum of $a_m^2$ is a field measure. True modal energy uses
  the frequency-dependent power weight (conventions §4). Define the whole
  field weighting, full versus filtered drive, leading versus trailing
  contributions and the outcome for an empty mode or no window. HE₁₂ is
  often exactly zero at launch. `node_fields` returns nodal fields and keeps
  `modal_t` local. Where will the modal samples be measured? For T9 use the
  actual discrete plateau indices or budget sampling error. For a varying
  fill integrate group delays as in `_warn_capillary_walkoff`. Distinguish
  delay relative to HE₁₁ from delay in the chosen frame and record the actual
  segment length.

- **R7 (high, §§4.6–4.7, 5–6, T10). Which diagnostics survive each evaluation?**
  In #1029 `_projection_comparison` takes one norm across all modes and
  `_current_part` reduces the error floors too. `embedded_same_rows` contains
  norms, floors and availability information. `tdse_last_evaluation` is
  overwritten. Specify per-mode reductions and floors for the complete and
  remainder sources, the band masks and the retention policy. If only extrema
  and the last sample survive, record their positions and trial status.
  Test a weak HE₁₂ error hidden by HE₁₁, exact cancellation, a worse earlier
  trial, rejection and resume. Compare the recorded numbers to an independent
  coarse projection of the same rows with no extra atomic call.

- **R8 (blocking for qualification, §7.3 Q1–Q2, §§11–12). What if Q1 selects 24?**
  Q2 would compare 24 with itself. A single half-tolerance difference
  cannot be subtracted as a known signed integration error. Require a
  distinct finer rule, agreement through the intervening refinements and
  evidence that the reference is stable. Extend the ladder when needed.
  Repeat both ends of the propagated comparison at tighter tolerance and
  bound controller sensitivity separately. Start from identical physical
  fields, grid, position and fill, with fresh histories when the rule changes.
  How are the three input planes selected and made reproducible before Final?
  Pin an implementation commit and plane provenance. Keep guidance specific
  to those fields and the preset, as [#250](https://github.com/LupoLab/solprop/issues/250)
  cautions.

- **R9 (high, §§2, 4.6, 7.3 Q1–Q3). What is scored, and against which denominator?**
  A mode below $10^{-3}$ of total energy can dominate the UV. Freeze the
  scored set across comparisons, include band totals and band-significant
  modes, and define absolute floors, active versus in-band bins, collar
  weighting, the dispersive-wave band and the criterion above 900 nm.
  In the reduced-law record I read 32.9 versus 32.8 µJ at 140 mbar and
  98.6 versus 98.5 µJ at 200 mbar for 12 versus 20 nodes. At 260 mbar the
  20-node four/six comparison is 145.3 versus 142.4 µJ, about 2.04% relative
  to six. Please report rounding and common rules explicitly. Identify the
  standard-model proxy run through the atomic binding separately from an
  independent rate-model run (MM V3). Q3 can qualify those proxies. What
  claim about the real atom or the sensitivity in
  [#289](https://github.com/LupoLab/solprop/issues/289) would still be open?

- **R10 (high, §§4.7, 7.3 Q4, §12 Q5). Can this segment calibrate a warning?**
  I recover 9.5, 26.6 and 51.3 fs/m. HE₁₄ slips only 4.1 fs in 8 cm against
  a 25 fs half-plateau, but about 208 fs over 4.05 m. Both runs can inherit
  the same clipped input or lose the same light to the temporal collar.
  Include a cheap delayed-mode case and a wider optical lattice starting
  before separation.
  Vary the leading taper independently. [#1030](https://github.com/LupoLab/solprop/issues/1030)
  reports UV sensitivity even before the peak. Check failing cases as well
  as passing ones. If the shares overlap, keep the record without claiming
  a safe threshold from the largest passing value.

- **R11 (high, §§5–6, T6, §7.3 Q7). Can the archive close the energy balance?**
  Position and density alone do not determine `power_weight_at`. Replay
  needs the guide, dispersion tables and interpolation, or the actual stage
  weights. The archived drive may be filtered, and trial evaluations include
  predictors and rejected steps. Specify the link to the full optical state,
  accepted-step integration and sign of work (SEP 12 §4.9), linear wall loss,
  both collars, band transfers and an absolute floor near zero.
  [#236](https://github.com/LupoLab/solprop/issues/236) documents missing
  spectral removal in the boundary monitor. First replay
  a varying-pressure source mode by mode in T6. Then test a lossy guide with
  zero nonlinear work. Which inputs for Q7 are actually saved in Q3?
  If they are too costly, specify a short instrumented balance check.

- **R12 (medium, §§4.8, 5, 7.2–7.3 Q1/Q8). Count evaluations and calls separately.**
  I get 33 nodes for the four-mode default and `_row_chunks(TDSEExecution(), 33)`
  splits them into 32 and 1. That is two charged calls per evaluation. With a six-row
  limit and separate evaluations Q1 takes $3(2+2+3+4+6)=51$ calls before diagnostics, even though
  276 rows divide by six. Report batch sizes, setup, cache state, startup
  and rejected work separately ([#247](https://github.com/LupoLab/solprop/issues/247)).
  Test a cap before a split evaluation and failure on its last chunk.
  Include provider plans, transport and continuation in the memory estimate.
  Which run supplies each timed batch size?

- **R13 (medium, §§3.4, 7, 11, MM §11). Which checks gate each branch?**
  `_check_tdse_execution` refuses fixed schedules. The prototype set the
  initial and maximum steps equal. Verify the accepted sequence and compare
  at equal physical planes even when retries or diagnostic calls differ.
  Keep exact checks for copied data and identity, and use SEP 25 bounds
  for recomputation and restart (T4–T6, T10, Q5–Q6). MM requires a two-mode
  comparison when available while §7.1 makes the ladder optional. Assign
  the joint test to whichever lands second and keep each first phase runnable
  alone. Confirm an explicit refusal for an unsupported harmonic band with
  [SEP 61](https://github.com/LupoLab/solprop/pull/1033). Which remaining
  qualifications will be tracked in [#246](https://github.com/LupoLab/solprop/issues/246)
  if Part II closes after Q1?

### Response to review — 2026-12-23

By the drafting agent (Fable 5.2). Every point was checked before it was answered:
the statements about code by reading `1949f412`, #986 at `2d4ab2a5` and #1029 at
`6a7feb66` (the heads have not moved), the numbers by recomputing them in NumPy
outside the package. Nothing of solprop was run, so what the reviewer *ran* (the two
`MarcatiliMode` objects of R1) is confirmed here from the code and not by repetition.
No claim of the review failed its check. Twelve points are accepted and one in part;
the two blocking points end in revisions, and R8 also in a question (Q2 of section
12). Below, Q1 to Q8 without a section are the checks of section 7.3.

- **R1. Accepted** (blocking). *Checked:* `_material` compares the species and the
  `OptmatKerr` record, not the pressure; `translate.assembly._density` returns an
  explicit `density` and otherwise `modes[0].density`; $p/k_BT$ at 0.1 and 0.2 bar is
  $2.47\times10^{24}$ and $4.94\times10^{24}$ m⁻³. The planar grid's own one-fill
  check compares densities at $z=0$ only, and the prototype compared radii there.
  *Changed:* sections 2, 3.1 and 5 define one fill as one gas, one mixture and one
  density path (the same object, or equal constants) and refuse anything else; a
  density override is refused at several modes; one mode keeps today's behaviour.
  T7 has the three cases asked for and the gradient that passes. Section 12's Q5 puts the choice
  of identity over sampled comparison to the maintainer.
- **R2. Accepted.** *Checked:* `mode_matrix` builds $U$ and
  `BASIS_NORMALISATION * (U * weights).T`; `multimode_transform` stores
  `matrices.synthesis * grid.pad_scale`; the numerator holds `crop_scale`.
  *Changed:* section 4.1 defines $U$, $A$, $\mathsf S$ and $\mathsf P$ and says which
  amplitude each acts on; section 5 stores $U$, the two arrays under the code's
  names and the pad scale; T2(a) is an absolute comparison in SI against an
  integral the test normalises itself, at two pad scales.
- **R3. Accepted.** *Checked:* the signed ratios 0.478542, 0.022135 and −0.002372;
  their errors at 16 nodes ($10^{-15}$ here, inside the reviewer's $7\times10^{-13}$);
  the worst quartic over the largest overlap at 16 nodes, $1.16\times10^{-4}$;
  `fourier.power_amplitude` saves $b=\sqrt{w}\,a$. The draft's T2 took its tolerance
  from the worst case, which was wrong. *Changed:* section 4.2 states the ratio with
  $W_1/W_m$ and the signs; section 4.6 says what the worst case is not; T2(b) tests
  the source at one evaluation, before propagation, for $m=2,3,4$ with a resolved-bin
  mask and an absolute floor; T3 keeps only the growth laws.
- **R4. Accepted.** *Checked:* the reviewer's case, recomputed: 0.819 at a 27.5 fs
  delay and below $10^{-14}$ centred, the same at 25 and 12.5 as. *Changed:* section
  4.4 states the limit; T1 is specified in it and claims no more; T8(a) and (b) use
  references built by the test on the gated, band-limited drive, with the optmat
  term on the whole field as in SEP 56's check 18, and each asserts that the wrong
  drive would fail. On the policies: nothing in the draft exercised the
  single-active-electron model's third-order shadow at several modes, so those two
  policies are now refused there, and argon's two wait for T8(b) (sections 2 and 5,
  and Q4 of section 12).
- **R5. Accepted.** *Checked:* #1029's `atomic_continuation_source` forms a rate from
  `_held_norm` (the returned norm up to the window's last sample, held after) and the
  fields before the gate; the projection divides its transform by $i\omega$.
  *Changed:* section 4.5 says exactly that and limits P2 to free charges; T8(c) is
  the free-current experiment with a common birth time, different nodal populations
  and a delayed mode, against the whole-lattice solution, with SEP 60's rounding and
  alias budgets, a floor, and an assertion that the hold alone misses it.
- **R6. Accepted.** *Checked:* `node_fields` keeps `modal_t` local;
  `_warn_capillary_walkoff` integrates `frame_quantities(...)[1]` along $z$.
  *Changed:* section 4.7 names the record `window_field_share`, says it is a field
  measure and not an energy, fixes the driven field, the leading and trailing parts,
  the whole-field weighting, the discrete plateau, the empty mode and the run
  without a window, and where it is computed; the start-of-run record integrates the
  delays along the actual segment and gives both references. T9 uses the same
  samples.
- **R7. Accepted.** *Checked:* in #1029 `_projection_comparison` takes
  `np.linalg.norm` over all modes with one floor, and `tdse_last_evaluation` is
  replaced at every evaluation. *Changed:* section 4.6 item 2 makes the comparison
  per mode with per-mode floors, for the complete and the remainder source on the
  existing mask, and states the retention: the last evaluation, and per-mode extrema
  over accepted trials with position, number and purpose. T10 has the five cases.
- **R8. Accepted** (blocking for the qualification), **with a question.** *Changed:*
  Q1's ladder now ends above any count it can recommend (48, extended until the two
  finest agree within a fifth of the criterion, "not converged" at 96), and requires
  agreement through every intervening rule. Q2 compares the recommended count with
  the next finer rule at two tolerances, reports controller sensitivity separately
  and subtracts nothing; both start from identical planes with fresh histories. The
  planes are chosen by a stated rule from a parent run pinned by commit, hashes and
  digests, and the guidance is tied to those fields and that preset. *The question*
  (Q2 of section 12): whether a rate-model parent, which is what can be reproduced
  before Final, is an acceptable source of planes for the gate.
- **R9. Accepted.** *Checked:* the record gives 32.9 and 32.8 µJ at 140 mbar and 98.6
  and 98.5 at 200 mbar for 12 against 20 nodes, and 145.3 against 142.4 at 260 mbar
  for four against six, 2.04%; the draft's "within 2%" was a rounding. *Changed:*
  section 2 gives the pairs, their common rules and the record's resolution, and
  labels the standard model's figures as a proxy run through the binding. Section
  7.3 has a scoring paragraph: in-band bins, three bands with a criterion each,
  band totals and band-significant modes, a set frozen from the reference and an
  absolute floor. Q3 separates the built-in rate model from the proxy and says what
  stays open: the real atom beyond four modes, and #289.
- **R10. Accepted.** *Checked:* 9.5, 26.6 and 51.3 fs/m; 4.1 fs in 8 cm; 208 fs in
  4.05 m. *Changed:* no warning is proposed and the record claims nothing (sections
  2, 4.7, 10; section 12's question about a warning is gone). Q4 runs a metre from a parent on a wider lattice
  from the entrance, reports failing runs as well as passing ones and draws no
  threshold. The cheap delayed-mode cases are T8(c) and T9. One limit: the window
  record has a single taper for both ends, so the leading taper cannot be varied
  alone without a change to that record, which is not proposed here.
- **R11. Accepted in part.** *Checked:* `power_weight_at(problem, z)` reads the
  compiled linear operator; the draft's "follows from the recorded position and
  density" was wrong. *Changed:* section 5 says what replay needs and that the
  archive holds predictors, rejected trials and possibly band-limited drives; T6
  replays a varying-pressure source mode by mode with the live problem's weights;
  T11 is a short instrumented balance (a lossy guide with no nonlinear work, and the
  cubic remainder with a fixed convergence rule). *Not taken:* an energy balance
  over a production run. It needs accepted-step states and the spectral collar's
  removal (#236), which Q3's runs do not save, so Q7 is withdrawn and said to be.
- **R12. Accepted.** *Checked:* `default_radial_order(4)` is 32, which a
  Gauss–Kronrod rule makes 33 nodes; `_row_chunks(TDSEExecution(), 33)` is 32 and 1;
  $3(2+2+3+4+6)=51$ calls for the first draft's Q1 at six rows a call. *Changed:*
  section 4.8 counts evaluations and calls and says what the memory estimate
  includes; the cost warning gives both; Q1 fixes `max_batch_rows` to the rule (18
  calls); Q8 says which run supplies each batch size and what is reported apart; T6
  has the cap before a split evaluation and the failure on its last chunk.
- **R13. Accepted.** *Checked:* `_check_tdse_execution` raises for a schedule.
  *Changed:* section 7.1 opens with how matched steps are obtained and verified and
  which assertions are exact; phases 1 and 2 are each runnable without SEP 64, and
  the joint test belongs to whichever merges second (sections 3.4, 11; SEP 64 says
  the same); section 11 lists what goes to #246 if Part II closes after Q1. On
  SEP 61: neither proposal's code is on `main`, so the refusal cannot be confirmed
  in code; section 3.4 now assigns it, with its test, to whichever merges second.
