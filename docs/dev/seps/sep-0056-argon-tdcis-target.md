# SEP 56 — Argon TDCIS target for the TDSE response

| | |
|---|---|
| **SEP** | 56 |
| **Title** | Argon TDCIS target for the TDSE response |
| **Author** | John Travers |
| **Drafting agent** | Fable 5.2 (2026-12-05) |
| **Status** | Draft |
| **Review status** | Not reviewed |
| **Reviewers** | — |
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
the same field; the controls of section 7 hold; a propagation takes steps long enough
to be affordable, which needs a rule for the short-wavelength limit of the grid; and
the cost of a call and of a metre of fibre is recorded.

A first implementation exists as a draft pull request written before this proposal
(section 3). This SEP is the design record it lacked. Its open questions are in
section 12.

### 2. Motivation and scope

Argon is the gas of most hollow-capillary experiments. A propagation in argon can
today use only the ionisation-rate models; the atomic response inside the loop is
limited to helium. The use case is a soliton self-compression run in an argon-filled
capillary near its compression point, where the measured dispersive wave and the
rate-model simulation disagree and the question is whether the atom's own response
beyond the Kerr term and a rate changes the result.

In scope:

- declaring an argon TDCIS response with a custom basis, binding it to the provider
  and assembling the source with the cubic replacement or the native policy;
- the atomic window with the cubic replacement;
- the weak-field consistency check against optmat's argon, as a diagnostic;
- a rule for the grid's short-wavelength limit, set by the model's first bound line
  (section 4.4);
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
- the first and third orders of that closed current, computed on a record truncated
  at the angular momenta those orders involve;
- research presets (a standard and a fast variant) with recorded sensitivities.

Issue [#968](https://github.com/LupoLab/solprop/issues/968) asks for the argon
target. The draft pull request
[#969](https://github.com/LupoLab/solprop/pull/969) implements the declaration, the
binding and the source (1,891 lines added and 278 removed in 28 files, tests and the
manual section included). It was written first, at the maintainer's direction, to
find out whether the route works at all. Pull request
[#971](https://github.com/LupoLab/solprop/pull/971), merged, fixed the provider
worker's thread placement, which the first argon runs exposed.

**What the first runs showed.** The runs relaunch a rate-model propagation of a
113 µJ, 800 nm pulse in a 125 µm capillary filled with 42.7 mbar of argon, at
1.5 m, near its compression point, with `rtol=1e-3`, `Multistep()`, six field-scale
rows and a 60 fs atomic window. The argon basis has a box of 80 bohr and $l\le 20$
(61 channels). The comment on #969 holds the numbers.

- A source call takes 4.6 to 4.9 minutes on 16 cores of an AMD EPYC 9B45.
- With the default-rate source in place of the atom, the relaunch reproduces its
  parent to $4.7\times10^{-5}$ over 2 cm.
- With a 110 nm short-wavelength limit the accepted step is 0.08 mm. With 125 nm it
  is 0.54 to 2.0 mm, 0.88 mm on average over 19.3 mm, with 3 steps rejected. With
  137 nm the 2 cm take 10 steps, none rejected, of up to 3.5 mm, in 51 minutes.
  Section 4.4 gives the cause.
- With the native policy at 110 nm the step is 0.33 mm.
- Over those 2 cm at 137 nm the exit field of the argon run differs from the
  default-rate run by $1.5\times10^{-2}$ in relative norm, and the run without
  ionisation differs from the default-rate run by $9.6\times10^{-3}$. The energy
  between 120 and 260 nm is 0.084 µJ with the atom against 0.039 µJ with either
  rate-model run. This shows that the atom changes the result at the size the use
  case is about; it is not a converged number.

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

- **Its linear and cubic responses are not argon's.** The static polarisability of
  TDCIS argon is about 17% above the measured one, and its cubic response differs
  likewise.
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
calculation: the same basis, absorber, spectral cut and time step. $j_1$ and $j_3$
are the first and third orders of the closed total current, not of the current
inside the box. The remainder

$$
R[E]=j_{\rm tot}[E]-j_1[E]-j_3[E]
$$

is therefore of fifth order in the field, exactly in the discrete model, and it
holds the ionisation current.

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

What this keeps and what it gives up:

- The linear index and the Kerr coefficient are the measured ones. A run with the
  remainder switched off is the Kerr-only run of the rate route.
- The frequency dependence of the model's cubic response is discarded with $j_3$,
  including its enhancement near the model's lines. optmat's Kerr term is
  instantaneous. The policy therefore suits fields whose content lies well below the
  first line.
- The fifth and higher orders, and ionisation, are the model's. Nothing rescales
  them: the scale is one.

The native policy, $J=n_0\,g\,(j_{\rm tot}-j_1)$ with no optmat cubic term, is the
source of the helium models. For argon it is a control, since the model's cubic
response is not argon's.

#### 4.4 The model's first line and the scored bins

After the pulse the atom is left with a coherence between its ground state and its
excited states, and the current rings at the line frequencies until the window ends.
The parts of this ringing that are of first and third order are in $j_1$ and $j_3$
and leave the source. The part of fifth and higher order stays in $R$. In the run of
section 3 the spectrum of the gated $R$ has a norm of 4.25 (arbitrary units) over
0.4 to 11.27 eV and 15.7 over the 1.1 eV above, around the 11.94 eV line.

The step controller scores every bin the run evolves. With the default region that
is up to $1.1\,\omega_{\max}$, the foot of the frequency window, where
$\omega_{\max}$ is the highest frequency of the grid:

| Short-wavelength limit | Scored bins end at | Below the line by |
|---|---|---|
| 110 nm | 12.40 eV | (above it) |
| 125 nm | 10.91 eV | 1.03 eV |
| 137 nm | 9.96 eV | 1.98 eV |
| 150 nm | 9.09 eV | 2.85 eV |

When the line lies among the scored bins the step collapses: 0.08 mm at 110 nm
against 0.88 mm on average at 125 nm and about 3 mm at 137 nm on the full basis. On
a small basis with the same lines ($l\le 3$, box 40 bohr, three rows) the steps are
12 to 30 µm at 110 nm, 0.55 to 2.5 mm at 125 nm, and about 3 mm at 137 and 150 nm
with no rejected step.

The source itself is smooth along the fibre: over 80 µm its second differences are a
few per cent of its first. Three changes did not lengthen the step: scoring the band
alone (`PIController(region="band")`) at 110 nm, a 15 fs taper of the window at
110 nm, the scalar carrier frame of `Multistep` at 125 nm, and a `Multistep` order
capped at 2 or 3 at 125 nm (the capped runs reproduce the default run, to
$3\times10^{-11}$ and bit for bit: the integrator stays at low order here). The step
grows with the distance of the scored bins from the line. This reads as a stability
limit of the explicit treatment of a near-resonant part of the source that is linear
in the field's own vacuum-ultraviolet content. That explanation is a hypothesis; it
has not been tested (Q2).

The rule proposed is on the grid: **an argon TDCIS run needs the foot of its
frequency window at least 1 eV below the model's first line**, which is a
short-wavelength limit of 125 nm or longer with the measured thresholds. A longer
limit buys longer steps: 137 nm takes about a third of the calls of 125 nm.

#### 4.5 The consistency check

SEP 20's check compares the model's weak-field linear response with optmat's,
$\kappa_1=\alpha_{\rm model}/\alpha_{\rm optmat}$. For TDCIS argon
$|\kappa_1-1|\approx0.17$ by construction, inside the default warning range. With
the cubic replacement the model's linear part never reaches the source, so the check
is a diagnostic of the model there and not a bound on the source. With the native
policy it bounds the source as for helium.

#### 4.6 Cost

The cost of a run is the number of source calls times the cost of a call. A call
costs about (steps of the atomic clock) × (cost of a provider step); with the
provider's fast numerics a 60 fs window is 123,312 steps of 2.1 ms on 16 cores of an
AMD EPYC 9B45 for six rows. `Multistep` makes one call per accepted or rejected
step. The number of calls is the fibre length over the mean step, which section 4.4
ties to the grid.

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
  must be 1.0. An atomic window is admitted with either policy.
- The fill must be optmat's argon alone.
- The cubic replacement needs the closure, so the velocity gauge is refused with it
  when the response is declared, and a gauge radius too small for the closure is
  refused when the plans are built.
- `TDSEExecution(hacc_cache=...)` is refused for argon.
- The archive, the call budget with its terminal checkpoint, the resume rules and the
  row rules are those of haCC.

New in this proposal, beyond the draft implementation, is **the band rule**. At run
start solprop compares the foot of the frequency window with the model's first line.
The recommended behaviour is a warning that names both energies and the limit that
would satisfy the rule (Q1). The line energy comes from a table in solprop keyed by
the thresholds option, until the provider reports it (Q4).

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
- **Options for the cubic orders.** (a) Ask the provider for $j_1$ and $j_3$ of the
  closed current (chosen: exact in the discrete model, and the provider computes
  them on a truncated record at a small extra cost). (b) Estimate them in solprop
  from extra weak rows by Richardson extrapolation: more rows per call, and an error
  that depends on the field. (c) Subtract optmat's cubic response from the native
  source: wrong by the difference between the model's cubic response and argon's.
- **Options for the band rule.** (a) A warning from a table of line energies
  (recommended first). (b) A refusal with an override. (c) Removing the line from
  the source in solprop with a notch: this changes the source and is rejected
  (section 10).
- **Cost in time and memory.** Section 4.6. Peak memory of a call is 0.54 GiB with
  the provider's fast numerics; solprop adds the rows' samples.
- **Cost in lines.** The draft implementation is 1,891 lines added and 278 removed,
  of which about 1,100 are tests. The band rule and the installed-provider tests
  are estimated at 100 lines of code and 350 of tests.
- **Dependencies.** None new. The provider version that offers the orders of the
  closed current becomes the minimum of the `tdse` extra.

### 7. Verification and validation

Each check names its quantity and what sets its tolerance.

1. **Declaration and assembly with a fake provider** (present in the draft): the
   refusals of section 5, the identity, the descriptor, and the assembled source
   against a closed form. Tolerance: rounding of the sums.
2. **Source against the single-atom calculation.** With an installed provider and a
   small basis, the rows a run requests, evaluated directly, reproduce the source of
   the run. Tolerance: rounding, since the path is the same.
3. **Order of the remainder.** For two field scales $\lambda$ and $\lambda/2$ the
   gated remainder scales as $\lambda^5$. Tolerance: the seventh-order share,
   measured from a third scale.
4. **Remainder off.** With the source of the atom replaced by zero the run equals
   the rate-free (Kerr-only) run. Tolerance: rounding.
5. **Weak field.** At one hundredth of the pulse energy the argon run and the
   Kerr-only run agree. Tolerance: the controller's, since the remainder falls by
   $10^{5}$ where the cubic term falls by $10^{3}$.
6. **Relaunch.** A default-rate relaunch reproduces its parent at the exit plane
   (measured: $4.7\times10^{-5}$ over 2 cm at `rtol=1e-3`). Tolerance: the
   controller's.
7. **No optical gain.** The work the source does on the field, per call and summed,
   is not positive beyond the tolerance of the run, and the pulse energy does not
   rise.
8. **Backend parity.** `numpy_ref` and the native CPU build agree on a ten-step run
   with the fake provider and on one with an installed provider. Tolerance:
   summation bounds, as for helium.
9. **Step record.** Accepted and rejected steps at short-wavelength limits of 110,
   120, 125, 137 and 150 nm on the small basis, and at 125 nm on the full basis,
   recorded in Part II. No tolerance: it is a measurement that sets the rule of
   section 4.4.
10. **Sensitivity of a propagated result** to the atomic window (60 against 90 fs),
    the box (80 against 120 bohr) and the number of rows, at one exit plane. No
    tolerance is set in advance: the differences are reported as the route's
    stated accuracy.

Benchmarks to record: seconds per call and calls per centimetre, with the hardware
named by model. Tests stay on a small basis and ten steps; the full-basis numbers are
campaign records.

### 8. Documentation

The manual page [TDSE response](../../guide/media/tdse.md) carries the section
"Argon TDCIS" from the draft implementation, with a runnable example, the limits and
the grid rule with its measurements. It gains the band rule's warning and the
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
- **The native policy as the default.** Simpler, and its steps at 110 nm are four
  times longer. Its Kerr response is the model's, which is not argon's, so the
  soliton dynamics of the run would be those of a different gas.
- **`tdse_shadow`.** It rescales a single-electron model's remainder; a whole-atom
  current has nothing to rescale.
- **Removing the line in solprop** with a notch or a low-pass on the source. It
  would lengthen the step at any band, and it would change the physics in a way the
  model does not justify. A consumer who wants a band without the line can choose
  the grid.
- **Changing the controller or the integrator for this route.** Scoring the band
  alone, a lower order and the carrier frame were measured and did not help
  (section 4.4). An integrator that treats the resonant part implicitly is a larger
  piece of work and belongs to its own proposal if Q2 shows it is needed.

### 11. Phases

1. **Declaration, binding and source.** The draft implementation, brought onto the
   SEP's branch. Verifies checks 1 and 8 (fake provider).
2. **Installed-provider tests and controls.** Checks 2 to 7 on a small basis, and
   the minimum provider version.
3. **The band rule.** Check 9, the rule and its warning.
4. **Demonstration and cost record.** A full-basis segment with check 10 and the
   benchmarks, reported with its cost. The manual section is brought up to date.

The route stays at research status at Final. Qualification is not a phase of this
SEP.

### 12. Open questions

- **Q1. Warn or refuse.** Should a grid whose scored bins reach within 1 eV of the
  line warn or refuse? Proposed: warn. A refusal would need an override for studies
  of the line itself. Decide before acceptance.
- **Q2. What limits the step.** Is it a stability limit of the explicit step on a
  near-resonant part of the source, or the gate's truncation of the ringing?
  Trials with a longer taper and with integrator orders 1 and 3 are the first test.
  Phase 3.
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

## Part II — Implementation record

No implementation phases have started. The draft implementation of section 3
predates this proposal and is not a phase report.

## Part III — History

- 2026-12-05: Drafted, after a first implementation
  ([#969](https://github.com/LupoLab/solprop/pull/969)) and its first propagation
  runs.
- 2026-12-05: Tracking issue [#972](https://github.com/LupoLab/solprop/issues/972).
