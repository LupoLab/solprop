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
to be affordable, which needs either a limit on the band that drives the atom or a
rule for the short-wavelength limit of the grid; and the cost of a call and of a
metre of fibre is recorded.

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
  is 0.54 to 2.0 mm, 0.88 mm on average over 19.3 mm, with 3 steps rejected; with
  the step capped at 1.0 mm the 2 cm take 24 steps, none rejected, in 1 h 55 min.
  With 137 nm the 2 cm take 10 steps, none rejected, of up to 3.5 mm, in 51 minutes.
  Section 4.4 gives the cause.
- With the native policy at 110 nm the step is 0.33 mm.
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
| 120 nm | 11.37 eV | 0.57 eV |
| 125 nm | 10.91 eV | 1.03 eV |
| 137 nm | 9.96 eV | 1.98 eV |
| 150 nm | 9.09 eV | 2.85 eV |

When the line lies among the scored bins the step collapses: 0.08 mm at 110 nm
against 0.88 mm on average at 125 nm and about 3 mm at 137 nm on the full basis. On
a small basis with the same lines ($l\le 3$, box 40 bohr, three rows) the steps are
12 to 30 µm at 110 nm, 0.10 to 0.20 mm at 120 nm, 0.55 to 2.5 mm at 125 nm, and
about 3 mm at 137 and 150 nm with no rejected step. The small basis reproduced the
step behaviour of the full basis in every case where both were run.

The source itself is smooth along the fibre: over 80 µm its second differences are a
few per cent of its first. These changes did not lengthen the step: scoring the band
alone (`PIController(region="band")`) at 110 nm; a 15 fs taper of the window at
110 nm; an 80 fs window with a 25 fs taper at 125 nm; the scalar carrier frame of
`Multistep` at 125 nm; and a `Multistep` order capped at 1, 2 or 3 at 125 nm (the
runs capped at 2 and 3 reproduce the default run, to $3\times10^{-11}$ and bit for
bit: the integrator stays at low order here).

**The cause is a feedback through the field near the line.** In one trial the field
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
| 125 nm | 25 steps and 3 rejected | 11 steps, up to 3.0 mm |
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

So the short steps come from the part of the remainder that is linear in the field's
own content near the line: the response of the dressed atom to a weak
vacuum-ultraviolet field, beyond third order in the whole field. It is large near the
line, the explicit step treats it as a source, and the step is limited by its size.
What the low-pass discards is that response, for field components above the cut. It
is the part of the model that deserves least trust: the model's line is 0.1 to
0.3 eV from argon's and has none of its fine structure.

Two rules follow, and the proposal offers both:

- **A drive band.** The atom is driven by the field below a stated photon energy,
  with a roll-off that ends at least 1 eV below the model's first line. The grid may
  then reach 110 nm. This is the recommended configuration.
- **A grid rule.** Without a drive band, the foot of the frequency window must lie
  at least 1 eV below the model's first line, which is a short-wavelength limit of
  125 nm or longer with the measured thresholds. 120 nm fails. A drive band more
  than halves the calls at 125 nm as well.

With a drive band the step that remains grows as the grid's limit moves away from
the line. The atom still emits at the line, and the controller still scores those
bins where the grid holds them.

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

New in this proposal, beyond the draft implementation:

- **The drive band.** A frozen record on the response,
  `TDSEDriveBand(pass_wavelength, stop_wavelength)`, both in metres: field components
  at wavelengths longer than `pass_wavelength` reach the atom whole, those shorter
  than `stop_wavelength` do not reach it, and the weight between them is a $\cos^2$
  roll-off in frequency. `TDSEGasResponse(..., drive_band=None)` keeps today's
  behaviour. The band is part of the response's identity and is written to the
  archive. It is recorded only when set, so a response without one keeps its
  identity and its runs their resume key. It is admitted with the cubic replacement
  only: under the native policy the model's own cubic response would come from the
  filtered field. It acts on the field handed to the atom and on nothing else: the Kerr
  term of the cubic replacement is formed from the whole field, the source enters
  every bin, and the weak-field consistency check drives the atom inside the band.
  The name and the choice of wavelengths over photon energies are open (Q7).
- **The band rule.** At run start solprop compares the model's first line with the
  stop of the drive band, or with the foot of the frequency window when there is no
  drive band. The recommended behaviour is a warning that names both energies and
  the limit that would satisfy the rule (Q1). The line energy comes from a table in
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
- **Options for the cubic orders.** (a) Ask the provider for $j_1$ and $j_3$ of the
  closed current (chosen: exact in the discrete model, and the provider computes
  them on a truncated record at a small extra cost). (b) Estimate them in solprop
  from extra weak rows by Richardson extrapolation: more rows per call, and an error
  that depends on the field. (c) Subtract optmat's cubic response from the native
  source: wrong by the difference between the model's cubic response and argon's.
- **Options for the drive band.** (a) Weight the lab-frame spectrum before the
  nodal fields of the atom are synthesised, and synthesise the whole field as well
  for the Kerr term (recommended: one more synthesis per evaluation, which is
  negligible beside a call). (b) Filter in time on the atomic lattice: the same
  result with a kernel that must be built per grid. (c) Ask the provider to filter:
  it would hide a propagation choice inside the atom.
- **Options for the band rule.** (a) A warning from a table of line energies
  (recommended first). (b) A refusal with an override. (c) Removing the line from
  the source in solprop with a notch: this changes the source and is rejected
  (section 10).
- **Cost in time and memory.** Section 4.6. Peak memory of a call is 0.54 GiB with
  the provider's fast numerics; solprop adds the rows' samples.
- **Cost in lines.** The draft implementation is 1,891 lines added and 278 removed,
  of which about 1,100 are tests. The drive band, the band rule and the
  installed-provider tests are estimated at 250 lines of code and 600 of tests.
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
   the rate-free (Kerr-only) run. Tolerance: rounding. First number, on the small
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
   is not positive beyond the tolerance of the run, and the pulse energy does not
   rise.
8. **Backend parity.** `numpy_ref` and the native CPU build agree on a ten-step run
   with the fake provider and on one with an installed provider. Tolerance:
   summation bounds, as for helium.
9. **Step record.** Accepted and rejected steps at short-wavelength limits of 110,
   120, 125, 137 and 150 nm on the small basis, with and without a drive band, and
   at 110 nm with a drive band and at 125 nm on the full basis, recorded in Part II.
   No tolerance: it is a measurement that sets the rules of section 4.4.
10. **Sensitivity of a propagated result** to the atomic window (60 against 90 fs),
    the box (80 against 120 bohr), the number of rows and the stop of the drive
    band, at one exit plane. No tolerance is set in advance: the differences are
    reported as the route's stated accuracy. First numbers, as the relative norm of
    the change of the exit field. On the small basis at 125 nm: a 40 fs window
    $2.4\times10^{-3}$, a 30 fs window $4.0\times10^{-3}$, an 80 fs window with a
    25 fs taper $7.9\times10^{-4}$, a step cap $4.6\times10^{-4}$ (the integration
    noise of the comparison). On the full basis at 137 nm: a 40 fs window
    $3.0\times10^{-3}$ for 31% less time, and $l\le 14$ in place of $l\le 20$
    $2.4\times10^{-4}$ for 16% less time.
11. **The drive band.** With a fake provider: a band that passes every bin of the
    grid reproduces the run without a band bit for bit; the field the atom receives
    equals the weighted spectrum's synthesis; the Kerr term is unchanged by the
    band. Tolerance: rounding.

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

1. **Declaration, binding and source.** The draft implementation, brought onto the
   SEP's branch. Verifies checks 1 and 8 (fake provider).
2. **Installed-provider tests and controls.** Checks 2 to 7 on a small basis, and
   the minimum provider version.
3. **The drive band and the band rule.** Checks 9 and 11, the record, the rule and
   its warning.
4. **Demonstration and cost record.** A full-basis segment with check 10 and the
   benchmarks, reported with its cost. The manual section is brought up to date.

The route stays at research status at Final. Qualification is not a phase of this
SEP.

### 12. Open questions

- **Q1. Warn or refuse.** Should a run whose atom is driven within 1 eV of the line
  warn or refuse? Proposed: warn. A refusal would need an override for studies of the
  line itself. Decide before acceptance.
- **Q2. What limits the step.** Answered in part: the collapse is a feedback through
  the field near the line (section 4.4), not the gate's truncation of the ringing
  and not the integrator's order, and the full basis confirms the small-basis
  trials with a drive band. Open: whether the step that remains on a wide grid
  (2.2 mm at 110 nm against 3.0 mm at 125 nm on the full basis) is the scoring of
  the atom's own emission at the line. Phase 3.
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
  the warning of Q1 names the band that would satisfy the rule. Decide before
  acceptance.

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
- 2026-12-06: Revised after the step trials: the cause of the short steps (a
  feedback through the field near the model's first line), the drive band as the
  recommended remedy, the 120 nm and capped 125 nm runs, and first sensitivities.
- 2026-12-06: Added the full-basis runs with a drive band at 110 and 125 nm and the
  weak-field and remainder-off controls. The draft branch of #969 gained the drive
  band of section 5 the same day, ahead of this proposal's review; there the band
  is refused with the native policy and is recorded only when set.
