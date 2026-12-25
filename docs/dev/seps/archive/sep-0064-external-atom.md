# SEP 64 — An external atom for the TDSE response

| | |
|---|---|
| **SEP** | 64 |
| **Title** | An external atom for the TDSE response |
| **Author** | John Travers |
| **Drafting agent** | Fable 5.2 (2026-12-22) |
| **Status** | Final |
| **Review status** | Reviewed |
| **Reviewers** | GPT-6 (AI); John Travers (human) |
| **Type** | Feature |
| **Created** | 2026-12-22 |
| **Resolution** | Accepted 2026-12-24 by John Travers in pull request [#1071](https://github.com/LupoLab/solprop/pull/1071), after the AI review and his own review recorded in Part III. |
| **Requires** | [SEP 12](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0012-tdse-nonlinear-response.md), [SEP 20](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0020-hacc-helium-tdse.md) and [SEP 26](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0026-edge-free-tdse-source.md) (the TDSE response, the whole-atom source, the provider contract, the archive and the edge-free gate); [SEP 49](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0049-tdse-on-native.md) (the provider worker, its adapter and the host hook); SEP 60 (the escaped norm and the continuation; accepted in pull request [#1026](https://github.com/LupoLab/solprop/pull/1026) and not yet on `main`), for Phase 2 |
| **Supersedes** | — |
| **Superseded-by** | — |
| **Implementation** | Claude Opus 5.6 (AI), for John Travers, on branch `feature/sep-0064-external-atom`, stacked on SEP 63's; both phases in pull request [#1081](https://github.com/LupoLab/solprop/pull/1081), 2026-12-25 |
| **Manual pages** | [TDSE response](../../../guide/media/tdse.md#an-external-atom) (declaring an atom, its two forms, the checks and the demonstration), [Resuming](../../../guide/results/resuming.md) (what a resume compares), [Scans](../../../guide/workflows/scans.md) (a law on the Local executor) |

## Part I — Proposal

### 1. Abstract

The TDSE response takes its atomic currents from one provider, through one adapter
whose name is a constant of the driver. This SEP adds a declared way to supply those
currents from a user's own code, behind the same seam: a new atomic model,
`model="external"`, described by one inert record in two forms.

- **A factory**, `form="factory"`: an importable function, named with its parameters
  in the record, that builds the atom in the provider worker. It can be identified
  (the import path, the parameters, digests of the module file and of the model's
  data), resumed, and killed at any instant. It is the default, and the form for
  anything published.
- **A law**, `form="law"`: a Python callable handed to the run beside the record and
  run in solprop's own process, through the same adapter and the same encode and
  decode as the worker's channel. It is a convenience for notebooks, scripts and
  quick studies: its code is identified only by the string its user declares.

Either way the atom returns, for the fields of a batch of nodes, a total current and
its first order per atom, by name, and from there everything is what a haCC run does:
the atomic window's gate on the drive, the first-order subtraction, the edge-free
transform, the modal projection, the call budget, failure records, the raw archive
and the weak-field consistency check.

The use is a model that is cheaper or simpler than a TDSE and is to be compared with
one: a reduced atom built from a static Stark curve and a waveform-dependent
ionisation rate, a tabulated ab initio response, another solver. Run through the seam,
such a model differs from the TDSE run in the atom and in nothing else.

Success is judged without any atom. One law run as a factory, as an in-process law
and through the test suite's manufactured provider hands the binding the same arrays
and gives the same fields; in the limit of a pulse that touches neither taper a cubic
law reproduces the Kerr run, and elsewhere the source equals a reference the test
builds itself; a row's result does not depend on its batch; identities of existing
runs do not move; and every refusal, failure class and stop of both forms is
exercised.

### 2. Motivation and scope

**The problem.** A study that compares a TDSE propagation with a reduced model of the
same atom needs both to pass through the same source construction. The window's gate,
the edge term, the held current, the radial rule and the first-order subtraction each
move a helium dispersive wave by more than the differences such a study is about.
Today the only way to put another law behind the seam is the test suite's:
`tests/source_channel.py` replaces the driver's worker by an in-process one and the
provider module by the manufactured `FakeHaccProvider` of `tests/hacc_cases.py`, whose
`response` attribute takes a function `(fields, spacing) -> (first, total)`. The
proposer's campaign ran all its reduced-model propagations that way, on the native
backend (development records, not part of solprop's record). The execution path is
sound, and section 3.1 says exactly what it is. As a basis for results it has four
defects, none of them about where the law runs:

- it needs the repository's test tree and a monkeypatch of two private names, so it
  cannot be repeated from an installed release;
- the run's descriptor, identity and archive say "haCC(1) fast preset": the record
  names an atom that was not run, and two different laws have the same resume key;
- the haCC preset's domain flags and qualification text are attached to a law they do
  not describe, and its consistency result is cached under the preset's key;
- the manufactured provider's record layout is the test suite's to change.

**In scope.**

- An inert record, `ExternalAtom`, in its two forms, and
  `TDSEGasResponse(model="external")`; for the law form, a keyword that hands the run
  its callable.
- A small public protocol for the factory form, and one named result record.
- A generic adapter, served in the worker or in process, and the binding's handling
  of its results.
- Identity, resume, archive, failure classification, cancellation, the "closed
  current" flag and the escaped norm, for each form.
- Checks of what the two currents must satisfy whatever the model (section 4.4).

**Out of scope.**

- Other routes: an external atom is admitted exactly where haCC is.
- Kerr policies other than `tdse_native`; third-order shadows from user code.
- Loading a factory from a recipe or the front end: a `tdse=` response of any model
  is outside recipes today (`recipe.metadata` marks the keyword `recipe=False`), and
  that boundary stays.
- A plugin registry or entry points; a device chosen by solprop.
- Any atomic model shipped with solprop. The reduced helium atom of section 5.5 is an
  illustration; its data and its qualification are its author's.
- A tabulated nonlinear dipole as an ordinary response of `nonlinear/responses.py`:
  assessed in section 10, not proposed.

### 3. Context

#### 3.1 The seam today

At `1949f412` (2026-12-20):

- **The worker** (`solprop.driver._source_worker`, SEP 49 §6.5) is provider-agnostic.
  `Worker.start` launches `python -P -m solprop.driver._source_worker <adapter>
  <limit> <cpus>`; `main` imports the adapter, given as `module` or `module:factory`,
  sends its `identity()` as the handshake and serves `handle(kind, value)` requests
  one at a time. Values cross as tagged JSON with raw arrays, never pickled. Any
  interruption of `Worker.request` kills the worker before it propagates. SEP 49
  gives the worker's reasons: a provider with its own native runtime must not share
  solprop's process; it must be killable during a call of minutes; a crash must not
  take the run; and its printing must stay off the channel.
- **The adapter** is fixed: `solprop.driver.tdse._ADAPTER =
  "solprop.driver._pyroraptor"`. Its `classify` gives `native`, `contract`,
  `interface` or `unexpected`; the parent adds `worker`.
- **The binding** (`_ProviderBinding`) talks to a `_Channel` (`identity`, `alive`,
  `request`, `close`, `kill`). It is prepared from the descriptor
  (`prepare_binding(descriptor, execution, n_nodes, ...)`), after the raw archive's
  session has been opened (`tdse_run._prepare_atomic`). In `evaluate` it charges each
  chunk's call *before* the request and archives the raw reply after it; its
  interrupt branch assumes the channel has already been killed. It splits the rows
  by `TDSEExecution.max_batch_rows`, an execution setting outside the identity. Its
  memory admission covers its own histories and transport copies, and the provider's
  model and plans from the ledgers the worker reports.
- **An in-process channel exists, in the tests.** `tests/source_channel.py` defines
  `InProcessWorker`: it constructs the same adapter, round-trips its identity, every
  request and every reply through the worker's own `write_message` and
  `read_message`, calls `adapter.handle` in this process, turns an exception into
  the `RemoteError` a worker would report and closes itself after one.
  `in_process(monkeypatch)` replaces `solprop.driver.tdse._open_provider`, and
  `install(monkeypatch, provider)` first replaces `_pyroraptor._load_provider`. What
  it does not do: it discards the stop flag and the frame bound (it reads with a
  bound of 2³⁴ bytes); `kill` is `close`; it takes no part in signal handling; and it
  is installed by patching, not declared. In #1029 the manufactured provider takes
  its escaped norm from a separate attribute (`fake.norm`), not from `response`.
- **The declaration.** `TDSEGasResponse` knows three models, each with its own basis
  record and a fixed target gas. A basis record's `identity` property is the digest
  of its fields, which the response compares with its calibration's. The descriptor
  record is `dataclasses.asdict(response)` with the consistency policy deleted
  afterwards (`translate.tdse._response_record`), and `TDSEDescriptor.__post_init__`
  rebuilds the response from that JSON on every construction, a fresh run included.
  `asdict` deep-copies whatever it finds in a field; `metadata={"record": False}` is
  honoured by the output serialiser (`output.serialisation`), not by `asdict`. The
  binding and the archive also call `asdict` on the basis and on `TDSEExecution`.
  One live object does sit beside inert records today: a modal guide's channel
  record carries its `ChannelSource`, which holds the provider, in a field marked
  `record=False`.
- **The consistency check** (`solprop.driver.tdse_consistency`): `gate_run` and
  `check_consistency` refuse a basis that is not haCC or TDCIS; the reference gas is
  chosen by the basis type (helium for `HaccBasis`, argon otherwise); the cache key
  is the basis identity, the provider revision, the material, the reference
  wavelength and the protocol version; `TDSEConsistency(enforce=False)` skips the
  check without a call. The diagnostic call returns the total current and its first
  order.
- **The archive** has one versioned serializer per model and output selection. Its
  reader checks the archive's schema string and decodes each record generically
  (`_read_record`), whatever its serializer.

What a source needs from an atom is therefore already narrow: two arrays per call
plus the diagnostics that make a failure legible. And both execution paths exist: one
in `src`, one in the tests.

#### 3.2 Relation to other proposals

Every open proposal was checked (the index on `main`, and SEP 50, 58, 60 and 61, which
exist only in pull requests). None proposes a user-supplied atom, a custom response or
a tabulated dipole for the driver. Those that touch this one:

| Proposal | Where | What it means here |
|---|---|---|
| SEP 60, the freed-electron continuation ([#1026](https://github.com/LupoLab/solprop/pull/1026), [#1029](https://github.com/LupoLab/solprop/pull/1029)) | pull requests only | Defines the escaped norm and the radius it refers to, raises the descriptor to version 7 and makes the continuation the default for a windowed response. In #1029 the radius is a number that the binding compares, and the continuation's record reads the provider's neglected-current bound; an external atom may have neither (section 4.3). **Order:** Phase 1 here is independent of #1029 and runs with the continuation absent or named `"none"`; Phase 2 needs it. If SEP 60's contract changes (its allowance is marked provisional), section 5.3 follows. |
| SEP 56, argon TDCIS ([#986](https://github.com/LupoLab/solprop/pull/986), draft) | `main` and #986 | #986 renames the closure flag the binding reads to `total_current_closed` and adds a band rule to `TDSEConsistency`. The word "closed" here is #986's. The band rule is a line table for argon TDCIS and does not apply to an external atom (Q7). |
| SEP 54, sharing one haCC plan (Deferred) | `main` | A third way for rows to reach a provider. Not proposed for an external atom. |
| SEP 61, high-harmonic generation (Draft, [#1033](https://github.com/LupoLab/solprop/pull/1033)) | pull request only | Takes the TDSE response to the radial free-space route and specifies a strong-field-approximation *harmonic* source as an engine of its own, which produces no source for the driver. No overlap. When SEP 61 admits the TDSE response in free space, an external atom should follow haCC's rule there. |
| The multimode proposal (SEP 63, drafted with this one) | draft | Independent, and neither's first phase needs the other. Every test of Phase 1 here runs at one mode. The joint test (one law, two modes) belongs to whichever merges second. |
| SEP 17, two-photon continuum response (Accepted) | `main` | Refuses a simultaneous TDSE response for the same atom; an external atom is one. |
| SEP 11, finite-density gas index (Draft) | `main` | Changes the medium's linear law; the helper of section 5.4 follows whatever per-atom polarisability optmat exposes. |

**Issues.** [#246](https://github.com/LupoLab/solprop/issues/246) (qualifying the TDSE
response) gains a cheap instrument: ladders in window, nodes and modes can be run with
a law before they are run with an atom. [#289](https://github.com/LupoLab/solprop/issues/289)
(no resonant gas response) is not answered, but a resonant model can be tried through
the seam. [#248](https://github.com/LupoLab/solprop/issues/248) (the provider is
unpublished) is eased: the seam becomes usable, and testable in CI end to end, without
it. [#1039](https://github.com/LupoLab/solprop/pull/1039) (results files are read
only in their own series) changes no file of the raw archive.

### 4. Theory

#### 4.1 What the source takes from an atom

For a node at radius $r_q$ driven by $E(r_q,t)$, the source of the native policy is
(SEP 12 §4.6, SEP 20 §4.3, SEP 26)

$$
J_{\rm NL}(r_q,t)=n_0(z)\,g(t)\,S(r_q,t),\qquad S=j_{\rm tot}-j_1,
$$

with $n_0$ the number density, $g$ the gate and $j_{\rm tot}$, $j_1$ the atom's total
current and its first order in the field, in C m/s per atom: the time derivative of
the atom's dipole moment, signed so that $j=\partial_tp$ for $p=\epsilon_0\alpha E$
with positive polarisability. The current counts every electron of one atom (SEP 20
§4.2), so the remainder scale is exactly one. The two arrays have the same shape and
unit and nearly the same values, and exchanging them reverses the sign of the source;
the interface therefore names them (section 5.2).

A law stated as a nonlinear dipole $p_{\rm NL}[E](t)$ and an ionisation current
$j_{\rm ion}[E](t)$ per atom supplies $j_{\rm tot}=j_1+\partial_tp_{\rm NL}+j_{\rm ion}$.
For $p_{\rm NL}=\epsilon_0\gamma E^3$, $\gamma$ in m⁵ V⁻², *and a field that vanishes
in every taper*, the result is the Kerr polarisation $\epsilon_0n_0\gamma E^3$. With
an atomic window the atom is driven by $gE$, its cubic current is $\partial_t(gE)^3$,
the edge-free operator of SEP 26 §4.1 acts on that, and the result is not the
collared Kerr polarisation wherever the field reaches a taper: for a 5 fs pulse at
800 nm centred 27.5 fs from the middle of a 60 fs window with 5 fs tapers the two
source spectra differ by 0.82 in relative $L_2$ norm over 90 nm–3.2 µm (the
reviewer's figure, reproduced), and by less than $10^{-14}$ when the pulse is centred.

#### 4.2 What the atom is given, and what its rows must not share

For each chunk of rows, the real field in V/m on a uniform lattice. With an atomic
window it is the window's samples multiplied by its gate, so that the drive vanishes
smoothly at both ends and a law may treat the row as periodic. Without a window the
binding passes the full lattice row unchanged: the optical collar keeps its ends
small but does not make them zero, and a law that needs smooth ends must be run with
a window (the default for this model).

Every row is one independent atom that starts in its ground state at the first
sample. Three requirements follow, and the tests hold a manufactured atom to each:

- **No state between calls.** The same input gives the same output on the same build
  and thread count (SEP 20, C8).
- **Row independence.** A row's result does not depend on the other rows of its
  call, on their order, on the chunk size or on earlier plans, within $10^{-10}$ of
  the row's own norm. solprop chooses the chunks, and a resume may choose others,
  since `max_batch_rows` is outside the identity. A law that normalises by its
  largest row, say, breaks this.
- **A zero row gives zero currents,** within the same bound of the call's largest
  row.

#### 4.3 Closed currents and the escaped norm

A current is *closed* when it includes the current of the electrons that have left the
atom, accelerated by the field: $\partial_tj\ni(e^2/m_e)\,n(t)\,E(t)$. SEP 60's
continuation needs a closed current and its $n(t)$. It adds to the source the
transform, divided by $i\omega$ on the active bins, of the current *rate*
$(e^2/m_e)\,c(t)\,\bar n(t)\,E_d(t)$ per atom, where $\bar n$ is the returned norm up
to the window's last sample (through the trailing taper it is the instantaneous
value) and that sample's value afterwards, and $E_d$ is the drive before the window's
gate. Two kinds of atom can supply $n$, and the record says which:

- **A norm beyond a radius** (a solver): the expected number of electrons outside a
  sphere, with `escape_radius` in m. The provider must report the same radius, as
  #1029's binding requires of every model.
- **An ionised fraction** (a rate model): $n=f$, the fraction freed, with the free
  current $(e^2/m_e)\int fE\,dt$ of reference 1 in the total. There is no sphere:
  `escape_radius=None`, no radius is compared, and the record stores none.

Either is dimensionless, per atom, and inside $[0,1]$ by SEP 60's allowance (one
active electron, as for today's models). An external atom reports no
neglected-current bound, and the continuation's record stores `null` for it. An atom
whose current is not closed is admitted as a research control with a warning that
says so, as a custom haCC basis is, and cannot be continued.

#### 4.4 What can be checked of two currents

The subtraction removes the atom's linear response so that the medium's own is not
counted twice. For haCC the provider guarantees that $j_1$ is the first order of the
same discrete map. A user's law carries no such guarantee, and an error is silent: a
residue $\delta\,\partial_t(\epsilon_0\alpha E)$ in $S$ is a change of the linear
index by $\delta\,(n-1)$. Before propagation the gate makes three diagnostic calls
on the protocol field of SEP 20 §5.4: the existing one, a single row at amplitude
$E$; one of two rows, $(E/2,\,E)$; and one of the single row $E/2$. All three are
reserved before the first is made and all are archived with the role `diagnostic`.
From them:

| | Quantity | Outcome |
|---|---|---|
| C1 | $\kappa_1=\alpha_{\rm optmat}/\alpha_{\rm atom}$ from $j_1(E)$, against the gas of the declared **target** | as SEP 20: pass, warn or refuse by the policy's bounds |
| C2 | Homogeneity of the first order: $\lVert j_1(E/2)-j_1(E)/2\rVert\le10^{-8}\lVert j_1(E)\rVert$ | refuse above it. A first order is linear by definition, at any amplitude; the helium cubic at the protocol's intensity would show at about $10^{-5}$ |
| C3 | Row independence: each row of the two-row call against the same row evaluated alone (row $E$ against the first call, row $E/2$ against the third), total and first order, within $10^{-10}$ of each norm | refuse above it (§4.2). Both rows are compared because a law that scales by the largest amplitude of its batch leaves the stronger row unchanged, and one that scales by the smallest leaves the weaker |
| C4 | $\rho=\lVert S(E/2)\rVert/\lVert S(E)\rVert$ | **recorded, never a ground for refusal.** `inconclusive` when $\lVert S(E)\rVert$ is below the subtraction floor, $64\,\epsilon\,(\lVert j_{\rm tot}\rVert+\lVert j_1\rVert)$ |

C4 is a diagnostic because it cannot decide. A remainder $x^3-0.9x^5$ in the
amplitude $x$ has no linear part and gives $\rho=0.97$; $x^3-x/4$ has a linear leak
and gives $\rho=0$; a linear atom and an ionisation-only law give $0/0$. Only in a
resolved perturbative regime does $\rho\to1/8$ mean a cubic remainder, and two
amplitudes do not establish one. So a small linear residue hidden in $S$ is **not
detected** by this SEP. What guards against it is construction: the helper of
section 5.4 makes $j_1$ the gas's own, and C1 and C2 catch a first order that is the
wrong size or not linear.

`TDSEConsistency(enforce=False)` skips C1 to C4 together, with no call, as it skips
the linear check today. The cache is keyed by everything that affects the result:
the external record's identity, the target and its material, the reference
wavelength, `max_atomic_step`, the protocol version and the observed digests of
section 6.4. A cache hit costs no call. A law is never cached and spends three calls
at every start, a resume included.

### 5. Proposed interface

#### 5.1 The declaration

```text
from solprop.nonlinear.tdse import ExternalAtom

atom = ExternalAtom(                                 # the factory form
    "reduced-helium-N-1", form="factory",
    factory="reduced_helium:make_provider",          # importable: module:factory
    parameters={"bound": "all_orders", "table_sha256": "9f2c..."},
    closed_current=True, escaped_norm=True,
    source="Stark-curve dipole and effective-field rate; see the paper's appendix",
)
atom = ExternalAtom(                                 # the law form: no callable here
    "reduced-helium-N-1-draft", form="law",
    closed_current=True, escaped_norm=True, source="notebook of 22 December",
)
response = TDSEGasResponse(
    "helium", atom, 6.25e-18, "tdse_native", 1.0,
    TDSECalibration(atom.declared_identity, "research", atom.identity, (9e-8, 3.2e-6),
                    source="...", limitations=("no excited states",)),
    TDSESampling(8), model="external", atomic_window=TDSEAtomicWindow(60e-15),
)
simulation = Simulation.from_capillary(..., tdse=response, tdse_law=reduced_helium_law)
```

`ExternalAtom` is a frozen record in `solprop.nonlinear.tdse`, in the slot the basis
records occupy. Every field is text, a number, a flag or JSON, so `asdict`, the
descriptor's JSON and its rebuilding treat it as they treat the other bases, and a
stored record can be read, compared and printed on a machine that has neither the
module nor the law. Reading a record never imports anything.

| Field | Meaning |
|---|---|
| `declared_identity` | 1 to 128 characters of `[A-Za-z0-9._+-]`: the user's statement of which model and version this is. (Not `identity`: that name is the digest on every basis record) |
| `form` | `"factory"` or `"law"` |
| `factory`, `parameters`, `module_sha256` | Factory form only. `"package.module:factory"`, validated as text; keyword arguments as canonical JSON, finite numbers only; optionally the SHA-256 the factory's module file must have |
| `closed_current`, `escaped_norm`, `escape_radius` | Section 4.3. `escaped_norm` requires `closed_current`; a radius requires `escaped_norm` |
| `max_peak_intensity` | Optional declared bound in W/m²; a call above it is flagged as a preset's is |
| `source` | Provenance, required |

Its `identity` property is the digest of every field with `kind="external"`; `label`
is `external atom <declared_identity>`; `qualified` is false; `preset` is `None`.

**The live callable** of the law form is an execution-time argument, `tdse_law=`,
beside `tdse=` and `tdse_execution=` on the capillary entry points, and `law=` on
`check_consistency`. It is held among the run's execution settings in a field the
output serialiser skips, as a modal guide's channel source is, and never in the
response, the record, `TDSEExecution` or the descriptor. A `form="law"` response without it,
or a callable beside any other response, is a `DriverError` before any atomic
preparation: nothing, a trust setting included, can supply a missing law.

`TDSEGasResponse` rules for `model="external"`: the target is `"helium"` or `"argon"`
(the fills admission knows); `kerr_model` is `"tdse_native"`; `remainder_scale` is
exactly 1.0; `max_atomic_step` is positive, is recorded and keys the cache, and
reaches a provider as `PlanRequest.max_step` (a two-argument law never sees it);
`atomic_window="auto"` resolves to `TDSEAtomicWindow()`; no drive band; with SEP 60
merged, the window's `continuation=None` resolves to `"escaped_electrons"` when
`escaped_norm` is true and to `"none"` otherwise.

#### 5.2 What the user writes

The public names are in a new module, `solprop.driver.atomic_provider`, which imports
NumPy and nothing of solprop's backends.

```text
@dataclass(frozen=True, kw_only=True)
class AtomicResponse:
    total_current: Float[np.ndarray, "rows samples"]        # C m/s per atom
    first_order_current: Float[np.ndarray, "rows samples"]  # C m/s per atom
    escaped_norm: Float[np.ndarray, "rows samples"] | None = None
    valid: Bool[np.ndarray, "rows samples"] | None = None   # None: every sample
    observables: Mapping[str, Float[np.ndarray, "rows samples"]] = ...  # archive only
    units: Mapping[str, str] = ...                          # of the observables

def law(fields, spacing) -> AtomicResponse: ...   # (rows, samples) in V/m; s
```

The record is the one representation: its fields are keyword-only, and a law returns
it and nothing else. No tuple is accepted, so the two currents cannot change places
silently. `available_threads()` returns the run's thread budget in either form;
`AtomicProviderError` is raised by an atom to report a failed evaluation.

A factory returns a provider. Most are one line around a law, and a provider with
something to prepare per lattice and row count implements the protocol itself, which
only the factory form takes:

```text
def make_provider(**parameters):
    return LawProvider(MyLaw(**parameters), identity="my-law-1",
                       closed_current=True, escape_radius=None)

class AtomicProvider(Protocol):
    identity: str
    closed_current: bool
    escape_radius: float | None
    model_digest: str | None      # of tables and other data that define the model
    def plan(self, request: PlanRequest) -> AtomicPlan: ...   # rows, samples, spacing,
    def close(self) -> None: ...                              # max_step, threads

class AtomicPlan(Protocol):
    memory_bytes: int | None      # persistent storage of this plan, if known
    def evaluate(self, fields) -> AtomicResponse: ...
    def close(self) -> None: ...
```

#### 5.3 What solprop checks, in both forms

At preparation (factory form): the module imports and has the factory, which accepts
the parameters (`BackendError` naming both and the worker's import path); the
provider's `identity`, `closed_current` and `escape_radius` equal the record's;
`module_sha256` when declared. In the law form the record's own values are used.

At every call, in the binding, after the raw reply is archived: both currents are
float64 of shape `(rows, samples)` and finite; `valid`, if present, is boolean of
that shape, and any false sample is a failed row; `escaped_norm` is present exactly
when declared, finite and inside $[0,1]$ by SEP 60's allowance, not clipped;
`observables` has at most eight entries, each float64 of that shape and finite, with
names of `[a-z][a-z0-9_]{0,31}` that are none of the record's own field names, and
`units` names only those; a call above `max_peak_intensity` is flagged with one
`TDSEDomainWarning` per run.

Before propagation: C1 to C4 of section 4.4. Once per run: a
`TDSEUnqualifiedModelWarning`, as for a custom haCC basis, which says when the current
is not closed and, for a law, that the code is identified only by its declared string.

**Memory.** `TDSEExecution.memory_limit` covers what the binding holds (its histories,
the transport copies of the largest chunk on each side, the archive's buffers) and a
factory provider's plans where `memory_bytes` reports them. A plan that reports
`None` is recorded as `unreported`, and the limit then covers solprop's side only; a
law's own memory is never counted. The record says which.

#### 5.4 A helper for the first order

```text
first = optmat_first_order(fields, spacing, "He")
```

$j_1=\mathcal F^{-1}[\,i\omega\,\epsilon_0\,\alpha^*(\omega)\,\mathcal F[E]\,]$ with
$\alpha$ optmat's per-atom susceptibility in the optics convention, conjugated for the
internal one, and held at its end values outside optmat's declared range. It is what
the test suite's `alpha_law` does today. With it $\kappa_1=1$ by construction.

#### 5.5 The reduced helium atom of the motivating study, in both forms

The law (its constants and tables are its author's): a bound response
$p_{\rm NL}=d_{\rm NL}(E)$, the nonlinear dipole of the ground-state Stark resonance in
a static field, all orders, with a dispersion correction; and ionisation at the rate
$\Gamma(F_{\rm eff}(t))$, the static width at the field with the same tunnelling
exponent as the actual waveform, with its ionised fraction, free current and loss
current.

```text
# reduced_helium.py
from solprop.driver.atomic_provider import AtomicResponse, LawProvider, optmat_first_order

class ReducedHelium:
    def __init__(self, *, bound, table_sha256): ...     # loads and verifies its table
    def __call__(self, fields, spacing):
        first = optmat_first_order(fields, spacing, "He")
        dipole = self.nonlinear_dipole(fields, spacing)             # C m per atom
        fraction, plasma = self.ionisation_currents(fields, spacing)
        return AtomicResponse(
            total_current=first + time_derivative(dipole, spacing) + plasma,
            first_order_current=first, escaped_norm=fraction,
            observables={"ionised_fraction": fraction}, units={"ionised_fraction": "1"},
        )

def make_provider(**parameters):                                    # the factory form
    law = ReducedHelium(**parameters)
    return LawProvider(law, identity="reduced-helium-N-1", closed_current=True,
                       escape_radius=None, model_digest=law.table_sha256)
```

In a notebook, while the model is being developed, an instance is passed as
`tdse_law=ReducedHelium(...)` beside a `form="law"` record. For the runs of a paper
the module is put on the path, the factory form is declared, and `module_sha256` and
the table's digest are set. Against the monkeypatched run three things change: the
first order comes from a public helper; the ionised fraction is returned, so SEP 60's
continuation applies to the law as to haCC; and the run's record names the law. The
law's waveform-dependent rate is the reason it cannot be an ordinary response
(section 10).

#### 5.6 Behaviour of the two forms

| | Factory, in the worker | Law, in process |
|---|---|---|
| Identity in the resume key | every field of the record | the same record: declared string, `form`, flags |
| Observed and recorded, outside the key | `execution: "worker"`; the module file's SHA-256, its distribution and version; the provider's `model_digest` | `execution: "in_process"`, `code: "unverified"`; the callable's qualified name and, where `inspect.getsource` works, a SHA-256 of that text. It covers the function's own text, not what it closes over, loads or calls |
| Resume | allowed. A recorded digest (module or model) that is known to differ from the present one **refuses**, unless `TDSEExecution(trust_declared_identity=True)`; one that is unavailable on either side is recorded as such | **refused by default** ("the file identifies this atom only by the string X"). With `trust_declared_identity=True` it resumes, and a differing source digest warns: the setting is the user's statement that the string is to be believed |
| A replaced worker within a run | its observed digests must equal the first worker's; no override | not applicable |
| A stop flag | ends the call at once (the worker is killed) | takes effect at a chunk boundary (below) |
| Ctrl-C, SIGTERM | as today | on `numpy_ref` the handler raises at the interpreter's next instruction, which may be inside the law; on native the commit around `advance` holds the signal until a chunk boundary. No kill mid-call |
| The interpreter lock on native | held by the hook while it waits on the worker | the law runs inside the hook with the lock held. Allowed. solprop's native pool is idle for the call |
| Threads | `PlanRequest.threads`, the whole budget | `available_threads()`, the same number; keeping to it is the law's business |
| A hard crash | `worker`: the run fails cleanly with its checkpoint | takes the process; saved accepted steps remain |
| Scans | every executor | `Local` only; elsewhere the point is refused where it is built, naming the factory form |
| Consistency cache | keyed as §4.4 | never cached |

**Who owns a stop, for a law.** The channel does not poll. The binding polls the stop
flag and any held signal at two places in each chunk: before the chunk is charged,
and after its reply has been archived, validated and normalised.

- A stop pending before dispatch: the chunk is neither charged nor started; the
  evaluation is archived as interrupted and the reservation released.
- A stop set while the law runs: the call completes, its reply is archived and its
  charge stands; the stop is raised at the second poll, and the next chunk never
  starts.
- A signal that lands inside the law (`numpy_ref`): the call is charged and archived
  as interrupted with no reply, as a killed worker's call is today.
- An exception from the atom while a stop is pending: the failure is recorded with
  its classification and the run ends as failed, with a note that a stop was pending.

In every case the trial in flight is abandoned, never committed, and the terminal
record and the restored budget agree. The channel is closed after an interruption or
a failure and rebuilt around the same callable for a later evaluation; that is safe
because a law keeps no state (§4.2).

**Refusals and failures,** by where they arise:

| Case | Where | Result |
|---|---|---|
| `form` and `factory` disagree; `parameters` or `module_sha256` with `form="law"`; `escaped_norm` without `closed_current`; a radius without a norm | `ExternalAtom` | `MaterialError` |
| a Kerr policy other than `tdse_native`; `remainder_scale != 1.0`; a drive band; `continuation="escaped_electrons"` without `escaped_norm` | `TDSEGasResponse` | `MaterialError` |
| `form="law"` without `tdse_law`, or the reverse; a `tdse_law` that has a `plan` method | entry point | `DriverError`; the second names the factory form |
| `TDSEExecution(hacc_cache=...)` | `_check_tdse_execution`, as today for any model but haCC | `DriverError` |
| a device other than `"cpu"`; `complement="vendor_blas"` | binding preparation | `BackendError`, for either form: solprop asks no device of an external atom. (A worker that manages a runtime or a device of its own is not this, and is allowed) |
| a law in a scan on `Pool`, `Queue` or `Slurm` | where the point is built | `DriverError` naming the factory form |
| module or factory not importable; a factory that rejects a parameter | binding preparation | `BackendError`, `interface` |
| identity, flags, radius or a digest differ | binding preparation | `BackendError`, `contract` |
| `AtomicProviderError` from the atom | evaluation | a failed, charged call, `native` |
| `ValueError` or `TypeError` from the atom; any other exception | evaluation | `interface`; `unexpected` |
| a wrong shape or dtype, a non-finite value, an invalid sample, a missing or unexpected norm, a malformed observable | evaluation, in the binding | `contract`, a failed, charged call |
| the worker exits or breaks the protocol | evaluation | `worker` |
| C1 beyond its bound, C2 or C3 | before propagation | `TDSEConsistencyError` |

**What cannot be detected.** solprop cannot tell whether a callable loads a compiled
library with its own thread pool, OpenMP runtime or device. SEP 49's rule stands: such
an atom must not share solprop's process. The law form's documentation says so, the
refusals above catch what is declared, and the rest is the user's responsibility. A
law of NumPy and SciPy calls is the intended case.

### 6. Implementation strategies

#### 6.1 Layers

Physics: `ExternalAtom` and the model's rules (`nonlinear/tdse.py`). Translation: the
descriptor's `kind="external"` record and its setup record. Driver: the public module,
a generic adapter (`driver/_external.py`), an in-process channel, the choice of
channel in `_open_provider`, a third result path in the binding beside
`_hacc_currents` and `_sae_currents`, the stop polls, the execution setting that
carries a law, the resume rule, and the consistency module's selection by target.
Output: one archive serializer. The backends, the source assembly and the kernel
contract's seam are untouched; the contract's sentence "the binding never imports the
provider" gains its exception.

#### 6.2 Options for the seam

| Option | For | Against |
|---|---|---|
| **A. A generic adapter that loads a declared factory in the worker** (recommended; the default) | One protocol for every atom; kill, crash isolation and the thread budget as today; code that can be identified | The atom must be importable by name |
| **B. A callable served in process through the same adapter and codec** (recommended, constrained as in §5.6) | A closure or a notebook function works; the path already exists in the test suite and has carried a campaign on native; SEP 49's reasons for a worker do not apply to a NumPy law | Its code cannot be identified, so resume is opt-in and it is not for published runs; no kill during a call; a crash takes the run; it cannot leave the process |
| C. Let the user name the whole adapter (`_ADAPTER` as a setting) | No new protocol | The user would implement the present provider's private request vocabulary and record shapes |
| D. Entry points | Discovery by name | A packaging mechanism for a need that a dotted path meets |

A and B share the adapter, the request vocabulary, the codec, the binding's checks and
the archive. They differ in the channel and in what the record can say.

#### 6.3 The two channels

**The worker (form A).** As SEP 49 §6.5 and §6.7 have it. The worker's import path is
the parent's `sys.path` less the directory of the script being run, and `-P` keeps
the working directory off it, so the module must be installed or on `PYTHONPATH`; the
refusal prints the path searched. The factory is imported at the `prepare` request,
so the provider's identity and digests are known before the gate looks at its cache.

**In process (form B): what a supported channel needs beyond the tests'.**

- A class in `src` that satisfies the binding's `_Channel`, chosen by `_open_provider`
  from the record's `form`; `tests/source_channel.py` then wraps it, so that the suite
  and the feature share one implementation.
- The adapter built around the callable directly, as `PyroraptorAdapter(provider)`
  already accepts a provider object.
- The frame bound the binding computes, in place of the tests' fixed 2³⁴ bytes.
- The stop polls of section 5.6 in the binding, and its interrupt branch no longer
  assuming a killed channel.
- **The callable's way to the binding.** The descriptor is JSON from which the
  response is rebuilt at once, and `asdict` copies whatever a record holds (it fails
  on a callable that owns a lock), so nothing live can be a field of the record or of
  `TDSEExecution`. The run's execution settings carry the callable; the driver, which
  holds both the settings and the declared responses, hands it to `prepare_binding`
  and to the consistency session beside the descriptor.
- **Scans.** A scan ships its builder, not a simulation: `Pool`, `Queue` and `Slurm`
  call `build(point)` in the worker that runs the point, so a law built there would
  run in whatever version of the code that host has. The refusal is a rule about
  identification, made where the simulation is built.

#### 6.4 Identity and resume

- The descriptor's response record holds the external record, tagged
  `kind="external"`. Two laws, two parameter sets or two declared strings are
  different runs; so are a factory and a law with the same string.
- **Existing runs.** No field is added to any existing record and the descriptor's
  schema string is not raised by this SEP. Identities and resume keys of `sae`,
  `hacc` and `tdcis` runs are the same before and after, which a test pins.
- **What the key cannot see.** A declared string does not identify code. Two closures
  over different tables have one key; so do two revisions of an unpinned module at
  one path; and a data file can change under a pinned module. No name or digest of
  source text establishes that two models are the same. What this SEP does about it:
  - the worker reports, at each preparation, the module file's digest and the
    provider's `model_digest`, and the run stores them with its execution record and
    in the binding record of every archived evaluation (the archive's session is
    opened before the worker exists, so its context holds the declaration only);
  - a resume and a replaced worker compare them as section 5.6 says;
  - a run meant to be reproduced should pin `module_sha256` and carry the digests of
    its data in `parameters`, where they enter the key, and have the factory verify
    them, as the example of section 5.5 does;
  - for a law none of this is possible, which is why its resume needs
    `trust_declared_identity`, an execution setting that enters no identity.

#### 6.5 The archive

A serializer `("external", "total_current")`, schema
`solprop.tdse-archive.external.response.v1`: `total_current`, `first_order_current`,
`valid`; `escaped_norm` (dimensionless) and `escaped_radius` (m) when declared, the
radius listed as absent for an ionised fraction; and, for
`TDSEArchive(outputs="full")`, a nested record `observables` with one float64
dataset per name and its unit as given, `"unspecified"` otherwise. Names, shapes and
dtypes are checked before any dataset is created. A reply that fails that check is
archived with its two currents and the failure, and the call is a `contract`
failure. The archive's schema string does not change. An older reader therefore
opens such a session and decodes its records generically, as `_read_record` decodes
any record; nothing refuses it, and nothing needs to.

#### 6.6 Backends, cost, dependencies

Both backends run both forms through the shared assembly. A call costs the law's own
time plus the codec: for a NumPy law on 6 to 12 rows of 10⁴ samples, tens of
milliseconds in the worker and less in process, against minutes for an atom. Expected
size: about 650 lines of code, 450 of docstrings, 1,600 of tests, less what the tests'
channel gives up. No new dependency.

### 7. Verification and validation

**Conduct.** All in the default and medium lanes; nothing needs the atomic provider,
the multimode proposal or any private data. A TDSE run refuses a fixed schedule, so
two runs are given the same steps by setting the initial and the largest step equal
(about ten steps); every comparison first asserts that the accepted positions are
equal and then compares at equal planes. Equality bit for bit is asserted of
transported and copied data and of identities. A quantity computed independently is
held to a rounding bound derived as [testing.md](../../testing.md) §3 and SEP 25
require. No tolerance is set from the residual of the case it judges.

| | Test | Quantity and acceptance |
|---|---|---|
| V1 | **Three routes, one law,** with the continuation absent or `"none"` in all three: a factory (a real worker), an in-process law, and the manufactured provider's `response` through the haCC adapter on the test channel; both backends; with and without an atomic window | the arrays the binding receives are those a direct call of the law returns, bit for bit (transport); the saved fields are then equal bit for bit, the three runs sharing the assembly and its inputs (`SOLPROP_FFTW_PLAN=estimate`, one thread). The three descriptor identities differ, and must |
| V2 | **The two currents by name.** A law with distinct, signed currents: the archived datasets carry the right names; in the limit of a pulse that touches neither taper the cubic law $p_{\rm NL}=\epsilon_0\gamma E^3$ gives the field of `KerrResponse(chi3=γ, thg=True)`, sign included; with the pulse centred in the trailing taper the source equals $\mathcal F[gS]-\mathcal F[g'S]/(i\omega)$, $S=\epsilon_0\gamma\,\partial_t(gE)^3$, built by the test | exact names; within $10^{-8}$ of the nonlinear change plus the rounding bound; within the rounding bound, and differing from the Kerr source by more than 0.1 in relative norm, so that the wrong drive would fail |
| V3 | **A rate law's parts, one at a time,** at one evaluation: the free current alone and the loss current alone, each against the closed form the test evaluates on the same samples | within the rounding bound. (The comparison with the built-in rate model is a demonstration in the manual, with its difference reported and no criterion: the two construct the source differently) |
| V4 | **Inert records and identities.** Pinned identities and hashes of one `sae`, one `hacc` and one `tdcis` configuration, before and after; an external descriptor's JSON round trip in both forms; a law that owns a lock; a stored factory record read with the module absent; each recorded field changes the identity and the callable object does not | equal strings; equal records; no copy is attempted; no import occurs; as stated |
| V5 | **Failures,** in both forms where they apply: `AtomicProviderError` (`native`); `ValueError`, `TypeError` (`interface`); `RuntimeError` (`unexpected`); a wrong shape, a NaN, an invalid sample, a missing or an unexpected norm, a malformed observable (`contract`); a worker that exits (`worker`) or prints (no failure) | the classification, the charge, the failure record and the archive's outcome; the next call is served |
| V6 | **Declaration and preparation:** each `MaterialError` and `DriverError` of §5.6; a missing `tdse_law`; a module that is not importable; a rejected parameter; a differing identity, flag, radius or digest; a lambda accepted as a law | the messages, each before any atomic call |
| V7 | **Resume.** A capped factory run resumed; the same with the module changed, and with only its table changed (`model_digest`); a replaced worker with a changed module; a capped law run without and with `trust_declared_identity`, and with the law's text changed; another declared string. Caps are set so that the interrupted and the uninterrupted run reach the same plane, the three diagnostic calls of each start counted | within the rounding bound at equal planes, and the cumulative ledger exact; refused, refused, failed; refused, resumed, resumed with a warning; refused by the hash |
| V8 | **Records and the archive,** for `outputs="required"` and `"full"`: the form, the digests and the name in the execution record and in each evaluation's binding record; a law without retrievable source; observables with and without units; an invalid observable on a call whose currents are valid; the memory record with and without `memory_bytes` | exact values; `null`; read back equal; the currents archived, the call a `contract` failure; `unreported` |
| V9 | **Stopping a law:** a stop pending before dispatch; a stop set during the first of two chunks; a held SIGTERM on native during a diagnostic call; an exception from the atom with a stop pending | as §5.6 in each case: the second chunk never starts, the terminal record and the restored budget agree, no partly evaluated trial is committed |
| V10 | **Where a law may not go:** a scan on `Pool`; an object with `plan` as `tdse_law`; a device | each refusal names the factory form |
| V11 | **The gate.** C1 for helium and for argon, and for an argon law declared helium; a changed `max_atomic_step`. C2: a first order with a cubic part. C3: a law that normalises by its largest row (refused at the weaker row) and one that normalises by its smallest (refused at the stronger). C4: a cubic law; $x^3-0.9x^5$; $x^3-x/4$; a linear atom; a 1% linear leak under a larger cubic. Calls: three at a start, none on a cache hit, none with `enforce=False`; a cap of one call | pass, pass, refused; a new cache key. Refused. Refused. $\rho=1/8$; 0.97, recorded and admitted; 0, recorded and admitted; `inconclusive`; admitted, which is the stated blind spot. The ledger; `ResponseBudgetError` before the first diagnostic call |
| V12 | **Batching.** A strong row, a weak one, a duplicate and a zero row: alone, permuted, in uneven chunks, and across a resume with another `max_batch_rows`; both forms; one mode | each row's currents, norm and projected source within $10^{-10}$ of its norm (the zero row, of the largest); row labels and charges exact |
| V13 | **The escaped norm** (Phase 2). The same nonzero fraction given to all three routes of V1 (the manufactured provider through its own `norm` attribute), born inside every plateau and still rising through the trailing taper: the continued source for windows of 40, 60 and 80 fs against the whole-lattice free-charge solution, for a norm beyond a radius and for an ionised fraction; `continuation="none"`; a norm declared and not returned | within the rounding bound and alias diagnostic of SEP 60's T2; the term above its floor, and the held source alone outside ten times the tolerance; the term absent; refused |
| V14 | The public module imports neither backend | the existing import test, extended |

**Demonstration, in the manual.** A cubic-plus-rate law in the law form, ten steps,
run in the documentation build beside the built-in model: it needs no private data,
no optional provider and no other proposal.

**External evidence, not a deliverable.** The reduced helium atom of section 5.5 run
through this route at full length against the campaign's record is the proposer's
own comparison (SEP 0 §7). It is reported in Part II if it is made and gates nothing.

### 8. Documentation

- A section of [the TDSE page](../../../guide/media/tdse.md), "An external atom": what
  the seam does to the two currents; the two forms with a table of what each can and
  cannot claim; "which form to use"; the worker's import rule; the warning that a law
  must not bring a runtime of its own; row independence; what the gate checks and
  what it cannot (§4.4); and the demonstration above.
- [Resuming](../../../guide/results/resuming.md) and
  [scans](../../../guide/workflows/scans.md): both forms' rules.
- The API reference of `solprop.driver.atomic_provider`.
- `kernel-contract.md`: the second adapter and the in-process channel.
- `dependencies.md`: an external atom does not need the optional provider.
- A changelog fragment (`added`).

### 9. Compatibility and impact

- No change to any existing run: numbers, identities, resume keys, archive layouts and
  messages of `sae`, `hacc` and `tdcis` are untouched (V4).
- `TDSEModel` gains a value; `TDSEExecution` gains `trust_declared_identity`, false
  by default; the capillary entry points gain `tdse_law`.
- The archive gains one serializer and keeps its schema string; an older reader
  decodes an external session generically (§6.5).
- The consistency module selects its reference by the response's target. For haCC
  and TDCIS that is the gas it selects today, and their cache keys do not change.
- `tests/source_channel.py` becomes a thin use of the supported channel; the existing
  tests are the check that its behaviour for them does not change.
- **Risks.** A public protocol is a promise; it is kept to two named arrays, one
  optional array, a mask and free-form observables. And the law form makes it easy to
  produce a result whose code nobody can name afterwards: the record's `unverified`
  flag, the refused resume and the once-per-run warning are there so that this is
  visible in the file and not only in the manual.

### 10. Alternatives considered

**The worker only** (this draft's first version). Rejected by the maintainer. The
in-process path exists in the test suite, where the driver's TDSE tests run on it,
and has run a campaign on native. The worker's reasons are about a provider with a
native runtime of its own and calls of minutes; a NumPy law has neither.

**In process only.** Rejected. Code that is not importable cannot be identified, a
second solver or a compiled model must not share the process (SEP 49 §6.5), and
nothing could be killed or sent to another host.

**The callable as a field of the record** (the second version). Withdrawn after
review: `asdict` descends into it, and the descriptor could not be rebuilt without
it. **A process-wide registry of laws** keyed by their declared string would also
keep the record inert, at the price of global state; an explicit argument is plainer.

**A remainder-order ratio as a gate** (the second version, $\rho>1/4$ refuses).
Withdrawn after review: the ratio refuses a valid quintic and admits a linear leak
(§4.4). **A fit over three or more amplitudes** to establish a perturbative regime
could decide more; it costs calls and a judgement about the protocol's intensity for
each model, and is left until a case needs it.

**A tabulated nonlinear dipole in `nonlinear/responses.py`, with a user ionisation
rate.** The brief for this work asked for this to be assessed. It would be a new
pointwise response, $P=n_0\,d_{\rm NL}(E)$ from a table, compiled into the fused
time-domain pass like `KerrResponse`, beside the existing `PlasmaResponse`, whose
`rate` already accepts a caller's function of the field amplitude (`EvaluableRate`).

| | External atom (this SEP) | Tabulated dipole response |
|---|---|---|
| Passes through the TDSE gate, subtraction, held current and archive | Yes: it is the point | No: a polarisation on the rate-model route |
| "Differs from the TDSE run only in the atom" | True by construction | Not true |
| Dispersion of the bound response beyond a cubic | Whatever the law computes | Needs a memory or spectral response of its own |
| Ionisation that depends on the waveform, a birth velocity | Yes | No: `EvaluableRate` is a function of the instantaneous amplitude, and `PlasmaResponse` has two fixed currents |
| Routes, backends, devices | Where haCC runs; CPU; Python | Every route and grid; both backends and GPUs, compiled |
| Speed | Tens of milliseconds a call; a 4 m capillary in about 20 s (campaign) | Faster; decisive only for large scans and spatial grids |
| Work | Small, driver-side | A response, its kernels, statistics and manual page: a SEP of its own |

The two are not substitutes. The tabulated response would be a useful model in its
own right, and it cannot represent the reduced atom that motivates this SEP nor
support the claim that atom is used for. An issue records it, beside #289 and
[#277](https://github.com/LupoLab/solprop/issues/277).

**Others.** Options C and D of §6.2. *Publishing the manufactured provider of the
tests:* it imitates one provider's record shapes. *A tuple `(first, total)` as the
result:* two arrays of one shape and unit in an order nothing checks. *A
remainder-only interface:* it removes C1 and C2, and the helper returns the gas's
first order at no cost.

### 11. Phases

On one branch, `feature/sep-0064-external-atom`, in one pull request. Each phase is
runnable alone, on `main` as it then is and without SEP 63.

1. **Both forms.** `ExternalAtom`, the model's rules, the descriptor record, the
   public module with `LawProvider` and `optmat_first_order`, the generic adapter, the
   in-process channel moved from the tests into `src`, `tdse_law`, the binding's
   result path and stop polls, the resume rule, the archive serializer, the gate's
   checks; tests V1 to V12 and V14 at one mode; the manual section with its
   demonstration. Independent of every open pull request. The two forms are one phase
   because V1 compares them.
2. **The escaped norm.** The continuation for an external atom (V13), on `main` with
   #1029 merged or stacked on it. If SEP 63 is on `main` by then, the joint test of
   one law at two modes is added here; if not, it is SEP 63's to add.

### 12. Open questions

None is open. John Travers settled three on 2026-12-22 (a law's resume is refused by
default and allowed by an explicit setting; the law form is allowed on both backends;
a law's source digest is recorded and never enforced) and the nine below on
2026-12-24, each as recommended.

- **Q1. Names and place.** *Settled:* as written: `ExternalAtom`, `model="external"`,
  `form`, `declared_identity`, `tdse_law`, `solprop.driver.atomic_provider`,
  `LawProvider`.
- **Q2. The gate.** *Settled:* C2 (homogeneity, $10^{-8}$) and C3 (row independence,
  $10^{-10}$) refuse; C4 is recorded only; the blind spot of §4.4 is accepted and
  documented. The bounds suit a NumPy law; a solver behind a factory that cannot meet
  them can run with `enforce=False` and its warning.
- **Q3. A known digest mismatch at a factory's resume** refuses unless
  `trust_declared_identity=True`. *Settled:* yes. It does not touch the law form's
  rule.
- **Q4. `tdse_law` as an execution-time keyword.** *Settled:* the keyword, not a
  registry (section 10).
- **Q5. What enters a factory's identity.** *Settled:* every recorded field, the
  import path and the provenance text included; a resume restarts the same run.
- **Q6. An escaped norm without a radius.** *Settled:* yes. #1029's binding and
  continuation record get a branch for it; a rate model has no sphere, and a made-up
  radius would be a false record.
- **Q7. Limits.** *Settled:* as written: `tdse_native` only; helium and argon only;
  `device="cpu"` only; no band rule; an unqualified-model warning on every run.
- **Q8. Scans.** *Settled:* a law on `Local` only.
- **Q9. Base branch.** *Settled:* Phase 1 from `main`; Phase 2 after SEP 60's
  continuation, which #986 carries since #1029 was merged into its branch on
  2026-12-24: stacked on #986, or from `main` once #986 has merged.

### 13. References

1. M. Geissler, G. Tempea, A. Scrinzi, M. Schnürer, F. Krausz and T. Brabec, "Light
   propagation in field-ionizing media: extreme nonlinear optics," *Phys. Rev. Lett.*
   **83**, 2930 (1999). doi:10.1103/PhysRevLett.83.2930

## Part II — Implementation record

### Phase 1 — both forms (2026-12-25)

Written by Claude Opus 5.6 (AI) on `main` as of 2026-12-24.

**What it has.** Everything section 11 lists for the phase: the `ExternalAtom` record and
the model's rules; the public module `solprop.driver.atomic_provider`; the adapter
(`driver/_external.py`), the in-process channel (`driver/_in_process.py`), which the
tests' channel now wraps, and the binding's side (`driver/_external_atom.py`); `tdse_law`
on the settings and both capillary entry points; the resume rules and
`trust_declared_identity`; the archive's serializer; the checks C1 to C4; the refusal in
scans; the manual section with its demonstration.

**Tests.** V1 to V12 and V14 pass. V1 is bit for bit on both backends, with and without an
atomic window, through a real worker. V4's identities were computed on `main` and pinned.
In V9 the held signal is tested inside the scope native opens around its hook, not in a
native run.

**The demonstration** is a cubic and tunnelling law built from optmat's coefficient and
rate, over 0.5 mm of a 125 µm radius capillary with 1 bar of helium and 300 µJ in 10 fs.
Its final field differs from that of the built-in Kerr and plasma responses by 3.4e-7 of
the norm, 1.8e-4 of the change the nonlinearity made.

**Differences from Part I.**

- The demonstration is not ten steps. A TDSE run takes the adaptive integrator only, whose
  start-up needs about sixty short steps at the default tolerance. It takes 6 s.
- Two messages for an SAE response changed: the refusals of a consistency check now say
  that it applies to "haCC, TDCIS and external responses only", because the old text was
  no longer true. Section 9 says no message changes.
- An infinite ratio in C2 or C3 (a first order that vanishes at one amplitude only) is
  recorded as null and named in the refusal, since the record is JSON.

### Phase 2 — the escaped norm (2026-12-25)

Written by Claude Opus 5.6 (AI) on SEP 63's branch, which holds SEP 60's continuation, and
not on #986 alone, so that the joint test of the two proposals is here.

**What it has.** `continuation=None` resolves to `"escaped_electrons"` for an atom that
declares its escaped norm and to `"none"` otherwise, and asking for the term without the
norm is refused. The binding compares the declared radius when it opens the atom, compares
none for an ionised fraction, and stores `null` for the neglected-current bound. The
descriptor is version 7. An external atom is admitted at several modes with
`kerr_model="tdse_native"`, which SEP 63's table did not name. V4's pinned identities
are now those of SEP 63's branch, where the other models' own changed.

**V13 passes** at two modes, for windows of 40, 60 and 80 fs and a fraction that rises
through each closing taper: the three routes' arrays are equal bit for bit, the source is
the whole-lattice free charges' within SEP 60's four rounding budgets and alias diagnostic,
the term is over 1,000 budgets, and the held source misses by over ten tolerances.

**The joint test with SEP 63 passes** on both backends: one law with its norm gives the
same two-mode field bit for bit as a factory, as an in-process law and as the manufactured
haCC provider's response.

**The reduced helium atom of section 5.5,** by hand and gating nothing: 4.05 m at one mode
with six nodes, 487 accepted steps, on native. The factory's and the law's final fields
differ from the monkeypatched route's by 3.2e-9 and 3.8e-9 of the peak. That is the
model's own reproducibility: two runs of the monkeypatched route over the first 5 cm
differ by 1.7e-9 to 6.7e-9, probably because the model takes a finite difference, which
amplifies rounding. The comparison was not made against the campaign's record.

**Completion.** Both backends run both forms and are compared by V1, V13 and the joint test.
Section 12 left no question open. A tabulated nonlinear dipole response (section 10) is
[#1077](https://github.com/LupoLab/solprop/issues/1077), and an external atom's own
qualification is its user's. This SEP is merged with the pull requests it is stacked on,
#1080, #1079 and #986.

## Part III — History

- 2026-12-22: Drafted, with the atom in the provider worker only.
- 2026-12-22: Revised at the maintainer's request before any review: two declared
  forms of the record, a factory in the worker and a law in process, with the
  behaviour of each (sections 5.6 and 6.3) and "worker only" moved to the
  alternatives.

- 2026-12-22: GPT-6 (AI) reviewed Part I, together with the multimode draft (R1 to
  R14, below).
- 2026-12-22: John Travers settled three questions of the law form: its resume is
  refused by default and allowed by an explicit setting; it is allowed on both
  backends; its source digest is recorded and never enforced.
- 2026-12-23: Revised after the review; every point is answered in *Response to
  review* below. The record became inert with the callable handed to the run beside
  it, the result record keyword-only, and the remainder-order ratio a diagnostic.
  Recomputed or tried for the response, outside the package: the reviewer's two
  counterexamples to the ratio, `dataclasses.asdict` on a callable that owns a lock,
  and the comparison of a windowed cubic current with the Kerr source.
- 2026-12-24: Placed in the repository as SEP 64, with tracking issue
  [#1069](https://github.com/LupoLab/solprop/issues/1069). The review below is
  unchanged: its NN and MM are the placeholders the two drafts carried, for SEP 63
  (several modes) and SEP 64 (an external atom).
- 2026-12-24: John Travers settled questions Q1 to Q9 of section 12, each as
  recommended. Section 12 was rewritten to record the answers; nothing else of Part I
  changed.
- 2026-12-24: Reviewed by John Travers (human), who read Part I and accepted it with
  the answers to section 12 recorded above.
- 2026-12-24: The automated review of the documentation pull request raised one
  point (below). In answer, the gate of section 4.4 makes three diagnostic calls
  instead of two, so that C3 compares both rows; V7 and V11 follow. This is the one
  change to Part I after the maintainer's reading; merging the pull request is his
  acceptance of it. Accepted.
- 2026-12-25: Implemented in pull request #1081 (Part II). Status set to Final, and this
  document moved to the archive; merging the pull request is the maintainer's approval.

### AI review — 2026-12-22

GPT-6 (AI), reviewing Part I together with the multimode TDSE draft (NN).
I checked `1949f412` and the proposed changes in [#986](https://github.com/LupoLab/solprop/pull/986)
and [#1029](https://github.com/LupoLab/solprop/pull/1029) at `2d4ab2a5` and `6a7feb66`.
I would keep both forms and the shared assembly. The following questions concern
what can be inferred from the two currents, what can be reconstructed from a record,
and how to test both claims.

- **R1 (blocking, §§4.4, 7 V11, 12 Q6). Can the ratio justify a refusal?**
  Scale one protocol waveform by $x$ and let the remainder be a fixed trace times
  $x^3-0.9x^5$. Its first order is exactly zero, yet $\rho=0.96875$.
  Conversely $x^3-x/4$ contains a linear leak and gives $\rho=0$. A purely linear
  atom with the correct shadow gives $0/0$, and an ionisation-only law can do the
  same at both weak drives. I would record this as a diagnostic unless a resolved
  perturbative regime is established. Define an absolute subtraction floor, an
  inconclusive outcome, and a separate check that $j_1(E/2)=j_1(E)/2$ within
  error. Test those counterexamples and a leak masked by a larger cubic. What
  evidence across amplitudes would warrant refusing a finite, valid response?

- **R2 (blocking, §§3.1, 5.1, 6.3–6.4, V4/V7). How does a law survive translation?**
  `translate.tdse._response_record` calls `dataclasses.asdict`, which descends into
  the callable and can try to copy a bound object's lock before a field is deleted.
  `record=False` is honoured by the output serialiser, not by `asdict`. Moreover,
  `TDSEDescriptor.__post_init__` rebuilds the response even for a fresh run. A law
  record has neither a live callable nor a factory, which the public constructor
  refuses. Specify a validated, inert description with an explicit form tag, and
  keep the live handle outside that traversal. Test a callable owning a lock,
  JSON round-trip, inspection without the user's module installed, and refusal
  before execution when the handle is missing. Trust cannot supply a missing law.

- **R3 (high, §§4.4, 5.1, 6.4, V4/V7/V8). What identifies the actual model on restart?**
  Two closures with different captured tables and the same recorded fields have
  the same key. So do two revisions of an unpinned factory at the same path.
  Changing a data file loaded by the factory can even leave a pinned module
  unchanged. Specify what happens on a changed or unavailable observed digest at
  resume and on worker replacement. I recommend rejecting a known mismatch by
  default and requiring the declaration to identify transitive model data for
  reproducible runs. Exercise a changed module and a changed table separately.
  Apply the same distinction to consistency-cache reuse. A name or source-text
  digest alone cannot establish equivalence.

- **R4 (high, §§4.4, 5.4, 6.1, V11). Which reference and cache entry are used?**
  On both bases `gate_run` and `check_consistency` require a haCC or TDCIS
  basis. The linear reduction path selects He for `HaccBasis` and Ar otherwise,
  and reads `basis.preset`. Simply relaxing the type guard would misroute external
  helium. Select by the declared target, cover the standalone check and the run
  gate, and key both reductions by the inputs that affect them, including target,
  numerical step if used, provider revision and protocol version. Test He and Ar,
  a deliberately wrong reference, and a changed step at fixed basis identity.
  The existing manufactured laws passed the 800 nm protocol for both gases in
  my check, with maximum $|\kappa_1-1|$ below $4\times10^{-14}$.

- **R5 (high, §§4.4, 5.6, 7 V7/V9/V11). How many calls does the gate consume?**
  The existing diagnostic already returns total and first order at $E$. Can the
  ratio reuse that row and charge only one more at $E/2$? SEP 20 §5.4 makes
  `enforce=False` skip the check entirely. V11 seems to expect a measured
  failure followed by a warning. Specify skip versus override, cache-hit and
  refresh behaviour, reservations, archive roles and interrupted diagnostics.
  Test an insufficient cap before the gate and a resumed law with its cumulative
  ledger restored before rechecking. Match the optical restart plane, since
  extra diagnostics can change where the same call cap stops a run.

- **R6 (high, §§4.1–4.3, 5.1–5.3, V12). What quantity does continuation add?**
  $(e^2/m_e)c\bar n E_d$ is a current **rate** per atom. SEP 60 §4.3 adds its
  transform divided by $i\omega$ on active bins. Through the trailing taper use
  the instantaneous $n(t)$, then hold the last value. The drive here precedes
  the window gate. Please distinguish a one-electron ionised fraction with no
  sphere from a norm measured outside a finite radius. In #1029 `escape_radius`
  is numeric, the binding compares radii, and the continuation record reads a
  neglected-current bound absent from `AtomicResponse`. Specify the absent
  values, units, checks and archive representation. Test both cases, explicit
  hold, incompatible declarations and a rising norm through the taper.

- **R7 (high, §§5.5, 7 V1/V12, 11, with NN T8). Are the three runs the same problem?**
  In #1029 `FakeHaccProvider.response` supplies two currents. The norm comes
  separately from `fake.norm` or a manufactured default. A windowed haCC run can
  therefore continue a different population from the law, or continue when the
  external run holds. First reproduce the earlier comparison with continuation
  explicitly off everywhere. Then feed the same nonzero fraction to all three
  paths, compare the extra source separately and include a delayed second mode.
  Compare against the independent whole-lattice free-charge solution of SEP 60
  T2, including its alias and rounding budgets. Equal windows alone can also
  agree when the term is accidentally zero.

- **R8 (high, §§4.1–4.2, 7 V2/V3). Restrict the Kerr identity to its valid limit.**
  For a windowed cubic the atom differentiates $(gE)^3$. SEP 26 §4.1 then
  applies the edge-free operator to that current. Ordinary Kerr uses the
  lattice-collared polarisation. I compared the two source spectra for a cosine
  at 800 nm with a 5 fs intensity-FWHM Gaussian, on a 120 fs lattice with a
  60 fs atomic window and 5 fs Planck tapers. Over 90 nm–3.2 µm the relative
  $L_2$ difference was below $10^{-14}$ when centred and **0.819** at a
  27.5 fs delay, unchanged from 25 to 12.5 as. Use a localised pulse away from
  both tapers for V2 and an independent gated reference for the delayed case.
  Without an atomic window the binding passes the full row unchanged. A source
  gate cannot guarantee that an arbitrary input row joins smoothly.

- **R9 (high, §§4.2, 5.2, 6.3, 7, with NN §§4.6, 4.8). Does batching change the law?**
  Repeating an identical batch misses a law that normalises by its largest row.
  Require a row's result to be independent of row order, neighbours, chunk size
  and plan history within a stated numerical bound. Compare a strong row, a weak
  one, a duplicate and a zero row alone, permuted and split unevenly. Repeat on
  resume with a different `max_batch_rows`. Check currents, norm and projected
  modes in both forms, and exact row labels and charges. Keep this test possible
  at one mode so Phase 1 has no dependency on NN.

- **R10 (high, §§5.2–5.3, 5.6, 6.3–6.6, V5/V13). What can the binding admit and archive?**
  SEP 49 §6.5 charges the provider's persistent plans as well as transport.
  `AtomicPlan` has no memory report. State what `memory_limit` covers for each
  form and how an unknown plan size is handled. Specify how the factory identity
  becomes available at handshake or preparation, before a cache lookup, and
  how it reaches the archive opened earlier by `tdse_run._prepare_atomic`.
  Define the nested observable format, units, dtype, shape and name checks,
  including reserved names, before creating datasets. The current reader
  decodes records generically in `_read_record`. What enforces §9's claimed
  refusal by an older reader? [#1039](https://github.com/LupoLab/solprop/pull/1039)
  concerns results and recipes. Does it apply to the raw archive? Test
  required and full outputs, including an invalid result and a serialisation
  failure on the same call.

- **R11 (medium, §§5.1–5.2, 5.6, V5/V6/V10). Which declarations reach user code?**
  `recipe.metadata` marks the entire `tdse` keyword `recipe=False`. Keep that
  boundary explicit for factories too, unless a separate design authorises
  loading executable providers from recipes. Reading a record should never
  import the factory. `_check_tdse_execution` already refuses a non-haCC
  `hacc_cache` with `DriverError` before binding. Align the failure table with
  the actual entry points, give the expected classification for each V5 case,
  and clarify how a two-argument law could receive `max_atomic_step`. Distinguish
  a worker managing its own runtime from a request for a non-CPU execution
  setting, currently refused for either form.

- **R12 (medium, §§1, 7, 11). Which evidence gates each phase?**
  Keep exact checks for lossless transport, copied arrays and identity records.
  Use SEP 25 and `testing.md` §3 bounds for independently computed fields.
  TDSE refuses a fixed schedule. Specify how matched Adams steps are obtained
  and verified. For V3 separate free and loss currents, Kerr, gates and the
  integration rule against SEP 27. Set a prior acceptance budget or use a
  separate calibration case before testing a held-out waveform. Twice the
  observed residual on the test case would accept a systematic error. Keep
  the full-length paper comparison as external evidence under SEP 0 §7 and
  specify a short self-contained demonstration that can pass without the
  private model data, the optional provider ([#248](https://github.com/LupoLab/solprop/issues/248))
  or the other draft.

- **R13 (high, §§5.1–5.5, V1/V2). Can a caller swap the two currents silently?**
  The tuple is `(first, total)` but the record example uses
  `AtomicResponse(total, first, ...)`. Both have identical shapes and units.
  Reversing them negates the nonlinear source. At weak drive the two linear
  slopes coincide and the remainder norm is unchanged, so both gates can
  pass. I recommend one named representation or keyword-only record fields
  and a single explicit conversion for tuples. Exercise both forms with
  distinct signed currents and compare the archived names and the sign of
  the projected nonlinear change against an independent reference.

- **R14 (medium, §§5.6, 6.3, V5/V9, with NN T6). What survives an interrupted chunk?**
  The binding charges before `request` and archives the raw reply after it.
  Polling inside the channel immediately before and after the law can
  therefore charge an unstarted call or discard a completed reply. The
  interrupt path also assumes the channel has already been killed. Define
  which boundary owns the stop, what is archived and whether a partly
  executed callable can be reused. Test a pending stop before dispatch, a
  stop during the first of two chunks, a signal during a diagnostic and a
  provider exception coincident with a stop. Check the next chunk never
  starts, the terminal record and restored budget agree, and no partially
  evaluated trial is committed.

### Response to review — 2026-12-23

By the drafting agent (Fable 5.2). Every point was checked before it was answered:
the statements about code by reading `1949f412`, #986 at `2d4ab2a5` and #1029 at
`6a7feb66` (the heads have not moved), the numbers by recomputing them outside the
package. Nothing of solprop was run. One of the reviewer's statements could
therefore not be repeated, and it bears on no revision: that the existing
manufactured laws pass the 800 nm protocol for both gases with
$|\kappa_1-1|<4\times10^{-14}$ (R4). No claim of the review failed its check, and
several statements of the draft did (R2, R5, R10, R11, R13). All fourteen points are accepted.
Both blocking points end in a revision; three choices they leave are put to the
maintainer (Q2, Q3 and Q4 of section 12).

- **R1. Accepted** (blocking). *Checked:* $x^3-0.9x^5$ gives 0.096875/0.1, so
  $\rho=0.96875$; $x^3-x/4$ gives $0/0.75$, so $\rho=0$; a linear atom gives $0/0$.
  The ratio decides nothing in either direction. *Changed:* section 4.4. The ratio is
  now C4, recorded and never a ground for refusal, with a subtraction floor and an
  `inconclusive` outcome. The separate check asked for is C2,
  $j_1(E/2)=j_1(E)/2$ within $10^{-8}$, which does refuse, because a first order is
  linear at any amplitude. The section says plainly that a small linear residue in
  the remainder is not detected. V11 has the counterexamples and the leak under a
  larger cubic, which is admitted and recorded as the blind spot. *To the question
  "what evidence across amplitudes would warrant refusing":* none that two
  amplitudes can give; a fit over more is in section 10 as an alternative not taken.
- **R2. Accepted** (blocking). *Checked:* `_response_record` is
  `asdict(response)` followed by `del record["consistency"]`;
  `TDSEDescriptor.__post_init__` calls `_response_from_json` on every construction;
  `record=False` is read in `output/serialisation.py` and nowhere else; and, tried in
  plain Python, `dataclasses.asdict` of a record holding a callable object that owns
  a lock raises `TypeError: cannot pickle '_thread.lock' object` (a bound method of
  one too; a plain function is passed through). The draft's design could not work.
  *Changed:* the record is inert, with an explicit `form` tag, and is rebuilt from
  JSON like any basis (sections 3.1, 5.1); the callable is an execution-time
  argument, `tdse_law`, outside every traversed record (sections 5.1, 6.3); a
  missing one is refused before any preparation, whatever the trust setting. V4 has
  the lock, the round trip and the read without the module; V6 the missing handle.
  Q4 asks whether the keyword is the wanted carrier.
- **R3. Accepted.** *Checked:* the draft compared nothing on a factory's resume and
  only warned for a law. *Changed:* sections 5.6 and 6.4. Observed digests (the
  module file's, and a new optional `model_digest` the provider computes over its
  data) are stored with the run and with every archived evaluation; a known mismatch
  on a factory's resume refuses unless trusted; a replaced worker must match with no
  override; an unavailable digest is recorded as such. The law form keeps the rule
  the maintainer settled: refused by default, and under the explicit setting a
  differing source digest warns. Section 6.4 states that no name or source digest
  establishes equivalence and what a reproducible run should pin. The cache key
  carries the same digests; a law is never cached. V7 changes the module and the
  table separately.
- **R4. Accepted.** *Checked:* `gate_run` and `check_consistency` raise for any
  basis that is not `HaccBasis | TDCISBasis`; `evaluate_consistency` takes
  `"He" if isinstance(basis, HaccBasis) else "Ar"`, reads `basis.preset` and
  `basis.label`, and keys the cache without the step. *Changed:* C1 selects by the
  declared target; both entry points cover the model (`check_consistency` takes
  `law=`); the key gains the target, `max_atomic_step` and the digests (sections
  4.4, 5.1, 9); the record has `preset` and `label`. V11 tests both gases, a wrong
  reference and a changed step.
- **R5. Accepted.** *Checked:* `diagnostic_currents` returns the total and the first
  order of the one row; `enforce=False` returns `skipped` before any call.
  *Changed:* the gate is two calls, not three: the existing row gives $S(E)$, and one
  new call of two rows gives the rest (section 4.4). Both are reserved before the
  first and archived as `diagnostic`. `enforce=False` skips all four checks with no
  call; the draft's "refused, then admitted with a warning" was not what that
  setting does and is gone. A cache hit costs nothing; a law pays two calls at every
  start. V7 sets its caps so that interrupted and uninterrupted runs reach the same
  plane with those calls counted, and V11 has the insufficient cap.
- **R6. Accepted.** *Checked:* in #1029 `_held_norm` keeps the returned norm to the
  window's last sample and holds it after; `TDSEGasResponse.escape_radius` returns a
  float; `_escaped` refuses a radius that is not that float; `_continuation_record`
  reads `neglected_current_bound_at_end` from the monitors. *Changed:* section 4.3
  gives the term as a rate, its division by $i\omega$, the instantaneous norm through
  the taper and the drive before the gate, and separates a norm beyond a radius from
  an ionised fraction with no sphere, with what is compared, stored and `null` for
  each (also sections 5.1, 6.5). V13 tests both, the hold, the incompatible
  declarations and a norm that rises through the taper. Q6 notes that #1029's code
  needs a branch.
- **R7. Accepted.** *Checked:* #1029's manufactured provider fills `escaped_norm`
  from `fake.norm` or a default, apart from `response`. *Changed:* V1 runs with the
  continuation absent or `"none"` on all three routes; V13 gives all three the same
  nonzero fraction, compares the continued source with the whole-lattice solution of
  SEP 60's T2 under its budgets, and asserts the term is not zero. The delayed
  second mode is the joint test with SEP 63 and belongs to whichever merges second.
- **R8. Accepted.** *Checked:* recomputed, 0.819 at a 27.5 fs delay and below
  $10^{-14}$ centred, the same at 25 and 12.5 as; `_drive` returns the rows unchanged
  without a window. *Changed:* section 4.1 states the limit with the figure; section
  4.2 no longer says the gate makes every row periodic; V2 is the localised case
  plus a delayed case against a gated reference the test builds.
- **R9. Accepted.** *Changed:* section 4.2 makes row independence a requirement with
  a bound; C3 checks it at the gate at no extra call (the second diagnostic call
  repeats the first's row beside another); V12 is the test asked for, at one mode,
  in both forms, across a resume with another `max_batch_rows`.
- **R10. Accepted.** *Checked:* `_read_record` decodes by dataset type whatever the
  serializer, and the reader refuses only another archive schema string, so the
  draft's "an older reader refuses an external session by name" was false; the
  archive is opened before `prepare_binding`; #1039's file list has no file of the
  raw archive. *Changed:* section 5.3 says what `memory_limit` covers and how an
  unreported plan is recorded (`AtomicPlan.memory_bytes`); section 6.3 says when the
  factory's identity is known and section 6.4 where it is stored, given the order of
  opening; sections 5.3 and 6.5 define the observables (names, reserved names,
  dtype, shape, units, the nested record) and that they are checked before any
  dataset is made; sections 6.5 and 9 correct the reader claim. V8 covers both
  output selections and the invalid observable on a valid call.
- **R11. Accepted.** *Checked:* the `tdse` parameter is
  `Form("object", types=("TDSEGasResponse",), recipe=False)`;
  `_check_tdse_execution` raises `DriverError` for a `hacc_cache` beside any model
  but haCC. The draft's "a law in a recipe" row described a path that does not
  exist. *Changed:* section 2 keeps the recipe boundary for both forms and section
  5.1 says reading a record imports nothing; the table of section 5.6 follows the
  real entry points; V5 names the classification of every case; section 5.1 says how
  `max_atomic_step` reaches a provider and that a law never sees it; the device row
  separates solprop's request from a worker's own runtime.
- **R12. Accepted.** *Changed:* section 7 opens with the conduct (matched steps and
  how they are verified; what is exact; bounds for what is recomputed; no tolerance
  from the judged case's residual). V1's exactness is now argued from transport. V3
  no longer takes twice its own residual: the parts of a rate law are tested one at a
  time against closed forms, and the comparison with the built-in model is a
  demonstration with no criterion. The full-length comparison with the campaign is
  external evidence that gates nothing, and the manual's ten-step demonstration
  needs neither private data, nor the provider, nor SEP 63.
- **R13. Accepted.** *Checked:* the draft's tuple was `(first, total)` and its record
  `AtomicResponse(total, first, ...)`. *Changed:* one representation: a keyword-only
  `AtomicResponse`, and no tuple (sections 4.1, 5.2, 10). V2 uses distinct signed
  currents and checks the archived names and the sign of the nonlinear change
  against the Kerr run.
- **R14. Accepted.** *Checked:* `evaluate` calls `self._budget.charge` before
  `self._worker.request` and archives after it; `Worker.request` kills the worker on
  any `BaseException`, which the binding's interrupt branch relies on. *Changed:*
  section 5.6 gives the stop to the binding, with two polls per chunk and the outcome
  of each case, and says when the callable may be used again; section 6.3 lists the
  change to the interrupt branch. V9 has the four cases.

### Automated review of the pull request — 2026-12-24

Codex (AI), reviewing the documentation pull request
[#1071](https://github.com/LupoLab/solprop/pull/1071). It is not a review of the
whole of Part I, so it is not listed among the reviewers. One point:

- **P1 (medium, §4.4, V11). Compare a weaker row with and without a stronger
  companion.** A law that normalises its nonlinear current by the largest field
  amplitude of its batch, with a correct first order, passes C1 to C3: both calls
  have the same largest amplitude, $E$, so the repeated row $E$ is unchanged. That
  is the batch dependence V11 says must be refused, and it changes results when
  `max_batch_rows` changes, a resume included. Recommended: compare $E/2$ evaluated
  alone with $E/2$ beside $E$, and reserve the extra call.

### Response to the automated review — 2026-12-24

- **P1. Accepted.** *Checked:* with the two calls $(E)$ and $(E/2,\,E)$ the only row
  evaluated twice is the stronger, and a current scaled by the batch's largest
  amplitude is the same in both; V11's own example was therefore not refused.
  *Changed:* a third diagnostic call, the single row $E/2$; C3 compares each row of
  the two-row call with the same row alone, which also refuses a law that scales by
  the smallest amplitude; the three calls are reserved together, and a law spends
  three at every start (section 4.4). V7 counts three and V11 names both laws. This
  replaces "two calls, not three" in the response to R5 and "at no extra call" in
  the response to R9, above.
