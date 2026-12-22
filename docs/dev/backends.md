# Backends: executing the propagation

Everything that touches the propagated state during a run is reached through one seam, and
only the backends know how the state is laid out, transformed and stepped. This document
fixes the seam, the reference backend, compiled execution and the native backend (built
from `native/`), the threading model, the memory ledger and admission, which backend runs
what, and what each backend is for and where new features land (§10). Which
backend to choose for a run is the user guide's
[Choosing a backend](../guide/performance/backends.md). Decisions: ADR-002, ADR-003,
ADR-013, ADR-020, ADR-023, ADR-064, ADR-068, ADR-077.

## 1. The seam

Public simulation settings default to `backend="auto"`. `resolve_name` probes the
native package without importing it, resolves to `"native"` if it is installed and the
processor is at or above a build's baseline, and otherwise raises `BackendError`, saying what
to do; it stores that name before execution or worker transfer. `auto` has no fallback.
Native being installed is a packaging policy ([SEP 43](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0043-retire-numba-cpu.md) §5),
so a run does not have to prove that native could execute here, and nothing loads a runtime to
enforce it. A TDSE response's `auto` resolves to `native` like every other run (SEP 49, ADR-078).
Explicit names are preserved, so `backend="numpy_ref"` runs where
native is absent and `backend="native"` on a processor below the baseline raises the package's refusal.
`select` also accepts `"auto"`, checks `SOLPROP_REQUIRE_DEVICE` against the actual build before
anything is allocated, and logs the actual backend at INFO after
successful construction. Import, build, device and unsupported-problem errors stay visible and
stay distinct, and the registry finds the processor baseline out
by running the package's own pure-Python check by path, without importing the package. This
selection policy changes no kernel-contract member (ADR-029).

The protocol is drawn at the level of operations on the state, because an `xp`-style abstraction over
`numpy`/`jax.numpy`/`cupy` would force every backend to keep the array compiler's structure
(out-of-place transforms, separate scaling passes, materialised stages, one reduction per
statistic), and that structure is precisely what a fast backend exists to change.

```python
class Backend(Protocol):
    name: str

    @property
    def request(self) -> RunRequest: ...  # the run request it was built for
    def prepare(self, problem, request) -> PreparedExecution: ...  # a run's session
    def metadata(self) -> dict[str, object]: ...  # what the execution was
    def edge_memory(self, space: object) -> int: ...
    def timing_probe(self, start: Start) -> TimingProbe: ...  # commits nothing
    def memory_ledger(self) -> dict[str, int]: ...
    def close(self) -> None: ...  # idempotent
    @property
    def closed(self) -> bool: ...  # a failure can close a backend
```

That is the whole protocol ([SEP 52](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0052-backend-shape.md) §5.1): a run goes through the backend's session
(`prepare(...).start(...)`, SEP 47 §5.2), which loads the start, schedules the run,
reports its events and exports its fields, on both backends. Each backend has the same
five parts behind it: a lowering, a workspace that holds the state and does every
state-sized operation, the engines a march asks of it, the marches, and the session
(§1, point 3). The NumPy reference's are `NumpyRefBackend`'s constructor tables,
`NumpyWorkspace`, the engines of `solprop.backends.engines`, the marches of
`backends/numpy_ref/marches/` and `HostSession` (`backends/numpy_ref/session.py`): all
five live in `backends/numpy_ref/`, beside the reference's passes. The native backend's are its lowering into
`_core.Problem`, `_core.Workspace` over its resident state, `rk::Engine` and
`march::Engine`, its compiled marches and `session.cpp`, of which `HostSession` is the
Python counterpart. The reference's session and marches are the Python statement of
what `session.cpp` and the compiled marches do, and the decision traces hold the two to
the same decisions, but native imports none of them: they live in `numpy_ref` because
only the reference runs them. What stays in `solprop.backends` is shared and stateless:
the controller cores (`adams_core`, `rk_core`), the engine protocols (`engines`) and the
low-storage method (`backends/low_storage.py`), the interface native's compiled marches
are traced against, and the exponential coefficients and the preparation refusals. Both read the same run records (`solprop.backends.records`), built
once per run by shared code; native's cross the seam by field table (§4).

The listing is abbreviated; `solprop/backends/protocol.py` holds the exact signatures and
docstrings, in this order, which [architecture.md §9](architecture.md#9-backends-in-one-page)
follows.

Rules: a backend is constructed from a validated `PropagationProblem`
([kernel-contract.md](kernel-contract.md)), the `RunRequest` that carries the run's
policy ([SEP 47](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0047-run-ownership.md) §5.2; it checks the two with
`validate_run` before it allocates) and host arrays, and returns host arrays; its
buffers, layout and plans are private; the state is never a parameter of anything a
session is asked; the numbers are the contract — a backend is correct when it reproduces the
reference to the stated bound. Selection is by name (`backends.select(name, problem, request)`);
availability is detected with `importlib.util.find_spec` (importing an accelerator package
can initialise a device runtime), never cached; a name that is neither backend raises
`BackendError` naming `native` and `numpy_ref` wherever a requested name is resolved, and
`native` without its package raises `ImportError` saying what to install. `metadata()` says what the execution *was* — the name, the
resolved propagator mode, and whatever pools, plans and digests the backend has — and the
driver writes it into the run's `RunMetadata.backend`, outside the resume key.

**The two backends.** There are exactly two (ADR-077), `registry.BACKEND_NAMES`:
`numpy_ref` and `native`, with no plugin rows and no other backend. `select` constructs
the reference as `solprop.backends.numpy_ref.NumpyRefBackend` and the native backend
as `solprop_native.NativeBackend`, each called as
`factory(problem, request, *, grid, modes, profiles, tdse_binding, options)`, importing
each only when
it is selected. `SOLPROP_REQUIRE_DEVICE` is checked first, against the installed
native build's `build_info()` (the reference is refused a required device by name);
only then, before a native construction, does it run SEP 46's first-use calibration.
`auto` is `registry.AUTO`, `native`, with no fallback.

**Periodic statistics are the session's.** Each session decides which accepted steps
produce rows and keeps them between events: the reference's in a host buffer it drains at
each event, the native session in its bounded resident chunk buffers. The storage hooks
the step driver once carried for a device backend are gone with it (SEP 52 §5.1).

**Boundary warnings are barriers on both backends.** The boundary monitor's and the
transverse edge's warnings arrive as `ServiceRequired` events of kind `WARNING` at the
committed endpoint they arose at, one barrier each, in order (SEP 52 §5.1): the caller
emits each with `emit_warning`, so its filters may raise it and fail the run there with
that endpoint's field checkpointed, and once allowed the next advance does the rest of
that point's work, once. The reference's monitor and edge put their warnings into a sink
the session drains (`BoundaryMonitor.sink`); used on its own, a monitor issues them
through `warnings.warn` as before. Both sessions report their execution facts through
`execution_record`, which the service loop reads (`driver.run.SessionFacts`).

**No groups.** A backend runs one trajectory per session; there is no group or batch
interface. A fixed-schedule `Batch` executor and its groups (`GroupSession`,
`prepare_group`, the reference's lockstep `HostGroup` and `NumpyBatchBackend`, and the
native group session) were removed by SEP 52: on native a group built a complete backend
per member and fused nothing.

**Three things every backend owes, beyond the protocol's members.**

**1. Reductions to the error bound.** The error norm and every statistic a backend reduces
are compared by numerical error, not bits
([SEP 25](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0025-rounding-level-reproducibility.md)): a reduction may be ordered,
chunked and threaded however measures fastest, provided its rounding bound, `γ_n` of the
sum of the magnitudes for a reduction of length `n`, is the one its tests assume. The norm
is *control flow*: it decides whether a step is accepted and what the next proposal is, so
a norm that changes in its last bit with the thread count can fork an adaptive trajectory.
That is accepted. Two adaptive runs whose trajectories may fork are compared by their
accuracy envelopes, and comparisons at rounding level run both sides on one prescribed
schedule ([testing.md](testing.md) section 3). The native CPU build computes in **two
stages** — the partials of each column, `partials_(3, slots)`, in a team kernel, then the
host's sum over each row in index order (`collect_trial`) — and the device form is a
fixed-order tree reduction (a fixed block count, each block reducing its own contiguous
range, then one serial pass over the block results). Any other order (`parallel_reduce`, a
threaded tree) is admissible with the bound of its own tree, and the resident Adams march
takes one: its trial norms and its scale's magnitude (`adams_norms` and the
`adams.magnitude` reduction in `native/src/general/`) are a `parallel_reduce` on every
build, CPU and device (ADR-049). The native tests
(`native/tests/test_api_contract.py`, driving `thread_invariance_probe.py`) compare one
thread against many on a fixed schedule within the step's rounding bound.

**2. The device form of the stage.** A stage's z-dependent quantities cross the seam as a
small bundle of host scalars (`translate.stage.scalars`) against a fixed set of arrays
uploaded once (`translate.stage.terms`); `ΔΦ` is one linear combination of the terms over
the bundle's floats and nothing about the representation reaches the backend
([kernel-contract.md §1](kernel-contract.md#1-identity-and-validation)). The contract's z-table fallback has no such
split, so `PropagationProblem.device_ready` is false for it. NumPy evaluates the general
representation directly. The native CPU build gives the table the split itself (SEP 29 section 6.6): its coefficients
cross once, in the workspace's `Problem` (its `z_tables`, uploaded where the workspace is
built; `include/solprop_native/march/z_table.hpp`), and each trial has the table evaluated at
its distinct positions into term slots of the state's size (`stage::ZSlots` in
`stage_tables.hpp`, a strict Clenshaw pass per position), least recently used first so
that a step's end is not evaluated again as the next step's anchor; no position crosses
the seam. The stage weights select the slots: `ΔΦ` is `e_1 - e_0`, a value
`e_1`, so every consumer of the terms -- the Runge-Kutta stages, the low-storage flows,
the resident Adams phase and the noise -- runs unchanged, and an increment is one
rounded subtraction of two values, as on the host. The phase sums skip a zero weight,
which is exact for finite terms. A compensated Adams march reads `D` from the derivative
table into one more slot (`table_rate`). `Phi` and the prefactor are independent: either
may be a table beside the other's expansion. A device build refuses the table by name
through `translate.stage.require_device_ready`, which gives its size.

**Who evaluates the stage scalars and the Adams basis.** Two small host computations sit
in shared code on every backend's path: the scalar tables' Clenshaw rows at a step's
positions (`translate.stage.anchor`, `scalars` and `scalars_at`, through
`PiecewiseChebyshev.at_positions`, and an expansion's rate rows, `translate.linop.phi_rate`
and `rate_weights`) and the Lagrange basis of an Adams formula on its actual nodes
(`stepper.multistep.integrated_weights` and `lagrange_coefficients`). The shared code
takes the implementation from the backend that runs the stage, never from a
process-wide switch or from what is installed (SEP 29 section 6.6, R16): a
`solprop._helpers.Helpers` record of the two operations. `numpy_ref`'s Adams engine
and tables pass `PLAIN`, the uncompiled Python forms, so the oracle never runs the
compiled code it checks; `native` sets the class attribute `helpers` (kernel schema 34)
to its own `NATIVE`, the C++ transcription of the Chebyshev rows
(`native/include/solprop_native/march/chebyshev.hpp`), which its adapter still evaluates for
the stage scalars at a plane. Both perform the same operations in the same order under
strict arithmetic, so the rows a table keeps for its last positions are shared whichever
filled them. `NATIVE` names no Adams basis: the compiled Adams march forms its basis and
a trial's coefficient tables in C++ (`basis_rows` and `trial_tables` in
`lagrange_basis.hpp`), and their bindings are private test entry points in
`_core._testing`, which `tests/test_helpers.py` holds to the plain forms. Translation runs
before any backend exists and needs nothing compiled:
`clenshaw` and `PiecewiseChebyshev.__call__` without a record are NumPy's, and the shared
functions' defaults are `PLAIN`. A z table's state-sized evaluation
(`delta_phi`, and the rate of `phi_rate` on a z table) is not a stage scalar and stays on
that shared pass on `numpy_ref`; the native CPU build has
its own kernel (point 2). `tests/backends/test_helper_ownership.py` runs each march on
both backends in one process, with every other implementation made to raise after
translation, and a native z-table run of each march with the plain forms
forbidden.

**3. One shape, two implementations: the marches.** Every reference run is its session's,
`HostSession` (`backends/numpy_ref/session.py`), which drives the run's march directly; every
native run is its native session's (`solprop_native.session`, over `session.cpp`), whose
compiled marches advance to an event from one policy record and hand back the events
(SEP 47). Each reference march keeps its position, proposal, replay cursor and accepted
norms in its own `MarchState` (`backends/numpy_ref/marches/host.py`), asks the session only through
the narrow `MarchHost`, and hands every state-sized operation to an engine of
`solprop.backends.engines` over the reference's workspace, `NumpyWorkspace`
(`backends/numpy_ref/workspace.py`), which holds the state and does every state-sized
operation (SEP 52 §5.1). The backend builds a fresh march and engines for each run
(`NumpyRefBackend.method`), so a reused backend repeats a fresh backend's run:

| Loop | Steps | Where its state-sized work runs |
|---|---|---|
| `RungeKuttaMarch.march_to`, in `backends/numpy_ref/marches/runge_kutta.py` | adaptive Runge-Kutta | a `RungeKuttaEngine`: `NumpyRungeKutta` (`backends/numpy_ref/engines.py`) |
| `RungeKuttaMarch.replay_to` | Runge-Kutta on a fixed schedule | the same engine |
| `HostAdamsMarch.march_to`, in `backends/numpy_ref/marches/adams.py` | adaptive Adams | an `AdamsEngine`: `HostHistory` |
| `HostAdamsMarch._replay_to` | Adams on a fixed schedule | the same engine |
| `HostLowStorageMarch.replay_to`, in `backends/numpy_ref/marches/low_storage.py` | low-storage, always on a schedule | a `RungeKuttaEngine` with a destructive trial: `NumpyLowStorage` |
| the native session's Adams march, `native/src/march/adams_march.cpp` | Adams, adaptive and replayed, compiled (ADR-060) | the resident engine (`engines::ResidentEngine`, a `march::Engine`), the march's state from the run record (`_NativeAdamsMarch.start_state`) |
| the native session's Runge-Kutta march, `native/src/march/rk_march.cpp` | Runge-Kutta, adaptive and replayed, compiled (ADR-069, [SEP 45](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0045-native-rk-march.md)) | the staged trial and native norm |
| the native session's low-storage replay | low-storage, always on a schedule | one in-place native step a schedule step |

The reference's Runge-Kutta march is the reference for the compiled Runge-Kutta march,
which holds to it through kernel contract §12 (ADR-069), and for the march's bookkeeping.
`HostAdamsMarch` is the reference for the compiled Adams march, which holds to it through
kernel contract §11 (ADR-060). The decision-trace tests drive each reference march over a
scripted engine and a stub session that applies the session's rules
(`numpy_ref.session.step_cap`, `numpy_ref.session.natural_stop`), and each compiled march a call at
a time over the same stub (`tests/backends/native_trace_marches.py`), and hold the two to
the same decisions on the same readings. A new compiled loop needs a
contract that specifies it in full and a reference to compare it with.

What the reference's marches share around a step is the session's, transcribing
`session.cpp`'s order: the planes, step planes and natural stops, the bounded yields and
the snapshot latch's halts, the history (`record`), the committed step's work
(`_account_step`: the boundary monitor's check, the transverse edge's read and **the
statistics channel between planes**), the dense hold and observation of a plane a step
crossed, the snapshot rows, the load with its noise, the events and **the progress
listener**. A march reaches them through `MarchHost` (`collar_quiet`, `poll_stop`, `cap`,
`record`, `absorb`, `stepped`, `natural_stop`), which `HostSession` implements. The dense
observation is the backend's dense output (`numpy_ref/dense.py`: DOPRI5's continuous
extension, or the Adams interpolant at the weights of the march's record of its last
step, `AcceptedStep`, with its trial's carrier rotations applied to the samples, as
native's `dense.cpp` does); the session holds the committed state aside while a plane is
observed and restores it before the march goes on. The snapshot's rows are the Adams
history's `AdamsRows`, which the session exports and installs. The session's `record`
scores the workspace's quadrature alarm at each accepted step and reports it once per
plane, as native reads `quadrature_peak`.

The session's attempt listener is the observer the loop calls. `HostSession` calls it from
`record`, which every attempted step passes through, so a host backend gets the per-step channel for nothing; a backend whose
loop runs on a **device** -- where a per-step host callback would mean a synchronisation per
step -- is allowed to call `step` once per plane instead, with the plane's own totals. That
is the only place a backend may differ in what it reports. What it may never do is let the
reporter change anything: the calls are observers made after the step is decided, and a run
with a reporter is the run without one, to the rounding bound of any repeat of the same run
(`tests/backends/test_driver.py`); the reporter's calls are exact no-ops on the state.

**The statistics channel between planes** is the second thing the loop owns and a backend
does not. After every `period`-th accepted step the session evaluates the workspace's own
`stats` with the periodic subset promoted to `names`, and appends one row — the position, the index
of the accepted step in this plane's history, and one small array per statistic — to a
buffer that each event drains into its chunk's `step_stats`. Two rules make it sound:

- **The call site is the march's `MarchHost.stepped`, after the engine's accept and
  after `z` advances**, not at the attempt's record. The two marches are not symmetric there:
  an adaptive march records an attempt *before* it accepts and advances `z`, a replay
  after both, so a
  hook would read the previous accepted step on an adaptive run and the current one on a
  replayed one — and a replayed schedule is exactly what a cost measurement uses, so the
  wrong version measures clean and records a curve shifted by one step.
- **One implementation of every statistic.** The row goes through the same `stats` a save
  plane does, so a row landing on a plane is what the plane records, to the statistic's
rounding bound (the same implementation on the same state; a threaded reduction need not
repeat its last bit). Luna carries a
  host and a device implementation of nearly every statistic and lets them drift.

**The buffer** grows by doubling from `INITIAL_STEP_STATS_CAPACITY` and is reset per plane
**without releasing what it holds**, so the capacity a plane needed is the capacity the next
plane starts with — a measured estimate of a plane's step count rather than a predicted one,
and after the first plane a run allocates nothing per step. **On a device** the rows are the
same host buffer: the reductions run on the device, to the bound of rule 1 above, and
each row returns one packed scalar transfer. A backend that
cannot evaluate one of the subset's statistics between planes refuses the spec by name, as it
refuses a plane statistic it cannot form.

**What a backend may do to make it cheap** is read what the accepted step already computed
rather than computing it again — but only where the state it describes is provably the state
the run adopted. `native` does this for the plasma pair: §3.1a has the measurement and the
predicate.

**The boundary monitor's reading** is the third thing the loop calls at the same point, and
the backend reduces it (SEP 21, ADR-057). At a check the session asks the workspace
(`HostSession._energies`) for five numbers, the state's energy and its four weighted
energies (`solprop.monitor.BoundaryEnergies`), and the backend forms them where its state
lives: `native` in its memory space through its statistics buffers (CPU and device builds
alike). Only the five cross to the host; `numpy_ref`'s host reduction
(`NumpyWorkspace.reading`, over `BoundaryMonitor.energies`) is the reference.
`_bind_monitor` binds the run's monitor to the workspace when it is attached, and `None`
when a state is loaded, either emptying the split accumulator. Under the `split_step`
scheme each accepted step's finish (`NumpyWorkspace.finish`, and the native engine's own
finish, on every march) takes, from the masked field **before** the split, what the split
takes of the power it finds, `P (1 − e^{−αh})`, and the energy and the guards' and
collar's energies of that power halfway through the factor, `P e^{−αh/2}`, and returns
them in the step's `AcceptRecord` (SEP 52 §5.2). The session adds the removal to an
accumulator the next reading drains (`HostSession.absorb`), so the removal is exact on unchecked
steps too, and keeps the latest step's energies, which the reading returns beside the
five (`BoundaryEnergies.found`, kernel schema 43) and the monitor judges the occupancies
on. The split collar's crossing limit
reads the state's energy per walk-off bucket at each check, in the same reduction style: one
histogram per thread and no atomics, which is why its bucket count has a compiled limit. The
input-noise floor is read on the host, once, at the launch.

**Export into a destination** ([SEP 47](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0047-run-ownership.md) §5.4) is how a
session's field reaches the output. A session's `export(ticket, recipe, out=None)` fills a
host destination with the pending observation's field converted by an `ExportRecipe`
(`backends/export.py`): the true-power weight's square root on a modal route (a spatial
route's field measure is already the stored quantity), then `(-1)^k conj(.)` into the optics
convention. The output layer owns that definition (ADR-017); the sessions only evaluate it,
the reference by `apply_recipe` and `NativeSession` in one fused native pass whose complex
products keep NumPy's zero terms, so every route's stored bits are those of the two-step
`power_amplitude` then `spectrum_to_optics` path, signed zeros included. `apply_recipe`
writes each step straight into the destination (no copy first) and converts a large field's
rows in threads, as `stored_spectrum` does. A destination is validated by one rule,
`destination_refusal`, which names what is wrong: the shape, the dtype, the layout (one whose
elements overlap one another is not contiguous) or a read-only array.

The session loop (`driver/session_loop.py`, `_Exports`) asks for one export per pending ticket
and shares it among the plane's consumers. A plane store that `takes_exports` gives the
export its own room with `field_destination`: `MemoryOutput` the block row the plane will
occupy, allocated with the reserved planes, so a kept field is written once, where it is
kept; `HDF5Output` none, so the session allocates a new array, which h5py writes into the
plane's chunk as it is. `save_exported` then stores the plane, which carries no field of
its own (its noise phase rides beside the field in a `StoredField`; a session's
`noise_phase(ticket)` forms it at the pending plane, from the problem's scalar tables on the
host, or, when `Phi` took the z table, from the table's slot at the plane, which
`NativeSession` reads through the native session under its lock, as the backend reads it
from its state). A plane observer reads
the stored field with no fetch, and a terminal checkpoint at the same plane takes the
internal convention from it by the exact inverse (`spectrum_to_internal`, the store's own
reader), with no second export or amplitude conversion. An output that is not a plane
store, or a store subclass that overrides `save`, is handed the consumer field
(`ExportRecipe(power=True, optics=False)`) on the plane, as before. A field-free plane
exports nothing. The room is never recycled: no other plane is given it and nothing writes
to it once the plane is stored, and an array a consumer retains is never written again.

A device session (SEP 47 phase 4) fills the same host destination: the field crosses into
`out` once and the recipe converts it there. The interface is the CPU build's, and no device
array crosses it.

## 2. `numpy_ref`: the oracle

Plain NumPy and `scipy.fft`, one function per pass, no fusion, no threading beyond what
`scipy.fft` does with `workers=1`, and in-place updates only where the algorithm is defined
by them: the low-storage engine's registers and the Adams history's transport
(`AdamsKernels.transport`), which multiplies the stored rows in place. It exists to be read and to be right:
every step of the anatomy in [architecture.md §8](architecture.md) is a named function with a
docstring stating the formula. It is slow (tens of separate array operations per stage) and
that is acceptable; it is the reference against which every other backend is validated, and
the supported executor of any feature `native` does not run yet, of which there is none
since the TDSE response joined the native CPU build (SEP 49, ADR-078;
[the list](../guide/performance/backends.md#features-that-run-on-the-reference-backend)),
apart from part of the χ⁽²⁾ crystal route of SEP 8: the
native CPU build runs a crystal run on a field grid under the Runge–Kutta and
low-storage marches and a controller with or without weights, with every statistic of
the route and a mask-share warning level, and resumes it with its absorbed-energy
account, and a CUDA device build runs the same; an envelope grid runs on `numpy_ref`
alone, and a HIP build refuses the route (§9).
A new feature joins the list only as an accepted exception (§10).

**The fused-pass route.** `backends/numpy_ref/passes/` holds one pure
function per numbered line of [architecture.md §8](architecture.md) — `stage_input`,
`to_time`, `synthesise`, `nonlinear_sources`, `project`, `to_frequency`,
`stage_output`, `accumulate` — in four modules: `transforms.py` (the transforms and the
two GEMMs), `responses.py` (the response pass and its Kerr, dispersive Kerr and Raman
stages, with `raman_spectrum` beside them), `plasma.py` (`ionisation_rate`,
`plasma_scan` and the plasma currents, cycle-averaged on an envelope grid) and
`stepping.py` (the step around the stage). Field plasma returns ungated current
separately; `held_plasma_spectrum` assembles its two products with the analytic collar
derivative ([SEP 27](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0027-held-plasma-current.md)), while the
physical-polarisation helpers retain their independent oracle role. The transform and
response passes serve every march, the interaction-picture trial and the Adams,
exponential and low-storage engines alike. The backend also owns the once-per-step
`error_norm`, `accept_step`, `apply_hard_mask` and `apply_temporal_rate`; the workspace
(`workspace.py`) runs the passes on each route through its stage source (`source.py`)
and forms the backend-owned statistics (`statistics.py`), and the engines are
`engines.py`'s and `multistep.py`'s. It propagates a
problem on either grid — mode-averaged or multimode on the fixed
transverse quadrature, scalar or vector-isotropic, or a spatial geometry (radial,
Cartesian, planar) — with the Kerr term, the delayed Raman term and the plasma,
using every march — IP-DOPRI5, the low-storage RK4 and both Adams formulations — with
the cumulative operator, the lagged PI controller in both its weak
and weighted norms, landing on save planes and hard kinks, the modified shot-noise field
added in ω, the hard band mask and both of ADR-025's temporal-absorber schemes. Every stage
is evaluated: the tableau's first-same-as-last property would save one evaluation in seven,
at the cost of rebasing the recycled stage by `exp(ΔΦ)` and of invalidating it whenever the
absorber changes the state, and the oracle takes correctness over the saving.

**The general modal route.** A problem carrying `transform.modal_tables` does not go
through the fused pass at all: it goes through `backends/numpy_ref/general_modal.py`,
which synthesises a three-component analytic field at the guide's own quadrature nodes in
the *frequency* domain — a general guide's profile is complex and frequency dependent, so
a real static matrix in the time domain cannot carry it — evaluates the material's own
response there and projects the real polarisation back with the record's reciprocal map,
chunked over nodes by a ledger of its own. On an envelope grid the state is already the
analytic signal's spectrum about the carrier: the synthesised spectrum is placed at the
envelope's two FFT-order runs without doubling, the analytic cubic (the only form there)
is evaluated on the complex envelope, whose carrier cancels from it, and the complex
polarisation is transformed forward without its real part; a delayed term's drive
`Re(E_k E_l*)/2` is the same, multiplied by the complex envelope. It is admitted in
exactly one combination — a field grid or an envelope grid with the analytic cubic, a
certified identity `linear.modal_metric` or the dense metric of a declared
unitary change of basis, the tables' own execution maps (at one interval of degree zero
for a constant guide; any sections and degree for a moving one, below), `n_pol = 1`, the
constant unit `power_weight` and each region's declared responses — the instantaneous
cubic in either form, and a delayed silica tensor Raman term beside it — over the
components the tables carry, three whenever a delayed term is declared. Every other combination is refused by name once, in the
problem's own validation (`translate/admission.py`, `check_general_route`), which both
backends run before they allocate; the per-node tensor, the form and the delayed maps are
`translate/general.py`'s (`node_kerr_tensor`, `node_kerr_form`, `node_delayed_maps`) and
the node chunk `backends/node_chunk.py`'s (`general_planned_chunk`), shared with `native`. The
real cubic is evaluated by its **symmetric contraction**, `symmetric_cubic`: the tensor
summed once per node and evaluation over the orderings of each monomial
`(E_j E_k) E_l`, `j <= k <= l`, and ten monomials a sample in place of the dense 81
products — exact for any tensor, and the order `native` reproduces
(algorithms.md §7). A
guide whose regions are all linear short-circuits the pass exactly as the fused path
short-circuits a problem whose `response_order` is the accumulation alone. Everything
after the projection is shared with the fused path: the prefactor, the spectral collar,
the in-stage absorber and the return to the interaction picture.

**The coupled flow.** `numpy_ref` executes `linear.coupled_flow` from three producers:
the coherent wall block of a capillary (scalar, one `HE_1m` family, or vector, the two
radial families of one azimuthal order), the declared unitary basis of a *split* block on
the general modal route, and the connection of a moving solid guide. All take the same path
through this backend. Each section's method is one of two:

- **`"constant_schur"`.** The leaf's frozen generator is decomposed once per section,
  in the backend's constructor, by the factors both backends read
  (`translate/coupled.py`, `coupled_flow_factors`), and the backend applies a Schur matrix-function action over the
  channel axis inside the Runge-Kutta trial (`NumpyRungeKutta.trial`), taking the inverse the interaction picture needs as
  the matrix function of the negated exponent rather than as a solve and measuring
  `norm(U) norm(U^-1)` of the whole step against the leaf's declared bound. The Schur
  factors never cross the seam. The vector wall block is the same section with a
  different dense generator; it carries no factored wall pair, which the backend admits
  as optional.
- **`"frozen_residual"`**, for a guide that varies along z. Each section carries the
  generator as Chebyshev coefficients, the block frozen inside the exponential is that
  expansion at the section's midpoint, and everything else — the generator's variation
  inside the section and the taper connection — is an **explicit residual** added to the
  same lab-frame source the material response is evaluated in, before the interaction
  picture's own factors carry it back. The residual is evaluated from the stage bundle's
  `flow_section` and `flow_weights` rows, and applied only on the bins the error norm
  scores (`grids.inband_mask`); the frozen flow alone carries the spectral collar.

The route needs the cumulative `Phi` beside the flow to be a multiple of the identity,
because the two factors are applied as a product, and it checks that; a frozen-residual
flow needs `Phi` only to be a **weighted sum of fixed terms**, and a problem whose
`Phi` took the z table is refused by name. FSAL is absent there as it is everywhere in this
backend.

**Moving maps.** A moving solid guide's synthesis and projection are one Chebyshev
expansion per section of the guide's path, and `numpy_ref` evaluates `S(z1)` and `Q(z1)`
at every stage as the weighted sum of their coefficients over the stage bundle's
`transform_weights`, in the seam's own evaluation form, before the source pass runs on
them (`GeneralMaps.at`). It admits them only beside a `"frozen_residual"` flow carrying the
connection on every section; moving maps with no flow beside them are refused by name.

**The crystal route** ([SEP 8](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0008-quadratic-crystal-optics.md) §6.4 to §6.8).
A problem whose route carries `CrystalTables` (`translate.routes.crystal_tables_of`)
goes through `CrystalPass` (`backends/numpy_ref/crystal_pass.py`), built once per run
by the workspace. Its check comes first in `StageSource.evaluate`: a crystal problem
has a single response stage, which the other paths read as "no nonlinearity". The
pass owns no physics; the field map, the mask, the laboratory tensor and the prefactor
are the route's.

- *One evaluation.* It synthesises the laboratory spectrum one component at a time into
  a component-major scratch, `(3, n_modes, n_omega)` complex, 48 B per (column, bin);
  takes each component to the laboratory nodes with an in-place `ifft2` (none on the
  plane wave, which has no transverse transform); per chunk of nodes takes the three
  components to the fine time grid with the pad scale, contracts the tensor with
  `nonlinear.quadratic.contract_quadratic`, adds the Kerr term
  `eps0 chi3 (E.E) E` with `contract_cubic` in place when the tables' `chi3` is not
  zero, and applies `t_window_fine`; returns them
  cropped into the scratch; runs the forward `fft2` in place; projects onto the branches
  with the transpose of the same field map; and forms the output with `stage_output`
  and the compiled prefactor. Per node of a chunk it holds 12 `n_to` reals (the field,
  the six products and the polarisation; 12.0 to 12.6 measured), and never a fine-grid
  volume; `evaluate` peaks at 96 B per (column, bin).
- *On an envelope grid* (SEP 8 §4.9). The grid kind selects the temporal transforms
  (complex, the whole spectrum in FFT order) and the cores:
  `contract_quadratic_envelope` and `contract_cubic_envelope` take the envelope `A` of
  `E = Re(A c)` and the tables' carrier `c = exp(+i omega0 t)` on the fine time axis
  (`tables.carrier`, `None` on a field grid), and return twice the polarisation's
  envelope less a group that lies wholly below zero frequency. The quadratic core keeps
  the sum and the difference terms, `(1/2) Q(A, A) c + Q_s(A, A*) c*`; the cubic core
  the self and cross terms, the third harmonic `(A.A) A c^2 / 4` and the doubly
  conjugated group `conj(G) c*^2 / 4`, `G = (A.A) A* + 2 (A.A*) A`, the last two only
  when `tables.kerr_harmonics` is true. What the cores leave at and below zero
  frequency is removed by the projection, the field map being zero outside the active
  band. The carrier is built from integers, `(-1)^m exp(2 pi i ((m n) mod n_to) / n_to)`
  for the lattice bin `m`, so its phase at the window's wrap is exact. Per node of a
  chunk every fine signal is complex: 31.0 to 34.4 `n_to` reals measured, bounded by
  36 (`crystal_node_bytes(n_to, "envelope")`, 288 `n_to` B).
- *Node chunk.* The temporal transforms (`scipy.fft`) take batched rows in pairs and an
  odd row by another path, so a result depends on the node chunk at rounding level:
  equal chunks give identical bits, different chunks (as after a resume under another
  memory budget) agree within a transform pair's rounding bound, not bit for bit.
- *The mask `M`.* `tables.admitted`, applied by `passes.stepping.apply_sample_mask`
  wherever the other routes apply the active band: at load, after every accepted step
  (`finish`) and on every branch of `_split`, all through `NumpyWorkspace._crystal_mask`,
  and on the in-stage absorber term. Content off `M` is therefore exactly zero throughout
  a run; the operator's cap off `M` is never exercised.
- *Absorbers act on the branch amplitudes.* The node collar (`geometry.absorber_rate`,
  a power rate per laboratory node) is an in-stage term under both schemes:
  `ifft2`, `-alpha/2` per node, `fft2`, `M`. It acts on each branch amplitude at each
  node and is not a local absorber of the laboratory field. The temporal collar is
  in-stage under `"nonlinear"` (`CrystalPass.absorber_term`) and on the coarse grid once
  per accepted step under `"split_step"` (`_split`, whose plane-wave case is the modal
  branch followed by `M`). In-stage it is applied per laboratory node, never per stored
  column, even without a node collar: a node's one-sided spectrum is that of a real
  signal, whereas a column's, completed as if it were real, would pair `omega` at `q`
  with `-omega` at `q` instead of at `-q` (SEP 8's Phase 1 report records the departure
  from §6.5 item 3's "per transverse column"). On an envelope grid the temporal rate
  multiplies each branch's envelope on the fine time grid, `M (-alpha_t(t)/2) A`, the
  form §6.5 states. The real field's term would also hold
  `-alpha_t(t) conj(A) conj(c)^2 / 2`, the rate's content near `2 omega0` coupling the
  field's negative frequencies into the band, which this form leaves out; both are
  passive. With the default absorber the part left out is 7e-6 to 3.3e-3 of the term,
  and it limits parity with a field grid's twin once light reaches the collar (SEP 8
  Part II, *Envelope grids*). The split scheme's factor `exp(-alpha dz / 2)` is applied
  on each grid's coarse samples (`passes.stepping`), which a field grid and its envelope
  twin sample differently: 9.9e-6 and 3.5e-6 against a fine-grid product in the case
  measured, so the two schemes' twins are not compared at rounding.
- *Integrators.* The Runge–Kutta tableaux run with `propagator_mode="auto"` resolved to
  `recompute`; `LowStorageRungeKutta` resolves `auto` to `tabulate`, its one held
  volume of `exp(h D / 2)`, as on every constant operator (a departure from SEP 8 §6.4
  item 3 and C4 that the Phase 1 report records). `Multistep` is refused by name.
- *Boundary monitor.* The monitor reads the branch amplitudes' cycle-averaged power,
  `(1/2) sum_c w_c sum_j |z_jc(t)|^2` with `z` the per-column analytic signal and `w`
  the column weight (`crystal_monitor_power`, `crystal_boundary_energies` and
  `crystal_split_sums` in `backends/crystal_statistics.py`, called by the workspace on
  this route only). A column's real signal would pair `omega` at `q` with `-omega` at
  `q`, so its instantaneous power moves with the beam's transverse position; the
  cycle-averaged one does not. Only a monitor built with `columns=tables.column_weight`
  and no transverse edge is admitted (`crystal_monitor_refusal`), checked in
  `HostPrepared` and in `NumpyWorkspace.bind_monitor`, so a directly built session
  cannot bypass it; a transverse edge is refused by name. The driver builds no monitor
  for a run on an envelope grid, and refuses a boundary check other than the default
  there.
- *Statistics and export.* `ReferenceStatistics.collect` hands a crystal problem to
  `collect_crystal` (`backends/crystal_statistics.py`), which forms every statistic SEP
  8 §6.5 admits and refuses the rest by name (on an envelope grid, the eleven of
  `stats.catalogue.CRYSTAL_ENVELOPE_REFUSED`, by `crystal_refusal(names, kind,
  grid_kind)`): whole-plane sums of `|a_j|^2`, the
  time-domain flux of the laboratory fields synthesised per column from `F_E` and the
  magnetic map `F_H` (`solprop.crystal.magnetic_map`, never tabulated), and the
  real-space statistics through the free route's reductions. The level of the
  mask-share warning is bound to the workspace before any statistic is collected
  (`bind_crystal_statistics`); it has no default. The workspace keeps the
  `absorbed_energy` account only for a run that asks for it. A run's planes export
  with no power conversion (factor 1, and the usual `(-1)^k conj` under
  `optics=True`).
- *Diagnostic and energy.* `CrystalPass.mask_shares(lab)` returns a `MaskShares`, four
  sums of the windowed polarisation's spectral energy: below the active band, above it,
  in band off `M`, on `M`, in (C/m²)² times the transverse measure, meant as ratios. It
  runs on request, outside any stage, and is not in the ledger. On an envelope grid it
  sorts the fine bins by absolute frequency, `nu = mu + j` lattice steps, with the
  weights 1/2 above zero, 1/4 at zero and 0 below, which give the field grid's
  one-sided sums; where the Kerr term's carrier groups are skipped, its share above the
  band lacks the third harmonic (0.101 of the total on a field grid against 6e-4 on its
  envelope twin, a 700 to 900 nm pair), while the in-band sums are unaffected. It holds the scratch
  and the larger of the source pass's node buffers and about 200 KiB of the einsum's
  cast buffers. `MaskShares`, `crystal_energy` and `off_mask_energy` live in
  `backends/crystal_statistics.py`, which imports no backend, and are re-exported by
  `crystal_pass.py`: `crystal_energy` gives a state's equal-flux energy and
  `off_mask_energy` the part `M` would remove (J, J/m or J/m², with
  `fourier.energy_weights(..., kind="field")`).

The memory ledger's crystal rows are in §8.

The anatomy of one stage — the node chunks, mode-averaged propagation as the one-node
case (ADR-010), the transverse components, the dual synthesis–projection pair, the fused
response pass and the quadrature alarm — is [stepper.md §1](stepper.md#one-step-pass-by-pass).
What this backend adds to it: the Raman convolution keeps one real history per scalar or
isotropic-only vector node, or three histories for a rank-two vector response, and forms
the spectra with `raman_spectrum` or `tensor_raman_spectrum`; it memoises them on the
**decay rates** on the one-component path. Multiple Raman components
share the selected histories: their spectra are weighted by their own amplitude
densities before summation, and the cache key contains
every amplitude density and every decay rate. The default mixture linewidth uses total
density, an explicit approximation. `eps0` is read here, by that pass alone: the
response writes it outside the convolution integral, so folding it into a contract row would
change the row's stated units.

It consumes the contract only through `linop.delta_phi`, `linop.unitary_phase`,
`responses.prefactor_at` and the scalar tables `responses.density`,
`transform.taper_scale`, `transform.aeff`, the plasma group's `preionisation` and the Raman
decay rates, so a change of the operator's representation cannot reach it. It refuses, by
name and with `BackendError`, only a route variant it does not know, what an Adams march
does not step (`_refuse_unsupported`, `refuse_adams`) and a multistep integrator on the
crystal route. The problem's own validation refuses
the rest with `TranslationError` before any backend sees it: scalar-only Raman on a
two-component problem (`PropagationProblem._check_raman`), and a transform and a state that
would both carry the transverse components.

Measured on the verification ladder: P0 exact to 4.8e-16 for a constant operator and
6.4e-16 for a z-varying one and independent of the step count; P1 order 5.10 and 5.82 over
three levels with the N = 3 recurrence at 1.7e-10 and its phase −π/4; P2 (independent
z-varying loss and dispersion, with and without a step in α) to 1.0e-13. A single step
matches a DOP853 reference at observed local orders 6.8 and 6.4, and self-phase modulation
is reproduced on the field and envelope grids to 7e-13 of the peak nonlinear phase. On the
multimode pipeline: a one-mode multimode run reproduces the mode-averaged one to 1.3e-16
(and to 1.1e-11 on a rule of nine nodes, which is the rule's own error), a chunk of one
agrees with all the nodes to 1.8e-15, a lossless two-mode run through the whole pipeline
conserves energy to 4.4e-16, the vector parity holds to 5.1e-16 at four angles, and the
plasma passes reproduce
`nonlinear.responses.PlasmaResponse.evaluate` **to rounding** — on its three analytic cases
and on one stage of an ionising gradient capillary composed by hand.

On the Raman convolution: `raman_polarisation` reproduces
the scalar `nonlinear.raman.RamanResponse.evaluate` **to rounding** given the same kernel, on both grids
for N₂, H₂ and silica with `thg` on and off, and a chunk of nodes agrees with the nodes one
at a time; `raman_spectrum` agrees with `translate.raman.RamanKernels.spectrum` to rounding at
three densities including zero, where H₂'s Dicke term diverges and the cap binds; one stage
of a hydrogen gradient capillary matches the two responses composed by hand to 3.4e-16, the
slack being the Kerr coefficient's own grouping; the small-signal gain of nitrogen's
vibrational line matches `-Im H(Ω)` to 0.4 % on a 140 ps window and 1.6 % on 70 ps, and
that kernel matches the line's Lorentzian to 1e-5; the soliton self-frequency shift matches
Gordon's rate to 2.4 % at T₀ = 800 fs; and the photon number of a lossless GNLSE run with
the shock term and Raman on is conserved exactly while the energy falls by 7.2e-6.

**Selection.** `backends/registry.py`: `available()` detects with
`importlib.util.find_spec` and never caches; `select(name, problem, request, *, grid,
modes, profiles, tdse_binding, options)` builds one, for the problem and the request it is run with: the
request's method, error control, itinerary and planes are lowered once, here (the native
session lowers its statistics as it starts, from profile tables cached per problem), and
a run's session serves that request adapted to one run (`RunRequest.for_run`); a
preparation refuses any other request by name (`session.foreign_request`). A run
starts through the backend's own preparation shape (SEP 47 §5.2):
`backend.prepare(problem, request)` returns a `PreparedExecution` whose
`start(start, *, listener, started, stop, owns)` opens the backend's session, and
`backends.sessions.start_session` does nothing else, so a backend chooses its session
without the run layer naming it. The reference's (`backends.numpy_ref.session.HostPrepared`)
opens `HostSession`, which composes its own parts (`backends.numpy_ref.session_parts`:
the lifecycle ledger, attempt counter, yield check, snapshot latch and shared
observation) with the preparation refusals both backends make
(`backends.session.check_preparation`), and imports nothing of the native backend's; the
native backend's (`solprop_native.session.NativePrepared`) opens `NativeSession`, the only
native executor since SEP 47 phase 5, which refuses by name what it does not run, and
refuses a `NativeBackend` subclass, whose overrides it would not call. Statistics the problem does not
carry are refused by name before any session starts, on every executor, rather than left to the
first plane (`backends.session.statistics_unavailable`, read by every preparation and by the run
layer): a modal statistic of a spatial route, a spatial one of a modal
route, the plasma integration diagnostics without the field-grid plasma column and the electron
density or peak ionisation rate without a compiled plasma response (a `BackendError` at every door).
`zdw` is read natively from a table of each mode's root along z, lowered once at preparation
(`_statistics._zdw_tables`): a z-independent mode's table holds its one root, the reference's at
every plane to the bit; any other mode's root is tabulated over the propagation's span with the
problem's table edges as knots, within a capped fit (`_ZDW_FIT`: each sample is a root search of
about 0.2 s), and held to `ZDW_TOLERANCE` (1e-6 of the wavelength, a picometre at a micrometre,
measured on a check set against the root search itself and recorded under `statistics_tables`), or
refused by name, as is a mode whose band holds a root over part of the run only. Not rounding level,
because the reference is not: its root scatters by a few times 1e-8 between neighbouring positions
on a gas capillary (`beta_2` is a finite difference), and a pressure gradient over a decade is
resolved to about 5e-7 within the fit's budget. Where the session's request fixes every position the statistic is taken at -- its start and save planes, with no step or interpolated plane -- and there are no more than `_ZDW_PLANE_LIMIT` (34), a z-varying mode's root is instead searched once at exactly those positions before the run and held in a table constant about each (`source: "save planes"`, error zero): the reference's own roots, at planes times modes searches. Native refuses by name, before anything is allocated, the metric
statistics of a general modal basis whose metric varies inside an interval
(`_statistics.metric_refusal`): the plan's metric root is exact only on a metric constant on each
interval. The four on-axis plasma statistics are the plan's too: the axis row the mode profiles
synthesise on the axis (`populations.axis_row_matrix`, the taper and the pad scale in it) is formed
from the modal state on the fine grid and scanned natively in the first node's buffer by the node
scan's own pass, its tables, preionisation and running-integral rule, or a Radau rule's axis node is
read when the evaluation scans the nodes anyway (`populations.axis_node`; never on a transform that
drops a component the modes have on the axis, whose node scan lacks that row); the species reduction is finished natively. A
one-component scan of a field grid reads both rows' magnitude, `hypot(E_x, E_y)`; an envelope's scan
reads the polarisation ellipse, so on a one-component transform whose modes have a y field on the
axis the two rows go to a row of their own, which the envelope scan reads as a node of two components
(`numpy_ref.passes.plasma.envelope_populations` on the host's row). The native row
agrees with the host's scan to the node scans' parity tolerance (`1e-10`), and is the same bits where
both read a Radau rule's axis node. Three keyword arguments of `select` (`grid`, `modes`, `profiles`) are what the statistics need and the kernel contract does not carry; the other two are a TDSE run's binding (`tdse_binding`) and the execution options (`options`).

**Spatial statistics measure the medium's flux** ([SEP 34](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0034-medium-flux.md)).
The shared spatial statistics, `backends.spatial.collect_spatial`, read the plane's
coefficients through `problem.route.flux.at(z)` (the spatial route's plane measure) (kernel schema 35): energy and the far-field
spectra weight each column and bin by the real admittance `c Re k_z/omega` of that root,
and fluence, intensities and the on-axis spectrum synthesise the closure `G` from the
complex admittance before forming `Re(E conj(G))/2`, signed and not clipped. The widths
refuse a fluence negative beyond its rounding budget. The helper
`backends.spatial.collar_field_fraction` stays an electric-field-norm share and is named
as one; its end-of-plane log is retired, and the boundary monitor's transverse edge
(SEP 40) judges the boundary instead. A backend whose own statistics do not apply this measure refuses the problem.

**The transverse edge is read where the state lives** ([SEP 40](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0040-transverse-absorbing-boundaries.md), [SEP 44](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0044-native-edge-read.md)).
Every backend reads the edge at the edge's reads, at saved planes, and with a requested
collar at every committed step; the reference's session hands the monitor's `TransverseEdge`
an `_EdgeReading` from `NumpyWorkspace.edge_reading`. The reading is numbers and never the field: region sums, each
column's energy and any collar's strip and current. The default forms them with `_HostEdgeReduction` on a host copy,
the reference, which `numpy_ref` uses. `native` forms them on its own state against
the edge's tables (`_EdgeTables`, four regions' weights on the nodes, packed once when the run
starts), and its session judges them natively (below), and a
field-free run crosses no state (`tests/backends/test_native_edge_reading.py`). A requested collar's lines are described
once, as `_edge_lines`, for both reductions (`tests/backends/test_native_edge_collar.py`): native takes each strip's padded
transform in batches of planes under `_STRIP_BATCH_BYTES`, on buffers listed in the `transverse_edge` ledger row, and the
current from the onset's three nodes, rectified per row, all on one load of the transverse scratch. Under the reference's
session the current is accumulated in Python (under the native session, below, nothing is). Everything else, the weights, the spacing, the ledgers and the judgement, is one
code on every backend. The read spacing is a ceiling on the step, and
a step is not made to land on a read: the edge is read at the last committed position
from which the next step, a replay's scheduled one or else the controller's proposal, would
carry past the next read (`TransverseEdge.due`), so
reads stay at most a spacing apart without shortening the steps between them (landing on
each read cost 10-35 % more steps on the suite's line and planar cases). `numpy_ref`
keeps its state on the host and steps from there, under the session's ceiling. The native Adams march
takes the next read and the spacing as the call's `read_at` and `read_spacing` bounds:
an adaptive step is capped at the spacing, and the call returns to the native session at
the committed position from which the next step would pass the read, so the session reads
the state there. With a collar the edge is read at every committed step, so the march
returns to the session at each one.
A saved plane reads the edge unless the step that reached it already did (`TransverseEdge.wants_read`), as a second read at one position records nothing.

**Under the native execution session the judgement is native too** ([SEP 47](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0047-run-ownership.md) §6.4).
`NativeSession` hands no reading to a Python edge: `transverse::Edge`
(`native/include/solprop_native/session/transverse.hpp`, a strict translation unit) owns the edge's every decision and record
-- the launch's judgements, the spacing and its ceiling, each read's ledgers and verdict, a collar's current and return,
the resume and the record -- and the session reads the resident state for it (`Resident::edge_reading`, the same
reduction as `NumpyWorkspace.edge_reading`). The march's `read_at`/`read_spacing` bounds return it to the session, not to Python, where
a read falls due, and with a collar at every committed step, so a collar's current costs no return to Python. The edge
follows the temporal monitor at each point of SEP 47 §5.3: launched after the temporal launch, read after a committed
step's check and before its statistics row, and at a plane before its row. A point's several warnings (a launch can
raise five) are each a `ServiceRequired` barrier, the edge holding its place between them (`Edge::proceed`), so a
warning the caller raises leaves the rest of that point undone, as the reference's session does (a suspended point's
work resumes after its barrier). The scalar decisions
are solprop's exactly on the same readings, the worst face's ties broken on its name as `max` breaks a tuple's and the
reach's tail summed in order over the columns as solprop sorted them; the launch's share in the ramp's band and the
ramp's removal per interval are the native reading, summed in order with the C library's `expm1` where NumPy sums
pairwise with its own, within `(n - 1 + ceil(log2 n))u` of it, plus the two `expm1`s' error for the removal
(`tests/backends/test_transverse_owner.py`). The removal's error accumulates across reads, at most that bound of each
read's term plus a rounding per read. So the two decisions taken on these readings -- the ramp's band at the launch
and the ramp's removal at each read, warning or stop -- may differ from solprop's where a share lies within that bound
of a threshold: a native share a rounding below the stop warns where solprop stops (SEP 47 §4.3, the maintainer's
decision 4). Every other decision is solprop's on the same readings. With the input noise, the launch carries the
draw's readings (`transverse::Noise`): each column's energy, the weighted node energy the noise's allowance takes, the
weighted columns' energy in the ramp's band, a collar's strip of the draw and the launch's columns without it, formed
from the draw once, on the host, by solprop's own reductions (`_transverse.noise_readings`), before the session leases
the state; the noise's share of the ramp's removal per interval is the native reading, as the raw removal is. A noisy
split run's temporal record holds the floor's share of the split's removal, which the native monitor also sums in
order (`watch.hpp`). `solprop_native._transverse` formats the
record and the verdicts with the edge's own texts, which `solprop.transverse_monitor` keeps as module functions.

## 3. Compiled execution: the design `native` runs

This section records how a compiled CPU backend executes the seam, and the algorithms,
gates and bounds of its routes. `native` is the one compiled backend, and everything here
is true of its CPU build unless it says otherwise; §4 records the package around it, its
engine's own choices, device builds and build profiles. `numpy_ref` (§2) stays the
reference for all of it.

### 3.1 Why fused passes, and what the measurements say

At solprop's sizes a stage is tens of microseconds to a few milliseconds. An earlier
prototype study measured that per-call overhead (`np.fft` allocation and plan lookup,
non-jitted JAX dispatch 50–100 µs) and the *number of passes* over the data dominate, not
FFT placement (§6). Luna's own step is instructive: of an isolated RDW step, about 40 % was
stage updates, error norm, windows and output and about 20 % statistics — the non-RHS work
that fusion removes.

So the wins are: fused passes (one traversal of t per column for the whole nonlinear term;
one pass for stage combination + propagator + noise + padding; one pass for crop + prefactor +
windows + back-transform + accumulation + norm), preallocated buffers and plans,
two-stage reductions, and moving the whole inner loop into compiled code: one native call
executes a Runge–Kutta trial (§3.5). On a CPU build's trapezoid column the whole nonlinear
term at one node — the rate lookup, the plasma's two running sums, the loss-current guard,
the Kerr cubic and the Raman drive — is **one traversal of `t`**, the plasma's sums carried
in scalars across the loop (`response_plasma`, `native/src/general/trial_response.inc`); the band column
(§3.12) uses complete row passes instead. The solution and the embedded estimate are
running accumulators (ADR-009), which is also why there is no dense output by default. An
isolated step timing is not comparable with a whole-run average, which carries the
once-per-run FFTW planning and the output's planes.

### 3.1a What exists

The adapter `native/src/solprop_native/backend.py` (with the lowering
`_lowering.py`, the march protocol `_march.py` and the build's facts `_device.py`), its
session `native/src/solprop_native/session.py` and the engine under
`native/src/general/`. The public default is `"auto"`: the
native backend, with no fallback (§1, ADR-029).
`numpy_ref` stays selectable by name.

**Three response families** (`FieldFamily`, `include/solprop_native/problem/problem.hpp`), which is
all `kerr_coefficients` compiles to, each its own compiled column:

| family | grid | `thg` | the column works on | plasma |
|---|---|---|---|---|
| `field_real` | field | yes | the real field | field plasma |
| `field_analytic` | field | no | the analytic signal | field plasma |
| `envelope` | envelope | either | the envelope, with the carrier when the harmonic is radiated | envelope plasma, with streams of its own (§4) |

`field_analytic` is where the fusion pays twice. The reference forms the analytic signal
with a whole complex transform pair inside `kerr_polarisation`, and again inside
`raman_drive`, **once per node chunk**; it is the complex inverse of the same one-sided
spectrum the pad already holds, with the positive bins doubled, so the backend doubles them
in the stage combination and gets the signal from the inverse transform it was running
anyway. The reference keeps the explicit pair, because it is written to be read.

**Agreement is 1e-15, not bitwise, and the reason is measured.** numpy's complex multiply
contracts into a fused multiply-add on some hosts (an Apple-silicon one, for example) —
`fma(ar, br, -(ai·bi))` reproduces `a*b` exactly and the naive form does not — where a
compiled kernel's need not. Writing the product out by hand does not close it; only
emitting the same FMA would, and that would reproduce an accident of one host's SIMD loop
rather than the formula. So one complex product costs 1.42 ε, `np.abs(z)**2` against a sum
of squares costs 1.4 ε, and a transform costs `log2(n)·ε`. Every comparison — the plasma
column's running sums against the independent NumPy scans under either running-integral
rule (§3.12), the statistics column's fraction and peak rate, two runs of `native`, one
thread against many, a same-backend resume — is a rounding bound fixed from its operation
counts (the running sums by the prefix bound of their signed increments;
[kernel-contract.md](kernel-contract.md)), and a resume of an adaptive run is held to its
accuracy envelope ([SEP 25](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0025-rounding-level-reproducibility.md)). With
the kernels contracting (§3.2), native's products round once where the reference's may
round twice, and that is within the bound.

**Held field current** ([SEP 27](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0027-held-plasma-current.md)). The
trapezoid column writes non-plasma polarisation and total physical current separately. The
band column writes current after its second running integral. The engine owns the current,
its two collared products, the projected rows, the spectra and all forward plans at
construction (the `held_current*` ledger rows). Modal routes project before transforming;
radial routes transform and combine at each node, crop, then make one frequency-space
projection. Cartesian and line sources combine before their transverse FFT, and planar
sources before the y transform.

**Mixtures.** The fused column takes a channel loop around the plasma recurrence: one
exposure scan per labelled channel with its own rate table, potential, density and
preionisation in a per-channel, per-node scratch, the free current and the
ionisation-energy loss summed over channels, and the one-channel case specialised at
compile time, which the mixture path matches within the column's rounding bound. Several
Raman components share the node's convolution, their kernels weighted by their amplitude
densities (§4). `backends/populations.py` carries the per-channel populations the five
`species_*` statistics read, and the accepted stash has `1 + 2 n_channels` columns.

**The plasma statistics between planes are read off the step, not found again.** The
response column already forms the ionisation rate and the ionised fraction at every node
and every fine sample; compiled with one more template flag it also writes each node's
**final fraction and largest rate** for every plasma channel as it goes. The stash has
shape `(n_nodes, 1 + 2*n_channels)`, including its validity column, and the statistics row
is then a reduction over the nodes. A run without the channel compiles the two stores away
and pays nothing, and the numbers agree with the ones the per-plane path produces to
rounding.

It is worth it because the per-plane path is not merely slower but *disproportionately* so
inside a step loop: re-synthesising every node into a buffer of megabytes evicts the step's
own working set. Measured on the retired `numba_cpu` backend, on the reduced M2 case at
`period = 1`, the electron density alone cost 14 % of a step through that path and 1.3 %
through the stash, and the whole default subset went from 15.8 % to 2.5 %. The predicate for
reading it (`_stash_plasma` in `_lowering.py`) is `first_same_as_last` — the seventh stage's
*input* is the accept pass's own result, so the last column evaluation of an accepted step
scanned exactly the state the run adopted — which is also false for the `split_step`
absorber, where the finish changes the state after the stages have run, and beside a
coupled flow. Under the modified noise model the stash is not compiled at all: the last
stage's input is the adopted state *plus* the advanced noise draw, while the statistics are
defined on the committed field the reference scans (reading the stash moved a field run's
peak rate by 2.3e-5 relative, measured on the same retired backend). Anywhere else, and at a
save plane whose field may not be the one the last stage saw, the nodes are synthesised and
scanned in full.

**Cross-backend resume.** A run continued on the other backend is the same discrete march
as the uninterrupted run on either, on a replayed schedule, and agrees with it within the
matched march's rounding budget, which bounds two uninterrupted runs on the two backends as
well (`tests/driver/test_resume.py`). The backend's name is therefore out of the digest and
the execution is recorded beside it instead, in `RunMetadata.backend`, so a run started on
one backend and finished on the other is the same run and the file still says which
started it.

**FSAL** is **taken** on `native`, with the recycled stage kept across save planes
(ADR-039); the `split_step` scheme, whose finish changes the state, gives it up, as does a
coupled flow (§3.9). `numpy_ref` evaluates every stage (§2). The identity, why the hard band
mask and the in-stage absorber preserve it, and the measured saving are
[stepper.md §2](stepper.md).

### 3.2 Kernel rules

- **The floating-point licence** is SEP 25's and ADR-049's (contraction on by default,
  strict protected blocks, reassociation per kernel; umbrella fast-math, `nnan`, `ninf`,
  `nsz`, approximate functions and reciprocals, and flush-to-zero forbidden). On `native`,
  as `native/AGENTS.md` and `native/CMakeLists.txt` set it:
  - **Contraction.** A CPU build compiles with `-ffp-contract=fast` under GCC and
    `-ffp-contract=fast-honor-pragmas` under Clang (plain `fast` makes Clang
    ignore the pragmas), so the compiler may fuse any multiply and add into one rounding.
    Its one hazard is exact cancellation (`x*y - y*x` need not be zero).
    `build_info().optimization_policy` records the flag.
  - **Strict blocks.** A protected function or lambda carries
    `SOLPROP_NATIVE_STRICT_FUNCTION` and starts its body with `SOLPROP_NATIVE_STRICT_BLOCK`
    (`include/solprop_native/runtime/fp.hpp`): under Clang a `#pragma clang fp
    contract(off)`, which survives inlining; under GCC, which ignores the pragma,
    `optimize("fp-contract=off")` on the function, so a protected helper is a call there.
    Both settings are lexical, and `Kokkos::complex`'s operators keep their header's
    contraction even when inlined, so a protected block spells its complex arithmetic with
    the `strict_*` helpers. Library functions keep their own error bounds; a protected block
    that uses the vector-maths layer takes its result as an input.
  - **Reassociation** licenses rewrites such as `(a + b) - a → b` that silently remove a
    compensation term, so it is scoped to the loops that need it. No kernel enables it
    today. The finite-value guards that detect divergence are comparisons, which
    contraction cannot change; what keeps them trustworthy is the absence of `nnan`, `ninf`
    and fast-math from every build, and the `__FAST_MATH__` refusal stays.
  - **What is protected.** The stable phase increments, the small-argument phi-functions,
    the ionised fraction (every column's `1 - (1 - p) e^{-X}` and the envelope's
    `p + (1 - p) (-expm1(-X))`, in the kernels and in the statistics), the multistep defects
    and their compensation, the Adams basis rows and the Chebyshev and z-table Clenshaw sums
    (`lagrange_basis.hpp`, `chebyshev.hpp`, `z_table.hpp`), the far-field radius
    (`far_field.hpp`), and in their own translation unit the Adams march's decisions, so
    that they round as solprop's do.
  - **Device builds.** CUDA and HIP builds leave the strict blocks empty and follow their
    compilers' contraction defaults, held to the measured device envelopes (ADR-049,
    amended) until device round-to-nearest helpers land. The far-field radius already has them.

  The evidence that a kernel is safe is its rounding-bound comparison against `numpy_ref`
  on stressing inputs (weak plasma signals, oscillatory currents, tiny phase increments,
  non-finite guards), not an audit. `native/tests/native/test_fp.cpp` checks per build that
  a protected block, and a strict helper inlined into one, rounds a product and a sum
  separately, and that an ordinary one contracts where the build optimises for a target
  with fused multiply-add. A rounding difference may change an accepted step and fork an
  adaptive trajectory; adaptive comparisons are accuracy envelopes for that reason
  ([testing.md](testing.md) section 3).
- Standard C++20 with device-callable per-element bodies and `Kokkos::complex`; explicit
  `LayoutRight` and execution-space instances; named kernels and allocations
  (`solprop_native.*`); top-level kernels dispatched through `launch::parallel_for`,
  `parallel_reduce` and `parallel_scan`. The specialisation is at compile time, by
  template (family, component count, plasma, stash), so a branch a problem cannot take is
  not in the innermost loop.
- Real `exp` × `sincos` for propagator factors, never a complex `exp`: the angle's parts
  are even and odd, so `exp(-phase)` is `e^{-a} (cos b, -sin b)`, never a reciprocal of the
  forward value. On the host these go through the vector-maths layer (§3.6). Transforms are
  none-normalised, and the scaling is explicit and folded into the coefficients the kernels
  already apply.
- Reductions (error norm, statistics) are two-stage: per-column partials, then a sum over
  the columns. Their order is free
  ([SEP 25](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0025-rounding-level-reproducibility.md)), and repeats and thread
  counts are tested against the reduction's rounding bound, not for identical bits.
- No allocation, planning, logging, Python call or unplanned fence in a trial step; every
  persistent buffer is allocated at construction and named by `memory_ledger()`. No
  exceptions or I/O in device code; a failure inside a kernel returns as a status the host
  reads (the envelope plasma's quadrature status, §4), and the adapter raises.

### 3.3 Transforms

Every transform on a CPU build is FFTW through Kokkos-FFT, except macOS's short threaded Raman
rows (§4), none-normalised, on a persistent
plan made once per state at construction: the modal pair (complex on the envelope grid, real
on the field grid); the doubled-grid Raman pairs, with their kernel's plan and the plans of
the last, partial chunk at its actual width; the coarse pair of the split-step temporal
absorber (on a free-space envelope, an in-place pair on the state's own rows, with no buffer
of its own) and the forward plan of ADR-025's in-stage absorber term, whose buffers are the
run's own because the stage's finish still reads the polarisation's spectrum when the term
is formed; the held and envelope currents' streams; the general route's family (§3.8); and
the transverse plans of the free and planar kinds. A stage allocates nothing.

**The plan's effort depends on the transform's shape and width, and the rule is one
function** (`fftw_seed_effort`, §4). The measurements behind seeding a row transform at all
were made on the retired `numba_cpu` backend's plans: on the modal pair `FFTW_MEASURE`
executed within noise of `FFTW_ESTIMATE`; on the **doubled** grid the Raman convolution runs
on, `ESTIMATE` was 5.6 times worse, which more than tripled the whole CtC step; and a
`MEASURE` plan made on a busy host was 2.4 times *slower* than `ESTIMATE`, because the search
is timed against the load, so planning belongs on a quiet machine. Why threaded row
transforms stay at `ESTIMATE` is
[benchmarks.md](benchmarks.md#threaded-fft-plan-selection).

Three buffer traps, each of which gives a plausible wrong answer rather than an error: a
complex-to-real plan **destroys its input**, so a zero-padded tail must be rewritten every
stage; the forward transform needs its own output buffer or it overwrites the pad; and
measured planning may write over both its buffers, so plans must be built before any buffer
is filled.

Threads are a property of the plan, chosen at construction: a plan of fewer real-side samples
than the execution record's `fft_threshold` (`BuildInfo.threaded_fft_min_samples`) runs on
one thread (§4), and the others take their
width from the size rules of §3.4, within the process's thread budget (ADR-052: the affinity
mask, the cgroup CPU quota on the process's own path rounded down, and `SOLPROP_THREADS`;
never `os.cpu_count()`). The plans runs measure are kept by default, per machine and
build (ADR-076, §4).

### 3.4 Threading regimes

| regime | when | inside a step | across problems |
|---|---|---|---|
| compact problem | one column on one node, fewer than 65 536 fine samples | kernels on a team of at most eight threads, transforms on that team, products on one BLAS thread | independent scans: Local, or spawned processes through Pool |
| sized problem | the rest | each operation's width chosen from its own element count at construction: stage, response, dense product, FFT, Raman, copy, flow, modal and Adams | one process per problem |

The widths come from the built-in table (`builtin()` in
`native/src/solprop_native/_execution.py`, with the measurements behind it in
[benchmarks.md](benchmarks.md#kokkos-cpu-operation-size-threading)) or a machine
calibration (§3.4a); native code holds no values for them
(`include/solprop_native/runtime/cpu_execution.hpp`), and `SOLPROP_NATIVE_*_THREADS`
overrides a pool ([Performance tuning](../guide/performance/tuning.md)). The stage boundary
and the threaded-FFT boundary differ on macOS (§4). Three things motivate the policy. They
say the regime cannot be inherited from the environment, and that a few settings matter more
than the choice of backend:

1. **Idle threads spin briefly within native work** (ADR-071, superseding ADR-056's
   sleeping at once). A step opens tens of short parallel regions, and waking sleeping
   threads cost 16–72 µs a region. Unless the user chose, the import sets
   `GOMP_SPINCOUNT=10000` (GNU's runtime) and `KMP_BLOCKTIME=0` (LLVM's), and the core keeps
   LLVM's threads spinning for 1 ms inside each native call (macOS and Windows); teams wider
   than a chip's fastest cores sleep at once (`solprop_native/_wait.py`, recorded as
   `openmp_wait_policy`). The pools that once competed with spinning threads (Kokkos's
   teams, the threaded FFTs, the BLAS) now share one runtime.
2. **The BLAS is fitted to the pool.** A pthreads OpenBLAS runs a second pool beside Kokkos's
   and is held to one thread; an OpenMP one is capped at the Kokkos thread count, unless the
   user sets the BLAS's own thread variables. NumPy's own BLAS is held to one thread while a
   native backend lives, or to `SOLPROP_BLAS_THREADS` within the budget
   (`solprop_native/_host_blas.py`). A dense product stays serial below about a million
   elements of work, since the GEMM is skinny in the mode count: RDW's synthesis is
   `33 x 4 @ 4 x 8192`, CtC's `41 x 6 @ 6 x 65536`.
3. **The best thread count is not the machine's.** It differs by operation and by problem,
   which is why each width is sized separately. For the scan pattern, k independent
   single-thread runs beat one k-thread run by 8.5x (measured on the retired `numba_cpu`
   backend), so a scan should prefer processes to threads; the scan executors do this
   through `Pool` ([scans.md](scans.md)).

The pools, the widths and the wait policy are stored in the output metadata
(`thread_budget`, `execution_sizing`). The settings of the retired backend
(`SOLPROP_NUMBA_THREADS`, `SOLPROP_NUMBA_REGIME`, `SOLPROP_FFTW_THREADS`,
`SOLPROP_TRANSVERSE_FFTW_THREADS`, `SOLPROP_PASS_TIMERS`, `NUMBA_DISABLE_JIT`,
`NUMBA_NUM_THREADS`) are read by no backend; `SOLPROP_THREADS`, `SOLPROP_BLAS_THREADS`,
`SOLPROP_FFTW_PLAN` and `SOLPROP_FFTW_WISDOM` remain. Pass timings are the native engine's
Kokkos regions.

### 3.4a Machine calibration

The widths, waits and team of §3.4 are fitted to a machine by `solprop.calibration`
(SEP 46). What a user sees (the levels, the store, the first run, `--show`, refining one
simulation) is the [calibration manual](../guide/performance/calibration.md); this is the
design its modules implement.

**Processes.** The controller (`calibration/controller.py`) never loads the native
extension or a device runtime (SEP 46 §6.2), since importing `solprop_native` starts its
OpenMP runtime. The native allocation, cpu, execution, fingerprint, profile, store and
topology modules import nothing but the standard library and each other, so
`calibration/_native.py` loads them by path into a private package of its own, as the backend registry loads its
processor check (`backends/registry.py`), without running `solprop_native/__init__`. The
controller starts one child (`calibration/child.py`) per candidate process setting, with
the setting in its environment, plus one child on the built-in rules. A child pins itself
to the allocation being calibrated before the native runtime starts, builds the
calibration problems, and then times their windows as the controller asks, under the
workspace record it is given or its process's own. It never calibrates and never reads a
profile (`SOLPROP_CALIBRATION=off`). It runs as `python -m solprop.calibration.child CPUS`,
`CPUS` a comma-separated list of logical CPUs (empty for no pinning), and is driven over
JSON lines on its standard input and output, one reply line per request, `{"ok": ...}` or
`{"error": "..."}`:

```text
{"op": "prepare", "problems": {"gnlse": 1.0, ...}}
{"op": "time", "problem": "gnlse", "repeats": 40, "record": {...} | null,
 "planning": {...} | null}
{"op": "sizing", "record": {...} | null}
{"op": "capture", "effort": "measure", "limit": 2.0, "budget": 30.0,
 "record": {...} | null}
{"op": "regions", "elements": 1000, "repeats": 200}
{"op": "exit"}
```

**Rounds, deadline and publication.** The controller times the problems' windows in
interleaved rounds: in each round every child once, in a fresh order, and the built-in
child twice for the A/A noise. The selection rule below admits a candidate only if it
wins every round by more than the noise; the winner is then validated against the
built-in child on fresh rounds, window by window. Everything runs under one monotonic
deadline per level (§6.9): a child that overruns is terminated, a stage that cannot
finish its rounds is skipped and reported, and nothing partial is published. Publication
writes one complete generation, keeping the other allocation classes' rows, and swaps
`current` (§6.8).

**The statistical rule** (`calibration/selection.py`, §6.5, the `ab` harness's rule;
every function there is pure, reading timings and returning a verdict):

- *Pairs.* Each candidate is timed interleaved with the built-in value, in rounds; a round
  times each once in a fresh order. A candidate's score is the median of its per-round
  ratios to the built-in.
- *Noise.* Each session also times the built-in against itself (A/A). The noise is the
  largest per-round deviation of that ratio from one, and at least `NOISE_FLOOR`.
- *Admission.* A candidate replaces the built-in value only if its largest per-round ratio
  is below one minus the noise: it wins in every round by more than the noise. And no
  problem may be slower beyond the noise and `TOLERANCE`: its median ratio on each problem
  timed must stay within `1 + noise + TOLERANCE`, so that a large win on some problems
  cannot carry a real loss on another, while a loss within the bar does not veto a broad
  win. Ties keep the built-in. A failed round is dropped; fewer than the level's minimum
  rounds keeps the built-in.
- *Combined validation.* The admitted settings are timed together against the table on
  fresh rounds; the combination is published only if no window is slower than that same
  bar and the geometric mean is below one. Otherwise groups are dropped in `DROP_ORDER`
  and the remainder validated again.

**Operation-grain candidates** (`calibration/grain.py`, pure functions). Each CPU
operation class threads by its work: serially below its threshold, on the medium width
below its full size, on its pool's capacity from there (`_execution.ExecutionRecord`). A
workspace's `execution_sizing` records every operation it runs, with its class, work and
width. A threshold or full size matters only where it falls between two work sizes the
problems actually run, so the candidates of a class are its one-step moves past the
nearest of them: thread one more size, serialise one more, widen one more to the full
pool, narrow one more to the medium width. At most four a class (§6.5); a candidate that
changes no operation's width is left out. The medium width and the compact team take a
short ladder of their own. Each candidate is then timed on the problems it changes, and
the rule above decides.

**The problems** (`calibration/problems.py`, §6.3). The five problems the manual lists
together exercise every CPU operation class: stage passes, responses with short and long
columns, modal and dense products, Raman histories, plasma columns, radial and temporal
transforms. Each is adapted from the benchmark tracking set's case of the same physics
(`benchmarks/builders.py`), with no noise so that every candidate does the same work, and
with a *scale* that sizes its grid: the time window for the one-dimensional problems and
the transverse count for the spatial ones. A calibration times their trial steps
(`Backend.timing_probe`), never a propagation. The four production-size problems
(`*_large`) are as large as the tracking set's cases of their kind: on these alone a
narrower team or a higher threshold that wins on the small problems shows what it costs a
production run. On 16 cores of a Google Axion, a team of 8 won the small problems by 16 %
and ran the tracking set's large cases up to 1.8 times slower (SEP 46 Part II).

**Refinement** (`calibration/refine.py`, §6.6). `refine` builds fresh workspaces from the
simulation's translated problem in the calling process, under the process's record and
under each candidate's, and never touches the simulation's state, output or callbacks.
The candidates are the operation-grain moves of the simulation's own work sizes, each
timed by trial steps of the simulation's own operators at positions spread along its
length, interleaved with the base record and admitted by the rule above; the winners are
validated together. Speed alone never admits a candidate: every candidate's trial steps
must end finite and within ten times the run's relative tolerance of the base's (SEP 46
§12 item 4). The result is stored under the simulation's execution descriptor
(`_profile.descriptor`).

### 3.5 The session's march: Python first, compiled when measured

**One session per backend, the same shape.** `backends/numpy_ref/session.py` is the
reference's schedule -- the planes, halts, history, statistics rows, dense observation and
boundary checks -- over its marches (`backends/numpy_ref/marches/runge_kutta.py`,
`adams.py`, `low_storage.py`), which own their state; the native backend's session marches natively
(§1, point 3, lists the marches). Per stage a backend asks the translation layer for one bundle of host
scalars and combines the terms it holds over them (§1); an engine applies the boundary
treatments of the workspace's `finish` only to a step it accepts, so a rejected step does not pay the temporal
absorber's transform pair for a state that is thrown away.

Under Runge–Kutta the reference's march is the reference, and on `native` one call executes all
seven stages of a trial (§4), its rows formed natively from the uploaded stage tables and its
norm reduced natively ([SEP 45](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0045-native-rk-march.md) phase 2). An earlier
measurement on the retired `numba_cpu` backend found the loop's Python cheap (about 50 calls a
step cost 1.69 % of a step at 1024 bins on the GNLSE soliton), but the host's whole per-step
work, the stage scalars and the packing with the loop, came to about 200 µs a step on an Intel
Xeon Gold 6240: a fifth of a small-grid fibre run (SEP 45 §3.4). The march is compiled where
the kernel contract specifies it in full, with solprop's implementation as the reference:
`native` steps `Multistep()` itself (ADR-060, §8), the Runge–Kutta march (ADR-069),
and makes one native call a step under the low-storage march (§9).

### 3.6 Propagator factors

`ΔΦ_i` for each distinct stage fraction is a weighted sum of fixed terms (a Clenshaw pass on
the z table); its exponential is one real `exp` and one `sincos` per element. Tabulating the
six factors per step costs up to 6 F of memory and one pass each; recomputing them costs the
transcendental twice per stage. An earlier prototype study found the table wins on a
transcendental-bound host and loses on a bandwidth-bound GPU, and in a prototype with
separate passes tabulating won — 18 % of a whole RDW step and 4 % on CtC without Raman, a
wash with the Raman convolution.

The native backend's host kernels form these exponentials, the exponential Adams
method's flows, phi-function exponentials and compensation factors, and the plasma's
rates and fractions in passes over blocks of elements through one vector-maths layer
(`native/include/solprop_native/runtime/vmath.hpp`): SLEEF's 1.0 ulp vector functions on x86-64
and macOS arm64 builds, the system libm, with each element's own calls, on Linux aarch64 and
on devices (`native/cmake/VectorMath.cmake`; [ADR-059, ADR-072](decisions.md)).

**In a fused backend the answer is a property of the fusion.** Both signs are consumed by
the stage that formed them — the forward in pass 1 and the inverse in pass 7 — so
recomputing evaluates `ΔΦ` exactly as often as tabulating does and the table buys residency
and nothing else (a step within 2 %, measured on the retired `numba_cpu` backend). The flag's
default is therefore `"auto"` and the choice is the backend's:
`numpy_ref` resolves it to `tabulate`, because it forms two complex exponentials per stage and
the table saves five of them, and implements both paths; `native` resolves it to `recompute`,
because both signs come from one `exp` and a `sincos` in the stage that consumes them
(`stage_phase` holds the stage's phase once, and a lossless stage whose phase weights repeat
the last one's reuses its inverse). The resolved value is written into the run's `backend`
metadata group. `native` has no Runge–Kutta table: its `propagators` ledger row is the whole
step's propagator, and an explicit `"tabulate"` under Runge–Kutta changes nothing, so the
`backend` group records `recompute` while the run's configuration keeps what was asked. Only
the low-storage march holds flows (§8).

### 3.7 Coverage and testing lanes

- Default lane: on the wheel `native-wheel` builds and caches, on macOS, Windows x64 and Windows
  on Arm, and on Linux through the coverage lane (`tests/selected_backend.py` takes what
  `backend="auto"` selects unless `SOLPROP_TEST_BACKEND` names another); tests assert agreement with `numpy_ref` to tolerances derived from summation bounds (Higham:
  `n · ε` on the reduction length, then the measured margin), repeat runs and thread counts on
  a fixed schedule within the step's rounding bound, use-after-close errors, the memory ledger,
  and end-to-end file equivalence through both output handlers. `native/scripts/check.sh`
  (`poe check-native`) is the package's own gate.
- Coverage lane: the native wheel with `SOLPROP_TEST_BACKEND=native`, measuring solprop's
  Python.
- `no-native` lane: no native package, a few default-lane modules on `numpy_ref`, which checks
  `auto`'s refusal and a real run on `numpy_ref` by name.
- The `docs`, `slow` and `oldest` lanes install the CI-built wheel.
- Validation ladder per backend: one linear application, one nonlinear evaluation, one step,
  eight steps, each statistic, a full save interval, a full run.

### 3.8 The general modal route

`native` executes the general modal route — `transform.modal_tables`, `linear.modal_metric`
and `responses.regional_responses` — in the combinations solprop's problem validation
admits (`solprop.translate.admission.check_general_route`), which it runs where it is
built, so a refusal there is a refusal on both backends, raised once. The delayed response's
limit is part of the same translation for both backends: it must be the two delayed
channels of the silica tensor Raman model on three Cartesian components
(`solprop.translate.responses.DELAYED_TERMS`, `MAX_N_COMPONENTS`), refused otherwise with a
`TranslationError`. `linear.coupled_flow` is §3.9. The route is a **second execution
path** (`src/response/general_modal.cpp`, `GeneralModalSource`) beside the fused pipeline and not an
extension of it, for the reason §3.1a's three families make plain: those are one real
transverse matrix in the time domain, and this route's synthesis is a complex
frequency-dependent map of three Cartesian components.

- **Maps.** Derived by the shared functions of `solprop.translate.general`
  (`node_kerr_tensor`, `node_kerr_form`, `node_delayed_maps`), which the reference uses
  too, so the two backends cannot read a record differently: the per-node `chi3 T`, the form from `model_id`, and the delayed response's
  owners, tensors and weighted kernel spectra.
- **Plans.** Per node chunk, a complex inverse of the doubled one-sided spectrum (the analytic
  signal) and a real forward of the polarisation, or on an envelope grid a complex inverse of
  the undoubled envelope spectrum and a complex forward of the complex polarisation into an
  `n_to`-wide source; on the host the real form reads its field
  from a complex-to-real inverse with the doubled bins halved, half the inverse transform's
  work. With a delayed response, a real pair on the doubled axis over the six stored pair
  histories. A partial last chunk has its own plans on views of the same buffers. Built once;
  nothing is planned or allocated inside a stage.
- **Kernels.** Team kernels with every sum in a fixed order, held to their rounding bounds
  ([SEP 25](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0025-rounding-level-reproducibility.md)): the synthesis over
  channels, the real cubic's symmetric contraction (its coefficients formed once per node,
  then ten monomials a sample), the analytic form's dense contraction, the delayed contraction,
  and the projection over nodes and components into the source. Each is diagonal in the bin or
  sample (a matrix-vector product per bin), not a GEMM, so the loops run the bin innermost over
  contiguous rows, and the projection reduces per output bin, so the result does not depend on
  the thread count on the host (tested against the stage's rounding bound; a device's summation
  order is §4's). The pad scale and the analytic doubling (none on an envelope grid) go on the
  channel spectra, and the inverse transform's `1/n_to` on the transform. The synthesis and
  the projection reach the fine spectrum through `general_fine_bin`: a field grid's crop is
  one run, an envelope grid's two, and a host projection block that straddles the split takes
  two vector loops.
- **The stage** combines the state onto the coarse grid once, evaluates the source, and
  finishes through the same crop, prefactor, window, frame and accumulation kernel as every
  other route; a guide with no responding region skips the contraction and its transform, as
  the reference does, and ADR-025's in-stage absorber takes the shared inverse transform.
- **Moving maps.** One kernel, `GeneralModalSource::combine`, forms each map's stage value from
  its coefficients into a stage buffer allocated once, each element summing its section's
  `n_deg` terms in order and skipping the zero-weight terms of every other section
  (thread-invariant; within the rounding of `n_deg` terms of the reference's BLAS product). The
  combination adds `2 u n_deg (3 kappa_S + kappa_Q)` to the source bound. A constant guide never
  combines and is the constant route exactly.
- **Parity is a rounding statement** against `numpy_ref`, with the bound stated first
  (`tests/general_parity.py`, `native/tests/test_general_modal.py`, and the case catalogue's
  `moving guide ...` rows in `tests/backends/flow_rows.py`). Not bitwise: FFTW is not pocketfft, and numpy's
  complex product is an FMA on some hosts (§3.1a).
- **Statistics** are solprop's `collect` on the observed channel field with the basis metric, as
  on the reference, so on one state the two agree to the statistic's rounding bound.
- **Ledger**: the `general_*` rows, named and zero on every other route; the maps and the
  record's resident E/H reference are counted as the reference counts them. Moving maps add the
  coefficients (`general_synthesis`, `general_projection`), the two maps a stage evaluates
  (`general_stage_maps`) and the weights (`general_map_weights`).

### 3.9 The coupled flow

`native` executes `linear.coupled_flow` in every combination `numpy_ref` admits: the
single constant-Schur section (the scalar wall, the TE/TM wall, the split block on the general
route) and the varying `"frozen_residual"` flow with its explicit residual and the taper
connection. A flow beside a Cartesian free-space problem, which no translation builds, is
refused by name (`require_coupled_flow`). Its admission is the shared list under its own
name.

- **Host-side, shared with the reference.** The Schur factors of every section's frozen block,
  once at construction, as the reference forms them, and the eigenbasis of each triangular
  factor (`solprop.translate.coupled.schur_eigenbasis`). Both cross to the engine once.
- **The matrix functions, native.** `CoupledFlowAction::form_actions` forms every stage
  fraction's forward and inverse action of the step's section into the held buffers whenever
  the section or the length changes (the reference's memo key). A bin whose eigenbasis
  `W = Z V`, `Y = V^-1 Z^H` of `T = V Lambda V^-1` is well conditioned takes
  `W exp(+-l Lambda) Y`: `n` real exponentials, cosines and sines shared by the pair, and one
  `n³` product per action, where the reference sums a sixteen-term series of `n x n` products
  and back-transforms. A bin whose basis is ill-conditioned — a nearly degenerate pair with a
  nonnormal coupling, where `kappa = || |W| || || |Y| ||` grows as the inverse of the
  separation, or an exactly degenerate one, where `V` does not exist — takes the reference's
  scaling, series and squaring, with its own squaring count. The gate is
  `kappa <= eigenbasis_limit(n)`, the `kappa` at which the eigenbasis route's formation bound
  `kappa (n + 11 + 2a) u` meets the reference algorithm's smallest,
  `16 u + 2 sqrt(2) n (n + 2) u` (2.04 at one channel, 4.17 at three), the point where the two
  routes' vanishing-step rounding terms meet. It is a heuristic gate, not a bound comparison at
  every step length; measured, the eigenbasis route is at least as accurate as the reference's
  on every adversarial case tried (nearly defective, strongly dissipative and nonnormal blocks).
  Why not Parlett's recurrence or divided differences: they are exact for separated eigenvalues
  too, but re-run the `O(n³)` recurrence for every length and direction, and near a coincidence
  need the blocked Schur–Parlett's reordering; the eigenbasis moves all `O(n³)` work to
  construction and shares one basis between the six fractions and both directions, and the gate
  sends exactly the bins a plain recurrence would lose to the scaling-and-squaring fallback.
  Each spectral norm of the whole step's pair is measured by cyclic Jacobi rotations on the Gram
  matrix, plus the Frobenius norm of what is left off its diagonal (Weyl), an upper bound within
  a few `n u` of the singular value; the adapter's refusal is the reference's, in its words. The
  squaring limit is checked on the section's largest row-sum norm times the length before either
  route runs. Nothing is allocated.
- **The passes**: the stage combination mixed by the forward action (applied to the state and
  the combination separately, as the reference does), the pad onto the transform grid, the
  residual's combination over the stage weights minus the frozen block, the finish (the crop,
  prefactor, window, frame and in-stage absorber of the diagonal route plus
  `exp(−dPhi) R lab`), the return by the inverse action with both accumulations, and the accept
  pass through the whole step's action with the error norm's partials. Each product is a
  fixed-order loop over the channel axis inside one output element, so the result does not
  depend on the thread count (`tests/driver/test_native_coupled_flow.py`). The flow's width is
  sized from `flow_thread_min_elements` (32 768, active bins times the cube of the channels). A
  warm trial at a held length allocates nothing field-sized the diagonal route does not.
- **The exponential Adams formulation** beside the flow is resident on a CPU build at any width
  and on either route (SEP 16 phase 6, SEP 47 phase 4): a bin on the eigenbasis route takes its
  flow and moments `k! phi_(k+1)` as `W f(Delta Phi + h lambda) Y`, and a bin off it reads them,
  as the reference does, off the first block row of the exponential of the augmented matrix of
  `X = Delta Phi I + h T` (`include/solprop_native/response/flow_functions.hpp`): the reference's
  scaling, sixteen-term series and squaring, where the reference takes SciPy's Padé `expm`, a
  rounding-level difference (SEP 25), with the shift's exponential kept apart in the carry of a
  history sample. Every block row past the first is a scaled shift, so the passes form the first
  row and one scalar per diagonal of the rest, upper triangular, which is the full augmented
  algorithm's arithmetic to the sign of a zero, in one scratch row per active bin (a trial reads
  one section). A trial whose moments' exponent, or a history sample's carry, would need more
  than 30 squarings (`solprop.backends.exponential.FLOW_MAX_SQUARINGS`, compiled in and held
  to solprop's by a test), or whose exponent there is not finite, is refused by name before it
  moves the state. Past 16 channels the per-bin host
  passes hold a bin's channel vectors in a row of their own (`adams_channels_`) rather than on
  the stack; a device build's passes take a thread per (bin, channel), hold no channel
  vectors and step any width too. A device build takes a bin off the eigenbasis route by the
  same augmented exponential, a thread per bin, its matrices in the bin's scratch row; on a
  device the squarings refusal is the same reduction. The bounds are
  `flow_parity.adams_formation_bound` (a logarithmic-norm growth and a weighted augmented basis,
  which cancels most of the moments' factorial) and `tests/driver/test_native_flow_session.py`,
  which also holds each trial's assembled flow and moments to `multistep.coupled_moments` at
  1e-12 (`adams_block_to_host`, a test observation).
- **Parity** is a rounding statement with the bound stated first: `tests/flow_parity.py` for the
  actions and the steps, and `parity_bound` in `tests/coupled_flow_cases.py` for ten fixed steps
  on each case (the case catalogue's rows, `tests/backends/flow_rows.py`).
- **FSAL** stays off beside a flow, as on the reference ([stepper.md §2](stepper.md)).
- **Ledger**: the `flow_*` rows, named and zero on every other route (§4).

### 3.10 The hybrid planar kind

`native` executes the `"slab"` spatial kind — slab modes in x on the transform's own real
synthesis and projection, an FFT in y, columns `(p, k_y)` with the channel fastest — in every
combination `numpy_ref` does: field (real and analytic families) and envelope, Kerr, Raman, field
and envelope plasma, the in-stage and split-step absorbers with the y collar's in-stage rate, a
modified noise draw, and every statistic.

- **The stage** is the reference's `_nonlinear_slab` on persistent buffers. The stage input is
  combined onto the columns with the scale `1/n_y` and taken to its `(p, y)` rows by one
  unnormalised in-place transform over the y axis. The rows go to time a **block of whole y rows**
  at a time, as many as the node chunk holds (the reference's block), so `n_p n_y` rows are
  transformed each way, never `n_x n_y` nodes. The x synthesis and projection are team kernels
  (`slab_contract`, `include/solprop_native/transforms/slab.hpp`) with each sum in increasing order and the
  vector loop over contiguous samples, and SEP 6's dispersive response shares them.
- **The operator** is evaluated per element and never tabulated under Runge–Kutta (the contract
  refuses `propagator_mode = "tabulate"` for the kind outside the low-storage march). It subtracts
  the column's channel's `kappa_sq` **last**, `q = ((k² − k_y²) + (k²_low − k²_y,low)) − kappa_p²`,
  the order of `separable_values`, and shares the root, evanescent clamp, frame and loss with the
  free-space element, so free space's arithmetic is untouched by the kind. The propagator, the
  noise phase and the stage's prefactor all use it.
- **The statistics** of the field (energy, peak and on-axis intensity, the widths in y) are formed
  natively from the flux measure (§3.13). The plasma statistics take the stage's route and read
  the stash between planes. No quadrature alarm is scored, as on the reference.
- **Parity** is a rounding statement with the bounds of `tests/backends/test_planar_native.py` and
  `tests/backends/planar_cases.py` stated first, held by the case catalogue's planar rows
  (`tests/backends/planar_rows.py`). What the ladder adds to the Cartesian one is the
  operator: each library's complex square root is within one ulp of the principal root, so
  `Re k_z` differs by at most `2 eps k_max` and the phase of a run of length `L` by
  `2 eps k_max L`. Repeats, and one against four threads, agree within the same bounds. §4 has the
  measured agreement.
- **Ledger**: `transverse_scratch` is the column volume; the temporal plans hold a block's
  `(p, y)` rows and the node buffers its `(x, y)` nodes. A warm stage allocates nothing field-sized.

### 3.11 The dispersive electronic response

`native` executes [SEP 6](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0006-dispersive-nonlinearity.md)'s
`responses.dispersive_kerr` on every route `numpy_ref` runs it -- the fused node path
(mode-averaged, multimode and radial), Cartesian free space and the line, the hybrid
planar route and the general modal route -- on field and envelope grids, with both
evaluators, both sectors, one, two or three components, mixtures, beside Raman, plasma
and envelope plasma (`src/response/dispersive.cpp`). The operator is the reference's
`G[w (G E)^3]`: the temporal collar on the products, before `Π₊` and the output multipliers.
Everywhere the multipliers move off the nodes, to wherever the route already holds a spectrum:

- **The fused node path** (`DispersiveResponse`). The channel transform synthesises and projects
  with real matrices that do not depend on frequency, and the collar is the same at every node,
  so a spectral multiplier and the collar commute with both: `P G[w (G E)^3] = G[w P (G E)^3]`.
  The input multipliers act on the padded modal spectrum the stage combination already formed (no
  forward transform of the node field), one batched inverse transform gives every filtered modal
  field, the real synthesis GEMM puts them at a chunk's nodes, a functor forms the products in
  the leaf's sector and multiplies them by the collar, and the projection GEMMs take each product
  to the columns of both rules. One batched forward transform takes them to frequency, and their
  output multipliers and the channels' `ε₀ γ₀ ρ` land them in the stage's own polarisation spectrum
  after the stage's forward transform: the response has no inverse transform of its own.
- **Cartesian free space and the line** (`SeparableDispersive`). Each node chunk's columns are its
  nodes and go to time and back on their own, so the response runs per chunk: the input multipliers
  on the chunk's packed spectrum, the inverse transform writing each filtered field straight into
  the block its product takes, the products in place, the collar, one forward transform and the
  spectra added to the chunk's.
- **The hybrid planar route** (`SeparableDispersive`), likewise per block of `(p, y)` rows: the
  filtered rows are synthesised at the block's nodes by the slab rule in x, multiplied, and
  projected back to rows, as the bare field is.
- **The general modal route** (`GeneralDispersive`, held by `GeneralModalSource`). Its synthesis
  depends on frequency, so the input multipliers act *in synthesis*: on each node chunk's
  synthesised spectrum, one batched inverse transform giving the filtered analytic signals. The
  products are formed on the real field (the full sector, `kerr_form="real"`) or on the analytic
  signals (the conserving one, and on an envelope grid the only one, on its complex envelopes,
  with nothing shifted) through the three-component isotropic contraction, at the nodes of
  each channel's region and zero elsewhere, and their spectra are added to the chunk's polarisation
  spectrum before the projection. The route has no collar. A guide whose only nonlinear region is a
  gas carries no regional tensor; its identically zero contraction and transform are skipped and
  the dispersive spectrum is written.
- **Alone** (no constant Kerr term, Raman, plasma or envelope plasma beside it) the response column
  and the polarisation's projection do not run, and the stage's forward transform is replaced by
  the response writing the polarisation spectrum. A symmetric response of one species whose product
  has the polarisation's dtype goes further: its product is the stage's own projected polarisation,
  the stage's forward transform is the product's and `g` finishes it in the stage's spectrum -- the
  constant cubic's transforms exactly -- and where nothing reads the bare field in time afterwards
  (no in-stage absorber on the fused path; always on the Cartesian, line and planar routes, whose
  absorber is a pass of its own) it filters the stage's spectrum in place and holds no field-sized
  buffer of its own, only its per-bin multiplier tables. In free space the engine's stage buffers
  then stop aliasing, so the run still allocates them. A
  symmetric mixture, one product under its mixture filter, takes the same path. Beside other
  responses the bare field stays theirs and the response holds its own buffers.
- **Mixtures.** The symmetric evaluator forms one product per mixture -- per region on the general
  route -- under the filter of the mixture's own Kerr diagonal,
  `g_mix = [Σ_s f_s g_s⁴ / Σ_s f_s]^(1/4)` with `f_s = ε₀ γ₀,s ρ_s`
  ([SEP 6](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0006-dispersive-nonlinearity.md)). `DispersiveWeights` rebuilds a
  mixture's filter (`O(n_omega × n_species)` and two square roots per bin) only when the densities
  differ from the last rebuild's: a fill of constant composition builds it once, a composition
  varying along z at every stage. Its arithmetic is `mixture_filter`'s, so the two backends' filters
  agree to rounding. The polynomial groups species with equal leg bounds, which share their
  derivative fields `D E` and `D² E` and add their coefficient tables density-weighted at every
  stage: an exact rewriting of the per-species sum, so its transforms grow with the number of
  distinct leg bounds (krypton and xenon one; air's three species three). On the general route a
  group is also one region's, and each region has its own cube.
- **The polynomial reads the bare analytic signal**, which keeps the zero-frequency bin once where
  `Π₊` excludes it; the state carries some (the split-step absorber's product in time puts it
  there), so its constant is subtracted where the products read it.
- **The embedded rule's products** are projected at every stage and windowed, transformed and
  combined only when a step is accepted, from the last stage's buffers, before the alarm uses the
  embedded spectrum (`finish_coarse`) -- as the envelope currents are.
- **Node budget.** The backend's node chunk counts the response's buffers: one node buffer for
  a symmetric response beside others, none alone, two for the polynomial; a Cartesian or planar
  column adds its products and their spectra (`backends/node_chunk.py`, `_dispersive_chunk`). The
  general modal route's chunk counts two buffers per node and component for each filtered field and
  each product of its workspace (`backends/node_chunk.py`, `general_dispersive_buffers`,
  `general_node_chunk`); under the default budget it holds at least `GENERAL_MIN_NODE_CHUNK`
  (16) nodes, so that a chunk's batched transforms have rows enough to thread.
- **Parity** (the dispersive rows of the case catalogue, `tests/capability_routes.py` and
  `tests/backends/dispersive_rows.py`): one evaluation, one step and ten replayed steps against
  `numpy_ref`, under bounds derived in `tests/backends/dispersive_cases.py` and
  `dispersive_route_cases.py` from the transforms and node reductions both backends perform.
  Beside the plasma column the bound adds what the column already disagrees by. Each row's
  response, its coefficients zeroed, moves every guarded rung by more than a thousand bounds
  (or a lower guard, at least a hundred, that the row justifies).
  Repeats, and one against four threads, agree within the same bounds
  (`tests/backends/test_native_dispersive_kerr.py`).
- **Ledger**: the `dispersive_*` rows, named at zero on every problem; borrowed buffers are the
  backend's own rows.
- **Cost** against the constant cubic on the same problem, same-process medians:
  [benchmarks.md](benchmarks.md#dispersive-electronic-response).

### 3.12 The plasma column's band rule

[SEP 18](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0018-band-exact-plasma-integrals.md)'s band rule filters each of the
column's population and free-current integrands with the problem's $2K+1$ taps before its running
sum, reading $K$ samples ahead, so the fused one-sample traversal cannot carry it.

- **The team column** (`GeneralWorkspace::team_band_plasma_column`, described in
  `native/include/solprop_native/response/plasma.hpp`). The plasma runs in whole-row passes per node: the
  rate; the filtered rate (`team_band_filter`), then the exposure's scan (`team_trapezoid_window`),
  then pointwise the fraction, the loss guard and the weight $f\,q/m$; per component the
  free-current integrand, its filter, then its scan with the current formed from the prefix. The
  held source consumes that current directly through its two collared spectra. Each filter sums in
  the reference's order, each pair added before it is weighted. The $K$ samples at each end close
  the window by point reflection (`band_filter_at`). The loss current keeps the raw rate.
- **Teams and scratch.** The host's teams split the threads between the chunk's nodes
  (`band_team_policy`): a chunk of fewer nodes than threads gives each node a team of several threads
  over chunks of t, and a chunk of many nodes one thread per node, whose scans are then serial. Each
  team keeps its own rows, so they are sized by the concurrent teams, not by the chunk. Several
  channels add their weights in channel order. The scan associates as the team splits the row, and
  the parity tests carry its prefix bound.
- **After it.** The physical current goes into its own complete output rows. Kerr, the Raman drive
  and their collar follow in a separate pointwise pass, and the trapezoid column writes the same two
  outputs. Persistent current streams then form `gJ` and `g'J`.
- **Shortcuts.** A stencil of exact zeros -- before an integrand first leaves zero and after it last
  does -- filters to exactly +0.0, the reference's value, so a host team skips the work outside each
  row's live window (`band_support`): the prefix keeps its value and an unchanged exposure its
  fraction. The fraction is reused the same way on the trapezoid column.
- **Statistics.** `team_band_statistics` runs the first stage alone, per channel, and writes the
  maxima and the paid work's sum, the run diagnostics, over the same rows. The trapezoid's run
  diagnostics come from it too.

**Verification.**
- **Against the reference.** The column agrees with `plasma_scan` and `plasma_current` within an
  absolute budget carried through the whole chain
  ([SEP 25](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0025-rounding-level-reproducibility.md)): the stencil's $\gamma_{2K+2}$
  bound, the prefix bound of each scan's signed increments, and the fraction, guard, currents and
  density between them (`native/tests/plasma_bounds.py`). The stress set
  (`native/tests/test_band_stress.py`) is a preionised field whose rate is identically zero, a field
  just above threshold, pulses cut by either end of the window, a mixture there, and a two-component
  field on the radial route.
- **Routes.** Mode-averaged, analytic, multimode, mixture, radial, Cartesian, line and planar runs
  compare one, eight and ten fixed steps under both rules. Their fields, plasma statistics and
  diagnostics use the equivalence ladder's bound with the sums widened by $2K+1$
  (the plasma rows of the case catalogue, `tests/backends/plasma_rows.py`).
- **Threads.** One and many threads agree within the same bound
  (`native/tests/test_band_plasma.py`).

The band rule's cost against the trapezoid's is in
[benchmarks.md](benchmarks.md#band-rule-plasma-integration).

**native device builds** run a different column, written down in
`native/include/solprop_native/response/plasma.hpp`: parallel filters and scans form the exposure and the free current, with the
pointwise population and loss-current steps between, on both the team and the tiled
device paths. The stencil keeps the reference's summation order, so it is deterministic
and independent of the team size; the scan associates differently from the serial sum, so
the device column is held to the device envelope of the parity bounds. Its filter reads
the halo directly from device memory; a build option stages each row's tile in team
scratch instead and gives the same bits. Which is faster depends on the vendor, and each
build defaults to its own: direct reads on CUDA, staging on HIP
([benchmarks.md](benchmarks.md#band-rule-plasma-integration)).

### 3.13 The far-field statistics' banded pass

[SEP 23](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0023-far-field-aperture-spectra.md)'s six far-field statistics and
`on_axis_spectrum` are one native pass over the stored state on the Cartesian and line kinds
(`GeneralState::aperture_statistics`, `native/include/solprop_native/response/far_field.hpp`,
`FarFieldPass`), in place of the shared host pass `spatial.aperture_statistics` that `numpy_ref`
keeps as the oracle. The pass has its own flag mask beside `spatial_statistics` (values from 32:
the six names and `on_axis_spectrum`, the `W = 1` slot, which on the Cartesian and line kinds
replaces `spatial_statistics`' serial `axis_spectrum` loop; the radial and planar kinds keep it).

It runs over contiguous **bands** of columns -- whole rows on a plane, blocks of `LINE_BLOCK = 64`
columns on a line -- each writing its row of partials, shape `(n_bands, n_slots, n_omega)`. The
band count is `min(n_units, FAR_FIELD_BAND_BUDGET // (8 n_slots n_omega))` with a 128 MiB budget
(`backends.spatial.far_field_bands`): fixed by the shapes, **never by the thread count**, so the
order of every sum is the same on any pool. A team per band has threads that share its frequencies,
each (band, bin) owned by one thread that walks the band's columns in ascending order (on the host
a team is one thread, so frequency is innermost); then the bands are added in ascending order and
the constant factors applied natively (`epsilon_0 c/2`, the spectral-density factor, the energy
weights of `absorbed_power` and each amplitude's pairing `Re(A conj(G))` with its magnetic closure),
so only the finished statistics cross to the host, `n_omega` values per row. The two backends agree
within the rounding bound of `tests/backends/test_native_far_field.py`.

Every quantity is measured by the medium's axial flux (SEP 34): each squared modulus
is weighted by the real admittance `c Re k_z / omega` of the operator's own root, and
each amplitude is accumulated twice, as `sum alpha W E` and as its closure
`sum alpha W conj(eta) E` (the internal spectrum takes the conjugate admittance). The
admittance is formed per element, from the root the operator uses, never stored as a
column-by-frequency table. The slots (`backends.spatial.far_field_layout`) are the
present ones of `[beam, absorbed x 5, regions..., per aperture (collected, Re and Im of
the on-axis amplitude per polarisation, then of its closure), on-axis amplitude and
closure]`. The last is the `W = 1` slot: `on_axis_spectrum` is formed there, which holds SEP 23's
identity between the two to rounding by construction. `spatial_statistics` reads `on_axis_intensity`'s
spectra from that slot too (`FarFieldPass::axis_spectrum`) and transforms them, on the Cartesian and
line kinds: a sum per bin over every column would otherwise be a thread's serial walk across a whole
state on a device.

The per-element parts mirror the reference's: the radius of `mask_plane_radius` as a protected
function (strict on the host; round-to-nearest intrinsics in a device build), so a hard edge
decides as the reference decides; the weight of `_aperture_weight` (the profile codes, the raised
cosine's early-out, and the exact zeros at `omega <= 0` and beyond the paraxial disc); the half-open
test on the negated stored axes in `aperture_statistics`; and `Re k_z`, the propagating test and the
evanescent clamp from the operator's own `longitudinal_root` evaluation, recomputed per element and
never stored. Two exact shortcuts keep it within a few per cent of a step: a `tanh` weight beyond
`|t| = 22` is exactly 0 or 1 (`tanh` lies within 1.6e-19 of `±1` there, so its correctly rounded
value is `±1`), so the transcendental is skipped, and apertures that share a distance share the
image's distance from the origin (and the radius too when they share a centre). The aperture loop
and the shared radius are gated on the layout's aperture slot: apertures declared in the spec but no
aperture statistic asked for (a periodic `beam_spectrum` sample) evaluate no weight.

The native `Problem` carries the stored axes `spatial.k_x` and `spatial.k_y` and the slot count of
the problem's own request (`spatial.far_field_slots`), which sizes the band partials at construction
(`far_field_partials` in the ledger). The call carries the tables, `(n_apertures, 11 + n_omega)` rows
of the host-formed constants and scale row and `(n_regions, 4)` boxes, which the native
`far_field_tables` row holds with the axes and the packed output. The device path
compiles but is not qualified: its partials live in global memory, not in registers. Measured cost:
about 2.3–2.6 % of one Runge–Kutta step at the sizes of
[benchmarks.md](benchmarks.md#far-field-statistics-pass), paid at save planes and periodic rows only.

**Exact discs and the nonlinear field** ([SEP 53](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0053-exact-disc-far-field.md)).
An `ApertureSet` with `field="nonlinear"` makes the aperture slots reduce
`N = E - exp((z - z0) D) E0` while every other slot reads `E`. The launch field `E0` is held in
`GeneralWorkspace::launch_` (`far_field_launch` in the ledger) and copied from the loaded state by
the session at its start (`Resident::hold_launch`), since the timing probe reloads the state through
`set_initial`. It is allocated at construction when the problem's own request asks for an aperture
statistic of such a set (`spatial.far_field_launch`), and at a run's start when the run's request
(`RunRequest.for_run`) does and the problem's did not; `numpy_ref` takes it in its session's load the
same way. A launch flow that overflows on an active element (a gain medium) sets a device flag in
the accumulate kernel, and the call is refused as a `BackendRefusal` before anything is published. The pass
forms `N` per element inside its accumulate kernel from the separable operator's `D`, the same
expression as `SpatialCoefficients::value`, and never stores it; a separate subtraction pass
measured as much as the reduction on an A40. An `exact` row (profile code 4) reads its weight from
a table `(column, exact row, live bin)`, live bin fastest so that threads over bins read it
coalesced, with the live bins the active ones at positive frequency. The table is allocated at
construction from `spatial.far_field_exact` (`far_field_exact_weights`; zero unless the request
reads an aperture statistic), grown at a call whose request has more exact rows, built on the
device at the first call that needs it -- the disc's transform on the grid's centred positions with a
coefficient-free `far_field_bessel_j1`, one batched Kokkos-FFT inverse 2-D transform per 64 MiB
batch (`far_field_exact_build`), the real part times `(-1)^(ix+iy)` -- and rebuilt only when an
exact row's centre, radius or scale row changes. `numpy_ref` forms the same weights with NumPy and
SciPy in `FarFieldTables`, on the first call that reads them, and holds `E0` in its workspace.

**The plane measure on `native`** (SEP 34, kernel schema 35). `native` measures every spatial field
statistic by the medium's axial flux, as `collect_spatial` defines it, and reads the admittance
`c k_z / omega` from the root the operator uses, per element, with no column-by-frequency table. A
Cartesian, line or planar run's plane measure is its own separable operator (the adapter refuses
another); a radial run packs the entrance's material and transverse squares (the `Problem.flux`
record's `k_squared` and `kperp_sq`, and their residuals `k_squared_low` and `kperp_sq_low`) and, for a medium that varies along z, uploads the material
square as a `"flux"` z table of `n_omega` values, which `spatial_statistics(flags, factor, z)`
evaluates at the statistic's plane. Energy weighs each column and bin by `Re eta`; the on-axis
spectrum pairs the coherent axis amplitude with its closure; the on-axis intensity, peak intensity
and fluence synthesise the closure `G` beside `E` -- on the radial kind through the dense synthesis
of a closure time volume (`statistics_weighted_time`), on the separable kinds through a second
transverse volume (`flux_closure_transverse`, one state's bytes, a row of
`memory_ledger()`) and, for the intensities, the chunk's closure time rows. The largest magnitude
over the nodes fixes the width refusal's normwise budget (`backends.spatial.fluence_budget`). The
closure buffers are allocated at construction when the problem's own request has a local statistic
and, outside any step, when a later request first needs one.

**A separable fluence takes no time transform.** The reference sums `Re(E conj(G))` over `n_t`
samples; by Parseval's theorem that is a sum over the bins the transverse volumes already hold,
weighted one or four as the energy is (`separable_fluence`). Its magnitude, the reference's
`dt sum_t |E| |G|`, would need the samples, so the budget's scale is the Cauchy-Schwarz bound on it,
`dt sqrt(sum_t |E|^2 sum_t |G|^2)`, formed from the same bins. That is never below the reference's,
and equal where `G` is proportional to `E` at the node, as it is across a beam whose admittance varies
little over its band. Only a negative value between the two budgets would be refused by the reference
and read as rounding here.
The axis's fluence, which only a radial width reads, isn't formed.

**A Cartesian plane's widths reduce where the field lives** (`plane_fluence_moments`,
`plane_fluence_trace`). The reference forms them on the host from every node's fluence
(`solprop.spatial.cartesian_fluence_widths`): a centroid, a second moment, and an azimuthal average
of the bilinear interpolant on a few thousand angles per ring, about 3.7 million samples at
768 x 768. Native forms each as a kernel over the fluence it holds, so that the moments and one value
per ring cross, and solprop keeps the rule: `solprop.spatial._fluence_rings` fixes the rings,
and its angles, which depend on the axes alone, are formed once at lowering
(`solprop.spatial._ring_angles`).

**The widths are finished natively** ([SEP 47](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0047-run-ownership.md) §6.4).
`beam_radius` and `fwhm_r` are statistics of the native plan (`Stat::beam_radius`,
`Stat::fwhm_r`), so the native session takes them with no Python finishing,
at planes (neither is periodic-capable). The plan runs the same fluence passes the host finishing
read -- flag 16's block on a radial, line or planar profile, flag 32's moments and the trace on a
Cartesian plane -- and `session_widths.cpp`, a strict translation unit, finishes them as
`backends.spatial.signed_fluence_widths` and `plane_fluence_widths` do, through
`spatial.radial_fluence_widths`, `cartesian_fluence_widths` and `_line_fluence_widths`: the
refusal and its budget, the clamp, the slab's sum over x, the centroid, the rings and the threshold
crossings. NumPy's pairwise summation and `numpy.interp` are reproduced, so a radial, line or planar
width is the host finishing's to the bit on the same passes; a plane's extent is the platform's
`std::hypot`, which may differ from Python's `math.hypot` in its last bit (the session tests hold
it to 16 units of rounding). Refusals are the reference's exceptions and messages
(`_statistics.translated`): a negative lobe the `BackendError`, an invalid profile the `GridError`.

## 4. `native`: the compiled CPU and GPU backend, a second distribution

`solprop-native` is selected lazily as `backend="native"`. It lives in `native/`, outside
`src/solprop`, and is the repository's second distribution: one checkout, one uv workspace
and lockfile, one version from the repository's tags, and a required dependency of solprop,
pinned to that version in the built metadata. A plain `uv sync` builds it editable into the
development environment; `uv run poe check-native` is its gate. No other backend runs on a
GPU: those runs use the native backend's CUDA or HIP build, and the build determines whether the
backend runs on the CPU (OpenMP) or a device. How to build it is
[Building the native backend](../guide/performance/building-native.md); the native rules are in
`native/AGENTS.md`.

The backend depends on solprop's seam: the `PropagationProblem` and `RunRequest` descriptors,
the stage bundles and the march policy, all frozen by `tests/backends/test_driver.py`. A change
to any of them rewrites those tables in the same commit and adds a release-note fragment. The
two packages are released together, and solprop's metadata pins this one to its own version.
`check_build` checks the build's facts and, in an editable checkout, its source digest; it
looks no seam member up, and the binding reads each record through its field table. Since SEP 47 phase 5 the native backend is a resource holder: it lowers the problem,
loads a start (`solprop_native._load`), keeps its Adams march's record and times its trials
(`timing_probe`, `solprop_native._probe`) itself, inherits no step driver, and serves every run
through its session.

**The binding** (SEP 52 §5.3, ADR-079). A backend builds one `_core.Problem`, which carries
every set-once table, guard and geometry (the stage, z and flux tables, the flow guard's
certificate, the controller weights, the low-storage settings), and one `_core.Workspace`
from it for its life. A run starts from one run record, `Workspace.start(run)`: the shared
run records (`solprop.backends.records.RunRecords`), the initial field and noise, a
resume's march state and history rows, the statistics plans, and the monitor's weights and
the edge's tables. The timing probe is `Workspace.probe(start)`, and `diagnostics()` is the
one record of metadata, memory, sizing, planning and crossed bytes, beside the live
`counters()` a run reads at its start and close. Nothing configures a workspace after it is
built. Each C++ record that crosses declares its fields once, beside its definition
(`include/solprop_native/runtime/fields.hpp`), and one converter (`src/bindings/records.hpp`) reads a
dataclass, mapping or tuple into it by that table, refusing a missing or unknown field, a
wrong dtype, rank or extent relation, a strided array and an integer for an enumeration by
the field's path before anything is allocated; `_core.schemas()` exports the tables and a
test holds each Python record to its table. The binding unit only converts, releases the
interpreter lock and forwards: the lease between workspace and session, the coupled-flow
guard and the marches' entry points live in `native::Workspace` (`workspace.hpp`), where
ctest reaches them. Test-only entry points are in the private `_core._testing` submodule,
which promises nothing; `_testing.engines(workspace)` exposes the workspace's engines,
which the tests wrap in solprop's engine protocols (`tests/engine_pairs.py`). The whole
stub, `_core.pyi` with `_core_testing.pyi`, is generated by nanobind's `stubgen`
(`native/scripts/stubs.py`, checked by the native gate).

In an editable
checkout it also recomputes the digest of `native/CMakeLists.txt`, its modules in `native/cmake`
and the C++ under `native/src` and `native/include`, once per process, and refuses an extension built from anything else
(`BuildInfo.source_digest`, ADR-068), which catches a C++-only change too. It records the repository
version it was built at without comparing it, so an editable build stays valid across solprop
commits that leave `native/` alone. Solprop knows only the registry
row and imports the package only when it is selected.

**What is executed is checked once.** The general modal route's optional leaves (the
coupled flow, the moving guide and the others) are executed by both backends in the same
combinations, and the problem's own validation refuses every other by name
({py:func}`~solprop.translate.admission.check_general_route`), so neither backend repeats
the list. A change that
touches `native/` is complete only when the gates (`poe check`, `poe check-native`) and
solprop's lanes are green with the current build installed.

**The fused route.** The backend runs the three field families, the Kerr variants, both
noise and absorber schemes, adaptive/replay/resume, FSAL and hard masking, multimode scalar
and two-effective-component transforms, exact node chunks, taper-scaled matrices,
fine/coarse projection, plasma and its accepted-state stash, weighted controllers and
device-owned statistics, and the radial, Cartesian and planar spatial kinds. Persistent
Kokkos `LayoutRight` views and Kokkos-FFT plans stay resident for a run; one nanobind call
executes all seven stages of a trial and returns fixed-order error partials, with one
additional native pass only for a frequency-weighted controller. Observation remains the
explicit fence and owning host copy. Period-one statistics instead reduce on the execution
space and return one packed scalar transfer. The modal power weight is consumed in the
statistics kernels alone.

General-modal CPU sources share real cubic monomials across output components and
use separate FFT plans for the final partial chunk, aliased onto existing storage.
Kokkos-FFT plans at `FFTW_ESTIMATE` and consumes measured wisdom in the linked FFTW
library, which the workspace seeds before it makes its first plan: a plan made before
its wisdom stays at estimate for the run. One policy (`fftw_seed_effort`,
`include/solprop_native/transforms/fftw_wisdom.hpp`) decides every seed by the transform's shape and
width. Unset, row transforms (temporal, modal, Raman and plasma) are measured on one
thread and left at estimate when threaded, because measured wisdom can select slower
threaded plans; free space's transverse planes are measured at any width. An explicit
`SOLPROP_FFTW_PLAN` applies to every transform at every width: `estimate` keeps cheap
planning, `measure` and experimental `patient` time it. Estimate can still consume
matching wisdom already present in the process; the backend does not clear shared FFTW
wisdom. So `SOLPROP_FFTW_PLAN=estimate` alone does not fix a run's transforms: with
calibration at its default each build loads its own stored plans (below), FFTW uses
them under estimate planning too, and two builds, or one build before and after its
store changed, can run different codelets. Two native runs are expected to agree bit
for bit only with `SOLPROP_FFTW_PLAN=estimate` and with no stored wisdom:
`SOLPROP_CALIBRATION=off` without `SOLPROP_FFTW_WISDOM`, or `SOLPROP_FFTW_WISDOM` set to
a new, empty path. Measured on the crystal line row with a split temporal absorber and
no monitor: under estimate planning alone two builds gave final fields that differed
by 8.2e-16 of the peak in 10 620 of 16 512 samples, each build's result moving with
its own store, and identical fields once neither loaded wisdom. A test that compares bits
between runs states both settings and skips where a wisdom file is in use; one that
compares two runs on one workspace needs neither, since no plan is made between them.
Planning is destructive and precedes state initialization.
The plans runs measure outlive the process, by default (ADR-076). The adapter
(`solprop_native._wisdom`) keeps them by plan key (`fft_plan_key`: kind, sizes,
strides, placement, alignment and threads), each with the wisdom of that transform
alone, in `wisdom.json` in the calibration store's directory of the machine and build
(`<store>/machines/<fingerprint>/`, ADR-074's fingerprint), or as
`<name>.native-<fingerprint>` beside the file `SOLPROP_FFTW_WISDOM` names;
`SOLPROP_CALIBRATION=off` keeps no default file, and the process keeps what it measured
in memory for its later workspaces either way. A run's own planning (the policy's, or
the profile's) is offered the stored plans (`FftPlanning::stored`) and asked to keep
what it measures (`keep`). In `begin_seed` a key the profile holds is planned from the
profile's wisdom; any other seeded above estimate plans *alone*: the
workspace's accumulated wisdom is exported and forgotten, only that key's known wisdom
imported (stored, or measured earlier in this workspace, so a key seeded twice is
measured once; a key to measure starts from what the workspace measured so far, whose
sub-plans it shares), and after the seed (`release_seed`) the transform's own wisdom is exported
into `measured` when the seed added an entry the stored text lacked, or the key is
listed in `reused`; the workspace's wisdom is then imported back over the transform's,
so that a profile's entries win where both hold one. A key left at estimate that the
store holds is not seeded: its wisdom is imported beneath the workspace's for
Kokkos-FFT's estimate plan to take, and it counts as reused. Seeds and their Kokkos-FFT
plans interleave (a workspace seeds several transforms before planning them), so the
wisdom accumulates within a workspace rather than being forgotten between keys; SEP 46's
transaction still forgets it before and after a profiled workspace. After construction
the adapter stores the measured plans not held by the profile, so a profile's winners
are never overridden. Readers take no lock, since the file only ever changes by an
atomic rename; writers serialise on `<file>.lock` (`flock` on POSIX), merge the file's
plans with their own and replace it only when that adds or changes one. A calibration's
own workspaces (given `fft_planning`) and its children (`off`) neither read nor write
the store. The C++ side only converts wisdom to and from text (`export_fftw_wisdom`,
`import_fftw_wisdom` in `fftw_wisdom.hpp`), registering FFTW's threaded solvers first,
since they are part of the planner signature an import must match. Metadata records
`wisdom_loaded` (the file held plans) and `wisdom_digest` (of the plans the workspace
built from wisdom or measured).
Contiguous Raman transforms use the same planning policy, including long doubled
rows and partial chunks. On macOS, NEON FFTW handles serial and long Raman rows;
short parallel power-of-two rows (at most 16384 samples) retain Accelerate. Selection
uses the linked FFTW's codelet family and the plan's dimensions and thread width at
construction. With a local FFTW without NEON, FFTW takes only serial rows of at most 16384
samples and Accelerate the other power-of-two rows (`transforms/raman_fft.hpp`).
The full-chunk Raman provider and task counts, planning seconds, and plan heap growth remain
in execution metadata. General-modal tail views add no field buffers. These choices preserve
explicit transform scaling and the device paths. See the multimode CPU measurements
in [benchmarks.md](benchmarks.md#multimode-cpu-step-costs).

For ordinary CPU DOPRI5 modal trials with an embedded transverse rule, only the
final source projects the coarse rule. Earlier stages use fine-only products,
including the fine rows of existing stacked projection scratch. The final coarse
time buffers remain live until accepted-step scoring performs their FFTs and, for
held field-plasma streams, their spectral assembly. Private readiness flags are
invalidated by a new trial, a standalone source evaluation, reset and closure;
accepted diagnostic values and peaks have separate storage and survive rejection.
The validated seven-stage FSAL method data determine eligibility. Adams, low-storage,
general-modal, dispersive and envelope-plasma paths keep their existing scheduling.
No seam fields, persistent field buffers or arithmetic protections change.

Scalar and declared tensor Raman are native too. Persistent doubled-grid batched
r2c/c2r plans transform one or three real histories per node and a separate
r2c plan transforms one or two effective kernels. The kernel
spectrum is memoised by the exact ordered tuple of stage decay rates and, for multiple
components, their amplitude densities. Tail chunks use persistent plans for
their actual width. The arithmetic is explicitly none-normalised,
`(drive_spectrum * kernel_spectrum) * (1/(2*n_to))`, with `dt_fine` folded into the kernel
spectrum; the kernel has a plan of its own because a Kokkos-FFT plan is tied to its batch
extent. Real/analytic/envelope drives keep the shared contract's `E^2`,
`|E_a|^2/2`, and `|A|^2/2` forms, including real-field THG. The temporal window is applied
after the combined Kerr/plasma/Raman response.

**Envelope plasma** uses two persistent envelope current streams with independent
projected, embedded and spectral buffers. Each channel/chunk evaluates cycle moments and a
fresh population scan; a planned scalar status readback rejects unresolved angular
quadrature before its transforms. On a device the envelope status reduction uses an exact
integer minimum, preserving the first failing sample without changing floating-point
arithmetic. Saved and periodic envelope population statistics recompute the observed
field, independently of the field-plasma accepted-state stash. The
[kernel contract](kernel-contract.md#5-responses-the-compiled-nonlinear-term) specifies
the ordering and memory ownership.

KokkosKernels 5.2.0 supplies ordinary GEMM—not Batched GEMM—for the skinny-by-wide node
transforms. Every build uses the hybrid GEMM provider (`build_info().gemm_provider` is
`"HYBRID"`). Hybrid builds use Accelerate for eligible real transforms on macOS;
OpenBLAS builds additionally use persistent preconverted complex matrices for eligible
envelope transforms. Vendor and Kokkos/FFTW pools are recorded separately and are never
changed inside the extension.

On CPU builds, a scalar radial analytic field uses real GEMM for synthesis even
when the node budget splits the Hankel matrix into chunks. Each chunk aliases its
contiguous matrix rows and the complex samples as interleaved real/imaginary
columns; the final short chunk uses its actual row count. This changes neither
precision nor the discrete transform and adds no packing buffer. In particular,
chunking must not send this field family through the scalar custom synthesis loop
while reporting an interleaved provider. Device dispatch retains its own policy.

On a square map (as many nodes as modes) that product moves to the retained spectrum
(provider `<blas>-retained-interleaved-real`). A real static synthesis commutes with
the temporal transform, so each evaluation gathers once the coarse bins the stage
entry wrote, and each chunk multiplies them as `2 n_omega` interleaved real columns
instead of the padded analytic signal's `2 n_to`, writes each node's retained bins into
the free leading rows of the modal time buffer (whose other bins stay zero: an
out-of-place complex transform leaves its input as it was) and transforms the nodes
(persistent full- and tail-chunk plans). The node
transforms replace the modal ones one for one. The projection mirrors it (provider
`<blas>-retained-interleaved-real` there too): each chunk transforms its nodes' real
polarisation rows forward (persistent full- and tail-chunk plans, writing into the node
field buffer, whose rows are dead between the response and the next chunk's
synthesis), gathers their retained bins and accumulates the packed projection columns
times those `2 n_omega` interleaved columns into a modal accumulator (ledger row
`retained_projection`); after the last chunk the accumulator is scattered into the
projected spectrum at `crop_index_`, and neither the modes' time rows (`projected` is
zero) nor their forward transform exist. The projected spectrum's bins outside the crop
stay zero, which only `projected_to_host` shows. The held radial plasma already projects
after cropping and keeps its own path; runs with an embedded rule's coarse projection
keep the time-domain projection. Runs with an in-stage absorber or a Raman drive (which
read the modal time field), dispersive responses and non-square maps keep both
time-domain products. The paths agree to rounding (a radial filament stage from the
same state to about 1e-15 of its peak).

**Raman on the node pipeline (host builds).** A scalar node field is
`x_j = sum_m S_jm a_m` with a real static synthesis, so its Raman drive (`x_j^2`, or
the cycle average `|x_j|^2 / 2`) is a quadratic form in the modal fields and the causal
convolution is linear. When the `M (M + 1) / 2` unordered modal products are fewer than
the nodes and fit the node drive's leading rows, each product (cross terms doubled) is
convolved once on the doubled grid and every node's convolved drive is reconstructed
from them with `S_jm S_jn`, in place of one drive transform pair per node
(`raman_fft_tasks["products"]` is then nonzero). Three capillary modes at 33 nodes
transform 6 rows instead of 33. Vector states, tensor drives, the general and
dispersive routes and devices keep the node drives.

**On a device.** Non-plasma responses distribute time samples within a node team; plasma
uses the same team shape with a deterministic inclusive scan. Error, quadrature,
weighted-control and statistics partials use persistent fixed-width device reductions. The
geometry selected on a data-centre NVIDIA GPU is response team 256 for `n_to < 8192`,
response team 512 otherwise, and reduction block 512. Persistent packed chunk and tail
matrices let KokkosBlas dispatch exact node chunks through cuBLAS without trial-time
conversion or allocation. cuFFT plans are persistent and explicitly none-normalised.
An NVIDIA GA10x device (compute capability 8.6: the A40, A10, RTX A6000 and RTX 30
series) runs binary64 at a sixty-fourth of its binary32 rate, and there cuFFT's batched
real transforms are slow beside its complex ones. A build for it (`KOKKOS_ARCH_AMPERE86`)
transforms contiguous real rows of n = 2m samples through `RealRowPlan`
(`transforms/fft_plan.hpp`) as m-point complex rows, the standard half-length real
transform, with one kernel forming the spectrum from the complex rows' (or the complex
rows from the spectrum). A batch of at most 64 rows, which would leave most of the device
idle, splits each row by the four-step method; a larger batch takes one batched m-point
transform, the real rows read in place as complex rows, the forward transform's spectra
in one work buffer of the input's size and the inverse's in its output. In a
micro-benchmark of the same kernels on an A40 (2026-12-21), the forward transform of
12 288 rows of 4096, 11 520 rows of 4800 and 1 769 472 rows of 128 took 5.6, 7.7 and
15.3 ms against cuFFT's 8.8, 8.4 and 22.4 ms, the inverse 5.6, 7.7 and 15.4 ms against
9.1, 8.7 and 24.1 ms; pairing two real rows as one complex row of n points was slower
than both (7.7, 10.1 and 25.6 ms forward), its packing a pass more. Batches
under 2^17 samples, odd n and other builds keep the vendor's plans; from there up the
half-length transform was the faster or within 4 microseconds at every shape tried (rows
of 32 to 1536). Its work buffer replaces the work area cuFFT's real plans take at some
lengths: on the A40 (2026-12-22) a crystal line of 1100 nodes by 16 384 samples held 4.5
GiB in place of 5.1, and a 96 x 84 plane by 4096 samples, whose cuFFT plans take none,
4.5 in place of 3.7. Every route's real
rows (the free route's, the crystal's) take the plan, and it agrees with cuFFT's to
rounding (`test_fft.cpp`). The
response column's `if constexpr` blocks carry a capture anchor, because CUDA 13's extended
lambdas otherwise refuse the capture.

Every top-level kernel dispatches through `launch::parallel_for`, `parallel_reduce` and
`parallel_scan` (`native/include/solprop_native/runtime/launch.hpp`). On a device they hint a
functor of at most 3840 B light-weight, which Kokkos passes as the kernel's argument;
Kokkos's HIP default copied any functor of 512 B or more into constant memory, a blit
kernel behind a wait on the previous such launch, which kept the host from queuing a
trial's kernels ahead. A plain range reduction on HIP takes launch bounds of 256
threads with the hint, since Kokkos gives a light-weight HIP reduction its largest block.
CUDA builds pass functors as grid constants and are unchanged; host builds dispatch as
Kokkos does. A kernel in a shared header that several source files instantiate with the
same types is a named functor, not an extended `__host__ __device__` lambda: nvcc keeps
such a lambda's copy and delete functions in per-file static variables, set where the
lambda is constructed, while the link keeps one file's copy of the inline dispatch that
copies it. `device_dense_gemm` was such a lambda, and on a Release CUDA build for
compute capability 8.6 every radial run called a null copy function in its first step
([#815](https://github.com/LupoLab/solprop/issues/815)).
`native/ci/check_lambda_tags.py` fails a CUDA build's object files on an extended lambda
that more than one of them holds.
The device Adams passes hold a trial's phi-functions and history in registers,
dispatched on its order and width (one to eight samples): indexed per-thread arrays live
in scratch memory. An accepted Adams step ends without a fence on a device, whose
execution instances are its one stream. A device holds the two held plasma currents'
fine and coarse rows in one buffer that one plan transforms.

On a device an elementwise Adams trial's source evaluation runs in a graph region
(`graph::Region`, `native/include/solprop_native/runtime/graph.hpp`). The region's launches, its
device-to-device copies and its transforms go through `launch::parallel_for`,
`graph::deep_copy` and `graph::execute`, which key each operation by its kind and the
value bytes of its policy and functor, or of its views, plan and scalars. The first trial
captures them into a CUDA or HIP graph; a trial whose keys all repeat in order issues
nothing and launches the instantiated graph, which saves the device about a microsecond a
kernel; a trial that departs re-captures from the first difference. A key leaves out a
type's padding, which the region zeroes on the stack, and the host pointer that nvcc's
wrapper of an extended `__host__ __device__` lambda appends to its captures. Reductions,
scans, vendor GEMM, team launches with level-1 scratch, functors Kokkos would stage in
constant or global memory, work on another stream, copies to or from the host and loaded
Kokkos tools disable the region for the workspace's life, as does device work that
bypassed the wrappers (found in the capture before the next operation is skipped). The
header states why a matching key replays exactly what the trial's own launches would do.
Host builds call Kokkos's and Kokkos-FFT's own functions through those names and compile
none of it; `SOLPROP_NATIVE_DEVICE_GRAPH=OFF` does the same on a device.

A trial's per-stage scalars (with a Raman run's stage rates and densities and a compensated
Adams trial's rate weights) live in one packed buffer of two slots and cross in one copy a
trial from a ring of eight pinned host buffers (`Kokkos::SharedHostPinnedSpace`), the ring's
reuse waiting for the space to drain; an Adams trial's step scalars fill slot 0 and its
sample's slot 1, and the stage views turn to slot 1 for the source
([SEP 39](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0039-native-adams-march.md) §6.7). A radial analytic field's node
chunks take the interleaved real GEMM on a device as on the host, and a square radial
analytic map synthesises and projects its retained spectrum there too (the gathers, the
pad and the scatter a thread per element, the chunk's padded rows zeroed first): each
product covers `n_omega` complex columns rather than `n_to`, which halves the binary64
work that bounds a radial trial. On free space the split-step collar acts on the stored
transverse-spectrum columns (every build), and a device forms its factor once a step per
sample. A free-space envelope's collar transforms those columns in place, a block of rows at
a time, through no coarse buffer; the transform's normalisation goes with the factor. A
free-space envelope whose material response is the Kerr term alone, with one
polarisation, on a time grid the spectrum fills (`n_t = n_to = n_omega`, the crop the
identity) takes its stage core on a device through one rank-3 transform of the scratch
volume each way, forming the polarisation in place between them, instead of the chunks'
transposing pack and crop and their temporal transforms. On a device the stage holds that
scratch as `(y, x, omega)`, the state's own order, so the transform keeps frequency
contiguous and the stage's input and fold stream beside the registers. Every other pass
over the scratch forms its own input in `(omega, y, x)`, and an in-stage absorber keeps
that order for the stage too. The rank-3 plans share one work area with the planes'
plans, of the whole state's size; solprop hands the engine the bytes the device has left
for it (`transform_work_limit`, issue #991), and where the rank-3 plans need more they
are not held and the stage takes the chunks' path. Without rank-3 plans the planes'
batched transforms keep within `plane_work_limit`. cuFFT's work area for the whole
batch is either a few bytes a plane or the state's own size, by the plane's size and in
no simple pattern: on an NVIDIA A40 it is small at every size tried up to 480 points a
side and at 512, 576, 625, 729, 750, 800, 900 and 1024, and a full state at 500, 540,
600, 640, 648, 720, 768, 864, 896, 960, 1000, 1080, 1152 and 1280; rocFFT needs none.
Past the limit the plans are made for a slab of the scratch's planes, the largest whole
division of them that fits, and `transverse_execute` runs them slab by slab. At 768 ×
768 points and 384 bins on that A40, eight slabs took 3.417 s an interval against
3.409 s for the whole batch and 2.95 GiB less, and the field after six intervals was
the same to the last bit; forced on an AMD Instinct MI325X at 256 × 256 points and
27 648 bins, slabs of an eighth and a sixty-fourth of the planes took 3.92 and 3.90 s
against 3.88 s. The state crosses the seam once
at a load and once at an observation, straight between the memory space and the NumPy
buffer.

Scalar-only declarations on vector Raman problems are refused by the problem's own
validation (`TranslationError`) before any backend sees them. The backend refuses, on a
device build, z-tabulated operators or prefactors and the TDSE response, before field-sized
allocation (the CPU build runs them, §1). Supported mixture density, pre-ionisation and Raman decay paths
cross as stage scalars; z dependence alone is not a refusal.

**The general modal route** is a second execution path beside the node pipeline
(`src/response/general_modal.cpp`, `GeneralModalSource`), exactly as it is one in `numpy_ref`
(§2). Per node chunk: the coarse-grid synthesis of the record's Cartesian components from
the complex map `S`, placed into a zeroed fine spectrum; one complex inverse transform to
the analytic signal; the rank-four contraction on the real field or on the analytic
signal, as the record's `model_id` declares, with the component count a template
parameter -- on the real field the reference's symmetric contraction (each node's
coefficients formed once per team), on the analytic signal the dense one; the six symmetric pair histories on the doubled axis through the engine's Raman
FFT provider (vDSP on macOS) and their two delayed tensors; one real forward transform of
the real polarisation (on an envelope grid, one complex forward transform of the complex
polarisation, with no doubling on the way in); and the projection with `Q`, accumulated over chunks, times
`-i omega`. The synthesis, the instantaneous contraction and the projection are team
kernels over contiguous samples and bins, every sum in the reference's order. On a device
the projection is its own kernel — whole teams, the rows split across threads and their
partial sums added in thread order — so its summation order is fixed per build but is not
the host's, and a device answer agrees with the CPU build's to rounding, not to the bit.
The lab-frame input, the in-stage absorber, the prefactor and the interaction picture are
the engine's existing code; the coarse channel spectra, times the pad scale and the
analytic doubling, are written by the existing stage-combination kernel. Views, host-map
release and plans happen at construction; the `general_*` rows join
`memory_ledger()`. The adapter derives the per-node tensor, the form, the chunk and the
delayed maps with solprop's shared derivations (`solprop.translate.general`,
`solprop.backends.node_chunk`), so the
arrays are the reference's own, and refuses every combination the reference refuses by
name before allocating. A general modal run's statistics are solprop's `collect` on the
observed channel field with the basis metric.

**Moving maps.** The problem's validation admits moving maps beside their connection's
flow, and the adapter packs each stage's `transform_weights`; the engine uploads every
Chebyshev coefficient of both maps once, finds each stage's section on the host when a
trial's weights are loaded, and before each stage's source combines that section's `n_deg`
terms in a named team kernel (one team per map row, the row's bins its vector lanes, the
terms summed in order from zero, `GeneralModalSource::combine`) into the two maps the
synthesis and projection read; nothing is allocated in a trial, and the ledger adds the
weights (`general_map_weights`).

**The coupled flow** (`src/response/coupled_flow.cpp`, `CoupledFlowAction`) executes the
constant-Schur and frozen-residual sections, every section the translation builds. The
adapter uploads each section's eigenbasis
(`solprop.translate.coupled.schur_eigenbasis`: `W`, `Y`, the eigenvalues and the route per
bin, with the Schur factors of the bins routed to scaling and squaring) once at
construction, and `CoupledFlowAction::form_actions` forms every stage's and the whole
step's pair in one launch parallel over the active bins — `W exp(+-l Lambda) Y`, or the
reference's scaling, series and squaring on a routed bin, a repeated fraction copied — and
measures the whole step's `norm(U) norm(U^-1)` per bin by Jacobi rotations on the Gram
matrix; the adapter checks the squaring limit before and the certificate after, with the
reference's allowance and words. §3.9 has the algorithm and the reason for its gate. Per
stage the engine carries the state and the stage sum forward (`U u + h U sum a_ij k_j`, as
the reference's `stage_input`), writes the source into the flow's drive, adds
`exp(-dPhi) R_s(z_i) lab` for a frozen-residual flow (the residual combined from the
stage's nonzero `flow_weights` over the held terms, minus the step's frozen block), carries
the drive back by the inverse action and accumulates; the accepted update takes `U(h)` of
the state, the solution and the error sum, the old norm on the unmixed state. A zero stage
fraction is flagged and not applied; FSAL is off on a flow. The `flow_*` rows join
`memory_ledger()`, zero on every other route. Admission is solprop's shared translation
check, the delayed response's limit included; native adds none of its own.

**The hybrid planar kind** runs on the same engine: columns `(p, k_y)` go to `(p, y)` rows
by a one-axis y FFT, a node chunk holds whole y rows, and the slab rule synthesises and
projects them in team kernels with each sum in increasing order; each column's operator
subtracts its channel's `kappa_sq` last. Ten fixed steps agree with `numpy_ref` to
1.2e-14 to 6.6e-14 against bounds of 2.5e-11 and more, and thread counts agree within
those bounds.

**The crystal route** ([SEP 8](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0008-quadratic-crystal-optics.md) §6.4 to §6.9)
runs on the CPU build and on a CUDA device build, on field grids, under the Runge–Kutta
march (fixed or under a controller, weighted or not) and the low-storage march, with its
absorbers, its twenty statistics and the mask-share warning, the boundary monitor and
the absorbed-energy account, which a resumed start continues. A device build on another
backend refuses the route by name (below). Its source is
`CrystalSource` (`src/response/crystal.cpp`), and its stage is `trial_crystal.inc`,
dispatched from `evaluate_stage_source` after the separable branch and before the
modal stage.

- A crystal problem has a transverse grid without the separable operator
  (`Problem::has_transverse_grid()` true, `has_separable_operator()` false). The plane
  wave is a 1 × 1 grid.
- The stage input is `exp(delta_i D)` times the stage sum, stored through the field map
  at `1 / (n_x n_y)`.
- Per node chunk the pass packs the spectra at `1 / n_t`, applies a real inverse
  transform, contracts with the laboratory tensor (and the Kerr term, compiled in only
  when `chi3` is non-zero), applies the fine time window and a real forward transform,
  and crops.
- The finish writes `exp(-delta_i D)` times the prefactor, the window and the projection
  on the mask, and zero off it.
- *Live planes.* At construction `CrystalSource` derives its live bins
  (`live_bins()`, `crystal_live_bins`) from `crystal.admitted`: the smallest run of bins
  holding every admitted sample (every bin when the mask is empty or admits nothing). A
  bin no column admits is a dead plane: its input is exactly zero (the field map and the
  state are zero off the mask, which `require_crystal_source` checks for the map) and
  the finish reads nothing there. The node pass, the absorbers' term and the split
  transform, pack and crop only the live bins, zeroing the other fine bins each chunk;
  dead bins between live ones stay in the run, which keeps one transverse plan pair and
  contiguous traversals at no more than the full pass's cost. The readers of a whole
  volume still get every plane: `mask_sums` crops and forward-transforms every bin (a
  forward transverse plan over every plane exists only when some plane is dead, and is
  planned at estimate, unseeded: it runs once a sample of the mask's sums or an
  off-mask split, and measuring it cost about as much as the live pair), and
  `apply_split` writes back and transforms every bin unless its caller passes
  `off_mask = false`, which the step does unless the absorbed-energy account is held
  (the account's off-mask energy reads the volumes at every bin); its pack and temporal
  transforms cover every coarse bin either way, and its backward transverse transform
  the live planes only (its input, the split step's own, is zero off the mask). The
  public `transverse(direction)` takes the live planes backward (dead planes must be
  zero on entry, as the real-space synthesis leaves them) and every plane forward. With
  no dead plane the plans and extents are the full pass's. Every writer of the volumes
  must leave their dead planes zero.
- *Host stage tiles* (`trial_crystal.inc`). On a host build the stage input and finish
  (and their absorbing twins, and the low-storage pass's input and fold) run over tiles
  of 16 transverse nodes by 32 bins of the live run (`crossing_tiles`, edges at
  `live_bins().first + 32 k`). A tile gathers its samples, forms the propagators for
  the samples of M in one vector pass (SLEEF `sincos`, and `exp` only when some sample
  of the run has `Re D != 0`), and scatters; a run of bins with no sample of M is not
  touched, so the state, stage rows and registers stay exactly zero off M. The finish
  folds the solution and error weights into the same pass. The element kernels remain
  as the test oracle (`_testing.crystal_scalar_propagators`), and the low-storage fold's
  for the device; the two agree within a few ulp a sample (the vector maths' rounding).
- *Held propagator.* The step's whole propagator `exp(h D)` lives in
  `whole_propagator_`. A stage whose node is the whole step reads it instead of forming
  its own; on lossless D a stage stores its `exp(delta D)` there for the next stage of
  the same node, and the last stage writes the whole step's if its node is not the
  whole step (`crystal_held`). `crystal_held_delta_` names what the view holds; the
  element path resets it.
- *Conjugate finish.* On lossless D (|exp(i theta)| = 1 on M) the finish takes
  `exp(-delta D)` as the conjugate of the held `exp(delta D)` rather than forming it.
  Off M D may be lossy: the finish's select on M discards what it forms there, and the
  held view must stay finite off M (it does while `Re D <= 0` off M; see `reuse_fsal`).
- *Thread-count dependence.* The low-storage pass's fold sums its tiles in a
  `parallel_reduce`, so its partial sums (and the stiffness indicator) depend on the
  thread count and the tile order, within SEP 25's rounding allowance for reordered
  reductions. The Runge–Kutta stages do no reduction and are independent of it.
- *Node blocks (host).* On a CPU build the node pass, the in-stage absorbers' timed
  term and the mask's sums run in per-thread blocks of `B` nodes instead of chunks:
  each thread takes the next block from a shared counter (dynamic scheduling) and runs
  its pack (with the zeros of the dead coarse bins and the fine gaps), inverse
  transform, contraction (or the absorber's product, or the mask's fine sums after the
  forward transform), forward transform and crop on its own rows, with no barrier
  between the stages. The transforms are one single-thread FFTW plan pair (seeded as a
  one-thread row transform: measured under the default policy), executed on each
  thread's rows with FFTW's new-array functions, every thread's rows padded to 64 bytes
  so that they share the plan's alignment (checked with `fftw_alignment_of`). The pair is
  over a full block's `3 B` rows and is the only one: a short last block and the
  absorbers' term (two rows a node, in blocks of `floor(3 B / 2)` nodes) run it too,
  transforming at most one block's spare rows, which hold earlier finite values and
  are never read. Measuring a pair costs the transform length's planning whatever the
  rows, so each further pair would cost about as much again at construction. `B` (`crystal_node_blocks`) is the most nodes whose rows,
  `3 B (16 (n_to / 2 + 1) + 8 n_to)` bytes, fill half of one core's L2
  (`core_l2_bytes`: sysfs on Linux, glibc's `sysconf` where sysfs does not answer,
  `hw.perflevel0` on macOS, `GetLogicalProcessorInformation` on Windows, 512 KiB where
  none answers), at least 4 and at most `ceil(nodes / threads)`; `floor(nodes /
  threads)` where the ceiling leaves fewer blocks than threads; and `floor(chunk /
  threads)` where every thread's block would exceed the node chunk, which bounds the
  nodes held at once, planned or given. The threads are the process's kernel width
  (`thread_policy().kernels`), not a workspace's: the blocks are decided once, from
  the extents, that width and the cache (`crystal_host_blocks`), never from a CPU
  execution record. solprop_native's lowering gives them to the problem
  (`Problem::Crystal::host_block`, `host_buffers`; both 0 for the chunked pass), the
  backend decides them before its first lowering and carries them through a stage-2
  rebuild, and the source takes them as given, running them on its response
  instance at the pass's samples: a narrower instance than the buffers leaves the
  counter to spread the blocks over fewer threads, a wider one idles. A record given
  to a backend, refined in stage 2 or refreshed between the check and the build
  moves the pass's speed only. The host takes the blocks where
  there are at least as many blocks as threads and they fit in the chunk, and the
  chunked pass otherwise: with fewer nodes than threads (a plane wave's one node),
  where blocks would idle threads the chunked pass's threaded transforms use, and
  with a chunk smaller than the threads. The pass holds `min(threads, blocks)`
  blocks' rows, in place of the chunk's, and the ledger's `crystal_node_buffers`
  counts them. The driver's memory check counts native's host node buffers at the
  nodes the pass will hold, from the same decision (`crystal_host_nodes`), unpadded
  (the ledger adds under 64 B a buffer, 16 B a block of mask sums and the counter),
  and at the chunk where the native package does not load. A scan worker builds its
  own simulation, so its check and its lowering both read the worker's width.
  The mask's sums are kept a block
  each and added in block order, so they do not depend on which thread ran which
  block. The pack and crop of both forms (and of the absorbers' term
  and the split) walk the nodes innermost, one contiguous run of the plane-major scratch
  a (component, bin), where tiles that step a transverse plane a row alias into the
  same cache sets on power-of-two planes. The chunked pass's tasks are sized by the
  elements they touch: a run of at most 256 nodes over enough consecutive bins to
  touch at least 4096 elements, so that at one node (a plane wave) a task is a
  bin-contiguous run and a short run does not leave each task too little work. The split step keeps its chunked rows (run
  once a step, on the coarse grid). A device build keeps the chunked, tiled pass.
- The first-same-as-last stage is recycled, so a step evaluates the pass six times;
  under the split-step scheme it is not, and a step evaluates the pass seven times.
- *The in-stage absorbers* (the node collar under both schemes; the temporal absorber
  under `"nonlinear"`, which the lowering states in `Problem.Crystal.temporal_in_stage`).
  The stage is then a pair of sibling kernels (`CrystalAbsorbingInput`,
  `CrystalAbsorbingFinish`), chosen at host level; the kernels above are not edited and
  run unchanged without an absorber. The input also writes both branch amplitudes at
  `1 / (n_x n_y)` into two absorber volumes. `CrystalSource::evaluate_absorber` forms
  the term on them at the laboratory nodes: backward transverse transform; per node
  chunk a pack at `1 / n_to`, a real inverse transform of length `n_to`, the product
  with `-0.5 * absorber.fine`, a real forward transform and the crop, to which the
  collar's `-0.5 * node_rate` times the untransformed node spectrum is added; forward
  transverse transform. The rates are power rates in 1/m, so an amplitude takes half.
  The finish adds the term to the prefactor, window and projection inside the same
  `exp(-delta_i D)` (the term takes no prefactor), on the mask, and stores zero off it;
  the exponential is formed only on the mask.
- *The split step* (the temporal absorber under `"split_step"`). `split_step`
  dispatches a crystal workspace to `crystal_split_step` before the free route's
  per-column pass, which this route never takes. After an accepted step of length `dz`,
  the workspace's `CrystalSplitInput` writes the state, masked and scaled by
  `1 / (n_x n_y)`, into the absorber volumes. `CrystalSource::apply_split` applies the
  backward transverse transform, per node chunk packs at `1 / n_t`, applies a real
  inverse transform of length `n_t`, multiplies by `exp(-0.5 * absorber.coarse * dz)`
  (so the energy at a time sample falls by `exp(-rate * dz)`), applies a real forward
  transform, then the forward transverse transform. The workspace's
  `CrystalSplitOutput` stores the result on the mask and zero off it. The factor is
  formed at each call from that step's `dz`. The collar is not applied in the split.
- Both schemes run under a controller. Under the split the adapter passes the split
  collar's occupancy record at setup, as on every route; the crossing limit clamps a
  step only through a bound monitor, on both backends.
- *The weighted controller.* `PIController(weights=...)` is lowered as on every route
  (`stepper.weighted_controller`): the weighted norm reads the residual the crystal's
  accept already writes, over the norm mask, and the ledger's `weighted_control` row
  holds its per-bin scale and per-column partials, `8 n_omega + 8 n_columns slots` B
  with `n_columns = 2 n_modes`. A weight on a bin outside the norm mask changes
  nothing. Under the low-storage march, which takes no norm, the weights are accepted
  and do nothing, as on the reference.
- *The low-storage march* (`general/trial_low_storage_crystal.inc`; SEP 24). The march
  is RK4 in the midpoint interaction picture, four evaluations of the pass a step, on
  a schedule. Each pass synthesises its register at `1 / (n_x n_y)` (the state `A` for
  the first, the stage register `C` for the others), runs the node pass and, under an
  in-stage absorber, the absorber term beside it, and folds the source (the
  projection times the prefactor and the window, plus the term) into the registers on
  the mask, writing exactly zero off it. The crystal holds its stage register on
  every kind (`low_storage_stage_register` is true): a statistic between steps
  overwrites the scratch, so the next pass cannot read its input from there, and the
  ledger holds `register_accumulator` and `register_stage`, 32 B a sample each, and
  none of the Runge–Kutta march's views. The lowered `low_storage_tiled_input` is
  admitted and ignored: the crystal pass keeps its own layout. The flows are
  `exp(h_t D / 2)` of the dense constant operator. Tabulated (`"tabulate"`, and
  `"auto"` on a host build) they are one volume, the ledger's `propagators` row, 32 B
  a sample, built when the schedule's key changes: once on a uniform schedule, again
  when the step changes. Recomputed (`"recompute"`, and `"auto"` on a device) they are
  formed in the fold from the step's own intervals and nothing is held. More than one
  flow volume is refused by name (`stepper.low_storage_flows`): a constant operator
  never holds a second. The two modes agree within the rows' rounding bound and not
  to the bit on a vectorised host, where the table's exponentials are the vector
  maths' and the fold's the scalar ones. The metadata names the resolved mode and no
  Runge–Kutta march. An in-stage collar beyond RK4's interval 2.785 is refused at
  construction by the translation's `validate_run`, the reference's text.
- *The statistics* (SEP 8 §6.5 and §6.6; `general/statistics_crystal.inc`,
  `session/statistics_crystal_plan.cpp`). The plan of `Route::crystal` evaluates the
  route's twenty names at the saved planes (`ADMITTED_CRYSTAL_STATISTICS` in
  `solprop_native/_statistics.py`; in C++ the one table `crystal_statistics` of
  `session/statistics_plan.hpp`, which gives each name's id and width and which the
  plan's validation, the packing and the evaluation all read). Eleven are finished from
  whole-plane sums: `energy`, `branch_energy`,
  `energy_window`, `beam_spectrum`, `spectral_flux`, `branch_spectrum`,
  `region_spectrum`, `product_margin_share` and `absorbed_power`; `analytic_flux`; and
  `absorbed_energy`. Every sum is `K sum w_c w_b |a|^2` with `K = epsilon_0 c / 2` (the
  plan's intensity factor), `w_c` the mode's column weight and `w_b` the bin weights the
  adapter lowers from `fourier.energy_weights` on the coarse time grid: on a field grid
  `dt / n_t` at bins 0 and `n_omega - 1` and `4 dt / n_t` between, in s. Spectra take the
  one prefactor of `fourier.spectral_density`, `2 dt^2 / pi`, at every bin. Device
  kernels form the branch sums per bin, one row per region (the half-open box on the
  stored `q`), the energy per column and the energy in band off the mask; the host
  finishes every statistic from one call of them an evaluation, and `energy` alone
  takes its own reduction. A state that holds a value that is not finite is refused
  before any statistic reads it, with the reference's text and class: it lists the
  names asked and the route's kind (plane-wave, line or Cartesian crystal). The
  carrier is the energy, one reduction a reading when `energy` is not asked. With no
  name asked (a warning level alone) no such check is made, and the mask diagnostic
  refuses the state with its own text. A delivered value that is not finite is refused
  by name too, "the crystal statistic {name} is not finite at this plane", as the
  reference refuses it; a width's NaN where the fluence defines none and a mask
  share's `+inf` where nothing is on the mask are delivered on both backends. A
  finite state whose energy sum overflows is refused by native as a state, where the
  reference refuses the values that overflow.
- *The time-domain statistics* (`general/timedomain_crystal.inc`): `peak_power` (two
  values, one a branch), `peak_power_window` (two a window, window-major) and
  `peak_power_total`. Per chunk of columns a pass packs the analytic signals of a
  transverse electric component and of the magnetic component it pairs with, of one
  branch, of the branch-summed field or of a window's gated branch, on the `n_t`
  coarse samples, transforms them with the monitor's plans and adds
  `±(1/2) sum_c w_c Re(e conj(h))` to a power row: `(3 + 2 n_windows, n_t)` rows in
  W, W/m or W/m² by kind, of which the host takes each row's maximum, a NaN
  included, which is then refused by name as a value that is not finite. The magnetic
  map
  (`CrystalMagneticMap`) reads the axial root `k_z = -Im D + beta1 omega` on the mask
  and `inverse_mu0 / omega`, from the lowered `beta1` and `inverse_mu0`
  ([kernel-contract.md §2](kernel-contract.md)). The peak is taken after the column
  sum, and `peak_power_total` is the flux of the summed field, not the sum of the
  branches' peaks. A plan with the total alone costs two transform passes a reading,
  `peak_power` four, both six, and each window four more. A run's start
  forgets the rows and the windows of the start before, and its binds set its own, so
  a later run on one backend takes other windows or fewer statistics as the reference
  does; two plans of one start that ask `peak_power_window` over different windows
  are refused. A row no bind of the start planned reads NaN.
- *The real-space statistics* (`general/realspace_crystal.inc`). `on_axis_intensity`
  and `on_axis_spectrum` sum the columns with the lowered `on_axis` weights (the phase
  of each column at `x = y = 0`, unconjugated; exactly 1 on the plane wave) into four
  rows over frequency (`CrystalAxisRows`: `E_x`, `E_y` and the closure `Z0 H_y`,
  `-Z0 H_x`, with `Z0` the lowered `impedance`), then two transforms to the coarse
  time grid for the intensity, and the bins' weights over the frequency step for the
  spectrum. `peak_intensity`,
  `fwhm_r` and `beam_radius` synthesise the field at the laboratory nodes, a chunk at
  a time, through a fourth component volume (`CrystalNodeSynthesis`), and reduce each
  node's intensity over time to its peak and its fluence; the widths are then formed
  on the host from the nodes' fluence by the free route's width rule, whose
  requirements the bind enforces. `peak_intensity` is the largest peak over every
  node, not the peak at the node of largest fluence. A plan
  refuses `fwhm_r` and `beam_radius` on the plane wave, whose one column has no
  transverse profile, as the reference does.
- *The mask diagnostic* (`CrystalSource::mask_sums`, `response/crystal.cpp`; functors
  `CrystalMaskFine` and `CrystalMaskColumns`). It is the reference's
  `CrystalPass.mask_shares`: one evaluation of the nonlinear polarisation on the fine
  frequency grid, summed below the band, above it, in band off the mask and on the
  mask, in the pass's own buffers (no allocation, no ledger row), and
  `mask_shares` is the four ratios `[below/on, above/on, off/on, on/total]`
  (statistic id 45). It refuses a `column_weight` that is not uniform and a band that
  is not one interval.
- *The bind and the warning.* A session refuses plane statistics until
  `NativeBackend.bind_crystal_statistics(mask_warning=...)` was called, as the
  reference does. The level is `None` or a number: with a number the session takes the
  diagnostic at every observed plane, the launch of a fresh run included, whether or
  not `mask_shares` is planned, and warns once a run at the first plane whose off-mask
  ratio exceeds it; a diagnostic that is not finite is a `BackendError`. The driver
  binds at the head of the guarded start, before the session is built
  (`driver/run.py`, and the scan's launch statistics), and calls
  `forget_crystal_statistics()`, public on both backends, when the bind or the start
  fails, so that a refused run leaves no level behind; the session's close forgets it
  too. While a session runs on the backend the binding is that session's, and the
  call forgets nothing. A level bound while a session runs whose plan lacks `mask_shares` is refused.
- *The boundary monitor* (`general/monitor_crystal.inc`). The power is the reference's
  `crystal_monitor_power`: per node chunk of modes, the one-sided spectrum of both
  branches on the mask, times `f_b / n_t` (`f_b` = 1 at bins 0 and `n_omega - 1`, 2
  between), in a complex row of the `n_t` coarse samples, one backward transform, then
  `P(t) = (1/2) sum_c w_c sum_j |z_jc(t)|^2`. `P` carries no `epsilon_0 c`: its time
  sum times `epsilon_0 c dt` is the energy. `bind_monitor`, `monitor_reading` and
  `split_sums` dispatch to it on a crystal problem, the reading is in the watch's
  layout, and `watch::Monitor` is unchanged, so the record, the warning, the stop and
  the crossing limit (a clamp under a controller, a refusal on a fixed schedule) are
  the other routes'. With a split collar's occupancy bound the reading ends with the
  state's content per walk-off bucket: `|a|^2` per mode and bin over both branches,
  with the column weight and no frequency weight.
  `analytic_flux` is `epsilon_0 c max_t P`, from the same power pass, whether or not a
  monitor is bound. A monitor the reference does not admit on the route (a transverse
  edge, column weights other than the tables', another grid kind) is refused with the
  reference's reason (`crystal_monitor_refusal`).
- *The absorbed-energy account* (`general/ledger_crystal.inc`), kept only by a run
  whose plan holds `absorbed_energy`. A channel's power is
  `-epsilon_0 c sum w_c w_b Re(conj(a) T)` over the samples on the mask, `T` the
  channel's term of `CrystalSource::evaluate_absorber`, which already carries
  `-0.5 * rate`; so the factor is `epsilon_0 c`, formed as `2 K`, not the energy's
  `epsilon_0 c / 2`. Powers are energies per metre of propagation (J/m³, J/m² or J/m
  by kind), the account's sums energies. The node collar and an in-stage temporal
  absorber are integrated by a trapezoid over each accepted step with that step's own
  `dz`. Under the split the temporal channel takes the masked energy before the split
  less the finished state's energy, and `mask_after_split` records the part of it that
  the mask removed after the factor. This removal is of the real signal; the monitor's
  split sums are cycle-averaged, and the two are never merged.
  `NativeBackend.metadata()` reports the account as `absorbed_energy` in the
  reference's keys (`node_collar`, `temporal`, `mask_after_split`, `start_powers`,
  `interpolated`), with `interpolated` always `False`, exactly when the last started
  run kept it. Before any run native reports no such record, where the reference
  reports zeros; the driver strips the key from a run's opening record on both. A
  timing probe's reload starts the account again, so the record is read before one.
- *The transform providers in `metadata()`.* On the line and the Cartesian grid
  `synthesis_provider` and `projection_provider` read `"kokkos-fft"`, the crystal
  source's own transverse plans. The plane wave's one node plans no transverse
  transform, and there native reports neither key
  (`NativeBackend._node_transform_providers`); every other route reports both.
- *Where the hooks sit in a step.* All run on the host between kernels, each behind one
  test, and none runs for a rejected trial: the finish is the accept on native.
  1. The load (`set_initial`) starts the account at zero from the loaded state's
     powers, at every load, a probe's reload included, unless the start carries a
     resumed record (below): the load's launch then continues that record, its start
     powers as recorded and not recomputed, and consumes it.
  2. The finish of an accepted step, the Runge–Kutta march's and the low-storage
     march's alike, reads the account's end powers on the state being finished, before
     its mask and its split (`crystal_account_end`), and adds the step's trapezoids.
  3. In `crystal_split_step`: the monitor's split sums (when a monitor with a split is
     bound) and the account's energy before, both on the state as the step left it,
     each applying the mask itself; then the split's input, transforms and factor; the
     account's energy off the mask, on the volumes after the factor and before the
     mask that ends the split; the output; and the account's energy and powers on the
     finished state, which are the next step's start powers.
  4. A monitor reading and a plane's statistics read the committed state.
- *A resumed start continues the account* (SEP 8 §6.6). The record a run saves at a
  plane travels in a resumed start's ledgers. The session validates it as the
  reference does (`backends.records.absorbed_energy_record`) and, for a resumed start
  of a run that keeps the account, hands its three energies and its start powers to
  the workspace in the start (`RunStart.crystal_account`,
  [kernel-contract.md §1](kernel-contract.md)); `Workspace::start` gives it to the
  state between the account's bind, which would clear it, and the load, whose launch
  continues it. A fresh start and a run that keeps no account drop a record they
  carry, as the reference does, and a timing probe ignores it. A record either backend
  wrote resumes on the other. A resumed run of fixed steps is the unbroken one within
  the steps' bound and the account's, rounding in size: of the order of 1e-15 of the
  peak field and of the run's energy in the cases measured. Under a Runge–Kutta pair
  native is not held to the bit, since it evaluates again the stage the unbroken run
  recycles (a load clears the recycled stage); with an absorber or collar inside the
  stages the bits differ. Under the low-storage march on a host build, with the
  transforms' plans pinned, it is the unbroken run to the bit: the table is keyed by
  the step's position in the whole schedule, which a resumed request keeps, and the
  march recycles no stage. `numpy_ref` is the unbroken run to the bit under a
  Runge–Kutta pair. Under its low-storage march it is held to rounding only: the first
  pass multiplies the state and the flow in an order that depends on whether an
  observation holds the state, which differs at a start resumed through the driver.
- *Cost of the hooks.* A run that asks for no account and binds no monitor pays
  nothing in a step. While the account is kept, each accepted step pays one absorber
  term and one reduction per channel held in-stage; under the split it pays three
  energies and the finished state's powers. The monitor's split sums add one power
  pass per accepted split step. Each reduction returns a host value, so on a device
  build an accepted split step pays one host round trip for the monitor and further
  synchronisations for the account. These are read from the code; they have not been
  timed. Of the device builds, a CUDA build runs the route for a user and a HIP build
  refuses it.
- *The account is not an energy balance of the stages.* The account records what the
  absorbers remove. For a run whose one absorber is the split temporal absorber, the
  temporal channel less the energy the march lost, `E(launch) - E(end)`, is exactly the
  sum over the steps of the change the stages themselves make to
  `U = K sum w_c w_b |a|^2`, and that change is not zero on every problem. SEP 8 §4.4 makes `U` the stages' invariant for a field that vanishes
  where `W(t)` is below one, `W` being the window the pass applies to the polarisation
  on the fine time grid (`n_to` samples), and for a Kleinman-symmetric tensor. With the polarisation windowed, `P -> W(t) P`, and `P_i = dV_3/dE_i` for the
  cubic interaction-energy density `V_3` of a fully symmetric tensor (so
  `E . P = 3 V_3`), the identity of §4.4 gives
  `dU/dz = -int dA dt (dW/dt) V_3(E)`: a pulse that overlaps the window's ramp
  changes `U` at third order in the amplitude, and for a symmetric tensor a field clear
  of the ramp changes it not at all. The Kerr term gives the same form with the quartic
  `V_4`, so fourth order. A tensor that is not Kleinman-symmetric has no `V_3`, and its
  non-symmetric part adds a second term trilinear in the field. Measured
  on the reference on the line row with a split temporal absorber, whose launch is
  delayed onto the ramp and whose test tensor is deliberately not symmetric: the
  change is the same to 1 % at 8, 16 and 32 steps (3.87e-17, 3.83e-17 and 3.83e-17
  J/m), so it is not integrator error; divided by the cube of the launch's amplitude
  scale `s` it is 3.87e-17 J/m at `s` = 1 and rises to 1.519e-16 J/m at `s` = 1e-3, a
  cubic leading term with higher orders of the opposite sign; at `s` = 1e-2, without
  the Kerr term, 1.25e-16 of 1.51e-16 J/m remains when the tensor is replaced by its
  symmetric part; with the delay removed, so that the pulse is off the ramp, no cubic
  part was found on this row, the non-symmetric tensor's share included, and a quartic
  one remained (that is the row's result, not a rule: the non-symmetric term is not a
  derivative of the window, and nothing above makes it vanish for a pulse clear of the
  ramp); with χ⁽²⁾ and the Kerr term off it is zero to rounding. At the row's own
  launch it is 5.8e-8 of the account. The split of the cubic part between
  the window and the tensor is read from that one substitution, not evaluated term by
  term. So a test closes the account against `E(launch) - E(end)` only with an
  allowance (`test_the_account_s_removal_is_native_s_own_energy_loss`, at `s` = 1e-2):
  a margin of two times the cubic coefficient measured on its row, 1.52e-16 J/m, times
  `s^3`, plus the rounding of the energies. Its premise, asserted on the reference
  with the same margin, is that the reference's own change at that launch is positive
  and at most the allowance. A run's `absorbed_energy` is not expected to equal its
  loss of `energy` more closely than this change.
- The checks (`require_crystal`, `require_crystal_features`) are an allow-list that
  names each refused field and its value. `require_crystal_absorbers` holds the node
  rate and the temporal rates finite and not negative, refuses a collar on the plane
  wave, and holds the absorber group consistent with `temporal_in_stage`. `Re D` must
  not be positive off the mask, where `exp(+delta D)` would overflow.
- *Refusals: one function a feature.* Each feature the route does not run is refused
  by name from a function of its own, so that building the feature changes that
  function alone. At a backend's construction `_refuse_crystal_route` refuses an
  envelope grid, a device build whose backend is not among `_CRYSTAL_DEVICES` and the
  multistep march. `_CRYSTAL_DEVICES` holds `"cuda"` alone, so `_refuse_crystal_device`
  refuses a HIP build, whose kernels are compile-checked only and have never run on a
  device; the refusal names the build and gives a CPU or CUDA build, or
  `backend='numpy_ref'`, as the remedy. A host build is never refused there. Where a
  request is lowered,
  `crystal_refusal` refuses an envelope grid, a
  multistep march, dense output and a lattice, then asks
  `_crystal_statistics_refusal` (periodic statistics, and each name outside
  `ADMITTED_CRYSTAL_STATISTICS`, which is every name of the route) and
  `_crystal_monitor_refusal` (above). At a session's start, and not at a timing probe,
  `_refuse_crystal_resume` refuses what the reference refuses of a start's account
  record, in the reference's words and order: a record written at an interpolated
  plane, incomplete or not finite, whether or not the run keeps the account; then a
  resumed start of a run that keeps it with no record
  (`backends.records.NO_ABSORBED_ENERGY_RECORD`). The native state refuses a record
  handed to a problem on another route, by name. The workspace repeats the checks for a start that bypasses
  the adapter (`Workspace::refuse_crystal_run`: a lattice, dense output,
  `refuse_crystal_statistics`, `refuse_crystal_monitor` for a transverse edge). The
  driver refuses earlier and in the user's terms (`driver.routes.crystal.native_refusal`,
  §9), and it resolves a backend left at `"auto"` through the registry
  (`resolved_backend`), so `"auto"` is native on this route with no fallback: the
  refusal of a run native does not take says what `"auto"` resolved to. A test scans
  the native sources and holds the route's names to the one table
  (`tests/backends/test_native_crystal_names.py`).
- Sixty-three rows of the parity catalogue hold it to `numpy_ref`
  (`tests/capability_routes.py`). Thirty-nine are field rows
  (`tests/backends/crystal_rows.py`): twenty at one linear application, one
  evaluation, one step and eight steps, and nineteen absorber rows that hold the
  in-stage term at one derivative, and both schemes at one step and over their
  schedules, with rows whose mask differs from the band and a row of unequal steps.
  Eighteen are statistics rows (`tests/backends/crystal_statistics_rows.py`), each
  asking all its statistics at once: they hold the whole-plane statistics, the analytic
  flux and the account to `numpy_ref` at the launch and after the steps, each statistic
  within a bound derived from its rung's field bound. Three of the eighteen are
  compared over a run and at its last plane as well, with the
  driver's boundary monitor bound. Six more rows
  (`tests/backends/crystal_remaining_rows.py`) hold the time-domain statistics, the
  real-space statistics and `mask_shares` in the same way, three of them over a run
  too: a line, a 9 × 12 and a 37 × 42 Cartesian grid, a plane wave, a line under the
  split scheme, and a line whose supplied state puts a share of the polarisation off
  the mask, which the launched rows do not. Their bounds are per element where a
  statistic's elements differ in scale, and each row carries a guard that a state
  displaced by the bound moves the statistic by more than the bound. The catalogue's
  march binds no monitor on the other rows; the monitor's power, readings, split
  sums, occupancy and record are held by the route's own tests (`tests/backends/test_native_crystal_monitor.py`), one
  of which marches adaptively with the statistics, the account and a monitor whose
  crossing limit binds.
- *On a device* (`tests/backends/test_native_crystal_gpu.py`, the `gpu` lane) the same
  catalogue rows run against `numpy_ref`, rung by rung, at a bound that is the larger of
  the CPU budget and the device's rounding envelope; four of them run again with the
  node chunk left to the device's planner. A CUDA build passed that module's rows on an
  NVIDIA A40, with the route as installed and nothing patched. Compared with
  `numpy_ref` on the device:
  - the catalogue's rows, all on fixed schedules: the field at every rung, the
    statistics, the account and the monitor's record;
  - the low-storage rows under each propagator mode (`"auto"`, `"tabulate"`,
    `"recompute"`), with the table built under `"tabulate"` alone;
  - on each weighted control row, one error norm: that of the second attempt from the
    entrance, reduced on the device;
  - five of the seven resumed control rows, the low-storage one among them, each
    continued on the device from the field and account record the reference saved.

  Held on the device without the reference: the ledger's rows, a statistic evaluated
  twice, a controller's weights under the low-storage march, which change the run by
  no more than its rounding bound, and the memory check
  (`tests/backends/test_native_crystal_memory.py`), which refuses a run one byte short
  of its bound and runs it at the bound, under a Runge–Kutta pair and under the
  low-storage march with `"auto"` and `"tabulate"`. The free figure of that test is
  injected; no test exhausts a device. Two runs through `Simulation.run`, one with the
  backend named and one left at `"auto"`, are checked to finish with their planes
  saved and compare nothing.

  Compared on host builds only:
  - an adaptive march, weighted or not: its step decisions, its end field, its
    statistics, account and monitor. At the device's envelope the premises of the
    comparison do not hold, and two correct builds may decide a step differently;
  - a resumed start under the split temporal absorber (the two resumed rows with a
    cutoff), whose premise fails at the device's envelope;
  - a resume from a record a device run wrote, on a device or on the reference, a
    resume through a file and the driver, and a timing probe before a resumed start.
    The record's restore is host code;
  - the route's tests beside the parity rows: the low-storage fold exactly zero off
    the mask, a step without a source equal to the whole propagator, the account and
    the monitor under the low-storage march, the stiffness indicator, and a weighted
    run's account under the split.

**The dispersive electronic response** (`src/response/dispersive.cpp`, `DispersiveResponse`;
[SEP 6](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0006-dispersive-nonlinearity.md)) runs on every route
`numpy_ref` runs it, with the structure of §3.11 route by route: the fused node
path (one or two components), `SeparableDispersive` on the Cartesian free-space, line and
planar routes, and `GeneralDispersive`, held by `GeneralModalSource`, on the general modal
route (one to three Cartesian components). What is the native backend's own:

- **Layout.** The adapter lays the leaf out as `dispersive_terms_layout` does (the leaf's
  groups, each group's filtered fields and products, each output term's multiplier and
  factor, the sector's `Π₊` and factor in the multipliers), and the engine runs it inside
  the stage.
- **Weights.** Every route weighs its channels by one rule (`DispersiveWeights`): `ε₀ γ₀ ρ`
  per channel, a symmetric mixture's filter rebuilt by `mixture_filter`'s arithmetic
  (channel order, two square roots, one at a vacuum), the polynomial group's pair weights,
  all only when the stage's densities differ from the last rebuild's.
- **The fused path.** A functor forms the products in the leaf's sector at each chunk's
  nodes and multiplies them by the collar; the projection GEMMs take them to both rules'
  columns, each chunk's columns of the scaled projections packed once a stage; one batched
  forward transform and a landing kernel add the weighted spectra after the stage's own
  forward transform. Alone, the response takes over the stage's transforms (§3.11). A
  coupled wall flow beside it carries each stage's input, the source being
  the fused path's own.
- **The separable routes** hold the filtered fields and one node slot (symmetric) or two
  (polynomial) on the planar route; free space's inverse transform writes the filtered
  fields straight into the product blocks. A lone symmetric response always filters the
  chunk's spectrum in place: the in-stage absorber is a pass of its own there.
- **The general route** keeps its inverse transform's `1 / n_to`, which the response
  applies to what it reads (a power of two).
- **Order and memory.** Every kernel is a fixed-order loop inside one output element;
  views and plans are made at construction, and seven `dispersive_*` rows join
  `memory_ledger()`, zero on every other problem.

**CPU-build arithmetic choices.** Each is a speed choice that moves an answer by rounding
at most:

- **GEMM without a vendor BLAS.** A `HYBRID` build with TPL BLAS off (the reference build)
  would send eligible real synthesis and projection to KokkosKernels' generic
  `KokkosBlas::gemm`, whose team kernel copies 24 x 16 and 16 x 64 blocks through
  scratch and dominated a small capillary trial. `native_order_gemm` (`gemm.hpp`)
  keeps its per-element arithmetic exactly — each 16-deep inner block an FMA chain from
  zero, the blocks added in order to a total that starts at zero, then `alpha * total`
  or `beta * C + alpha * total` — in 8 x 128 (or 4 x 128) register-blocked tiles; a
  native test compares it with `KokkosBlas::gemm` within the GEMM rounding bound over inner
  lengths below, at and past one block, partial tiles, both `beta` and row subviews, so
  the kernel's blocking and order are free. Vendor-BLAS and device builds use
  `KokkosBlas::gemm`.
- **Small transforms on one FFTW thread; larger ones by shape.** A modal or spatial plan
  whose real side holds fewer than **8 192** samples per execution (32 768 on macOS; the
  execution record's `fft_threshold`; `SOLPROP_NATIVE_THREADED_FFT_MIN_SAMPLES`
  overrides it) is made on a one-thread execution instance, because below that a
  threaded FFTW plan only costs time: the threshold is a speed threshold. Above it a
  batch takes a thread per `fft_thread_elements` samples, at most one a row unless its
  rows are `fft_long_row` long, when it may take the medium width
  ([transforms by shape](benchmarks.md#transforms-by-shape-and-one-forward-pack)). FFTW's planner may choose a transform's factorisation by
  the thread count (a two-column 256-point inverse took radix 4 with 64-point leaves at
  three and four threads and radix 8 with 32-point leaves at others), which moves ten
  realistic steps by at most 8 u: within the transform's rounding bound, so it constrains
  nothing. This threshold and the stage threshold switch only on the operating system
  (`builtin()` in `native/src/solprop_native/_execution.py`, keyed on `platform.system()`
  being `"Darwin"`, where a spinning team of at most `SPIN_MAX_TEAM` threads divides them by
  `SPIN_DIVISOR`, ADR-073): Windows and linux-aarch64 builds take the values
  measured on x86-64 Linux (Cascade Lake and Zen 3), which have not been measured on
  those platforms ([#328](https://github.com/LupoLab/solprop/issues/328)).
- **One stage phase.** `sum_t dPhi_t Phi_t` is needed three times per stage (the
  combination, the finish and a flow's residual) over up to 306 terms on a varying guide;
  a vectorised kernel forms it once into `stage_phase` (a ledger row) in the same
  per-bin order, and the whole step's at the last stage.
- **The residual's zero weights.** A frozen-residual stage combines only its non-zero
  `flow_weights`, listed per stage in `set_trial`: a zero weight adds an exact zero to a
  sum that starts at `+0`, so skipping it moves nothing (tested with padded zero terms).

**Build profiles.** A plain build of `solprop-native` is the **local** build: it links a
vendor BLAS behind KokkosKernels, found at configure time — Accelerate on macOS; on Linux
MKL when oneAPI's `MKLROOT` (or `SOLPROP_NATIVE_MKL_ROOT`) names it, else OpenBLAS; cuBLAS
or rocBLAS in a device build — compiles for the build machine (`Kokkos_ARCH_NATIVE`) and
keeps checked IPO, so `HYBRID` sends the eligible real transforms to vendor DGEMM.
`SOLPROP_NATIVE_BLAS_VENDOR` or `SOLPROP_NATIVE_BLAS_LIBRARIES` overrides the order and
`SOLPROP_NATIVE_ENABLE_TPL_BLAS=OFF` keeps the native-order GEMM; with no BLAS found the
build falls back to it with a warning rather than failing. `SOLPROP_NATIVE_PROFILE` names
the other two builds. `DISTRIBUTION` is the build for wheels that run on other machines
(ADR-034): it compiles for a CPU baseline, `x86-64-v3` on x86-64, `apple-m1` on Apple
silicon and `neoverse-n1` on Linux aarch64, which the package checks against the
processor before it loads the extension (`solprop_native/_cpu.py`: `/proc/cpuinfo` on
Linux, then NumPy's `__cpu_features__` on x86-64, and a refusal if neither answers;
`IsProcessorFeaturePresent` on Windows). The x86-64 wheels hold a second extension
at `x86-64-v2`, built by `native/ci/build_variant.py`: `select_variant` takes the first
build the processor meets and registers it as `solprop_native._core`, and
`SOLPROP_NATIVE_CPU_VARIANT` names a lower one, for tests and comparisons. On a processor
below a wheel's floor,
`resolve_name("auto")` raises the package's refusal as a `BackendError`; it loads
that pure-Python check by path and runs it, so it neither imports the package nor
starts its runtime, and the two refusals are one check. An explicit
`"native"` raises the refusal at import. It links Accelerate on macOS; on Linux an
OpenBLAS 0.3.34 that the build compiles with OpenMP and the extension's own compiler, so
that BLAS and Kokkos share one OpenMP runtime and one thread pool (selecting its kernels at
run time; `solprop_`-prefixed symbols, through KokkosKernels' `F77_BLAS_MANGLE`); in the
Windows wheel the same OpenBLAS built static on LLVM's `libomp`, the runtime of its Kokkos
and FFTW ([Releasing and the native wheels](releasing.md)), and in a Windows build
without it the `scipy-openblas32` OpenBLAS (`scipy_` prefix). Each is carried in the
wheel. At import the package fits a host OpenBLAS to the Kokkos pool, as
[CPU performance](cpu-performance.md) records (a pthreads OpenBLAS held to one thread, an
OpenMP one capped at the Kokkos thread count, unless the user sets the BLAS's own thread
variables); `build_info().blas_thread_policy` records which. `REFERENCE` (no vendor BLAS, no
machine-specific code) is the gate's tidy and sanitizer build. `build_info()` records
`build_profile`, `cpu_baseline` and `blas_selection`. A vendor BLAS sums in its own order
and a CPU target may contract multiply-adds, so the builds' answers agree to rounding, not
bitwise, and every build is held to the same parity bounds against `numpy_ref` and the same
rounding bounds between repeats and thread counts. No build carries numerical pins
([SEP 25](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0025-rounding-level-reproducibility.md)): `REFERENCE` keeps its name for
its tidy and sanitizer role only. A rename of a seam member the adapter reads is caught by
solprop's frozen tables (`tests/backends/test_driver.py`), which move with the seam.

## 4a. `mlx`: retired

[SEP 33](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0033-single-precision-mlx.md)'s experimental single-precision
backend for Apple GPUs was retired, unused, by
[SEP 47](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0047-run-ownership.md) §6.6, before the driver hierarchy it inherited
was restructured. `backend="mlx"` raises `BackendError`, as any name that is neither
backend does. Single precision went with it (ADR-077): every backend computes in binary64. SEP 33 keeps what it measured.

## 5. JAX: evaluated, not adopted

A JAX backend was measured against the since-retired `numba_cpu` backend at the step level
on the RDW and CtC problems: its out-of-place transforms, unrequestable multi-accumulator
reductions and materialised dtype promotions lost the small RDW step by about three times
while it was slightly ahead on the Raman-carrying CtC step, and under the production pattern
of many concurrent single-thread runs `numba_cpu` had twice its throughput. So JAX stays
evaluated-only (ADR-002), and the compiled path, CPU and GPU, is the native package.

## 6. Transform placement

`native`'s temporal and modal row transforms run out of place between persistent views, and
its transverse and slab transforms in place on the transverse scratch; nothing is designed
around either. An out-of-place FFT reads A and writes B and an in-place one reads
and writes A — the same byte count — so the saving appears only if out-of-place forces a
copy back. At solprop's sizes what matters is **cache
residency**: a field of 64 KiB–2 MB with its plan tables and the propagator factors stays in
L2 across a stage only if the working set is small.

## 7. Benchmarks

`benchmarks/` holds the performance tracking suite (see [benchmarks.md](benchmarks.md)):
complete runs of representative problems, each in its own process, recorded per hardware
set in `benchmarks/history/`. Every performance claim in this document must point at a measurement recorded
under [benchmarks.md](benchmarks.md#reporting-a-performance-claim)'s rules or be marked as
an estimate.

## 8. Memory ledger

Every backend reports `memory_ledger()`: buffer name → bytes, including transform work areas.
On a device the transverse and rank-3 plans' shared work area is the row `transform_work`,
and `fft_plan_device_growth` is what the device lost across planning besides it. The
in-stage absorber's chunk rows (`absorber_spectrum`, `absorber_time`) are held only with
an in-stage absorber.
A test asserts which entries are field-sized, that everything is named even when empty, and
that the total is within the documented budget for the standard cases.

**The native Adams march** (ADR-060, [SEP 39](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0039-native-adams-march.md)).
`native` steps `Multistep()` itself, in either formulation, and replayed schedules: the
record `_NativeAdamsMarch` hands the native state solprop's `MarchPolicy` (and a replay's
schedule) once, and the session's native march runs attempts on the resident engine --
stage scalars and tables evaluated natively from the run's uploaded expansions, the
trial, the decision, the accept, and the boundary monitor's checks
([SEP 45](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0045-native-rk-march.md) §4.8) -- to each event, the session
holding the march's state natively (SEP 47). The decisions are compiled without contraction in their own translation unit,
so that they round as solprop's do; within one build the two marches take the same
steps. The host marches are no longer execution modes ([SEP 47](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0047-run-ownership.md)
§6.3): the environment variables `SOLPROP_ADAMS_MARCH`, `SOLPROP_RK_MARCH` and
`SOLPROP_RK_ROWS`, the backend's `adams_march` keyword and, in phase 5, the test
interface that replaced them (`_ADAMS_MARCH`, `_RK_MARCH`, `_RK_ROWS`) and the
transitional bridge it sent a run to are gone; every native run is the native session's.
Their diagnostic purpose is served by the identical-input decision traces
(`tests/backends/adams_traces.py`, `rk_traces.py`), which hold the native marches to
solprop's decisions on the same readings, and by comparison with `numpy_ref` under the
SEP 25 bounds. Every representation the translation
forms is read by the native stage tables (a z table on CPU builds only, which device
builds refuse), so no admitted run has stage rows the host forms; a problem stripped of
its representation's leaves is refused by name at admission (`host_rows_refusal`).

**Resident Adams storage.** `native` allocates dense-output storage only when
`interpolate_planes=True`. For maximum predictor order `q`, its ordinary resident
history owns `2 (q + 2) + 4` complex field volumes, plus the norm's small scalar arrays.
Dense output adds `q + 2` slope volumes and four saved fields; a varying operator's
compensation adds `3 (q + 2) + 3` volumes, and `q + 2` more with interpolation.
All required buffers are allocated before stepping. This changes storage, not the
method or its maximum order. The [Cartesian memory investigation](benchmarks.md#resident-adams-storage)
distinguishes these allocations from process peak RSS, host copies and FFT workspaces.

**No admission check.** Nothing compares a run's memory with the machine's before the
backend allocates ([ADR-065](decisions.md)). A backend allocates and first-touches its
buffers at construction, so a run that doesn't fit fails there, with `MemoryError` or
killed by the kernel or the scheduler; `Simulation.estimate` reports the constructed
ledger's total. Scan workers are still bounded, from measured RSS and
the ledger ([scans](../guide/workflows/scans.md)), and so is TDSE's atomic storage, by
`TDSEExecution.memory_limit`. On the general modal route memory is dominated by the dense
maps and the resident E/H reference, `16 Q C M n_omega` bytes per map and up to 14 such
maps on a constant guide on every backend (`native` holds two natively; the other twelve
are the Python-owned record). The user-facing account is
[Execution resources](../guide/performance/resources.md#memory).

**The low-storage march** ([SEP 24](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0024-low-storage-interaction-picture-runge-kutta.md))
holds no stage, accumulator or propagator-pair row: `numpy_ref`'s ledger
(`reference_base_memory`, method-aware) names the state, `register_accumulator` and
`register_stage`, the transverse scratch on the free kinds and, tabulating, the flow
table in `propagators` (one volume of `exp(h D / 2)` on a constant operator, the step's
`P` and `Q` on a varying one, nothing when recomputing). On a Cartesian grid that is five
field-sized volumes tabulated and four recomputed, one more with the `modified` noise,
against 13 to 16 for the Runge–Kutta march and 20 to 44 with the Adams history.
The native backend runs it on register kernels
holding none of the Runge–Kutta march's buffers -- `GeneralWorkspace` then
allocates no `stages_`, `solution_`, `error_`, `residual_`, `recycled_`, `advanced_`,
`whole_propagator_` or `stage_inverse_` -- and elides the stage register on the
Cartesian and line routes without an in-stage collar (`low_storage_stage_register`):
four volumes tabulated, three recomputed. Its ledger's march rows (the state, the
registers, the flows counted by `low_storage_flows`, the transverse scratch) are the
reference's. Recomputing on a modal or general route, `native` forms the flows
per element from the phase terms and holds none, so no flow or exponent is a transient
outside the ledger. The
native state refuses what its folds cannot read: an elided stage register beside an
in-stage absorber, two flow volumes on a separable geometry, and a step reusing a
constant operator's table it has not built since the field was loaded (solprop's rules
never ask for any of them).

**The far-field pass** (§3.13) holds `far_field_partials` on the native backend, the band
partials, `8 n_bands n_slots n_omega` bytes, which its `memory_ledger()` counts and so
`Simulation.estimate` with it. Exact apertures add `far_field_exact_weights`,
`8 n_exact n_live n_x n_y` bytes and the live-bin tables, and `far_field_exact_build`, the build's
batch of 2-D transforms; nonlinear apertures add `far_field_launch`, one field volume (SEP 53).
`numpy_ref`'s reference pass allocates per call.

**The crystal route** ([SEP 8](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0008-quadratic-crystal-optics.md) §6.8).
`numpy_ref`'s ledger names the crystal rows on every route, zero off a crystal route
(`crystal_ledger`, `CRYSTAL_LEDGER_ROWS` in `numpy_ref/crystal_pass.py`), and zeroes the
generic pass's rows on one, since the crystal pass allocates none of them. Per sample
(one column at one frequency): `crystal_scratch` 48 B, the component-major scratch, on
which the transverse transforms run in place; `crystal_projection` 32 B, the two-branch
projection; `crystal_absorber` 32 B, the in-stage absorber term held beside the pass, when
one acts; and the route's held arrays, `crystal_tables` (the field map 48 B, the mask
1 B and the per-column and per-frequency vectors), `crystal_operator` 96 B (the constant
`D` and its expansion coefficients) and `crystal_prefactor` 64 B (the table's
coefficients and the compiled constant). `crystal_node_buffers` is the chunk times
`crystal_node_bytes(n_to, kind)`, on a field grid `96 n_to + 48 (n_to // 2 + 1)` B: the
source pass's three field components, six products and three polarisation components,
and its three fine spectra; the absorber term's own node buffers (at most 48 `n_to` B,
47.5 measured on the plane wave at a chunk of one node) are smaller and never live
beside them. On an envelope grid it is 288 `n_to` B, 36 `n_to` reals (18 complex)
against at most 34.4 measured (two nodes, `n_to = 348`); the mask diagnostic's
node loop holds 32.0 and the absorber term 8.3. The
node-chunk planner sizes a crystal problem's chunk by the same function, not by the
free route's two-component inventory. `tracemalloc` holds one stage's absorber term and
evaluation within the pass's rows and one state volume (the returned derivative), plus
tens of KiB of NumPy buffers (`tests/backends/test_crystal_memory.py`). Not in any row:
the launch (`problem.initial`, 32 B per sample), which the problem holds for the whole
run, as on every route, and the off-mask diagnostic `CrystalPass.mask_shares`, which
runs outside the stage (§2). Measured on the test builder's grids, the route's held
arrays with the launch are 241 B per sample; the design-time model
`crystal.crystal_memory` counts the operator as 96 B and has no prefactor or pass
projection row, and SEP 8's Phase 1 report compares the two (with the model's earlier
32 B operator). `crystal_split_transient` is what the finish of an accepted step holds
under the split scheme beside the masked state: on a line or a Cartesian grid the state
in space and its transform back, 64 B per sample; on the plane wave the coarse time
signal of each branch and its product with the absorber's factor, `2 * 2 n_t` values a
column (8 B each on a field grid, 16 B on an envelope grid); 0 without a split step.
The transforms' own temporaries, about as much again, are not counted.

*The memory check has two halves.* `crystal.construction_memory(n_columns=, n_omega=,
backend=, integrator=, device=, n_t=, n_to=, propagators=, node_chunk=, kind=)` is the
host's half, which `Simulation.from_crystal` checks against the machine's memory limit
before it builds a table, and again when settings are assigned to a built simulation. It
is a lower bound of rows the run holds whole at one time: the translated rows (the held
arrays above, the simulation's launch state and the problem's copy of it, 273 B per
sample, `total`); the run record's axial wavenumbers `k_z` (16 B, `record`), which the
simulation's metadata forms before the backend is built and keeps to the end of the run,
on every backend and build, and which the translation alone does not hold; and the
resolved backend's march beside them (`run`). On `numpy_ref` that is the stepper's
registers, `32 (s + 2)` B per sample for a pair of `s` stages (288 B for seven) or 64 B
for the low-storage march, and the pass's scratch, 48 B: 625 and 401 B per sample with
the record; and, given `n_to`, the pass's node buffers at the chunk, the twelve fine
signals it holds per node while it contracts (the three field components, the six
products and the three polarisation components), `96 n_to` B a node on a field grid and
`192 n_to` B on an envelope grid, where the carrier, `16 n_to` B, is held too. Traced on
a 64 × 64 grid at 1025 bins (chunk 2048, `n_to` = 4096), the reference run's peak lies
inside that contraction under both marches, beside the march's registers: 1203 B per
sample under a seven-stage pair against the bound's 817, and 755 B under the low-storage
march against 593. On a native CPU build it is the march, `32 (s + 8)` B per sample
(480 B for seven) or, under the low-storage march, `32 (4 + propagators)` B (the state,
its two registers, the operator `D` and the propagator volumes its table holds: 128 B
recomputing, 160 B with the one table), the scratch and the pass's field map, 48 B
each, and the column mask, 2 B (a byte for each branch row of a column, in the ledger's
`masks`): 867 B per sample with the record under a seven-stage pair, 515 B under the
low-storage march recomputing and 547 B with the table; and the pass's buffers and the
monitor's rows at the node chunk, `3 ((n_to/2 + 1) 16 + 8 n_to) + 32 n_t` B a node.
`construction_memory` counts the node rows at `node_chunk`, here and nowhere else. The
driver passes the chunk the backend will plan, which it reads before it translates
anything, from the grid's counts and the settings' execution options
(`node_chunk.crystal_planned_chunk`, the crystal branch of the host plan
`plan_node_chunk` makes: 2048 of the 4096 nodes of a 64 × 64 grid at `n_to` = 4096 under
the default budget); where the budget cannot hold one node it counts one, and the
backend refuses the run. The driver passes `propagators` as the native backend resolves
the mode (`driver.routes.crystal_memory._native_flows`): 1 under `"tabulate"`, and under
`"auto"` on a host build, 0 otherwise. An integrator of `None` counts the least march
the backend runs, the low-storage one with no table, so that a caller that does not know
the integrator never over-counts: 401 B per sample on `numpy_ref` and 515 B and the node
rows on a native host build. On a device build (`registry.device_build`) the march, its
column mask and its node rows lie in the device's memory and the host's half is the
273 B and the record's 16 B, 289 B; `CrystalReport.memory_device_march` then names the
march the device's half counts, and is `None` on a host build. The device's half is
native's own (`solprop_native/_memory.py`): `crystal_device_bytes` sums
`construction_memory`'s native rows at the chunk the backend chose from the device's
free memory, which it passes as `node_chunk` (the march, the scratch, the tables and the
column mask, 578 B per sample under a seven-stage pair, 226 B under the low-storage
march recomputing and 258 B with the table, and the node rows at that chunk), and
`crystal_device_refusal`, whose message names the march counted, compares it with
`_core.available_device_memory()` (no figure read as zero) before the backend builds its
workspace, on a device build only: a CUDA build's run reaches it, and a HIP build is
refused by the route first. Both leave out alignment, plans, statistics and transients,
so neither refuses a run that would fit. Measured on a
64-column line and a 37 × 42 grid at 129 bins, a reference run's traced peak was 1.23 to
1.46 times its bound, and a native run held 1.09 to 1.43 times its bound at its saved
planes, under a seven-stage pair and the low-storage march.

*The output's fields are counted at the run's start*, 32 B per sample a plane (the two
branch amplitudes, complex128; `ConstructionMemory.plane`). They are a row of their own,
`ConstructionMemory.output` (`construction_memory(output_planes=)`), outside `bound`,
which stays the figure of the run's arrays; `with_output` is `bound` and that row.
Construction, and the re-check of settings assigned later and before translation, do not
know the output and compare the bound alone, for every kind of simulation: they count
no output row. The start of the run is the only place a run is refused for its output:
`driver.routes.crystal_memory._check_output_memory`, which `Simulation._execute` calls
before the backend is selected or built, counts the output it is given against the limit
construction read, for the saved planes the run has left (on a resume, those after the
file's next plane): a `MemoryOutput` holds every kept plane in its field block to the
end of the run, `32 k` B per sample for `k` kept planes; one that does not take exported
fields (`_takes_exports = False`) is handed each as a new array and copies it into its
row, `32 (k + 1)` B; a scan's capture is counted by what it says it holds
(`_Capture.held_fields`): a copy of each of the `s` planes it selects and the plane being
written, `32 (s + 1)` B; where it selects none but the run keeps fields for a reduction
(a custom reduction that reads fields spools the run to a file, one plane at a time),
the plane being written, 32 B; and none where the run keeps no field; a file, a
callback, or another store with its own `save`, `_append` or `_stored_field` is counted
with the plane it is writing, 32 B, which is all a file or a callback holds, while what
another store keeps is its own code's choice. Every output is counted with none where no
plane left keeps its field. A store that takes exports and overrides another method
(`save_exported`, `field_destination`, `_allocate_fields`) is still counted as a
`MemoryOutput`, whatever it keeps. A run whose bound exceeds the limit is refused at
construction; one whose bound fits and whose output does not is refused at its start by
its own message (`DriverError`), with the bound, the kept planes, what holds them, the
figure and the total, and a remedy the run admits: keep fewer fields or write to a file,
or, on a scan's point, keep fewer fields in the scan. A backend left at `"auto"` is
named as that, and nothing falls back to another. Only `Simulation.run` and the runs it
makes (a scan's points among them) pass the run stage: `run_problem` called directly,
and a `SimulationRunner`'s runs (which the crystal route refuses), are not checked for
their output. `CrystalReport` states `saved_planes`, `kept_planes` (`None`, with
`output_refusal`, where the run will refuse the settings' field planes),
`memory_samples`, `memory_plane` and `memory_kept_fields` (what an in-memory output
holds for these settings, `kept_planes` times `memory_plane`), and prints them as its
`output` row: what the start of the run will count, in memory and in a file or callback.
What is still not counted: the transients, the transforms' plans and the statistics, a
noise phase stored beside the fields (none on this route, which has no noise model),
the plane observer's copy of a plane, and, on a device build, the host copies the
workspace build holds (below).

*What the host's bound leaves out on native*, measured on an arm64 macOS CPU build
(Apple M5 Max, 64 GB, four threads, the allocator's cache of freed large blocks off,
`MallocLargeCache=0`) on a 64 × 64 Cartesian grid at 1025 bins, through
`Simulation.run` with a plain `MemoryOutput`, under a seven-stage pair and the
low-storage march with its table, at the automatic node chunk (2048 nodes), in B per
sample above the process's memory after its imports:

- once the workspace is built, the bound plus 2.5 to 2.8 B, and through a run whose
  saved planes keep no field (`fields="none"`) the bound plus 2.7 to 3.0 B: small
  objects, the transforms' plans and the ledger rows beyond the bound's (the scratch's
  padding, the tables' window and the monitor's power);
- at each saved plane that keeps its field, the `MemoryOutput`'s row of its field block
  (32 B per kept plane, held as the output; the session exports into that row, so a
  plain `MemoryOutput` holds no second copy): the run's peak was the bound plus 34.9 B
  with one plane kept (`fields="planes"`), plus 66.7 B with two (`fields="all"` on the
  entrance and one save plane) and plus 194.8 to 195.1 B with six, the run stage's
  `32 k` and 2.7 to 3.1 B. A file or a callback holds instead the export of the plane
  being written until its batch is acknowledged, and an output class that does not
  take exports holds that export beside its stored copy;
- while the workspace is built, the lowered problem's host copies of the field map
  (48 B), the operator (32 B) and the sample mask (1 B), 81 B, which the workspace
  uploads and releases before it allocates the march's views: on a host build they
  stand beside the 273 B translated and the record alone, below the bound;
- during translation, the temporaries of the response compilation and the validation,
  up to 50 B above the 273 B translated: below the bound on a host build. On a device
  build, whose host bound is the 289 B of the translated rows and the record, they
  exceed it, and so do the 81 B of lowered copies while the workspace is built; neither
  has been measured on a device.

With the allocator's cache of freed large blocks on (the default), the process's
footprint at the end of a run also keeps freed blocks: 280 B above the bound with one
plane kept, under the low-storage march.

The native ledger (`memory_ledger()`) has eleven crystal rows, zero on every other route.
The workspace holds `crystal_operator`, 32 B per sample (`D` alone; the stage forms its
exponentials at each stage), and `crystal_prefactor`, one row of 16 B per frequency.
The node pass (`CrystalSource::memory_ledger()`) holds `crystal_scratch`, the three
component volumes of 16 B per sample, each padded to 64 B; `crystal_node_buffers`, the
chunk times `48 (n_to/2 + 1) + 24 n_to` B, 0.40 of the reference's field-grid figure at
`n_to` = 512 and 864; and `crystal_tables`, the field map (48 B per sample), the fine
time window, the crop and gap indices, the absorbers' factors (`8 n_to` B for the
in-stage temporal factor, `8 n_nodes` B for the collar's, `8 n_t` B each for the split's
rate and factor), the pass's views alone. Six crystal arrays stay on the host after
upload, the column weights, the four tables the statistics read there (`q`, the
product box, the spectral rate and the transverse rate) and the on-axis weights
(16 B a column); they are counted with the
problem's other host copies in `host_problem_arrays`. The mask is a row of `masks`.
`crystal_absorber` is the two branch volumes the absorbers work on, 32 B per sample with
the scratch's padding, allocated with a node collar, an in-stage temporal absorber or a
split step; `crystal_split_rows` is the split's node rows, `2 chunk (16 (n_t/2 + 1) +
8 n_t)` B. `crystal_statistics` is what the route's statistics hold, on every crystal
problem whether or not a statistic is asked: the bin weights on the device and as
given and the column weights on the device, `8 (n_modes + 2 n_omega)` B, and the
whole-plane sums' views (the stored `q`, the branch sums, one region row and the column
sums), `8 (4 n_modes + 3 n_omega)` B, so `40 (n_modes + n_omega)` B in all; a run that
keeps the absorbed-energy account adds 56 B on the host. `crystal_monitor_rows` is the
monitor's node rows and power, `32 chunk n_t + 8 n_t` B, allocated and planned at setup
on every crystal problem (a run's plan reaches the workspace too late to plan a
transform), and `32 n_t` B more for the monitor's weights from the first bind.
`crystal_time_domain` is the time-domain statistics' rows, gates and frequencies,
`8 n_t (3 + 2 n_windows) + n_windows n_omega + 8 n_omega` B once a bind plans one of
them (`n_windows` counts the windows of a planned `peak_power_window`), the
`8 n_omega` B of frequencies alone when only a real-space statistic is planned, and 0
before any bind. The gates are made again only when their size changes, so a start
that plans no window after one that planned some keeps the earlier gates in the row.
`crystal_real_space` is the real-space statistics'
views: for an on-axis statistic the four rows, the power and the weights,
`64 n_omega + 8 n_t + 16 n_modes` B, and for a node statistic the fourth component
volume and the chunk's intensity, `16 n_omega n_nodes + 8 chunk n_t` B. A node
statistic also allocates the free route's `spatial_statistics_partials`, 24 B a node.
The mask diagnostic holds nothing of its own. The
workspace's own copies of the rates are in `absorber_rates`. Native has no
`crystal_projection` row. On the route it allocates neither the workspace's temporal
rows, nor the rows the other routes' statistics work in (`statistics_spectrum` and
`statistics_time` read 0 B; the route's own statistics and monitor hold the two rows
above), nor the free route's gap index. The
node chunk is still planned by
`crystal_node_bytes`, so on native it is conservative. On a device each real row plan of
the pass holds about `96 n_to` B per node more, which only the plan-growth row sees.

**Statistics.** The modal power weight enters the statistics alone: `numpy_ref` evaluates
the analytic Poynting functional, and `native` consumes the weights in its
statistics kernels. The extra weighted inverse transform is confined to diagnostics; the
propagation stage and response bodies keep their operation order.

## 9. What runs where

Every backend refuses what it does not run by name, before allocating; nothing falls back.
"Qualified" means the parity and repeatability tests pass within their stated bounds on
that execution space.

| capability | `numpy_ref` | native CPU | native CUDA / HIP |
|---|---|---|---|
| fibre: mode-averaged and multimode, field and envelope grids, Kerr, scalar and tensor Raman, field and envelope plasma, noise, both absorber schemes | yes | yes | qualified |
| an operator or prefactor that took the z table (not `device_ready`) | yes | yes: the coefficients resident, evaluated natively into term slots | refused, naming the table's size |
| radial and Cartesian free space (including a line, `n_y = 1`) | yes | yes | qualified (CUDA) |
| the hybrid planar kind (`"slab"`) | yes | yes | held field-plasma source qualified on HIP (under CUDA, below); one short planar Kerr case run on an NVIDIA H100 NVL and an AMD MI325X ([SEP 34](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0034-medium-flux.md#device-qualification-report--cuda-and-hip), 2026-10-23); other combinations not qualified |
| general modal route (modal tables, metric, regional responses; a delayed response only as the silica tensor model's two channels on three components, refused at translation) | yes | yes | qualified |
| coupled flow: constant-Schur and frozen-residual sections | yes | yes | qualified |
| the TDSE response (`ModalRoute.tdse`, SEP 49) | yes | yes | refused by name |
| the dispersive electronic response (`responses.dispersive_kerr`) | every route | every route | qualified on one AMD Instinct device (HIP) and one NVIDIA Hopper device (CUDA) |
| the low-call Adams integrator (`StepperSettings.integrator`), both formulations | yes | every route, the history resident; beside a coupled flow the exponential formulation alone, on constant-Schur and frozen-residual sections, the history resident at any width and on either route of each bin (the eigenbasis or the augmented exponential), in the native session | beside a coupled flow the history resident at any width and on either route of each bin, in the native session (past 16 channels or off the eigenbasis route: run on an NVIDIA A40, not yet qualified); qualified |
| the Adams carrier frame (`Multistep(carrier_frame="scalar")`, SEP 35) | every guided route; free space refused | CPU builds, resident, on every representation of the operator (a z table's chord carried as its own scalar table, #255); device builds refused | refused by name |
| the low-storage RK4IP march (`LowStorageRungeKutta`), replay-only | every diagonal-flow route | every diagonal-flow route, a resident engine whose step is one native call | flows recomputed per element; qualified under HIP, not under CUDA |
| moving solid guide (moving maps beside a frozen-residual flow) | yes | yes | qualified |
| the native execution session (SEP 47) | its own session (`HostSession`) | every native run (phase 5: no other native executor) | admitted on CUDA and HIP as on the CPU build (SEP 47 phase 4): beyond the modal route with planes, rows, the temporal monitor and the Adams history (phase 3), the spatial routes (radial, Cartesian, line, planar) with their fluence widths, a transverse edge and a collar's current, the noise models, dense output, the low-storage replay, and a coupled flow wider than 16 channels or off its eigenbasis route; run on an NVIDIA A40 against the transitional bridge on the same device before phase 5 deleted it (bitwise, but for the bounded transverse sums and dense Runge-Kutta planes), not yet qualified on either vendor |
| periodic statistics between planes | yes | yes | yes: the native session takes each row natively and keeps it in a resident buffer until the next observation, with no return to Python (SEP 47 §6.4) |
| Adams snapshots and a resume that continues the history (`MarchSnapshot`) | yes | yes: the resident engine copies its rows (`store`, and `states`, `rates`, `applied` where kept) to the host at a kept save and back on a resume | compiles; not qualified |
| field-free observation (a plane without its field, SEP 22), the runner, a transverse collar's rate and a set evanescent rate on the separable element | yes | yes (field-free observation needs no native change; the rate is one view in `SpatialCoefficients`) | compiles; not qualified |
| materials from optmat: gas Raman leaves of many rows on gradients, rate tables, optmat walls, the silica bundles | yes | yes | not qualified |
| coupling between runs (`field_plane`, `regrid`, `couple`, `Outcouple`, `transport`, `with_input`; SEP 31) | host-side: any source and receiving backend | host-side | receiving runs not qualified |
| the χ⁽²⁾ crystal route (`CrystalRoute`, [SEP 8](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0008-quadratic-crystal-optics.md)): plane wave, line and Cartesian, built by `Simulation.from_crystal` | yes: executes it with the Runge-Kutta and low-storage marches, the node collar and both temporal-absorber schemes, with the isotropic Kerr term when the medium states `chi3`, and collects the route's own statistics (§2); a multistep integrator and a periodic statistic are refused by name. The constructor takes no noise, and no default for the controller (the route has no qualified tolerance, SEP 8 Q9), the thresholds or the mask warning level (SEP 8 Appendix E); the launch budget defaults to the rounding share | field grids, below the driver: the Runge-Kutta march (fixed or adaptive, under a controller with or without weights) and the low-storage march (its flows tabulated or recomputed), with the χ⁽²⁾ contraction and the isotropic Kerr term, a spectral-only absorber folded into `D`, the in-stage absorbers (the node collar, and the temporal absorber under the `"nonlinear"` scheme) and the split-step temporal absorber, after each accepted step at the laboratory nodes; the route's twenty statistics at the saved planes (the whole-plane sums, `analytic_flux`, `absorbed_energy`, the time-domain peaks, the real-space statistics and `mask_shares`) and the mask-share warning at a stated level, the boundary monitor of the time window's edges with its warning and stop and, under the split, the occupancy and the crossing limit, and the absorbed-energy account with its record in `metadata()`, which a resumed start continues from the file's record, whichever backend wrote it. Refused by name: an envelope grid, the multistep march, dense output, a lattice, a transverse edge, periodic statistics, and a resumed start that keeps the account from a file with no record of it, as `numpy_ref` refuses it. `Simulation.from_crystal` resolves a backend left at `"auto"` to native, as every route does, and admits native for a field-grid run under `RungeKutta()` or `LowStorageRungeKutta()` and a controller with or without weights, with any statistics of the route, the default set included, and any mask-share warning level (`driver.routes.crystal.native_refusal` names anything else, with `backend='numpy_ref'` as the remedy; nothing falls back to `numpy_ref`) | CUDA: what the CPU build runs, with the low-storage march's flows recomputed under `"auto"` and tabulated only under `"tabulate"`, and the march checked against the device's free memory before the workspace is built (§8); the route's device parity rows run on an NVIDIA A40 against `numpy_ref` within their bounds: fixed schedules, one error norm of each weighted row, and resumed starts from a record the reference wrote. An adaptive march, a resumed start under the split temporal absorber and a resume from a record a device run wrote are compared on host builds only (§4, SEP 8 §6.9). HIP: refused by name; its kernels are compile-checked only and have never run on a device |

**Materials from optmat** ([SEP 3](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0003-optmat-materials.md), a run under
`MaterialSelection`) reach the backends as the arrays any other run carries: index and
wall tables, carrier Kerr coefficients, rate tables, and Raman rows with their decay
paths. No backend reads optmat. The native CPU build is qualified on them against
`numpy_ref` (the `optmat` rows of the case catalogue, `tests/backends/optmat_rows.py`):
argon and nitrogen plasma on field and envelope grids, the rate table's hold above a
model's maximum field, a helium/argon Kerr mixture, silver and silica walls, the GNLSE
with the silica bundle, and gas Raman leaves of 4, 72 and 126 rows — dry air's
composition leaf, driven by the summed density of its labels — on gradients to vacuum,
scalar and vector, field and envelope. Each agrees with the
reference far inside its operation-count bound: fields to `5e-15` and statistics to
`5e-14` or better, except the complete run that holds argon's rate (`6e-13` and
`1.1e-13`). `native` assumes no term
count: it holds a leaf's `n_terms × 2 n_to` rows and its per-stage decay rates as
views sized from the problem. A fill whose populations follow independent density
paths takes the z table, which `numpy_ref` and native's CPU build run;
a shared pressure path does not. Device builds are not qualified on these runs.

**Coupling between runs** ([SEP 31](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0031-simulation-coupling.md)) never crosses
the seam: a field plane is read from a run's stored output and its record, coupled and
transported in NumPy and SciPy on the host, and installed in the receiving run as its
initial state through `with_input`. A source and a receiver may therefore run on
different backends; the integrated compositions (`tests/coupling/test_workflows.py`)
pair `numpy_ref` sources with native CPU receivers, and the relaunch
tests (`tests/driver/test_coupling_relaunch.py`) cover every pair of the two CPU backends.
Device receivers are not qualified.

`numpy_ref` is the oracle: every other backend is qualified against it, and it is the one
to run when two backends disagree, and the one that needs nothing beyond the package's own
dependencies. The native backend's device builds
are qualified on a data-centre NVIDIA GPU (CUDA 13) and an AMD Instinct GPU (a ROCm 7
prerelease stack): the native tests, the native pytest suite, solprop's device lane and its
slow lane on `native` pass, repeats agree within
[SEP 25](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0025-rounding-level-reproducibility.md)'s rounding bounds, and the
CUDA sanitizers (memcheck, racecheck, initcheck, synccheck) are clean. Thread-count probes
are the only tests skipped on a device, which has no thread count to vary.

**Field plasma on a device.** The held field-plasma source
([SEP 27](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0027-held-plasma-current.md)) is qualified under HIP — native
execution, the native and solprop GPU lanes, the held-current ladders and bounded timings on
modal, radial, Cartesian, line and planar routes under both integration rules, on an AMD
MI325X (2026-10-19); the committed records hold its `native_hip` rows for the Cartesian
ladder and statistics (`tests/data/convergence/spatial_accuracy.json`). Under CUDA it
has run without that pass: its Cartesian ladder on an NVIDIA H200 (2026-10-20), whose
`native_cuda` rows are in the records
([SEP 28](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0028-free-space-evaluation.md#phases-1-and-2-report--the-separable-core-on-both-cpu-backends));
solprop's device lane on an NVIDIA A40 and an H200 (2026-10-29, 63 passed,
[SEP 39](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0039-native-adams-march.md#phase-5--report-cuda-on-nvidia-a40s-hip-to-come)),
which by reading holds a one-evaluation held-current parity test on every route under
both rules; and the `argon_blueshift` capillary benchmark on both, timed only. The
held-current ladders on the other routes and the bounded timings have not run under CUDA.
The far-field statistics' device pass is not qualified (§3.13).

## 10. What each backend is for

There are exactly two backends, with fixed roles and no tiers, and no other backend will be
implemented, in this repository or as a plugin (ADR-077; ADR-064 retired `numba_cpu`,
ADR-068 made `native` the primary backend). A feature lands on `native` and `numpy_ref` in
either order. Each backend keeps what it runs, correct and in parity with the other, and
refuses the rest by name.

| backend | role | new features |
|---|---|---|
| `native` | production at speed, on the CPU and on a device; what `auto` selects | every one: the CPU build first, device builds in one qualification pass later; first for testing and development |
| `numpy_ref` | the numerical reference, for correctness and for developing an algorithm, and the executor of [the listed features](../guide/performance/backends.md#features-that-run-on-the-reference-backend) | every one; first for testing and development |

A SEP is final when its feature runs on both `numpy_ref` and `native` with parity tests
([SEP 0](seps/sep-0000-process.md)), or an accepted exception adds it to the list. A backend's
role changes by a new decision record. `backend="auto"`
is `native`, and refuses where the native package is missing or the processor is below its
wheel's baseline (§1). The CI `docs` lane installs the native wheel, so a lesson or tutorial may
use anything `native` runs; Read the Docs executes no gallery script, because all gallery
output is committed, and installs no native backend.

Which backend and build to choose for a run is the user guide's
[Choosing a backend](../guide/performance/backends.md#which-backend-to-use).

## 11. Current limits

- The dispersive electronic response runs on `numpy_ref` and `native` on
  every route; on a device it is qualified on one AMD Instinct generation (HIP) and one
  NVIDIA Hopper device (CUDA); a polynomial mixture costs one group per distinct leg
  bound (§3.11).
- The held field-plasma source has had a device qualification pass under HIP only; under
  CUDA it has run on the Cartesian ladder and solprop's device lane, not on the other
  routes' ladders or with bounded timings (§9). On the hybrid planar kind other response
  combinations are unqualified on a device build.
- `native`'s device builds refuse any problem whose operator or prefactor took the z
  table; its CPU build runs it.
- The χ⁽²⁾ crystal route runs on `native`'s CPU and CUDA builds. A HIP build refuses it
  by name, since its crystal kernels are compile-checked only and have never run on a
  device. No native build runs the route on an envelope grid, and no backend runs a
  multistep integrator on it (§9).
- The default periodic-statistics subset is cheap under Runge–Kutta at `period = 1`, because
  the plasma rows read the accepted step's stash (§3.1a; the slow lane gates its cost, and
  it was about 2.5 % of a step on the retired `numba_cpu` backend); under the default Adams
  integrator the source is evaluated at the predicted state, so the plasma rows scan the
  accepted field afresh and cost more.
- HIP is qualified on one AMD Instinct generation with a prerelease ROCm stack; stable ROCm
  and other devices are unqualified, and ROCm ships no device sanitizer.
- A device answer on the general route agrees with the CPU build's to rounding (the device
  projection's summation order), and the local and distribution native builds' answers agree
  with the reference build's to rounding: which is all any comparison requires
  ([SEP 25](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0025-rounding-level-reproducibility.md)).
- No native build runs on Intel macOS, ppc64le, Arm below Neoverse N1 or Windows before 10
  version 2004, nor on x86-64 below x86-64-v2, and solprop doesn't support them. With no
  wheel the installer refuses; where a wheel installs, `auto` and `native` refuse on the
  processor. NumPy's own baseline may refuse x86-64 below v2.
- A GPU build of `native` runs nothing on the CPU in process. A CPU run beside one needs a
  second environment with the CPU wheel, or `numpy_ref` in process.
