# TDSE response in a helium capillary

For a helium-filled capillary, solprop can replace the electronic Kerr response and the
rate-based plasma together by the microscopic current of a time-dependent Schrödinger
equation (TDSE). At every radial node and every source evaluation, fresh helium atoms
are driven by the local real field, and the part of their current beyond linear response
becomes the nonlinear source of the propagation. In one calculation the response holds
the bound nonlinearity beyond the cubic, ionisation, the coherent current of partly freed
electrons and the atomic resonances that a rate model omits. The physics in outline is in
§10.6 of the primer's [ionisation chapter](../../primer/ionisation.md).

```{admonition} Availability
:class: note

The atomic engine, Pyroraptor, is a separate, optional package. It is not yet publicly
available; it is planned to be. solprop declares no dependency on it and never imports
it into its own process: preparing a TDSE response starts it in a worker process of its
own, the same interpreter, given the run's whole thread budget (or, for a GPU build, its
device). Without it, preparing one of its atoms raises a `BackendError` naming the missing
provider. The records, their validation, identities
and descriptors work without it. The TDSE response is a research feature, not a
qualified replacement for the rate models.
```

## Two atomic models

| `model` | Atom | Current scale |
|---|---|---|
| `"sae"` | a single active electron in a model helium potential | empirical: 1.537 in the selected research configuration |
| `"hacc"`, haCC(1) | a correlated two-electron neutral coupled to channels of a frozen He⁺ 1s ion and one active electron | exactly one |
| `"hacc"`, haCC(5) | as haCC(1), with the four $n=2$ ionic channels added | exactly one |

In the single-active-electron (SAE) model one electron stands in for two, so its current
is multiplied by an empirical scale chosen from weak-field calibration
([below](#how-the-research-settings-were-chosen)). haCC (hybrid anti-symmetrised coupled
channels; Majety, Zielinski and Scrinzi, *New J. Phys.* **17**, 063002 (2015),
doi:10.1088/1367-2630/17/6/063002) computes the whole atom's current, summed over both
electrons, so a multiplier would double count it: a haCC response requires a scale of
exactly one, and its residual model error (ionic truncation, correlation, basis) is
measured, not absorbed into a scale. It uses a mixed gauge, length inside a gauge radius
and velocity outside (Majety, Zielinski and Scrinzi, *J. Phys. B* **48**, 025601 (2015),
doi:10.1088/0953-4075/48/2/025601), and infinite-range exterior complex scaling as its
absorber (Scrinzi, *Phys. Rev. A* **81**, 053845 (2010), doi:10.1103/PhysRevA.81.053845).
Its total current is an escaped-electron closure, which counts each electron once,
including the momentum of electrons that have left the box. The difference between
haCC(1) and haCC(5) measures the sensitivity to the four excited-ion channels, not the
full ionic-truncation error: both omit higher channels and the ionic continuum. haCC(1)
is about eight times cheaper per atom.

A third model, `"tdcis"`, is argon's, at an earlier research stage than the helium
models; it has [its own section](#argon-tdcis). A fourth, `"external"`, is
[an atom of your own](#an-external-atom).

## The physics of the response

### The source

With $j_{\rm tot}$ the provider's total current of one atom (C m/s), $j_1$ its first-order
shadow from the same discrete calculation, $n_0(z)$ the atom density, $s$ the current
scale and $g(t)$ the temporal gate (below), the native source
(`kerr_model="tdse_native"`) is

$$
J_{\rm NL}(r_q,t)=n_0(z)\,s\,g(t)\bigl[j_{\rm tot}(t)-j_1(t)\bigr],\qquad P_{\rm NL}=0,
$$

with the edge correction of the next section. Only the first-order current is
subtracted, since linear dispersion is already in optmat's propagation constant; the cubic
and every higher order stay inside the current, and no optmat Kerr or plasma term is
added for these atoms. The shadow is subtracted unscaled, then density and scale enter
once. In the internal Fourier convention the projected current enters mode $m$ as
$-\mathcal Q_m[\widehat J_{\rm NL}]/(2\epsilon_0c\operatorname{Re}n_{{\rm eff},m})$ through
the modal projection, which supplies the area weights; a one-mode run still
integrates the actual radial field. No mean, pulse area or residual current is removed.

Two research policies for SAE, `"optmat_cubic"` and `"tdse_shadow"`, instead subtract
the first and third orders and supply a separate cubic polarisation (optmat's, or a
calibrated third-order charge dipole). For SAE they are never gated, and haCC refuses
them. Argon TDCIS admits `"optmat_cubic"` with a gated remainder
([below](#argon-tdcis)), and a fourth research policy, `"optmat_complement"`, which
keeps the model's own third order beside optmat's cubic term and takes a declared
share of that term out of the atom's current
([below](#the-cubic-complement)).

### The atomic window

A source evaluation drives the atom over a finite interval. On the full optical lattice
the gate $g$ is the grid's temporal Planck collar. `TDSEAtomicWindow(duration,
taper=5e-15)` instead drives the atom only over the requested duration (60 fs in the
motivating case), with Planck tapers inside it, which saves atomic steps: the atom starts
in its ground state at the window's first sample, the returned currents are padded with
zeros, and $g$ is the window's gate. haCC responses use a window by default, whose
duration the capillary entry point takes from `trange`; SAE responses default to the full
lattice. The gate is fixed in the co-moving frame. It is an approximation: what the atom
would do outside it is dropped.

### The edge-free gated source

A current still flowing in the trailing taper, such as the drift of electrons freed by a
strong pulse, would be switched off by the gate over a few femtoseconds, and the
switch-off radiates in the near infrared although no electron does. The source removes
that edge. With $S=j_{\rm tot}-j_1$ and $gS$ vanishing at both ends of its support,
$\mathcal F[(gS)']=i\omega\mathcal F[gS]$ in the internal FFT convention, and the product
rule gives, for $\omega>0$,

$$
\hat S_{\rm ef}(\omega)=\frac{\mathcal F[g\,S'](\omega)}{i\omega}
=\mathcal F[gS](\omega)-\frac{\mathcal F[g'S](\omega)}{i\omega}.
$$

The left side is the transform of $S_{\rm h}(t)=\int_{-\infty}^t gS'\,dt'$, the current
*held* at its taper-weighted value after the window instead of switched off. The right
side needs only the gate's analytic derivative $g'$
({func}`~solprop.grid.planck_taper_derivative`), never a derivative of $S$. A current
constant over the window contributes nothing at $\omega\neq0$, a rise of height $H$ at
$t_c$ inside the window keeps its spectrum $He^{-i\omega t_c}/(i\omega)$, and every
variation inside the window is kept; only the current after the window, its finite
memory, is lost. This is the only form of the native source; there is no option to choose
another.

The sampled $g'$ must resolve the tapers. Translation computes the steady-current
certificate $\kappa_{\rm ss}$, the active-band norm of the discrete edge-free source of
$S\equiv1$ relative to the full transform of the gate, and refuses a run whose value
exceeds $10^{-10}$ with a `TranslationError`: widen the taper or raise `TDSESampling`.
Resolved gates certify at rounding level, about $10^{-17}$. Because the certificate is
relative to the gate's transform, not to the band's own rounding budget, it can refuse a long,
well-resolved taper on a band far above the taper's frequencies, such as a UV-only band,
although the absolute edge error is at rounding level: a 20 fs taper on a 90–200 nm band
was refused at $1.8\times10^{-10}$. No default configuration comes near this (the largest
certificate in the source's qualification is $1.8\times10^{-14}$), and there is no
truncating source to fall back to. The certificate is recorded in
the run's execution metadata, and the last-evaluation diagnostic
(`metadata()["tdse_last_evaluation"]`) reports the norms of the truncating source, the
edge term and the corrected source, with their rounding floors.

### The weak-field consistency check

Because nothing rescales the haCC current, every haCC configuration is checked against
optmat's helium before its first propagation call. A fixed weak pulse (4 fs,
$10^{11}$ W/cm², at the run's reference wavelength) drives one atom. From the first-order
dipole $\hat p_1=\hat j_1/(i\omega)$ the check forms the complex ratio
$\kappa_1(\omega)=\alpha_{\rm optmat}(\omega)/\alpha_{\rm haCC}(\omega)$ of the per-atom
polarisabilities over the pulse's band and reduces it to the largest $|\kappa_1-1|$. Up
to `warn` (0.1) the run proceeds; up to `refuse` (0.3) it warns once with a
`TDSEConsistencyWarning`; beyond that, or for an invalid measurement, it raises a
`TDSEConsistencyError` before any propagation call. `TDSEConsistency(warn, refuse,
enforce)` sets this policy, which is never part of an identity. The result is cached per
configuration and provider revision under `$SOLPROP_CACHE_DIR/tdse-consistency/` (by
default under `$XDG_CACHE_HOME/solprop/` or `~/.cache/solprop/`); deleting the cache is
always safe. {func}`~solprop.driver.tdse_consistency.check_consistency` runs the check on
its own. For the presets $|\kappa_1-1|$ is 0.035 (haCC(1)) and 0.019 (haCC(5)), worst at
500 nm. The cubic coefficient is measured as evidence, not gated: its ratio to optmat's
is 1.052 and 1.004 over 600–1,200 nm.

## Declaring a response

The records live in {mod}`solprop.nonlinear.tdse`, which loads no native code. Each is
frozen and carries a stable identity digest of its resolved fields.

| Record | What it declares |
|---|---|
| `TDSEGasResponse` | the target (helium, or argon for TDCIS), basis, maximum atomic step in s, `kerr_model`, the explicit scales, the calibration, the sampling, `model`, `atomic_window`, for argon TDCIS `cubic_ratio` and `drive_band`, and, for haCC, TDCIS and an external atom, `consistency` |
| `TDSEBasis` | the SAE finite-element radial lattice, angular cutoff, potential identity, spectral cut, complex scaling and observation cuts, in SI units |
| `HaccBasis` | the haCC ion count, neutral square, radial axis, angular limit, exterior scaling, gauge radius, spectral cut and RK4 step ceiling, with an optional preset identity |
| `TDCISBasis` | the argon TDCIS hole energies, radial axis, angular limit of the active electron, exterior scaling, gauge radius, spectral cut and RK4 step ceiling |
| `ExternalAtom` | [an atom of your own](#an-external-atom): its name, form, factory and parameters, and what its currents include |
| `TDSECalibration` | the evidence: identity, matching basis identity, wavelength domain, source, and `status="research"` with its limitations or `"qualified"` with an uncertainty |
| `TDSESampling` | a power-of-two refinement of the fine time lattice for the atomic drive |
| `TDSEAtomicWindow` | the driven interval and its taper |
| `TDSEConsistency` | the consistency check's bounds and its `enforce` switch |
| `TDSEExecution` | the atomic resources: `device` (`"cpu"`, `"cuda"` or `"hip"`, matching the installed build, with no fallback), `memory_limit`, `max_batch_rows`, `max_atomic_calls`, `complement` for haCC, the setup cache directory `hacc_cache`, and, for an external atom, `trust_declared_identity` |

Execution resources are not part of the scientific identity. With the provider installed,
{func}`~solprop.driver.tdse.basis_from_preset` resolves an SAE preset and
{func}`~solprop.driver.tdse.hacc_preset` one of the provider's qualified haCC presets:
`hacc_preset(1)` for haCC(1) and `hacc_preset(2)` for haCC(5), each also as a `"fast"`
variant with a lower spectral cut and a larger step (2.3 times fewer steps, changing the
current by at most $1.5\times10^{-4}$ of its peak). A preset supplies its basis, its atomic
step and a research calibration record. It is qualified for an 800 nm drive below the
helium threshold, up to $8\times10^{14}$ W/cm², over its window; a run beyond that is
flagged with a `TDSEDomainWarning`, not refused. A custom basis is for research and is
admitted with a `TDSEUnqualifiedModelWarning`. Constructing the records needs no
provider:

```python
from solprop.constants import AU_ENERGY, AU_TIME, BOHR_RADIUS as a0
from solprop.nonlinear.tdse import (
    HaccBasis,
    TDSEAtomicWindow,
    TDSECalibration,
    TDSEGasResponse,
    TDSESampling,
)

edges = tuple(x * a0 for x in (0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0))
basis = HaccBasis(
    1,
    1,
    edges,
    (6,) * 6,  # haCC(1), neutral square, radial axis, element orders
    "particle",
    2,  # angular limit and order
    12 * a0,
    0.15,
    6,
    1.0 / a0,  # irECS: R0, angle, infinite order, decay
    4 * a0,  # gauge radius
    30 * AU_ENERGY,  # spectral cut
    0.05,  # RK4 step ceiling, atomic units
    source="a tiny unconverged basis for a quick look",
)
calibration = TDSECalibration(
    f"custom-{basis.identity[:12]}",
    "research",
    basis.identity,
    (62e-9, 1.6e-6),
    source="a custom research basis",
    limitations=("custom haCC basis: unqualified, no preset accuracy",),
)
response = TDSEGasResponse(
    "helium",
    basis,
    basis.max_step_au * AU_TIME,
    "tdse_native",
    1.0,
    calibration,
    TDSESampling(8),
    model="hacc",
)
assert basis.label == "haCC(1) (custom)" and not basis.qualified
assert response.atomic_window == TDSEAtomicWindow()  # duration from trange
```

A haCC response is refused with a `MaterialError` unless `kerr_model` is
`"tdse_native"`, `remainder_scale` is exactly 1.0 and the atomic step is the basis's
`max_step_au` in seconds; the basis type must match `model`.

## The capillary entry point

`prop_capillary` and `Simulation.from_capillary` take the response as `tdse=` and its
resources as `tdse_execution=` (`TDSEExecution()` when omitted):

```text
run = prop_capillary(
    265e-6, 4.05, "He", fill, wavelength=800e-9, pulses=[pulse], modes=1,
    trange=60e-15, wavelength_limits=(9e-8, 1.6e-6),
    tdse=response, tdse_execution=TDSEExecution(max_atomic_calls=400),
    radial_rule="field_scale", n_r=6, rtol=1e-2, output="run.h5",
)
```

The response is the complete electronic response of the fill, so `plasma`, `raman`,
`thg`, `preionisation` and the other ionisation settings must be left unset, or the call
is refused naming them. `backend="auto"` resolves to `"native"`, as for every run: the
native CPU build runs the TDSE response, and `backend="numpy_ref"` runs it too, while a
native GPU build refuses it by name; the run needs the adaptive `Multistep()` integrator and a single
scalar HE₁₁ mode. A TDSE run carries no shot noise by default: it is expensive, rarely
repeated as a noise ensemble, and its checks are coherent. Input shot noise
(`noise="input"`) can be asked for, with a warning; its draw is part of the
launch, so the atom is driven by the pulse plus the draw, inside the same gated window
and on the same active band, and the realisation is stored with the run like any other
([SEP 37](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0037-noise-and-stepper-defaults.md), section 6). One photon
per bin drives the atom far below the weak-field consistency check's intensity, where
its response is the certified linear one. `noise="modified"` is refused: its draw is
kept apart from the field the atom is driven by. Each radial node is one atom in every call, so the node
count is the main cost: a rule other than a field-scale rule, the 33-node default
included, raises one `TDSECostWarning` (see [radial nodes for expensive
responses](../waveguides/radial-quadrature.md)). With `tdse=`, every accepted step is
saved and only the final plane is requested by default, so saving never forces an extra
atomic call; an explicit `n_save`, `save_planes` or `step_planes` is honoured. Every
attempted provider call is charged against `max_atomic_calls` before it is made, failures
included. Ctrl-C, SIGTERM and a run's stop flag stop it during an atomic call as well as
between steps: the worker is ended at once, the call in flight stays charged, and the run
ends at its last accepted step with a terminal checkpoint. A call has no time limit. A
capped or interrupted run resumes; the gate and window are part of the resume
identity, so a run never resumes under another one.

### Keeping the haCC setup between starts

Every start or resume of a haCC run prepares the model and builds the order-one
response kernel in the provider's worker, which takes minutes before the first call.
Pyroraptor can keep both field-independent parts, the helium neutral and the kernel,
in a setup cache directory and load them at the next start. Name the directory with
`TDSEExecution(hacc_cache=...)`:

```text
tdse_execution=TDSEExecution(max_batch_rows=6, hacc_cache="/scratch/hacc-cache")
```

solprop passes it to the provider's model preparation and to every response plan,
the consistency check's included. Left at `None`, the default, nothing is passed, and
the provider follows its own `PYRORAPTOR_HACC_CACHE` environment variable, which the
worker inherits; with neither set nothing is cached. A Pyroraptor that predates the
cache refuses the keyword, so name a directory only with a build that has it. The
directory is an execution resource, outside the resume identity, so a run can resume
with another one or none. An SAE response refuses it.

The provider's record of where each part came from is kept in the TDSE entry of the
run's execution record (`tdse`), beside the plan records, and in the raw response
archive's binding record: `hacc["neutral_cache"]` for the neutral and
`plans[<rows>]["kernel_cache"]` for each plan's kernel, each giving whether the part was built or loaded, the entry's
key and path, and the build that made it. Both are `None` without a cache. A kernel
loaded from another build or thread count agrees with a fresh one to rounding, not
necessarily bit for bit (Pyroraptor's haCC guide, "Caching the setup").

## Argon TDCIS

```{admonition} Research status
:class: warning

Argon TDCIS is at an earlier stage than the helium models. The provider's argon
presets are research records of single rungs on one field, and this binding does not
name them: every basis is custom and unqualified. The total current still changes by
about 1% between box radii of 80 and 120 bohr. Treat a result as a model study.
```

`model="tdcis"` with `target="argon"` and a `TDCISBasis` drives argon atoms with
time-dependent configuration-interaction singles (TDCIS): the Hartree-Fock ground state
plus every state with one electron promoted from a 3s or 3p orbital, in the singlet
sector and without spin-orbit coupling. It runs on the provider's coupled-channel plan,
as haCC does, with the same mixed gauge, the same absorber and the same
escaped-electron closure of the total current. The current is the whole atom's, so the
scale is exactly one, and the fill must be optmat's argon alone.

TDCIS has no correlation beyond single excitations, so neither its linear nor its cubic
response is argon's measured one. The cubic replacement, `kerr_model="optmat_cubic"`,
therefore keeps optmat's linear and Kerr terms and takes from the model only what lies
beyond third order:

$$
J_{\rm NL}=n_0(z)\,g(t)\bigl[j_{\rm tot}(t)-j_1(t)-j_3(t)\bigr],\qquad
P_{\rm NL}=\epsilon_0\,\chi^{(3)}_{\rm optmat}\,n_0(z)\,E^3(t)\,w(t),
$$

with $j_1$ and $j_3$ the first and third orders of the closed total current from the
same discrete calculation, $g$ the gate of the atomic window with its
[edge correction](#the-edge-free-gated-source) and $w$ the grid's temporal collar. The
remainder is gated because the atom is driven only inside the window; optmat's cubic
term covers the whole lattice and is never gated by the window. The same steady-current
certificate admits the gate. `kerr_model="tdse_native"` is the control: the source of
the helium models, with the model's own cubic left inside the current. `"tdse_shadow"`
is refused. A third policy, [`"optmat_complement"`](#the-cubic-complement), keeps the
frequency dependence of the model's third order, which the cubic replacement
discards. It is the recommended policy for argon.

The total current that the orders are taken from is the closed one, so the cubic
replacement needs the closure. The first and third orders are those of the current
inside the box. They equal the closed current's orders while the field has no content
near or above the ionisation threshold; near the model's bound lines the difference
has not been measured. The provider puts the closure sphere at the largest element edge strictly below
the gauge radius and needs at least two elements inside it, so the gauge radius must be
the fourth edge of the axis or beyond. The velocity gauge is refused with the cubic
replacement when the response is declared (`MaterialError`); a mixed gauge whose radius
is too small is refused when the propagation plans are built (`BackendError`), after
the model is prepared and the consistency check has run. The native control still runs
in both cases and is recorded as lacking the closure. The closure takes the frozen 3s
and 3p orbitals to lie inside its sphere. The provider returns a loose estimate of what
the closure neglects with every call (about a tenth of the peak current on the strongest
row of the first runs); it has no term for the orbitals' tails. The provider computes the two orders on a record truncated at the
total angular momenta they involve, which the run's plan records name.

The [weak-field consistency check](#the-weak-field-consistency-check) compares with
optmat's argon. In the first runs its worst value is $\kappa_1=1.085$, at 500 nm:
the model's response, taken from its current, lies 8% below optmat's. With the
default bounds the check warns and records its $|\kappa_1-1|$ instead of refusing.
The provider gives the model's static polarisability as 18% above argon's; the two
numbers have not been reconciled. With the cubic replacement the model's own linear
part is subtracted from the source, and the check is a diagnostic of the model, not a
bound on the source.

```python
from solprop.constants import AU_ENERGY, AU_TIME, BOHR_RADIUS as a0
from solprop.nonlinear.tdse import (
    TDCISBasis,
    TDSEAtomicWindow,
    TDSECalibration,
    TDSEGasResponse,
    TDSESampling,
)

edges = (0.0, 0.5, 1.0, 2.0, *(4.0 * k for k in range(1, 11)))
argon_basis = TDCISBasis(
    "experimental_holes",  # measured 3s and 3p thresholds; "hf" for Hartree-Fock
    tuple(x * a0 for x in edges),
    (8,) * (len(edges) - 1),  # radial axis in m, element orders
    12,  # largest l of the active electron
    40 * a0,
    0.15,
    12,
    1.0 / a0,  # irECS: R0, angle, infinite order, decay
    24 * a0,  # gauge radius: the closure sphere outside the 3p orbital
    60 * AU_ENERGY,  # spectral cut
    0.02,  # RK4 step ceiling, atomic units
    source="a small unconverged basis for a quick look",
)
argon_calibration = TDSECalibration(
    f"custom-{argon_basis.identity[:12]}",
    "research",
    argon_basis.identity,
    (125e-9, 1.6e-6),
    source="a custom research basis",
    limitations=(
        "no preset: custom, unqualified basis",
        "no recorded convergence with the box radius at production scale",
        "singlet TDCIS without spin-orbit coupling",
    ),
)
argon_response = TDSEGasResponse(
    "argon",
    argon_basis,
    argon_basis.max_step_au * AU_TIME,
    "optmat_cubic",
    1.0,
    argon_calibration,
    TDSESampling(8),
    model="tdcis",
)
assert argon_basis.label == "argon TDCIS (custom)" and not argon_basis.qualified
assert argon_response.atomic_window == TDSEAtomicWindow()  # duration from trange
```

The response goes to the capillary entry point as for helium, with an argon fill
(`prop_capillary(..., "Ar", ..., tdse=argon_response)`). Argon has no setup cache:
`TDSEExecution(hacc_cache=...)` is refused for it. The archive, the call budget, the
window and the resume rules are those of haCC.

### The grid and the model's first line

Give an argon TDCIS run a [drive band](#the-drive-band) that stops below the model's
first line and a short-wavelength limit of 125 nm or longer. Without a drive band, use
a limit of 137 nm or longer; a 125 nm limit runs, with steps about half as long.

TDCIS argon has its first bound line at 11.94 eV (the 4s ¹P level; argon's is at
11.83 eV), and the remainder rings there for as long as the atomic window lasts.
With the cubic replacement, field content near that line puts the model's third
order of a driven line into the source. Measured on a single atom at
$7\times10^{13}$ W/cm², that term is about a hundred times the model's linear
response there, where the strong field changes the model's whole response by about
as much as the linear response: the series does not converge for a driven line. The
term limits the explicit step that carries the source, and the source is not the
model's response there. Removing that content from the atom's drive removes it. A run
evolves
every bin up to 1.1 times the highest frequency of the grid: 12.4 eV for a 110 nm
limit, which includes the line.

Measured near the compression point of a 113 µJ, 800 nm pulse in a 125 µm fibre with
42.7 mbar of argon, over 2 cm (`rtol=1e-3`, `Multistep()`, six rows, a 60 fs atomic
window, a basis with a box of 80 bohr and $l\le 20$):

| Short-wavelength limit | Bins end at | Accepted steps |
|---|---|---|
| 110 nm | 12.4 eV | 0.08 mm |
| 125 nm | 10.9 eV | 0.54 to 2.0 mm; 3 of 25 rejected |
| 125 nm, `dz_max=1e-3` | 10.9 eV | 0.54 to 1.0 mm; 24 steps, none rejected |
| 137 nm | 10.0 eV | up to 3.5 mm; 10 steps, none rejected |

On a smaller basis with the same lines the steps were 12 to 30 µm at 110 nm, 0.10 to
0.20 mm at 120 nm, 0.55 to 2.5 mm at 125 nm and about 3 mm at 137 and 150 nm. These
did not lengthen the step: scoring the band alone (`PIController(region="band")`), a
longer window or taper, the carrier frame, and a `Multistep` order capped at 1, 2 or
3. Low-passing the field handed to the atom below the line did, which identifies the
cause and is what the drive band does.

A source call of these runs took 4.5 to 4.9 minutes on 16 cores of an AMD EPYC 9B45.
Over the 2 cm the exit field with the atom differed from the default-rate run by
$1.5\times10^{-2}$ in relative norm on the 125 and the 137 nm grid alike. Against
the 137 nm run, $l\le 14$ changed the exit field by $2.4\times10^{-4}$ for 16% less
time, and a 40 fs window by $3.0\times10^{-3}$ for 31% less time. With the drive
band on the 125 nm grid, the 2 cm took 55 minutes at $l\le 20$ with a 60 fs window and
32 minutes at $l\le 14$ with a 40 fs window; the two exit fields differ by
$2.9\times10^{-3}$.

### The drive band

`drive_band=TDSEDriveBand(pass_wavelength, stop_wavelength)` on an argon TDCIS response
with `kerr_model="optmat_cubic"` or `"optmat_complement"` low-passes the field that
drives the atom. Components at wavelengths longer than
`pass_wavelength` reach the atom whole, those shorter than `stop_wavelength` do not
reach it, and the weight between them is a $\cos^2$ roll-off in frequency. Optmat's
Kerr term is formed from the whole field, the linear response is optmat's on every bin,
and the source enters every bin. With `"optmat_complement"` the share of the Kerr term
that is subtracted from the atom's current is formed from the filtered field, as the
atom's own response is, so components beyond the stop see optmat's whole Kerr term.
The native control
(`"tdse_native"`) refuses a band, because its whole cubic response would come from the
filtered field. The band is part of the response's identity and is recorded whether
set or not. The descriptor layout that added it is version 6, and a descriptor of
an earlier layout is refused: a TDSE run started by an earlier version is not resumed
by this one. Its results file is read as before, and its run record has no
`drive_band` key. The pass wavelength must be shorter than the grid's reference
wavelength. A band whose pass wavelength is shorter than every wavelength of the grid
changes the identity and nothing else.

```python
import dataclasses

from solprop.nonlinear.tdse import TDSEDriveBand

# Whole below 9.05 eV, nothing above 9.96 eV: the model's first line is at 11.94 eV.
banded = dataclasses.replace(argon_response, drive_band=TDSEDriveBand(137e-9, 124.5e-9))
assert banded.drive_band is not None and argon_response.drive_band is None
```

The band is an approximation. It drops the atom's response to the removed components,
of every order. Near its line the model's third order is far larger than its
response, so a cubic replacement has no meaning for drive content there, and on a
grid that holds the line the band is a condition for a valid source. On such a grid
the bins near the line are still not the model's: content two pump photons below the
line (8.84 eV at 800 nm), which this band passes, has a third order that emits at the
line, twenty times more than the model does in the same measurement. A limit of
125 nm or longer keeps those bins off the grid. It is also
the part of the model furthest from argon: the line is 0.1 to 0.3 eV from argon's and
has none of its fine structure. Choose a stop wavelength longer than that of the model's first
line (103.8 nm for 11.94 eV), by a margin, and a pass wavelength shorter than the
shortest wavelength whose strong-field response matters.

Measured on the case of the table above, with that band, over the same 2 cm:

| Short-wavelength limit | Steps | Longest step | Exit field against the run without the band |
|---|---|---|---|
| 110 nm | 13, none rejected | 2.2 mm | not comparable: that run held 0.08 mm steps |
| 125 nm | 11, none rejected | 3.0 mm | $2.8\times10^{-3}$ in relative norm |

The atom against the default rate is $1.5\times10^{-2}$ on the same measure, with or
without the band. The energy between 120 and 260 nm at the exit was 0.083 µJ with the
band and 0.085 µJ without it on the 125 nm grid (0.039 µJ with the default rate), and
0.085 µJ with the band on the 110 nm grid. On the smaller basis a narrower roll-off
(9.9 to 10.4 eV) changed the exit field by $2.2\times10^{-3}$, and the band changed
nothing above the integration noise on a 137 nm grid ($3\times10^{-4}$), whose bins
end where the roll-off starts.

### The cubic complement

```{admonition} Research status
:class: warning

`kerr_model="optmat_complement"` is a research policy. Its design is SEP 56,
section 4.7. Its ratio is a declared number that solprop does not measure, and no
propagation with it is reported here.
```

The cubic replacement uses optmat's Kerr coefficient at the grid's reference wavelength
at every frequency, so its third order has no dispersion. The model's own third order
is dispersive: its Kerr, third-harmonic and cross-phase coefficients rise toward the
vacuum ultraviolet as the reference data do. Its Kerr coefficient is too small by a
nearly constant amount: at 800 nm the model's Kerr hyperpolarisability is 0.4682 of
optmat's. For the other processes the difference grows slowly with frequency.
`kerr_model="optmat_complement"` keeps the model's third order and optmat's whole
Kerr term, and takes out of the atom's current the part of that term which the model
already holds:

$$
J_{\rm NL}=n_0(z)\,g(t)\Bigl[j_{\rm tot}(t)-j_1(t)
-r\,\epsilon_0\,\chi^{(3)}_{\rm optmat}\,\partial_t E_{\rm d}^3(t)\Bigr],\qquad
P_{\rm NL}=\epsilon_0\,\chi^{(3)}_{\rm optmat}\,n_0(z)\,E^3(t)\,w(t),
$$

with $r$ the declared `cubic_ratio`: the model's share of optmat's cubic coefficient at
the grid's reference wavelength. $E_{\rm d}$ is the field the atom received: the
field after the [drive band](#the-drive-band), multiplied by the atomic window's gate
$g$. The subtracted term is the Kerr current that an instantaneous model with $r$ times
optmat's coefficient would return for that field. It is taken from the atom's current
before the gate, so the current is gated and made
[edge-free](#the-edge-free-gated-source) as the native source is, with the same
certificate, and the edge term acts on the difference. Its time derivative is taken
spectrally on the samples the atom received.

The polarisation is optmat's whole instantaneous Kerr term. It is formed from the
whole field under the grid's temporal collar $w$ and is never gated by the atomic
window. Where the atom is driven by the field, on the plateau of the window and inside
the pass band, the third order is the model's plus the share $1-r$ of optmat's
constant. Where the atom is not driven, outside the window and beyond the drive band's
stop, nothing is subtracted and the field sees optmat's whole Kerr term, as with the
cubic replacement. In the window's tapers the model's share and the subtracted term
are the same expression of the gated field and cancel as on the plateau. Across the
band's roll-off the coefficient passes from the model's value plus the constant to
optmat's.

The provider is asked for the first order alone, so the policy admits the velocity
gauge, as the native control does; without the escaped-electron closure the run warns
and is recorded as lacking it.

`cubic_ratio` is required for this policy and must lie strictly between 0 and 1; every
other policy refuses it. It is part of the response's identity and is recorded
whether set or not, in the version-6 descriptor layout, as the drive band is: a TDSE
run started by an earlier version is not resumed by this one.

```python
# 0.4682 is the ratio of the provider's argon presets at 800 nm. This small basis has
# its own, which was not measured.
complement = dataclasses.replace(
    argon_response, kerr_model="optmat_complement", cubic_ratio=0.4682
)
assert complement.cubic_ratio == 0.4682 and argon_response.cubic_ratio is None
```

Measured on single atoms, for the provider's argon presets: $r=0.4682$ at 800 nm
(588.8 of optmat's 1257.7 atomic units). The two presets, and angular limits of
$l\le 4$ and $l\le 14$ for the active electron, agree to four figures. At other
frequencies the sum of the model's third order and the constant is compared with the
fit of Shelton and Rice to measured second-harmonic coefficients (Chem. Rev. 94, 3
(1994), [doi:10.1021/cr00025a001](https://doi.org/10.1021/cr00025a001), Table VII),
applied to the other processes through the sum of their squared wavenumbers. The data
of the fit end near an 800 nm pump acting on a 266 nm wave; beyond that it is an
extrapolation.

- **Inside the data:** within about 1% for the Kerr coefficient from 2400 to 694 nm
  and 2% low at 488 nm; 3% low for the third harmonic of 800 nm and 5% low for that of
  694 nm; 6% low for an 800 nm pump acting on a 266 nm wave.
- **Against the extrapolation,** for an 800 nm pump acting on a wave: 6% low at 200 nm,
  1% high at 170 nm, 8% high at 160 nm and 21% high at 150 nm. The curves cross near
  170 nm, and the model rises faster below it, toward its first line at 11.94 eV.
  Against the same extrapolation the cubic replacement's constant is 2.6 times too
  small at 170 nm.
- The fits that give the model's coefficients leave residuals of 2 to 8% for a pump
  acting on a wave, which is the size of the agreement in those rows.

No propagation with this policy is reported here. The ratio above belongs to those
presets and to a reference wavelength of 800 nm, and solprop checks neither. A
consistency diagnostic that measures $r$ and compares it with the declared number is
planned and not implemented.

## An external atom

The atom need not be the provider's. `model="external"` takes the two currents from a
model of your own: a rate law, a reduced model, a table, another solver
([SEP 64](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/sep-0064-external-atom.md)).
Everything around the atom is the same: the radial nodes, the atomic window, the gated
source, the archive, the call accounting and the resume rules. Pyroraptor is not needed.

The atom receives fields of shape `(rows, samples)` in V/m and their spacing in s, and
returns an {class}`~solprop.driver.atomic_provider.AtomicResponse` with two arrays of
that shape, in C m/s per atom:

- `total_current`, the whole atom's $+\mathrm{d}p/\mathrm{d}t$. For the freed electrons
  this includes their motion and the current that pays for the ionisation.
- `first_order_current`, the part of it that is linear in the field. solprop subtracts it,
  because the medium's dispersion already has it. What is left is the nonlinear source.

The subtraction makes the first order matter. If it is not the linear part of the total,
the rest of the linear response stays in the source and changes the index.
{func}`~solprop.driver.atomic_provider.optmat_first_order` returns the first order of the
gas the run propagates in, so an atom that adds its nonlinear currents to it is right by
construction.

Each row is an independent atom that starts in its ground state at the first sample. A
model keeps nothing between calls, its result for a row does not depend on the other rows
of the call, and a zero field gives zero currents.

### The two forms

{class}`~solprop.nonlinear.tdse.ExternalAtom` declares the atom, in one of two forms:

| | `form="factory"` | `form="law"` |
|---|---|---|
| What you give | the name of an importable function, `factory="package.module:make"`, and its `parameters` | a Python callable, passed to the run as `tdse_law=` |
| Where it runs | in a worker process of its own | in solprop's process |
| What the record says of its code | the module file's SHA-256, its distribution and version, the model's own `model_digest` | its name and a digest of its own text, marked `unverified` |
| Resuming a run | allowed; refused if a digest has changed | refused unless you vouch for the law |
| Ctrl-C and stop flags | end the call at once | take effect when the call returns |
| A crash of the atom | fails the run, which keeps its checkpoint | takes the process with it |
| Scans | every executor | `Local` only |
| The consistency check | cached | three calls at every start |

Use a law while you develop a model, in a notebook for example. Use a factory for
anything you publish: only then can the file say which code made it.

A law is one function. This one is optmat's cubic coefficient and tunnelling rate for
helium, the model solprop has built in:

```python
import numpy as np

from solprop.constants import CHARGE_MASS_RATIO, EPS0
from solprop.driver import prop_capillary
from solprop.driver.atomic_provider import AtomicResponse, optmat_first_order
from solprop.nonlinear.optmat_rates import OptmatRate
from solprop.nonlinear.tdse import (
    ExternalAtom,
    TDSECalibration,
    TDSEGasResponse,
    TDSESampling,
)
from solprop.physdata import gamma3, ionisation_potential

GAMMA = gamma3("He", wavelength=800e-9)
RATE = OptmatRate("He", 800e-9)
WORK = ionisation_potential("He")


def cubic_and_rate(fields, spacing):
    first = optmat_first_order(fields, spacing, "He")
    # The bound electrons: the current of the dipole eps0 gamma E^3.
    omega = 2 * np.pi * np.fft.rfftfreq(fields.shape[1], spacing)
    dipole = np.fft.rfft(EPS0 * GAMMA * fields**3, axis=1)
    bound = np.fft.irfft(1j * omega * dipole, n=fields.shape[1], axis=1)
    # The freed ones: their motion in the field, and the work of freeing them.
    rate = RATE(np.abs(fields))
    fraction = 1 - np.exp(-np.cumsum(rate, axis=1) * spacing)
    free = CHARGE_MASS_RATIO * np.cumsum(fraction * fields, axis=1) * spacing
    births = WORK * rate * (1 - fraction)
    loss = np.divide(births, fields, out=np.zeros_like(fields), where=rate > 0)
    return AtomicResponse(
        total_current=first + bound + free + loss,
        first_order_current=first,
        observables={"ionised_fraction": fraction},
        units={"ionised_fraction": "1"},
    )
```

Its declaration names it. The name is the only thing that identifies a law, so change it
when the law changes:

```python
atom = ExternalAtom(
    "cubic-and-rate-1",
    form="law",
    closed_current=True,
    source="optmat's third-order coefficient and tunnelling rate for helium",
)
law_response = TDSEGasResponse(
    "helium",
    atom,
    1e-18,  # a law does not see the atomic step
    "tdse_native",
    1.0,
    TDSECalibration(
        "cubic-and-rate",
        "research",
        atom.identity,
        (200e-9, 3e-6),
        source="a demonstration",
        limitations=("no resonance, no excited states",),
    ),
    TDSESampling(4),
    model="external",
)
```

Half a millimetre with it, beside the built-in Kerr and plasma responses:

```python
tube = {
    "wavelength": 800e-9,
    "wavelength_limits": (200e-9, 2e-6),
    "trange": 100e-15,
    "fwhm": 10e-15,
    "energy": 300e-6,
    "modes": 1,
    "radial_rule": "field_scale",
    "n_r": 6,
    "noise": None,
    "dz_init": 5e-5,
    "dz_max": 5e-5,
}
with_law = prop_capillary(
    125e-6, 5e-4, "He", 1.0, tdse=law_response, tdse_law=cubic_and_rate, **tube
)
built_in = prop_capillary(125e-6, 5e-4, "He", 1.0, **tube)
last, reference = (run.fields(convention="fft")[-1] for run in (with_law, built_in))
difference = np.linalg.norm(last - reference) / np.linalg.norm(reference)
record = with_law.outcome.execution["tdse"]
assert record["external"]["observed"]["code"] == "unverified"
assert record["consistency"]["outcome"] == "passed"
```

The final fields differ by 3 parts in $10^7$ of their norm, which is 2 parts in $10^4$ of
the change the nonlinearity made. They are not identical because the two sources are built differently: the law's is
gated by the atomic window and evaluated on the response lattice.

### A factory

A factory returns a provider. For a law that is one line, with
{class}`~solprop.driver.atomic_provider.LawProvider`:

```text
# my_atoms.py
def make(gamma):
    return LawProvider(
        CubicLaw(gamma), identity="my-cubic-1", closed_current=True,
        model_digest=None,  # of the tables that define the model, if it has any
    )

atom = ExternalAtom(
    "my-cubic-1", form="factory", factory="my_atoms:make",
    parameters={"gamma": 5.2e-53}, closed_current=True, source="...",
)
```

What the provider reports of itself must equal the declaration. A model with something to
prepare for each lattice and row count implements
{class}`~solprop.driver.atomic_provider.AtomicProvider` itself.

- **Importing it.** The worker has the import path of your process without the directory of
  the script being run. Install the module, or put it on `PYTHONPATH`.
- **Pinning it.** `module_sha256` makes the run refuse another version of the module's
  file. It does not cover what the module imports or reads, so give the digests of your
  tables in `parameters` and have the factory check them.
- **Threads.** {func}`~solprop.driver.atomic_provider.available_threads` is the run's
  whole thread budget, in either form. Keeping to it is the atom's business.
- **Compiled libraries.** An atom that brings an OpenMP runtime, a thread pool or a device
  of its own must be a factory. solprop cannot detect one in a law, and two runtimes in one
  process can slow or crash each other.

### What is declared, and what is checked

`closed_current=True` states that the total current includes the electrons that have left
the atom. Without it the run warns: such an atom is a research control. `escaped_norm=True`
states that the atom also returns how many have left, between 0 and 1, and `escape_radius`
the radius beyond which it counts them. `max_peak_intensity` is the intensity the model is
meant for, in W/m²; a call above it is flagged with a `TDSEDomainWarning`.

Every call is checked for shape, dtype, finite values and the declared norm. A call that
fails is charged, recorded with its reason and kept in the archive. An atom reports a
failure of its own by raising
{class}`~solprop.driver.atomic_provider.AtomicProviderError`. `observables` holds up to
eight further arrays, which a full [raw archive](#the-raw-response-archive) stores.

Before the first propagation call the
[consistency check](#the-weak-field-consistency-check) compares the first order with
optmat's gas, as for haCC, on a field $E$ alone, on $E/2$ and $E$ together and on $E/2$
alone. The same three calls also refuse

- a first order that is not linear in the field, beyond $10^{-8}$;
- a row that depends on the others in its call, beyond $10^{-10}$.

They record how the rest scales between $E/2$ and $E$, without judging it: 1/8 is a cubic
remainder, but other models give other numbers. **A small linear part left in the remainder
is therefore not detected.** Build the first order with `optmat_first_order`, or derive it
from the same calculation as the total.

## The raw response archive

`tdse_archive=TDSEArchive("run.tdse.h5")` on `prop_capillary`, `Simulation.run` or
`check_consistency` writes every provider evaluation of the run to a separate,
append-only HDF5 file, one session per run or resume: the exact drive passed to the
provider and every array of its raw record, with dtype, shape and SI unit, before
solprop subtracts, scales or reduces anything. `outputs="full"` (the default) asks the
same calls for the provider's full observable record, `"required"` for only what the
source needs; neither adds a call or changes the march. Each evaluation is labelled with
its trial, position and role (`startup`, `predictor`, `corrector`, `diagnostic` or
`rejected`); a predictor's record is the response to the predicted field, not to the
corrected one the optical file saves. The optical file records the archive's path and
run identifier but never needs it, and no run reads it back.
{func}`~solprop.output.tdse_archive.open_tdse_archive` reads it one array at a time.

The archive is a history of evaluations, not a restart store: the optical file's call
ledger stays authoritative for calls, budgets and resume, and the archive does no charge
accounting. Its layout (schema `TDSE_ARCHIVE_SCHEMA`):

```{code-block} text
/                                       attrs: schema, run_uuid
/sessions/session_NNNNNN/               one run or resume (or one standalone consistency
                                        check): its context and, once it closes, the
                                        bytes written and the write time
  shared/                               sample times, gates and structured records,
                                        stored once and hard-linked where they are used
  evaluations/evaluation_NNNNNNNNN/     one logical provider evaluation: its labels as
                                        attributes, the outcome attribute last
    prewindow_field                     the nodal field that drives the atom, before
                                        the window's gate, V/m (inside the drive band
                                        when one is set)
    gate                                when an atomic window applies
    chunk_NNN/                          one provider call
      drive                             the exact float64 field passed, V/m
      raw                               the returned record, through a versioned serializer
    exception/                          when the evaluation raised
  trials/trial_NNNNNNNNN                whether an optical trial was accepted or rejected,
                                        appended when the stepper decides
```

Groups are flushed as they complete, so a crash leaves every earlier evaluation
readable: an evaluation without its `outcome`, or missing a chunk or a dataset, is
reported as incomplete by {class}`~solprop.output.tdse_archive.TDSEArchiveReader` rather
than failing the read.

## How the research settings were chosen

The selected SAE research configuration keeps the provider's radial lattice, exterior
scaling, potential and ground state. Its other settings were chosen by four controlled
checks on a short segment near the compression point of a helium capillary compressor,
with a 120 nm–1.6 µm optical band and 33 radial nodes. Each check applied a 1% numerical
screen to full-band and 120–200 nm complex sources, fields and energies; passing it is
numerical agreement, not 1% physical accuracy.

| Quantity | Selected | Why |
|---|---|---|
| Current scale | 1.537 | direct weak-current carrier fits at 400, 800 and 1600 nm, with residuals against optmat of 0.027%, 0.045% and 0.339%; applying it to every higher order is an empirical extension |
| Spectral cut | 400 hartree | a 60-hartree cut fails the full-source screen, and 200 hartree the independent 1600 nm weak-current check |
| Angular cutoff | `lmax=29` | agrees with `lmax=79` on the compressed, entrance and launch fields |
| Sampling | `TDSESampling(32)`, atomic step $1.158\times10^{-19}$ s | agrees with a finer reference at half the step; the actual subdivision is read back from the provider |
| Physical window | 60 fs requested (68.3 fs realised) | a practical choice: 60, 120 and 240 fs histories disagree beyond the screen, so the window is a recorded limitation |
| Optical tolerance | `rtol=1e-2` | agrees with `3e-3` over the segment to 0.07% in the full band and 0.7% in 120–200 nm |

The edge-free form reduces the sensitivity of these sources to the gate's width 3 to
1000 times (3.48% to 0.82% over 120 nm–1.6 µm), but not to the history: the 60 fs window
still differs from 120 and 240 fs windows by about 8.7% over the full band.

The haCC presets are the provider's, with stated sensitivities in the closed current of
about 1.2% (accuracy), 0.95% (box) and 0.11% (gauge) on a strongly driven 800 nm
waveform. For haCC(1), a 6-node field-scale radial rule agrees with 16 nodes to 0.65%
over 90 nm–1.6 µm and 1.24% over 90–200 nm. Over an 81 mm segment ending at a capillary's
exit, haCC(1) and haCC(5) differ by 0.17% over the full band and 1.8% over 90–200 nm,
SAE and haCC agree to 0.3–0.4% and 1–3%, and the rate model gives 24–27% less 90–200 nm
energy than the atomic models. These are model differences over one segment, not errors
against an exact solution.

## Accuracy and limitations

- **Research status.** Every calibration record is `status="research"`, with no assigned
  uncertainty. Propagation has been demonstrated over short segments, about 8 cm each,
  near the end of helium capillary compressors, not over a full capillary, and an
  optical-tolerance study exists only for one of them.
- **The atomic window.** The current after the window is lost. For haCC at the default
  60 fs, the separately driven source differs from a 100 fs one by about 1.2% over the
  band, 3–4.5% above 900 nm and 0.4% over 90–200 nm; use
  `TDSEAtomicWindow(duration=100e-15)` where the near infrared matters. The SAE
  record's history sensitivity is larger (above).
- **The SAE scale** is empirical and sampled at three wavelengths; the ultraviolet
  references and the higher-order scaling are extrapolated, and the radial lattice and
  exterior scaling are unqualified.
- **The optical band** reaches 120 nm (SAE) or 90 nm (haCC) numerically; that is not a
  claim of validated ultraviolet accuracy.
- **Argon TDCIS** is unqualified: custom bases only, a total current that changes by
  about 1% between box radii of 80 and 120 bohr, singlet configurations without
  spin-orbit coupling, and a static polarisability 18% above argon's. With the cubic
  replacement its source is not the model's response for drive content within about
  1 eV of the model's first line: use a drive band and a short-wavelength limit of
  125 nm or longer ([above](#argon-tdcis)).
- **Scope.** Helium, and argon at research status, one scalar HE₁₁ mode on the uncoupled modal capillary route,
  `numpy_ref` and the native CPU build (a native GPU build refuses it by name). Double ionisation, ionic
  channels beyond $n=2$, ion motion, collisions, recombination and space charge are
  omitted.
- **Cost.** Each source evaluation is a full atomic calculation at every node: minutes
  per call on a many-core CPU or a data-centre GPU (fast haCC(1), six nodes, 60 fs:
  about five minutes on 32 cores), so a short segment of nine calls takes about an hour,
  and haCC(5) several times more. Size `memory_limit` and `max_atomic_calls` before a
  campaign.

See also §10.6 of the primer's [ionisation chapter](../../primer/ionisation.md),
[radial nodes for expensive responses](../waveguides/radial-quadrature.md), and the API
reference of {mod}`solprop.nonlinear.tdse`, {mod}`solprop.driver.tdse` and
{mod}`solprop.driver.tdse_consistency`. The native backend's TDSE response and the provider's
worker process are [SEP 49](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0049-tdse-on-native.md).
