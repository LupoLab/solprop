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

With several modes ([below](#several-modes)) the atom at node $r_q$ is driven by the
field of all of them, $E(r_q,t)=\sum_mU_{qm}a_m(t)$, with $U_{qm}$ mode $m$'s
normalised profile at the node and $a_m$ its amplitude in $\sqrt{\rm W}$. The one node
current $J_{\rm NL}(r_q,t)$ then enters every mode, with that mode's profile and its own
$\operatorname{Re}n_{{\rm eff},m}$. The first-order current is subtracted at each node
before the projection, so what is removed is exactly the atom's linear response to the
local field, whatever the rule.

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
would do outside it is dropped, except the current of the electrons it has freed, which
the source continues after the window by default
([below](#continuing-the-freed-electron-current)).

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
edge term and the corrected source, with their rounding floors. For a run with an
atomic window it also reports `window_field_share`, the share of each mode's squared
field before and after the window's plateau.

### Continuing the freed-electron current

The held source keeps the current constant after the window. Electrons that left the
atom inside the window are still in the field after it, and the field goes on
accelerating them: with $n$ the escaped norm per atom, their current changes at the
rate $(e^2/m_e)\,n\,E$. The held source drops that. The continued source,
`TDSEAtomicWindow(..., continuation="escaped_electrons")`, adds it, and is the default:

$$
\hat S_{\rm c}(\omega)=\hat S_{\rm ef}(\omega)
+\frac{e^2}{m_e}\,\frac{\mathcal F[\,c\,\bar n\,E_d\,](\omega)}{i\omega},\qquad
c(t)=g_L(t)\,\bigl(1-g(t)^2\bigr)\,\Theta(t-t_m).
$$

- $E_d$ is the field that drove the atom, inside the drive band when one is set and
  before the window's gate.
- $\bar n$ is the escaped norm the provider returns with its current: the norm beyond
  the sphere outside which its total current treats the electrons as free (the closure
  sphere of haCC and TDCIS, the box of the SAE model). After the window's last sample
  it is held at its value there. It is used as returned, never clipped or rescaled.
- $g$ is the window's gate and $g_L$ the grid's temporal collar; $t_m$ is the centre of
  the window's plateau. The atom is driven by $gE_d$ and its current is gated by $g$, so
  the gated current carries the share $g^2$ of this acceleration and the term carries
  the rest: nothing on the plateau, a rising share through the trailing taper, all of
  it after the window, until the grid's own collar ends it.

The term is the current of free charges, the plasma response of the
[primer](../../primer/ionisation.md) with the atom's own escaped norm in place of a
rate model's ionised fraction. It rests on three assumptions: no electron escapes or
returns after the window; the ion's pull on the escaped electrons is neglected after
the window, on all of the escaped norm; and the bound electrons after the window
respond as the Kerr policy and the linear index say. The second is a stronger
assumption than the provider's closure makes inside the window, which keeps the ion's
pull on the escaped electrons out to the box radius. With a zero escaped norm the
source is the held source exactly, and for an atom whose only response is the escaped
current of a norm that has settled before the plateau ends, the source no longer
depends on the window.

The setting is recorded with every windowed response. `continuation=None`, the default,
resolves when the response is declared: to `"escaped_electrons"` for each of the three
models, and to `"none"` (the held source) for a coupled-channel basis that leaves no
closure sphere, which is one in the velocity gauge or with a gauge radius below the
fourth radial edge. `continuation="none"` asks for the held source by name; results
with it are those of earlier versions. Asking for `"escaped_electrons"` by name with
such a basis is refused with a `MaterialError`.

The continued source needs a provider that returns the escaped norm with its currents,
together with the radius of the sphere the norm is counted beyond, which must be the
one the basis implies (`TDSEGasResponse.escape_radius`). Pyroraptor returns them from
the commit that added the escaped norm to its response records; no release has it yet,
so the provider is built from source. A provider without them is refused with a
`BackendError` when the run is prepared, before any atomic call. One case runs with
an older provider: the SAE model's full record already holds the norm beyond the box,
so a continued SAE run works with a raw response archive that asks for full records
(`tdse_archive=TDSEArchive(...)`, whose default is `outputs="full"`). The window must
lie inside the plateau of the grid's temporal collar, or the run is refused with a
`TranslationError` when it is set up. A window as long as `trange`, which is the
default duration, fits the grid a run builds from `trange`, whose collar lies outside
the requested range. A longer window needs a wider time grid or the held source, and
so does a default window on a grid of your own with
`collar_placement="inside"`, where the plateau is shorter than the range.

The last-evaluation diagnostic gains a `continuation` entry beside `edge`. By band it
holds the term's norm with its rounding floor, its size relative to the whole source,
and an alias diagnostic: the term from the lattice against the term from a lattice
refined twofold. Per node it holds what the assumptions rest on: the escaped norm at
the window's last sample; `norm_rise`, the share of that norm that arrived through the
trailing taper, when the electrons were still leaving; `late_field_peak`, the largest
field after the plateau over the largest on it; and `late_field_energy`, the share of
the field's energy after the window. A large value of any of the three says that the
window ends too early for the term to be trusted. Two of them are judged, over the
nodes that hold at least a thousandth of the evaluation's largest escaped norm, and
at least $10^{-5}$:

- `late_field_peak` at every evaluation: the first in which it exceeds 0.25 on such a
  node raises a `TDSEContinuationWarning`.
- `norm_rise` as a mean: over those nodes, weighted by their escaped norm, and then
  over the last 128 evaluations. The warning is raised the first time that mean
  exceeds 0.008. A run is not judged on it before it has made 128 evaluations.

`norm_rise` is judged as a mean because, while a field is still on, norm crosses the
escape sphere in both directions. In the argon propagation below, one evaluation's
value scatters by 0.005 to 0.007 about a mean of 0.001 to 0.003 for the 60 and 80 fs
windows, and passes 0.008 in one evaluation of seven. Over any 128 evaluations in a
row it stays below 0.0074 for those windows, and passes the limit in most of the
40 fs run, whose mean is 0.0092.

Each warns once per run, and again after a resume, which starts the mean again. What
was warned of is recorded under `continuation.flags` of the run's execution metadata,
and `continuation.norm_rise` there holds the present mean with the number of
evaluations it is over. The remedy for both is a longer window.

The term has been checked against atomic calculations on single calls, and between
windows in propagations (further below). A 25 fs pulse at 800 nm was driven through
windows of 30 to 90 fs, with
the provider's presets for argon TDCIS and helium haCC(1) and with the SAE research
configuration. The table gives the difference of each window's source from the 90 fs
window's, as a share of that source's norm over the run's band, and after the stroke
over its ultraviolet band (125 to 200 nm for argon, 90 to 200 nm for haCC, 120 to
200 nm for SAE).

| Model, peak intensity | 60 fs held | 60 fs continued | 40 fs held | 40 fs continued |
|---|---|---|---|---|
| argon TDCIS, $1\times10^{14}$ W/cm² | 12.0% / 0.87% | 0.39% / 0.87% | 37.9% / 10.5% | 2.3% / 10.5% |
| argon TDCIS, $2\times10^{14}$ | 11.5% / 2.2% | 0.36% / 2.2% | 36.5% / 14.7% | 1.2% / 14.7% |
| helium haCC(1), $4\times10^{14}$ | 12.2% / 0.13% | 0.10% / 0.12% | 38.3% / 7.9% | 2.3% / 7.9% |
| helium haCC(1), $6\times10^{14}$ | 11.5% / 2.6% | 0.11% / 2.6% | 36.4% / 11.4% | 0.39% / 11.4% |
| helium SAE, $4\times10^{14}$ | 12.4% / 0.36% | 0.47% / 0.36% | 38.6% / 2.7% | 2.9% / 2.7% |
| helium SAE, $8\times10^{14}$ | 11.3% / 11.3% | 0.37% / 11.3% | 36.0% / 12.1% | 0.66% / 12.1% |

Three things follow for choosing a window.

- On this pulse the term repairs the infrared and nothing else. Over the band it
  brings a 60 fs window within half a per cent of the 90 fs one, where the held
  source is 11 to 12% away. The term is the escaped norm times the field after the
  window, and this pulse has no ultraviolet of its own, so the term has almost no
  content below 200 nm and the ultraviolet figure is the same with and without it.
- The ultraviolet figure is the window's own. The atom goes on emitting ultraviolet
  for tens of femtoseconds after the pulse's peak, and a window that has closed by
  then drops it: that is the 3 to 15% of the 40 fs windows above, and the 2.2% of
  argon at $2\times10^{14}$ W/cm² and 60 fs. Only a longer window recovers it. These
  40 fs windows end inside the pulse (`late_field_peak` 0.57), and the warning says
  so. A window that is too short is not always warned of: in the argon propagation
  below, the 40 fs window's `late_field_peak` stays just under its limit (0.249 at
  most), and the run is warned of by its mean `norm_rise`, which is first judged at
  the 128th evaluation, a third of a metre into that segment.
- On fields taken from propagations the windows agree with each other. An argon
  plane and two helium planes were run with windows of 40, 60 and 80 or 100 fs. A
  continued 60 fs window differs from the longest by 0.07 to 0.76% over the band and
  0.08 to 1.6% in the ultraviolet, and a continued 40 fs window by 0.11 to 1.2% and
  0.11 to 2.5%, where the held source differs by up to 16% and 18%. This is
  agreement between windows and not a check against a reference: the argon field
  still holds 5.5% of its energy after the 80 fs window. The helium fields carry
  ultraviolet after the window, and there the term improves that band too (0.4% to
  0.14% at 60 fs). The 40 fs window on the argon plane has a `norm_rise` of
  0.016 to 0.034 on its nodes, two to four times the limit that a run's mean is
  held to.

In a propagation the term makes the result less dependent on the window, or leaves
that dependence where it was. Each model was propagated over a capillary segment with
two windows, with the held and with the continued source, and the exit spectra
compared: argon TDCIS over the segment of
[SEP 56](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0056-argon-tdcis-target.md),
and the two helium models over the last 8 cm of the helium capillary of the
research settings below, on a time grid wide enough for the longer window. Each cell
is the relative difference of the two exit spectra over the band / in the
ultraviolet (125 to 200 nm for argon, 90 to 200 nm for helium) / in the infrared
(above 900 nm for argon, 0.9 to 1.6 µm for helium). The noise floor is the same
quantity between two runs that differ only in the step controller's tolerance,
halved in one.

| Model, windows | held | continued | noise floor |
|---|---|---|---|
| argon TDCIS, 60 fs against 80 fs | 19.1% / 1.35% / 29.6% | 1.16% / 1.26% / 1.25% | 0.19% / 0.53% / 0.11% |
| helium haCC(1), 60 fs against 100 fs | 0.047% / 0.134% / 0.088% | 0.010% / 0.046% / 0.010% | 0.19% / 1.99% / 0.11% |
| helium SAE, 60 fs against 100 fs | 0.045% / 0.114% / 0.079% | 0.012% / 0.038% / 0.012% | 0.19% / 2.05% / 0.11% |

For argon the continued source lowers the window's effect on the exit spectrum 16
times over the band and 24 times in the infrared, and leaves the ultraviolet where
it was: the term changes that band by 0.2 to 0.3%, less than the window does. A
40 fs argon window with the term differs from the 80 fs one by 2.3%, 1.7% and 2.4%,
where the held source differs by 29%, 2.2% and 39%. For the two helium models every
figure is below the noise floor, so what the comparison shows is that the term does
not make the result depend more on the window; the smaller figures with it are not
resolved. This is the evidence on which the continued source is the default for the
three models ([SEP 60](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0060-freed-electron-continuation.md)).

The default changes an argon result, and not only in the infrared. At the exit of
that 1.4 m segment the continued and the held source differ by 43% of the field's
norm with a 60 fs window: 44% between 200 and 900 nm, 33% above 900 nm and 0.3%
from 125 to 200 nm. Most of it is the spectrum's shape and phase, not its energy,
which differs by 0.1% or less over the band and by 1 to 5% above 900 nm. The held source moves towards the
continued one as its window grows (47%, 43% and 38% at 40, 60 and 80 fs), as a
source that drops the plasma after its window would. Over the 8 cm helium segments
the two sources differ by less than 0.1%, below the noise floor.

The two helium models at their higher intensity are a separate case: the ultraviolet
current depends on where the window starts, with the same field inside both windows.
For the SAE configuration at $8\times10^{14}$ W/cm² it differs by 12% between 60 and
90 fs and still by 2% between 90 and 120 fs. For haCC(1) at $6\times10^{14}$ W/cm² it
differs by 1.4% at 120 to 200 nm and 3.6% at 90 to 120 nm between 60 and 90 fs, where
at $4\times10^{14}$ it differs by 0.02%. That holds with and without the term, and
its cause is not established
([#1030](https://github.com/LupoLab/solprop/issues/1030)). At $8\times10^{14}$ W/cm²
the haCC(1) preset does not complete this pulse (see the limitations).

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
enforce)` sets this policy, which is never part of an identity. For argon's Kerr
complement the same check also measures the declared ratio
([below](#the-cubic-complement)). The result is cached per
configuration and provider revision under `$SOLPROP_CACHE_DIR/tdse-consistency/` (by
default under `$XDG_CACHE_HOME/solprop/` or `~/.cache/solprop/`); deleting the cache is
always safe. {func}`~solprop.driver.tdse_consistency.check_consistency` runs the check on
its own. For the presets $|\kappa_1-1|$ is 0.035 (haCC(1)) and 0.019 (haCC(5)), worst at
500 nm. The cubic coefficient is measured as evidence, not gated: its ratio to optmat's
is 1.052 and 1.004 over 600–1,200 nm, measured with version 1 of the presets and not
repeated with version 2, whose first order gives the same $\kappa_1$ to those figures.

## Declaring a response

The records live in {mod}`solprop.nonlinear.tdse`, which loads no native code. Each is
frozen and carries a stable identity digest of its resolved fields.

| Record | What it declares |
|---|---|
| `TDSEGasResponse` | the target (helium, or argon for TDCIS), basis, maximum atomic step in s, `kerr_model`, the explicit scales, the calibration, the sampling, `model`, `atomic_window`, for argon TDCIS `cubic_ratio` and `drive_band`, and, for haCC, TDCIS and an external atom, `consistency` |
| `TDSEBasis` | the SAE finite-element radial lattice, angular cutoff, potential identity, spectral cut, complex scaling and observation cuts, in SI units |
| `HaccBasis` | the haCC ion count, neutral square, radial axis, angular limit, exterior scaling, gauge radius, spectral cut, step ceiling and the time stepper it is for, with an optional preset identity |
| `TDCISBasis` | the argon TDCIS hole energies, radial axis, angular limit of the active electron, exterior scaling, gauge radius, spectral cut and RK4 step ceiling |
| `ExternalAtom` | [an atom of your own](#an-external-atom): its name, form, factory and parameters, and what its currents include |
| `TDSECalibration` | the evidence: identity, matching basis identity, wavelength domain, source, and `status="research"` with its limitations or `"qualified"` with an uncertainty |
| `TDSESampling` | a power-of-two refinement of the fine time lattice for the atomic drive |
| `TDSEAtomicWindow` | the driven interval, its taper and the `continuation` of the source after it |
| `TDSEConsistency` | the consistency check's bounds, its `enforce` switch, argon's `band_rule` switch and the Kerr complement's `ratio_rule` switch |
| `TDSEExecution` | the atomic resources: `device` (`"cpu"`, `"cuda"` or `"hip"`, matching the installed build, with no fallback), `memory_limit`, `max_batch_rows`, `max_atomic_calls`, `complement` for haCC, the setup cache directory `hacc_cache`, and, for an external atom, `trust_declared_identity` |

Execution resources are not part of the scientific identity. With the provider installed,
{func}`~solprop.driver.tdse.basis_from_preset` resolves an SAE preset and
{func}`~solprop.driver.tdse.hacc_preset` one of the provider's qualified haCC presets:
`hacc_preset(1)` for haCC(1) and `hacc_preset(2)` for haCC(5), each also as a `"fast"`
variant. These are version 2 of the provider's presets; a provider that has only version 1
is refused. A preset supplies its basis, its atomic step with the time stepper it is for
(`rk84`, an eight-stage method; RK4 is unstable at that step) and a research calibration
record.

The variants differ in the largest angular momentum of the active electron: 90, or 50 for
the fast one. The standard haCC(5) preset keeps only 40 on the channels whose ion is
excited (`HaccBasis.excited_order`), which hold little of the freed electron, so it is as
fast as the fast one: **use the standard variant with haCC(5).** With haCC(1), which has no
such channels, the fast one takes less time. Both are qualified for an
800 nm drive below the helium threshold, whole pulses of 5 to 25 fs, up to
$8\times10^{14}$ W/cm² for the standard variant and $2\times10^{14}$ W/cm² for the fast one.
**Beyond its limit the fast variant depends on the pulse's shape as well as its
intensity.** On compressed, sub-cycle fields from capillary runs it gave the standard
variant's source to 0.002%, up to $8\times10^{14}$ W/cm²; on a whole pulse of
$6\times10^{14}$ W/cm² it changes that source by up to 20% of the peak. Early in a capillary
the pulse still has several cycles, so compare the strongest planes of a run with both
variants before relying on the fast one. A call beyond the limit is flagged with a
`TDSEDomainWarning`, not refused. A custom basis is for research and is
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
# The duration comes from trange; the continuation is resolved now (continued source).
assert response.atomic_window == TDSEAtomicWindow(continuation="escaped_electrons")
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
native GPU build refuses it by name; the run needs the adaptive `Multistep()` integrator and
one scalar HE₁₁ mode, or the modes HE₁₁ to HE₁ₘ ([several modes](#several-modes)). A TDSE run carries no shot noise by default: it is expensive, rarely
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
responses](../waveguides/radial-quadrature.md)); with several modes, which have no
field-scale rule, the warning gives the atomic calls of one evaluation. With `tdse=`, every accepted step is
saved and only the final plane is requested by default, so saving never forces an extra
atomic call; an explicit `n_save`, `save_planes` or `step_planes` is honoured. Every
attempted provider call is charged against `max_atomic_calls` before it is made, failures
included. Ctrl-C, SIGTERM and a run's stop flag stop it during an atomic call as well as
between steps: the worker is ended at once, the call in flight stays charged, and the run
ends at its last accepted step with a terminal checkpoint. A call has no time limit. A
capped or interrupted run resumes; the gate and window are part of the resume
identity, so a run never resumes under another one.

### Several modes

`modes=M`, or a supplied list HE₁₁, HE₁₂, …, HE₁ₘ in that order, runs the response over
several modes on both backends:

```text
simulation = Simulation.from_capillary(
    265e-6, 4.05, "He", fill, wavelength=800e-9, fwhm=5e-15, energy=1.25e-3,
    modes=4, radial_rule="gauss", n_r=12, noise=None,
    trange=60e-15, wavelength_limits=(9e-8, 3.2e-6),
    tdse=response, tdse_execution=TDSEExecution(max_batch_rows=12),
)
```

Each radial node is still one atom in every evaluation, so an evaluation costs the node
count and not the mode count. It is $\lceil n_{\rm nodes}/$`max_batch_rows`$\rceil$
provider calls, each charged against `max_atomic_calls`: set `max_batch_rows` to the node
count or to a divisor of it. The default rule's 33 nodes at the default 32 rows are two
calls, of 32 rows and of one.

- **The modes** are the x-polarised Marcatili modes HE₁₁ to HE₁ₘ of one untapered
  capillary, with one fill: one gas and one density path for all of them, because the
  atoms' density must be the one in every mode's index. The constructor builds them so;
  modes supplied to `Simulation` directly are built on one shared `Mixture`, or with
  equal constant pressures.
- **The rule** is `"gauss"` or `"gauss_kronrod"`, radial only. The field-scale rules
  integrate one HE₁₁ profile and are refused.
- **The source policy** is `"tdse_native"`, or for [argon](#argon-tdcis) also
  `"optmat_cubic"` or `"optmat_complement"`. The atom then takes the part of every
  mode's field that the drive band passes, and optmat's cubic term the whole field.
  The single-active-electron model's two research policies are refused.

Anything else is refused by name before any atomic work, as are the coherent wall and
`noise="modified"`.

Two things are yours to check.

**Nodes.** The rule integrates the modes' profiles against a strongly nonlinear function
of the local field, and the run cannot certify it: a result is converged in nodes only
when the observable has been shown not to move on a larger rule. [Radial
nodes](../waveguides/radial-quadrature.md#several-modes) gives counts measured on one
four-mode case: start with 8 Gauss nodes for scans and 12 for final results, and take 24
if the weakest mode is itself the result. A
Gauss–Kronrod rule adds an indicator at no atomic cost: the embedded Gauss rule's
projection of the same node currents, compared mode by mode in the last-evaluation
diagnostic. The run's `tdse_projection_extrema` keeps each mode's largest relative
difference over the evaluations of accepted steps, with its position. Both projections
can miss the same radial feature, so a small difference is not a convergence check.

**Walk-off.** The atomic window and the time grid are fixed in one co-moving frame, and
the higher modes trail HE₁₁ in it, by about 9.5 fs/m (HE₁₂), 27 fs/m (HE₁₃) and 51 fs/m
(HE₁₄) at 800 nm in a 265 µm capillary. Light that leaves the window's plateau keeps its
linear propagation and loses its bound nonlinear response; with
[the continuation](#continuing-the-freed-electron-current) it keeps the plasma response
of the electrons already freed at its node. The run records each mode's group delay over
its length (`metadata()["tdse"]["group_delays"]`) and, at the last evaluation, how much of
each mode's field lay outside the plateau (`window_field_share`). These are records of
what the source leaves out. They have no threshold, nothing warns from them, and a small
share has not been shown to be harmless.

The archive of a run of several modes also records `n_modes`, the modes' profiles at the
nodes (`modal_profiles`) and the two maps the source applies (`transform_synthesis`, which
includes `pad_scale`, and `transform_projection`).

The route is tested against a manufactured atom with an instantaneous cubic current: it
reproduces the multimode Kerr run where the two should agree, and its source at the
launch equals independently computed overlap integrals in SI units. The gate, argon's
policies with a drive band, and the continuation are each tested at two modes against
sources assembled separately; with free charges alone, the continued source of each
mode is the same for windows of 40, 60 and 80 fs.
The derivation, the tests and the node ladder are in [SEP 63](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0063-multimode-tdse.md).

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

Argon TDCIS is at an earlier stage than the helium models. Here an argon basis is
unqualified whether it names the provider's preset or not, and a run warns of it.
The provider has gone further. It has one argon preset: a gauge radius of 16 bohr
and a largest angular momentum of 30.

- **The preset is qualified by the provider** for the part of the current that the
  source keeps under the complement policy, between 0.4 and 10.9 eV: 800 nm drives
  like its five test fields up to 2 × 10¹⁴ W/cm², a drive band that ends at 9.96 eV,
  and an atomic window of at most 90 fs. A level with the largest angular
  momentum, the gauge radius, the box and the absorber's order refined together is
  0.12% to 0.34% from it. On a 10 fs pulse at 2 × 10¹⁴ W/cm² the part above 6 eV is
  1.6% to 3.7% from that level. The qualification is not of the whole current, nor
  of the remainder that the cubic replacement feeds to the field.
- **There is no fast preset.** The provider had one, with a largest angular momentum
  of 20 and a call about 1.3 times faster, and removed it: on a 10 fs pulse it
  was 0.9%, 2.4% and 4.6% from this preset at 1.0, 1.3 and 1.6 × 10¹⁴ W/cm², and far
  more above 6 eV.

The provider's qualification is of the atom's numerics for that one quantity. It
says nothing of how well TDCIS describes argon, and this package's own checks of the
route in a propagation are one segment at one pressure and pulse energy
([below](#the-demonstration-segment)). Treat a result as a model study.

The route needs a Pyroraptor that has that preset and reports its closure as
`total_current_closed`. No release has them yet: the provider is built from source,
at or after the change that left one argon preset. No earlier provider is
supported. A provider from before the flag had that name is refused with a message
that names it, for helium haCC runs as well.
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
the fourth edge of the axis or beyond. The velocity gauge and a mixed gauge whose
radius is too small are both refused with the cubic replacement when the response is
declared (`MaterialError`). The native control still runs in both cases and is recorded
as lacking the closure. The cubic replacement also needs an
[atomic window](#the-atomic-window), which is the default: without one its remainder
would have no gate, and a current that still rings at the end of the lattice would be
cut by the grid's collar alone. The closure takes the frozen 3s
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
# The duration comes from trange; the continuation is resolved now (continued source).
assert argon_response.atomic_window == TDSEAtomicWindow(
    continuation="escaped_electrons"
)
```

The response goes to the capillary entry point as for helium, with an argon fill
(`prop_capillary(..., "Ar", ..., tdse=argon_response)`). Argon has no setup cache:
`TDSEExecution(hacc_cache=...)` is refused for it. The archive, the call budget, the
window and the resume rules are those of haCC.

With the provider installed, {func}`~solprop.driver.tdse.tdcis_preset` returns the
provider's argon preset as a `TDCISPreset`: its `basis` is a `TDCISBasis` that
carries the preset's identity, and beside it are the atomic step and the provider's
recorded sensitivities. A run with such a basis
compares the identity and every numerical field with the installed provider's preset
and refuses a difference, naming both identities: a provider that has changed its
preset gives it a new identity, so the record is made again. The recorded
sensitivities are single changes of each numerical parameter on one field. This
package does not yet carry the provider's status of the preset: `basis.qualified` is
false, and the run gives the `TDSEUnqualifiedModelWarning` of a custom basis and
flags with a `TDSEDomainWarning` a drive whose largest field is above that of the
preset's intensity limit (0.0755 atomic units, the peak field of an envelope at
2 × 10¹⁴ W/cm²). The test is of the field's largest value and not of its envelope.

### The grid and the model's first line

Give an argon TDCIS run a [drive band](#the-drive-band) that stops below the model's
first line and a short-wavelength limit of 125 nm or longer. Without a drive band, use
a limit of 137 nm or longer; a 125 nm limit runs, with steps about half as long.

solprop enforces part of this, the band rule: the atom must not be driven within 1 eV
of the model's first line. The line is at 11.94 eV with the measured hole energies
(`thresholds="experimental_holes"`) and at 12.21 eV with the Hartree-Fock ones
(`TDCIS_FIRST_LINE`). The atom is driven up to the top of the grid's frequency window,
1.1 times the highest frequency of the grid, or up to the stop of the drive band where
that is lower. A run that breaks the rule is refused when it is set up, with a
`TranslationError` that names both energies and a drive band that keeps the rule. So,
with the measured hole energies, a run without a band needs a short-wavelength limit
of 124.7 nm or longer (125 nm in round numbers), and a run on a grid that reaches
further needs a band whose stop wavelength is 113.4 nm or longer. With the
Hartree-Fock hole energies the two figures are 121.7 nm and 110.7 nm. The rule
holds for every Kerr policy. `TDSEConsistency(band_rule=False)` admits such a run with
a `TDSEConsistencyWarning`, for a study of the line; it does not change the run's
identity.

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
section 4.7. Its ratio is a declared number that solprop does not measure. Two
controls in a propagation over 2 cm are reported below; no longer propagation is.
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
# 0.4682 is the ratio of the provider's argon preset at 800 nm. This small basis has
# its own, which was not measured.
complement = dataclasses.replace(
    argon_response, kerr_model="optmat_complement", cubic_ratio=0.4682
)
assert complement.cubic_ratio == 0.4682 and argon_response.cubic_ratio is None
```

Measured on single atoms, for the provider's argon preset: $r=0.4682$ at 800 nm
(588.8 of optmat's 1257.7 atomic units). Angular limits of $l\le 4$, $l\le 14$,
$l\le 20$ and the preset's $l\le 30$ for the active electron agree to four figures. At other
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

**In a propagation,** two controls over 2 cm with a weak 25 fs pulse at 800 nm, on
a small basis (SEP 56, Phase 2). With the atom's current set to zero the run shows
0.5318 of the Kerr-only run's effect, where $1-r$ is 0.5316. With the atom, the run
agrees with the Kerr-only run at the pump to 0.7% of the Kerr effect, and its third
harmonic is 16% larger in field. That is near what the single-atom numbers above
give, where the third harmonic of 800 nm has 1438 atomic units against the 1258 of
optmat's constant (14% more) and the fit to measurements has 1484. The larger
third harmonic is the model's dispersion of the third order, which this policy is
meant to keep. No longer propagation with this policy is reported.

**The declared ratio is measured at the start of each run.** The ratio above belongs
to that preset and to a reference wavelength of 800 nm, so the
[consistency check](#the-weak-field-consistency-check) of a run with this policy also
asks the provider for the Kerr coefficient of the run's own basis at the run's
reference wavelength (`hacc.kerr_coefficient`, one more provider call, charged to
`max_atomic_calls` as a diagnostic). It divides the coefficient by optmat's at that
wavelength, in the same units and convention, and compares the result with
`cubic_ratio`. The tolerance is the residual that the provider returns with the
coefficient, relative to the measured ratio: the misfit of an instantaneous cubic
over the band of the provider's pulse, 0.70% at 800 nm for the preset. One
coefficient describes the model's Kerr term across a pulse's band no better than
that. A declared ratio outside the tolerance is refused with a `TDSEConsistencyError`
that gives both ratios, both coefficients and the residual;
`TDSEConsistency(ratio_rule=False)` admits the run with a `TDSEConsistencyWarning`
that gives the same numbers. A ratio taken at another pump wavelength is 4% or more
away and is refused.

{func}`~solprop.driver.tdse_consistency.check_consistency` makes the same
measurement without a propagation, and returns the decision without raising. Its
`ratio` holds the outcome, the declared and measured ratios and the tolerance:

```
result = check_consistency(complement, TDSEExecution(), reference_wavelength=800e-9)
ratio = result.ratio
print(ratio.outcome, ratio.declared, ratio.measured, ratio.tolerance)
```

The provider's record is cached with the linear check's, per basis, provider
revision and reference wavelength, so a second run of the same model makes no call;
the comparison with the declared number is repeated on every run. A run's record
holds both ratios, both coefficients, the residual and the provider's protocol under
`tdse.consistency.ratio`. The measurement is not made when the linear check has
refused the run or when `enforce=False` skips the whole check; the skipped run's
warning says that the ratio is unchecked. The provider's own pulse and record define
the coefficient, so the call is not written to a
[raw response archive](#the-raw-response-archive). On the argon preset the
call took 73 s on 16 cores of a cluster node; the whole check, with the linear call
and the model's preparation, took 17 minutes the first time and under a minute from
the cache. The
provider measures the coefficient for wavelengths from 400 nm to 1,600 nm: a run with
this policy at a reference wavelength outside that range is refused before any
provider call, and needs `enforce=False`, which also skips the linear check.

### The demonstration segment

The route has been run over one segment: a 113 µJ, 800 nm pulse over the last
1.4 m of a 2.6 m hollow fibre of 125 µm core radius filled with 42.7 mbar of
argon, from a plane before its compression point to the exit, on a grid with a 125 nm limit and the
[drive band](#the-drive-band), with the provider's preset, six rows, a 60 fs
[atomic window](#the-atomic-window) with the continued source and the
[cubic complement](#the-cubic-complement). Thirteen more runs changed one
setting each, or the window together with the continued source. The measure is the largest change over the saved planes, in the field's
relative norm and in the energy between 120 and 260 nm, set against the difference
between the argon run and a run with the default ionisation rate: 0.65 in the
field, and 2.9% of the pulse energy in that band, each the largest over the planes.
A change below one fifth of that difference was the criterion.

| Changed | Field | Energy, of the difference from the default rate |
|---|---|---|
| Box, 80 to 120 bohr | 0.2% | 0.4% |
| Absorber's infinite order, 16 to 24 | 0.05% | 0.1% |
| Gauge radius, 16 to 24 bohr | 2.0% | 0.1% |
| Spectral cut and step, 1.2 times the steps | 0.001% | below 0.001% |
| Rows, six to eight | 0.1% | 0.1% |
| Drive band, pass and stop from 137 and 124.5 nm to 145 and 131 nm | 1.0% | 2.7% |
| Window, 40 or 80 fs for 60 fs | 1.7%, 1.2% | below 0.1% |
| Window without the continued source, 40 or 80 fs | 22%, 19% | below 0.1% |
| Hartree-Fock for the measured thresholds | 9.2% | 27% |

The tolerance of the step controller, halved, changes the field by 0.2% and the
energy by 0.6% on these measures. A change below that is not resolved: the box,
the infinite order, the cut and the rows on both measures, and the energy for the
gauge radius and the window.

- **What passes.** Every setting but the thresholds, the window with the continued
  source included, is below the criterion on both measures.
- **The window needs the continued source.** Without it a 40 or an 80 fs window
  changes the exit field by a fifth.
- **The thresholds are the route's accuracy.** With Hartree-Fock thresholds in
  place of the measured ones the energy between 120 and 260 nm at the exit changes
  by 14%, which is as much as the argon run differs there from the run with the
  default rate. That is a property of the model, not of its numerics.
- **The balance of the source's work was not closed.** Summed over the segment
  the work is 0.5% from the change of the pulse energy relative to a run without
  the atom. The comparison did not account for the different linear loss of the
  two spectra, to which a rough estimate attributes most of the 0.5%. The
  tolerance the check set, the energy error of a relaunch ($9\times10^{-7}$), was
  missed by three orders of magnitude
  ([#1072](https://github.com/LupoLab/solprop/issues/1072)).
- **Cost.** The baseline made 3.8 evaluations of the source per centimetre at about
  510 s each on 16 cores of a node with two AMD EPYC 7763 processors: 75 hours for
  the 1.4 m. An 80 fs window cost about 780 s a step and eight rows about 900 s. The nodes
  were shared, so these are costs and not timings.
- **Not covered.** One pulse energy over the whole segment (a second, 155 µJ, over
  14 cm for the step record), one pressure, no window beyond 80 fs, no run on a
  GPU, and no comparison with a measurement.

## An external atom

The atom need not be the provider's. `model="external"` takes the two currents from a
model of your own: a rate law, a reduced model, a table, another solver
([SEP 64](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0064-external-atom.md)).
Everything around the atom is the same: one mode or [several](#several-modes), the
radial nodes, the atomic window, the gated source, the archive, the call accounting and
the resume rules. Pyroraptor is not needed.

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
        escaped_norm=fraction,
    )
```

Its declaration names it. The name is the only thing that identifies a law, so change it
when the law changes:

```python
atom = ExternalAtom(
    "cubic-and-rate-1",
    form="law",
    closed_current=True,
    escaped_norm=True,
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
the atom. Without it the run warns: such an atom is a research control. `max_peak_intensity`
is the intensity the model is meant for, in W/m²; a call above it is flagged with a
`TDSEDomainWarning`.

`escaped_norm=True` states that the atom also returns how many electrons have left, between
0 and 1. The source then [goes on after the window](#continuing-the-freed-electron-current)
with their current, as for the built-in atoms; an atom without it gets the held source.
The number is one of two things. A solver counts the electrons beyond a sphere, whose
radius is `escape_radius` in m. A rate law returns its ionised fraction, as the one above
does, and leaves `escape_radius` at `None`.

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
                                        (with the escaped norm and its radius for a
                                        continued source)
    exception/                          when the evaluation raised
  trials/trial_NNNNNNNNN                whether an optical trial was accepted or rejected,
                                        appended when the stepper decides
```

An evaluation of a [continued source](#continuing-the-freed-electron-current) also
stores, per node, the escaped norm at the window's last sample, the three diagnostics
of the term and the provider's bound on its neglected current there
(`ArchivedEvaluation.continuation`).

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
about 0.13% (accuracy), 0.2% (box) and 0.12% (gauge) on a strongly driven 800 nm
waveform. These are distances from the converged result of each model, not from helium:
haCC(1) and haCC(5) state the same accuracy, and the sources they give on such fields differ
by 2–5% in the 90–200, 200–320 and 320–1600 nm bands. The propagation comparisons below were
made with version 1 of the presets. For haCC(1), a 6-node field-scale radial rule agrees with 16 nodes to 0.65%
over 90 nm–1.6 µm and 1.24% over 90–200 nm. Over an 81 mm segment ending at a capillary's
exit, haCC(1) and haCC(5) differ by 0.17% over the full band and 1.8% over 90–200 nm,
SAE and haCC agree to 0.3–0.4% and 1–3%, and the rate model gives 24–27% less 90–200 nm
energy than the atomic models. These are model differences over one segment, not errors
against an exact solution.

## Accuracy and limitations

- **Research status.** Every calibration record is `status="research"`, with no assigned
  uncertainty. Propagation has been demonstrated over short segments, about 8 cm each,
  near the end of helium capillary compressors, and over the last 1.4 m of one argon
  capillary ([above](#the-demonstration-segment)), not over a full capillary, and an
  optical-tolerance study exists only for one of the helium segments.
- **The atomic window.** After the window the atom is no longer driven. By default
  the [continued source](#continuing-the-freed-electron-current) keeps the current
  of the electrons freed inside it; the held source (`continuation="none"`) loses
  that too. For haCC at the default 60 fs, the held source of a single call differs
  from a 100 fs one by about 1.2% over the band, 3–4.5% above 900 nm and 0.4% over
  90–200 nm, and the SAE record's history sensitivity is larger (above). The
  continued source restores the infrared part of this loss: on single calls, for
  those two planes, it leaves 0.07 and 0.08% over the band, 0.10 and 0.16% above
  900 nm and 0.14% at 90 to 200 nm. A longer window needs a time grid that holds
  it: with the continued source, `TDSEAtomicWindow(duration=100e-15)` on a
  `trange=60e-15` grid is refused, so widen `trange` with it. What
  the continued source does not restore is the atom's own emission after the window,
  which is ultraviolet: for argon at $2\times10^{14}$ W/cm², a 60 fs window on a
  25 fs pulse differs from a 90 fs one by 2.2% in the ultraviolet, with or without
  the term. In propagations the exit spectra of a 60 fs and a longer window differ
  by about 1.2% for argon and by less than the step controller's noise for helium
  (above).
- **The SAE scale** is empirical and sampled at three wavelengths; the ultraviolet
  references and the higher-order scaling are extrapolated, and the radial lattice and
  exterior scaling are unqualified.
- **The optical band** reaches 120 nm (SAE) or 90 nm (haCC) numerically; that is not a
  claim of validated ultraviolet accuracy.
- **Argon TDCIS** is unqualified here, with a custom basis or with the provider's
  preset: a total current that changes by about 1% between box radii of
  80 and 120 bohr, singlet configurations without spin-orbit coupling, and a static
  polarisability 18% above argon's. With the cubic
  replacement its source is not the model's response for drive content within about
  1 eV of the model's first line: use a drive band and a short-wavelength limit of
  125 nm or longer ([above](#argon-tdcis)). A run that drives the atom closer to the
  line is refused for every policy unless `TDSEConsistency(band_rule=False)`.
- **Scope.** Helium, and argon at research status, one scalar HE₁₁ mode, or HE₁₁ to HE₁ₘ in one
  polarisation ([several modes](#several-modes)), on the uncoupled modal capillary route,
  `numpy_ref` and the native CPU build (a native GPU build refuses it by name). Double ionisation, ionic
  channels beyond $n=2$, ion motion, collisions, recombination and space charge are
  omitted.
- **Cost.** Each source evaluation is a full atomic calculation at every node: about a
  minute or more per call on a many-core CPU or a data-centre GPU (haCC(1), six nodes,
  60 fs: 55 to 85 seconds on 32 cores of an AMD EPYC 7763 with the version-2 presets,
  after 10 to 13 minutes of set-up the first time), and several times more for haCC(5).
  Size `memory_limit` and `max_atomic_calls` before a campaign.

See also §10.6 of the primer's [ionisation chapter](../../primer/ionisation.md),
[radial nodes for expensive responses](../waveguides/radial-quadrature.md), and the API
reference of {mod}`solprop.nonlinear.tdse`, {mod}`solprop.driver.tdse` and
{mod}`solprop.driver.tdse_consistency`. The native backend's TDSE response and the provider's
worker process are [SEP 49](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0049-tdse-on-native.md);
the argon TDCIS route is [SEP 56](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0056-argon-tdcis-target.md).
