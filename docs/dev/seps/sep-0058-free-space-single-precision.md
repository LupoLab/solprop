# SEP 58 — Single precision on the free-space grids

| | |
|---|---|
| **SEP** | 58 |
| **Title** | Single precision on the free-space grids |
| **Author** | John Travers |
| **Drafting agent** | Fable 5.2 |
| **Status** | Draft |
| **Review status** | Not reviewed |
| **Reviewers** | — |
| **Type** | Feature |
| **Created** | 2026-12-10 |
| **Resolution** | — |
| **Requires** | [SEP 57](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0057-transverse-index-structure.md) |
| **Supersedes** | — |
| **Superseded-by** | — |
| **Implementation** | — |
| **Manual pages** | — |

## Part I — Proposal

### 1. Abstract

This SEP proposes an opt-in `precision="single"` for free-space propagation on the
native backend. The state, the stage registers and the transforms are held in IEEE 754
binary32. Phase arguments, the formation of every table, the step control and every sum
stay in binary64. The scope is the Cartesian, line and radial grids with the Kerr and
Raman responses and the transverse index profile of SEP 57, including a profile that
varies along z. Every other route and response keeps binary64 and refuses the option.
`numpy_ref` gains no single-precision path.

The use is the large Cartesian run: a graded-index fibre supercontinuum whose state
decides how fine a grid one GPU holds and how long the run takes. A prototype measured
the proposal before it was written, and again after
[#1027](https://github.com/LupoLab/solprop/pull/1027) reduced what binary64 holds on
a device (§3.3). Binary64 now runs 256 × 256 points of 27 648 bins on one 141 GB card, so
single precision is no longer needed for that grid to fit. What it gives is time and
the next grid. On a 48 GB card with slow binary64 it ran the same grid 2.4 times faster
(2.7 with Raman) and held twice the points: 224 × 224 against 160 × 160. Earlier
measurements gave 1.5 to 1.8 times on a 141 GB card and 1.3 to 1.5 on CPU nodes. The
prototype also found that a single-precision transform pair is not energy-neutral, and
that a gain measured at the phase planes removes the resulting drift (§4.3, §4.4).

Success is judged by the memory held, the end-to-end time against binary64 on the same
build, agreement with binary64 inside an accuracy envelope fixed before the comparison,
and a noise ensemble that is statistically the same in both precisions (§7). The first
phase carries a stop rule (§11).

### 2. Motivation and scope

**The use case.** SEP 57 put a graded-index fibre on the Cartesian grid. Its production
grid is 128 × 128 points on an envelope grid of 27 648 bins: a state of 7.2 GB in
binary64. One metre of fibre is 32 484 lattice intervals. The same fibre at 256 × 256
has a state of 29 GB.

When this SEP was first drafted the engine held between six and ten states on a device,
and 256 × 256 did not fit a 141 GB card in binary64. That was its first motive.
[#1027](https://github.com/LupoLab/solprop/pull/1027) has since brought binary64 to a
little over four states (§3.3), and that grid runs. Single precision now gives two
things: a grid of twice the points on the same card, and the same grid in less time.

| Card | Largest grid in binary64 (27 648 bins) | In single |
|---|---|---|
| 48 GB (NVIDIA A40) | 160 × 160, measured | 224 × 224, measured |
| 141 GB (NVIDIA H200) | 288 × 288, measured in #1027 | about 400 × 400, estimated |

The estimate is twice the points of binary64's limit, which is what the 48 GB card
measured (§3.3). It was not run. The host holds the launch and the outputs in binary64
whatever the precision, and at these sizes that becomes a limit of its own (§6.5).

In time, single precision ran the 128 × 128 grid 2.4 times faster on the 48 GB card,
whose binary64 is slow, and the earlier measurements gave 1.5 to 1.8 on the 141 GB
card (§3.3). On CPU nodes the long runs are weeks, and the prototype's gain there is
1.3 to 1.5, not two (§6.6).

**Noise.** The motivating runs carry quantum noise, so the proposal cannot assume a
noiseless field. §4.7 sets the noise against the rounding, and §7 qualifies it with an
ensemble.

**In scope.**

- The free-space grids: Cartesian, line and radial (the radial grid subject to Q1).
- The Kerr response, the Raman response, the transverse index profile of SEP 57, and a
  profile that varies along z.
- `LowStorageRungeKutta()` and `RungeKutta()`, with and without the lattice of SEP 57.
- Input and modified noise models.
- The native backend, on CPUs and on CUDA and HIP devices.

**Not in scope.**

- Every waveguide and modal route, the coupled flow, the dispersive response and the
  far field. They refuse `precision="single"` by name.
- Gas ionisation and plasma. The withdrawn SEP 36 found a noisy radial filament in gas
  to be the one case where binary32 rounding was as large as the seed's own effect
  (§3.1).
- The `Multistep()` stepper (Q3).
- A single-precision path in `numpy_ref` (§6.3).
- Mixed precision as a user's choice. The option has two values.
- Further reductions of the binary64 state: a state over the active bins alone, or a
  launch symmetry. They are separate changes and multiply with this one (§10).

### 3. Context

#### 3.1 The earlier precision work

- [SEP 33](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0033-single-precision-mlx.md)
  gave `numpy_ref` and the retired `mlx` backend a single-precision path on the fibre
  and capillary routes. Its §4 set out the rules this SEP keeps: a propagator's argument is
  formed in binary64 and rounded once, and error control runs in binary64.
- [SEP 36](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0036-native-reduced-precision.md)
  put single and mixed precision on the native engine, on every route SEP 33 covered,
  as an engine templated over three precision policies. It was implemented through four
  phases and withdrawn. Its record gives the reasons: about 4 700 lines of source and
  3 100 of tests, every later change compiled and qualified in three policies, and
  gains of 1.1 to 1.7 on CPUs and 1.1 to 1.2 on GPUs with full-rate binary64, measured
  on fibres and capillaries whose steps are bound by kernel launches and copies. Its
  noise study passed the supercontinuum cases by 60 to 67 dB and failed a noisy radial
  filament in gas.
- [ADR-077](../decisions.md) then made solprop binary64 only and removed the remaining
  single-precision code.

This SEP differs from SEP 36 in five ways, each chosen to keep its cost down.

1. One family of routes, where the state is large and the step is transforms and
   element-wise passes over it.
2. Two precisions, not three. SEP 36's mixed mode kept the state in binary64, and its
   memory fell only to 0.85 to 0.90 on Cartesian runs. Only a single-precision state
   halves the memory.
3. One engine source built twice, not a templated engine (§6.1).
4. No single-precision reference: single is qualified against binary64 on the same
   engine (§6.3).
5. Measurements at production sizes, end to end, before the proposal (§3.3).

#### 3.2 What solprop does today

- The free-space routes are described in the manual's free-space pages and in
  [algorithms.md](../algorithms.md); SEP 57 added the index profile and its lattice of
  phase planes.
- The native engine is one class shared by every route, about 19 000 lines of the
  51 000 in `native/`. Its state is `Kokkos::complex<double>` throughout, and `double`
  carries both state data and phase arguments.
- The build links double-precision FFTW only, and Kokkos Kernels is instantiated for
  `double` only.
- [#991](https://github.com/LupoLab/solprop/issues/991) set the goal of 256 × 256 on
  one device of 141 GB in binary64. [#1027](https://github.com/LupoLab/solprop/pull/1027)
  met it, and the issue is closed (§3.3). Two of its candidates, a state over the
  active bins alone and a launch symmetry, were not needed and are not done (§10).
- [#367](https://github.com/LupoLab/solprop/issues/367) tracks GPU performance leads.

No open issue must be resolved first. SEP 57's implementation is merged.

#### 3.3 Measurements behind this proposal

A prototype was built on SEP 57's implementation: a compile-time switch that makes the
engine's state scalar binary32 (§6.1), with real single-precision FFTW, and CUDA. It is
not proposed for merging. Its binary64 build is bitwise identical to its base over 100
intervals with Kerr and Raman. The prototype and its raw data are kept with the
project's development records.

The grids are SEP 57's fibre (26 µm core radius, $\Delta = 0.0088$, 1064 nm) under
`LowStorageRungeKutta()` on the default interval, 30.8 µm, of SEP 57's lattice of phase
planes (algorithm 4A of [4]):

| Name | Grid |
|---|---|
| E128 | 128 × 128 × 27 648 bins (envelope grid, 40 ps) |
| F128 | 128 × 128 × 12 288 bins (field grid, 6 ps) |
| E256 | 256 × 256 × 27 648 bins |
| R200 | 200 radial points × 81 920 bins |

**Two sets of measurements.** The first (2026-12-10) is on SEP 57's implementation as
it was merged. Main then changed in two ways that bear on it.

- [SEP 59](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0059-band-filling-fields.md)
  made the envelope grid sample time on twice its bins. E128 and E256 no longer take
  the rank-3 Kerr transform that the first device measurements ran.
- [#1027](https://github.com/LupoLab/solprop/pull/1027) reduced what a device run holds,
  the subject of [#991](https://github.com/LupoLab/solprop/issues/991). The node
  chunk's buffers are sized after the march's own arrays are counted. The planes'
  transforms run in slabs where the library asks a work area of the state's size. The
  in-stage absorber's buffers are held only when it is used. Loops over a whole state
  take a 64-bit index, so a state above $2^{31}$ elements runs. The launch is built in
  blocks, which took the host's peak at E256 from 116 GB to 47 GB.

Binary64 after #1027, from its own record, with the flow recomputed:

| Grid | Card | Device peak | Seconds an interval |
|---|---|---|---|
| E256 | NVIDIA H200 (141 GB, 140 GiB) | 111.1 GiB, 4.1 states | 2.70 |
| E256 with Raman | NVIDIA H200 | 113.2 GiB | 3.90 |
| 288 × 288 × 27 648 | NVIDIA H200 | 137.8 GiB | — |
| 320 × 320 × 27 648 | AMD Instinct MI325X (256 GB) | 216.3 GiB | — |

One metre of E256 on the H200 is 24 hours in binary64.

The second set (2026-12-16) is the prototype rebased on main after #1027, on one
NVIDIA A40. No other machine was measured again. Where the sets differ, the second
stands.

**Second set: one NVIDIA A40 (48 GB, 45 GiB).** Kerr and the profile, the flow
recomputed (the device default), the node chunk chosen by the engine. Times are seconds
for one lattice interval, from the difference of two run lengths.

| E128 | binary64 | single | ratio |
|---|---|---|---|
| Seconds an interval | 7.07 | 2.92 | 2.42 |
| The same, gain measured at every 16th plane | — | 2.95 | 2.40 |
| Seconds an interval, with Raman | 10.64 | 3.97 | 2.68 |
| Device peak | 28.7 GiB | 16.4 GiB | 0.57 |
| Device peak, with Raman | 29.9 GiB | 18.7 GiB | 0.62 |
| Host peak | 11.9 GiB | 11.9 GiB | 1.00 |

- The binary64 column reproduces #1027's own figures for this card (28.7 GiB, 7.08 s).
- The four arrays of the state's size (the state, two registers and the transverse
  scratch) are exactly half in single precision: 3.375 GiB each against 6.75 GiB. The
  peak is more than half because #1027's rule gives the node chunk a quarter of what
  the march leaves, and single precision leaves more. The engine spends the spare
  memory on larger chunks.

The largest grid at 27 648 bins, stepping the points a side:

| Points a side | Precision | Device peak | Seconds an interval | Host peak |
|---|---|---|---|---|
| 144 | binary64 | 35.3 GiB | 9.15 | 14.7 GiB |
| 160 | binary64 | 42.9 GiB | 12.30 | 18.1 GiB |
| 168 | binary64 | fails to allocate | | |
| 192 | single | 31.9 GiB | 7.58 | 25.5 GiB |
| 208 | single | 36.7 GiB | 8.21 | 29.9 GiB |
| 224 | single | 41.9 GiB | 9.41 | 34.5 GiB |
| 232 | single | fails to allocate | | |

- Single precision holds 1.96 times the points of binary64 on this card, and at those
  limits takes 0.39 of binary64's time a point. One metre is 85 hours at 224 × 224 in
  single precision and 111 hours at 160 × 160 in binary64. At E128 it is 26 hours
  against 64.
- The host's peak is about 1.7 binary64 states in both precisions, because the launch
  and the crossing are binary64 (§6.5).
- On 768 × 768 points of 512 bins, a plane size at which cuFFT asks binary64 for a work
  area of the state's size, binary64 held 22.2 GiB with that work area kept to half a
  state by the slabs. Single precision held 11.4 GiB and its plans asked for no work
  area. This is one size: the single-precision plans' work areas were not surveyed.
- Each row of the largest-grid table is one pair of runs. E128's times repeated to
  0.3 %.

**First set (before SEP 59 and #1027).** These are what the proposal was first written
from. Their binary64 device peaks are superseded by the tables above, and their E128
and E256 device times are for a transform path those grids no longer take. They stay
as the record, and as the only figures for the H200 in single precision, the CPU
nodes, F128 and R200.

Device memory, the peak a real run held:

| Grid | Card | binary64 | single |
|---|---|---|---|
| E128 | NVIDIA A40 (48 GB, 45 GiB) | fails to allocate | 24.0 GiB |
| E128, flow recomputed | NVIDIA A40 | 40.6 GiB | 20.6 GiB |
| E128 with Raman | NVIDIA A40 | 44.2 GiB | 22.4 GiB |
| E128 | NVIDIA H200 (141 GB) | 62.3 GiB | 31.9 GiB |
| F128 | NVIDIA H200 | 19.0 GiB | 9.3 GiB |
| R200 | NVIDIA H200 | 7.1 GiB | 4.1 GiB |
| E256 | NVIDIA H200 | fails to allocate | 92.7 GiB |
| E256 with Raman | NVIDIA H200 | not run | 83.4 GiB |

These peaks include a transform work area and node-chunk buffers that #1027 has since
bounded: 9.2 states in all on the H200 at E128, 6.9 at E256. Every row but the one
marked also used a tabulated half-step flow (`propagator_mode="tabulate"`), which is
one more array of the state's size. A device build recomputes the flow by default.

Time for one lattice interval, from the difference of two run lengths, in seconds:

| Grid | Machine | binary64 | single | ratio |
|---|---|---|---|---|
| E128 | NVIDIA H200 | 0.508 | 0.344 | 1.48 |
| E128 with Raman | NVIDIA H200 | 0.686 | 0.473 | 1.45 |
| F128 | NVIDIA H200 | 0.171 | 0.097 | 1.77 |
| R200 | NVIDIA H200 | 0.017 | 0.014 | 1.19 |
| E256 | NVIDIA H200 | — | 1.37 | — |
| E128 | NVIDIA A40 | — | 1.93 | — |
| E128, flow recomputed | NVIDIA A40 | 5.33 | 2.46 | 2.17 |
| E128 with Raman | NVIDIA A40 | 6.87 | 2.50 | 2.74 |
| F128 | NVIDIA A40 | 1.92 | 0.582 | 3.30 |
| R200 | NVIDIA A40 | 0.319 | 0.053 | 6.0 |
| E128 | 48 cores, AMD EPYC 9R45 | 7.95 | 5.44 | 1.46 |
| E128 with Raman | 48 cores, AMD EPYC 9R45 | 9.77 | 6.78 | 1.44 |
| F128 | 48 cores, AMD EPYC 9R45 | 1.91 | 1.24 | 1.54 |
| R200 | 48 cores, AMD EPYC 9R45 | 0.223 | 0.114 | 1.96 |
| E128 | 18 cores, Intel Xeon Gold 6240 | 28.0 | 21.0 | 1.33 |
| F128 | 18 cores, Intel Xeon Gold 6240 | 7.72 | 5.29 | 1.46 |
| E128 | 36 cores, two Intel Xeon Gold 6240 | 21.5 | 14.6 | 1.47 |
| F128 | 36 cores, two Intel Xeon Gold 6240 | 5.14 | 3.41 | 1.51 |

By these figures one metre of E256 on one H200 was 12.4 hours in single precision. It
was not measured again, and binary64 now takes 24 hours there. Between the two sets the
A40's interval at E128 went from 5.33 s to 7.07 s in binary64 and from 2.46 s to 2.92 s
in single precision. Recomputing the flow cost the single-precision run 27 % on the A40
(2.46 s against 1.93 s): the flow's argument, sine and cosine are binary64 work on a
card with slow binary64.

**Accuracy** is §4's subject. In short: after 20 intervals the two precisions differ by
$1.2\times10^{-6}$ of the field. Beyond that the difference is governed by one effect,
an energy drift from the transforms of 0.15 to 1.4 % a metre, which a measured gain a
plane removes.

**Cost in code.** The prototype changed 55 files of `native/`, adding 1 215 lines and
removing 764. §6.7 turns that into an estimate. Rebasing it across about 120 commits of
main, #1027 among them, met three conflicts of one or two lines each. One rule of #1027
then had to follow the precision: the device's memory budget counts 16 bytes an element
(§6.2).

### 4. Theory

Throughout, $u = 2^{-24} \approx 6.0\times10^{-8}$ is the unit roundoff of binary32
[5], and $N$ counts lattice intervals. "The field error" is
$\lVert\psi_{32} - \psi_{64}\rVert / \lVert\psi_{64}\rVert$ over the whole state.

#### 4.1 The contract

| Held or computed in binary32 | Held or computed in binary64 |
|---|---|
| The state and every array of its size: registers, stage rows, scratch | Coordinates, frequencies, $z$, the step and the controller |
| The transforms, transverse and temporal | Every phase argument, and the sine and cosine a table is formed from |
| The tabulated propagators and masks, after they are formed | Every sum: energies, error norms, statistics, monitors |
| The response's element-wise products | The plane gain (§4.4) and the product that applies it |
| The radial transform matrices, after they are formed | Everything that crosses to Python |

A value moves from binary64 to binary32 by one rounding, and from binary32 to binary64
exactly. The crossing to Python stays binary64: fields are narrowed at upload and
widened at export, so outputs, checkpoints and the output schema keep their types.

#### 4.2 Random rounding

Each element-wise pass and each transform leaves a relative error of a few $u$ in every
element, with no fixed sign. Over $N$ intervals these add as a random walk. The
prototype measured a field error of $1.2\times10^{-6}$ after 20 intervals on FFTW and
$1.7\times10^{-6}$ after 40 on cuFFT with the drift of §4.3 removed, that is
$2.7\times10^{-7}\sqrt N$. Over one metre this term is about $5\times10^{-5}$.

The transforms' share follows the standard bound for a radix-2 transform of length $n$,
a relative error of order $u\log_2 n$ in the 2-norm [1, 2].

#### 4.3 A single-precision transform is not energy-neutral

The bound of [1] is a norm. Part of the error it bounds is systematic. A transform's
butterflies multiply by constants (for a power of two, $\sqrt{1/2}$ among them) that are
rounded to binary32 once and used in every transform. The computed transform is
therefore $\tilde{\mathsf F} = \mathsf F(\mathsf I + \mathsf E)$ with a fixed operator
$\mathsf E$ of norm a few $u$. Its Hermitian part changes the energy
$W = \lVert\psi\rVert^2$ by

$$
\frac{\delta W}{W} = \frac{2\langle\psi|\mathsf E_H|\psi\rangle}{\langle\psi|\psi\rangle},
$$

which has the same sign and nearly the same size for every field. Measured on white
noise, in units of $u$:

| Library | One forward transform | A pair |
|---|---|---|
| FFTW [3], single precision | −0.9 to −1.8 | −1.4 to −3.3 |
| cuFFT, single precision | −0.6 to −3.6 | −0.9 to −6.7 |

The range is over sizes; powers of two are worst. Over random fields of one size the
spread is 0.004 to 0.02 $u$, and a smooth beam sees 70 to 80 % of the white-noise
value. A radix-2 transform written for the purpose reproduces the loss (−0.9 to
−1.1 $u$), and loses it when its twiddle products are formed in binary64. In binary64
the same effect is $10^{-9}$ times smaller. Multiplying by unit phases, in either
precision, showed no bias.

**Where it acts.** The transforms inside a stage act on the source, where a relative
error of $u$ is an error of $u$ in a nonlinear coefficient. A phase plane of SEP 57
transforms the state itself, to real space and back, once an interval. So on a run with
a profile the energy drifts linearly:

$$
\frac{W_N}{W_0} - 1 \approx -c\,N\,u ,
$$

with $c$ measured between 0.75 (FFTW, 72 points) and 7 (cuFFT, 256 points): 0.15 to
1.4 % a metre. A run without a profile on the Cartesian grid has no such planes. A
radial plane goes through rounded matrices in place of transforms, and shows the same
effect with the other sign and a smaller size: the energy rose by $0.19\,u$ an interval
over 3 000 intervals, where the field error reached $8\times10^{-5}$.

**What it does to the field.** Alone, the drift is a uniform attenuation. Through the
Kerr phase it becomes a phase error that grows as $N^2$:

| Intervals | Energy, single minus binary64 | Field error |
|---:|---:|---:|
| 100 | $-5.8\times10^{-6}$ | $3.7\times10^{-6}$ |
| 1 000 | $-6.0\times10^{-5}$ | $5.2\times10^{-5}$ |
| 3 162 | $-2.3\times10^{-4}$ | $4.2\times10^{-4}$ |
| 10 000 | $-7.4\times10^{-4}$ | $3.0\times10^{-3}$ |

(72 × 72 points, 576 bins, Kerr and the profile, FFTW, 0.31 m.) On case A of §4.7, at
eight times the power, the field error reached $2.7\times10^{-3}$ after 3 000
intervals.

#### 4.4 The plane gain

A plane of SEP 57 is unitary when the profile is lossless: it multiplies by a phase in
real space. The engine can therefore measure what its own transform pair did. Let $W$
and $W'$ be the state's energy before and after a plane, each summed in binary64, with
the plane's factor scaled by $1 + g$. Then

$$
g \leftarrow (1 + g)\sqrt{W / W'} - 1
$$

is the gain that would have left the energy unchanged, and the next plane uses it.
$g$ is of order $u$, so $1 + g$ is not a binary32 number: the plane's product is formed
in binary64 and rounded once,
$\psi \leftarrow \mathrm{fl}_{32}\bigl[(1+g)\,e^{-i\phi}\,\psi\bigr]$.

- The measurement is two sums over the state. It is taken across the transform pair
  and the phase alone, before the mask and any absorber.
- A lossy profile is not unitary. Its plane's known attenuation is divided out of
  $W'$ before the ratio is taken.
- $g$ is a property of the transform library, the grid and, weakly, the field. It is
  recorded in the run's metadata.

**Measured.** The case of §4.3's table, at 10 000 intervals:

| Plane gain | Energy, single minus binary64 | Field error |
|---|---:|---:|
| None | $-7.4\times10^{-4}$ | $3.0\times10^{-3}$ |
| Fixed, fitted on the first 200 intervals | $-1.2\times10^{-4}$ | $5.4\times10^{-4}$ |
| Measured at every plane | $-2.8\times10^{-5}$ | $2.2\times10^{-4}$ |
| Measured at every 16th plane | $-3.1\times10^{-5}$ | $2.3\times10^{-4}$ |
| Measured at every 256th plane | $-3.8\times10^{-5}$ | $2.4\times10^{-4}$ |

- A fixed gain is not enough: the bias follows the field as it broadens. A gain that
  is measured holds the energy 26 times better than none, and how often it is measured
  matters little (Q4).
- What is left, $2\times10^{-4}$ after $10^4$ intervals, is the size §4.5 predicts for
  the rounded tables, and grows linearly, not quadratically.
- On cuFFT at E128 one fitted constant, $g = 1.84\,u$, took the energy's change over 40
  intervals from $-1.4\times10^{-5}$ to $-4\times10^{-8}$ and the field error from
  $7.2\times10^{-6}$ to $1.7\times10^{-6}$. A second card of another model fitted the
  same constant.
- In the second set of §3.3, on cuFFT with the gain measured at every 16th plane,
  E128's energy changed by $-3.6\times10^{-7}$ over 40 intervals against
  $-1.4\times10^{-5}$ without a gain. On 96 × 96 points of 6 912 bins the field error
  after 40 intervals was $2.2\times10^{-6}$ against $7.7\times10^{-6}$.
- Cost: none that could be measured on a CPU. E128 took 5.38 s an interval with the
  gain measured at every plane and 5.44 s without it, on 48 cores. On the A40,
  measuring at every 16th plane took about 1 % of an interval (2.95 s against 2.92 s).
- On a second case (1550 nm, 3 000 intervals) the field error fell from
  $5.2\times10^{-4}$ to $5.3\times10^{-5}$.

#### 4.5 Tables that are rounded once

A tabulated propagator is formed in binary64 and rounded once, so each bin's factor has
a fixed error of up to $u/\sqrt2$ in modulus and in phase. Applied at every interval it
is a coherent term of size $N u$ in that bin, with no fixed sign across bins: SEP 33
measured $1.9\times10^{-4}$ after $10^4$ steps. It is the largest term left once the
drift is removed. Physically it is a fixed perturbation of the linear operator of up to
$u/\delta \approx 2\times10^{-3}$ rad/m in each bin's propagation constant, and as much
in its gain. SEP 57's lattice itself differs from the exact propagation constants by
0.004 to 1 rad/m at its default interval (its §4.4), so this term is below the scheme's
own error.

#### 4.6 Phase arguments

SEP 33 measured what happens when a phase argument is itself formed in binary32: an
error of $u$ relative to the argument, which is large when the argument is many
radians, and a field error of 0.19 after $10^4$ steps. The rule is kept: every argument
is formed in binary64. For a tabulated propagator this costs nothing in the march.

A plane's phase is formed inside its multiplication, one sine and cosine an element, so
there the rule has a price. The prototype compared three forms:

| A plane's phase | Field error at $10^4$ intervals | F128, seconds an interval |
|---|---:|---:|
| Argument, sine and cosine in binary64; product rounded once | $2.2\times10^{-4}$ | 1.24 |
| Argument in binary64; sine and cosine in binary32 | $2.1\times10^{-4}$ | 1.23 |
| All in binary32 | $2.1\times10^{-4}$ | 1.23 |

(Each with the gain measured at every plane.) On these runs the three do not differ,
in accuracy or in time: the arguments are a few radians, and the sine and cosine are a
small part of a plane. The binary64 form is therefore kept everywhere. It costs nothing
here, and it stays safe where an argument is large.

#### 4.7 Noise

One photon per mode puts a fixed energy in every mode of the grid. Rounding puts a
relative error of a few $u$ in every element at every pass, in proportion to the local
field. The ratio is what matters. On the two reduced cases below (0.13 and 0.16 µJ on
about $3\times10^6$ modes) the launch noise is 5 to $7\times10^{-6}$ of the pulse
energy, and the random rounding of §4.2 adds about $7\times10^{-14}$ of the energy an
interval: $2\times10^{-9}$ after a metre, three orders below the noise. At production
size (1 µJ on $4.5\times10^8$ modes) the launch noise is $8\times10^{-5}$ of the energy
and the margin is larger. A much stronger pulse on a much smaller grid narrows it, in
proportion to the energy per mode.

The rounding matters most in bins the pulse has not reached. There the noise is the
whole field, and the transforms spread rounding from the strong bins at $u\log_2 n$ of
the pulse.

**Measured,** as an indication: six seeds and a noiseless run in each precision, on
72 × 72 points over 3 000 intervals.

- Case A: 1064 nm, 0.4 MW, a beam launched off axis. Its broadening turned out to be
  coherent, the same with and without noise. This build had no plane gain.
- Case B: 1550 nm, anomalous dispersion, 0.15 MW and 1 ps, with the gain measured at
  every plane. Modulation instability grows from the noise: two halves of the binary64
  ensemble differ by up to 3 dB in its bands.

| | Case A | Case B |
|---|---:|---:|
| Field difference between two seeds | $2.7\times10^{-3}$ | $2.6\times10^{-3}$ |
| Field difference between precisions, same seed | $2.7\times10^{-3}$ | $5\times10^{-5}$ |
| The same, without noise | $2.7\times10^{-3}$ | $5\times10^{-5}$ |
| Ensemble-mean spectrum between precisions, largest and RMS | 0.022, 0.004 dB | 0.022, 0.003 dB |
| The same between two halves of the binary64 ensemble | 0.12, 0.025 dB | 3.2, 0.46 dB |

- With the gain, a seeded run in single precision reproduces binary64's shot to
  $5\times10^{-5}$, fifty times closer than two seeds are to each other, and no closer
  or further than a noiseless run. The noise is not amplifying the rounding.
- Without the gain (case A, and case B's same-seed difference then at
  $5\times10^{-4}$) the drift's phase error grows to the size of the noise's own
  effect within 0.1 m. The ensemble spectra still agree, but the shots do not.
- In both cases the ensemble spectra of the two precisions agree far inside the
  spread between seeds.

Six seeds on a small grid do not qualify the feature. §7 does that with SEP 36's
criteria.

#### 4.8 Error control and range

- Error norms, the controller and the step are binary64 (§4.1). An adaptive step's
  relative tolerance has a floor in single precision: the local error cannot be
  resolved below the rounding of a stage. SEP 33 set $10^{-6}$; phase 1 confirms it for
  these routes (Q5). On the Cartesian grid an adaptive `RungeKutta()` run over 300
  lattice intervals differed from binary64 by $1.2\times10^{-5}$, at the default
  tolerance and at $10^{-6}$ alike, with the drift of §4.3. The lattice march of SEP 57 takes
  fixed intervals and has no such control.
- Range. A field in V/m and its cube stay well inside binary32's $10^{\pm38}$, but a
  squared modulus of a strongly damped bin can fall below $10^{-38}$ and become
  subnormal, which is slow on CPUs. The single-precision build sets flush-to-zero and
  denormals-are-zero in its parallel regions, and phase 1 verifies that no kernel
  overflows on the production cases.

### 5. Proposed interface

```text
settings = SimulationSettings(
    integrator=LowStorageRungeKutta(),
    backend="native",
    precision="single",            # new; "double" is the default
    ...
)
simulation = Simulation.from_free(
    grid, space, SpatialMedium(fused_silica(), profile=profile), responses, launch,
    settings=settings,
)
```

- `SimulationSettings.precision` takes `"double"` (the default) or `"single"`, beside
  `backend`, and the recipe takes the same key (Q6). It is part of the numerical
  description of a run, so it is hashed with it and recorded in the output's metadata.
- `backend="numpy_ref"` with `precision="single"` is refused, naming `native`.
- A route, response or stepper outside §2's scope is refused by name. Nothing falls
  back to binary64 silently.
- Outputs keep their types: fields are complex128 and statistics float64. A checkpoint
  holds the state widened, so a run may resume in either precision; a resume agrees to
  rounding, as it does today.
- The memory estimate and the ledger report the single-precision sizes.
- The run's metadata records the plane gain: its first and last values and its range.
- A native build without the single-precision module refuses the option with a message
  that says how to build it (Q2).

### 6. Implementation strategies

#### 6.1 One source, built twice

Four ways to give the engine a second precision were considered.

| | Option | Cost | Verdict |
|---|---|---|---|
| A | A compile-time state scalar: the engine's sources built a second time into a second extension module that holds only the free-space route | Role annotations in the shared sources; a second build | Recommended |
| B | The engine templated on a precision policy, both in one module | SEP 36's design: every kernel a template, compiled under nvcc and HIP clang in each policy | Withdrawn once already |
| C | A separate single-precision engine for the free-space route | No change to the shared engine, but every free-space kernel exists twice and must be kept in step | Rejected: the copies would diverge |
| D | Mixed precision: binary64 state, binary32 transforms | Memory 0.85 to 0.90 | Does not serve the motive |

Option A is what the prototype built. Three aliases carry it: the state scalar, the
state's complex type, and the interleaved-real view of the state. Everything else keeps
`double`. Two helpers, `narrow` and `widen`, mark each crossing between the two; in the
binary64 build they are identities, and that build's object code does not change (the
prototype's binary64 build is bitwise identical to its base).

The compiler enforces the roles. With the state scalar binary32, a binary64 value
assigned to the state without `narrow` is a narrowing conversion, and the
single-precision build treats conversion warnings as errors. A contributor who adds a
kernel therefore finds out at compile time, in CI's single-precision build, and the fix
is a cast whose side they must choose.

Routes outside §2's scope are compiled out of the single-precision module, not cast:
the prototype's casts through the modal and plasma code are its largest shortcut, and
are not carried over.

#### 6.2 By layer

- **Physics and translation layers** ([architecture.md](../architecture.md) §3): the
  `precision` setting, its admission and refusals, and the memory estimates. No physics
  changes.
- **Kernel contract.** `RunRequest` gains the precision, which rewrites the frozen
  tables of `tests/backends/test_driver.py` in phase 1 and adds a release-note
  fragment. `PropagationProblem` and the stage bundles do not change: the seam stays
  binary64.
- **Native.** The aliases and helpers of §6.1 in the engine's shared headers; the
  free-space march, the stages, the Kerr and Raman responses, the planes, the
  reductions and the crossing written against them; the plane gain of §4.4.
- **Devices.** cuFFT and rocFFT have single-precision complex transforms, and the
  matrix products go through the vendor BLAS. The prototype's CUDA build ran every
  case of §3.3. HIP was not built (Q7). The device memory rules of #1027 (the bytes the
  march holds, the node chunk's budget and the two limits on the transforms' work
  area) count the state's element size in place of 16 bytes.

#### 6.3 No single-precision reference

SEP 0 makes a SEP Final when the feature runs on `numpy_ref` and native with parity
tests, or when the accepted SEP records a justified exception. This SEP asks for the
exception.

- A single-precision `numpy_ref` would have to reproduce binary32 transforms that sum in
  binary32, which NumPy's do not: SEP 36 found SEP 33's oracle had used binary64
  transforms rounded once. It would also have to be carried through every later
  free-space feature. That is the cost ADR-077 removed.
- What a reference decides here is not the numbers but whether single precision is
  accurate enough, and binary64 on the same engine answers that directly. Native
  binary64 is itself held to `numpy_ref` by the existing parity tests.
- So the chain is: `numpy_ref` binary64 ↔ native binary64 by summation bounds, as
  today; native binary64 ↔ native single by the accuracy envelope of §7.

The tracking issue ([#996](https://github.com/LupoLab/solprop/issues/996)) records the
exception, as SEP 0 requires.

#### 6.4 Libraries and the build

- FFTW's single-precision library and its OpenMP companion are linked beside the
  double ones; they are the same source and licence, and the wheels bundle them. The
  build's check that no `fftwf_` symbol is linked becomes a check per module. The plan
  wisdom store gains a single-precision file.
- Kokkos Kernels is instantiated for `float` as well as `double`.
- The vector maths library provides single-precision sine and cosine; the engine's
  wrappers, which are binary64 only, gain them.
- No new dependency.

#### 6.5 The crossing

The prototype narrows and widens through unoptimised copies, and for a short run that
costs more than the march saves. The implementation narrows on the host in blocks
before upload and widens after download, so that neither the device nor the host ever
holds a binary64 copy of the whole state beside the binary32 one. Since #1027 the
launch is itself built in blocks, which is where the narrowing belongs.

The host is the limit that single precision moves to. After #1027 the prototype's host
peak is about 1.7 binary64 states in both precisions (§3.3): 18.1 GiB at binary64's
largest grid on the 48 GB card and 34.5 GiB at single's. Scaled to 400 × 400 beside a
141 GB card, that is about 110 GiB of host memory, and one saved plane of the field is
66 GiB as complex128. The host's high-water mark is part of §7's memory test, and Q9
asks whether the outputs keep their type at these sizes.

#### 6.6 Cost in time and memory

On a device the arrays of the state's size halve. The peak fell to 0.57 of binary64's
at E128 (0.62 with Raman), because the node chunk grows into what the march leaves
(§3.3). At a card's limit the two precisions hold the same bytes, and single precision
holds twice the points. On the host the two precisions peaked alike, 11.9 GiB at E128:
since #1027 the host's peak is the binary64 launch and the crossing (§6.5).

Time is §3.3's ratios. The plane gain adds two sums over the state for each measured
plane and a binary64 product in place of a binary32 one; no cost could be measured
(§4.4).

**The CPU ratio is held down by the prototype.** A per-kernel profile of F128 on 16
cores gave 1.51 for the whole interval. The temporal transforms, the response and most
element-wise passes ran 1.7 to 3.0 times faster. Three kernels that pack, scatter and
multiply the state between its layouts ran slower in single precision than in
binary64 (0.3 to 0.98): their traversals are tuned for 16-byte elements. With those
three at a ratio of two the interval would be about 1.9 times faster. That is an
estimate, and phase 1 has to show it (§11).

**Two paths were slower in single precision on one build.** The Xeon rows of §3.3 come
from a build with the default Raman transform provider and the distribution's BLAS.
There, on 18 cores, E128 with Raman took 38.4 s an interval against 32.8 s in binary64,
and R200 took 1.20 s against 0.67 s. On 36 cores the ratios were 1.07 and 0.70. The
other CPU builds, with the Kokkos-FFT Raman provider and an OpenMP OpenBLAS given
explicitly, gained on both (1.44 and 1.96). The cause was not established. Phases 1 and
3 must give every provider the build can select a single-precision path, and time each.

#### 6.7 Cost in code

The prototype is the evidence: 55 files of `native/` changed, 1 215 lines added and 764
removed, of which 22 files and 881 added lines are in the engine itself. It is not a
few templates. `double` appears in the engine in two roles, and each use had to be
given one; about 760 further conversions in the engine's main translation unit still
warn, most of them in routes that the implementation compiles out.

| | Estimate, lines |
|---|---|
| Native source changed in place (role annotations; no growth) | about 800 |
| Native source added (build structure, the gain, the crossing, wisdom, refusals) | 900 to 1 300 |
| Python source added (setting, admission, ledger, metadata, recipe) | 400 to 600 |
| Tests added (native and Python) | 1 200 to 1 800 |
| Manual and design pages | 300 to 400 |

Against SEP 36's 4 700 lines of source and 3 100 of tests, that is about a third of the
source and half of the tests.

**The lasting cost** is what ADR-077 weighed, so it is stated separately.

- Every change to the shared engine must compile in the single-precision module. The
  discipline is the three aliases and two helpers; CI's second build is the check.
- CI builds the native module twice on each lane that builds it, devices included.
- A new free-space feature either runs in single precision, with a row in the envelope
  tests, or refuses it by name.
- Nothing is added to `numpy_ref`, and no test compares against a binary32 reference.

### 7. Verification and validation

Tolerances are fixed in phase 1 before any candidate comparison, from the terms of §4,
and recorded in the phase report (Q5).

1. **No change in binary64.** The binary64 module's results are bitwise those of the
   commit before the change, on the existing parity cases.
2. **The transform's bias,** as a unit test for each transform library: the energy lost
   by a pair on a fixed field is measured, is of the expected sign and size, and the
   plane gain removes it to a stated bound. The test fails with the gain disabled.
3. **Energy.** A lossless profile over $10^4$ intervals keeps its energy to the bound
   §4.4 supports, on each library.
4. **The envelope.** Single against binary64 on a frozen list of short cases covering
   each grid, stepper, response and noise model in scope: the field error, the energy,
   the spectrum and the beam's moments, each against a tolerance built from §4.2, §4.4
   and §4.5 for the case's length. Each row has a scale guard and is shown to fail on a
   seeded defect.
5. **The coherent limit.** The $10^4$-interval comparison of §4 on a small grid, in
   the slow lane.
6. **Noise.** An ensemble in both precisions on a reduced graded-index
   supercontinuum, under SEP 36's three criteria: the rounding margin in every band,
   the witness of the source's rounding against the seed's effect, and the ensemble
   statistics (band energies and coherence) within their standard errors.
7. **Refusals.** Every route, response and stepper outside the scope refuses by name,
   as does `numpy_ref`.
8. **Memory.** The ledger's rows of the state's size are half of binary64's. The
   benchmark records the measured peaks on the host and on a device, and the host's
   stays within a stated multiple of the binary64 state (§6.5).
9. **Benchmarks.** The performance suite's free-space cases gain a precision axis on
   short windows; the record states both precisions on a CPU node and on each device
   class.

### 8. Documentation

- A manual page, `docs/guide/performance/single-precision.md`: when to use it, what it
  costs in accuracy with the terms of §4 in the manual's form, the plane gain, what is
  refused, and a worked graded-index example with its memory and time in both
  precisions.
- The free-space pages and `docs/guide/performance/backends.md` link it; the building
  page documents the second module.
- [backends.md](../backends.md), [kernel-contract.md](../kernel-contract.md) and
  [testing.md](../testing.md) record the contract of §4.1, the exception of §6.3 and
  the envelope tests.
- The docstring of `SimulationSettings.precision`.

### 9. Compatibility and impact

- **ADR-077.** Its first decision, binary64 only, is amended by a new decision record
  written at acceptance: single precision exists on the native free-space routes
  alone, with no reference path. Its other decisions stand.
- **Defaults.** None changes. `precision="double"` is what every run has today.
- **Output schema.** One metadata field for the precision and the plane gain's record;
  it takes the release's one schema bump.
- **Kernel contract.** `RunRequest` gains a field (§6.2).
- **Existing results.** Unchanged: the binary64 build is bitwise the same.
- **Wheels.** They grow by the second module and FFTW's single-precision library (Q2).
- **Luna.jl.** No difference to record: Luna is binary64.

### 10. Alternatives considered

- **Reduce the binary64 state instead** (#991). This is done, in #1027: binary64 holds
  a little over four states, and 256 × 256 runs on a 141 GB card with about 29 GiB to
  spare (§3.3). It removed this SEP's first motive, that the grid would not otherwise
  fit, and it is why §2 now rests on time and on the next grid. The issue's other
  candidates are not done: a state over the active bins alone (0.64 at the field grid's
  limits) and a launch symmetry (a half or a quarter). They keep binary64's accuracy,
  do not give the speed, and multiply with single precision.
- **A card with more memory.** A 256 GB device holds 320 × 320 in binary64 (#1027).
  More memory raises the grid in both precisions alike and does not change the time.
- **Mixed precision** (§6.1, option D).
- **A templated engine** (option B) and **a separate engine** (option C).
- **Single-precision transforms corrected at their source,** with twiddle products in
  binary64. This removes §4.3 where it arises, but the vendor libraries do not offer
  it, and a transform of our own is a larger project than the plane gain.
- **A fixed, calibrated gain** in place of a measured one. §4.4 shows it is not enough
  over long runs.
- **Renormalising the energy** every plane without scaling the plane's factor. It
  hides the same error and would also hide a real loss; the gain is applied only
  across a step that is known to be unitary.
- **Do nothing.** Binary64 stays the only precision. At 27 648 bins the largest
  envelope grid stays 288 × 288 on a 141 GB card and 160 × 160 on a 48 GB card, and a
  card with slow binary64 stays 2.4 to 2.7 times slower than it need be on the
  Cartesian grid.

### 11. Phases

1. **Cartesian and line grids on the CPU.** The aliases and the second module;
   `LowStorageRungeKutta()` and `RungeKutta()` with Kerr, Raman and the profile; the
   plane gain; the crossing; the setting, refusals and ledger; items 1 to 5, 7 and 8 of
   §7. **Stop rule:** the phase reports the end-to-end time of E128 and F128 against
   binary64 on a two-socket CPU node, with the traversals of §6.6 tuned for both
   element sizes. If the envelope of §7 cannot be met with the plane gain, the SEP is
   withdrawn. If the ratio is under 1.5 on both grids, the CPU case has failed, and
   the maintainers decide whether the device case alone carries the remaining phases.
2. **Devices.** CUDA and HIP builds; the device crossing and the memory rules of #1027
   at the single element size; a grid beyond binary64's limit on one 141 GB card (about
   384 × 384 points of 27 648 bins) as a recorded benchmark, with the host's peak; the
   device rows of §7.
3. **The radial grid** (if Q1 keeps it): single-precision matrix products and the
   radial plane matrices, with its own envelope rows and its own times.
4. **Noise, documentation and Final.** The ensemble study of §7 item 6, the manual
   page, the benchmark record and the decision record that amends ADR-077.

### 12. Open questions

- **Q1. Is the radial grid in?** For: 6 times on a card with slow binary64, 2.0 on a
  CPU node, and a bias smaller than the Cartesian one (§4.3). Against: 1.2 times on a
  card with full-rate binary64, memory is not its limit, and its default stepper is
  refused.
  Recommended: in, as phase 3, after the Cartesian phases have paid for the shared
  work. To decide before acceptance.
- **Q2. Do the distributed wheels carry the single-precision module,** or is it a
  source-build option at first? Recommended: a source-build option through phase 2,
  since GPU users build from source already, and in the wheels at Final. To decide
  before acceptance.
- **Q3. `Multistep()`.** It is the radial default and is refused here. SEP 36 left
  single-precision Adams as a follow-up. Recommended: refused, with the radial default
  under `precision="single"` becoming `RungeKutta()`. To decide before acceptance.
- **Q4. How often is the plane gain measured?** Every plane and every 256th gave the
  same accuracy on a CPU, at no measurable cost, and every 16th plane cost about 1 % on
  a device (§4.4). Recommended: every plane, the simplest rule. Deferred to phase 2,
  which measures the cost of every plane on a device.
- **Q5. The envelope's tolerances and the adaptive tolerance floor.** Deferred to
  phase 1, fixed before the first comparison.
- **Q6. Where `precision` sits:** in `SimulationSettings` beside `backend`, or in
  `ExecutionOptions`. It changes results beyond rounding of binary64, so the proposal
  puts it with the numerical description. To decide before acceptance.
- **Q7. HIP.** Not built by the prototype. Deferred to phase 2.
- **Q8. Gas and plasma on these grids** stay out. A later SEP may add them with a
  noise study of its own.
- **Q9. Do outputs keep their type at the largest grids?** §5 keeps fields complex128.
  At 400 × 400 points of 27 648 bins one saved plane is 66 GiB and the host's peak is
  about 110 GiB (§6.5). The alternative is a complex64 field output under
  `precision="single"`. Recommended: keep complex128, and decide from the host peak
  that phase 2 measures. To decide before phase 2 ends.

### 13. References

1. N. J. Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed. (SIAM,
   2002), chapter 24. doi:10.1137/1.9780898718027
2. W. M. Gentleman and G. Sande, "Fast Fourier transforms: for fun and profit," in
   *Proc. AFIPS Fall Joint Computer Conference* (1966), p. 563.
   doi:10.1145/1464291.1464352
3. M. Frigo and S. G. Johnson, "The design and implementation of FFTW3," *Proc. IEEE*
   **93**, 216 (2005). doi:10.1109/JPROC.2004.840301
4. S. A. Chin and C. R. Chen, "Gradient symplectic algorithms for solving the
   Schrödinger equation with time-dependent potentials," *J. Chem. Phys.* **117**, 1409
   (2002). doi:10.1063/1.1485725
5. IEEE Standard for Floating-Point Arithmetic, IEEE Std 754-2019.
   doi:10.1109/IEEESTD.2019.8766229

## Part II — Implementation record

## Part III — History

- 2026-12-10: Drafted (Fable 5.2) from a prototype's measurements (§3.3). The
  maintainer set the scope beforehand: free-space grids only, Kerr, Raman and the index
  profile, no single-precision reference, and a prototype before the proposal.
  Tracking issue: [#996](https://github.com/LupoLab/solprop/issues/996).
- 2026-12-16: Revised after [#1027](https://github.com/LupoLab/solprop/pull/1027)
  reduced the binary64 device state and closed #991. The prototype was rebased on it
  and measured again on one NVIDIA A40 (§3.3). The motive changed from fitting
  256 × 256 on a 141 GB card, which binary64 now does, to time and a grid of twice the
  points (§1, §2, §10). §6.5 and Q9 record the host's memory as the next limit, and
  phase 2's benchmark is a grid beyond binary64's limit.
