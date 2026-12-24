# CPU performance: what was tried

This page records the CPU performance work on the compiled backend. It lists what was
adopted, what was measured and rejected, and what remains open. The aim is that nobody
repeats an experiment without knowing its result. Each entry gives the result in one or
two lines and, where they are summarised, links to its measurements in
[benchmarks](benchmarks.md#current-performance) or to
[SEP 29](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0029-compiled-backend-distribution.md). The open items are in the
[issues](https://github.com/LupoLab/solprop/issues?q=is%3Aopen+label%3Aperformance+label%3A%22area%3A+native%22).

Timings follow the [benchmark rules](benchmarks.md#rules). They are short, bounded
windows: fresh processes, same machine, interleaved arms. Results are compared within
SEP 25's rounding bounds, never bitwise. A ratio "against `numba_cpu`" is that backend's
time divided by the native backend's: above 1, the native backend is faster. `numba_cpu`
was retired by [SEP 43](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0043-retire-numba-cpu.md); such ratios record what was
measured while it existed.

## Build and libraries

**Adopted**
- **One OpenMP runtime for the BLAS** (Linux distribution build). OpenBLAS is built with
  OpenMP by the extension's own compiler, so it shares Kokkos's runtime. A bundled
  pthreads OpenBLAS kept a second pool beside Kokkos's, and oversubscription made the
  coupled-wall and modal capillary cases 10 to 75 times slower on a 32-core AVX-512
  x86-64 server, and similarly on Windows and aarch64. With one runtime the backend is 2
  to 7 times faster than `numba_cpu` on those cases at full width, and level with it at
  one thread ([SEP 29](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0029-compiled-backend-distribution.md)).
  - At start-up the backend fits a host OpenBLAS to its own pool, unless the user sets
    `OPENBLAS_NUM_THREADS`, `GOTO_NUM_THREADS` or `OMP_NUM_THREADS`.
    - A pthreads OpenBLAS is held to one thread. This covers a local build against a
      distribution's library, and a Windows build that falls back to
      `scipy-openblas32`.
    - An OpenMP OpenBLAS is capped at the Kokkos thread count. Left alone, it sizes itself
      to every logical CPU.
- **Accelerate on macOS.** It matched or beat both OpenBLAS variants and native GEMM,
  except at one thread on the TE/TM wall, where it is the fastest option.
- **NEON FFTW on both Arm wheels**, in double precision (a wheel carrying a single-precision
  FFTW fails `native/ci/smoke.py`), with the Arm cycle counter.
  On Apple silicon it keeps the M1 baseline and deployment target, and FFTW and Kokkos
  share one OpenMP runtime. This enables FFTW's explicit codelets; compiler
  vectorisation alone does not select them
  ([build recipe](../guide/performance/building-native.md)).
  - Linux aarch64 (the manylinux wheel, Neoverse N1 baseline), measured on 16-core
    Google Axion (Neoverse V2) and Ampere Altra (Neoverse N1) machines. FFTW's own
    benchmark, 1 thread: 1.16–1.18× faster in double precision (geometric means over 22
    one- and two-dimensional problems); at 16 threads 1.07×.
  - solprop A/B, same wheels otherwise, five FFT-heavy cases with both steppers: no
    case slower beyond its round-to-round range, and a geometric-mean time of 0.95
    (V2) and 0.96 (N1) at 1 thread, 0.96 and 0.98 at 16 threads. The Raman and RK
    GNLSE cases gained most (8–14 %); radial filamentation is unchanged.
- **x86-64-v3 distribution baseline.** An x86-64-v2 build's median cost against
  x86-64-v3 was within about 2 % on a 32-core AVX-512 server (six pairs, seven
  configurations) and 4 % on an 18-core-per-socket AVX-512 server, on the benchmark core.
  FFTW and OpenBLAS choose wider kernels at run time either way. Linux aarch64 uses
  Neoverse N1; Apple silicon uses M1.
  - The exception is the general modal route: on the 18-core-per-socket server, v2 is
    23–24 % slower than v3 at one thread and 7–12 % slower at full width.
  - The wheels were first built for v2 and accepted this cost; they now take v3
    (SEP 29, phase 3), and since SEP 43 the x86-64 wheels hold both, chosen at import. Below
    v2, `backend="auto"` and `backend="native"` refuse on the processor.
- **x86-64-v4 against v3, with identical libraries**
  ([#334](https://github.com/LupoLab/solprop/issues/334)). The same tree built both ways,
  with the same FFTW, OpenBLAS and SLEEF's AVX2 route in each; `benchmarks ab`, the
  tracking set at a quarter length, three rounds; the same steps and fields to rounding
  ([measurements](benchmarks.md#builds-and-libraries)).
  - On an Intel Xeon Gold 6240 (18 cores of one socket, exclusive), `-march=cascadelake`
    (v4 with VNNI): geometric mean 0.984. The largest gains are at one thread
    (`argon_blueshift` 0.909, `ctc` 0.924, `grin_nonlinear` 0.943); at 16 threads none
    gains more than 4 %, and `he_rdw_averaged` is 3.6 % slower at one thread.
  - On an AMD EPYC 9B45 (Zen 5, 16 cores), whose AVX-512 does not lower the clock,
    `-march=znver5`: geometric mean 0.963. The largest gain is 9 % (`gnlse_soliton`, a
    0.07 s run); at 16 threads every other case is within 6 %.
  - No tracked case on either machine gains the 10 % at the default width that
    [#337](https://github.com/LupoLab/solprop/issues/337) set for run-time kernel
    dispatch, so dispatch is not built; the wheels stay v3 (with v2 beside it).
- **Release `-O3`, checked IPO, Kokkos loop vectorisation, no fast-math**, with
  `-ffp-contract=fast` honouring the protected-operation pragmas
  ([conventions](conventions.md)).
- **Windows: Kokkos's team barrier yields instead of sleeping.** Its sub-microsecond
  backoff sleeps were rounded up to the 15.6 ms timer tick. That stalled the Raman cases
  at the default width: the reduced comb-to-continuum took 81 s against 2.0 s patched.
  macOS was measured unaffected; the patch applies to Windows builds only.

**Tried and not adopted**
- **MKL in the wheels.** It has no aarch64 or macOS build, it is 100–200 MB, and its AMD
  performance is uncertain. It remains available to local Linux builds.
- **Kokkos Kernels' native GEMM as the wheels' BLAS.** It is equal to OpenBLAS at full
  width, but 15–80 % slower at one thread on small modal shapes and 2.5–4 times slower on
  the TE/TM wall. It is kept as the fallback.
- **FFTW with AVX2 or AVX-512 codelets** (32-core AVX-512 server, `FFTW_ESTIMATE`). The
  comb-to-continuum window was 16 % slower with AVX2 and 7 % slower with AVX-512 at one
  thread; Kerr and radial were 2–3 % faster. Wider codelets change the planner's
  choices, and that can lose. The distribution FFTW keeps SSE2 and AVX with run-time dispatch.
- **`-mcpu=native` instead of the M1 baseline** on Apple silicon: 0–8 %.
- **GCC instead of Clang** on Apple silicon: 9 % faster on the multimode cases, 3–18 %
  slower on the simple ones.
- **A separate FFTW threads DLL on Windows.** It cannot be linked, so the threads are
  built into `fftw3.dll`.
- **Thread settings for the Windows Raman stall.** `KMP_BLOCKTIME=0`, passive waiting,
  hot teams, full-width pools and physical cores only all left it at 61–73 s. The cause
  was the barrier sleep (above).

## Threads

**Adopted**
- **Per-operation thread widths from the operation's dimensions**, chosen at construction
  ([measurements](benchmarks.md#kokkos-cpu-operation-size-threading)). An operation below its
  threshold runs serially; a medium one runs on four threads; a large one runs at full
  width. The thresholds are a per-workspace record (`CpuExecution`), filled from the
  built-in table in `native/src/solprop_native/_execution.py`, which holds their reasons,
  or from a machine calibration ([SEP 46](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0046-machine-calibration.md)). The
  global thread setting is a cap, and explicitly set pools force their (clamped) widths.
  The small cases became 2.0 times faster than one thread (geometric mean) on an
  18-core arm64 laptop and on a two-socket, 36-core AVX-512 server.
  - The built-in table is keyed by operating system: macOS has its own stage and FFT
    starts and no stable kernel team, and every other system takes the x86-64 Linux
    values (Cascade Lake, Zen 3); Windows and linux-aarch64 run them unmeasured unless
    calibrated. A calibration's findings that should change the table are recorded
    here, with their machines.
  - Two interactions were found and corrected during qualification:
    - a narrow response stage followed by a full-width FFT on the Cartesian filament;
    - a serialised coupled-flow matrix on the scalar wall.
- **A stable kernel team** ([measurements](benchmarks.md#a-stable-kernel-team)). GNU OpenMP
  ends surplus pool threads whenever a narrower region follows a wider one, so a
  four-thread kernel between full-width ones re-created twelve threads each time (about
  0.45 ms at 16 threads). A kernel pool with a full-width instance now gives it to its
  medium-width kernels; FFT plans keep four threads, as FFTW's loops keep the whole team.
  `h2_raman_averaged` became 1.9-2.1 times faster at 16 threads (faster than one thread
  again) and `argon_blueshift` 1.2-1.4 times, on a Xeon Gold 6240 and an AMD EPYC 7763.
  Not on macOS: on an Apple M5 Max (cores of two kinds) the promotion slowed
  `argon_blueshift`; on Windows, also LLVM's libomp, it still gained.
- **A compact team for one-column problems** ([measurements](benchmarks.md#compact-cpu-teams)).
  A GNLSE or mode-averaged run woke all sixteen threads for its stage entry between
  serial transforms; the main thread then ran at a lower clock and fetched its arrays
  from other cores, so `gnlse_raman_shock` gained nothing over one thread. Such a
  problem now runs every kernel on at most eight threads and its FFTs on the same team,
  through FFTW's loop callback inside a per-call scope (FFTW's own loop takes the
  runtime's whole team, which would end and restart threads beside a narrower kernel
  team), its threaded transforms at the team's width. At 16 threads `gnlse_raman_shock`
  takes 0.77 of its time on a Xeon Gold 6240 and 0.97 on an AMD EPYC 7763, and
  `h2_raman_averaged` 0.90 and 0.97; one thread is unchanged.
  Threading the Raman transforms from the modal FFT's start gained 2-6 % on a Xeon Gold 6240 but
  lost 6-17 % on the EPYC, and was not kept. The scope also sets the OpenMP default
  width to one for an OpenMP OpenBLAS, whose threaded GEMV between the team's kernels
  re-created threads at every call on aarch64 (not `openblas_set_num_threads`, which
  frees and reallocates its thread buffers each time).
- **One-mode products on the response team** ([measurements](benchmarks.md#one-mode-products-on-the-response-team)).
  One real mode at several nodes synthesised and projected through the vendor GEMM, which
  threaded each 33 × 1 and 2 × 33 product over its own pool at 2.3 times its one-thread
  cost; two small kernels now run them on the band column's response team. Plain
  loops tried earlier ran on the product's serial instance and lost; on the team
  `argon_blueshift` takes 0.68 of its time at 16 threads on a Xeon Gold 6240 and 0.60
  on an AMD EPYC 7763, one thread unchanged. With Apple's Accelerate they were first left
  out (on 18 threads with idle threads asleep they slowed `argon_blueshift`); on the M5
  Max's six top-tier cores with idle threads spinning they take its window to 0.96 and
  `rdw_one_mode`'s to 0.97, so every host BLAS build now takes them (November 2026).
- **NumPy's BLAS held to one thread while a native backend lives**
  ([measurements](benchmarks.md#numpys-blas-beside-a-native-run)). Its pthreads
  workers, woken by the small host-side products of each saved plane, spun on the native
  pool's cores for the whole run: at 16 threads the four-mode capillary became 2.2 times faster on a Xeon Gold
  6240 (1.3 times on an AMD EPYC 7763), the radial filament 1.4 (1.6) times and averaged
  helium 1.4 (2.9) times; one thread is unchanged.
- **Transforms thread by shape** ([measurements](benchmarks.md#transforms-by-shape-and-one-forward-pack),
  issue [#587](https://github.com/LupoLab/solprop/issues/587)). A batch of transforms took
  its width from its element count, though FFTW divides a batch's rows among its
  threads: a few rows ran fastest at about a thread a row and full width was 1.1–1.6
  times slower, while many short rows wanted 8–18 threads where four were two to three
  times slower. Now a batch takes a thread per `fft_thread_elements` samples, at most
  one a row, or up to the medium width when its rows are `fft_long_row` long, and the
  calibration moves both. `line` takes 0.87–0.93 of its time at 16–36 threads on an
  Intel Xeon Gold 6240 and an AMD EPYC 7763.
- **A modal stage's forward transforms as one batch** (issue
  [#584](https://github.com/LupoLab/solprop/issues/584)). The device's pack of a stage's
  forward rows (projection, absorber, held currents) now runs on the host too, so four
  modes no longer leave most threads idle: `argon_blueshift` 0.80–0.87, `ctc`
  0.89–0.92 and `rdw` 0.91–0.95 at 16–36 threads on those two machines. One-column
  problems keep their separate transforms: there the pack's few rows on the compact
  team ran averaged helium 1.1–1.35 times slower.
- **Measured FFTW wisdom only for serial transforms by default**
  ([measurements](benchmarks.md#threaded-fft-plan-selection)). FFTW's construction-time
  trials sometimes chose a slower *threaded* plan: on a 32-core AVX-512 server at 32
  threads, the 204 × 2048 complex transform ran 64 × 32 instead of 32 × 64 and the
  window was 10 % slower. Serial measured planning keeps the serial gain on arm64.
  `SOLPROP_FFTW_PLAN` still selects `estimate`, `measure` or `patient` explicitly.
  - One policy function decides every seed, by shape and width: rows as above, free
    space's transverse planes measured at any width. Free space's temporal pair had the
    opposite rule (measured only when threaded) and now follows the rows'. All seeding
    happens before the first plan is made; the plasma streams' plans were made earlier
    and stayed at estimate.

- **Measured plans kept across processes** (by default since ADR-076, opt-in through
  `SOLPROP_FFTW_WISDOM` before;
  [measurements](benchmarks.md#persistent-fftw-wisdom)). A scan of one-thread jobs
  measured the same plans in every job: 0.5–4 s of construction against windows of 0.1–8
  s on a Xeon Gold 6240. With the wisdom file in place a job constructs its backend in
  tens of milliseconds and runs its window as fast. A shorter search instead
  (`fftw_set_timelimit` of 0.01–0.2 s) gave plans 10–30 % slower to execute, and
  estimate plans ran one-thread windows up to 1.6 times slower on an AMD EPYC 7763.

- **Measured threaded plans through the calibration, not by default** (issue
  [#595](https://github.com/LupoLab/solprop/issues/595)). In the step, measured plans for
  the threaded rows (`SOLPROP_FFTW_PLAN=measure`) ran the tracking cases 0.94 on an
  Intel Xeon Gold 6240 (`kerr_beam_192` 0.54–0.79, `ctc` 0.90–0.94), 0.96 on 16 cores
  of an AMD EPYC 7763 (`grin_nonlinear` 0.83, `ctc` 0.90) and 0.97 on an Apple M5 Max,
  but planning them took up to 12 s more construction (`ctc` on the EPYC 7763: 13.8 s
  against 1.6 s), more than a whole run of it gains. So the default stays at estimate,
  and a calibration that admits `threaded_rows measure` stores the wisdom once.
  - Why the calibration's measured and patient plans "rarely won": they were rarely
    timed. On all three machines the thorough level's patient capture never finished
    within its share of the stage, and the timing in the step then ran out of rounds
    before a verdict (no noise estimate), so every group fell back to the policy. The
    previous build did the same on the EPYC 7763 (thorough: no verdict; standard: no
    transform planned within the stage's share), and so still does this one without
    patient plans: the stage needs more of the levels' time than it gets.
    Timed alone, the measured threaded plans ran 0.53–1.05 of estimate's time
    (medians 0.74 on the EPYC 7763, 0.91 on the Xeon Gold 6240, about 0.95 on the M5 Max), and
    estimate's serial plans 1.06–2.8 of measure's. Those timings ran outside the native
    wait scope, so LLVM's runtime woke its idle threads at each loop; the timing alone
    now runs inside it, as a step's transforms do (on the M5 Max a 4 × 10240 plan took
    11 µs there against 22 µs outside). Inside it, on the EPYC 7763: measured threaded
    plans 0.72–0.92 of estimate's time (medians by level and allocation), estimate's
    serial rows 2.1–3.0 of measure's and its planes 1.05–1.34, so both are pruned. In
    the step `threaded_rows measure` won every round on an 8-core allocation (0.915)
    and lost one on 16 cores (1.039).
  - The thorough level no longer plans at patient; a candidate whose plans are no
    faster alone (median ratio 0.98 or more) is not timed in the step; and the levels
    take 30 s, 2 min and 7 min (from 20 s, 90 s and 5 min). On the EPYC 7763 the stage
    then reached a verdict: estimate's serial rows (2.11 alone) and planes (1.26) were
    pruned, and `threaded_rows measure` scored 0.99 on the calibration's problems but
    tied a round, so the policy held. Each candidate's plans timed alone are kept beside
    its verdict (`evidence.planning.alone`, `pruned`).

**Tried and not adopted**
- **`FFTW_PATIENT` planning.** It adds seconds of construction and gave no measured
  throughput gain. SEP 46's thorough calibration tried it for serial rows; its capture
  never finished in time on three machines, and it was dropped (#595).

## Kernels

**Adopted**
- **Radial route: partial node chunks reach the interleaved real GEMM**
  ([measurements](benchmarks.md#radial-analytic-chunk-dispatch)). Without it production
  filaments ran a scalar contraction, which took 94 % of the source time. The route went
  from 2.5–6 times slower than `numba_cpu` at one thread to 0.91–0.95 times its time.
- **General modal: shared cubic monomials across the three response outputs**, with each
  output's accumulation order unchanged. The tensor region fell from about 0.25 s to
  0.09 s per 40 source evaluations
  ([measurements](benchmarks.md#multimode-cpu-step-costs)).
- **General modal: plans for the active tail rows only.** 2–5 %.
- **Crystal route: per-thread node blocks sized to the L2 cache, stage tiles over the live
  bins, dead frequency planes skipped.** 0.648 at one thread and 0.688 at eight on an AMD
  EPYC 7513 ([measurements](benchmarks.md#the-crystal-routes-live-planes-tiles-and-node-blocks-sep-8)).
  Pack and crop tasks are sized by the elements they touch: one node a task made a plane
  wave 3.3 times slower.
- **Raman provider selection with NEON FFTW.** Serial and long rows use Kokkos-FFT;
  short parallel power-of-two rows (≤ 16384 samples) keep vDSP. A non-NEON local
  FFTW retains the previous short-serial FFTW rule. Every contiguous FFTW fallback,
  including full and tail batches, honours the requested planning effort. Serial
  measured planning improves warmed execution but can substantially increase
  construction time; `SOLPROP_FFTW_PLAN=estimate` remains available for short runs.
- **Deferred ordinary DOPRI5 modal diagnostics.** Only the last trial stage projects
  the embedded transverse rule, and accepted-step scoring transforms it. Fine-only
  stages avoid stacked coarse GEMM work. Held field-plasma streams follow the same
  schedule; other methods and routes retain their existing consumers. Accepted
  values and peaks survive rejected trials, and existing scratch is reused without
  a new field allocation. The [lightweight measurements](benchmarks.md#native-cpu-fft-and-diagnostic-scheduling)
  record the affected windows and their limits.
- **The exponential Adams passes as vector lanes on x86-64**
  ([measurements](benchmarks.md#the-adams-passes-on-x86-64-lanes)). A host block of 32
  elements is a structure of arrays and every step of the predict and correct passes a
  loop over its lanes; the strict parts keep each element's operations and rounding.
  The passes are 2–2.7 times faster on the AMD EPYC 7763 at one thread, single-mode
  capillary windows 30–37 % faster. What kept GCC's loops scalar, worth knowing for any
  lane kernel: a strict helper called from a contracting kernel is an out-of-line call
  (GCC will not inline across `optimize` attributes); a selection whose kept value
  depends on a lane flag becomes a conditional store, which GCC if-converts only with
  masked stores (AVX-512, not AVX2 under its Zen tuning), so select by bits; an ordered
  comparison taken on some lanes only "could trap" and blocks if-conversion, so use the
  quiet `std::isless`-family; AVX2 has no int64-to-double conversion; and under LTO or
  the `optimize` attribute `-fopt-info` reports nothing, so check a kernel with a copy
  compiled without them.
- **Resident Adams history: no dense-output volumes when planes are landed on**
  ([measurements](benchmarks.md#resident-adams-storage)). Storage
  went from 29 to 18 field volumes. The projected 384² Kerr-beam peak went from 62.7 to
  48.2 GiB, against `numba_cpu`'s 34.8 GiB.

- **Radial route: square analytic maps synthesise the retained spectrum**
  ([measurements](benchmarks.md#retained-radial-synthesis-and-raman-modal-products)).
  The product covers the coarse bins rather than the padded analytic signal; the
  radial filament took 0.93 of its time at one thread and 0.95 at 16 on an 18-core Xeon,
  and 0.87 at one thread on an AMD EPYC 7763. The projection mirrors it (each node's
  response transformed, its retained bins projected and accumulated over the chunks, no
  modal time rows or modal transform): `index_radial_plain` 0.80 of its time at six
  threads on an Apple M5 Max, 0.1 GB less peak memory.
- **Raman: convolve the modal products, not the node drives**, where they are fewer
  ([measurements](benchmarks.md#retained-radial-synthesis-and-raman-modal-products)).
  Three-mode CTC: 0.88 at 16 threads on a Xeon Gold 6240; 0.83 at one thread and 0.92 at 16 on
  the EPYC.
- **The modal stage entry's finish and combination as lanes**
  ([measurements](benchmarks.md#host-stage-entry-free-space-crossings-and-statistics)),
  and a block whose phases carry no loss skips its magnitudes' `exp` passes. A 16384-bin
  GNLSE with Raman takes 0.84 of its time at one thread on a Xeon Gold 6240.
- **Free space's low-storage fold in the transverse scratch's layout**
  ([measurements](benchmarks.md#host-stage-entry-free-space-crossings-and-statistics)):
  only the state crosses layouts, a tile of it at a time. Crossings find their scratch
  cells without dividing by the polarisation count, the pack stores each row's run at
  once, the boundary monitor sums runs of a row and a radial run's local statistics
  synthesise through GEMMs. `kerr_beam_192` takes 0.64 of its time at one thread, the
  384² beam 0.85 at 16, the radial filament 0.83 at one thread; fields are bitwise
  equal. What made these kernels slow, worth checking in any other: a 64-bit division by
  a run-time count in an element's index (GCC folds `n == 1 ? i : i / n` back into the
  division, so the one-polarisation flag must be a value of its own), and a traversal
  that reads four arrays 32 columns apart at every bin, which the prefetchers do not
  follow.

- **The band plasma column's host passes as block loops**
  ([measurements](benchmarks.md#band-column-passes-and-the-general-routes-real-signal)).
  A rate block that is mostly live takes every sample through the vector-maths passes
  and selects the table's limits after, the fractions come from one strict block loop,
  the loss guard's branch is a selection, a one-thread team scans in one pass (Kokkos'
  host team scan runs each closure twice), and on x86-64 the nine-tap filter runs a
  block of samples one tap pair at a time. The band statistics take the same blocks.
  The resolved three-mode CTC takes 0.70 of its time at one thread on a Xeon Gold 6240, resolved
  argon 0.64; only the filter's contraction moves values, by rounding. What kept these
  loops scalar: an out-of-line strict helper per sample, a conditional division (an
  ordered comparison guarding it), a short-circuit `||` in a classification loop, and a
  loop that stores through a pointer while it gathers from a table view, which GCC
  cannot prove apart once the function is compiled out of line (the rate table's cubic
  now writes a local block).
- **General route: a real-form cubic reads its field from a complex-to-real transform**
  ([measurements](benchmarks.md#band-column-passes-and-the-general-routes-real-signal)).
  The real part of the analytic signal is the c2r transform of the one-sided spectrum
  with its doubled bins halved, exactly, so the inverse transform does half the work and
  the response reads a real row; with the projection's block of bins widened to the
  whole row at one thread and the synthesis summed in blocks of local bins, the
  graded-index guide takes 0.70 of its time at one thread and 0.80 at 16 on a Xeon Gold 6240.

**Tried and not adopted**
- **Skinny products off the vendor BLAS** (the native-order kernel for small left
  matrices; plain loops for one mode). Both lost to the vendor library's threaded GEMM
  on argon and CTC ([measurements](benchmarks.md#retained-radial-synthesis-and-raman-modal-products)).
- **The CPU experiment's split Cartesian FFT schedule.** The 384² Kerr beam's transverse
  pair costs about 0.18 s an evaluation at 16 threads (roughly 50 GFLOP/s), a small
  share of its step; the experiment's slow direct plans do not occur here.
- **The CPU experiment's rate-interpolation blocks.** The band column already gathers
  each block's live samples into one vector-maths pass, which subsumes its zero-block
  exit and half-active scalar path.
- **Free space's separable stage propagators by tile through vector maths**
  ([measurements](benchmarks.md#separable-stage-propagators-as-vector-maths)). Each
  crossing tile's 512 propagators are formed in one `vmath::sincos` pass (and one
  `vmath::exp` where any carries loss) before the tile is visited; one libm `sincos` per
  element took 18 % of `line` at one thread. `line` takes 0.89 of its time at one thread
  and 0.93 at 16, the Cartesian filament 0.93 at 16. A build without vector maths keeps
  the per-element form. The other per-element transcendentals
  [#338](https://github.com/LupoLab/solprop/issues/338) listed (the envelope and
  trapezoid plasma columns, two-component magnitudes, the Adams corrector and dense
  observation) were negligible in one-thread profiles of the tracked cases on the Xeon Gold 6240.
  The largest left is the lossy planar medium's complex square root (`hypot`), about 7 %
  of `planar`'s one-thread march.
- **A pooled allocator.** Allocation service in the warmed propagation window is below
  0.25 % of the time, and the native backend makes fewer native requests than `numba_cpu`.
- **Vector transcendental functions (Accelerate vForce) in the propagator.** They save
  about 0.1 ms per window. The installed `numba_cpu` does not use SVML either, so this
  did not explain the gap.
- **A direct FFTW execution adapter instead of Kokkos-FFT's.** Matched probes showed no
  wrapper overhead.
- **Complete vDSP removal.** Even with NEON codelets, short parallel FFTW plans
  regress former vDSP shapes. Keep the compact construction-time rule above.
- **Tap-first CPU band filtering on every host.** It preserves tap order and passed the
  boundary, support-window and high-dynamic-range checks. It improved the x86 windows but
  repeatedly slowed the Apple-silicon argon window by 6–9%. Its block form is now kept
  to x86-64 hosts, where the column gains more than it did then (the CTC column 0.69 →
  0.54 s of a one-thread window); other hosts keep the per-sample traversal.
- **An 8×32 Cartesian crossing tile and omitted unused register loads.** Three
  alternating rounds on the 192² Kerr window reduced the initial apparent gain to
  about 2%, below the complexity threshold. The 32×16 traversal remains.
- **The Kerr-only free-space stage through one rank-3 FFTW transform**, as a device takes
  it: no faster than the transform pair with the chunks' pack and crop at one thread,
  after seconds of measured planning
  ([measurements](benchmarks.md#host-stage-entry-free-space-crossings-and-statistics)).
- **Vector maths for the band plasma statistics' rates alone.** Moving only the
  statistics' rates to SLEEF blocks took the four-mode capillary's statistics pass from
  8.1 to 7.9 ms a saved plane at one thread on a Xeon Gold 6240: the pass then cost its
  whole-row band filter, two-pass prefix sum and reductions. With the column's block
  filter, a one-pass prefix and block fractions as well, the three-mode CTC's pass falls
  from 22.8 to 14.0 ms (adopted above).
- **An errno-free square root for the free-space Kerr beam.** A build with
  `-fno-math-errno` ran the 192² Kerr window 7 % faster on a Xeon Gold 6240 and no faster
  on an AMD EPYC 7763. No element loop calls the library's `sqrt`: the separable
  operator's real roots compile to the instruction already, and its complex root (lossy
  media) is a cold call. The separable fold, where the time went, compiles to the same
  instructions in both builds; front-end counters put the difference in the uop cache
  (MITE uops 10.3 against 8.8 G, DSB misses 229 against 155 M, the same instruction
  count), a layout effect of the whole binary. Declaring the complex root pure, which
  lets the compiler treat the operator as side-effect free as the flag does, changed no
  instruction of the fold and measured 1.00–1.01.
- **A forced one-thread Accelerate BLAS limit.** An initial RDW gain disappeared
  over three alternating rounds on RDW, radial 256, two wall cases and general modal:
  the geometric mean ratio was 1.000. Existing process-start settings remain.

## Open

Each has an issue:
- **Windows re-measurement** of all the above on the single-runtime wheel ([#327](https://github.com/LupoLab/solprop/issues/327)).
- **Thread thresholds on Windows and linux-aarch64**, which take the x86-64 Linux values
  unmeasured ([#328](https://github.com/LupoLab/solprop/issues/328)).
- **The TE/TM wall's complex GEMM** at one thread ([#331](https://github.com/LupoLab/solprop/issues/331)).
- **FFTW planning policy per transform shape**: measure against estimate, and wider codelets ([#332](https://github.com/LupoLab/solprop/issues/332)).
- **Explicit SIMD** in the general-modal response and in synthesis and projection ([#335](https://github.com/LupoLab/solprop/issues/335)).
  - An assessment found enough custom arithmetic outside FFTW and BLAS for this to be a
    credible experiment on AVX-512 x86-64 and arm64.
  - It found no evidence yet that it beats the current loops.
  - First compare compiler targets, then prototype at most one or two kernels. The
    comparison is done (v4 against v3, above): wider vectors gained at most 9 % on an
    AVX-512 Xeon and on Zen 5, so it gives no case for explicit SIMD on its own.
  - A broad conversion to SIMD types is not justified.
- **A subnormal count on long runs** ([#340](https://github.com/LupoLab/solprop/issues/340)).
  Reduced precision is not pursued: solprop is binary64 only (ADR-077).
  The value-safe flags (`-fno-math-errno`, `-fno-trapping-math`) were measured together in
  [#59](https://github.com/LupoLab/solprop/pull/59), with no net gain; [#334](https://github.com/LupoLab/solprop/issues/334) keeps that record.
- **SLEEF's AVX-512 against its AVX2 variant**, unmeasured end to end
  ([#339](https://github.com/LupoLab/solprop/issues/339)). SLEEF on Linux aarch64 was
  measured level (1.00 on a Neoverse V2), so AUTO keeps the system libm there
  (`native/cmake/VectorMath.cmake`, ADR-072).
