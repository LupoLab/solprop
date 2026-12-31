# Enhancement proposals

A solprop Enhancement Proposal (SEP) is the design document for one major change — a new
model, route or numerical scheme, a changed default or convention, a redesigned
interface. It sets out the motivation, the theory with its references, the implementation
options and how the result will be verified; once accepted it is implemented in phases,
on `numpy_ref` and the native backend in either order, and each phase appends its
report to the SEP. Finished SEPs are archived and linked from the manual pages they
produced. [SEP 0](sep-0000-process.md) describes the process and says when a SEP is
needed; new SEPs start from [the template](template.md). Each open SEP has a tracking
[issue](https://github.com/LupoLab/solprop/issues?q=label%3Asep), which says where it
stands.

Commit hashes recorded before solprop's first public release (in proposals, reports
and benchmark entries) refer to the unpublished development history; the public history
starts at that release. Likewise, the campaign harnesses and data they cite under
`benchmarks/` (other than the standard suite's own modules) are kept with the project's
development records, not in this repository.

## Open

Proposals that are active, in draft, accepted, in progress or deferred.

| SEP | Title | Status | Type |
|---|---|---|---|
| [0](sep-0000-process.md) | Purpose and process | Active | Process |
| [1](sep-0001-raman-response.md) | Efficient causal Raman evaluation | Draft | Feature |
| [2](sep-0002-two-photon-absorption.md) | Two-photon absorption | Draft | Feature |
| [5](sep-0005-solid-ionisation.md) | Solid ionisation and bulk filamentation | Draft | Feature |
| [7](sep-0007-laser-gain-dynamics.md) | Laser gain dynamics in solid-core fibres | Draft | Feature |
| [9](sep-0009-propagation-statistics.md) | Broadband beam measurements and propagation statistics | Draft | Feature |
| [10](sep-0010-low-rank-raman.md) | Low-rank Raman kernels along density paths | Draft | Feature |
| [11](sep-0011-finite-density-gas-index.md) | Finite-density gas index and mixture optics | Draft | Change |
| [17](sep-0017-gas-two-photon-ionisation.md) | Broadband two-photon continuum response beside strong-field ionisation | Accepted | Feature |
| [32](sep-0032-raman-maxwell-bloch.md) | Raman Maxwell–Bloch dynamics | Draft | Feature |
| [54](sep-0054-shared-hacc-plan.md) | Sharing one haCC response plan between propagations | Deferred | Feature |
| [62](sep-0062-faces-plates-handover.md) | Faces, linear plates and hand-over between stages | Accepted | Feature |

## Archived

Proposals that are final, rejected, withdrawn or superseded. The archive is kept in the
repository, under `docs/dev/seps/archive/`, and is not built into this manual: each row
links the SEP's file on GitHub.

| SEP | Title | Status | Type |
|---|---|---|---|
| [3](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0003-optmat-materials.md) | Materials, Raman responses and ionisation rates from optmat | Final | Change |
| [4](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0004-execution-autotuning.md) | Bounded execution autotuning | Superseded | Feature |
| [6](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0006-dispersive-nonlinearity.md) | Frequency-dependent electronic third-order response | Final | Feature |
| [8](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0008-quadratic-crystal-optics.md) | Second-order nonlinearity and birefringent crystal optics | Final | Feature |
| [12](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0012-tdse-nonlinear-response.md) | TDSE-driven nonlinear response for gas-filled capillaries | Final | Feature |
| [13](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0013-expensive-response-steppers.md) | Low-call integration for expensive nonlinear responses | Final | Feature |
| [14](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0014-stepper-efficiency.md) | Step efficiency across routes: limits, collars, tables and dense output | Final | Change |
| [15](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0015-exponential-adams.md) | Exponential Adams stepping for dispersive, broadband problems | Superseded | Feature |
| [16](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0016-unified-multistep.md) | Unified multistep integration and work–precision qualification | Final | Feature |
| [18](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0018-band-exact-plasma-integrals.md) | Band-exact running integrals for the field-grid plasma | Final | Change |
| [19](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0019-field-scale-quadrature.md) | Field-scale radial quadrature for single-mode capillaries | Final | Feature |
| [20](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0020-hacc-helium-tdse.md) | haCC helium TDSE target | Final | Feature |
| [21](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0021-absorbing-boundaries.md) | Temporal boundaries: wider windows, absorption and the escaped field | Final | Change |
| [22](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0022-memory-lean-spatial-execution.md) | Memory-lean spatial execution: statistics-only planes, construct-once runs and operator settings | Final | Change |
| [23](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0023-far-field-aperture-spectra.md) | Far-field aperture and angular-region spectra for free-space runs | Final | Feature |
| [24](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0024-low-storage-interaction-picture-runge-kutta.md) | A low-storage interaction-picture Runge–Kutta march for memory-bound fixed-step runs | Final | Feature |
| [25](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0025-rounding-level-reproducibility.md) | Rounding-level reproducibility and the performance it frees | Final | Change |
| [26](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0026-edge-free-tdse-source.md) | An edge-free gated TDSE source: hold the current instead of switching it off | Final | Change |
| [27](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0027-held-plasma-current.md) | An edge-free field-grid plasma source: hold the current at the temporal collar | Final | Change |
| [28](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0028-free-space-evaluation.md) | Free-space evaluation at the memory bound | Final | Change |
| [29](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0029-compiled-backend-distribution.md) | The native backend in solprop, distributed as binaries | Final | Change |
| [30](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0030-standard-benchmark-suite.md) | Standard benchmark suite | Superseded | Process |
| [31](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0031-simulation-coupling.md) | Coupling simulations and transporting ultrafast fields | Final | Feature |
| [33](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0033-single-precision-mlx.md) | Single-precision propagation, and an MLX backend for Apple GPUs | Final | Feature |
| [34](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0034-medium-flux.md) | Medium flux for free-space propagation | Final | Change |
| [35](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0035-carrier-frame-exponential-adams.md) | A carrier frame for the exponential Adams history | Final | Change |
| [36](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0036-native-reduced-precision.md) | Single and mixed precision on the native backend | Withdrawn | Feature |
| [37](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0037-noise-and-stepper-defaults.md) | Shot noise on by default, and an integrator and tolerances chosen for each interface | Final | Change |
| [38](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0038-performance-tracking.md) | Performance tracking: complete runs, about an hour per machine | Final | Process |
| [39](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0039-native-adams-march.md) | A native Adams march: the Multistep step loop in the compiled backend | Final | Change |
| [40](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0040-transverse-absorbing-boundaries.md) | Transverse absorbing boundaries for free-space propagation | Final | Change |
| [41](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0041-recipes-and-front-ends.md) | Recipes, and the hooks a front end needs | Final | Change |
| [42](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0042-tolerant-resume.md) | Resuming by what matters to the run | Final | Change |
| [43](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0043-retire-numba-cpu.md) | Retire `numba_cpu` | Final | Change |
| [44](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0044-native-edge-read.md) | Reading the transverse edge where the state lives | Final | Change |
| [45](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0045-native-rk-march.md) | A native Runge–Kutta march, and boundary checks inside the compiled marches | Final | Change |
| [46](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0046-machine-calibration.md) | Calibrating the native backend to its machine | Final | Change |
| [47](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0047-run-ownership.md) | Backend-owned execution sessions | Final | Change |
| [48](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0048-julia-backend.md) | A Julia backend: one engine for CPUs and GPUs, in both precisions | Withdrawn | Feature |
| [49](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0049-tdse-on-native.md) | The TDSE response on native | Final | Change |
| [51](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0051-save-planes.md) | One rule for the saved planes and the end of a run | Final | Change |
| [52](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0052-backend-shape.md) | One backend shape and a small native seam | Final | Change |
| [53](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0053-exact-disc-far-field.md) | Exact hard-disc far-field spectra of the nonlinear field | Final | Feature |
| [55](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0055-per-channel-frequency-support.md) | Per-channel frequency support on the general modal route | Final | Feature |
| [57](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0057-transverse-index-structure.md) | A transverse index profile on the free-space grids | Final | Feature |
| [56](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0056-argon-tdcis-target.md) | Argon TDCIS target for the TDSE response | Final | Feature |
| [59](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0059-band-filling-fields.md) | Band-filling fields on the free-space grids: the nonlinear aperture and alias-free envelope grids | Final | Change |
| [60](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0060-freed-electron-continuation.md) | Continuing the freed-electron current after the atomic window | Final | Change |
| [63](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0063-multimode-tdse.md) | The TDSE response over several HE₁ₘ modes of one capillary | Final | Feature |
| [64](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0064-external-atom.md) | An external atom for the TDSE response | Final | Feature |

```{toctree}
:hidden:
:maxdepth: 1

sep-0000-process
sep-0001-raman-response
sep-0002-two-photon-absorption
sep-0005-solid-ionisation
sep-0007-laser-gain-dynamics
sep-0009-propagation-statistics
sep-0010-low-rank-raman
sep-0011-finite-density-gas-index
sep-0017-gas-two-photon-ionisation
sep-0032-raman-maxwell-bloch
sep-0054-shared-hacc-plan
sep-0062-faces-plates-handover
template
```
