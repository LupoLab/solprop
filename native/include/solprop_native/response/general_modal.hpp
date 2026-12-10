// SPDX-FileCopyrightText: 2026 John C. Travers and contributors
//
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

// The nonlinear source of solprop's general modal route on the native backend: per node
// chunk, the three Cartesian components synthesised from the modal spectra, the tensor
// cubic and optional delayed response at the nodes, and the projection back onto the
// modes, the twin of solprop's reference `general_source`.
//
// Types: `GeneralModalSource` owns the route's maps (a moving guide's Chebyshev
// coefficients when they vary along z), chunk buffers, FFT plans and SEP 6's
// `GeneralDispersive`; `evaluate` forms the modal source `-i omega Q . P`.
//
// Functions: `require_general_modal` refuses an unexecutable problem;
// `general_projection_lanes` picks a projection team's block of bins (the measured
// evidence is in its comment); `general_doubling` is a bin's analytic-signal weight.
// `general_real_signal_enabled` lets host builds read a real-form cubic's field from a
// complex-to-real transform.

#include "solprop_native/problem/problem.hpp"
#include "solprop_native/response/dispersive.hpp"
#include "solprop_native/runtime/build.hpp"
#include "solprop_native/runtime/cpu_execution.hpp"
#include "solprop_native/runtime/execution.hpp"
#include "solprop_native/transforms/raman_fft.hpp"

#include <KokkosFFT.hpp>

#include <cstddef>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace solprop_native {

/** Stored pair entries of a real symmetric three-component history: xx yy zz xy xz yz.
 */
inline constexpr std::size_t general_pair_histories = 6;

/** The bins a host synthesis team sums at a time in local arrays. */
inline constexpr std::size_t general_synthesis_block = 256;

/** The widest block of bins a host projection team accumulates. */
inline constexpr std::size_t general_projection_max_lanes = 2048;

/**
 * The block of adjacent output bins one projection team accumulates.
 *
 * The widest power of two from `general_vector_lanes` to
 * `general_projection_max_lanes` that still gives every one of `concurrency` threads
 * a team, and no wider than the first power of two covering the bins: wider blocks
 * cost less per row walked, and a block of the whole row walks a mode's map rows as
 * one contiguous stream (the graded-index guide's 4 modes x 1537 bins on an Intel
 * Xeon Gold 6240: 1.81 s at 64 bins against 1.17 s at 2048, one thread; 0.20 s against
 * 0.17 s at 512, sixteen threads). The blocks do not change any bin's sum, so the
 * choice moves no bit.
 */
constexpr std::size_t general_projection_lanes(const std::size_t modes,
                                               const std::size_t n_omega,
                                               const std::size_t concurrency) {
  std::size_t lanes = general_vector_lanes;
  while (lanes < general_projection_max_lanes && lanes < n_omega &&
         modes * ((n_omega + 2 * lanes - 1) / (2 * lanes)) >= concurrency)
    lanes *= 2;
  return lanes;
}

/**
 * Whether a real-form cubic reads its field from a complex-to-real inverse transform.
 *
 * The real form reads only the real part of the analytic signal, which is the
 * complex-to-real transform of the one-sided spectrum with the doubled bins halved
 * (exactly, a power of two): half the inverse transform's work and half the field's
 * memory traffic. Host builds only; device builds keep the complex transform.
 */
inline constexpr bool general_real_signal_enabled = build::host;

/**
 * Refuse a general modal problem whose extents or data this source cannot execute.
 *
 * Called before any allocation. A problem that does not declare the route passes.
 */
void require_general_modal(const Problem& problem);

/**
 * The analytic-signal doubling of one coarse bin placed at fine bin `fine`.
 *
 * The zero and Nyquist bins of the fine one-sided spectrum are kept and every other
 * bin is doubled (solprop `fourier.analytic_signal`), so the complex inverse transform
 * of the doubled spectrum is the analytic signal of the real field. An envelope
 * grid's spectrum (`one_sided` false) already is the analytic signal's, without its
 * carrier, and takes no doubling.
 */
KOKKOS_INLINE_FUNCTION double general_doubling(const std::size_t fine,
                                               const std::size_t n_to,
                                               const bool one_sided = true) {
  return !one_sided || fine == 0 || 2 * fine == n_to ? 1.0 : 2.0;
}

/**
 * The fine bin of coarse bin `omega` under a crop of at most two runs.
 *
 * A field grid's coarse bins are one run of the fine spectrum from `offset` (and
 * `split` is the coarse length); an envelope grid's, in FFT order about the carrier,
 * are two: the first `split` bins from fine bin zero and the rest ending at the last
 * fine bin, `shift` = `n_to - n_omega` further on (solprop `fourier.crop_index`).
 */
KOKKOS_INLINE_FUNCTION std::size_t general_fine_bin(const std::size_t omega,
                                                    const std::size_t offset,
                                                    const std::size_t split,
                                                    const std::size_t shift) {
  return omega + (omega < split ? offset : shift);
}

/**
 * The nonlinear source of solprop's general modal route on one state.
 *
 * The execution twin of `solprop.backends.numpy_ref.general_modal.general_source`:
 * per node chunk, synthesise the three Cartesian components on the coarse grid from
 * the frequency-dependent map S, place them in the fine spectrum, one complex
 * inverse transform to the analytic signal (on the host, for a real-form cubic, one
 * complex-to-real transform to its real part: `general_real_signal_enabled`), the
 * tensor cubic (on the real field or on the analytic signal, as declared) with the
 * optional delayed tensor response on the doubled axis, one real forward transform
 * of the real polarisation, and the
 * contraction with Q. On an envelope grid the state is the analytic signal's spectrum
 * without its carrier: it takes no doubling, its crop is two runs
 * (`general_fine_bin`), only the analytic cubic runs, and the complex polarisation
 * itself takes one complex forward transform. Every reduction is a fixed-order serial
 * loop inside one output element, so the result does not depend on the thread count.
 *
 * All Views and FFT plans are allocated at construction; `evaluate` allocates
 * nothing.
 */
class GeneralModalSource {
public:
  using ComplexView2 = Kokkos::View<Complex**, Layout, MemorySpace>;
  using RealView2 = Kokkos::View<double**, Layout, MemorySpace>;
  using IndexView = Kokkos::View<std::size_t*, Layout, MemorySpace>;
  using AliasComplexView2 = Kokkos::View<Complex**, Layout, MemorySpace,
                                         Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
  using AliasRealView2 = Kokkos::View<double**, Layout, MemorySpace,
                                      Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

  /**
   * Allocate and upload every View; `plan` creates the transforms afterwards.
   *
   * `delayed_transforms` runs the doubled-axis pair transforms through the engine's
   * Raman FFT provider, whose per-row execution keeps them thread-count invariant on
   * the macOS vDSP build, as it keeps the existing Raman convolution.
   */
  explicit GeneralModalSource(const Problem& problem);
  ~GeneralModalSource();
  GeneralModalSource(const GeneralModalSource&) = delete;
  GeneralModalSource& operator=(const GeneralModalSource&) = delete;
  GeneralModalSource(GeneralModalSource&&) = delete;
  GeneralModalSource& operator=(GeneralModalSource&&) = delete;

  /** The coarse lab-frame channel spectra, times the pad scale and the doubling. */
  [[nodiscard]] const ComplexView2& scaled() const noexcept { return scaled_; }
  /** The synthesis map `evaluate` reads: a moving guide's at the last combined stage.
   */
  [[nodiscard]] const ComplexView& synthesis() const noexcept { return synthesis_; }
  /** The projection map `evaluate` reads, likewise. */
  [[nodiscard]] const ComplexView& projection() const noexcept { return projection_; }
  /** The modal source `-i omega Q . P` on the coarse grid after `evaluate`. */
  [[nodiscard]] const ComplexView2& source() const noexcept { return source_; }
  /**
   * Whether the source can be nonzero: a node's instantaneous tensor is, or SEP 6's
   * dispersive response acts in a gas region.
   */
  [[nodiscard]] bool responds() const noexcept { return responds_; }
  /** Whether a regional tensor or delayed response forms the node polarisation. */
  [[nodiscard]] bool regional() const noexcept { return regional_; }
  /** SEP 6's dispersive response in the gas regions, or null. */
  [[nodiscard]] GeneralDispersive* dispersive() const noexcept {
    return dispersive_.get();
  }
  /** Whether the maps move along z: more than one Chebyshev term (schema 14). */
  [[nodiscard]] bool moving() const noexcept { return map_terms_ > 1; }
  /**
   * Load a trial's map weights, `(n_stages, map terms)` row-major, host-side.
   *
   * Each stage's weights must be zero outside one section; that section is found
   * here, on the host, so the combination reads only its `n_deg` terms. Empty for
   * maps that do not move. Allocates nothing.
   */
  void set_weights(const std::vector<double>& weights);
  /**
   * Evaluate a moving guide's synthesis and projection at one stage.
   *
   * The weighted sum of the stage's section's Chebyshev terms, term by term from
   * zero, written into the Views `evaluate` reads (solprop
   * `GeneralMaps.at`); no effect on maps that do not move.
   */
  void combine(std::size_t stage);
  /** Create the persistent FFT plans over the chunk buffers. */
  void plan();
  /** Evaluate the source of the state in `scaled()` into `source()`. */
  void evaluate();
  /** Persistent allocations, by role, in bytes. */
  [[nodiscard]] std::map<std::string, std::size_t> memory_ledger() const;
  [[nodiscard]] CpuSizing execution_sizing() const {
    auto result = kernel_pool_.sizing();
    result.merge(fft_pool_.sizing());
    result.merge(raman_pool_.sizing());
    result.merge(raman_tail_pool_.sizing());
    return result;
  }
  /** The same rows, all zero, for a problem that does not take the route. */
  [[nodiscard]] static std::map<std::string, std::size_t> empty_ledger();

  // NVCC extended lambdas require their enclosing member functions to be public.
  void combine_maps(std::size_t stage);
  void synthesise(std::size_t first, std::size_t count);
  void respond(std::size_t first, std::size_t count);
  template <std::size_t Components, bool RealSignal>
  void respond_components(std::size_t first, std::size_t count);
  void delayed(std::size_t first, std::size_t count);
  void project(std::size_t first, std::size_t count);
  template <std::size_t Lanes> void project_lanes(std::size_t first, std::size_t count);
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
  void project_device(std::size_t first, std::size_t count);
#endif
  void finish();

private:
  using RealPlan = KokkosFFT::Plan<ExecutionSpace, RealView2, ComplexView2>;
  using DelayedForwardPlan = RamanFftPlan<ExecutionSpace, RealView2, ComplexView2>;
  using DelayedInversePlan = RamanFftPlan<ExecutionSpace, ComplexView2, RealView2>;
  using ComplexPlan = KokkosFFT::Plan<ExecutionSpace, ComplexView2, ComplexView2>;
  using SignalPlan = KokkosFFT::Plan<ExecutionSpace, AliasComplexView2, AliasRealView2>;

  std::size_t n_modes_{}, n_omega_{}, n_to_{}, components_{}, nodes_{}, chunk_{};
  std::size_t terms_{};
  /** Chebyshev terms of the maps along z (sections x n_deg), and per section. */
  std::size_t map_terms_{1}, map_n_deg_{1}, n_stages_{};
  /** The crop's runs (`general_fine_bin`): one from `crop_offset_` on a field grid,
   * two on an envelope grid. */
  std::size_t crop_offset_{}, crop_split_{}, crop_shift_{};
  /** The projection's block of bins, `general_projection_lanes` at construction. */
  std::size_t projection_lanes_{};
  bool real_form_{}, responds_{}, regional_{}, weights_ready_{};
  /** An envelope grid: no doubling, a complex polarisation and a complex forward
   * transform to `n_to` bins, where a field grid takes the real part's `n_to / 2 + 1`.
   */
  bool envelope_{};
  /** The real form's field from the complex-to-real transform
   * (`general_real_signal_enabled`): a real-form problem without SEP 6's dispersive
   * response. */
  bool real_signal_{};
  double epsilon0_{};
  // The owner's record (`Problem::cpu_execution`), copied at construction.
  CpuExecutionPool kernel_pool_, fft_pool_, raman_pool_, raman_tail_pool_;
  ExecutionSpace kernels_, transforms_, delayed_transforms_;
  ExecutionSpace response_, tail_response_, dense_, tail_dense_, maps_;
  [[nodiscard]] const ExecutionSpace& response_for(std::size_t count) const {
    return count == chunk_ ? response_ : tail_response_;
  }
  [[nodiscard]] const ExecutionSpace& dense_for(std::size_t count) const {
    return count == chunk_ ? dense_ : tail_dense_;
  }
  ComplexView synthesis_, projection_, frequency_factor_, delayed_spectrum_;
  /** A moving guide's coefficients; `synthesis_`, `projection_` are then one stage's.
   */
  ComplexView synthesis_terms_, projection_terms_;
  /** A moving guide's trial weights, a persistent host copy, and each stage's section.
   */
  RealView2 map_weights_;
  RealView2::host_mirror_type host_map_weights_;
  std::vector<std::size_t> stage_sections_;
  RealView tensor_, delayed_tensor_;
  IndexView node_response_;
  ComplexView2 scaled_, source_;
  ComplexView2 node_spectrum_, node_field_, node_source_;
  RealView2 node_polarisation_;
  // An envelope grid's polarisation, complex, in place of `node_polarisation_`.
  ComplexView2 node_polarisation_complex_;
  // Aliases of the active prefix: tail plans must not transform unused chunk rows.
  ComplexView2 tail_spectrum_, tail_field_, tail_source_;
  RealView2 tail_polarisation_;
  ComplexView2 tail_polarisation_complex_;
  // The real signal's one-sided spectrum and field, in the first bytes of
  // `node_spectrum_` and `node_field_` (allocated as for the complex transform, so the
  // ledger and solprop's estimate are unchanged), and their tail prefixes.
  AliasComplexView2 half_spectrum_, tail_half_spectrum_;
  AliasRealView2 real_field_, tail_real_field_;
  RealView2 node_drive_, node_histories_, node_delayed_;
  // An envelope grid's delayed polarisation, the history times the complex envelope.
  ComplexView2 node_delayed_complex_;
  ComplexView2 node_drive_spectrum_, node_product_;
  RealView2 tail_drive_, tail_histories_;
  ComplexView2 tail_drive_spectrum_, tail_product_;
  std::unique_ptr<ComplexPlan> inverse_plan_;
  std::unique_ptr<RealPlan> forward_plan_;
  std::unique_ptr<ComplexPlan> tail_inverse_plan_;
  std::unique_ptr<SignalPlan> signal_plan_, tail_signal_plan_;
  std::unique_ptr<RealPlan> tail_forward_plan_;
  std::unique_ptr<ComplexPlan> forward_complex_plan_, tail_forward_complex_plan_;
  std::unique_ptr<DelayedForwardPlan> drive_plan_;
  std::unique_ptr<DelayedInversePlan> history_plan_;
  std::unique_ptr<DelayedForwardPlan> tail_drive_plan_;
  std::unique_ptr<DelayedInversePlan> tail_history_plan_;
  std::unique_ptr<GeneralDispersive> dispersive_;
};

} // namespace solprop_native
