// SPDX-FileCopyrightText: 2026 John C. Travers and contributors
//
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

// The engine's FFT plans over Kokkos-FFT. On a host build `seed_row_fft_wisdom`
// measures a row transform's FFTW plan, at the effort fftw_wisdom.hpp's policy gives,
// before Kokkos-FFT plans it at estimate. `graph::execute` records a transform in a
// device graph region (`graph.hpp`). `TailRowPlans` holds one contiguous row plan per
// active block of a stacked buffer. On a device build `RealRowPlan` transforms real
// rows as half-length complex rows where the device's FP64 rate makes the vendor's real
// transforms slow (`split_real_rows_enabled`: NVIDIA GA10x), a small batch by the
// four-step method, and is Kokkos-FFT's own plan otherwise.

#include "solprop_native/runtime/cpu_execution.hpp"
#include "solprop_native/runtime/execution.hpp"
#include "solprop_native/transforms/fftw_wisdom.hpp"

#include <KokkosFFT.hpp>

#include <algorithm>
#include <memory>

#if !defined(KOKKOS_ENABLE_CUDA) && !defined(KOKKOS_ENABLE_HIP)
#include <fftw3.h>

#include <string>
#include <type_traits>

namespace solprop_native {

// Seed only last-axis, contiguous, out-of-place row transforms. Planning may
// destroy BOTH buffers: callers must invoke this before filling working data, and
// before the transform's own Kokkos-FFT plan exists, which would otherwise keep
// ESTIMATE. There is no allocation or planning in execution, and the temporary plan
// owns no field storage. Already measured geometries reuse FFTW's process-local wisdom.
template <class Execution, class Input, class Output>
void seed_row_fft_wisdom(const Execution& execution, const Input& input,
                         const Output& output, const KokkosFFT::Direction direction) {
  constexpr bool real_input =
      std::is_same_v<typename Input::non_const_value_type, double>;
  constexpr bool real_output =
      std::is_same_v<typename Output::non_const_value_type, double>;
  const int samples =
      static_cast<int>(real_output ? output.extent(1) : input.extent(1));
  // Leave noncanonical geometry to Kokkos-FFT's own validation and planner.
  if (input.extent(0) != output.extent(0) || input.stride(1) != 1 ||
      output.stride(1) != 1 || input.stride(0) != input.extent(1) ||
      output.stride(0) != output.extent(1) ||
      (real_input && output.extent(1) != input.extent(1) / 2 + 1) ||
      (real_output && input.extent(1) != output.extent(1) / 2 + 1) ||
      (!real_input && !real_output && input.extent(1) != output.extent(1)))
    return;
  const int rows = static_cast<int>(input.extent(0));
  const int input_width = static_cast<int>(input.extent(1));
  const int output_width = static_cast<int>(output.extent(1));
  const bool forward = direction == KokkosFFT::Direction::forward;
  const std::string key =
      fft_plan_key(real_input    ? "r2c"
                   : real_output ? "c2r"
                   : forward     ? "c2c-forward"
                                 : "c2c-backward",
                   std::to_string(samples), rows, input_width, output_width,
                   input.data(), output.data(), execution.concurrency());
  fftw_init_threads();
  const auto chosen = begin_seed(key, FftShape::rows, execution.concurrency());
  if (!chosen)
    return;
  const unsigned effort = *chosen;
  fftw_plan_with_nthreads(execution.concurrency());
  fftw_plan seeded = nullptr;
  if constexpr (real_input)
    seeded = fftw_plan_many_dft_r2c(1, &samples, rows, input.data(), &input_width, 1,
                                    input_width,
                                    reinterpret_cast<fftw_complex*>(output.data()),
                                    &output_width, 1, output_width, effort);
  else if constexpr (real_output)
    seeded = fftw_plan_many_dft_c2r(
        1, &samples, rows, reinterpret_cast<fftw_complex*>(input.data()), &input_width,
        1, input_width, output.data(), &output_width, 1, output_width, effort);
  else
    seeded = fftw_plan_many_dft(
        1, &samples, rows, reinterpret_cast<fftw_complex*>(input.data()), &input_width,
        1, input_width, reinterpret_cast<fftw_complex*>(output.data()), &output_width,
        1, output_width, forward ? FFTW_FORWARD : FFTW_BACKWARD, effort);
  end_seed(key, effort, seeded != nullptr);
  if (seeded != nullptr)
    fftw_destroy_plan(seeded);
}

} // namespace solprop_native
#endif

#include "solprop_native/runtime/graph.hpp"

#include <utility>

#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
#include "solprop_native/runtime/launch.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include <vector>
#endif

namespace solprop_native {

namespace graph {
#if SOLPROP_NATIVE_IMPL_GRAPH
/** `KokkosFFT::execute(plan, input, output, normalization)`, recorded in the calling
    thread's device graph region (`graph::Region`), if any, as the plan, the views it
    transforms and the normalisation. */
template <class Plan, class Input, class Output>
void execute(const Plan& plan, const Input& input, const Output& output,
             const KokkosFFT::Normalization normalization) {
  if (Region::current() == nullptr) {
    KokkosFFT::execute(plan, input, output, normalization);
    return;
  }
  operation<detail::Transform<Plan, Input, Output>>(
      [&] { KokkosFFT::execute(plan, input, output, normalization); },
      [&] {
        return [&plan, input, output, normalization] {
          KokkosFFT::execute(plan, input, output, normalization);
        };
      },
      &plan, input, output, normalization);
}
#else
// Host builds call Kokkos-FFT's own.
using KokkosFFT::execute;
#endif
} // namespace graph

// A stacked product buffer has padding between its active tail blocks. Persist one
// contiguous row plan per block instead of transforming inactive rows or packing
// extra buffers in the stage. All aliases and plans are created with the workspace.
template <class Execution, class Input, class Output> class TailRowPlans {
  using Plan = KokkosFFT::Plan<Execution, Input, Output>;
  struct Block {
    Input input;
    Output output;
    std::unique_ptr<Plan> plan;
  };
  std::vector<Block> blocks_;

public:
  void create(const Execution& execution, const Input& input, const Output& output,
              const std::size_t rows, const std::size_t active,
              const KokkosFFT::Direction direction) {
    for (std::size_t first = 0; first < input.extent(0); first += rows) {
      const auto range = std::make_pair(first, first + active);
      Input in = Kokkos::subview(input, range, Kokkos::ALL());
      Output out = Kokkos::subview(output, range, Kokkos::ALL());
      // Measured like the full rows (`seed_row_fft_wisdom`), before the plan: planning
      // overwrites both buffers, which the caller clears afterwards.
#if !defined(KOKKOS_ENABLE_CUDA) && !defined(KOKKOS_ENABLE_HIP)
      seed_row_fft_wisdom(execution, in, out, direction);
#endif
      auto plan = std::make_unique<Plan>(execution, in, out, direction, -1);
      blocks_.push_back({in, out, std::move(plan)});
    }
  }
  void execute() const {
    for (const auto& block : blocks_)
      graph::execute(*block.plan, block.input, block.output,
                     KokkosFFT::Normalization::none);
  }
  void clear() noexcept { blocks_.clear(); }
};

#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
// cuFFT transforms a real row of a few thousand samples in one thread block, so a
// batch of a few rows leaves most of a device's multiprocessors idle. An NVIDIA GA10x
// device (compute capability 8.6) runs FP64 at a sixty-fourth of its FP32 rate, so
// that block is FP64-bound: on an NVIDIA A40 a four-mode capillary's 4 x 10240 inverse
// ran 96 microseconds on 4 of its 84. Such a build splits the rows (`RealRowPlan`).
// An NVIDIA H200 took 12 microseconds for the same transform, faster than the split.
// A large batch fills the device, but cuFFT's batched real transforms are still slower
// there than the complex transform of half the length at their core: on an A40, 12288
// rows of 4096 took 8.8 ms by D2Z and 4.2 ms by the 2048-point Z2Z, so such a build
// transforms every batch of even rows as half-length complex rows.
inline constexpr bool split_real_rows_enabled =
#if defined(KOKKOS_ARCH_AMPERE86)
    true;
#else
    false;
#endif

/** The most rows a split real-row plan takes; larger batches fill the device, and
    take one half-length transform of every row. */
inline constexpr std::size_t split_real_rows_max = 64;

/** The fewest samples a larger batch takes the half-length transform at: under it the
    extra kernel's launch outweighs the saving (on an A40, 768 rows of 128 took 15
    microseconds by D2Z and 17 by the half-length transform; 65 rows of 4096, 66 and
    46). */
inline constexpr std::size_t split_real_rows_min_samples = std::size_t{1} << 17;

namespace detail {
/** The first factor n1 of a split of `half` = n1 n2 points: n2 is the largest power
    of two dividing `half`, at most 512 (on an NVIDIA A40 the fastest splits of 5120
    points were 10 x 512 and 40 x 128), and n1 at least 2; zero if n2 would be under
    16. */
inline std::size_t split_factor(const std::size_t half) {
  std::size_t second = 1;
  while (second < 512 && half % (2 * second) == 0)
    second *= 2;
  return second >= 16 && half / second >= 2 ? half / second : 0;
}

/** exp(2 pi i sign j / n) for j in [0, count), rounded once from long double. */
inline std::vector<Kokkos::complex<double>>
unit_roots(const std::size_t n, const std::size_t count, const int sign) {
  constexpr long double two_pi = 6.283185307179586476925286766559005768L;
  std::vector<Kokkos::complex<double>> roots(count);
  for (std::size_t j = 0; j < count; ++j) {
    const long double angle =
        two_pi * static_cast<long double>(j % n) / static_cast<long double>(n) * sign;
    roots[j] = Kokkos::complex<double>(static_cast<double>(std::cos(angle)),
                                       static_cast<double>(std::sin(angle)));
  }
  return roots;
}

// The split plan's kernels over its rows of m = n1 n2 complex points: z_j is row
// sample pair (2j, 2j + 1), the four-step transform's input of point j = n2 j1 + j2
// lies at (r n2 + j2, j1) of the first pass and its output of point k = k1 + n1 k2
// at (r n1 + k1, k2) of the second.
template <class Real, class Rows> struct SplitPackRows {
  using Value = typename Rows::non_const_value_type;
  Real real;
  Rows first;
  std::size_t m, n1, n2;
  KOKKOS_INLINE_FUNCTION void operator()(const std::size_t i) const {
    const std::size_t r = i / m, j = i % m, j2 = j / n1, j1 = j % n1;
    const std::size_t point = n2 * j1 + j2;
    first(r * n2 + j2, j1) = Value(real(r, 2 * point), real(r, 2 * point + 1));
  }
};

template <class Rows, class Table> struct SplitTwiddle {
  Rows first, second;
  Table roots;
  std::size_t m, n1, n2;
  KOKKOS_INLINE_FUNCTION void operator()(const std::size_t i) const {
    const std::size_t r = i / m, j = i % m, k1 = j / n2, j2 = j % n2;
    second(r * n1 + k1, j2) = first(r * n2 + j2, k1) * roots((j2 * k1) % m);
  }
};

// X_k = (Z_k + conj Z_{m-k}) / 2 - i W^k (Z_k - conj Z_{m-k}) / 2, W = exp(-pi i / m).
template <class Rows, class Table, class Spectrum> struct SplitForwardSpectrum {
  using Value = typename Spectrum::non_const_value_type;
  Rows second;
  Table roots;
  Spectrum spectrum;
  std::size_t m, n1, bins;
  KOKKOS_INLINE_FUNCTION void operator()(const std::size_t i) const {
    const std::size_t r = i / bins, k = i % bins, a = k % m, b = (m - k) % m;
    const auto za = second(r * n1 + a % n1, a / n1);
    const auto zb = Kokkos::conj(second(r * n1 + b % n1, b / n1));
    const auto even = 0.5 * (za + zb);
    const auto turned = roots(k) * (0.5 * (za - zb));
    spectrum(r, k) = Value(even.real() + turned.imag(), even.imag() - turned.real());
  }
};

// Z_k = (X_k + conj X_{m-k}) + i conj(W^k) (X_k - conj X_{m-k}), the imaginary parts
// of X_0 and X_m dropped as cuFFT's and FFTW's inverses do.
template <class Spectrum, class Table, class Rows> struct SplitInverseRows {
  using Value = typename Rows::non_const_value_type;
  Spectrum spectrum;
  Table roots;
  Rows first;
  std::size_t m, n1, n2;
  KOKKOS_INLINE_FUNCTION void operator()(const std::size_t i) const {
    const std::size_t r = i / m, j = i % m, j2 = j / n1, j1 = j % n1;
    const std::size_t k = n2 * j1 + j2;
    auto xa = spectrum(r, k);
    auto xb = Kokkos::conj(spectrum(r, m - k));
    if (k == 0) {
      xa = Value(xa.real(), 0.0);
      xb = Value(xb.real(), 0.0);
    }
    const auto even = xa + xb;
    const auto turned = Kokkos::conj(roots(k)) * (xa - xb);
    first(r * n2 + j2, j1) =
        Value(even.real() - turned.imag(), even.imag() + turned.real());
  }
};

template <class Rows, class Real> struct SplitUnpackRows {
  Rows second;
  Real real;
  std::size_t m, n1;
  KOKKOS_INLINE_FUNCTION void operator()(const std::size_t i) const {
    const std::size_t r = i / m, point = i % m;
    const auto z = second(r * n1 + point % n1, point / n1);
    real(r, 2 * point) = z.real();
    real(r, 2 * point + 1) = z.imag();
  }
};
} // namespace detail

/** A batched transform of real rows -- forward (`Input` real) or inverse -- along
    the last axis, unnormalised, as `KokkosFFT::Plan` gives it.

    On a build with `split_real_rows_enabled`, a plan of contiguous rows of n = 2 m
    samples transforms them as m-point complex rows (sample pairs as one complex point,
    the standard half-length real transform), with a kernel that forms the spectrum
    from the complex rows' (forward) or the complex rows from the spectrum (inverse):
    - at most `split_real_rows_max` rows, with m = n1 n2 (`detail::split_factor`), by
      the four-step method: a batched transform of n1 points per (row, j2), a twiddle
      by exp(-+2 pi i j2 k1 / m) and transposition, a batched transform of n2 points
      per (row, k1), so that five kernels and two vendor transforms spread a row over
      the device. Two work buffers of rows x m points;
    - more rows, of at least `split_real_rows_min_samples` samples in all, by one
      batched transform of m points a row: the same kernels with n1 = 1, whose first
      pass and twiddle are the identity and are skipped. The real
      rows are read as the complex rows in place (a row of n doubles is m complex
      points), so the forward transform needs one work buffer of rows x m points for
      the complex rows' spectra and the inverse none: it forms the complex rows in its
      output and transforms them there.
    The sums are the same DFT in another association, so they agree with the vendor's
    to rounding. The work buffers and the root tables are allocated with the plan, so
    the workspace's ledger counts them in its plans' device growth. Rows that start
    off a complex value's alignment, odd n and any other geometry take Kokkos-FFT's own
    plan, as every plan does on other builds. */
template <class Execution, class Input, class Output> class RealRowPlan {
  static constexpr bool forward =
      std::is_same_v<typename Input::non_const_value_type, double>;
  using Real = std::conditional_t<forward, Input, Output>;
  using Spectrum = std::conditional_t<forward, Output, Input>;
  using Complex = typename Spectrum::non_const_value_type;
  using Rows =
      Kokkos::View<Complex**, Kokkos::LayoutRight, typename Spectrum::memory_space>;
  using Buffer = Kokkos::View<Complex*, typename Spectrum::memory_space>;
  using Direct = KokkosFFT::Plan<Execution, Input, Output>;
  using Pass = KokkosFFT::Plan<Execution, Rows, Rows>;

  Execution execution_;
  std::unique_ptr<Direct> direct_;
  std::size_t rows_ = 0, m_ = 0, n1_ = 0, n2_ = 0;
  Buffer first_buffer_, second_buffer_, inner_roots_, outer_roots_;
  Rows first_, first_out_, second_, second_out_;
  std::unique_ptr<Pass> first_pass_, second_pass_;

  // n1 of the plan's split: 1 for a large batch's single pass, 0 for Kokkos-FFT's plan.
  static std::size_t split_for(const Real& real, const Spectrum& spectrum,
                               const int axis) {
    const std::size_t samples = real.extent(1);
    if (!split_real_rows_enabled || axis != -1 || real.extent(0) == 0 ||
        samples % 2 != 0 || spectrum.extent(0) != real.extent(0) ||
        spectrum.extent(1) != samples / 2 + 1 || real.stride(1) != 1 ||
        spectrum.stride(1) != 1 || real.stride(0) != samples ||
        spectrum.stride(0) != spectrum.extent(1))
      return 0;
    if (real.extent(0) <= split_real_rows_max)
      return detail::split_factor(samples / 2);
    const bool large = real.extent(0) * samples >= split_real_rows_min_samples;
    return large && aligned(real) ? 1 : 0;
  }

  static bool aligned(const Real& real) {
    return reinterpret_cast<std::uintptr_t>(real.data()) % alignof(Complex) == 0;
  }

  // The real rows read as rows x m complex points, in place.
  Rows complex_rows(const Real& real) const {
    return Rows(reinterpret_cast<Complex*>(real.data()), rows_, m_);
  }

  template <class Functor>
  void run(const char* label, const std::size_t count, const Functor& functor) const {
    launch::parallel_for(label, Kokkos::RangePolicy<Execution>(execution_, 0, count),
                         functor);
  }

public:
  RealRowPlan(const Execution& execution, const Input& input, const Output& output,
              const KokkosFFT::Direction direction, const int axis)
      : execution_(execution) {
    const Real& real = [&]() -> const Real& {
      if constexpr (forward)
        return input;
      else
        return output;
    }();
    const Spectrum& spectrum = [&]() -> const Spectrum& {
      if constexpr (forward)
        return output;
      else
        return input;
    }();
    n1_ = split_for(real, spectrum, axis);
    if (n1_ == 0) {
      direct_ = std::make_unique<Direct>(execution, input, output, direction, axis);
      return;
    }
    rows_ = real.extent(0);
    m_ = real.extent(1) / 2;
    n2_ = m_ / n1_;
    const int sign = forward ? -1 : 1;
    const auto copy_roots = [&](Buffer& roots, const char* label, const std::size_t n,
                                const std::size_t count, const int root_sign) {
      const auto host = detail::unit_roots(n, count, root_sign);
      roots = Buffer(label, count);
      const Kokkos::View<const Complex*, Kokkos::HostSpace,
                         Kokkos::MemoryTraits<Kokkos::Unmanaged>>
          source(host.data(), count);
      Kokkos::deep_copy(execution, roots, source);
    };
    copy_roots(outer_roots_, "solprop_native.fft.split_rows_outer_roots", 2 * m_,
               m_ + 1, -1);
    if (n1_ == 1) {
      // The forward pass reads the real rows and writes the work buffer; the inverse
      // transforms its output in place.
      if constexpr (forward) {
        second_buffer_ = Buffer("solprop_native.fft.split_rows_second", rows_ * m_);
        second_out_ = Rows(second_buffer_.data(), rows_, m_);
        execution.fence();
        second_pass_ = std::make_unique<Pass>(execution, complex_rows(real),
                                              second_out_, direction, -1);
      } else {
        execution.fence();
        const Rows rows = complex_rows(real);
        second_pass_ = std::make_unique<Pass>(execution, rows, rows, direction, -1);
      }
      return;
    }
    first_buffer_ = Buffer("solprop_native.fft.split_rows_first", rows_ * m_);
    second_buffer_ = Buffer("solprop_native.fft.split_rows_second", rows_ * m_);
    first_ = Rows(first_buffer_.data(), rows_ * n2_, n1_);
    first_out_ = Rows(second_buffer_.data(), rows_ * n2_, n1_);
    second_ = Rows(first_buffer_.data(), rows_ * n1_, n2_);
    second_out_ = Rows(second_buffer_.data(), rows_ * n1_, n2_);
    copy_roots(inner_roots_, "solprop_native.fft.split_rows_inner_roots", m_, m_, sign);
    execution.fence();
    first_pass_ = std::make_unique<Pass>(execution, first_, first_out_, direction, -1);
    second_pass_ =
        std::make_unique<Pass>(execution, second_, second_out_, direction, -1);
  }

  /** The n1 of the plan's split m = n1 n2: 1 for a large batch's single half-length
      pass, 0 for Kokkos-FFT's own plan. */
  [[nodiscard]] std::size_t split() const { return n1_; }

  void execute(const Input& input, const Output& output,
               const KokkosFFT::Normalization normalization) const {
    if (direct_) {
      graph::execute(*direct_, input, output, normalization);
      return;
    }
    const std::size_t real = forward ? input.extent(1) : output.extent(1);
    const std::size_t bins = forward ? output.extent(1) : input.extent(1);
    if (normalization != KokkosFFT::Normalization::none || input.extent(0) != rows_ ||
        output.extent(0) != rows_ || real != 2 * m_ || bins != m_ + 1)
      throw std::invalid_argument("a split real-row plan's views do not match it");
    const std::size_t points = rows_ * m_;
    if (n1_ == 1) {
      if constexpr (forward) {
        if (!aligned(input))
          throw std::invalid_argument("a split real-row plan's rows are misaligned");
        graph::execute(*second_pass_, complex_rows(input), second_out_,
                       KokkosFFT::Normalization::none);
        run("solprop_native.fft.split_rows_spectrum", rows_ * (m_ + 1),
            detail::SplitForwardSpectrum<Rows, Buffer, Output>{
                second_out_, outer_roots_, output, m_, 1, m_ + 1});
      } else {
        if (!aligned(output))
          throw std::invalid_argument("a split real-row plan's rows are misaligned");
        // With n1 = 1 the inverse kernel's rows (r m + j, 0) are the output's complex
        // rows, element for element.
        const Rows rows = complex_rows(output);
        run("solprop_native.fft.split_rows_inverse", points,
            detail::SplitInverseRows<Input, Buffer, Rows>{
                input, outer_roots_, Rows(rows.data(), points, 1), m_, 1, m_});
        graph::execute(*second_pass_, rows, rows, KokkosFFT::Normalization::none);
      }
      return;
    }
    if constexpr (forward) {
      run("solprop_native.fft.split_rows_pack", points,
          detail::SplitPackRows<Input, Rows>{input, first_, m_, n1_, n2_});
    } else {
      run("solprop_native.fft.split_rows_inverse", points,
          detail::SplitInverseRows<Input, Buffer, Rows>{input, outer_roots_, first_, m_,
                                                        n1_, n2_});
    }
    graph::execute(*first_pass_, first_, first_out_, KokkosFFT::Normalization::none);
    run("solprop_native.fft.split_rows_twiddle", points,
        detail::SplitTwiddle<Rows, Buffer>{first_out_, second_, inner_roots_, m_, n1_,
                                           n2_});
    graph::execute(*second_pass_, second_, second_out_, KokkosFFT::Normalization::none);
    if constexpr (forward) {
      run("solprop_native.fft.split_rows_spectrum", rows_ * (m_ + 1),
          detail::SplitForwardSpectrum<Rows, Buffer, Output>{second_out_, outer_roots_,
                                                             output, m_, n1_, m_ + 1});
    } else {
      run("solprop_native.fft.split_rows_unpack", points,
          detail::SplitUnpackRows<Rows, Output>{second_out_, output, m_, n1_});
    }
  }
};

namespace graph {
/** A real-row plan's transform: its own operations, each recorded in the calling
    thread's device graph region, if any. */
template <class Execution, class Input, class Output>
void execute(const RealRowPlan<Execution, Input, Output>& plan, const Input& input,
             const Output& output, const KokkosFFT::Normalization normalization) {
  plan.execute(input, output, normalization);
}
} // namespace graph
#endif

} // namespace solprop_native
