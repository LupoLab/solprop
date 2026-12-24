// SPDX-FileCopyrightText: 2026 John C. Travers and contributors
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Tests of the FFT providers (`transforms/fft_plan.hpp`, `transforms/fftw_wisdom.hpp`,
// `transforms/raman_fft.hpp`): the sign and raw normalisation of real and complex
// batches, padding and partial rows left untouched, the plan policy's effort by shape
// and width, scoped team loops, and the wisdom text's round trip and refusals.

#include "solprop_native/runtime/cpu_execution.hpp"
#include "solprop_native/runtime/execution.hpp"
#include "solprop_native/transforms/fft_plan.hpp"
#include "solprop_native/transforms/fftw_wisdom.hpp"
#include "solprop_native/transforms/raman_fft.hpp"

#include <KokkosFFT.hpp>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <numbers>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

namespace {
namespace native = solprop_native;
using native::Complex;
using ComplexRows = Kokkos::View<Complex**, native::Layout, native::MemorySpace>;
using RealRows = Kokkos::View<double**, native::Layout, native::MemorySpace>;

// The existing native FFT envelope includes direct-DFT reference roundoff.
double fft_bound(const int length, const double scale) {
  return 512.0 * std::numeric_limits<double>::epsilon() * std::ceil(std::log2(length)) *
         std::max(1.0, scale);
}

template <typename View>
auto& element(const View& view, const int axis, const int batch, const int sample) {
  return axis == 1 ? view(batch, sample) : view(sample, batch);
}

template <bool Real> void check_transform(const int axis, const int length) {
  constexpr int batches = 3;
  const int frequencies = Real ? length / 2 + 1 : length;
  using Input = std::conditional_t<Real, RealRows, ComplexRows>;
  const Input input("fft_contract.input", axis == 1 ? batches : length,
                    axis == 1 ? length : batches);
  const Input restored("fft_contract.restored", input.extent(0), input.extent(1));
  const ComplexRows spectrum("fft_contract.spectrum", axis == 1 ? batches : frequencies,
                             axis == 1 ? frequencies : batches);
  const auto host = Kokkos::create_mirror_view(input);
  for (int batch = 0; batch < batches; ++batch) {
    for (int sample = 0; sample < length; ++sample) {
      const double real = std::cos(0.3 * sample) + 0.125 * batch;
      if constexpr (Real)
        element(host, axis, batch, sample) = real;
      else
        element(host, axis, batch, sample) = Complex(real, std::sin(0.7 * sample));
    }
  }
  Kokkos::deep_copy(input, host);
  const native::ExecutionSpace execution;
  KokkosFFT::Plan forward(execution, input, spectrum, KokkosFFT::Direction::forward,
                          axis);
  KokkosFFT::Plan inverse(execution, spectrum, restored, KokkosFFT::Direction::backward,
                          axis);
  KokkosFFT::execute(forward, input, spectrum, KokkosFFT::Normalization::none);
  const auto transformed =
      Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, spectrum);
  for (int batch = 0; batch < batches; ++batch) {
    for (int frequency = 0; frequency < frequencies; ++frequency) {
      Complex expected{};
      for (int sample = 0; sample < length; ++sample) {
        const double phase = -2.0 * std::numbers::pi_v<double> * frequency * sample /
                             static_cast<double>(length);
        expected += element(host, axis, batch, sample) *
                    Complex(std::cos(phase), std::sin(phase));
      }
      const auto actual = element(transformed, axis, batch, frequency);
      const double bound = fft_bound(length, static_cast<double>(length));
      EXPECT_NEAR(actual.real(), expected.real(), bound);
      EXPECT_NEAR(actual.imag(), expected.imag(), bound);
    }
  }
  KokkosFFT::execute(inverse, spectrum, restored, KokkosFFT::Normalization::backward);
  const auto roundtrip =
      Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, restored);
  for (int batch = 0; batch < batches; ++batch)
    for (int sample = 0; sample < length; ++sample)
      EXPECT_LE(Kokkos::abs(Complex(element(roundtrip, axis, batch, sample)) -
                            Complex(element(host, axis, batch, sample))),
                fft_bound(length, 2.0));
}

TEST(FftProvider, RealAndComplexBatchesPreserveSignAndNormalization) {
  for (const int axis : {0, 1}) {
    for (const int length : {15, 32}) {
      SCOPED_TRACE(axis);
      SCOPED_TRACE(length);
      check_transform<true>(axis, length);
      check_transform<false>(axis, length);
    }
  }
}

TEST(FftProvider, StackedTailPlansLeaveEveryBlocksPaddingUntouched) {
  constexpr std::size_t length = 32;
  constexpr std::size_t rows = 7;
  constexpr std::size_t active = 3;
  constexpr std::size_t blocks = 3;
  const RealRows input("fft_contract.stacked_input", blocks * rows, length);
  const ComplexRows output("fft_contract.stacked_output", blocks * rows,
                           length / 2 + 1);
  const RealRows restored("fft_contract.stacked_restored", blocks * rows, length);
  native::TailRowPlans<native::ExecutionSpace, RealRows, ComplexRows> forward;
  native::TailRowPlans<native::ExecutionSpace, ComplexRows, RealRows> inverse;
  const native::ExecutionSpace space;
  forward.create(space, input, output, rows, active, KokkosFFT::Direction::forward);
  inverse.create(space, output, restored, rows, active, KokkosFFT::Direction::backward);
  Kokkos::deep_copy(input, 1.0);
  Kokkos::deep_copy(output, Complex(-7.0, 11.0));
  Kokkos::deep_copy(restored, -9.0);
  for (int repeat = 0; repeat < 2; ++repeat) {
    forward.execute();
    const auto spectrum =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, output);
    for (std::size_t row = 0; row < blocks * rows; ++row)
      for (std::size_t k = 0; k <= length / 2; ++k) {
        const bool live = row % rows < active;
        const auto expected =
            live ? Complex(k == 0 ? length : 0, 0) : Complex(-7.0, 11.0);
        EXPECT_LE(Kokkos::abs(spectrum(row, k) - expected),
                  live ? fft_bound(length, length) : 0.0);
      }
    inverse.execute();
    const auto host =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, restored);
    for (std::size_t row = 0; row < blocks * rows; ++row)
      for (std::size_t k = 0; k < length; ++k)
        EXPECT_NEAR(host(row, k), row % rows < active ? length : -9.0,
                    row % rows < active ? fft_bound(length, length) : 0.0);
  }
  forward.clear();
  inverse.clear();
}

#if !defined(KOKKOS_ENABLE_CUDA) && !defined(KOKKOS_ENABLE_HIP)
// One policy decides every seed: rows measured on one thread and left at estimate when
// threaded, transverse planes measured at any width; an explicit SOLPROP_FFTW_PLAN
// applies to both shapes at every width. Two helpers had applied opposite rules.
TEST(FftProvider, OnePlanPolicyDecidesEverySeedByShapeAndWidth) {
  const char* requested = std::getenv("SOLPROP_FFTW_PLAN");
  const std::string_view chosen = requested == nullptr ? "" : requested;
  const unsigned explicit_effort = chosen == "estimate"  ? FFTW_ESTIMATE
                                   : chosen == "patient" ? FFTW_PATIENT
                                                         : FFTW_MEASURE;
  for (const auto shape : {native::FftShape::rows, native::FftShape::planes})
    for (const int threads : {1, 2, 64}) {
      SCOPED_TRACE(threads);
      const bool threaded_rows = shape == native::FftShape::rows && threads > 1;
      const unsigned expected = !chosen.empty() ? explicit_effort
                                : threaded_rows ? FFTW_ESTIMATE
                                                : FFTW_MEASURE;
      EXPECT_EQ(native::fftw_seed_effort(shape, threads), expected);
    }
}

// A compact problem's transforms run FFTW's threaded loop on a scoped team: a loop
// with more jobs than the scope's threads takes one thread a job, and the transform
// is the plan's own arithmetic, so every scope gives the runtime team's bits.
TEST(FftProvider, ScopedTeamLoopsTransformAsTheRuntimeTeamDoes) {
  if (!native::fftw_team_loops())
    GTEST_SKIP() << "this FFTW runs its threaded loops without a callback";
  using Plan =
      std::unique_ptr<std::remove_pointer_t<fftw_plan>, decltype(&fftw_destroy_plan)>;
  using Buffer = std::unique_ptr<fftw_complex[], decltype(&fftw_free)>;
  constexpr int samples = 1 << 15;
  constexpr auto count = static_cast<std::size_t>(samples);
  const auto buffer = [] { return Buffer(fftw_alloc_complex(count), fftw_free); };
  const Buffer input = buffer();
  std::array<Buffer, 4> outputs{buffer(), buffer(), buffer(), buffer()};
  for (std::size_t sample = 0; sample < count; ++sample) {
    const auto position = static_cast<double>(sample);
    input[sample][0] = std::sin(0.37 * position);
    input[sample][1] = std::cos(1.3 * position * position / samples);
  }
  fftw_init_threads();
  fftw_plan_with_nthreads(4);
  const Plan plan(fftw_plan_dft_1d(samples, input.get(), outputs[0].get(), FFTW_FORWARD,
                                   FFTW_ESTIMATE),
                  fftw_destroy_plan);
  fftw_plan_with_nthreads(1);
  ASSERT_TRUE(plan);
  fftw_execute_dft(plan.get(), input.get(), outputs[0].get());
  {
    const native::CpuTeamScope fewer(2);
    fftw_execute_dft(plan.get(), input.get(), outputs[1].get());
    {
      const native::CpuTeamScope runtime(0);
      fftw_execute_dft(plan.get(), input.get(), outputs[2].get());
    }
  }
  {
    const native::CpuTeamScope more(8);
    fftw_execute_dft(plan.get(), input.get(), outputs[3].get());
  }
  for (std::size_t copy = 1; copy < outputs.size(); ++copy)
    for (std::size_t sample = 0; sample < count; ++sample) {
      ASSERT_EQ(outputs[copy][sample][0], outputs[0][sample][0]) << copy;
      ASSERT_EQ(outputs[copy][sample][1], outputs[0][sample][1]) << copy;
    }
}

TEST(FftProvider, RowWisdomUsesSerialDefaultAndHonorsExplicitEffort) {
  // Providers such as MKL expose the FFTW API without implementing its wisdom.
  using Wisdom = std::unique_ptr<char, decltype(&fftw_free)>;
  const Wisdom supported(fftw_export_wisdom_to_string(), fftw_free);
  if (!supported)
    GTEST_SKIP() << "The linked FFT provider does not export FFTW wisdom";
  using Plan =
      std::unique_ptr<std::remove_pointer_t<fftw_plan>, decltype(&fftw_destroy_plan)>;
  constexpr int rows = 3;
  const int samples = 32;
  const ComplexRows input("fft_contract.wisdom_input", rows, samples);
  const ComplexRows output("fft_contract.wisdom_output", rows, samples);
  const char* requested = std::getenv("SOLPROP_FFTW_PLAN");
  for (const int threads : {1, native::ExecutionSpace().concurrency()}) {
    SCOPED_TRACE(threads);
    const auto execution = native::execution_instance(threads);
    fftw_forget_wisdom();
    native::seed_row_fft_wisdom(execution, input, output,
                                KokkosFFT::Direction::backward);
    fftw_init_threads();
    fftw_plan_with_nthreads(execution.concurrency());
    // WISDOM_ONLY cannot search or create a plan. Its success witnesses that
    // the seeding call really measured this geometry with this thread count.
    const Plan witness(
        fftw_plan_many_dft(
            1, &samples, rows, reinterpret_cast<fftw_complex*>(input.data()), &samples,
            1, samples, reinterpret_cast<fftw_complex*>(output.data()), &samples, 1,
            samples, FFTW_BACKWARD, FFTW_WISDOM_ONLY | FFTW_MEASURE),
        fftw_destroy_plan);
    const bool measured = requested == nullptr
                              ? execution.concurrency() == 1
                              : std::string_view(requested) != "estimate";
    EXPECT_EQ(static_cast<bool>(witness), measured);
  }
}

TEST(RamanFftProvider, LongFallbackRowsHonorPlannerEffort) {
  using Wisdom = std::unique_ptr<char, decltype(&fftw_free)>;
  const Wisdom supported(fftw_export_wisdom_to_string(), fftw_free);
  if (!supported)
    GTEST_SKIP() << "The linked FFT provider does not export FFTW wisdom";
  using Plan =
      std::unique_ptr<std::remove_pointer_t<fftw_plan>, decltype(&fftw_destroy_plan)>;
  constexpr int rows = 1;
  const int samples = 32768;
  const int frequencies = samples / 2 + 1;
  const RealRows input("raman_fft.wisdom_input", rows, samples);
  const ComplexRows output("raman_fft.wisdom_output", rows, frequencies);
  const char* requested = std::getenv("SOLPROP_FFTW_PLAN");
  for (const int threads : {1, native::ExecutionSpace().concurrency()}) {
    SCOPED_TRACE(threads);
    const auto execution = native::execution_instance(threads);
    fftw_forget_wisdom();
    native::RamanFftPlan forward(execution, input, output,
                                 KokkosFFT::Direction::forward, -1);
    if (std::string_view(forward.provider()) != "KokkosFFT")
      GTEST_SKIP() << "This library uses the vDSP provider for long Raman rows";
    fftw_plan_with_nthreads(execution.concurrency());
    // ESTIMATE alone cannot create MEASURE wisdom. This witnesses the Raman
    // wrapper's seeding for a length beyond the former short-row cutoff.
    const Plan witness(fftw_plan_many_dft_r2c(
                           1, &samples, rows, input.data(), &samples, 1, samples,
                           reinterpret_cast<fftw_complex*>(output.data()), &frequencies,
                           1, frequencies, FFTW_WISDOM_ONLY | FFTW_MEASURE),
                       fftw_destroy_plan);
    const bool measured = requested == nullptr
                              ? execution.concurrency() == 1
                              : std::string_view(requested) != "estimate";
    EXPECT_EQ(static_cast<bool>(witness), measured);
  }
}

TEST(FftProvider, WisdomTextRoundTripsAndForeignTextIsRefused) {
  if (native::export_fftw_wisdom().empty())
    GTEST_SKIP() << "The linked FFT provider does not export FFTW wisdom";
  using Plan =
      std::unique_ptr<std::remove_pointer_t<fftw_plan>, decltype(&fftw_destroy_plan)>;
  constexpr int rows = 2;
  const int samples = 48;
  const ComplexRows input("fft_contract.text_input", rows, samples);
  const ComplexRows output("fft_contract.text_output", rows, samples);
  const auto witness = [&] {
    fftw_plan_with_nthreads(1);
    return Plan(fftw_plan_many_dft(
                    1, &samples, rows, reinterpret_cast<fftw_complex*>(input.data()),
                    &samples, 1, samples,
                    reinterpret_cast<fftw_complex*>(output.data()), &samples, 1,
                    samples, FFTW_FORWARD, FFTW_WISDOM_ONLY | FFTW_MEASURE),
                fftw_destroy_plan);
  };
  // A fresh process's wisdom: the preamble alone, whose signature must already be
  // that of the planner the seeds use, threaded solvers included.
  fftw_forget_wisdom();
  const std::string empty = native::export_fftw_wisdom();
  fftw_plan_with_nthreads(1);
  const Plan measured(
      fftw_plan_many_dft(1, &samples, rows,
                         reinterpret_cast<fftw_complex*>(input.data()), &samples, 1,
                         samples, reinterpret_cast<fftw_complex*>(output.data()),
                         &samples, 1, samples, FFTW_FORWARD, FFTW_MEASURE),
      fftw_destroy_plan);
  ASSERT_TRUE(measured);
  const std::string text = native::export_fftw_wisdom();
  EXPECT_EQ(text.substr(0, text.find('\n')), empty.substr(0, empty.find('\n')));
  EXPECT_GT(text.size(), empty.size());
  fftw_forget_wisdom();
  EXPECT_FALSE(witness());
  EXPECT_TRUE(native::import_fftw_wisdom(text));
  EXPECT_TRUE(witness());
  // FFTW keeps its wisdom when it refuses text: neither garbage nor another
  // configuration's preamble is merged.
  EXPECT_FALSE(native::import_fftw_wisdom("not wisdom"));
  const std::string foreign = text.substr(0, text.find(" #x")) + " #x0 #x0 #x0 #x0\n)";
  EXPECT_FALSE(native::import_fftw_wisdom(foreign));
  EXPECT_TRUE(witness());
  fftw_forget_wisdom();
}
#endif

TEST(FftProvider, PartialChunkPlanLeavesUnusedRowsUntouched) {
  constexpr int length = 32;
  constexpr int rows = 7;
  constexpr int tail = 3;
  const RealRows allocation("fft_contract.tail_input", rows, length);
  const ComplexRows output("fft_contract.tail_output", rows, length / 2 + 1);
  Kokkos::deep_copy(allocation, 1.0);
  Kokkos::deep_copy(output, Complex(-7.0, 11.0));
  const auto input_tail = Kokkos::subview(allocation, std::pair{0, tail}, Kokkos::ALL);
  const auto output_tail = Kokkos::subview(output, std::pair{0, tail}, Kokkos::ALL);
  const native::ExecutionSpace execution;
  KokkosFFT::Plan forward(execution, input_tail, output_tail,
                          KokkosFFT::Direction::forward, 1);
  KokkosFFT::execute(forward, input_tail, output_tail, KokkosFFT::Normalization::none);
  const auto host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, output);
  for (int row = 0; row < rows; ++row) {
    for (int frequency = 0; frequency <= length / 2; ++frequency) {
      const auto expected =
          row < tail ? Complex(frequency == 0 ? length : 0, 0) : Complex(-7.0, 11.0);
      EXPECT_LE(Kokkos::abs(host(row, frequency) - expected),
                row < tail ? fft_bound(length, length) : 0.0);
    }
  }
}
} // namespace

namespace {
TEST(RamanFftProvider, PreservesRawNormalizationInputAndPartialRows) {
  // Include the long full/tail geometries whose provider choice differs from
  // the short serial rows. Padding remains an exact storage contract.
  constexpr std::array shapes{std::array{15, 7, 3},      std::array{32, 7, 3},
                              std::array{16384, 7, 3},   std::array{32768, 7, 3},
                              std::array{65536, 21, 12}, std::array{131072, 3, 1}};
  for (const int threads : {1, native::ExecutionSpace().concurrency()}) {
    for (const auto& [length, rows, tail] : shapes) {
      SCOPED_TRACE(length);
      SCOPED_TRACE(threads);
      const RealRows input("raman_fft.input", rows, length);
      const RealRows restored("raman_fft.restored", rows, length);
      const ComplexRows output("raman_fft.output", rows, length / 2 + 1);
      const auto input_host = Kokkos::create_mirror(input);
      for (int row = 0; row < rows; ++row)
        for (int sample = 0; sample < length; ++sample)
          input_host(row, sample) =
              1.0 + 0.5 * std::cos(2.0 * std::numbers::pi_v<double> * sample / length) +
              (length == 32 ? (sample % 2 == 0 ? 0.125 : -0.125) : 0.0);
      const auto inputs = Kokkos::subview(input, std::pair{0, tail}, Kokkos::ALL);
      const auto outputs = Kokkos::subview(output, std::pair{0, tail}, Kokkos::ALL);
      const auto inverses = Kokkos::subview(restored, std::pair{0, tail}, Kokkos::ALL);
      const auto execution = native::execution_instance(threads);
      native::RamanFftPlan forward(execution, inputs, outputs,
                                   KokkosFFT::Direction::forward, -1);
      native::RamanFftPlan inverse(execution, outputs, inverses,
                                   KokkosFFT::Direction::backward, -1);
      // MEASURE is destructive; populate all working data only after every plan.
      Kokkos::deep_copy(input, input_host);
      Kokkos::deep_copy(restored, -5.0);
      Kokkos::deep_copy(output, Complex(-7.0, 11.0));
      forward.execute(inputs, outputs, KokkosFFT::Normalization::none);
      // A host mirror View can alias output. FFTW's inverse may consume that
      // spectrum, so the forward-transform witness needs its own allocation.
      const auto spectrum = Kokkos::create_mirror(output);
      Kokkos::deep_copy(spectrum, output);
      inverse.execute(outputs, inverses, KokkosFFT::Normalization::none);
      const auto roundtrip =
          Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, restored);
      // numba_cpu held this round trip to 16 eps ceil(log2 2N) of its peak (SEP 43): a
      // round trip of one plan pair needs less than a direct DFT's envelope, which a
      // device's vendor FFT still takes.
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
      const double round_trip_bound = fft_bound(length, length);
#else
      const double round_trip_bound = 16 * std::numeric_limits<double>::epsilon() *
                                      std::ceil(std::log2(2.0 * length)) * 1.625 *
                                      length;
#endif
      for (int row = 0; row < rows; ++row) {
        for (int sample = 0; sample < length; ++sample)
          EXPECT_NEAR(roundtrip(row, sample),
                      row < tail ? length * input_host(row, sample) : -5.0,
                      row < tail ? round_trip_bound : 0.0);
        for (int sample = 0; sample <= length / 2; ++sample) {
          const auto expected =
              row < tail
                  ? Complex(sample == 0                            ? length
                            : sample == 1                          ? 0.25 * length
                            : length == 32 && sample == length / 2 ? 0.125 * length
                                                                   : 0.0,
                            0)
                  : Complex(-7.0, 11.0);
          EXPECT_LE(Kokkos::abs(spectrum(row, sample) - expected),
                    row < tail ? fft_bound(length, length) : 0.0);
        }
      }
#ifdef SOLPROP_NATIVE_RAMAN_ACCELERATE
      const bool neon =
          std::string_view(fftw_version).find("-neon") != std::string_view::npos;
      const bool accelerated = length != 15 && (neon ? threads > 1 && length <= 16384
                                                     : threads > 1 || length > 16384);
      EXPECT_STREQ(forward.provider(), accelerated ? "Accelerate_vDSP" : "KokkosFFT");
      EXPECT_EQ(forward.tasks(execution.concurrency()),
                accelerated ? std::min(tail, execution.concurrency())
                            : execution.concurrency());
      if (accelerated) {
        const auto after =
            Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, output);
        for (int row = 0; row < rows; ++row)
          for (int sample = 0; sample <= length / 2; ++sample)
            EXPECT_EQ(after(row, sample), spectrum(row, sample));
      }
#else
      EXPECT_STREQ(forward.provider(), "KokkosFFT");
#endif
    }
  }
}
} // namespace

namespace {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
// A real-row plan against Kokkos-FFT's own over the same rows, forward and inverse. On
// a build with `split_real_rows_enabled` even rows take the half-length transform (the
// four-step split up to `split_real_rows_max` rows, one pass beyond), odd rows the
// vendor's; elsewhere every plan is the vendor's. The inverse's spectrum is not
// Hermitian at its zero and Nyquist bins, whose imaginary parts both inverses drop.
// The half-length and four-step plans leave their input as it was, and so does every
// forward plan; the vendor's inverse may consume its spectrum.
// `path` is the plan both directions must take on a build with
// `split_real_rows_enabled`.
enum class RowPath { vendor, four_step, half_length };
void check_real_rows(const std::size_t rows, const std::size_t length,
                     const RowPath path) {
  const std::size_t bins = length / 2 + 1;
  const RealRows real("fft_real_rows.real", rows, length);
  const RealRows restored("fft_real_rows.restored", rows, length);
  const RealRows vendor_restored("fft_real_rows.vendor_restored", rows, length);
  const ComplexRows spectrum("fft_real_rows.spectrum", rows, bins);
  const ComplexRows vendor_spectrum("fft_real_rows.vendor_spectrum", rows, bins);
  const ComplexRows given("fft_real_rows.given", rows, bins);
  const ComplexRows consumed("fft_real_rows.consumed", rows, bins);
  const auto real_host = Kokkos::create_mirror(real);
  const auto given_host = Kokkos::create_mirror(given);
  std::uint64_t state = 0x9E3779B97F4A7C15ULL ^ (rows * 131 + length);
  const auto uniform = [&state] {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<double>(state >> 11) * 0x1p-53 - 0.5;
  };
  for (std::size_t row = 0; row < rows; ++row) {
    for (std::size_t sample = 0; sample < length; ++sample)
      real_host(row, sample) = uniform();
    for (std::size_t bin = 0; bin < bins; ++bin)
      given_host(row, bin) = Complex(uniform(), uniform());
  }
  const native::ExecutionSpace execution;
  native::RealRowPlan<native::ExecutionSpace, RealRows, ComplexRows> forward(
      execution, real, spectrum, KokkosFFT::Direction::forward, -1);
  native::RealRowPlan<native::ExecutionSpace, ComplexRows, RealRows> inverse(
      execution, given, restored, KokkosFFT::Direction::backward, -1);
  // Premise: the plan under test is the one the case names, not a fallback.
  const auto taken = [](const std::size_t split) {
    return split == 0   ? RowPath::vendor
           : split == 1 ? RowPath::half_length
                        : RowPath::four_step;
  };
  const RowPath expected = native::split_real_rows_enabled ? path : RowPath::vendor;
  ASSERT_EQ(taken(forward.split()), expected);
  ASSERT_EQ(taken(inverse.split()), expected);
  KokkosFFT::Plan vendor_forward(execution, real, vendor_spectrum,
                                 KokkosFFT::Direction::forward, -1);
  KokkosFFT::Plan vendor_inverse(execution, consumed, vendor_restored,
                                 KokkosFFT::Direction::backward, -1);
  Kokkos::deep_copy(real, real_host);
  Kokkos::deep_copy(given, given_host);
  // cuFFT's inverse consumes its input: it gets a copy.
  Kokkos::deep_copy(consumed, given);
  forward.execute(real, spectrum, KokkosFFT::Normalization::none);
  inverse.execute(given, restored, KokkosFFT::Normalization::none);
  KokkosFFT::execute(vendor_forward, real, vendor_spectrum,
                     KokkosFFT::Normalization::none);
  KokkosFFT::execute(vendor_inverse, consumed, vendor_restored,
                     KokkosFFT::Normalization::none);
  const auto host = [](const auto& view) {
    return Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, view);
  };
  const auto ours = host(spectrum);
  const auto theirs = host(vendor_spectrum);
  const auto ours_restored = host(restored);
  const auto theirs_restored = host(vendor_restored);
  const auto real_after = host(real);
  const auto given_after = host(given);
  double spectrum_peak = 0.0;
  double restored_peak = 0.0;
  for (std::size_t row = 0; row < rows; ++row) {
    for (std::size_t bin = 0; bin < bins; ++bin)
      spectrum_peak = std::max(spectrum_peak, Kokkos::abs(theirs(row, bin)));
    for (std::size_t sample = 0; sample < length; ++sample)
      restored_peak = std::max(restored_peak, std::abs(theirs_restored(row, sample)));
  }
  // The same DFT in two associations: each within the native FFT envelope of its row's
  // peak, so their difference within it of the batch's.
  const auto n = static_cast<int>(length);
  double spectrum_error = 0.0;
  double restored_error = 0.0;
  for (std::size_t row = 0; row < rows; ++row) {
    for (std::size_t bin = 0; bin < bins; ++bin) {
      spectrum_error =
          std::max(spectrum_error, Kokkos::abs(ours(row, bin) - theirs(row, bin)));
      if (expected != RowPath::vendor) {
        ASSERT_EQ(given_after(row, bin), given_host(row, bin));
      }
    }
    for (std::size_t sample = 0; sample < length; ++sample) {
      restored_error = std::max(restored_error, std::abs(ours_restored(row, sample) -
                                                         theirs_restored(row, sample)));
      ASSERT_EQ(real_after(row, sample), real_host(row, sample));
    }
  }
  ASSERT_GT(spectrum_peak, 0.0);
  ASSERT_GT(restored_peak, 0.0);
  EXPECT_LE(spectrum_error, fft_bound(n, spectrum_peak));
  EXPECT_LE(restored_error, fft_bound(n, restored_peak));
}

TEST(FftProvider, RealRowPlansAgreeWithTheVendorsAtEveryBatch) {
  // Small batches (the four-step split); larger ones of at least
  // `split_real_rows_min_samples` samples (one half-length pass), with odd row counts
  // and lengths that are and are not powers of two, m odd among them; larger ones under
  // that size, and odd lengths (the vendor's plan).
  struct Case {
    std::size_t rows, length;
    RowPath path;
  };
  constexpr std::array cases{
      Case{3, 4800, RowPath::four_step},      Case{64, 4096, RowPath::four_step},
      Case{65, 4800, RowPath::half_length},   Case{1025, 128, RowPath::half_length},
      Case{97, 4096, RowPath::half_length},   Case{768, 8192, RowPath::half_length},
      Case{1023, 2400, RowPath::half_length}, Case{1001, 250, RowPath::half_length},
      Case{768, 128, RowPath::vendor},        Case{129, 2, RowPath::vendor},
      Case{65, 4801, RowPath::vendor},        Case{3, 15, RowPath::vendor}};
  for (const auto& [rows, length, path] : cases) {
    SCOPED_TRACE(rows);
    SCOPED_TRACE(length);
    check_real_rows(rows, length, path);
  }
}
#else
TEST(FftProvider, RealRowPlansAgreeWithTheVendorsAtEveryBatch) {
  GTEST_SKIP() << "real-row plans exist on device builds only";
}
#endif
} // namespace
