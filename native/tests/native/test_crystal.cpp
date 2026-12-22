// SPDX-FileCopyrightText: 2026 John C. Travers and contributors
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Tests of the crystal route's node pass (`response/crystal.hpp`, SEP 8 section 6.7)
// built directly from a hand-made problem: the contraction against hand values for
// each of the eighteen tensor entries and the Kerr term along each axis, no Kerr kernel
// at a zero coefficient, the harmonics of a monochromatic plane wave against their
// amplitudes from the two scale factors, synthesis and projection, a 9 x 12 grid in
// chunks of seven against a direct host evaluation, chunking and the axis of a line,
// no allocation in an evaluation, the ledger and the refusals. Then the in-stage
// absorbers' term: hand values of the temporal rate and the collar, their sum, the
// product at the nodes rather than the columns, the tail chunk and the node pass's bits
// after the term, the plane wave against a grid, no allocation, and the refusals.

#include "bounds.hpp"
#include "execution.hpp"
#include "solprop_native/problem/problem.hpp"
#include "solprop_native/response/crystal.hpp"
#include "solprop_native/runtime/execution.hpp"
#include "solprop_native/runtime/launch.hpp"

#include <Kokkos_Core.hpp>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <map>
#include <numbers>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

// The node blocks are the host's: a device build runs the chunked pass and reports
// none, so their tests are skipped there.
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
#define SKIP_ON_DEVICE() GTEST_SKIP() << "a device build runs the chunked pass"
#else
#define SKIP_ON_DEVICE() static_cast<void>(0)
#endif

namespace native = solprop_native;
using native::Complex;
using native::test::gamma;
using Value = std::complex<double>;

constexpr double kEpsilon = std::numeric_limits<double>::epsilon();
constexpr std::size_t kComponents = 3;
constexpr std::size_t kVoigt = 6;
// A vacuum permittivity other than one, so that a missing factor shows.
constexpr double kEpsilon0 = 0.75;
constexpr double kTwoPi = 2.0 * std::numbers::pi_v<double>;

using Tensor = std::array<double, kComponents * kVoigt>;

std::size_t ceil_log2(const std::size_t value) {
  std::size_t levels = 0;
  while ((std::size_t{1} << levels) < value)
    ++levels;
  return levels;
}

// The per-evaluation rounding budget of SEP 8's parity rows: 32 eps per level of each
// transform (temporal and transverse, the pair) and gamma(40) for the pointwise work
// (synthesis, six products and their sum, the cubic, the window, the projection).
double evaluation_bound(const std::size_t n_to, const std::size_t n_x,
                        const std::size_t n_y) {
  return 32.0 * kEpsilon *
             static_cast<double>(ceil_log2(n_to) + ceil_log2(n_x) + ceil_log2(n_y)) +
         gamma(40);
}

// A deterministic, non-degenerate fill.
double fill(const std::size_t index, const double scale) {
  return scale * std::sin(0.7 * static_cast<double>(index) + 0.3);
}

struct Shape {
  std::size_t n_x{1}, n_y{1}, n_t{16}, n_to{32}, chunk{1};
};

// A window that is not all ones: 1 + a cos(2 pi k / n_to), fine bins 0 and +-1 only.
constexpr double kWindowDepth = -0.3;
std::vector<double> cosine_window(const std::size_t n_to) {
  std::vector<double> window(n_to);
  for (std::size_t k = 0; k < n_to; ++k)
    window[k] = 1.0 + kWindowDepth * std::cos(kTwoPi * static_cast<double>(k) /
                                              static_cast<double>(n_to));
  return window;
}

native::Problem crystal_problem(const Shape& shape, const Tensor& d,
                                const double chi3) {
  native::Problem problem;
  problem.cpu_execution = native::test::table();
  const auto nodes = shape.n_x * shape.n_y;
  problem.dims.n_t = shape.n_t;
  problem.dims.n_to = shape.n_to;
  problem.dims.n_omega = shape.n_t / 2 + 1;
  problem.dims.n_modes = nodes;
  problem.dims.n_nodes = nodes;
  problem.dims.n_pol_state = 2;
  problem.dims.node_chunk = shape.chunk;
  problem.dims.family = native::FieldFamily::field_real;
  problem.spatial.n_x = shape.n_x;
  problem.spatial.n_y = shape.n_y;
  // A field grid's crop: the coarse bins are the leading fine bins.
  problem.grid.crop_index.resize(problem.dims.n_omega);
  std::iota(problem.grid.crop_index.begin(), problem.grid.crop_index.end(), 0U);
  problem.grid.time_window = cosine_window(shape.n_to);
  problem.crystal.enabled = true;
  problem.crystal.epsilon0 = kEpsilon0;
  problem.crystal.chi3 = chi3;
  problem.crystal.d_lab.assign(d.begin(), d.end());
  const auto maps = nodes * kComponents * 2 * problem.dims.n_omega;
  problem.crystal.field_map.resize(maps);
  for (std::size_t index = 0; index < maps; ++index)
    problem.crystal.field_map[index] = fill(index + 5, 1.0);
  return problem;
}

std::size_t map_index(const native::Problem& problem, const std::size_t column,
                      const std::size_t component, const std::size_t branch,
                      const std::size_t omega) {
  return ((column * kComponents + component) * 2 + branch) * problem.dims.n_omega +
         omega;
}

using LabView = Kokkos::View<Complex**, native::Layout, native::MemorySpace>;

LabView upload_lab(const native::Problem& problem, const std::vector<Value>& lab) {
  LabView view("test.crystal.lab", problem.dims.n_modes * 2, problem.dims.n_omega);
  auto host = Kokkos::create_mirror_view(view);
  for (std::size_t row = 0; row < view.extent(0); ++row)
    for (std::size_t w = 0; w < view.extent(1); ++w)
      host(row, w) = Complex(lab[row * view.extent(1) + w].real(),
                             lab[row * view.extent(1) + w].imag());
  Kokkos::deep_copy(view, host);
  return view;
}

std::vector<Value> lab_fill(const native::Problem& problem) {
  std::vector<Value> lab(problem.dims.n_modes * 2 * problem.dims.n_omega);
  for (std::size_t index = 0; index < lab.size(); ++index)
    lab[index] = Value(fill(index + 17, 1.0), fill(index + 23, 1.0));
  return lab;
}

// The scratch after `evaluate`, as [component][column][bin].
std::vector<Value> read_scratch(const native::CrystalSource& source,
                                const native::Problem& problem) {
  const auto host =
      Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, source.scratch());
  const auto cells = source.cells();
  const auto columns = problem.dims.n_modes;
  const auto n_omega = problem.dims.n_omega;
  std::vector<Value> result(kComponents * columns * n_omega);
  for (std::size_t k = 0; k < kComponents; ++k)
    for (std::size_t c = 0; c < columns; ++c)
      for (std::size_t w = 0; w < n_omega; ++w) {
        const auto& value = host(k * cells.stride + w * cells.plane + c);
        result[(k * columns + c) * n_omega + w] = Value(value.real(), value.imag());
      }
  return result;
}

std::vector<Value> evaluated(const native::Problem& problem,
                             const std::vector<Value>& lab,
                             const native::CrystalHostPass& host = {}) {
  native::CrystalSource source(problem, host);
  source.plan();
  const auto view = upload_lab(problem, lab);
  source.synthesise(view);
  source.evaluate();
  return read_scratch(source, problem);
}

// solprop's crystal pass (`CrystalPass.polarisation`), written as direct sums in the
// reference's order of steps, with the reference's normalisation: the inverse
// transverse DFT with 1/(n_x n_y), the inverse real DFT onto n_to samples with
// 1/n_to times the pad scale n_to/n_t, the contraction, the Kerr term and the window,
// and raw forward DFTs.
std::vector<Value> reference_polarisation(const native::Problem& problem,
                                          const std::vector<Value>& lab) {
  const auto n_x = problem.spatial.n_x;
  const auto n_y = problem.spatial.n_y;
  const auto nodes = n_x * n_y;
  const auto n_omega = problem.dims.n_omega;
  const auto n_to = problem.dims.n_to;
  const auto n_t = problem.dims.n_t;
  const auto& crop = problem.grid.crop_index;
  const auto& window = problem.grid.time_window;
  const auto& d = problem.crystal.d_lab;
  const double eps0 = problem.crystal.epsilon0;
  const double chi3 = problem.crystal.chi3;
  // The transverse phase of column c at node n, exp(sign 2 pi i (x_c x_n / n_x +
  // y_c y_n / n_y)), its arguments reduced exactly first.
  const auto transverse_phase = [&](const std::size_t c, const std::size_t n,
                                    const double sign) {
    const auto xc = c % n_x;
    const auto yc = c / n_x;
    const auto xn = n % n_x;
    const auto yn = n / n_x;
    const double turns =
        static_cast<double>((xc * xn) % n_x) / static_cast<double>(n_x) +
        static_cast<double>((yc * yn) % n_y) / static_cast<double>(n_y);
    return std::polar(1.0, sign * kTwoPi * turns);
  };
  const auto temporal_phase = [&](const std::size_t q, const std::size_t t,
                                  const double sign) {
    return std::polar(1.0, sign * kTwoPi * static_cast<double>((q * t) % n_to) /
                               static_cast<double>(n_to));
  };
  // 1. Synthesis at the columns.
  std::vector<Value> columns(kComponents * nodes * n_omega);
  for (std::size_t k = 0; k < kComponents; ++k)
    for (std::size_t c = 0; c < nodes; ++c)
      for (std::size_t w = 0; w < n_omega; ++w) {
        Value sum{};
        for (std::size_t j = 0; j < 2; ++j)
          sum += problem.crystal.field_map[map_index(problem, c, k, j, w)] *
                 lab[(2 * c + j) * n_omega + w];
        columns[(k * nodes + c) * n_omega + w] = sum;
      }
  // 2. The inverse transverse DFT to the nodes.
  std::vector<Value> node_spectrum(columns.size());
  for (std::size_t k = 0; k < kComponents; ++k)
    for (std::size_t n = 0; n < nodes; ++n)
      for (std::size_t w = 0; w < n_omega; ++w) {
        Value sum{};
        for (std::size_t c = 0; c < nodes; ++c)
          sum += columns[(k * nodes + c) * n_omega + w] * transverse_phase(c, n, 1.0);
        node_spectrum[(k * nodes + n) * n_omega + w] = sum / static_cast<double>(nodes);
      }
  // 3.-5. Per node: the field on the fine grid, the polarisation, its raw spectrum.
  std::vector<Value> node_polarisation(columns.size());
  for (std::size_t n = 0; n < nodes; ++n) {
    std::vector<std::array<double, kComponents>> field(n_to);
    for (std::size_t k = 0; k < kComponents; ++k) {
      for (std::size_t t = 0; t < n_to; ++t) {
        double sum = 0.0;
        for (std::size_t w = 0; w < n_omega; ++w) {
          const auto q = crop[w];
          const auto value = node_spectrum[(k * nodes + n) * n_omega + w];
          // The real inverse reads the real part of the zero and Nyquist bins.
          if (q == 0 || 2 * q == n_to)
            sum += value.real() * temporal_phase(q, t, 1.0).real();
          else
            sum += 2.0 * (value * temporal_phase(q, t, 1.0)).real();
        }
        // irfft's 1 / n_to times the pad scale n_to / n_t.
        field[t][k] = sum / static_cast<double>(n_to) *
                      (static_cast<double>(n_to) / static_cast<double>(n_t));
      }
    }
    std::vector<std::array<double, kComponents>> polarisation(n_to);
    for (std::size_t t = 0; t < n_to; ++t) {
      const auto& e = field[t];
      const std::array<double, kVoigt> products = {
          e[0] * e[0],       e[1] * e[1],       e[2] * e[2],
          2.0 * e[1] * e[2], 2.0 * e[0] * e[2], 2.0 * e[0] * e[1]};
      const double squared = e[0] * e[0] + e[1] * e[1] + e[2] * e[2];
      for (std::size_t i = 0; i < kComponents; ++i) {
        double sum = 0.0;
        for (std::size_t j = 0; j < kVoigt; ++j)
          sum += d[i * kVoigt + j] * products[j];
        polarisation[t][i] =
            (2.0 * eps0 * sum + eps0 * chi3 * squared * e[i]) * window[t];
      }
    }
    for (std::size_t i = 0; i < kComponents; ++i)
      for (std::size_t w = 0; w < n_omega; ++w) {
        Value sum{};
        for (std::size_t t = 0; t < n_to; ++t)
          sum += polarisation[t][i] * temporal_phase(crop[w], t, -1.0);
        node_polarisation[(i * nodes + n) * n_omega + w] = sum;
      }
  }
  // 6. The forward transverse DFT back to the columns.
  std::vector<Value> result(columns.size());
  for (std::size_t k = 0; k < kComponents; ++k)
    for (std::size_t c = 0; c < nodes; ++c)
      for (std::size_t w = 0; w < n_omega; ++w) {
        Value sum{};
        for (std::size_t n = 0; n < nodes; ++n)
          sum += node_polarisation[(k * nodes + n) * n_omega + w] *
                 transverse_phase(c, n, -1.0);
        result[(k * nodes + c) * n_omega + w] = sum;
      }
  return result;
}

double peak(const std::vector<Value>& values) {
  double result = 0.0;
  for (const auto& value : values)
    result = std::max(result, std::abs(value));
  return result;
}

double max_deviation(const std::vector<Value>& left, const std::vector<Value>& right) {
  EXPECT_EQ(left.size(), right.size());
  double result = 0.0;
  for (std::size_t index = 0; index < left.size(); ++index) {
    const double deviation = std::abs(left[index] - right[index]);
    EXPECT_TRUE(std::isfinite(deviation)) << "element " << index;
    result = std::max(result, deviation);
  }
  return result;
}

// The node rows' bytes a source holds: the chunked pass's three rows a node of the
// chunk, or under the host's node blocks each thread's block rows (padded to 64
// bytes), the mask's two sums a block, and the block counter.
std::size_t node_buffer_bytes(const native::CrystalSource& source,
                              const std::size_t nodes, const std::size_t chunk,
                              const std::size_t n_to) {
  const auto blocks = source.node_blocks();
  if (!blocks.fused)
    return 3 * chunk * ((n_to / 2 + 1) * 16 + n_to * 8);
  const auto spectrum = (3 * blocks.block * (n_to / 2 + 1) + 3) / 4 * 4;
  const auto time = (3 * blocks.block * n_to + 7) / 8 * 8;
  const auto count = (nodes + blocks.block - 1) / blocks.block;
  return blocks.buffers * (spectrum * 16 + time * 8) + count * 2 * sizeof(double) +
         sizeof(std::size_t);
}

// Kokkos Tools callbacks: the kernels launched and the allocations made while a capture
// lives. Only allocations that go through Kokkos (Views, `kokkos_malloc`, Kokkos's own
// internal buffers) reach the callback; FFTW's planner, cuFFT's own memory and the C++
// heap do not.
struct Allocation {
  std::string label;
  std::uint64_t bytes;
};
std::vector<std::string> launched_kernels;
std::vector<Allocation> allocated;

struct ToolCapture {
  Kokkos::Tools::Experimental::EventSet previous =
      Kokkos::Tools::Experimental::get_callbacks();

  ToolCapture() {
    launched_kernels.clear();
    allocated.clear();
    Kokkos::Tools::Experimental::set_begin_parallel_for_callback(
        [](const char* name, std::uint32_t /*device*/, std::uint64_t* /*id*/) {
          launched_kernels.emplace_back(name);
        });
    Kokkos::Tools::Experimental::set_allocate_data_callback(
        [](Kokkos::Profiling::SpaceHandle /*space*/, const char* label,
           const void* /*pointer*/, const std::uint64_t size) {
          allocated.push_back({.label = label, .bytes = size});
        });
  }
  ~ToolCapture() { Kokkos::Tools::Experimental::set_callbacks(previous); }
  ToolCapture(const ToolCapture&) = delete;
  ToolCapture& operator=(const ToolCapture&) = delete;
  ToolCapture(ToolCapture&&) = delete;
  ToolCapture& operator=(ToolCapture&&) = delete;
};

// The captured allocations, one `label (bytes)` per line, for a failure message.
std::string allocation_list() {
  std::string result;
  for (const auto& [label, bytes] : allocated)
    result += "  " + label + " (" + std::to_string(bytes) + " B)\n";
  return result;
}

bool launched(const std::string& label) {
  return std::ranges::find(launched_kernels, label) != launched_kernels.end();
}

// The contraction of one plane-wave node, on its fine time rows directly: `field(t)`
// gives the three components at sample t; returns the rows after `contract`.
template <class Field>
std::vector<std::array<double, kComponents>>
contracted(const Tensor& d, const double chi3, const Field& field) {
  const Shape shape{.n_x = 1, .n_y = 1, .n_t = 4, .n_to = 8, .chunk = 1};
  auto problem = crystal_problem(shape, d, chi3);
  // A window with a distinct value at each sample: a missing multiplication shows.
  for (std::size_t t = 0; t < shape.n_to; ++t)
    problem.grid.time_window[t] = 0.5 + 0.0625 * static_cast<double>(t);
  // The chunked pass, whose node rows and contraction this drives directly.
  native::CrystalSource source(problem,
                               {.mode = native::CrystalHostPass::Mode::chunked});
  source.plan();
  auto rows = Kokkos::create_mirror_view(source.node_time());
  for (std::size_t t = 0; t < shape.n_to; ++t) {
    const auto e = field(t);
    for (std::size_t k = 0; k < kComponents; ++k)
      rows(k, t) = e[k];
  }
  Kokkos::deep_copy(source.node_time(), rows);
  source.contract(1);
  Kokkos::deep_copy(rows, source.node_time());
  std::vector<std::array<double, kComponents>> result(shape.n_to);
  for (std::size_t t = 0; t < shape.n_to; ++t)
    for (std::size_t k = 0; k < kComponents; ++k)
      result[t][k] = rows(k, t);
  return result;
}

double window_at(const std::size_t t) { return 0.5 + 0.0625 * static_cast<double>(t); }

// Each of the eighteen entries of d alone, on a field whose three components are
// non-zero and unequal, so that the six products differ from each other and from their
// halves: P_i = w(t) 2 eps0 d_ij p_j with p = (Ex^2, Ey^2, Ez^2, 2 Ey Ez, 2 Ex Ez,
// 2 Ex Ey), every other component exactly zero. This pins the Voigt order xx, yy, zz,
// yz, xz, xy and the factor two of the off-diagonal products.
// Bound, fixed before the run: the pass rounds the product, d times it, the factor and
// the window (four roundings; the two is exact) and the hand value as many, so
// gamma(8) of the value.
TEST(Crystal, EachTensorEntryAloneGivesItsHandValue) {
  const std::array<double, kComponents> base = {1.5, -0.7, 2.3};
  const auto field = [&](const std::size_t t) {
    std::array<double, kComponents> e{};
    for (std::size_t k = 0; k < kComponents; ++k)
      e[k] = base[k] * (1.0 + 0.125 * static_cast<double>(t));
    return e;
  };
  // Premise: the six products are distinct, and none is another's half.
  {
    const auto e = field(0);
    const std::array<double, kVoigt> p = {e[0] * e[0],       e[1] * e[1],
                                          e[2] * e[2],       2.0 * e[1] * e[2],
                                          2.0 * e[0] * e[2], 2.0 * e[0] * e[1]};
    for (std::size_t a = 0; a < kVoigt; ++a)
      for (std::size_t b = 0; b < kVoigt; ++b)
        if (a != b) {
          ASSERT_NE(p[a], p[b]);
          ASSERT_NE(p[a], 0.5 * p[b]);
        }
  }
  const double entry = 0.6;
  double worst = 0.0;
  for (std::size_t i = 0; i < kComponents; ++i)
    for (std::size_t j = 0; j < kVoigt; ++j) {
      Tensor d{};
      d[i * kVoigt + j] = entry;
      const auto result = contracted(d, 0.0, field);
      for (std::size_t t = 0; t < result.size(); ++t) {
        const auto e = field(t);
        const std::array<double, kVoigt> products = {
            e[0] * e[0],       e[1] * e[1],       e[2] * e[2],
            2.0 * e[1] * e[2], 2.0 * e[0] * e[2], 2.0 * e[0] * e[1]};
        const double expected = window_at(t) * 2.0 * kEpsilon0 * entry * products[j];
        for (std::size_t k = 0; k < kComponents; ++k) {
          if (k == i) {
            EXPECT_LE(std::abs(result[t][k] - expected), gamma(8) * std::abs(expected))
                << "d[" << i << "][" << j << "] at sample " << t;
            worst =
                std::max(worst, std::abs(result[t][k] - expected) / std::abs(expected));
          } else {
            EXPECT_EQ(result[t][k], 0.0) << "d[" << i << "][" << j << "] row " << k;
          }
        }
      }
    }
  std::cout << "[ measured ] tensor entries: " << worst << " of the value, bound "
            << gamma(8) << '\n';
}

// The Kerr term alone (d zero) for a field along each axis and along (1, 1, 1):
// P = w eps0 chi3 (E.E) E, exactly zero across a field along one axis. Then with d's
// xx entry beside it, the sum of both.
// Bound, fixed before the run, counted as roundings relative to each term (a fused
// multiply-add drops a rounding, never adds one, so the counts hold with or without
// contraction). The pass: the Kerr term's three squares and two sums (3, every term
// non-negative), eps0 chi3 formed on the host (1), the product with it (1), with E_k
// (1), the addition to the quadratic part (1) and the window (1): 8; the quadratic
// part's square (1), times d (1), times 2 eps0 (1; the two is exact), the addition (1)
// and the window (1): 5. The hand value: w eps0 (1), chi3 (1), the squares and sums
// (3), their product (1), E_k (1) and the sum (1): 8; w 2 (exact), eps0 (1), d (1),
// E_0 twice (2) and the sum (1): 5. So gamma(8 + 8) of |Kerr| and gamma(5 + 5) of
// |quadratic|: within gamma(16) of the magnitudes summed.
// The count holds only if both sides read the same field, so the amplitudes are formed
// once, into a table. Formed at each call, `1.25 - 0.2 t` can be one fused
// multiply-add at one inlined call site and two roundings at the other (a CPU Release
// build contracts, a Debug build does not): at t = 6, where it cancels to 0.05, the
// two inputs then differ by 2.2e-15 relative, which the square and the cube carry to
// 4.4e-15 and 6.7e-15, past gamma(16) = 3.6e-15.
TEST(Crystal, TheKerrTermAlongEachAxisAndTheDiagonalIsItsHandValue) {
  const double chi3 = 0.9;
  std::array<double, 8> amplitudes{};
  for (std::size_t t = 0; t < amplitudes.size(); ++t)
    amplitudes[t] = 1.25 - 0.2 * static_cast<double>(t);
  const auto amplitude = [&amplitudes](const std::size_t t) {
    return amplitudes.at(t);
  };
  double worst = 0.0;
  for (std::size_t axis = 0; axis <= kComponents; ++axis) {
    // axis == 3 is the diagonal (1, 1, 1).
    const auto field = [&](const std::size_t t) {
      std::array<double, kComponents> e{};
      for (std::size_t k = 0; k < kComponents; ++k)
        e[k] = axis == kComponents || axis == k ? amplitude(t) : 0.0;
      return e;
    };
    for (const double quadratic : {0.0, 0.6}) {
      Tensor d{};
      d[0] = quadratic;
      const auto result = contracted(d, chi3, field);
      for (std::size_t t = 0; t < result.size(); ++t) {
        const auto e = field(t);
        const double squared = e[0] * e[0] + e[1] * e[1] + e[2] * e[2];
        for (std::size_t k = 0; k < kComponents; ++k) {
          const double kerr = window_at(t) * kEpsilon0 * chi3 * squared * e[k];
          const double square =
              k == 0 ? window_at(t) * 2.0 * kEpsilon0 * quadratic * e[0] * e[0] : 0.0;
          const double expected = kerr + square;
          if (expected == 0.0) {
            EXPECT_EQ(result[t][k], 0.0) << "axis " << axis << " row " << k;
          } else {
            const double magnitude = std::abs(kerr) + std::abs(square);
            EXPECT_LE(std::abs(result[t][k] - expected), gamma(16) * magnitude)
                << "axis " << axis << " row " << k << " sample " << t;
            worst = std::max(worst, std::abs(result[t][k] - expected) / magnitude);
          }
        }
      }
    }
  }
  std::cout << "[ measured ] Kerr term: " << worst << " of the magnitudes, bound "
            << gamma(16) << '\n';
}

// A zero coefficient runs the contraction without the Kerr term: no kernel of the
// Kerr instantiation is launched (that instantiation is the pass built without the
// cubic, so its bits are that pass's), and a non-zero one runs only that kernel.
TEST(Crystal, AZeroKerrCoefficientLaunchesNoKerrKernel) {
  const Shape shape{.n_x = 3, .n_y = 2, .n_t = 16, .n_to = 32, .chunk = 4};
  Tensor d{};
  d[3] = 0.6;
  for (const double chi3 : {0.0, 0.9}) {
    const auto problem = crystal_problem(shape, d, chi3);
    // The chunked pass's kernels; the blocks' label the cubic pass alike
    // (`node_blocks_cubic`).
    native::CrystalSource source(problem,
                                 {.mode = native::CrystalHostPass::Mode::chunked});
    source.plan();
    EXPECT_EQ(source.cubic(), chi3 != 0.0);
    const auto view = upload_lab(problem, lab_fill(problem));
    source.synthesise(view);
    ToolCapture capture;
    source.evaluate();
    Kokkos::fence();
    EXPECT_EQ(launched("solprop_native.crystal.contraction_cubic"), chi3 != 0.0);
    EXPECT_EQ(launched("solprop_native.crystal.contraction"), chi3 == 0.0);
  }
}

// The bits of a zero Kerr coefficient: with every entry of d's x row negative and the
// field zero at one sample, the quadratic sum is a negative zero, which adding a Kerr
// term of +0 * 0 would turn positive. The pass built without the cubic keeps -0.0
// there. solprop's pass skips the term at chi3 = 0 too; its einsum starts each sum at
// +0.0, so it holds +0.0 at that sample, equal in value.
TEST(Crystal, AZeroKerrCoefficientKeepsTheQuadraticBits) {
  Tensor d{};
  for (std::size_t j = 0; j < kVoigt; ++j)
    d[j] = -0.1 * static_cast<double>(j + 1);
  constexpr std::size_t silent = 2;
  const auto field = [](const std::size_t t) {
    std::array<double, kComponents> e{};
    if (t != silent)
      e = {1.5, -0.7, 2.3};
    return e;
  };
  // Premise: the witness tells the two passes apart, in the pass's own order.
  {
    const double negative = -0.1 * 0.0;
    ASSERT_TRUE(std::signbit(negative));
    ASSERT_FALSE(std::signbit(negative + 0.0 * 0.0));
  }
  const auto result = contracted(d, 0.0, field);
  EXPECT_EQ(result[silent][0], 0.0);
  EXPECT_TRUE(std::signbit(result[silent][0]));
  // With the term, the same sample is +0.0.
  const auto kerr = contracted(d, 0.9, field);
  EXPECT_EQ(kerr[silent][0], 0.0);
  EXPECT_FALSE(std::signbit(kerr[silent][0]));
}

// A monochromatic plane wave: branch 0 maps to x alone and carries A at coarse bin m,
// d's xx entry and chi3 act. Derivation, by hand, from the two scale factors:
//   the stored spectrum is the raw forward DFT of the coarse samples, so the field is
//   E(t) = (1/n_t)(A e^{i theta} + conj) = E0 cos(theta + phi), E0 = 2|A|/n_t,
//   theta = 2 pi m t / n_to on the fine grid. The pass packs A with 1/n_t and takes an
//   unnormalised complex-to-real transform: the same E(t) at every fine sample.
//   P_x = 2 eps0 d E^2 + eps0 chi3 E^3, with
//   E^2 = (E0^2/2)(1 + cos 2(theta + phi)),
//   E^3 = (E0^3/4)(3 cos(theta + phi) + cos 3(theta + phi)).
//   The raw forward DFT of c e^{i b theta / m} is n_to c at bin b, so
//   P~[2m] = n_to (2 eps0 d)(E0^2/4) e^{2 i phi} = 2 n_to eps0 d A^2 / n_t^2,
//   P~[3m] = n_to (eps0 chi3)(E0^3/8) e^{3 i phi} = n_to eps0 chi3 A^3 / n_t^3.
// A pack scale of 1/n_to for 1/n_t would scale the second by (n_t/n_to)^2 and the third
// by (n_t/n_to)^3: at n_to = 2 n_t a factor 4 and 8, at 4 n_t 16 and 64, so the two
// ratios and the two terms tell a wrong scale apart from a wrong power. The window
// 1 + a cos(2 pi t / n_to) moves a/2 of each line to its neighbours, bins b +- 1, and
// leaves the lines themselves; every bin is checked, against the exponential sums.
// Bound, fixed before the run: the per-evaluation budget at n_x = n_y = 1, relative to
// the peak.
TEST(Crystal, AMonochromaticPlaneWaveGivesItsHarmonicsFromTheTwoScaleFactors) {
  const std::size_t n_t = 32;
  const std::size_t m = 3;
  const double d_xx = 0.6;
  const double chi3 = 0.9;
  const Value amplitude = std::polar(3.0 * static_cast<double>(n_t) / 2.0, 0.7);
  for (const std::size_t ratio : {std::size_t{2}, std::size_t{4}}) {
    const Shape shape{.n_x = 1, .n_y = 1, .n_t = n_t, .n_to = ratio * n_t, .chunk = 1};
    Tensor d{};
    d[0] = d_xx;
    auto problem = crystal_problem(shape, d, chi3);
    const auto n_omega = problem.dims.n_omega;
    const auto n_to = shape.n_to;
    std::ranges::fill(problem.crystal.field_map, 0.0);
    for (std::size_t w = 0; w < n_omega; ++w)
      problem.crystal.field_map[map_index(problem, 0, 0, 0, w)] = 1.0;
    std::vector<Value> lab(2 * n_omega);
    lab[m] = amplitude;
    const auto result = evaluated(problem, lab);
    // The polarisation's exponential sum, c_b at fine bin b, then times the window.
    const double e0 = 2.0 * std::abs(amplitude) / static_cast<double>(n_t);
    const double phi = std::arg(amplitude);
    std::map<long, Value> lines;
    const auto add = [&](const long bin, const Value value) { lines[bin] += value; };
    const auto m_bin = static_cast<long>(m);
    for (const long sign : {-1L, 1L}) {
      const auto s = static_cast<double>(sign);
      add(2 * sign * m_bin,
          2.0 * kEpsilon0 * d_xx * (e0 * e0 / 4.0) * std::polar(1.0, 2.0 * s * phi));
      add(sign * m_bin,
          kEpsilon0 * chi3 * (3.0 * e0 * e0 * e0 / 8.0) * std::polar(1.0, s * phi));
      add(3 * sign * m_bin,
          kEpsilon0 * chi3 * (e0 * e0 * e0 / 8.0) * std::polar(1.0, 3.0 * s * phi));
    }
    add(0, 2.0 * kEpsilon0 * d_xx * (e0 * e0 / 2.0));
    std::map<long, Value> windowed;
    for (const auto& [bin, value] : lines) {
      windowed[bin] += value;
      windowed[bin - 1] += 0.5 * kWindowDepth * value;
      windowed[bin + 1] += 0.5 * kWindowDepth * value;
    }
    std::vector<Value> expected(kComponents * n_omega);
    for (const auto& [bin, value] : windowed)
      if (bin >= 0 && std::cmp_less(bin, n_omega))
        expected[static_cast<std::size_t>(bin)] = static_cast<double>(n_to) * value;
    // Premises: the lines sit inside the coarse band, apart from each other.
    ASSERT_LT(3 * m + 1, n_omega);
    ASSERT_GT(2 * m - 1, m + 1);
    // The two lines from the scale factors, as derived above.
    const auto a = amplitude;
    const auto nt = static_cast<double>(n_t);
    const Value second =
        2.0 * static_cast<double>(n_to) * kEpsilon0 * d_xx * a * a / (nt * nt);
    const Value third =
        static_cast<double>(n_to) * kEpsilon0 * chi3 * a * a * a / (nt * nt * nt);
    const double scale = peak(expected);
    const double bound = evaluation_bound(n_to, 1, 1) * scale;
    EXPECT_LE(std::abs(expected[2 * m] - second), bound);
    EXPECT_LE(std::abs(expected[3 * m] - third), bound);
    EXPECT_LE(std::abs(result[2 * m] - second), bound) << "ratio " << ratio;
    EXPECT_LE(std::abs(result[3 * m] - third), bound) << "ratio " << ratio;
    const double deviation = max_deviation(result, expected);
    EXPECT_LE(deviation, bound) << "ratio " << ratio;
    std::cout << "[ measured ] harmonics at n_to = " << ratio
              << " n_t: " << deviation / scale << " of the peak, bound "
              << evaluation_bound(n_to, 1, 1) << '\n';
  }
}

// A field map orthonormal per column and bin (two columns of a rotation) makes the
// projection undo the synthesis; the same numbers with the component and branch axes
// transposed do not. Bound, fixed before the run: two products and a sum each way and
// the map's own rounding, gamma(8) of the peak; the transposed map must miss by a
// thousand bounds.
TEST(Crystal, SynthesisThenProjectionIsTheIdentityForAnOrthonormalMap) {
  const Shape shape{.n_x = 3, .n_y = 2, .n_t = 8, .n_to = 16, .chunk = 2};
  for (const bool transposed : {false, true}) {
    auto problem = crystal_problem(shape, Tensor{}, 0.0);
    const auto n_omega = problem.dims.n_omega;
    for (std::size_t c = 0; c < problem.dims.n_modes; ++c)
      for (std::size_t w = 0; w < n_omega; ++w) {
        const double alpha = 0.3 + 0.4 * static_cast<double>(c);
        const double beta = 0.2 + 0.1 * static_cast<double>(w);
        const double gamma_angle = 0.5 + 0.05 * static_cast<double>(c + w);
        const double ca = std::cos(alpha);
        const double sa = std::sin(alpha);
        const double cb = std::cos(beta);
        const double sb = std::sin(beta);
        const double cg = std::cos(gamma_angle);
        const double sg = std::sin(gamma_angle);
        // The first two columns of Rz(alpha) Ry(beta) Rx(gamma).
        const double rotation[kComponents][2] = {{ca * cb, ca * sb * sg - sa * cg},
                                                 {sa * cb, sa * sb * sg + ca * cg},
                                                 {-sb, cb * sg}};
        for (std::size_t k = 0; k < kComponents; ++k)
          for (std::size_t j = 0; j < 2; ++j) {
            const std::size_t index =
                transposed ? ((c * 2 + j) * kComponents + k) * n_omega + w
                           : map_index(problem, c, k, j, w);
            problem.crystal.field_map[index] = rotation[k][j];
          }
      }
    native::CrystalSource source(problem);
    const auto lab = lab_fill(problem);
    const auto view = upload_lab(problem, lab);
    LabView out("test.crystal.projected", view.extent(0), view.extent(1));
    native::launch::parallel_for("test.crystal.synthesis",
                                 native::Range2(native::ExecutionSpace{}, {0, 0},
                                                {problem.dims.n_modes, n_omega}),
                                 source.synthesis(view, 1.0));
    source.project(out);
    const auto host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, out);
    std::vector<Value> projected(lab.size());
    for (std::size_t index = 0; index < lab.size(); ++index)
      projected[index] = Value(host.data()[index].real(), host.data()[index].imag());
    const double bound = gamma(8) * peak(lab);
    const double deviation = max_deviation(projected, lab);
    if (transposed)
      EXPECT_GT(deviation, 1000.0 * bound);
    else
      EXPECT_LE(deviation, bound);
    std::cout << "[ measured ] " << (transposed ? "transposed" : "orthonormal")
              << " map: " << deviation / peak(lab) << " of the peak, bound " << gamma(8)
              << '\n';
  }
}

// A 9 x 12 grid (108 nodes, not a power of two) in chunks of seven (fifteen and a
// remainder of three), at n_to = n_t (no fine bin left to zero, and the coarse Nyquist
// bin packed into the fine one), 2 n_t and 4 n_t, with d's eighteen entries and chi3
// all non-zero and the window not all ones, against solprop's pass as direct sums.
// Bound, fixed before the run, relative to the peak as SEP 8's parity rows hold the
// pass: its per-evaluation budget plus the direct sums' gamma(2 n_x n_y + n_omega +
// n_to + 40), tripled, since an error in the field grows at most threefold through a
// cubic.
TEST(Crystal, AGridInChunksOfSevenMatchesTheDirectHostPass) {
  Tensor d{};
  for (std::size_t index = 0; index < d.size(); ++index)
    d[index] = fill(index + 31, 0.8);
  ASSERT_TRUE(std::ranges::none_of(d, [](const double value) { return value == 0.0; }));
  for (const std::size_t ratio : {std::size_t{1}, std::size_t{2}, std::size_t{4}}) {
    const Shape shape{.n_x = 9, .n_y = 12, .n_t = 16, .n_to = ratio * 16, .chunk = 7};
    const auto problem = crystal_problem(shape, d, 6.0);
    ASSERT_NE(problem.dims.n_nodes % shape.chunk, 0U);
    // Premise: at n_to = n_t every fine bin is a coarse one, the Nyquist bin last.
    ASSERT_EQ(problem.dims.n_omega == shape.n_to / 2 + 1, ratio == 1);
    ASSERT_TRUE(std::ranges::any_of(problem.grid.time_window,
                                    [](const double value) { return value != 1.0; }));
    const auto lab = lab_fill(problem);
    const auto reference = reference_polarisation(problem, lab);
    const auto result = evaluated(problem, lab);
    const double scale = peak(reference);
    ASSERT_GT(scale, 0.0);
    const double budget =
        3.0 *
        (evaluation_bound(shape.n_to, shape.n_x, shape.n_y) +
         gamma(2 * problem.dims.n_nodes + problem.dims.n_omega + shape.n_to + 40));
    const double deviation = max_deviation(result, reference);
    EXPECT_LE(deviation, budget * scale) << "ratio " << ratio;
    std::cout << "[ measured ] grid at n_to = " << ratio
              << " n_t: " << deviation / scale << " of the peak, bound " << budget
              << '\n';
  }
}

// One node (a plane wave) and three (a line) through the chunked pass, whose pack and
// crop take a run of nodes over a span of bins a task where the runs are short, against
// solprop's pass as direct sums, at n_to = 2 n_t and 4 n_t, with a chunk of every node
// and a chunk of one (three chunks a pass, each of one node). Bound, fixed before the
// run: AGridInChunksOfSevenMatchesTheDirectHostPass's.
TEST(Crystal, OneAndThreeNodesThroughTheChunkedPassMatchTheDirectSums) {
  Tensor d{};
  for (std::size_t index = 0; index < d.size(); ++index)
    d[index] = fill(index + 17, 0.8);
  for (const std::size_t n_x : {std::size_t{1}, std::size_t{3}})
    for (const std::size_t ratio : {std::size_t{2}, std::size_t{4}})
      for (const std::size_t chunk : std::set<std::size_t>{n_x, 1}) {
        const Shape shape{
            .n_x = n_x, .n_y = 1, .n_t = 64, .n_to = ratio * 64, .chunk = chunk};
        const auto problem = crystal_problem(shape, d, 6.0);
        const auto lab = lab_fill(problem);
        const auto reference = reference_polarisation(problem, lab);
        const auto result =
            evaluated(problem, lab, {.mode = native::CrystalHostPass::Mode::chunked});
        const double scale = peak(reference);
        ASSERT_GT(scale, 0.0);
        const double budget =
            3.0 *
            (evaluation_bound(shape.n_to, shape.n_x, shape.n_y) +
             gamma(2 * problem.dims.n_nodes + problem.dims.n_omega + shape.n_to + 40));
        const double deviation = max_deviation(result, reference);
        EXPECT_LE(deviation, budget * scale)
            << n_x << " nodes, ratio " << ratio << ", chunk " << chunk;
        std::cout << "[ measured ] " << n_x << " nodes at n_to = " << ratio
                  << " n_t, chunk " << chunk << ": " << deviation / scale
                  << " of the peak, bound " << budget << '\n';
      }
}

// Chunks of 7, 1 and 5 nodes against one chunk of all 108: only the temporal
// transforms' batching differs. Bound, fixed before the run, relative to the peak: each
// side's temporal pair, 32 eps per level of n_to, its field's error grown at most
// threefold through the cubic and the forward transform's added, twice.
TEST(Crystal, AnyNodeChunkAgreesWithOneChunk) {
  Tensor d{};
  for (std::size_t index = 0; index < d.size(); ++index)
    d[index] = fill(index + 31, 0.8);
  const Shape whole{.n_x = 9, .n_y = 12, .n_t = 16, .n_to = 32, .chunk = 108};
  const auto problem = crystal_problem(whole, d, 6.0);
  const auto lab = lab_fill(problem);
  const auto expected = evaluated(problem, lab);
  const double scale = peak(expected);
  ASSERT_GT(scale, 0.0);
  const double budget =
      2.0 * 4.0 * 32.0 * kEpsilon * static_cast<double>(ceil_log2(whole.n_to));
  for (const std::size_t chunk : {std::size_t{7}, std::size_t{1}, std::size_t{5}}) {
    auto chunked = problem;
    chunked.dims.node_chunk = chunk;
    const double deviation = max_deviation(evaluated(chunked, lab), expected);
    EXPECT_LE(deviation, budget * scale) << "chunk " << chunk;
    std::cout << "[ measured ] chunk " << chunk << ": " << deviation / scale
              << " of the peak, bound " << budget << '\n';
  }
}

// A line along x (12 x 1) and the same columns along y (1 x 12) are one problem: the
// transverse transform runs along the other axis. Bound, fixed before the run, relative
// to the peak: each side's transverse pair, 32 eps per level of 12, grown as above,
// twice.
TEST(Crystal, ALineAlongXEqualsTheSameLineAlongY) {
  Tensor d{};
  for (std::size_t index = 0; index < d.size(); ++index)
    d[index] = fill(index + 7, 0.8);
  const Shape along_x{.n_x = 12, .n_y = 1, .n_t = 16, .n_to = 32, .chunk = 5};
  const Shape along_y{.n_x = 1, .n_y = 12, .n_t = 16, .n_to = 32, .chunk = 5};
  const auto x_problem = crystal_problem(along_x, d, 6.0);
  const auto y_problem = crystal_problem(along_y, d, 6.0);
  const auto lab = lab_fill(x_problem);
  const auto x_result = evaluated(x_problem, lab);
  const auto y_result = evaluated(y_problem, lab);
  const double scale = peak(x_result);
  ASSERT_GT(scale, 0.0);
  const double budget =
      2.0 * 4.0 * 32.0 * kEpsilon * static_cast<double>(ceil_log2(12));
  const double deviation = max_deviation(x_result, y_result);
  EXPECT_LE(deviation, budget * scale);
  std::cout << "[ measured ] line axes: " << deviation / scale << " of the peak, bound "
            << budget << '\n';
}

// An evaluation, and the synthesis and projection beside it, allocate nothing: every
// View and plan was made at construction and in `plan`. One unmeasured pass first, so
// that growth on first use (a device's team scratch, its kernel launch buffers) is not
// counted. The capture sees Kokkos allocations only (see ToolCapture).
//
// A Cuda build of Kokkos 5.2 reports a zero-byte allocation labelled
// `Kokkos::CudaSpace::TeamScratchMemory` at every team-policy launch that asks for no
// level-1 scratch (`CudaInternal::resize_team_scratch_space` allocates `bytes` while
// its recorded size is still zero): two per chunk here, from the pack's and the crop's
// tiled crossings. Its HIP back end takes the same path under
// `Kokkos::HIPSpace::TeamScratchMemory`. They hold no memory, so the test counts
// allocations of at least one byte, and admits zero-byte ones under those two labels
// alone.
TEST(Crystal, AnEvaluationAllocatesNothing) {
  Tensor d{};
  d[5] = 0.6;
  const Shape shape{.n_x = 9, .n_y = 12, .n_t = 16, .n_to = 32, .chunk = 7};
  const auto problem = crystal_problem(shape, d, 0.9);
  native::CrystalSource source(problem,
                               {.mode = native::CrystalHostPass::Mode::chunked});
  source.plan();
  const auto view = upload_lab(problem, lab_fill(problem));
  LabView out("test.crystal.projected", view.extent(0), view.extent(1));
  source.synthesise(view);
  source.evaluate();
  source.project(out);
  Kokkos::fence();
  const auto ledger = source.memory_ledger();
  {
    ToolCapture capture;
    // Premise: the capture records an allocation with its label and size.
    {
      const Kokkos::View<double*> probe("test.crystal.probe", 1);
    }
    ASSERT_EQ(allocated.size(), 1U);
    ASSERT_EQ(allocated.front().label, "test.crystal.probe");
    ASSERT_EQ(allocated.front().bytes, sizeof(double));
    allocated.clear();
    for (int repeat = 0; repeat < 2; ++repeat) {
      source.synthesise(view);
      source.evaluate();
      source.project(out);
    }
    Kokkos::fence();
    std::size_t holding = 0;
    std::size_t empty = 0;
    for (const auto& [label, bytes] : allocated) {
      if (bytes > 0)
        ++holding;
      else if (label == "Kokkos::CudaSpace::TeamScratchMemory" ||
               label == "Kokkos::HIPSpace::TeamScratchMemory")
        ++empty;
    }
    EXPECT_EQ(holding, 0U) << "allocations of at least one byte:\n"
                           << allocation_list();
    EXPECT_EQ(holding + empty, allocated.size())
        << "zero-byte allocations under another label:\n"
        << allocation_list();
    EXPECT_TRUE(launched("solprop_native.crystal.pack"));
    std::cout << "[ measured ] allocations in two passes: " << allocated.size() << " ("
              << empty << " zero-byte team scratch)\n";
  }
  EXPECT_EQ(source.memory_ledger(), ledger);
}

TEST(Crystal, TheLedgerRowsAreTheAllocatedViews) {
  const Shape shape{.n_x = 9, .n_y = 12, .n_t = 16, .n_to = 64, .chunk = 7};
  const auto problem = crystal_problem(shape, Tensor{}, 0.0);
  native::CrystalSource source(problem);
  const auto ledger = source.memory_ledger();
  source.plan();
  const auto n_omega = problem.dims.n_omega;
  const auto volume = problem.dims.n_modes * n_omega;
  const auto stride = (volume + 3) / 4 * 4;
  // Planning (and a device's transverse work area) changes no row.
  EXPECT_EQ(source.memory_ledger(), ledger);
  EXPECT_EQ(ledger.at("crystal_scratch"), 3 * stride * sizeof(Complex));
  EXPECT_EQ(ledger.at("crystal_node_buffers"),
            node_buffer_bytes(source, problem.dims.n_nodes, shape.chunk, shape.n_to));
  const auto gaps = shape.n_to / 2 + 1 - n_omega;
  EXPECT_EQ(ledger.at("crystal_tables"),
            (problem.crystal.field_map.size() + shape.n_to) * sizeof(double) +
                (n_omega + gaps) * sizeof(std::size_t));
  // No absorber: no branch volumes and no split rows.
  EXPECT_EQ(ledger.at("crystal_absorber"), 0U);
  EXPECT_EQ(ledger.at("crystal_split_rows"), 0U);
  EXPECT_EQ(ledger.size(), 5U);
  for (const auto& [row, bytes] : native::CrystalSource::empty_ledger()) {
    EXPECT_EQ(bytes, 0U);
    EXPECT_TRUE(ledger.contains(row)) << row;
  }
}

TEST(Crystal, AnUnplannedSourceRefusesToEvaluate) {
  const auto problem = crystal_problem(Shape{}, Tensor{}, 0.0);
  native::CrystalSource source(problem);
  EXPECT_THROW(source.evaluate(), std::logic_error);
}

// Each refusal names its field.
TEST(Crystal, AProblemThePassCannotRunIsRefusedByName) {
  const Shape shape{.n_x = 3, .n_y = 2, .n_t = 8, .n_to = 16, .chunk = 4};
  const auto base = crystal_problem(shape, Tensor{}, 0.0);
  EXPECT_NO_THROW(native::require_crystal_source(base));
  const auto refused = [](const native::Problem& problem, const std::string& name) {
    try {
      native::require_crystal_source(problem);
    } catch (const std::invalid_argument& error) {
      EXPECT_NE(std::string(error.what()).find(name), std::string::npos)
          << error.what();
      return;
    }
    ADD_FAILURE() << "no refusal naming " << name;
  };
  auto disabled = base;
  disabled.crystal.enabled = false;
  refused(disabled, "crystal group");
  auto envelope = base;
  envelope.dims.family = native::FieldFamily::envelope;
  refused(envelope, "envelope");
  auto modes = base;
  modes.dims.n_modes = 5;
  refused(modes, "n_modes");
  auto chunk = base;
  chunk.dims.node_chunk = 7;
  refused(chunk, "node_chunk");
  auto map = base;
  map.crystal.field_map.pop_back();
  refused(map, "field_map");
  auto tensor = base;
  tensor.crystal.d_lab.pop_back();
  refused(tensor, "d_lab");
  auto window = base;
  window.grid.time_window.pop_back();
  refused(window, "time_window");
  auto crop = base;
  crop.grid.crop_index.back() = shape.n_to;
  refused(crop, "crop_index");
  // A rising crop that is not the leading bins, and an odd fine grid.
  auto shifted = base;
  for (auto& bin : shifted.grid.crop_index)
    ++bin;
  ASSERT_LE(shifted.grid.crop_index.back(), shape.n_to / 2);
  refused(shifted, "crop_index");
  auto odd = base;
  odd.dims.n_to = shape.n_to + 1;
  odd.grid.time_window.push_back(1.0);
  refused(odd, "even n_to");
  auto kerr = base;
  kerr.crystal.chi3 = std::numeric_limits<double>::infinity();
  refused(kerr, "chi3");
  EXPECT_THROW(native::CrystalSource{disabled}, std::invalid_argument);
}

// -- the in-stage absorbers' term (SEP 8 section 6.5)
// ----------------------------------

// A problem with the in-stage absorbers as solprop lowers them: the in-stage flag, the
// temporal rate on the fine grid (zeros when it is not in-stage, as for a collar alone)
// and the node rate.
native::Problem absorbing_problem(const Shape& shape, const std::vector<double>& fine,
                                  const bool temporal,
                                  const std::vector<double>& node_rate) {
  auto problem = crystal_problem(shape, Tensor{}, 0.0);
  problem.absorber.in_stage = true;
  problem.absorber.fine = temporal ? fine : std::vector<double>(shape.n_to, 0.0);
  problem.crystal.temporal_in_stage = temporal;
  problem.crystal.node_rate = node_rate;
  return problem;
}

// A time-dependent power rate, positive at every sample, 1/m.
std::vector<double> varying_rate(const std::size_t n_to, const double scale) {
  std::vector<double> rate(n_to);
  for (std::size_t t = 0; t < n_to; ++t) {
    const double phase = kTwoPi * static_cast<double>(t) / static_cast<double>(n_to);
    rate[t] = scale * (1.2 + 0.7 * std::cos(phase) + 0.4 * std::sin(3.0 * phase));
  }
  return rate;
}

// Write `lab` (row `column * 2 + branch`) times `1 / (n_x n_y)` into the absorber
// volumes, as the stage input does.
void write_absorber(const native::CrystalSource& source, const native::Problem& problem,
                    const std::vector<Value>& lab) {
  const auto cells = source.absorber_cells();
  auto host = Kokkos::create_mirror_view(cells.values);
  const auto columns = problem.dims.n_modes;
  const auto n_omega = problem.dims.n_omega;
  const double scale = 1.0 / static_cast<double>(columns);
  for (std::size_t c = 0; c < columns; ++c)
    for (std::size_t j = 0; j < 2; ++j)
      for (std::size_t w = 0; w < n_omega; ++w) {
        const auto value = scale * lab[(2 * c + j) * n_omega + w];
        host(j * cells.stride + w * cells.plane + c) =
            Complex(value.real(), value.imag());
      }
  Kokkos::deep_copy(cells.values, host);
}

// The absorber volumes, as `lab` is laid out.
std::vector<Value> read_absorber(const native::CrystalSource& source,
                                 const native::Problem& problem) {
  const auto cells = source.absorber_cells();
  const auto host =
      Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, cells.values);
  const auto columns = problem.dims.n_modes;
  const auto n_omega = problem.dims.n_omega;
  std::vector<Value> result(columns * 2 * n_omega);
  for (std::size_t c = 0; c < columns; ++c)
    for (std::size_t j = 0; j < 2; ++j)
      for (std::size_t w = 0; w < n_omega; ++w) {
        const auto& value = host(j * cells.stride + w * cells.plane + c);
        result[(2 * c + j) * n_omega + w] = Value(value.real(), value.imag());
      }
  return result;
}

std::vector<Value> absorber_term(const native::Problem& problem,
                                 const std::vector<Value>& lab) {
  native::CrystalSource source(problem);
  source.plan();
  write_absorber(source, problem, lab);
  source.evaluate_absorber();
  return read_absorber(source, problem);
}

// How the direct sums below apply the absorbers: as the reference does, at each node
// with the collar's part added; per stored column, with no transverse transform; or
// with the collar's factor multiplying the timed term instead of adding to it.
enum class Absorbing : std::uint8_t { at_nodes, per_column, collar_times_timed };

// solprop's `CrystalPass.absorber_term` before its mask, as direct sums in the
// reference's order and normalisation: `ifft2` with 1/(n_x n_y); per node, `irfft`
// onto n_to samples with 1/n_to and no pad scale, times -0.5 fine(t), a raw `rfft` and
// the crop; the collar's -0.5 node_rate(node) times the untransformed node spectrum
// added; a raw `fft2`.
std::vector<Value> reference_absorber(const native::Problem& problem,
                                      const std::vector<Value>& lab,
                                      const Absorbing how = Absorbing::at_nodes) {
  const auto n_x = problem.spatial.n_x;
  const auto n_y = problem.spatial.n_y;
  const auto nodes = n_x * n_y;
  const auto n_omega = problem.dims.n_omega;
  const auto n_to = problem.dims.n_to;
  const bool temporal = problem.crystal.temporal_in_stage;
  const auto& fine = problem.absorber.fine;
  const auto& node_rate = problem.crystal.node_rate;
  const bool transverse = how != Absorbing::per_column;
  const auto transverse_phase = [&](const std::size_t c, const std::size_t n,
                                    const double sign) {
    const double turns =
        static_cast<double>(((c % n_x) * (n % n_x)) % n_x) / static_cast<double>(n_x) +
        static_cast<double>(((c / n_x) * (n / n_x)) % n_y) / static_cast<double>(n_y);
    return std::polar(1.0, sign * kTwoPi * turns);
  };
  const auto temporal_phase = [&](const std::size_t q, const std::size_t t,
                                  const double sign) {
    return std::polar(1.0, sign * kTwoPi * static_cast<double>((q * t) % n_to) /
                               static_cast<double>(n_to));
  };
  // spectrum[(j * nodes + n) * n_omega + w]
  std::vector<Value> spectrum(2 * nodes * n_omega);
  for (std::size_t j = 0; j < 2; ++j)
    for (std::size_t n = 0; n < nodes; ++n)
      for (std::size_t w = 0; w < n_omega; ++w) {
        Value value{};
        if (transverse) {
          for (std::size_t c = 0; c < nodes; ++c)
            value += lab[(2 * c + j) * n_omega + w] * transverse_phase(c, n, 1.0);
          value /= static_cast<double>(nodes);
        } else {
          value = lab[(2 * n + j) * n_omega + w];
        }
        spectrum[(j * nodes + n) * n_omega + w] = value;
      }
  std::vector<Value> term(spectrum.size());
  for (std::size_t j = 0; j < 2; ++j)
    for (std::size_t n = 0; n < nodes; ++n) {
      const auto at = [&](const std::size_t w) {
        return spectrum[(j * nodes + n) * n_omega + w];
      };
      std::vector<Value> timed(n_omega);
      if (temporal) {
        std::vector<double> signal(n_to);
        for (std::size_t t = 0; t < n_to; ++t) {
          double sum = 0.0;
          for (std::size_t w = 0; w < n_omega; ++w) {
            // The real inverse reads the real part of the zero and Nyquist bins.
            if (w == 0 || 2 * w == n_to)
              sum += at(w).real() * temporal_phase(w, t, 1.0).real();
            else
              sum += 2.0 * (at(w) * temporal_phase(w, t, 1.0)).real();
          }
          signal[t] = -0.5 * fine[t] * (sum / static_cast<double>(n_to));
        }
        for (std::size_t w = 0; w < n_omega; ++w)
          for (std::size_t t = 0; t < n_to; ++t)
            timed[w] += signal[t] * temporal_phase(w, t, -1.0);
      }
      const double collar = node_rate.empty() ? 0.0 : -0.5 * node_rate[n];
      for (std::size_t w = 0; w < n_omega; ++w) {
        Value value = timed[w];
        if (!temporal)
          value = collar * at(w);
        else if (how == Absorbing::collar_times_timed)
          value = collar == 0.0 ? timed[w] : collar * timed[w];
        else
          value += collar * at(w);
        term[(j * nodes + n) * n_omega + w] = value;
      }
    }
  std::vector<Value> result(lab.size());
  for (std::size_t c = 0; c < nodes; ++c)
    for (std::size_t j = 0; j < 2; ++j)
      for (std::size_t w = 0; w < n_omega; ++w) {
        Value value{};
        if (transverse) {
          for (std::size_t n = 0; n < nodes; ++n)
            value += term[(j * nodes + n) * n_omega + w] * transverse_phase(c, n, -1.0);
        } else {
          value = term[(j * nodes + c) * n_omega + w];
        }
        result[(2 * c + j) * n_omega + w] = value;
      }
  return result;
}

// The absorber term's budget, relative to the peak, fixed before any run: the node
// pass's per-evaluation budget (the same transforms, fewer pointwise operations) plus
// the direct sums' gamma(2 n_x n_y + n_omega + n_to + 40). The term is linear in the
// state, so nothing grows it.
double absorber_bound(const native::Problem& problem) {
  return evaluation_bound(problem.dims.n_to, problem.spatial.n_x, problem.spatial.n_y) +
         gamma(2 * problem.dims.n_nodes + problem.dims.n_omega + problem.dims.n_to +
               40);
}

// A plane wave with one coarse bin m in each branch and a constant rate r0: the timed
// term is -0.5 r0 times the input at m and zero elsewhere. Derivation: the pack writes
// A / n_to at fine bin m, the unnormalised complex-to-real transform gives
// (2 / n_to) Re(A e^{i theta}), the rate scales it by -0.5 r0, and the raw forward
// transform returns n_to times each exponential's coefficient: -0.5 r0 A at m. A pack
// scale of 1/n_t would give n_to / n_t times that (2 and 4 here), a missing half twice
// it. Bound, fixed before the run: the per-evaluation budget at n_x = n_y = 1, relative
// to the peak.
TEST(Crystal, TheAbsorberTermOfOneFrequencyIsTheHandValue) {
  const std::size_t n_t = 32;
  const std::size_t m = 5;
  const double r0 = 3.5;
  const Value first = std::polar(2.0, 0.4);
  const Value second = std::polar(0.7, -1.9);
  for (const std::size_t ratio : {std::size_t{2}, std::size_t{4}}) {
    const Shape shape{.n_x = 1, .n_y = 1, .n_t = n_t, .n_to = ratio * n_t, .chunk = 1};
    const auto problem =
        absorbing_problem(shape, std::vector<double>(shape.n_to, r0), true, {0.0});
    const auto n_omega = problem.dims.n_omega;
    ASSERT_LT(m, n_omega - 1);
    std::vector<Value> lab(2 * n_omega);
    lab[m] = first;
    lab[n_omega + m] = second;
    std::vector<Value> expected(lab.size());
    expected[m] = -0.5 * r0 * first;
    expected[n_omega + m] = -0.5 * r0 * second;
    const auto result = absorber_term(problem, lab);
    const double scale = peak(expected);
    const double bound = evaluation_bound(shape.n_to, 1, 1);
    const double deviation = max_deviation(result, expected);
    EXPECT_LE(deviation, bound * scale) << "ratio " << ratio;
    std::cout << "[ measured ] one frequency at n_to = " << ratio
              << " n_t: " << deviation / scale << " of the peak, bound " << bound
              << '\n';
  }
}

// A collar alone on a 9 x 12 grid, its rate r at the one node (x0, y0) = (2, 5), and
// each branch a delta at column k0 = (7, 3) of every bin. The node spectra are
// A / (n_x n_y) e^{+i k0.n}, the collar keeps node n0 times -0.5 r, and the raw
// forward transform gives term(c) = -0.5 r A / (n_x n_y) e^{i (k0 - c).n0}, the phase
// 2 pi ((x_k0 - x_c) x0 / n_x + (y_k0 - y_c) y0 / n_y). The same rate read with the
// axes transposed, at node (x, y) = (n0 / n_y, n0 % n_y), gives another term, which
// must miss by a thousand bounds. Bound, fixed before the run: the per-evaluation
// budget, relative to the peak.
TEST(Crystal, ACollarAloneMultipliesTheNode) {
  const Shape shape{.n_x = 9, .n_y = 12, .n_t = 8, .n_to = 16, .chunk = 5};
  const std::size_t nodes = shape.n_x * shape.n_y;
  const std::size_t x0 = 2;
  const std::size_t y0 = 5;
  const std::size_t n0 = y0 * shape.n_x + x0;
  const double rate = 6.0;
  std::vector<double> node_rate(nodes, 0.0);
  node_rate[n0] = rate;
  const auto problem = absorbing_problem(shape, {}, false, node_rate);
  const auto n_omega = problem.dims.n_omega;
  const std::size_t k0 = 3 * shape.n_x + 7;
  std::vector<Value> lab(nodes * 2 * n_omega);
  std::vector<Value> amplitude(2 * n_omega);
  for (std::size_t j = 0; j < 2; ++j)
    for (std::size_t w = 0; w < n_omega; ++w) {
      amplitude[j * n_omega + w] = Value(fill(j * n_omega + w, 1.0), fill(w + 40, 1.0));
      lab[(2 * k0 + j) * n_omega + w] = amplitude[j * n_omega + w];
    }
  const auto hand = [&](const std::size_t x, const std::size_t y) {
    std::vector<Value> expected(lab.size());
    for (std::size_t c = 0; c < nodes; ++c) {
      const auto dx =
          static_cast<double>(k0 % shape.n_x) - static_cast<double>(c % shape.n_x);
      // The rows y of k0 and c: whole divisions by n_x.
      const std::size_t row_k0 = k0 / shape.n_x;
      const std::size_t row_c = c / shape.n_x;
      const auto dy = static_cast<double>(row_k0) - static_cast<double>(row_c);
      const double turns =
          dx * static_cast<double>(x) / static_cast<double>(shape.n_x) +
          dy * static_cast<double>(y) / static_cast<double>(shape.n_y);
      for (std::size_t j = 0; j < 2; ++j)
        for (std::size_t w = 0; w < n_omega; ++w)
          expected[(2 * c + j) * n_omega + w] =
              -0.5 * rate * amplitude[j * n_omega + w] / static_cast<double>(nodes) *
              std::polar(1.0, kTwoPi * turns);
    }
    return expected;
  };
  const auto expected = hand(x0, y0);
  const auto transposed = hand(n0 / shape.n_y, n0 % shape.n_y);
  ASSERT_NE(n0 / shape.n_y, x0);
  const auto result = absorber_term(problem, lab);
  const double scale = peak(expected);
  const double bound = evaluation_bound(shape.n_to, shape.n_x, shape.n_y);
  const double deviation = max_deviation(result, expected);
  const double other = max_deviation(result, transposed);
  EXPECT_LE(deviation, bound * scale);
  EXPECT_GT(other, 1000.0 * bound * scale);
  std::cout << "[ measured ] collar alone: " << deviation / scale
            << " of the peak, transposed rate " << other / scale << ", bound " << bound
            << '\n';
}

// The collar and the temporal absorber together are the sum of each alone, on a 9 x 12
// grid in chunks of seven, and the direct sums' term. Bound, fixed before the run:
// three sides' budgets for the sum, one plus the direct sums' for the reference.
// Premise: neither part is zero, and the collar's factor multiplying the timed term
// (their product form) differs from the sum by more than a thousand bounds.
TEST(Crystal, CollarAndTemporalPartsAdd) {
  const Shape shape{.n_x = 9, .n_y = 12, .n_t = 16, .n_to = 32, .chunk = 7};
  const std::size_t nodes = shape.n_x * shape.n_y;
  std::vector<double> node_rate(nodes);
  for (std::size_t n = 0; n < nodes; ++n)
    node_rate[n] = 2.0 + fill(n + 3, 1.5);
  const auto fine = varying_rate(shape.n_to, 0.8);
  const auto both = absorbing_problem(shape, fine, true, node_rate);
  const auto collar = absorbing_problem(shape, fine, false, node_rate);
  const auto timed =
      absorbing_problem(shape, fine, true, std::vector<double>(nodes, 0.0));
  const auto lab = lab_fill(both);
  const auto term = absorber_term(both, lab);
  const auto collar_term = absorber_term(collar, lab);
  const auto timed_term = absorber_term(timed, lab);
  const double scale = peak(term);
  const double bound = absorber_bound(both);
  ASSERT_GT(peak(collar_term), 1000.0 * bound * scale);
  ASSERT_GT(peak(timed_term), 1000.0 * bound * scale);
  const auto reference = reference_absorber(both, lab);
  const auto product = reference_absorber(both, lab, Absorbing::collar_times_timed);
  ASSERT_GT(max_deviation(product, reference), 1000.0 * bound * scale);
  std::vector<Value> sum(term.size());
  for (std::size_t index = 0; index < sum.size(); ++index)
    sum[index] = collar_term[index] + timed_term[index];
  const double parts = max_deviation(term, sum);
  const double direct = max_deviation(term, reference);
  EXPECT_LE(parts, 3.0 * bound * scale);
  EXPECT_LE(direct, bound * scale);
  EXPECT_GT(max_deviation(term, product), 1000.0 * bound * scale);
  std::cout << "[ measured ] collar and temporal: " << parts / scale
            << " of the peak from the parts' sum, " << direct / scale
            << " from the direct sums, bound " << bound << '\n';
}

// A channel of the term is its absorber's part alone: on a 9 x 12 grid in chunks of
// seven with the collar and the temporal absorber, `node_collar` is the term of the
// problem holding the collar alone and `temporal` that of the problem holding the
// temporal absorber alone, and the two add to the whole (`both`). Premise: neither part
// is zero. A channel the problem does not hold is refused as a logic error. Bound,
// fixed before the run: absorber_bound relative to the peak, each side's, so twice it
// for a channel against its problem, three times for the sum (as
// CollarAndTemporalPartsAdd).
TEST(Crystal, AChannelOfTheAbsorberTermIsItsPart) {
  const Shape shape{.n_x = 9, .n_y = 12, .n_t = 16, .n_to = 32, .chunk = 7};
  const std::size_t nodes = shape.n_x * shape.n_y;
  std::vector<double> node_rate(nodes);
  for (std::size_t n = 0; n < nodes; ++n)
    node_rate[n] = 2.0 + fill(n + 3, 1.5);
  const auto fine = varying_rate(shape.n_to, 0.8);
  const auto both = absorbing_problem(shape, fine, true, node_rate);
  const auto collar = absorbing_problem(shape, fine, false, node_rate);
  const auto timed =
      absorbing_problem(shape, fine, true, std::vector<double>(nodes, 0.0));
  const auto lab = lab_fill(both);
  native::CrystalSource source(both);
  source.plan();
  const auto channel_term = [&](const native::AbsorberChannel channel) {
    write_absorber(source, both, lab);
    source.evaluate_absorber(channel);
    return read_absorber(source, both);
  };
  const auto whole = channel_term(native::AbsorberChannel::both);
  const auto collar_part = channel_term(native::AbsorberChannel::node_collar);
  const auto timed_part = channel_term(native::AbsorberChannel::temporal);
  const double scale = peak(whole);
  const double bound = absorber_bound(both);
  ASSERT_GT(peak(collar_part), 1000.0 * bound * scale);
  ASSERT_GT(peak(timed_part), 1000.0 * bound * scale);
  const double as_collar = max_deviation(collar_part, absorber_term(collar, lab));
  const double as_timed = max_deviation(timed_part, absorber_term(timed, lab));
  EXPECT_LE(as_collar, 2.0 * bound * scale);
  EXPECT_LE(as_timed, 2.0 * bound * scale);
  std::vector<Value> sum(whole.size());
  for (std::size_t index = 0; index < sum.size(); ++index)
    sum[index] = collar_part[index] + timed_part[index];
  const double parts = max_deviation(whole, sum);
  EXPECT_LE(parts, 3.0 * bound * scale);
  std::cout << "[ measured ] channels: collar " << as_collar / scale << ", temporal "
            << as_timed / scale << ", sum " << parts / scale << " of the peak, bound "
            << bound << '\n';
  // A channel the problem does not hold.
  native::CrystalSource collar_only(collar);
  collar_only.plan();
  EXPECT_THROW(collar_only.evaluate_absorber(native::AbsorberChannel::temporal),
               std::logic_error);
  native::CrystalSource timed_only(timed);
  timed_only.plan();
  EXPECT_THROW(timed_only.evaluate_absorber(native::AbsorberChannel::node_collar),
               std::logic_error);
}

// The stage calls the term with no channel: the default is both, and the term it forms
// is the explicit `both`'s bit for bit, on one source (one set of plans), with the
// collar and the temporal absorber and with each alone. This holds the default alone:
// both calls take one path, so it cannot see the stage's term move from what it was
// before the channel argument; that rests on the `both` path passing the former
// arguments, and on the crystal parity rows and the other routes' digests.
TEST(Crystal, TheStageCallsTheTermWithBothChannels) {
  const Shape shape{.n_x = 9, .n_y = 12, .n_t = 16, .n_to = 32, .chunk = 7};
  const std::size_t nodes = shape.n_x * shape.n_y;
  std::vector<double> node_rate(nodes);
  for (std::size_t n = 0; n < nodes; ++n)
    node_rate[n] = 1.0 + fill(n + 7, 1.2);
  const auto fine = varying_rate(shape.n_to, 0.6);
  for (const auto& [temporal, rates] :
       {std::pair{true, node_rate}, std::pair{false, node_rate},
        std::pair{true, std::vector<double>(nodes, 0.0)}}) {
    const auto problem = absorbing_problem(shape, fine, temporal, rates);
    const auto lab = lab_fill(problem);
    native::CrystalSource source(problem);
    source.plan();
    write_absorber(source, problem, lab);
    source.evaluate_absorber();
    const auto stage = read_absorber(source, problem);
    write_absorber(source, problem, lab);
    source.evaluate_absorber(native::AbsorberChannel::both);
    const auto explicit_both = read_absorber(source, problem);
    ASSERT_GT(peak(stage), 0.0);
    for (std::size_t index = 0; index < stage.size(); ++index) {
      ASSERT_EQ(stage[index].real(), explicit_both[index].real()) << index;
      ASSERT_EQ(stage[index].imag(), explicit_both[index].imag()) << index;
    }
  }
}

// The temporal product is taken at each node, not at each stored column: on a line of
// 16 nodes with a k-asymmetric input and a time-dependent rate the term is the
// per-node direct sums', and the per-column ones (a column's spectrum completed as a
// real signal pairs +omega at q with -omega at q, not at -q) differ from it by more
// than a thousand bounds, the premise asserted. At n_to = 2 n_t and 4 n_t. Bound, fixed
// before the run: absorber_bound, relative to the peak.
TEST(Crystal, TheAbsorberTermActsAtTheNodeNotTheColumn) {
  for (const std::size_t ratio : {std::size_t{2}, std::size_t{4}}) {
    const Shape shape{.n_x = 16, .n_y = 1, .n_t = 16, .n_to = ratio * 16, .chunk = 5};
    const auto problem = absorbing_problem(shape, varying_rate(shape.n_to, 1.3), true,
                                           std::vector<double>(16, 0.0));
    const auto lab = lab_fill(problem);
    // Premise: the input is not symmetric in k.
    const auto n_omega = problem.dims.n_omega;
    // Branch 0 of columns 1 and 15 (k = +1 and -1) at bin 1.
    ASSERT_NE(lab[(std::size_t{2} * 1) * n_omega + 1],
              lab[(std::size_t{2} * 15) * n_omega + 1]);
    const auto at_nodes = reference_absorber(problem, lab);
    const auto per_column = reference_absorber(problem, lab, Absorbing::per_column);
    const double scale = peak(at_nodes);
    const double bound = absorber_bound(problem);
    ASSERT_GT(max_deviation(per_column, at_nodes), 1000.0 * bound * scale);
    const auto result = absorber_term(problem, lab);
    const double deviation = max_deviation(result, at_nodes);
    const double other = max_deviation(result, per_column);
    EXPECT_LE(deviation, bound * scale) << "ratio " << ratio;
    EXPECT_GT(other, 1000.0 * bound * scale) << "ratio " << ratio;
    std::cout << "[ measured ] at the nodes, n_to = " << ratio
              << " n_t: " << deviation / scale << " of the peak, per column "
              << other / scale << ", bound " << bound << '\n';
  }
}

// Chunks of seven against one chunk of every node, on 16 and on 108 nodes, with the
// collar and the temporal absorber: the node pass runs first in both, so that the node
// rows hold its third component and the source's spectra when the term starts. Bound,
// fixed before the run, relative to the peak: each side's temporal pair, 32 eps per
// level of n_to, twice. The node pass after the term keeps its bits (a source with no
// absorber gives them), with and without the tail chunk.
TEST(Crystal, TheAbsorberTermWithATailChunkIsTheOneChunkTerm) {
  for (const auto& [n_x, n_y] : {std::pair<std::size_t, std::size_t>{16, 1},
                                 std::pair<std::size_t, std::size_t>{9, 12}}) {
    const std::size_t nodes = n_x * n_y;
    const Shape whole{.n_x = n_x, .n_y = n_y, .n_t = 16, .n_to = 32, .chunk = nodes};
    std::vector<double> node_rate(nodes);
    for (std::size_t n = 0; n < nodes; ++n)
      node_rate[n] = 1.0 + fill(n + 9, 0.9);
    Tensor d{};
    for (std::size_t index = 0; index < d.size(); ++index)
      d[index] = fill(index + 31, 0.8);
    auto problem =
        absorbing_problem(whole, varying_rate(whole.n_to, 0.6), true, node_rate);
    problem.crystal.d_lab.assign(d.begin(), d.end());
    problem.crystal.chi3 = 6.0;
    const auto lab = lab_fill(problem);
    // The node pass, then the term; its scratch then the term.
    const auto run = [&](const native::Problem& chunked) {
      native::CrystalSource source(chunked);
      source.plan();
      const auto view = upload_lab(chunked, lab);
      source.synthesise(view);
      source.evaluate();
      write_absorber(source, chunked, lab);
      source.evaluate_absorber();
      const auto term = read_absorber(source, chunked);
      // The node pass again, after the term.
      source.synthesise(view);
      source.evaluate();
      return std::pair{term, read_scratch(source, chunked)};
    };
    const auto [expected, whole_scratch] = run(problem);
    const double scale = peak(expected);
    ASSERT_GT(scale, 0.0);
    const double bound =
        2.0 * 32.0 * kEpsilon * static_cast<double>(ceil_log2(whole.n_to));
    auto chunked = problem;
    chunked.dims.node_chunk = 7;
    ASSERT_NE(nodes % 7, 0U);
    const auto [term, scratch] = run(chunked);
    const double deviation = max_deviation(term, expected);
    EXPECT_LE(deviation, bound * scale) << nodes << " nodes";
    // The same node pass on a problem with no absorber, at each chunk setting.
    const auto keeps_its_bits = [&lab](const std::vector<Value>& after,
                                       native::Problem plain) {
      plain.absorber = {};
      plain.crystal.temporal_in_stage = false;
      plain.crystal.node_rate.clear();
      const auto clean = evaluated(plain, lab);
      ASSERT_EQ(after.size(), clean.size());
      for (std::size_t index = 0; index < clean.size(); ++index) {
        ASSERT_EQ(after[index].real(), clean[index].real()) << index;
        ASSERT_EQ(after[index].imag(), clean[index].imag()) << index;
      }
    };
    keeps_its_bits(whole_scratch, problem);
    keeps_its_bits(scratch, chunked);
    std::cout << "[ measured ] tail chunk on " << nodes
              << " nodes: " << deviation / scale << " of the peak, bound " << bound
              << '\n';
  }
}

// The plane wave's one node is a grid's every node with the same spectrum: a 3 x 4
// grid whose only non-zero column is k = 0 holds that column's spectrum at every node,
// so its term is the plane wave's at k = 0 and zero elsewhere. Bound, fixed before the
// run: absorber_bound of the grid, relative to the peak.
TEST(Crystal, OneNodeIsAOneByOneGrid) {
  const auto fine = varying_rate(32, 1.1);
  const Shape one{.n_x = 1, .n_y = 1, .n_t = 16, .n_to = 32, .chunk = 1};
  const Shape grid{.n_x = 3, .n_y = 4, .n_t = 16, .n_to = 32, .chunk = 5};
  const auto plane = absorbing_problem(one, fine, true, {0.0});
  const auto lattice =
      absorbing_problem(grid, fine, true, std::vector<double>(12, 0.0));
  const auto lab = lab_fill(plane);
  std::vector<Value> lab_grid(lattice.dims.n_modes * 2 * lattice.dims.n_omega);
  std::ranges::copy(lab, lab_grid.begin());
  const auto plane_term = absorber_term(plane, lab);
  std::vector<Value> expected(lab_grid.size());
  std::ranges::copy(plane_term, expected.begin());
  const auto grid_term = absorber_term(lattice, lab_grid);
  const double scale = peak(expected);
  ASSERT_GT(scale, 0.0);
  const double bound = absorber_bound(lattice);
  const double deviation = max_deviation(grid_term, expected);
  EXPECT_LE(deviation, bound * scale);
  // And the plane wave is its direct sums'.
  const double direct = max_deviation(plane_term, reference_absorber(plane, lab));
  EXPECT_LE(direct, absorber_bound(plane) * scale);
  std::cout << "[ measured ] one node against a grid's k = 0: " << deviation / scale
            << " of the peak, direct " << direct / scale << ", bound " << bound << '\n';
}

// The absorber term allocates nothing, with the temporal pair (and the tail chunk) and
// with the collar alone: one unmeasured round first, as AnEvaluationAllocatesNothing,
// whose note on a device's zero-byte team-scratch events applies here too.
TEST(Crystal, AnAbsorberEvaluationAllocatesNothing) {
  const Shape shape{.n_x = 9, .n_y = 12, .n_t = 16, .n_to = 32, .chunk = 7};
  const std::size_t nodes = shape.n_x * shape.n_y;
  std::vector<double> node_rate(nodes, 0.0);
  node_rate[17] = 2.0;
  for (const bool temporal : {true, false}) {
    const auto problem =
        absorbing_problem(shape, varying_rate(shape.n_to, 0.5), temporal, node_rate);
    native::CrystalSource source(problem,
                                 {.mode = native::CrystalHostPass::Mode::chunked});
    source.plan();
    const auto view = upload_lab(problem, lab_fill(problem));
    source.synthesise(view);
    source.evaluate();
    source.evaluate_absorber();
    Kokkos::fence();
    ToolCapture capture;
    {
      const Kokkos::View<double*> probe("test.crystal.probe", 1);
    }
    ASSERT_EQ(allocated.size(), 1U);
    ASSERT_EQ(allocated.front().label, "test.crystal.probe");
    allocated.clear();
    for (int repeat = 0; repeat < 2; ++repeat) {
      source.synthesise(view);
      source.evaluate();
      source.evaluate_absorber();
    }
    Kokkos::fence();
    std::size_t holding = 0;
    std::size_t empty = 0;
    for (const auto& [label, bytes] : allocated) {
      if (bytes > 0)
        ++holding;
      else if (label == "Kokkos::CudaSpace::TeamScratchMemory" ||
               label == "Kokkos::HIPSpace::TeamScratchMemory")
        ++empty;
    }
    EXPECT_EQ(holding, 0U) << "allocations of at least one byte:\n"
                           << allocation_list();
    EXPECT_EQ(holding + empty, allocated.size())
        << "zero-byte allocations under another label:\n"
        << allocation_list();
    EXPECT_EQ(launched("solprop_native.crystal.absorber_pack"), temporal);
    EXPECT_EQ(launched("solprop_native.crystal.absorber_rate"), temporal);
    EXPECT_EQ(launched("solprop_native.crystal.absorber_crop"), temporal);
    EXPECT_EQ(launched("solprop_native.crystal.collar"), !temporal);
    std::cout << "[ measured ] absorber allocations in two passes ("
              << (temporal ? "temporal and collar" : "collar alone")
              << "): " << allocated.size() << " (" << empty
              << " zero-byte team scratch)\n";
  }
}

// The flags read from the problem: the volumes under either scheme (a split alone
// holds them too), and a source with no in-stage absorber refuses to form the term.
TEST(Crystal, TheAbsorberFlagsAreTheProblems) {
  const Shape shape{.n_x = 3, .n_y = 2, .n_t = 8, .n_to = 16, .chunk = 4};
  auto split = crystal_problem(shape, Tensor{}, 0.0);
  split.absorber.split_step = true;
  split.absorber.coarse.assign(shape.n_t, 1.0);
  split.crystal.node_rate.assign(6, 0.0);
  native::CrystalSource source(split);
  EXPECT_TRUE(source.holds_absorber_volumes());
  EXPECT_FALSE(source.in_stage_temporal());
  EXPECT_FALSE(source.collar());
  EXPECT_EQ(source.absorber_cells().values.size(), 2 * source.cells().stride);
  source.plan();
  EXPECT_THROW(source.evaluate_absorber(), std::logic_error);
  const native::CrystalSource plain(crystal_problem(shape, Tensor{}, 0.0));
  EXPECT_FALSE(plain.holds_absorber_volumes());
  EXPECT_EQ(plain.absorber_cells().values.size(), 0U);
  std::vector<double> node_rate(6, 0.0);
  node_rate[4] = 1.0;
  const native::CrystalSource collared(absorbing_problem(shape, {}, false, node_rate));
  EXPECT_TRUE(collared.holds_absorber_volumes());
  EXPECT_FALSE(collared.in_stage_temporal());
  EXPECT_TRUE(collared.collar());
  const native::CrystalSource timed(
      absorbing_problem(shape, varying_rate(16, 1.0), true, {}));
  EXPECT_TRUE(timed.in_stage_temporal());
  EXPECT_FALSE(timed.collar());
}

// Absorber volumes whose bytes overflow are refused by name before any allocation, by
// the scratch's rule with two volumes more: here the three scratch volumes fit in a
// size_t of bytes and the five do not. No assembled problem can reach the rule: the
// workspace's checks need the field map and the other tables at their extents first,
// real arrays of the same order, so the extents are set on a hand-built problem. The
// absorbers' rates are refused by name when the term could not read them.
TEST(Crystal, AbsorberVolumesTooLargeAreRefusedByName) {
  const Shape shape{.n_x = 3, .n_y = 2, .n_t = 8, .n_to = 16, .chunk = 4};
  auto huge = absorbing_problem(shape, varying_rate(16, 1.0), true, {});
  // 2^56 nodes and five bins: a padded volume of 5 * 2^56 + 4 values.
  huge.spatial.n_x = std::size_t{1} << 30U;
  huge.spatial.n_y = std::size_t{1} << 26U;
  const std::size_t nodes = std::size_t{1} << 56U;
  huge.dims.n_modes = nodes;
  huge.dims.n_nodes = nodes;
  const auto padded = nodes * huge.dims.n_omega + 4;
  const auto limit = std::numeric_limits<std::size_t>::max();
  ASSERT_EQ(huge.dims.n_omega, 5U);
  ASSERT_LE(padded, limit / (3 * sizeof(Complex)));
  ASSERT_GT(padded, limit / (5 * sizeof(Complex)));
  try {
    native::require_crystal_source(huge);
    ADD_FAILURE() << "no refusal of the absorber volumes";
  } catch (const std::length_error& error) {
    EXPECT_NE(std::string(error.what()).find("crystal absorber volumes"),
              std::string::npos)
        << error.what();
  }
  EXPECT_THROW(native::CrystalSource{huge}, std::length_error);
  // Without the absorbers that rule does not run: a later check (the crop's) refuses.
  auto plain = huge;
  plain.absorber = {};
  plain.crystal.temporal_in_stage = false;
  try {
    native::require_crystal_source(plain);
    ADD_FAILURE() << "no refusal";
  } catch (const std::exception& error) {
    EXPECT_EQ(std::string(error.what()).find("crystal absorber volumes"),
              std::string::npos)
        << error.what();
  }
  const auto refused = [](const native::Problem& problem, const std::string& name) {
    try {
      native::require_crystal_source(problem);
    } catch (const std::invalid_argument& error) {
      EXPECT_NE(std::string(error.what()).find(name), std::string::npos)
          << error.what();
      return;
    }
    ADD_FAILURE() << "no refusal naming " << name;
  };
  const auto base = absorbing_problem(shape, varying_rate(16, 1.0), true,
                                      std::vector<double>(6, 1.0));
  EXPECT_NO_THROW(native::require_crystal_source(base));
  auto short_rate = base;
  short_rate.crystal.node_rate.pop_back();
  refused(short_rate, "node_rate must be empty or hold n_nodes = 6");
  auto nan_rate = base;
  nan_rate.crystal.node_rate[2] = std::numeric_limits<double>::quiet_NaN();
  refused(nan_rate, "node_rate must be empty or hold n_nodes = 6");
  auto short_fine = base;
  short_fine.absorber.fine.pop_back();
  refused(short_fine, "in-stage temporal absorber needs an absorber.fine of n_to = 16");
  // No assembled problem holds either of the next two values: the workspace's checks
  // (`require_crystal_absorbers`) refuse a non-finite `absorber.fine` ("must be finite
  // and not negative") and a collar without `absorber.in_stage` ("a non-zero
  // crystal.node_rate needs absorber.in_stage") before a source is built, so each is
  // set on a hand-built problem.
  // At its size but not finite: the text only the finiteness arm reaches (the size
  // arm prints a count other than n_to).
  auto nan_fine = base;
  nan_fine.absorber.fine[3] = std::numeric_limits<double>::quiet_NaN();
  refused(nan_fine, "in-stage temporal absorber needs an absorber.fine of n_to = 16 "
                    "finite values, got 16");
  auto no_flag = base;
  no_flag.absorber.in_stage = false;
  refused(no_flag,
          "absorber term needs absorber.in_stage: crystal.temporal_in_stage = true");
  // A collar alone without the in-stage flag: its volumes would not be allocated
  // (nor under a split, which holds them) for the term to write.
  std::vector<double> one_node(6, 0.0);
  one_node[4] = 1.0;
  auto collar_only = absorbing_problem(shape, {}, false, one_node);
  collar_only.absorber.in_stage = false;
  refused(collar_only, "absorber term needs absorber.in_stage: "
                       "crystal.temporal_in_stage = false, a non-zero "
                       "crystal.node_rate: yes");
}

// -- the split step (SEP 8 section 6.5) ----------------------------------------------

// A problem with the temporal absorber split after each step, as solprop lowers it:
// the split flag, the rate on the coarse grid and a node rate of zeros. With a non-zero
// `node_rate` the collar is in-stage beside it (`absorber.in_stage`, a fine rate of
// zeros).
native::Problem split_problem(const Shape& shape, const std::vector<double>& coarse,
                              const std::vector<double>& node_rate = {}) {
  auto problem = crystal_problem(shape, Tensor{}, 0.0);
  const auto nodes = shape.n_x * shape.n_y;
  problem.absorber.split_step = true;
  problem.absorber.coarse = coarse;
  problem.crystal.node_rate =
      node_rate.empty() ? std::vector<double>(nodes, 0.0) : node_rate;
  if (std::ranges::any_of(node_rate, [](const double rate) { return rate != 0.0; })) {
    problem.absorber.in_stage = true;
    problem.absorber.fine.assign(shape.n_to, 0.0);
  }
  return problem;
}

// One split of `lab` (row `column * 2 + branch`) over `dz`: written into the volumes
// at `1 / (n_x n_y)`, split, read back.
std::vector<Value> split_of(const native::Problem& problem,
                            const std::vector<Value>& lab, const double dz) {
  native::CrystalSource source(problem);
  source.plan();
  write_absorber(source, problem, lab);
  source.apply_split(dz);
  return read_absorber(source, problem);
}

// solprop's split (`NumpyWorkspace._split`, free branch, before its mask) as direct
// sums in the reference's order and normalisation: `ifft2` with 1/(n_x n_y); per node,
// `irfft` onto n_t samples with 1/n_t (the real parts of the zero and Nyquist bins),
// times exp(-0.5 coarse(t) dz), a raw `rfft`; a raw `fft2`. `at_nodes = false` is the
// stored-column shortcut: the same product on each stored column, no transverse pair.
std::vector<Value> reference_split(const native::Problem& problem,
                                   const std::vector<Value>& lab, const double dz,
                                   const bool at_nodes = true) {
  const auto n_x = problem.spatial.n_x;
  const auto n_y = problem.spatial.n_y;
  const auto nodes = n_x * n_y;
  const auto n_omega = problem.dims.n_omega;
  const auto n_t = problem.dims.n_t;
  const auto& rate = problem.absorber.coarse;
  const auto transverse_phase = [&](const std::size_t c, const std::size_t n,
                                    const double sign) {
    const double turns =
        static_cast<double>(((c % n_x) * (n % n_x)) % n_x) / static_cast<double>(n_x) +
        static_cast<double>(((c / n_x) * (n / n_x)) % n_y) / static_cast<double>(n_y);
    return std::polar(1.0, sign * kTwoPi * turns);
  };
  const auto temporal_phase = [&](const std::size_t q, const std::size_t t,
                                  const double sign) {
    return std::polar(1.0, sign * kTwoPi * static_cast<double>((q * t) % n_t) /
                               static_cast<double>(n_t));
  };
  std::vector<Value> spectrum(2 * nodes * n_omega);
  for (std::size_t j = 0; j < 2; ++j)
    for (std::size_t n = 0; n < nodes; ++n)
      for (std::size_t w = 0; w < n_omega; ++w) {
        Value value{};
        if (at_nodes) {
          for (std::size_t c = 0; c < nodes; ++c)
            value += lab[(2 * c + j) * n_omega + w] * transverse_phase(c, n, 1.0);
          value /= static_cast<double>(nodes);
        } else {
          value = lab[(2 * n + j) * n_omega + w];
        }
        spectrum[(j * nodes + n) * n_omega + w] = value;
      }
  std::vector<Value> split(spectrum.size());
  for (std::size_t j = 0; j < 2; ++j)
    for (std::size_t n = 0; n < nodes; ++n) {
      const auto at = [&](const std::size_t w) {
        return spectrum[(j * nodes + n) * n_omega + w];
      };
      std::vector<double> signal(n_t);
      for (std::size_t t = 0; t < n_t; ++t) {
        double sum = 0.0;
        for (std::size_t w = 0; w < n_omega; ++w) {
          if (w == 0 || 2 * w == n_t)
            sum += at(w).real() * temporal_phase(w, t, 1.0).real();
          else
            sum += 2.0 * (at(w) * temporal_phase(w, t, 1.0)).real();
        }
        signal[t] = std::exp(-0.5 * rate[t] * dz) * (sum / static_cast<double>(n_t));
      }
      for (std::size_t w = 0; w < n_omega; ++w) {
        Value value{};
        for (std::size_t t = 0; t < n_t; ++t)
          value += signal[t] * temporal_phase(w, t, -1.0);
        split[(j * nodes + n) * n_omega + w] = value;
      }
    }
  std::vector<Value> result(lab.size());
  for (std::size_t c = 0; c < nodes; ++c)
    for (std::size_t j = 0; j < 2; ++j)
      for (std::size_t w = 0; w < n_omega; ++w) {
        Value value{};
        if (at_nodes) {
          for (std::size_t n = 0; n < nodes; ++n)
            value +=
                split[(j * nodes + n) * n_omega + w] * transverse_phase(c, n, -1.0);
        } else {
          value = split[(j * nodes + c) * n_omega + w];
        }
        result[(2 * c + j) * n_omega + w] = value;
      }
  return result;
}

// The split's budget, relative to the peak, fixed before any run: 32 eps per level of
// its transforms (n_t and both transverse axes) and gamma(4) for the factor and its
// product (`crystal_rows.split_budget`), plus the direct sums' gamma(2 n_x n_y +
// n_omega + n_t + 40).
double split_bound(const native::Problem& problem) {
  return 32.0 * kEpsilon *
             static_cast<double>(ceil_log2(problem.dims.n_t) +
                                 ceil_log2(problem.spatial.n_x) +
                                 ceil_log2(problem.spatial.n_y)) +
         gamma(4) +
         gamma(2 * problem.dims.n_nodes + problem.dims.n_omega + problem.dims.n_t + 40);
}

// A plane wave with one coarse bin m in each branch and a constant rate r0: the split
// is exp(-0.5 r0 dz) times the input. Derivation: the pack writes A / n_t at bin m,
// the unnormalised complex-to-real transform gives (2 / n_t) Re(A e^{i theta}), the
// factor scales it, and the raw forward transform returns n_t times each exponential's
// coefficient. A pack scale of 1/n_to would give half of it (n_to = 2 n_t), a missing
// half exp(-r0 dz), a dz of one exp(-0.5 r0). Bound, fixed before the run: split_bound.
TEST(Crystal, TheSplitOfOneFrequencyIsTheHandValue) {
  const Shape shape{.n_x = 1, .n_y = 1, .n_t = 32, .n_to = 64, .chunk = 1};
  const std::size_t m = 5;
  const double r0 = 3.5;
  const double dz = 0.2;
  const auto problem = split_problem(shape, std::vector<double>(shape.n_t, r0));
  const auto n_omega = problem.dims.n_omega;
  ASSERT_LT(m, n_omega - 1);
  const Value first = std::polar(2.0, 0.4);
  const Value second = std::polar(0.7, -1.9);
  std::vector<Value> lab(2 * n_omega);
  lab[m] = first;
  lab[n_omega + m] = second;
  const double factor = std::exp(-0.5 * r0 * dz);
  std::vector<Value> expected(lab.size());
  expected[m] = factor * first;
  expected[n_omega + m] = factor * second;
  const auto result = split_of(problem, lab, dz);
  const double scale = peak(expected);
  const double bound = split_bound(problem);
  // Premise: each fault named above moves the result by more than a thousand bounds.
  ASSERT_GT(std::abs(std::exp(-r0 * dz) - factor) * std::abs(first),
            1000.0 * bound * scale);
  ASSERT_GT(std::abs(std::exp(-0.5 * r0) - factor) * std::abs(first),
            1000.0 * bound * scale);
  const double deviation = max_deviation(result, expected);
  EXPECT_LE(deviation, bound * scale);
  std::cout << "[ measured ] split of one frequency: " << deviation / scale
            << " of the peak, bound " << bound << '\n';
}

// The split's product is taken at each node, not at each stored column: on a line of
// 16 nodes with a k-asymmetric input and a time-dependent rate the split is the
// per-node direct sums', and the stored-column shortcut (a column's spectrum completed
// as a real signal pairs +omega at k with -omega at k, not at -k) differs from it by
// more than a thousand bounds, the premise asserted. Bound, fixed before the run:
// split_bound, relative to the peak.
TEST(Crystal, TheSplitActsAtTheNodeNotTheColumn) {
  const Shape shape{.n_x = 16, .n_y = 1, .n_t = 16, .n_to = 32, .chunk = 5};
  const double dz = 0.5;
  const auto problem = split_problem(shape, varying_rate(shape.n_t, 1.3));
  const auto lab = lab_fill(problem);
  const auto n_omega = problem.dims.n_omega;
  // Premise: the input is not symmetric in k (branch 0 of k = +1 and -1 at bin 1).
  ASSERT_NE(lab[(std::size_t{2} * 1) * n_omega + 1],
            lab[(std::size_t{2} * 15) * n_omega + 1]);
  const auto at_nodes = reference_split(problem, lab, dz);
  const auto per_column = reference_split(problem, lab, dz, false);
  const double scale = peak(at_nodes);
  const double bound = split_bound(problem);
  ASSERT_GT(max_deviation(per_column, at_nodes), 1000.0 * bound * scale);
  const auto result = split_of(problem, lab, dz);
  const double deviation = max_deviation(result, at_nodes);
  const double other = max_deviation(result, per_column);
  EXPECT_LE(deviation, bound * scale);
  EXPECT_GT(other, 1000.0 * bound * scale);
  std::cout << "[ measured ] split at the nodes: " << deviation / scale
            << " of the peak, per column " << other / scale << ", bound " << bound
            << '\n';
}

// Chunks of seven against one chunk of every node, on 16 and on 108 nodes, a collar
// in-stage beside the split: the node pass and the collar's term run first in both, so
// that the node rows and the volumes hold their values when the split starts. Bound,
// fixed before the run, relative to the peak: each side's temporal pair, 32 eps per
// level of n_t, twice. The node pass after the split keeps its bits (a source with no
// absorber gives them).
TEST(Crystal, TheSplitWithATailChunkIsTheOneChunkSplit) {
  for (const auto& [n_x, n_y] : {std::pair<std::size_t, std::size_t>{16, 1},
                                 std::pair<std::size_t, std::size_t>{9, 12}}) {
    const std::size_t nodes = n_x * n_y;
    const Shape whole{.n_x = n_x, .n_y = n_y, .n_t = 16, .n_to = 32, .chunk = nodes};
    std::vector<double> node_rate(nodes);
    for (std::size_t n = 0; n < nodes; ++n)
      node_rate[n] = 1.0 + fill(n + 9, 0.9);
    Tensor d{};
    for (std::size_t index = 0; index < d.size(); ++index)
      d[index] = fill(index + 31, 0.8);
    auto problem = split_problem(whole, varying_rate(whole.n_t, 0.6), node_rate);
    problem.crystal.d_lab.assign(d.begin(), d.end());
    problem.crystal.chi3 = 6.0;
    const auto lab = lab_fill(problem);
    const double dz = 0.7;
    // The node pass, the collar's term and then the split; the node pass again.
    const auto run = [&](const native::Problem& chunked) {
      native::CrystalSource source(chunked);
      source.plan();
      const auto view = upload_lab(chunked, lab);
      source.synthesise(view);
      source.evaluate();
      write_absorber(source, chunked, lab);
      source.evaluate_absorber();
      write_absorber(source, chunked, lab);
      source.apply_split(dz);
      const auto after_split = read_absorber(source, chunked);
      source.synthesise(view);
      source.evaluate();
      return std::pair{after_split, read_scratch(source, chunked)};
    };
    const auto [expected, whole_scratch] = run(problem);
    const double scale = peak(expected);
    ASSERT_GT(scale, 0.0);
    const double bound =
        2.0 * 32.0 * kEpsilon * static_cast<double>(ceil_log2(whole.n_t));
    auto chunked = problem;
    chunked.dims.node_chunk = 7;
    ASSERT_NE(nodes % 7, 0U);
    const auto [split, scratch] = run(chunked);
    const double deviation = max_deviation(split, expected);
    EXPECT_LE(deviation, bound * scale) << nodes << " nodes";
    // And the direct sums' split.
    const double direct = max_deviation(split, reference_split(problem, lab, dz));
    EXPECT_LE(direct, split_bound(problem) * scale) << nodes << " nodes";
    const auto keeps_its_bits = [&lab](const std::vector<Value>& after,
                                       native::Problem plain) {
      plain.absorber = {};
      plain.crystal.temporal_in_stage = false;
      plain.crystal.node_rate.clear();
      const auto clean = evaluated(plain, lab);
      ASSERT_EQ(after.size(), clean.size());
      for (std::size_t index = 0; index < clean.size(); ++index) {
        ASSERT_EQ(after[index].real(), clean[index].real()) << index;
        ASSERT_EQ(after[index].imag(), clean[index].imag()) << index;
      }
    };
    keeps_its_bits(whole_scratch, problem);
    keeps_its_bits(scratch, chunked);
    std::cout << "[ measured ] split tail chunk on " << nodes
              << " nodes: " << deviation / scale << " of the peak, direct "
              << direct / scale << ", bound " << bound << '\n';
  }
}

// Two splits of different steps each form their own factor: dz then 3 dz on a line of
// 16 nodes is the reference's split of dz then of 3 dz (which telescope to one of
// 4 dz), and differs by more than a thousand bounds from two splits of dz (a factor
// formed once and kept), the premise asserted. Between the two the volumes are written
// again at 1 / (n_x n_y), as the workspace writes them. Bound, fixed before the run:
// twice split_bound, relative to the peak.
TEST(Crystal, TwoSplitsOfDifferentStepsUseTheirOwnFactor) {
  const Shape shape{.n_x = 16, .n_y = 1, .n_t = 16, .n_to = 32, .chunk = 5};
  const double dz1 = 0.25;
  const double dz2 = 3.0 * dz1;
  const auto problem = split_problem(shape, varying_rate(shape.n_t, 1.1));
  const auto lab = lab_fill(problem);
  const auto expected =
      reference_split(problem, reference_split(problem, lab, dz1), dz2);
  const auto kept = reference_split(problem, reference_split(problem, lab, dz1), dz1);
  const double scale = peak(expected);
  const double bound = 2.0 * split_bound(problem);
  ASSERT_GT(max_deviation(kept, expected), 1000.0 * bound * scale);
  native::CrystalSource source(problem);
  source.plan();
  write_absorber(source, problem, lab);
  source.apply_split(dz1);
  const auto middle = read_absorber(source, problem);
  write_absorber(source, problem, middle);
  source.apply_split(dz2);
  const auto result = read_absorber(source, problem);
  const double deviation = max_deviation(result, expected);
  const double telescoped =
      max_deviation(result, reference_split(problem, lab, dz1 + dz2));
  EXPECT_LE(deviation, bound * scale);
  EXPECT_LE(telescoped, bound * scale);
  std::cout << "[ measured ] two splits: " << deviation / scale << " of the peak, "
            << telescoped / scale << " from one of their sum, bound " << bound << '\n';
}

// A split allocates nothing: one unmeasured split first, as
// AnEvaluationAllocatesNothing, whose note on a device's zero-byte team-scratch events
// applies here too. On 9 x 12 nodes in chunks of seven (a tail chunk).
TEST(Crystal, ASplitAllocatesNothing) {
  const Shape shape{.n_x = 9, .n_y = 12, .n_t = 16, .n_to = 32, .chunk = 7};
  const auto problem = split_problem(shape, varying_rate(shape.n_t, 0.5));
  native::CrystalSource source(problem);
  source.plan();
  write_absorber(source, problem, lab_fill(problem));
  source.apply_split(0.3);
  Kokkos::fence();
  ToolCapture capture;
  {
    const Kokkos::View<double*> probe("test.crystal.probe", 1);
  }
  ASSERT_EQ(allocated.size(), 1U);
  ASSERT_EQ(allocated.front().label, "test.crystal.probe");
  allocated.clear();
  for (const double dz : {0.4, 0.9})
    source.apply_split(dz);
  Kokkos::fence();
  std::size_t holding = 0;
  std::size_t empty = 0;
  for (const auto& [label, bytes] : allocated) {
    if (bytes > 0)
      ++holding;
    else if (label == "Kokkos::CudaSpace::TeamScratchMemory" ||
             label == "Kokkos::HIPSpace::TeamScratchMemory")
      ++empty;
  }
  EXPECT_EQ(holding, 0U) << "allocations of at least one byte:\n" << allocation_list();
  EXPECT_EQ(holding + empty, allocated.size())
      << "zero-byte allocations under another label:\n"
      << allocation_list();
  for (const char* label :
       {"solprop_native.crystal.split_factor", "solprop_native.crystal.split_pack",
        "solprop_native.crystal.split_apply", "solprop_native.crystal.split_crop"})
    EXPECT_TRUE(launched(label)) << label;
  std::cout << "[ measured ] split allocations in two splits: " << allocated.size()
            << " (" << empty << " zero-byte team scratch)\n";
}

// The split fills the whole coarse spectrum from the stored bins: a problem whose
// n_omega is not n_t / 2 + 1, or whose n_t is odd, is refused by name, and so is a
// coarse rate the constructor could not read and split rows too large to allocate. A
// hand-built problem: an assembled one holds a field grid's n_omega = n_t / 2 + 1 and
// a coarse rate of n_t values (the workspace's checks), and its field map and tables
// at their extents, which no allocation of the rows' size could hold.
TEST(Crystal, ASplitOnACroppedCoarseSpectrumIsRefusedByName) {
  const Shape shape{.n_x = 3, .n_y = 2, .n_t = 16, .n_to = 32, .chunk = 4};
  const auto base = split_problem(shape, varying_rate(shape.n_t, 1.0));
  EXPECT_NO_THROW(native::require_crystal_source(base));
  const auto refused = [](const native::Problem& problem, const std::string& name) {
    try {
      native::require_crystal_source(problem);
    } catch (const std::invalid_argument& error) {
      EXPECT_NE(std::string(error.what()).find(name), std::string::npos)
          << error.what();
      return;
    }
    ADD_FAILURE() << "no refusal naming " << name;
  };
  auto cropped = base;
  cropped.dims.n_omega = shape.n_t / 2;
  refused(cropped, "split step needs an even n_t and n_omega = n_t / 2 + 1, got "
                   "n_t = 16 and n_omega = 8");
  // Without the split the same extents fail later, at the crop, not at that rule.
  auto plain = cropped;
  plain.absorber = {};
  refused(plain, "crop_index");
  auto odd = base;
  odd.dims.n_t = shape.n_t + 1;
  odd.absorber.coarse.push_back(1.0);
  ASSERT_EQ(odd.dims.n_omega, odd.dims.n_t / 2 + 1);
  refused(odd, "split step needs an even n_t and n_omega = n_t / 2 + 1, got "
               "n_t = 17 and n_omega = 9");
  auto short_rate = base;
  short_rate.absorber.coarse.pop_back();
  refused(short_rate, "split step needs an absorber.coarse of n_t = 16 finite values, "
                      "got 15");
  auto nan_rate = base;
  nan_rate.absorber.coarse[3] = std::numeric_limits<double>::quiet_NaN();
  refused(nan_rate, "split step needs an absorber.coarse of n_t = 16 finite values, "
                    "got 16");
  EXPECT_THROW(native::CrystalSource{cropped}, std::invalid_argument);
  // 2^60 nodes in one chunk: the split's rows, 2 * 2^60 * 5 complex values, overflow
  // a size_t of bytes, checked before the absorber volumes'.
  auto huge = split_problem(Shape{.n_x = 3, .n_y = 2, .n_t = 8, .n_to = 16, .chunk = 4},
                            varying_rate(8, 1.0));
  huge.spatial.n_x = std::size_t{1} << 30U;
  huge.spatial.n_y = std::size_t{1} << 30U;
  const std::size_t nodes = std::size_t{1} << 60U;
  huge.dims.n_modes = nodes;
  huge.dims.n_nodes = nodes;
  huge.dims.node_chunk = nodes;
  try {
    native::require_crystal_source(huge);
    ADD_FAILURE() << "no refusal of the split rows";
  } catch (const std::length_error& error) {
    EXPECT_NE(std::string(error.what()).find("crystal split rows"), std::string::npos)
        << error.what();
  }
}

// The scratch's bytes are refused by name from the extents alone: a field map of
// 6 n_nodes n_omega doubles that a vector can hold leaves the scratch's padded volumes
// inside a size_t, so the rule is checked before the tables are read. No assembled
// problem can reach it (the workspace's checks need the field map at its extent
// first): the extents are set on a hand-built problem.
TEST(Crystal, AScratchTooLargeIsRefusedByName) {
  const Shape shape{.n_x = 3, .n_y = 2, .n_t = 8, .n_to = 16, .chunk = 4};
  auto huge = crystal_problem(shape, Tensor{}, 0.0);
  // 2^57 nodes and five bins: a padded volume of 5 * 2^57 + 4 values.
  huge.spatial.n_x = std::size_t{1} << 31U;
  huge.spatial.n_y = std::size_t{1} << 26U;
  const std::size_t nodes = std::size_t{1} << 57U;
  huge.dims.n_modes = nodes;
  huge.dims.n_nodes = nodes;
  const auto volume = nodes * huge.dims.n_omega;
  const auto limit = std::numeric_limits<std::size_t>::max();
  // Premises: the three padded volumes overflow a size_t of bytes, and their field
  // map could not be held, so behind its check the rule could not fire.
  ASSERT_EQ(huge.dims.n_omega, 5U);
  ASSERT_GT(volume + 4, limit / (3 * sizeof(Complex)));
  ASSERT_GT(volume, std::vector<double>().max_size() / 6);
  try {
    native::require_crystal_source(huge);
    ADD_FAILURE() << "no refusal of the scratch";
  } catch (const std::length_error& error) {
    EXPECT_NE(std::string(error.what()).find("crystal scratch"), std::string::npos)
        << error.what();
  }
  EXPECT_THROW(native::CrystalSource{huge}, std::length_error);
}

// Every View the source allocates at construction is in a ledger row, at the bytes of
// each row's own formula, by absorber configuration; planning adds no row. On a host
// build planning allocates no View: the FFTW plans' memory is the process heap's,
// which the workspace counts as its plans' heap growth. On a device the row plans'
// work rows (`RealRowPlan`) and the transverse work area are allocated in `plan`,
// counted as the workspace's plans' device growth: listed, not asserted. A device's
// host mirrors of the uploaded tables (`_mirror`) are freed at construction.
TEST(Crystal, TheLedgerRowsAreEveryViewTheSourceAllocates) {
  const Shape grid{.n_x = 9, .n_y = 12, .n_t = 16, .n_to = 32, .chunk = 7};
  const Shape plane{.n_t = 16, .n_to = 32, .chunk = 1};
  const auto fine = varying_rate(grid.n_to, 1.0);
  const auto coarse = varying_rate(grid.n_t, 1.0);
  std::vector<double> node_rate(108, 0.0);
  node_rate[17] = 2.0;
  struct Case {
    const char* name;
    native::Problem problem;
    bool collar, temporal, split;
  };
  const auto make = [](const char* label, native::Problem built, const bool collared,
                       const bool timed, const bool after_step) {
    return Case{.name = label,
                .problem = std::move(built),
                .collar = collared,
                .temporal = timed,
                .split = after_step};
  };
  const std::array cases{
      make("plain", crystal_problem(grid, Tensor{}, 0.0), false, false, false),
      make("temporal in-stage", absorbing_problem(grid, fine, true, {}), false, true,
           false),
      make("collar", absorbing_problem(grid, {}, false, node_rate), true, false, false),
      make("collar + temporal in-stage", absorbing_problem(grid, fine, true, node_rate),
           true, true, false),
      make("split", split_problem(grid, coarse), false, false, true),
      make("collar + split", split_problem(grid, coarse, node_rate), true, false, true),
      make("plane wave temporal in-stage",
           absorbing_problem(plane, varying_rate(plane.n_to, 1.0), true, {0.0}), false,
           true, false),
      make("plane wave split", split_problem(plane, varying_rate(plane.n_t, 1.0)),
           false, false, true),
  };
  for (const auto& [name, problem, collar, temporal, split] : cases) {
    SCOPED_TRACE(name);
    const auto nodes = problem.dims.n_nodes;
    const auto chunk = problem.dims.node_chunk;
    const auto n_t = problem.dims.n_t;
    const auto n_to = problem.dims.n_to;
    const auto n_omega = problem.dims.n_omega;
    // Premise: a short last chunk off the plane wave.
    if (nodes > 1) {
      ASSERT_NE(nodes % chunk, 0U);
    }
    const auto stride = (nodes * n_omega + 3) / 4 * 4;
    const auto gaps = n_to / 2 + 1 - n_omega;
    std::map<std::string, std::size_t> expected{
        {"crystal_scratch", 3 * stride * 16},
        {"crystal_node_buffers", 3 * chunk * ((n_to / 2 + 1) * 16 + n_to * 8)},
        {"crystal_tables",
         8 * (problem.crystal.field_map.size() + n_to + n_omega + gaps +
              (temporal ? n_to : 0) + (collar ? nodes : 0) + (split ? 2 * n_t : 0))},
        {"crystal_absorber", collar || temporal || split ? 2 * stride * 16 : 0},
        {"crystal_split_rows", split ? 2 * chunk * ((n_t / 2 + 1) * 16 + n_t * 8) : 0},
    };
    std::size_t constructed = 0;
    std::map<std::string, std::size_t> ledger;
    {
      ToolCapture capture;
      native::CrystalSource source(problem);
      Kokkos::fence();
      // Under the host's node blocks the node rows are each thread's block's instead.
      expected["crystal_node_buffers"] =
          node_buffer_bytes(source, problem.dims.n_nodes, chunk, n_to);
      // The source's own Views; an execution-space instance's thread scratch
      // (`Kokkos::OpenMP::scratch_mem`) is the runtime's, sized for its launches.
      for (const auto& [label, bytes] : allocated)
        if (label.starts_with("solprop_native.") && !label.ends_with("_mirror"))
          constructed += bytes;
      const auto listed = allocation_list();
      ledger = source.memory_ledger();
      EXPECT_EQ(ledger, expected);
      std::size_t total = 0;
      for (const auto& [row, bytes] : ledger)
        total += bytes;
      EXPECT_EQ(constructed, total) << listed;
      allocated.clear();
      source.plan();
      Kokkos::fence();
      // Every View planning allocates but a thread scratch of the runtime's.
      std::size_t planned = 0;
      for (const auto& [label, bytes] : allocated)
        if (label != "Kokkos::OpenMP::scratch_mem")
          planned += bytes;
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
      std::cout << "[ measured ] " << name << ": plan-time device Views " << planned
                << " B\n"
                << allocation_list();
#else
      EXPECT_EQ(planned, 0U) << allocation_list();
#endif
      EXPECT_EQ(source.memory_ledger(), ledger);
    }
  }
}

// -- dead planes: the bins no column admits ------------------------------------------

// The masks the dead-plane tests run, on 9 coarse bins: every sample, one interval of
// bins, bins with gaps between and around them (a column-dependent pattern, so that
// some live bins are admitted by a few columns only), and one bin.
enum class Mask : std::uint8_t { full, interval, gaps, single };

bool kept_by(const Mask mask, const std::size_t column, const std::size_t bin) {
  switch (mask) {
  case Mask::full:
    return true;
  case Mask::interval:
    return bin >= 3 && bin <= 6;
  case Mask::gaps:
    return bin == 2 || (bin == 3 && column % 2 == 0) || bin == 6 ||
           (bin == 7 && column % 3 == 1);
  case Mask::single:
    return bin == 4;
  }
  return false;
}

// The live bins each mask implies on 9 bins.
native::CrystalBins expected_live(const Mask mask) {
  switch (mask) {
  case Mask::full:
    return {.first = 0, .count = 9};
  case Mask::interval:
    return {.first = 3, .count = 4};
  case Mask::gaps:
    return {.first = 2, .count = 6};
  case Mask::single:
    return {.first = 4, .count = 1};
  }
  return {};
}

constexpr std::array kMasks{Mask::full, Mask::interval, Mask::gaps, Mask::single};

// `problem` with the sample mask `mask` and its field map zeroed off it, as solprop's
// tables hold it.
native::Problem masked(native::Problem problem, const Mask mask) {
  const auto columns = problem.dims.n_modes;
  const auto n_omega = problem.dims.n_omega;
  problem.crystal.admitted.assign(columns * n_omega, 0U);
  for (std::size_t c = 0; c < columns; ++c)
    for (std::size_t w = 0; w < n_omega; ++w) {
      const bool kept = kept_by(mask, c, w);
      problem.crystal.admitted[c * n_omega + w] = kept ? 1U : 0U;
      if (!kept)
        for (std::size_t k = 0; k < kComponents; ++k)
          for (std::size_t j = 0; j < 2; ++j)
            problem.crystal.field_map[map_index(problem, c, k, j, w)] = 0.0;
    }
  return problem;
}

// The same problem with no sample mask: every plane live, the source of today.
native::Problem unmasked(native::Problem problem) {
  problem.crystal.admitted.clear();
  return problem;
}

// A state zero off the mask, as every committed state is (the stage and the finish
// mask it).
std::vector<Value> lab_on_mask(const native::Problem& problem) {
  auto lab = lab_fill(problem);
  const auto n_omega = problem.dims.n_omega;
  for (std::size_t c = 0; c < problem.dims.n_modes; ++c)
    for (std::size_t j = 0; j < 2; ++j)
      for (std::size_t w = 0; w < n_omega; ++w)
        if (problem.crystal.admitted[c * n_omega + w] == 0U)
          lab[(2 * c + j) * n_omega + w] = Value{};
  return lab;
}

// The largest deviation over the bins `bins` of two results laid out
// [row][bin] with `n_omega` bins a row.
double deviation_on(const std::vector<Value>& left, const std::vector<Value>& right,
                    const std::size_t n_omega, const native::CrystalBins bins) {
  EXPECT_EQ(left.size(), right.size());
  double result = 0.0;
  for (std::size_t index = 0; index < left.size(); ++index) {
    const auto w = index % n_omega;
    if (w < bins.first || w >= bins.first + bins.count)
      continue;
    const double deviation = std::abs(left[index] - right[index]);
    EXPECT_TRUE(std::isfinite(deviation)) << "element " << index;
    result = std::max(result, deviation);
  }
  return result;
}

// The live bins are the smallest run holding every admitted bin; an empty mask, or one
// that admits nothing, leaves every bin live.
TEST(Crystal, TheLiveBinsAreTheRunOfAdmittedBins) {
  const Shape shape{.n_x = 3, .n_y = 4, .n_t = 16, .n_to = 32, .chunk = 5};
  const auto base = crystal_problem(shape, Tensor{}, 0.0);
  ASSERT_EQ(base.dims.n_omega, 9U);
  for (const auto mask : kMasks) {
    const native::CrystalSource source(masked(base, mask));
    EXPECT_EQ(source.live_bins().first, expected_live(mask).first);
    EXPECT_EQ(source.live_bins().count, expected_live(mask).count);
  }
  const native::CrystalSource plain(base);
  EXPECT_EQ(plain.live_bins().first, 0U);
  EXPECT_EQ(plain.live_bins().count, 9U);
  auto none = base;
  none.crystal.admitted.assign(base.dims.n_modes * base.dims.n_omega, 0U);
  const native::CrystalSource nothing(none);
  EXPECT_EQ(nothing.live_bins().count, 9U);
}

// The node pass with dead planes against the pass with every plane live and against
// the direct host pass, at every live bin of every column (the finish reads admitted
// samples, all among them). The two passes differ in the transverse plans' batch and
// the pack's and crop's extent only, so each lies within the grid test's budget,
// fixed before the run, relative to the peak. The dead planes keep the synthesised
// input, zero.
TEST(Crystal, DeadPlanesChangeNoLiveBinOfTheNodePass) {
  Tensor d{};
  for (std::size_t index = 0; index < d.size(); ++index)
    d[index] = fill(index + 31, 0.8);
  const Shape shape{.n_x = 3, .n_y = 4, .n_t = 16, .n_to = 32, .chunk = 5};
  for (const auto mask : kMasks) {
    const auto problem = masked(crystal_problem(shape, d, 6.0), mask);
    const auto live = expected_live(mask);
    const auto lab = lab_fill(problem);
    const auto reference = reference_polarisation(problem, lab);
    const auto everything = evaluated(unmasked(problem), lab);
    const auto result = evaluated(problem, lab);
    const double scale = peak(reference);
    ASSERT_GT(scale, 0.0);
    const double budget =
        3.0 *
        (evaluation_bound(shape.n_to, shape.n_x, shape.n_y) +
         gamma(2 * problem.dims.n_nodes + problem.dims.n_omega + shape.n_to + 40));
    const auto n_omega = problem.dims.n_omega;
    EXPECT_LE(deviation_on(result, reference, n_omega, live), budget * scale)
        << "mask " << static_cast<int>(mask);
    EXPECT_LE(deviation_on(result, everything, n_omega, live), budget * scale)
        << "mask " << static_cast<int>(mask);
    for (std::size_t index = 0; index < result.size(); ++index) {
      const auto w = index % n_omega;
      if (w < live.first || w >= live.first + live.count) {
        EXPECT_EQ(result[index], Value{}) << "mask " << static_cast<int>(mask);
      }
    }
  }
}

// The in-stage absorbers' term (collar and temporal rate together, and each channel)
// with dead planes, on a state zero off the mask, against the term with every plane
// live at every live bin: the same transforms but for the transverse batch. Bound:
// the absorber budget, relative to the peak, as for the term against the direct sums.
TEST(Crystal, DeadPlanesChangeNoLiveBinOfTheAbsorberTerm) {
  const Shape shape{.n_x = 3, .n_y = 4, .n_t = 16, .n_to = 32, .chunk = 5};
  std::vector<double> node_rate(shape.n_x * shape.n_y);
  for (std::size_t n = 0; n < node_rate.size(); ++n)
    node_rate[n] = 0.4 + 0.1 * static_cast<double>(n % 5);
  const auto fine = varying_rate(shape.n_to, 1.1);
  for (const bool temporal : {true, false})
    for (const auto mask : kMasks) {
      const auto problem =
          masked(absorbing_problem(shape, fine, temporal, node_rate), mask);
      const auto lab = lab_on_mask(problem);
      const auto everything = absorber_term(unmasked(problem), lab);
      const auto result = absorber_term(problem, lab);
      const auto reference = reference_absorber(problem, lab);
      const double scale = peak(reference);
      ASSERT_GT(scale, 0.0);
      const double bound = absorber_bound(problem);
      const auto live = expected_live(mask);
      EXPECT_LE(deviation_on(result, everything, problem.dims.n_omega, live),
                bound * scale)
          << "mask " << static_cast<int>(mask) << " temporal " << temporal;
      EXPECT_LE(deviation_on(result, reference, problem.dims.n_omega, live),
                bound * scale)
          << "mask " << static_cast<int>(mask) << " temporal " << temporal;
    }
}

// The split with dead planes, on a state zero off the mask: with `off_mask` (the
// default, as the absorbed-energy account's off-mask energy reads every bin) every
// sample is the split with every plane live; without it every live bin is. Bound:
// split_bound, relative to the peak, as for the split against the direct sums.
TEST(Crystal, DeadPlanesChangeNoBinTheSplitsReadersRead) {
  const Shape shape{.n_x = 3, .n_y = 4, .n_t = 16, .n_to = 32, .chunk = 5};
  const double dz = 0.7;
  for (const auto mask : kMasks) {
    const auto problem =
        masked(split_problem(shape, varying_rate(shape.n_t, 1.3)), mask);
    const auto lab = lab_on_mask(problem);
    const auto reference = reference_split(problem, lab, dz);
    const auto everything = split_of(unmasked(problem), lab, dz);
    const double scale = peak(reference);
    ASSERT_GT(scale, 0.0);
    const double bound = split_bound(problem);
    const auto n_omega = problem.dims.n_omega;
    const native::CrystalBins all{.first = 0, .count = n_omega};
    const auto whole = split_of(problem, lab, dz);
    EXPECT_LE(deviation_on(whole, everything, n_omega, all), bound * scale)
        << "mask " << static_cast<int>(mask);
    EXPECT_LE(deviation_on(whole, reference, n_omega, all), bound * scale)
        << "mask " << static_cast<int>(mask);
    native::CrystalSource source(problem);
    source.plan();
    write_absorber(source, problem, lab);
    source.apply_split(dz, false);
    const auto on_mask = read_absorber(source, problem);
    EXPECT_LE(deviation_on(on_mask, everything, n_omega, expected_live(mask)),
              bound * scale)
        << "mask " << static_cast<int>(mask);
  }
}

// A field map that is not zero at a bin no column admits is refused by name: the pass
// would skip a plane whose input is not zero. A mask of the wrong size is refused.
TEST(Crystal, AFieldMapOnADeadPlaneIsRefusedByName) {
  const Shape shape{.n_x = 3, .n_y = 4, .n_t = 16, .n_to = 32, .chunk = 5};
  auto problem = masked(crystal_problem(shape, Tensor{}, 0.0), Mask::interval);
  EXPECT_NO_THROW(native::require_crystal_source(problem));
  auto stray = problem;
  stray.crystal.field_map[map_index(stray, 5, 1, 0, 8)] = 0.25;
  try {
    native::require_crystal_source(stray);
    ADD_FAILURE() << "a field map on a dead plane was accepted";
  } catch (const std::invalid_argument& error) {
    EXPECT_NE(std::string(error.what())
                  .find("field_map must be exactly zero at a bin no column admits"),
              std::string::npos)
        << error.what();
  }
  auto short_mask = problem;
  short_mask.crystal.admitted.pop_back();
  EXPECT_THROW(native::require_crystal_source(short_mask), std::invalid_argument);
}

// -- the host's node blocks ------------------------------------------------------

// The block rule (`crystal_node_blocks`): the most nodes whose rows fill half the
// cache, at least 4, at most a thread's share; a thread's buffers for each block up to
// the thread count; fused where every thread's block fits in the chunk.
TEST(CrystalBlocks, TheRuleFillsHalfTheCacheWithinItsClamps) {
  const std::size_t n_to = 2048;
  const auto node = native::crystal_node_bytes(n_to);
  EXPECT_EQ(node, 3 * (1025 * 16 + 2048 * 8));
  const auto roomy = 1000 * node;
  // Ten nodes' rows in half the cache.
  auto blocks = native::crystal_node_blocks(4096, n_to, 4096, 8, 20 * node + 1);
  EXPECT_EQ(blocks.block, 10U);
  EXPECT_EQ(blocks.buffers, 8U);
  EXPECT_TRUE(blocks.fused);
  // A cache too small for four nodes still takes four.
  blocks = native::crystal_node_blocks(4096, n_to, 4096, 8, node);
  EXPECT_EQ(blocks.block, 4U);
  EXPECT_TRUE(blocks.fused);
  // Every thread a block: ceil(100 / 32) = 4 leaves 25 blocks for 32 threads, so
  // floor(100 / 32) = 3, 34 blocks.
  blocks = native::crystal_node_blocks(100, n_to, 100, 32, roomy);
  EXPECT_EQ(blocks.block, 3U);
  EXPECT_EQ(blocks.buffers, 32U);
  EXPECT_TRUE(blocks.fused);
  // The whole problem in one chunk: 16 nodes on 6 threads take blocks of
  // ceil(16 / 6) = 3, whose 18 nodes exceed the chunk, so blocks of 2 (8 blocks, 12
  // nodes held), still fused.
  blocks = native::crystal_node_blocks(16, n_to, 16, 6, roomy);
  EXPECT_EQ(blocks.block, 2U);
  EXPECT_EQ(blocks.buffers, 6U);
  EXPECT_TRUE(blocks.fused);
  // A chunk below every thread's cache block shrinks the block to fit it: 79 nodes
  // on 8 threads, blocks of 9.
  blocks = native::crystal_node_blocks(4096, n_to, 79, 8, 20 * node + 1);
  EXPECT_EQ(blocks.block, 9U);
  EXPECT_LE(blocks.buffers * blocks.block, 79U);
  EXPECT_TRUE(blocks.fused);
  // A chunk smaller than the threads takes the chunked pass.
  blocks = native::crystal_node_blocks(4096, n_to, 7, 8, roomy);
  EXPECT_FALSE(blocks.fused);
  // Fewer nodes than threads take the chunked pass, whose threaded transforms use
  // every thread: 6 nodes on 16, and a plane wave's one node on 4.
  blocks = native::crystal_node_blocks(6, n_to, 6, 16, roomy);
  EXPECT_FALSE(blocks.fused);
  EXPECT_EQ(blocks.block, 1U);
  blocks = native::crystal_node_blocks(1, n_to, 1, 4, roomy);
  EXPECT_FALSE(blocks.fused);
  // As many nodes as threads: a node a block; one thread: one block of the problem.
  blocks = native::crystal_node_blocks(8, n_to, 8, 8, roomy);
  EXPECT_TRUE(blocks.fused);
  EXPECT_EQ(blocks.block, 1U);
  blocks = native::crystal_node_blocks(1, n_to, 1, 1, roomy);
  EXPECT_TRUE(blocks.fused);
  EXPECT_EQ(blocks.buffers, 1U);
}

// A forced chunk smaller than the threads takes the chunked pass at that chunk, one
// smaller than every thread's cache block shrinks the block; the test hooks force a
// mode, a block, a cache and a width.
TEST(CrystalBlocks, TheSourceTakesTheRulesChoice) {
  SKIP_ON_DEVICE();
  const Shape shape{.n_x = 9, .n_y = 12, .n_t = 16, .n_to = 32, .chunk = 7};
  const auto problem = crystal_problem(shape, Tensor{}, 0.0);
  const native::CrystalSource small(problem, {.threads = 8});
  EXPECT_FALSE(small.node_blocks().fused);
  EXPECT_GT(small.node_time().size(), 0U);
  const native::CrystalSource shrunk(problem, {.threads = 2});
  EXPECT_TRUE(shrunk.node_blocks().fused);
  EXPECT_EQ(shrunk.node_blocks().block, 3U);
  EXPECT_EQ(shrunk.node_blocks().buffers, 2U);
  auto whole = problem;
  whole.dims.node_chunk = 108;
  const native::CrystalSource blocks(
      whole, {.l2_bytes = std::size_t{2} * 10 * 1584, .threads = 2});
  EXPECT_TRUE(blocks.node_blocks().fused);
  EXPECT_EQ(blocks.node_blocks().block, 10U);
  EXPECT_EQ(blocks.node_blocks().buffers, 2U);
  EXPECT_EQ(blocks.node_time().size(), 0U);
  const native::CrystalSource chunked(
      whole, {.mode = native::CrystalHostPass::Mode::chunked, .threads = 2});
  EXPECT_FALSE(chunked.node_blocks().fused);
  native::CrystalSource forced(
      problem,
      {.mode = native::CrystalHostPass::Mode::fused, .block = 5, .threads = 3});
  EXPECT_TRUE(forced.node_blocks().fused);
  EXPECT_EQ(forced.node_blocks().block, 5U);
  EXPECT_EQ(forced.node_blocks().buffers, 3U);
  // The chunked stages have no rows under node blocks.
  forced.plan();
  EXPECT_THROW(forced.pack(0, 5), std::logic_error);
  EXPECT_THROW(forced.contract(5), std::logic_error);
}

// The driver's count is the rule's at the source's own width and this core's cache.
TEST(CrystalBlocks, TheSourceTakesTheLoweredBlocks) {
  SKIP_ON_DEVICE();
  for (const std::size_t chunk :
       {std::size_t{1}, std::size_t{7}, std::size_t{40}, std::size_t{108}}) {
    const Shape shape{.n_x = 9, .n_y = 12, .n_t = 16, .n_to = 32, .chunk = chunk};
    auto problem = crystal_problem(shape, Tensor{}, 0.0);
    const auto decided = native::crystal_host_blocks(108, 32, chunk);
    problem.crystal.host_block = decided.block;
    problem.crystal.host_buffers = decided.buffers;
    const native::CrystalSource source(problem);
    const auto blocks = source.node_blocks();
    EXPECT_EQ(blocks.fused, decided.fused) << chunk;
    EXPECT_EQ(blocks.block, decided.block) << chunk;
    EXPECT_EQ(blocks.buffers, decided.buffers) << chunk;
    EXPECT_LE(blocks.buffers * blocks.block, chunk);
  }
  // Exactly the lowered blocks, whatever the rule would choose here: 3 buffers of
  // 2 nodes, held on whatever width the response instance has.
  const Shape shape{.n_x = 9, .n_y = 12, .n_t = 16, .n_to = 32, .chunk = 7};
  auto problem = crystal_problem(shape, Tensor{}, 0.0);
  problem.crystal.host_block = 2;
  problem.crystal.host_buffers = 3;
  const native::CrystalSource given(problem);
  EXPECT_TRUE(given.node_blocks().fused);
  EXPECT_EQ(given.node_blocks().block, 2U);
  EXPECT_EQ(given.node_blocks().buffers, 3U);
  // Without lowered blocks, the chunked pass.
  problem.crystal.host_block = 0;
  problem.crystal.host_buffers = 0;
  EXPECT_FALSE(native::CrystalSource(problem).node_blocks().fused);
}

// Lowered blocks that are half given, or exceed the nodes, the blocks or the chunk,
// are refused by name.
TEST(CrystalBlocks, LoweredBlocksOutsideTheChunkAreRefused) {
  const Shape shape{.n_x = 9, .n_y = 12, .n_t = 16, .n_to = 32, .chunk = 7};
  for (const auto& [block, buffers] : std::vector<std::pair<std::size_t, std::size_t>>{
           {2, 0}, {0, 2}, {109, 1}, {2, 4}, {54, 3}}) {
    auto problem = crystal_problem(shape, Tensor{}, 0.0);
    if (block == 54)
      problem.dims.node_chunk = 108;
    problem.crystal.host_block = block;
    problem.crystal.host_buffers = buffers;
    EXPECT_THROW(
        {
          try {
            const native::CrystalSource source(problem);
          } catch (const std::exception& error) {
            EXPECT_NE(std::string(error.what()).find("host_block"), std::string::npos);
            throw;
          }
        },
        std::exception)
        << block << " " << buffers;
  }
}

// A case of the node blocks against the chunked pass: its problem and the host pass.
struct BlockCase {
  const char* name;
  native::Problem problem;
  native::CrystalHostPass pass;
};

std::vector<BlockCase> block_cases() {
  Tensor d{};
  for (std::size_t index = 0; index < d.size(); ++index)
    d[index] = fill(index + 31, 0.8);
  const auto fused = native::CrystalHostPass::Mode::fused;
  std::vector<BlockCase> cases;
  // 108 nodes in blocks of 5 on three threads: a short last block of 3.
  cases.push_back(
      {.name = "tail block",
       .problem = crystal_problem(
           {.n_x = 9, .n_y = 12, .n_t = 16, .n_to = 32, .chunk = 7}, d, 6.0),
       .pass = {.mode = fused, .block = 5, .threads = 3}});
  // 6 nodes on 16 threads: one node a block, six buffers.
  cases.push_back({.name = "threads > nodes",
                   .problem = crystal_problem(
                       {.n_x = 3, .n_y = 2, .n_t = 16, .n_to = 64, .chunk = 6}, d, 6.0),
                   .pass = {.mode = fused, .threads = 16}});
  // A cache too small for one node: the lower clamp of 4 nodes, 27 blocks on 2 threads.
  cases.push_back(
      {.name = "lower clamp",
       .problem = crystal_problem(
           {.n_x = 9, .n_y = 12, .n_t = 16, .n_to = 32, .chunk = 108}, d, 6.0),
       .pass = {.mode = fused, .l2_bytes = 64, .threads = 2}});
  // n_to = 40 and n_t = 20, neither a power of two, 13 nodes in blocks of 4.
  cases.push_back(
      {.name = "n_to of 40",
       .problem = crystal_problem(
           {.n_x = 13, .n_y = 1, .n_t = 20, .n_to = 40, .chunk = 13}, d, 6.0),
       .pass = {.mode = fused, .l2_bytes = 64, .threads = 2}});
  // Dead coarse bins below, inside and above the live run, and the fine gaps past it.
  cases.push_back(
      {.name = "dead planes and gaps",
       .problem =
           masked(crystal_problem(
                      {.n_x = 5, .n_y = 3, .n_t = 16, .n_to = 32, .chunk = 15}, d, 6.0),
                  Mask::gaps),
       .pass = {.mode = fused, .block = 4, .threads = 2}});
  return cases;
}

// The node pass in node blocks against the chunked pass of the same problem, sample by
// sample: only the temporal transforms' batching and plans differ. Bound, fixed before
// the run, relative to the peak: AnyNodeChunkAgreesWithOneChunk's, each side's temporal
// pair, 32 eps per level of n_to, its field's error grown at most threefold through the
// cubic and the forward transform's added, twice.
TEST(CrystalBlocks, TheNodePassInBlocksIsTheChunkedPass) {
  SKIP_ON_DEVICE();
  for (auto& [name, problem, pass] : block_cases()) {
    SCOPED_TRACE(name);
    const auto lab =
        problem.crystal.admitted.empty() ? lab_fill(problem) : lab_on_mask(problem);
    const auto run = [&](const native::CrystalHostPass& host) {
      native::CrystalSource source(problem, host);
      source.plan();
      if (host.mode == native::CrystalHostPass::Mode::fused) {
        EXPECT_TRUE(source.node_blocks().fused);
      } else {
        EXPECT_FALSE(source.node_blocks().fused);
      }
      const auto view = upload_lab(problem, lab);
      source.synthesise(view);
      source.evaluate();
      return read_scratch(source, problem);
    };
    const auto expected = run({.mode = native::CrystalHostPass::Mode::chunked});
    const auto result = run(pass);
    const double scale = peak(expected);
    ASSERT_GT(scale, 0.0);
    const double budget =
        2.0 * 4.0 * 32.0 * kEpsilon * static_cast<double>(ceil_log2(problem.dims.n_to));
    const double deviation = max_deviation(result, expected);
    EXPECT_LE(deviation, budget * scale);
    std::cout << "[ measured ] blocks, " << name << ": " << deviation / scale
              << " of the peak, bound " << budget << '\n';
  }
}

// The absorbers' term (the temporal absorber and the collar) and the split in node
// blocks against the chunked pass, on the tail-block case and the dead planes. Bounds,
// fixed before the run, relative to the peak: TheAbsorberTermWithATailChunkIsTheOne-
// ChunkTerm's, each side's temporal pair, 32 eps per level of n_to, twice; the split,
// which keeps its own chunked rows under node blocks, split_bound.
TEST(CrystalBlocks, TheAbsorberTermAndTheSplitInBlocksAreTheChunkedOnes) {
  SKIP_ON_DEVICE();
  for (auto& [name, base, pass] : block_cases()) {
    SCOPED_TRACE(name);
    const auto nodes = base.dims.n_nodes;
    std::vector<double> node_rate(nodes);
    for (std::size_t n = 0; n < nodes; ++n)
      node_rate[n] = 1.0 + fill(n + 9, 0.9);
    auto problem = base;
    problem.absorber.in_stage = true;
    problem.absorber.fine = varying_rate(problem.dims.n_to, 0.6);
    problem.crystal.temporal_in_stage = true;
    problem.crystal.node_rate = node_rate;
    const auto lab =
        problem.crystal.admitted.empty() ? lab_fill(problem) : lab_on_mask(problem);
    const auto term = [&](const native::CrystalHostPass& host) {
      native::CrystalSource source(problem, host);
      source.plan();
      write_absorber(source, problem, lab);
      source.evaluate_absorber();
      return read_absorber(source, problem);
    };
    const auto expected = term({.mode = native::CrystalHostPass::Mode::chunked});
    const auto result = term(pass);
    const double scale = peak(expected);
    ASSERT_GT(scale, 0.0);
    const double bound =
        2.0 * 32.0 * kEpsilon * static_cast<double>(ceil_log2(problem.dims.n_to));
    const double deviation = max_deviation(result, expected);
    EXPECT_LE(deviation, bound * scale);
    std::cout << "[ measured ] blocks, absorber, " << name << ": " << deviation / scale
              << " of the peak, bound " << bound << '\n';
    // The split, on an even n_t with every coarse bin stored.
    if (base.dims.n_omega != base.dims.n_t / 2 + 1)
      continue;
    auto split = base;
    split.absorber.split_step = true;
    split.absorber.coarse = varying_rate(split.dims.n_t, 0.8);
    split.crystal.node_rate.assign(nodes, 0.0);
    const auto split_lab =
        split.crystal.admitted.empty() ? lab_fill(split) : lab_on_mask(split);
    const auto applied = [&](const native::CrystalHostPass& host) {
      native::CrystalSource source(split, host);
      source.plan();
      write_absorber(source, split, split_lab);
      source.apply_split(0.3);
      return read_absorber(source, split);
    };
    const auto split_expected =
        applied({.mode = native::CrystalHostPass::Mode::chunked});
    const auto split_result = applied(pass);
    const double split_scale = peak(split_expected);
    ASSERT_GT(split_scale, 0.0);
    const double split_deviation = max_deviation(split_result, split_expected);
    EXPECT_LE(split_deviation, split_bound(split) * split_scale);
  }
}

// The node pass, the absorbers' term and the node pass again on one source's blocks
// against the same sequence chunked: each pass resets the shared block counter, so the
// third pass runs every block (without the reset it would run none, and leave the
// synthesised scratch). Each pass's bound is its own test's.
TEST(CrystalBlocks, PassesInTurnOnTheSameBlocksAreTheChunkedOnes) {
  SKIP_ON_DEVICE();
  auto cases = block_cases();
  auto& [name, base, pass] = cases.front();
  const auto nodes = base.dims.n_nodes;
  std::vector<double> node_rate(nodes);
  for (std::size_t n = 0; n < nodes; ++n)
    node_rate[n] = 1.0 + fill(n + 9, 0.9);
  auto problem = base;
  problem.absorber.in_stage = true;
  problem.absorber.fine = varying_rate(problem.dims.n_to, 0.6);
  problem.crystal.temporal_in_stage = true;
  problem.crystal.node_rate = node_rate;
  const auto lab = lab_fill(problem);
  struct Passes {
    std::vector<Value> first, absorber, second;
  };
  const auto run = [&](const native::CrystalHostPass& host) {
    native::CrystalSource source(problem, host);
    source.plan();
    const auto view = upload_lab(problem, lab);
    Passes out;
    source.synthesise(view);
    source.evaluate();
    out.first = read_scratch(source, problem);
    write_absorber(source, problem, lab);
    source.evaluate_absorber();
    out.absorber = read_absorber(source, problem);
    source.synthesise(view);
    source.evaluate();
    out.second = read_scratch(source, problem);
    return out;
  };
  const auto expected = run({.mode = native::CrystalHostPass::Mode::chunked});
  const auto result = run(pass);
  const auto log_n = static_cast<double>(ceil_log2(problem.dims.n_to));
  const double node_budget = 2.0 * 4.0 * 32.0 * kEpsilon * log_n;
  const double absorber_bound = 2.0 * 32.0 * kEpsilon * log_n;
  EXPECT_LE(max_deviation(result.first, expected.first),
            node_budget * peak(expected.first));
  EXPECT_LE(max_deviation(result.absorber, expected.absorber),
            absorber_bound * peak(expected.absorber));
  ASSERT_GT(peak(expected.second), 0.0);
  EXPECT_LE(max_deviation(result.second, expected.second),
            node_budget * peak(expected.second));
}

// Node blocks allocate nothing in a pass, the node pass's and the absorbers' term's,
// and launch their own kernels: one unmeasured round first, as
// AnEvaluationAllocatesNothing.
TEST(CrystalBlocks, ABlockPassAllocatesNothing) {
  SKIP_ON_DEVICE();
  const Shape shape{.n_x = 9, .n_y = 12, .n_t = 16, .n_to = 32, .chunk = 7};
  std::vector<double> node_rate(shape.n_x * shape.n_y, 0.0);
  node_rate[17] = 2.0;
  auto problem =
      absorbing_problem(shape, varying_rate(shape.n_to, 0.5), true, node_rate);
  problem.crystal.chi3 = 0.4;
  native::CrystalSource source(
      problem,
      {.mode = native::CrystalHostPass::Mode::fused, .block = 5, .threads = 3});
  source.plan();
  const auto view = upload_lab(problem, lab_fill(problem));
  source.synthesise(view);
  source.evaluate();
  source.evaluate_absorber();
  Kokkos::fence();
  const auto ledger = source.memory_ledger();
  ToolCapture capture;
  for (int repeat = 0; repeat < 2; ++repeat) {
    source.synthesise(view);
    source.evaluate();
    source.evaluate_absorber();
  }
  Kokkos::fence();
  EXPECT_TRUE(allocated.empty()) << allocation_list();
  EXPECT_TRUE(launched("solprop_native.crystal.node_blocks_cubic"));
  EXPECT_TRUE(launched("solprop_native.crystal.absorber_blocks"));
  EXPECT_FALSE(launched("solprop_native.crystal.pack"));
  EXPECT_EQ(source.memory_ledger(), ledger);
}

} // namespace
