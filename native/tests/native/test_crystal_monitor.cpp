// SPDX-FileCopyrightText: 2026 John C. Travers and contributors
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The crystal route's boundary monitor (solprop SEP 8 section 6.5) on states built in
// C++: the power `P(t) = 0.5 sum_c w_c sum_j |z_{j, c}(t)|^2` of the analytic signal,
// against hand values. A single frequency gives a power constant in time (the cycle
// average, where the real signal's square swings between zero and twice it); the end
// bins are not doubled; the pack scales by the coarse count `1 / n_t` at any fine
// count; the transform runs backward (the peak at `+t`, not `-t`); both branches and
// each mode's column weight enter; a node chunk's tail and one chunk agree, after the
// source pass and the absorber term have run on the same state; a plane wave is a one
// by one grid. Then the occupancy per `(mode, frequency)` bucket, the split sums of the
// state before the split's factor with the monitor's own rate, the analytic flux
// through the crystal plan, the reading allocating nothing, the ledger's exact bytes,
// a bind's refusals and a start refusing a transverse edge by name.

#include "bounds.hpp"
#include "crystal_problems.hpp"
#include "solprop_native/general/general_state.hpp"
#include "solprop_native/session/statistics_plan.hpp"
#include "solprop_native/session/watch.hpp"
#include "solprop_native/workspace/run_records.hpp"
#include "solprop_native/workspace/workspace.hpp"

#include <Kokkos_Core.hpp>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <iterator>
#include <limits>
#include <numbers>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace native = solprop_native;
using native::Complex;
using native::test::gamma;
using Value = std::complex<double>;

constexpr double kEpsilon = std::numeric_limits<double>::epsilon();
constexpr double kTwoPi = 2.0 * std::numbers::pi_v<double>;

std::size_t ceil_log2(const std::size_t value) {
  std::size_t levels = 0;
  while ((std::size_t{1} << levels) < value)
    ++levels;
  return levels;
}

// The grid of a monitor problem: `n_x * n_y` nodes (one transverse mode each), the
// coarse `n_t` samples and `n_omega = n_t / 2 + 1` bins, the fine `n_to`, the node
// chunk.
struct Grid {
  std::size_t n_x{1}, n_y{1}, n_t{16}, n_to{32}, chunk{1};
};

// The plane-wave crystal problem of `crystal_problems.hpp` widened to `grid`, every bin
// active and on the sample mask, the modes' column weights `weights` (ones if empty).
native::Problem monitor_problem(const Grid& grid,
                                const std::vector<double>& weights = {}) {
  auto problem = native::test::crystal_statistics_problem();
  const auto nodes = grid.n_x * grid.n_y;
  const auto n_omega = grid.n_t / 2 + 1;
  problem.dims.n_t = grid.n_t;
  problem.dims.n_to = grid.n_to;
  problem.dims.n_omega = n_omega;
  problem.dims.n_modes = nodes;
  problem.dims.n_nodes = nodes;
  problem.dims.node_chunk = grid.chunk;
  problem.spatial.n_x = grid.n_x;
  problem.spatial.n_y = grid.n_y;
  problem.grid.crop_index.resize(n_omega);
  std::iota(problem.grid.crop_index.begin(), problem.grid.crop_index.end(), 0U);
  problem.grid.active_mask.assign(n_omega, 1U);
  problem.grid.norm_mask.assign(n_omega, 1U);
  problem.grid.omega_window.assign(n_omega, 1.0);
  problem.grid.omega.resize(n_omega);
  for (std::size_t index = 0; index < n_omega; ++index)
    problem.grid.omega[index] = static_cast<double>(index + 1);
  problem.grid.time_window.assign(grid.n_to, 1.0);
  problem.grid.carrier.assign(grid.n_to, Complex(1.0, 0.0));
  auto& crystal = problem.crystal;
  crystal.field_map.assign(nodes * 3 * 2 * n_omega, 0.0);
  for (std::size_t column = 0; column < nodes; ++column) {
    for (std::size_t omega = 0; omega < n_omega; ++omega) {
      // Branch 0 along x, branch 1 along y.
      crystal.field_map[((column * 3 + 0) * 2 + 0) * n_omega + omega] = 1.0;
      crystal.field_map[((column * 3 + 1) * 2 + 1) * n_omega + omega] = 1.0;
    }
  }
  crystal.phi.assign(2 * nodes * n_omega, Complex(-1.0, 2.0));
  crystal.prefactor.assign(n_omega, Complex(0.0, -1.0));
  crystal.admitted.assign(nodes * n_omega, 1U);
  crystal.column_weight = weights.empty() ? std::vector<double>(nodes, 1.0) : weights;
  crystal.node_rate.assign(nodes, 0.0);
  crystal.q.assign(2 * nodes, 0.0);
  for (std::size_t column = 0; column < nodes; ++column) {
    crystal.q[2 * column] = static_cast<double>(column % grid.n_x);
    const std::size_t row = column / grid.n_x;
    crystal.q[2 * column + 1] = static_cast<double>(row);
  }
  crystal.product_box.assign(nodes, 1U);
  crystal.spectral_rate.assign(n_omega, 0.0);
  crystal.transverse_rate.assign(nodes, 0.0);
  // One on-axis weight a column, each `1 / n_columns` (the transverse origin at 0).
  crystal.on_axis.assign(nodes, Complex(1.0 / static_cast<double>(nodes), 0.0));
  return problem;
}

// The same problem with the temporal absorber split after each step, at the coarse
// power rate `coarse`, 1/m.
native::Problem split_monitor_problem(const Grid& grid,
                                      const std::vector<double>& coarse) {
  auto problem = monitor_problem(grid);
  problem.absorber.split_step = true;
  problem.absorber.coarse = coarse;
  return problem;
}

// A state `(n_modes * 2, n_omega)`, flat column `mode * 2 + branch`, zero but for the
// samples set.
struct State {
  std::size_t n_omega;
  std::vector<Complex> values;
  State(const std::size_t modes, const std::size_t bins)
      : n_omega(bins), values(modes * 2 * bins) {}
  void set(const std::size_t mode, const std::size_t branch, const std::size_t bin,
           const Value value) {
    values[(mode * 2 + branch) * n_omega + bin] = Complex(value.real(), value.imag());
  }
};

// solprop's monitor power, directly and without the sample mask: each row's analytic
// signal `z(t) = (1 / n_t) sum_b f_b a_b exp(2 pi i b t / n_t)` (`numpy.fft.ifft`'s
// direction and scale, `f_b` 1 at the end bins and 2 between), then `0.5 sum_c w_c
// sum_j |z|^2`. A direct sum, not a transform: an independent construction.
std::vector<double> reference_power(const native::Problem& problem,
                                    const std::vector<Complex>& state) {
  const auto n_t = problem.dims.n_t;
  const auto n_omega = problem.dims.n_omega;
  std::vector<double> power(n_t, 0.0);
  for (std::size_t column = 0; column < problem.n_columns(); ++column) {
    const double weight = problem.crystal.column_weight[column / 2];
    for (std::size_t t = 0; t < n_t; ++t) {
      Value z{};
      for (std::size_t b = 0; b < n_omega; ++b) {
        const double factor = b == 0 || b + 1 == n_omega ? 1.0 : 2.0;
        const double phase =
            kTwoPi * static_cast<double>((b * t) % n_t) / static_cast<double>(n_t);
        const auto& a = state[column * n_omega + b];
        z += factor * Value(a.real(), a.imag()) *
             Value(std::cos(phase), std::sin(phase));
      }
      z /= static_cast<double>(n_t);
      power[t] += 0.5 * weight * std::norm(z);
    }
  }
  return power;
}

// The largest `P(t)` can be: `0.5 sum_c w_c sum_j (sum_b f_b |a_b| / n_t)^2`.
double power_scale(const native::Problem& problem, const std::vector<Complex>& state) {
  const auto n_omega = problem.dims.n_omega;
  double scale = 0.0;
  for (std::size_t column = 0; column < problem.n_columns(); ++column) {
    double reach = 0.0;
    for (std::size_t b = 0; b < n_omega; ++b) {
      const double factor = b == 0 || b + 1 == n_omega ? 1.0 : 2.0;
      const auto& a = state[column * n_omega + b];
      reach += factor * std::abs(Value(a.real(), a.imag()));
    }
    reach /= static_cast<double>(problem.dims.n_t);
    scale += 0.5 * problem.crystal.column_weight[column / 2] * reach * reach;
  }
  return scale;
}

// The rounding bound on `P(t)` against `reference_power` or a hand value, fixed before
// any run, relative to `power_scale`: each row's `z` moves by the native transform's
// `32 eps ceil(log2 n_t)` and the direct sum's `gamma(2 n_omega + 4)` of its reach, so
// `|z|^2` by twice that and its square; the sum over the rows adds `gamma(2 n_columns +
// 2)`.
double power_bound(const native::Problem& problem, const double scale) {
  const double transform =
      32.0 * kEpsilon * static_cast<double>(ceil_log2(problem.dims.n_t)) +
      gamma(2 * problem.dims.n_omega + 4);
  return scale *
         (2.0 * transform + transform * transform + gamma(2 * problem.n_columns() + 2));
}

std::vector<double> power_of(native::GeneralState& state,
                             const std::vector<Complex>& values) {
  state.set_initial(values, {});
  return state.crystal_monitor_power();
}

double max_deviation(const std::vector<double>& left,
                     const std::vector<double>& right) {
  double worst = 0.0;
  for (std::size_t index = 0; index < left.size(); ++index)
    worst = std::max(worst, std::abs(left[index] - right[index]));
  return worst;
}

// One column, one branch, one interior bin `k` of amplitude `A`: `z(t) = (2 A / n_t)
// exp(2 pi i k t / n_t)`, so `P(t) = 0.5 w_c (2 |A| / n_t)^2` at every sample. The real
// signal's power `w_c Re(z)^2` swings between 0 and twice that: its ripple is the whole
// of `P`, here held under the rounding bound. `w_c = 0.75`, `|A| = 5`, `n_t = 16`,
// `k = 3`: `P = 0.5 * 0.75 * (10 / 16)^2`.
TEST(CrystalMonitor, ThePowerIsTheCycleAverageNotTheRealSignal) {
  const Grid grid{.n_t = 16, .n_to = 32};
  const auto problem = monitor_problem(grid, {0.75});
  native::GeneralState state(problem);
  State values(1, problem.dims.n_omega);
  values.set(0, 0, 3, Value(3.0, 4.0));
  const double expected = 0.5 * 0.75 * (10.0 / 16.0) * (10.0 / 16.0);
  const double bound = power_bound(problem, expected);
  const auto power = power_of(state, values.values);
  ASSERT_EQ(power.size(), grid.n_t);
  for (std::size_t t = 0; t < power.size(); ++t) {
    EXPECT_LE(std::abs(power[t] - expected), bound) << t << ": " << power[t];
  }
  const auto [low, high] = std::ranges::minmax(power);
  // The real signal's ripple would be `2 expected`.
  EXPECT_LE(high - low, bound);
  std::cout << "[ measured ] cycle-averaged power: "
            << max_deviation(power, std::vector<double>(grid.n_t, expected)) / bound
            << " of the bound\n";
  EXPECT_EQ(state.crystal_counters().monitor_powers, 1U);
}

// Content at bin 0 alone, then at bin `n_omega - 1` alone, on either branch: each
// weighted 1, not 2, so `P = 0.5 w_c (|A| / n_t)^2` at every sample (the Nyquist bin's
// `exp(i pi t)` has unit modulus). A doubled end bin reads four times that.
TEST(CrystalMonitor, TheEndBinsAreNotDoubled) {
  const Grid grid{.n_t = 16, .n_to = 32};
  const auto problem = monitor_problem(grid, {0.75});
  native::GeneralState state(problem);
  const double expected = 0.5 * 0.75 * (5.0 / 16.0) * (5.0 / 16.0);
  const double bound = power_bound(problem, expected);
  for (const std::size_t bin : {std::size_t{0}, problem.dims.n_omega - 1}) {
    for (const std::size_t branch : {std::size_t{0}, std::size_t{1}}) {
      SCOPED_TRACE(bin);
      SCOPED_TRACE(branch);
      State values(1, problem.dims.n_omega);
      values.set(0, branch, bin, Value(-3.0, 4.0));
      const auto power = power_of(state, values.values);
      for (std::size_t t = 0; t < power.size(); ++t) {
        EXPECT_LE(std::abs(power[t] - expected), bound) << t << ": " << power[t];
      }
    }
  }
}

// The pack's scale is the coarse count's `1 / n_t`, whatever the fine count: at
// `n_to = 2 n_t` and `4 n_t` one interior bin gives the same hand value. A `1 / n_to`
// would read a quarter or a sixteenth of it.
TEST(CrystalMonitor, ThePackScalesByTheCoarseCount) {
  for (const std::size_t ratio : {std::size_t{2}, std::size_t{4}}) {
    SCOPED_TRACE(ratio);
    const Grid grid{.n_t = 16, .n_to = ratio * 16};
    const auto problem = monitor_problem(grid);
    native::GeneralState state(problem);
    State values(1, problem.dims.n_omega);
    values.set(0, 1, 5, Value(0.0, 2.0));
    const double expected = 0.5 * (4.0 / 16.0) * (4.0 / 16.0);
    const double bound = power_bound(problem, expected);
    const auto power = power_of(state, values.values);
    for (std::size_t t = 0; t < power.size(); ++t) {
      EXPECT_LE(std::abs(power[t] - expected), bound) << t << ": " << power[t];
    }
  }
}

// Two bins, `a_b = exp(-2 pi i b s / n_t)` at `b = 1, 2`: `z(t) = (2 / n_t) (e^{i
// theta} + e^{2 i theta})`, `theta = 2 pi (t - s) / n_t`, whose modulus peaks at `t =
// s` alone. A forward transform gives `P(-t)`: the peak at `n_t - s`. `n_t = 16`, `s =
// 3`: the largest sample is 3, not 13.
TEST(CrystalMonitor, TheTransformRunsBackward) {
  const Grid grid{.n_t = 16, .n_to = 32};
  const auto problem = monitor_problem(grid);
  native::GeneralState state(problem);
  constexpr std::size_t shift = 3;
  State values(1, problem.dims.n_omega);
  for (const std::size_t bin : {std::size_t{1}, std::size_t{2}}) {
    const double phase = -kTwoPi * static_cast<double>(bin * shift) / 16.0;
    values.set(0, 0, bin, Value(std::cos(phase), std::sin(phase)));
  }
  const auto power = power_of(state, values.values);
  const auto peak = static_cast<std::size_t>(
      std::distance(power.begin(), std::ranges::max_element(power)));
  EXPECT_EQ(peak, shift);
  // At the peak `|z| = 4 / 16`; at its mirror `|z| = 2 |cos(5 pi / 8)| (2 / 16)`.
  EXPECT_GT(power[shift], 2.0 * power[16 - shift]);
  EXPECT_LE(max_deviation(power, reference_power(problem, values.values)),
            power_bound(problem, power_scale(problem, values.values)));
}

// Both branches and each mode's own column weight enter: a line of three nodes with
// weights 0.5, 2 and 3, branch 0 of mode 0 at bin 2 and branch 1 of mode 2 at bin 5:
// `P = 0.5 (0.5 |2 A_0 / n_t|^2 + 3 |2 A_1 / n_t|^2)` at every sample. Mode 1's
// weight, 2, would enter a power read per flat column (`column` for `column / 2`).
TEST(CrystalMonitor, BothBranchesAndTheColumnWeightEnter) {
  const Grid grid{.n_x = 3, .n_t = 16, .n_to = 32, .chunk = 3};
  const auto problem = monitor_problem(grid, {0.5, 2.0, 3.0});
  native::GeneralState state(problem);
  State values(3, problem.dims.n_omega);
  values.set(0, 0, 2, Value(1.0, 1.0));
  values.set(2, 1, 5, Value(0.0, -2.0));
  const double expected = 0.5 * (0.5 * (4.0 / 256.0) * 2.0 + 3.0 * (4.0 / 256.0) * 4.0);
  const auto power = power_of(state, values.values);
  const double bound = power_bound(problem, expected);
  for (std::size_t t = 0; t < power.size(); ++t) {
    EXPECT_LE(std::abs(power[t] - expected), bound) << t << ": " << power[t];
  }
  EXPECT_LE(max_deviation(power, reference_power(problem, values.values)), bound);
}

// A deterministic state with content in every column and bin.
std::vector<Complex> filled_state(const native::Problem& problem) {
  std::vector<Complex> values(problem.n_columns() * problem.dims.n_omega);
  for (std::size_t index = 0; index < values.size(); ++index) {
    const auto x = static_cast<double>(index);
    values[index] = Complex(std::sin(0.7 * x + 0.3), std::cos(1.3 * x - 0.2));
  }
  return values;
}

native::TrialScalars trial_scalars(const native::Problem& problem) {
  const auto stages = problem.stepper.n_stages;
  return {
      .phi_delta = std::vector<double>((stages + 1) * problem.linear.n_phi_terms, 0.0),
      .phi_at = std::vector<double>(stages * problem.linear.n_phi_terms, 0.0),
      .prefactor = std::vector<double>(stages * problem.linear.n_prefactor_terms, 1.0),
      .density = std::vector<double>(stages, 1.0),
      .taper = std::vector<double>(stages, 1.0),
      .preionisation = {},
      .raman_rates = {},
      .kerr_density = {},
      .plasma_densities = {},
      .plasma_preionisation = {},
      .raman_densities = {},
      .flow_section = 0,
      .flow_weights = {},
      .transform_weights = {},
      .dispersive_densities = {}};
}

// A node chunk of 7 on 16 modes (a tail of 2) and on 108 (9 x 12, a tail of 3): the
// power is the one-chunk power within the rounding bound, and both are the direct
// construction's. The source pass and the in-stage absorber term run first on the same
// state (a trial, which leaves the committed state as it was), so a buffer the monitor
// shared with them would show.
TEST(CrystalMonitor, ATailChunkIsTheOneChunkPower) {
  using Shape = std::pair<std::size_t, std::size_t>;
  for (const auto& [n_x, n_y] : {Shape{16, 1}, Shape{9, 12}}) {
    SCOPED_TRACE(n_x * n_y);
    std::vector<double> weights(n_x * n_y);
    for (std::size_t mode = 0; mode < weights.size(); ++mode)
      weights[mode] = 0.5 + 0.25 * static_cast<double>(mode % 5);
    std::vector<double> node_rate(n_x * n_y, 0.0);
    for (std::size_t node = 0; node < node_rate.size(); node += 3)
      node_rate[node] = 40.0;
    const auto make = [&](const std::size_t chunk) {
      auto problem = monitor_problem(
          {.n_x = n_x, .n_y = n_y, .n_t = 16, .n_to = 32, .chunk = chunk}, weights);
      problem.absorber.in_stage = true;
      problem.absorber.fine.assign(32, 0.0);
      problem.crystal.node_rate = node_rate;
      return problem;
    };
    const auto chunked_problem = make(7);
    const auto whole_problem = make(n_x * n_y);
    const auto values = filled_state(chunked_problem);
    native::GeneralState chunked(chunked_problem);
    native::GeneralState whole(whole_problem);
    chunked.set_initial(values, {});
    static_cast<void>(chunked.trial_step(1e-3, trial_scalars(chunked_problem)));
    const auto chunked_power = chunked.crystal_monitor_power();
    const auto whole_power = power_of(whole, values);
    const double bound =
        power_bound(chunked_problem, power_scale(chunked_problem, values));
    EXPECT_LE(max_deviation(chunked_power, whole_power), 2.0 * bound);
    EXPECT_LE(max_deviation(chunked_power, reference_power(chunked_problem, values)),
              bound);
    std::cout << "[ measured ] tail chunk against one chunk: "
              << max_deviation(chunked_power, whole_power) / (2.0 * bound)
              << " of the bound\n";
  }
}

// A plane wave's one node is a one-by-one grid: its power is the direct construction's,
// and that of a 3 x 4 grid holding the same column in one node and nothing elsewhere.
TEST(CrystalMonitor, OneNodeIsAOneByOneGrid) {
  const auto one_problem = monitor_problem({.n_t = 16, .n_to = 32}, {0.75});
  const auto grid_problem =
      monitor_problem({.n_x = 3, .n_y = 4, .n_t = 16, .n_to = 32, .chunk = 5},
                      std::vector<double>(12, 0.75));
  const auto one_values = filled_state(one_problem);
  std::vector<Complex> grid_values(grid_problem.n_columns() *
                                   grid_problem.dims.n_omega);
  constexpr std::ptrdiff_t node = 7;
  std::ranges::copy(one_values,
                    grid_values.begin() +
                        node * 2 *
                            static_cast<std::ptrdiff_t>(grid_problem.dims.n_omega));
  native::GeneralState one(one_problem);
  native::GeneralState grid(grid_problem);
  const auto one_power = power_of(one, one_values);
  const auto grid_power = power_of(grid, grid_values);
  const double bound = power_bound(grid_problem, power_scale(one_problem, one_values));
  EXPECT_LE(max_deviation(one_power, reference_power(one_problem, one_values)), bound);
  EXPECT_LE(max_deviation(one_power, grid_power), 2.0 * bound);
}

// A monitor's weights `(4, n_t)`: two samples of low guard, two of high guard, a collar
// of `0.125 (t % 4)` and the collar's rate `rate`.
std::vector<double> monitor_weights(const std::size_t n_t,
                                    const std::vector<double>& rate) {
  std::vector<double> weights(4 * n_t, 0.0);
  for (std::size_t t = 0; t < n_t; ++t) {
    weights[t] = t < 2 ? 1.0 : 0.0;
    weights[n_t + t] = t + 2 >= n_t ? 1.0 : 0.0;
    weights[2 * n_t + t] = 0.125 * static_cast<double>(t % 4);
    weights[3 * n_t + t] = rate[t];
  }
  return weights;
}

// The occupancy per `(mode, frequency)` bucket: 16 modes of 9 bins under a hand map of
// 128 distinct buckets, bucket `(m * 9 + b) % 128`, so buckets 0 to 15 hold two bins
// and the rest one. Each is its hand sum `w_m sum_j |a_j[m, b]|^2`, no frequency
// weight, both branches. Exact: every term is a small integer times a dyadic weight.
TEST(CrystalMonitor, OccupancyBinsByModeAndFrequency) {
  const Grid grid{.n_x = 16, .n_t = 16, .n_to = 32, .chunk = 7};
  std::vector<double> weights(16);
  for (std::size_t mode = 0; mode < 16; ++mode)
    weights[mode] = 0.25 * static_cast<double>(1 + mode % 4);
  const auto problem = monitor_problem(grid, weights);
  const auto n_omega = problem.dims.n_omega;
  ASSERT_EQ(n_omega, 9U);
  native::GeneralState state(problem);
  State values(16, n_omega);
  std::vector<unsigned char> buckets(16 * n_omega);
  std::vector<double> expected(128, 0.0);
  for (std::size_t mode = 0; mode < 16; ++mode) {
    for (std::size_t bin = 0; bin < n_omega; ++bin) {
      const auto flat = mode * n_omega + bin;
      const auto bucket = flat % 128;
      buckets[flat] = static_cast<unsigned char>(bucket);
      const auto re = static_cast<double>(1 + flat % 3);
      const auto im = static_cast<double>(flat % 2);
      values.set(mode, 0, bin, Value(re, -im));
      values.set(mode, 1, bin, Value(im, 2.0));
      expected[bucket] += weights[mode] * ((re * re + im * im) + (im * im + 4.0));
    }
  }
  state.set_initial(values.values, {});
  state.bind_monitor(monitor_weights(grid.n_t, std::vector<double>(grid.n_t, 0.0)),
                     weights);
  state.bind_occupancy(buckets, 128);
  const auto reading = state.monitor_reading();
  ASSERT_EQ(reading.size(), native::watch::reading_head + 128);
  for (std::size_t bucket = 0; bucket < 128; ++bucket) {
    EXPECT_EQ(reading[native::watch::reading_head + bucket], expected[bucket])
        << bucket;
  }
}

// The split sums are formed from the state the step left, masked, before the split's
// factor, with the monitor's own rate: the host's formulas on `P` of that state,
// `taken = sum P (-expm1(-alpha dz))`, `half = P exp(-alpha dz / 2)` and `[taken,
// sum half, w_0 @ half, w_1 @ half, w_2 @ half]`. The state carries content off the
// sample mask (seeded through `adopt`, which hands the finish the state as given): the
// sums are those of the masked state. The problem's coarse rate differs from the
// monitor's rate at every sample. The reading returns `taken` and drains it.
TEST(CrystalMonitor, TheSplitSumsAreFormedBeforeTheFactor) {
  const Grid grid{.n_x = 4, .n_t = 16, .n_to = 32, .chunk = 3};
  std::vector<double> coarse(16);
  std::vector<double> rate(16);
  for (std::size_t t = 0; t < 16; ++t) {
    coarse[t] = 50.0 + 10.0 * static_cast<double>(t);
    rate[t] = 400.0 * std::sin(kTwoPi * static_cast<double>(t) / 16.0) + 500.0;
  }
  auto problem = split_monitor_problem(grid, coarse);
  // Bins 0, 1 and 8 off M on node 1, bin 4 on node 3, where the field map is zero.
  const auto n_omega = problem.dims.n_omega;
  using Sample = std::pair<std::size_t, std::size_t>;
  for (const auto& [node, bin] :
       {Sample{1, 0}, Sample{1, 1}, Sample{1, 8}, Sample{3, 4}}) {
    problem.crystal.admitted[node * n_omega + bin] = 0U;
    for (std::size_t row = 0; row < std::size_t{3} * 2; ++row)
      problem.crystal.field_map[(node * 3 * 2 + row) * n_omega + bin] = 0.0;
  }
  native::GeneralState state(problem);
  const auto weights = monitor_weights(16, rate);
  state.bind_monitor(weights, problem.crystal.column_weight);
  const auto values = filled_state(problem);
  // `P` of the masked state: the load masks.
  const auto power = power_of(state, values);
  const double dz = 1e-3;
  state.adopt(values, dz);
  const auto sums = state.split_sums();
  ASSERT_TRUE(sums.has_value());
  std::array<double, 5> expected{};
  for (std::size_t t = 0; t < 16; ++t) {
    expected[0] += power[t] * -std::expm1(-rate[t] * dz);
    const double half = power[t] * std::exp(-0.5 * rate[t] * dz);
    expected[1] += half;
    for (std::size_t k = 0; k < 3; ++k)
      expected[2 + k] += weights[k * 16 + t] * half;
  }
  // Sixteen non-negative terms of a few products each, against their sum.
  const double total = std::accumulate(power.begin(), power.end(), 0.0);
  const double bound = total * gamma(16 + 8);
  for (std::size_t slot = 0; slot < 5; ++slot) {
    EXPECT_LE(std::abs((*sums)[slot] - expected[slot]), bound)
        << slot << ": " << (*sums)[slot] << " vs " << expected[slot];
  }
  // Premises: the state had content off M, and the factor moved the state.
  EXPECT_GT(max_deviation(reference_power(problem, values), power), 1e3 * bound);
  EXPECT_GT(max_deviation(state.crystal_monitor_power(), power), 1e3 * bound);
  // The reading returns what the split took and its found sums, and drains the first.
  const auto reading = state.monitor_reading();
  for (std::size_t slot = 0; slot < 5; ++slot) {
    EXPECT_EQ(reading[5 + slot], (*sums)[slot]) << slot;
  }
  EXPECT_EQ(state.monitor_reading()[5], 0.0);
}

// Evaluated through the crystal plan, the analytic flux is `epsilon_0 c max_t P = 2 K
// max_t P` with the plan's `K`: one interior bin, `P = 0.5 (2 |A| / n_t)^2`.
TEST(CrystalMonitor, EvaluationGivesTheAnalyticFlux) {
  native::GeneralState state(native::test::crystal_statistics_problem());
  // `n_t = 4`, three bins: bin 1 interior, `|A| = 2`: `P = 0.5 (4 / 4)^2 = 0.5`.
  std::vector<Complex> values(6);
  values[1] = Complex(0.0, 2.0);
  state.set_initial(values, {});
  auto plan =
      native::test::crystal_statistics_plan({native::statistics::Stat::analytic_flux});
  plan.intensity_factor = 3.0;
  const auto flux = native::statistics::evaluate(state, plan, 0.0);
  ASSERT_EQ(flux.size(), 1U);
  EXPECT_LE(std::abs(flux[0] - 2.0 * 3.0 * 0.5), 3.0 * gamma(16));
  EXPECT_NEAR(state.crystal_analytic_flux(), flux[0], 3.0 * gamma(16));
}

std::vector<std::uint64_t> allocated_bytes;

// A reading, the analytic flux and an accepted step's split (a trial and its finish)
// allocate nothing on the device or the host's Kokkos spaces once the monitor is bound
// and one step has run.
TEST(CrystalMonitor, AReadingAllocatesNothing) {
  const Grid grid{.n_x = 4, .n_t = 16, .n_to = 32, .chunk = 3};
  const auto problem = split_monitor_problem(grid, std::vector<double>(16, 100.0));
  native::GeneralState state(problem);
  state.set_initial(filled_state(problem), {});
  state.crystal_weights(0.5, std::vector<double>(problem.dims.n_omega, 0.25));
  state.bind_monitor(monitor_weights(16, std::vector<double>(16, 100.0)),
                     problem.crystal.column_weight);
  const auto scalars = trial_scalars(problem);
  static_cast<void>(state.trial_step(1e-3, scalars));
  state.finish(1e-3);
  static_cast<void>(state.monitor_reading());
  static_cast<void>(state.crystal_analytic_flux());
  const auto previous = Kokkos::Tools::Experimental::get_callbacks();
  allocated_bytes.clear();
  Kokkos::Tools::Experimental::set_allocate_data_callback(
      [](Kokkos::Profiling::SpaceHandle /*space*/, const char* /*label*/,
         const void* /*pointer*/, const std::uint64_t size) {
        if (size > 0)
          allocated_bytes.push_back(size);
      });
  static_cast<void>(state.trial_step(1e-3, scalars));
  state.finish(1e-3);
  static_cast<void>(state.split_sums());
  static_cast<void>(state.monitor_reading());
  static_cast<void>(state.crystal_analytic_flux());
  Kokkos::Tools::Experimental::set_callbacks(previous);
  EXPECT_TRUE(allocated_bytes.empty()) << allocated_bytes.size() << " allocations";
}

// The monitor's ledger row holds exactly its views: the rows `(2 chunk, n_t)` complex,
// `32 chunk n_t` B, and `P`, `8 n_t` B, from setup whether or not a monitor is bound;
// the bound weights `(4, n_t)`, `32 n_t` B, from the first bind on.
TEST(CrystalMonitor, TheLedgerRowIsTheMonitorsViews) {
  const Grid grid{.n_x = 9, .n_y = 12, .n_t = 16, .n_to = 64, .chunk = 7};
  const auto problem = monitor_problem(grid);
  native::GeneralState state(problem);
  const std::size_t setup = 32 * 7 * 16 + 8 * 16;
  EXPECT_EQ(state.memory_ledger().at("crystal_monitor_rows"), setup);
  state.set_initial(filled_state(problem), {});
  state.bind_monitor(monitor_weights(16, std::vector<double>(16, 0.0)),
                     problem.crystal.column_weight);
  EXPECT_EQ(state.memory_ledger().at("crystal_monitor_rows"),
            setup + std::size_t{32} * 16);
}

// A bind refuses weights of the wrong extent and column weights other than the tables'
// (a monitor built for unit modes, or for another grid); unbound, a reading is refused.
TEST(CrystalMonitor, ABindRefusesWeightsTheRouteDoesNotRead) {
  const auto problem =
      monitor_problem({.n_x = 3, .n_t = 16, .n_to = 32, .chunk = 3}, {0.5, 2.0, 3.0});
  native::GeneralState state(problem);
  const auto weights = monitor_weights(16, std::vector<double>(16, 0.0));
  EXPECT_THROW(
      state.bind_monitor(std::vector<double>(weights.begin(), weights.end() - 1),
                         problem.crystal.column_weight),
      std::invalid_argument);
  using Columns = std::vector<double>;
  for (const auto& columns : {Columns{}, Columns{0.5, 2.0}, Columns{1.0, 1.0, 1.0}}) {
    try {
      state.bind_monitor(weights, columns);
      ADD_FAILURE() << "a monitor of other column weights was bound";
    } catch (const std::invalid_argument& error) {
      EXPECT_NE(std::string(error.what()).find("the tables' column weights"),
                std::string::npos)
          << error.what();
    }
  }
  state.set_initial(filled_state(problem), {});
  EXPECT_THROW(static_cast<void>(state.monitor_reading()), std::logic_error);
}

// A start with a transverse edge is refused by name on the crystal route, before
// anything is loaded: the monitor's one refusal left.
TEST(CrystalMonitor, AStartRefusesATransverseEdgeByName) {
  native::Workspace workspace(native::test::crystal_statistics_problem());
  native::RunStart start;
  start.edge = native::EdgeBinding{};
  try {
    static_cast<void>(workspace.start(std::move(start)));
    ADD_FAILURE() << "the start ran";
  } catch (const std::invalid_argument& error) {
    EXPECT_EQ(std::string(error.what()),
              "a transverse edge is not run on the crystal route by solprop-native "
              "(solprop SEP 8 section 11): it is refused on this crystal problem");
  }
}

} // namespace
