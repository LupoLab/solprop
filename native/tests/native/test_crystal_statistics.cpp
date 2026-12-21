// SPDX-FileCopyrightText: 2026 John C. Travers and contributors
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The crystal route's whole-plane statistics (solprop SEP 8 section 6.5) on states
// built in C++: the energy `K sum w_c w_b |a|^2` against hand values, applying the bin
// weights it is given (an end bin counts a quarter of an interior bin on the field
// grid) and the mode's column weight, and allocating nothing at an evaluation; the
// whole-plane sums (`branches`, `regions`, `columns`, `capped`) and the statistics the
// crystal plan finishes from them against hand values, each where a layout, a gate, a
// box or a factor could be read wrongly; their views counted; and a run's start
// refusing by name a plan of a statistic outside the route's set or of another route.

#include "bounds.hpp"
#include "crystal_problems.hpp"
#include "solprop_native/general/general_state.hpp"
#include "solprop_native/session/statistics_plan.hpp"
#include "solprop_native/workspace/run_records.hpp"
#include "solprop_native/workspace/workspace.hpp"

#include <Kokkos_Core.hpp>
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {

namespace native = solprop_native;
using native::Complex;

// The plane wave's state `(2, 3)`, branch-major, zero but for `samples`: each
// `(branch, bin, value)`.
using Sample = std::tuple<std::size_t, std::size_t, Complex>;

std::vector<Complex> plane_wave_state(const std::vector<Sample>& samples) {
  std::vector<Complex> state(6);
  for (const auto& [branch, bin, value] : samples)
    state[branch * 3 + bin] = value;
  return state;
}

double energy_of(native::GeneralState& state, const std::vector<Complex>& field,
                 const std::vector<double>& bin_weights, const double factor = 0.5) {
  state.set_initial(field, {});
  state.crystal_weights(factor, bin_weights);
  return state.crystal_energy();
}

// One sample of `|a|^2 = 25` (3 + 4i) in an interior bin: `K w_c w_b |a|^2 = 0.5 * 1 *
// 0.25 * 25`, exactly; on either branch.
TEST(CrystalStatistics, TheEnergyOfOneSampleIsTheHandValue) {
  native::GeneralState state(native::test::crystal_statistics_problem());
  const auto weights = native::test::crystal_bin_weights();
  EXPECT_EQ(energy_of(state, plane_wave_state({{0, 1, Complex(3.0, 4.0)}}), weights),
            3.125);
  EXPECT_EQ(energy_of(state, plane_wave_state({{1, 1, Complex(-3.0, 4.0)}}), weights),
            3.125);
  // K is the plan's, applied once.
  EXPECT_EQ(
      energy_of(state, plane_wave_state({{1, 1, Complex(3.0, 4.0)}}), weights, 2.0),
      12.5);
}

// The bins at both ends of the field grid's band hold `dt / n_t`, a quarter of an
// interior bin's `4 dt / n_t` (solprop's `fourier.energy_weights`): the energy applies
// the vector it is given. A unit sample at bin 0 on branch 0 and one at bin
// `n_omega - 1` on branch 1 read `0.5 (0.0625 + 0.0625)`; the same two samples moved
// into the interior bin read four times that. Another vector is applied as given.
TEST(CrystalStatistics, TheEnergyAppliesTheBinWeightsItIsGiven) {
  native::GeneralState state(native::test::crystal_statistics_problem());
  const auto weights = native::test::crystal_bin_weights();
  const auto ends = energy_of(
      state, plane_wave_state({{0, 0, Complex(1.0)}, {1, 2, Complex(0, 1.0)}}),
      weights);
  EXPECT_EQ(ends, 0.0625);
  const auto inside = energy_of(
      state, plane_wave_state({{0, 1, Complex(1.0)}, {1, 1, Complex(0, 1.0)}}),
      weights);
  EXPECT_EQ(inside, 0.25);
  EXPECT_EQ(inside, 4.0 * ends);
  // Another vector: each bin's own weight, none re-derived.
  const std::vector<double> given{3.0, 0.5, 7.0};
  EXPECT_EQ(energy_of(state,
                      plane_wave_state({{0, 0, Complex(1.0)},
                                        {0, 1, Complex(2.0)},
                                        {1, 2, Complex(0.0, 1.0)}}),
                      given),
            0.5 * (3.0 + 0.5 * 4.0 + 7.0));
}

// The plane wave's one node is a one-by-one grid: its mode's column weight `w_c` (0.75
// here) multiplies every sample of both branches.
TEST(CrystalStatistics, TheEnergyOfOneNodeIsAOneByOneGrid) {
  native::GeneralState state(native::test::crystal_statistics_problem(0.75));
  const auto weights = native::test::crystal_bin_weights();
  EXPECT_EQ(
      energy_of(state,
                plane_wave_state({{0, 1, Complex(2.0)}, {1, 1, Complex(0.0, 2.0)}}),
                weights),
      0.5 * 0.75 * 0.25 * 8.0);
}

// Before a plan's weights are bound the energy is refused, and the weights are held to
// the problem's bins and a positive `K`.
TEST(CrystalStatistics, TheEnergyNeedsAPlansWeights) {
  native::GeneralState state(native::test::crystal_statistics_problem());
  state.set_initial(plane_wave_state({{0, 1, Complex(1.0)}}), {});
  EXPECT_THROW(static_cast<void>(state.crystal_energy()), std::logic_error);
  const std::vector<double> short_weights{0.25, 0.25};
  EXPECT_THROW(state.crystal_weights(0.5, short_weights), std::invalid_argument);
  EXPECT_THROW(state.crystal_weights(0.0, native::test::crystal_bin_weights()),
               std::invalid_argument);
}

std::vector<std::uint64_t> allocated_bytes;

// An evaluation with the weights already bound allocates nothing on the device or the
// host's Kokkos spaces (zero-byte scratch excepted), and copies no weight.
TEST(CrystalStatistics, AnEnergyEvaluationAllocatesNothing) {
  native::GeneralState state(native::test::crystal_statistics_problem());
  const auto weights = native::test::crystal_bin_weights();
  const auto first =
      energy_of(state, plane_wave_state({{0, 1, Complex(1.0)}}), weights);
  const auto previous = Kokkos::Tools::Experimental::get_callbacks();
  allocated_bytes.clear();
  Kokkos::Tools::Experimental::set_allocate_data_callback(
      [](Kokkos::Profiling::SpaceHandle /*space*/, const char* /*label*/,
         const void* /*pointer*/, const std::uint64_t size) {
        if (size > 0)
          allocated_bytes.push_back(size);
      });
  state.crystal_weights(0.5, weights);
  const auto again = state.crystal_energy();
  Kokkos::Tools::Experimental::set_callbacks(previous);
  EXPECT_EQ(again, first);
  EXPECT_TRUE(allocated_bytes.empty()) << allocated_bytes.size() << " allocations";
}

// -- the whole-plane sums and the statistics finished from them ----------------------

using native::statistics::Stat;

// A crystal problem of `n_x` by `n_y` columns on the plane wave's three bins (omega 1,
// 2, 3 rad/s; bin weights `0.0625, 0.25, 0.0625` s), every sample on the sample mask
// and in the band, each column of weight 1, inside the product box, no rate.
native::Problem grid_problem(const std::size_t n_x, const std::size_t n_y) {
  auto problem = native::test::crystal_statistics_problem();
  const auto modes = n_x * n_y;
  const auto n_omega = problem.dims.n_omega;
  problem.spatial.n_x = n_x;
  problem.spatial.n_y = n_y;
  problem.dims.n_modes = modes;
  problem.dims.n_nodes = modes;
  auto& crystal = problem.crystal;
  crystal.field_map.assign(modes * 3 * 2 * n_omega, 0.0);
  crystal.phi.assign(modes * 2 * n_omega, Complex(-1.0, 2.0));
  crystal.admitted.assign(modes * n_omega, 1U);
  crystal.column_weight.assign(modes, 1.0);
  crystal.node_rate.assign(modes, 0.0);
  crystal.q.assign(2 * modes, 0.0);
  crystal.product_box.assign(modes, 1U);
  crystal.transverse_rate.assign(modes, 0.0);
  // One on-axis weight a column (the statistics here read none).
  crystal.on_axis.assign(modes, Complex(1.0 / static_cast<double>(modes), 0.0));
  return problem;
}

// A state of `modes` columns, flat column `mode * 2 + branch`, zero but for each
// `(flat column, bin, value)` of `samples`.
using Placed = std::tuple<std::size_t, std::size_t, Complex>;

std::vector<Complex> grid_state(const std::size_t modes,
                                const std::vector<Placed>& samples) {
  std::vector<Complex> state(modes * 2 * 3);
  for (const auto& [column, bin, value] : samples)
    state[column * 3 + bin] = value;
  return state;
}

// The crystal plan of `outputs` on a problem of `modes` columns: `K = 0.5`, the
// density `0.25` s^2, the given windows (pairs) and regions (rows `x_lo, x_hi, y_lo,
// y_hi`).
native::statistics::Plan grid_plan(std::vector<Stat> outputs, const std::size_t modes,
                                   std::vector<double> windows = {},
                                   std::vector<double> regions = {}) {
  auto plan = native::test::crystal_statistics_plan(std::move(outputs));
  plan.n_modes = modes;
  plan.n_nodes = modes;
  plan.windows = std::move(windows);
  plan.n_regions = regions.size() / 4;
  plan.regions = std::move(regions);
  return plan;
}

// The packed values of `stat` alone, evaluated through the crystal plan.
std::vector<double> evaluated(native::GeneralState& state, const Stat stat,
                              const std::size_t modes,
                              const std::vector<double>& windows = {},
                              const std::vector<double>& regions = {}) {
  return native::statistics::evaluate(state, grid_plan({stat}, modes, windows, regions),
                                      0.0);
}

// The state's sums, the plan's weights bound first.
native::CrystalSums sums_of(native::GeneralState& state, const std::uint64_t parts,
                            const std::vector<double>& regions = {}) {
  const auto weights = native::test::crystal_bin_weights();
  state.crystal_weights(0.5, weights);
  return state.crystal_sums(parts, weights, regions);
}

// Sixteen columns of weights `1 + mode / 16`, content in flat column 11 alone (mode 5,
// branch 1): `branches[1, 1] = w_5 |a|^2` and `columns[5, 1] = w_5 w_1 |a|^2`, each one
// exact product; branch 0 holds nothing. A pass reading flat column 11 as column 11 of
// branch 0 (the layout `branch * n_modes + mode`) takes `w_11` into the other branch.
TEST(CrystalStatistics, TheColumnWeightIsReadPerModeNotPerFlatColumn) {
  constexpr std::size_t modes = 16;
  auto problem = grid_problem(4, 4);
  for (std::size_t mode = 0; mode < modes; ++mode)
    problem.crystal.column_weight[mode] = 1.0 + static_cast<double>(mode) / 16.0;
  native::GeneralState state(std::move(problem));
  state.set_initial(grid_state(modes, {{11, 1, Complex(3.0, 4.0)}}), {});
  const auto sums =
      sums_of(state, native::crystal_sum_branches | native::crystal_sum_columns);
  const double right = 1.3125 * 25.0;
  const double wrong = 1.6875 * 25.0;
  // Premise: the two weights' readings lie more than 1000 rounding bounds apart.
  ASSERT_GT(wrong - right, 1000.0 * native::test::gamma(modes) * right);
  ASSERT_EQ(sums.branches.size(), 6U);
  EXPECT_EQ(sums.branches[3 + 1], right);
  for (std::size_t bin = 0; bin < 3; ++bin) {
    EXPECT_EQ(sums.branches[bin], 0.0) << bin;
  }
  ASSERT_EQ(sums.columns.size(), 2 * modes);
  EXPECT_EQ(sums.columns[11], 1.3125 * (0.25 * 25.0));
  // Through the plan: `K (branches @ w_b)`.
  EXPECT_EQ(evaluated(state, Stat::branch_energy, modes),
            (std::vector<double>{0.0, 0.5 * (right * 0.25)}));
}

// Content in branch 1 only: branch 0's row of the sums, its spectrum and its energy are
// exactly zero, and branch 1's are the hand values.
TEST(CrystalStatistics, BranchSumsKeepTheBranches) {
  native::GeneralState state(native::test::crystal_statistics_problem());
  state.set_initial(
      plane_wave_state(
          {{1, 0, Complex(1.0)}, {1, 1, Complex(0.0, 2.0)}, {1, 2, Complex(3.0)}}),
      {});
  const auto sums = sums_of(state, native::crystal_sum_branches);
  EXPECT_EQ(sums.branches, (std::vector<double>{0.0, 0.0, 0.0, 1.0, 4.0, 9.0}));
  // `K density branches`, branch-major.
  EXPECT_EQ(
      evaluated(state, Stat::branch_spectrum, 1),
      (std::vector<double>{0.0, 0.0, 0.0, 0.125 * 1.0, 0.125 * 4.0, 0.125 * 9.0}));
  EXPECT_EQ(
      evaluated(state, Stat::branch_energy, 1),
      (std::vector<double>{0.0, 0.5 * (1.0 * 0.0625 + 4.0 * 0.25 + 9.0 * 0.0625)}));
}

// The 9 x 12 plane's stored `q = 0.0 - k`, x fastest: `q_x = -0.5 f_x` with `f_x` the
// FFT index of the x column (0 .. 4, -4 .. -1) and `q_y = -0.25 f_y` (0 .. 5, -6 ..
// -1). Each column `m` holds `|a|^2 = (m + 1)^2` at bin 1 of branch 0, so a region's
// sum names its columns. A box is half-open on both axes, on the stored `q`.
TEST(CrystalStatistics, ARegionBoxIsHalfOpenOnTheStoredQ) {
  constexpr std::size_t n_x = 9;
  constexpr std::size_t n_y = 12;
  constexpr std::size_t modes = n_x * n_y;
  const auto index = [](const std::size_t column, const std::size_t n) {
    return column < (n + 1) / 2 ? static_cast<double>(column)
                                : static_cast<double>(column) - static_cast<double>(n);
  };
  auto problem = grid_problem(n_x, n_y);
  for (std::size_t y = 0; y < n_y; ++y)
    for (std::size_t x = 0; x < n_x; ++x) {
      problem.crystal.q[2 * (y * n_x + x)] = 0.0 - 0.5 * index(x, n_x);
      problem.crystal.q[2 * (y * n_x + x) + 1] = 0.0 - 0.25 * index(y, n_y);
    }
  const auto q = problem.crystal.q;
  native::GeneralState state(std::move(problem));
  std::vector<Placed> samples;
  samples.reserve(modes);
  for (std::size_t mode = 0; mode < modes; ++mode)
    samples.emplace_back(2 * mode, 1, Complex(static_cast<double>(mode + 1)));
  state.set_initial(grid_state(modes, samples), {});
  // The columns whose x index is in `xs` and y index in `ys`, summed by hand.
  const auto held = [&](const std::vector<std::size_t>& xs,
                        const std::vector<std::size_t>& ys) {
    double sum = 0.0;
    for (const auto y : ys)
      for (const auto x : xs) {
        const auto value = static_cast<double>(y * n_x + x + 1);
        sum += value * value;
      }
    return sum;
  };
  std::vector<std::size_t> every_y(n_y);
  std::iota(every_y.begin(), every_y.end(), std::size_t{0});
  constexpr double inf = std::numeric_limits<double>::infinity();
  // (a) `[-0.5, 0.5)` in x: x columns 1 (on `x_lo`) and 0, not 8 (on `x_hi`).
  // (b) `[0.25, inf)`: the positive stored `q_x`, x columns 5 .. 8, not their mirrors
  //     1 .. 4 (which a pass reading `k = -q` would take).
  // (c) `x in [-1, 0.25), y in [-0.25, inf)`: x columns 0, 1, 2 and y columns 0, 1, 6
  //     .. 11; read with the axes swapped, y columns 0 .. 4 and x columns 0, 5 .. 8.
  ASSERT_EQ(q[std::size_t{2} * 1], -0.5);
  ASSERT_EQ(q[std::size_t{2} * 8], 0.5);
  const std::vector<double> regions{-0.5, 0.5, -inf, inf,  0.25,  inf,
                                    -inf, inf, -1.0, 0.25, -0.25, inf};
  const auto sums = sums_of(state, native::crystal_sum_regions, regions);
  ASSERT_EQ(sums.regions.size(), 3U * 3U);
  const double half_open = held({0, 1}, every_y);
  EXPECT_EQ(sums.regions[0 * 3 + 1], half_open);
  EXPECT_NE(half_open, held({0, 1, 8}, every_y));
  const double positive = held({5, 6, 7, 8}, every_y);
  EXPECT_EQ(sums.regions[1 * 3 + 1], positive);
  EXPECT_NE(positive, held({1, 2, 3, 4}, every_y));
  const double box = held({0, 1, 2}, {0, 1, 6, 7, 8, 9, 10, 11});
  EXPECT_EQ(sums.regions[2 * 3 + 1], box);
  EXPECT_NE(box, held({0, 5, 6, 7, 8}, {0, 1, 2, 3, 4}));
  for (std::size_t region = 0; region < 3; ++region) {
    EXPECT_EQ(sums.regions[region * 3], 0.0);
    EXPECT_EQ(sums.regions[region * 3 + 2], 0.0);
  }
  // `region_spectrum = K density regions`, region-major.
  const auto spectrum = evaluated(state, Stat::region_spectrum, modes, {}, regions);
  ASSERT_EQ(spectrum.size(), 9U);
  EXPECT_EQ(spectrum[1], 0.125 * half_open);
  EXPECT_EQ(spectrum[2 * 3 + 1], 0.125 * box);
}

// A window `[lo, hi)` gates a bin whose omega is `lo` in and one whose omega is `hi`
// out: on bins at omega 1, 2, 3 rad/s each holding `|a|^2 = 1`, the window `[2, 3)`
// reads bin 1 alone and `[1, 2)` bin 0 alone.
TEST(CrystalStatistics, TheWindowGateIsHalfOpen) {
  native::GeneralState state(native::test::crystal_statistics_problem());
  std::vector<Sample> samples;
  for (std::size_t branch = 0; branch < 2; ++branch)
    for (std::size_t bin = 0; bin < 3; ++bin)
      samples.emplace_back(branch, bin, Complex(1.0));
  state.set_initial(plane_wave_state(samples), {});
  EXPECT_EQ(evaluated(state, Stat::energy_window, 1, {2.0, 3.0}),
            (std::vector<double>{0.5 * 0.25, 0.5 * 0.25}));
  EXPECT_EQ(evaluated(state, Stat::energy_window, 1, {1.0, 2.0}),
            (std::vector<double>{0.5 * 0.0625, 0.5 * 0.0625}));
}

// Three windows, one bin each, branches of other content: `energy_window` is
// `(n_windows, 2)`, window-major, each value `K w_b |a_j(b)|^2`.
TEST(CrystalStatistics, TheWindowsArePackedWindowMajor) {
  native::GeneralState state(native::test::crystal_statistics_problem());
  state.set_initial(plane_wave_state({{0, 0, Complex(1.0)},
                                      {0, 1, Complex(2.0)},
                                      {0, 2, Complex(3.0)},
                                      {1, 0, Complex(4.0)},
                                      {1, 1, Complex(5.0)},
                                      {1, 2, Complex(6.0)}}),
                    {});
  EXPECT_EQ(evaluated(state, Stat::energy_window, 1, {1.0, 2.0, 2.0, 3.0, 3.0, 4.0}),
            (std::vector<double>{0.5 * (1.0 * 0.0625), 0.5 * (16.0 * 0.0625),
                                 0.5 * (4.0 * 0.25), 0.5 * (25.0 * 0.25),
                                 0.5 * (9.0 * 0.0625), 0.5 * (36.0 * 0.0625)}));
}

// Content at bins 0 and `n_omega - 1`: the beam spectrum there is `K density sum_j
// branches`, the density the plan's one value at every bin, no end-bin quarter.
TEST(CrystalStatistics, TheSpectralDensityIsAppliedAtEveryBin) {
  native::GeneralState state(native::test::crystal_statistics_problem());
  state.set_initial(
      plane_wave_state(
          {{0, 0, Complex(1.0)}, {1, 0, Complex(0.0, 1.0)}, {0, 2, Complex(2.0)}}),
      {});
  const std::vector<double> beam{0.5 * 0.25 * 2.0, 0.0, 0.5 * 0.25 * 4.0};
  EXPECT_EQ(evaluated(state, Stat::beam_spectrum, 1), beam);
  EXPECT_EQ(evaluated(state, Stat::spectral_flux, 1), beam);
  EXPECT_EQ(evaluated(state, Stat::branch_spectrum, 1),
            (std::vector<double>{0.125, 0.0, 0.5, 0.125, 0.0, 0.0}));
}

// Two columns, the second outside the product box; branch 0 holds `|a|^2` 1 and 9 at
// bin 1, branch 1 nothing: branch 0's share is `2.25 / (0.25 + 2.25)`, branch 1's
// exactly 0.
TEST(CrystalStatistics, TheMarginShareOfAnEmptyBranchIsZero) {
  auto problem = grid_problem(2, 1);
  problem.crystal.product_box = {1U, 0U};
  native::GeneralState state(std::move(problem));
  state.set_initial(grid_state(2, {{0, 1, Complex(1.0)}, {2, 1, Complex(3.0)}}), {});
  const auto share = evaluated(state, Stat::product_margin_share, 2);
  ASSERT_EQ(share.size(), 2U);
  const double outside = 0.25 * 9.0;
  EXPECT_EQ(share[0], outside / (0.25 + outside));
  EXPECT_EQ(share[1], 0.0);
}

// The evanescent cap acts on the in-band samples off the sample mask; its field rate
// `alpha_E` is a power rate `2 alpha_E`. Bin 1 is off the mask and in the band, bin 2
// off both: content written there past the load's mask (`overwrite_field`, as no march
// leaves it, on a host or a device build) gives `capped = w_1 (|a_0|^2 + |a_1|^2)` at
// bin 1 alone and the channel `K 2 alpha_E capped`.
TEST(CrystalStatistics, TheEvanescentChannelCarriesTwiceTheRate) {
  auto problem = native::test::crystal_statistics_problem();
  problem.grid.active_mask = {1U, 1U, 0U};
  problem.crystal.admitted = {1U, 0U, 0U};
  problem.crystal.prefactor[2] = Complex{};
  problem.crystal.field_map[1] = 0.0;
  native::GeneralState state(std::move(problem));
  state.set_initial(plane_wave_state({{0, 0, Complex(1.0)}}), {});
  state.overwrite_field(plane_wave_state({{0, 0, Complex(1.0)},
                                          {0, 1, Complex(1.0)},
                                          {1, 1, Complex(0.0, 2.0)},
                                          {0, 2, Complex(8.0)}}));
  const double capped = 0.25 * (1.0 + 4.0);
  const auto sums = sums_of(state, native::crystal_sum_capped);
  EXPECT_EQ(sums.capped, capped);
  const auto power = evaluated(state, Stat::absorbed_power, 1);
  ASSERT_EQ(power.size(), 5U);
  EXPECT_EQ(power[2], 0.5 * 2.0 * 200.0 * capped);
  EXPECT_EQ(power[0], 0.0);
  EXPECT_EQ(power[1], 0.0);
  EXPECT_EQ(power[3], 0.0);
  EXPECT_EQ(power[4], 0.0);
}

// The plane wave's one node is a one-by-one grid: its column weight (0.7 here, not 1)
// multiplies each whole-plane statistic that a column weight enters.
TEST(CrystalStatistics, OneNodeIsAOneByOneGrid) {
  auto problem = native::test::crystal_statistics_problem(0.7);
  problem.crystal.transverse_rate = {4.5};
  problem.crystal.spectral_rate = {0.0, 3.0, 0.0};
  native::GeneralState state(std::move(problem));
  state.set_initial(plane_wave_state({{0, 1, Complex(3.0, 4.0)}, {1, 1, Complex(1.0)}}),
                    {});
  const auto near = [](const std::vector<double>& found,
                       const std::vector<double>& expected) {
    ASSERT_EQ(found.size(), expected.size());
    for (std::size_t index = 0; index < found.size(); ++index) {
      EXPECT_NEAR(found[index], expected[index],
                  native::test::gamma(8) * std::abs(expected[index]))
          << index;
    }
  };
  const double zero = 0.7 * 25.0;
  const double one = 0.7 * 1.0;
  near(evaluated(state, Stat::branch_energy, 1),
       {0.5 * (zero * 0.25), 0.5 * (one * 0.25)});
  near(evaluated(state, Stat::beam_spectrum, 1), {0.0, 0.5 * 0.25 * (zero + one), 0.0});
  near(evaluated(state, Stat::absorbed_power, 1),
       {0.5 * ((zero + one) * (3.0 * 0.25)), 0.5 * (4.5 * (0.25 * (zero + one))), 0.0,
        0.0, 0.0});
}

// The transverse channel reads each column's own rate: a line of 16 columns of rates
// `1 + mode`, content in column 3 and four times it in its mirror 13. Read in reverse
// (column 3 taking column 12's rate) it differs by far more than its rounding.
TEST(CrystalStatistics, TheTransverseRateIsReadPerColumn) {
  constexpr std::size_t modes = 16;
  auto problem = grid_problem(modes, 1);
  for (std::size_t mode = 0; mode < modes; ++mode)
    problem.crystal.transverse_rate[mode] = 1.0 + static_cast<double>(mode);
  native::GeneralState state(std::move(problem));
  state.set_initial(
      grid_state(modes, {{2 * 3, 1, Complex(1.0)}, {2 * 13 + 1, 1, Complex(2.0)}}), {});
  const double right = 0.5 * (4.0 * 0.25 + 14.0 * (0.25 * 4.0));
  const double reversed = 0.5 * (13.0 * 0.25 + 3.0 * (0.25 * 4.0));
  // Premise: the reversed reading lies more than 1000 rounding bounds away.
  ASSERT_GT(right - reversed, 1000.0 * native::test::gamma(2 * modes) * right);
  const auto power = evaluated(state, Stat::absorbed_power, modes);
  ASSERT_EQ(power.size(), 5U);
  EXPECT_EQ(power[1], right);
}

// The whole-plane statistics' sums, with the weights bound, allocate nothing on the
// device or the host's Kokkos spaces at an evaluation (zero-byte scratch excepted):
// their views are the workspace's, sized at setup.
TEST(CrystalStatistics, ASumEvaluationAllocatesNothing) {
  native::GeneralState state(native::test::crystal_statistics_problem());
  state.set_initial(plane_wave_state({{0, 1, Complex(1.0)}, {1, 2, Complex(2.0)}}), {});
  const auto plan = grid_plan(
      {Stat::energy, Stat::branch_energy, Stat::energy_window, Stat::beam_spectrum,
       Stat::spectral_flux, Stat::branch_spectrum, Stat::region_spectrum,
       Stat::product_margin_share, Stat::absorbed_power},
      1, {1.0, 3.0, 2.0, 4.0}, {-1.0, 1.0, -1.0, 1.0, 0.0, 1.0, 0.0, 1.0});
  const auto first = native::statistics::evaluate(state, plan, 0.0);
  const auto previous = Kokkos::Tools::Experimental::get_callbacks();
  allocated_bytes.clear();
  Kokkos::Tools::Experimental::set_allocate_data_callback(
      [](Kokkos::Profiling::SpaceHandle /*space*/, const char* /*label*/,
         const void* /*pointer*/, const std::uint64_t size) {
        if (size > 0)
          allocated_bytes.push_back(size);
      });
  const auto again = native::statistics::evaluate(state, plan, 0.0);
  Kokkos::Tools::Experimental::set_callbacks(previous);
  // Bit for bit: the same state, workspace and partition, and no transform plan enters.
  EXPECT_EQ(again, first);
  EXPECT_EQ(again.size(), plan.packed_size());
  EXPECT_TRUE(allocated_bytes.empty()) << allocated_bytes.size() << " allocations";
}

// The sums are one pass a call (the counter), formed only for the parts asked, at the
// bin weights the plan bound: refused before any are bound, and refused at others.
TEST(CrystalStatistics, TheSumsAreOnePassAtTheBoundWeights) {
  native::GeneralState state(native::test::crystal_statistics_problem());
  state.set_initial(plane_wave_state({{0, 1, Complex(1.0)}}), {});
  const auto weights = native::test::crystal_bin_weights();
  EXPECT_THROW(static_cast<void>(state.crystal_sums(native::crystal_sum_branches,
                                                    weights, std::span<double>{})),
               std::logic_error);
  state.crystal_weights(0.5, weights);
  const std::vector<double> other{0.25, 0.25, 0.25};
  EXPECT_THROW(static_cast<void>(state.crystal_sums(native::crystal_sum_branches, other,
                                                    std::span<double>{})),
               std::invalid_argument);
  EXPECT_EQ(state.crystal_counters().sums, 0U);
  const auto branches =
      state.crystal_sums(native::crystal_sum_branches, weights, std::span<double>{});
  EXPECT_EQ(state.crystal_counters().sums, 1U);
  EXPECT_EQ(branches.branches.size(), 6U);
  EXPECT_TRUE(branches.regions.empty());
  EXPECT_TRUE(branches.columns.empty());
  EXPECT_EQ(branches.capped, 0.0);
  const auto columns =
      state.crystal_sums(native::crystal_sum_columns, weights, std::span<double>{});
  EXPECT_EQ(state.crystal_counters().sums, 2U);
  EXPECT_TRUE(columns.branches.empty());
  EXPECT_EQ(columns.columns, (std::vector<double>{0.25, 0.0}));
}

// Through the crystal plan, every whole-plane statistic is evaluated, in the plan's
// order and widths, from one pass of the sums; the energy alone takes its own
// reduction and no pass of the sums.
TEST(CrystalStatistics, EvaluationTakesOnePassForTheWholePlaneStatistics) {
  native::GeneralState state(native::test::crystal_statistics_problem());
  state.set_initial(plane_wave_state({{0, 1, Complex(1.0)}, {1, 1, Complex(2.0)}}), {});
  const auto energy =
      native::statistics::evaluate(state, grid_plan({Stat::energy}, 1), 0.0);
  EXPECT_EQ(energy, (std::vector<double>{0.5 * (0.25 * 1.0 + 0.25 * 4.0)}));
  EXPECT_EQ(state.crystal_counters().sums, 0U);
  const auto plan = grid_plan({Stat::absorbed_power, Stat::energy, Stat::branch_energy,
                               Stat::energy_window, Stat::beam_spectrum,
                               Stat::spectral_flux, Stat::branch_spectrum,
                               Stat::region_spectrum, Stat::product_margin_share},
                              1, {1.0, 3.0}, {-1.0, 1.0, -1.0, 1.0});
  const auto packed = native::statistics::evaluate(state, plan, 0.0);
  EXPECT_EQ(state.crystal_counters().sums, 1U);
  ASSERT_EQ(packed.size(), plan.packed_size());
  ASSERT_EQ(packed.size(), 5U + 1U + 2U + 2U + 3U + 3U + 6U + 3U + 2U);
  // The energy after the five channels, then branch_energy; bit for bit, as the same
  // reduction of the same state (no transform plan enters).
  EXPECT_EQ(packed[5], energy[0]);
  EXPECT_EQ(packed[6], 0.5 * (1.0 * 0.25));
  EXPECT_EQ(packed[7], 0.5 * (4.0 * 0.25));
}

// The statistics' row holds the shared weights (the bin weights on the device and as
// given, the column weights on the device: `8 (n_modes + 2 n_omega)` bytes) and the
// sums' views on the device: the stored `q` `(n_modes, 2)`, the branch sums `(2,
// n_omega)`, one region's row `(n_omega)` and the column sums `(n_modes, 2)`, `8 (4
// n_modes + 3 n_omega)` bytes, and the absorbed-energy account's own numbers while a
// run keeps one (none here: no account is bound). Zero on another route.
TEST(CrystalStatistics, TheSumsViewsAreCountedInTheStatisticsRow) {
  const auto row = [](const std::size_t modes, const std::size_t n_omega) {
    return 8U * (modes + 2U * n_omega) + 8U * (4U * modes + 3U * n_omega);
  };
  const native::GeneralState plane_wave(native::test::crystal_statistics_problem());
  EXPECT_EQ(plane_wave.memory_ledger().at("crystal_statistics"), row(1, 3));
  const native::GeneralState plane(grid_problem(4, 4));
  EXPECT_EQ(plane.memory_ledger().at("crystal_statistics"), row(16, 3));
  const native::GeneralState other(
      native::test::general_problem(native::FieldFamily::field_real));
  EXPECT_EQ(other.memory_ledger().at("crystal_statistics"), 0U);
}

// A run's start refuses by name, before anything is loaded, a plan of a statistic
// outside the crystal route's set and a plan of another route, in either of its two
// plans. A plan built from solprop's values is checked as it is built, which refuses
// the first already; a plan built here reaches the start.
TEST(CrystalStatistics, AStartRefusesAPlanOutsideTheRoutesSet) {
  using native::statistics::Plan;
  using native::statistics::Stat;
  native::Workspace workspace(native::test::crystal_statistics_problem());
  auto outside = native::test::crystal_statistics_plan({Stat::fwhm_t});
  auto other = native::test::crystal_statistics_plan({Stat::energy});
  other.route = native::statistics::Route::modal;
  const std::string tail =
      " is not run on the crystal route by solprop-native (solprop "
      "SEP 8 section 11): it is refused on this crystal problem";
  const std::vector<std::pair<Plan, std::string>> cases{
      {outside, "the statistic `fwhm_t`" + tail},
      {other, "a statistics plan of another route" + tail},
  };
  for (const auto& [plan, expected] : cases) {
    for (const bool rows : {false, true}) {
      SCOPED_TRACE(expected + (rows ? " (rows)" : " (planes)"));
      native::RunStart start;
      auto held = std::make_shared<const Plan>(plan);
      if (rows) {
        start.row_statistics = std::move(held);
      } else {
        start.plane_statistics = std::move(held);
      }
      try {
        static_cast<void>(workspace.start(std::move(start)));
        ADD_FAILURE() << "the start ran";
      } catch (const std::invalid_argument& error) {
        EXPECT_EQ(std::string(error.what()), expected);
      }
    }
  }
}

} // namespace
