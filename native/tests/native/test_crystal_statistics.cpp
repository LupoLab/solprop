// SPDX-FileCopyrightText: 2026 John C. Travers and contributors
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The crystal route's whole-plane statistics (solprop SEP 8 section 6.5) on a
// plane-wave state built in C++: the energy `K sum w_c w_b |a|^2` against hand values,
// applying the bin weights it is given (an end bin counts a quarter of an interior
// bin on the field grid) and the mode's column weight, and allocating nothing at an
// evaluation; the whole-plane sums refused by name until they are built, through the
// state and through the crystal plan; and a run's start refusing by name a plan of a
// statistic outside the route's set or of another route.

#include "crystal_problems.hpp"
#include "solprop_native/general/general_state.hpp"
#include "solprop_native/session/statistics_plan.hpp"
#include "solprop_native/workspace/run_records.hpp"
#include "solprop_native/workspace/workspace.hpp"

#include <Kokkos_Core.hpp>
#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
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

// The whole-plane sums are not built yet: refused by name on a crystal problem.
TEST(CrystalStatistics, TheSumsAreRefusedByNameUntilBuilt) {
  native::GeneralState state(native::test::crystal_statistics_problem());
  state.set_initial(plane_wave_state({{0, 1, Complex(1.0)}}), {});
  const auto weights = native::test::crystal_bin_weights();
  try {
    static_cast<void>(
        state.crystal_sums(native::crystal_sum_branches, weights, std::span<double>{}));
    ADD_FAILURE() << "the crystal route's sums were formed";
  } catch (const std::invalid_argument& error) {
    EXPECT_NE(
        std::string(error.what()).find("the crystal route's whole-plane statistics"),
        std::string::npos)
        << error.what();
  }
  EXPECT_EQ(state.crystal_counters().sums, 0U);
}

// Evaluated through the crystal plan, the whole-plane statistics are refused by the
// same name until they are built.
TEST(CrystalStatistics, EvaluationRefusesTheWholePlaneStatisticsByName) {
  using native::statistics::Stat;
  native::GeneralState state(native::test::crystal_statistics_problem());
  state.set_initial(std::vector<Complex>(6, Complex(1.0)), {});
  for (const auto stat : {Stat::branch_energy, Stat::absorbed_power}) {
    SCOPED_TRACE(native::statistics::statistic_name(stat));
    try {
      static_cast<void>(native::statistics::evaluate(
          state, native::test::crystal_statistics_plan({stat}), 0.0));
      ADD_FAILURE() << "a whole-plane statistic was evaluated";
    } catch (const std::invalid_argument& error) {
      EXPECT_EQ(std::string(error.what()),
                "the crystal route's whole-plane statistics is not run on the crystal "
                "route by solprop-native (solprop SEP 8 section 11): it is refused on "
                "this crystal problem");
    }
  }
}

// A run's start refuses by name, before anything is loaded, a plan of a statistic
// outside the crystal route's set and a plan of another route, in either of its two
// plans. A plan built from solprop's values is checked as it is built, which refuses
// the first already; a plan built here reaches the start.
TEST(CrystalStatistics, AStartRefusesAPlanOutsideTheRoutesSet) {
  using native::statistics::Plan;
  using native::statistics::Stat;
  native::Workspace workspace(native::test::crystal_statistics_problem());
  auto outside = native::test::crystal_statistics_plan({Stat::peak_power});
  auto other = native::test::crystal_statistics_plan({Stat::energy});
  other.route = native::statistics::Route::modal;
  const std::string tail =
      " is not run on the crystal route by solprop-native (solprop "
      "SEP 8 section 11): it is refused on this crystal problem";
  const std::vector<std::pair<Plan, std::string>> cases{
      {outside, "the statistic `peak_power`" + tail},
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
