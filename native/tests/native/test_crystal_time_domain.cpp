// SPDX-FileCopyrightText: 2026 John C. Travers and contributors
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The crystal route's time-domain statistics (solprop SEP 8 section 6.5): the power
// rows whose maxima are peak_power, peak_power_window and peak_power_total. Laid and
// not built: the rows and a bind of a plan that asks for one of the three are refused
// by name, a plan that asks for none binds nothing, and nothing is counted.

#include "crystal_problems.hpp"
#include "solprop_native/general/general_state.hpp"
#include "solprop_native/session/statistics_plan.hpp"

#include <gtest/gtest.h>

#include <complex>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace native = solprop_native;
using native::Complex;
using native::statistics::Stat;

TEST(CrystalTimeDomain, ThePowerRowsAreRefusedByNameUntilBuilt) {
  native::GeneralState state(native::test::crystal_statistics_problem());
  state.set_initial(std::vector<Complex>(6, Complex(1.0)), {});
  const std::string refusal =
      "the power rows of the time-domain statistics (peak_power, peak_power_window, "
      "peak_power_total) is not run on the crystal route by solprop-native (solprop "
      "SEP 8 section 11): it is refused on this crystal problem";
  try {
    static_cast<void>(state.crystal_power_rows());
    ADD_FAILURE() << "the power rows were formed";
  } catch (const std::invalid_argument& error) {
    EXPECT_EQ(std::string(error.what()), refusal);
  }
  try {
    state.crystal_bind_time_domain(
        native::test::crystal_statistics_plan({Stat::energy, Stat::peak_power}));
    ADD_FAILURE() << "a time-domain statistic was bound";
  } catch (const std::invalid_argument& error) {
    EXPECT_EQ(std::string(error.what()), refusal);
  }
  EXPECT_NO_THROW(state.crystal_bind_time_domain(
      native::test::crystal_statistics_plan({Stat::energy})));
  EXPECT_EQ(state.memory_ledger().at("crystal_time_domain"), 0U);
  EXPECT_EQ(state.crystal_passes().time_domain, 0U);
}

} // namespace
