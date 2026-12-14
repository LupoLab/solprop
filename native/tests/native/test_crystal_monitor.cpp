// SPDX-FileCopyrightText: 2026 John C. Travers and contributors
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The crystal route's boundary monitor (solprop SEP 8 section 6.5) on a plane-wave
// state built in C++: not built yet, so a bind, a reading, the power and the analytic
// flux are each refused by the workspace's wording for a monitor on a crystal problem,
// the analytic flux through the crystal plan too.

#include "crystal_problems.hpp"
#include "solprop_native/general/general_state.hpp"
#include "solprop_native/session/statistics_plan.hpp"

#include <gtest/gtest.h>

#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace native = solprop_native;

TEST(CrystalMonitor, TheMonitorIsRefusedByNameUntilBuilt) {
  native::GeneralState state(native::test::crystal_statistics_problem());
  state.set_initial(std::vector<native::Complex>(6, native::Complex(1.0)), {});
  state.crystal_weights(0.5, native::test::crystal_bin_weights());
  const std::vector<std::function<void()>> calls{
      [&] { state.bind_monitor({1.0, 1.0, 1.0, 0.0}, {1.0}); },
      [&] { static_cast<void>(state.monitor_reading()); },
      [&] { static_cast<void>(state.crystal_monitor_power()); },
      [&] { static_cast<void>(state.crystal_analytic_flux()); },
  };
  for (std::size_t index = 0; index < calls.size(); ++index) {
    SCOPED_TRACE(index);
    try {
      calls[index]();
      ADD_FAILURE() << "the crystal route's monitor ran";
    } catch (const std::invalid_argument& error) {
      EXPECT_NE(std::string(error.what())
                    .find("a boundary monitor is not run on the "
                          "crystal route"),
                std::string::npos)
          << error.what();
    }
  }
  EXPECT_EQ(state.crystal_counters().monitor_powers, 0U);
}

// Evaluated through the crystal plan, the analytic flux is refused by the monitor's
// name until the monitor is built.
TEST(CrystalMonitor, EvaluationRefusesTheAnalyticFluxByName) {
  native::GeneralState state(native::test::crystal_statistics_problem());
  state.set_initial(std::vector<native::Complex>(6, native::Complex(1.0)), {});
  try {
    static_cast<void>(
        native::statistics::evaluate(state,
                                     native::test::crystal_statistics_plan(
                                         {native::statistics::Stat::analytic_flux}),
                                     0.0));
    ADD_FAILURE() << "the analytic flux was evaluated";
  } catch (const std::invalid_argument& error) {
    EXPECT_EQ(std::string(error.what()),
              "a boundary monitor is not run on the crystal route by solprop-native "
              "(solprop SEP 8 section 11): it is refused on this crystal problem");
  }
}

} // namespace
