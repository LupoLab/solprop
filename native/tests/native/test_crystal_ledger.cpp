// SPDX-FileCopyrightText: 2026 John C. Travers and contributors
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The crystal route's absorbed-energy account (solprop SEP 8 section 6.5) on a
// plane-wave state built in C++: not built yet, so it cannot be kept and its readings
// are refused by name, through the crystal plan too; an account not kept leaves the
// load and the finish as they were.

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

TEST(CrystalLedger, TheAccountIsRefusedByNameUntilBuilt) {
  native::GeneralState state(native::test::crystal_statistics_problem());
  const std::vector<native::Complex> field(6, native::Complex(1.0));
  state.crystal_weights(0.5, native::test::crystal_bin_weights());
  // Not kept: the load and a finish run as on any crystal problem.
  EXPECT_NO_THROW(state.crystal_account_bind(false));
  state.set_initial(field, {});
  state.finish(0.1);
  const std::vector<std::function<void()>> calls{
      [&] { state.crystal_account_bind(true); },
      [&] { static_cast<void>(state.crystal_absorber_powers()); },
      [&] { static_cast<void>(state.crystal_absorbed_energy()); },
      [&] { static_cast<void>(state.crystal_account()); },
  };
  for (std::size_t index = 0; index < calls.size(); ++index) {
    SCOPED_TRACE(index);
    try {
      calls[index]();
      ADD_FAILURE() << "the crystal route's account ran";
    } catch (const std::invalid_argument& error) {
      EXPECT_NE(std::string(error.what())
                    .find("the crystal route's absorbed-energy "
                          "account is not run on the crystal route"),
                std::string::npos)
          << error.what();
    }
  }
  EXPECT_EQ(state.crystal_counters().account_terms, 0U);
}

// Evaluated through the crystal plan, the absorbed energy is refused by the account's
// name until the account is built.
TEST(CrystalLedger, EvaluationRefusesTheAbsorbedEnergyByName) {
  native::GeneralState state(native::test::crystal_statistics_problem());
  state.set_initial(std::vector<native::Complex>(6, native::Complex(1.0)), {});
  try {
    static_cast<void>(
        native::statistics::evaluate(state,
                                     native::test::crystal_statistics_plan(
                                         {native::statistics::Stat::absorbed_energy}),
                                     0.0));
    ADD_FAILURE() << "the absorbed energy was evaluated";
  } catch (const std::invalid_argument& error) {
    EXPECT_EQ(std::string(error.what()),
              "the crystal route's absorbed-energy account is not run on the crystal "
              "route by solprop-native (solprop SEP 8 section 11): it is refused on "
              "this crystal problem");
  }
}

} // namespace
