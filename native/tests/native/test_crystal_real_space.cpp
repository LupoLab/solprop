// SPDX-FileCopyrightText: 2026 John C. Travers and contributors
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The crystal route's real-space statistics (solprop SEP 8 section 6.5): the on-axis
// rows (on_axis_intensity, on_axis_spectrum) and the nodes' partials (peak_intensity,
// beam_radius, fwhm_r). Laid and not built: the rows, the partials and a bind of a
// plan that asks for one of the five are refused by name, and a crystal plan takes no
// fluence width rule.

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

TEST(CrystalRealSpace, TheRowsAndPartialsAreRefusedByNameUntilBuilt) {
  native::GeneralState state(native::test::crystal_statistics_problem());
  state.set_initial(std::vector<Complex>(6, Complex(1.0)), {});
  const std::string tail = " is not run on the crystal route by solprop-native "
                           "(solprop SEP 8 section 11): it is refused on this crystal "
                           "problem";
  const std::string on_axis = "the on-axis rows of the real-space statistics "
                              "(on_axis_intensity, on_axis_spectrum)" +
                              tail;
  const std::string nodes = "the node partials of the real-space statistics "
                            "(peak_intensity, beam_radius, fwhm_r)" +
                            tail;
  const auto refused = [](const auto& call, const std::string& expected) {
    try {
      call();
      ADD_FAILURE() << "ran: " << expected;
    } catch (const std::invalid_argument& error) {
      EXPECT_EQ(std::string(error.what()), expected);
    }
  };
  refused([&] { static_cast<void>(state.crystal_on_axis_rows()); }, on_axis);
  refused([&] { static_cast<void>(state.crystal_on_axis_power()); }, on_axis);
  refused([&] { static_cast<void>(state.crystal_node_partials()); }, nodes);
  refused(
      [&] {
        state.crystal_bind_real_space(
            native::test::crystal_statistics_plan({Stat::on_axis_spectrum}));
      },
      on_axis);
  refused(
      [&] {
        state.crystal_bind_real_space(
            native::test::crystal_statistics_plan({Stat::peak_intensity}));
      },
      nodes);
  EXPECT_NO_THROW(state.crystal_bind_real_space(
      native::test::crystal_statistics_plan({Stat::energy})));
  EXPECT_EQ(state.memory_ledger().at("crystal_real_space"), 0U);
  // No fluence width rule is taken on the crystal route yet.
  auto plan = native::test::crystal_statistics_plan({Stat::energy});
  plan.widths = native::statistics::Widths::plane;
  refused([&] { plan.validate(); },
          "a fluence width rule is not run on the crystal route by solprop-native: "
          "widths = 4");
}

} // namespace
