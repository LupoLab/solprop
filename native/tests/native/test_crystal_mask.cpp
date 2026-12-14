// SPDX-FileCopyrightText: 2026 John C. Travers and contributors
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The crystal route's mask shares (solprop SEP 8 section 6.5): the four class sums of
// the mask's pass. Laid and not built: the sums are refused by name, and a refused
// pass counts nothing.

#include "crystal_problems.hpp"
#include "solprop_native/general/general_state.hpp"

#include <gtest/gtest.h>

#include <complex>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace native = solprop_native;
using native::Complex;

TEST(CrystalMask, TheClassSumsAreRefusedByNameUntilBuilt) {
  native::GeneralState state(native::test::crystal_statistics_problem());
  state.set_initial(std::vector<Complex>(6, Complex(1.0)), {});
  try {
    static_cast<void>(state.crystal_mask_sums());
    ADD_FAILURE() << "the mask's class sums were formed";
  } catch (const std::invalid_argument& error) {
    EXPECT_EQ(std::string(error.what()),
              "the mask's class sums of the statistic `mask_shares` are not run on the "
              "crystal route by solprop-native yet");
  }
  EXPECT_EQ(state.crystal_passes().mask, 0U);
}

} // namespace
