// SPDX-FileCopyrightText: 2026 John C. Travers and contributors
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The general state's checks of a crystal problem (solprop SEP 8, `Problem::Crystal`)
// that Python cannot reach, because `Problem::validate` refuses a bound array of the
// wrong shape first: each crystal array's extent and the counts that size them, on a
// problem built in C++, which records no shapes. A whole plane-wave problem passes
// every check up to the refusal of the crystal stage, which native does not run yet.

#include "general_problems.hpp"
#include "solprop_native/general/general_state.hpp"
#include "solprop_native/problem/problem.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <functional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace native = solprop_native;
using native::Complex;

// A plane-wave crystal problem on three bins, the last outside the active band: one
// column of two branches, the field map's x component on branch 0 where admitted.
native::Problem crystal_problem() {
  auto problem = native::test::base_problem(native::FieldFamily::field_real);
  problem.dims.n_pol_state = 2;
  problem.spatial.n_x = 1;
  problem.spatial.n_y = 1;
  problem.grid.active_mask = {1U, 1U, 0U};
  problem.grid.norm_mask = {1U, 1U, 0U};
  problem.grid.time_window_derivative.clear();
  problem.linear.phi_terms.clear();
  problem.linear.prefactor_terms.clear();
  problem.transform.synthesis = 0.0;
  problem.transform.projection = 0.0;
  problem.kerr = {};
  auto& crystal = problem.crystal;
  crystal.enabled = true;
  crystal.epsilon0 = 8.8541878128e-12;
  crystal.field_map.assign(std::size_t{3} * 2 * 3, 0.0);
  crystal.field_map[0] = 1.0;
  crystal.field_map[1] = 1.0;
  crystal.phi.assign(std::size_t{2} * 3, Complex(-1.0, 2.0));
  crystal.prefactor = {Complex(0.0, -1.0), Complex(0.0, -2.0), Complex{}};
  crystal.admitted = {1U, 1U, 0U};
  crystal.d_lab.assign(18, 1e-12);
  crystal.column_weight = {1.0};
  crystal.node_rate = {0.0};
  return problem;
}

// The message the general state's construction refuses `problem` with.
std::string refusal(native::Problem problem) {
  try {
    const native::GeneralState state(std::move(problem));
  } catch (const std::invalid_argument& error) {
    return error.what();
  }
  return "built";
}

TEST(CrystalChecks, APlaneWaveProblemPassesEveryCheckUpToTheStage) {
  const auto found = refusal(crystal_problem());
  EXPECT_NE(found.find("this crystal problem passes its checks"), std::string::npos)
      << found;
}

TEST(CrystalChecks, EachArrayIsHeldToItsExtentByName) {
  const std::vector<std::pair<std::function<void(native::Problem&)>, std::string>>
      cases{
          {[](native::Problem& p) { p.crystal.field_map.pop_back(); },
           "crystal.field_map holds 17 values, not 18 (n_modes, 3, 2, n_omega)"},
          {[](native::Problem& p) { p.crystal.phi.pop_back(); },
           "crystal.phi holds 5 values, not 6 (n_modes, 2, n_omega)"},
          {[](native::Problem& p) { p.crystal.prefactor.pop_back(); },
           "crystal.prefactor holds 2 values, not 3 (n_omega)"},
          {[](native::Problem& p) { p.crystal.admitted.pop_back(); },
           "crystal.admitted holds 2 values, not 3 (n_modes, n_omega)"},
          {[](native::Problem& p) { p.crystal.d_lab.pop_back(); },
           "crystal.d_lab holds 17 values, not 18 (3, 6)"},
          {[](native::Problem& p) { p.crystal.column_weight.push_back(1.0); },
           "crystal.column_weight holds 2 values, not 1 (n_modes)"},
          {[](native::Problem& p) { p.crystal.node_rate.clear(); },
           "crystal.node_rate holds 0 values, not 1 (n_nodes)"},
          {[](native::Problem& p) { p.grid.active_mask.pop_back(); },
           "grid.active_mask holds 2 values, not 3 (n_omega)"},
          {[](native::Problem& p) { p.grid.omega_window.pop_back(); },
           "grid.omega_window holds 2 values, not 3 (n_omega)"},
          {[](native::Problem& p) { p.grid.time_window.pop_back(); },
           "grid.time_window holds 7 values, not 8 (n_to)"},
          {[](native::Problem& p) { p.dims.n_omega = 0; }, "dims.n_omega = 0"},
          {[](native::Problem& p) { p.dims.n_modes = 0; }, "dims.n_modes = 0"},
  };
  for (const auto& [spoil, message] : cases) {
    auto problem = crystal_problem();
    spoil(problem);
    const auto found = refusal(std::move(problem));
    EXPECT_NE(found.find(message), std::string::npos) << found;
  }
}

} // namespace
