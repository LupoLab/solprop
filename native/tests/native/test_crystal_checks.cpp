// SPDX-FileCopyrightText: 2026 John C. Travers and contributors
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The general state's checks of a crystal problem (solprop SEP 8, `Problem::Crystal`)
// that Python cannot reach, because `Problem::validate` refuses a bound array of the
// wrong shape first: each crystal array's extent and the counts that size them, on a
// problem built in C++, which records no shapes. A whole plane-wave problem passes
// every check and builds; the arrays of a group the route does not run, and a march
// that elides its stage register, are refused by name; so are an operator that grows
// off the sample mask and a node collar's rate that is negative, not finite or on the
// plane wave, each value printed by name on every platform. After upload the host
// keeps the column weights alone of the group's arrays.

#include "general_problems.hpp"
#include "solprop_native/general/general_state.hpp"
#include "solprop_native/problem/problem.hpp"
#include "solprop_native/response/crystal.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <map>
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

TEST(CrystalChecks, APlaneWaveProblemPassesEveryCheckAndBuilds) {
  EXPECT_EQ(refusal(crystal_problem()), "built");
}

TEST(CrystalChecks, ADisabledGroupsArraysAndAnElidedRegisterAreRefusedByName) {
  const std::vector<std::pair<std::function<void(native::Problem&)>, std::string>>
      cases = {
          {[](native::Problem& p) { p.plasma.rate_coefficients = {1.0}; },
           "(plasma.rate_coefficients size = 1)"},
          {[](native::Problem& p) { p.plasma.channel_parameters = {1.0}; },
           "(plasma.channel_parameters size = 1)"},
          {[](native::Problem& p) { p.plasma.channel_coefficients = {1.0}; },
           "(plasma.channel_coefficients size = 1)"},
          {[](native::Problem& p) { p.plasma.envelope_rule_nodes = {1.0}; },
           "(plasma.envelope_rule_nodes size = 1)"},
          {[](native::Problem& p) { p.plasma.envelope_rule_weights = {1.0}; },
           "(plasma.envelope_rule_weights size = 1)"},
          {[](native::Problem& p) { p.plasma.envelope_drude_factor = {1.0}; },
           "(plasma.envelope_drude_factor size = 1)"},
          {[](native::Problem& p) { p.plasma.envelope_loss_factor = {Complex{}}; },
           "(plasma.envelope_loss_factor size = 1)"},
          {[](native::Problem& p) { p.raman.undamped = {1.0}; },
           "(raman.undamped size = 1)"},
          {[](native::Problem& p) { p.raman.tensor_weights = {1.0}; },
           "(raman.tensor_weights size = 1)"},
          {[](native::Problem& p) { p.raman.row_component = {1.0}; },
           "(raman.row_component size = 1)"},
          {[](native::Problem& p) { p.raman.component_fraction = {1.0}; },
           "(raman.component_fraction size = 1)"},
          {[](native::Problem& p) { p.stepper.low_storage_stage_register = false; },
           "(stepper.low_storage_stage_register = false)"},
  };
  for (const auto& [spoil, message] : cases) {
    auto problem = crystal_problem();
    spoil(problem);
    const auto found = refusal(std::move(problem));
    EXPECT_NE(found.find("the native crystal route does not run "), std::string::npos)
        << found;
    EXPECT_NE(found.find(message), std::string::npos) << found;
  }
}

// The state's own dense extension, below the workspace's refusals of dense output: a
// crystal state refuses it by name before it reads the weights.
TEST(CrystalChecks, TheStateRefusesADenseExtensionByName) {
  native::GeneralState state(crystal_problem());
  try {
    state.rk_dense_allocate(std::vector<double>(7, 0.0));
    FAIL() << "a crystal state allocated a dense extension";
  } catch (const std::invalid_argument& error) {
    const std::string found = error.what();
    EXPECT_NE(found.find("a Runge-Kutta march's dense extension is not run on the "
                         "crystal route by solprop-native"),
              std::string::npos)
        << found;
  }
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
          {[](native::Problem& p) { p.dims.n_modes = 0; },
           "a crystal problem needs columns: dims.n_modes = 0"},
  };
  for (const auto& [spoil, message] : cases) {
    auto problem = crystal_problem();
    spoil(problem);
    const auto found = refusal(std::move(problem));
    EXPECT_NE(found.find(message), std::string::npos) << found;
  }
}

// Off the sample mask the stage input and the whole step's propagator multiply by
// exp(+delta D), delta = z1 - z0 > 0, which overflows for Re D > 0 and meets a zero
// there (exp(-delta D) acts on the mask only): an operator that grows off the mask is
// refused by its column, branch and bin. On the mask, and at a real part of zero, it is
// admitted.
TEST(CrystalChecks, AGrowingOperatorOffTheMaskIsRefusedByName) {
  const std::vector<std::pair<std::function<void(native::Problem&)>, std::string>>
      cases{
          {[](native::Problem& p) { p.crystal.phi[2] = Complex(1.0, 2.0); },
           "crystal.phi must have a real part that is not positive off the sample "
           "mask: crystal.phi[0, 0, 2] = (1, 2)"},
          {[](native::Problem& p) { p.crystal.phi[5] = Complex(1e-300, 0.0); },
           "crystal.phi must have a real part that is not positive off the sample "
           "mask: crystal.phi[0, 1, 2] = (1e-300, 0)"},
          {[](native::Problem& p) { p.crystal.phi[1] = Complex(1.0, 2.0); }, "built"},
          {[](native::Problem& p) { p.crystal.phi[4] = Complex(1.0, 0.0); }, "built"},
          {[](native::Problem& p) { p.crystal.phi[5] = Complex(0.0, 2.0); }, "built"},
          {[](native::Problem& p) { p.crystal.phi[2] = Complex(-0.0, 2.0); }, "built"},
  };
  for (const auto& [spoil, message] : cases) {
    auto problem = crystal_problem();
    spoil(problem);
    const auto found = refusal(std::move(problem));
    if (message == "built")
      EXPECT_EQ(found, "built");
    else
      EXPECT_NE(found.find(message), std::string::npos) << found;
  }
}

// The node collar's power rate: one entry a node, finite and not negative, and on the
// plane wave, which has no transverse extent to absorb at, exactly zero. A value that
// is not finite prints by name, a NaN of either sign as nan.
TEST(CrystalChecks, TheNodeRateIsHeldToItsSizeSignAndFiniteness) {
  constexpr double inf = std::numeric_limits<double>::infinity();
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const std::vector<std::pair<std::vector<double>, std::string>> cases{
      {{}, "crystal.node_rate holds 0 values, not 1 (n_nodes)"},
      {{0.0, 0.0}, "crystal.node_rate holds 2 values, not 1 (n_nodes)"},
      {{-1.0},
       "crystal.node_rate must be finite and not negative: crystal.node_rate[0] = -1"},
      {{inf},
       "crystal.node_rate must be finite and not negative: crystal.node_rate[0] = inf"},
      {{-inf},
       "crystal.node_rate must be finite and not negative: crystal.node_rate[0] = "
       "-inf"},
      {{nan},
       "crystal.node_rate must be finite and not negative: crystal.node_rate[0] = nan"},
      {{std::copysign(nan, -1.0)},
       "crystal.node_rate must be finite and not negative: crystal.node_rate[0] = nan"},
      {{250.0}, "the plane wave has no node collar: crystal.node_rate[0] = 250"},
      {{-0.0}, "built"},
  };
  for (const auto& [rate, message] : cases) {
    auto problem = crystal_problem();
    problem.crystal.node_rate = rate;
    const auto found = refusal(std::move(problem));
    if (message == "built")
      EXPECT_EQ(found, "built");
    else
      EXPECT_NE(found.find(message), std::string::npos) << found;
  }
}

// The bytes `values` gains when `spare` more values than it holds are reserved.
template <typename Value>
std::size_t reserve_spare(std::vector<Value>& values, const std::size_t spare) {
  const auto before = values.capacity();
  values.reserve(values.size() + spare);
  return (values.capacity() - before) * sizeof(Value);
}

// Of the crystal group's host arrays the workspace keeps the column weights alone
// after upload, and counts them with the problem's other host copies
// (`host_problem_arrays`); the crystal tables' row holds the source's Views only.
// Spare capacity reserved on an array before construction moves into the workspace
// with it: it shows in `host_problem_arrays` for the column weights and in no row for
// an array released at upload. A build that kept the node collar's rates or the
// laboratory tensor would count their capacity there.
TEST(CrystalChecks, TheHostKeepsOnlyTheColumnWeightsAfterUpload) {
  constexpr std::size_t spare = 1000;
  const auto ledger_of = [](native::Problem built) {
    const native::GeneralState state(std::move(built));
    return state.memory_ledger();
  };
  const auto plain = ledger_of(crystal_problem());
  // The crystal tables' row is the source's own.
  EXPECT_EQ(
      plain.at("crystal_tables"),
      native::CrystalSource(crystal_problem()).memory_ledger().at("crystal_tables"));
  struct Case {
    const char* name;
    std::function<std::size_t(native::Problem&)> reserve;
    bool kept;
  };
  const std::vector<Case> cases{
      {.name = "column_weight",
       .reserve =
           [](native::Problem& p) {
             return reserve_spare(p.crystal.column_weight, spare);
           },
       .kept = true},
      {.name = "node_rate",
       .reserve =
           [](native::Problem& p) { return reserve_spare(p.crystal.node_rate, spare); },
       .kept = false},
      {.name = "d_lab",
       .reserve =
           [](native::Problem& p) { return reserve_spare(p.crystal.d_lab, spare); },
       .kept = false},
      {.name = "field_map",
       .reserve =
           [](native::Problem& p) { return reserve_spare(p.crystal.field_map, spare); },
       .kept = false},
      {.name = "phi",
       .reserve =
           [](native::Problem& p) { return reserve_spare(p.crystal.phi, spare); },
       .kept = false},
      {.name = "prefactor",
       .reserve =
           [](native::Problem& p) { return reserve_spare(p.crystal.prefactor, spare); },
       .kept = false},
      {.name = "admitted",
       .reserve =
           [](native::Problem& p) { return reserve_spare(p.crystal.admitted, spare); },
       .kept = false},
  };
  for (const auto& [name, reserve, kept] : cases) {
    SCOPED_TRACE(name);
    auto problem = crystal_problem();
    const auto added = reserve(problem);
    // Premise: the reservation grew the array's storage.
    ASSERT_GT(added, 0U);
    const auto ledger = ledger_of(std::move(problem));
    EXPECT_EQ(ledger.at("host_problem_arrays"),
              plain.at("host_problem_arrays") + (kept ? added : 0U));
    for (const auto& [row, bytes] : plain) {
      if (row != "host_problem_arrays" && !row.starts_with("fft_plan")) {
        EXPECT_EQ(ledger.at(row), bytes) << row;
      }
    }
  }
}

} // namespace
