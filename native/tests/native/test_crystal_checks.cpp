// SPDX-FileCopyrightText: 2026 John C. Travers and contributors
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The general state's checks of a crystal problem (solprop SEP 8, `Problem::Crystal`)
// that Python cannot reach, because `Problem::validate` refuses a bound array of the
// wrong shape first: each crystal array's extent and the counts that size them, on a
// problem built in C++, which records no shapes. A whole plane-wave problem passes
// every check and builds, under the low-storage march or a weighted controller too; the
// arrays of a group the route does not run, a march that elides its stage register and
// a second low-storage flow are refused by name; so are an operator that grows
// off the sample mask and a node collar's rate that is negative, not finite or on the
// plane wave, each value printed by name on every platform. After upload the host
// keeps the column weights and the statistics' tables alone of the group's arrays.
// The crystal route's statistics plan: its statistics and their widths, and every
// other statistic refused by name.

#include "crystal_problems.hpp"
#include "general_problems.hpp"
#include "solprop_native/general/general_state.hpp"
#include "solprop_native/problem/problem.hpp"
#include "solprop_native/response/crystal.hpp"
#include "solprop_native/session/statistics_plan.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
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
  // The statistics' tables: the plane wave's one column at q = 0, inside the product
  // box, with no spectral or transverse rate and the cap's field rate.
  crystal.q = {0.0, 0.0};
  crystal.product_box = {1U};
  crystal.spectral_rate.assign(3, 0.0);
  crystal.transverse_rate = {0.0};
  crystal.evanescent_rate = 200.0;
  // The time-domain and real-space statistics' own: no frame velocity, the plane
  // wave's one on-axis weight, and the vacuum constants as solprop forms them.
  crystal.beta1 = 0.0;
  crystal.on_axis = {Complex(1.0, 0.0)};
  crystal.inverse_mu0 = 8.8541878128e-12 * 299792458.0 * 299792458.0;
  crystal.impedance = 1.0 / (8.8541878128e-12 * 299792458.0);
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

// The low-storage march with its table and its tiled input (which the crystal pass
// ignores) builds; a second flow, which a constant operator never holds, is refused by
// name.
TEST(CrystalChecks, AdmitsTheLowStorageMarch) {
  auto problem = crystal_problem();
  problem.stepper.low_storage = true;
  problem.stepper.low_storage_tiled_input = true;
  problem.stepper.low_storage_flows = 1;
  EXPECT_EQ(refusal(problem), "built");
  problem.stepper.low_storage_flows = 2;
  const auto found = refusal(std::move(problem));
  EXPECT_NE(found.find("the native crystal route does not run the low-storage march "
                       "(stepper.low_storage_flows = 2)"),
            std::string::npos)
      << found;
}

TEST(CrystalChecks, AdmitsAWeightedController) {
  auto problem = crystal_problem();
  problem.stepper.weighted_controller = true;
  EXPECT_EQ(refusal(std::move(problem)), "built");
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
    if (message == "built") {
      EXPECT_EQ(found, "built");
    } else {
      EXPECT_NE(found.find(message), std::string::npos) << found;
    }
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
    if (message == "built") {
      EXPECT_EQ(found, "built");
    } else {
      EXPECT_NE(found.find(message), std::string::npos) << found;
    }
  }
}

// The statistics' tables (solprop SEP 8 section 6.5): each at its extent; the
// wavevector finite, copied from the tables and so holding no negative zero (the tables
// form it as `0.0 - k`, which gives +0.0 at a zero column; a q negated in the lowering
// would show here), and on the plane wave exactly zero; the spectral and transverse
// power rates and the cap's field rate finite and not negative, a zero of either sign
// admitted as the node collar's is. A disabled group holds none of them.
TEST(CrystalChecks, TheStatisticsTablesAreHeldToTheirSizesSignsAndFiniteness) {
  constexpr double inf = std::numeric_limits<double>::infinity();
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const std::vector<std::pair<std::function<void(native::Problem&)>, std::string>>
      cases{
          {[](native::Problem& p) { p.crystal.q.pop_back(); },
           "crystal.q holds 1 values, not 2 (n_modes, 2)"},
          {[](native::Problem& p) { p.crystal.product_box.clear(); },
           "crystal.product_box holds 0 values, not 1 (n_modes)"},
          {[](native::Problem& p) { p.crystal.spectral_rate.pop_back(); },
           "crystal.spectral_rate holds 2 values, not 3 (n_omega)"},
          {[](native::Problem& p) { p.crystal.transverse_rate.push_back(0.0); },
           "crystal.transverse_rate holds 2 values, not 1 (n_modes)"},
          {[](native::Problem& p) { p.crystal.q[1] = inf; },
           "crystal.q must be finite: crystal.q[1] = inf"},
          {[nan](native::Problem& p) { p.crystal.q[0] = nan; },
           "crystal.q must be finite: crystal.q[0] = nan"},
          {[](native::Problem& p) { p.crystal.q[1] = -0.0; },
           "crystal.q must hold no negative zero (it is the tables' q, copied): "
           "crystal.q[0, 1] = -0"},
          {[](native::Problem& p) { p.crystal.q[0] = 1.0; },
           "the plane wave's one column is at q = 0: crystal.q[0, 0] = 1"},
          {[](native::Problem& p) { p.crystal.spectral_rate[1] = -1.0; },
           "crystal.spectral_rate must be finite and not negative: "
           "crystal.spectral_rate[1] = -1"},
          {[](native::Problem& p) { p.crystal.spectral_rate[2] = inf; },
           "crystal.spectral_rate must be finite and not negative: "
           "crystal.spectral_rate[2] = inf"},
          {[nan](native::Problem& p) { p.crystal.spectral_rate[0] = -nan; },
           "crystal.spectral_rate must be finite and not negative: "
           "crystal.spectral_rate[0] = nan"},
          {[](native::Problem& p) { p.crystal.transverse_rate[0] = -1.0; },
           "crystal.transverse_rate must be finite and not negative: "
           "crystal.transverse_rate[0] = -1"},
          {[](native::Problem& p) { p.crystal.transverse_rate[0] = -inf; },
           "crystal.transverse_rate must be finite and not negative: "
           "crystal.transverse_rate[0] = -inf"},
          {[](native::Problem& p) { p.crystal.evanescent_rate = -1.0; },
           "crystal.evanescent_rate must be finite and not negative: "
           "crystal.evanescent_rate = -1"},
          {[](native::Problem& p) { p.crystal.evanescent_rate = inf; },
           "crystal.evanescent_rate must be finite and not negative: "
           "crystal.evanescent_rate = inf"},
          {[nan](native::Problem& p) { p.crystal.evanescent_rate = nan; },
           "crystal.evanescent_rate must be finite and not negative: "
           "crystal.evanescent_rate = nan"},
          {[](native::Problem& p) { p.crystal.spectral_rate = {-0.0, 5.0, 0.0}; },
           "built"},
          {[](native::Problem& p) { p.crystal.transverse_rate = {7.0}; }, "built"},
          {[](native::Problem& p) { p.crystal.evanescent_rate = 0.0; }, "built"},
          {[](native::Problem& p) { p.crystal.product_box = {0U}; }, "built"},
  };
  for (const auto& [spoil, message] : cases) {
    SCOPED_TRACE(message);
    auto problem = crystal_problem();
    spoil(problem);
    const auto found = refusal(std::move(problem));
    if (message == "built") {
      EXPECT_EQ(found, "built");
    } else {
      EXPECT_NE(found.find(message), std::string::npos) << found;
    }
  }
  // A disabled group: each of the five, by name.
  const std::vector<
      std::pair<std::function<void(native::Problem::Crystal&)>, std::string>>
      disabled{
          {[](native::Problem::Crystal& c) { c.q = {0.0, 0.0}; },
           "crystal.q holds 2 values"},
          {[](native::Problem::Crystal& c) { c.product_box = {1U}; },
           "crystal.product_box holds 1 values"},
          {[](native::Problem::Crystal& c) { c.spectral_rate = {0.0}; },
           "crystal.spectral_rate holds 1 values"},
          {[](native::Problem::Crystal& c) { c.transverse_rate = {0.0}; },
           "crystal.transverse_rate holds 1 values"},
          {[](native::Problem::Crystal& c) { c.evanescent_rate = 200.0; },
           "crystal.evanescent_rate = 200"},
  };
  for (const auto& [spoil, message] : disabled) {
    SCOPED_TRACE(message);
    auto problem = native::test::base_problem(native::FieldFamily::field_real);
    spoil(problem.crystal);
    const auto found = refusal(std::move(problem));
    EXPECT_NE(found.find("crystal data were supplied while the crystal route is "
                         "disabled: " +
                         message),
              std::string::npos)
        << found;
  }
}

// The bytes `values` gains when `spare` more values than it holds are reserved.
template <typename Value>
std::size_t reserve_spare(std::vector<Value>& values, const std::size_t spare) {
  const auto before = values.capacity();
  values.reserve(values.size() + spare);
  return (values.capacity() - before) * sizeof(Value);
}

// Of the crystal stage's host arrays the workspace keeps the column weights alone
// after upload (the statistics' tables stay too: the next test), and counts them with
// the problem's other host copies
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

// The statistics' tables stay on the host with the column weights and are counted with
// the problem's other host copies (`host_problem_arrays`): spare capacity reserved on
// each moves into the workspace with it and shows there, and in no other row.
TEST(CrystalChecks, TheStatisticsTablesAreCountedWithTheProblemsHostArrays) {
  constexpr std::size_t spare = 1000;
  const auto ledger_of = [](native::Problem built) {
    const native::GeneralState state(std::move(built));
    return state.memory_ledger();
  };
  const auto plain = ledger_of(crystal_problem());
  const std::vector<
      std::pair<const char*, std::function<std::size_t(native::Problem&)>>>
      cases{
          {"q", [](native::Problem& p) { return reserve_spare(p.crystal.q, spare); }},
          {"product_box",
           [](native::Problem& p) {
             return reserve_spare(p.crystal.product_box, spare);
           }},
          {"spectral_rate",
           [](native::Problem& p) {
             return reserve_spare(p.crystal.spectral_rate, spare);
           }},
          {"transverse_rate",
           [](native::Problem& p) {
             return reserve_spare(p.crystal.transverse_rate, spare);
           }},
          {"on_axis",
           [](native::Problem& p) { return reserve_spare(p.crystal.on_axis, spare); }},
  };
  for (const auto& [name, reserve] : cases) {
    SCOPED_TRACE(name);
    auto problem = crystal_problem();
    const auto added = reserve(problem);
    ASSERT_GT(added, 0U);
    const auto ledger = ledger_of(std::move(problem));
    EXPECT_EQ(ledger.at("host_problem_arrays"),
              plain.at("host_problem_arrays") + added);
    for (const auto& [row, bytes] : plain) {
      if (row != "host_problem_arrays" && !row.starts_with("fft_plan")) {
        EXPECT_EQ(ledger.at(row), bytes) << row;
      }
    }
  }
}

// The crystal route's statistics plan (solprop SEP 8 section 6.5): the eleven
// whole-plane statistics, each at its width, the nine time-domain, real-space and mask
// statistics, each at its width, and every statistic outside the table refused by its
// catalogue name, so that no statistic body of another route reads a crystal state.
namespace statistics = native::statistics;
using statistics::Stat;

constexpr std::array crystal_set{
    Stat::energy,          Stat::branch_energy,       Stat::energy_window,
    Stat::beam_spectrum,   Stat::spectral_flux,       Stat::branch_spectrum,
    Stat::region_spectrum, Stat::absorbed_power,      Stat::absorbed_energy,
    Stat::analytic_flux,   Stat::product_margin_share};

// Four columns of two branches on five bins, two energy windows and three regions.
statistics::Plan crystal_plan(std::vector<Stat> outputs) {
  statistics::Plan plan;
  plan.route = statistics::Route::crystal;
  plan.outputs = std::move(outputs);
  plan.n_modes = 4;
  plan.n_pol = 2;
  plan.n_t = 8;
  plan.n_omega = 5;
  plan.n_nodes = 4;
  plan.windows = {1.0, 2.0, 2.0, 3.0};
  plan.regions = {-1.0, 0.0, -1.0, 1.0, 0.0, 1.0, -1.0, 1.0, -2.0, 2.0, -2.0, 2.0};
  plan.n_regions = 3;
  plan.n_absorbed = 5;
  plan.intensity_factor = 0.5;
  plan.bin_weights = {0.125, 0.5, 0.5, 0.5, 0.125};
  plan.spectral_density = 0.25;
  return plan;
}

TEST(CrystalStatisticsPlan, TheCrystalRouteAdmitsItsStatisticsAtTheirWidths) {
  const auto plan =
      crystal_plan(std::vector<Stat>(crystal_set.begin(), crystal_set.end()));
  EXPECT_NO_THROW(plan.validate());
  const std::vector<std::pair<Stat, std::size_t>> widths{
      {Stat::energy, 1},
      {Stat::branch_energy, 2},
      {Stat::energy_window, 4},
      {Stat::beam_spectrum, 5},
      {Stat::spectral_flux, 5},
      {Stat::branch_spectrum, 10},
      {Stat::region_spectrum, 15},
      {Stat::absorbed_power, 5},
      {Stat::absorbed_energy, 2},
      {Stat::analytic_flux, 1},
      {Stat::product_margin_share, 2}};
  std::size_t total = 0;
  for (const auto& [stat, width] : widths) {
    EXPECT_EQ(plan.width(stat), width) << statistics::statistic_name(stat);
    total += width;
  }
  EXPECT_EQ(plan.packed_size(), total);
  // The names the adapter's ids give them.
  EXPECT_STREQ(statistics::statistic_name(Stat::branch_energy), "branch_energy");
  EXPECT_STREQ(statistics::statistic_name(Stat::branch_spectrum), "branch_spectrum");
  EXPECT_STREQ(statistics::statistic_name(Stat::absorbed_energy), "absorbed_energy");
  EXPECT_STREQ(statistics::statistic_name(Stat::product_margin_share),
               "product_margin_share");
  EXPECT_EQ(static_cast<int>(Stat::branch_energy), 41);
  EXPECT_EQ(static_cast<int>(Stat::product_margin_share), 44);
  EXPECT_EQ(static_cast<int>(Stat::mask_shares), 45);
  EXPECT_EQ(statistics::stat_count, 46);
  EXPECT_STREQ(statistics::statistic_name(Stat::mask_shares), "mask_shares");
  for (const Stat stat : crystal_set) {
    const std::string name = statistics::statistic_name(stat);
    EXPECT_FALSE(name.empty());
    EXPECT_EQ(name.find(' '), std::string::npos) << name;
  }
  EXPECT_STREQ(statistics::statistic_name(Stat::energy), "energy");
  EXPECT_STREQ(statistics::statistic_name(Stat::energy_window), "energy_window");
  EXPECT_STREQ(statistics::statistic_name(Stat::beam_spectrum), "beam_spectrum");
  EXPECT_STREQ(statistics::statistic_name(Stat::spectral_flux), "spectral_flux");
  EXPECT_STREQ(statistics::statistic_name(Stat::region_spectrum), "region_spectrum");
  EXPECT_STREQ(statistics::statistic_name(Stat::absorbed_power), "absorbed_power");
  EXPECT_STREQ(statistics::statistic_name(Stat::analytic_flux), "analytic_flux");
}

// `validate`'s part only, for the nine time-domain, real-space and mask statistics:
// each is admitted (the fluence widths without a width rule too: requiring one is the
// real-space bind's) and packs its width, on one window and on three (`n_windows`
// pairs of edges), the window statistic window-major.
TEST(CrystalStatisticsPlan, ValidateAdmitsTheRemainingStatisticsAtTheirWidths) {
  const std::vector<std::pair<Stat, std::size_t>> widths{
      {Stat::peak_power, 2},       {Stat::peak_power_total, 1},
      {Stat::peak_intensity, 1},   {Stat::on_axis_intensity, 1},
      {Stat::on_axis_spectrum, 5}, {Stat::beam_radius, 2},
      {Stat::fwhm_r, 1},           {Stat::mask_shares, 4}};
  for (const std::size_t windows : {std::size_t{1}, std::size_t{3}}) {
    auto plan = crystal_plan({Stat::energy});
    plan.windows.clear();
    for (std::size_t window = 0; window < windows; ++window) {
      plan.windows.push_back(static_cast<double>(window));
      plan.windows.push_back(static_cast<double>(window) + 0.5);
    }
    SCOPED_TRACE(windows);
    for (const auto& [stat, width] : widths) {
      EXPECT_TRUE(statistics::crystal_statistic(stat))
          << statistics::statistic_name(stat);
      auto asked = plan;
      asked.outputs = {stat};
      EXPECT_NO_THROW(asked.validate()) << statistics::statistic_name(stat);
      EXPECT_EQ(asked.width(stat), width) << statistics::statistic_name(stat);
    }
    EXPECT_EQ(plan.width(Stat::peak_power_window), 2 * windows);
  }
}

// `validate`'s part: the plane wave's one column has no fluence width, refused by
// name.
TEST(CrystalStatisticsPlan, ThePlaneWaveRefusesTheFluenceWidthsByName) {
  for (const Stat stat : {Stat::beam_radius, Stat::fwhm_r}) {
    const std::string name = statistics::statistic_name(stat);
    SCOPED_TRACE(name);
    auto plan = crystal_plan({stat});
    plan.n_modes = 1;
    plan.n_nodes = 1;
    try {
      plan.validate();
      ADD_FAILURE() << "a plane-wave crystal plan admitted " << name;
    } catch (const std::invalid_argument& error) {
      EXPECT_EQ(std::string(error.what()),
                "statistic `" + name +
                    "` is not evaluated on the crystal route's plane wave: its one "
                    "column has no transverse profile");
    }
  }
}

TEST(CrystalStatisticsPlan, EveryOtherStatisticIsRefusedByItsName) {
  for (int id = 0; id < statistics::stat_count; ++id) {
    const auto stat = static_cast<Stat>(id);
    if (statistics::crystal_statistic(stat))
      continue;
    const std::string name = statistics::statistic_name(stat);
    SCOPED_TRACE(name);
    try {
      crystal_plan({Stat::energy, stat}).validate();
      ADD_FAILURE() << "a crystal plan admitted " << name;
    } catch (const std::invalid_argument& error) {
      EXPECT_EQ(std::string(error.what()),
                "statistic `" + name + "` is not evaluated on the crystal route");
    }
  }
}

// The route admits through its one table (`statistics::crystal_statistics`): every row
// of it validates on the crystal route and packs its row's width, and a statistic of
// another route is refused by its catalogue name when the plan is validated, when it
// is given a width and when it is evaluated.
TEST(CrystalChecks, TheTableIsTheOnlyAdmission) {
  for (const auto& row : statistics::crystal_statistics) {
    const std::string name = statistics::statistic_name(row.stat);
    SCOPED_TRACE(name);
    EXPECT_TRUE(statistics::crystal_statistic(row.stat));
    const auto plan = crystal_plan({row.stat});
    EXPECT_NO_THROW(plan.validate());
    EXPECT_GT(plan.width(row.stat), 0U);
    EXPECT_EQ(plan.packed_size(), plan.width(row.stat));
  }
  EXPECT_FALSE(statistics::crystal_statistic(Stat::fwhm_t));
  const std::string refusal =
      "statistic `fwhm_t` is not evaluated on the crystal route";
  const auto plan = crystal_plan({Stat::energy, Stat::fwhm_t});
  try {
    plan.validate();
    ADD_FAILURE() << "a crystal plan admitted fwhm_t";
  } catch (const std::invalid_argument& error) {
    EXPECT_EQ(std::string(error.what()), refusal);
  }
  try {
    static_cast<void>(plan.width(Stat::fwhm_t));
    ADD_FAILURE() << "a crystal plan gave fwhm_t a width";
  } catch (const std::invalid_argument& error) {
    EXPECT_EQ(std::string(error.what()), refusal);
  }
  native::GeneralState state(native::test::crystal_statistics_problem());
  state.set_initial(std::vector<Complex>(6, Complex(1.0)), {});
  try {
    static_cast<void>(statistics::evaluate(
        state, native::test::crystal_statistics_plan({Stat::energy, Stat::fwhm_t}),
        0.0));
    ADD_FAILURE() << "a crystal plan evaluated fwhm_t";
  } catch (const std::invalid_argument& error) {
    EXPECT_EQ(std::string(error.what()), refusal);
  }
}

TEST(CrystalStatisticsPlan, ItsOwnTablesAreHeldToTheirExtents) {
  const std::vector<std::pair<std::function<void(statistics::Plan&)>, std::string>>
      cases{
          {[](statistics::Plan& p) { p.n_pol = 1; }, "two branches"},
          {[](statistics::Plan& p) { p.bin_weights.pop_back(); }, "bin weight"},
          {[](statistics::Plan& p) { p.bin_weights[2] = -1.0; }, "bin weight"},
          {[](statistics::Plan& p) {
             p.bin_weights[0] = std::numeric_limits<double>::infinity();
           },
           "bin weight"},
          {[](statistics::Plan& p) { p.spectral_density = 0.0; }, "spectral density"},
          {[](statistics::Plan& p) {
             p.spectral_density = std::numeric_limits<double>::quiet_NaN();
           },
           "spectral density"},
  };
  for (const auto& [spoil, message] : cases) {
    SCOPED_TRACE(message);
    auto plan = crystal_plan({Stat::energy});
    spoil(plan);
    try {
      plan.validate();
      ADD_FAILURE() << "a spoilt crystal plan validated";
    } catch (const std::invalid_argument& error) {
      EXPECT_NE(std::string(error.what()).find(message), std::string::npos)
          << error.what();
    }
  }
}

// Another route admits the four ids the crystal route added (validate refuses only an
// unknown id there) and its evaluation refuses each by the final refusal, as it does
// any statistic its route does not form.
TEST(CrystalStatisticsPlan, AnotherRouteRefusesTheNewIdsAtEvaluation) {
  native::GeneralState state(
      native::test::general_problem(native::FieldFamily::field_real));
  for (const Stat stat : {Stat::branch_energy, Stat::branch_spectrum,
                          Stat::absorbed_energy, Stat::product_margin_share}) {
    SCOPED_TRACE(statistics::statistic_name(stat));
    statistics::Plan plan;
    plan.route = statistics::Route::modal;
    plan.outputs = {stat};
    plan.n_modes = 1;
    plan.n_pol = 1;
    plan.n_t = 4;
    plan.n_omega = 3;
    plan.n_nodes = 1;
    EXPECT_NO_THROW(plan.validate());
    try {
      static_cast<void>(statistics::evaluate(state, plan, 0.0));
      ADD_FAILURE() << "a modal plan evaluated a crystal statistic";
    } catch (const std::logic_error& error) {
      EXPECT_EQ(std::string(error.what()), "statistic " +
                                               std::to_string(static_cast<int>(stat)) +
                                               " is not evaluated on this route");
    }
  }
}

// A crystal plan is evaluated by the crystal route's own dispatch: the energy is the
// state's reduction, exactly; each output in the plan's order at its width.
TEST(CrystalStatisticsPlan, EvaluationDispatchesTheCrystalRouteToItsOwnPlan) {
  native::GeneralState state(native::test::crystal_statistics_problem());
  state.set_initial(std::vector<Complex>{Complex(1.0), Complex(2.0), Complex(0.0, 1.0),
                                         Complex(), Complex(0.0, 3.0), Complex(1.0)},
                    {});
  const auto plan = native::test::crystal_statistics_plan({Stat::energy});
  plan.validate();
  const auto values = statistics::evaluate(state, plan, 0.0);
  // 0.5 (0.0625 * 1 + 0.25 * (4 + 9) + 0.0625 * (1 + 1)).
  ASSERT_EQ(values.size(), 1U);
  EXPECT_EQ(values[0], 0.5 * (0.0625 + 0.25 * 13.0 + 0.0625 * 2.0));
  EXPECT_EQ(values[0], state.crystal_energy());
}

// A plan reaches the evaluation unvalidated through the test seams: an id the crystal
// route does not know is refused by its catalogue name before any statistic is read,
// and is never given a width.
TEST(CrystalStatisticsPlan, EvaluationRefusesAnIdTheCrystalRouteDoesNotKnow) {
  native::GeneralState state(native::test::crystal_statistics_problem());
  state.set_initial(std::vector<Complex>(6, Complex(1.0)), {});
  for (const Stat stat : {Stat::fwhm_t, Stat::omega0}) {
    const auto name = std::string(statistics::statistic_name(stat));
    SCOPED_TRACE(name);
    const auto plan = native::test::crystal_statistics_plan({Stat::energy, stat});
    try {
      static_cast<void>(statistics::evaluate(state, plan, 0.0));
      ADD_FAILURE() << "a crystal plan evaluated " << name;
    } catch (const std::invalid_argument& error) {
      EXPECT_EQ(std::string(error.what()),
                "statistic `" + name + "` is not evaluated on the crystal route");
    }
    try {
      static_cast<void>(plan.width(stat));
      ADD_FAILURE() << "a crystal plan gave " << name << " a width";
    } catch (const std::invalid_argument& error) {
      EXPECT_EQ(std::string(error.what()),
                "statistic `" + name + "` is not evaluated on the crystal route");
    }
  }
}

// A plan reaches the evaluation unvalidated through the test seams: one whose bin count
// is not its bin weights' (which the state holds to its own grid) is refused by name
// before any statistic is read, so that no sum is indexed past the bins.
TEST(CrystalStatisticsPlan, EvaluationRefusesABinCountOtherThanTheWeights) {
  native::GeneralState state(native::test::crystal_statistics_problem());
  state.set_initial(std::vector<Complex>(6, Complex(1.0)), {});
  for (const std::size_t n_omega : {std::size_t{2}, std::size_t{4}, std::size_t{64}}) {
    SCOPED_TRACE(n_omega);
    auto plan = native::test::crystal_statistics_plan({Stat::beam_spectrum});
    plan.n_omega = n_omega;
    try {
      static_cast<void>(statistics::evaluate(state, plan, 0.0));
      ADD_FAILURE() << "a crystal plan of " << n_omega << " bins was evaluated";
    } catch (const std::invalid_argument& error) {
      EXPECT_EQ(std::string(error.what()),
                "a crystal statistics plan's n_omega = " + std::to_string(n_omega) +
                    " is not its 3 bin weights' count");
    }
  }
}

// A crystal plan is evaluated on a crystal state only, and a crystal state evaluates
// no other route's plan, even an empty one.
TEST(CrystalStatisticsPlan, EvaluationHoldsThePlanToTheStatesRoute) {
  native::GeneralState other(
      native::test::general_problem(native::FieldFamily::field_real));
  try {
    static_cast<void>(statistics::evaluate(
        other, native::test::crystal_statistics_plan({Stat::energy}), 0.0));
    ADD_FAILURE() << "a crystal plan was evaluated on another route's state";
  } catch (const std::logic_error& error) {
    EXPECT_NE(std::string(error.what()).find("on a crystal state only"),
              std::string::npos)
        << error.what();
  }
  native::GeneralState crystal(native::test::crystal_statistics_problem());
  crystal.set_initial(std::vector<Complex>(6, Complex(1.0)), {});
  for (const auto route : {statistics::Route::modal, statistics::Route::general}) {
    SCOPED_TRACE(static_cast<int>(route));
    statistics::Plan plan;
    plan.route = route;
    try {
      static_cast<void>(statistics::evaluate(crystal, plan, 0.0));
      ADD_FAILURE() << "another route's plan was evaluated on a crystal state";
    } catch (const std::logic_error& error) {
      EXPECT_NE(std::string(error.what()).find("is not evaluated on a crystal state"),
                std::string::npos)
          << error.what();
    }
  }
}

// The statistics' shared weights are counted in `crystal_statistics` on a crystal
// problem (the bin weights on the device and as given, the column weights on the
// device; the parts' own bytes besides), and the two rows are zero on another route.
TEST(CrystalChecks, TheStatisticsRowsAreCountedOnTheCrystalRouteOnly) {
  const native::GeneralState crystal(native::test::crystal_statistics_problem());
  const auto ledger = crystal.memory_ledger();
  EXPECT_GE(ledger.at("crystal_statistics"), 8U * (1U + 3U + 3U));
  const native::GeneralState other(
      native::test::general_problem(native::FieldFamily::field_real));
  const auto plain = other.memory_ledger();
  EXPECT_EQ(plain.at("crystal_statistics"), 0U);
  EXPECT_EQ(plain.at("crystal_monitor_rows"), 0U);
}

// The statistics' tables, read through the state after its upload: the bound
// problem's own arrays, no copy (the same storage at a second call, no ledger row
// moved), and refused by name on another route.
TEST(CrystalChecks, TheStatisticsTablesAreReadAsTheProblemHoldsThem) {
  auto problem = native::test::crystal_statistics_problem(0.75);
  problem.crystal.spectral_rate = {1.5, 2.5, 3.5};
  problem.crystal.transverse_rate = {4.5};
  problem.crystal.product_box = {1U};
  problem.crystal.evanescent_rate = 200.0;
  const auto lowered = problem;
  const native::GeneralState state(std::move(problem));
  const auto before = state.memory_ledger();
  const auto tables = state.crystal_tables();
  const auto equal = [](const auto found, const auto& expected) {
    return std::ranges::equal(found, expected);
  };
  EXPECT_EQ(tables.omega.size(), 3U);
  EXPECT_TRUE(equal(tables.omega, lowered.grid.omega));
  EXPECT_EQ(tables.q.size(), 2U);
  EXPECT_TRUE(equal(tables.q, lowered.crystal.q));
  EXPECT_TRUE(equal(tables.product_box, lowered.crystal.product_box));
  EXPECT_TRUE(equal(tables.spectral_rate, lowered.crystal.spectral_rate));
  EXPECT_TRUE(equal(tables.transverse_rate, lowered.crystal.transverse_rate));
  EXPECT_EQ(tables.evanescent_rate, 200.0);
  ASSERT_EQ(tables.column_weight.size(), 1U);
  EXPECT_EQ(tables.column_weight[0], 0.75);
  const auto again = state.crystal_tables();
  EXPECT_EQ(again.omega.data(), tables.omega.data());
  EXPECT_EQ(again.spectral_rate.data(), tables.spectral_rate.data());
  EXPECT_EQ(state.memory_ledger(), before);
  const native::GeneralState other(
      native::test::general_problem(native::FieldFamily::field_real));
  try {
    static_cast<void>(other.crystal_tables());
    ADD_FAILURE() << "another route's state gave crystal tables";
  } catch (const std::logic_error& error) {
    EXPECT_NE(std::string(error.what()).find("the crystal route's tables"),
              std::string::npos)
        << error.what();
  }
}

} // namespace
