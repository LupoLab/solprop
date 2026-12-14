// SPDX-FileCopyrightText: 2026 John C. Travers and contributors
//
// SPDX-License-Identifier: GPL-3.0-or-later

// A crystal statistics plan's evaluation (solprop SEP 8 section 6.5), `evaluate`'s on
// `Route::crystal`: the plan's `K` and bin weights bound to the state, then each
// output in the plan's order. The energy is the state's own reduction; the boundary
// monitor's analytic flux and the absorbed-energy account are the state's readings;
// the eight other whole-plane statistics are finished here from the state's sums
// (`CrystalSums`), in solprop's operation order, which is why this file is strict.

#include "solprop_native/general/general_state.hpp"
#include "solprop_native/runtime/refuse.hpp"
#include "solprop_native/session/statistics_plan.hpp"

#include <array>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <vector>

// solprop's NumPy's rounding: no contraction (CMake), and GCC kept from inlining this
// file into a contracting caller.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("fp-contract=off")
#endif

namespace solprop_native::statistics {

namespace {

/** The sums a plan's whole-plane statistics are finished from. */
std::uint64_t sum_parts(const Plan& plan) {
  std::uint64_t parts = 0;
  for (const Stat stat : plan.outputs) {
    switch (stat) {
    case Stat::branch_energy:
    case Stat::energy_window:
    case Stat::beam_spectrum:
    case Stat::spectral_flux:
    case Stat::branch_spectrum:
      parts |= crystal_sum_branches;
      break;
    case Stat::region_spectrum:
      parts |= crystal_sum_regions;
      break;
    case Stat::product_margin_share:
      parts |= crystal_sum_columns;
      break;
    case Stat::absorbed_power:
      parts |= crystal_sum_branches | crystal_sum_columns | crystal_sum_capped;
      break;
    default:
      break;
    }
  }
  return parts;
}

/** Whether the crystal route evaluates `stat`: `Plan::validate`'s set, held again here
    because a plan reaches `evaluate` unvalidated through the test seams. */
bool evaluated(const Stat stat) {
  switch (stat) {
  case Stat::energy:
  case Stat::analytic_flux:
  case Stat::absorbed_energy:
  case Stat::branch_energy:
  case Stat::energy_window:
  case Stat::beam_spectrum:
  case Stat::spectral_flux:
  case Stat::branch_spectrum:
  case Stat::region_spectrum:
  case Stat::product_margin_share:
  case Stat::absorbed_power:
    return true;
  default:
    return false;
  }
}

/** One of the eight whole-plane statistics finished from the state's sums, formed once
    an evaluation. */
std::vector<double> whole_plane(GeneralState& state, const Plan& plan, const Stat stat,
                                std::optional<CrystalSums>& sums) {
  if (!sums)
    sums = state.crystal_sums(sum_parts(plan), plan.bin_weights, plan.regions);
  refuse<std::logic_error>("the crystal route's statistic `", statistic_name(stat),
                           "` is not finished from its sums");
}

} // namespace

std::vector<double> evaluate_crystal(GeneralState& state, const Plan& plan) {
  if (!state.crystal())
    refuse<std::logic_error>("a crystal statistics plan is evaluated on a crystal "
                             "state only: this state does not take the crystal route");
  // Every id first, so that a plan holding one the route does not know reads nothing.
  for (const Stat stat : plan.outputs)
    if (!evaluated(stat))
      refuse<std::invalid_argument>("statistic `", statistic_name(stat),
                                    "` is not evaluated on the crystal route");
  state.crystal_weights(plan.intensity_factor, plan.bin_weights);
  std::vector<double> packed;
  std::optional<CrystalSums> sums;
  for (const Stat stat : plan.outputs) {
    std::vector<double> values;
    switch (stat) {
    case Stat::energy:
      values = {state.crystal_energy()};
      break;
    case Stat::analytic_flux:
      values = {state.crystal_analytic_flux()};
      break;
    case Stat::absorbed_energy: {
      const auto absorbed = state.crystal_absorbed_energy();
      values = {absorbed[0], absorbed[1]};
      break;
    }
    case Stat::branch_energy:
    case Stat::energy_window:
    case Stat::beam_spectrum:
    case Stat::spectral_flux:
    case Stat::branch_spectrum:
    case Stat::region_spectrum:
    case Stat::product_margin_share:
    case Stat::absorbed_power:
      values = whole_plane(state, plan, stat, sums);
      break;
    default:
      refuse<std::logic_error>("statistic `", statistic_name(stat),
                               "` has no branch on the crystal route");
    }
    if (values.size() != plan.width(stat))
      refuse<std::logic_error>("the crystal route's statistic `", statistic_name(stat),
                               "` packed ", values.size(), " values, not ",
                               plan.width(stat));
    packed.insert(packed.end(), values.begin(), values.end());
  }
  return packed;
}

} // namespace solprop_native::statistics
