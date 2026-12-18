// SPDX-FileCopyrightText: 2026 John C. Travers and contributors
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The crystal route's absorbed-energy account (solprop SEP 8 section 6.6) on states
// built in C++: an absorber's power against its hand value under a constant rate (the
// factor eps0 c, the half the term carries and the single 1 / (n_x n_y)), on the plane
// wave and a 9 x 12 grid; the power summed on the sample mask only; a step's trapezoid
// with its own length; the launch's reset; the end power read from the state being
// finished; the split's step as the energy difference with the mask's part inside it;
// the energy statistic read after the split's mask; a channel the problem lacks; no
// allocation in a finish; and the account through the crystal plan.
//
// Every state is put in through the load (`set_initial`, which masks it) or through
// `adopt`, which writes the state to be finished unmasked and finishes it: the
// account's hooks then run as at an accepted step.

#include "bounds.hpp"
#include "crystal_problems.hpp"
#include "solprop_native/general/general_state.hpp"
#include "solprop_native/session/statistics_plan.hpp"

#include <Kokkos_Core.hpp>
#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace native = solprop_native;
using native::Complex;
using native::test::gamma;

constexpr double kEpsilon = std::numeric_limits<double>::epsilon();
// The plan's `K`, which the energies carry and whose double is the powers' eps0 c.
constexpr double kIntensity = 0.5;
constexpr std::size_t kBins = 3;

double levels_of(const std::size_t value) {
  std::size_t levels = 0;
  while ((std::size_t{1} << levels) < value)
    ++levels;
  return static_cast<double>(levels);
}

// The plane wave of `crystal_problems.hpp` (n_t = 4, three bins) with the fine grid at
// `n_to` samples.
native::Problem plane_wave(const std::size_t n_to) {
  auto problem = native::test::crystal_statistics_problem();
  problem.dims.n_to = n_to;
  problem.grid.time_window.assign(n_to, 1.0);
  problem.grid.carrier.assign(n_to, Complex(1.0, 0.0));
  return problem;
}

// The temporal absorber inside each stage, its rate `rate` at every fine sample, 1/m.
void in_stage_temporal(native::Problem& problem, const double rate) {
  problem.absorber.in_stage = true;
  problem.absorber.fine.assign(problem.dims.n_to, rate);
  problem.crystal.temporal_in_stage = true;
}

// The temporal absorber as a split step, its coarse rate `rate` (n_t), 1/m.
void split_temporal(native::Problem& problem, const std::vector<double>& rate) {
  problem.absorber.split_step = true;
  problem.absorber.coarse = rate;
}

// Bin `bin` of every mode off the sample mask M (the field map's rows there zeroed, as
// the checks require).
void off_mask(native::Problem& problem, const std::size_t bin) {
  for (std::size_t mode = 0; mode < problem.dims.n_modes; ++mode) {
    problem.crystal.admitted[mode * kBins + bin] = 0U;
    for (std::size_t row = 0; row < 6; ++row)
      problem.crystal.field_map[(mode * 6 + row) * kBins + bin] = 0.0;
  }
}

// An n_x x n_y grid of the same bins, chunks of seven nodes, each mode's column weight
// distinct (`0.5 + 0.01 mode`) so that a weight read by flat column shows, and the node
// collar's rate `node_rate` at every node (none when zero).
native::Problem grid(const std::size_t n_x, const std::size_t n_y,
                     const std::size_t n_to, const double node_rate) {
  auto problem = plane_wave(n_to);
  const auto nodes = n_x * n_y;
  problem.spatial.n_x = n_x;
  problem.spatial.n_y = n_y;
  problem.dims.n_modes = nodes;
  problem.dims.n_nodes = nodes;
  problem.dims.node_chunk = 7;
  auto& crystal = problem.crystal;
  crystal.field_map.assign(nodes * 6 * kBins, 0.0);
  crystal.phi.assign(nodes * 2 * kBins, Complex(-1.0, 2.0));
  crystal.admitted.assign(nodes * kBins, 1U);
  crystal.column_weight.resize(nodes);
  for (std::size_t mode = 0; mode < nodes; ++mode)
    crystal.column_weight[mode] = 0.5 + 0.01 * static_cast<double>(mode);
  crystal.node_rate.assign(nodes, node_rate);
  if (node_rate != 0.0) {
    // As solprop lowers a collar alone: in-stage, the fine rate zero.
    problem.absorber.in_stage = true;
    problem.absorber.fine.assign(n_to, 0.0);
  }
  crystal.q.assign(nodes * 2, 0.0);
  crystal.product_box.assign(nodes, 1U);
  crystal.transverse_rate.assign(nodes, 0.0);
  // One on-axis weight a column (the statistics here read none).
  crystal.on_axis.assign(nodes, Complex(1.0 / static_cast<double>(nodes), 0.0));
  return problem;
}

// A state of the problem's shape, `(n_modes * 2, n_omega)` row-major: distinct values
// at bins 1 and 2 of each column, times `scale`; zero at bin 0, whose imaginary part a
// real signal's inverse transform drops, so that a constant rate's term is exactly
// `-0.5 rate a` in exact arithmetic at every sample.
std::vector<Complex> state_of(const native::Problem& problem, const double scale) {
  const auto columns = problem.n_columns();
  std::vector<Complex> state(columns * kBins);
  for (std::size_t column = 0; column < columns; ++column)
    for (std::size_t bin = 1; bin < kBins; ++bin) {
      const auto index = static_cast<double>(column * kBins + bin);
      state[column * kBins + bin] =
          scale * Complex(1.0 + 0.25 * std::cos(index), 0.5 * std::sin(1.7 * index));
    }
  return state;
}

// `K sum w_c w_b |a|^2` on the host, over the samples on M (`on`) or off it.
double hand_energy(const native::Problem& problem, const std::vector<Complex>& state,
                   const bool on = true) {
  const auto weights = native::test::crystal_bin_weights();
  double sum = 0.0;
  for (std::size_t column = 0; column < problem.n_columns(); ++column)
    for (std::size_t bin = 0; bin < kBins; ++bin) {
      const auto mode = column / 2;
      if ((problem.crystal.admitted[mode * kBins + bin] != 0U) != on)
        continue;
      const auto value = state[column * kBins + bin];
      sum += problem.crystal.column_weight[mode] * weights[bin] *
             (value.real() * value.real() + value.imag() * value.imag());
    }
  return kIntensity * sum;
}

// The plan's weights bound and the account kept, or not.
void keep(native::GeneralState& state, const bool kept = true) {
  state.crystal_weights(kIntensity, native::test::crystal_bin_weights());
  state.crystal_account_bind(kept);
}

// The relative budget of an absorber power, fixed before any run: the term's temporal
// pair (32 eps per level of n_to, twice) and on a grid the transverse pair (the same
// per level of n_x and of n_y), then the reduction's gamma over every sample.
double power_bound(const native::Problem& problem) {
  const double levels = levels_of(problem.dims.n_to) + levels_of(problem.spatial.n_x) +
                        levels_of(problem.spatial.n_y);
  return 2.0 * 32.0 * kEpsilon * levels + gamma(problem.n_columns() * kBins + 8);
}

// A constant rate r's term is `-0.5 r a`, so its power `-eps0 c sum w_c w_b Re(conj(a)
// (-0.5 r a))` is `eps0 c 0.5 r sum w_c w_b |a|^2 = r K sum w_c w_b |a|^2`: r times
// the energy. A factor eps0 c / 2 reads half of it, a term without its half twice it,
// a load without 1 / (n_x n_y) n_x n_y times it, a column weight by flat column
// another sum. On the plane wave (temporal) and on a 9 x 12 grid (temporal and collar,
// column weights distinct by mode), at n_to = 2 n_t and 4 n_t. Bound, fixed before
// the run: power_bound times the hand value.
TEST(CrystalLedger, ThePowerOfAConstantRateIsRateTimesTheEnergy) {
  const double temporal_rate = 3.5;
  const double node_rate = 1.25;
  for (const std::size_t n_to : {std::size_t{8}, std::size_t{16}}) {
    for (const bool on_grid : {false, true}) {
      SCOPED_TRACE(std::to_string(n_to) + (on_grid ? " grid" : " plane wave"));
      auto problem = on_grid ? grid(9, 12, n_to, node_rate) : plane_wave(n_to);
      in_stage_temporal(problem, temporal_rate);
      native::GeneralState state(problem);
      const auto launch = state_of(problem, 1.0);
      keep(state, false);
      state.set_initial(launch, {});
      const auto powers = state.crystal_absorber_powers();
      const double energy = hand_energy(problem, launch);
      ASSERT_GT(energy, 0.0);
      const double bound = power_bound(problem);
      const double temporal = temporal_rate * energy;
      EXPECT_LE(std::abs(powers[1] - temporal), bound * temporal) << powers[1];
      if (on_grid) {
        const double collar = node_rate * energy;
        EXPECT_LE(std::abs(powers[0] - collar), bound * collar) << powers[0];
      } else {
        EXPECT_EQ(powers[0], 0.0);
      }
      EXPECT_EQ(state.crystal_counters().account_terms, on_grid ? 2U : 1U);
    }
  }
}

// The reference's term is zero off M, so its power is summed on M alone: a state
// finished with content off M (adopted unmasked) has the end power of its part on M.
// On the plane wave with bin 2 off M and a constant temporal rate r, the end power is
// r times the on-M energy; summed off M as well it would add r times the off-M
// energy, a hundred times more here (premise asserted). Bound, fixed before the run:
// power_bound of the whole state's power (the transforms round on all of it), times
// the step's half length.
TEST(CrystalLedger, ThePowerIsSummedOnTheMaskOnly) {
  const double rate = 2.0;
  const double dz = 1e-3;
  auto problem = plane_wave(8);
  in_stage_temporal(problem, rate);
  off_mask(problem, 2);
  native::GeneralState state(problem);
  keep(state);
  state.set_initial(state_of(problem, 1.0), {});
  const auto start = state.crystal_absorber_powers();
  auto end = state_of(problem, 2.0);
  for (std::size_t column = 0; column < problem.n_columns(); ++column)
    end[column * kBins + 2] *= 30.0;
  const double on = hand_energy(problem, end);
  const double off = hand_energy(problem, end, false);
  ASSERT_GT(off, 100.0 * on);
  state.adopt(end, dz);
  const auto account = state.crystal_account();
  const double expected = 0.5 * dz * (start[1] + rate * on);
  const double bound = 0.5 * dz * power_bound(problem) * rate * (on + off);
  ASSERT_GT(0.5 * dz * rate * off, 1000.0 * bound);
  EXPECT_LE(std::abs(account.temporal - expected), bound) << account.temporal;
  EXPECT_EQ(account.node_collar, 0.0);
}

// The step's removal is the trapezoid `0.5 dz (p0 + p1)` of the launch's power p0 and
// the end's p1, p0 != p1 (the end state twice the launch: p1 = 4 p0), not the rectangle
// `dz p1`, from which it differs by more than a thousand bounds (premise asserted).
// The powers are read through the state at each loaded state. Bound, fixed before the
// run: gamma(4) of the trapezoid.
TEST(CrystalLedger, AStepIsATrapezoid) {
  const double dz = 2e-3;
  auto problem = plane_wave(8);
  in_stage_temporal(problem, 1.5);
  native::GeneralState state(problem);
  keep(state);
  const auto first = state_of(problem, 1.0);
  const auto second = state_of(problem, 2.0);
  state.set_initial(second, {});
  const double p1 = state.crystal_absorber_powers()[1];
  state.set_initial(first, {});
  const double p0 = state.crystal_absorber_powers()[1];
  ASSERT_GT(p1, 3.0 * p0);
  state.adopt(second, dz);
  const double expected = 0.5 * dz * (p0 + p1);
  const double bound = gamma(4) * expected;
  ASSERT_GT(std::abs(dz * p1 - expected), 1000.0 * bound);
  const auto account = state.crystal_account();
  EXPECT_LE(std::abs(account.temporal - expected), bound) << account.temporal;
  EXPECT_LE(std::abs(account.start_powers[1] - p1), gamma(1) * p1);
}

// Two steps of lengths dz1 and dz2 = 3 dz1 add `0.5 dz1 (p0 + p1) + 0.5 dz2 (p1 + p2)`:
// each its own length, not the first's for both, from which it differs by more than a
// thousand bounds (premise asserted). Bound, fixed before the run: gamma(8) of the
// terms.
TEST(CrystalLedger, TwoStepsOfDifferentLengthUseTheirOwn) {
  const double dz1 = 1e-3;
  const double dz2 = 3.0 * dz1;
  auto problem = plane_wave(8);
  in_stage_temporal(problem, 0.75);
  native::GeneralState state(problem);
  keep(state);
  const std::array<std::vector<Complex>, 3> states{
      state_of(problem, 1.0), state_of(problem, 1.5), state_of(problem, 0.5)};
  std::array<double, 3> powers{};
  for (std::size_t index = 0; index < states.size(); ++index) {
    state.set_initial(states[index], {});
    powers[index] = state.crystal_absorber_powers()[1];
  }
  state.set_initial(states[0], {});
  state.adopt(states[1], dz1);
  state.adopt(states[2], dz2);
  const double first = 0.5 * dz1 * (powers[0] + powers[1]);
  const double second = 0.5 * dz2 * (powers[1] + powers[2]);
  const double stale = 0.5 * dz1 * (powers[1] + powers[2]);
  const double bound = gamma(8) * (first + second);
  ASSERT_GT(std::abs(second - stale), 1000.0 * bound);
  const auto account = state.crystal_account();
  EXPECT_LE(std::abs(account.temporal - (first + second)), bound) << account.temporal;
}

// A load starts the account again: after a step, a second load leaves every sum
// exactly zero (assigned, not accumulated) and the start powers the new state's,
// which differ from the finished state's by far more than their bound (premise
// asserted). Bound, fixed before the run: power_bound of the new state's power.
TEST(CrystalLedger, ALaunchResetsTheAccountAndTakesItsPowers) {
  const double dz = 1e-3;
  auto problem = plane_wave(8);
  in_stage_temporal(problem, 2.5);
  native::GeneralState state(problem);
  keep(state);
  const auto launch = state_of(problem, 3.0);
  state.set_initial(launch, {});
  const double expected = state.crystal_absorber_powers()[1];
  state.set_initial(state_of(problem, 1.0), {});
  state.adopt(state_of(problem, 2.0), dz);
  const auto before = state.crystal_account();
  ASSERT_GT(before.temporal, 0.0);
  const double bound = power_bound(problem) * expected;
  ASSERT_GT(std::abs(before.start_powers[1] - expected), 1000.0 * bound);
  state.set_initial(launch, {});
  const auto account = state.crystal_account();
  EXPECT_EQ(account.node_collar, 0.0);
  EXPECT_EQ(account.temporal, 0.0);
  EXPECT_EQ(account.mask_after_split, 0.0);
  EXPECT_EQ(account.start_powers[0], 0.0);
  EXPECT_LE(std::abs(account.start_powers[1] - expected), bound);
}

// The end of a step's trapezoid is the state being finished (adopted), not the
// committed state it started from: `0.5 dz (p0 + p1)` with p1 the adopted state's,
// against `dz p0` from the committed state, more than a thousand bounds away (premise
// asserted). Bound, fixed before the run: gamma(4) of the trapezoid.
TEST(CrystalLedger, TheEndPowerIsReadFromTheStateBeingFinished) {
  const double dz = 1e-3;
  auto problem = plane_wave(16);
  in_stage_temporal(problem, 1.0);
  native::GeneralState state(problem);
  keep(state);
  const auto committed = state_of(problem, 1.0);
  const auto finished = state_of(problem, 4.0);
  state.set_initial(finished, {});
  const double p1 = state.crystal_absorber_powers()[1];
  state.set_initial(committed, {});
  const double p0 = state.crystal_absorber_powers()[1];
  state.adopt(finished, dz);
  const double expected = 0.5 * dz * (p0 + p1);
  const double bound = gamma(4) * expected;
  ASSERT_GT(std::abs(dz * p0 - expected), 1000.0 * bound);
  EXPECT_LE(std::abs(state.crystal_account().temporal - expected), bound);
}

// Under the split the temporal channel takes the masked energy before the split less
// the energy after it and its mask: on the plane wave with bin 2 off M and a varying
// coarse rate, a state finished with content off M (adopted unmasked) adds E_M(state)
// - E(finished), its on-M energy by hand and the finished energy read back; summed off
// M as well it would add the off-M energy, far above the bound (premise asserted).
// The mask's part, `mask_after_split`, is what the mask removed after the factor: the
// same split on the problem with every bin on M keeps it, so it is the two finished
// energies' difference, above a thousand bounds (premise). No absorber acts in-stage:
// no term is formed. Bound, fixed before the run: gamma(16) of the energies and the
// split's coarse pair (32 eps per level of n_t, twice) of the energy before it.
TEST(CrystalLedger, TheSplitSStepIsTheEnergyDifference) {
  const double dz = 0.05;
  const std::vector<double> rate{0.5, 4.0, 9.0, 2.0};
  auto open = plane_wave(8);
  split_temporal(open, rate);
  auto masked = open;
  off_mask(masked, 2);
  const auto launch = state_of(masked, 1.0);
  auto end = state_of(masked, 1.5);
  for (std::size_t column = 0; column < masked.n_columns(); ++column)
    end[column * kBins + 2] *= 20.0;
  const double before = hand_energy(masked, end);
  const double off = hand_energy(masked, end, false);
  // The same split of the same masked state, on the problem with every bin on M.
  auto end_on_mask = end;
  for (std::size_t column = 0; column < masked.n_columns(); ++column)
    end_on_mask[column * kBins + 2] = Complex{};
  native::GeneralState whole(open);
  keep(whole);
  whole.set_initial(launch, {});
  whole.adopt(end_on_mask, dz);
  const double kept = whole.crystal_energy();
  native::GeneralState state(masked);
  keep(state);
  state.set_initial(launch, {});
  state.adopt(end, dz);
  const double after = state.crystal_energy();
  const double removed = before - after;
  const double bound =
      gamma(16) * (before + off) + 2.0 * 32.0 * kEpsilon * levels_of(4) * before;
  ASSERT_GT(removed, 1000.0 * bound);
  ASSERT_GT(off, 1000.0 * bound);
  const auto account = state.crystal_account();
  EXPECT_LE(std::abs(account.temporal - removed), bound) << account.temporal;
  ASSERT_GT(kept - after, 1000.0 * bound);
  EXPECT_LE(std::abs(account.mask_after_split - (kept - after)), bound)
      << account.mask_after_split;
  EXPECT_LT(account.mask_after_split, account.temporal);
  EXPECT_EQ(account.node_collar, 0.0);
  EXPECT_EQ(account.start_powers[0], 0.0);
  EXPECT_EQ(account.start_powers[1], 0.0);
  EXPECT_EQ(state.crystal_counters().account_terms, 0U);
}

// The energy statistic reads the state after the split's mask: on the plane wave with
// bins 0 and 2 off M and a coarse rate that leaves one time sample of four, the split's
// factor spreads bin 1 over every bin, and the mask that ends the split removes a
// share of the energy (the account's `mask_after_split`) comparable to the share it
// keeps, not a rounding of it (premise asserted). Through the crystal plan the
// statistic is the finished state's energy, read back and summed by hand; read before
// the mask it would carry the removed energy as well, more than a million bounds
// (premise). Bound, fixed before the run: gamma(16) of the energy.
TEST(CrystalLedger, TheEnergyStatisticReadsTheStateAfterTheSplitSMask) {
  auto problem = plane_wave(8);
  split_temporal(problem, {0.0, 400.0, 400.0, 400.0});
  off_mask(problem, 0);
  off_mask(problem, 2);
  native::GeneralState state(problem);
  keep(state);
  state.set_initial(state_of(problem, 1.0), {});
  state.adopt(state_of(problem, 1.5), 0.05);
  const auto finished = state.field_to_host();
  const double kept = hand_energy(problem, finished);
  const double bound = gamma(16) * kept;
  const double removed = state.crystal_account().mask_after_split;
  ASSERT_EQ(hand_energy(problem, finished, false), 0.0);
  ASSERT_GT(kept, 0.0);
  ASSERT_GT(removed, 0.25 * kept);
  ASSERT_GT(removed, 1e6 * bound);
  auto plan = native::test::crystal_statistics_plan({native::statistics::Stat::energy});
  plan.n_modes = problem.dims.n_modes;
  plan.n_nodes = problem.dims.n_nodes;
  const auto values = native::statistics::evaluate(state, plan, 0.0);
  ASSERT_EQ(values.size(), 1U);
  EXPECT_LE(std::abs(values[0] - kept), bound) << values[0] << " against " << kept;
}

// A channel the problem does not hold reads exactly 0.0 (assigned, never evaluated)
// and costs no term: the collar alone on a 3 x 4 grid forms one term, the in-stage
// temporal absorber alone on the plane wave one, and a problem with neither, or with
// the temporal absorber under the split only, none.
TEST(CrystalLedger, AChannelTheProblemLacksIsExactlyZero) {
  const auto collar = grid(3, 4, 8, 2.0);
  auto temporal = plane_wave(8);
  in_stage_temporal(temporal, 2.0);
  auto split = plane_wave(8);
  split_temporal(split, {1.0, 1.0, 1.0, 1.0});
  const auto none = plane_wave(8);
  const std::array<std::pair<const native::Problem*, std::array<bool, 2>>, 4> cases{{
      {&collar, {true, false}},
      {&temporal, {false, true}},
      {&split, {false, false}},
      {&none, {false, false}},
  }};
  for (std::size_t index = 0; index < cases.size(); ++index) {
    SCOPED_TRACE(index);
    const auto& [problem, held] = cases[index];
    native::GeneralState state(*problem);
    keep(state, false);
    state.set_initial(state_of(*problem, 1.0), {});
    const auto powers = state.crystal_absorber_powers();
    std::size_t terms = 0;
    for (std::size_t channel = 0; channel < 2; ++channel) {
      if (held[channel]) {
        EXPECT_GT(powers[channel], 0.0) << channel;
        ++terms;
      } else {
        EXPECT_EQ(powers[channel], 0.0) << channel;
      }
    }
    EXPECT_EQ(state.crystal_counters().account_terms, terms);
  }
}

std::vector<std::uint64_t> allocated_bytes;

// A finish that keeps the account allocates nothing on the Kokkos spaces (zero-byte
// scratch excepted): in-stage (the end's term) and under the split with a collar (the
// end's term, the energies and the start's term), after one unmeasured finish.
TEST(CrystalLedger, AnAccountedFinishAllocatesNothing) {
  auto in_stage = plane_wave(8);
  in_stage_temporal(in_stage, 1.0);
  auto split = grid(3, 4, 8, 1.5);
  split_temporal(split, {0.5, 1.0, 2.0, 1.0});
  off_mask(split, 2);
  for (const auto* problem : {&in_stage, &split}) {
    native::GeneralState state(*problem);
    keep(state);
    state.set_initial(state_of(*problem, 1.0), {});
    state.finish(1e-3);
    const auto terms = state.crystal_counters().account_terms;
    const auto previous = Kokkos::Tools::Experimental::get_callbacks();
    allocated_bytes.clear();
    Kokkos::Tools::Experimental::set_allocate_data_callback(
        [](Kokkos::Profiling::SpaceHandle /*space*/, const char* /*label*/,
           const void* /*pointer*/, const std::uint64_t size) {
          if (size > 0)
            allocated_bytes.push_back(size);
        });
    state.finish(1e-3);
    Kokkos::Tools::Experimental::set_callbacks(previous);
    EXPECT_GT(state.crystal_counters().account_terms, terms);
    EXPECT_TRUE(allocated_bytes.empty()) << allocated_bytes.size() << " allocations";
  }
}

// Through the crystal plan, `absorbed_energy` reads the account's two sums, node
// collar first; with the account not kept, the reading is refused as a logic error
// naming the account, and a finish forms no term.
TEST(CrystalLedger, EvaluationReadsTheAccount) {
  auto problem = grid(3, 4, 8, 1.5);
  in_stage_temporal(problem, 0.5);
  native::GeneralState state(problem);
  keep(state);
  state.set_initial(state_of(problem, 1.0), {});
  state.adopt(state_of(problem, 1.2), 1e-3);
  auto plan = native::test::crystal_statistics_plan(
      {native::statistics::Stat::absorbed_energy});
  plan.n_modes = problem.dims.n_modes;
  plan.n_nodes = problem.dims.n_nodes;
  const auto values = native::statistics::evaluate(state, plan, 0.0);
  const auto account = state.crystal_account();
  ASSERT_EQ(values.size(), 2U);
  ASSERT_GT(account.node_collar, 0.0);
  ASSERT_GT(account.temporal, 0.0);
  EXPECT_EQ(values[0], account.node_collar);
  EXPECT_EQ(values[1], account.temporal);

  native::GeneralState unkept(problem);
  keep(unkept, false);
  unkept.set_initial(state_of(problem, 1.0), {});
  unkept.finish(1e-3);
  EXPECT_EQ(unkept.crystal_counters().account_terms, 0U);
  try {
    static_cast<void>(native::statistics::evaluate(unkept, plan, 0.0));
    ADD_FAILURE() << "an account not kept was read";
  } catch (const std::logic_error& error) {
    EXPECT_NE(std::string(error.what())
                  .find("the crystal route's absorbed-energy account is not kept"),
              std::string::npos)
        << error.what();
  }
}

} // namespace
