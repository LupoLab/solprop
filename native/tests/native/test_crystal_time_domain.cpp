// SPDX-FileCopyrightText: 2026 John C. Travers and contributors
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The crystal route's time-domain statistics (solprop SEP 8 section 6.5): the power
// rows whose maxima are peak_power, peak_power_window and peak_power_total, on states
// built in C++ against hand values. A state of one interior bin gives a power constant
// in time, `(1/2) w_c (2 |a| / n_t)^2 (e_x h_y - e_y h_x)`, with the magnetic map `h =
// k x e / (omega mu0)` from the stored `q`, `k_z = -Im D + beta1 omega` and the lowered
// `1 / mu0`; each test moves one ingredient (the map's terms, the end bins' factor, the
// coarse count, the cross-branch terms, the window's upper edge, the column weight,
// the chunks) where a wrong reading of it lands more than 1000 rounding bounds away.
// And the bind's views counted, nothing allocated at an evaluation, the passes counted,
// the rows refused before a bind that plans them, a row no bind planned read as NaN, a
// later bind of other windows refused, and a NaN anywhere in a row its maximum.

#include "bounds.hpp"
#include "crystal_problems.hpp"
#include "solprop_native/general/general_state.hpp"
#include "solprop_native/runtime/refuse.hpp"
#include "solprop_native/session/statistics_plan.hpp"

#include <Kokkos_Core.hpp>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {

namespace native = solprop_native;
using native::Complex;
using native::statistics::Stat;

// The plane wave's three bins (omega 1, 2, 3 rad/s), four coarse samples.
constexpr std::size_t kBins = 3;
constexpr std::size_t kSamples = 4;

// One branch's three laboratory components of `F_E` at one sample.
struct Electric {
  double x, y, z;
};

// A crystal problem of `n_x` by `n_y` modes on the plane wave's bins, every sample on
// the sample mask, each column of weight 1, `q = 0`, `D = -1 + 2i`, no frame velocity,
// `F_E` zero (each test writes its own).
native::Problem time_problem(const std::size_t n_x = 1, const std::size_t n_y = 1) {
  auto problem = native::test::crystal_statistics_problem();
  const auto modes = n_x * n_y;
  problem.spatial.n_x = n_x;
  problem.spatial.n_y = n_y;
  problem.dims.n_modes = modes;
  problem.dims.n_nodes = modes;
  auto& crystal = problem.crystal;
  crystal.field_map.assign(modes * 3 * 2 * kBins, 0.0);
  crystal.phi.assign(modes * 2 * kBins, Complex(-1.0, 2.0));
  crystal.admitted.assign(modes * kBins, 1U);
  crystal.column_weight.assign(modes, 1.0);
  crystal.node_rate.assign(modes, 0.0);
  crystal.q.assign(2 * modes, 0.0);
  crystal.product_box.assign(modes, 1U);
  crystal.transverse_rate.assign(modes, 0.0);
  crystal.on_axis.assign(modes, Complex(1.0 / static_cast<double>(modes), 0.0));
  return problem;
}

// Writes branch `branch`'s components at mode `mode`, bin `bin` of the field map
// `(n_modes, 3, 2, n_omega)`.
void set_electric(native::Problem& problem, const std::size_t mode,
                  const std::size_t branch, const std::size_t bin, const Electric e) {
  auto& map = problem.crystal.field_map;
  const auto at = [&](const std::size_t component) {
    return ((mode * 3 + component) * 2 + branch) * kBins + bin;
  };
  map[at(0)] = e.x;
  map[at(1)] = e.y;
  map[at(2)] = e.z;
}

// A state of `modes` modes, flat column `mode * 2 + branch`, zero but for each `(flat
// column, bin, value)`.
using Placed = std::tuple<std::size_t, std::size_t, Complex>;

std::vector<Complex> state_of(const std::size_t modes,
                              const std::vector<Placed>& samples) {
  std::vector<Complex> state(modes * 2 * kBins);
  for (const auto& [column, bin, value] : samples)
    state[column * kBins + bin] = value;
  return state;
}

// The crystal plan of `outputs` on `modes` modes with the given windows (pairs, rad/s).
native::statistics::Plan time_plan(std::vector<Stat> outputs,
                                   const std::size_t modes = 1,
                                   std::vector<double> windows = {}) {
  auto plan = native::test::crystal_statistics_plan(std::move(outputs));
  plan.n_modes = modes;
  plan.n_nodes = modes;
  plan.windows = std::move(windows);
  return plan;
}

// The power rows of the loaded state after a bind of `plan`.
native::CrystalRows<double> rows_of(native::GeneralState& state,
                                    const native::statistics::Plan& plan) {
  state.crystal_bind_time_domain(plan);
  return state.crystal_power_rows();
}

// The text of the `BackendRefusal` `call` raises (solprop's `BackendError`); empty,
// and a failure, where it raises none. Another exception propagates.
template <class Call> std::string refusal_of(const Call& call) {
  try {
    call();
  } catch (const native::BackendRefusal& error) {
    return error.what();
  }
  ADD_FAILURE() << "no BackendRefusal was raised";
  return {};
}

// Whether every sample of `samples` is NaN.
bool all_nan(const std::span<const double> samples) {
  return std::ranges::all_of(samples,
                             [](const double sample) { return std::isnan(sample); });
}

// The axial root and the map's rows at one sample, each expression formed once.
struct Magnetic {
  double x, y, x_size, y_size;
};

Magnetic magnetic_of(const Electric e, const double q_x, const double q_y,
                     const double k_z, const double scale) {
  return {.x = (q_y * e.z - k_z * e.y) * scale,
          .y = (k_z * e.x - q_x * e.z) * scale,
          .x_size = (std::abs(q_y * e.z) + std::abs(k_z * e.y)) * scale,
          .y_size = (std::abs(k_z * e.x) + std::abs(q_x * e.z)) * scale};
}

double inverse_mu0() {
  return native::test::crystal_statistics_problem().crystal.inverse_mu0;
}

// The bound of a power row against its hand value: `gamma(32 + 2 count)` of its
// magnitude, the map (seven roundings), the pack (six), the two radix-2 levels of four
// samples, the reduction over `count` columns and its scalings counted generously.
double row_bound(const double magnitude, const std::size_t count = 1) {
  return native::test::gamma(32 + 2 * count) * magnitude;
}

// Each sample of `row` of `rows` against `expected` within `bound`.
void expect_row(const native::CrystalRows<double>& rows, const std::size_t row,
                const double expected, const double bound) {
  ASSERT_EQ(rows.values.size(), rows.rows * kSamples);
  ASSERT_LT(row, rows.rows);
  for (std::size_t sample = 0; sample < kSamples; ++sample) {
    EXPECT_NEAR(rows.values[row * kSamples + sample], expected, bound)
        << "row " << row << ", sample " << sample;
  }
}

// One sample at bin 1 (`omega = 2`) on branch 0 with all three components of `F_E`
// non-zero, `q` of two sizes and signs, `Im D = -2.5`, `beta1 = 0.8`: `k_z = 2.5 +
// 1.6`. The branch's row is `(1/2) (2 |a| / 4)^2 (e_x h_y - e_y h_x)` at every sample,
// the second branch's zero. With `e_y = 0` the row reads `h_y` alone, with `e_x = 0`
// `h_x` alone. Without the frame's `beta1 omega` it lies more than 1000 bounds away.
TEST(CrystalTimeDomain, TheMagneticMapIsTheHandValue) {
  const double q_x = 1.5;
  const double q_y = -0.7;
  const double beta1 = 0.8;
  const double im_d = -2.5;
  const double scale = inverse_mu0() / 2.0;
  const double k_z = -im_d + beta1 * 2.0;
  const double unframed = -im_d;
  const Complex a(3.0, 4.0);
  const double carried = 0.5 * (0.25 * 25.0);
  for (const Electric e : {Electric{.x = 0.6, .y = -0.3, .z = 0.45},
                           Electric{.x = 0.6, .y = 0.0, .z = 0.45},
                           Electric{.x = 0.0, .y = -0.3, .z = 0.45}}) {
    // Two modes: a plane wave's one column is at q = 0; the second holds nothing.
    auto problem = time_problem(2, 1);
    set_electric(problem, 0, 0, 1, e);
    problem.crystal.q = {q_x, q_y, 0.0, 0.0};
    problem.crystal.phi[1] = Complex(-1.0, im_d);
    problem.crystal.beta1 = beta1;
    native::GeneralState state(std::move(problem));
    state.set_initial(state_of(2, {{0, 1, a}}), {});
    const auto rows = rows_of(state, time_plan({Stat::peak_power}, 2));
    const auto h = magnetic_of(e, q_x, q_y, k_z, scale);
    const double expected = carried * (e.x * h.y - e.y * h.x);
    const double bound =
        row_bound(carried * (std::abs(e.x) * h.y_size + std::abs(e.y) * h.x_size), 2);
    const auto without = magnetic_of(e, q_x, q_y, unframed, scale);
    // Premise: the map without the frame's term reads otherwise.
    ASSERT_GT(std::abs(carried * (e.x * without.y - e.y * without.x) - expected),
              1000.0 * bound);
    expect_row(rows, 0, expected, bound);
    expect_row(rows, 1, 0.0, 0.0);
  }
}

// The stored `q` enters `F_H` as it is stored: read negated, `-e_z (q_x e_x + q_y
// e_y)` changes sign, more than 1000 bounds here.
TEST(CrystalTimeDomain, TheMagneticMapReadsTheStoredQ) {
  const Electric e{.x = 0.5, .y = 0.4, .z = 0.9};
  const double q_x = 2.0;
  const double q_y = 1.25;
  const double scale = inverse_mu0() / 2.0;
  const double k_z = -2.0;
  auto problem = time_problem(2, 1);
  set_electric(problem, 0, 1, 1, e);
  problem.crystal.q = {q_x, q_y, 0.0, 0.0};
  native::GeneralState state(std::move(problem));
  const Complex a(0.0, 2.0);
  state.set_initial(state_of(2, {{1, 1, a}}), {});
  const auto rows = rows_of(state, time_plan({Stat::peak_power}, 2));
  const double carried = 0.5 * (0.25 * 4.0);
  const auto h = magnetic_of(e, q_x, q_y, k_z, scale);
  const auto negated = magnetic_of(e, -q_x, -q_y, k_z, scale);
  const double expected = carried * (e.x * h.y - e.y * h.x);
  const double bound =
      row_bound(carried * (std::abs(e.x) * h.y_size + std::abs(e.y) * h.x_size), 2);
  ASSERT_GT(std::abs(carried * (e.x * negated.y - e.y * negated.x) - expected),
            1000.0 * bound);
  expect_row(rows, 1, expected, bound);
  expect_row(rows, 0, 0.0, 0.0);
}

// A field map with an entry off the sample mask is refused by the problem's checks, and
// content at an unadmitted bin, whatever its `D`, reads a power row of exact zeros: the
// load writes the state there to zero (each term `0 a`, each transform of zeros zero,
// on any platform). So the map's `k_z = 0` off the mask, kept as solprop forms it, is
// never reached from an admitted problem: `F_E` is zero there and the scale is 0 first.
TEST(CrystalTimeDomain, AFieldMapOffTheMaskIsRefusedAndContentOffItGivesNoPower) {
  auto refused = time_problem(2, 1);
  set_electric(refused, 0, 0, 1, {.x = 0.6, .y = -0.3, .z = 0.45});
  refused.crystal.admitted[1] = 0U;
  EXPECT_THROW(native::GeneralState{std::move(refused)}, std::invalid_argument);
  auto problem = time_problem(2, 1);
  set_electric(problem, 0, 0, 2, {.x = 0.6, .y = -0.3, .z = 0.45});
  problem.crystal.admitted[1] = 0U;
  problem.crystal.phi[1] = Complex(-1.0, -1e6);
  problem.crystal.q = {1.5, -0.7, 0.0, 0.0};
  native::GeneralState state(std::move(problem));
  state.set_initial(state_of(2, {{0, 1, Complex(1.0)}, {1, 1, Complex(2.0)}}), {});
  const auto rows = rows_of(state, time_plan({Stat::peak_power_total}, 2));
  expect_row(rows, 2, 0.0, 0.0);
}

// One column of weight 0.7, one branch, one interior bin: the analytic signals are
// `(2 a / n_t) F exp(i omega t)`, so `Re(e conj(h))` is the same at every sample,
// `(1/2) w_c (2 |a| / n_t)^2 F_E F_H` (the plane wave: `h_y = k_z e_x / (omega mu0)`).
// The product of the real signals, `2 Re e Re h`, ripples about it.
TEST(CrystalTimeDomain, OneFrequencyGivesAPowerConstantInTime) {
  auto problem = time_problem();
  problem.crystal.column_weight = {0.7};
  set_electric(problem, 0, 0, 1, {.x = 1.25, .y = 0.0, .z = 0.0});
  native::GeneralState state(std::move(problem));
  const Complex a(1.0, -2.0);
  state.set_initial(state_of(1, {{0, 1, a}}), {});
  const auto rows = rows_of(state, time_plan({Stat::peak_power}));
  const double scale = inverse_mu0() / 2.0;
  const double h_y = (-2.0 * 1.25) * scale;
  const double expected = 0.5 * 0.7 * (0.25 * 5.0) * (1.25 * h_y);
  const double bound = row_bound(std::abs(expected));
  // Premise: the real signals' product is `(1 + cos 2 phi)` times the constant at the
  // phase `phi = arg a + pi s / 2` of sample `s`: with `cos 2 arg a = -0.6` it reads
  // 0.4 and 1.6 times it, `0.6 |expected|` from the constant.
  ASSERT_GT(0.6 * std::abs(expected), 1000.0 * bound);
  expect_row(rows, 0, expected, bound);
}

// Bins 0 and `n_omega - 1` are not doubled: content at either alone gives `(1/2) w_c
// (|a| / n_t)^2 F_E F_H`, a quarter of what doubling would give.
TEST(CrystalTimeDomain, TheEndBinsAreNotDoubled) {
  for (const std::size_t bin : {std::size_t{0}, kBins - 1}) {
    auto problem = time_problem();
    set_electric(problem, 0, 0, bin, {.x = 0.9, .y = 0.0, .z = 0.0});
    native::GeneralState state(std::move(problem));
    state.set_initial(state_of(1, {{0, bin, Complex(2.0, 0.0)}}), {});
    const auto rows = rows_of(state, time_plan({Stat::peak_power}));
    const double scale = inverse_mu0() / static_cast<double>(bin + 1);
    // `k_z = -Im D + beta1 omega = -2` with `beta1 = 0`.
    const double expected = 0.5 * (0.0625 * 4.0) * (0.9 * ((-2.0 * 0.9) * scale));
    const double bound = row_bound(std::abs(expected));
    ASSERT_GT(3.0 * std::abs(expected), 1000.0 * bound);
    expect_row(rows, 0, expected, bound);
  }
}

// The pack's `1 / n_t` is the coarse count's: a fine grid of `2 n_t` or `4 n_t` samples
// leaves the rows as they are (the hand value of one interior bin on both).
TEST(CrystalTimeDomain, ThePackScalesByTheCoarseCount) {
  const double scale = inverse_mu0() / 2.0;
  const double expected = 0.5 * (0.25 * 9.0) * (0.8 * ((-2.0 * 0.8) * scale));
  const double bound = row_bound(std::abs(expected));
  for (const std::size_t n_to : {2 * kSamples, 4 * kSamples}) {
    auto problem = time_problem();
    problem.dims.n_to = n_to;
    problem.grid.time_window.assign(n_to, 1.0);
    problem.grid.carrier.assign(n_to, Complex(1.0, 0.0));
    set_electric(problem, 0, 0, 1, {.x = 0.8, .y = 0.0, .z = 0.0});
    native::GeneralState state(std::move(problem));
    state.set_initial(state_of(1, {{0, 1, Complex(0.0, 3.0)}}), {});
    const auto rows = rows_of(state, time_plan({Stat::peak_power}));
    // Premise: `1 / n_to` would read a quarter or a sixteenth of it.
    ASSERT_GT(0.75 * std::abs(expected), 1000.0 * bound);
    expect_row(rows, 0, expected, bound);
  }
}

// Two columns, both branches at one interior bin, polarised apart (`F_E` of branch 0
// along x, of branch 1 along y, both with an axial part) and tilted by their own `q`:
// the summed field's flux holds `Re(E_0 conj H_1) + Re(E_1 conj H_0)`, which do not
// cancel over the two columns. The total row is the hand value of the summed field and
// lies more than 1000 bounds from the sum of the branch rows.
TEST(CrystalTimeDomain, TheTotalIsTheFluxOfTheSummedField) {
  auto problem = time_problem(2, 1);
  const std::vector<Electric> branch0{{.x = 1.0, .y = 0.0, .z = 0.2},
                                      {.x = 0.9, .y = 0.1, .z = -0.25}};
  const std::vector<Electric> branch1{{.x = 0.0, .y = 1.0, .z = -0.3},
                                      {.x = 0.15, .y = 0.8, .z = 0.35}};
  const std::vector<double> q{3.0, -1.0, -2.0, 0.5};
  const std::vector<double> weights{0.6, 1.3};
  const std::vector<Complex> a0{Complex(1.0, 0.5), Complex(-0.4, 1.1)};
  const std::vector<Complex> a1{Complex(0.3, -0.9), Complex(0.7, 0.2)};
  for (std::size_t mode = 0; mode < 2; ++mode) {
    set_electric(problem, mode, 0, 1, branch0[mode]);
    set_electric(problem, mode, 1, 1, branch1[mode]);
  }
  problem.crystal.q = q;
  problem.crystal.column_weight = weights;
  native::GeneralState state(std::move(problem));
  state.set_initial(
      state_of(2, {{0, 1, a0[0]}, {1, 1, a1[0]}, {2, 1, a0[1]}, {3, 1, a1[1]}}), {});
  const auto rows =
      rows_of(state, time_plan({Stat::peak_power, Stat::peak_power_total}, 2));
  const double scale = inverse_mu0() / 2.0;
  const double k_z = -2.0;
  // `(2 / n_t) = 0.5` times the amplitude, each signal's constant phasor.
  double total = 0.0;
  double branches = 0.0;
  double magnitude = 0.0;
  for (std::size_t mode = 0; mode < 2; ++mode) {
    const auto h0 =
        magnetic_of(branch0[mode], q[2 * mode], q[2 * mode + 1], k_z, scale);
    const auto h1 =
        magnetic_of(branch1[mode], q[2 * mode], q[2 * mode + 1], k_z, scale);
    const Complex e_x0 = 0.5 * branch0[mode].x * a0[mode];
    const Complex e_y0 = 0.5 * branch0[mode].y * a0[mode];
    const Complex e_x1 = 0.5 * branch1[mode].x * a1[mode];
    const Complex e_y1 = 0.5 * branch1[mode].y * a1[mode];
    const Complex h_x0 = 0.5 * h0.x * a0[mode];
    const Complex h_y0 = 0.5 * h0.y * a0[mode];
    const Complex h_x1 = 0.5 * h1.x * a1[mode];
    const Complex h_y1 = 0.5 * h1.y * a1[mode];
    const auto flux = [](const Complex e_x, const Complex h_y, const Complex e_y,
                         const Complex h_x) {
      return 0.5 * (e_x * Kokkos::conj(h_y)).real() -
             0.5 * (e_y * Kokkos::conj(h_x)).real();
    };
    total += weights[mode] * flux(e_x0 + e_x1, h_y0 + h_y1, e_y0 + e_y1, h_x0 + h_x1);
    branches +=
        weights[mode] * (flux(e_x0, h_y0, e_y0, h_x0) + flux(e_x1, h_y1, e_y1, h_x1));
    magnitude +=
        weights[mode] * 0.5 *
        (Kokkos::abs(e_x0 + e_x1) * 0.5 *
             (h0.y_size * Kokkos::abs(a0[mode]) + h1.y_size * Kokkos::abs(a1[mode])) +
         Kokkos::abs(e_y0 + e_y1) * 0.5 *
             (h0.x_size * Kokkos::abs(a0[mode]) + h1.x_size * Kokkos::abs(a1[mode])));
  }
  const double bound = row_bound(magnitude, 2);
  ASSERT_GT(std::abs(total - branches), 1000.0 * bound);
  expect_row(rows, 2, total, bound);
  for (std::size_t sample = 0; sample < kSamples; ++sample) {
    EXPECT_NEAR(rows.values[sample] + rows.values[kSamples + sample], branches,
                2.0 * bound)
        << sample;
  }
}

// A window `[2, 3)` rad/s holds bin 1 (`omega = 2`) and not bin 2 (`omega = 3`, its
// upper edge): content at bins 1 and 2 reads, in the window's rows, bin 1's constant
// power alone. A window closed at its upper edge would add bin 2's and its beat with
// bin 1, more than 1000 bounds at a sample. The window-major order: window 0's two rows
// first.
TEST(CrystalTimeDomain, TheWindowGateIsHalfOpen) {
  auto problem = time_problem();
  set_electric(problem, 0, 0, 1, {.x = 0.7, .y = 0.0, .z = 0.0});
  set_electric(problem, 0, 0, 2, {.x = 0.7, .y = 0.0, .z = 0.0});
  native::GeneralState state(std::move(problem));
  state.set_initial(state_of(1, {{0, 1, Complex(1.0, 1.0)}, {0, 2, Complex(2.0)}}), {});
  const auto rows =
      rows_of(state, time_plan({Stat::peak_power_window}, 1, {0.5, 1.5, 2.0, 3.0}));
  ASSERT_EQ(rows.rows, 3U + 2U * 2U);
  const double scale = inverse_mu0() / 2.0;
  const double inside = 0.5 * (0.25 * 2.0) * (0.7 * ((-2.0 * 0.7) * scale));
  const double bound = row_bound(std::abs(inside));
  // Bin 2 alone, `(1/2) (|a| / 4)^2 e_x h_y` at `omega = 3`: what the closed edge adds,
  // beside the beat.
  const double edge =
      0.5 * (0.0625 * 4.0) * (0.7 * ((-2.0 * 0.7) * (inverse_mu0() / 3.0)));
  ASSERT_GT(std::abs(edge), 1000.0 * bound);
  // Window 0, `[0.5, 1.5)`: bin 0 alone, which holds nothing.
  expect_row(rows, 3, 0.0, 0.0);
  expect_row(rows, 4, 0.0, 0.0);
  // Window 1: bin 1 alone, branch 0.
  expect_row(rows, 5, inside, bound);
  expect_row(rows, 6, 0.0, 0.0);
}

// Two modes of weights 0.3 and 1.9, content in mode 1 (flat column 2) alone: its row is
// `(1/2) 1.9 (2 |a| / 4)^2 e_x h_y`; mode 0's weight, or a weight read per flat column,
// is more than 1000 bounds away.
TEST(CrystalTimeDomain, TheColumnWeightEntersPerMode) {
  auto problem = time_problem(2, 1);
  problem.crystal.column_weight = {0.3, 1.9};
  set_electric(problem, 1, 0, 1, {.x = 1.1, .y = 0.0, .z = 0.0});
  native::GeneralState state(std::move(problem));
  state.set_initial(state_of(2, {{2, 1, Complex(0.5, -1.5)}}), {});
  const auto rows = rows_of(state, time_plan({Stat::peak_power}, 2));
  const double carried =
      0.5 * (0.25 * 2.5) * (1.1 * ((-2.0 * 1.1) * (inverse_mu0() / 2.0)));
  const double expected = 1.9 * carried;
  const double bound = row_bound(std::abs(expected), 2);
  ASSERT_GT(std::abs(0.3 * carried - expected), 1000.0 * bound);
  expect_row(rows, 0, expected, bound);
}

// A deterministic state on every sample of `modes` modes, `F_E` of three non-zero
// components a sample and `q` a mode, all different.
native::Problem filled_problem(const std::size_t n_x, const std::size_t n_y,
                               const std::size_t chunk) {
  auto problem = time_problem(n_x, n_y);
  const auto modes = n_x * n_y;
  problem.dims.node_chunk = chunk;
  for (std::size_t mode = 0; mode < modes; ++mode) {
    const auto m = static_cast<double>(mode);
    problem.crystal.q[2 * mode] = std::sin(1.3 * m + 0.2);
    problem.crystal.q[2 * mode + 1] = std::cos(0.7 * m - 0.4);
    problem.crystal.column_weight[mode] = 1.0 + 0.01 * m;
    for (std::size_t branch = 0; branch < 2; ++branch)
      for (std::size_t bin = 0; bin < kBins; ++bin) {
        const auto s =
            m + 0.5 * static_cast<double>(branch) + 0.25 * static_cast<double>(bin);
        set_electric(problem, mode, branch, bin,
                     {.x = std::cos(s),
                      .y = 0.5 * std::sin(2.0 * s),
                      .z = 0.3 * std::cos(3.0 * s)});
      }
  }
  return problem;
}

std::vector<Complex> filled_state(const std::size_t modes) {
  std::vector<Complex> state(modes * 2 * kBins);
  for (std::size_t index = 0; index < state.size(); ++index) {
    const auto s = static_cast<double>(index);
    state[index] = Complex(std::cos(0.37 * s), std::sin(0.91 * s + 0.3));
  }
  return state;
}

// Chunks of 7 on 16 modes (two and a tail of 2) and on 108 (fifteen and a tail of 3)
// give the rows of one chunk of every mode, every row, within the rounding of the
// sums' order (`gamma(32 + 2 n_modes)` of the rows' magnitude: each `|S|` is at most
// the sum over columns and pairs of `w_c |e| |h|`, bounded here by the rows of the
// state's absolute values).
TEST(CrystalTimeDomain, ATailChunkIsTheOneChunkRows) {
  const std::vector<std::pair<std::size_t, std::size_t>> planes{{4, 4}, {9, 12}};
  for (const auto& [n_x, n_y] : planes) {
    const std::size_t modes = n_x * n_y;
    const auto plan =
        time_plan({Stat::peak_power, Stat::peak_power_total, Stat::peak_power_window},
                  modes, {1.5, 3.5});
    std::vector<std::vector<double>> found;
    const std::array<std::size_t, 2> chunks{7, modes};
    for (const std::size_t chunk : chunks) {
      native::GeneralState state(filled_problem(n_x, n_y, chunk));
      state.set_initial(filled_state(modes), {});
      found.push_back(rows_of(state, plan).values);
    }
    double magnitude = 0.0;
    for (const double value : found[1])
      magnitude = std::max(magnitude, std::abs(value));
    // Premise: the rows carry power.
    ASSERT_GT(magnitude, 0.0);
    ASSERT_EQ(found[0].size(), found[1].size());
    // The rows' magnitude stands in for each sample's `sum w_c |e| |h|`, which a state
    // of unit samples keeps within a small multiple of it; the 1000-fold margin of the
    // premises is not claimed here.
    const double bound = row_bound(static_cast<double>(modes) * magnitude, modes);
    for (std::size_t index = 0; index < found[0].size(); ++index) {
      EXPECT_NEAR(found[0][index], found[1][index], bound) << modes << " " << index;
    }
  }
}

// The plane wave's one node is a one-by-one grid: `q = 0`, so `h = k_z (-e_y, e_x) /
// (omega mu0)` and its one column of weight 0.75 gives `(1/2) 0.75 (2 |a| / 4)^2 k_z
// (e_x^2 + e_y^2) / (omega mu0)` at every sample; through the plan, `peak_power` and
// `peak_power_total` are that maximum (the second branch empty).
TEST(CrystalTimeDomain, OneNodeIsAOneByOneGrid) {
  auto problem = time_problem();
  problem.crystal.column_weight = {0.75};
  set_electric(problem, 0, 0, 1, {.x = 0.6, .y = 0.8, .z = 0.0});
  native::GeneralState state(std::move(problem));
  state.set_initial(state_of(1, {{0, 1, Complex(2.0, 0.0)}}), {});
  const auto plan = time_plan({Stat::peak_power, Stat::peak_power_total});
  state.crystal_bind_time_domain(plan);
  const auto values = native::statistics::evaluate(state, plan, 0.0);
  const double expected = 0.5 * 0.75 * (0.25 * 4.0) *
                          ((-2.0 * (0.6 * 0.6 + 0.8 * 0.8)) * (inverse_mu0() / 2.0));
  const double bound = row_bound(std::abs(expected));
  ASSERT_EQ(values.size(), 3U);
  EXPECT_NEAR(values[0], expected, bound);
  EXPECT_EQ(values[1], 0.0);
  EXPECT_NEAR(values[2], expected, bound);
}

std::vector<std::uint64_t> allocated_bytes;

// An evaluation after the bind allocates nothing on the device or the host's Kokkos
// spaces (the first evaluation included, after it) and gives the same values.
TEST(CrystalTimeDomain, AnEvaluationAllocatesNothing) {
  native::GeneralState state(filled_problem(4, 4, 7));
  state.set_initial(filled_state(16), {});
  const auto plan =
      time_plan({Stat::peak_power, Stat::peak_power_window, Stat::peak_power_total}, 16,
                {1.5, 2.5, 0.5, 3.5});
  state.crystal_bind_time_domain(plan);
  const auto first = native::statistics::evaluate(state, plan, 0.0);
  const auto previous = Kokkos::Tools::Experimental::get_callbacks();
  allocated_bytes.clear();
  Kokkos::Tools::Experimental::set_allocate_data_callback(
      [](Kokkos::Profiling::SpaceHandle /*space*/, const char* /*label*/,
         const void* /*pointer*/, const std::uint64_t size) {
        if (size > 0)
          allocated_bytes.push_back(size);
      });
  const auto again = native::statistics::evaluate(state, plan, 0.0);
  Kokkos::Tools::Experimental::set_callbacks(previous);
  EXPECT_EQ(again.size(), plan.packed_size());
  EXPECT_EQ(again, first);
  EXPECT_TRUE(allocated_bytes.empty()) << allocated_bytes.size() << " allocations";
}

// The bind's views, `8 (3 + 2 n_windows) n_t` B of rows, `n_windows n_omega` B of gates
// and `8 n_omega` B of frequencies, in the `crystal_time_domain` row; zero before a
// bind that plans one of the three and after one that plans none (no bind has made the
// frequencies, which the row counts whenever they exist).
TEST(CrystalTimeDomain, TheBindsViewsAreCountedInItsRow) {
  native::GeneralState state(time_problem());
  state.set_initial(state_of(1, {}), {});
  state.crystal_bind_time_domain(time_plan({Stat::energy}));
  EXPECT_EQ(state.memory_ledger().at("crystal_time_domain"), 0U);
  state.crystal_bind_time_domain(
      time_plan({Stat::peak_power_window}, 1, {0.5, 1.5, 1.5, 2.5, 2.5, 3.5}));
  const std::size_t windows = 3;
  EXPECT_EQ(state.memory_ledger().at("crystal_time_domain"),
            8 * (3 + 2 * windows) * kSamples + windows * kBins + 8 * kBins);
}

// Before a bind that plans one of the three, the rows are refused by name; a bind of
// none refuses nothing and allocates nothing.
TEST(CrystalTimeDomain, ThePowerRowsAreRefusedBeforeABindThatPlansThem) {
  native::GeneralState state(native::test::crystal_statistics_problem());
  state.set_initial(std::vector<Complex>(6, Complex(1.0)), {});
  EXPECT_NO_THROW(state.crystal_bind_time_domain(time_plan({Stat::energy})));
  try {
    static_cast<void>(state.crystal_power_rows());
    ADD_FAILURE() << "the power rows were formed";
  } catch (const std::invalid_argument& error) {
    EXPECT_NE(std::string(error.what()).find("peak_power_total"), std::string::npos)
        << error.what();
  }
  EXPECT_EQ(state.crystal_passes().time_domain, 0U);
}

// A reading's passes over the whole state: 2 for `peak_power_total` alone, the default
// set's (one a pair, the branches summed in the pack). Recorded, not pinned: 4 for
// `peak_power`, 6 for both, 4 more a window, as built.
TEST(CrystalTimeDomain, AReadingCountsItsPasses) {
  native::GeneralState state(filled_problem(4, 4, 7));
  state.set_initial(filled_state(16), {});
  static_cast<void>(rows_of(state, time_plan({Stat::peak_power_total}, 16)));
  EXPECT_EQ(state.crystal_passes().time_domain, 2U);
}

// After a bind of `peak_power_total` alone, the branch rows are not formed: they read
// NaN (premise, read from the rows), so `peak_power` evaluated without a bind that
// planned it is refused by name as a value that is not finite, never delivered as a
// plausible zero.
TEST(CrystalTimeDomain, ARowNoBindPlannedReadsNaNAndIsRefused) {
  native::GeneralState state(time_problem());
  state.set_initial(state_of(1, {{0, 1, Complex(1.0)}}), {});
  const auto rows = rows_of(state, time_plan({Stat::peak_power_total}));
  const std::span<const double> samples(rows.values);
  ASSERT_EQ(samples.size(), 3 * kSamples);
  ASSERT_TRUE(all_nan(samples.first(2 * kSamples)));
  ASSERT_FALSE(std::isnan(samples[2 * kSamples]));
  EXPECT_EQ(refusal_of([&] {
              static_cast<void>(native::statistics::evaluate(
                  state, time_plan({Stat::peak_power}), 0.0));
            }),
            "the crystal statistic peak_power is not finite at this plane");
}

// The windows' edges are fixed by the first bind of a start that plans
// `peak_power_window`: a later bind of the same edges in that start is accepted, one of
// other edges (the same count) is refused as a `BackendRefusal`, so no plan reads
// another plan's windows. The next start forgets them (`crystal_unbind_statistics`):
// its bind of other edges, and of another count, is accepted, and its rows hold that
// count's windows.
TEST(CrystalTimeDomain, AStartFixesItsWindowsAndTheNextStartBindsItsOwn) {
  native::GeneralState state(time_problem());
  state.set_initial(state_of(1, {}), {});
  state.crystal_bind_time_domain(time_plan({Stat::peak_power_window}, 1, {0.5, 1.5}));
  EXPECT_NO_THROW(state.crystal_bind_time_domain(
      time_plan({Stat::peak_power_window}, 1, {0.5, 1.5})));
  EXPECT_EQ(refusal_of([&] {
              state.crystal_bind_time_domain(
                  time_plan({Stat::peak_power_window}, 1, {1.5, 2.5}));
            }),
            "the crystal route's energy windows are one set a run: two plans of this "
            "run's start ask peak_power_window over different windows");
  state.crystal_unbind_statistics();
  EXPECT_NO_THROW(state.crystal_bind_time_domain(
      time_plan({Stat::peak_power_window}, 1, {1.5, 2.5, 2.5, 3.5})));
  EXPECT_EQ(state.crystal_power_rows().rows, 3U + 2U * 2U);
}

// A start forms the rows of its own plans alone. After a start that planned every
// time-domain statistic on one window (`2 (2 + 1 + 2)` passes a reading, premise), a
// start that plans `peak_power_total` alone makes 2 passes a reading and its branch
// rows read NaN; a start that plans none reads every row NaN, the earlier windows'
// included.
TEST(CrystalTimeDomain, AStartFormsOnlyTheRowsItsPlansAskFor) {
  native::GeneralState state(time_problem());
  state.set_initial(state_of(1, {{0, 1, Complex(1.0)}}), {});
  const auto every =
      time_plan({Stat::peak_power, Stat::peak_power_total, Stat::peak_power_window}, 1,
                {0.5, 1.5});
  ASSERT_EQ(rows_of(state, every).rows, 5U);
  ASSERT_EQ(state.crystal_passes().time_domain, 10U);
  state.crystal_unbind_statistics();
  const auto total = rows_of(state, time_plan({Stat::peak_power_total}));
  EXPECT_EQ(state.crystal_passes().time_domain, 12U);
  ASSERT_EQ(total.rows, 3U);
  const std::span<const double> samples(total.values);
  EXPECT_TRUE(all_nan(samples.first(2 * kSamples)));
  EXPECT_FALSE(std::isnan(samples[2 * kSamples]));
  state.crystal_unbind_statistics();
  static_cast<void>(rows_of(state, every));
  state.crystal_unbind_statistics();
  const auto none = state.crystal_power_rows();
  ASSERT_EQ(none.rows, 5U);
  EXPECT_TRUE(all_nan(none.values));
}

// Two columns at bins 1 and 2 (`omega` 2 and 3), `k_z = 2`, whose powers peak at
// different samples: the total row is their sum at each sample, and its maximum is the
// largest of the four sums, more than 1000 bounds from the sum of each column's own
// maximum (the peak taken before the column sum).
TEST(CrystalTimeDomain, ThePeakIsTakenAfterTheColumnSum) {
  auto problem = time_problem(2, 1);
  problem.crystal.phi.assign(std::size_t{4} * kBins, Complex(-1.0, -2.0));
  for (std::size_t mode = 0; mode < 2; ++mode) {
    set_electric(problem, mode, 0, 1, {.x = 1.0, .y = 0.0, .z = 0.0});
    set_electric(problem, mode, 0, 2, {.x = 1.0, .y = 0.0, .z = 0.0});
  }
  // Mode 0 in phase at sample 0, mode 1 in phase at sample 2.
  const std::vector<std::vector<Complex>> amplitudes{{Complex(1.0), Complex(2.0)},
                                                     {Complex(1.0), Complex(-2.0)}};
  native::GeneralState state(std::move(problem));
  state.set_initial(state_of(2, {{0, 1, amplitudes[0][0]},
                                 {0, 2, amplitudes[0][1]},
                                 {2, 1, amplitudes[1][0]},
                                 {2, 2, amplitudes[1][1]}}),
                    {});
  const auto plan = time_plan({Stat::peak_power_total}, 2);
  state.crystal_bind_time_domain(plan);
  const auto values = native::statistics::evaluate(state, plan, 0.0);
  // Each column's signals at sample `s`: bin 1 times `2 / n_t` and `i^s`, bin 2 (the
  // end bin) times `1 / n_t` and `(-1)^s`; `h = k_z e / (omega mu0)` per bin.
  const double k_z = 2.0;
  const std::vector<double> factor{0.0, 0.5, 0.25};
  const std::vector<Complex> phase{Complex(1.0), Complex(0.0, 1.0), Complex(-1.0),
                                   Complex(0.0, -1.0)};
  std::vector<double> sums(kSamples, 0.0);
  double peaks = 0.0;
  double magnitude = 0.0;
  for (std::size_t mode = 0; mode < 2; ++mode) {
    std::vector<double> column(kSamples);
    for (std::size_t sample = 0; sample < kSamples; ++sample) {
      Complex e(0.0);
      Complex h(0.0);
      for (const std::size_t bin : {std::size_t{1}, std::size_t{2}}) {
        Complex turn(1.0);
        for (std::size_t step = 0; step < bin; ++step)
          turn *= phase[sample];
        const Complex term = factor[bin] * amplitudes[mode][bin - 1] * turn;
        e += term;
        h += (k_z * (inverse_mu0() / static_cast<double>(bin + 1))) * term;
      }
      column[sample] = 0.5 * (e * Kokkos::conj(h)).real();
      sums[sample] += column[sample];
      magnitude = std::max(magnitude, 0.5 * Kokkos::abs(e) * Kokkos::abs(h));
    }
    peaks += *std::ranges::max_element(column);
  }
  const double expected = *std::ranges::max_element(sums);
  const double bound = row_bound(2.0 * magnitude, 2);
  ASSERT_GT(std::abs(peaks - expected), 1000.0 * bound);
  ASSERT_EQ(values.size(), 1U);
  EXPECT_NEAR(values[0], expected, bound);
}

// A row holding a NaN after a finite sample has a NaN maximum, as NumPy's `max`, and
// the evaluation refuses it by name, as solprop refuses a value that is not finite
// from a finite state. Two columns of amplitude 1e152 overflow `e h`: column 0 (`k_z =
// 2`, bin 1) to `+Inf` at every sample, column 1 (`k_z = -2`, bins 1 and 2 cancelling
// at sample 0) to `-Inf` at samples 1 to 3 and 0 at sample 0, so the total row is
// `+Inf` at sample 0 and `Inf - Inf` = NaN after it (premise, read from the rows). The
// row's maximum is NaN, and so is that of a row whose NaN sits between finite samples,
// which a maximum that skipped NaN would read as finite.
TEST(CrystalTimeDomain, ANaNInARowIsItsMaximumAndIsRefused) {
  auto problem = time_problem(2, 1);
  for (std::size_t bin = 0; bin < kBins; ++bin)
    problem.crystal.phi[bin] = Complex(-1.0, -2.0);
  set_electric(problem, 0, 0, 1, {.x = 1.0, .y = 0.0, .z = 0.0});
  set_electric(problem, 1, 0, 1, {.x = 1.0, .y = 0.0, .z = 0.0});
  set_electric(problem, 1, 0, 2, {.x = 1.0, .y = 0.0, .z = 0.0});
  native::GeneralState state(std::move(problem));
  state.set_initial(
      state_of(
          2, {{0, 1, Complex(1e152)}, {2, 1, Complex(1e152)}, {2, 2, Complex(-2e152)}}),
      {});
  const auto plan = time_plan({Stat::peak_power_total}, 2);
  const auto rows = rows_of(state, plan);
  ASSERT_EQ(rows.values.size(), rows.rows * kSamples);
  const auto total =
      std::span<const double>(rows.values).subspan(2 * kSamples, kSamples);
  ASSERT_FALSE(std::isnan(total[0]));
  ASSERT_TRUE(std::ranges::any_of(
      total, [](const double sample) { return std::isnan(sample); }));
  EXPECT_TRUE(std::isnan(native::statistics::crystal_row_max(total)));
  const std::array<double, 3> between{1.0, std::numeric_limits<double>::quiet_NaN(),
                                      2.0};
  EXPECT_TRUE(std::isnan(native::statistics::crystal_row_max(between)));
  EXPECT_EQ(refusal_of([&] {
              static_cast<void>(native::statistics::evaluate(state, plan, 0.0));
            }),
            "the crystal statistic peak_power_total is not finite at this plane");
}

} // namespace
