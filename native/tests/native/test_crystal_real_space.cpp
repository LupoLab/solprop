// SPDX-FileCopyrightText: 2026 John C. Travers and contributors
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The crystal route's real-space statistics (solprop SEP 8 section 6.5). The on-axis
// rows (on_axis_intensity, on_axis_spectrum) on states built in C++ against hand
// values: the rows are `sum_c on_axis_c T_c a_c` with the weights as given (never
// conjugated) and the closure `Z0 H_y`, `-Z0 H_x` from the magnetic map `h = k x e /
// (omega mu0)`; the axis is the interpolant the weights give at x = 0, which on an odd
// count no node holds; the spectrum weighs each bin by `w_b / d_omega`, the end bins
// included; the two pairs' power is summed before its maximum. Each test moves one
// ingredient where a wrong reading of it lands more than 1000 rounding bounds away.
// And the bind's views counted, nothing allocated at an evaluation, every pair plan of
// the monitor giving one power, and the readings refused before a bind that plans
// them. The node statistics (peak_intensity, beam_radius, fwhm_r): the node field is
// the backward transverse transform of the columns, x fastest, `1 / (n_x n_y)` once;
// the partials are the fluence on the coarse step, the peak over time and the
// magnitude; the peak is taken over every node; a short last chunk gives the one
// chunk's partials; a negative fluence is refused by name; a width rule the grid cannot
// read is refused at the bind.

#include "bounds.hpp"
#include "crystal_problems.hpp"
#include "solprop_native/general/general_state.hpp"
#include "solprop_native/session/statistics_plan.hpp"

#include <Kokkos_Core.hpp>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {

namespace native = solprop_native;
using native::Complex;
using native::statistics::Stat;

// The plane wave's three bins (omega 1, 2, 3 rad/s: the spacing 1 rad/s), four coarse
// samples, bin weights `(1, 4, 1) / 16` s (`crystal_bin_weights`).
constexpr std::size_t kBins = 3;
constexpr std::size_t kSamples = 4;

// One branch's three laboratory components of `F_E` at one sample.
struct Electric {
  double x, y, z;
};

// A crystal problem of `n_x` by `n_y` modes on the plane wave's bins, every sample on
// the sample mask, each column of weight 1, `q = 0`, `D = -1 + 2i` (so `k_z = -2`), no
// frame velocity, `F_E` zero, the on-axis weights `1 / n_modes` (each test writes its
// own).
native::Problem axis_problem(const std::size_t n_x = 1, const std::size_t n_y = 1) {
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

// The crystal plan of `outputs` on `modes` modes (`K = 0.5`, the density 0.25 s^2,
// the interior bin's weight over the spacing).
native::statistics::Plan axis_plan(std::vector<Stat> outputs,
                                   const std::size_t modes = 1) {
  auto plan = native::test::crystal_statistics_plan(std::move(outputs));
  plan.n_modes = modes;
  plan.n_nodes = modes;
  return plan;
}

// The on-axis rows of the loaded state after a bind of `plan`.
native::CrystalRows<Complex> rows_of(native::GeneralState& state,
                                     const native::statistics::Plan& plan) {
  state.crystal_bind_real_space(plan);
  return state.crystal_on_axis_rows();
}

// The value of on-axis row `row` at bin `bin`.
Complex row_at(const native::CrystalRows<Complex>& rows, const std::size_t row,
               const std::size_t bin) {
  return rows.values.at(row * kBins + bin);
}

// The evaluation of `plan` after the binds of both parts.
std::vector<double> evaluated(native::GeneralState& state,
                              const native::statistics::Plan& plan) {
  state.crystal_bind_time_domain(plan);
  state.crystal_bind_real_space(plan);
  return native::statistics::evaluate(state, plan, 0.0);
}

// The magnetic map's rows at one sample and their magnitudes, each expression formed
// once: `h_x = (q_y e_z - k_z e_y) s`, `h_y = (k_z e_x - q_x e_z) s`.
struct Magnetic {
  double x, y, x_size, y_size;
};

Magnetic magnetic_of(const Electric e, const double q_x, const double q_y,
                     const double k_z, const double scale) {
  return {.x = (q_y * e.z - k_z * e.y) * scale,
          .y = (k_z * e.x - q_x * e.z) * scale,
          .x_size = (Kokkos::abs(q_y * e.z) + Kokkos::abs(k_z * e.y)) * scale,
          .y_size = (Kokkos::abs(k_z * e.x) + Kokkos::abs(q_x * e.z)) * scale};
}

double inverse_mu0() {
  return native::test::crystal_statistics_problem().crystal.inverse_mu0;
}

double impedance() {
  return native::test::crystal_statistics_problem().crystal.impedance;
}

// The bound of an on-axis row or a spectrum against its hand value: `gamma(32 + 2
// count)` of its magnitude, the map (seven roundings), the impedance, the branches'
// and the columns' sums over `count` columns and the products counted generously.
double row_bound(const double magnitude, const std::size_t count = 1) {
  return native::test::gamma(32 + 2 * count) * magnitude;
}

// `Re(x conj(y))`.
double real_product(const Complex x, const Complex y) {
  return x.real() * y.real() + x.imag() * y.imag();
}

// The analytic signal of a one-sided spectrum of `kBins` bins on the `kSamples` coarse
// samples, written out: `z(n) = sum_b (f_b / n_t) X_b exp(2 pi i b n / n_t)`, `f_b` 1
// at both end bins and 2 between.
std::array<Complex, kSamples> analytic(const std::array<Complex, kBins>& spectrum) {
  std::array<Complex, kSamples> signal{};
  for (std::size_t sample = 0; sample < kSamples; ++sample)
    for (std::size_t bin = 0; bin < kBins; ++bin) {
      const double factor = bin == 0 || bin + 1 == kBins ? 1.0 : 2.0;
      const double phase = 2.0 * std::numbers::pi * static_cast<double>(bin * sample) /
                           static_cast<double>(kSamples);
      signal.at(sample) += factor / static_cast<double>(kSamples) * spectrum.at(bin) *
                           Kokkos::polar(1.0, phase);
    }
  return signal;
}

// `sum_b (f_b / n_t) |X_b|`, the analytic signal's bound at every sample.
double reach(const std::array<Complex, kBins>& spectrum) {
  double sum = 0.0;
  for (std::size_t bin = 0; bin < kBins; ++bin) {
    const double factor = bin == 0 || bin + 1 == kBins ? 1.0 : 2.0;
    sum += factor / static_cast<double>(kSamples) * Kokkos::abs(spectrum.at(bin));
  }
  return sum;
}

// One column (mode 40 of a 9 x 12 plane, `q = (1.5, -0.7)`) holds both branches at bin
// 1 with all three components of `F_E`; the on-axis weights are supplied with a phase
// at every mode. The four rows at bin 1 are the column's weight times `sum_j F_E[p, j]
// a_j`, `Z0 sum_j h_y a_j`, `-Z0 sum_j h_x a_j` (the magnetic map at `omega = 2`,
// `k_z = -2`), and lie more than 1000 bounds from the same with the weight
// conjugated; the other bins hold exactly nothing (each term there has a zero factor:
// the state and the map are zero).
TEST(CrystalRealSpace, TheAxisRowsOfOneColumnAreTheHandValues) {
  constexpr std::size_t n_x = 9;
  constexpr std::size_t n_y = 12;
  constexpr std::size_t modes = n_x * n_y;
  constexpr std::size_t mode = 40;
  const double q_x = 1.5;
  const double q_y = -0.7;
  const Electric e0{.x = 0.6, .y = -0.3, .z = 0.45};
  const Electric e1{.x = -0.2, .y = 0.8, .z = 0.1};
  const Complex a0(3.0, 4.0);
  const Complex a1(-1.0, 2.0);
  auto problem = axis_problem(n_x, n_y);
  for (std::size_t index = 0; index < modes; ++index)
    problem.crystal.on_axis[index] = Kokkos::polar(
        1.0 / static_cast<double>(modes), -0.37 * static_cast<double>(index + 1));
  const Complex weight = problem.crystal.on_axis[mode];
  set_electric(problem, mode, 0, 1, e0);
  set_electric(problem, mode, 1, 1, e1);
  problem.crystal.q[2 * mode] = q_x;
  problem.crystal.q[2 * mode + 1] = q_y;
  native::GeneralState state(std::move(problem));
  state.set_initial(state_of(modes, {{2 * mode, 1, a0}, {2 * mode + 1, 1, a1}}), {});
  const auto rows = rows_of(state, axis_plan({Stat::on_axis_spectrum}, modes));
  ASSERT_EQ(rows.rows, 4U);
  ASSERT_EQ(rows.values.size(), 4 * kBins);
  const double scale = inverse_mu0() / 2.0;
  const double k_z = -2.0;
  const auto h0 = magnetic_of(e0, q_x, q_y, k_z, scale);
  const auto h1 = magnetic_of(e1, q_x, q_y, k_z, scale);
  const double z0 = impedance();
  const std::array<Complex, 4> column{e0.x * a0 + e1.x * a1, e0.y * a0 + e1.y * a1,
                                      z0 * (h0.y * a0 + h1.y * a1),
                                      -z0 * (h0.x * a0 + h1.x * a1)};
  const std::array<double, 4> magnitude{
      Kokkos::abs(e0.x) * Kokkos::abs(a0) + Kokkos::abs(e1.x) * Kokkos::abs(a1),
      Kokkos::abs(e0.y) * Kokkos::abs(a0) + Kokkos::abs(e1.y) * Kokkos::abs(a1),
      z0 * (h0.y_size * Kokkos::abs(a0) + h1.y_size * Kokkos::abs(a1)),
      z0 * (h0.x_size * Kokkos::abs(a0) + h1.x_size * Kokkos::abs(a1))};
  for (std::size_t row = 0; row < 4; ++row) {
    const Complex expected = weight * column.at(row);
    const double bound = row_bound(Kokkos::abs(weight) * magnitude.at(row));
    // Premise: the conjugated weight reads otherwise.
    ASSERT_GT(Kokkos::abs(Kokkos::conj(weight) * column.at(row) - expected),
              1000.0 * bound)
        << "row " << row;
    EXPECT_LT(Kokkos::abs(row_at(rows, row, 1) - expected), bound) << "row " << row;
    for (const std::size_t bin : {std::size_t{0}, std::size_t{2}}) {
      EXPECT_EQ(row_at(rows, row, bin), Complex{}) << "row " << row << ", bin " << bin;
    }
  }
}

// Two columns of the 9 x 12 plane polarised along x (`q = 0`, so `Z0 H_y = Z0 k_z e_x
// / (omega mu0)` and the closure is the field times one real factor), with weights of
// different phase: `on_axis_spectrum` at bin 1 is `K (w_1 / d_omega) Re(A conj(G))`
// of the contracted pair, which the weights' conjugates move by `4 Im(w_0 conj w_1)
// Im(x_0 conj x_1)` times that factor, more than 1000 bounds here.
TEST(CrystalRealSpace, TheAxisWeightsAreNotConjugated) {
  constexpr std::size_t n_x = 9;
  constexpr std::size_t n_y = 12;
  constexpr std::size_t modes = n_x * n_y;
  constexpr std::array<std::size_t, 2> columns{5, 40};
  const std::array<double, 2> e_x{0.7, -1.1};
  const std::array<Complex, 2> a{Complex(1.0, 0.5), Complex(-0.4, 1.3)};
  auto problem = axis_problem(n_x, n_y);
  const std::array<Complex, 2> weights{
      Kokkos::polar(1.0 / static_cast<double>(modes), 0.4),
      Kokkos::polar(1.0 / static_cast<double>(modes), -1.2)};
  std::vector<Placed> placed;
  for (std::size_t index = 0; index < 2; ++index) {
    const auto mode = columns.at(index);
    problem.crystal.on_axis[mode] = weights.at(index);
    set_electric(problem, mode, 0, 1, {.x = e_x.at(index), .y = 0.0, .z = 0.0});
    placed.emplace_back(2 * mode, 1, a.at(index));
  }
  native::GeneralState state(std::move(problem));
  state.set_initial(state_of(modes, placed), {});
  const auto plan = axis_plan({Stat::on_axis_spectrum}, modes);
  const auto values = evaluated(state, plan);
  ASSERT_EQ(values.size(), kBins);
  const double closure = impedance() * (-2.0 * (inverse_mu0() / 2.0));
  const double factor = plan.intensity_factor * (plan.bin_weights[1] / 1.0);
  const auto spectrum = [&](const bool conjugated) {
    Complex field{};
    for (std::size_t index = 0; index < 2; ++index) {
      const Complex w =
          conjugated ? Kokkos::conj(weights.at(index)) : weights.at(index);
      field += w * (e_x.at(index) * a.at(index));
    }
    return factor * real_product(field, closure * field);
  };
  const double expected = spectrum(false);
  double held = 0.0;
  for (std::size_t index = 0; index < 2; ++index)
    held += Kokkos::abs(weights.at(index)) * Kokkos::abs(e_x.at(index)) *
            Kokkos::abs(a.at(index));
  const double bound = row_bound(factor * Kokkos::abs(closure) * held * held, modes);
  // Premise: the conjugated weights read otherwise.
  ASSERT_GT(Kokkos::abs(spectrum(true) - expected), 1000.0 * bound);
  EXPECT_NEAR(values[1], expected, bound);
  EXPECT_EQ(values[0], 0.0);
  EXPECT_EQ(values[2], 0.0);
}

// A line of nine nodes at `x = -4.5 + n` (unit spacing; an odd count, so no node at x =
// 0), its columns at `k_c = 2 pi c / 9`, the weights solprop's `exp(-i k_c x[0]) / 9`:
// columns 0 and 1 polarised along x give at bin 1 `A = w_0 X_0 + w_1 X_1`, the
// interpolant at x = 0, and `on_axis_spectrum` there `K (w_1 / d_omega) Re(A conj(G))`,
// `G` the closure, `A` times one real factor. Every node's value `(1/9) (X_0 + X_1
// exp(i k_1 (x_n - x[0])))` (the nearest two at x = -0.5 and 0.5 among them) gives a
// spectrum more than 1000 bounds away.
TEST(CrystalRealSpace, TheAxisIsTheInterpolantNotTheNearestNode) {
  constexpr std::size_t n_x = 9;
  const double x0 = -4.5;
  const double k1 = 2.0 * std::numbers::pi / static_cast<double>(n_x);
  const std::array<Complex, 2> x{Complex(1.0, 0.0), Complex(0.8, 0.3)};
  auto problem = axis_problem(n_x, 1);
  for (std::size_t mode = 0; mode < n_x; ++mode) {
    const auto signed_index =
        mode <= n_x / 2 ? static_cast<double>(mode)
                        : static_cast<double>(mode) - static_cast<double>(n_x);
    problem.crystal.on_axis[mode] =
        Kokkos::polar(1.0 / static_cast<double>(n_x), -(signed_index * k1) * x0);
  }
  const std::array<Complex, 2> weights{problem.crystal.on_axis[0],
                                       problem.crystal.on_axis[1]};
  for (std::size_t mode = 0; mode < 2; ++mode) {
    set_electric(problem, mode, 0, 1, {.x = 1.0, .y = 0.0, .z = 0.0});
    problem.crystal.q[2 * mode] = 0.0 - static_cast<double>(mode) * k1;
  }
  native::GeneralState state(std::move(problem));
  state.set_initial(state_of(n_x, {{0, 1, x[0]}, {2, 1, x[1]}}), {});
  const auto plan = axis_plan({Stat::on_axis_spectrum}, n_x);
  const auto values = evaluated(state, plan);
  ASSERT_EQ(values.size(), kBins);
  const double closure = impedance() * (-2.0 * (inverse_mu0() / 2.0));
  const double factor = plan.intensity_factor * (plan.bin_weights[1] / 1.0);
  const auto spectrum = [&](const Complex field) {
    return factor * real_product(field, closure * field);
  };
  const double expected = spectrum(weights[0] * x[0] + weights[1] * x[1]);
  const double held = Kokkos::abs(weights[0]) * Kokkos::abs(x[0]) +
                      Kokkos::abs(weights[1]) * Kokkos::abs(x[1]);
  const double bound = row_bound(factor * Kokkos::abs(closure) * held * held, n_x);
  for (std::size_t node = 0; node < n_x; ++node) {
    const auto offset = static_cast<double>(node);
    const Complex value =
        (x[0] + x[1] * Kokkos::polar(1.0, k1 * offset)) / static_cast<double>(n_x);
    // Premise: no node holds the axis's value.
    ASSERT_GT(Kokkos::abs(spectrum(value) - expected), 1000.0 * bound)
        << "node " << node;
  }
  EXPECT_NEAR(values[1], expected, bound);
}

// One column (mode 0 of two, its weight 1; the second holds nothing: a plane wave's one
// column is at q = 0) holds both branches at bin 1, `q = (1.5, -0.7)`, `Im D = -2.5`,
// `beta1 = 0.8` (so `k_z = 2.5 + 1.6`): rows 2 and 3 are `Z0 sum_j h_y a_j` and `-Z0
// sum_j h_x a_j`, more than 1000 bounds from the components swapped, from the signs
// dropped and from the free-space closure (the field rows).
TEST(CrystalRealSpace, TheClosureIsZ0TimesTheMagneticRowsWithItsSigns) {
  const double q_x = 1.5;
  const double q_y = -0.7;
  const double beta1 = 0.8;
  const double im_d = -2.5;
  const Electric e0{.x = 0.6, .y = -0.3, .z = 0.45};
  const Electric e1{.x = -0.2, .y = 0.8, .z = 0.1};
  const Complex a0(1.5, -0.5);
  const Complex a1(0.25, 2.0);
  auto problem = axis_problem(2, 1);
  set_electric(problem, 0, 0, 1, e0);
  set_electric(problem, 0, 1, 1, e1);
  problem.crystal.q = {q_x, q_y, 0.0, 0.0};
  problem.crystal.on_axis = {Complex(1.0, 0.0), Complex(0.5, 0.0)};
  problem.crystal.phi[1] = Complex(-1.0, im_d);
  problem.crystal.phi[kBins + 1] = Complex(-1.0, im_d);
  problem.crystal.beta1 = beta1;
  native::GeneralState state(std::move(problem));
  state.set_initial(state_of(2, {{0, 1, a0}, {1, 1, a1}}), {});
  const auto rows = rows_of(state, axis_plan({Stat::on_axis_intensity}, 2));
  const double scale = inverse_mu0() / 2.0;
  const double k_z = -im_d + beta1 * 2.0;
  const auto h0 = magnetic_of(e0, q_x, q_y, k_z, scale);
  const auto h1 = magnetic_of(e1, q_x, q_y, k_z, scale);
  const double z0 = impedance();
  const Complex hx = h0.x * a0 + h1.x * a1;
  const Complex hy = h0.y * a0 + h1.y * a1;
  const std::array<Complex, 2> expected{z0 * hy, -z0 * hx};
  const double bound = row_bound(z0 * ((h0.x_size + h0.y_size) * Kokkos::abs(a0) +
                                       (h1.x_size + h1.y_size) * Kokkos::abs(a1)));
  const std::array<Complex, 2> swapped{z0 * hx, -z0 * hy};
  const std::array<Complex, 2> unsigned_rows{z0 * hy, z0 * hx};
  const std::array<Complex, 2> free_space{e0.x * a0 + e1.x * a1, e0.y * a0 + e1.y * a1};
  for (std::size_t pair = 0; pair < 2; ++pair) {
    // Premise: each wrong closure reads otherwise.
    ASSERT_GT(Kokkos::abs(swapped.at(pair) - expected.at(pair)), 1000.0 * bound)
        << pair;
    ASSERT_GT(Kokkos::abs(free_space.at(pair) - expected.at(pair)), 1000.0 * bound)
        << pair;
    EXPECT_LT(Kokkos::abs(row_at(rows, 2 + pair, 1) - expected.at(pair)), bound)
        << pair;
  }
  ASSERT_GT(Kokkos::abs(unsigned_rows[1] - expected[1]), 1000.0 * bound);
}

// Unit amplitude at an end bin (0 or `n_omega - 1`, both on the mask) of the plane
// wave, polarised along x: `on_axis_spectrum` there is `K (w_b / d_omega) E_x Z0 H_y`,
// the end bin's weight `dt / n_t = 1/16` s over the spacing 1 rad/s, a quarter of the
// density `2 dt^2 / pi` (0.25 s^2 here, the interior bins' value), which lies more than
// 1000 bounds away; the other bins hold exactly nothing.
TEST(CrystalRealSpace, TheOnAxisSpectrumWeighsTheEndBinsByTheBinWeights) {
  for (const std::size_t bin : {std::size_t{0}, kBins - 1}) {
    auto problem = axis_problem();
    set_electric(problem, 0, 0, bin, {.x = 0.9, .y = 0.0, .z = 0.0});
    native::GeneralState state(std::move(problem));
    state.set_initial(state_of(1, {{0, bin, Complex(1.0, 0.0)}}), {});
    const auto plan = axis_plan({Stat::on_axis_spectrum});
    const auto values = evaluated(state, plan);
    ASSERT_EQ(values.size(), kBins);
    const double scale = inverse_mu0() / static_cast<double>(bin + 1);
    const double product = 0.9 * (impedance() * ((-2.0 * 0.9) * scale));
    const double expected = plan.intensity_factor * (0.0625 / 1.0) * product;
    const double bound = row_bound(Kokkos::abs(expected));
    // Premise: the density at the end bin reads otherwise.
    ASSERT_GT(
        Kokkos::abs(plan.intensity_factor * plan.spectral_density * product - expected),
        1000.0 * bound);
    for (std::size_t other = 0; other < kBins; ++other) {
      if (other == bin) {
        EXPECT_NEAR(values[other], expected, bound) << bin;
      } else {
        EXPECT_EQ(values[other], 0.0) << bin << " " << other;
      }
    }
  }
}

// The plane wave's branch 0 polarised along x and branch 1 along y, each at bins 1 and
// 2 (`q = 0`): each pair's power `Re(z(A_p) conj(z(G_p)))` oscillates over the four
// samples, the x pair's peaking where the y pair's dips (their bins' relative phases
// opposite). `on_axis_intensity` is `K max_t` of the two summed, the hand value from
// the written-out analytic signals, more than 1000 bounds below `K` times the sum of
// each pair's maximum.
TEST(CrystalRealSpace, ThePairsAreSummedBeforeTheMaximum) {
  auto problem = axis_problem();
  for (const std::size_t bin : {std::size_t{1}, std::size_t{2}}) {
    set_electric(problem, 0, 0, bin, {.x = 1.0, .y = 0.0, .z = 0.0});
    set_electric(problem, 0, 1, bin, {.x = 0.0, .y = 1.0, .z = 0.0});
  }
  const std::array<Complex, kBins> a0{Complex{}, Complex(1.0, 0.0), Complex(1.0, 0.0)};
  const std::array<Complex, kBins> a1{Complex{}, Complex(1.0, 0.0), Complex(-1.0, 0.0)};
  native::GeneralState state(std::move(problem));
  state.set_initial(
      state_of(1, {{0, 1, a0[1]}, {0, 2, a0[2]}, {1, 1, a1[1]}, {1, 2, a1[2]}}), {});
  const auto plan = axis_plan({Stat::on_axis_intensity});
  const auto values = evaluated(state, plan);
  ASSERT_EQ(values.size(), 1U);
  // `G_x = Z0 h_y a_0 = Z0 k_z s_b a_0`, `G_y = -Z0 h_x a_1 = Z0 k_z s_b a_1`, `k_z =
  // -2`, `s_b = 1 / (omega_b mu0)`.
  std::array<Complex, kBins> g0{};
  std::array<Complex, kBins> g1{};
  for (std::size_t bin = 1; bin < kBins; ++bin) {
    const double closure =
        impedance() * (-2.0 * (inverse_mu0() / static_cast<double>(bin + 1)));
    g0.at(bin) = closure * a0.at(bin);
    g1.at(bin) = closure * a1.at(bin);
  }
  const auto z_x = analytic(a0);
  const auto z_gx = analytic(g0);
  const auto z_y = analytic(a1);
  const auto z_gy = analytic(g1);
  double summed = -std::numeric_limits<double>::infinity();
  double peak_x = summed;
  double peak_y = summed;
  for (std::size_t sample = 0; sample < kSamples; ++sample) {
    const double p_x = real_product(z_x.at(sample), z_gx.at(sample));
    const double p_y = real_product(z_y.at(sample), z_gy.at(sample));
    summed = std::max(summed, p_x + p_y);
    peak_x = std::max(peak_x, p_x);
    peak_y = std::max(peak_y, p_y);
  }
  const double expected = plan.intensity_factor * summed;
  const double bound = row_bound(plan.intensity_factor *
                                 (reach(a0) * reach(g0) + reach(a1) * reach(g1)));
  // Premise: the pairs' maxima summed read otherwise.
  ASSERT_GT(plan.intensity_factor * (peak_x + peak_y) - expected, 1000.0 * bound);
  EXPECT_NEAR(values[0], expected, bound);
}

// The plane wave's one node is a one-by-one grid, its one weight 1: one interior bin
// `(e_x, e_y) = (0.6, 0.8)`, `q = 0`, gives the constant power `(1/4) a^2 Z0 k_z
// (e_x^2 + e_y^2) / (omega mu0)`; `on_axis_intensity` is `K` times it, and with `K =
// eps0 c / 2` (so `K Z0 = 1/2`) the column of weight 1's `peak_power_total` within
// both bounds; `on_axis_spectrum` at bin 1 is `K (w_1 / d_omega)` times four times it.
TEST(CrystalRealSpace, OneNodeIsAOneByOneGrid) {
  auto problem = axis_problem();
  set_electric(problem, 0, 0, 1, {.x = 0.6, .y = 0.8, .z = 0.0});
  const double epsilon0 = problem.crystal.epsilon0;
  native::GeneralState state(std::move(problem));
  state.set_initial(state_of(1, {{0, 1, Complex(2.0, 0.0)}}), {});
  auto plan = axis_plan(
      {Stat::on_axis_intensity, Stat::on_axis_spectrum, Stat::peak_power_total});
  plan.intensity_factor = 0.5 * epsilon0 * 299792458.0;
  const auto values = evaluated(state, plan);
  ASSERT_EQ(values.size(), 2 + kBins);
  const double power =
      0.25 * 4.0 *
      (impedance() * ((-2.0 * (0.6 * 0.6 + 0.8 * 0.8)) * (inverse_mu0() / 2.0)));
  const double intensity = plan.intensity_factor * power;
  const double bound = row_bound(Kokkos::abs(intensity));
  EXPECT_NEAR(values[0], intensity, bound);
  const double spectrum = plan.intensity_factor * (0.25 / 1.0) * (4.0 * power);
  EXPECT_NEAR(values[2], spectrum, row_bound(Kokkos::abs(spectrum)));
  EXPECT_EQ(values[1], 0.0);
  EXPECT_EQ(values[3], 0.0);
  EXPECT_NEAR(values[0], values[4], 2.0 * bound);
}

native::Problem filled_problem(const std::size_t n_x, const std::size_t n_y,
                               const std::size_t chunk) {
  auto problem = axis_problem(n_x, n_y);
  const auto modes = n_x * n_y;
  problem.dims.node_chunk = chunk;
  for (std::size_t mode = 0; mode < modes; ++mode) {
    const auto m = static_cast<double>(mode);
    problem.crystal.q[2 * mode] = std::sin(1.3 * m + 0.2);
    problem.crystal.q[2 * mode + 1] = std::cos(0.7 * m - 0.4);
    problem.crystal.on_axis[mode] =
        Kokkos::polar(1.0 / static_cast<double>(modes), 0.9 * m - 0.3);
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

// The power is transformed by the monitor's two-row plan, whichever it is: a chunk of
// 1 (its full plan), a chunk of 5 on 16 modes (a tail of one, its tail plan), and
// chunks of 7 and 16 (its pair plan) give one power row, within the transforms'
// rounding (`gamma(16)` of each sample's `sum_p |z(A_p)| |z(G_p)|`, bounded by the
// rows' reach).
TEST(CrystalRealSpace, EveryPairPlanGivesOnePower) {
  constexpr std::size_t modes = 16;
  const auto plan = axis_plan({Stat::on_axis_intensity}, modes);
  std::vector<std::vector<double>> found;
  double magnitude = 0.0;
  for (const std::size_t chunk :
       {std::size_t{1}, std::size_t{5}, std::size_t{7}, std::size_t{16}}) {
    native::GeneralState state(filled_problem(4, 4, chunk));
    state.set_initial(filled_state(modes), {});
    const auto rows = rows_of(state, plan);
    std::array<std::array<Complex, kBins>, 4> spectra{};
    for (std::size_t row = 0; row < 4; ++row)
      for (std::size_t bin = 0; bin < kBins; ++bin)
        spectra.at(row).at(bin) = row_at(rows, row, bin);
    magnitude =
        reach(spectra[0]) * reach(spectra[2]) + reach(spectra[1]) * reach(spectra[3]);
    found.push_back(state.crystal_on_axis_power());
  }
  // Premise: the row carries power.
  ASSERT_GT(magnitude, 0.0);
  const double bound = native::test::gamma(16) * magnitude;
  for (std::size_t chunk = 0; chunk + 1 < found.size(); ++chunk) {
    ASSERT_EQ(found[chunk].size(), kSamples);
    for (std::size_t sample = 0; sample < kSamples; ++sample) {
      EXPECT_NEAR(found[chunk][sample], found.back()[sample], bound) << chunk;
    }
  }
}

std::vector<std::uint64_t> allocated_bytes;

// An evaluation after the bind allocates nothing on the device or the host's Kokkos
// spaces (the first evaluation done before counting) and gives the same values.
TEST(CrystalRealSpace, AnEvaluationAllocatesNothing) {
  native::GeneralState state(filled_problem(4, 4, 7));
  state.set_initial(filled_state(16), {});
  const auto plan = axis_plan({Stat::on_axis_intensity, Stat::on_axis_spectrum}, 16);
  const auto first = evaluated(state, plan);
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
  // One workspace's plans serve both evaluations: no plan pins are needed.
  EXPECT_EQ(again, first);
  EXPECT_TRUE(allocated_bytes.empty()) << allocated_bytes.size() << " allocations";
}

// The bind's views: `4 16 n_omega` B of on-axis rows, `8 n_t` B of their power and `16
// n_modes` B of device on-axis weights in the `crystal_real_space` row, and the device
// frequencies' `8 n_omega` B in `crystal_time_domain`; both zero after a bind that
// plans neither on-axis statistic.
TEST(CrystalRealSpace, TheBindsViewsAreCountedInItsRow) {
  constexpr std::size_t modes = 16;
  native::GeneralState state(axis_problem(4, 4));
  state.set_initial(state_of(modes, {}), {});
  state.crystal_bind_real_space(axis_plan({Stat::energy}, modes));
  EXPECT_EQ(state.memory_ledger().at("crystal_real_space"), 0U);
  EXPECT_EQ(state.memory_ledger().at("crystal_time_domain"), 0U);
  state.crystal_bind_real_space(axis_plan({Stat::on_axis_spectrum}, modes));
  EXPECT_EQ(state.memory_ledger().at("crystal_real_space"),
            std::size_t{4} * 16 * kBins + 8 * kSamples + 16 * modes);
  EXPECT_EQ(state.memory_ledger().at("crystal_time_domain"), 8 * kBins);
}

// Before a bind that plans one of them the on-axis rows and their power, and the node
// partials, the node field and the plane's moments, are refused by name. A bind of
// neither refuses nothing and allocates nothing; `validate` admits a crystal plan with
// a width rule (whether a fluence width needs one is the bind's to refuse).
TEST(CrystalRealSpace, TheReadingsAreRefusedBeforeABindThatPlansThem) {
  native::GeneralState state(native::test::crystal_statistics_problem());
  state.set_initial(std::vector<Complex>(6, Complex(1.0)), {});
  const auto refused = [](const auto& call, const std::string& expected) {
    try {
      call();
      ADD_FAILURE() << "ran: " << expected;
    } catch (const std::invalid_argument& error) {
      EXPECT_NE(std::string(error.what()).find(expected), std::string::npos)
          << error.what();
    }
  };
  EXPECT_NO_THROW(state.crystal_bind_real_space(
      native::test::crystal_statistics_plan({Stat::energy})));
  const std::string unbound = "the on-axis rows of the real-space statistics "
                              "(on_axis_intensity, on_axis_spectrum) are read after a "
                              "bind that plans one of them";
  refused([&] { static_cast<void>(state.crystal_on_axis_rows()); }, unbound);
  refused([&] { static_cast<void>(state.crystal_on_axis_power()); }, unbound);
  const std::string nodes = "the node partials of the real-space statistics "
                            "(peak_intensity, beam_radius, fwhm_r) are read after a "
                            "bind that plans one of them";
  refused([&] { static_cast<void>(state.crystal_node_partials()); }, nodes);
  refused([&] { static_cast<void>(state.crystal_node_field()); }, nodes);
  refused([&] { static_cast<void>(state.plane_fluence_moments()); },
          "the plane's fluence moments need the node partials, which no bind has "
          "allocated on this problem");
  EXPECT_EQ(state.memory_ledger().at("crystal_real_space"), 0U);
  auto plan = native::test::crystal_statistics_plan({Stat::energy});
  plan.widths = native::statistics::Widths::plane;
  EXPECT_NO_THROW(plan.validate());
}

// ------------------------------------------------------------- the node statistics

// A node problem of `n_x` by `n_y` modes: `axis_problem`'s, its three bins at omega =
// 2, 4, 6 rad/s (a spacing other than 1, and `s_b = inverse_mu0 / omega_b` other than
// `1 / (b + 1)`).
native::Problem node_problem(const std::size_t n_x, const std::size_t n_y) {
  auto problem = axis_problem(n_x, n_y);
  problem.grid.omega = {2.0, 4.0, 6.0};
  return problem;
}

// `Im D = -omega_b` at every sample, so `k_z = omega_b` and `k_z s_b = inverse_mu0`:
// for a field along x alone (`e_y = e_z = 0`) the closure `Z0 H_y` is `Z0 inverse_mu0`
// times the field at every column and bin, and the flux `Re(E conj(G))` is that factor
// times `|E|^2`, nonnegative at every node and sample.
void forward_beam(native::Problem& problem) {
  const auto modes = problem.dims.n_modes;
  for (std::size_t column = 0; column < 2 * modes; ++column)
    for (std::size_t bin = 0; bin < kBins; ++bin)
      problem.crystal.phi[column * kBins + bin] =
          Complex(-1.0, -problem.grid.omega[bin]);
}

// The plan of `outputs` on an `n_x` by `n_y` grid with its width rule: a line's x (unit
// spacing about 0) for `n_y = 1`, else a plane's x and y (spacing 1.5 in y) and eight
// ring angles; `exp(-2)`, and the term count `2 n_t + n_modes`.
native::statistics::Plan node_plan(std::vector<Stat> outputs, const std::size_t n_x,
                                   const std::size_t n_y) {
  auto plan = axis_plan(std::move(outputs), n_x * n_y);
  plan.width_terms = 2 * kSamples + n_x * n_y;
  plan.e2_fraction = std::exp(-2.0);
  for (std::size_t ix = 0; ix < n_x; ++ix)
    plan.width_x.push_back(static_cast<double>(ix) -
                           0.5 * static_cast<double>(n_x - 1));
  if (n_y == 1) {
    plan.widths = native::statistics::Widths::line;
    return plan;
  }
  plan.widths = native::statistics::Widths::plane;
  for (std::size_t iy = 0; iy < n_y; ++iy)
    plan.width_y.push_back(
        1.5 * (static_cast<double>(iy) - 0.5 * static_cast<double>(n_y - 1)));
  for (std::size_t angle = 0; angle < 8; ++angle) {
    const double theta = 2.0 * std::numbers::pi * static_cast<double>(angle) / 8.0;
    plan.ring_cosines.push_back(std::cos(theta));
    plan.ring_sines.push_back(std::sin(theta));
  }
  return plan;
}

// The node field's sample of row `row` (`E_x, E_y, Z0 H_y`) at bin `bin` and node
// `node`: rows of the scratch's stride, each `(n_omega, n_y, n_x)` flat.
Complex field_at(const native::CrystalRows<Complex>& field, const std::size_t row,
                 const std::size_t bin, const std::size_t node,
                 const std::size_t plane) {
  const std::size_t stride = field.values.size() / field.rows;
  return field.values.at(row * stride + bin * plane + node);
}

// One column of the 9 x 12 plane at FFT index `(c_x, c_y) = (2, 3)` (mode `3 9 + 2`),
// polarised along x (`e_x = 0.6`, branch 0, bin 1): its node field, read after the node
// pass's synthesis and transverse transform.
struct OneColumn {
  static constexpr std::size_t n_x = 9;
  static constexpr std::size_t n_y = 12;
  static constexpr std::size_t modes = n_x * n_y;
  static constexpr std::size_t c_x = 2;
  static constexpr std::size_t c_y = 3;
  Complex amplitude{1.5, -0.8};
  double e_x = 0.6;
  native::CrystalRows<Complex> field;

  OneColumn() {
    auto problem = node_problem(n_x, n_y);
    const std::size_t mode = c_y * n_x + c_x;
    set_electric(problem, mode, 0, 1, {.x = e_x, .y = 0.0, .z = 0.0});
    native::GeneralState state(std::move(problem));
    state.set_initial(state_of(modes, {{2 * mode, 1, amplitude}}), {});
    state.crystal_bind_real_space(node_plan({Stat::peak_intensity}, n_x, n_y));
    field = state.crystal_node_field();
  }
  // `(e_x a / (n_x n_y)) exp(sign 2 pi i (c_x x / n_x + c_y y / n_y))` at node `node`:
  // the backward transform's phase for `sign = +1`, the forward's for `-1`.
  [[nodiscard]] Complex value(const std::size_t node, const double sign) const {
    const std::size_t ix = node % n_x;
    const std::size_t iy = node / n_x;
    const double phase = 2.0 * std::numbers::pi *
                         (static_cast<double>(c_x * ix) / static_cast<double>(n_x) +
                          static_cast<double>(c_y * iy) / static_cast<double>(n_y));
    return e_x * amplitude / static_cast<double>(modes) *
           Kokkos::polar(1.0, sign * phase);
  }
  // The transform's normwise rounding at one node: `gamma(64)` of the 2-norm of the
  // node field, `|e_x a| / sqrt(n_x n_y)`.
  [[nodiscard]] double bound() const {
    return native::test::gamma(64) * e_x * Kokkos::abs(amplitude) /
           std::sqrt(static_cast<double>(modes));
  }
};

// The node field of one column is `(e_x a / (n_x n_y)) exp(+2 pi i (c_x x / n_x + c_y y
// / n_y))` at every node of bin 1, `1 / (n_x n_y)` once (numpy's `ifft2`); its other
// bins and its `E_y` row hold exactly nothing. Premise: the three rows are the
// scratch's volumes, unpadded (`3 n_omega n_x n_y` values).
TEST(CrystalRealSpace, TheNodeFieldOfOneColumnIsTheHandValue) {
  const OneColumn column;
  const auto& field = column.field;
  ASSERT_EQ(field.rows, 3U);
  ASSERT_EQ(field.values.size(), 3 * kBins * OneColumn::modes);
  for (std::size_t node = 0; node < OneColumn::modes; ++node) {
    EXPECT_LT(Kokkos::abs(field_at(field, 0, 1, node, OneColumn::modes) -
                          column.value(node, 1.0)),
              column.bound())
        << node;
    for (const std::size_t bin : {std::size_t{0}, std::size_t{2}}) {
      EXPECT_EQ(field_at(field, 0, bin, node, OneColumn::modes), Complex{}) << node;
    }
    for (std::size_t bin = 0; bin < kBins; ++bin) {
      EXPECT_EQ(field_at(field, 1, bin, node, OneColumn::modes), Complex{}) << node;
    }
  }
}

// The same column read at node (1, 1): the backward transform's phase `+2 pi (2 / 9 + 3
// / 12)`, more than 1000 bounds from the forward transform's, its conjugate.
TEST(CrystalRealSpace, TheTransverseTransformRunsBackward) {
  const OneColumn column;
  const std::size_t node = OneColumn::n_x + 1;
  const Complex found = field_at(column.field, 0, 1, node, OneColumn::modes);
  // Premise: the forward transform reads otherwise.
  ASSERT_GT(Kokkos::abs(column.value(node, -1.0) - column.value(node, 1.0)),
            1000.0 * column.bound());
  EXPECT_LT(Kokkos::abs(found - column.value(node, 1.0)), column.bound());
}

// A column at `(c_x, c_y) = (1, 0)` of the 9 x 12 plane: its node field varies along x
// (node index fastest) and not along y; read as `(n_x, n_y)` it would vary along the
// other axis. Premise: two neighbours in x differ by more than 1000 bounds.
TEST(CrystalRealSpace, TheGridIsXFastest) {
  constexpr std::size_t n_x = 9;
  constexpr std::size_t n_y = 12;
  constexpr std::size_t modes = n_x * n_y;
  const Complex a(0.7, 0.2);
  auto problem = node_problem(n_x, n_y);
  set_electric(problem, 1, 0, 1, {.x = 1.0, .y = 0.0, .z = 0.0});
  native::GeneralState state(std::move(problem));
  state.set_initial(state_of(modes, {{2, 1, a}}), {});
  state.crystal_bind_real_space(node_plan({Stat::peak_intensity}, n_x, n_y));
  const auto field = state.crystal_node_field();
  const double bound =
      native::test::gamma(64) * Kokkos::abs(a) / std::sqrt(static_cast<double>(modes));
  // Premise: x varies.
  ASSERT_GT(
      Kokkos::abs(field_at(field, 0, 1, 1, modes) - field_at(field, 0, 1, 0, modes)),
      1000.0 * bound);
  for (std::size_t iy = 1; iy < n_y; ++iy)
    for (std::size_t ix = 0; ix < n_x; ++ix) {
      EXPECT_LT(Kokkos::abs(field_at(field, 0, 1, iy * n_x + ix, modes) -
                            field_at(field, 0, 1, ix, modes)),
                2.0 * bound)
          << ix << " " << iy;
    }
}

// The plane wave's one node (no transverse transform) with branch 0 along x and branch
// 1 along y at bins 1 and 2: the partials are, from the written-out analytic signals
// `z` of `E_x`, `G_x = Z0 h_y a_0`, `E_y`, `G_y = -Z0 h_x a_1` (`k_z = -2`), the
// fluence `dt sum_t K I` on the coarse step (`dt = 0.25`), `max_t K I` and `K dt sum_t
// sum_p |z_E| |z_G|`, `I = sum_p Re(z_E conj(z_G))`. Premises: the fluence on the fine
// step (`dt n_t / n_to`) and the peak taken as the mean lie more than 1000 bounds away.
TEST(CrystalRealSpace, ThePartialsOfOneToneAreTheHandValues) {
  auto problem = node_problem(1, 1);
  for (const std::size_t bin : {std::size_t{1}, std::size_t{2}}) {
    set_electric(problem, 0, 0, bin, {.x = 0.6, .y = 0.0, .z = 0.0});
    set_electric(problem, 0, 1, bin, {.x = 0.0, .y = 0.8, .z = 0.0});
  }
  const auto n_to = problem.dims.n_to;
  const double dt = problem.grid.dt;
  const std::vector<double> omega = problem.grid.omega;
  // Real at bin 2, the Nyquist bin of `n_t = 4`, whose imaginary part solprop's
  // `irfft` drops and native's pack keeps (no route state has one: `F_E` is zero at
  // both end bins).
  const std::array<Complex, kBins> a0{Complex{}, Complex(1.0, 0.5), Complex(-0.3)};
  const std::array<Complex, kBins> a1{Complex{}, Complex(0.4, -0.2), Complex(0.9)};
  native::GeneralState state(std::move(problem));
  state.set_initial(
      state_of(1, {{0, 1, a0[1]}, {0, 2, a0[2]}, {1, 1, a1[1]}, {1, 2, a1[2]}}), {});
  const auto plan = node_plan({Stat::peak_intensity}, 1, 1);
  state.crystal_bind_real_space(plan);
  const auto partials = state.crystal_node_partials();
  ASSERT_EQ(partials.rows, 1U);
  ASSERT_EQ(partials.values.size(), 3U);
  std::array<Complex, kBins> e_x{};
  std::array<Complex, kBins> g_x{};
  std::array<Complex, kBins> e_y{};
  std::array<Complex, kBins> g_y{};
  for (std::size_t bin = 1; bin < kBins; ++bin) {
    const double scale = inverse_mu0() / omega[bin];
    const auto h0 = magnetic_of({.x = 0.6, .y = 0.0, .z = 0.0}, 0.0, 0.0, -2.0, scale);
    const auto h1 = magnetic_of({.x = 0.0, .y = 0.8, .z = 0.0}, 0.0, 0.0, -2.0, scale);
    e_x.at(bin) = 0.6 * a0.at(bin);
    g_x.at(bin) = impedance() * (h0.y * a0.at(bin));
    e_y.at(bin) = 0.8 * a1.at(bin);
    g_y.at(bin) = -impedance() * (h1.x * a1.at(bin));
  }
  const auto z_ex = analytic(e_x);
  const auto z_gx = analytic(g_x);
  const auto z_ey = analytic(e_y);
  const auto z_gy = analytic(g_y);
  const double factor = plan.intensity_factor;
  double sum = 0.0;
  double peak = -std::numeric_limits<double>::infinity();
  double magnitude = 0.0;
  for (std::size_t sample = 0; sample < kSamples; ++sample) {
    const double value = factor * (real_product(z_ex.at(sample), z_gx.at(sample)) +
                                   real_product(z_ey.at(sample), z_gy.at(sample)));
    sum += value;
    peak = std::max(peak, value);
    magnitude += Kokkos::abs(z_ex.at(sample)) * Kokkos::abs(z_gx.at(sample)) +
                 Kokkos::abs(z_ey.at(sample)) * Kokkos::abs(z_gy.at(sample));
  }
  const double fluence = dt * sum;
  const double reached = reach(e_x) * reach(g_x) + reach(e_y) * reach(g_y);
  const double peak_bound = native::test::gamma(64) * factor * reached;
  const double fluence_bound =
      native::test::gamma(64) * factor * dt * static_cast<double>(kSamples) * reached;
  const double fine = dt * static_cast<double>(kSamples) / static_cast<double>(n_to);
  // Premises: the fine step's fluence and the mean for the peak read otherwise.
  ASSERT_GT(Kokkos::abs(fine * sum - fluence), 1000.0 * fluence_bound);
  ASSERT_GT(Kokkos::abs(sum / static_cast<double>(kSamples) - peak),
            1000.0 * peak_bound);
  EXPECT_NEAR(partials.values[0], fluence, fluence_bound);
  EXPECT_NEAR(partials.values[1], peak, peak_bound);
  EXPECT_NEAR(partials.values[2], factor * dt * magnitude, fluence_bound);
}

// Two nodes (a 2 x 1 line, `forward_beam`, so `I = c |z_E|^2`, `c = Z0 inverse_mu0`):
// node 0 holds `(0, 1, 1)` over the bins, a short bright pulse; node 1 `(0, 1.25, 0)`,
// a long weak one, brighter in fluence. `peak_intensity` is the peak over every node
// and sample, at node 0, more than 1000 bounds above node 1's peak (premises: node 1's
// fluence the larger, read from the partials too).
TEST(CrystalRealSpace, ThePeakIsTakenOverEveryNode) {
  auto problem = node_problem(2, 1);
  forward_beam(problem);
  for (std::size_t mode = 0; mode < 2; ++mode)
    for (std::size_t bin = 1; bin < kBins; ++bin)
      set_electric(problem, mode, 0, bin, {.x = 1.0, .y = 0.0, .z = 0.0});
  const std::array<Complex, kBins> bright{Complex{}, Complex(1.0), Complex(1.0)};
  const std::array<Complex, kBins> weak{Complex{}, Complex(1.25), Complex{}};
  // The columns whose backward transform `(X_0 + (-1)^n X_1) / 2` gives the two nodes.
  std::vector<Placed> placed;
  placed.reserve(2 * (kBins - 1));
  for (std::size_t bin = 1; bin < kBins; ++bin) {
    placed.emplace_back(0, bin, bright.at(bin) + weak.at(bin));
    placed.emplace_back(2, bin, bright.at(bin) - weak.at(bin));
  }
  native::GeneralState state(std::move(problem));
  state.set_initial(state_of(2, placed), {});
  const auto plan = node_plan({Stat::peak_intensity}, 2, 1);
  const auto values = evaluated(state, plan);
  ASSERT_EQ(values.size(), 1U);
  const auto partials = state.crystal_node_partials();
  const double c = impedance() * inverse_mu0();
  const double factor = plan.intensity_factor;
  const auto node_peak = [&](const std::array<Complex, kBins>& spectrum) {
    const auto z = analytic(spectrum);
    double best = -std::numeric_limits<double>::infinity();
    for (const Complex sample : z)
      best = std::max(best, factor * real_product(sample, c * sample));
    return best;
  };
  const double expected = node_peak(bright);
  const double bound =
      native::test::gamma(64) * factor * c *
      std::max(reach(bright) * reach(bright), reach(weak) * reach(weak));
  // Premises: node 1 is the brighter in fluence, and its peak reads otherwise.
  ASSERT_GT(partials.values[3], partials.values[0]);
  ASSERT_GT(expected - node_peak(weak), 1000.0 * bound);
  EXPECT_NEAR(values[0], expected, bound);
}

// A beam along x on the 9 x 12 plane (`forward_beam`; each column's own `e_x`), its
// state `filled_state`, at node chunk `chunk`.
native::Problem beam_problem(const std::size_t chunk) {
  auto problem = filled_problem(9, 12, chunk);
  forward_beam(problem);
  for (std::size_t mode = 0; mode < 108; ++mode)
    for (std::size_t branch = 0; branch < 2; ++branch)
      for (std::size_t bin = 0; bin < kBins; ++bin)
        set_electric(problem, mode, branch, bin,
                     {.x = std::cos(0.3 * static_cast<double>(mode + branch + bin)),
                      .y = 0.0,
                      .z = 0.0});
  return problem;
}

// A node chunk of 7 on 108 nodes (a short last chunk of 3, the tail plan) gives the
// partials one chunk of 108 gives, within the temporal transforms' rounding
// (`gamma(64)` of the largest magnitude, slot 2, and of it over `dt` for the peak).
TEST(CrystalRealSpace, ATailChunkIsTheOneChunkPartials) {
  std::vector<native::CrystalRows<double>> found;
  for (const std::size_t chunk : {std::size_t{7}, std::size_t{108}}) {
    native::GeneralState state(beam_problem(chunk));
    state.set_initial(filled_state(108), {});
    state.crystal_bind_real_space(node_plan({Stat::peak_intensity}, 9, 12));
    found.push_back(state.crystal_node_partials());
  }
  ASSERT_EQ(found[0].values.size(), 3U * 108);
  double largest = 0.0;
  for (std::size_t node = 0; node < 108; ++node)
    largest = std::max(largest, found[1].values[3 * node + 2]);
  // Premise: the partials carry flux.
  ASSERT_GT(largest, 0.0);
  const double bound = native::test::gamma(64) * largest;
  for (std::size_t node = 0; node < 108; ++node) {
    EXPECT_NEAR(found[0].values[3 * node], found[1].values[3 * node], bound) << node;
    EXPECT_NEAR(found[0].values[3 * node + 1], found[1].values[3 * node + 1],
                bound / 0.25)
        << node;
    EXPECT_NEAR(found[0].values[3 * node + 2], found[1].values[3 * node + 2], bound)
        << node;
  }
}

// An evaluation of the node statistics and a plane's widths after the bind allocates
// nothing on the device or the host's Kokkos spaces (the first evaluation done before
// counting) and gives the same values (one workspace's plans serve both).
TEST(CrystalRealSpace, ANodeEvaluationAllocatesNothing) {
  native::GeneralState state(beam_problem(7));
  state.set_initial(filled_state(108), {});
  const auto plan =
      node_plan({Stat::peak_intensity, Stat::beam_radius, Stat::fwhm_r}, 9, 12);
  const auto first = evaluated(state, plan);
  ASSERT_EQ(first.size(), 4U);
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
  ASSERT_EQ(again.size(), first.size());
  for (std::size_t index = 0; index < first.size(); ++index) {
    EXPECT_TRUE(again[index] == first[index] ||
                (std::isnan(again[index]) && std::isnan(first[index])))
        << index;
  }
  EXPECT_TRUE(allocated_bytes.empty()) << allocated_bytes.size() << " allocations";
}

// A beam whose closure is opposite to its field (`k_z = -2`) has a negative fluence at
// every node, beyond its budget: the widths are refused by name, on a line (the block)
// and on a plane (the moments), as solprop refuses them.
TEST(CrystalRealSpace, ANegativeFluenceIsRefusedByName) {
  for (const auto& [n_x, n_y] : {std::pair<std::size_t, std::size_t>{9, 1},
                                 std::pair<std::size_t, std::size_t>{4, 3}}) {
    const auto modes = n_x * n_y;
    auto problem = node_problem(n_x, n_y);
    for (std::size_t mode = 0; mode < modes; ++mode)
      set_electric(problem, mode, 0, 1, {.x = 1.0, .y = 0.0, .z = 0.0});
    std::vector<Placed> placed;
    placed.reserve(modes);
    for (std::size_t mode = 0; mode < modes; ++mode)
      placed.emplace_back(2 * mode, 1,
                          Kokkos::polar(1.0 / (1.0 + static_cast<double>(mode)), 0.3));
    native::GeneralState state(std::move(problem));
    state.set_initial(state_of(modes, placed), {});
    try {
      static_cast<void>(evaluated(state, node_plan({Stat::beam_radius}, n_x, n_y)));
      ADD_FAILURE() << "widths of a negative fluence on " << n_x << " x " << n_y;
    } catch (const std::invalid_argument& error) {
      EXPECT_NE(std::string(error.what()).find("need a nonnegative fluence profile"),
                std::string::npos)
          << error.what();
    }
  }
}

// The bind refuses by name a width without a rule, a radial or slab rule, a line rule
// on a plane and a plane rule on a line, a plane rule of the wrong extents, a line rule
// of the wrong count, the wrong node count, no terms, and no or unequal rings; a peak
// alone needs none.
TEST(CrystalRealSpace, TheBindRefusesAWidthRuleTheGridCannotRead) {
  const auto refused = [](const native::Problem& problem,
                          const native::statistics::Plan& plan,
                          const std::string& expected) {
    native::GeneralState state(native::Problem{problem});
    state.set_initial(state_of(problem.dims.n_modes, {}), {});
    try {
      state.crystal_bind_real_space(plan);
      ADD_FAILURE() << "bound: " << expected;
    } catch (const std::invalid_argument& error) {
      EXPECT_NE(std::string(error.what()).find(expected), std::string::npos)
          << error.what();
    }
  };
  const auto plane = node_problem(4, 3);
  auto none = node_plan({Stat::fwhm_r}, 4, 3);
  none.widths = native::statistics::Widths::none;
  refused(plane, none, "need the plan's width rule, and this plan has none");
  auto radial = node_plan({Stat::beam_radius}, 4, 3);
  radial.widths = native::statistics::Widths::radial;
  refused(plane, radial, "take a line rule (3) or a plane rule (4)");
  auto line_on_plane = node_plan({Stat::beam_radius}, 4, 3);
  line_on_plane.widths = native::statistics::Widths::line;
  refused(plane, line_on_plane, "of a line rule need a line");
  auto short_y = node_plan({Stat::beam_radius}, 4, 3);
  short_y.width_y.pop_back();
  refused(plane, short_y, "of a plane rule need the grid's 4 x and 3 y samples");
  auto short_x = node_plan({Stat::beam_radius}, 9, 1);
  short_x.width_x.pop_back();
  refused(node_problem(9, 1), short_x, "of a line rule need a line");
  auto slab = node_plan({Stat::beam_radius}, 4, 3);
  slab.widths = native::statistics::Widths::slab;
  refused(plane, slab, "take a line rule (3) or a plane rule (4)");
  auto plane_on_line = node_plan({Stat::beam_radius}, 9, 1);
  plane_on_line.widths = native::statistics::Widths::plane;
  plane_on_line.width_y = {0.0, 1.0};
  plane_on_line.ring_cosines = {1.0};
  plane_on_line.ring_sines = {0.0};
  refused(node_problem(9, 1), plane_on_line, "of a plane rule need the grid's 9 x");
  auto nodes = node_plan({Stat::beam_radius}, 4, 3);
  nodes.n_nodes = 11;
  refused(plane, nodes, "need the plan's 12 nodes");
  auto terms = node_plan({Stat::beam_radius}, 4, 3);
  terms.width_terms = 0;
  refused(plane, terms, "positive term count");
  auto no_rings = node_plan({Stat::beam_radius}, 4, 3);
  no_rings.ring_cosines.clear();
  no_rings.ring_sines.clear();
  refused(plane, no_rings, "as many ring cosines as sines, at least one");
  auto unequal = node_plan({Stat::beam_radius}, 4, 3);
  unequal.ring_sines.pop_back();
  refused(plane, unequal, "as many ring cosines as sines, at least one");
  native::GeneralState state(native::Problem{plane});
  state.set_initial(state_of(12, {}), {});
  EXPECT_NO_THROW(state.crystal_bind_real_space(axis_plan({Stat::peak_intensity}, 12)));
  // An unbound plan (the test seam's) with a radial rule, read after a bind of a
  // bound one: refused by name before the host code reads the rule's weights.
  const auto bound = node_plan({Stat::beam_radius}, 4, 3);
  state.crystal_bind_time_domain(bound);
  state.crystal_bind_real_space(bound);
  auto unbound = bound;
  unbound.widths = native::statistics::Widths::radial;
  try {
    static_cast<void>(native::statistics::evaluate(state, unbound, 0.0));
    ADD_FAILURE() << "an unbound radial rule was read";
  } catch (const std::invalid_argument& error) {
    EXPECT_NE(std::string(error.what()).find("take a line or a plane rule"),
              std::string::npos)
        << error.what();
  }
}

// The node bind's views: the fourth volume's `16 n_omega n_nodes` B and the intensity
// rows' `8 chunk n_t` B in `crystal_real_space`, the partials' `24 n_nodes` B in
// `spatial_statistics_partials`, the device frequencies' `8 n_omega` B in
// `crystal_time_domain`; none after a bind of neither; an on-axis bind after it adds
// its own rows and weights only.
TEST(CrystalRealSpace, TheNodeBindsViewsAreCountedInTheirRows) {
  constexpr std::size_t modes = 108;
  constexpr std::size_t chunk = 7;
  native::GeneralState state(beam_problem(chunk));
  state.set_initial(state_of(modes, {}), {});
  state.crystal_bind_real_space(axis_plan({Stat::energy}, modes));
  EXPECT_EQ(state.memory_ledger().at("crystal_real_space"), 0U);
  EXPECT_EQ(state.memory_ledger().at("spatial_statistics_partials"), 0U);
  state.crystal_bind_real_space(axis_plan({Stat::peak_intensity}, modes));
  const std::size_t nodes = std::size_t{16} * kBins * modes + 8 * chunk * kSamples;
  EXPECT_EQ(state.memory_ledger().at("crystal_real_space"), nodes);
  EXPECT_EQ(state.memory_ledger().at("spatial_statistics_partials"), 24 * modes);
  EXPECT_EQ(state.memory_ledger().at("crystal_time_domain"), 8 * kBins);
  state.crystal_bind_real_space(axis_plan({Stat::on_axis_spectrum}, modes));
  EXPECT_EQ(state.memory_ledger().at("crystal_real_space"),
            nodes + std::size_t{4} * 16 * kBins + 8 * kSamples + 16 * modes);
}

// ------------------------------------------------- the y pair, the budget, the edges

// A 4 x 1 line whose field lies along y at node 1 alone (`forward_beam`: `G_y = c E_y`,
// `c = Z0 inverse_mu0`): columns `X_c = v exp(-i pi c / 2)` at bin 1, branch 1. The y
// pair is the scratch's component 1 and the fourth volume: its fluence is `K dt
// sum_t c |z|^2 = K dt c n_t |v|^2 / 4` at node 1 (`|z| = |v| / 2`) and 0 elsewhere.
// Were the fourth volume transformed forward, `G_y` would sit at node 3 and the flux
// vanish at both (premise: the hand value lies more than 1000 bounds from 0).
TEST(CrystalRealSpace, TheFourthVolumeRunsBackward) {
  constexpr std::size_t n_x = 4;
  auto problem = node_problem(n_x, 1);
  forward_beam(problem);
  for (std::size_t mode = 0; mode < n_x; ++mode)
    set_electric(problem, mode, 1, 1, {.x = 0.0, .y = 1.0, .z = 0.0});
  const Complex v(0.8, -0.3);
  std::vector<Placed> placed;
  placed.reserve(n_x);
  for (std::size_t mode = 0; mode < n_x; ++mode)
    placed.emplace_back(
        2 * mode + 1, 1,
        v * Kokkos::polar(1.0, -std::numbers::pi * static_cast<double>(mode) / 2.0));
  const double dt = problem.grid.dt;
  native::GeneralState state(std::move(problem));
  state.set_initial(state_of(n_x, placed), {});
  const auto plan = node_plan({Stat::peak_intensity}, n_x, 1);
  state.crystal_bind_real_space(plan);
  const auto partials = state.crystal_node_partials();
  ASSERT_EQ(partials.values.size(), 3 * n_x);
  const double c = impedance() * inverse_mu0();
  const double expected = plan.intensity_factor * dt * c *
                          static_cast<double>(kSamples) * Kokkos::abs(v) *
                          Kokkos::abs(v) / 4.0;
  const double bound = native::test::gamma(64) * expected;
  ASSERT_GT(expected, 1000.0 * bound);
  EXPECT_NEAR(partials.values[std::size_t{3}], expected, bound);
  for (const std::size_t node : {std::size_t{0}, std::size_t{2}, std::size_t{3}}) {
    EXPECT_NEAR(partials.values[3 * node], 0.0, bound) << node;
  }
}

// Two columns of a 2 x 1 line at bin 1, along x, `k_z = +omega` at column 0 and
// `-omega` at column 1, amplitudes 1 and `i rho`: at both nodes `Re(E conj G) = (c / 4)
// (1 - rho^2)` and `|E| |G| = (c / 4) (1 + rho^2)`, so the signed fluence is `-r` times
// the magnitude, `r = (rho^2 - 1) / (rho^2 + 1)`. With a term count of 1e6 the budget
// `8 terms eps max(slot 2)` is 1.8e-9 of the magnitude: at `r` half that, the fluence
// is rounding (read as zero, no refusal); at twice it, it is refused by name. A budget
// from any other size (the largest fluence, say: 1e6 times smaller here) would refuse
// both. Premises: native's own slots give `-r` within rounding.
TEST(CrystalRealSpace, TheLineBudgetIsTheLargestMagnitudes) {
  constexpr std::size_t terms = 1000000;
  const double budget_share =
      8.0 * static_cast<double>(terms) * std::numeric_limits<double>::epsilon();
  for (const double share : {0.5, 2.0}) {
    auto problem = node_problem(2, 1);
    for (std::size_t branch = 0; branch < 2; ++branch) {
      for (std::size_t bin = 0; bin < kBins; ++bin) {
        problem.crystal.phi[branch * kBins + bin] =
            Complex(-1.0, -problem.grid.omega[bin]);
        problem.crystal.phi[(2 + branch) * kBins + bin] =
            Complex(-1.0, problem.grid.omega[bin]);
      }
    }
    set_electric(problem, 0, 0, 1, {.x = 1.0, .y = 0.0, .z = 0.0});
    set_electric(problem, 1, 0, 1, {.x = 1.0, .y = 0.0, .z = 0.0});
    const double r = share * budget_share;
    const double rho = std::sqrt((1.0 + r) / (1.0 - r));
    native::GeneralState state(std::move(problem));
    state.set_initial(state_of(2, {{0, 1, Complex(1.0)}, {2, 1, Complex(0.0, rho)}}),
                      {});
    auto plan = node_plan({Stat::beam_radius}, 2, 1);
    plan.width_terms = terms;
    state.crystal_bind_time_domain(plan);
    state.crystal_bind_real_space(plan);
    const auto partials = state.crystal_node_partials();
    for (std::size_t node = 0; node < 2; ++node) {
      const double ratio = partials.values[3 * node] / partials.values[3 * node + 2];
      ASSERT_NEAR(ratio, -r, 1e-3 * r) << node;
    }
    try {
      static_cast<void>(native::statistics::evaluate(state, plan, 0.0));
      EXPECT_EQ(share, 0.5) << "a fluence at twice the budget was read";
    } catch (const std::invalid_argument& error) {
      EXPECT_EQ(share, 2.0) << error.what();
      EXPECT_NE(std::string(error.what()).find("need a nonnegative fluence profile"),
                std::string::npos)
          << error.what();
    }
  }
}

// Every column equal along x (`forward_beam`) puts the whole field on node 0, a corner:
// the centroid is node 0, within two half-spacings of an edge, so no ring is taken and
// the widths read `(second moment, NaN, NaN)` on a line (9 x 1) and on a plane (4 x 3),
// the second moment of the one node 0 within the rounding of the rest: each other
// node's share of the largest fluence is at most `d = gamma(64)`, so the moment is at
// most `2 extent sqrt(N d)` on a line and `extent sqrt(2 N d)` on a plane (`extent`
// the farthest node's distance, at most the window's diagonal).
TEST(CrystalRealSpace, NoRingFitsAtACornerAndTheSecondMomentStays) {
  for (const auto& [n_x, n_y] : {std::pair<std::size_t, std::size_t>{9, 1},
                                 std::pair<std::size_t, std::size_t>{4, 3}}) {
    const auto modes = n_x * n_y;
    auto problem = node_problem(n_x, n_y);
    forward_beam(problem);
    for (std::size_t mode = 0; mode < modes; ++mode)
      set_electric(problem, mode, 0, 1, {.x = 1.0, .y = 0.0, .z = 0.0});
    std::vector<Placed> placed;
    placed.reserve(modes);
    for (std::size_t mode = 0; mode < modes; ++mode)
      placed.emplace_back(2 * mode, 1, Complex(0.7, 0.2));
    native::GeneralState state(std::move(problem));
    state.set_initial(state_of(modes, placed), {});
    const auto plan = node_plan({Stat::beam_radius, Stat::fwhm_r}, n_x, n_y);
    const auto values = evaluated(state, plan);
    ASSERT_EQ(values.size(), 3U);
    const double width = plan.width_x.back() - plan.width_x.front();
    const double height = n_y == 1 ? 0.0 : plan.width_y.back() - plan.width_y.front();
    const double extent = std::hypot(width, height);
    const double d = native::test::gamma(64);
    const double bound = n_y == 1
                             ? 2.0 * extent * std::sqrt(static_cast<double>(modes) * d)
                             : extent * std::sqrt(2.0 * static_cast<double>(modes) * d);
    EXPECT_TRUE(std::isfinite(values[0])) << n_x << " x " << n_y;
    EXPECT_GE(values[0], 0.0) << n_x << " x " << n_y;
    EXPECT_LE(values[0], bound) << n_x << " x " << n_y;
    EXPECT_TRUE(std::isnan(values[1])) << n_x << " x " << n_y;
    EXPECT_TRUE(std::isnan(values[2])) << n_x << " x " << n_y;
  }
}

// A Gaussian fluence on a 9 x 1 line, one column per node (`forward_beam`, so the
// fluence is `K dt c n_t |v_n|^2 / 4` at node `n`, `|v_n|^2` a Gaussian about node 4):
// `beam_radius` is (second moment, 1/e^2 radius) and `fwhm_r` the FWHM, in that order,
// the values `widths::line` gives for the hand fluence. The bound, 1e-9 of the window,
// lies far above the widths' movement under the fluence's rounding (`gamma(64)` of
// each node's, relative: some 1e-14 of the window) and far below the 1e-2 m that
// separates any two of them (premise), so a swapped pair fails.
TEST(CrystalRealSpace, ALineGaussianHasTheHandWidthsInOrder) {
  constexpr std::size_t n_x = 9;
  auto problem = node_problem(n_x, 1);
  forward_beam(problem);
  // The node field `v_n` at bin 1: the columns its forward transform gives.
  std::array<Complex, n_x> nodes{};
  std::vector<double> hand(n_x);
  for (std::size_t node = 0; node < n_x; ++node) {
    const double offset = static_cast<double>(node) - 4.0;
    nodes.at(node) = Complex(std::exp(-offset * offset / 8.0));
    hand[node] = Kokkos::abs(nodes.at(node)) * Kokkos::abs(nodes.at(node));
  }
  std::vector<Placed> placed;
  placed.reserve(n_x);
  for (std::size_t mode = 0; mode < n_x; ++mode) {
    set_electric(problem, mode, 0, 1, {.x = 1.0, .y = 0.0, .z = 0.0});
    Complex column{};
    for (std::size_t node = 0; node < n_x; ++node)
      column +=
          nodes.at(node) * Kokkos::polar(1.0, -2.0 * std::numbers::pi *
                                                  static_cast<double>(mode * node) /
                                                  static_cast<double>(n_x));
    placed.emplace_back(2 * mode, 1, column);
  }
  native::GeneralState state(std::move(problem));
  state.set_initial(state_of(n_x, placed), {});
  const auto plan =
      node_plan({Stat::fwhm_r, Stat::peak_intensity, Stat::beam_radius}, n_x, 1);
  const auto values = evaluated(state, plan);
  ASSERT_EQ(values.size(), 4U);
  const auto expected =
      native::statistics::widths::line(plan.width_x, hand, plan.e2_fraction);
  // Premise: the three widths are apart.
  ASSERT_GT(std::abs(expected[1] - expected[0]), 1e-2);
  ASSERT_GT(std::abs(expected[2] - expected[1]), 1e-2);
  const double bound = 1e-9 * (plan.width_x.back() - plan.width_x.front());
  EXPECT_NEAR(values[0], expected[2], bound);
  EXPECT_NEAR(values[2], expected[0], bound);
  EXPECT_NEAR(values[3], expected[1], bound);
}

} // namespace
