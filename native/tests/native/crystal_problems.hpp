// SPDX-FileCopyrightText: 2026 John C. Travers and contributors
//
// SPDX-License-Identifier: GPL-3.0-or-later

// A plane-wave crystal problem for the crystal route's statistics, monitor and account
// tests (solprop SEP 8 section 6.5), and the plan that matches it: one mode, two
// branches, the base problem's three bins (`n_t = 4`, `dt = 0.25`), every bin in the
// active band and on the sample mask, so that a state's every sample is kept by the
// load.
#pragma once

#include "general_problems.hpp"
#include "solprop_native/problem/problem.hpp"
#include "solprop_native/session/statistics_plan.hpp"

#include <cstddef>
#include <utility>
#include <vector>

namespace solprop_native::test {

/** The plane wave, its one mode's column weight `column_weight`. */
inline Problem crystal_statistics_problem(const double column_weight = 1.0) {
  auto problem = base_problem(FieldFamily::field_real);
  problem.dims.n_pol_state = 2;
  problem.spatial.n_x = 1;
  problem.spatial.n_y = 1;
  problem.grid.active_mask = {1U, 1U, 1U};
  problem.grid.norm_mask = {1U, 1U, 1U};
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
  crystal.prefactor = {Complex(0.0, -1.0), Complex(0.0, -2.0), Complex(0.0, -3.0)};
  crystal.admitted = {1U, 1U, 1U};
  crystal.d_lab.assign(18, 1e-12);
  crystal.column_weight = {column_weight};
  crystal.node_rate = {0.0};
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

/** The field grid's energy weights of the problem's three bins, s: `dt / n_t` at both
    end bins and `4 dt / n_t` between (solprop's `fourier.energy_weights`). */
inline std::vector<double> crystal_bin_weights() { return {0.0625, 0.25, 0.0625}; }

/** A crystal plan of `outputs` on that problem: `K = 0.5`, no window, no region. */
inline statistics::Plan crystal_statistics_plan(std::vector<statistics::Stat> outputs) {
  statistics::Plan plan;
  plan.route = statistics::Route::crystal;
  plan.outputs = std::move(outputs);
  plan.n_modes = 1;
  plan.n_pol = 2;
  plan.n_t = 4;
  plan.n_omega = 3;
  plan.n_nodes = 1;
  plan.n_regions = 0;
  plan.n_absorbed = 5;
  plan.intensity_factor = 0.5;
  plan.bin_weights = crystal_bin_weights();
  plan.spectral_density = 0.25;
  return plan;
}

} // namespace solprop_native::test
