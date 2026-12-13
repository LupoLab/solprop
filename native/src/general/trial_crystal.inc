// SPDX-FileCopyrightText: 2026 John C. Travers and contributors
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The crystal route's Runge-Kutta stage (solprop SEP 8 section 6.7), the twin of the
// reference's crystal stage (`NumpyRungeKutta.trial`, numpy_ref/engines.py, through
// `CrystalPass.evaluate`): the stage input in the interaction picture carried to the
// laboratory picture by `exp(+delta_i D)` and synthesised to the three components at
// `1 / (n_x n_y)`; the node pass (`CrystalSource::evaluate`); and the finish, the
// projection onto the two branches times the prefactor and the omega window, zero off
// the sample mask M, carried back by `exp(-delta_i D)`. D is the dense operator
// `(n_columns, n_omega)`, a state column `node * 2 + branch`; its exponentials are
// formed again at each stage from D itself. The refusal of what the route does not run
// sits here too.
//
// Part of trial.cpp's translation unit (included there, in order; never
// compiled alone).

void GeneralWorkspace::refuse_on_crystal(const std::string_view feature) const {
  if (problem_.crystal.enabled)
    refuse(feature, " is not run on the crystal route by solprop-native (solprop SEP 8 "
                    "section 11): it is refused on this crystal problem");
}

// The stage input at each (node, bin): both branches' `exp(delta_i D) (a + dz sum_j
// A_ij k_j)`, stored as the node's three components through the field map at
// `1 / (n_x n_y)`. The last stage writes the step's whole propagator
// `exp(delta_s D)` too, which the accepted update and the recycled stage read.
void GeneralWorkspace::crystal_stage_input(const std::size_t stage, const double dz) {
  const auto current = current_;
  const auto stages = stages_;
  const auto tableau = tableau_;
  const auto phi = crystal_phi_;
  const auto delta = stage_phi_delta_;
  const auto whole = whole_propagator_;
  const auto n_stages = problem_.stepper.n_stages;
  const bool last = stage + 1 == n_stages;
  const auto synthesis = crystal_->synthesis(current, crystal_->inverse_area_count());
  general::cartesian_for(
      "solprop_native.crystal.stage_input", execution_space_,
      problem_.spatial.n_x * problem_.spatial.n_y, problem_.dims.n_omega,
      KOKKOS_LAMBDA(const std::size_t node, const std::size_t omega) {
        Complex branch[crystal_branches];
        for (std::size_t j = 0; j < crystal_branches; ++j) {
          const std::size_t column = node * crystal_branches + j;
          Complex accumulated{};
          for (std::size_t previous = 0; previous < stage; ++previous)
            accumulated +=
                tableau(stage * n_stages + previous) * stages(previous, column, omega);
          const Complex linear = phi(column, omega);
          branch[j] = general::propagator_exp(delta(stage) * linear) *
                      (current(column, omega) + dz * accumulated);
          if (last)
            whole(column, omega) = general::propagator_exp(delta(n_stages) * linear);
        }
        synthesis.store(node, omega, branch[0], branch[1]);
      });
}

// The stage row from the node pass's spectra: at each (node, bin) both branches'
// `exp(-delta_i D) (prefactor window sum_k F_kj P_k)`, in the reference's order
// (`stage_output`), and exactly zero off M. The projection is already zero there, where
// the field map is; the mask makes it so whatever the map holds.
void GeneralWorkspace::crystal_finish(const std::size_t stage) {
  const auto stages = stages_;
  const auto phi = crystal_phi_;
  const auto prefactor = crystal_prefactor_;
  const auto window = omega_window_;
  const auto delta = stage_phi_delta_;
  const auto admitted = column_mask();
  const auto projection = crystal_->projection(ComplexView2{});
  general::cartesian_for(
      "solprop_native.crystal.finish", execution_space_,
      problem_.spatial.n_x * problem_.spatial.n_y, problem_.dims.n_omega,
      KOKKOS_LAMBDA(const std::size_t node, const std::size_t omega) {
        for (std::size_t j = 0; j < crystal_branches; ++j) {
          const std::size_t column = node * crystal_branches + j;
          Complex value{};
          if (admitted(column, omega) != 0U) {
            const Complex normalised =
                prefactor(omega) * window(omega) * projection.value(node, j, omega);
            value = general::propagator_exp(-delta(stage) * phi(column, omega)) *
                    normalised;
          }
          stages(stage, column, omega) = value;
        }
      });
}

void GeneralWorkspace::evaluate_crystal_stage(const std::size_t stage, const double dz,
                                              const bool accumulate) {
  crystal_stage_input(stage, dz);
  crystal_->evaluate();
  crystal_finish(stage);
  if (!accumulate)
    return;
  const auto stages = stages_;
  const auto solution = solution_;
  const auto error = error_;
  const double weight = problem_.stepper.solution_weights[stage];
  const double error_weight = problem_.stepper.error_weights[stage];
  general::cartesian_for(
      "solprop_native.crystal.accumulate_stage", execution_space_, problem_.n_columns(),
      problem_.dims.n_omega,
      KOKKOS_LAMBDA(const std::size_t column, const std::size_t omega) {
        const Complex value = stages(stage, column, omega);
        if (stage == 0) {
          solution(column, omega) = weight * value;
          error(column, omega) = error_weight * value;
        } else {
          solution(column, omega) += weight * value;
          error(column, omega) += error_weight * value;
        }
      });
}
