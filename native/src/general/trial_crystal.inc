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
// formed again at each stage from D itself. With an in-stage absorber (SEP 8 section
// 6.5: a node collar, or the temporal absorber inside each stage) a sibling pair runs
// instead: the input also written at `1 / (n_x n_y)` into the absorber volumes, the
// term formed beside the node pass (`CrystalSource::evaluate_absorber`), and the term
// added on M beside the normalised polarisation, before `exp(-delta_i D)`. Under the
// split scheme the temporal absorber acts once after each accepted step instead
// (`crystal_split_step`). The refusal of what the route does not run sits here too.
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

namespace {

// The stage input with an in-stage absorber (`crystal_stage_input_absorbing`):
// `crystal_stage_input`'s element, which also writes both branches times `scale`
// (`1 / (n_x n_y)`) into the absorber volumes at the column, the term's input.
struct CrystalAbsorbingInput {
  ComplexView2 current, phi, whole;
  ComplexView3 stages;
  RealView tableau, delta;
  CrystalSynthesis synthesis;
  CrystalCells absorber;
  double dz{}, scale{};
  std::size_t stage{}, n_stages{};
  bool last{};

  KOKKOS_INLINE_FUNCTION void operator()(const std::size_t node,
                                         const std::size_t omega) const {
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
      absorber(j, omega, node) = scale * branch[j];
    }
    synthesis.store(node, omega, branch[0], branch[1]);
  }
};

// The finish with an in-stage absorber (`crystal_finish_absorbing`): on M,
// `exp(-delta D) (prefactor window projection + term)`, the term from the absorber
// volumes added beside the normalised polarisation and not multiplied by the
// prefactor (the reference's `stage_output`); off M exactly zero, `exp(-delta D)`
// never formed there.
struct CrystalAbsorbingFinish {
  ComplexView3 stages;
  ComplexView2 phi;
  ComplexView prefactor;
  RealView window, delta;
  ColumnMask admitted;
  CrystalProjection projection;
  CrystalCells term;
  std::size_t stage{};

  KOKKOS_INLINE_FUNCTION void operator()(const std::size_t node,
                                         const std::size_t omega) const {
    for (std::size_t j = 0; j < crystal_branches; ++j) {
      const std::size_t column = node * crystal_branches + j;
      Complex value{};
      if (admitted(column, omega) != 0U) {
        const Complex normalised =
            prefactor(omega) * window(omega) * projection.value(node, j, omega) +
            term(j, omega, node);
        value =
            general::propagator_exp(-delta(stage) * phi(column, omega)) * normalised;
      }
      stages(stage, column, omega) = value;
    }
  }
};

// The split step's input (`crystal_split_step`): at each (node, bin) both branches of
// the state times `scale` (`1 / (n_x n_y)`) into the absorber volumes where M, and
// exactly zero off it: the mask before the split.
struct CrystalSplitInput {
  ComplexView2 state;
  ColumnMask admitted;
  CrystalCells cells;
  double scale{};

  KOKKOS_INLINE_FUNCTION void operator()(const std::size_t node,
                                         const std::size_t omega) const {
    for (std::size_t j = 0; j < crystal_branches; ++j) {
      const std::size_t column = node * crystal_branches + j;
      cells(j, omega, node) =
          admitted(column, omega) != 0U ? scale * state(column, omega) : Complex{};
    }
  }
};

// The split step's output: the volumes back into the state where M, and exactly zero
// off it: the mask after the split, whose product in time spreads into every bin.
struct CrystalSplitOutput {
  ComplexView2 state;
  ColumnMask admitted;
  CrystalCells cells;

  KOKKOS_INLINE_FUNCTION void operator()(const std::size_t node,
                                         const std::size_t omega) const {
    for (std::size_t j = 0; j < crystal_branches; ++j) {
      const std::size_t column = node * crystal_branches + j;
      state(column, omega) =
          admitted(column, omega) != 0U ? cells(j, omega, node) : Complex{};
    }
  }
};

} // namespace

// The split-step temporal absorber after an accepted step (solprop SEP 8 section 6.5;
// the reference's `NumpyWorkspace.finish` and `_split`): the state masked by M into
// the absorber volumes at `1 / (n_x n_y)`, the factor `exp(-0.5 * coarse(t) * dz)` at
// every laboratory node (`CrystalSource::apply_split`), and back masked by M. At the
// nodes, not at the stored columns: a column's spectrum is not a real signal's, so a
// product in time taken per column would pair (omega, k) with (-omega, k).
//
// The boundary monitor's and the absorbed-energy account's hooks (monitor_crystal.inc,
// ledger_crystal.inc) run on the host between the kernels, each behind one test: the
// monitor's split sums and the account's energy before the split on the state as the
// step left it, before the volumes are filled (each applies M itself); the account's
// off-mask energy on the volumes after the factor, before the mask that ends the
// split; and its energy after on the finished state.
void GeneralWorkspace::crystal_split_step(const double dz, const ComplexView2& state) {
  const auto nodes = problem_.spatial.n_x * problem_.spatial.n_y;
  const auto cells = crystal_->absorber_cells();
  const auto admitted = column_mask();
  if (monitoring_split())
    crystal_monitor_split(dz, state);
  if (crystal_account_)
    crystal_account_split_before(state);
  general::cartesian_for("solprop_native.crystal.split_input", execution_space_, nodes,
                         problem_.dims.n_omega,
                         CrystalSplitInput{.state = state,
                                           .admitted = admitted,
                                           .cells = cells,
                                           .scale = crystal_->inverse_area_count()});
  crystal_->apply_split(dz);
  if (crystal_account_)
    crystal_account_split_off_mask();
  general::cartesian_for(
      "solprop_native.crystal.split_output", execution_space_, nodes,
      problem_.dims.n_omega,
      CrystalSplitOutput{.state = state, .admitted = admitted, .cells = cells});
  if (crystal_account_)
    crystal_account_split_after(state);
}

// `crystal_stage_input`, and both branches times `1 / (n_x n_y)` into the absorber
// volumes: the in-stage term reads the laboratory amplitudes the node pass reads.
void GeneralWorkspace::crystal_stage_input_absorbing(const std::size_t stage,
                                                     const double dz) {
  const auto n_stages = problem_.stepper.n_stages;
  const double scale = crystal_->inverse_area_count();
  general::cartesian_for(
      "solprop_native.crystal.stage_input_absorbing", execution_space_,
      problem_.spatial.n_x * problem_.spatial.n_y, problem_.dims.n_omega,
      CrystalAbsorbingInput{.current = current_,
                            .phi = crystal_phi_,
                            .whole = whole_propagator_,
                            .stages = stages_,
                            .tableau = tableau_,
                            .delta = stage_phi_delta_,
                            .synthesis = crystal_->synthesis(current_, scale),
                            .absorber = crystal_->absorber_cells(),
                            .dz = dz,
                            .scale = scale,
                            .stage = stage,
                            .n_stages = n_stages,
                            .last = stage + 1 == n_stages});
}

// `crystal_finish` with the in-stage term added on M, inside the mask's branch.
void GeneralWorkspace::crystal_finish_absorbing(const std::size_t stage) {
  general::cartesian_for(
      "solprop_native.crystal.finish_absorbing", execution_space_,
      problem_.spatial.n_x * problem_.spatial.n_y, problem_.dims.n_omega,
      CrystalAbsorbingFinish{.stages = stages_,
                             .phi = crystal_phi_,
                             .prefactor = crystal_prefactor_,
                             .window = omega_window_,
                             .delta = stage_phi_delta_,
                             .admitted = column_mask(),
                             .projection = crystal_->projection(ComplexView2{}),
                             .term = crystal_->absorber_cells(),
                             .stage = stage});
}

// With an in-stage absorber (a node collar, or the temporal absorber inside each stage)
// the absorbing pair runs, and the term beside the node pass; otherwise the pair
// without it, whose kernels the term does not touch.
void GeneralWorkspace::evaluate_crystal_stage(const std::size_t stage, const double dz,
                                              const bool accumulate) {
  if (crystal_->in_stage_temporal() || crystal_->collar()) {
    crystal_stage_input_absorbing(stage, dz);
    crystal_->evaluate();
    crystal_->evaluate_absorber();
    crystal_finish_absorbing(stage);
  } else {
    crystal_stage_input(stage, dz);
    crystal_->evaluate();
    crystal_finish(stage);
  }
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
