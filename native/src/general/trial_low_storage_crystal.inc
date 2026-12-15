// SPDX-FileCopyrightText: 2026 John C. Travers and contributors
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The crystal route's low-storage march (solprop SEP 8 section 11, the twin of the
// reference's `NumpyLowStorage._step` on the crystal's source): a pass's laboratory
// input synthesised to the node pass's three components, the node pass, and the fold
// of its source into the march's registers; and the step's held flow, a constant
// operator's table `exp(h_t D / 2)`. `low_storage_step` and `low_storage_flows_formed`
// dispatch here for a crystal problem.
//
// A pass is the Runge-Kutta stage's three kernels without its exponentials
// (trial_crystal.inc, whose arithmetic is written again here rather than shared): the
// input is the register itself, A at pass 1 and C after, at `1 / (n_x n_y)`, already
// in the laboratory picture; the source is the reference's `lab_source`, the
// projection times the prefactor and the omega window, plus an in-stage absorber's term
// beside it, on the sample mask M and exactly zero off it; and that one value is folded
// (`low_storage_fold`, `fold_complete`: the term and the material part are summed
// before the fold, as `lab_source` returns them). The flows are the table's on a host
// build that tabulates, or `exp(delta D)` from the step's own intervals (scalar rows 0
// and 1, the midpoint less the start and the end less the midpoint) when recomputed.
//
// Part of trial.cpp's translation unit (included there, in order; never
// compiled alone).

namespace {

// A pass's input with an in-stage absorber: the register's two branches synthesised
// at the node, and both times `scale` (`1 / (n_x n_y)`) into the absorber volumes, the
// term's input, as `CrystalAbsorbingInput` writes them with no exponential.
struct CrystalLowStorageAbsorbingInput {
  ComplexView2 source;
  CrystalSynthesis synthesis;
  CrystalCells absorber;
  double scale{};

  KOKKOS_INLINE_FUNCTION void operator()(const std::size_t node,
                                         const std::size_t omega) const {
    const Complex first = source(node * crystal_branches, omega);
    const Complex second = source(node * crystal_branches + 1, omega);
    absorber(0, omega, node) = scale * first;
    absorber(1, omega, node) = scale * second;
    synthesis.store(node, omega, first, second);
  }
};

// The fold of one pass at one (column, bin), a column `node * 2 + branch`: the source
// on M (`prefactor window projection`, plus the term under an in-stage absorber) and
// exactly zero off it, folded into A, B and C. It returns what the pass reduces into
// its row of the partials: the stiffness indicator's difference in passes 2 and 3
// (`low_storage_modal_pass`'s, over the norm mask), the accepted state's squared norm
// in pass 4, zero otherwise.
struct CrystalLowStorageFold {
  ComplexView2 state, accumulator, stage_register, phi;
  ComplexView3 flows;
  ComplexView prefactor;
  RealView window, delta;
  ByteView in_norm;
  ColumnMask admitted;
  CrystalProjection projection;
  CrystalCells term;
  double step{};
  int stage{};
  bool tabulated{}, absorbing{};

  KOKKOS_INLINE_FUNCTION double operator()(const std::size_t column,
                                           const std::size_t omega) const {
    const std::size_t node = column / crystal_branches;
    const std::size_t branch = column % crystal_branches;
    Complex source{};
    if (admitted(column, omega) != 0U) {
      source = prefactor(omega) * window(omega) * projection.value(node, branch, omega);
      if (absorbing)
        source += term(branch, omega, node);
    }
    // Pass 2 applies no flow; pass 1 applies P, passes 3 and 4 Q.
    Complex flow(1.0, 0.0);
    if (stage != 1)
      flow =
          tabulated
              ? flows(0, column, omega)
              : general::propagator_exp(delta(stage == 0 ? 0 : 1) * phi(column, omega));
    Complex a = state(column, omega);
    Complex b = stage > 0 ? accumulator(column, omega) : Complex{};
    Complex c{};
    // The stiffness indicator's differences (`NumpyLowStorage._step`): pass 2's
    // F2 - g1, with g1 = 6 (B - A) / h from pass 1's accumulator, and pass 3's
    // F3 - F2, with F2 = 2 (C - A) / h from pass 2's register.
    const bool stiffness = stage == 1 || stage == 2;
    double difference = 0.0;
    if (stiffness && in_norm(omega) != 0U) {
      const Complex previous = stage == 1
                                   ? (6.0 / step) * (b - a)
                                   : (2.0 / step) * (stage_register(column, omega) - a);
      difference = general::squared_abs(source - previous);
    }
    low_storage_fold(stage, fold_complete, step, source, a, b, c, flow, flow);
    if (stage == 0 || stage == 3)
      state(column, omega) = a;
    if (stage < 3) {
      accumulator(column, omega) = b;
      stage_register(column, omega) = c;
    }
    if (stiffness)
      return difference;
    return stage == 3 && in_norm(omega) != 0U ? general::squared_abs(a) : 0.0;
  }
};

// The table's element, `flows(0, column, bin) = exp(delta D)`, `delta` scalar row 2.
struct CrystalLowStorageTable {
  ComplexView3 flows;
  ComplexView2 phi;
  RealView delta;

  KOKKOS_INLINE_FUNCTION void operator()(const std::size_t column,
                                         const std::size_t omega) const {
    flows(0, column, omega) = general::propagator_exp(delta(2) * phi(column, omega));
  }
};

#if !defined(KOKKOS_ENABLE_CUDA) && !defined(KOKKOS_ENABLE_HIP)
// The table on a host task with vector maths, one item a column's block of
// `stage_block` bins: the block's exponents, then their exponentials in one pass
// (solprop ADR-059).
struct CrystalLowStorageTableBlocks {
  ComplexView3 flows;
  ComplexView2 phi;
  RealView delta;
  std::size_t n_omega{};
  std::size_t blocks{};

  void operator()(const std::size_t item) const {
    const std::size_t column = item / blocks;
    const std::size_t first = (item % blocks) * stage_block;
    const std::size_t bins =
        n_omega - first < stage_block ? n_omega - first : stage_block;
    double real[stage_block];
    double imag[stage_block];
    for (std::size_t bin = 0; bin < bins; ++bin) {
      const Complex x = delta(2) * phi(column, first + bin);
      real[bin] = x.real();
      imag[bin] = x.imag();
    }
    vmath::exp_complex(real, imag, real, imag, bins);
    for (std::size_t bin = 0; bin < bins; ++bin)
      flows(0, column, first + bin) = Complex(real[bin], imag[bin]);
  }
};
#endif

} // namespace

void GeneralWorkspace::crystal_low_storage_pass(const std::size_t pass,
                                                const double dz) {
  const auto nodes = problem_.spatial.n_x * problem_.spatial.n_y;
  const auto n = problem_.dims.n_omega;
  const double scale = crystal_->inverse_area_count();
  // Pass 1 reads A, the others C, held for the crystal (solprop's
  // `low_storage_stage_register`): a statistic between steps overwrites the scratch.
  const ComplexView2 input = pass == 0 ? current_ : register_stage_;
  const bool absorbing = crystal_->in_stage_temporal() || crystal_->collar();
  if (absorbing)
    general::cartesian_for(
        "solprop_native.crystal.low_storage_input_absorbing", execution_space_, nodes,
        n,
        CrystalLowStorageAbsorbingInput{.source = input,
                                        .synthesis = crystal_->synthesis(input, scale),
                                        .absorber = crystal_->absorber_cells(),
                                        .scale = scale});
  else
    general::cartesian_for("solprop_native.crystal.low_storage_input", execution_space_,
                           nodes, n, crystal_->synthesis(input, scale));
  crystal_->evaluate();
  if (absorbing)
    crystal_->evaluate_absorber();
  const int stage = static_cast<int>(pass);
  const bool stiffness = stage == 1 || stage == 2;
  register_traversal(
      "solprop_native.crystal.low_storage_fold", execution_space_, problem_.n_columns(),
      n, partials_, stage == 3 || stiffness,
      CrystalLowStorageFold{.state = current_,
                            .accumulator = register_accumulator_,
                            .stage_register = register_stage_,
                            .phi = crystal_phi_,
                            .flows = low_storage_flows_,
                            .prefactor = crystal_prefactor_,
                            .window = omega_window_,
                            .delta = stage_phi_delta_,
                            .in_norm = norm_mask_,
                            .admitted = column_mask(),
                            .projection = crystal_->projection(ComplexView2{}),
                            .term = crystal_->absorber_cells(),
                            .step = dz,
                            .stage = stage,
                            .tabulated = problem_.stepper.low_storage_flows != 0,
                            .absorbing = absorbing},
      stiffness ? pass : 0);
}

// The table `flows(0, column, bin) = exp(delta D)`, `delta` the table's half interval
// (scalar row 2, uploaded only on a rebuild), when the schedule's key changed. A
// recomputing march holds none and forms its flows in the fold.
void GeneralWorkspace::crystal_low_storage_flows(const bool rebuild) {
  if (problem_.stepper.low_storage_flows == 0 || !rebuild)
    return;
  ++crystal_counters_.low_storage_table_builds;
  const auto n = problem_.dims.n_omega;
#if !defined(KOKKOS_ENABLE_CUDA) && !defined(KOKKOS_ENABLE_HIP)
  if constexpr (vmath::vectorised) {
    const std::size_t blocks = (n + stage_block - 1) / stage_block;
    launch::parallel_for("solprop_native.crystal.low_storage_table",
                         Kokkos::RangePolicy<ExecutionSpace>(
                             execution_space_, 0, problem_.n_columns() * blocks),
                         CrystalLowStorageTableBlocks{.flows = low_storage_flows_,
                                                      .phi = crystal_phi_,
                                                      .delta = stage_phi_delta_,
                                                      .n_omega = n,
                                                      .blocks = blocks});
    return;
  }
#endif
  general::cartesian_for("solprop_native.crystal.low_storage_table", execution_space_,
                         problem_.n_columns(), n,
                         CrystalLowStorageTable{.flows = low_storage_flows_,
                                                .phi = crystal_phi_,
                                                .delta = stage_phi_delta_});
}
