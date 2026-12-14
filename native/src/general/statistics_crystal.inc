// SPDX-FileCopyrightText: 2026 John C. Travers and contributors
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The crystal route's whole-plane statistics (solprop SEP 8 section 6.5), formed on
// the state where it lives: the energy, `K sum_{c, j, b} w_c w_b |a_j[c, b]|^2`, a
// reduction of its own (solprop's `crystal_energy`), and the whole-plane sums the
// other statistics are finished from on the host (`CrystalSums`, the strict
// statistics_crystal_plan.cpp). The state is `(n_modes * 2, n_omega)`, flat column
// `mode * 2 + branch`; `w_c` is the column weight of the mode, `w_b` the bin weights
// as the plan gives them (`crystal_weights`), and `K = epsilon_0 c / 2` the plan's.
// None of the sums carries `K`, and none is a transform: they are sums on the stored
// grid, so no `1 / n_t` or `1 / (n_x n_y)` enters.
//
// Part of statistics.cpp's translation unit (included there, in place; never
// compiled alone).

// The whole-plane sums' own views, allocated at setup on every crystal problem (a
// run's plan reaches the workspace only at its start), on the device: the tables'
// stored `q` `(n_modes, 2)`, rad/m, row-major, x fastest (`0.0 - k`, copied once);
// the branch sums `(2, n_omega)`; one region's row `(n_omega)`, which each region of
// a plan fills in turn, so that no view is sized by a plan; and the column sums
// `(n_modes, 2)`, flat as the state's columns.
struct CrystalStatisticsPart {
  RealView q, branches, region, columns;

  [[nodiscard]] std::size_t bytes() const {
    return (q.size() + branches.size() + region.size() + columns.size()) *
           sizeof(double);
  }
};

namespace {

// One sample's term of the crystal energy, summed over every sample of the state:
// `w_c w_b |a|^2`, with `w_c` the column weight of the sample's mode (flat column
// `mode * 2 + branch`, so `column / 2`) and `w_b` its bin's weight as given (`4 dt /
// n_t` inside the band's ends and `dt / n_t` at bins 0 and `n_omega - 1` on a field
// grid, solprop's `fourier.energy_weights`: the functor applies the vector, it never
// forms the rule). `K` is applied once to the sum, on the host. The order of the sum
// is the reduction's, not NumPy's: the comparison is to a rounding bound.
struct CrystalEnergyTerm {
  ComplexView2 state;
  ConstRealView column_weight, bin_weight;
  std::size_t n_omega{};

  KOKKOS_INLINE_FUNCTION void operator()(const std::size_t sample, double& sum) const {
    const std::size_t column = sample / n_omega;
    const std::size_t omega = sample - column * n_omega;
    const Complex value = state(column, omega);
    const double power = value.real() * value.real() + value.imag() * value.imag();
    sum += column_weight(column / crystal_branches) * bin_weight(omega) * power;
  }
};

// `branches[j, b] = sum_mode w_c |a[mode * 2 + j, b]|^2`, no `w_b`, `(2, n_omega)`
// branch-major: one bin and branch an index, the modes summed in order within it (no
// atomics; the order is not NumPy's chunked one, which the bound's rounding term
// covers).
struct CrystalBranchSums {
  ComplexView2 state;
  ConstRealView column_weight;
  RealView branches;
  std::size_t n_modes{}, n_omega{};

  KOKKOS_INLINE_FUNCTION void operator()(const std::size_t index) const {
    const std::size_t branch = index / n_omega;
    const std::size_t omega = index - branch * n_omega;
    double sum = 0.0;
    for (std::size_t mode = 0; mode < n_modes; ++mode) {
      const Complex value = state(mode * crystal_branches + branch, omega);
      sum += column_weight(mode) *
             (value.real() * value.real() + value.imag() * value.imag());
    }
    branches(index) = sum;
  }
};

// One region's row, `(n_omega)`: `sum w_c |a_j[c, b]|^2` over both branches of each
// mode whose stored `(q_x, q_y)` lies in the box, half-open on both axes, `x_lo <= q_x
// < x_hi` and `y_lo <= q_y < y_hi`, as the tables store `q` (`0.0 - k`, not `k`).
struct CrystalRegionSums {
  ComplexView2 state;
  ConstRealView column_weight, q;
  RealView region;
  std::size_t n_modes{};
  double x_lo{}, x_hi{}, y_lo{}, y_hi{};

  KOKKOS_INLINE_FUNCTION void operator()(const std::size_t omega) const {
    double sum = 0.0;
    for (std::size_t mode = 0; mode < n_modes; ++mode) {
      const double q_x = q(2 * mode);
      const double q_y = q(2 * mode + 1);
      if (!(x_lo <= q_x && q_x < x_hi && y_lo <= q_y && q_y < y_hi))
        continue;
      for (std::size_t branch = 0; branch < crystal_branches; ++branch) {
        const Complex value = state(mode * crystal_branches + branch, omega);
        sum += column_weight(mode) *
               (value.real() * value.real() + value.imag() * value.imag());
      }
    }
    region(omega) = sum;
  }
};

// `columns[mode, j] = w_c sum_b w_b |a[mode * 2 + j, b]|^2`, `(n_modes, 2)`, which is
// the state's flat column order: one flat column an index, its bins summed in order,
// then times the mode's weight (solprop's `w_c (|a|^2 @ w_b)`).
struct CrystalColumnEnergy {
  ComplexView2 state;
  ConstRealView column_weight, bin_weight;
  RealView columns;
  std::size_t n_omega{};

  KOKKOS_INLINE_FUNCTION void operator()(const std::size_t column) const {
    double sum = 0.0;
    for (std::size_t omega = 0; omega < n_omega; ++omega) {
      const Complex value = state(column, omega);
      sum += bin_weight(omega) *
             (value.real() * value.real() + value.imag() * value.imag());
    }
    columns(column) = column_weight(column / crystal_branches) * sum;
  }
};

// The evanescent cap's samples, in the active band and off the sample mask
// (`column_mask`, one row of `n_omega` per flat column): `w_c w_b |a|^2` there,
// summed. Computed, not assumed zero: on a state masked to the sample mask every term
// is zero.
struct CrystalCappedEnergy {
  ComplexView2 state;
  ConstRealView column_weight, bin_weight;
  ByteView sample_mask, active;
  std::size_t n_omega{};

  KOKKOS_INLINE_FUNCTION void operator()(const std::size_t sample, double& sum) const {
    const std::size_t column = sample / n_omega;
    const std::size_t omega = sample - column * n_omega;
    if (sample_mask(sample) != 0U || active(omega) == 0U)
      return;
    const Complex value = state(column, omega);
    const double power = value.real() * value.real() + value.imag() * value.imag();
    sum += column_weight(column / crystal_branches) * bin_weight(omega) * power;
  }
};

// A device row into a host vector's own storage: one copy, nothing allocated.
void row_to_host(const ExecutionSpace& space, const RealView& row,
                 double* destination) {
  const Kokkos::View<double*, Kokkos::HostSpace,
                     Kokkos::MemoryTraits<Kokkos::Unmanaged>>
      host(destination, row.extent(0));
  graph::deep_copy(space, host, row);
}

} // namespace

double GeneralWorkspace::crystal_energy(const ComplexView2& state) {
  if (!crystal_)
    refuse_crystal_part("the crystal route's energy");
  require_crystal_weights();
  const auto n_omega = problem_.dims.n_omega;
  double sum = 0.0;
  launch::parallel_reduce("solprop_native.crystal.energy",
                          Kokkos::RangePolicy<ExecutionSpace>(
                              execution_space_, 0, state.extent(0) * n_omega),
                          CrystalEnergyTerm{.state = state,
                                            .column_weight = crystal_column_weights_,
                                            .bin_weight = crystal_bin_weights_,
                                            .n_omega = n_omega},
                          sum);
  execution_space_.fence("solprop_native crystal energy");
  return crystal_intensity_factor_ * sum;
}

// The committed state's sums named by `parts`, at the bin weights the plan bound
// (`crystal_weights`; `bin_weights` must be those) and the regions given, rows `x_lo,
// x_hi, y_lo, y_hi`. One call an evaluation, each part a kernel of its own (a region a
// launch); the rows come back to the host into the result's own vectors.
CrystalSums GeneralWorkspace::crystal_sums(const std::uint64_t parts,
                                           const std::span<const double> bin_weights,
                                           const std::span<const double> regions) {
  if (!crystal_)
    refuse_crystal_part("the crystal route's whole-plane statistics");
  require_crystal_weights();
  if (!std::ranges::equal(bin_weights, crystal_bin_weights_host_))
    refuse("the crystal route's whole-plane sums are formed at the bin weights the "
           "plan bound, and these differ from them");
  if (regions.size() % 4 != 0)
    refuse("the crystal route's regions are rows of four edges, and ", regions.size(),
           " values do not fill them");
  ++crystal_counters_.sums;
  const auto& part = *crystal_statistics_;
  const auto state = current_;
  const auto n_omega = problem_.dims.n_omega;
  const auto n_modes = problem_.dims.n_modes;
  const auto range = [&](const std::size_t count) {
    return Kokkos::RangePolicy<ExecutionSpace>(execution_space_, 0, count);
  };
  CrystalSums sums;
  if ((parts & crystal_sum_branches) != 0U) {
    launch::parallel_for("solprop_native.crystal.branch_sums",
                         range(crystal_branches * n_omega),
                         CrystalBranchSums{.state = state,
                                           .column_weight = crystal_column_weights_,
                                           .branches = part.branches,
                                           .n_modes = n_modes,
                                           .n_omega = n_omega});
    sums.branches.resize(crystal_branches * n_omega);
    row_to_host(execution_space_, part.branches, sums.branches.data());
  }
  if ((parts & crystal_sum_regions) != 0U) {
    const auto n_regions = regions.size() / 4;
    sums.regions.resize(n_regions * n_omega);
    for (std::size_t row = 0; row < n_regions; ++row) {
      launch::parallel_for("solprop_native.crystal.region_sums", range(n_omega),
                           CrystalRegionSums{.state = state,
                                             .column_weight = crystal_column_weights_,
                                             .q = part.q,
                                             .region = part.region,
                                             .n_modes = n_modes,
                                             .x_lo = regions[4 * row],
                                             .x_hi = regions[4 * row + 1],
                                             .y_lo = regions[4 * row + 2],
                                             .y_hi = regions[4 * row + 3]});
      row_to_host(execution_space_, part.region, sums.regions.data() + row * n_omega);
    }
  }
  if ((parts & crystal_sum_columns) != 0U) {
    launch::parallel_for("solprop_native.crystal.column_energy",
                         range(crystal_branches * n_modes),
                         CrystalColumnEnergy{.state = state,
                                             .column_weight = crystal_column_weights_,
                                             .bin_weight = crystal_bin_weights_,
                                             .columns = part.columns,
                                             .n_omega = n_omega});
    sums.columns.resize(crystal_branches * n_modes);
    row_to_host(execution_space_, part.columns, sums.columns.data());
  }
  if ((parts & crystal_sum_capped) != 0U)
    launch::parallel_reduce(
        "solprop_native.crystal.capped_energy", range(state.extent(0) * n_omega),
        CrystalCappedEnergy{.state = state,
                            .column_weight = crystal_column_weights_,
                            .bin_weight = crystal_bin_weights_,
                            .sample_mask = column_mask_,
                            .active = active_mask_,
                            .n_omega = n_omega},
        sums.capped);
  execution_space_.fence("solprop_native crystal sums");
  return sums;
}

// The sums' views and the stored `q`'s one copy to the device, at setup.
void GeneralWorkspace::allocate_crystal_statistics() {
  const auto n_omega = problem_.dims.n_omega;
  const auto n_modes = problem_.dims.n_modes;
  auto part = std::make_shared<CrystalStatisticsPart>();
  part->q = RealView("solprop_native.crystal.q", 2 * n_modes);
  part->branches =
      RealView("solprop_native.crystal.branch_sums", crystal_branches * n_omega);
  part->region = RealView("solprop_native.crystal.region_sums", n_omega);
  part->columns =
      RealView("solprop_native.crystal.column_energy", crystal_branches * n_modes);
  copy_vector(execution_space_, part->q, problem_.crystal.q);
  execution_space_.fence("solprop_native crystal q");
  crystal_statistics_ = std::move(part);
}

std::size_t GeneralWorkspace::crystal_statistics_bytes() const {
  return crystal_statistics_ ? crystal_statistics_->bytes() : 0;
}
