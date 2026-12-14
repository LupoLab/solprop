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
//
// Part of statistics.cpp's translation unit (included there, in place; never
// compiled alone).

// The whole-plane sums' own views, allocated at setup (none yet).
struct CrystalStatisticsPart {};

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

CrystalSums
GeneralWorkspace::crystal_sums(const std::uint64_t /*parts*/,
                               const std::span<const double> /*bin_weights*/,
                               const std::span<const double> /*regions*/) {
  refuse_crystal_part("the crystal route's whole-plane statistics");
}

void GeneralWorkspace::allocate_crystal_statistics() {}

std::size_t GeneralWorkspace::crystal_statistics_bytes() const { return 0; }
