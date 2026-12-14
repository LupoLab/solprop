// SPDX-FileCopyrightText: 2026 John C. Travers and contributors
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The crystal route's boundary monitor (solprop SEP 8 section 6.5, SEP 21): its rows
// and plans, its power `P(t)`, its reading in the watch's layout, its split sums and
// occupancy, and the analytic flux `epsilon_0 c max_t P`. `bind_monitor`,
// `monitor_reading` and `split_sums` (statistics_monitor.inc) dispatch here on a
// crystal problem.
//
// **The power** (solprop's `crystal_monitor_power`). The state is `(n_modes * 2,
// n_omega)`, flat column `mode * 2 + branch`, each branch amplitude stored in the FFT
// convention of the coarse time grid. Its analytic signal on the `n_t` coarse samples
// is its one-sided spectrum at bins `0 ... n_omega - 1` of a complex row of `n_t` (the
// bins above are zero), times `f_b / n_t` with `f_b = 1` at bins 0 and `n_omega - 1`
// and 2 between, inverted by a complex transform in the direction of `numpy.fft.ifft`
// (backward: the kernel convention `exp(i (omega t - beta z))`; the forward one would
// give `P(-t)`). The `1 / n_t` is written in the pack because every native transform
// runs with `Normalization::none`; it is the coarse count's, not the fine grid's
// `1 / n_to` of the absorber's rows, and shares no constant with them. Then `P(t) =
// 0.5 sum_c w_c sum_j |z_{j, c}(t)|^2`, `w_c` the column weight of the mode: the
// cycle-averaged equal-flux power, not the square of the real signal, which the other
// routes' monitor reads. No `epsilon_0 c` in `P`, in the reading or in the split sums:
// `P` is in V^2/m^2 times the column weight, and its time sum is the energy over
// `epsilon_0 c dt`.
//
// **Where it is formed.** On the device, a node chunk of modes at a time (`2 chunk`
// rows of `n_t`, both branches of each mode), through the rows and plans this file
// allocates and plans at setup, `P` accumulated across the chunks with time the outer
// index. Only the samples on the sample mask M are packed: the split's hook receives
// the state as the step left it, before M, and the reference reads the masked state
// there; every committed state is on M already. The reading and the analytic flux
// mask the committed state too, where the reference reads it as it is: the two agree
// on every state a march commits (the load and the finish mask it), and differ only on
// a committed state off M, which no march makes.
//
// **The reading** (`watch.cpp`'s layout, `reading_head = 10`): `[sum_t P, the four
// weighted sums weights(k, :) @ P, removed, the last split's four found sums]`, then,
// with a split collar's occupancy bound, the state's energy per walk-off bucket. The
// reading drains what the splits removed; `crystal_split_sums` reads without draining.
//
// **The split sums** (solprop's `crystal_split_sums`), at each accepted step's split,
// of the masked state before the factor: with the monitor's own rate `alpha =
// weights(3, :)` (not the problem's coarse rate), `taken = sum_t P (-expm1(-alpha
// dz))` and `half = P exp(-alpha dz / 2)`, kept as `[taken, sum_t half, weights(0, :)
// @ half, weights(1, :) @ half, weights(2, :) @ half]`, with `taken` added to what the
// reading drains. This removal is the cycle-averaged one; the absorbed-energy account
// takes the real signal's energies around the split: two numbers, never merged.
//
// Part of statistics.cpp's translation unit (included there, in place; never
// compiled alone).

// The monitor's own state: its rows, plans and `P`, allocated and planned at setup on
// every crystal problem (a run's plan reaches the workspace only at its start, too late
// to plan a transform); its weights, allocated at the first bind and kept; and, on the
// host (each a reduction's host result, read back at each accepted split: one host
// round trip per step on a device), what the splits removed since the last
// reading and the last split's sums.
struct CrystalMonitorPart {
  // `(2 chunk, n_t)`: both branch rows of each mode of a node chunk, in place.
  ComplexView2 rows;
  // The backward plans on the rows' leading `2 chunk` and `2 tail` rows, and on their
  // leading two (`pair_inverse`, made where neither of the others transforms two: a
  // plan executes on its own extents only), for one mode's pair of rows.
  std::unique_ptr<ComplexPlan> inverse, tail_inverse, pair_inverse;
  // `P(t)`, `(n_t)`.
  RealView power;
  // The bound monitor's `(4, n_t)` weights: low guard, high guard, the collar's
  // `1 - W`, the collar's power rate (1/m).
  RealView2 weights;
  std::size_t chunk = 0;
  double removed = 0.0;
  std::array<double, 5> found{};
};

namespace {

// One sample of a node chunk's rows: the amplitude of flat column `first + row` at bin
// `index` times `f_b / n_t` on M; zero off M and at every index from `n_omega` on (the
// analytic signal's empty half).
struct CrystalMonitorPack {
  ComplexView2 rows;
  ComplexView2 state;
  ColumnMask admitted;
  std::size_t first{}, n_omega{};
  double inverse_n{};

  KOKKOS_INLINE_FUNCTION void operator()(const std::size_t row,
                                         const std::size_t index) const {
    const std::size_t column = first + row;
    if (index >= n_omega || admitted(column, index) == 0U) {
      rows(row, index) = Complex{};
      return;
    }
    const double factor = index == 0 || index + 1 == n_omega ? 1.0 : 2.0;
    rows(row, index) = factor * inverse_n * state(column, index);
  }
};

// `P(t)` of one node chunk: `0.5 sum_r w_c |z_r(t)|^2` over its first `count` rows (row
// `r` is a branch of mode `first_mode + r / 2`), added to `P` after the first chunk.
// Time is the outer index; each sample sums its rows in order.
struct CrystalMonitorPower {
  RealView power;
  ComplexView2 rows;
  ConstRealView column_weight;
  std::size_t first_mode{}, count{};
  bool accumulate{};

  KOKKOS_INLINE_FUNCTION void operator()(const std::size_t index) const {
    double sum = 0.0;
    for (std::size_t row = 0; row < count; ++row) {
      const Complex value = rows(row, index);
      sum += column_weight(first_mode + row / crystal_branches) *
             (value.real() * value.real() + value.imag() * value.imag());
    }
    const double chunk_power = 0.5 * sum;
    power(index) = accumulate ? power(index) + chunk_power : chunk_power;
  }
};

// `P` at one sample, for the watch's sums (`monitor_sums`, one row).
struct CrystalMonitorSample {
  RealView power;

  KOKKOS_INLINE_FUNCTION double operator()(const std::size_t /*row*/,
                                           const std::size_t index) const {
    return power(index);
  }
};

// One sample's split sums: what the split takes, `P (-expm1(-alpha dz))`, and the power
// found halfway through its factor, `P exp(-alpha dz / 2)`, in total and under the low
// guard's, the high guard's and the collar's weights; `alpha` the monitor's rate,
// `weights(3, :)`, 1/m, and `dz` the step, m.
struct CrystalMonitorSplit {
  RealView power;
  RealView2 weights;
  double dz{};

  KOKKOS_INLINE_FUNCTION void operator()(const std::size_t index,
                                         SplitSums& update) const {
    const double rate = weights(3, index);
    const double value = power(index);
    update.values[0] += value * -Kokkos::expm1(-rate * dz);
    const double half = value * Kokkos::exp(-0.5 * rate * dz);
    update.values[1] += half;
    update.values[2] += weights(0, index) * half;
    update.values[3] += weights(1, index) * half;
    update.values[4] += weights(2, index) * half;
  }
};

// The largest sample of `P`.
struct CrystalMonitorPeak {
  RealView power;

  KOKKOS_INLINE_FUNCTION void operator()(const std::size_t index, double& peak) const {
    peak = Kokkos::max(peak, power(index));
  }
};

// One mode's energy per walk-off bucket (solprop's `SplitCrossing.occupancy` with the
// tables' column weights): `w_c sum_j |a_j[c, b]|^2` into bin `b`'s bucket, both
// branches, no frequency weight; buckets per `(mode, bin)`, not per flat column. Only
// the buckets `[first, first + occupancy_reduction_slots)`, one reduction's value.
struct CrystalMonitorOccupancy {
  ComplexView2 state;
  ByteView buckets;
  ConstRealView column_weight;
  std::size_t n_omega{}, first{};

  KOKKOS_INLINE_FUNCTION void operator()(const std::size_t mode,
                                         OccupancySums& update) const {
    const std::size_t offset = mode * n_omega;
    const double weight = column_weight(mode);
    for (std::size_t index = 0; index < n_omega; ++index) {
      const std::size_t bucket = buckets(offset + index);
      if (bucket < first || bucket - first >= occupancy_reduction_slots)
        continue;
      double energy = 0.0;
      for (std::size_t branch = 0; branch < crystal_branches; ++branch) {
        const Complex value = state(mode * crystal_branches + branch, index);
        energy += value.real() * value.real() + value.imag() * value.imag();
      }
      update.values[bucket - first] += weight * energy;
    }
  }
};

} // namespace

void GeneralWorkspace::allocate_crystal_monitor() {
  const auto n_t = problem_.dims.n_t;
  // A field grid's one-sided spectrum fits its coarse samples, `n_omega = n_t / 2 + 1`.
  if (problem_.dims.n_omega > n_t)
    throw std::logic_error("the crystal monitor's spectrum is longer than its samples");
  auto part = std::make_shared<CrystalMonitorPart>();
  part->chunk = problem_.dims.node_chunk;
  part->rows = ComplexView2("solprop_native.crystal.monitor_rows",
                            crystal_branches * part->chunk, n_t);
  part->power = RealView("solprop_native.crystal.monitor_power", n_t);
  crystal_monitor_ = std::move(part);
}

void GeneralWorkspace::plan_crystal_monitor() {
  constexpr int axis = -1;
  auto& part = *crystal_monitor_;
  // In place on the rows' leading `count` rows. Seeding may overwrite them; nothing is
  // in them yet.
  const auto plan_rows = [&](const std::size_t count) {
    const ComplexView2 rows = Kokkos::subview(
        part.rows, std::make_pair(std::size_t{0}, count), Kokkos::ALL());
    const auto& space = fft_space_for_rows(rows);
#if !defined(KOKKOS_ENABLE_CUDA) && !defined(KOKKOS_ENABLE_HIP)
    seed_row_fft_wisdom(space, rows, rows, KokkosFFT::Direction::backward);
    graph::deep_copy(execution_space_, rows, Complex{});
#endif
    return std::make_unique<ComplexPlan>(space, rows, rows,
                                         KokkosFFT::Direction::backward, axis);
  };
  part.inverse = plan_rows(crystal_branches * part.chunk);
  // A short last chunk transforms its leading rows only.
  const auto tail = problem_.dims.n_modes % part.chunk;
  if (tail != 0)
    part.tail_inverse = plan_rows(crystal_branches * tail);
  // One mode's two rows, for the statistics that transform a pair alone.
  if (part.chunk != 1 && tail != 1)
    part.pair_inverse = plan_rows(crystal_branches);
}

const ComplexPlan& GeneralWorkspace::crystal_pair_plan() const {
  if (!crystal_)
    refuse_crystal_part("the crystal monitor's pair plan");
  const auto& part = *crystal_monitor_;
  if (part.pair_inverse)
    return *part.pair_inverse;
  return part.chunk == 1 ? *part.inverse : *part.tail_inverse;
}

CrystalMonitorPlans GeneralWorkspace::crystal_monitor_plans() const {
  if (!crystal_)
    refuse_crystal_part("the crystal monitor's plans");
  const auto& part = *crystal_monitor_;
  const auto tail = problem_.dims.n_modes % part.chunk;
  return {.chunk = part.inverse ? crystal_branches * part.chunk : 0,
          .tail = part.tail_inverse ? crystal_branches * tail : 0,
          .pair = part.pair_inverse ? crystal_branches : 0};
}

void GeneralWorkspace::crystal_bind_monitor(const std::vector<double>& weights,
                                            const std::vector<double>& column_weights) {
  const auto n_t = problem_.dims.n_t;
  require_extent(weights.size(), 4 * n_t, "monitor weights");
  // The monitor reads the branch amplitudes with the tables' column weights, which
  // solprop builds it with (`crystal_monitor_refusal`).
  if (column_weights != problem_.crystal.column_weight)
    throw std::invalid_argument(
        "a boundary monitor on the crystal route reads the tables' column weights: "
        "its column weights must equal crystal.column_weight");
  auto& part = *crystal_monitor_;
  if (part.weights.extent(0) == 0)
    part.weights = RealView2("solprop_native.crystal.monitor_weights", 4, n_t);
  auto host = Kokkos::create_mirror_view(part.weights);
  for (std::size_t row = 0; row < 4; ++row)
    for (std::size_t index = 0; index < n_t; ++index)
      host(row, index) = weights[row * n_t + index];
  graph::deep_copy(execution_space_, part.weights, host);
  execution_space_.fence("solprop_native crystal monitor bind");
  part.removed = 0.0;
  part.found = {};
  monitor_bound_ = true;
}

RealView GeneralWorkspace::crystal_monitor_power(const ComplexView2& state) {
  if (!crystal_)
    refuse_crystal_part("the crystal route's monitor power");
  auto& part = *crystal_monitor_;
  const auto n_t = problem_.dims.n_t;
  const auto n_modes = problem_.dims.n_modes;
  const auto admitted = column_mask();
  for (std::size_t first = 0; first < n_modes; first += part.chunk) {
    const auto count = std::min(part.chunk, n_modes - first);
    const auto rows = crystal_branches * count;
    launch::parallel_for(
        "solprop_native.crystal.monitor_pack",
        Range2(execution_space_, {0, 0}, {rows, n_t}),
        CrystalMonitorPack{.rows = part.rows,
                           .state = state,
                           .admitted = admitted,
                           .first = crystal_branches * first,
                           .n_omega = problem_.dims.n_omega,
                           .inverse_n = 1.0 / static_cast<double>(n_t)});
    if (count == part.chunk) {
      graph::execute(*part.inverse, part.rows, part.rows,
                     KokkosFFT::Normalization::none);
    } else {
      const ComplexView2 tail = Kokkos::subview(
          part.rows, std::make_pair(std::size_t{0}, rows), Kokkos::ALL());
      graph::execute(*part.tail_inverse, tail, tail, KokkosFFT::Normalization::none);
    }
    launch::parallel_for("solprop_native.crystal.monitor_power",
                         Kokkos::RangePolicy<ExecutionSpace>(execution_space_, 0, n_t),
                         CrystalMonitorPower{.power = part.power,
                                             .rows = part.rows,
                                             .column_weight = crystal_column_weights_,
                                             .first_mode = first,
                                             .count = rows,
                                             .accumulate = first != 0});
  }
  ++crystal_counters_.monitor_powers;
  return part.power;
}

std::vector<double> GeneralWorkspace::crystal_monitor_reading() {
  require_loaded();
  if (!monitor_bound_)
    throw std::logic_error("no boundary monitor is bound");
  auto& part = *crystal_monitor_;
  const auto power = crystal_monitor_power(current_);
  const auto sums = monitor_sums("solprop_native.crystal.monitor_sums",
                                 execution_space_, 1, problem_.dims.n_t, part.weights,
                                 CrystalMonitorSample{.power = power});
  double removed = 0.0;
  std::array<double, 5> found{};
  if (problem_.absorber.split_step) {
    removed = part.removed;
    found = part.found;
    part.removed = 0.0;
  }
  std::vector<double> reading{
      sums.values[0], sums.values[1], sums.values[2], sums.values[3], sums.values[4],
      removed,        found[1],       found[2],       found[3],       found[4]};
  for (std::size_t first = 0; first < occupancy_count_;
       first += occupancy_reduction_slots) {
    OccupancySums occupancy;
    launch::parallel_reduce(
        "solprop_native.crystal.occupancy",
        Kokkos::RangePolicy<ExecutionSpace>(execution_space_, 0, problem_.dims.n_modes),
        CrystalMonitorOccupancy{.state = current_,
                                .buckets = occupancy_buckets_,
                                .column_weight = crystal_column_weights_,
                                .n_omega = problem_.dims.n_omega,
                                .first = first},
        Kokkos::Sum<OccupancySums>(occupancy));
    reading.insert(reading.end(), occupancy.values.data(),
                   occupancy.values.data() +
                       std::min(occupancy_reduction_slots, occupancy_count_ - first));
  }
  execution_space_.fence("solprop_native crystal monitor reading");
  return reading;
}

std::optional<std::array<double, 5>> GeneralWorkspace::crystal_split_sums() {
  return crystal_monitor_->found;
}

void GeneralWorkspace::crystal_monitor_split(const double dz,
                                             const ComplexView2& state) {
  auto& part = *crystal_monitor_;
  const auto power = crystal_monitor_power(state);
  SplitSums sums;
  launch::parallel_reduce(
      "solprop_native.crystal.monitor_split",
      Kokkos::RangePolicy<ExecutionSpace>(execution_space_, 0, problem_.dims.n_t),
      CrystalMonitorSplit{.power = power, .weights = part.weights, .dz = dz},
      Kokkos::Sum<SplitSums>(sums));
  execution_space_.fence("solprop_native crystal monitor split");
  for (std::size_t slot = 0; slot < part.found.size(); ++slot)
    part.found[slot] = sums.values[slot];
  part.removed += sums.values[0];
}

double GeneralWorkspace::crystal_analytic_flux() {
  if (!crystal_)
    refuse_crystal_part("the crystal route's analytic flux");
  require_crystal_weights();
  const auto power = crystal_monitor_power(current_);
  double peak = 0.0;
  launch::parallel_reduce(
      "solprop_native.crystal.monitor_peak",
      Kokkos::RangePolicy<ExecutionSpace>(execution_space_, 0, problem_.dims.n_t),
      CrystalMonitorPeak{.power = power}, Kokkos::Max<double>(peak));
  execution_space_.fence("solprop_native crystal analytic flux");
  // `epsilon_0 c = 2 K` exactly (a factor of two), `K` the plan's intensity factor: the
  // flux is not `K max_t P`, the half of the cycle average being in `P` already.
  return 2.0 * crystal_intensity_factor_ * peak;
}

// The rows, `32 chunk n_t` B, and `P`, `8 n_t` B, held from setup whether or not a
// monitor is bound; the weights, `32 n_t` B, from the first bind.
std::size_t GeneralWorkspace::crystal_monitor_bytes() const {
  if (!crystal_monitor_)
    return 0;
  const auto& part = *crystal_monitor_;
  return part.rows.span() * sizeof(Complex) + part.power.span() * sizeof(double) +
         part.weights.span() * sizeof(double);
}
