// SPDX-FileCopyrightText: 2026 John C. Travers and contributors
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The crystal route's time-domain statistics (solprop SEP 8 section 6.5): the power
// rows whose maxima over the coarse samples are `peak_power` (one row a branch),
// `peak_power_total` (the summed field's row) and `peak_power_window` (each window's
// two branch rows), formed from the field map `F_E` (`CrystalSource::field_map()`),
// the magnetic map computed from it (`CrystalMagneticMap`), and the monitor's rows
// and plans; and the part's bind, bytes and pass count.
//
// **The magnetic map** (solprop's `magnetic_field_map` and `magnetic_map`). `h = k x e
// / (omega mu0)` per branch and sample, `e` the three rows of `F_E`, `k = (q_x, q_y,
// k_z)` with `(q_x, q_y)` the tables' stored `q` (`0.0 - k`, read as stored, never the
// grid's wavenumbers) and `k_z = -Im D + beta1 omega` on the sample mask M, 0 off it,
// `D` the stored operator and `beta1` the frame's inverse velocity (s/m,
// `Problem::Crystal::beta1`). `1 / mu0` is the lowered `Problem::Crystal::inverse_mu0`
// (solprop's `EPS0 C^2`, m/H), divided by `omega` (rad/s) where any of the sample's six
// `F_E` entries is non-zero; the scale is 0 elsewhere, so no zero frequency is divided
// by. `F_H` is in S (A/V); only its x and y rows are formed. `k_z` is formed strictly
// (`beta1 omega` rounded, then the sum), as solprop forms it; the rest of the map
// follows solprop's order in this contracting file, so it agrees to rounding.
//
// **The power rows** (solprop's `_time_domain`). For each pair `(e, h, half)` of `((x,
// y, +1/2), (y, x, -1/2))` a column's signals are the analytic signals of `F_E[e] a`
// and `F_H[h] a` on the `n_t` coarse samples: the one-sided spectrum at bins 0 to
// `n_omega - 1` of a complex row of `n_t`, times `f_b / n_t` (`f_b` 1 at bins 0 and
// `n_omega - 1`, 2 between; `n_t` the coarse count, never `n_to`), inverted by the
// monitor's
// backward plans (`exp(+i omega t)`; `Normalization::none`, so the `1 / n_t` is the
// pack's). Then `S(t) += half sum_c w_c Re(e conj(h))`, `w_c` the column weight of the
// mode, time the outer index and a chunk's columns summed in order, each chunk's sum
// times `half` added to the row. No `K` and no `epsilon_0 c`: `H` carries `1 / mu0`, so
// `S` is in W, W/m or W/m^2 by the kind's column weights. The rows, `(3 + 2 n_windows,
// n_t)`: row `j` branch `j`'s alone (`peak_power`); row 2 the branch-summed field's, `e
// = sum_j F_E[e, j] a_j` and the same of `h`, which holds the cross-branch terms
// (`peak_power_total`: not `max_t (S_0 + S_1)`, and not the analytic flux); rows `3 + 2
// k + j` window `k`'s branch `j` (`peak_power_window`, window-major), the window's gate
// `lo <= omega < hi`, half-open on the grid's stored frequencies, applied to the
// amplitudes in the pack.
//
// **Passes.** A pass packs one pair's two signals of each column of a node chunk into
// the monitor's `(2 chunk, n_t)` rows (`e` in the leading `count` rows, `h` in the next
// `count`), transforms them once and reduces them into one power row. Per chunk:
// `peak_power_total` alone 2 (one a pair, the branches summed in the pack),
// `peak_power` 4 (pair by branch), both 6, each window 4 more. A reading forms the rows
// of every plan bound since the run's start, which forgets the last start's
// (`crystal_unbind_time_domain`; a run's row statistics are a subset of its plane
// statistics, so a run forms one set); a row no bound plan asks for is NaN, so a
// statistic read without a bind that planned it reads NaN, never a plausible zero. The
// windows' edges are fixed by the first bind of a start that plans
// `peak_power_window`: a later bind of other edges in the same start is refused, so
// no plan reads another plan's windows, and the next start binds its own.
// `crystal_passes_.time_domain` counts each reading's passes over the whole state, not
// per chunk.
//
// Part of statistics.cpp's translation unit (included there, in place; never
// compiled alone).

// The time-domain statistics' own state, made at the first bind that plans one of
// them: the power rows `(3 + 2 n_windows, n_t)`, W (or W/m, W/m^2); the windows' gates
// `(n_windows, n_omega)` flat, one byte a bin; and which rows a reading forms, with the
// windows' edges, which a run's start forgets and its binds set again (the views stay,
// made again only on a change of extent).
struct CrystalTimeDomainPart {
  RealView2 rows;
  ByteView gates;
  std::vector<double> window_edges;
  std::size_t n_windows = 0;
  bool branches = false, total = false, windows = false;
};

namespace {

// `k_z = -Im D + beta1 omega` on the sample mask, as solprop forms it: the product
// rounded, then the sum, never fused.
SOLPROP_NATIVE_STRICT_FUNCTION
KOKKOS_INLINE_FUNCTION double
crystal_axial_root(const double operator_imag, const double beta1, const double omega) {
  SOLPROP_NATIVE_STRICT_BLOCK
  const double frame = beta1 * omega;
  return -operator_imag + frame;
}

// The grid's frequencies on the device, `omega` `(n_omega)`, rad/s: made and copied
// once, when `omega` does not yet hold `grid_omega`'s extent. The magnetic map reads
// them, so every bind of a statistic that forms `F_H` calls this; the bytes are
// counted in the `crystal_time_domain` row whenever the view exists, whichever bind
// made it.
void crystal_device_omega(RealView& omega, const std::vector<double>& grid_omega,
                          const ExecutionSpace& space) {
  if (omega.extent(0) == grid_omega.size())
    return;
  omega = RealView("solprop_native.crystal.omega", grid_omega.size());
  copy_vector(space, omega, grid_omega);
}

// The magnetic map's x and y rows at one sample of mode `mode`, branch `branch`, bin
// `bin`, S (A/V): `h_x = (k_y e_z - k_z e_y) s`, `h_y = (k_z e_x - k_x e_z) s` (the
// file head). `field_map` is `(n_modes, 3, 2, n_omega)` flat; `q` `(n_modes, 2)` flat,
// x first; `phi` `(2 n_modes, n_omega)`, flat column `mode * 2 + branch`; `admitted`
// the sample mask, a row per flat column; `omega` `(n_omega)`, rad/s.
struct CrystalMagneticMap {
  ConstRealView field_map;
  RealView q, omega;
  ComplexView2 phi;
  ColumnMask admitted;
  double beta1{}, inverse_mu0{};
  std::size_t n_omega{};

  // `F_E[mode, component, branch, bin]`, dimensionless.
  KOKKOS_INLINE_FUNCTION double electric(const std::size_t mode,
                                         const std::size_t component,
                                         const std::size_t branch,
                                         const std::size_t bin) const {
    return field_map(((mode * 3 + component) * crystal_branches + branch) * n_omega +
                     bin);
  }

  KOKKOS_INLINE_FUNCTION void operator()(const std::size_t mode,
                                         const std::size_t branch,
                                         const std::size_t bin, double& h_x,
                                         double& h_y) const {
    bool carries = false;
    for (std::size_t component = 0; component < 3; ++component)
      for (std::size_t other = 0; other < crystal_branches; ++other)
        carries = carries || electric(mode, component, other, bin) != 0.0;
    if (!carries) {
      h_x = 0.0;
      h_y = 0.0;
      return;
    }
    const std::size_t column = mode * crystal_branches + branch;
    const double k_z =
        admitted(column, bin) != 0U
            ? crystal_axial_root(phi(column, bin).imag(), beta1, omega(bin))
            : 0.0;
    const double scale = inverse_mu0 / omega(bin);
    const double k_x = q(2 * mode);
    const double k_y = q(2 * mode + 1);
    const double e_x = electric(mode, 0, branch, bin);
    const double e_y = electric(mode, 1, branch, bin);
    const double e_z = electric(mode, 2, branch, bin);
    h_x = (k_y * e_z - k_z * e_y) * scale;
    h_y = (k_z * e_x - k_x * e_z) * scale;
  }
};

// One pass's sample of a chunk's rows: row `r < count` the electric signal `e` of mode
// `first_mode + r`, row `count + r` its magnetic signal `h`, at bin `index`: `(f_b /
// n_t) sum_j T_j a_j` over the branches `branch_first ... branch_last`, `T` row
// `e_component` of `F_E` or `h_component` of `F_H`, the amplitudes gated by window
// `gate`'s row of `gates` when `gated`; zero from index `n_omega` on (the analytic
// signal's empty half).
struct CrystalPowerPack {
  ComplexView2 rows, state;
  CrystalMagneticMap magnetic;
  ByteView gates;
  std::size_t first_mode{}, count{}, n_omega{}, e_component{}, h_component{};
  std::size_t branch_first{}, branch_last{}, gate{};
  bool gated{};
  double inverse_n{};

  KOKKOS_INLINE_FUNCTION void operator()(const std::size_t row,
                                         const std::size_t index) const {
    if (index >= n_omega || (gated && gates(gate * n_omega + index) == 0U)) {
      rows(row, index) = Complex{};
      return;
    }
    const bool closure = row >= count;
    const std::size_t mode = first_mode + (closure ? row - count : row);
    Complex sum{};
    for (std::size_t branch = branch_first; branch <= branch_last; ++branch) {
      double table = 0.0;
      if (closure) {
        double h_x = 0.0;
        double h_y = 0.0;
        magnetic(mode, branch, index, h_x, h_y);
        table = h_component == 0 ? h_x : h_y;
      } else {
        table = magnetic.electric(mode, e_component, branch, index);
      }
      sum += table * state(mode * crystal_branches + branch, index);
    }
    const double factor = index == 0 || index + 1 == n_omega ? 1.0 : 2.0;
    rows(row, index) = factor * inverse_n * sum;
  }
};

// One pass's reduction into power row `out`: `power(out, t) += half sum_r w_c Re(e_r(t)
// conj(h_r(t)))` over the chunk's `count` columns in order, `w_c` the weight of mode
// `first_mode + r`; time the outer index.
struct CrystalPowerReduce {
  RealView2 power;
  ComplexView2 rows;
  ConstRealView column_weight;
  std::size_t first_mode{}, count{}, out{};
  double half{};

  KOKKOS_INLINE_FUNCTION void operator()(const std::size_t index) const {
    double sum = 0.0;
    for (std::size_t row = 0; row < count; ++row) {
      const Complex e = rows(row, index);
      const Complex h = rows(count + row, index);
      sum +=
          column_weight(first_mode + row) * (e.real() * h.real() + e.imag() * h.imag());
    }
    power(out, index) += half * sum;
  }
};

// One pass of a reading: the pair's components and sign, the branches packed (both for
// the summed field), the window when gated, and the power row it reduces into.
struct CrystalPowerPass {
  std::size_t e_component{}, h_component{};
  double half{};
  std::size_t branch_first{}, branch_last{};
  bool gated{};
  std::size_t gate{}, out{};
};

// The time-domain statistics, as their refusals name them.
constexpr std::string_view crystal_time_domain_feature =
    "the power rows of the time-domain statistics (peak_power, peak_power_window, "
    "peak_power_total)";

} // namespace

void GeneralWorkspace::crystal_unbind_time_domain() noexcept {
  if (!crystal_time_domain_)
    return;
  auto& part = *crystal_time_domain_;
  part.branches = false;
  part.total = false;
  part.windows = false;
  part.window_edges.clear();
  part.n_windows = 0;
}

void GeneralWorkspace::crystal_bind_time_domain(const statistics::Plan& plan) {
  using statistics::Stat;
  if (!crystal_)
    refuse_crystal_part("the crystal route's time-domain statistics");
  bool branches = false;
  bool total = false;
  bool windows = false;
  for (const Stat stat : plan.outputs) {
    branches = branches || stat == Stat::peak_power;
    total = total || stat == Stat::peak_power_total;
    windows = windows || stat == Stat::peak_power_window;
  }
  if (!branches && !total && !windows)
    return;
  const auto n_t = problem_.dims.n_t;
  const auto n_omega = problem_.dims.n_omega;
  if (!crystal_time_domain_)
    crystal_time_domain_ = std::make_shared<CrystalTimeDomainPart>();
  auto& part = *crystal_time_domain_;
  part.branches = part.branches || branches;
  part.total = part.total || total;
  part.windows = part.windows || windows;
  if (windows && !part.window_edges.empty() && plan.windows != part.window_edges)
    refuse<BackendRefusal>("the crystal route's energy windows are one set a run: "
                           "two plans of this run's start ask peak_power_window over "
                           "different windows");
  if (windows && part.window_edges.empty()) {
    if (plan.windows.size() % 2 != 0)
      refuse<BackendRefusal>("the crystal route's windows are pairs of edges, and ",
                             plan.windows.size(), " values do not fill them");
    // Each window's gate on the grid's stored frequencies, half-open: comparisons
    // alone, exact on any build.
    const auto n_windows = plan.windows.size() / 2;
    const auto& omega = problem_.grid.omega;
    std::vector<unsigned char> gates(n_windows * n_omega, 0U);
    for (std::size_t window = 0; window < n_windows; ++window) {
      const double lo = plan.windows[2 * window];
      const double hi = plan.windows[2 * window + 1];
      for (std::size_t bin = 0; bin < n_omega; ++bin)
        gates[window * n_omega + bin] = omega[bin] >= lo && omega[bin] < hi ? 1U : 0U;
    }
    if (part.gates.extent(0) != gates.size())
      part.gates = ByteView("solprop_native.crystal.window_gates", gates.size());
    copy_vector(execution_space_, part.gates, gates);
    part.n_windows = n_windows;
    part.window_edges = plan.windows;
  }
  const auto rows = 3 + crystal_branches * part.n_windows;
  if (part.rows.extent(0) != rows || part.rows.extent(1) != n_t)
    part.rows = RealView2("solprop_native.crystal.power_rows", rows, n_t);
  crystal_device_omega(crystal_omega_, problem_.grid.omega, execution_space_);
  execution_space_.fence("solprop_native crystal time-domain bind");
}

const RealView2& GeneralWorkspace::crystal_power_rows(const ComplexView2& state) {
  if (!crystal_)
    refuse_crystal_part("the crystal route's power rows");
  if (!crystal_time_domain_)
    refuse(crystal_time_domain_feature,
           " are read after a bind that plans one of them, and none has on this "
           "crystal problem");
  auto& part = *crystal_time_domain_;
  auto& monitor = *crystal_monitor_;
  const auto n_t = problem_.dims.n_t;
  const auto n_omega = problem_.dims.n_omega;
  const auto n_modes = problem_.dims.n_modes;
  // The passes of a reading, the pair outermost.
  constexpr std::array<std::array<std::size_t, 2>, 2> pairs{{{0, 1}, {1, 0}}};
  constexpr std::array<double, 2> halves{0.5, -0.5};
  // A host list (no Kokkos allocation): `2 (2 + 1 + 2 n_windows)` passes at most.
  std::vector<CrystalPowerPass> passes;
  const auto add = [&](const CrystalPowerPass& pass) { passes.push_back(pass); };
  for (std::size_t pair = 0; pair < pairs.size(); ++pair) {
    const auto [e_component, h_component] = pairs[pair];
    if (part.branches)
      for (std::size_t branch = 0; branch < crystal_branches; ++branch)
        add({.e_component = e_component,
             .h_component = h_component,
             .half = halves[pair],
             .branch_first = branch,
             .branch_last = branch,
             .out = branch});
    if (part.total)
      add({.e_component = e_component,
           .h_component = h_component,
           .half = halves[pair],
           .branch_first = 0,
           .branch_last = crystal_branches - 1,
           .out = 2});
    if (part.windows)
      for (std::size_t window = 0; window < part.n_windows; ++window)
        for (std::size_t branch = 0; branch < crystal_branches; ++branch)
          add({.e_component = e_component,
               .h_component = h_component,
               .half = halves[pair],
               .branch_first = branch,
               .branch_last = branch,
               .gated = true,
               .gate = window,
               .out = 3 + crystal_branches * window + branch});
  }
  const CrystalMagneticMap magnetic{.field_map = crystal_->field_map(),
                                    .q = crystal_statistics_->q,
                                    .omega = crystal_omega_,
                                    .phi = crystal_phi_,
                                    .admitted = column_mask(),
                                    .beta1 = problem_.crystal.beta1,
                                    .inverse_mu0 = problem_.crystal.inverse_mu0,
                                    .n_omega = n_omega};
  graph::deep_copy(execution_space_, part.rows, 0.0);
  // The rows no bound plan asks for: NaN, never read as a power.
  constexpr double unformed = std::numeric_limits<double>::quiet_NaN();
  if (!part.branches)
    graph::deep_copy(execution_space_,
                     Kokkos::subview(part.rows,
                                     std::make_pair(std::size_t{0}, crystal_branches),
                                     Kokkos::ALL()),
                     unformed);
  if (!part.total)
    graph::deep_copy(execution_space_, Kokkos::subview(part.rows, 2, Kokkos::ALL()),
                     unformed);
  // A start that binds no window keeps an earlier start's window rows (the view is
  // made again only on a change of extent): NaN too.
  if (!part.windows && part.rows.extent(0) > 3)
    graph::deep_copy(
        execution_space_,
        Kokkos::subview(part.rows, std::make_pair(std::size_t{3}, part.rows.extent(0)),
                        Kokkos::ALL()),
        unformed);
  for (std::size_t first = 0; first < n_modes; first += monitor.chunk) {
    const auto count = std::min(monitor.chunk, n_modes - first);
    const auto rows = crystal_branches * count;
    for (const auto& pass : passes) {
      launch::parallel_for(
          "solprop_native.crystal.power_pack",
          Range2(execution_space_, {0, 0}, {rows, n_t}),
          CrystalPowerPack{.rows = monitor.rows,
                           .state = state,
                           .magnetic = magnetic,
                           .gates = part.gates,
                           .first_mode = first,
                           .count = count,
                           .n_omega = n_omega,
                           .e_component = pass.e_component,
                           .h_component = pass.h_component,
                           .branch_first = pass.branch_first,
                           .branch_last = pass.branch_last,
                           .gate = pass.gate,
                           .gated = pass.gated,
                           .inverse_n = 1.0 / static_cast<double>(n_t)});
      if (count == monitor.chunk) {
        graph::execute(*monitor.inverse, monitor.rows, monitor.rows,
                       KokkosFFT::Normalization::none);
      } else {
        const ComplexView2 tail = Kokkos::subview(
            monitor.rows, std::make_pair(std::size_t{0}, rows), Kokkos::ALL());
        graph::execute(*monitor.tail_inverse, tail, tail,
                       KokkosFFT::Normalization::none);
      }
      launch::parallel_for(
          "solprop_native.crystal.power_reduce",
          Kokkos::RangePolicy<ExecutionSpace>(execution_space_, 0, n_t),
          CrystalPowerReduce{.power = part.rows,
                             .rows = monitor.rows,
                             .column_weight = crystal_column_weights_,
                             .first_mode = first,
                             .count = count,
                             .out = pass.out,
                             .half = pass.half});
    }
  }
  crystal_passes_.time_domain += passes.size();
  // The transforms run on their rows' own instance: fenced, with the workspace's,
  // before the rows are read.
  fft_space_for_rows(monitor.rows).fence("solprop_native crystal power rows");
  if (const auto tail = n_modes % monitor.chunk; tail != 0)
    fft_space_for_rows(
        Kokkos::subview(monitor.rows,
                        std::make_pair(std::size_t{0}, crystal_branches * tail),
                        Kokkos::ALL()))
        .fence("solprop_native crystal power rows");
  execution_space_.fence("solprop_native crystal power rows");
  return part.rows;
}

// The device frequencies' `8 n_omega` B whenever a bind has made them (this part's or
// another that forms `F_H`), and the power rows' `8 (3 + 2 n_windows) n_t` B and the
// gates' `n_windows n_omega` B from the first bind that plans a time-domain statistic;
// 0 before any of them.
std::size_t GeneralWorkspace::crystal_time_domain_bytes() const {
  const std::size_t omega = crystal_omega_.span() * sizeof(double);
  if (!crystal_time_domain_)
    return omega;
  const auto& part = *crystal_time_domain_;
  return omega + part.rows.span() * sizeof(double) +
         part.gates.span() * sizeof(unsigned char);
}

std::size_t GeneralWorkspace::crystal_time_domain_passes() const {
  return crystal_passes_.time_domain;
}
