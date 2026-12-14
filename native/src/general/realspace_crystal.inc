// SPDX-FileCopyrightText: 2026 John C. Travers and contributors
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The crystal route's real-space statistics (solprop SEP 8 section 6.5): on the axis,
// the four rows `E_x, E_y, Z0 H_y, -Z0 H_x` at x = y = 0 (the columns contracted with
// the lowered on-axis weights) and their power over the coarse samples, whose maximum
// is `on_axis_intensity` and whose spectrum is `on_axis_spectrum`; at the nodes, the
// partials `peak_intensity` and the fluence widths `beam_radius` and `fwhm_r` are
// finished from, in the free route's member `spatial_statistics_partials_` and its
// slots; and the part's bind and bytes. It reads the time-domain file's magnetic map.
//
// **The on-axis rows** (solprop's `_real_space` and `_axis_statistics`). Per bin `b`,
// `axis_p[b] = sum_c on_axis_c sum_j F_E[c, p, j, b] a[c, j, b]` for `p` in (x, y), and
// the closure `Z0 H_y`, `-Z0 H_x` of the same contraction, `closure_x[b] = sum_c
// on_axis_c (Z0 sum_j F_H[c, y, j, b] a)` and `closure_y[b] = sum_c on_axis_c (-Z0
// sum_j F_H[c, x, j, b] a)`, `F_H` the magnetic map (S, `CrystalMagneticMap`) and `Z0`
// the lowered `Problem::Crystal::impedance` (ohm, solprop's `1 / (EPS0 C)`), so each
// row is in V/m per bin. `on_axis_c` is the lowered weight as stored (solprop's
// `geometry.on_axis`, `exp(-i (k_y y[0] + k_x x[0])) / n_columns`, the `1 / n_columns`
// inside it and nothing conjugated): the trigonometric interpolant at the laboratory
// x = y = 0, which on an odd count lies between nodes, never a node's value. The
// columns are summed in mode order (x fastest), the branches in order within a mode;
// the plane wave's one weight is 1. No node is synthesised.
//
// **The on-axis power** `P(t) = sum_p Re(z(axis_p) conj(z(closure_p)))`, V^2/m^2, no
// `K`: `z` the analytic signal on the `n_t` coarse samples, the monitor's pack (the
// one-sided spectrum times `f_b / n_t`, `f_b` 1 at bins 0 and `n_omega - 1`, 2 between,
// `n_t` the coarse count; zero from `n_omega` on) inverted by its two-row backward
// plan (`exp(+i omega t)`, `Normalization::none`, so the `1 / n_t` is the pack's). Two
// passes, one a pair `(axis_p, closure_p)` packed into the monitor's leading two rows;
// the two pairs are summed per sample before any maximum. `on_axis_intensity = K max_t
// P` and `on_axis_spectrum[b] = K (w_b / d_omega) sum_p Re(axis_p conj(closure_p))`
// are finished on the host (statistics_crystal_plan.cpp).
//
// Part of statistics.cpp's translation unit (included there, in place, after
// timedomain_crystal.inc; never compiled alone).

// The real-space statistics' own state, made at the first bind that plans one of
// them: the on-axis rows `(4, n_omega)`, V/m per bin, and their power row `(n_t)`,
// V^2/m^2 (both made by a bind that plans an on-axis statistic, empty until then).
struct CrystalRealSpacePart {
  ComplexView2 axis_rows;
  RealView axis_power;
};

namespace {

// The on-axis and the node statistics, as their refusals name them.
constexpr std::string_view crystal_on_axis_feature =
    "the on-axis rows of the real-space statistics (on_axis_intensity, "
    "on_axis_spectrum)";
constexpr std::string_view crystal_node_feature =
    "the node partials of the real-space statistics (peak_intensity, beam_radius, "
    "fwhm_r)";

// The on-axis row `row` at bin `bin` of `state`: `sum_c on_axis_c T_c`, `T_c` column
// `c`'s `sum_j F_E[c, row, j, bin] a_j` for rows 0 and 1, `Z0 sum_j h_y a_j` for row 2
// and `-Z0 sum_j h_x a_j` for row 3 (the file head); `on_axis` `(n_modes)`, complex, as
// lowered.
struct CrystalAxisRows {
  ComplexView2 rows, state;
  ComplexView on_axis;
  CrystalMagneticMap magnetic;
  double impedance{};
  std::size_t n_modes{};

  KOKKOS_INLINE_FUNCTION void operator()(const std::size_t row,
                                         const std::size_t bin) const {
    Complex sum{};
    for (std::size_t mode = 0; mode < n_modes; ++mode) {
      Complex column{};
      for (std::size_t branch = 0; branch < crystal_branches; ++branch) {
        double table = 0.0;
        if (row < 2) {
          table = magnetic.electric(mode, row, branch, bin);
        } else {
          double h_x = 0.0;
          double h_y = 0.0;
          magnetic(mode, branch, bin, h_x, h_y);
          table = row == 2 ? h_y : h_x;
        }
        column += table * state(mode * crystal_branches + branch, bin);
      }
      if (row == 2)
        column = impedance * column;
      else if (row == 3)
        column = -impedance * column;
      sum += on_axis(mode) * column;
    }
    rows(row, bin) = sum;
  }
};

// One pass's sample of the monitor's leading two rows: row 0 the analytic spectrum of
// on-axis row `pair` (`axis_p`), row 1 that of row `2 + pair` (its closure), at index
// `index`: the row's bin times `f_b / n_t`, zero from `n_omega` on.
struct CrystalAxisPack {
  ComplexView2 rows, axis;
  std::size_t pair{}, n_omega{};
  double inverse_n{};

  KOKKOS_INLINE_FUNCTION void operator()(const std::size_t row,
                                         const std::size_t index) const {
    if (index >= n_omega) {
      rows(row, index) = Complex{};
      return;
    }
    const double factor = index == 0 || index + 1 == n_omega ? 1.0 : 2.0;
    rows(row, index) = factor * inverse_n * axis(row == 0 ? pair : 2 + pair, index);
  }
};

// One pass's reduction into the power row at sample `index`: `Re(z_0 conj(z_1))` of
// the monitor's two leading rows, written by the first pair and added by the second.
struct CrystalAxisPower {
  RealView power;
  ComplexView2 rows;
  bool first{};

  KOKKOS_INLINE_FUNCTION void operator()(const std::size_t index) const {
    const Complex e = rows(0, index);
    const Complex g = rows(1, index);
    const double product = e.real() * g.real() + e.imag() * g.imag();
    if (first)
      power(index) = product;
    else
      power(index) += product;
  }
};

} // namespace

// The bind is where a plan that asks for a fluence width without its width rule is
// refused by name (`Plan::validate` admits the widths with or without one on the
// crystal route); while the node statistics are not built, it refuses them all. A
// plan that asks for an on-axis statistic makes the on-axis rows, their power row, the
// device on-axis weights and the device frequencies, each once.
void GeneralWorkspace::crystal_bind_real_space(const statistics::Plan& plan) {
  using statistics::Stat;
  if (!crystal_)
    refuse_crystal_part("the crystal route's real-space statistics");
  bool on_axis = false;
  for (const Stat stat : plan.outputs) {
    on_axis =
        on_axis || stat == Stat::on_axis_intensity || stat == Stat::on_axis_spectrum;
    if (stat == Stat::peak_intensity || stat == Stat::beam_radius ||
        stat == Stat::fwhm_r)
      refuse_crystal_unbuilt(crystal_node_feature);
  }
  if (!on_axis)
    return;
  const auto n_t = problem_.dims.n_t;
  const auto n_omega = problem_.dims.n_omega;
  const auto n_modes = problem_.dims.n_modes;
  if (!crystal_real_space_)
    crystal_real_space_ = std::make_shared<CrystalRealSpacePart>();
  auto& part = *crystal_real_space_;
  if (part.axis_rows.extent(0) != 4 || part.axis_rows.extent(1) != n_omega)
    part.axis_rows = ComplexView2("solprop_native.crystal.axis_rows", 4, n_omega);
  if (part.axis_power.extent(0) != n_t)
    part.axis_power = RealView("solprop_native.crystal.axis_power", n_t);
  if (crystal_on_axis_.extent(0) != n_modes) {
    crystal_on_axis_ = ComplexView("solprop_native.crystal.on_axis", n_modes);
    copy_vector(execution_space_, crystal_on_axis_, problem_.crystal.on_axis);
  }
  crystal_device_omega(crystal_omega_, problem_.grid.omega, execution_space_);
  execution_space_.fence("solprop_native crystal real-space bind");
}

const ComplexView2& GeneralWorkspace::crystal_on_axis_rows(const ComplexView2& state) {
  if (!crystal_)
    refuse_crystal_part("the crystal route's on-axis rows");
  if (!crystal_real_space_ || crystal_real_space_->axis_rows.extent(0) == 0)
    refuse(crystal_on_axis_feature,
           " are read after a bind that plans one of them, and none has on this "
           "crystal problem");
  auto& part = *crystal_real_space_;
  const auto n_omega = problem_.dims.n_omega;
  const CrystalMagneticMap magnetic{.field_map = crystal_->field_map(),
                                    .q = crystal_statistics_->q,
                                    .omega = crystal_omega_,
                                    .phi = crystal_phi_,
                                    .admitted = column_mask(),
                                    .beta1 = problem_.crystal.beta1,
                                    .inverse_mu0 = problem_.crystal.inverse_mu0,
                                    .n_omega = n_omega};
  launch::parallel_for("solprop_native.crystal.axis_rows",
                       Range2(execution_space_, {0, 0}, {std::size_t{4}, n_omega}),
                       CrystalAxisRows{.rows = part.axis_rows,
                                       .state = state,
                                       .on_axis = crystal_on_axis_,
                                       .magnetic = magnetic,
                                       .impedance = problem_.crystal.impedance,
                                       .n_modes = problem_.dims.n_modes});
  execution_space_.fence("solprop_native crystal on-axis rows");
  return part.axis_rows;
}

const RealView& GeneralWorkspace::crystal_on_axis_power(const ComplexView2& state) {
  const auto& axis = crystal_on_axis_rows(state);
  auto& part = *crystal_real_space_;
  auto& monitor = *crystal_monitor_;
  const auto n_t = problem_.dims.n_t;
  const auto n_omega = problem_.dims.n_omega;
  // The monitor's leading two rows, which its two-row plan transforms.
  const ComplexView2 pair_rows = Kokkos::subview(
      monitor.rows, std::make_pair(std::size_t{0}, crystal_branches), Kokkos::ALL());
  const auto& plan = crystal_pair_plan();
  for (std::size_t pair = 0; pair < 2; ++pair) {
    launch::parallel_for("solprop_native.crystal.axis_pack",
                         Range2(execution_space_, {0, 0}, {crystal_branches, n_t}),
                         CrystalAxisPack{.rows = pair_rows,
                                         .axis = axis,
                                         .pair = pair,
                                         .n_omega = n_omega,
                                         .inverse_n = 1.0 / static_cast<double>(n_t)});
    graph::execute(plan, pair_rows, pair_rows, KokkosFFT::Normalization::none);
    launch::parallel_for("solprop_native.crystal.axis_power",
                         Kokkos::RangePolicy<ExecutionSpace>(execution_space_, 0, n_t),
                         CrystalAxisPower{.power = part.axis_power,
                                          .rows = pair_rows,
                                          .first = pair == 0});
  }
  // The transforms run on their rows' own instance: fenced, with the workspace's,
  // before the row is read.
  fft_space_for_rows(pair_rows).fence("solprop_native crystal on-axis power");
  execution_space_.fence("solprop_native crystal on-axis power");
  return part.axis_power;
}

const RealView2&
GeneralWorkspace::crystal_node_partials(const ComplexView2& /*state*/) {
  refuse_crystal_unbuilt(crystal_node_feature);
}

const ComplexView2&
GeneralWorkspace::crystal_node_field(const ComplexView2& /*state*/) {
  refuse_crystal_unbuilt(crystal_node_feature);
}

// The on-axis rows' `4 16 n_omega` B and their power row's `8 n_t` B from the first
// bind that plans an on-axis statistic, and the device on-axis weights' `16 n_modes` B
// once that bind has made them; 0 before (the device frequencies are counted in
// `crystal_time_domain`, whichever bind made them).
std::size_t GeneralWorkspace::crystal_real_space_bytes() const {
  std::size_t bytes = crystal_on_axis_.span() * sizeof(Complex);
  if (crystal_real_space_)
    bytes += crystal_real_space_->axis_rows.span() * sizeof(Complex) +
             crystal_real_space_->axis_power.span() * sizeof(double);
  return bytes;
}
