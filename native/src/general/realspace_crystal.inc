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
// **The node field** (solprop's `_real_space`, numpy's `ifft2` over `(n_y, n_x)`). Per
// column and bin the four components `E_x, E_y, Z0 H_y, -Z0 H_x` (the on-axis rows'
// contraction, column by column), each times `1 / (n_x n_y)` once, are written into
// the source's three scratch volumes and a fourth of this part's, `(n_omega, n_y,
// n_x)`, x fastest, unshifted FFT order; then the source's backward transverse plan
// (`exp(+i k x)`, unnormalised) runs on each, none on one node. The scratch is the
// stage's: every stage rewrites it before reading it, so no field bit moves.
//
// **The node partials**, per node chunk of the monitor and per pair `(E_p, G_p)`: the
// pair's analytic spectra packed into the monitor's `2 count` rows as the on-axis
// power's are, one backward transform (the tail plan on a short last chunk), then
// `I[node, t] = sum_p Re(z(E_p) conj(z(G_p)))` into a row buffer `(chunk, n_t)`, the y
// pair added to the x pair's. After the y pair, the free route's slots: 0 the signed
// fluence `dt sum_t K I` (J/m^2, `dt` the coarse grid's, not the fine step), 1 `max_t K
// I`, 2 the magnitude `K dt sum_{p,t} |z(E_p)| |z(G_p)|`. `peak_intensity` is the
// largest slot 1 over every node (not the brightest-fluence node's); the widths are
// the free route's host code on slot 0 (statistics_crystal_plan.cpp).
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
// the plane wave's one weight is 1. The on-axis rows synthesise no node.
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
// V^2/m^2 (both made by a bind that plans an on-axis statistic, empty until then);
// the fourth component volume `(n_omega n_y n_x)`, `-Z0 H_x` beside the source's
// scratch, and the node chunk's intensity rows `(chunk, n_t)`, V^2/m^2 (both made by a
// bind that plans a node statistic or a width, empty until then); and `node_field`, an
// unmanaged view of the scratch's three volumes `(3, stride)`, no bytes of its own.
struct CrystalRealSpacePart {
  ComplexView2 axis_rows;
  RealView axis_power;
  ComplexView fourth;
  RealView2 intensity;
  ComplexView2 node_field;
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

// The node pass's synthesis of column `mode` at bin `bin` (solprop's `_real_space`
// before `_local_statistics`): the column's `E_x`, `E_y` (`sum_j F_E[c, p, j, b] a_j`)
// and `Z0 H_y` (`Z0 sum_j h_y a_j`) into the source's scratch, components 0 to 2, and
// `-Z0 H_x` (`-Z0 sum_j h_x a_j`) into the fourth volume, each times `scale`, `1 / (n_x
// n_y)` once, at the volume's column `mode` (x fastest, unshifted FFT order), V/m. The
// backward transverse transform then takes each volume to the nodes (numpy's `ifft2`).
struct CrystalNodeSynthesis {
  ComplexView2 state;
  CrystalCells cells;
  ComplexView fourth;
  CrystalMagneticMap magnetic;
  double impedance{}, scale{};

  KOKKOS_INLINE_FUNCTION void operator()(const std::size_t mode,
                                         const std::size_t bin) const {
    const Complex a0 = state(mode * crystal_branches, bin);
    const Complex a1 = state(mode * crystal_branches + 1, bin);
    double h_x0 = 0.0;
    double h_y0 = 0.0;
    double h_x1 = 0.0;
    double h_y1 = 0.0;
    magnetic(mode, 0, bin, h_x0, h_y0);
    magnetic(mode, 1, bin, h_x1, h_y1);
    const Complex e_x = magnetic.electric(mode, 0, 0, bin) * a0 +
                        magnetic.electric(mode, 0, 1, bin) * a1;
    const Complex e_y = magnetic.electric(mode, 1, 0, bin) * a0 +
                        magnetic.electric(mode, 1, 1, bin) * a1;
    const Complex g_x = impedance * (h_y0 * a0 + h_y1 * a1);
    const Complex g_y = -impedance * (h_x0 * a0 + h_x1 * a1);
    cells(0, bin, mode) = scale * e_x;
    cells(1, bin, mode) = scale * e_y;
    cells(2, bin, mode) = scale * g_x;
    fourth(bin * cells.plane + mode) = scale * g_y;
  }
};

// One pass's sample of a node chunk's rows: row `2 r` the analytic spectrum of node
// `first + r`'s field component (`field`, a volume at the nodes, `(n_omega, n_y n_x)`
// flat), row `2 r + 1` that of its closure (`closure`), at index `index`: the node's
// bin times `f_b / n_t` (`f_b` 1 at bins 0 and `n_omega - 1`, 2 between; `n_t` the
// coarse count), zero from `n_omega` on.
struct CrystalNodePack {
  ComplexView2 rows;
  ComplexView field, closure;
  std::size_t first{}, plane{}, n_omega{};
  double inverse_n{};

  KOKKOS_INLINE_FUNCTION void operator()(const std::size_t row,
                                         const std::size_t index) const {
    if (index >= n_omega) {
      rows(row, index) = Complex{};
      return;
    }
    const double factor = index == 0 || index + 1 == n_omega ? 1.0 : 2.0;
    const auto& volume = row % 2 == 0 ? field : closure;
    rows(row, index) = factor * inverse_n * volume(index * plane + first + row / 2);
  }
};

// One pass's reduction at node `first + r` of the chunk: `Re(z_E conj(z_G))` of its two
// rows at each coarse sample into its intensity row (written by the first pair, added
// by the second), and `sum_t |z_E| |z_G|` into its slot 2 (likewise). After the second
// pair, the node's partials in the free route's slots: 0 the signed fluence `dt sum_t K
// I` (J/m^2; `dt` the coarse grid's), 1 `max_t K I` (W/m^2, NaN where a sample is), 2
// the magnitude `K dt sum_{p,t} |z_E| |z_G|` (J/m^2), `K = epsilon_0 c / 2`.
struct CrystalNodePower {
  RealView2 intensity, partials;
  ComplexView2 rows;
  std::size_t first{}, n_t{};
  double factor{}, dt{};
  bool last{};

  KOKKOS_INLINE_FUNCTION void operator()(const std::size_t row) const {
    const std::size_t node = first + row;
    double magnitude = 0.0;
    for (std::size_t index = 0; index < n_t; ++index) {
      const Complex e = rows(2 * row, index);
      const Complex g = rows(2 * row + 1, index);
      const double product = e.real() * g.real() + e.imag() * g.imag();
      magnitude += Kokkos::abs(e) * Kokkos::abs(g);
      if (last)
        intensity(row, index) += product;
      else
        intensity(row, index) = product;
    }
    if (!last) {
      partials(node, 2) = magnitude;
      return;
    }
    magnitude += partials(node, 2);
    double sum = 0.0;
    double peak = factor * intensity(row, 0);
    for (std::size_t index = 0; index < n_t; ++index) {
      const double value = factor * intensity(row, index);
      sum += value;
      if (Kokkos::isnan(value) || value > peak)
        peak = value;
    }
    partials(node, 0) = dt * sum;
    partials(node, 1) = peak;
    partials(node, 2) = factor * dt * magnitude;
  }
};

// A plan's fluence-width rule, checked where the crystal route reads it
// (`Plan::validate` admits the widths with or without one there): a line rule on a line
// (`n_y = 1`) with one x a node, or a plane rule with x and y the grid's own counts and
// its rings' angles; at least two samples on x and a positive term count. Refused by
// name otherwise.
void require_crystal_width_rule(const statistics::Plan& plan, const std::size_t n_x,
                                const std::size_t n_y, const std::size_t n_nodes) {
  using statistics::Widths;
  constexpr std::string_view widths = "the fluence widths (beam_radius, fwhm_r)";
  if (plan.widths == Widths::none)
    refuse(widths, " on the crystal route need the plan's width rule, and this plan "
                   "has none");
  if (plan.widths != Widths::line && plan.widths != Widths::plane)
    refuse(widths,
           " on the crystal route take a line rule (3) or a plane rule (4), "
           "and this plan's rule is ",
           static_cast<int>(plan.widths));
  if (plan.n_nodes != n_nodes || plan.width_x.size() < 2 || plan.width_terms == 0)
    refuse(widths, " need the plan's ", n_nodes,
           " nodes, two x samples at least and a "
           "positive term count, and the plan holds ",
           plan.n_nodes, " nodes, ", plan.width_x.size(), " x samples and ",
           plan.width_terms, " terms");
  if (plan.widths == Widths::line && (n_y != 1 || plan.width_x.size() != n_x))
    refuse(widths, " of a line rule need a line (n_y = 1) and one x a node (", n_x,
           "), and the grid is ", n_x, " by ", n_y, " with ", plan.width_x.size(),
           " x samples");
  if (plan.widths == Widths::plane &&
      (n_y < 2 || plan.width_x.size() != n_x || plan.width_y.size() != n_y ||
       plan.ring_cosines.empty() || plan.ring_cosines.size() != plan.ring_sines.size()))
    refuse(widths, " of a plane rule need the grid's ", n_x, " x and ", n_y,
           " y samples (n_y at least 2) and as many ring cosines as sines, at least "
           "one, and the rule holds ",
           plan.width_x.size(), " x, ", plan.width_y.size(), " y, ",
           plan.ring_cosines.size(), " cosines and ", plan.ring_sines.size(), " sines");
}

} // namespace

// The bind is where a plan that asks for a fluence width without its width rule, or
// with a rule the crystal grid cannot read (a radial or slab rule, or the wrong
// extents), is refused by name (`Plan::validate` admits the widths with or without
// one on the crystal route). A plan that asks for an on-axis statistic makes the
// on-axis rows, their power row and the device on-axis weights; one that asks for a
// node statistic or a width makes the fourth component volume, the intensity rows and
// the node partials `spatial_statistics_partials_` `(n_nodes, 3)`; either makes the
// device frequencies. Each view once.
void GeneralWorkspace::crystal_bind_real_space(const statistics::Plan& plan) {
  using statistics::Stat;
  if (!crystal_)
    refuse_crystal_part("the crystal route's real-space statistics");
  bool on_axis = false;
  bool nodes = false;
  bool widths = false;
  for (const Stat stat : plan.outputs) {
    on_axis =
        on_axis || stat == Stat::on_axis_intensity || stat == Stat::on_axis_spectrum;
    widths = widths || stat == Stat::beam_radius || stat == Stat::fwhm_r;
    nodes = nodes || widths || stat == Stat::peak_intensity;
  }
  const auto n_nodes = problem_.dims.n_nodes;
  if (widths)
    require_crystal_width_rule(plan, problem_.spatial.n_x, problem_.spatial.n_y,
                               n_nodes);
  if (!on_axis && !nodes)
    return;
  const auto n_t = problem_.dims.n_t;
  const auto n_omega = problem_.dims.n_omega;
  const auto n_modes = problem_.dims.n_modes;
  if (!crystal_real_space_)
    crystal_real_space_ = std::make_shared<CrystalRealSpacePart>();
  auto& part = *crystal_real_space_;
  if (on_axis) {
    if (part.axis_rows.extent(0) != 4 || part.axis_rows.extent(1) != n_omega)
      part.axis_rows = ComplexView2("solprop_native.crystal.axis_rows", 4, n_omega);
    if (part.axis_power.extent(0) != n_t)
      part.axis_power = RealView("solprop_native.crystal.axis_power", n_t);
    if (crystal_on_axis_.extent(0) != n_modes) {
      crystal_on_axis_ = ComplexView("solprop_native.crystal.on_axis", n_modes);
      copy_vector(execution_space_, crystal_on_axis_, problem_.crystal.on_axis);
    }
  }
  if (nodes) {
    const auto volume = n_omega * n_nodes;
    const auto chunk = crystal_monitor_->chunk;
    if (part.fourth.extent(0) != volume)
      part.fourth = ComplexView("solprop_native.crystal.fourth_volume", volume);
    if (part.intensity.extent(0) != chunk || part.intensity.extent(1) != n_t)
      part.intensity = RealView2("solprop_native.crystal.node_intensity", chunk, n_t);
    if (spatial_statistics_partials_.extent(0) != n_nodes)
      spatial_statistics_partials_ =
          RealView2("solprop_native.spatial.statistics_partials", n_nodes, 3);
    const auto cells = crystal_->cells();
    // The source's transverse plans run on the fourth volume only at its scratch's
    // alignment (`CrystalSource::transverse`): checked here, at the bind, not at the
    // first reading.
    constexpr std::uintptr_t alignment = crystal_component_alignment_bytes;
    if (reinterpret_cast<std::uintptr_t>(part.fourth.data()) % alignment !=
        reinterpret_cast<std::uintptr_t>(cells.values.data()) % alignment)
      refuse<std::logic_error>("the crystal route's fourth component volume is not "
                               "aligned as the source's scratch");
    part.node_field =
        ComplexView2(cells.values.data(), crystal_components, cells.stride);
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

// The node pass's synthesis: the four volumes at the nodes (the backward transverse
// transform of each, none on the plane wave's one node), the scratch's three and the
// fourth; returned, the scratch's three, `(3, stride)`: `E_x`, `E_y`, `Z0 H_y`, a row
// each, the volume `(n_omega, n_y, n_x)` flat and padded to the scratch's stride (the
// fourth, `-Z0 H_x`, is not a row). Refused before a bind that plans a node statistic
// or a width.
const ComplexView2& GeneralWorkspace::crystal_node_field(const ComplexView2& state) {
  if (!crystal_)
    refuse_crystal_part("the crystal route's node field");
  if (!crystal_real_space_ || crystal_real_space_->fourth.extent(0) == 0)
    refuse(crystal_node_feature,
           " are read after a bind that plans one of them, and none has on this "
           "crystal problem");
  auto& part = *crystal_real_space_;
  const auto n_omega = problem_.dims.n_omega;
  const auto n_x = problem_.spatial.n_x;
  const auto n_y = problem_.spatial.n_y;
  const CrystalMagneticMap magnetic{.field_map = crystal_->field_map(),
                                    .q = crystal_statistics_->q,
                                    .omega = crystal_omega_,
                                    .phi = crystal_phi_,
                                    .admitted = column_mask(),
                                    .beta1 = problem_.crystal.beta1,
                                    .inverse_mu0 = problem_.crystal.inverse_mu0,
                                    .n_omega = n_omega};
  launch::parallel_for(
      "solprop_native.crystal.node_synthesis",
      Range2(execution_space_, {0, 0}, {problem_.dims.n_modes, n_omega}),
      CrystalNodeSynthesis{.state = state,
                           .cells = crystal_->cells(),
                           .fourth = part.fourth,
                           .magnetic = magnetic,
                           .impedance = problem_.crystal.impedance,
                           .scale = crystal_->inverse_area_count()});
  // The transverse plans run on the source's own instance: the volumes are written
  // first; the volume overload fences that instance, after the three in its order.
  execution_space_.fence("solprop_native crystal node synthesis");
  if (problem_.dims.n_nodes > 1) {
    crystal_->transverse(KokkosFFT::Direction::backward);
    crystal_->transverse(
        CrystalSource::ComplexView3(part.fourth.data(), n_omega, n_y, n_x),
        KokkosFFT::Direction::backward);
  }
  return part.node_field;
}

// The nodes' partials `(n_nodes, 3)` of `state` (the file head; `CrystalNodePower`):
// per node chunk two passes through the monitor's rows, the x pair `(E_x, Z0 H_y)`
// then the y pair `(E_y, -Z0 H_x)`, each one backward transform of `2 count` rows.
const RealView2& GeneralWorkspace::crystal_node_partials(const ComplexView2& state) {
  static_cast<void>(crystal_node_field(state));
  auto& part = *crystal_real_space_;
  auto& monitor = *crystal_monitor_;
  const auto n_t = problem_.dims.n_t;
  const auto n_omega = problem_.dims.n_omega;
  const auto n_nodes = problem_.dims.n_nodes;
  const auto volume = n_omega * n_nodes;
  const auto cells = crystal_->cells();
  // The x pair reads the scratch's components 0 and 2, the y pair component 1 and the
  // fourth volume: unmanaged views of each volume, flat.
  const std::array<ComplexView, 2> fields{
      ComplexView(cells.values.data(), volume),
      ComplexView(cells.values.data() + cells.stride, volume)};
  const std::array<ComplexView, 2> closures{
      ComplexView(cells.values.data() + 2 * cells.stride, volume), part.fourth};
  for (std::size_t first = 0; first < n_nodes; first += monitor.chunk) {
    const auto count = std::min(monitor.chunk, n_nodes - first);
    const auto rows = 2 * count;
    for (std::size_t pair = 0; pair < 2; ++pair) {
      launch::parallel_for(
          "solprop_native.crystal.node_pack",
          Range2(execution_space_, {0, 0}, {rows, n_t}),
          CrystalNodePack{.rows = monitor.rows,
                          .field = fields.at(pair),
                          .closure = closures.at(pair),
                          .first = first,
                          .plane = n_nodes,
                          .n_omega = n_omega,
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
          "solprop_native.crystal.node_power",
          Kokkos::RangePolicy<ExecutionSpace>(execution_space_, 0, count),
          CrystalNodePower{.intensity = part.intensity,
                           .partials = spatial_statistics_partials_,
                           .rows = monitor.rows,
                           .first = first,
                           .n_t = n_t,
                           .factor = crystal_intensity_factor_,
                           .dt = problem_.grid.dt,
                           .last = pair == 1});
    }
  }
  // The transforms run on their rows' own instance: fenced, with the workspace's,
  // before the partials are read.
  fft_space_for_rows(monitor.rows).fence("solprop_native crystal node partials");
  if (const auto tail = n_nodes % monitor.chunk; tail != 0)
    fft_space_for_rows(Kokkos::subview(monitor.rows,
                                       std::make_pair(std::size_t{0}, 2 * tail),
                                       Kokkos::ALL()))
        .fence("solprop_native crystal node partials");
  execution_space_.fence("solprop_native crystal node partials");
  return spatial_statistics_partials_;
}

// The on-axis rows' `4 16 n_omega` B and their power row's `8 n_t` B from the first
// bind that plans an on-axis statistic, and the device on-axis weights' `16 n_modes` B
// once that bind has made them; the fourth volume's `16 n_omega n_nodes` B and the
// intensity rows' `8 chunk n_t` B from the first bind that plans a node statistic or a
// width; 0 before (the device frequencies are counted in `crystal_time_domain`,
// whichever bind made them; the node partials in `spatial_statistics_partials`; the
// node field is a view of the source's scratch).
std::size_t GeneralWorkspace::crystal_real_space_bytes() const {
  std::size_t bytes = crystal_on_axis_.span() * sizeof(Complex);
  if (crystal_real_space_)
    bytes += crystal_real_space_->axis_rows.span() * sizeof(Complex) +
             crystal_real_space_->axis_power.span() * sizeof(double) +
             crystal_real_space_->fourth.span() * sizeof(Complex) +
             crystal_real_space_->intensity.span() * sizeof(double);
  return bytes;
}
