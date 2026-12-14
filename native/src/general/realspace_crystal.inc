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
// Laid, not built: the bind refuses by name a plan that asks for one of the five, does
// nothing for any other plan, and the rows and partials are refused by name. Nothing
// is allocated, and the part's row (`crystal_real_space`) reads zero.
//
// Part of statistics.cpp's translation unit (included there, in place, after
// timedomain_crystal.inc; never compiled alone).

// The real-space statistics' own state: none while they are not built.
struct CrystalRealSpacePart {};

namespace {

// The on-axis and the node statistics, as their refusals name them.
constexpr std::string_view crystal_on_axis_feature =
    "the on-axis rows of the real-space statistics (on_axis_intensity, "
    "on_axis_spectrum)";
constexpr std::string_view crystal_node_feature =
    "the node partials of the real-space statistics (peak_intensity, beam_radius, "
    "fwhm_r)";

} // namespace

// The bind is where a plan that asks for a fluence width without its width rule is
// refused by name (`Plan::validate` admits the widths with or without one on the
// crystal route); while the node statistics are not built, it refuses them all.
void GeneralWorkspace::crystal_bind_real_space(const statistics::Plan& plan) {
  using statistics::Stat;
  if (!crystal_)
    refuse_crystal_part("the crystal route's real-space statistics");
  for (const Stat stat : plan.outputs) {
    if (stat == Stat::on_axis_intensity || stat == Stat::on_axis_spectrum)
      refuse_crystal_unbuilt(crystal_on_axis_feature);
    if (stat == Stat::peak_intensity || stat == Stat::beam_radius ||
        stat == Stat::fwhm_r)
      refuse_crystal_unbuilt(crystal_node_feature);
  }
}

const ComplexView2&
GeneralWorkspace::crystal_on_axis_rows(const ComplexView2& /*state*/) {
  refuse_crystal_unbuilt(crystal_on_axis_feature);
}

const RealView& GeneralWorkspace::crystal_on_axis_power(const ComplexView2& /*state*/) {
  refuse_crystal_unbuilt(crystal_on_axis_feature);
}

const RealView2&
GeneralWorkspace::crystal_node_partials(const ComplexView2& /*state*/) {
  refuse_crystal_unbuilt(crystal_node_feature);
}

const ComplexView2&
GeneralWorkspace::crystal_node_field(const ComplexView2& /*state*/) {
  refuse_crystal_unbuilt(crystal_node_feature);
}

std::size_t GeneralWorkspace::crystal_real_space_bytes() const { return 0; }
