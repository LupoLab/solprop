// SPDX-FileCopyrightText: 2026 John C. Travers and contributors
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The crystal route's time-domain statistics (solprop SEP 8 section 6.5): the power
// rows whose maxima over the coarse samples are `peak_power` (one row a branch),
// `peak_power_total` (the summed field's row) and `peak_power_window` (each window's
// two branch rows), formed from the field map `F_E` (`CrystalSource::field_map()`),
// the magnetic map computed from it with `q`, `D` and `beta1`, and the monitor's rows
// and plans; and the part's bind, bytes and pass count.
//
// Laid, not built: the bind refuses by name a plan that asks for one of the three,
// does nothing for any other plan, and the rows are refused by name. Nothing is
// allocated, and the part's row (`crystal_time_domain`) reads zero.
//
// Part of statistics.cpp's translation unit (included there, in place; never
// compiled alone).

// The time-domain statistics' own state: none while they are not built.
struct CrystalTimeDomainPart {};

namespace {

// The time-domain statistics, as their refusal names them.
constexpr std::string_view crystal_time_domain_feature =
    "the power rows of the time-domain statistics (peak_power, peak_power_window, "
    "peak_power_total)";

} // namespace

void GeneralWorkspace::crystal_bind_time_domain(const statistics::Plan& plan) {
  if (!crystal_)
    refuse_crystal_part("the crystal route's time-domain statistics");
  for (const statistics::Stat stat : plan.outputs)
    if (stat == statistics::Stat::peak_power ||
        stat == statistics::Stat::peak_power_window ||
        stat == statistics::Stat::peak_power_total)
      refuse_crystal_unbuilt(crystal_time_domain_feature);
}

const RealView2& GeneralWorkspace::crystal_power_rows(const ComplexView2& /*state*/) {
  refuse_crystal_unbuilt(crystal_time_domain_feature);
}

std::size_t GeneralWorkspace::crystal_time_domain_bytes() const { return 0; }

std::size_t GeneralWorkspace::crystal_time_domain_passes() const {
  return crystal_passes_.time_domain;
}
