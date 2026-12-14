// SPDX-FileCopyrightText: 2026 John C. Travers and contributors
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The crystal route's boundary monitor (solprop SEP 8 section 6.5, SEP 21): its rows
// and plans, its power `P(t)`, its reading in the watch's layout, its split sums and
// occupancy, and the analytic flux `epsilon_0 c max_t P`. Not built yet: each entry
// refuses by name; the setup's allocation and planning and the split's hook do
// nothing. `bind_monitor`, `monitor_reading` and `split_sums` (statistics_monitor.inc)
// dispatch here on a crystal problem.
//
// Part of statistics.cpp's translation unit (included there, in place; never
// compiled alone).

// The monitor's own rows, plans and power, allocated and planned at setup (none yet).
struct CrystalMonitorPart {};

void GeneralWorkspace::allocate_crystal_monitor() {}

void GeneralWorkspace::plan_crystal_monitor() {}

// The workspace's own wording, which a bind or a reading on a crystal problem has
// always refused with.
void GeneralWorkspace::crystal_bind_monitor(const std::vector<double>& /*weights*/,
                                            const std::vector<double>&
                                            /*column_weights*/) {
  refuse_crystal_part("a boundary monitor");
}

RealView GeneralWorkspace::crystal_monitor_power(const ComplexView2& /*state*/) {
  refuse_crystal_part("a boundary monitor");
}

std::vector<double> GeneralWorkspace::crystal_monitor_reading() {
  refuse_crystal_part("a boundary monitor");
}

std::optional<std::array<double, 5>> GeneralWorkspace::crystal_split_sums() {
  refuse_crystal_part("a boundary monitor");
}

void GeneralWorkspace::crystal_monitor_split(const double /*dz*/,
                                             const ComplexView2& /*state*/) {}

double GeneralWorkspace::crystal_analytic_flux() {
  refuse_crystal_part("a boundary monitor");
}

std::size_t GeneralWorkspace::crystal_monitor_bytes() const { return 0; }
