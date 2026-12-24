// SPDX-FileCopyrightText: 2026 John C. Travers and contributors
//
// SPDX-License-Identifier: GPL-3.0-or-later

// GeneralState over its workspace: host transfers, closing and the forwarders.
// GeneralWorkspace's part: field_to_host, cross_to_host, stage_to_host and
// projected_to_host (each one copy from the memory space into the caller's buffer),
// dispersive_path, and the destructor, which fences before the members are released.
// GeneralState's part (include/solprop_native/general/general_state.hpp): the
// constructor, one forwarder per workspace call through with_team (refused once the
// state is closed, run inside the problem's CpuTeamScope), the counters' readers,
// and close and closed.

#include "general_workspace.hpp"
#include "solprop_native/runtime/graph.hpp"
#include "solprop_native/runtime/refuse.hpp"
#include "solprop_native/session/statistics_plan.hpp"

#include <algorithm>
#include <initializer_list>
#include <string_view>

namespace solprop_native {

std::vector<Complex> GeneralWorkspace::field_to_host() const {
  std::vector<Complex> result(problem_.n_columns() * problem_.dims.n_omega);
  field_to_host(result);
  return result;
}

// One copy from the memory space into the caller's buffer: no staging mirror and no
// element loop, so a large state crosses once (a device's one transfer).
void GeneralWorkspace::cross_to_host(const ComplexView2& source,
                                     const std::span<Complex> destination) const {
  crossed_.to_host += destination.size_bytes();
  if (crossing::takes_ring(destination.size_bytes())) {
    crossing_ring_.to_host(destination.data(), source.data(), destination.size_bytes());
    return;
  }
  const Kokkos::View<Complex**, Layout, Kokkos::HostSpace,
                     Kokkos::MemoryTraits<Kokkos::Unmanaged>>
      host(destination.data(), source.extent(0), source.extent(1));
  // On the stage's instance: a compact problem's team, which the default instance's
  // whole-runtime copy would end and restart.
  graph::deep_copy(execution_space_, host, source);
  execution_space_.fence("solprop_native crossing");
}

void GeneralWorkspace::field_to_host(const std::span<Complex> destination) const {
  if (!initialized_)
    throw std::logic_error("no initial field has been loaded");
  require_extent(destination.size(), problem_.n_columns() * problem_.dims.n_omega,
                 "field destination");
  execution_space_.fence("solprop_native field_to_host");
  cross_to_host(current_, destination);
}

std::vector<Complex> GeneralWorkspace::stage_to_host(const std::size_t stage) const {
  std::vector<Complex> result(problem_.n_columns() * problem_.dims.n_omega);
  stage_to_host(stage, result);
  return result;
}

void GeneralWorkspace::stage_to_host(const std::size_t stage,
                                     const std::span<Complex> destination) const {
  if (!stages_ready_)
    throw std::logic_error("no trial stages have been evaluated");
  if (stage >= problem_.stepper.n_stages)
    throw std::out_of_range("stage index is outside the tableau");
  require_extent(destination.size(), problem_.n_columns() * problem_.dims.n_omega,
                 "stage destination");
  execution_space_.fence("solprop_native stage_to_host");
  const auto selected = Kokkos::subview(stages_, stage, Kokkos::ALL, Kokkos::ALL);
  crossed_.to_host += destination.size_bytes();
  if (crossing::takes_ring(destination.size_bytes())) {
    crossing_ring_.to_host(destination.data(), selected.data(),
                           destination.size_bytes());
    return;
  }
  const auto host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, selected);
  for (std::size_t column = 0; column < problem_.n_columns(); ++column)
    for (std::size_t index = 0; index < problem_.dims.n_omega; ++index)
      destination[column * problem_.dims.n_omega + index] = host(column, index);
}

// The whole projected spectrum, every fine bin. The stage reads only the retained ones
// (at `crop_index_`); where a radial route projects after cropping (the held plasma's
// currents, a retained projection) the others are zero.
std::vector<Complex> GeneralWorkspace::projected_to_host(const bool coarse) {
  if (!stages_ready_)
    throw std::logic_error("no trial stages have been evaluated");
  if (coarse && projected_coarse_spectrum_.extent(0) == 0)
    throw std::logic_error("this quadrature has no embedded rule");
  if (coarse && dispersive_)
    dispersive_->finish_coarse();
  if (coarse)
    finish_quadrature();
  execution_space_.fence("solprop_native projected_to_host");
  const auto host = Kokkos::create_mirror_view_and_copy(
      Kokkos::HostSpace{}, coarse ? projected_coarse_spectrum_ : projected_spectrum_);
  return {host.data(), host.data() + host.size()};
}

std::map<std::string, std::size_t> GeneralWorkspace::crystal_node_blocks() const {
  if (!crystal_)
    return {};
  const auto blocks = crystal_->node_blocks();
  return {{"fused", blocks.fused ? 1U : 0U},
          {"block", blocks.block},
          {"buffers", blocks.buffers}};
}

std::map<std::string, bool> GeneralWorkspace::dispersive_path() const {
  if (separable_dispersive_)
    return {{"alone", separable_dispersive_->alone()},
            {"in_place", separable_dispersive_->in_place()},
            {"borrowed", separable_dispersive_->borrowed()}};
  // The general route: alone when no regional tensor or delayed response runs.
  if (general_ && general_->dispersive() != nullptr)
    return {{"alone", !general_->regional()}, {"in_place", false}, {"borrowed", false}};
  if (!dispersive_)
    return {};
  return {{"alone", dispersive_->alone()},
          {"in_place", dispersive_->in_place()},
          {"borrowed", dispersive_->borrowed()}};
}

// Members are destroyed in reverse order of declaration: each plan before the views
// declared ahead of it, the execution instances before the pools that partition them,
// and every one before an owned Kokkos finalisation (native/AGENTS.md).
GeneralWorkspace::~GeneralWorkspace() { execution_space_.fence(); }

template <class Function, class... Arguments>
decltype(auto) GeneralState::with_team(Function function,
                                       Arguments&&... arguments) const {
  if (!workspace_)
    throw std::logic_error("native state is closed");
  const CpuTeamScope team(workspace_->cpu_team());
  // NOLINTNEXTLINE(readability-avoid-return-with-void-value): returns what the member returns, void included
  return std::invoke(function, *workspace_, std::forward<Arguments>(arguments)...);
}

GeneralState::GeneralState(Problem problem)
    : workspace_(std::make_unique<GeneralWorkspace>(std::move(problem))) {}
GeneralState::~GeneralState() = default;
void GeneralState::set_initial(const std::span<const Complex> field,
                               const std::span<const Complex> noise) {
  with_team([&](GeneralWorkspace& workspace) {
    workspace.set_initial(field, noise);
    // The crystal route's statistics passes are counted from each load.
    workspace.crystal_passes_ = {};
  });
}
void GeneralState::overwrite_field(const std::span<const Complex> field) {
  with_team(&GeneralWorkspace::overwrite_field, field);
}
std::vector<double> GeneralState::trial_step(const double dz,
                                             const TrialScalars& scalars) {
  return with_team(&GeneralWorkspace::trial_step, dz, scalars);
}
void GeneralState::prepare_trial(const double dz, const TrialScalars& scalars) {
  with_team(&GeneralWorkspace::prepare_trial, dz, scalars);
}
void GeneralState::adopt(const std::vector<Complex>& field, const double dz) {
  with_team(&GeneralWorkspace::adopt, field, dz);
}
double GeneralState::low_storage_step(const double dz, const TrialScalars& scalars,
                                      const bool rebuild_table) {
  return with_team(&GeneralWorkspace::low_storage_step, dz, scalars, rebuild_table);
}
void GeneralState::adams_allocate(const std::size_t slots, const bool compensated,
                                  const bool interpolate) {
  with_team(&GeneralWorkspace::adams_allocate, slots, compensated, interpolate);
}
void GeneralState::adams_compensation_start(const std::size_t slot,
                                            const std::vector<double>& rate) {
  with_team(&GeneralWorkspace::adams_compensation_start, slot, rate);
}
void GeneralState::adams_start(const std::size_t slot, const TrialScalars& scalars) {
  with_team(&GeneralWorkspace::adams_start, slot, scalars);
}
void GeneralState::adams_scale(const double rtol, const double atol,
                               const std::vector<double>& weights) {
  with_team(&GeneralWorkspace::adams_scale, rtol, atol, weights);
}
std::vector<double> GeneralState::adams_fused_trial(const double dz,
                                                    const AdamsWeights& weights,
                                                    const std::vector<double>& divisor,
                                                    const TrialScalars& scalars) {
  return with_team(&GeneralWorkspace::adams_fused_trial, dz, weights, divisor, scalars);
}
void GeneralState::adams_fused_accept(const double dz, const AdamsWeights& keep,
                                      const std::size_t free,
                                      const AdamsWeights& dense) {
  with_team(&GeneralWorkspace::adams_fused_accept, dz, keep, free, dense);
}
void GeneralState::adams_hold() { with_team(&GeneralWorkspace::adams_hold); }
void GeneralState::adams_restore() { with_team(&GeneralWorkspace::adams_restore); }
void GeneralState::table_upload(const TableKind kind, std::vector<double> edges,
                                const double lower, const double upper,
                                const std::complex<double>* coefficients,
                                const std::size_t n_intervals,
                                const std::size_t n_terms, const std::size_t n_values) {
  with_team(&GeneralWorkspace::table_upload, kind, std::move(edges), lower, upper,
            coefficients, n_intervals, n_terms, n_values);
}
void GeneralState::table_evaluate(const std::vector<std::size_t>& slots,
                                  const std::vector<double>& positions) {
  with_team(&GeneralWorkspace::table_evaluate, slots, positions);
}
void GeneralState::table_rate(const std::size_t slot, const double z,
                              const bool before) {
  with_team(&GeneralWorkspace::table_rate, slot, z, before);
}
std::vector<Complex> GeneralState::table_terms_to_host(const TableKind kind,
                                                       const std::size_t slot) const {
  return with_team(&GeneralWorkspace::table_terms_to_host, kind, slot);
}
std::vector<Complex>
GeneralState::phase_sum_to_host(const std::vector<double>& weights) {
  return with_team(&GeneralWorkspace::phase_sum_to_host, weights);
}
std::vector<std::string> GeneralState::adams_row_names() const {
  return with_team(&GeneralWorkspace::adams_row_names);
}
std::array<std::size_t, 3>
GeneralState::adams_row_extents(const std::string& name) const {
  return with_team(&GeneralWorkspace::adams_row_extents, name);
}
std::vector<Complex> GeneralState::adams_rows_to_host(const std::string& name) const {
  return with_team(
      [&](GeneralWorkspace& workspace) { return workspace.adams_rows_to_host(name); });
}
void GeneralState::adams_rows_to_host(const std::string& name,
                                      std::complex<double>* destination,
                                      const std::size_t size) const {
  with_team([&](GeneralWorkspace& workspace) {
    workspace.adams_rows_to_host(name, destination, size);
  });
}
void GeneralState::adams_rows_from_host(const std::string& name,
                                        const std::vector<Complex>& values) {
  with_team(&GeneralWorkspace::adams_rows_from_host, name, values);
}
void GeneralState::adams_observe(const AdamsWeights& weights,
                                 const TrialScalars& scalars) {
  with_team(&GeneralWorkspace::adams_observe, weights, scalars);
}
std::vector<double> GeneralState::adams_exponential_trial(
    const double dz, const ExponentialWeights& weights,
    const std::vector<double>& divisor, const TrialScalars& step,
    const TrialScalars& sample, const std::vector<double>& rate) {
  return with_team(&GeneralWorkspace::adams_exponential_trial, dz, weights, divisor,
                   step, sample, rate);
}
void GeneralState::adams_exponential_accept(const double dz, const std::size_t free,
                                            const AdamsWeights& dense) {
  with_team(&GeneralWorkspace::adams_exponential_accept, dz, free, dense);
}
void GeneralState::rk_dense_allocate(const std::vector<double>& weights) {
  with_team(&GeneralWorkspace::rk_dense_allocate, weights);
}
void GeneralState::rk_dense_hold(const double dz) {
  with_team(&GeneralWorkspace::rk_dense_hold, dz);
}
void GeneralState::rk_dense_observe(const double theta, const TrialScalars& carry) {
  with_team(&GeneralWorkspace::rk_dense_observe, theta, carry);
}
void GeneralState::rk_dense_restore() {
  with_team(&GeneralWorkspace::rk_dense_restore);
}
void GeneralState::rk_dense_release() noexcept {
  if (workspace_)
    workspace_->rk_dense_release();
}
void GeneralState::adams_exponential_observe(const double xi, const double dz,
                                             const ExponentialWeights& weights) {
  with_team(&GeneralWorkspace::adams_exponential_observe, xi, dz, weights);
}
std::vector<double> GeneralState::weighted_error(const std::vector<double>& scale) {
  return with_team(&GeneralWorkspace::weighted_error, scale);
}
void GeneralState::set_flow_actions(const std::vector<Complex>& forward,
                                    const std::vector<Complex>& inverse,
                                    const std::vector<unsigned char>& identity) {
  with_team(&GeneralWorkspace::set_flow_actions, forward, inverse, identity);
}
std::vector<Complex> GeneralState::flow_actions_to_host(const bool inverse) const {
  return with_team(&GeneralWorkspace::flow_actions_to_host, inverse);
}
std::vector<Complex> GeneralState::adams_block_to_host() const {
  return with_team(&GeneralWorkspace::adams_block_to_host);
}
std::vector<Complex> GeneralState::adams_exponent_to_host() const {
  return with_team(&GeneralWorkspace::adams_exponent_to_host);
}
std::vector<double>
GeneralState::form_flow_actions(const std::size_t section, const double dz,
                                const std::vector<double>& fractions) {
  return with_team(&GeneralWorkspace::form_flow_actions, section, dz, fractions);
}
void GeneralState::prepare_raman(const std::vector<double>& rates,
                                 const std::vector<double>& densities) {
  with_team(&GeneralWorkspace::prepare_raman, rates, densities);
}
std::vector<double>
GeneralState::statistics(const std::uint64_t flags, const std::vector<double>& windows,
                         const std::vector<double>& on_axis, const double density,
                         const double taper, const double preionisation,
                         const double intensity_factor,
                         const std::vector<double>& channel_preionisation,
                         const std::vector<double>& power_weight) {
  return with_team(&GeneralWorkspace::statistics, flags, windows, on_axis, density,
                   taper, preionisation, intensity_factor, channel_preionisation,
                   power_weight);
}
std::vector<double>
GeneralState::whitened_statistics(const std::vector<Complex>& root,
                                  const std::uint64_t flags,
                                  const std::vector<double>& windows,
                                  const double intensity_factor, const bool spectral) {
  return with_team(&GeneralWorkspace::whitened_statistics, root, flags, windows,
                   intensity_factor, spectral);
}
std::vector<double> GeneralState::spatial_statistics(const std::uint64_t flags,
                                                     const double intensity_factor,
                                                     const double z) {
  return with_team(&GeneralWorkspace::spatial_statistics, flags, intensity_factor, z);
}
std::vector<double> GeneralState::plane_fluence_trace(
    const double center_x, const double center_y, const double dx, const double dy,
    const double extent, const double spacing, const std::size_t n_radii,
    const std::vector<double>& cosines, const std::vector<double>& sines) {
  return with_team(&GeneralWorkspace::plane_fluence_trace, center_x, center_y, dx, dy,
                   extent, spacing, n_radii, cosines, sines);
}
std::vector<double>
GeneralState::axis_populations(const std::vector<double>& matrix,
                               const std::vector<double>& channel_preionisation) {
  return with_team(&GeneralWorkspace::axis_populations, matrix, channel_preionisation);
}
std::vector<double> GeneralState::aperture_statistics(
    const std::uint64_t flags, const std::vector<double>& apertures, const int exponent,
    const std::vector<double>& regions, const double intensity_factor,
    const bool nonlinear, const double z) {
  return with_team(&GeneralWorkspace::aperture_statistics, flags, apertures, exponent,
                   regions, intensity_factor, nonlinear, z);
}
void GeneralState::hold_launch(const double z) {
  with_team(&GeneralWorkspace::hold_launch, z);
}
void GeneralState::finish(const double dz) { with_team(&GeneralWorkspace::finish, dz); }
void GeneralState::bind_monitor(const std::vector<double>& weights,
                                const std::vector<double>& column_weights) {
  with_team(&GeneralWorkspace::bind_monitor, weights, column_weights);
}
void GeneralState::unbind_monitor() noexcept {
  if (workspace_)
    workspace_->unbind_monitor();
}
std::vector<double> GeneralState::monitor_reading() {
  return with_team(&GeneralWorkspace::monitor_reading);
}
std::optional<std::array<double, 5>> GeneralState::split_sums() {
  return with_team(&GeneralWorkspace::split_sums);
}
void GeneralState::bind_edge(const std::vector<double>& faces,
                             const std::vector<double>& clip,
                             const std::vector<double>& totals,
                             const std::vector<double>& synthesis,
                             const std::size_t first_row) {
  with_team(&GeneralWorkspace::bind_edge, faces, clip, totals, synthesis, first_row);
}
CrossedBytes GeneralState::crossed_bytes() const noexcept {
  return workspace_ ? workspace_->crossed_bytes() : CrossedBytes{};
}
void GeneralState::bind_edge_lines(const EdgeLines& lines) {
  with_team(&GeneralWorkspace::bind_edge_lines, lines);
}
EdgeNumbers GeneralState::edge_reading(const bool faces, const bool whole,
                                       const bool totals, const bool strip,
                                       const bool current) {
  return with_team(&GeneralWorkspace::edge_reading, faces, whole, totals, strip,
                   current);
}
void GeneralState::bind_occupancy(const std::vector<unsigned char>& buckets,
                                  const std::size_t count) {
  with_team(&GeneralWorkspace::bind_occupancy, buckets, count);
}
bool GeneralState::crystal() const noexcept {
  return workspace_ && workspace_->problem_.crystal.enabled;
}
void GeneralState::crystal_weights(const double intensity_factor,
                                   const std::span<const double> bin_weights) {
  with_team(&GeneralWorkspace::crystal_weights, intensity_factor, bin_weights);
}
// The crystal route's readings of the committed state, refused before a load.
double GeneralState::crystal_energy() {
  return with_team([](GeneralWorkspace& workspace) {
    workspace.require_loaded();
    return workspace.crystal_energy(workspace.current_);
  });
}
CrystalSums GeneralState::crystal_sums(const std::uint64_t parts,
                                       const std::span<const double> bin_weights,
                                       const std::span<const double> regions) {
  return with_team([&](GeneralWorkspace& workspace) {
    workspace.require_loaded();
    return workspace.crystal_sums(parts, bin_weights, regions);
  });
}
std::vector<double> GeneralState::crystal_monitor_power() {
  return with_team([](GeneralWorkspace& workspace) {
    workspace.require_loaded();
    const auto power = workspace.crystal_monitor_power(workspace.current_);
    const auto host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, power);
    return std::vector<double>(host.data(), host.data() + host.size());
  });
}
double GeneralState::crystal_analytic_flux() {
  return with_team([](GeneralWorkspace& workspace) {
    workspace.require_loaded();
    return workspace.crystal_analytic_flux();
  });
}
void GeneralState::crystal_account_bind(const bool kept) {
  with_team(&GeneralWorkspace::crystal_account_bind, kept);
}
void GeneralState::crystal_account_restore(const CrystalAccount& account) {
  with_team(&GeneralWorkspace::crystal_account_restore, account);
}
std::array<double, 2> GeneralState::crystal_absorber_powers() {
  return with_team([](GeneralWorkspace& workspace) {
    workspace.require_loaded();
    return workspace.crystal_absorber_powers(workspace.current_);
  });
}
std::array<double, 2> GeneralState::crystal_absorbed_energy() const {
  return with_team(&GeneralWorkspace::crystal_absorbed_energy);
}
CrystalAccount GeneralState::crystal_account() const {
  return with_team(&GeneralWorkspace::crystal_account);
}
CrystalTablesView GeneralState::crystal_tables() const {
  return with_team([](GeneralWorkspace& workspace) {
    const auto& problem = workspace.problem_;
    if (!problem.crystal.enabled)
      workspace.refuse_crystal_part("the crystal route's tables");
    const auto& crystal = problem.crystal;
    return CrystalTablesView{.omega = problem.grid.omega,
                             .q = crystal.q,
                             .product_box = crystal.product_box,
                             .spectral_rate = crystal.spectral_rate,
                             .transverse_rate = crystal.transverse_rate,
                             .evanescent_rate = crystal.evanescent_rate,
                             .column_weight = crystal.column_weight};
  });
}
std::string_view GeneralState::crystal_route_name() const {
  return with_team([](const GeneralWorkspace& workspace) -> std::string_view {
    if (!workspace.crystal_)
      workspace.refuse_crystal_part("the crystal route's name");
    const auto& spatial = workspace.problem_.spatial;
    if (spatial.n_x == 1 && spatial.n_y == 1)
      return "plane-wave crystal";
    return spatial.n_y == 1 ? "line crystal" : "Cartesian crystal";
  });
}
CrystalCounters GeneralState::crystal_counters() const noexcept {
  return workspace_ ? workspace_->crystal_counters_ : CrystalCounters{};
}
void GeneralState::crystal_scalar_propagators(const bool on) {
  with_team([on](GeneralWorkspace& workspace) {
    workspace.crystal_scalar_propagators_ = on;
  });
}
namespace {
// Whether `plan` asks for any of `stats`.
bool asks_any(const statistics::Plan& plan,
              std::initializer_list<statistics::Stat> stats) {
  return std::ranges::any_of(plan.outputs, [&](const statistics::Stat stat) {
    return std::ranges::find(stats, stat) != stats.end();
  });
}
// A device view of rows into the returned vector's own storage: one copy on the
// workspace's execution space, fenced, no Kokkos view allocated (as `row_to_host` does
// for one row).
template <class Value, class DeviceView>
CrystalRows<Value> rows_to_host(const ExecutionSpace& space, const DeviceView& rows) {
  CrystalRows<Value> host{.values = std::vector<Value>(rows.size()),
                          .rows = rows.extent(0)};
  const Kokkos::View<Value**, Layout, Kokkos::HostSpace,
                     Kokkos::MemoryTraits<Kokkos::Unmanaged>>
      destination(host.values.data(), rows.extent(0), rows.extent(1));
  graph::deep_copy(space, destination, rows);
  space.fence("solprop_native crystal rows to host");
  return host;
}
} // namespace
void GeneralState::crystal_unbind_statistics() {
  with_team(
      [](GeneralWorkspace& workspace) { workspace.crystal_unbind_time_domain(); });
}
void GeneralState::crystal_bind_time_domain(const statistics::Plan& plan) {
  using statistics::Stat;
  with_team([&](GeneralWorkspace& workspace) {
    if (asks_any(plan,
                 {Stat::peak_power, Stat::peak_power_window, Stat::peak_power_total}))
      workspace.crystal_weights(plan.intensity_factor, plan.bin_weights);
    workspace.crystal_bind_time_domain(plan);
  });
}
void GeneralState::crystal_bind_real_space(const statistics::Plan& plan) {
  using statistics::Stat;
  with_team([&](GeneralWorkspace& workspace) {
    if (asks_any(plan, {Stat::on_axis_intensity, Stat::on_axis_spectrum,
                        Stat::peak_intensity, Stat::beam_radius, Stat::fwhm_r}))
      workspace.crystal_weights(plan.intensity_factor, plan.bin_weights);
    workspace.crystal_bind_real_space(plan);
  });
}
// The crystal route's time-domain, real-space and mask readings of the committed
// state, refused before a load: each one copy into the result's own storage.
CrystalRows<double> GeneralState::crystal_power_rows() {
  return with_team([](GeneralWorkspace& workspace) {
    workspace.require_loaded();
    return rows_to_host<double>(workspace.execution_space_,
                                workspace.crystal_power_rows(workspace.current_));
  });
}
CrystalRows<Complex> GeneralState::crystal_on_axis_rows() {
  return with_team([](GeneralWorkspace& workspace) {
    workspace.require_loaded();
    return rows_to_host<Complex>(workspace.execution_space_,
                                 workspace.crystal_on_axis_rows(workspace.current_));
  });
}
std::vector<double> GeneralState::crystal_on_axis_power() {
  return with_team([](GeneralWorkspace& workspace) {
    workspace.require_loaded();
    const auto& power = workspace.crystal_on_axis_power(workspace.current_);
    std::vector<double> host(power.extent(0));
    const Kokkos::View<double*, Kokkos::HostSpace,
                       Kokkos::MemoryTraits<Kokkos::Unmanaged>>
        destination(host.data(), power.extent(0));
    graph::deep_copy(workspace.execution_space_, destination, power);
    workspace.execution_space_.fence("solprop_native crystal on-axis power to host");
    return host;
  });
}
CrystalRows<double> GeneralState::crystal_node_partials() {
  return with_team([](GeneralWorkspace& workspace) {
    workspace.require_loaded();
    return rows_to_host<double>(workspace.execution_space_,
                                workspace.crystal_node_partials(workspace.current_));
  });
}
CrystalRows<Complex> GeneralState::crystal_node_field() {
  return with_team([](GeneralWorkspace& workspace) {
    workspace.require_loaded();
    return rows_to_host<Complex>(workspace.execution_space_,
                                 workspace.crystal_node_field(workspace.current_));
  });
}
std::array<double, 4> GeneralState::crystal_mask_sums() {
  return with_team([](GeneralWorkspace& workspace) {
    workspace.require_loaded();
    return workspace.crystal_mask_sums(workspace.current_);
  });
}
std::array<double, plane_moment_slots> GeneralState::plane_fluence_moments() {
  return with_team([](GeneralWorkspace& workspace) {
    // The moments read the node partials a node statistic's bind allocates.
    if (workspace.spatial_statistics_partials_.extent(0) !=
        workspace.problem_.dims.n_nodes)
      refuse("the plane's fluence moments need the node partials, which no bind has "
             "allocated on this problem");
    // NOLINTNEXTLINE(*-avoid-c-arrays): the workspace's own signature
    double moments[plane_moment_slots]{};
    workspace.plane_fluence_moments(moments);
    std::array<double, plane_moment_slots> held{};
    std::copy_n(moments, plane_moment_slots, held.begin());
    return held;
  });
}
CrystalPasses GeneralState::crystal_passes() const {
  return with_team([](const GeneralWorkspace& workspace) {
    return CrystalPasses{.time_domain = workspace.crystal_time_domain_passes(),
                         .mask = workspace.crystal_mask_passes()};
  });
}
std::vector<double> GeneralState::crystal_field_map() const {
  return with_team([](const GeneralWorkspace& workspace) {
    if (!workspace.crystal_)
      workspace.refuse_crystal_part("the crystal route's field map");
    const auto host = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace{}, workspace.crystal_->field_map());
    return std::vector<double>(host.data(), host.data() + host.size());
  });
}
CrystalMonitorPlans GeneralState::crystal_monitor_plans() const {
  return with_team(&GeneralWorkspace::crystal_monitor_plans);
}
void GeneralState::phase_plane(const int kind, const double delta,
                               const std::span<const double> taper,
                               const std::uint64_t interval) {
  with_team(&GeneralWorkspace::phase_plane, kind, delta, taper, interval);
}
void GeneralState::promote_fsal() { with_team(&GeneralWorkspace::promote_fsal); }
void GeneralState::clear_fsal() { with_team(&GeneralWorkspace::clear_fsal); }
void GeneralState::set_absorber_quiet(const bool quiet) {
  with_team(&GeneralWorkspace::set_absorber_quiet, quiet);
}
double GeneralState::quadrature_error() const {
  return workspace_ ? workspace_->quadrature_error()
                    : Kokkos::Experimental::quiet_NaN_v<double>;
}
double GeneralState::quadrature_peak() {
  return workspace_ ? workspace_->quadrature_peak()
                    : Kokkos::Experimental::quiet_NaN_v<double>;
}
void GeneralState::note_stiffness(const double z, const double dz) {
  if (workspace_)
    workspace_->note_stiffness(z, dz);
}
std::array<double, 3> GeneralState::stiffness_peak() {
  if (workspace_)
    return workspace_->stiffness_peak();
  const double none = Kokkos::Experimental::quiet_NaN_v<double>;
  return {none, none, none};
}
std::string GeneralState::synthesis_provider() const {
  return workspace_ ? workspace_->synthesis_provider() : "closed";
}
std::string GeneralState::projection_provider() const {
  return workspace_ ? workspace_->projection_provider() : "closed";
}
std::string GeneralState::gemm_shape_policy() const {
  return with_team([](const GeneralWorkspace& /*workspace*/) {
    return std::string(GeneralWorkspace::gemm_shape_policy());
  });
}
std::size_t GeneralState::response_team_size() const noexcept {
  return workspace_ ? workspace_->response_team_size() : 0;
}
std::vector<Complex> GeneralState::field_to_host() const {
  return with_team(
      [&](GeneralWorkspace& workspace) { return workspace.field_to_host(); });
}
void GeneralState::set_crossing_workers(const std::size_t workers) noexcept {
  if (workspace_)
    workspace_->set_crossing_workers(workers);
}
void GeneralState::field_to_host(const std::span<Complex> destination) const {
  with_team([&](GeneralWorkspace& workspace) { workspace.field_to_host(destination); });
}
const Complex* GeneralState::host_field() const {
  return with_team(&GeneralWorkspace::host_field);
}
void GeneralState::count_to_host(const std::size_t bytes) const noexcept {
  if (workspace_)
    workspace_->count_to_host(bytes);
}
void GeneralState::stage_to_host(const std::size_t stage,
                                 const std::span<Complex> destination) const {
  with_team([&](GeneralWorkspace& workspace) {
    workspace.stage_to_host(stage, destination);
  });
}
std::vector<Complex> GeneralState::stage_to_host(const std::size_t stage) const {
  return with_team(
      [&](GeneralWorkspace& workspace) { return workspace.stage_to_host(stage); });
}
std::vector<Complex> GeneralState::projected_to_host(const bool coarse) {
  return with_team(&GeneralWorkspace::projected_to_host, coarse);
}
std::map<std::string, bool> GeneralState::dispersive_path() const {
  return with_team(&GeneralWorkspace::dispersive_path);
}
std::map<std::string, std::size_t> GeneralState::crystal_node_blocks() const {
  return with_team(&GeneralWorkspace::crystal_node_blocks);
}
std::map<std::string, std::size_t> GeneralState::memory_ledger() const {
  return with_team(&GeneralWorkspace::memory_ledger);
}
CpuSizing GeneralState::execution_sizing() const {
  return with_team(&GeneralWorkspace::execution_sizing);
}
const CpuExecution& GeneralState::cpu_execution() const {
  return with_team(&GeneralWorkspace::cpu_execution);
}
const FftPlanning& GeneralState::fft_planning() const {
  return with_team([](const GeneralWorkspace& workspace) -> const FftPlanning& {
    return workspace.problem_.fft_planning;
  });
}
double GeneralState::planning_seconds() const noexcept {
  return workspace_ ? workspace_->planning_seconds() : 0.0;
}
double GeneralState::raman_planning_seconds() const noexcept {
  return workspace_ ? workspace_->raman_planning_seconds() : 0.0;
}
std::string GeneralState::raman_fft_provider() const {
  return workspace_ ? workspace_->raman_fft_provider() : "none";
}
std::map<std::string, int> GeneralState::raman_fft_tasks() const {
  return workspace_ ? workspace_->raman_fft_tasks() : std::map<std::string, int>{};
}
std::size_t GeneralState::raman_kernel_transforms() const noexcept {
  return workspace_ ? workspace_->raman_kernel_transforms() : 0;
}
bool GeneralState::fsal_ready() const noexcept {
  return workspace_ && workspace_->fsal_ready();
}
bool GeneralState::profiled() const noexcept {
  return workspace_ && workspace_->problem_.profile.enabled;
}
std::size_t GeneralState::rk_source_evaluations() const noexcept {
  return workspace_ ? workspace_->rk_source_evaluations() : 0;
}
std::size_t GeneralState::axis_scans() const noexcept {
  return workspace_ ? workspace_->axis_scans() : 0;
}
void GeneralState::bind_host_source(std::shared_ptr<HostSource> source) {
  with_team([&](GeneralWorkspace& workspace) {
    workspace.bind_host_source(std::move(source));
  });
}
HostSource* GeneralState::host_source() const noexcept {
  return workspace_ ? workspace_->host_source() : nullptr;
}
void GeneralState::arm_source_fault(std::function<void()> fault) noexcept {
  if (workspace_)
    workspace_->arm_source_fault(std::move(fault));
}
void GeneralState::host_evaluation(const double z, const HostPurpose purpose) noexcept {
  if (workspace_)
    workspace_->host_evaluation(z, purpose);
}
bool GeneralState::closed() const noexcept { return !workspace_; }
void GeneralState::close() noexcept { workspace_.reset(); }

} // namespace solprop_native
