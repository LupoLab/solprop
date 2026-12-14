// SPDX-FileCopyrightText: 2026 John C. Travers and contributors
//
// SPDX-License-Identifier: GPL-3.0-or-later

// What the general workspace refuses before it allocates, and a trial's scalars.
// require_general_problem checks a Problem in groups, each refusing by name: first a
// crystal problem's features and data (require_crystal, require_crystal_features), the
// extents and their size arithmetic (require_extents), a general modal route's
// channel mask (require_channel_mask), the spatial measure and the
// separable and planar geometries (require_spatial), the windows, transforms,
// operator, tableau and absorbers (require_operator), the plasma and Raman component
// tables (require_components), the plasma column (require_plasma) and the Raman terms
// and kernel (require_raman), and a transverse index profile (require_profile).
// GeneralWorkspace::require_trial_scalars checks a
// trial's TrialScalars against the bound problem.

#include "general_workspace.hpp"

#include <array>
#include <cstdio>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>

namespace solprop_native {

namespace {

// The extents that size the workspace's allocations.
struct Extents {
  std::size_t effective_node_pol{}, field{}, transform{};
};

// The extents are positive and every allocation's size fits a size_t.
Extents require_extents(const Problem& problem) {
  if (problem.dims.n_omega == 0 || problem.dims.n_t == 0 || problem.dims.n_to == 0 ||
      problem.dims.n_modes == 0 || problem.dims.n_pol_state == 0 ||
      problem.dims.n_nodes == 0 || problem.dims.n_pol_transform == 0)
    throw std::invalid_argument("all transform and FFT extents must be positive");
  const auto effective_node_pol =
      checked_product(problem.dims.n_pol_transform, problem.dims.n_pol_state,
                      "effective node polarisation");
  if (effective_node_pol > 2)
    throw std::invalid_argument("at most two effective node components are supported");
  if (problem.dims.node_chunk == 0 || problem.dims.node_chunk > problem.dims.n_nodes)
    throw std::invalid_argument("node_chunk must lie in [1, n_nodes]");
  if (problem.stepper.n_stages == 0)
    throw std::invalid_argument("the tableau must contain a stage");
  const auto columns =
      checked_product(problem.dims.n_modes, problem.dims.n_pol_state, "field columns");
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
  constexpr auto policy_limit =
      static_cast<std::size_t>(std::numeric_limits<int>::max());
  if (problem.dims.n_to > policy_limit || problem.dims.n_t > policy_limit ||
      problem.dims.n_omega > policy_limit || columns > policy_limit ||
      problem.dims.node_chunk > policy_limit)
    throw std::length_error("accelerator policy extent exceeds signed 32-bit range");
#endif
  const auto rows = checked_product(problem.dims.n_nodes, problem.dims.n_pol_transform,
                                    "transform rows");
  const auto field = checked_product(columns, problem.dims.n_omega, "field");
  const auto modal_time = checked_product(columns, problem.dims.n_to, "modal time");
  const auto chunk_rows =
      checked_product(problem.dims.node_chunk, effective_node_pol, "node chunk rows");
  const auto node_time = checked_product(chunk_rows, problem.dims.n_to, "node time");
  // The hybrid planar kind carries its x half alone, (n_x, n_p) and its transpose.
  const auto transform =
      problem.free_geometry() ? 0
      : problem.slab_geometry()
          ? checked_product(problem.spatial.n_x, problem.spatial.n_p,
                            "slab transform matrix")
          : checked_product(rows, problem.dims.n_modes, "transform matrix");
  const auto stage_field =
      checked_product(problem.stepper.n_stages, field, "stage field");
  require_allocation(field, sizeof(Complex), "field bytes");
  require_allocation(modal_time, sizeof(Complex), "modal-time bytes");
  require_allocation(node_time, sizeof(Complex), "node-time bytes");
  require_allocation(transform, sizeof(double), "transform-matrix bytes");
  if (!problem.transform.projection_coarse_matrix.empty() &&
      problem.dims.family != FieldFamily::envelope) {
    const auto stacked_rows =
        checked_product(2, problem.dims.n_modes, "stacked projection rows");
    require_allocation(
        checked_product(stacked_rows, problem.dims.n_to, "stacked projection"),
        sizeof(double), "stacked-projection bytes");
  }
  require_allocation(stage_field, sizeof(Complex), "stage-field bytes");
  if (problem.plasma.enabled && !problem.plasma.envelope) {
    require_allocation(
        checked_product(chunk_rows, problem.dims.n_omega, "held nodal spectrum"),
        sizeof(Complex), "held nodal spectrum bytes");
    require_allocation(checked_product(2, modal_time, "held stacked projection"),
                       sizeof(double), "held stacked projection bytes");
    require_allocation(checked_product(problem.dims.n_modes,
                                       checked_product(problem.dims.node_chunk,
                                                       problem.dims.n_pol_transform,
                                                       "held projection rows"),
                                       "held projection"),
                       sizeof(double), "held projection bytes");
  }
  require_extent(problem.grid.crop_index.size(), problem.dims.n_omega, "crop_index");
  require_extent(problem.grid.active_mask.size(), problem.dims.n_omega, "active_mask");
  require_extent(problem.grid.norm_mask.size(), problem.dims.n_omega, "norm_mask");
  require_extent(problem.grid.omega_window.size(), problem.dims.n_omega,
                 "omega_window");
  if (!problem.grid.omega.empty())
    require_extent(problem.grid.omega.size(), problem.dims.n_omega, "omega");
  return {
      .effective_node_pol = effective_node_pol, .field = field, .transform = transform};
}

// A general modal route's channel mask (solprop SEP 55): one row of bins per channel,
// none outside the active band. Any other route carries none.
void require_channel_mask(const Problem& problem) {
  const auto& mask = problem.general.channel_mask;
  if (!problem.general.enabled) {
    if (!mask.empty())
      throw std::invalid_argument("a channel mask requires general_modal");
    return;
  }
  const auto n = problem.dims.n_omega;
  require_extent(mask.size(), checked_product(problem.dims.n_modes, n, "channel mask"),
                 "channel_mask");
  for (std::size_t index = 0; index < mask.size(); ++index)
    if (mask[index] != 0U && problem.grid.active_mask[index % n] == 0U)
      throw std::invalid_argument(
          "the channel mask holds a bin outside the active band");
}

// The spatial measure's and the separable and planar geometries' data.
void require_spatial(const Problem& problem) {
  if (!problem.spatial.spectral_weights.empty()) {
    require_extent(problem.spatial.spectral_weights.size(), problem.dims.n_modes,
                   "spatial_spectral_weights");
    require_extent(problem.spatial.on_axis.size(), problem.dims.n_modes,
                   "spatial_on_axis");
    if ((!problem.slab_geometry() && problem.dims.n_nodes != problem.dims.n_modes) ||
        problem.dims.n_pol_transform != 1)
      throw std::invalid_argument(
          "radial statistics require a scalar square transform");
    for (const double weight : problem.spatial.spectral_weights)
      if (!std::isfinite(weight) || weight <= 0.0)
        throw std::invalid_argument(
            "spatial spectral weights must be finite and positive");
  } else if (!problem.spatial.on_axis.empty()) {
    throw std::invalid_argument("spatial on-axis weights require the spectral measure");
  }
  if (problem.slab_geometry()) {
    // solprop's hybrid planar kind: columns (p, k_y), nodes (x, y), a scalar state,
    // whole y rows per node chunk and no embedded coarse rule (solprop's reference
    // scores no quadrature alarm on this kind).
    if (problem.spatial.n_x < 1 || problem.spatial.n_y < 1 ||
        checked_product(problem.spatial.n_p, problem.spatial.n_y, "planar columns") !=
            problem.dims.n_modes ||
        checked_product(problem.spatial.n_x, problem.spatial.n_y, "planar nodes") !=
            problem.dims.n_nodes ||
        problem.dims.n_pol_transform != 1 || problem.dims.n_pol_state != 1 ||
        problem.dims.node_chunk % problem.spatial.n_x != 0 ||
        problem.linear.n_phi_terms != 1 || problem.linear.n_prefactor_terms != 1 ||
        !problem.transform.projection_coarse_matrix.empty())
      throw std::invalid_argument(
          "the hybrid planar kind requires matching axes, a scalar state, whole y "
          "rows per node chunk and scalar separable data");
    require_extent(
        problem.spatial.kappa_sq.size(),
        checked_product(problem.spatial.n_p, problem.dims.n_omega, "planar wall terms"),
        "spatial_kappa_sq");
    for (const auto value : problem.spatial.kappa_sq)
      if (!std::isfinite(value.real()) || !std::isfinite(value.imag()))
        throw std::invalid_argument("spatial_kappa_sq must be finite");
  } else if (!problem.spatial.kappa_sq.empty()) {
    throw std::invalid_argument("spatial_kappa_sq belongs to the hybrid planar kind");
  }
  // n_y == 1 is solprop's line uniform in y (grid.LineGrid): one y row carrying
  // k_y = 0, transformed by the same two-axis plan with a unit extent.
  // A crystal problem's transverse grid (the plane wave's one column included) and its
  // empty separable data are require_crystal's.
  if (problem.free_geometry() && !problem.crystal.enabled &&
      (problem.spatial.n_x < 2 || problem.spatial.n_y < 1 ||
       checked_product(problem.spatial.n_x, problem.spatial.n_y, "Cartesian shape") !=
           problem.dims.n_modes ||
       problem.dims.n_nodes != problem.dims.n_modes ||
       problem.dims.n_pol_transform != 1 || problem.linear.n_phi_terms != 1 ||
       problem.linear.n_prefactor_terms != 1))
    throw std::invalid_argument(
        "Cartesian geometry requires matching axes and scalar separable data");
  // A transverse grid carries the separable coefficients, but a crystal problem's,
  // which has the grid without the operator (require_crystal).
  if (problem.has_transverse_grid() && !problem.crystal.enabled) {
    if (!std::isfinite(problem.spatial.evanescent_rate) ||
        problem.spatial.evanescent_rate <= 0)
      throw std::invalid_argument(
          "Cartesian evanescent rate must be finite and positive");
    const auto& spatial = problem.spatial;
    const auto bins = problem.dims.n_omega;
    const auto modes = problem.dims.n_modes;
    for (const auto& [size, extent, name] :
         {std::tuple{spatial.k_squared.size(), bins, "spatial_k_squared"},
          std::tuple{spatial.k_squared_low.size(), bins, "spatial_k_squared_low"},
          std::tuple{spatial.numerator.size(), bins, "spatial_numerator"},
          std::tuple{spatial.clamped.size(), bins, "spatial_clamped"},
          std::tuple{spatial.frame.size(), bins, "spatial_frame"},
          std::tuple{spatial.spectral_rate.size(), bins, "spatial_spectral_rate"},
          std::tuple{spatial.user_rate.size(), bins, "spatial_user_rate"},
          std::tuple{spatial.aperture_edge.size(), bins, "spatial_aperture_edge"},
          std::tuple{spatial.kperp_sq.size(), modes, "spatial_kperp_sq"},
          std::tuple{spatial.kperp_sq_low.size(), modes, "spatial_kperp_sq_low"},
          std::tuple{spatial.absorber_rate.size(), modes, "spatial_absorber_rate"},
          std::tuple{spatial.kperp_rate.size(), modes, "spatial_kperp_rate"}})
      require_extent(size, extent, name);
    for (const auto& [values, message] :
         {std::pair{&spatial.k_squared, "spatial_k_squared must be finite"},
          std::pair{&spatial.k_squared_low, "spatial_k_squared_low must be finite"},
          std::pair{&spatial.numerator, "spatial_numerator must be finite"},
          std::pair{&spatial.clamped, "spatial_clamped must be finite"}})
      for (const auto value : *values)
        if (!std::isfinite(value.real()) || !std::isfinite(value.imag()))
          throw std::invalid_argument(message);
    // Each real array: finite, and when `nonnegative` not below zero.
    const auto require_real = [](const std::vector<double>& values,
                                 const bool nonnegative, const char* message) {
      for (const auto value : values)
        if (!std::isfinite(value) || (nonnegative && value < 0))
          throw std::invalid_argument(message);
    };
    require_real(spatial.frame, false, "spatial_frame is invalid");
    require_real(spatial.spectral_rate, true, "spatial_spectral_rate is invalid");
    for (std::size_t bin = 0; bin < problem.dims.n_omega; ++bin)
      if (const double value = problem.spatial.user_rate[bin];
          !std::isfinite(value) || value < 0 ||
          value > problem.spatial.spectral_rate[bin])
        throw std::invalid_argument("spatial_user_rate is invalid");
    require_real(spatial.kperp_sq, true, "spatial_kperp_sq is invalid");
    require_real(spatial.kperp_sq_low, false, "spatial_kperp_sq_low must be finite");
    require_real(spatial.absorber_rate, true, "spatial_absorber_rate is invalid");
    require_real(spatial.kperp_rate, true, "spatial_kperp_rate is invalid");
    require_real(spatial.aperture_edge, true, "spatial_aperture_edge is invalid");
    if (problem.free_geometry()) {
      // solprop SEP 23: the stored transverse axes the far-field statistics read.
      require_extent(problem.spatial.k_x.size(), problem.spatial.n_x, "spatial_k_x");
      require_extent(problem.spatial.k_y.size(), problem.spatial.n_y, "spatial_k_y");
      require_real(spatial.k_x, false, "spatial_k_x must be finite");
      require_real(spatial.k_y, false, "spatial_k_y must be finite");
    }
  } else if (!problem.has_transverse_grid() &&
             (problem.spatial.n_y != 0 || problem.spatial.n_p != 0)) {
    throw std::invalid_argument("Cartesian axes must be supplied together");
  }
  if (!problem.free_geometry() &&
      (!problem.spatial.k_x.empty() || !problem.spatial.k_y.empty() ||
       problem.spatial.far_field_slots != 0 || problem.spatial.far_field_exact != 0 ||
       problem.spatial.far_field_launch))
    throw std::invalid_argument("the far-field statistics belong to free space");
}

// The grid's windows, the transforms, the linear operator, the tableau and the
// absorbers.
void require_operator(const Problem& problem, const Extents& extents) {
  const auto field = extents.field;
  const auto transform = extents.transform;
  require_extent(problem.grid.time_window.size(), problem.dims.n_to, "time_window");
  if (problem.plasma.enabled && !problem.plasma.envelope) {
    require_extent(problem.grid.time_window_derivative.size(), problem.dims.n_to,
                   "time_window_derivative");
    require_extent(problem.grid.omega.size(), problem.dims.n_omega,
                   "held current omega");
    for (const auto value : problem.grid.time_window_derivative)
      if (!std::isfinite(value))
        throw std::invalid_argument("time_window_derivative is not finite");
    for (std::size_t index = 0; index < problem.dims.n_omega; ++index)
      if (problem.grid.active_mask[index] != 0 &&
          (!(problem.grid.omega[index] > 0.0) ||
           !std::isfinite(problem.grid.omega[index])))
        throw std::invalid_argument(
            "held plasma current requires positive active omega");
  }
  require_extent(problem.grid.carrier.size(), problem.dims.n_to, "carrier");
  require_extent(problem.transform.synthesis_matrix.size(), transform,
                 "synthesis_matrix");
  require_extent(problem.transform.projection_matrix.size(), transform,
                 "projection_matrix");
  if (!problem.transform.projection_coarse_matrix.empty())
    require_extent(problem.transform.projection_coarse_matrix.size(), transform,
                   "projection_coarse_matrix");
  // A z table's terms are slots its evaluation fills, so nothing crosses for them.
  if ((problem.linear.phi_table || problem.linear.prefactor_table) &&
      problem.has_transverse_grid())
    throw std::invalid_argument("a separable operator takes no z table");
  require_extent(problem.linear.phi_terms.size(),
                 problem.has_transverse_grid() || problem.linear.phi_table
                     ? 0
                     : checked_product(problem.linear.n_phi_terms, field, "phi_terms"),
                 "phi_terms");
  require_extent(
      problem.linear.prefactor_terms.size(),
      problem.has_transverse_grid() || problem.linear.prefactor_table
          ? 0
          : checked_product(problem.linear.n_prefactor_terms, field, "prefactor_terms"),
      "prefactor_terms");
  require_extent(
      problem.stepper.tableau_matrix.size(),
      checked_product(problem.stepper.n_stages, problem.stepper.n_stages, "tableau"),
      "tableau_matrix");
  require_extent(problem.stepper.tableau_nodes.size(), problem.stepper.n_stages,
                 "tableau_nodes");
  require_extent(problem.stepper.solution_weights.size(), problem.stepper.n_stages,
                 "solution_weights");
  require_extent(problem.stepper.error_weights.size(), problem.stepper.n_stages,
                 "error_weights");
  if (problem.absorber.in_stage)
    require_extent(problem.absorber.fine.size(), problem.dims.n_to, "absorber_fine");
  if (!problem.spatial.absorber_matrix.empty()) {
    require_extent(
        problem.spatial.absorber_matrix.size(),
        checked_product(problem.dims.n_modes, problem.dims.n_modes, "spatial absorber"),
        "spatial_absorber_matrix");
    if (!problem.absorber.in_stage || problem.dims.n_pol_transform != 1 ||
        problem.dims.n_nodes != problem.dims.n_modes)
      throw std::invalid_argument("spatial absorber requires scalar radial geometry");
  }
  if (problem.absorber.split_step)
    require_extent(problem.absorber.coarse.size(), problem.dims.n_t, "absorber_coarse");
  const std::size_t fine_size = problem.dims.family == FieldFamily::field_real
                                    ? problem.dims.n_to / 2 + 1
                                    : problem.dims.n_to;
  if (problem.plasma.envelope && problem.dims.family != FieldFamily::envelope)
    throw std::invalid_argument("envelope plasma requires an envelope field family");
  std::vector<bool> seen(fine_size, false);
  for (const auto index : problem.grid.crop_index) {
    if (index >= fine_size)
      throw std::invalid_argument("crop_index lies outside the fine spectrum");
    if (seen[index])
      throw std::invalid_argument("crop_index contains a duplicate fine-spectrum bin");
    seen[index] = true;
  }
}

// The plasma channels' and the Raman components' tables.
void require_components(const Problem& problem) {
  if (problem.plasma.enabled && problem.plasma.n_channels == 0)
    throw std::invalid_argument("plasma requires at least one channel");
  if (problem.plasma.n_channels > 1 || problem.plasma.envelope) {
    if (!problem.plasma.enabled)
      throw std::invalid_argument("channels require plasma");
    require_extent(problem.plasma.channel_parameters.size(),
                   checked_product(problem.plasma.n_channels, 9, "channel parameters"),
                   "channel_parameters");
    if (!std::ranges::all_of(problem.plasma.channel_parameters,
                             [](double value) { return std::isfinite(value); }) ||
        !std::ranges::all_of(problem.plasma.channel_coefficients,
                             [](double value) { return std::isfinite(value); }))
      throw std::invalid_argument("channel parameters and coefficients must be finite");
    std::size_t expected_offset = 0;
    // Each interval holds four coefficients.
    const std::size_t total_intervals = problem.plasma.channel_coefficients.size() / 4;
    for (std::size_t channel = 0; channel < problem.plasma.n_channels; ++channel) {
      const double* row = problem.plasma.channel_parameters.data() + 9 * channel;
      if (!(row[1] > 0.0 && row[2] > 0.0 && row[3] > row[2] && row[4] >= 0.0 &&
            row[5] >= 1.0 && row[5] == std::floor(row[5]) &&
            row[6] == static_cast<double>(expected_offset) && row[7] > 0.0 &&
            row[8] > 0.0) ||
          row[5] > static_cast<double>(total_intervals))
        throw std::invalid_argument(
            "channel constants and coefficient ranges must be positive and consistent");
      expected_offset = checked_sum(
          expected_offset,
          checked_product(4, static_cast<std::size_t>(row[5]), "channel table"),
          "channel table offsets");
    }
    require_extent(problem.plasma.channel_coefficients.size(), expected_offset,
                   "channel_coefficients");
  }
  if (problem.raman.enabled && problem.raman.n_components == 0)
    throw std::invalid_argument("Raman requires at least one component");
  if (problem.raman.n_components > 1) {
    if (!problem.raman.enabled)
      throw std::invalid_argument("Raman components require Raman");
    require_extent(problem.raman.row_component.size(), problem.raman.n_terms,
                   "raman_row_component");
    require_extent(problem.raman.component_fraction.size(), problem.raman.n_components,
                   "raman_component_fraction");
    for (double value : problem.raman.row_component)
      if (!std::isfinite(value) || value < 0.0 ||
          value >= static_cast<double>(problem.raman.n_components) ||
          value != std::floor(value))
        throw std::invalid_argument("Raman row component index is invalid");
    for (double value : problem.raman.component_fraction)
      if (!std::isfinite(value) || value <= 0.0)
        throw std::invalid_argument(
            "Raman component fractions must be finite and positive");
  }
}

// The plasma column: its constants, integration rule and envelope currents.
void require_plasma(const Problem& problem) {
  if (problem.plasma.enabled) {
    if (!(problem.grid.dt_fine > 0.0) || !(problem.plasma.d_log_field > 0.0) ||
        !(problem.plasma.field_min > 0.0) ||
        !(problem.plasma.field_max > problem.plasma.field_min) ||
        !(problem.plasma.charge_mass_ratio > 0.0) ||
        !(problem.plasma.ionisation_potential > 0.0) ||
        problem.plasma.rate_intervals == 0)
      throw std::invalid_argument("plasma constants must be positive and consistent");
    require_extent(
        problem.plasma.rate_coefficients.size(),
        checked_product(4, problem.plasma.rate_intervals, "rate coefficients"),
        "rate_coefficients");
  }
  // solprop SEP 18's running-integral rule. Translation certified the taps; only their
  // extent, finiteness, the trapezoid's identity tap and the route are checked here.
  if (problem.plasma.taps.empty() || problem.plasma.taps.size() > plasma_max_taps ||
      !std::ranges::all_of(problem.plasma.taps,
                           [](double value) { return std::isfinite(value); }))
    throw std::invalid_argument("plasma_taps must hold one to nine finite taps");
  if (!problem.plasma.band &&
      (problem.plasma.taps.size() != 1 || problem.plasma.taps[0] != 1.0))
    throw std::invalid_argument("the trapezoid rule is the one identity tap");
  if (problem.plasma.band) {
    if (!problem.plasma.enabled || problem.plasma.envelope ||
        problem.dims.family == FieldFamily::envelope)
      throw std::invalid_argument(
          "the band integration rule needs a field-grid plasma column");
    if (problem.dims.n_to <= problem.plasma.half_width())
      throw std::invalid_argument(
          "the band integration rule's filter needs more than K samples");
  }
  if (problem.plasma.envelope) {
    if (!problem.plasma.enabled || problem.dims.family != FieldFamily::envelope ||
        problem.kerr.harmonic_factor != 0.0 || problem.raman.thg ||
        problem.plasma.stash)
      throw std::invalid_argument("envelope plasma requires separate envelope currents "
                                  "without THG or field stashing");
    const auto rule_size = checked_product(problem.plasma.n_channels,
                                           std::size_t{4} * 512, "envelope rules");
    require_extent(problem.plasma.envelope_rule_nodes.size(), rule_size,
                   "envelope_rule_nodes");
    require_extent(problem.plasma.envelope_rule_weights.size(), rule_size,
                   "envelope_rule_weights");
    for (std::size_t channel = 0; channel < problem.plasma.n_channels; ++channel)
      for (std::size_t level = 0; level < 4; ++level) {
        const auto order = std::size_t{64} << level;
        double sum = 0.0;
        double previous = -1.0;
        for (std::size_t index = 0; index < 512; ++index) {
          const auto offset = (channel * 4 + level) * 512 + index;
          const auto node = problem.plasma.envelope_rule_nodes[offset];
          const auto weight = problem.plasma.envelope_rule_weights[offset];
          if (!std::isfinite(node) || !std::isfinite(weight) ||
              (index < order ? !(node > previous && node < 1.0 && weight > 0.0)
                             : node != 0.0 || weight != 0.0))
            throw std::invalid_argument(
                "envelope quadrature nodes or weights are invalid");
          if (index < order) {
            previous = node;
            sum += weight;
          }
        }
        if (std::abs(sum - 2.0) >
            8 * static_cast<double>(order) * std::numeric_limits<double>::epsilon())
          throw std::invalid_argument(
              "envelope quadrature weights must integrate a constant");
      }
    require_extent(problem.plasma.envelope_drude_factor.size(), problem.dims.n_omega,
                   "envelope_drude_factor");
    require_extent(problem.plasma.envelope_loss_factor.size(), problem.dims.n_omega,
                   "envelope_loss_factor");
    for (std::size_t index = 0; index < problem.dims.n_omega; ++index) {
      const auto drude = problem.plasma.envelope_drude_factor[index];
      const auto loss = problem.plasma.envelope_loss_factor[index];
      const bool active =
          problem.grid.active_mask[index] != 0 && problem.grid.omega[index] > 0.0;
      if (!std::isfinite(drude) || !std::isfinite(loss.real()) ||
          !std::isfinite(loss.imag()) || loss.real() != 0.0 ||
          (active ? !(drude < 0.0 && loss.imag() < 0.0)
                  : drude != 0.0 || loss.imag() != 0.0))
        throw std::invalid_argument("envelope current factors require negative active "
                                    "factors and zero inactive bins");
    }
  }
}

// The Raman response's terms and kernel.
void require_raman(const Problem& problem, const std::size_t effective_node_pol) {
  if (problem.raman.enabled) {
    if (effective_node_pol != 1 && !problem.raman.tensor_capable)
      throw std::invalid_argument(
          "vector Raman requires tensor-capable terms; found scalar_only");
    if (problem.raman.n_terms == 0)
      throw std::invalid_argument("a Raman problem must contain at least one term");
    require_extent(problem.raman.tensor_weights.size(),
                   checked_product(problem.raman.n_terms, 2, "Raman tensor weights"),
                   "raman_tensor_weights");
    for (std::size_t term = 0; term < problem.raman.n_terms; ++term) {
      const double trace = problem.raman.tensor_weights[2 * term];
      const double traceless = problem.raman.tensor_weights[2 * term + 1];
      if (!((trace == 1.0 && traceless == 0.0) || (trace == 0.25 && traceless == 0.75)))
        throw std::invalid_argument(
            "Raman tensor weights must be isotropic or rank two");
    }
    const auto doubled = checked_product(2, problem.dims.n_to, "Raman doubled grid");
    const auto raman_rows = checked_product(problem.dims.node_chunk,
                                            problem.raman_drives(), "Raman drive rows");
    require_allocation(checked_product(raman_rows, doubled, "Raman drive"),
                       sizeof(double), "Raman drive bytes");
    require_extent(problem.raman.undamped.size(),
                   checked_product(problem.raman.n_terms, doubled, "raman_undamped"),
                   "raman_undamped");
    if (!(problem.raman.fraction > 0.0) || !std::isfinite(problem.raman.fraction) ||
        !(problem.grid.dt_fine > 0.0) || !std::isfinite(problem.grid.dt_fine) ||
        !(problem.raman.epsilon0 > 0.0) || !std::isfinite(problem.raman.epsilon0))
      throw std::invalid_argument(
          "Raman fraction, dt_fine and epsilon0 must be positive and finite");
    if (!std::ranges::all_of(problem.raman.undamped,
                             [](const double value) { return std::isfinite(value); }))
      throw std::invalid_argument("raman_undamped must contain only finite values");
  } else if (problem.raman.thg || problem.raman.n_terms != 0 ||
             !problem.raman.undamped.empty() || !problem.raman.tensor_weights.empty() ||
             problem.raman.tensor_capable) {
    throw std::invalid_argument("Raman data were supplied while Raman is disabled");
  }
}

// solprop SEP 57's transverse index profile: one of its two lowered forms on a radial,
// Cartesian or line grid, its per-bin wavenumber and columns, a radial grid's inverse
// projection, and its remainder's own in-stage flag; nothing of it on any other route.
void require_profile(const Problem& problem) {
  const auto& profile = problem.profile;
  if (!profile.enabled) {
    if (profile.remainder_in_stage || !profile.coordinates.empty() ||
        !profile.shape.empty() || !profile.gradient.empty() ||
        !profile.wavenumber.empty() || !profile.kperp_sq.empty() ||
        !profile.projection_inverse.empty())
      throw std::invalid_argument(
          "transverse index profile data were supplied while the profile is disabled");
    return;
  }
  const bool radial = !problem.has_transverse_grid() &&
                      !problem.spatial.spectral_weights.empty() &&
                      problem.dims.n_modes == problem.dims.n_nodes;
  if (!(radial || problem.free_geometry()) || problem.general.enabled ||
      problem.flow.enabled || problem.dims.n_pol_transform != 1)
    throw std::invalid_argument(
        "a transverse index profile runs on a radial, Cartesian "
        "or line grid with a scalar transform only");
  if (!profile.remainder_in_stage)
    throw std::invalid_argument(
        "a transverse index profile carries its remainder in the stages");
  const auto nodes = problem.dims.n_nodes;
  require_extent(profile.wavenumber.size(), problem.dims.n_omega, "profile wavenumber");
  require_extent(profile.kperp_sq.size(), problem.dims.n_modes, "profile kperp_sq");
  require_extent(profile.coordinates.size(), checked_product(nodes, 2, "coordinates"),
                 "profile coordinates");
  if (profile.power_law) {
    if (!profile.shape.empty() || !profile.gradient.empty())
      throw std::invalid_argument(
          "a power-law profile carries its shape as parameters, not arrays");
    if (!(profile.radius > 0.0) || !std::isfinite(profile.radius) ||
        !(profile.exponent >= 2.0) || !std::isfinite(profile.exponent) ||
        !(profile.contrast >= 0.0 && profile.contrast <= 0.01) ||
        !std::isfinite(profile.centre_x) || !std::isfinite(profile.centre_y))
      throw std::invalid_argument("a power-law profile needs a positive radius, an "
                                  "exponent of at least 2 and a contrast in [0, 0.01]");
  } else {
    require_extent(profile.shape.size(), nodes, "profile shape");
    require_extent(profile.gradient.size(), checked_product(nodes, 2, "gradient"),
                   "profile gradient");
    if (!std::ranges::all_of(
            profile.shape, [](double value) { return value >= 0.0 && value <= 0.01; }))
      throw std::invalid_argument(
          "a separable profile's Delta f lies in [0, 0.01] at every node");
  }
  if (!std::ranges::all_of(profile.gradient,
                           [](double value) { return std::isfinite(value); }) ||
      !std::ranges::all_of(profile.coordinates,
                           [](double value) { return std::isfinite(value); }) ||
      !std::ranges::all_of(profile.kperp_sq,
                           [](double value) { return value >= 0.0; }) ||
      !std::ranges::all_of(profile.wavenumber, [](const Complex& value) {
        return std::isfinite(value.real()) && std::isfinite(value.imag());
      }))
    throw std::invalid_argument("a transverse index profile's arrays must be finite");
  if (!(profile.aperture > 0.0) || !std::isfinite(profile.aperture) ||
      !(profile.window_multiple > 0.0) || !(profile.window_rolloff > 0.0) ||
      !(profile.window_rolloff <= 1.0))
    throw std::invalid_argument(
        "a transverse index profile's aperture and window must be positive");
  if (radial)
    require_extent(profile.projection_inverse.size(),
                   checked_product(nodes, problem.dims.n_modes, "inverse projection"),
                   "profile projection_inverse");
  else if (!profile.projection_inverse.empty())
    throw std::invalid_argument(
        "only a radial profile carries the inverse of its projection");
}

// A number as a refusal names it, to seventeen significant digits; an infinity or a
// NaN by name, as `inf`, `-inf` or `nan`, which `%.17g` spells differently from one C
// library to another (and gives a NaN's sign).
std::string shown(const double value) {
  if (std::isnan(value))
    return "nan";
  if (std::isinf(value))
    return value > 0.0 ? "inf" : "-inf";
  std::array<char, 32> buffer{};
  std::snprintf(buffer.data(), buffer.size(), "%.17g", value);
  return buffer.data();
}

std::string shown(const Complex& value) {
  return concat("(", shown(value.real()), ", ", shown(value.imag()), ")");
}

// Refuse a feature the native crystal route does not run, naming the field that holds
// it and the value found there.
[[noreturn]] void refuse_feature(const char* feature, const std::string& field,
                                 const std::string& value) {
  refuse("the native crystal route does not run ", feature, " (", field, " = ", value,
         ")");
}

// The index of `values`' first entry that is not finite, or their size.
template <class Value> std::size_t first_nonfinite(const std::vector<Value>& values) {
  for (std::size_t index = 0; index < values.size(); ++index) {
    if constexpr (std::is_same_v<Value, Complex>) {
      if (!std::isfinite(values[index].real()) || !std::isfinite(values[index].imag()))
        return index;
    } else if (!std::isfinite(values[index])) {
      return index;
    }
  }
  return values.size();
}

// What a crystal problem is not: each feature the native crystal route does not run,
// one condition per field, by the field and its value. An allow-list: anything the
// crystal stage does not read is refused here, before the checks of the other routes,
// which would read it as theirs. The absorber group is require_crystal's, at its end.
void require_crystal_features(const Problem& problem) {
  if (problem.dims.family != FieldFamily::field_real)
    refuse_feature(problem.dims.family == FieldFamily::envelope
                       ? "an envelope grid (SEP 8 section 11)"
                       : "an analytic-signal field family",
                   "dims.family",
                   problem.dims.family == FieldFamily::envelope ? "envelope"
                                                                : "field_analytic");
  for (const auto& [set, feature, field] :
       {std::tuple{problem.kerr.nonlinear,
                   "the Kerr response of the modal routes; its own Kerr term is chi3",
                   "kerr.nonlinear"},
        std::tuple{problem.kerr.take_real, "the Kerr response of the modal routes",
                   "kerr.take_real"},
        std::tuple{problem.plasma.enabled, "a plasma response", "plasma.enabled"},
        std::tuple{problem.plasma.envelope, "a plasma response", "plasma.envelope"},
        std::tuple{problem.plasma.stash, "a plasma response", "plasma.stash"},
        std::tuple{problem.plasma.band, "a plasma response", "plasma.band"},
        std::tuple{problem.raman.enabled, "a Raman response", "raman.enabled"},
        std::tuple{problem.raman.thg, "a Raman response", "raman.thg"},
        std::tuple{problem.raman.tensor_capable, "a Raman response",
                   "raman.tensor_capable"},
        std::tuple{problem.dispersive.enabled, "a dispersive response",
                   "dispersive.enabled"},
        std::tuple{problem.general.enabled, "the general modal route",
                   "general.enabled"},
        std::tuple{problem.flow.enabled, "a coupled flow", "flow.enabled"},
        std::tuple{problem.profile.enabled, "a transverse index profile",
                   "profile.enabled"},
        std::tuple{problem.profile.remainder_in_stage, "a transverse index profile",
                   "profile.remainder_in_stage"},
        std::tuple{problem.flux.closure, "the magnetic flux closure", "flux.closure"},
        std::tuple{problem.flux.table, "a non-separable plane measure", "flux.table"},
        std::tuple{problem.stepper.modified_noise, "modified noise",
                   "stepper.modified_noise"},
        std::tuple{problem.stepper.weighted_controller, "the weighted error controller",
                   "stepper.weighted_controller"},
        std::tuple{problem.stepper.low_storage, "the low-storage march",
                   "stepper.low_storage"},
        std::tuple{problem.stepper.low_storage_tiled_input, "the low-storage march",
                   "stepper.low_storage_tiled_input"}})
    if (set)
      refuse_feature(feature, field, "true");
  for (const auto& [value, field] :
       {std::pair{problem.kerr.coefficient, "kerr.coefficient"},
        std::pair{problem.kerr.self_factor, "kerr.self_factor"},
        std::pair{problem.kerr.conjugate_factor, "kerr.conjugate_factor"},
        std::pair{problem.kerr.harmonic_factor, "kerr.harmonic_factor"}})
    if (value != 0.0)
      refuse_feature("the Kerr response of the modal routes", field, shown(value));
  if (problem.stepper.low_storage_flows != 0)
    refuse_feature("the low-storage march", "stepper.low_storage_flows",
                   std::to_string(problem.stepper.low_storage_flows));
  for (const auto& [size, feature, field] :
       {std::tuple{problem.flux.k_squared.size(), "a non-separable plane measure",
                   "flux.k_squared"},
        std::tuple{problem.flux.k_squared_low.size(), "a non-separable plane measure",
                   "flux.k_squared_low"},
        std::tuple{problem.flux.kperp_sq.size(), "a non-separable plane measure",
                   "flux.kperp_sq"},
        std::tuple{problem.flux.kperp_sq_low.size(), "a non-separable plane measure",
                   "flux.kperp_sq_low"},
        std::tuple{problem.grid.power_weight.size(), "a modal power weight",
                   "grid.power_weight"},
        std::tuple{problem.grid.time_window_derivative.size(),
                   "a plasma column's window derivative",
                   "grid.time_window_derivative"},
        // The disabled plasma and Raman groups' arrays, which their own checks read
        // only when the group is enabled.
        std::tuple{problem.plasma.envelope_rule_nodes.size(), "a plasma response",
                   "plasma.envelope_rule_nodes"},
        std::tuple{problem.plasma.envelope_rule_weights.size(), "a plasma response",
                   "plasma.envelope_rule_weights"},
        std::tuple{problem.plasma.envelope_drude_factor.size(), "a plasma response",
                   "plasma.envelope_drude_factor"},
        std::tuple{problem.plasma.envelope_loss_factor.size(), "a plasma response",
                   "plasma.envelope_loss_factor"},
        std::tuple{problem.plasma.rate_coefficients.size(), "a plasma response",
                   "plasma.rate_coefficients"},
        std::tuple{problem.plasma.channel_parameters.size(), "a plasma response",
                   "plasma.channel_parameters"},
        std::tuple{problem.plasma.channel_coefficients.size(), "a plasma response",
                   "plasma.channel_coefficients"},
        std::tuple{problem.raman.undamped.size(), "a Raman response", "raman.undamped"},
        std::tuple{problem.raman.tensor_weights.size(), "a Raman response",
                   "raman.tensor_weights"},
        std::tuple{problem.raman.row_component.size(), "a Raman response",
                   "raman.row_component"},
        std::tuple{problem.raman.component_fraction.size(), "a Raman response",
                   "raman.component_fraction"}})
    if (size != 0)
      refuse_feature(feature, concat(field, " size"), std::to_string(size));
  // The march elides its stage register on free space's low-storage march alone.
  if (!problem.stepper.low_storage_stage_register)
    refuse_feature("the low-storage march's elided stage register",
                   "stepper.low_storage_stage_register", "false");
}

// A crystal array at its extent, the layout named.
void require_crystal_extent(const std::size_t size, const std::size_t expected,
                            const char* field, const char* layout) {
  if (size != expected)
    refuse(field, " holds ", size, " values, not ", expected, " ", layout);
}

// A disabled crystal group is empty: each field by name.
void require_crystal_empty(const Problem::Crystal& crystal) {
  if (crystal.epsilon0 != 0.0)
    refuse("crystal data were supplied while the crystal route is disabled: "
           "crystal.epsilon0 = ",
           shown(crystal.epsilon0));
  if (crystal.chi3 != 0.0)
    refuse("crystal data were supplied while the crystal route is disabled: "
           "crystal.chi3 = ",
           shown(crystal.chi3));
  for (const auto& [size, field] :
       {std::pair{crystal.field_map.size(), "crystal.field_map"},
        std::pair{crystal.phi.size(), "crystal.phi"},
        std::pair{crystal.prefactor.size(), "crystal.prefactor"},
        std::pair{crystal.admitted.size(), "crystal.admitted"},
        std::pair{crystal.d_lab.size(), "crystal.d_lab"},
        std::pair{crystal.column_weight.size(), "crystal.column_weight"},
        std::pair{crystal.node_rate.size(), "crystal.node_rate"},
        std::pair{crystal.q.size(), "crystal.q"},
        std::pair{crystal.product_box.size(), "crystal.product_box"},
        std::pair{crystal.spectral_rate.size(), "crystal.spectral_rate"},
        std::pair{crystal.transverse_rate.size(), "crystal.transverse_rate"},
        std::pair{crystal.on_axis.size(), "crystal.on_axis"}})
    if (size != 0)
      refuse("crystal data were supplied while the crystal route is disabled: ", field,
             " holds ", size, " values");
  if (crystal.temporal_in_stage)
    refuse("crystal data were supplied while the crystal route is disabled: "
           "crystal.temporal_in_stage = true");
  for (const auto& [value, field] :
       {std::pair{crystal.evanescent_rate, "crystal.evanescent_rate"},
        std::pair{crystal.beta1, "crystal.beta1"},
        std::pair{crystal.inverse_mu0, "crystal.inverse_mu0"},
        std::pair{crystal.impedance, "crystal.impedance"}})
    if (value != 0.0)
      refuse("crystal data were supplied while the crystal route is disabled: ", field,
             " = ", shown(value));
}

// The index of the first entry of `values` that is not zero, or their size.
std::size_t first_nonzero(const std::vector<double>& values) {
  std::size_t index = 0;
  while (index < values.size() && values[index] == 0.0)
    ++index;
  return index;
}

const char* shown(const bool value) { return value ? "true" : "false"; }

// The crystal route's absorbers (SEP 8 section 6.5): the node collar's power rate per
// node (`crystal.node_rate`), acting inside each stage, and the temporal absorber's
// power rate on the fine samples inside each stage (`crystal.temporal_in_stage`,
// `absorber.fine`) or on the coarse samples as a split step after each accepted step
// (`absorber.split_step`, `absorber.coarse`). Every rate finite and not negative, the
// plane wave without a collar, and the group consistent as solprop lowers it: the
// in-stage flag set exactly when a collar or an in-stage temporal rate acts there, the
// fine rate (n_to) zero unless it is the temporal one, the coarse rate (n_t) beside a
// temporal absorber under either scheme. Each "needs" refusal names the fields that
// disagree.
void require_crystal_absorbers(const Problem& problem) {
  const auto& crystal = problem.crystal;
  const auto& absorber = problem.absorber;
  const auto& dims = problem.dims;
  for (const auto& [values, field] :
       {std::pair{&crystal.node_rate, "crystal.node_rate"},
        std::pair{&absorber.fine, "absorber.fine"},
        std::pair{&absorber.coarse, "absorber.coarse"}})
    for (std::size_t index = 0; index < values->size(); ++index)
      if (const double rate = (*values)[index]; !(rate >= 0.0) || !std::isfinite(rate))
        refuse(field, " must be finite and not negative: ", field, "[", index,
               "] = ", shown(rate));
  const auto collar = first_nonzero(crystal.node_rate);
  const bool collared = collar != crystal.node_rate.size();
  // The plane wave's one node has no transverse extent for a collar to act on.
  if (collared && problem.spatial.n_x == 1 && problem.spatial.n_y == 1)
    refuse("the plane wave has no node collar: crystal.node_rate[", collar,
           "] = ", shown(crystal.node_rate[collar]));
  if (crystal.temporal_in_stage && absorber.split_step)
    refuse("crystal.temporal_in_stage needs absorber.split_step to be false: the "
           "temporal absorber acts inside each stage or as a split step, not both");
  if (crystal.temporal_in_stage &&
      (!absorber.in_stage || absorber.fine.size() != dims.n_to))
    refuse("crystal.temporal_in_stage needs absorber.in_stage and an absorber.fine of "
           "n_to = ",
           dims.n_to, " entries: absorber.in_stage = ", shown(absorber.in_stage),
           ", absorber.fine holds ", absorber.fine.size(), " values");
  if (absorber.split_step && absorber.coarse.size() != dims.n_t)
    refuse("absorber.split_step needs an absorber.coarse of n_t = ", dims.n_t,
           " entries: absorber.coarse holds ", absorber.coarse.size(), " values");
  if (collared && !absorber.in_stage)
    refuse("a non-zero crystal.node_rate needs absorber.in_stage: crystal.node_rate[",
           collar, "] = ", shown(crystal.node_rate[collar]),
           ", absorber.in_stage = false");
  if (!absorber.fine.empty() &&
      (absorber.fine.size() != dims.n_to || !absorber.in_stage))
    refuse("a non-empty absorber.fine needs n_to = ", dims.n_to,
           " entries and absorber.in_stage: absorber.fine holds ", absorber.fine.size(),
           " values, absorber.in_stage = ", shown(absorber.in_stage));
  if (!absorber.coarse.empty() && (absorber.coarse.size() != dims.n_t ||
                                   !(crystal.temporal_in_stage || absorber.split_step)))
    refuse("a non-empty absorber.coarse needs n_t = ", dims.n_t,
           " entries and crystal.temporal_in_stage or absorber.split_step: "
           "absorber.coarse holds ",
           absorber.coarse.size(),
           " values, crystal.temporal_in_stage = ", shown(crystal.temporal_in_stage),
           ", absorber.split_step = ", shown(absorber.split_step));
  if (!crystal.temporal_in_stage)
    if (const auto sample = first_nonzero(absorber.fine);
        sample != absorber.fine.size())
      refuse("a non-zero absorber.fine needs crystal.temporal_in_stage: absorber.fine[",
             sample, "] = ", shown(absorber.fine[sample]));
  if (absorber.in_stage && !crystal.temporal_in_stage && !collared)
    refuse("absorber.in_stage without crystal.temporal_in_stage needs a non-zero "
           "crystal.node_rate: every entry is zero");
}

// The tables the crystal route's statistics read (SEP 8 section 6.5), checked after
// everything the stage reads, so that no earlier refusal moves: each at its extent;
// `q` finite, with no negative zero and, on the plane wave, exactly zero; the two power
// rates and the cap's field rate finite and not negative (a zero of either sign
// admitted, as the node collar's is). `q` is the tables' own, copied: they form it as
// `0.0 - k^(s)`, which leaves +0.0 at a zero column, so a q negated rather than copied
// shows as a negative zero here and is refused (a box test `x_lo <= q_x` does not tell
// -0.0 from +0.0, so no statistic would).
void require_crystal_statistics_tables(const Problem& problem) {
  const auto& crystal = problem.crystal;
  const auto modes = problem.dims.n_modes;
  require_crystal_extent(crystal.q.size(), checked_product(modes, 2, "crystal q"),
                         "crystal.q", "(n_modes, 2)");
  require_crystal_extent(crystal.product_box.size(), modes, "crystal.product_box",
                         "(n_modes)");
  require_crystal_extent(crystal.spectral_rate.size(), problem.dims.n_omega,
                         "crystal.spectral_rate", "(n_omega)");
  require_crystal_extent(crystal.transverse_rate.size(), modes,
                         "crystal.transverse_rate", "(n_modes)");
  if (const auto index = first_nonfinite(crystal.q); index != crystal.q.size())
    refuse("crystal.q must be finite: crystal.q[", index,
           "] = ", shown(crystal.q[index]));
  for (std::size_t index = 0; index < crystal.q.size(); ++index)
    if (const double value = crystal.q[index]; value == 0.0 && std::signbit(value))
      refuse("crystal.q must hold no negative zero (it is the tables' q, copied): "
             "crystal.q[",
             index / 2, ", ", index % 2, "] = ", shown(value));
  // The plane wave's one column is the axial plane wave.
  if (problem.spatial.n_x == 1 && problem.spatial.n_y == 1)
    for (std::size_t axis = 0; axis < 2; ++axis)
      if (crystal.q[axis] != 0.0)
        refuse("the plane wave's one column is at q = 0: crystal.q[0, ", axis,
               "] = ", shown(crystal.q[axis]));
  for (const auto& [values, field] :
       {std::pair{&crystal.spectral_rate, "crystal.spectral_rate"},
        std::pair{&crystal.transverse_rate, "crystal.transverse_rate"}})
    for (std::size_t index = 0; index < values->size(); ++index)
      if (const double rate = (*values)[index]; !(rate >= 0.0) || !std::isfinite(rate))
        refuse(field, " must be finite and not negative: ", field, "[", index,
               "] = ", shown(rate));
  if (const double rate = crystal.evanescent_rate;
      !(rate >= 0.0) || !std::isfinite(rate))
    refuse("crystal.evanescent_rate must be finite and not negative: "
           "crystal.evanescent_rate = ",
           shown(rate));
  // The time-domain and real-space statistics' own: the frame's inverse velocity, the
  // on-axis weights and the two vacuum constants, each copied as solprop forms it.
  if (!std::isfinite(crystal.beta1))
    refuse("crystal.beta1 must be finite: crystal.beta1 = ", shown(crystal.beta1));
  require_crystal_extent(crystal.on_axis.size(), modes, "crystal.on_axis", "(n_modes)");
  for (std::size_t index = 0; index < crystal.on_axis.size(); ++index)
    if (const auto weight = crystal.on_axis[index];
        !std::isfinite(weight.real()) || !std::isfinite(weight.imag()))
      refuse("crystal.on_axis must be finite: crystal.on_axis[", index,
             "] = ", shown(weight));
  for (const auto& [value, field] :
       {std::pair{crystal.inverse_mu0, "crystal.inverse_mu0"},
        std::pair{crystal.impedance, "crystal.impedance"}})
    if (!(value > 0.0) || !std::isfinite(value))
      refuse(field, " must be finite and positive: ", field, " = ", shown(value));
}

// solprop SEP 8's crystal route (`Problem::Crystal`): what the crystal stage reads,
// with nothing beside it that another route's stage would read. A disabled group is
// empty. An enabled one is refused, by its feature, for anything the native crystal
// route does not run (require_crystal_features); then it needs a field grid's two
// branches per column on a transverse grid of n_x n_y columns and as many nodes, the
// plane wave's one included, with no separable operator; one fixed term of each kind
// with no data, no z table and no modal transform; no polarisation taper (SEP 8
// section 6.7) and a field grid's unit carrier; every array at its extent and finite,
// the sample mask inside the active band, the field map exactly zero off it, the
// operator not growing off it, and the prefactor zero off the band; and the absorber
// group consistent (require_crystal_absorbers); last, the statistics' tables
// (require_crystal_statistics_tables). Each refusal names the field that fired and its
// value.
void require_crystal(const Problem& problem) {
  const auto& crystal = problem.crystal;
  if (!crystal.enabled) {
    require_crystal_empty(crystal);
    return;
  }
  require_crystal_features(problem);
  const auto& dims = problem.dims;
  const auto& spatial = problem.spatial;
  if (dims.n_omega == 0)
    refuse("a crystal problem needs frequencies: dims.n_omega = 0");
  if (dims.n_modes == 0)
    refuse("a crystal problem needs columns: dims.n_modes = 0");
  if (dims.n_pol_state != 2)
    refuse("a crystal problem's state holds two branches per column: "
           "dims.n_pol_state = ",
           dims.n_pol_state);
  if (dims.n_pol_transform != 1)
    refuse("a crystal problem has one transform slot: dims.n_pol_transform = ",
           dims.n_pol_transform);
  // The columns and nodes are the transverse grid's.
  if (!problem.has_transverse_grid())
    refuse("a crystal problem's columns are its transverse grid's: spatial.n_x = 0");
  if (spatial.n_y == 0)
    refuse("a crystal problem's columns are its transverse grid's: spatial.n_y = 0");
  if (spatial.n_p != 0)
    refuse("a crystal problem has no slab channels: spatial.n_p = ", spatial.n_p);
  if (const auto columns = checked_product(spatial.n_x, spatial.n_y, "crystal columns");
      columns != dims.n_modes)
    refuse("a crystal problem's columns are its transverse grid's: dims.n_modes = ",
           dims.n_modes, ", not n_x n_y = ", columns);
  if (dims.n_nodes != dims.n_modes)
    refuse("a crystal problem's nodes are its columns: dims.n_nodes = ", dims.n_nodes,
           ", not n_modes = ", dims.n_modes);
  // The grid without the operator: none of the separable or planar data.
  for (const auto& [size, name] :
       {std::pair{spatial.k_squared.size(), "spatial.k_squared"},
        std::pair{spatial.k_squared_low.size(), "spatial.k_squared_low"},
        std::pair{spatial.numerator.size(), "spatial.numerator"},
        std::pair{spatial.clamped.size(), "spatial.clamped"},
        std::pair{spatial.kperp_sq.size(), "spatial.kperp_sq"},
        std::pair{spatial.kperp_sq_low.size(), "spatial.kperp_sq_low"},
        std::pair{spatial.frame.size(), "spatial.frame"},
        std::pair{spatial.spectral_rate.size(), "spatial.spectral_rate"},
        std::pair{spatial.user_rate.size(), "spatial.user_rate"},
        std::pair{spatial.absorber_rate.size(), "spatial.absorber_rate"},
        std::pair{spatial.kperp_rate.size(), "spatial.kperp_rate"},
        std::pair{spatial.aperture_edge.size(), "spatial.aperture_edge"},
        std::pair{spatial.k_x.size(), "spatial.k_x"},
        std::pair{spatial.k_y.size(), "spatial.k_y"},
        std::pair{spatial.kappa_sq.size(), "spatial.kappa_sq"},
        std::pair{spatial.absorber_matrix.size(), "spatial.absorber_matrix"},
        std::pair{spatial.spectral_weights.size(), "spatial.spectral_weights"},
        std::pair{spatial.on_axis.size(), "spatial.on_axis"},
        std::pair{spatial.far_field_slots, "spatial.far_field_slots"},
        std::pair{spatial.far_field_exact, "spatial.far_field_exact"}})
    if (size != 0)
      refuse("a crystal problem carries no separable operator: ", name, " holds ",
             size);
  if (spatial.evanescent_rate != 0.0)
    refuse("a crystal problem carries no separable operator: spatial.evanescent_rate "
           "= ",
           shown(spatial.evanescent_rate));
  if (spatial.far_field_launch)
    refuse("a crystal problem carries no separable operator: "
           "spatial.far_field_launch = true");
  // One fixed term of each kind, its data the crystal's own (crystal.phi and
  // crystal.prefactor), and no modal transform.
  const auto& linear = problem.linear;
  if (linear.n_phi_terms != 1)
    refuse("a crystal problem has one empty fixed operator term: linear.n_phi_terms = ",
           linear.n_phi_terms);
  if (linear.n_prefactor_terms != 1)
    refuse("a crystal problem has one empty fixed prefactor term: "
           "linear.n_prefactor_terms = ",
           linear.n_prefactor_terms);
  if (linear.phi_table)
    refuse("a crystal problem's operator takes no z table: linear.phi_table = true");
  if (linear.prefactor_table)
    refuse("a crystal problem's prefactor takes no z table: linear.prefactor_table = "
           "true");
  if (!linear.phi_terms.empty())
    refuse("a crystal problem's operator is crystal.phi: linear.phi_terms holds ",
           linear.phi_terms.size(), " values");
  if (!linear.prefactor_terms.empty())
    refuse("a crystal problem's prefactor is crystal.prefactor: linear.prefactor_terms "
           "holds ",
           linear.prefactor_terms.size(), " values");
  const auto& transform = problem.transform;
  for (const auto& [size, field] :
       {std::pair{transform.synthesis_matrix.size(), "transform.synthesis_matrix"},
        std::pair{transform.projection_matrix.size(), "transform.projection_matrix"},
        std::pair{transform.projection_coarse_matrix.size(),
                  "transform.projection_coarse_matrix"}})
    if (size != 0)
      refuse("a crystal problem has no modal transform: ", field, " holds ", size,
             " values");
  for (const auto& [value, field] :
       {std::pair{transform.synthesis, "transform.synthesis"},
        std::pair{transform.projection, "transform.projection"}})
    if (value != 0.0)
      refuse("a crystal problem has no modal transform: ", field, " = ", shown(value));
  // Every array at its extent.
  const auto bins = dims.n_omega;
  const auto modes = dims.n_modes;
  const auto field = checked_product(modes, bins, "crystal field");
  require_crystal_extent(problem.grid.active_mask.size(), bins, "grid.active_mask",
                         "(n_omega)");
  require_crystal_extent(problem.grid.omega_window.size(), bins, "grid.omega_window",
                         "(n_omega)");
  require_crystal_extent(problem.grid.time_window.size(), dims.n_to, "grid.time_window",
                         "(n_to)");
  require_crystal_extent(crystal.field_map.size(),
                         checked_product(field, 6, "crystal field map"),
                         "crystal.field_map", "(n_modes, 3, 2, n_omega)");
  require_crystal_extent(crystal.phi.size(), checked_product(field, 2, "crystal phi"),
                         "crystal.phi", "(n_modes, 2, n_omega)");
  require_crystal_extent(crystal.prefactor.size(), bins, "crystal.prefactor",
                         "(n_omega)");
  require_crystal_extent(crystal.admitted.size(), field, "crystal.admitted",
                         "(n_modes, n_omega)");
  require_crystal_extent(crystal.d_lab.size(), 18, "crystal.d_lab", "(3, 6)");
  require_crystal_extent(crystal.column_weight.size(), modes, "crystal.column_weight",
                         "(n_modes)");
  require_crystal_extent(crystal.node_rate.size(), dims.n_nodes, "crystal.node_rate",
                         "(n_nodes)");
  // Finite, and the scalars in range.
  if (!(crystal.epsilon0 > 0.0) || !std::isfinite(crystal.epsilon0))
    refuse("crystal.epsilon0 must be finite and positive: crystal.epsilon0 = ",
           shown(crystal.epsilon0));
  if (!std::isfinite(crystal.chi3))
    refuse("crystal.chi3 must be finite: crystal.chi3 = ", shown(crystal.chi3));
  const auto require_finite = [](const auto& values, const char* name) {
    if (const auto index = first_nonfinite(values); index != values.size())
      refuse(name, " must be finite: ", name, "[", index, "] = ", shown(values[index]));
  };
  require_finite(crystal.field_map, "crystal.field_map");
  require_finite(crystal.phi, "crystal.phi");
  require_finite(crystal.prefactor, "crystal.prefactor");
  require_finite(crystal.d_lab, "crystal.d_lab");
  require_finite(problem.grid.time_window, "grid.time_window");
  for (std::size_t column = 0; column < modes; ++column)
    if (const double weight = crystal.column_weight[column];
        !(weight > 0.0) || !std::isfinite(weight))
      refuse("crystal.column_weight must be finite and positive: "
             "crystal.column_weight[",
             column, "] = ", shown(weight));
  // SEP 8 section 6.7 refuses the polarisation taper; a field grid's carrier is one.
  for (std::size_t bin = 0; bin < bins; ++bin)
    if (problem.grid.omega_window[bin] != 1.0)
      refuse("the crystal route refuses the polarisation taper (SEP 8 section 6.7): "
             "grid.omega_window[",
             bin, "] = ", shown(problem.grid.omega_window[bin]));
  for (std::size_t sample = 0; sample < problem.grid.carrier.size(); ++sample)
    if (problem.grid.carrier[sample] != Complex(1.0, 0.0))
      refuse_feature("an envelope's carrier", concat("grid.carrier[", sample, "]"),
                     shown(problem.grid.carrier[sample]));
  // The sample mask inside the band, the field map exactly zero off the mask and the
  // prefactor zero off the band.
  for (std::size_t bin = 0; bin < bins; ++bin)
    if (problem.grid.active_mask[bin] == 0U && crystal.prefactor[bin] != Complex{})
      refuse("crystal.prefactor must be zero off the active band: crystal.prefactor[",
             bin, "] = ", shown(crystal.prefactor[bin]));
  for (std::size_t column = 0; column < modes; ++column)
    for (std::size_t bin = 0; bin < bins; ++bin) {
      if (crystal.admitted[column * bins + bin] == 0U) {
        for (std::size_t row = 0; row < 6; ++row)
          if (const double value = crystal.field_map[((column * 6) + row) * bins + bin];
              value != 0.0)
            refuse("crystal.field_map must be exactly zero off the sample mask: "
                   "crystal.field_map[",
                   column, ", ", row / 2, ", ", row % 2, ", ", bin,
                   "] = ", shown(value));
      } else if (problem.grid.active_mask[bin] == 0U) {
        refuse("crystal.admitted must lie inside the active band: crystal.admitted[",
               column, ", ", bin, "] = true");
      }
    }
  // Off the mask the stage input multiplies the state's zero by exp(+delta D) and the
  // whole step's propagator by exp(+delta_s D), delta = z1 - z0 > 0 (SEP 8 section
  // 6.4): where Re D > 0 these overflow to inf, and inf times zero is a NaN. The
  // inverse, exp(-delta D), acts on the mask only.
  for (std::size_t column = 0; column < modes; ++column)
    for (std::size_t branch = 0; branch < 2; ++branch)
      for (std::size_t bin = 0; bin < bins; ++bin)
        if (const auto value = crystal.phi[((column * 2) + branch) * bins + bin];
            crystal.admitted[column * bins + bin] == 0U && value.real() > 0.0)
          refuse("crystal.phi must have a real part that is not positive off the "
                 "sample mask: crystal.phi[",
                 column, ", ", branch, ", ", bin, "] = ", shown(value));
  require_crystal_absorbers(problem);
  require_crystal_statistics_tables(problem);
}

} // namespace

void require_general_problem(const Problem& problem) {
  // First: a crystal problem's features are refused as its own, before another
  // route's checks read them as theirs.
  require_crystal(problem);
  require_general_modal(problem);
  require_coupled_flow(problem);
  require_dispersive(problem);
  const auto extents = require_extents(problem);
  require_channel_mask(problem);
  require_spatial(problem);
  require_operator(problem, extents);
  require_components(problem);
  require_plasma(problem);
  require_raman(problem, extents.effective_node_pol);
  require_profile(problem);
}

void GeneralWorkspace::require_trial_scalars(const TrialScalars& scalars) const {
  const auto checked_values = [](const std::vector<double>& values, const char* name,
                                 bool nonnegative, bool fraction) {
    for (double value : values)
      if (!std::isfinite(value) || (nonnegative && value < 0.0) ||
          (fraction && value > 1.0))
        throw std::invalid_argument(std::string(name) + " contains an invalid value");
  };
  if (!scalars.kerr_density.empty())
    require_extent(scalars.kerr_density.size(), problem_.stepper.n_stages,
                   "kerr_density");
  checked_values(scalars.kerr_density, "kerr_density", false, false);
  if (problem_.plasma.enabled &&
      (problem_.plasma.n_channels > 1 || !scalars.plasma_densities.empty() ||
       !scalars.plasma_preionisation.empty())) {
    const auto count = checked_product(
        problem_.stepper.n_stages, problem_.plasma.n_channels, "stage channel values");
    require_extent(scalars.plasma_densities.size(), count, "plasma_densities");
    require_extent(scalars.plasma_preionisation.size(), count, "plasma_preionisation");
    checked_values(scalars.plasma_densities, "plasma_densities", true, false);
    checked_values(scalars.plasma_preionisation, "plasma_preionisation", true, true);
  }
  if (problem_.raman.enabled &&
      (problem_.raman.n_components > 1 || !scalars.raman_densities.empty())) {
    require_extent(scalars.raman_densities.size(),
                   checked_product(problem_.stepper.n_stages,
                                   problem_.raman.n_components, "stage Raman values"),
                   "raman_densities");
    checked_values(scalars.raman_densities, "raman_densities", true, false);
  }
  if (const auto* weights = dispersive_weights())
    weights->require_densities(scalars.dispersive_densities);
  else if (!scalars.dispersive_densities.empty())
    throw std::invalid_argument("dispersive_densities weigh SEP 6's dispersive "
                                "response, and this problem has none");
  if (!general_ && !scalars.transform_weights.empty())
    throw std::invalid_argument("transform_weights weight a general modal guide's "
                                "moving maps, and this problem has none");
  require_extent(scalars.phi_delta.size(),
                 (problem_.stepper.n_stages + 1) * problem_.linear.n_phi_terms,
                 "phi_delta");
  require_extent(scalars.phi_at.size(),
                 problem_.stepper.n_stages * problem_.linear.n_phi_terms, "phi_at");
  require_extent(scalars.prefactor.size(),
                 problem_.stepper.n_stages * problem_.linear.n_prefactor_terms,
                 "prefactor");
  require_extent(scalars.density.size(), problem_.stepper.n_stages, "density");
  require_extent(scalars.taper.size(), problem_.stepper.n_stages, "taper");
  if (problem_.plasma.enabled)
    require_extent(scalars.preionisation.size(), problem_.stepper.n_stages,
                   "preionisation");
  if (problem_.raman.enabled) {
    require_extent(scalars.raman_rates.size(),
                   problem_.stepper.n_stages * problem_.raman.n_terms, "raman_rates");
    if (!std::ranges::all_of(scalars.raman_rates, [](const double value) {
          return std::isfinite(value) && value >= 0.0;
        }))
      throw std::invalid_argument("Raman decay rates must be finite and non-negative");
  }
}

} // namespace solprop_native
