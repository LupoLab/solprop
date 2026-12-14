// SPDX-FileCopyrightText: 2026 John C. Travers and contributors
//
// SPDX-License-Identifier: GPL-3.0-or-later

// A crystal statistics plan's evaluation (solprop SEP 8 section 6.5), `evaluate`'s on
// `Route::crystal`: the plan's `K` and bin weights bound to the state, then each
// output in the plan's order. The energy is the state's own reduction; the boundary
// monitor's analytic flux and the absorbed-energy account are the state's readings;
// the eight other whole-plane statistics are finished here from the state's sums
// (`CrystalSums`), in solprop's operation order, which is why this file is strict.
// The time-domain statistics are the maxima of the power rows, the real-space ones
// are finished from the on-axis rows and the nodes' partials (the widths by the free
// route's host code), and `mask_shares` from the mask's class sums.

#include "solprop_native/general/general_state.hpp"
#include "solprop_native/response/crystal.hpp"
#include "solprop_native/runtime/refuse.hpp"
#include "solprop_native/session/statistics_plan.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

// solprop's NumPy's rounding: no contraction (CMake), and GCC kept from inlining this
// file into a contracting caller.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("fp-contract=off")
#endif

namespace solprop_native::statistics {

namespace {

/** The state's two branches a column, flat column `mode * 2 + branch`. */
constexpr std::size_t kBranches = 2;

/** The sums a plan's whole-plane statistics are finished from. */
std::uint64_t sum_parts(const Plan& plan) {
  std::uint64_t parts = 0;
  for (const Stat stat : plan.outputs) {
    switch (stat) {
    case Stat::branch_energy:
    case Stat::energy_window:
    case Stat::beam_spectrum:
    case Stat::spectral_flux:
    case Stat::branch_spectrum:
      parts |= crystal_sum_branches;
      break;
    case Stat::region_spectrum:
      parts |= crystal_sum_regions;
      break;
    case Stat::product_margin_share:
      parts |= crystal_sum_columns;
      break;
    case Stat::absorbed_power:
      parts |= crystal_sum_branches | crystal_sum_columns | crystal_sum_capped;
      break;
    default:
      break;
    }
  }
  return parts;
}

/** `K density x` for each of `values`: a spectrum's bins, `K density` formed first
    (solprop's `conversion * density * row`, the density one value at every bin). */
std::vector<double> spectrum(const double factor, const double density,
                             const std::span<const double> values) {
  std::vector<double> scaled(values.size());
  const double prefactor = factor * density;
  for (std::size_t index = 0; index < values.size(); ++index)
    scaled[index] = prefactor * values[index];
  return scaled;
}

/** One of the eight whole-plane statistics, finished from the state's sums (formed
    once an evaluation) in solprop's order of operations (`crystal_statistics.py`'s
    `_whole_plane`, `_product_margin_share` and `_absorbed_power`). `branches` is `(2,
    n_omega)` `sum_c w_c |a|^2`, `columns` `(n_modes, 2)` `w_c sum_b w_b |a|^2`, no
    sum carrying `K`, which is applied here once. */
std::vector<double> whole_plane(GeneralState& state, const Plan& plan, const Stat stat,
                                std::optional<CrystalSums>& sums) {
  if (!sums)
    sums = state.crystal_sums(sum_parts(plan), plan.bin_weights, plan.regions);
  const auto& branches = sums->branches;
  const auto& columns = sums->columns;
  const auto& weights = plan.bin_weights;
  const double factor = plan.intensity_factor;
  const std::size_t n_omega = plan.n_omega;
  const std::size_t n_modes = columns.size() / kBranches;
  // `sum_j branches[j, b]`, each bin's two branches.
  const auto both = [&](const std::size_t bin) {
    return branches[bin] + branches[n_omega + bin];
  };
  switch (stat) {
  case Stat::branch_energy: {
    // `K (branches @ w_b)`.
    std::vector<double> values(kBranches);
    for (std::size_t branch = 0; branch < kBranches; ++branch) {
      double sum = 0.0;
      for (std::size_t bin = 0; bin < n_omega; ++bin)
        sum += branches[branch * n_omega + bin] * weights[bin];
      values[branch] = factor * sum;
    }
    return values;
  }
  case Stat::energy_window: {
    // `K sum_b branches[j, b] gate[k, b] w_b`, the gate half-open, `lo <= omega < hi`
    // on the grid's stored frequencies; `(n_windows, 2)`, window-major.
    const auto omega = state.crystal_tables().omega;
    const std::size_t n_windows = plan.windows.size() / 2;
    std::vector<double> values(n_windows * kBranches);
    for (std::size_t window = 0; window < n_windows; ++window) {
      const double lo = plan.windows[2 * window];
      const double hi = plan.windows[2 * window + 1];
      for (std::size_t branch = 0; branch < kBranches; ++branch) {
        double sum = 0.0;
        for (std::size_t bin = 0; bin < n_omega; ++bin)
          if (omega[bin] >= lo && omega[bin] < hi)
            sum += branches[branch * n_omega + bin] * weights[bin];
        values[window * kBranches + branch] = factor * sum;
      }
    }
    return values;
  }
  case Stat::beam_spectrum:
  case Stat::spectral_flux: {
    // `K density sum_j branches`; the flux is the same row.
    std::vector<double> summed(n_omega);
    for (std::size_t bin = 0; bin < n_omega; ++bin)
      summed[bin] = both(bin);
    return spectrum(factor, plan.spectral_density, summed);
  }
  case Stat::branch_spectrum:
    return spectrum(factor, plan.spectral_density, branches);
  case Stat::region_spectrum:
    return spectrum(factor, plan.spectral_density, sums->regions);
  case Stat::product_margin_share: {
    // Each branch's energy outside the product box over its whole, the whole formed
    // as the two parts' sum; 0 for a branch that holds none. `K` cancels.
    const auto box = state.crystal_tables().product_box;
    std::vector<double> values(kBranches);
    for (std::size_t branch = 0; branch < kBranches; ++branch) {
      double inside = 0.0;
      double outside = 0.0;
      for (std::size_t mode = 0; mode < n_modes; ++mode) {
        const double energy = columns[mode * kBranches + branch];
        if (box[mode] != 0U)
          inside += energy;
        else
          outside += energy;
      }
      const double total = inside + outside;
      values[branch] = total > 0.0 ? outside / total : 0.0;
    }
    return values;
  }
  case Stat::absorbed_power: {
    // solprop.spatial.ABSORBED_CHANNELS: the spectral collar `K sum_b (sum_j
    // branches) (alpha_S w_b)`, the transverse ramp `K sum_c alpha_T[c] sum_j
    // columns[c, j]`, both power rates; the evanescent cap `K 2 alpha_E capped`, its
    // field rate twice as a power rate; nothing for the crystal and a user's rate.
    const auto tables = state.crystal_tables();
    double spectral = 0.0;
    for (std::size_t bin = 0; bin < n_omega; ++bin)
      spectral += both(bin) * (tables.spectral_rate[bin] * weights[bin]);
    double transverse = 0.0;
    for (std::size_t mode = 0; mode < n_modes; ++mode)
      transverse += tables.transverse_rate[mode] *
                    (columns[mode * kBranches] + columns[mode * kBranches + 1]);
    return {factor * spectral, factor * transverse,
            factor * 2.0 * tables.evanescent_rate * sums->capped, 0.0, 0.0};
  }
  default:
    refuse<std::logic_error>("the crystal route's statistic `", statistic_name(stat),
                             "` is not finished from its sums");
  }
}

/** `on_axis_spectrum` from the four on-axis rows `(4, n_omega)` (`E_x, E_y, Z0 H_y,
    -Z0 H_x`, V/m per bin): `K (w_b / d_omega) sum_p Re(axis_p conj(closure_p))` at
    each bin, J s/m^2 per rad, in solprop's order (`(K (w_b / d_omega))` first, the x
    pair's product then the y pair's added). `w_b` the plan's bin weights (s: `dt /
    n_t` at bins 0 and `n_omega - 1`, `4 dt / n_t` between), never the density `2
    dt^2 / pi` at every bin; `d_omega` the spacing `omega[1] - omega[0]` of the grid's
    stored frequencies (rad/s), which solprop builds as `k d_omega` (so the spacing is
    its `d_omega`'s bits). */
std::vector<double> on_axis_spectrum(const Plan& plan,
                                     const std::span<const double> omega,
                                     const CrystalRows<Complex>& rows) {
  const std::size_t n_omega = plan.n_omega;
  if (rows.rows != 4 || rows.values.size() != 4 * n_omega)
    refuse<std::logic_error>("the crystal route's on-axis rows hold ",
                             rows.values.size(), " values in ", rows.rows,
                             " rows, not four rows of the plan's ", n_omega, " bins");
  if (omega.size() != n_omega || n_omega < 2)
    refuse<std::logic_error>("the crystal route's on-axis spectrum needs the grid's ",
                             n_omega, " frequencies, two at least, and holds ",
                             omega.size());
  const double spacing = omega[1] - omega[0];
  const std::span<const Complex> values(rows.values);
  std::vector<double> spectrum(n_omega);
  for (std::size_t bin = 0; bin < n_omega; ++bin) {
    const double factor = plan.intensity_factor * (plan.bin_weights[bin] / spacing);
    double sum = 0.0;
    for (std::size_t pair = 0; pair < kBranches; ++pair) {
      const Complex axis = values[pair * n_omega + bin];
      const Complex closure = values[(2 + pair) * n_omega + bin];
      sum += axis.real() * closure.real() + axis.imag() * closure.imag();
    }
    spectrum[bin] = factor * sum;
  }
  return spectrum;
}

/** `peak_intensity` from the nodes' partials `(n_nodes, 3)`: the largest of every
    node's slot 1 (`max_t K I`, W/m^2), NaN where any is (NumPy's `max`), over every
    node, never the brightest-fluence node's alone. */
double node_peak(const CrystalRows<double>& partials) {
  double best = partials.values.at(1);
  for (std::size_t node = 0; node < partials.rows; ++node) {
    const double peak = partials.values[3 * node + 1];
    if (std::isnan(peak) || peak > best)
      best = peak;
  }
  return best;
}

/** `beam_radius`' and `fwhm_r`'s three widths (second moment, 1/e^2, FWHM; m) from the
    nodes' signed fluence, slot 0 of the partials (`dt sum_t K I`, J/m^2), by the free
    route's host code (session_widths.cpp) under the plan's rule: a line's block of the
    nodes' fluence, the axis (NaN: only a radial rule reads it) and the largest
    magnitude (slot 2), which fixes the rounding budget, for `of_block`; a plane's
    moments over the device partials, then its trace, for `of_plane`, in the free
    route's order (the moments leave slot 0 scaled for the trace). The node pass has
    run (`partials`). Each refuses as the reference does: a fluence below minus its
    budget by name. */
std::array<double, 3> fluence_widths(GeneralState& state, const Plan& plan,
                                     const CrystalRows<double>& partials) {
  const std::size_t n_nodes = plan.n_nodes;
  // A plan reaches here unvalidated through the test seams: the rule's kind and axes
  // checked before the host code reads them.
  if ((plan.widths != Widths::line && plan.widths != Widths::plane) ||
      plan.width_x.size() < 2 ||
      (plan.widths == Widths::plane && plan.width_y.size() < 2))
    refuse("the fluence widths (beam_radius, fwhm_r) on the crystal route take a line "
           "or a plane rule with two samples on each axis at least");
  if (partials.rows != n_nodes || partials.values.size() != 3 * n_nodes)
    refuse<std::logic_error>("the crystal route's node partials hold ", partials.rows,
                             " rows, not the plan's ", n_nodes, " nodes");
  if (plan.widths == Widths::plane) {
    const auto moments = state.plane_fluence_moments();
    return widths::of_plane(state, plan,
                            std::vector<double>(moments.begin(), moments.end()));
  }
  std::vector<double> block(n_nodes + 2);
  double size = partials.values[2];
  for (std::size_t node = 0; node < n_nodes; ++node) {
    block[node] = partials.values[3 * node];
    const double magnitude = partials.values[3 * node + 2];
    if (magnitude > size)
      size = magnitude;
  }
  block[n_nodes] = std::numeric_limits<double>::quiet_NaN();
  block[n_nodes + 1] = size;
  return widths::of_block(plan, block);
}

/** Statistics as solprop's refusal lists them: `['energy', 'fwhm_r']`. */
std::string asked_names(const std::span<const Stat> asked) {
  std::string names = "[";
  for (const Stat stat : asked) {
    if (names.size() > 1)
      names += ", ";
    names += '\'';
    names += statistic_name(stat);
    names += '\'';
  }
  return names + ']';
}

/** Whether `value` of statistic `stat` may be delivered: finite, or a fluence width's
    NaN where the fluence defines none, or a mask share's `+inf` where nothing is on
    the mask (solprop's `collect_crystal`). */
bool deliverable(const Stat stat, const double value) {
  if (std::isfinite(value))
    return true;
  if (stat == Stat::beam_radius || stat == Stat::fwhm_r)
    return std::isnan(value);
  return stat == Stat::mask_shares && value > 0.0;
}

} // namespace

double crystal_row_max(const std::span<const double> row) {
  double best = row.front();
  for (const double sample : row)
    if (std::isnan(sample) || sample > best)
      best = sample;
  return best;
}

std::vector<double> evaluate_crystal(GeneralState& state, const Plan& plan) {
  if (!state.crystal())
    refuse<std::logic_error>("a crystal statistics plan is evaluated on a crystal "
                             "state only: this state does not take the crystal route");
  // Every id first, against the route's table (`crystal_statistics`), so that a plan
  // holding one the route does not know reads nothing: a plan reaches here
  // unvalidated through the test seams.
  for (const Stat stat : plan.outputs)
    if (!crystal_statistic(stat))
      refuse<std::invalid_argument>("statistic `", statistic_name(stat),
                                    "` is not evaluated on the crystal route");
  // The sums are finished over the plan's `n_omega`, which an unvalidated plan could
  // set past its weights: refused before the state holds any of the plan's weights.
  if (plan.n_omega != plan.bin_weights.size())
    refuse("a crystal statistics plan's n_omega = ", plan.n_omega, " is not its ",
           plan.bin_weights.size(), " bin weights' count");
  // The state holds the weights to its own bins.
  state.crystal_weights(plan.intensity_factor, plan.bin_weights);
  // The statistics asked: the outputs, less a `mask_shares` taken for the warning
  // alone.
  const auto asked = std::span<const Stat>(plan.outputs)
                         .first(plan.outputs.size() - (plan.mask_for_warning ? 1 : 0));
  // A state holding a value that is not finite is refused before any statistic reads
  // it, whatever the plan asks, as solprop refuses it (`BackendError`), in its text:
  // the statistics asked and the route's kind. With none asked, no check, as solprop
  // makes none: the warning's mask diagnostic refuses such a state with its own text.
  // The carrier is the energy, `K sum_c w_c sum_b w_b |a|^2` over every sample (finite
  // weights; a zero weight times NaN or inf is NaN): not finite where a sample is not,
  // and also where a finite state's `|a|^2` or weighted sum overflows (amplitudes past
  // about 1e150), which solprop does not refuse as a state but by the values that
  // overflow. One reduction over the state, which `energy` then reads.
  std::optional<double> energy;
  if (!asked.empty()) {
    energy = state.crystal_energy();
    if (!std::isfinite(*energy))
      refuse<BackendRefusal>("statistics ", asked_names(asked), " on the ",
                             state.crystal_route_name(),
                             " route need a finite state, and this one holds a value "
                             "that is not finite");
  }
  std::vector<double> packed;
  std::optional<CrystalSums> sums;
  // Each part's reading, formed once a plan and read by each of its statistics.
  std::optional<CrystalRows<double>> power_rows;
  std::optional<CrystalRows<Complex>> on_axis_rows;
  std::optional<std::vector<double>> on_axis_power;
  std::optional<CrystalRows<double>> node_partials;
  std::optional<std::array<double, 4>> mask_sums;
  // The widths, formed once a plan from the node partials and read by both widths.
  std::optional<std::array<double, 3>> fluence;
  for (const Stat stat : plan.outputs) {
    std::vector<double> values;
    switch (stat) {
    case Stat::energy:
      // Formed by the check above, which every plan that asks `energy` makes.
      values = {energy ? *energy : state.crystal_energy()};
      break;
    case Stat::analytic_flux:
      values = {state.crystal_analytic_flux()};
      break;
    case Stat::absorbed_energy: {
      const auto absorbed = state.crystal_absorbed_energy();
      values = {absorbed[0], absorbed[1]};
      break;
    }
    case Stat::branch_energy:
    case Stat::energy_window:
    case Stat::beam_spectrum:
    case Stat::spectral_flux:
    case Stat::branch_spectrum:
    case Stat::region_spectrum:
    case Stat::product_margin_share:
    case Stat::absorbed_power:
      values = whole_plane(state, plan, stat, sums);
      break;
    // The time-domain statistics, the maxima of the power rows over the coarse
    // samples (`GeneralState::crystal_power_rows`, timedomain_crystal.inc), rows `(3 +
    // 2 n_windows, n_t)`: each branch's (`peak_power`), the summed field's
    // (`peak_power_total`) and each window's two (`peak_power_window`, window-major).
    // A maximum is a comparison, exact on any build, and NaN where a sample is (a row
    // no bound plan asks for is NaN: the bind is the guard). The rows always hold the
    // three of the branches and the total.
    case Stat::peak_power: {
      if (!power_rows)
        power_rows = state.crystal_power_rows();
      const std::size_t n_t = power_rows->values.size() / power_rows->rows;
      const std::span<const double> rows(power_rows->values);
      values = {crystal_row_max(rows.subspan(0, n_t)),
                crystal_row_max(rows.subspan(n_t, n_t))};
      break;
    }
    case Stat::peak_power_window: {
      if (!power_rows)
        power_rows = state.crystal_power_rows();
      // The rows are the bound plan's windows (a later bind of other edges is
      // refused): a plan of another count is refused here.
      const std::size_t n_windows = plan.windows.size() / 2;
      if (power_rows->rows != 3 + kBranches * n_windows)
        refuse<std::logic_error>(
            "the crystal route's power rows hold ", power_rows->rows, " rows, not the ",
            3 + kBranches * n_windows, " of this plan's ", n_windows, " windows");
      const std::size_t n_t = power_rows->values.size() / power_rows->rows;
      const std::span<const double> rows(power_rows->values);
      for (std::size_t row = 3; row < power_rows->rows; ++row)
        values.push_back(crystal_row_max(rows.subspan(row * n_t, n_t)));
      break;
    }
    case Stat::peak_power_total: {
      if (!power_rows)
        power_rows = state.crystal_power_rows();
      const std::size_t n_t = power_rows->values.size() / power_rows->rows;
      values = {crystal_row_max(
          std::span<const double>(power_rows->values).subspan(2 * n_t, n_t))};
      break;
    }
    // The mask's shares, from its four class sums (`GeneralState::crystal_mask_sums`,
    // `CrystalSource::mask_sums`): `[below / on, above / on, off / on, on / total]`,
    // solprop's rule for nothing on the mask (`crystal_mask_shares`), formed here.
    case Stat::mask_shares: {
      if (!mask_sums)
        mask_sums = state.crystal_mask_sums();
      const auto shares = crystal_mask_shares(*mask_sums);
      values.assign(shares.begin(), shares.end());
      break;
    }
    // The on-axis statistics, from the four rows at x = y = 0 and their power over
    // the coarse samples (`GeneralState::crystal_on_axis_rows`,
    // `GeneralState::crystal_on_axis_power`, realspace_crystal.inc): `K max_t P`, the
    // power's maximum (NaN where a sample is), and the spectrum of the rows.
    case Stat::on_axis_intensity:
      if (!on_axis_power)
        on_axis_power = state.crystal_on_axis_power();
      values = {plan.intensity_factor * crystal_row_max(*on_axis_power)};
      break;
    case Stat::on_axis_spectrum:
      if (!on_axis_rows)
        on_axis_rows = state.crystal_on_axis_rows();
      values = on_axis_spectrum(plan, state.crystal_tables().omega, *on_axis_rows);
      break;
    // The node statistics and the fluence widths, from the nodes' partials
    // (`GeneralState::crystal_node_partials`, realspace_crystal.inc): the peak of
    // `K I` over every node and coarse sample, and the widths of the signed fluence
    // (`beam_radius` the second-moment and 1/e^2 radii, `fwhm_r` twice the
    // half-maximum radius).
    case Stat::peak_intensity:
      if (!node_partials)
        node_partials = state.crystal_node_partials();
      values = {node_peak(*node_partials)};
      break;
    case Stat::beam_radius:
      if (!node_partials)
        node_partials = state.crystal_node_partials();
      if (!fluence)
        fluence = fluence_widths(state, plan, *node_partials);
      values = {(*fluence)[0], (*fluence)[1]};
      break;
    case Stat::fwhm_r:
      if (!node_partials)
        node_partials = state.crystal_node_partials();
      if (!fluence)
        fluence = fluence_widths(state, plan, *node_partials);
      values = {(*fluence)[2]};
      break;
    default:
      refuse<std::logic_error>("statistic `", statistic_name(stat),
                               "` has no branch on the crystal route");
    }
    if (values.size() != plan.width(stat))
      refuse<std::logic_error>("the crystal route's statistic `", statistic_name(stat),
                               "` packed ", values.size(), " values, not ",
                               plan.width(stat));
    packed.insert(packed.end(), values.begin(), values.end());
  }
  // A value that is not finite from a finite state (an overflow) is refused by name,
  // as solprop refuses it, but for a width's NaN and a mask share's `+inf`
  // (`deliverable`): one host pass over the delivered values.
  std::size_t offset = 0;
  for (const Stat stat : plan.outputs) {
    const auto width = plan.width(stat);
    for (std::size_t index = offset; index < offset + width; ++index)
      if (!deliverable(stat, packed[index]))
        refuse<BackendRefusal>("the crystal statistic ", statistic_name(stat),
                               " is not finite at this plane");
    offset += width;
  }
  return packed;
}

} // namespace solprop_native::statistics
