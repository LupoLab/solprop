// SPDX-FileCopyrightText: 2026 John C. Travers and contributors
//
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

// The native state's public face (`GeneralState`): one problem's resident fields,
// transforms and plans, with every operation the marches, the session and the tests
// call on them -- trials and their finish, the resident Adams history and its trials,
// the Runge-Kutta dense output, the z tables, the coupled flow's actions, statistics,
// the boundary monitor and transverse edge, crossings to the host and a host source.
// Its members forward, in src/general/state.cpp, to the private `GeneralWorkspace`
// (src/general/general_workspace.hpp), which no unit outside src/general/ sees.
//
// Types: `GeneralState`; the Adams trials' coefficient tables passed by value to its
// kernels (`AdamsWeights`, `ExponentialWeights`) and their bounds (`adams_max_samples`,
// `adams_max_norms`, `adams_max_channels`); `TrialScalars` (a trial's host scalars for
// every stage); `TableKind` (which general z table a call names).

#include "solprop_native/problem/problem.hpp"
#include "solprop_native/runtime/cpu_execution.hpp"
#include "solprop_native/runtime/execution.hpp"
#include "solprop_native/session/readings.hpp"

#include <array>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace solprop_native {

// host_source.hpp's types, which the state only passes on.
class HostSource;
enum class HostPurpose : int;

/** The most samples an Adams formula of solprop's shipped orders combines. */
inline constexpr std::size_t adams_max_samples = 8;

/** The most defect norms an Adams trial scores: its order's and its two neighbours'. */
inline constexpr std::size_t adams_max_norms = 3;

/**
 * The most channels of a coupled block whose channel vectors a host task of the
 * resident Adams engine holds on its stack (solprop SEP 16 phase 6). A wider block's
 * host passes hold them in a scratch row per bin, allocated with the history (solprop
 * SEP 47 phase 4). A device build's passes take a thread per (bin, channel) and
 * hold no channel vectors, so it steps any width.
 */
inline constexpr std::size_t adams_max_channels = 16;

/**
 * One Adams trial's coefficient tables, passed by value to the resident engine's
 * kernels (solprop SEP 16 phase 3b). `slot` names history rows newest first;
 * `predictor` weights the first `order` of them; `corrector` and each of `n_rows`
 * defect rows weight `(source, slot[0], ...)` over `width` samples.
 */
struct AdamsWeights {
  std::size_t slot[adams_max_samples]{};
  double predictor[adams_max_samples]{};
  double corrector[adams_max_samples]{};
  double rows[adams_max_norms][adams_max_samples]{};
  std::size_t order{};
  std::size_t width{};
  std::size_t n_rows{};
};

/**
 * One exponential Adams trial's coefficient tables (solprop SEP 16 phase 3b): the
 * predictor's Lagrange coefficients `predictor[sample][monomial]` over the `order`
 * newest rows, the corrector's over `(source, slot[0], ...)` and, per scored defect,
 * the divided-difference coefficients over the same `width` samples followed by the
 * node polynomial's `count` monomial coefficients.
 */
struct ExponentialWeights {
  std::size_t slot[adams_max_samples]{};
  double predictor[adams_max_samples][adams_max_samples]{};
  double corrector[adams_max_samples][adams_max_samples]{};
  double rows[adams_max_norms][2 * adams_max_samples]{};
  std::size_t order{};
  std::size_t width{};
  std::size_t count{};
  std::size_t n_rows{};
  // A varying operator's transported compensation (solprop SEP 16 section 4.2): the
  // carried samples' spans 1 - theta_j, and the predictor's, the corrector's and each
  // defect's weights over (endpoint, carried...), still to be multiplied by the step.
  bool compensated{};
  double span[adams_max_samples]{};
  double comp_predictor[adams_max_samples]{};
  double comp_corrector[adams_max_samples + 1]{};
  double comp_rows[3][adams_max_samples + 1]{};
  // Dense observation's weights over (endpoint, history...) at the fraction, and the
  // samples' normalised positions.
  double dense_weight[adams_max_samples + 1]{};
  double dense_theta[adams_max_samples + 1]{};
  // A scalar carrier frame (solprop SEP 35): sigma = i shift. The moments are those
  // of x - sigma, and history row t (the t-th of `slot`) is read rotated by
  // factor[t] = exp(sigma (1 - theta_t)); the new source's factor is one.
  bool shifted{};
  double shift{};
  // exp(-sigma), formed once a trial.
  double unshift_re{1.0};
  double unshift_im{};
  double factor_re[adams_max_samples]{};
  double factor_im[adams_max_samples]{};
};

/** Small host bundle for all stages and the whole-step propagator. */
struct TrialScalars {
  std::vector<double> phi_delta;
  std::vector<double> phi_at;
  std::vector<double> prefactor;
  std::vector<double> density;
  std::vector<double> taper;
  std::vector<double> preionisation;
  std::vector<double> raman_rates;
  std::vector<double> kerr_density, plasma_densities, plasma_preionisation,
      raman_densities;
  // A coupled flow's step section and its stages' residual weights (n_stages, terms).
  std::size_t flow_section{};
  std::vector<double> flow_weights;
  // A moving guide's map weights (n_stages, map terms), zero outside the section each
  // stage lies in (solprop kernel schema 14); empty for maps that do not move.
  std::vector<double> transform_weights;
  // Each stage's channel densities of SEP 6's dispersive response (n_stages,
  // channels), m^-3; empty without it.
  std::vector<double> dispersive_densities;
};

/**
 * The crystal route's whole-plane sums (solprop SEP 8 section 6.5), host copies of a
 * few small rows from which its statistics are finished on the host: the state is
 * `(n_modes * 2, n_omega)`, flat column `mode * 2 + branch`, `w_c` the column weight
 * of the mode (`Problem::Crystal::column_weight`) and `w_b` the bin weights given.
 * None carries `K = epsilon_0 c / 2`.
 *
 * - `branches`, `(2, n_omega)` branch-major: `sum_c w_c |a[c, j, b]|^2`, no `w_b`;
 * - `regions`, `(n_regions, n_omega)`: the same over each region's columns, both
 *   branches;
 * - `columns`, `(n_modes, 2)`: `w_c sum_b w_b |a[c, j, b]|^2`;
 * - `capped`: `sum w_c w_b |a|^2` over the samples off the sample mask and in the
 *   active band.
 *
 * Which of them a call forms is its `parts`, `crystal_sum_*` flags; the others are
 * left empty (zero).
 */
struct CrystalSums {
  std::vector<double> branches;
  std::vector<double> regions;
  std::vector<double> columns;
  double capped = 0.0;
};

/** `GeneralState::crystal_sums`' parts. */
inline constexpr std::uint64_t crystal_sum_branches = 1U;
inline constexpr std::uint64_t crystal_sum_regions = 2U;
inline constexpr std::uint64_t crystal_sum_columns = 4U;
inline constexpr std::uint64_t crystal_sum_capped = 8U;

/**
 * The crystal route's absorbed-energy account (solprop SEP 8 section 6.6), the
 * numbers of solprop's `absorbed_energy` record: what the node collar and the temporal
 * absorber took since the launch, energy units (J, J/m or J/m^2); of the temporal
 * part, what the mask that ends each split took (inside `temporal`, kept beside it
 * for the record); and the two absorbers' powers at the last committed state, energy
 * units per metre, node collar first.
 */
struct CrystalAccount {
  double node_collar = 0.0;
  double temporal = 0.0;
  double mask_after_split = 0.0;
  std::array<double, 2> start_powers{};
};

/** Counts of the crystal route's passes since the state was built, for tests that
    hold a pass to running only when it is asked for: the whole-plane sums, the
    monitor's power, the account's absorber terms, the low-storage table's builds, and
    the Runge-Kutta stages and low-storage passes taken in host tiles. */
struct CrystalCounters {
  std::size_t sums = 0;
  std::size_t monitor_powers = 0;
  std::size_t account_terms = 0;
  /** Builds of the low-storage march's table `exp(h_t D / 2)`. */
  std::size_t low_storage_table_builds = 0;
  /** Low-storage passes taken in host tiles (`crystal_low_storage_tiles`); none on a
      device or under the element-by-element form. */
  std::size_t low_storage_tile_passes = 0;
  /** Runge-Kutta stages taken in host tiles (`evaluate_crystal_stage`); none on a
      device or under the element-by-element form. */
  std::size_t stage_tile_passes = 0;
};

/** Counts of the crystal route's statistics passes since the last load (every load
    starts them at zero, a probe's read-back included), for tests that hold a statistic
    to the passes it takes: the backward transforms of the time-domain power rows
    (`time_domain`, counted where the rows are formed) and the mask's class sums
    (`mask`, one a call of `crystal_mask_sums`). */
struct CrystalPasses {
  std::size_t time_domain = 0;
  std::size_t mask = 0;
};

/** A row-major host copy of a device view of rows: `values`, `rows` rows of
    `values.size() / rows` each. */
template <class Value> struct CrystalRows {
  std::vector<Value> values;
  std::size_t rows = 0;
};

/** The rows each of the crystal monitor's backward plans transforms in place, its
    rows' leading ones, made at setup: a full node chunk's `2 chunk`, a short last
    chunk's `2 tail` (zero for none), and the leading pair's two (`pair`, zero where
    the full or the tail plan already transforms two rows). */
struct CrystalMonitorPlans {
  std::size_t chunk = 0;
  std::size_t tail = 0;
  std::size_t pair = 0;
};

/**
 * The crystal route's tables its statistics read (solprop SEP 8 section 6.5), as the
 * workspace keeps them on the host after its upload: views onto the bound problem's
 * own arrays, copied nothing, valid while the state is built. `omega`, `(n_omega)`,
 * rad/s, the grid's angular frequencies in stored (FFT) order; `q`, `(n_modes, 2)`
 * row-major, rad/m, column `c`'s `(q_x, q_y)` with x fastest (the tables' `0.0 - k`);
 * `product_box`, `(n_modes)`, 1 inside the launch's product box; `spectral_rate`,
 * `(n_omega)`, and `transverse_rate`, `(n_modes)`, power rates, 1/m;
 * `evanescent_rate`, a field rate, 1/m (its power channel is twice it);
 * `column_weight`, `(n_modes)`, by transverse mode. None of these spans is on the
 * device: a kernel reads the workspace's device copies instead (the angular
 * frequencies, the column weights, the sample mask per flat column and the active
 * band), and a table without one is copied there by the part that needs it.
 */
struct CrystalTablesView {
  std::span<const double> omega;
  std::span<const double> q;
  std::span<const unsigned char> product_box;
  std::span<const double> spectral_rate;
  std::span<const double> transverse_rate;
  double evanescent_rate = 0.0;
  std::span<const double> column_weight;
};

/** Which general z table a call names (solprop SEP 29 G1). */
enum class TableKind { phi, prefactor, rate, flux };

/** The z tables by name (`TableKind`). */
[[nodiscard]] constexpr auto names(const TableKind* /*unused*/) {
  return std::array{
      std::pair{"phi", TableKind::phi}, std::pair{"prefactor", TableKind::prefactor},
      std::pair{"rate", TableKind::rate}, std::pair{"flux", TableKind::flux}};
}

class GeneralWorkspace;

namespace statistics {
struct Plan;
} // namespace statistics

/** The device's free memory in bytes, as the vendor runtime reports it now; zero on a
    host build (general/memory.cpp, the workspace's own query). */
[[nodiscard]] std::size_t free_device_bytes();

/** Multicolumn general state with batched FFTs and chunked node transforms. */
class GeneralState {
public:
  explicit GeneralState(Problem problem);
  ~GeneralState();
  GeneralState(const GeneralState&) = delete;
  GeneralState& operator=(const GeneralState&) = delete;
  GeneralState(GeneralState&&) = delete;
  GeneralState& operator=(GeneralState&&) = delete;

  /** Load the field and noise from host memory, one copy into the memory space. */
  void set_initial(std::span<const Complex> field, std::span<const Complex> noise);
  /** A test entry: write `field` over the loaded state as given, NOT masked (the load
      and every finish mask), for a reading of content no march leaves off the sample
      mask; on any memory space. Nothing else of a load is repeated: the noise, the
      crystal account (its start powers among it), the stage caches and the step's
      history are those of the load before. No step may follow it: a step would read
      those caches and that account against a state they do not describe; load again
      first. */
  void overwrite_field(std::span<const Complex> field);
  [[nodiscard]] std::vector<double> trial_step(double dz, const TrialScalars& scalars);
  void prepare_trial(double dz, const TrialScalars& scalars);
  /** Adopt an Adams step's end state through the shared finish. */
  void adopt(const std::vector<Complex>& field, double dz);
  /**
   * One step of solprop's low-storage RK4IP march (SEP 24 phase 3): four register
   * passes accepted in place, returning the raw accepted state's squared norm over the
   * norm mask. `scalars` holds one row per position -- 0 the step's start, 1 its
   * midpoint, 2 its end, any later rows ignored -- and its `phi_delta` rows 0 and 1
   * the flows' intervals `P` and `Q`, row 2 the table's, read only when
   * `rebuild_table` builds a constant operator's table.
   */
  [[nodiscard]] double low_storage_step(double dz, const TrialScalars& scalars,
                                        bool rebuild_table);
  /** The resident Adams history (solprop SEP 16 phase 3b, solprop ADR-043). */
  void adams_allocate(std::size_t slots, bool compensated, bool interpolate = true);
  void adams_compensation_start(std::size_t slot, const std::vector<double>& rate);
  void adams_start(std::size_t slot, const TrialScalars& scalars);
  void adams_scale(double rtol, double atol, const std::vector<double>& weights);
  [[nodiscard]] std::vector<double>
  adams_fused_trial(double dz, const AdamsWeights& weights,
                    const std::vector<double>& divisor, const TrialScalars& scalars);
  void adams_fused_accept(double dz, const AdamsWeights& keep, std::size_t free,
                          const AdamsWeights& dense);
  void adams_hold();
  void adams_restore();
  void adams_observe(const AdamsWeights& weights, const TrialScalars& scalars);
  [[nodiscard]] std::vector<double>
  adams_exponential_trial(double dz, const ExponentialWeights& weights,
                          const std::vector<double>& divisor, const TrialScalars& step,
                          const TrialScalars& sample, const std::vector<double>& rate);
  void adams_exponential_accept(double dz, std::size_t free, const AdamsWeights& dense);
  void adams_exponential_observe(double xi, double dz,
                                 const ExponentialWeights& weights);
  /**
   * A Runge-Kutta march's dense output in a native session (solprop SEP 47 section
   * 5.3), DOPRI5's continuous extension (Hairer, Norsett and Wanner II.6) as solprop's
   * `extension_coefficients` and `RungeKuttaDense.observe` form it. `rk_dense_allocate`
   * keeps the tableau's dense-output weights, one per stage, and the views the
   * extension needs; `rk_dense_hold` contracts the accepted, unfinished trial over `dz`
   * -- the state before it and its stages -- into the extension's five coefficients and
   * marks the bins the step's flow changes by more than an e-fold;
   * `rk_dense_observe` holds the committed state aside and makes the state the
   * extension at the fraction `theta`, carried from the anchor by the flow of `carry`
   * (a trial's arrays from the anchor to the plane) and masked; `rk_dense_restore`
   * makes the held state current again; `rk_dense_release` frees the views.
   */
  void rk_dense_allocate(const std::vector<double>& weights);
  void rk_dense_hold(double dz);
  void rk_dense_observe(double theta, const TrialScalars& carry);
  void rk_dense_restore();
  void rk_dense_release() noexcept;
  /**
   * The resident Adams history's persistent rows, for a resume (solprop SEP 29 G2):
   * `"store"`, and `"states"`, `"rates"` and `"applied"` where allocated, each
   * `(slots, columns, n_omega)`. Scratch views are not rows: a trial rebuilds them.
   */
  [[nodiscard]] std::vector<std::string> adams_row_names() const;
  /** A named row view's extents; refuses an unknown or unallocated name. */
  [[nodiscard]] std::array<std::size_t, 3>
  adams_row_extents(const std::string& name) const;
  /** A lossless host copy of a named row view, in its LayoutRight order. */
  [[nodiscard]] std::vector<Complex> adams_rows_to_host(const std::string& name) const;
  /** The same copy written straight into `destination`, of `size` elements. */
  void adams_rows_to_host(const std::string& name, std::complex<double>* destination,
                          std::size_t size) const;
  /** Replace a named row view with a host copy of its extents; forget any trial. */
  void adams_rows_from_host(const std::string& name,
                            const std::vector<Complex>& values);
  /**
   * The general z tables (solprop SEP 29 G1). `table_upload` makes a table resident:
   * Phi's, the prefactor's, or Phi's rate (the derivative series, for the compensated
   * Adams march); `table_evaluate` writes Phi's and the prefactor's values at each
   * position into the given term slots, and `table_rate` the rate's value into a Phi
   * term slot. `table_terms_to_host` copies one term slot to the host, and
   * `phase_sum_to_host` evaluates the stage kernels' phase sum over the Phi terms for
   * one row of weights; both are diagnostics.
   */
  void table_upload(TableKind kind, std::vector<double> edges, double lower,
                    double upper, const std::complex<double>* coefficients,
                    std::size_t n_intervals, std::size_t n_terms, std::size_t n_values);
  void table_evaluate(const std::vector<std::size_t>& slots,
                      const std::vector<double>& positions);
  void table_rate(std::size_t slot, double z, bool before);
  [[nodiscard]] std::vector<Complex> table_terms_to_host(TableKind kind,
                                                         std::size_t slot) const;
  [[nodiscard]] std::vector<Complex>
  phase_sum_to_host(const std::vector<double>& weights);
  [[nodiscard]] std::vector<double> weighted_error(const std::vector<double>& scale);
  /** Load a coupled flow's actions; see `CoupledFlowAction::set_actions`. */
  void set_flow_actions(const std::vector<Complex>& forward,
                        const std::vector<Complex>& inverse,
                        const std::vector<unsigned char>& identity);
  /** A coupled flow's held actions; see `CoupledFlowAction::actions_to_host`. */
  [[nodiscard]] std::vector<Complex> flow_actions_to_host(bool inverse) const;
  /** The last exponential Adams trial's coupled block functions, row-major
      `(slots + 1, n_active, n_modes, n_modes)`, the flow first: an observation for
      tests (solprop SEP 47 phase 4). */
  [[nodiscard]] std::vector<Complex> adams_block_to_host() const;
  /** The last Adams trial's exponent `Delta Phi`, row-major `(n_columns, n_omega)`:
      an observation for tests. */
  [[nodiscard]] std::vector<Complex> adams_exponent_to_host() const;
  /** Form a coupled flow's actions natively; see `CoupledFlowAction::form_actions`. */
  [[nodiscard]] std::vector<double>
  form_flow_actions(std::size_t section, double dz,
                    const std::vector<double>& fractions);
  void prepare_raman(const std::vector<double>& rates,
                     const std::vector<double>& densities = {});
  /**
   * The spatial statistics of the accepted state at the plane `z`, measured by the
   * medium's axial flux (solprop SEP 34): flags 1 energy, 2 on-axis peak intensity, 4
   * peak intensity, 8 on-axis spectrum, 16 the widths' fluence block (the signed
   * fluence at each node, the axis fluence, which a separable route leaves NaN since
   * only a radial width reads it, then the bound on the largest magnitude), 32 a
   * Cartesian plane's fluence moments, which hold its scaled profile for
   * `plane_fluence_trace` (the lowest value, its node, the bound on the largest
   * magnitude, the largest value, the count of values that aren't finite, then the
   * scaled sum and its x and y index moments), packed in that order.
   */
  [[nodiscard]] std::vector<double>
  spatial_statistics(std::uint64_t flags, double intensity_factor, double z);
  /**
   * The second moment and the azimuthal average of the plane's scaled fluence that a
   * `spatial_statistics` call with flag 32 left, on rings solprop's own rule fixes,
   * with the centre in metres from the axes' first samples. Returns the second-moment
   * sum, then one average per ring. The profile itself stays in the execution space.
   */
  [[nodiscard]] std::vector<double>
  plane_fluence_trace(double center_x, double center_y, double dx, double dy,
                      double extent, double spacing, std::size_t n_radii,
                      const std::vector<double>& cosines,
                      const std::vector<double>& sines);
  /**
   * solprop SEP 19's on-axis plasma populations of the accepted state: `matrix`'s row
   * (one or two rows of `n_modes` columns contracted with the modes, the pad scale and
   * the taper in it) on the fine time
   * grid, scanned by the node scan with each channel's preionisation. Returns each
   * channel's final ionised fraction and peak rate, `(n_channels, 2)`.
   */
  [[nodiscard]] std::vector<double>
  axis_populations(const std::vector<double>& matrix,
                   const std::vector<double>& channel_preionisation);
  /**
   * solprop SEP 23's far-field statistics of the accepted state on a Cartesian or line
   * grid, one banded pass; see `FarFieldPass::run` (`far_field.hpp`) for the tables,
   * the flags (from 32) and the packed order.
   */
  [[nodiscard]] std::vector<double>
  aperture_statistics(std::uint64_t flags, const std::vector<double>& apertures,
                      int exponent, const std::vector<double>& regions,
                      double intensity_factor, bool nonlinear = false, double z = 0.0);
  /** Keep the committed state as the launch field the nonlinear apertures of solprop
      SEP 53 subtract, at `z`, m. */
  void hold_launch(double z);
  [[nodiscard]] std::vector<double>
  statistics(std::uint64_t flags, const std::vector<double>& windows,
             const std::vector<double>& on_axis, double density, double taper,
             double preionisation, double intensity_factor,
             const std::vector<double>& channel_preionisation = {},
             const std::vector<double>& power_weight = {});
  /**
   * solprop SEP 47: a general modal basis's statistics, functionals of the physical
   * flux `a.H W a` (`solprop.stats.definitions._whitened`). The state's columns are
   * whitened by `root`, `W^(1/2)` at each frequency, `(n_omega, n_modes, n_modes)`
   * row-major (empty for the identity), into a statistics scratch, and the temporal
   * `flags` (omega0, energy, peak power total and the width's trace) are evaluated on
   * `c = W^(1/2) a`. Returns their packed values, then each column's `sum |c|^2`, then,
   * with `spectral`, each bin's `sum |c|^2` over the columns. The state is unchanged.
   */
  [[nodiscard]] std::vector<double>
  whitened_statistics(const std::vector<Complex>& root, std::uint64_t flags,
                      const std::vector<double>& windows, double intensity_factor,
                      bool spectral);
  void finish(double dz);
  /**
   * solprop SEP 57: multiply the committed state by one phase plane of a transverse
   * index profile -- `kind` 0, 1 or 2 for a unit's open, middle and close plane, of
   * interval `delta` m -- in real space on the active bins, then mask it as after a
   * step. On a taper `taper` holds the power law's radius and contrast at the plane
   * and at the centre of the interval `interval` an open or middle plane enters,
   * whose remainder the stages then take (section 4.7); empty for a constant profile.
   * Refused without a profile. The caller drops the reused stage.
   */
  void phase_plane(int kind, double delta, std::span<const double> taper = {},
                   std::uint64_t interval = 0);
  void promote_fsal();
  void clear_fsal();
  void set_absorber_quiet(bool quiet);
  /**
   * Bind solprop's boundary monitor (SEP 21): its four time weights, row-major
   * `(4, n_t)`, and its columns' quadrature by mode (empty for unit weights). From
   * here on each split-step finish adds what it takes to an accumulator, which
   * `monitor_reading` drains, and keeps the energies of the power it found.
   */
  void bind_monitor(const std::vector<double>& weights,
                    const std::vector<double>& column_weights);
  void unbind_monitor() noexcept;
  /**
   * The bound monitor's reading of the accepted state, over every column: `sum_t P`,
   * the four weighted sums `sum_t w_k P`, what the split collar took since the last
   * reading, and `sum_t P` and the two guards' and the collar's sums of the power the
   * last step's split found (zeros before the first such step).
   */
  [[nodiscard]] std::vector<double> monitor_reading();
  /**
   * The last accepted step's split collar sums, read without draining anything (SEP
   * 52 section 5.2's `AcceptRecord`): what its split took, then `sum_t P` and the two
   * guards' and the collar's sums of the power it found, from the masked field before
   * the split; none without a bound monitor and a split collar.
   */
  [[nodiscard]] std::optional<std::array<double, 5>> split_sums();
  /**
   * Bind the split collar's walk-off bucket of each frequency bin, by mode
   * `(n_modes, n_omega)`, `count` buckets (solprop #440): from here on
   * `monitor_reading` also returns the state's energy per bucket, the fastest first.
   */
  void bind_occupancy(const std::vector<unsigned char>& buckets, std::size_t count);
  /** Whether the bound problem takes solprop SEP 8's crystal route. */
  [[nodiscard]] bool crystal() const noexcept;
  /** The crystal route's name in a refusal, as solprop's `route_name` gives its kind:
      "plane-wave crystal" (one column), "line crystal" (`n_y = 1`) or "Cartesian
      crystal"; refused by name on another route. */
  [[nodiscard]] std::string_view crystal_route_name() const;
  /**
   * The crystal route's statistics (solprop SEP 8 section 6.5). `crystal_weights`
   * binds a plan's `K = epsilon_0 c / 2` and its bin weights `(n_omega)`, s, as given
   * (solprop's `fourier.energy_weights`: never re-derived here), which the energy, the
   * monitor and the account read from then on; a call with the weights already bound
   * copies nothing. Each reading below is of the committed state.
   * `crystal_energy`: `K sum w_c w_b |a|^2` over every sample. `crystal_sums`: the
   * `parts` of `CrystalSums` at the given bin weights and regions (rows `x_lo, x_hi,
   * y_lo, y_hi` on the tables' `q`). `crystal_monitor_power`: the boundary monitor's
   * cycle-averaged power `P(t)`, `(n_t)`, with no `epsilon_0 c`.
   * `crystal_analytic_flux`: `epsilon_0 c max_t P`. Each is refused by name on
   * another route.
   */
  void crystal_weights(double intensity_factor, std::span<const double> bin_weights);
  [[nodiscard]] double crystal_energy();
  [[nodiscard]] CrystalSums crystal_sums(std::uint64_t parts,
                                         std::span<const double> bin_weights,
                                         std::span<const double> regions);
  [[nodiscard]] std::vector<double> crystal_monitor_power();
  [[nodiscard]] double crystal_analytic_flux();
  /**
   * The crystal route's absorbed-energy account (solprop SEP 8 section 6.6):
   * `crystal_account_bind` keeps it (`kept`, the plan holds `absorbed_energy`) or not
   * for the next load, which starts it at zero, or, after `crystal_account_restore`,
   * continues the resumed start's record; `crystal_absorber_powers` is the two
   * absorbers' powers at the committed state, node collar first;
   * `crystal_absorbed_energy` the account's `[node_collar, temporal]` and
   * `crystal_account` its record's numbers, which any later load (a probe's included)
   * starts again at zero: a record is read before one.
   */
  void crystal_account_bind(bool kept);
  /** Keep a resumed start's account record for the next load to continue
      (`Workspace::start`, between the bind and the load). */
  void crystal_account_restore(const CrystalAccount& account);
  [[nodiscard]] std::array<double, 2> crystal_absorber_powers();
  [[nodiscard]] std::array<double, 2> crystal_absorbed_energy() const;
  [[nodiscard]] CrystalAccount crystal_account() const;
  /** The crystal route's tables (`CrystalTablesView`), read on the host; refused by
      name on another route. */
  [[nodiscard]] CrystalTablesView crystal_tables() const;
  /** The crystal route's pass counts (`CrystalCounters`), zero on another route. */
  [[nodiscard]] CrystalCounters crystal_counters() const noexcept;
  /** Form the crystal route's propagators element by element (`on`) or as the build
      forms them, for a test that compares the two forms on one host build. */
  void crystal_scalar_propagators(bool on);
  /**
   * The crystal route's time-domain, real-space and mask statistics (solprop SEP 8
   * section 6.5), each a host copy of the workspace's device views at the committed
   * state (rows with their count, `CrystalRows`), refused before a load and on
   * another route. Each reading is one device-to-host copy into the returned
   * vector's own storage, on the workspace's execution space, fenced: no Kokkos view
   * is allocated (a statistics evaluation reads these). The binds take a run's plan
   * (each of a start's plans in turn) and allocate what it asks of their part; a plan
   * that asks nothing of a part leaves it as it is. A bind of a plan that asks one of
   * its part's statistics first binds the plan's `K` and bin weights
   * (`crystal_weights`), so that no reading waits for an evaluation to set them.
   * `crystal_unbind_statistics`, at a run's start before its
   * binds, forgets what the last start's plans asked of the time-domain part (which
   * rows a reading forms, and the windows), so that a run neither reads an earlier
   * run's windows nor forms rows no plan of its own asks for; the views stay. The
   * real-space part holds views alone, which a reading fills for the plan that reads
   * it, and the mask part nothing but its pass count: neither has more to forget.
   *
   * `crystal_power_rows`: the time-domain power rows `(2 + 1 + 2 n_windows, n_t)`
   * row-major, W/m^2 times the column weight's unit summed over the columns (so W,
   * W/m or W/m^2 by the grid): branch 0, branch 1, the total of the summed field,
   * then each window's two branch rows, window-major. `crystal_on_axis_rows`: the
   * four rows `(4, n_omega)` row-major at `x = y = 0`, `E_x, E_y, Z0 H_y, -Z0 H_x`,
   * V/m per bin. `crystal_on_axis_power`: `(n_t)`, the two pairs' summed
   * `Re(z(E_p) conj(z(Z0 H_p')))` over the coarse samples, V^2/m^2, no `K`.
   * `crystal_node_partials`: `(n_nodes, 3)` row-major, the free route's slots: 0 the
   * signed fluence `dt sum_t K I`, J/m^2 (the clamped profile over its maximum once
   * the plane's moments have run), 1 `max_t K I`, W/m^2, 2 `K dt sum_t |E| |G|`,
   * J/m^2. `crystal_node_field`: the complex node field the node pass forms, `(3,
   * stride)` row-major, a row a component volume of the source's scratch: its first
   * `n_omega n_y n_x` values the volume `(n_omega, n_y, n_x)` row-major and
   * flattened, then the scratch's padding to its aligned stride (a column's field at
   * node `(x, y)` is `exp(+i (q_x x + q_y y)) / (n_x n_y)` times its amplitude): for
   * tests of the node field's phase and the transverse transform's direction.
   * `crystal_mask_sums`: `[below, above, off, on]`, the class sums of the mask's pass,
   * no ratio. `crystal_passes`: the passes since the last load.
   * `plane_fluence_moments`: the plane's fluence moments over the node partials' slot
   * 0, which it leaves scaled for `plane_fluence_trace` (the lowest value, its node,
   * the bound on the largest magnitude, the largest value, the count of values that
   * aren't finite, then the scaled sum and its x and y index moments).
   */
  void crystal_unbind_statistics();
  void crystal_bind_time_domain(const statistics::Plan& plan);
  void crystal_bind_real_space(const statistics::Plan& plan);
  [[nodiscard]] CrystalRows<double> crystal_power_rows();
  [[nodiscard]] CrystalRows<Complex> crystal_on_axis_rows();
  [[nodiscard]] std::vector<double> crystal_on_axis_power();
  [[nodiscard]] CrystalRows<double> crystal_node_partials();
  [[nodiscard]] CrystalRows<Complex> crystal_node_field();
  [[nodiscard]] std::array<double, 4> crystal_mask_sums();
  [[nodiscard]] std::array<double, plane_moment_slots> plane_fluence_moments();
  [[nodiscard]] CrystalPasses crystal_passes() const;
  /** The crystal route's field map `F_E` as the source holds it on the device, copied
      to the host: `(n_modes, 3, 2, n_omega)` row-major, index `((column * 3 +
      component) * 2 + branch) * n_omega + bin`, the lowered table's own values. */
  [[nodiscard]] std::vector<double> crystal_field_map() const;
  /** The rows the crystal monitor's plans transform (`CrystalMonitorPlans`). */
  [[nodiscard]] CrystalMonitorPlans crystal_monitor_plans() const;
  [[nodiscard]] double quadrature_error() const;
  [[nodiscard]] double quadrature_peak();
  /** Keep the last low-storage step's stiffness indicator, started at `z` over `dz`, if
      it is the largest since the last read (solprop SEP 24 section 6.3). */
  void note_stiffness(double z, double dz);
  /** The largest stiffness indicator since the last read, with its step's start and
      length, then reset; NaNs where none was formed. */
  [[nodiscard]] std::array<double, 3> stiffness_peak();
  [[nodiscard]] std::string synthesis_provider() const;
  [[nodiscard]] std::string projection_provider() const;
  [[nodiscard]] std::string gemm_shape_policy() const;
  [[nodiscard]] std::size_t response_team_size() const noexcept;
  [[nodiscard]] std::vector<Complex> field_to_host() const;
  /** The field into `destination`, of the field's size: one copy from the space. */
  void field_to_host(std::span<Complex> destination) const;
  /** The committed field where the host can read it in place, `columns * n_omega`
      elements in row-major order, after the state's work is fenced; null where the
      memory space is not host-accessible. A reader that passes it through the host
      adds its bytes with `count_to_host` (solprop SEP 47 section 5.4). */
  [[nodiscard]] const Complex* host_field() const;
  /** Count `bytes` read out of the state by a host reader of `host_field`. */
  void count_to_host(std::size_t bytes) const noexcept;
  /** What the transverse edge's reading sums with (solprop SEP 44). */
  void bind_edge(const std::vector<double>& faces, const std::vector<double>& clip,
                 const std::vector<double>& totals,
                 const std::vector<double>& synthesis, std::size_t first_row);
  /** The bytes through this state's crossings since it was built, each way. */
  [[nodiscard]] CrossedBytes crossed_bytes() const noexcept;
  /** The edge's region sums and each mode's energy, where the state lives. */
  /** A requested collar's lines, whose strip and current a reading then forms. */
  void bind_edge_lines(const EdgeLines& lines);
  EdgeNumbers edge_reading(bool faces, bool whole, bool totals, bool strip,
                           bool current);
  /** The threads a large crossing takes (`crossing.hpp`), from solprop's budget. */
  void set_crossing_workers(std::size_t workers) noexcept;
  [[nodiscard]] std::vector<Complex> stage_to_host(std::size_t stage) const;
  void stage_to_host(std::size_t stage, std::span<Complex> destination) const;
  /**
   * The last evaluation's projected polarisation spectrum on the fine rule, or on the
   * embedded one (finishing SEP 6's dispersive products there first), a diagnostic.
   */
  [[nodiscard]] std::vector<Complex> projected_to_host(bool coarse);
  /** How SEP 6's dispersive response runs: empty without it. */
  [[nodiscard]] std::map<std::string, bool> dispersive_path() const;
  /** The crystal pass's host node blocks (`CrystalSource::node_blocks`): `fused` (0
      or 1), `block` and `buffers`; empty off the crystal route. */
  [[nodiscard]] std::map<std::string, std::size_t> crystal_node_blocks() const;
  [[nodiscard]] std::map<std::string, std::size_t> memory_ledger() const;
  [[nodiscard]] CpuSizing execution_sizing() const;
  /** The CPU execution record the workspace's pools choose widths by. */
  [[nodiscard]] const CpuExecution& cpu_execution() const;
  /** The workspace's FFT planning, with what its planning found. */
  [[nodiscard]] const FftPlanning& fft_planning() const;
  [[nodiscard]] double planning_seconds() const noexcept;
  [[nodiscard]] double raman_planning_seconds() const noexcept;
  [[nodiscard]] std::string raman_fft_provider() const;
  [[nodiscard]] std::map<std::string, int> raman_fft_tasks() const;
  [[nodiscard]] std::size_t raman_kernel_transforms() const noexcept;
  [[nodiscard]] bool fsal_ready() const noexcept;
  /** Whether the bound problem carries a transverse index profile (solprop SEP 57). */
  [[nodiscard]] bool profiled() const noexcept;
  [[nodiscard]] std::size_t rk_source_evaluations() const noexcept;
  /** On-axis row scans made so far (`axis_populations`), cumulative. */
  [[nodiscard]] std::size_t axis_scans() const noexcept;
  [[nodiscard]] bool closed() const noexcept;
  void close() noexcept;
  /**
   * A host source (solprop SEP 49 section 6.2): from here on each stage source is
   * `source`'s evaluation of the lab-frame field, the state's own response passes not
   * run, and the stage's finish its collar, absorber and propagator alone. Its two
   * host rows are allocated here, once, and listed in the memory ledger. Refused on a
   * device build and for anything but one real column off the general and separable
   * routes; null unbinds.
   */
  void bind_host_source(std::shared_ptr<HostSource> source);
  /** The bound host source, or null. */
  [[nodiscard]] HostSource* host_source() const noexcept;
  /** The next host evaluation's position, m, and purpose, which the engine sets. */
  void host_evaluation(double z, HostPurpose purpose) noexcept;
  /** A test hook (solprop issue #129): `fault` runs, once, as the next Adams source
      evaluation starts, a trial's with its prediction in the state; empty disarms. */
  void arm_source_fault(std::function<void()> fault) noexcept;

private:
  /** `function(workspace, arguments...)` inside the workspace's CPU team scope
      (`CpuTeamScope`); defined and used in src/general/state.cpp alone, so that no unit
      outside src/general/ sees the workspace class. */
  template <class Function, class... Arguments>
  decltype(auto) with_team(Function function, Arguments&&... arguments) const;

  std::unique_ptr<GeneralWorkspace> workspace_;
};

} // namespace solprop_native
