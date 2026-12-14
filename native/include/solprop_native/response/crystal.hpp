// SPDX-FileCopyrightText: 2026 John C. Travers and contributors
//
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

// The node pass of solprop's crystal route on the native backend (SEP 8 section 6.7):
// the twin of `solprop.backends.numpy_ref.crystal_pass.CrystalPass.polarisation` on a
// field grid. From the three laboratory components of the field at the stored
// transverse columns it forms the quadratic polarisation `2 eps0 d (Ex^2, Ey^2, Ez^2,
// 2 Ey Ez, 2 Ex Ez, 2 Ex Ey)` and, when the coefficient is not zero, the isotropic Kerr
// term `eps0 chi3 (E.E) E` at the nodes on the fine time grid, times the fine grid's
// time window, and returns their cropped spectra at the stored columns.
//
// Types: `CrystalSource` owns the route's field map, the three-component scratch, the
// node-chunk buffers and the transforms; `CrystalCells` addresses the scratch. The
// pointwise kernels are named functors, so that the workspace's unit can launch them as
// well (a device lambda instantiated in two object files can call a null function):
// `CrystalSynthesis` (two branches to three components through the field map),
// `CrystalProjection` (three components to two branches through the same map),
// `QuadraticContraction` and `CubicContraction` (one time sample) and
// `CrystalContraction` (a chunk's samples in place, with or without the cubic); for the
// in-stage absorbers' term (SEP 8 section 6.5), `CrystalAbsorberPack`,
// `CrystalAbsorberRate`, `CrystalAbsorberCrop` and `CrystalCollar`; for the split-step
// temporal absorber, `CrystalSplitFactor`, `CrystalSplitPack` and `CrystalSplitApply`
// (its crop is `CrystalAbsorberCrop` without the collar).
//
// Functions: `require_crystal_source` refuses a problem the pass cannot execute.
//
// Conventions: the field map is `(n_modes, 3, 2, n_omega)` real, a state column is
// `mode * 2 + branch`, the laboratory tensor's columns are xx, yy, zz, yz, xz, xy
// (another order than general_modal.hpp's pair entries, whose helpers are not shared),
// and a node is the column `y * n_x + x`. The pass applies one scale, `1 / n_t`, as it
// packs a node's spectrum onto the fine grid; the stage input carries `1 / (n_x n_y)`
// and the prefactor the crop scale, so nothing is applied on the way back. The
// absorbers' term packs with `1 / n_to` instead (it has no pad scale), its input
// carries `1 / (n_x n_y)` too, and nothing is applied after. The split step packs
// with `1 / n_t` on the coarse grid, its input carries `1 / (n_x n_y)`, and nothing is
// applied after. Every transform is unnormalised.

#include "solprop_native/problem/problem.hpp"
#include "solprop_native/runtime/cpu_execution.hpp"
#include "solprop_native/runtime/execution.hpp"
#include "solprop_native/transforms/fft_plan.hpp"

#include <KokkosFFT.hpp>
#include <Kokkos_Core.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>

namespace solprop_native {

/** Which parts of the in-stage absorbers' term `CrystalSource::evaluate_absorber`
    forms: both (the stage's term, the sum formed as one pass), the node collar's
    `-0.5 * node_rate(node) * a` alone, or the in-stage temporal absorber's
    `-0.5 * fine(t) * a` alone. A choice among the existing parts made on the host; no
    part's arithmetic changes with it. */
enum class AbsorberChannel : std::uint8_t { both, node_collar, temporal };

/** The laboratory components x, y, z. */
inline constexpr std::size_t crystal_components = 3;
/** The state's polarisation branches per column. */
inline constexpr std::size_t crystal_branches = 2;
/** The columns of the laboratory tensor `d`: xx, yy, zz, yz, xz, xy. */
inline constexpr std::size_t crystal_voigt = 6;
/** Complex values a component volume's start is aligned to (64 bytes), so that one
    transverse plan runs on each of the three volumes with the same alignment. */
inline constexpr std::size_t crystal_component_alignment = 4;

/**
 * Refuse a crystal problem this pass cannot execute, naming the field and its value.
 *
 * Called by the constructor before any allocation: the group enabled on a field grid,
 * the transverse extents, the node chunk; under the split step an even `n_t` with
 * `n_omega = n_t / 2 + 1` (its pack fills the whole coarse spectrum from the stored
 * bins), an `absorber.coarse` of `n_t` finite values and the bytes of its rows; from
 * the extents alone, the bytes of the scratch and of the absorber volumes (under either
 * absorber scheme); the crop, the time window and the tables at their extents, finite;
 * and the in-stage absorbers' rates the constructor reads: `node_rate` empty or one
 * finite value a node, an in-stage temporal absorber's `absorber.fine` of `n_to` finite
 * values, and `absorber.in_stage` beside either in-stage absorber.
 */
void require_crystal_source(const Problem& problem);

/** The three-component scratch: component `k`'s volume `(n_omega, n_y, n_x)`, x
    fastest, starts at `k * stride`. */
struct CrystalCells {
  ComplexView values;
  std::size_t stride{}, plane{};
  KOKKOS_INLINE_FUNCTION Complex& operator()(const std::size_t component,
                                             const std::size_t omega,
                                             const std::size_t node) const {
    return values(component * stride + omega * plane + node);
  }
};

/**
 * The laboratory components of a column from its two branches:
 * `E_k = scale * sum_j F[c, k, j, omega] a_j` into the scratch at the column's node.
 *
 * `store` writes one (column, bin) from its branch values; `operator()` reads them from
 * `lab`, `(n_modes * 2, n_omega)` with row `mode * 2 + branch`.
 */
struct CrystalSynthesis {
  ConstRealView field_map;
  Kokkos::View<const Complex**, Layout, MemorySpace> lab;
  CrystalCells cells;
  std::size_t n_omega{};
  double scale{};

  KOKKOS_INLINE_FUNCTION void store(const std::size_t column, const std::size_t omega,
                                    const Complex first, const Complex second) const {
    for (std::size_t component = 0; component < crystal_components; ++component) {
      const std::size_t row =
          (column * crystal_components + component) * crystal_branches;
      const double f0 = field_map(row * n_omega + omega);
      const double f1 = field_map((row + 1) * n_omega + omega);
      cells(component, omega, column) = scale * (f0 * first + f1 * second);
    }
  }
  KOKKOS_INLINE_FUNCTION void operator()(const std::size_t column,
                                         const std::size_t omega) const {
    store(column, omega, lab(column * crystal_branches, omega),
          lab(column * crystal_branches + 1, omega));
  }
};

/**
 * A column's branches from its laboratory components: `sum_k F[c, k, j, omega] P_k`,
 * the transpose of the synthesis with the same real map (SEP 8 section 4.3), zero off
 * the sample mask where the map is.
 *
 * `value` forms one (column, branch, bin); `operator()` writes both branches of a
 * (column, bin) into `out`, laid out as `CrystalSynthesis::lab`.
 */
struct CrystalProjection {
  ConstRealView field_map;
  CrystalCells cells;
  Kokkos::View<Complex**, Layout, MemorySpace> out;
  std::size_t n_omega{};

  [[nodiscard]] KOKKOS_INLINE_FUNCTION Complex value(const std::size_t column,
                                                     const std::size_t branch,
                                                     const std::size_t omega) const {
    const auto map = [&](const std::size_t component) {
      return field_map(
          ((column * crystal_components + component) * crystal_branches + branch) *
              n_omega +
          omega);
    };
    Complex sum = map(0) * cells(0, omega, column);
    sum += map(1) * cells(1, omega, column);
    sum += map(2) * cells(2, omega, column);
    return sum;
  }
  KOKKOS_INLINE_FUNCTION void operator()(const std::size_t column,
                                         const std::size_t omega) const {
    out(column * crystal_branches, omega) = value(column, 0, omega);
    out(column * crystal_branches + 1, omega) = value(column, 1, omega);
  }
};

/**
 * The quadratic polarisation at one time sample, solprop's `contract_quadratic`:
 * `P_i = (sum_j d[i, j] p_j) * 2 eps0` with the products
 * `p = (Ex^2, Ey^2, Ez^2, 2 Ey Ez, 2 Ex Ez, 2 Ex Ey)`, in C/m^2 from V/m and m/V.
 */
struct QuadraticContraction {
  /** `d` row-major `(3, 6)`, columns xx, yy, zz, yz, xz, xy, in m/V. */
  double d[crystal_components * crystal_voigt]{};
  /** `2 eps0`, F/m. */
  double factor{};

  KOKKOS_INLINE_FUNCTION void
  operator()(const double (&field)[crystal_components],
             double (&polarisation)[crystal_components]) const {
    const double x = field[0];
    const double y = field[1];
    const double z = field[2];
    // The factor two of an off-diagonal product is exact, so its place moves no bit.
    const double products[crystal_voigt] = {
        x * x, y * y, z * z, 2.0 * (y * z), 2.0 * (x * z), 2.0 * (x * y)};
    for (std::size_t i = 0; i < crystal_components; ++i) {
      const double* row = d + i * crystal_voigt;
      double sum = row[0] * products[0];
      for (std::size_t j = 1; j < crystal_voigt; ++j)
        sum += row[j] * products[j];
      polarisation[i] = sum * factor;
    }
  }
};

/**
 * The isotropic Kerr term at one time sample, added into a polarisation, solprop's
 * `contract_cubic` with `out`: `E.E` summed x, y, z, scaled by `eps0 chi3`, times each
 * component.
 */
struct CubicContraction {
  /** `eps0 chi3`, F m / V^2. */
  double factor{};

  KOKKOS_INLINE_FUNCTION void
  operator()(const double (&field)[crystal_components],
             double (&polarisation)[crystal_components]) const {
    double squared = field[0] * field[0];
    squared += field[1] * field[1];
    squared += field[2] * field[2];
    squared *= factor;
    for (std::size_t k = 0; k < crystal_components; ++k)
      polarisation[k] += squared * field[k];
  }
};

/**
 * A chunk's polarisation in time, in place over its field: at (node, sample) the three
 * rows `k * count + node` hold E_k on entry and `w(t) P_k` on return, with P the
 * quadratic term plus, for `Cubic`, the Kerr term. The instantiation without the cubic
 * is the one a problem with `chi3 == 0` runs: it forms no Kerr term at all.
 */
template <bool Cubic> struct CrystalContraction {
  Kokkos::View<double**, Layout, MemorySpace> time;
  ConstRealView window;
  QuadraticContraction quadratic;
  CubicContraction cubic;
  std::size_t count{};

  KOKKOS_INLINE_FUNCTION void operator()(const std::size_t node,
                                         const std::size_t sample) const {
    const double field[crystal_components] = {
        time(node, sample), time(count + node, sample), time(2 * count + node, sample)};
    double polarisation[crystal_components];
    quadratic(field, polarisation);
    if constexpr (Cubic)
      cubic(field, polarisation);
    const double weight = window(sample);
    for (std::size_t k = 0; k < crystal_components; ++k)
      time(k * count + node, sample) = polarisation[k] * weight;
  }
};

/**
 * The in-stage absorber term's pack (`CrystalSource::evaluate_absorber`): a chunk's
 * node spectra from the two branch volumes onto the fine grid, row `j * count + node`
 * taking branch j, each coarse bin times `scale` (`1 / n_to`, the inverse transform's
 * missing normalisation: the term has no pad scale), every fine bin past the coarse
 * ones zeroed. The crop is the leading fine bins (`require_crystal_source`), so fine
 * bin `omega` is coarse bin `omega`.
 */
struct CrystalAbsorberPack {
  Kokkos::View<Complex**, Layout, MemorySpace> spectrum;
  CrystalCells cells;
  std::size_t first{}, count{}, n_omega{};
  double scale{};

  KOKKOS_INLINE_FUNCTION void operator()(const std::size_t row,
                                         const std::size_t bin) const {
    spectrum(row, bin) = bin < n_omega
                             ? scale * cells(row / count, bin, first + row % count)
                             : Complex{};
  }
};

/** The temporal absorber on a chunk's fine time rows, in place: each sample times its
    field factor `-0.5 * rate(t)` (`factor`, n_to): the rate is a power rate, the rows
    amplitudes. */
struct CrystalAbsorberRate {
  Kokkos::View<double**, Layout, MemorySpace> time;
  ConstRealView factor;

  KOKKOS_INLINE_FUNCTION void operator()(const std::size_t row,
                                         const std::size_t sample) const {
    time(row, sample) *= factor(sample);
  }
};

/** A chunk's timed term back into the branch volumes at its nodes, cropped to the
    coarse bins with no scale. With a collar (`collared`) the node's own term,
    `-0.5 * node_rate(node)` (`collar`, n_nodes) times the untransformed spectrum still
    in the volume, is added (the node rate commutes with the temporal transforms). */
struct CrystalAbsorberCrop {
  Kokkos::View<Complex**, Layout, MemorySpace> spectrum;
  CrystalCells cells;
  ConstRealView collar;
  std::size_t first{}, count{};
  bool collared{};

  KOKKOS_INLINE_FUNCTION void operator()(const std::size_t row,
                                         const std::size_t omega) const {
    const std::size_t node = first + row % count;
    Complex& cell = cells(row / count, omega, node);
    const Complex timed = spectrum(row, omega);
    cell = collared ? collar(node) * cell + timed : timed;
  }
};

/** The collar alone, with no temporal absorber: at row `branch * n_omega + omega` and
    node, the branch volume's value times `-0.5 * node_rate(node)` (`factor`). */
struct CrystalCollar {
  CrystalCells cells;
  ConstRealView factor;
  std::size_t n_omega{};

  KOKKOS_INLINE_FUNCTION void operator()(const std::size_t row,
                                         const std::size_t node) const {
    Complex& cell = cells(row / n_omega, row % n_omega, node);
    cell = factor(node) * cell;
  }
};

/** The split's field factor on the coarse grid, formed from one step's `dz`:
    `factor(t) = exp(-0.5 * rate(t) * dz)` (`rate` and `factor`, n_t): the rate is a
    power rate, the state amplitudes. */
struct CrystalSplitFactor {
  ConstRealView rate;
  RealView factor;
  double dz{};

  KOKKOS_INLINE_FUNCTION void operator()(const std::size_t sample) const {
    factor(sample) = Kokkos::exp(-0.5 * rate(sample) * dz);
  }
};

/** The split's pack: a chunk's node spectra from the two branch volumes onto the coarse
    spectrum rows, row `j * count + node` taking branch j, each bin times `scale`
    (`1 / n_t`, the inverse transform's missing normalisation). Every coarse bin is a
    stored bin (`n_omega = n_t / 2 + 1`, `require_crystal_source`), so every bin of the
    row is written. */
struct CrystalSplitPack {
  Kokkos::View<Complex**, Layout, MemorySpace> spectrum;
  CrystalCells cells;
  std::size_t first{}, count{};
  double scale{};

  KOKKOS_INLINE_FUNCTION void operator()(const std::size_t row,
                                         const std::size_t bin) const {
    spectrum(row, bin) = scale * cells(row / count, bin, first + row % count);
  }
};

/** The split on a chunk's coarse time rows, in place: each sample times its factor
    (`factor`, n_t, `CrystalSplitFactor`). */
struct CrystalSplitApply {
  Kokkos::View<double**, Layout, MemorySpace> time;
  ConstRealView factor;

  KOKKOS_INLINE_FUNCTION void operator()(const std::size_t row,
                                         const std::size_t sample) const {
    time(row, sample) *= factor(sample);
  }
};

/**
 * The crystal route's node pass on one stage's field.
 *
 * `scratch()` holds the three laboratory components at the stored columns, already
 * scaled by `1 / (n_x n_y)` (as `CrystalSynthesis` with that scale writes them);
 * `evaluate` replaces them with the cropped spectra of the windowed polarisation at the
 * same columns: the backward transverse transform to the nodes (none for one node),
 * then per chunk of nodes the pack onto the fine spectrum with `1 / n_t` (the bins
 * outside the crop zeroed each chunk), the complex-to-real transform, the contraction
 * and window in place, the real-to-complex transform and the crop, and last the
 * forward transverse transform (none for one node). A short last chunk takes its own
 * plans over the leading rows.
 *
 * The in-stage absorbers' term (SEP 8 section 6.5), `evaluate_absorber`, runs on two
 * branch volumes of its own, addressed as the scratch, beside it: the backward
 * transverse transform, then either the collar alone (each node's value times
 * `-0.5 * node_rate(node)`) or per chunk of nodes the pack onto the fine spectrum with
 * `1 / n_to`, the complex-to-real transform, the product with `-0.5 * fine(t)`, the
 * real-to-complex transform and the crop, plus the collar's part of the untransformed
 * spectrum; last the forward transverse transform. The temporal pair reuses the node
 * pass's buffers, their first `2 * count` rows, with plans of its own over them; the
 * transverse plans are the node pass's.
 *
 * The split-step temporal absorber (SEP 8 section 6.5), `apply_split`, runs on the
 * same branch volumes once per accepted step: the backward transverse transform, then
 * per chunk of nodes the pack onto the coarse spectrum with `1 / n_t`, the
 * complex-to-real transform, the product with `exp(-0.5 * coarse(t) * dz)`, the
 * real-to-complex transform and the copy back; last the forward transverse transform.
 * Its rows, plans, rate and factor are its own; the node collar does not act there.
 *
 * Every View and plan is allocated at construction and in `plan`; `evaluate`,
 * `evaluate_absorber` and `apply_split` allocate nothing.
 */
class CrystalSource {
public:
  using ComplexView2 = Kokkos::View<Complex**, Layout, MemorySpace>;
  using ComplexView3 = Kokkos::View<Complex***, Layout, MemorySpace>;
  using RealView2 = Kokkos::View<double**, Layout, MemorySpace>;
  using IndexView = Kokkos::View<std::size_t*, Layout, MemorySpace>;
  /** A sample mask on the device, one byte a (row, bin), row-major. */
  using ConstMaskView = Kokkos::View<const unsigned char*, Layout, MemorySpace>;

  /** Check the problem, then allocate and upload every View; `plan` follows. */
  explicit CrystalSource(const Problem& problem);
  ~CrystalSource();
  CrystalSource(const CrystalSource&) = delete;
  CrystalSource& operator=(const CrystalSource&) = delete;
  CrystalSource(CrystalSource&&) = delete;
  CrystalSource& operator=(CrystalSource&&) = delete;

  /** Create the temporal pair (with the short last chunk's), for more than one node
      the transverse pair, and last, with an in-stage temporal absorber, the absorber
      term's own temporal pair over the leading two-branch rows (with the short last
      chunk's). On a device the work areas allocated here (the transverse plans', and
      a row plan's split rows) are not in `memory_ledger`: the caller counts them, so a
      workspace calls `plan` inside its own device-growth window (as it does its other
      plans). */
  void plan();
  /** The node pass on the scratch, in place. */
  void evaluate();
  /** The in-stage absorbers' term, in place on the absorber volumes. In: both branches'
      laboratory amplitudes at the stored columns times `1 / (n_x n_y)`. Out: the term
      at the stored columns, no scale left to apply, not yet masked. `channel` chooses
      which absorbers' parts are formed (`AbsorberChannel`): the stage passes none, so
      both; the absorbed-energy account asks for each alone. Needs the channel's
      absorber: a collar or an in-stage temporal absorber, either for `both`. */
  void evaluate_absorber(AbsorberChannel channel = AbsorberChannel::both);

  /** The split's factor on the absorber volumes, in place. In: both branches at the
      stored columns times `1 / (n_x n_y)`, zero off M. Out: the stored columns after
      `exp(-0.5 * coarse(t) * dz)` at every node, no scale left to apply, not yet
      masked. The factor is formed from this call's `dz`; nothing is kept between calls.
      Needs the split step. */
  void apply_split(double dz);

  /** Whether the temporal absorber acts as a split step: `absorber.split_step`. */
  [[nodiscard]] bool split() const noexcept { return split_; }
  /** Whether the absorber volumes are held: `absorber.in_stage || absorber.split_step`.
      Not the reference's `absorbing` (in-stage only): the split step uses them too. */
  [[nodiscard]] bool holds_absorber_volumes() const noexcept { return absorbing_; }
  /** Whether the temporal absorber acts inside each stage:
      `crystal.temporal_in_stage`. */
  [[nodiscard]] bool in_stage_temporal() const noexcept { return temporal_; }
  /** Whether a node collar acts: any `crystal.node_rate` entry is not zero. */
  [[nodiscard]] bool collar() const noexcept { return collar_; }
  /** The two branch volumes `(n_omega, n_y, n_x)`, x fastest, branch j at
      `j * stride`: the scratch's addressing. Empty unless `holds_absorber_volumes()`;
      allocated on the plane wave too (one node, no transverse pair). */
  [[nodiscard]] CrystalCells absorber_cells() const noexcept {
    return {.values = absorber_, .stride = stride_, .plane = plane_};
  }

  /** The scratch: three component volumes, `3 * stride` values. */
  [[nodiscard]] const ComplexView& scratch() const noexcept { return scratch_; }
  /** The field map `F_E` on the device, `(n_modes, 3, 2, n_omega)` real, index
      `((column * 3 + component) * 2 + branch) * n_omega + bin`: the lowered table's
      own values, for the statistics' kernels (the host copy is released at upload). */
  [[nodiscard]] ConstRealView field_map() const noexcept { return field_map_; }
  /** The mask's class sums (solprop SEP 8 section 6.5) of the state in the scratch, as
      `synthesise` left it: `[below, above, off, on]`, no ratio. `admitted` is the
      sample mask, `(2 n_modes, n_omega)` bytes, a row per state column `mode * 2 +
      branch` (both branches hold the mode's row); `column_weight` each mode's column
      weight `(n_modes)`. Both on the device, the workspace's. Not built: refused. */
  [[nodiscard]] std::array<double, 4> mask_sums(const ConstMaskView& admitted,
                                                const ConstRealView& column_weight);
  /** The scratch's addressing. */
  [[nodiscard]] CrystalCells cells() const noexcept {
    return {.values = scratch_, .stride = stride_, .plane = plane_};
  }
  /** The synthesis from `lab` into the scratch at `scale` (`1 / (n_x n_y)` for a
      stage's input), for a caller's own launch. */
  [[nodiscard]] CrystalSynthesis
  synthesis(const Kokkos::View<const Complex**, Layout, MemorySpace>& lab,
            double scale) const;
  /** The projection of the scratch into `out`, for a caller's own launch. */
  [[nodiscard]] CrystalProjection projection(const ComplexView2& out) const;
  /** `1 / (n_x n_y)`, the stage input's scale. */
  [[nodiscard]] double inverse_area_count() const noexcept { return inverse_area_; }
  /** Whether the Kerr term is formed: `chi3` is not zero. */
  [[nodiscard]] bool cubic() const noexcept { return cubic_; }
  /** The chunk's fine time rows, `(3 * node_chunk, n_to)`: row `k * count + node`. */
  [[nodiscard]] const RealView2& node_time() const noexcept { return time_; }
  /** The chunk's fine spectra, `(3 * node_chunk, n_to / 2 + 1)`, laid out as the time
      rows. */
  [[nodiscard]] const ComplexView2& node_spectrum() const noexcept { return spectrum_; }

  /** Persistent allocations made at construction, by row: `crystal_scratch`,
      `crystal_node_buffers`, `crystal_tables` (with the absorbers' factors and the
      split's rate and factor), `crystal_absorber` (the two branch volumes) and
      `crystal_split_rows`; bytes. Plan-time memory (the plans, a device's transverse
      work area and its row plans' work rows) is not among them: the workspace counts
      it as its plans' growth. */
  [[nodiscard]] std::map<std::string, std::size_t> memory_ledger() const;
  /** The same rows, all zero, for a problem that does not take the route. */
  [[nodiscard]] static std::map<std::string, std::size_t> empty_ledger();
  [[nodiscard]] CpuSizing execution_sizing() const {
    auto result = kernel_pool_.sizing();
    result.merge(fft_pool_.sizing());
    return result;
  }

  // The stages of `evaluate`, and the synthesis and projection over every column. NVCC
  // extended lambdas require their enclosing member functions to be public.
  /** Write the scratch from `lab` at `1 / (n_x n_y)`. */
  void synthesise(const Kokkos::View<const Complex**, Layout, MemorySpace>& lab);
  /** Project the scratch into `out`. */
  void project(const ComplexView2& out);
  void transverse(KokkosFFT::Direction direction);
  /** The source's transverse transform on `volume`, a component volume of the
      scratch's shape and alignment `(n_omega, n_y, n_x)` outside the scratch, in place,
      unnormalised. Not built: refused. */
  void transverse(const ComplexView3& volume, KokkosFFT::Direction direction);
  void pack(std::size_t first, std::size_t count);
  void to_time(std::size_t count);
  void contract(std::size_t count);
  void to_frequency(std::size_t count);
  void crop(std::size_t first, std::size_t count);

private:
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
  // As the free route: a device splits a few long real rows (`RealRowPlan`), and its
  // transverse plans share one work area.
  using InversePlan = RealRowPlan<ExecutionSpace, ComplexView2, RealView2>;
  using ForwardPlan = RealRowPlan<ExecutionSpace, RealView2, ComplexView2>;
  using TransversePlan = KokkosFFT::DynPlan<ExecutionSpace, ComplexView3, ComplexView3>;
#else
  using InversePlan = KokkosFFT::Plan<ExecutionSpace, ComplexView2, RealView2>;
  using ForwardPlan = KokkosFFT::Plan<ExecutionSpace, RealView2, ComplexView2>;
  using TransversePlan = KokkosFFT::Plan<ExecutionSpace, ComplexView3, ComplexView3, 2>;
#endif

  std::size_t n_omega_{}, n_t_{}, n_to_{}, n_x_{}, n_y_{}, nodes_{}, chunk_{};
  std::size_t plane_{}, stride_{};
  double inverse_area_{}, pack_scale_{};
  bool cubic_{}, planned_{}, absorbing_{}, temporal_{}, collar_{}, split_{};
  QuadraticContraction quadratic_;
  CubicContraction cubic_term_;
  // The owner's record (`Problem::cpu_execution`), copied at construction.
  CpuExecutionPool kernel_pool_, fft_pool_;
  ExecutionSpace kernels_, response_, tail_response_, transforms_, tail_transforms_,
      transverse_space_;
  // The absorber term's spaces: its rate kernel and its temporal pair, for a full chunk
  // and the short last one.
  ExecutionSpace absorber_response_, absorber_tail_response_, absorber_transforms_,
      absorber_tail_transforms_;
  ComplexView scratch_, transform_work_;
  std::array<ComplexView3, crystal_components> components_;
  RealView field_map_, time_window_;
  IndexView crop_, gaps_;
  ComplexView2 spectrum_, tail_spectrum_;
  RealView2 time_, tail_time_;
  std::unique_ptr<InversePlan> inverse_, tail_inverse_;
  std::unique_ptr<ForwardPlan> forward_, tail_forward_;
  std::unique_ptr<TransversePlan> transverse_forward_, transverse_inverse_;
  // The absorber volumes, their transverse views, the field factors `-0.5 * rate` of
  // the temporal absorber (n_to) and the collar (n_nodes), and the temporal pair's rows
  // and plans: the node buffers' first `2 * chunk` and `2 * tail` rows.
  ComplexView absorber_;
  std::array<ComplexView3, crystal_branches> absorber_volumes_;
  RealView temporal_factor_, collar_factor_;
  ComplexView2 absorber_spectrum_, absorber_tail_spectrum_;
  RealView2 absorber_time_, absorber_tail_time_;
  std::unique_ptr<InversePlan> absorber_inverse_, absorber_tail_inverse_;
  std::unique_ptr<ForwardPlan> absorber_forward_, absorber_tail_forward_;
  // The split step's: its rate kernel and temporal pair's spaces (a full chunk and the
  // short last one), the coarse rate and the factor (n_t), and its rows, `(2 * chunk,
  // n_t / 2 + 1)` complex and `(2 * chunk, n_t)` real, with the leading `2 * tail` rows
  // and their plans for a short last chunk.
  ExecutionSpace split_response_, split_tail_response_, split_transforms_,
      split_tail_transforms_;
  RealView split_rate_, split_factor_;
  ComplexView2 split_spectrum_, split_tail_spectrum_;
  RealView2 split_time_, split_tail_time_;
  std::unique_ptr<InversePlan> split_inverse_, split_tail_inverse_;
  std::unique_ptr<ForwardPlan> split_forward_, split_tail_forward_;
  // The absorber term's temporal plans over `rows` leading rows of the node buffers.
  void plan_absorber_rows(std::size_t rows, ExecutionSpace& space,
                          ComplexView2& spectrum, RealView2& time,
                          std::unique_ptr<InversePlan>& inverse,
                          std::unique_ptr<ForwardPlan>& forward);
  // The split's temporal plans over its rows (a full chunk's, or the leading rows of a
  // short last chunk).
  void plan_split_rows(ExecutionSpace& space, const ComplexView2& spectrum,
                       const RealView2& time, std::unique_ptr<InversePlan>& inverse,
                       std::unique_ptr<ForwardPlan>& forward);
  void absorber_transverse(KokkosFFT::Direction direction);
  void absorber_chunk(std::size_t first, std::size_t count, bool collared);
  void split_chunk(std::size_t first, std::size_t count);
};

} // namespace solprop_native
