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
// `CrystalContraction` (a chunk's samples in place, with or without the cubic).
//
// Functions: `require_crystal_source` refuses a problem the pass cannot execute.
//
// Conventions: the field map is `(n_modes, 3, 2, n_omega)` real, a state column is
// `mode * 2 + branch`, the laboratory tensor's columns are xx, yy, zz, yz, xz, xy
// (another order than general_modal.hpp's pair entries, whose helpers are not shared),
// and a node is the column `y * n_x + x`. The pass applies one scale, `1 / n_t`, as it
// packs a node's spectrum onto the fine grid; the stage input carries `1 / (n_x n_y)`
// and the prefactor the crop scale, so nothing is applied on the way back. Every
// transform is unnormalised.

#include "solprop_native/problem/problem.hpp"
#include "solprop_native/runtime/cpu_execution.hpp"
#include "solprop_native/runtime/execution.hpp"
#include "solprop_native/transforms/fft_plan.hpp"

#include <KokkosFFT.hpp>
#include <Kokkos_Core.hpp>

#include <array>
#include <cstddef>
#include <map>
#include <memory>
#include <string>

namespace solprop_native {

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
 * the transverse extents, the node chunk, the crop, the time window and the tables at
 * their extents, finite.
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
 * Every View and plan is allocated at construction and in `plan`; `evaluate`
 * allocates nothing.
 */
class CrystalSource {
public:
  using ComplexView2 = Kokkos::View<Complex**, Layout, MemorySpace>;
  using ComplexView3 = Kokkos::View<Complex***, Layout, MemorySpace>;
  using RealView2 = Kokkos::View<double**, Layout, MemorySpace>;
  using IndexView = Kokkos::View<std::size_t*, Layout, MemorySpace>;

  /** Check the problem, then allocate and upload every View; `plan` follows. */
  explicit CrystalSource(const Problem& problem);
  ~CrystalSource();
  CrystalSource(const CrystalSource&) = delete;
  CrystalSource& operator=(const CrystalSource&) = delete;
  CrystalSource(CrystalSource&&) = delete;
  CrystalSource& operator=(CrystalSource&&) = delete;

  /** Create the temporal pair (with the short last chunk's) and, for more than one
      node, the transverse pair. On a device the transverse plans' work area allocated
      here is not in `memory_ledger`: the caller counts it, so a workspace calls `plan`
      inside its own device-growth window (as it does its other plans). */
  void plan();
  /** The node pass on the scratch, in place. */
  void evaluate();

  /** The scratch: three component volumes, `3 * stride` values. */
  [[nodiscard]] const ComplexView& scratch() const noexcept { return scratch_; }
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
      `crystal_node_buffers`, `crystal_tables`; bytes. Plan-time memory (the plans and
      a device's transverse work area) is not among them. */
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
  bool cubic_{}, planned_{};
  QuadraticContraction quadratic_;
  CubicContraction cubic_term_;
  // The owner's record (`Problem::cpu_execution`), copied at construction.
  CpuExecutionPool kernel_pool_, fft_pool_;
  ExecutionSpace kernels_, response_, tail_response_, transforms_, tail_transforms_,
      transverse_space_;
  ComplexView scratch_, transform_work_;
  std::array<ComplexView3, crystal_components> components_;
  RealView field_map_, time_window_;
  IndexView crop_, gaps_;
  ComplexView2 spectrum_, tail_spectrum_;
  RealView2 time_, tail_time_;
  std::unique_ptr<InversePlan> inverse_, tail_inverse_;
  std::unique_ptr<ForwardPlan> forward_, tail_forward_;
  std::unique_ptr<TransversePlan> transverse_forward_, transverse_inverse_;
};

} // namespace solprop_native
