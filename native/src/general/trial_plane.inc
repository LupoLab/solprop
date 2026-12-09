// SPDX-FileCopyrightText: 2026 John C. Travers and contributors
//
// SPDX-License-Identifier: GPL-3.0-or-later

// solprop SEP 57's transverse index profile in the march: the phase plane, an event
// the march applies to the committed state (phase_plane), and the remainder's passes
// in a stage (separable_remainder_core on the Cartesian and line grids,
// remainder_gather on the radial grid), as solprop's reference forms them
// (`numpy_ref.planes.IndexPlanes`).
//
// A plane takes the state to real space, multiplies each point and active bin by
// `exp(-i kappa (a u + b g))`, formed inside the multiplication (one sine and cosine an
// element, SEP 57 section 6.3 rule 2), takes it back and masks it as after a step. The
// radial transform to real space is the inverse of the projection, held, not the
// synthesis: a constant phase is then exactly a constant.
//
// Part of trial.cpp's translation unit (included there, in order; never
// compiled alone).

namespace {

// A plane's weights `(a, b)` on `u` and `g` (`numpy_ref.planes.plane_weights`): a
// unit's end planes `(delta/3, 0)`, its middle `(4 delta/3, delta^3/9)`.
std::pair<double, double> plane_weights(const int kind, const double delta) {
  // `march::PlaneKind::middle`.
  constexpr int middle = 1;
  if (kind == middle)
    return {4.0 * delta / 3.0, std::pow(delta, 3.0) / 9.0};
  return {delta / 3.0, 0.0};
}

// One element's phase factor `exp(-i kappa x)`: `e^{Im kappa x} (cos, -sin)(Re kappa
// x)`, its magnitude exactly one on a lossless bin.
KOKKOS_INLINE_FUNCTION Complex plane_factor(const Complex kappa, const double x) {
  double cosine = 0.0;
  double sine = 0.0;
  cosine_sine(kappa.real() * x, cosine, sine);
  const double magnitude = flow_magnitude(kappa.imag() * x);
  return {magnitude * cosine, -(magnitude * sine)};
}

#if !defined(KOKKOS_ENABLE_CUDA) && !defined(KOKKOS_ENABLE_HIP)
// The factors of `count` elements (at most `stage_block`) from their `x` and the parts
// of their `kappa`, each function one pass of the vector maths (solprop ADR-059); the
// magnitudes exactly one where every bin of the block is lossless.
void plane_factors(const double* x, const double* real, const double* imag,
                   const std::size_t count, double* cosine, double* sine) {
  double angle[stage_block];
  double growth[stage_block];
  double magnitude[stage_block];
  bool lossy = false;
  for (std::size_t k = 0; k < count; ++k) {
    angle[k] = real[k] * x[k];
    growth[k] = imag[k] * x[k];
    lossy = lossy || imag[k] != 0.0;
  }
  vmath::sincos(angle, sine, cosine, count);
  if (!lossy)
    return;
  vmath::exp(growth, magnitude, count);
  for (std::size_t k = 0; k < count; ++k) {
    cosine[k] *= magnitude[k];
    sine[k] *= magnitude[k];
  }
}
#endif

} // namespace

void GeneralWorkspace::phase_plane(const int kind, const double delta) {
  if (!problem_.profile.enabled)
    throw std::logic_error("this native state carries no transverse index profile");
  if (!initialized_)
    throw std::logic_error("no initial field has been loaded");
  if (kind < 0 || kind > 2 || !(delta > 0.0) || !std::isfinite(delta))
    throw std::invalid_argument("a phase plane needs its kind and a positive interval");
  const Kokkos::Profiling::ScopedRegion region("solprop_native.profile.plane");
  const auto [weight, gradient] = plane_weights(kind, delta);
  const auto u = profile_u_;
  const auto g = profile_g_;
  const auto kappa = profile_wavenumber_;
  const auto n = problem_.dims.n_omega;
  const auto n_pol = problem_.dims.n_pol_state;
  if (problem_.separable_geometry()) {
    // The state to real space in the transverse scratch (ifft2), each plane `(omega,
    // polarisation)` of nodes multiplied, and back (fft2): nothing of the state's size
    // beyond the stage's own scratch (SEP 57 section 6.3, rule 1).
    separable_load_current();
    const auto scratch = transverse_;
    const auto nodes = problem_.dims.n_nodes;
#if !defined(KOKKOS_ENABLE_CUDA) && !defined(KOKKOS_ENABLE_HIP)
    if constexpr (vmath::vectorised) {
      // A work item is a block of a plane's nodes, contiguous in the scratch.
      const std::size_t blocks = (nodes + stage_block - 1) / stage_block;
      launch::parallel_for(
          "solprop_native.profile.plane_separable",
          Kokkos::RangePolicy<ExecutionSpace>(execution_space_, 0, n * n_pol * blocks),
          KOKKOS_LAMBDA(const std::size_t item) {
            const std::size_t plane = item / blocks;
            const std::size_t first = (item % blocks) * stage_block;
            const std::size_t count =
                nodes - first < stage_block ? nodes - first : stage_block;
            const Complex wave = kappa(plane / n_pol);
            if (wave == Complex{})
              return;
            double x[stage_block];
            double real[stage_block];
            double imag[stage_block];
            double cosine[stage_block];
            double sine[stage_block];
            for (std::size_t k = 0; k < count; ++k) {
              x[k] = weight * u(first + k) + gradient * g(first + k);
              real[k] = wave.real();
              imag[k] = wave.imag();
            }
            plane_factors(x, real, imag, count, cosine, sine);
            Complex* cells = scratch.data() + plane * nodes + first;
            for (std::size_t k = 0; k < count; ++k)
              cells[k] *= Complex(cosine[k], -sine[k]);
          });
    } else
#endif
    {
      cartesian_for(
          "solprop_native.profile.plane_separable", execution_space_, n * n_pol, nodes,
          KOKKOS_LAMBDA(const std::size_t plane, const std::size_t node) {
            const Complex wave = kappa(plane / n_pol);
            if (wave != Complex{})
              scratch.data()[plane * nodes + node] *=
                  plane_factor(wave, weight * u(node) + gradient * g(node));
          });
    }
    transverse_forward();
    const auto current = current_;
    const auto index = register_index();
    crossing_for(
        "solprop_native.profile.plane_output", execution_space_, problem_.n_columns(),
        n, KOKKOS_LAMBDA(const std::size_t column, const std::size_t omega) {
          current(column, omega) = scratch.data()[index.cell(column, omega)];
        });
  } else {
    // The radial state to real space by the inverse of the projection, into the
    // gathered-input buffer (free between steps), multiplied, and back by the
    // projection; each a real matrix on the interleaved parts of the bins.
    using Interleaved = Kokkos::View<double**, Layout, MemorySpace,
                                     Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    const auto width = 2 * n_pol * n;
    const Interleaved state(reinterpret_cast<double*>(current_.data()),
                            problem_.dims.n_modes, width);
    const Interleaved real_space(reinterpret_cast<double*>(profile_input_.data()),
                                 problem_.dims.n_nodes, width);
    engine_gemm(execution_space_, profile_inverse_, state, real_space, 0.0);
    const auto rows = profile_input_;
#if !defined(KOKKOS_ENABLE_CUDA) && !defined(KOKKOS_ENABLE_HIP)
    if constexpr (vmath::vectorised) {
      // A work item is a block of one row's bins, contiguous in the row.
      const std::size_t blocks = (n + stage_block - 1) / stage_block;
      launch::parallel_for(
          "solprop_native.profile.plane_radial",
          Kokkos::RangePolicy<ExecutionSpace>(execution_space_, 0,
                                              problem_.n_columns() * blocks),
          KOKKOS_LAMBDA(const std::size_t item) {
            const std::size_t column = item / blocks;
            const std::size_t first = (item % blocks) * stage_block;
            const std::size_t count = n - first < stage_block ? n - first : stage_block;
            const std::size_t node = column / n_pol;
            const double point = weight * u(node) + gradient * g(node);
            double x[stage_block];
            double real[stage_block];
            double imag[stage_block];
            double cosine[stage_block];
            double sine[stage_block];
            for (std::size_t k = 0; k < count; ++k) {
              x[k] = point;
              real[k] = kappa(first + k).real();
              imag[k] = kappa(first + k).imag();
            }
            plane_factors(x, real, imag, count, cosine, sine);
            for (std::size_t k = 0; k < count; ++k)
              if (kappa(first + k) != Complex{})
                rows(column, first + k) *= Complex(cosine[k], -sine[k]);
          });
    } else
#endif
    {
      cartesian_for(
          "solprop_native.profile.plane_radial", execution_space_, problem_.n_columns(),
          n, KOKKOS_LAMBDA(const std::size_t column, const std::size_t omega) {
            const Complex wave = kappa(omega);
            const std::size_t node = column / n_pol;
            if (wave != Complex{})
              rows(column, omega) *=
                  plane_factor(wave, weight * u(node) + gradient * g(node));
          });
    }
    engine_gemm(execution_space_, profile_forward_, real_space, state, 0.0);
  }
  mask(current_);
  execution_space_.fence("solprop_native phase plane");
}

void GeneralWorkspace::remainder_gather() {
  // The stage's input on its own bins, in the fine spectrum's scale; the column factor
  // undoes the scale (`profile_factor_`).
  const auto fine = fine_spectrum_;
  const auto crop = crop_index_;
  const auto input = profile_input_;
  const auto n = problem_.dims.n_omega;
  cartesian_for(
      "solprop_native.profile.remainder_gather", execution_space_, problem_.n_columns(),
      n, KOKKOS_LAMBDA(const std::size_t column, const std::size_t index) {
        input(column, index) = fine(column, crop(index));
      });
  using Interleaved = Kokkos::View<double**, Layout, MemorySpace,
                                   Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
  const auto width = 2 * problem_.dims.n_pol_state * n;
  const Interleaved source(reinterpret_cast<double*>(profile_input_.data()),
                           problem_.dims.n_modes, width);
  const Interleaved mixed(reinterpret_cast<double*>(profile_mixed_.data()),
                          problem_.dims.n_modes, width);
  engine_gemm(execution_space_, profile_matrix_, source, mixed, 0.0);
}

void GeneralWorkspace::separable_remainder_core() {
  // `-i kappa u E` at each node and active bin, between the transverse pair; zero off
  // the band. The column factor and the return to the interaction picture are the
  // finish's (`separable_finish_transform`).
  const Kokkos::Profiling::ScopedRegion region("solprop_native.free.remainder_core");
  transverse_inverse();
  const auto index = register_index();
  const auto scratch = transverse_;
  const auto u = profile_u_;
  const auto kappa = profile_wavenumber_;
  cartesian_for(
      "solprop_native.free.remainder_spectrum", execution_space_, problem_.n_columns(),
      problem_.dims.n_omega,
      KOKKOS_LAMBDA(const std::size_t column, const std::size_t omega) {
        const Complex wave = kappa(omega);
        const double shape = u(index.mode(column));
        Complex& cell = scratch.data()[index.cell(column, omega)];
        cell = wave == Complex{}
                   ? Complex{}
                   : cell * Complex(shape * wave.imag(), -(shape * wave.real()));
      });
  transverse_forward();
}
