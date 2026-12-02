// SPDX-FileCopyrightText: 2026 John C. Travers and contributors
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The far-field pass of solprop SEP 23, implemented (far_field.hpp): a request's slot
// layout (`far_field_layout`) and band count (`far_field_band_count`), and
// `FarFieldPass` -- `run` checks the request's aperture and region tables and drives
// the two stages, `accumulate` (a team per band over its columns in ascending order,
// the team's threads over frequency) and `finish` (the bands summed in order and the
// constant factors applied); `axis_spectrum` reads the on-axis amplitude's spectrum
// from the partials; and the byte counts of the memory ledger.

#include "solprop_native/response/far_field.hpp"

#include "solprop_native/runtime/launch.hpp"
#include "solprop_native/runtime/refuse.hpp"

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <stdexcept>
#include <utility>
#include <vector>

namespace solprop_native {

namespace {

// The most rows a request may carry, solprop's `MAX_APERTURES` and `MAX_REGIONS`.
constexpr std::size_t max_rows = 16;

// Bytes the exact weights' build may hold in one batch of 2-D transforms.
constexpr std::size_t exact_build_budget = std::size_t{64} << 20U;

RealView sized(const char* label, const std::size_t count) {
  return count == 0 ? RealView{} : RealView(label, count);
}

// Whether a table entry is an integer code from zero to `last`.
bool is_code(const double value, const int last) {
  return value >= 0.0 && value <= static_cast<double>(last) &&
         value == std::trunc(value);
}

} // namespace

FarFieldLayout far_field_layout(const std::uint64_t flags,
                                const std::size_t n_apertures,
                                const std::size_t n_regions, const std::size_t n_pol) {
  FarFieldLayout layout;
  layout.collected = (flags & far_field_collected) != 0 ? 0 : -1;
  if ((flags & far_field_amplitude) != 0)
    layout.amplitude = layout.collected == 0 ? 1 : 0;
  layout.stride = (layout.collected == 0 ? 1 : 0) +
                  (layout.amplitude >= 0 ? 4 * static_cast<long>(n_pol) : 0);
  long slots = 0;
  const auto place = [&slots](long& first, const long count) {
    first = count != 0 ? slots : -1;
    slots += count;
  };
  place(layout.beam, (flags & far_field_beam) != 0 ? 1 : 0);
  place(layout.absorbed, (flags & far_field_absorbed) != 0
                             ? static_cast<long>(far_field_absorbed_channels)
                             : 0);
  place(layout.regions,
        (flags & far_field_regions) != 0 ? static_cast<long>(n_regions) : 0);
  place(layout.apertures, layout.stride * static_cast<long>(n_apertures));
  place(layout.axis, (flags & far_field_axis) != 0 ? 4 * static_cast<long>(n_pol) : 0);
  layout.n_slots = static_cast<std::size_t>(slots);
  return layout;
}

std::size_t far_field_band_count(const std::size_t n_x, const std::size_t n_y,
                                 const std::size_t n_slots, const std::size_t n_omega) {
  if (n_x == 0 || n_y == 0 || n_slots == 0 || n_omega == 0)
    throw std::invalid_argument("the far-field bands need positive extents");
  const std::size_t columns = n_x * n_y;
  const std::size_t unit = n_y > 1 ? n_x : far_field_line_block;
  const std::size_t units = (columns + unit - 1) / unit;
  const std::size_t admitted = far_field_band_budget / (8 * n_slots * n_omega);
  return std::max<std::size_t>(1, std::min(units, admitted));
}

FarFieldPass::FarFieldPass(const Problem& problem, ExecutionSpace execution)
    : execution_(std::move(execution)), n_x_(problem.spatial.n_x),
      n_y_(problem.spatial.n_y), n_omega_(problem.dims.n_omega),
      n_pol_(problem.dims.n_pol_state), n_t_(problem.dims.n_t), dt_(problem.grid.dt),
      envelope_(problem.dims.family == FieldFamily::envelope) {
  if (!problem.free_geometry() || problem.spatial.k_x.size() != n_x_ ||
      problem.spatial.k_y.size() != n_y_)
    throw std::invalid_argument(
        "the far-field pass needs a Cartesian or line grid and its column axes");
  for (const double value : problem.spatial.k_x)
    if (!std::isfinite(value))
      throw std::invalid_argument("spatial_k_x must be finite");
  for (const double value : problem.spatial.k_y)
    if (!std::isfinite(value))
      throw std::invalid_argument("spatial_k_y must be finite");
  k_x_ = RealView("solprop_native.far_field.k_x", n_x_);
  k_y_ = RealView("solprop_native.far_field.k_y", n_y_);
  const auto host_x = Kokkos::create_mirror_view(k_x_);
  const auto host_y = Kokkos::create_mirror_view(k_y_);
  for (std::size_t index = 0; index < n_x_; ++index)
    host_x(index) = problem.spatial.k_x[index];
  for (std::size_t index = 0; index < n_y_; ++index)
    host_y(index) = problem.spatial.k_y[index];
  Kokkos::deep_copy(execution_, k_x_, host_x);
  Kokkos::deep_copy(execution_, k_y_, host_y);
  if (problem.spatial.far_field_slots != 0) {
    const auto slots = problem.spatial.far_field_slots;
    const auto bands = far_field_band_count(n_x_, n_y_, slots, n_omega_);
    partials_ = RealView("solprop_native.far_field.partials", bands * slots * n_omega_);
  }
  overflow_ =
      Kokkos::View<int, Layout, MemorySpace>("solprop_native.far_field.overflow");
  prepare_exact(problem);
  if (problem.spatial.far_field_exact != 0)
    size_exact(problem.spatial.far_field_exact);
  execution_.fence("solprop_native far-field axes");
}

void FarFieldPass::prepare_exact(const Problem& problem) {
  // The positive grid spacing on each axis: entry 1 of an FFT-order axis, whose sign
  // is that of the negative Nyquist frequency on a two-sample axis (SEP 53, R5).
  step_x_ = n_x_ > 1 ? std::abs(problem.spatial.k_x[1]) : 0.0;
  step_y_ = n_y_ > 1 ? std::abs(problem.spatial.k_y[1]) : 0.0;
  if (problem.grid.active_mask.size() != n_omega_ ||
      problem.grid.omega.size() != n_omega_)
    return;
  // The live bins: active, at positive frequency, where the scale is positive and the
  // state is not masked to zero.
  live_.clear();
  live_slot_.assign(n_omega_, n_omega_);
  for (std::size_t bin = 0; bin < n_omega_; ++bin)
    if (problem.grid.active_mask[bin] != 0U && problem.grid.omega[bin] > 0.0) {
      live_slot_[bin] = live_.size();
      live_.push_back(bin);
    }
  n_live_ = live_.size();
}

void FarFieldPass::size_exact(const std::size_t rows) {
  if (rows > max_rows)
    throw std::invalid_argument("at most 16 exact apertures");
  if (n_x_ < 2 || n_y_ < 2 || n_x_ % 2 != 0 || n_y_ % 2 != 0)
    throw std::invalid_argument(
        "exact apertures need a plane of even transverse sample counts");
  if (!(step_x_ > 0.0) || !(step_y_ > 0.0) || live_slot_.size() != n_omega_)
    throw std::invalid_argument(
        "exact apertures need the grid's axes, active mask and frequencies");
  n_exact_ = rows;
  exact_key_.clear();
  if (live_index_.size() != n_omega_) {
    live_index_ = BinView("solprop_native.far_field.live_index", n_omega_);
    const auto host_index = Kokkos::create_mirror_view(live_index_);
    for (std::size_t bin = 0; bin < n_omega_; ++bin)
      host_index(bin) = live_slot_[bin];
    Kokkos::deep_copy(execution_, live_index_, host_index);
  }
  if (n_live_ == 0)
    return;
  if (live_bins_.size() != n_live_) {
    live_bins_ = BinView("solprop_native.far_field.live_bins", n_live_);
    const auto host_bins = Kokkos::create_mirror_view(live_bins_);
    for (std::size_t entry = 0; entry < n_live_; ++entry)
      host_bins(entry) = live_[entry];
    Kokkos::deep_copy(execution_, live_bins_, host_bins);
  }
  const std::size_t columns = n_x_ * n_y_;
  exact_ = RealView("solprop_native.far_field.exact", columns * n_exact_ * n_live_);
  // The build's batch of 2-D transforms, bounded at 64 MiB.
  const std::size_t batch = std::clamp<std::size_t>(
      exact_build_budget / (sizeof(Complex) * columns), 1, n_live_ * n_exact_);
  if (batch != exact_batch_ || !exact_plan_) {
    exact_batch_ = batch;
    exact_plan_.reset();
    exact_buffer_ =
        ComplexView3("solprop_native.far_field.exact_buffer", exact_batch_, n_y_, n_x_);
    exact_plan_ = std::make_unique<ExactPlan>(execution_, exact_buffer_, exact_buffer_,
                                              KokkosFFT::Direction::backward,
                                              KokkosFFT::axis_type<2>{-2, -1});
  }
}

std::size_t FarFieldPass::partial_bytes() const noexcept {
  return partials_.size() * sizeof(double);
}

std::size_t FarFieldPass::exact_bytes() const noexcept {
  return exact_.size() * sizeof(double) +
         (live_bins_.size() + live_index_.size()) * sizeof(std::size_t);
}

std::size_t FarFieldPass::exact_build_bytes() const noexcept {
  return exact_buffer_.size() * sizeof(Complex);
}

std::size_t FarFieldPass::table_bytes() const noexcept {
  return (k_x_.size() + k_y_.size() + tables_.size() + packed_.size()) * sizeof(double);
}

FarFieldPass::~FarFieldPass() { execution_.fence(); }

std::vector<double> FarFieldPass::run(const std::uint64_t flags,
                                      const std::vector<double>& apertures,
                                      const int exponent,
                                      const std::vector<double>& regions,
                                      const double intensity_factor,
                                      const ComplexView2& field, const Inputs& inputs) {
  if (flags == 0 || (flags & ~far_field_flags) != 0)
    throw std::invalid_argument("invalid far-field statistic flags");
  if (!std::isfinite(intensity_factor) || intensity_factor <= 0.0)
    throw std::invalid_argument("the far-field intensity factor must be positive");
  if (exponent != 1 && exponent != 2)
    throw std::invalid_argument("invalid aperture weighting exponent");
  const std::size_t row = far_field_aperture_constants + n_omega_;
  if (apertures.size() % row != 0 || regions.size() % 4 != 0)
    throw std::invalid_argument("aperture rows must hold their constants and n_omega "
                                "values, and region rows 4");
  const std::size_t n_apertures = apertures.size() / row;
  const std::size_t n_regions = regions.size() / 4;
  if (n_apertures > max_rows || n_regions > max_rows)
    throw std::invalid_argument("at most 16 apertures and 16 regions");
  if ((flags & (far_field_collected | far_field_amplitude)) != 0 && n_apertures == 0)
    throw std::invalid_argument("the aperture statistics need at least one aperture");
  for (std::size_t index = 0; index < apertures.size(); ++index) {
    const double value = apertures[index];
    const bool scale = index % row >= far_field_aperture_constants;
    if (!std::isfinite(value) || (scale && value < 0.0))
      throw std::invalid_argument("aperture tables must be finite, scales nonnegative");
  }
  std::size_t n_exact = 0;
  for (std::size_t index = 0; index < n_apertures; ++index) {
    const double profile = apertures[index * row + far_field_profile];
    const double shape = apertures[index * row + far_field_shape];
    if (!is_code(profile, far_field_exact))
      throw std::invalid_argument("invalid aperture profile code");
    if (static_cast<int>(profile) == far_field_exact) {
      if (static_cast<int>(shape) != far_field_circle)
        throw std::invalid_argument("an exact aperture is a circle");
      ++n_exact;
    }
    if (!is_code(shape, far_field_half_plane_y_lt))
      throw std::invalid_argument("invalid aperture shape code");
    if (static_cast<int>(shape) >= far_field_half_plane_x_ge &&
        static_cast<int>(profile) == far_field_supergauss)
      throw std::invalid_argument("a half-plane has no supergauss profile");
  }
  for (const double value : regions)
    if (std::isnan(value))
      throw std::invalid_argument("region edges must not be NaN");
  const bool apertures_asked =
      (flags & (far_field_collected | far_field_amplitude)) != 0;
  if (apertures_asked && n_exact > n_exact_) {
    // A run's request with more exact rows than the problem's own (RunRequest.for_run):
    // the table grows here, outside any trial step, as the band partials do.
    execution_.fence("solprop_native far-field exact resize");
    size_exact(n_exact);
  }
  if (!inputs.launch.empty() &&
      (inputs.launch.extent(0) != field.extent(0) ||
       inputs.launch.extent(1) != field.extent(1) ||
       inputs.frame.extent(0) != n_omega_ || !std::isfinite(inputs.distance)))
    throw std::invalid_argument(
        "the launch field, its frame or its distance is invalid");
  if (field.extent(0) != n_x_ * n_y_ * n_pol_ || field.extent(1) != n_omega_ ||
      inputs.weights.extent(0) != n_x_ * n_y_ ||
      inputs.on_axis.extent(0) != n_x_ * n_y_ || inputs.omega.extent(0) != n_omega_ ||
      inputs.user_rate.extent(0) != n_omega_ || inputs.active.extent(0) != n_omega_)
    throw std::invalid_argument(
        "the far-field state or its inputs have the wrong shape");
  const auto layout = far_field_layout(flags, n_apertures, n_regions, n_pol_);
  if (layout.n_slots == 0)
    return {};
  const auto n_bands = far_field_band_count(n_x_, n_y_, layout.n_slots, n_omega_);
  const auto needed = n_bands * layout.n_slots * n_omega_;
  // Spectral rows (beam, regions, collected, the apertures' axes, the axis), then
  // the absorbed powers.
  std::size_t spectral =
      (layout.beam >= 0 ? 1U : 0U) + (layout.regions >= 0 ? n_regions : 0) +
      (layout.collected >= 0 ? n_apertures : 0) +
      (layout.amplitude >= 0 ? n_apertures : 0) + (layout.axis >= 0 ? 1U : 0U);
  const std::size_t packed_size =
      spectral * n_omega_ + (layout.absorbed >= 0 ? far_field_absorbed_channels : 0);
  const std::size_t table_size = apertures.size() + regions.size();
  if (partials_.size() < needed || tables_.size() < table_size ||
      packed_.size() < packed_size) {
    execution_.fence("solprop_native far-field resize");
    if (partials_.size() < needed)
      partials_ = RealView("solprop_native.far_field.partials", needed);
    if (tables_.size() < table_size) {
      tables_ = sized("solprop_native.far_field.tables", table_size);
      host_tables_ = Kokkos::create_mirror_view(tables_);
    }
    if (packed_.size() < packed_size) {
      packed_ = sized("solprop_native.far_field.packed", packed_size);
      host_packed_ = Kokkos::create_mirror_view(packed_);
    }
  }
  bool shared = n_apertures > 0;
  for (std::size_t index = 0; index < apertures.size(); ++index)
    host_tables_(index) = apertures[index];
  for (std::size_t index = 0; index < regions.size(); ++index)
    host_tables_(apertures.size() + index) = regions[index];
  // The image's distance from the origin is evaluated once per element when every
  // aperture shares its distance and scale row, and the radius too when they are all
  // circles and share a centre: the same strict expression on the same inputs, so every
  // hard-edge decision is the general path's exactly.
  bool one_distance = shared;
  bool circles = true;
  for (std::size_t index = 0; index < n_apertures; ++index) {
    circles = circles && static_cast<int>(apertures[index * row + far_field_shape]) ==
                             far_field_circle;
    if (index == 0)
      continue;
    for (std::size_t column = far_field_distance; column < row; ++column)
      one_distance =
          one_distance && apertures[index * row + column] == apertures[column];
    for (const std::size_t constant : {far_field_centre_x, far_field_centre_y})
      shared = shared && apertures[index * row + constant] == apertures[constant];
  }
  shared = shared && one_distance && circles;
  if (table_size != 0)
    Kokkos::deep_copy(execution_, tables_, host_tables_);
  if (apertures_asked && n_exact != 0 && n_live_ != 0) {
    // The exact weights depend on the exact rows' centres, radii and scale rows only:
    // built at the first request that needs them and again only when those change.
    std::vector<double> key;
    for (std::size_t index = 0; index < n_apertures; ++index) {
      if (static_cast<int>(apertures[index * row + far_field_profile]) !=
          far_field_exact)
        continue;
      key.push_back(static_cast<double>(index));
      for (const std::size_t constant :
           {far_field_centre_x, far_field_centre_y, far_field_half_width})
        key.push_back(apertures[index * row + constant]);
      key.insert(key.end(),
                 apertures.begin() +
                     static_cast<long>(index * row + far_field_aperture_constants),
                 apertures.begin() + static_cast<long>((index + 1) * row));
    }
    if (key != exact_key_) {
      build_exact(n_apertures);
      exact_key_ = std::move(key);
    }
  }
  const bool subtracting = !inputs.launch.empty() && apertures_asked;
  if (subtracting)
    Kokkos::deep_copy(execution_, overflow_, 0);
  accumulate(layout, n_bands, n_apertures, n_regions, exponent,
             Sharing{.centre = shared, .distance = one_distance, .circles = circles},
             field, inputs);
  finish(layout, n_bands, n_apertures, n_regions, intensity_factor, packed_size);
  Kokkos::deep_copy(execution_, host_packed_, packed_);
  int overflowed = 0;
  if (subtracting)
    Kokkos::deep_copy(execution_, overflowed, overflow_);
  execution_.fence("solprop_native far-field statistics boundary");
  if (overflowed != 0)
    // solprop SEP 53 (R3): a gain bin's flow over the distance from the launch is not
    // representable, so N is not; refused before anything is published.
    throw BackendRefusal(
        "the launch field carried by the linear flow over " +
        std::to_string(inputs.distance) +
        " m overflows binary64 on an active bin (a gain medium): apertures with "
        "field='nonlinear' cannot form the nonlinear part there");
  return {host_packed_.data(), host_packed_.data() + packed_size};
}

void FarFieldPass::axis_spectrum(const bool closed, const ComplexView2& spectrum) {
  const auto layout = far_field_layout(far_field_axis, 0, 0, n_pol_);
  const auto n_bands = far_field_band_count(n_x_, n_y_, layout.n_slots, n_omega_);
  const auto partials = partials_;
  const auto n = n_omega_;
  const auto slots = layout.n_slots;
  const auto first = static_cast<std::size_t>(layout.axis) + (closed ? 2 * n_pol_ : 0);
  const auto n_t = static_cast<double>(n_t_);
  const bool envelope = envelope_;
  launch::parallel_for(
      "solprop_native.far_field.axis_spectrum", Range2(execution_, {0, 0}, {n_pol_, n}),
      KOKKOS_LAMBDA(const std::size_t pol, const std::size_t bin) {
        double real = 0.0;
        double imag = 0.0;
        for (std::size_t band = 0; band < n_bands; ++band) {
          real += partials((band * slots + first + 2 * pol) * n + bin);
          imag += partials((band * slots + first + 2 * pol + 1) * n + bin);
        }
        const double scale = (envelope || bin == 0 || bin + 1 == n ? 1.0 : 2.0) / n_t;
        spectrum(pol, bin) = scale * Complex(real, imag);
      });
}

void FarFieldPass::build_exact(const std::size_t n_apertures) {
  const auto tables = tables_;
  const auto exact = exact_;
  const auto buffer = exact_buffer_;
  const auto live_bins = live_bins_;
  const std::size_t row = far_field_aperture_constants + n_omega_;
  const std::size_t n_x = n_x_;
  const std::size_t n_y = n_y_;
  const std::size_t columns = n_x * n_y;
  const std::size_t n_exact = n_exact_;
  const std::size_t n_live = n_live_;
  const std::size_t batch = exact_batch_;
  // The grid's centred positions x_l = (l - n/2) dx, dx = 2 pi / (n dk), which on an
  // even grid are also the centred lags (solprop SEP 53 section 4.3).
  const double dx = 2.0 * std::numbers::pi / (static_cast<double>(n_x) * step_x_);
  const double dy = 2.0 * std::numbers::pi / (static_cast<double>(n_y) * step_y_);
  const double norm = 1.0 / (static_cast<double>(columns) * step_x_ * step_y_);
  Kokkos::Array<std::size_t, max_rows> rows{};
  std::size_t found = 0;
  for (std::size_t index = 0; index < n_apertures; ++index)
    if (static_cast<int>(host_tables_(index * row + far_field_profile)) ==
        far_field_exact)
      rows[found++] = index;
  const std::size_t n_used = found;
  const std::size_t pairs = n_live * n_used;
  for (std::size_t first = 0; first < pairs; first += batch) {
    const std::size_t count = std::min(batch, pairs - first);
    launch::parallel_for(
        "solprop_native.far_field.exact_transform",
        Range2(execution_, {0, 0}, {batch, columns}),
        KOKKOS_LAMBDA(const std::size_t entry, const std::size_t column) {
          const std::size_t iy = column / n_x;
          const std::size_t ix = column % n_x;
          if (entry >= count) {
            buffer(entry, iy, ix) = Complex{};
            return;
          }
          const std::size_t pair = first + entry;
          const std::size_t aperture = rows[pair % n_used];
          const std::size_t constants = aperture * row;
          const double scale = tables(constants + far_field_aperture_constants +
                                      live_bins(pair / n_used));
          // The hole's image in the stored axes: radius r/s about -X/s.
          const double radius = tables(constants + far_field_half_width) / scale;
          const double centre_x = -tables(constants + far_field_centre_x) / scale;
          const double centre_y = -tables(constants + far_field_centre_y) / scale;
          const double x =
              (static_cast<double>(ix) - 0.5 * static_cast<double>(n_x)) * dx;
          const double y =
              (static_cast<double>(iy) - 0.5 * static_cast<double>(n_y)) * dy;
          const double distance = Kokkos::sqrt(x * x + y * y);
          const double jinc =
              distance > 0.0 ? 2.0 * std::numbers::pi * radius *
                                   far_field_bessel_j1(radius * distance) / distance
                             : std::numbers::pi * radius * radius;
          const Complex along(Kokkos::cos(centre_y * y), -Kokkos::sin(centre_y * y));
          const Complex across(Kokkos::cos(centre_x * x), -Kokkos::sin(centre_x * x));
          buffer(entry, iy, ix) = jinc * (along * across);
        });
    KokkosFFT::execute(*exact_plan_, buffer, buffer, KokkosFFT::Normalization::none);
    launch::parallel_for(
        "solprop_native.far_field.exact_weights",
        Range2(execution_, {0, 0}, {count, columns}),
        KOKKOS_LAMBDA(const std::size_t entry, const std::size_t column) {
          const std::size_t iy = column / n_x;
          const std::size_t ix = column % n_x;
          const std::size_t pair = first + entry;
          // e^{i k x_l} is (-1)^l times the DFT's e^{i k l dx}; the real part gives the
          // unpaired lag -n/2 the hermitian average of W.
          const double sign = ((ix + iy) % 2 == 0) ? 1.0 : -1.0;
          exact((column * n_exact + pair % n_used) * n_live + pair / n_used) =
              buffer(entry, iy, ix).real() * sign * norm;
        });
  }
  execution_.fence("solprop_native far-field exact weights");
}

void FarFieldPass::accumulate(const FarFieldLayout& layout, const std::size_t n_bands,
                              const std::size_t n_apertures,
                              const std::size_t n_regions, const int exponent,
                              const Sharing sharing, const ComplexView2& field,
                              const Inputs& inputs) {
  using Policy = Kokkos::TeamPolicy<ExecutionSpace>;
  using Member = Policy::member_type;
  const auto partials = partials_;
  const auto tables = tables_;
  const auto k_x = k_x_;
  const auto k_y = k_y_;
  const auto n_x = n_x_;
  const auto n_y = n_y_;
  const auto n = n_omega_;
  const auto n_pol = n_pol_;
  const auto slots = layout.n_slots;
  const auto row = far_field_aperture_constants + n;
  const auto region_table = n_apertures * row;
  const auto weights = inputs.weights;
  const auto on_axis = inputs.on_axis;
  const auto square = inputs.square;
  const auto square_low = inputs.square_low;
  const auto transverse = inputs.transverse;
  const auto transverse_low = inputs.transverse_low;
  const auto spectral_rate = inputs.spectral_rate;
  const auto user_rate = inputs.user_rate;
  const auto transverse_rate = inputs.transverse_rate;
  const auto omega = inputs.omega;
  const auto active = inputs.active;
  const double evanescent = inputs.evanescent;
  const auto frame = inputs.frame;
  const auto launch = inputs.launch;
  const double distance = inputs.distance;
  const auto exact = exact_;
  const auto overflow = overflow_;
  const auto live_index = live_index_;
  const auto n_exact = n_exact_;
  const auto n_live = n_live_;
  const std::size_t n_axes = layout.axis >= 0 ? n_pol : 0;
  const auto regions_used = layout.regions >= 0 ? n_regions : 0;
  // Apertures declared but no aperture statistic asked for (a periodic beam spectrum,
  // say) cost nothing: no weight is evaluated.
  const auto apertures_used = layout.apertures >= 0 ? n_apertures : 0;
  const bool shared = sharing.centre;
  const bool one_distance = sharing.distance;
  const bool circles = sharing.circles;
  // solprop SEP 53: the apertures reduce N = E - exp(distance D) E0, formed per element
  // and never stored; every other quantity reads E.
  const bool nonlinear = !launch.empty() && apertures_used > 0;
  if (nonlinear && n_pol > 2)
    throw std::invalid_argument("the far-field pass holds at most two polarisations");
  // A host team is one thread, which then walks its band's columns with frequency
  // innermost; a device team's threads share the band's frequencies. Either way one
  // thread owns each (band, bin).
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
  const Policy policy(execution_, static_cast<int>(n_bands), Kokkos::AUTO());
#else
  const Policy policy(execution_, static_cast<int>(n_bands), 1);
#endif
  launch::parallel_for(
      "solprop_native.far_field.bands", policy, KOKKOS_LAMBDA(const Member& team) {
        const auto band = static_cast<std::size_t>(team.league_rank());
        const auto base = band * slots * n;
        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, n),
                             [&](const std::size_t bin) {
                               for (std::size_t slot = 0; slot < slots; ++slot)
                                 partials(base + slot * n + bin) = 0.0;
                             });
        const auto first = far_field_band_edge(band, n_bands, n_x, n_y);
        const auto last = far_field_band_edge(band + 1, n_bands, n_x, n_y);
        for (std::size_t column = first; column < last; ++column) {
          const double kx = k_x(column % n_x);
          const double ky = k_y(column / n_x);
          const double weight = weights(column);
          const Complex alpha = on_axis(column);
          Kokkos::parallel_for(
              Kokkos::TeamThreadRange(team, n), [&](const std::size_t bin) {
                const auto at = [&](const long slot) -> double& {
                  return partials(base + static_cast<std::size_t>(slot) * n + bin);
                };
                double power = 0.0;
                for (std::size_t pol = 0; pol < n_pol; ++pol) {
                  const Complex value = field(column * n_pol + pol, bin);
                  power += value.real() * value.real() + value.imag() * value.imag();
                }
                const Complex longitudinal = (square(bin) - transverse(column)) +
                                             (square_low(bin) - transverse_low(column));
                const Complex root = Kokkos::sqrt(longitudinal);
                const bool propagating = longitudinal.real() > 0.0;
                const double attenuation =
                    propagating ? root.imag()
                                : Kokkos::min(Kokkos::abs(root.imag()), evanescent);
                const bool live = active(bin) != 0U;
                // The conjugate admittance the internal spectrum's closure takes
                // (solprop SEP 34), zero off the forward power ports.
                const Complex closing =
                    live && propagating && omega(bin) > 0.0
                        ? Complex(far_field_speed_of_light * root.real(),
                                  -(far_field_speed_of_light * root.imag())) /
                              omega(bin)
                        : Complex{};
                const double weighted = weight * power * closing.real();
                // The nonlinear part of the field at this element, with the separable
                // operator's D as general::SpatialCoefficients::value forms it.
                Complex through_field[2] = {Complex{}, Complex{}};
                double through_weighted = weighted;
                if (nonlinear) {
                  const Complex linear =
                      (live ? Complex(-attenuation - 0.5 * transverse_rate(column),
                                      -(root.real() - frame(bin)))
                            : Complex{}) -
                      0.5 * spectral_rate(bin);
                  const Complex argument = distance * linear;
                  const double magnitude = Kokkos::exp(argument.real());
                  const Complex flow(magnitude * Kokkos::cos(argument.imag()),
                                     magnitude * Kokkos::sin(argument.imag()));
                  if (live &&
                      !(Kokkos::isfinite(flow.real()) && Kokkos::isfinite(flow.imag())))
                    Kokkos::atomic_store(&overflow(), 1);
                  double through_power = 0.0;
                  for (std::size_t pol = 0; pol < n_pol; ++pol) {
                    const Complex value = field(column * n_pol + pol, bin) -
                                          flow * launch(column * n_pol + pol, bin);
                    through_field[pol] = value;
                    through_power +=
                        value.real() * value.real() + value.imag() * value.imag();
                  }
                  through_weighted = weight * through_power * closing.real();
                }
                if (layout.beam >= 0)
                  at(layout.beam) += weighted;
                if (layout.absorbed >= 0) {
                  // The operator applies the total, the two parts' sum.
                  at(layout.absorbed) +=
                      weighted * (spectral_rate(bin) - user_rate(bin));
                  at(layout.absorbed + 4) += weighted * user_rate(bin);
                  if (live) {
                    at(layout.absorbed + 1) += weighted * transverse_rate(column);
                    at(propagating ? layout.absorbed + 3 : layout.absorbed + 2) +=
                        weighted * (2.0 * attenuation);
                  }
                }
                for (std::size_t region = 0; region < regions_used; ++region) {
                  const auto edges = region_table + 4 * region;
                  if (far_field_member(kx, ky, tables(edges), tables(edges + 1),
                                       tables(edges + 2), tables(edges + 3)))
                    at(layout.regions + static_cast<long>(region)) += weighted;
                }
                for (std::size_t pol = 0; pol < n_axes; ++pol) {
                  const Complex value = field(column * n_pol + pol, bin);
                  const Complex product = alpha * value;
                  const Complex closed = alpha * (closing * value);
                  const long slot = layout.axis + 2 * static_cast<long>(pol);
                  const long again = slot + 2 * static_cast<long>(n_pol);
                  at(slot) += product.real();
                  at(slot + 1) += product.imag();
                  at(again) += closed.real();
                  at(again + 1) += closed.imag();
                }
                double radius = 0.0;
                double origin = 0.0;
                if (apertures_used > 0 && one_distance) {
                  const double reach = tables(far_field_aperture_constants + bin);
                  origin = far_field_radius(reach, kx, ky, 0.0, 0.0);
                  if (shared)
                    radius = far_field_radius(reach, kx, ky, tables(far_field_centre_x),
                                              tables(far_field_centre_y));
                }
                const std::size_t live_bin = n_exact != 0 ? live_index(bin) : n;
                std::size_t exact_row = 0;
                for (std::size_t index = 0; index < apertures_used; ++index) {
                  const auto constants = index * row;
                  const bool exact_profile =
                      static_cast<int>(tables(constants + far_field_profile)) ==
                      far_field_exact;
                  const double reach =
                      tables(constants + far_field_aperture_constants + bin);
                  if (!one_distance)
                    origin = far_field_radius(reach, kx, ky, 0.0, 0.0);
                  const double centre_x = tables(constants + far_field_centre_x);
                  const double centre_y = tables(constants + far_field_centre_y);
                  const int code =
                      static_cast<int>(tables(constants + far_field_profile));
                  const int shape =
                      circles ? int{far_field_circle}
                              : static_cast<int>(tables(constants + far_field_shape));
                  double transmission = 0.0;
                  if (exact_profile) {
                    // The hard hole's interpolated indicator, zero off the live bins.
                    transmission =
                        live_bin < n_live
                            ? exact((column * n_exact + exact_row) * n_live + live_bin)
                            : 0.0;
                    ++exact_row;
                  } else if (shape == far_field_circle) {
                    if (!shared)
                      radius = far_field_radius(reach, kx, ky, centre_x, centre_y);
                    transmission = far_field_weight(
                        radius, origin, reach, tables(constants + far_field_half_width),
                        tables(constants + far_field_inverse_width),
                        tables(constants + far_field_edge),
                        tables(constants + far_field_distance), code);
                  } else if (reach > 0.0 &&
                             origin < tables(constants + far_field_distance)) {
                    transmission = far_field_shaped_weight(
                        far_field_offset(reach, kx, centre_x),
                        far_field_offset(reach, ky, centre_y),
                        FarFieldOutline{
                            .half_width = tables(constants + far_field_half_width),
                            .half_height = tables(constants + far_field_half_height),
                            .stretch_x = tables(constants + far_field_stretch_x),
                            .stretch_y = tables(constants + far_field_stretch_y),
                            .inverse_width =
                                tables(constants + far_field_inverse_width),
                            .edge = tables(constants + far_field_edge)},
                        shape, code);
                  }
                  if (transmission == 0.0)
                    continue;
                  const long first_slot =
                      layout.apertures + static_cast<long>(index) * layout.stride;
                  if (layout.collected >= 0)
                    // The exact weight is the hole's integral, used once.
                    at(first_slot + layout.collected) +=
                        through_weighted * (exponent == 1 || exact_profile
                                                ? transmission
                                                : transmission * transmission);
                  if (layout.amplitude >= 0)
                    for (std::size_t pol = 0; pol < n_pol; ++pol) {
                      const Complex through =
                          transmission * (nonlinear ? through_field[pol]
                                                    : field(column * n_pol + pol, bin));
                      const Complex product = alpha * through;
                      const Complex closed = alpha * (closing * through);
                      const long slot =
                          first_slot + layout.amplitude + 2 * static_cast<long>(pol);
                      const long again = slot + 2 * static_cast<long>(n_pol);
                      at(slot) += product.real();
                      at(slot + 1) += product.imag();
                      at(again) += closed.real();
                      at(again + 1) += closed.imag();
                    }
                }
              });
          // Each thread owns the same bins in every column's range; the barrier
          // keeps that true whatever the range's distribution.
          team.team_barrier();
        }
      });
}

void FarFieldPass::finish(const FarFieldLayout& layout, const std::size_t n_bands,
                          const std::size_t n_apertures, const std::size_t n_regions,
                          const double intensity_factor,
                          const std::size_t packed_size) {
  const auto partials = partials_;
  const auto packed = packed_;
  const auto n = n_omega_;
  const auto n_pol = n_pol_;
  const auto slots = layout.n_slots;
  const bool envelope = envelope_;
  // fourier.spectral_density's prefactor: 2 dt^2 / pi on a field grid and
  // dt^2 / (2 pi) on an envelope grid, on every bin.
  const double density = envelope ? dt_ * dt_ / (2.0 * std::numbers::pi)
                                  : 2.0 * (dt_ * dt_) / std::numbers::pi;
  const double energy = dt_ / static_cast<double>(n_t_);
  const auto leading = static_cast<std::size_t>(layout.beam >= 0);
  const std::size_t absorbed = layout.absorbed >= 0 ? far_field_absorbed_channels : 0;
  const std::size_t spectral = (packed_size - absorbed) / n;
  const std::size_t regions = layout.regions >= 0 ? n_regions : 0;
  const std::size_t collected = layout.collected >= 0 ? n_apertures : 0;
  const auto band_sum = KOKKOS_LAMBDA(const std::size_t slot, const std::size_t bin) {
    double total = 0.0;
    for (std::size_t band = 0; band < n_bands; ++band)
      total += partials((band * slots + slot) * n + bin);
    return total;
  };
  if (spectral != 0)
    launch::parallel_for(
        "solprop_native.far_field.finish", Range2(execution_, {0, 0}, {spectral, n}),
        KOKKOS_LAMBDA(const std::size_t row, const std::size_t bin) {
          // Rows in packed order: beam, regions, collected, the apertures' axes, the
          // axis; the absorbed powers sit after the beam.
          std::size_t rest = row;
          long slot = -1;
          bool amplitude = false;
          // Each test takes the previous range off the row before comparing.
          // NOLINTBEGIN(bugprone-assignment-in-if-condition): a packed-row cascade
          if (rest < leading) {
            slot = layout.beam;
          } else if ((rest -= leading) < regions) {
            slot = layout.regions + static_cast<long>(rest);
          } else if ((rest -= regions) < collected) {
            slot = layout.apertures + static_cast<long>(rest) * layout.stride +
                   layout.collected;
          } else if ((rest -= collected) < (layout.amplitude >= 0 ? n_apertures : 0)) {
            slot = layout.apertures + static_cast<long>(rest) * layout.stride +
                   layout.amplitude;
            amplitude = true;
          } else {
            slot = layout.axis;
            amplitude = true;
          }
          // NOLINTEND(bugprone-assignment-in-if-condition)
          const auto first = static_cast<std::size_t>(slot);
          double value = 0.0;
          if (amplitude) {
            // Re(A conj(G)), the amplitude's same-frequency pairing with its closure.
            for (std::size_t pol = 0; pol < n_pol; ++pol) {
              const double real = band_sum(first + 2 * pol, bin);
              const double imag = band_sum(first + 2 * pol + 1, bin);
              const double closed_real = band_sum(first + 2 * (n_pol + pol), bin);
              const double closed_imag = band_sum(first + 2 * (n_pol + pol) + 1, bin);
              value += density * (real * closed_real + imag * closed_imag);
            }
          } else {
            value = density * band_sum(first, bin);
          }
          const auto position = row * n + bin + (row >= leading ? absorbed : 0);
          packed(position) = intensity_factor * value;
        });
  if (absorbed != 0) {
    const auto first = static_cast<std::size_t>(layout.absorbed);
    const auto offset = leading * n;
    launch::parallel_for(
        "solprop_native.far_field.absorbed",
        Kokkos::RangePolicy<ExecutionSpace>(execution_, 0, absorbed),
        KOKKOS_LAMBDA(const std::size_t channel) {
          // fourier.energy_weights: [1, 4, ..., 4, 1] dt / n_t on a field grid.
          double sum = 0.0;
          for (std::size_t bin = 0; bin < n; ++bin) {
            const double weight =
                envelope || bin == 0 || bin + 1 == n ? energy : 4.0 * energy;
            sum += band_sum(first + channel, bin) * weight;
          }
          packed(offset + channel) = intensity_factor * sum;
        });
  }
}

} // namespace solprop_native
