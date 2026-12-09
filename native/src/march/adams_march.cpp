// SPDX-FileCopyrightText: 2026 John C. Travers and contributors
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The exponential Adams march's decisions and loop (solprop SEP 39 phase 2).
//
// Each function performs the operations of the solprop function it is named after
// (`solprop.backends.adams_core`, `stepper.schedule.landing`, `stepper.controller
// .limit_step`, `stepper.schedule.reached`, and `HostAdamsMarch.march_to` with its
// attempt, decision, rejection and landing), in the same order, including how a
// comparison treats a NaN: Python's `min(a, b)` is `b` only if `b < a`, its `max` over
// a sequence keeps the first element unless a later one is strictly greater, and a
// comparison with a NaN is false. This translation unit is compiled without contraction
// and without fast-math on every build (CMakeLists.txt), so every product and sum
// rounds as Python's do; `pow` is the C library's, as Python's float power is.
//
// Functions: `validate`, the decisions adams_march.hpp declares, and `run`, whose
// attempt loop is the local `Attempt` (trial, decision, rejection, landing and the
// host-event returns); `strict_probe` is the strictness test's witness of this unit's
// rounding.

#include "solprop_native/march/adams_march.hpp"

#include "solprop_native/runtime/host_source.hpp"
#include "solprop_native/runtime/refuse.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>

// GCC does not take a file's `-ffp-contract=off` as an inlining barrier: under
// link-time optimisation, with the library's symbols hidden, it would inline a function
// of this file into a contracting caller and fuse it (solprop #135). The optimize
// attribute this pragma gives every function below is one: GCC does not inline a
// function into a caller compiled with other options. Clang carries the file's setting
// on each instruction.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("fp-contract=off")
#endif

namespace solprop_native::march {
namespace {

/** Python's `min(a, b)`. */
double py_min(const double a, const double b) { return b < a ? b : a; }

/** Python's `max(a, b)`. */
double py_max(const double a, const double b) { return b > a ? b : a; }

/** `bisect.bisect_left` over an increasing sequence. */
std::size_t bisect_left(const std::vector<double>& values, const double x) {
  return static_cast<std::size_t>(std::ranges::lower_bound(values, x) - values.begin());
}

/** `bisect.bisect_right` over an increasing sequence. */
std::size_t bisect_right(const std::vector<double>& values, const double x) {
  return static_cast<std::size_t>(std::ranges::upper_bound(values, x) - values.begin());
}

[[noreturn]] void refuse_policy(const char* field, const double value) {
  refuse("the Adams march's policy has ", field, " = ", value);
}

bool increasing(const std::vector<double>& values) {
  for (std::size_t index = 1; index < values.size(); ++index)
    if (!(values[index] > values[index - 1]))
      return false;
  return std::ranges::all_of(values,
                             [](const double value) { return std::isfinite(value); });
}

} // namespace

double ulp(const double x) {
  const double magnitude = std::fabs(x);
  if (!std::isfinite(magnitude))
    return std::numeric_limits<double>::quiet_NaN();
  return std::nextafter(magnitude, std::numeric_limits<double>::infinity()) - magnitude;
}

double strict_probe(const double a, const double b, const double c) {
  const double product = a * b;
  return product + c;
}

void validate(const Policy& policy) {
  if (policy.order < 1 || policy.order > 6)
    refuse_policy("order", static_cast<double>(policy.order));
  if (policy.real_intervals.size() < policy.order)
    refuse_policy("real_intervals", static_cast<double>(policy.real_intervals.size()));
  if (!(policy.safety > 0.0 && policy.safety <= 1.0))
    refuse_policy("safety", policy.safety);
  if (!(policy.max_growth > 1.0))
    refuse_policy("max_growth", policy.max_growth);
  if (!(policy.min_factor > 0.0 && policy.min_factor < 1.0))
    refuse_policy("min_factor", policy.min_factor);
  if (!(policy.rejection_growth > 0.0 && policy.rejection_growth <= 1.0))
    refuse_policy("rejection_growth", policy.rejection_growth);
  if (!(policy.hysteresis >= 1.0))
    refuse_policy("hysteresis", policy.hysteresis);
  if (policy.restart_after < 1)
    refuse_policy("restart_after", static_cast<double>(policy.restart_after));
  if (!(policy.collar_stability > 0.0))
    refuse_policy("collar_stability", policy.collar_stability);
  if (!(policy.collar_rate >= 0.0))
    refuse_policy("collar_rate", policy.collar_rate);
  if (!(policy.carrier_cap > 0.0))
    refuse_policy("carrier_cap", policy.carrier_cap);
  if (policy.has_budget && policy.max_calls < 1)
    refuse_policy("max_calls", static_cast<double>(policy.max_calls));
  if (!(policy.dz_min >= 0.0 && policy.dz_min <= policy.dz_max) ||
      !std::isfinite(policy.dz_max))
    refuse_policy("dz_min", policy.dz_min);
  if (!(policy.stretch >= 1.0) || !std::isfinite(policy.stretch))
    refuse_policy("stretch", policy.stretch);
  if (!std::isfinite(policy.z_end))
    refuse_policy("z_end", policy.z_end);
  if (policy.breakpoints.size() < 2 || !increasing(policy.breakpoints))
    refuse_policy("breakpoints", static_cast<double>(policy.breakpoints.size()));
  if (!increasing(policy.save_planes))
    refuse_policy("save_planes", static_cast<double>(policy.save_planes.size()));
  if (!increasing(policy.hard_kinks))
    refuse_policy("hard_kinks", static_cast<double>(policy.hard_kinks.size()));
  if (policy.landing_ulps < 1)
    refuse_policy("landing_ulps", policy.landing_ulps);
  if (policy.has_quiet_interval && !(policy.quiet_interval > 0.0))
    refuse_policy("quiet_interval", policy.quiet_interval);
}

void validate(const State& state) {
  if (state.history.size() > max_history)
    refuse("the Adams march's history holds ", state.history.size(),
           " entries, more than the ", max_history, " it keeps");
}

double factor(const Policy& policy, const double norm, const std::size_t order,
              const double growth) {
  if (norm <= 0.0)
    return growth;
  const double raw =
      policy.safety * std::pow(norm, -1.0 / static_cast<double>(order + 1));
  return py_min(growth, py_max(policy.min_factor, raw));
}

Stencil stencil(const Policy& policy, const double z, const double dz,
                const std::vector<Entry>& history, const std::size_t stored_order,
                const bool last_rejected) {
  Stencil out;
  const std::size_t held = history.size();
  out.held = held;
  for (std::size_t index = 0; index < held; ++index) {
    const Entry& entry = history[held - 1 - index];
    out.nodes[index] = (entry.z - z) / dz;
    out.rows[index] = entry.row;
  }
  const std::size_t order = std::min(stored_order, held);
  out.order = order;
  const bool rising = !last_rejected && held > order;
  out.orders[0] = order;
  out.n_orders = 1;
  if (policy.variable_order) {
    // `order - 1` then `order + 1`, each where the history can form it, rising only
    // after an attempt that was not rejected.
    if (order >= 2 && order - 1 <= policy.order && order - 1 <= held)
      out.orders[out.n_orders++] = order - 1;
    if (order + 1 <= policy.order && order + 1 <= held && rising)
      out.orders[out.n_orders++] = order + 1;
  }
  return out;
}

double stable_factor(const Policy& policy, const std::size_t order, const double dz,
                     const bool quiet) {
  if (policy.collar_rate <= 0.0 || quiet)
    return std::numeric_limits<double>::infinity();
  const double interval = policy.collar_stability * policy.real_intervals[order - 1];
  return interval / (policy.collar_rate * dz);
}

double order_weight(const Policy& policy, const double norm, const std::size_t order,
                    const double dz, const bool quiet) {
  const double rate = norm <= 0.0
                          ? std::numeric_limits<double>::infinity()
                          : std::pow(norm, -1.0 / static_cast<double>(order + 1));
  const double allowed = policy.safety * rate;
  return py_min(allowed, stable_factor(policy, order, dz, quiet));
}

OrderChoice choose_order(const Policy& policy, const Stencil& stencil,
                         const double* norms, const double dz, const bool quiet) {
  const std::size_t current = stencil.order;
  if (!policy.variable_order)
    return {.stored = policy.order, .control = current, .norm = norms[0]};
  std::array<double, max_orders> weights{};
  for (std::size_t index = 0; index < stencil.n_orders; ++index)
    weights[index] =
        order_weight(policy, norms[index], stencil.orders[index], dz, quiet);
  // `max(scores, key=weight)`: the first unless a later one is strictly greater.
  std::size_t best = 0;
  for (std::size_t index = 1; index < stencil.n_orders; ++index)
    if (weights[index] > weights[best])
      best = index;
  if (stencil.orders[best] != current && weights[best] > policy.hysteresis * weights[0])
    return {.stored = stencil.orders[best],
            .control = stencil.orders[best],
            .norm = norms[best]};
  return {.stored = current, .control = current, .norm = norms[0]};
}

Rejection rejection(const Policy& policy, const double norm, const std::size_t order,
                    const std::size_t rejections, const std::size_t held) {
  const std::size_t count = rejections + 1;
  const bool restart = count >= policy.restart_after && held > 1;
  const double scale = !std::isfinite(norm)
                           ? policy.min_factor
                           : factor(policy, norm, order, policy.rejection_growth);
  return {.factor = scale, .rejections = restart ? 0 : count, .restart = restart};
}

double carrier_capped(const Policy& policy, const double z, const double proposal,
                      const double phase_over) {
  // `phase_over` is the chord's phase over [z, min(z + proposal, z_end)].
  if (!policy.carrier)
    return proposal;
  const double end = py_min(z + proposal, policy.z_end);
  if (phase_over <= policy.carrier_cap)
    return proposal;
  return (end - z) * (policy.carrier_cap / phase_over);
}

double quiet_capped(const Policy& policy, const double proposal, const bool quiet) {
  if (!quiet || !policy.has_quiet_interval)
    return proposal;
  return py_min(proposal, policy.quiet_interval);
}

namespace {

double read_capped(const Bounds& bounds, const double proposal) {
  // The edge's read spacing is a ceiling on the step (solprop SEP 40 section 5.3), as
  // `TransverseEdge.ceiling` gives it; a step is not made to land on a read.
  if (!bounds.has_read_at)
    return proposal;
  return py_min(proposal, bounds.read_spacing);
}

// `TransverseEdge.due`: read here when the next proposal would carry past the read.
bool read_due(const Bounds& bounds, const double z, const double proposal) {
  return bounds.has_read_at &&
         z + proposal >= bounds.read_at - 1e-12 * py_max(std::abs(z), 1.0);
}

} // namespace

double collar_reentry(const Policy& policy, const double proposal,
                      const std::size_t order, const bool was_quiet, const bool quiet) {
  const bool returning = was_quiet && !quiet;
  if (!returning || policy.collar_rate <= 0.0)
    return proposal;
  const double interval = policy.collar_stability * policy.real_intervals[order - 1];
  return py_min(proposal, interval / policy.collar_rate);
}

Landing landing(const Policy& policy, const double z, const double dz,
                const double z_end, const std::optional<double> plane) {
  if (!(dz > 0.0) || !std::isfinite(dz))
    refuse("dz must be finite and positive, got ", dz);
  const auto& edges = policy.breakpoints;
  if (!(edges.front() <= z && z <= edges.back()))
    refuse("z = ", z, " m lies outside the operator table");
  const double tolerance =
      policy.landing_ulps * ulp(py_max(std::fabs(z), std::fabs(z_end)));
  if (z >= z_end - tolerance)
    refuse("z = ", z, " m is already at or past z_end");
  const std::size_t found = bisect_right(edges, z);
  std::size_t index = found == 0 ? 0 : found - 1;
  index = std::min(index, edges.size() - 2);
  const double width = edges[index + 1] - edges[index];
  // The caps, then the landings: the shortest wins, among equals the target of
  // highest priority (`_bound_order`).
  struct Bound {
    double dz;
    Target target;
    double at;
  };
  const auto better = [](const Bound& candidate, const Bound& held) {
    if (candidate.dz < held.dz)
      return true;
    if (held.dz < candidate.dz)
      return false;
    return static_cast<int>(candidate.target) > static_cast<int>(held.target);
  };
  Bound cap{.dz = dz, .target = Target::none, .at = 0.0};
  for (const Bound& other :
       {Bound{.dz = policy.dz_max, .target = Target::max_step, .at = 0.0},
        Bound{.dz = width, .target = Target::interval_width, .at = 0.0}})
    if (better(other, cap))
      cap = other;
  bool any = false;
  Bound land{};
  const auto consider = [&](const Target target, const double position) {
    const Bound candidate{.dz = position - z, .target = target, .at = position};
    if (!any || better(candidate, land)) {
      land = candidate;
      any = true;
    }
  };
  const double from = z + tolerance;
  // A lattice's next plane (solprop SEP 57), a set of one, as the run's end is.
  if (plane && !(*plane < from))
    consider(Target::phase_plane, *plane);
  if (const auto k = bisect_left(policy.hard_kinks, from); k < policy.hard_kinks.size())
    consider(Target::hard_kink, policy.hard_kinks[k]);
  if (const auto p = bisect_left(policy.save_planes, from);
      p < policy.save_planes.size())
    consider(Target::save_plane, policy.save_planes[p]);
  if (!(z_end < from))
    consider(Target::end, z_end);
  if (land.dz <= cap.dz)
    return {.dz = land.dz, .target = land.target, .landed = true, .z_target = land.at};
  if (land.dz <= py_min(policy.stretch * cap.dz, policy.dz_max))
    return {.dz = land.dz, .target = land.target, .landed = true, .z_target = land.at};
  return {.dz = cap.dz, .target = cap.target, .landed = false, .z_target = 0.0};
}

void prepare(Lattice& lattice) {
  const std::size_t n = lattice.starts.size();
  if (n == 0 || lattice.ends.size() != n || lattice.half_lengths.size() != n ||
      lattice.units.size() != n)
    refuse("a lattice needs one start, end, interval and unit count a segment");
  lattice.offsets.assign(n, 0);
  std::uint64_t planes = 0;
  for (std::size_t segment = 0; segment < n; ++segment) {
    const double start = lattice.starts[segment];
    const double end = lattice.ends[segment];
    if (!std::isfinite(start) || !std::isfinite(end) || !(end > start) ||
        (segment > 0 && start != lattice.ends[segment - 1]))
      refuse("the lattice's segments must tile the run, each starting where the last "
             "ended and ending after it starts");
    if (lattice.units[segment] < 1 || !(lattice.half_lengths[segment] > 0.0))
      refuse("every segment of the lattice holds at least one unit of positive length");
    lattice.offsets[segment] = planes;
    planes += 2 * lattice.units[segment];
  }
  lattice.n_planes = planes + 1;
  const bool tapered = lattice.radius.has_value();
  if (lattice.contrast.has_value() != tapered ||
      lattice.centre_radius.has_value() != tapered ||
      lattice.centre_contrast.has_value() != tapered)
    refuse("a taper gives its radius and contrast at the planes and the centres");
  if (!tapered)
    return;
  const auto positive = [](const std::vector<double>& values) {
    return std::ranges::all_of(values, [](const double v) { return v > 0.0; });
  };
  const auto contrasts = [](const std::vector<double>& values) {
    return std::ranges::all_of(values,
                               [](const double v) { return v >= 0.0 && v <= 0.01; });
  };
  const auto& radius = lattice.radius.value();
  const auto& contrast = lattice.contrast.value();
  const auto& centre_radius = lattice.centre_radius.value();
  const auto& centre_contrast = lattice.centre_contrast.value();
  if (radius.size() != lattice.n_planes || contrast.size() != lattice.n_planes ||
      centre_radius.size() + 1 != lattice.n_planes ||
      centre_contrast.size() + 1 != lattice.n_planes || !positive(radius) ||
      !positive(centre_radius) || !contrasts(contrast) || !contrasts(centre_contrast))
    refuse("a taper takes one positive radius and one contrast in [0, 0.01] a plane, "
           "and one an interval");
}

std::optional<PlaneTaper> taper_at(const Lattice& lattice, const std::uint64_t plane,
                                   const PlaneKind kind) {
  if (!lattice.radius || !lattice.contrast || !lattice.centre_radius ||
      !lattice.centre_contrast)
    return std::nullopt;
  PlaneTaper taper;
  taper.radius = lattice.radius->at(plane);
  taper.contrast = lattice.contrast->at(plane);
  // `IndexPlanes.apply`: an open or a middle plane makes its interval the remainder's.
  taper.enter = kind != PlaneKind::close;
  if (taper.enter) {
    taper.interval = plane;
    taper.centre_radius = lattice.centre_radius->at(plane);
    taper.centre_contrast = lattice.centre_contrast->at(plane);
  }
  return taper;
}

namespace {

/** `PlaneLattice._segment`: the segment whose planes hold `plane`, a shared end the
    later's. */
std::size_t lattice_segment(const Lattice& lattice, const std::uint64_t plane) {
  if (plane >= lattice.n_planes)
    refuse("plane ", plane, " is outside the lattice's 0..", lattice.n_planes - 1);
  const auto found = std::ranges::upper_bound(lattice.offsets, plane);
  const auto index = static_cast<std::size_t>(found - lattice.offsets.begin()) - 1;
  return std::min(index, lattice.offsets.size() - 1);
}

} // namespace

double position(const Lattice& lattice, const std::uint64_t plane) {
  const std::size_t segment = lattice_segment(lattice, plane);
  const std::uint64_t offset = plane - lattice.offsets[segment];
  if (offset == 0)
    return lattice.starts[segment];
  if (offset == 2 * lattice.units[segment])
    return lattice.ends[segment];
  // `starts + offset * half_lengths`, each rounded on its own (strict unit).
  const double step = static_cast<double>(offset) * lattice.half_lengths[segment];
  return lattice.starts[segment] + step;
}

double interval_before(const Lattice& lattice, const std::uint64_t plane) {
  if (plane < 1)
    refuse("the first plane closes no interval");
  return lattice.half_lengths[lattice_segment(lattice, plane - 1)];
}

double interval_after(const Lattice& lattice, const std::uint64_t plane) {
  if (plane + 1 >= lattice.n_planes)
    refuse("the last plane opens no interval");
  return lattice.half_lengths[lattice_segment(lattice, plane)];
}

std::optional<std::uint64_t> index_at(const Lattice& lattice, const double z,
                                      const double tolerance) {
  if (!std::isfinite(z))
    return std::nullopt;
  const std::size_t found = bisect_right(lattice.starts, z);
  const std::size_t segment =
      std::min(found == 0 ? std::size_t{0} : found - 1, lattice.starts.size() - 1);
  std::optional<std::uint64_t> best;
  double nearest = std::numeric_limits<double>::infinity();
  for (const std::size_t s : {segment == 0 ? std::size_t{0} : segment - 1, segment}) {
    const double count =
        std::nearbyint((z - lattice.starts[s]) / lattice.half_lengths[s]);
    const auto top = static_cast<double>(2 * lattice.units[s]);
    const auto steps = static_cast<std::uint64_t>(py_min(py_max(count, 0.0), top));
    const std::uint64_t candidate = lattice.offsets[s] + steps;
    const double distance = std::fabs(position(lattice, candidate) - z);
    if (distance < nearest) {
      nearest = distance;
      best = candidate;
    }
  }
  if (best && nearest <= tolerance)
    return best;
  return std::nullopt;
}

void snap_edges(const Lattice& lattice, Schedule& schedule, const double slack) {
  std::uint64_t plane = 0;
  for (double& edge : schedule.edges) {
    while (plane < lattice.n_planes && position(lattice, plane) < edge - slack)
      ++plane;
    if (plane < lattice.n_planes && std::fabs(position(lattice, plane) - edge) <= slack)
      edge = position(lattice, plane);
  }
  if (!std::ranges::is_sorted(schedule.edges))
    refuse("a schedule's edges snapped to the lattice's planes no longer increase");
}

bool next_landing(const Policy& policy, const double z, const double target,
                  double& ahead) {
  const double tolerance =
      policy.landing_ulps * ulp(py_max(std::fabs(z), std::fabs(target)));
  double nearest = target;
  for (const auto* positions : {&policy.save_planes, &policy.hard_kinks}) {
    const std::size_t index = bisect_right(*positions, z + tolerance);
    if (index < positions->size())
      nearest = py_min(nearest, (*positions)[index]);
  }
  if (nearest > z + tolerance) {
    ahead = nearest;
    return true;
  }
  return false;
}

Approach approach(const Policy& policy, const double z, const Landing& stop,
                  const double target) {
  if (!stop.landed && policy.equal_approach) {
    double ahead = 0.0;
    if (next_landing(policy, z, target, ahead) && stop.dz < ahead - z &&
        ahead - z < 2.0 * stop.dz) {
      const double half = 0.5 * (ahead - z);
      return {.dz = half, .end = z + half, .kink = false};
    }
  }
  const double end = stop.landed ? stop.z_target : z + stop.dz;
  const double tolerance = policy.landing_ulps * ulp(py_max(std::fabs(end), 1.0));
  const bool interior = end < policy.z_end - tolerance;
  bool on_kink = false;
  if (interior)
    for (const double kink : policy.hard_kinks)
      if (std::fabs(kink - end) <= tolerance) {
        on_kink = true;
        break;
      }
  return {
      .dz = stop.dz, .end = end, .kink = stop.target == Target::hard_kink || on_kink};
}

double proposal(const Policy& policy, const double dz, const double factor) {
  return py_min(dz * factor, policy.dz_max);
}

bool replay_kink(const Policy& policy, const double end, const double slack) {
  return std::ranges::any_of(policy.hard_kinks, [&](const double kink) {
    return std::fabs(kink - end) <= slack;
  });
}

bool reached(const double position, const double target, const int ulps) {
  const double tolerance = ulps * ulp(py_max(std::fabs(position), std::fabs(target)));
  return position >= target - tolerance;
}

namespace {

/** End the march at the step floor that the proposal `next` fell below. */
Result& floored(Result& result, const double next) {
  result.reason = Reason::floor;
  result.floor_proposal = next;
  return result;
}

/** Record a native failure's stage, its solprop error class and its message. */
void fail(Result& result, const Stage stage, const std::exception& error) {
  result.reason = Reason::error;
  result.stage = stage;
  result.message = error.what();
  if (dynamic_cast<const HostSourceError*>(&error) != nullptr)
    result.category = Category::host;
  else if (dynamic_cast<const EnvelopeConvergenceError*>(&error) != nullptr)
    result.category = Category::convergence;
  else if (dynamic_cast<const BackendRefusal*>(&error) != nullptr)
    result.category = Category::refused;
  else if (dynamic_cast<const std::invalid_argument*>(&error) != nullptr)
    result.category = Category::value;
  else
    result.category = Category::backend;
}

/** One attempt's start and end on the engine (solprop SEP 49 section 6.3): an attempt
    that leaves without its decision -- a failure, a floor, a diverged replay -- ends
    abandoned, which only releases what it reserved. That release's own failure is the
    host's to keep beside the error that left; it never replaces it. */
class Attempt {
public:
  explicit Attempt(Engine& engine) : engine_(engine) {}
  Attempt(const Attempt&) = delete;
  Attempt& operator=(const Attempt&) = delete;
  Attempt(Attempt&&) = delete;
  Attempt& operator=(Attempt&&) = delete;
  ~Attempt() {
    if (!open_)
      return;
    try {
      engine_.end_attempt(HostOutcome::abandoned);
    } catch (...) { // NOLINT(bugprone-empty-catch) - kept by the host, see above
    }
  }
  void begin(const std::uint64_t cost) {
    engine_.begin_attempt(cost);
    open_ = true;
  }
  /** End with the decision; closed first, so a failure here is not also abandoned. */
  void end(const HostOutcome outcome) {
    open_ = false;
    engine_.end_attempt(outcome);
  }

private:
  Engine& engine_;
  bool open_ = false;
};

} // namespace

Result run(const Policy& policy, State& state, Engine& engine, const Bounds& bounds,
           const Schedule& schedule) {
  using Clock = std::chrono::steady_clock;
  const auto started = Clock::now();
  Result result;
  const double target = bounds.target;
  // Dense observation steps across the save planes (SEP 13 section 6.4); the march
  // lands on the run's end and its kinks.
  const double z_end = policy.interpolate ? policy.z_end : target;
  std::uint64_t accepted = 0;
  std::array<double, max_orders> norms{};
  const auto elapsed = [&] {
    return std::chrono::duration<double>(Clock::now() - started).count();
  };
  const auto record = [&](const double end, const double dz, const double norm,
                          const bool kept, const std::size_t order) {
    result.rows.insert(
        result.rows.end(),
        {end, dz, std::isfinite(norm) ? norm : std::numeric_limits<double>::infinity(),
         kept ? 1.0 : 0.0, static_cast<double>(order), elapsed()});
  };
  // A replay runs while the schedule has steps and its target is not within the
  // slack (`HostAdamsMarch._replay_to`); an adaptive march until the target is reached.
  const std::size_t n_steps = schedule.steps.size();
  const auto running = [&] {
    if (bounds.replay)
      return state.cursor < n_steps && state.z < target - bounds.slack;
    return !reached(state.z, target, policy.landing_ulps);
  };
  if (bounds.replay && schedule.edges.size() != n_steps + 1)
    throw std::invalid_argument("a replayed schedule has one more edge than steps");
  if (bounds.watch && bounds.owner == nullptr)
    watch::validate(bounds.watch_policy);
  // The boundary check of the step just committed (SEP 45 section 4.8): `due`, then the
  // reading, buffered for solprop's monitor, and the prediction of what it will do; or,
  // under a session's owning monitor (SEP 47 section 6.4), the monitor's own check.
  const auto take_check = [&]() -> watch::Verdict {
    if (bounds.owner != nullptr)
      return watch::owned_check(
          *bounds.owner, [&engine] { return engine.reading(); }, state.z, bounds.replay,
          schedule.steps, state.cursor);
    const auto& rules = bounds.watch_policy;
    if (!watch::due(rules, state.watch, state.z)) {
      watch::skip(state.watch);
      return watch::Verdict::none;
    }
    const std::vector<double> reading = engine.reading();
    if (reading.size() < watch::reading_head ||
        (rules.crossing && reading.size() < watch::reading_head + watch::buckets))
      throw std::invalid_argument("a boundary reading is too short for its policy");
    result.reading_size = reading.size();
    result.readings.insert(result.readings.end(), reading.begin(), reading.end());
    result.reading_rows.push_back(result.rows.size() / row_columns - 1);
    watch::Verdict verdict = watch::check(rules, state.watch, reading.data(), state.z);
    // `_refuse_scheduled_crossing`: the longest scheduled step before the next check
    // against the cap this check read.
    if (verdict == watch::Verdict::none &&
        watch::refused_crossing(rules.crossing, bounds.replay, schedule.steps,
                                state.cursor, watch::steps_to_check(rules, state.watch),
                                state.watch.cap) > 0.0)
      verdict = watch::Verdict::refuse;
    return verdict;
  };
  // A stop already requested ends the call before its first attempt (SEP 47 5.5).
  if (running() && stop_requested(bounds)) {
    result.reason = Reason::stopped;
    return result;
  }
  while (running()) {
    // The budget, before any call is made (`_afford`).
    const std::uint64_t cost = (state.history.empty() ? 1 : 0) + 1;
    if (policy.has_budget && state.ledger.total() + cost > policy.max_calls) {
      result.reason = Reason::budget;
      result.cost = cost;
      return result;
    }
    Attempt attempt(engine);
    try {
      attempt.begin(cost);
    } catch (const std::exception& error) {
      fail(result, Stage::none, error);
      return result;
    }
    if (state.history.empty()) {
      // A call that fails has still been charged (R4).
      ++state.ledger.startup;
      try {
        engine.start(state.z);
      } catch (const std::exception& error) {
        fail(result, Stage::startup, error);
        return result;
      }
      state.history = {Entry{.z = state.z, .identity = Identity::accepted, .row = 0}};
      state.order = policy.variable_order ? 1 : policy.order;
    }
    Approach step;
    if (bounds.replay) {
      // The schedule's step, ending on its edge; a kink within the slack restarts.
      step.dz = schedule.steps[state.cursor];
      step.end = schedule.edges[state.cursor + 1];
      step.kink = replay_kink(policy, step.end, bounds.slack);
    } else {
      // The caps: the carrier frame's, the quiet collar's, the collar's re-entry.
      double proposed = state.proposal;
      if (policy.carrier) {
        const double end = py_min(state.z + proposed, policy.z_end);
        proposed =
            carrier_capped(policy, state.z, proposed, engine.chord_phase(state.z, end));
      }
      proposed = quiet_capped(policy, proposed, bounds.quiet);
      proposed = read_capped(bounds, proposed);
      // Under the march's own checks the split collar's cap is the last check's.
      proposed = py_min(proposed, split_cap(bounds, state.watch));
      proposed = collar_reentry(policy, proposed, state.order, state.collar_was_quiet,
                                bounds.quiet);
      state.collar_was_quiet = bounds.quiet;
      try {
        const Landing stop = landing(policy, state.z, proposed, z_end);
        step = approach(policy, state.z, stop, target);
      } catch (const std::exception& error) {
        fail(result, Stage::trial, error);
        return result;
      }
    }
    const Stencil trial = stencil(policy, state.z, step.dz, state.history, state.order,
                                  state.last_rejected);
    ++state.ledger.predictor;
    try {
      engine.trial(state.z, step.dz, trial, norms.data());
    } catch (const std::exception& error) {
      fail(result, Stage::trial, error);
      return result;
    }
    const double norm = norms[0];
    // A replayed step is accepted whatever its finite norm.
    if (!(norm <= 1.0) && !(bounds.replay && std::isfinite(norm))) {
      // A rejection leaves the accepted history; three in a row restart it.
      ++state.ledger.rejected;
      ++state.ledger.rejected_steps;
      state.last_rejected = true;
      const Rejection outcome =
          rejection(policy, norm, trial.order, state.rejections, state.history.size());
      state.rejections = outcome.rejections;
      if (outcome.restart) {
        state.history.clear();
        ++state.ledger.failure_restarts;
      }
      const double next = proposal(policy, step.dz, outcome.factor);
      const bool floor = next < policy.dz_min;
      if (bounds.replay && !floor) {
        // A replay cannot reject: its field has diverged (`replay_step`).
        state.proposal = next;
        result.reason = Reason::diverged;
        result.replay_dz = step.dz;
        result.replay_end = step.end;
        result.replay_norm = norm;
        return result;
      }
      if (floor) {
        // A floor leaves the proposal; a replay's is raised unrecorded. Any other
        // attempt is recorded first (`HostAdamsMarch._reject`, solprop issue #651);
        // a failure of its release is the host's to keep beside the floor.
        if (!bounds.replay) {
          record(step.end, step.dz, norm, false, trial.order);
          try {
            attempt.end(HostOutcome::rejected);
          } catch (...) { // NOLINT(bugprone-empty-catch) - kept by the host, see above
          }
        }
        return floored(result, next);
      }
      record(step.end, step.dz, norm, false, trial.order);
      state.proposal = next;
      try {
        attempt.end(HostOutcome::rejected);
      } catch (const std::exception& error) {
        fail(result, Stage::trial, error);
        return result;
      }
    } else {
      // The new sample takes the lowest row the kept entries do not use.
      const std::size_t keep = std::min(policy.order, state.history.size());
      std::vector<Entry> kept(state.history.end() - static_cast<std::ptrdiff_t>(keep),
                              state.history.end());
      std::size_t free = 0;
      for (;; ++free)
        if (std::ranges::none_of(
                kept, [free](const Entry& entry) { return entry.row == free; }))
          break;
      try {
        engine.accept(step.dz, free, trial, kept);
      } catch (const std::exception& error) {
        fail(result, Stage::accept, error);
        return result;
      }
      kept.push_back(
          Entry{.z = state.z + step.dz, .identity = Identity::predicted, .row = free});
      state.history = std::move(kept);
      ++state.ledger.accepted_steps;
      state.rejections = 0;
      result.orders.push_back(trial.order);
      const OrderChoice choice =
          choose_order(policy, trial, norms.data(), step.dz, bounds.quiet);
      state.order = choice.stored;
      state.last_rejected = false;
      // The position, and a kink's restart, move in the same commit (SEP 39 4.4).
      result.stepped = true;
      result.step_z = state.z;
      result.step_dz = step.dz;
      result.step_order = trial.order;
      result.step_nodes = trial.nodes;
      result.step_carrier = engine.step_carrier(trial.order);
      state.z = step.end;
      if (step.kink) {
        state.history.clear();
        ++state.ledger.restarts;
      }
      const double next =
          proposal(policy, step.dz,
                   factor(policy, choice.norm, choice.control, policy.max_growth));
      record(step.end, step.dz, norm, true, trial.order);
      // After the commit (SEP 49 section 6.3): a failure here returns the committed
      // attempt with the error, its proposal and count kept. It is the reason the
      // march stops, before the floor and the watch, as the reference's record raises
      // before its floor check.
      try {
        attempt.end(HostOutcome::accepted);
      } catch (const std::exception& error) {
        state.proposal = next;
        ++accepted;
        if (bounds.replay)
          ++state.cursor;
        fail(result, Stage::accept, error);
        return result;
      }
      if (next < policy.dz_min)
        return floored(result, next);
      state.proposal = next;
      ++accepted;
      if (bounds.replay)
        ++state.cursor;
      if (bounds.watch) {
        watch::Verdict verdict = watch::Verdict::none;
        try {
          verdict = take_check();
        } catch (const std::exception& error) {
          fail(result, Stage::accept, error);
          return result;
        }
        if (verdict != watch::Verdict::none) {
          result.reason = Reason::watch;
          result.verdict = verdict;
          return result;
        }
      }
      if (!running()) {
        result.reason = Reason::reached;
        return result;
      }
      // A replay's next step is its schedule's (`HostSession._next_step`).
      const double ahead =
          !bounds.replay
              ? state.proposal
              : (state.cursor < n_steps ? schedule.steps[state.cursor] : 0.0);
      if ((bounds.host_step > 0 && accepted == bounds.host_step) ||
          read_due(bounds, state.z, ahead)) {
        result.reason = Reason::host_step;
        return result;
      }
      if (!bounds.watch && bounds.monitor &&
          (bounds.first_check ||
           state.z - bounds.last_check >= bounds.check_interval)) {
        result.reason = Reason::monitor;
        return result;
      }
      // A halt, at this accepted endpoint (SEP 47 section 5.5).
      if (halt_requested(bounds)) {
        result.reason = Reason::halted;
        return result;
      }
    }
    // A stop, after the attempt's commit and accounting (SEP 47 section 5.5).
    if (stop_requested(bounds)) {
      result.reason = Reason::stopped;
      return result;
    }
    if (result.rows.size() / row_columns >= bounds.max_attempts ||
        elapsed() >= bounds.max_seconds) {
      result.reason = Reason::bound;
      return result;
    }
    // A full buffer, like the call's bound, ends a call only where no host event does.
    if (bounds.watch && result.reading_rows.size() >= bounds.watch_capacity) {
      result.reason = Reason::capacity;
      return result;
    }
  }
  result.reason = Reason::reached;
  return result;
}

} // namespace solprop_native::march
