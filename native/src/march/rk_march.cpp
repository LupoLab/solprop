// SPDX-FileCopyrightText: 2026 John C. Travers and contributors
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The Runge-Kutta march, implemented (rk_march.hpp, solprop SEP 45): a trial's stage
// positions and scaled error norms, the controller's functions, and `run`, the adaptive
// loop (and a schedule's replay) up to a host event: an accepted step with host work, a
// landing, the call's bound or budget, the floor, or a native error. Every function
// performs the operations of the solprop function it is named after, in order, and
// treats a NaN as Python's comparisons do.

#include "solprop_native/march/rk_march.hpp"

#include "solprop_native/runtime/refuse.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <exception>
#include <limits>
#include <optional>
#include <stdexcept>

// As in adams_march.cpp (solprop #135): the optimize attribute this pragma gives every
// function below keeps GCC from inlining it into a contracting caller under link-time
// optimisation. Clang carries the file's setting on each instruction.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("fp-contract=off")
#endif

namespace solprop_native::rk {

std::vector<double> positions(const double z, const double dz,
                              const std::vector<double>& nodes) {
  std::vector<double> out;
  out.reserve(nodes.size() + 1);
  for (const double node : nodes) {
    const double offset = node * dz;
    out.push_back(z + offset);
  }
  out.push_back(z + dz);
  return out;
}

double score(const double* partials, const std::size_t slots, const double rtol,
             const double atol) {
  double sums[3] = {0.0, 0.0, 0.0};
  for (std::size_t row = 0; row < 3; ++row)
    for (std::size_t slot = 0; slot < slots; ++slot)
      sums[row] += partials[row * slots + slot];
  const double old = std::sqrt(sums[0]);
  const double advanced = std::sqrt(sums[1]);
  const double residual = std::sqrt(sums[2]);
  // `rtol * max(norm_y, norm_y_new) + atol`, Python's `max`.
  const double larger = advanced > old ? advanced : old;
  const double scaled = rtol * larger;
  return residual / (scaled + atol);
}

std::vector<double> weighted_scale(const double* partials, const std::size_t slots,
                                   const double rtol, const double atol,
                                   const std::vector<double>& weights) {
  double sums[2] = {0.0, 0.0};
  for (std::size_t row = 0; row < 2; ++row)
    for (std::size_t slot = 0; slot < slots; ++slot)
      sums[row] += partials[row * slots + slot];
  const double old = std::sqrt(sums[0]);
  const double advanced = std::sqrt(sums[1]);
  const double larger = advanced > old ? advanced : old;
  std::vector<double> scale(weights.size());
  for (std::size_t bin = 0; bin < weights.size(); ++bin) {
    // NumPy's `rtol * weights * max(...) + atol`: left to right, each rounded.
    const double weighted = rtol * weights[bin];
    const double product = weighted * larger;
    scale[bin] = product + atol;
  }
  return scale;
}

double weighted_score(const std::vector<double>& partials) {
  double sum = 0.0;
  for (const double value : partials)
    sum += value;
  return std::sqrt(sum);
}

double strict_probe(const double a, const double b, const double c) {
  const double product = a * b;
  return product + c;
}

namespace {

/** Python's `min(a, b)`. */
double py_min(const double a, const double b) { return b < a ? b : a; }

/** Python's `max(a, b)`. */
double py_max(const double a, const double b) { return b > a ? b : a; }

/** Record a native failure's stage, its solprop error class and its message. */
void fail(march::Result& result, const march::Stage stage,
          const std::exception& error) {
  result.reason = march::Reason::error;
  result.stage = stage;
  result.message = error.what();
  if (dynamic_cast<const EnvelopeConvergenceError*>(&error) != nullptr)
    result.category = march::Category::convergence;
  else if (dynamic_cast<const BackendRefusal*>(&error) != nullptr)
    result.category = march::Category::refused;
  else if (dynamic_cast<const std::invalid_argument*>(&error) != nullptr)
    result.category = march::Category::value;
  else
    result.category = march::Category::backend;
}

/** A march's lattice of phase planes (solprop SEP 57 section 4.4): the cursor the
    session started at a unit boundary, the open phase before an attempt where no unit
    is open (`LatticeCursor.open`), and the plane a committed step landed on, applied
    inside its commit (`LatticeCursor.committed`). Inert without a lattice. */
class Planes {
public:
  Planes(const Policy& policy, State& state, Engine& engine, march::Result& result)
      : lattice_(policy.lattice ? &*policy.lattice : nullptr), state_(state),
        engine_(engine), result_(result) {
    if (lattice_ != nullptr && !state_.lattice)
      throw std::invalid_argument(
          "a march on a lattice of phase planes needs its cursor");
  }
  /** Whether the committed state is the field: no unit of the lattice is open. */
  [[nodiscard]] bool at_boundary() const {
    return lattice_ == nullptr || !state_.lattice.value().opened;
  }
  /** The next plane's position, the landing rule's `phase_plane`; none past the last.
   */
  [[nodiscard]] std::optional<double> next() const {
    if (lattice_ == nullptr)
      return std::nullopt;
    const auto following = state_.lattice.value().plane + 1;
    if (following >= lattice_->n_planes)
      return std::nullopt;
    return march::position(*lattice_, following);
  }
  /** The next unit's open phase where none is open; true when it failed. */
  bool open() {
    if (lattice_ == nullptr || !at_boundary())
      return false;
    auto& cursor = state_.lattice.value();
    try {
      engine_.plane(march::PlaneKind::open,
                    march::interval_after(*lattice_, cursor.plane),
                    march::taper_at(*lattice_, cursor.plane, march::PlaneKind::open));
    } catch (const std::exception& error) {
      fail(result_, march::Stage::accept, error);
      return true;
    }
    cursor.opened = true;
    return false;
  }
  /** The plane a step ending at `end` reached, within `tolerance`, applied; a step
      past it is refused. */
  void committed(const double end, const double tolerance) {
    const auto ahead = next();
    if (!ahead || end < *ahead - tolerance)
      return;
    if (end > *ahead + tolerance)
      refuse("a step ended at z = ", end, " m, past the index profile's plane at ",
             *ahead, " m: a step never crosses a plane");
    auto& cursor = state_.lattice.value();
    ++cursor.plane;
    const bool boundary = cursor.plane % 2 == 0;
    const auto kind = boundary ? march::PlaneKind::close : march::PlaneKind::middle;
    engine_.plane(kind, march::interval_before(*lattice_, cursor.plane),
                  march::taper_at(*lattice_, cursor.plane, kind));
    if (boundary) {
      cursor.opened = false;
      ++result_.units;
    }
  }

private:
  const march::Lattice* lattice_;
  State& state_;
  Engine& engine_;
  march::Result& result_;
};

} // namespace

double equivalent(const Policy& policy, const double norm, const double dz_taken,
                  const double dz_proposed) {
  // `PIController.equivalent_norm`: a non-finite norm as it is, else the norm the
  // proposal would have scored, `norm * (dz_proposed / dz_taken) ** (q + 1)`.
  if (!std::isfinite(norm))
    return norm;
  return norm * std::pow(dz_proposed / dz_taken, policy.power);
}

bool accepts(const Policy& policy, const double norm) {
  if (!std::isfinite(norm))
    return false;
  return policy.reject_free || norm <= 1.0;
}

double propose(const Policy& policy, const std::deque<double>& norms) {
  // `PIController.propose`, with the lag's unit factors until the history fills.
  const auto length = static_cast<std::ptrdiff_t>(norms.size());
  const std::ptrdiff_t index = length - 1 - static_cast<std::ptrdiff_t>(policy.lag);
  if (index < 0)
    return 1.0;
  const double current = norms[static_cast<std::size_t>(index)];
  if (!std::isfinite(current))
    return policy.min_factor;
  if (current <= 0.0)
    return policy.max_factor;
  double previous = index >= 1 ? norms[static_cast<std::size_t>(index - 1)] : 1.0;
  if (!std::isfinite(previous) || previous <= 0.0)
    previous = 1.0;
  const double first = policy.safety * std::pow(1.0 / current, policy.beta1);
  const double factor = first * std::pow(1.0 / previous, policy.beta2);
  return py_min(py_max(factor, policy.min_factor), policy.max_factor);
}

double rejection_factor(const Policy& policy, const double norm) {
  if (!std::isfinite(norm))
    return policy.min_factor;
  if (norm <= 0.0)
    return 1.0;
  const double factor = policy.safety * std::pow(1.0 / norm, policy.exponent);
  return py_min(py_max(factor, policy.min_factor), 1.0);
}

double start_factor(const Policy& policy, const double norm) {
  if (!std::isfinite(norm) || norm <= 0.0)
    return norm == 0.0 ? policy.start_growth : policy.min_factor;
  const double factor = policy.safety * std::pow(1.0 / norm, policy.exponent);
  return py_min(py_max(factor, policy.min_factor), policy.start_growth);
}

double limited(const Policy& policy, const double dz, const double factor) {
  return py_min(dz * factor, policy.dz_max);
}

Result run(const Policy& policy, State& state, Engine& engine,
           const march::Bounds& bounds, const march::Schedule& schedule) {
  using Clock = std::chrono::steady_clock;
  const auto started = Clock::now();
  Result out;
  march::Result& result = out.march;
  const double target = bounds.target;
  const int ulps = policy.landings.landing_ulps;
  std::uint64_t accepted = 0;
  const auto elapsed = [&] {
    return std::chrono::duration<double>(Clock::now() - started).count();
  };
  const auto record = [&](const double end, const double dz, const double norm,
                          const bool kept) {
    result.rows.insert(
        result.rows.end(),
        {end, dz, std::isfinite(norm) ? norm : std::numeric_limits<double>::infinity(),
         kept ? 1.0 : 0.0, 0.0, elapsed()});
  };
  const auto floor = [&](const FloorSite site, const double proposed) {
    result.reason = march::Reason::floor;
    result.floor_proposal = proposed;
    out.floor_site = site;
  };
  const auto remember = [&](const double norm) {
    state.norms.push_back(norm);
    while (state.norms.size() > policy.lag + 2)
      state.norms.pop_front();
  };
  // The step's boundary check, as the Adams march takes it (SEP 45 4.8); true when the
  // call returns.
  const auto watched = [&] {
    if (!bounds.watch)
      return false;
    const auto& rules = bounds.watch_policy;
    watch::Verdict verdict = watch::Verdict::none;
    if (bounds.owner != nullptr) {
      // A session's owning monitor checks the step itself (SEP 47 section 6.4).
      try {
        verdict = watch::owned_check(
            *bounds.owner, [&engine] { return engine.reading(); }, state.z,
            bounds.replay, schedule.steps, state.cursor);
      } catch (const std::exception& error) {
        fail(result, march::Stage::accept, error);
        return true;
      }
    } else if (!watch::due(rules, state.watch, state.z)) {
      watch::skip(state.watch);
    } else {
      std::vector<double> reading;
      try {
        reading = engine.reading();
        if (reading.size() < watch::reading_head ||
            (rules.crossing && reading.size() < watch::reading_head + watch::buckets))
          throw std::invalid_argument("a boundary reading is too short for its policy");
      } catch (const std::exception& error) {
        fail(result, march::Stage::accept, error);
        return true;
      }
      result.reading_size = reading.size();
      result.readings.insert(result.readings.end(), reading.begin(), reading.end());
      result.reading_rows.push_back(result.rows.size() / march::row_columns - 1);
      verdict = watch::check(rules, state.watch, reading.data(), state.z);
      // `_refuse_scheduled_crossing`: the longest scheduled step before the next check
      // against the cap this check read.
      if (verdict == watch::Verdict::none &&
          watch::refused_crossing(
              rules.crossing, bounds.replay, schedule.steps, state.cursor,
              watch::steps_to_check(rules, state.watch), state.watch.cap) > 0.0)
        verdict = watch::Verdict::refuse;
    }
    if (verdict == watch::Verdict::none)
      return false;
    result.reason = march::Reason::watch;
    result.verdict = verdict;
    return true;
  };
  // A transverse index profile's lattice (solprop SEP 57 section 4.4).
  Planes planes(policy, state, engine, result);
  const auto at_boundary = [&planes] { return planes.at_boundary(); };
  const auto open = [&planes] { return planes.open(); };
  // The host's events after a committed step, the next step being `ahead`; true when
  // the call returns.
  const auto host_event = [&](const double ahead) {
    // The transverse edge is read on the host before a step would carry past its
    // next read (`TransverseEdge.due`, solprop SEP 40 section 5.3).
    const bool read_due =
        bounds.has_read_at &&
        state.z + ahead >= bounds.read_at - 1e-12 * py_max(std::abs(state.z), 1.0);
    // The periodic statistics on a lattice are counted in units (SEP 57 section 4.4).
    const bool unit_due =
        bounds.host_units > 0 && at_boundary() && result.units == bounds.host_units;
    if ((bounds.host_step > 0 && accepted == bounds.host_step) || read_due ||
        unit_due) {
      result.reason = march::Reason::host_step;
      return true;
    }
    // Beside a transverse edge solprop takes the monitor's checks itself, by its
    // distance test (`BoundaryMonitor.due`).
    if (!bounds.watch && bounds.monitor &&
        (bounds.first_check || state.z - bounds.last_check >= bounds.check_interval)) {
      result.reason = march::Reason::monitor;
      return true;
    }
    // A halt, at this accepted endpoint (SEP 47 section 5.5), where the state is the
    // field: on a lattice, at a unit boundary only (SEP 57 section 4.4).
    if (at_boundary() && march::halt_requested(bounds)) {
      result.reason = march::Reason::halted;
      return true;
    }
    return false;
  };
  // A stop, after the attempt's commit and accounting (SEP 47 section 5.5), the
  // call's own bound, and the readings' buffer; true when the call returns.
  const auto bounded = [&] {
    if (at_boundary() && march::stop_requested(bounds)) {
      result.reason = march::Reason::stopped;
      return true;
    }
    if (result.rows.size() / march::row_columns >= bounds.max_attempts ||
        elapsed() >= bounds.max_seconds) {
      result.reason = march::Reason::bound;
      return true;
    }
    if (bounds.watch && result.reading_rows.size() >= bounds.watch_capacity) {
      result.reason = march::Reason::capacity;
      return true;
    }
    return false;
  };
  if (bounds.watch && bounds.owner == nullptr)
    watch::validate(bounds.watch_policy);
  if (bounds.replay) {
    // `RungeKuttaMarch.replay_to` (SEP 45 phase 4): the schedule's steps as given,
    // never rejected, each recorded after its commit with its raw norm; a non-finite
    // norm stops the run, the step uncommitted.
    const std::size_t n_steps = schedule.steps.size();
    if (schedule.edges.size() != n_steps + 1)
      throw std::invalid_argument("a schedule has one edge more than its steps");
    const auto running = [&] {
      return state.cursor < n_steps && state.z < target - bounds.slack;
    };
    // A stop already requested ends the call before its first attempt.
    if (running() && at_boundary() && march::stop_requested(bounds)) {
      result.reason = march::Reason::stopped;
      return out;
    }
    while (running()) {
      if (open())
        return out;
      const double dz = schedule.steps[state.cursor];
      double norm = 0.0;
      try {
        norm = engine.trial(state.z, dz);
      } catch (const std::exception& error) {
        fail(result, march::Stage::trial, error);
        return out;
      }
      const double end = schedule.edges[state.cursor + 1];
      if (!std::isfinite(norm)) {
        result.reason = march::Reason::diverged;
        result.replay_dz = dz;
        result.replay_end = end;
        result.replay_norm = norm;
        return out;
      }
      try {
        engine.accept(dz);
        ++state.cursor;
        state.z = end;
        planes.committed(end, bounds.slack);
      } catch (const std::exception& error) {
        fail(result, march::Stage::accept, error);
        return out;
      }
      record(end, dz, norm, true);
      remember(norm);
      ++accepted;
      if (watched())
        return out;
      if (!running()) {
        result.reason = march::Reason::reached;
        return out;
      }
      // A replay's next step is its schedule's (`HostSession._next_step`).
      if (host_event(state.cursor < n_steps ? schedule.steps[state.cursor] : 0.0) ||
          bounded())
        return out;
    }
    result.reason = march::Reason::reached;
    return out;
  }
  // Interpolated planes are stepped across: the march lands on the run's end and its
  // kinks (`RungeKuttaMarch.march_to`), and returns the step that crosses the target.
  const bool dense = policy.landings.interpolate;
  const double z_end = dense ? policy.landings.z_end : target;
  // A stop already requested ends the call before its first attempt.
  if (!march::reached(state.z, target, ulps) && at_boundary() &&
      march::stop_requested(bounds)) {
    result.reason = march::Reason::stopped;
    return out;
  }
  // `RungeKuttaMarch`'s commit tolerance for a plane: a step capped a few ulps short of
  // it has reached it (`LANDING_ULPS`).
  const double plane_slack = ulps * march::ulp(policy.landings.z_end);
  while (!march::reached(state.z, target, ulps)) {
    if (open())
      return out;
    // The landing candidate: the proposal capped by the quiet collar's interval, the
    // transverse edge's ceiling and the split collar's cap, in that order; the
    // proposal itself is unchanged.
    const double proposal = state.proposal;
    double candidate = march::quiet_capped(policy.landings, proposal, bounds.quiet);
    // The transverse edge's ceiling (`TransverseEdge.ceiling`): infinite without one.
    candidate = py_min(candidate, bounds.read_spacing);
    candidate = py_min(candidate, march::split_cap(bounds, state.watch));
    march::Landing stop;
    double norm = 0.0;
    try {
      stop = march::landing(policy.landings, state.z, candidate, z_end, planes.next());
      norm = engine.trial(state.z, stop.dz);
    } catch (const std::exception& error) {
      fail(result, march::Stage::trial, error);
      return out;
    }
    const double equivalent_norm = equivalent(policy, norm, stop.dz, proposal);
    const bool kept = accepts(policy, norm);
    const double end = stop.landed ? stop.z_target : state.z + stop.dz;
    record(end, stop.dz, norm, kept);
    if (!kept) {
      const double next =
          limited(policy, proposal, rejection_factor(policy, equivalent_norm));
      if (next < policy.dz_min) {
        floor(FloorSite::rejection, next);
        return out;
      }
      state.proposal = next;
    } else {
      // NOLINTNEXTLINE(readability-suspicious-call-argument): solprop's reached(target, z)
      if (dense && !march::reached(target, end, ulps)) {
        if (!bounds.extend) {
          // solprop records the step's extension from the state before it, then
          // finishes and commits it with the reference's own code.
          result.reason = march::Reason::dense;
          out.pending_equivalent = equivalent_norm;
          return out;
        }
        // A native session's: the extension from the state before the step, then
        // the step finished and committed here (`RungeKuttaMarch.march_to`'s order).
        try {
          engine.extend(state.z, stop.dz);
        } catch (const std::exception& error) {
          fail(result, march::Stage::accept, error);
          return out;
        }
      }
      try {
        engine.accept(stop.dz);
        state.z = end;
        planes.committed(end, plane_slack);
      } catch (const std::exception& error) {
        fail(result, march::Stage::accept, error);
        return out;
      }
      remember(equivalent_norm);
      double held = proposal;
      if (policy.auto_init && state.norms.size() == 1) {
        // The start-up rule: the deadbeat step, and the norm it would have scored.
        const double factor = start_factor(policy, equivalent_norm);
        const double next = limited(policy, held, factor);
        if (next < policy.dz_min) {
          floor(FloorSite::start_up, next);
          return out;
        }
        state.norms.back() = factor >= policy.start_growth
                                 ? 0.0
                                 : equivalent(policy, equivalent_norm, held, next);
        held = next;
        state.proposal = next;
      }
      const double next = limited(policy, held, propose(policy, state.norms));
      if (next < policy.dz_min) {
        floor(FloorSite::proposal, next);
        return out;
      }
      state.proposal = next;
      ++accepted;
      if (watched())
        return out;
      if (march::reached(state.z, target, ulps)) {
        result.reason = march::Reason::reached;
        return out;
      }
      if (host_event(state.proposal))
        return out;
    }
    if (bounded())
      return out;
  }
  result.reason = march::Reason::reached;
  return out;
}

} // namespace solprop_native::rk
