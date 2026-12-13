// SPDX-FileCopyrightText: 2026 John C. Travers and contributors
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The march engines, implemented (engines.hpp): `carrier_frame`; `ResidentEngine`'s
// startup, trial, accept, carrier chord and boundary reading over the general state,
// with the host source's attempt hooks (solprop SEP 49) and `MarchFault` injection;
// `ResidentRungeKutta`'s trial, weighted norm, accept and dense extension;
// `GeneralResident`'s field, statistics and edge readings for a native session; and the
// scripted engines, which score a script of norms and log what the march asked.

#include "solprop_native/march/engines.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <csignal>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace solprop_native::engines {

void phase_plane(GeneralState& state, const march::PlaneKind kind, const double delta,
                 const std::optional<march::PlaneTaper>& taper) {
  std::array<double, 4> numbers{};
  std::uint64_t interval = 0;
  std::size_t count = 0;
  if (taper) {
    numbers = {taper->radius, taper->contrast, taper->centre_radius,
               taper->centre_contrast};
    interval = taper->interval;
    count = numbers.size();
  }
  state.phase_plane(static_cast<int>(kind), delta,
                    std::span<const double>(numbers.data(), count), interval);
}

void carrier_frame(ExponentialWeights& weights, const std::vector<double>& values,
                   const std::size_t rows) {
  if (values.empty())
    return;
  if (rows > adams_max_samples || values.size() != 1 + 2 * rows)
    throw std::invalid_argument(
        "the carrier frame's rotations have inconsistent extents");
  weights.shifted = true;
  weights.shift = values[0];
  weights.unshift_re = std::cos(values[0]);
  weights.unshift_im = -std::sin(values[0]);
  for (std::size_t t = 0; t < rows; ++t) {
    weights.factor_re[t] = values[1 + 2 * t];
    weights.factor_im[t] = values[2 + 2 * t];
  }
}

ResidentEngine::ResidentEngine(GeneralState& state, const stage::Tables& tables,
                               stage::Anchor& anchor, const bool fused,
                               const bool compensated, const bool interpolate,
                               std::optional<MarchFault>& fault)
    : state_(state), tables_(tables), anchor_(anchor), fused_(fused),
      compensated_(compensated), interpolate_(interpolate), fault_(fault) {}

void ResidentEngine::begin_attempt(const std::uint64_t cost) {
  if (auto* host = state_.host_source())
    host->begin(cost);
}

void ResidentEngine::end_attempt(const HostOutcome outcome) {
  if (auto* host = state_.host_source())
    host->end(outcome);
}

void ResidentEngine::start(const double z) {
  inject(march::Stage::startup);
  // A host source evaluates the startup sample at the accepted state (SEP 49).
  state_.host_evaluation(z, HostPurpose::startup);
  const auto row = stage::row(tables_, anchor_, z, z);
  state_.adams_start(0, stage::trial(tables_, row));
  if (compensated_)
    // The startup sample's rate is read on the far side of a kink.
    state_.adams_compensation_start(0, stage::rate(tables_, z, false));
}

void ResidentEngine::trial(const double z, const double dz,
                           const march::Stencil& stencil, double* norms) {
  inject(march::Stage::trial);
  std::size_t highest = 0;
  for (std::size_t index = 0; index < stencil.n_orders; ++index)
    highest = std::max(highest, stencil.orders[index]);
  const std::size_t slots = std::min(std::max(highest, stencil.order), stencil.held);
  // The trial's one source evaluation is the predictor's, at the step's end.
  state_.host_evaluation(z + dz, HostPurpose::predictor);
  if (fused_) {
    // The interaction formulation: the history transported to the anchor, the
    // source evaluated at the step's end (solprop's `InteractionHistory._trial`,
    // `numpy_ref/multistep.py`).
    const auto weights = stage::fused_weights(stencil.nodes.data(), stencil.held,
                                              stencil.rows.data(), slots, stencil.order,
                                              stencil.orders.data(), stencil.n_orders);
    const auto row = stage::row(tables_, anchor_, z, z + dz);
    const auto found =
        state_.adams_fused_trial(dz, weights, {}, stage::trial(tables_, row));
    if (found.size() < stencil.n_orders)
      throw std::logic_error("the trial returned fewer norms than it scored");
    std::copy(found.begin(),
              found.begin() + static_cast<std::ptrdiff_t>(stencil.n_orders), norms);
    return;
  }
  auto weights = stage::weights(stencil.nodes.data(), stencil.held, stencil.rows.data(),
                                slots, stencil.order, stencil.orders.data(),
                                stencil.n_orders, compensated_);
  const double end = z + dz;
  if (tables_.chord != stage::Chord::none) {
    // The carrier frame (solprop's `ExponentialHistory._trial`): the chord's shift
    // and each history row's rotation exp(i shift (1 - theta_t)).
    const double shift = stage::chord(tables_, z, end);
    const std::size_t rows = weights.width - 1;
    carrier_.assign(1 + 2 * rows, 0.0);
    carrier_[0] = shift;
    for (std::size_t t = 0; t < rows; ++t) {
      const double span = 1.0 - stencil.nodes[t];
      carrier_[1 + 2 * t] = std::cos(shift * span);
      carrier_[2 + 2 * t] = std::sin(shift * span);
    }
    carrier_frame(weights, carrier_, rows);
  }
  const auto row = stage::row(tables_, anchor_, z, end);
  const auto step = stage::trial(tables_, row);
  const auto sample = stage::sample(tables_, anchor_, step, end);
  const auto rate = compensated_ ? stage::rate(tables_, end) : std::vector<double>{};
  const auto found =
      state_.adams_exponential_trial(dz, weights, {}, step, sample, rate);
  if (found.size() < stencil.n_orders)
    throw std::logic_error("the trial returned fewer norms than it scored");
  std::copy(found.begin(),
            found.begin() + static_cast<std::ptrdiff_t>(stencil.n_orders), norms);
}

void ResidentEngine::accept(const double dz, const std::size_t free,
                            const march::Stencil& stencil,
                            const std::vector<march::Entry>& kept) {
  inject(march::Stage::accept);
  AdamsWeights dense;
  for (std::size_t t = 0; t < stencil.order; ++t)
    dense.slot[t] = stencil.rows[t];
  dense.width = interpolate_ ? stencil.order + 1 : 0;
  if (fused_) {
    // The kept rows are transported to the step's end, oldest first.
    AdamsWeights keep;
    for (std::size_t t = 0; t < kept.size(); ++t)
      keep.slot[t] = kept[t].row;
    keep.width = kept.size();
    state_.adams_fused_accept(dz, keep, free, dense);
  } else {
    state_.adams_exponential_accept(dz, free, dense);
  }
  // The step's quadrature score, which solprop's accepted-step hook reads.
  state_.promote_fsal();
}

double ResidentEngine::chord_phase(const double z1, const double z2) {
  // The chord's largest phase over the interval (`HostHistory.chord_phase`).
  return std::fabs(stage::chord(tables_, z1, z2));
}

std::vector<double> ResidentEngine::step_carrier(const std::size_t order) {
  if (carrier_.empty())
    return {};
  return {carrier_.begin(),
          carrier_.begin() + static_cast<std::ptrdiff_t>(1 + 2 * order)};
}

std::vector<double> ResidentEngine::reading() { return state_.monitor_reading(); }

void ResidentEngine::inject(const march::Stage stage) {
  if (!fault_ || fault_->stage != stage)
    return;
  if (fault_->after > 0) {
    --fault_->after;
    return;
  }
  const auto category = fault_->category;
  const int signal = fault_->signal;
  const bool in_source = fault_->in_source;
  fault_.reset();
  if (signal != 0) {
    // Python's handler only notes it: it runs once the call returns to Python.
    static_cast<void>(std::raise(signal));
    return;
  }
  const auto raise = [category] {
    if (category == march::Category::convergence)
      throw EnvelopeConvergenceError("an injected native failure");
    if (category == march::Category::value)
      throw std::invalid_argument("an injected native failure");
    throw std::runtime_error("an injected native failure");
  };
  if (in_source) {
    // Raised by the stage's own source evaluation, inside its swap.
    state_.arm_source_fault(raise);
    return;
  }
  raise();
}

ResidentRungeKutta::ResidentRungeKutta(GeneralState& state, Trial trial,
                                       const double rtol, const double atol,
                                       const std::vector<double>& weights)
    : state_(state), trial_(std::move(trial)), rtol_(rtol), atol_(atol),
      weights_(weights) {}

double ResidentRungeKutta::trial(const double z, const double dz) {
  const auto partials = trial_(z, dz);
  if (!weights_.empty())
    return weighted_norm(state_, partials, rtol_, atol_, weights_);
  return rk::score(partials.data(), partials.size() / 3, rtol_, atol_);
}

double ResidentRungeKutta::weighted_norm(GeneralState& state,
                                         const std::vector<double>& partials,
                                         const double rtol, const double atol,
                                         const std::vector<double>& weights) {
  const auto scale =
      rk::weighted_scale(partials.data(), partials.size() / 3, rtol, atol, weights);
  return rk::weighted_score(state.weighted_error(scale));
}

void ResidentRungeKutta::accept(const double dz) {
  state_.promote_fsal();
  state_.finish(dz);
}

std::vector<double> ResidentRungeKutta::reading() { return state_.monitor_reading(); }

void ResidentRungeKutta::plane(const march::PlaneKind kind, const double delta,
                               const std::optional<march::PlaneTaper>& taper) {
  // After the accept's promotion and finish (`promote_fsal`, `finish`): the plane
  // changes the state, so the stage kept for first-same-as-last is not the next one's.
  phase_plane(state_, kind, delta, taper);
  state_.clear_fsal();
}

void ResidentRungeKutta::extend(const double z, const double dz) {
  if (!extension_)
    throw std::logic_error("this Runge-Kutta engine holds no dense extension");
  extension_(z, dz);
}

GeneralResident::GeneralResident(GeneralState& state, const std::size_t elements,
                                 const std::size_t n_omega)
    : state_(state), elements_(elements), n_omega_(n_omega) {}

const double* GeneralResident::host_field() {
  // `Complex` is two doubles, real then imaginary (static-asserted by the bindings).
  return reinterpret_cast<const double*>(state_.host_field());
}

void GeneralResident::field_to_host(double* out) {
  state_.field_to_host(std::span<Complex>(reinterpret_cast<Complex*>(out), elements_));
}

void GeneralResident::count_to_host(const std::size_t bytes) {
  state_.count_to_host(bytes);
}

std::vector<double> GeneralResident::statistics(const session::StatisticsRecipe& recipe,
                                                const double z) {
  if (recipe.empty())
    throw std::logic_error("no statistics were prepared");
  // The one native implementation of each statistic, plane and periodic alike.
  return statistics::evaluate(state_, *recipe.plan, z);
}

void GeneralResident::hold_launch(const double z) { state_.hold_launch(z); }

std::vector<double> GeneralResident::boundary_reading() {
  return state_.monitor_reading();
}

double GeneralResident::quadrature_peak() { return state_.quadrature_peak(); }
std::array<double, 3> GeneralResident::stiffness_peak() {
  return state_.stiffness_peak();
}

transverse::Reading GeneralResident::edge_reading(const bool faces, const bool whole,
                                                  const bool totals, const bool strip,
                                                  const bool current) {
  // The state's reading where it lives (solprop SEP 44), laid out as the reference's
  // `NumpyWorkspace.edge_reading` lays it out: the faces' four sums, then the clip's
  // and the totals' for every node, or a collar's totals alone.
  const EdgeNumbers numbers = state_.edge_reading(faces, whole, totals, strip, current);
  transverse::Reading reading;
  const auto four = [&numbers](const std::size_t first) {
    if (numbers.sums.size() < first + 4)
      throw std::logic_error("a transverse edge reading is short of its sums");
    std::array<double, 4> values{};
    for (std::size_t index = 0; index < 4; ++index)
      values[index] = numbers.sums[first + index];
    return values;
  };
  if (faces) {
    reading.faces = four(0);
    reading.columns = numbers.columns;
    if (whole) {
      reading.clip = four(4);
      reading.totals = four(8);
    } else if (totals) {
      reading.totals = four(4);
    }
    if (strip)
      reading.strip = numbers.strip;
  }
  if (current)
    reading.current = numbers.current;
  return reading;
}

void GeneralResident::set_collar_quiet(const bool quiet) {
  // As the reference's `HostSession._set_collar_quiet`: the reused stage was evaluated
  // under the other setting, so it is dropped.
  state_.set_absorber_quiet(quiet);
  state_.clear_fsal();
}

ScriptedEngine::ScriptedEngine(std::vector<double> norms, const double carrier_rate,
                               std::vector<ScriptedEvent>& log)
    : norms_(std::move(norms)), carrier_rate_(carrier_rate), log_(log) {}

void ScriptedEngine::start(const double z) {
  ScriptedEvent event;
  event.start = true;
  event.z = z;
  log_.push_back(std::move(event));
}

void ScriptedEngine::trial(const double z, const double dz,
                           const march::Stencil& stencil, double* norms) {
  if ((next_ + 1) * 3 > norms_.size())
    throw std::runtime_error("the script ran out of norms");
  ScriptedEvent event;
  event.z = z;
  event.dz = dz;
  event.nodes.assign(stencil.nodes.begin(),
                     stencil.nodes.begin() + static_cast<std::ptrdiff_t>(stencil.held));
  event.slots.assign(stencil.rows.begin(),
                     stencil.rows.begin() + static_cast<std::ptrdiff_t>(stencil.held));
  event.order = stencil.order;
  event.orders.assign(stencil.orders.begin(),
                      stencil.orders.begin() +
                          static_cast<std::ptrdiff_t>(stencil.n_orders));
  log_.push_back(std::move(event));
  for (std::size_t index = 0; index < stencil.n_orders; ++index)
    norms[index] = norms_[next_ * 3 + index];
  ++next_;
}

void ScriptedEngine::accept(double /*dz*/, const std::size_t free,
                            const march::Stencil& /*stencil*/,
                            const std::vector<march::Entry>& /*kept*/) {
  log_.back().free = free;
}

double ScriptedEngine::chord_phase(const double z1, const double z2) {
  // A constant chord turning by `carrier_rate` per metre, as solprop's harness
  // forms it: the imaginary part of (1j rate)(z2 - z1).
  return std::fabs(carrier_rate_ * (z2 - z1));
}

ScriptedRungeKutta::ScriptedRungeKutta(const std::vector<double>& norms,
                                       std::size_t& next, const double h0,
                                       const double power,
                                       std::vector<ScriptedTrial>& log)
    : norms_(norms), next_(next), h0_(h0), power_(power), log_(log) {}

double ScriptedRungeKutta::trial(const double z, const double dz) {
  if (next_ >= norms_.size())
    throw std::out_of_range("the script ran out of norms");
  log_.push_back(ScriptedTrial{.z = z, .dz = dz});
  const double noise = norms_[next_++];
  return h0_ > 0.0 ? noise * std::pow(dz / h0_, power_) : noise;
}

void ScriptedRungeKutta::accept(double /*dz*/) {}

void ScriptedRungeKutta::plane(const march::PlaneKind kind, const double delta,
                               const std::optional<march::PlaneTaper>& taper) {
  static_cast<void>(taper);
  log_.push_back(ScriptedTrial{
      .z = 0.0, .dz = delta, .plane = true, .plane_kind = static_cast<int>(kind)});
}

std::vector<double> ScriptedRungeKutta::reading() {
  throw std::logic_error("a scripted march takes no boundary readings");
}

} // namespace solprop_native::engines
