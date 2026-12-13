// SPDX-FileCopyrightText: 2026 John C. Travers and contributors
//
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

// The engines the native marches hand their field arithmetic to (solprop SEP 39 and
// SEP 45): the resident engines over a native state, and the scripted engines of the
// decision-trace tests, which score a script of norms in place of the field. The
// marches (`march::run`, `rk::run`) own every decision; an engine only forms a trial,
// adopts it and reads the committed state's boundary energies.
//
// Python-free: the scripted engines log what the march asked into C++ records, which
// the binding converts for solprop's tests.
//
// Host code only.
//
// Types: `ResidentEngine` (the exponential Adams march over the general state),
// `ResidentRungeKutta` (the Runge-Kutta march's staged trial), `GeneralResident` (the
// session's `session::Resident` over the general state), the scripted engines
// (`ScriptedEngine`, `ScriptedRungeKutta`, with their `ScriptedEvent` and
// `ScriptedTrial` logs) and `MarchFault`, a failure injected for the lifecycle tests.
//
// Functions: `carrier_frame` unpacks a scalar carrier frame's shift and rotations into
// the trial weights.

#include "solprop_native/general/general_state.hpp"
#include "solprop_native/march/adams_march.hpp"
#include "solprop_native/march/rk_march.hpp"
#include "solprop_native/march/stage_tables.hpp"
#include "solprop_native/runtime/host_source.hpp"
#include "solprop_native/session/session_resident.hpp"
#include "solprop_native/session/transverse.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <utility>
#include <vector>

namespace solprop_native::engines {

/** A failure injected at one of the resident engine's stages, after that stage has run
    `after` more times: solprop's lifecycle tests fail the native march with it. With
    `signal`, that signal is raised in the native call instead and the stage goes on,
    as a signal arriving while native code holds no interpreter lock does. With
    `in_source`, the failure is raised inside the stage's source evaluation instead,
    a trial's with its prediction in the state (solprop issue #129). */
struct MarchFault {
  march::Stage stage = march::Stage::none;
  std::size_t after = 0;
  march::Category category = march::Category::backend;
  int signal = 0;
  bool in_source = false;
};

/** One phase plane of a transverse index profile on the general state (solprop SEP
    57), at a taper's numbers when it has them. */
void phase_plane(GeneralState& state, march::PlaneKind kind, double delta,
                 const std::optional<march::PlaneTaper>& taper);

/** A scalar carrier frame's shift and rotations (solprop SEP 35), packed by solprop's
    adapter as (Im sigma, Re f_0, Im f_0, ..., Re f_{n-1}, Im f_{n-1}) over the `rows`
    history rows a formula reads; empty for none. */
void carrier_frame(ExponentialWeights& weights, const std::vector<double>& values,
                   std::size_t rows);

/** The resident engine: the general state's startup, exponential trial and accept,
    with the stage tables of phase 1 (solprop's `HostHistory`). */
class ResidentEngine final : public march::Engine {
public:
  ResidentEngine(GeneralState& state, const stage::Tables& tables,
                 stage::Anchor& anchor, bool fused, bool compensated, bool interpolate,
                 std::optional<MarchFault>& fault);

  void start(double z) override;
  void trial(double z, double dz, const march::Stencil& stencil,
             double* norms) override;
  void accept(double dz, std::size_t free, const march::Stencil& stencil,
              const std::vector<march::Entry>& kept) override;
  double chord_phase(double z1, double z2) override;
  std::vector<double> step_carrier(std::size_t order) override;
  std::vector<double> reading() override;
  /** A bound host source's attempt (solprop SEP 49): forwarded to it, if any. */
  void begin_attempt(std::uint64_t cost) override;
  void end_attempt(HostOutcome outcome) override;

private:
  void inject(march::Stage stage);

  GeneralState& state_;
  const stage::Tables& tables_;
  stage::Anchor& anchor_;
  bool fused_;
  bool compensated_;
  bool interpolate_;
  std::optional<MarchFault>& fault_;
  /** The last trial's carrier rotations (`HostHistory.step_carrier`). */
  std::vector<double> carrier_;
};

/** The resident Runge-Kutta engine (solprop SEP 45 phase 3): a staged trial, its norm
    by the native weak scale, and the accept's recycled stage and finish. */
class ResidentRungeKutta final : public rk::Engine {
public:
  using Trial = std::function<std::vector<double>(double, double)>;
  ResidentRungeKutta(GeneralState& state, Trial trial, double rtol, double atol,
                     const std::vector<double>& weights);
  double trial(double z, double dz) override;
  /** solprop SEP 45 phase 4: a weighted controller's norm, the reference's weighted
      path (`passes.error_norm`) with its sums in order. */
  static double weighted_norm(GeneralState& state, const std::vector<double>& partials,
                              double rtol, double atol,
                              const std::vector<double>& weights);
  void accept(double dz) override;
  std::vector<double> reading() override;
  /** A phase plane (solprop SEP 57): the state's multiplication, then the reused stage
      dropped, after the accept's finish. */
  void plane(march::PlaneKind kind, double delta,
             const std::optional<march::PlaneTaper>& taper) override;
  /** Hold the accepted trial as a dense extension (a native session's dense output,
      `engines::RungeKuttaDense::hold`); refused without one. */
  void extend(double z, double dz) override;
  using Extension = std::function<void(double, double)>;
  void set_extension(Extension extension) { extension_ = std::move(extension); }

private:
  GeneralState& state_;
  Trial trial_;
  Extension extension_;
  double rtol_;
  double atol_;
  const std::vector<double>& weights_;
};

/** The resident side of a native session (solprop SEP 47): the general state's field
    and statistics, which the session reads where the state lives. */
class GeneralResident final : public session::Resident {
public:
  GeneralResident(GeneralState& state, std::size_t elements, std::size_t n_omega);
  [[nodiscard]] std::size_t elements() const override { return elements_; }
  [[nodiscard]] std::size_t n_omega() const override { return n_omega_; }
  const double* host_field() override;
  void field_to_host(double* out) override;
  void count_to_host(std::size_t bytes) override;
  std::vector<double> statistics(const session::StatisticsRecipe& recipe,
                                 double z) override;
  void hold_launch(double z) override;
  std::vector<double> boundary_reading() override;
  void set_collar_quiet(bool quiet) override;
  double quadrature_peak() override;
  std::array<double, 3> stiffness_peak() override;
  transverse::Reading edge_reading(bool faces, bool whole, bool totals, bool strip,
                                   bool current) override;

private:
  GeneralState& state_;
  std::size_t elements_;
  std::size_t n_omega_;
};

/** One entry of a scripted Adams march's log: a startup, or a trial and the row its
    accept freed. */
struct ScriptedEvent {
  bool start = false;
  double z = 0.0;
  double dz = 0.0;
  std::vector<double> nodes;
  std::vector<std::size_t> slots;
  std::size_t order = 0;
  std::vector<std::size_t> orders;
  std::optional<std::size_t> free;
};

/** A script of norms in place of the field arithmetic, logging what the march asked:
    the decision-trace tests run solprop's corpus through it. */
class ScriptedEngine final : public march::Engine {
public:
  ScriptedEngine(std::vector<double> norms, double carrier_rate,
                 std::vector<ScriptedEvent>& log);

  void start(double z) override;
  void trial(double z, double dz, const march::Stencil& stencil,
             double* norms) override;
  void accept(double dz, std::size_t free, const march::Stencil& stencil,
              const std::vector<march::Entry>& kept) override;
  double chord_phase(double z1, double z2) override;
  [[nodiscard]] std::size_t used() const { return next_; }

private:
  std::vector<double> norms_;
  double carrier_rate_;
  std::vector<ScriptedEvent>& log_;
  std::size_t next_ = 0;
};

/** One trial a scripted Runge-Kutta march made: its start and its step; or, with
    `plane` set, a phase plane it applied (solprop SEP 57): its kind in `plane_kind`
    and its interval in `dz`, at the committed position `z`. */
struct ScriptedTrial {
  double z = 0.0;
  double dz = 0.0;
  bool plane = false;
  int plane_kind = 0;
};

/** The scripted Runge-Kutta engine (SEP 45 phase 3): each trial returns its script's
    norm, or with `h0` the script's noise times the model norm `(dz / h0) ** power`, as
    solprop's harness forms it. */
class ScriptedRungeKutta final : public rk::Engine {
public:
  ScriptedRungeKutta(const std::vector<double>& norms, std::size_t& next, double h0,
                     double power, std::vector<ScriptedTrial>& log);
  double trial(double z, double dz) override;
  void accept(double dz) override;
  std::vector<double> reading() override;
  void plane(march::PlaneKind kind, double delta,
             const std::optional<march::PlaneTaper>& taper) override;

private:
  const std::vector<double>& norms_;
  std::size_t& next_;
  double h0_;
  double power_;
  std::vector<ScriptedTrial>& log_;
};

} // namespace solprop_native::engines
