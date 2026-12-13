// SPDX-FileCopyrightText: 2026 John C. Travers and contributors
//
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

// The exponential Adams march executed natively (solprop SEP 39 phase 2).
//
// solprop's `HostAdamsMarch` and its controller core (`solprop.backends.adams_core`)
// are the reference; SEP 39 section 4 and the kernel contract's section 11 specify the
// algorithm. The march here performs it for a run of attempts, returning to solprop
// only at a host event: a reached or crossed target, an accepted step on which solprop
// has work (a statistics row, a natural stop, a monitor check), the call's bound, the
// budget, the floor, or a native error. Every number it reads comes in the `Policy`
// solprop forms (`solprop.stepper.multistep.MarchPolicy`); it holds no default and no
// constant of its own (native/AGENTS.md).
//
// Field arithmetic is the engine's (`Engine`): the resident engine's trial, accept and
// startup over the native state, or, in tests, a script of norms. The decisions and
// the landing rule are compiled strict (no contraction, no fast-math) in their own
// translation unit, so that they round as solprop's Python does; the only elementary
// function they call is the C library's `pow`.
//
// Host code only.
//
// Types: `Policy`, the march's `State` (its history `Entry` rows and call `Ledger`),
// the controller's records (`Schedule`, `Stencil`, `Landing`, `Approach`,
// `OrderChoice`, `Rejection`), a transverse index profile's `Lattice` of phase planes
// with its `PlaneKind` and `Cursor` (solprop SEP 57), the `Engine` interface, and a
// call's `Bounds` and `Result` with its `Reason`, failing `Stage` and error
// `Category`.
//
// Functions: `run` advances the march to its next host event; the decisions (`factor`,
// `stencil`, `choose_order`, `rejection`, the caps, `landing`, `approach`, `proposal`,
// `reached`) are adams_march.cpp's strict transcriptions of solprop's.

#include "solprop_native/runtime/host_source.hpp"
#include "solprop_native/session/watch.hpp"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace solprop_native::march {

/** The most history entries a march holds: the highest order and two more. */
constexpr std::size_t max_history = 8;
/** The most orders a trial scores: its own and its two neighbours. */
constexpr std::size_t max_orders = 3;

/** Every number the algorithm reads: solprop's `MarchPolicy`, field for field. */
struct Policy {
  std::size_t order = 0;
  bool variable_order = false;
  double safety = 0.0;
  double max_growth = 0.0;
  double min_factor = 0.0;
  double rejection_growth = 0.0;
  double hysteresis = 0.0;
  std::size_t restart_after = 0;
  double collar_stability = 0.0;
  std::vector<double> real_intervals;
  double collar_rate = 0.0;
  bool carrier = false;
  double carrier_cap = 0.0;
  bool has_budget = false;
  std::uint64_t max_calls = 0;
  bool equal_approach = false;
  bool interval_cap = false;
  double dz_min = 0.0;
  double dz_max = 0.0;
  double stretch = 0.0;
  double z_end = 0.0;
  std::vector<double> save_planes;
  std::vector<double> hard_kinks;
  std::vector<double> breakpoints;
  int landing_ulps = 0;
  bool interpolate = false;
  bool has_quiet_interval = false;
  double quiet_interval = 0.0;
};

/** Refuse a policy the march could not execute, naming the field. */
void validate(const Policy& policy);

/** What a history entry's sample is: an accepted state's or a predicted one's. */
enum class Identity : std::uint8_t { accepted = 0, predicted = 1 };

/** One history entry: its position, what it is, and its engine row. */
struct Entry {
  double z = 0.0;
  Identity identity = Identity::accepted;
  std::size_t row = 0;
};

/** The call ledger's counters (solprop's `CallLedger`, less its order list). */
struct Ledger {
  std::uint64_t startup = 0;
  std::uint64_t predictor = 0;
  std::uint64_t rejected = 0;
  std::uint64_t accepted_steps = 0;
  std::uint64_t rejected_steps = 0;
  std::uint64_t restarts = 0;
  std::uint64_t failure_restarts = 0;
  std::uint64_t dense_observations = 0;
  [[nodiscard]] std::uint64_t total() const { return startup + predictor; }
};

/** Everything the algorithm changes (SEP 39 section 4.2). */
struct State {
  double z = 0.0;
  double proposal = 0.0;
  std::size_t order = 1;
  std::vector<Entry> history;
  std::size_t rejections = 0;
  bool last_rejected = false;
  bool collar_was_quiet = false;
  Ledger ledger;
  /** A replay's next step: the driver's schedule index. */
  std::size_t cursor = 0;
  /** The boundary monitor's state, which the march's checks carry (SEP 45 4.8). */
  watch::State watch;
};

/** Refuse a state the march could not hold: a history past `max_history`, whose
    stencil would overrun its fixed arrays. */
void validate(const State& state);

// The field tables (solprop SEP 52 section 5.3): the policy as
// `solprop.stepper.multistep.MarchPolicy`, the state as a run's start holds it.
[[nodiscard]] constexpr auto describe(const Policy* /*unused*/) {
  using P = Policy;
  return fields::table<P>(
      "MarchPolicy", fields::value("order", &P::order),
      fields::value("variable_order", &P::variable_order),
      fields::value("safety", &P::safety), fields::value("max_growth", &P::max_growth),
      fields::value("min_factor", &P::min_factor),
      fields::value("rejection_growth", &P::rejection_growth),
      fields::value("hysteresis", &P::hysteresis),
      fields::value("restart_after", &P::restart_after),
      fields::value("collar_stability", &P::collar_stability),
      fields::value("real_intervals", &P::real_intervals),
      fields::value("collar_rate", &P::collar_rate),
      fields::value("carrier", &P::carrier),
      fields::value("carrier_cap", &P::carrier_cap),
      fields::flagged("max_calls", &P::has_budget, &P::max_calls),
      fields::value("equal_approach", &P::equal_approach),
      fields::value("interval_cap", &P::interval_cap),
      fields::value("dz_min", &P::dz_min), fields::value("dz_max", &P::dz_max),
      fields::value("stretch", &P::stretch), fields::value("z_end", &P::z_end),
      fields::value("save_planes", &P::save_planes),
      fields::value("hard_kinks", &P::hard_kinks),
      fields::value("breakpoints", &P::breakpoints),
      fields::value("landing_ulps", &P::landing_ulps),
      fields::value("interpolate", &P::interpolate),
      fields::flagged("quiet_interval", &P::has_quiet_interval, &P::quiet_interval));
}
[[nodiscard]] constexpr auto names(const Identity* /*unused*/) {
  return std::array{std::pair{"accepted", Identity::accepted},
                    std::pair{"predicted", Identity::predicted}};
}
[[nodiscard]] constexpr auto describe(const Entry* /*unused*/) {
  return fields::table<Entry>("march.Entry", fields::value("z", &Entry::z),
                              fields::value("identity", &Entry::identity),
                              fields::value("row", &Entry::row));
}
[[nodiscard]] constexpr auto describe(const Ledger* /*unused*/) {
  using L = Ledger;
  return fields::table<L>("march.Ledger", fields::value("startup", &L::startup),
                          fields::value("predictor", &L::predictor),
                          fields::value("rejected", &L::rejected),
                          fields::value("accepted_steps", &L::accepted_steps),
                          fields::value("rejected_steps", &L::rejected_steps),
                          fields::value("restarts", &L::restarts),
                          fields::value("failure_restarts", &L::failure_restarts),
                          fields::value("dense_observations", &L::dense_observations));
}
[[nodiscard]] constexpr auto describe(const State* /*unused*/) {
  using S = State;
  return fields::table<S>(
      "march.State", fields::value("z", &S::z), fields::value("proposal", &S::proposal),
      fields::value("order", &S::order), fields::value("rejections", &S::rejections),
      fields::value("last_rejected", &S::last_rejected),
      fields::value("collar_was_quiet", &S::collar_was_quiet),
      fields::value("cursor", &S::cursor), fields::value("history", &S::history),
      fields::value("ledger", &S::ledger), fields::value("watch", &S::watch));
}

/** A replayed schedule's steps and their edges, one more than the steps (SEP 39 4.3).
 */
struct Schedule {
  std::vector<double> steps;
  std::vector<double> edges;
};

/** A trial's history, newest first, and the orders it scores. */
struct Stencil {
  std::array<double, max_history> nodes{};
  std::array<std::size_t, max_history> rows{};
  std::size_t held = 0;
  std::size_t order = 0;
  std::array<std::size_t, max_orders> orders{};
  std::size_t n_orders = 0;
};

/** What bound a landing: solprop's `LandingTarget`, in its priority order. */
enum class Target : int {
  none = 0,
  max_step = 1,
  interval_width = 2,
  phase_plane = 3,
  hard_kink = 4,
  save_plane = 5,
  end = 6,
};

/** What a phase plane applies (solprop's `stepper.lattice.PlaneKind`): a unit's first
    third-interval phase at the start of the step that begins it, its gradient-corrected
    middle phase, and its last third-interval phase at the end of the step that lands on
    its end (SEP 57 section 4.4). */
enum class PlaneKind : int { open = 0, middle = 1, close = 2 };

/**
 * A transverse index profile's lattice of phase planes (solprop SEP 57 section 4.4,
 * `stepper.lattice.PlaneLattice`): segments between saved planes, each of `units` equal
 * units of two intervals `half_lengths`. Planes are numbered from 0, the run's start;
 * even planes are unit boundaries. A plane's position is laid out from integers as
 * solprop lays it out (`position`), so the march recognises a plane by its number,
 * never by a search. `offsets` and `n_planes` are derived (`prepare`).
 */
struct Lattice {
  std::vector<double> starts;
  std::vector<double> ends;
  std::vector<double> half_lengths;
  std::vector<std::uint64_t> units;
  /** A taper's numbers (solprop's `translate.index_profile.ProfilePath`, SEP 57
      section 4.7): a power law's radius, m, and contrast at each plane, which that
      plane's phase reads, and at each interval's centre, which the remainder reads
      while the march is in that interval; none for a profile constant along z. */
  std::optional<std::vector<double>> radius;
  std::optional<std::vector<double>> contrast;
  std::optional<std::vector<double>> centre_radius;
  std::optional<std::vector<double>> centre_contrast;
  std::vector<std::uint64_t> offsets;
  std::uint64_t n_planes = 0;
};

/** One plane's numbers on a taper (SEP 57 section 4.7): the power law's radius and
    contrast at the plane, and, for an open or a middle plane, the interval it opens
    or divides, which becomes the remainder's, with its centre's numbers. */
struct PlaneTaper {
  double radius = 0.0;
  double contrast = 0.0;
  bool enter = false;
  std::uint64_t interval = 0;
  double centre_radius = 0.0;
  double centre_contrast = 0.0;
};

/** Where a march stands on its lattice: the last plane reached, and whether the unit
    after it has had its `open` phase (the state is the field only when it has not). */
struct Cursor {
  std::uint64_t plane = 0;
  bool opened = false;
};

[[nodiscard]] constexpr auto describe(const Lattice* /*unused*/) {
  using L = Lattice;
  using E = fields::Extent;
  return fields::table<L>(
      "march.Lattice", fields::array("starts", &L::starts, E::of("n_segments")),
      fields::array("ends", &L::ends, E::of("n_segments")),
      fields::array("half_lengths", &L::half_lengths, E::of("n_segments")),
      fields::array("units", &L::units, E::of("n_segments")),
      fields::array("radius", &L::radius, E::of("n_planes")),
      fields::array("contrast", &L::contrast, E::of("n_planes")),
      fields::array("centre_radius", &L::centre_radius, E::of("n_intervals")),
      fields::array("centre_contrast", &L::centre_contrast, E::of("n_intervals")));
}
[[nodiscard]] constexpr auto describe(const Cursor* /*unused*/) {
  return fields::table<Cursor>("march.Cursor", fields::value("plane", &Cursor::plane),
                               fields::value("opened", &Cursor::opened));
}

/** A taper's numbers at plane `plane` of kind `kind` (none for a constant profile). */
[[nodiscard]] std::optional<PlaneTaper> taper_at(const Lattice& lattice,
                                                 std::uint64_t plane, PlaneKind kind);
/** Validate a lattice's tiling and a taper's lengths, and derive its offsets and plane
    count. */
void prepare(Lattice& lattice);
/** `PlaneLattice.position`: plane `plane`'s position, m; a segment's ends exactly. */
[[nodiscard]] double position(const Lattice& lattice, std::uint64_t plane);
/** `PlaneLattice.interval_before`: the interval that ends at `plane` (>= 1), m. */
[[nodiscard]] double interval_before(const Lattice& lattice, std::uint64_t plane);
/** `PlaneLattice.interval_after`: the interval that starts at `plane`, m. */
[[nodiscard]] double interval_after(const Lattice& lattice, std::uint64_t plane);
/** `PlaneLattice.index_at`: the plane within `tolerance` of `z`, or none. */
[[nodiscard]] std::optional<std::uint64_t> index_at(const Lattice& lattice, double z,
                                                    double tolerance);
/** Each edge of a replayed schedule within `slack` of a plane replaced by the plane's
    own position, as `FixedSchedule.from_edges` holds the lattice's positions; the
    edges stay increasing. */
void snap_edges(const Lattice& lattice, Schedule& schedule, double slack);

/** The step a landing allows (solprop's `Landing`). */
struct Landing {
  double dz = 0.0;
  Target target = Target::none;
  bool landed = false;
  double z_target = 0.0;
};

/** The step to take, where it ends and whether that is a hard kink. */
struct Approach {
  double dz = 0.0;
  double end = 0.0;
  bool kink = false;
};

/** The order to store, and the order and norm that set the next step. */
struct OrderChoice {
  std::size_t stored = 0;
  std::size_t control = 0;
  double norm = 0.0;
};

/** What a rejected trial leaves. */
struct Rejection {
  double factor = 0.0;
  std::size_t rejections = 0;
  bool restart = false;
};

// The decisions, solprop.backends.adams_core's functions (adams_march.cpp).
[[nodiscard]] double factor(const Policy& policy, double norm, std::size_t order,
                            double growth);
[[nodiscard]] Stencil stencil(const Policy& policy, double z, double dz,
                              const std::vector<Entry>& history,
                              std::size_t stored_order, bool last_rejected);
[[nodiscard]] double stable_factor(const Policy& policy, std::size_t order, double dz,
                                   bool quiet);
[[nodiscard]] double order_weight(const Policy& policy, double norm, std::size_t order,
                                  double dz, bool quiet);
[[nodiscard]] OrderChoice choose_order(const Policy& policy, const Stencil& stencil,
                                       const double* norms, double dz, bool quiet);
[[nodiscard]] Rejection rejection(const Policy& policy, double norm, std::size_t order,
                                  std::size_t rejections, std::size_t held);
[[nodiscard]] double carrier_capped(const Policy& policy, double z, double proposal,
                                    double phase_over);
[[nodiscard]] double quiet_capped(const Policy& policy, double proposal, bool quiet);
[[nodiscard]] double collar_reentry(const Policy& policy, double proposal,
                                    std::size_t order, bool was_quiet, bool quiet);
/** solprop's `stepper.schedule.landing`, the run's end `z_end` for this march, and a
    lattice's next phase plane `plane` (none without a lattice). */
[[nodiscard]] Landing landing(const Policy& policy, double z, double dz, double z_end,
                              std::optional<double> plane = std::nullopt);
/** The next forced landing strictly beyond `z` (`adams_core.next_landing`). */
[[nodiscard]] bool next_landing(const Policy& policy, double z, double target,
                                double& ahead);
[[nodiscard]] Approach approach(const Policy& policy, double z, const Landing& stop,
                                double target);
/** `limit_step`'s proposal, `min(dz factor, dz_max)`; the caller tests the floor. */
[[nodiscard]] double proposal(const Policy& policy, double dz, double factor);
/** `solprop.stepper.schedule.reached`. */
[[nodiscard]] bool reached(double position, double target, int ulps);
/** Whether a replayed step's end is a hard kink: one within `slack` of it
    (`adams_core.replay_kink`). */
[[nodiscard]] bool replay_kink(const Policy& policy, double end, double slack);
/** The spacing of binary64 at a non-negative `x`: `math.ulp`, `numpy.spacing`. */
[[nodiscard]] double ulp(double x);
/** `a b + c` as this translation unit rounds it: the strictness test's witness that the
    decisions' products and sums are rounded separately. Never inlined: under Clang's
    LTO an inlined probe merges with the witness's contracting control, which then
    rounds strictly too and proves nothing (#135). */
[[nodiscard, gnu::noinline]] double strict_probe(double a, double b, double c);

/** The field arithmetic a march hands its trials to. */
class Engine {
public:
  Engine() = default;
  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;
  Engine(Engine&&) = delete;
  Engine& operator=(Engine&&) = delete;
  virtual ~Engine() = default;
  /** Evaluate the history's first sample at the accepted state at `z` into row 0. */
  virtual void start(double z) = 0;
  /** Form a trial from `z` over `dz`; write its scored orders' norms into `norms`. */
  virtual void trial(double z, double dz, const Stencil& stencil, double* norms) = 0;
  /** Adopt the held trial; the new sample takes row `free`. `kept` is the history the
      step keeps, oldest first, which the interaction formulation transports. */
  virtual void accept(double dz, std::size_t free, const Stencil& stencil,
                      const std::vector<Entry>& kept) = 0;
  /** The carrier chord's largest phase over `[z1, z2]`, rad. */
  virtual double chord_phase(double z1, double z2) = 0;
  /** The last trial's carrier rotations over its `order` newest rows, for a dense
      observation of the step; empty without a carrier frame. */
  virtual std::vector<double> step_carrier(std::size_t /*order*/) { return {}; }
  /** An attempt's start, after the budget check and before its first evaluation, and
      its end (solprop SEP 49 section 6.2): a host source's reservation and its
      outcome. Nothing for an engine without one. */
  virtual void begin_attempt(std::uint64_t /*cost*/) {}
  virtual void end_attempt(HostOutcome /*outcome*/) {}
  /** The committed state's boundary reading (`monitor_reading`), for a check the march
      takes itself (SEP 45 section 4.8). */
  virtual std::vector<double> reading() {
    throw std::logic_error("this engine takes no boundary readings");
  }
};

/** Why a call returned to solprop (SEP 39 section 4.8). */
enum class Reason : int {
  reached = 0,   ///< the target is reached, or crossed with planes interpolated
  host_step = 1, ///< an accepted step on which solprop has work
  monitor = 2,   ///< the monitor's distance or first check falls due
  bound = 3,     ///< the call's attempts or wall time are spent
  budget = 4,    ///< the next attempt would exceed the call budget
  floor = 5,     ///< a proposal fell below the floor
  error = 6,     ///< a native failure; the steps committed before it stand
  diverged = 7,  ///< a replayed step's norm is not finite: it cannot be rejected
  watch = 8,     ///< a check the march took needs solprop: a stop, a first warning,
                 ///< a change of the quiet verdict, a refused crossing (SEP 45 4.8)
  capacity = 9,  ///< the checks' readings fill the call's buffer
  dense = 10,   ///< an accepted Runge-Kutta step crosses an interpolated plane: solprop
                ///< finishes it, holding its extension (SEP 45 phase 4)
  stopped = 11, ///< a stop was requested (SEP 47 section 5.5): before the first
                ///< attempt, or after an attempt's commit and accounting
  halted = 12,  ///< a halt was requested (a snapshot latch, SEP 47 section 5.5): at
                ///< an accepted endpoint, after its commit and accounting
};

/** Where a native failure happened. */
enum class Stage : int { none = 0, startup = 1, trial = 2, accept = 3 };

/** What class of solprop error a failure maps to. */
enum class Category : int {
  none = 0,
  convergence = 1,
  backend = 2,
  value = 3,
  refused = 4,
  /** A host source's failure (solprop SEP 49 section 6.3), its exception kept by the
      host; the stage names where, `none` for its `begin`. */
  host = 5
};

/** The host's bounds for one call (SEP 39 section 4.8). */
struct Bounds {
  double target = 0.0;
  bool quiet = false;
  /** Accepted steps after which solprop has work; zero for none. */
  std::uint64_t host_step = 0;
  /** Units of a lattice (solprop SEP 57) closed after which solprop has work, the
      periodic statistics counted in units; zero for none. */
  std::uint64_t host_units = 0;
  /** The monitor's distance test: whether it applies, its interval and last check. */
  bool monitor = false;
  bool first_check = false;
  double check_interval = 0.0;
  double last_check = 0.0;
  /** The transverse edge's reads (solprop SEP 40 section 5.3): an adaptive step is
   *  capped at the read spacing, and the call returns at the committed position from
   *  which the next proposal would carry past the next read. */
  bool has_read_at = false;
  double read_at = 0.0;
  double read_spacing = 0.0;
  /** The split collar's crossing limit the last check read, a ceiling on every
   *  adaptive step; infinite without one. */
  double step_cap = std::numeric_limits<double>::infinity();
  /** The call's own bound: its attempts and its wall time, s. */
  std::size_t max_attempts = 256;
  double max_seconds = 0.1;
  /** A replay: the schedule's steps are taken as given, its edges within `slack`. */
  bool replay = false;
  double slack = 0.0;
  /** The boundary checks the march takes itself (SEP 45 section 4.8): whether it takes
   *  them, their policy, and the most readings one call buffers. Under them the split
   *  collar's cap is the watch's, not `step_cap`. */
  bool watch = false;
  watch::Policy watch_policy;
  std::size_t watch_capacity = 256;
  /** The owning monitor of a native session (SEP 47 section 6.4), or none. With one,
   *  `watch` is set and the march's checks are the monitor's own: it decides and
   *  records each, its cap is the split collar's, no reading is buffered and the
   *  policy above is not read. */
  watch::Monitor* owner = nullptr;
  /** A stop request any thread may set (SEP 47 section 5.5), or none. The march reads
   *  it before its first attempt and after each attempt's commit and accounting, where
   *  no host event returns first, and returns `stopped` with the committed state. */
  const std::atomic<bool>* stop = nullptr;
  /** A halt request any thread may set (a snapshot latch, SEP 47 section 5.5), or
   *  none. The march reads it at each accepted endpoint, after the step's commit and
   *  accounting and where no other host event returns first, and returns `halted`. */
  const std::atomic<bool>* halt = nullptr;
  /** A Runge-Kutta march's step across an interpolated plane (SEP 47 section 5.3): with
   *  this set the march holds the step's extension through `rk::Engine::extend` and
   *  finishes the step itself, returning `reached` at its endpoint as the Adams march
   *  does (a native session); otherwise it returns `dense` for solprop to finish. */
  bool extend = false;
};

/** The split collar's cap on an adaptive step: the owning monitor's, the march's own
    checks', or the host's last check's; infinite without one. */
[[nodiscard]] inline double split_cap(const Bounds& bounds,
                                      const watch::State& watched) noexcept {
  if (bounds.owner != nullptr)
    return bounds.owner->cap();
  return bounds.watch ? watched.cap : bounds.step_cap;
}

/** Whether a halt is requested on `bounds` (SEP 47 section 5.5). */
[[nodiscard]] inline bool halt_requested(const Bounds& bounds) noexcept {
  return bounds.halt != nullptr && bounds.halt->load(std::memory_order_acquire);
}

/** Whether a stop is requested on `bounds` (SEP 47 section 5.5). */
[[nodiscard]] inline bool stop_requested(const Bounds& bounds) noexcept {
  return bounds.stop != nullptr && bounds.stop->load(std::memory_order_acquire);
}

/** Columns of one attempt's row. */
enum Column : std::size_t {
  end_column = 0,
  step_column = 1,
  norm_column = 2,
  accepted_column = 3,
  order_column = 4,
  wall_column = 5,
  row_columns = 6,
};

/** What a call returns, besides the state. */
struct Result {
  Reason reason = Reason::reached;
  /** One row per attempt, `row_columns` doubles each. */
  std::vector<double> rows;
  std::vector<std::size_t> orders; ///< each accepted step's order, in order
  std::uint64_t units = 0;         ///< the lattice's units the call closed (SEP 57)
  std::uint64_t cost = 0;          ///< the refused attempt's calls (budget)
  double floor_proposal = 0.0;     ///< the proposal below the floor (floor)
  Stage stage = Stage::none;       ///< where the failure happened (error)
  Category category = Category::none;
  std::string message;
  /** The replayed step whose norm was not finite (diverged): its step, end and norm. */
  double replay_dz = 0.0;
  double replay_end = 0.0;
  double replay_norm = 0.0;
  /** The last accepted step: its anchor, step, order and nodes, for an observation. */
  bool stepped = false;
  double step_z = 0.0;
  double step_dz = 0.0;
  std::size_t step_order = 0;
  std::array<double, max_history> step_nodes{};
  std::vector<double> step_carrier;
  /** The checks the march took: each reading, `reading_size` doubles, and the row of
      the attempt it was taken after; and the verdict of a watch return. */
  std::size_t reading_size = 0;
  std::vector<double> readings;
  std::vector<std::size_t> reading_rows;
  watch::Verdict verdict = watch::Verdict::none;
};

/** Advance `state` under `policy` by the algorithm of SEP 39 section 4, to an event;
    a replay takes `schedule`'s steps from `state.cursor`. */
Result run(const Policy& policy, State& state, Engine& engine, const Bounds& bounds,
           const Schedule& schedule);

} // namespace solprop_native::march
