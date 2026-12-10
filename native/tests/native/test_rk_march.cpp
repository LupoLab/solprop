// SPDX-FileCopyrightText: 2026 John C. Travers and contributors
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The Runge-Kutta march's strict unit (solprop SEP 45). Its norms and steps are held to
// solprop's by solprop's tests; these check what those cannot see: that the unit rounds
// every product and sum separately, the order of a stage's position and the norm, and
// the planes of a transverse index profile's lattice (solprop SEP 57).

#include "solprop_native/march/rk_march.hpp"

#include <gtest/gtest.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <vector>

namespace {
namespace rk = solprop_native::rk;
namespace march = solprop_native::march;

volatile double factor_a = 1.0 + 0x1p-30;
volatile double factor_b = 1.0 - 0x1p-30;
volatile double addend = -1.0;

// This file is compiled with the build's contraction (solprop #135's control).
[[gnu::noinline]] double contracting(const double a, const double b, const double c) {
  const double product = a * b;
  return product + c;
}
} // namespace

TEST(RungeKuttaMarch, TheArithmeticRoundsEveryOperation) {
  EXPECT_EQ(rk::strict_probe(factor_a, factor_b, addend), 0.0);
  // A stage's position: the product rounded before the sum, as Python's.
  const auto at = rk::positions(addend, factor_b, {factor_a});
  EXPECT_EQ(at[0], 0.0);
  EXPECT_EQ(at[1], addend + factor_b);
}

TEST(RungeKuttaMarch, TheArithmeticStaysStrictWhereTheBuildFuses) {
#if defined(__OPTIMIZE__) && defined(__FP_FAST_FMA) && !defined(__CUDACC__) &&         \
    !defined(__HIPCC__)
  ASSERT_EQ(contracting(factor_a, factor_b, addend), -0x1p-60)
      << "the control did not fuse, so the witness proves nothing";
  EXPECT_EQ(rk::strict_probe(factor_a, factor_b, addend), 0.0);
#else
  const double value = contracting(factor_a, factor_b, addend);
  EXPECT_TRUE(value == 0.0 || value == -0x1p-60);
  GTEST_SKIP() << "an unoptimised build, or a target without fused multiply-add, "
                  "cannot show a contraction";
#endif
}

TEST(RungeKuttaMarch, TheNormIsTheWeakScaledNorm) {
  // Two slots: |y|^2 = 3 + 1, |y_new|^2 = 9 + 7, |e|^2 = 1 + 3.
  const std::vector<double> partials = {3.0, 1.0, 9.0, 7.0, 1.0, 3.0};
  EXPECT_EQ(rk::score(partials.data(), 2, 0.5, 0.0), 2.0 / (0.5 * 4.0));
  EXPECT_EQ(rk::score(partials.data(), 2, 0.5, 1.0), 2.0 / (0.5 * 4.0 + 1.0));
}

namespace {
rk::Policy controller() {
  rk::Policy policy;
  policy.safety = 0.9;
  policy.beta1 = 0.7 / 5.0;
  policy.beta2 = 0.4 / 5.0;
  policy.min_factor = 0.2;
  policy.max_factor = 5.0;
  policy.lag = 1;
  policy.power = 5.0;
  policy.exponent = 1.0 / 5.0;
  policy.start_growth = 100.0;
  policy.dz_max = 1.0;
  return policy;
}
} // namespace

TEST(RungeKuttaMarch, TheControllerTakesPIControllersBranches) {
  const auto policy = controller();
  const double inf = INFINITY;
  // A non-finite norm is rejected, shrinks by the smallest factor and stays as it is.
  EXPECT_FALSE(rk::accepts(policy, inf));
  EXPECT_FALSE(rk::accepts(policy, NAN));
  EXPECT_EQ(rk::rejection_factor(policy, inf), policy.min_factor);
  EXPECT_EQ(rk::equivalent(policy, inf, 1.0, 2.0), inf);
  EXPECT_EQ(rk::equivalent(policy, 0.5, 1.0, 2.0), 0.5 * std::pow(2.0, 5.0));
  // A zero norm: the start-up rule grows by its cap; a rejection keeps the step.
  EXPECT_EQ(rk::start_factor(policy, 0.0), policy.start_growth);
  EXPECT_EQ(rk::rejection_factor(policy, 0.0), 1.0);
  // The lag's unit factors until the history holds lag + 1 norms.
  EXPECT_EQ(rk::propose(policy, {0.5}), 1.0);
  const double expected =
      (0.9 * std::pow(1.0 / 0.25, policy.beta1)) * std::pow(1.0 / 0.5, policy.beta2);
  EXPECT_EQ(rk::propose(policy, {0.5, 0.25, 0.75}), expected);
  // A zero current norm grows by the largest factor; the cap bounds a proposal.
  EXPECT_EQ(rk::propose(policy, {0.5, 0.0, 0.75}), policy.max_factor);
  EXPECT_EQ(rk::limited(policy, 0.75, 2.0), policy.dz_max);
}

namespace {
// A Runge-Kutta engine whose trials score 0.25, or 5.0 at trial `reject`, and which
// requests a stop from inside its `stop_at`-th trial (solprop SEP 47 section 5.5).
class Stopping final : public rk::Engine {
public:
  Stopping(std::atomic<bool>& stop, const int stop_at, const int reject = 0)
      : stop_(stop), stop_at_(stop_at), reject_(reject) {}
  double trial(double /*z*/, double /*dz*/) override {
    ++trials;
    if (trials == stop_at_)
      stop_.store(true);
    return trials == reject_ ? 5.0 : 0.25;
  }
  void accept(double /*dz*/) override { ++accepts; }
  std::vector<double> reading() override { return {}; }
  int trials = 0;
  int accepts = 0;

private:
  std::atomic<bool>& stop_;
  int stop_at_;
  int reject_;
};

rk::Policy landing_controller() {
  auto policy = controller();
  policy.auto_init = false;
  policy.dz_min = 1e-9;
  policy.dz_max = 1e-2;
  policy.landings.dz_min = 1e-9;
  policy.landings.dz_max = 1e-2;
  policy.landings.stretch = 1.0;
  policy.landings.z_end = 0.1;
  policy.landings.breakpoints = {0.0, 0.1};
  policy.landings.landing_ulps = 8;
  return policy;
}

march::Bounds stopping_bounds(const std::atomic<bool>& stop) {
  march::Bounds bounds;
  bounds.target = 0.05;
  bounds.read_spacing = INFINITY;
  bounds.max_attempts = 1000;
  bounds.max_seconds = 10.0;
  bounds.stop = &stop;
  return bounds;
}
} // namespace

TEST(RungeKuttaMarch, AStopAlreadyRequestedTakesNoAttempt) {
  std::atomic<bool> stop{true};
  rk::State state;
  state.proposal = 1e-3;
  Stopping engine(stop, 0);
  const auto result =
      rk::run(landing_controller(), state, engine, stopping_bounds(stop));
  EXPECT_EQ(result.march.reason, march::Reason::stopped);
  EXPECT_TRUE(result.march.rows.empty());
  EXPECT_EQ(engine.trials, 0);
}

TEST(RungeKuttaMarch, AStopEndsTheCallAfterTheAttemptsCommitAndAccounting) {
  std::atomic<bool> stop{false};
  rk::State state;
  state.proposal = 1e-3;
  Stopping engine(stop, 3);
  const auto result =
      rk::run(landing_controller(), state, engine, stopping_bounds(stop));
  ASSERT_EQ(result.march.reason, march::Reason::stopped);
  ASSERT_EQ(result.march.rows.size(), 3 * march::row_columns);
  // The third attempt, during which the stop was asked for, is accepted, finished and
  // remembered by the controller before the call returns.
  EXPECT_EQ(engine.accepts, 3);
  EXPECT_EQ(state.norms.size(), 3U);
  EXPECT_EQ(state.z, result.march.rows[2 * march::row_columns + march::end_column]);
}

TEST(RungeKuttaMarch, ARejectedAttemptStopsAtTheCommittedState) {
  std::atomic<bool> stop{false};
  rk::State state;
  state.proposal = 1e-3;
  Stopping engine(stop, 3, 3);
  const auto result =
      rk::run(landing_controller(), state, engine, stopping_bounds(stop));
  ASSERT_EQ(result.march.reason, march::Reason::stopped);
  ASSERT_EQ(result.march.rows.size(), 3 * march::row_columns);
  EXPECT_EQ(result.march.rows[2 * march::row_columns + march::accepted_column], 0.0);
  EXPECT_EQ(engine.accepts, 2);
  EXPECT_EQ(state.z, result.march.rows[1 * march::row_columns + march::end_column]);
}

TEST(RungeKuttaMarch, AnEventStepsHostWorkPrecedesAStop) {
  std::atomic<bool> stop{false};
  rk::State state;
  state.proposal = 1e-3;
  Stopping engine(stop, 2);
  auto bounds = stopping_bounds(stop);
  bounds.host_step = 2;
  auto result = rk::run(landing_controller(), state, engine, bounds);
  ASSERT_EQ(result.march.reason, march::Reason::host_step);
  result = rk::run(landing_controller(), state, engine, bounds);
  EXPECT_EQ(result.march.reason, march::Reason::stopped);
  EXPECT_EQ(engine.trials, 2);
}

TEST(RungeKuttaMarch, AHaltEndsTheCallAtTheNextAcceptedEndpoint) {
  std::atomic<bool> halt{false};
  rk::State state;
  state.proposal = 1e-3;
  // The third trial is rejected and sets the halt: the fourth, accepted, ends the call.
  Stopping engine(halt, 3, 3);
  auto bounds = stopping_bounds(halt);
  bounds.stop = nullptr;
  bounds.halt = &halt;
  const auto result = rk::run(landing_controller(), state, engine, bounds);
  ASSERT_EQ(result.march.reason, march::Reason::halted);
  ASSERT_EQ(result.march.rows.size(), 4 * march::row_columns);
  EXPECT_EQ(engine.accepts, 3);
  EXPECT_EQ(state.z, result.march.rows[3 * march::row_columns + march::end_column]);
}

namespace {
// solprop SEP 57: a lattice of two segments, [0, 0.04] in two units and [0.04, 0.1]
// in three, prepared.
march::Lattice two_segments() {
  march::Lattice lattice;
  lattice.starts = {0.0, 0.04};
  lattice.ends = {0.04, 0.1};
  lattice.units = {2, 3};
  lattice.half_lengths = {(0.04 - 0.0) / 4.0, (0.1 - 0.04) / 6.0};
  march::prepare(lattice);
  return lattice;
}

// An engine whose trials score 0.25 and which records each plane it is asked for, and
// requests a stop from inside its `stop_at`-th trial.
class Planes final : public rk::Engine {
public:
  explicit Planes(std::atomic<bool>& stop, const int stop_at = 0)
      : stop_(stop), stop_at_(stop_at) {}
  double trial(double /*z*/, double /*dz*/) override {
    ++trials;
    if (trials == stop_at_)
      stop_.store(true);
    return 0.25;
  }
  void accept(double /*dz*/) override {}
  std::vector<double> reading() override { return {}; }
  void plane(const march::PlaneKind kind, const double delta,
             const std::optional<march::PlaneTaper>& taper) override {
    kinds.push_back(kind);
    deltas.push_back(delta);
    tapers.push_back(taper);
  }
  int trials = 0;
  std::vector<march::PlaneKind> kinds;
  std::vector<double> deltas;
  std::vector<std::optional<march::PlaneTaper>> tapers;

private:
  std::atomic<bool>& stop_;
  int stop_at_;
};

rk::Policy lattice_controller() {
  auto policy = landing_controller();
  policy.lattice = two_segments();
  policy.landings.save_planes = {0.04, 0.1};
  return policy;
}
} // namespace

TEST(RungeKuttaMarch, TheLatticeLaysOutItsPlanesFromIntegers) {
  const auto lattice = two_segments();
  EXPECT_EQ(lattice.n_planes, 11U);
  EXPECT_EQ(lattice.offsets, (std::vector<std::uint64_t>{0, 4}));
  // A segment's ends exactly, its inner planes `start + m delta` as solprop's.
  EXPECT_EQ(march::position(lattice, 0), 0.0);
  EXPECT_EQ(march::position(lattice, 4), 0.04);
  EXPECT_EQ(march::position(lattice, 10), 0.1);
  EXPECT_EQ(march::position(lattice, 3), 0.0 + 3.0 * lattice.half_lengths[0]);
  EXPECT_EQ(march::position(lattice, 7), 0.04 + 3.0 * lattice.half_lengths[1]);
  // The shared end belongs to the later segment for what starts there.
  EXPECT_EQ(march::interval_before(lattice, 4), lattice.half_lengths[0]);
  EXPECT_EQ(march::interval_after(lattice, 4), lattice.half_lengths[1]);
  EXPECT_THROW(static_cast<void>(march::interval_before(lattice, 0)),
               std::invalid_argument);
  EXPECT_THROW(static_cast<void>(march::interval_after(lattice, 10)),
               std::invalid_argument);
  EXPECT_EQ(march::index_at(lattice, 0.04, 1e-15), std::optional<std::uint64_t>{4});
  EXPECT_EQ(march::index_at(lattice, 0.05, 1e-15), std::optional<std::uint64_t>{5});
  EXPECT_FALSE(march::index_at(lattice, 0.051, 1e-6).has_value());
  // A replayed schedule's edges within the slack take the planes' own positions.
  march::Schedule schedule;
  schedule.edges = {0.0, 0.01 + 1e-18, 0.0200000000000001, 0.05};
  march::snap_edges(lattice, schedule, 1e-15);
  EXPECT_EQ(schedule.edges[1], march::position(lattice, 1));
  EXPECT_EQ(schedule.edges[2], march::position(lattice, 2));
  EXPECT_EQ(schedule.edges[3], march::position(lattice, 5));
  auto broken = lattice;
  broken.starts[1] = 0.05;
  EXPECT_THROW(march::prepare(broken), std::invalid_argument);
}

TEST(RungeKuttaMarch, AMarchOnALatticeOpensDividesAndClosesEveryUnit) {
  std::atomic<bool> stop{false};
  rk::State state;
  // The lattice's interval: the controller learns from the norm its proposal would
  // have scored, which a far longer proposal would inflate.
  state.proposal = 1e-2;
  state.lattice = march::Cursor{};
  Planes engine(stop);
  auto bounds = stopping_bounds(stop);
  bounds.target = 0.1;
  const auto result = rk::run(lattice_controller(), state, engine, bounds);
  ASSERT_EQ(result.march.reason, march::Reason::reached);
  // Every step lands on the next plane: ten intervals, ten accepted steps.
  ASSERT_EQ(result.march.rows.size(), 10 * march::row_columns);
  std::vector<march::PlaneKind> expected;
  for (int unit = 0; unit < 5; ++unit)
    expected.insert(expected.end(), {march::PlaneKind::open, march::PlaneKind::middle,
                                     march::PlaneKind::close});
  EXPECT_EQ(engine.kinds, expected);
  EXPECT_EQ(engine.deltas.front(), two_segments().half_lengths[0]);
  EXPECT_EQ(engine.deltas.back(), two_segments().half_lengths[1]);
  EXPECT_EQ(result.march.units, 5U);
  // A step capped a few ulps short of the last plane has reached it (`LANDING_ULPS`).
  EXPECT_TRUE(march::reached(state.z, 0.1, 8));
  EXPECT_EQ(state.lattice->plane, 10U);
  EXPECT_FALSE(state.lattice->opened);
}

TEST(RungeKuttaMarch, AStopOnALatticeWaitsForTheUnitBoundary) {
  std::atomic<bool> stop{false};
  rk::State state;
  // The lattice's interval: the controller learns from the norm its proposal would
  // have scored, which a far longer proposal would inflate.
  state.proposal = 1e-2;
  state.lattice = march::Cursor{};
  // The stop is asked for in the first trial, inside the first unit.
  Planes engine(stop, 1);
  auto bounds = stopping_bounds(stop);
  bounds.target = 0.1;
  const auto result = rk::run(lattice_controller(), state, engine, bounds);
  ASSERT_EQ(result.march.reason, march::Reason::stopped);
  EXPECT_EQ(engine.kinds, (std::vector<march::PlaneKind>{march::PlaneKind::open,
                                                         march::PlaneKind::middle,
                                                         march::PlaneKind::close}));
  EXPECT_EQ(state.z, march::position(two_segments(), 2));
  EXPECT_FALSE(state.lattice->opened);
}

TEST(RungeKuttaMarch, PeriodicWorkOnALatticeCountsUnits) {
  std::atomic<bool> stop{false};
  rk::State state;
  // The lattice's interval: the controller learns from the norm its proposal would
  // have scored, which a far longer proposal would inflate.
  state.proposal = 1e-2;
  state.lattice = march::Cursor{};
  Planes engine(stop);
  auto bounds = stopping_bounds(stop);
  bounds.target = 0.1;
  bounds.host_units = 2;
  const auto result = rk::run(lattice_controller(), state, engine, bounds);
  // Two units are four accepted steps; the call returns at the second unit's end.
  ASSERT_EQ(result.march.reason, march::Reason::host_step);
  EXPECT_EQ(result.march.rows.size(), 4 * march::row_columns);
  EXPECT_EQ(result.march.units, 2U);
  EXPECT_EQ(state.z, 0.04);
}

TEST(RungeKuttaMarch, AReplayOnALatticeAppliesThePlanesAtItsEdges) {
  std::atomic<bool> stop{false};
  rk::State state;
  // The lattice's interval: the controller learns from the norm its proposal would
  // have scored, which a far longer proposal would inflate.
  state.proposal = 1e-2;
  state.lattice = march::Cursor{};
  Planes engine(stop);
  const auto lattice = two_segments();
  march::Schedule schedule;
  for (std::uint64_t plane = 0; plane < lattice.n_planes; ++plane)
    schedule.edges.push_back(march::position(lattice, plane));
  for (std::size_t step = 0; step + 1 < schedule.edges.size(); ++step)
    schedule.steps.push_back(schedule.edges[step + 1] - schedule.edges[step]);
  auto bounds = stopping_bounds(stop);
  bounds.target = 0.1;
  bounds.replay = true;
  bounds.slack = 1e-15;
  const auto result = rk::run(lattice_controller(), state, engine, bounds, schedule);
  ASSERT_EQ(result.march.reason, march::Reason::reached);
  EXPECT_EQ(engine.kinds.size(), 15U);
  EXPECT_EQ(state.z, 0.1);
  EXPECT_FALSE(state.lattice->opened);
}

TEST(RungeKuttaMarch, ATapersPlanesCarryTheirOwnNumbers) {
  std::atomic<bool> stop{false};
  rk::State state;
  state.proposal = 1e-2;
  state.lattice = march::Cursor{};
  auto policy = lattice_controller();
  auto& lattice = policy.lattice.value();
  // Plane j's radius is 1 + j, its interval's centre's 1.5 + j; contrasts likewise.
  std::vector<double> radius;
  std::vector<double> contrast;
  std::vector<double> centre_radius;
  std::vector<double> centre_contrast;
  for (std::uint64_t plane = 0; plane < lattice.n_planes; ++plane) {
    radius.push_back(1.0 + static_cast<double>(plane));
    contrast.push_back(1e-4 * static_cast<double>(plane));
    if (plane + 1 < lattice.n_planes) {
      centre_radius.push_back(1.5 + static_cast<double>(plane));
      centre_contrast.push_back(1e-4 * (static_cast<double>(plane) + 0.5));
    }
  }
  lattice.radius = radius;
  lattice.contrast = contrast;
  lattice.centre_radius = centre_radius;
  lattice.centre_contrast = centre_contrast;
  march::prepare(lattice);
  Planes engine(stop);
  auto bounds = stopping_bounds(stop);
  bounds.target = 0.1;
  const auto result = rk::run(policy, state, engine, bounds);
  ASSERT_EQ(result.march.reason, march::Reason::reached);
  ASSERT_EQ(engine.tapers.size(), 15U);
  // The first unit: open at plane 0, middle at 1 (each entering its interval), close
  // at 2 (entering none).
  ASSERT_TRUE(engine.tapers[0] && engine.tapers[1] && engine.tapers[2]);
  EXPECT_EQ(engine.tapers[0].value().radius, 1.0);
  EXPECT_TRUE(engine.tapers[0].value().enter);
  EXPECT_EQ(engine.tapers[0].value().interval, 0U);
  EXPECT_EQ(engine.tapers[0].value().centre_radius, 1.5);
  EXPECT_EQ(engine.tapers[1].value().radius, 2.0);
  EXPECT_EQ(engine.tapers[1].value().interval, 1U);
  EXPECT_EQ(engine.tapers[2].value().radius, 3.0);
  EXPECT_FALSE(engine.tapers[2].value().enter);
  // The second unit opens at plane 2 again, entering interval 2.
  EXPECT_EQ(engine.tapers[3].value().radius, 3.0);
  EXPECT_EQ(engine.tapers[3].value().interval, 2U);
  auto short_path = lattice;
  short_path.centre_radius.value().pop_back();
  EXPECT_THROW(march::prepare(short_path), std::invalid_argument);
}
