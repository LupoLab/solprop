// SPDX-FileCopyrightText: 2026 John C. Travers and contributors
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The crystal route's mask shares (solprop SEP 8 section 6.5): the four class sums of
// the mask's pass (`CrystalSource::mask_sums`) against hand values of one tone, the
// above-band sum running to the fine grid's top, the node weight and the column weight
// measuring one thing (Parseval), a short last chunk, the stage's buffers left for the
// stage to rewrite, no allocation at a pass, the band refused by name when it is not
// one interval; the statistic's host finishing (`crystal_mask_shares`) with nothing on
// the mask; and the workspace's pass, counted.

#include "bounds.hpp"
#include "crystal_problems.hpp"
#include "execution.hpp"
#include "solprop_native/general/general_state.hpp"
#include "solprop_native/problem/problem.hpp"
#include "solprop_native/response/crystal.hpp"

#include <Kokkos_Core.hpp>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

// The node blocks are the host's: a device build runs the chunked pass and reports
// none, so their tests are skipped there.
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
#define SKIP_ON_DEVICE() GTEST_SKIP() << "a device build runs the chunked pass"
#else
#define SKIP_ON_DEVICE() static_cast<void>(0)
#endif

namespace native = solprop_native;
using native::Complex;
using native::test::gamma;
using Value = std::complex<double>;

constexpr double kEpsilon = std::numeric_limits<double>::epsilon();
constexpr std::size_t kComponents = 3;
constexpr std::size_t kVoigt = 6;
// A vacuum permittivity other than one, so that a missing factor shows.
constexpr double kEpsilon0 = 0.75;

std::size_t ceil_log2(const std::size_t value) {
  std::size_t levels = 0;
  while ((std::size_t{1} << levels) < value)
    ++levels;
  return levels;
}

// A deterministic, non-degenerate fill.
double fill(const std::size_t index, const double scale) {
  return scale * std::sin(0.7 * static_cast<double>(index) + 0.3);
}

struct Shape {
  std::size_t n_x{1}, n_y{1}, n_t{16}, n_to{32}, chunk{1};
  // The active band, `[lowest, highest]`, coarse bins.
  std::size_t lowest{1}, highest{6};
};

// A crystal problem the source runs: the field grid's crop (the leading fine bins), a
// window of ones, the active band `shape`'s, and either the hand tests' map and tensor
// (`hand`: E_x is branch 0 of each column, the one tensor entry d[x, xx] = 0.5, no Kerr
// term) or a filled map and tensor with a Kerr term.
native::Problem mask_problem(const Shape& shape, const bool hand) {
  native::Problem problem;
  problem.cpu_execution = native::test::table();
  const auto nodes = shape.n_x * shape.n_y;
  problem.dims.n_t = shape.n_t;
  problem.dims.n_to = shape.n_to;
  problem.dims.n_omega = shape.n_t / 2 + 1;
  problem.dims.n_modes = nodes;
  problem.dims.n_nodes = nodes;
  problem.dims.n_pol_state = 2;
  problem.dims.node_chunk = shape.chunk;
  problem.dims.family = native::FieldFamily::field_real;
  problem.spatial.n_x = shape.n_x;
  problem.spatial.n_y = shape.n_y;
  const auto n_omega = problem.dims.n_omega;
  problem.grid.crop_index.resize(n_omega);
  std::iota(problem.grid.crop_index.begin(), problem.grid.crop_index.end(), 0U);
  problem.grid.time_window.assign(shape.n_to, 1.0);
  problem.grid.active_mask.assign(n_omega, 0U);
  for (std::size_t bin = shape.lowest; bin <= shape.highest; ++bin)
    problem.grid.active_mask[bin] = 1U;
  auto& crystal = problem.crystal;
  crystal.enabled = true;
  crystal.epsilon0 = kEpsilon0;
  const auto maps = nodes * kComponents * 2 * n_omega;
  crystal.field_map.assign(maps, 0.0);
  crystal.d_lab.assign(kComponents * kVoigt, 0.0);
  if (hand) {
    for (std::size_t column = 0; column < nodes; ++column)
      for (std::size_t bin = 0; bin < n_omega; ++bin)
        crystal.field_map[column * kComponents * 2 * n_omega + bin] = 1.0;
    crystal.d_lab[0] = 0.5;
  } else {
    for (std::size_t index = 0; index < maps; ++index)
      crystal.field_map[index] = fill(index + 5, 1.0);
    for (std::size_t index = 0; index < crystal.d_lab.size(); ++index)
      crystal.d_lab[index] = fill(index + 11, 0.5);
    crystal.chi3 = 0.3;
  }
  return problem;
}

using LabView = Kokkos::View<Complex**, native::Layout, native::MemorySpace>;
using MaskView = Kokkos::View<unsigned char*, native::Layout, native::MemorySpace>;
using WeightView = Kokkos::View<double*, native::Layout, native::MemorySpace>;

LabView upload_lab(const native::Problem& problem, const std::vector<Value>& lab) {
  LabView view("test.crystal_mask.lab", problem.dims.n_modes * 2, problem.dims.n_omega);
  auto host = Kokkos::create_mirror_view(view);
  for (std::size_t row = 0; row < view.extent(0); ++row)
    for (std::size_t w = 0; w < view.extent(1); ++w) {
      const auto value = lab[row * view.extent(1) + w];
      host(row, w) = Complex(value.real(), value.imag());
    }
  Kokkos::deep_copy(view, host);
  return view;
}

// A filled state of every column and branch.
std::vector<Value> lab_fill(const native::Problem& problem, const std::size_t seed) {
  std::vector<Value> lab(problem.dims.n_modes * 2 * problem.dims.n_omega);
  for (std::size_t index = 0; index < lab.size(); ++index)
    lab[index] = Value(fill(index + seed, 1.0), fill(index + seed + 6, 1.0));
  return lab;
}

// The sample mask a row per state column (both branches the mode's row), `kept(column,
// bin)` deciding each sample, on the device.
template <class Kept> MaskView upload_mask(const native::Problem& problem, Kept kept) {
  const auto n_omega = problem.dims.n_omega;
  MaskView view("test.crystal_mask.admitted", problem.dims.n_modes * 2 * n_omega);
  auto host = Kokkos::create_mirror_view(view);
  for (std::size_t column = 0; column < problem.dims.n_modes; ++column)
    for (std::size_t branch = 0; branch < 2; ++branch)
      for (std::size_t bin = 0; bin < n_omega; ++bin)
        host((column * 2 + branch) * n_omega + bin) = kept(column, bin) ? 1U : 0U;
  Kokkos::deep_copy(view, host);
  return view;
}

bool every_sample(const std::size_t /*column*/, const std::size_t /*bin*/) {
  return true;
}

WeightView upload_weights(const native::Problem& problem, const double weight) {
  WeightView view("test.crystal_mask.column_weight", problem.dims.n_modes);
  Kokkos::deep_copy(view, weight);
  return view;
}

// The sums of `lab` through a planned source of `problem`.
std::array<double, 4> sums_of(const native::Problem& problem,
                              const std::vector<Value>& lab, const MaskView& admitted,
                              const double column_weight) {
  native::CrystalSource source(problem);
  source.plan();
  source.synthesise(upload_lab(problem, lab));
  return source.mask_sums(admitted, upload_weights(problem, column_weight));
}

// One tone of amplitude `amplitude` at coarse bin `tone` on branch 0 of the one column.
std::vector<Value> tone_state(const native::Problem& problem, const std::size_t tone,
                              const Value amplitude) {
  std::vector<Value> lab(2 * problem.dims.n_omega);
  lab[tone] = amplitude;
  return lab;
}

// The relative error, in the norm of the whole polarisation, of the pass on one
// state: the inverse temporal transform's (32 eps a level), doubled by the square,
// the forward transform's, and the pointwise work (synthesis, products, tensor sum,
// factor, window); `transverse` levels of each transverse transform. Fixed before the
// run.
double pass_error(const std::size_t n_to, const std::size_t transverse) {
  return 32.0 * kEpsilon * static_cast<double>(3 * ceil_log2(n_to) + transverse) +
         gamma(16);
}

// The bound on a class sum `S` of a projection of the polarisation whose norm moves by
// `tau` of the total `T` (`|S' - S| <= 2 sqrt(S T) tau + T tau^2`, at most `(2 tau +
// tau^2) T`), plus a serial reduction of `terms` non-negative terms on each side.
double sum_bound(const double tau, const double total, const std::size_t terms) {
  return (2.0 * tau + tau * tau) * total + 2.0 * gamma(terms) * total;
}

double power_of(const Complex value) {
  return value.real() * value.real() + value.imag() * value.imag();
}

// -- the hand values ------------------------------------------------------------------

// A tone `a` at interior coarse bin q of a plane wave whose map gives E_x = a and whose
// one tensor entry is d[x, xx] = d: on the fine grid E_x(t) = (2 |a| / n_t) cos(2 pi q
// t / n_to + phase) (the pack's 1 / n_t), so P_x = 2 eps0 d E_x^2 = C (1 + cos(2 ...))
// with C = 4 eps0 d |a|^2 / n_t^2, and its raw forward transform holds C n_to at the
// zero bin and C n_to / 2 at fine bin 2q. With the one-sided weights (1 at zero, 2 at
// 2q) the zero bin carries `w C^2 n_to^2` and bin 2q `w C^2 n_to^2 / 2`, `w` the
// node weight below and above the band (`n_columns w_c`, here w_c) and the column
// weight in it. |a| = 2, d = 0.5, eps0 = 0.75, n_t = 16: C = 6 / 256, exactly, and
// every hand value is exact. The bound counts the pass's roundings in the norm of the
// total `1.5 w C^2 n_to^2`.
TEST(CrystalMask, TheSumsOfOneToneAreTheHandValues) {
  constexpr double kWeight = 0.75;
  const Value amplitude(1.2, 1.6);
  constexpr double kC = 6.0 / 256.0;
  for (const std::size_t n_to : {std::size_t{32}, std::size_t{64}}) {
    const double square = kC * kC * static_cast<double>(n_to * n_to);
    const double zero = kWeight * square;
    const double twice = kWeight * square / 2.0;
    const double bound = sum_bound(pass_error(n_to, 0), 1.5 * kWeight * square,
                                   kComponents * (n_to / 2 + 1));
    // The band [2, 5] holds the tone at 3 and not twice it, 6: bin 0 is below, bin 6
    // above, nothing in band.
    {
      const auto problem = mask_problem(
          {.n_t = 16, .n_to = n_to, .chunk = 1, .lowest = 2, .highest = 5}, true);
      const auto all = upload_mask(problem, every_sample);
      const auto sums =
          sums_of(problem, tone_state(problem, 3, amplitude), all, kWeight);
      EXPECT_NEAR(sums[0], zero, bound) << "below, n_to = " << n_to;
      EXPECT_NEAR(sums[1], twice, bound) << "above, n_to = " << n_to;
      EXPECT_NEAR(sums[2], 0.0, bound) << "off, n_to = " << n_to;
      EXPECT_NEAR(sums[3], 0.0, bound) << "on, n_to = " << n_to;
    }
    // The band [1, 6] holds both: bin 0 below, bin 6 in band, on the mask, then off it.
    const auto problem = mask_problem(
        {.n_t = 16, .n_to = n_to, .chunk = 1, .lowest = 1, .highest = 6}, true);
    const auto state = tone_state(problem, 3, amplitude);
    const auto all = upload_mask(problem, every_sample);
    const auto on = sums_of(problem, state, all, kWeight);
    EXPECT_NEAR(on[0], zero, bound) << "below, n_to = " << n_to;
    EXPECT_NEAR(on[1], 0.0, bound) << "above, n_to = " << n_to;
    EXPECT_NEAR(on[2], 0.0, bound) << "off, n_to = " << n_to;
    EXPECT_NEAR(on[3], twice, bound) << "on, n_to = " << n_to;
    const auto off_six =
        upload_mask(problem, [](const std::size_t /*column*/, const std::size_t bin) {
          return bin != 6;
        });
    const auto off = sums_of(problem, state, off_six, kWeight);
    EXPECT_NEAR(off[2], twice, bound) << "off, n_to = " << n_to;
    EXPECT_NEAR(off[3], 0.0, bound) << "on, n_to = " << n_to;
  }
}

// The above-band sum runs over the un-cropped fine spectrum to the fine Nyquist bin,
// not to the coarse grid's top: at n_to = 4 n_t = 64 a tone at coarse bin 6 puts twice
// itself at fine bin 12, past the coarse grid's last bin 8, and it is counted above
// (`w C^2 n_to^2 / 2`, as in the hand values above); stopped at bin 8 it would read 0.
// On a Cartesian grid the parity rows hold this to 98 and 420 of their bounds: this
// test carries it there.
TEST(CrystalMask, AboveRunsToTheFineGridSTop) {
  constexpr double kWeight = 0.75;
  constexpr double kC = 6.0 / 256.0;
  constexpr std::size_t kFine = 64;
  const auto problem = mask_problem(
      {.n_t = 16, .n_to = kFine, .chunk = 1, .lowest = 2, .highest = 7}, true);
  ASSERT_LT(problem.dims.n_omega - 1, std::size_t{12});
  const auto all = upload_mask(problem, every_sample);
  const auto sums =
      sums_of(problem, tone_state(problem, 6, Value(1.2, 1.6)), all, kWeight);
  const double square = kC * kC * static_cast<double>(kFine * kFine);
  const double bound = sum_bound(pass_error(kFine, 0), 1.5 * kWeight * square,
                                 kComponents * (kFine / 2 + 1));
  EXPECT_NEAR(sums[1], kWeight * square / 2.0, bound);
  EXPECT_NEAR(sums[0], kWeight * square, bound);
}

// -- the two transverse weights -------------------------------------------------------

// On a 9 x 12 grid the in-band sums at the columns with the column weight `w_c`
// (`off + on`) equal the in-band power of the node spectra summed per node with the
// node weight `w_node = n_columns w_c` (Parseval through the unnormalised forward
// transverse transform), formed here on the host from the source's own node spectra
// chunk by chunk; and the sums below and above the band (`below + above`) equal the
// node spectra's power outside the band, `[0, lowest)` and `(highest, n_to / 2]`, with
// the node weight. Swapping the two weights moves either comparison by n_columns =
// 108. Bounds: in band, the forward transverse transform's 32 eps a level (ceil log2 9
// + ceil log2 12), which the per-node side does not take, and both reductions; out of
// band, two evaluations of the node spectra (twice the pass error, the sources' plans
// being their own) and both reductions.
TEST(CrystalMask, TheNodeWeightAndTheColumnWeightDifferByTheColumnCount) {
  const Shape shape{.n_x = 9,
                    .n_y = 12,
                    .n_t = 16,
                    .n_to = 32,
                    .chunk = 5,
                    .lowest = 1,
                    .highest = 7};
  const auto problem = mask_problem(shape, false);
  const auto nodes = shape.n_x * shape.n_y;
  constexpr double kColumnWeight = 0.25;
  const double node_weight = static_cast<double>(nodes) * kColumnWeight;
  const auto lab = lab_fill(problem, 17);
  const auto some =
      upload_mask(problem, [](const std::size_t column, const std::size_t bin) {
        return (column + bin) % 3 != 0;
      });
  const auto sums = sums_of(problem, lab, some, kColumnWeight);
  // The chunked pass, whose stages this drives one by one.
  native::CrystalSource source(problem,
                               {.mode = native::CrystalHostPass::Mode::chunked});
  source.plan();
  source.synthesise(upload_lab(problem, lab));
  source.transverse(KokkosFFT::Direction::backward);
  double per_node = 0.0;
  double outside = 0.0;
  const auto nyquist = shape.n_to / 2;
  for (std::size_t first = 0; first < nodes; first += shape.chunk) {
    const auto count = std::min(shape.chunk, nodes - first);
    source.pack(first, count);
    source.to_time(count);
    source.contract(count);
    source.to_frequency(count);
    const auto spectrum = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{},
                                                              source.node_spectrum());
    for (std::size_t row = 0; row < count * kComponents; ++row)
      for (std::size_t bin = shape.lowest; bin <= shape.highest; ++bin)
        per_node += node_weight * native::one_sided_weight(bin, nyquist) *
                    power_of(spectrum(row, bin));
    for (std::size_t row = 0; row < count * kComponents; ++row)
      for (std::size_t bin = 0; bin <= nyquist; ++bin)
        if (bin < shape.lowest || bin > shape.highest)
          outside += node_weight * native::one_sided_weight(bin, nyquist) *
                     power_of(spectrum(row, bin));
  }
  ASSERT_GT(sums[2], 0.0);
  ASSERT_GT(sums[3], 0.0);
  const double tau = 32.0 * kEpsilon *
                     static_cast<double>(ceil_log2(shape.n_x) + ceil_log2(shape.n_y));
  const auto terms = kComponents * nodes * (shape.highest - shape.lowest + 1);
  EXPECT_NEAR(sums[2] + sums[3], per_node, sum_bound(tau, per_node, terms));
  ASSERT_GT(sums[0], 0.0);
  ASSERT_GT(sums[1], 0.0);
  const auto outside_terms = kComponents * nodes * (nyquist + 1);
  EXPECT_NEAR(sums[0] + sums[1], outside,
              sum_bound(2.0 * pass_error(shape.n_to, 0), outside, outside_terms));
}

// Column weights that differ between columns are refused by name, as a
// `BackendRefusal` (solprop's `BackendError`): the node weight of the sums below and
// above the band is n_columns times one column's weight.
TEST(CrystalMask, ColumnWeightsThatAreNotUniformAreRefusedByName) {
  const Shape shape{.n_x = 3, .n_y = 4, .n_t = 16, .n_to = 32, .chunk = 5};
  auto problem = mask_problem(shape, false);
  problem.crystal.column_weight.assign(shape.n_x * shape.n_y, 0.25);
  problem.crystal.column_weight[5] = 0.5;
  native::CrystalSource source(problem);
  source.plan();
  source.synthesise(upload_lab(problem, lab_fill(problem, 3)));
  const auto all = upload_mask(problem, every_sample);
  try {
    static_cast<void>(source.mask_sums(all, upload_weights(problem, 0.25)));
    ADD_FAILURE() << "uneven column weights were summed";
  } catch (const native::BackendRefusal& error) {
    EXPECT_NE(std::string(error.what()).find("crystal.column_weight is not uniform"),
              std::string::npos)
        << error.what();
  }
}

// -- chunks, buffers, allocations -----------------------------------------------------

// The 9 x 12 grid in chunks of 7 (a short last chunk of 3, its own plans over the
// leading rows) gives the one-chunk sums, each within the bound of two passes whose
// temporal transforms may round otherwise (other row counts, other plans): twice the
// pass error, and both reductions.
TEST(CrystalMask, ATailChunkIsTheOneChunkSums) {
  Shape shape{.n_x = 9, .n_y = 12, .n_t = 16, .n_to = 32, .chunk = 7};
  const auto chunked = mask_problem(shape, false);
  shape.chunk = shape.n_x * shape.n_y;
  const auto whole = mask_problem(shape, false);
  const auto lab = lab_fill(chunked, 29);
  const auto some =
      upload_mask(chunked, [](const std::size_t column, const std::size_t bin) {
        return (column * 7 + bin) % 4 != 0;
      });
  const auto ours = sums_of(chunked, lab, some, 0.5);
  const auto theirs = sums_of(whole, lab, some, 0.5);
  const double total = theirs[0] + theirs[1] + theirs[2] + theirs[3];
  const double bound = sum_bound(2.0 * pass_error(shape.n_to, 8), total,
                                 kComponents * shape.chunk * (shape.n_to / 2 + 1));
  for (std::size_t index = 0; index < 4; ++index) {
    EXPECT_GT(theirs[index], 0.0) << "sum " << index;
    EXPECT_NEAR(ours[index], theirs[index], bound) << "sum " << index;
  }
}

// The scratch, flat.
std::vector<Complex> scratch_of(const native::CrystalSource& source) {
  const auto host =
      Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, source.scratch());
  return {host.data(), host.data() + host.size()};
}

// A stage after the mask's pass is the stage before it, bit for bit: the stage
// rewrites every scratch cell and every node-buffer element it reads (the synthesis
// every (component, bin, node), the pack the crop's bins and the gaps of each chunk's
// rows), so whatever the pass left there is never read. One source, so one set of
// plans: the same instructions on the same inputs.
TEST(CrystalMask, ThePassLeavesTheStageBuffersAsTheStageRewritesThem) {
  const Shape shape{.n_x = 9, .n_y = 12, .n_t = 16, .n_to = 32, .chunk = 7};
  const auto problem = mask_problem(shape, false);
  native::CrystalSource source(problem);
  source.plan();
  const auto stage = upload_lab(problem, lab_fill(problem, 41));
  source.synthesise(stage);
  source.evaluate();
  const auto before = scratch_of(source);
  source.synthesise(upload_lab(problem, lab_fill(problem, 3)));
  const auto all = upload_mask(problem, every_sample);
  static_cast<void>(source.mask_sums(all, upload_weights(problem, 1.0)));
  source.synthesise(stage);
  source.evaluate();
  const auto after = scratch_of(source);
  ASSERT_EQ(before.size(), after.size());
  std::size_t moved = 0;
  for (std::size_t index = 0; index < before.size(); ++index)
    if (before[index] != after[index])
      ++moved;
  EXPECT_EQ(moved, 0U);
}

std::vector<std::uint64_t> allocated_bytes;

// A pass allocates nothing through Kokkos on the device or the host (zero-byte scratch
// excepted): every view and plan it uses is the source's, made at construction and in
// `plan`, and the sums are host scalars.
TEST(CrystalMask, AnEvaluationAllocatesNothing) {
  const Shape shape{.n_x = 9, .n_y = 12, .n_t = 16, .n_to = 32, .chunk = 7};
  const auto problem = mask_problem(shape, false);
  native::CrystalSource source(problem);
  source.plan();
  const auto lab = upload_lab(problem, lab_fill(problem, 7));
  const auto all = upload_mask(problem, every_sample);
  const auto weights = upload_weights(problem, 1.0);
  source.synthesise(lab);
  const auto first = source.mask_sums(all, weights);
  source.synthesise(lab);
  const auto previous = Kokkos::Tools::Experimental::get_callbacks();
  allocated_bytes.clear();
  Kokkos::Tools::Experimental::set_allocate_data_callback(
      [](Kokkos::Profiling::SpaceHandle /*space*/, const char* /*label*/,
         const void* /*pointer*/, const std::uint64_t size) {
        if (size > 0)
          allocated_bytes.push_back(size);
      });
  const auto again = source.mask_sums(all, weights);
  Kokkos::Tools::Experimental::set_callbacks(previous);
  EXPECT_TRUE(allocated_bytes.empty()) << allocated_bytes.size() << " allocations";
  EXPECT_GT(first[3], 0.0);
  EXPECT_GT(again[3], 0.0);
}

// An active band with a hole, or none, is refused by name, as a `BackendRefusal`
// (solprop's `BackendError`): the classes are one interval of bins (solprop's field
// grid), and the stage reads no band.
TEST(CrystalMask, ABandThatIsNotOneIntervalIsRefusedByName) {
  const Shape shape{.n_t = 16, .n_to = 32, .lowest = 1, .highest = 6};
  for (const bool empty : {false, true}) {
    auto problem = mask_problem(shape, true);
    if (empty)
      problem.grid.active_mask.assign(problem.dims.n_omega, 0U);
    else
      problem.grid.active_mask[3] = 0U;
    native::CrystalSource source(problem);
    source.plan();
    source.synthesise(upload_lab(problem, tone_state(problem, 3, Value(1.0))));
    const auto all = upload_mask(problem, every_sample);
    try {
      static_cast<void>(source.mask_sums(all, upload_weights(problem, 1.0)));
      ADD_FAILURE() << "a band that is not one interval was summed";
    } catch (const native::BackendRefusal& error) {
      EXPECT_EQ(std::string(error.what()),
                "the mask's class sums of the statistic `mask_shares` need the active "
                "band as one interval of bins: grid.active_mask is not one on this "
                "problem");
    }
  }
}

// -- the statistic --------------------------------------------------------------------

// solprop's `mask_share_ratios`: three parts over the part on the mask, then its share
// of the total (its docstring's example, exact in binary); with nothing on the mask
// each of the first three is inf where its part is not zero and 0 where it is, the
// fourth 0 (sums (1, 0, 2, 0)); a zero state's four zeros give four zeros; a sum that
// is not finite is refused.
TEST(CrystalMask, NothingOnTheMaskGivesInfAndZero) {
  constexpr double kInfinity = std::numeric_limits<double>::infinity();
  EXPECT_EQ(native::crystal_mask_shares({5.0, 0.0, 1.0, 4.0}),
            (std::array<double, 4>{1.25, 0.0, 0.25, 0.4}));
  EXPECT_EQ(native::crystal_mask_shares({1.0, 0.0, 2.0, 0.0}),
            (std::array<double, 4>{kInfinity, 0.0, kInfinity, 0.0}));
  EXPECT_EQ(native::crystal_mask_shares({0.0, 0.0, 0.0, 0.0}),
            (std::array<double, 4>{0.0, 0.0, 0.0, 0.0}));
  const double nan = std::numeric_limits<double>::quiet_NaN();
  for (std::size_t index = 0; index < 4; ++index) {
    std::array<double, 4> sums{1.0, 1.0, 1.0, 1.0};
    sums[index] = index % 2 == 0 ? nan : kInfinity;
    EXPECT_THROW(static_cast<void>(native::crystal_mask_shares(sums)),
                 native::BackendRefusal)
        << "sum " << index;
  }
  // The message keeps a small sum's digits (`std::to_string` would print 0.000000).
  try {
    static_cast<void>(native::crystal_mask_shares({1e-20, 0.0, nan, 1.0}));
    ADD_FAILURE() << "a NaN sum was finished";
  } catch (const native::BackendRefusal& error) {
    EXPECT_NE(std::string(error.what()).find("below = 1e-20"), std::string::npos)
        << error.what();
  }
}

// The workspace's pass on the loaded state: the state synthesised, the source's sums
// with the workspace's mask and column weights, and one pass counted per reading. The
// plane wave's three bins are all active and on the mask: nothing lies below the band
// (its lowest bin is 0, so no below reduction runs) and nothing is off the mask (every
// in-band term is skipped), both exactly 0.
TEST(CrystalMask, TheWorkspaceCountsEachPass) {
  native::GeneralState state(native::test::crystal_statistics_problem());
  const std::vector<Complex> launch{Complex(0.5), Complex(1.0, 0.5), Complex(0.0),
                                    Complex(0.0), Complex(0.0),      Complex(0.0)};
  state.set_initial(launch, {});
  EXPECT_EQ(state.crystal_passes().mask, 0U);
  const auto sums = state.crystal_mask_sums();
  EXPECT_EQ(state.crystal_passes().mask, 1U);
  EXPECT_EQ(sums[0], 0.0);
  EXPECT_TRUE(std::isfinite(sums[1]));
  EXPECT_EQ(sums[2], 0.0);
  EXPECT_GT(sums[3], 0.0);
  static_cast<void>(state.crystal_mask_sums());
  EXPECT_EQ(state.crystal_passes().mask, 2U);
}

// The mask's sums with dead planes (bins no column admits: below, inside and above the
// live run, inside the active band) against the same problem with every plane live:
// the on and off sums read the whole band and the fine sums every fine bin, so each
// sum is the full pass's, within the tail-chunk test's bound of two passes whose
// transforms may round otherwise.
TEST(CrystalMask, DeadPlanesChangeNoSum) {
  const Shape shape{.n_x = 3, .n_y = 4, .n_t = 16, .n_to = 32, .chunk = 5};
  auto problem = mask_problem(shape, false);
  const auto n_omega = problem.dims.n_omega;
  const auto nodes = problem.dims.n_modes;
  // Live bins 2 to 5 of the band [1, 6]: bins 1 and 6 dead outside the run, bin 4
  // dead inside it.
  const auto kept = [](const std::size_t column, const std::size_t bin) {
    return bin == 2 || bin == 5 || (bin == 3 && column % 2 == 0);
  };
  problem.crystal.admitted.assign(nodes * n_omega, 0U);
  for (std::size_t column = 0; column < nodes; ++column)
    for (std::size_t bin = 0; bin < n_omega; ++bin) {
      if (kept(column, bin)) {
        problem.crystal.admitted[column * n_omega + bin] = 1U;
        continue;
      }
      for (std::size_t row = 0; row < kComponents * 2; ++row)
        problem.crystal.field_map[(column * kComponents * 2 + row) * n_omega + bin] =
            0.0;
    }
  auto everything = problem;
  everything.crystal.admitted.clear();
  const auto lab = lab_fill(problem, 29);
  const auto admitted = upload_mask(problem, kept);
  {
    const native::CrystalSource source(problem);
    ASSERT_EQ(source.live_bins().first, 2U);
    ASSERT_EQ(source.live_bins().count, 4U);
  }
  const auto ours = sums_of(problem, lab, admitted, 0.5);
  const auto theirs = sums_of(everything, lab, admitted, 0.5);
  const double total = theirs[0] + theirs[1] + theirs[2] + theirs[3];
  const double bound = sum_bound(
      2.0 * pass_error(shape.n_to, ceil_log2(shape.n_x) + ceil_log2(shape.n_y)), total,
      kComponents * nodes * (shape.n_to / 2 + 1));
  for (std::size_t index = 0; index < 4; ++index) {
    EXPECT_GT(theirs[index], 0.0) << "sum " << index;
    EXPECT_NEAR(ours[index], theirs[index], bound) << "sum " << index;
  }
}

// The mask's sums in the host's node blocks against the chunked pass's: a short last
// block (108 nodes in blocks of 5 on three threads), more threads than nodes, and the
// dead planes of DeadPlanesChangeNoSum. The fine sums come from each thread's blocks,
// added slot by slot; the on and off sums read every bin the blocks cropped. Bound,
// fixed before the run: ATailChunkIsTheOneChunkSums', two passes whose temporal
// transforms may round otherwise, and both reductions.
TEST(CrystalMask, TheSumsInNodeBlocksAreTheChunkedSums) {
  SKIP_ON_DEVICE();
  const auto fused = native::CrystalHostPass::Mode::fused;
  struct Case {
    const char* name;
    Shape shape;
    native::CrystalHostPass pass;
    bool dead;
  };
  const std::array cases{
      Case{.name = "tail block",
           .shape = {.n_x = 9, .n_y = 12, .n_t = 16, .n_to = 32, .chunk = 7},
           .pass = {.mode = fused, .block = 5, .threads = 3},
           .dead = false},
      Case{.name = "threads > nodes",
           .shape = {.n_x = 3, .n_y = 2, .n_t = 16, .n_to = 32, .chunk = 6},
           .pass = {.mode = fused, .threads = 16},
           .dead = false},
      Case{.name = "dead planes",
           .shape = {.n_x = 3, .n_y = 4, .n_t = 16, .n_to = 32, .chunk = 5},
           .pass = {.mode = fused, .block = 4, .threads = 2},
           .dead = true},
  };
  const auto kept = [](const std::size_t column, const std::size_t bin) {
    return bin == 2 || bin == 5 || (bin == 3 && column % 2 == 0);
  };
  for (const auto& [name, shape, pass, dead] : cases) {
    SCOPED_TRACE(name);
    auto problem = mask_problem(shape, false);
    const auto nodes = problem.dims.n_modes;
    const auto n_omega = problem.dims.n_omega;
    if (dead) {
      problem.crystal.admitted.assign(nodes * n_omega, 0U);
      for (std::size_t column = 0; column < nodes; ++column)
        for (std::size_t bin = 0; bin < n_omega; ++bin) {
          if (kept(column, bin)) {
            problem.crystal.admitted[column * n_omega + bin] = 1U;
            continue;
          }
          for (std::size_t row = 0; row < kComponents * 2; ++row)
            problem.crystal
                .field_map[(column * kComponents * 2 + row) * n_omega + bin] = 0.0;
        }
    }
    const auto lab = lab_fill(problem, 29);
    const auto admitted =
        dead
            ? upload_mask(problem, kept)
            : upload_mask(problem, [](const std::size_t column, const std::size_t bin) {
                return (column * 7 + bin) % 4 != 0;
              });
    const auto sums = [&](const native::CrystalHostPass& host) {
      native::CrystalSource source(problem, host);
      source.plan();
      EXPECT_EQ(source.node_blocks().fused,
                host.mode == native::CrystalHostPass::Mode::fused);
      source.synthesise(upload_lab(problem, lab));
      return source.mask_sums(admitted, upload_weights(problem, 0.5));
    };
    const auto theirs = sums({.mode = native::CrystalHostPass::Mode::chunked});
    const auto ours = sums(pass);
    const double total = theirs[0] + theirs[1] + theirs[2] + theirs[3];
    const double bound = sum_bound(
        2.0 * pass_error(shape.n_to, ceil_log2(shape.n_x) + ceil_log2(shape.n_y)),
        total, kComponents * nodes * (shape.n_to / 2 + 1));
    for (std::size_t index = 0; index < 4; ++index) {
      EXPECT_GT(theirs[index], 0.0) << "sum " << index;
      EXPECT_NEAR(ours[index], theirs[index], bound) << "sum " << index;
    }
    // The same blocks on another width, and the same source again, are two more passes
    // under the same bound.
    auto narrow = pass;
    narrow.block = pass.block != 0 ? pass.block : 1;
    auto wide = narrow;
    narrow.threads = 1;
    wide.threads = 4;
    const auto once = sums(narrow);
    const auto across = sums(wide);
    const auto again = sums(narrow);
    for (std::size_t index = 0; index < 4; ++index) {
      EXPECT_NEAR(across[index], once[index], bound) << "width, sum " << index;
      EXPECT_NEAR(again[index], once[index], bound) << "again, sum " << index;
    }
  }
}

} // namespace
