// SPDX-FileCopyrightText: 2026 John C. Travers and contributors
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The crystal route's node pass, implemented (crystal.hpp): the problem checks, the
// upload of the field map, window and crop, the persistent plans, and the stages of
// `CrystalSource::evaluate` -- `transverse`, `pack`, `to_time`, `contract`,
// `to_frequency` and `crop` -- with the synthesis and projection over every column, and
// the in-stage absorbers' term, `evaluate_absorber`, on its own volumes, and the split
// step, `apply_split`, on the same volumes with rows of its own.
// The moves between the plane-major scratch and the chunk's rows take the free
// route's traversals: host tiles, or a device's team-scratch tiles.

#include "solprop_native/response/crystal.hpp"

// The free route's traversals, private to the general unit (no public include path
// holds them); the node pass moves the scratch as that route moves its own.
#include "../general/traversal.hpp"
#include "solprop_native/runtime/cache_size.hpp"
#include "solprop_native/runtime/launch.hpp"
#include "solprop_native/runtime/refuse.hpp"
#include "solprop_native/runtime/setup_data.hpp"
#include "solprop_native/transforms/fft_plan.hpp"
#include "solprop_native/transforms/fftw_wisdom.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace solprop_native {
namespace {

using general::cartesian_for;

const char* family_name(const FieldFamily family) {
  switch (family) {
  case FieldFamily::field_real:
    return "field_real";
  case FieldFamily::field_analytic:
    return "field_analytic";
  case FieldFamily::envelope:
    return "envelope";
  }
  return "unknown";
}

// The fine bins no coarse bin is packed into, which each chunk's pack zeroes.
std::vector<std::size_t> fine_gaps(const Problem& problem) {
  std::vector<unsigned char> taken(problem.dims.n_to / 2 + 1, 0U);
  for (const auto bin : problem.grid.crop_index)
    taken[bin] = 1U;
  std::vector<std::size_t> gaps;
  for (std::size_t bin = 0; bin < taken.size(); ++bin)
    if (taken[bin] == 0U)
      gaps.push_back(bin);
  return gaps;
}

#if !defined(KOKKOS_ENABLE_CUDA) && !defined(KOKKOS_ENABLE_HIP)
// The host's pack and crop between the scratch and a chunk's rows (row
// `component * count + node`), node-inner: one task per (component, bin, run of up to
// `crystal_node_run` nodes), its nodes one contiguous run of the scratch. The free
// route's tiles (`general::crossing_for`) instead step a whole transverse plane per
// row of a tile, and on a power-of-two plane those reads fall into the same cache
// sets; a contiguous run reads each line once. The rows side is strided by a row
// length, which the cache absorbs: a run touches `crystal_node_run` lines at most.
// `element(component, offset, node)` is called once per (component, bin `offset` of
// `bins`, node of the chunk); with `Streaming` each task fences its streaming stores.
// 256 nodes: 4 KiB of the scratch a run, long enough to stream and short enough to
// spread a chunk of few bins over the threads.
//
// A task is sized by the elements it touches, not by its node run alone: it takes its
// run over a span of consecutive bins, bins outer and nodes inner, so that it touches
// at least `crystal_task_elements` (16 bins of a full run; at one node, a plane wave's,
// a bin-contiguous run of the scratch and of a row, the order the tiles took there),
// and a short run does not leave each task too little work to pay for itself.
constexpr std::size_t crystal_node_run = 256;
constexpr std::size_t crystal_task_elements = 4096;

// The bins a task takes for a node run of `run` nodes among `bins` bins.
[[nodiscard]] constexpr std::size_t crystal_task_bins(const std::size_t run,
                                                      const std::size_t bins) noexcept {
  const std::size_t wanted = (crystal_task_elements + run - 1) / (run == 0 ? 1 : run);
  return std::max<std::size_t>(1, std::min(wanted, bins));
}

template <bool Streaming = false, class Function>
void node_inner_for(const char* label, const ExecutionSpace& execution,
                    const std::size_t components, const std::size_t bins,
                    const std::size_t count, const Function& element) {
  const std::size_t runs = (count + crystal_node_run - 1) / crystal_node_run;
  const std::size_t span = crystal_task_bins(std::min(count, crystal_node_run), bins);
  const std::size_t spans = (bins + span - 1) / span;
  launch::parallel_for(
      label,
      Kokkos::RangePolicy<ExecutionSpace>(execution, 0, components * spans * runs),
      KOKKOS_LAMBDA(const std::size_t index) {
        const std::size_t line = index / runs;
        const std::size_t begin = (index - line * runs) * crystal_node_run;
        const std::size_t end = std::min(count, begin + crystal_node_run);
        const std::size_t component = line / spans;
        const std::size_t first = (line - component * spans) * span;
        const std::size_t last = std::min(bins, first + span);
        for (std::size_t offset = first; offset < last; ++offset)
          for (std::size_t node = begin; node < end; ++node)
            element(component, offset, node);
        if constexpr (Streaming)
          general::stream_fence();
      });
}

// One FFTW plan, destroyed with its holder (planning and destruction run on the
// planning thread, with the GIL held, as every FFTW plan here).
class RowPlan {
public:
  RowPlan() = default;
  explicit RowPlan(fftw_plan plan) noexcept : plan_(plan) {}
  ~RowPlan() {
    if (plan_ != nullptr)
      fftw_destroy_plan(plan_);
  }
  RowPlan(const RowPlan&) = delete;
  RowPlan& operator=(const RowPlan&) = delete;
  RowPlan(RowPlan&& other) noexcept : plan_(std::exchange(other.plan_, nullptr)) {}
  RowPlan& operator=(RowPlan&& other) noexcept {
    if (this != &other) {
      if (plan_ != nullptr)
        fftw_destroy_plan(plan_);
      plan_ = std::exchange(other.plan_, nullptr);
    }
    return *this;
  }
  [[nodiscard]] fftw_plan get() const noexcept { return plan_; }

private:
  fftw_plan plan_{};
};

// A one-thread plan of `rows` contiguous real rows of `n` samples and their one-sided
// spectra (`n / 2 + 1` bins), `inverse` complex-to-real or else real-to-complex, on the
// first block's buffers: every thread executes it on its own buffers with FFTW's
// new-array functions, which need the same strides and alignment. Seeded as a row
// transform on one thread (`begin_seed`): measured under the default policy, at the
// workspace's planning otherwise, and planned at estimate where the policy leaves it
// there or the profile's wisdom no longer builds it. Planning overwrites both arrays.
RowPlan block_plan(const bool inverse, const std::size_t n, const std::size_t rows,
                   Complex* spectrum, double* time) {
  const int samples = static_cast<int>(n);
  const int bins = samples / 2 + 1;
  const int howmany = static_cast<int>(rows);
  auto* complex = reinterpret_cast<fftw_complex*>(spectrum);
  const auto create = [&](const unsigned flags) {
    return inverse ? fftw_plan_many_dft_c2r(1, &samples, howmany, complex, &bins, 1,
                                            bins, time, &samples, 1, samples, flags)
                   : fftw_plan_many_dft_r2c(1, &samples, howmany, time, &samples, 1,
                                            samples, complex, &bins, 1, bins, flags);
  };
  const std::string key = inverse
                              ? fft_plan_key("c2r", std::to_string(samples), howmany,
                                             bins, samples, spectrum, time, 1)
                              : fft_plan_key("r2c", std::to_string(samples), howmany,
                                             samples, bins, time, spectrum, 1);
  fftw_init_threads();
  fftw_plan_with_nthreads(1);
  fftw_plan plan = nullptr;
  if (const auto chosen = begin_seed(key, FftShape::rows, 1)) {
    plan = create(*chosen);
    end_seed(key, *chosen, plan != nullptr);
    fftw_plan_with_nthreads(1);
  }
  if (plan == nullptr)
    plan = create(FFTW_ESTIMATE);
  if (plan == nullptr)
    throw std::runtime_error(
        "the crystal source could not plan its block transforms (" + key + ")");
  return RowPlan(plan);
}

// What a block of the host's node blocks does between its pack and its crop.
enum class BlockKind : std::uint8_t { evaluate, absorber, mask };

// One block of nodes on one thread's buffers: the pack, the inverse transform, the
// pointwise step, the forward transform and the crop, each the chunked pass's stage on
// the block's rows (row `component * count + node`), through the same functors, so
// that only the transforms' batching differs from a chunk's. `slot` names the
// thread's buffers; `index` the block, nodes `[index * block, ...)`.
struct NodeBlock {
  CrystalCells cells;
  Complex* spectrum{};
  double* time{};
  std::size_t spectrum_stride{}, time_stride{};
  std::size_t nodes{}, block{}, n_to{};
  fftw_plan inverse{}, forward{}, tail_inverse{}, tail_forward{};
  BlockKind kind{};
  // The pack: the live bins at `scale`, every other fine bin zeroed (the node pass's
  // zeros are the dead coarse bins and the fine gaps; the absorber's, every bin outside
  // the live ones); the crop's bins `written` (`crop` maps a coarse bin to its fine
  // one).
  CrystalBins live, written;
  double scale{};
  CrystalSource::IndexView crop, gaps;
  // The node pass's contraction.
  ConstRealView window;
  QuadraticContraction quadratic;
  CubicContraction cubic;
  bool cubic_term{};
  // The absorbers' term.
  ConstRealView factor, collar;
  bool collared{};
  // The mask's fine sums of block `index`, written to `sums[2 index]` (below) and
  // `sums[2 index + 1]` (above), so that their total, taken in block order, does not
  // depend on which thread ran which block.
  ConstRealView column_weight;
  std::size_t lowest{}, above_first{}, above_bins{}, nyquist{};
  double columns{};
  double* sums{};

  using Rows = Kokkos::View<Complex**, Layout, MemorySpace>;
  using Times = Kokkos::View<double**, Layout, MemorySpace>;

  template <bool Cubic>
  void contract(const Times& rows, const std::size_t count) const {
    const CrystalContraction<Cubic> contraction{.time = rows,
                                                .window = window,
                                                .quadratic = quadratic,
                                                .cubic = cubic,
                                                .count = count};
    for (std::size_t node = 0; node < count; ++node)
      for (std::size_t sample = 0; sample < n_to; ++sample)
        contraction(node, sample);
  }

  void operator()(const std::size_t slot, const std::size_t index) const {
    const std::size_t first = index * block;
    const std::size_t count = std::min(block, nodes - first);
    const bool full = count == block;
    const std::size_t bins = n_to / 2 + 1;
    Complex* own_spectrum = spectrum + slot * spectrum_stride;
    double* own_time = time + slot * time_stride;
    const bool absorber = kind == BlockKind::absorber;
    const std::size_t components = absorber ? crystal_branches : crystal_components;
    const std::size_t rows = components * count;
    const Rows rows_spectrum(own_spectrum, rows, bins);
    const Times rows_time(own_time, rows, n_to);
    if (absorber) {
      const CrystalAbsorberPack pack{.spectrum = rows_spectrum,
                                     .cells = cells,
                                     .first = first,
                                     .count = count,
                                     .lowest = live.first,
                                     .bins = live.count,
                                     .scale = scale};
      for (std::size_t row = 0; row < rows; ++row)
        for (std::size_t zero = 0; zero < bins - live.count; ++zero)
          pack(row, zero < live.first ? zero : zero + live.count);
      for (std::size_t branch = 0; branch < components; ++branch)
        for (std::size_t offset = 0; offset < live.count; ++offset)
          for (std::size_t node = 0; node < count; ++node)
            pack(branch * count + node, live.first + offset);
    } else {
      // As `CrystalSource::pack`: index `i` of a row's zeros is coarse bin `i` below
      // the live bins, `i + live.count` above them, and gap `i - outside` past both
      // (`outside` the coarse bins outside the live ones).
      const std::size_t outside = crop.extent(0) - live.count;
      for (std::size_t row = 0; row < rows; ++row)
        for (std::size_t zero = 0; zero < outside + gaps.extent(0); ++zero) {
          std::size_t bin = zero;
          if (zero >= outside)
            bin = gaps(zero - outside);
          else if (zero >= live.first)
            bin = zero + live.count;
          rows_spectrum(row, bin) = Complex{};
        }
      for (std::size_t component = 0; component < components; ++component)
        for (std::size_t offset = 0; offset < live.count; ++offset) {
          const std::size_t omega = live.first + offset;
          const Complex* source = &cells(component, omega, first);
          const std::size_t fine = crop(omega);
          for (std::size_t node = 0; node < count; ++node)
            rows_spectrum(component * count + node, fine) = scale * source[node];
        }
    }
    fftw_execute_dft_c2r(full ? inverse : tail_inverse,
                         reinterpret_cast<fftw_complex*>(own_spectrum), own_time);
    if (absorber) {
      const CrystalAbsorberRate rate{.time = rows_time, .factor = factor};
      for (std::size_t row = 0; row < rows; ++row)
        for (std::size_t sample = 0; sample < n_to; ++sample)
          rate(row, sample);
    } else if (cubic_term) {
      contract<true>(rows_time, count);
    } else {
      contract<false>(rows_time, count);
    }
    fftw_execute_dft_r2c(full ? forward : tail_forward, own_time,
                         reinterpret_cast<fftw_complex*>(own_spectrum));
    if (kind == BlockKind::mask) {
      CrystalMaskFine fine{.spectrum = rows_spectrum,
                           .column_weight = column_weight,
                           .first = 0,
                           .bins = lowest,
                           .nyquist = nyquist,
                           .columns = columns};
      double below = 0.0;
      for (std::size_t element = 0; element < rows * lowest; ++element)
        fine(element, below);
      fine.first = above_first;
      fine.bins = above_bins;
      double above = 0.0;
      for (std::size_t element = 0; element < rows * above_bins; ++element)
        fine(element, above);
      sums[2 * index] = below;
      sums[2 * index + 1] = above;
    }
    if (absorber) {
      const CrystalAbsorberCrop back{.spectrum = rows_spectrum,
                                     .cells = cells,
                                     .collar = collar,
                                     .first = first,
                                     .count = count,
                                     .lowest = live.first,
                                     .collared = collared};
      for (std::size_t branch = 0; branch < components; ++branch)
        for (std::size_t offset = 0; offset < live.count; ++offset)
          for (std::size_t node = 0; node < count; ++node)
            back(branch * count + node, offset);
      return;
    }
    for (std::size_t component = 0; component < components; ++component)
      for (std::size_t offset = 0; offset < written.count; ++offset) {
        const std::size_t omega = written.first + offset;
        Complex* target = &cells(component, omega, first);
        const std::size_t fine = crop(omega);
        for (std::size_t node = 0; node < count; ++node)
          general::stream_store(target[node],
                                rows_spectrum(component * count + node, fine));
      }
    general::stream_fence();
  }
};

// The blocks, scheduled dynamically: each thread's member of the league takes the next
// block from a shared counter until none is left, so that a thread slowed by its
// neighbours takes fewer blocks (with few blocks a thread, a static share leaves the
// fast ones idle). A member's rank names its buffers; no two members run at once on
// one rank.
struct NodeBlockLoop {
  NodeBlock body;
  Kokkos::View<std::size_t, Layout, MemorySpace> next;
  std::size_t blocks{};

  void operator()(const Kokkos::TeamPolicy<ExecutionSpace>::member_type& member) const {
    const auto slot = static_cast<std::size_t>(member.league_rank());
    for (std::size_t index = Kokkos::atomic_fetch_add(&next(), std::size_t{1});
         index < blocks; index = Kokkos::atomic_fetch_add(&next(), std::size_t{1}))
      body(slot, index);
  }
};
#endif
} // namespace

namespace {
std::mutex host_pass_mutex;
CrystalHostPass host_pass; // NOLINT(cppcoreguidelines-avoid-non-const-global-variables)
} // namespace

void set_crystal_host_pass(const CrystalHostPass& pass) {
  const std::scoped_lock lock(host_pass_mutex);
  host_pass = pass;
}

CrystalHostPass crystal_host_pass() {
  const std::scoped_lock lock(host_pass_mutex);
  return host_pass;
}

CrystalNodeBlocks crystal_node_blocks(const std::size_t nodes, const std::size_t n_to,
                                      const std::size_t chunk, const int threads,
                                      const std::size_t l2_bytes) {
  // Fewer nodes leave each transform a batch too short to pay for its call.
  constexpr std::size_t least = 4;
  const std::size_t width = threads < 1 ? 1 : static_cast<std::size_t>(threads);
  if (nodes == 0)
    return {};
  // The cache's block, at most a thread's share.
  std::size_t block = std::max(l2_bytes / 2 / crystal_node_bytes(n_to), least);
  block = std::min(block, (nodes + width - 1) / width);
  // Every thread a block where the nodes allow: the share's ceiling can leave fewer
  // blocks than threads (7 nodes on 6 threads in blocks of 2), its floor cannot.
  if ((nodes + block - 1) / block < width)
    block = nodes / width;
  // Every thread's block within the chunk, which bounds the nodes held at once.
  if (width * block > chunk)
    block = chunk / width;
  block = std::max<std::size_t>(block, 1);
  const std::size_t blocks = (nodes + block - 1) / block;
  const std::size_t buffers = std::min(width, blocks);
  // Fewer blocks than threads would idle the rest, where the chunked pass's threaded
  // transforms use every thread (a plane wave's one node; any nodes < threads).
  return {.fused = blocks >= width && buffers * block <= chunk,
          .block = block,
          .buffers = buffers};
}

CrystalNodeBlocks crystal_host_blocks(const std::size_t nodes, const std::size_t n_to,
                                      const std::size_t chunk) {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
  static_cast<void>(nodes);
  static_cast<void>(n_to);
  static_cast<void>(chunk);
  return {};
#else
  auto blocks =
      crystal_node_blocks(nodes, n_to, chunk, thread_policy().kernels, core_l2_bytes());
  if (!blocks.fused)
    return {};
  return blocks;
#endif
}

#if !defined(KOKKOS_ENABLE_CUDA) && !defined(KOKKOS_ENABLE_HIP)
// The host's node blocks: their space, each thread's rows (a block's three-component
// spectra and time rows, padded to 64 bytes so that every thread's rows have the first
// one's alignment), the mask's two sums a block, the shared block counter, and the
// one-thread plans over a full block's rows and a short last block's, for the node
// pass (three rows a node) and the absorbers' term (two).
struct CrystalSource::HostBlocks {
  ExecutionSpace space;
  std::size_t spectrum_stride{}, time_stride{};
  ComplexView spectrum;
  RealView time, sums;
  Kokkos::View<std::size_t, Layout, MemorySpace> next;
  RowPlan inverse, forward, tail_inverse, tail_forward;
  RowPlan absorber_inverse, absorber_forward, absorber_tail_inverse,
      absorber_tail_forward;

  // Zero each thread's rows from a member of a league of the blocks' own shape, so that
  // the rows are first touched by the pool's threads rather than all by one. Which
  // thread takes which league member is not guaranteed equal between launches, so a
  // slot's rows are placed near the thread that runs on them only where the runtime
  // maps members to threads the same way each time (OpenMP's static schedule
  // usually does).
  void zero(const std::size_t buffers) const {
    const auto rows_spectrum = spectrum;
    const auto rows_time = time;
    const auto complex_stride = spectrum_stride;
    const auto real_stride = time_stride;
    launch::parallel_for(
        "solprop_native.crystal.block_zero",
        Kokkos::TeamPolicy<ExecutionSpace>(space, static_cast<int>(buffers), 1),
        KOKKOS_LAMBDA(const Kokkos::TeamPolicy<ExecutionSpace>::member_type& member) {
          const auto slot = static_cast<std::size_t>(member.league_rank());
          for (std::size_t at = 0; at < complex_stride; ++at)
            rows_spectrum(slot * complex_stride + at) = Complex{};
          for (std::size_t at = 0; at < real_stride; ++at)
            rows_time(slot * real_stride + at) = 0.0;
        });
  }
};
#endif

CrystalBins crystal_live_bins(const std::vector<unsigned char>& admitted,
                              const std::size_t n_omega) {
  std::size_t lowest = n_omega;
  std::size_t highest = 0;
  for (std::size_t index = 0; index < admitted.size(); ++index) {
    if (admitted[index] == 0U)
      continue;
    const auto bin = index % n_omega;
    lowest = std::min(lowest, bin);
    highest = std::max(highest, bin);
  }
  if (lowest == n_omega)
    return {.first = 0, .count = n_omega};
  return {.first = lowest, .count = highest - lowest + 1};
}

void require_crystal_source(const Problem& problem) {
  const auto& crystal = problem.crystal;
  if (!crystal.enabled)
    refuse("the crystal source needs the crystal group enabled");
  if (problem.dims.family != FieldFamily::field_real)
    refuse("the crystal source runs a field grid (field_real), got the family ",
           family_name(problem.dims.family));
  const auto n_x = problem.spatial.n_x;
  const auto n_y = problem.spatial.n_y;
  if (n_x == 0 || n_y == 0)
    refuse("the crystal source needs a transverse grid, got n_x = ", n_x,
           " and n_y = ", n_y);
  const auto nodes = checked_product(n_x, n_y, "crystal nodes");
  if (problem.dims.n_modes != nodes || problem.dims.n_nodes != nodes)
    refuse("the crystal source needs n_modes = n_nodes = n_x n_y = ", nodes,
           ", got n_modes = ", problem.dims.n_modes,
           " and n_nodes = ", problem.dims.n_nodes);
  if (problem.dims.node_chunk == 0 || problem.dims.node_chunk > nodes)
    refuse("the crystal source's node_chunk must lie in [1, ", nodes, "], got ",
           problem.dims.node_chunk);
  // The lowered node blocks: none, or blocks of at most every node, as many held as
  // there are blocks at most, together within the chunk.
  const auto block = crystal.host_block;
  const auto buffers = crystal.host_buffers;
  if ((block == 0) != (buffers == 0) ||
      (block != 0 && (block > nodes || buffers > (nodes + block - 1) / block ||
                      block * buffers > problem.dims.node_chunk)))
    refuse("the crystal source's host_block and host_buffers must both be 0, or a "
           "block of at most n_nodes = ",
           nodes,
           " nodes and at most as many buffers as blocks, together at most "
           "node_chunk = ",
           problem.dims.node_chunk, ", got host_block = ", block,
           " and host_buffers = ", buffers);
  const auto n_t = problem.dims.n_t;
  const auto n_to = problem.dims.n_to;
  const auto n_omega = problem.dims.n_omega;
  if (n_t == 0 || n_to < n_t || n_omega == 0 || n_omega > n_to / 2 + 1)
    refuse("the crystal source needs 0 < n_t <= n_to and 0 < n_omega <= n_to / 2 + 1, "
           "got n_t = ",
           n_t, ", n_to = ", n_to, " and n_omega = ", n_omega);
  if (n_to % 2 != 0)
    refuse("the crystal source needs an even n_to, got n_to = ", n_to);
  const auto& absorber = problem.absorber;
  // The split step: its pack fills the whole coarse spectrum from the stored bins, the
  // constructor reads its rate, and its rows are checked from the extents alone.
  if (absorber.split_step) {
    if (n_t % 2 != 0 || n_omega != n_t / 2 + 1)
      refuse(
          "the crystal source's split step needs an even n_t and n_omega = n_t / 2 + "
          "1, got n_t = ",
          n_t, " and n_omega = ", n_omega);
    if (absorber.coarse.size() != n_t || !finite(absorber.coarse))
      refuse("the crystal source's split step needs an absorber.coarse of n_t = ", n_t,
             " finite values, got ", absorber.coarse.size());
    const auto split_rows = checked_product(problem.dims.node_chunk, crystal_branches,
                                            "crystal split rows");
    require_allocation(checked_product(split_rows, n_omega, "crystal split rows"),
                       sizeof(Complex), "crystal split rows");
    require_allocation(checked_product(split_rows, n_t, "crystal split rows"),
                       sizeof(double), "crystal split rows");
  }
  // The scratch, padded per component, checked from the extents alone, before the
  // tables' sizes are read: behind the field map's check it could never fire, since a
  // field map of 6 n_nodes n_omega doubles that a vector can hold leaves the scratch's
  // 48 (n_nodes n_omega + 4) bytes inside a size_t.
  const auto volume = checked_product(nodes, n_omega, "crystal scratch");
  const auto padded =
      checked_sum(volume, crystal_component_alignment, "crystal scratch");
  require_allocation(checked_product(padded, crystal_components, "crystal scratch"),
                     sizeof(Complex), "crystal scratch");
  // The absorber volumes: the scratch's rule, two volumes more.
  if (absorber.in_stage || absorber.split_step)
    require_allocation(checked_product(padded, crystal_components + crystal_branches,
                                       "crystal absorber volumes"),
                       sizeof(Complex), "crystal absorber volumes");
  // A field grid's coarse bins are the leading bins of the fine one-sided spectrum
  // (solprop `fourier.crop_index`): the only crop the pass is built and tested for.
  const auto& crop = problem.grid.crop_index;
  if (crop.size() != n_omega)
    refuse("the crystal source's crop_index has ", crop.size(), " bins, expected ",
           n_omega);
  for (std::size_t omega = 0; omega < n_omega; ++omega)
    if (crop[omega] != omega)
      refuse("the crystal source's crop_index must be a field grid's, the leading "
             "bins of the fine spectrum, got ",
             crop[omega], " at bin ", omega);
  if (problem.grid.time_window.size() != n_to || !finite(problem.grid.time_window))
    refuse("the crystal source's time_window must hold n_to = ", n_to,
           " finite values, got ", problem.grid.time_window.size());
  const auto maps =
      checked_product(checked_product(nodes, crystal_components * crystal_branches,
                                      "crystal field map"),
                      n_omega, "crystal field map");
  if (crystal.field_map.size() != maps || !finite(crystal.field_map))
    refuse("the crystal field_map must hold (n_modes, 3, 2, n_omega) = ", maps,
           " finite values, got ", crystal.field_map.size());
  // The sample mask, from which the live bins are derived: empty (every bin live) or
  // one byte a (column, bin). The pass skips the bins no column admits, sound only
  // where the field map is exactly zero, as solprop's tables hold it off the mask.
  const auto& admitted = crystal.admitted;
  if (!admitted.empty() && admitted.size() != nodes * n_omega)
    refuse("the crystal source's admitted must be empty or hold (n_modes, n_omega) = ",
           nodes * n_omega, " values, got ", admitted.size());
  if (const auto live = crystal_live_bins(admitted, n_omega); live.count != n_omega)
    for (std::size_t row = 0; row < maps / n_omega; ++row)
      for (std::size_t bin = 0; bin < n_omega; ++bin)
        if ((bin < live.first || bin >= live.first + live.count) &&
            crystal.field_map[row * n_omega + bin] != 0.0)
          refuse("the crystal field_map must be exactly zero at a bin no column "
                 "admits, got field_map[",
                 row * n_omega + bin, "] = ", crystal.field_map[row * n_omega + bin],
                 " at bin ", bin);
  if (crystal.d_lab.size() != crystal_components * crystal_voigt ||
      !finite(crystal.d_lab))
    refuse("the crystal d_lab must hold (3, 6) = 18 finite values, got ",
           crystal.d_lab.size());
  if (!std::isfinite(crystal.epsilon0) || crystal.epsilon0 <= 0.0)
    refuse("the crystal epsilon0 must be finite and positive, got ", crystal.epsilon0);
  if (!std::isfinite(crystal.chi3))
    refuse("the crystal chi3 must be finite, got ", crystal.chi3);
  // The in-stage absorbers' rates, read into field factors at construction.
  if (!crystal.node_rate.empty() &&
      (crystal.node_rate.size() != nodes || !finite(crystal.node_rate)))
    refuse("the crystal source's node_rate must be empty or hold n_nodes = ", nodes,
           " finite values, got ", crystal.node_rate.size());
  const bool collared = std::ranges::any_of(
      crystal.node_rate, [](const double rate) { return rate != 0.0; });
  if (crystal.temporal_in_stage &&
      (absorber.fine.size() != n_to || !finite(absorber.fine)))
    refuse("the crystal source's in-stage temporal absorber needs an absorber.fine of "
           "n_to = ",
           n_to, " finite values, got ", absorber.fine.size());
  if ((crystal.temporal_in_stage || collared) && !absorber.in_stage)
    refuse("the crystal source's in-stage absorber term needs absorber.in_stage: "
           "crystal.temporal_in_stage = ",
           crystal.temporal_in_stage ? "true" : "false",
           ", a non-zero crystal.node_rate: ", collared ? "yes" : "no");
  // The chunk's rows.
  const auto rows = checked_product(problem.dims.node_chunk, crystal_components,
                                    "crystal chunk rows");
  require_allocation(checked_product(rows, n_to, "crystal chunk"), sizeof(Complex),
                     "crystal chunk");
}

CrystalSource::CrystalSource(const Problem& problem, const CrystalHostPass pass)
    : n_omega_(problem.dims.n_omega), n_t_(problem.dims.n_t), n_to_(problem.dims.n_to),
      n_x_(problem.spatial.n_x), n_y_(problem.spatial.n_y),
      nodes_(problem.dims.n_nodes), chunk_(problem.dims.node_chunk),
      kernel_pool_(CpuPool::kernels, problem.cpu_execution),
      fft_pool_(CpuPool::fft, problem.cpu_execution) {
  require_crystal_source(problem);
  require_cpu_execution(problem.cpu_execution);
  plane_ = n_x_ * n_y_;
  const auto volume = n_omega_ * plane_;
  stride_ = (volume + crystal_component_alignment - 1) / crystal_component_alignment *
            crystal_component_alignment;
  inverse_area_ = 1.0 / static_cast<double>(plane_);
  live_ = crystal_live_bins(problem.crystal.admitted, n_omega_);
  every_bin_live_ = live_.count == n_omega_;
  pack_scale_ = 1.0 / static_cast<double>(n_t_);
  // The active band for the mask's sums: one interval of bins, as a field grid's
  // `TimeGrid.active_mask` is (an open interval of increasing omega); anything else is
  // left for `mask_sums` to refuse, since no stage reads it.
  if (const auto& active = problem.grid.active_mask; active.size() == n_omega_) {
    std::size_t count = 0;
    for (std::size_t bin = 0; bin < n_omega_; ++bin) {
      if (active[bin] == 0U)
        continue;
      if (count == 0)
        lowest_ = bin;
      highest_ = bin;
      ++count;
    }
    band_ = count != 0 && count == highest_ - lowest_ + 1;
  }
  // The node weight of the mask's sums below and above the band is derived from the
  // column weights (`n_columns` times one of them): checked uniform here, where the
  // problem's host copy is read, and refused by `mask_sums` otherwise.
  if (const auto& weights = problem.crystal.column_weight; !weights.empty())
    uneven_columns_ = std::ranges::any_of(
        weights, [&](const double weight) { return weight != weights.front(); });
  const auto& crystal = problem.crystal;
  absorbing_ = problem.absorber.in_stage || problem.absorber.split_step;
  split_ = problem.absorber.split_step;
  temporal_ = crystal.temporal_in_stage;
  collar_ = std::ranges::any_of(crystal.node_rate,
                                [](const double rate) { return rate != 0.0; });
  // Skipped at zero, as the reference skips it, so that a problem without the term
  // runs no Kerr kernel and keeps its bits.
  cubic_ = crystal.chi3 != 0.0;
  for (std::size_t index = 0; index < crystal_components * crystal_voigt; ++index)
    quadratic_.d[index] = crystal.d_lab[index];
  quadratic_.factor = 2.0 * crystal.epsilon0;
  cubic_term_.factor = crystal.epsilon0 * crystal.chi3;
  const auto rows = chunk_ * crystal_components;
  const auto tail = nodes_ % chunk_;
  kernels_ = kernel_pool_.get(CpuOperation::stage, crystal_components * volume);
  response_ = kernel_pool_.get(CpuOperation::response, rows * n_to_, n_to_);
  tail_response_ = kernel_pool_.get(CpuOperation::response,
                                    tail * crystal_components * n_to_, n_to_);
  scratch_ =
      ComplexView("solprop_native.crystal.scratch", crystal_components * stride_);
  for (std::size_t component = 0; component < crystal_components; ++component) {
    components_[component] =
        ComplexView3(scratch_.data() + component * stride_, n_omega_, n_y_, n_x_);
    live_components_[component] =
        ComplexView3(scratch_.data() + component * stride_ + live_.first * plane_,
                     live_.count, n_y_, n_x_);
  }
  field_map_ = RealView("solprop_native.crystal.field_map", crystal.field_map.size());
  time_window_ = RealView("solprop_native.crystal.time_window", n_to_);
  crop_ = IndexView("solprop_native.crystal.crop_index", n_omega_);
  const auto gaps = fine_gaps(problem);
  gaps_ = IndexView("solprop_native.crystal.fine_gaps", gaps.size());
  upload_unmirrored(kernels_, field_map_, crystal.field_map);
  upload(kernels_, time_window_, problem.grid.time_window);
  upload(kernels_, crop_, problem.grid.crop_index);
  upload(kernels_, gaps_, gaps);
  // The absorbers' volumes and factors, copied now: the problem's vectors may be freed
  // once the owner has uploaded them. Each factor is `-0.5 * rate`, as the reference
  // forms it: the rates are power rates and the state holds amplitudes.
  if (absorbing_) {
    absorber_ =
        ComplexView("solprop_native.crystal.absorber", crystal_branches * stride_);
    for (std::size_t branch = 0; branch < crystal_branches; ++branch) {
      absorber_volumes_[branch] =
          ComplexView3(absorber_.data() + branch * stride_, n_omega_, n_y_, n_x_);
      live_absorber_volumes_[branch] =
          ComplexView3(absorber_.data() + branch * stride_ + live_.first * plane_,
                       live_.count, n_y_, n_x_);
    }
  }
  if (temporal_) {
    const auto two_rows = chunk_ * crystal_branches;
    absorber_response_ =
        kernel_pool_.get(CpuOperation::response, two_rows * n_to_, n_to_);
    absorber_tail_response_ = kernel_pool_.get(CpuOperation::response,
                                               tail * crystal_branches * n_to_, n_to_);
    std::vector<double> factor(problem.absorber.fine.size());
    std::ranges::transform(problem.absorber.fine, factor.begin(),
                           [](const double rate) { return -0.5 * rate; });
    temporal_factor_ = RealView("solprop_native.crystal.temporal_factor", n_to_);
    upload(kernels_, temporal_factor_, factor);
  }
  if (collar_) {
    std::vector<double> factor(crystal.node_rate.size());
    std::ranges::transform(crystal.node_rate, factor.begin(),
                           [](const double rate) { return -0.5 * rate; });
    collar_factor_ = RealView("solprop_native.crystal.collar_factor", nodes_);
    upload(kernels_, collar_factor_, factor);
  }
  // The split's own rate, factor and rows: the factor is formed from each step's dz.
  if (split_) {
    const auto two_rows = chunk_ * crystal_branches;
    split_response_ = kernel_pool_.get(CpuOperation::response, two_rows * n_t_, n_t_);
    split_tail_response_ =
        kernel_pool_.get(CpuOperation::response, tail * crystal_branches * n_t_, n_t_);
    split_rate_ = RealView("solprop_native.crystal.split_rate", n_t_);
    split_factor_ = RealView("solprop_native.crystal.split_factor", n_t_);
    split_spectrum_ =
        ComplexView2("solprop_native.crystal.split_spectrum", two_rows, n_t_ / 2 + 1);
    split_time_ = RealView2("solprop_native.crystal.split_time", two_rows, n_t_);
    upload(kernels_, split_rate_, problem.absorber.coarse);
  }
#if !defined(KOKKOS_ENABLE_CUDA) && !defined(KOKKOS_ENABLE_HIP)
  choose_blocks(pass, problem.crystal);
#else
  static_cast<void>(pass);
#endif
  // Last, so that every other instance keeps the width it had without them. The
  // chunked pass's rows; under node blocks each thread holds its own instead.
  if (!blocks_info_.fused) {
    spectrum_ =
        ComplexView2("solprop_native.crystal.node_spectrum", rows, n_to_ / 2 + 1);
    time_ = RealView2("solprop_native.crystal.node_time", rows, n_to_);
  }
  kernels_.fence("solprop_native crystal upload");
}

CrystalSource::~CrystalSource() { kernels_.fence(); }

#if !defined(KOKKOS_ENABLE_CUDA) && !defined(KOKKOS_ENABLE_HIP)
// The host's pass and, under node blocks, their buffers. By default the lowered
// blocks (`Problem::Crystal::host_block`, `host_buffers`, `crystal_host_blocks`), never
// decided again here, so that the driver's memory check counts what the pass holds;
// a test hook (`CrystalHostPass`) other than the default decides by the rule instead.
// The blocks run on the response class's instance at the whole pass's samples, asked
// for after every other instance and only for node blocks: an instance narrower than
// the buffers leaves the shared counter to spread the blocks over fewer threads, a
// wider one idles its surplus.
void CrystalSource::choose_blocks(const CrystalHostPass& pass,
                                  const Problem::Crystal& lowered) {
  using Mode = CrystalHostPass::Mode;
  if (pass.mode == Mode::chunked)
    return;
  const bool hooked = pass.mode != Mode::automatic || pass.block != 0 ||
                      pass.l2_bytes != 0 || pass.threads != 0;
  CrystalNodeBlocks blocks{};
  if (!hooked) {
    if (lowered.host_block == 0)
      return;
    blocks = {
        .fused = true, .block = lowered.host_block, .buffers = lowered.host_buffers};
  } else {
    const int threads = pass.threads > 0 ? pass.threads : thread_policy().kernels;
    blocks = crystal_node_blocks(nodes_, n_to_, chunk_, threads,
                                 pass.l2_bytes != 0 ? pass.l2_bytes : core_l2_bytes());
    if (pass.block != 0) {
      blocks.block = std::min(pass.block, nodes_);
      blocks.buffers = std::min(static_cast<std::size_t>(threads),
                                (nodes_ + blocks.block - 1) / blocks.block);
      blocks.fused = blocks.buffers * blocks.block <= chunk_;
    }
    if (pass.mode == Mode::fused)
      blocks.fused = true;
    if (!blocks.fused)
      return;
  }
  const ExecutionSpace space =
      pass.threads > 0 ? execution_instance(pass.threads)
                       : kernel_pool_.get(CpuOperation::response,
                                          crystal_components * nodes_ * n_to_, n_to_);
  blocks_info_ = blocks;
  blocks_ = std::make_unique<HostBlocks>();
  auto& held = *blocks_;
  held.space = space;
  // 64 bytes: four complex values, eight reals.
  const auto bins = n_to_ / 2 + 1;
  held.spectrum_stride = (crystal_components * blocks.block * bins + 3) / 4 * 4;
  held.time_stride = (crystal_components * blocks.block * n_to_ + 7) / 8 * 8;
  held.spectrum =
      ComplexView(Kokkos::view_alloc("solprop_native.crystal.block_spectrum",
                                     Kokkos::WithoutInitializing),
                  blocks.buffers * held.spectrum_stride);
  held.time = RealView(Kokkos::view_alloc("solprop_native.crystal.block_time",
                                          Kokkos::WithoutInitializing),
                       blocks.buffers * held.time_stride);
  held.sums = RealView("solprop_native.crystal.block_sums",
                       2 * ((nodes_ + blocks.block - 1) / blocks.block));
  held.next = Kokkos::View<std::size_t, Layout, MemorySpace>(
      "solprop_native.crystal.block_next");
  held.zero(blocks.buffers);
}

void CrystalSource::plan_blocks() {
  auto& held = *blocks_;
  const auto block = blocks_info_.block;
  const auto tail = nodes_ % block;
  Complex* spectrum = held.spectrum.data();
  double* time = held.time.data();
  // Every thread's rows must have the first one's alignment for its plans to run there.
  for (std::size_t slot = 1; slot < blocks_info_.buffers; ++slot)
    if (fftw_alignment_of(
            reinterpret_cast<double*>(spectrum + slot * held.spectrum_stride)) !=
            fftw_alignment_of(reinterpret_cast<double*>(spectrum)) ||
        fftw_alignment_of(time + slot * held.time_stride) != fftw_alignment_of(time))
      throw std::logic_error(
          "the crystal source's block buffers are not equally aligned");
  const auto rows = [](const std::size_t nodes, const std::size_t per_node) {
    return nodes * per_node;
  };
  held.inverse =
      block_plan(true, n_to_, rows(block, crystal_components), spectrum, time);
  held.forward =
      block_plan(false, n_to_, rows(block, crystal_components), spectrum, time);
  if (tail != 0) {
    held.tail_inverse =
        block_plan(true, n_to_, rows(tail, crystal_components), spectrum, time);
    held.tail_forward =
        block_plan(false, n_to_, rows(tail, crystal_components), spectrum, time);
  }
  if (temporal_) {
    held.absorber_inverse =
        block_plan(true, n_to_, rows(block, crystal_branches), spectrum, time);
    held.absorber_forward =
        block_plan(false, n_to_, rows(block, crystal_branches), spectrum, time);
    if (tail != 0) {
      held.absorber_tail_inverse =
          block_plan(true, n_to_, rows(tail, crystal_branches), spectrum, time);
      held.absorber_tail_forward =
          block_plan(false, n_to_, rows(tail, crystal_branches), spectrum, time);
    }
  }
  // Planning overwrote the first thread's rows.
  held.zero(blocks_info_.buffers);
}

void CrystalSource::run_blocks(const BlockWork work, const bool collared,
                               const ConstRealView& column_weight, double* below,
                               double* above) {
  auto& held = *blocks_;
  const bool absorber = work == BlockWork::absorber;
  NodeBlock body{
      .cells = absorber ? absorber_cells() : cells(),
      .spectrum = held.spectrum.data(),
      .time = held.time.data(),
      .spectrum_stride = held.spectrum_stride,
      .time_stride = held.time_stride,
      .nodes = nodes_,
      .block = blocks_info_.block,
      .n_to = n_to_,
      .inverse = (absorber ? held.absorber_inverse : held.inverse).get(),
      .forward = (absorber ? held.absorber_forward : held.forward).get(),
      .tail_inverse = (absorber ? held.absorber_tail_inverse : held.tail_inverse).get(),
      .tail_forward = (absorber ? held.absorber_tail_forward : held.tail_forward).get(),
      .kind = absorber                  ? BlockKind::absorber
              : work == BlockWork::mask ? BlockKind::mask
                                        : BlockKind::evaluate,
      .live = live_,
      // The mask's on and off sums read the whole band, dead planes in it
      // included: every bin, as the chunked `mask_sums` crops.
      .written =
          work == BlockWork::mask ? CrystalBins{.first = 0, .count = n_omega_} : live_,
      .scale = absorber ? 1.0 / static_cast<double>(n_to_) : pack_scale_,
      .crop = crop_,
      .gaps = gaps_,
      .window = time_window_,
      .quadratic = quadratic_,
      .cubic = cubic_term_,
      .cubic_term = cubic_,
      .factor = temporal_factor_,
      .collar = collar_factor_,
      .collared = collared,
      .column_weight = column_weight,
      .lowest = lowest_,
      .above_first = highest_ + 1,
      .above_bins = n_to_ / 2 - highest_,
      .nyquist = n_to_ / 2,
      .columns = static_cast<double>(plane_),
      .sums = held.sums.data()};
  const auto blocks = (nodes_ + blocks_info_.block - 1) / blocks_info_.block;
  Kokkos::deep_copy(held.space, held.next, std::size_t{0});
  const char* label = "solprop_native.crystal.node_blocks";
  if (absorber)
    label = "solprop_native.crystal.absorber_blocks";
  else if (work == BlockWork::mask)
    label = "solprop_native.crystal.mask_blocks";
  else if (cubic_)
    label = "solprop_native.crystal.node_blocks_cubic";
  launch::parallel_for(
      label,
      Kokkos::TeamPolicy<ExecutionSpace>(held.space,
                                         static_cast<int>(blocks_info_.buffers), 1),
      NodeBlockLoop{.body = body, .next = held.next, .blocks = blocks});
  if (work != BlockWork::mask)
    return;
  held.space.fence("solprop_native crystal mask blocks");
  // Every block's sums, added in block order: the same total whichever thread ran
  // which block.
  for (std::size_t index = 0; index < blocks; ++index) {
    *below += held.sums(2 * index);
    *above += held.sums(2 * index + 1);
  }
}
#endif

void CrystalSource::plan() {
#if !defined(KOKKOS_ENABLE_CUDA) && !defined(KOKKOS_ENABLE_HIP)
  if (blocks_)
    plan_blocks();
  else
#endif
    plan_chunks();
  plan_shared();
}

// The chunked pass's temporal pairs, over its node rows, for a full chunk and a short
// last one.
void CrystalSource::plan_chunks() {
  constexpr int axis = -1;
  transforms_ = fft_pool_.get(CpuOperation::fft, time_.size(), n_to_);
#if !defined(KOKKOS_ENABLE_CUDA) && !defined(KOKKOS_ENABLE_HIP)
  seed_row_fft_wisdom(transforms_, spectrum_, time_, KokkosFFT::Direction::backward);
  seed_row_fft_wisdom(transforms_, time_, spectrum_, KokkosFFT::Direction::forward);
#endif
  inverse_ = std::make_unique<InversePlan>(transforms_, spectrum_, time_,
                                           KokkosFFT::Direction::backward, axis);
  forward_ = std::make_unique<ForwardPlan>(transforms_, time_, spectrum_,
                                           KokkosFFT::Direction::forward, axis);
  // A short last chunk transforms its leading rows only: rows past it would hold the
  // previous chunk's values.
  if (const auto tail = nodes_ % chunk_; tail != 0) {
    const auto rows = std::make_pair(std::size_t{0}, tail * crystal_components);
    tail_spectrum_ = Kokkos::subview(spectrum_, rows, Kokkos::ALL());
    tail_time_ = Kokkos::subview(time_, rows, Kokkos::ALL());
    tail_transforms_ = fft_pool_.get(CpuOperation::fft, tail_time_.size(), n_to_);
#if !defined(KOKKOS_ENABLE_CUDA) && !defined(KOKKOS_ENABLE_HIP)
    seed_row_fft_wisdom(tail_transforms_, tail_spectrum_, tail_time_,
                        KokkosFFT::Direction::backward);
    seed_row_fft_wisdom(tail_transforms_, tail_time_, tail_spectrum_,
                        KokkosFFT::Direction::forward);
#endif
    tail_inverse_ =
        std::make_unique<InversePlan>(tail_transforms_, tail_spectrum_, tail_time_,
                                      KokkosFFT::Direction::backward, axis);
    tail_forward_ =
        std::make_unique<ForwardPlan>(tail_transforms_, tail_time_, tail_spectrum_,
                                      KokkosFFT::Direction::forward, axis);
  }
}

// The transverse pair, the chunked absorber term's pair (none under node blocks, which
// planned their own), the split's pair, and the clearing of what planning overwrote.
void CrystalSource::plan_shared() {
  // One plan pair over one component's live planes, run on each of the three in turn
  // (and on the absorber volumes' live planes, at the same offset modulo the
  // alignment); with a dead plane, a forward plan over every plane as well. The space
  // is sized by the whole volume, as with no dead plane, so that a problem's threads
  // do not change with its mask.
  if (nodes_ > 1) {
    const auto& volume = live_components_[0];
    transverse_space_ = fft_pool_.get(CpuOperation::fft, components_[0].size(), plane_);
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
    constexpr std::size_t axes = 2;
#else
    const auto seed = [&](const ComplexView3& planes, const int sign) {
      seed_fftw_wisdom(transverse_space_, planes.data(), planes.data(),
                       {static_cast<int>(n_y_), static_cast<int>(n_x_)},
                       static_cast<int>(planes.extent(0)), static_cast<int>(plane_),
                       static_cast<int>(plane_), sign);
    };
    seed(volume, FFTW_FORWARD);
    seed(volume, FFTW_BACKWARD);
    if (!every_bin_live_)
      seed(components_[0], FFTW_FORWARD);
    const KokkosFFT::axis_type<2> axes{-2, -1};
#endif
    transverse_forward_ = std::make_unique<TransversePlan>(
        transverse_space_, volume, volume, KokkosFFT::Direction::forward, axes);
    transverse_inverse_ = std::make_unique<TransversePlan>(
        transverse_space_, volume, volume, KokkosFFT::Direction::backward, axes);
    if (!every_bin_live_)
      transverse_forward_all_ = std::make_unique<TransversePlan>(
          transverse_space_, components_[0], components_[0],
          KokkosFFT::Direction::forward, axes);
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
    // One work area for every transverse plan, sized for the largest: they run in
    // turn on one instance.
    std::size_t work = KokkosFFT::compute_required_workspace_size<Complex>(
        *transverse_forward_, *transverse_inverse_);
    if (transverse_forward_all_)
      work = std::max(work, KokkosFFT::compute_required_workspace_size<Complex>(
                                *transverse_forward_all_));
    if (work != 0) {
      transform_work_ =
          ComplexView(Kokkos::view_alloc("solprop_native.crystal.transform_work",
                                         Kokkos::WithoutInitializing),
                      work);
      transverse_forward_->set_work_area(transform_work_);
      transverse_inverse_->set_work_area(transform_work_);
      if (transverse_forward_all_)
        transverse_forward_all_->set_work_area(transform_work_);
    }
#endif
  }
  // The absorber term's temporal pair over the leading two-branch rows of the node
  // buffers, for a full chunk and the short last one; planned last, so that the node
  // pass's plans and spaces are those of a problem without it.
  if (temporal_ && !blocks_info_.fused) {
    plan_absorber_rows(chunk_ * crystal_branches, absorber_transforms_,
                       absorber_spectrum_, absorber_time_, absorber_inverse_,
                       absorber_forward_);
    if (const auto tail = nodes_ % chunk_; tail != 0)
      plan_absorber_rows(tail * crystal_branches, absorber_tail_transforms_,
                         absorber_tail_spectrum_, absorber_tail_time_,
                         absorber_tail_inverse_, absorber_tail_forward_);
  }
  // The split's temporal pair over its own rows, for a full chunk and the short last
  // one; planned after every other, so that their plans and spaces are unchanged.
  if (split_) {
    plan_split_rows(split_transforms_, split_spectrum_, split_time_, split_inverse_,
                    split_forward_);
    if (const auto tail = nodes_ % chunk_; tail != 0) {
      const auto leading = std::make_pair(std::size_t{0}, tail * crystal_branches);
      split_tail_spectrum_ = Kokkos::subview(split_spectrum_, leading, Kokkos::ALL());
      split_tail_time_ = Kokkos::subview(split_time_, leading, Kokkos::ALL());
      plan_split_rows(split_tail_transforms_, split_tail_spectrum_, split_tail_time_,
                      split_tail_inverse_, split_tail_forward_);
    }
    graph::deep_copy(kernels_, split_spectrum_, Complex{});
    graph::deep_copy(kernels_, split_time_, 0.0);
  }
  // Planning may have overwritten the buffers it planned on.
  graph::deep_copy(kernels_, spectrum_, Complex{});
  graph::deep_copy(kernels_, time_, 0.0);
  graph::deep_copy(kernels_, scratch_, Complex{});
  kernels_.fence("solprop_native crystal plan");
  planned_ = true;
}

void CrystalSource::plan_absorber_rows(const std::size_t rows, ExecutionSpace& space,
                                       ComplexView2& spectrum, RealView2& time,
                                       std::unique_ptr<InversePlan>& inverse,
                                       std::unique_ptr<ForwardPlan>& forward) {
  constexpr int axis = -1;
  const auto leading = std::make_pair(std::size_t{0}, rows);
  spectrum = Kokkos::subview(spectrum_, leading, Kokkos::ALL());
  time = Kokkos::subview(time_, leading, Kokkos::ALL());
  space = fft_pool_.get(CpuOperation::fft, time.size(), n_to_);
#if !defined(KOKKOS_ENABLE_CUDA) && !defined(KOKKOS_ENABLE_HIP)
  seed_row_fft_wisdom(space, spectrum, time, KokkosFFT::Direction::backward);
  seed_row_fft_wisdom(space, time, spectrum, KokkosFFT::Direction::forward);
#endif
  inverse = std::make_unique<InversePlan>(space, spectrum, time,
                                          KokkosFFT::Direction::backward, axis);
  forward = std::make_unique<ForwardPlan>(space, time, spectrum,
                                          KokkosFFT::Direction::forward, axis);
}

void CrystalSource::plan_split_rows(ExecutionSpace& space, const ComplexView2& spectrum,
                                    const RealView2& time,
                                    std::unique_ptr<InversePlan>& inverse,
                                    std::unique_ptr<ForwardPlan>& forward) {
  constexpr int axis = -1;
  space = fft_pool_.get(CpuOperation::fft, time.size(), n_t_);
#if !defined(KOKKOS_ENABLE_CUDA) && !defined(KOKKOS_ENABLE_HIP)
  seed_row_fft_wisdom(space, spectrum, time, KokkosFFT::Direction::backward);
  seed_row_fft_wisdom(space, time, spectrum, KokkosFFT::Direction::forward);
#endif
  inverse = std::make_unique<InversePlan>(space, spectrum, time,
                                          KokkosFFT::Direction::backward, axis);
  forward = std::make_unique<ForwardPlan>(space, time, spectrum,
                                          KokkosFFT::Direction::forward, axis);
}

CrystalSynthesis
CrystalSource::synthesis(const Kokkos::View<const Complex**, Layout, MemorySpace>& lab,
                         const double scale) const {
  return {.field_map = field_map_,
          .lab = lab,
          .cells = cells(),
          .n_omega = n_omega_,
          .scale = scale};
}

CrystalProjection CrystalSource::projection(const ComplexView2& out) const {
  return {.field_map = field_map_, .cells = cells(), .out = out, .n_omega = n_omega_};
}

void CrystalSource::synthesise(
    const Kokkos::View<const Complex**, Layout, MemorySpace>& lab) {
  if (lab.extent(0) != nodes_ * crystal_branches || lab.extent(1) != n_omega_)
    throw std::invalid_argument("the crystal synthesis reads (n_modes * 2, n_omega)");
  launch::parallel_for("solprop_native.crystal.synthesis",
                       Range2(kernels_, {0, 0}, {nodes_, n_omega_}),
                       synthesis(lab, inverse_area_));
}

void CrystalSource::project(const ComplexView2& out) {
  if (out.extent(0) != nodes_ * crystal_branches || out.extent(1) != n_omega_)
    throw std::invalid_argument("the crystal projection writes (n_modes * 2, n_omega)");
  launch::parallel_for("solprop_native.crystal.projection",
                       Range2(kernels_, {0, 0}, {nodes_, n_omega_}), projection(out));
}

void CrystalSource::evaluate() {
  if (!planned_)
    throw std::logic_error("the crystal source has not been planned");
  // The live planes alone, both ways: the finish reads admitted samples only.
  if (nodes_ > 1)
    for (const auto& volume : live_components_)
      transverse_planes(volume, KokkosFFT::Direction::backward, false);
#if !defined(KOKKOS_ENABLE_CUDA) && !defined(KOKKOS_ENABLE_HIP)
  if (blocks_)
    run_blocks(BlockWork::evaluate, false, {}, nullptr, nullptr);
  else
#endif
    for (std::size_t first = 0; first < nodes_; first += chunk_) {
      const auto count = std::min(chunk_, nodes_ - first);
      pack(first, count);
      to_time(count);
      contract(count);
      to_frequency(count);
      crop(first, count, live_);
    }
  if (nodes_ > 1)
    for (const auto& volume : live_components_)
      transverse_planes(volume, KokkosFFT::Direction::forward, false);
}

void CrystalSource::evaluate_absorber(const AbsorberChannel channel) {
  if (!planned_)
    throw std::logic_error("the crystal source has not been planned");
  if (!temporal_ && !collar_)
    throw std::logic_error(
        "the crystal source has no in-stage absorber: no collar and no in-stage "
        "temporal absorber");
  // The parts the channel forms, of those the problem holds: both for the stage.
  const bool collared = collar_ && channel != AbsorberChannel::temporal;
  const bool timed = temporal_ && channel != AbsorberChannel::node_collar;
  if (!collared && !timed)
    throw std::logic_error(channel == AbsorberChannel::node_collar
                               ? "the crystal source has no node collar: every "
                                 "crystal.node_rate entry is zero"
                               : "the crystal source has no in-stage temporal "
                                 "absorber: crystal.temporal_in_stage is false");
  if (nodes_ > 1)
    absorber_transverse(KokkosFFT::Direction::backward);
  if (timed) {
#if !defined(KOKKOS_ENABLE_CUDA) && !defined(KOKKOS_ENABLE_HIP)
    if (blocks_)
      run_blocks(BlockWork::absorber, collared, {}, nullptr, nullptr);
    else
#endif
      for (std::size_t first = 0; first < nodes_; first += chunk_)
        absorber_chunk(first, std::min(chunk_, nodes_ - first), collared);
  } else {
    // A rate of the node alone needs no temporal pair.
    cartesian_for("solprop_native.crystal.collar", kernels_,
                  crystal_branches * live_.count, plane_,
                  CrystalCollar{.cells = absorber_cells(),
                                .factor = collar_factor_,
                                .lowest = live_.first,
                                .bins = live_.count});
  }
  if (nodes_ > 1)
    absorber_transverse(KokkosFFT::Direction::forward);
}

void CrystalSource::absorber_transverse(const KokkosFFT::Direction direction,
                                        const bool all) {
  for (std::size_t branch = 0; branch < crystal_branches; ++branch)
    transverse_planes(all ? absorber_volumes_[branch] : live_absorber_volumes_[branch],
                      direction, all);
}

void CrystalSource::transverse_planes(const ComplexView3& volume,
                                      const KokkosFFT::Direction direction,
                                      const bool all) {
  const bool forward = direction == KokkosFFT::Direction::forward;
  if (all && !every_bin_live_) {
    if (!forward)
      throw std::logic_error("the crystal source plans no backward transverse "
                             "transform over every plane");
    graph::execute(*transverse_forward_all_, volume, volume,
                   KokkosFFT::Normalization::none);
    return;
  }
  graph::execute(forward ? *transverse_forward_ : *transverse_inverse_, volume, volume,
                 KokkosFFT::Normalization::none);
}

// One chunk of the temporal term: the pack at `1 / n_to` with the gaps zeroed (every
// bin of the chunk's rows written, so nothing of the node pass or an earlier chunk
// survives), the unnormalised pair around the rate, and the crop with the collar's
// part when `collared`. A short last chunk runs its own plans over its leading rows.
void CrystalSource::absorber_chunk(const std::size_t first, const std::size_t count,
                                   const bool collared) {
  const bool full = count == chunk_;
  const auto& spectrum = full ? absorber_spectrum_ : absorber_tail_spectrum_;
  const auto& time = full ? absorber_time_ : absorber_tail_time_;
  const auto rows = count * crystal_branches;
  const auto cells = absorber_cells();
  const CrystalAbsorberPack pack{.spectrum = spectrum,
                                 .cells = cells,
                                 .first = first,
                                 .count = count,
                                 .lowest = live_.first,
                                 .bins = live_.count,
                                 .scale = 1.0 / static_cast<double>(n_to_)};
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
  general::crossing_for<false, false, true>("solprop_native.crystal.absorber_pack",
                                            kernels_, rows, n_to_ / 2 + 1, pack);
#else
  // Every fine bin outside the live ones zeroed a row at a time, then the live bins
  // node-inner: the same functor, so the same values.
  const auto live = live_;
  cartesian_for(
      "solprop_native.crystal.absorber_zero", kernels_, rows,
      n_to_ / 2 + 1 - live.count,
      KOKKOS_LAMBDA(const std::size_t row, const std::size_t index) {
        pack(row, index < live.first ? index : index + live.count);
      });
  node_inner_for(
      "solprop_native.crystal.absorber_pack", kernels_, crystal_branches, live.count,
      count,
      KOKKOS_LAMBDA(const std::size_t branch, const std::size_t offset,
                    const std::size_t node) {
        pack(branch * count + node, live.first + offset);
      });
#endif
  graph::execute(full ? *absorber_inverse_ : *absorber_tail_inverse_, spectrum, time,
                 KokkosFFT::Normalization::none);
  cartesian_for("solprop_native.crystal.absorber_rate",
                full ? absorber_response_ : absorber_tail_response_, rows, n_to_,
                CrystalAbsorberRate{.time = time, .factor = temporal_factor_});
  graph::execute(full ? *absorber_forward_ : *absorber_tail_forward_, time, spectrum,
                 KokkosFFT::Normalization::none);
  const CrystalAbsorberCrop crop{.spectrum = spectrum,
                                 .cells = cells,
                                 .collar = collar_factor_,
                                 .first = first,
                                 .count = count,
                                 .lowest = live_.first,
                                 .collared = collared};
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
  general::crossing_for("solprop_native.crystal.absorber_crop", kernels_, rows,
                        live_.count, crop);
#else
  node_inner_for(
      "solprop_native.crystal.absorber_crop", kernels_, crystal_branches, live_.count,
      count,
      KOKKOS_LAMBDA(const std::size_t branch, const std::size_t offset,
                    const std::size_t node) { crop(branch * count + node, offset); });
#endif
}

void CrystalSource::apply_split(const double dz, const bool off_mask) {
  if (!planned_)
    throw std::logic_error("the crystal source has not been planned");
  if (!split_)
    throw std::logic_error(
        "the crystal source has no split step: absorber.split_step is false");
  // This step's factor, formed afresh: nothing of an earlier step's dz is kept.
  launch::parallel_for(
      "solprop_native.crystal.split_factor",
      Kokkos::RangePolicy<ExecutionSpace>(kernels_, 0, n_t_),
      CrystalSplitFactor{.rate = split_rate_, .factor = split_factor_, .dz = dz});
  // The input is zero off M, so the dead planes need no backward transform; the
  // pack reads every coarse bin (zeros there) as the factor spreads each into all.
  if (nodes_ > 1)
    absorber_transverse(KokkosFFT::Direction::backward);
  const auto bins = off_mask ? CrystalBins{.first = 0, .count = n_omega_} : live_;
  for (std::size_t first = 0; first < nodes_; first += chunk_)
    split_chunk(first, std::min(chunk_, nodes_ - first), bins);
  if (nodes_ > 1)
    absorber_transverse(KokkosFFT::Direction::forward, off_mask);
}

// One chunk of the split: the pack at `1 / n_t` (every coarse bin of the chunk's rows
// written), the unnormalised pair around the factor, and the copy back with no scale
// and no collar. A short last chunk runs its own plans over its leading rows.
void CrystalSource::split_chunk(const std::size_t first, const std::size_t count,
                                const CrystalBins bins) {
  const bool full = count == chunk_;
  const auto& spectrum = full ? split_spectrum_ : split_tail_spectrum_;
  const auto& time = full ? split_time_ : split_tail_time_;
  const auto rows = count * crystal_branches;
  const auto cells = absorber_cells();
  const CrystalSplitPack pack{.spectrum = spectrum,
                              .cells = cells,
                              .first = first,
                              .count = count,
                              .scale = 1.0 / static_cast<double>(n_t_)};
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
  general::crossing_for<false, false, true>("solprop_native.crystal.split_pack",
                                            kernels_, rows, n_omega_, pack);
#else
  node_inner_for(
      "solprop_native.crystal.split_pack", kernels_, crystal_branches, n_omega_, count,
      KOKKOS_LAMBDA(const std::size_t branch, const std::size_t bin,
                    const std::size_t node) { pack(branch * count + node, bin); });
#endif
  graph::execute(full ? *split_inverse_ : *split_tail_inverse_, spectrum, time,
                 KokkosFFT::Normalization::none);
  cartesian_for("solprop_native.crystal.split_apply",
                full ? split_response_ : split_tail_response_, rows, n_t_,
                CrystalSplitApply{.time = time, .factor = split_factor_});
  graph::execute(full ? *split_forward_ : *split_tail_forward_, time, spectrum,
                 KokkosFFT::Normalization::none);
  const CrystalAbsorberCrop crop{.spectrum = spectrum,
                                 .cells = cells,
                                 .collar = {},
                                 .first = first,
                                 .count = count,
                                 .lowest = bins.first,
                                 .collared = false};
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
  general::crossing_for("solprop_native.crystal.split_crop", kernels_, rows, bins.count,
                        crop);
#else
  node_inner_for(
      "solprop_native.crystal.split_crop", kernels_, crystal_branches, bins.count,
      count,
      KOKKOS_LAMBDA(const std::size_t branch, const std::size_t offset,
                    const std::size_t node) { crop(branch * count + node, offset); });
#endif
}

void CrystalSource::transverse(const KokkosFFT::Direction direction) {
  const bool all = direction == KokkosFFT::Direction::forward;
  for (std::size_t component = 0; component < crystal_components; ++component)
    transverse_planes(all ? components_[component] : live_components_[component],
                      direction, all);
}

// A volume of a component's shape outside the scratch (the real-space statistics'
// fourth volume), in place and unnormalised, on the plans the three components share:
// those were made on the first component's view, so the volume must have its extents
// and its alignment (FFTW executes a plan on other arrays of the same alignment only).
// The plane wave's one node takes no transform. Its instance is fenced before the
// return: a caller reads the volume on its own.
void CrystalSource::transverse(const ComplexView3& volume,
                               const KokkosFFT::Direction direction) {
  if (!planned_)
    throw std::logic_error("the crystal source has not been planned");
  if (volume.extent(0) != n_omega_ || volume.extent(1) != n_y_ ||
      volume.extent(2) != n_x_)
    refuse("the crystal source's transverse transform takes a volume (n_omega, n_y, "
           "n_x) = (",
           n_omega_, ", ", n_y_, ", ", n_x_, "), not (", volume.extent(0), ", ",
           volume.extent(1), ", ", volume.extent(2), ")");
  constexpr std::uintptr_t alignment = crystal_component_alignment_bytes;
  if (reinterpret_cast<std::uintptr_t>(volume.data()) % alignment !=
      reinterpret_cast<std::uintptr_t>(components_[0].data()) % alignment)
    refuse("the crystal source's transverse transform takes a volume aligned as its "
           "scratch's, to ",
           alignment, " bytes");
  if (nodes_ == 1)
    return;
  if (direction == KokkosFFT::Direction::forward)
    transverse_planes(volume, direction, true);
  else
    transverse_planes(
        ComplexView3(volume.data() + live_.first * plane_, live_.count, n_y_, n_x_),
        direction, false);
  transverse_space_.fence("solprop_native crystal transverse volume");
}

// The mask's fine sums over the chunked pass: each chunk's un-cropped spectra summed
// below and above the band, then cropped at every bin.
void CrystalSource::mask_chunks(const ConstRealView& column_weight, double& below,
                                double& above) {
  const auto nyquist = n_to_ / 2;
  const auto columns = static_cast<double>(plane_);
  const auto above_first = highest_ + 1;
  const auto above_bins = nyquist + 1 - above_first;
  for (std::size_t first = 0; first < nodes_; first += chunk_) {
    const auto count = std::min(chunk_, nodes_ - first);
    pack(first, count);
    to_time(count);
    contract(count);
    to_frequency(count);
    const auto rows = count * crystal_components;
    const CrystalMaskFine fine{.spectrum = spectrum_,
                               .column_weight = column_weight,
                               .first = 0,
                               .bins = lowest_,
                               .nyquist = nyquist,
                               .columns = columns};
    double chunk_below = 0.0;
    double chunk_above = 0.0;
    if (lowest_ != 0)
      launch::parallel_reduce("solprop_native.crystal.mask_fine",
                              WideRangePolicy(kernels_, 0, rows * lowest_), fine,
                              chunk_below);
    if (above_bins != 0) {
      auto upper = fine;
      upper.first = above_first;
      upper.bins = above_bins;
      launch::parallel_reduce("solprop_native.crystal.mask_fine",
                              WideRangePolicy(kernels_, 0, rows * above_bins), upper,
                              chunk_above);
    }
    below += chunk_below;
    above += chunk_above;
    // Every bin: the on and off sums read the whole band, dead planes in it included.
    crop(first, count, {.first = 0, .count = n_omega_});
  }
}

// The mask's class sums: `evaluate`'s steps on the synthesised scratch, the fine sums
// taken from each chunk's un-cropped one-sided spectrum before the crop (so content
// past the coarse grid's top, up to the fine Nyquist bin, is counted above the band),
// the in-band sums at the columns once the forward transverse transform has run. The
// node weight is the cell area (`n_columns w_c`) and the column weight `w_c`: with
// unnormalised transverse transforms both measure `n_to sum_nodes w_node sum_t P^2`
// (Parseval). The crop is the identity on a field grid (`require_crystal_source`), so
// coarse bin b is fine bin b: `g_b` is the fine weight of b. Each reduction is the
// device's order, not NumPy's: compared to the reference within a rounding bound.
std::array<double, 4> CrystalSource::mask_sums(const ConstMaskView& admitted,
                                               const ConstRealView& column_weight) {
  if (!planned_)
    throw std::logic_error("the crystal source has not been planned");
  if (!band_)
    refuse<BackendRefusal>(
        "the mask's class sums of the statistic `mask_shares` need the active band "
        "as one interval of bins: grid.active_mask is not one on this problem");
  if (uneven_columns_)
    refuse<BackendRefusal>(
        "the mask's class sums of the statistic `mask_shares` weigh each node by "
        "n_columns times the column weight, which needs uniform column weights: "
        "crystal.column_weight is not uniform on this problem");
  if (admitted.extent(0) != nodes_ * crystal_branches * n_omega_ ||
      column_weight.extent(0) != nodes_)
    throw std::invalid_argument("the mask's class sums read the sample mask (n_modes * "
                                "2, n_omega) and the column weights (n_modes)");
  const auto nyquist = n_to_ / 2;
  // The fine sums, below the band (`[0, lowest)`) and above it (`(highest, n_to / 2]`).
  double below = 0.0;
  double above = 0.0;
  if (nodes_ > 1)
    transverse(KokkosFFT::Direction::backward);
#if !defined(KOKKOS_ENABLE_CUDA) && !defined(KOKKOS_ENABLE_HIP)
  if (blocks_)
    run_blocks(BlockWork::mask, false, column_weight, &below, &above);
  else
#endif
    mask_chunks(column_weight, below, above);
  if (nodes_ > 1)
    transverse(KokkosFFT::Direction::forward);
  const auto band = highest_ - lowest_ + 1;
  const CrystalMaskColumns on_mask{.cells = cells(),
                                   .admitted = admitted,
                                   .column_weight = column_weight,
                                   .lowest = lowest_,
                                   .bins = band,
                                   .plane = plane_,
                                   .n_omega = n_omega_,
                                   .nyquist = nyquist,
                                   .on = true};
  auto off_mask = on_mask;
  off_mask.on = false;
  const auto samples = crystal_components * band * plane_;
  double on = 0.0;
  double off = 0.0;
  launch::parallel_reduce("solprop_native.crystal.mask_columns",
                          WideRangePolicy(kernels_, 0, samples), on_mask, on);
  launch::parallel_reduce("solprop_native.crystal.mask_columns",
                          WideRangePolicy(kernels_, 0, samples), off_mask, off);
  kernels_.fence("solprop_native crystal mask sums");
  return {below, above, off, on};
}

void CrystalSource::require_chunks() const {
  if (blocks_info_.fused)
    throw std::logic_error(
        "the crystal source runs node blocks on this host: the chunked "
        "pass's stages have no rows");
}

// The chunk's fine spectra from the scratch at its nodes: row `k * count + node` takes
// component k, each live crop bin times `1 / n_t`, the pad scale and the inverse
// transform's missing `1 / n_to` together. Every other fine bin is zeroed every chunk:
// the last chunk's forward transform wrote them. Those are the coarse bins below and
// above the live ones (whose input is zero: the same value the pack would write) and
// the fine bins outside the crop (`gaps_`), in one launch: index `i` of a row is coarse
// bin `i` below the live bins, `i + live.count` above them, and gap `i - dead` past
// both (`dead` the coarse bins outside the live ones; the crop is the identity,
// `require_crystal_source`).
void CrystalSource::pack(const std::size_t first, const std::size_t count) {
  require_chunks();
  const auto spectrum = spectrum_;
  const auto rows = count * crystal_components;
  const auto live = live_;
  const auto dead = n_omega_ - live.count;
  if (const auto zeros = dead + gaps_.extent(0); zeros != 0) {
    const auto gaps = gaps_;
    cartesian_for(
        "solprop_native.crystal.zero_fine_gaps", kernels_, rows, zeros,
        KOKKOS_LAMBDA(const std::size_t row, const std::size_t index) {
          std::size_t bin = index;
          if (index >= dead)
            bin = gaps(index - dead);
          else if (index >= live.first)
            bin = index + live.count;
          spectrum(row, bin) = Complex{};
        });
  }
  const auto cells = this->cells();
  const auto crop = crop_;
  const double scale = pack_scale_;
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
  general::tiled_crossing(
      "solprop_native.crystal.pack", kernels_, rows, live.count, true,
      KOKKOS_LAMBDA(const std::size_t row, const std::size_t offset) {
        return cells(row / count, live.first + offset, first + row % count);
      },
      KOKKOS_LAMBDA(const std::size_t row, const std::size_t offset,
                    const Complex value) {
        spectrum(row, crop(live.first + offset)) = scale * value;
      });
#else
  node_inner_for(
      "solprop_native.crystal.pack", kernels_, crystal_components, live.count, count,
      KOKKOS_LAMBDA(const std::size_t component, const std::size_t offset,
                    const std::size_t node) {
        const std::size_t omega = live.first + offset;
        spectrum(component * count + node, crop(omega)) =
            scale * cells(component, omega, first + node);
      });
#endif
}

void CrystalSource::to_time(const std::size_t count) {
  require_chunks();
  if (count == chunk_)
    graph::execute(*inverse_, spectrum_, time_, KokkosFFT::Normalization::none);
  else
    graph::execute(*tail_inverse_, tail_spectrum_, tail_time_,
                   KokkosFFT::Normalization::none);
}

void CrystalSource::contract(const std::size_t count) {
  require_chunks();
  const auto& space = count == chunk_ ? response_ : tail_response_;
  if (cubic_)
    cartesian_for("solprop_native.crystal.contraction_cubic", space, count, n_to_,
                  CrystalContraction<true>{.time = time_,
                                           .window = time_window_,
                                           .quadratic = quadratic_,
                                           .cubic = cubic_term_,
                                           .count = count});
  else
    cartesian_for("solprop_native.crystal.contraction", space, count, n_to_,
                  CrystalContraction<false>{.time = time_,
                                            .window = time_window_,
                                            .quadratic = quadratic_,
                                            .cubic = cubic_term_,
                                            .count = count});
}

void CrystalSource::to_frequency(const std::size_t count) {
  require_chunks();
  if (count == chunk_)
    graph::execute(*forward_, time_, spectrum_, KokkosFFT::Normalization::none);
  else
    graph::execute(*tail_forward_, tail_time_, tail_spectrum_,
                   KokkosFFT::Normalization::none);
}

// The chunk's cropped spectra back into the scratch at its nodes and the bins `bins`,
// with no scale; the scratch's other bins are left as they are.
void CrystalSource::crop(const std::size_t first, const std::size_t count,
                         const CrystalBins bins) {
  const auto spectrum = spectrum_;
  const auto cells = this->cells();
  const auto crop = crop_;
  const auto lowest = bins.first;
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
  const auto rows = count * crystal_components;
  general::tiled_crossing(
      "solprop_native.crystal.crop", kernels_, rows, bins.count, false,
      KOKKOS_LAMBDA(const std::size_t row, const std::size_t offset) {
        return spectrum(row, crop(lowest + offset));
      },
      KOKKOS_LAMBDA(const std::size_t row, const std::size_t offset,
                    const Complex value) {
        cells(row / count, lowest + offset, first + row % count) = value;
      });
#else
  node_inner_for<true>(
      "solprop_native.crystal.crop", kernels_, crystal_components, bins.count, count,
      KOKKOS_LAMBDA(const std::size_t component, const std::size_t offset,
                    const std::size_t node) {
        const std::size_t omega = lowest + offset;
        general::stream_store(cells(component, omega, first + node),
                              spectrum(component * count + node, crop(omega)));
      });
#endif
}

std::map<std::string, std::size_t> CrystalSource::empty_ledger() {
  return {
      {"crystal_scratch", 0},  {"crystal_node_buffers", 0}, {"crystal_tables", 0},
      {"crystal_absorber", 0}, {"crystal_split_rows", 0},
  };
}

std::size_t CrystalSource::block_bytes() const noexcept {
#if !defined(KOKKOS_ENABLE_CUDA) && !defined(KOKKOS_ENABLE_HIP)
  if (blocks_)
    return blocks_->spectrum.size() * sizeof(Complex) +
           (blocks_->time.size() + blocks_->sums.size()) * sizeof(double) +
           blocks_->next.size() * sizeof(std::size_t);
#endif
  return 0;
}

std::map<std::string, std::size_t> CrystalSource::memory_ledger() const {
  constexpr auto complex_bytes = sizeof(Complex);
  constexpr auto real_bytes = sizeof(double);
  constexpr auto index_bytes = sizeof(std::size_t);
  return {
      // The three padded component volumes. A device's transverse work area is made in
      // `plan` and is not counted here: it is plan-time device memory, which a caller
      // that plans inside its own measurement window counts there.
      {"crystal_scratch", scratch_.size() * complex_bytes},
      // The node pass's rows; the in-stage temporal absorber's pair reuses their
      // leading rows. A device's row plans allocate their work rows with the plan
      // (`RealRowPlan`), counted as the workspace's plan growth, not here.
      // Under the host's node blocks, each thread's block rows (padded to 64 bytes a
      // thread), the mask's two sums a block, and the block counter.
      {"crystal_node_buffers",
       spectrum_.size() * complex_bytes + time_.size() * real_bytes + block_bytes()},
      // The field map, window, crop and gaps; the absorbers' factors, the temporal
      // one's (n_to) and the collar's (n_nodes), each when it acts; the split's rate
      // and factor (n_t each).
      {"crystal_tables",
       (field_map_.size() + time_window_.size() + temporal_factor_.size() +
        collar_factor_.size() + split_rate_.size() + split_factor_.size()) *
               real_bytes +
           (crop_.size() + gaps_.size()) * index_bytes},
      // The two branch volumes, padded as the scratch's, held under an in-stage
      // absorber or the split step.
      {"crystal_absorber", absorber_.size() * complex_bytes},
      // The split's own rows, `(2 * chunk, n_t / 2 + 1)` and `(2 * chunk, n_t)`.
      {"crystal_split_rows",
       split_spectrum_.size() * complex_bytes + split_time_.size() * real_bytes},
  };
}

} // namespace solprop_native
