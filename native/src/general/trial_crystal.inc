// SPDX-FileCopyrightText: 2026 John C. Travers and contributors
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The crystal route's Runge-Kutta stage (solprop SEP 8 section 6.7), the twin of the
// reference's crystal stage (`NumpyRungeKutta.trial`, numpy_ref/engines.py, through
// `CrystalPass.evaluate`): the stage input in the interaction picture carried to the
// laboratory picture by `exp(+delta_i D)` and synthesised to the three components at
// `1 / (n_x n_y)`; the node pass (`CrystalSource::evaluate`); and the finish, the
// projection onto the two branches times the prefactor and the omega window, zero off
// the sample mask M, carried back by `exp(-delta_i D)`. D is the dense operator
// `(n_columns, n_omega)`, a state column `node * 2 + branch`; its exponentials are
// formed again at each stage from D itself. With an in-stage absorber (SEP 8 section
// 6.5: a node collar, or the temporal absorber inside each stage) a sibling pair runs
// instead: the input also written at `1 / (n_x n_y)` into the absorber volumes, the
// term formed beside the node pass (`CrystalSource::evaluate_absorber`), and the term
// added on M beside the normalised polarisation, before `exp(-delta_i D)`. Under the
// split scheme the temporal absorber acts once after each accepted step instead
// (`crystal_split_step`). The refusal of what the route does not run sits here too.
//
// Part of trial.cpp's translation unit (included there, in order; never
// compiled alone).

void GeneralWorkspace::refuse_on_crystal(const std::string_view feature) const {
  if (problem_.crystal.enabled)
    refuse(feature, " is not run on the crystal route by solprop-native (solprop SEP 8 "
                    "section 11): it is refused on this crystal problem");
}

#if !defined(KOKKOS_ENABLE_CUDA) && !defined(KOKKOS_ENABLE_HIP)
namespace {

// The host tile of the crystal route's kernels between the state's registers
// `(node * 2 + branch, omega)` and the node pass's volumes `(omega, y, x)`: adjacent
// nodes by adjacent bins. A task reads each volume a run of `crystal_tile_nodes` nodes
// at a time into a tile buffer (or writes it so), and each register, the field map and
// D a node's run of `crystal_tile_bins` bins at a time, so that neither side is read a
// whole plane apart: one task a node, as `cartesian_for` runs on a host, strides the
// volumes by a plane at every bin, and a plane of a power-of-two grid maps every bin
// to the same cache set. The shape is a starting point, not a measured optimum.
constexpr std::size_t crystal_tile_nodes = 16;
constexpr std::size_t crystal_tile_bins = 32;
constexpr std::size_t crystal_tile_samples = crystal_tile_nodes * crystal_tile_bins;

// A tile's values in up to three volumes (three components, or two branches), real
// and imaginary parts apart, each node's run of bins contiguous: element `(node -
// first_row) * bins + (omega - first_bin)` of a volume's row. A task's stack: nothing
// is allocated.
struct CrystalTileValues {
#ifdef __clang_analyzer__
  double real[crystal_components][crystal_tile_samples]{};
  double imag[crystal_components][crystal_tile_samples]{};
#else
  double real[crystal_components][crystal_tile_samples];
  double imag[crystal_components][crystal_tile_samples];
#endif
};

// The tiles over the node pass's live bins `bins` (`CrystalSource::live_bins`) alone:
// every sample of M lies there, the pass reads its volumes nowhere else, and off M the
// stage rows, the step's sums and the low-storage registers are zero and stay so, as
// the tiles never write a run with no sample of M. The whole propagator's view is not
// formed at the dead bins either: the accepted update and the recycled stage read it
// there only times a state and a stage that are zero, and what it holds there is
// finite (zero from its allocation, or a propagator of a D whose real part is not
// positive).
template <class Visit>
void crystal_tiles(const char* label, const ExecutionSpace& execution,
                   const std::size_t nodes, const CrystalBins bins,
                   const Visit& visit) {
  general::crossing_tiles<false, crystal_tile_nodes, crystal_tile_bins>(
      label, execution, nodes, bins.count, [=](CrossingTile tile) {
        tile.first_bin += bins.first;
        tile.last_bin += bins.first;
        visit(tile);
      });
}

// `crystal_tiles` with each tile's share of a sum (`crossing_tiles_sum`).
template <class Visit>
double crystal_tiles_sum(const char* label, const ExecutionSpace& execution,
                         const std::size_t nodes, const CrystalBins bins,
                         const Visit& visit) {
  return general::crossing_tiles_sum<crystal_tile_nodes, crystal_tile_bins>(
      label, execution, nodes, bins.count, [=](CrossingTile tile) {
        tile.first_bin += bins.first;
        tile.last_bin += bins.first;
        return visit(tile);
      });
}

// A run of one column's bins, real and imaginary parts apart.
struct CrystalRun {
#ifdef __clang_analyzer__
  double real[crystal_tile_bins]{};
  double imag[crystal_tile_bins]{};
#else
  double real[crystal_tile_bins];
  double imag[crystal_tile_bins];
#endif
};

// Whether a node's run of the tile's bins holds a sample of M: both of its columns
// share the mode's row of the mask.
bool crystal_live(const ColumnMask& admitted, const std::size_t node,
                  const CrossingTile& tile) {
  const unsigned char* row = admitted.row(node * crystal_branches);
  for (std::size_t omega = tile.first_bin; omega < tile.last_bin; ++omega)
    if (row[omega] != 0U)
      return true;
  return false;
}

// Whether any node of the tile is live (`crystal_live`).
bool crystal_tile_live(const ColumnMask& admitted, const CrossingTile& tile) {
  for (std::size_t node = tile.first_row; node < tile.last_row; ++node)
    if (crystal_live(admitted, node, tile))
      return true;
  return false;
}

// `volumes` volumes of `cells` over the tile into `values`, a run of nodes at a time.
void crystal_gather(const CrystalCells& cells, const std::size_t volumes,
                    const CrossingTile& tile, CrystalTileValues& values) {
  const std::size_t bins = tile.last_bin - tile.first_bin;
  const std::size_t nodes = tile.last_row - tile.first_row;
  for (std::size_t volume = 0; volume < volumes; ++volume)
    for (std::size_t bin = 0; bin < bins; ++bin) {
      const Complex* run = &cells(volume, tile.first_bin + bin, tile.first_row);
      for (std::size_t node = 0; node < nodes; ++node) {
        values.real[volume][node * bins + bin] = run[node].real();
        values.imag[volume][node * bins + bin] = run[node].imag();
      }
    }
}

// `values` into `volumes` volumes of `cells` over the tile, a run of nodes at a time.
void crystal_scatter(const CrystalTileValues& values, const std::size_t volumes,
                     const CrossingTile& tile, const CrystalCells& cells) {
  const std::size_t bins = tile.last_bin - tile.first_bin;
  const std::size_t nodes = tile.last_row - tile.first_row;
  for (std::size_t volume = 0; volume < volumes; ++volume)
    for (std::size_t bin = 0; bin < bins; ++bin) {
      Complex* run = &cells(volume, tile.first_bin + bin, tile.first_row);
      for (std::size_t node = 0; node < nodes; ++node)
        run[node] = Complex(values.real[volume][node * bins + bin],
                            values.imag[volume][node * bins + bin]);
    }
}

// `exp(delta D)` over a run of `count` bins of one column's D, as `propagator_exp`
// forms each element and `PropagatorTile` a tile, in one pass of the vector maths
// (solprop ADR-059): the cosines and sines, then on a run with loss the magnitudes,
// `exp(+-0)` exactly one on a lossless bin without the call.
void crystal_propagators(const Complex* phi, const double delta,
                         const std::size_t count, CrystalRun& out) {
  CrystalRun argument;
  bool lossless = true;
  for (std::size_t bin = 0; bin < count; ++bin) {
    argument.real[bin] = delta * phi[bin].real();
    argument.imag[bin] = delta * phi[bin].imag();
    lossless = lossless && argument.real[bin] == 0.0;
  }
  vmath::sincos(argument.imag, out.imag, out.real, count);
  if (lossless)
    return;
  double magnitude[crystal_tile_bins];
  vmath::exp(argument.real, magnitude, count);
  for (std::size_t bin = 0; bin < count; ++bin) {
    const double scale = argument.real[bin] == 0.0 ? 1.0 : magnitude[bin];
    out.real[bin] *= scale;
    out.imag[bin] *= scale;
  }
}

// `value <- propagator * value` over a run, both runs' parts apart.
void crystal_rotate(const CrystalRun& propagator, const std::size_t count,
                    CrystalRun& value) {
  for (std::size_t bin = 0; bin < count; ++bin) {
    const double real = value.real[bin];
    const double imag = value.imag[bin];
    value.real[bin] = propagator.real[bin] * real - propagator.imag[bin] * imag;
    value.imag[bin] = propagator.real[bin] * imag + propagator.imag[bin] * real;
  }
}

// The stage input's tile (`crystal_stage_input`, its absorbing twin and the
// low-storage pass's input): at each live node both branches' `exp(delta_i D) (a +
// sum_j (dz A_ij) k_j)` (the previous stages with a coefficient of zero not read, no
// propagator where `delta_i` is zero, and the propagator read from `whole` where it
// holds it), the step's whole propagator into `whole` at the last stage unless it
// holds it already (`crystal_held`), then the node's three
// components through the field map at `scale` and, with `absorbing`, both branches at
// `scale` into the absorber volumes. A node with no sample of M in the tile's bins
// holds zero there, its registers being zero off M (masked at the load and after
// every step, and no stage puts anything there), and is written as zero without a
// read. `n_previous` stages from `stages` and the tableau's row `row` of `n_stages`;
// zero of them for the low-storage pass, whose input is the register itself.
struct CrystalTileInput {
  ComplexView2 current, phi, whole;
  ComplexView3 stages;
  RealView tableau;
  ColumnMask admitted;
  ConstRealView field_map;
  CrystalCells cells, absorber;
  std::size_t n_omega{}, n_previous{}, row{}, n_stages{};
  double dz{}, scale{}, delta{}, whole_delta{};
  // What `whole` holds and takes (`crystal_held`): `reuse`, read the stage's
  // propagator from it; `store`, write the stage's propagator into it; `step`, form
  // the step's whole propagator `exp(whole_delta D)` into it.
  bool reuse{}, store{}, step{}, absorbing{};

  void operator()(const CrossingTile& tile) const {
    const std::size_t bins = tile.last_bin - tile.first_bin;
    const bool propagates = delta != 0.0;
    CrystalTileValues components;
    CrystalTileValues branches;
    for (std::size_t node = tile.first_row; node < tile.last_row; ++node) {
      const std::size_t at = (node - tile.first_row) * bins;
      if (!crystal_live(admitted, node, tile)) {
        for (std::size_t k = 0; k < crystal_components; ++k)
          for (std::size_t bin = 0; bin < bins; ++bin) {
            components.real[k][at + bin] = 0.0;
            components.imag[k][at + bin] = 0.0;
          }
        if (absorbing)
          for (std::size_t j = 0; j < crystal_branches; ++j)
            for (std::size_t bin = 0; bin < bins; ++bin) {
              branches.real[j][at + bin] = 0.0;
              branches.imag[j][at + bin] = 0.0;
            }
        continue;
      }
      CrystalRun branch[crystal_branches];
      for (std::size_t j = 0; j < crystal_branches; ++j) {
        const std::size_t column = node * crystal_branches + j;
        CrystalRun& value = branch[j];
        const Complex* state = &current(column, tile.first_bin);
        for (std::size_t bin = 0; bin < bins; ++bin) {
          value.real[bin] = state[bin].real();
          value.imag[bin] = state[bin].imag();
        }
        for (std::size_t previous = 0; previous < n_previous; ++previous) {
          const double coefficient = tableau(row * n_stages + previous);
          if (coefficient == 0.0)
            continue;
          const double weight = dz * coefficient;
          const Complex* slope = &stages(previous, column, tile.first_bin);
          for (std::size_t bin = 0; bin < bins; ++bin) {
            value.real[bin] += weight * slope[bin].real();
            value.imag[bin] += weight * slope[bin].imag();
          }
        }
        const Complex* linear = &phi(column, tile.first_bin);
        Complex* held = &whole(column, tile.first_bin);
        CrystalRun propagator;
        if (propagates) {
          if (reuse) {
            for (std::size_t bin = 0; bin < bins; ++bin) {
              propagator.real[bin] = held[bin].real();
              propagator.imag[bin] = held[bin].imag();
            }
          } else {
            crystal_propagators(linear, delta, bins, propagator);
            if (store)
              for (std::size_t bin = 0; bin < bins; ++bin)
                held[bin] = Complex(propagator.real[bin], propagator.imag[bin]);
          }
          crystal_rotate(propagator, bins, value);
        }
        if (step) {
          crystal_propagators(linear, whole_delta, bins, propagator);
          for (std::size_t bin = 0; bin < bins; ++bin)
            held[bin] = Complex(propagator.real[bin], propagator.imag[bin]);
        }
        if (absorbing)
          for (std::size_t bin = 0; bin < bins; ++bin) {
            branches.real[j][at + bin] = scale * value.real[bin];
            branches.imag[j][at + bin] = scale * value.imag[bin];
          }
      }
      for (std::size_t k = 0; k < crystal_components; ++k) {
        const double* first =
            &field_map(((node * crystal_components + k) * crystal_branches) * n_omega +
                       tile.first_bin);
        const double* second = first + n_omega;
        for (std::size_t bin = 0; bin < bins; ++bin) {
          components.real[k][at + bin] = scale * (first[bin] * branch[0].real[bin] +
                                                  second[bin] * branch[1].real[bin]);
          components.imag[k][at + bin] = scale * (first[bin] * branch[0].imag[bin] +
                                                  second[bin] * branch[1].imag[bin]);
        }
      }
    }
    crystal_scatter(components, crystal_components, tile, cells);
    if (absorbing)
      crystal_scatter(branches, crystal_branches, tile, absorber);
  }
};

// The finish's tile (`crystal_finish` and its absorbing twin): at each live node both
// branches' `exp(-delta_i D) (prefactor window sum_k F_kj P_k)`, the in-stage term
// added on M beside the polarisation with `absorbing`, and exactly zero off M. A node
// with no sample of M in the tile's bins is not written: its stage rows are zero there
// from their allocation and every finish since, and so is what the projection reads.
// With `accumulate` the row is added into the step's solution and error at their
// weights as it is written (`evaluate_crystal_stage`'s sums, assigned at stage 0; a
// zero weight's sum not read after it), so that no pass reads the row back; a dead
// node's sums are zero as its rows are.
struct CrystalTileFinish {
  ComplexView3 stages;
  ComplexView2 phi;
  ComplexView prefactor;
  RealView window;
  ColumnMask admitted;
  ConstRealView field_map;
  CrystalCells cells, term;
  std::size_t n_omega{}, stage{};
  ComplexView2 solution, error;
  // Whether `phi` is the whole propagator's view holding the stage's `exp(delta_i D)`
  // (`crystal_held`) on a D lossless on M, whose inverse on M is its conjugate,
  // `exp(-i theta) = (cos theta, -sin theta)`; else D itself.
  bool reuse{};
  double delta{}, weight{}, error_weight{};
  bool absorbing{}, accumulate{};

  // `sum <- factor row` at stage 0, `sum <- sum + factor row` after it but for a
  // zero factor.
  void add_weighted(const Complex* row, const double factor, Complex* sum,
                    const std::size_t bins) const {
    if (stage == 0) {
      for (std::size_t bin = 0; bin < bins; ++bin)
        sum[bin] = factor * row[bin];
    } else if (factor != 0.0) {
      for (std::size_t bin = 0; bin < bins; ++bin)
        sum[bin] += factor * row[bin];
    }
  }

  void operator()(const CrossingTile& tile) const {
    if (!crystal_tile_live(admitted, tile))
      return;
    const std::size_t bins = tile.last_bin - tile.first_bin;
    CrystalTileValues polarisation;
    CrystalTileValues absorbed;
    crystal_gather(cells, crystal_components, tile, polarisation);
    if (absorbing)
      crystal_gather(term, crystal_branches, tile, absorbed);
    for (std::size_t node = tile.first_row; node < tile.last_row; ++node) {
      if (!crystal_live(admitted, node, tile))
        continue;
      const std::size_t at = (node - tile.first_row) * bins;
      const unsigned char* on = admitted.row(node * crystal_branches) + tile.first_bin;
      for (std::size_t j = 0; j < crystal_branches; ++j) {
        const std::size_t column = node * crystal_branches + j;
        const auto map = [&](const std::size_t k) {
          return &field_map(((node * crystal_components + k) * crystal_branches + j) *
                                n_omega +
                            tile.first_bin);
        };
        const double* m0 = map(0);
        const double* m1 = map(1);
        const double* m2 = map(2);
        CrystalRun value;
        for (std::size_t bin = 0; bin < bins; ++bin) {
          const std::size_t k = at + bin;
          double real = m0[bin] * polarisation.real[0][k];
          double imag = m0[bin] * polarisation.imag[0][k];
          real += m1[bin] * polarisation.real[1][k];
          imag += m1[bin] * polarisation.imag[1][k];
          real += m2[bin] * polarisation.real[2][k];
          imag += m2[bin] * polarisation.imag[2][k];
          const Complex factor = prefactor(tile.first_bin + bin);
          const double w = window(tile.first_bin + bin);
          const double factor_real = factor.real() * w;
          const double factor_imag = factor.imag() * w;
          value.real[bin] = factor_real * real - factor_imag * imag;
          value.imag[bin] = factor_real * imag + factor_imag * real;
          if (absorbing) {
            value.real[bin] += absorbed.real[j][k];
            value.imag[bin] += absorbed.imag[j][k];
          }
        }
        if (delta != 0.0) {
          CrystalRun propagator;
          const Complex* linear = &phi(column, tile.first_bin);
          if (reuse) {
            for (std::size_t bin = 0; bin < bins; ++bin) {
              propagator.real[bin] = linear[bin].real();
              propagator.imag[bin] = -linear[bin].imag();
            }
          } else {
            crystal_propagators(linear, delta, bins, propagator);
          }
          crystal_rotate(propagator, bins, value);
        }
        Complex* row = &stages(stage, column, tile.first_bin);
        for (std::size_t bin = 0; bin < bins; ++bin)
          row[bin] =
              on[bin] != 0U ? Complex(value.real[bin], value.imag[bin]) : Complex{};
        if (accumulate) {
          add_weighted(row, weight, &solution(column, tile.first_bin), bins);
          add_weighted(row, error_weight, &error(column, tile.first_bin), bins);
        }
      }
    }
  }
};

} // namespace
#endif

#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
namespace {

// A device tile of the crystal route's kernels between the state's registers
// `(node * 2 + branch, omega)` and the node pass's volumes `(omega, y, x)`, as
// `general::tiled_crossing` moves one volume: 16 adjacent nodes by 32 adjacent live
// bins, the tile's values in team scratch, read or written with adjacent threads along
// the bins on the registers' side and along the nodes on the volumes' side, so that
// both are coalesced (element by element, adjacent threads along the bins write the
// volumes a plane apart: an NVIDIA A40 took 2.39 ms for such a crossing of a 64 x 64
// x 1025 volume's three components and 1.01 ms tiled; solprop-crystal-perf
// micro-benchmark, job 547519). 16 nodes, not 32, so that five volumes' tiles (the
// components and the absorber's branches) fit in 48 KiB of scratch.
constexpr int crystal_device_tile_nodes = 16;
constexpr int crystal_device_tile_bins = 32;

// The volumes a device tile moves: volume `v` is component `v` of the scratch below
// three, and branch `v - 3` of the absorber volumes from there.
struct CrystalDeviceVolumes {
  CrystalCells components, absorber;
  KOKKOS_INLINE_FUNCTION Complex& operator()(const std::size_t volume,
                                             const std::size_t omega,
                                             const std::size_t node) const {
    return volume < crystal_components
               ? components(volume, omega, node)
               : absorber(volume - crystal_components, omega, node);
  }
};

// The device tiles over the live bins `bins` (`crystal_tiles`' set: off them the
// stage rows and the registers are zero and stay so, and the whole propagator's view
// is read only times zero). `Scatter`: `body(node, omega, values)` fills a sample's
// `Volumes` values, which go to the volumes; otherwise the volumes' values are read
// first and `body` takes them.
template <bool Scatter, std::size_t Volumes, class Body>
void crystal_device_tiles(const char* label, const ExecutionSpace& execution,
                          const std::size_t nodes, const CrystalBins bins,
                          const CrystalDeviceVolumes& volumes, const Body& body) {
  constexpr int tile_nodes = crystal_device_tile_nodes;
  constexpr int tile_bins = crystal_device_tile_bins;
  constexpr int depth = 8;
  using Policy = Kokkos::TeamPolicy<ExecutionSpace>;
  using Member = Policy::member_type;
  using Shared =
      Kokkos::View<Complex***, Kokkos::LayoutRight, ExecutionSpace::scratch_memory_space,
                   Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
  const std::size_t node_tiles = (nodes + tile_nodes - 1) / tile_nodes;
  const std::size_t bin_tiles = (bins.count + tile_bins - 1) / tile_bins;
  const std::size_t lowest = bins.first;
  const std::size_t width = bins.count;
  const auto bytes = Shared::shmem_size(Volumes, tile_bins, tile_nodes + 1);
  launch::parallel_for(
      label,
      Policy(execution, static_cast<int>(node_tiles * bin_tiles), depth, tile_bins)
          .set_scratch_size(0, Kokkos::PerTeam(bytes)),
      KOKKOS_LAMBDA(const Member& team) {
        // The buffer holds (volume, bin, node) within the tile.
        Shared buffer(team.team_scratch(0), Volumes, tile_bins, tile_nodes + 1);
        const auto which = static_cast<std::size_t>(team.league_rank());
        const std::size_t first_node = (which / bin_tiles) * tile_nodes;
        const std::size_t first_offset = (which % bin_tiles) * tile_bins;
        // Adjacent threads along the nodes: a vector of 32 lanes covers two bins.
        const auto along_nodes = [&](const auto& visit) {
          Kokkos::parallel_for(
              Kokkos::TeamThreadRange(team, tile_bins / 2), [&](const int outer) {
                Kokkos::parallel_for(
                    Kokkos::ThreadVectorRange(team, 2 * tile_nodes), [&](const int lane) {
                      const int node_local = lane % tile_nodes;
                      const int bin_local = 2 * outer + lane / tile_nodes;
                      const std::size_t node =
                          first_node + static_cast<std::size_t>(node_local);
                      const std::size_t offset =
                          first_offset + static_cast<std::size_t>(bin_local);
                      if (node < nodes && offset < width)
                        visit(node_local, bin_local, node, lowest + offset);
                    });
              });
        };
        // Adjacent threads along the bins.
        const auto along_bins = [&](const auto& visit) {
          Kokkos::parallel_for(
              Kokkos::TeamThreadRange(team, tile_nodes), [&](const int outer) {
                Kokkos::parallel_for(
                    Kokkos::ThreadVectorRange(team, tile_bins), [&](const int lane) {
                      const std::size_t node =
                          first_node + static_cast<std::size_t>(outer);
                      const std::size_t offset =
                          first_offset + static_cast<std::size_t>(lane);
                      if (node < nodes && offset < width)
                        visit(outer, lane, node, lowest + offset);
                    });
              });
        };
        // A plain `if`: an extended lambda cannot first capture `body` or `volumes`
        // inside a constexpr-if, and both branches compile for either kind of body.
        if (Scatter) {
          along_bins([&](const int node_local, const int bin_local,
                         const std::size_t node, const std::size_t omega) {
            Complex values[Volumes];
            body(node, omega, values);
            for (std::size_t v = 0; v < Volumes; ++v)
              buffer(v, bin_local, node_local) = values[v];
          });
          team.team_barrier();
          along_nodes([&](const int node_local, const int bin_local,
                          const std::size_t node, const std::size_t omega) {
            for (std::size_t v = 0; v < Volumes; ++v)
              volumes(v, omega, node) = buffer(v, bin_local, node_local);
          });
        } else {
          along_nodes([&](const int node_local, const int bin_local,
                          const std::size_t node, const std::size_t omega) {
            for (std::size_t v = 0; v < Volumes; ++v)
              buffer(v, bin_local, node_local) = volumes(v, omega, node);
          });
          team.team_barrier();
          along_bins([&](const int node_local, const int bin_local,
                         const std::size_t node, const std::size_t omega) {
            Complex values[Volumes];
            for (std::size_t v = 0; v < Volumes; ++v)
              values[v] = buffer(v, bin_local, node_local);
            body(node, omega, values);
          });
        }
      });
}

// A node's three components from its two branches, `CrystalSynthesis::store`'s
// arithmetic into `values` instead of the scratch.
KOKKOS_INLINE_FUNCTION void
crystal_device_synthesis(const ConstRealView& field_map, const std::size_t n_omega,
                         const double scale, const std::size_t node,
                         const std::size_t omega, const Complex first,
                         const Complex second, Complex* values) {
  for (std::size_t component = 0; component < crystal_components; ++component) {
    const std::size_t row = (node * crystal_components + component) * crystal_branches;
    const double f0 = field_map(row * n_omega + omega);
    const double f1 = field_map((row + 1) * n_omega + omega);
    values[component] = scale * (f0 * first + f1 * second);
  }
}

// `crystal_stage_input`'s and `CrystalAbsorbingInput`'s element on a device tile: the
// three components, and with `Absorbing` both branches times `scale` after them.
template <bool Absorbing> struct CrystalDeviceInput {
  static constexpr std::size_t volumes = crystal_components + (Absorbing ? 2 : 0);
  ComplexView2 current, phi, whole;
  ComplexView3 stages;
  RealView tableau, delta;
  ConstRealView field_map;
  std::size_t n_omega{}, stage{}, n_stages{};
  double dz{}, scale{};
  bool last{};

  KOKKOS_INLINE_FUNCTION void operator()(const std::size_t node,
                                         const std::size_t omega,
                                         Complex (&values)[volumes]) const {
    Complex branch[crystal_branches];
    for (std::size_t j = 0; j < crystal_branches; ++j) {
      const std::size_t column = node * crystal_branches + j;
      Complex accumulated{};
      for (std::size_t previous = 0; previous < stage; ++previous)
        accumulated +=
            tableau(stage * n_stages + previous) * stages(previous, column, omega);
      const Complex linear = phi(column, omega);
      branch[j] = general::propagator_exp(delta(stage) * linear) *
                  (current(column, omega) + dz * accumulated);
      if (last)
        whole(column, omega) = general::propagator_exp(delta(n_stages) * linear);
      if constexpr (Absorbing)
        values[crystal_components + j] = scale * branch[j];
    }
    crystal_device_synthesis(field_map, n_omega, scale, node, omega, branch[0],
                             branch[1], values);
  }
};

// `crystal_finish`'s and `CrystalAbsorbingFinish`'s element on a device tile, the
// projection (`CrystalProjection::value`'s order) from the tile's components. With
// `accumulate` the stage's value is added into the step's solution and error at their
// weights as it is written (assigned at stage 0, a zero weight skipped after it, as the
// host's finish tile does), so that no pass reads the stage row back; off the live
// bins the sums are zero from their allocation and never written.
template <bool Absorbing> struct CrystalDeviceFinish {
  static constexpr std::size_t volumes = crystal_components + (Absorbing ? 2 : 0);
  ComplexView3 stages;
  ComplexView2 phi;
  ComplexView prefactor;
  RealView window, delta;
  ColumnMask admitted;
  ConstRealView field_map;
  std::size_t n_omega{}, stage{};
  ComplexView2 solution, error;
  double weight{}, error_weight{};
  bool accumulate{};

  KOKKOS_INLINE_FUNCTION void operator()(const std::size_t node,
                                         const std::size_t omega,
                                         const Complex (&values)[volumes]) const {
    for (std::size_t j = 0; j < crystal_branches; ++j) {
      const std::size_t column = node * crystal_branches + j;
      Complex value{};
      if (admitted(column, omega) != 0U) {
        const auto map = [&](const std::size_t component) {
          return field_map(
              ((node * crystal_components + component) * crystal_branches + j) *
                  n_omega +
              omega);
        };
        Complex sum = map(0) * values[0];
        sum += map(1) * values[1];
        sum += map(2) * values[2];
        Complex normalised = prefactor(omega) * window(omega) * sum;
        if constexpr (Absorbing)
          normalised = normalised + values[crystal_components + j];
        value =
            general::propagator_exp(-delta(stage) * phi(column, omega)) * normalised;
      }
      stages(stage, column, omega) = value;
      if (!accumulate)
        continue;
      if (stage == 0) {
        solution(column, omega) = weight * value;
        error(column, omega) = error_weight * value;
        continue;
      }
      if (weight != 0.0)
        solution(column, omega) += weight * value;
      if (error_weight != 0.0)
        error(column, omega) += error_weight * value;
    }
  }
};

// The low-storage pass's input (`CrystalSynthesis` and
// `CrystalLowStorageAbsorbingInput`) on a device tile: the register's branches
// synthesised, and with `Absorbing` both times `scale` after them.
template <bool Absorbing> struct CrystalDeviceLowStorageInput {
  static constexpr std::size_t volumes = crystal_components + (Absorbing ? 2 : 0);
  ComplexView2 source;
  ConstRealView field_map;
  std::size_t n_omega{};
  double scale{};

  KOKKOS_INLINE_FUNCTION void operator()(const std::size_t node,
                                         const std::size_t omega,
                                         Complex (&values)[volumes]) const {
    const Complex first = source(node * crystal_branches, omega);
    const Complex second = source(node * crystal_branches + 1, omega);
    if constexpr (Absorbing) {
      values[crystal_components] = scale * first;
      values[crystal_components + 1] = scale * second;
    }
    crystal_device_synthesis(field_map, n_omega, scale, node, omega, first, second,
                             values);
  }
};

} // namespace
#endif

// The stage input at each (node, bin): both branches' `exp(delta_i D) (a + dz sum_j
// A_ij k_j)`, stored as the node's three components through the field map at
// `1 / (n_x n_y)`. The last stage writes the step's whole propagator
// `exp(delta_s D)` too, which the accepted update and the recycled stage read.
//
// This kernel and the three below run element by element, `propagator_exp` forming
// each propagator: on a device, and on a host whose scalar switch is set
// (`_testing.crystal_scalar_propagators`, which compares the two forms in one build).
// A host otherwise runs the stage in tiles (`evaluate_crystal_stage`).
void GeneralWorkspace::crystal_stage_input(const std::size_t stage, const double dz) {
  const auto current = current_;
  const auto stages = stages_;
  const auto tableau = tableau_;
  const auto phi = crystal_phi_;
  const auto delta = stage_phi_delta_;
  const auto whole = whole_propagator_;
  const auto n_stages = problem_.stepper.n_stages;
  const bool last = stage + 1 == n_stages;
  const auto synthesis = crystal_->synthesis(current, crystal_->inverse_area_count());
  general::cartesian_for(
      "solprop_native.crystal.stage_input", execution_space_,
      problem_.spatial.n_x * problem_.spatial.n_y, problem_.dims.n_omega,
      KOKKOS_LAMBDA(const std::size_t node, const std::size_t omega) {
        Complex branch[crystal_branches];
        for (std::size_t j = 0; j < crystal_branches; ++j) {
          const std::size_t column = node * crystal_branches + j;
          Complex accumulated{};
          for (std::size_t previous = 0; previous < stage; ++previous)
            accumulated +=
                tableau(stage * n_stages + previous) * stages(previous, column, omega);
          const Complex linear = phi(column, omega);
          branch[j] = general::propagator_exp(delta(stage) * linear) *
                      (current(column, omega) + dz * accumulated);
          if (last)
            whole(column, omega) = general::propagator_exp(delta(n_stages) * linear);
        }
        synthesis.store(node, omega, branch[0], branch[1]);
      });
}

// The stage row from the node pass's spectra: at each (node, bin) both branches'
// `exp(-delta_i D) (prefactor window sum_k F_kj P_k)`, in the reference's order
// (`stage_output`), and exactly zero off M. The projection is already zero there, where
// the field map is; the mask makes it so whatever the map holds.
void GeneralWorkspace::crystal_finish(const std::size_t stage) {
  const auto stages = stages_;
  const auto phi = crystal_phi_;
  const auto prefactor = crystal_prefactor_;
  const auto window = omega_window_;
  const auto delta = stage_phi_delta_;
  const auto admitted = column_mask();
  const auto projection = crystal_->projection(ComplexView2{});
  general::cartesian_for(
      "solprop_native.crystal.finish", execution_space_,
      problem_.spatial.n_x * problem_.spatial.n_y, problem_.dims.n_omega,
      KOKKOS_LAMBDA(const std::size_t node, const std::size_t omega) {
        for (std::size_t j = 0; j < crystal_branches; ++j) {
          const std::size_t column = node * crystal_branches + j;
          Complex value{};
          if (admitted(column, omega) != 0U) {
            const Complex normalised =
                prefactor(omega) * window(omega) * projection.value(node, j, omega);
            value = general::propagator_exp(-delta(stage) * phi(column, omega)) *
                    normalised;
          }
          stages(stage, column, omega) = value;
        }
      });
}

namespace {

// The stage input with an in-stage absorber (`crystal_stage_input_absorbing`):
// `crystal_stage_input`'s element, which also writes both branches times `scale`
// (`1 / (n_x n_y)`) into the absorber volumes at the column, the term's input.
struct CrystalAbsorbingInput {
  ComplexView2 current, phi, whole;
  ComplexView3 stages;
  RealView tableau, delta;
  CrystalSynthesis synthesis;
  CrystalCells absorber;
  double dz{}, scale{};
  std::size_t stage{}, n_stages{};
  bool last{};

  KOKKOS_INLINE_FUNCTION void operator()(const std::size_t node,
                                         const std::size_t omega) const {
    Complex branch[crystal_branches];
    for (std::size_t j = 0; j < crystal_branches; ++j) {
      const std::size_t column = node * crystal_branches + j;
      Complex accumulated{};
      for (std::size_t previous = 0; previous < stage; ++previous)
        accumulated +=
            tableau(stage * n_stages + previous) * stages(previous, column, omega);
      const Complex linear = phi(column, omega);
      branch[j] = general::propagator_exp(delta(stage) * linear) *
                  (current(column, omega) + dz * accumulated);
      if (last)
        whole(column, omega) = general::propagator_exp(delta(n_stages) * linear);
      absorber(j, omega, node) = scale * branch[j];
    }
    synthesis.store(node, omega, branch[0], branch[1]);
  }
};

// The finish with an in-stage absorber (`crystal_finish_absorbing`): on M,
// `exp(-delta D) (prefactor window projection + term)`, the term from the absorber
// volumes added beside the normalised polarisation and not multiplied by the
// prefactor (the reference's `stage_output`); off M exactly zero, `exp(-delta D)`
// never formed there.
struct CrystalAbsorbingFinish {
  ComplexView3 stages;
  ComplexView2 phi;
  ComplexView prefactor;
  RealView window, delta;
  ColumnMask admitted;
  CrystalProjection projection;
  CrystalCells term;
  std::size_t stage{};

  KOKKOS_INLINE_FUNCTION void operator()(const std::size_t node,
                                         const std::size_t omega) const {
    for (std::size_t j = 0; j < crystal_branches; ++j) {
      const std::size_t column = node * crystal_branches + j;
      Complex value{};
      if (admitted(column, omega) != 0U) {
        const Complex normalised =
            prefactor(omega) * window(omega) * projection.value(node, j, omega) +
            term(j, omega, node);
        value =
            general::propagator_exp(-delta(stage) * phi(column, omega)) * normalised;
      }
      stages(stage, column, omega) = value;
    }
  }
};

// The split step's input (`crystal_split_step`): at each (node, bin) both branches of
// the state times `scale` (`1 / (n_x n_y)`) into the absorber volumes where M, and
// exactly zero off it: the mask before the split.
struct CrystalSplitInput {
  ComplexView2 state;
  ColumnMask admitted;
  CrystalCells cells;
  double scale{};

  KOKKOS_INLINE_FUNCTION void operator()(const std::size_t node,
                                         const std::size_t omega) const {
    for (std::size_t j = 0; j < crystal_branches; ++j) {
      const std::size_t column = node * crystal_branches + j;
      cells(j, omega, node) =
          admitted(column, omega) != 0U ? scale * state(column, omega) : Complex{};
    }
  }
};

// The split step's output: the volumes back into the state where M, and exactly zero
// off it: the mask after the split, whose product in time spreads into every bin.
struct CrystalSplitOutput {
  ComplexView2 state;
  ColumnMask admitted;
  CrystalCells cells;

  KOKKOS_INLINE_FUNCTION void operator()(const std::size_t node,
                                         const std::size_t omega) const {
    for (std::size_t j = 0; j < crystal_branches; ++j) {
      const std::size_t column = node * crystal_branches + j;
      state(column, omega) =
          admitted(column, omega) != 0U ? cells(j, omega, node) : Complex{};
    }
  }
};

} // namespace

// The split-step temporal absorber after an accepted step (solprop SEP 8 section 6.5;
// the reference's `NumpyWorkspace.finish` and `_split`): the state masked by M into
// the absorber volumes at `1 / (n_x n_y)`, the factor `exp(-0.5 * coarse(t) * dz)` at
// every laboratory node (`CrystalSource::apply_split`), and back masked by M. At the
// nodes, not at the stored columns: a column's spectrum is not a real signal's, so a
// product in time taken per column would pair (omega, k) with (-omega, k).
//
// The boundary monitor's and the absorbed-energy account's hooks (monitor_crystal.inc,
// ledger_crystal.inc) run on the host between the kernels, each behind one test: the
// monitor's split sums and the account's energy before the split on the state as the
// step left it, before the volumes are filled (each applies M itself); the account's
// off-mask energy on the volumes after the factor, before the mask that ends the
// split; and its energy after on the finished state.
void GeneralWorkspace::crystal_split_step(const double dz, const ComplexView2& state) {
  const auto nodes = problem_.spatial.n_x * problem_.spatial.n_y;
  const auto cells = crystal_->absorber_cells();
  const auto admitted = column_mask();
  if (monitoring_split())
    crystal_monitor_split(dz, state);
  if (crystal_account_)
    crystal_account_split_before(state);
  // `crossing_for`: on a host, tiles that read the volumes a run of nodes at a time,
  // not a plane apart (`CrystalTileInput`); on a device, `cartesian_for`'s launch.
  general::crossing_for("solprop_native.crystal.split_input", execution_space_, nodes,
                        problem_.dims.n_omega,
                        CrystalSplitInput{.state = state,
                                          .admitted = admitted,
                                          .cells = cells,
                                          .scale = crystal_->inverse_area_count()});
  // Every bin back only when the account reads the volumes off M.
  crystal_->apply_split(dz, crystal_account_ != nullptr);
  if (crystal_account_)
    crystal_account_split_off_mask();
  general::crossing_for<false, false, true>(
      "solprop_native.crystal.split_output", execution_space_, nodes,
      problem_.dims.n_omega,
      CrystalSplitOutput{.state = state, .admitted = admitted, .cells = cells});
  if (crystal_account_)
    crystal_account_split_after(state);
}

// `crystal_stage_input`, and both branches times `1 / (n_x n_y)` into the absorber
// volumes: the in-stage term reads the laboratory amplitudes the node pass reads.
void GeneralWorkspace::crystal_stage_input_absorbing(const std::size_t stage,
                                                     const double dz) {
  const auto n_stages = problem_.stepper.n_stages;
  const double scale = crystal_->inverse_area_count();
  general::cartesian_for(
      "solprop_native.crystal.stage_input_absorbing", execution_space_,
      problem_.spatial.n_x * problem_.spatial.n_y, problem_.dims.n_omega,
      CrystalAbsorbingInput{.current = current_,
                            .phi = crystal_phi_,
                            .whole = whole_propagator_,
                            .stages = stages_,
                            .tableau = tableau_,
                            .delta = stage_phi_delta_,
                            .synthesis = crystal_->synthesis(current_, scale),
                            .absorber = crystal_->absorber_cells(),
                            .dz = dz,
                            .scale = scale,
                            .stage = stage,
                            .n_stages = n_stages,
                            .last = stage + 1 == n_stages});
}

// `crystal_finish` with the in-stage term added on M, inside the mask's branch.
void GeneralWorkspace::crystal_finish_absorbing(const std::size_t stage) {
  general::cartesian_for(
      "solprop_native.crystal.finish_absorbing", execution_space_,
      problem_.spatial.n_x * problem_.spatial.n_y, problem_.dims.n_omega,
      CrystalAbsorbingFinish{.stages = stages_,
                             .phi = crystal_phi_,
                             .prefactor = crystal_prefactor_,
                             .window = omega_window_,
                             .delta = stage_phi_delta_,
                             .admitted = column_mask(),
                             .projection = crystal_->projection(ComplexView2{}),
                             .term = crystal_->absorber_cells(),
                             .stage = stage});
}

#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
// The device tiles of the stage input, with or without the absorber volumes.
void GeneralWorkspace::crystal_device_input(const std::size_t stage, const double dz,
                                            const bool absorbing) {
  const auto n_stages = problem_.stepper.n_stages;
  const double scale = crystal_->inverse_area_count();
  const CrystalDeviceVolumes volumes{.components = crystal_->cells(),
                                     .absorber = crystal_->absorber_cells()};
  const auto nodes = problem_.spatial.n_x * problem_.spatial.n_y;
  const auto input = [&]<bool Absorbing>() {
    return CrystalDeviceInput<Absorbing>{.current = current_,
                                         .phi = crystal_phi_,
                                         .whole = whole_propagator_,
                                         .stages = stages_,
                                         .tableau = tableau_,
                                         .delta = stage_phi_delta_,
                                         .field_map = crystal_->field_map(),
                                         .n_omega = problem_.dims.n_omega,
                                         .stage = stage,
                                         .n_stages = n_stages,
                                         .dz = dz,
                                         .scale = scale,
                                         .last = stage + 1 == n_stages};
  };
  if (absorbing)
    crystal_device_tiles<true, CrystalDeviceInput<true>::volumes>(
        "solprop_native.crystal.stage_input_absorbing", execution_space_, nodes,
        crystal_->live_bins(), volumes, input.template operator()<true>());
  else
    crystal_device_tiles<true, CrystalDeviceInput<false>::volumes>(
        "solprop_native.crystal.stage_input", execution_space_, nodes,
        crystal_->live_bins(), volumes, input.template operator()<false>());
}

// The device tiles of the finish, with or without the in-stage term, and with
// `accumulate` the stage's weighted sums beside it.
void GeneralWorkspace::crystal_device_finish(const std::size_t stage,
                                             const bool absorbing,
                                             const bool accumulate) {
  const CrystalDeviceVolumes volumes{.components = crystal_->cells(),
                                     .absorber = crystal_->absorber_cells()};
  const auto nodes = problem_.spatial.n_x * problem_.spatial.n_y;
  const auto finish = [&]<bool Absorbing>() {
    return CrystalDeviceFinish<Absorbing>{.stages = stages_,
                                          .phi = crystal_phi_,
                                          .prefactor = crystal_prefactor_,
                                          .window = omega_window_,
                                          .delta = stage_phi_delta_,
                                          .admitted = column_mask(),
                                          .field_map = crystal_->field_map(),
                                          .n_omega = problem_.dims.n_omega,
                                          .stage = stage,
                                          .solution = solution_,
                                          .error = error_,
                                          .weight = problem_.stepper.solution_weights[stage],
                                          .error_weight =
                                              problem_.stepper.error_weights[stage],
                                          .accumulate = accumulate};
  };
  if (absorbing)
    crystal_device_tiles<false, CrystalDeviceFinish<true>::volumes>(
        "solprop_native.crystal.finish_absorbing", execution_space_, nodes,
        crystal_->live_bins(), volumes, finish.template operator()<true>());
  else
    crystal_device_tiles<false, CrystalDeviceFinish<false>::volumes>(
        "solprop_native.crystal.finish", execution_space_, nodes, crystal_->live_bins(),
        volumes, finish.template operator()<false>());
}
#endif

#if !defined(KOKKOS_ENABLE_CUDA) && !defined(KOKKOS_ENABLE_HIP)
// What the stage input does with `whole_propagator_`, which on a host holds
// `exp(held D)` at every node with a sample of M, `held` being `crystal_held_delta_`
// (NaN when nothing is known): the step's whole propagator after the last stage, as
// the accepted update and the recycled stage read it, and between, the stage's own
// where it can be read again. The stage reads its propagator from it when it holds
// the stage's delta (a tableau's stages often share a node: DOPRI5's last two and the
// whole step, the classical fourth order's middle two), and otherwise forms it and
// keeps it there when the finish can take its conjugate (D lossless on M) or when its
// delta is the whole step's, unless the last stage must form the step's there next.
// Nothing reads the view between the stages but the stage kernels, and the last
// stage leaves the step's propagator there as before. The cost is a store of the row
// where one is kept, read in place of D where it is reused: no allocation.
GeneralWorkspace::CrystalHeld GeneralWorkspace::crystal_held(const std::size_t stage) {
  const auto n_stages = problem_.stepper.n_stages;
  const double delta = stage_phi_delta_(stage);
  const double whole_delta = stage_phi_delta_(n_stages);
  const bool last = stage + 1 == n_stages;
  const bool propagates = delta != 0.0;
  const bool reuse = propagates && crystal_held_delta_ == delta;
  const bool overwritten = last && whole_delta != delta;
  const bool store = propagates && !reuse && !overwritten &&
                     (crystal_lossless_on_mask() || delta == whole_delta);
  const bool step =
      last && (overwritten || !propagates) && crystal_held_delta_ != whole_delta;
  double after = crystal_held_delta_;
  if (store)
    after = delta;
  if (last)
    after = whole_delta;
  return {.delta = delta,
          .whole_delta = whole_delta,
          .reuse = reuse,
          .store = store,
          .step = step,
          .after = after};
}

// Whether D's real part is exactly zero at every sample of M, found once from the
// operator's host rows (D is set once, at setup).
bool GeneralWorkspace::crystal_lossless_on_mask() {
  if (crystal_lossless_ < 0) {
    const auto admitted = column_mask();
    bool lossless = true;
    for (std::size_t column = 0; column < problem_.n_columns() && lossless; ++column) {
      const unsigned char* row = admitted.row(column);
      for (std::size_t omega = 0; omega < problem_.dims.n_omega; ++omega)
        lossless =
            lossless && (row[omega] == 0U || crystal_phi_(column, omega).real() == 0.0);
    }
    crystal_lossless_ = lossless ? 1 : 0;
  }
  return crystal_lossless_ == 1;
}

// The host tiles of the stage input, with or without the absorber volumes.
void GeneralWorkspace::crystal_tile_input(const std::size_t stage, const double dz,
                                          const bool absorbing) {
  const auto n_stages = problem_.stepper.n_stages;
  const CrystalHeld held = crystal_held(stage);
  const double scale = crystal_->inverse_area_count();
  const auto synthesis = crystal_->synthesis(current_, scale);
  crystal_tiles(absorbing ? "solprop_native.crystal.stage_input_absorbing"
                          : "solprop_native.crystal.stage_input",
                execution_space_, problem_.spatial.n_x * problem_.spatial.n_y,
                crystal_->live_bins(),
                CrystalTileInput{.current = current_,
                                 .phi = crystal_phi_,
                                 .whole = whole_propagator_,
                                 .stages = stages_,
                                 .tableau = tableau_,
                                 .admitted = column_mask(),
                                 .field_map = synthesis.field_map,
                                 .cells = synthesis.cells,
                                 .absorber = absorbing ? crystal_->absorber_cells()
                                                       : CrystalCells{},
                                 .n_omega = problem_.dims.n_omega,
                                 .n_previous = stage,
                                 .row = stage,
                                 .n_stages = n_stages,
                                 .dz = dz,
                                 .scale = scale,
                                 .delta = held.delta,
                                 .whole_delta = held.whole_delta,
                                 .reuse = held.reuse,
                                 .store = held.store,
                                 .step = held.step,
                                 .absorbing = absorbing});
  crystal_held_delta_ = held.after;
}

// The host tiles of the finish, with or without the in-stage term, and with
// `accumulate` the stage's weighted sums beside it.
void GeneralWorkspace::crystal_tile_finish(const std::size_t stage,
                                           const bool absorbing,
                                           const bool accumulate) {
  const double delta = stage_phi_delta_(stage);
  const bool reuse =
      delta != 0.0 && crystal_held_delta_ == delta && crystal_lossless_on_mask();
  const auto projection = crystal_->projection(ComplexView2{});
  crystal_tiles(
      absorbing ? "solprop_native.crystal.finish_absorbing"
                : "solprop_native.crystal.finish",
      execution_space_, problem_.spatial.n_x * problem_.spatial.n_y,
      crystal_->live_bins(),
      CrystalTileFinish{.stages = stages_,
                        .phi = reuse ? whole_propagator_ : crystal_phi_,
                        .prefactor = crystal_prefactor_,
                        .window = omega_window_,
                        .admitted = column_mask(),
                        .field_map = projection.field_map,
                        .cells = projection.cells,
                        .term = absorbing ? crystal_->absorber_cells() : CrystalCells{},
                        .n_omega = problem_.dims.n_omega,
                        .stage = stage,
                        .solution = solution_,
                        .error = error_,
                        .reuse = reuse,
                        .delta = -delta,
                        .weight = problem_.stepper.solution_weights[stage],
                        .error_weight = problem_.stepper.error_weights[stage],
                        .absorbing = absorbing,
                        .accumulate = accumulate});
}
#endif

// With an in-stage absorber (a node collar, or the temporal absorber inside each stage)
// the absorbing pair runs, and the term beside the node pass; otherwise the pair
// without it, whose kernels the term does not touch.
void GeneralWorkspace::evaluate_crystal_stage(const std::size_t stage, const double dz,
                                              const bool accumulate) {
#if !defined(KOKKOS_ENABLE_CUDA) && !defined(KOKKOS_ENABLE_HIP)
  // A host's tiles, unless the scalar switch asks for the element kernels; the finish
  // accumulates the stage's sums as it writes the row.
  if (!crystal_scalar_propagators_) {
    const bool absorbing = crystal_->in_stage_temporal() || crystal_->collar();
    crystal_tile_input(stage, dz, absorbing);
    crystal_->evaluate();
    if (absorbing)
      crystal_->evaluate_absorber();
    crystal_tile_finish(stage, absorbing, accumulate);
    return;
  }
  // The element kernels write the whole propagator at every sample, the step's: the
  // tiles' record of it no longer holds.
  crystal_held_delta_ = Kokkos::Experimental::quiet_NaN_v<double>;
  if (crystal_->in_stage_temporal() || crystal_->collar()) {
    crystal_stage_input_absorbing(stage, dz);
    crystal_->evaluate();
    crystal_->evaluate_absorber();
    crystal_finish_absorbing(stage);
  } else {
    crystal_stage_input(stage, dz);
    crystal_->evaluate();
    crystal_finish(stage);
  }
#else
  // A device's team-scratch tiles over the live bins; the finish accumulates the
  // stage's sums as it writes the row.
  const bool absorbing = crystal_->in_stage_temporal() || crystal_->collar();
  crystal_device_input(stage, dz, absorbing);
  crystal_->evaluate();
  if (absorbing)
    crystal_->evaluate_absorber();
  crystal_device_finish(stage, absorbing, accumulate);
#endif
#if !defined(KOKKOS_ENABLE_CUDA) && !defined(KOKKOS_ENABLE_HIP)
  // The element kernels' sums (the host's scalar switch), in a pass of their own.
  if (!accumulate)
    return;
  const auto stages = stages_;
  const auto solution = solution_;
  const auto error = error_;
  const double weight = problem_.stepper.solution_weights[stage];
  const double error_weight = problem_.stepper.error_weights[stage];
  general::cartesian_for(
      "solprop_native.crystal.accumulate_stage", execution_space_, problem_.n_columns(),
      problem_.dims.n_omega,
      KOKKOS_LAMBDA(const std::size_t column, const std::size_t omega) {
        const Complex value = stages(stage, column, omega);
        if (stage == 0) {
          solution(column, omega) = weight * value;
          error(column, omega) = error_weight * value;
        } else {
          solution(column, omega) += weight * value;
          error(column, omega) += error_weight * value;
        }
      });
#endif
}
