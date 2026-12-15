// SPDX-FileCopyrightText: 2026 John C. Travers and contributors
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The crystal route's absorbed-energy account (solprop SEP 8 section 6.6), the twin of
// the reference's `NumpyWorkspace` account (`_absorber_powers`, `finish`,
// `_hold_account`): the node collar's and the in-stage temporal absorber's powers of a
// state, their trapezoid over each accepted step and, under the split, the energy the
// split takes, its mask's part kept beside it.
//
// The finish is the accept on native (no rejected trial reaches it), so the account
// commits in the finish's hooks, with nothing held pending: a step's end powers on the
// state being finished, before its mask and split (`crystal_account_end`); under the
// split the masked energy before it, the energy off M after the factor and before the
// mask that ends it, and the finished state's energy and powers (the three split
// hooks). The launch's hook (`set_initial`) starts the account again at every load,
// from the loaded state's powers: a probe's read-back, undone by its reload, and an
// earlier run on the workspace leave nothing in it. So any later load, a probe's
// included, starts the account again: its record is read before one. A resumed
// start's record (`crystal_account_restore`, between the start's bind and its load)
// is the one exception: the start's launch continues it in place of zero, its start
// powers as recorded, and consumes it, as the reference's load does.
//
// Cost on a device, per accepted step while the account is kept: each power is the
// state's load into the absorber volumes (fenced), the channel's term and a reduction
// into a host value (a synchronisation); the step's end takes one a channel held
// in-stage, and under the split three host-synchronised energies follow (before it,
// off M, after it) and the finished state's powers again. Nothing runs while the
// account is not kept.
//
// Units and weights: a power is `-eps0 c sum_{c, j, b} w_c w_b Re(conj(a) T)` over the
// samples on the sample mask M, energy units per metre; `T` is the channel's term
// (`CrystalSource::evaluate_absorber`), which carries `-0.5 * rate`, so the factor is
// `eps0 c`, not the energy's `eps0 c / 2`; it is formed as `2 K` from the plan's
// `K = eps0 c / 2` (`crystal_weights`), a doubling exact in binary. `w_c` is the
// mode's column weight, `w_b` the plan's bin weights as given (`4 dt / n_t` inside the
// band's ends and `dt / n_t` at bins 0 and `n_omega - 1` on a field grid). An energy is
// `K sum w_c w_b |a|^2`, and the account's sums are energies: J/m^2, J/m or J by kind.
//
// Part of statistics.cpp's translation unit (included there, in place; never
// compiled alone).

// The account's own numbers: the committed account (`CrystalAccount`), under the
// split the masked energy before it and the energy off M of the split in progress,
// between its hooks, and a resumed start's record until the launch that continues it.
// Host doubles only, created by the bind that keeps the account.
struct CrystalAccountPart {
  CrystalAccount account;
  double split_before = 0.0;
  double split_off_mask = 0.0;
  std::optional<CrystalAccount> restored;
};

namespace {

// The account's input (`crystal_absorber_powers`): at each (node, bin) both branches
// of the state times `scale` (`1 / (n_x n_y)`) into the absorber volumes: the write of
// the absorbing stage input without the stage's arithmetic, so that the term sees the
// laboratory amplitudes a stage's term would. Every sample, on M or not: the term is
// masked where the power is summed.
struct CrystalAccountLoad {
  ComplexView2 state;
  CrystalCells cells;
  double scale{};

  KOKKOS_INLINE_FUNCTION void operator()(const std::size_t node,
                                         const std::size_t omega) const {
    for (std::size_t j = 0; j < crystal_branches; ++j)
      cells(j, omega, node) = scale * state(node * crystal_branches + j, omega);
  }
};

// One sample's term of a channel's power, before `-eps0 c`: on M, `w_c w_b Re(conj(a)
// T)`, `a` the state's sample (flat column `mode * 2 + branch`) and `T` the term in the
// absorber volumes at its branch, bin and stored column (`cells(j, omega, mode)`); off
// M nothing, where the reference's term is zero.
struct CrystalAccountPower {
  ComplexView2 state;
  CrystalCells term;
  ColumnMask admitted;
  ConstRealView column_weight, bin_weight;
  std::size_t n_omega{};

  KOKKOS_INLINE_FUNCTION void operator()(const std::size_t sample, double& sum) const {
    const std::size_t column = sample / n_omega;
    const std::size_t omega = sample - column * n_omega;
    if (admitted(column, omega) == 0U)
      return;
    const std::size_t mode = column / crystal_branches;
    const Complex value = state(column, omega);
    const Complex taken = term(column - mode * crystal_branches, omega, mode);
    const double inner = value.real() * taken.real() + value.imag() * taken.imag();
    sum += column_weight(mode) * bin_weight(omega) * inner;
  }
};

// One sample's term of the state's energy on M, before `K`: `w_c w_b |a|^2` where the
// sample is admitted. The split's hook receives the state before the mask, and the
// split takes from the masked state.
struct CrystalOnMaskEnergy {
  ComplexView2 state;
  ColumnMask admitted;
  ConstRealView column_weight, bin_weight;
  std::size_t n_omega{};

  KOKKOS_INLINE_FUNCTION void operator()(const std::size_t sample, double& sum) const {
    const std::size_t column = sample / n_omega;
    const std::size_t omega = sample - column * n_omega;
    if (admitted(column, omega) == 0U)
      return;
    const Complex value = state(column, omega);
    const double power = value.real() * value.real() + value.imag() * value.imag();
    sum += column_weight(column / crystal_branches) * bin_weight(omega) * power;
  }
};

// One sample's term of the absorber volumes' energy off M, before `K`: `w_c w_b |v|^2`
// where the sample is not admitted, `v` the volumes' value at its branch, bin and
// stored column, in the state's units: what the mask that ends a split removes.
struct CrystalOffMaskEnergy {
  CrystalCells cells;
  ColumnMask admitted;
  ConstRealView column_weight, bin_weight;
  std::size_t n_omega{};

  KOKKOS_INLINE_FUNCTION void operator()(const std::size_t sample, double& sum) const {
    const std::size_t column = sample / n_omega;
    const std::size_t omega = sample - column * n_omega;
    if (admitted(column, omega) != 0U)
      return;
    const std::size_t mode = column / crystal_branches;
    const Complex value = cells(column - mode * crystal_branches, omega, mode);
    const double power = value.real() * value.real() + value.imag() * value.imag();
    sum += column_weight(mode) * bin_weight(omega) * power;
  }
};

// The sum of `term` over `samples` samples, fenced: a host double.
template <class Term>
double account_sum(const char* label, const ExecutionSpace& execution,
                   const std::size_t samples, const Term& term) {
  double sum = 0.0;
  launch::parallel_reduce(
      label, Kokkos::RangePolicy<ExecutionSpace>(execution, 0, samples), term, sum);
  execution.fence("solprop_native crystal account sum");
  return sum;
}

} // namespace

void GeneralWorkspace::crystal_account_bind(const bool kept) {
  if (!kept) {
    crystal_account_.reset();
    return;
  }
  if (!crystal_)
    refuse_crystal_part("the crystal route's absorbed-energy account");
  // The launch reads the powers with the plan's weights, bound before this.
  require_crystal_weights();
  if (!crystal_account_)
    crystal_account_ = std::make_shared<CrystalAccountPart>();
  *crystal_account_ = CrystalAccountPart{};
}

void GeneralWorkspace::crystal_account_launch() {
  auto& part = *crystal_account_;
  // A resumed start's record is taken once: this launch continues it, and any later
  // one (a probe's reload, the next run's) starts again at zero.
  const std::optional<CrystalAccount> restored = part.restored;
  part = CrystalAccountPart{};
  if (restored) {
    // The record's start powers, not the loaded state's: the account continues
    // exactly as the run that wrote it would have (the reference's load).
    part.account = *restored;
    return;
  }
  part.account.start_powers = crystal_absorber_powers(current_);
}

// A resumed start's record (solprop SEP 8 section 6.6), kept for the launch of the
// load that follows. A start that keeps no account ignores it, as the reference's
// workspace ignores a record its run keeps no account for; the next bind clears one
// that no launch took.
void GeneralWorkspace::crystal_account_restore(const CrystalAccount& account) {
  if (!crystal_)
    refuse_crystal_part("a resumed start's absorbed-energy account record");
  if (crystal_account_)
    crystal_account_->restored = account;
}

void GeneralWorkspace::crystal_account_end(const double dz, const ComplexView2& state) {
  auto& account = crystal_account_->account;
  const auto end = crystal_absorber_powers(state);
  // The trapezoid over this step, with its own length, from the last committed state's
  // powers to this state's, before its mask and split.
  account.node_collar += 0.5 * dz * (account.start_powers[0] + end[0]);
  account.temporal += 0.5 * dz * (account.start_powers[1] + end[1]);
  // Without a split the finished state is this one masked, and a stage leaves nothing
  // off M: its powers open the next step as they closed this one, with no second
  // evaluation. Under the split they are the finished state's (`split_after`).
  if (!problem_.absorber.split_step)
    account.start_powers = end;
}

void GeneralWorkspace::crystal_account_split_before(const ComplexView2& state) {
  const auto n_omega = problem_.dims.n_omega;
  crystal_account_->split_before =
      crystal_intensity_factor_ *
      account_sum("solprop_native.crystal.on_mask_energy", execution_space_,
                  problem_.n_columns() * n_omega,
                  CrystalOnMaskEnergy{.state = state,
                                      .admitted = column_mask(),
                                      .column_weight = crystal_column_weights_,
                                      .bin_weight = crystal_bin_weights_,
                                      .n_omega = n_omega});
}

void GeneralWorkspace::crystal_account_split_off_mask() {
  const auto n_omega = problem_.dims.n_omega;
  crystal_account_->split_off_mask =
      crystal_intensity_factor_ *
      account_sum("solprop_native.crystal.off_mask_energy", execution_space_,
                  problem_.n_columns() * n_omega,
                  CrystalOffMaskEnergy{.cells = crystal_->absorber_cells(),
                                       .admitted = column_mask(),
                                       .column_weight = crystal_column_weights_,
                                       .bin_weight = crystal_bin_weights_,
                                       .n_omega = n_omega});
}

void GeneralWorkspace::crystal_account_split_after(const ComplexView2& state) {
  auto& part = *crystal_account_;
  // The split's removal is the real signal's energy difference, the mask's part
  // included; that part is kept beside it for the record.
  part.account.temporal += part.split_before - crystal_energy(state);
  part.account.mask_after_split += part.split_off_mask;
  part.account.start_powers = crystal_absorber_powers(state);
}

std::array<double, 2>
GeneralWorkspace::crystal_absorber_powers(const ComplexView2& state) {
  if (!crystal_)
    refuse_crystal_part("the crystal route's absorbed-energy account");
  std::array<double, 2> powers{};
  const std::array held{crystal_->collar(), crystal_->in_stage_temporal()};
  if (!held[0] && !held[1])
    return powers;
  require_crystal_weights();
  const auto n_omega = problem_.dims.n_omega;
  const auto cells = crystal_->absorber_cells();
  constexpr std::array channels{AbsorberChannel::node_collar,
                                AbsorberChannel::temporal};
  for (std::size_t channel = 0; channel < channels.size(); ++channel) {
    // A channel the problem does not hold is exactly zero, with no evaluation.
    if (!held[channel])
      continue;
    general::cartesian_for("solprop_native.crystal.account_load", execution_space_,
                           problem_.spatial.n_x * problem_.spatial.n_y, n_omega,
                           CrystalAccountLoad{.state = state,
                                              .cells = cells,
                                              .scale = crystal_->inverse_area_count()});
    execution_space_.fence("solprop_native crystal account load");
    crystal_->evaluate_absorber(channels[channel]);
    // -eps0 c = -2 K.
    powers[channel] =
        -2.0 * crystal_intensity_factor_ *
        account_sum("solprop_native.crystal.account_power", execution_space_,
                    problem_.n_columns() * n_omega,
                    CrystalAccountPower{.state = state,
                                        .term = cells,
                                        .admitted = column_mask(),
                                        .column_weight = crystal_column_weights_,
                                        .bin_weight = crystal_bin_weights_,
                                        .n_omega = n_omega});
    ++crystal_counters_.account_terms;
  }
  return powers;
}

std::array<double, 2> GeneralWorkspace::crystal_absorbed_energy() const {
  const auto account = crystal_account();
  return {account.node_collar, account.temporal};
}

CrystalAccount GeneralWorkspace::crystal_account() const {
  if (!crystal_)
    refuse_crystal_part("the crystal route's absorbed-energy account");
  if (!crystal_account_)
    throw std::logic_error(
        "the crystal route's absorbed-energy account is not kept: no statistics plan "
        "of the run holds absorbed_energy");
  return crystal_account_->account;
}

std::size_t GeneralWorkspace::crystal_account_bytes() const {
  return crystal_account_ ? sizeof(CrystalAccountPart) : 0;
}
