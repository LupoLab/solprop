// SPDX-FileCopyrightText: 2026 John C. Travers and contributors
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The crystal route's absorbed-energy account (solprop SEP 8 section 6.5): the node
// collar's and the temporal absorber's powers of a state, their trapezoid over each
// accepted step and, under the split, the energy the split takes. The finish is the
// accept on native (no rejected trial reaches it), so the account commits in the
// finish's hooks; the launch's hook starts it again at every load. Not built yet: the
// account cannot be kept, its readings refuse by name, and the hooks do nothing.
//
// Part of statistics.cpp's translation unit (included there, in place; never
// compiled alone).

// The account's own numbers and scratch (none yet).
struct CrystalAccountPart {};

void GeneralWorkspace::allocate_crystal_account() {}

void GeneralWorkspace::crystal_account_bind(const bool kept) {
  if (kept)
    refuse_crystal_part("the crystal route's absorbed-energy account");
}

void GeneralWorkspace::crystal_account_launch() {}

void GeneralWorkspace::crystal_account_end(const double /*dz*/,
                                           const ComplexView2& /*state*/) {}

void GeneralWorkspace::crystal_account_split_before(const ComplexView2& /*state*/) {}

void GeneralWorkspace::crystal_account_split_off_mask() {}

void GeneralWorkspace::crystal_account_split_after(const ComplexView2& /*state*/) {}

std::array<double, 2>
GeneralWorkspace::crystal_absorber_powers(const ComplexView2& /*state*/) {
  refuse_crystal_part("the crystal route's absorbed-energy account");
}

std::array<double, 2> GeneralWorkspace::crystal_absorbed_energy() const {
  refuse_crystal_part("the crystal route's absorbed-energy account");
}

CrystalAccount GeneralWorkspace::crystal_account() const {
  refuse_crystal_part("the crystal route's absorbed-energy account");
}

std::size_t GeneralWorkspace::crystal_account_bytes() const { return 0; }
