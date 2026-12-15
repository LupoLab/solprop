// SPDX-FileCopyrightText: 2026 John C. Travers and contributors
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The crystal route's low-storage march (solprop SEP 8 section 11, the twin of the
// reference's `NumpyLowStorage._step` on the crystal's source): a pass's laboratory
// input synthesised to the node pass's three components, the node pass, and the fold
// of its source into the march's registers; and the step's held flow, a constant
// operator's table `exp(h_t D / 2)`. `low_storage_step` and `low_storage_flows_formed`
// dispatch here for a crystal problem; neither is built yet, and each refuses by name
// rather than compute.
//
// Part of trial.cpp's translation unit (included there, in order; never
// compiled alone).

void GeneralWorkspace::crystal_low_storage_pass(const std::size_t /*pass*/,
                                                const double /*dz*/) {
  throw std::logic_error("the crystal's low-storage pass is not built");
}

void GeneralWorkspace::crystal_low_storage_flows(const bool /*rebuild*/) {
  throw std::logic_error("the crystal's low-storage pass is not built");
}
