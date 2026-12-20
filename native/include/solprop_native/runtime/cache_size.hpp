// SPDX-FileCopyrightText: 2026 John C. Travers and contributors
//
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

// One core's share of the level-2 cache, read from the operating system once: the
// size a host kernel that keeps a working set per thread fits that set to (the crystal
// node pass's blocks, crystal.hpp). Plan-time code only.
//
// Functions: `core_l2_bytes`; the constant `fallback_core_l2_bytes`.

#include <cstddef>

namespace solprop_native {

/** The size taken where the system names no level-2 cache: 512 KiB, the per-core L2 of
    AMD Zen 2 to Zen 4, between the 256 KiB of older Intel cores and the 1 to 2 MiB of
    recent ones, so that a working set fitted to it fits on most cores. */
inline constexpr std::size_t fallback_core_l2_bytes = std::size_t{512} * 1024;

/**
 * One core's share of the level-2 cache, in bytes, read once and kept for the process.
 *
 * - Linux: `/sys/devices/system/cpu/cpu0/cache/index*` (the level-2 data or unified
 *   cache), divided by the cores that share it (its `shared_cpu_list` over the threads
 *   of a core, `thread_siblings_list`); otherwise glibc's
 *   `sysconf(_SC_LEVEL2_CACHE_SIZE)`, the whole cache, an overestimate where a cluster
 *   of cores shares it (four Intel E-cores share one L2).
 * - macOS: the performance cores' `hw.perflevel0.l2cachesize` over
 *   `hw.perflevel0.cpusperl2` (Apple silicon shares an L2 per cluster), otherwise
 *   `hw.l2cachesize`.
 * - Windows: the first level-2 data or unified cache that
 *   `GetLogicalProcessorInformation` lists, over the cores that share it.
 *
 * `fallback_core_l2_bytes` where none of these answers.
 */
[[nodiscard]] std::size_t core_l2_bytes();

} // namespace solprop_native
