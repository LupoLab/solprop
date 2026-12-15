// SPDX-FileCopyrightText: 2026 John C. Travers and contributors
//
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

// The backend's top-level kernel dispatches (`solprop_native::launch`): `parallel_for`,
// `parallel_reduce` and `parallel_scan` with Kokkos's signatures, which on a device
// build pass a small functor as the kernel's argument (`policy_for`,
// `reduce_policy_for`), record a launch in the calling thread's graph region
// (`graph.hpp`), and stop the region for a reduction or a scan. The note on the
// namespace below gives the measured reason.

#include "solprop_native/runtime/graph.hpp"

#include <Kokkos_Core.hpp>

#include <cstddef>
#include <type_traits>
#include <utility>

/** The backend's top-level dispatches: `Kokkos::parallel_for`, `parallel_reduce` and
    `parallel_scan`, with the kernel's functor passed as its launch argument on a
   device.

    Kokkos's HIP backend copies a functor of 512 bytes to 32 kB into constant memory
    before its launch, through a host-to-device copy (a blit kernel on an AMD Instinct
    device) behind an event wait for the previous such launch, so that the host cannot
    queue a kernel ahead of one still reading the buffer. Most of a trial's kernels
    capture that much, and on an AMD Instinct MI325X these waits and blits left the
    device idle between kernels of a few microseconds. With
    `WorkItemProperty::HintLightWeight` a functor under the 4 kB kernel-argument limit
    goes as the kernel's argument instead, which needs neither. A functor near the limit
    keeps Kokkos's choice: above it a light-weight launch would stage the functor in
    global memory behind a stream synchronisation. CUDA builds that pass functors as
    grid constants already launch this way, and the hint changes nothing there. Host
    builds dispatch exactly as Kokkos does. */
namespace solprop_native::launch {

/** The largest functor given the light-weight hint, in bytes: the 4 kB argument limit
    less room for the policy and the dispatch's own members. */
inline constexpr std::size_t argument_functor_limit = 3840;

/** `policy`, hinted light-weight on a device build when `Functor` fits as an argument.
 */
template <typename Functor, typename Policy>
[[nodiscard]] auto policy_for(const Policy& policy) {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
  if constexpr (Kokkos::is_execution_policy_v<Policy> &&
                sizeof(Functor) <= argument_functor_limit)
    return Kokkos::Experimental::require(
        policy, Kokkos::Experimental::WorkItemProperty::HintLightWeight);
  else
    return policy;
#else
  return policy;
#endif
}

template <typename Label, typename Policy, typename Functor>
void parallel_for(const Label& label, const Policy& policy, const Functor& functor) {
  if constexpr (graph::available) {
    // A device graph region records the launch (`graph::Region`).
    if (graph::Region::current() != nullptr) {
      graph::parallel_for(label, policy_for<Functor>(policy), functor);
      return;
    }
  }
  Kokkos::parallel_for(label, policy_for<Functor>(policy), functor);
}

/** The policy of a reduction: as `policy_for`, but on HIP only for a plain
    `RangePolicy`, which takes launch bounds of 256 threads besides. Kokkos's HIP
    backend gives a light-weight range reduction its largest block, 1024 threads, where
    it otherwise prefers 256: on the few thousand elements of a single-mode trial that
    left three of the device's compute units to do the work. */
template <typename Functor, typename Policy>
[[nodiscard]] auto reduce_policy_for(const Policy& policy) {
#ifdef KOKKOS_ENABLE_HIP
  if constexpr (Kokkos::is_execution_policy_v<Policy>) {
    using Space = typename Policy::execution_space;
    if constexpr (std::is_same_v<Policy, Kokkos::RangePolicy<Space>> &&
                  sizeof(Functor) <= argument_functor_limit)
      return Kokkos::RangePolicy<
          Space, Kokkos::LaunchBounds<256, 1>,
          Kokkos::Experimental::WorkItemProperty::HintLightWeight_t>(
          policy.space(), policy.begin(), policy.end());
    // The same bounds for a range over a whole state (`WideRangePolicy`).
    else if constexpr (std::is_same_v<Policy,
                                      Kokkos::RangePolicy<
                                          Space, Kokkos::IndexType<std::int64_t>>> &&
                       sizeof(Functor) <= argument_functor_limit)
      return Kokkos::RangePolicy<
          Space, Kokkos::IndexType<std::int64_t>, Kokkos::LaunchBounds<256, 1>,
          Kokkos::Experimental::WorkItemProperty::HintLightWeight_t>(
          policy.space(), policy.begin(), policy.end());
    else
      return policy;
  } else {
    return policy;
  }
#else
  return policy_for<Functor>(policy);
#endif
}

template <typename Label, typename Policy, typename Functor, typename... Results>
void parallel_reduce(const Label& label, const Policy& policy, const Functor& functor,
                     Results&&... results) {
  // Kokkos's reduction scratch may move: no device graph holds a reduction.
  if constexpr (graph::available)
    graph::unrecordable();
  Kokkos::parallel_reduce(label, reduce_policy_for<Functor>(policy), functor,
                          std::forward<Results>(results)...);
}

template <typename Label, typename Policy, typename Functor, typename... Results>
void parallel_scan(const Label& label, const Policy& policy, const Functor& functor,
                   Results&&... results) {
  if constexpr (graph::available)
    graph::unrecordable();
  Kokkos::parallel_scan(label, policy_for<Functor>(policy), functor,
                        std::forward<Results>(results)...);
}

} // namespace solprop_native::launch
