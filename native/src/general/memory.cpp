// SPDX-FileCopyrightText: 2026 John C. Travers and contributors
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The platform queries behind memory.hpp: heap_bytes reads the allocator's bytes in
// use (malloc_zone_statistics on macOS, glibc's mallinfo2 found at run time, zero
// elsewhere), device_free_bytes the CUDA or HIP runtime's free memory (zero on a host
// build), which `free_device_bytes` (general_state.hpp) gives the bindings.

#include "memory.hpp"

#include "solprop_native/general/general_state.hpp"

#include <Kokkos_Core.hpp>

#include <cstddef>
#include <stdexcept>

#ifdef KOKKOS_ENABLE_CUDA
#include <cuda_runtime.h>
#elif defined(KOKKOS_ENABLE_HIP)
#include <hip/hip_runtime.h>
#endif
#ifdef __APPLE__
#include <malloc/malloc.h>
#elif defined(__GLIBC__)
#include <dlfcn.h>
#endif

namespace solprop_native::general {

std::size_t heap_bytes() {
#ifdef __APPLE__
  malloc_statistics_t statistics{};
  malloc_zone_statistics(nullptr, &statistics);
  return statistics.size_in_use;
#elif defined(__GLIBC__)
  // mallinfo2 is glibc 2.33 or later; a wheel built against an older glibc (the
  // manylinux_2_28 baseline) finds it at run time when the system provides it. Its
  // layout is ten size_t counters, in glibc's declared order.
  struct Mallinfo2 {
    std::size_t arena, ordblks, smblks, hblks, hblkhd, usmblks, fsmblks, uordblks,
        fordblks, keepcost;
  };
  using Query = Mallinfo2 (*)();
  static const auto query = reinterpret_cast<Query>(dlsym(RTLD_DEFAULT, "mallinfo2"));
  if (query == nullptr)
    return 0;
  const auto statistics = query();
  return statistics.uordblks + statistics.hblkhd;
#else
  // Neither allocator interface exists (musl, Windows): the ledger row then measures
  // nothing, and construction must still succeed.
  return 0;
#endif
}
std::size_t device_free_bytes() {
#ifdef KOKKOS_ENABLE_CUDA
  std::size_t available{}, total{};
  if (cudaMemGetInfo(&available, &total) != cudaSuccess)
    throw std::runtime_error("cudaMemGetInfo failed reading the device's free memory");
  return available;
#elif defined(KOKKOS_ENABLE_HIP)
  std::size_t available{}, total{};
  if (hipMemGetInfo(&available, &total) != hipSuccess)
    throw std::runtime_error("hipMemGetInfo failed reading the device's free memory");
  return available;
#else
  return 0;
#endif
}

} // namespace solprop_native::general

namespace solprop_native {

std::size_t free_device_bytes() { return general::device_free_bytes(); }

} // namespace solprop_native
