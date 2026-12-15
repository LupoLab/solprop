// SPDX-FileCopyrightText: 2026 John C. Travers and contributors
//
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

// Setup-time checks and copies of a problem's host data, shared by the units that build
// a workspace's views: extents and their size arithmetic (`require_extent`,
// `checked_product`, `checked_sum`, `require_allocation`), finiteness (`finite`), and
// one copy of a host vector into a view (`upload`, through `graph::deep_copy`, and
// `upload_unmirrored` for a large table). Host code, run before any step.

#include "solprop_native/runtime/execution.hpp"
#include "solprop_native/runtime/graph.hpp"

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace solprop_native {

inline void require_extent(const std::size_t actual, const std::size_t expected,
                           const char* name) {
  if (actual != expected)
    throw std::invalid_argument(std::string(name) + " has the wrong extent");
}

inline std::size_t checked_product(const std::size_t left, const std::size_t right,
                                   const char* name) {
  if (left != 0 && right > std::numeric_limits<std::size_t>::max() / left)
    throw std::length_error(std::string(name) + " extent overflows size_t");
  return left * right;
}

inline std::size_t checked_sum(const std::size_t left, const std::size_t right,
                               const char* name) {
  if (right > std::numeric_limits<std::size_t>::max() - left)
    throw std::length_error(std::string(name) + " extent overflows size_t");
  return left + right;
}

inline void require_allocation(const std::size_t elements,
                               const std::size_t element_bytes, const char* name) {
  static_cast<void>(checked_product(elements, element_bytes, name));
}

template <class Value> bool finite(const std::vector<Value>& values) {
  return std::all_of(values.begin(), values.end(), [](const Value& value) {
    if constexpr (std::is_same_v<Value, Complex>)
      return std::isfinite(value.real()) && std::isfinite(value.imag());
    else
      return std::isfinite(value);
  });
}

template <class View, class Value>
void upload(const ExecutionSpace& execution, const View& destination,
            const std::vector<Value>& source) {
  auto mirror = Kokkos::create_mirror_view(destination);
  auto* data = mirror.data();
  for (std::size_t index = 0; index < source.size(); ++index)
    data[index] = source[index];
  graph::deep_copy(execution, destination, mirror);
}

/** `upload` for a large table, of the view's own element type and layout: on a device
    build the copy reads the vector's storage through an unmanaged host view, where
    `upload`'s mirror would be a second host array the size of the table, alive beside
    the vector until the copy ends. The copy is fenced before returning, so the vector
    may be released at once. A view the host can reach is filled by `upload`, its
    mirror the view itself. */
template <class View, class Value>
void upload_unmirrored(const ExecutionSpace& execution, const View& destination,
                       const std::vector<Value>& source) {
  static_assert(std::is_same_v<typename View::non_const_value_type, Value>,
                "an unmirrored upload copies storage as it is");
  if (destination.size() != source.size())
    throw std::invalid_argument("fixed problem array has the wrong extent");
  if constexpr (Kokkos::SpaceAccessibility<Kokkos::HostSpace,
                                           typename View::memory_space>::accessible) {
    upload(execution, destination, source);
  } else {
    // The host view borrows the destination's layout: a padded or strided destination
    // would make it read past the vector.
    if (!destination.span_is_contiguous() || destination.span() != source.size())
      throw std::invalid_argument("an unmirrored upload needs an unpadded destination");
    const Kokkos::View<typename View::const_data_type, typename View::array_layout,
                       Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>
        host(source.data(), destination.layout());
    graph::deep_copy(execution, destination, host);
    execution.fence("solprop_native unmirrored upload");
  }
}

} // namespace solprop_native
