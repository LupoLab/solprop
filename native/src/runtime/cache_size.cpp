// SPDX-FileCopyrightText: 2026 John C. Travers and contributors
//
// SPDX-License-Identifier: GPL-3.0-or-later

// One core's share of the level-2 cache (cache_size.hpp), from the operating system.

#include "solprop_native/runtime/cache_size.hpp"

#include <cstddef>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <bit>
#include <vector>

#include <windows.h>
#elif defined(__APPLE__)
#include <cstdint>

#include <sys/sysctl.h>
#include <sys/types.h>
#else
#include <fstream>
#include <string>

#include <unistd.h>
#endif

namespace solprop_native {
namespace {

#ifdef _WIN32
std::size_t read_l2() {
  DWORD length = 0;
  GetLogicalProcessorInformation(nullptr, &length);
  if (length == 0)
    return 0;
  std::vector<SYSTEM_LOGICAL_PROCESSOR_INFORMATION> table(
      length / sizeof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION));
  if (GetLogicalProcessorInformation(table.data(), &length) == FALSE)
    return 0;
  // A core's logical processors, to count the cores a cache's mask spans.
  ULONG_PTR threads_of_a_core = 0;
  for (const auto& entry : table)
    if (entry.Relationship == RelationProcessorCore) {
      threads_of_a_core = entry.ProcessorMask;
      break;
    }
  const auto per_core =
      std::popcount(static_cast<unsigned long long>(threads_of_a_core));
  for (const auto& entry : table) {
    if (entry.Relationship != RelationCache || entry.Cache.Level != 2 ||
        (entry.Cache.Type != CacheData && entry.Cache.Type != CacheUnified))
      continue;
    const auto sharing =
        std::popcount(static_cast<unsigned long long>(entry.ProcessorMask));
    const auto cores = per_core > 0 && sharing >= per_core ? sharing / per_core : 1;
    return static_cast<std::size_t>(entry.Cache.Size) / static_cast<std::size_t>(cores);
  }
  return 0;
}
#elif defined(__APPLE__)
std::size_t sysctl_value(const char* name) {
  // A 32- or 64-bit integer: a 32-bit one fills the low half on these little-endian
  // machines.
  std::uint64_t value = 0;
  std::size_t size = sizeof(value);
  if (sysctlbyname(name, &value, &size, nullptr, 0) != 0)
    return 0;
  if (size == sizeof(std::uint32_t))
    value = static_cast<std::uint32_t>(value);
  return static_cast<std::size_t>(value);
}

std::size_t read_l2() {
  if (const auto cluster = sysctl_value("hw.perflevel0.l2cachesize"); cluster != 0) {
    const auto sharing = sysctl_value("hw.perflevel0.cpusperl2");
    return cluster / (sharing == 0 ? 1 : sharing);
  }
  return sysctl_value("hw.l2cachesize");
}
#else
// A sysfs list of CPUs ("0-3,8") counted.
std::size_t count_cpus(const std::string& list) {
  std::size_t count = 0;
  std::size_t at = 0;
  while (at < list.size()) {
    const auto comma = list.find(',', at);
    const auto item =
        list.substr(at, comma == std::string::npos ? std::string::npos : comma - at);
    at = comma == std::string::npos ? list.size() : comma + 1;
    if (item.empty())
      continue;
    const auto dash = item.find('-');
    try {
      if (dash == std::string::npos)
        count += 1;
      else
        count +=
            std::stoul(item.substr(dash + 1)) - std::stoul(item.substr(0, dash)) + 1;
    } catch (...) { // NOLINT(bugprone-empty-catch): a malformed list counts nothing
    }
  }
  return count;
}

std::string first_line(const std::string& path) {
  std::ifstream file(path);
  std::string line;
  std::getline(file, line);
  return line;
}

// One core's share of cpu0's level-2 cache from sysfs: its size divided by the cores
// in its `shared_cpu_list` (hardware threads of one core counted once); 0 if unknown.
std::size_t sysfs_l2(const std::size_t threads) {
  const std::string cpu = "/sys/devices/system/cpu/cpu0/";
  for (int index = 0; index < 8; ++index) {
    const auto base = cpu + "cache/index" + std::to_string(index) + "/";
    if (first_line(base + "level") != "2")
      continue;
    const auto type = first_line(base + "type");
    if (type != "Data" && type != "Unified")
      continue;
    // "512K" or "1M"; a plain number is bytes.
    const auto text = first_line(base + "size");
    std::size_t size = 0;
    try {
      std::size_t used = 0;
      size = std::stoul(text, &used);
      if (used < text.size() && text[used] == 'K')
        size *= 1024;
      else if (used < text.size() && text[used] == 'M')
        size *= std::size_t{1024} * 1024;
    } catch (...) { // NOLINT(bugprone-empty-catch): unreadable, so not known
      return 0;
    }
    const auto sharing = count_cpus(first_line(base + "shared_cpu_list"));
    const auto cores = threads > 0 && sharing >= threads ? sharing / threads : 1;
    return size / cores;
  }
  return 0;
}

std::size_t read_l2() {
  const std::string cpu = "/sys/devices/system/cpu/cpu0/";
  const auto threads = count_cpus(first_line(cpu + "topology/thread_siblings_list"));
  if (const auto share = sysfs_l2(threads); share != 0)
    return share;
#ifdef _SC_LEVEL2_CACHE_SIZE
  // glibc's figure is the whole cache, which a cluster of cores can share (four
  // Intel E-cores share one L2): an overestimate there, so only where sysfs does not
  // answer.
  if (const long size = sysconf(_SC_LEVEL2_CACHE_SIZE); size > 0)
    return static_cast<std::size_t>(size);
#endif
  return 0;
}
#endif

} // namespace

std::size_t core_l2_bytes() {
  static const std::size_t bytes = [] {
    const auto read = read_l2();
    return read == 0 ? fallback_core_l2_bytes : read;
  }();
  return bytes;
}

} // namespace solprop_native
