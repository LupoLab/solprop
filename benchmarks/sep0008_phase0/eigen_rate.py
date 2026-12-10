# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Measure the batched eigenproblem rate of ``forward_branches`` (SEP 8 section 6.8).

Translation solves one 4x4 eigenproblem per sample of the domain, from about 5e5
samples (line) to 1.3e8 (large Cartesian). This times
:func:`solprop.crystal.forward_branches` on tiles of 1e4, 1e5 and 1e6 samples of a
rotated biaxial crystal with mild dispersion, at random frequencies and oblique
transverse wavevectors (every sample its own permittivity, frequency and q, as a
translation tile is), and extrapolates linearly from the best rate.

For each call it records the wall time, the process CPU time (their ratio shows
whether more than one thread worked) and the load average before it, since the
machine may be shared. The memory a tile needs is measured on a small tile with
``tracemalloc`` and scaled before the largest one is attempted.

Run from the repository root::

    uv run --no-sync python -m benchmarks.sep0008_phase0.eigen_rate OUTPUT_DIRECTORY

It writes ``eigen_rate-<UTC time>.h5`` into OUTPUT_DIRECTORY (per-call timings, the
machine and NumPy build as attributes) and prints the table. About a minute
(27 s without the tiled run, measured on an Apple M5 Max).
Written by Claude (Opus 5.5) for SEP 8 Phase 0.
"""

import argparse
import ctypes
import json
import math
import os
import platform
import subprocess
import sys
import time
import tracemalloc

import numpy as np
import threadpoolctl

from benchmarks.sep0008_phase0.record import new_file, put
from solprop.constants import C
from solprop.crystal import CrystalOrientation, forward_branches

SIZES = (10_000, 100_000, 1_000_000)
REPEATS = 3
SEED = 20261210
SEPARATION_MARGIN = 1e-3
"""forward_branches' margin, in omega/c: a measurement value that refuses nothing
here (the forward and backward roots are about 3 omega/c apart)."""
OMEGA_0 = 2 * math.pi * C / 800e-9
PRINCIPAL = np.array([2.20, 2.40, 2.70])
"""Principal permittivities at OMEGA_0; each grows as 1 + 0.02 (omega/OMEGA_0)^2."""
TARGETS = (5e5, 1.3e8)
"""The sample counts of SEP 8 section 6.8: a line run and a large Cartesian one."""
TILED = (1_000_000, 250_000)
"""One run of 1e6 samples in calls of 2.5e5, to exercise the tiled path."""
MEMORY_LIMIT = 0.25
"""Largest fraction of the machine's memory one tile may take; else it is split."""


def samples(n, rng):
    """Return permittivity (n, 3, 3), omega, k_x and k_y of n random samples."""
    rotation = CrystalOrientation.from_wave_normal(0.7, 0.3, -0.4).rotation
    omega = OMEGA_0 * rng.uniform(0.6, 1.6, n)
    principal = PRINCIPAL[None, :] * (1 + 0.02 * (omega / OMEGA_0)[:, None] ** 2)
    permittivity = np.einsum("ia,na,ja->nij", rotation, principal, rotation)
    permittivity = 0.5 * (permittivity + np.swapaxes(permittivity, -1, -2))
    # Oblique q up to 0.4 of the vacuum wavenumber: every root stays propagating.
    radius = 0.4 * omega / C * np.sqrt(rng.uniform(0.0, 1.0, n))
    angle = rng.uniform(0.0, 2 * math.pi, n)
    return permittivity, omega, radius * np.cos(angle), radius * np.sin(angle)


def load():
    """Return the 1-minute load average, NaN where the platform has none (Windows)."""
    try:
        return os.getloadavg()[0]
    except AttributeError, OSError:
        return math.nan


def memory_bytes():
    """Return the machine's physical memory in bytes, or "unknown" if not readable.

    ``os.sysconf`` on Linux and macOS, ``GlobalMemoryStatusEx`` on Windows.
    """
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except AttributeError, ValueError, OSError:
        pass
    if sys.platform == "win32":

        class _MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("length", ctypes.c_ulong),
                ("memory_load", ctypes.c_ulong),
                ("total_physical", ctypes.c_ulonglong),
                ("available_physical", ctypes.c_ulonglong),
                ("total_page_file", ctypes.c_ulonglong),
                ("available_page_file", ctypes.c_ulonglong),
                ("total_virtual", ctypes.c_ulonglong),
                ("available_virtual", ctypes.c_ulonglong),
                ("available_extended_virtual", ctypes.c_ulonglong),
            ]

        status = _MemoryStatus()
        status.length = ctypes.sizeof(_MemoryStatus)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return int(status.total_physical)
    return "unknown"


def machine():
    """Return a description of the machine and the NumPy build."""

    def sysctl(name):
        try:
            return subprocess.run(
                ["sysctl", "-n", name], capture_output=True, text=True, check=True
            ).stdout.strip()
        except OSError, subprocess.CalledProcessError:
            return "unknown"

    processor = sysctl("machdep.cpu.brand_string")
    return {
        "processor": processor if processor != "unknown" else platform.processor(),
        "logical_cpus": os.cpu_count(),
        "performance_cores": sysctl("hw.perflevel0.physicalcpu"),
        "efficiency_cores": sysctl("hw.perflevel1.physicalcpu"),
        "memory_bytes": memory_bytes(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "numpy_config": np.show_config(mode="dicts"),
        "threadpools": threadpoolctl.threadpool_info(),
        "thread_environment": {
            key: os.environ.get(key, "unset")
            for key in (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
                "MKL_NUM_THREADS",
            )
        },
    }


def bytes_per_sample(rng):
    """Return the peak bytes per sample of one call, from a 1e4 tile."""
    arguments = samples(10_000, rng)
    tracemalloc.start()
    forward_branches(*arguments, separation_margin=SEPARATION_MARGIN)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return peak / 10_000


def time_tile(n, tile, rng):
    """Time forward_branches over n samples in calls of `tile`; return the records."""
    arguments = samples(n, rng)
    records = []
    for repeat in range(REPEATS):
        before = load()
        wall = time.perf_counter()
        cpu = time.process_time()
        for start in range(0, n, tile):
            forward_branches(
                *(a[start : start + tile] for a in arguments),
                separation_margin=SEPARATION_MARGIN,
            )
        wall = time.perf_counter() - wall
        cpu = time.process_time() - cpu
        records.append((n, tile, repeat, wall, cpu, before))
        print(
            f"  n = {n:>9,d} tile {tile:>9,d} repeat {repeat}: {wall:8.3f} s wall, "
            f"cpu/wall {cpu / wall:5.2f}, load {before:5.2f}"
        )
    return records


def report(description):
    """Print the machine, the NumPy build and its thread pools."""
    print(
        f"machine: {description['processor']}, {description['logical_cpus']} "
        f"logical CPUs ({description['performance_cores']} P + "
        f"{description['efficiency_cores']} E), NumPy {description['numpy']}"
    )
    build = description["numpy_config"]["Build Dependencies"]
    print(
        f"  BLAS {build['blas']['name']}, LAPACK {build['lapack']['name']}; "
        f"{len(description['threadpools'])} thread pools seen by threadpoolctl"
    )
    for pool in description["threadpools"]:
        print(
            f"  thread pool: {pool.get('internal_api')} {pool.get('version')} "
            f"{pool.get('num_threads')} threads ({pool.get('filepath')})"
        )
    print(f"  environment: {description['thread_environment']}")


def tile_limit(memory, per_sample):
    """Return the largest tile, MEMORY_LIMIT of the memory; uncapped if unknown."""
    if memory == "unknown":
        print("  the machine's memory could not be read: tiles are not capped")
        return max(SIZES)
    return int(MEMORY_LIMIT * memory / per_sample)


def main():
    parser = argparse.ArgumentParser(description="forward_branches eigenproblem rate")
    parser.add_argument("output", help="directory for the HDF5 file")
    parser.add_argument(
        "--machine-shared",
        choices=("yes", "no", "unknown"),
        default="unknown",
        help="whether other work ran on the machine during the timing, as the person "
        "running it knows; recorded as given (default: unknown)",
    )
    arguments = parser.parse_args()
    rng = np.random.default_rng(SEED)
    description = machine()
    report(description)

    # Warm up (imports, first allocations), then measure memory per sample.
    forward_branches(*samples(1000, rng), separation_margin=SEPARATION_MARGIN)
    per_sample = bytes_per_sample(rng)
    largest_tile = tile_limit(description["memory_bytes"], per_sample)
    print(
        f"  peak memory of one call: {per_sample:.0f} B per sample, so 1e6 "
        f"samples take {per_sample * 1e6 / 2**20:.0f} MiB; largest tile "
        f"allowed {largest_tile:,d}"
    )

    parameters = {
        "sizes": SIZES,
        "repeats": REPEATS,
        "seed": SEED,
        "separation_margin": SEPARATION_MARGIN,
        "principal_permittivity_at_800nm": PRINCIPAL.tolist(),
        "omega_range": "0.6 to 1.6 of 2 pi c / 800 nm",
        "q_range": "|q| up to 0.4 omega / c, uniform over the disc",
        "machine": description,
        "machine_shared": arguments.machine_shared,
        "bytes_per_sample": per_sample,
    }
    started = time.perf_counter()
    records = []
    print(f"timings (machine shared: {arguments.machine_shared}; see the load):")
    runs = [(n, min(n, largest_tile)) for n in SIZES]
    runs.append((TILED[0], min(TILED[1], largest_tile)))
    for n, tile in runs:
        records += time_tile(n, tile, rng)
    records = np.array(records)

    print(
        f"\nforward_branches rate (best of {REPEATS} repeats, the best feeds the "
        "extrapolation; spread = worst/best; one thread; machine shared: "
        f"{arguments.machine_shared})"
    )
    print(
        f"  {'samples':>10}{'tile':>10}{'best (s)':>10}{'worst (s)':>11}"
        f"{'rate (1/s)':>13}{'spread':>8}{'cpu/wall':>10}{'load':>13}"
    )
    summary = []
    for n, tile in runs:
        rows = records[(records[:, 0] == n) & (records[:, 1] == tile)]
        best, worst = rows[:, 3].min(), rows[:, 3].max()
        ratio = np.mean(rows[:, 4] / rows[:, 3])
        summary.append((n, n / best, worst / best))
        print(
            f"  {n:>10,d}{int(rows[0, 1]):>10,d}{best:>10.3f}{worst:>11.3f}"
            f"{n / best:>13.4g}{worst / best:>8.2f}{ratio:>10.2f}"
            f"{rows[:, 5].min():>6.1f}-{rows[:, 5].max():<6.1f}"
        )
    rate = summary[len(SIZES) - 1][1]
    print(f"\nextrapolated at the best 1e6 (one call) rate of {rate:.4g} samples/s:")
    extrapolated = []
    for target in TARGETS:
        seconds = target / rate
        extrapolated.append(seconds)
        print(f"  {target:.2g} samples: {seconds:.3g} s ({seconds / 60:.3g} min)")

    with new_file(arguments.output, "eigen_rate", parameters) as handle:
        put(handle, "samples", records[:, 0], "samples per measurement", "-")
        put(handle, "tile", records[:, 1], "samples per forward_branches call", "-")
        put(handle, "repeat", records[:, 2], "repeat index", "-")
        put(handle, "wall_time", records[:, 3], "wall time over all samples", "s")
        put(handle, "cpu_time", records[:, 4], "process CPU time, all threads", "s")
        put(handle, "load_before", records[:, 5], "1-minute load average before", "-")
        put(handle, "target_samples", TARGETS, "sample counts of SEP 8 6.8", "-")
        put(
            handle,
            "extrapolated_time",
            extrapolated,
            "target / best rate at 1e6 samples, linear",
            "s",
        )
        handle.attrs["machine_shared"] = arguments.machine_shared
        handle.attrs["machine"] = json.dumps(description, default=str)
        handle.attrs["runtime_s"] = time.perf_counter() - started
    print(f"\n{time.perf_counter() - started:.0f} s")


if __name__ == "__main__":
    main()
