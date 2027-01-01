# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Save crystal launch cases' states and statistics on ``native``, at one thread count.

Run by ``test_native_crystal_launch.py::test_a_launch_agrees_across_thread_counts`` in a
subprocess, because the Kokkos runtime reads its thread count once per process
(``backends/matched.py``). The first argument is the ``.npz`` file to write, the others
names of ``crystal_launch_cases.launch_cases()``. The final state of the case at
position ``i`` is saved as ``case<i>``, and each of its statistics, at every saved
plane, as ``case<i>/<statistic>``.
"""

import importlib
import importlib.util
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

import numpy as np

# The runtime loads before solprop's FFTs, as in conftest. Without the optional
# wheel the doctest collection still imports this module, and nothing runs.
if importlib.util.find_spec("solprop_native") is not None:
    importlib.import_module("solprop_native")

# The doctest collection imports every module under tests/, and the arguments it
# was given are not case names: only a subprocess run saves the fields.

if __name__ == "__main__":
    from backends.crystal_launch_cases import launch_cases, run_of
    from backends.forced_threads import record_sizing

    record_sizing(sys.argv[1])
    warnings.simplefilter("ignore")
    cases = launch_cases()
    fields = {}
    for index, name in enumerate(sys.argv[2:]):
        output = run_of(cases[name].build("native"))
        fields[f"case{index}"] = output.plane_field(-1, "fft")
        for stat in output.stat_names:
            fields[f"case{index}/{stat}"] = np.asarray(output[f"stats/{stat}"])
    pool = importlib.import_module("solprop_native").build_info().runtime_threads
    fields["runtime_threads"] = np.array(pool)
    np.savez(sys.argv[1], allow_pickle=False, **fields)
