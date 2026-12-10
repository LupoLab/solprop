# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Open a new, timestamped HDF5 file for one run and describe what it holds.

Every file records the script that wrote it, the commit it ran on, the parameters,
and for each dataset its meaning and units. A file is never overwritten: it is opened
with mode ``"x"``, which fails if the name exists.
"""

import datetime
import json
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np


def _git(*arguments: str) -> str:
    """Return the output of a git command in this repository, or "unknown"."""
    try:
        result = subprocess.run(
            ["git", *arguments],
            capture_output=True,
            text=True,
            check=True,
            cwd=Path(__file__).resolve().parent,
        )
    except OSError, subprocess.CalledProcessError:
        return "unknown"
    return result.stdout.strip()


def new_file(directory: str, script: str, parameters: dict) -> h5py.File:
    """Create ``<directory>/<script>-<UTC timestamp>.h5`` and write its attributes."""
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now(datetime.UTC).strftime("%Y%m%dT%H%M%SZ")
    path = folder / f"{script}-{stamp}.h5"
    handle = h5py.File(path, "x")
    handle.attrs["script"] = f"benchmarks/sep0008_phase0/{script}.py"
    handle.attrs["commit"] = _git("rev-parse", "HEAD")
    # A run from a tree with uncommitted edits is not the commit above: say so.
    handle.attrs["worktree_changes"] = _git("status", "--porcelain") or "none"
    # The module invocation, not sys.argv[0] (an absolute path under -m).
    module = f"benchmarks.sep0008_phase0.{script}"
    handle.attrs["command"] = " ".join(["python", "-m", module, *sys.argv[1:]])
    handle.attrs["written_utc"] = stamp
    handle.attrs["parameters"] = json.dumps(parameters, indent=1, default=str)
    handle.attrs["written_by"] = "a script written by Claude (Opus 5.5), SEP 8 Phase 0"
    print(f"writing {path}")
    return handle


def put(group: h5py.Group, name: str, data, meaning: str, units: str) -> None:
    """Write one dataset with its meaning and units as attributes."""
    array = np.asarray(data)
    if array.dtype.kind == "U":  # HDF5 stores text as UTF-8 bytes
        array = np.char.encode(array, "utf-8")
    dataset = group.create_dataset(name, data=array)
    dataset.attrs["meaning"] = meaning
    dataset.attrs["units"] = units
