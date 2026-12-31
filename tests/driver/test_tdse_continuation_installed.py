# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Read the real provider's escaped norm through the binding (SEP 60 section 5).

Skipped unless Pyroraptor is importable. The check runs in a subprocess, as the other
installed-provider tests do. For a small haCC(1) basis and the tiny argon TDCIS basis
it makes one call of a continued, windowed source through the binding and the same
rows on the provider itself: the norm must reach the source as the provider returned
it, within the rounding of the two evaluations, zero outside the window, and the
provider's radius must be the one the basis implies. It qualifies nothing about the
atomic physics.

The haCC basis is the tiny one extended to 24 bohr, with its closure sphere at
16 bohr. On the tiny basis itself the sphere lies at 2 bohr, inside the atom, where the
provider's norm of a coupled-channel model falls below zero by up to 8e-6 as the field
polarises the ground state, and the binding refuses it (SEP 60, Phase 2).
"""

import json
import subprocess
import sys

import pytest
from tests.driver.test_tdse_hacc_installed import (
    _environment,
    _march_bound,
    _provider_installed,
)

from solprop.driver.tdse import ESCAPE_RADIUS_TOLERANCE

pytestmark = pytest.mark.medium

_SCRIPT = """
import json, os, warnings
from solprop._process import thread_budget

# The direct call runs here and the binding's in its worker. A coupled-channel helium
# result depends on the provider's thread count at the level of 1e-10 of the current,
# so this process takes the count the binding gives its worker.
os.environ["PYRORAPTOR_THREADS"] = str(thread_budget().threads)
import numpy as np
from pyroraptor import hacc
from solprop.driver import _pyroraptor, tdse
from solprop.grid import FieldGrid
from solprop.nonlinear.tdse import TDSEAtomicWindow, TDSEExecution
from solprop.translate.tdse import TDSEDescriptor
from tests.hacc_cases import argon_response, hacc_response, tiny_argon_basis, tiny_basis

A0 = 5.29177210903e-11
grid = FieldGrid.from_limits(1e-3, 800e-9, (400e-9, 1600e-9), 10e-15)
t = grid.t_fine
provider = _pyroraptor._load_provider()
window = TDSEAtomicWindow(8e-15, 1e-15, "escaped_electrons")


def departure(actual, expected):
    # The largest difference as a fraction of the reference's peak.
    return float(np.max(np.abs(actual - expected)) / np.max(np.abs(expected)))


def call(response, amplitude):
    # One call of the binding and the same rows on the provider itself.
    field = amplitude * np.exp(-((t / 3e-15) ** 2)) * np.cos(2.35e15 * t)
    fields = np.stack([field, 0.5 * field])
    basis = response.basis
    descriptor = TDSEDescriptor.from_response(response, grid)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        binding = tdse.prepare_binding(descriptor, TDSEExecution(max_batch_rows=2), 2)
    binding.reserve(1)
    result = binding.evaluate(fields, z=0.0, purpose="startup")
    plans = binding.metadata()["plans"]
    binding.close()
    record = descriptor.atomic_window
    span = slice(record.first, record.last + 1)
    drive = np.ascontiguousarray(fields[:, span] * descriptor.source_gate()[span])
    atom, native, gauge = _pyroraptor._hacc_objects(provider, hacc, basis)
    with hacc.prepare(atom, native, gauge=gauge, cut_energy=basis.cut_energy) as model:
        with hacc.ResponsePlan(
            model, rows=2, spacing=descriptor.spacing, samples=record.samples,
            max_step_au=basis.max_step_au, shadow_order=1, outputs="total_current",
        ) as plan:
            direct = plan.evaluate(drive)
    norm = result.escaped_norm
    outside = np.ones(fields.shape[1], dtype=bool)
    outside[span] = False
    return {
        "continuation": descriptor.continuation,
        "shape": list(norm.shape),
        "apart": [
            departure(norm[:, span], direct.escaped_norm),
            departure(result.total_current[:, span], direct.total_current),
        ],
        "steps": max(int(one["steps"]) for one in plans.values()),
        "outside": float(np.max(np.abs(norm[:, outside]))),
        "range": [float(np.min(norm)), float(np.max(norm))],
        "last": [float(x) for x in norm[:, record.last]],
        "radius": float(direct.escaped_radius),
        "expected": response.escape_radius,
        "bohr": response.escape_radius / A0,
        "closed": [one["total_current_closed"] for one in plans.values()],
    }


# The tiny basis extended to 24 bohr: the gauge radius of 20 bohr puts the closure
# sphere at 16 bohr, outside the atom.
extended = tiny_basis(
    radial_edges=tuple(
        x * A0 for x in (0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 16.0, 20.0, 24.0)
    ),
    radial_orders=(6,) * 9,
    scaling_radius=24 * A0,
    gauge_radius=20 * A0,
)
report = {
    "hacc": call(hacc_response(extended, atomic_window=window), 5e10),
    "tdcis": call(
        argon_response(
            tiny_argon_basis(),
            atomic_window=window,
            kerr_model="optmat_complement",
            cubic_ratio=0.4685,
        ),
        3e10,
    ),
}
print(json.dumps(report))
"""


@pytest.mark.skipif(
    not _provider_installed(),
    reason="Pyroraptor is not installed",
)
def test_installed_provider_s_escaped_norm_reaches_a_continued_source_unchanged():
    completed = subprocess.run(
        [sys.executable, "-W", "ignore::UserWarning", "-c", _SCRIPT],
        capture_output=True,
        text=True,
        timeout=900,
        env=_environment(),
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    report = json.loads(completed.stdout.strip().splitlines()[-1])
    for model in ("hacc", "tdcis"):
        record = report[model]
        assert record["continuation"] == "escaped_electrons"
        assert record["shape"] == [2, 64]
        assert record["closed"] and all(record["closed"])
        # The binding hands the provider the gated rows of the window and returns
        # what the provider returns: the same march evaluated twice with one thread
        # count, so the norm and the current agree within the march's rounding.
        assert max(record["apart"]) <= _march_bound(record["steps"])
        assert record["outside"] == 0.0
        # The stronger row frees more of the atom than the row at half its field.
        assert record["last"][0] > record["last"][1] > 0
        assert record["radius"] == pytest.approx(
            record["expected"], rel=ESCAPE_RADIUS_TOLERANCE, abs=0
        )
    assert report["hacc"]["bohr"] == pytest.approx(16.0)
    assert report["tdcis"]["bohr"] == pytest.approx(2.0)
