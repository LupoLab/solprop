# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Read the real provider's escaped norm through the binding (SEP 60 section 5).

Skipped unless Pyroraptor is importable. The check runs in a subprocess, as the other
installed-provider tests do. For the tiny haCC(1) and argon TDCIS bases it makes one
call of a continued, windowed source through the binding and the same rows on the
provider itself: the norm must reach the source as the provider returned it, zero
outside the window, and the provider's radius must be the one the basis implies. It
qualifies nothing about the atomic physics.
"""

import json
import subprocess
import sys

import pytest
from tests.driver.test_tdse_hacc_installed import _environment, _provider_installed

from solprop.driver.tdse import ESCAPE_RADIUS_TOLERANCE, ESCAPED_NORM_ROUNDING

pytestmark = pytest.mark.medium

_SCRIPT = """
import json, warnings
import numpy as np
from pyroraptor import hacc
from solprop.driver import _pyroraptor, tdse
from solprop.grid import FieldGrid
from solprop.nonlinear.tdse import TDSEAtomicWindow, TDSEExecution
from solprop.translate.tdse import TDSEDescriptor
from tests.hacc_cases import argon_response, hacc_response, tiny_argon_basis, tiny_basis

grid = FieldGrid.from_limits(1e-3, 800e-9, (400e-9, 1600e-9), 10e-15)
t = grid.t_fine
field = 3e10 * np.exp(-((t / 3e-15) ** 2)) * np.cos(2.35e15 * t)
fields = np.stack([field, 0.5 * field])
provider = _pyroraptor._load_provider()
window = TDSEAtomicWindow(8e-15, 1e-15, "escaped_electrons")


def call(response):
    # One call of the binding and the same rows on the provider itself.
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
        "same": bool(np.array_equal(norm[:, span], direct.escaped_norm)),
        "current": bool(
            np.array_equal(result.total_current[:, span], direct.total_current)
        ),
        "outside": float(np.max(np.abs(norm[:, outside]))),
        "range": [float(np.min(norm)), float(np.max(norm))],
        "last": [float(x) for x in norm[:, record.last]],
        "radius": float(direct.escaped_radius),
        "expected": response.escape_radius,
        "closed": [one["total_current_closed"] for one in plans.values()],
    }


report = {
    "hacc": call(hacc_response(tiny_basis(), atomic_window=window)),
    "tdcis": call(
        argon_response(
            tiny_argon_basis(),
            atomic_window=window,
            kerr_model="optmat_complement",
            cubic_ratio=0.4685,
        )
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
        # what the provider returns, so the comparison is of bits.
        assert record["same"] and record["current"]
        assert record["outside"] == 0.0
        low, high = record["range"]
        assert -ESCAPED_NORM_ROUNDING <= low <= high <= 1 + ESCAPED_NORM_ROUNDING
        # The stronger row frees more of the atom than the row at half its field.
        assert record["last"][0] > record["last"][1] > 0
        assert record["radius"] == pytest.approx(
            record["expected"], rel=ESCAPE_RADIUS_TOLERANCE, abs=0
        )
