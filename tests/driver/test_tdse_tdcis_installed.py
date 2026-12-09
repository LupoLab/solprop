# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Exercise the real argon TDCIS provider surface when it is installed.

Skipped unless Pyroraptor is importable. The check runs in a subprocess with one
OpenMP thread, as the helium one does. It resolves the provider's two argon presets
through ``tdcis_preset`` and compares them with the records the fake-provider tests
use, and it evaluates one cubic-replacement call of the tiny argon basis through the
binding and again directly on the provider, with the rows and the plan the binding
asked for. It qualifies nothing about the atomic physics.
"""

import json
import subprocess
import sys

import pytest
from tests.driver.test_tdse_hacc_installed import _environment, _provider_installed
from tests.hacc_cases import ARGON_PRESET_IDENTITIES

pytestmark = pytest.mark.medium

_SCRIPT = """
import dataclasses, json, warnings
import numpy as np
from pyroraptor import hacc
from solprop.driver import _pyroraptor, tdse
from solprop.grid import FieldGrid
from solprop.nonlinear.tdse import TDSEAtomicWindow, TDSEExecution
from solprop.translate.tdse import TDSEDescriptor
from tests.hacc_cases import argon_preset_basis, argon_response, tiny_argon_basis

report = {"presets": {}}
for variant in ("standard", "fast"):
    preset = tdse.tdcis_preset(variant)
    expected = argon_preset_basis(variant)
    report["presets"][variant] = {
        "identity": preset.identity,
        "equal": dataclasses.replace(preset.basis, source=expected.source)
        == expected,
        "label": preset.basis.label,
        "qualified": preset.basis.qualified,
        "step_margin": preset.step_margin,
        "window": preset.window,
        "sensitivities": [
            preset.accuracy,
            preset.remainder_accuracy,
            preset.box_sensitivity,
            preset.gauge_sensitivity,
        ],
    }
grid = FieldGrid.from_limits(1e-3, 800e-9, (400e-9, 1600e-9), 10e-15)
basis = tiny_argon_basis()
response = argon_response(basis, atomic_window=TDSEAtomicWindow(8e-15, 1e-15))
descriptor = TDSEDescriptor.from_response(response, grid)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    binding = tdse.prepare_binding(descriptor, TDSEExecution(max_batch_rows=2), 2)
report["warnings"] = sorted({one.category.__name__ for one in caught})
t = grid.t_fine
field = 2e9 * np.exp(-((t / 3e-15) ** 2)) * np.cos(2.35e15 * t)
fields = np.stack([field, 0.5 * field])
binding.reserve(1)
result = binding.evaluate(fields, z=0.0, purpose="startup")
metadata = binding.metadata()
plans = metadata["plans"]
binding.close()

# The same rows on the provider itself: the gated drive inside the window, on a plan
# with the arguments the binding's plans record.
window = descriptor.atomic_window
span = slice(window.first, window.last + 1)
drive = np.ascontiguousarray(fields[:, span] * descriptor.source_gate()[span])
provider = _pyroraptor._load_provider()
atom, native, gauge = _pyroraptor._hacc_objects(provider, hacc, basis)
with hacc.prepare(atom, native, gauge=gauge, cut_energy=basis.cut_energy) as model:
    with hacc.ResponsePlan(
        model, rows=2, spacing=descriptor.spacing, samples=window.samples,
        max_step_au=basis.max_step_au, shadow_order=3, shadow_route="reduced",
        outputs="total_current",
    ) as plan:
        direct = plan.evaluate(drive)
orders = direct.shadow_total_current
inside = (
    result.total_current[:, span],
    result.first_order_current[:, span],
    result.third_order_current[:, span],
)
outside = np.ones(fields.shape[1], dtype=bool)
outside[span] = False
report.update(
    shape=list(result.total_current.shape),
    shadow_orders=list(result.shadow_orders),
    closure=metadata["hacc"]["closure"],
    closed=[plan["total_current_closed"] for plan in plans.values()],
    routes=sorted({plan["shadow_route"] for plan in plans.values()}),
    peak=float(np.max(np.abs(result.total_current))),
    third=float(np.max(np.abs(result.third_order_current))),
    outside=float(
        max(
            np.max(np.abs(result.total_current[:, outside])),
            np.max(np.abs(result.first_order_current[:, outside])),
            np.max(np.abs(result.third_order_current[:, outside])),
        )
    ),
    same_total=bool(np.array_equal(inside[0], direct.total_current)),
    same_first=bool(np.array_equal(inside[1], orders[:, 0])),
    same_third=bool(np.array_equal(inside[2], orders[:, 1])),
)
print(json.dumps(report))
"""


@pytest.mark.skipif(
    not _provider_installed(),
    reason="Pyroraptor is not installed",
)
def test_installed_provider_serves_argon_presets_and_a_cubic_replacement_call():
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
    presets = report["presets"]
    for variant, record in presets.items():
        assert record["identity"] == ARGON_PRESET_IDENTITIES[variant]
        assert record["equal"] and record["qualified"] is False
        assert record["step_margin"] == (0.62 if variant == "standard" else 0.9)
        assert record["window"] == 90e-15
        assert all(0 < value < 0.1 for value in record["sensitivities"])
    assert presets["standard"]["label"] == "argon TDCIS"
    assert presets["fast"]["label"] == "argon TDCIS fast"
    assert report["warnings"] == ["TDSEUnqualifiedModelWarning"]
    assert report["shape"] == [2, 64] and report["shadow_orders"] == [1, 3]
    assert report["closure"] is True and report["closed"] and all(report["closed"])
    assert report["routes"] == ["reduced"]
    assert report["peak"] > 0 and report["third"] > 0 and report["outside"] == 0.0
    # The binding hands the provider the gated rows of the window and returns what
    # the provider returns: the path is the same, so the comparison is of bits.
    assert report["same_total"] and report["same_first"] and report["same_third"]
