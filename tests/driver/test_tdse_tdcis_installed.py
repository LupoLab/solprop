# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Exercise the real argon TDCIS provider surface when it is installed.

Skipped unless Pyroraptor is importable. The check runs in a subprocess with one
OpenMP thread, as the helium one does. It resolves the provider's argon preset
through ``tdcis_preset`` and compares it with the records the fake-provider tests
use, and it evaluates one call of the tiny argon basis through the binding and again
directly on the provider, with the rows and the plan the binding asked for, for the
cubic replacement and for the complement, and it measures the tiny basis's Kerr
coefficient through the binding and directly. The two evaluations are compared within
a rounding bound: the binding's worker takes the run's thread budget and the direct
call one thread. It qualifies nothing about the atomic physics.
"""

import json
import subprocess
import sys

import pytest
from tests.bounds import fft_bound
from tests.driver.test_tdse_hacc_installed import (
    _environment,
    _march_bound,
    _provider_installed,
)
from tests.hacc_cases import (
    ARGON_MAX_PEAK_INTENSITY,
    ARGON_NUMERICS,
    ARGON_PRESET_IDENTITY,
    ARGON_RECORDS,
)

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

preset = tdse.tdcis_preset()
expected = argon_preset_basis()
report = {
    "preset": {
        "identity": preset.identity,
        "equal": dataclasses.replace(preset.basis, source=expected.source)
        == expected,
        "label": preset.basis.label,
        "qualified": preset.basis.qualified,
        "step_margin": preset.step_margin,
        "window": preset.window,
        "max_peak_intensity": preset.max_peak_intensity,
        "sensitivities": [
            preset.accuracy,
            preset.remainder_accuracy,
            preset.box_sensitivity,
            preset.gauge_sensitivity,
        ],
    }
}
grid = FieldGrid.from_limits(1e-3, 800e-9, (400e-9, 1600e-9), 10e-15)
basis = tiny_argon_basis()
t = grid.t_fine
field = 2e9 * np.exp(-((t / 3e-15) ** 2)) * np.cos(2.35e15 * t)
fields = np.stack([field, 0.5 * field])
provider = _pyroraptor._load_provider()
atom, native, gauge = _pyroraptor._hacc_objects(provider, hacc, basis)


def departure(actual, expected):
    # The largest difference as a fraction of the reference's peak.
    return float(np.max(np.abs(actual - expected)) / np.max(np.abs(expected)))


def call(order, **changes):
    # One call of the binding and the same rows on the provider itself.
    response = argon_response(
        basis, atomic_window=TDSEAtomicWindow(8e-15, 1e-15, "none"), **changes
    )
    descriptor = TDSEDescriptor.from_response(response, grid)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        binding = tdse.prepare_binding(descriptor, TDSEExecution(max_batch_rows=2), 2)
    binding.reserve(1)
    result = binding.evaluate(fields, z=0.0, purpose="startup")
    metadata = binding.metadata()
    plans = metadata["plans"]
    binding.close()
    # The gated drive inside the window, on a plan with the arguments the binding's
    # plans record.
    window = descriptor.atomic_window
    span = slice(window.first, window.last + 1)
    drive = np.ascontiguousarray(fields[:, span] * descriptor.source_gate()[span])
    route = {"shadow_route": "reduced"} if order == 3 else {}
    with hacc.prepare(atom, native, gauge=gauge, cut_energy=basis.cut_energy) as model:
        with hacc.ResponsePlan(
            model, rows=2, spacing=descriptor.spacing, samples=window.samples,
            max_step_au=basis.max_step_au, shadow_order=order,
            outputs="total_current", **route,
        ) as plan:
            direct = plan.evaluate(drive)
    orders = direct.shadow_total_current
    currents = [result.total_current, result.first_order_current]
    apart = [
        departure(currents[0][:, span], direct.total_current),
        departure(currents[1][:, span], orders[:, 0]),
    ]
    if order == 3:
        currents.append(result.third_order_current)
        apart.append(departure(currents[2][:, span], orders[:, 1]))
    outside = np.ones(fields.shape[1], dtype=bool)
    outside[span] = False
    return {
        "warnings": sorted({one.category.__name__ for one in caught}),
        "shape": list(result.total_current.shape),
        "shadow_orders": list(result.shadow_orders),
        "closure": metadata["hacc"]["closure"],
        "closed": [one["total_current_closed"] for one in plans.values()],
        "routes": sorted({str(one.get("shadow_route")) for one in plans.values()}),
        "peaks": [float(np.max(np.abs(one))) for one in currents],
        "outside": float(max(np.max(np.abs(one[:, outside])) for one in currents)),
        "apart": apart,
        "steps": max(int(one["steps"]) for one in plans.values()),
    }


def kerr():
    # The model's Kerr coefficient through the binding and on the provider itself.
    response = argon_response(basis, kerr_model="optmat_complement", cubic_ratio=0.4685)
    descriptor = TDSEDescriptor.from_response(response, grid)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        binding = tdse.prepare_binding(descriptor, TDSEExecution(), 2)
    record = binding.kerr_coefficient(800e-9)
    ledger = binding.ledger
    binding.close()
    with hacc.prepare(atom, native, gauge=gauge, cut_energy=basis.cut_energy) as model:
        direct = hacc.kerr_coefficient(
            model, wavelength=800e-9, max_step_au=basis.max_step_au
        )
    protocol = json.loads(json.dumps(dataclasses.asdict(direct.protocol)))
    return {
        "apart": [
            abs(record["gamma_au"] / float(direct.gamma_au) - 1.0),
            abs(record["alpha_au"] / float(direct.alpha_au) - 1.0),
            abs(record["residual"] - float(direct.residual)),
        ],
        "same_protocol": record["protocol"] == protocol,
        "samples": int(direct.protocol.samples),
        "steps": int(np.ceil((direct.protocol.samples - 1) / direct.protocol.step_au)),
        "keys": sorted(record),
        "protocol": sorted(record["protocol"]),
        "wavelength": record["protocol"]["wavelength"],
        "finite": bool(np.isfinite([record["gamma_au"], record["alpha_au"]]).all()),
        "residual": record["residual"],
        "calls": [ledger.attempted, ledger.diagnostic_calls, ledger.failed_calls],
    }


report["cubic"] = call(3)
report["complement"] = call(1, kerr_model="optmat_complement", cubic_ratio=0.4685)
report["kerr"] = kerr()
print(json.dumps(report))
"""


@pytest.mark.skipif(
    not _provider_installed(),
    reason="Pyroraptor is not installed",
)
def test_installed_provider_serves_the_argon_preset_and_both_policies_calls():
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
    record = report["preset"]
    assert record["identity"] == ARGON_PRESET_IDENTITY
    assert record["equal"] and record["qualified"] is False
    assert record["step_margin"] == ARGON_NUMERICS[2]
    assert record["window"] == 90e-15
    assert record["max_peak_intensity"] == ARGON_MAX_PEAK_INTENSITY
    # The provider's own records against the copy the fake-provider tests use.
    assert record["sensitivities"] == [
        ARGON_RECORDS["accuracy"],
        ARGON_RECORDS["remainder_accuracy"],
        ARGON_RECORDS["box_sensitivity"],
        ARGON_RECORDS["gauge_sensitivity"],
    ]
    assert record["label"] == "argon TDCIS"
    for name, order in (("cubic", 3), ("complement", 1)):
        record = report[name]
        assert record["warnings"] == ["TDSEUnqualifiedModelWarning"]
        assert record["shape"] == [2, 64]
        assert record["shadow_orders"] == ([1, 3] if order == 3 else [1])
        assert record["closure"] is True and record["closed"] and all(record["closed"])
        assert all(peak > 0 for peak in record["peaks"]) and record["outside"] == 0.0
        # The binding hands the provider the gated rows of the window and returns
        # what the provider returns: the same march evaluated twice, on thread
        # counts that may differ, so the currents agree within the march's
        # rounding (check 2 of SEP 56).
        assert len(record["apart"]) == (3 if order == 3 else 2)
        assert max(record["apart"]) <= _march_bound(record["steps"])
    assert report["cubic"]["routes"] == ["reduced"]
    # Check 17's provider call: the binding returns the provider's own record, as
    # plain data, for one charged diagnostic call. The numbers of a tiny basis mean
    # nothing. The protocol is copied metadata and is equal; the coefficients are two
    # evaluations of the same march and fit, so they agree within the rounding of
    # the march, at every atomic unit of time over the record, and of the transform
    # of the record. The residual is a ratio of norms of the third-order current, so
    # the same bound holds for it, enlarged by one plus its own size.
    record = report["kerr"]
    assert record["same_protocol"] is True
    bound = _march_bound(record["steps"]) + fft_bound(record["samples"])
    gamma, alpha, residual = record["apart"]
    assert max(gamma, alpha) <= bound
    assert residual <= bound * (1.0 + record["residual"])
    assert record["keys"] == ["alpha_au", "gamma_au", "protocol", "residual"]
    assert {"wavelength", "step_au", "angular", "samples"} <= set(record["protocol"])
    assert record["wavelength"] == 800e-9
    assert record["finite"] and record["residual"] >= 0.0
    assert record["calls"] == [1, 1, 0]
