# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The crystal route's row of the route defaults (SEP 8 sections 5.1 and 5.5, Q6, Q9).

The row steps with the Runge-Kutta march (SEP 8 Part II: the multistep integrator is
refused on the route), applies its temporal collar as a split step, refuses noise
(section 5.5, Q6) and carries no tolerance: none is qualified until Q9 is measured, so
nothing that would read one gives it.
"""

import dataclasses
from types import MappingProxyType

import numpy as np
import pytest

from solprop.driver import SimulationSettings, defaults
from solprop.driver.defaults import (
    CRYSTAL_NOISE,
    ROUTE_DEFAULTS,
    STEP_FRACTIONS,
    default_controller,
    default_integrator,
    default_rtol,
    default_scheme,
    describe_default,
    resolve_noise,
    route_defaults,
)
from solprop.driver.settings import keyword_settings
from solprop.exceptions import DriverError
from solprop.output.records import NoiseResolution
from solprop.stepper import FixedSchedule, PIController, RungeKutta

NO_TOLERANCE = "the crystal route has no qualified tolerance yet (SEP 8 Q9)"


def test_crystal_route_row():
    # SEP 8 Part II: Runge-Kutta march, split temporal collar; section 5.5 and Q6:
    # noise refused; Q9: no tolerance qualified, so the row holds none.
    row = ROUTE_DEFAULTS["crystal"]
    assert row.integrator == "RungeKutta"
    assert row.rtol is None
    assert row.atol is None
    assert row.noise == "unmeasured"
    assert row.noise_reason == CRYSTAL_NOISE
    assert row.absorber_scheme == "split_step"
    assert route_defaults("crystal") is row
    assert CRYSTAL_NOISE == (
        "SEP 8 refuses noise in a crystal; optical parametric generation from vacuum "
        "is #954"
    )
    assert type(default_integrator("crystal")) is RungeKutta
    assert default_scheme("crystal", interpolate_planes=False) == "split_step"
    assert default_scheme("crystal", interpolate_planes=True) == "nonlinear"


def test_crystal_route_refuses_an_explicit_noise_model():
    # SEP 8 section 5.5 and Q6: refused as an unmeasured row refuses it; the
    # planar row is the existing route with the same policy.
    for model in ("input", "modified"):
        with pytest.raises(DriverError) as crystal:
            resolve_noise("crystal", model, None)
        with pytest.raises(DriverError) as planar:
            resolve_noise("planar", model, None)
        planar_reason = route_defaults("planar").noise_reason
        assert planar_reason is not None
        expected = str(planar.value).replace(planar_reason, CRYSTAL_NOISE)
        assert str(crystal.value) == expected
        stated = f"noise={model!r}: {CRYSTAL_NOISE}; pass noise=None"
        assert str(crystal.value) == stated
        assert crystal.value.parameter == planar.value.parameter == "noise"
    assert resolve_noise("crystal", "default", None) == (
        None,
        NoiseResolution("default", None, CRYSTAL_NOISE),
    )
    assert resolve_noise("crystal", None, None) == (None, NoiseResolution(None, None))
    with pytest.raises(DriverError, match="takes no noise by default"):
        resolve_noise("crystal", "default", 7)


def test_crystal_route_has_no_default_controller():
    # SEP 8 Q9: no tolerance is qualified, so none is taken by default.
    message = (
        f"{NO_TOLERANCE}: give "
        "SimulationSettings(controller=PIController(rtol=..., atol=...))"
    )
    with pytest.raises(DriverError) as refused:
        default_controller("crystal")
    assert str(refused.value) == message
    assert refused.value.parameter == "controller"
    with pytest.raises(DriverError) as by_rtol:
        default_rtol("crystal")
    assert str(by_rtol.value) == message
    # Every routed settings object that would take the default is refused where it is
    # resolved: a stepping run, and one on a fixed schedule, which records it.
    with pytest.raises(DriverError) as by_settings:
        dataclasses.replace(SimulationSettings(backend="numpy_ref"), _route="crystal")
    assert str(by_settings.value) == message
    scheduled = SimulationSettings(
        backend="numpy_ref",
        schedule=FixedSchedule(np.array([5e-4, 5e-4])),
        save_planes=[1e-3],
    )
    with pytest.raises(DriverError, match=r"SEP 8 Q9"):
        dataclasses.replace(scheduled, _route="crystal")
    with pytest.raises(DriverError, match=r"SEP 8 Q9"):
        keyword_settings(
            "crystal", 1e-3, rtol=None, atol=0.0, dz_max=None, dz_init=None
        )
    # A stated controller is kept and is not recorded as a default.
    controller = PIController(rtol=1e-6, atol=0.0)
    settings = dataclasses.replace(
        SimulationSettings(backend="numpy_ref", controller=controller),
        _route="crystal",
    )
    assert settings.controller is controller
    assert not settings.controller_defaulted
    assert type(settings.integrator) is RungeKutta


def test_crystal_route_describes_its_defaults_in_words():
    # SEP 8 Q9 for the tolerance; the other keywords answer as for any row.
    assert describe_default("crystal", "rtol") == (
        None,
        f"no default: {NO_TOLERANCE}",
    )
    integrator, rule = describe_default("crystal", "integrator")
    assert type(integrator) is RungeKutta
    assert rule == "the crystal route's default"
    assert describe_default("crystal", "noise") == (None, CRYSTAL_NOISE)
    fraction, words = STEP_FRACTIONS["dz_max"]
    assert describe_default("crystal", "dz_max", 0.01) == (fraction * 0.01, words)
    first = STEP_FRACTIONS["dz_init"][1]
    assert describe_default("crystal", "dz_init") == (None, first)


def test_crystal_route_leaves_the_other_rows_their_tolerances():
    # The qualified rows (SEP 37) still give theirs.
    for route, row in ROUTE_DEFAULTS.items():
        if route == "crystal":
            continue
        assert row.rtol is not None
        assert row.atol is not None
        assert default_rtol(route) == row.rtol
        controller = default_controller(route)
        assert (controller.rtol, controller.atol) == (row.rtol, row.atol)
        assert describe_default(route, "rtol")[0] == row.rtol


def test_crystal_route_refusal_names_any_route_without_a_tolerance(monkeypatch):
    # A row without a tolerance on another route is refused naming that route; the
    # SEP 8 Q9 reference is the crystal route's own.
    row = dataclasses.replace(ROUTE_DEFAULTS["free"], rtol=None, atol=None)
    table = MappingProxyType({**ROUTE_DEFAULTS, "free": row})
    monkeypatch.setattr(defaults, "ROUTE_DEFAULTS", table)
    with pytest.raises(DriverError) as refused:
        default_controller("free")
    assert str(refused.value) == (
        "the free route has no qualified tolerance yet: give "
        "SimulationSettings(controller=PIController(rtol=..., atol=...))"
    )
    assert describe_default("free", "rtol") == (
        None,
        "no default: the free route has no qualified tolerance yet",
    )
