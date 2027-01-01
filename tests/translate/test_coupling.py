# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The frame record and the port metric of a translated problem (SEP 31)."""

import copy
import dataclasses

import pytest

from backends.crystal_cases import make_crystal_problem
from solprop.coupling import reference_at
from solprop.driver import Simulation, SimulationSettings
from solprop.exceptions import TranslationError
from solprop.grid import FieldGrid, RadialGrid
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.spatial import SpatialMedium
from solprop.stepper import PIController
from solprop.translate.coupling import crystal_frame_record, frame_record, port_metric


def radial():
    grid = FieldGrid.from_limits(1e-3, 800e-9, (600e-9, 1.2e-6), 400e-15)
    settings = SimulationSettings(
        controller=PIController(rtol=1e-8, atol=1e-14),
        save_planes=[1e-3],
        dz_max=2e-4,
        dz_init=2e-4,
        backend="numpy_ref",
    )
    pulse = SpatialPulse(
        GaussianPulse(wavelength=800e-9, fwhm=30e-15, energy=3e-9), 6e-5
    )
    return Simulation.from_free(
        grid,
        RadialGrid(6e-4, 16),
        SpatialMedium("Ar", 1.0),
        [],
        pulse,
        settings=settings,
        noise=None,
    )


def test_an_operator_without_its_frame_tables_has_no_frame_record():
    simulation = radial()
    linear = simulation.translate().linear
    assert frame_record(linear, 0.0) is not None
    # An operator supplied without its frame tables leaves the entrance frame
    # uncalibrated: there is nothing to integrate.
    assert frame_record(dataclasses.replace(linear, beta0=None), 0.0) is None


def test_a_crystal_operator_s_frame_is_its_delay_alone():
    # SEP 62 section 4.6: beta1 about zero frequency, and no phase.
    linear = make_crystal_problem("plane_wave").problem.linear
    frame = crystal_frame_record(linear)
    assert frame is not None and linear.beta1 is not None
    assert frame["frequency_origin"] == 0.0
    origin = {"phase": 0.25, "delay": 1e-12, "calibrated": ["phase", "delay"]}
    record = {"carrier": 2e15, "origin": origin, "parent": None, "frame": frame}
    z = 0.4 * float(linear.beta1.breakpoints[-1])
    reference = reference_at(record, z)
    assert reference.phase == 0.25
    # Rounding of a constant's antiderivative.
    delay = 1e-12 + float(linear.beta1(z)) * z
    assert reference.delay == pytest.approx(delay, rel=1e-12)
    assert crystal_frame_record(dataclasses.replace(linear, beta1=None)) is None


def test_a_spatial_problem_without_its_plane_measure_has_no_port_metric():
    simulation = radial()
    problem = simulation.translate()
    space = simulation.spatial_grid
    assert isinstance(space, RadialGrid)
    metric = port_metric(problem, simulation.grid, 0.0, space)
    assert metric.kind == "admittance" and metric.space is space
    # A hand-assembled, unvalidated problem that dropped its plane measure (set past
    # the route's own refusal on construction).
    route = copy.copy(problem.route)
    object.__setattr__(route, "flux", None)
    with pytest.raises(TranslationError, match="plane measure"):
        port_metric(
            dataclasses.replace(problem, route=route),
            simulation.grid,
            0.0,
            space,
        )
