# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The coherent wall and the taper coupling on an envelope grid, against a field grid.

A coupled flow is a per-bin matrix on the grid's own frequency axis, so on grids whose
bins coincide (``builders.matched_grids``) the field run and the envelope run carry
the same flow on every shared bin. The envelope frame removes the constant
``beta(omega0) - beta1 omega0`` from every channel's cumulative operator, which
commutes with each bin's matrix. Each run is launched with the same nanojoule state
in its own layout and stepped on Runge-Kutta's ten fixed steps; the field run, turned
by the frame and mapped to the envelope layout, must equal the envelope run.

**Runge-Kutta, not the default march.** The exponential Adams method extrapolates its
history in the linear operator's frame, so its truncation error depends on the
frame's constant (SEP 35's carrier rotation) and the two runs differ by a part of it:
2.7e-5 of the launch on the lossless taper's ten steps, falling as the fourth power of
the step, where Runge-Kutta's interaction picture cancels the constant at every
stage. That is a property of the march, not of the flow under test.

**The bound, written before any measurement**, is ``coupled_flow_cases.parity_bound``
on the field case: the count of two implementations of one flow, each within it of the
exact arithmetic. Here the two arms form their flows from bins whose frequencies agree
to one rounding, which the formation term already covers. The frame is read off the
two problems' cumulative operators per bin, so that neither arm's table rounding is
counted twice, and must be one constant over the shared bins to a tolerance far below
any frame that is wrong.

**On native**, each case also runs on an oversampled envelope grid, whose crop wraps,
against the reference within the same bound. Before #208 translation refused a flow on
any envelope grid, so no problem reached that crop.
"""

import numpy as np
import pytest

from builders import matched_grids, to_envelope
from coupled_flow_cases import (
    LENGTH,
    STEPS,
    Case,
    capillary,
    native_class,
    parity_bound,
    propagate,
    varying,
)
from solprop.backends.numpy_ref import NumpyRefBackend
from solprop.backends.registry import available
from solprop.boundaries import absorber
from solprop.grid import EnvelopeGrid
from solprop.modes import CoherentWall
from solprop.stepper import FixedSchedule, RungeKutta
from solprop.translate.linop import delta_phi

# What the capillary qualification cases raise on purpose
# (``tests/driver/test_coherent_capillary.py``): the wall's condensed model near its
# limit over this band, the silica law past its fit, and the cases' weak collar, which
# nothing walks off in ten steps of a nanojoule.
pytestmark = [
    pytest.mark.filterwarnings("ignore::solprop.exceptions.MaterialRangeWarning"),
    pytest.mark.filterwarnings("ignore::solprop.exceptions.GrazingIncidenceWarning"),
    pytest.mark.filterwarnings("ignore:the temporal absorber attenuates"),
]

WINDOW = 300e-15
"""The capillary cases' 300 fs window, s, at which the two grids' bins coincide."""

FRAME_SPREAD = 1e-9
"""How far the frame may depart from one constant over the shared bins, rad.

The two tables differ by their own rounding, measured at 5e-13 over two hundred
micrometres; a frame that is wrong differs by the dispersion it misses, which is
radians.
"""


def twin(name, grid):
    """Return one case on a grid, on Runge-Kutta's ten fixed steps.

    The wall's constant section or the lossless taper's coupling, launched at the
    cases' nanojoule with the cubic held to the fundamental band.
    """
    options = {
        "grid": grid,
        "absorber": absorber(grid, boundary_length=1.0e3),
        "thg": False,
        "integrator": RungeKutta(),
        "schedule": FixedSchedule(np.full(STEPS, LENGTH / STEPS)),
    }
    if name == "wall":
        simulation = capillary(wall=CoherentWall(), **options)
    else:
        simulation = varying(loss_scale=0.0, cladding=1.45, **options)
    return Case(simulation.translate(), simulation.run_request(), grid, LENGTH)


@pytest.mark.parametrize("name", ["wall", "taper"])
def test_a_coupled_flow_on_an_envelope_grid_equals_its_field_twin(name, request):
    field, envelope, carrier = matched_grids(LENGTH, 800e-9, (400e-9, 1.6e-6), WINDOW)
    cases = {grid.kind: twin(name, grid) for grid in (field, envelope)}
    for case in cases.values():
        assert case.problem.linear.coupled_flow is not None

    unit = to_envelope(np.ones(field.n_omega), field, envelope, carrier)
    shared = (np.abs(unit) > 0) & envelope.active_mask
    expected_phase = (
        to_envelope(
            delta_phi(cases["field"].problem.linear, 0.0, LENGTH),
            field,
            envelope,
            carrier,
        )[..., shared]
        / unit[shared]
    )
    frame = (
        expected_phase
        - delta_phi(cases["envelope"].problem.linear, 0.0, LENGTH)[..., shared]
    )
    assert float(np.ptp(frame.imag)) <= FRAME_SPREAD
    assert float(np.ptp(frame.real)) <= FRAME_SPREAD

    reference = cases["field"]
    linear = 1e3 * propagate(
        reference, NumpyRefBackend, reference.problem.initial.field0 * 1e-3
    )
    landed = propagate(reference, NumpyRefBackend)
    bound = parity_bound(reference, landed, linear)
    expected = to_envelope(landed, field, envelope, carrier)[..., shared]
    actual = np.exp(frame) * propagate(cases["envelope"], NumpyRefBackend)[..., shared]
    difference = float(np.max(np.abs(actual - expected)))
    request.node.user_properties.append(("difference", difference))
    request.node.user_properties.append(("bound", bound))
    assert difference <= bound


def envelope_grid(crop):
    """Return the envelope grid of the twins, or the oversampled one whose crop wraps.

    Without the third harmonic's room an envelope grid is not oversampled, and its
    crop is every bin in FFT order. With it, ``n_to`` is twice ``n_omega`` and the
    crop is two runs, the negative offsets wrapped to the top of the fine axis: the
    layout the flow's finish and the source's synthesis and projection must place.
    """
    if crop == "contiguous":
        return matched_grids(LENGTH, 800e-9, (400e-9, 1.6e-6), WINDOW)[1]
    grid = EnvelopeGrid.from_limits(LENGTH, 800e-9, (400e-9, 1.6e-6), WINDOW, thg=True)
    assert np.any(np.diff(np.asarray(grid.crop_index)) != 1)
    return grid


@pytest.mark.medium
@pytest.mark.skipif("native" not in available(), reason="native is not installed")
@pytest.mark.parametrize("crop", ["contiguous", "wrapped"])
@pytest.mark.parametrize("name", ["wall", "taper"])
def test_a_coupled_flow_on_an_envelope_grid_runs_natively_as_the_reference(
    name, crop, request
):
    case = twin(name, envelope_grid(crop))
    expected = propagate(case, NumpyRefBackend)
    linear = 1e3 * propagate(case, NumpyRefBackend, case.problem.initial.field0 * 1e-3)
    bound = parity_bound(case, expected, linear)
    difference = float(np.max(np.abs(propagate(case, native_class()) - expected)))
    request.node.user_properties.append(("difference", difference))
    request.node.user_properties.append(("bound", bound))
    assert difference <= bound
