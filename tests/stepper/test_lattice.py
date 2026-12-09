# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The lattice of phase planes (SEP 57 section 4.4), laid out from integers."""

import numpy as np
import pytest

from solprop.exceptions import StepperError
from solprop.stepper.lattice import PlaneLattice, layout_lattice
from solprop.stepper.schedule import (
    FixedSchedule,
    LandingTarget,
    StepTargets,
    landing,
)

# A metre of the fibre of SEP 57 section 2 at its default spacing, z_p/20 = 30.8 um:
# about 32 000 intervals between eleven saved planes.
METRE = layout_lattice(0.0, 1.0, spacing=30.8e-6, save_planes=np.linspace(0.0, 1.0, 11))


def test_lattice_segment_ends_are_the_saved_planes_to_the_bit():
    planes = np.linspace(0.0, 1.0, 11)
    boundaries = [METRE.position(offset) for offset in METRE.offsets]
    # Copied, never computed: each segment's first plane is the saved plane itself.
    assert boundaries == planes[:-1].tolist()
    assert METRE.position(METRE.n_planes - 1) == 1.0
    assert METRE.n_planes > 32_000


def test_lattice_positions_match_the_integer_layout_and_increase():
    edges = METRE.edges()
    positions = np.array([METRE.position(j) for j in range(METRE.n_planes)])
    # edges() and position() are the same arithmetic, so equality is exact.
    assert np.array_equal(edges, positions)
    assert np.all(np.diff(edges) > 0)
    # Within a segment, plane m is start + m * delta: no running sum, so the last
    # interior plane is within one rounding of the end, not thousands of ulps.
    last_inner = METRE.position(METRE.offsets[1] - 1)
    assert abs((0.1 - last_inner) - METRE.half_lengths[0]) < 4 * np.spacing(0.1)


def test_lattice_intervals_respect_the_spacing():
    # The fewest equal units whose interval is at most the spacing.
    assert METRE.longest_interval <= 30.8e-6
    assert np.all(METRE.half_lengths * (2 * METRE.units + 2) > 0.1 / 1)
    assert np.all((METRE.units - 1) * 2 * 30.8e-6 < 0.1)


def test_lattice_boundaries_are_the_even_planes():
    assert PlaneLattice.is_boundary(0)
    assert not PlaneLattice.is_boundary(METRE.offsets[3] + 1)
    assert all(PlaneLattice.is_boundary(offset) for offset in METRE.offsets)


@pytest.mark.parametrize("plane", [0, 1, 2, 3249, 3250, 3251, 16_000, -1])
def test_lattice_index_at_inverts_position(plane):
    plane = plane if plane >= 0 else METRE.n_planes - 1
    z = METRE.position(plane)
    assert METRE.index_at(z, 0.0) == plane
    # Halfway between two planes there is none within a tenth of an interval.
    if plane < METRE.n_planes - 1:
        middle = 0.5 * (z + METRE.position(plane + 1))
        assert METRE.index_at(middle, 0.1 * METRE.interval_after(plane)) is None


def test_lattice_intervals_on_either_side_of_a_saved_plane():
    lattice = layout_lattice(0.0, 1e-3, spacing=1e-4, save_planes=[3.5e-4])
    plane = lattice.offsets[1]
    assert lattice.interval_before(plane) == pytest.approx(3.5e-4 / 4)
    assert lattice.interval_after(plane) == pytest.approx(6.5e-4 / 8)
    with pytest.raises(StepperError):
        lattice.interval_before(0)
    with pytest.raises(StepperError):
        lattice.interval_after(lattice.n_planes - 1)
    with pytest.raises(StepperError):
        lattice.position(lattice.n_planes)


@pytest.mark.parametrize(
    ("starts", "ends", "units"),
    [
        ([0.0, 0.6], [0.5, 1.0], [1, 1]),  # a gap
        ([0.0], [0.0], [1]),  # empty
        ([0.0], [1.0], [0]),  # no unit
        ([], [], []),
    ],
)
def test_lattice_refuses_a_bad_tiling(starts, ends, units):
    with pytest.raises(StepperError):
        PlaneLattice(np.array(starts), np.array(ends), np.array(units, dtype=int))


def test_layout_refuses_bad_ends_and_spacing():
    with pytest.raises(StepperError):
        layout_lattice(1.0, 0.0, spacing=0.1)
    with pytest.raises(StepperError):
        layout_lattice(0.0, 1.0, spacing=0.0)


def test_schedule_from_edges_keeps_the_lattice_positions():
    schedule = FixedSchedule.from_edges(METRE.edges())
    # The edges are stored, not re-summed: a replay reads every plane exactly.
    assert np.array_equal(schedule.edges, METRE.edges())
    assert schedule.z_end == 1.0


def test_schedule_refuses_knots_that_are_not_its_edges():
    with pytest.raises(StepperError):
        FixedSchedule(np.array([0.5, 0.5]), 0.0, np.array([0.0, 0.5, 1.5]))
    with pytest.raises(StepperError):
        FixedSchedule.from_edges(np.array([0.0]))


def test_landing_lands_on_the_next_phase_plane():
    targets = StepTargets(
        save_planes=np.array([1.0]),
        hard_kinks=np.array([]),
        breakpoints=np.array([0.0, 1.0]),
        dz_max=1.0,
        z_end=1.0,
    )
    stop = landing(0.0, 0.5, targets, plane=0.1)
    assert stop.target is LandingTarget.PHASE_PLANE
    assert stop.z_target == 0.1
    # A saved plane on the lattice's plane is reported as the saved plane: the march
    # finds its plane by position, not by the reported target.
    stop = landing(0.9, 0.5, targets, plane=1.0)
    assert stop.target is LandingTarget.END
    assert stop.z_target == 1.0
