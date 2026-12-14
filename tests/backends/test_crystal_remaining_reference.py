# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The reference side of the remaining crystal statistics, on ``numpy_ref`` alone.

The time-domain peaks, the on-axis and node statistics and the mask diagnostic are
compared by ``crystal_remaining_rows.remaining_rule`` on the rows of
``remaining_rows()``. These tests hold what those comparisons stand on before any
native run: the reference is the written-out formulas of the module, the rows'
premises hold (no ties at a peak, the plane fixture's displaced axis and centroid,
the one share off the mask), the ladder reads a NaN as the absolute rules need, the
fault table's figures are what the reference measures, and the structural tests of
the native statistics have the margins their docstrings quote.
"""

import dataclasses
import math
from typing import cast

import numpy as np
import pytest

import parity_ladder
from backends import crystal_remaining_rows as remaining
from backends import crystal_rows
from backends import crystal_statistics_faults as faults
from backends import crystal_statistics_rows as rows
from backends.crystal_cases import MASK_LEVEL, flat_window
from bounds import gamma
from parity_ladder import DETECTION, LEAST_DETECTION, Built, Statistic
from solprop import fourier
from solprop.backends import crystal_statistics

ROWS = {row.id: row for row in remaining.remaining_rows()}
OFF_MASK = "crystal off-mask line mask statistics"
PLANE_WAVE = "crystal plane wave remaining statistics n_to/n_t 4"
FINE = "crystal cartesian 37x42 driver remaining statistics"
PLANES = ("crystal cartesian 9x12 remaining statistics", FINE)
LINES = (
    "crystal line driver remaining statistics",
    "crystal line temporal split remaining statistics",
)
STATISTICS_ROWS = tuple(row_id for row_id in ROWS if row_id != OFF_MASK)

BUILT: dict[str, Built] = {}


def _built(row_id: str) -> Built:
    """The row, built once per module, with the reference's states marched."""
    if row_id not in BUILT:
        built = ROWS[row_id].build()
        rows.reference_states(built)
        BUILT[row_id] = built
    return BUILT[row_id]


def _params(row_ids, *, name: str = ""):
    return [
        pytest.param(
            row_id,
            id=f"{name} {row_id}" if name else row_id,
            marks=[pytest.mark.medium] if ROWS[row_id].medium else [],
        )
        for row_id in row_ids
    ]


def _states(built: Built) -> dict[faults.Rung, np.ndarray]:
    states = rows.reference_states(built)
    return {"launch": states.launch, "steps": states.steps[-1].finished}


def _names(built: Built) -> tuple[str, ...]:
    asked = built.run_request.observation.stats.names
    return tuple(name for name in asked if name in remaining.SET_3D)


# --- the ladder's comparison ----------------------------------------------------------


@pytest.mark.parametrize(
    ("native", "reference", "fails"),
    [
        pytest.param([math.nan, 1.0], [2.0, 1.0], True, id="nan on native's side"),
        pytest.param([2.0, 1.0], [math.nan, 1.0], True, id="nan on the reference's"),
        pytest.param([math.nan, 1.0], [math.nan, 1.0], False, id="nan on both"),
        pytest.param([math.nan, 3.0], [math.nan, 1.0], True, id="nan on both, moved"),
    ],
)
def test_a_nan_on_one_side_only_fails_the_comparison(native, reference, fails):
    # A width is NaN where the profile defines none; an absolute rule must pass a NaN
    # on both sides (the same undefined width) and fail one on one side only, through
    # the ladder's own comparison of every statistic.
    rule = Statistic(1.0, absolute=True)
    row = dataclasses.replace(remaining.off_mask_row(), every_statistic=lambda *_: rule)
    observed = {"launch": ({"width": np.array(native)}, {"width": np.array(reference)})}
    built = cast("Built", None)  # the rule reads no row
    [reading] = parity_ladder._every_statistic(row, built, observed, {"launch": 1.0})
    assert (not reading.measured <= reading.bound) is fails


# --- the reference against the written-out formulas -----------------------------------


@pytest.mark.parametrize("row_id", _params(ROWS))
def test_the_reference_is_the_written_out_formulas(row_id):
    # Each statistic at the launch and after the steps, within its rule's bound over
    # 1000 (measured: at most 1.3e-4 of the bound, peak_power_window on the plane
    # wave's launch).
    built = _built(row_id)
    names = _names(built)
    for rung, state in _states(built).items():
        expected = faults.remaining_collect(built, state)
        written = remaining.written(built, state, names)
        for name in names:
            bound = faults.remaining_bound(built, name, rung)
            departure = parity_ladder.absolute_departure(written[name], expected[name])
            assert departure <= bound / DETECTION, (rung, name, departure / bound)


def _analytic_flux(built: Built, state: np.ndarray) -> float:
    spec = dataclasses.replace(
        built.run_request.observation.stats, names=("analytic_flux",)
    )
    values = crystal_statistics.collect_crystal(
        spec,
        state,
        0.0,
        grid=built.grid,
        problem=built.problem,
        tables=faults.tables_of(built),
        node_chunk=remaining.chunk_of(built),
        mask_warning=None,
    )
    return float(values["analytic_flux"])


@pytest.mark.parametrize("row_id", _params(STATISTICS_ROWS))
def test_peak_power_total_is_not_the_analytic_flux_on_a_plane(row_id):
    # On a plane of two transverse axes the columns' cross terms move the total off
    # the branch-diagonal flux and off the peak of the branch sum by more than 1000
    # bounds (measured after the steps: 1.9e4 on 9 x 12, 5.4e5 on 37 x 42); on a line
    # and on the plane wave by under one (measured: at most 0.017, the split line), so
    # no such row is claimed for either fault.
    built = _built(row_id)
    state = _states(built)["steps"]
    total = float(faults.remaining_collect(built, state)["peak_power_total"])
    bound = faults.remaining_bound(built, "peak_power_total", "steps")
    flux = abs(_analytic_flux(built, state) - total) / bound
    branches = remaining.time_domain(built, state, total="branches")
    summed = abs(float(branches["peak_power_total"]) - total) / bound
    if row_id in PLANES:
        assert flux > DETECTION
        assert summed > DETECTION
    else:
        assert flux < 1.0
        assert summed < 1.0


def _gap(series: np.ndarray) -> tuple[float, float]:
    """The highest time sample and its gap to the next."""
    ordered = np.sort(np.ravel(series))
    return float(ordered[-1]), float(ordered[-1] - ordered[-2])


@pytest.mark.parametrize("row_id", _params(STATISTICS_ROWS))
def test_no_peak_is_a_tie(row_id):
    # Each maximum the rows compare (the total flux, each branch's, the node
    # intensity's) is held by one time sample: the next lies more than 1000 bounds of
    # the peak below it at the launch and after the steps, and, after the steps, at
    # least NO_TIES below it relatively, but on the split line's branch 0 (5.1e-4,
    # measured; the launched pulse's samples lie 9.8e-4 to 1.2e-3 apart).
    built = _built(row_id)
    geometry = built.problem.transform.geometry
    for rung, state in _states(built).items():
        flux = remaining.time_domain(built, state)
        total = faults.remaining_bound(built, "peak_power_total", rung)
        branch = faults.remaining_bound(built, "peak_power", rung)
        series = [("total", flux["_total"], total)]
        series += [(f"branch {i}", s, branch) for i, s in enumerate(flux["_branches"])]
        if geometry is not None and "peak_intensity" in _names(built):
            nodes = np.max(remaining.real_space(built, state)["_intensity"], axis=0)
            bound = faults.remaining_bound(built, "peak_intensity", rung)
            series.append(("nodes", nodes, bound))
        for name, signal, bound in series:
            peak, gap = _gap(signal)
            assert gap > DETECTION * bound, (rung, name, gap / bound)
            if rung == "steps" and (row_id, name) != (LINES[1], "branch 0"):
                assert gap >= remaining.NO_TIES * peak, (rung, name, gap / peak)


def test_on_the_plane_wave_the_three_peaks_are_one():
    # The total and the peak intensity are one number on the reference (the latter a
    # copy); the on-axis intensity is the same flux by another sum, which differs by
    # rounding: 1.7e-5 of its bound at the launch (one unit in the last place),
    # exactly 0 after the steps (measured).
    built = _built(PLANE_WAVE)
    for rung, state in _states(built).items():
        values = faults.remaining_collect(built, state)
        assert values["peak_power_total"] == values["peak_intensity"]
        bound = faults.remaining_bound(built, "on_axis_intensity", rung)
        apart = abs(float(values["peak_intensity"] - values["on_axis_intensity"]))
        assert apart <= bound / DETECTION, rung


@pytest.mark.parametrize("row_id", _params(LINES))
def test_on_a_line_the_peak_is_on_the_axis(row_id):
    # So that no line row is claimed for a fault of the axis: the peak intensity and
    # the on-axis intensity agree to rounding (measured: at most 3.2e-6 of the bound,
    # a unit in the last place; not bit for bit).
    built = _built(row_id)
    for rung, state in _states(built).items():
        values = faults.remaining_collect(built, state)
        bound = faults.remaining_bound(built, "peak_intensity", rung)
        apart = abs(float(values["peak_intensity"] - values["on_axis_intensity"]))
        assert apart <= bound / DETECTION, rung


@pytest.mark.medium
def test_the_plane_fixture_holds_the_real_space_premises():
    # The 37 x 42 fixture's displaced beams put the peak off the axis, the centroid
    # off the window's centre and the two radii apart, each by more than 1000 of its
    # bound, at the launch and after the steps.
    built = _built(FINE)
    geometry = built.problem.transform.geometry
    assert geometry is not None
    x, y = (np.asarray(axis, float) for axis in geometry.axes)
    for rung, state in _states(built).items():
        values = faults.remaining_collect(built, state)
        peak = faults.remaining_bound(built, "peak_intensity", rung)
        axis = faults.remaining_bound(built, "on_axis_intensity", rung)
        apart = abs(float(values["peak_intensity"] - values["on_axis_intensity"]))
        assert apart > DETECTION * max(peak, axis), rung
        width = faults.remaining_bound(built, "beam_radius", rung)
        fluence = remaining.real_space(built, state)["_fluence"].reshape(y.size, x.size)
        centroid = (
            float(np.sum(fluence * x[None, :]) / np.sum(fluence)),
            float(np.sum(fluence * y[:, None]) / np.sum(fluence)),
        )
        centre = (0.5 * (x[0] + x[-1]), 0.5 * (y[0] + y[-1]))
        offset = math.dist(centroid, centre)
        assert offset > DETECTION * width, (rung, offset / width)
        second, radius = (float(v) for v in values["beam_radius"])
        assert abs(second - radius) > DETECTION * width, rung


@pytest.mark.parametrize("row_id", _params(ROWS))
def test_only_the_off_mask_row_has_a_share_off_the_mask(row_id):
    # Every row but the off-mask row holds no in-band sample off the mask, so its
    # share there is exactly 0; the off-mask row's white state puts 0.20 there at the
    # launch and 0.21 after the steps, 2.4e7 and 4.6e5 of the rule's bound at the
    # rung (measured).
    built = _built(row_id)
    for rung, state in _states(built).items():
        share = float(faults.remaining_collect(built, state)["mask_shares"][2])
        if row_id == OFF_MASK:
            bound = faults.remaining_bound(built, "mask_shares", rung)
            assert share > DETECTION * bound, rung
            assert share > MASK_LEVEL, rung
        else:
            assert share == 0.0, rung


@pytest.mark.parametrize("row_id", _params(LINES + PLANES))
def test_a_window_edge_is_a_bin(row_id):
    # So that a window closed at its edge moves what the window holds. On the plane
    # wave's own grid (109 bins) the windows fall between bins: a closed edge moves
    # nothing there (measured 1.3e-4 bounds), and the plane wave is not claimed for
    # it.
    built = _built(row_id)
    edges = np.asarray(built.run_request.observation.stats.energy_windows)
    edge = built.grid.omega[rows.WINDOW_EDGE_BIN]
    assert np.any(edges == edge)


def test_the_off_mask_row_launches_the_white_state():
    built = _built(OFF_MASK)
    assert np.array_equal(built.problem.initial.field0, remaining.off_mask_state())
    assert remaining.off_mask_premises(built)


# --- the fault table ------------------------------------------------------------------

BY_NAME = {fault.name: fault for fault in faults.REMAINING_FAULTS}


def test_the_fault_table_holds_every_emulated_fault_once():
    assert len(faults.REMAINING_FAULTS) == len(BY_NAME) == 41
    assert set(BY_NAME) == set(faults._remaining_faults())
    for fault in faults.REMAINING_FAULTS:
        assert fault.row in ROWS, fault.name
        assert (fault.kind == "structural") == bool(fault.test), fault.name
        if fault.kind == "killed":
            assert fault.figure >= DETECTION, fault.name
        elif fault.kind == "marginal":
            assert LEAST_DETECTION <= fault.figure < DETECTION, fault.name


def _carried():
    return [
        pytest.param(
            fault,
            id=fault.name,
            marks=[pytest.mark.medium] if ROWS[fault.row].medium else [],
        )
        for fault in faults.REMAINING_FAULTS
        if fault.kind in ("killed", "marginal")
    ]


PIN = 1e-6
"""How far a figure may move relatively across library versions."""


@pytest.mark.parametrize("fault", _carried())
def test_a_carried_fault_moves_its_row_by_its_figure(fault):
    built = _built(fault.row)
    measured = faults.measure_remaining(fault.name, built)
    assert measured.calls > 0
    found = measured.factors[fault.key]
    digits = 10.0 ** (math.floor(math.log10(fault.figure)) - 1)
    assert fault.figure * (1.0 - PIN) <= found < (fault.figure + digits) * (1.0 + PIN)


def _uncarried():
    return [
        pytest.param(
            fault,
            row_id,
            id=f"{fault.name} {row_id}",
            marks=[pytest.mark.medium] if ROWS[row_id].medium else [],
        )
        for fault in faults.REMAINING_FAULTS
        if fault.kind in ("structural", "moves nothing")
        for row_id in ROWS
    ]


@pytest.mark.parametrize(("fault", "row_id"), _uncarried())
def test_an_uncarried_fault_moves_no_row(fault, row_id):
    # Under 100 bounds on every row for a structural fault (its test is named in the
    # table), under one for the time reversal; measured: rounding, at most 1.2e-4.
    built = _built(row_id)
    measured = faults.measure_remaining(fault.name, built)
    limit = 1.0 if fault.kind == "moves nothing" else LEAST_DETECTION
    assert max(measured.factors.values()) < limit
    assert max(measured.factors.values()) <= fault.figure * (1.0 + PIN)


# --- the structural premises ----------------------------------------------------------


def test_the_fluence_on_the_fine_step_is_another_fluence():
    # The fluence of the brightest node, dt sum_t I, against the same sum on the
    # fine step dt_fine = dt / 2 (n_to = 2 n_t on the line), each against the
    # rounding of the sum, gamma(n_t + 8) dt sum_t |I|: measured 8.5e12 roundings
    # apart. A width normalises the fluence, so no row sees the step.
    built = _built(LINES[0])
    state = _states(built)["launch"]
    real = remaining.real_space(built, state)
    intensity, fluence = real["_intensity"], real["_fluence"]
    node = int(np.argmax(fluence))
    coarse = built.grid.dt * float(np.sum(intensity[node]))
    fine = built.grid.dt_fine * float(np.sum(intensity[node]))
    assert built.grid.dt_fine != built.grid.dt
    rounding = (
        gamma(built.grid.n_t + 8) * built.grid.dt * np.sum(np.abs(intensity[node]))
    )
    assert coarse == pytest.approx(float(fluence[node]), rel=4 * gamma(built.grid.n_t))
    assert abs(coarse - fine) > DETECTION * rounding


def test_the_end_bins_weigh_otherwise_than_the_density():
    # Unit amplitude at bin n_omega - 1: the on-axis spectrum's weight there is
    # w_b / d_omega = dt^2 / (2 pi), a quarter of the density 2 dt^2 / pi that every
    # interior bin carries; measured 4.2e14 roundings (gamma(8)) apart.
    grid = _built(LINES[0]).grid
    weights = fourier.energy_weights(grid.n_omega, grid.dt, kind="field")
    d_omega = 2.0 * math.pi / (grid.n_t * grid.dt)
    end, density = weights[-1] / d_omega, 2.0 * grid.dt**2 / math.pi
    assert weights[1] / d_omega == pytest.approx(density, rel=gamma(8))
    assert abs(end - density) > DETECTION * gamma(8) * density


def test_the_peak_is_not_the_brightest_fluence_node_s():
    # Two nodes: the peak over every node is 1, at the brightest-fluence node 0.25;
    # 0.75 apart against a rounding of gamma(n_t) (measured: 1.7e13 of it).
    n_t = _built(LINES[0]).grid.n_t
    intensity = remaining.two_node_intensity(n_t)
    fluence = np.sum(intensity, axis=-1)
    brightest = float(np.max(intensity[int(np.argmax(fluence))]))
    peak = float(np.max(intensity))
    assert int(np.argmax(fluence)) != int(np.argmax(np.max(intensity, axis=-1)))
    assert abs(peak - brightest) > DETECTION * gamma(n_t) * peak


def _rounding(built: Built, state: np.ndarray) -> remaining.MaskBounds:
    """The mask bound with no field movement: its rounding terms alone."""
    return remaining.mask_bounds(built, state, 0.0)


@pytest.mark.parametrize(
    "switch",
    [
        pytest.param({"by_mask": False}, id="split by the band"),
        pytest.param({"after_transform": False}, id="summed per node"),
    ],
)
def test_the_white_state_s_share_off_the_mask_is_far_above_rounding(switch):
    # The off-mask row's white state: its ratios split by the band and not the mask
    # (measured: 2.2e10 roundings away), or summed per node before the transverse
    # transform (1.8e10), against the mask bound with no field movement.
    built = _built(OFF_MASK)
    state = remaining.off_mask_state()
    bounds = _rounding(built, state)
    faulted = remaining.mask_ratios(remaining.mask_sums(built, state, **switch))
    moved = float(np.max(np.abs(faulted - bounds.values)))
    assert moved > DETECTION * float(np.max(bounds.ratios))


def test_the_temporal_window_moves_the_white_state_s_shares():
    # The white state's polarisation fills the window to its edges: the ratios with
    # the fine window and under flat_window differ by 1.1e9 roundings (measured).
    built = _built(OFF_MASK)
    state = remaining.off_mask_state()
    bounds = _rounding(built, state)
    flat = Built(
        flat_window(built.problem), built.run_request, built.grid, options=built.options
    )
    faulted = remaining.mask_ratios(remaining.mask_sums(flat, state))
    moved = float(np.max(np.abs(faulted - bounds.values)))
    assert moved > DETECTION * float(np.max(bounds.ratios))


def test_the_highest_active_bin_is_in_band_on_a_kerr_plane_wave():
    # Unit amplitude at the highest active bin of a Kerr-only plane wave: its
    # polarisation there is in band and on the mask (0.85 of the total, measured);
    # counted above, the ratios move by 2.7e11 roundings.
    built = crystal_rows.built(crystal_rows.variant("plane_wave", "kerr"))
    state = remaining.highest_bin_state(built)
    bounds = _rounding(built, state)
    assert bounds.sums.on_mask > 0.0
    faulted = remaining.mask_ratios(
        remaining.mask_sums(built, state, band_top_above=True)
    )
    moved = float(np.max(np.abs(faulted - bounds.values)))
    assert moved > DETECTION * float(np.max(bounds.ratios))
