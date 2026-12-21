# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The crystal route's real-space statistics on native, against the reference.

``on_axis_intensity`` and ``on_axis_spectrum`` (solprop SEP 8 section 6.5): the
columns contracted with the on-axis weights into the field and its closure ``Z0
(H_y, -H_x)`` at x = y = 0, then the peak over the coarse samples of ``K sum_p Re(z(E_p)
conj(z(G_p)))`` and the spectrum ``K (w_b / d_omega) sum_p Re(E_p conj(G_p))``. The
node statistics: ``peak_intensity``, the peak of the same flux over every node (the
backward transverse transform of the four component volumes, numpy's ``ifft2``) and
coarse sample, and the widths ``beam_radius`` and ``fwhm_r`` of the signed fluence
``dt sum_t K I`` at the nodes (``dt`` the coarse step) by the free route's host code.
Each remaining statistics row (``backends.crystal_remaining_rows.remaining_rows``) cut
to its on-axis or its node statistics and run on both backends, each within
``remaining_rule``'s bound at the launch and after the steps; native's four on-axis
rows against the reference's field and closure contracted with ``geometry.on_axis``
on the reference's own states; the fluence the widths read, the centroid the second
moment is taken about, the widths' NaN cases and their refusal of a negative fluence;
on the plane wave the on-axis intensity, the peak intensity and the total power within
their bounds; the catalogue's shapes; and the bytes of the part's ledger row.
"""

import dataclasses
import math
from functools import partial
from typing import Any

import numpy as np
import pytest

import parity_ladder
from backends import crystal_remaining_rows as remaining
from backends import crystal_statistics_rows as rows
from backends.crystal_cases import GRID, LENGTH, make_crystal_problem
from bounds import gamma
from parity_ladder import DETECTION, Built, Row
from sessions.runs import launched, load_native, pin_plans, run, saved
from solprop.backends.numpy_ref import NumpyRefBackend
from solprop.backends.spatial import fluence_budget, signed_fluence_widths
from solprop.constants import EPS0, C
from solprop.exceptions import BackendError, TranslationError
from solprop.spatial import cartesian_fluence_widths
from solprop.stats import StatsSpec
from solprop.stats.catalogue import CATALOGUE, CRYSTAL_SHAPES

solprop_native = pytest.importorskip("solprop_native")
from solprop_native import (  # noqa: E402  # pyright: ignore[reportMissingImports]
    NativeBackend,
)
from solprop_native import (  # noqa: E402  # pyright: ignore[reportMissingImports]
    _statistics as statistics,
)
from solprop_native._core import (  # noqa: E402  # pyright: ignore[reportMissingImports, reportMissingModuleSource]
    _testing,
)

ON_AXIS = remaining.ON_AXIS
NODES = remaining.NODES
WIDTHS = remaining.WIDTHS

PLANE_WAVE = "crystal plane wave remaining statistics n_to/n_t 4"
"""The row whose one column is the axis: its on-axis intensity is the total power."""

LINE_ROW = "crystal line driver remaining statistics"
"""The smallest row with a transverse profile, which the widths need."""

Z0 = 1.0 / (EPS0 * C)
"""The vacuum impedance as solprop forms it, ohm."""


def _inner(row: Row) -> Row:
    """A remaining row's statistics row: its build unnamed (``remaining.named`` wraps
    the statistics row's build, which ``crystal_statistics_rows.cut`` reads)."""
    build = row.build
    assert isinstance(build, partial) and build.func is remaining.named
    return dataclasses.replace(row, build=build.args[0])


def _cut(row: Row, stats: tuple[str, ...]) -> Row:
    """`row` asking for `stats` alone, without its monitor (``rows.cut``), its build
    named again for the rules' messages."""
    cut = rows.cut(_inner(row), stats=stats, monitor=False)
    return dataclasses.replace(cut, build=partial(remaining.named, cut.build, row.id))


def _asked(row: Row) -> tuple[str, ...]:
    """The on-axis statistics `row` asks for."""
    return tuple(name for name in rows.case_of(_inner(row)).stats if name in ON_AXIS)


def _asks_on_axis(row: Row) -> bool:
    """Whether `row` is a statistics row's (not the off-mask row's supplied launch)
    asking for an on-axis statistic."""
    build = row.build
    assert isinstance(build, partial)
    return isinstance(build.args[0], partial) and bool(_asked(row))


def _on_axis_cut(row: Row) -> Row:
    """`row` asking for its on-axis statistics alone, without its monitor."""
    return _cut(row, _asked(row))


def _params() -> list[Any]:
    return [
        pytest.param(row, id=row.id, marks=[pytest.mark.medium] if row.medium else [])
        for row in remaining.remaining_rows()
        if _asks_on_axis(row)
    ]


def _row(name: str) -> Row:
    (row,) = [one for one in remaining.remaining_rows() if one.id == name]
    return row


# -- against the reference -------------------------------------------------------------


@pytest.mark.parametrize("row", _params())
def test_each_on_axis_statistic_is_the_reference_s_at_the_launch_and_after_the_steps(
    row: Row,
):
    """``parity_ladder.check`` of native against the reference on the row's ``launch``
    and ``steps`` rungs, the row asking for its on-axis statistics alone (no monitor):
    each within ``remaining_rule``'s bound (the movement of the contracted pair under
    the rung's field bound, the contractions' and transforms' rounding and native's
    ``F_H`` rounding, carried through ``Re(E G*)`` to the peak and to each bin)."""
    cut = _on_axis_cut(row)
    readings = parity_ladder.check(NativeBackend, cut)
    asked = _asked(row)
    assert set(asked) == set(ON_AXIS)
    compared = {reading.rung for reading in readings}
    assert {f"{rung} {name}" for rung in ("launch", "steps") for name in asked} <= (
        compared
    )


def _lowered_plan(built: Built, names: tuple[str, ...]) -> Any:
    """The native plan of `names` on the row."""
    spec = built.run_request.observation.stats
    lowering = statistics.lower(
        built.problem, spec, names, grid=built.grid, z_end=LENGTH
    )
    assert lowering.plan is not None
    return lowering.plan


def _native_axis_rows(built: Built, state: np.ndarray) -> np.ndarray:
    """Native's on-axis rows of `state`, ``(4, n_omega)``: ``E_x, E_y, Z0 H_y, -Z0
    H_x`` at x = y = 0, after a bind of the two statistics."""
    request = built.run_request.for_run(stats=StatsSpec(names=ON_AXIS))
    native = parity_ladder._backend(NativeBackend, built, request)  # pyright: ignore[reportPrivateUsage]
    try:
        workspace = load_native(native, state)
        _testing.crystal_bind_statistics(workspace, _lowered_plan(built, ON_AXIS))
        return np.asarray(_testing.crystal_on_axis_rows(workspace))
    finally:
        native.close()


def _rows_params() -> list[Any]:
    return [
        pytest.param(
            row.id, id=row.id, marks=[pytest.mark.medium] if row.medium else []
        )
        for row in remaining.remaining_rows()
        if _asks_on_axis(row)
    ]


@pytest.mark.parametrize("name", _rows_params())
def test_the_axis_rows_are_the_reference_s(name: str):
    """On the reference's launch and finished states of each row, native's four on-axis
    rows (``_testing.crystal_on_axis_rows``) are the reference's field and closure
    (``crystal_remaining_rows.pairs``: ``F_E a`` and ``Z0 (F_H[y] a, -F_H[x] a)`` per
    column, equal to the reference's ``_real_space`` to rounding) contracted with
    ``geometry.on_axis`` as stored, at every bin, within each bin's rounding: the
    contraction of ``N`` products on both backends, ``gamma(2 (N + 4)) sum_c |w_c|
    |X_c|``, and for the closure native's ``F_H``, ``gamma(8) Z0 sum_c |w_c| sum_j
    |F_H| |a|`` (``|F_H|`` the map's products in absolute value). Premise: the grid's
    spacing, which native reads as ``omega[1] - omega[0]``, is its ``d_omega`` bit for
    bit (the axis is built as ``k d_omega``)."""
    built = _on_axis_cut(_row(name)).build()
    grid = built.grid
    assert grid.omega[1] - grid.omega[0] == grid.d_omega
    states = rows.reference_states(built)
    weights = remaining.on_axis_weights(built)
    magnitude = remaining.magnetic_map(built, magnitude=True)
    n = len(weights)
    for label, state in (
        ("launch", states.launch),
        ("last", states.steps[-1].finished),
    ):
        found = _native_axis_rows(built, state)
        field, closure = remaining.pairs(built, state)
        columns = np.concatenate([field, closure], axis=1)  # (c, 4, b)
        expected = np.einsum("r,rpw->pw", weights, columns)
        held = np.einsum("r,rpw->pw", np.abs(weights), np.abs(columns))
        bounds = gamma(2 * (n + 4)) * held
        # Native's F_H rounding in the closure rows: y for Z0 H_y, x for -Z0 H_x.
        for row, component in ((2, 1), (3, 0)):
            reach = np.einsum("cjb,cjb->cb", magnitude[:, component], np.abs(state))
            bounds[row] += gamma(8) * Z0 * (np.abs(weights) @ reach)
        assert found.shape == (4, grid.n_omega), label
        assert np.max(bounds) > 0.0
        departure = np.abs(found - expected)
        assert np.all(departure <= bounds), (
            f"{label}: {float(np.max(departure / np.where(bounds > 0, bounds, 1))):.3g}"
            " bounds at worst"
        )


def _launch_departures(row_id: str, names: tuple[str, ...]) -> dict[str, float]:
    """Native's launch statistics `names` on the row `row_id` against the reference's,
    each in its ``remaining_rule`` bound at the launch rung: the largest departure in
    bounds, by name. Premise: each value is not all zero, so a statistic read as zero
    cannot pass."""
    cut = _cut(_row(row_id), names)
    built = cut.build()
    ours = parity_ladder.RUNGS["launch"](NativeBackend, built, cut)
    theirs = parity_ladder.reference(built, "launch", cut)
    field_bound = cut.rungs["launch"](built)
    departures = {}
    for name in names:
        found = np.asarray(ours[name], dtype=np.float64)
        expected = np.asarray(theirs[name], dtype=np.float64)
        bound = np.asarray(
            remaining.remaining_rule(built, name, field_bound).bound, dtype=np.float64
        )
        assert found.shape == expected.shape, name
        assert np.all(bound > 0.0), name
        assert np.any(expected != 0.0), name
        departures[name] = float(np.max(np.abs(found - expected) / bound))
    return departures


@pytest.mark.parametrize(
    ("row_id", "names"),
    [(PLANE_WAVE, ON_AXIS), (PLANE_WAVE, ("peak_intensity",)), (LINE_ROW, WIDTHS)],
    ids=["on-axis", "node peak", "widths"],
)
def test_the_launch_statistics_of_each_group_are_the_reference_s(
    row_id: str, names: tuple[str, ...]
):
    """The fast hold on each group's values: on the smallest row that has the group
    (the plane wave; the line for the node group's widths, which a plane wave has
    not), its
    statistics at the launch are the reference's within ``remaining_rule``'s bound
    (the medium rows hold every row and the steps)."""
    departures = _launch_departures(row_id, names)
    assert all(departure <= 1.0 for departure in departures.values()), departures


@pytest.mark.parametrize("rung", ["launch", "steps"])
def test_on_a_plane_wave_the_axis_intensity_is_the_total_power(rung: str):
    """On the plane wave the one column (weight 1) is the axis: native's
    ``on_axis_intensity`` (``K max_t`` of the closure's ``Z0`` pairs) and its
    ``peak_power_total`` (``max_t`` of ``(1/2) Re(E_x H_y* - E_y H_x*)``, the
    magnetic map's ``1 / mu0`` in ``H``) lie within the sum of their bounds, at the
    launch and after the steps (``K Z0 = 1/2``: the same flux by two code paths; on
    the reference the two agree to the last place)."""
    cut = _cut(_row(PLANE_WAVE), ("on_axis_intensity", "peak_power_total"))
    built = cut.build()
    ours = parity_ladder.RUNGS[rung](NativeBackend, built, cut)
    mine = ours if rung == "launch" else ours.statistics
    field_bound = cut.rungs[rung](built)
    bound = sum(
        remaining.remaining_rule(built, name, field_bound).bound
        for name in ("on_axis_intensity", "peak_power_total")
    )
    intensity = float(mine["on_axis_intensity"])
    assert intensity != 0.0
    # Premise: the summed bound is far below the value, so the comparison can fail.
    assert bound < 1e-6 * abs(intensity)
    assert abs(intensity - float(mine["peak_power_total"])) < bound


# -- the shapes and the bytes ----------------------------------------------------------


def _line(names: tuple[str, ...]) -> tuple[Any, Any]:
    problem, request = make_crystal_problem("line")
    return problem, request.for_run(stats=StatsSpec(names=names))


def _shape(name: str, n_omega: int) -> tuple[int, ...]:
    """The catalogue's shape of a crystal statistic, read from its text."""
    text = CRYSTAL_SHAPES.get(name, CATALOGUE[name].shape)
    axes = [axis.strip() for axis in text.strip("()").split(",") if axis.strip()]
    return tuple(n_omega if axis == "n_omega" else int(axis) for axis in axes)


def test_the_shapes_are_the_catalogue_s():
    """Each on-axis statistic unpacks to the catalogue's crystal shape on both
    backends at every plane: ``()`` and ``(n_omega,)``."""
    problem, asked = _line(ON_AXIS)
    results = []
    for backend_class in (NativeBackend, NumpyRefBackend):
        one = backend_class(problem, asked, grid=GRID)
        try:
            one.bind_crystal_statistics(mask_warning=None)
            results.append(run(one, problem, asked))
        finally:
            one.close()
    ours, theirs = results
    assert len(ours.observations) == len(theirs.observations) >= 2
    for mine, their in zip(ours.observations, theirs.observations, strict=True):
        for name in ON_AXIS:
            shape = _shape(name, GRID.n_omega)
            assert np.shape(mine.stats[name]) == shape, name
            assert np.shape(their.stats[name]) == shape, name


@pytest.mark.parametrize("names", [("on_axis_intensity",), ("on_axis_spectrum",)])
def test_the_on_axis_bytes_are_exact(names: tuple[str, ...]):
    """After a start, ``crystal_real_space`` holds the four on-axis rows, ``4 16
    n_omega`` B, their power row, ``8 n_t`` B, and the device on-axis weights, ``16
    n_modes`` B, whichever of the two is asked; ``crystal_time_domain`` the device
    frequencies alone, ``8 n_omega`` B; both zero when neither is planned."""
    n_t, n_omega = GRID.n_t, GRID.n_omega
    for asked_names, real_space, time_domain in (
        (names, None, 8 * n_omega),
        (("energy",), 0, 0),
    ):
        problem, asked = _line(asked_names)
        n_modes = int(problem.shape[0])
        expected = (
            4 * 16 * n_omega + 8 * n_t + 16 * n_modes if real_space is None else 0
        )
        native = NativeBackend(problem, asked, grid=GRID)
        try:
            native.bind_crystal_statistics(mask_warning=None)
            run(native, problem, asked)
            ledger = native._workspace.diagnostics()["memory_ledger"]
        finally:
            native.close()
        assert ledger["crystal_real_space"] == expected, asked_names
        assert ledger["crystal_time_domain"] == time_domain, asked_names


# -- the node statistics ---------------------------------------------------------------

WIDTH = {"peak_intensity": 1, "beam_radius": 2, "fwhm_r": 1}
"""How many values each node statistic packs."""

LINE = "crystal line driver remaining statistics"
"""The line row: 64 nodes, one transverse axis."""

FINE = "crystal cartesian 37x42 driver remaining statistics"
"""The displaced, tilted 37 x 42 plane: its centroid off the window's centre."""


def _asked_nodes(row: Row) -> tuple[str, ...]:
    """The node statistics `row` asks for."""
    return tuple(name for name in rows.case_of(_inner(row)).stats if name in NODES)


def _node_params() -> list[Any]:
    return [
        pytest.param(row, id=row.id, marks=[pytest.mark.medium] if row.medium else [])
        for row in remaining.remaining_rows()
        if isinstance(cast_partial(row).args[0], partial) and _asked_nodes(row)
    ]


def cast_partial(row: Row) -> partial[Built]:
    """The row's build, a ``functools.partial``."""
    build = row.build
    assert isinstance(build, partial)
    return build


@pytest.mark.parametrize("row", _node_params())
def test_each_node_statistic_is_the_reference_s_at_the_launch_and_after_the_steps(
    row: Row,
):
    """``parity_ladder.check`` of native against the reference on the row's ``launch``
    and ``steps`` rungs, the row asking for its node statistics alone (no monitor):
    ``peak_intensity`` on every row (on the plane wave its one column's flux), the
    widths on every line and plane row, each within ``remaining_rule``'s bound."""
    asked = _asked_nodes(row)
    cut = _cut(row, asked)
    readings = parity_ladder.check(NativeBackend, cut)
    compared = {reading.rung for reading in readings}
    assert {f"{rung} {name}" for rung in ("launch", "steps") for name in asked} <= (
        compared
    )
    if cut.build().problem.transform.geometry is not None:
        assert set(asked) == set(NODES)


def _built_nodes(name: str) -> Built:
    """The row `name` cut to its node statistics, built."""
    row = _row(name)
    return _cut(row, _asked_nodes(row)).build()


def _native_nodes(
    built: Built, state: np.ndarray, names: tuple[str, ...] = NODES
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Native's node statistics of `state` (``_testing.evaluate`` after a bind) and its
    node partials read BEFORE any width is evaluated, ``(n_nodes, 3)``."""
    request = built.run_request.for_run(stats=StatsSpec(names=names))
    native = parity_ladder._backend(NativeBackend, built, request)  # pyright: ignore[reportPrivateUsage]
    try:
        workspace = load_native(native, state)
        plan = _lowered_plan(built, names)
        _testing.crystal_bind_statistics(workspace, plan)
        partials = np.array(_testing.crystal_node_partials(workspace))
        packed = np.ravel(_testing.evaluate(workspace, plan, 0.0))
    finally:
        native.close()
    values: dict[str, np.ndarray] = {}
    at = 0
    for name in names:
        values[name] = packed[at : at + WIDTH[name]]
        at += WIDTH[name]
    assert at == packed.size
    return values, partials


def _delayed_copy(built: Built, state: np.ndarray) -> np.ndarray:
    """`state` plus itself moved by an eighth of the window in x and a quarter of the
    coarse window in time: two equal beams at different nodes and times, so the
    profile of each node's fluence (their sum) and that of its peak over time (the
    larger) differ in shape. Each column's phase alone moves: zero stays zero off the
    sample mask."""
    geometry = built.problem.transform.geometry
    assert geometry is not None
    n_x, _ = geometry.shape
    n_t, n_omega = built.grid.n_t, built.grid.n_omega
    columns = np.arange(state.shape[0])
    shift = np.exp(-2j * np.pi * (columns % n_x) * (n_x // 8) / n_x)
    delay = np.exp(-2j * np.pi * np.arange(n_omega) * (n_t // 4) / n_t)
    return state + state * shift[:, None, None] * delay[None, None, :]


def _profile_widths(built: Built, profile: np.ndarray) -> np.ndarray:
    """``cartesian_fluence_widths`` of a profile at the nodes (``beam_radius``,
    then ``fwhm_r``)."""
    geometry = built.problem.transform.geometry
    assert geometry is not None
    x, y = (np.asarray(axis) for axis in geometry.axes)
    return np.asarray(cartesian_fluence_widths(x, y, np.maximum(profile, 0.0)))


@pytest.mark.medium
@pytest.mark.parametrize("name", [LINE, "crystal cartesian 9x12 remaining statistics"])
def test_the_fluence_the_widths_read_is_dt_times_the_sum_of_the_intensity(name: str):
    """Slot 0 of native's node partials, the fluence the widths read, read before any
    width is evaluated, is the reference's ``dt sum_t I`` at every node (``dt`` the
    coarse step) within the fluence's rounding bound (``real_bounds(..., 0).moved``:
    both backends' transforms, no field movement), on the row's launch state. The
    fluence on the fine step (``dt_fine = dt n_t / n_to``) and a fluence without ``K``
    lie more than 1000 of that bound away (premises; the reference side measured the
    fine step at 2.6e10 bounds): the width rows cannot see either, since a width is
    invariant under a scale of the fluence. Second, on a state whose peak profile
    over time and fluence profile differ in shape by construction (the launch plus a
    copy moved in x and delayed), native's widths are the reference's within the
    width bound, and a width of the peak profile (slot 1) more than 1000 bounds
    away: widths read from the peak's slot fail."""
    built = _built_nodes(name)
    grid = built.grid
    state = rows.reference_states(built).launch
    _, partials = _native_nodes(built, state)
    intensity = remaining.real_space(built, state)["_intensity"]
    moved = remaining.real_bounds(built, state, 0.0).moved
    coarse = grid.dt * np.sum(intensity, axis=-1)
    assert grid.dt_fine != grid.dt
    node = int(np.argmax(coarse))
    fine = grid.dt_fine * float(np.sum(intensity[node]))
    assert abs(coarse[node] - fine) > DETECTION * moved
    assert abs(coarse[node] - coarse[node] / remaining.K) > DETECTION * moved
    assert partials.shape == (built.problem.transform.n_nodes, 3)
    departure = float(np.max(np.abs(partials[:, 0] - coarse)))
    assert departure <= moved, f"{departure / moved:.3g} bounds"

    moved_state = _delayed_copy(built, state)
    reference = remaining.real_space(built, moved_state)
    real = remaining.real_bounds(built, moved_state, 0.0)
    assert real.fluence is not None
    bounds = remaining.width_bounds(built, real.fluence, real.moved, name)
    expected = np.concatenate([reference["beam_radius"], [reference["fwhm_r"]]])
    held = np.array([bounds["beam_radius"]] * 2 + [bounds["fwhm_r"]])
    from_peak = _profile_widths(built, np.max(reference["_intensity"], axis=-1))
    assert np.all(np.isfinite(expected))
    assert np.any(np.abs(from_peak - expected) > DETECTION * held)
    found, _ = _native_nodes(built, moved_state)
    ours = np.concatenate([found["beam_radius"], found["fwhm_r"]])
    assert np.all(np.abs(ours - expected) <= held), np.abs(ours - expected) / held


@pytest.mark.medium
def test_the_second_moment_is_taken_about_the_centroid():
    """On the 37 x 42 plane, whose beam is displaced and tilted, native's
    second-moment radius at the launch is the reference's within its bound, and the
    radius about the window's centre lies more than 1000 bounds away (premise): the
    moments are taken about the fluence centroid, which lies off the centre."""
    built = _built_nodes(FINE)
    state = rows.reference_states(built).launch
    reference = remaining.real_space(built, state)
    real = remaining.real_bounds(built, state, 0.0)
    assert real.fluence is not None
    bound = remaining.width_bounds(built, real.fluence, real.moved, FINE)["beam_radius"]
    geometry = built.problem.transform.geometry
    assert geometry is not None
    x, y = (np.asarray(axis) for axis in geometry.axes)
    fluence = np.maximum(reference["_fluence"], 0.0).reshape(y.size, x.size)
    total = float(np.sum(fluence))
    x_c = float(np.sum(fluence * x[None, :])) / total
    y_c = float(np.sum(fluence * y[:, None])) / total
    centre_x, centre_y = 0.5 * (x[0] + x[-1]), 0.5 * (y[0] + y[-1])
    extent = math.hypot(
        max(centre_x - x[0], x[-1] - centre_x), max(centre_y - y[0], y[-1] - centre_y)
    )
    squared = ((x[None, :] - centre_x) / extent) ** 2 + (
        (y[:, None] - centre_y) / extent
    ) ** 2
    about_centre = extent * math.sqrt(2.0 * float(np.sum(fluence * squared)) / total)
    expected = float(reference["beam_radius"][0])
    assert (x_c, y_c) != (centre_x, centre_y)
    assert abs(about_centre - expected) > DETECTION * bound
    found, _ = _native_nodes(built, state, ("beam_radius",))
    assert abs(float(found["beam_radius"][0]) - expected) <= bound


def _wrapped_state(built: Built) -> np.ndarray:
    """The launch moved by 7/16 of the line's window in x (a phase on each column, so
    the fluence stays the launch's, moved cyclically): the beam wraps round the
    window's edges and its centroid falls where the fluence is near zero, so that no
    ring reaches the 1/e^2 or half-maximum level (the reference reads ``(second, nan,
    nan)``, measured)."""
    geometry = built.problem.transform.geometry
    assert geometry is not None
    n_x, n_y = geometry.shape
    assert n_y == 1
    launch = rows.reference_states(built).launch
    columns = np.arange(launch.shape[0])
    shift = np.exp(-2j * np.pi * (columns % n_x) * (7 * n_x // 16) / n_x)
    return launch * shift[:, None, None]


def _second_moment_bound(built: Built, fluence: np.ndarray, moved: float) -> float:
    """The second moment's bound alone, m: the first part of
    ``crystal_remaining_rows.width_bounds``, term for term (that function also bounds
    the threshold radii, and refuses a profile with no crossing, which a state whose
    widths are NaN has)."""
    geometry = built.problem.transform.geometry
    assert geometry is not None
    x, y = (np.asarray(axis, float) for axis in geometry.axes)
    maximum = float(fluence.max())
    assert maximum > 0.0
    d = moved / maximum
    s = (fluence / maximum).reshape(y.size, x.size)
    total = float(s.sum())
    line = y.size == 1
    cx = float(np.sum(s.sum(axis=0) * x) / total)
    cy = float(y[0]) if line else float(np.sum(s.sum(axis=1) * y) / total)
    distance = np.hypot(x[None, :] - cx, 0.0 if line else y[:, None] - cy)
    shift = d * float(np.sum(distance)) / (total - d * s.size)
    m2 = float(np.sum(s * distance**2))
    a = d * float(np.sum((distance + shift) ** 2)) / m2
    b = d * s.size / total
    assert a < 1.0
    assert b < 1.0
    second = float(cartesian_fluence_widths(x, y, fluence)[0])
    return second * max(
        math.sqrt((1.0 + a) / (1.0 - b)) - 1.0, 1.0 - math.sqrt((1.0 - a) / (1.0 + b))
    )


@pytest.mark.medium
def test_a_width_that_is_nan_on_the_reference_is_nan_on_native():
    """Where the reference's widths are NaN, native's are, entry by entry: on the line,
    a beam wrapped round the window's edges (``_wrapped_state``: ``(second, nan,
    nan)``, premise asserted on the reference), its finite second moment within the
    second moment's own bound (``_second_moment_bound``); and a zero state (no
    fluence: three NaN)."""
    built = _built_nodes(LINE)
    state = _wrapped_state(built)
    reference = remaining.real_space(built, state)
    expected = np.concatenate([reference["beam_radius"], [reference["fwhm_r"]]])
    assert np.isfinite(expected[0])
    assert np.all(np.isnan(expected[1:]))
    found, _ = _native_nodes(built, state, WIDTHS)
    ours = np.concatenate([found["beam_radius"], found["fwhm_r"]])
    assert np.array_equal(np.isnan(ours), np.isnan(expected))
    real = remaining.real_bounds(built, state, 0.0)
    assert real.fluence is not None
    bound = _second_moment_bound(built, real.fluence, real.moved)
    assert bound < 1e-6 * expected[0]
    assert abs(ours[0] - expected[0]) <= bound
    zero = np.zeros_like(state)
    found, _ = _native_nodes(built, zero, WIDTHS)
    zero_reference = remaining.real_space(built, zero)
    assert np.all(np.isnan(zero_reference["beam_radius"]))
    assert np.isnan(zero_reference["fwhm_r"])
    assert np.all(np.isnan(found["beam_radius"]))
    assert np.all(np.isnan(found["fwhm_r"]))


def test_a_fluence_below_minus_the_budget_is_refused_as_the_reference_refuses_it():
    """The crystal line's plan (its width rule and term count, ``2 n_t + n_modes``, the
    reference's ``field.shape[1] n_t + n_modes``) through native's host finishing
    (``_testing.fluence_block_widths``, the function the crystal evaluation calls on a
    line): a Gaussian fluence with one node at minus twice its budget is refused with
    the reference's message (``BackendError`` there); at minus half the budget it is
    read as zero, and the widths are the reference's of the clamped profile."""
    problem, asked = _line(("beam_radius", "fwhm_r"))
    plan = statistics.lower(
        problem, asked.observation.stats, WIDTHS, grid=GRID, z_end=LENGTH
    ).plan
    assert plan is not None
    geometry = problem.transform.geometry
    assert geometry is not None
    n_terms = 2 * GRID.n_t + problem.transform.n_modes
    assert statistics._width_rule(problem)["width_terms"] == n_terms  # pyright: ignore[reportPrivateUsage]
    x = np.asarray(geometry.axes[0], float)
    fluence = np.exp(-2.0 * (x / (0.25 * (x[-1] - x[0]))) ** 2)
    budget = fluence_budget(fluence, n_terms)
    size = float(np.max(fluence))

    def block(values: np.ndarray) -> np.ndarray:
        return np.concatenate([values, [math.nan, size]])

    refused = fluence.copy()
    refused[0] = -2.0 * budget[0]
    with pytest.raises(BackendError) as theirs:
        signed_fluence_widths(geometry, refused, budget, 0.0)
    with pytest.raises(ValueError, match="nonnegative fluence profile") as ours:
        _testing.fluence_block_widths(plan, block(refused))
    assert str(ours.value) == str(theirs.value)
    rounded = fluence.copy()
    rounded[0] = -0.5 * budget[0]
    clamped = fluence.copy()
    clamped[0] = 0.0
    expected = signed_fluence_widths(geometry, clamped, budget, 0.0)
    assert tuple(_testing.fluence_block_widths(plan, block(rounded))) == expected


def test_the_widths_are_refused_on_a_plane_wave_by_name():
    """On the plane wave, which has no transverse profile, each width is refused by
    name before a backend is built (the translation's refusal, on every backend; the
    native bind's own refusal of a width rule is the C++ tests'); ``peak_intensity``
    lowers to a plan."""
    problem, request = make_crystal_problem("plane_wave")
    for name in WIDTHS:
        with pytest.raises(TranslationError, match=f"{name} is unavailable"):
            asked = request.for_run(stats=StatsSpec(names=(name,)))
            NativeBackend(problem, asked, grid=GRID).close()
    asked = request.for_run(stats=StatsSpec(names=("peak_intensity",)))
    plan = statistics.lower(
        problem, asked.observation.stats, ("peak_intensity",), grid=GRID, z_end=LENGTH
    ).plan
    assert plan is not None


@pytest.mark.parametrize("rung", ["launch", "steps"])
def test_on_a_plane_wave_the_three_peaks_agree(rung: str):
    """On the plane wave the one node is the axis and the one column (weight 1):
    native's ``peak_intensity`` (the node pass), ``on_axis_intensity`` (the on-axis
    rows) and ``peak_power_total`` (the power rows) lie within the sum of their
    bounds of one another, at the launch and after the steps (premise: the bound far
    below the value)."""
    names = ("peak_intensity", "on_axis_intensity", "peak_power_total")
    cut = _cut(_row(PLANE_WAVE), names)
    built = cut.build()
    ours = parity_ladder.RUNGS[rung](NativeBackend, built, cut)
    mine = ours if rung == "launch" else ours.statistics
    field_bound = cut.rungs[rung](built)
    bound = sum(
        remaining.remaining_rule(built, name, field_bound).bound for name in names
    )
    peak = float(mine["peak_intensity"])
    assert bound < 1e-6 * abs(peak)
    for name in names[1:]:
        assert abs(peak - float(mine[name])) < bound, name


@pytest.mark.parametrize("names", [("peak_intensity",), WIDTHS])
def test_the_fourth_volume_is_held_only_when_planned(names: tuple[str, ...]):
    """After a start that plans a node statistic or a width, ``crystal_real_space``
    holds the fourth component volume, ``16 n_omega n_nodes`` B, and the intensity
    rows, ``8 chunk n_t`` B; ``spatial_statistics_partials`` the node partials, ``24
    n_nodes`` B; ``crystal_time_domain`` the device frequencies, ``8 n_omega`` B. A
    start that plans none holds none of them."""
    n_t, n_omega = GRID.n_t, GRID.n_omega
    for asked_names, planned in ((names, True), (("energy",), False)):
        problem, asked = _line(asked_names)
        n_nodes = int(problem.transform.n_nodes)
        native = NativeBackend(problem, asked, grid=GRID)
        try:
            native.bind_crystal_statistics(mask_warning=None)
            run(native, problem, asked)
            ledger = native._workspace.diagnostics()["memory_ledger"]
            chunk = min(native.node_chunk, n_nodes)
        finally:
            native.close()
        real_space = 16 * n_omega * n_nodes + 8 * chunk * n_t if planned else 0
        assert ledger["crystal_real_space"] == real_space, asked_names
        assert ledger["spatial_statistics_partials"] == (
            24 * n_nodes if planned else 0
        ), asked_names
        assert ledger["crystal_time_domain"] == (8 * n_omega if planned else 0)


def test_asking_for_the_node_statistics_changes_no_field_bit(monkeypatch):
    """The node pass writes the source's scratch, which every stage rewrites before
    it reads it, the monitor's rows and views of its own: the crystal line's saved
    fields are the same bits with and without the node statistics asked (the widths
    were evaluated: premise). Premise for the bits of two workspaces: the same plans
    (``pin_plans``)."""
    pin_plans(monkeypatch)
    fields = []
    for names in (("energy", *NODES), ("energy",)):
        problem, asked = _line(names)
        native = NativeBackend(problem, asked, grid=GRID)
        try:
            native.bind_crystal_statistics(mask_warning=None)
            result = run(native, problem, asked)
        finally:
            native.close()
        if "beam_radius" in names:
            assert all(
                np.all(np.isfinite(observation.stats["beam_radius"]))
                for observation in result.observations
            )
        fields.append([np.asarray(field) for _, field in saved(result)])
    assert len(fields[0]) == len(fields[1]) >= 1
    for ours, theirs in zip(*fields, strict=True):
        assert np.array_equal(ours.view(np.uint64), theirs.view(np.uint64))


# -- refusals in a run -----------------------------------------------------------------

FINITE_GROUPS = (
    "energy",
    "peak_power_total",
    "on_axis_intensity",
    "peak_intensity",
    "beam_radius",
    "mask_shares",
)
"""One statistic of each group: the whole plane, the time domain, the axis, the nodes,
the widths and the mask."""

BACKENDS = [
    pytest.param(NumpyRefBackend, id="numpy_ref"),
    pytest.param(NativeBackend, id="native"),
]


def _bound(backend_class: type, built: Built, names: tuple[str, ...]) -> Any:
    """`backend_class` on `built`'s problem asking for `names`, its mask level bound."""
    request = built.run_request.for_run(stats=StatsSpec(names=names))
    backend = backend_class(
        built.problem, request, grid=built.grid, options=built.options
    )
    backend.bind_crystal_statistics(mask_warning=None)
    return backend, request


@pytest.mark.parametrize("backend_class", BACKENDS)
@pytest.mark.parametrize("name", FINITE_GROUPS)
def test_a_state_that_is_not_finite_is_refused_for_any_statistic(
    backend_class: type, name: str
):
    """A launch carrying NaN at its largest sample (active, loaded as given): the
    launch plane's statistic raises ``BackendError`` with solprop's text on both
    backends, before any reduction meets the NaN, for one statistic of each group."""
    built = remaining.off_mask_built()
    state = np.array(remaining.off_mask_state())
    state.flat[int(np.argmax(np.abs(state)))] = complex(math.nan, 0.0)
    backend, request = _bound(backend_class, built, (name,))
    try:
        with (
            pytest.raises(BackendError) as refused,
            launched(backend, built.problem, request, field=state),
        ):
            pass
    finally:
        backend.close()
    assert str(refused.value) == (
        f"statistics [{name!r}] on the line crystal route need a finite state, and "
        "this one holds a value that is not finite"
    )


def _two_node_state(built: Built) -> np.ndarray:
    """The launch's brightest column spectrum at the line's nodes 0 and 1 alone, taken
    to the columns (the forward transform of the node field) and kept on the sample
    mask: each node's closure is no longer its field's, and the signed fluence is
    negative beyond its budget at a node (the reference refuses it: premise of the
    test that reads it)."""
    launch = rows.reference_states(built).launch
    spectrum = launch[int(np.argmax(np.sum(np.abs(launch) ** 2, axis=(1, 2))))]
    nodes = np.zeros_like(launch)
    nodes[0] = spectrum
    nodes[1] = spectrum
    admitted = np.asarray(remaining.tables_of(built).admitted)
    return np.fft.fft(nodes, axis=0) * admitted[:, None, :]


@pytest.mark.medium
@pytest.mark.parametrize("backend_class", BACKENDS)
def test_a_fluence_negative_beyond_its_budget_is_refused_in_a_run(backend_class: type):
    """On the crystal line, a state whose signed fluence lies below minus its budget at
    a node: the launch plane's ``beam_radius`` raises ``BackendError`` ("nonnegative
    fluence profile") on both backends, native through its own crystal evaluation
    (the block it packs, the budget from the largest magnitude)."""
    built = _built_nodes(LINE)
    state = _two_node_state(built)
    backend, request = _bound(backend_class, built, ("beam_radius",))
    try:
        with (
            pytest.raises(BackendError, match="nonnegative fluence profile"),
            launched(backend, built.problem, request, field=state),
        ):
            pass
    finally:
        backend.close()
