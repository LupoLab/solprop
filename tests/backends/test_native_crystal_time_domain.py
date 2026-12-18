# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The crystal route's time-domain statistics on native, against the reference.

``peak_power``, ``peak_power_window`` and ``peak_power_total`` (solprop SEP 8 section
6.5): the maxima over the coarse samples of the column-summed axial Poynting flux of
each branch, of each window's light per branch and of the branch-summed field. Each
remaining statistics row (``backends.crystal_remaining_rows.remaining_rows``) cut to
its time-domain statistics and run on both backends, every statistic within
``remaining_rule``'s bound at the launch and after the steps; native's power rows
against the written-out rows (``crystal_remaining_rows.time_domain``) on the
reference's own states, within the same derivation's bound with no field movement;
on a plane of two transverse axes the total apart from the analytic flux; the default
set's statistic taking two passes; no field bit moved by asking for them; the
catalogue's shapes; and the bytes of the part's ledger row.
"""

import dataclasses
from functools import partial
from typing import Any

import numpy as np
import pytest

import parity_ladder
from backends import crystal_remaining_rows as remaining
from backends import crystal_statistics_rows as rows
from backends.crystal_cases import GRID, LENGTH, make_crystal_problem
from parity_ladder import Built, Row
from sessions.runs import load_native, pin_plans, run, saved
from solprop.backends.numpy_ref import NumpyRefBackend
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

TIME_DOMAIN = remaining.TIME_DOMAIN

CARTESIAN = (
    "crystal cartesian 9x12 remaining statistics",
    "crystal cartesian 37x42 driver remaining statistics",
)
"""The rows of a plane with two transverse axes: the only rows on which the summed
field's flux and the analytic flux part (``remaining_rows``)."""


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
    """The time-domain statistics `row` asks for."""
    return tuple(
        name for name in rows.case_of(_inner(row)).stats if name in TIME_DOMAIN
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


def _time_domain_cut(row: Row) -> Row:
    """`row` asking for its time-domain statistics alone, without its monitor."""
    return _cut(row, _asked(row))


def _asks_time_domain(row: Row) -> bool:
    """Whether `row` is a statistics row's (not the off-mask row's supplied launch)
    asking for a time-domain statistic."""
    build = row.build
    assert isinstance(build, partial)
    return isinstance(build.args[0], partial) and bool(_asked(row))


def _params() -> list[Any]:
    return [
        pytest.param(row, id=row.id, marks=[pytest.mark.medium] if row.medium else [])
        for row in remaining.remaining_rows()
        if _asks_time_domain(row)
    ]


def _row(name: str) -> Row:
    (row,) = [one for one in remaining.remaining_rows() if one.id == name]
    return row


# -- against the reference -------------------------------------------------------------


@pytest.mark.parametrize("row", _params())
def test_each_time_domain_statistic_is_the_reference_s_at_the_launch_and_after_the_steps(  # noqa: E501 - the name states the claim
    row: Row,
):
    """``parity_ladder.check`` of native against the reference on the row's ``launch``
    and ``steps`` rungs, the row asking for its time-domain statistics alone (no
    monitor): each within ``remaining_rule``'s bound (a sup movement of every analytic
    signal under the rung's field bound, the transforms' rounding and native's ``F_H``
    rounding, carried through ``Re(E H*)`` to the peak)."""
    cut = _time_domain_cut(row)
    readings = parity_ladder.check(NativeBackend, cut)
    asked = _asked(row)
    assert asked
    compared = {reading.rung for reading in readings}
    assert {f"{rung} {name}" for rung in ("launch", "steps") for name in asked} <= (
        compared
    )


def _lowered_plan(built: Built, names: tuple[str, ...]) -> Any:
    """The native plan of `names` on the row, its windows the row's."""
    spec = built.run_request.observation.stats
    lowering = statistics.lower(
        built.problem, spec, names, grid=built.grid, z_end=LENGTH
    )
    assert lowering.plan is not None
    return lowering.plan


def _native_rows(built: Built, state: np.ndarray) -> np.ndarray:
    """Native's power rows of `state`, ``(3 + 2 n_windows, n_t)``, after a bind of the
    three statistics with the row's windows."""
    request = built.run_request.for_run(
        stats=StatsSpec(
            names=TIME_DOMAIN,
            energy_windows=built.run_request.observation.stats.energy_windows,
        )
    )
    native = parity_ladder._backend(NativeBackend, built, request)  # pyright: ignore[reportPrivateUsage]
    try:
        workspace = load_native(native, state)
        _testing.crystal_bind_statistics(workspace, _lowered_plan(built, TIME_DOMAIN))
        return np.asarray(_testing.crystal_power_rows(workspace))
    finally:
        native.close()


def _rows_params() -> list[Any]:
    return [
        pytest.param(
            row.id, id=row.id, marks=[pytest.mark.medium] if row.medium else []
        )
        for row in remaining.remaining_rows()
        if _asks_time_domain(row)
    ]


@pytest.mark.parametrize("name", _rows_params())
def test_the_power_rows_are_the_reference_s(name: str):
    """On the reference's launch and finished states of each row, native's power rows
    (``_testing.crystal_power_rows``: each branch's, the summed field's, each window's
    two) are the written-out rows (``crystal_remaining_rows.time_domain``, equal to the
    reference's ``_time_domain`` rows to rounding) at every coarse sample, within
    ``time_bounds`` at no field movement: the transforms' rounding, native's ``F_H``
    rounding and the sums' own, which bound ``max_t |S' - S|``."""
    built = _time_domain_cut(_row(name)).build()
    states = rows.reference_states(built)
    gates = remaining.gates(built)
    for label, state in (
        ("launch", states.launch),
        ("last", states.steps[-1].finished),
    ):
        found = _native_rows(built, state)
        written = remaining.time_domain(built, state)
        bounds = remaining.time_bounds(built, state, 0.0)
        assert found.shape == (3 + 2 * len(gates), built.grid.n_t), label
        expected = [
            written["_branches"][0],
            written["_branches"][1],
            written["_total"],
        ]
        for gate in gates:
            windowed = remaining.time_domain(built, np.where(gate, state, 0.0))
            expected += [windowed["_branches"][0], windowed["_branches"][1]]
        limits = [bounds["peak_power"]] * 2 + [bounds["peak_power_total"]]
        limits += [bounds["peak_power_window"]] * (2 * len(gates))
        for index, (ours, theirs, limit) in enumerate(
            zip(found, expected, limits, strict=True)
        ):
            assert limit > 0.0
            departure = float(np.max(np.abs(ours - theirs)))
            assert departure < limit, (
                f"{label} row {index}: {departure:.3e} against {limit:.3e} "
                f"({departure / limit:.3g} bounds)"
            )


@pytest.mark.medium
@pytest.mark.parametrize("name", CARTESIAN)
def test_peak_power_total_is_not_the_analytic_flux_on_a_plane(name: str):
    """On both planes of two transverse axes, at the launch and after the steps,
    native's ``peak_power_total`` is the reference's within its bound; after the steps
    it lies more than 1000 of those bounds from native's own ``analytic_flux`` (the
    peak of the branch-diagonal power): the total is the flux of the summed field, not
    the analytic flux. At the launch the two lie closer (measured: 233 bounds on the 9 x
    12 plane, 69 on the 37 x 42 one, the reference's own gap the same), so the launch
    is held to the parity alone.

    Medium: both backends march the plane (the 37 x 42 one through its two steps)."""
    cut = _cut(_row(name), ("peak_power_total", "analytic_flux"))
    built = cut.build()
    for rung in ("launch", "steps"):
        ours = parity_ladder.RUNGS[rung](NativeBackend, built, cut)
        theirs = parity_ladder.reference(built, rung, cut)
        mine = ours if rung == "launch" else ours.statistics
        their = theirs if rung == "launch" else theirs.statistics
        bound = remaining.remaining_rule(
            built, "peak_power_total", cut.rungs[rung](built)
        ).bound
        total = float(mine["peak_power_total"])
        assert abs(total - float(their["peak_power_total"])) < bound, rung
        if rung == "steps":
            assert abs(total - float(mine["analytic_flux"])) > 1000.0 * bound


def test_the_plane_wave_s_launch_time_domain_statistics_are_the_reference_s():
    """The fast hold on the group's values: on the plane wave, the smallest row, the
    three time-domain statistics at the launch are the reference's within
    ``remaining_rule``'s bound (the medium rows hold every row and the steps)."""
    departures = _launch_departures(
        "crystal plane wave remaining statistics n_to/n_t 4", TIME_DOMAIN
    )
    assert all(departure <= 1.0 for departure in departures.values()), departures


# -- the passes, the field, the shapes and the bytes -----------------------------------


def _line(names: tuple[str, ...], n_windows: int = 0) -> tuple[Any, Any]:
    problem, request = make_crystal_problem("line")
    spec = StatsSpec(
        names=names,
        energy_windows=np.asarray(rows.WINDOWS[:n_windows]).reshape(-1, 2),
    )
    return problem, request.for_run(stats=spec)


def test_the_default_set_s_statistic_takes_two_passes():
    """``peak_power_total`` alone, the one time-domain statistic of the default set,
    takes two passes a reading (one a pair of components, the branches summed in the
    pack): one reading of a loaded state, on the crystal line."""
    problem, asked = _line(("peak_power_total",))
    native = NativeBackend(problem, asked, grid=GRID)
    try:
        native.bind_crystal_statistics(mask_warning=None)
        workspace = load_native(native, parity_ladder.masked_launch(problem))
        plan = statistics.lower(
            problem,
            asked.observation.stats,
            ("peak_power_total",),
            grid=GRID,
            z_end=LENGTH,
        ).plan
        assert plan is not None
        _testing.crystal_bind_statistics(workspace, plan)
        _testing.crystal_power_rows(workspace)
        assert _testing.crystal_pass_counts(workspace)[0] == 2
    finally:
        native.close()


def test_asking_for_the_time_domain_statistics_changes_no_field_bit(monkeypatch):
    """The power rows are formed in the monitor's rows, which no march reads before it
    rewrites them, and in views of their own: the crystal line's saved fields are the
    same bits with and without the three asked (the rows were formed: premise).
    Premise for the bits of two workspaces: the same plans (``pin_plans``)."""
    pin_plans(monkeypatch)
    fields = []
    passes = []
    for names in (("energy", *TIME_DOMAIN), ("energy",)):
        problem, asked = _line(names, n_windows=2)
        native = NativeBackend(problem, asked, grid=GRID)
        try:
            native.bind_crystal_statistics(mask_warning=None)
            result = run(native, problem, asked)
            passes.append(_testing.crystal_pass_counts(native._workspace)[0])
        finally:
            native.close()
        fields.append([np.asarray(field) for _, field in saved(result)])
    assert passes[0] > 0
    assert passes[1] == 0
    assert len(fields[0]) == len(fields[1]) >= 1
    for ours, theirs in zip(*fields, strict=True):
        assert np.array_equal(ours.view(np.uint64), theirs.view(np.uint64))


SUCCESSIVE = (
    (("energy", "peak_power_window"), 1),
    (("energy", "peak_power_window"), 2),
    (("energy", "peak_power_total"), 0),
)
"""Three runs' statistics and window counts, one after another on one backend: one
window, then two, then fewer time-domain statistics and no window."""


def _readings(backend: Any, problem: Any, request: Any) -> tuple[list[Any], int]:
    """A run's statistics at every plane, and on native its time-domain passes since
    the run's load; the level bound first (each session's close forgets it)."""
    backend.bind_crystal_statistics(mask_warning=None)
    result = run(backend, problem, request)
    passes = 0
    if isinstance(backend, NativeBackend):
        passes = _testing.crystal_pass_counts(backend._workspace)[0]  # pyright: ignore[reportPrivateUsage]
    return [dict(event.stats) for event in result.observations], passes


@pytest.mark.parametrize(
    "backend_class", [NativeBackend, NumpyRefBackend], ids=["native", "numpy_ref"]
)
def test_a_later_run_on_one_backend_takes_its_own_windows_and_statistics(
    backend_class: type, monkeypatch: pytest.MonkeyPatch
):
    """Three runs on one backend of the crystal line (``SUCCESSIVE``): each returns, at
    every plane, the bits a backend built for that run alone returns, and on native
    the same time-domain passes: no run reads an earlier run's windows or forms rows
    only an earlier run asked for (a run's start forgets the last start's request),
    as on the reference. Premise for the bits of two native workspaces: the same
    plans (``pin_plans``)."""
    pin_plans(monkeypatch)
    cases = [_line(names, n_windows=count) for names, count in SUCCESSIVE]
    problem = cases[0][0]
    shared = backend_class(problem, cases[0][1], grid=GRID)
    try:
        later = [_readings(shared, problem, request) for _, request in cases]
    finally:
        shared.close()
    for (names, count), (_, request), (planes, passes) in zip(
        SUCCESSIVE, cases, later, strict=True
    ):
        alone = backend_class(problem, request, grid=GRID)
        try:
            own, own_passes = _readings(alone, problem, request)
        finally:
            alone.close()
        assert passes == own_passes, names
        assert len(planes) == len(own) >= 2
        for found, expected in zip(planes, own, strict=True):
            assert set(found) == set(expected) == set(names)
            for name in names:
                ours = np.asarray(found[name], dtype=np.float64)
                theirs = np.asarray(expected[name], dtype=np.float64)
                assert ours.shape == theirs.shape == _shape(name, count), name
                assert np.array_equal(ours.view(np.uint64), theirs.view(np.uint64))
    if backend_class is NativeBackend:
        # Premise: the third run's reading forms the summed field's rows alone.
        assert later[2][1] == 2 * len(later[2][0])


def _shape(name: str, n_windows: int) -> tuple[int, ...]:
    """The catalogue's shape of a crystal statistic, read from its text."""
    text = CRYSTAL_SHAPES.get(name, CATALOGUE[name].shape)
    axes = [axis.strip() for axis in text.strip("()").split(",") if axis.strip()]
    return tuple(n_windows if axis == "n_windows" else int(axis) for axis in axes)


@pytest.mark.parametrize("count", [1, 3])
def test_the_shapes_are_the_catalogue_s(count: int):
    """Each time-domain statistic unpacks to the catalogue's crystal shape with one
    and three windows, on both backends, at every plane: ``()``, ``(2,)`` and
    ``(n_windows, 2)``."""
    problem, asked = _line(TIME_DOMAIN, n_windows=count)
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
        for name in TIME_DOMAIN:
            shape = _shape(name, count)
            assert np.shape(mine.stats[name]) == shape, name
            assert np.shape(their.stats[name]) == shape, name


@pytest.mark.parametrize("count", [0, 1, 3])
def test_the_rows_bytes_are_exact(count: int):
    """After a start, ``crystal_time_domain`` holds the power rows, ``8 (3 + 2
    n_windows) n_t`` B, the windows' gates, ``n_windows n_omega`` B, and the device
    frequencies, ``8 n_omega`` B (``peak_power_window`` asked over `count` windows,
    the other two alone for none); zero when none of the three is planned."""
    n_t, n_omega = GRID.n_t, GRID.n_omega
    asked = TIME_DOMAIN if count else ("peak_power", "peak_power_total")
    for names, expected in (
        (asked, 8 * (3 + 2 * count) * n_t + count * n_omega + 8 * n_omega),
        (("energy",), 0),
    ):
        problem, asked = _line(names, n_windows=count)
        native = NativeBackend(problem, asked, grid=GRID)
        try:
            native.bind_crystal_statistics(mask_warning=None)
            run(native, problem, asked)
            ledger = native._workspace.diagnostics()["memory_ledger"]
        finally:
            native.close()
        assert ledger["crystal_time_domain"] == expected, names
