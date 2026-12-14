# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The crystal route's on-axis statistics on native, against the reference.

``on_axis_intensity`` and ``on_axis_spectrum`` (solprop SEP 8 section 6.5): the
columns contracted with the on-axis weights into the field and its closure ``Z0
(H_y, -H_x)`` at x = y = 0, then the peak over the coarse samples of ``K sum_p Re(z(E_p)
conj(z(G_p)))`` and the spectrum ``K (w_b / d_omega) sum_p Re(E_p conj(G_p))``. Each
remaining statistics row (``backends.crystal_remaining_rows.remaining_rows``) cut to
its on-axis statistics and run on both backends, each within ``remaining_rule``'s
bound at the launch and after the steps; native's four on-axis rows against the
reference's field and closure contracted with ``geometry.on_axis`` on the reference's
own states; on the plane wave the on-axis intensity and the total power within both
bounds; the catalogue's shapes; and the bytes of the part's ledger row.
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
from bounds import gamma
from parity_ladder import Built, Row
from sessions.runs import load_native, run
from solprop.backends.numpy_ref import NumpyRefBackend
from solprop.constants import EPS0, C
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

PLANE_WAVE = "crystal plane wave remaining statistics n_to/n_t 4"
"""The row whose one column is the axis: its on-axis intensity is the total power."""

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
