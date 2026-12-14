# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later
"""The crystal route's whole-plane statistics on native against ``numpy_ref`` (SEP 8).

**The energy** (section 6.5). Native's energy, ``K sum w_c w_b |a|^2`` over every
sample of the state it holds, is its own reduction on the state where it lives. Loaded
with a row's launch, it is the reference's ``crystal_energy`` of the reference's launch
(masked to the sample mask, as the session loads it), on six rows of the three kinds at
both oversamplings: within the energy's movement under the load's field bound, widened
by the rounding of a sum over every sample (``gamma(n_columns n_omega)``).

**The whole-plane statistics** (section 6.5): ``branch_energy``, ``energy_window``,
``beam_spectrum``, ``spectral_flux``, ``branch_spectrum``, ``region_spectrum``,
``product_margin_share`` and ``absorbed_power``, finished on the host from the state's
whole-plane sums, are the reference's on every statistics row at its launch and after
its steps, within ``statistic_rule``'s bound; their shapes are the catalogue's; the
energy alone takes no pass of the sums; the evanescent channel reads exactly zero on a
masked state; a crystal line's region whose ``q_y`` interval excludes zero reads
exactly zero, with no far-field tables formed.

**The refusals** (section 11). A statistic of the route that native does not evaluate
yet is refused by name where the request is lowered; a statistic outside the route's
set is refused natively by the plan's own check. A mask-share warning level is refused
by name (it needs ``mask_shares``); no level is bound, and a session's close forgets
the binding.
"""

import dataclasses
import re
from typing import Any

import numpy as np
import pytest

import parity_ladder
from backends import crystal_rows, crystal_statistics_rows
from backends.crystal_cases import GRID, KINDS, LENGTH, make_crystal_problem
from backends.crystal_statistics_rows import WHOLE_PLANE
from backends.spatial_cases import make_problem
from bounds import gamma
from parity_ladder import Row
from sessions.runs import load_native, run, to_planes
from solprop.backends.crystal_statistics import crystal_energy
from solprop.backends.numpy_ref import NumpyRefBackend
from solprop.backends.spatial import FarFieldTables
from solprop.constants import EPS0, C
from solprop.driver.routes import crystal as crystal_route
from solprop.exceptions import BackendError, ProcessingError
from solprop.fourier import energy_weights
from solprop.grid import FieldGrid, FreeGrid
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.spatial import SpatialMedium
from solprop.stats import StatsSpec
from solprop.stats.catalogue import CATALOGUE, CRYSTAL_SHAPES, CRYSTAL_STATISTICS
from solprop.translate.routes import CrystalKind, crystal_tables_of

solprop_native = pytest.importorskip("solprop_native")
from solprop_native import (  # noqa: E402  # pyright: ignore[reportMissingImports]
    NativeBackend,
    backend,
)
from solprop_native import (  # noqa: E402  # pyright: ignore[reportMissingImports]
    _lowering as lowering,
)
from solprop_native import (  # noqa: E402  # pyright: ignore[reportMissingImports]
    _statistics as native_statistics,
)
from solprop_native import (  # noqa: E402  # pyright: ignore[reportMissingImports]
    session as native_session,
)
from solprop_native._core import (  # noqa: E402  # pyright: ignore[reportMissingImports, reportMissingModuleSource]
    StatisticsPlan,
    _testing,
)

K = 0.5 * EPS0 * C
"""The energy's intensity factor, ``epsilon_0 c / 2``, W/(V/m)^2."""

_ENERGY_ROWS = (
    "crystal plane wave chi2 n_to/n_t 2",
    "crystal line chi2 n_to/n_t 2",
    "crystal cartesian 9x12 chi2 n_to/n_t 2",
    "crystal plane wave chi2+kerr n_to/n_t 4",
    "crystal line chi2+kerr n_to/n_t 4",
    "crystal line chi2 n_to/n_t 2 Re D",
)


def _energy_rows() -> list[object]:
    rows = {row.id: row for row in crystal_rows.base_rows()}
    return [
        pytest.param(
            rows[name],
            id=name,
            marks=[pytest.mark.medium] if rows[name].medium else [],
        )
        for name in _ENERGY_ROWS
    ]


@pytest.mark.parametrize("row", _energy_rows())
def test_native_s_energy_seam_is_the_reference_s(row: Row):
    built = row.build()
    launch = crystal_statistics_rows.reference_states(built).launch
    tables = crystal_tables_of(built.problem.route)
    assert tables is not None
    weights = energy_weights(built.grid.n_omega, built.grid.dt, kind="field")
    expected = crystal_energy(launch, tables, weights)
    native = NativeBackend(
        built.problem, built.run_request, grid=built.grid, options=built.options
    )
    try:
        workspace = load_native(native, launch)
        found = _testing.crystal_energy(workspace, K, np.ascontiguousarray(weights))
    finally:
        native.close()
    # Premise: the launch has energy.
    assert expected > 0.0
    bound = crystal_rows.state_energy_bound(
        launch,
        crystal_rows.field_bound(0, built) + gamma(launch.size),
        built,
    )
    assert abs(found - expected) <= bound, (found, expected, bound)


# -- the refusals ---------------------------------------------------------------------

NATIVE = "is not run on the crystal route by solprop-native"
"""The native workspace's refusal, after the feature's name."""


def _bypassed(monkeypatch) -> None:
    """Bypass the session's and the lowering's refusals and the adapter's own check of
    the names, so that a plan the route does not evaluate reaches native."""
    monkeypatch.setattr(native_session, "crystal_refusal", lambda *_: None)
    monkeypatch.setattr(lowering, "crystal_refusal", lambda *_: None)
    monkeypatch.setattr(native_statistics, "uncovered", lambda *_: ())


def _refused_natively(message: str) -> Any:
    return pytest.raises((ValueError, BackendError), match=message)


def _asking(name: str) -> StatsSpec:
    """`name` alone, with the windows and regions it reads."""
    return StatsSpec(
        names=(name,),
        energy_windows=np.asarray(crystal_statistics_rows.WINDOWS),
        spectral_regions=np.asarray(crystal_statistics_rows.REGIONS),
    )


@pytest.mark.parametrize("name", crystal_statistics_rows.WHOLE_PLANE)
def test_each_whole_plane_statistic_is_lowered_and_run_by_name(name: str):
    """Each whole-plane statistic passes the lowering's and the session's checks and
    runs on native, its value read at every observed plane."""
    problem, request = make_crystal_problem("plane_wave")
    asked = request.for_run(stats=_asking(name))
    assert lowering.crystal_refusal(problem, asked) is None
    assert native_session.refusal(problem, asked) is None
    native = NativeBackend(problem, asked)
    try:
        native.bind_crystal_statistics(mask_warning=None)
        result = run(native, problem, asked)
    finally:
        native.close()
    assert result.observations
    assert all(name in one.stats for one in result.observations)


def test_a_statistic_the_crystal_route_never_evaluates_is_refused_natively_by_name():
    """``fwhm_t`` stays refused on the route (the catalogue refuses it first on every
    backend, and the adapter lowers no output for it): by the lowering, naming the
    statistics the route evaluates; and by the native plan's own check as a plan of it
    is built from the lowered values. The start's own refusal of such a plan is held
    by ``CrystalStatistics.AStartRefusesAPlanOutsideTheRoutesSet``."""
    problem, request = make_crystal_problem("plane_wave")
    asked = request.for_run(stats=StatsSpec(names=("fwhm_t",)))
    reason = lowering.crystal_refusal(problem, asked)
    assert reason is not None
    evaluated = native_statistics.ADMITTED_CRYSTAL_STATISTICS
    assert reason == (
        "solprop-native's crystal route does not run statistics ('fwhm_t',) (it "
        f"evaluates {repr(evaluated) if evaluated else 'none'})"
    )
    lowered = native_statistics.lower(
        problem, request.observation.stats, (), grid=GRID, z_end=LENGTH
    )
    values = dict(lowered.values, outputs=[native_statistics.STATISTIC_IDS["fwhm_t"]])
    with _refused_natively(
        re.escape("statistic `fwhm_t` is not evaluated on the crystal route")
    ):
        StatisticsPlan(values)


def test_a_mask_warning_level_is_refused_by_name_on_native():
    problem, request = make_crystal_problem("plane_wave")
    native = NativeBackend(problem, request)
    try:
        with pytest.raises(BackendError) as refused:
            native.bind_crystal_statistics(mask_warning=0.1)
        text = str(refused.value)
        assert "mask_warning = 0.1" in text
        assert "mask_shares" in text
        assert not native._crystal_statistics_bound  # pyright: ignore[reportPrivateUsage]
    finally:
        native.close()


def test_binding_no_warning_is_accepted_and_the_session_s_close_forgets_it():
    problem, request = make_crystal_problem("plane_wave")
    native = NativeBackend(problem, request)
    try:
        assert not native._crystal_statistics_bound  # pyright: ignore[reportPrivateUsage]
        native.bind_crystal_statistics(mask_warning=None)
        assert native._crystal_statistics_bound  # pyright: ignore[reportPrivateUsage]
        # A run's session, closed at its end, forgets it, as the reference's does.
        run(native, problem, request)
        assert not native._crystal_statistics_bound  # pyright: ignore[reportPrivateUsage]
    finally:
        native.close()


def test_binding_is_refused_on_another_route_and_on_a_closed_backend():
    problem, request = make_crystal_problem("plane_wave")
    native = NativeBackend(problem, request)
    native.close()
    with pytest.raises(BackendError, match="closed"):
        native.bind_crystal_statistics(mask_warning=None)
    grid = FieldGrid.from_limits(1e-4, 800e-9, (600e-9, 1.2e-6), 150e-15)
    space = FreeGrid(4e-4, 8, 5e-4, 8, collar_fraction=0)
    pulse = SpatialPulse(
        GaussianPulse(wavelength=800e-9, fwhm=30e-15, energy=3e-9), 100e-6
    )
    initial = pulse.build(grid, space, medium=SpatialMedium()) * grid.active_mask
    other, other_request = make_problem(grid, space, initial, [])
    assert crystal_tables_of(other.route) is None
    plain = NativeBackend(other, other_request)
    try:
        with pytest.raises(BackendError, match="has none"):
            plain.bind_crystal_statistics(mask_warning=None)
    finally:
        plain.close()


def test_a_crystal_line_forms_no_far_field_tables(monkeypatch):
    """A crystal route has no far field: its regions are read from its own tables
    (SEP 8 section 6.5), and the reference forms no far-field tables on it.

    A region whose ``q_y`` interval excludes zero holds no column of a line, which the
    far-field tables refuse (``ProcessingError``); on the crystal route it is the
    route's own region and selects nothing. Native forms no tables either: the plan
    is lowered with no apertures and the run's ``region_spectrum`` is exactly zero,
    as the reference's. Exactly, on any platform: every column of a line stores
    ``q_y = 0.0 - 0.0 = 0.0`` (asserted), which ``1 <= q_y`` excludes, so the region's
    sum adds no term to its ``0.0`` and ``K density 0.0`` is ``0.0``.
    """
    problem, request = make_crystal_problem("line")
    spec = StatsSpec(
        names=("region_spectrum",),
        spectral_regions=np.array([[-np.inf, np.inf, 1.0, 2.0]]),
    )
    asked = request.for_run(stats=spec)
    # Premises: the far-field tables refuse this region on this line, and the line's
    # every stored q_y is exactly zero.
    with pytest.raises(ProcessingError, match="excludes zero"):
        FarFieldTables(problem, spec)
    tables = crystal_tables_of(problem.route)
    assert tables is not None
    assert np.all(np.asarray(tables.q)[:, 1] == 0.0)
    formed: list[object] = []

    def spy(*args: Any) -> FarFieldTables:
        formed.append(args)
        return FarFieldTables(*args)

    monkeypatch.setattr(backend, "FarFieldTables", spy)
    monkeypatch.setattr(native_session, "FarFieldTables", spy)
    lowered: list[tuple[object, Any]] = []
    original = native_statistics.lower

    def lower(*args: Any, **kwargs: Any) -> Any:
        lowering_ = original(*args, **kwargs)
        lowered.append((kwargs.get("apertures"), lowering_.values))
        return lowering_

    monkeypatch.setattr(native_session, "lower", lower)
    native = NativeBackend(problem, asked)
    try:
        assert native._far_field is None  # pyright: ignore[reportPrivateUsage]
        native.bind_crystal_statistics(mask_warning=None)
        ours = run(native, problem, asked)
    finally:
        native.close()
    assert formed == []
    [(apertures, values)] = lowered
    assert apertures is None
    assert np.asarray(values["apertures"]).size == 0
    np.testing.assert_array_equal(values["regions"], spec.spectral_regions)
    reference = NumpyRefBackend(problem, asked, grid=GRID)
    try:
        reference.bind_crystal_statistics(mask_warning=None)
        theirs = run(reference, problem, asked)
    finally:
        reference.close()
    n_omega = problem.shape[-1]
    assert len(ours.observations) == len(theirs.observations) >= 2
    for mine, their in zip(ours.observations, theirs.observations, strict=True):
        found = np.asarray(mine.stats["region_spectrum"])
        expected = np.asarray(their.stats["region_spectrum"])
        assert found.shape == expected.shape == (1, n_omega)
        assert np.all(expected == 0.0)
        assert np.all(found == 0.0)


@pytest.mark.parametrize("kind", KINDS)
def test_the_session_s_own_check_admits_every_statistic_of_the_route(kind: CrystalKind):
    """Past the crystal route's refusals, the session's check of the names declares
    the crystal route's statistics, as the reference's admission does: a plane wave
    reads as no modal run and a line as no spatial one."""
    problem, _ = make_crystal_problem(kind)
    spec = StatsSpec(
        names=crystal_statistics_rows.COMPARED_STATISTICS,
        energy_windows=np.asarray(crystal_statistics_rows.WINDOWS),
        spectral_regions=np.asarray(crystal_statistics_rows.REGIONS),
    )
    assert native_session._statistics_refusal(problem, spec) is None  # pyright: ignore[reportPrivateUsage]


# -- the whole-plane statistics against the reference ---------------------------------


def _whole_plane_cuts() -> list[object]:
    """Every statistics row cut to the whole-plane statistics it asks for, without its
    monitor: the rows run on a build with these statistics alone."""
    cuts = []
    for row in crystal_statistics_rows.statistics_rows():
        asked = crystal_statistics_rows.case_of(row).stats
        cut = crystal_statistics_rows.cut(
            row,
            stats=tuple(name for name in asked if name in WHOLE_PLANE),
            monitor=False,
        )
        cuts.append(pytest.param(cut, id=row.id))
    return cuts


@pytest.mark.medium
@pytest.mark.parametrize("row", _whole_plane_cuts())
def test_each_whole_plane_statistic_is_the_reference_s_at_launch_and_after_the_steps(
    row: Row,
):
    """``parity_ladder.check`` of native against the reference on the row's ``launch``
    and ``steps`` rungs: every whole-plane statistic it asks for within its rule's
    bound (``statistic_rule``: the energy form on the statistic's samples under the
    rung's field bound, plus the rounding of its sums), and the field rungs and the
    guard as the row declares them.

    Medium: a ladder run of the row on both backends (seconds on the 9 x 12 and 20 x
    22 planes)."""
    readings = parity_ladder.check(NativeBackend, row)
    compared = {reading.rung for reading in readings}
    asked = crystal_statistics_rows.case_of(row).stats
    assert asked
    assert {f"{rung} {name}" for rung in ("launch", "steps") for name in asked} <= (
        compared
    )


def test_energy_alone_takes_the_energy_reduction_only():
    """With ``energy`` alone the plan reads the state's energy reduction and no pass of
    the whole-plane sums (the reference's own shortcut); with another whole-plane
    statistic beside it, one pass a plane."""
    problem, request = make_crystal_problem("line")
    counts = []
    for names in (("energy",), ("energy", "branch_energy")):
        asked = request.for_run(stats=StatsSpec(names=names))
        native = NativeBackend(problem, asked)
        try:
            native.bind_crystal_statistics(mask_warning=None)
            result = run(native, problem, asked)
            passes = _testing.crystal_counters(native._workspace)["sums"]  # pyright: ignore[reportPrivateUsage]
        finally:
            native.close()
        counts.append((passes, len(result.observations)))
    (alone, _), (beside, planes) = counts
    assert planes >= 2
    assert alone == 0
    assert beside == planes


def test_the_evanescent_channel_is_exactly_zero_at_every_plane():
    """On the cutoff line, whose in-band samples off the sample mask hold no content:
    the state is masked to the sample mask at its load and at every step's finish,
    each capped sample is then exactly ``0``, so every term of the capped sum is
    ``w_c w_b 0 = 0`` and ``K 2 alpha_E 0`` is ``0.0`` on any platform. Read at every
    edge of the schedule."""
    (row,) = [
        one
        for one in crystal_statistics_rows.statistics_rows()
        if one.id == "crystal cutoff line temporal split statistics"
    ]
    built = crystal_statistics_rows.cut(
        row, stats=("energy", "absorbed_power"), monitor=False
    ).build()
    tables = crystal_tables_of(built.problem.route)
    assert tables is not None
    capped = ~np.asarray(tables.admitted) & np.asarray(built.grid.active_mask)
    assert np.count_nonzero(capped) > 0
    schedule = built.run_request.stepper.schedule
    assert schedule is not None
    edges = [float(edge) for edge in schedule.edges[1:]]
    every = to_planes(built.run_request, edges)
    backend_ = parity_ladder._backend(  # pyright: ignore[reportPrivateUsage]
        NativeBackend, dataclasses.replace(built, run_request=every), every
    )
    result = run(backend_, built.problem, every, owns=True)
    channels = [float(one.stats["absorbed_power"][2]) for one in result.observations]
    assert len(channels) == 1 + len(edges)
    assert all(channel == 0.0 for channel in channels)


def test_a_statistic_that_waits_is_refused_by_name():
    """In a plan otherwise of the whole-plane statistics, on the crystal line, each
    statistic native does not evaluate yet is refused by name, alone: the lowering's
    reason and the backend's error name it and none of the admitted ones. The names
    that wait are the catalogue's crystal set less the adapter's, which is the
    driver's list of them; once none waits, there is none to refuse."""
    problem, request = make_crystal_problem("line")
    admitted = native_statistics.ADMITTED_CRYSTAL_STATISTICS
    waiting = set(CRYSTAL_STATISTICS) - set(admitted)
    assert waiting == set(crystal_route._NATIVE_PENDING)  # pyright: ignore[reportPrivateUsage]
    assert set(WHOLE_PLANE) <= set(admitted)
    for name in sorted(waiting):
        spec = StatsSpec(
            names=(*WHOLE_PLANE, name),
            energy_windows=np.asarray(crystal_statistics_rows.WINDOWS),
            spectral_regions=np.asarray(crystal_statistics_rows.REGIONS),
        )
        asked = request.for_run(stats=spec)
        expected = (
            f"solprop-native's crystal route does not run statistics ('{name}',) (it "
            f"evaluates {admitted!r})"
        )
        assert lowering.crystal_refusal(problem, asked) == expected, name
        with pytest.raises(BackendError) as refused:
            NativeBackend(problem, asked)
        assert expected in str(refused.value), name


def _shape(name: str, n_windows: int, n_omega: int, n_regions: int) -> tuple[int, ...]:
    """The catalogue's shape of a crystal statistic, read from its text."""
    text = CRYSTAL_SHAPES.get(name, CATALOGUE[name].shape)
    sizes = {"n_windows": n_windows, "n_omega": n_omega, "n_regions": n_regions}
    axes = [axis.strip() for axis in text.strip("()").split(",") if axis.strip()]
    return tuple(sizes[axis] if axis in sizes else int(axis) for axis in axes)


@pytest.mark.parametrize("count", [1, 2, 3])
def test_the_shapes_are_the_catalogue_s(count: int):
    """Each whole-plane statistic unpacks to ``CRYSTAL_SHAPES``' shape (the
    catalogue's where the route keeps it), with one, two and three windows and
    regions, and to the reference's at every plane."""
    regions = (*crystal_statistics_rows.REGIONS, (-np.inf, np.inf, -np.inf, np.inf))
    problem, request = make_crystal_problem("line")
    spec = StatsSpec(
        names=WHOLE_PLANE,
        energy_windows=np.asarray(crystal_statistics_rows.WINDOWS[:count]),
        spectral_regions=np.asarray(regions[:count]),
    )
    asked = request.for_run(stats=spec)
    results = []
    for backend_class in (NativeBackend, NumpyRefBackend):
        one = backend_class(problem, asked, grid=GRID)
        try:
            one.bind_crystal_statistics(mask_warning=None)
            results.append(run(one, problem, asked))
        finally:
            one.close()
    ours, theirs = results
    n_omega = problem.shape[-1]
    assert len(ours.observations) == len(theirs.observations) >= 2
    for mine, their in zip(ours.observations, theirs.observations, strict=True):
        for name in WHOLE_PLANE:
            shape = _shape(name, count, n_omega, count)
            assert np.shape(mine.stats[name]) == shape, name
            assert np.shape(their.stats[name]) == shape, name
