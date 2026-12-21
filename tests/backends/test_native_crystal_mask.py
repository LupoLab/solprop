# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later
"""The crystal route's mask diagnostic on native against ``numpy_ref`` (SEP 8).

**The statistic** (section 6.5). ``mask_shares``, the polarisation's content below
and above the band and in band off the sample mask, each over its content on the
mask, then that over the total, is the reference's on every remaining-statistics row
at its launch and after its steps, within ``remaining_rule``'s per-element bounds: the
off-mask line launched from the white state on the mask is the one row with in-band
polarisation off the mask. Native's four class sums are the reference's written-out
sums within their rounding; on the white state, the Kerr plane wave's highest active
bin and a flat window, native is far from each fault's sums (split by the band, summed
per node before the transverse transform, the window left out, the highest active
bin counted above). With nothing on the mask both backends give exact zeros.

**The warning** (section 5.6). A level bound before the run is read at every plane
the run observes, the launch included, whether or not ``mask_shares`` is asked; the
first plane whose share off the mask exceeds it logs one warning a run, on both
backends; a level above the share is silent. With no level and no name no pass runs.
No driver-built run puts polarisation off the mask, so the firing tests run at the
backend on the off-mask line (share 0.20 to 0.21, level ``MASK_LEVEL``), and the
driver's test spies on the level it hands to native, silent on its run. A level bound
once native's session has planned its statistics without ``mask_shares`` is refused
by name. The added plan entry and its hook are unreachable off the crystal route.
"""

import dataclasses
import gc
import logging
import math
import warnings
from collections.abc import Callable
from functools import partial
from typing import Any

import h5py
import numpy as np
import pytest

import parity_ladder
from backends import crystal_remaining_rows as remaining
from backends import crystal_rows
from backends import crystal_statistics_rows as statistics_rows
from backends.crystal_cases import GRID, MASK_LEVEL, flat_window, make_crystal_problem
from backends.spatial_cases import make_problem
from bounds import gamma
from parity_ladder import DETECTION, Built, Row
from sessions.runs import launched, load_native, pin_plans, run
from solprop.backends.crystal_statistics import (
    MaskShares,
    mask_share_ratios,
    warn_mask_share,
)
from solprop.backends.numpy_ref import NumpyRefBackend
from solprop.backends.numpy_ref.crystal_pass import CrystalPass
from solprop.crystal import CrystalLaunch
from solprop.driver import Simulation
from solprop.exceptions import BackendError, DriverError
from solprop.grid import FieldGrid, FreeGrid, PlaneWaveGrid
from solprop.monitor import BoundaryWarning
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.spatial import SpatialMedium
from solprop.stats import StatsSpec
from solprop.translate.routes import CrystalKind, crystal_tables_of

solprop_native = pytest.importorskip("solprop_native")
from solprop_native import (  # noqa: E402  # pyright: ignore[reportMissingImports]
    NativeBackend,
)
from solprop_native import (  # noqa: E402  # pyright: ignore[reportMissingImports]
    session as native_session,
)
from solprop_native._core import (  # noqa: E402  # pyright: ignore[reportMissingImports, reportMissingModuleSource]
    _testing,
)

EPS = float(np.finfo(float).eps)

OFF_MASK = "crystal off-mask line mask statistics"

WARNINGS = "solprop.backends.crystal_statistics"
"""The logger the mask-share warning is logged through, on both backends."""

ABOVE_LEVEL = 0.5
"""A level above the off-mask line's share off the mask (0.202 at the launch, 0.213
after the eight steps, measured; ``crystal_remaining_rows.off_mask_state``)."""


# --- the rows -------------------------------------------------------------------------


def _mask_row(row: Row) -> Row:
    """The remaining row asking for ``mask_shares`` alone, without its monitor, on
    its ``launch`` and ``steps`` rungs; the off-mask row, which asks for ``energy``
    and ``mask_shares`` on its own build, as it is."""
    build = row.build
    assert isinstance(build, partial) and build.func is remaining.named
    inner, row_id = build.args
    if not isinstance(inner, partial):
        return row
    bare = dataclasses.replace(row, build=inner)
    cut = statistics_rows.cut(bare, stats=remaining.MASK, monitor=False)
    return dataclasses.replace(cut, build=partial(remaining.named, cut.build, row_id))


def _rows() -> list[Any]:
    return [
        pytest.param(
            _mask_row(row),
            id=row.id,
            marks=[pytest.mark.medium] if row.medium else [],
        )
        for row in remaining.remaining_rows()
    ]


@pytest.mark.parametrize("row", _rows())
def test_mask_shares_is_the_reference_s_at_the_launch_and_after_the_steps(row: Row):
    """``parity_ladder.check`` of native against the reference on the row's ``launch``
    and ``steps`` rungs: each of the four ratios within its own bound
    (``remaining_rule``), and the field rungs and the guard as the row declares them.
    On the off-mask row the reference's share off the mask is first asserted not
    zero, so that its class is compared."""
    if row.id == OFF_MASK:
        built = row.build()
        sums = remaining.mask_sums(built, remaining.off_mask_state())
        assert remaining.mask_ratios(sums)[2] > 0.0
    readings = parity_ladder.check(NativeBackend, row)
    compared = {reading.rung for reading in readings}
    assert {"launch mask_shares", "steps mask_shares"} <= compared


# --- the class sums -------------------------------------------------------------------


def _native_sums(built: Built, state: np.ndarray) -> tuple[np.ndarray, tuple[int, int]]:
    """Native's four class sums of `state`, loaded as a run's start loads it, and its
    pass counts after them."""
    request = built.run_request.for_run(stats=StatsSpec(names=remaining.MASK))
    native = parity_ladder._backend(NativeBackend, built, request)  # pyright: ignore[reportPrivateUsage]
    try:
        workspace = load_native(native, state)
        sums = np.asarray(_testing.crystal_mask_sums(workspace))
        counts = _testing.crystal_pass_counts(workspace)
    finally:
        native.close()
    return sums, counts


def _sum_bounds(built: Built, state: np.ndarray) -> np.ndarray:
    """Each class sum's rounding bound at `state`: ``crystal_remaining_rows.
    mask_bounds``' terms with no field movement, restated per sum.

    ``tau = 2 x 32 eps`` a level (the fine temporal and the transverse transforms, on
    both backends); the polarisation's error ``G tau ||E|| + tau sqrt(T)``, ``G`` the
    contraction's gradient bound and ``||E||`` the field volume's norm; each sum ``S``
    then moves by ``2 sqrt(S) d + d^2 + gamma(2 m) S``, ``m = 3 N (n_to / 2 + 1)``.
    """
    tables = remaining.tables_of(built)
    grid = built.grid
    p = remaining.crystal_pass(built)
    n = len(state)
    electric = np.asarray(tables.field_map)
    fine = remaining.doubling(grid.n_omega, fine=True)
    lab = remaining.nodes(built, np.einsum("ckjb,cjb->ckb", electric, state))
    largest = float(np.max(np.abs(lab) @ fine) / grid.n_t)
    c2, c3 = remaining.contraction_constants(built)
    node_weights = np.asarray(p._node_weight, float)  # pyright: ignore[reportPrivateUsage]
    node_sum = float(np.sum(node_weights)) * (n if node_weights.size == 1 else 1)
    n_to = p._n_to  # pyright: ignore[reportPrivateUsage]
    levels = math.ceil(math.log2(n_to)) + remaining._transverse_levels(built)  # pyright: ignore[reportPrivateUsage]
    tau = 2 * 32 * EPS * levels
    gradient = math.sqrt(3.0) * (2 * c2 * largest + 3 * c3 * largest**2)
    field_norm = n_to * math.sqrt(3 * node_sum) * largest
    sums = np.array(remaining.mask_sums(built, state, source=p))
    moved = gradient * tau * field_norm + tau * math.sqrt(float(np.sum(sums)))
    reduction = gamma(2 * 3 * n * (n_to // 2 + 1))
    return 2.0 * np.sqrt(sums) * moved + moved**2 + reduction * sums


def _plane_wave() -> Built:
    (row,) = [
        one
        for one in remaining.remaining_rows()
        if one.id == "crystal plane wave remaining statistics n_to/n_t 4"
    ]
    return row.build()


@pytest.mark.parametrize("which", ["off-mask white state", "plane wave launch"])
def test_the_class_sums_are_the_reference_s(which: str):
    """Native's four class sums (below, above, off the mask, on it) of the off-mask
    line's white state and of the n_to/n_t = 4 plane wave's launch are the
    reference's written-out sums, each within its rounding bound; one pass counted."""
    if which == "off-mask white state":
        built = remaining.off_mask_built()
        state = np.array(remaining.off_mask_state())
    else:
        built = _plane_wave()
        state = np.array(parity_ladder.masked_launch(built.problem))
    expected = np.array(remaining.mask_sums(built, state))
    bounds = _sum_bounds(built, state)
    found, (_, passes) = _native_sums(built, state)
    assert passes == 1
    assert np.all(np.abs(found - expected) <= bounds), (found, expected, bounds)
    # Below and on the mask hold content on both; off the mask on the white state.
    assert expected[0] > 0.0 and expected[3] > 0.0
    if which == "off-mask white state":
        assert expected[2] > 0.0


def _rounding(built: Built, state: np.ndarray) -> remaining.MaskBounds:
    return remaining.mask_bounds(built, state, 0.0)


def _far_from(built: Built, state: np.ndarray, faulted: remaining.Sums) -> None:
    """Native's ratios of `state` are the reference's within their rounding and far
    from the faulted sums' ratios (more than DETECTION times the largest bound)."""
    bounds = _rounding(built, state)
    sums, _ = _native_sums(built, state)
    ours = remaining.mask_ratios(remaining.Sums(*map(float, sums)))
    assert np.all(np.abs(ours - bounds.values) <= bounds.ratios), (ours, bounds)
    moved = float(np.max(np.abs(remaining.mask_ratios(faulted) - ours)))
    assert moved > DETECTION * float(np.max(bounds.ratios))


def test_an_off_mask_sample_is_counted_off_the_mask():
    # The white state's in-band polarisation off the mask: split by the band, all of
    # it would count on the mask (1.5e8 roundings, measured on the reference).
    built = remaining.off_mask_built()
    state = np.array(remaining.off_mask_state())
    _far_from(built, state, remaining.mask_sums(built, state, by_mask=False))


def test_the_in_band_sums_are_taken_after_the_transverse_transform():
    # Summed per node with the node weight, before the transform, the in-band classes
    # mix columns on and off the mask (1.2e8 roundings, measured on the reference).
    built = remaining.off_mask_built()
    state = np.array(remaining.off_mask_state())
    _far_from(built, state, remaining.mask_sums(built, state, after_transform=False))


def test_the_temporal_window_enters_the_mask_sums():
    # The white state's polarisation fills the window to its edges: under a flat
    # window its ratios move by 7.4e6 roundings (measured on the reference).
    built = remaining.off_mask_built()
    state = np.array(remaining.off_mask_state())
    flat = Built(
        flat_window(built.problem), built.run_request, built.grid, options=built.options
    )
    _far_from(built, state, remaining.mask_sums(flat, state))


def test_the_highest_active_bin_is_in_band():
    # Unit amplitude at a Kerr-only plane wave's highest active bin: its polarisation
    # there is in band and on the mask; counted above, the ratios move by 3.3e10
    # roundings (measured on the reference).
    built = crystal_rows.built(crystal_rows.variant("plane_wave", "kerr"))
    state = remaining.highest_bin_state(built)
    assert _rounding(built, state).sums.on_mask > 0.0
    _far_from(built, state, remaining.mask_sums(built, state, band_top_above=True))


def test_nothing_on_the_mask_gives_inf_and_zero_on_both_backends():
    """A zero state of the off-mask line: every class sum is exactly 0 on both
    backends (every term is a weight times ``|0|^2``, the synthesis, transforms and
    contraction of zeros being zeros), and its ratios four zeros. The finishing of
    sums ``(1, 0, 2, 0)`` to ``(inf, 0, inf, 0)`` is native's
    ``CrystalMask.NothingOnTheMaskGivesInfAndZero``; here the reference's."""
    assert mask_share_ratios(
        MaskShares(below=1.0, above=0.0, off_mask=2.0, on_mask=0.0)
    ).tolist() == [math.inf, 0.0, math.inf, 0.0]
    built = remaining.off_mask_built()
    zero = np.zeros(built.problem.shape, complex)
    shares = remaining.crystal_pass(built).mask_shares(zero)
    reference = (shares.below, shares.above, shares.off_mask, shares.on_mask)
    assert reference == (0.0, 0.0, 0.0, 0.0)
    found, _ = _native_sums(built, zero)
    assert found.tolist() == [0.0, 0.0, 0.0, 0.0]
    finished = mask_share_ratios(MaskShares(*map(float, found)))
    assert finished.tolist() == [0.0, 0.0, 0.0, 0.0]


# --- the warning ----------------------------------------------------------------------


def _off_mask(names: tuple[str, ...]) -> tuple[Built, Any]:
    built = remaining.off_mask_built()
    return built, built.run_request.for_run(stats=StatsSpec(names=names))


def _bound(backend_class: type, built: Built, request: Any, level: float | None):
    """The backend on the off-mask line, its level bound before the run starts."""
    backend = backend_class(
        built.problem, request, grid=built.grid, options=built.options
    )
    backend.bind_crystal_statistics(mask_warning=level)
    return backend


def _warnings(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [
        record
        for record in caplog.records
        if record.name == WARNINGS and record.levelno == logging.WARNING
    ]


BACKENDS = [
    pytest.param(NumpyRefBackend, id="numpy_ref"),
    pytest.param(NativeBackend, id="native"),
]


@pytest.mark.parametrize("backend_class", BACKENDS)
def test_a_level_below_the_off_mask_share_warns_once_on_both_backends(
    backend_class: type, caplog: pytest.LogCaptureFixture
):
    """``MASK_LEVEL`` is half the off-mask line's share off the mask: the launch
    plane, the first observed, logs the one warning of the run, at z = 0."""
    built, request = _off_mask(("energy", "mask_shares"))
    backend = _bound(backend_class, built, request, MASK_LEVEL)
    with caplog.at_level(logging.WARNING, logger=WARNINGS):
        result = run(backend, built.problem, request, owns=True)
    shares = [float(one.stats["mask_shares"][2]) for one in result.observations]
    assert len(shares) >= 2
    assert all(share > MASK_LEVEL for share in shares)
    (record,) = _warnings(caplog)
    assert "z = 0 m" in record.getMessage()


@pytest.mark.parametrize("backend_class", BACKENDS)
def test_a_level_above_the_share_is_silent_on_both_backends(
    backend_class: type, caplog: pytest.LogCaptureFixture
):
    built, request = _off_mask(("energy", "mask_shares"))
    backend = _bound(backend_class, built, request, ABOVE_LEVEL)
    with caplog.at_level(logging.WARNING, logger=WARNINGS):
        result = run(backend, built.problem, request, owns=True)
    shares = [float(one.stats["mask_shares"][2]) for one in result.observations]
    assert max(shares) < ABOVE_LEVEL
    assert _warnings(caplog) == []


@pytest.mark.parametrize("names", [("energy",), ()], ids=["energy", "no statistic"])
@pytest.mark.parametrize("backend_class", BACKENDS)
def test_the_warning_alone_evaluates_the_diagnostic_and_delivers_no_statistic(
    backend_class: type,
    names: tuple[str, ...],
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
):
    """With a level and without ``mask_shares`` (``energy`` alone, or no statistic at
    all) the diagnostic is taken at every observed plane for the warning alone: one
    warning, ``mask_shares`` in no plane's statistics, the other statistics bit for
    bit those of the run without a level (native's under ESTIMATE plans and no stored
    wisdom); on native one mask pass a plane."""
    if backend_class is NativeBackend:
        pin_plans(monkeypatch)
    built, request = _off_mask(names)
    plain = run(
        _bound(backend_class, built, request, None), built.problem, request, owns=True
    )
    backend = _bound(backend_class, built, request, MASK_LEVEL)
    try:
        with caplog.at_level(logging.WARNING, logger=WARNINGS):
            result = run(backend, built.problem, request)
        assert len(_warnings(caplog)) == 1
        assert all("mask_shares" not in one.stats for one in result.observations)
        assert all(set(one.stats) == set(names) for one in result.observations)
        assert len(plain.observations) == len(result.observations)
        for one, other in zip(plain.observations, result.observations, strict=True):
            for name in names:
                assert np.array_equal(one.stats[name], other.stats[name]), name
        if backend_class is NativeBackend:
            _, passes = _testing.crystal_pass_counts(backend._workspace)  # pyright: ignore[reportPrivateUsage]
            assert passes == len(result.observations) >= 2
    finally:
        backend.close()


def test_a_level_and_no_statistic_at_all_still_diagnoses(
    caplog: pytest.LogCaptureFixture,
):
    """No statistic asked: native's plane plan holds the diagnostic alone, and its
    shares reach the warning at every observed plane until it fires."""
    built, request = _off_mask(())
    backend = _bound(NativeBackend, built, request, MASK_LEVEL)
    seen: list[float] = []
    original = warn_mask_share

    def spy(shares: np.ndarray, level: float | None, *, z: float) -> bool:
        seen.append(z)
        return original(shares, level, z=z)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(native_session, "warn_mask_share", spy)
        with caplog.at_level(logging.WARNING, logger=WARNINGS):
            result = run(backend, built.problem, request, owns=True)
    assert seen == [0.0]
    assert len(_warnings(caplog)) == 1
    assert all(one.stats == {} for one in result.observations)


@pytest.mark.parametrize("backend_class", BACKENDS)
def test_no_level_and_no_name_runs_no_mask_pass(
    backend_class: type, monkeypatch: pytest.MonkeyPatch
):
    """No level and no ``mask_shares``: the reference's pass is never called, and
    native's mask count stays 0."""
    calls: list[int] = []
    original = CrystalPass.mask_shares

    def spy(self: CrystalPass, lab: np.ndarray) -> Any:
        calls.append(1)
        return original(self, lab)

    monkeypatch.setattr(CrystalPass, "mask_shares", spy)
    built, request = _off_mask(("energy",))
    backend = _bound(backend_class, built, request, None)
    try:
        result = run(backend, built.problem, request)
        assert len(result.observations) >= 2
        if backend_class is NativeBackend:
            assert _testing.crystal_pass_counts(backend._workspace) == (0, 0)  # pyright: ignore[reportPrivateUsage]
        else:
            assert calls == []
    finally:
        backend.close()


@pytest.mark.parametrize("backend_class", BACKENDS)
def test_a_second_run_on_one_backend_warns_again(
    backend_class: type, caplog: pytest.LogCaptureFixture
):
    """The warning is once a run: a second run of the same backend, its level bound
    again (each run's session forgets it), warns again."""
    built, request = _off_mask(("energy",))
    backend = _bound(backend_class, built, request, MASK_LEVEL)
    try:
        with caplog.at_level(logging.WARNING, logger=WARNINGS):
            run(backend, built.problem, request)
            assert len(_warnings(caplog)) == 1
            backend.bind_crystal_statistics(mask_warning=MASK_LEVEL)
            run(backend, built.problem, request)
        assert len(_warnings(caplog)) == 2
    finally:
        backend.close()


def test_a_level_bound_while_a_session_runs_without_mask_shares_is_refused():
    """Native plans its statistics as its session starts: a level bound while it
    runs, its plan holding no ``mask_shares``, would warn at no plane, and the bind
    refuses it by name. The driver binds before the session starts."""
    built, request = _off_mask(("energy",))
    native = _bound(NativeBackend, built, request, None)
    refusals: list[str] = []

    def bind_late(session: Any, batch: Any) -> None:
        del session, batch
        with pytest.raises(BackendError, match=r"mask_warning = 0\.1063") as refused:
            native.bind_crystal_statistics(mask_warning=MASK_LEVEL)
        refusals.append(str(refused.value))

    try:
        run(native, built.problem, request, between=bind_late)
        assert refusals
        assert all("bind it before the session starts" in one for one in refusals)
        # The refused bind left the run's own binding (no level) as it was.
        assert native._crystal_mask_warning is None  # pyright: ignore[reportPrivateUsage]
    finally:
        native.close()


def test_a_level_bound_while_a_session_runs_warns_where_mask_shares_is_asked(
    caplog: pytest.LogCaptureFixture,
):
    """With ``mask_shares`` asked the plan already holds the diagnostic: a level bound
    while the session runs is read at each later plane."""
    built, request = _off_mask(("energy", "mask_shares"))
    native = _bound(NativeBackend, built, request, None)

    def bind_late(session: Any, batch: Any) -> None:
        del session, batch
        native.bind_crystal_statistics(mask_warning=MASK_LEVEL)

    try:
        with caplog.at_level(logging.WARNING, logger=WARNINGS):
            run(native, built.problem, request, between=bind_late)
        assert len(_warnings(caplog)) == 1
    finally:
        native.close()


NOT_FINITE = (
    "statistics {names} on the line crystal route need a finite state, and this one "
    "holds a value that is not finite"
)
"""The reference's refusal of a state that is not finite, by the statistics asked."""

MASK_NOT_FINITE = (
    "): the state carries NaN or Inf, so mask_shares and the mask-share warning "
    "cannot be evaluated"
)
"""How the mask diagnostic's refusal of such a state ends, on both backends."""


@pytest.mark.parametrize("backend_class", BACKENDS)
@pytest.mark.parametrize(
    ("names", "level"),
    [
        (("mask_shares",), None),
        (("energy", "mask_shares"), MASK_LEVEL),
        (("energy",), MASK_LEVEL),
        ((), MASK_LEVEL),
    ],
    ids=["mask_shares", "both with a level", "energy with a level", "level alone"],
)
def test_a_non_finite_state_raises_backend_error_on_both_backends(
    backend_class: type, names: tuple[str, ...], level: float | None
):
    """A launch carrying NaN raises ``BackendError`` at the launch plane on both
    backends, with the reference's text: the statistics asked and the route's kind,
    never a ``mask_shares`` the session takes for a level alone. With a level and no
    statistics asked nothing refuses the state as such: the mask diagnostic the
    warning reads refuses it, in its own words (the four parts in each backend's
    form)."""
    built, request = _off_mask(names)
    state = np.array(remaining.off_mask_state())
    # At the state's largest sample, which is active and loaded as given.
    state.flat[int(np.argmax(np.abs(state)))] = complex(math.nan, 0.0)
    backend = _bound(backend_class, built, request, level)
    try:
        with (
            pytest.raises(BackendError) as refused,
            launched(backend, built.problem, request, field=state),
        ):
            pass
    finally:
        backend.close()
    text = str(refused.value)
    if names:
        assert text == NOT_FINITE.format(names=list(names)), text
    else:
        assert text.startswith("the mask diagnostic is not finite ("), text
        assert text.endswith(MASK_NOT_FINITE), text


@pytest.mark.parametrize("backend_class", BACKENDS)
@pytest.mark.parametrize(
    ("kind", "route"),
    [
        ("plane_wave", "plane-wave crystal"),
        ("line", "line crystal"),
        ("cartesian", "Cartesian crystal"),
    ],
)
def test_the_finite_state_refusal_names_the_route_s_kind(
    backend_class: type, kind: CrystalKind, route: str
):
    """The refusal of a launch carrying NaN names the route as the reference names
    its kind, on both backends."""
    problem, request = make_crystal_problem(kind)
    request = request.for_run(stats=StatsSpec(names=("energy",)))
    state = np.array(problem.initial.field0)
    state.flat[int(np.argmax(np.abs(state)))] = complex(math.nan, 0.0)
    backend = backend_class(problem, request, grid=GRID)
    backend.bind_crystal_statistics(mask_warning=None)
    try:
        with (
            pytest.raises(BackendError) as refused,
            launched(backend, problem, request, field=state),
        ):
            pass
    finally:
        backend.close()
    assert str(refused.value) == (
        f"statistics ['energy'] on the {route} route need a finite state, and this "
        "one holds a value that is not finite"
    )


# --- through the driver ---------------------------------------------------------------

LINE_STATISTICS = ("energy", "branch_energy", "energy_window")
"""A driver line run's statistics without ``mask_shares``."""


def _driver_line(level: float | None, names: tuple[str, ...] = LINE_STATISTICS):
    """A native line run built through ``Simulation.from_crystal``."""
    from driver.test_crystal_simulation import (  # noqa: PLC0415
        _native,
        _native_stats,
        _simulation,
    )

    return _simulation(
        "line", settings=_native(stats=_native_stats(*names)), mask_warning=level
    )


def _quiet_run(simulation: Any, path: Any) -> None:
    with warnings.catch_warnings():
        # The line's launch loses to the temporal collar what its run reports.
        warnings.simplefilter("ignore", BoundaryWarning)
        simulation.run(path, progress="none")


def _file_statistics(path: Any) -> dict[str, np.ndarray]:
    with h5py.File(path, "r") as file:
        group: Any = file["stats"]
        return {name: np.asarray(group[name][()]) for name in group}


def test_the_driver_hands_its_level_to_native(tmp_path, caplog, monkeypatch):
    """Through ``Simulation.from_crystal`` on a line: native is bound with the stated
    level, before its session starts, and the session hands the diagnostic to the
    warning at every plane. ``make_crystal_simulation`` refuses the cutoff
    configuration, so no driver-built run has a share off the mask near a level: the
    line's is far below 1e-3, and the run is silent."""
    bound: list[tuple[float | None, bool | None]] = []
    seen: list[float] = []
    original_bind = NativeBackend.bind_crystal_statistics
    original_warn = warn_mask_share

    def bind(self: Any, *, mask_warning: float | None) -> None:
        # No session runs at the bind: none has planned its statistics yet.
        bound.append((mask_warning, self._crystal_mask_planned))
        original_bind(self, mask_warning=mask_warning)

    def warn(shares: np.ndarray, level: float | None, *, z: float) -> bool:
        seen.append(float(shares[2]))
        assert level == 1e-3
        return original_warn(shares, level, z=z)

    monkeypatch.setattr(NativeBackend, "bind_crystal_statistics", bind)
    monkeypatch.setattr(native_session, "warn_mask_share", warn)
    with caplog.at_level(logging.WARNING, logger=WARNINGS):
        _quiet_run(
            _driver_line(1e-3, (*LINE_STATISTICS, "mask_shares")), tmp_path / "a.h5"
        )
    assert bound == [(1e-3, None)]
    assert len(seen) >= 2
    assert all(share < 1e-3 for share in seen)
    assert _warnings(caplog) == []


def test_a_driver_level_without_mask_shares_diagnoses_for_the_warning_alone(
    tmp_path, monkeypatch
):
    """A driver-built native line run with a level and statistics without
    ``mask_shares``: one mask pass at every observed plane, no ``mask_shares`` in
    the file, and every other statistic bit for bit the run's without a level (both
    plan variables pinned: ESTIMATE plans, calibration off, no stored wisdom)."""
    pin_plans(monkeypatch)
    passes: list[int] = []
    original_close = NativeBackend.close

    def close(self: Any) -> None:
        if not self._closed:
            passes.append(_testing.crystal_pass_counts(self._workspace)[1])
        original_close(self)

    monkeypatch.setattr(NativeBackend, "close", close)
    files = {}
    for level in (None, MASK_LEVEL):
        path = tmp_path / f"{level}.h5"
        _quiet_run(_driver_line(level), path)
        files[level] = _file_statistics(path)
    plain, warned = files[None], files[MASK_LEVEL]
    assert set(plain) == set(warned) == set(LINE_STATISTICS)
    for name in LINE_STATISTICS:
        assert np.array_equal(plain[name], warned[name]), name
    planes = len(plain["energy"])
    assert planes >= 2
    assert passes == [0, planes]


def test_the_scan_probe_binds_its_level_before_its_session(monkeypatch):
    """The scan's memory probe binds as the run does: its native session plans the
    diagnostic for the level, takes one pass at the launch plane, delivers no
    ``mask_shares``, and its other launch statistics are bit for bit the probe's
    without a level (both plan variables pinned)."""
    from solprop.backends.registry import select  # noqa: PLC0415
    from solprop.driver import _scan_run  # noqa: PLC0415
    from solprop.driver.routes import crystal as crystal_route  # noqa: PLC0415
    from solprop.driver.run import _crystal_binding  # noqa: PLC0415

    pin_plans(monkeypatch)
    launches = {}
    for level in (None, MASK_LEVEL):
        simulation = _driver_line(level)
        problem = simulation.translate()
        backend: Any = select(
            "native",
            problem,
            simulation.run_request(),
            grid=simulation.grid,
            modes=simulation.modes,
            profiles=simulation.profiles,
            options=simulation.settings.execution_options(),
        )
        try:
            assert simulation.crystal is not None
            bind_level = _crystal_binding(
                problem,
                backend,
                backend.request.observation.stats,
                simulation.metadata(),
                **crystal_route.run_options(simulation.crystal),
            )
            launches[level] = _scan_run.launch_statistics(backend, problem, bind_level)
            assert _testing.crystal_pass_counts(backend._workspace)[1] == (  # pyright: ignore[reportPrivateUsage]
                0 if level is None else 1
            )
            assert not backend._crystal_statistics_bound  # pyright: ignore[reportPrivateUsage]
        finally:
            backend.close()
    plain, warned = launches[None], launches[MASK_LEVEL]
    assert set(plain) == set(warned) == set(LINE_STATISTICS)
    for name in LINE_STATISTICS:
        assert np.array_equal(plain[name], warned[name]), name


def _session_fails(*_args: Any, **_kwargs: Any) -> Any:
    msg = "the session failed to start"
    raise RuntimeError(msg)


def _interrupted_bind(native: Any, level: float) -> Callable[[], None]:
    """A probe's binding that is interrupted once the level is bound."""

    def bind() -> None:
        native.bind_crystal_statistics(mask_warning=level)
        raise KeyboardInterrupt

    return bind


@pytest.mark.parametrize(
    ("level", "interrupted"),
    [(None, False), (MASK_LEVEL, False), (MASK_LEVEL, True)],
    ids=["no level", "level", "interrupted at the bind"],
)
def test_a_probe_whose_session_fails_to_start_leaves_no_level_bound(
    level: float | None, interrupted: bool, monkeypatch: pytest.MonkeyPatch
):
    """The scan's probe binds before its session starts: a start that fails forgets
    the binding, as the run does, and the failure is the start's own; so does an
    interrupt between the bind and the start."""
    from solprop.driver import _scan_run  # noqa: PLC0415

    built, request = _off_mask(("energy",))
    native: Any = NativeBackend(
        built.problem, request, grid=built.grid, options=built.options
    )
    bind_level = None
    if level is not None:
        bind_level = partial(native.bind_crystal_statistics, mask_warning=level)
    error, match = RuntimeError, "the session failed to start"
    if interrupted:
        assert level is not None
        bind_level = _interrupted_bind(native, level)
        error, match = KeyboardInterrupt, "^$"
    monkeypatch.setattr(_scan_run, "start_session", _session_fails)
    try:
        with pytest.raises(error, match=match):
            _scan_run.launch_statistics(native, built.problem, bind_level)
        assert not native._crystal_statistics_bound
        assert native._crystal_mask_warning is None
    finally:
        native.close()


def test_a_second_session_that_fails_to_start_leaves_the_first_s_binding():
    """A direct caller's second session on a backend whose first still runs fails to
    start (the workspace is leased) and leaves the first's binding: its statistics
    stay bound, its plan without ``mask_shares`` is still known, so a level bound then
    is refused, and the driver's forget after the failure forgets nothing. The first's
    absorbed-energy account stays in the backend's record. The record of the running
    session is weak: once the first is dropped unclosed, no session is known to run,
    and a level binds."""
    from solprop.backends.session import Start  # noqa: PLC0415
    from solprop.backends.sessions import start_session  # noqa: PLC0415
    from solprop.driver.run import _forget_crystal_binding  # noqa: PLC0415

    built, request = _off_mask(("energy", "absorbed_energy"))
    native: Any = _bound(NativeBackend, built, request, None)
    try:
        first = start_session(
            native, built.problem, request, Start.entrance(built.problem), owns=False
        )
        assert native._crystal_mask_planned is False
        account = native.metadata()["absorbed_energy"]
        with pytest.raises(RuntimeError, match="leased by an execution session"):
            start_session(
                native,
                built.problem,
                request,
                Start.entrance(built.problem),
                owns=False,
            )
        assert native.metadata()["absorbed_energy"] == account
        _forget_crystal_binding(native)
        assert native._crystal_statistics_bound
        assert native._crystal_mask_planned is False
        with pytest.raises(BackendError, match="bound while a native session runs"):
            native.bind_crystal_statistics(mask_warning=MASK_LEVEL)
        del first
        gc.collect()
        assert native._crystal_mask_planned is None
        native.bind_crystal_statistics(mask_warning=MASK_LEVEL)
        assert native._crystal_mask_warning == MASK_LEVEL
    finally:
        native.close()


@pytest.mark.medium
def test_native_takes_a_stated_level_through_the_driver():
    """Native takes a level: its backend binds a finite level outside a session; the
    constructor admits a level with the native statistics and with statistics without
    ``mask_shares``, and beside a weighted controller; a level on an envelope grid is
    refused for the grid alone; and native settings assigned to a simulation that
    states a level are admitted.

    Medium: several driver constructions and a backend's binding (one to two
    seconds)."""
    from driver.test_crystal_simulation import (  # noqa: PLC0415
        _ENVELOPE,
        _WEIGHTED,
        BUDGET,
        MEDIUM,
        ORIENTATION,
        TEST_THRESHOLDS,
        _beam,
        _native,
        _native_stats,
        _simulation,
    )

    built, request = _off_mask(("energy",))
    native = _bound(NativeBackend, built, request, 1e-3)
    try:
        assert native._crystal_mask_warning == 1e-3  # pyright: ignore[reportPrivateUsage]
    finally:
        native.close()
    for settings in (_native(), _native(stats=_native_stats("energy"))):
        simulation = _simulation(settings=settings, mask_warning=1e-3)
        assert simulation.settings.backend == "native"
    weighted = _simulation(settings=_native(**_WEIGHTED), mask_warning=1e-3)
    assert weighted.settings.backend == "native"
    with pytest.raises(DriverError) as refused:
        Simulation.from_crystal(
            _ENVELOPE,
            PlaneWaveGrid(),
            MEDIUM,
            ORIENTATION,
            CrystalLaunch.ordinary(_beam("plane_wave")),
            thresholds=TEST_THRESHOLDS,
            settings=_native(),
            mask_warning=1e-3,
            launch_budget=BUDGET,
        )
    assert "EnvelopeGrid" in str(refused.value)
    assert "mask_warning" not in str(refused.value)
    stated = _simulation("line", settings=_native(backend="numpy_ref"))
    stated.settings = _native()
    assert stated.settings.backend == "native"


# --- the field ------------------------------------------------------------------------


def test_asking_for_mask_shares_changes_no_field_bit(monkeypatch: pytest.MonkeyPatch):
    """The mask's pass reads the state and writes only the source's buffers, which
    every stage rewrites before reading: on the off-mask line, under ESTIMATE plans
    and no stored wisdom, every saved field is the same bits with ``mask_shares``
    asked (and a level bound) as with ``energy`` alone."""
    pin_plans(monkeypatch)
    fields = []
    for names, level in ((("energy",), None), (("energy", "mask_shares"), MASK_LEVEL)):
        built, request = _off_mask(names)
        backend = _bound(NativeBackend, built, request, level)
        result = run(backend, built.problem, request, owns=True)
        fields.append(result.fields)
    plain, asked = fields
    assert len(plain) == len(asked) >= 2
    for one, other in zip(plain, asked, strict=True):
        assert np.array_equal(one, other)


# --- off the crystal route ------------------------------------------------------------


def test_the_plan_entry_and_its_hook_are_unreachable_off_the_crystal_route():
    """On a spatial problem no level can be bound; a level set on the backend by hand
    adds nothing to the plan, refuses nothing and reaches no warning."""
    grid = FieldGrid.from_limits(1e-4, 800e-9, (600e-9, 1.2e-6), 150e-15)
    space = FreeGrid(4e-4, 8, 5e-4, 8, collar_fraction=0)
    pulse = SpatialPulse(
        GaussianPulse(wavelength=800e-9, fwhm=30e-15, energy=3e-9), 100e-6
    )
    initial = pulse.build(grid, space, medium=SpatialMedium()) * grid.active_mask
    problem, request = make_problem(grid, space, initial, [])
    assert crystal_tables_of(problem.route) is None
    native = NativeBackend(problem, request)
    try:
        with pytest.raises(BackendError, match="bind_crystal_statistics"):
            native.bind_crystal_statistics(mask_warning=MASK_LEVEL)
        native._crystal_mask_warning = MASK_LEVEL  # pyright: ignore[reportPrivateUsage]

        def never(*_: Any, **__: Any) -> bool:
            raise AssertionError("the mask-share warning was reached")

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(native_session, "warn_mask_share", never)
            result = run(native, problem, request)
        assert result.observations
        assert all("mask_shares" not in one.stats for one in result.observations)
    finally:
        native.close()
