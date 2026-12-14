# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The crystal statistics rows' reference side: their premises, rules and recomputation.

``backends/crystal_statistics_rows.py`` compares every statistic of the crystal route
with ``numpy_ref``'s; these tests hold what that comparison stands on, with
``numpy_ref`` alone. Each row builds a valid problem asking for the statistics it
names, and its rungs run on the reference; the reference's statistics at the launch
and at the end of the steps are an independent recomputation from its own states
within a thousandth of the rule's bound; and each premise that lets a fault show is
measured: the branches differ, the boxes and windows have content at their exact
edges, the margin shares and the account's channels clear a thousand bounds, the
monitor's guards hold power and differ, and the time sum of the monitor's power is the
energy. The tests also pin the refusal of a non-uniform column weight, the crossing
clamp's premises, and the reason the field bound is not read as an energy bound.
"""

import dataclasses
import math

import numpy as np
import pytest

import parity_ladder
from backends import crystal_rows
from backends import crystal_statistics_rows as rows
from backends.crystal_cases import (
    FINE_CARTESIAN,
    FINE_CARTESIAN_DISPLACEMENTS,
    FINE_CARTESIAN_TILTS,
    FINE_CARTESIAN_WAIST,
    GRID,
    LENGTH,
    CrystalVariant,
    make_crystal_simulation,
    make_crystal_variant,
    with_launch_limit,
    with_tables,
)
from bounds import EPS, gamma
from parity_ladder import DETECTION, Built, Row
from sessions.runs import run, to_planes
from solprop.backends.numpy_ref import NumpyRefBackend
from solprop.constants import EPS0, C
from solprop.exceptions import (
    BackendError,
    BoundaryError,
    DriverError,
    TranslationError,
)
from solprop.fourier import energy_weights
from solprop.stats import StatsSpec
from solprop.stepper import FixedSchedule
from solprop.translate.routes import crystal_tables_of
from solprop.translate.run_request import describe_run
from solprop.translate.validation import _refuse_split_crossing, validate_run

STATISTICS_ROWS = rows.statistics_rows()
BUILT: dict[str, Built] = {}


def _built(row: Row) -> Built:
    """Return the row's build, once per row in this module (a driver's build is not
    cached by its builder)."""
    if row.id not in BUILT:
        BUILT[row.id] = row.build()
    return BUILT[row.id]


def _param(row: Row):
    marks = [pytest.mark.medium] if row.medium else []
    return pytest.param(row, id=row.id, marks=marks)


def _rows(keep=lambda row, case: True):
    return [_param(row) for row in STATISTICS_ROWS if keep(row, rows.case_of(row))]


ROWS = _rows()


def _names(built: Built) -> tuple[str, ...]:
    return tuple(built.run_request.observation.stats.names)


def _schedule(built: Built) -> FixedSchedule:
    schedule = built.run_request.stepper.schedule
    assert schedule is not None, "the row's request has no fixed schedule"
    return schedule


def _end(built: Built) -> np.ndarray:
    return rows.reference_states(built).steps[-1].finished


def _bound(built: Built, name: str, rung: str = "steps") -> float:
    steps = 0 if rung == "launch" else len(_schedule(built).steps)
    return rows.statistic_rule(
        built, name, crystal_rows.field_bound(steps, built)
    ).bound


def _statistics(built: Built, row: Row, rung: str) -> dict[str, np.ndarray]:
    measured = parity_ladder.reference(built, rung, row)
    found = measured if rung == "launch" else measured.statistics
    return {name: np.asarray(value) for name, value in found.items()}


@pytest.mark.parametrize("row", ROWS)
def test_a_statistics_row_builds_a_valid_problem_asking_for_its_statistics(row: Row):
    """Declarations, premises, the statistics asked for and the driver's rungs."""
    parity_ladder._check_declarations(row)
    case = rows.case_of(row)
    built = _built(row)
    built.problem.validate()
    premises = row.expect[""]
    assert callable(premises) and premises(built), "the row's premises fail"
    assert _names(built) == case.stats
    driver = "driver" in row.axes["features"]
    assert driver == (built.simulation is not None)
    assert tuple(row.rungs) == (rows.DRIVER_RUNGS if driver else rows.RUNGS)
    assert (built.run_request.boundary.monitor is not None) == case.monitor
    assert row.every_statistic is rows.statistic_rule
    # The statistics rows are never among the rows the existing tests read.
    assert row.id not in {one.id for one in crystal_rows.rows()}


@pytest.mark.parametrize("row", ROWS)
def test_the_reference_s_statistics_are_its_state_s_recomputation(row: Row):
    """At the launch and at the end of the steps, within the rule's bound / 1000.

    Recomputed from the reference's own states (``rows.recompute``, the definitions
    written independently, summed in another order); the account
    (``absorbed_energy``) is a sum over the march, not a function of one state, and is
    held by its premises below.

    The 1/1000 is :data:`DETECTION`, a borrowed constant, not derived from the two
    evaluations' rounding. Measured: at most 5.15e-4 of the bound, on the plane
    wave's energy at the launch, where the departure is exactly one ulp of the
    energy and the bound about 1943 ulps, so the threshold allows about two; at
    most 2.01e-4 on every other row. It is safe in one direction only: the two sides
    differ by rounding alone, so a change in NumPy's summation that moved the plane
    wave's launch energy by two ulps would fail this test, not let a fault pass.
    """
    built = _built(row)
    states = rows.reference_states(built)
    for rung, state in (("launch", states.launch), ("steps", _end(built))):
        found = _statistics(built, row, rung)
        assert set(found) == set(_names(built))
        expected = rows.recompute(built, state)
        for name, value in found.items():
            if name == "absorbed_energy":
                continue
            bound = _bound(built, name, rung)
            departure = float(np.max(np.abs(value - expected[name])))
            assert departure <= bound / DETECTION, (
                f"{rung} {name}: {departure:.3e} from its recomputation, above "
                f"{bound:.3e} / {DETECTION:g}"
            )


DRIVER_ROWS = _rows(lambda row, case: "driver" in row.axes["features"])


@pytest.mark.medium
@pytest.mark.parametrize("row", DRIVER_ROWS)
def test_a_driver_row_s_run_and_last_plane_run_on_the_reference(row: Row):
    """The run's saved planes and the stored last plane: the catalogue's shapes, and
    the last plane's statistics the end of the steps' within the rule's bound / 1000."""
    built = _built(row)
    steps = _statistics(built, row, "steps")
    marched = parity_ladder.reference(built, "last_plane", row)
    assert marched.field.shape == built.problem.shape
    for name, value in marched.statistics.items():
        assert np.shape(value) == np.shape(steps[name]), name
        bound = _bound(built, name)
        assert float(np.max(np.abs(value - steps[name]))) <= bound / DETECTION, name
    ran = parity_ladder.reference(built, "run", row)
    for name, value in steps.items():
        planes = np.asarray(ran.statistics[name])
        assert planes.shape[1:] == np.shape(value), name
        bound = _bound(built, name)
        assert float(np.max(np.abs(planes[-1] - value))) <= bound / DETECTION, name


@pytest.mark.parametrize("row", ROWS)
def test_every_rung_s_guard_holds_on_the_reference_or_is_declared(row: Row):
    """Each rung the row declares: guarded, switching its term off moves the reference
    by more than ``DETECTION`` of the rung's bound (the ladder's own guard); unguarded,
    it gives a reason, and a driver rung declared unguarded is refused on the
    switched-off problem (the reason it is unguarded)."""
    built = _built(row)
    off = dataclasses.replace(built, problem=row.switch_off(built.problem))
    for rung, bound_of in row.rungs.items():
        if rung in row.unguarded:
            assert row.unguarded[rung].strip(), rung
            if rung in ("run", "last_plane"):
                with pytest.raises((DriverError, BackendError)):
                    parity_ladder.reference(off, rung, row)
            continue
        on = parity_ladder._field(parity_ladder.reference(built, rung, row))
        moved = parity_ladder._field(parity_ladder.reference(off, rung, row))
        guard = parity_ladder._share(moved, on, row.metric) / bound_of(built)
        assert guard > DETECTION, f"{rung}: the guard is {guard:.3g} bounds"


def _cuts(row: Row) -> dict[str, Row]:
    """The row uncut and in each cut a native build with one feature runs: the
    whole-plane statistics without the monitor, ``analytic_flux`` with the row's
    monitor, the account without the monitor (each the names the row asks for)."""
    asked = rows.case_of(row).stats
    return {
        "uncut": row,
        "whole plane": rows.cut(
            row,
            stats=tuple(name for name in asked if name in rows.WHOLE_PLANE),
            monitor=False,
        ),
        "flux": rows.cut(
            row, stats=tuple(name for name in asked if name == "analytic_flux")
        ),
        "account": rows.cut(
            row,
            stats=tuple(name for name in asked if name == "absorbed_energy"),
            monitor=False,
        ),
    }


def _checked():
    return [
        pytest.param(one, id=f"{row.id} {name}")
        for row in STATISTICS_ROWS
        for name, one in _cuts(row).items()
    ]


@pytest.mark.medium
@pytest.mark.parametrize("row", _checked())
def test_every_statistics_row_and_cut_passes_the_ladder_on_the_reference(row: Row):
    """``parity_ladder.check`` with the reference on both sides, at every rung the
    row or its cut declares: the guards, every statistic by its rule (those exactly
    zero at the launch included, by their absolute bound) and every field.

    Medium: each is a ladder run of its row, built afresh (0.13 to 1.6 s on the
    fast rows, 3 to 7 s on the medium ones, measured serially)."""
    readings = parity_ladder.check(NumpyRefBackend, row)
    assert {reading.rung.split()[0] for reading in readings} >= set(row.rungs) - {
        "launch"
    }


@pytest.mark.medium
def test_a_statistic_zero_at_the_launch_is_still_compared():
    """The account is exactly zero at the launch on the reference; a backend reading
    twice its absolute bound there fails ``check`` at that statistic."""
    (row,) = [
        one for one in STATISTICS_ROWS if one.id == "crystal line collar statistics"
    ]
    account = rows.cut(row, stats=("absorbed_energy",), monitor=False)
    built = account.build()
    assert not np.any(
        parity_ladder.reference(built, "launch", account)["absorbed_energy"]
    )
    bound = rows.statistic_rule(
        built, "absorbed_energy", account.rungs["launch"](built)
    ).bound
    original = parity_ladder.RUNGS["launch"]

    class Planted(NumpyRefBackend):
        pass

    def planted(backend_class, built, row):
        found = dict(original(backend_class, built, row))
        if backend_class is Planted:
            found["absorbed_energy"] = np.array([2.0 * bound, 0.0])
        return found

    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(parity_ladder.RUNGS, "launch", planted)
        with pytest.raises(AssertionError, match="launch absorbed_energy"):
            parity_ladder.check(Planted, account)
        parity_ladder.check(NumpyRefBackend, account)


def _asks(name: str):
    return lambda row, case: name in case.stats


@pytest.mark.parametrize("row", _rows(_asks("branch_energy")))
def test_the_branch_energies_differ(row: Row):
    """By more than 1000 bounds (measured: 0.73 : 0.27 of the energy on every row)."""
    built = _built(row)
    slow, fast = _statistics(built, row, "steps")["branch_energy"]
    assert abs(slow - fast) > DETECTION * _bound(built, "branch_energy")


@pytest.mark.parametrize(
    "row",
    _rows(
        lambda row, case: (
            "region_spectrum" in case.stats and bool(case.tilt[0] or case.tilts)
        )
    ),
)
def test_the_two_boxes_spectra_differ_on_a_tilted_row(row: Row):
    """By more than 1000 bounds (measured: 1.0e10 to 3.8e10 bounds). The rows tilted
    as a whole and the 37 x 42 plane, whose beams are tilted each its own way."""
    built = _built(row)
    boxes = _statistics(built, row, "steps")["region_spectrum"]
    departure = float(np.max(np.abs(boxes[0] - boxes[1])))
    assert departure > DETECTION * _bound(built, "region_spectrum")


@pytest.mark.medium
def test_a_window_s_upper_edge_is_a_bin_that_holds_content():
    """The first window ends exactly on ``omega[41]``, where the launch holds content.

    Above 1e-3 of the peak spectral magnitude, on the line rows and through the driver
    (measured: the line's content spans bins 39 to 44, its peak at 41).
    """
    assert rows.WINDOWS[0][1] == float(np.asarray(GRID.omega)[rows.WINDOW_EDGE_BIN])
    assert len(rows.WINDOWS) == 3
    for row in STATISTICS_ROWS:
        case = rows.case_of(row)
        if case.kind != "line" or "energy_window" not in case.stats:
            continue
        launch = np.abs(rows.reference_states(_built(row)).launch)
        spectrum = launch.max(axis=(0, 1))
        assert spectrum[rows.WINDOW_EDGE_BIN] > 1e-3 * spectrum.max(), row.id


@pytest.mark.medium
def test_a_box_s_upper_edge_is_a_stored_q_that_holds_content():
    """A box ends exactly on a column's stored ``q_x``, which holds content.

    Above 1e-3 of the peak column's power. The second box's upper edge on the line
    rows and the 9 x 12 plane. On the 37 x 42 plane, whose other lattice puts the
    second box's edges between stored ``q``, the first box's upper edge, ``q_x = 0``,
    a stored ``q_x`` whose columns hold the peak (measured: 0.305 of the power). Not
    on the collar rows, whose wider transverse windows put their columns elsewhere:
    there the second box is an interval between stored ``q``.
    """
    for row in STATISTICS_ROWS:
        case = rows.case_of(row)
        if case.kind == "plane_wave" or case.collar:
            continue
        if "region_spectrum" not in case.stats:
            continue
        edge = rows.REGIONS[0][1] if case.fine_cartesian else rows.REGIONS[1][1]
        built = _built(row)
        q_x = np.asarray(built.problem.route.tables.q)[:, 0]  # pyright: ignore[reportAttributeAccessIssue]
        at = q_x == edge
        assert np.any(at), f"{row.id}: no stored q_x equals the box's edge"
        power = np.sum(np.abs(rows.reference_states(built).launch) ** 2, axis=(1, 2))
        assert power[at].max() > 1e-3 * power.max(), row.id


UNCLAIMED_SHARES = {
    "crystal plane wave statistics n_to/n_t 4": "its one column is in the box: 0.0",
    "crystal line temporal split statistics": "its shares are 5e-19, 9.5 bounds",
}
"""The rows asking for ``product_margin_share`` whose shares are not claimed."""


@pytest.mark.parametrize(
    "row",
    _rows(
        lambda row, case: (
            "product_margin_share" in case.stats and row.id not in UNCLAIMED_SHARES
        )
    ),
)
def test_the_margin_shares_clear_their_bound(row: Row):
    """Above 1000 bounds on every row but :data:`UNCLAIMED_SHARES` (measured, the
    smaller branch's share: 1.0e9 on the line, 2.2e8 on the 9 x 12, 5.6e3 on the
    line through the driver, 4.6e5 to 8.0e6 under an absorber)."""
    built = _built(row)
    shares = _statistics(built, row, "steps")["product_margin_share"]
    assert np.min(shares) > DETECTION * _bound(built, "product_margin_share")


def test_the_plane_wave_s_margin_shares_are_zero():
    """The plane wave's one column is in the box: exactly ``(0.0, 0.0)``."""
    (row,) = [one for one in STATISTICS_ROWS if rows.case_of(one).kind == "plane_wave"]
    built = _built(row)
    for rung in ("launch", "steps"):
        shares = _statistics(built, row, rung)["product_margin_share"]
        assert shares.tolist() == [0.0, 0.0]


@pytest.mark.parametrize("row", ROWS)
def test_the_zero_and_nyquist_bins_are_off_the_band(row: Row):
    """So no row shows a weight or a factor at bins 0 and ``n_omega - 1``: nothing
    may rely on a row for them."""
    active = np.asarray(_built(row).problem.grids.active_mask)
    assert not np.any(active[..., 0]) and not np.any(active[..., -1])


@pytest.mark.parametrize("row", ROWS)
def test_the_monitor_power_s_time_sum_is_the_energy(row: Row):
    """``eps0 c dt sum_t P == energy`` within 1e-14 relative at every observed state
    (measured: at most 1.6e-15), and ``analytic_flux == eps0 c max_t P`` within 1e-14
    where the row asks for it."""
    built = _built(row)
    for state in rows.reference_states(built).observed():
        power = rows.monitor_power(state, built)
        energy = float(rows.recompute(built, state)["energy"])
        assert abs(EPS0 * C * built.grid.dt * math.fsum(power) / energy - 1) < 1e-14
    if "analytic_flux" in _names(built):
        flux = float(_statistics(built, row, "steps")["analytic_flux"])
        peak = EPS0 * C * float(np.max(rows.monitor_power(_end(built), built)))
        assert abs(flux / peak - 1) < 1e-14


GUARD_FLOOR = (2.5e-3, 5e-2)
"""The least share of the power the low and high guards hold on the split rows with
a monitor, at the launch and the end of the steps, below the least measured (low
3.52e-3, high 0.1087): 0.71 and 0.46 of it."""


@pytest.mark.parametrize(
    "row",
    _rows(
        lambda row, case: (
            case.monitor and case.absorber == "temporal" and not case.cutoff
        )
    ),
)
def test_the_monitor_s_guards_hold_power_and_differ(row: Row):
    """Above :data:`GUARD_FLOOR`, and low and high apart by more than 1000 monitor
    bounds (measured: 2.3e8 to 5.7e8), with the row's own monitor."""
    built = _built(row)
    monitor = built.run_request.boundary.monitor
    assert monitor is not None
    bound = rows.monitor_bound(
        built, crystal_rows.field_bound(len(rows.reference_states(built).steps), built)
    )
    for state in (rows.reference_states(built).launch, _end(built)):
        power = rows.monitor_power(state, built)
        low, high = np.asarray(monitor.weights)[:2] @ power
        total = math.fsum(power)
        assert low > GUARD_FLOOR[0] * total and high > GUARD_FLOOR[1] * total
        assert abs(low - high) > DETECTION * bound


def _claimed(case: CrystalVariant) -> tuple[bool, bool]:
    """The account's channels the variant holds: ``(node_collar, temporal)``."""
    return case.collar, case.absorber == "temporal"


@pytest.mark.parametrize("row", _rows(_asks("absorbed_energy")))
def test_the_account_s_channels_are_claimed_or_zero(row: Row):
    """A claimed channel above 1000 bounds (measured: 1.06e5 to 1.52e9 bounds); the
    other exactly 0.0."""
    case = rows.case_of(row)
    built = _built(row)
    account = _statistics(built, row, "steps")["absorbed_energy"]
    bound = _bound(built, "absorbed_energy")
    for channel, claimed in enumerate(_claimed(case)):
        if claimed:
            assert account[channel] > DETECTION * bound, channel
        else:
            assert account[channel] == 0.0, channel


@pytest.mark.parametrize("row", _rows(lambda row, case: case.schedule is not None))
def test_a_non_uniform_row_s_consecutive_steps_differ(row: Row):
    steps = np.asarray(_schedule(_built(row)).steps)
    assert np.all(steps[1:] != steps[:-1])


@pytest.mark.parametrize("row", _rows(_asks("absorbed_power")))
def test_an_absorbed_power_is_at_most_its_rate_times_the_energy(row: Row):
    """Each in-stage channel at most its largest rate times the energy (the operator
    norm the rule's ``rate times form`` rests on); the evanescent channel is exactly
    0.0, the state being zero off the mask."""
    built = _built(row)
    tables = built.problem.route.tables  # pyright: ignore[reportAttributeAccessIssue]
    rates = (np.max(tables.spectral_rate), np.max(tables.transverse_rate))
    for state in (rows.reference_states(built).launch, _end(built)):
        found = rows.recompute(built, state)
        energy = float(found["energy"])
        for channel, rate in enumerate(rates):
            assert found["absorbed_power"][channel] <= rate * energy * (1 + 1e-12)
    assert _statistics(built, row, "steps")["absorbed_power"][2] == 0.0


def test_the_evanescent_channel_reads_zero_at_every_plane():
    """On the cutoff line, at every edge of its schedule; with capped samples."""
    (row,) = [
        one
        for one in STATISTICS_ROWS
        if one.id == "crystal cutoff line temporal split statistics"
    ]
    built = _built(row)
    tables = built.problem.route.tables  # pyright: ignore[reportAttributeAccessIssue]
    capped = ~np.asarray(tables.admitted) & np.asarray(built.grid.active_mask)
    assert np.count_nonzero(capped) > 0
    edges = [float(edge) for edge in _schedule(built).edges[1:]]
    every = to_planes(built.run_request, edges)
    backend = parity_ladder._backend(
        NumpyRefBackend, dataclasses.replace(built, run_request=every), every
    )
    result = run(backend, built.problem, every, owns=True)
    channels = [float(one.stats["absorbed_power"][2]) for one in result.observations]
    # The launch's observation, then one at each edge.
    assert len(channels) == 1 + len(edges) and set(channels) == {0.0}


KAPPA_ROWS = (
    "crystal line statistics",
    "crystal cartesian 9x12 statistics",
    "crystal plane wave statistics n_to/n_t 4",
    "crystal line Re D statistics",
    "crystal line collar statistics",
    "crystal line temporal split statistics",
)


@pytest.mark.parametrize("row", _rows(lambda row, case: row.id in KAPPA_ROWS))
def test_the_energy_bound_is_not_twice_the_field_s(row: Row):
    """``kappa = max|a| sum w |a| / sum w |a|^2`` lies in [1.5, 3.0] (measured: 1.86 to
    2.45), so ``state_energy_bound`` exceeds ``2 b E``: a relative ``2 b`` would not
    bound the energy, which is why the rules use the energy form."""
    built = _built(row)
    state = _end(built)
    weights = np.broadcast_to(rows.sample_weights(built), state.shape)
    magnitude = np.abs(state)
    kappa = (
        magnitude.max()
        * math.fsum((weights * magnitude).ravel())
        / math.fsum((weights * magnitude**2).ravel())
    )
    assert 1.5 <= kappa <= 3.0
    bound = crystal_rows.field_bound(len(rows.reference_states(built).steps), built)
    energy = float(rows.recompute(built, state)["energy"])
    assert crystal_rows.state_energy_bound(state, bound, built) > 2 * bound * energy


def test_a_cut_row_asks_only_for_what_it_is_cut_to():
    (row,) = [
        one
        for one in STATISTICS_ROWS
        if one.id == "crystal line temporal split statistics"
    ]
    whole = row.build()
    flux = rows.cut(row, stats=("analytic_flux",))
    assert flux.id == row.id and tuple(flux.rungs) == rows.RUNGS
    assert all(flux.rungs[rung] is row.rungs[rung] for rung in rows.RUNGS)
    assert flux.unguarded == {"launch": row.unguarded["launch"]}
    assert flux.switch_off is row.switch_off and flux.bound_note == row.bound_note
    parity_ladder._check_declarations(flux)
    # The driver's rungs are kept only when asked for, with their reasons.
    kept = rows.cut(row, stats=("analytic_flux",), rungs=rows.DRIVER_RUNGS)
    assert kept.rungs == row.rungs and kept.unguarded == row.unguarded
    parity_ladder._check_declarations(kept)
    cut_built = flux.build()
    assert _names(cut_built) == ("analytic_flux",)
    assert cut_built.run_request.boundary.monitor is not None
    bare = rows.cut(row, stats=(), monitor=False).build()
    assert _names(bare) == ()
    assert bare.run_request.boundary.monitor is None
    schedule, uncut = (
        bare.run_request.stepper.schedule,
        whole.run_request.stepper.schedule,
    )
    assert schedule is not None and uncut is not None
    assert np.array_equal(schedule.steps, uncut.steps)
    # The uncut row's build is untouched.
    again = row.build()
    assert _names(again) == rows.case_of(row).stats
    assert again.run_request.boundary.monitor is not None
    # On an assembled row the cut row's problem is the uncut row's object.
    (line,) = [one for one in STATISTICS_ROWS if one.id == "crystal line statistics"]
    assert rows.cut(line, stats=()).build().problem is line.build().problem


@pytest.mark.medium
def test_the_existing_variants_are_unchanged():
    """The existing crystal rows' variants take the new fields' defaults, and a
    variant's statistics, windows, regions and monitor leave its problem the same
    object. Every statistics row but the 37 x 42 plane's takes the defaults of the
    fields that place and shape its beams."""
    existing = (
        *crystal_rows.base_rows(),
        *crystal_rows.in_stage_rows(),
        *crystal_rows.split_rows(),
    )
    beams = (False, None, None, None)
    for row in existing:
        case = crystal_rows.case_of(row)
        assert (case.stats, case.windows, case.regions) == ((), (), ())
        assert (case.cutoff_launch, case.fine_line) == ("edge", False)
        assert _beams(case) == beams
        asked = dataclasses.replace(
            case, stats=("energy",), windows=rows.WINDOWS, regions=rows.REGIONS
        )
        assert make_crystal_variant(asked).problem is make_crystal_variant(case).problem
    for row in STATISTICS_ROWS:
        if row.id != FINE:
            assert _beams(rows.case_of(row)) == beams, row.id


def _beams(case: CrystalVariant) -> tuple[object, ...]:
    return (case.fine_cartesian, case.waist, case.displacements, case.tilts)


FINE = "crystal cartesian 37x42 driver statistics"
"""The driver's row on ``FINE_CARTESIAN``: two displaced beams, tilted apart."""


def _fine() -> tuple[Row, CrystalVariant]:
    (row,) = [one for one in STATISTICS_ROWS if one.id == FINE]
    return row, rows.case_of(row)


@pytest.mark.medium
def test_the_fine_plane_s_launch_is_under_its_budget_with_a_margin():
    """The driver's launch on the 37 x 42 plane removes under a third of its budget.

    The budget in force is the default, the rounding share ``8 n_columns n_omega
    eps`` (3.561e-10 at 1554 columns and 129 bins); the removed share is the larger
    of the two beams' shares of the band's norm left off the sample mask and outside
    the product box, measured 7.708e-11, a margin of 4.6. Both are the launch's own
    check's figures, read from the construction report. The launch is refused above
    its budget, so a platform whose rounding moves the share by more than that margin
    fails here first; the remedy is a decision on the fixture, not a looser number.

    Medium: builds the plane through the driver (about a second).
    """
    row, case = _fine()
    built = _built(row)
    assert (case.space.n_columns, built.grid.n_omega) == (1554, 129)
    assert built.simulation is not None
    report = built.simulation.crystal_report()
    assert report is not None
    assert report.launch_budget == 8 * 1554 * 129 * EPS
    assert report.launch_removed_share < report.launch_budget / 3


def test_the_fine_plane_s_sampling_and_clearance_are_recorded():
    """The 37 x 42 plane's beams: ``w / dx``, ``w / dy`` and the least
    ``(half-width - |displacement|) / w`` over the two beams and the two axes are
    4.51, 4.57 and 3.76 to three figures.

    The axis lies between two nodes along x (the nearest at half a spacing) and on a
    node along y, asserted here as the property the on-axis statistics need.

    The figures are a record of what the launch's margin was measured at, not a
    condition. Fifteen
    trial planes put the removed share under the budget only with ``w / dx`` of 4.5
    and a clearance of 3.8 or more; those thresholds are read off the trials, not
    derived, and this plane sits at 3.76 and is accepted on its measured share. The
    binding premise is the budget's
    (``test_the_fine_plane_s_launch_is_under_its_budget_with_a_margin``).
    """
    _, case = _fine()
    assert case.space is FINE_CARTESIAN
    assert case.waist == FINE_CARTESIAN_WAIST
    assert case.displacements == FINE_CARTESIAN_DISPLACEMENTS
    assert case.tilts == FINE_CARTESIAN_TILTS
    waist = FINE_CARTESIAN_WAIST
    x, y = np.asarray(FINE_CARTESIAN.x), np.asarray(FINE_CARTESIAN.y)
    spacings = (float(x[1] - x[0]), float(y[1] - y[0]))
    half_widths = (-float(x[0]), -float(y[0]))
    clearance = min(
        (half_widths[axis] - abs(centre[axis])) / waist
        for centre in FINE_CARTESIAN_DISPLACEMENTS
        for axis in (0, 1)
    )
    recorded = (waist / spacings[0], waist / spacings[1], clearance)
    assert [f"{value:.3g}" for value in recorded] == ["4.51", "4.57", "3.76"]
    assert math.isclose(float(np.min(np.abs(x))), spacings[0] / 2, rel_tol=1e-12)
    assert 0.0 in y


@pytest.mark.medium
def test_the_fine_plane_s_beams_are_displaced_and_tilted_as_asked():
    """On the built launch each branch's beam is where the case puts it: its
    power-weighted mean stored ``q`` within 5 % of ``-tilt`` on each axis (the tables
    store ``q = -k``; measured: slow ``(-1500, 1200)``, fast ``(989, -791)`` rad/m)
    and its fluence centroid at the nodes within a hundredth of a spacing of its
    displacement (measured: within 1e-9 um), so a driver launch that lost or shared
    the beams' own tilts or displacements fails here by name.

    Medium: builds the plane through the driver (about a second).
    """
    row, case = _fine()
    built = _built(row)
    assert rows.fine_cartesian_departures(built, case) == []
    (slow_q, _), (fast_q, _) = rows.fine_cartesian_beams(built)
    assert np.all(np.sign(slow_q) == -np.sign(FINE_CARTESIAN_TILTS[0]))
    assert np.all(np.sign(fast_q) == -np.sign(FINE_CARTESIAN_TILTS[1]))


def test_the_beams_own_placement_is_refused_where_it_cannot_be_built():
    """The assembled launch is one centred beam, and the plane wave has no beam to
    place: both refuse a variant with the beams' own displacements or tilts."""
    _, case = _fine()
    with pytest.raises(ValueError, match="make_crystal_simulation"):
        make_crystal_variant(case)
    plane = CrystalVariant("plane_wave", displacements=FINE_CARTESIAN_DISPLACEMENTS)
    with pytest.raises(ValueError, match="no plane wave"):
        make_crystal_simulation(plane)


@pytest.mark.medium
def test_the_fine_plane_separates_the_axis_from_the_peak():
    """At the last plane the on-axis intensity is ``0.76 +- 0.02`` of the peak over
    the nodes (measured: 0.7598 at the row's two steps, 0.7609 at eight), and the
    fluence's centroid lies at least one spacing from the window's centre,
    ``x = y = 0``, in units of each axis's spacing (measured: 1.22, at x = 12.5 um and
    y = -5.0 um; 1.10 at the launch, the beams' energy-weighted displacement).

    So an on-axis statistic read at the nearest node, or at the peak, differs from
    the reference's on this row, which a centred beam does not show. The centroid is
    that of ``|E_x|^2 + |E_y|^2`` at the nodes, summed over the bins with their
    energy weights: the reference's synthesis (the tables' field map, then numpy's
    inverse transform over both axes, ``x`` fastest).

    Medium: a reference run of the plane through the driver with the two real-space
    statistics, which the row does not ask for (about two seconds).
    """
    row, case = _fine()
    named = dataclasses.replace(
        case, stats=("peak_intensity", "on_axis_intensity"), windows=(), regions=()
    )
    handler = make_crystal_simulation(named).run(progress="none")
    peak = float(np.asarray(handler["stats/peak_intensity"])[-1])
    axis = float(np.asarray(handler["stats/on_axis_intensity"])[-1])
    assert abs(axis / peak - 0.76) <= 0.02, axis / peak
    built = _built(row)
    tables = crystal_tables_of(built.problem.route)
    assert tables is not None
    state = rows.reference_states(built).steps[-1].finished
    field = np.einsum("ckjb,cjb->ckb", np.asarray(tables.field_map)[:, :2], state)
    space = FINE_CARTESIAN
    x, y = np.asarray(space.x), np.asarray(space.y)
    nodes = np.fft.ifft2(field.reshape(y.size, x.size, 2, -1), axes=(0, 1))
    weights = energy_weights(built.grid.n_omega, built.grid.dt, kind="field")
    fluence = np.einsum("yxkb,b->yx", np.abs(nodes) ** 2, weights)
    total = math.fsum(fluence.ravel())
    centroid = (
        math.fsum((fluence * x[None, :]).ravel()) / total,
        math.fsum((fluence * y[:, None]).ravel()) / total,
    )
    spacings = (float(x[1] - x[0]), float(y[1] - y[0]))
    assert math.hypot(*(c / d for c, d in zip(centroid, spacings, strict=True))) >= 1
    # Signed, where the nodes' convention is written: the energy-weighted
    # displacements put the centroid at +x, beyond a spacing (measured 12.49 um).
    assert centroid[0] > spacings[0], centroid


@pytest.mark.parametrize("row", _rows(_asks("analytic_flux")))
def test_a_perturbation_aligned_at_the_peak_moves_the_flux_within_its_bound(row: Row):
    """The flux bound is a bound and nearly reached: at every observed state, a
    perturbation of ``e = field_bound max|a|`` at every sample, phased so that ``dz``
    lines up with ``z`` at the peak's time sample, moves ``analytic_flux`` by at most
    the rule's bound at the steps' field bound and by more than half of it at the
    worst state (measured: 0.998 to 0.999 of it)."""
    built = _built(row)
    field_bound = crystal_rows.field_bound(
        len(rows.reference_states(built).steps), built
    )
    bound = rows.statistic_rule(built, "analytic_flux", field_bound).bound
    n_t = built.grid.n_t
    worst = 0.0
    for state in rows.reference_states(built).observed():
        factor = np.full(state.shape[-1], 2.0)
        factor[0] = factor[-1] = 1.0
        analytic = np.fft.ifft(state * factor, n=n_t, axis=-1)
        peak = int(np.argmax(rows.monitor_power(state, built)))
        phase = np.exp(1j * np.angle(analytic[:, :, peak]))[:, :, None]
        bins = np.arange(state.shape[-1])
        spread = field_bound * float(np.abs(state).max())
        moved = spread * phase * np.exp(-2j * np.pi * bins * peak / n_t)
        flux = float(rows.recompute(built, state)["analytic_flux"])
        departure = abs(
            float(rows.recompute(built, state + moved)["analytic_flux"]) - flux
        )
        assert departure <= bound
        worst = max(worst, departure)
    assert worst > 0.5 * bound


@pytest.mark.parametrize("row", _rows(_asks("absorbed_energy")))
def test_an_in_stage_absorber_s_power_is_at_most_its_rate_times_the_energy(row: Row):
    """The account's premise: each in-stage channel's power ``p(a)`` is at most
    ``K r ||a||^2`` (:func:`rows.in_stage_rates`, ``K ||a||^2`` the energy) at every
    state the account reads, through the reference's own power (measured: at most
    0.998 of it)."""
    built = _built(row)
    rates = rows.in_stage_rates(built.problem)
    request = built.run_request.for_run(stats=StatsSpec(names=("absorbed_energy",)))
    backend = parity_ladder._backend(NumpyRefBackend, built, request)
    workspace = backend.workspace
    finish = workspace.finish
    read: list[tuple[np.ndarray, tuple[float, float]]] = []

    def finished(state, dz):
        if not read:
            launch = rows.reference_states(built).launch
            read.append((launch, workspace._absorber_powers(launch)))
        read.append((np.array(state), workspace._absorber_powers(state)))
        done, record = finish(state, dz)
        read.append((np.array(done), workspace._absorber_powers(done)))
        return done, record

    workspace.finish = finished
    try:
        run(backend, built.problem, request, owns=True)
    finally:
        backend.close()
    assert len(read) == 1 + 2 * len(rows.reference_states(built).steps)
    for state, powers in read:
        energy = float(rows.recompute(built, state)["energy"])
        for power, rate in zip(powers, rates, strict=True):
            assert power <= rate * energy * (1 + 1e-12)


def test_a_non_uniform_column_weight_is_refused():
    """The route's tables must carry the grid's spectral weights: no weighted row."""
    problem = make_crystal_variant(crystal_rows.variant("line", "chi2+kerr")).problem
    tables = problem.route.tables  # pyright: ignore[reportAttributeAccessIssue]
    weight = np.asarray(tables.column_weight) * np.linspace(0.5, 1.5, tables.q.shape[0])
    weight.setflags(write=False)
    with pytest.raises(TranslationError, match="column_weight must equal"):
        with_tables(problem, column_weight=weight).validate()


def test_the_crossing_clamp_binds_on_a_raised_launch_limit():
    """The monitor's cap shortens an adaptive proposal and stops a fixed schedule.

    On the cutoff line's split with its monitor, the launch limit (3.17e-6 m) raised
    four times (:func:`~backends.crystal_cases.with_launch_limit`): an adaptive run
    started at 3.5 limits takes no step longer than the limit, the cap the monitor
    reads at each check (measured: the cap equals the launch limit at every check
    of every split row's adaptive run; its longest step is exactly 1.0 limit), and
    the same run without the monitor, the control, takes longer ones (measured:
    5.64 limits), so the cap is what holds them; a fixed schedule of steps twice
    the limit passes the raised limit's assembly check and stops on the reference
    with the crossing limit's ``BoundaryError``.
    """
    case = crystal_rows.cutoff_variant(
        "line", absorber="temporal", scheme="split_step", monitor=True
    )
    problem, request = make_crystal_variant(case)
    crossing = problem.split_crossing
    assert crossing is not None
    limit = crossing.launch_limit
    raised = with_launch_limit(problem, 4.0)
    built = crystal_rows.built(case)
    stepper = dataclasses.replace(
        request.stepper, schedule=None, dz_init=3.5 * limit, dz_max=LENGTH
    )

    def longest(monitor) -> float:
        adaptive = describe_run(stepper, stats=StatsSpec(), monitor=monitor)
        validate_run(raised, adaptive)
        marching = dataclasses.replace(built, problem=raised, run_request=adaptive)
        backend = parity_ladder._backend(NumpyRefBackend, marching, adaptive)
        history = run(backend, raised, adaptive, owns=True).joined[0]
        return float(np.max(np.asarray(history.dz)[np.asarray(history.accepted)]))

    assert longest(request.boundary.monitor) <= limit
    assert longest(None) > limit
    count = math.ceil(LENGTH / (2 * limit))
    schedule = FixedSchedule.uniform(0.0, LENGTH, LENGTH / count)
    with pytest.raises(TranslationError):
        _refuse_split_crossing(crossing, schedule)
    _refuse_split_crossing(raised.split_crossing, schedule)
    fixed = describe_run(
        dataclasses.replace(
            request.stepper, schedule=schedule, dz_init=LENGTH / count, dz_max=LENGTH
        ),
        stats=StatsSpec(),
        monitor=request.boundary.monitor,
    )
    marching = dataclasses.replace(built, problem=raised, run_request=fixed)
    backend = parity_ladder._backend(NumpyRefBackend, marching, fixed)
    with pytest.raises(BoundaryError, match="crossing limit fell to"):
        run(backend, raised, fixed, owns=True)


def test_the_many_buckets_row_occupies_sixteen_buckets():
    """Its launch occupies at least 16 distinct walk-off buckets (measured: 19)."""
    (row,) = [one for one in STATISTICS_ROWS if "many buckets" in one.id]
    built = _built(row)
    assert built.run_request.boundary.monitor is not None
    crossing = built.problem.split_crossing
    assert crossing is not None
    power = np.sum(np.abs(rows.reference_states(built).launch) ** 2, axis=1)
    buckets = np.broadcast_to(np.asarray(crossing.buckets), power.shape)
    assert np.unique(buckets[power > 0.0]).size >= 16


def test_the_split_s_two_removals_are_apart():
    """The power's removal ``eps0 c dt sum P (1 - exp(-r dz))`` and the energy's drop
    across the split differ by more than 1000 ``gamma(n_t) E`` on the line split row
    (measured: 1.1e4 to 8.3e4), so an account taking one for the other shows."""
    (row,) = [
        one
        for one in STATISTICS_ROWS
        if one.id == "crystal line temporal split statistics"
    ]
    built = _built(row)
    states = rows.reference_states(built)
    rate = np.asarray(built.problem.responses.temporal_absorber)
    assert states.splits
    for (before, after), step in zip(states.splits, states.steps, strict=True):
        power = rows.monitor_power(before, built)
        taken = EPS0 * C * built.grid.dt * float(power @ -np.expm1(-rate * step.dz))
        energy = float(rows.recompute(built, before)["energy"])
        drop = energy - float(rows.recompute(built, after)["energy"])
        assert abs(taken - drop) > DETECTION * gamma(built.grid.n_t) * energy


def test_a_single_frequency_s_real_power_ripples():
    """The real signal's power at one bin ripples at ``2 omega`` by twice its mean,
    1e13 rounding units, where the analytic signal's power is flat to 7e-16."""
    state = np.zeros((1, 2, GRID.n_omega), complex)
    state[0, 0, rows.WINDOW_EDGE_BIN] = 1.0
    factor = np.full(GRID.n_omega, 2.0)
    factor[0] = factor[-1] = 1.0
    analytic = 0.5 * np.sum(
        np.abs(np.fft.ifft(state * factor, n=GRID.n_t)) ** 2, (0, 1)
    )
    real = np.sum(np.fft.irfft(state, n=GRID.n_t) ** 2, axis=(0, 1))
    mean = analytic.mean()
    assert np.ptp(analytic) < 1e-15 * mean
    assert np.ptp(real) > DETECTION * gamma(GRID.n_t) * mean


@pytest.mark.parametrize(
    "row",
    _rows(
        lambda row, case: (
            "absorbed_power" in case.stats
            and (case.collar or row.id.endswith("Re D statistics"))
        )
    ),
)
def test_an_absorbed_power_channel_clears_its_bound(row: Row):
    """The channel the row holds, above 1000 bounds at the end of the steps: the
    spectral one on Re D (measured: 3.4e10 bounds), the transverse one under a node
    collar (measured: 3.2e4 to 3.8e4)."""
    case = rows.case_of(row)
    built = _built(row)
    power = _statistics(built, row, "steps")["absorbed_power"]
    channel = 1 if case.collar else 0
    assert power[channel] > DETECTION * _bound(built, "absorbed_power")
