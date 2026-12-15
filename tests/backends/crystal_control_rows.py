# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The crystal route's control rows: a weighted controller, and a resumed run.

Two sets of runs of the crystal route on field grids, built here with ``numpy_ref``
alone so that another backend's half can be set beside them.

**The weighted rows** (:func:`weighted_rows`): adaptive marches under
``RungeKutta`` whose controller weights the second harmonic's band
(:data:`HARMONIC_BAND`) at :data:`HARMONIC_WEIGHT` (:func:`weighted_controller`,
``band_weights``). A weight vector of ones, or a uniform weight, would let a backend
that drops the weights, or applies one of them as a scalar, take the same steps; so
each row's premises, on the reference, are that it rejects at least one step and
that its accepted steps differ from the unweighted march's and from the march at the
uniform tolerance ``rtol * HARMONIC_WEIGHT`` (:func:`uniform_controller`) by more
than :data:`DIFFERS` relative in at least one step. The rows: the line with the
temporal absorber in-stage, the 20 x 22 plane with its node collar, and the line
with the temporal absorber split after each step, whose request keeps the
absorbed-energy account (SEP 8 section 6.6).

**The resumed rows** (:func:`resumed_rows`): the catalogue's absorber variants on
their fixed schedules with five saved planes (:func:`saved_planes`), each kept
account at every plane. A run resumed at plane :data:`RESUME_PLANE` from the field
and the account record the unbroken run saved there (:func:`resumed`) continues to
the end; at every later plane its field is the unbroken run's within
``crystal_rows.field_bound`` at the schedule's steps, its account's three energies
within :data:`ACCOUNT_RESUME_BOUND`, and its start powers within
:func:`start_power_bound` (:func:`resume_ratios`). Never to the bit: a resumed
Runge-Kutta march evaluates again the stage the unbroken one recycles, and a
resumed low-storage march forms its propagators for the shorter run it is given.
The premises (:func:`resume_premises`): the resume plane is neither the launch nor
the end; there, every channel the row has holds more than ``parity_ladder.DETECTION``
of the account's bound; under the split the mask's removal is not zero.

Every run takes its backend class as an argument, so that each comparison can be
made on any backend against itself.
"""

import dataclasses
import functools
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, NamedTuple

import numpy as np

import parity_ladder
from backends import crystal_rows
from backends import crystal_statistics_rows as statistics_rows
from backends.crystal_cases import (
    BRANCH_AMPLITUDES,
    COLLAR_CARTESIAN,
    COLLAR_KAPPA,
    FRAME,
    GRID,
    LENGTH,
    WAVELENGTH,
    CrystalVariant,
    _gaussian_launch,  # pyright: ignore[reportPrivateUsage]
    crystal_case,
)
from bounds import gamma
from parity_ladder import Built
from sessions.runs import Records, run, to_planes
from solprop.backends.session import Start
from solprop.boundaries import SpatialAbsorber, absorber
from solprop.grid import FreeGrid
from solprop.stats import StatsSpec
from solprop.stepper import LowStorageRungeKutta, PIController, band_weights
from solprop.translate.crystal_assembly import assemble_crystal
from solprop.translate.problem import validate_run
from solprop.translate.routes import CrystalKind
from solprop.translate.run_request import describe_run

# --- the weighted rows ----------------------------------------------------------------

RTOL = 1e-8
"""The rows' relative tolerance, the crystal assembly's in the case catalogue."""

ATOL = 1e-14
"""The rows' absolute tolerance, V/m."""

HARMONIC_BAND = (500e-9, 545e-9)
"""The weighted band, a pair of vacuum wavelengths, m: around 515 nm, the second
harmonic of the launch's 1030 nm, from the active band's short edge (459 nm on
``GRID``) upwards. It holds 7 of ``GRID``'s 83 active bins."""

HARMONIC_WEIGHT = 0.01
"""The weight of :data:`HARMONIC_BAND`'s bins: their error held to ``rtol / 100``."""

DIFFERS = 1e-6
"""How far, relative, one accepted step of the weighted march must be from the same
step of another march for the two step sequences to differ."""


def weighted_controller(built: Built) -> PIController:
    """Return the weighted rows' controller on the row's grid.

    ``PIController(rtol=RTOL, atol=ATOL)`` with ``band_weights(grid,
    [HARMONIC_BAND], HARMONIC_WEIGHT)``: one weight per bin, ``(n_omega,)`` in the
    grid's order, 1 outside the band.
    """
    weights = band_weights(built.grid, [HARMONIC_BAND], HARMONIC_WEIGHT)
    return PIController(rtol=RTOL, atol=ATOL, weights=weights)


def unweighted_controller() -> PIController:
    """Return the controller of :func:`weighted_controller` without its weights."""
    return PIController(rtol=RTOL, atol=ATOL)


def uniform_controller() -> PIController:
    """Return the unweighted controller at the uniform tolerance ``RTOL * 0.01``."""
    return PIController(rtol=RTOL * HARMONIC_WEIGHT, atol=ATOL)


def with_controller(built: Built, controller: PIController) -> Built:
    """Return the row with `controller` in place of its own, the request validated.

    The problem, the grid, the options, the statistics and every other setting of the
    stepper are kept.
    """
    request = built.run_request
    settings = dataclasses.replace(request.stepper, controller=controller)
    changed = describe_run(settings, stats=request.observation.stats)
    validate_run(built.problem, changed)
    return dataclasses.replace(built, run_request=changed)


@dataclass(frozen=True)
class WeightedRow:
    """An adaptive crystal march under :func:`weighted_controller`.

    The crystal of ``crystal_cases.crystal_case(kind)`` on ``space`` (its own by
    default) with its centred Gaussian launch, assembled over ``LENGTH`` with no
    schedule from a first step of ``LENGTH / first_step``, the largest step
    ``LENGTH``; ``changes`` are the assembly's absorber arguments; with ``account``
    the request asks for ``energy`` and ``absorbed_energy``.
    """

    name: str
    kind: CrystalKind
    first_step: int
    changes: Mapping[str, object] = field(default_factory=dict)
    space: FreeGrid | None = None
    account: bool = False

    def build(self) -> Built:
        """Return the row's problem and its weighted request on ``GRID``."""
        case = crystal_case(self.kind)
        if self.space is not None:
            case = dataclasses.replace(case, space=self.space)
        launch = _gaussian_launch(case, GRID, BRANCH_AMPLITUDES, (0.0, 0.0))
        stats = StatsSpec(names=statistics_rows.LEDGER) if self.account else None
        problem, request = assemble_crystal(
            GRID,
            case.space,
            case.medium,
            case.orientation,
            launch,
            frame=FRAME,
            thresholds=case.thresholds,
            controller=unweighted_controller(),
            save_planes=[LENGTH],
            dz_max=LENGTH,
            dz_init=LENGTH / self.first_step,
            schedule=None,
            stats_spec=stats,
            **self.changes,  # pyright: ignore[reportArgumentType]
        )
        built = Built(problem, request, GRID)
        return with_controller(built, weighted_controller(built))


@functools.cache
def weighted_rows() -> tuple[WeightedRow, ...]:
    """Return the weighted rows.

    Each first step is the one its unweighted march is held from in the absorber
    tests (``L / 30`` in-stage, ``L / 24`` under the split), or ``L`` for the
    collar; each rejects there under the weights (measured: 2, 3 and 1 rejected
    steps).
    """
    return (
        WeightedRow(
            "line temporal in-stage weighted",
            "line",
            30,
            {"absorber": absorber(GRID)},
        ),
        WeightedRow(
            "cartesian 20x22 collar weighted",
            "cartesian",
            1,
            {"spatial_absorber": SpatialAbsorber(kappa=COLLAR_KAPPA)},
            space=COLLAR_CARTESIAN,
        ),
        WeightedRow(
            "line temporal split weighted account",
            "line",
            24,
            {"absorber": absorber(GRID), "absorber_scheme": "split_step"},
            account=True,
        ),
    )


def harmonic_in_band() -> bool:
    """Return whether the launch's second harmonic lies inside :data:`HARMONIC_BAND`."""
    low, high = sorted(HARMONIC_BAND)
    return low <= WAVELENGTH / 2.0 <= high


class March(NamedTuple):
    """An adaptive march: every attempt's step and acceptance, and its end."""

    dz: np.ndarray
    """Every attempt's step, m."""
    accepted: np.ndarray
    """Whether each attempt was accepted."""
    end: np.ndarray
    """The state at the end."""

    @property
    def steps(self) -> np.ndarray:
        """The accepted steps, m, in order."""
        return self.dz[self.accepted]

    @property
    def rejected(self) -> int:
        """The rejected attempts."""
        return int(np.count_nonzero(~self.accepted))


def march(backend_class: type, built: Built) -> March:
    """Return the row's march on `backend_class`, built and closed here."""
    backend = parity_ladder._backend(backend_class, built)  # pyright: ignore[reportPrivateUsage]
    try:
        result = run(backend, built.problem, built.run_request)
    finally:
        backend.close()
    attempts = result.joined[0]
    return March(
        np.asarray(attempts.dz, dtype=float),
        np.asarray(attempts.accepted, dtype=bool),
        np.asarray(result.fields[-1]),
    )


def largest_step_departure(ours: np.ndarray, theirs: np.ndarray) -> float:
    """Return the largest ``|ours_k / theirs_k - 1|`` over the steps both took."""
    count = min(ours.size, theirs.size)
    return float(np.max(np.abs(ours[:count] / theirs[:count] - 1.0)))


# --- the resumed rows -----------------------------------------------------------------

RESUME_PLANE = 2
"""The saved plane a resumed run starts from, an index into the five saved planes
from 0: half way along every row's schedule."""

PLANE_EIGHTHS = (2, 3, 4, 6, 8)
"""The five saved planes, in eighths of the schedule's steps: each on a step's
edge, the schedule unchanged."""

ACCOUNT_RESUME_BOUND = statistics_rows.account_bound
"""The account's bound, ``account_bound(built, field_bound)``: the absorbed-energy
account's own bound over the row's schedule (J/m^2, J/m or J), the bound of each
of its three energies."""

RECORD_ENERGIES = ("node_collar", "temporal", "mask_after_split")
"""The account record's energies, compared at :data:`ACCOUNT_RESUME_BOUND`."""

MarchKind = Literal["rk", "low_storage"]
"""A resumed row's march: the embedded pair or the low-storage one."""


@dataclass(frozen=True)
class ResumedRow:
    """A catalogue absorber variant on its fixed schedule, saved at five planes.

    ``case`` is the variant (``crystal_rows.collar_variant``, ``temporal_variant`` or
    ``cutoff_variant``), asked for ``energy`` and ``absorbed_energy``; ``march`` is
    ``"rk"`` (its embedded pair on the schedule) or ``"low_storage"``
    (``LowStorageRungeKutta``).
    """

    name: str
    case: CrystalVariant
    march: MarchKind = "rk"

    def build(self) -> Built:
        """Return the row's problem and its request with :func:`saved_planes`."""
        case = dataclasses.replace(self.case, stats=statistics_rows.LEDGER)
        built = crystal_rows.built(case)
        request = built.run_request
        if self.march == "low_storage":
            settings = dataclasses.replace(
                request.stepper, integrator=LowStorageRungeKutta()
            )
            request = describe_run(settings, stats=request.observation.stats)
        built = dataclasses.replace(built, run_request=request)
        request = to_planes(request, saved_planes(built))
        validate_run(built.problem, request)
        return dataclasses.replace(built, run_request=request)


def saved_planes(built: Built) -> list[float]:
    """Return the five saved planes: the schedule's edges at :data:`PLANE_EIGHTHS`.

    The schedule's step count is a multiple of eight, so each plane is an edge.
    """
    schedule = built.run_request.stepper.schedule
    assert schedule is not None
    count = len(schedule.steps)
    assert count % 8 == 0, count
    edges = np.asarray(schedule.edges, dtype=float)
    return [float(edges[count * eighths // 8]) for eighths in PLANE_EIGHTHS]


@functools.cache
def resumed_rows() -> tuple[ResumedRow, ...]:
    """Return the resumed rows: six under ``RungeKutta``, one low-storage."""
    return (
        ResumedRow("line collar resumed", crystal_rows.collar_variant("line")),
        ResumedRow(
            "cartesian 20x22 collar resumed",
            crystal_rows.collar_variant("cartesian"),
        ),
        ResumedRow(
            "line temporal in-stage resumed", crystal_rows.temporal_variant("line")
        ),
        ResumedRow(
            "cartesian 9x12 temporal in-stage resumed",
            crystal_rows.temporal_variant("cartesian"),
        ),
        ResumedRow(
            "cutoff line temporal split resumed",
            crystal_rows.cutoff_variant(
                "line", absorber="temporal", scheme="split_step"
            ),
        ),
        ResumedRow(
            "cutoff cartesian temporal split resumed",
            crystal_rows.cutoff_variant(
                "cartesian", absorber="temporal", scheme="split_step"
            ),
        ),
        ResumedRow(
            "line collar low-storage resumed",
            crystal_rows.collar_variant("line"),
            march="low_storage",
        ),
    )


class PlaneRun(NamedTuple):
    """A run's saved planes: each plane's position, field and account record."""

    z: dict[int, float]
    """Each saved plane's position, m, by its index."""
    fields: dict[int, np.ndarray]
    """Each saved plane's field, ``(n_columns, 2, n_omega)``."""
    records: dict[int, dict[str, Any]]
    """Each saved plane's account record, the execution record's
    ``absorbed_energy``."""
    accepted: int
    """The accepted steps."""


def planes_run(
    backend_class: type, built: Built, start: Start | None = None
) -> PlaneRun:
    """Return a run of the row on `backend_class` from `start` (the entrance).

    A resumed start's run is asked for the planes after its own (``start_plane``).
    """
    request = built.run_request
    if start is not None:
        request = request.for_run(start_plane=start.plane_index)
    records = Records()
    backend = parity_ladder._backend(backend_class, built, request)  # pyright: ignore[reportPrivateUsage]
    try:
        result = run(backend, built.problem, request, start, between=records)
    finally:
        backend.close()
    planes = [
        (event, plane_field, record["absorbed_energy"])
        for (event, plane_field), (_, record) in zip(
            zip(result.observations, result.fields, strict=True),
            records.taken,
            strict=True,
        )
        if event.plane_index >= 0
    ]
    return PlaneRun(
        {event.plane_index: float(event.z) for event, _, _ in planes},
        {event.plane_index: np.asarray(one) for event, one, _ in planes},
        {event.plane_index: dict(record) for event, _, record in planes},
        int(np.count_nonzero(result.joined[0].accepted)),
    )


def unbroken(backend_class: type, built: Built) -> PlaneRun:
    """Return the row's run from its launch to its end on `backend_class`."""
    return planes_run(backend_class, built)


def resume_start(whole: PlaneRun, plane: int = RESUME_PLANE) -> Start:
    """Return the start of a run resumed at saved plane `plane` of `whole`.

    The plane's field, and its account record through JSON, as the run's file holds
    it; the next plane is the one after it; ``resume=True``.
    """
    record = json.loads(json.dumps(whole.records[plane]))
    return Start(
        field=np.array(whole.fields[plane]),
        z=whole.z[plane],
        plane_index=plane + 1,
        ledgers={"absorbed_energy": record},
        resume=True,
    )


def resumed(
    backend_class: type, built: Built, whole: PlaneRun, plane: int = RESUME_PLANE
) -> PlaneRun:
    """Return the row's run resumed at `plane` of `whole`, on `backend_class`."""
    return planes_run(backend_class, built, resume_start(whole, plane))


def steps_bound(built: Built) -> float:
    """Return the field bound at the schedule's step count, ``crystal_rows``'."""
    schedule = built.run_request.stepper.schedule
    assert schedule is not None
    return crystal_rows.field_bound(len(schedule.steps), built)


def account_resume_bound(built: Built) -> float:
    """Return :data:`ACCOUNT_RESUME_BOUND` at the schedule's field bound."""
    return ACCOUNT_RESUME_BOUND(built, steps_bound(built))


def start_power_bound(built: Built, state: np.ndarray) -> tuple[float, float]:
    """Return each channel's start-power bound at `state`, the reference's.

    The driver rows' form: ``K r (2 ||a|| ||d|| + ||d||^2 + tau (||a|| + ||d||)^2)
    + 2 gamma(n) r K ||a||^2``, ``r`` the channel's in-stage rate (1/m), ``||d||``
    the state's movement under :func:`steps_bound` (``crystal_statistics_rows``'
    norms), ``tau`` the in-stage term's evaluation budget; 0.0 for a channel that
    does not act in-stage, whose power is exactly 0.0 on both sides. J/m^3, J/m^2
    or J/m.
    """
    norm, spread = statistics_rows._norms(state, steps_bound(built), built)  # pyright: ignore[reportPrivateUsage]
    tau = crystal_rows.absorber_evaluation(built)
    rates = statistics_rows.in_stage_rates(built.problem)
    found = [
        statistics_rows.K
        * rate
        * (2.0 * norm * spread + spread**2 + tau * (norm + spread) ** 2)
        + 2.0 * gamma(state.size) * rate * statistics_rows.K * norm**2
        for rate in rates
    ]
    return found[0], found[1]


def _ratio(departure: float, bound: float) -> float:
    """Return `departure` over `bound`; 0 where both are 0, infinite where only it."""
    if bound > 0.0:
        return departure / bound
    return 0.0 if departure == 0.0 else math.inf


def resume_ratios(built: Built, ours: PlaneRun, theirs: PlaneRun) -> dict[str, float]:
    """Return the worst ratio to its bound at the planes after the resume.

    ``field``: the peak-normalised departure of `ours` from `theirs` over
    :func:`steps_bound`; ``account``: the largest of the three energies' departures
    over :data:`ACCOUNT_RESUME_BOUND`; ``start_powers``: the larger channel's over
    :func:`start_power_bound` at `theirs`' state. Over every plane `ours` saved, which
    must be the planes `theirs` saved after the resume, each record written at a
    plane a step landed on (``interpolated`` exactly ``False``).
    """
    planes = sorted(ours.fields)
    assert planes and planes == sorted(theirs.fields)[-len(planes) :]
    field_bound = steps_bound(built)
    account = account_resume_bound(built)
    worst = {"field": 0.0, "account": 0.0, "start_powers": 0.0}
    for plane in planes:
        assert ours.z[plane] == theirs.z[plane]
        mine, other = ours.records[plane], theirs.records[plane]
        assert mine["interpolated"] is False and other["interpolated"] is False
        departure = parity_ladder.peak_departure(
            ours.fields[plane], theirs.fields[plane]
        )
        worst["field"] = max(worst["field"], departure / field_bound)
        for name in RECORD_ENERGIES:
            gap = abs(float(mine[name]) - float(other[name]))
            worst["account"] = max(worst["account"], gap / account)
        bounds = start_power_bound(built, theirs.fields[plane])
        for channel, bound in enumerate(bounds):
            gap = abs(
                float(mine["start_powers"][channel])
                - float(other["start_powers"][channel])
            )
            worst["start_powers"] = max(worst["start_powers"], _ratio(gap, bound))
    return worst


def resume_premises(row: ResumedRow, built: Built, whole: PlaneRun) -> dict[str, float]:
    """Return the premises' measured values on `whole`, the unbroken run.

    Asserts: five saved planes on the schedule's edges; the resume plane neither the
    launch nor the end; the march the row names; at the resume plane every channel
    the row has more than ``DETECTION`` of :data:`ACCOUNT_RESUME_BOUND`, and the
    mask's removal non-zero under the split. Returns each channel's account there in
    bounds (``node_collar``, ``temporal``) and ``mask_after_split`` in bounds.
    """
    case = row.case
    problem = built.problem
    request = built.run_request
    assert crystal_rows.absorber_premises(case)(built)
    integrator = request.integration.method
    if row.march == "low_storage":
        assert isinstance(integrator, LowStorageRungeKutta)
    else:
        assert integrator is None
    assert sorted(whole.fields) == list(range(len(PLANE_EIGHTHS)))
    assert [whole.z[plane] for plane in sorted(whole.z)] == saved_planes(built)
    assert 0 < RESUME_PLANE < len(PLANE_EIGHTHS) - 1
    assert 0.0 < whole.z[RESUME_PLANE] < LENGTH
    record = whole.records[RESUME_PLANE]
    bound = account_resume_bound(built)
    collar, _ = statistics_rows.in_stage_rates(problem)
    temporal = problem.responses.temporal_absorber is not None
    split = crystal_rows.split_absorber(problem)
    assert (collar > 0.0) == (case.collar or case.node_rate_peak != 0.0)
    assert temporal == (case.absorber == "temporal")
    found = {name: float(record[name]) / bound for name in RECORD_ENERGIES}
    if collar > 0.0:
        assert found["node_collar"] > parity_ladder.DETECTION, found
    if temporal:
        assert found["temporal"] > parity_ladder.DETECTION, found
    if split:
        assert record["mask_after_split"] != 0.0, record
    return found
