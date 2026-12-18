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

**Planted faults** (:data:`RECORD_FAULTS`, :func:`fault_ratio`): a resume handed a
record with the account restarted at zero or doubled, its start powers zeroed or
doubled, the energies of the plane before, or the mask's removal dropped, lands
outside those bounds by the margin :data:`FAULT_SIGHT` states on an in-stage and a
split row, or moves nothing where the row cannot see the fault.

**The march check's tolerance** (:func:`step_tolerances`, :func:`weight_departures`):
the native march check's step tolerance, restated reference-side, beside the weighted
march's departure from the unweighted and the uniform marches
(:data:`WEIGHT_DEPARTURES`).

Every run takes its backend class as an argument, so that each comparison can be
made on any backend against itself.
"""

import dataclasses
import functools
import json
import math
from collections.abc import Callable, Mapping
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
from bounds import EPS, gamma
from builders import load_reference
from parity_ladder import Built
from sessions.runs import Records, load_native, native_trial, run, to_planes
from solprop.backends import rk_core
from solprop.backends.numpy_ref import NumpyRefBackend
from solprop.backends.numpy_ref.engines import NumpyRungeKutta
from solprop.backends.records import runge_kutta_policy
from solprop.backends.session import Start
from solprop.boundaries import SpatialAbsorber, absorber
from solprop.grid import FreeGrid
from solprop.stats import StatsSpec
from solprop.stepper import LowStorageRungeKutta, PIController, band_weights
from solprop.stepper.schedule import StepTargets, landing
from solprop.translate.crystal_assembly import assemble_crystal
from solprop.translate.problem import validate_run
from solprop.translate.routes import CrystalKind
from solprop.translate.run_request import RunRequest, describe_run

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
    default) with its centred Gaussian launch, assembled over ``length`` (``LENGTH``
    by default) with no schedule from a first step of ``LENGTH / first_step``, the
    largest step ``length``; ``changes`` are the assembly's absorber arguments; with
    ``account`` the request asks for ``energy`` and ``absorbed_energy``.
    """

    name: str
    kind: CrystalKind
    first_step: int
    changes: Mapping[str, object] = field(default_factory=dict)
    space: FreeGrid | None = None
    account: bool = False
    length: float = LENGTH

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
            save_planes=[self.length],
            dz_max=self.length,
            dz_init=LENGTH / self.first_step,
            schedule=None,
            stats_spec=stats,
            **self.changes,  # pyright: ignore[reportArgumentType]
        )
        built = Built(problem, request, GRID)
        return with_controller(built, weighted_controller(built))


IN_STAGE_LENGTH = 47e-6
"""The in-stage weighted row's length, m, its first step ``LENGTH / 30`` as before.
Over ``LENGTH`` its march (266 attempts) ends on a landing decision whose distance
from its edge is 0.44 of its departure's estimate, where the march check asks more
than ``MODEL_MARGIN``: the estimate of where another backend stands grows with the
attempts, and the landing decision's clearance swings with the length.

The length was chosen by a rule fixed before it was measured: in whole micrometres
from 100 down to 20, the longest at which, on both backends, every clearance the
march check holds to ``MODEL_MARGIN`` is at least 3.0, and at least 2.5 with the
norm bound scaled by 1.05 and by 0.95 and with the length moved by 0.5 um either
way, with at least one rejected step and every witness of
:data:`WEIGHT_DEPARTURES` above :data:`WEIGHT_MARGIN`. The 3.0 and 2.5 select this
fixture only; the check's own threshold stays ``MODEL_MARGIN``. At 47 um: 118
attempts, two rejected; least clearances the final landing's acceptance 6.68 and the
landing decision 6.99; at 46.5 and 47.5 um the least are 4.12 and 2.63. Those two
points are no margin: between them the clearances swing with the length, and the row
clears its premises' threshold of 2 only over about -0.14 um to +0.1 um around 47 um.
The length is an exact constant, which no platform moves; what the narrow window
rests on is that the clearances themselves come out alike on every platform the row
runs on."""


@functools.cache
def weighted_rows() -> tuple[WeightedRow, ...]:
    """Return the weighted rows.

    Each first step is the one its unweighted march is held from in the absorber
    tests (``L / 30`` in-stage, over :data:`IN_STAGE_LENGTH`; ``L / 24`` under the
    split), or ``L`` for the collar; each rejects there under the weights (measured:
    2, 3 and 1 rejected steps). On the two line rows every rejection is forced by
    the first step, at the first attempts, and is the same decision under the
    unweighted and the uniform controllers: ``rejected >= 1`` shows that the
    rejection path runs under the weights (the proposal after it reads the weighted
    norm), not that a decision depends on them. What the weights decide is the step
    sequence (:data:`WEIGHT_DEPARTURES`).
    """
    return (
        WeightedRow(
            "line temporal in-stage weighted",
            "line",
            30,
            {"absorber": absorber(GRID)},
            length=IN_STAGE_LENGTH,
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
    norm: np.ndarray
    """Every attempt's error norm."""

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
        np.asarray(attempts.error_norm, dtype=float),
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
    start_z: float
    """The run's start, m: the launch's, or the resume plane's."""
    start_record: dict[str, Any]
    """The account record the run reports at its own start (the observation of the
    plane it starts at, ``plane_index`` -1): zeros at a launch; at a resume, the
    account the run continues from."""


def planes_run(
    backend_class: type, built: Built, start: Start | None = None
) -> PlaneRun:
    """Return a run of the row on `backend_class` from `start` (the entrance).

    A resumed start's run is asked for the planes after its own (``start_plane``).
    """
    backend = parity_ladder._backend(backend_class, built, _request(built, start))  # pyright: ignore[reportPrivateUsage]
    try:
        return planes_run_on(backend, built, start)
    finally:
        backend.close()


def _request(built: Built, start: Start | None) -> RunRequest:
    """Return the row's request from `start`: the planes after its own."""
    request = built.run_request
    if start is not None:
        request = request.for_run(start_plane=start.plane_index)
    return request


def planes_run_on(backend: Any, built: Built, start: Start | None = None) -> PlaneRun:
    """Return a run of the row from `start` (the entrance) on `backend`, an instance.

    As :func:`planes_run`, on a backend the caller built and closes, so that a run
    can follow another run or a timing probe on it: the crystal statistics are bound
    again first (``mask_warning=None``), since each session forgets the binding at
    its close.
    """
    request = _request(built, start)
    backend.bind_crystal_statistics(mask_warning=None)
    records = Records()
    result = run(backend, built.problem, request, start, between=records)
    observed = [
        (event, plane_field, record["absorbed_energy"])
        for (event, plane_field), (_, record) in zip(
            zip(result.observations, result.fields, strict=True),
            records.taken,
            strict=True,
        )
    ]
    planes = [one for one in observed if one[0].plane_index >= 0]
    ((first, _, start_record),) = [one for one in observed if one[0].plane_index < 0]
    return PlaneRun(
        {event.plane_index: float(event.z) for event, _, _ in planes},
        {event.plane_index: np.asarray(one) for event, one, _ in planes},
        {event.plane_index: dict(record) for event, _, record in planes},
        int(np.count_nonzero(result.joined[0].accepted)),
        float(first.z),
        dict(start_record),
    )


def unbroken(backend_class: type, built: Built) -> PlaneRun:
    """Return the row's run from its launch to its end on `backend_class`."""
    return planes_run(backend_class, built)


def resume_start(
    whole: PlaneRun,
    plane: int = RESUME_PLANE,
    record: Mapping[str, object] | None = None,
) -> Start:
    """Return the start of a run resumed at saved plane `plane` of `whole`.

    The plane's field, and its account record through JSON, as the run's file holds
    it (or `record` in its place: a planted fault, :func:`tampered_record`); the next
    plane is the one after it; ``resume=True``.
    """
    handed = whole.records[plane] if record is None else record
    record = json.loads(json.dumps(dict(handed)))
    return Start(
        field=np.array(whole.fields[plane]),
        z=whole.z[plane],
        plane_index=plane + 1,
        ledgers={"absorbed_energy": record},
        resume=True,
    )


def resumed(
    backend_class: type,
    built: Built,
    whole: PlaneRun,
    plane: int = RESUME_PLANE,
    record: Mapping[str, object] | None = None,
) -> PlaneRun:
    """Return the row's run resumed at `plane` of `whole`, on `backend_class`.

    With `record`, that record is handed on in place of the one `whole` saved.
    """
    return planes_run(backend_class, built, resume_start(whole, plane, record))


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
    """Return the worst ratio to its bound at the resumed start and the planes after.

    `ours` is a resumed run, `theirs` the unbroken one. ``field``: the
    peak-normalised departure of `ours`' saved planes from `theirs` over
    :func:`steps_bound`. ``account``: the largest of the three energies' departures
    over :data:`ACCOUNT_RESUME_BOUND`, at `ours`' own start (its start record against
    `theirs`' record at the resume plane: what the resumed account starts from) and
    at every later plane. ``start_powers``: the larger channel's departure over
    :func:`start_power_bound` at `theirs`' state, at the same records. Only the
    start's comparison holds the restored ``start_powers`` directly: every later
    plane's powers are recomputed from the state by each step, and see the restored
    ones only through the first resumed step's trapezoid in the energies. The planes
    `ours` saved must be the planes `theirs` saved after the resume, each record
    written at a plane a step landed on (``interpolated`` exactly ``False``).
    """
    planes = sorted(ours.fields)
    assert planes and planes == sorted(theirs.fields)[-len(planes) :]
    resume = planes[0] - 1
    assert ours.start_z == theirs.z[resume]
    field_bound = steps_bound(built)
    account = account_resume_bound(built)
    worst = {"field": 0.0, "account": 0.0, "start_powers": 0.0}
    compared = [(ours.start_record, theirs.records[resume], theirs.fields[resume])]
    for plane in planes:
        assert ours.z[plane] == theirs.z[plane]
        departure = parity_ladder.peak_departure(
            ours.fields[plane], theirs.fields[plane]
        )
        worst["field"] = max(worst["field"], departure / field_bound)
        compared.append(
            (ours.records[plane], theirs.records[plane], theirs.fields[plane])
        )
    for mine, other, state in compared:
        assert mine["interpolated"] is False and other["interpolated"] is False
        for name in RECORD_ENERGIES:
            gap = abs(float(mine[name]) - float(other[name]))
            worst["account"] = max(worst["account"], gap / account)
        bounds = start_power_bound(built, state)
        for channel, bound in enumerate(bounds):
            gap = abs(
                float(mine["start_powers"][channel])
                - float(other["start_powers"][channel])
            )
            worst["start_powers"] = max(worst["start_powers"], _ratio(gap, bound))
    return worst


def check_resumed(
    row: ResumedRow, native_class: type, record_property: Callable[[str, object], None]
) -> dict[str, float]:
    """Resume `row` on `native_class` from the reference's record; return the ratios.

    The reference's unbroken run of the row, its premises asserted there
    (:func:`resume_premises`); the field and the account record it saved at
    :data:`RESUME_PLANE`, resumed on `native_class`: the resumed start reports that
    record, and at its start and every later plane the field is within the steps'
    bound, the account's three energies within :data:`ACCOUNT_RESUME_BOUND` and the
    start powers within :func:`start_power_bound` of the reference's
    (:func:`resume_ratios`). Each premise and ratio is recorded through
    `record_property` (a pytest fixture's), ``worst ratio`` the largest ratio.
    """
    built = row.build()
    whole = unbroken(NumpyRefBackend, built)
    found = resume_premises(row, built, whole)
    ours = resumed(native_class, built, whole)
    assert ours.start_record == whole.records[RESUME_PLANE]
    ratios = resume_ratios(built, ours, whole)
    for name, value in found.items():
        record_property(f"{name} at the resume plane in bounds", value)
    for name, value in ratios.items():
        record_property(f"{name} ratio", value)
    record_property("worst ratio", max(ratios.values()))
    assert all(math.isfinite(value) and value <= 1.0 for value in ratios.values()), (
        ratios
    )
    return ratios


def resume_premises(row: ResumedRow, built: Built, whole: PlaneRun) -> dict[str, float]:
    """Return the premises' measured values on `whole`, the unbroken run.

    Asserts: five saved planes on the schedule's edges; the resume plane neither the
    launch nor the end; the march the row names; at the resume plane every channel
    the row has more than ``DETECTION`` of :data:`ACCOUNT_RESUME_BOUND`, and under
    the split the mask's removal more than ``LEAST_DETECTION`` of it (measured: 471
    on the cutoff line, 255 on the cutoff plane), so that a restore that dropped that
    one entry fails by that much. Returns each channel's account there in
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
        assert found["mask_after_split"] > parity_ladder.LEAST_DETECTION, found
    return found


# --- planted faults in the handed record ----------------------------------------------

Fault = Callable[[dict[str, Any], PlaneRun], None]
"""A fault planted in a copy of the record handed to a resumed run, in place: the
record, and the unbroken run it was taken from."""


def _energies_zero(record: dict[str, Any], whole: PlaneRun) -> None:
    for name in RECORD_ENERGIES:
        record[name] = 0.0


def _energies_doubled(record: dict[str, Any], whole: PlaneRun) -> None:
    for name in RECORD_ENERGIES:
        record[name] = 2.0 * float(record[name])


def _powers_zero(record: dict[str, Any], whole: PlaneRun) -> None:
    record["start_powers"] = [0.0, 0.0]


def _powers_doubled(record: dict[str, Any], whole: PlaneRun) -> None:
    record["start_powers"] = [2.0 * float(power) for power in record["start_powers"]]


def _energies_stale(record: dict[str, Any], whole: PlaneRun) -> None:
    earlier = whole.records[RESUME_PLANE - 1]
    for name in RECORD_ENERGIES:
        record[name] = earlier[name]


def _mask_dropped(record: dict[str, Any], whole: PlaneRun) -> None:
    record["mask_after_split"] = 0.0


RECORD_FAULTS: dict[str, Fault] = {
    "account restarted at zero": _energies_zero,
    "account doubled": _energies_doubled,
    "start powers dropped": _powers_zero,
    "start powers doubled": _powers_doubled,
    "energies of the plane before": _energies_stale,
    "mask removal dropped": _mask_dropped,
}
"""The faults a resume of the account can make, planted in the handed record: the
account restarted at zero or doubled, the start powers recomputed as zero or
doubled, the energies of the saved plane before the resume plane, the mask's removal
after the split dropped."""

FAULT_ROWS = ("line temporal in-stage resumed", "cutoff line temporal split resumed")
"""The rows the faults are planted on: one in-stage, one under the split."""

UNSEEN = "unseen"
"""A fault that changes nothing on the row: its ratio is exactly 0."""

FAULT_SIGHT: dict[tuple[str, str], tuple[str | float, str]] = {
    **{
        (FAULT_ROWS[0], fault): (parity_ladder.DETECTION, "")
        for fault in list(RECORD_FAULTS)[:5]
    },
    (FAULT_ROWS[0], "mask removal dropped"): (
        UNSEEN,
        "the in-stage row's mask_after_split is exactly 0.0: dropping it changes "
        "nothing",
    ),
    **{
        (FAULT_ROWS[1], fault): (parity_ladder.DETECTION, "")
        for fault in (
            "account restarted at zero",
            "account doubled",
            "energies of the plane before",
        )
    },
    **{
        (FAULT_ROWS[1], fault): (
            UNSEEN,
            "under the split no absorber acts in-stage: both start powers are exactly "
            "0.0, so zeroing or doubling them changes nothing (the in-stage row holds "
            "them)",
        )
        for fault in ("start powers dropped", "start powers doubled")
    },
    (FAULT_ROWS[1], "mask removal dropped"): (
        parity_ladder.LEAST_DETECTION,
        "the mask's removal at the resume plane is 471 account bounds, below "
        "DETECTION, above LEAST_DETECTION",
    ),
}
"""Each planted fault's sight on each fault row: the least ratio it must reach
(``DETECTION``, or ``LEAST_DETECTION`` for the mask's removal under the split), or
:data:`UNSEEN` with the reason."""


def tampered_record(whole: PlaneRun, fault: str) -> dict[str, Any]:
    """Return `whole`'s record at :data:`RESUME_PLANE`, copied, `fault` planted."""
    record = json.loads(json.dumps(whole.records[RESUME_PLANE]))
    RECORD_FAULTS[fault](record, whole)
    return record


def fault_ratio(
    backend_class: type, built: Built, whole: PlaneRun, fault: str
) -> float:
    """Return how far a resume handed the faulted record lands from `whole`.

    The run resumed at :data:`RESUME_PLANE` on `backend_class` with
    :func:`tampered_record`, against `whole` (the unbroken run of the same backend):
    the largest of :func:`resume_ratios`' three ratios, in bounds.
    """
    ours = resumed(backend_class, built, whole, record=tampered_record(whole, fault))
    return max(resume_ratios(built, ours, whole).values())


# --- the weighted rows' step departures against the march check's tolerance ----------
#
# The native march check (``check_adaptive_march`` in the absorber tests, a module that
# imports native) holds each attempt's step to ``expm1(MODEL_MARGIN tau_k)`` of the
# reference's, ``tau_k`` its first-order estimate of the step's departure. Its
# derivation is restated here from the same inputs, reference-side, so that a weighted
# row can be shown to move its steps away from the unweighted and the uniform marches
# by more than that tolerance: otherwise a backend that ignored the weights, or applied
# ``rtol * 0.01`` uniformly, could pass the check.

MODEL_MARGIN = 2.0
"""The march check's margin on its step and norm estimates (the absorber tests')."""

WEIGHT_MARGIN = 10.0
"""How many times the march check's step tolerance at the first differing attempt the
weighted march's departure from another march must exceed, fixed before measuring."""

RECORDED_ATTEMPTS = 6
"""The reference trials recorded for the tolerance, from the first. The march check
asserts every attempt, so any attempt where the weighted march's step leaves another
march's by more than the tolerance is a valid witness; six bound the replay's cost and
hold a witness on each of the three rows (attempts 2 to 4), with two to spare."""


class Trial(NamedTuple):
    """One reference trial: its start and step, its norm, its states and stages."""

    z: float
    dz: float
    norm: float
    state: np.ndarray
    advanced: np.ndarray
    stages: list[np.ndarray]


def recorded_march(
    built: Built, attempts: int = RECORDED_ATTEMPTS
) -> tuple[March, list[Trial]]:
    """Return the reference's march of the row and its first `attempts` trials.

    The engine's trials are wrapped to copy their inputs and outputs, as the march
    check reads them; the arithmetic is the engine's own.
    """
    problem, request = built.problem, built.run_request
    backend = parity_ladder._backend(NumpyRefBackend, built)  # pyright: ignore[reportPrivateUsage]
    taken: list[Trial] = []

    class Recording(NumpyRungeKutta):
        def trial(self, z: float, dz: float) -> float:
            state = np.array(self._workspace.committed())  # pyright: ignore[reportPrivateUsage]
            norm = super().trial(z, dz)
            if len(taken) < attempts:
                stages = [np.array(stage) for stage in self.stages]
                taken.append(
                    Trial(z, dz, norm, state, np.array(self.trial_state), stages)
                )
            return norm

    tableau = request.stepper.tableau
    backend._runge_kutta = lambda workspace: Recording(workspace, tableau)  # pyright: ignore[reportPrivateUsage]
    try:
        result = run(backend, problem, request)
    finally:
        backend.close()
    joined = result.joined[0]
    return March(
        np.asarray(joined.dz, dtype=float),
        np.asarray(joined.accepted, dtype=bool),
        np.asarray(result.fields[-1]),
        np.asarray(joined.error_norm, dtype=float),
    ), taken


def weighted_norm_bound(built: Built, trial: Trial, bound: float) -> float:
    """Return how far another backend's error norm of `trial` departs from its norm.

    ``embedded_norm_bound`` of the stage tests, restated: the estimate's departure
    carried to the end, at most ``sqrt(N_M)`` times its peak, over the scale, plus
    the norm's relative change with the scale and ``3 eps`` for its sums. The norm is
    the 2-norm over the masked samples of the error over its bin's scale, so a
    departure of at most ``d`` a sample moves it by at most ``d sqrt(sum_i 1 /
    s_i^2)``: under weights, the sum over the masked samples' per-bin scales.
    """
    problem, request = built.problem, built.run_request
    weights = np.asarray(request.stepper.tableau.error_weights, dtype=float)
    peak = max(float(np.max(np.abs(stage))) for stage in trial.stages)
    spread = float(np.sum(np.abs(weights)))
    mask = np.broadcast_to(problem.grids.norm_mask, problem.shape)
    counted = int(np.count_nonzero(mask))
    scale = request.stepper.controller.scale(
        float(np.linalg.norm(trial.state[mask])),
        float(np.linalg.norm(trial.advanced[mask])),
    )
    inverse = 1.0 / np.broadcast_to(scale, problem.shape)[mask]
    return trial.norm * (
        math.sqrt(counted)
        * bound
        * float(np.max(np.abs(trial.advanced)))
        / float(np.linalg.norm(trial.advanced[mask]))
        + 3 * EPS
    ) + trial.dz * spread * bound * peak * math.sqrt(float(np.sum(inverse**2)))


def _drift(march: March, order: int, count: int) -> np.ndarray:
    """The march check's drift: each attempt's largest change of ``log C`` per metre.

    ``C = e / dz^order`` over the accepted steps, the largest of the three around
    each of the first `count` attempts, 1/m.
    """
    accepted = np.flatnonzero(march.accepted)
    constant = np.log(march.norm) - order * np.log(march.dz)
    z = np.concatenate([[0.0], np.cumsum(np.where(march.accepted, march.dz, 0.0))])
    z = z[: march.dz.size]
    slopes = np.abs(np.diff(constant[accepted])) / np.diff(z[accepted])
    drift = np.zeros(count)
    for k in range(count):
        after = int(np.searchsorted(accepted, k))
        around = [
            slopes[i] for i in (after - 2, after - 1, after) if 0 <= i < slopes.size
        ]
        drift[k] = max(around)
    return drift


def _factor_departure(
    controller: PIController,
    history: list[tuple[float, np.ndarray]],
    *,
    rejected: bool,
) -> tuple[float, np.ndarray, tuple[float, ...]]:
    """The march check's step factor before its clip, its departure, and its limits."""
    if rejected:
        ((equivalent, departure),) = history
        order = controller.estimator_order + 1
        raw = controller.safety * equivalent ** (-1.0 / order)
        return raw, -departure / order, (controller.min_factor, 1.0)
    index = len(history) - 1 - controller.lag
    if index < 0:
        return 1.0, np.zeros_like(history[0][1]), ()
    current, current_departure = history[index]
    previous, previous_departure = (
        history[index - 1] if index >= 1 else (1.0, np.zeros_like(current_departure))
    )
    raw = controller.safety * current**-controller.beta1 * previous**-controller.beta2
    change = (
        -controller.beta1 * current_departure - controller.beta2 * previous_departure
    )
    return raw, change, (controller.min_factor, controller.max_factor)


def step_tolerances(built: Built, march: March, trials: list[Trial]) -> np.ndarray:
    """Return the march check's step tolerance at each recorded attempt.

    ``expm1(MODEL_MARGIN tau_k)``, ``tau_k`` the march check's first-order estimate
    of attempt ``k``'s step departure: the reference's decisions replayed through its
    controller (``rk_core``, ``landing``), each attempt's error constant departing by
    its rounding (:func:`weighted_norm_bound` at ``field_bound(a + 1)``, ``a`` steps
    accepted before it, over the norm) and by its drift times the position's
    departure. Over the recorded attempts alone: an attempt's ``tau`` reads only
    those before it.
    """
    problem, request = built.problem, built.run_request
    count = len(trials)
    before = np.concatenate([[0], np.cumsum(march.accepted)[:-1]])
    rounding = np.array(
        [
            weighted_norm_bound(
                built, trial, crystal_rows.field_bound(int(before[k]) + 1, built)
            )
            / trial.norm
            for k, trial in enumerate(trials)
        ]
    )
    policy = runge_kutta_policy(problem, request.stepper)
    controller = policy.controller
    order = controller.estimator_order + 1
    drift = _drift(march, order, count)
    targets = StepTargets(
        save_planes=np.asarray(policy.save_planes, dtype=np.float64),
        hard_kinks=np.asarray(policy.hard_kinks, dtype=np.float64),
        breakpoints=np.asarray(policy.breakpoints, dtype=np.float64),
        dz_max=policy.dz_max,
        z_end=policy.z_end,
        stretch=policy.stretch,
    )
    sources = np.zeros(2 * count)
    proposal_departure = np.zeros(2 * count)
    position_departure = np.zeros(2 * count)
    history: list[tuple[float, np.ndarray]] = []
    tau = np.zeros(count)

    def size(departure: np.ndarray) -> float:
        return float(np.abs(departure) @ sources)

    proposal, z = float(request.stepper.dz_init), 0.0
    for k in range(count):
        sources[2 * k] = rounding[k]
        sources[2 * k + 1] = drift[k] * size(position_departure)
        constant = np.zeros(2 * count)
        constant[2 * k : 2 * k + 2] = 1.0
        stop = landing(z, proposal, targets)
        assert stop.dz == march.dz[k], f"the replay's step {k} is not the march's"
        capped_departure = (
            proposal_departure if proposal < policy.dz_max else np.zeros(2 * count)
        )
        gap = policy.z_end - z
        executed = (
            -position_departure / gap if stop.z_target is not None else capped_departure
        )
        tau[k] = size(executed)
        equivalent_departure = constant + order * proposal_departure
        equivalent, accepted = rk_core.decide(
            policy, float(march.norm[k]), stop.dz, proposal
        )
        assert accepted == march.accepted[k]
        if accepted:
            position_departure = position_departure + stop.dz * executed
            z = stop.z_target if stop.z_target is not None else z + stop.dz
            history.append((equivalent, equivalent_departure))
            following = rk_core.propose(policy, proposal, [norm for norm, _ in history])
        else:
            following = rk_core.reject(policy, proposal, equivalent)
        raw, change, limits = _factor_departure(
            controller,
            history if accepted else [(equivalent, equivalent_departure)],
            rejected=not accepted,
        )
        if limits and limits[0] < raw < limits[1]:
            proposal_departure = proposal_departure + change
        if following >= policy.dz_max:
            proposal_departure = np.zeros(2 * count)
        proposal = following
    return np.expm1(MODEL_MARGIN * tau)


class Departure(NamedTuple):
    """A witness attempt: the weighted march's departure from another march there,
    and the march check's step tolerance there."""

    attempt: int
    """The attempt, from 0."""
    departure: float
    """``|dz_other / dz_weighted - 1|`` there."""
    tolerance: float
    """The march check's step tolerance there, ``expm1(MODEL_MARGIN tau)``; 0.0 is
    the check's bit equality."""

    @property
    def ratio(self) -> float:
        """The departure over the tolerance; infinite under bit equality."""
        return _ratio(self.departure, self.tolerance)


def weight_departures(row: WeightedRow) -> dict[str, Departure]:
    """Return a witness attempt for each alternative to the weighted march.

    For the unweighted and the uniform march, a recorded attempt (both marches take
    it) whose departure over :func:`step_tolerances` of the weighted march is the
    largest (where several tie, the first), infinite where the tolerance is 0.0 (bit
    equality) and the steps differ; attempts whose steps are equal are skipped. Any
    attempt whose ratio exceeds :data:`WEIGHT_MARGIN` is a witness: the attempt
    returned is one, not a unique maximum.
    """
    built = row.build()
    weighted, trials = recorded_march(built)
    tolerances = step_tolerances(built, weighted, trials)
    found: dict[str, Departure] = {}
    for name, controller in (
        ("unweighted", unweighted_controller()),
        ("uniform", uniform_controller()),
    ):
        other = march(NumpyRefBackend, with_controller(built, controller))
        count = min(len(trials), other.dz.size)
        candidates = [
            Departure(
                k,
                float(abs(other.dz[k] / weighted.dz[k] - 1.0)),
                float(tolerances[k]),
            )
            for k in range(count)
            if other.dz[k] != weighted.dz[k]
        ]
        assert candidates, (row.name, name)
        found[name] = max(candidates, key=lambda one: one.ratio)
    return found


WEIGHT_DEPARTURES: dict[str, dict[str, Departure]] = {
    "line temporal in-stage weighted": {
        "unweighted": Departure(2, 2.0113457826509418e-3, 1.327972916582181e-7),
        "uniform": Departure(2, 0.5647764096654336, 1.327972916582181e-7),
    },
    "cartesian 20x22 collar weighted": {
        "unweighted": Departure(2, 0.18486604981490662, 0.0),
        "uniform": Departure(3, 2.500042583976292e-3, 2.230552731257538e-7),
    },
    "line temporal split weighted account": {
        "unweighted": Departure(4, 1.5078721768814525, 8.399757556166312e-6),
        "uniform": Departure(4, 3.182444935767026e-3, 8.399757556166312e-6),
    },
}
"""Measured on the reference (:func:`weight_departures`): per weighted row and
alternative, a witness attempt (the first of the largest ratios; on the in-stage
line attempts 2 and 3 tie exactly), the departure and the tolerance there. Ratios:
in-stage line 1.5e4 and 4.3e6; 20 x 22 collar bit equality (tolerance 0.0,
departure 0.185) and 1.1e4; split line 1.8e5 and 379. A native comparison checks
every attempt, the witness among them, so it separates the weights from both
alternatives by more than :data:`WEIGHT_MARGIN` there. On the split row the first
differing attempt alone would not: there (attempt 1) the departure from the uniform
march is 2.67e-3 against a tolerance of 9.10e-4."""


# -- the weighted norm of one attempt --------------------------------------------------
#
# The adaptive march's comparison above carries its premises at the bound of the build
# it runs on; at a device's rounding envelope they fail on the weighted rows (the step
# and norm estimates leave first order, the landing's clearance falls under two), so a
# device build compares less: the weighted error norm of one attempt from the entrance,
# the march's second, without any decision of the controller. The norm separates the
# weights from the unweighted and the uniform controller, on the same attempt, by more
# than ``WEIGHT_MARGIN`` times the two norms' bounds together, a premise checked at the
# bound of the build.


def entrance_attempt(built: Built, dz: float) -> Trial:
    """Return the reference's trial from the masked launch at the entrance over `dz`.

    Scored by the row's own controller; the state, the end and the stages kept for the
    norm's bound (:func:`weighted_norm_bound`).
    """
    problem = built.problem
    launch = parity_ladder.masked_launch(problem)
    z = float(problem.initial.z)
    backend = parity_ladder._backend(NumpyRefBackend, built)  # pyright: ignore[reportPrivateUsage]
    try:
        load_reference(backend, launch)
        engine = backend._runge_kutta(backend.workspace)  # pyright: ignore[reportPrivateUsage]
        norm = float(engine.trial(z, dz))
        stages = [np.array(stage) for stage in engine.stages]
        return Trial(
            z, dz, norm, np.array(launch), np.array(engine.trial_state), stages
        )
    finally:
        backend.close()


def second_step(built: Built) -> float:
    """Return the step of the reference's second attempt of the row, m.

    The first attempt, over ``dz_init`` as the landing leaves it, is rejected on each
    weighted row (asserted); the controller's shortened step, landed again, is the
    second, from the same state at the entrance (``rk_core``, ``landing``, as the
    march takes them).
    """
    problem, request = built.problem, built.run_request
    policy = runge_kutta_policy(problem, request.stepper)
    targets = StepTargets(
        save_planes=np.asarray(policy.save_planes, dtype=np.float64),
        hard_kinks=np.asarray(policy.hard_kinks, dtype=np.float64),
        breakpoints=np.asarray(policy.breakpoints, dtype=np.float64),
        dz_max=policy.dz_max,
        z_end=policy.z_end,
        stretch=policy.stretch,
    )
    z = float(problem.initial.z)
    proposal = float(request.stepper.dz_init)
    first = landing(z, proposal, targets).dz
    equivalent, accepted = rk_core.decide(
        policy, entrance_attempt(built, first).norm, first, proposal
    )
    assert not accepted, "the row's first attempt is accepted"
    return landing(z, rk_core.reject(policy, proposal, equivalent), targets).dz


def second_attempt(built: Built, dz: float | None = None) -> Trial:
    """Return the reference's second attempt of the row from the entrance.

    Over :func:`second_step`, or `dz` where given (the weighted row's step, for its
    alternatives' norms of the same attempt). The second and not the first: the first
    attempt's step, which the controller rejects, leaves too little content in the
    down-weighted band for the weights to be told from none at a device's rounding
    envelope, an estimate made of truncation error alone.
    """
    return entrance_attempt(built, second_step(built) if dz is None else dz)


def native_second_norm(native_class: type, built: Built, dz: float) -> float:
    """Return native's weighted error norm of the row's trial from the entrance.

    Native's trial from the masked launch over `dz` (``sessions.runs.native_trial``),
    scored by the march's own function (``_testing.weighted_score``, which calls
    ``ResidentRungeKutta::weighted_norm``): the scale from the trial's partials and
    the controller's weights, the norm over the masked samples reduced by native's
    weighted error kernel, on a device build by the device.
    """
    from solprop_native._core import (  # noqa: PLC0415  # pyright: ignore[reportMissingImports, reportMissingModuleSource]
        _testing,
    )

    problem, request = built.problem, built.run_request
    controller = request.stepper.controller
    assert controller.weights is not None
    native = native_class(problem, request, grid=built.grid, options=built.options)
    try:
        load_native(native, parity_ladder.masked_launch(problem))
        partials = native_trial(native, float(problem.initial.z), dz)
        return float(
            _testing.weighted_score(
                native._workspace,  # pyright: ignore[reportPrivateUsage]
                np.ascontiguousarray(partials, dtype=np.float64),
                controller.rtol,
                controller.atol,
                np.ascontiguousarray(controller.weights, dtype=np.float64),
            )
        )
    finally:
        native.close()


def second_norm_premises(built: Built, weighted: Trial) -> dict[str, float]:
    """Return how far the second attempt's weighted norm is from each alternative's.

    For the unweighted and the uniform controller (:func:`unweighted_controller`,
    :func:`uniform_controller`), the reference's norm of the same attempt (the
    weighted row's `weighted`), and the ratio of the two norms' gap to their bounds
    together (:func:`weighted_norm_bound` of each at ``field_bound(1)``, the build's):
    a backend that ignored the weights, or made them uniform, would score within its
    own bound of the other norm, so farther than the weighted norm's bound from the
    reference's when the ratio is over one. The premise asks more than
    :data:`WEIGHT_MARGIN`.
    """
    bound = crystal_rows.field_bound(1, built)
    weighted_bound = weighted_norm_bound(built, weighted, bound)
    found: dict[str, float] = {}
    for name, controller in (
        ("unweighted", unweighted_controller()),
        ("uniform", uniform_controller()),
    ):
        other_built = with_controller(built, controller)
        other = second_attempt(other_built, weighted.dz)
        other_bound = weighted_norm_bound(other_built, other, bound)
        found[name] = _ratio(
            abs(weighted.norm - other.norm), weighted_bound + other_bound
        )
    return found


def check_second_norm(
    row: WeightedRow, native_class: type, record_property: Callable[[str, Any], None]
) -> float:
    """Assert native's weighted norm of the row's second attempt is the reference's.

    Within :func:`weighted_norm_bound` at ``field_bound(1)`` of the build (on a device
    build, the device's envelope), premised on :func:`second_norm_premises` over
    :data:`WEIGHT_MARGIN` for both alternatives. Records the premises, the norms'
    gap and bound, and ``worst ratio``; returns the ratio.
    """
    built = row.build()
    assert built.run_request.stepper.controller.weights is not None
    reference = second_attempt(built)
    premises = second_norm_premises(built, reference)
    for name, value in premises.items():
        record_property(f"{name} gap in bounds", value)
    assert all(value > WEIGHT_MARGIN for value in premises.values()), premises
    bound = weighted_norm_bound(built, reference, crystal_rows.field_bound(1, built))
    ours = native_second_norm(native_class, built, reference.dz)
    departure = abs(ours - reference.norm)
    ratio = _ratio(departure, bound)
    record_property("norm measured", departure / reference.norm)
    record_property("norm bound", bound / reference.norm)
    record_property("worst ratio", ratio)
    assert math.isfinite(ours) and departure <= bound, (ours, reference.norm, bound)
    return ratio


def recomputed_start_powers(built: Built, whole: PlaneRun) -> tuple[float, float]:
    """Return the start powers the reference computes from the resume plane's state.

    What a resume that recomputed the powers from the loaded state, instead of
    restoring the record's, would start from: a reference workspace loads
    `whole`'s field at :data:`RESUME_PLANE` as a launch and reads its account's
    start powers. J/m^3, J/m^2 or J/m.
    """
    backend = parity_ladder._backend(NumpyRefBackend, built)  # pyright: ignore[reportPrivateUsage]
    try:
        workspace = backend.workspace
        workspace.load(
            np.array(whole.fields[RESUME_PLANE]),
            None,
            z=whole.z[RESUME_PLANE],
            resume=False,
        )
        ledger = workspace.absorbed_ledger
        assert ledger is not None
        return ledger.start_powers
    finally:
        backend.close()
