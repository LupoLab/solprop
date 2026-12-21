# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The low-storage march written out, and the faults a low-storage march could have.

RK4IP on the crystal route written out in NumPy from SEP 24 section 4.3 (the register
form of ``solprop.backends.low_storage``'s docstring): four passes, ``P = Q = exp(h_t
D / 2)`` on the constant operator ``D`` with ``h_t`` the step's run key, then the
finish: the account's end powers at the step's state, the sample mask ``M``, under the
split scheme the split temporal absorber and ``M`` again, the account's trapezoid and
the split's removal. :func:`march` takes one of :data:`FAULTS`' switches, each a fault
a low-storage march could have, named by what it does; :func:`departure` measures how
far the march, faulted or not, is from the reference on the fault's row, in that
row's bounds. The native march's tests plant the same faults and read their
reference-side figures here. One more switch, :data:`ACCOUNT_END_AFTER_SPLIT`, acts only
where a split follows an in-stage collar (the account's end read moved after the split,
the step's trapezoid then opening and closing on the post-split powers); it is not in
:data:`FAULTS`, and the native account test measures it on its own collar and split
case.

**What is shared with the reference, and why.** The source of each pass is the
reference's own evaluation (``workspace.lab_source``) and the in-stage absorber's term
its ``CrystalPass.absorber_term``: the march under test is the passes, the flows and
the finish around them, not the crystal's source, which the source rows hold. The
split's product in time is the reference's ``apply_temporal_rate``, the time factor
the split rows hold. The run keys (:func:`run_keys`), the flows, the weights, the
mask, the transverse transforms of the split, the account's powers, trapezoid and
energies are written out here.
"""

import functools
import math
from typing import NamedTuple

import numpy as np

import parity_ladder
from backends import crystal_low_storage_rows as low_storage
from backends import crystal_statistics_rows as statistics_rows
from builders import load_reference
from parity_ladder import Built, Row
from solprop.backends.numpy_ref import NumpyRefBackend
from solprop.backends.numpy_ref.passes.stepping import apply_temporal_rate
from solprop.constants import EPS0, C
from solprop.fourier import energy_weights
from solprop.stepper.schedule import FixedSchedule
from solprop.translate.routes import crystal_tables_of

K = 0.5 * EPS0 * C
"""The equal-flux energy's ``eps0 c / 2``, A/V."""

RUN_SLACK = 1e-12
"""How far apart, relative to the run's first step, two steps of one run may be."""

# --- the faults -------------------------------------------------------------------

SWAPPED_WEIGHTS = "the accumulator takes h/3 of the first slope and h/6 of the next two"
STAGE_WITHOUT_FLOW = "the third pass forms its stage without the flow Q"
SLOPE_WITHOUT_FLOW = "the first pass folds the source without the flow P"
STATE_FOR_ACCUMULATOR = "the fourth pass folds the state in place of the accumulator"
STAGE_FROM_ACCUMULATOR = "the second pass forms its stage from the accumulator"
INVERSE_FLOW = "the flows are exp(-h D / 2), not exp(+h D / 2)"
FIRST_KEY = "every step's flows are keyed on the first run's step"
TERM_TIMES_PREFACTOR = "the in-stage absorber term is multiplied by the prefactor"
TERM_LEFT_OUT = "the in-stage absorber term is left out of the third pass"
SPLIT_NOT_ON_STATE = "the split never reaches the accepted state"
NO_MASK_AFTER_SPLIT = "the mask is not applied after the split"
NO_END_POWERS = "the account takes no end powers of the in-stage absorbers"
ACCOUNT_END_AFTER_SPLIT = "the account's end of step is taken after the split"
"""Under the split, the account's end of step taken once the split is done: its end
powers are read on the finished state, and the split's own account has by then
replaced the carried start powers by the same post-split powers, so the step's
trapezoid opens and closes on them, ``h P_after``, in place of ``h (P_start + P_end) /
2`` with ``P_end`` read before the mask and the split."""


class Fault(NamedTuple):
    """A fault of a low-storage march, the row and rung it is measured on."""

    name: str
    """What the fault does: one of this module's switches."""
    row: str
    """The id of the row of ``crystal_low_storage_rows.low_storage_rows()``."""
    rung: str
    """``one_step`` or ``steps`` (the field) or ``run`` (the account)."""


_LINE = "crystal low-storage line n_to/n_t 2 chi2+kerr"
_COLLAR = "crystal low-storage line n_to/n_t 2 collar"

FAULTS = (
    Fault(SWAPPED_WEIGHTS, _LINE, "one_step"),
    Fault(STAGE_WITHOUT_FLOW, _LINE, "one_step"),
    Fault(SLOPE_WITHOUT_FLOW, _LINE, "one_step"),
    Fault(STATE_FOR_ACCUMULATOR, _LINE, "one_step"),
    Fault(STAGE_FROM_ACCUMULATOR, _LINE, "one_step"),
    Fault(INVERSE_FLOW, "crystal low-storage line n_to/n_t 2 chi2 Re D", "one_step"),
    Fault(FIRST_KEY, "crystal low-storage line n_to/n_t 2 chi2+kerr two runs", "steps"),
    Fault(
        TERM_TIMES_PREFACTOR,
        "crystal low-storage line n_to/n_t 2 temporal in-stage",
        "one_step",
    ),
    Fault(TERM_LEFT_OUT, _COLLAR, "steps"),
    Fault(
        SPLIT_NOT_ON_STATE,
        "crystal low-storage line n_to/n_t 2 temporal split",
        "steps",
    ),
    Fault(
        NO_MASK_AFTER_SPLIT,
        "crystal low-storage cutoff line temporal split",
        "one_step",
    ),
    Fault(NO_END_POWERS, _COLLAR, "run"),
)
"""Every fault, with the row and rung where it moves the compared quantity most
plainly. The account's fault is compared on the account (``absorbed_energy``) at the
run rung's planes, every other on the field."""

# --- the march --------------------------------------------------------------------


def run_keys(schedule: FixedSchedule) -> np.ndarray:
    """Return each step's flow key, m: the mean step of its run.

    A run is the longest stretch of consecutive steps within :data:`RUN_SLACK` of its
    first, relative; its key is its span over its count, or a lone step's own length.
    """
    steps, edges = np.asarray(schedule.steps), np.asarray(schedule.edges)
    keys = np.empty_like(steps)
    start = 0
    while start < steps.size:
        end = start + 1
        while end < steps.size and abs(steps[end] - steps[start]) <= RUN_SLACK * abs(
            steps[start]
        ):
            end += 1
        count = end - start
        keys[start:end] = (
            steps[start] if count == 1 else (edges[end] - edges[start]) / count
        )
        start = end
    return keys


class Marched(NamedTuple):
    """The written-out march's states and account, after each step."""

    states: tuple[np.ndarray, ...]
    """The finished state after each step: masked, split and masked again."""
    accounts: tuple[tuple[float, float, float], ...]
    """``(node_collar, temporal, mask_after_split)`` after each step, J/m^3, J/m^2 or
    J/m, as ``absorbed_energy`` and the account's record order them."""


def march(  # noqa: PLR0915 - the passes and the finish in their order
    built: Built, count: int | None = None, *, fault: str | None = None
) -> Marched:
    """Return `count` steps of RK4IP written out (default: the schedule's), faulted.

    `fault` is one of :data:`FAULTS`' names, or ``None`` for the march itself. The
    launch is loaded as the session loads it (masked to ``M``). Without an in-stage
    absorber the account's powers are 0.0 (the reference's, too).
    """
    problem = built.problem
    schedule = built.run_request.stepper.schedule
    assert schedule is not None, "the low-storage march replays a schedule"
    steps = len(schedule.steps) if count is None else count
    tables = crystal_tables_of(problem.route)
    assert tables is not None, "the march is the crystal route's"
    admitted = np.asarray(tables.admitted)[:, None, :]
    column = np.asarray(tables.column_weight, dtype=float)
    weights = energy_weights(built.grid.n_omega, built.grid.dt, kind="field")
    operator = np.asarray(problem.linear.phi_constant)
    responses = problem.responses
    split_rate = (
        responses.temporal_absorber
        if responses.absorber_scheme == "split_step"
        else None
    )
    geometry = problem.transform.geometry
    keys = run_keys(schedule)
    if fault == FIRST_KEY:
        keys = np.full_like(keys, keys[0])
    edges = np.asarray(schedule.edges)
    prefactor = np.asarray(responses.prefactor_constant)
    sign = -1.0 if fault == INVERSE_FLOW else 1.0
    backend = parity_ladder._backend(NumpyRefBackend, built)
    try:
        workspace = backend.workspace
        crystal = workspace._crystal
        assert crystal is not None

        def mask(values: np.ndarray) -> np.ndarray:
            return np.where(admitted, values, 0.0)

        def energy(values: np.ndarray) -> float:
            magnitude = np.abs(values) ** 2
            return K * float(np.einsum("cjb,c,b->", magnitude, column, weights))

        def powers(values: np.ndarray) -> tuple[float, float]:
            # -eps0 c sum w_c w_b Re(a* T), T each in-stage absorber's term alone.
            found = []
            for channel in ("node_collar", "temporal"):
                term = crystal.absorber_term(values, channel=channel)
                if term is None or fault == NO_END_POWERS:
                    found.append(0.0)
                    continue
                inner = np.einsum(
                    "cjb,c,b->", np.real(np.conj(values) * term), column, weights
                )
                found.append(-EPS0 * C * float(inner))
            return found[0], found[1]

        def source(values: np.ndarray, z: float, which: int) -> np.ndarray:
            found = np.array(workspace.lab_source(values, z))
            if fault == TERM_TIMES_PREFACTOR or (fault == TERM_LEFT_OUT and which == 3):
                term = crystal.absorber_term(values)
                if term is not None and fault == TERM_TIMES_PREFACTOR:
                    found += (prefactor - 1.0) * term
                elif term is not None:
                    found -= term
            return found

        def split(values: np.ndarray, dz: float) -> np.ndarray:
            assert split_rate is not None
            if geometry is None:
                return apply_temporal_rate(values, split_rate, dz, kind="field")
            n_x, n_y = geometry.shape
            shape = (n_y, n_x, *values.shape[1:])
            nodes = np.fft.ifft2(values.reshape(shape), axes=(0, 1)).reshape(
                values.shape
            )
            nodes = apply_temporal_rate(nodes, split_rate, dz, kind="field")
            return np.fft.fft2(nodes.reshape(shape), axes=(0, 1)).reshape(values.shape)

        state = np.array(load_reference(backend, parity_ladder.masked_launch(problem)))
        start = powers(state)
        account = [0.0, 0.0, 0.0]
        states, accounts = [], []
        third, sixth = 1.0 / 3.0, 1.0 / 6.0
        if fault == SWAPPED_WEIGHTS:
            third, sixth = sixth, third
        for step in range(steps):
            z, h = float(edges[step]), float(schedule.steps[step])
            middle, end = z + 0.5 * h, z + h
            flow = np.exp(operator * (sign * 0.5 * float(keys[step])))
            # Pass 1: F1 at z_n; A <- P A, g <- P S, B <- A + h/6 g, C <- A + h/2 g.
            found = source(state, z, 1)
            state = flow * state
            slope = found if fault == SLOPE_WITHOUT_FLOW else flow * found
            accumulator = state + (sixth * h) * slope
            stage = state + (0.5 * h) * slope
            # Pass 2: F2 at z_m; B <- B + h/3 S, C <- A + h/2 S.
            found = source(stage, middle, 2)
            accumulator = accumulator + (third * h) * found
            base = accumulator if fault == STAGE_FROM_ACCUMULATOR else state
            stage = base + (0.5 * h) * found
            # Pass 3: F3 at z_m; B <- B + h/3 S, C <- Q (A + h S).
            found = source(stage, middle, 3)
            accumulator = accumulator + (third * h) * found
            stage = state + h * found
            if fault != STAGE_WITHOUT_FLOW:
                stage = flow * stage
            # Pass 4: F4 at z_n + h; A <- Q B + h/6 S.
            found = source(stage, end, 4)
            folded = state if fault == STATE_FOR_ACCUMULATOR else accumulator
            state = flow * folded + (h / 6.0) * found
            # The finish: the account's end powers, the mask, the split, the mask.
            ends = powers(state)
            finished = mask(state)
            if split_rate is not None and fault != SPLIT_NOT_ON_STATE:
                before = energy(finished)
                after = split(finished, h)
                finished = after if fault == NO_MASK_AFTER_SPLIT else mask(after)
                account[1] += before - energy(finished)
                account[2] += energy(after) - energy(finished)
            if fault == ACCOUNT_END_AFTER_SPLIT:
                # The end read after the split, on the finished state; the split has
                # already made the same powers the step's start powers, so the
                # trapezoid opens and closes on them (h P_after), and they open the
                # next step.
                start = ends = powers(finished)
            account[0] += 0.5 * h * (start[0] + ends[0])
            account[1] += 0.5 * h * (start[1] + ends[1])
            # Without the split the masked state is the state: the next step opens
            # on the powers this one closed on.
            start = ends if split_rate is None else powers(finished)
            state = finished
            states.append(state)
            accounts.append((account[0], account[1], account[2]))
    finally:
        backend.close()
    return Marched(tuple(states), tuple(accounts))


# --- the measurement --------------------------------------------------------------


@functools.cache
def _rows() -> dict[str, Row]:
    return {row.id: row for row in low_storage.low_storage_rows()}


def row_of(fault: Fault) -> Row:
    """Return the low-storage row a fault is measured on."""
    return _rows()[fault.row]


def departure(row: Row, rung: str, fault: str | None = None) -> float:
    """Return how far :func:`march` is from the reference on `row` at `rung`, in bounds.

    ``one_step`` and ``steps``: the peak-normalised field departure over the rung's
    bound. ``run``: the account's largest channel departure from the reference's
    ``absorbed_energy`` over the run rung's planes, over
    ``crystal_statistics_rows.account_bound`` under the rung's bound. A march that
    diverged (a non-finite state or account) is infinitely far.
    """
    built = row.build()
    schedule = built.run_request.stepper.schedule
    assert schedule is not None
    count = 1 if rung == "one_step" else len(schedule.steps)
    field_bound = row.rungs[rung](built)
    with np.errstate(all="ignore"):
        marched = march(built, count, fault=fault)
        if rung != "run":
            reference = parity_ladder._field(parity_ladder.reference(built, rung, row))
            moved = parity_ladder.peak_departure(marched.states[-1], reference)
            measured = moved / field_bound
        else:
            run = parity_ladder.reference(built, "run", row)
            account = np.asarray(run.statistics["absorbed_energy"])
            edges = np.asarray(schedule.edges)
            planes = low_storage.run_planes(built)
            taken = [int(np.argmin(np.abs(edges - plane))) for plane in planes]
            written = np.array([marched.accounts[k - 1][:2] for k in taken])
            moved = float(np.max(np.abs(written - account)))
            measured = moved / statistics_rows.account_bound(built, field_bound)
    return measured if math.isfinite(measured) else math.inf


def factor(fault: Fault) -> float:
    """Return how many of its row's bounds `fault` moves the compared quantity by."""
    return departure(row_of(fault), fault.rung, fault.name)
