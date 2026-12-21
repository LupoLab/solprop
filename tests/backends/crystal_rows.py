# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The crystal route's parity rows, native against ``numpy_ref`` (SEP 8 V-P2).

Not ``test_crystal_rows.py``, which holds the route's validation rows through
``from_crystal``: these are rows of the case catalogue (``tests/parity_ladder.py``).

**What is compared.** The crystal route's nonlinear evaluation and its Runge-Kutta
march on field grids, on five rungs: the whole stage source at the launch
(``source``), the first stage's derivative there (``derivative``), one step of the
launch scaled by ``parity_ladder.LINEAR_SCALE`` (``linear``: the operator ``D``
alone), the schedule's first step (``one_step``) and its eight steps (``steps``).
The cases are :func:`backends.crystal_cases.make_crystal_variant`'s, chosen so that a
wrong scale factor, a conjugated or mis-signed term or a lost remainder shows:

- the plane wave, the 16-column line and a 9 x 12 plane (108 columns, not a power
  of two), the line and the plane in node chunks of seven, which leave a remainder
  chunk (two columns on the line, three on the plane);
- the χ⁽²⁾ term alone, the Kerr term alone, and both, the χ⁽²⁾ tensor dense and
  with no symmetry (``crystal_cases.GENERIC_D``): all 18 entries of ``d_lab`` are
  non-zero and their magnitudes distinct, so that every contraction term reaches the
  source with a coefficient of its own;
- ``n_to / n_t`` of 2 (256 and 512 samples) and 4 (216 and 864, the 4 rows with
  both terms);
- the launch's branches at phases of 0.3 and -1.1 rad, and on the line and the
  plane a beam tilted off the axis (its transverse spectrum centred at
  ``k_x = 15 000`` rad/m on the line, ``(6 000, -5 000)`` rad/m on the plane);
- one row whose operator has ``Re D`` up to 1000 1/m: a spectral power rate ramped
  across the active band, folded into ``D`` as ``-rate / 2``
  (:func:`backends.crystal_cases.spectral_loss`), with no temporal absorber;
- the shipped pairs: ``DOPRI5`` on every other row, and the line with both terms
  once more under ``TSIT5`` (seven stages too, other nodes and weights;
  :func:`tsit5_row`).

Every comparison is peak-normalised (``metric="peak"``).

**The bounds are rounding budgets fixed before native runs.** One evaluation
transforms along time (``n_to``) and across the plane (``n_x``, ``n_y``), at ``32
eps`` per FFT level, the free-space routes' budget (``free_rows``), and synthesises,
contracts and projects the three components at each sample, ``gamma(40)`` for the
roundings of those sums and products: ``32 eps (ceil log2 n_to + ceil log2 n_x +
ceil log2 n_y) + gamma(40)`` (:func:`per_evaluation`). A step is seven evaluations,
added, and the source one (:func:`field_bound`, through ``bounds.ladder_bound``, which
takes the device envelope on a device build).

**The guard.** Each row switches off the term it claims on the translated problem:
the χ⁽²⁾ tensor ``d_lab`` (:func:`without_quadratic`) or the Kerr coefficient
(:func:`without_cubic`). A row with both terms is two rows, one per term, so that
neither term can clear the other's guard; the second runs every rung but ``linear``,
which it would repeat. Each guarded rung's reference must move by more than
``parity_ladder.DETECTION`` (a thousand) of its bounds. The ``linear`` rung's
launch is ``1e-20`` of the row's, so the source is ``1e-20`` (the χ⁽²⁾ term) or
``1e-40`` (Kerr) of it: the rung is unguarded.
"""

import dataclasses
import functools
import math
from collections.abc import Callable, Sequence
from functools import partial

import numpy as np

from backends.crystal_cases import (
    CARTESIAN_TILT,
    COLLAR_OFFSET,
    KINDS,
    LINE_TILT,
    NODE_RATE_PEAK,
    NONUNIFORM_STEPS,
    PLANE_WAVE_STEPS,
    TEMPORAL_DELAY,
    CrystalVariant,
    make_crystal_variant,
    with_tables,
)
from bounds import gamma, ladder_bound
from parity_ladder import Built, Row
from solprop.backends.session import ExecutionOptions
from solprop.constants import EPS0, C
from solprop.fourier import energy_weights
from solprop.stepper import TSIT5
from solprop.stepper.tableau import Tableau
from solprop.translate.problem import PropagationProblem
from solprop.translate.routes import CrystalKind

EPS = float(np.finfo(float).eps)
"""The machine epsilon."""

CHI3 = 1e-22
"""The Kerr coefficient of the rows with a Kerr term, m^2/V^2."""

PHASES = (0.3, -1.1)
"""The launch's phase on branch 0 and branch 1, rad."""

TILTS: dict[CrystalKind, tuple[float, float]] = {
    "plane_wave": (0.0, 0.0),
    "line": (1.5e4, 0.0),
    "cartesian": (6e3, -5e3),
}
"""The centre of each kind's transverse launch spectrum, ``(k_x, k_y)`` in rad/m:
1.4 of the line's column spacings, and 0.6 and -0.6 of the plane's."""

LOSS = 2000.0
"""The ``Re D`` row's peak spectral power rate, 1/m: ``Re D`` down to -1000 1/m."""

NODE_CHUNK = 7
"""The node chunk of the line and the plane: 16 and 108 columns leave a remainder."""

RESPONSES: dict[str, dict[str, object]] = {
    "chi2": {"quadratic": True, "chi3": 0.0},
    "kerr": {"quadratic": False, "chi3": CHI3},
    "chi2+kerr": {"quadratic": True, "chi3": CHI3},
}
"""Each response's crystal: the χ⁽²⁾ tensor, the Kerr term, or both."""

RUNGS = ("source", "derivative", "linear", "one_step", "steps")
"""The rungs a row runs; the steps of each, for its bound, are :data:`STEPS`."""

STEPS = {"source": 0, "derivative": 0, "linear": 1, "one_step": 1, "steps": 8}
"""The steps each rung marches: none, one, or the schedule's eight."""

LINEAR_UNGUARDED = (
    "The launch is 1e-20 of the row's, so the source is 1e-20 (chi(2)) or 1e-40 (Kerr) "
    "of it: switching the term off cannot move the step by a thousand bounds. Kept as "
    "the comparison of the operator D alone; the other rungs carry the guard."
)
"""Why the ``linear`` rung is unguarded."""

# --- the cases ------------------------------------------------------------------------


def variant(
    kind: CrystalKind, response: str, *, oversampling: int = 2, loss: float = 0.0
) -> CrystalVariant:
    """Return a row's variant: phased branches, tilted where it can be."""
    return CrystalVariant(
        kind,
        oversampling=oversampling,
        phases=PHASES,
        tilt=TILTS[kind],
        loss=loss,
        **RESPONSES[response],  # pyright: ignore[reportArgumentType]
    )


def options(kind: CrystalKind) -> ExecutionOptions | None:
    """Return a kind's execution options: chunks of seven but on the plane wave."""
    return None if kind == "plane_wave" else ExecutionOptions(node_chunk=NODE_CHUNK)


def built(case: CrystalVariant, tableau: Tableau | None = None) -> Built:
    """Return a variant's problem, request and grid, in its node chunks.

    The variant's ``node_chunk``, or :data:`NODE_CHUNK`, but on the plane wave. With
    a `tableau`, the request's embedded pair is that one in place of the assembly's
    (``DOPRI5``).
    """
    problem, request = make_crystal_variant(case)
    if tableau is not None:
        integration = dataclasses.replace(request.integration, tableau=tableau)
        request = dataclasses.replace(request, integration=integration)
    chunked = (
        None
        if case.kind == "plane_wave"
        else ExecutionOptions(node_chunk=case.node_chunk or NODE_CHUNK)
    )
    return Built(problem, request, case.grid, options=chunked)


def without_quadratic(problem: PropagationProblem) -> PropagationProblem:
    """Return the problem with its χ⁽²⁾ tensor ``d_lab`` zeroed."""
    tables = problem.route.tables  # pyright: ignore[reportAttributeAccessIssue]
    zeros = np.zeros_like(tables.d_lab)
    zeros.setflags(write=False)
    return with_tables(problem, d_lab=zeros)


def without_cubic(problem: PropagationProblem) -> PropagationProblem:
    """Return the problem with its Kerr coefficient zeroed."""
    return with_tables(problem, chi3=0.0)


SWITCH_OFFS: dict[str, Callable[[PropagationProblem], PropagationProblem]] = {
    "chi2": without_quadratic,
    "kerr": without_cubic,
    "chi2+kerr": without_quadratic,
}
"""Each response's guard; ``chi2+kerr``'s second row switches off the Kerr term."""

# --- the premises ---------------------------------------------------------------------


def transverse_shape(problem: PropagationProblem) -> tuple[int, int]:
    """Return ``(n_x, n_y)``: the geometry's, ``(1, 1)`` on the plane wave."""
    geometry = problem.transform.geometry
    return (1, 1) if geometry is None else tuple(geometry.shape)  # pyright: ignore[reportReturnType]


DISTINCT = 1e-3
"""How far apart, relative to the largest, two of ``d_lab``'s magnitudes must be."""


def generic_tensor(d_lab: object) -> bool:
    """Return whether every entry of ``d_lab`` is non-zero and no two share a magnitude.

    Two magnitudes are distinct when they differ by :data:`DISTINCT` of the largest.
    """
    magnitudes = np.sort(np.abs(np.asarray(d_lab, dtype=float)).ravel())
    return bool(
        magnitudes.size == 18
        and magnitudes[0] > 0.0
        and np.min(np.diff(magnitudes)) > DISTINCT * magnitudes[-1]
    )


def premises(case: CrystalVariant) -> Callable[[Built], bool]:
    """Return the predicate that the built row has the features the case claims.

    The oversampling; the claimed terms non-zero (the χ⁽²⁾ tensor generic,
    :func:`generic_tensor`) and the others zero; a node chunk
    that leaves a remainder; a tilt; ``Re D`` non-zero exactly when the case has a
    loss; on the plane, ``n_x n_y`` not a power of two.
    """

    def holds(row: Built) -> bool:
        problem = row.problem
        tables = problem.route.tables  # pyright: ignore[reportAttributeAccessIssue]
        n_x, n_y = transverse_shape(problem)
        columns = n_x * n_y
        chunked = row.options is not None and row.options.node_chunk is not None
        real = np.real(np.asarray(problem.linear.phi_constant))
        checks = [
            row.grid.n_to == case.oversampling * row.grid.n_t,
            generic_tensor(tables.d_lab)
            if case.quadratic
            else not np.any(tables.d_lab),
            (tables.chi3 != 0.0) == (case.chi3 != 0.0),
            bool(np.any(real)) == (case.loss != 0.0),
            all(math.cos(phase) != 1.0 for phase in case.phases),
        ]
        if case.kind != "plane_wave":
            checks += [
                chunked and columns % NODE_CHUNK != 0,
                any(case.tilt),
            ]
        if case.kind == "cartesian":
            checks.append(columns & (columns - 1) != 0)
        return all(checks)

    holds.__name__ = "the case's premises hold"
    return holds


# --- the bounds -----------------------------------------------------------------------


def _depth(built: Built, samples: int) -> int:
    """Return the FFT levels along time (`samples`) and both transverse axes."""
    n_x, n_y = transverse_shape(built.problem)
    return (
        math.ceil(math.log2(samples))
        + math.ceil(math.log2(n_x))
        + math.ceil(math.log2(n_y))
    )


def per_evaluation(built: Built) -> float:
    """Return one evaluation's rounding budget, relative to the peak.

    ``32 eps`` per FFT level along time and both transverse axes (``ceil log2 1`` is
    nothing), and ``gamma(40)`` for the synthesis, contraction and projection.
    """
    return 32 * EPS * _depth(built, built.grid.n_to) + gamma(40)


def absorber_evaluation(built: Built) -> float:
    """Return the in-stage absorber term's rounding budget per evaluation.

    Its own transform chain along time (``n_to``) and both transverse axes at ``32
    eps`` per level, and ``gamma(8)`` for the rate's product, the collar's, their sum
    and the term's addition to the stage.
    """
    return 32 * EPS * _depth(built, built.grid.n_to) + gamma(8)


def split_budget(built: Built) -> float:
    """Return the split temporal absorber's rounding budget per accepted step.

    Its transform chain along coarse time (``n_t``) and both transverse axes at ``32
    eps`` per level, and ``gamma(4)`` for the factor ``exp(-rate dz / 2)`` and its
    product.
    """
    return 32 * EPS * _depth(built, built.grid.n_t) + gamma(4)


def in_stage_absorber(problem: PropagationProblem) -> bool:
    """Return whether an absorber acts in-stage: the node collar or the temporal one.

    The node collar is in-stage under both schemes, the temporal absorber under
    ``"nonlinear"`` alone.
    """
    geometry = problem.transform.geometry
    collar = geometry is not None and bool(np.any(geometry.absorber_rate))
    responses = problem.responses
    temporal = (
        responses.temporal_absorber_fine is not None
        and responses.absorber_scheme == "nonlinear"
    )
    return collar or temporal


def split_absorber(problem: PropagationProblem) -> bool:
    """Return whether the temporal absorber acts after each accepted step."""
    responses = problem.responses
    return (
        responses.temporal_absorber is not None
        and responses.absorber_scheme == "split_step"
    )


RUNGE_KUTTA_EVALUATIONS = 7
"""The source evaluations of a step of the shipped embedded pairs, DOPRI5 and Tsit5."""


def field_bound(
    steps: int, built: Built, evaluations: int = RUNGE_KUTTA_EVALUATIONS
) -> float:
    """Return a field's bound after `steps` steps: `evaluations` a step, or one.

    Seven evaluations a step by default, the embedded pairs'; the low-storage march
    passes its four. Each evaluation with an in-stage absorber adds
    :func:`absorber_evaluation`, and each step under the split :func:`split_budget`;
    both are nothing without one, so a row without an absorber keeps its bound bit
    for bit. The device envelope counts a temporal round trip per evaluation, one
    more per evaluation for the in-stage term and one per step for the split.
    """
    problem = built.problem
    in_stage = 1 if in_stage_absorber(problem) else 0
    split = 1 if split_absorber(problem) else 0
    count = max(1, evaluations * steps)
    established = count * (
        per_evaluation(built) + in_stage * absorber_evaluation(built)
    ) + steps * split * split_budget(built)
    round_trips = count * (1 + in_stage) + steps * split
    return ladder_bound("native", established, built.grid.n_to, round_trips)


BOUND_NOTE = (
    "32 eps per FFT level (time and both transverse axes) and gamma(40) for the "
    "synthesis, contraction and projection of the three components, per evaluation; "
    "seven evaluations a step, added (ladder_bound). With an in-stage absorber "
    "(the node collar, or the temporal absorber under the nonlinear scheme) each "
    "evaluation adds the term's own chain, 32 eps per level along n_to and the "
    "transverse axes and gamma(8); under the split scheme each step adds 32 eps per "
    "level along n_t and the transverse axes and gamma(4). The device envelope "
    "counts one temporal round trip per evaluation, one more for an in-stage "
    "absorber, and one per split."
)


# --- the rows -------------------------------------------------------------------------


def crystal_row(
    case: CrystalVariant,
    *,
    name: str,
    response: str,
    features: str,
    why: str,
    switch_off: Callable[[PropagationProblem], PropagationProblem],
    rungs: tuple[str, ...] = RUNGS,
    medium: bool = False,
) -> Row:
    """Return a crystal row: peak-normalised, each rung at :func:`field_bound`."""
    return Row(
        id=f"crystal {name}",
        why=why,
        axes={
            "route": f"crystal {case.kind}",
            "stepper": "rk",
            "response": response,
            "features": features,
        },
        build=partial(built, case),
        rungs={rung: partial(field_bound, STEPS[rung]) for rung in rungs},
        switch_off=switch_off,
        bound_note=BOUND_NOTE,
        expect={"": premises(case)},
        unguarded={"linear": LINEAR_UNGUARDED} if "linear" in rungs else {},
        metric="peak",
        medium=medium,
    )


KIND_NAMES: dict[CrystalKind, str] = {
    "plane_wave": "plane wave",
    "line": "line",
    "cartesian": "cartesian 9x12",
}
"""Each kind's name in a row id."""

MEDIUM_KINDS = frozenset({"cartesian"})
"""The kinds whose rows are medium: the 9 x 12 plane's reference side alone, its
build, rungs and guard, takes 1.0 to 1.1 s (measured on one process), so the row with
native beside it is not under a second; the plane wave's and the line's take 0.25 to
0.4 s."""


def _features(kind: CrystalKind, oversampling: int) -> str:
    """Return a row's features: the oversampling, phases, and tilt and chunks."""
    features = [f"n_to/n_t = {oversampling}", "phased branches"]
    if kind != "plane_wave":
        features += ["tilted beam", f"node chunk {NODE_CHUNK} with a remainder"]
    if kind == "cartesian":
        features.append("n_x n_y = 108")
    return ", ".join(features)


def response_rows(kind: CrystalKind, response: str, oversampling: int) -> list[Row]:
    """Return a kind's row for one response; two with both terms, one per guard."""
    case = variant(kind, response, oversampling=oversampling)
    name = f"{KIND_NAMES[kind]} {response} n_to/n_t {oversampling}"
    features = _features(kind, oversampling)
    medium = kind in MEDIUM_KINDS
    what = {
        "chi2": "the chi(2) term's",
        "kerr": "the Kerr term's",
        "chi2+kerr": "the chi(2) and Kerr terms'",
    }[response]
    rows = [
        crystal_row(
            case,
            name=name,
            response=response,
            features=features,
            why=f"On the crystal {KIND_NAMES[kind]} {what} source, its first stage, "
            "the operator alone, one step and eight steps are the reference's.",
            switch_off=SWITCH_OFFS[response],
            medium=medium,
        )
    ]
    if response == "chi2+kerr":
        rows.append(
            crystal_row(
                case,
                name=f"{name} kerr guard",
                response=response,
                features=features,
                why=f"On the crystal {KIND_NAMES[kind]} the Kerr term beside the "
                "chi(2) term reaches the source, the first stage and the march as "
                "the reference's does.",
                switch_off=without_cubic,
                rungs=tuple(rung for rung in RUNGS if rung != "linear"),
                medium=medium,
            )
        )
    return rows


def loss_row() -> Row:
    """Return the row whose operator has ``Re D`` up to 1000 1/m."""
    case = variant("line", "chi2", loss=LOSS)
    return crystal_row(
        case,
        name="line chi2 n_to/n_t 2 Re D",
        response="chi2",
        features=_features("line", 2) + ", Re D up to 1000 1/m (spectral power rate, "
        "no temporal absorber)",
        why="On the crystal line an operator that decays as well as turns, a spectral "
        "rate folded into D, is the reference's, beside the chi(2) term's source and "
        "march.",
        switch_off=without_quadratic,
    )


TSIT5_RUNGS = ("source", "derivative", "one_step", "steps")
"""The Tsit5 row's rungs. Not ``linear``: one step of the operator alone is
``exp(dz D)`` whatever the pair, which the DOPRI5 twin's rung holds."""


def tsit5_row() -> Row:
    """Return the line with both terms marched by the other shipped pair, ``TSIT5``."""
    case = variant("line", "chi2+kerr")

    def holds(row: Built) -> bool:
        # Seven stages a step, as field_bound counts them.
        tableau = row.run_request.stepper.tableau
        return premises(case)(row) and tableau is TSIT5 and len(tableau.nodes) == 7

    holds.__name__ = "the case's premises hold, its pair Tsit5"
    return dataclasses.replace(
        crystal_row(
            case,
            name="line chi2+kerr n_to/n_t 2 tsit5",
            response="chi2+kerr",
            features=_features("line", 2) + ", Tsit5's embedded pair",
            why="On the crystal line the chi(2) and Kerr terms marched by Tsit5's "
            "stages, nodes and weights are the reference's march.",
            switch_off=without_quadratic,
            rungs=TSIT5_RUNGS,
        ),
        build=partial(built, case, TSIT5),
        axes={
            "route": "crystal line",
            "stepper": "rk (Tsit5)",
            "response": "chi2+kerr",
            "features": _features("line", 2) + ", Tsit5's embedded pair",
        },
        expect={"": holds},
    )


@functools.cache
def base_rows() -> tuple[Row, ...]:
    """Return every crystal row without an absorber."""
    found: list[Row] = []
    for kind in KINDS:
        for response in RESPONSES:
            found += response_rows(kind, response, 2)
    for kind in KINDS:
        found += response_rows(kind, "chi2+kerr", 4)
    found.append(loss_row())
    found.append(tsit5_row())
    return tuple(found)


def rows() -> tuple[Row, ...]:
    """Return every crystal row the catalogue runs.

    :func:`base_rows`, then the absorber rows: :func:`in_stage_rows` and
    :func:`split_rows`.
    """
    return (*base_rows(), *in_stage_rows(), *split_rows())


# --- the absorber rows ----------------------------------------------------------------


def without_absorber(problem: PropagationProblem) -> PropagationProblem:
    """Return the problem with no absorber beyond those folded into ``D``.

    The temporal absorber (its coarse and fine rates), the node rate (zeroed) and the
    split crossing removed; the spectral collar and the transverse ramp, which are in
    ``D``, are kept.
    """
    responses = dataclasses.replace(
        problem.responses, temporal_absorber=None, temporal_absorber_fine=None
    )
    problem = dataclasses.replace(problem, responses=responses, split_crossing=None)
    geometry = problem.transform.geometry
    if geometry is None:
        return problem
    zeros = np.zeros_like(geometry.absorber_rate)
    zeros.setflags(write=False)
    transform = dataclasses.replace(
        problem.transform, geometry=dataclasses.replace(geometry, absorber_rate=zeros)
    )
    route = dataclasses.replace(problem.route, transform=transform)
    return dataclasses.replace(problem, route=route)


def absorber_premises(case: CrystalVariant) -> Callable[[Built], bool]:
    """Return the predicate that the built absorber row has what its case claims.

    The oversampling and the schedule's steps; the temporal absorber present exactly
    when claimed, under the claimed scheme; an in-stage term and a split exactly
    when claimed, the split crossing with the split; a node rate exactly with a
    collar or a hand-built rate; the terms the crystal claims (none on the cutoff
    configuration); off the plane wave, the row's node chunk, which leaves a
    remainder.
    """

    def holds(row: Built) -> bool:
        problem = row.problem
        responses = problem.responses
        tables = problem.route.tables  # pyright: ignore[reportAttributeAccessIssue]
        geometry = problem.transform.geometry
        schedule = row.run_request.stepper.schedule
        temporal = case.absorber == "temporal"
        collar = case.collar or case.node_rate_peak != 0.0
        checks = [
            row.grid.n_to == case.oversampling * row.grid.n_t,
            schedule is not None
            and np.array_equal(schedule.steps, np.asarray(case.step_lengths)),
            (responses.temporal_absorber is not None) == temporal,
            not temporal or responses.absorber_scheme == case.scheme,
            in_stage_absorber(problem)
            == (collar or (temporal and case.scheme == "nonlinear")),
            split_absorber(problem) == (temporal and case.scheme == "split_step"),
            (problem.split_crossing is not None) == split_absorber(problem),
            (geometry is not None and bool(np.any(geometry.absorber_rate))) == collar,
            (tables.chi3 != 0.0) == (case.chi3 != 0.0),
            generic_tensor(tables.d_lab)
            if case.quadratic
            else not np.any(tables.d_lab),
        ]
        if case.kind == "plane_wave":
            checks.append(row.options is None)
        else:
            n_x, n_y = transverse_shape(problem)
            chunk = case.node_chunk or NODE_CHUNK
            checks += [
                row.options is not None and row.options.node_chunk == chunk,
                (n_x * n_y) % chunk != 0,
            ]
        return all(checks)

    holds.__name__ = "the absorber case's premises hold"
    return holds


IN_STAGE_RUNGS = ("derivative", "one_step", "steps")
"""An in-stage absorber row's rungs: the derivative sees the term."""

SPLIT_RUNGS = ("one_step", "steps")
"""A split row's rungs. Not ``derivative``: the split acts after an accepted step,
so the first stage does not see it and its guard could not pass."""

CUTOFF_STEPS = 32
"""The cutoff rows' uniform step count."""


def absorber_row(
    case: CrystalVariant,
    *,
    name: str,
    features: str,
    why: str,
    rungs: tuple[str, ...] = IN_STAGE_RUNGS,
    medium: bool = False,
) -> Row:
    """Return an absorber row: peak-normalised, each rung at :func:`field_bound`.

    The ``steps`` rung is bound at the row's own step count; the guard switches
    every absorber off (:func:`without_absorber`).
    """
    counts = STEPS | {"steps": len(case.step_lengths)}
    response = "none" if case.cutoff else "chi2+kerr"
    return Row(
        id=f"crystal {name}",
        why=why,
        axes={
            "route": f"crystal {case.kind}",
            "stepper": "rk",
            "response": response,
            "features": features,
        },
        build=partial(built, case),
        rungs={rung: partial(field_bound, counts[rung]) for rung in rungs},
        switch_off=without_absorber,
        bound_note=BOUND_NOTE,
        expect={"": absorber_premises(case)},
        metric="peak",
        medium=medium,
    )


def temporal_variant(kind: CrystalKind, **changes: object) -> CrystalVariant:
    """Return a temporal absorber row's variant: both terms, the pulse on the ramp.

    Tilted off the plane wave, in node chunks of :data:`NODE_CHUNK`, on
    :data:`~backends.crystal_cases.PLANE_WAVE_STEPS` steps on the plane wave.
    """
    plane_wave = kind == "plane_wave"
    tilt = {"plane_wave": (0.0, 0.0), "line": LINE_TILT, "cartesian": CARTESIAN_TILT}
    return dataclasses.replace(
        CrystalVariant(
            kind,
            chi3=CHI3,
            tilt=tilt[kind],
            absorber="temporal",
            delay=TEMPORAL_DELAY,
            steps=PLANE_WAVE_STEPS if plane_wave else 8,
            node_chunk=None if plane_wave else NODE_CHUNK,
        ),
        **changes,
    )


def collar_variant(kind: CrystalKind, **changes: object) -> CrystalVariant:
    """Return a node collar row's variant: both terms, on a collar grid.

    On the line the beam is centred :data:`~backends.crystal_cases.COLLAR_OFFSET`
    from the first node, between the collar's two sides, whose nodes hold 3.49e-3
    of the launch's energy. On the plane it is centred on the first node, the
    corner, where the collar covers 431 of the 440 nodes and holds 0.99997 of the
    launch's energy; there, switching the collar off moves the reference by 3.56e12
    bounds on ``derivative`` and 8.14e7 on ``one_step`` and ``steps``. Faults of
    the collar measured on a launch centred on the plane do not apply to this row.
    """
    offset = COLLAR_OFFSET if kind == "line" else 0.0
    return dataclasses.replace(
        CrystalVariant(
            kind, chi3=CHI3, collar=True, offset=offset, node_chunk=NODE_CHUNK
        ),
        **changes,
    )


def cutoff_variant(kind: CrystalKind, **changes: object) -> CrystalVariant:
    """Return a cutoff row's variant: no nonlinearity, 32 steps, the edge launch."""
    return dataclasses.replace(
        CrystalVariant(
            kind,
            quadratic=False,
            cutoff=True,
            steps=CUTOFF_STEPS,
            node_chunk=NODE_CHUNK,
        ),
        **changes,
    )


_IN_STAGE = "temporal absorber in-stage"
_SPLIT = "temporal absorber split"
_CHUNKED = "tilted beam, node chunk 7 with a remainder"
_OFF_MASK = f"in-band samples off the mask, {CUTOFF_STEPS} steps"


@functools.cache
def in_stage_rows() -> tuple[Row, ...]:
    """Return the rows with an in-stage absorber alone (scheme ``"nonlinear"``)."""
    return (
        absorber_row(
            temporal_variant("line"),
            name="line temporal in-stage",
            features=f"{_IN_STAGE}, pulse on the ramp, {_CHUNKED}",
            why="On the crystal line the temporal absorber acts in-stage at each "
            "laboratory node as the reference's does.",
        ),
        absorber_row(
            temporal_variant("cartesian"),
            name="cartesian 9x12 temporal in-stage",
            features=f"{_IN_STAGE}, n_x != n_y, {_CHUNKED}",
            why="On the crystal 9 x 12 plane the temporal absorber acts in-stage at "
            "each laboratory node as the reference's does.",
            medium=True,
        ),
        absorber_row(
            temporal_variant("line", oversampling=4),
            name="line temporal in-stage n_to/n_t 4",
            features=f"{_IN_STAGE}, n_to/n_t = 4",
            why="On the crystal line with n_to/n_t = 4 the in-stage temporal term's "
            "transform scale is the reference's.",
        ),
        absorber_row(
            temporal_variant("plane_wave"),
            name="plane wave temporal in-stage",
            features=f"{_IN_STAGE}, {PLANE_WAVE_STEPS} steps",
            why="On the crystal plane wave the temporal absorber acts in-stage as the "
            "reference's does.",
        ),
        absorber_row(
            collar_variant("line"),
            name="line collar",
            features="node collar, 3.49e-3 of the beam on its nodes",
            why="On the crystal line the designed node collar acts in-stage at each "
            "laboratory node as the reference's does.",
        ),
        absorber_row(
            collar_variant("cartesian"),
            name="cartesian 20x22 collar",
            features="node collar, n_x != n_y, beam on the corner node",
            why="On the crystal 20 x 22 plane the designed node collar acts in-stage "
            "at each laboratory node, in the reference's node order.",
            medium=True,
        ),
        absorber_row(
            collar_variant("line", absorber="temporal", delay=TEMPORAL_DELAY),
            name="line collar + temporal in-stage",
            features=f"node collar and {_IN_STAGE}",
            why="On the crystal line the node collar and the in-stage temporal "
            "absorber add as the reference's do.",
        ),
        absorber_row(
            collar_variant("cartesian", absorber="temporal", delay=TEMPORAL_DELAY),
            name="cartesian 20x22 collar + temporal in-stage",
            features=f"node collar and {_IN_STAGE}, n_x != n_y, beam on the corner "
            "node",
            why="On the crystal 20 x 22 plane the node collar and the in-stage "
            "temporal absorber add as the reference's do, in its node order.",
            medium=True,
        ),
        absorber_row(
            cutoff_variant("line", absorber="temporal"),
            name="cutoff line temporal in-stage",
            features=f"{_IN_STAGE}, {_OFF_MASK}",
            why="On the crystal cutoff line the in-stage temporal term is masked as "
            "the reference's is.",
            medium=True,
        ),
        absorber_row(
            cutoff_variant("line", node_rate_peak=NODE_RATE_PEAK),
            name="cutoff line node rate",
            features=f"hand-built node rate, {_OFF_MASK}",
            why="On the crystal cutoff line the in-stage node term alone is masked as "
            "the reference's is.",
            medium=True,
        ),
    )


@functools.cache
def split_rows() -> tuple[Row, ...]:
    """Return the rows with the temporal absorber split after each accepted step."""
    split_row = partial(absorber_row, rungs=SPLIT_RUNGS)
    return (
        split_row(
            temporal_variant("line", scheme="split_step"),
            name="line temporal split",
            features=f"{_SPLIT}, pulse on the ramp, {_CHUNKED}",
            why="On the crystal line the split temporal absorber acts after each "
            "step at each laboratory node as the reference's does.",
        ),
        split_row(
            temporal_variant("cartesian", scheme="split_step"),
            name="cartesian 9x12 temporal split",
            features=f"{_SPLIT}, n_x != n_y, {_CHUNKED}",
            why="On the crystal 9 x 12 plane the split temporal absorber acts after "
            "each step at each laboratory node as the reference's does.",
            medium=True,
        ),
        split_row(
            temporal_variant("plane_wave", scheme="split_step"),
            name="plane wave temporal split",
            features=f"{_SPLIT}, {PLANE_WAVE_STEPS} steps",
            why="On the crystal plane wave the split temporal absorber acts after "
            "each step as the reference's does.",
        ),
        split_row(
            cutoff_variant("line", absorber="temporal", scheme="split_step"),
            name="cutoff line temporal split",
            features=f"{_SPLIT}, {_OFF_MASK}",
            why="On the crystal cutoff line the mask after the split removes what "
            "the reference's removes.",
            medium=True,
        ),
        split_row(
            cutoff_variant("cartesian", absorber="temporal", scheme="split_step"),
            name="cutoff cartesian temporal split",
            features=f"{_SPLIT}, {_OFF_MASK}",
            why="On the crystal cutoff plane the mask after the split removes what "
            "the reference's removes, on both axes.",
            medium=True,
        ),
        split_row(
            temporal_variant("line", scheme="split_step", schedule=NONUNIFORM_STEPS),
            name="line temporal split non-uniform",
            features=f"{_SPLIT}, non-uniform schedule",
            why="On the crystal line each step's split factor is formed from that "
            "step's length, as the reference's is.",
            rungs=("steps",),
        ),
        split_row(
            collar_variant(
                "line", absorber="temporal", delay=TEMPORAL_DELAY, scheme="split_step"
            ),
            name="line collar + temporal split",
            features=f"node collar in-stage and {_SPLIT}",
            why="On the crystal line the node collar stays in-stage beside the split "
            "temporal absorber, as the reference's does.",
        ),
        split_row(
            collar_variant(
                "cartesian",
                absorber="temporal",
                delay=TEMPORAL_DELAY,
                scheme="split_step",
            ),
            name="cartesian 20x22 collar + temporal split",
            features=f"node collar in-stage and {_SPLIT}, n_x != n_y, beam on the "
            "corner node",
            why="On the crystal 20 x 22 plane the node collar stays in-stage beside "
            "the split temporal absorber, which acts at each laboratory node in the "
            "reference's node order.",
            medium=True,
        ),
        split_row(
            temporal_variant("line", oversampling=4, scheme="split_step"),
            name="line temporal split n_to/n_t 4",
            features=f"{_SPLIT}, n_to/n_t = 4",
            why="On the crystal line with n_to/n_t = 4 the split's coarse grid and its "
            "transform scale are the reference's.",
        ),
    )


def state_energy_bound(state: np.ndarray, bound: float, built: Built) -> float:
    """Return how far a state's energy can move under a peak-normalised field bound.

    A state ``a`` within ``|delta| <= bound P`` of the reference at every sample,
    ``P = max |a|``, has ``||a + delta|^2 - |a|^2| <= bound P (2 |a| + bound P)``
    there; weighted as SEP 8 section 4.4's energy, ``(eps0 c / 2) sum w_c w_b``:
    J/m^2, J/m or J.
    """
    tables = built.problem.route.tables  # pyright: ignore[reportAttributeAccessIssue]
    weights = np.asarray(tables.column_weight)[:, None, None] * energy_weights(
        built.grid.n_omega, built.grid.dt, kind="field"
    )
    magnitude = np.abs(state)
    spread = bound * float(magnitude.max())
    terms = weights * spread * (2.0 * magnitude + spread)
    return 0.5 * EPS0 * C * math.fsum(terms.ravel())


def split_removal_bound(
    pairs: Sequence[tuple[np.ndarray, np.ndarray]], built: Built
) -> float:
    """Return the bound on the split's removal over a run, from the field bound.

    The removal is ``sum_k E(before_k) - E(after_k)``: each step's masked state
    before its split, less the state after the split and its mask. If both states of
    step ``k`` are within that step's field bound ``field_bound(k, built)`` of the
    reference's (peak-normalised), the removal moves by at most the sum over the
    steps of :func:`state_energy_bound` of both states. `pairs` are the reference's
    ``(before_k, after_k)`` in step order. The field rows compare the state at the
    ends of the first step and of the schedule alone: that every step's two states
    are within its bound is this bound's premise, not a result.
    """
    return math.fsum(
        state_energy_bound(state, field_bound(step, built), built)
        for step, pair in enumerate(pairs, start=1)
        for state in pair
    )


def case_of(row: Row) -> CrystalVariant:
    """Return the variant a row builds (its ``build`` is :func:`built` of it)."""
    build = row.build
    assert isinstance(build, partial) and build.func is built
    case = build.args[0]
    assert isinstance(case, CrystalVariant)
    return case
