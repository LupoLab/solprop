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
from collections.abc import Callable
from functools import partial

import numpy as np

from backends.crystal_cases import (
    KINDS,
    CrystalVariant,
    make_crystal_variant,
    with_tables,
)
from bounds import gamma, ladder_bound
from parity_ladder import Built, Row
from solprop.backends.session import ExecutionOptions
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
    """Return a variant's problem, request and grid, in its kind's node chunks.

    With a `tableau`, the request's embedded pair is that one in place of the
    assembly's (``DOPRI5``).
    """
    problem, request = make_crystal_variant(case)
    if tableau is not None:
        integration = dataclasses.replace(request.integration, tableau=tableau)
        request = dataclasses.replace(request, integration=integration)
    return Built(problem, request, case.grid, options=options(case.kind))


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


def per_evaluation(built: Built) -> float:
    """Return one evaluation's rounding budget, relative to the peak.

    ``32 eps`` per FFT level along time and both transverse axes (``ceil log2 1`` is
    nothing), and ``gamma(40)`` for the synthesis, contraction and projection.
    """
    n_x, n_y = transverse_shape(built.problem)
    depth = (
        math.ceil(math.log2(built.grid.n_to))
        + math.ceil(math.log2(n_x))
        + math.ceil(math.log2(n_y))
    )
    return 32 * EPS * depth + gamma(40)


def field_bound(steps: int, built: Built) -> float:
    """Return a field's bound after `steps` steps: seven evaluations a step, or one."""
    evaluations = max(1, 7 * steps)
    return ladder_bound(
        "native", evaluations * per_evaluation(built), built.grid.n_to, evaluations
    )


BOUND_NOTE = (
    "32 eps per FFT level (time and both transverse axes) and gamma(40) for the "
    "synthesis, contraction and projection of the three components, per evaluation; "
    "seven evaluations a step, added (ladder_bound)."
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
def rows() -> tuple[Row, ...]:
    """Return every crystal row."""
    found: list[Row] = []
    for kind in KINDS:
        for response in RESPONSES:
            found += response_rows(kind, response, 2)
    for kind in KINDS:
        found += response_rows(kind, "chi2+kerr", 4)
    found.append(loss_row())
    found.append(tsit5_row())
    return tuple(found)


def case_of(row: Row) -> CrystalVariant:
    """Return the variant a row builds (its ``build`` is :func:`built` of it)."""
    build = row.build
    assert isinstance(build, partial) and build.func is built
    case = build.args[0]
    assert isinstance(case, CrystalVariant)
    return case
