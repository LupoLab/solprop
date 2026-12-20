# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The crystal route's statistics rows: whole-plane statistics, monitor and account.

Rows of the case catalogue (``tests/parity_ladder.py``) that compare, native against
``numpy_ref``, every statistic their request names, at the launch (the ``launch``
rung) and at the end of their fixed schedule (``steps``), and on the rows built
through the driver (:func:`driver_built`) also at every saved plane of a complete
run (``run``) and at the stored last plane (``last_plane``). Their field rungs are
the crystal rows' (``backends.crystal_rows``): each row derives from one of those,
keeps its switch-off and its field bound (``crystal_rows.field_bound`` at the
row's own step count), and adds a request. They are not part of
``crystal_rows.rows()``, so that no test parametrised over the field rows sees them.

**The statistics** (:data:`COMPARED_STATISTICS`): the whole-plane spectral sums
(:data:`WHOLE_PLANE`), ``analytic_flux`` and ``absorbed_energy``. Each is compared
absolutely, with the bound :func:`statistic_rule` derives from the rung's field
bound before any run; its derivation is in that function's docstring.

**The windows and regions.** :data:`WINDOWS`, three half-open spectral windows, one
of whose upper edges is a bin with content; :data:`REGIONS`, two half-open boxes on
the stored ``q``, one of whose edges is a stored ``q`` with content.

**What no row carries.** The tables' column weight must equal the grid's spectral
weights (the crystal route's own check refuses any other, measured on the base line:
``TranslationError`` "tables.column_weight must equal the grid's spectral weights"),
and those are uniform on every grid here, so no row has a non-uniform column weight:
a column weight left out of a sum, on the plane wave (whose weight is 1) or in a
total read with its columns permuted, is not visible on any row, and is left to a
test on a supplied state. Neither are the zero and Nyquist bins: they are off the
active band on every row (asserted), so their weights are left to such a test too.
"""

import dataclasses
import functools
import math
from collections.abc import Callable
from functools import partial
from typing import NamedTuple

import numpy as np

import parity_ladder
from backends import crystal_rows
from backends.crystal_cases import (
    FINE_CARTESIAN,
    FINE_CARTESIAN_DISPLACEMENTS,
    FINE_CARTESIAN_TILTS,
    FINE_CARTESIAN_WAIST,
    FINE_LINE,
    GRID,
    NONUNIFORM_STEPS,
    TEMPORAL_DELAY,
    CrystalVariant,
    make_crystal_simulation,
)
from bounds import EPS, gamma
from parity_ladder import Built, Row, Statistic
from sessions.runs import run as session_run
from solprop.backends.numpy_ref import NumpyRefBackend
from solprop.backends.session import ExecutionOptions
from solprop.constants import EPS0, C
from solprop.fourier import energy_weights, spectral_density
from solprop.stats import StatsSpec
from solprop.translate.problem import PropagationProblem
from solprop.translate.routes import crystal_tables_of

K = 0.5 * EPS0 * C
"""The equal-flux energy's ``eps0 c / 2`` (SEP 8 section 4.4), A/V: ``K |a|^2`` is
a branch's axial flux, W/m^2, for ``a`` in V/m."""

WHOLE_PLANE = (
    "energy",
    "branch_energy",
    "energy_window",
    "beam_spectrum",
    "spectral_flux",
    "branch_spectrum",
    "region_spectrum",
    "product_margin_share",
    "absorbed_power",
)
"""The whole-plane statistics: spectral sums of ``|a|^2`` on the stored grid."""

COMPARED_STATISTICS = (*WHOLE_PLANE, "analytic_flux", "absorbed_energy")
"""Every statistic the rows compare."""


def _windows() -> tuple[tuple[float, float], ...]:
    """:data:`WINDOWS`, from the frequencies of :data:`~backends.crystal_cases.GRID`."""
    omega = np.asarray(GRID.omega)
    return (
        (float(omega[30]), float(omega[41])),
        (float(omega[41]), float(omega[45])),
        (float(omega[70]), float(omega[94])),
    )


WINDOWS = _windows()
"""Three half-open windows ``lo <= omega < hi``, rad/s, on :data:`GRID`'s bins.

``[omega_30, omega_41)`` ends exactly on bin 41, where the variants' 1030 nm launch
peaks (so that a window closed at its upper edge takes that bin's content);
``[omega_41, omega_45)`` begins there; ``[omega_70, omega_94)`` holds the second
harmonic's band. Three windows, so that the statistic's ``(n_windows, 2)`` is not
square, and not placed symmetrically about the launch. On another grid
(``n_to / n_t`` of 4) they are three windows whose edges fall between bins."""

WINDOW_EDGE_BIN = 41
"""The bin on which the first window's upper edge lies."""


def _regions() -> tuple[tuple[float, float, float, float], ...]:
    """:data:`REGIONS`, from :data:`FINE_LINE`'s stored ``q = 0.0 - k_x``."""
    stored = 0.0 - np.asarray(FINE_LINE.k_x)
    spacing = float(np.min(np.diff(np.unique(stored))))
    lower = float(stored[np.argmin(np.abs(stored + 2.0 * spacing))])
    upper = float(stored[np.argmin(np.abs(stored + spacing))])
    return (
        (-math.inf, 0.0, -math.inf, math.inf),
        (lower, upper, -math.inf, math.inf),
    )


REGIONS = _regions()
"""Two half-open boxes ``(x_lo, x_hi, y_lo, y_hi)`` on the tables' stored ``q``, 1/m.

``q_x < 0``, the side the tilted beams lie on (their transverse spectra are centred
at ``k_x > 0``, and the tables store ``q = -k``); and ``[q_a, q_b)`` with ``q_a``
and ``q_b`` the stored ``q_x`` of two neighbouring columns two and one spacing below
zero, where the tilted line beams peak: a box closed at its upper edge takes the
column at ``q_b``. ``y`` unbounded. The lines of 16 and 64 samples and the 9 x 12
plane share that lattice of ``q_x`` bit for bit (spacing ``2 pi / 600 um``), so the
edges are stored ``q`` on each; the collar rows' wider windows have another lattice,
on which the second box is an interval between stored ``q``."""


# --- the reference's states -----------------------------------------------------------


class Step(NamedTuple):
    """One accepted step of a reference march, as its finish saw it."""

    dz: float
    """The step's length, m."""
    before: np.ndarray
    """The state at the step's end, before the mask and the split (the account's
    trapezoid's end)."""
    finished: np.ndarray
    """The state the step leaves: masked, split and masked again."""


class ReferenceStates(NamedTuple):
    """The states of the reference's march over a row's schedule."""

    launch: np.ndarray
    """The launch masked to the sample mask, as the session loads it."""
    steps: tuple[Step, ...]
    splits: tuple[tuple[np.ndarray, np.ndarray], ...]
    """Under the split scheme, each step's masked state before its split and the
    state after the split and its mask; empty otherwise."""

    def observed(self) -> tuple[np.ndarray, ...]:
        """Every state a statistic or the monitor reads: the launch, each step's
        finished state and each split's state before it."""
        return (
            self.launch,
            *(step.finished for step in self.steps),
            *(before for before, _ in self.splits),
        )


_STATES = "statistics rows: the reference's states"
"""The key of :func:`reference_states`' measurement in ``Built.readings``."""


def reference_states(built: Built) -> ReferenceStates:
    """Return the reference's states over the row's schedule, measured once.

    A march of the row's own problem and schedule on ``numpy_ref`` with no statistic
    and no monitor (neither changes a state), its workspace's ``finish`` and split
    wrapped to read the states they are given and return, which they then return
    unchanged. Kept in ``built.readings`` under a key that names no rung, so that a
    bound reads it without the row.
    """
    if _STATES in built.readings:
        return built.readings[_STATES]
    request = built.run_request.for_run(stats=StatsSpec())
    backend = parity_ladder._backend(NumpyRefBackend, built, request)
    workspace = backend.workspace
    steps: list[Step] = []
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    finish, split = workspace.finish, workspace._split

    def wrapped_finish(state, dz):
        finished, record = finish(state, dz)
        steps.append(Step(float(dz), np.array(state), np.array(finished)))
        return finished, record

    def wrapped_split(masked, rate, dz, *, removed=None):
        after = split(masked, rate, dz, removed=removed)
        splits.append((np.array(masked), np.array(after)))
        return after

    workspace.finish, workspace._split = wrapped_finish, wrapped_split
    try:
        session_run(backend, built.problem, request, owns=True)
    finally:
        backend.close()
    schedule = built.run_request.stepper.schedule
    assert schedule is not None and len(steps) == len(schedule.steps), (
        f"the reference accepted {len(steps)} steps of the schedule's "
        f"{None if schedule is None else len(schedule.steps)}"
    )
    responses = built.problem.responses
    splitting = (
        responses.temporal_absorber is not None
        and responses.absorber_scheme == "split_step"
    )
    assert len(splits) == (len(steps) if splitting else 0), (
        f"{len(splits)} splits read over {len(steps)} steps: the reference no longer "
        "splits through its workspace's own method"
    )
    states = ReferenceStates(
        np.array(parity_ladder.masked_launch(built.problem)),
        tuple(steps),
        tuple(splits),
    )
    built.readings[_STATES] = states
    return states


# --- the reference's statistics, recomputed ------------------------------------------


def _tables(built: Built):
    tables = crystal_tables_of(built.problem.route)
    assert tables is not None, "a statistics row is on the crystal route"
    return tables


def sample_weights(built: Built) -> np.ndarray:
    """Return ``w_c w_b`` per sample, ``(n_columns, 1, n_omega)``.

    ``w_c`` the tables' column weight (1, m or m^2: plane wave, line, Cartesian), the
    same for both branches; ``w_b`` the field grid's energy weights,
    ``fourier.energy_weights(n_omega, dt, kind="field")``: ``4 dt / n_t`` at every
    interior bin and ``dt / n_t`` at bins 0 and ``n_omega - 1`` (the one-sided
    spectrum's zero and Nyquist bins count once), s. ``n_t`` is the coarse sample
    count, never ``n_to``.
    """
    grid = built.grid
    column = np.asarray(_tables(built).column_weight, dtype=float)
    return column[:, None, None] * energy_weights(grid.n_omega, grid.dt, kind="field")


def density(built: Built) -> np.ndarray:
    """Return the spectral density's prefactor per bin, ``(n_omega,)``, s^2.

    ``2 dt^2 / pi`` at every bin, the zero and Nyquist bins included (no end-bin
    exception, unlike :func:`sample_weights`): ``fourier.spectral_density`` of a
    unit spectrum.
    """
    grid = built.grid
    return spectral_density(np.ones(grid.n_omega, complex), grid.dt, kind="field")


def gates(built: Built, windows: np.ndarray) -> np.ndarray:
    """Return each window's bins, ``(n_windows, n_omega)``: ``lo <= omega < hi``."""
    omega = np.asarray(built.grid.omega)
    return (omega >= windows[:, :1]) & (omega < windows[:, 1:])


def members(built: Built, regions: np.ndarray) -> np.ndarray:
    """Return each region's columns, ``(n_regions, n_columns)``, half-open on both axes.

    On the tables' stored ``q`` (``q = 0.0 - k``, x fastest; a line's ``q_y`` is 0):
    ``x_lo <= q_x < x_hi and y_lo <= q_y < y_hi``.
    """
    q = np.asarray(_tables(built).q)
    return np.array(
        [
            (x_lo <= q[:, 0]) & (q[:, 0] < x_hi) & (y_lo <= q[:, 1]) & (q[:, 1] < y_hi)
            for x_lo, x_hi, y_lo, y_hi in regions
        ],
        dtype=bool,
    ).reshape(len(regions), len(q))


def monitor_power(state: np.ndarray, built: Built) -> np.ndarray:
    """Return the cycle-averaged equal-flux power ``P(t)``, ``(n_t,)``, without eps0 c.

    ``P(t) = (1/2) sum_c w_c sum_j |z_{j,c}(t)|^2`` with ``z`` the analytic signal on
    the ``n_t`` coarse samples: the stored one-sided spectrum doubled at every bin
    but the zero and Nyquist bins (weights 1, 2, ..., 2, 1), zero-padded to ``n_t``
    and inverted by ``numpy.fft.ifft`` (its ``1/n_t``). V^2/m^2 times ``w_c``. Its
    time sum is the energy over ``eps0 c dt``.
    """
    n_t = built.grid.n_t
    factor = np.full(state.shape[-1], 2.0)
    factor[0] = factor[-1] = 1.0
    analytic = np.fft.ifft(state * factor, n=n_t, axis=-1)
    column = np.asarray(_tables(built).column_weight, dtype=float)
    return 0.5 * np.einsum("c,cjt->t", column, np.abs(analytic) ** 2)


def recompute(built: Built, state: np.ndarray) -> dict[str, np.ndarray]:
    """Return the whole-plane statistics and ``analytic_flux`` of `state`, from scratch.

    The definitions, written here independently of the reference's collector, in
    one pass over the whole state: ``K = eps0 c / 2``; ``branches[j, b] = sum_c w_c
    |a[c, j, b]|^2``; energies ``K branches @ w_b`` (J, J/m or J/m^2); spectra ``K
    density branches`` (energy per rad/s); the windows of the request
    (``(n_windows, 2)``, window-major) and its regions (``(n_regions, n_omega)``);
    ``product_margin_share`` each branch's energy in the columns outside the product
    box over its energy (0 for an empty branch); ``absorbed_power`` per channel of
    ``solprop.spatial.ABSORBED_CHANNELS`` (energy per metre): ``K sum alpha_S w_c
    w_b |a|^2``, ``K sum_c alpha_T[c] w_c w_b |a|^2``, ``K 2 alpha_E`` times the
    sum on the in-band samples off ``M``, 0, 0; and ``analytic_flux``
    ``eps0 c max_t P(t)`` (:func:`monitor_power`), W, W/m or W/m^2.
    """
    tables = _tables(built)
    spec = built.run_request.observation.stats
    grid = built.grid
    column = np.asarray(tables.column_weight, dtype=float)
    weights = energy_weights(grid.n_omega, grid.dt, kind="field")
    magnitude = np.abs(state) ** 2
    branches = np.einsum("c,cjb->jb", column, magnitude)
    per_bin = K * density(built)
    beam = per_bin * branches.sum(axis=0)
    inside = members(built, np.asarray(spec.spectral_regions))
    regions = np.array(
        [per_bin * np.einsum("c,cjb->b", column[box], magnitude[box]) for box in inside]
    ).reshape(len(inside), grid.n_omega)
    windows = gates(built, np.asarray(spec.energy_windows)).astype(float)
    per_column = column[:, None] * (magnitude @ weights)
    box = np.asarray(tables.product_box, dtype=bool)
    total = per_column.sum(axis=0)
    capped = ~np.asarray(tables.admitted) & np.asarray(grid.active_mask)
    power = column[:, None] * magnitude.sum(axis=1)
    absorbed = np.array(
        [
            K * np.sum(power @ (np.asarray(tables.spectral_rate) * weights)),
            K * np.asarray(tables.transverse_rate) @ (power @ weights),
            K
            * 2.0
            * tables.evanescent_rate
            * np.sum(np.where(capped, power, 0.0) @ weights),
            0.0,
            0.0,
        ]
    )
    return {
        "energy": np.asarray(K * np.sum(branches @ weights)),
        "branch_energy": K * (branches @ weights),
        "energy_window": K * np.einsum("jb,kb,b->kj", branches, windows, weights),
        "beam_spectrum": beam,
        "spectral_flux": beam.copy(),
        "branch_spectrum": per_bin * branches,
        "region_spectrum": regions,
        "product_margin_share": np.divide(
            per_column[~box].sum(axis=0), total, out=np.zeros(2), where=total > 0.0
        ),
        "absorbed_power": absorbed,
        "analytic_flux": np.asarray(EPS0 * C * np.max(monitor_power(state, built))),
    }


# --- the bounds -----------------------------------------------------------------------


def _movement(state: np.ndarray, field_bound: float) -> np.ndarray:
    """Return how far ``|a|^2`` can move at each sample under the field bound.

    A state within ``|delta| <= e = field_bound P`` of `state` at every sample,
    ``P = max |a|`` over the whole state (the rows' peak-normalised metric), has
    ``||a + delta|^2 - |a|^2| <= e (2 |a| + e)`` there. V^2/m^2.
    """
    magnitude = np.abs(state)
    spread = field_bound * float(magnitude.max())
    return spread * (2.0 * magnitude + spread)


def _norms(state: np.ndarray, field_bound: float, built: Built) -> tuple[float, float]:
    """Return ``(||a||, ||d||)`` in the energy's norm ``||x||^2 = sum w_c w_b |x|^2``.

    ``||d|| = field_bound P sqrt(sum w_c w_b)`` over every sample of both branches:
    the largest norm of a perturbation within ``field_bound P`` at every sample.
    ``K ||a||^2`` is the state's energy.
    """
    weights = np.broadcast_to(sample_weights(built), state.shape)
    norm = math.sqrt(math.fsum((weights * np.abs(state) ** 2).ravel()))
    spread = field_bound * float(np.abs(state).max())
    return norm, spread * math.sqrt(math.fsum(weights.ravel()))


def _rounding(built: Built) -> float:
    """Return ``gamma`` of the samples a whole-plane sum runs over.

    ``n_columns 2 n_omega``: every sample of both branches. A sum of non-negative
    terms in any order is within this of its exact value, relative.
    """
    shape = built.problem.shape
    return gamma(int(np.prod(shape)))


def _whole_plane_bound(  # noqa: PLR0911 - one branch per statistic
    built: Built, name: str, state: np.ndarray, field_bound: float
) -> float:
    """Return the bound of one whole-plane statistic at one state, absolute.

    The per-sample form of :func:`_movement` weighted as the statistic weights
    ``|a|^2``, its largest element (the comparison is absolute over the elements),
    and the sum's rounding, ``gamma(n_columns 2 n_omega)`` times the statistic's
    scale: the energy for an energy, the beam spectrum's peak for a spectrum, 1 for
    a share, a channel's own sum for a power. The scale bounds every
    element of the statistic, so that a statistic that is zero on the row (a region
    that holds no column, a channel no rate reaches) still has a positive bound.
    """
    tables = _tables(built)
    spec = built.run_request.observation.stats
    grid = built.grid
    column = np.asarray(tables.column_weight, dtype=float)
    moved = _movement(state, field_bound)
    weighted = sample_weights(built) * moved  # (c, j, b): energy units over K
    values = recompute(built, state)
    energy = float(values["energy"])
    rounding = _rounding(built)
    per_bin = K * density(built)
    spectral_scale = float(np.max(values["beam_spectrum"]))
    if name == "energy":
        return K * math.fsum(weighted.ravel()) + rounding * energy
    if name == "branch_energy":
        return K * float(np.max(weighted.sum(axis=(0, 2)))) + rounding * energy
    if name == "energy_window":
        window = gates(built, np.asarray(spec.energy_windows))
        per_branch = np.einsum("cjb,kb->kj", weighted, window)
        return K * float(np.max(per_branch, initial=0.0)) + rounding * energy
    if name in {"beam_spectrum", "spectral_flux"}:
        spectrum = per_bin * np.einsum("c,cjb->b", column, moved)
        return float(np.max(spectrum)) + rounding * spectral_scale
    if name == "branch_spectrum":
        spectrum = per_bin * np.einsum("c,cjb->jb", column, moved)
        return float(np.max(spectrum)) + rounding * spectral_scale
    if name == "region_spectrum":
        inside = members(built, np.asarray(spec.spectral_regions))
        spectra = [
            per_bin * np.einsum("c,cjb->b", column[box], moved[box]) for box in inside
        ]
        return float(np.max(spectra, initial=0.0)) + rounding * spectral_scale
    if name == "product_margin_share":
        return _share_bound(built, state, weighted, rounding)
    if name == "absorbed_power":
        capped = ~np.asarray(tables.admitted) & np.asarray(grid.active_mask)
        per_sample = weighted.sum(axis=1)  # (c, b), both branches
        rates = (
            np.asarray(tables.spectral_rate)[None, :],
            np.asarray(tables.transverse_rate)[:, None],
            np.where(capped, 2.0 * tables.evanescent_rate, 0.0),
        )
        power = np.abs(state) ** 2 * sample_weights(built)
        power = power.sum(axis=1)  # (c, b): the channel's own sum, over K
        # Each channel's form plus the rounding of its own sum of non-negative terms,
        # gamma times that sum: the largest over the channels.
        bound = max(
            K * float(np.sum(rate * per_sample))
            + rounding * K * float(np.sum(rate * power))
            for rate in rates
        )
        if bound > 0.0:
            return bound
        # No rate reaches the state: the rates the tables hold, the evanescent cap's
        # whether or not a sample is capped, times the energy, so that the bound is
        # positive.
        largest = max(
            float(np.max(tables.spectral_rate)),
            float(np.max(tables.transverse_rate)),
            2.0 * float(tables.evanescent_rate),
        )
        return rounding * largest * energy
    raise AssertionError(f"{name} is not a whole-plane statistic")


def _share_bound(
    built: Built, state: np.ndarray, weighted: np.ndarray, rounding: float
) -> float:
    """Return ``product_margin_share``'s bound at one state, dimensionless.

    Per branch the share is ``s = N / D``: ``N`` the energy in the columns outside
    the product box, ``D`` the branch's energy (``eps0 c / 2`` cancels). With ``N``
    and ``D`` moved by at most ``eN`` and ``eD`` (:func:`_movement`'s form on their
    samples), ``N' / D' - s = (dN - s dD) / D'`` and ``D' >= D - eD``, so the share
    moves by at most ``(eN + s eD) / (D - eD)``. Rounding: ``N`` and ``D`` are sums
    of non-negative terms, each computed within ``gamma = gamma(n_columns 2
    n_omega)`` relative, and one division adds ``eps``, so the computed share is
    ``s (1 + t_N)(1 + d) / (1 + t_D)`` with ``|t| <= gamma``, ``|d| <= eps``: within
    ``(2 gamma + eps + O(gamma^2)) s <= 3 gamma s`` of ``s``, relative to the share,
    not absolute. That holds for ``N`` summed directly over the terms outside the
    box, as the reference does; ``N`` formed as ``D`` minus the terms inside would
    carry ``gamma D`` absolutely, which the relative term does not cover. Per branch
    ``(eN + s eD) / (D - eD) + 3 gamma s``, the larger branch's. A branch with no
    energy reads 0 on both sides and adds nothing; where every term is 0 (the plane
    wave, whose one column is in the box: its share is exactly 0, with nothing
    outside the box to move it), ``3 gamma`` keeps the bound positive.
    """
    tables = _tables(built)
    box = np.asarray(tables.product_box, dtype=bool)
    energy = sample_weights(built) * np.abs(state) ** 2
    worst = 0.0
    for branch in (0, 1):
        whole = float(np.sum(energy[:, branch]))
        if whole == 0.0:
            continue
        share = float(np.sum(energy[~box, branch])) / whole
        moved_out = float(np.sum(weighted[~box, branch]))
        moved_all = float(np.sum(weighted[:, branch]))
        assert moved_all < whole, "the field bound moves the branch's energy by itself"
        worst = max(
            worst,
            (moved_out + share * moved_all) / (whole - moved_all)
            + 3.0 * rounding * share,
        )
    return worst if worst > 0.0 else 3.0 * rounding


def monitor_bound(built: Built, field_bound: float) -> float:
    """Return how far any ``[0, 1]``-weighted time sum of ``P(t)`` can move.

    ``P(t) = (1/2) sum_{c, j} w_c |z_{j, c}(t)|^2`` (:func:`monitor_power`); a sum
    ``sum_t g_t P(t)`` with ``0 <= g_t <= 1``: the reading's total, guards and
    collar, the split sums (whose weights ``1 - exp(-alpha h)`` and
    ``exp(-alpha h / 2)`` lie in ``[0, 1]``), and, with one ``g_t = 1``, ``P`` at
    one sample and so its maximum.

    **Derivation.** The analytic signal's Parseval identity on the coarse samples
    (``numpy.fft.ifft``'s ``1/n_t``, the doubled interior bins): ``sum_t
    |z(t)|^2 = (1/n_t) sum_b f_b^2 |a_b|^2`` with ``f_b`` 1 at the zero and Nyquist
    bins and 2 between, and ``w_b = (dt / n_t) f_b^2``, so ``sum_{c, j, t} w_c
    |z|^2 = ||a||^2 / dt`` with ``||a||^2 = sum w_c w_b |a|^2``, and ``eps0 c dt
    sum_t P = (eps0 c / 2) ||a||^2``, the energy (asserted on every row). A state
    ``a + d`` moves ``sum_t g_t P`` by at most ``(1/2) sum_{c, j, t} w_c (2 |z|
    |dz| + |dz|^2)``, which by Cauchy-Schwarz over ``(c, j, t)`` is at most ``(2
    ||a|| ||d|| + ||d||^2) / (2 dt)``. ``||d|| <= field_bound P_a sqrt(sum w_c
    w_b)`` (:func:`_norms`, ``P_a = max |a|``), to which the transform's own
    rounding adds ``32 eps ceil(log2 n_t) ||a||`` (the crystal rows' budget per
    transform level; a transform's error is bounded in norm). A bound on a
    time-domain sum, not per sample: an error that moves a phase within one bin
    moves ``P(t)`` without moving any ``|a_b|^2``, so the per-sample spectral form
    (``crystal_rows.state_energy_bound``) divided by ``eps0 c dt`` is not one.

    The sums' own rounding adds ``gamma(2 n_columns + n_t + 1)`` times ``sum_t
    P``, which bounds every such sum (the ``+ 1`` covers a final product by ``eps0
    c``). The largest over every state the reference's march reads
    (:meth:`ReferenceStates.observed`: the launch, each step's finished state, each
    split's state before it), so that the bound holds at each. ``P``'s units:
    V^2/m^2 times the column weight.
    """
    states = reference_states(built)
    grid = built.grid
    n_columns = built.problem.shape[0]
    transform = 32 * EPS * math.ceil(math.log2(grid.n_t))
    rounding = gamma(2 * n_columns + grid.n_t + 1)
    worst = 0.0
    for state in states.observed():
        norm, spread = _norms(state, field_bound, built)
        spread += transform * norm
        form = (2.0 * norm * spread + spread**2) / (2.0 * grid.dt)
        total = norm**2 / (2.0 * grid.dt)
        worst = max(worst, form + rounding * total)
    return worst


def flux_bound(built: Built, field_bound: float) -> float:
    """Return how far ``analytic_flux = eps0 c max_t P(t)`` can move, absolute.

    **Derivation.** ``z_{c, j}(t) = (1/n_t) sum_b f_b a_{c, j, b} exp(i omega_b t)``
    (:func:`monitor_power`: ``f_b`` 1 at the zero and Nyquist bins, 2 between, the
    one-sided spectrum zero-padded to ``n_t``). A state ``a + d`` with ``|d| <= e =
    field_bound max |a|`` at every sample (the rows' peak metric) moves ``z`` at every
    time sample by ``|dz(t)| <= (1/n_t) sum_b f_b |d_b| <= r e``, ``r = sum_b f_b /
    n_t``, which is 1 when ``n_omega = n_t / 2 + 1`` and less with fewer bins. The
    transforms' own rounding moves ``z_{c, j}`` by at most ``tau ||z_{c, j}||`` in the
    2-norm over the time samples and so at any one sample, ``tau = 4 x 32 eps
    ceil(log2 n_t)``: the crystal rows' budget per transform level, as in
    :func:`monitor_bound`, for the reference's three levels of length ``n_t``
    (``analytic_field``'s ``irfft``, then ``analytic_signal``'s ``fft`` and
    ``ifft``) and the native design's one (the monitor's inverse transform). A
    native whose path took more levels would need them counted here. With ``e_z = r
    e + tau ||z_{c, j}||`` per ``(c, j)``,
    ``||z + dz|^2 - |z|^2| <= 2 |z| e_z + e_z^2``, so ``P(t)`` moves by at most
    ``(1/2) sum_c w_c sum_j (2 |z(t)| e_z + e_z^2)``; and ``|max_t P' - max_t P| <=
    max_t |P'(t) - P(t)|``. ``P(t)``'s own rounding, a sum of ``2 n_columns`` non-
    negative terms of a few products each and the final product by ``eps0 c``, adds
    ``gamma(2 n_columns + 6) P(t)``. The largest over the time samples and over every
    state the reference's march reads (:meth:`ReferenceStates.observed`), times
    ``eps0 c``.

    A bound per time sample, not on a time sum: unlike the spectral per-sample form
    (which :func:`monitor_bound` explains is no bound on ``P``), it bounds ``dz(t)``
    itself, so a phase moved within one bin is covered. Tighter than ``eps0 c``
    times :func:`monitor_bound`, the Cauchy-Schwarz form over the whole of ``(c, j,
    t)``, which it replaces for the flux; the readings and split sums keep that one.
    """
    states = reference_states(built)
    grid = built.grid
    n_t = grid.n_t
    column = np.asarray(_tables(built).column_weight, dtype=float)
    levels = 3 + 1  # the reference's analytic signal, the native design's monitor
    transform = levels * 32 * EPS * math.ceil(math.log2(n_t))
    rounding = gamma(2 * built.problem.shape[0] + 6)
    worst = 0.0
    for state in states.observed():
        factor = np.full(state.shape[-1], 2.0)
        factor[0] = factor[-1] = 1.0
        reach = math.fsum(factor) / n_t
        assert reach <= 1.0
        magnitude = np.abs(np.fft.ifft(state * factor, n=n_t, axis=-1))  # (c, j, t)
        spread = reach * field_bound * float(np.abs(state).max())
        level = transform * np.sqrt(np.sum(magnitude**2, axis=-1, keepdims=True))
        moved = spread + level
        form = 0.5 * np.einsum("c,cjt->t", column, moved * (2.0 * magnitude + moved))
        power = 0.5 * np.einsum("c,cjt->t", column, magnitude**2)
        worst = max(worst, float(np.max(form + rounding * power)))
    return EPS0 * C * worst


def account_bound(built: Built, field_bound: float) -> float:
    """Return ``absorbed_energy``'s bound over the row's schedule, absolute.

    Per channel the account is a trapezoid over the accepted steps of the in-stage
    absorber's power, ``sum_k dz_k (p(start_k) + p(end_k)) / 2`` (``start_1`` the
    launch, ``start_k`` the previous step's finished state, ``end_k`` the step's
    state before the mask and the split), and under the split the temporal channel
    adds ``sum_k E(before_k) - E(after_k)``. The power ``p(a) = K Q(a)`` is a
    positive-semidefinite form of operator norm at most the channel's largest rate
    ``r`` in the energy's norm (``||a||^2 = sum w_c w_b |a|^2``; ``r`` the node
    rate's or the fine temporal rate's peak, 1/m; asserted on every state of every
    account row): ``-eps0 c sum w_c w_b Re(a* T)`` with ``T`` carrying ``-rate / 2``,
    so ``eps0 c``, not ``eps0 c / 2``, before the half. A state within the field
    bound moves it by at most ``K r (2 ||a|| ||d|| + ||d||^2)`` (:func:`_norms`),
    and the term's own transform chain, ``crystal_rows.absorber_evaluation``
    (``tau``) in norm, adds ``K r tau (||a|| + ||d||)^2``. The split's removal is
    held to ``crystal_rows.split_removal_bound`` of the reference's split pairs. The
    larger channel's bound, and ``gamma(n_columns 2 n_omega + 4 n_steps)`` times the
    larger of the account's scale (the trapezoid's terms at ``r ||a||^2`` and the
    split's energies) and the launch's energy, which keeps the bound positive on a
    row with no absorber, where both sides read exactly 0. J, J/m or J/m^2.
    """
    states = reference_states(built)
    problem = built.problem
    rates = in_stage_rates(problem)
    tau = crystal_rows.absorber_evaluation(built)
    starts = (states.launch, *(step.finished for step in states.steps[:-1]))
    bounds = [0.0, 0.0]
    scale = 0.0
    for start, step in zip(starts, states.steps, strict=True):
        for channel, rate in enumerate(rates):
            for state in (start, step.before):
                norm, spread = _norms(state, field_bound, built)
                moved = (
                    K
                    * rate
                    * (2.0 * norm * spread + spread**2 + tau * (norm + spread) ** 2)
                )
                bounds[channel] += 0.5 * step.dz * moved
                scale += 0.5 * step.dz * K * rate * norm**2
    if states.splits:
        bounds[1] += crystal_rows.split_removal_bound(list(states.splits), built)
        scale += math.fsum(
            K * _norms(state, 0.0, built)[0] ** 2
            for pair in states.splits
            for state in pair
        )
    launch = K * _norms(states.launch, 0.0, built)[0] ** 2
    operations = int(np.prod(problem.shape)) + 4 * len(states.steps)
    return max(bounds) + gamma(operations) * max(scale, launch)


def in_stage_rates(problem: PropagationProblem) -> tuple[float, float]:
    """Return the largest in-stage power rate of each channel, 1/m.

    ``(node_collar, temporal)``, the order of ``absorbed_energy``: the node rate's
    peak (``transform.geometry.absorber_rate``), and the fine temporal rate's peak
    under the ``"nonlinear"`` scheme (0 under the split, whose removal is not a
    power); 0 for a channel that does not act in-stage.
    """
    geometry = problem.transform.geometry
    node = 0.0 if geometry is None else float(np.max(geometry.absorber_rate))
    responses = problem.responses
    fine = responses.temporal_absorber_fine
    temporal = (
        float(np.max(fine))
        if fine is not None and responses.absorber_scheme == "nonlinear"
        else 0.0
    )
    return node, temporal


def statistic_rule(built: Built, name: str, field_bound: float) -> Statistic:
    """Return a statistic's bound under a rung's field bound, compared absolutely.

    Every statistic absolutely (``absolute=True``): a spectrum has bins at zero and
    ``absorbed_energy`` has a zero channel on most rows. The bound is the largest
    over the states the reference's march reads (:func:`reference_states`: the
    launch and every accepted step's), so it holds at the launch, at the end of the
    steps and at every saved plane; the field bound is the rung's own, the load's at
    the ``launch`` rung, where the rounding term keeps the bound positive.

    - ``energy``, ``branch_energy``, ``energy_window``: ``K sum w_c w_b e (2 |a| +
      e)`` over the statistic's own samples (``e = field_bound max |a|``; a branch;
      a window's bins and a branch), the largest element, plus ``gamma(n_columns 2
      n_omega)`` times the energy: ``crystal_rows.state_energy_bound`` restricted to
      the samples, not twice the field bound times the energy (``kappa`` in
      ``2 field_bound kappa`` is 1.5 to 3 on these rows: measured, and asserted).
    - ``beam_spectrum``, ``spectral_flux``, ``branch_spectrum``,
      ``region_spectrum``: ``K (2 dt^2 / pi) sum w_c e (2 |a| + e)`` per bin (and
      branch, or region's columns), the largest over the bins: the ``Statistic``
      holds one number, so the bound is the per-bin maximum. Plus ``gamma`` times
      the beam spectrum's peak.
    - ``product_margin_share``: ``(eN + s eD) / (D - eD) + 3 gamma s`` per branch,
      the larger, and ``3 gamma`` where every term is 0 (:func:`_share_bound`).
    - ``absorbed_power``: each channel's rate times the energy form on its samples
      (spectral ``alpha_S`` per bin, transverse ``alpha_T`` per column, evanescent
      ``2 alpha_E`` on the in-band samples off ``M``) plus ``gamma`` times the
      channel's own sum ``K sum rate w_c w_b |a|^2`` (a sum of non-negative terms),
      the largest channel; where no rate reaches the state, ``gamma`` times the
      largest rate the tables hold times the energy, so that the bound is positive.
    - ``analytic_flux``: :func:`flux_bound`, ``eps0 c`` times the per-time-sample
      form of ``P``'s movement, the largest over the time samples: W, W/m or W/m^2.
    - ``absorbed_energy``: :func:`account_bound`.
    """
    states = reference_states(built)
    if name == "analytic_flux":
        bound = flux_bound(built, field_bound)
    elif name == "absorbed_energy":
        bound = account_bound(built, field_bound)
    else:
        observed = (states.launch, *(step.finished for step in states.steps))
        bound = max(
            _whole_plane_bound(built, name, state, field_bound) for state in observed
        )
    assert bound > 0.0, f"{name}: the bound is {bound}, not positive"
    return Statistic(bound, absolute=True)


# --- the driver's rows ----------------------------------------------------------------


@functools.cache
def _simulation(case: CrystalVariant):
    """Return ``make_crystal_simulation`` of `case`, built once."""
    return make_crystal_simulation(case)


def driver_built(case: CrystalVariant) -> Built:
    """Return the variant's run built through the driver.

    ``Simulation.from_crystal`` (``crystal_cases.make_crystal_simulation``, built once
    per variant): its translation, its request adapted to a run with the
    driver's own boundary monitor when the variant asks for one (the monitor the
    driver builds at a run under the check ``monitor_check`` names,
    ``Simulation._boundary_monitor``), its
    grid, the variant's node chunk (seven unless it states one), and the simulation
    itself, which the
    ``run`` and ``last_plane`` rungs run. A fresh ``Built`` each call: its readings
    start empty.
    """
    simulation = _simulation(case)
    request = simulation.run_request()
    if case.monitor:
        request = request.for_run(monitor=simulation._boundary_monitor())
    chunk = case.node_chunk or crystal_rows.NODE_CHUNK
    return Built(
        simulation.translate(),
        request,
        simulation.grid,
        options=None
        if case.kind == "plane_wave"
        else ExecutionOptions(node_chunk=chunk),
        simulation=simulation,
    )


RUNGS = ("launch", "steps")
"""The rungs every statistics row runs."""

DRIVER_RUNGS = ("launch", "steps", "run", "last_plane")
"""The rungs a row built through the driver runs."""

NATIVE_METADATA = {
    "synthesis_provider": "kokkos-fft",
    "projection_provider": "kokkos-fft",
    "rk_march": "native",
}
"""What the native backend's ``metadata()`` reports on a driver's row
(``Row.metadata``): on a grid with columns the crystal route's transverse transforms
are Kokkos-FFT plans, and native's Runge-Kutta march steps the run. The ladder reads
it for native alone (``parity_ladder.check`` of the reference against itself skips
it)."""


def case_of(row: Row) -> CrystalVariant:
    """Return the variant a statistics row builds, assembled or through the driver."""
    build = row.build
    assert isinstance(build, partial) and build.func in {
        crystal_rows.built,
        driver_built,
    }
    case = build.args[0]
    assert isinstance(case, CrystalVariant)
    return case


def cut(
    row: Row,
    *,
    stats: tuple[str, ...],
    monitor: bool | None = None,
    rungs: tuple[str, ...] = RUNGS,
) -> Row:
    """Return the row asking for `stats` alone, without its monitor if asked, on
    `rungs` alone.

    The row's variant with its request's statistics replaced by `stats` (``()``
    allowed) and, with ``monitor=False``, no monitor (``True`` asks for one, ``None``
    keeps the row's); the windows and regions are kept. Its build is the same
    function of the new variant, so it is cached under its own key: the problem
    object is the uncut row's (an assembled variant's request fields leave the
    problem as it is), and the uncut row's own build is untouched.

    `rungs` (default :data:`RUNGS`, ``launch`` and ``steps``) keeps those of the
    row's rungs, in the row's order, and their unguarded reasons: a driver row's
    ``run`` and ``last_plane`` go through the driver, which runs a backend only once
    it admits it, so a cut row runs on a backend that has the statistics, the
    monitor or the account alone; ask for :data:`DRIVER_RUNGS` to keep them. The id,
    the bounds, the switch-off and every other field are the row's.
    """
    case = case_of(row)
    build = row.build
    assert isinstance(build, partial)
    unknown = set(rungs) - set(row.rungs)
    assert not unknown, f"{row.id} has no rung {sorted(unknown)}"
    changed = dataclasses.replace(
        case, stats=tuple(stats), monitor=case.monitor if monitor is None else monitor
    )
    return dataclasses.replace(
        row,
        build=partial(build.func, changed, *build.args[1:]),
        rungs={rung: bound for rung, bound in row.rungs.items() if rung in rungs},
        unguarded={rung: why for rung, why in row.unguarded.items() if rung in rungs},
    )


# --- the rows -------------------------------------------------------------------------

LAUNCH_UNGUARDED = (
    "The launch's statistics are read before any step: no term has acted, so "
    "switching it off moves none of them. Kept as the comparison of every statistic "
    "on the loaded state; the steps rung carries the guard."
)
"""Why the ``launch`` rung is unguarded."""

DRIVER_UNGUARDED = (
    "The driver runs only a problem that is its own translation: the switched-off "
    "problem is refused before a step (chi(2) off: its laboratory tensor is not the "
    "tables'; an absorber off under the split: the driver's split monitor finds no "
    "split's reading). The steps rung carries the guard on the same problem."
)
"""Why a driver row's ``run`` and ``last_plane`` rungs are unguarded."""

BOUND_NOTE = (
    "Field rungs: the crystal rows' bound (crystal_rows.field_bound) at the row's own "
    "step count. Statistics: absolute, each from its rung's field bound "
    "(statistic_rule): the energy form K sum w_c w_b e (2|a| + e) on the statistic's "
    "samples (e = bound max|a|), the per-bin maximum for a spectrum, the ratio form "
    "for a share, rate times the form for a power, eps0 c times the per-time-sample "
    "form (1/2) sum_c w_c sum_j (2|z| e_z + e_z^2) for analytic_flux (|dz(t)| <= e "
    "plus the transform's rounding), the trapezoid of the power's form plus the "
    "split's removal bound for absorbed_energy; each plus gamma of its scale; the "
    "largest over the reference's states. One number per statistic: an element far "
    "below the statistic's largest (a weak window, a spectral bin far below the "
    "peak) is held only to the largest element's bound."
)

END_BINS = (
    "The zero and Nyquist bins hold exactly 0 at every state, so an end-bin energy "
    "weight or spectral density applied wrongly moves no statistic here (0 bounds): "
    "test_a_crystal_plan_is_lowered_on_its_own_route, "
    "CrystalStatistics.TheEnergyAppliesTheBinWeightsItIsGiven and "
    "CrystalStatistics.TheSpectralDensityIsAppliedAtEveryBin hold them."
)
"""What no statistics row can see of the end bins, and where it is held."""

FLUX_END_BIN = (
    "For the same reason a monitor power that doubles the last bin moves "
    "analytic_flux by 0 bounds: CrystalMonitor.TheEndBinsAreNotDoubled holds it."
)
"""The analytic flux's end bin, for rows that ask for the flux."""

MONITOR_UNREAD = (
    "The row's boundary monitor is not compared here: the steps rung marches without "
    "it, and the driver's runs, which bind it, keep none of its readings in their "
    "output. Split sums formed from the real signal's power, not the cycle "
    "average, move the split's band sums by 2.0e7 bounds on a direct call but what "
    "it takes and finds by only 22 and 11; "
    "test_the_monitor_record_is_the_reference_s_step_by_step, "
    "test_the_split_sums_are_the_host_s_from_the_monitor_power and "
    "CrystalMonitor.ThePowerIsTheCycleAverageNotTheRealSignal hold the monitor."
)
"""What a row with a monitor leaves to the monitor's own tests."""

OFF_MASK = (
    "An in-stage power summed over the samples off the mask moves the account by 0 "
    "bounds (the state is exactly 0 off the mask at every read): "
    "CrystalLedger.ThePowerIsSummedOnTheMaskOnly holds it."
)
"""What an in-stage account row cannot see, and where it is held."""

EVANESCENT = (
    "The evanescent channel of absorbed_power without its factor of 2 moves nothing "
    "here (the in-band samples off the mask hold exact zeros, the mask's): "
    "CrystalStatistics.TheEvanescentChannelCarriesTwiceTheRate holds it."
)
"""What the cutoff row cannot see of the evanescent channel."""


FINE_LAUNCH = (
    "The launch rung compares the launch's statistics against the field bound at no "
    "step (1.581e-13 relative), which counts one evaluation and no summation: native's "
    "energy, a sum over 1554 x 2 x 129 samples in another order than the reference's, "
    "differs from it by 2.409e-14 relative, 0.152 of that bound (a margin of 6.6). "
    "Every other launch statistic is under 1.1e-2 of it, the later field rungs under "
    "1e-4."
)
"""What the 37 x 42 plane's launch rung reads, measured."""


def split_account(cycle_averaged: str, mask_left_out: str) -> str:
    """Return the note on the split's two account faults, with the row's figures."""
    return (
        "Under the split, a removal formed from the cycle-averaged share instead of "
        f"the energy difference moves absorbed_energy by {cycle_averaged} bounds, and "
        f"the mask's removal after the split left out by {mask_left_out}: "
        "test_the_split_s_step_is_native_s_own_energy_difference and "
        "test_the_mask_s_removal_is_inside_the_temporal_channel hold them."
    )


def measured(statistic: str, field: str, guard: str) -> str:
    """Return the note's measured figures: the worst statistic, field rung, guard."""
    return (
        f"Measured on a CPU build of native: every statistic under {statistic} of its "
        f"bound, every field rung under {field}; switching the term off moves the "
        f"steps rung by more than {guard} bounds."
    )


def statistics_row(
    case: CrystalVariant,
    *,
    name: str,
    features: str,
    why: str,
    switch_off: Callable[[PropagationProblem], PropagationProblem],
    note: tuple[str, ...],
    driver: bool = False,
    medium: bool = False,
    premises: Callable[[Built], bool] | None = None,
) -> Row:
    """Return a statistics row: the field rungs at ``field_bound``, every statistic.

    `note` is what the row's own bound note adds to :data:`BOUND_NOTE`: the figures
    measured on it and the faults it cannot see, with the tests that hold them.
    `premises` replaces the crystal rows' predicate of the case's features
    (``crystal_rows.premises``, or ``absorber_premises`` with an absorber).
    """
    steps = len(case.step_lengths)
    counts = {"launch": 0, "steps": steps, "run": steps, "last_plane": steps}
    if premises is None:
        premises = (
            crystal_rows.absorber_premises(case)
            if case.absorbing
            else crystal_rows.premises(case)
        )
    return Row(
        id=f"crystal {name}",
        why=why,
        axes={
            "route": f"crystal {case.kind}",
            "stepper": "rk",
            "response": "none" if case.cutoff else "chi2+kerr" if case.chi3 else "chi2",
            "features": features,
        },
        build=partial(driver_built if driver else crystal_rows.built, case),
        rungs={
            rung: partial(crystal_rows.field_bound, counts[rung])
            for rung in (DRIVER_RUNGS if driver else RUNGS)
        },
        switch_off=switch_off,
        bound_note=" ".join((BOUND_NOTE, *note)),
        expect={"": premises},
        unguarded={"launch": LAUNCH_UNGUARDED}
        | ({"run": DRIVER_UNGUARDED, "last_plane": DRIVER_UNGUARDED} if driver else {}),
        metadata=NATIVE_METADATA if driver else {},
        metric="peak",
        medium=medium,
        every_statistic=statistic_rule,
    )


def _asked(case: CrystalVariant, stats: tuple[str, ...], **changes) -> CrystalVariant:
    """Return the variant asking for `stats`, with the windows and regions."""
    return dataclasses.replace(
        case, stats=stats, windows=WINDOWS, regions=REGIONS, **changes
    )


LEDGER = ("energy", "absorbed_energy")
"""The statistics of the account's rows that carry nothing else."""

FINE_CHUNK = 11
"""The node chunk of the 37 x 42 plane: its 1554 columns leave a remainder of 3 (the
other rows' chunk of seven divides them)."""


def fine_cartesian() -> CrystalVariant:
    """Return the 37 x 42 plane's variant: both terms, two steps.

    On ``FINE_CARTESIAN``, two beams of ``FINE_CARTESIAN_WAIST`` displaced by
    ``FINE_CARTESIAN_DISPLACEMENTS`` and tilted by ``FINE_CARTESIAN_TILTS`` (no
    common ``tilt``), in chunks of :data:`FINE_CHUNK`. The branches are in phase, as
    the launch the plane was chosen on: the other rows' phases (0.3 and -1.1 rad)
    move the on-axis intensity from 0.760 to 0.725 of the peak (measured).
    """
    return dataclasses.replace(
        crystal_rows.variant("cartesian", "chi2+kerr"),
        phases=(0.0, 0.0),
        tilt=(0.0, 0.0),
        fine_cartesian=True,
        waist=FINE_CARTESIAN_WAIST,
        displacements=FINE_CARTESIAN_DISPLACEMENTS,
        tilts=FINE_CARTESIAN_TILTS,
        steps=2,
        node_chunk=FINE_CHUNK,
    )


def fine_cartesian_premises(case: CrystalVariant) -> Callable[[Built], bool]:
    """Return the predicate that the 37 x 42 plane's built row has its claimed features.

    ``crystal_rows.premises``'s claims with the case's own chunk and its beams' own
    tilts, but the branches in phase (:func:`fine_cartesian`): the oversampling, a
    generic chi(2) tensor and the Kerr term, no ``Re D``, a node chunk that leaves a
    remainder; and the plane's own: ``n_x`` odd and ``n_x n_y`` not a power of two,
    each beam displaced and tilted, the two apart in both, and the built launch's
    beams where the case puts them (:func:`fine_cartesian_beams`): each branch's
    power-weighted mean stored ``q`` within 5 % of its ``-tilt`` on each axis (the
    tables store ``q = -k``; measured 1.1 % inside on the fast branch) and its fluence
    centroid at the nodes within a hundredth of a spacing of its displacement
    (measured 1e-9 um).
    """

    def holds(row: Built) -> bool:
        problem = row.problem
        tables = crystal_tables_of(problem.route)
        n_x, n_y = crystal_rows.transverse_shape(problem)
        columns = n_x * n_y
        chunk = None if row.options is None else row.options.node_chunk
        displacements, tilts = case.displacements, case.tilts
        return bool(
            tables is not None
            and displacements is not None
            and tilts is not None
            and row.grid.n_to == case.oversampling * row.grid.n_t
            and crystal_rows.generic_tensor(tables.d_lab)
            and tables.chi3 != 0.0
            and not np.any(np.real(np.asarray(problem.linear.phi_constant)))
            and chunk is not None
            and columns % int(chunk) != 0
            and n_x % 2 == 1
            and columns & (columns - 1) != 0
            and all(any(one) for one in (*displacements, *tilts))
            and displacements[0] != displacements[1]
            and tilts[0] != tilts[1]
            and not fine_cartesian_departures(row, case)
        )

    holds.__name__ = "the plane's premises hold"
    return holds


def fine_cartesian_beams(
    built: Built,
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Return each branch's beam on the built 37 x 42 launch: ``(q, centroid)``.

    ``q`` (rad/m) is the branch's power-weighted mean stored ``q``, ``(q_x, q_y)``,
    over the columns, the power summed over the bins; the tables store ``q = -k``,
    so a beam tilted to ``k`` has ``q`` near ``-k``. ``centroid`` (m) is the centroid
    ``(x, y)`` of ``sum_b |a_j|^2`` at the nodes, the columns taken to the nodes by
    numpy's inverse transform over both axes, ``x`` fastest, the first node at
    ``(x[0], y[0])`` (the route's synthesis).
    """
    tables = crystal_tables_of(built.problem.route)
    assert tables is not None
    q = np.asarray(tables.q)
    launch = np.asarray(built.problem.initial.field0)
    x, y = np.asarray(FINE_CARTESIAN.x), np.asarray(FINE_CARTESIAN.y)
    beams = []
    for branch in (0, 1):
        amplitudes = launch[:, branch]
        power = np.sum(np.abs(amplitudes) ** 2, axis=-1)
        centre = (power[:, None] * q).sum(axis=0) / power.sum()
        nodes = np.fft.ifft2(amplitudes.reshape(y.size, x.size, -1), axes=(0, 1))
        fluence = np.sum(np.abs(nodes) ** 2, axis=-1)
        centroid = np.array(
            [
                (fluence * x[None, :]).sum() / fluence.sum(),
                (fluence * y[:, None]).sum() / fluence.sum(),
            ]
        )
        beams.append((centre, centroid))
    return beams[0], beams[1]


def fine_cartesian_departures(built: Built, case: CrystalVariant) -> list[str]:
    """Return how the built 37 x 42 launch's beams depart from the case's, by name.

    Empty when each branch's mean ``q`` is within 5 % of ``-tilt`` on each axis and
    its centroid within a hundredth of a spacing of its displacement
    (:func:`fine_cartesian_beams`).
    """
    assert case.tilts is not None and case.displacements is not None
    x, y = np.asarray(FINE_CARTESIAN.x), np.asarray(FINE_CARTESIAN.y)
    spacing = np.array([x[1] - x[0], y[1] - y[0]])
    departures = []
    beams = fine_cartesian_beams(built)
    for branch, (centre, centroid) in enumerate(beams):
        tilt = -np.asarray(case.tilts[branch])
        if np.any(np.abs(centre - tilt) > 0.05 * np.abs(tilt)):
            departures.append(f"branch {branch} mean q {centre} is not near {tilt}")
        shift = np.asarray(case.displacements[branch])
        if np.any(np.abs(centroid - shift) > 0.01 * spacing):
            departures.append(f"branch {branch} centroid {centroid} is not {shift}")
    return departures


@functools.cache
def statistics_rows() -> tuple[Row, ...]:
    """Return every statistics row; never part of ``crystal_rows.rows()``.

    The rows marked "driver" in their features are built through
    ``Simulation.from_crystal`` (:func:`driver_built`) and also run the ``run`` and
    ``last_plane`` rungs. No row has a non-uniform column weight: the crystal route
    refuses one (module docstring), so a column weight left out on the plane wave and
    a column layout read wrongly under a uniform weight are not visible on these
    rows and are left to a test on a supplied state.
    """
    line = crystal_rows.variant("line", "chi2+kerr")
    temporal_line = crystal_rows.temporal_variant
    collar = crystal_rows.collar_variant
    quadratic, absorbers = crystal_rows.without_quadratic, crystal_rows.without_absorber
    return (
        statistics_row(
            _asked(line, COMPARED_STATISTICS),
            name="line statistics",
            note=(
                measured("5e-4", "5e-3", "1.5e10"),
                END_BINS,
                FLUX_END_BIN,
            ),
            features="chi(2) and Kerr, tilted beam, phased branches, node chunk 7",
            why="On the crystal line every whole-plane statistic, analytic_flux and "
            "the account are the reference's.",
            switch_off=quadratic,
        ),
        statistics_row(
            _asked(
                dataclasses.replace(line, fine_line=True),
                COMPARED_STATISTICS,
                monitor=True,
            ),
            name="line driver statistics",
            note=(
                measured("5e-4", "1e-2", "1.4e10"),
                END_BINS,
                FLUX_END_BIN,
                MONITOR_UNREAD,
            ),
            features="driver, chi(2) and Kerr, tilted beam, 64 columns in chunks of 7",
            why="On the crystal line every statistic is the reference's through the "
            "driver, its monitor, its run and its stored last plane.",
            switch_off=quadratic,
            driver=True,
        ),
        statistics_row(
            _asked(fine_cartesian(), COMPARED_STATISTICS),
            name="cartesian 37x42 driver statistics",
            note=(
                measured("5e-4", "0.2", "4.1e10"),
                FINE_LAUNCH,
                END_BINS,
                FLUX_END_BIN,
            ),
            features="driver, chi(2) and Kerr, two displaced beams tilted apart, "
            "37 x 42 columns in chunks of 11, two steps",
            why="On a crystal plane of two transverse axes, sampled finely enough "
            "for the driver's launch, every statistic is the reference's through "
            "the driver, its run and its stored last plane.",
            switch_off=quadratic,
            driver=True,
            medium=True,
            premises=fine_cartesian_premises(fine_cartesian()),
        ),
        statistics_row(
            _asked(crystal_rows.variant("cartesian", "chi2+kerr"), COMPARED_STATISTICS),
            name="cartesian 9x12 statistics",
            note=(
                measured("1e-4", "5e-3", "4.9e9"),
                END_BINS,
                FLUX_END_BIN,
            ),
            features="n_x != n_y, tilted beam on both axes",
            why="On the crystal 9 x 12 plane every statistic is the reference's, the "
            "regions read on both axes.",
            switch_off=quadratic,
            medium=True,
        ),
        statistics_row(
            _asked(
                crystal_rows.variant("plane_wave", "chi2+kerr", oversampling=4),
                COMPARED_STATISTICS,
            ),
            name="plane wave statistics n_to/n_t 4",
            note=(
                measured("2e-3", "1e-2", "2.6e10"),
                END_BINS,
                FLUX_END_BIN,
            ),
            features="n_to/n_t = 4, one column of weight 1",
            why="On the crystal plane wave with n_to/n_t = 4 every statistic's "
            "weights take dt / n_t, not dt / n_to.",
            switch_off=quadratic,
        ),
        statistics_row(
            _asked(
                crystal_rows.variant("line", "chi2", loss=crystal_rows.LOSS),
                COMPARED_STATISTICS,
            ),
            name="line Re D statistics",
            note=(
                measured("5e-4", "5e-3", "1.4e10"),
                END_BINS,
                FLUX_END_BIN,
            ),
            features="spectral power rate in D",
            why="On the crystal line the spectral channel of absorbed_power is the "
            "reference's.",
            switch_off=quadratic,
        ),
        statistics_row(
            _asked(collar("line"), COMPARED_STATISTICS),
            name="line collar statistics",
            note=(
                measured("5e-4", "5e-3", "6.7e7"),
                END_BINS,
                FLUX_END_BIN,
                OFF_MASK,
            ),
            features="node collar, transverse ramp",
            why="On the crystal line the transverse channel of absorbed_power and the "
            "node collar's account are the reference's.",
            switch_off=absorbers,
        ),
        statistics_row(
            _asked(collar("cartesian"), COMPARED_STATISTICS),
            name="cartesian 20x22 collar statistics",
            note=(
                measured("2e-4", "1e-2", "8.1e7"),
                END_BINS,
                FLUX_END_BIN,
                OFF_MASK,
            ),
            features="node collar on two axes, n_x != n_y",
            why="On the crystal 20 x 22 plane the transverse ramp on both axes and the "
            "node collar's account are the reference's.",
            switch_off=absorbers,
            medium=True,
        ),
        statistics_row(
            _asked(temporal_line("line"), COMPARED_STATISTICS),
            name="line temporal in-stage statistics",
            note=(
                measured("5e-4", "5e-3", "2.7e9"),
                END_BINS,
                FLUX_END_BIN,
                OFF_MASK,
            ),
            features="temporal absorber in-stage",
            why="On the crystal line the in-stage temporal account is the reference's.",
            switch_off=absorbers,
        ),
        statistics_row(
            _asked(temporal_line("line", schedule=NONUNIFORM_STEPS), LEDGER),
            name="line temporal in-stage non-uniform statistics",
            note=(
                measured("5e-4", "5e-3", "2.7e9"),
                END_BINS,
                OFF_MASK,
            ),
            features="temporal absorber in-stage, non-uniform schedule",
            why="On the crystal line each step of the in-stage temporal account takes "
            "its own length.",
            switch_off=absorbers,
        ),
        statistics_row(
            _asked(collar("line", schedule=NONUNIFORM_STEPS), LEDGER),
            name="line collar non-uniform statistics",
            note=(
                measured("5e-4", "5e-3", "6.7e7"),
                END_BINS,
                OFF_MASK,
            ),
            features="node collar, non-uniform schedule",
            why="On the crystal line each step of the node collar's account takes its "
            "own length.",
            switch_off=absorbers,
        ),
        statistics_row(
            _asked(
                temporal_line("line", scheme="split_step", fine_line=True),
                COMPARED_STATISTICS,
                monitor=True,
            ),
            name="line temporal split statistics",
            note=(
                measured("2e-4", "1e-2", "4.0e9"),
                END_BINS,
                FLUX_END_BIN,
                MONITOR_UNREAD,
                split_account("46", "0.09"),
            ),
            features="driver, temporal absorber split, 64 columns in chunks of 7",
            why="On the crystal line the account under the split and every statistic "
            "are the reference's, through the driver and its split monitor.",
            switch_off=absorbers,
            driver=True,
        ),
        statistics_row(
            _asked(
                temporal_line("cartesian", scheme="split_step"),
                COMPARED_STATISTICS,
                monitor=True,
            ),
            name="cartesian 9x12 temporal split statistics",
            note=(
                measured("2e-4", "5e-3", "3.6e9"),
                END_BINS,
                FLUX_END_BIN,
                MONITOR_UNREAD,
                split_account("30", "0.07"),
            ),
            features="temporal absorber split, monitor, n_x != n_y",
            why="On the crystal 9 x 12 plane the account under the split and every "
            "statistic are the reference's, with a split monitor.",
            switch_off=absorbers,
            medium=True,
        ),
        statistics_row(
            _asked(
                collar(
                    "line",
                    absorber="temporal",
                    delay=TEMPORAL_DELAY,
                    scheme="split_step",
                ),
                COMPARED_STATISTICS,
                monitor=True,
            ),
            name="line collar + temporal split statistics",
            note=(
                measured("5e-4", "5e-3", "2.3e9"),
                END_BINS,
                FLUX_END_BIN,
                MONITOR_UNREAD,
                OFF_MASK,
                split_account("51", "0.06"),
            ),
            features="node collar in-stage and temporal absorber split, monitor",
            why="On the crystal line the node collar's account reads its end power "
            "before the split and its start power after it, as the reference's does.",
            switch_off=absorbers,
        ),
        statistics_row(
            _asked(collar("line", absorber="temporal", delay=TEMPORAL_DELAY), LEDGER),
            name="line collar + temporal in-stage statistics",
            note=(
                measured("5e-4", "5e-3", "2.5e9"),
                END_BINS,
                OFF_MASK,
            ),
            features="node collar and temporal absorber, both in-stage",
            why="On the crystal line each in-stage channel of the account reads its "
            "own absorber's term, not the two summed, as the reference's does.",
            switch_off=absorbers,
        ),
        statistics_row(
            _asked(
                collar(
                    "cartesian",
                    absorber="temporal",
                    delay=TEMPORAL_DELAY,
                    scheme="split_step",
                ),
                LEDGER,
            ),
            name="cartesian collar + temporal split statistics",
            note=(
                measured("2e-4", "1e-2", "1.8e9"),
                END_BINS,
                OFF_MASK,
                split_account("28", "0.03"),
            ),
            features="node collar in-stage and temporal absorber split, two axes",
            why="On the crystal 20 x 22 plane the node collar's account reads its "
            "powers on either side of the split, as the reference's does.",
            switch_off=absorbers,
            medium=True,
        ),
        statistics_row(
            _asked(
                crystal_rows.cutoff_variant(
                    "line", absorber="temporal", scheme="split_step"
                ),
                ("energy", "absorbed_power", "absorbed_energy"),
            ),
            name="cutoff line temporal split statistics",
            note=(
                measured("1e-4", "2e-4", "3.6e8"),
                END_BINS,
                EVANESCENT,
                split_account("915", "944"),
            ),
            features="in-band samples off the mask, temporal absorber split",
            why="On the crystal cutoff line the evanescent channel reads nothing and "
            "the mask after the split is in the account, as the reference's.",
            switch_off=absorbers,
        ),
        statistics_row(
            dataclasses.replace(
                crystal_rows.cutoff_variant(
                    "line", absorber="temporal", scheme="split_step", monitor=True
                ),
                cutoff_launch="pulse",
                stats=("energy",),
            ),
            name="cutoff line temporal split many buckets statistics",
            note=(
                measured("5e-4", "1e-2", "1.5e6"),
                END_BINS,
                MONITOR_UNREAD,
            ),
            features="in-band samples off the mask, a broad pulse in 19 walk-off "
            "buckets, temporal absorber split, monitor",
            why="On the crystal cutoff line a state across many walk-off buckets is "
            "split under its monitor as the reference's; its account is 1e2 bounds, "
            "too little to carry, so it asks for the energy alone.",
            switch_off=absorbers,
        ),
    )
