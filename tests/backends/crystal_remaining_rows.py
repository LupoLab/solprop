# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The crystal route's remaining statistics rows: time domain, real space, mask.

Rows of the case catalogue (``tests/parity_ladder.py``) that compare, native against
``numpy_ref``, the time-domain statistics (:data:`TIME_DOMAIN`), the on-axis and node
statistics of real space (:data:`ON_AXIS`, :data:`NODES`) and the mask diagnostic
(:data:`MASK`), each with the bound :func:`remaining_rule` derives from its rung's
field bound before any run. They derive from the rows of
``backends.crystal_statistics_rows``, keep their field rungs and their switch-off, and
are never part of ``statistics_rows()`` or ``crystal_rows.rows()``.

**The written-out formulas.** :func:`time_domain`, :func:`real_space` and
:func:`mask_sums` recompute each statistic from the tables, the state and the grid,
independently of the reference's collector: the magnetic field map from ``F_E``,
``q``, ``Im D``, ``beta1`` and ``omega`` (:func:`magnetic_map`), the analytic signal as
one backward DFT (:func:`analytic`), the node synthesis as ``numpy.fft.ifft2``. The
mask's (:func:`mask_sums`) is independent of the pass for the class split and the
weights only: it takes the pass's own synthesis, windowed node polarisation and
transverse transform (``_synthesise``, ``_node_polarisation``, ``_to_columns``). Each
takes keyword switches that change one line, which the fault table of
``backends.crystal_statistics_faults`` plants; without a switch each equals the
reference to rounding (``test_crystal_remaining_reference.py``).

**The rules** (:func:`remaining_rule`): every statistic absolutely, the largest over
the states the reference's march reads (the launch alone under the launch rung's
field bound), each form derived in its function's docstring; ``mask_shares`` with one
bound per ratio.

**The off-mask row** (:func:`off_mask_built`) is the existing off-mask line problem
(``crystal_cases.make_crystal_problem("line", off_mask=True)``) launched from a white
state on the mask (:func:`off_mask_state`): no driver builds it, so it is compared at
the backend's own level, on the ``launch`` and ``steps`` rungs.
"""

import dataclasses
import functools
import math
from collections.abc import Callable
from functools import partial
from typing import Any, NamedTuple

import numpy as np

from backends import crystal_rows
from backends import crystal_statistics_rows as rows
from backends.crystal_cases import CUTOFF_LAUNCH_ENERGY, GRID, make_crystal_problem
from bounds import EPS, gamma
from parity_ladder import Built, Row, Statistic
from solprop.backends.numpy_ref.crystal_pass import CrystalPass
from solprop.backends.session import ExecutionOptions
from solprop.constants import EPS0, C
from solprop.fourier import energy_weights
from solprop.spatial import cartesian_fluence_widths
from solprop.stats import StatsSpec
from solprop.translate.routes import crystal_tables_of

TIME_DOMAIN = ("peak_power", "peak_power_window", "peak_power_total")
"""The time-domain statistics: peaks over time of the column-summed Poynting flux."""

ON_AXIS = ("on_axis_intensity", "on_axis_spectrum")
"""The statistics of the on-axis interpolant: its intensity peak and its spectrum."""

NODES = ("peak_intensity", "fwhm_r", "beam_radius")
"""The statistics of the node synthesis: the intensity's peak and the fluence widths."""

MASK = ("mask_shares",)
"""The mask diagnostic."""

REMAINING = (*TIME_DOMAIN, *ON_AXIS, *NODES, *MASK)
"""Every remaining statistic, in catalogue order of their families."""

WIDTHS = ("fwhm_r", "beam_radius")
"""The widths: refused on the plane wave, which has no transverse axis."""

K = rows.K
Z0 = 1.0 / (EPS0 * C)
"""The vacuum impedance, V/A: the closure ``Z0 (H_y, -H_x)`` of the real-space pairs."""

NO_TIES = 1e-3
"""How far below a peak the next-highest time sample lies, relative, after the steps
on every row but one branch of the split line (measured: 2.9e-3 to 3.9e-2; that
branch 5.1e-4). At the launch the smooth launched pulse holds its peak between two
samples 9.8e-4 to 9.9e-4 apart (1.2e-3 on the plane wave): every row's premise there
is the weaker one that the gap is more than 1000 bounds of the peak."""


# --- the written-out formulas ---------------------------------------------------------


def tables_of(built: Built) -> Any:
    """Return the row's crystal tables."""
    tables = crystal_tables_of(built.problem.route)
    assert tables is not None, "a remaining statistics row is on the crystal route"
    return tables


def chunk_of(built: Built) -> int:
    """Return the row's node chunk."""
    if built.options is None or built.options.node_chunk is None:
        return crystal_rows.NODE_CHUNK
    return int(built.options.node_chunk)


def doubling(n_omega: int, *, fine: bool = False) -> np.ndarray:
    """Return the one-sided spectrum's factors ``f_b``: 1, 2, ..., 2, 1.

    With `fine`, the factors the fine grid's real inverse transform gives the coarse
    bins: the coarse last bin is not the fine grid's Nyquist bin, so it is doubled
    too (1, 2, ..., 2).
    """
    factor = np.full(n_omega, 2.0)
    factor[0] = 1.0
    if not fine:
        factor[-1] = 1.0
    return factor


def analytic(
    grid: Any,
    spectrum: np.ndarray,
    *,
    factors: np.ndarray | None = None,
    count: int | None = None,
    forward: bool = False,
) -> np.ndarray:
    """Return the analytic signal on the ``n_t`` coarse samples, last axis.

    ``z(t_n) = (1/n_t) sum_b f_b X_b exp(+2 pi i b n / n_t)``: the one-sided spectrum
    doubled (:func:`doubling`), zero-padded to ``n_t`` and inverted by
    ``numpy.fft.ifft``. The switches (the fault table's): `factors` replaces ``f_b``,
    `count` the ``n_t`` of the pack's ``1/n_t``, `forward` takes the forward transform
    (``z(-t)``).
    """
    n_t = grid.n_t
    factor = doubling(spectrum.shape[-1]) if factors is None else factors
    if forward:
        return np.fft.fft(spectrum * factor, n=n_t, axis=-1) / (count or n_t)
    return np.fft.ifft(spectrum * factor, n=n_t, axis=-1) * (n_t / (count or n_t))


def magnetic_map(
    built: Built,
    *,
    frame: bool = True,
    q_sign: float = 1.0,
    magnitude: bool = False,
) -> np.ndarray:
    """Return ``F_H``, ``(n_columns, 3, 2, n_omega)``, S, written out.

    ``h = k x e / (omega mu0)`` with ``k = (q_x, q_y, k_z)``, ``k_z = -Im D + beta1
    omega`` on the mask and 0 off it, ``q`` the tables' stored ``q`` (``0.0 - k``),
    ``1/(omega mu0) = eps0 c^2 / omega`` where a sample carries ``F_E`` and 0
    elsewhere. With `magnitude`, each component's two products taken in absolute value
    and added (``|k_y e_z| + |k_z e_y|``, ...): what bounds ``F_H``'s rounding. The
    switches (the fault table's): `frame` False drops ``beta1 omega``, `q_sign` -1
    negates ``q``.
    """
    tables = tables_of(built)
    omega = np.asarray(built.grid.omega)
    operator = np.asarray(built.problem.linear.phi_constant)
    electric = np.asarray(tables.field_map)
    admitted = np.asarray(tables.admitted)[:, None, :]
    k_z = -np.imag(operator) + (tables.beta1 * omega if frame else 0.0)
    k_z = np.where(admitted, k_z, 0.0)
    carries = np.any(electric != 0.0, axis=(1, 2))
    safe = np.where(carries, omega[None, :], 1.0)
    scale = np.where(carries, EPS0 * C**2 / safe, 0.0)[:, None, :]
    q = q_sign * np.asarray(tables.q)
    k_x, k_y = q[:, 0][:, None, None], q[:, 1][:, None, None]
    e_x, e_y, e_z = electric[:, 0], electric[:, 1], electric[:, 2]
    if magnitude:
        a = np.abs
        return np.stack(
            [
                (a(k_y * e_z) + a(k_z * e_y)) * scale,
                (a(k_z * e_x) + a(k_x * e_z)) * scale,
                (a(k_x * e_y) + a(k_y * e_x)) * scale,
            ],
            axis=1,
        )
    return np.stack(
        [
            (k_y * e_z - k_z * e_y) * scale,
            (k_z * e_x - k_x * e_z) * scale,
            (k_x * e_y - k_y * e_x) * scale,
        ],
        axis=1,
    )


def gates(built: Built) -> np.ndarray:
    """Return each window's bins, ``(n_windows, n_omega)``: ``lo <= omega < hi``."""
    windows = np.asarray(built.run_request.observation.stats.energy_windows)
    return rows.gates(built, windows.reshape(-1, 2))


def _product(electric: np.ndarray, magnetic: np.ndarray, kind: str) -> np.ndarray:
    """``Re(e h*)``, or the fault table's ``2 Re e Re h`` and ``Re(e h)``."""
    if kind == "real":
        return 2.0 * np.real(electric) * np.real(magnetic)
    if kind == "unconjugated":
        return np.real(electric * magnetic)
    return np.real(electric * np.conj(magnetic))


def time_domain(
    built: Built,
    state: np.ndarray,
    *,
    magnetic: np.ndarray | None = None,
    weights: np.ndarray | None = None,
    signal: Callable[[np.ndarray], np.ndarray] | None = None,
    product: str = "conjugated",
    second: float = -0.5,
    gate: np.ndarray | None = None,
    total: str = "summed",
) -> dict[str, np.ndarray]:
    """Return ``peak_power``, ``peak_power_window`` and ``peak_power_total``.

    ``S_j(t) = (1/2) sum_c w_c Re(E_x,j H_y,j* - E_y,j H_x,j*)``, ``E = F_E a``, ``H =
    F_H a`` per branch ``j``, the analytic signals on the ``n_t`` coarse samples, the
    column weights ``w_c`` (W, W/m or W/m^2 by kind; no ``K``: ``H`` carries
    ``1/mu0``). ``peak_power`` is ``max_t S_j`` per branch, ``peak_power_window`` the
    same of the light in each window, window-major ``(n_windows, 2)``, and
    ``peak_power_total`` ``max_t`` of the flux of the branch-summed field, the cross
    terms included. Also ``"_total"``, ``"_branches"``: the time rows the peaks read.

    The switches (the fault table's): `magnetic` replaces ``F_H``; `weights` the column
    weights; `signal` the analytic signal; `product` ``"real"`` or ``"unconjugated"``;
    `second` the second pair's factor (``+1/2`` adds ``E_y H_x``); `gate` the windows'
    bins; `total` ``"branches"`` (``max_t (S_0 + S_1)``) or ``"columns"`` (``max_t``
    per column, then the column sum).
    """
    tables = tables_of(built)
    grid = built.grid
    column = np.asarray(tables.column_weight, float) if weights is None else weights
    electric = np.asarray(tables.field_map)
    fh = magnetic_map(built) if magnetic is None else magnetic
    signal = (lambda spectrum: analytic(grid, spectrum)) if signal is None else signal
    bins = gates(built) if gate is None else gate

    def flux(amplitudes: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        branches = np.zeros((2, grid.n_t))
        summed = np.zeros(grid.n_t)
        per_column = np.zeros((len(amplitudes), grid.n_t))
        for e_row, h_row, half in ((0, 1, 0.5), (1, 0, second)):
            fields, closures = [], []
            for branch in (0, 1):
                e_t = signal(electric[:, e_row, branch] * amplitudes[:, branch])
                h_t = signal(fh[:, h_row, branch] * amplitudes[:, branch])
                branches[branch] += half * (column @ _product(e_t, h_t, product))
                fields.append(e_t)
                closures.append(h_t)
            both = _product(fields[0] + fields[1], closures[0] + closures[1], product)
            summed += half * (column @ both)
            per_column += half * column[:, None] * both
        return branches, summed, per_column

    branches, summed, per_column = flux(state)
    windowed = np.zeros((len(bins), 2))
    for row, inside in enumerate(bins):
        windowed[row] = np.max(flux(np.where(inside, state, 0.0))[0], axis=-1)
    if total == "branches":
        peak = float(np.max(branches[0] + branches[1]))
    elif total == "columns":
        peak = float(np.sum(np.max(per_column, axis=-1)))
    else:
        peak = float(np.max(summed))
    return {
        "peak_power": np.max(branches, axis=-1),
        "peak_power_window": windowed,
        "peak_power_total": np.asarray(peak),
        "_total": summed,
        "_branches": branches,
    }


class Pairs(NamedTuple):
    """The real-space pairs at the columns, ``(n_columns, 2, n_omega)`` each."""

    field: np.ndarray
    """``(E_x, E_y) = F_E a`` summed over the branches, V/m."""
    closure: np.ndarray
    """``Z0 (H_y, -H_x)``, ``H = F_H a``, V/m."""


def pairs(built: Built, state: np.ndarray, magnetic: np.ndarray | None = None) -> Pairs:
    """Return the field and its closure at the columns (:class:`Pairs`)."""
    electric = np.asarray(tables_of(built).field_map)
    fh = magnetic_map(built) if magnetic is None else magnetic
    field = np.einsum("ckjb,cjb->ckb", electric[:, :2], state)
    closure = np.stack(
        [
            Z0 * np.einsum("cjb,cjb->cb", fh[:, 1], state),
            -Z0 * np.einsum("cjb,cjb->cb", fh[:, 0], state),
        ],
        axis=1,
    )
    return Pairs(field, closure)


def nodes(
    built: Built, columns: np.ndarray, *, transform: str = "inverse"
) -> np.ndarray:
    """Return a pair at the nodes: ``numpy.fft.ifft2`` over ``(n_y, n_x)``, x fastest.

    numpy's ``1/(n_x n_y)``; the plane wave's one column is its node. The switches
    (the fault table's): ``"none"`` reads the columns as nodes, ``"forward"`` takes
    the forward transform over ``n_x n_y`` (``x -> -x``), ``"root"`` scales by
    ``sqrt(n_x n_y)`` too, ``"swapped"`` reshapes as ``(n_x, n_y)``.
    """
    geometry = built.problem.transform.geometry
    if geometry is None or transform == "none":
        return columns
    n_x, n_y = geometry.shape
    shape = (n_x, n_y) if transform == "swapped" and n_y > 1 else (n_y, n_x)
    blocks = columns.reshape(*shape, *columns.shape[1:])
    if transform == "forward":
        synthesised = np.fft.fft2(blocks, axes=(0, 1)) / (n_x * n_y)
    else:
        synthesised = np.fft.ifft2(blocks, axes=(0, 1))
    if transform == "root":
        synthesised = synthesised * math.sqrt(n_x * n_y)
    return synthesised.reshape(columns.shape)


def on_axis_weights(built: Built) -> np.ndarray:
    """Return the on-axis weights ``geometry.on_axis``; ``(1,)`` on the plane wave."""
    geometry = built.problem.transform.geometry
    return np.ones(1, complex) if geometry is None else np.asarray(geometry.on_axis)


def real_space(
    built: Built,
    state: np.ndarray,
    *,
    magnetic: np.ndarray | None = None,
    axis_weights: np.ndarray | None = None,
    nearest: bool = False,
    transform: str = "inverse",
    spectral: np.ndarray | None = None,
    per_pair: bool = False,
    product: str = "conjugated",
    brightest: bool = False,
    dt: float | None = None,
    widths: Callable[..., tuple[float, float, float]] = cartesian_fluence_widths,
) -> dict[str, np.ndarray]:
    """Return the real-space statistics of a state, written out.

    ``I = K sum_p Re(E_p G_p*)`` with ``(E, G)`` the :func:`pairs` at a point and their
    analytic signals: ``on_axis_spectrum`` ``K (w_b / d_omega) sum_p Re(E_p G_p*)`` at
    the on-axis interpolant ``sum_c on_axis_c X_c`` (J s/m^2 per rad);
    ``on_axis_intensity`` ``max_t`` of ``I`` there; ``peak_intensity`` ``max`` of ``I``
    over the nodes (:func:`nodes`) and time, on the plane wave the on-axis value;
    ``beam_radius`` and ``fwhm_r`` from the fluence ``max(dt sum_t I, 0)`` at the
    nodes (``cartesian_fluence_widths``), not on the plane wave. Also ``"_fluence"``
    and ``"_intensity"`` (nodes and time) and ``"_axis"`` (the on-axis ``I(t)``).

    The switches (the fault table's): `magnetic` replaces ``F_H``; `axis_weights` the
    on-axis weights; `nearest` takes the node nearest the window centre for the axis;
    `transform` the node synthesis (:func:`nodes`); `spectral` replaces
    ``w_b / d_omega``; `per_pair` takes ``max_t`` per pair and sums; `product` as
    :func:`time_domain`'s; `brightest` reads the peak at the brightest-fluence node;
    `dt` replaces the fluence's ``dt``; `widths` the width function.
    """
    grid = built.grid
    geometry = built.problem.transform.geometry
    field, closure = pairs(built, state, magnetic)
    weight = (
        energy_weights(grid.n_omega, grid.dt, kind="field") / grid.d_omega
        if spectral is None
        else spectral
    )
    if nearest and geometry is not None:
        n_x, n_y = geometry.shape
        node = (n_y // 2) * n_x + n_x // 2
        axis_field = nodes(built, field)[node]
        axis_closure = nodes(built, closure)[node]
    else:
        weights = on_axis_weights(built) if axis_weights is None else axis_weights
        axis_field = np.einsum("r,rpw->pw", weights, field)
        axis_closure = np.einsum("r,rpw->pw", weights, closure)
    out: dict[str, np.ndarray] = {
        "on_axis_spectrum": K
        * weight
        * np.sum(np.real(axis_field * np.conj(axis_closure)), axis=0)
    }
    axis_product = _product(
        analytic(grid, axis_field), analytic(grid, axis_closure), product
    )
    out["_axis"] = K * np.sum(axis_product, axis=0)
    if per_pair:
        out["on_axis_intensity"] = np.asarray(K * np.sum(np.max(axis_product, axis=-1)))
    else:
        out["on_axis_intensity"] = np.asarray(np.max(out["_axis"]))
    if geometry is None:
        out["peak_intensity"] = out["on_axis_intensity"].copy()
        return out
    node_field = analytic(grid, nodes(built, field, transform=transform))
    node_closure = analytic(grid, nodes(built, closure, transform=transform))
    products = _product(node_field, node_closure, product)  # (node, p, t)
    intensity = K * np.sum(products, axis=1)
    out["_intensity"] = intensity
    if per_pair:
        peak = K * np.sum(np.max(products, axis=(0, 2)))
    elif brightest:
        peak = np.max(intensity[int(np.argmax(np.sum(intensity, axis=-1)))])
    else:
        peak = np.max(intensity)
    out["peak_intensity"] = np.asarray(peak)
    fluence = np.maximum(
        (grid.dt if dt is None else dt) * np.sum(intensity, axis=-1), 0
    )
    out["_fluence"] = fluence
    x, y = (np.asarray(axis) for axis in geometry.axes)
    found = widths(x, y, fluence)
    out["beam_radius"] = np.asarray(found[:2])
    out["fwhm_r"] = np.asarray(found[2])
    return out


class Sums(NamedTuple):
    """The mask diagnostic's four sums, in the pass's normalisation."""

    below: float
    above: float
    off_mask: float
    on_mask: float

    @property
    def total(self) -> float:
        """The four together."""
        return self.below + self.above + self.off_mask + self.on_mask


def crystal_pass(built: Built) -> CrystalPass:
    """Return the reference's crystal pass of the row, in its node chunks."""
    return CrystalPass(built.problem, node_chunk=chunk_of(built))


def mask_sums(
    built: Built,
    state: np.ndarray,
    *,
    source: CrystalPass | None = None,
    interior: float = 2.0,
    zero: bool = True,
    above_to_fine_top: bool = True,
    band_top_above: bool = False,
    by_mask: bool = True,
    after_transform: bool = True,
    window: bool = True,
    node_weight: np.ndarray | None = None,
) -> Sums:
    """Return the mask diagnostic's four sums, written out on the pass's polarisation.

    The pass's own synthesis and windowed node polarisation (``_synthesise``,
    ``_node_polarisation``), then: per node chunk the fine spectrum ``rfft`` over
    ``n_to``; ``below`` (fine bins under the lowest active bin, the zero frequency
    included) and ``above`` (over the highest, to the fine Nyquist bin) as ``sum_n
    w_node sum_k sum_m g_m |P~|^2`` with ``g_m`` 2 but 1 at the fine zero and Nyquist
    bins; then the cropped spectrum taken to the columns (``fft2``) and ``on_mask``,
    ``off_mask`` as ``sum_{c, b} w_c g_b [M or not M] sum_k |.|^2`` over the active
    bins, ``g_b`` the fine weight of each coarse bin.

    The switches (the fault table's): `interior` the interior fine bins' weight;
    `zero` False leaves the zero bin out of ``below``; `above_to_fine_top` False stops
    ``above`` at the coarse grid's top; `band_top_above` counts the highest active bin
    in ``above``; `by_mask` False splits on and off by the active band;
    `after_transform`
    False sums the in-band power per node (with the node weight) before the transform;
    `window` False leaves the temporal window out; `node_weight` replaces the node
    weight.
    """
    p = crystal_pass(built) if source is None else source
    grid = built.grid
    tables = tables_of(built)
    scratch = p._synthesise(state)
    active = np.flatnonzero(np.asarray(grid.active_mask))
    n_fine = p._n_to // 2 + 1
    one_sided = np.full(n_fine, interior)
    one_sided[0] = one_sided[-1] = 1.0
    crop = np.asarray(p._crop_index)
    lowest, highest = int(crop[active[0]]), int(crop[active[-1]])
    low = slice(None if zero else 1, lowest)
    high = slice(
        highest if band_top_above else highest + 1,
        None if above_to_fine_top else grid.n_omega,
    )
    in_band = np.where(np.asarray(grid.active_mask), one_sided[crop], 0.0)
    weights = np.asarray(p._node_weight) if node_weight is None else node_weight
    columns = np.asarray(tables.column_weight)
    below = above = per_node = 0.0
    held = p._t_window
    try:
        if not window:
            p._t_window = np.ones_like(held)
        for first in range(0, len(state), p._node_chunk):
            chunk = slice(first, first + p._node_chunk)
            polarisation = p._node_polarisation(scratch, chunk)
            spectrum = np.fft.rfft(polarisation, axis=-1)
            power = np.abs(spectrum) ** 2
            node = np.broadcast_to(
                weights[chunk] if weights.size > 1 else weights, (power.shape[0],)
            )
            below += float(
                np.einsum("nkm,m,n->", power[..., low], one_sided[low], node)
            )
            above += float(
                np.einsum("nkm,m,n->", power[..., high], one_sided[high], node)
            )
            per_node += float(np.einsum("nkm,m,n->", power[..., crop], in_band, node))
            scratch[:, chunk] = spectrum[..., crop].transpose(1, 0, 2)
    finally:
        p._t_window = held
    admitted = np.asarray(tables.admitted)
    if not by_mask:
        admitted = np.broadcast_to(
            np.asarray(grid.active_mask)[None, :], admitted.shape
        )
    if after_transform:
        p._to_columns(scratch)
        power = np.sum(np.abs(scratch) ** 2, axis=0)
        on = float(
            np.einsum("cb,cb,b,c->", power, admitted.astype(float), in_band, columns)
        )
        off = float(
            np.einsum("cb,cb,b,c->", power, (~admitted).astype(float), in_band, columns)
        )
    else:
        power = np.sum(np.abs(scratch) ** 2, axis=0)
        node = np.broadcast_to(weights, (power.shape[0],))
        on = float(
            np.einsum("cb,cb,b,c->", power, admitted.astype(float), in_band, node)
        )
        off = float(
            np.einsum("cb,cb,b,c->", power, (~admitted).astype(float), in_band, node)
        )
    del per_node
    return Sums(below, above, off, on)


def mask_ratios(sums: Sums, *, to_total: bool = False) -> np.ndarray:
    """Return ``mask_shares`` of the sums: three parts over the part on M, then its
    share of the total; with `to_total` (the fault table's) all four over the total."""
    total = sums.total
    parts = (sums.below, sums.above, sums.off_mask)
    if to_total:
        return np.array([*(part / total for part in parts), sums.on_mask / total])
    if sums.on_mask > 0.0:
        return np.array(
            [*(part / sums.on_mask for part in parts), sums.on_mask / total]
        )
    return np.array([*(math.inf if part > 0.0 else 0.0 for part in parts), 0.0])


def written(
    built: Built, state: np.ndarray, names: tuple[str, ...]
) -> dict[str, np.ndarray]:
    """Return the written-out value of each remaining statistic of `names`."""
    values: dict[str, np.ndarray] = {}
    if set(names) & set(TIME_DOMAIN):
        values |= time_domain(built, state)
    if set(names) & {*ON_AXIS, *NODES}:
        values |= real_space(built, state)
    if "mask_shares" in names:
        values["mask_shares"] = mask_ratios(mask_sums(built, state))
    return {name: values[name] for name in names if name in values}


# --- the bounds -----------------------------------------------------------------------


def reach(table: np.ndarray, n_t: int, factors: np.ndarray) -> np.ndarray:
    """Return ``(1/n_t) sum_b f_b |table[..., b]|``: how far a unit sup perturbation of
    the amplitudes moves the signal ``(1/n_t) sum_b f_b table_b a_b`` at any time."""
    return np.abs(table) @ factors / n_t


def _norm(signal: np.ndarray) -> np.ndarray:
    """The 2-norm over the last axis (the time samples)."""
    return np.sqrt(np.sum(np.abs(signal) ** 2, axis=-1))


def time_bounds(
    built: Built, state: np.ndarray, field_bound: float
) -> dict[str, float]:
    """Return the time-domain statistics' bounds at one state, absolute, W (per kind).

    **Derivation.** A state within ``e = field_bound max |a|`` at every sample (the
    rows'
    peak metric) moves a column's signal ``z = (1/n_t) sum_b f_b T_b a_b`` (``T`` a row
    of ``F_E`` or ``F_H``, a window's gate inside the sum) at every time sample by at
    most ``e r(T)``, ``r(T) = (1/n_t) sum_b f_b |T_b|`` (:func:`reach`). Native forms
    ``F_H`` from the same lowered numbers in its own order: each entry within
    ``gamma(8)`` of the magnitude table ``|k_y e_z| + |k_z e_y|, ...`` times the scale
    (:func:`magnetic_map` with `magnitude`; two products, a difference, the scale's
    division and products), which moves ``h`` by ``gamma(8) max|a| r(|F_H|)``. The
    transforms' own rounding moves a signal by ``tau ||z||_2`` over the time samples,
    ``tau = 4 x 32 eps ceil(log2 n_t)``: the reference's three levels of length
    ``n_t`` and native's one, as ``crystal_statistics_rows.flux_bound`` counts them.
    With ``de``, ``dh`` those movements per column, branch and pair,
    ``|Re(e' h'*) - Re(e h*)| <= |e| dh + |h| de + de dh``, so ``S(t)`` moves by at
    most ``(1/2) sum_c w_c (|e| dh + |h| de + de dh)`` summed over both pairs, and
    ``|max_t S' - max_t S| <= max_t |S' - S|``. ``peak_power_total`` takes the
    branch-summed signals with the summed movements. ``S(t)``'s own sums (``4
    n_columns`` products and their sums) add ``gamma(2 (4 n_columns + 6))`` times
    ``max_t (1/2) sum_pairs sum_c w_c |e| |h|``, the largest over the branches and
    their sum: ``gamma(k)`` for one evaluation, doubled in its argument for the two
    compared (each side errs by ``gamma(k)``, and ``2 gamma(k) <= gamma(2 k)``).
    """
    tables = tables_of(built)
    grid = built.grid
    n_t = grid.n_t
    column = np.asarray(tables.column_weight, float)
    electric = np.asarray(tables.field_map)
    fh = magnetic_map(built)
    fh_magnitude = magnetic_map(built, magnitude=True)
    largest = float(np.abs(state).max())
    spread = field_bound * largest
    tau = 4 * 32 * EPS * math.ceil(math.log2(n_t))
    native_map = gamma(8) * largest
    factor = doubling(grid.n_omega)
    windows = [None, *gates(built)]
    rounding = gamma(2 * (4 * len(state) + 6))
    branch_bounds = np.zeros((len(windows), 2))
    total_bound = 0.0
    for row, inside in enumerate(windows):
        amplitudes = state if inside is None else np.where(inside, state, 0.0)
        f = factor if inside is None else factor * inside
        form = np.zeros((2, n_t))
        form_total = np.zeros(n_t)
        scale = np.zeros((3, n_t))
        for e_row, h_row in ((0, 1), (1, 0)):
            fields, closures, de, dh = [], [], [], []
            for branch in (0, 1):
                e_t = analytic(grid, electric[:, e_row, branch] * amplitudes[:, branch])
                h_t = analytic(grid, fh[:, h_row, branch] * amplitudes[:, branch])
                de.append(
                    spread * reach(electric[:, e_row, branch], n_t, f)
                    + tau * _norm(e_t)
                )
                dh.append(
                    spread * reach(fh[:, h_row, branch], n_t, f)
                    + native_map * reach(fh_magnitude[:, h_row, branch], n_t, f)
                    + tau * _norm(h_t)
                )
                form[branch] += 0.5 * (
                    column
                    @ (
                        np.abs(e_t) * dh[branch][:, None]
                        + np.abs(h_t) * de[branch][:, None]
                        + (de[branch] * dh[branch])[:, None]
                    )
                )
                scale[branch] += 0.5 * (column @ (np.abs(e_t) * np.abs(h_t)))
                fields.append(e_t)
                closures.append(h_t)
            e_s, h_s = fields[0] + fields[1], closures[0] + closures[1]
            de_s, dh_s = de[0] + de[1], dh[0] + dh[1]
            form_total += 0.5 * (
                column
                @ (
                    np.abs(e_s) * dh_s[:, None]
                    + np.abs(h_s) * de_s[:, None]
                    + (de_s * dh_s)[:, None]
                )
            )
            scale[2] += 0.5 * (column @ (np.abs(e_s) * np.abs(h_s)))
        own = rounding * float(scale.max())
        branch_bounds[row] = form.max(axis=-1) + own
        if inside is None:
            total_bound = float(form_total.max()) + own
    return {
        "peak_power": float(branch_bounds[0].max()),
        "peak_power_window": float(branch_bounds[1:].max(initial=0.0)),
        "peak_power_total": total_bound,
    }


class RealSpaceBounds(NamedTuple):
    """The real-space statistics' bounds at one state, and what the widths read."""

    bounds: dict[str, float]
    fluence: np.ndarray | None
    """The fluence at the nodes, J/m^2 (None on the plane wave)."""
    moved: float
    """How far the fluence can move at any node, J/m^2."""


def real_bounds(  # noqa: PLR0915 - the derivation's terms in its order
    built: Built, state: np.ndarray, field_bound: float
) -> RealSpaceBounds:
    """Return the real-space statistics' bounds at one state, absolute.

    **Derivation.** A pair's value at a node is ``(1/N) sum_c phase_c sum_j T_cj a_cj``
    (``N`` columns, ``T`` a row of ``F_E``, or of ``Z0 F_H`` for the closure ``G``), so
    under ``|da| <= e = field_bound max |a|`` its signal moves at every node and time by
    at most ``(e / N) sum_c sum_j r(T_cj)`` (:func:`reach`), and by the same at the
    on-axis interpolant (``|on_axis_c| = 1/N``); native's ``F_H`` adds ``gamma(8)
    max|a| (Z0 / N) sum r(|F_H|)`` (:func:`time_bounds`). Rounding: the temporal
    transforms move a node's signal by ``tau ||z||_2`` over its time samples, ``tau =
    6 x 32 eps (ceil log2 n_t + ceil log2 n_x + ceil log2 n_y)``: the reference's
    three temporal levels
    and native's one, and two transverse transforms (the reference's and native's),
    counted on every level; the transverse transform's error is bounded in norm over
    the nodes at each bin, so at one node it adds ``tau (1/n_t) sum_b f_b ||X_b|| /
    sqrt(N)``, ``||X_b||`` the pair's 2-norm over the columns (Parseval with numpy's
    ``1/N``). The on-axis contraction (a sum of ``N`` products) adds ``gamma(2 (N +
    4)) (1/n_t) sum_b f_b sum_c |on_axis_c| |X_cb|`` in place of the transverse term
    (both evaluations: every rounding count below is doubled in its argument, but
    native's ``F_H`` term, which is native's alone).
    Then ``I = K sum_p Re(E_p G_p*)`` moves by at most ``K sum_p (|E_p| dG_p + |G_p|
    dE_p + dE_p dG_p)``, plus its own rounding ``gamma(16) K sum_p |E_p| |G_p|``; the
    peak by the largest of that over the nodes and time (``peak_intensity``) or over
    time at the axis (``on_axis_intensity``).

    ``on_axis_spectrum``: per bin ``K (w_b / d_omega) sum_p (|axis_p| sG_p + |closure_p|
    sE_p + sE_p sG_p)`` with ``sE_p = (e / N) sum_c sum_j |T_cjb|`` (``sG`` likewise,
    with native's ``F_H`` term), plus ``2 gamma(2 (N + 4)) K (w_b / d_omega) sum_p
    A_p C_p``, ``A_p = sum_c |on_axis_c| |X_cpb|`` and ``C_p`` the closure's: the two
    contractions' rounding on both backends (each within ``gamma(2 (N + 4))`` of ``A``
    or ``C``) and the product's; the largest over the bins.

    The fluence ``F = max(dt sum_t I, 0)`` moves at a node by at most ``dt sum_t`` of
    the intensity's movement there, plus the time sum's rounding ``gamma(2 (n_t + 8)) K
    dt sum_t sum_p |E_p| |G_p|``; the largest over the nodes is what
    :func:`width_bounds` reads. On the plane wave the one column is the axis and the
    peak intensity is ``peak_power_total`` on the reference: its bound is the larger of
    the two forms (:func:`remaining_bounds`).
    """
    tables = tables_of(built)
    grid = built.grid
    n_t = grid.n_t
    geometry = built.problem.transform.geometry
    electric = np.asarray(tables.field_map)
    fh = magnetic_map(built)
    fh_magnitude = magnetic_map(built, magnitude=True)
    n = len(state)
    largest = float(np.abs(state).max())
    spread = field_bound * largest
    factor = doubling(grid.n_omega)
    tau = 6 * 32 * EPS * (math.ceil(math.log2(n_t)) + _transverse_levels(built))
    field, closure = pairs(built, state)
    # The field movement of each pair at any point, and per bin (the spectrum's).
    rows_e = (electric[:, 0], electric[:, 1])
    rows_g = (Z0 * fh[:, 1], Z0 * fh[:, 0])
    rows_g_magnitude = (Z0 * fh_magnitude[:, 1], Z0 * fh_magnitude[:, 0])
    point_e = [spread * float(np.sum(reach(row, n_t, factor))) / n for row in rows_e]
    point_g = [
        spread * float(np.sum(reach(row, n_t, factor))) / n
        + gamma(8) * largest * float(np.sum(reach(magnitude, n_t, factor))) / n
        for row, magnitude in zip(rows_g, rows_g_magnitude, strict=True)
    ]
    bin_e = [spread * np.sum(np.abs(row), axis=(0, 1)) / n for row in rows_e]
    bin_g = [
        spread * np.sum(np.abs(row), axis=(0, 1)) / n
        + gamma(8) * largest * np.sum(magnitude, axis=(0, 1)) / n
        for row, magnitude in zip(rows_g, rows_g_magnitude, strict=True)
    ]
    weights = on_axis_weights(built)
    axis_e = np.einsum("r,rpw->pw", weights, field)
    axis_g = np.einsum("r,rpw->pw", weights, closure)
    held_e = np.einsum("r,rpw->pw", np.abs(weights), np.abs(field))
    held_g = np.einsum("r,rpw->pw", np.abs(weights), np.abs(closure))
    contraction = gamma(2 * (n + 4))
    za, zc = analytic(grid, axis_e), analytic(grid, axis_g)
    d_ae = [
        point_e[p] + contraction * float(held_e[p] @ factor) / n_t + tau * _norm(za[p])
        for p in (0, 1)
    ]
    d_ag = [
        point_g[p] + contraction * float(held_g[p] @ factor) / n_t + tau * _norm(zc[p])
        for p in (0, 1)
    ]
    axis_form = K * sum(
        np.abs(za[p]) * d_ag[p] + np.abs(zc[p]) * d_ae[p] + d_ae[p] * d_ag[p]
        for p in (0, 1)
    )
    axis_scale = K * sum(np.abs(za[p]) * np.abs(zc[p]) for p in (0, 1))
    bounds = {"on_axis_intensity": float(np.max(axis_form + gamma(16) * axis_scale))}
    w_b = energy_weights(grid.n_omega, grid.dt, kind="field") / grid.d_omega
    spectrum = (
        K
        * w_b
        * sum(
            np.abs(axis_e[p]) * bin_g[p]
            + np.abs(axis_g[p]) * bin_e[p]
            + bin_e[p] * bin_g[p]
            for p in (0, 1)
        )
    )
    spectrum_rounding = 2.0 * contraction * K * w_b * np.sum(held_e * held_g, axis=0)
    bounds["on_axis_spectrum"] = float(np.max(spectrum + spectrum_rounding))
    if geometry is None:
        bounds["peak_intensity"] = bounds["on_axis_intensity"]
        return RealSpaceBounds(bounds, None, 0.0)
    node_e, node_g = nodes(built, field), nodes(built, closure)
    ze, zg = analytic(grid, node_e), analytic(grid, node_g)  # (node, p, t)
    transverse_e = [
        tau
        * float(np.sqrt(np.sum(np.abs(field[:, p]) ** 2, axis=0)) @ factor)
        / (n_t * math.sqrt(n))
        for p in (0, 1)
    ]
    transverse_g = [
        tau
        * float(np.sqrt(np.sum(np.abs(closure[:, p]) ** 2, axis=0)) @ factor)
        / (n_t * math.sqrt(n))
        for p in (0, 1)
    ]
    d_e = [point_e[p] + transverse_e[p] + tau * _norm(ze[:, p]) for p in (0, 1)]
    d_g = [point_g[p] + transverse_g[p] + tau * _norm(zg[:, p]) for p in (0, 1)]
    moved = K * sum(
        np.abs(ze[:, p]) * d_g[p][:, None]
        + np.abs(zg[:, p]) * d_e[p][:, None]
        + (d_e[p] * d_g[p])[:, None]
        for p in (0, 1)
    )
    magnitude = K * np.sum(np.abs(ze) * np.abs(zg), axis=1)  # (node, t)
    bounds["peak_intensity"] = float(np.max(moved + gamma(16) * magnitude))
    intensity = K * np.sum(np.real(ze * np.conj(zg)), axis=1)
    fluence = np.maximum(grid.dt * np.sum(intensity, axis=-1), 0.0)
    fluence_moved = float(
        np.max(
            grid.dt * np.sum(moved, axis=-1)
            + gamma(2 * (n_t + 8)) * grid.dt * np.sum(magnitude, axis=-1)
        )
    )
    return RealSpaceBounds(bounds, fluence, fluence_moved)


class WidthPremiseError(AssertionError):
    """A width's bound whose premise fails on a row: a crossing it cannot hold."""


def width_bounds(  # noqa: PLR0915 - the derivation's terms in its order
    built: Built, fluence: np.ndarray, moved: float, where: str
) -> dict[str, float]:
    """Return the widths' bounds from the fluence and its sup movement, m.

    **Second moment.** About the centroid, ``w^2 = k M2 / M0`` (``M0 = sum s``, ``M2 =
    sum s |r - c|^2``, ``s = F / F_max``). With ``|ds| <= d = moved / F_max`` at every
    node, ``M0`` moves by at most ``d N`` and ``M2`` about any centre ``c'`` by at most
    ``d sum |r - c'|^2``; the moved centroid minimises the moved ``M2``, and the
    unmoved one the unmoved, so ``M2'(c') / M2(c)`` lies within ``1 -/+ A``, ``A = d sum
    (|r - c| + delta)^2 / M2`` with ``delta`` the centroid's movement (below). Hence
    ``w' / w`` lies within ``sqrt((1 -/+ A) / (1 +/- B))``, ``B = d N / M0``, so
    ``|dw| / w <= max(sqrt((1 + A) / (1 - B)) - 1, 1 - sqrt((1 - A) / (1 + B)))``, both
    sides taken (the lower exceeds ``(A + B) / (2 (1 - B))`` when ``A > 7 B``). The
    centroid ``c = sum s r / M0`` moves by at most ``delta = d sum |r - c| / (M0 - d
    N)``.

    **Threshold radii.** The normalised fluence moves by at most ``2 d / (1 - d)`` at a
    node (its value and its maximum), its bilinear (line: linear) interpolant by as
    much, and a ring's sample points move with the centroid by ``delta``, which moves
    the interpolant by at most ``G delta``, ``G`` the interpolant's largest slope
    (``hypot`` of the per-axis largest differences over the spacings): each ring average
    moves by ``v = 2 d / (1 - d) + G delta``, and the level ``fraction max(axis,
    rings)``
    by ``fraction v``, so the profile less the level moves by at most ``m = (1 +
    fraction) v`` at every ring and, the profile being piecewise linear between the
    rings, everywhere between them. Let ``r*`` be the first crossing, in the interval
    ending at ring ``i``, and ``sigma`` the least fall of the profile per ring spacing
    ``h`` over that interval and its two neighbours. Within them the profile less the
    level is at least ``sigma (r* - r) / h`` before ``r*`` and at most ``-sigma (r -
    r*) / h`` after it, so the moved profile stays above the moved level before ``r* -
    h m / sigma`` and below it after ``r* + h m / sigma``: the first crossing moves by
    at most ``h m / sigma``, provided that is under ``h`` (it stays within the
    neighbours) and every ring before ``i - 1`` lies more than ``m`` above the level
    (no earlier crossing appears; the interpolant's least value between rings is at a
    ring). At the ends: the axis value (ring 0) lies more than ``m`` above the level
    (else the moved axis may fall below it, and the reference returns NaN), and a
    crossing in the last interval needs the last ring more than ``m`` below the level
    (no neighbour beyond it holds the moved crossing); the ring count, ``floor(limit /
    h) + 1`` with ``limit`` the centroid's least distance to an edge, is the same at
    ``limit -/+ delta``, or else the far end, where a ring may be added or dropped,
    lies below the level with room (every node within a cell diagonal of the last
    ring but one, or beyond it, more than ``m`` below the level), so that neither the
    first crossing nor the peak can change. These premises and a positive ``sigma``
    are asserted (:class:`WidthPremiseError`, naming the row). ``fwhm_r`` is twice
    the half-maximum radius; ``beam_radius`` holds the second moment and the 1/e^2
    radius, its bound the larger.
    """
    geometry = built.problem.transform.geometry
    assert geometry is not None
    x, y = (np.asarray(axis, float) for axis in geometry.axes)
    maximum = float(fluence.max())
    assert maximum > 0.0, f"{where}: the fluence is zero, the widths are NaN"
    d = moved / maximum
    s = (fluence / maximum).reshape(y.size, x.size)
    total = float(s.sum())
    count = s.size
    line = y.size == 1
    cx = float(np.sum(s.sum(axis=0) * x) / total)
    cy = float(y[0]) if line else float(np.sum(s.sum(axis=1) * y) / total)
    distance = np.hypot(x[None, :] - cx, 0.0 if line else y[:, None] - cy)
    shift = d * float(np.sum(distance)) / (total - d * count)
    m2 = float(np.sum(s * distance**2))
    a = d * float(np.sum((distance + shift) ** 2)) / m2
    b = d * count / total
    assert b < 1.0, f"{where}: the fluence's movement reaches its sum"
    second, radius, width = cartesian_fluence_widths(x, y, fluence)
    assert a < 1.0, f"{where}: the fluence's movement reaches its second moment"
    second_bound = second * max(
        math.sqrt((1.0 + a) / (1.0 - b)) - 1.0, 1.0 - math.sqrt((1.0 - a) / (1.0 + b))
    )
    spacing = (x[1] - x[0]) / 2 if line else min(x[1] - x[0], y[1] - y[0]) / 2
    limit = (
        min(cx - x[0], x[-1] - cx)
        if line
        else min(cx - x[0], x[-1] - cx, cy - y[0], y[-1] - cy)
    )
    radii = spacing * np.arange(math.floor(limit / spacing) + 1)
    if math.floor((limit - shift) / spacing) != math.floor((limit + shift) / spacing):
        # A ring may be added or dropped at the far end: every interpolated point
        # beyond the last ring but one lies in cells whose nodes are at least one cell
        # diagonal nearer, so their largest value bounds any such ring.
        cell = math.hypot(x[1] - x[0], 0.0 if line else y[1] - y[0])
        far = distance >= radii[-1] - spacing - cell
        outer = float(s[far].max()) if np.any(far) else 0.0
    else:
        outer = None
    if line:
        profile = 0.5 * (
            np.interp(cx - radii, x, s[0]) + np.interp(cx + radii, x, s[0])
        )
        slope = float(np.max(np.abs(np.diff(s[0])))) / (x[1] - x[0])
    else:
        n_angles = max(
            8, math.ceil(2 * np.pi * (min(x[-1] - x[0], y[-1] - y[0]) / 2) / spacing)
        )
        angles = 2 * np.pi * np.arange(n_angles) / n_angles
        profile = np.empty(radii.size)
        for index, ring in enumerate(radii):
            h = np.clip(
                (cx + ring * np.cos(angles) - x[0]) / (x[1] - x[0]), 0, x.size - 1
            )
            v = np.clip(
                (cy + ring * np.sin(angles) - y[0]) / (y[1] - y[0]), 0, y.size - 1
            )
            ix = np.minimum(h.astype(int), x.size - 2)
            iy = np.minimum(v.astype(int), y.size - 2)
            fx, fy = h - ix, v - iy
            profile[index] = np.mean(
                (1 - fy) * ((1 - fx) * s[iy, ix] + fx * s[iy, ix + 1])
                + fy * ((1 - fx) * s[iy + 1, ix] + fx * s[iy + 1, ix + 1])
            )
        slope = math.hypot(
            float(np.max(np.abs(np.diff(s, axis=1)))) / (x[1] - x[0]),
            float(np.max(np.abs(np.diff(s, axis=0)))) / (y[1] - y[0]),
        )
    ring_moved = 2.0 * d / (1.0 - d) + slope * shift
    peak = max(float(profile[0]), float(profile[1:].max()))
    crossing = {}
    for name, fraction in (("1/e^2", math.exp(-2)), ("half maximum", 0.5)):
        level = fraction * peak
        if outer is not None and not outer + (1.0 + fraction) * ring_moved < level:
            raise WidthPremiseError(
                f"{where}: the centroid's movement may change the number of rings, and "
                f"the far rings do not clear the {name} level"
            )
        below = np.flatnonzero(profile < level)
        if profile[0] < level or below.size == 0:
            raise WidthPremiseError(f"{where}: no {name} crossing on the ring profile")
        index = int(below[0])
        margin = (1.0 + fraction) * ring_moved
        if level - profile[-1] <= margin and index == profile.size - 1:
            raise WidthPremiseError(
                f"{where}: the {name} crossing is in the last interval and the last "
                "ring lies within the bound's movement of the level"
            )
        if np.any(profile[: max(index - 1, 1)] - level <= margin):
            raise WidthPremiseError(
                f"{where}: a ring before the {name} crossing lies within the bound's "
                "movement of the level, so an earlier crossing could appear"
            )
        intervals = [k for k in (index - 1, index, index + 1) if 1 <= k < profile.size]
        least = min(float(profile[k - 1] - profile[k]) for k in intervals)
        if not least > 0.0:
            raise WidthPremiseError(
                f"{where}: the ring profile does not fall across the {name} crossing "
                f"and its neighbours (least slope {least:.3e})"
            )
        moved_radius = spacing * margin / least
        if not moved_radius < spacing:
            raise WidthPremiseError(
                f"{where}: the {name} crossing may move {moved_radius:.3e} m, beyond "
                "its neighbouring intervals"
            )
        crossing[name] = moved_radius
    assert math.isfinite(radius) and math.isfinite(width), f"{where}: a width is NaN"
    return {
        "beam_radius": max(second_bound, crossing["1/e^2"]),
        "fwhm_r": 2.0 * crossing["half maximum"],
    }


def contraction_constants(built: Built) -> tuple[float, float]:
    """Return ``(c2, c3)``: the quadratic and cubic contractions' pointwise constants.

    ``c2 = 2 eps0 max_k sum_l m_l |d_kl|``, ``m = (1, 1, 1, 2, 2, 2)``: the
    contraction's ``2 eps0`` and the mixed Voigt columns' factor 2, so that ``|dP2_k| <=
    c2 (2 E dE + dE^2)`` when each component moves by ``dE`` and is at most ``E``.
    ``c3 = 3 eps0 |chi3|``: ``P3_k = eps0 chi3 (E.E) E_k`` moves by at most ``eps0
    |chi3|
    (3 (2 E dE + dE^2)(E + dE) + 3 E^2 dE) = c3 (3 E^2 dE + 3 E dE^2 + dE^3)``. C/m^2
    over (V/m)^2 and (V/m)^3.
    """
    tables = tables_of(built)
    d_lab = np.asarray(tables.d_lab, float)
    voigt = np.array([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
    c2 = 2.0 * EPS0 * float(np.max(np.abs(d_lab) @ voigt))
    c3 = 3.0 * EPS0 * abs(float(tables.chi3))
    return c2, c3


class MaskBounds(NamedTuple):
    """The mask diagnostic's bound at one state, and each ratio's."""

    bound: float
    ratios: np.ndarray
    """Each ratio's own bound, ``(4,)``."""
    values: np.ndarray
    """The reference's ratios, ``(4,)``."""
    sums: Sums


def _transverse_levels(built: Built) -> int:
    """The transverse transform's FFT levels, per axis: ``ceil log2 n_x + ceil log2
    n_y`` (0 on the plane wave), as ``crystal_rows.per_evaluation`` counts them."""
    n_x, n_y = crystal_rows.transverse_shape(built.problem)
    return math.ceil(math.log2(n_x)) + math.ceil(math.log2(n_y))


def mask_bounds(built: Built, state: np.ndarray, field_bound: float) -> MaskBounds:
    """Return the mask diagnostic's bound at one state, dimensionless.

    **Pointwise.** The pass synthesises the three laboratory components at the nodes
    and takes them to the fine grid (``irfft`` over ``n_to`` times the pad scale): at a
    node, ``E_k(t) = Re (1/n_t) sum_b f'_b X_kb exp(i omega_b t)``, ``f'_b`` 1 at the
    zero bin and 2 at every other coarse bin (the coarse last bin is not the fine
    Nyquist bin). So ``|E_k| <= E = max_(node, k) (1/n_t) sum_b f'_b |X_kb|`` at every
    fine sample, and under ``|da| <= e`` each component moves by at most ``dE = max_k
    (e / N) sum_c sum_j r'(F_E[c, k, j])`` (:func:`reach` with ``f'``). Then
    pointwise ``|dP| <= dP_sup = c2 (2 E dE + dE^2) + c3 (3 E^2 dE + 3 E dE^2 + dE^3)``
    (:func:`contraction_constants`), the temporal window, at most 1 (asserted),
    multiplying both sides.

    **The sums.** In the pass's normalisation each class sum is ``S = ||Pi P||^2``, an
    orthogonal projection ``Pi`` of the polarisation volume in the norm ``||P||^2 = n_to
    sum_nodes w_node sum_k sum_t P^2`` (``crystal_pass.py``'s Parseval: per node the
    one-sided weights, across the columns ``w_c = w_node / N``), so ``|S' - S| <= 2
    sqrt(S) ||dP|| + ||dP||^2``. A sup bound in time does not say which bins a
    perturbation reaches, so every class takes the whole volume's ``||dP||^2 <= D =
    n_to^2 3 (sum_nodes w_node) dP_sup^2``.

    **Rounding.** The pass's transforms err in norm, on each backend, by at most ``32
    eps`` per level relative to the norm transformed (``tau = 2 x 32 eps (ceil log2
    n_to + ceil log2 n_x + ceil log2 n_y)`` for one synthesis and its inverse on both
    backends; the transverse levels per axis, as ``crystal_rows.per_evaluation``
    counts them). Into the
    polarisation: the synthesised field errs by ``||dE|| <= tau ||E||``, and pointwise
    each component moves by at most ``(2 c2 E + 3 c3 E^2) max_l |dE_l|`` to first
    order (``c2``, ``c3`` as above, ``E`` the per-component sup: the cubic's gradient
    ``eps0 chi3 (2 E_k E_l + delta_kl E.E)`` has a row sum of at most ``eps0 |chi3| (2
    E 3 E + 3 E^2) = 3 c3 E^2``), and ``max_l |dE_l|`` is at most the sample's 2-norm,
    so over the three components ``||dP_in|| <= G tau ||E||`` with ``G = sqrt(3) (2 c2
    E + 3 c3 E^2)`` and ``||E|| <= n_to sqrt(3 sum w_node) E`` (the volume norm of a
    field bounded by ``E``). Out of it: the fine forward and transverse forward
    transforms err by ``tau sqrt(T)``, ``T`` the four sums together (``||P||^2 = T``).
    Both are added to ``sqrt(D)``. Each class sum is a reduction of at most ``m = 3 N
    (n_to / 2 + 1)`` non-negative terms, accumulated serially at worst, so it adds
    ``gamma(2 m) S`` (both evaluations).

    **The ratios.** ``r = num / den`` moves by at most ``(dN + r dD) / (den - dD) + 3
    gamma r`` (``crystal_statistics_rows._share_bound``'s form): the first three over
    the part on M, the fourth the part on M over the total (``dT`` the sum of the four
    movements). Each ratio is held to its own bound (``ratios``; the rule's
    per-element bounds), ``bound`` being the largest; the reference tests assert each
    is under :data:`NON_VACUOUS` of its ratio wherever its class sum is not zero.
    """
    tables = tables_of(built)
    grid = built.grid
    p = crystal_pass(built)
    window = np.asarray(p._t_window)
    assert float(np.max(np.abs(window))) <= 1.0, "the temporal window exceeds 1"
    n = len(state)
    electric = np.asarray(tables.field_map)
    spread = field_bound * float(np.abs(state).max())
    fine = doubling(grid.n_omega, fine=True)
    lab = nodes(built, np.einsum("ckjb,cjb->ckb", electric, state))
    largest = float(np.max(np.abs(lab) @ fine) / grid.n_t)
    moved = spread * max(
        float(np.sum(reach(electric[:, k], grid.n_t, fine))) / n for k in range(3)
    )
    c2, c3 = contraction_constants(built)
    pointwise = c2 * (2 * largest * moved + moved**2) + c3 * (
        3 * largest**2 * moved + 3 * largest * moved**2 + moved**3
    )
    node_weights = np.asarray(p._node_weight, float)
    node_sum = float(np.sum(node_weights)) * (n if node_weights.size == 1 else 1)
    volume = p._n_to**2 * 3 * node_sum * pointwise**2
    sums = mask_sums(built, state, source=p)
    levels = math.ceil(math.log2(p._n_to)) + _transverse_levels(built)
    tau = 2 * 32 * EPS * levels
    gradient = math.sqrt(3.0) * (2 * c2 * largest + 3 * c3 * largest**2)
    field_norm = p._n_to * math.sqrt(3 * node_sum) * largest
    perturbation = (
        math.sqrt(volume) + gradient * tau * field_norm + tau * math.sqrt(sums.total)
    )
    reduction = gamma(2 * 3 * n * (p._n_to // 2 + 1))

    def class_moved(value: float) -> float:
        return (
            2.0 * math.sqrt(value) * perturbation + perturbation**2 + reduction * value
        )

    moved_parts = [class_moved(value) for value in sums]
    on, d_on = sums.on_mask, moved_parts[3]
    assert d_on < on, "the bound moves the part on the mask by itself"
    values = mask_ratios(sums)
    ratio_bounds = []
    for part, d_part, ratio in zip(sums[:3], moved_parts[:3], values[:3], strict=True):
        del part
        ratio_bounds.append(
            (d_part + ratio * d_on) / (on - d_on) + 3 * gamma(1) * ratio
        )
    total, d_total = sums.total, sum(moved_parts)
    ratio_bounds.append(
        (d_on + values[3] * d_total) / (total - d_total) + 3 * gamma(1) * values[3]
    )
    bounds = np.array(ratio_bounds)
    return MaskBounds(float(bounds.max()), bounds, values, sums)


NON_VACUOUS = 1e-3
"""A mask ratio's own bound over the ratio, at most, wherever its class sum is not
zero: asserted at each rung's own state by the reference tests (not by the rule, so
that a larger field bound fails a test by name rather than every rule of the row)."""


def _row_name(built: Built) -> str:
    return built.readings.get(_NAME, "an unnamed remaining statistics row")


_NAME = "remaining rows: the row"
"""The key under which a remaining row's build keeps its id, for the rules' messages."""


def _observed(built: Built) -> tuple[tuple[str, np.ndarray], ...]:
    states = rows.reference_states(built)
    return (
        ("launch", states.launch),
        *((f"step {k + 1}", step.finished) for k, step in enumerate(states.steps)),
    )


def remaining_bounds(built: Built, field_bound: float) -> dict[str, float]:
    """Return every remaining statistic's bound the row asks for, under `field_bound`.

    The largest over the states the reference's statistics read (the launch and each
    step's finished state, :func:`crystal_statistics_rows.reference_states`), so that
    it holds at the end of the steps and every saved plane; under the launch rung's
    field bound (no step), which only the launch is compared under, the launch state's
    alone. Measured once per field bound and kept in ``built.readings``. On the plane
    wave the one column is the axis and ``peak_intensity`` is ``peak_power_total`` on
    the reference: the three take the largest of their forms. ``mask_shares``'s
    per-ratio bounds, the largest over the states ratio by ratio, are
    :func:`remaining_element_bounds`.

    The cache is keyed by the field bound alone: the states are the row's own
    reference states, themselves cached on `built`, so a key cannot meet other states.
    """
    return _remaining_bounds(built, field_bound)[0]


def remaining_element_bounds(built: Built, field_bound: float) -> dict[str, np.ndarray]:
    """Return the per-element bounds of the statistics that have them: each of
    ``mask_shares``'s four ratios held to its own (:func:`mask_bounds`), the largest
    over the states the reference reads."""
    return _remaining_bounds(built, field_bound)[1]


def _remaining_bounds(  # noqa: PLR0912 - one branch per statistic family and premise
    built: Built, field_bound: float
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    key = f"remaining rows: bounds at {field_bound!r}"
    if key in built.readings:
        return built.readings[key]
    names = set(built.run_request.observation.stats.names)
    where = _row_name(built)
    found: dict[str, float] = {}
    elements: dict[str, np.ndarray] = {}

    def keep(name: str, value: float) -> None:
        if name in names:
            found[name] = max(found.get(name, 0.0), value)

    observed = _observed(built)
    if field_bound == crystal_rows.field_bound(0, built):
        # The launch rung's field bound: only the launch state is compared under it.
        observed = observed[:1]
    for label, state in observed:
        if names & set(TIME_DOMAIN) or "peak_intensity" in names:
            for name, value in time_bounds(built, state, field_bound).items():
                keep(name, value)
                if (
                    name == "peak_power_total"
                    and built.problem.transform.geometry is None
                ):
                    for same in ("peak_intensity", "on_axis_intensity"):
                        keep(same, value)
        if names & {*ON_AXIS, *NODES}:
            real = real_bounds(built, state, field_bound)
            for name, value in real.bounds.items():
                keep(name, value)
            if built.problem.transform.geometry is None:
                largest = max(
                    real.bounds["on_axis_intensity"], real.bounds["peak_intensity"]
                )
                for same in ("peak_intensity", "on_axis_intensity", "peak_power_total"):
                    keep(same, largest)
            elif names & set(WIDTHS):
                assert real.fluence is not None
                widths = width_bounds(
                    built, real.fluence, real.moved, f"{where}, {label}"
                )
                for name, value in widths.items():
                    keep(name, value)
        if "mask_shares" in names:
            mask = mask_bounds(built, state, field_bound)
            elements["mask_shares"] = np.maximum(
                elements.get("mask_shares", mask.ratios), mask.ratios
            )
            keep("mask_shares", mask.bound)
    built.readings[key] = (found, elements)
    return found, elements


def remaining_rule(built: Built, name: str, field_bound: float) -> Statistic:
    """Return a statistic's bound under a rung's field bound, compared absolutely.

    The remaining statistics by :func:`remaining_bounds` (each form in
    :func:`time_bounds`, :func:`real_bounds`, :func:`width_bounds` and
    :func:`mask_bounds`), every other by ``crystal_statistics_rows.statistic_rule``.
    """
    if name not in REMAINING:
        return rows.statistic_rule(built, name, field_bound)
    bound = remaining_bounds(built, field_bound)[name]
    assert bound > 0.0, f"{name}: the bound is {bound}, not positive"
    return Statistic(
        bound,
        absolute=True,
        bounds=remaining_element_bounds(built, field_bound).get(name),
    )


# --- the rows -------------------------------------------------------------------------


def named(build: Callable[[], Built], row_id: str) -> Built:
    """Return `build`'s row, its id kept for the rules' messages."""
    built = build()
    built.readings[_NAME] = row_id
    return built


OFF_MASK_STATISTICS = ("energy", "mask_shares")
"""What the off-mask row asks for."""


OFF_MASK_SEED = 7
"""The seed of :func:`off_mask_state`'s draw."""


@functools.cache
def off_mask_state() -> np.ndarray:
    """Return the off-mask row's launch: a white state on M inside the product box.

    ``numpy.random.default_rng(7)``: ``standard_normal(shape) + 1j
    standard_normal(shape)`` over the off-mask line problem's ``(16, 2, 129)``, set to
    exactly 0 off the tables' mask ``M`` and outside their product box (as a launch
    must be), then scaled so that its equal-flux energy ``(eps0 c / 2) sum w_c w_b
    |a|^2`` is the off-mask line's launch energy, 1e-6 J/m. Read-only.

    The off-mask line's own launch, a Gaussian at 1030 nm, puts almost nothing where
    the quadratic source reaches the in-band samples off M: its ``mask_shares[2]`` is
    2.66e-13 at the launch and 1.27e-7 after the eight steps (measured), 0.11 of the
    rule's bound there, so no row could carry the off-mask class on it. A white state
    on M mixes every pair of its bins, and the sums of steep columns land off M:
    ``mask_shares[2]`` 0.202 at the launch and 0.213 after the steps (measured).
    """
    translation = make_crystal_problem("line", off_mask=True)
    tables = crystal_tables_of(translation.problem.route)
    assert tables is not None
    shape = translation.problem.shape
    rng = np.random.default_rng(OFF_MASK_SEED)
    state = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    allowed = (
        np.asarray(tables.admitted) & np.asarray(tables.product_box, bool)[:, None]
    )
    state = np.where(allowed[:, None, :], state, 0.0)
    weights = np.asarray(tables.column_weight)[:, None, None] * energy_weights(
        GRID.n_omega, GRID.dt, kind="field"
    )
    energy = K * float(np.sum(weights * np.abs(state) ** 2))
    state *= math.sqrt(OFF_MASK_ENERGY / energy)
    state.setflags(write=False)
    return state


OFF_MASK_ENERGY = CUTOFF_LAUNCH_ENERGY["line"]
"""The off-mask row's launch energy, J/m: the off-mask line launch's."""


def off_mask_built() -> Built:
    """Return the off-mask line problem launched from :func:`off_mask_state`.

    ``crystal_cases.make_crystal_problem("line", off_mask=True)``: the 16-sample line
    of 5 um whose steep columns are evanescent or beyond the cutoff, in the crystal
    whose optic axis lies along laboratory x, its eight fixed steps, its launch
    replaced by the white state on M, in node chunks of
    :data:`crystal_rows.NODE_CHUNK`; ``energy`` and ``mask_shares`` asked.
    """
    translation = make_crystal_problem("line", off_mask=True)
    problem = translation.problem
    launched = dataclasses.replace(
        problem, initial=dataclasses.replace(problem.initial, field0=off_mask_state())
    )
    request = translation.request.for_run(stats=StatsSpec(names=OFF_MASK_STATISTICS))
    return Built(
        launched,
        request,
        GRID,
        options=ExecutionOptions(node_chunk=crystal_rows.NODE_CHUNK),
    )


BOUND_NOTE = (
    "Field rungs: the crystal rows' bound (crystal_rows.field_bound) at the row's own "
    "step count. Statistics: absolute, each from its rung's field bound "
    "(remaining_rule), the largest over the states that rung compares (the launch "
    "alone at the launch rung, else the launch and every step): a sup movement of "
    "each analytic signal, e r(T) with r(T) = (1/n_t) sum f_b |T_b| (over N at the "
    "nodes and the axis), plus 32 eps per transform level in norm and native's F_H "
    "rounding, carried through Re(E H*) to the peak; the per-bin form for the "
    "on-axis spectrum; the fluence's sup movement through the moments and the ring "
    "crossings for the widths; a pointwise bound on the polarisation, the whole "
    "volume's norm and the ratio form for mask_shares."
)


STRUCTURAL = (
    "Faults no row moves, carried by structural tests (figures: the fault's largest "
    "movement in bounds over the remaining rows, on the reference): on-axis weights "
    "conjugated (at most 1e-4; the weights are real), "
    "CrystalRealSpace.TheAxisWeightsAreNotConjugated; the on-axis spectrum with the "
    "density at the end bins (at most 8e-5; F_E is zero there), "
    "CrystalRealSpace.TheOnAxisSpectrumWeighsTheEndBinsByTheBinWeights; the fluence "
    "on the fine time step (at most 8e-5; the widths are scale-free), "
    "test_the_fluence_the_widths_read_is_dt_times_the_sum_of_the_intensity; the peak "
    "read at the brightest-fluence node (at most 8e-5), "
    "CrystalRealSpace.ThePeakIsTakenOverEveryNode. The forward temporal transform "
    "moves nothing (at most 1.3e-4, rounding): no flux of a real field can show it."
)
"""What no remaining row carries, and the tests that do (each row's note)."""

TOTAL_ELSEWHERE = (
    "the total as the peak of the branch sum and the analytic flux for the total "
    "({figures}): the 37 x 42 driver row (5.4e5, 5.3e5), "
    "CrystalTimeDomain.TheTotalIsTheFluxOfTheSummedField"
)

MASK_ELSEWHERE = (
    "the mask split on and off by the band and the in-band sums taken per node "
    "({figures}): the off-mask row (9.6e7, 7.7e7), "
    "test_an_off_mask_sample_is_counted_off_the_mask, "
    "test_the_in_band_sums_are_taken_after_the_transverse_transform"
)

SPLIT_ELSEWHERE = (
    "the temporal window left out of the mask sums and the highest active bin "
    "counted above the band ({figures}): the split row (3.6e6, 3.6e6), "
    "test_the_temporal_window_enters_the_mask_sums, "
    "test_the_highest_active_bin_is_in_band"
)

ABOVE_ELSEWHERE = (
    "the above-band sum stopped at the coarse grid's top ({figure}): the off-mask row "
    "(6.3e7) and the plane wave (8.8e6), CrystalMask.AboveRunsToTheFineGridSTop"
)

TRANSVERSE_ELSEWHERE = (
    "{which} ({figures}): the 9 x 12 row ({carried}), "
    "CrystalRealSpace.TheTransverseTransformRunsBackward, "
    "CrystalRealSpace.TheAxisIsTheInterpolantNotTheNearestNode, "
    "CrystalRealSpace.TheGridIsXFastest"
)


def unguarded_note(*elsewhere: str) -> str:
    """Return a row's note on the faults it does not guard: :data:`STRUCTURAL`, then
    each fault under a thousand bounds on the row with the row or test carrying it."""
    if not elsewhere:
        return STRUCTURAL
    return f"{STRUCTURAL} Under a thousand bounds here, carried elsewhere: " + (
        "; ".join(elsewhere) + "."
    )


def _remaining_row(row: Row, note: str) -> Row:
    """Return a statistics row compared by :func:`remaining_rule`, its build named."""
    return dataclasses.replace(
        row,
        build=partial(named, row.build, row.id),
        every_statistic=remaining_rule,
        bound_note=f"{BOUND_NOTE} {note}",
    )


def _row(
    case: Any,
    *,
    name: str,
    features: str,
    why: str,
    driver: bool = False,
    medium: bool = False,
    switch_off: Callable[[Any], Any] = crystal_rows.without_quadratic,
    premises: Callable[[Built], bool] | None = None,
    unguarded: str,
) -> Row:
    row = rows.statistics_row(
        case,
        name=name,
        features=features,
        why=why,
        switch_off=switch_off,
        note=(),
        driver=driver,
        medium=medium,
        premises=premises,
    )
    return _remaining_row(row, unguarded)


def off_mask_premises(built: Built) -> bool:
    """The off-mask row holds in-band samples off M, a quadratic tensor and no Kerr
    term, and launches the white state."""
    tables = tables_of(built)
    off = ~np.asarray(tables.admitted) & np.asarray(built.grid.active_mask)[None, :]
    return bool(
        np.any(off)
        and np.any(np.asarray(tables.d_lab))
        and tables.chi3 == 0.0
        and np.array_equal(built.problem.initial.field0, off_mask_state())
    )


OFF_MASK_NOTE = (
    "Asks energy and mask_shares alone: every time-domain and real-space fault is "
    "the other rows' (their notes). Every mask fault moves this row by at least "
    "2.5e6 bounds."
)
"""The off-mask row's note on the faults it does not guard."""


def off_mask_row() -> Row:
    """Return the off-mask line's row: ``energy`` and ``mask_shares`` at the backend."""
    row_id = "crystal off-mask line mask statistics"
    return Row(
        id=row_id,
        why="On the crystal off-mask line the mask diagnostic's off-mask class is the "
        "reference's: the one row with in-band polarisation off the mask.",
        axes={
            "route": "crystal line",
            "stepper": "rk",
            "response": "chi2",
            "features": "in-band samples off the mask, backend level (no driver)",
        },
        build=partial(named, off_mask_built, row_id),
        rungs={
            rung: partial(crystal_rows.field_bound, count)
            for rung, count in (("launch", 0), ("steps", 8))
        },
        switch_off=crystal_rows.without_quadratic,
        bound_note=f"{BOUND_NOTE} {OFF_MASK_NOTE}",
        expect={"": off_mask_premises},
        unguarded={"launch": rows.LAUNCH_UNGUARDED},
        metric="peak",
        every_statistic=remaining_rule,
        medium=True,
    )


@functools.cache
def remaining_rows() -> tuple[Row, ...]:
    """Return every remaining statistics row; never part of ``statistics_rows()``."""
    line = crystal_rows.variant("line", "chi2+kerr")
    plane_wave = tuple(name for name in REMAINING if name not in WIDTHS)
    return (
        _row(
            rows._asked(dataclasses.replace(line, fine_line=True), REMAINING),
            name="line driver remaining statistics",
            features="driver, chi(2) and Kerr, tilted beam, 64 columns in chunks of 7",
            why="On the crystal line the time-domain, real-space and mask statistics "
            "are the reference's through the driver, its run and its stored last "
            "plane.",
            driver=True,
            medium=True,
            unguarded=unguarded_note(
                TOTAL_ELSEWHERE.format(figures="1.2e-4, 7.6e-4"),
                TRANSVERSE_ELSEWHERE.format(
                    which="the forward transverse transform, the axis at the nearest "
                    "node and n_x and n_y swapped in the synthesis",
                    figures="3.3e-6, 1.4e-4, 3.3e-6",
                    carried="8.1e4, 1.0e10, 2.5e9",
                ),
                "the second moment about the window centre (1.0e3, at the guard): "
                "the 37 x 42 driver row (6.9e4), "
                "test_the_second_moment_is_taken_about_the_centroid",
                ABOVE_ELSEWHERE.format(figure="660"),
                MASK_ELSEWHERE.format(figures="5e-8, 7e-8"),
                SPLIT_ELSEWHERE.format(figures="7.8e-3, 7.5e-4"),
            ),
        ),
        _row(
            rows._asked(crystal_rows.variant("cartesian", "chi2+kerr"), REMAINING),
            name="cartesian 9x12 remaining statistics",
            features="n_x odd, n_x != n_y, tilted beam on both axes",
            why="On the crystal 9 x 12 plane the remaining statistics are the "
            "reference's, the axis between nodes along x.",
            medium=True,
            unguarded=unguarded_note(
                ABOVE_ELSEWHERE.format(figure="98"),
                MASK_ELSEWHERE.format(figures="4e-8, 4e-9"),
                SPLIT_ELSEWHERE.format(figures="0.010, 1.0e-3"),
            ),
        ),
        _row(
            rows._asked(rows.fine_cartesian(), REMAINING),
            name="cartesian 37x42 driver remaining statistics",
            features="driver, two displaced beams tilted apart, 37 x 42 columns in "
            "chunks of 11, two steps",
            why="On a crystal plane of two transverse axes with displaced beams the "
            "total flux, the axis and the widths are the reference's through the "
            "driver.",
            driver=True,
            medium=True,
            premises=rows.fine_cartesian_premises(rows.fine_cartesian()),
            unguarded=unguarded_note(
                "the forward transverse transform (13): the 9 x 12 row (8.1e4), "
                "CrystalRealSpace.TheTransverseTransformRunsBackward",
                ABOVE_ELSEWHERE.format(figure="420"),
                MASK_ELSEWHERE.format(figures="2e-9, 9e-10"),
                SPLIT_ELSEWHERE.format(figures="2.9e-4, 2.8e-5"),
            ),
        ),
        _row(
            rows._asked(
                crystal_rows.variant("plane_wave", "chi2+kerr", oversampling=4),
                plane_wave,
            ),
            name="plane wave remaining statistics n_to/n_t 4",
            features="n_to/n_t = 4, one column of weight 1",
            why="On the crystal plane wave with n_to/n_t = 4 every signal is packed "
            "at 1/n_t and the three peaks are one.",
            medium=True,
            unguarded=unguarded_note(
                "q negated in the magnetic map (0; q is zero on a plane wave): the "
                "split row (1.2e7)",
                "the window closed at its upper edge (1.3e-4; the edges fall between "
                "this grid's bins): the split row (1.4e11), "
                "CrystalTimeDomain.TheWindowGateIsHalfOpen",
                TOTAL_ELSEWHERE.format(figures="1.3e-4, 5.1e-5"),
                "the peak over time before the column sum and the column weight "
                "taken as 1 (1.3e-4 each; one column of weight 1): the 37 x 42 "
                "driver row (7.7e4, 1.4e24), "
                "CrystalTimeDomain.ThePeakIsTakenAfterTheColumnSum, "
                "CrystalTimeDomain.TheColumnWeightEntersPerMode",
                "every transverse fault (at most 8e-5; one node, no transverse "
                "transform): the line and Cartesian rows",
                "the below and above sums with the column weight (3.7e-7): the "
                "off-mask row (2.8e8) and every line and Cartesian row",
                MASK_ELSEWHERE.format(figures="4e-7, 4e-7"),
                SPLIT_ELSEWHERE.format(figures="1.6, 0.010"),
            ),
        ),
        _row(
            rows._asked(
                crystal_rows.temporal_variant(
                    "line", scheme="split_step", fine_line=True
                ),
                REMAINING,
                monitor=True,
            ),
            name="line temporal split remaining statistics",
            features="driver, temporal absorber split, monitor, 64 columns",
            why="On the crystal line under the split and its monitor the remaining "
            "statistics are the reference's through the driver.",
            driver=True,
            switch_off=crystal_rows.without_absorber,
            medium=True,
            unguarded=unguarded_note(
                TOTAL_ELSEWHERE.format(figures="5.7e-5, 0.017"),
                TRANSVERSE_ELSEWHERE.format(
                    which="the forward transverse transform, the axis at the nearest "
                    "node and n_x and n_y swapped in the synthesis",
                    figures="6.3e-6, 9.9e-5, 6.3e-6",
                    carried="8.1e4, 1.0e10, 2.5e9",
                ),
                "the peak over time before the column sum (5.7e-5): the 37 x 42 "
                "driver row (7.7e4), CrystalTimeDomain.ThePeakIsTakenAfterTheColumnSum",
                ABOVE_ELSEWHERE.format(figure="0.12"),
                MASK_ELSEWHERE.format(figures="4e-8, 3e-8"),
            ),
        ),
        off_mask_row(),
    )


# --- the structural premises' states --------------------------------------------------


def highest_bin_state(built: Built) -> np.ndarray:
    """Return unit amplitude at `built`'s highest active bin on branch 0 of every
    column, zero elsewhere: on a Kerr-only plane wave its polarisation has content at
    that bin, in band and on the mask, and at three times it, above the band."""
    top = int(np.flatnonzero(np.asarray(built.grid.active_mask))[-1])
    state = np.zeros(built.problem.shape, complex)
    state[:, 0, top] = 1.0
    return state


def two_node_intensity(n_t: int) -> np.ndarray:
    """Return an axial flux at two nodes over `n_t` samples, ``(2, n_t)``, whose
    brightest node in fluence is not its brightest in intensity.

    Node 0: a short bright pulse, 1 at one sample and 0.5 at its two neighbours
    (fluence 2 dt). Node 1: a long weak one, 0.25 over a quarter of the window
    (fluence ``n_t dt / 16``, 16 dt at ``n_t`` = 256). The peak over every node is 1;
    taken at the brightest-fluence node it is 0.25.
    """
    intensity = np.zeros((2, n_t))
    centre = n_t // 2
    intensity[0, centre - 1 : centre + 2] = (0.5, 1.0, 0.5)
    intensity[1, centre - n_t // 8 : centre + n_t // 8] = 0.25
    return intensity
