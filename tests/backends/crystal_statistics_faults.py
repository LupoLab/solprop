# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Faults a native crystal statistics build could hold, emulated on the reference.

Each fault of :data:`FAULTS` is one wrong line a native build of the crystal route's
whole-plane statistics, boundary monitor or absorbed-energy account could hold. It is
emulated by patching ``numpy_ref`` where that line would act, and measured on the
statistics rows (``backends.crystal_statistics_rows``) in units of the bound the
native comparison uses, so that before the fault is planted in the native code the
row, rung and statistic that must fail, and by how much, are known, and no row is
vacuous.

**Where each fault is patched.** The reference's own functions, never a rewrite of
what they compute:

- a statistic's fault (``S``, ``P``) replaces a function of
  :mod:`solprop.backends.crystal_statistics` that :func:`collect_crystal
  <solprop.backends.crystal_statistics.collect_crystal>` calls (the whole-plane pass,
  the absorbed power, the margin share, or the module's view of the temporal weights
  and density), wrapping it so that its input or its output carries the fault;
- a monitor fault (``M``, ``Q``, ``O``) replaces the monitor's power, split sums or
  occupancy with :func:`monitor_power`, :func:`split_sums` or :func:`occupancy`,
  ports of the reference's that are its arithmetic without the fault (asserted);
  since native forms ``analytic_flux`` from the monitor's power, ``eps0 c max_t P``
  of the port's power stands for that statistic (within a thousandth of its bound of
  the reference's without a fault: asserted);
- an account fault (``L``, ``N``) replaces a method of one reference workspace (its
  powers, its step's hold, its load, its split, or its crystal pass's term) and runs
  the row's schedule.

**The measure.** A statistic's movement is ``max |faulty - reference|`` over its
elements over the rule's bound at the rung (``statistic_rule`` under
``crystal_rows.field_bound`` at the rung's step count), what the ladder's absolute
comparison reads; the monitor's reading and split sums are measured against
``monitor_bound``, the occupancy against :func:`occupancy_bound`. Each figure in
:data:`FAULTS` is floored. A fault measured as exactly zero is measured with its
patch shown to act (its calls counted).

**What the steps rung does not carry.** The ladder's ``steps`` rung runs without the
row's monitor, so a fault of the monitor's reading, split sums or occupancy reaches a
row only through ``analytic_flux``; the rest is measured on the reference's states by
direct calls, which a native test of the monitor's power or record reproduces. The
``run`` and ``last_plane`` rungs of the rows built through the driver compare the
statistics only (the driver's output holds no monitor reading), so of the monitor's
faults they carry those that move ``analytic_flux``: on ``last_plane`` by the
``steps`` rung's figure, on ``run`` by as much or more (:func:`driver_departures`).
Each entry of :data:`FAULTS` names the paths that catch it (:data:`Path`), and
:func:`direct` gives a native test of the monitor the reference's side of the
``direct`` path: the states, the reference's results and the bound.
"""

import contextlib
import copy
import dataclasses
import math
from collections.abc import Callable, Iterator, Mapping
from typing import Any, Literal, NamedTuple
from unittest import mock

import numpy as np

import parity_ladder
from backends import crystal_remaining_rows, crystal_rows
from backends import crystal_statistics_rows as rows
from bounds import gamma
from parity_ladder import Built, Statistic
from sessions.runs import run as session_run
from solprop import fourier
from solprop.backends import crystal_statistics
from solprop.backends.numpy_ref import NumpyRefBackend
from solprop.boundaries import SPLIT_RATE_BUCKETS
from solprop.constants import EPS0, C
from solprop.exceptions import BackendError
from solprop.stats import StatsSpec

# --- the reference's functions, before any patch --------------------------------------

_WHOLE_PLANE = crystal_statistics._whole_plane
_TIME_DOMAIN = crystal_statistics._time_domain
_ABSORBED_POWER = crystal_statistics._absorbed_power
_MARGIN_SHARE = crystal_statistics._product_margin_share
MONITOR_POWER = crystal_statistics.crystal_monitor_power
SPLIT_SUMS = crystal_statistics.crystal_split_sums


class _Replaced:
    """An object that reads as `base` but for the attributes given."""

    def __init__(self, base: object, **replaced: object) -> None:
        self._base = base
        self.__dict__.update(replaced)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)


def _with_fields(base: Any, **replaced: object) -> Any:
    """A shallow copy of the dataclass `base` with the fields given set, not checked
    again (a fault's field need not pass the class's own validation), so that it is
    still of `base`'s class where the collector's signatures are checked."""
    copied = copy.copy(base)
    for name, value in replaced.items():
        object.__setattr__(copied, name, value)
    return copied


class Fired:
    """Count how many times a fault's patch acted."""

    def __init__(self) -> None:
        self.calls = 0

    def __call__(self) -> None:
        self.calls += 1


def tables_of(built: Built) -> Any:
    """Return the row's crystal tables."""
    tables = built.problem.route.tables  # pyright: ignore[reportAttributeAccessIssue]
    assert tables is not None
    return tables


def _chunk(built: Built) -> int:
    """Return the row's node chunk: the columns a native pass holds at once."""
    if built.options is None or built.options.node_chunk is None:
        return crystal_rows.NODE_CHUNK
    return int(built.options.node_chunk)


# --- the monitor's power, split sums and occupancy, ported ----------------------------


def monitor_power(
    state: np.ndarray,
    columns: np.ndarray,
    n_t: int,
    *,
    chunk: int = 64,
    real: bool = False,
    last: float = 1.0,
    half: float = 0.5,
    pack: float = 1.0,
    forward: bool = False,
    tail: bool = True,
) -> np.ndarray:
    """Return the crystal monitor's power ``P(t)``, with one fault if asked.

    Without a switch, ``crystal_statistics.crystal_monitor_power`` operation for
    operation (bit for bit at its chunk of 64: asserted): per chunk of columns the
    stored spectrum times 1 at the zero and Nyquist bins and 2 between,
    ``numpy.fft.ifft`` on ``n_t`` samples, ``P += 0.5 sum_c w_c |z|^2``. The
    switches: `real`, the real signal's instantaneous power ``sum_c w_c x^2`` with
    ``x = irfft(a, n_t)``, the other routes' monitor (M1, Q1); `last`, the Nyquist
    bin's factor (M2: 2); `half`, the factor before the sum (M3: 1); `pack`, a scale
    of the analytic signal (M4: ``n_t / n_to``, a pack at ``1 / n_to``); `forward`,
    the forward transform over ``n_t`` (M6: ``P`` at ``-t``); `tail` False, the last
    chunk left out when it is shorter than `chunk` (M7, at the native node chunk).
    """
    values = np.asarray(state, dtype=np.complex128)
    factor = np.full(values.shape[-1], 2.0)
    factor[0] = 1.0
    factor[-1] = last
    power = np.zeros(n_t)
    n_columns = values.shape[0]
    stop = n_columns if tail else n_columns - n_columns % chunk
    for start in range(0, stop, chunk):
        block = slice(start, min(start + chunk, stop))
        if real:
            signal = np.fft.irfft(values[block], n=n_t, axis=-1)
            power += np.einsum("c,cjt->t", columns[block], signal**2)
            continue
        if forward:
            analytic = np.fft.fft(values[block] * factor, n=n_t, axis=-1) / n_t
        else:
            analytic = np.fft.ifft(values[block] * factor, n=n_t, axis=-1)
        if pack != 1.0:
            analytic = analytic * pack
        density = analytic.real**2 + analytic.imag**2
        power += half * np.einsum("c,cjt->t", columns[block], density)
    return power


PowerOf = Callable[[np.ndarray, np.ndarray, int], np.ndarray]
"""A monitor's power: ``(state, columns, n_t) -> P(t)``."""


def split_sums(
    monitor: Any,
    state: np.ndarray,
    step: float,
    *,
    power: PowerOf = MONITOR_POWER,
    half: float = 0.5,
    rate: np.ndarray | None = None,
    linear: bool = False,
) -> np.ndarray:
    """Return a split's sums ``[taken, sum found, found's three regions]``, one fault.

    Without a switch, ``crystal_statistics.crystal_split_sums`` operation for
    operation (bit for bit: asserted): ``rate = monitor.weights[3]``, ``taken = P @
    -expm1(-rate dz)``, ``found = P exp(-0.5 rate dz)``. The switches: `power`, the
    power read (Q1: the real signal's); `half`, the found's factor of ``rate dz``
    (Q3: 1); `rate`, another rate (Q4: the field rate, half the power rate, or the
    problem's coarse rate); `linear`, ``taken = P @ (rate dz)`` (Q5).
    """
    assert monitor.columns is not None
    values = power(state, monitor.columns, monitor.weights.shape[1])
    used = monitor.weights[3] if rate is None else rate
    taken = values @ (used * step) if linear else values @ -np.expm1(-used * step)
    found = values * np.exp(-half * used * step)
    return np.concatenate([[taken, found.sum()], monitor.weights[:3] @ found])


def occupancy(
    buckets: np.ndarray,
    state: np.ndarray,
    columns: np.ndarray,
    *,
    unit: bool = False,
    weights: np.ndarray | None = None,
    flat: bool = False,
    branches: tuple[int, ...] = (0, 1),
) -> np.ndarray:
    """Return a state's energy per walk-off bucket, with one fault if asked.

    Without a switch, ``SplitCrossing.occupancy``'s sums in another order (within
    ``gamma`` of it: asserted): ``w_c sum_j |a_j|^2`` per ``(mode, omega)`` into the
    bucket ``buckets[mode, omega]``, no frequency weight, ``SPLIT_RATE_BUCKETS``
    buckets. The switches: `unit`, no column weight (O1); `weights`, a weight per bin
    (O2: the energy weights); `flat`, each branch's samples binned with the bucket row
    of their flat column ``2 mode + branch`` read as a mode, modulo ``n_modes`` (O3);
    `branches`, the branches summed (O4: one).
    """
    n_modes, _, n_omega = state.shape
    table = np.broadcast_to(np.asarray(buckets), (n_modes, n_omega))
    weight = np.ones(n_modes) if unit else np.asarray(columns, dtype=float)
    total = np.zeros(SPLIT_RATE_BUCKETS)
    for branch in branches:
        energy = weight[:, None] * np.abs(state[:, branch]) ** 2
        if weights is not None:
            energy = energy * weights
        rows_of = table[(2 * np.arange(n_modes) + branch) % n_modes] if flat else table
        total += np.bincount(
            rows_of.ravel(), energy.ravel(), minlength=SPLIT_RATE_BUCKETS
        )
    return total


# --- bounds ---------------------------------------------------------------------------

Rung = Literal["launch", "steps"]


def _cached(built: Built, key: str, make: Callable[[], float]) -> float:
    """Return a number kept in ``built.readings`` under `key`, made once."""
    key = f"faults: {key}"
    if key not in built.readings:
        built.readings[key] = make()
    return built.readings[key]


def _steps_bound(built: Built) -> float:
    """Return the row's field bound at the end of its steps."""
    return crystal_rows.field_bound(len(rows.reference_states(built).steps), built)


def rung_bound(built: Built, name: str, rung: Rung) -> float:
    """Return the rule's bound of statistic `name` at `rung`."""

    def make() -> float:
        field = crystal_rows.field_bound(0, built) if rung == "launch" else None
        bound = _steps_bound(built) if field is None else field
        return rows.statistic_rule(built, name, bound).bound

    return _cached(built, f"bound of {name} at {rung}", make)


def invisible(built: Built, name: str) -> float:
    """Return how far rounding alone may move statistic `name` at the end of the
    steps, in bounds: the rule's bound with no field movement (its rounding and
    transform-chain terms, :func:`rows.statistic_rule` at a field bound of 0) over its
    bound at the steps. A fault invisible only to rounding on a row moves it by less.
    """
    zero = rows.statistic_rule(built, name, 0.0).bound
    return zero / rung_bound(built, name, "steps")


def monitor_bound(built: Built) -> float:
    """Return ``monitor_bound`` under the field bound at the end of the steps."""
    return _cached(
        built, "monitor bound", lambda: rows.monitor_bound(built, _steps_bound(built))
    )


def occupancy_bound(built: Built, field_bound: float) -> float:
    """Return how far a bucket's occupancy can move under the field bound.

    A bucket's occupancy is ``sum w_c sum_j |a_j|^2`` over its samples ``(mode,
    omega)``, no frequency weight. A state within ``e = field_bound max |a|`` at every
    sample moves each term by at most ``w_c e (2 |a| + e)`` (the energy's per-sample
    form, ``crystal_statistics_rows``), so a bucket by at most that summed over its
    samples. The largest over the buckets and over the states a reading reads (the
    launch and every finished state), plus ``gamma(n_modes 2 n_omega)`` times the
    whole occupancy for the sums' order. V^2/m^2 times the column weight.
    """
    states = rows.reference_states(built)
    crossing = built.problem.split_crossing
    assert crossing is not None, "the row has no split crossing"
    columns = np.asarray(tables_of(built).column_weight, dtype=float)
    n_modes, _, n_omega = built.problem.shape
    table = np.broadcast_to(np.asarray(crossing.buckets), (n_modes, n_omega))
    rounding = gamma(int(np.prod(built.problem.shape)))
    worst = 0.0
    for state in (states.launch, *(step.finished for step in states.steps)):
        magnitude = np.abs(state)
        spread = field_bound * float(magnitude.max())
        moved = columns[:, None] * np.sum(spread * (2.0 * magnitude + spread), axis=1)
        per_bucket = np.bincount(table.ravel(), moved.ravel(), minlength=1)
        whole = float(np.sum(crossing.occupancy(state, columns)))
        worst = max(worst, float(per_bucket.max()) + rounding * whole)
    return worst


# --- statistics' faults: patches of the collector -------------------------------------

Replacements = dict[str, object]
"""Attributes of ``solprop.backends.crystal_statistics`` and what replaces them."""


def _whole_plane(
    fired: Fired,
    *,
    spec: Callable[[Any], Any] | None = None,
    state: Callable[[np.ndarray], np.ndarray] | None = None,
    grid: Callable[[Any], Any] | None = None,
    tables: Callable[[Any], Any] | None = None,
    out: Callable[[dict], dict] | None = None,
) -> Callable[..., dict]:
    """Return the whole-plane pass with its inputs or output changed."""

    def whole_plane(spec_, state_, grid_, tables_, node_chunk):
        fired()
        values = _WHOLE_PLANE(
            spec_ if spec is None else spec(spec_),
            state_ if state is None else state(state_),
            grid_ if grid is None else grid(grid_),
            tables_ if tables is None else tables(tables_),
            node_chunk,
        )
        return values if out is None else out(values)

    return whole_plane


def _per_state(
    original: Callable[..., np.ndarray],
    fired: Fired,
    *,
    state: Callable[[np.ndarray], np.ndarray] | None = None,
    tables: Callable[[Any], Any] | None = None,
    out: Callable[[np.ndarray], np.ndarray] | None = None,
) -> Callable[..., np.ndarray]:
    """Return ``_absorbed_power`` or ``_product_margin_share`` with a change."""

    def changed(state_, grid_, tables_, node_chunk):
        fired()
        value = original(
            state_ if state is None else state(state_),
            grid_,
            tables_ if tables is None else tables(tables_),
            node_chunk,
        )
        return value if out is None else out(value)

    return changed


def _unit_columns(tables: Any) -> Any:
    return _with_fields(tables, column_weight=np.ones_like(tables.column_weight))


def _swapped(state: np.ndarray) -> np.ndarray:
    return state[:, ::-1]


def _flat_layout(state: np.ndarray) -> np.ndarray:
    """The state's flat columns (``2 mode + branch``) read branch-major."""
    n_modes, n_branches, n_omega = state.shape
    return state.reshape(n_branches, n_modes, n_omega).transpose(1, 0, 2)


def _weights_with(
    change: Callable[[np.ndarray, Any], np.ndarray], fired: Fired
) -> Replacements:
    """Return ``fourier`` with its energy weights changed by `change`."""

    def energy_weights(n_omega, dt, kind):
        fired()
        return change(fourier.energy_weights(n_omega, dt, kind=kind), dt)

    return {"fourier": _Replaced(fourier, energy_weights=energy_weights)}


def _ends_four(weights: np.ndarray, _: Any) -> np.ndarray:
    changed = weights.copy()
    changed[0], changed[-1] = 4.0 * weights[0], 4.0 * weights[-1]
    return changed


def _density_end_rule(fired: Fired) -> Replacements:
    def spectral_density(spectrum, dt, *, kind):
        fired()
        value = fourier.spectral_density(spectrum, dt, kind=kind).copy()
        value[0] *= 0.25
        value[-1] *= 0.25
        return value

    return {"fourier": _Replaced(fourier, spectral_density=spectral_density)}


def _closed(edges: np.ndarray, columns: tuple[int, ...]) -> np.ndarray:
    """`edges` with the given columns moved one ulp up: ``x < hi`` reads ``x <= hi``."""
    changed = np.array(edges, dtype=float)
    for column in columns:
        changed[:, column] = np.nextafter(changed[:, column], np.inf)
    return changed


def _spec_with(**arrays: Callable[[np.ndarray], np.ndarray]):
    def change(spec: StatsSpec) -> StatsSpec:
        return dataclasses.replace(
            spec, **{name: make(getattr(spec, name)) for name, make in arrays.items()}
        )

    return change


def _branch_major(values: dict) -> dict:
    if "energy_window" in values:
        windows = values["energy_window"]
        values = values | {"energy_window": windows.T.reshape(windows.shape)}
    return values


def _evanescent_once(value: np.ndarray) -> np.ndarray:
    changed = value.copy()
    changed[2] *= 0.5
    return changed


def _statistic_faults() -> dict[str, Callable[[Built, Fired], Replacements]]:
    """Each whole-plane statistic's fault: the collector's functions it replaces."""

    def tables_change(**change: Callable[[Any], Any]):
        return lambda tables: _with_fields(
            tables,
            **{name: make(getattr(tables, name)) for name, make in change.items()},
        )

    return {
        "S1": lambda built, fired: {
            "_whole_plane": _whole_plane(fired, tables=_unit_columns),
            "_product_margin_share": _per_state(
                _MARGIN_SHARE, fired, tables=_unit_columns
            ),
        },
        "S2": lambda built, fired: _weights_with(_ends_four, fired),
        "S3": lambda built, fired: _weights_with(lambda w, _: 0.5 * w, fired),
        "S4": lambda built, fired: _weights_with(
            lambda w, _: (built.grid.n_t / built.problem.grids.n_to) * w, fired
        ),
        "S6": lambda built, fired: {
            "_whole_plane": _whole_plane(fired, state=_swapped),
            "_product_margin_share": _per_state(_MARGIN_SHARE, fired, state=_swapped),
        },
        "S7": lambda built, fired: {
            "_whole_plane": _whole_plane(fired, state=_flat_layout),
            "_product_margin_share": _per_state(
                _MARGIN_SHARE, fired, state=_flat_layout
            ),
            "_absorbed_power": _per_state(_ABSORBED_POWER, fired, state=_flat_layout),
        },
        "S8": lambda built, fired: {
            "_whole_plane": _whole_plane(
                fired, spec=_spec_with(energy_windows=lambda w: _closed(w, (1,)))
            )
        },
        "S9": lambda built, fired: {
            "_whole_plane": _whole_plane(
                fired,
                grid=lambda grid: _with_fields(
                    grid, omega=np.roll(np.asarray(grid.omega), 1)
                ),
            )
        },
        "S10a": lambda built, fired: {
            "_whole_plane": _whole_plane(fired, tables=tables_change(q=lambda q: -q))
        },
        "S10b": lambda built, fired: {
            "_whole_plane": _whole_plane(
                fired, tables=tables_change(q=lambda q: np.asarray(q)[:, ::-1])
            )
        },
        "S11": lambda built, fired: _density_end_rule(fired),
        "S12": lambda built, fired: {
            "_whole_plane": _whole_plane(
                fired, spec=_spec_with(spectral_regions=lambda r: _closed(r, (1, 3)))
            )
        },
        "S13": lambda built, fired: {
            "_whole_plane": _whole_plane(fired, out=_branch_major)
        },
        "P1": lambda built, fired: {
            "_absorbed_power": _per_state(
                _ABSORBED_POWER,
                fired,
                tables=tables_change(spectral_rate=lambda r: 0.5 * np.asarray(r)),
            )
        },
        "P2": lambda built, fired: {
            "_absorbed_power": _per_state(
                _ABSORBED_POWER,
                fired,
                tables=tables_change(transverse_rate=lambda r: np.asarray(r)[::-1]),
            )
        },
        "P3": lambda built, fired: {
            "_absorbed_power": _per_state(_ABSORBED_POWER, fired, tables=_unit_columns)
        },
        "P4": lambda built, fired: {
            "_absorbed_power": _per_state(_ABSORBED_POWER, fired, out=_evanescent_once)
        },
    }


# --- the monitor's faults -------------------------------------------------------------


class MonitorFault(NamedTuple):
    """A fault of the monitor's pass: its power, its split sums, ``analytic_flux``."""

    power: Callable[[Built], PowerOf]
    """The power the faulty pass forms, for a row."""
    sums: Callable[[Built, PowerOf], Callable[..., np.ndarray]] | None = None
    """The faulty split sums ``(monitor, before, after, dz)``, given the power; the
    reference's of that power when ``None``."""
    flux: float = EPS0 * C
    """The factor of ``max_t P`` that makes ``analytic_flux``."""


def _power(**switches: Any) -> Callable[[Built], PowerOf]:
    def make(built: Built) -> PowerOf:
        return lambda state, columns, n_t: monitor_power(
            state, columns, n_t, **switches
        )

    return make


def _native_tail(built: Built) -> PowerOf:
    chunk = _chunk(built)
    return lambda state, columns, n_t: monitor_power(
        state, columns, n_t, chunk=chunk, tail=False
    )


def _native_pack(built: Built) -> PowerOf:
    pack = built.grid.n_t / built.problem.grids.n_to
    return lambda state, columns, n_t: monitor_power(state, columns, n_t, pack=pack)


def _sums(**switches: Any):
    def make(built: Built, power: PowerOf):
        given = dict(switches)
        if given.pop("problem_rate", False):
            given["rate"] = np.asarray(built.problem.responses.temporal_absorber)
        return lambda monitor, before, after, dz: split_sums(
            monitor, before, dz, power=power, **given
        )

    return make


def _field_rate(built: Built, power: PowerOf):
    return lambda monitor, before, after, dz: split_sums(
        monitor, before, dz, power=power, rate=0.5 * monitor.weights[3]
    )


def _after_split(built: Built, power: PowerOf):
    return lambda monitor, before, after, dz: split_sums(
        monitor, after, dz, power=power
    )


def _real_sums(built: Built, power: PowerOf):
    real = _power(real=True)(built)
    return lambda monitor, before, after, dz: split_sums(
        monitor, before, dz, power=real
    )


MONITOR_FAULTS: Mapping[str, MonitorFault] = {
    "none": MonitorFault(_power()),
    "M1": MonitorFault(_power(real=True)),
    "M2": MonitorFault(_power(last=2.0)),
    "M3": MonitorFault(_power(half=1.0)),
    "M4": MonitorFault(_native_pack),
    "M5a": MonitorFault(_power(), flux=1.0),
    "M5b": MonitorFault(_power(), flux=0.5 * EPS0 * C),
    "M6": MonitorFault(_power(forward=True)),
    "M7": MonitorFault(_native_tail),
    "Q1": MonitorFault(_power(), _real_sums),
    "Q2": MonitorFault(_power(), _after_split),
    "Q3": MonitorFault(_power(), _sums(half=1.0)),
    "Q4a": MonitorFault(_power(), _field_rate),
    "Q4b": MonitorFault(_power(), _sums(problem_rate=True)),
    "Q5": MonitorFault(_power(), _sums(linear=True)),
}
"""The monitor's faults; ``"none"`` is the native design without a fault."""


def _flux_replacements(built: Built, fault: MonitorFault, fired: Fired) -> Replacements:
    """The collector with the monitor's faulty power and ``analytic_flux`` from it."""
    power = fault.power(built)

    def crystal_monitor_power(state, columns, n_t, *, chunk=64):
        del chunk  # The port's own chunk stands for native's.
        fired()
        return power(state, columns, n_t)

    def time_domain(names, energy_windows, state, **keywords):
        values = _TIME_DOMAIN(names, energy_windows, state, **keywords)
        if "analytic_flux" in values:
            tables = keywords["tables"]
            peak = np.max(
                crystal_monitor_power(state, tables.column_weight, keywords["grid"].n_t)
            )
            values["analytic_flux"] = np.asarray(fault.flux * peak)
        return values

    return {"crystal_monitor_power": crystal_monitor_power, "_time_domain": time_domain}


# --- measuring a statistic's fault ----------------------------------------------------


class Measured(NamedTuple):
    """A fault's movements on one row, in bounds, and how often its patch acted."""

    factors: dict[str, float]
    """Keyed ``"<rung or reading> <name>"``: the largest movement over the elements
    (and the states or steps of the reading) over the bound."""
    calls: int


def _spec(built: Built) -> StatsSpec:
    """The row's statistics but the account, which is not a function of one state."""
    spec = built.run_request.observation.stats
    names = tuple(name for name in spec.names if name != "absorbed_energy")
    return dataclasses.replace(spec, names=names)


def collect(built: Built, state: np.ndarray) -> dict[str, np.ndarray]:
    """Return the reference collector's statistics of `state`, the account aside."""
    return crystal_statistics.collect_crystal(
        _spec(built),
        state,
        0.0,
        grid=built.grid,
        problem=built.problem,
        tables=tables_of(built),
        node_chunk=_chunk(built),
        mask_warning=None,
    )


@contextlib.contextmanager
def patched(replacements: Replacements) -> Iterator[None]:
    """Replace attributes of ``solprop.backends.crystal_statistics`` for a while."""
    with contextlib.ExitStack() as stack:
        for name, value in replacements.items():
            stack.enter_context(mock.patch.object(crystal_statistics, name, value))
        yield


def _rung_states(built: Built) -> dict[Rung, np.ndarray]:
    states = rows.reference_states(built)
    return {"launch": states.launch, "steps": states.steps[-1].finished}


def _statistic_departures(built: Built, replacements: Replacements) -> dict[str, float]:
    """Each statistic's movement in bounds at the launch and the end of the steps."""
    factors: dict[str, float] = {}
    for rung, state in _rung_states(built).items():
        expected = collect(built, state)
        with patched(replacements):
            found = collect(built, state)
        for name, value in expected.items():
            moved = float(np.max(np.abs(np.asarray(found[name]) - value)))
            factors[f"{rung} {name}"] = moved / rung_bound(built, name, rung)
    return factors


def measure_statistic(fault: str, built: Built) -> Measured:
    """Measure a whole-plane statistic's fault (``S``, ``P``) on a row."""
    fired = Fired()
    replacements = _statistic_faults()[fault](built, fired)
    return Measured(_statistic_departures(built, replacements), fired.calls)


def measure_flux(fault: str, built: Built) -> Measured:
    """Measure a monitor fault on the row's ``analytic_flux`` (and nothing else)."""
    fired = Fired()
    replacements = _flux_replacements(built, MONITOR_FAULTS[fault], fired)
    factors = _statistic_departures(built, replacements)
    flux = {key: value for key, value in factors.items() if "analytic_flux" in key}
    assert all(value == 0.0 for key, value in factors.items() if key not in flux)
    return Measured(flux, fired.calls)


_READING = ("total", "low", "high", "collar", "rate")
_SPLIT = ("taken", "found", "found low", "found high", "found collar")


def measure_monitor(fault: str, built: Built) -> Measured:
    """Measure a monitor fault on the reading and the split sums, by direct calls.

    The reading (``sum_t P`` and the four regions ``weights @ P``) at the launch and
    at every finished state, the split sums at every split from the state before it
    (or, for the fault that reads after it, the state after): the largest movement
    of each entry over them, over ``monitor_bound``. The row's own monitor.
    """
    monitor = built.run_request.boundary.monitor
    assert monitor is not None, "the row has no monitor"
    states = rows.reference_states(built)
    chosen = MONITOR_FAULTS[fault]
    power = chosen.power(built)
    fired = Fired()

    def counted(state, columns, n_t):
        fired()
        return power(state, columns, n_t)

    sums = (
        (
            lambda monitor, before, after, dz: split_sums(
                monitor, before, dz, power=counted
            )
        )
        if chosen.sums is None
        else chosen.sums(built, counted)
    )
    moved = dict.fromkeys((*_READING, *_SPLIT), 0.0)
    columns, n_t = monitor.columns, monitor.weights.shape[1]
    assert columns is not None
    for state in (states.launch, *(step.finished for step in states.steps)):
        expected, found = (
            MONITOR_POWER(state, columns, n_t),
            counted(state, columns, n_t),
        )
        pairs = zip(
            _READING,
            (expected.sum(), *(monitor.weights @ expected)),
            (found.sum(), *(monitor.weights @ found)),
            strict=True,
        )
        for key, before, after in pairs:
            moved[key] = max(moved[key], abs(after - before))
    if monitor.split:
        for (before, after), step in zip(states.splits, states.steps, strict=True):
            expected = SPLIT_SUMS(monitor, before, step.dz)
            found = sums(monitor, before, after, step.dz)
            for key, one, other in zip(_SPLIT, expected, found, strict=True):
                moved[key] = max(moved[key], abs(other - one))
    bound = monitor_bound(built)
    keys = _READING + (_SPLIT if monitor.split else ())
    return Measured({f"monitor {key}": moved[key] / bound for key in keys}, fired.calls)


OCCUPANCY_FAULTS: Mapping[str, Callable[[Built], dict[str, Any]]] = {
    "none": lambda built: {},
    "O1": lambda built: {"unit": True},
    "O2": lambda built: {
        "weights": fourier.energy_weights(
            built.grid.n_omega, built.grid.dt, kind="field"
        )
    },
    "O3": lambda built: {"flat": True},
    "O4": lambda built: {"branches": (0,)},
}
"""The occupancy's faults, as switches of :func:`occupancy`."""


def measure_occupancy(fault: str, built: Built) -> Measured:
    """Measure an occupancy fault at the launch and every finished state, by direct
    calls, against ``SplitCrossing.occupancy`` with the monitor's columns, over
    :func:`occupancy_bound`."""
    monitor = built.run_request.boundary.monitor
    crossing = built.problem.split_crossing
    assert monitor is not None and crossing is not None
    assert monitor.columns is not None
    states = rows.reference_states(built)
    switches = OCCUPANCY_FAULTS[fault](built)
    moved, calls = 0.0, 0
    for state in (states.launch, *(step.finished for step in states.steps)):
        expected = crossing.occupancy(state, monitor.columns)
        found = occupancy(crossing.buckets, state, monitor.columns, **switches)
        calls += 1
        moved = max(moved, float(np.max(np.abs(found - expected))))
    bound = _cached(
        built,
        "occupancy bound",
        lambda: occupancy_bound(built, _steps_bound(built)),
    )
    return Measured({"monitor occupancy": moved / bound}, calls)


# --- the account's faults: patches of one workspace -----------------------------------

Patch = Callable[[Any, Fired], None]
"""A change to one reference workspace."""


def _hold(change: Callable[..., tuple]) -> Patch:
    """Change the arguments the workspace's step hold is given."""

    def patch(workspace: Any, fired: Fired) -> None:
        original = workspace._hold_account

        def hold(finished, ledger, dz, end, start, *, split=None):
            fired()
            finished, ledger, dz, end, start, split = change(
                workspace, finished, ledger, dz, end, start, split
            )
            return original(finished, ledger, dz, end, start, split=split)

        workspace._hold_account = hold

    return patch


def _powers(change: Callable[[tuple[float, float]], tuple[float, float]]) -> Patch:
    """Change every in-stage power the account reads."""

    def patch(workspace: Any, fired: Fired) -> None:
        original = workspace._absorber_powers

        def powers(state):
            fired()
            return change(original(state))

        workspace._absorber_powers = powers

    return patch


def _end_after(workspace, finished, ledger, dz, end, start, split):
    """L1: the trapezoid's end read from the finished state."""
    return finished, ledger, dz, workspace._absorber_powers(finished), start, split


def _start_stale(workspace, finished, ledger, dz, end, start, split):
    """L2: under the split, the next start is the end before it."""
    return finished, ledger, dz, end, end if split is not None else start, split


def _rectangle(workspace, finished, ledger, dz, end, start, split):
    """L5: the step's removal ``dz end``."""
    ledger = dataclasses.replace(ledger, start_powers=end)
    return finished, ledger, dz, end, start, split


def _mask_left_out(workspace, finished, ledger, dz, end, start, split):
    """L8: the split's removal less the mask's part after it."""
    if split is not None:
        split = (split[0] - split[1], split[1])
    return finished, ledger, dz, end, start, split


def _launch_not_taken(workspace: Any, fired: Fired) -> None:
    """L6: the account starts with no in-stage power at the launch."""
    original = workspace.load

    def load(*arguments, **keywords):
        fired()
        original(*arguments, **keywords)
        if workspace._ledger is not None:
            workspace._ledger = dataclasses.replace(
                workspace._ledger, start_powers=(0.0, 0.0)
            )

    workspace.load = load


def _cycle_averaged(workspace: Any, fired: Fired) -> None:
    """L7: the split's removal from the cycle-averaged power, ``eps0 c dt sum_t P (1 -
    exp(-alpha dz))`` of the masked state before it, with the problem's coarse rate."""
    split_of = workspace._split
    held: list[np.ndarray] = []

    def split(masked, rate, dz, *, removed=None):
        held.append(np.array(masked))
        return split_of(masked, rate, dz, removed=removed)

    workspace._split = split
    problem = workspace._problem
    columns = np.asarray(problem.route.tables.column_weight)
    rate = np.asarray(problem.responses.temporal_absorber)
    dt, n_t = problem.grids.dt, problem.grids.n_t

    def change(workspace, finished, ledger, dz, end, start, split_):
        if split_ is not None:
            power = MONITOR_POWER(held[-1], columns, n_t)
            taken = EPS0 * C * dt * float(power @ -np.expm1(-rate * dz))
            split_ = (taken, split_[1])
        return finished, ledger, dz, end, start, split_

    _hold(change)(workspace, fired)


def _first_dz(workspace: Any, fired: Fired) -> None:
    """L9: every step's removal with the first step's length."""
    first: list[float] = []

    def change(workspace, finished, ledger, dz, end, start, split):
        first.append(dz)
        return finished, ledger, first[0], end, start, split

    _hold(change)(workspace, fired)


def _term(change: Callable[[Callable[..., Any], Any, Any, Any], Any]) -> Patch:
    """Change the crystal pass's absorber term where the account reads it, and only
    there: inside the workspace's in-stage powers, not in a stage's own term."""

    def patch(workspace: Any, fired: Fired) -> None:
        crystal = workspace._crystal
        original = crystal.absorber_term
        powers = workspace._absorber_powers

        def absorber_term(lab, *, channel=None):
            fired()
            return change(original, crystal, lab, channel)

        def accounted(state):
            crystal.absorber_term = absorber_term
            try:
                return powers(state)
            finally:
                del crystal.absorber_term

        workspace._absorber_powers = accounted

    return patch


def _off_mask_too(original, crystal, lab, channel):
    """L10: the term's part off ``M`` kept, so the power is summed there too."""
    admitted = crystal._admitted
    crystal._admitted = np.ones_like(admitted)
    try:
        return original(lab, channel=channel)
    finally:
        crystal._admitted = admitted


def _summed_term(original, crystal, lab, channel):
    """L11: a channel the problem holds reads the summed term of every absorber."""
    del crystal
    if original(lab, channel=channel) is None:
        return None
    return original(lab, channel=None)


def _end_on_current(workspace: Any, fired: Fired) -> None:
    """N3: the trapezoid's end read from the committed state, the step's start."""
    finish = workspace.finish
    powers = workspace._absorber_powers

    def finished(state, dz):
        calls: list[int] = []

        def first_on_current(one):
            calls.append(1)
            if len(calls) == 1:
                fired()
                return powers(workspace.committed())
            return powers(one)

        workspace._absorber_powers = first_on_current
        try:
            return finish(state, dz)
        finally:
            workspace._absorber_powers = powers

    workspace.finish = finished


ACCOUNT_FAULTS: Mapping[str, Patch] = {
    "L1": _hold(_end_after),
    "L2": _hold(_start_stale),
    "L3": _powers(lambda powers: (0.5 * powers[0], 0.5 * powers[1])),
    "L4": _powers(lambda powers: (powers[1], powers[0])),
    "L5": _hold(_rectangle),
    "L6": _launch_not_taken,
    "L7": _cycle_averaged,
    "L8": _hold(_mask_left_out),
    "L9": _first_dz,
    "L10": _term(_off_mask_too),
    "L11": _term(_summed_term),
    "N3": _end_on_current,
}
"""The account's faults within one run, each a change to one workspace."""


def _account_request(built: Built):
    return built.run_request.for_run(stats=StatsSpec(names=("absorbed_energy",)))


def account(built: Built, patch: Patch | None = None, *, runs: int = 1):
    """Return the account at the end of the row's schedule, and the patch's calls.

    The row's problem and schedule on ``numpy_ref``, the account alone asked, with
    `patch` applied to the workspace; with `runs` above one, that many runs one after
    another on the one workspace (the statistics bound again before each, as a
    session's close forgets them), the last's account returned.
    """
    request = _account_request(built)
    backend = parity_ladder._backend(NumpyRefBackend, built, request)
    fired = Fired()
    if patch is not None:
        patch(backend.workspace, fired)
    values = []
    try:
        for run in range(runs):
            if run:
                backend.bind_crystal_statistics(mask_warning=None)
            result = session_run(backend, built.problem, request)
            values.append(result.observations[-1].stats["absorbed_energy"])
    finally:
        backend.close()
    return np.asarray(values[-1], dtype=float), fired.calls


def _account_factors(built: Built, found: np.ndarray, key: str) -> dict[str, float]:
    expected = _cached_account(built)
    bound = rung_bound(built, "absorbed_energy", "steps")
    moved = np.abs(found - expected) / bound
    return {
        f"{key} absorbed_energy": float(moved.max()),
        f"{key} node_collar": float(moved[0]),
        f"{key} temporal": float(moved[1]),
    }


def _cached_account(built: Built) -> np.ndarray:
    key = "faults: account"
    if key not in built.readings:
        built.readings[key] = account(built)[0]
    return built.readings[key]


def measure_account(fault: str, built: Built) -> Measured:
    """Measure an account fault at the end of the steps, against the rule's bound."""
    found, calls = account(built, ACCOUNT_FAULTS[fault])
    return Measured(_account_factors(built, found, "steps"), calls)


def _not_reset(keep_powers: bool) -> Patch:
    """N1, N2: a start that keeps the previous account's sums, or its start powers.

    A run's account is reset twice as it starts: by the session's ``keep_account``,
    which sets it up for the run's request, and by the launch's load. The fault
    survives both: the account the workspace held as the session started (the
    previous run's, or before a workspace's first run its initial zeros) is kept
    through them. N1 keeps its sums (``node_collar``, ``temporal``,
    ``mask_after_split``) and takes the new launch's powers; N2 resets the sums and
    keeps its start powers.
    """

    def patch(workspace: Any, fired: Fired) -> None:
        original = workspace.load
        original_keep = workspace.keep_account
        held: list[Any] = [workspace._ledger]

        def keep_account(*arguments, **keywords):
            held[0] = workspace._ledger
            original_keep(*arguments, **keywords)

        def load(*arguments, **keywords):
            before = held[0]
            original(*arguments, **keywords)
            fresh = workspace._ledger
            if before is None or fresh is None:
                return
            fired()
            workspace._ledger = (
                dataclasses.replace(fresh, start_powers=before.start_powers)
                if keep_powers
                else dataclasses.replace(before, start_powers=fresh.start_powers)
            )

        workspace.keep_account = keep_account
        workspace.load = load

    return patch


RELOAD_FAULTS: Mapping[str, Patch] = {
    "N1": _not_reset(keep_powers=False),
    "N2": _not_reset(keep_powers=True),
}
"""The launch's faults: what a load keeps of a previous run on the same workspace."""


def measure_reload(fault: str, built: Built) -> Measured:
    """Measure a launch fault on a second run on one workspace, and on a single run.

    The second run's account against an unbroken run's (the reference's second run is
    its first's bit for bit: asserted where it is used), and a single run on a fresh
    workspace, whose load has nothing before it.
    """
    second, calls = account(built, RELOAD_FAULTS[fault], runs=2)
    single, single_calls = account(built, RELOAD_FAULTS[fault])
    return Measured(
        _account_factors(built, second, "second run")
        | _account_factors(built, single, "steps"),
        calls + single_calls,
    )


def measure(fault: str, built: Built) -> Measured:
    """Measure any fault of :data:`FAULTS` on a row, by its kind."""
    if fault in _statistic_faults():
        return measure_statistic(fault, built)
    if fault in ACCOUNT_FAULTS:
        return measure_account(fault, built)
    if fault in RELOAD_FAULTS:
        return measure_reload(fault, built)
    if fault in OCCUPANCY_FAULTS:
        return measure_occupancy(fault, built)
    assert fault in MONITOR_FAULTS, fault
    flux = (
        measure_flux(fault, built)
        if "analytic_flux" in built.run_request.observation.stats.names
        else Measured({}, 0)
    )
    if built.run_request.boundary.monitor is None:
        return flux
    reading = measure_monitor(fault, built)
    return Measured(flux.factors | reading.factors, flux.calls + reading.calls)


def driver_departures(
    built: Built, replacements: Replacements
) -> tuple[dict[str, float], bool]:
    """Each statistic's movement in bounds on the ``run`` and ``last_plane`` rungs.

    The row built through the driver, run by the ladder's own ``run`` and
    ``last_plane`` under the collector's `replacements`, against the reference's
    rungs without them; the bound the rule's at the steps' field bound. Also whether
    the faulty run raised (a monitor's check that fires).
    """
    assert built.simulation is not None, "the row is not built through the driver"
    factors: dict[str, float] = {}
    try:
        with patched(replacements):
            ran = parity_ladder.run(NumpyRefBackend, built)
            last = parity_ladder.last_plane(NumpyRefBackend, built)
    except Exception:
        return factors, True
    for rung, found in (("run", ran), ("last_plane", last)):
        expected = parity_ladder.reference(built, rung)
        for name, value in expected.statistics.items():
            moved = float(np.max(np.abs(np.asarray(found.statistics[name]) - value)))
            factors[f"{rung} {name}"] = moved / rung_bound(built, name, "steps")
    return factors, False


def flux_replacements(fault: str, built: Built, fired: Fired) -> Replacements:
    """The collector's replacements of a monitor fault (:func:`driver_departures`)."""
    return _flux_replacements(built, MONITOR_FAULTS[fault], fired)


# --- the table ------------------------------------------------------------------------

Kind = Literal["killed", "marginal", "structural+row", "structural", "not measurable"]

Path = Literal["rung", "driver_rung", "direct", "two_run"]
"""Where a fault shows against the reference: ``rung``, the ladder's ``launch`` or
``steps`` rung of its row (a statistic the row asks for); ``driver_rung``, the
``run`` and ``last_plane`` rungs of a row built through the driver, through
``analytic_flux`` (they compare statistics only, the driver's output holding no
monitor reading); ``direct``, a direct call of the monitor's power, split sums or
occupancy on the row's reference states (:func:`direct`), which no ladder rung makes,
the ladder's rungs never binding the monitor; ``two_run``, a second run on one
workspace, which no ladder rung makes either."""


@dataclasses.dataclass(frozen=True)
class Fault:
    """One fault of a native crystal statistics build, emulated on the reference.

    `name` keys :func:`measure`; `row` is the statistics row (its id) and `key` the
    reading (``"<rung> <statistic>"``, ``"monitor <reading>"`` for a direct call of the
    monitor's port on the row's states, ``"second run <channel>"`` for a second run on
    one workspace) where it is measured; `figure` the movement there in bounds,
    floored; `kind` what that makes it: ``killed`` (1000 bounds or more),
    ``marginal`` (100 to 1000), ``structural+row`` (under 1000 on every row: `test`
    must catch it, and the row's figure is a secondary check at its true value),
    ``structural`` (exactly 0 on every row: `test` must catch it), ``not measurable``
    (no reference emulation; `test` must exist). `paths` are where it shows
    (:data:`Path`); `zero_on` names rows where it is exactly invisible, its patch
    acting, and `zero_why` why that zero holds by construction on any platform (the
    changed quantity multiplies an exact zero, or the change reads the same
    numbers); `rounding_on` names rows where it is invisible only to rounding (an
    arithmetic path mathematically unchanged), within :func:`invisible`, and
    `rounding_why` why. A fault whose `key` is a statistic but which also has the
    ``direct`` path names the monitor row, reading and floored figure of that path
    in `direct_on`.
    """

    name: str
    fault: str
    kind: Kind
    row: str
    key: str
    figure: int
    test: str
    paths: tuple[Path, ...] = ("rung",)
    zero_on: tuple[str, ...] = ()
    direct_on: tuple[str, str, int] | None = None
    zero_why: str = ""
    rounding_on: tuple[str, ...] = ()
    rounding_why: str = ""

    def direct_reading(self) -> tuple[str, str, int]:
        """Return the row, reading and figure of the fault's ``direct`` path."""
        assert "direct" in self.paths, f"{self.name} has no direct path"
        if self.direct_on is not None:
            return self.direct_on
        return self.row, self.key, self.figure


def _row(name: str) -> str:
    return f"crystal {name} statistics"


LINE = _row("line")
DRIVER = _row("line driver")
PLANE_WAVE = "crystal plane wave statistics n_to/n_t 4"
SPLIT = _row("line temporal split")
IN_STAGE = _row("line temporal in-stage")
COLLAR = _row("line collar")
RE_D = _row("line Re D")
BOTH_IN_STAGE = _row("line collar + temporal in-stage")
COLLAR_SPLIT = _row("cartesian collar + temporal split")
CUTOFF = _row("cutoff line temporal split")
FLUX: tuple[Path, ...] = ("rung", "driver_rung")
SPLIT_FAULT = "test_the_monitor_record_is_the_reference_s_step_by_step (the same)"

FAULTS: tuple[Fault, ...] = (
    Fault(
        "S1",
        "w_c taken as 1",
        "killed",
        LINE,
        "steps energy",
        16293310062485686,
        "CrystalStatistics.TheColumnWeightIsReadPerModeNotPerFlatColumn (0 on the "
        "plane wave, w_c = 1 there)",
        zero_on=(PLANE_WAVE,),
        zero_why="the plane wave's one column weight is exactly 1: the same array",
    ),
    Fault(
        "S2",
        "end bins weighted 4",
        "structural",
        LINE,
        "steps energy",
        0,
        "test_a_crystal_plan_is_lowered_on_its_own_route; "
        "CrystalStatistics.TheEnergyAppliesTheBinWeightsItIsGiven",
        (),
        zero_on=(LINE, PLANE_WAVE),
        zero_why=(
            "the zero and Nyquist bins hold exactly 0 at every state of both rows, so "
            "their weight multiplies an exact zero"
        ),
    ),
    Fault("S3", "weight 2 dt/n_t", "killed", LINE, "steps energy", 19093767480, ""),
    Fault(
        "S4",
        "dt/n_to for dt/n_t",
        "killed",
        PLANE_WAVE,
        "steps energy",
        44988018181,
        "(S3 there: 29992012121, a ratio of 1.5)",
    ),
    Fault(
        "S6",
        "branches swapped",
        "killed",
        LINE,
        "steps branch_energy",
        27718495448,
        "share 1628830207; the driver row's share 37981",
    ),
    Fault(
        "S7",
        "column read branch-major",
        "killed",
        LINE,
        "steps product_margin_share",
        555908829907,
        "branch_energy 11951643027; the driver row's share 4242094401110; energy "
        "exactly unmoved",
    ),
    Fault(
        "S8",
        "window closed at hi",
        "killed",
        LINE,
        "steps energy_window",
        24611643442,
        "CrystalStatistics.TheWindowGateIsHalfOpen (0 on the plane wave)",
    ),
    Fault(
        "S9",
        "gate shifted one bin",
        "killed",
        LINE,
        "steps energy_window",
        24611643442,
        "",
    ),
    Fault(
        "S10a",
        "region kernel reads -q",
        "killed",
        LINE,
        "steps region_spectrum",
        57775205847,
        "421 on the line collar row: not claimed there",
    ),
    Fault(
        "S10b",
        "q_x, q_y swapped",
        "killed",
        _row("cartesian 9x12"),
        "steps region_spectrum",
        25294192104,
        "",
    ),
    Fault(
        "S11",
        "density given the end-bin rule",
        "structural",
        LINE,
        "steps beam_spectrum",
        0,
        "test_a_crystal_plan_is_lowered_on_its_own_route; "
        "CrystalStatistics.TheSpectralDensityIsAppliedAtEveryBin",
        (),
        zero_on=(LINE, PLANE_WAVE),
        zero_why=(
            "the zero and Nyquist bins hold exactly 0 at every state of both rows, so "
            "their density multiplies an exact zero"
        ),
    ),
    Fault(
        "S12",
        "region box closed at its upper edge",
        "killed",
        LINE,
        "steps region_spectrum",
        25613582406,
        "CrystalStatistics.ARegionBoxIsHalfOpenOnTheStoredQ",
    ),
    Fault(
        "S13",
        "energy_window packed branch-major",
        "killed",
        LINE,
        "steps energy_window",
        52794017560,
        "CrystalStatistics.TheWindowsArePackedWindowMajor",
    ),
    Fault(
        "P1",
        "field rate for power rate",
        "killed",
        RE_D,
        "steps absorbed_power",
        16903244733,
        "",
    ),
    Fault(
        "P2",
        "transverse_rate index reversed",
        "killed",
        COLLAR,
        "steps absorbed_power",
        317054,
        "CrystalStatistics.TheTransverseRateIsReadPerColumn (the reference's side is "
        "transverse_column: on the line collar, column 15 and its mirror 16 at 3.24 "
        "times its rate, the reversed index 29844059730417 rounding bounds off); the "
        "row's figure is secondary, the collar's columns holding at most 1e-12 of "
        "the energy on both rows (cartesian 20x22 collar: 19795)",
    ),
    Fault(
        "P3",
        "no w_c in absorbed_power",
        "killed",
        RE_D,
        "steps absorbed_power",
        14424068366069962,
        "",
    ),
    Fault(
        "P4",
        "evanescent channel without its 2",
        "structural",
        CUTOFF,
        "steps absorbed_power",
        0,
        "CrystalStatistics.TheEvanescentChannelCarriesTwiceTheRate",
        (),
        zero_on=(CUTOFF, LINE),
        zero_why=(
            "no in-band sample off M holds content: the cutoff row's 275 capped "
            "samples hold exact zeros (the mask's), the line has none, so the "
            "channel's sum is exactly 0 and halving it changes nothing"
        ),
    ),
    Fault(
        "M1",
        "real-signal power in the monitor pass",
        "killed",
        LINE,
        "steps analytic_flux",
        1060593002,
        "guards: line temporal split monitor high 24467097; total unmoved; "
        "CrystalMonitor.ThePowerIsTheCycleAverageNotTheRealSignal",
        (*FLUX, "direct"),
        direct_on=(SPLIT, "monitor high", 24467097),
    ),
    Fault(
        "M2",
        "last bin doubled",
        "structural",
        SPLIT,
        "monitor total",
        0,
        "CrystalMonitor.TheEndBinsAreNotDoubled",
        (),
        zero_on=(SPLIT, LINE),
        zero_why=(
            "the last bin holds exactly 0 at every state of both rows, so doubling "
            "it doubles an exact zero"
        ),
    ),
    Fault(
        "M3",
        "|z|^2 without the half",
        "killed",
        LINE,
        "steps analytic_flux",
        1662551150,
        "monitor total on the split rows 2.3e9 to 3.8e9",
        (*FLUX, "direct"),
        direct_on=(SPLIT, "monitor total", 2996661905),
    ),
    Fault(
        "M4",
        "monitor pack at 1/n_to",
        "killed",
        LINE,
        "steps analytic_flux",
        1246913363,
        "CrystalMonitor.ThePackScalesByTheCoarseCount",
        (*FLUX, "direct"),
        direct_on=(SPLIT, "monitor total", 2247496428),
    ),
    Fault(
        "M5a",
        "analytic_flux without eps0 c",
        "killed",
        LINE,
        "steps analytic_flux",
        624670864983,
        "",
        FLUX,
    ),
    Fault(
        "M5b",
        "analytic_flux with eps0 c / 2",
        "killed",
        LINE,
        "steps analytic_flux",
        831275575,
        "",
        FLUX,
    ),
    Fault(
        "M6",
        "forward transform",
        "killed",
        SPLIT,
        "monitor high",
        456387067,
        "analytic_flux exactly unmoved; CrystalMonitor.TheTransformRunsBackward",
        ("direct",),
    ),
    Fault(
        "M7",
        "tail chunk's rows left out of P",
        "killed",
        LINE,
        "steps analytic_flux",
        99481653,
        "CrystalMonitor.ATailChunkIsTheOneChunkPower",
        (*FLUX, "direct"),
        direct_on=(SPLIT, "monitor total", 153393109),
    ),
    Fault(
        "Q1",
        "split sums from real-signal power",
        "killed",
        SPLIT,
        "monitor found high",
        20351286,
        "taken 22, found 11: the band sums carry it; "
        "test_the_split_sums_are_the_host_s_from_the_monitor_power",
        ("direct",),
    ),
    Fault(
        "Q2",
        "sums read after the split",
        "killed",
        SPLIT,
        "monitor found",
        20778526,
        "test_the_monitor_record_is_the_reference_s_step_by_step",
        ("direct",),
    ),
    Fault(
        "Q3",
        "found weighted exp(-rate dz)",
        "killed",
        SPLIT,
        "monitor found",
        10416173,
        SPLIT_FAULT,
        ("direct",),
    ),
    Fault(
        "Q4a",
        "a field rate in the share",
        "killed",
        SPLIT,
        "monitor taken",
        10416173,
        SPLIT_FAULT,
        ("direct",),
    ),
    Fault(
        "Q4b",
        "the problem's coarse rate in the share",
        "structural",
        SPLIT,
        "monitor taken",
        0,
        "the rate equals the monitor's on every split row: a native test with "
        "the two different",
        (),
        zero_on=(SPLIT, _row("cutoff line temporal split many buckets")),
        zero_why=(
            "on both rows the problem's coarse rate is the monitor's, element for "
            "element, so the share reads the same numbers"
        ),
    ),
    Fault(
        "Q5",
        "share linearised",
        "killed",
        SPLIT,
        "monitor taken",
        108483,
        SPLIT_FAULT,
        ("direct",),
    ),
    Fault(
        "O1",
        "occupancy without w_c",
        "killed",
        SPLIT,
        "monitor occupancy",
        185735124949939488,
        "test_occupancy_is_the_reference_s",
        ("direct",),
    ),
    Fault(
        "O2",
        "occupancy with frequency weights",
        "killed",
        SPLIT,
        "monitor occupancy",
        27207297679,
        "test_occupancy_is_the_reference_s",
        ("direct",),
    ),
    Fault(
        "O3",
        "buckets indexed by flat column",
        "killed",
        _row("cutoff line temporal split many buckets"),
        "monitor occupancy",
        3362763306,
        "0.19 on the line temporal split; "
        "CrystalMonitor.OccupancyBinsByModeAndFrequency",
        ("direct",),
    ),
    Fault(
        "O4",
        "one branch only",
        "killed",
        SPLIT,
        "monitor occupancy",
        7201931738,
        "test_occupancy_is_the_reference_s",
        ("direct",),
    ),
    Fault(
        "L1",
        "end power read after mask and split",
        "killed",
        COLLAR_SPLIT,
        "steps absorbed_energy",
        8707,
        "not claimed on the line collar + temporal split (331)",
        zero_on=(COLLAR,),
        zero_why=(
            "no split, and the state holds exact zeros off M, so the mask returns it "
            "unchanged and the end power reads the same numbers"
        ),
    ),
    Fault(
        "L2",
        "start power stale across the split",
        "killed",
        COLLAR_SPLIT,
        "steps absorbed_energy",
        7752,
        "not claimed on the line collar + temporal split (295)",
    ),
    Fault(
        "L3",
        "eps0 c / 2 for eps0 c",
        "killed",
        IN_STAGE,
        "steps absorbed_energy",
        763299210,
        "line collar 2205692; 0 on the pure split rows",
    ),
    Fault(
        "L4",
        "channels swapped",
        "killed",
        IN_STAGE,
        "steps node_collar",
        1526598420,
        "line collar 4411384",
    ),
    Fault(
        "L5",
        "rectangle rule",
        "killed",
        IN_STAGE,
        "steps absorbed_energy",
        29261713,
        "line collar 9174; CrystalLedger.AStepIsATrapezoid",
    ),
    Fault(
        "L6",
        "launch power not taken",
        "killed",
        IN_STAGE,
        "steps absorbed_energy",
        111509610,
        "line collar 280328",
    ),
    Fault(
        "L7",
        "split removal from the cycle-averaged share",
        "structural+row",
        CUTOFF,
        "steps absorbed_energy",
        915,
        "test_the_split_s_step_is_native_s_own_energy_difference (28 to 51 on the "
        "other split rows)",
    ),
    Fault(
        "L8",
        "mask-after-split left out",
        "structural+row",
        CUTOFF,
        "steps absorbed_energy",
        944,
        "test_the_mask_s_removal_is_inside_the_temporal_channel (under 1 on the "
        "other split rows)",
    ),
    Fault(
        "L9",
        "first dz used for every step",
        "killed",
        _row("line temporal in-stage non-uniform"),
        "steps absorbed_energy",
        525491333,
        "line collar non-uniform 1476040; "
        "CrystalLedger.TwoStepsOfDifferentLengthUseTheirOwn",
        rounding_on=(IN_STAGE,),
        rounding_why=(
            "the uniform schedule's steps are differences of linspace edges, equal "
            "to rounding only (up to 8.5e-21 m apart, 6.8e-16 relative), so the "
            "first step's length moves each trapezoid by a rounding: exactly 0 "
            "under NumPy 2.5.2, the account's sums absorbing it; 2.33e-7 bounds "
            "under the oldest supported NumPy, and with the launch moved by 1e-15"
        ),
    ),
    Fault(
        "L10",
        "power summed off M as well",
        "structural",
        IN_STAGE,
        "steps absorbed_energy",
        0,
        "CrystalLedger.ThePowerIsSummedOnTheMaskOnly",
        (),
        zero_on=(IN_STAGE, CUTOFF),
        zero_why=(
            "the state holds exact zeros off M on both rows, so the term's part "
            "there multiplies exact zeros"
        ),
    ),
    Fault(
        "L11",
        "no channel selection",
        "killed",
        BOTH_IN_STAGE,
        "steps node_collar",
        1524131446,
        "0 where one channel acts in-stage alone; "
        "Crystal.AChannelOfTheAbsorberTermIsItsPart",
        zero_on=(_row("line collar + temporal split"), COLLAR, IN_STAGE),
        zero_why=(
            "one channel acts in-stage alone on each row, so the summed term is that "
            "channel's own"
        ),
    ),
    Fault(
        "N1",
        "the launch does not reset the account",
        "killed",
        IN_STAGE,
        "second run absorbed_energy",
        1526598420,
        "test_a_second_run_on_one_workspace_starts_its_account_at_zero; "
        "test_a_probe_before_the_run_changes_no_bit_of_the_account",
        ("two_run",),
    ),
    Fault(
        "N2",
        "the launch keeps the old start_powers",
        "killed",
        IN_STAGE,
        "steps absorbed_energy",
        111509610,
        "CrystalLedger.ALaunchResetsTheAccountAndTakesItsPowers",
    ),
    Fault(
        "N3",
        "end power evaluated on current_",
        "killed",
        IN_STAGE,
        "steps absorbed_energy",
        55902220,
        "CrystalLedger.TheEndPowerIsReadFromTheStateBeingFinished",
    ),
    Fault(
        "N4",
        "absorber volumes leak into the next stage",
        "not measurable",
        "",
        "",
        0,
        "test_asking_for_the_account_changes_no_field_bit (a field bit, "
        "not a statistic: no reference emulation)",
        (),
    ),
)
"""Every fault, its row, its figure and its class (measured, floored)."""


def fault_of(name: str) -> Fault:
    """Return the table's entry of a fault."""
    (entry,) = [entry for entry in FAULTS if entry.name == name]
    return entry


class Direct(NamedTuple):
    """What a direct call of the monitor must give on a row's reference states.

    `call` is the monitor's ``"reading"`` (``sum_t P`` and the four regions
    ``weights @ P``: total, low, high, collar, rate), its ``"split sums"`` (taken,
    found, found low, found high, found collar, from the state before each split and
    its step) or its ``"occupancy"`` (``SplitCrossing.occupancy`` with the monitor's
    columns); `states` the states it is called on, `steps` each one's step (split
    sums only), `expected` the reference's result at each, `labels` its elements,
    `bound` the absolute bound on each element (``monitor_bound`` or
    :func:`occupancy_bound`), the native result passing within it.
    """

    call: Literal["reading", "split sums", "occupancy"]
    states: tuple[np.ndarray, ...]
    steps: tuple[float, ...]
    expected: tuple[np.ndarray, ...]
    labels: tuple[str, ...]
    bound: float


def direct(fault: str, built: Built) -> Direct:
    """Return the reference's side of a fault's ``direct`` path on a row.

    The call the fault's reading is in (its table key), the row's reference states
    and the reference's result at each, with the bound: a native test calls its own
    monitor on the same states and passes within the bound, and the fault moves the
    element its key names by the table's figure in bounds. For ``Q1`` that is the
    split sums' bands (``found low``, ``found high``, ``found collar``): its taken and
    found move by 22 and 11 bounds only.
    """
    entry = fault_of(fault)
    _, key, _ = entry.direct_reading()
    monitor = built.run_request.boundary.monitor
    assert monitor is not None and monitor.columns is not None
    states = rows.reference_states(built)
    observed = (states.launch, *(step.finished for step in states.steps))
    columns, n_t = monitor.columns, monitor.weights.shape[1]
    reading = key.removeprefix("monitor ")
    if reading == "occupancy":
        crossing = built.problem.split_crossing
        assert crossing is not None
        return Direct(
            "occupancy",
            observed,
            (),
            tuple(crossing.occupancy(state, columns) for state in observed),
            tuple(f"bucket {k}" for k in range(SPLIT_RATE_BUCKETS)),
            _cached(
                built,
                "occupancy bound",
                lambda: occupancy_bound(built, _steps_bound(built)),
            ),
        )
    if reading in _SPLIT:
        assert monitor.split
        split_states = tuple(before for before, _ in states.splits)
        steps = tuple(step.dz for step in states.steps)
        return Direct(
            "split sums",
            split_states,
            steps,
            tuple(
                np.asarray(SPLIT_SUMS(monitor, before, dz))
                for before, dz in zip(split_states, steps, strict=True)
            ),
            _SPLIT,
            monitor_bound(built),
        )
    assert reading in _READING, reading
    expected = []
    for state in observed:
        power = MONITOR_POWER(state, columns, n_t)
        expected.append(np.array([power.sum(), *(monitor.weights @ power)]))
    return Direct(
        "reading", observed, (), tuple(expected), _READING, monitor_bound(built)
    )


TRANSVERSE_COLUMN_FIGURE = 29844059730417
"""The reversed ``transverse_rate`` index on the line collar's :func:`transverse_column`
state, in rounding bounds, floored: what ``P2``'s structural test must kill."""


class ColumnRead(NamedTuple):
    """The reference's side of the transverse rate's per-column read: a state with
    content in one collar `column` alone, whose `mirror` (``n - 1 - column``) has a
    different rate; ``absorbed_power[1]`` by hand, by the reference and with the
    rate's index reversed; the rounding bound between hand and reference."""

    state: np.ndarray
    column: int
    mirror: int
    hand: float
    reference: float
    reversed: float
    bound: float

    def figure(self) -> int:
        """The reversed index's departure from the reference, in bounds, floored."""
        return int(abs(self.reversed - self.reference) // self.bound)


def transverse_column(built: Built) -> ColumnRead:
    """Return the reference's ``absorbed_power[1]`` on a state with content in one
    collar column, and what a reversed ``transverse_rate`` index reads there.

    The column is the first whose rate is positive and whose mirror's is positive
    and different (the premise is asserted), so that a reversal moves the reading
    by the two rates' ratio, not to zero. The state is closed-form, so another
    implementation builds it exactly: ``a[column, j, b] = (j + 1)(1 + i)(b + 1) /
    n_omega`` on both polarisations ``j`` and every bin ``b``, zero elsewhere. By
    hand, ``(eps0 c / 2) rate[column] w_column sum_jb w_b |a|^2``, with ``w_b`` the
    bins' energy weights. Hand and reference each sum non-negative terms: ``|a|^2``
    (three roundings), the polarisations (one), the column weight (one), the bins
    (``n_omega``), the columns (``n_columns``), the conversion (three), so each is
    within ``gamma(n_omega + n_columns + 8)`` of the exact value, relatively, and the
    two within twice that of each other: the bound.
    """
    tables = tables_of(built)
    grid = built.grid
    rate = np.asarray(tables.transverse_rate)
    n = len(rate)
    column = next(
        c
        for c in range(n)
        if rate[c] > 0 and rate[n - 1 - c] > 0 and rate[n - 1 - c] != rate[c]
    )
    mirror = n - 1 - column
    assert rate[column] > 0 and rate[mirror] > 0 and rate[mirror] != rate[column]
    bins = np.arange(1, grid.n_omega + 1) / grid.n_omega
    state = np.zeros((n, 2, grid.n_omega), dtype=complex)
    state[column] = np.outer([1.0, 2.0], (1.0 + 1.0j) * bins)
    weights = fourier.energy_weights(grid.n_omega, grid.dt, kind=grid.kind)
    hand = (
        0.5
        * EPS0
        * C
        * rate[column]
        * float(np.asarray(tables.column_weight)[column])
        * float(np.sum(weights * 10.0 * bins**2))
    )
    chunk = _chunk(built)
    reference = float(_ABSORBED_POWER(state, grid, tables, chunk)[1])
    reversed_ = float(
        _ABSORBED_POWER(
            state, grid, _with_fields(tables, transverse_rate=rate[::-1]), chunk
        )[1]
    )
    bound = 2.0 * gamma(grid.n_omega + n + 8) * hand
    return ColumnRead(state, column, mirror, hand, reference, reversed_, bound)


def prepare(built: Built) -> Built:
    """Measure once, on a row's build, what a fault's measurement reads unfaulted.

    The reference's states, every rule's bound at the ``launch`` and ``steps`` rungs,
    the account without a fault, and the monitor's and occupancy's bounds: kept in
    ``built.readings``, so that a measurement after this one runs only its fault.
    """
    rows.reference_states(built)
    names = built.run_request.observation.stats.names
    for rung in ("launch", "steps"):
        for name in names:
            rung_bound(built, name, rung)
    if "absorbed_energy" in names:
        _cached_account(built)
    monitor = built.run_request.boundary.monitor
    if monitor is not None:
        monitor_bound(built)
        if built.problem.split_crossing is not None:
            _cached(
                built,
                "occupancy bound",
                lambda: occupancy_bound(built, _steps_bound(built)),
            )
    return built


# --- the remaining statistics' faults -------------------------------------------------
#
# Faults a native build of the time-domain, real-space and mask statistics could hold,
# planted where the native fault would act: the reference's magnetic map
# (``magnetic_field_map``), its time-domain and real-space passes (``_time_domain``,
# ``_real_space``, replaced by the written-out formulas of
# ``backends.crystal_remaining_rows`` with one switch), the mask diagnostic
# (``CrystalPass.mask_shares``, likewise) and the ratios (``_mask_ratios``). Without a
# switch each written-out formula is the reference's to well under a thousandth of
# its rule's bound (``test_crystal_remaining_reference.py``), so a fault's movement is
# the switch's alone. Measured on ``crystal_remaining_rows.remaining_rows()`` against
# ``remaining_rule``.

_MAGNETIC = crystal_statistics.magnetic_field_map


def _remaining() -> Any:
    """The remaining statistics' rows module, whose written-out formulas the
    remaining faults switch."""
    return crystal_remaining_rows


def _magnetic_with(
    fired: Fired,
    *,
    tables: Callable[[Any], Any] | None = None,
    out: Callable[[np.ndarray, Any, slice], np.ndarray] | None = None,
) -> Replacements:
    """The reference's magnetic map with its tables or its output changed."""

    def magnetic_field_map(tables_, operator, omega, *, columns=slice(None)):
        fired()
        changed = tables_ if tables is None else tables(tables_)
        value = _MAGNETIC(changed, operator, omega, columns=columns)
        return value if out is None else out(value, tables_, columns)

    return {"magnetic_field_map": magnetic_field_map}


def _free_closure(value: np.ndarray, tables: Any, columns: slice) -> np.ndarray:
    """``H := eps0 c z x E``: ``(-E_y, E_x, 0) / Z0`` from ``F_E``, the free routes'."""
    electric = np.asarray(tables.field_map)[columns]
    impedance = 1.0 / (EPS0 * C)
    return np.stack(
        [-electric[:, 1] / impedance, electric[:, 0] / impedance, 0.0 * electric[:, 2]],
        axis=1,
    )


def _time_with(built: Built, fired: Fired, **switches: Any) -> Replacements:
    """``_time_domain`` with the time-domain statistics from the written-out formula."""
    remaining = _remaining()

    def time_domain(names, energy_windows, state, **keywords):
        fired()
        values = _TIME_DOMAIN(names, energy_windows, state, **keywords)
        mine = remaining.time_domain(built, state, **switches)
        return {name: mine.get(name, value) for name, value in values.items()}

    return {"_time_domain": time_domain}


def _flux_for_total(built: Built, fired: Fired) -> Replacements:
    """``peak_power_total`` read as ``analytic_flux``, the branch-diagonal peak."""
    del built

    def time_domain(names, energy_windows, state, **keywords):
        fired()
        values = _TIME_DOMAIN(
            names | {"analytic_flux"}, energy_windows, state, **keywords
        )
        if "peak_power_total" in values:
            values["peak_power_total"] = values["analytic_flux"]
        return {name: values[name] for name in names & set(values)}

    return {"_time_domain": time_domain}


def _real_with(built: Built, fired: Fired, **switches: Any) -> Replacements:
    """``_real_space`` with the real-space statistics from the written-out formula."""
    remaining = _remaining()

    def real_space(names, state, **keywords):
        fired()
        wanted = names & set(remaining.ON_AXIS + remaining.NODES)
        if keywords["problem"].transform.geometry is None:
            wanted -= {"peak_intensity"}
        if not wanted:
            return {}
        mine = remaining.real_space(built, state, **switches)
        return {name: mine[name] for name in wanted}

    return {"_real_space": real_space}


def _mask_with(built: Built, fired: Fired, **switches: Any) -> Replacements:
    """``CrystalPass.mask_shares`` from the written-out sums with one switch."""
    remaining = _remaining()

    def mask_shares(self, lab):
        fired()
        sums = remaining.mask_sums(built, lab, source=self, **switches)
        return crystal_statistics.MaskShares(*sums)

    return {"CrystalPass.mask_shares": mask_shares}


def _ratios_to_total(built: Built, fired: Fired) -> Replacements:
    del built
    remaining = _remaining()

    def mask_ratios(readings, route):
        fired()
        shares = readings.mask_shares
        sums = remaining.Sums(
            shares.below, shares.above, shares.off_mask, shares.on_mask
        )
        return remaining.mask_ratios(sums, to_total=True)

    return {"_mask_ratios": mask_ratios}


def _about_origin(x: np.ndarray, y: np.ndarray, fluence: np.ndarray):
    """The widths with the second moment about the window centre, not the centroid."""
    from solprop.spatial import cartesian_fluence_widths  # noqa: PLC0415

    found = cartesian_fluence_widths(x, y, fluence)
    s = fluence.reshape(y.size, x.size)
    if y.size == 1:
        second = 2.0 * float(np.sqrt(np.sum(s[0] * x**2) / np.sum(s)))
    else:
        r2 = x[None, :] ** 2 + y[:, None] ** 2
        second = float(np.sqrt(2.0 * np.sum(s * r2) / np.sum(s)))
    return second, found[1], found[2]


def _levels_swapped(x: np.ndarray, y: np.ndarray, fluence: np.ndarray):
    """The 1/e^2 radius and the half-maximum width each read at the other's level."""
    from solprop.spatial import cartesian_fluence_widths  # noqa: PLC0415

    second, radius, width = cartesian_fluence_widths(x, y, fluence)
    return second, width / 2.0, 2.0 * radius


def _moment_factor_dropped(x: np.ndarray, y: np.ndarray, fluence: np.ndarray):
    """The second moment without its sqrt 2 (plane) or 2 (line)."""
    from solprop.spatial import cartesian_fluence_widths  # noqa: PLC0415

    second, radius, width = cartesian_fluence_widths(x, y, fluence)
    return second / (math.sqrt(2.0) if y.size > 1 else 2.0), radius, width


def _windows_closed(built: Built) -> np.ndarray:
    omega = np.asarray(built.grid.omega)
    windows = np.asarray(built.run_request.observation.stats.energy_windows)
    return (omega >= windows[:, :1]) & (omega <= windows[:, 1:])


def _windows_shifted(built: Built) -> np.ndarray:
    return np.roll(_remaining().gates(built), 1, axis=1)


def _node_zero(built: Built) -> np.ndarray:
    weights = _remaining().on_axis_weights(built)
    return np.full(weights.shape, 1.0 / weights.size, complex)


def _column_weight_for_node(built: Built) -> np.ndarray:
    columns = np.asarray(tables_of(built).column_weight)
    return np.full(columns.shape, float(columns[0]))


def _remaining_faults() -> dict[str, Callable[[Built, Fired], Replacements]]:
    """Each remaining fault's replacements of the reference, by a name saying what it
    does."""
    r = _remaining

    def time(**switches: Any) -> Callable[[Built, Fired], Replacements]:
        return lambda built, fired: _time_with(built, fired, **switches)

    def real(**switches: Any) -> Callable[[Built, Fired], Replacements]:
        return lambda built, fired: _real_with(built, fired, **switches)

    def mask(**switches: Any) -> Callable[[Built, Fired], Replacements]:
        return lambda built, fired: _mask_with(built, fired, **switches)

    def with_built(
        maker: Callable[[Built], Any], name: str, family: Callable[..., Any]
    ) -> Callable[[Built, Fired], Replacements]:
        return lambda built, fired: family(**{name: maker(built)})(built, fired)

    unit = np.ones
    return {
        "real-signal product in the flux": time(product="real"),
        "free-space closure for F_H": lambda built, fired: _magnetic_with(
            fired, out=_free_closure
        ),
        "k_z without the frame's beta1 omega": lambda built, fired: _magnetic_with(
            fired, tables=lambda t: _with_fields(t, beta1=0.0)
        ),
        "q negated in F_H": lambda built, fired: _magnetic_with(
            fired, tables=lambda t: _with_fields(t, q=-np.asarray(t.q))
        ),
        "interior bins not doubled": lambda built, fired: time(
            signal=lambda spectrum: r().analytic(
                built.grid, spectrum, factors=unit(spectrum.shape[-1])
            )
        )(built, fired),
        "pack at 1/n_to": lambda built, fired: time(
            signal=lambda spectrum: r().analytic(
                built.grid, spectrum, count=built.problem.grids.n_to
            )
        )(built, fired),
        "window closed at its upper edge": with_built(_windows_closed, "gate", time),
        "window gate shifted one bin": with_built(_windows_shifted, "gate", time),
        "branches swapped": _branches_swapped,
        "total as the peak of the branch sum": time(total="branches"),
        "peak over time before the column sum": time(total="columns"),
        "column weight taken as 1": lambda built, fired: time(
            weights=unit(len(tables_of(built).column_weight))
        )(built, fired),
        "E_y H_x term added": time(second=0.5),
        "unconjugated product in the flux": time(product="unconjugated"),
        "forward temporal transform": lambda built, fired: time(
            signal=lambda spectrum: r().analytic(built.grid, spectrum, forward=True)
        )(built, fired),
        "H_x and H_y swapped": lambda built, fired: _magnetic_with(
            fired, out=lambda value, tables, columns: value[:, [1, 0, 2]]
        ),
        "analytic flux for the total": _flux_for_total,
        "no transverse transform": real(transform="none"),
        "forward transverse transform": real(transform="forward"),
        "transverse scale as its square root": real(transform="root"),
        "axis at the nearest node": real(nearest=True),
        "on-axis weights conjugated": lambda built, fired: real(
            axis_weights=np.conj(r().on_axis_weights(built))
        )(built, fired),
        "n_x and n_y swapped in the synthesis": real(transform="swapped"),
        "fluence on the fine time step": lambda built, fired: real(
            dt=built.grid.dt_fine
        )(built, fired),
        "second moment about the window centre": real(widths=_about_origin),
        "1/e^2 and half-maximum levels swapped": real(widths=_levels_swapped),
        "second-moment factor dropped": real(widths=_moment_factor_dropped),
        "on-axis spectrum with the density at every bin": lambda built, fired: real(
            spectral=np.full(built.grid.n_omega, 2.0 * built.grid.dt**2 / np.pi)
        )(built, fired),
        "peak over time per pair, then summed": real(per_pair=True),
        "axis at node 0": with_built(_node_zero, "axis_weights", real),
        "real-signal product at the nodes": real(product="real"),
        "peak read at the brightest-fluence node": real(brightest=True),
        "below and above with the column weight": with_built(
            _column_weight_for_node, "node_weight", mask
        ),
        "interior fine bins weighted 1": mask(interior=1.0),
        "zero frequency left out of below": mask(zero=False),
        "above stopped at the coarse grid's top": mask(above_to_fine_top=False),
        "on and off split by the band, not the mask": mask(by_mask=False),
        "in-band sums per node, before the transverse transform": mask(
            after_transform=False
        ),
        "temporal window left out": mask(window=False),
        "ratios to the total": _ratios_to_total,
        "highest active bin counted in above": mask(band_top_above=True),
    }


def _branches_swapped(built: Built, fired: Fired) -> Replacements:
    """The branches' rows read in each other's place."""
    remaining = _remaining()

    def time_domain(names, energy_windows, state, **keywords):
        fired()
        values = _TIME_DOMAIN(names, energy_windows, state, **keywords)
        mine = remaining.time_domain(built, state)
        swapped = {
            "peak_power": mine["peak_power"][::-1],
            "peak_power_window": mine["peak_power_window"][:, ::-1],
        }
        return {name: swapped.get(name, value) for name, value in values.items()}

    return {"_time_domain": time_domain}


@contextlib.contextmanager
def remaining_patched(replacements: Replacements) -> Iterator[None]:
    """Replace attributes of the reference for a while: ``crystal_statistics``'s, and
    ``CrystalPass.mask_shares`` under that key."""
    from solprop.backends.numpy_ref.crystal_pass import CrystalPass  # noqa: PLC0415

    with contextlib.ExitStack() as stack:
        for name, value in replacements.items():
            if name == "CrystalPass.mask_shares":
                stack.enter_context(
                    mock.patch.object(CrystalPass, "mask_shares", value)
                )
            else:
                stack.enter_context(mock.patch.object(crystal_statistics, name, value))
        yield


def remaining_collect(
    built: Built, state: np.ndarray, *, without: tuple[str, ...] = ()
) -> dict[str, np.ndarray]:
    """Return the reference's remaining statistics of `state` but those `without`, as
    its workspace reads them: the mask diagnostic by the row's crystal pass, then the
    collector."""
    remaining = _remaining()
    spec = built.run_request.observation.stats
    names = tuple(
        name
        for name in spec.names
        if name in remaining.REMAINING and name not in without
    )
    shares = (
        remaining.crystal_pass(built).mask_shares(state)
        if "mask_shares" in names
        else None
    )
    return crystal_statistics.collect_crystal(
        dataclasses.replace(spec, names=names),
        state,
        0.0,
        grid=built.grid,
        problem=built.problem,
        tables=tables_of(built),
        node_chunk=_chunk(built),
        mask_warning=None,
        readings=crystal_statistics.CrystalReadings(
            absorbed_energy=None, mask_shares=shares
        ),
    )


def remaining_statistic(built: Built, name: str, rung: Rung) -> Statistic:
    """Return ``remaining_rule``'s comparison of `name` at `rung` (launch or steps)."""
    states = rows.reference_states(built)
    count = 0 if rung == "launch" else len(states.steps)
    bound = crystal_rows.field_bound(count, built)
    return _remaining().remaining_rule(built, name, bound)


def remaining_bound(built: Built, name: str, rung: Rung) -> float:
    """Return ``remaining_rule``'s bound of `name` at `rung`: the largest element's,
    for a statistic with per-element bounds."""
    return remaining_statistic(built, name, rung).bound


def measure_remaining(fault: str, built: Built) -> Measured:
    """Measure a remaining fault on a row: each statistic's movement in bounds at the
    launch and the end of the steps, as the ladder reads it (each element of
    ``mask_shares`` against its own bound; ``inf`` for a NaN on one side only), and
    ``inf`` for a width the reference refuses under the fault."""
    fired = Fired()
    replacements = _remaining_faults()[fault](built, fired)
    factors: dict[str, float] = {}
    for rung, state in _rung_states(built).items():
        key = f"faults: remaining reference at {rung}"
        if key not in built.readings:
            built.readings[key] = remaining_collect(built, state)
        expected = built.readings[key]
        refused: tuple[str, ...] = ()
        try:
            with remaining_patched(replacements):
                found = remaining_collect(built, state)
        except BackendError:
            # A fault that drives the fluence negative makes the reference refuse the
            # widths: they count as an infinite movement (native refusing them is a
            # failure of the row too), and the rest is measured without them.
            refused = _remaining().WIDTHS
            with remaining_patched(replacements):
                found = remaining_collect(built, state, without=refused)
        for name in refused:
            if name in expected:
                factors[f"{rung} {name}"] = math.inf
        for name, value in expected.items():
            if name in refused:
                continue
            rule = remaining_statistic(built, name, rung)
            moved = parity_ladder.absolute_departure(found[name], value, rule.bounds)
            factors[f"{rung} {name}"] = moved / rule.bound
    return Measured(factors, fired.calls)


class RemainingFault(NamedTuple):
    """One fault of a native build of the remaining statistics, emulated on the
    reference (:func:`measure_remaining`).

    `name` says what the fault does and keys :func:`measure_remaining`; `kind` is
    ``killed`` (its largest movement over ``remaining_rows()`` is 1000 bounds or
    more), ``marginal`` (100 to 1000: the row declares a ``Detection``),
    ``structural`` (under 100 on every row: `test`, a test of the native statistics,
    must catch it) or ``moves nothing`` (a time reversal, which leaves every maximum:
    under one bound on every row, recorded so); `row` and `key` (``"<rung>
    <statistic>"``) are where the largest finite movement is, and `figure` that
    movement in bounds, floored to two digits (for ``structural`` and ``moves
    nothing`` the largest movement over every row, which is rounding of a few units in
    the last place, rounded up to two digits: a record of this platform's figure, not
    asserted). `sites` are the reference's functions patched where native would act.
    `refuses_widths`: the fault drives some node's fluence negative beyond its budget
    on some row, so the reference refuses the widths there (``BackendError``, counted
    as an infinite movement), and the figure is the largest movement of the other
    statistics; a width that turns NaN on one side only is not a refusal (its
    movement is also infinite, by the ladder's reading).
    """

    name: str
    kind: Literal["killed", "marginal", "structural", "moves nothing"]
    row: str
    key: str
    figure: float
    test: str = ""
    sites: tuple[str, ...] = ()
    refuses_widths: bool = False


REMAINING_FAULTS: tuple[RemainingFault, ...] = (
    RemainingFault(
        "real-signal product in the flux",
        "killed",
        "crystal line temporal split remaining statistics",
        "launch peak_power_window",
        2.4e11,
        sites=("_time_domain",),
    ),
    # The time-domain statistics alone move by at most 9.8e10 bounds.
    RemainingFault(
        "free-space closure for F_H",
        "killed",
        "crystal plane wave remaining statistics n_to/n_t 4",
        "launch on_axis_spectrum",
        2e12,
        sites=("magnetic_field_map",),
    ),
    RemainingFault(
        "k_z without the frame's beta1 omega",
        "killed",
        "crystal plane wave remaining statistics n_to/n_t 4",
        "launch on_axis_spectrum",
        5.1e12,
        sites=("magnetic_field_map",),
        refuses_widths=True,
    ),
    RemainingFault(
        "q negated in F_H",
        "killed",
        "crystal line temporal split remaining statistics",
        "launch peak_power_window",
        1.2e07,
        sites=("magnetic_field_map",),
    ),
    RemainingFault(
        "interior bins not doubled",
        "killed",
        "crystal line temporal split remaining statistics",
        "launch peak_power_window",
        1.8e11,
        sites=("_time_domain",),
    ),
    RemainingFault(
        "pack at 1/n_to",
        "killed",
        "crystal plane wave remaining statistics n_to/n_t 4",
        "launch peak_power_window",
        2.1e11,
        sites=("_time_domain",),
    ),
    RemainingFault(
        "window closed at its upper edge",
        "killed",
        "crystal line temporal split remaining statistics",
        "launch peak_power_window",
        1.4e11,
        sites=("_time_domain",),
    ),
    RemainingFault(
        "window gate shifted one bin",
        "killed",
        "crystal plane wave remaining statistics n_to/n_t 4",
        "launch peak_power_window",
        1.6e11,
        sites=("_time_domain",),
    ),
    RemainingFault(
        "branches swapped",
        "killed",
        "crystal line temporal split remaining statistics",
        "launch peak_power_window",
        1.5e11,
        sites=("_time_domain",),
    ),
    RemainingFault(
        "total as the peak of the branch sum",
        "killed",
        "crystal cartesian 37x42 driver remaining statistics",
        "steps peak_power_total",
        5.4e05,
        sites=("_time_domain",),
    ),
    RemainingFault(
        "peak over time before the column sum",
        "killed",
        "crystal cartesian 37x42 driver remaining statistics",
        "steps peak_power_total",
        7.7e04,
        sites=("_time_domain",),
    ),
    RemainingFault(
        "column weight taken as 1",
        "killed",
        "crystal cartesian 37x42 driver remaining statistics",
        "launch peak_power_window",
        1.4e24,
        sites=("_time_domain",),
    ),
    RemainingFault(
        "E_y H_x term added",
        "killed",
        "crystal line temporal split remaining statistics",
        "launch peak_power_window",
        2.5e11,
        sites=("_time_domain",),
    ),
    RemainingFault(
        "unconjugated product in the flux",
        "killed",
        "crystal plane wave remaining statistics n_to/n_t 4",
        "launch peak_power_total",
        5.2e10,
        sites=("_time_domain",),
    ),
    RemainingFault(
        "forward temporal transform",
        "moves nothing",
        "crystal plane wave remaining statistics n_to/n_t 4",
        "launch peak_power_window",
        1.3e-04,
        "",
        ("_time_domain",),
    ),
    RemainingFault(
        "H_x and H_y swapped",
        "killed",
        "crystal plane wave remaining statistics n_to/n_t 4",
        "launch on_axis_spectrum",
        5.9e12,
        sites=("magnetic_field_map",),
        refuses_widths=True,
    ),
    RemainingFault(
        "analytic flux for the total",
        "killed",
        "crystal cartesian 37x42 driver remaining statistics",
        "steps peak_power_total",
        5.3e05,
        sites=("_time_domain",),
    ),
    RemainingFault(
        "no transverse transform",
        "killed",
        "crystal cartesian 37x42 driver remaining statistics",
        "launch peak_intensity",
        7.7e12,
        sites=("_real_space",),
    ),
    RemainingFault(
        "forward transverse transform",
        "killed",
        "crystal cartesian 9x12 remaining statistics",
        "launch fwhm_r",
        8.1e04,
        sites=("_real_space",),
    ),
    RemainingFault(
        "transverse scale as its square root",
        "killed",
        "crystal cartesian 37x42 driver remaining statistics",
        "launch peak_intensity",
        2.3e12,
        sites=("_real_space",),
    ),
    RemainingFault(
        "axis at the nearest node",
        "killed",
        "crystal cartesian 9x12 remaining statistics",
        "launch on_axis_spectrum",
        1e10,
        sites=("_real_space",),
    ),
    RemainingFault(
        "on-axis weights conjugated",
        "structural",
        "crystal line temporal split remaining statistics",
        "launch on_axis_spectrum",
        9.9e-05,
        "CrystalRealSpace.TheAxisWeightsAreNotConjugated",
        ("_real_space",),
    ),
    RemainingFault(
        "n_x and n_y swapped in the synthesis",
        "killed",
        "crystal cartesian 9x12 remaining statistics",
        "launch peak_intensity",
        2.5e09,
        sites=("_real_space",),
    ),
    RemainingFault(
        "fluence on the fine time step",
        "structural",
        "crystal plane wave remaining statistics n_to/n_t 4",
        "launch on_axis_intensity",
        8e-05,
        "test_the_fluence_the_widths_read_is_dt_times_the_sum_of_the_intensity",
        ("_real_space",),
    ),
    RemainingFault(
        "second moment about the window centre",
        "killed",
        "crystal cartesian 37x42 driver remaining statistics",
        "launch beam_radius",
        7.1e04,
        sites=("_real_space",),
    ),
    RemainingFault(
        "1/e^2 and half-maximum levels swapped",
        "killed",
        "crystal line temporal split remaining statistics",
        "launch fwhm_r",
        2.8e08,
        sites=("_real_space",),
    ),
    RemainingFault(
        "second-moment factor dropped",
        "killed",
        "crystal line temporal split remaining statistics",
        "launch beam_radius",
        1.1e08,
        sites=("_real_space",),
    ),
    RemainingFault(
        "on-axis spectrum with the density at every bin",
        "structural",
        "crystal plane wave remaining statistics n_to/n_t 4",
        "launch on_axis_intensity",
        8e-05,
        "CrystalRealSpace.TheOnAxisSpectrumWeighsTheEndBinsByTheBinWeights",
        ("_real_space",),
    ),
    RemainingFault(
        "peak over time per pair, then summed",
        "killed",
        "crystal cartesian 37x42 driver remaining statistics",
        "launch peak_intensity",
        3.3e08,
        sites=("_real_space",),
    ),
    RemainingFault(
        "axis at node 0",
        "killed",
        "crystal line driver remaining statistics",
        "launch on_axis_spectrum",
        2.6e11,
        sites=("_real_space",),
    ),
    RemainingFault(
        "real-signal product at the nodes",
        "killed",
        "crystal plane wave remaining statistics n_to/n_t 4",
        "launch on_axis_intensity",
        4.8e10,
        sites=("_real_space",),
    ),
    RemainingFault(
        "peak read at the brightest-fluence node",
        "structural",
        "crystal plane wave remaining statistics n_to/n_t 4",
        "launch on_axis_intensity",
        8e-05,
        "CrystalRealSpace.ThePeakIsTakenOverEveryNode",
        ("_real_space",),
    ),
    RemainingFault(
        "below and above with the column weight",
        "killed",
        "crystal off-mask line mask statistics",
        "launch mask_shares",
        2.8e08,
        sites=("CrystalPass.mask_shares",),
    ),
    RemainingFault(
        "interior fine bins weighted 1",
        "killed",
        "crystal plane wave remaining statistics n_to/n_t 4",
        "launch mask_shares",
        4.3e08,
        sites=("CrystalPass.mask_shares",),
    ),
    RemainingFault(
        "zero frequency left out of below",
        "killed",
        "crystal plane wave remaining statistics n_to/n_t 4",
        "launch mask_shares",
        4.5e08,
        sites=("CrystalPass.mask_shares",),
    ),
    # On the Cartesian rows alone 98 (9 x 12) and 420 (37 x 42) bounds, at the steps.
    # On a Cartesian grid the mask kernel's test that above runs to the fine grid's
    # top (CrystalMask.AboveRunsToTheFineGridSTop) carries it.
    RemainingFault(
        "above stopped at the coarse grid's top",
        "killed",
        "crystal off-mask line mask statistics",
        "launch mask_shares",
        6.3e07,
        sites=("CrystalPass.mask_shares",),
    ),
    RemainingFault(
        "on and off split by the band, not the mask",
        "killed",
        "crystal off-mask line mask statistics",
        "launch mask_shares",
        9.6e07,
        sites=("CrystalPass.mask_shares",),
    ),
    RemainingFault(
        "in-band sums per node, before the transverse transform",
        "killed",
        "crystal off-mask line mask statistics",
        "launch mask_shares",
        7.7e07,
        sites=("CrystalPass.mask_shares",),
    ),
    RemainingFault(
        "temporal window left out",
        "killed",
        "crystal line temporal split remaining statistics",
        "launch mask_shares",
        3.6e06,
        sites=("CrystalPass.mask_shares",),
    ),
    RemainingFault(
        "ratios to the total",
        "killed",
        "crystal plane wave remaining statistics n_to/n_t 4",
        "launch mask_shares",
        1e09,
        sites=("_mask_ratios",),
    ),
    RemainingFault(
        "highest active bin counted in above",
        "killed",
        "crystal line temporal split remaining statistics",
        "launch mask_shares",
        3.6e06,
        sites=("CrystalPass.mask_shares",),
    ),
)
"""The faults of the time-domain, real-space and mask statistics, measured on
``crystal_remaining_rows.remaining_rows()`` through ``remaining_rule`` at the launch
and after the steps: seventeen time-domain faults (the free-space closure also
standing for the real-space intensities' closure), fifteen more real-space ones and
nine of the mask diagnostic."""
