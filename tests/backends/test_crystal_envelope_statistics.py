# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The crystal route's statistics on an envelope grid (SEP 8 sections 4.9 and 6.5).

What an envelope grid admits, and what it refuses by name, at every door that holds a
problem: the problem's own check of a run, the per-executor ``statistics_unavailable``
and the collector. The statistics it admits are checked twice: against closed forms of
a state of lattice tones, built in time on each grid, and against the field-grid state
the envelope state maps to on the same lattice.

**The closed forms.** A state of tones ``z(t) = sum_k c_k exp(i k d_omega t)`` at
absolute lattice bins ``k > 0`` is periodic on the window ``T``, so both grids hold it
exactly: the field grid as the real field ``Re z``, the envelope grid as
``z exp(-i m d_omega t)``. With the equal-flux measure its energy is
``(eps0 c / 2) T sum_k |c_k|^2`` per column of unit weight, and its spectral density at
bin ``k`` is ``(eps0 c / 2) T^2 |c_k|^2 / (2 pi)``: the energy ``T |c_k|^2`` of the
tone spread over one bin ``d_omega = 2 pi / T``. Neither form reads a weight of
:mod:`solprop.fourier`.
"""

import dataclasses
import functools

import numpy as np
import pytest

from backends.crystal_cases import (
    GRID,
    make_crystal_problem,
    make_envelope_crystal_problem,
)
from bounds import fft_bound, gamma
from envelope_grids import state_map, twin_envelope_grid
from solprop._ownership import hold
from solprop.backends.crystal_statistics import (
    CrystalReadings,
    MaskShares,
    collect_crystal,
)
from solprop.backends.numpy_ref.statistics import _refuse_inadmissible
from solprop.backends.session import statistics_unavailable
from solprop.constants import EPS0, C
from solprop.exceptions import BackendError, TranslationError
from solprop.grid import EnvelopeGrid, FieldGrid, TimeGrid
from solprop.stats import StatsSpec
from solprop.stats.catalogue import CRYSTAL_ENVELOPE_REFUSED, CRYSTAL_STATISTICS
from solprop.translate.crystal_tables import CrystalTables
from solprop.translate.problem import PropagationProblem, validate_run
from solprop.translate.routes import CrystalKind, crystal_tables_of
from solprop.translate.run_request import describe_run

_ADMITTED = tuple(sorted(CRYSTAL_STATISTICS - CRYSTAL_ENVELOPE_REFUSED))
"""The nine crystal statistics an envelope grid admits."""

_SPECTRA = ("beam_spectrum", "spectral_flux", "branch_spectrum", "region_spectrum")
"""The admitted statistics with a frequency axis last."""

_CONVERSION = 0.5 * EPS0 * C

_MASK_WARNING = 1e-3  # a test value: SEP 8 Appendix E sets none

_BRANCH_BANDS = ((20, 40), (45, 80))
"""Absolute lattice bins of each branch's tones, inclusive: apart, inside the band."""

_SPLIT = 42.5
"""A window edge between the branches' bands, in bins: on no bin of either grid."""

_SHARES = MaskShares(below=3.0, above=0.5, off_mask=0.25, on_mask=2.0)
"""A mask diagnostic for the collector to read; its sums are the pass's."""


def _twin(m: int | None) -> EnvelopeGrid:
    """The envelope grid on GRID's window and lattice, its carrier on bin `m`."""
    return twin_envelope_grid(GRID, order=2, m=m)


def _carrier_bin(grid: TimeGrid) -> int:
    return round(grid.omega0 / grid.d_omega)


def _absolute_bins(grid: TimeGrid) -> np.ndarray:
    """The absolute lattice bin of each stored bin, in storage order."""
    if isinstance(grid, FieldGrid):
        return np.arange(grid.n_omega)
    offsets = np.rint((grid.omega - grid.omega0) / grid.d_omega).astype(np.int64)
    return _carrier_bin(grid) + offsets


@functools.cache
def _envelope_problem(
    kind: CrystalKind, m: int = 41
) -> tuple[PropagationProblem, PropagationProblem]:
    """The shared field problem of `kind`, and a `kind` problem on its envelope twin.

    The envelope problem is assembled on :func:`_twin` with the carrier on bin `m`, in
    the same transverse space, with a zero launch and without a temporal absorber
    (``unqualified_envelope``), on the field problem's eight fixed steps, so that one
    run description serves both. Its axis, crop index and carrier are an envelope
    grid's own, so the contract's checks of an envelope grid pass and the statistics
    are what is refused. Of a problem the collector reads the route's kind, the grid
    kind and the transverse geometry, which the two share.
    """
    problem = make_crystal_problem(kind).problem
    grid = _twin(m)
    launch = np.zeros((problem.shape[0], 2, grid.n_omega), complex)
    envelope = make_envelope_crystal_problem(
        kind, grid, launch, unqualified_envelope=True
    ).problem
    assert envelope.grid_kind == "envelope"
    return problem, envelope


def _tables(problem: PropagationProblem) -> CrystalTables:
    tables = crystal_tables_of(problem.route)
    assert tables is not None
    return tables


def _envelope_tables(tables: CrystalTables, grid: EnvelopeGrid) -> CrystalTables:
    """The field tables' per-bin arrays and anchor moved onto the envelope grid's bins.

    The anchor is the field tables' absolute bin, found among the envelope grid's.
    """
    target = _absolute_bins(grid)
    inside = (target >= 0) & (target < GRID.n_omega)

    def moved(values: np.ndarray) -> np.ndarray:
        out = np.zeros((*values.shape[:-1], grid.n_omega), dtype=values.dtype)
        out[..., inside] = values[..., target[inside]]
        return hold(out)

    return dataclasses.replace(
        tables,
        admitted=moved(tables.admitted),
        field_map=moved(tables.field_map),
        spectral_rate=moved(tables.spectral_rate),
        anchor_bin=int(np.flatnonzero(target == tables.anchor_bin)[0]),
    )


@pytest.mark.parametrize("m", [41, 42, 55])
def test_the_moved_tables_keep_their_anchor(m):
    # The anchor names the same absolute bin on both grids, for any carrier bin.
    tables = _tables(_envelope_problem("line", 41)[0])
    grid = _twin(m)
    moved = _envelope_tables(tables, grid)
    assert _absolute_bins(grid)[moved.anchor_bin] == tables.anchor_bin
    assert moved.admitted[0, moved.anchor_bin]


def _spec(tables: CrystalTables, names=_ADMITTED) -> StatsSpec:
    """The admitted statistics, a window either side of the split, two q regions."""
    q_x = tables.q[:, 0]
    middle = 0.5 * (q_x.min() + q_x.max()) if len(q_x) > 1 else 1.0
    return StatsSpec(
        names=names,
        energy_windows=np.array([[0.0, _SPLIT], [_SPLIT, 200.0]]) * GRID.d_omega,
        spectral_regions=np.array(
            [[-np.inf, middle, -np.inf, np.inf], [middle, np.inf, -np.inf, np.inf]]
        ),
    )


def _collect(problem, grid, tables, state, spec) -> dict[str, np.ndarray]:
    return collect_crystal(
        spec,
        state,
        0.0,
        grid=grid,
        problem=problem,
        tables=tables,
        node_chunk=5,
        mask_warning=_MASK_WARNING,
        readings=CrystalReadings(absorbed_energy=None, mask_shares=_SHARES),
    )


def _tone_amplitudes(n_columns: int, seed: int) -> np.ndarray:
    """Random complex tone amplitudes ``c[column, branch, bin]``, V/m, on lattice bins.

    Each branch on its own band (:data:`_BRANCH_BANDS`), with non-zero phases.
    """
    rng = np.random.default_rng(seed)
    amplitudes = np.zeros((n_columns, 2, GRID.n_omega), dtype=complex)
    for branch, (low, high) in enumerate(_BRANCH_BANDS):
        shape = (n_columns, high - low + 1)
        amplitudes[:, branch, low : high + 1] = 1e6 * (
            rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
        )
    return amplitudes


def _stored(amplitudes: np.ndarray, grid: TimeGrid) -> np.ndarray:
    """The stored spectrum of the tones, synthesised in time on `grid`, raw forward DFT.

    The field grid stores ``rfft(Re z)``; the envelope grid ``fft(z e^{-i m dw t})``,
    on the grid's centred time axis. Phases are formed from integers.
    """
    n_t = grid.n_t
    sample = np.arange(n_t) - n_t // 2  # t_n / dt, the centred axis
    bins = np.arange(GRID.n_omega)
    if isinstance(grid, FieldGrid):
        # exp(i k dw t_n) = exp(2 pi i k (n - n_t/2) / n_t), from integers mod n_t.
        phase = np.exp(2j * np.pi * (np.outer(bins, sample) % n_t) / n_t)
        signal = np.real(amplitudes @ phase)
        return np.fft.rfft(signal, axis=-1)
    offsets = bins - _carrier_bin(grid)
    phase = np.exp(2j * np.pi * (np.outer(offsets, sample) % n_t) / n_t)
    return np.fft.fft(amplitudes @ phase, axis=-1)


def _closed_forms(
    amplitudes: np.ndarray, tables: CrystalTables, spec: StatsSpec
) -> dict[str, np.ndarray]:
    """The nine admitted statistics of the tones; spectra per absolute bin."""
    period = GRID.n_t * GRID.dt
    weight = tables.column_weight[:, None, None]
    energy = _CONVERSION * period * weight * np.abs(amplitudes) ** 2  # per bin
    density = energy * period / (2.0 * np.pi)
    q_x = tables.q[:, 0]
    region = np.stack(
        [
            np.sum(density[(low <= q_x) & (q_x < high)], axis=(0, 1))
            for low, high, _, _ in spec.spectral_regions
        ]
    )
    beam = np.sum(density, axis=(0, 1))
    split = int(np.ceil(_SPLIT))
    per_branch = np.sum(energy, axis=(0, 2))
    outside = np.sum(energy[~tables.product_box], axis=(0, 2))
    on_mask = _SHARES.on_mask
    return {
        "mask_shares": np.array(
            [
                _SHARES.below / on_mask,
                _SHARES.above / on_mask,
                _SHARES.off_mask / on_mask,
                on_mask / (_SHARES.below + _SHARES.above + _SHARES.off_mask + on_mask),
            ]
        ),
        "product_margin_share": outside / per_branch,
        "energy": np.asarray(np.sum(energy)),
        "branch_energy": per_branch,
        "energy_window": np.stack(
            [
                np.sum(energy[..., :split], axis=(0, 2)),
                np.sum(energy[..., split:], axis=(0, 2)),
            ]
        ),
        "beam_spectrum": beam,
        "spectral_flux": beam,
        "branch_spectrum": np.sum(density, axis=0),
        "region_spectrum": region,
    }


@pytest.mark.parametrize("name", sorted(CRYSTAL_ENVELOPE_REFUSED))
def test_envelope_problem_refuses_each_statistic_at_every_door(name):
    # Each door that holds a problem passes its grid kind: the problem's own check of
    # a run, the per-executor check, the reference backend's own admission and the
    # collector refuse the name on an envelope grid, with the catalogue's text, and
    # admit it on the field grid.
    field, envelope = _envelope_problem("line")
    request = make_crystal_problem("line").request
    spec = StatsSpec(names=("energy", name), energy_windows=np.array([[1e15, 3e15]]))
    run = describe_run(request.stepper, stats=spec)
    expected = f"{name} is unavailable on an envelope grid of the crystal route"
    with pytest.raises(TranslationError, match=expected):
        validate_run(envelope, run)
    validate_run(field, run)
    message = statistics_unavailable(envelope, spec.names)
    assert message is not None
    assert message.startswith(expected)
    assert message.endswith("it is available on a field grid")
    assert statistics_unavailable(field, spec.names) is None
    with pytest.raises(BackendError, match=expected):
        _refuse_inadmissible(envelope, spec)
    _refuse_inadmissible(field, spec)
    tables = _tables(envelope)
    state = np.zeros((tables.admitted.shape[0], 2, GRID.n_omega), complex)
    with pytest.raises(BackendError, match=expected):
        _collect(envelope, GRID, tables, state, spec)


def test_envelope_problem_admits_the_nine_at_every_door():
    field, envelope = _envelope_problem("line")
    request = make_crystal_problem("line").request
    spec = _spec(_tables(envelope))
    assert len(spec.names) == 9
    for problem in (field, envelope):
        validate_run(problem, describe_run(request.stepper, stats=spec))
        assert statistics_unavailable(problem, spec.names) is None


@pytest.mark.parametrize("kind", ["plane_wave", "line"])
@pytest.mark.parametrize("m", [41, 42])
def test_envelope_statistics_match_the_closed_forms_of_lattice_tones(kind, m):
    # The admitted energies and spectra of tones built in time on each grid against
    # their closed forms (module docstring): on the field grid, and on the envelope
    # grid about an odd and an even carrier bin. Field-grid weights on the envelope
    # grid would miss the energy by 2 n_t / (n_t - 1) in the interior.
    field, envelope = _envelope_problem(kind, m)
    grid = _twin(m)
    assert _carrier_bin(grid) == m
    tables_f = _tables(field)
    tables_e = _envelope_tables(tables_f, grid)
    spec = _spec(tables_f)
    amplitudes = _tone_amplitudes(tables_f.admitted.shape[0], seed=m)
    expected = _closed_forms(amplitudes, tables_f, spec)
    # Premises: both branches carry energy, each window holds one branch, and every
    # tone sits on a stored bin of the envelope grid.
    assert np.all(expected["branch_energy"] > 0.0)
    assert np.all(np.diag(expected["energy_window"]) > 0.0)
    assert not np.any(expected["energy_window"][[0, 1], [1, 0]])
    assert set(range(_BRANCH_BANDS[0][0], _BRANCH_BANDS[1][1] + 1)) <= set(
        _absolute_bins(grid).tolist()
    )
    for problem, on, tables in ((field, GRID, tables_f), (envelope, grid, tables_e)):
        state = _stored(amplitudes, on)
        values = _collect(problem, on, tables, state, spec)
        bins = _absolute_bins(on)
        n_terms = state.size
        assert set(values) == set(_ADMITTED)
        for name, value in values.items():
            reference = np.asarray(expected[name])
            if name in _SPECTRA:
                reference = reference[..., bins]
            # One transform of the synthesised samples, squared, then summed.
            bound = (2.0 * fft_bound(on.n_t) + gamma(n_terms)) * np.max(
                np.abs(reference)
            )
            error = float(np.max(np.abs(value - reference)))
            assert error <= bound, (on.kind, name, error, bound)


@pytest.mark.parametrize("kind", ["plane_wave", "line", "cartesian"])
@pytest.mark.parametrize("m", [41, 42])
def test_envelope_statistics_equal_their_field_twins(kind, m):
    # A field-grid state and the envelope state it maps to on one lattice (the shared
    # state map) give the same nine statistics, the spectra bin for bin at the same
    # absolute frequency; the weights by kind are the only difference.
    field, envelope = _envelope_problem(kind, m)
    grid = _twin(m)
    tables_f = _tables(field)
    tables_e = _envelope_tables(tables_f, grid)
    rng = np.random.default_rng(m)
    shape = (tables_f.admitted.shape[0], 2, GRID.n_omega)
    state_f = 1e6 * (rng.standard_normal(shape) + 1j * rng.standard_normal(shape))
    state_f *= tables_f.admitted[:, None, :]
    state_e = state_map(state_f, GRID, grid)
    spec = _spec(tables_f)
    values_f = _collect(field, GRID, tables_f, state_f, spec)
    values_e = _collect(envelope, grid, tables_e, state_e, spec)
    assert set(values_e) == set(_ADMITTED)
    bins = _absolute_bins(grid)
    # Premise: the state is on the band, which the envelope grid holds whole.
    assert np.all(values_f["branch_energy"] > 0.0)
    assert np.array_equal(
        np.flatnonzero(np.any(state_f, axis=(0, 1))),
        np.sort(bins[np.any(state_e, axis=(0, 1))]),
    )
    if kind != "plane_wave":
        assert np.all(values_f["product_margin_share"] > 0.0)
    for name in _ADMITTED:
        reference = values_f[name]
        if name in _SPECTRA:
            inside = (bins >= 0) & (bins < GRID.n_omega)
            safe = np.clip(bins, 0, GRID.n_omega - 1)
            reference = np.where(inside, reference[..., safe], 0.0)
        # Each side a sum of every sample's product of at most four factors (the
        # map's scale, the weights, the column weight, the measure): gamma(n + 4) each,
        # and the two sides' errors add. Relative to the value, never floored: the
        # spectra are far below one in SI units. A zero (the plane wave's margin
        # share) must be met exactly.
        scale = float(np.max(np.abs(reference)))
        bound = 2.0 * gamma(state_f.size + 4) * scale
        error = float(np.max(np.abs(values_e[name] - reference)))
        assert error <= bound, (name, error, bound)
