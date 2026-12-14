# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The crystal parity rows' reference side: their cases, premises and guards.

``backends/crystal_rows.py`` compares native with ``numpy_ref``; these tests hold
what that comparison stands on, with ``numpy_ref`` alone: every row builds a valid
problem with the features it claims, every rung runs on the reference
(``parity_ladder.reference``, the half of the ladder's check that reads the
reference), and switching the row's term off moves each guarded rung's reference by
more than ``parity_ladder.DETECTION`` of its bounds, so that a backend that dropped
the term cannot pass. Where a row claims both source terms, each term's own share of
the first stage clears the same thousand bounds.

The absorber rows (``crystal_rows.in_stage_rows`` and ``crystal_rows.split_rows``)
hold the same, their guard switching every absorber off, and the premises that let
a wrong absorber show: the temporal absorber removes a share of the energy, on a
pulse on its ramp and a beam whose transverse spectrum is not symmetric; the node
collar holds part of the beam; the cutoff rows have in-band samples off the mask and,
under the split, content there for the mask to remove; the non-uniform schedule's
steps differ.
"""

import dataclasses
import math
from collections.abc import Callable
from functools import partial
from typing import NamedTuple

import numpy as np
import pytest

import parity_ladder
from backends import crystal_rows
from backends.crystal_cases import CrystalVariant, make_crystal_variant, with_tables
from backends.crystal_runs import with_stats
from bounds import EPS, gamma, ladder_bound
from parity_ladder import DETECTION, Built, Row
from sessions.runs import run
from solprop.backends.numpy_ref import NumpyRefBackend
from solprop.backends.numpy_ref.workspace import AbsorbedLedger
from solprop.constants import EPS0, C
from solprop.fourier import energy_weights
from solprop.translate.problem import Translation


def _param(row: Row):
    marks = [pytest.mark.medium] if row.medium else []
    return pytest.param(row, id=row.id, marks=marks)


ROWS = [_param(row) for row in crystal_rows.base_rows()]

BOTH = [
    _param(row)
    for row in crystal_rows.base_rows()
    if row.axes["response"] == "chi2+kerr" and "linear" in row.rungs
]
"""The rows with both terms, once each (not their second row, the Kerr guard's)."""


def _share(row: Row, built: Built, other: Built, rung: str) -> float:
    """Return how far `other`'s reference is from the row's at `rung`, in bounds."""
    bound = row.rungs[rung](built)
    on = parity_ladder._field(parity_ladder.reference(built, rung, row))
    off = parity_ladder._field(parity_ladder.reference(other, rung, row))
    return parity_ladder._share(off, on, row.metric) / bound


@pytest.mark.parametrize("row", ROWS)
def test_a_row_builds_a_valid_problem_with_the_features_it_claims(row: Row):
    parity_ladder._check_declarations(row)
    case = crystal_rows.case_of(row)
    built = row.build()
    problem = built.problem
    problem.validate()
    tables = problem.route.tables  # pyright: ignore[reportAttributeAccessIssue]
    n_x, n_y = crystal_rows.transverse_shape(problem)
    columns = n_x * n_y
    assert problem.shape[0] == columns
    assert built.grid.n_to == case.oversampling * built.grid.n_t
    assert built.grid.n_to != built.grid.n_t
    if case.quadratic:
        assert crystal_rows.generic_tensor(tables.d_lab), (
            f"d_lab has a zero or two equal magnitudes: {np.asarray(tables.d_lab)}"
        )
    else:
        assert not np.any(tables.d_lab)
    assert tables.chi3 == case.chi3
    assert case.quadratic or case.chi3 != 0.0, "the row has no source term"
    assert all(np.cos(phase) != 1.0 for phase in case.phases)
    schedule = built.run_request.stepper.schedule
    assert schedule is not None and len(schedule.steps) == 8
    premises = row.expect[""]
    assert callable(premises) and premises(built), (
        "the row's premises fail on its build"
    )
    if case.kind == "cartesian":
        assert (n_x, n_y) == (9, 12)
        assert columns & (columns - 1) != 0, f"{columns} columns: a power of two"
    if case.kind == "plane_wave":
        assert built.options is None and columns == 1
        return
    # The reference plans the stated chunk, and it leaves a remainder.
    assert built.options is not None
    assert built.options.node_chunk == crystal_rows.NODE_CHUNK
    assert columns % crystal_rows.NODE_CHUNK != 0
    backend = parity_ladder._backend(NumpyRefBackend, built)
    try:
        assert backend._chunk_plan.chunk == crystal_rows.NODE_CHUNK
    finally:
        backend.close()


@pytest.mark.parametrize("row", ROWS)
def test_a_tilted_launch_is_off_the_axis(row: Row):
    """The launch's transverse power centroid is a quarter of a column off the axis.

    On each tilted axis, so that a backend that read ``q`` with the wrong sign
    reflects the beam and moves the source.
    """
    case = crystal_rows.case_of(row)
    built = row.build()
    problem = built.problem
    if case.kind == "plane_wave":
        assert case.tilt == (0.0, 0.0)
        return
    tables = problem.route.tables  # pyright: ignore[reportAttributeAccessIssue]
    power = np.sum(np.abs(np.asarray(problem.initial.field0)) ** 2, axis=(1, 2))
    q = np.asarray(tables.q)
    centroid = power @ q / np.sum(power)
    geometry = problem.transform.geometry
    assert geometry is not None
    for axis, spectral in enumerate(geometry.spectral_axes):
        if case.tilt[axis] != 0.0:
            spacing = float(np.min(np.diff(np.unique(np.asarray(spectral)))))
            assert abs(centroid[axis]) > 0.25 * spacing, (
                f"axis {axis}: the centroid is {centroid[axis]:.3g} rad/m, within a "
                f"quarter of the spacing {spacing:.3g} rad/m of the axis"
            )


@pytest.mark.parametrize("row", ROWS)
def test_every_rung_runs_on_the_reference_and_the_term_moves_it(row: Row):
    """Each rung's reference is finite and non-zero; each guarded rung's guard holds.

    The ladder's own guard: with the row's term switched off, the reference moves by
    more than ``DETECTION`` of the rung's bound.
    """
    built = row.build()
    off = dataclasses.replace(built, problem=row.switch_off(built.problem))
    assert parity_ladder.responses_held(built.problem) == ()
    for rung, bound_of in row.rungs.items():
        bound = bound_of(built)
        assert 0 < bound < 1e-10, f"{rung}: bound {bound:.3e}"
        reference = parity_ladder._field(parity_ladder.reference(built, rung, row))
        assert np.all(np.isfinite(reference)), f"{rung}: the reference is not finite"
        assert np.max(np.abs(reference)) > 0, f"{rung}: the reference is zero"
        if rung in row.unguarded:
            continue
        guard = _share(row, built, off, rung)
        assert guard > DETECTION, (
            f"{rung}: switching the term off moves the reference by {guard:.3g} "
            f"bounds, not more than {DETECTION:g}"
        )


@pytest.mark.parametrize("row", BOTH)
def test_each_term_of_two_has_its_own_share_of_the_first_stage(row: Row):
    """With both terms, each one's share of the derivative clears a thousand bounds.

    A term's share is the derivative less the derivative with that term zeroed,
    peak-normalised by the derivative: a backend that dropped either term would miss
    the reference by more than ``DETECTION`` bounds.
    """
    built = row.build()
    for switch_off in (crystal_rows.without_quadratic, crystal_rows.without_cubic):
        other = dataclasses.replace(built, problem=switch_off(built.problem))
        share = _share(row, built, other, "derivative")
        assert share > DETECTION, (
            f"{switch_off.__name__}: the term's share of the derivative is {share:.3g} "
            f"bounds, not more than {DETECTION:g}"
        )


QUADRATIC = [
    _param(row)
    for row in crystal_rows.base_rows()
    if crystal_rows.case_of(row).quadratic and "linear" in row.rungs
]
"""The rows with the χ⁽²⁾ term, once each (not a Kerr guard's second row)."""


@pytest.mark.parametrize("row", QUADRATIC)
def test_every_contraction_term_has_its_own_share_of_the_first_stage(row: Row):
    """Zeroing any one of ``d_lab``'s 18 entries moves the derivative by DETECTION.

    So that a backend that dropped, mis-indexed or mis-weighted any one contraction
    term (``d_lab[i, m]`` against the field product ``m`` into component ``i``) would
    miss the reference by more than a thousand bounds.
    """
    built = row.build()
    tables = built.problem.route.tables  # pyright: ignore[reportAttributeAccessIssue]
    d_lab = np.asarray(tables.d_lab)
    weakest = []
    for entry in np.ndindex(d_lab.shape):
        one_off = d_lab.copy()
        one_off[entry] = 0.0
        one_off.setflags(write=False)
        other = dataclasses.replace(
            built, problem=with_tables(built.problem, d_lab=one_off)
        )
        weakest.append((_share(row, built, other, "derivative"), entry))
    share, entry = min(weakest)
    assert share > DETECTION, (
        f"zeroing d_lab{list(entry)} moves the derivative by {share:.3g} bounds, not "
        f"more than {DETECTION:g}"
    )


def test_the_loss_row_decays_and_its_rate_moves_the_march():
    """``Re D`` is the ramped rate's ``-rate / 2``, never a gain, and it is felt.

    Its operator differs from the lossless twin's only in ``Re D``, which is
    ``-rate / 2`` on the mask and negative on nine tenths or more of the samples the
    launch lights (all but the lowest active bin's); and the eight steps without the
    rate are
    more than ``DETECTION`` bounds from the row's, so a backend that dropped
    ``Re D`` fails the ``steps`` rung.
    """
    (row,) = [one for one in crystal_rows.base_rows() if one.id.endswith("Re D")]
    case = crystal_rows.case_of(row)
    assert case.loss == crystal_rows.LOSS
    built = row.build()
    lossless_case = dataclasses.replace(case, loss=0.0)
    lossless = crystal_rows.built(lossless_case)
    phi = np.asarray(built.problem.linear.phi_constant)
    bare = np.asarray(lossless.problem.linear.phi_constant)
    assert np.array_equal(np.imag(phi), np.imag(bare))
    assert not np.any(np.real(bare))
    assert np.all(np.real(phi) <= 0.0)
    # The top active bin's rate is peak * 1.0, and D takes -(0 + rate) / 2: exact.
    assert -2.0 * np.real(phi).min() == crystal_rows.LOSS
    tables = built.problem.route.tables  # pyright: ignore[reportAttributeAccessIssue]
    rate = np.asarray(tables.spectral_rate)
    admitted = np.asarray(tables.admitted)
    for branch in (0, 1):
        assert np.array_equal(
            np.real(phi)[:, branch, :][admitted],
            np.broadcast_to(-0.5 * rate, admitted.shape)[admitted],
        )
    lit = np.abs(np.asarray(built.problem.initial.field0)).max(axis=1) > 0
    assert np.count_nonzero(lit & admitted & (rate > 0)) > 0.9 * np.count_nonzero(lit)
    assert built.problem.responses.temporal_absorber is None
    assert built.problem.split_crossing is None
    guard = _share(row, built, lossless, "steps")
    assert guard > DETECTION, f"the rate moves eight steps by {guard:.3g} bounds"


def test_the_plane_wave_refuses_a_tilt():
    with pytest.raises(ValueError, match="cannot be tilted"):
        make_crystal_variant(CrystalVariant("plane_wave", tilt=(1.0, 0.0)))


# --- the absorber rows ----------------------------------------------------------------


def _absorber_rows(keep: Callable[[CrystalVariant], bool]) -> list:
    """The absorber rows whose case `keep` accepts."""
    return [
        _param(row)
        for row in (*crystal_rows.in_stage_rows(), *crystal_rows.split_rows())
        if keep(crystal_rows.case_of(row))
    ]


ABSORBER_ROWS = _absorber_rows(lambda _: True)


def _energy(state: np.ndarray, built: Built, select: np.ndarray | None = None) -> float:
    """The equal-flux energy of SEP 8 section 4.4, on the samples `select` keeps."""
    tables = built.problem.route.tables  # pyright: ignore[reportAttributeAccessIssue]
    weights = np.asarray(tables.column_weight)[:, None, None] * energy_weights(
        built.grid.n_omega, built.grid.dt, kind="field"
    )
    power = weights * np.abs(state) ** 2
    if select is not None:
        power = np.where(select[:, None, :], power, 0.0)
    return 0.5 * EPS0 * C * math.fsum(power.ravel())


class SplitRun(NamedTuple):
    """What :func:`_split_run` reads of a reference run under the split scheme."""

    ledger: AbsorbedLedger
    pairs: list[tuple[np.ndarray, np.ndarray]]
    """Each step's masked state before its split and the state after it and its
    mask, in step order."""
    before_mask: list[np.ndarray]
    """Each step's state after its split factor, before the mask that ends it."""


def _split_run(built: Built) -> SplitRun:
    """Run the row's schedule on the reference with its absorbed-energy account.

    The states around each split are read by wrapping the workspace's split and the
    mask that ends it, which they then call unchanged.
    """
    problem, request = with_stats(
        Translation(built.problem, built.run_request), ("absorbed_energy",)
    )
    backend = NumpyRefBackend(problem, request, grid=built.grid, options=built.options)
    # A test value: no mask-share warning (SEP 8 Appendix E sets no level).
    backend.workspace.bind_crystal_statistics(mask_warning=None)
    workspace = backend.workspace
    pairs: list[tuple[np.ndarray, np.ndarray]] = []
    before_mask: list[np.ndarray] = []
    split, split_mask = workspace._split, workspace._split_mask

    def wrapped_split(masked, rate, dz, *, removed=None):
        after = split(masked, rate, dz, removed=removed)
        pairs.append((np.array(masked), np.array(after)))
        return after

    def wrapped_mask(state, removed):
        before_mask.append(np.array(state))
        return split_mask(state, removed)

    workspace._split, workspace._split_mask = wrapped_split, wrapped_mask
    run(backend, problem, request)
    ledger = workspace.absorbed_ledger
    assert ledger is not None
    return SplitRun(ledger, pairs, before_mask)


def _in_band_off_mask(built: Built) -> np.ndarray:
    """Each column's in-band samples off the mask M, (n_columns, n_omega)."""
    tables = built.problem.route.tables  # pyright: ignore[reportAttributeAccessIssue]
    active = np.asarray(built.problem.grids.active_mask)
    return active[None, :] & ~np.asarray(tables.admitted)


CUTOFF_OFF_MASK = {"line": 250, "cartesian": 2500}
"""The least in-band samples off M on the cutoff grids (measured: 275 and 2831)."""


@pytest.mark.parametrize("row", ABSORBER_ROWS)
def test_an_absorber_row_builds_a_valid_problem_with_the_features_it_claims(row: Row):
    """The premises; the steps rung at the row's own step count; the node chunk.

    The default grids have no in-band sample off M, so a band mask in place of M is
    invisible on them (only the cutoff rows can catch it); the cutoff grids have at
    least :data:`CUTOFF_OFF_MASK` of them.
    """
    parity_ladder._check_declarations(row)
    case = crystal_rows.case_of(row)
    built = row.build()
    built.problem.validate()
    premises = row.expect[""]
    assert callable(premises) and premises(built), (
        "the row's premises fail on its build"
    )
    schedule = built.run_request.stepper.schedule
    assert schedule is not None
    steps = row.rungs["steps"]
    assert isinstance(steps, partial) and steps.func is crystal_rows.field_bound
    assert steps.args == (len(schedule.steps),)
    assert steps(built) == crystal_rows.field_bound(len(case.step_lengths), built)
    if case.oversampling == 4:
        assert built.grid.n_to == 4 * built.grid.n_t
    off_mask = int(np.count_nonzero(_in_band_off_mask(built)))
    if case.cutoff:
        assert off_mask >= CUTOFF_OFF_MASK[case.kind], f"{off_mask} samples off M"
    else:
        assert off_mask == 0, f"{off_mask} in-band samples off M"
    if case.kind == "plane_wave":
        assert built.options is None
        return
    assert built.options is not None
    assert built.options.node_chunk == case.node_chunk == crystal_rows.NODE_CHUNK
    backend = parity_ladder._backend(NumpyRefBackend, built)
    try:
        assert backend._chunk_plan.chunk == case.node_chunk
    finally:
        backend.close()


@pytest.mark.parametrize("row", ABSORBER_ROWS)
def test_every_absorber_rung_runs_on_the_reference_and_the_absorbers_move_it(
    row: Row,
):
    """Each rung's reference is finite; without the absorbers it moves by DETECTION.

    Measured: 6.70e7 to 7.21e12 bounds over the rows and rungs.
    """
    built = row.build()
    off = dataclasses.replace(built, problem=row.switch_off(built.problem))
    assert not crystal_rows.in_stage_absorber(off.problem)
    assert not crystal_rows.split_absorber(off.problem)
    for rung, bound_of in row.rungs.items():
        bound = bound_of(built)
        assert 0 < bound < 1e-10, f"{rung}: bound {bound:.3e}"
        reference = parity_ladder._field(parity_ladder.reference(built, rung, row))
        assert np.all(np.isfinite(reference)), f"{rung}: the reference is not finite"
        guard = _share(row, built, off, rung)
        assert guard > DETECTION, (
            f"{rung}: switching the absorbers off moves the reference by {guard:.3g} "
            f"bounds, not more than {DETECTION:g}"
        )


def _without_temporal(problem):
    """Return the problem with the temporal absorber and its split removed only."""
    responses = dataclasses.replace(
        problem.responses, temporal_absorber=None, temporal_absorber_fine=None
    )
    return dataclasses.replace(problem, responses=responses, split_crossing=None)


def _without_collar(problem):
    """Return the problem with the node rate zeroed only."""
    geometry = problem.transform.geometry
    assert geometry is not None
    zeros = np.zeros_like(geometry.absorber_rate)
    zeros.setflags(write=False)
    transform = dataclasses.replace(
        problem.transform, geometry=dataclasses.replace(geometry, absorber_rate=zeros)
    )
    return dataclasses.replace(
        problem, route=dataclasses.replace(problem.route, transform=transform)
    )


@pytest.mark.parametrize(
    "row", _absorber_rows(lambda case: case.absorber == "temporal" and case.collar)
)
def test_each_absorber_of_a_combined_row_moves_it_alone(row: Row, record_property):
    """Either absorber of a collar and temporal row, alone off, moves it by DETECTION.

    The row's own guard switches both off, so it passes with one of them inert; this
    switches each off alone, the other kept, and compares at the ``steps`` rung.
    Measured: the temporal absorber alone 1.76e9 to 2.52e9 bounds, the collar alone
    6.30e7 to 8.14e7.
    """
    built = row.build()
    problem = built.problem
    # Premises: both absorbers are present.
    geometry = problem.transform.geometry
    assert problem.responses.temporal_absorber is not None
    assert geometry is not None and np.any(geometry.absorber_rate)
    switches = (("temporal", _without_temporal), ("collar", _without_collar))
    for absorber, switch in switches:
        other = dataclasses.replace(built, problem=switch(problem))
        guard = _share(row, built, other, "steps")
        record_property(f"{absorber} alone off", guard)
        assert guard > DETECTION, (
            f"switching the {absorber} absorber off alone moves the reference by "
            f"{guard:.3g} bounds, not more than {DETECTION:g}"
        )


REMOVED = 4e-2
"""The least share of the launch energy the temporal absorber removes over a row's
schedule (measured: 4.85e-2 to 7.30e-2)."""

ASYMMETRY = 1e-3
"""How far apart, relative to the peak, ``|a(k)|`` and ``|a(-k)|`` must be somewhere
on a tilted launch (measured: 0.81 on the line, 0.89 on the plane)."""


@pytest.mark.parametrize(
    "row", _absorber_rows(lambda case: case.absorber == "temporal" and not case.cutoff)
)
def test_a_temporal_row_s_pulse_is_on_the_ramp_and_the_absorber_takes_energy(row: Row):
    """The pulse peaks within a sample of its delay; the absorber removes a share.

    The share is the energy without the absorbers less the energy with them, after
    the row's steps, over the launch's: more than :data:`REMOVED`, so a missing half
    or a wrong scale moves the field by far more than its bound. On a tilted launch
    ``|a(k)|`` differs from ``|a(-k)|`` by :data:`ASYMMETRY` of the peak, so that a
    temporal factor applied per stored column, not per node, shows.
    """
    case = crystal_rows.case_of(row)
    built = row.build()
    grid = built.grid
    launch = np.asarray(built.problem.initial.field0)
    signal = np.fft.irfft(launch[:, 0, :], n=grid.n_t, axis=-1)
    peak = float(np.asarray(grid.t)[np.argmax(np.sum(signal**2, axis=0))])
    assert abs(peak - case.delay) <= grid.dt, f"the pulse peaks at {peak:.4e} s"
    off = dataclasses.replace(built, problem=row.switch_off(built.problem))
    on_field = parity_ladder._field(parity_ladder.reference(built, "steps", row))
    off_field = parity_ladder._field(parity_ladder.reference(off, "steps", row))
    removed = (_energy(off_field, built) - _energy(on_field, built)) / _energy(
        launch, built
    )
    assert removed > REMOVED, f"the absorber removes {removed:.3e} of the launch"
    if not any(case.tilt):
        return
    tables = built.problem.route.tables  # pyright: ignore[reportAttributeAccessIssue]
    q = np.asarray(tables.q)
    profile = np.sqrt(np.sum(np.abs(launch) ** 2, axis=(1, 2)))
    tolerance = 1e-6 * float(np.max(np.abs(q)))  # columns on a grid: exact pairs
    differences = [
        abs(profile[column] - profile[mirror[0]])
        for column in range(len(q))
        if (
            mirror := np.flatnonzero(np.all(np.abs(q + q[column]) <= tolerance, 1))
        ).size
    ]
    asymmetry = max(differences) / float(profile.max())
    assert asymmetry > ASYMMETRY, f"|a(k)| and |a(-k)| differ by {asymmetry:.3e}"


COLLAR_SHARE = 1.7e-3
"""The least share of the launch's energy on the nodes with a non-zero collar rate
(measured: 3.494e-3 on the line, whose beam is between the collar's two sides,
0.99997 on the plane, where the collar covers 431 of the 440 nodes)."""


@pytest.mark.parametrize("row", _absorber_rows(lambda case: case.collar))
def test_a_collar_row_s_beam_reaches_the_collar(row: Row):
    """The rate acts on a quarter of the nodes and more, where part of the beam is.

    On the plane ``n_x != n_y`` and the rate is not symmetric under transposition,
    so a collar read in ``(y, x)`` order shows.
    """
    built = row.build()
    problem = built.problem
    geometry = problem.transform.geometry
    assert geometry is not None
    rate = np.asarray(geometry.absorber_rate)
    assert np.count_nonzero(rate) > rate.size / 4
    n_x, n_y = geometry.shape
    launch = np.asarray(problem.initial.field0)
    nodes = np.fft.ifft2(launch.reshape(n_y, n_x, -1), axes=(0, 1)).reshape(
        launch.shape
    )
    power = np.sum(
        np.abs(nodes) ** 2
        * energy_weights(built.grid.n_omega, built.grid.dt, kind="field"),
        axis=(1, 2),
    )
    share = float(power[rate > 0].sum() / power.sum())
    assert share > COLLAR_SHARE, f"{share:.3e} of the beam on the collar's nodes"
    if crystal_rows.case_of(row).kind == "cartesian":
        assert n_x != n_y
        transposed = rate.reshape(n_x, n_y).T.reshape(-1)
        assert np.max(np.abs(rate - transposed)) > 0.1 * rate.max()


OFF_MASK_ENERGY = 1e-8
"""The least in-band energy off M after the first split factor, over the launch's
(measured: 1.41e-7 on the cutoff line, 8.81e-8 on the cutoff plane)."""

MASK_SHARE = (1e-4, 3e-4)
"""The mask's share of the split's whole removal (measured: 1.7543e-4 on the cutoff
line, 1.6227e-4 on the plane)."""


@pytest.mark.parametrize(
    "row", _absorber_rows(lambda case: case.cutoff and case.scheme == "split_step")
)
def test_the_cutoff_split_leaves_content_off_the_mask_for_the_mask_to_remove(row: Row):
    """After the first split factor, before its mask, content is off M in band.

    More than :data:`OFF_MASK_ENERGY` of the launch's energy, and the mask after the
    split removes :data:`MASK_SHARE` of the split's removal over the run (the
    reference's absorbed-energy account): a missing or misplaced mask after the
    split moves these rows' fields (their ``one_step`` and ``steps`` rungs).
    """
    built = row.build()
    split = _split_run(built)
    off_mask = _energy(split.before_mask[0], built, _in_band_off_mask(built)) / (
        _energy(np.asarray(built.problem.initial.field0), built)
    )
    ledger = split.ledger
    assert off_mask > OFF_MASK_ENERGY, f"{off_mask:.3e} of the launch off M in band"
    share = ledger.mask_after_split / ledger.temporal
    assert MASK_SHARE[0] < share < MASK_SHARE[1], f"the mask removes {share:.3e}"


@pytest.mark.parametrize(
    "row", _absorber_rows(lambda case: case.scheme == "split_step")
)
def test_the_split_removal_clears_its_bound(row: Row):
    """The split's removal over the run is above DETECTION removal bounds.

    The bound is ``crystal_rows.split_removal_bound`` of the reference's states
    around each split. So a native split whose removal, ``E(before) - E(after)``
    summed over the steps, is missing moves it by more than ``DETECTION`` bounds
    (measured: 2.10e8 bounds on the line split and 5.48e6 on the cutoff line split).
    The mask's part of the removal is not claimed: it is under ``DETECTION`` bounds
    (measured: at most 961.6, on the cutoff line), so a check of the removal does not
    see a missing mask after the split, which the field rungs hold.
    """
    built = row.build()
    split = _split_run(built)
    ledger = split.ledger
    assert len(split.pairs) == len(crystal_rows.case_of(row).step_lengths)
    bound = crystal_rows.split_removal_bound(split.pairs, built)
    assert ledger.temporal > DETECTION * bound, (
        f"the split removes {ledger.temporal / bound:.3g} bounds"
    )


def test_a_variant_refuses_a_loss_beside_an_absorber_and_a_rate_beside_a_collar():
    with pytest.raises(ValueError, match="loss must be 0"):
        make_crystal_variant(CrystalVariant("line", loss=1.0, absorber="temporal"))
    with pytest.raises(ValueError, match="node_rate_peak needs collar=False"):
        make_crystal_variant(CrystalVariant("line", collar=True, node_rate_peak=1.0))


def test_the_non_uniform_schedule_has_unequal_steps():
    """No two consecutive steps are equal; the first is 20 % from their mean."""
    (row,) = [one for one in crystal_rows.split_rows() if "non-uniform" in one.id]
    schedule = row.build().run_request.stepper.schedule
    assert schedule is not None
    steps = np.asarray(schedule.steps)
    assert np.all(np.diff(steps) != 0.0)
    assert abs(steps[0] / steps.mean() - 1.0) > 0.2


@pytest.mark.parametrize("row", ROWS)
def test_the_existing_rows_bounds_are_unchanged(row: Row):
    """Without an absorber every rung's bound is the one before the absorbers.

    The bound as it was written before them, restated here: ``32 eps (ceil log2 n_to
    + ceil log2 n_x + ceil log2 n_y) + gamma(40)`` per evaluation, seven a step,
    through ``ladder_bound``; bit for bit, since the additions are nothing on a row
    without an absorber.
    """
    built = row.build()
    assert not crystal_rows.in_stage_absorber(built.problem)
    assert not crystal_rows.split_absorber(built.problem)
    geometry = built.problem.transform.geometry
    n_x, n_y = (1, 1) if geometry is None else geometry.shape
    depth = (
        math.ceil(math.log2(built.grid.n_to))
        + math.ceil(math.log2(n_x))
        + math.ceil(math.log2(n_y))
    )
    per_evaluation = 32 * EPS * depth + gamma(40)
    steps = {"source": 0, "derivative": 0, "linear": 1, "one_step": 1, "steps": 8}
    for rung, bound_of in row.rungs.items():
        evaluations = max(1, 7 * steps[rung])
        before = ladder_bound(
            "native", evaluations * per_evaluation, built.grid.n_to, evaluations
        )
        assert bound_of(built) == before, rung
