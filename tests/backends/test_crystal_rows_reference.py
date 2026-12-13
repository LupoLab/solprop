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
"""

import dataclasses

import numpy as np
import pytest

import parity_ladder
from backends import crystal_rows
from backends.crystal_cases import CrystalVariant, make_crystal_variant, with_tables
from parity_ladder import DETECTION, Built, Row
from solprop.backends.numpy_ref import NumpyRefBackend


def _param(row: Row):
    marks = [pytest.mark.medium] if row.medium else []
    return pytest.param(row, id=row.id, marks=marks)


ROWS = [_param(row) for row in crystal_rows.rows()]

BOTH = [
    _param(row)
    for row in crystal_rows.rows()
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
    for row in crystal_rows.rows()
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
    (row,) = [one for one in crystal_rows.rows() if one.id.endswith("Re D")]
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
