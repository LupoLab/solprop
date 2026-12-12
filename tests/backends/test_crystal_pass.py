# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The reference backend's crystal pass and its sample mask (SEP 8).

The mask ``M`` of SEP 8 section 4.5 admits a (column, frequency) sample to the
two-branch state or zeroes it; both branches of a sample share it.

The pass (SEP 8 section 6.7) synthesises the laboratory field from the branch
amplitudes, forms the quadratic polarisation in time and projects it back onto the
branches. Its tests compare it with a brute-force evaluation written here with NumPy
alone and the full 3 x 3 x 3 tensor, and check the energy identity of section 4.4
(V-M6) on the pass's own output.
"""

import dataclasses
import functools
import re
import tracemalloc

import numpy as np
import pytest

from backends.crystal_cases import KINDS, make_crystal_problem
from backends.session_rows import small_loss
from bounds import assert_within, fft_bound, gamma
from runtime_types import unchecked
from solprop.backends.numpy_ref.crystal_pass import CrystalPass
from solprop.backends.numpy_ref.passes.stepping import apply_sample_mask
from solprop.constants import EPS0, C
from solprop.crystal import source_map
from solprop.crystal.branches import ForwardBranches
from solprop.exceptions import BackendError
from solprop.fourier import energy_weights
from solprop.translate.routes import crystal_tables_of

# The contracted index of each ordered pair (j, k): (xx, yy, zz, yz, xz, xy).
_VOIGT = np.array([[0, 5, 4], [5, 1, 3], [4, 3, 2]])

AMPLITUDE = 1e8  # V/m, the random state's scale


def test_apply_sample_mask_zeroes_off_the_mask_per_column():
    # SEP 8 section 4.5, the mask M on the two-branch state (V-E1): one sample off the
    # mask in each column, at a different frequency in each.
    state = np.ones((3, 2, 5), dtype=complex)
    admitted = np.ones((3, 5), dtype=bool)
    admitted[0, 1] = admitted[1, 4] = admitted[2, 0] = False
    masked = apply_sample_mask(state, admitted)
    expected = np.ones((3, 2, 5), dtype=complex)
    expected[0, :, 1] = expected[1, :, 4] = expected[2, :, 0] = 0.0
    # Structural: a mask multiplies by exactly one or zero.
    assert np.array_equal(masked, expected)
    # A new array, so that a state aliased elsewhere is never zeroed in place.
    assert not np.shares_memory(masked, state)
    assert np.array_equal(state, np.ones((3, 2, 5), dtype=complex))


@functools.cache
def _built(kind, off_mask=False):
    """A built problem and a random state, zero off the mask (cached per case)."""
    problem = make_crystal_problem(kind, off_mask=off_mask).problem
    tables = crystal_tables_of(problem.route)
    assert tables is not None
    rng = np.random.default_rng(2026)
    shape = (tables.admitted.shape[0], 2, tables.admitted.shape[1])
    state = AMPLITUDE * (rng.standard_normal(shape) + 1j * rng.standard_normal(shape))
    state = np.where(tables.admitted[:, None, :], state, 0.0)
    # Shared by every test of the case: read-only, so that no test can change another's.
    state.setflags(write=False)
    return problem, tables, state


# The off-mask configuration has in-band samples off the mask on line and Cartesian
# grids; a random state on the mask drives products onto them.
_ALL_CASES = [(kind, False) for kind in KINDS] + [
    ("line", True),
    ("cartesian", True),
]


@pytest.fixture(params=KINDS)
def case(request):
    """A built problem of each kind and a random state, zero off the mask."""
    return _built(request.param)


@pytest.fixture(params=_ALL_CASES, ids=lambda case: "-".join(map(str, case)))
def any_case(request):
    """`case`, and the line and Cartesian off-mask configurations."""
    return _built(*request.param)


def _uniform_state(tables) -> np.ndarray:
    """A state of AMPLITUDE on both branches of every admitted sample."""
    admitted = np.repeat(tables.admitted[:, None, :], 2, axis=1)
    return np.where(admitted, AMPLITUDE + 0.0j, 0.0)


def _transverse_shape(problem) -> tuple[int, int] | None:
    """The stored columns' (n_y, n_x), x fastest; None on the plane wave."""
    geometry = problem.transform.geometry
    return None if geometry is None else (geometry.shape[1], geometry.shape[0])


def _brute_force(problem, tables, state):
    """Return (E~, P~), each (3, n_modes, n_omega), in the kernel convention.

    The field is synthesised per sample and carried to the lab nodes and to time with
    NumPy's own transforms, times the pad scale. The inverse transverse transform comes
    first: only after the transverse sum is each node's time signal real, which the
    inverse real transform assumes. The polarisation is the explicit triple sum over
    the full tensor, times the temporal window; it goes back by the real forward
    transform in time first (its input must be real), the crop, then the transverse
    transform.
    """
    grids = problem.grids
    n_modes, n_omega = tables.admitted.shape
    spectrum = np.einsum("ckjb,cjb->kcb", tables.field_map, state)
    shape = _transverse_shape(problem)
    nodes = spectrum
    if shape is not None:
        nodes = np.fft.ifft2(nodes.reshape(3, *shape, n_omega), axes=(1, 2))
        nodes = nodes.reshape(3, n_modes, n_omega)
    fine = np.zeros((3, n_modes, grids.n_to // 2 + 1), complex)
    fine[..., grids.crop_index] = nodes
    field = grids.pad_scale * np.fft.irfft(fine, n=grids.n_to, axis=-1)
    # d_ijk from the contracted (3, 6) table, symmetric in j and k.
    tensor = tables.d_lab[:, _VOIGT]
    polarisation = 2.0 * EPS0 * np.einsum("ijk,jct,kct->ict", tensor, field, field)
    polarisation *= grids.t_window_fine
    back = np.fft.rfft(polarisation, axis=-1)[..., grids.crop_index]
    if shape is not None:
        back = np.fft.fft2(back.reshape(3, *shape, n_omega), axes=(1, 2))
        back = back.reshape(3, n_modes, n_omega)
    return spectrum, back


def _unit_evaluate(crystal_pass, problem, state):
    """The pass's source with no window, propagator or absorber: S = p F^T P~."""
    return crystal_pass.evaluate(
        state,
        problem.responses.prefactor_constant,
        np.ones(problem.grids.omega.size),
        np.ones_like(state),
    )


def test_crystal_pass_matches_brute_force(any_case):
    # SEP 8 section 6.7, steps 1 to 4: the pass against the brute-force evaluation of
    # the same polarisation, projected the same way (section 4.3, sum_k F_kj P~_k).
    problem, tables, state = any_case
    n_modes = tables.admitted.shape[0]
    crystal_pass = CrystalPass(problem, node_chunk=n_modes)
    scratch = crystal_pass.polarisation(state)
    off_mask = problem.grids.active_mask & ~tables.admitted
    if np.any(off_mask):
        # SEP 8 section 4.5: in-band samples off the mask receive polarisation, so
        # the case is not vacuous; measured 27 % (line) and 31 % (Cartesian) of the
        # norm before projection.
        share = np.linalg.norm(scratch[:, off_mask]) / np.linalg.norm(scratch)
        assert share > 0.2, share
    found = crystal_pass.project(scratch)
    # The projection is zero off the mask, exactly: the field map is (class P).
    assert not np.any(np.where(tables.admitted[:, None, :], 0.0, found))
    _, polarisation = _brute_force(problem, tables, state)
    expected = np.einsum("ckjb,kcb->cjb", tables.field_map, polarisation)
    # Rounding (class R): the two evaluations differ only by their two transform pairs,
    # in time (n_to) and across the columns (n_modes; none on the plane wave), each
    # bounded by fft_bound; a safety factor of 4 covers the quadratic product, which
    # doubles a field's relative error. Measured 7.7e-5, 6.2e-5 and 5.4e-5 of the
    # bound (plane wave, line, Cartesian).
    bound = 4.0 * (fft_bound(problem.grids.n_to) + fft_bound(n_modes))
    assert_within(found, expected, bound, what=problem.route.kind)


@pytest.mark.parametrize(
    ("kind", "chunk"),
    [("plane_wave", 1)]
    + [(kind, chunk) for kind in ("line", "cartesian") for chunk in (1, 2, 3, None)],
)
def test_crystal_pass_is_chunk_invariant(kind, chunk):
    # SEP 8 section 6.7: each node row is transformed and contracted on its own, so a
    # chunk of one node, an even chunk, a chunk that divides neither 16 nor 128, and
    # all nodes agree. Not to the bit: the batched real transforms of scipy.fft
    # compute rows in pairs of SIMD lanes and an odd row out by a scalar path, whose
    # last bits differ, so which path a row takes depends on the chunk. Measured
    # 1.4e-16 to 2.2e-16 relative for chunks 1 and 3. Chunk 2 is bit-identical to all
    # nodes on the machine this was written on (every row is paired), but the pairing
    # is the library's and the lane count the platform's, so it is held to the bound.
    problem, tables, state = _built(kind)
    n_modes = tables.admitted.shape[0]
    reference = CrystalPass(problem, node_chunk=n_modes)
    expected = reference.project(reference.polarisation(state))
    chunk = n_modes if chunk is None else chunk
    chunked = CrystalPass(problem, node_chunk=chunk)
    found = chunked.project(chunked.polarisation(state))
    if chunk == n_modes:
        # Determinism: the same chunking twice, the same operations, the same bits
        # (class P). The plane wave has one node, so this is its only chunk.
        assert np.array_equal(found, expected)
        return
    # Rounding (class R): one temporal transform pair of length n_to differs.
    # Measured 1.3e-4 to 2.1e-4 of the bound.
    assert_within(found, expected, fft_bound(problem.grids.n_to), what="chunks")


def test_crystal_pass_plane_wave_uses_no_transverse_transform(monkeypatch):
    # SEP 8 section 6.7: the plane wave is one node with no transverse axis, so the
    # pass takes no transverse transform at all.
    problem = make_crystal_problem("plane_wave").problem

    def _refuse(*args, **kwargs):
        raise AssertionError("a transverse transform on the plane wave")

    monkeypatch.setattr(np.fft, "fft2", _refuse)
    monkeypatch.setattr(np.fft, "ifft2", _refuse)
    tables = crystal_tables_of(problem.route)
    assert tables is not None
    state = _uniform_state(tables)
    source = _unit_evaluate(CrystalPass(problem, node_chunk=1), problem, state)
    assert np.any(source != 0.0)


def test_crystal_pass_source_is_minus_i_times_source_map(any_case):
    # SEP 8 sections 4.4 and 6.4 (V-M5, the end of the pass): the kernel's source on
    # the mask is -i crop times the crystal package's source map, omega/(2 eps0 c)
    # F_E^T, read on the same table, times the polarisation spectrum.
    problem, tables, state = any_case
    crystal_pass = CrystalPass(problem, node_chunk=tables.admitted.shape[0])
    polarisation = crystal_pass.polarisation(state)
    source = _unit_evaluate(crystal_pass, problem, state)

    column, bin_ = np.nonzero(tables.admitted)
    branches = ForwardBranches(
        k_z=np.zeros((column.size, 2)),
        electric=np.ascontiguousarray(tables.field_map[column, :, :, bin_]),
        magnetic=np.zeros((column.size, 3, 2)),
        omega=problem.grids.omega[bin_],
        k_x=tables.q[column, 0],
        k_y=tables.q[column, 1],
    )
    # (samples, branch, component) times (samples, 1, component).
    terms = (
        -1j
        * problem.grids.crop_scale
        * source_map(branches)
        * polarisation[:, column, bin_].T[:, None, :]
    )
    expected = np.sum(terms, axis=-1)
    # Rounding (class R): either side forms omega crop / (2 eps0 c) in a few roundings
    # and a sum of three products; 8 eps of the sum of the magnitudes covers both.
    # Measured 0.21, 0.23 and 0.31 of the bound, worst sample.
    limit = gamma(8) * np.sum(np.abs(terms), axis=-1)
    assert_within(
        source[column, :, bin_], expected, limit, elementwise=True, what="source"
    )
    # Off the mask the field map is zero, and so is the source, exactly (class P).
    assert not np.any(np.where(tables.admitted[:, None, :], 0.0, source))


def test_crystal_pass_energy_identity_per_sample(case):
    # SEP 8 section 4.4 (V-M6), per sample: the source S = -i omega crop/(2 eps0 c)
    # F^T P~ gives eps0 c sum_j Re(a_j^* S_j) = (omega crop / 2) Im(E~^* . P~) in the
    # kernel convention, -(omega/2) Im of the optics-convention product (the
    # conjugation flips its sign). E~ is the brute-force synthesis; P~ is the pass's
    # own, since the identity is between a source and the polarisation it was made
    # from (the brute-force P~ differs from it by transform rounding, which is
    # normwise, not per sample, and is bounded by the brute-force test above).
    problem, tables, state = case
    crystal_pass = CrystalPass(problem, node_chunk=tables.admitted.shape[0])
    polarisation = crystal_pass.polarisation(state)
    source = _unit_evaluate(crystal_pass, problem, state)
    spectrum, _ = _brute_force(problem, tables, state)
    found = EPS0 * C * np.sum(np.real(np.conj(state) * source), axis=1)
    half = 0.5 * problem.grids.omega * problem.grids.crop_scale
    expected = half * np.imag(np.sum(np.conj(spectrum) * polarisation, axis=0))
    # Rounding (class R): 16 eps of the sum of the magnitudes of the six products
    # a_j^* F_kj P~_k at each sample, the summands whose rounding the two sides carry;
    # the branch terms after their sum over k can cancel below it. Measured 0.09,
    # 0.13 and 0.18 of the bound, worst sample.
    magnitude = np.einsum(
        "cjb,ckjb,kcb->cb",
        np.abs(state),
        np.abs(tables.field_map),
        np.abs(polarisation),
    )
    limit = gamma(16) * half * magnitude
    assert_within(found, expected, limit, elementwise=True, what="per sample")


def _work(problem, tables, state, crystal_pass):
    """Return (sum, sum of magnitudes) of eps0 c w_c w_b Re(a^* S) over the samples."""
    source = _unit_evaluate(crystal_pass, problem, state)
    weights = tables.column_weight[:, None, None] * energy_weights(
        problem.grids.omega.size, problem.grids.dt, kind="field"
    )
    terms = EPS0 * C * weights * np.real(np.conj(state) * source)
    return float(np.sum(terms)), float(np.sum(np.abs(terms)))


def test_crystal_pass_energy_identity_total(case):
    # SEP 8 section 4.4 (V-M6), in total: for a Kleinman tensor the quadratic
    # polarisation is the gradient of a cubic energy, so the source does no net work.
    # Every triplet w3 = w1 + w2 with all three in the band cancels by w3 - w1 - w2 =
    # 0 (the fine Nyquist lies above twice the highest active bin, so no sum aliases),
    # and a triplet with a frequency out of the band or off the mask has a zero field
    # there. The temporal window breaks this, since a windowed P is not a gradient, and
    # the random state fills the window: the identity holds with the window all ones.
    problem, tables, state = case
    n_modes = tables.admitted.shape[0]
    windowed, scale = _work(
        problem, tables, state, CrystalPass(problem, node_chunk=n_modes)
    )
    # Recorded, not a bound: with the window on the total is far above rounding,
    # measured 5.3e-4, 1.6e-4 and 1.0e-4 of the magnitudes.
    assert abs(windowed) > 1e-6 * scale
    grids = dataclasses.replace(
        problem.grids, t_window_fine=np.ones(problem.grids.n_to)
    )
    unwindowed = dataclasses.replace(problem, grids=grids)
    total, scale = _work(
        problem, tables, state, CrystalPass(unwindowed, node_chunk=n_modes)
    )
    # Rounding (class R): the total cancels triplet by triplet, so what is left is the
    # rounding of one temporal transform pair, fft_bound(n_to) (1.0e-12 here), of the
    # sum of the magnitudes. Measured 5.0e-18, 7.3e-18 and 2.6e-18 of the magnitudes;
    # with d12 perturbed by 5 % of the largest element (not Kleinman) 2.9e-3, 5.3e-4
    # and 1.4e-4.
    bound = fft_bound(problem.grids.n_to)
    assert abs(total) <= bound * scale

    # The same total from the brute-force spectra: crop/2 sum w_c w_b omega Im(E~*.P~).
    spectrum, polarisation = _brute_force(unwindowed, tables, state)
    side = (
        0.5
        * problem.grids.crop_scale
        * tables.column_weight[:, None]
        * energy_weights(problem.grids.omega.size, problem.grids.dt, kind="field")
        * problem.grids.omega
        * np.imag(np.sum(np.conj(spectrum) * polarisation, axis=0))
    )
    assert abs(float(np.sum(side))) <= bound * float(np.sum(np.abs(side)))


def test_crystal_pass_refuses_another_route_and_a_bad_chunk():
    # The pass reads a crystal route's tables and walks the nodes in chunks of at
    # least one.
    problem, _, state = _built("line")
    for chunk in (0, -1, True, np.int64(0)):
        message = re.escape(f"positive integer, got {chunk!r}")
        with pytest.raises(BackendError, match=message):
            CrystalPass(problem, node_chunk=chunk)
    # A non-integer is refused by name too where no type checker runs, as in
    # production.
    refused = object.__new__(CrystalPass)
    with pytest.raises(BackendError, match=re.escape("positive integer, got 1.5")):
        unchecked(CrystalPass.__init__)(refused, problem, node_chunk=1.5)
    # A NumPy integer is a chunk like the Python one (class P).
    numpy_chunk = CrystalPass(problem, node_chunk=np.int64(3))
    python_chunk = CrystalPass(problem, node_chunk=3)
    assert np.array_equal(
        numpy_chunk.project(numpy_chunk.polarisation(state)),
        python_chunk.project(python_chunk.polarisation(state)),
    )
    other = small_loss().problem
    with pytest.raises(BackendError, match="needs a crystal route, got the cartesian"):
        CrystalPass(other, node_chunk=1)


def test_crystal_pass_peak_per_node_and_sample():
    # SEP 8 section 6.8: per (column, bin) the pass holds its 48 B scratch, and the
    # 32 B projection beside it while projecting; the transverse transforms run in
    # place. Per node of a chunk it holds the field and the core's products and
    # polarisation, 12 n_to reals, beside the scratch. The two phases are measured
    # apart, so that neither hides the other.
    problem = make_crystal_problem("cartesian").problem
    tables = crystal_tables_of(problem.route)
    assert tables is not None
    samples = tables.admitted.size
    n_to = problem.grids.n_to
    state = _uniform_state(tables)
    for chunk in (1, 16):
        crystal_pass = CrystalPass(problem, node_chunk=chunk)
        crystal_pass.project(crystal_pass.polarisation(state))  # warm-up
        tracemalloc.start()
        try:
            polarisation = crystal_pass.polarisation(state)
            synthesis_peak = tracemalloc.get_traced_memory()[1]
            tracemalloc.reset_peak()
            crystal_pass.project(polarisation)
            projection_peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        del polarisation
        # Slack: the coarse chunk copies are a few KiB, and the projection's einsum
        # holds 26 KiB of casting buffers whatever the size (measured). One more
        # component volume (16 B per sample, 258 KiB), such as an assigned rather
        # than in-place transverse transform, or one more field per node at 16 nodes
        # (3 n_to reals each, 192 KiB) fails it. Measured: synthesis 48 B per sample
        # plus 12.6 (1 node) and 12.1 (16 nodes) n_to reals per node; projection
        # 80 B per sample plus 26 KiB.
        node_bound = 48 * samples + chunk * 8 * 12 * n_to
        assert synthesis_peak <= node_bound + 8 * 1024, (chunk, synthesis_peak)
        assert projection_peak <= 80 * samples + 32 * 1024, (chunk, projection_peak)


def test_crystal_pass_evaluate_peak():
    # SEP 8 section 6.8: a whole evaluation frees the scratch before the output, so
    # once the polarisation is formed it holds the 32 B branch result and the
    # 64 B of stage_output's two temporaries: 96 B per (column, bin), or the
    # polarisation's own peak (48 B per sample plus the node buffers) when that is
    # larger. On the 16 x 8 grid the two are 1.55 and 1.06 MiB at one node, and
    # 1.55 and 1.54 MiB at 16 nodes.
    problem = make_crystal_problem("cartesian").problem
    tables = crystal_tables_of(problem.route)
    assert tables is not None
    samples = tables.admitted.size
    n_to = problem.grids.n_to
    state = _uniform_state(tables)
    # The arguments are built before tracing: they are the caller's.
    prefactor = problem.responses.prefactor_constant
    assert prefactor is not None
    window, unit = np.ones(problem.grids.omega.size), np.ones_like(state)
    for chunk in (1, 16):
        crystal_pass = CrystalPass(problem, node_chunk=chunk)
        crystal_pass.evaluate(state, prefactor, window, unit)  # warm-up
        tracemalloc.start()
        try:
            crystal_pass.evaluate(state, prefactor, window, unit)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        # Measured 96 B per sample plus 640 B at both chunks. Slack 8 KiB for the
        # coarse chunk copies; a scratch kept alive into the output (48 B per sample,
        # 774 KiB) fails it.
        bound = max(96 * samples, 48 * samples + chunk * 8 * 12 * n_to)
        assert peak <= bound + 8 * 1024, (chunk, peak, bound)
