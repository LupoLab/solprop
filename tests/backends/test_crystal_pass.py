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
(V-M6) on the pass's own output. With a Kerr coefficient in the tables the pass adds
the isotropic cubic of section 4.10 on the same field: its tests compare it with the
field routes' own Kerr evaluation and with a reference free of aliasing.
"""

import dataclasses
import functools
import math
import re
import tracemalloc

import numpy as np
import pytest

from backends import crystal_cases
from backends.crystal_cases import (
    FRAME,
    GRID,
    KINDS,
    LENGTH,
    MEDIUM,
    ORIENTATION,
    TEST_THRESHOLDS,
    kerr_tables,
    make_crystal_problem,
)
from backends.session_rows import small_loss
from bounds import assert_within, fft_bound, gamma, propagation_growth, step_budget
from envelope_grids import state_map, twin_envelope_grid
from runtime_types import unchecked
from sessions.executors import IDENTITY
from sessions.runs import final_field
from solprop._ownership import hold
from solprop.backends.numpy_ref import crystal_pass as crystal_pass_module
from solprop.backends.numpy_ref.backend import NumpyRefBackend
from solprop.backends.numpy_ref.crystal_pass import CrystalPass
from solprop.backends.numpy_ref.passes.responses import kerr_polarisation
from solprop.backends.numpy_ref.passes.stepping import apply_sample_mask
from solprop.backends.session import ExecutionOptions
from solprop.constants import EPS0, C
from solprop.crystal import source_map
from solprop.crystal.branches import ForwardBranches
from solprop.crystal.launch import CrystalLaunch
from solprop.exceptions import BackendError, TranslationError
from solprop.fourier import energy_weights
from solprop.grid import FieldGrid, PlaneWaveGrid
from solprop.nonlinear.responses import KerrResponse
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.stepper import PIController
from solprop.translate.crystal_assembly import assemble_crystal
from solprop.translate.crystal_launch import crystal_launch_state
from solprop.translate.problem import validate_run
from solprop.translate.responses import kerr_coefficients
from solprop.translate.routes import crystal_tables_of

# The contracted index of each ordered pair (j, k): (xx, yy, zz, yz, xz, xy).
_VOIGT = np.array([[0, 5, 4], [5, 1, 3], [4, 3, 2]])

AMPLITUDE = 1e8  # V/m, the random state's scale

KERR = 1e-18
"""A Kerr coefficient, m^2/V^2: a test value, far above a crystal's (of order 1e-22),
so that on the random states, whose fields are of order 1e9 V/m, the cubic is of the
size of the quadratic polarisation."""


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


_TWIN_FIELD = FieldGrid.from_limits(LENGTH, 800e-9, (400e-9, 1000e-9), 1e-13, ffac=4.5)
"""n_t 216, n_to 432, active bins 20 to 105, both band edges off the lattice."""


@pytest.mark.parametrize("kind", ["plane_wave", "line"])
def test_a_field_problem_declared_envelope_is_refused(kind):
    # A field problem relabelled envelope, with its carrier exp(+i omega0 t) on the
    # n_to fine samples, keeps the field grid's one-sided axis of n_t/2 + 1 bins and
    # its crop index, the leading bins of a one-sided spectrum; the pass would put
    # its coarse bins at the wrong offsets from the carrier. The problem's check
    # refuses it by name, for the size of its axis, before any run.
    translation = make_crystal_problem(kind)
    problem, request = translation.problem, translation.request
    tables = crystal_tables_of(problem.route)
    assert tables is not None
    grids = problem.grids
    times = (np.arange(grids.n_to) - grids.n_to / 2) * grids.dt_fine
    carrier = hold(np.exp(1j * grids.omega0 * times))
    route = dataclasses.replace(
        problem.route, tables=dataclasses.replace(tables, carrier=carrier)
    )
    envelope = dataclasses.replace(problem, grid_kind="envelope", route=route)
    n_omega, n_t = problem.grids.n_omega, problem.grids.n_t
    refusal = re.escape(
        "an envelope grid stores the whole two-sided spectrum of its coarse samples, "
        f"n_omega == n_t bins; got n_omega = {n_omega} with n_t = {n_t}"
    )
    with pytest.raises(TranslationError, match=refusal):
        validate_run(envelope, request)


@pytest.mark.parametrize(("kind", "m"), [("plane_wave", 49), ("line", 48)])
def test_crystal_pass_runs_an_envelope_grid(kind, m):
    # SEP 8 sections 4.9 and 6.7: a crystal problem assembled on an envelope grid
    # runs on the reference backend, and runs right. Its envelope twin of a field
    # grid (one window and lattice, the carrier on bin m, odd and even) with the
    # mapped launch, a 10 fs pulse at 800 nm, ends after 8 fixed steps of the
    # quadratic and Kerr terms at the map of the field run's state,
    # S_e[j] = 2 (n_te / n_tf) (-1)^m S_f[m + j]. With no absorber on either grid
    # (the envelope one assembled unqualified for that): the absorbers' terms on an
    # envelope grid are not under test here.
    space = crystal_cases.crystal_space(kind)
    energy = 20.0 if kind == "plane_wave" else 1e-3  # J/m^2, J/m
    pulse = GaussianPulse(
        wavelength=800e-9, fwhm=10e-15, energy=energy, t0=3e-15, phases=(0.7, 0, 2e-29)
    )
    beam = pulse if kind == "plane_wave" else SpatialPulse(pulse, 75e-6)
    chi3 = 1e-21  # m^2/V^2
    launched = crystal_launch_state(
        CrystalLaunch.ordinary(beam),
        _TWIN_FIELD,
        space,
        crystal_cases.kerr_medium(chi3),
        crystal_cases.ORIENTATION,
        frame=crystal_cases.ENVELOPE_FRAME,
        thresholds=crystal_cases.KERR_TEST_THRESHOLDS,
        launch_budget=1e-2,
    )[0].state
    twin = twin_envelope_grid(_TWIN_FIELD, m=m)
    field = crystal_cases.make_envelope_crystal_problem(
        kind, _TWIN_FIELD, launched, chi3=chi3
    )
    envelope = crystal_cases.make_envelope_crystal_problem(
        kind,
        twin,
        state_map(launched, _TWIN_FIELD, twin),
        unqualified_envelope=True,
        chi3=chi3,
    )
    assert envelope.problem.grid_kind == "envelope"
    envelope_tables = crystal_tables_of(envelope.problem.route)
    assert envelope_tables is not None
    assert envelope_tables.kerr_harmonics is True
    ends = []
    for problem, request in (field, envelope):
        backend = NumpyRefBackend(
            problem, request, options=ExecutionOptions(node_chunk=4)
        )
        ends.append(final_field(backend, problem, request, export=IDENTITY))
    mapped = state_map(ends[0], _TWIN_FIELD, twin)
    scale = float(np.max(np.abs(mapped)))
    change = float(np.max(np.abs(ends[0] - launched))) / float(np.max(np.abs(launched)))
    assert change > 1e-2, change  # premise: the nonlinear terms act
    # The rounding of 8 steps of the 7-stage tableau, each stage one evaluation of
    # the source (four transforms of 432 samples and 200 EPS of products, maps and
    # projection, as envelope_grids.parity_tolerance counts them), grown by
    # exp(L z) over the run with L = 3 change / LENGTH, a stated assumption from the
    # change the run makes. No collar term: neither grid has an absorber. Measured
    # 1.9e-13 (plane wave, change 0.082) and 3.2e-13 to 4.6e-13 (line, change 0.024)
    # of the scale, against bounds of 3.0e-10 and 2.5e-10. (A pulse at 1100 nm,
    # whose spectrum the band's lower edge cuts, departs by 7e-11 on the plane wave,
    # equally at m = 48 and 49: the window's product with its ringing in the collar
    # aliases differently on the two grids. That is not a rounding, and this case
    # keeps clear of it.)
    stages = field.request.stepper.tableau.n_stages
    operations = 2 * (4 * 512 * math.ceil(math.log2(_TWIN_FIELD.n_to)) + 200)
    growth = propagation_growth(3.0 * change / LENGTH, LENGTH)
    bound = step_budget(operations, 8 * stages, growth)
    departure = float(np.max(np.abs(ends[1] - mapped))) / scale
    assert departure <= bound, (departure, bound)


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


# --- the Kerr term (SEP 8 section 4.10) -----------------------------------------------


def _with_tables(problem, **changes):
    """The problem with its tables' fields replaced: a Kerr coefficient reaches the
    pass only through the tables (SEP 8 section 6.5, item 7)."""
    tables = crystal_tables_of(problem.route)
    assert tables is not None
    chi3 = changes.pop("chi3", tables.chi3)
    # A nonzero coefficient needs a product margin below one half (the strict
    # one-half rule): the Kerr thresholds, with their box.
    replaced = (
        dataclasses.replace(tables, chi3=chi3, **changes)
        if chi3 == 0.0
        else kerr_tables(tables, chi3, **changes)
    )
    route = dataclasses.replace(problem.route, tables=replaced)
    return dataclasses.replace(problem, route=route)


def _kerr_alone(problem, chi3: float = KERR):
    """The problem with no quadratic tensor and a Kerr coefficient (the test's)."""
    return _with_tables(problem, d_lab=hold(np.zeros((3, 6))), chi3=chi3)


def _without_window(problem):
    """The problem with the fine temporal window all ones."""
    grids = dataclasses.replace(
        problem.grids, t_window_fine=np.ones(problem.grids.n_to)
    )
    return dataclasses.replace(problem, grids=grids)


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_pass_polarisation_with_kerr_equals_the_existing_field_kerr_response(
    any_case, sign
):
    # V-K1, first half (SEP 8 sections 4.10 and 6.7): with d = 0, the pass's windowed
    # polarisation on the fine time grid of each node equals the field routes' own
    # Kerr evaluation (the reference backend's response pass, the "real" cubic form
    # compiled from a KerrResponse, coefficient eps0 chi3, density 1) times the same
    # window, on the physical laboratory field. That field is formed here with NumPy
    # alone and scaled by n_to / n_t from the grid's sample counts, not by the pass's
    # pad scale: the cubic is third order in the field, so a scale applied to the
    # polarisation instead of the field would be off by the pad scale squared. With
    # chi3 of either sign: a negative one (self-defocusing) is admitted, and its sign
    # must reach the polarisation.
    problem, tables, state = any_case
    n_modes = tables.admitted.shape[0]
    grids = problem.grids
    assert grids.n_to == GRID.n_to and grids.n_t == GRID.n_t
    crystal_pass = CrystalPass(_kerr_alone(problem, sign * KERR), node_chunk=n_modes)
    found = crystal_pass._node_polarisation(  # pyright: ignore[reportPrivateUsage]
        crystal_pass._synthesise(state),  # pyright: ignore[reportPrivateUsage]
        slice(None),
    )
    spectrum = np.einsum("ckjb,cjb->kcb", tables.field_map, state)
    shape = _transverse_shape(problem)
    if shape is not None:
        spectrum = np.fft.ifft2(
            spectrum.reshape(3, *shape, spectrum.shape[-1]), axes=(1, 2)
        ).reshape(spectrum.shape)
    fine = np.zeros((n_modes, 3, GRID.n_to // 2 + 1), complex)
    fine[..., grids.crop_index] = spectrum.transpose(1, 0, 2)
    field = np.fft.irfft(fine, n=GRID.n_to, axis=-1) * (GRID.n_to / GRID.n_t)
    coefficients = kerr_coefficients(KerrResponse(chi3=sign * KERR), GRID)
    assert coefficients.cubic_form == "real"
    assert coefficients.coefficient == EPS0 * sign * KERR
    expected = kerr_polarisation(field, coefficients, 1.0) * grids.t_window_fine
    # Rounding (class R): the two fields differ by their transform pairs in time
    # (n_to) and across the columns (n_modes; none on the plane wave), each within
    # fft_bound of the field normwise; the cubic triples a field's relative error;
    # one more fft_bound covers the products' own roundings (six per sample, against
    # fft_bound's 512 eps log2 n). Measured 4.4e-5 to 8.4e-5 of the bound.
    bound = 4.0 * (fft_bound(grids.n_to) + fft_bound(n_modes))
    assert_within(found, expected, bound, what=problem.route.kind)


def test_pass_polarisation_is_the_sum_of_the_two_terms(case):
    # SEP 8 section 6.7, step 3: the Kerr term is added into the quadratic
    # polarisation on the same three components, before the window and the forward
    # transforms, so the pass with both is the pass with each alone, summed.
    problem, tables, state = case
    n_modes = tables.admitted.shape[0]

    def polarisation(of):
        return CrystalPass(of, node_chunk=n_modes).polarisation(state)

    quadratic = polarisation(problem)
    cubic = polarisation(_kerr_alone(problem))
    both = polarisation(_with_tables(problem, chi3=KERR))
    sizes = np.linalg.norm(quadratic), np.linalg.norm(cubic)
    # Neither term is negligible beside the other: the cubic's norm is 4.5, 1.2 and
    # 0.40 times the quadratic's (plane wave, line, Cartesian).
    assert 0.1 < sizes[1] / sizes[0] < 10.0, sizes
    # Rounding (class R): the three passes form the same field bit for bit; the sum
    # in time rounds once per sample, and the forward transforms of the sum and of
    # each term differ within fft_bound of the terms' norms, in time and across the
    # columns. Measured 1.0e-4 to 1.7e-4 of the bound.
    bound = fft_bound(problem.grids.n_to) + fft_bound(n_modes)
    assert_within(both, quadratic + cubic, bound, scale=sum(sizes), what="sum")


def test_a_zero_kerr_coefficient_leaves_the_pass_bit_identical(case, monkeypatch):
    # SEP 8 section 6.5, item 7: a coefficient of 0.0 is no Kerr term. The pass skips
    # the cubic entirely, so the polarisation and the mask diagnostic are the
    # quadratic pass's to the bit (class P: an explicit no-op); with the core made to
    # fail, the pass still runs.
    problem, tables, state = case
    n_modes = tables.admitted.shape[0]
    assert tables.chi3 == 0.0
    plain = CrystalPass(problem, node_chunk=n_modes)
    expected = plain.polarisation(state), plain.mask_shares(state)

    def _refuse(*args, **kwargs):
        raise AssertionError("the cubic core ran with chi3 = 0.0")

    monkeypatch.setattr(crystal_pass_module, "contract_cubic", _refuse)
    zero = CrystalPass(_with_tables(problem, chi3=0.0), node_chunk=n_modes)
    found = zero.polarisation(state), zero.mask_shares(state)
    assert np.array_equal(found[0], expected[0])
    assert found[1] == expected[1]


def test_the_mask_diagnostic_sees_the_kerr_term(case):
    # The mask diagnostic forms its polarisation through the same node evaluation as
    # the source pass, so a Kerr coefficient changes what it reports: each share
    # moves by more than rounding when the cubic (KERR, comparable with the
    # quadratic on these states) is added. A later change that split the two paths
    # and left the cubic out of the diagnostic would fail here. Measured: the
    # on-mask sum grows 76, 6.2 and 1.6 times (plane wave, line, Cartesian); the
    # least change of any share is 1.4 % (Cartesian, below the band), against
    # rounding of order 1e-12.
    problem, tables, state = case
    n_modes = tables.admitted.shape[0]
    plain = CrystalPass(problem, node_chunk=n_modes).mask_shares(state)
    kerr = CrystalPass(_with_tables(problem, chi3=KERR), node_chunk=n_modes)
    shares = kerr.mask_shares(state)
    for name in ("on_mask", "below", "above"):
        before, after = getattr(plain, name), getattr(shares, name)
        assert abs(after - before) > 1e-3 * max(abs(before), abs(after)), name


# The smallest field grids of the test medium's band (5e-7 to 2e-6 m about 1030 nm)
# whose fine Nyquist index N is 2 h + 1 and 2 h, h the highest active bin: found by a
# search over windows of whole femtoseconds and two-decimal ffac. Neither is padded
# (n_to = n_t), so the pass's field is the coarse grid's own.
_EDGE_LENGTH = 1e-3  # m, the run these grids are built for
_STRICT_GRID = FieldGrid.from_limits(
    _EDGE_LENGTH, 1030e-9, (5e-7, 2e-6), 48e-15, ffac=4.45
)
_EDGE_GRID = FieldGrid.from_limits(
    _EDGE_LENGTH, 1030e-9, (5e-7, 2e-6), 30e-15, ffac=4.24
)


def _plane_wave_kerr(grid):
    """A plane-wave problem on `grid` with the Kerr term alone and no window."""
    problem, _ = assemble_crystal(
        grid,
        PlaneWaveGrid(),
        MEDIUM,
        ORIENTATION,
        np.zeros((1, 2, grid.n_omega), complex),
        frame=FRAME,
        thresholds=TEST_THRESHOLDS,
        controller=PIController(rtol=1e-8, atol=1e-14),
        save_planes=[_EDGE_LENGTH],
        dz_max=_EDGE_LENGTH,
        dz_init=_EDGE_LENGTH / 8,
    )
    return _without_window(_kerr_alone(problem))


def _unaliased(spectrum, grid):
    """The cubic's raw spectrum on `grid`'s fine bins, free of aliasing.

    The same coarse spectrum, (3, n_omega), zero-padded to four times the fine grid's
    samples (Nyquist 4 N > 3 h, so no product folds) and cubed at the physical field
    (scale m / n_t); the forward transform is scaled back to `grid`'s fine length.
    """
    samples = 4 * grid.n_to
    fine = np.zeros((3, samples // 2 + 1), complex)
    fine[:, : spectrum.shape[-1]] = spectrum
    field = np.fft.irfft(fine, n=samples, axis=-1) * (samples / grid.n_t)
    cubic = EPS0 * KERR * np.sum(field * field, axis=0) * field
    return np.fft.rfft(cubic, axis=-1)[:, : spectrum.shape[-1]] * (grid.n_to / samples)


def _in_band_error(grid, state):
    """(relative in-band error of the pass against `_unaliased`, its bound)."""
    problem = _plane_wave_kerr(grid)
    tables = crystal_tables_of(problem.route)
    assert tables is not None
    found = CrystalPass(problem, node_chunk=1).polarisation(state)[:, 0]
    expected = _unaliased(np.einsum("kjb,jb->kb", tables.field_map[0], state[0]), grid)
    active = grid.active_mask
    error = np.linalg.norm((found - expected)[:, active])
    # Rounding (class R): the pass's field and the reference's differ by one inverse
    # transform each (n_to and 4 n_to samples); the cubic triples a relative field
    # error and the forward transforms add one each.
    bound = 4.0 * (fft_bound(grid.n_to) + fft_bound(4 * grid.n_to))
    return float(error / np.linalg.norm(expected[:, active])), bound


# 1.3 s: a cube four times padded on every kind.
@pytest.mark.medium
def test_cubic_products_do_not_alias_into_the_active_band():
    # SEP 8 section 6.7: a cubic product of in-band frequencies reaches 3 h and, past
    # the fine Nyquist bin N, folds once to 2 N - 3 h, strictly above the band when
    # N > 2 h. On the smallest such grid (N = 2 h + 1) the pass's in-band
    # polarisation is the unaliased cubic of the same coarse spectrum, to rounding,
    # for a random state on the mask and for a tone at the highest active bin.
    highest = int(np.flatnonzero(_STRICT_GRID.active_mask)[-1])
    assert _STRICT_GRID.n_to // 2 == 2 * highest + 1
    rng = np.random.default_rng(61)
    strict_tables = crystal_tables_of(_plane_wave_kerr(_STRICT_GRID).route)
    assert strict_tables is not None
    shape = (1, 2, _STRICT_GRID.n_omega)
    random = 1e9 * (rng.standard_normal(shape) + 1j * rng.standard_normal(shape))
    random = np.where(strict_tables.admitted[:, None, :], random, 0.0)
    for state in (random, _tone(_STRICT_GRID, strict_tables)):
        error, bound = _in_band_error(_STRICT_GRID, state)
        # Measured 3.4e-5 (random) and 6.1e-5 (tone) of the bound (8.2e-12).
        assert error <= bound, (error, bound)

    # At N = 2 h exactly the tone's 3 h product folds onto h itself: the phasor
    # (1/4) A^3 lands beside the self-phase term (3/4) |A|^2 A, an in-band error of
    # one third, to rounding. This is why a Kerr term needs N > 2 h.
    highest = int(np.flatnonzero(_EDGE_GRID.active_mask)[-1])
    assert _EDGE_GRID.n_to // 2 == 2 * highest
    edge_tables = crystal_tables_of(_plane_wave_kerr(_EDGE_GRID).route)
    assert edge_tables is not None
    error, bound = _in_band_error(_EDGE_GRID, _tone(_EDGE_GRID, edge_tables))
    # Measured exactly 1/3 in binary64.
    assert abs(error - 1.0 / 3.0) <= bound, error
    # A random state on the mask is wrong at the top bin alone: measured 4.7e-3 of
    # the in-band norm, 6.4e8 times the bound.
    shape = (1, 2, _EDGE_GRID.n_omega)
    random = 1e9 * (rng.standard_normal(shape) + 1j * rng.standard_normal(shape))
    random = np.where(edge_tables.admitted[:, None, :], random, 0.0)
    error, bound = _in_band_error(_EDGE_GRID, random)
    assert error > 1e3 * bound, (error, bound)


def _tone(grid, tables):
    """A state of one tone, the ordinary branch at the highest active bin, V/m."""
    highest = int(np.flatnonzero(grid.active_mask)[-1])
    assert tables.admitted[0, highest]
    state = np.zeros((1, 2, grid.n_omega), complex)
    state[0, 0, highest] = 1e9 * np.exp(0.3j)  # a nonzero phase, so A^3 is not real
    return state
