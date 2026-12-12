# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The sample mask and the absorbers on the crystal route's branch amplitudes.

SEP 8 section 4.5 admits a (column, frequency) sample to the two-branch state or
zeroes it; the reference applies that mask ``M`` wherever the other routes apply the
active band: when a state is loaded, after every accepted step, after the split
temporal collar, and on the in-stage absorber term. Content off ``M`` is therefore
**exactly zero** in a run, which is stronger than V-E1's "decays": translation refuses
a launch off ``M``, and ``M`` is applied at load and after every accepted step, so
the cap of the operator off ``M`` is never exercised by a run (the operator's own
tests cover its value). The only way to place content off ``M`` is to hand a state to
the workspace directly, as these tests do.

The absorbers act on the branch amplitudes themselves (section 6.5, "Absorbers and the
mask"): the node collar as a power rate per laboratory node, in-stage under both
absorber schemes, and the temporal collar on the fine time grid in-stage or on the
coarse one once per accepted step, as the scheme says.

Two kinds of sample lie off ``M``: bins outside the active band (on every column), and
samples inside the active band whose column is evanescent or below the cutoff there.
The builder's default configurations have none of the second kind; its ``off_mask``
configuration on the line and the Cartesian grid has many, and each test that relies
on them counts them first.
"""

import functools
import math
import tracemalloc

import numpy as np
import pytest
import scipy.linalg

from backends import crystal_cases
from backends.crystal_cases import (
    FRAME,
    GRID,
    LENGTH,
    ORIENTATION,
    WAVELENGTH,
    make_crystal_problem,
)
from backends.crystal_runs import (
    CrystalCase,
    crystal_case,
    energy,
    quasi_cw_launch,
    run_final,
)
from bounds import assert_within, fft_bound
from builders import uniaxial_medium
from runtime_types import unchecked
from solprop.backends.numpy_ref import crystal_pass as crystal_pass_module
from solprop.backends.numpy_ref.backend import NumpyRefBackend
from solprop.backends.numpy_ref.crystal_pass import (
    CrystalPass,
    crystal_energy,
    off_mask_energy,
)
from solprop.boundaries import absorber
from solprop.constants import EPS0, C
from solprop.exceptions import BackendError
from solprop.fourier import energy_weights
from solprop.grid import FreeGrid, LineGrid, PlaneWaveGrid
from solprop.spatial_absorber import SpatialAbsorber
from solprop.translate.masks import AbsorberScheme
from solprop.translate.routes import CrystalKind, crystal_tables_of

SCHEMES: tuple[AbsorberScheme, ...] = ("nonlinear", "split_step")
"""The two absorber schemes (ADR-025)."""

ABSORBER = absorber(GRID, boundary_length=1e-2)
"""The builder grid's temporal absorber. Its in-stage collar peaks at 12.6 / 1e-2 =
1.26e3 1/m, so on a builder step of 12.5 um ``h alpha / 2`` is 8e-3."""

STEPS = 16
"""The absorbing configurations' steps over :data:`LENGTH`: 6.25 um, inside the split
collar's crossing limit of the off-M configurations' launch (9.8 um)."""

CONFIGURATIONS: list[tuple[CrystalKind, bool]] = [
    ("plane_wave", False),
    ("line", True),
    ("cartesian", True),
]
"""Each kind, with in-band samples off M where the kind has columns to hold them."""

COLLAR_SPACES: dict[CrystalKind, FreeGrid] = {
    "line": LineGrid(300e-6, 32, collar_fraction=1.5),
    "cartesian": FreeGrid(300e-6, 20, 320e-6, 22, collar_fraction=6.0),
}
"""Grids with room for a node collar outside the requested half-widths.

The Cartesian collar needs at least about 16 (1 + f) / f samples per axis, for a
collar fraction f, to fit a protected band inside the safety ramp; 20 x 22 at f = 6
does. Its axes differ in count and extent, so a node layout with x and y exchanged
would not reproduce the transforms below. The collar fills all but 9 of its 440
nodes and the beam is coarsely sampled: the case checks how the node rate is applied
on a two-dimensional geometry, not the two-dimensional collar design (its reference
index, its crossing clamp) or a march on it."""

COLLAR_ABSORBERS: dict[CrystalKind, SpatialAbsorber] = {
    "line": SpatialAbsorber(),
    # A protected band of 1.3e4 rad/m: above what the Planck profile needs over the
    # collars (1.24e4 rad/m on x, 1.16e4 on y), below the safety ramps (1.35e4 and
    # 1.39e4 rad/m).
    "cartesian": SpatialAbsorber(kappa=1.3e4),
}
"""The node collars: the line's band from its launch, the Cartesian one's declared."""


CARTESIAN_COLLAR = pytest.param("cartesian", marks=pytest.mark.medium)
"""The Cartesian collar case: its 440 columns' tables, built twice because the collar's
design reads the launch, take about 1 s."""


def _off_samples(problem) -> tuple[np.ndarray, np.ndarray]:
    """The samples off M: in the active band, and outside it; (n_modes, n_omega)."""
    tables = crystal_tables_of(problem.route)
    assert tables is not None
    active = np.broadcast_to(problem.grids.active_mask, tables.admitted.shape)
    return active & ~tables.admitted, ~active


def _on_branches(samples: np.ndarray) -> np.ndarray:
    """A (n_modes, n_omega) selection repeated over the two branches."""
    return np.repeat(samples[:, None, :], 2, axis=1)


def _admitted(problem) -> np.ndarray:
    """M over the state's shape, (n_modes, 2, n_omega)."""
    tables = crystal_tables_of(problem.route)
    assert tables is not None
    return _on_branches(tables.admitted)


def _count_off_samples(kind: CrystalKind, problem) -> np.ndarray:
    """Check that both kinds of off-M sample are present; return M over the state."""
    in_band, out_of_band = _off_samples(problem)
    assert np.count_nonzero(out_of_band) > 0
    if kind != "plane_wave":
        # 275 samples on the line, 2831 on the Cartesian grid: without them the
        # in-band clause of each test below would pass vacuously.
        assert np.count_nonzero(in_band) > 0
    return _admitted(problem)


def _random_state(problem, seed: int) -> np.ndarray:
    """A complex state of unit scale at every sample, on and off M."""
    rng = np.random.default_rng(seed)
    return rng.standard_normal(problem.shape) + 1j * rng.standard_normal(problem.shape)


@functools.cache
def _absorbing(
    kind: CrystalKind, off_mask: bool, scheme: AbsorberScheme
) -> CrystalCase:
    """A builder configuration with the temporal absorber under `scheme`."""
    configuration = crystal_cases.crystal_case(kind, off_mask=off_mask)
    launch = crystal_cases.crystal_launch(kind, off_mask=off_mask)
    return crystal_case(
        configuration.space,
        configuration.medium,
        configuration.orientation,
        lambda *_: np.array(launch),
        frame=FRAME,
        length=LENGTH,
        steps=STEPS,
        grid=GRID,
        absorber=ABSORBER,
        absorber_scheme=scheme,
        thresholds=configuration.thresholds,
    )


def _both_branches(admitted, box, grid, space):
    """A 10 fs pulse at 1030 nm on each branch, 75 um waist, 1e7 V/m peak."""
    ordinary, extraordinary = (
        quasi_cw_launch(
            branch=branch,
            wavelength=WAVELENGTH,
            fwhm=10e-15,
            peak_field=1e7,
            waist=75e-6,
        )
        for branch in (0, 1)
    )
    return ordinary(admitted, box, grid, space) + extraordinary(
        admitted, box, grid, space
    )


@functools.cache
def _collared(
    kind: CrystalKind, scheme: AbsorberScheme, *, temporal: bool = True
) -> CrystalCase:
    """A node collar in a ``d = 0`` crystal, with or without the temporal absorber."""
    return crystal_case(
        COLLAR_SPACES[kind],
        uniaxial_medium(1.66, 1.55),
        ORIENTATION,
        _both_branches,
        frame=FRAME,
        length=LENGTH,
        steps=8,
        grid=GRID,
        absorber=ABSORBER if temporal else None,
        absorber_scheme=scheme,
        spatial_absorber=COLLAR_ABSORBERS[kind],
    )


def _to_nodes(problem, state: np.ndarray) -> np.ndarray:
    """The inverse transverse transform of a state's columns; the plane wave's own."""
    geometry = problem.transform.geometry
    if geometry is None:
        return state.copy()
    n_x, n_y = geometry.shape
    shape = (n_y, n_x, *state.shape[1:])
    return np.fft.ifft2(state.reshape(shape), axes=(0, 1)).reshape(state.shape)


def _to_columns(problem, nodes: np.ndarray) -> np.ndarray:
    """The forward transverse transform of node spectra; the plane wave's own."""
    geometry = problem.transform.geometry
    if geometry is None:
        return nodes.copy()
    n_x, n_y = geometry.shape
    shape = (n_y, n_x, *nodes.shape[1:])
    return np.fft.fft2(nodes.reshape(shape), axes=(0, 1)).reshape(nodes.shape)


def _absorbed(problem, spectra: np.ndarray, rate) -> np.ndarray:
    """``-rate a / 2`` on the whole fine time grid, for rows of coarse spectra.

    Each row's spectrum is taken as the one-sided spectrum of a real signal; `rate`
    broadcasts against ``(rows, 2, n_to)``.
    """
    grids = problem.grids
    fine = np.zeros((*spectra.shape[:2], grids.n_to // 2 + 1), dtype=complex)
    fine[..., grids.crop_index] = spectra
    time = np.fft.irfft(fine, grids.n_to, axis=-1)
    return np.fft.rfft(-0.5 * rate * time, axis=-1)[..., grids.crop_index]


@pytest.mark.parametrize(("kind", "off_mask"), CONFIGURATIONS)
def test_load_zeroes_content_off_the_mask(kind, off_mask):
    # SEP 8 V-E1 (first half), section 4.5: a state loaded with content at every
    # sample keeps exactly what is on M and nothing off it, out of the active band or
    # in it.
    problem, request = crystal_cases.make_crystal_problem(kind, off_mask=off_mask)
    admitted = _count_off_samples(kind, problem)
    state = np.ones(problem.shape, dtype=complex)
    workspace = NumpyRefBackend(problem, request).workspace
    workspace.load(state, None, z=0.0, resume=False)
    loaded = workspace.state
    assert loaded is not None
    assert np.all(loaded[~admitted] == 0.0)
    assert np.array_equal(loaded[admitted], state[admitted])


@pytest.mark.parametrize(("kind", "off_mask"), CONFIGURATIONS)
def test_crystal_source_is_zero_off_the_mask(kind, off_mask):
    # SEP 8 V-E1 ("not driven"), section 6.7: the field map is zero off M, so the
    # projected source is exactly zero there whatever the state holds; the in-stage
    # absorber's term is masked too.
    problem, _ = _absorbing(kind, off_mask, "nonlinear").translation
    admitted = _count_off_samples(kind, problem)
    state = _random_state(problem, seed=1)
    crystal_pass = CrystalPass(problem, node_chunk=5)
    absorber_term = crystal_pass.absorber_term(state)
    assert absorber_term is not None
    unit = np.ones(problem.shape, dtype=complex)
    prefactor = problem.responses.prefactor_constant
    assert prefactor is not None
    window = np.ones(problem.grids.n_omega)
    source = crystal_pass.evaluate(state, prefactor, window, unit)
    absorbed = crystal_pass.evaluate(state, prefactor, window, unit, absorber_term)
    for derivative in (source, absorber_term, absorbed):
        assert np.all(derivative[~admitted] == 0.0)
        assert np.any(derivative[admitted] != 0.0)


@pytest.mark.parametrize("scheme", SCHEMES)
@pytest.mark.parametrize(("kind", "off_mask"), CONFIGURATIONS)
def test_finish_and_split_hold_the_mask(kind, off_mask, scheme, monkeypatch):
    # SEP 8 V-E1 (first half), section 4.5: an accepted step ends on M in both
    # absorber schemes. Under the split scheme the temporal collar's product in time
    # spreads content off M, which the mask then removes.
    problem, request = _absorbing(kind, off_mask, scheme).translation
    admitted = _count_off_samples(kind, problem)
    in_band, out_of_band = _off_samples(problem)
    state = np.ones(problem.shape, dtype=complex)
    workspace = NumpyRefBackend(problem, request).workspace
    dz = LENGTH / STEPS
    finished, _ = workspace.finish(state, dz)
    assert np.all(finished[~admitted] == 0.0)
    if scheme == "nonlinear":
        # The temporal collar acted inside the stages: the finish is M alone.
        assert np.array_equal(finished[admitted], state[admitted])
        return
    assert not np.array_equal(finished[admitted], state[admitted])
    rate = problem.responses.temporal_absorber
    assert rate is not None
    masked = workspace.mask(state)
    # The split's result before M, through the one method every branch ends in.
    monkeypatch.setattr(workspace, "_crystal_mask", lambda values: values)
    unmasked = np.abs(workspace._split(masked, rate, dz))
    # Content well above rounding (1e-10 of the largest), off M: in the active band
    # where the kind has columns there, outside it on the plane wave.
    spread = in_band if kind != "plane_wave" else out_of_band
    assert np.max(unmasked[_on_branches(spread)]) > 1e-10 * np.max(unmasked)


@pytest.mark.parametrize("kind", ["line", CARTESIAN_COLLAR])
def test_split_leaves_the_node_collar_in_stage(kind):
    # SEP 8 section 6.5: under the split scheme the temporal collar acts on the
    # accepted state at the nodes, and the node collar stays in the stages (as on the
    # free route), so the split must not apply it a second time.
    problem, request = _collared(kind, "split_step").translation
    geometry = problem.transform.geometry
    assert geometry is not None
    assert np.any(geometry.absorber_rate > 0.0)
    rate = problem.responses.temporal_absorber
    assert rate is not None
    admitted = _admitted(problem)
    state = np.where(admitted, _random_state(problem, seed=2), 0.0)
    workspace = NumpyRefBackend(problem, request).workspace
    dz = LENGTH / 8
    found = workspace._split(state, rate, dz)
    # The coarse temporal factor exp(-alpha h / 2) at every node, and M.
    nodes = _to_nodes(problem, state)
    time = np.fft.irfft(nodes, GRID.n_t, axis=-1) * np.exp(-0.5 * rate * dz)
    expected = np.where(admitted, _to_columns(problem, np.fft.rfft(time, axis=-1)), 0.0)
    # Two transform pairs (temporal and transverse), each within fft_bound.
    bound = fft_bound(GRID.n_t) + fft_bound(problem.shape[0])
    assert_within(found, expected, bound, what=kind)


@pytest.mark.parametrize("kind", ["plane_wave", "line", CARTESIAN_COLLAR])
def test_crystal_absorber_term_matches_brute_force(kind):
    # SEP 8 section 6.5: the in-stage absorber term is M (-alpha_node / 2 - alpha_t /
    # 2) a, taken at the laboratory nodes and on the fine time grid. Here it is formed
    # on the whole fine grid at once, with the node collar applied in time.
    case = (
        _absorbing("plane_wave", False, "nonlinear")
        if kind == "plane_wave"
        else _collared(kind, "nonlinear")
    )
    problem = case.translation.problem
    grids = problem.grids
    temporal = problem.responses.temporal_absorber_fine
    assert temporal is not None
    assert np.any(temporal > 0.0)
    geometry = problem.transform.geometry
    collar = 0.0
    if geometry is not None:
        assert np.any(geometry.absorber_rate > 0.0)
        collar = geometry.absorber_rate[:, None, None]
    admitted = _admitted(problem)
    state = np.where(admitted, _random_state(problem, seed=3), 0.0)
    found = CrystalPass(problem, node_chunk=7).absorber_term(state)
    assert found is not None
    spectrum = _absorbed(problem, _to_nodes(problem, state), collar + temporal)
    expected = np.where(admitted, _to_columns(problem, spectrum), 0.0)
    # Two transform pairs, temporal and transverse, each within fft_bound; a safety
    # factor of 4 for the products with the rates and the sum of the two terms.
    bound = 4.0 * (fft_bound(grids.n_to) + fft_bound(problem.shape[0]))
    assert_within(found, expected, bound, what=kind)


def test_temporal_absorber_acts_per_node():
    # SEP 8 section 6.5: the temporal collar multiplies each branch amplitude in time.
    # A node's one-sided spectrum is that of a real signal, so the product couples
    # omega at a node with -omega at the same node; taken per stored column instead,
    # it would pair omega at q with -omega at q rather than at -q. The two differ
    # where alpha's bandwidth reaches across zero frequency: content in the lowest
    # active bins shows it (measured 1.4e-3 relative on this line).
    problem = _absorbing("line", False, "nonlinear").translation.problem
    grids = problem.grids
    temporal = problem.responses.temporal_absorber_fine
    assert temporal is not None
    admitted = _admitted(problem)
    lowest = np.zeros(grids.n_omega, dtype=bool)
    lowest[np.flatnonzero(grids.active_mask)[:8]] = True
    populated = admitted & lowest
    assert np.count_nonzero(populated) > 0
    state = np.where(populated, _random_state(problem, seed=5), 0.0)
    found = CrystalPass(problem, node_chunk=3).absorber_term(state)
    assert found is not None
    per_node = np.where(
        admitted,
        _to_columns(problem, _absorbed(problem, _to_nodes(problem, state), temporal)),
        0.0,
    )
    per_column = np.where(admitted, _absorbed(problem, state, temporal), 0.0)
    # As the brute force above: two transform pairs, a safety factor of 4.
    bound = 4.0 * (fft_bound(grids.n_to) + fft_bound(problem.shape[0]))
    assert_within(found, per_node, bound, what="per node")
    departure = np.linalg.norm(per_column - per_node) / np.linalg.norm(per_node)
    assert departure > 1e6 * bound


@pytest.mark.parametrize(
    ("kind", "chunk"),
    [("plane_wave", 1), ("line", 1), ("line", 4), ("line", 16), ("cartesian", 16)],
)
def test_crystal_absorber_term_memory_peak(kind, chunk):
    # SEP 8 section 6.8: the term holds one two-branch volume and a Boolean of M
    # (33 B per (column, bin)) and, per node of a chunk, the two branches' fine time
    # signals beside the transforms' fine spectra: measured 5.94 n_to reals on the
    # plane wave (chunk 1, where fixed overheads count most), 5.6 on the line at
    # chunk 1, 5.0 to 5.2 at four or more nodes, 4.8 on the 16 x 8 grid at 16.
    # Bounded at 6.0 n_to reals per node with 15 % slack for the allocator's
    # bookkeeping and NumPy's fixed buffers, which weigh most at a chunk of one.
    problem, _ = make_crystal_problem(kind, absorber=ABSORBER)
    n_modes, _, n_omega = problem.shape
    state = np.where(_admitted(problem), _random_state(problem, seed=6), 0.0)
    crystal_pass = CrystalPass(problem, node_chunk=chunk)
    crystal_pass.absorber_term(state)
    tracemalloc.start()
    try:
        base = tracemalloc.get_traced_memory()[0]
        crystal_pass.absorber_term(state)
        peak = tracemalloc.get_traced_memory()[1] - base
    finally:
        tracemalloc.stop()
    limit = 33 * n_modes * n_omega + 6.0 * 8 * problem.grids.n_to * chunk
    assert peak <= 1.15 * limit


def test_node_collar_removes_energy_at_its_rate():
    # SEP 8 sections 4.4 and 6.5: the node collar is a power rate per laboratory node,
    # so the in-stage term takes energy at sum_nodes alpha_node U_node, the node
    # energies taken at the nodes with their area weights. The column weights of the
    # energy and the node weights agree by Parseval over one transform pair.
    problem, request = _collared("line", "nonlinear", temporal=False).translation
    assert problem.responses.temporal_absorber is None
    geometry = problem.transform.geometry
    assert geometry is not None
    rate = geometry.absorber_rate
    assert np.any(rate > 0.0)
    tables = crystal_tables_of(problem.route)
    assert tables is not None
    admitted = _admitted(problem)
    state = np.where(admitted, _random_state(problem, seed=4), 0.0)
    workspace = NumpyRefBackend(problem, request).workspace
    crystal_pass = workspace.stage_source._crystal
    assert crystal_pass is not None
    term = crystal_pass.absorber_term(state)
    assert term is not None
    weights = energy_weights(GRID.n_omega, GRID.dt, kind="field")
    column_weight = tables.column_weight[:, None, None]
    found = EPS0 * C * float(np.sum(column_weight * weights * state.conj() * term).real)
    nodes = np.abs(_to_nodes(problem, state)) ** 2
    node_energy = (
        0.5 * EPS0 * C * geometry.spatial_weights * np.sum(weights * nodes, axis=(1, 2))
    )
    expected = -float(np.sum(rate * node_energy))
    assert found == pytest.approx(expected, rel=1e-12, abs=0.0)
    # The stage source carries that term once: in a d = 0 crystal its derivative is
    # the term exactly.
    unit = np.ones(problem.shape, dtype=complex)
    derivative = workspace.stage_source.evaluate(
        state, workspace.stage_scalars(0.0, 0.0), unit
    )
    assert np.array_equal(derivative, term)


T0 = 6.0e-14
"""The delayed pulse's centre, s: inside the temporal collar's ramp, which rises from
zero at 5.3e-14 s to its plateau at the window's edge, 7.1e-14 s."""

PULSE_FWHM = 10e-15
"""The delayed pulse's intensity FWHM, s: its spectrum is 1e-14 of its peak at the
active band's edges."""


def _delayed_pulse(admitted, box, grid, space):
    """An ordinary pulse centred at :data:`T0` on the coarse grid, periodic."""
    t = np.asarray(grid.t)
    period = grid.n_t * grid.dt
    omega = 2.0 * math.pi * C / WAVELENGTH
    field = np.zeros_like(t)
    for image in (-1, 0, 1):
        delay = t - T0 - image * period
        envelope = np.exp(-2.0 * math.log(2.0) * delay**2 / PULSE_FWHM**2)
        field += 1e7 * envelope * np.cos(omega * delay)
    launch = np.zeros((1, 2, grid.n_omega), dtype=complex)
    launch[:, 0] = np.where(admitted & box[:, None], np.fft.rfft(field), 0.0)
    return launch


@functools.cache
def _delayed_case(scheme: AbsorberScheme) -> CrystalCase:
    """The delayed ordinary pulse in a d = 0 crystal, on 8 steps over LENGTH."""
    return crystal_case(
        PlaneWaveGrid(),
        uniaxial_medium(1.66, 1.55),
        ORIENTATION,
        _delayed_pulse,
        frame=FRAME,
        length=LENGTH,
        steps=8,
        grid=GRID,
        absorber=ABSORBER,
        absorber_scheme=scheme,
    )


def _split_reference(problem, steps: int) -> np.ndarray:
    """The split scheme on the plane wave, step by step, in plain NumPy.

    Each step: the exact linear step ``exp(D h)`` (the source is zero), M at the
    finish, the coarse time factor ``exp(-alpha h / 2)``, and M again.
    """
    tables = crystal_tables_of(problem.route)
    assert tables is not None
    admitted = tables.admitted[:, None, :]
    operator = np.asarray(problem.linear.phi_constant)
    rate = problem.responses.temporal_absorber
    step = LENGTH / steps
    state = np.array(problem.initial.field0)
    for _ in range(steps):
        state = np.where(admitted, np.exp(operator * step) * state, 0.0)
        time = np.fft.irfft(state, GRID.n_t, axis=-1) * np.exp(-0.5 * rate * step)
        state = np.where(admitted, np.fft.rfft(time, axis=-1), 0.0)
    return state


def _in_stage_generator(problem) -> np.ndarray:
    """The ordinary branch's in-stage generator as a real matrix on (Re a, Im a).

    ``a -> D a + M F[-alpha(t) a(t) / 2]``, with the product on the fine grid. It is
    real-linear, not complex-linear (the product in time couples omega with -omega),
    so it is formed on the real and imaginary unit vectors of every bin.
    """
    tables = crystal_tables_of(problem.route)
    assert tables is not None
    n_omega = problem.grids.n_omega
    rate = problem.responses.temporal_absorber_fine
    basis = np.concatenate([np.eye(n_omega), 1j * np.eye(n_omega)])[:, None, :]
    operator = np.asarray(problem.linear.phi_constant)[0, 0]
    images = operator * basis[:, 0] + np.where(
        tables.admitted[0], _absorbed(problem, basis, rate)[:, 0], 0.0
    )
    return np.concatenate([images.real, images.imag], axis=1).T


@pytest.mark.parametrize("scheme", SCHEMES)
def test_temporal_absorber_on_branch_amplitudes(scheme):
    # SEP 8 section 6.5: the temporal collar acts on the branch amplitudes in time,
    # under either scheme. An ordinary pulse in the frame of its own branch (constant
    # indices) placed on the collar's ramp, d = 0: each run is compared with the
    # exact solution of its own discrete problem, formed independently in NumPy.
    case = _delayed_case(scheme)
    problem, request = case.translation
    steps = 8
    found = run_final(case)
    assert np.all(found[:, 1] == 0.0)
    if scheme == "split_step":
        expected = _split_reference(problem, steps)
        # One temporal transform pair and one exponential per step, each within
        # fft_bound (measured 8e-16).
        assert_within(found, expected, steps * fft_bound(GRID.n_t), what=scheme)
        return
    # The in-stage problem is linear with a constant generator K: its exact solution
    # is exp(K L) a. DOPRI5's stability polynomial matches exp(z) to z^5 and has
    # z^6 / 600 where exp has z^6 / 720: per step an error of order (h ||K||)^6 / 360
    # (7.6e-11 over the run here), and per stage one fine transform pair. Measured
    # 3.4e-16.
    generator = _in_stage_generator(problem)
    launch = problem.initial.field0[0, 0]
    solution = scipy.linalg.expm(generator * LENGTH) @ np.concatenate(
        [launch.real, launch.imag]
    )
    n_omega = problem.grids.n_omega
    expected = np.zeros_like(found)
    expected[0, 0] = solution[:n_omega] + 1j * solution[n_omega:]
    step_norm = LENGTH / steps * np.linalg.norm(generator, 2)
    stages = len(request.stepper.tableau.nodes)
    bound = steps * (step_norm**6 / 360.0 + stages * fft_bound(problem.grids.n_to))
    assert_within(found, expected, bound, what=scheme)


@pytest.mark.parametrize("scheme", SCHEMES)
def test_temporal_absorber_energy_follows_the_collar(scheme):
    # SEP 8 section 6.5, a physics check of the same runs: the pulse keeps its shape
    # at each time sample and loses energy at alpha(t), U_0(L) = eps0 c sum_t e(t)^2
    # exp(-alpha(t) L) dt, on the coarse grid (split) or the fine one (in-stage), up
    # to what the projection onto M and the operator's band-edge rates take.
    case = _delayed_case(scheme)
    problem, _ = case.translation
    tables = crystal_tables_of(problem.route)
    assert tables is not None
    grids = problem.grids
    launch = problem.initial.field0
    if scheme == "split_step":
        rate = problem.responses.temporal_absorber
        size, bins = GRID.n_t, np.arange(grids.n_omega)
    else:
        rate = problem.responses.temporal_absorber_fine
        size, bins = grids.n_to, grids.crop_index
    assert rate is not None
    spectrum = np.zeros(size // 2 + 1, dtype=complex)
    spectrum[bins] = launch[0, 0]
    field = np.fft.irfft(spectrum, size)
    # The time samples are the launch's own field, scaled by 1 / pad_scale on the
    # fine grid: the energies below are ratios to the launch's.
    initial = float(np.sum(field**2))
    analytic = float(np.sum(field**2 * np.exp(-rate * LENGTH))) / initial
    found = energy(run_final(case), case) / energy(launch, case)
    # The collar takes a measurable share (above 1e-3) of the pulse.
    assert analytic < 1.0 - 1e-3
    # Leading order of the deficit, with A = alpha / 2 and P the projection onto M:
    # the exact flow keeps ||e||^2 - 2 L <e, A e> + 2 L^2 ||A e||^2, the projected
    # one 2 L^2 ||P A e||^2 in the last term (for N projected steps the same, to
    # 1 / (2 N)), so it holds less by (L^2 / 2) ||(1 - P) alpha e||^2 / ||e||^2.
    # The operator's band-edge rates Re D act on what the product puts on M,
    # -(L / 2) P alpha e at first order: (L^3 / 12) sum 2 |Re D| |P alpha e|^2.
    product = np.fft.rfft(rate * field)
    on_mask = np.zeros_like(product)
    on_mask[bins[tables.admitted[0]]] = product[bins[tables.admitted[0]]]
    projected = float(np.sum(np.fft.irfft(on_mask, size) ** 2))
    removed = (float(np.sum((rate * field) ** 2)) - projected) / initial
    weights = energy_weights(grids.n_omega, GRID.dt, kind="field")
    edge_rate = 2.0 * np.abs(np.asarray(problem.linear.phi_constant)[0, 0].real)
    damped = np.sum(edge_rate * weights * np.abs(on_mask[bins]) ** 2) / np.sum(
        weights * np.abs(spectrum[bins]) ** 2
    )
    deficit = 0.5 * LENGTH**2 * removed + LENGTH**3 / 12.0 * float(damped)
    # The next order is smaller by about L max(alpha) = 0.13: half the leading
    # order bounds it (measured remainders 0.05 and 0.10 of it).
    assert abs(found - (analytic - deficit)) <= 0.5 * deficit


# The off-mask diagnostic and the energy functions (SEP 8 V-E1, section 4.4).

_VOIGT = np.array([[0, 5, 4], [5, 1, 3], [4, 3, 2]])
"""The contracted index of each (j, k) pair: (xx, yy, zz, yz, xz, xy)."""


def _on_mask_state(problem, seed: int) -> np.ndarray:
    """A random state of unit scale at every sample on M, zero off it."""
    return np.where(_admitted(problem), _random_state(problem, seed), 0.0)


def _node_polarisation(problem, state: np.ndarray) -> np.ndarray:
    """The windowed polarisation at each node on the fine time grid, (n_nodes, 3, n_to).

    Synthesised per sample, carried to the nodes and to time with NumPy's own
    transforms times the pad scale, and contracted with the full tensor as an explicit
    triple sum.
    """
    tables = crystal_tables_of(problem.route)
    assert tables is not None
    grids = problem.grids
    spectrum = np.einsum("ckjb,cjb->ckb", tables.field_map, state)
    nodes = _to_nodes(problem, spectrum)
    fine = np.zeros((*nodes.shape[:2], grids.n_to // 2 + 1), dtype=complex)
    fine[..., grids.crop_index] = nodes
    field = grids.pad_scale * np.fft.irfft(fine, grids.n_to, axis=-1)
    tensor = tables.d_lab[:, _VOIGT]
    polarisation = 2.0 * EPS0 * np.einsum("ijk,njt,nkt->nit", tensor, field, field)
    return polarisation * grids.t_window_fine


def _node_weights(problem) -> np.ndarray:
    """Each node's transverse measure: m^2, m, or 1 on the plane wave."""
    geometry = problem.transform.geometry
    return np.ones(1) if geometry is None else np.asarray(geometry.spatial_weights)


def _direct_shares(problem, state: np.ndarray) -> dict[str, float]:
    """The four shares from the two-sided spectrum of the whole fine volume.

    The polarisation's full three-dimensional transform (transverse fft2, temporal
    complex fft) has every (column, fine bin) pair, at negative frequencies too. By
    Parseval its squared magnitudes times the column weight sum to ``n_to`` times the
    node-weighted sum of P^2. Each pair is classified by the stored sample that
    represents it: (c, m) itself for ``m <= n_to / 2``, else its conjugate partner
    (-c, n_to - m), the same light seen from the one-sided spectrum. No one-sided
    weight enters.
    """
    tables = crystal_tables_of(problem.route)
    assert tables is not None
    grids = problem.grids
    n_to = grids.n_to
    full = np.fft.fft(_node_polarisation(problem, state), axis=-1)
    columns = _to_columns(problem, full)
    power = np.sum(np.abs(columns) ** 2, axis=1)  # (n_modes, n_to)
    geometry = problem.transform.geometry
    n_x, n_y = (1, 1) if geometry is None else geometry.shape
    column = np.arange(n_x * n_y)
    partner = ((-(column // n_x)) % n_y) * n_x + (-(column % n_x)) % n_x
    m = np.arange(n_to)
    negative = m > n_to // 2
    stored_column = np.where(negative[None, :], partner[:, None], column[:, None])
    stored_bin = np.broadcast_to(np.where(negative, n_to - m, m), power.shape)
    active = np.flatnonzero(grids.active_mask)
    lowest, highest = grids.crop_index[active[0]], grids.crop_index[active[-1]]
    admitted = np.zeros((n_x * n_y, n_to // 2 + 1), dtype=bool)
    admitted[:, grids.crop_index] = tables.admitted
    on = admitted[stored_column, stored_bin]
    in_band = (stored_bin >= lowest) & (stored_bin <= highest)
    weighted = tables.column_weight[:, None] * power
    return {
        "below": float(np.sum(weighted[stored_bin < lowest])),
        "above": float(np.sum(weighted[stored_bin > highest])),
        "off_mask": float(np.sum(weighted[in_band & ~on])),
        "on_mask": float(np.sum(weighted[in_band & on])),
    }


def _shares_bound(problem) -> float:
    """Rounding of a share relative to the total (class R).

    Two transform pairs, temporal (n_to) and transverse (n_modes), each within
    fft_bound, between two evaluations of P~; a factor of 4 for the quadratic product
    (as in the pass's brute-force test) and 2 more for the squared magnitude. An FFT's
    error is normwise, so a share's error is relative to the total, not to itself.
    """
    return 8.0 * (fft_bound(problem.grids.n_to) + fft_bound(problem.shape[0]))


@pytest.mark.parametrize(("kind", "off_mask"), CONFIGURATIONS)
def test_mask_shares_against_a_direct_sum(kind, off_mask):
    # SEP 8 V-E1 (second half), section 4.5: where the polarisation's spectral
    # content falls, below the active band, above it, in band off M, on M, against
    # a direct classification of the whole fine volume's two-sided spectrum.
    problem, _ = make_crystal_problem(kind, off_mask=off_mask)
    state = _on_mask_state(problem, seed=7)
    found = CrystalPass(problem, node_chunk=5).mask_shares(state)
    expected = _direct_shares(problem, state)
    total = sum(expected.values())
    bound = _shares_bound(problem)
    for name, value in expected.items():
        assert abs(getattr(found, name) - value) <= bound * total, name
    if kind == "plane_wave":
        # M covers the whole active band at q = 0: nothing in band is off M, by
        # construction, not by rounding.
        assert found.off_mask == 0.0
    else:
        # Measured 0.082 (line) and 0.113 (Cartesian) of the total: the polarisation
        # of a state on M puts a share well above zero on in-band samples off M.
        assert found.off_mask > 0.05 * found.total


@pytest.mark.parametrize(("kind", "off_mask"), CONFIGURATIONS)
def test_mask_shares_sum_to_the_real_space_total(kind, off_mask):
    # SEP 8 V-E1 (second half): the four shares add up to the polarisation's energy
    # on the fine grid, n_to sum_nodes w_node sum_t sum_k P_k^2 (Parseval, with the
    # one-sided weights 1 at zero frequency and the fine Nyquist bin, 2 elsewhere).
    problem, _ = make_crystal_problem(kind, off_mask=off_mask)
    state = _on_mask_state(problem, seed=8)
    found = CrystalPass(problem, node_chunk=3).mask_shares(state)
    polarisation = _node_polarisation(problem, state)
    weights = _node_weights(problem)
    expected = problem.grids.n_to * float(
        np.sum(weights[:, None, None] * polarisation**2)
    )
    assert found.total == pytest.approx(expected, rel=_shares_bound(problem), abs=0.0)


def test_mask_shares_weigh_the_zero_and_nyquist_bins_once(monkeypatch):
    # SEP 8 V-E1 (second half): a quadratic polarisation of a field in the active
    # band has no content at the fine Nyquist bin (the fine grid reaches twice the
    # band's top), so the test above cannot see that bin's weight. A white
    # polarisation in place of the contraction has content in every fine bin; the
    # shares must still sum to n_to sum_nodes w_node sum_t sum_k P_k^2.
    problem, _ = make_crystal_problem("line", off_mask=True)
    rng = np.random.default_rng(11)
    drawn: list[np.ndarray] = []

    def _white(d, field):
        values = rng.standard_normal(field.shape)
        drawn.append(values.copy())
        return values

    monkeypatch.setattr(crystal_pass_module, "contract_quadratic", _white)
    found = CrystalPass(problem, node_chunk=4).mask_shares(
        _on_mask_state(problem, seed=12)
    )
    polarisation = np.concatenate(drawn) * problem.grids.t_window_fine
    spectrum = np.fft.rfft(polarisation, axis=-1)
    # The Nyquist and zero bins carry a share well above rounding (about 1 / n_to
    # each for white noise).
    edges = np.sum(np.abs(spectrum[..., [0, -1]]) ** 2) / np.sum(np.abs(spectrum) ** 2)
    assert edges > 1e-4
    expected = problem.grids.n_to * float(
        np.sum(_node_weights(problem)[:, None, None] * polarisation**2)
    )
    assert found.total == pytest.approx(expected, rel=_shares_bound(problem), abs=0.0)


@pytest.mark.parametrize("kind", ["line", "cartesian"])
def test_mask_shares_are_chunk_invariant(kind):
    # SEP 8 section 6.7: the shares are sums over node chunks, so any chunk gives the
    # same shares, to the rounding of one temporal transform pair per node (the
    # batched transforms' last bits depend on the chunk, as the pass's do), relative
    # to the total.
    problem, _ = make_crystal_problem(kind, off_mask=True)
    state = _on_mask_state(problem, seed=9)
    reference = CrystalPass(problem, node_chunk=problem.shape[0]).mask_shares(state)
    bound = 2.0 * fft_bound(problem.grids.n_to)
    for chunk in (1, 3):
        found = CrystalPass(problem, node_chunk=chunk).mask_shares(state)
        for name in ("below", "above", "off_mask", "on_mask"):
            difference = abs(getattr(found, name) - getattr(reference, name))
            assert difference <= bound * reference.total, (chunk, name)


SH_WAVELENGTH = WAVELENGTH / 2.0
"""The second harmonic of the 1030 nm pulse, m: inside the nonlinear grid's band."""


def _d22_medium():
    """Constant indices 1.66 and 1.55, ``d22 = 2 pm/V`` alone (a test value)."""
    d = np.zeros((3, 6))
    d[1, 1] = 2e-12
    return uniaxial_medium(1.66, 1.55, d)


def _fundamental_and_harmonic(admitted, box, grid, space):
    """150 fs ordinary pulses at 1030 nm and 515 nm, 1e8 V/m peak each."""
    fundamental, harmonic = (
        quasi_cw_launch(branch=0, wavelength=wavelength, fwhm=150e-15, peak_field=1e8)
        for wavelength in (WAVELENGTH, SH_WAVELENGTH)
    )
    return fundamental(admitted, box, grid, space) + harmonic(
        admitted, box, grid, space
    )


@functools.cache
def _d22_case() -> CrystalCase:
    """The plane wave in the d22 medium on the nonlinear grid (409 to 5908 nm)."""
    return crystal_case(
        PlaneWaveGrid(),
        _d22_medium(),
        ORIENTATION,
        _fundamental_and_harmonic,
        frame=crystal_cases.FRAME,
        length=LENGTH,
        steps=2,
    )


def _single_band(problem, state: np.ndarray, wavelength: float) -> np.ndarray:
    """The state restricted to a 100 nm band about a wavelength."""
    omega = np.asarray(problem.grids.omega)
    low = 2.0 * math.pi * C / (wavelength + 50e-9)
    high = 2.0 * math.pi * C / (wavelength - 50e-9)
    return np.where((omega >= low) & (omega <= high), state, 0.0)


def test_mask_shares_see_rectification_and_the_third_harmonic():
    # SEP 8 V-E1 (second half), section 6.7: on the plane wave with d22, a 1030 nm
    # pulse alone drives rectification (below the band, which starts at 5908 nm) and
    # its second harmonic (515 nm, in band); a quadratic response has no third
    # harmonic of one pulse. With the 515 nm pulse beside it the sum frequency,
    # 343 nm, lies above the band's top (409 nm).
    case = _d22_case()
    problem = case.translation.problem
    state = problem.initial.field0
    crystal_pass = CrystalPass(problem, node_chunk=1)
    both = crystal_pass.mask_shares(state)
    alone = crystal_pass.mask_shares(_single_band(problem, state, WAVELENGTH))
    # Equal envelopes e(t) on cos(omega t) and cos(2 omega t): P is 2 eps0 d22 times
    # E^2 = e^2 [1 + cos(omega t) + cos(3 omega t) + cos(2 omega t) / 2 + cos(4
    # omega t) / 2] (the 1030 nm pulse alone: e^2 [1 + cos(2 omega t)] / 2). Every
    # term carries the same e^4, so the shares of sum_t P^2 are the mean squares 1,
    # 1/2, 1/2, 1/8, 1/8 over 9/4: DC 4/9 below the band; 3 omega and 4 omega (257
    # nm) 5/18 above it; omega and 2 omega 5/18 in band. Alone: DC 2/3, 2 omega 1/3,
    # nothing above. Each product lies at least 14 of its spectral 1/e widths
    # (4 sqrt(ln 2) / 150 fs = 2.2e13 rad/s) from the band's edges, so the tails
    # across them are below 1e-80 and the ratios hold to rounding: measured 1e-16,
    # bounded by the FFT pair's fft_bound.
    bound = fft_bound(problem.grids.n_to)
    expected = {"below": 4 / 9, "above": 5 / 18, "off_mask": 0.0, "on_mask": 5 / 18}
    for name, share in expected.items():
        assert getattr(both, name) / both.total == pytest.approx(share, abs=bound)
    expected = {"below": 2 / 3, "above": 0.0, "off_mask": 0.0, "on_mask": 1 / 3}
    for name, share in expected.items():
        assert getattr(alone, name) / alone.total == pytest.approx(share, abs=bound)
    # Nothing is off M, exactly: M covers the active band at q = 0.
    assert both.off_mask == alone.off_mask == 0.0


def test_mask_shares_cost_nothing_in_a_stage(monkeypatch):
    # SEP 8 section 6.8: the diagnostic runs only on request; a run never calls it.
    def _refuse(*args, **kwargs):
        raise AssertionError("mask_shares called in a run")

    monkeypatch.setattr(CrystalPass, "mask_shares", _refuse)
    case = _d22_case()
    final = run_final(case)
    assert np.all(np.isfinite(final))
    assert energy(final, case) > 0.0


@pytest.mark.parametrize(
    ("kind", "chunk"), [("line", 1), ("line", 4), ("cartesian", 1), ("cartesian", 16)]
)
def test_mask_shares_memory_peak(kind, chunk):
    # SEP 8 section 6.8: the diagnostic holds the pass's scratch (48 B per (column,
    # bin)) and the larger of: per node of a chunk the source pass's buffers (field,
    # products, polarisation), bounded at 12.6 n_to reals, the pass's own measured
    # peak; or a Boolean of the samples off M (1 B per (column, bin)) beside the
    # einsum's buffers that cast the Boolean, which are NumPy's iterator buffers and
    # do not grow with the grid: measured 156 kB on the line and 203 kB on the
    # Cartesian grid at a chunk of one, so a fixed term of 256 KiB, rather than 200
    # KiB, which left the Cartesian case 1 % of headroom and depends on NumPy's
    # buffer size. Never a fine volume. 5 % slack for the allocator's bookkeeping.
    problem, _ = make_crystal_problem(kind, off_mask=True)
    n_modes, _, n_omega = problem.shape
    state = _on_mask_state(problem, seed=10)
    crystal_pass = CrystalPass(problem, node_chunk=chunk)
    crystal_pass.mask_shares(state)
    tracemalloc.start()
    try:
        base = tracemalloc.get_traced_memory()[0]
        crystal_pass.mask_shares(state)
        peak = tracemalloc.get_traced_memory()[1] - base
    finally:
        tracemalloc.stop()
    samples = n_modes * n_omega
    nodes = 12.6 * 8 * problem.grids.n_to * chunk
    limit = 48 * samples + max(nodes, samples + 256 * 1024)
    assert peak <= 1.05 * limit


def _helper_case(kind: CrystalKind, off_mask: bool) -> CrystalCase:
    """The builder's configuration as the run helpers' case, for their energy."""
    translation = make_crystal_problem(kind, off_mask=off_mask)
    tables = crystal_tables_of(translation.problem.route)
    assert tables is not None
    configuration = crystal_cases.crystal_case(kind, off_mask=off_mask)
    return CrystalCase(
        translation, GRID, configuration.space, configuration.medium, tables
    )


def _energy_weights() -> np.ndarray:
    return energy_weights(GRID.n_omega, GRID.dt, kind="field")


@pytest.mark.parametrize(("kind", "off_mask"), CONFIGURATIONS)
def test_crystal_energy_equals_the_helper(kind, off_mask):
    # SEP 8 section 4.4: U = eps0 c / 2 sum |a|^2 w_c w_b, in J/m^2, J/m or J. The
    # builder scales each launch to its configuration's energy, which the launch
    # energy test confirms independently from the Poynting flux of the re-solved
    # branch fields.
    case = _helper_case(kind, off_mask)
    tables = case.tables
    launch = case.translation.problem.initial.field0
    found = crystal_energy(launch, tables, _energy_weights())
    # The same sum in the same order: rounding of the scaling alone (a few eps).
    assert found == pytest.approx(energy(launch, case), rel=1e-14, abs=0.0)
    expected = crystal_cases.crystal_case(kind, off_mask=off_mask).energy
    # Two pairwise sums of 4128 to 33024 terms and the builder's square-root scale.
    assert found == pytest.approx(expected, rel=1e-14, abs=0.0)


def test_crystal_energy_of_a_gaussian_pulse():
    # SEP 8 section 4.4: on the plane wave, eps0 c times the integral of e(t)^2, for
    # e = peak exp(-2 ln2 t^2 / tau^2) cos(omega t): eps0 c peak^2 tau sqrt(pi / (4
    # ln2)) / 2. The 1 ps window truncates it below 1e-30; the coarse band holds the
    # spectrum to 1e-30. Each pulse alone, then both, whose cross term vanishes
    # (spectra 1e3 widths apart).
    case = _d22_case()
    problem = case.translation.problem
    weights = energy_weights(case.grid.n_omega, case.grid.dt, kind="field")
    peak, fwhm = 1e8, 150e-15
    single = 0.5 * EPS0 * C * peak**2 * fwhm * math.sqrt(math.pi / (4 * math.log(2)))
    state = problem.initial.field0
    for wavelength in (WAVELENGTH, SH_WAVELENGTH):
        pulse = _single_band(problem, state, wavelength)
        found = crystal_energy(pulse, case.tables, weights)
        assert found == pytest.approx(single, rel=1e-10, abs=0.0)
    found = crystal_energy(state, case.tables, weights)
    assert found == pytest.approx(2.0 * single, rel=1e-10, abs=0.0)


@pytest.mark.parametrize(("kind", "off_mask"), CONFIGURATIONS)
def test_off_mask_energy_counts_only_off_mask(kind, off_mask):
    # SEP 8 sections 4.4 and 4.5: the energy M would remove from a state. A launch
    # lies on M (translation refuses one that does not), so it is zero; a state of
    # ones has eps0 c / 2 times twice (two branches) the weights summed off M.
    case = _helper_case(kind, off_mask)
    tables = case.tables
    weights = _energy_weights()
    launch = case.translation.problem.initial.field0
    assert off_mask_energy(launch, tables, weights) == 0.0
    ones = np.ones(case.translation.problem.shape, dtype=complex)
    off = ~tables.admitted
    expected = EPS0 * C * float(np.sum((tables.column_weight[:, None] * weights)[off]))
    # One sum of up to 33024 terms each way, in different orders.
    found = off_mask_energy(ones, tables, weights)
    assert found == pytest.approx(expected, rel=1e-13, abs=0.0)
    # Additive: the launch on M and ones off M.
    mixed = np.where(_on_branches(tables.admitted), launch, 1.0)
    assert off_mask_energy(mixed, tables, weights) == pytest.approx(
        expected, rel=1e-13, abs=0.0
    )
    assert crystal_energy(mixed, tables, weights) == pytest.approx(
        expected + crystal_energy(launch, tables, weights), rel=1e-13, abs=0.0
    )


@pytest.mark.parametrize("function", [crystal_energy, off_mask_energy])
@pytest.mark.parametrize("wrong", ["weights", "columns", "bins"])
def test_crystal_energy_refuses_mismatched_shapes(function, wrong):
    # SEP 8 section 4.4: the energy is a sum over the tables' (column, bin) samples.
    # A state or weights of another shape is refused by name rather than broadcast:
    # a state of one column against the line's 16 column weights would otherwise
    # broadcast silently to a wrong energy. Called past the import hook, as in
    # production, whose shape checks would refuse first.
    case = _helper_case("line", True)
    tables = case.tables
    state = np.array(case.translation.problem.initial.field0)
    weights = _energy_weights()
    if wrong == "weights":
        weights = weights[:-1]
    elif wrong == "columns":
        state = state[:1]
    else:
        state = np.concatenate([state, state[..., :1]], axis=-1)
    with pytest.raises(BackendError, match=r"state.*weights|weights.*state"):
        unchecked(function)(state, tables, weights)
