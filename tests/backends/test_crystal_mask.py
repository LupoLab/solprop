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

import numpy as np
import pytest

from backends import crystal_cases
from backends.crystal_cases import FRAME, GRID, LENGTH, ORIENTATION, WAVELENGTH
from backends.crystal_runs import (
    CrystalCase,
    crystal_case,
    energy,
    quasi_cw_launch,
    run_final,
)
from bounds import assert_within, fft_bound
from builders import uniaxial_medium
from solprop.backends.numpy_ref.backend import NumpyRefBackend
from solprop.backends.numpy_ref.crystal_pass import CrystalPass
from solprop.boundaries import absorber
from solprop.constants import EPS0, C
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
    "cartesian": FreeGrid(300e-6, 20, 300e-6, 20, collar_fraction=6.0),
}
"""Grids with room for a node collar outside the requested 300 um.

The Cartesian collar needs at least about 16 (1 + f) / f samples per axis, for a
collar fraction f, to fit a protected band inside the safety ramp; 20 x 20 at f = 6
does."""

COLLAR_ABSORBERS: dict[CrystalKind, SpatialAbsorber] = {
    "line": SpatialAbsorber(),
    # A protected band of 1.3e4 rad/m: above the 1.24e4 rad/m the Planck profile needs
    # over the 1.8 mm collar, below the safety ramp at 1.35e4 rad/m.
    "cartesian": SpatialAbsorber(kappa=1.3e4),
}
"""The node collars: the line's band from its launch, the Cartesian one's declared."""


CARTESIAN_COLLAR = pytest.param("cartesian", marks=pytest.mark.medium)
"""The Cartesian collar case: its 400 columns' tables, built twice because the collar's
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
    nodes = _to_nodes(problem, state)
    fine = np.zeros((*state.shape[:2], grids.n_to // 2 + 1), dtype=complex)
    fine[..., grids.crop_index] = nodes
    time = np.fft.irfft(fine, grids.n_to, axis=-1)
    spectrum = np.fft.rfft(-0.5 * (collar + temporal) * time, axis=-1)
    expected = np.where(
        admitted, _to_columns(problem, spectrum[..., grids.crop_index]), 0.0
    )
    # Two transform pairs, temporal and transverse, each within fft_bound; a safety
    # factor of 4 for the products with the rates and the sum of the two terms.
    bound = 4.0 * (fft_bound(grids.n_to) + fft_bound(problem.shape[0]))
    assert_within(found, expected, bound, what=kind)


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
    # the term exactly, and the free route's own collar term is not switched on.
    assert not workspace.stage_source._in_stage_absorber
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


@pytest.mark.parametrize("scheme", SCHEMES)
def test_temporal_absorber_on_branch_amplitudes(scheme):
    # SEP 8 section 6.5: the temporal collar acts on the branch amplitudes in time.
    # An ordinary pulse in the frame of its own branch (constant indices: it neither
    # moves nor disperses) placed on the collar's ramp keeps its shape at each time
    # sample and loses energy at alpha(t): U(L) = eps0 c sum_t e(t)^2 exp(-alpha(t) L)
    # dt, on the coarse grid under the split scheme (where the factor is exact per
    # step) and on the fine grid in-stage.
    case = crystal_case(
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
    problem, _ = case.translation
    launch = problem.initial.field0
    grids = problem.grids
    if scheme == "split_step":
        rate = problem.responses.temporal_absorber
        field = np.fft.irfft(launch[0, 0], GRID.n_t)
        step = GRID.dt
    else:
        rate = problem.responses.temporal_absorber_fine
        fine = np.zeros(grids.n_to // 2 + 1, dtype=complex)
        fine[grids.crop_index] = launch[0, 0]
        field = grids.pad_scale * np.fft.irfft(fine, grids.n_to)
        step = grids.dt_fine
    assert rate is not None
    # The launch's energy in time and in frequency agree to rounding: the time
    # samples below are the launch's own field.
    initial = EPS0 * C * float(np.sum(field**2)) * step
    assert initial == pytest.approx(energy(launch, case), rel=1e-12, abs=0.0)
    expected = EPS0 * C * float(np.sum(field**2 * np.exp(-rate * LENGTH))) * step
    found = energy(run_final(case), case)
    # The collar takes a measurable share (above 1e-3) of the pulse.
    assert expected < (1.0 - 1e-3) * initial
    # The split factor is exact per step; the in-stage march is DOPRI5's at h alpha
    # / 2 <= 8e-3 per step (local error ~ 1e-13). Both also lose the share of
    # alpha(t) e(t) that falls off M, which M removes after each step or stage: about
    # 5e-10 of the energy here (the same iteration without M matches the reference to
    # 2e-16). 1e-9 bounds both.
    assert found == pytest.approx(expected, rel=1e-9, abs=0.0)
