# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The native backend refuses a crystal route it does not run by name; both run it.

The native backend's ``_refuse_unsupported`` names the crystal route on an envelope
grid before ``validate_run`` and before anything is allocated (SEP 8 section 6.7, C9);
the reference executes the route, and so does native on a field grid. Two forms are
held: a line problem on an envelope grid whose route is replaced by a hand-built line
crystal route, where native's refusal must come first whatever the rest holds, and a
valid crystal problem of each kind assembled by ``backends/crystal_cases.py``, end to
end.

The built problem's launch is checked against the equal-flux energy of SEP 8 section
4.4 by an independent construction: the branch fields re-solved, the real laboratory
fields synthesised in space and time, and the axial Poynting flux integrated.
"""

import dataclasses
import math

import numpy as np
import pytest

from backends.crystal_cases import (
    GRID,
    KINDS,
    WAVELENGTH,
    crystal_case,
    crystal_launch,
    make_crystal_problem,
)
from bounds import assert_within, fft_bound, gamma
from builders import scaled_berreman
from crystal_route_cases import hand_route
from sessions.runs import final_field
from solprop.backends.numpy_ref.backend import NumpyRefBackend
from solprop.boundaries import SpatialAbsorber
from solprop.constants import C
from solprop.crystal import (
    BRANCH_BELOW_CUTOFF,
    BRANCH_EVANESCENT,
    apply_gauge,
    forward_branches,
    masked_branches,
)
from solprop.driver import Simulation, SimulationSettings
from solprop.exceptions import BackendError, TranslationError
from solprop.grid import EnvelopeGrid, LineGrid, PlaneWaveGrid
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.spatial import SpatialMedium
from solprop.stepper import PIController
from solprop.translate.crystal_tables import CrystalTables
from solprop.translate.problem import PropagationProblem, Translation, validate_run
from solprop.translate.routes import CrystalRoute

LENGTH = 1e-3


@pytest.fixture(scope="module")
def line_run():
    """A short free-space line run, its route replaced by a crystal one, and request."""
    settings = SimulationSettings(
        controller=PIController(rtol=1e-7, atol=0.0),
        save_planes=[LENGTH],
        dz_max=LENGTH / 8,
        dz_init=LENGTH * 1e-3,
        backend="numpy_ref",
        spatial_absorber=SpatialAbsorber(real_space=False),
    )
    simulation = Simulation.from_free(
        EnvelopeGrid.from_limits(LENGTH, 800e-9, (700e-9, 900e-9), 200e-15),
        LineGrid(300e-6, 16),
        SpatialMedium(1.0),
        [],
        SpatialPulse(GaussianPulse(wavelength=800e-9, fwhm=50e-15, energy=1e-9), 40e-6),
        settings=settings,
        noise=None,
    )
    problem = simulation.translate()
    crystal = dataclasses.replace(problem, route=hand_route("line"))
    return crystal, simulation.run_request()


def test_numpy_ref_does_not_refuse_the_crystal_route_by_name(line_run):
    problem, request = line_run
    # The problem is not a valid crystal problem (one polarisation, an envelope grid):
    # the reference refuses it for what it holds, never for its route.
    with pytest.raises(TranslationError) as invalid:
        validate_run(problem, request)
    with pytest.raises(TranslationError) as refused:
        NumpyRefBackend(problem, request)
    assert str(refused.value) == str(invalid.value)


def test_native_refuses_a_crystal_route_by_name(line_run):
    native = pytest.importorskip("solprop_native")
    problem, request = line_run
    with pytest.raises(BackendError, match="CrystalRoute"):
        native.NativeBackend(problem, request)


_EIGEN_ROUNDING = gamma(64)
"""The backward error of LAPACK's QR iteration on a 4 x 4 matrix, as a multiple of
``||K||``: the flux normalisation's rounding before the eigenvector conditioning
(as ``tests/crystal/test_crystal_branches.py`` bounds the flux Gram matrix)."""


_CASES = [(kind, False) for kind in KINDS] + [("line", True), ("cartesian", True)]
"""Each kind's configuration, and the line and Cartesian ones with samples off M."""


@pytest.fixture(
    scope="module",
    params=_CASES,
    ids=[f"{kind}{'-off_mask' if off else ''}" for kind, off in _CASES],
)
def built_case(request) -> tuple[str, bool]:
    """A configuration: its kind, and whether it is the one with samples off M."""
    return request.param


@pytest.fixture(scope="module")
def built(built_case) -> Translation:
    """A valid crystal problem of the configuration and its run, from the builder."""
    kind, off_mask = built_case
    return make_crystal_problem(kind, off_mask=off_mask)


def test_built_crystal_problem_passes_validate_run(built):
    # SEP 8 section 9: the assembled problem and its fixed-schedule run are valid
    # together, launch included (exactly zero off the mask and outside the box).
    problem, request = built
    validate_run(problem, request)
    assert np.any(problem.initial.field0[:, 0] != 0.0)
    assert np.any(problem.initial.field0[:, 1] != 0.0)


def test_numpy_ref_runs_a_built_crystal_problem(built):
    # SEP 8 section 6.7, end to end: the reference runs a valid crystal problem of
    # each kind to its last plane.
    problem, request = built
    state = final_field(NumpyRefBackend(problem, request), problem, request)
    assert state.shape == problem.shape
    assert np.all(np.isfinite(state))


def test_native_runs_a_built_crystal_problem(built):
    # SEP 8 section 6.7 on native: a valid crystal problem of each kind runs to its
    # last plane on a CPU build (its parity: backends/test_native_crystal_stage.py).
    native = pytest.importorskip("solprop_native")
    problem, request = built
    state = final_field(native.NativeBackend(problem, request), problem, request)
    assert state.shape == problem.shape
    assert np.all(np.isfinite(state))


def _anchor_bin() -> int:
    """The active bin nearest the frame's frequency, the lower on a tie (SEP 8 4.8)."""
    active = np.flatnonzero(GRID.active_mask)
    distance = np.abs(GRID.omega[active] - 2.0 * math.pi * C / WAVELENGTH)
    return int(active[np.argmin(distance)])


def _flux_rounding(permittivity, omega, k_x, k_y) -> float:
    """The largest flux-normalisation rounding over the samples, relative.

    ``gamma(64)`` times ``cond(V) ||K|| / (omega / c)`` of the scaled Berreman
    eigenproblem of each sample (the bound of the branches' flux Gram matrix).
    """
    scaled, _ = scaled_berreman(permittivity, omega, k_x, k_y)
    _, vectors = np.linalg.eig(scaled)
    conditioning = (
        np.linalg.cond(vectors) * np.linalg.norm(scaled, 2, axis=(-2, -1)) * C / omega
    )
    return _EIGEN_ROUNDING * float(np.max(conditioning))


def test_built_crystal_problem_launch_energy_is_equal_flux(built, built_case):
    # SEP 8 section 4.4: equal-flux amplitudes a_j in V/m carry the axial flux
    # eps0 c |a_j|^2 / 2 per branch. Independently of the builder's sum of |a_j|^2,
    # the branch fields are re-solved at q = 0.0 - k^(s) on the launch's samples and
    # gauged against the anchor, the laboratory spectra E = sum_j e_j a_j and
    # H = sum_j h_j a_j synthesised in the kernel's convention, inverse-transformed to
    # real fields (transverse inverse FFT dividing by n, then the temporal inverse
    # rfft on the n_t coarse samples), and the instantaneous (E x H)_z integrated over
    # time (dt) and the transverse measure (dx dy, dx, or none on the plane wave).
    # Both branches are launched, with different amplitudes and one phase, so the
    # cross-branch flux, which vanishes only for flux-orthogonal maps, is exercised.
    problem, _ = built
    kind, off_mask = built_case
    case = crystal_case(kind, off_mask=off_mask)
    space = case.space
    launch = problem.initial.field0
    n_columns = launch.shape[0]
    k_x, k_y = np.asarray(space.k_x), np.asarray(space.k_y)
    q_x = 0.0 - np.tile(k_x, k_y.size)
    q_y = 0.0 - np.repeat(k_y, k_x.size)

    column, bin_ = np.nonzero(np.any(launch != 0.0, axis=1))
    omega = GRID.omega[bin_]
    permittivity = case.medium.permittivity_lab(omega, case.orientation)
    masked = masked_branches(
        permittivity,
        omega,
        q_x[column],
        q_y[column],
        **case.thresholds.masked_keywords(),
    )
    assert np.all(masked.admitted)
    anchor_omega = np.asarray(GRID.omega[_anchor_bin()])
    anchor = forward_branches(
        case.medium.permittivity_lab(anchor_omega, case.orientation),
        anchor_omega,
        np.asarray(0.0),
        np.asarray(0.0),
        separation_margin=case.thresholds.separation_margin,
    )
    gauged = apply_gauge(
        masked.branches,
        anchor,
        admitted=masked.admitted,
        **case.thresholds.gauge_keywords(),
    )
    amplitudes = launch[column, :, bin_]  # (samples, branch)
    # Both branches carry light at the same samples: the cross-branch terms enter.
    assert np.any(np.all(amplitudes != 0.0, axis=1))
    electric = np.zeros((n_columns, 3, GRID.n_omega), complex)
    magnetic = np.zeros((n_columns, 3, GRID.n_omega), complex)
    electric[column, :, bin_] = np.einsum("sij,sj->si", gauged.electric, amplitudes)
    magnetic[column, :, bin_] = np.einsum("sij,sj->si", gauged.magnetic, amplitudes)

    shape = (k_y.size, k_x.size, 3, GRID.n_omega)  # columns x fastest
    if isinstance(space, PlaneWaveGrid):
        electric_x, magnetic_x = electric.reshape(shape), magnetic.reshape(shape)
        area = 1.0
    else:
        electric_x = np.fft.ifft2(electric.reshape(shape), axes=(0, 1))
        magnetic_x = np.fft.ifft2(magnetic.reshape(shape), axes=(0, 1))
        area = float(space.spatial_weights[0])
        assert np.all(space.spatial_weights == area)
    field = np.fft.irfft(electric_x, n=GRID.n_t, axis=-1)
    flux_field = np.fft.irfft(magnetic_x, n=GRID.n_t, axis=-1)
    poynting = field[..., 0, :] * flux_field[..., 1, :] - (
        field[..., 1, :] * flux_field[..., 0, :]
    )
    energy = float(np.sum(poynting)) * GRID.dt * area

    # Parseval makes the two sides equal in exact arithmetic; what remains is the
    # branch maps' flux normalisation over the launch's samples and the transforms.
    bound = _flux_rounding(permittivity, omega, q_x[column], q_y[column]) + fft_bound(
        GRID.n_t * n_columns
    )
    assert_within(energy, case.energy, bound, what=f"{kind} launch energy")


@pytest.mark.parametrize(("kind", "minimum"), [("line", 250), ("cartesian", 2500)])
def test_off_mask_crystal_case_has_in_band_samples_off_the_mask(kind, minimum):
    # SEP 8 section 4.5: the off-mask configuration holds in-band samples off M, for
    # both reasons a 2.5 um grid gives (evanescent, and below the 0.9 cutoff), at
    # least `minimum` of them (275 and 2831 when written). The mask is re-solved at
    # each column's q = 0.0 - k^(s) and equals the tables'.
    problem = make_crystal_problem(kind, off_mask=True).problem
    case = crystal_case(kind, off_mask=True)
    tables = _tables(problem)
    active = np.flatnonzero(GRID.active_mask)
    k_x, k_y = np.asarray(case.space.k_x), np.asarray(case.space.k_y)
    shape = (k_x.size * k_y.size, active.size)
    q_x = np.broadcast_to((0.0 - np.tile(k_x, k_y.size))[:, None], shape)
    q_y = np.broadcast_to((0.0 - np.repeat(k_y, k_x.size))[:, None], shape)
    omega = GRID.omega[active]
    masked = masked_branches(
        np.broadcast_to(
            case.medium.permittivity_lab(omega, case.orientation), (*shape, 3, 3)
        ),
        np.broadcast_to(omega, shape),
        q_x,
        q_y,
        **case.thresholds.masked_keywords(),
    )
    assert np.array_equal(masked.admitted, tables.admitted[:, active])
    reasons = np.bincount(masked.reason.ravel(), minlength=4)
    assert reasons[BRANCH_EVANESCENT] > 0 and reasons[BRANCH_BELOW_CUTOFF] > 0
    assert int(np.count_nonzero(~masked.admitted)) >= minimum
    # Some of them inside the product box, where the launch could reach.
    assert np.any(~tables.admitted[:, active] & tables.product_box[:, None])


def _tables(problem: PropagationProblem) -> CrystalTables:
    route = problem.route
    assert isinstance(route, CrystalRoute)
    return route.tables


def test_built_crystal_field_map_is_zero_off_the_mask(built):
    # SEP 8 section 4.5: F_E = 0 exactly off M, inactive bins included.
    problem, _ = built
    tables = _tables(problem)
    off = ~tables.admitted
    assert np.all(np.moveaxis(tables.field_map, -1, 1)[off] == 0.0)
    assert np.all(np.any(tables.field_map != 0.0, axis=(1, 2))[tables.admitted])


def test_off_mask_crystal_case_refuses_the_plane_wave():
    with pytest.raises(ValueError, match="needs transverse columns"):
        make_crystal_problem("plane_wave", off_mask=True)


def _mutable_parts(item, path: str, seen: set[int]) -> list[str]:
    """Every writable array and unfrozen dataclass reachable from `item`."""
    if id(item) in seen:
        return []
    seen.add(id(item))
    if isinstance(item, np.ndarray):
        return [path] if item.flags.writeable else []
    found = []
    if dataclasses.is_dataclass(item) and not isinstance(item, type):
        if not type(item).__dataclass_params__.frozen:  # pyright: ignore[reportAttributeAccessIssue]
            found.append(path)
        for entry in dataclasses.fields(item):
            found += _mutable_parts(
                getattr(item, entry.name), f"{path}.{entry.name}", seen
            )
    elif isinstance(item, (tuple, list, dict, set)):
        if not isinstance(item, tuple):
            found.append(path)
        values = item.values() if isinstance(item, dict) else item
        for index, value in enumerate(values):
            found += _mutable_parts(value, f"{path}[{index}]", seen)
    return found


@pytest.mark.parametrize("kind", KINDS)
def test_shared_crystal_problems_are_read_only(kind):
    # The default problems are built once and shared between test modules, so none
    # may be changed in place: every reachable array is read-only, every record frozen.
    translation = make_crystal_problem(kind)
    assert make_crystal_problem(kind) is translation
    assert _mutable_parts(translation, "translation", set()) == []
    assert not crystal_launch(kind).flags.writeable
    problem = translation.problem
    phi = problem.linear.phi_constant
    assert phi is not None
    for array in (problem.initial.field0, _tables(problem).field_map, phi):
        with pytest.raises(ValueError, match="read-only"):
            array.flat[0] = 1.0
