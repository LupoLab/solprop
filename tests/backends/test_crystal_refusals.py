# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Both backends refuse the crystal route by name, and a built crystal problem's launch.

The reference executes the crystal route from a later release of this SEP's work; until
then each backend's ``_refuse_unsupported`` names it before ``validate_run`` and before
anything is allocated (SEP 8 C9). Two forms are held: a valid line problem whose route
is replaced by a hand-built line crystal route, where the refusal must come first
whatever the rest holds, and a valid crystal problem of each kind assembled by
``backends/crystal_cases.py``, end to end.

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
    LAUNCH_ENERGY,
    MEDIUM,
    ORIENTATION,
    TEST_THRESHOLDS,
    WAVELENGTH,
    crystal_space,
    make_crystal_problem,
)
from bounds import assert_within, fft_bound, gamma
from builders import scaled_berreman
from crystal_route_cases import hand_route
from solprop.backends.numpy_ref.backend import NumpyRefBackend
from solprop.boundaries import SpatialAbsorber
from solprop.constants import C
from solprop.crystal import apply_gauge, forward_branches, masked_branches
from solprop.driver import Simulation, SimulationSettings
from solprop.exceptions import BackendError, TranslationError
from solprop.grid import EnvelopeGrid, LineGrid, PlaneWaveGrid
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.spatial import SpatialMedium
from solprop.stepper import PIController
from solprop.translate.problem import Translation, validate_run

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


def test_numpy_ref_refuses_a_crystal_route_by_name(line_run):
    problem, request = line_run
    # The problem is not a valid crystal problem (one polarisation, an envelope grid),
    # so a BackendError below shows the route was refused before validation.
    with pytest.raises(TranslationError):
        validate_run(problem, request)
    with pytest.raises(
        BackendError, match="does not execute the line crystal route yet"
    ):
        NumpyRefBackend(problem, request)


def test_native_refuses_a_crystal_route_by_name(line_run):
    native = pytest.importorskip("solprop_native")
    problem, request = line_run
    with pytest.raises(BackendError, match="CrystalRoute"):
        native.NativeBackend(problem, request)


_ROUTE_NAMES = {
    "plane_wave": "plane-wave crystal",
    "line": "line crystal",
    "cartesian": "Cartesian crystal",
}

_EIGEN_ROUNDING = gamma(64)
"""The backward error of LAPACK's QR iteration on a 4 x 4 matrix, as a multiple of
``||K||``: the flux normalisation's rounding before the eigenvector conditioning
(as ``tests/crystal/test_crystal_branches.py`` bounds the flux Gram matrix)."""


@pytest.fixture(scope="module", params=KINDS)
def built(request) -> Translation:
    """A valid crystal problem of each kind and its run, from the shared builder."""
    return make_crystal_problem(request.param)


def test_built_crystal_problem_passes_validate_run(built):
    # SEP 8 section 9: the assembled problem and its fixed-schedule run are valid
    # together, launch included (exactly zero off the mask and outside the box).
    problem, request = built
    validate_run(problem, request)
    assert np.any(problem.initial.field0[:, 0] != 0.0)
    assert np.any(problem.initial.field0[:, 1] != 0.0)


def test_numpy_ref_refuses_a_built_crystal_problem_by_name(built):
    # SEP 8 C9, end to end: a valid crystal problem of each kind is refused by name.
    problem, request = built
    name = _ROUTE_NAMES[problem.route.kind]
    with pytest.raises(BackendError, match=f"does not execute the {name} route yet"):
        NumpyRefBackend(problem, request)


def test_native_refuses_a_built_crystal_problem_by_name(built):
    native = pytest.importorskip("solprop_native")
    problem, request = built
    with pytest.raises(BackendError, match="CrystalRoute"):
        native.NativeBackend(problem, request)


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


def test_built_crystal_problem_launch_energy_is_equal_flux(built):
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
    kind = problem.route.kind
    space = crystal_space(kind)
    launch = problem.initial.field0
    n_columns = launch.shape[0]
    k_x, k_y = np.asarray(space.k_x), np.asarray(space.k_y)
    q_x = 0.0 - np.tile(k_x, k_y.size)
    q_y = 0.0 - np.repeat(k_y, k_x.size)

    column, bin_ = np.nonzero(np.any(launch != 0.0, axis=1))
    omega = GRID.omega[bin_]
    permittivity = MEDIUM.permittivity_lab(omega, ORIENTATION)
    masked = masked_branches(
        permittivity,
        omega,
        q_x[column],
        q_y[column],
        **TEST_THRESHOLDS.masked_keywords(),
    )
    assert np.all(masked.admitted)
    anchor_omega = np.asarray(GRID.omega[_anchor_bin()])
    anchor = forward_branches(
        MEDIUM.permittivity_lab(anchor_omega, ORIENTATION),
        anchor_omega,
        np.asarray(0.0),
        np.asarray(0.0),
        separation_margin=TEST_THRESHOLDS.separation_margin,
    )
    gauged = apply_gauge(
        masked.branches,
        anchor,
        admitted=masked.admitted,
        **TEST_THRESHOLDS.gauge_keywords(),
    )
    amplitudes = launch[column, :, bin_]  # (samples, branch)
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
    assert_within(energy, LAUNCH_ENERGY[kind], bound, what=f"{kind} launch energy")
