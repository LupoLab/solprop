# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Lowering a transverse index profile, its lattice and its refusals (SEP 57, V13)."""

import math

import numpy as np
import pytest
from numpy.testing import assert_allclose

from solprop.backends.numpy_ref.planes import IndexPlanes, plane_weights
from solprop.driver import SimulationSettings
from solprop.driver.simulation import Simulation
from solprop.exceptions import TranslationError
from solprop.grid import EnvelopeGrid, FreeGrid, LineGrid, RadialGrid
from solprop.profiles import Linear
from solprop.spatial import SpatialMedium
from solprop.stepper import FixedSchedule, LowStorageRungeKutta, Multistep
from solprop.stepper.lattice import PlaneKind, PlaneLattice
from solprop.translate.index_profile import (
    IndexProfile,
    default_plane_spacing,
    gradient_term,
    local_shape,
    obliquity,
    profile_lattice,
)
from solprop.transverse_profile import PowerLawProfile, ProfileShape, SeparableProfile

FIBRE = PowerLawProfile(0.0088, 26e-6)
Z_P = math.pi * 26e-6 / math.sqrt(2 * 0.0088)
LENGTH = 0.31e-3
GRID = EnvelopeGrid.from_limits(LENGTH, 1064e-9, (1000e-9, 1130e-9), 1e-12)


def _simulation(space=None, medium=None, **settings):
    space = RadialGrid(78e-6, 100) if space is None else space
    medium = SpatialMedium(1.45, profile=FIBRE) if medium is None else medium
    field = np.zeros((space.n_columns, 1, GRID.n_omega), dtype=complex)
    field[0, 0, 0] = 1.0
    chosen = SimulationSettings(
        save_planes=[LENGTH], backend="numpy_ref", boundary_check=None, **settings
    )
    return Simulation.from_free(
        GRID, space, medium, [], field, settings=chosen, noise=None, absorber=False
    )


def _lowered(problem) -> IndexProfile:
    """Return a problem's lowered profile, which these runs all carry."""
    geometry = problem.transform.geometry
    assert geometry is not None
    assert geometry.profile is not None
    return geometry.profile


def _lattice(request) -> PlaneLattice:
    """Return a run request's lattice, which these runs all carry."""
    assert request.lattice is not None
    return request.lattice


def test_profile_lowers_to_its_parameters_and_its_lattice():
    simulation = _simulation()
    problem, request = simulation.translate(), simulation.run_request()
    profile = _lowered(problem)
    assert profile.form == "power_law"
    assert (profile.radius, profile.contrast, profile.exponent) == (26e-6, 0.0088, 2.0)
    assert profile.aperture == pytest.approx(math.sqrt(2 * 0.0088), rel=1e-15)
    # Zero off the active band, so an envelope grid's far bins never touch the law.
    assert np.all(profile.wavenumber[~GRID.active_mask] == 0)
    lattice = _lattice(request)
    assert lattice.z_end == LENGTH
    # The default spacing, z_p / 20, caps the interval and the step.
    assert lattice.longest_interval <= Z_P / 20
    assert request.stepper.dz_max <= lattice.longest_interval
    assert type(simulation.settings.integrator).__name__ == "RungeKutta"


def test_low_storage_takes_the_lattice_as_its_schedule():
    simulation = _simulation(integrator=LowStorageRungeKutta())
    request = simulation.run_request()
    schedule = request.stepper.schedule
    assert schedule is not None
    assert np.array_equal(schedule.edges, _lattice(request).edges())


def test_default_spacing_is_a_twentieth_of_the_self_imaging_period():
    assert default_plane_spacing(FIBRE, RadialGrid(78e-6, 100)) == pytest.approx(
        Z_P / 20, rel=1e-14
    )


def test_local_shape_and_gradient_term_are_the_closed_forms():
    contrast = np.array([0.0, 0.001, 0.0088, 0.01])
    assert_allclose(local_shape(contrast), np.sqrt(1 - 2 * contrast) - 1, rtol=1e-13)
    assert_allclose(gradient_term(contrast, np.ones(4)), 1 / (1 - 2 * contrast))


def test_obliquity_is_the_windowed_factor_and_zero_beyond_the_window():
    simulation = _simulation()
    profile = _lowered(simulation.translate())
    k = np.real(profile.wavenumber[profile.active])
    k_perp = np.linspace(0, 0.9, 400) * k[0]
    factor = obliquity(profile, k_perp**2)[:, profile.active][:, 0]
    exact = k[0] / np.sqrt(k[0] ** 2 - k_perp**2) - 1
    edge = 2 * profile.aperture * k[0]
    inside = k_perp < math.sqrt(0.7) * edge
    # k/K_z - 1 written without cancellation agrees with the plain form to rounding
    # of the plain form's subtraction, about eps k / (k - K_z).
    assert_allclose(factor[inside], exact[inside], rtol=1e-9)
    assert np.all(factor[k_perp >= edge] == 0)


def test_a_constant_phase_plane_is_exactly_a_constant_radially():
    simulation = _simulation()
    problem = simulation.translate()
    shape = ProfileShape(
        lambda x, y: np.ones_like(x),
        lambda x, y: (np.zeros_like(x), np.zeros_like(x)),
        "constant",
    )
    flat = _simulation(
        medium=SpatialMedium(1.45, profile=SeparableProfile((shape,), (0.0088,))),
    ).translate()
    planes = IndexPlanes(flat, 16)
    rng = np.random.default_rng(5)
    state = rng.normal(size=problem.shape) + 1j * rng.normal(size=problem.shape)
    after = planes.apply(state, PlaneKind.MIDDLE, 31e-6)
    profile = _lowered(flat)
    weight, _ = plane_weights(PlaneKind.MIDDLE, 31e-6)
    phase = np.exp(
        -1j * weight * local_shape(np.array([0.0088]))[0] * profile.wavenumber
    )
    phase[~profile.active] = 1
    # F diag(c) F^-1 with F the projection and F^-1 its inverse is c I up to the
    # rounding of the inverse: a few ulp of the 64-point transform's condition.
    assert_allclose(after, state * phase, rtol=0, atol=1e-12 * np.max(np.abs(state)))


# --- refusals (V13) -----------------------------------------------------------------


def _jump():
    return ProfileShape(
        lambda x, y: np.where(np.hypot(x, y) < 26e-6, 0.0, 1.0),
        lambda x, y: (np.zeros_like(x), np.zeros_like(x)),
        "step",
    )


def _ramp():
    """A ramp across a 40 um line, with its true constant gradient: continuous inside,
    a jump where the periodic axis joins its ends."""
    return ProfileShape(
        lambda x, y: np.clip(0.5 + x / 40e-6, 0, 1),
        lambda x, y: (np.full_like(x, 1 / 40e-6), np.zeros_like(x)),
        "ramp",
    )


def _no_y_slope():
    """A parabola whose declared y gradient is not a number."""
    return ProfileShape(
        lambda x, y: np.clip((x / 26e-6) ** 2, 0, 1),
        lambda x, y: (2 * x / 26e-6**2, np.full_like(y, np.nan)),
        "nan-y",
    )


def _azimuthal():
    return ProfileShape(
        lambda x, y: np.clip(((x / 26e-6) ** 2 + 0.5 * (y / 26e-6) ** 2), 0, 1),
        lambda x, y: (2 * x / 26e-6**2, y / 26e-6**2),
        "elliptic",
    )


@pytest.mark.parametrize(
    ("build", "match"),
    [
        (
            # The aperture reaches 1.33e6 rad/m at the band's top; 64 points over
            # 78 um reach 2.57e6, short of twice it, and 67 points 2.69e6.
            lambda: _simulation(space=RadialGrid(78e-6, 64)),
            "does not resolve the guide",
        ),
        (
            lambda: _simulation(space=RadialGrid(25e-6, 100)),
            "lies inside the core",
        ),
        (
            # Centred 40 um off the axis of a grid 60 um either side: 100 um of
            # cladding on the far side, 20 um on the near one, inside the 26 um core.
            lambda: _simulation(
                space=FreeGrid(60e-6, 108, 60e-6, 108),
                medium=SpatialMedium(
                    1.45, profile=PowerLawProfile(0.0088, 26e-6, centre=(40e-6, 0.0))
                ),
            ),
            "nearest edge",
        ),
        (
            lambda: _simulation(
                medium=SpatialMedium(
                    1.45, profile=PowerLawProfile(0.0088, 26e-6, centre=(5e-6, 0.0))
                )
            ),
            "round about its axis",
        ),
        (
            lambda: _simulation(
                medium=SpatialMedium(
                    1.45, profile=SeparableProfile((_azimuthal(),), (0.0088,))
                )
            ),
            "round about its axis",
        ),
        (
            lambda: _simulation(
                medium=SpatialMedium(
                    1.45, profile=SeparableProfile((_jump(),), (0.0088,))
                )
            ),
            "continuous",
        ),
        (
            lambda: _simulation(
                space=LineGrid(40e-6, 72),
                medium=SpatialMedium(
                    1.45, profile=SeparableProfile((_ramp(),), (0.0088,))
                ),
            ),
            "continuous",
        ),
        (
            lambda: _simulation(
                space=FreeGrid(60e-6, 108, 60e-6, 108),
                medium=SpatialMedium(
                    1.45, profile=SeparableProfile((_no_y_slope(),), (0.0088,))
                ),
            ),
            "separable profile must be finite",
        ),
        (
            lambda: _simulation(
                space=LineGrid(80e-6, 144),
                medium=SpatialMedium(
                    1.45, profile=PowerLawProfile(0.0088, 26e-6, centre=(0.0, 26e-6))
                ),
            ),
            "resolves x only",
        ),
        (lambda: _simulation(integrator=Multistep()), "Multistep"),
        (lambda: _simulation(step_planes=2), "step_planes"),
        (lambda: _simulation(index_planes=Z_P / 9), "largest spacing"),
        (
            lambda: _simulation(
                integrator=LowStorageRungeKutta(),
                schedule=FixedSchedule.uniform(0.0, LENGTH, LENGTH / 7),
                dz_max=LENGTH / 7,
            ),
            "does not land on the phase plane",
        ),
    ],
)
def test_translation_refuses_what_a_profile_cannot_carry(build, match):
    with pytest.raises(TranslationError, match=match):
        build().translate()


@pytest.mark.parametrize(
    "build",
    [
        lambda: _simulation(space=RadialGrid(78e-6, 67)),
        lambda: _simulation(space=RadialGrid(27e-6, 100)),
        lambda: _simulation(index_planes=Z_P / 11),
    ],
)
def test_translation_admits_one_step_inside_each_limit(build):
    build().translate()


def test_a_planar_grid_takes_no_profile():
    # from_planar takes no medium, so only a hand-built simulation reaches this.
    from backend_corpus_cases import planar  # noqa: PLC0415

    simulation = planar(
        "numpy_ref",
        None,  # pyright: ignore[reportArgumentType]  # the route's default stepper
    )
    # The attribute is fixed once a simulation is built; this one is built by hand.
    object.__setattr__(simulation, "_medium", SpatialMedium(1.45, profile=FIBRE))
    with pytest.raises(TranslationError, match="planar grid"):
        simulation.translate()


def test_a_line_grid_lowers_the_profile_s_section_without_a_y_gradient():
    """A line grid is a slab: a shape that varies in y is taken at y = 0, flat in y.

    The constant shape below varies only in y, so on the line it is uniform; its
    declared y gradient must not reach the planes' gradient term.
    """
    shape = ProfileShape(
        lambda x, y: 0.5 + 0.25 * np.sin(y / 10e-6),
        lambda x, y: (np.zeros_like(x), 0.25 / 10e-6 * np.cos(y / 10e-6)),
        "varies in y",
    )
    problem = _simulation(
        space=LineGrid(40e-6, 72),
        medium=SpatialMedium(1.45, profile=SeparableProfile((shape,), (0.0088,))),
    ).translate()
    profile = _lowered(problem)
    assert np.all(profile.gradient[1] == 0)
    assert np.all(profile.gradient[0] == 0)


def test_line_and_cartesian_grids_lower_the_profile():
    line = _simulation(space=LineGrid(40e-6, 72)).translate()
    plane = _simulation(space=FreeGrid(40e-6, 72, 40e-6, 72)).translate()
    for problem in (line, plane):
        _lowered(problem)


def test_native_holds_a_profile():
    NativeBackend = pytest.importorskip("solprop_native.backend").NativeBackend  # noqa: N806
    simulation = _simulation()

    backend = NativeBackend(simulation.translate(), simulation.run_request())
    try:
        ledger = backend.memory_ledger()
    finally:
        backend.close()
    # The radial profile's F, F^-1, F diag(u) F^-1 and a taper's scaled inverse, each
    # n_r x n_r (SEP 57 phases 3 and 5).
    n_r = simulation.translate().shape[0]
    assert ledger["index_profile_matrices"] == 4 * n_r * n_r * 8
    assert ledger["index_profile_buffers"] > 0


def test_remainder_bound_is_the_window_edge_factor_and_refuses_a_long_step():
    from solprop.translate.index_profile import (  # noqa: PLC0415
        check_remainder_step,
        remainder_rate_bound,
    )

    profile = _lowered(_simulation().translate())
    k = np.real(profile.wavenumber[profile.active])
    factor = obliquity(profile, np.linspace(0, 0.5, 2000) ** 2 * k[-1] ** 2)
    u = abs(local_shape(np.array([0.0088]))[0])
    # The bound is above every sampled factor times k |u|; it takes the window as one
    # up to the edge, where the factor is largest, so it is above the largest sampled
    # product (inside the roll-off) by under half.
    largest = float(np.max(factor * np.abs(profile.wavenumber))) * u
    bound = remainder_rate_bound(profile)
    assert largest <= bound < 1.5 * largest
    check_remainder_step(profile, 0.99 / bound)
    with pytest.raises(TranslationError, match="stability limit"):
        check_remainder_step(profile, 1.01 / bound)


def _collar_return(waist, shape):
    from solprop.translate.collar_check import _radial_return  # noqa: PLC0415

    # A narrow, strong collar, which returns much of what reaches it.
    space = RadialGrid(52e-6, 135, collar_fraction=0.3)
    rate = 3e4 * (1 - np.asarray(space.window))
    hankel = space.hankel
    forward = (
        hankel.forward_scale * (hankel.j1[:, None] / hankel.j1[None, :]) * hankel.matrix
    )
    launch = (forward @ np.exp(-((np.asarray(space.r) / waist) ** 2))).astype(complex)
    difference, energy = _radial_return(
        space,
        rate,
        launch,
        2 * math.pi * 1.45 / 1064e-9,
        np.linspace(0, 2e-3, 9)[1:],
        4 * space.outer_radius,
        shape,
    )
    return float(np.max(difference)) / energy


def test_the_collar_check_carries_the_guide():
    """V17: the design check propagates the launch through the guide (SEP 57 4.6)."""

    def shape(x, y, z=0.0):
        return local_shape(FIBRE.contrast_shape(x, y, z))

    from solprop.translate.collar_check import BUDGET  # noqa: PLC0415

    # A 10 um beam is held by the guide and never reaches the collar: the check passes
    # it (measured 5.7e-9). Without the guide it diffracts into the collar over 2 mm
    # (its Rayleigh length is 0.43 mm), and the same design is refused (8.2e-4).
    assert _collar_return(10e-6, shape) < BUDGET < _collar_return(10e-6, None)
    # A 1 um beam spreads at 0.23 rad, beyond the guide's aperture of 0.13: the light
    # the guide does not hold reaches the collar, and the design is refused (4e-2).
    assert _collar_return(1e-6, shape) > 100 * BUDGET


def test_input_noise_is_the_same_draw_with_a_profile():
    """V17: the shot noise is the reference medium's, bin for bin."""
    from solprop.noise import NoiseModel  # noqa: PLC0415

    del NoiseModel
    draws = []
    for medium in (SpatialMedium(1.45), SpatialMedium(1.45, profile=FIBRE)):
        field = np.zeros((100, 1, GRID.n_omega), dtype=complex)
        field[0, 0, 0] = 1.0
        settings = SimulationSettings(
            save_planes=[LENGTH], backend="numpy_ref", boundary_check=None
        )
        simulation = Simulation.from_free(
            GRID,
            RadialGrid(78e-6, 100),
            medium,
            [],
            field,
            settings=settings,
            noise="input",
            seed=7,
            absorber=False,
        )
        draws.append(simulation.translate().initial.noise0)
    assert draws[0] is not None
    np.testing.assert_array_equal(draws[0], draws[1])


def test_a_profile_that_turns_on_from_zero_lays_out_a_modest_lattice():
    """A contrast from zero changes against a tenth of its largest, not against itself.

    The relative rate ``|d ln Delta / dz|`` is singular where the contrast vanishes:
    measured so, the turn-on below laid out 750 584 units over its millimetre. Against
    the floor it takes the order of the half-contrast taper's units, which the floor
    leaves as they were.
    """
    space, ends = RadialGrid(78e-6, 64), np.array([1e-3])

    def units(start):
        profile = PowerLawProfile(Linear(start, 0.0088, 1e-3), 26e-6)
        lattice = profile_lattice(
            profile, space, z_start=0.0, save_planes=ends, spacing=None
        )
        return int(np.sum(lattice.units))

    assert units(0.0044) == 18
    assert 18 < units(0.0) < 200


def test_the_collar_check_marches_along_a_taper():
    """The radial march of a taper's check agrees with the exponential of a fibre's.

    A profile that does not vary, marched (the taper's path) and exponentiated (the
    fibre's): the Strang march's error at the check's 64 planes is far below what it
    compares.
    """
    from solprop.translate.collar_check import _radial_march  # noqa: PLC0415

    def shape(x, y, z=0.0):
        return local_shape(FIBRE.contrast_shape(x, y, z))

    space = RadialGrid(52e-6, 135, collar_fraction=0.3)
    rate = 3e4 * (1 - np.asarray(space.window))
    hankel = space.hankel
    forward = (
        hankel.forward_scale * (hankel.j1[:, None] / hankel.j1[None, :]) * hankel.matrix
    )
    launch = (forward @ np.exp(-((np.asarray(space.r) / 1e-6) ** 2))).astype(complex)
    planes = np.linspace(0, 2e-3, 65)[1:]
    k = 2 * math.pi * 1.45 / 1064e-9
    marched, energy = _radial_march(
        space, rate, launch, k, planes, 4 * space.outer_radius, shape
    )
    exact = _collar_return(1e-6, shape)
    assert float(np.max(marched)) / energy == pytest.approx(exact, rel=0.1)
