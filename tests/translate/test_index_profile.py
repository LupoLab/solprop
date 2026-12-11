# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Lowering a transverse index profile, its lattice and its refusals (SEP 57, V13)."""

import dataclasses
import logging
import math

import numpy as np
import pytest
from numpy.testing import assert_allclose

from solprop.backends.numpy_ref.backend import NumpyRefBackend
from solprop.backends.numpy_ref.planes import IndexPlanes, plane_weights
from solprop.driver import SimulationSettings
from solprop.driver.simulation import Simulation
from solprop.exceptions import BackendError, DriverError, TranslationError
from solprop.grid import EnvelopeGrid, FreeGrid, LineGrid, RadialGrid
from solprop.nonlinear.responses import KerrResponse
from solprop.profiles import Linear
from solprop.spatial import SpatialMedium
from solprop.stepper import FixedSchedule, LowStorageRungeKutta, Multistep
from solprop.stepper.lattice import PlaneKind, PlaneLattice
from solprop.translate.index_profile import (
    IndexProfile,
    ProfilePath,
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


def _collar_return(waist, shape, planes=8):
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
        np.linspace(0, 2e-3, planes + 1)[1:],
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


def test_the_collar_check_marches_a_taper():
    """A taper's guide changes along the check's Strang march (SEP 57 4.7), whose
    step the check bounds at a fortieth of the shortest ray period."""
    from solprop.translate.collar_check import (  # noqa: PLC0415
        _TAPER_STEPS,
        BUDGET,
        _periodic_return,
        _shape_of,
        _taper_step,
    )

    taper = PowerLawProfile(0.0088, Linear(26e-6, 20e-6, 2e-3))
    shape = _shape_of(taper)
    assert getattr(shape, "varies", False)
    planes = math.ceil(2e-3 / (taper.shortest_ray_period / _TAPER_STEPS))
    # The narrowing guide still holds a 10 um beam away from the collar: measured
    # 2.5e-8 radially at this step, converging to 2.2e-8; at eight planes over the
    # 2 mm the march's own error reads as 8.8e-5 returned.
    assert _collar_return(10e-6, shape, planes) < BUDGET < _collar_return(10e-6, shape)
    assert _taper_step(taper) == taper.shortest_ray_period / _TAPER_STEPS
    assert _taper_step(FIBRE) == math.inf
    space = LineGrid(80e-6, 160, collar_fraction=0.3)
    x = np.asarray(space.x)
    launch = np.fft.fft(np.exp(-(x**2) / 10e-6**2)).astype(complex)
    difference, energy = _periodic_return(
        (x,),
        (80e-6,),
        3e4 * (1 - np.asarray(space.window)),
        launch,
        2 * math.pi * 1.45 / 1064e-9,
        np.linspace(0, 2e-3, planes + 1)[1:],
        2e-3 / planes,
        (4 * 80e-6 * 1.3,),
        shape,
    )
    assert float(np.max(difference)) / energy < BUDGET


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


def _gaussian():
    """A smooth well, nearly flat at a 60 um grid's edges, so its periodic join is
    continuous."""

    def value(x, y):
        return 1 - np.exp(-(x**2 + y**2) / 20e-6**2)

    def gradient(x, y):
        common = 2 * np.exp(-(x**2 + y**2) / 20e-6**2) / 20e-6**2
        return common * x, common * y

    return ProfileShape(value, gradient, "gaussian")


def _constant(level):
    return ProfileShape(
        lambda x, y: np.full_like(x, level),
        lambda x, y: (np.zeros_like(x), np.zeros_like(x)),
        f"constant {level}",
    )


def test_a_separable_profile_lowers_on_a_cartesian_grid():
    problem = _simulation(
        space=FreeGrid(60e-6, 108, 60e-6, 108),
        medium=SpatialMedium(1.45, profile=SeparableProfile((_gaussian(),), (0.0088,))),
    ).translate()
    lowered = _lowered(problem)
    assert lowered.form == "separable"
    assert lowered.shape.shape == (108 * 108,)
    assert lowered.gradient.shape == (2, 108 * 108)


def test_a_separable_profile_that_is_zero_on_the_grid_lowers_to_none():
    problem = _simulation(
        medium=SpatialMedium(
            1.45, profile=SeparableProfile((_constant(0.0),), (0.0088,))
        )
    ).translate()
    geometry = problem.transform.geometry
    assert geometry is not None
    assert geometry.profile is None


def test_a_separable_profile_beyond_the_contrast_is_refused():
    with pytest.raises(TranslationError, match="must lie in"):
        _simulation(
            medium=SpatialMedium(
                1.45, profile=SeparableProfile((_constant(2.0),), (0.0088,))
            )
        ).translate()


def test_an_index_profile_s_form_and_its_arrays_must_agree():
    lowered = _lowered(_simulation().translate())
    with pytest.raises(TranslationError, match="as parameters"):
        dataclasses.replace(lowered, shape=np.ones(3), gradient=np.ones((2, 3)))
    with pytest.raises(TranslationError, match="its gradient"):
        dataclasses.replace(
            lowered, form="separable", shape=np.ones(3), gradient=np.ones((3, 3))
        )
    with pytest.raises(TranslationError, match="finite vector"):
        dataclasses.replace(lowered, wavenumber=lowered.wavenumber * np.nan)
    with pytest.raises(TranslationError, match="aperture must be positive"):
        dataclasses.replace(lowered, aperture=0.0)
    # With no active wavenumber the remainder vanishes and caps no step.
    from solprop.translate.index_profile import remainder_step  # noqa: PLC0415

    silent = dataclasses.replace(lowered, wavenumber=np.zeros_like(lowered.wavenumber))
    assert remainder_step(silent) == math.inf


def test_a_profile_path_takes_one_positive_number_a_plane():
    with pytest.raises(TranslationError, match="one number a plane"):
        ProfilePath(
            np.array([1e-5, -1e-5]),
            np.array([0.005, 0.005]),
            np.array([1e-5]),
            np.array([0.005]),
            0.0,
        )


def test_the_reference_s_guards_refuse_a_run_without_a_profile_or_with_adams():
    bare = _simulation(medium=SpatialMedium(1.45))
    problem, request = bare.translate(), bare.run_request()
    with pytest.raises(BackendError, match="no transverse index profile"):
        IndexPlanes(problem, 16)
    backend = NumpyRefBackend(problem, request)
    with pytest.raises(BackendError, match="no transverse index profile"):
        backend._workspace.phase_plane(PlaneKind.OPEN, 1e-5)
    guided = _simulation()
    backend = NumpyRefBackend(guided.translate(), guided.run_request())
    with pytest.raises(BackendError, match="Adams history"):
        backend._use_adams(Multistep())


@pytest.mark.parametrize("spacing", [-1e-5, 0.0, math.nan, math.inf])
def test_settings_refuse_a_spacing_that_is_not_finite_and_positive(spacing):
    with pytest.raises(DriverError, match="index_planes"):
        SimulationSettings(index_planes=spacing)


def test_settings_carried_from_the_grid_without_a_profile_take_the_guide_row():
    bare = _simulation(medium=SpatialMedium(1.45))
    space = RadialGrid(78e-6, 100)
    field = np.zeros((space.n_columns, 1, GRID.n_omega), dtype=complex)
    field[0, 0, 0] = 1.0
    guided = Simulation.from_free(
        GRID,
        space,
        SpatialMedium(1.45, profile=FIBRE),
        [],
        field,
        settings=bare.settings,
        noise=None,
        absorber=False,
    )
    assert bare.settings._route == "radial"
    assert guided.settings._route == "radial guide"


def test_a_slab_geometry_takes_no_profile():
    from capability_routes import planar  # noqa: PLC0415

    slab = planar(None).translate().transform.geometry
    assert slab is not None
    assert slab.kind == "slab"
    lowered = _lowered(_simulation().translate())
    with pytest.raises(TranslationError, match="radial and Cartesian kinds"):
        dataclasses.replace(slab, profile=lowered)


def test_a_step_cap_below_the_lattice_subdivides_the_low_storage_schedule():
    """Every plane stays an edge of the replay, and no step exceeds the cap."""
    simulation = _simulation(integrator=LowStorageRungeKutta(), dz_max=10e-6)
    request = simulation.run_request()
    lattice = _lattice(request)
    assert lattice.longest_interval > 10e-6
    schedule = request.stepper.schedule
    assert schedule is not None
    assert schedule.max_step <= 10e-6 * (1 + 1e-12)
    assert set(lattice.edges()) <= set(schedule.edges)
    simulation.translate()


def test_a_constant_offset_caps_the_step_at_the_remainder_s_limit():
    """A profile with no ray period lays out one unit an interval; the step is
    capped where the remainder stays stable, so an adaptive run is admitted."""
    from solprop.translate.index_profile import remainder_step  # noqa: PLC0415

    grid = EnvelopeGrid.from_limits(1e-3, 1064e-9, (1000e-9, 1130e-9), 1e-12)
    space = RadialGrid(78e-6, 100)
    field = np.zeros((space.n_columns, 1, grid.n_omega), dtype=complex)
    field[0, 0, 0] = 1.0
    simulation = Simulation.from_free(
        grid,
        space,
        SpatialMedium(1.45, profile=SeparableProfile((_constant(1.0),), (0.0088,))),
        [],
        field,
        settings=SimulationSettings(
            save_planes=[1e-3], backend="numpy_ref", boundary_check=None
        ),
        noise=None,
        absorber=False,
    )
    problem, request = simulation.translate(), simulation.run_request()
    assert _lattice(request).longest_interval == pytest.approx(5e-4)
    assert request.stepper.dz_max <= remainder_step(_lowered(problem))


def test_the_modified_noise_model_is_refused_beside_a_profile():
    field = np.zeros((100, 1, GRID.n_omega), dtype=complex)
    field[0, 0, 0] = 1.0
    simulation = Simulation.from_free(
        GRID,
        RadialGrid(78e-6, 100),
        SpatialMedium(1.45, profile=FIBRE),
        [],
        field,
        settings=SimulationSettings(
            save_planes=[LENGTH], backend="numpy_ref", boundary_check=None
        ),
        noise="modified",
        seed=7,
        absorber=False,
    )
    with pytest.raises(TranslationError, match="'modified' noise model"):
        simulation.translate()


LATTICE_STEP_WARNING = "as its step"


def _kerr_simulation(**settings):
    """The fibre's run with a Kerr response, which the step's error needs."""
    space = RadialGrid(78e-6, 100)
    field = np.zeros((space.n_columns, 1, GRID.n_omega), dtype=complex)
    field[0, 0, 0] = 1.0
    chosen = SimulationSettings(
        save_planes=[LENGTH], backend="numpy_ref", boundary_check=None, **settings
    )
    return Simulation.from_free(
        GRID,
        space,
        SpatialMedium(1.45, profile=FIBRE),
        [KerrResponse(2.0e-22, thg=False)],
        field,
        settings=chosen,
        noise=None,
        absorber=False,
    )


def test_a_low_storage_march_at_one_step_an_interval_is_warned_of_its_step(caplog):
    # The lattice's interval is the guide's, not a step calibrated for the field, and
    # the march has no error estimate: the translation says so, once, naming the
    # interval and the half-interval cap that checks it.
    caplog.set_level(logging.WARNING)
    request = _kerr_simulation(integrator=LowStorageRungeKutta()).run_request()
    interval = _lattice(request).longest_interval
    warned = [one.getMessage() for one in caplog.records]
    warned = [one for one in warned if LATTICE_STEP_WARNING in one]
    assert len(warned) == 1
    assert f"{interval:.4g} m" in warned[0]
    assert f"dz_max={0.5 * interval:.4g}" in warned[0]


@pytest.mark.parametrize(
    "build",
    [
        # Two steps an interval: the user has chosen the step.
        lambda: _kerr_simulation(integrator=LowStorageRungeKutta(), dz_max=10e-6),
        # No response: the error is the nonlinear term's, and a linear run has none.
        lambda: _simulation(integrator=LowStorageRungeKutta()),
        # The adaptive march controls its error.
        _kerr_simulation,
    ],
    ids=["subdivided", "linear", "adaptive"],
)
def test_the_lattice_step_warning_is_for_an_unchosen_nonlinear_step(build, caplog):
    caplog.set_level(logging.WARNING)
    build().run_request()
    assert not [
        one for one in caplog.records if LATTICE_STEP_WARNING in one.getMessage()
    ]
