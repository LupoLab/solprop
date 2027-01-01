# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Simulation.from_crystal: the crystal route's entry point (SEP 8 section 5).

Each kind runs and keeps its energy; the driver's translation is the assembly's own;
every refusal is made by name before any table is built; the frame defaults to the
launch's branch; the launch, its budget and the boundaries key the record; the run and
its record share one warning level; the degeneracy cone's refusal names the cone and
its remedies; and every public method of a crystal simulation works or refuses by name.

The resolved beams lie on a 64-sample line (no Gaussian fits the 16-sample line's
window and product box at the rounding budget) and, in the medium tier, on a 40 x 40
Cartesian grid. Every grid built here has its degeneracy cone and the optic axis's
clearance computed (``_assert_clear``). The tolerances, budgets and warning levels are
test values: SEP 8 Appendix E sets none.
"""

import dataclasses
import gc
import math
import os
import pickle
import subprocess
import sys
import textwrap
import tracemalloc
import types
import warnings
import weakref
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from typing import Literal, cast

import jaxtyping
import numpy as np
import pytest
from optmat.solid.models.registry import default_model

from backends.crystal_cases import (
    GRID,
    KERR_TEST_THRESHOLDS,
    LENGTH,
    MEDIUM,
    ORIENTATION,
    TEST_THRESHOLDS,
    WAVELENGTH,
    kerr_bins,
)
from bounds import gamma
from builders import biaxial_medium, uniaxial_medium
from driver.test_resume import CrashError, Interrupt
from runtime_types import unchecked
from solprop import fourier
from solprop.backends.node_chunk import (
    crystal_node_bytes,
    crystal_planned_chunk,
    plan_node_chunk,
)
from solprop.boundaries import SpatialAbsorber, absorber, no_absorber
from solprop.constants import EPS0, C
from solprop.crystal import (
    CrystalFrame,
    CrystalLaunch,
    CrystalOrientation,
    CrystalThresholds,
    Face,
    construction_memory,
    frame_group_delay,
)
from solprop.driver import Simulation, SimulationSettings
from solprop.driver._scan_model import ScanPoint
from solprop.driver.defaults import default_step
from solprop.driver.executors import pool
from solprop.driver.routes import crystal as crystal_route
from solprop.driver.routes import crystal_memory as memory_route
from solprop.driver.routes.crystal import (
    CrystalSpec,
    cone_report,
    crystal_kind_name,
    crystal_translation,
    cutoff_fraction_for_angle,
    describe,
    launch_text,
)
from solprop.driver.scan import Scan, run_scan
from solprop.driver.settings import keyword_settings
from solprop.driver.summary import run_summary
from solprop.exceptions import (
    BackendError,
    BoundaryWarning,
    CrystalError,
    DriverError,
    ExecutorError,
    OutputError,
    PlaneNormalRequiredError,
    PulseError,
)
from solprop.grid import (
    EnvelopeGrid,
    FieldGrid,
    FreeGrid,
    LineGrid,
    PlaneWaveGrid,
    RadialGrid,
)
from solprop.modes.slab import PlanarGrid
from solprop.output import MemoryOutput, open_file
from solprop.physdata import _optmat
from solprop.physdata.glasses import OptmatGlass
from solprop.physdata.mixtures import Mixture
from solprop.processing import crystal as processing_crystal
from solprop.processing import scans
from solprop.pulses import GaussianPulse, SpatialPulse, rounding_share
from solprop.recipe.registry import REGISTRY
from solprop.spatial import SpatialMedium
from solprop.stats import StatsSpec, default_spec
from solprop.stats.catalogue import CATALOGUE, CRYSTAL_STATISTICS
from solprop.stepper import PIController, band_weights
from solprop.stepper.low_storage import LowStorageRungeKutta
from solprop.stepper.multistep import Multistep
from solprop.stepper.runge_kutta import RungeKutta
from solprop.stepper.schedule import FixedSchedule
from solprop.translate.crystal import BranchTables, branch_tiles, degeneracy_cone
from solprop.translate.crystal_assembly import assemble_crystal
from solprop.translate.crystal_face import equal_flux_energy
from solprop.translate.masks import build_masks
from solprop.translate.problem import _walk_arrays
from solprop.translate.routes import crystal_tables_of, route_name

LINE = LineGrid(300e-6, 64)
"""A 600 um line of 64 samples: spacing 9.4 um."""

CARTESIAN = FreeGrid(300e-6, 40, 300e-6, 40)
"""A 600 um square of 40 x 40 samples: spacing 15 um."""

WAIST = 60e-6
"""The beams' 1/e^2 intensity radius, m."""

ENERGY = {"plane_wave": 1.0, "line": 1e-3, "cartesian": 1e-7}
"""The requested energy of each kind: J/m^2, J/m and J (test values)."""

STEPS = 8
"""The fixed schedule's uniform steps over LENGTH."""

BUDGET = 1e-6
"""The launch budget (a test value), stated where a test reads it back."""

NO_TENSOR = uniaxial_medium(1.66, 1.55)
"""MEDIUM's indices with no tensor: a linear run, whose energy only rounding moves."""


def _assert_clear(space) -> None:
    """The optic axis, 0.4 rad from z, clears the grid's cone by the margin."""
    omega = GRID.omega[build_masks(GRID).active_mask]
    cone = degeneracy_cone(
        MEDIUM,
        ORIENTATION,
        space,
        omega_bins=omega,
        thresholds=TEST_THRESHOLDS,
    )
    assert 0.4 - cone - TEST_THRESHOLDS.angular_margin > 0.0


def _settings(**overrides) -> SimulationSettings:
    # Test values: a stated tolerance, recorded under the fixed schedule.
    fields = {
        "backend": "numpy_ref",
        "controller": PIController(rtol=1e-6, atol=0.0),
        "n_save": 2,
        "schedule": FixedSchedule.uniform(0.0, LENGTH, LENGTH / STEPS),
        "dz_init": LENGTH / STEPS,
        "dz_max": LENGTH / STEPS,
    }
    fields.update(overrides)
    return SimulationSettings(**fields)


def _space(kind: str):
    return {"plane_wave": PlaneWaveGrid(), "line": LINE, "cartesian": CARTESIAN}[kind]


def _beam(kind: str, *, energy: float | None = None, t0: float = 0.0, **beam):
    pulse = GaussianPulse(
        wavelength=WAVELENGTH,
        fwhm=30e-15,
        energy=ENERGY[kind] if energy is None else energy,
        t0=t0,
    )
    return pulse if kind == "plane_wave" else SpatialPulse(pulse, WAIST, **beam)


def _simulation(kind: str = "plane_wave", launch=None, **keywords) -> Simulation:
    space = _space(kind)
    if kind != "plane_wave":
        _assert_clear(space)
    arguments = {
        "thresholds": TEST_THRESHOLDS,
        "settings": _settings(),
        "mask_warning": 1e-3,  # a test value
        "launch_budget": BUDGET,
    }
    arguments.update(keywords)
    medium = arguments.pop("medium", MEDIUM)
    return Simulation.from_crystal(
        GRID,
        space,
        medium,
        ORIENTATION,
        CrystalLaunch.ordinary(_beam(kind)) if launch is None else launch,
        **arguments,
    )


AIR = SpatialMedium(material=1.0 + 0j)
"""A dispersionless outside medium of index 1."""

_REFLECTIONLESS = Face(AIR, "reflectionless")
_FRESNEL = Face(AIR, "fresnel")


def _entered(entrance: Face | None = _REFLECTIONLESS, **aim) -> Simulation:
    """A line run of one beam from outside, by default s at normal incidence."""
    stated = {"angle": (0.0, 0.0), "polarisation": "s"} | aim
    return _simulation(
        "line",
        CrystalLaunch.external(_beam("line"), **stated),
        frame=CrystalFrame.branch("ordinary", wavelength=WAVELENGTH),
        entrance=entrance,
    )


MIXTURE = Mixture.fill({"He": 1.0}, 1.0)
"""A fill to offer with_mixture, which a crystal run refuses before reading it."""


def _launched_energy(simulation: Simulation) -> float:
    """``(eps0 c / 2) sum w_c w_b |a|^2`` of the launch, by fsum."""
    assert simulation.crystal is not None
    state = simulation.crystal.launch_state.state
    weights = np.asarray(simulation.crystal.space.spectral_weights)[:, None, None]
    temporal = fourier.energy_weights(GRID.n_omega, GRID.dt, kind="field")
    return 0.5 * EPS0 * C * math.fsum((weights * temporal * np.abs(state) ** 2).ravel())


@pytest.fixture
def as_production():
    """Call past the test session's annotation checks, as production calls.

    The annotations name the grids, media and launches the constructor takes, so
    under the runtime checks a wrong one stops at the signature; the refusal under
    test is the one production meets.
    """
    disabled = jaxtyping.config.jaxtyping_disable
    jaxtyping.config.update("jaxtyping_disable", True)
    try:
        yield
    finally:
        jaxtyping.config.update("jaxtyping_disable", disabled)


@pytest.fixture
def no_tables(monkeypatch):
    """Fail if the launch is realised: a refusal must come before any table."""

    def realised(*_args, **_kwargs):
        raise AssertionError("a table was built before the refusal")

    monkeypatch.setattr("solprop.driver.routes.crystal.crystal_launch_state", realised)


@pytest.mark.parametrize(
    "kind", ["plane_wave", "line", pytest.param("cartesian", marks=pytest.mark.medium)]
)
def test_from_crystal_runs_each_kind(kind):
    # Medium tier for the Cartesian case: 4.4 s when written. With no tensor and the
    # absorbers off, the run multiplies each sample by exp(D h), |.| = 1 on the mask:
    # only rounding moves the energy statistic. Its first plane is the launch's own
    # sum in another order (gamma of the samples); its last, after STEPS steps of
    # six stages, is that to gamma of the samples times the stages (measured 4.4e-16
    # at most when written).
    simulation = _simulation(
        kind, medium=NO_TENSOR, absorber=False, spatial_absorber=False
    )
    assert crystal_kind_name(_space(kind)) == simulation._kind()
    output = simulation.run()
    energy = np.asarray(output["stats/energy"])
    launched = _launched_energy(simulation)
    samples = _space(kind).n_columns * GRID.n_omega
    assert abs(energy[0] - launched) <= gamma(samples) * launched
    assert abs(energy[-1] - launched) <= gamma(6 * STEPS * samples) * launched
    # The request, the pulse's stated energy, whatever share the launch zeroed (the
    # pulse's 1.9e-9 outside the band on every kind, and the beam's tail beyond the
    # box on a line or Cartesian grid): each member is rescaled to it.
    assert abs(launched - ENERGY[kind]) <= gamma(samples) * launched


@pytest.mark.medium
def test_from_crystal_conserves_energy_with_the_tensor():
    # V-E5 at the interface, on the plane wave with the tensor (d22, d12 = d26): the
    # drift is the stepper's error, falling about 2^6.5 from 8 to 16 steps when
    # written (1.6e-3 and 1.7e-5 at 1e4 J/m^2, 1.7 % converted). A conservation
    # defect would leave a floor: drift(16) <= drift(8) / 2^4 catches one, the
    # two-level check the backend's V-E5 test makes (its bound is inline there).
    drifts = []
    for steps in (8, 16):
        settings = _settings(
            schedule=FixedSchedule.uniform(0.0, LENGTH, LENGTH / steps),
            dz_init=LENGTH / steps,
            dz_max=LENGTH / steps,
        )
        launch = CrystalLaunch.ordinary(_beam("plane_wave", energy=1e4))
        simulation = _simulation(
            launch=launch, settings=settings, absorber=False, spatial_absorber=False
        )
        output = simulation.run()
        energy = np.asarray(output["stats/energy"])
        branch = np.asarray(output["stats/branch_energy"])
        assert branch[-1, 1] > 1e-3 * energy[0]  # the tensor converts
        drifts.append(abs(energy[-1] / energy[0] - 1.0))
    assert drifts[1] <= drifts[0] / 2**4


@pytest.mark.parametrize("kind", ["plane_wave", "line"])
def test_from_crystal_translation_equals_assemble_crystal(kind):
    # The driver maps its settings onto assemble_crystal: the same inputs straight
    # into it give the same problem, to the bit.
    simulation = _simulation(kind, frame=CrystalFrame.branch("slow", wavelength=8e-7))
    problem = simulation.translate()
    spec = simulation.crystal
    assert spec is not None
    settings = simulation.settings
    direct, _ = assemble_crystal(
        GRID,
        _space(kind),
        MEDIUM,
        ORIENTATION,
        spec.launch_state.state,
        frame=CrystalFrame.branch("slow", wavelength=8e-7),
        thresholds=TEST_THRESHOLDS,
        controller=PIController(rtol=1e-6, atol=0.0),
        save_planes=np.asarray(settings.save_planes),
        dz_max=LENGTH / STEPS,
        dz_init=LENGTH / STEPS,
        dz_min=settings.dz_min,
        schedule=settings.schedule,
        absorber=settings.absorber,
        absorber_scheme=settings.absorber_scheme or "nonlinear",
        spatial_absorber=spec.spatial_absorber,
        stats_spec=settings.stats,
    )
    assert np.array_equal(problem.initial.field0, direct.initial.field0)
    assert np.array_equal(
        np.asarray(problem.linear.phi_constant), np.asarray(direct.linear.phi_constant)
    )
    ours, theirs = crystal_tables_of(problem.route), crystal_tables_of(direct.route)
    assert ours is not None and theirs is not None
    assert np.array_equal(ours.field_map, theirs.field_map)
    assert np.array_equal(ours.admitted, theirs.admitted)
    assert ours.beta1 == theirs.beta1
    # The driver's translation function, called again, gives the cached problem.
    again, _ = crystal_translation(spec, GRID, spec.launch_state.state, settings)
    assert np.array_equal(again.initial.field0, problem.initial.field0)
    assert np.array_equal(
        np.asarray(again.linear.phi_constant), np.asarray(problem.linear.phi_constant)
    )


def _free_settings() -> SimulationSettings:
    grid = FieldGrid.from_limits(1e-3, 800e-9, (600e-9, 1.2e-6), 150e-15)
    pulse = SpatialPulse(
        GaussianPulse(wavelength=800e-9, fwhm=30e-15, energy=3e-9), 80e-6
    )
    free = Simulation.from_free(
        grid,
        RadialGrid(500e-6, 32),
        SpatialMedium(material=1.0 + 0j),
        [],
        pulse,
        settings=SimulationSettings(
            controller=PIController(rtol=1e-6, atol=0.0), backend="numpy_ref"
        ),
    )
    return free.settings


def _capillary_settings() -> SimulationSettings:
    capillary = Simulation.from_capillary(
        125e-6,
        0.1,
        "He",
        (0.8, 0.1),
        wavelength=800e-9,
        wavelength_limits=(150e-9, 2e-6),
        trange=200e-15,
        fwhm=10e-15,
        energy=100e-6,
        n_save=3,
    )
    return capillary.settings


def _trap() -> SimulationSettings:
    """Settings carrying a route's defaulted tolerance under the crystal's row."""
    settings = keyword_settings(
        "free", 1e-3, rtol=None, atol=0.0, dz_max=None, dz_init=None
    )
    return dataclasses.replace(settings, _route="crystal")


@pytest.mark.usefixtures("no_tables")
@pytest.mark.parametrize(
    ("settings", "match"),
    [
        (lambda: _settings(controller=None), "no qualified tolerance yet"),
        (_trap, "a route's default tolerance"),
        (_free_settings, "resolved for the radial route"),
        (_capillary_settings, "resolved for the .* route"),
        (
            lambda: _settings(integrator=Multistep(order=4)),
            "multistep integrator",
        ),
        # V-E4 (SEP 8 section 6.7): the polarisation taper is refused.
        (lambda: _settings(polarisation_taper=True), "polarisation_taper = True"),
        (lambda: _settings(shock=False), "settings.shock = False"),
        (lambda: _settings(step_planes=2), "settings.step_planes = 2"),
        (lambda: _settings(auto_init=True), "settings.auto_init = True"),
        # The free-space aperture and the index planes of SEP 57 have no crystal use.
        (
            lambda: _settings(nonlinear_aperture=0.5),
            "settings.nonlinear_aperture = 0.5",
        ),
        (lambda: _settings(index_planes=1e-4), "settings.index_planes = 0.0001"),
    ],
    ids=[
        "no-controller",
        "defaulted-controller",
        "free-settings",
        "capillary-settings",
        "multistep",
        "polarisation-taper",
        "shock",
        "step-planes",
        "auto-init",
        "nonlinear-aperture",
        "index-planes",
    ],
)
def test_from_crystal_refuses_settings(settings, match):
    with pytest.raises(DriverError, match=match):
        _simulation(settings=settings())


NUMPY_REF_REMEDY = "SimulationSettings(backend='numpy_ref')"
"""The remedy every refusal of the native backend ends with."""


@pytest.fixture
def auto_is_native(monkeypatch):
    """Resolve "auto" to the native backend, as where it is installed.

    Forced, so that the case runs where native is not installed, and so that the
    installed package is never probed.
    """
    monkeypatch.setattr(
        "solprop.driver.settings.resolve_name",
        lambda name="auto": "native" if name == "auto" else name,
    )


ROUTE_STATISTICS = tuple(name for name in CATALOGUE if name in CRYSTAL_STATISTICS)
"""Every statistic of the crystal route, in the catalogue's order: all run on native."""


def _native_stats(*names: str) -> StatsSpec:
    # The window spans the active band and the region every stored q (test values):
    # energy_window and region_spectrum need one of each.
    omega = np.asarray(GRID.omega)[GRID.active_mask]
    return StatsSpec(
        names=names or ROUTE_STATISTICS,
        energy_windows=np.array([[float(omega.min()), float(omega.max()) + 1.0]]),
        spectral_regions=np.array([[-1e9, 1e9, -1e9, 1e9]]),
    )


def _native(**overrides) -> SimulationSettings:
    """Settings that name the native backend and every statistic of the route."""
    return _settings(**{"backend": "native", "stats": _native_stats(), **overrides})


NATIVE_MARCHES = "integrator=RungeKutta() or LowStorageRungeKutta()"
"""The marches native runs on the route, as its refusals name them."""

NATIVE_CONTROLLERS = "a controller with or without weights"
"""The controllers native runs on the route, as its refusals name them."""

NATIVE_RUNS = (
    f"The native backend runs a FieldGrid with {NATIVE_MARCHES} under "
    f"{NATIVE_CONTROLLERS}, and every statistic of the route; for this run, give "
    f"{NUMPY_REF_REMEDY}"
)
"""How every refusal of a backend named native ends."""


def _assert_native_refusal(refused: pytest.ExceptionInfo[DriverError], *held: str):
    text = str(refused.value)
    assert refused.value.parameter == "backend"
    for one in held:
        assert one in text, (one, text)
    assert text.endswith(NATIVE_RUNS), text
    assert "Phase" not in text


def test_native_takes_the_default_statistics():
    # The default run is built on native, with a warning level and without.
    for level in (1e-3, None):
        simulation = _simulation(
            settings=_settings(backend="native"), mask_warning=level
        )
        assert simulation.settings.backend == "native"
        assert simulation.settings.stats is not None
        assert simulation.settings.stats.names == default_spec("crystal").names


@pytest.mark.usefixtures("auto_is_native")
@pytest.mark.parametrize("backend", ["native", "auto"])
def test_a_run_naming_every_statistic_of_the_route_is_refused_none(backend):
    # On a line, where every statistic of the route is admitted: named or reached by
    # "auto", native takes them all.
    settings = _native(
        backend=backend, stats=_native_stats(*sorted(CRYSTAL_STATISTICS))
    )
    simulation = _simulation("line", settings=settings, mask_warning=None)
    assert simulation.settings.backend == "native"
    assert simulation.settings.stats is not None
    assert set(simulation.settings.stats.names) == CRYSTAL_STATISTICS


@pytest.mark.usefixtures("no_tables")
def test_native_refuses_an_envelope_grid():
    grid = EnvelopeGrid.from_limits(LENGTH, WAVELENGTH, (5e-7, 2e-6), 1e-13, thg=True)
    with pytest.raises(DriverError) as refused:
        Simulation.from_crystal(
            grid,
            PlaneWaveGrid(),
            MEDIUM,
            ORIENTATION,
            CrystalLaunch.ordinary(_beam("plane_wave")),
            thresholds=TEST_THRESHOLDS,
            settings=_native(),
            mask_warning=None,
        )
    _assert_native_refusal(refused, "on an EnvelopeGrid")


def test_native_takes_a_weighted_controller():
    controller = PIController(rtol=1e-6, atol=0.0, weights=np.ones(GRID.omega.size))
    simulation = _simulation(settings=_native(controller=controller), mask_warning=None)
    assert simulation.settings.backend == "native"


@pytest.mark.usefixtures("no_tables")
@pytest.mark.parametrize(
    ("setting", "match"),
    [
        ({"interpolate_planes": True}, "settings.interpolate_planes = True"),
        ({"step_planes": 2}, "settings.step_planes = 2"),
    ],
    ids=["dense-output", "step-lattice"],
)
def test_native_leaves_dense_output_and_the_lattice_to_the_route_s_refusals(
    setting, match
):
    # The route takes neither on any backend, so the native check has no case for
    # them: past it, the route's own refusal names the setting.
    with pytest.raises(DriverError, match=match) as refused:
        _simulation(settings=_native(**setting), mask_warning=None)
    assert refused.value.parameter != "backend"


def test_native_leaves_another_route_s_settings_to_the_route_s_refusal():
    # Settings resolved for another route are refused whole, by the route, whatever
    # the backend; the native check reads only settings the route takes.
    settings = dataclasses.replace(_free_settings(), backend="native")
    with pytest.raises(DriverError, match="resolved for the radial route"):
        _simulation(settings=settings)
    simulation = _simulation()
    with pytest.raises(DriverError, match="resolved for the radial route"):
        simulation.settings = settings


AUTO_REFUSAL = (
    "backend='auto' resolves to native, which does not run the crystal route "
)
"""How every refusal of a backend left at "auto" begins."""


COPIED = (
    "settings copied from ones left at 'auto' and given backend='native' read as "
    "left at 'auto'"
)
"""What every refusal of a backend left at "auto" says of copied settings."""


def _assert_auto_refusal(refused: pytest.ExceptionInfo[DriverError], *held: str):
    text = str(refused.value)
    assert refused.value.parameter == "backend"
    assert text.startswith(AUTO_REFUSAL), text
    assert f"({COPIED})" in text, text
    for one in held:
        assert one in text, (one, text)
    assert text.endswith(f"; for this run, give {NUMPY_REF_REMEDY}"), text
    assert "Phase" not in text


@pytest.mark.usefixtures("auto_is_native")
def test_an_unnamed_backend_resolves_to_native_on_the_crystal_route():
    # Left at "auto", the backend is native, as on every route: the default
    # statistics, with a warning level and without, and the statistics native runs.
    for settings, level in (
        (_settings(backend="auto"), 1e-3),
        (_settings(backend="auto"), None),
        (_native(backend="auto"), None),
    ):
        simulation = _simulation(settings=settings, mask_warning=level)
        assert simulation.settings.backend == "native"
        assert not simulation.settings.backend_named
    # Assigned later, unnamed settings resolve as at construction.
    simulation = _simulation(mask_warning=None)
    simulation.settings = _settings(backend="auto")
    assert simulation.settings.backend == "native"
    assert not simulation.settings.backend_named


def _lacking(which: str) -> tuple[FieldGrid | EnvelopeGrid, dict[str, object], str]:
    """A run that breaks one thing native lacks: its grid, settings and the words."""
    return {
        "envelope": (_ENVELOPE, {}, "on an EnvelopeGrid"),
    }[which]


@pytest.mark.usefixtures("no_tables", "auto_is_native")
@pytest.mark.parametrize("backend", ["auto", "native"])
@pytest.mark.parametrize(
    "which",
    [
        "envelope",
    ],
)
def test_an_unnamed_backend_is_refused_by_name_for_what_native_lacks(backend, which):
    # Under "auto" a refusal, never a fallback to the reference: the message names
    # what native lacks and the backend that runs it. Named, the refusal keeps its
    # own words, which say what native runs.
    grid, overrides, what = _lacking(which)
    with pytest.raises(DriverError) as refused:
        Simulation.from_crystal(
            grid,
            PlaneWaveGrid(),
            MEDIUM,
            ORIENTATION,
            CrystalLaunch.ordinary(_beam("plane_wave")),
            thresholds=TEST_THRESHOLDS,
            settings=_settings(backend=backend, **overrides),
            mask_warning=None,
            launch_budget=BUDGET,
        )
    if backend == "auto":
        _assert_auto_refusal(refused, what)
        assert str(refused.value) == (
            f"{AUTO_REFUSAL}{what} ({COPIED}); for this run, give {NUMPY_REF_REMEDY}"
        )
    else:
        _assert_native_refusal(
            refused, f"backend='native' does not run the crystal route {what}. "
        )


@pytest.mark.usefixtures("auto_is_native")
def test_a_copy_of_unnamed_settings_given_numpy_ref_runs_the_reference():
    # The parity ladder's run rung makes exactly this copy: a built simulation's
    # settings given the backend by name (``dataclasses.replace(simulation.settings,
    # backend=...)``). Given "numpy_ref", a copy of settings left at "auto" reads as
    # named and runs the reference, the run native lacks among them. Without the
    # temporal collar, so that the run is quiet.
    simulation = _simulation(
        settings=_settings(backend="auto"), mask_warning=None, absorber=False
    )
    assert not simulation.settings.backend_named
    copied = dataclasses.replace(
        simulation.settings, backend="numpy_ref", integrator=LowStorageRungeKutta()
    )
    assert copied.backend_named
    simulation.settings = copied
    assert simulation.settings.backend == "numpy_ref"
    metadata = simulation.run(progress="none").metadata
    assert metadata is not None and metadata.backend is not None
    assert metadata.backend.name == "numpy_ref"


@pytest.mark.usefixtures("auto_is_native")
def test_the_run_takes_the_backend_the_policy_returns(monkeypatch):
    # Construction and settings assigned later run the backend resolved_backend
    # returns, not merely the settings' own: a policy whose unnamed branch alone
    # returned another name (a fallback, which is not built) would change the backend
    # that runs, with no change to its callers. Here a stand-in policy returns
    # numpy_ref for settings left at "auto" that native lacks, and the run follows.
    policy = crystal_route.resolved_backend

    def falling_back(settings: SimulationSettings, grid: object) -> str:
        if not settings.backend_named and isinstance(
            settings.integrator, LowStorageRungeKutta
        ):
            return "numpy_ref"
        return policy(settings, grid)

    monkeypatch.setattr(crystal_route, "resolved_backend", falling_back)
    lacking = _settings(backend="auto", integrator=LowStorageRungeKutta())
    simulation = _simulation(settings=lacking, mask_warning=None, absorber=False)
    assert simulation.settings.backend == "numpy_ref"
    metadata = simulation.run(progress="none").metadata
    assert metadata is not None and metadata.backend is not None
    assert metadata.backend.name == "numpy_ref"
    assigned = _simulation(mask_warning=None)
    assigned.settings = lacking
    assert assigned.settings.backend == "numpy_ref"
    # Settings native runs are left as they are.
    kept = _settings(backend="auto")
    assert _simulation(settings=kept, mask_warning=None).settings.backend == "native"


@pytest.mark.usefixtures("no_tables", "auto_is_native")
def test_the_known_limit_of_a_copy_given_the_resolved_name():
    # The known limit of the record: "native", the name "auto" resolves to, given to
    # a direct copy of settings left at "auto" reads as unnamed. The backend is the
    # same; only the refusal's words are those of "auto". Settings built afresh with
    # the name read as named. What native lacks here is the envelope grid.
    copied = dataclasses.replace(_settings(backend="auto"), backend="native")
    assert not copied.backend_named

    def on_an_envelope_grid(settings: SimulationSettings) -> Simulation:
        return Simulation.from_crystal(
            _ENVELOPE,
            PlaneWaveGrid(),
            MEDIUM,
            ORIENTATION,
            CrystalLaunch.ordinary(_beam("plane_wave")),
            thresholds=TEST_THRESHOLDS,
            settings=settings,
            mask_warning=None,
            launch_budget=BUDGET,
        )

    with pytest.raises(DriverError) as refused:
        on_an_envelope_grid(copied)
    _assert_auto_refusal(refused, "on an EnvelopeGrid")
    with pytest.raises(DriverError) as refused:
        on_an_envelope_grid(_settings(backend="native"))
    _assert_native_refusal(refused, "on an EnvelopeGrid")


def test_without_native_an_unnamed_backend_is_refused_as_on_other_routes(monkeypatch):
    # Where solprop-native is not installed, "auto" is refused by the registry when
    # the settings are built, as on every route, naming backend="numpy_ref"; the
    # crystal route adds nothing, and a named reference is built.
    monkeypatch.setattr("solprop.backends.registry._native_installed", lambda: False)
    with pytest.raises(BackendError) as refused:
        _settings(backend="auto")
    text = str(refused.value)
    assert "solprop-native is not installed" in text, text
    assert 'backend="numpy_ref"' in text, text
    simulation = _simulation(settings=_settings(backend="numpy_ref"))
    assert simulation.settings.backend == "numpy_ref"


@pytest.mark.usefixtures("auto_is_native")
def test_a_backend_left_at_auto_reads_as_unnamed_and_a_stated_one_as_named():
    auto = _settings(backend="auto")
    assert auto.backend == "native"
    assert not auto.backend_named
    assert _settings(backend="native").backend_named
    assert _settings(backend="numpy_ref").backend_named
    # A copy carries the record: another backend given to it reads as named, ...
    other = dataclasses.replace(auto, backend="numpy_ref")
    assert other.backend_named
    assert not dataclasses.replace(auto, dz_max=LENGTH / 4).backend_named
    # ... and stays named whatever backend other than "auto" is given to its own
    # copies, the name "auto" resolves to among them: the record went with the other
    # backend.
    assert dataclasses.replace(other, backend="native").backend_named
    # "auto" given to a copy of named settings reads as unnamed, ...
    named = _settings(backend="numpy_ref")
    assert not dataclasses.replace(named, backend="auto").backend_named
    # ... and, the known limit, the name "auto" resolves to given to a direct copy of
    # unnamed settings still as unnamed: such a copy cannot be told from one that was
    # given nothing.
    assert not dataclasses.replace(auto, backend="native").backend_named


def test_the_backend_record_is_read_without_resolving_auto(monkeypatch):
    # Settings left at "auto" and read where "auto" cannot be resolved (unpickled on a
    # machine without the native package): the record answers by itself.
    monkeypatch.setattr(
        "solprop.driver.settings.resolve_name",
        lambda name="auto": "native" if name == "auto" else name,
    )
    auto = _settings(backend="auto")

    def unresolvable(name="auto"):
        if name == "auto":
            raise AssertionError("the record resolved auto again")
        return name

    monkeypatch.setattr("solprop.driver.settings.resolve_name", unresolvable)
    kept = pickle.loads(pickle.dumps(auto))
    assert not kept.backend_named
    assert dataclasses.replace(kept, backend="numpy_ref").backend_named


@pytest.mark.usefixtures("auto_is_native")
def test_the_hidden_backend_record_is_outside_the_resume_key_and_the_recipe():
    # Settings that name their backend hold no record, and those left at "auto" the
    # name it resolved to; the backend itself is outside the resume key (the record's
    # own absence from it is shown on another route, in test_backend_default.py).
    reference = _simulation("line", settings=_native(backend="numpy_ref"))
    native = _simulation("line", settings=_native(), mask_warning=None)
    unnamed = _simulation("line", settings=_native(backend="auto"), mask_warning=None)
    assert reference.settings._backend_auto is None
    assert native.settings._backend_auto is None
    assert unnamed.settings._backend_auto == "native"
    assert unnamed.metadata().configuration_hash() == (
        native.metadata().configuration_hash()
    )
    # The level is in the record; state the same on both.
    stated = _simulation(
        "line", settings=_native(backend="numpy_ref"), mask_warning=None
    )
    assert stated.metadata().configuration_hash() == (
        native.metadata().configuration_hash()
    )
    assert reference.settings.backend_named and native.settings.backend_named
    assert "_backend_auto" in REGISTRY["SimulationSettings"].omitted


def test_statistics_native_runs_pass_the_driver_s_check_for_native(monkeypatch):
    # Construction only: nothing selects a backend or runs, so no native package is
    # loaded; the native run itself is the backend's to test.
    def selected(*_args, **_kwargs):
        raise AssertionError("construction selected a backend")

    monkeypatch.setattr("solprop.backends.registry.select", selected)
    simulation = _simulation("line", settings=_native(), mask_warning=None)
    assert simulation.settings.backend == "native"
    assert simulation.settings.stats is not None
    assert simulation.settings.stats.names == ROUTE_STATISTICS
    # No statistic at all is among them too, and is kept as asked: only stats=None
    # takes the default set.
    empty = _simulation(
        "line", settings=_native(stats=StatsSpec(names=())), mask_warning=None
    )
    assert empty.settings.stats is not None
    assert empty.settings.stats.names == ()


_ENVELOPE = EnvelopeGrid.from_limits(LENGTH, WAVELENGTH, (5e-7, 2e-6), 1e-13, thg=True)
"""An envelope grid the route admits on numpy_ref (1030 nm, as the envelope tests)."""

_WEIGHTED = {
    "controller": PIController(rtol=1e-6, atol=0.0, weights=np.ones(GRID.omega.size))
}
"""A weighted controller (test weights; the check reads only that there are some)."""


@pytest.mark.usefixtures("no_tables")
def test_native_names_the_envelope_grid_before_a_weighted_controller():
    # A weighted controller, which native runs, leaves the envelope grid, which it
    # does not, refused by name.
    with pytest.raises(DriverError) as refused:
        Simulation.from_crystal(
            _ENVELOPE,
            PlaneWaveGrid(),
            MEDIUM,
            ORIENTATION,
            CrystalLaunch.ordinary(_beam("plane_wave")),
            thresholds=TEST_THRESHOLDS,
            settings=_native(**_WEIGHTED),
            mask_warning=1e-3,
            launch_budget=BUDGET,
        )
    _assert_native_refusal(refused, "on an EnvelopeGrid")


def test_native_takes_a_weighted_controller_under_the_low_storage_march():
    simulation = _simulation(
        settings=_native(**_WEIGHTED, integrator=LowStorageRungeKutta()),
        mask_warning=None,
    )
    assert simulation.settings.backend == "native"


@pytest.mark.usefixtures("no_tables", "auto_is_native")
@pytest.mark.parametrize(
    ("backend", "remedy"),
    [
        ("native", "give integrator=RungeKutta() or LowStorageRungeKutta()"),
        ("numpy_ref", "give integrator=RungeKutta() or LowStorageRungeKutta()"),
        ("auto", "give integrator=RungeKutta() or LowStorageRungeKutta()"),
    ],
    ids=["native", "numpy_ref", "auto"],
)
def test_a_multistep_integrator_is_refused_with_a_remedy_the_backend_runs(
    backend, remedy
):
    # No backend runs the crystal route with a multistep integrator: the remedy names
    # the two marches every backend runs on it.
    settings = _native(backend=backend, integrator=Multistep(order=4))
    with pytest.raises(DriverError) as refused:
        _simulation(settings=settings, mask_warning=None)
    assert refused.value.parameter == "integrator"
    assert str(refused.value) == (
        f"the crystal route does not run a multistep integrator on any backend: "
        f"{remedy}"
    )


def test_native_assigned_later_meets_the_same_checks():
    # The parity ladder's driver rungs assign a copy with another backend to a built
    # simulation: the setter reads the copy as the constructor reads its settings.
    # The resolved settings name the default set, which native runs: both are
    # assigned.
    simulation = _simulation(mask_warning=None)
    simulation.settings = dataclasses.replace(simulation.settings, backend="native")
    assert simulation.settings.backend == "native"
    simulation.settings = _settings(backend="native")
    assert simulation.settings.backend == "native"
    admitted = _simulation(
        "line", settings=_native(backend="numpy_ref"), mask_warning=None
    )
    admitted.settings = _native()
    assert admitted.settings.backend == "native"


def test_numpy_ref_is_unchanged():
    simulation = _simulation()
    assert simulation.settings.backend == "numpy_ref"
    assert simulation.settings.backend_named
    assert simulation.settings.stats is not None
    assert simulation.settings.stats.names == default_spec("crystal").names


def test_from_crystal_refuses_settings_assigned_later():
    simulation = _simulation()
    with pytest.raises(DriverError, match="polarisation_taper"):
        simulation.settings = _settings(polarisation_taper=True)
    with pytest.raises(DriverError, match="resolved for the radial route"):
        simulation.settings = _free_settings()


def test_every_setting_is_classified():
    # Each field of SimulationSettings is taken by the crystal translation, read by
    # the execution, or refused away from its default: none is dropped silently.
    from solprop.driver.routes import crystal as route  # noqa: PLC0415

    taken = {
        "controller",
        "save_planes",
        "n_save",
        "dz_max",
        "dz_init",
        "dz_min",
        "schedule",
        "integrator",
        "propagator_mode",
        "absorber",
        "absorber_scheme",
        "spatial_absorber",
        "stats",
        "auto_init",
    }
    execution = {
        "backend",
        "node_budget",
        "resume_history",
        "fields",
        "field_planes",
        "boundary_check",
    }
    names = {
        one.name
        for one in dataclasses.fields(SimulationSettings)
        if not one.name.startswith("_") and one.init
    }
    refused = set(route._UNTAKEN)
    unclassified = names - taken - execution - refused
    assert not unclassified, unclassified
    assert not (refused & (taken | execution))


@pytest.mark.medium  # 2.3 s measured: two plane-wave builds and translations
def test_every_taken_setting_reaches_the_request():
    # The classification above is by name: here each setting the translation takes,
    # given away from what the route would resolve, must arrive in the translated
    # request unchanged (test values throughout). A setting dropped on the way would
    # leave the route's own value, which each is first shown to differ from.
    adaptive = {
        "controller": PIController(rtol=3e-5, atol=1e-9),
        "save_planes": [LENGTH / 3.0, LENGTH],
        "dz_min": LENGTH / 4096.0,
        "dz_max": LENGTH / 3.0,
        "dz_init": LENGTH / 7.0,
        "integrator": RungeKutta(),
        "propagator_mode": "recompute",
        "absorber_scheme": "nonlinear",
        "stats": StatsSpec(names=("energy", "branch_energy")),
    }
    given = SimulationSettings(backend="numpy_ref", **adaptive)
    plain = SimulationSettings(
        backend="numpy_ref", controller=PIController(rtol=1e-6, atol=0.0)
    )
    requests = [_simulation(settings=one).run_request() for one in (given, plain)]
    for request in requests:
        assert request.replay is None
    taken, resolved = requests
    control, default = taken.error_control, resolved.error_control
    for name in ("dz_min", "dz_max", "dz_init"):
        assert getattr(control, name) == adaptive[name] != getattr(default, name), name
    assert control.controller == adaptive["controller"] != default.controller
    assert control.auto_init is False
    assert taken.integration.propagator_mode == "recompute"
    assert resolved.integration.propagator_mode != "recompute"
    assert taken.observation.save_planes.tolist() == adaptive["save_planes"]
    assert taken.observation.stats.names == ("energy", "branch_energy")
    assert resolved.observation.stats.names != taken.observation.stats.names
    schemes = [
        _simulation(settings=one).translate().responses.absorber_scheme
        for one in (given, plain)
    ]
    assert schemes[0] == "nonlinear" != schemes[1]
    # A fixed schedule is replayed as given.
    schedule = FixedSchedule.uniform(0.0, LENGTH, LENGTH / 5.0)
    replayed = _simulation(settings=_settings(schedule=schedule)).run_request()
    assert replayed.replay is not None and replayed.replay.schedule == schedule


@pytest.mark.usefixtures("as_production", "no_tables")
def test_from_crystal_refuses_inputs():
    pulse = _beam("plane_wave")
    launch = CrystalLaunch.ordinary(pulse)
    # An explicit ffac of 2 keeps the coarse grid whole (the default, 4, oversamples).
    envelope = EnvelopeGrid.from_limits(1e-4, WAVELENGTH, (5e-7, 2e-6), 1e-13, ffac=2.0)
    assert envelope.n_to == envelope.n_t
    cases = [
        # No oversampling: the quadratic rule of an envelope grid refuses it.
        (
            (envelope, PlaneWaveGrid(), MEDIUM, launch),
            {},
            "insufficient temporal product support on an envelope grid under the "
            "quadratic rule",
        ),
        ((GRID, RadialGrid(3e-4, 16), MEDIUM, launch), {}, "got RadialGrid"),
        ((GRID, PlanarGrid.__new__(PlanarGrid), MEDIUM, launch), {}, "got PlanarGrid"),
        ((GRID, PlaneWaveGrid(), MEDIUM, pulse), {}, "must be a CrystalLaunch"),
        (
            (GRID, PlaneWaveGrid(), MEDIUM, launch),
            {"spatial_absorber": SpatialAbsorber()},
            "no transverse axis",
        ),
        (
            (GRID, PlaneWaveGrid(), MEDIUM, launch),
            {"settings": _settings(spatial_absorber=SpatialAbsorber())},
            "no transverse axis",
        ),
    ]
    for value in (0.0, -1e-3, math.nan, math.inf, True):
        cases.append(
            (
                (GRID, PlaneWaveGrid(), MEDIUM, launch),
                {"mask_warning": value},
                "mask_warning must be finite and positive",
            )
        )
    for (grid, space, medium, given), keywords, match in cases:
        arguments = {
            "thresholds": TEST_THRESHOLDS,
            "settings": _settings(),
            "mask_warning": 1e-3,
            "launch_budget": BUDGET,
        }
        arguments.update(keywords)
        with pytest.raises(DriverError, match=match):
            Simulation.from_crystal(
                grid, space, medium, ORIENTATION, given, **arguments
            )


@pytest.mark.parametrize("budget", [1.0, -1e-9, math.nan, math.inf, True])
def test_from_crystal_refuses_a_bad_launch_budget(budget, no_tables):
    # Refused at the boundary, as mask_warning is, before any table or realisation.
    with pytest.raises(
        DriverError, match="launch_budget must be a finite real number"
    ) as refused:
        _simulation(launch_budget=budget)
    assert refused.value.parameter == "launch_budget"


def _unchecked_body(**overrides) -> Simulation:
    """Build a plane-wave run past the test session's type hook, as production runs."""
    arguments = {
        "medium": MEDIUM,
        "orientation": ORIENTATION,
        "thresholds": TEST_THRESHOLDS,
        "settings": _settings(),
        "frame": None,
        "launch_budget": BUDGET,
        "entrance": None,
    } | overrides
    return unchecked(crystal_route.from_crystal)(
        Simulation,
        GRID,
        PlaneWaveGrid(),
        arguments["medium"],
        arguments["orientation"],
        CrystalLaunch.ordinary(_beam("plane_wave")),
        thresholds=arguments["thresholds"],
        settings=arguments["settings"],
        mask_warning=1e-3,  # a test value
        launch_budget=arguments["launch_budget"],
        frame=arguments["frame"],
        absorber=None,
        absorber_scheme=None,
        spatial_absorber=None,
        boundary_check=None,
        entrance=arguments["entrance"],
    )


@pytest.mark.parametrize(
    ("keyword", "value", "expected"),
    [
        ("medium", None, "a CrystalMedium"),
        ("medium", SpatialMedium(), "a CrystalMedium"),
        ("orientation", (0.4, 0.0), "a CrystalOrientation"),
        ("thresholds", {"cutoff_fraction": 0.05}, "a CrystalThresholds"),
        ("thresholds", None, "a CrystalThresholds"),
        ("settings", None, "a SimulationSettings"),
        ("frame", 5.5e-9, "a CrystalFrame"),
        ("entrance", SpatialMedium(), "a Face"),
    ],
)
def test_from_crystal_refuses_an_input_of_the_wrong_type(
    keyword, value, expected, no_tables
):
    # A wrong type is refused by name, with what was given and what is taken,
    # before any attribute of it is read.
    with pytest.raises(DriverError, match=f"{keyword} must be {expected}") as refused:
        _unchecked_body(**{keyword: value})
    assert refused.value.parameter == keyword
    assert type(value).__name__ in str(refused.value)


def test_from_crystal_lets_a_tilt_reaching_the_band_escape_as_a_pulse_error():
    # The launch's own PulseError, as SpatialPulse raises it, reaches the caller
    # unconverted, as on the free-space route: the documented type.
    steep = CrystalLaunch.ordinary(_beam("line", tilt=(0.5, 0.0)))
    with pytest.raises(PulseError, match=r"tilt of 0\.5 rad in x reaches"):
        _simulation("line", steep)


def test_from_crystal_takes_a_launch_budget_of_any_real_type():
    # The driver and the realisation take one rule: a Fraction or a NumPy number is
    # a real number in [0, 1), passed by both alike.
    for budget in (Fraction(1, 10**6), np.float32(1e-6)):
        simulation = _unchecked_body(launch_budget=budget)
        assert simulation.crystal is not None
        assert simulation.crystal.launch_budget == float(budget)


def test_from_crystal_frame_default_and_requirement(no_tables):
    # A launch of one labelled member defaults its frame to that branch at the grid's
    # reference wavelength; a launch of two members, or of laboratory fields, has no
    # branch to default to and is refused by name before any table.
    two = CrystalLaunch.ordinary(_beam("plane_wave")) + CrystalLaunch.extraordinary(
        _beam("plane_wave")
    )
    with pytest.raises(DriverError, match="a launch of 2 members"):
        _simulation(launch=two)
    fields = CrystalLaunch.fields(_beam("plane_wave"), jones=(0.6, 0.8j))
    with pytest.raises(DriverError, match=r"^a launch of laboratory fields has no"):
        _simulation(launch=fields)
    outside = CrystalLaunch.external(
        _beam("plane_wave"), angle=(0.0, 0.0), polarisation="s"
    )
    samples = np.ones((1, 2, GRID.n_omega))
    sampled = CrystalLaunch.sampled(fields=samples, convention="optics")
    for launch, what in ((outside, "from outside"), (sampled, "of a sampled field")):
        with pytest.raises(
            DriverError, match=rf"^a launch {what} has no single branch.*give frame="
        ):
            _simulation(launch=launch, entrance=_REFLECTIONLESS)


@pytest.mark.parametrize("label", ["ordinary", "extraordinary", "slow"])
def test_from_crystal_frame_defaults_to_the_launch_branch(label):
    launch = CrystalLaunch.branch(label, _beam("plane_wave"))
    simulation = _simulation(launch=launch)
    tables = crystal_tables_of(simulation.translate().route)
    assert tables is not None
    expected = frame_group_delay(
        CrystalFrame.branch(label, wavelength=GRID.reference_wavelength),
        MEDIUM,
        ORIENTATION,
        separation_margin=TEST_THRESHOLDS.separation_margin,
    )
    assert tables.beta1 == expected
    assert simulation.crystal is not None
    frame = simulation.crystal.frame
    assert (frame.label, frame.wavelength) == (label, GRID.reference_wavelength)


def test_from_crystal_keeps_stated_statistics_and_its_integrator():
    # Statistics the settings name are kept; none named take default_spec("crystal").
    # An integrator left unnamed resolves to the crystal row's Runge-Kutta march.
    named = _simulation(settings=_settings(stats=StatsSpec(names=("energy",))))
    assert named.settings.stats is not None
    assert named.settings.stats.names == ("energy",)
    defaulted = _simulation()
    assert defaulted.settings.stats is not None
    assert defaulted.settings.stats.names == default_spec("crystal").names
    assert isinstance(defaulted.settings.integrator, RungeKutta)


def test_from_crystal_names_the_plane_along_a_biaxial_axis():
    # z along principal axis 3 of a biaxial crystal: a labelled launch's default
    # frame cannot name its principal plane, and the realisation's refusal stands
    # (no optic axis is near z, so it is not the cone's); a frame naming the
    # plane's normal builds the run, its launch on the fast root (e along axis 1).
    medium = biaxial_medium(1.55, 1.60, 1.66)
    along = CrystalOrientation.from_wave_normal(0.0, 0.0)
    launch = CrystalLaunch.branch("in_plane", _beam("plane_wave"))

    def build(**keywords):
        return Simulation.from_crystal(
            GRID,
            PlaneWaveGrid(),
            medium,
            along,
            launch,
            thresholds=TEST_THRESHOLDS,
            settings=_settings(),
            mask_warning=None,
            launch_budget=BUDGET,
            **keywords,
        )

    with pytest.raises(PlaneNormalRequiredError, match="plane_normal_axis"):
        build()
    frame = CrystalFrame.branch("in_plane", wavelength=WAVELENGTH, plane_normal_axis=2)
    spec = build(frame=frame).crystal
    assert spec is not None
    assert np.all(spec.launch_state.state[:, 0] == 0.0)
    assert np.any(spec.launch_state.state[:, 1] != 0.0)


def test_plane_wave_crystal_is_not_modal():
    simulation = _simulation()
    assert simulation._kind() == "plane-wave crystal"
    assert route_name(simulation.translate().route) == "plane-wave crystal"
    assert simulation.metadata().simulation_kind == "crystal"
    assert simulation.modes == () and simulation.spatial_grid is None


@pytest.mark.usefixtures("as_production")
def test_simulation_takes_a_crystal_only_from_from_crystal():
    # Simulation built directly: a CrystalLaunch with no crystal is refused, a
    # crystal beside another route's argument is refused naming it, and its input
    # must be its spec's launch.
    simulation = _simulation()
    spec = simulation.crystal
    with pytest.raises(
        DriverError, match=r"build the run with Simulation\.from_crystal"
    ):
        Simulation(GRID, (), (), spec.launch, settings=_settings())  # pyright: ignore[reportOptionalMemberAccess]
    with pytest.raises(DriverError, match="give no initial_z, profiles"):
        Simulation(
            GRID,
            (),
            (),
            spec.launch,  # pyright: ignore[reportOptionalMemberAccess]
            settings=_settings(),
            initial_z=1e-5,
            profiles={"density": object()},  # pyright: ignore[reportArgumentType]
            crystal=spec,
        )
    with pytest.raises(DriverError, match="input is its spec's launch"):
        Simulation(
            GRID,
            (),
            (),
            CrystalLaunch.slow(_beam("plane_wave")),
            settings=_settings(),
            crystal=spec,
        )
    with pytest.raises(DriverError, match="PlaneWaveGrid is the crystal route's"):
        Simulation(
            GRID,
            (),
            (),
            _beam("plane_wave"),
            settings=_settings(),
            spatial_grid=PlaneWaveGrid(),  # pyright: ignore[reportArgumentType]
        )


def _hash(simulation: Simulation) -> str:
    return simulation.metadata().configuration_hash()


@pytest.mark.medium
def test_configuration_hash_keys_the_launch_and_boundaries():
    # The launch is the run's recorded input, so each of its requests keys the hash;
    # the budget sets the launch and is keyed too; the boundaries are recorded as
    # every route records them. An identical build hashes the same.
    def launched(**beam):
        jones = beam.pop("jones", None)
        label = beam.pop("label", "ordinary")
        pulse = _beam("line", **beam)
        if jones is not None:
            return CrystalLaunch.fields(dataclasses.replace(pulse, jones=jones))
        return CrystalLaunch.branch(label, pulse)

    frame = CrystalFrame.branch("ordinary", wavelength=WAVELENGTH)
    base = _hash(_simulation("line", launched(), frame=frame))
    assert _hash(_simulation("line", launched(), frame=frame)) == base
    variants = {
        "energy": _simulation("line", launched(energy=2e-3), frame=frame),
        "position": _simulation(
            "line", launched(displacement=(1e-5, 0.0)), frame=frame
        ),
        "label": _simulation("line", launched(label="slow"), frame=frame),
        "delay": _simulation("line", launched(t0=5e-15), frame=frame),
        "budget": _simulation("line", launched(), frame=frame, launch_budget=1e-5),
        "spatial absorber": _simulation(
            "line", launched(), frame=frame, spatial_absorber=False
        ),
    }
    hashes = {name: _hash(simulation) for name, simulation in variants.items()}
    assert all(value != base for value in hashes.values()), hashes
    first = _simulation(
        "line", launched(jones=(1.0, 0.0)), frame=frame, launch_budget=BUDGET
    )
    second = _simulation(
        "line", launched(jones=(0.6, 0.8j)), frame=frame, launch_budget=BUDGET
    )
    assert _hash(first) != _hash(second)


@pytest.mark.parametrize(
    ("change", "path"),
    [
        ({"entrance": Face(SpatialMedium(material=1.0 + 0j), "reflectionless")}, None),
        ({"entrance": _FRESNEL}, "entrance.model"),
        (
            {"entrance": Face(SpatialMedium(material=1.3 + 0j), "reflectionless")},
            "entrance.outside.material",
        ),
        ({"angle": (0.005, 0.0)}, "initial.members[0].external.angle"),
        ({"polarisation": "p"}, "initial.members[0].external.polarisation"),
        ({"angle": 0.0, "azimuth": 0.5}, "initial.members[0].external.azimuth"),
    ],
    ids=["same", "model", "outside", "angle", "polarisation", "azimuth"],
)
def test_configuration_hash_keys_an_outside_launch(change, path):
    # V14: each part of an outside launch is another run, by the entry that states it
    # and not only through the realised launch's shares; the same one built again,
    # its face and beam new objects, is the same run.
    base, other = _entered().metadata(), _entered(**change).metadata()
    if path is None:
        assert other.configuration_hash() == base.configuration_hash()
        return
    assert other.configuration_hash() != base.configuration_hash()
    named = other.differences(base)
    assert any(one.startswith(f"configuration.{path}") for one in named), named


def test_an_entrance_without_an_outside_member_is_recorded():
    # Inside members do not cross the face: the launch is the one without it, but
    # the face is a stated input of the run, None included.
    plain, faced = _simulation(), _simulation(entrance=_FRESNEL)
    assert plain.crystal is not None and faced.crystal is not None
    assert np.array_equal(
        faced.crystal.launch_state.state, plain.crystal.launch_state.state
    )
    assert faced.crystal.entrance is _FRESNEL
    assert faced.metadata().configuration["entrance"] is _FRESNEL
    configuration = plain.metadata().configuration
    assert "entrance" in configuration and configuration["entrance"] is None
    assert _hash(plain) != _hash(faced)


@pytest.mark.medium
def test_configuration_hash_keys_the_temporal_absorber():
    # A spectral-only collar and a full temporal one under the split scheme are
    # different runs; their records differ as on every other route.
    spectral = _simulation(absorber=absorber(GRID, temporal=False))
    temporal = _simulation(absorber=absorber(GRID), absorber_scheme="split_step")
    assert _hash(spectral) != _hash(temporal)
    configuration = temporal.metadata().configuration
    assert configuration["absorber_scheme"] == "split_step"
    assert "launch_budget" in configuration and "initial" in configuration


_HASH_SCRIPT = textwrap.dedent(
    """
    import warnings
    warnings.simplefilter("ignore")
    from backends.crystal_cases import GRID, LENGTH, MEDIUM, ORIENTATION
    from backends.crystal_cases import TEST_THRESHOLDS, WAVELENGTH
    from solprop.crystal import CrystalLaunch
    from solprop.driver import Simulation, SimulationSettings
    from solprop.grid import PlaneWaveGrid
    from solprop.pulses import GaussianPulse
    from solprop.stepper import PIController
    from solprop.stepper.schedule import FixedSchedule
    settings = SimulationSettings(
        backend="numpy_ref", controller=PIController(rtol=1e-6, atol=0.0), n_save=2,
        schedule=FixedSchedule.uniform(0.0, LENGTH, LENGTH / 8), dz_init=LENGTH / 8,
        dz_max=LENGTH / 8)
    pulse = GaussianPulse(wavelength=WAVELENGTH, fwhm=30e-15, energy=1.0)
    simulation = Simulation.from_crystal(
        GRID, PlaneWaveGrid(), MEDIUM, ORIENTATION, CrystalLaunch.ordinary(pulse),
        thresholds=TEST_THRESHOLDS, settings=settings, mask_warning=1e-3,
        launch_budget=1e-6)
    print(simulation.metadata().configuration_hash())
    """
)


@pytest.mark.medium
def test_configuration_hash_is_the_same_across_processes(request):
    root = request.config.rootpath
    environment = dict(os.environ)
    # The repository's sources and tests first, the caller's path kept after them.
    environment["PYTHONPATH"] = os.pathsep.join(
        [str(root / "src"), str(root / "tests")]
        + ([environment["PYTHONPATH"]] if environment.get("PYTHONPATH") else [])
    )
    result = subprocess.run(
        [sys.executable, "-c", _HASH_SCRIPT],
        capture_output=True,
        text=True,
        check=True,
        env=environment,
    )
    assert result.stdout.strip() == _hash(_simulation())


@pytest.mark.parametrize("level", [2e-3, None])
def test_record_and_run_share_the_warning_level(level, tmp_path, monkeypatch):
    # The level reaches the run (the backend's binding) and the saved record from
    # the one value the constructor holds.
    from solprop.backends.numpy_ref.backend import NumpyRefBackend  # noqa: PLC0415

    bound = []
    original = NumpyRefBackend.bind_crystal_statistics

    def spy(self, *, mask_warning):
        bound.append(mask_warning)
        return original(self, mask_warning=mask_warning)

    monkeypatch.setattr(NumpyRefBackend, "bind_crystal_statistics", spy)
    simulation = _simulation(mask_warning=level)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        simulation.run(tmp_path / "run.h5")
    metadata = open_file(tmp_path / "run.h5").metadata
    assert metadata is not None and metadata.crystal is not None
    assert metadata.crystal["mask_warning"] == level
    assert bound == [level]


@pytest.mark.parametrize("kind", ["plane_wave", "line"])
def test_a_file_from_the_constructor_reads_with_every_crystal_reader(kind, tmp_path):
    # End to end through the public path: from_crystal, run into an HDF5 file,
    # open_file, and each reader of solprop.processing.crystal on what it wrote. The
    # stored map is the run's tables', and the rebuild from the record equals it
    # (the same function on the same inputs, on this machine); the laboratory field
    # is F_E a at the last plane, written out over the two branches (products and
    # one addition: exact); the energy statistic is the file's, one value per plane.
    simulation = _simulation(
        kind, settings=_settings(stats=StatsSpec(names=("energy",)))
    )
    tables = crystal_tables_of(simulation.translate().route)
    assert tables is not None
    path = tmp_path / "run.h5"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        simulation.run(path)
    with open_file(path) as output:
        stored = processing_crystal.crystal_field_map(output)
        assert np.array_equal(stored, tables.field_map)
        assert np.any(stored != 0.0)
        assert np.array_equal(processing_crystal.rebuilt_field_map(output), stored)
        state = processing_crystal.branch_amplitudes(
            output, LENGTH, convention="kernel"
        )
        assert state.shape == (tables.field_map.shape[0], 2, GRID.n_omega)
        assert np.any(state != 0.0)
        sign = (-1.0) ** np.arange(GRID.n_omega)
        assert np.array_equal(
            processing_crystal.branch_amplitudes(output, LENGTH), sign * np.conj(state)
        )
        expected = (
            stored[:, :, 0, :] * state[:, np.newaxis, 0, :]
            + stored[:, :, 1, :] * state[:, np.newaxis, 1, :]
        )
        assert np.array_equal(
            processing_crystal.laboratory_field(output, LENGTH, optics=False), expected
        )
        z, energy = processing_crystal.crystal_statistic(output, "energy")
        assert z.tolist() == [0.0, LENGTH]
        assert energy.shape == (2,)
        assert np.all(energy > 0.0)


def test_cone_refusal_names_the_cone_and_its_remedies():
    # The type-I model case: uniaxial 1.66 / 1.55 with its optic axis 29 deg from z,
    # on a 2 um line. The cone is the mask term arccos(f_c / n_hi) at f_c = 0.05
    # (the grid term, arcsin(q_max c / (n_lo omega_lo)), is pi / 2 here); the axis
    # lies 29 deg from z at every band sample. The remedies, from the formulas:
    # f_c above n_hi cos(theta - m), or every spacing above dx times
    # q_max c / (n_lo omega_lo sin(theta - m)).
    medium = uniaxial_medium(1.66, 1.55)
    grid = FieldGrid.from_limits(1e-3, 800e-9, (4e-7, 2e-6), 200e-15)
    space = LineGrid(64e-6, 64)
    orientation = CrystalOrientation.from_wave_normal(math.radians(29.0), 0.0)
    thresholds = dataclasses.replace(TEST_THRESHOLDS, angular_margin=0.05)
    omega = np.asarray(grid.omega)[build_masks(grid).active_mask]
    band = np.linspace(float(np.min(omega)), float(np.max(omega)), 16)
    index = np.sqrt(medium.principal_permittivity(band))
    n_low, n_high = float(np.min(index)), float(np.max(index))
    q_max = math.hypot(float(np.max(np.abs(space.k_x))), 0.0)
    grid_term = math.asin(min(1.0, q_max * C / (n_low * band[0])))
    mask_term = math.acos(thresholds.cutoff_fraction / n_high)
    cone = min(grid_term, mask_term)
    clear = math.radians(29.0) - thresholds.angular_margin
    cutoff = n_high * math.cos(clear)
    spacing = float(space.x[1] - space.x[0]) * (
        q_max * C / (n_low * band[0] * math.sin(clear))
    )
    assert round(cone, 3) == 0.668 and round(cutoff, 3) == 1.490
    assert round(spacing * 1e6, 2) == 2.81
    report = cone_report(medium, orientation, grid, space, thresholds=thresholds)
    assert (report.cone, report.mask_term) == (cone, mask_term)
    assert report.grid_term == grid_term
    beam = SpatialPulse(
        GaussianPulse(wavelength=800e-9, fwhm=30e-15, energy=1e-3), 15e-6
    )
    settings = _settings(schedule=None, dz_init=grid.length / 8, dz_max=grid.length / 8)

    def build(thresholds, medium=medium):
        return Simulation.from_crystal(
            grid,
            space,
            medium,
            orientation,
            CrystalLaunch.ordinary(beam),
            thresholds=thresholds,
            settings=settings,
            mask_warning=None,
            launch_budget=BUDGET,
        )

    with pytest.raises(DriverError) as refused:
        build(thresholds)
    message = str(refused.value)
    assert f"degeneracy cone is {cone:.4g} rad" in message
    assert f"{math.radians(29.0):.4g} rad from z" in message
    assert f"raise cutoff_fraction above {cutoff:.4g}" in message
    assert f"{spacing * 1e6:.3g} um in x" in message
    assert "orientation=orientation) computes one" in message
    assert isinstance(refused.value.__cause__, CrystalError)
    # A cutoff fraction that admits wave normals up to 29 deg less the margin and
    # 0.01 rad keeps the axis clear: the run builds.
    fraction = cutoff_fraction_for_angle(
        medium,
        grid,
        clear - 0.01,
        n_band_samples=thresholds.n_band_samples,
        orientation=orientation,
    )
    clearing = dataclasses.replace(thresholds, cutoff_fraction=fraction)
    report = cone_report(medium, orientation, grid, space, thresholds=clearing)
    assert report.axes[0][3] > 0.0
    assert build(clearing).crystal is not None
    # An isotropic crystal has every direction an optic axis: the realisation's own
    # refusal stands, unchanged.
    isotropic = uniaxial_medium(1.6, 1.6)
    with pytest.raises(CrystalError) as unchanged:
        build(thresholds, medium=isotropic)
    assert not isinstance(unchanged.value, DriverError)


def test_cone_report_matches_degeneracy_cone():
    # cone_report's cone is degeneracy_cone's on the same active bins, exactly; the line
    # report's spacing has no y, and the plane wave's none at all.
    for space in (LINE, CARTESIAN, PlaneWaveGrid()):
        omega = GRID.omega[build_masks(GRID).active_mask]
        expected = degeneracy_cone(
            MEDIUM,
            ORIENTATION,
            space,
            omega_bins=omega,
            thresholds=TEST_THRESHOLDS,
        )
        report = cone_report(
            MEDIUM, ORIENTATION, GRID, space, thresholds=TEST_THRESHOLDS
        )
        assert report.cone == expected
        assert report.gauge_tilt_limit == math.acos(TEST_THRESHOLDS.sign_bound)
        assert report.spacing_to_clear is not None
        if isinstance(space, PlaneWaveGrid):
            assert report.spacing_to_clear == (0.0, 0.0)
        elif isinstance(space, LineGrid):
            assert report.spacing_to_clear[1] == 0.0
    # An axis within the margin of z: no cutoff fraction or spacing clears it.
    along = CrystalOrientation.from_wave_normal(0.02, 0.0)
    report = cone_report(MEDIUM, along, GRID, LINE, thresholds=TEST_THRESHOLDS)
    assert report.cutoff_to_clear is None and report.spacing_to_clear is None


def test_cone_refusal_with_no_remedy(as_production):
    # The optic axis 0.02 rad from z, inside the 0.05 margin: the refusal says that
    # no cutoff fraction or spacing clears it.
    along = CrystalOrientation.from_wave_normal(0.02, 0.0)
    with pytest.raises(DriverError, match="choose another orientation"):
        Simulation.from_crystal(
            GRID,
            LINE,
            NO_TENSOR,
            along,
            CrystalLaunch.ordinary(_beam("line")),
            thresholds=TEST_THRESHOLDS,
            settings=_settings(),
            mask_warning=None,
            launch_budget=BUDGET,
        )


def test_public_methods_of_a_crystal_simulation(tmp_path):
    # Every public method works or refuses by name; none raises AttributeError or
    # returns a copy that is not a crystal run.
    simulation = _simulation()
    assert simulation.translate() is simulation.translate()
    assert simulation.run_request() is not None
    assert simulation.metadata().simulation_kind == "crystal"
    assert simulation.material_manifest() is not None
    assert simulation.estimate().shape == (1, 2, GRID.n_omega)
    assert simulation.output_bytes() > 0
    assert "plane-wave crystal" in repr(simulation)
    assert "plane-wave crystal" in str(simulation)
    with pytest.raises(DriverError, match=r"Simulation\.with_mixture is not offered"):
        simulation.with_mixture(MIXTURE)
    # What each does is tested in test_crystal_session.py.
    with pytest.raises(DriverError, match="plane-wave crystal run has no input port"):
        simulation.input_port()
    replaced = simulation.with_input(CrystalLaunch.ordinary(_beam("plane_wave")))
    assert "plane-wave crystal" in repr(replaced)
    with simulation.runner() as runner:
        assert runner.runs == 0
    with pytest.raises(AttributeError, match=r"Simulation\.crystal is fixed"):
        simulation.crystal = None  # pyright: ignore[reportAttributeAccessIssue]
    # Settings assigned after translation: the execution settings may change, and
    # the same settings again are accepted as they are.
    simulation.settings = simulation.settings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        output = simulation.run(tmp_path / "run.h5")
        assert output.n_saved == 2
        resumed = simulation.run(tmp_path / "run.h5", resume=True)
    assert resumed.n_saved == 2
    copy = simulation._reseeded(1)
    assert copy.crystal is simulation.crystal


def _request_text(simulation: Simulation) -> str:
    """The run request in full, arrays written out to the last digit."""
    with np.printoptions(threshold=sys.maxsize, precision=17, floatmode="unique"):
        return repr(simulation.run_request())


@pytest.mark.parametrize(
    "kind",
    ["plane_wave", "line", pytest.param("cartesian", marks=pytest.mark.medium)],
)
def test_settings_assigned_later_equal_settings_given_at_construction(kind):
    # Settings assigned to an untranslated crystal simulation are resolved as the
    # constructor resolves them: the same statistics, collar, integrator, first step
    # and transverse boundary, so the same hash, request and run, to the bit.
    stated = _settings(
        integrator=RungeKutta(),
        **(
            {}
            if kind == "plane_wave"
            else {
                "spatial_absorber": SpatialAbsorber(
                    real_space=False, safety_fraction=0.2
                )
            }
        ),
    )
    given = _simulation(kind, settings=stated)
    assigned = _simulation(
        kind, settings=_settings(controller=PIController(rtol=1e-5, atol=0.0))
    )
    assigned.settings = stated
    assert repr(assigned.settings.stats) == repr(default_spec("crystal"))
    assert assigned.settings.absorber is not None
    assert assigned.settings._route == "crystal"
    assert assigned.settings.auto_init is False
    assert given.crystal is not None and assigned.crystal is not None
    assert repr(assigned.crystal.spatial_absorber) == repr(
        given.crystal.spatial_absorber
    )
    assert _hash(assigned) == _hash(given)
    assert _request_text(assigned) == _request_text(given)
    if kind == "cartesian":
        return  # the request is all the run reads; the other kinds run it
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ours = cast("MemoryOutput", assigned.run()).planes()
        theirs = cast("MemoryOutput", given.run()).planes()
    assert ours[-1].z == theirs[-1].z
    assert np.array_equal(np.asarray(ours[-1].field), np.asarray(theirs[-1].field))


def test_settings_assigned_later_take_the_route_or_are_refused():
    # A multistep integrator assigned later is refused as at construction; settings
    # with no integrator take the route's Runge-Kutta march and its statistics.
    simulation = _simulation()
    with pytest.raises(DriverError, match="multistep integrator"):
        simulation.settings = _settings(integrator=Multistep())
    simulation.settings = _settings()
    assert isinstance(simulation.settings.integrator, RungeKutta)
    assert repr(simulation.settings.stats) == repr(default_spec("crystal"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert simulation.run().n_saved == 2
    line = _simulation("line")
    with pytest.raises(DriverError, match="no transverse axis"):
        _simulation().settings = _settings(spatial_absorber=SpatialAbsorber())
    # A changed transverse boundary after translation is refused by name, and the
    # crystal is left as it was.
    line.translate()
    boundary = line.crystal.spatial_absorber if line.crystal else None
    with pytest.raises(DriverError, match="spatial_absorber would be ignored"):
        line.settings = _settings(spatial_absorber=False)
    assert line.crystal is not None and line.crystal.spatial_absorber is boundary


def test_default_first_step_is_recorded_as_used():
    # The crystal translation has no start-up rule: a first step left None takes the
    # default fraction of the length, used literally, and the settings, the request
    # and the record all say auto_init False.
    simulation = _simulation(settings=_settings(dz_init=None))
    settings = simulation.settings
    assert settings.auto_init is False
    assert settings.dz_init == default_step("dz_init", LENGTH)
    assert simulation.run_request().error_control.auto_init is False
    limits = simulation.metadata().stepper.limits
    assert (limits.auto_init, limits.dz_init) == (False, settings.dz_init)


@pytest.mark.medium
def test_material_manifest_records_an_optmat_crystal(monkeypatch):
    # An optmat-backed index is found in the crystal and recorded, and the
    # translation evaluates it inside the run's material context, as the other
    # routes' do: each evaluation in translate() sees the run's own log open.
    ordinary, extraordinary = (
        OptmatGlass.from_model(default_model("BBO", axis=axis)) for axis in "oe"
    )
    simulation = _simulation(medium=uniaxial_medium(ordinary, extraordinary))
    evaluate = OptmatGlass.permittivity
    open_logs = []

    def spy(self, omega):
        open_logs.append(_optmat.open_log())
        return evaluate(self, omega)

    monkeypatch.setattr(OptmatGlass, "permittivity", spy)
    simulation.translate()
    monkeypatch.undo()
    assert open_logs
    assert all(log is simulation._material_log for log in open_logs)
    manifest = simulation.material_manifest()
    names = [record.name for record in manifest.records]
    assert sorted(names) == sorted(
        model.material_records[0].name for model in (ordinary, extraordinary)
    )
    assert [record.name for record in simulation.metadata().materials.records] == names
    # A medium of constant models takes nothing from optmat.
    assert _simulation().material_manifest().records == ()


@pytest.mark.usefixtures("as_production")
def test_crystal_kind_name_refuses_another_grid():
    with pytest.raises(DriverError, match="got RadialGrid"):
        crystal_kind_name(RadialGrid(3e-4, 16))  # pyright: ignore[reportArgumentType]


def test_thresholds_are_required():
    # No threshold or warning level has a default. The launch budget's is 0.0,
    # which leaves the rounding share in force, as the free-space route's launch.
    import inspect  # noqa: PLC0415

    parameters = inspect.signature(Simulation.from_crystal).parameters
    for name in ("thresholds", "mask_warning", "settings"):
        assert parameters[name].default is inspect.Parameter.empty
    assert parameters["launch_budget"].default == 0.0
    assert all(
        one.default is dataclasses.MISSING
        for one in dataclasses.fields(CrystalThresholds)
    )


def _switched_off() -> SimulationSettings:
    """Settings holding ``absorber=False``, as a run without the test suite's type
    checker lets them through: the field's annotation admits an Absorber or None."""
    settings = _settings()
    object.__setattr__(settings, "absorber", False)
    return settings


@pytest.mark.parametrize("kind", ["plane_wave", "line"])
def test_absorber_false_in_the_settings_is_refused(kind):
    # absorber=False is the from_crystal keyword's value, not a value of the
    # settings' field: given there it is refused by name, at construction and when
    # assigned, with the supported spelling as the remedy.
    match = r"got False: .*pass absorber=False to Simulation\.from_crystal"
    with pytest.raises(DriverError, match=match) as refused:
        _simulation(kind, settings=_switched_off())
    assert refused.value.parameter == "absorber"
    simulation = _simulation(kind)
    with pytest.raises(DriverError, match=match):
        simulation.settings = _switched_off()
    # The keyword still switches the collar off.
    assert repr(_simulation(kind, absorber=False).settings.absorber) == repr(
        no_absorber(GRID)
    )


@pytest.mark.medium  # two builds and a run: 2.0 s on the line, 5.1 s Cartesian
@pytest.mark.parametrize("kind", ["line", "cartesian"])
def test_spatial_absorber_false_in_the_settings_equals_the_keyword(kind):
    # spatial_absorber=False is a value of the settings' field, and written there
    # switches the transverse boundary off as the keyword does: the same hash,
    # request and run, to the bit. On the Cartesian grid the request, which the run
    # reads and nothing else, is compared; the run and a later assignment are left
    # to the line.
    keyword = _simulation(kind, spatial_absorber=False)
    in_settings = _simulation(kind, settings=_settings(spatial_absorber=False))
    assert in_settings.settings.spatial_absorber is False
    assert _hash(in_settings) == _hash(keyword)
    assert _request_text(in_settings) == _request_text(keyword)
    if kind == "cartesian":
        return
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ours = cast("MemoryOutput", in_settings.run()).planes()
        theirs = cast("MemoryOutput", keyword.run()).planes()
    assert ours[-1].z == theirs[-1].z
    assert np.array_equal(np.asarray(ours[-1].field), np.asarray(theirs[-1].field))
    assigned = _simulation(kind)
    assigned.settings = _settings(spatial_absorber=False)
    assert _hash(assigned) == _hash(keyword)


def _printed_row(simulation: Simulation, key: str) -> str | None:
    """The value a row of ``str(simulation)`` gives, its wrapped lines joined."""
    for name, value in describe(simulation)[1]:
        if name == key:
            return str(value)
    return None


@pytest.mark.parametrize("kind", ["plane_wave", "line"])
def test_printed_transverse_boundary_is_the_summary_s(kind):
    # A line or Cartesian crystal prints its transverse boundary as the run summary
    # states it, before translation and after; the plane wave has none. The two
    # grids share the row's code; the line stands for both.
    simulation = _simulation(kind)
    before = _printed_row(simulation, "transverse boundary")
    if kind == "plane_wave":
        assert before is None
        assert "transverse boundary" not in str(simulation)
        return
    summary = run_summary(
        simulation.translate(),
        simulation.run_request(),
        simulation.metadata(),
        backend="numpy_ref",
        execution={},
        output=MemoryOutput(),
        boundary_check=simulation.settings.boundary_check,
    )
    stated = dict(summary.rows)["transverse boundary"]
    assert before == stated == _printed_row(simulation, "transverse boundary")
    assert stated.startswith("wall or wrap with the safety ramp; not watched")
    assert "transverse boundary" in str(simulation)


def test_a_printed_run_names_its_entrance():
    # The face's model and its outside medium on one row; none without an entrance.
    assert _printed_row(_simulation(), "entrance") is None
    assert _printed_row(_simulation(entrance=_FRESNEL), "entrance") == (
        "fresnel face; outside medium constant index 1"
    )


@pytest.mark.medium
def test_printed_collar_is_resolved_at_translation():
    # A requested collar's rate and design check are what translation resolves: the
    # printed row says so, then gives the summary's once the run is translated.
    settings = _settings(spatial_absorber=SpatialAbsorber())
    simulation = Simulation.from_crystal(
        GRID,
        LineGrid(300e-6, 64, collar_fraction=1.1),  # room for the collar
        MEDIUM,
        ORIENTATION,
        CrystalLaunch.ordinary(_beam("line")),
        thresholds=TEST_THRESHOLDS,
        settings=settings,
        mask_warning=1e-3,  # a test value
        launch_budget=BUDGET,
    )
    assert _printed_row(simulation, "transverse boundary") == (
        "requested collar, rate and design check at translation; safety ramp; not "
        "watched (a crystal run's monitor watches the time window's edges only)"
    )
    simulation.translate()
    after = _printed_row(simulation, "transverse boundary")
    assert after is not None and after.startswith("requested collar, alpha0 ")
    no_ramp = _simulation("line", spatial_absorber=False)
    assert _printed_row(no_ramp, "transverse boundary") == (
        "wall or wrap, no safety ramp; not watched (a crystal run's monitor watches "
        "the time window's edges only)"
    )


# --- one build of the branch tables ------------------------------------------------


@pytest.fixture
def builds(monkeypatch) -> list[int]:
    """Count the branch-table builds, at the launch's and the assembly's import."""
    counted: list[int] = []

    def counting(*arguments, **keywords):
        counted.append(1)
        return branch_tiles(*arguments, **keywords)

    monkeypatch.setattr("solprop.translate.crystal_launch.branch_tiles", counting)
    monkeypatch.setattr("solprop.translate.crystal_assembly.branch_tiles", counting)
    return counted


def _same_problem(ours, theirs) -> None:
    """Every array of the two problems equal to the bit, under the same names."""
    mine, other = _walk_arrays(ours, None), _walk_arrays(theirs, None)
    assert [name for name, _ in mine] == [name for name, _ in other]
    for (name, one), (_, two) in zip(mine, other, strict=True):
        assert (one.dtype, one.shape) == (two.dtype, two.shape), name
        assert one.tobytes() == two.tobytes(), name


# A crash and a resume: a propagation test, 1.4 s.
@pytest.mark.medium
def test_translation_builds_the_branch_tables_once(builds, tmp_path):
    # The tables the launch built at construction are the ones its first translation
    # uses: one build per simulation. A second translation returns the cached
    # problem; a new simulation builds its own; a resume builds the resuming
    # simulation's one, at its construction, and none more.
    simulation = _simulation("line")
    assert len(builds) == 1
    problem = simulation.translate()
    assert len(builds) == 1
    assert simulation.translate() is problem
    assert len(builds) == 1
    other = _simulation("line")
    assert len(builds) == 2
    _same_problem(other.translate(), problem)
    assert len(builds) == 2
    path = tmp_path / "stopped.h5"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", BoundaryWarning)
        with pytest.raises(CrashError):
            _simulation("line").run(path, progress=Interrupt(1))
        assert len(builds) == 3
        resumed = _simulation("line")
        assert len(builds) == 4
        resumed.run(path, resume=True)
    assert len(builds) == 4


def test_the_tables_are_released_after_the_first_translation():
    # Between construction and the first translation the spec's holder keeps the
    # tables; the realised launch the run keeps holds none. The translation takes
    # them, and afterwards nothing but the problem keeps their arrays: the roots,
    # which the problem does not store, are freed.
    simulation = _simulation("line")
    spec = simulation.crystal
    assert spec is not None
    fields = ("state", "removed_share", "condition", "budget", "members")
    fields += ("handed_over", "origin", "axis", "axial_mismatch")
    assert spec.launch_state._fields == fields
    assert not any(isinstance(value, BranchTables) for value in spec.launch_state)
    held = spec.handover._tables  # pyright: ignore[reportPrivateUsage]
    assert held is not None
    roots = weakref.ref(held.k_z)
    field_map = held.field_map
    del held
    problem = simulation.translate()
    gc.collect()
    assert roots() is None
    assert spec.handover.take() is None
    tables = crystal_tables_of(problem.route)
    assert tables is not None and tables.field_map is field_map


def test_a_spec_replaced_by_adopted_settings_still_hands_the_tables_over(builds):
    # Settings that change the transverse boundary replace the spec (through
    # dataclasses.replace): the copy carries the same holder, so its translation
    # takes the tables the launch built.
    simulation = _simulation("line")
    before = simulation.crystal
    simulation.settings = _settings(spatial_absorber=False)
    after = simulation.crystal
    assert before is not None and after is not None and after is not before
    assert after.handover is before.handover
    simulation.translate()
    assert len(builds) == 1
    assert after.handover.take() is None


@pytest.fixture
def failing_once(monkeypatch):
    """Make the route's next assembly raise once; installed by calling the result."""
    failures = [RuntimeError("an assembly made to fail once")]
    assemble = crystal_route.assemble_crystal

    def failing(*arguments, **keywords):
        if failures:
            raise failures.pop()
        return assemble(*arguments, **keywords)

    return lambda: monkeypatch.setattr(crystal_route, "assemble_crystal", failing)


def test_a_failed_translation_gives_the_tables_back(builds, failing_once):
    # A first translation that raises after taking the tables leaves them in the
    # holder: the retry takes them and builds none, and empties the holder.
    failing_once()
    simulation = _simulation("line")
    spec = simulation.crystal
    assert spec is not None
    with pytest.raises(RuntimeError, match="made to fail once"):
        simulation.translate()
    assert spec.handover._tables is not None  # pyright: ignore[reportPrivateUsage]
    simulation.translate()
    assert len(builds) == 1
    assert spec.handover.take() is None


def test_a_failed_translation_of_a_pickled_copy_keeps_its_own_error(
    builds, failing_once
):
    # A pickled copy's holder is empty: its first translation takes nothing, and if
    # it fails, nothing is given back, the original error propagates and the holder
    # stays empty (no TypeError from putting back nothing); the retry builds.
    copy = pickle.loads(pickle.dumps(_simulation("line")))
    failing_once()
    spec = copy.crystal
    assert spec is not None
    with pytest.raises(RuntimeError, match="made to fail once"):
        copy.translate()
    assert spec.handover.take() is None
    copy.translate()
    assert len(builds) == 2


def test_a_pickled_kerr_simulation_keeps_its_coefficient(builds):
    # A pickled simulation of a Kerr medium carries chi3, its source and the
    # thresholds it needs; its translation builds its own tables, which carry the
    # coefficient, to the original's problem bit for bit.
    simulation = _simulation(medium=KERR_MEDIUM, thresholds=KERR_TEST_THRESHOLDS)
    copy = pickle.loads(pickle.dumps(simulation))
    assert copy.crystal is not None
    assert copy.crystal.medium.chi3 == KERR
    assert copy.crystal.medium.chi3_source == KERR_MEDIUM.chi3_source
    assert copy.crystal.thresholds.product_margin == KERR_TEST_THRESHOLDS.product_margin
    copied = copy.translate()
    assert len(builds) == 2
    tables = crystal_tables_of(copied.route)
    assert tables is not None and tables.chi3 == KERR
    _same_problem(copied, simulation.translate())
    assert len(builds) == 2


def test_a_specification_copied_with_another_medium_builds_its_own_tables(builds):
    # dataclasses.replace shares the holder: a copy whose medium was replaced
    # cannot use the tables built for the original's, so it builds its own (for the
    # new medium, as it realises its launch again) and leaves the original's tables
    # to the original, whose translation then builds none. The copy's problem is the
    # one a simulation of the new medium translates to. The new medium's tensor is
    # twice MEDIUM's, so that tables built for the original would differ from the
    # copy's.
    simulation = _simulation()
    spec = simulation.crystal
    assert spec is not None
    other = uniaxial_medium(1.66, 1.55, 2.0 * MEDIUM.d)
    replaced = dataclasses.replace(spec, medium=other)
    assert replaced.handover is spec.handover
    copy = Simulation(
        GRID,
        (),
        (),
        spec.launch,
        settings=simulation.settings,
        configuration=dict(simulation._configuration),  # pyright: ignore[reportPrivateUsage]
        crystal=replaced,
    )
    copied = copy.translate()
    assert len(builds) == 2
    assert spec.handover._tables is not None  # pyright: ignore[reportPrivateUsage]
    original = simulation.translate()
    assert len(builds) == 2
    _same_problem(copied, _simulation(medium=other).translate())
    ours, theirs = crystal_tables_of(copied.route), crystal_tables_of(original.route)
    assert ours is not None and theirs is not None
    assert np.array_equal(ours.d_lab, 2.0 * theirs.d_lab)
    assert np.any(ours.d_lab != 0.0)


def _branches_launched(simulation: Simulation) -> list[bool]:
    """Whether the launch puts any light on the slow and on the fast branch."""
    assert simulation.crystal is not None
    state = simulation.crystal.launch_state.state
    return np.any(state != 0.0, axis=(0, 2)).tolist()


SWAPPED = uniaxial_medium(1.55, 1.66, MEDIUM.d)
"""MEDIUM with its principal indices swapped: its ordinary wave is the fast one."""


# Two runs translated and recorded: 1.5 s.
@pytest.mark.medium
def test_a_specification_copied_with_another_medium_realises_its_launch_again(builds):
    # In MEDIUM the ordinary wave is the slow branch, in SWAPPED the fast one. A
    # specification copied with SWAPPED realises its launch again, on the fast
    # branch, to the very launch a fresh simulation of SWAPPED realises; the two runs
    # have one resume key. The original keeps its launch, and a copy that changes
    # nothing the launch depends on builds nothing.
    source = _simulation()
    spec = source.crystal
    assert spec is not None
    assert len(builds) == 1

    def copied(crystal):
        return Simulation(
            GRID,
            (),
            (),
            spec.launch,
            settings=source.settings,
            configuration=dict(source._configuration),  # pyright: ignore[reportPrivateUsage]
            crystal=crystal,
        )

    unchanged = copied(dataclasses.replace(spec, mask_warning=1e-2))
    assert len(builds) == 1
    assert unchanged.crystal is not None
    assert unchanged.crystal.launch_state is spec.launch_state
    copy = copied(dataclasses.replace(spec, medium=SWAPPED))
    fresh = _simulation(medium=SWAPPED)
    assert _branches_launched(source) == [True, False]
    assert _branches_launched(copy) == _branches_launched(fresh) == [False, True]
    assert copy.crystal is not None and fresh.crystal is not None
    assert np.array_equal(
        copy.crystal.launch_state.state, fresh.crystal.launch_state.state
    )
    assert copy.metadata().configuration_hash() == fresh.metadata().configuration_hash()
    assert spec.launch_state is source.crystal.launch_state  # pyright: ignore[reportOptionalMemberAccess]


def test_replacing_the_entrance_realises_the_launch_again():
    # A copy with another entrance launches and is keyed as a run built with it,
    # even where its caller hands on a configuration that names the old one.
    source, fresh = _entered(), _entered(_FRESNEL)
    spec = source.crystal
    assert spec is not None and fresh.crystal is not None
    copy = Simulation(
        GRID,
        (),
        (),
        spec.launch,
        settings=source.settings,
        configuration=dict(source.metadata().configuration),
        crystal=dataclasses.replace(spec, entrance=_FRESNEL),
    )
    assert copy.crystal is not None
    state = copy.crystal.launch_state.state
    assert np.array_equal(state, fresh.crystal.launch_state.state)
    assert not np.array_equal(state, spec.launch_state.state)
    assert _hash(copy) == _hash(fresh) != _hash(source)


def test_a_copied_specification_keeps_the_budget_as_stated():
    # Stated at 0.0, the budget in force is the grid's rounding share. A copy run on
    # a grid of fewer bins realises its launch with the budget as stated, so its
    # budget in force is that grid's share, as a fresh simulation's on it is, not
    # the original grid's. A copy whose budget was replaced records its own budget
    # in force in its configuration, whatever its caller passed.
    source = _simulation(launch_budget=0.0)
    spec = source.crystal
    assert spec is not None
    small = FieldGrid.from_limits(LENGTH, WAVELENGTH, (5e-7, 2e-6), 4e-14)
    assert small.n_omega < GRID.n_omega

    def copied(grid, crystal):
        return Simulation(
            grid,
            (),
            (),
            spec.launch,
            settings=source.settings,
            configuration=dict(source._configuration),  # pyright: ignore[reportPrivateUsage]
            crystal=crystal,
        )

    moved = copied(small, dataclasses.replace(spec))
    assert moved.crystal is not None
    # The budget in force a fresh simulation on the small grid takes (the launch's
    # rule, max(stated, rounding_share)), compared exactly: the same float.
    assert moved.crystal.launch_budget == rounding_share(
        spec.space.n_columns, small.n_omega
    )
    assert moved.crystal.launch_budget < spec.launch_budget
    relaxed = copied(GRID, dataclasses.replace(spec, launch_budget=1e-3))
    assert relaxed.crystal is not None
    assert relaxed.crystal.launch_budget == 1e-3
    assert relaxed.metadata().configuration["launch_budget"] == 1e-3


# A crash and a refused resume: a propagation test, 1.3 s.
@pytest.mark.medium
def test_a_checkpoint_of_a_run_on_another_launch_is_not_resumed(tmp_path, monkeypatch):
    # A run whose launch was realised on the other branch -- here by swapping the
    # realisation's two branches, everything else the same -- has another resume
    # key, and a fresh run refuses to continue its checkpoint, naming the entry.
    realise = crystal_route.crystal_launch_state

    def on_the_other_branch(*arguments, **keywords):
        realised, tables = realise(*arguments, **keywords)
        return realised._replace(state=realised.state[:, ::-1].copy()), tables

    def run_of_three_planes():
        return _simulation(
            mask_warning=None, boundary_check=None, settings=_settings(n_save=3)
        )

    monkeypatch.setattr(crystal_route, "crystal_launch_state", on_the_other_branch)
    other = run_of_three_planes()
    monkeypatch.undo()
    fresh = run_of_three_planes()
    assert _branches_launched(other) == [False, True]
    assert _branches_launched(fresh) == [True, False]
    assert other.metadata().configuration_hash() != (
        fresh.metadata().configuration_hash()
    )
    path = tmp_path / "other.h5"
    with pytest.raises(CrashError):
        other.run(path, progress=Interrupt(2))
    with pytest.raises(OutputError, match="realised_launch"):
        fresh.run(path, resume=True, progress="none")


# A crash and a refused resume: a propagation test.
@pytest.mark.medium
def test_a_checkpoint_under_another_entrance_model_is_not_resumed(tmp_path):
    # Two runs with one launch, on the branch, whose entrances differ in the model
    # alone: no member crosses the face, so they start from the same state, and only
    # the entrance as stated keeps one from continuing the other's checkpoint.
    def run_of_three_planes(entrance):
        return _simulation(
            entrance=entrance,
            mask_warning=None,
            boundary_check=None,
            settings=_settings(n_save=3),
        )

    path = tmp_path / "other.h5"
    with pytest.raises(CrashError):
        run_of_three_planes(_FRESNEL).run(path, progress=Interrupt(2))
    with pytest.raises(OutputError, match=r"entrance\.model"):
        run_of_three_planes(_REFLECTIONLESS).run(path, resume=True, progress="none")
    resumed = run_of_three_planes(_FRESNEL).run(path, resume=True, progress="none")
    assert resumed.n_saved == 3


def test_a_crystal_specification_defaults_its_internal_fields():
    # The holder, the checked limit and its reason default, so that the public
    # specification can be built without naming the private holder: an empty
    # holder, an unknown limit and a reason that says the check was not made.
    spec = _simulation().crystal
    assert spec is not None
    fields = {field.name: field for field in dataclasses.fields(spec)}
    built = CrystalSpec(
        **{
            name: getattr(spec, name)
            for name in fields
            if name not in {"handover", "memory_limit", "memory_unknown"}
        }
    )
    assert built.handover.take() is None
    assert built.memory_limit is None
    assert "not built by Simulation.from_crystal" in built.memory_unknown


@pytest.mark.parametrize("kind", ["plane_wave", "line"])
def test_a_pickled_simulation_rebuilds_its_tables(kind, builds):
    # A pickled copy does not carry the tables (they are a large, rebuildable cache):
    # its translation builds them again, to the same problem bit for bit, and the
    # original keeps its own for its translation.
    simulation = _simulation(kind)
    copy = pickle.loads(pickle.dumps(simulation))
    assert copy.crystal is not None and copy.crystal.handover.take() is None
    assert len(builds) == 1
    copied = copy.translate()
    assert len(builds) == 2
    _same_problem(copied, simulation.translate())
    assert len(builds) == 2


# --- the memory check before the launch is realised ------------------------------

SMALL_CARTESIAN = FreeGrid(300e-6, 8, 300e-6, 4)
"""An 8 x 4 Cartesian grid: 75 um spacing, so the 60 um beam needs a large budget."""


def _small_cartesian() -> Simulation:
    """The 60 um beam on the 8 x 4 grid; its budget (a test value) admits the clip."""
    return Simulation.from_crystal(
        GRID,
        SMALL_CARTESIAN,
        MEDIUM,
        ORIENTATION,
        CrystalLaunch.ordinary(_beam("cartesian")),
        thresholds=TEST_THRESHOLDS,
        settings=_settings(),
        mask_warning=1e-3,  # a test value
        launch_budget=0.9,  # a test value: the grid clips the beam
    )


LEFT_OUT = frozenset({"split_crossing.buckets"})
"""The problem's per-sample arrays the bound leaves out: the walk-off buckets, 1 B."""


@pytest.mark.parametrize("kind", ["plane_wave", "line", "cartesian"])
def test_construction_memory_counts_what_is_held(kind):
    # Each row of the bound against the nbytes of the arrays it stands for, exactly:
    # the launch's tables and state at construction, the translated problem's arrays
    # and the state the simulation keeps afterwards. The problem's initial field is a
    # copy of the launch state, not a view, so both are held and both are counted.
    simulation = _small_cartesian() if kind == "cartesian" else _simulation(kind)
    spec = simulation.crystal
    assert spec is not None
    state = spec.launch_state.state
    tables = spec.handover._tables  # pyright: ignore[reportPrivateUsage]
    assert tables is not None
    n_columns, _, n_omega = state.shape
    memory = construction_memory(n_columns=n_columns, n_omega=n_omega)
    assert memory.samples == spec.space.n_columns * GRID.n_omega
    construction = dict(memory.construction)
    assert construction["branch tables"] == (
        tables.field_map.nbytes + tables.admitted.nbytes + tables.k_z.nbytes
    )
    assert construction["launch state"] == state.nbytes
    del tables
    problem = simulation.translate()
    arrays = dict(_walk_arrays(problem, None))
    translated = dict(memory.translated)
    measured = {
        "field map": arrays["tables.field_map"].nbytes,
        "sample mask": arrays["tables.admitted"].nbytes,
        "operator": arrays["linear.phi_coefficients"].nbytes
        + arrays["linear.phi_constant"].nbytes,
        "prefactor": arrays["responses.prefactor.coefficients"].nbytes
        + arrays["responses.prefactor_constant"].nbytes,
        "launch state": state.nbytes,
        "initial field": arrays["initial.field0"].nbytes,
    }
    assert translated == measured
    assert not np.shares_memory(arrays["initial.field0"], state)
    assert memory.total == sum(translated.values())
    # Every per-sample array of the problem is a row or named as left out.
    counted = {
        "tables.field_map",
        "tables.admitted",
        "linear.phi_coefficients",
        "linear.phi_constant",
        "responses.prefactor.coefficients",
        "responses.prefactor_constant",
        "initial.field0",
    }
    per_sample = {
        name
        for name, array in arrays.items()
        if array.ndim >= 2 and array.shape[-1] == n_omega and n_columns in array.shape
    }
    assert per_sample == counted | LEFT_OUT


KERR = 5e-22
"""A test value of chi3, m^2/V^2."""

KERR_MEDIUM = uniaxial_medium(1.66, 1.55, MEDIUM.d, chi3=KERR)
"""MEDIUM with a Kerr term."""

EDGE = FieldGrid.from_limits(LENGTH, 1e-6, (5e-7, 2e-6), 1e-13, ffac=4.4)
"""A grid whose fine Nyquist bin is exactly twice its highest active bin (192, 96)."""

ABOVE_EDGE = FieldGrid.from_limits(LENGTH, WAVELENGTH, (5e-7, 2e-6), 48e-15, ffac=4.45)
"""A grid whose fine Nyquist bin is one above twice its highest active bin (81, 40)."""


# The Cartesian build takes 1.2 s: medium tier.
@pytest.mark.parametrize(
    "kind",
    ["plane_wave", "line", pytest.param("cartesian", marks=pytest.mark.medium)],
)
def test_from_crystal_admits_a_kerr_coefficient(kind):
    # SEP 8 section 4.10: a medium with chi3 builds and translates on each kind, its
    # coefficient in the tables, and the run summary names the Kerr term.
    simulation = _simulation(kind, medium=KERR_MEDIUM, thresholds=KERR_TEST_THRESHOLDS)
    tables = crystal_tables_of(simulation.translate().route)
    assert tables is not None
    assert tables.chi3 == KERR_MEDIUM.chi3 == KERR


def test_the_run_summary_names_the_responses_it_holds():
    # The responses row: the isotropic instantaneous Kerr term, named as an
    # approximation, when the run holds one; the chi(2)-only text, unchanged, when
    # not (chi3 None or 0.0).
    def responses(medium) -> str:
        problem = _simulation(
            medium=medium, thresholds=KERR_TEST_THRESHOLDS
        ).translate()
        return crystal_route.responses_text(problem)

    kerr = (
        "χ⁽²⁾ of the crystal's d tensor; isotropic instantaneous Kerr term (an "
        "approximation); no Raman"
    )
    assert responses(KERR_MEDIUM) == kerr
    plain = "χ⁽²⁾ of the crystal's d tensor; no χ⁽³⁾, no Raman"
    assert responses(MEDIUM) == plain == crystal_route.RESPONSES
    assert responses(uniaxial_medium(1.66, 1.55, MEDIUM.d, chi3=0.0)) == plain


def _medium_rows(medium) -> tuple[str | None, str]:
    """The medium row of the printed simulation and of the run summary."""
    simulation = _simulation(medium=medium, thresholds=KERR_TEST_THRESHOLDS)
    summary = run_summary(
        simulation.translate(),
        simulation.run_request(),
        simulation.metadata(),
        backend="numpy_ref",
        execution={},
        output=MemoryOutput(),
        boundary_check=simulation.settings.boundary_check,
    )
    return _printed_row(simulation, "medium"), dict(summary.rows)["medium"]


def test_the_medium_row_without_a_kerr_term_is_the_chi2_text():
    # With chi3 None or 0.0 the row is the chi(2)-only text, unchanged.
    plain = _medium_rows(MEDIUM)
    assert plain[0] == plain[1]
    assert "Kerr" not in plain[1]
    assert _medium_rows(uniaxial_medium(1.66, 1.55, MEDIUM.d, chi3=0.0)) == plain


@pytest.mark.parametrize(("chi3", "printed"), [(KERR, "5e-22"), (-KERR, "-5e-22")])
def test_the_medium_row_states_the_kerr_coefficient_and_its_source(chi3, printed):
    # The printed simulation and the run summary state chi3 in m^2/V^2 with its
    # source, naming the term an approximation, after the chi(2)-only text.
    printed_row, summary_row = _medium_rows(
        uniaxial_medium(1.66, 1.55, MEDIUM.d, chi3=chi3)
    )
    plain = str(_printed_row(_simulation(), "medium"))
    assert "Kerr" not in plain
    expected = (
        f"{plain}; isotropic instantaneous Kerr term (an approximation): chi3 "
        f"{printed} m^2/V^2 (a test chi3)"
    )
    assert printed_row == summary_row == expected


def _on(grid: FieldGrid, medium, kind: str = "plane_wave", **keywords) -> Simulation:
    """A `kind` simulation on `grid` of `medium`."""
    arguments = {
        "thresholds": TEST_THRESHOLDS,
        "settings": _settings(),
        "mask_warning": 1e-3,  # a test value
        "launch_budget": BUDGET,
    }
    arguments.update(keywords)
    return Simulation.from_crystal(
        grid,
        _space(kind),
        medium,
        ORIENTATION,
        CrystalLaunch.ordinary(_beam(kind)),
        **arguments,
    )


@pytest.mark.parametrize("sign", [1.0, -1.0])
@pytest.mark.parametrize("kind", ["plane_wave", "line", "cartesian"])
def test_from_crystal_refuses_kerr_at_the_nyquist_edge(monkeypatch, kind, sign):
    # SEP 8 section 6.7, at construction and before any table: with chi3 of either
    # sign, a fine Nyquist bin at twice the highest active bin is refused by name on
    # every kind; one bin more builds (no Kerr term at equality: the next test).
    kerr = uniaxial_medium(1.66, 1.55, MEDIUM.d, chi3=sign * KERR)
    assert kerr_bins(EDGE) == (192, 96)
    assert kerr_bins(ABOVE_EDGE) == (81, 40)
    realise = crystal_route.crystal_launch_state

    def refused(*_arguments, **_keywords):
        raise AssertionError("a table was built before the refusal")

    monkeypatch.setattr(crystal_route, "crystal_launch_state", refused)
    with pytest.raises(DriverError) as refusal:
        _on(EDGE, kerr, kind, thresholds=KERR_TEST_THRESHOLDS)
    assert refusal.value.parameter == "grid"  # the remedy is the grid's ffac
    message = str(refusal.value)
    for words in (
        "Nyquist bin index 192 is not above twice the highest active bin index, "
        "2 x 96 = 192",
        "ffac of about 4.5 or more",
    ):
        assert words in message, words
    monkeypatch.setattr(crystal_route, "crystal_launch_state", realise)
    _on(ABOVE_EDGE, kerr, kind, thresholds=KERR_TEST_THRESHOLDS).translate()


@pytest.mark.parametrize("chi3", [None, 0.0])
@pytest.mark.parametrize(
    "kind", ["plane_wave", "line", pytest.param("cartesian", marks=pytest.mark.medium)]
)
def test_from_crystal_builds_without_kerr_at_the_nyquist_edge(kind, chi3):
    # 1.3 s each on the Cartesian grid, 0.2 to 0.3 s on the others.
    # SEP 8 section 6.7: without a Kerr term (None or 0.0) the quadratic's rule
    # admits the fine Nyquist bin at twice the highest active bin.
    assert kerr_bins(EDGE) == (192, 96)
    _on(EDGE, uniaxial_medium(1.66, 1.55, MEDIUM.d, chi3=chi3), kind).translate()


@pytest.mark.usefixtures("no_tables")
@pytest.mark.parametrize("sign", [1.0, -1.0])
@pytest.mark.parametrize("kind", ["plane_wave", "line", "cartesian"])
def test_from_crystal_refuses_a_kerr_margin_of_one_half(kind, sign):
    # SEP 8 section 6.7, the one-half rule at construction, before any table: with
    # chi3 of either sign, a margin of 0.5 itself is refused by name on every kind,
    # with the remedy (the box includes its edge, whose column's cube folds onto the
    # opposite edge). The text holds on the plane wave, which has no transverse axis.
    kerr = uniaxial_medium(1.66, 1.55, MEDIUM.d, chi3=sign * KERR)
    with pytest.raises(DriverError) as refusal:
        _simulation(kind, medium=kerr, thresholds=TEST_THRESHOLDS)
    assert refusal.value.parameter == "thresholds"  # the remedy is the margin
    message = str(refusal.value)
    assert TEST_THRESHOLDS.product_margin == 0.5
    assert "product_margin = 0.5" in message
    assert "(the one-half rule, SEP 8 section 6.7;" in message
    assert "below one half, on every kind, the plane wave included" in message
    assert "each transverse axis" not in message
    assert message.endswith("state product_margin < 0.5")


@pytest.mark.parametrize(
    ("chi3", "margin"),
    [
        (KERR, math.nextafter(0.5, 0.0)),
        (None, 0.5),
        (None, 2.0 / 3.0),
        (0.0, 0.5),
        (0.0, 2.0 / 3.0),
    ],
)
def test_from_crystal_admits_the_margins_each_term_allows(chi3, margin):
    # The float below 0.5 with chi3; 0.5 and 2/3 without (None or 0.0).
    thresholds = dataclasses.replace(TEST_THRESHOLDS, product_margin=margin)
    medium = uniaxial_medium(1.66, 1.55, MEDIUM.d, chi3=chi3)
    _simulation(medium=medium, thresholds=thresholds).translate()


# 1.9 s under tracemalloc.
@pytest.mark.medium
def test_construction_memory_is_a_lower_bound_on_the_measured_peak():
    # tracemalloc over construction and the first translation of the 64-sample line.
    # Held at the end: the translated rows (field map and mask, operator, prefactor,
    # the launch state and the problem's copy of it), so the traced current and peak
    # are at least the bound. The peak's upper bound, 20 times, is a loose sanity
    # check (the table build's tiles and the operator's build lie between).
    gc.collect()
    tracemalloc.start()
    try:
        simulation = _simulation("line")
        built, _ = tracemalloc.get_traced_memory()
        problem = simulation.translate()
        current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert problem is not None
    memory = construction_memory(n_columns=LINE.n_columns, n_omega=GRID.n_omega)
    assert built >= sum(size for _, size in memory.construction)
    assert current >= memory.total
    assert memory.total <= peak <= 20 * memory.total


def _no_launch(builds: list[int]) -> None:
    assert builds == [], "the launch was realised before the memory check"


def _checked(n_columns: int):
    """The rows the check counts for these tests' settings: numpy_ref, under the
    crystal row's Runge-Kutta pair (DOPRI5, seven stages), 625 B per sample, and its
    pass's node buffers at the chunk the default budget plans, every node here."""
    assert crystal_planned_chunk(n_columns, GRID.n_to) == n_columns
    return construction_memory(
        n_columns=n_columns,
        n_omega=GRID.n_omega,
        integrator=RungeKutta(),
        n_t=GRID.n_t,
        n_to=GRID.n_to,
        node_chunk=n_columns,
    )


@pytest.fixture
def limit(monkeypatch) -> list[int]:
    """Set the limit the route reads, in bytes; the true one until a value is given."""
    given: list[int] = []
    true = memory_route._memory_limit  # pyright: ignore[reportPrivateUsage]
    monkeypatch.setattr(
        memory_route, "_memory_limit", lambda: given[-1] if given else true()
    )
    return given


@pytest.mark.parametrize("kind", ["plane_wave", "line", "cartesian"])
def test_the_memory_refusal_comes_before_any_table_on_every_kind(builds, limit, kind):
    # One byte below the bound, construction is refused on each kind, naming its
    # samples, before the launch is realised; the check reads only the counts.
    space = _space(kind)
    memory = _checked(space.n_columns)
    limit.append(memory.bound - 1)
    with pytest.raises(DriverError) as refused:
        _simulation(kind)
    _no_launch(builds)
    samples = space.n_columns * GRID.n_omega
    assert f"= {samples} samples" in str(refused.value)
    assert f"({memory.bound} B)" in str(refused.value)


def test_from_crystal_refuses_a_problem_larger_than_the_memory_limit(builds, limit):
    # The 64-sample line holds at least 273 B x 64 x 129 = 2.15 MiB once translated,
    # and numpy_ref's seven-stage march and the record 352 B more per sample, and
    # its pass's node buffers 3 MiB at 64 nodes, 7.92 MiB in all: with a limit of
    # 1 MB it is refused before any table is built, by name, with the backend, the
    # bound, the limit, the sample count and the two largest rows. The plane wave
    # (130 kB) still builds under that limit; with the machine's limit both build.
    limit.append(10**6)
    memory = _checked(64)
    with pytest.raises(DriverError) as refused:
        _simulation("line")
    _no_launch(builds)
    text = str(refused.value)
    for words in (
        f"on backend='numpy_ref' would hold at least 7.92 MiB ({memory.bound} B)",
        "memory limit of 977 KiB (1000000 B;",
        f"64 columns x {GRID.n_omega} frequency bins = {64 * GRID.n_omega} samples",
        "node buffers (64 nodes) (3 MiB), stepper registers 288 B per sample "
        "(2.27 MiB)",
        f"Of it, 2.15 MiB ({memory.total} B) is held once the run is translated",
        "lower bound",
    ):
        assert words in text, words
    _simulation("plane_wave")
    assert len(builds) == 1
    limit.clear()
    _simulation("line")
    assert len(builds) == 2


@pytest.mark.parametrize("fields", ["none", "all"])
def test_the_memory_check_admits_a_bound_equal_to_the_limit(builds, limit, fields):
    # The threshold, pinned: a limit one byte below the 64-sample line's bound is
    # refused, a limit equal to it builds (no slack factor, no strict inequality),
    # whether or not the settings keep fields: construction counts no output.
    memory = _checked(64)
    threshold = memory.bound
    settings = _settings(fields=fields)
    limit.append(threshold - 1)
    with pytest.raises(DriverError, match=f"memory limit of .* \\({threshold - 1} B;"):
        _simulation("line", settings=settings)
    _no_launch(builds)
    limit.append(threshold)
    simulation = _simulation("line", settings=settings)
    assert len(builds) == 1
    assert simulation.crystal is not None
    assert simulation.crystal.memory_limit == threshold


def test_the_memory_refusal_counts_one_column_in_the_singular(limit):
    # The plane wave's refusal says "1 column", not "1 columns".
    limit.append(1)
    with pytest.raises(DriverError, match=f"on 1 column x {GRID.n_omega} frequency"):
        _simulation("plane_wave")


def test_the_report_prints_the_limit_construction_checked(limit):
    # The limit is read once, at construction, and kept: a limit that changes
    # afterwards is not the one the report prints.
    memory = _checked(64)
    limit.append(memory.bound + 2**20)
    simulation = _simulation("line")
    limit.append(2**40)
    report = simulation.crystal_report()
    assert report.memory_limit == memory.bound + 2**20
    assert report.memory_unknown == ""


@pytest.mark.parametrize("returned", [0, -1])
def test_a_limit_of_zero_or_less_is_unknown_and_skips_the_check(
    builds, limit, returned
):
    # SLURM's --mem=0, or SLURM_MEM_PER_CPU with an empty CPU slice, makes the limit
    # function return 0: an unknown limit, not a machine with no memory. The check
    # is skipped, the run builds, and the report says why the limit is unknown.
    limit.append(returned)
    simulation = _simulation("plane_wave")
    assert len(builds) == 1
    report = simulation.crystal_report()
    assert report.memory_limit is None
    assert report.memory_unknown == f"the memory query returned {returned} B"
    flat = " ".join(str(report).split())
    assert (
        f"(limit unknown: the memory query returned {returned} B, and construction "
        "did not check it)" in flat
    )


def test_a_malformed_cpu_slice_variable_makes_the_limit_unknown(monkeypatch, builds):
    # With SLURM_MEM_PER_CPU set the limit function counts the instance's CPUs, and
    # a malformed SOLPROP_SCAN_CPU_OFFSET raises DriverError there: an environment
    # problem of the memory query, treated as an unknown limit, as the operating
    # system refusing the query is.
    monkeypatch.setenv("SLURM_MEM_PER_CPU", "1024")
    monkeypatch.setenv("SOLPROP_SCAN_CPU_OFFSET", "x")
    with pytest.raises(DriverError, match="SOLPROP_SCAN_CPU_OFFSET='x'"):
        pool.memory_limit()
    simulation = _simulation("plane_wave")
    assert len(builds) == 1
    report = simulation.crystal_report()
    assert report.memory_limit is None
    assert report.memory_unknown == (
        "the memory query failed (SOLPROP_SCAN_CPU_OFFSET='x' is not an integer)"
    )


def test_from_crystal_skips_the_check_when_the_limit_is_unknown(monkeypatch, builds):
    # The pool's limit function raising ExecutorError (the operating system refused
    # the query): the route's call of it catches that, construction skips the check
    # and builds, and the report says the limit is unknown.
    def refused() -> int:
        raise ExecutorError("the operating system refused the physical memory query")

    monkeypatch.setattr(pool, "memory_limit", refused)
    simulation = _simulation("line")
    assert len(builds) == 1
    report = simulation.crystal_report()
    assert report.memory_limit is None
    assert report.memory == _checked(64).bound
    flat = " ".join(str(report).split())
    assert report.memory_unknown == (
        "the memory query failed (the operating system refused the physical memory "
        "query)"
    )
    assert (
        "memory: holds at least 7.92 MiB (limit unknown: the memory query failed (the "
        "operating system refused the physical memory query), and construction did "
        "not check it)" in flat
    )


# The output's fields: counted at the run, by the output it is given.


def _with_output(n_columns: int, planes: int) -> int:
    """The bound of :func:`_checked` and `planes` of the output's fields, bytes."""
    memory = _checked(n_columns)
    return memory.bound + 32 * planes * memory.samples


def test_construction_counts_no_output_and_the_run_counts_the_one_it_is_given(
    monkeypatch, builds, limit, tmp_path
):
    # Construction does not know the output: it counts the bound alone, for settings
    # that keep every field too. Between the bound and the bound with one plane, a
    # run keeping fields='all' builds, and its settings can be assigned to one that
    # keeps none; the start of the run refuses it, before any backend is selected,
    # with a MemoryOutput (its two kept planes) and with a file (the plane it is
    # writing). Keeping no field, the run is admitted with either.
    bound, plane = _checked(64).bound, 32 * 64 * GRID.n_omega
    limit.append(bound + plane // 2)
    simulation = _simulation("line", settings=_settings(fields="all"))
    assert len(builds) == 1
    quiet = _simulation("line", settings=_settings(fields="none"))
    quiet.settings = dataclasses.replace(quiet.settings, fields="all")
    _no_backend(monkeypatch)
    with pytest.raises(DriverError) as refused:
        simulation.run(MemoryOutput())
    text = " ".join(str(refused.value).split())
    for words in (
        f"its arrays fit: at least 7.92 MiB ({bound} B)",
        "its output does not",
        "2 of 2 saved planes keep their field and the in-memory output (MemoryOutput) "
        "holds every one to the end of the run",
        f"64 B per sample, 516 KiB ({2 * plane} B)",
        "or write to a file",
    ):
        assert words in text, words
    with pytest.raises(DriverError) as refused:
        simulation.run(tmp_path / "run.h5")
    text = " ".join(str(refused.value).split())
    for words in (
        "its output does not",
        "holds one plane at a time, the plane it is writing",
        f"32 B per sample, 258 KiB ({plane} B), 8.17 MiB ({bound + plane} B) in all",
        "keep no field (fields='none')",
    ):
        assert words in text, words
    simulation.settings = dataclasses.replace(simulation.settings, fields="none")
    for output in (MemoryOutput(), tmp_path / "none.h5"):
        with pytest.raises(AssertionError, match="a backend was selected"):
            simulation.run(output)


def test_a_run_whose_limit_is_unknown_is_not_counted_at_the_run(
    monkeypatch, builds, limit
):
    # A limit query returning 0 leaves the limit unknown: construction does not
    # check it, and neither does the start of the run, even for settings keeping
    # every field in a MemoryOutput; the run goes on to select its backend.
    limit.append(0)
    simulation = _simulation("line", settings=_settings(fields="all"))
    assert len(builds) == 1
    assert simulation.crystal is not None
    assert simulation.crystal.memory_limit is None
    _no_backend(monkeypatch)
    with pytest.raises(AssertionError, match="a backend was selected"):
        simulation.run(MemoryOutput())


def test_the_run_s_refusal_names_a_backend_left_at_auto(monkeypatch, builds, limit):
    # Settings left at backend="auto" (resolved to the reference here, so the bound
    # is the reference's) and keeping every field: the run's refusal for its
    # output's fields names the backend as given and what it resolves to.
    monkeypatch.setattr(
        "solprop.driver.settings.resolve_name",
        lambda name="auto": "numpy_ref" if name == "auto" else name,
    )
    settings = _settings(backend="auto", fields="all")
    assert settings.backend == "numpy_ref"
    assert not settings.backend_named
    bound, plane = _checked(64).bound, 32 * 64 * GRID.n_omega
    limit.append(bound + plane // 2)
    simulation = _simulation("line", settings=settings)
    assert len(builds) == 1
    _no_backend(monkeypatch)
    with pytest.raises(DriverError) as refused:
        simulation.run(MemoryOutput())
    text = " ".join(str(refused.value).split())
    assert text.startswith(
        "the crystal run on backend='auto', which resolves to numpy_ref, would "
        "exceed this machine's memory limit"
    ), text
    assert f"its arrays fit: at least 7.92 MiB ({bound} B)" in text


def _many_planes() -> Simulation:
    """The line, saving and keeping the field at 9 planes, one per step."""
    return _simulation("line", settings=_settings(n_save=STEPS + 1))


def _no_backend(monkeypatch) -> None:
    """Fail if a backend is selected: a run-stage refusal comes before it."""

    def selected(*_args, **_kwargs):
        raise AssertionError("a backend was selected before the refusal")

    monkeypatch.setattr("solprop.driver.simulation.select", selected)


# Two runs of the line: a propagation test, 1.6 s.
@pytest.mark.medium
def test_the_run_refuses_an_in_memory_output_and_admits_a_file(
    monkeypatch, limit, tmp_path
):
    # Between the bound with one plane and with nine, construction admits the run,
    # as it admits any whose bound fits; the run then knows its output. A
    # MemoryOutput holds all nine kept planes to the end of the run and is refused,
    # by name, before any backend is selected; a file holds one plane at a time and
    # the same run, at the same limit, completes.
    limit.append(_with_output(64, 4))
    simulation = _many_planes()
    with monkeypatch.context() as patched:
        _no_backend(patched)
        with pytest.raises(DriverError) as refused:
            simulation.run()
    text = " ".join(str(refused.value).split())
    bound, plane = _checked(64).bound, 32 * 64 * GRID.n_omega
    for words in (
        "the crystal run on backend='numpy_ref'",
        f"its arrays fit: at least 7.92 MiB ({bound} B)",
        "its output does not",
        "9 of 9 saved planes keep their field",
        "the in-memory output (MemoryOutput) holds every one to the end of the run",
        f"288 B per sample, 2.27 MiB ({9 * plane} B), 10.2 MiB "
        f"({bound + 9 * plane} B) in all",
        f"memory limit of 8.93 MiB ({limit[-1]} B;",
        "keep fewer fields (fields='planes' or 'none')",
        "or write to a file",
    ):
        assert words in text, words
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", BoundaryWarning)
        output = simulation.run(tmp_path / "run.h5")
    assert output.n_saved == STEPS + 1


def _count_holds(monkeypatch) -> list[int]:
    """Record the planes of field the run stage counts for each run's output."""
    counted: list[int] = []
    hold = memory_route._run_hold  # pyright: ignore[reportPrivateUsage]

    def counting(*arguments, **keywords):
        held = hold(*arguments, **keywords)
        counted.append(held.planes)
        return held

    monkeypatch.setattr(memory_route, "_run_hold", counting)
    return counted


class _OptedOut(MemoryOutput):
    """A memory store that does not vouch for the exported path."""

    _takes_exports = False


class _OwnSave(MemoryOutput):
    """A memory store whose own save keeps what it chooses, as a scan's capture."""

    def save(self, plane):
        super().save(plane)


def test_a_store_that_takes_no_exports_is_counted_by_what_it_holds(monkeypatch, limit):
    # A MemoryOutput that does not take exports is given each kept field as a new
    # array, which it copies into its own row: at the last plane it holds the nine
    # rows and the plane being written, ten planes. A store with a save of its own
    # keeps what its code chooses, unknown here: the plane being written, one plane,
    # is what it certainly holds.
    limit.append(_with_output(64, 9) + 16 * 64 * GRID.n_omega)
    simulation = _many_planes()
    counted = _count_holds(monkeypatch)
    _no_backend(monkeypatch)
    plane = 32 * 64 * GRID.n_omega
    assert _OptedOut().takes_exports is False
    with pytest.raises(DriverError) as refused:
        simulation.run(_OptedOut())
    text = " ".join(str(refused.value).split())
    assert "_OptedOut, a MemoryOutput that does not take exported fields" in text
    assert "and the plane being written" in text
    assert f"320 B per sample, 2.52 MiB ({10 * plane} B)" in text
    assert counted == [10]
    for admitted, planes in ((MemoryOutput(), 9), (_OwnSave(), 1)):
        with pytest.raises(AssertionError, match="a backend was selected"):
            simulation.run(admitted)
        assert counted[-1] == planes


@pytest.mark.parametrize("backend", ["numpy_ref", "native"])
@pytest.mark.parametrize("nodes", [1, 3, 10])
def test_the_node_rows_follow_the_settings_node_budget(backend, nodes):
    # Under a node budget of a few nodes' bytes, the route counts the node rows at
    # the chunk the backend plans from the translated problem, not at every node.
    simulation = _simulation("line")
    simulation.settings = dataclasses.replace(
        simulation.settings,
        backend=backend,
        node_budget=nodes * crystal_node_bytes(GRID.n_to),
    )
    memory = memory_route._construction_memory(  # pyright: ignore[reportPrivateUsage]
        LINE, GRID, simulation.settings
    )
    plan = plan_node_chunk(
        simulation.translate(), simulation.settings.execution_options()
    )
    assert plan.chunk == nodes
    count = "1 node" if nodes == 1 else f"{nodes} nodes"
    named = [name for name, _ in memory.run if name.startswith("node")]
    assert named and all(name.endswith(f"({count})") for name in named), named


@pytest.mark.parametrize("build", ["absent", "without the function", "stale"])
def test_the_node_buffers_count_the_chunk_without_native_s_decision(monkeypatch, build):
    # Where native cannot say how many nodes its pass holds buffers for, the check
    # counts the whole chunk, the most it can hold: the package absent, a package
    # older than the function, and one whose extension lacks what the function calls.
    package = types.ModuleType("solprop_native")
    device = types.ModuleType("solprop_native._device")
    if build == "stale":

        def crystal_host_nodes(*_extents: int) -> int:
            msg = "module 'solprop_native._core' has no attribute"
            raise AttributeError(msg)

        vars(device)["crystal_host_nodes"] = crystal_host_nodes
    absent = build == "absent"
    monkeypatch.setitem(sys.modules, "solprop_native", None if absent else package)
    monkeypatch.setitem(
        sys.modules, "solprop_native._device", None if absent else device
    )
    held = memory_route._native_host_nodes(64, GRID, 48)  # pyright: ignore[reportPrivateUsage]
    assert held == 48


def _line_builder(point: ScanPoint) -> Simulation:
    """The 64-column line as a scan's builder returns it, keeping every field."""
    return _simulation("line")


def _threaded_builder(point: ScanPoint) -> Simulation:
    """The line of :func:`_line_builder`, built in a thread pool of its own."""
    with ThreadPoolExecutor(max_workers=1) as threads:
        return threads.submit(_simulation, "line").result()


def _scan(builder, path, **keywords):
    """Run the one-point scan of the line with `builder`, quietly."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", BoundaryWarning)
        return run_scan(
            Scan("crystal", phase=[0.0]),
            builder,
            output=path,
            progress="none",
            **keywords,
        )


def _scan_error(result) -> str:
    """The first point's error, on one line."""
    return " ".join(str(result.point(0)["error"]).split())


_SCAN_REMEDY = (
    "keep fewer fields in the scan (run_scan's fields='planes' with fewer "
    "field_planes, or fields='none'), or reductions that read no field, or use "
    "fewer transverse columns or frequency bins"
)
"""The remedy of a scan's point refused for its capture's fields."""


# Scans of the line: propagation tests, about 4 s.
@pytest.mark.medium
def test_a_point_of_a_scan_is_counted_by_what_the_scan_s_capture_holds(limit, tmp_path):
    # A scan's builder keeps fields='all', but the scan keeps what run_scan asks
    # for. Construction counts no output; the point's run counts what the capture
    # holds: a copy of each plane it selects and the plane being written, or, where
    # it selects none but the run keeps fields for a reduction, the plane being
    # written alone. The refusals give remedies the scan admits.
    memory = _checked(64)
    plane = 32 * memory.samples
    limit.append(memory.bound + plane // 2)
    assert _scan(_line_builder, tmp_path / "none.h5").status.tolist() == ["done"]
    every = _scan(_line_builder, tmp_path / "all.h5", fields="all")
    assert every.status.tolist() == ["failed"]
    text = _scan_error(every)
    for words in (
        f"its arrays fit: at least 7.92 MiB ({memory.bound} B)",
        "2 of 2 saved planes keep their field and the scan's capture keeps a copy of "
        "the 2 planes it selects and holds the plane being written, 96 B per sample",
        _SCAN_REMEDY,
    ):
        assert words in text, words
    for forbidden in ("write to a file", "SimulationSettings", "keep no field"):
        assert forbidden not in text, forbidden
    # Between one plane and two: a reduction that reads every field spools the run,
    # one plane at a time, and the scan completes; one selected plane is two.
    limit.append(memory.bound + 3 * plane // 2)
    reading = scans.custom("total", lambda output: np.zeros(1), (1,), "1")
    spooled = _scan(_line_builder, tmp_path / "spooled.h5", reductions=[reading])
    assert spooled.status.tolist() == ["done"]
    last = _scan(
        _line_builder, tmp_path / "last.h5", fields="planes", field_planes=[-1]
    )
    assert last.status.tolist() == ["failed"]
    assert (
        "1 of 2 saved planes keeps its field and the scan's capture keeps a copy of "
        "the 1 plane it selects and holds the plane being written, 64 B per sample"
    ) in _scan_error(last)


# A scan of the line: a propagation test, about 1 s.
@pytest.mark.medium
def test_a_point_built_in_a_thread_of_the_builder_s_own_is_counted_by_the_scan(
    limit, tmp_path
):
    # A builder may construct its simulation in a thread pool of its own, outside
    # anything the scan's thread sets: construction counts the bound alone wherever
    # it runs, and the statistics-only scan, which keeps no field, completes half a
    # plane above the bound.
    memory = _checked(64)
    limit.append(memory.bound + 16 * memory.samples)
    scan = _scan(_threaded_builder, tmp_path / "threaded.h5")
    assert scan.status.tolist() == ["done"], _scan_error(scan)


# A scan and two runs of the line: propagation tests, about 3 s.
@pytest.mark.medium
def test_a_simulation_a_scan_built_is_counted_as_any_when_run_directly(limit, tmp_path):
    # A builder may cache its simulation. Run directly after the scan, its output
    # is counted as any run's: a MemoryOutput by its kept planes, refused with the
    # direct run's remedy, and a file by one plane, admitted.
    memory = _checked(64)
    plane = 32 * memory.samples
    limit.append(memory.bound + 3 * plane // 2)
    cache: list[Simulation] = []

    def caching(point: ScanPoint) -> Simulation:
        if not cache:
            cache.append(_simulation("line"))
        return cache[0]

    assert _scan(caching, tmp_path / "scan.h5").status.tolist() == ["done"]
    simulation = cache[0]
    with pytest.raises(DriverError) as refused:
        simulation.run()
    text = " ".join(str(refused.value).split())
    assert "the in-memory output (MemoryOutput) holds every one" in text
    assert "run_scan" not in text
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", BoundaryWarning)
        assert simulation.run(tmp_path / "direct.h5").n_saved == 2


# A run, a crash and a resume of the plane wave: a propagation test.
@pytest.mark.medium
def test_a_resumed_run_counts_the_planes_it_has_left(monkeypatch, limit, tmp_path):
    # The run keeps the field of saved plane 1 of 0, 1, 2. Fresh, the file is
    # counted with one plane, admitted a plane above the bound; resumed after plane
    # 1, no plane left keeps its field, the file is counted with none, and the run
    # is admitted at a limit equal to the bound.
    counted = _count_holds(monkeypatch)
    settings = _settings(n_save=3, fields="planes", field_planes=(1,))
    memory = memory_route._construction_memory(  # pyright: ignore[reportPrivateUsage]
        PlaneWaveGrid(), GRID, _simulation(settings=settings).settings
    )
    path = tmp_path / "stopped.h5"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", BoundaryWarning)
        limit.append(memory.bound + memory.plane)
        with pytest.raises(CrashError):
            _simulation(settings=settings).run(path, progress=Interrupt(2))
        limit.append(memory.bound)
        resumed = _simulation(settings=settings)
        assert resumed.crystal is not None
        assert resumed.crystal.memory_limit == memory.bound
        resumed.run(path, resume=True)
    assert counted == [1, 0]


def test_a_plane_wave_run_with_a_kerr_term_completes():
    # A smoke run (V-K1 and the rows of SEP 8 section 7 are tested elsewhere): a
    # plane-wave run of 8 fixed steps with chi3 completes, keeps its energy to a
    # loose bound and differs from the run without the term. Both terms conserve
    # energy (SEP 8 section 4.4) and no temporal absorber acts, so what moves the
    # energy is the fixed-step march's error: measured 2.2e-7 with and without the
    # term, against a bound of 1e-6. The Kerr term changes the final field by 7.4e-4
    # of its norm (asserted above 1e-4, far above rounding).
    runs = {}
    for name, medium in (("kerr", KERR_MEDIUM), ("none", MEDIUM)):
        simulation = _simulation(
            medium=medium, thresholds=KERR_TEST_THRESHOLDS, absorber=False
        )
        launched = _launched_energy(simulation)
        with warnings.catch_warnings():
            # The boundary check reports the pulse's tails at the window's edges.
            warnings.simplefilter("ignore", BoundaryWarning)
            planes = cast("MemoryOutput", simulation.run()).planes()
        field = np.asarray(planes[-1].field)
        weights = np.asarray(PlaneWaveGrid().spectral_weights)[:, None, None]
        temporal = fourier.energy_weights(GRID.n_omega, GRID.dt, kind="field")
        energy = (
            0.5
            * EPS0
            * C
            * math.fsum((weights * temporal * np.abs(field) ** 2).ravel())
        )
        assert abs(energy / launched - 1.0) <= 1e-6, name
        runs[name] = field
    change = np.linalg.norm(runs["kerr"] - runs["none"]) / np.linalg.norm(runs["none"])
    assert change > 1e-4


@pytest.mark.medium
def test_a_band_weight_on_every_active_bin_runs_as_rtol_times_the_weight():
    # The controller's per-bin scale is rtol * w * max(|y|, |y_new|) + atol
    # (weighted_norm_scale); with w on every bin the norm scores and atol 0 it is the
    # weak scale of rtol * w, bin by bin the same product, so an adaptive Kerr run
    # takes exactly the steps of an unweighted run at rtol * w: the same count, the
    # same z and the same norms, bit for bit. The weights come from band_weights over
    # the active band's wavelengths (test values: rtol 1e-4, w 1e-2).
    rtol, weight = 1e-4, 1e-2
    active = np.asarray(GRID.omega)[GRID.active_mask]
    band = (
        2.0 * math.pi * C / float(active.max()),
        2.0 * math.pi * C / float(active.min()),
    )
    weights = band_weights(GRID, [band], weight)
    assert np.all(weights[GRID.active_mask] == weight)
    histories = []
    for controller in (
        PIController(rtol=rtol, atol=0.0, weights=weights),
        PIController(rtol=rtol * weight, atol=0.0),
        PIController(rtol=rtol, atol=0.0),
    ):
        simulation = _simulation(
            medium=KERR_MEDIUM,
            thresholds=KERR_TEST_THRESHOLDS,
            settings=_settings(
                controller=controller,
                schedule=None,
                dz_init=LENGTH / 50,
                dz_max=LENGTH,
            ),
        )
        with warnings.catch_warnings():
            # The boundary check reports the pulse's tails at the window's edges.
            warnings.simplefilter("ignore", BoundaryWarning)
            output = cast("MemoryOutput", simulation.run())
        histories.append(
            {
                name: np.asarray(output[f"step_history/{name}"])
                for name in ("z", "h", "norm")
            }
        )
    weighted, plain, loose = histories
    # Not vacuous: the weight changes the march (measured 22 steps against 20 at
    # rtol alone).
    assert weighted["z"].size > loose["z"].size
    # Equal to the bit because the controller forms rtol * w * m left to right, so a
    # weight w on every bin is the tolerance rtol * w in the same floating-point
    # products; a reordered product, rtol * (w * m), would move the histories by
    # an ulp, which is not what this checks.
    for name in ("z", "h", "norm"):
        assert np.array_equal(weighted[name], plain[name]), name


# ------------------------------------------------------------- a launch from outside


def test_launch_text_says_what_is_rescaled():
    # Beams are rescaled to their requests; a sampled field is launched as given.
    pulse = _beam("plane_wave")
    outside = CrystalLaunch.external(pulse, angle=(0.0, 0.0), polarisation="p")
    sampled = CrystalLaunch.sampled(fields=np.ones((1, 2, 4)), convention="optics")
    text = launch_text(outside, "J/m^2", BUDGET)
    assert text.startswith(f"from outside at (0.0, 0.0) rad, 'p': {pulse!r}; energies")
    assert "each member rescaled to its request" in text
    text = launch_text(outside + sampled, "J/m^2", BUDGET)
    assert "; sampled fields in the optics convention, as given" in text
    assert "each member rescaled" not in text
    assert "each beam rescaled to its request and no sampled field" in text


def _second_harmonic(
    theta: float, polarisation: Literal["s", "p"], index: float = 1.0
) -> tuple[float, float]:
    """The second harmonic's energy after 20 um of a d_zzz crystal, J/m.

    And the centroid of the launched state in stored k_x at the bin nearest the
    carrier, over that bin's vacuum wavenumber.

    Constant indices (1.6, 1.5), the optic axis along the laboratory y, and one
    tensor element, d_zzz = 1 pm/V (principal d_11, principal axis 1 along z). A
    50 fs, 1 mJ/m pulse of waist 10 um enters at `theta` from a medium of `index`.
    """
    length, steps = 20e-6, 4
    tensor = np.zeros((3, 6))
    tensor[0, 0] = 1e-12
    grid = FieldGrid.from_limits(length, 800e-9, (330e-9, 1.3e-6), 300e-15)
    space = LineGrid(40e-6, 512)
    pulse = GaussianPulse(wavelength=800e-9, fwhm=50e-15, energy=1e-3)
    simulation = Simulation.from_crystal(
        grid,
        space,
        uniaxial_medium(1.6, 1.5, tensor),
        CrystalOrientation(np.array([[0.0, 1, 0], [0, 0, 1], [1, 0, 0]])),
        CrystalLaunch.external(
            SpatialPulse(pulse, 10e-6), angle=(theta, 0.0), polarisation=polarisation
        ),
        entrance=Face(SpatialMedium(material=complex(index)), "reflectionless"),
        # Test values: a cone of 58 deg inside, which the sign gauge admits.
        thresholds=dataclasses.replace(TEST_THRESHOLDS, cutoff_fraction=0.85),
        settings=_settings(
            schedule=FixedSchedule.uniform(0.0, length, length / steps),
            dz_init=length / steps,
            dz_max=length / steps,
        ),
        mask_warning=None,
        frame=CrystalFrame.branch("ordinary", wavelength=800e-9),
        absorber=False,
        spatial_absorber=False,
        launch_budget=BUDGET,
    )
    output = cast("MemoryOutput", simulation.run(progress="none"))
    harmonic = np.asarray(grid.omega) > 3.0 * math.pi * C / 800e-9
    energy = equal_flux_energy(np.asarray(output.planes()[-1].field), grid, space)
    assert simulation.crystal is not None
    omega = np.asarray(grid.omega)
    carrier = int(np.argmin(np.abs(omega - 2.0 * math.pi * C / 800e-9)))
    weight = np.sum(
        np.abs(simulation.crystal.launch_state.state[:, :, carrier]) ** 2, axis=1
    )
    centroid = float(np.sum(weight * np.asarray(space.k_x)) / np.sum(weight))
    return float(np.sum(energy[:, harmonic])), centroid * C / float(omega[carrier])


@pytest.mark.medium
def test_second_harmonic_driven_through_e_z_alone():
    # V6: with the optic axis along y a p wave in the x-z plane is ordinary at every
    # angle, and only its E_z drives d_zzz. Undepleted and phase-matched (constant
    # index, q_2 = 2 q_1): U_2 = (2 / (eps0 c)) kappa^2 L^2 U_1^2 R_x R_t, with
    # kappa = (omega_2 / 2c) d |e_z|^3, |e_z| = sin(t) / sqrt(n cos(t)) at the
    # internal angle t (sin(t) = n_a sin(theta) / n from an outside index n_a),
    # R_x = cos(theta) / (w sqrt(pi)) of the footprint and
    # R_t = sqrt(2 ln 2 / pi) / fwhm of the pulse. The closed form leaves out the
    # beam's angular spread. At small angles, where |e_z| goes as q_x, averaging over a
    # Gaussian's plane waves adds 5.5 / (q_x w)^2, q_x = n_a (omega / c) sin(theta):
    # 1.0, 0.28 and 0.35 %. The tolerances are about one and a half times that; the
    # run was 0.87, 0.11 and 0.28 % above the closed form when written.
    omega = 2.0 * math.pi * C / 800e-9
    for theta, index, tolerance in (
        (0.3, 1.0, 0.015),
        (0.6, 1.0, 0.004),
        (0.4, 1.3, 0.006),
    ):
        internal = math.asin(index * math.sin(theta) / 1.6)
        e_z = math.sin(internal) / math.sqrt(1.6 * math.cos(internal))
        kappa = omega / C * 1e-12 * e_z**3
        r_x = math.cos(theta) / (10e-6 * math.sqrt(math.pi))
        r_t = math.sqrt(2.0 * math.log(2.0) / math.pi) / 50e-15
        expected = 2.0 / (EPS0 * C) * (kappa * 20e-6 * 1e-3) ** 2 * r_x * r_t
        energy, centroid = _second_harmonic(theta, "p", index)
        assert energy == pytest.approx(expected, rel=tolerance)
        # A positive tilt lies at physical q_x > 0, stored k_x < 0, and the face keeps
        # q_x = n_a (omega / c) sin(theta); off it by the angular spread, (1 / (k w))^2.
        assert centroid < 0.0
        assert centroid == pytest.approx(-index * math.sin(theta), rel=1e-3)
    # s lies along y: no E_z, so nothing beyond the fundamental's own spectral tail in
    # the harmonic's band (8.4e-24 J/m when written).
    assert _second_harmonic(0.6, "s")[0] < 1e-20
