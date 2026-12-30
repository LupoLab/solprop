# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""A crystal run read outside the crystal, through its exit face (SEP 62 section 4.6).

The checks of SEP 62 section 7 on the exit side: V4 and V5 (the grid's exit against the
4 x 4 systems, the reflected energy included), V7 (total reflection) and V18 (grazing
light), each on a state placed on the grid by hand; then the plane itself, its
reference, position, energy and account, on short runs of a crystal with no tensor,
whose field is known in closed form; and V12, light that leaves the crystal and travels
on, with the far-field and slit readings outside.
"""

import dataclasses
import functools
import itertools
import math
import tracemalloc
from typing import cast

import numpy as np
import pytest
from optmat.solid.models.registry import default_model
from scipy.spatial.transform import Rotation

from backends.test_crystal_rows import (
    _SFG_INDEX,
    _SFG_OMEGA,
    _sfg_bands,
    _sfg_moments,
    _sfg_momentum_bound,
    _sfg_simulation,
)
from builders import biaxial_medium, grid_at, uniaxial_medium
from crystal.test_crystal_face import _full_basis
from crystal_route_cases import THRESHOLDS
from runtime_types import unchecked
from solprop import fourier
from solprop._display import engineering
from solprop.constants import EPS0, C
from solprop.coupling import (
    Aperture,
    Attenuator,
    CouplingModel,
    FieldPlane,
    FreeSpace,
    PlanarInterface,
    couple,
    transport,
)
from solprop.crystal import (
    CrystalFrame,
    CrystalLaunch,
    CrystalMedium,
    CrystalOrientation,
)
from solprop.crystal.face import Face
from solprop.driver import Simulation, SimulationSettings
from solprop.exceptions import (
    CouplingError,
    OutputError,
    ProcessingError,
    TranslationError,
)
from solprop.grid import (
    EnvelopeGrid,
    FieldGrid,
    FreeGrid,
    LineGrid,
    PlaneWaveGrid,
    TimeGrid,
)
from solprop.output import HDF5Output, MemoryOutput, open_file
from solprop.physdata import Mixture, OptmatGlass
from solprop.processing import (
    example_output,
    field_plane,
    load_field_plane,
    save_field_plane,
)
from solprop.processing._examples import example_crystal_output
from solprop.processing.axes import grid_of
from solprop.processing.crystal_exit import _duration, _round_trip, crystal_exit
from solprop.pulses import GaussianPulse, PulseSum, SpatialPulse
from solprop.spatial import SpatialMedium
from solprop.stepper import FixedSchedule, PIController
from solprop.translate import crystal_face
from solprop.translate.crystal import BranchTables, branch_tiles, crystal_columns
from solprop.translate.crystal_face import (
    active_bins,
    apply_exit,
    sp_to_transverse,
    transverse_to_sp,
)
from translate.test_crystal_external import _stepped

AIR = SpatialMedium(material=1.0 + 0j)
"""A dispersionless outside medium of index 1."""

GRID = FieldGrid.from_limits(1e-3, 800e-9, (500e-9, 1.6e-6), 100e-15)

SMALL = FreeGrid(3e-6, 16, 2.4e-6, 8)
"""Columns to beyond grazing in air, off both principal planes."""

AXIS_Y = CrystalOrientation(np.array([[0.0, 1, 0], [0, 0, 1], [1, 0, 0]]))
"""The optic axis along the laboratory y, outside the cone of `WIDE`."""

WIDE = dataclasses.replace(THRESHOLDS, cutoff_fraction=0.85)
"""Test values: a cone of 58 deg inside, beyond total reflection into air at 39 deg."""

BBO = CrystalMedium.uniaxial(
    ordinary=OptmatGlass.from_model(default_model("BBO", axis="o")),
    extraordinary=OptmatGlass.from_model(default_model("BBO", axis="e")),
    chi2=np.zeros((3, 6)),
    form="d",
    source="no tensor",
    symmetry_tolerance=1e-12,
)

UNIAXIAL = (uniaxial_medium(1.6, 1.5), AXIS_Y)

BIAXIAL = (
    biaxial_medium(1.74, 1.78, 1.86),
    CrystalOrientation(
        Rotation.from_euler("zxz", [25, 78, 20], degrees=True).as_matrix()
    ),
)
"""Three indices, no principal axis along z and both optic axes far off it."""


@functools.cache
def _tables(crystal: str, space: PlaneWaveGrid | FreeGrid = SMALL) -> BranchTables:
    medium, orientation = {"uniaxial": UNIAXIAL, "biaxial": BIAXIAL}[crystal]
    return branch_tiles(
        medium,
        orientation,
        GRID,
        space,
        frame=CrystalFrame.branch("slow", wavelength=800e-9),
        # The biaxial crystal's cone must clear its optic axes: a test value.
        thresholds=WIDE
        if crystal == "uniaxial"
        else dataclasses.replace(THRESHOLDS, cutoff_fraction=1.3),
    )


def _transverse(space: FreeGrid) -> np.ndarray:
    """|q| of each column from the grid alone, rad/m."""
    k_x = np.tile(np.asarray(space.k_x), space.n_y)
    k_y = np.repeat(np.asarray(space.k_y), space.n_x)
    return np.hypot(k_x, k_y)


def _random_state(keep: np.ndarray, seed: int) -> np.ndarray:
    """Complex normal branch amplitudes on the samples of `keep`, zero elsewhere."""
    rng = np.random.default_rng(seed)
    shape = (keep.shape[0], 2, keep.shape[1])
    values = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    return np.where(keep[:, None, :], values, 0.0)


def _energy(state: np.ndarray, space: FreeGrid) -> np.ndarray:
    """(eps0 c / 2) w_b sum_c w_c |a|^2 per bin, one product at a time."""
    weights = fourier.energy_weights(GRID.n_omega, GRID.dt, kind="field")
    total = np.zeros(GRID.n_omega)
    for weight, column in zip(space.spectral_weights, state, strict=True):
        total += weight * np.sum(np.abs(column) ** 2, axis=0)
    return 0.5 * EPS0 * C * weights * total


# ------------------------------------------------------------------ the face on a grid


@pytest.mark.parametrize("model", ["reflectionless", "fresnel"])
@pytest.mark.parametrize("n_a", [1.0, 1.2])
def test_the_exit_accounts_for_every_column(model, n_a, monkeypatch):
    # V7. Beyond n_a omega / c nothing leaves, and all of that energy is reported.
    tables = _tables("uniaxial")
    with np.errstate(divide="ignore", invalid="ignore"):  # the bin at 0
        sine = _transverse(SMALL)[:, None] * C / (n_a * np.asarray(GRID.omega))
    beyond = tables.admitted & (sine >= 1.0)
    inside = tables.admitted & ~beyond
    assert np.any(beyond) and np.any(inside)
    # No light at cos(theta) < 0.1, which a reflectionless exit refuses.
    state = _random_state(beyond | (inside & (sine**2 < 0.98)), 7)
    face = Face(SpatialMedium(material=n_a + 0j), model)
    amplitudes, fluxes = apply_exit(face, tables, state, GRID, SMALL)
    assert not np.any(amplitudes[np.broadcast_to(beyond[:, None, :], state.shape)])
    trapped = np.where(beyond[:, None, :], state, 0.0)
    # Sums of a few hundred positive terms in another order, here and below.
    np.testing.assert_allclose(
        fluxes.totally_reflected, _energy(trapped, SMALL), rtol=1e-12, atol=0.0
    )
    np.testing.assert_allclose(fluxes.inside, _energy(state, SMALL), rtol=1e-12)
    np.testing.assert_allclose(
        fluxes.transmitted, _energy(amplitudes, SMALL), rtol=1e-12
    )
    np.testing.assert_allclose(
        fluxes.transmitted + fluxes.reflected + fluxes.totally_reflected,
        fluxes.inside,
        rtol=1e-12,
    )
    scale = float(np.sum(fluxes.inside))
    if model == "reflectionless":
        # Rounding of the same sums.
        np.testing.assert_allclose(fluxes.reflected, 0.0, atol=1e-13 * scale)
    else:
        # A bare face of index 1.5 to 1.6 reflects at least 1 % in total.
        assert np.sum(fluxes.reflected) > 0.01 * np.sum(fluxes.transmitted)
    assert fluxes.grazing_share == 0.0
    # In tiles of one column: the same waves, and sums in another order.
    monkeypatch.setattr(crystal_face, "TILE_SAMPLES", 1)
    tiled, parts = apply_exit(face, tables, state, GRID, SMALL)
    np.testing.assert_array_equal(tiled, amplitudes)
    for name in ("inside", "transmitted", "totally_reflected"):
        np.testing.assert_allclose(
            getattr(parts, name), getattr(fluxes, name), rtol=1e-13
        )


def _outside_waves(n_a, omega, q_x, q_y):
    """The forward s and p waves (E_x, E_y, H_x, H_y) of unit axial flux, by hand.

    From k alone: s = z x q / |q|, p = s x k / |k| and H = n eps0 c (k / |k|) x E, each
    over the root of n cos(theta), its flux.
    """
    k = np.stack([q_x, q_y, np.sqrt((n_a * omega / C) ** 2 - q_x**2 - q_y**2)], -1)
    k /= np.linalg.norm(k, axis=-1, keepdims=True)
    q = np.hypot(q_x, q_y)
    axial = q == 0.0  # s = y there
    sine = np.where(axial, 0.0, q_y / np.where(axial, 1.0, q))
    cosine = np.where(axial, 1.0, q_x / np.where(axial, 1.0, q))
    s = np.stack([-sine, cosine, np.zeros_like(q)], -1)
    waves = []
    for electric in (s, np.cross(s, k)):
        magnetic = n_a * EPS0 * C * np.cross(k, electric)
        wave = np.concatenate([electric[:, :2], magnetic[:, :2]], axis=-1)
        waves.append(wave / np.sqrt(n_a * k[:, 2:]))
    return np.stack(waves, axis=-1)


@pytest.mark.parametrize("n_a", [1.0, 1.3])
@pytest.mark.parametrize("crystal", ["uniaxial", "biaxial"])
def test_the_exit_is_the_four_by_four_solution(crystal, n_a):
    # V4 and V5 on the grid: the transmitted amplitudes and the reported reflection
    # against the 4 x 4 system of section 4.4 at every propagating column of one bin,
    # its backward pair from numpy's eigensolver.
    tables = _tables(crystal)
    medium, orientation = {"uniaxial": UNIAXIAL, "biaxial": BIAXIAL}[crystal]
    bins = active_bins(GRID)
    at = int(bins[bins.size // 2])
    omega = float(GRID.omega[at])
    q_x, q_y = crystal_columns(SMALL)
    live = tables.admitted[:, at] & (np.hypot(q_x, q_y) < 0.98 * n_a * omega / C)
    assert np.sum(live) > 15
    keep = np.zeros_like(tables.admitted)
    keep[live, at] = True
    state = _random_state(keep, 11)
    q_x, q_y = q_x[live], q_y[live]
    forward = _outside_waves(n_a, omega, q_x, q_y)
    permittivity = medium.permittivity_lab(np.array([omega]), orientation)[0]
    _, backward = _full_basis(permittivity, q_x, q_y, omega)
    # The package's forward pair, as fields: E from the map, H = k x E / (omega mu0).
    electric = tables.field_map[live][..., at]
    wave = np.stack(
        [
            np.broadcast_to(q_x[:, None], (q_x.size, 2)),
            np.broadcast_to(q_y[:, None], (q_x.size, 2)),
            tables.k_z[live][..., at],
        ],
        axis=1,
    )
    magnetic = np.cross(wave, electric, axis=1) * EPS0 * C**2 / omega
    pair = np.concatenate([electric[:, :2], magnetic[:, :2]], axis=1)
    arriving = pair @ state[live][..., at][..., None]
    system = np.concatenate([forward, -backward], axis=-1)
    solved = np.linalg.solve(system, arriving)[..., 0]
    size = np.max(np.abs(state))
    # The solve's own rounding: about 4500 units times its condition number, 650.
    tolerance = 1e-12 * np.max(np.linalg.cond(system))
    outside = SpatialMedium(material=n_a + 0j)
    bare, plain_face = Face(outside, "fresnel"), Face(outside, "reflectionless")
    amplitudes, fluxes = apply_exit(bare, tables, state, GRID, SMALL)
    np.testing.assert_allclose(
        amplitudes[live][..., at], solved[:, :2], rtol=0, atol=tolerance * size
    )
    returned = np.zeros_like(state)
    returned[live, :, at] = solved[:, 2:]
    np.testing.assert_allclose(
        fluxes.reflected[at],
        _energy(returned, SMALL)[at],
        rtol=0,
        atol=tolerance * fluxes.inside[at],
    )
    assert fluxes.reflected[at] > 0.005 * fluxes.inside[at]
    # The reflectionless exit is the unitary factor of the same transmission.
    plain, _ = apply_exit(plain_face, tables, state, GRID, SMALL)
    transmission = np.linalg.solve(system, pair)[:, :2]
    left, _, right = np.linalg.svd(transmission)
    np.testing.assert_allclose(
        plain[live][..., at],
        (left @ right @ state[live][..., at][..., None])[..., 0],
        rtol=0,
        atol=tolerance * size,
    )


STEEP_BIN = int(active_bins(GRID)[active_bins(GRID).size // 2])

STEEP_WAVENUMBER = float(GRID.omega[STEEP_BIN]) / C

STEEP = FreeGrid(
    3 * math.pi / (STEEP_WAVENUMBER * math.sqrt(1 - 0.09**2)),
    8,
    3 * math.pi / (STEEP_WAVENUMBER * math.sqrt(1 - 0.11**2)),
    8,
)
"""In air at `STEEP_BIN`, cos(theta) is 0.09 on column (3, 0) and 0.11 on (0, 3)."""


def _steep_state(share: float) -> np.ndarray:
    """A state with `share` of its energy at cos(theta) = 0.09, the rest at 0.11."""
    state = np.zeros((STEEP.n_columns, 2, GRID.n_omega), dtype=complex)
    # Every column has the same spectral weight on a Cartesian grid.
    state[3, :, STEEP_BIN] = math.sqrt(share) * np.array([0.6, 0.8j])
    state[3 * STEEP.n_x, :, STEEP_BIN] = math.sqrt(1.0 - share) * np.array([0.8, 0.6])
    return state


def test_a_grazing_exit_is_reported_and_refused():
    # V18. A reflectionless face keeps each wave's energy, so the share is the state's.
    tables = _tables("uniaxial", STEEP)
    plain, bare = Face(AIR, "reflectionless"), Face(AIR, "fresnel")
    _, fluxes = apply_exit(plain, tables, _steep_state(0.99e-4), GRID, STEEP)
    # Rounding of the waves' energies.
    assert fluxes.grazing_share == pytest.approx(0.99e-4, rel=1e-12)
    with pytest.raises(TranslationError, match=r'1\.010e-04.*cos.*"fresnel"'):
        apply_exit(plain, tables, _steep_state(1.01e-4), GRID, STEEP)
    for share in (0.99e-4, 1.01e-4, 0.5):
        _, fluxes = apply_exit(bare, tables, _steep_state(share), GRID, STEEP)
        # Under Fresnel the steeper wave crosses less well, so its share falls.
        assert 0.5 * share < fluxes.grazing_share < share


CUTOFF_GRID = FieldGrid.from_limits(1e-5, 800e-9, (600e-9, 1.2e-6), 200e-15)
CUTOFF_LINE = LineGrid(60e-6, 512)
"""150 wavelengths of 800 nm: column 150 has q = omega / c there, to rounding."""


def _cutoff_state(share: float) -> tuple[BranchTables, np.ndarray, int]:
    """An axial wave at 800 nm, with `share` of its energy on the column at cutoff."""
    at = int(np.argmin(np.abs(CUTOFF_GRID.omega - 2 * math.pi * C / 800e-9)))
    squared = 1 - (float(CUTOFF_LINE.k_x[150]) * C / float(CUTOFF_GRID.omega[at])) ** 2
    # What rounding leaves of cos^2(theta) decides nothing, but it is above zero here.
    assert 0.0 < squared < 1e-14
    tables = branch_tiles(
        *UNIAXIAL,
        CUTOFF_GRID,
        CUTOFF_LINE,
        frame=CrystalFrame.branch("slow", wavelength=800e-9),
        thresholds=WIDE,
    )
    state = np.zeros((CUTOFF_LINE.n_columns, 2, CUTOFF_GRID.n_omega), dtype=complex)
    state[0, 1, at], state[150, 1, at] = 1.0, math.sqrt(share)
    return tables, state, at


@pytest.mark.parametrize("model", ["reflectionless", "fresnel"])
def test_a_wave_at_cutoff_is_totally_reflected(model):
    # Its field at unit flux grows as 1 / sqrt(cos(theta)): 1e-8 of the energy left
    # with two thirds of the axial wave's field.
    tables, state, at = _cutoff_state(1e-8)
    amplitudes, fluxes = apply_exit(
        Face(AIR, model), tables, state, CUTOFF_GRID, CUTOFF_LINE
    )
    field = sp_to_transverse(amplitudes, fluxes.index, CUTOFF_GRID, CUTOFF_LINE)
    assert np.any(field[0, :, at])
    assert not np.any(amplitudes[150]) and not np.any(field[150])
    trapped = np.sum(fluxes.totally_reflected) / np.sum(fluxes.inside)
    assert trapped == pytest.approx(1e-8, rel=1e-6)  # of 1 + 1e-8
    assert fluxes.grazing_share == 0.0
    # The field that is read back carries what left, the same waves counted.
    back, _ = transverse_to_sp(field, fluxes.index, CUTOFF_GRID, CUTOFF_LINE)
    np.testing.assert_allclose(back, amplitudes, rtol=0, atol=1e-14)


def test_a_wave_at_cutoff_does_not_weigh_the_outside_loss():
    # Weighed by 1 / cos^2(theta), the 1e-13 of the light that crosses there would
    # count some hundred times, and the axial wave's loss of 1e-5 be refused.
    tables, state, _ = _cutoff_state(1e-6)
    face = Face(SpatialMedium(material=1.0 + 1e-5j), "fresnel")
    _, fluxes = apply_exit(face, tables, state, CUTOFF_GRID, CUTOFF_LINE)
    assert np.sum(fluxes.transmitted) > 0.9 * np.sum(fluxes.inside)


def test_an_absorbing_medium_is_judged_on_the_light_that_leaves():
    # Section 4.4's rule: |Im n| / (Re n cos^2(theta)) averaged over the light, at most
    # 1e-4. The light at cos(theta) = 0.11 multiplies the loss by 83.
    tables = _tables("uniaxial", STEEP)
    normal = np.zeros((STEEP.n_columns, 2, GRID.n_omega), dtype=complex)
    normal[0, :, STEEP_BIN] = 1.0
    slight = Face(SpatialMedium(material=1.0 + 1e-6j), "fresnel")
    apply_exit(slight, tables, _steep_state(0.0), GRID, STEEP)
    lossy = Face(SpatialMedium(material=1.0 + 2e-5j), "fresnel")
    apply_exit(lossy, tables, normal, GRID, STEEP)
    with pytest.raises(TranslationError, match="outside the exit face absorbs the li"):
        apply_exit(lossy, tables, _steep_state(0.0), GRID, STEEP)
    with pytest.raises(TranslationError, match=r"1\.100e-04"):
        apply_exit(
            Face(SpatialMedium(material=1.0 + 1.1e-4j), "fresnel"),
            tables,
            normal,
            GRID,
            STEEP,
        )


def test_light_that_all_stays_inside_is_reported():
    # Nothing leaves: no grazing share or loss to judge, and no division by zero.
    tables = _tables("uniaxial")
    size = _transverse(SMALL)[:, None]
    beyond = tables.admitted & (size >= np.asarray(GRID.omega) / C)
    state = _random_state(beyond, 5)
    absorbing = Face(SpatialMedium(material=1.0 + 1e-3j), "reflectionless")
    amplitudes, fluxes = apply_exit(absorbing, tables, state, GRID, SMALL)
    assert not np.any(amplitudes)
    assert fluxes.grazing_share == 0.0
    assert np.sum(fluxes.totally_reflected) == pytest.approx(
        np.sum(fluxes.inside),
        rel=1e-13,  # one sum, taken twice
    )


def test_a_state_off_the_mask_is_refused():
    # The tables have no field there, so its light would leave unreported.
    tables = _tables("uniaxial")
    face = Face(AIR, "fresnel")
    kept = np.zeros_like(tables.admitted)
    kept[0] = tables.admitted[0]
    state = _random_state(kept, 3)
    total = np.sum(_energy(state, SMALL))
    # A steep column of an active bin, and an axial bin outside the band.
    steep = tuple(np.argwhere(~tables.admitted & np.asarray(GRID.active_mask))[0])
    outside = (0, int(np.flatnonzero(~np.asarray(GRID.active_mask))[-1]))
    for column, at in (steep, outside):
        unit = np.zeros_like(state)
        unit[column, 0, at] = 1.0
        share = total / np.sum(_energy(unit, SMALL))
        for size, refused in ((2e-12, True), (0.5e-12, False)):
            trial = state + math.sqrt(size * share) * unit
            if refused:
                with pytest.raises(TranslationError, match=r"2\.000e-12 .*mask"):
                    apply_exit(face, tables, trial, GRID, SMALL)
            else:
                _, fluxes = apply_exit(face, tables, trial, GRID, SMALL)
                # What is admitted there is in the account, as not transmitted.
                np.testing.assert_allclose(
                    fluxes.transmitted + fluxes.reflected + fluxes.totally_reflected,
                    fluxes.inside,
                    rtol=1e-12,
                )
    state[0, 0, STEEP_BIN] = np.nan
    with pytest.raises(TranslationError, match="not finite"):
        apply_exit(face, tables, state, GRID, SMALL)


def test_the_exit_holds_no_copy_of_the_state(monkeypatch):
    # The result is one state's size; the maps are formed a tile at a time and every
    # sum is taken as it goes.
    monkeypatch.setattr(crystal_face, "TILE_SAMPLES", 1024)
    space = FreeGrid(60e-6, 32, 60e-6, 32)
    tables = _tables("uniaxial", space)
    state = _random_state(tables.admitted, 13)
    face = Face(AIR, "fresnel")
    apply_exit(face, tables, state, GRID, space)  # what is imported or cached at first
    tracemalloc.start()
    try:
        apply_exit(face, tables, state, GRID, space)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 1.6 * state.nbytes


def test_a_plane_wave_leaves_at_normal_incidence():
    # The array-level path of the one grid that has no field plane.
    tables = _tables("uniaxial", PlaneWaveGrid())
    state = np.zeros((1, 2, GRID.n_omega), dtype=complex)
    state[0, 0, STEEP_BIN] = 2.0  # the slow branch: ordinary, index 1.6
    _, fluxes = apply_exit(Face(AIR, "fresnel"), tables, state, GRID, PlaneWaveGrid())
    assert np.sum(fluxes.transmitted) / np.sum(fluxes.inside) == pytest.approx(
        4 * 1.6 / 2.6**2,
        rel=1e-12,  # rounding of the branch solver's vectors
    )


# ------------------------------------------------------------------ the plane of a run

LENGTH = 100e-6

LINE = LineGrid(300e-6, 64)

SQUARE = FreeGrid(240e-6, 24, 240e-6, 24)

FIELD = FieldGrid.from_limits(LENGTH, 800e-9, (500e-9, 1.6e-6), 150e-15)

ENVELOPE = EnvelopeGrid.from_limits(LENGTH, 800e-9, (600e-9, 1.2e-6), 300e-15)
"""Its window holds the pulses clear of the absorber that the route requires."""

PULSE = GaussianPulse(wavelength=800e-9, fwhm=30e-15, energy=1e-6)

FRAME = CrystalFrame.branch("ordinary", wavelength=800e-9)

CUT = CrystalOrientation.from_wave_normal(math.radians(29.2), 0.0)
"""BBO's type I cut at 800 nm, the optic axis in the x-z plane: ordinary light is s."""


def _run(
    grid: TimeGrid = FIELD,
    space: FreeGrid = LINE,
    launch: CrystalLaunch | None = None,
    *,
    length: float = LENGTH,
    handler=None,
    **keywords,
) -> MemoryOutput:
    """Run a crystal over `length` in two steps, which are exact with no tensor."""
    if launch is None:
        launch = CrystalLaunch.ordinary(SpatialPulse(PULSE, 60e-6))
    simulation = Simulation.from_crystal(
        grid_at(grid, length),
        space,
        BBO,
        CUT,
        launch,
        thresholds=THRESHOLDS,
        settings=SimulationSettings(
            backend="numpy_ref",
            controller=PIController(rtol=1e-6, atol=0.0),
            save_planes=[0.0, length],
            schedule=FixedSchedule.uniform(0.0, length, length / 2),
            dz_init=length / 2,
            dz_max=length / 2,
        ),
        mask_warning=None,
        frame=FRAME,
        absorber=None if grid.kind == "envelope" else False,
        spatial_absorber=False,
        launch_budget=1e-3,
        **keywords,
    )
    return cast("MemoryOutput", simulation.run(handler, progress="none"))


@functools.cache
def _output(kind: str) -> MemoryOutput:
    grid, space = {
        "line": (FIELD, LINE),
        "cartesian": (FIELD, SQUARE),
        "envelope": (ENVELOPE, LINE),
    }[kind]
    return _run(grid, space)


def _ordinary(omega: np.ndarray) -> np.ndarray:
    """BBO's ordinary index at each angular frequency."""
    return np.sqrt(BBO.principal_permittivity(omega)[:, 0])


def _metadata(output):
    metadata = output.metadata
    assert metadata is not None
    return metadata


def _beta1(output) -> float:
    return float(cast("dict", _metadata(output).crystal)["beta1"])


@pytest.mark.parametrize("model", ["reflectionless", "fresnel"])
@pytest.mark.parametrize(("kind", "unit"), [("line", "J/m"), ("cartesian", "J")])
def test_the_exit_plane_is_a_field_plane_outside(kind, unit, model):
    output = _output(kind)
    plane, report = crystal_exit(output, Face(AIR, model))
    assert isinstance(plane, FieldPlane)
    assert (plane.kind, plane.units, plane.medium) == ("cartesian", "V/m", AIR)
    assert plane.reference.calibrated == ("phase", "delay")
    # Rounding of a constant's antiderivative.
    assert plane.reference.delay == pytest.approx(_beta1(output) * LENGTH, rel=1e-12)
    assert plane.reference.phase == 0.0
    assert plane.geometry.z == LENGTH
    assert plane.geometry.origin == (0.0, 0.0, LENGTH)
    # The plane's energy is the account's transmitted flux, to rounding of the sums.
    transmitted = float(np.sum(report.transmitted))
    assert plane.energy() == pytest.approx(transmitted, rel=1e-12)
    assert report.component_energy == plane.component_energy()
    assert report.model == model
    # 1 uJ on the line and on the square, to the launch budget's rounding.
    assert np.sum(report.inside) == pytest.approx(1e-6, rel=1e-12)
    index = float(_ordinary(np.array([2 * math.pi * C / 800e-9]))[0])
    expected = 1.0 if model == "reflectionless" else 4 * index / (1 + index) ** 2
    # The index changes over the pulse and the beam's angles: 1e-5 for 30 fs, 60 um.
    assert transmitted / 1e-6 == pytest.approx(expected, rel=1e-4)
    history = plane.provenance.history
    assert len(history) == 1
    assert history[0].startswith("exit: transmitted ")
    assert history[0].endswith(f"; {model} face into a constant index of 1")
    for name, value in (
        ("transmitted", transmitted),
        ("reflected", float(np.sum(report.reflected))),
        ("totally reflected", 0.0),
    ):
        assert f"{name} {value:.6e} {unit}" in history[0]
    assert report.energy_unit == unit
    # Four sums with their unit, and no array.
    assert repr(report).startswith(f"ExitReport({model}, 1 u{unit} inside, ")
    assert "array" not in repr(report) + str(report)
    assert f"{engineering(transmitted, unit)}" in str(report)
    same = field_plane(output, exit=Face(AIR, model))
    np.testing.assert_array_equal(same.samples, plane.samples)
    # Twice the rms width of a Gaussian of intensity FWHM 30 fs, broadened by 100 um of
    # BBO by (4 ln2 phi2 / fwhm^2)^2 / 2, under 1e-3 for phi2 = 8 fs^2.
    assert report.duration == pytest.approx(
        30e-15 / math.sqrt(2 * math.log(2)), rel=1e-3
    )


@pytest.mark.parametrize("kind", ["line", "envelope"])
def test_the_exit_s_absolute_spectrum_is_the_crystal_s_phase(kind):
    # The plane at L over the plane at 0, each written absolutely, is exp(i k_z L) of
    # the axial ordinary wave: the reference's sign, size and origin of frequency.
    output = _output(kind)
    face = Face(AIR, "fresnel")
    first, last = (field_plane(output, z, exit=face) for z in (0, -1))
    assert first.reference.delay == 0.0
    omega = np.asarray(first.grid.omega)
    absolute = [
        plane.samples[0, 1] * plane.reference.factor(omega) for plane in (first, last)
    ]
    # The bins that hold light, whose axial wave is on the mask.
    bright = np.abs(absolute[0]) > 1e-3 * np.max(np.abs(absolute[0]))
    k_z = _ordinary(omega[bright]) * omega[bright] / C
    np.testing.assert_allclose(
        absolute[1][bright],
        np.exp(1j * k_z * LENGTH) * absolute[0][bright],
        rtol=0,
        atol=1e-11 * np.max(np.abs(absolute[0])),  # rounding of a phase of 1e3 rad
    )


def test_an_envelope_exit_has_the_field_grids_reference():
    face = Face(AIR, "reflectionless")
    planes = [field_plane(_output(kind), exit=face) for kind in ("envelope", "line")]
    for plane in planes:
        assert plane.reference.phase == 0.0
        assert plane.reference.calibrated == ("phase", "delay")
    delay = _beta1(_output("envelope")) * LENGTH
    # Rounding of a constant's antiderivative.
    assert planes[0].reference.delay == pytest.approx(delay, rel=1e-12)
    # One frame, stated by its wavelength: rounding of the branch's group delay.
    assert planes[0].reference.delay == pytest.approx(
        planes[1].reference.delay, rel=1e-12
    )
    assert planes[0].energy() == pytest.approx(planes[1].energy(), rel=1e-12)


@pytest.mark.parametrize(
    "grid",
    [
        FieldGrid.from_limits(LENGTH, 800e-9, (500e-9, 1.6e-6), 252e-15),
        # In FFT order: the strongest bin is the first, its neighbours at both ends.
        ENVELOPE,
    ],
    ids=["field", "envelope"],
)
def test_the_round_trip_is_two_group_delays(grid):
    # 2 L n_g / c of BBO's ordinary axial wave, by a central difference over the bins.
    output = _run(grid)
    _, report = crystal_exit(output, Face(AIR, "reflectionless"))
    omega = np.asarray(grid_of(output).omega)
    at = int(np.argmax(report.inside))
    glass = OptmatGlass.from_model(default_model("BBO", axis="o"))
    centre = float(omega[at])
    index = float(np.real(glass.index(centre)))
    group = index + centre * float(np.real(glass.dindex_domega(centre)))
    # The third derivative of k, from the model's own first by a wider difference,
    # good to a few per cent.
    step = 0.02 * centre

    def _slope(value: float) -> float:
        return float(
            np.real(glass.index(value)) + value * np.real(glass.dindex_domega(value))
        )

    third = (_slope(centre + step) - 2 * group + _slope(centre - step)) / step**2
    spacing = float(omega[1] - omega[0])
    error = spacing**2 * abs(third) / (6 * group)
    assert error < 1e-5
    slow, fast = report.round_trip
    assert slow == pytest.approx(2 * LENGTH * group / C, rel=2 * error)
    # BBO is negative: the fast branch is the extraordinary one.
    assert 0.9 * slow < fast < slow
    # A plane at the entrance has no length behind it.
    assert crystal_exit(output, Face(AIR, "fresnel"), 0)[1].round_trip == (0.0, 0.0)


def test_the_round_trip_leaves_out_a_bin_beside_the_mask():
    tables = _tables("uniaxial")
    inside = np.zeros(GRID.n_omega)
    inside[STEEP_BIN], inside[STEEP_BIN + 4] = 2.0, 1.0
    slow, fast = _round_trip(tables, inside, LENGTH, GRID)
    # Constant indices: the difference is exact, to the rounding of k_z over a bin.
    assert (slow, fast) == pytest.approx(
        (2 * 1.6 * LENGTH / C, 2 * 1.5 * LENGTH / C), rel=1e-11
    )
    # A zero root beside the strongest bin would give a wildly wrong slope.
    admitted, k_z = np.array(tables.admitted), np.array(tables.k_z)
    admitted[0, STEEP_BIN + 1] = False
    k_z[0, :, STEEP_BIN + 1] = 0.0
    holed = BranchTables(tables.field_map, admitted, k_z, tables.anchor_bin)
    assert _round_trip(holed, inside, LENGTH, GRID) == pytest.approx(
        (slow, fast), rel=1e-11
    )
    admitted[0, ::2] = False
    holed = BranchTables(tables.field_map, admitted, k_z, tables.anchor_bin)
    assert np.all(np.isnan(_round_trip(holed, inside, LENGTH, GRID)))


def test_an_exit_is_read_at_a_stored_position_alone():
    output, face = _output("line"), Face(AIR, "fresnel")
    for index, z in ((0, 0.0), (1, LENGTH)):
        plane, _ = crystal_exit(output, face, z=z)
        assert plane.geometry.z == z
        np.testing.assert_array_equal(
            plane.samples, crystal_exit(output, face, index)[0].samples
        )
    for z in (math.nan, math.inf, -math.inf):
        with pytest.raises(ProcessingError, match="not finite"):
            crystal_exit(output, face, z=z)
        with pytest.raises(ProcessingError, match="not finite"):
            field_plane(output, z=z, exit=face)


def test_a_plane_without_a_round_trip_is_still_read(monkeypatch):
    # The axial wave on every other bin alone: no group delay, and nothing else amiss.
    output = _output("line")
    record = dict(cast("dict", _metadata(output).crystal))
    admitted = np.array(record["admitted"], dtype=bool)
    admitted[0, ::2] = False
    state = np.where(admitted[:, None, :], output.plane_field(1, "fft"), 0.0)
    _with(output, monkeypatch, crystal={**record, "admitted": admitted})
    monkeypatch.setattr(output, "plane_field", lambda plane, convention: state)
    plane, report = crystal_exit(output, Face(AIR, "fresnel"))
    assert np.all(np.isnan(report.round_trip))
    assert "undefined" in str(report)
    inside = np.sum(_line_energy(state))
    assert np.sum(report.inside) == pytest.approx(inside, rel=1e-12)  # rounding
    transmitted = float(np.sum(report.transmitted))
    assert transmitted > 0.9 * inside
    assert plane.energy() == pytest.approx(transmitted, rel=1e-12)
    assert report.duration > 0.0


def _line_energy(state: np.ndarray) -> np.ndarray:
    """The energy per bin of branch amplitudes on `LINE` and `FIELD`, J/m."""
    weights = fourier.energy_weights(FIELD.n_omega, FIELD.dt, kind="field")
    power = np.sum(np.abs(state) ** 2, axis=1)
    return 0.5 * EPS0 * C * weights * (np.asarray(LINE.spectral_weights) @ power)


@pytest.mark.parametrize("grid", [FIELD, ENVELOPE], ids=["field", "envelope"])
def test_the_duration_is_the_rms_width_of_every_colour_and_time(grid):
    # Two pulses of one energy, 40 fs apart and of different colour: the variance is
    # their own, F^2 / (8 ln 2), plus the square of half the separation. Read at the
    # entrance, before any dispersion.
    pair = PulseSum(
        tuple(
            GaussianPulse(wavelength=colour, fwhm=20e-15, energy=1e-6, t0=t0)
            for colour, t0 in ((750e-9, -20e-15), (900e-9, 20e-15))
        )
    )
    output = _run(grid, launch=CrystalLaunch.ordinary(SpatialPulse(pair, 60e-6)))
    _, report = crystal_exit(output, Face(AIR, "reflectionless"), 0)
    variance = (20e-15) ** 2 / (8 * math.log(2)) + (20e-15) ** 2
    # The two overlap by 1/16 in time and 2e-3 in colour: 1e-4 of the energy.
    assert report.duration == pytest.approx(2 * math.sqrt(variance), rel=1e-3)


def test_the_duration_is_of_the_cycle_averaged_power():
    # One frequency fills the window evenly; its real field's square would not.
    amplitudes = np.zeros((LINE.n_columns, 2, GRID.n_omega), dtype=complex)
    amplitudes[0, 0, STEEP_BIN] = 1.0
    even = 2 * float(np.std(np.asarray(GRID.t)))
    assert _duration(amplitudes, GRID, LINE) == pytest.approx(even, rel=1e-12)


def test_a_plane_that_nothing_leaves_is_dark(monkeypatch):
    # The run's off-axis waves alone, into a medium of index 1e-4: all are trapped.
    output = _output("line")
    state = np.array(output.plane_field(1, "fft"))
    state[0] = 0.0
    monkeypatch.setattr(output, "plane_field", lambda plane, convention: state)
    face = Face(SpatialMedium(material=1e-4 + 0j), "reflectionless")
    plane, report = crystal_exit(output, face)
    assert not np.any(plane.samples)
    assert report.duration == 0.0
    assert np.sum(report.totally_reflected) == pytest.approx(
        np.sum(report.inside),
        rel=1e-13,  # one sum, taken twice
    )


def _with(output: MemoryOutput, monkeypatch, **changes) -> None:
    """Replace entries of an output's metadata for one test."""
    metadata = dataclasses.replace(_metadata(output), **changes)
    monkeypatch.setattr(output, "_metadata", metadata)


@pytest.mark.parametrize(
    ("medium", "name"),
    [
        (SpatialMedium("Air", 0.5, 300.0), "Air at 0.5 bar and 300 K"),
        (
            SpatialMedium(Mixture.fill({"N2": 0.8, "O2": 0.2}, 1.0)),
            "Mixture(N2+O2, 1 bar, 293.15 K)",
        ),
        (
            SpatialMedium(OptmatGlass.from_model(default_model("BBO", axis="o"))),
            "BBO at 293.15 K",
        ),
        (SpatialMedium(material=1.0 + 2e-6j), "a constant index of 1+2e-06j"),
    ],
    ids=["gas", "mixture", "glass", "index"],
)
def test_the_history_names_its_medium_briefly(medium, name):
    line = field_plane(_output("line"), exit=Face(medium, "fresnel")).provenance.history
    assert line[0].endswith(f"; fresnel face into {name}")
    assert len(line[0]) < 200


def test_an_uncalibrated_origin_stays_uncalibrated(monkeypatch):
    # A known delay cannot calibrate an unknown one.
    output = _output("line")
    record = dict(cast("dict", _metadata(output).reference))
    record["origin"] = {"phase": 0.5, "delay": 1e-12, "calibrated": ["phase"]}
    _with(output, monkeypatch, reference=record)
    plane = field_plane(output, exit=Face(AIR, "reflectionless"))
    assert plane.reference.calibrated == ("phase",)
    assert plane.reference.phase == 0.5
    delay = 1e-12 + _beta1(output) * LENGTH
    assert plane.reference.delay == pytest.approx(delay, rel=1e-12)


def test_a_file_without_a_frame_record_reads_as_uncalibrated(monkeypatch):
    # As every crystal file was written before its frame was recorded.
    output = _output("line")
    record = dict(cast("dict", _metadata(output).reference))
    _with(output, monkeypatch, reference={**record, "frame": None})
    plane = field_plane(output, exit=Face(AIR, "reflectionless"))
    assert plane.reference.calibrated == ()
    assert plane.reference.delay == 0.0
    _with(output, monkeypatch, reference=None)
    with pytest.raises(ProcessingError, match="no plane-reference record"):
        crystal_exit(output, Face(AIR, "reflectionless"))


def test_an_exit_is_stated_on_a_crystal_run_and_no_other():
    crystal, other = _output("line"), example_output()
    face = Face(AIR, "fresnel")
    with pytest.raises(ProcessingError, match=r"no default: state it, exit=Face\("):
        field_plane(crystal)
    with pytest.raises(ProcessingError, match="source= is not used with exit="):
        field_plane(crystal, source=object(), exit=face)
    with pytest.raises(ProcessingError, match="exit= is the exit face of a crystal"):
        field_plane(other, exit=face)
    with pytest.raises(OutputError, match="crystal_exit reads a crystal file"):
        crystal_exit(other, face)
    with pytest.raises(ProcessingError, match="plane wave: run it on a LineGrid"):
        crystal_exit(example_crystal_output(), face)
    with pytest.raises(ProcessingError, match="no plane is stored"):
        crystal_exit(crystal, face, z=0.4 * LENGTH)
    with pytest.raises(ProcessingError, match="integer index, got True"):
        crystal_exit(crystal, face, plane=True)
    for wrong in ("fresnel", AIR):
        given = f"must be a Face .* got {type(wrong).__name__}: "
        with pytest.raises(ProcessingError, match=f"^exit {given}"):
            unchecked(field_plane)(crystal, exit=wrong)
        with pytest.raises(ProcessingError, match=f"^face {given}"):
            unchecked(crystal_exit)(crystal, wrong)


@pytest.mark.parametrize(
    ("kind", "grid", "space"),
    [
        ("cartesian", FIELD, SQUARE),
        ("line", FIELD, LINE),
        ("envelope", ENVELOPE, LINE),
    ],
)
def test_a_file_s_exit_is_the_live_run_s(tmp_path, kind, grid, space):
    # Read from HDF5, and kept as a plane file: the same samples, place and history.
    path = tmp_path / "crystal.h5"
    with HDF5Output(path) as handler:
        _run(grid, space, handler=handler)
    face = Face(AIR, "fresnel")
    live, expected_report = crystal_exit(_output(kind), face)
    with open_file(path) as stored:
        plane, report = crystal_exit(stored, face, z=LENGTH)
    np.testing.assert_array_equal(plane.samples, live.samples)
    # Every number of the report, per bin where it is one per bin.
    assert np.sum(report.transmitted) > 0.0
    for name, one in dataclasses.asdict(expected_report).items():
        np.testing.assert_array_equal(getattr(report, name), one, err_msg=name)
    assert plane.reference == live.reference
    save_field_plane(plane, tmp_path / "plane.h5")
    kept = load_field_plane(tmp_path / "plane.h5", medium=AIR)
    np.testing.assert_array_equal(kept.samples, plane.samples)
    assert kept.geometry == plane.geometry
    assert kept.provenance.history == plane.provenance.history
    assert type(kept.basis.space) is type(space)
    # The same numbers in, the same arithmetic: to the last bit.
    assert kept.energy() == plane.energy()
    gap = [FreeSpace(1e-3, AIR)]
    (far, account), (direct, expected) = transport(kept, gap), transport(plane, gap)
    np.testing.assert_array_equal(far.samples, direct.samples)
    assert far.reference == direct.reference and far.geometry == direct.geometry
    assert far.energy() == direct.energy()
    assert account.energy_out == expected.energy_out


def test_an_exit_plane_launches_a_free_space_run():
    # The plane lies at L on the crystal's axis and the run begins at its own origin:
    # the refusal's own remedy states the plane in the run's coordinates.
    plane = field_plane(_output("cartesian"), exit=Face(AIR, "fresnel"))
    port = Simulation.from_free(
        FIELD,
        SQUARE,
        AIR,
        [],
        SpatialPulse(PULSE, 60e-6, jones=(1.0, 0.0)),
        settings=SimulationSettings(
            controller=PIController(rtol=1e-6, atol=1e-12),
            save_planes=[LENGTH],
            backend="numpy_ref",
        ),
        noise=None,
    ).input_port()
    same = CouplingModel("same_basis")
    with pytest.raises(CouplingError, match=r"geometry=port\.geometry"):
        couple(plane, port, model=same)
    placed, _ = transport(plane, [], geometry=port.geometry)
    launched = couple(placed, port, model=same)
    np.testing.assert_array_equal(launched.launch.samples, plane.samples)
    assert launched.report.launched_energy == pytest.approx(plane.energy(), rel=1e-12)


def _centroid(
    plane: FieldPlane, band: tuple[float, float] = (0.0, 1.0)
) -> tuple[float, float]:
    """The energy's mean x, m, and mean absolute time, s, over a wavelength band, m."""
    space = plane.basis.space
    assert isinstance(space, FreeGrid)
    omega = np.asarray(plane.grid.omega)
    kept = (omega * band[1] > 2 * math.pi * C) & (omega * band[0] < 2 * math.pi * C)
    nodes = np.where(kept, plane.node_spectra(), 0.0)
    internal = fourier.spectrum_to_internal(nodes, kind=plane.grid.kind)
    waves = fourier.analytic_signal(np.real(fourier.inverse(internal, kind="field")))
    power = np.sum(np.abs(waves) ** 2, axis=1)
    x = np.tile(np.asarray(space.x), space.n_y)
    total = np.sum(power)
    late = np.sum(power * np.asarray(plane.grid.t)) / total
    middle = np.sum(power * x[:, None]) / total
    return float(middle), plane.reference.delay + float(late)


@pytest.mark.medium
def test_a_beam_through_a_crystal_and_a_gap_arrives_where_and_when_it_should():
    # An s beam at 25 mrad through 1 mm of BBO, its ordinary wave, and 2 mm of air.
    # Each part's mean displacement is L tan(theta) and, at fixed q, its mean delay
    # L n_g / (c cos(theta)); the bare faces transmit 1 - r_s^2 each.
    angle, crystal, gap, start = 25e-3, 1e-3, 2e-3, -30e-6
    space = FreeGrid(160e-6, 64, 120e-6, 24)
    beam = SpatialPulse(PULSE, 30e-6, displacement=(start, 0.0))
    output = _run(
        FieldGrid.from_limits(crystal, 800e-9, (500e-9, 1.6e-6), 300e-15),
        space,
        CrystalLaunch.external(beam, angle=(angle, 0.0), polarisation="s"),
        length=crystal,
        entrance=Face(AIR, "fresnel"),
    )
    plane, report = crystal_exit(output, Face(AIR, "fresnel"))
    far, _ = transport(plane, [FreeSpace(gap, AIR)])
    omega = 2 * math.pi * C / 800e-9
    glass = OptmatGlass.from_model(default_model("BBO", axis="o"))
    index = float(np.real(glass.index(omega)))
    group = index + omega * float(np.real(glass.dindex_domega(omega)))
    refracted = math.asin(math.sin(angle) / index)
    x, arrival = _centroid(plane)
    # The mean over the beam's angles, of order (1 / k w)^2 = 2e-5, and over the pulse's
    # colours, whose mean is off the carrier by 1e-4.
    assert x - start == pytest.approx(crystal * math.tan(refracted), rel=1e-3)
    inside = crystal * group / (C * math.cos(refracted))
    assert arrival == pytest.approx(inside, rel=1e-4)
    x, arrival = _centroid(far)
    expected = crystal * math.tan(refracted) + gap * math.tan(angle)
    assert x - start == pytest.approx(expected, rel=1e-3)
    assert arrival == pytest.approx(inside + gap / (C * math.cos(angle)), rel=1e-4)
    r_s = (math.cos(angle) - index * math.cos(refracted)) / (
        math.cos(angle) + index * math.cos(refracted)
    )
    assert far.energy() == pytest.approx(1e-6 * (1 - r_s**2) ** 2, rel=1e-4)
    # The gap loses nothing: rounding of the sums.
    assert far.energy() == pytest.approx(float(np.sum(report.transmitted)), rel=1e-12)
    assert far.geometry.origin == pytest.approx((0.0, 0.0, crystal + gap), rel=1e-12)


def test_a_beam_leaves_through_a_window_and_a_gap():
    # Out of the crystal into a plate of index 1.5 against it, through it, and out of
    # its far face and on through a gap: each step at Snell's angle for one q.
    tilt, plate, gap = 0.03, 0.5e-3, 1e-3
    glass = SpatialMedium(material=1.5 + 0j)
    beam = CrystalLaunch.ordinary(SpatialPulse(PULSE, 60e-6, tilt=(tilt, 0.0)))
    output = _run(space=LineGrid(400e-6, 320), launch=beam)
    plane, report = crystal_exit(output, Face(glass, "fresnel"))
    face = PlanarInterface(glass, AIR, model="fresnel")
    far, ledger = transport(plane, [FreeSpace(plate, glass), face, FreeSpace(gap, AIR)])
    assert far.medium == AIR
    omega = 2 * math.pi * C / 800e-9
    crystal = OptmatGlass.from_model(default_model("BBO", axis="o"))
    index = float(np.real(crystal.index(omega)))
    group = index + omega * float(np.real(crystal.dindex_domega(omega)))
    angles = [tilt] + [math.asin(index * math.sin(tilt) / n) for n in (1.5, 1.0)]
    lengths = (LENGTH, plate, gap)
    x, arrival = _centroid(far)
    # The mean over the beam's angles, and over its colours at one angle in the crystal.
    landing = sum(d * math.tan(a) for d, a in zip(lengths, angles, strict=True))
    delays = (
        d * n / (C * math.cos(a))
        for d, n, a in zip(lengths, (group, 1.5, 1.0), angles, strict=True)
    )
    late = sum(delays)
    # The s wave crosses each face with 1 - r_s^2.
    kept = 1.0
    normal = [n * math.cos(a) for n, a in zip((index, 1.5, 1.0), angles, strict=True)]
    for before, after in itertools.pairwise(normal):
        kept *= 1 - ((before - after) / (before + after)) ** 2
    share = far.energy() / float(np.sum(report.inside))
    assert x == pytest.approx(landing, rel=1e-4)
    assert arrival == pytest.approx(late, rel=2e-5)
    assert share == pytest.approx(kept, rel=1e-5)
    # One ledger from the crystal's face to behind the gap: rounding of its sums.
    assert ledger.energy_in == pytest.approx(np.sum(report.transmitted), rel=1e-12)
    assert abs(ledger.approximation_error) <= 1e-12 * ledger.energy_in


def _extraordinary(omega: float) -> tuple[float, float]:
    """The extraordinary axial wave's index and -dk_z/dq_x at q = 0, by hand.

    In the x-z plane eps_zz k_z^2 + 2 eps_xz q k_z + eps_xx q^2 = det (omega / c)^2, so
    at q = 0 the index is sqrt(det / eps_zz) and the slope -eps_xz / eps_zz.
    """
    eps = BBO.permittivity_lab(np.array([omega]), CUT)[0]
    determinant = eps[0, 0] * eps[2, 2] - eps[0, 2] ** 2
    return math.sqrt(determinant / eps[2, 2]), float(eps[0, 2] / eps[2, 2])


@pytest.mark.medium
def test_two_waves_of_two_colours_leave_each_in_its_own_place_and_time():
    # An extraordinary beam at 1100 nm walks off by -L dk_z/dq_x, an ordinary one at
    # 700 nm does not. Each has its own group delay and its own faces' transmission.
    length = 0.5e-3
    energies = {700e-9: 1e-6, 1100e-9: 3e-6}
    beams = {
        colour: SpatialPulse(
            GaussianPulse(wavelength=colour, fwhm=30e-15, energy=energy), 40e-6
        )
        for colour, energy in energies.items()
    }
    output = _run(
        FieldGrid.from_limits(length, 800e-9, (500e-9, 1.6e-6), 300e-15),
        FreeGrid(200e-6, 48, 160e-6, 24),
        CrystalLaunch.ordinary(beams[700e-9])
        + CrystalLaunch.extraordinary(beams[1100e-9]),
        length=length,
    )
    plane, report = crystal_exit(output, Face(AIR, "fresnel"))
    omega = np.asarray(plane.grid.omega)
    split = 2 * math.pi * C / 860e-9  # midway in frequency
    cases = {
        700e-9: ((0.0, 860e-9), omega > split),
        1100e-9: ((860e-9, 1.0), omega <= split),
    }
    walk_off = _extraordinary(2 * math.pi * C / 1100e-9)[1] * length
    assert abs(walk_off) > 25e-6
    for colour, (band, bins) in cases.items():
        centre = 2 * math.pi * C / colour

        def index(at: float, ordinary: bool = colour == 700e-9) -> float:
            return (
                float(_ordinary(np.array([at]))[0])
                if ordinary
                else _extraordinary(at)[0]
            )

        step = 1e-3 * centre
        group = index(centre) + centre * (
            index(centre + step) - index(centre - step)
        ) / (2 * step)
        x, arrival = _centroid(plane, band)
        shift = walk_off if colour == 1100e-9 else 0.0
        # The beams' angles and colours: 1e-3 of the shift, 1e-4 of the delay.
        assert x == pytest.approx(shift, abs=1e-3 * abs(walk_off))
        assert arrival == pytest.approx(length * group / C, rel=1e-4)
        crossing = 4 * index(centre) / (1 + index(centre)) ** 2
        assert np.sum(report.transmitted[bins]) == pytest.approx(
            energies[colour] * crossing, rel=1e-3
        )


def test_a_medium_with_no_index_where_the_light_is_not_is_admitted():
    # Beyond 1.2 um this model has no positive real index, and the pulse has no light.
    output = _output("line")
    medium = _stepped(1.0 + 0j, -1.5 + 1j)
    plane, _ = crystal_exit(output, Face(medium, "fresnel"))
    clear = field_plane(output, exit=Face(AIR, "fresnel"))
    # The 1e-13 of the light beyond 1.2 um meets an index interpolated there.
    assert plane.energy() == pytest.approx(clear.energy(), rel=1e-9)


# ------------------------------------------------------------------ the field outside


@pytest.mark.medium
def test_the_sum_frequency_leaves_at_the_sum_of_the_wavevectors():
    # V12, on the crossed beams of V-N8: 2 s. The face conserves q, so the sum frequency
    # leaves at q1 + q2 and Snell's law sets its angle in air, 3.3 mrad.
    simulation = _sfg_simulation()
    output = simulation.run(MemoryOutput())
    air = SpatialMedium("Air", 1.0)
    face = Face(air, "fresnel")
    planes = [field_plane(output, at, exit=face) for at in (0, -1)]
    grid, space = planes[1].grid, planes[1].basis.space
    assert isinstance(grid, FieldGrid) and isinstance(space, LineGrid)
    q_x = crystal_columns(space)[0]
    weights = fourier.energy_weights(grid.n_omega, grid.dt, kind="field")
    bands = _sfg_bands(grid)

    def spectral(plane: FieldPlane, selected: np.ndarray) -> np.ndarray:
        # Every wave here is s, so |E_y|^2 is all of its field, to rounding.
        size = np.abs(plane.samples)
        assert np.max(size[:, 0]) <= 1e-12 * np.max(size[:, 1])
        return weights[selected] * np.abs(plane.samples[:, 1, selected]) ** 2

    def moments(plane: FieldPlane, selected: np.ndarray) -> tuple[float, float, float]:
        return _sfg_moments(q_x, np.sum(spectral(plane, selected), axis=-1))

    first, second = (moments(planes[0], selected)[0] for selected in bands[:2])
    # The inputs keep their own sides of the axis, so a mirrored exit fails. A beam's
    # angular spread moves its mean q by a share of some 1 / (k w)^2: 5e-6 measured.
    for found, centre, tilt in zip(
        (first, second), _SFG_OMEGA, (0.01, -0.01), strict=True
    ):
        wave = _SFG_INDEX * centre / C * math.sin(tilt)
        assert found == pytest.approx(wave, rel=2e-5)
    depletion = sum(
        abs(moments(planes[1], selected)[0] - before)
        for selected, before in zip(bands[:2], (first, second), strict=True)
    )
    mean, spread, _ = moments(planes[1], bands[2])
    bound = _sfg_momentum_bound(first, second, spread) + depletion
    # Under a tenth of a column (measured 9.1e2 rad/m). The face's transmission changes
    # with the angle's square alone, which moves the mean by an estimated 0.01 rad/m.
    assert bound < 0.1 * abs(float(q_x[1] - q_x[0]))
    assert abs(mean - (first + second)) <= bound  # measured 0.8 rad/m

    # A filter passes the sum frequency alone: over 5 mm the inputs, at 17 mrad, would
    # come within reach of the window's edge.
    omega = np.asarray(grid.omega)[bands[2]]
    only = Attenuator(
        lambda at: ((at >= omega[0]) & (at <= omega[-1])).astype(np.float64)
    )
    (start, _), (far, report) = (
        transport(planes[1], [only, *gap]) for gap in ([], [FreeSpace(5e-3, air)])
    )

    def centroid(plane: FieldPlane) -> float:
        density = weights * np.abs(plane.node_spectra()[:, 1]) ** 2
        return float(np.sum(np.asarray(space.x) @ density) / np.sum(density))

    # Each wave moves by L q / k_z, and a bin's centroid by its mean over |E_y|^2.
    wavenumber = np.real(air.index(omega)) * omega / C
    slope = q_x[:, None] / np.sqrt(wavenumber**2 - q_x[:, None] ** 2)
    density = spectral(planes[1], bands[2])
    angle = float(np.sum(density * slope) / np.sum(density))
    # What wraps at the edge is misplaced by the window.
    misplaced = report.elements[1].diagnostics["edge_share"] * (2 * space.radius_x)
    moved = centroid(far) - centroid(start)
    assert moved == pytest.approx(5e-3 * angle, abs=1e-9 + misplaced)
    # That angle is the refracted one of q1 + q2 at the sum frequency, to the momentum's
    # own residual (2e-5 of it) and the square of the angular spread (1.4 mrad).
    total = sum(_SFG_OMEGA)
    outside = float(np.real(air.index(np.array([total])))[0]) * total / C
    refracted = math.asin((first + second) / outside)
    assert angle == pytest.approx(refracted, rel=1e-4)


def test_far_field_and_aperture_readings_outside():
    # The exit plane on a wider line 80 mm away, and the light a slit there passes. The
    # beam is tilted towards +x, into an index of 1.3, so both show in where it lands.
    tilt, refraction = 2e-3, 1.3
    outside = SpatialMedium(material=refraction + 0j)
    beam = CrystalLaunch.ordinary(SpatialPulse(PULSE, 60e-6, tilt=(tilt, 0.0)))
    output = _run(space=LineGrid(300e-6, 160), launch=beam)
    plane, exit_report = crystal_exit(output, Face(outside, "fresnel"))
    gap, width, middle = 80e-3, 300e-6, 210e-6
    screen = LineGrid(1.5e-3, 200)
    far, account = transport(
        plane, [FreeSpace(gap, outside, output=screen, output_method="fresnel")]
    )
    slit = Aperture(
        0.0, model_error=1e-3, shape="slit", extent=width, centre=(middle, 0.0)
    )
    passed, cut = transport(far, [slit])
    transmitted = float(np.sum(exit_report.transmitted))
    # One ledger from the crystal's face to behind the slit: rounding of its sums.
    assert account.energy_in == pytest.approx(transmitted, rel=1e-12)
    assert cut.energy_in == pytest.approx(account.energy_out, rel=1e-12)
    assert passed.energy() == pytest.approx(cut.energy_out, rel=1e-12)
    for report in (account, cut):
        assert abs(report.ledger_residual) <= 1e-12 * transmitted
    # The screen misses the beam beyond 3.5 of its radii: under 1e-10 of the energy.
    assert abs(account.approximation_error) <= 1e-10 * transmitted
    # At 800 nm the beam has the place and radius of a Gaussian after crystal and gap.
    at = int(np.argmin(np.abs(np.asarray(FIELD.omega) - 2 * math.pi * C / 800e-9)))
    x = np.asarray(screen.x)
    spacing = float(x[1] - x[0])
    power = np.abs(far.node_spectra()[:, 1, at]) ** 2
    place = float(np.sum(x * power) / np.sum(power))
    radius = 2 * math.sqrt(float(np.sum((x - place) ** 2 * power) / np.sum(power)))
    wavenumber = float(FIELD.omega[at]) / C
    index = float(_ordinary(np.array([FIELD.omega[at]]))[0])
    rayleigh = wavenumber * (60e-6) ** 2 / 2
    spread = math.hypot(1.0, (gap / refraction + LENGTH / index) / rayleigh)
    # Snell's law; the Fresnel output puts light at an angle theta at L sin(theta).
    landing = LENGTH * math.tan(tilt) + gap * index * math.sin(tilt) / refraction
    assert place == pytest.approx(landing, rel=1e-5)
    # The closed form is paraxial, to 1 / (k w)^2 = 4.5e-6.
    assert radius == pytest.approx(60e-6 * spread, rel=5e-6)
    # The slit passes the light at the nodes inside it.
    weights = fourier.energy_weights(FIELD.n_omega, FIELD.dt, kind="field")
    light = np.sum(weights * np.abs(far.node_spectra()) ** 2, axis=(1, 2))
    # Its edges lie on nodes: the lower one is kept, the upper one not.
    offset = x - middle
    inside = (offset > -width / 2 - spacing / 2) & (offset < width / 2 - spacing / 2)
    assert np.count_nonzero(inside) * spacing == pytest.approx(width, rel=1e-12)
    share = float(np.sum(light[inside]) / np.sum(light))
    assert 0.5 < share < 0.9
    certificate = cut.elements[0].certificate
    assert certificate is not None and certificate.ratio < 1e-5
    assert cut.energy_out / cut.energy_in == pytest.approx(share, abs=certificate.ratio)
