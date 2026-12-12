# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The crystal route's statistics at the backend doors (SEP 8 section 6.5).

Which statistics the crystal route admits, at the doors that hold a problem: the run
loop's gate, the reference backend's own admission, and the per-executor
``statistics_unavailable``. Each must take the crystal branch first, the plane wave
included, which has no geometry to say it is not modal.
"""

import dataclasses
import functools
import importlib
import inspect
import math
import re
from pathlib import Path

import numpy as np
import pytest

from backends.crystal_cases import (
    FRAME,
    GRID,
    KINDS,
    LENGTH,
    MEDIUM,
    ORIENTATION,
    TEST_THRESHOLDS,
    WAVELENGTH,
    crystal_space,
    make_crystal_problem,
)
from backends.crystal_runs import coarse_analytic, crystal_case, quasi_cw_launch
from backends.spatial_cases import make_problem
from bounds import EPS, fft_bound, gamma
from builders import biaxial_medium, run_python, scaled_berreman
from runtime_types import unchecked
from sessions.runs import run
from solprop._ownership import hold
from solprop.backends.crystal_statistics import (
    CrystalReadings,
    check_mask_warning,
    collect_crystal,
    magnetic_field_map,
)
from solprop.backends.numpy_ref import NumpyRefBackend
from solprop.backends.numpy_ref import statistics as reference_statistics
from solprop.backends.numpy_ref import workspace as workspace_module
from solprop.backends.numpy_ref.crystal_pass import (
    MaskShares,
    crystal_energy,
    off_mask_energy,
)
from solprop.backends.session import statistics_unavailable
from solprop.constants import EPS0, C
from solprop.crystal import (
    CrystalFrame,
    CrystalOrientation,
    forward_branches,
    magnetic_map,
)
from solprop.driver import Simulation
from solprop.exceptions import BackendError
from solprop.fourier import energy_weights
from solprop.grid import FieldGrid, FreeGrid, LineGrid, PlaneWaveGrid
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.spatial import SpatialMedium, cartesian_fluence_widths
from solprop.stats import StatsSpec
from solprop.stats.catalogue import CATALOGUE, CRYSTAL_STATISTICS
from solprop.stepper import FixedSchedule, PIController
from solprop.translate import crystal
from solprop.translate.crystal_assembly import assemble_crystal
from solprop.translate.crystal_tables import CrystalTables
from solprop.translate.problem import validate_run
from solprop.translate.routes import crystal_tables_of
from solprop.translate.run_request import describe_run

_CRYSTAL_ONLY = tuple(
    sorted(
        name for name, entry in CATALOGUE.items() if "crystal_route" in entry.requires
    )
)


def test_statistics_unavailable_takes_the_crystal_branch_on_the_plane_wave():
    # The plane wave has no geometry: without the crystal branch it reads as modal
    # and admits omega0.
    problem, _ = make_crystal_problem("plane_wave")
    refusal = statistics_unavailable(problem, ["energy", "omega0"])
    assert refusal is not None
    assert refusal.startswith("omega0 is unavailable on the crystal route")
    refusal = statistics_unavailable(problem, ["beam_radius"])
    assert refusal is not None
    assert "plane wave" in refusal


@pytest.mark.parametrize("kind", KINDS)
def test_statistics_unavailable_admits_the_crystal_statistics(kind):
    problem, _ = make_crystal_problem(kind)
    admitted = sorted(CRYSTAL_STATISTICS)
    if kind == "plane_wave":
        admitted = [name for name in admitted if name not in ("fwhm_r", "beam_radius")]
    assert statistics_unavailable(problem, admitted) is None


def test_the_run_gate_admits_crystal_statistics():
    # spectral_flux and analytic_flux are general names, which a "spatial" or "modal"
    # declaration would refuse before any crystal branch; peak_power is a modal name
    # the spatial branch of statistics_unavailable refuses.
    problem, _ = make_crystal_problem("line")
    spec = StatsSpec(names=("energy", "spectral_flux", "analytic_flux", "peak_power"))
    reference_statistics._refuse_inadmissible(problem, spec)
    assert statistics_unavailable(problem, ["peak_power"]) is None
    with pytest.raises(BackendError, match=r"^omega0 is unavailable on the crystal"):
        reference_statistics._refuse_inadmissible(problem, StatsSpec(names=("omega0",)))
    # The driver's gate is the same expression, which needs a run record to reach.
    driver_run = importlib.import_module("solprop.driver.run")
    for module in (driver_run, reference_statistics):
        source = Path(inspect.getfile(module)).read_text(encoding="utf-8")
        calls = re.findall(r"declared_capability\((.*?)\n\s*\)", source, re.DOTALL)
        assert calls
        for call in calls:
            assert "crystal=crystal_tables_of(problem.route) is not None" in call


@pytest.fixture(scope="module")
def modal_problem():
    simulation = Simulation.from_gnlse(
        0.11,
        0.01,
        [0.0, 0.0, -1.183e-26],
        wavelength=835e-9,
        wavelength_limits=(500e-9, 2e-6),
        trange=1e-12,
        width=100e-15,
        peak_power=9.8,
        shape="sech",
    )
    return simulation.translate()


@pytest.mark.parametrize("name", _CRYSTAL_ONLY)
def test_statistics_unavailable_refuses_a_crystal_statistic_off_the_crystal_route(
    modal_problem, name
):
    assert statistics_unavailable(modal_problem, ["energy", name]) == (
        f"the {name!r} statistic requires the crystal route"
    )


@pytest.mark.parametrize("kind", KINDS)
def test_the_reference_statistics_refuse_mask_shares_without_its_reading(kind):
    # SEP 8 section 5.6: mask_shares reads the mask diagnostic the workspace takes of
    # the state; a collection given none refuses it by name rather than guess.
    problem, request = make_crystal_problem(kind)
    statistics = NumpyRefBackend(problem, request, grid=GRID).workspace.statistics
    names = ("energy", "peak_power", "mask_shares")
    with pytest.raises(
        BackendError, match=r"mask_shares on the .*CrystalReadings\.mask_shares"
    ):
        statistics.collect(
            StatsSpec(names=names),
            problem.initial.field0,
            0.0,
            alarm=math.nan,
            mask_warning=None,
        )


# --- The whole-plane statistics (SEP 8 section 6.5, V-E6) --------------------------

_MASK_WARNING = 1e-3  # a test value: SEP 8 Appendix E sets none

_WHOLE_PLANE = (
    "energy",
    "branch_energy",
    "energy_window",
    "spectral_flux",
    "beam_spectrum",
    "branch_spectrum",
    "region_spectrum",
)

_CONVERSION = 0.5 * EPS0 * C


def _tables(problem) -> CrystalTables:
    tables = crystal_tables_of(problem.route)
    assert tables is not None
    return tables


def _operator(problem) -> np.ndarray:
    operator = problem.linear.phi_constant
    assert operator is not None
    return operator


def _random_on_mask(problem, seed: int, branches=(0, 1)) -> np.ndarray:
    """A random two-branch state on the mask M, V/m, nonzero launch phases."""
    tables = _tables(problem)
    rng = np.random.default_rng(seed)
    shape = (*tables.admitted.shape[:1], 2, tables.admitted.shape[1])
    state = 1e6 * (rng.standard_normal(shape) + 1j * rng.standard_normal(shape))
    state *= tables.admitted[:, None, :]
    for branch in {0, 1} - set(branches):
        state[:, branch] = 0.0
    return state


def _collect(problem, spec, state, *, node_chunk=5, readings=None, grid=GRID):
    # A chunk of 5 leaves a short last chunk on every kind but the plane wave.
    return collect_crystal(
        spec,
        state,
        0.0,
        grid=grid,
        problem=problem,
        tables=_tables(problem),
        node_chunk=node_chunk,
        mask_warning=_MASK_WARNING,
        readings=readings,
    )


def _column_power(problem, state) -> np.ndarray:
    """sum_j w_c |a_j|^2 per column and bin, written out here."""
    weight = _tables(problem).column_weight
    return weight[:, None] * np.sum(np.abs(state) ** 2, axis=1)


def _interior() -> np.ndarray:
    interior = np.ones(GRID.n_omega, bool)
    interior[[0, -1]] = False
    return interior


@pytest.mark.parametrize("kind", KINDS)
def test_crystal_energy_is_the_equal_flux_sum(kind):
    # V-E6: U = eps0 c / 2 sum |a|^2 w_c w_b, against an independent sum.
    problem, _ = make_crystal_problem(kind)
    tables = _tables(problem)
    state = _random_on_mask(problem, 11)
    weights = energy_weights(GRID.n_omega, GRID.dt, kind="field")
    reference = _CONVERSION * float(
        np.sum(tables.column_weight[:, None, None] * weights * np.abs(state) ** 2)
    )
    energy = float(_collect(problem, StatsSpec(names=("energy",)), state)["energy"])
    # A sum of n non-negative products, each a few roundings: gamma(n) relative.
    assert abs(energy - reference) <= gamma(state.size) * reference
    assert energy == crystal_energy(state, tables, weights)


@pytest.mark.parametrize("kind", KINDS)
def test_crystal_branch_energy_sums_to_energy(kind):
    problem, _ = make_crystal_problem(kind)
    state = _random_on_mask(problem, 12)
    values = _collect(problem, StatsSpec(names=("energy", "branch_energy")), state)
    assert values["branch_energy"].shape == (2,)
    energy = float(values["energy"])
    # Two summation orders over the same non-negative terms, each within
    # gamma(n + 3) of the exact sum (n terms, a product of three each).
    rounding = 2 * gamma(state.size + 3)
    assert abs(float(values["branch_energy"].sum()) - energy) <= rounding * energy
    for branch in (0, 1):
        single = _random_on_mask(problem, 13, branches=(branch,))
        alone = _collect(problem, StatsSpec(names=("branch_energy",)), single)
        assert alone["branch_energy"][1 - branch] == 0.0
        assert alone["branch_energy"][branch] > 0.0


@pytest.mark.parametrize("kind", KINDS)
def test_crystal_beam_spectrum_density(kind):
    # V-E6 and the spectral density of docs/dev/conventions.md section 4: per bin,
    # eps0 c / 2 sum_c w_c sum_j |a|^2 times 2 dt^2 / pi on the field grid.
    problem, _ = make_crystal_problem(kind)
    state = _random_on_mask(problem, 14)
    names = ("energy", "beam_spectrum", "spectral_flux", "branch_spectrum")
    values = _collect(problem, StatsSpec(names=names), state)
    beam = values["beam_spectrum"]
    assert beam.shape == (GRID.n_omega,)
    power = _column_power(problem, state)
    expected = _CONVERSION * np.sum(power, axis=0) * 2.0 * GRID.dt**2 / math.pi
    interior = _interior()
    n_columns = state.shape[0]
    # Per bin, a sum of 2 n_columns non-negative terms and a few products.
    bound = gamma(2 * n_columns + 8) * expected[interior]
    assert np.all(np.abs(beam[interior] - expected[interior]) <= bound)
    # Summed times d_omega over the interior bins, the interior bins' energy.
    weights = energy_weights(GRID.n_omega, GRID.dt, kind="field")
    interior_energy = _CONVERSION * float(
        np.sum(power[:, interior] * weights[interior])
    )
    summed = float(np.sum(beam[interior])) * GRID.d_omega
    assert abs(summed - interior_energy) <= gamma(state.size + 8) * interior_energy
    assert np.array_equal(values["spectral_flux"], beam)
    branch = values["branch_spectrum"]
    assert branch.shape == (2, GRID.n_omega)
    # p B_0 + p B_1 against p (B_0 + B_1): three roundings against two.
    assert np.all(np.abs(branch.sum(axis=0) - beam) <= 4 * EPS * beam)
    # Each row against its own branch's sum, so that a swap of the rows shows: the
    # two branches of the random state differ by far more than the bound.
    weight = _tables(problem).column_weight[:, None, None]
    per_branch = np.sum(weight * np.abs(state) ** 2, axis=0)
    expected = _CONVERSION * per_branch * 2.0 * GRID.dt**2 / math.pi
    rows = gamma(n_columns + 8) * expected[:, interior]
    assert np.all(np.abs(branch[:, interior] - expected[:, interior]) <= rows)
    assert np.max(np.abs(expected[0] - expected[1])) > 1e3 * np.max(rows)
    # One branch alone: the other row is exactly zero.
    for alone in (0, 1):
        single = _random_on_mask(problem, 20, branches=(alone,))
        spectrum = _collect(problem, StatsSpec(names=("branch_spectrum",)), single)
        assert np.all(spectrum["branch_spectrum"][1 - alone] == 0.0)
        assert np.any(spectrum["branch_spectrum"][alone] > 0.0)


@pytest.mark.parametrize("kind", KINDS)
def test_crystal_energy_window_is_per_branch(kind):
    # Two half-open windows split the band at a bin's own frequency: that bin is in
    # the upper window only, and together they are each branch's energy.
    problem, _ = make_crystal_problem(kind)
    tables = _tables(problem)
    state = _random_on_mask(problem, 15)
    split = int(np.flatnonzero(tables.admitted[0])[10])
    edge = GRID.omega[split]
    windows = np.array([[-np.inf, edge], [edge, np.inf]])
    spec = StatsSpec(names=("energy_window", "branch_energy"), energy_windows=windows)
    values = _collect(problem, spec, state)
    window = values["energy_window"]
    assert window.shape == (2, 2)
    branch = values["branch_energy"]
    rounding = gamma(state.size + 8)
    assert np.all(np.abs(window.sum(axis=0) - branch) <= rounding * branch)
    weights = energy_weights(GRID.n_omega, GRID.dt, kind="field")
    weight = _tables(problem).column_weight[:, None, None]
    below = _CONVERSION * np.sum(
        (weight * np.abs(state[:, :, :split]) ** 2) * weights[:split], axis=(0, 2)
    )
    assert np.all(np.abs(window[0] - below) <= rounding * below)
    # The split bin carries light, so a closed upper edge would count it twice.
    assert np.all(np.abs(state[:, :, split]).sum(axis=0) > 0.0)


_BIAXIAL = (
    biaxial_medium(1.5, 1.6, 1.7),
    CrystalOrientation.from_wave_normal(0.4, 0.3, 0.7),
)
"""A biaxial crystal of constant indices, tilted off every laboratory axis."""


@functools.cache
def _biaxial_problem():
    """A Cartesian problem in a biaxial crystal tilted off every laboratory axis.

    Degeneracy cone on this grid: 0.039 rad (degeneracy_cone), far inside the optic
    axes' distance from z less the angular margin.
    """
    space = FreeGrid(300e-6, 16, 300e-6, 8)
    medium, orientation = _BIAXIAL
    frame = CrystalFrame.branch("slow", wavelength=WAVELENGTH)
    tables = crystal.branch_tiles(
        medium, orientation, GRID, space, frame=frame, thresholds=TEST_THRESHOLDS
    )
    box = crystal.product_box(space, TEST_THRESHOLDS.product_margin)
    launch = 1e6 * np.where(tables.admitted & box[:, None], 1.0 + 0.5j, 0.0)
    launch = np.stack([launch, 0.6 * launch], axis=1)
    problem, _ = assemble_crystal(
        GRID,
        space,
        medium,
        orientation,
        launch,
        frame=frame,
        thresholds=TEST_THRESHOLDS,
        controller=PIController(rtol=1e-8, atol=1e-14),
        save_planes=[LENGTH],
        dz_max=LENGTH,
        dz_init=LENGTH / 8,
        schedule=FixedSchedule.uniform(0.0, LENGTH, LENGTH / 8),
    )
    return problem, space


def test_crystal_region_spectrum_uses_physical_q():
    # Membership is decided on the physical q each column was solved at,
    # q = -k^(s), as stored: never negated again. Half-open on both axes.
    problem, space = _biaxial_problem()
    tables = _tables(problem)
    q_x, q_y = tables.q[:, 0], tables.q[:, 1]
    state = _random_on_mask(problem, 16)
    big = 10.0 * float(np.max(np.abs(tables.q)))
    # The Nyquist column: stored k^(s) = -pi/dx, solved at +pi/dx, with no partner.
    nyquist = math.pi / (space.x[1] - space.x[0])
    # q = 0.0 - k^(s) is exact; k^(s) = -pi/dx is the axis' own few roundings
    # (2 pi / (n dx) times n / 2, and dx from the grid's half-width): gamma(8).
    assert float(np.max(q_x)) == pytest.approx(nyquist, rel=gamma(8), abs=0.0)
    assert float(np.min(q_x)) > -nyquist * (1.0 - 1e-6)
    edge = float(np.unique(q_x[q_x > 0.0])[1])
    regions = np.array(
        [
            [0.0, big, 0.0, big],
            [edge, np.inf, -np.inf, np.inf],
            [-np.inf, edge, -np.inf, np.inf],
            [nyquist * (1.0 - 1e-9), np.inf, -np.inf, np.inf],
        ]
    )
    members = [
        (q_x >= 0.0) & (q_y >= 0.0),
        q_x >= edge,
        q_x < edge,
        q_x == np.max(q_x),
    ]
    assert np.count_nonzero(members[3]) == space.n_y
    spec = StatsSpec(
        names=("region_spectrum", "beam_spectrum"), spectral_regions=regions
    )
    values = _collect(problem, spec, state)
    region = values["region_spectrum"]
    assert region.shape == (4, GRID.n_omega)
    power = _column_power(problem, state)
    density = 2.0 * GRID.dt**2 / math.pi
    rounding = gamma(2 * state.shape[0] + 8)
    for row, member in enumerate(members):
        expected = _CONVERSION * density * np.sum(power[member], axis=0)
        assert np.all(np.abs(region[row] - expected) <= rounding * expected), row
    beam = values["beam_spectrum"]
    tiled = region[1] + region[2]
    assert np.all(np.abs(tiled - beam) <= rounding * beam)


def test_crystal_region_spectrum_of_the_plane_wave():
    # The plane wave's one column sits at q = 0.
    problem, _ = make_crystal_problem("plane_wave")
    state = _random_on_mask(problem, 17)
    regions = np.array([[-1.0, 1.0, 0.0, 1.0], [0.0, 1.0, 1.0, 2.0]])
    spec = StatsSpec(
        names=("region_spectrum", "beam_spectrum"), spectral_regions=regions
    )
    values = _collect(problem, spec, state)
    beam = values["beam_spectrum"]
    rounding = gamma(8)
    assert np.all(np.abs(values["region_spectrum"][0] - beam) <= rounding * beam)
    assert np.all(values["region_spectrum"][1] == 0.0)


@pytest.mark.parametrize("kind", KINDS)
def test_crystal_energy_counts_off_mask_samples_when_present(kind):
    # What the statistic reports when the invariant "zero off M" is broken: every
    # sample counts, so the off-mask energy is added.
    problem, _ = make_crystal_problem(kind)
    tables = _tables(problem)
    weights = energy_weights(GRID.n_omega, GRID.dt, kind="field")
    on = _random_on_mask(problem, 18)
    rng = np.random.default_rng(19)
    off = rng.standard_normal(on.shape) + 1j * rng.standard_normal(on.shape)
    off *= ~tables.admitted[:, None, :]
    on_energy = crystal_energy(on, tables, weights)
    off *= math.sqrt(1e-3 * on_energy / crystal_energy(off, tables, weights))
    state = on + off
    spec = StatsSpec(names=("energy", "branch_energy"))
    values = _collect(problem, spec, state)
    masked = float(_collect(problem, spec, on)["energy"])
    removed = off_mask_energy(state, tables, weights)
    assert removed == pytest.approx(1e-3 * on_energy, rel=gamma(state.size), abs=0.0)
    energy = float(values["energy"])
    rounding = gamma(state.size + 8)
    assert abs(energy - (masked + removed)) <= rounding * energy
    assert abs(float(values["branch_energy"].sum()) - energy) <= rounding * energy


def test_reference_statistics_dispatches_crystal(monkeypatch):
    problem, request = make_crystal_problem("line")
    state = _random_on_mask(problem, 21)
    windows = np.array([[-np.inf, 2e15], [2e15, np.inf]])
    regions = np.array([[-np.inf, 0.0, -np.inf, np.inf]])
    spec = StatsSpec(
        names=_WHOLE_PLANE, energy_windows=windows, spectral_regions=regions
    )

    def refuse(*_args, **_kwargs):
        raise AssertionError("a crystal problem builds no far-field tables")

    monkeypatch.setattr(reference_statistics, "FarFieldTables", refuse)
    backend = NumpyRefBackend(problem, request, grid=GRID)
    statistics = backend.workspace.statistics
    assert statistics.exact_weight_bytes == 0
    values = statistics.collect(
        spec, state, 0.0, alarm=math.nan, mask_warning=_MASK_WARNING
    )
    assert tuple(values) == _WHOLE_PLANE
    direct = _collect(problem, spec, state, node_chunk=backend.workspace.node_chunk)
    for name in _WHOLE_PLANE:
        assert np.array_equal(values[name], direct[name]), name
    statistics.close()
    # The level is the caller's to state: SEP 8 Appendix E sets none.
    with pytest.raises(BackendError, match="mask-share warning level"):
        statistics.collect(spec, state, 0.0, alarm=math.nan)


def test_reference_statistics_never_calls_the_crystal_collector_on_a_free_route(
    monkeypatch,
):
    problem, request, initial, grid = _free_problem()

    def spy(*_args, **_kwargs):
        raise AssertionError("collect_crystal reached on a free-space route")

    monkeypatch.setattr(reference_statistics, "collect_crystal", spy)
    statistics = NumpyRefBackend(problem, request, grid=grid).workspace.statistics
    values = statistics.collect(
        StatsSpec(names=("energy",)), initial, 0.0, alarm=math.nan
    )
    assert float(values["energy"]) > 0.0


def _free_problem():
    grid = FieldGrid.from_limits(1e-4, 800e-9, (600e-9, 1.2e-6), 150e-15)
    space = FreeGrid(4e-4, 8, 5e-4, 8, collar_fraction=0)
    pulse = SpatialPulse(
        GaussianPulse(wavelength=800e-9, fwhm=30e-15, energy=3e-9), 100e-6
    )
    initial = pulse.build(grid, space, medium=SpatialMedium()) * grid.active_mask
    problem, request = make_problem(grid, space, initial, [])
    return problem, request, initial, grid


# --- The time-domain statistics (SEP 8 section 6.5 note 1, V-E6) --------------------
#
# The references synthesise each column's analytic signals here with np.fft, not with
# the package's analytic_field: the stored spectrum is the kernel's raw forward
# transform (exp(-i omega t) kernel), so the inverse is np.fft.ifft over n_t samples
# with the positive bins doubled. That is the conjugate of the optics-convention
# analytic signal, and the cycle-averaged flux Re(E x H*) / 2 is the same for both.

_CENTRE = 2.0 * math.pi * C / WAVELENGTH
"""The carrier, rad/s."""


def _pulses(
    problem,
    *pulses,
    waist: float = 75e-6,
    shift: tuple[float, float] = (0.0, 0.0),
    tilt: tuple[float, float] = (0.0, 0.0),
) -> np.ndarray:
    """Gaussian pulses on the branches, V/m, on the mask and in the product box.

    Each pulse is ``(branch, amplitude, phase, delay, chirp, width)``: the spectral
    amplitude ``amplitude exp(-((omega - omega_c) / width)^2)`` times
    ``exp(i (phase + omega delay + chirp (omega - omega_c)^2))``, centred in the window,
    and a Gaussian in q of 1/e field radius `waist`, centred at the physical
    wavevector `tilt` (rad/m). The beam sits at `shift` (m) from the first node: the
    kernel's inverse transverse transform is exp(+i k^(s) . r) with k^(s) = -q, so a
    beam at r_0 carries exp(-i k^(s) . r_0) = exp(+i q . r_0).
    """
    tables = _tables(problem)
    omega = GRID.omega
    q = np.asarray(tables.q)
    q_squared = np.sum((q - np.asarray(tilt)) ** 2, axis=1)
    transverse = np.exp(-q_squared * waist**2 / 4.0)
    if any(shift):
        transverse = transverse * np.exp(1j * (q @ np.asarray(shift)))
    state = np.zeros((len(q_squared), 2, GRID.n_omega), dtype=complex)
    to_centre = (-1.0) ** np.arange(GRID.n_omega)
    for branch, amplitude, phase, delay, chirp, width in pulses:
        offset = omega - _CENTRE
        spectral = (
            amplitude
            * np.exp(-((offset / width) ** 2))
            * np.exp(1j * (phase + omega * delay + chirp * offset**2))
            * to_centre
        )
        state[:, branch] += transverse[:, None] * spectral[None, :]
    state *= (tables.admitted & tables.product_box[:, None])[:, None, :]
    assert np.all(state[..., [0, -1]] == 0.0)
    return state


# Branch 0 in phase 0.7; branch 1 at -1.1, 12 fs later and chirped: the cross terms of
# a zero phase, one branch or a common envelope would cancel or vanish.
_TWO_PULSES = (
    (0, 1e8, 0.7, 0.0, 0.0, 1.2e14),
    (1, 6e7, -1.1, 12e-15, 2e-30, 1.6e14),
)


def _solved_fields(problem, state, medium=MEDIUM, orientation=ORIENTATION):
    """E and H of each column's spectrum, (n_columns, 2 branches, 3, n_omega).

    E from the tables' gauged F_E; H from the solver's own h (forward_branches),
    signed by the gauge's sign of each sample, so not from k x e. Returns the two and
    the largest eigenproblem conditioning over the admitted samples.
    """
    tables = _tables(problem)
    admitted = tables.admitted
    columns, bins = np.nonzero(admitted)
    omega = GRID.omega[bins]
    q = np.asarray(tables.q)[columns]
    permittivity = medium.permittivity_lab(omega, orientation)
    solved = forward_branches(
        permittivity,
        omega,
        q[:, 0],
        q[:, 1],
        separation_margin=TEST_THRESHOLDS.separation_margin,
    )
    gauged = np.moveaxis(np.asarray(tables.field_map), -1, 1)[columns, bins]
    electric = np.asarray(solved.electric)
    signs = np.sign(np.sum(electric * gauged, axis=-2))  # (n, 2), +-1 per branch
    assert np.all(np.abs(signs) == 1.0)
    magnetic = np.asarray(solved.magnetic) * signs[:, None, :]
    scaled, _ = scaled_berreman(permittivity, omega, q[:, 0], q[:, 1])
    _, vectors = np.linalg.eig(scaled)
    conditioning = float(
        np.max(
            np.linalg.cond(vectors)
            * np.linalg.norm(scaled, 2, axis=(-2, -1))
            / (omega / C)
        )
    )
    # The gauged map is the solver's up to its sign, to the eigen-rounding.
    assert np.max(np.abs(electric * signs[:, None, :] - gauged)) <= (
        gamma(64) * conditioning
    )
    shape = (*admitted.shape, 3, 2)
    e_map = np.zeros(shape)
    h_map = np.zeros(shape)
    e_map[columns, bins] = gauged
    h_map[columns, bins] = magnetic
    # (column, bin, component, branch) times a (column, branch, bin).
    fields = [np.einsum("cbkj,cjb->cjkb", table, state) for table in (e_map, h_map)]
    return fields[0], fields[1], conditioning


def _axial_flux(electric: np.ndarray, magnetic: np.ndarray) -> np.ndarray:
    """Re(E_x H_y* - E_y H_x*) / 2 over a component axis of length 3 at -2."""
    return 0.5 * np.real(
        electric[..., 0, :] * np.conj(magnetic[..., 1, :])
        - electric[..., 1, :] * np.conj(magnetic[..., 0, :])
    )


def _synthesis_case(name: str):
    """A problem, its transverse grid, crystal and whether branches share flux.

    In the uniaxial case of the shared builder, with its optic axis in the xz plane and
    q along x, the ordinary field is along y and the extraordinary H has no x part, so
    (e_0 x h_1)_z vanishes at every sample and the branches exchange no flux even
    across frequencies. The tilted biaxial crystal has no such symmetry.
    """
    if name == "uniaxial line":
        problem, _ = make_crystal_problem("line")
        return problem, crystal_space("line"), MEDIUM, ORIENTATION, False
    problem, space = _biaxial_problem()
    return problem, space, *_BIAXIAL, True


@pytest.mark.parametrize("name", ["uniaxial line", "biaxial Cartesian"])
def test_crystal_peak_power_total_matches_a_direct_synthesis(name):
    # V-E6, SEP 8 section 6.5 note 1: per column, E = F_E a and H = F_H a in time,
    # S_z = Re(E x H*)_z / 2 summed over columns with their weights.
    problem, space, medium, orientation, exchanged = _synthesis_case(name)
    tables = _tables(problem)
    state = _pulses(problem, *_TWO_PULSES)
    electric, magnetic, conditioning = _solved_fields(
        problem, state, medium, orientation
    )
    e_t, h_t = coarse_analytic(electric, GRID.n_t), coarse_analytic(magnetic, GRID.n_t)
    weight = np.asarray(tables.column_weight)
    branch_flux = np.einsum("c,cjt->jt", weight, _axial_flux(e_t, h_t))
    total_flux = weight @ _axial_flux(e_t.sum(axis=1), h_t.sum(axis=1))
    values = _collect(
        problem, StatsSpec(names=("peak_power", "peak_power_total")), state
    )
    peak = float(np.max(total_flux))
    # One FFT round trip and its pointwise products; the statistic's h is k x e, the
    # reference's the solver's eigenvector, which differ by the eigen-rounding.
    bound = (fft_bound(GRID.n_t) + gamma(64) * conditioning) * peak
    assert abs(float(values["peak_power_total"]) - peak) <= bound
    assert values["peak_power"].shape == (2,)
    branch_peaks = np.max(branch_flux, axis=1)
    # The two branches' peaks differ by far more than the bound, so a swap shows.
    assert abs(branch_peaks[0] - branch_peaks[1]) > 1e3 * bound
    assert np.all(np.abs(values["peak_power"] - branch_peaks) <= bound)
    # The cross-branch flux in time: zero by symmetry in the uniaxial case, not in
    # the biaxial one, where the total is not the branches' sum.
    cross = abs(peak - float(np.max(branch_flux.sum(axis=0))))
    assert (cross > 1e3 * bound) if exchanged else (cross <= bound)
    # Temporal Parseval ties the reference's normalisation, doubling and H signs to
    # the energy: dt sum_t of the doubled half-spectrum's flux is sum_b w_b
    # Re(E_b H_b*) / 2 (interior weight 4 dt / n_t; the end bins are empty), and at
    # one omega and q the cross-branch flux cancels, so it is the equal-flux energy.
    energies = _collect(problem, StatsSpec(names=("energy", "branch_energy")), state)
    energy = float(energies["energy"])
    parseval = fft_bound(GRID.n_t) + gamma(64) * conditioning
    assert abs(GRID.dt * float(np.sum(total_flux)) - energy) <= parseval * energy
    branch_energy = energies["branch_energy"]
    integrated = GRID.dt * np.sum(branch_flux, axis=1)
    assert np.all(np.abs(integrated - branch_energy) <= parseval * branch_energy)
    diagonal = _CONVERSION * (
        weight @ np.sum(np.abs(coarse_analytic(state, GRID.n_t)) ** 2, axis=1)
    )
    assert abs(GRID.dt * float(np.sum(diagonal)) - energy) <= parseval * energy
    # Transverse Parseval: the flux of the real-space analytic field at the nodes,
    # integrated over the window (the kernel's inverse transverse transform divides
    # by the node count), against the column sum.
    assert isinstance(space, FreeGrid)
    n_x, n_y = space.n_x, space.n_y
    area = float(np.diff(np.asarray(space.x))[0]) * (
        float(np.diff(np.asarray(space.y))[0]) if n_y > 1 else 1.0
    )

    def nodes(columns: np.ndarray) -> np.ndarray:
        grid = columns.reshape(n_y, n_x, *columns.shape[1:])
        return np.fft.ifft2(grid, axes=(0, 1))

    integrated = area * np.sum(
        _axial_flux(nodes(e_t.sum(axis=1)), nodes(h_t.sum(axis=1))), axis=(0, 1)
    )
    assert np.all(np.abs(integrated - total_flux) <= fft_bound(GRID.n_t) * peak)


@pytest.mark.parametrize("kind", ["line", "cartesian"])
def test_crystal_peak_power_is_per_branch(kind):
    # A branch alone: the other's peak is exactly zero, its own is the total's.
    problem, _ = make_crystal_problem(kind)
    names = ("peak_power", "peak_power_total")
    for branch, pulse in enumerate(_TWO_PULSES):
        state = _pulses(problem, pulse)
        values = _collect(problem, StatsSpec(names=names), state)
        total = float(values["peak_power_total"])
        assert total > 0.0
        assert values["peak_power"][1 - branch] == 0.0
        # The same products summed in another grouping: one round trip's rounding.
        assert abs(values["peak_power"][branch] - total) <= fft_bound(GRID.n_t) * total
    # The column chunk changes the order of the sums alone.
    state = _pulses(problem, *_TWO_PULSES)
    spec = StatsSpec(names=names)
    one, whole = (
        _collect(problem, spec, state, node_chunk=chunk)
        for chunk in (1, state.shape[0])
    )
    for name in names:
        scale = float(np.max(whole[name]))
        assert np.all(np.abs(one[name] - whole[name]) <= fft_bound(GRID.n_t) * scale), (
            name
        )


def _diagonal_peak(problem, state) -> float:
    """max_t sum_c w_c eps0 c / 2 sum_j |a_{j,c}(t)|^2, synthesised here."""
    weight = np.asarray(_tables(problem).column_weight)
    power = np.sum(np.abs(coarse_analytic(state, GRID.n_t)) ** 2, axis=1)
    return float(np.max(_CONVERSION * (weight @ power)))


def test_crystal_analytic_flux_is_the_diagonal_peak():
    # SEP 8 section 6.5: the branch-diagonal flux, each branch eps0 c |a_j(t)|^2 / 2,
    # what equal-flux bookkeeping gives in time without the cross-frequency terms.
    names = ("analytic_flux", "peak_power_total")
    problem, _ = make_crystal_problem("line")
    state = _pulses(problem, *_TWO_PULSES)
    found = float(_collect(problem, StatsSpec(names=names), state)["analytic_flux"])
    expected = _diagonal_peak(problem, state)
    assert abs(found - expected) <= fft_bound(GRID.n_t) * expected
    # Alone, it synthesises no field, and is the same number.
    alone = _collect(problem, StatsSpec(names=("analytic_flux",)), state)
    assert float(alone["analytic_flux"]) == found
    # One branch on the plane wave of a crystal of constant indices: at q = 0 the
    # branch's e and h are the same at every frequency, so the cross-frequency flux
    # is the diagonal one, even under a chirp.
    plane, _ = make_crystal_problem("plane_wave")
    chirped = _pulses(plane, (1, 1e8, -1.1, 12e-15, 2e-30, 1.6e14))
    _, _, conditioning = _solved_fields(plane, chirped)
    values = _collect(plane, StatsSpec(names=names), chirped)
    total = float(values["peak_power_total"])
    bound = (fft_bound(GRID.n_t) + gamma(64) * conditioning) * total
    assert abs(float(values["analytic_flux"]) - total) <= bound
    # Two broadband branches across the tilted biaxial crystal's columns: the
    # cross-frequency and cross-branch flux separate the two peaks.
    cartesian, _ = _biaxial_problem()
    broad = _pulses(
        cartesian,
        (0, 1e8, 0.7, 0.0, 0.0, 3e14),
        (1, 8e7, -1.1, 6e-15, 1e-30, 3e14),
        waist=40e-6,
    )
    values = _collect(cartesian, StatsSpec(names=names), broad)
    total = float(values["peak_power_total"])
    difference = abs(float(values["analytic_flux"]) - total) / total
    assert difference > 1e3 * fft_bound(GRID.n_t)


def test_crystal_peak_power_window_filters_in_frequency():
    # Half-open spectral gates, lo <= omega < hi, per branch, as energy_window's.
    problem, _ = make_crystal_problem("line")
    state = _pulses(problem, *_TWO_PULSES)
    # The edge is a bin's own frequency, where light is: a closed upper edge counts it.
    split = int(np.searchsorted(GRID.omega, _CENTRE))
    edge = float(GRID.omega[split])
    assert np.all(np.abs(state[:, :, split]).sum(axis=0) > 0.0)
    windows = np.array([[-np.inf, np.inf], [0.0, 1e14], [edge, np.inf], [0.0, edge]])
    spec = StatsSpec(names=("peak_power", "peak_power_window"), energy_windows=windows)
    values = _collect(problem, spec, state)
    window = values["peak_power_window"]
    assert window.shape == (4, 2)
    peak = values["peak_power"]
    assert np.all(np.abs(window[0] - peak) <= fft_bound(GRID.n_t) * peak)
    # Below the band: no light, exactly.
    assert np.all(window[1] == 0.0)
    # Either half of the band: the gated state's own peak power.
    for row, gate in ((2, GRID.omega >= edge), (3, GRID.omega < edge)):
        gated = np.where(gate, state, 0.0)
        expected = _collect(problem, StatsSpec(names=("peak_power",)), gated)
        own = expected["peak_power"]
        assert np.all(np.abs(window[row] - own) <= fft_bound(GRID.n_t) * own), row
        assert np.all(window[row] < 0.9 * peak)


def test_crystal_power_units_by_kind():
    # SEP 8 section 4.4: a branch amplitude of peak F carries eps0 c F^2 / 2, W/m^2.
    # quasi_cw_launch's equal-flux real field is F exp(-2 ln2 t^2 / fwhm^2)
    # cos(omega t - phase), whose analytic signal is F exp(-2 ln2 t^2 / fwhm^2)
    # exp(-i (omega t - phase)) up to the envelope spectrum's reach below zero
    # frequency, exp(-(omega fwhm)^2 / (8 ln2)) ~ 1e-190 here: the peak is F, at
    # t = 0, which is a sample of the window. The launch-energy check of
    # test_crystal_admission.py holds it at 1e-10; here the leading terms are bound:
    # the envelope's truncation at the window's edges (its value there, in amplitude,
    # so twice that in intensity; the spectrum at the band's long edge, 1e-36, is
    # below it), one FFT round trip, and the eigen-rounding of E x H against the
    # equal flux eps0 c / 2.
    peak_field = 1e8
    launch = quasi_cw_launch(
        branch=0, wavelength=WAVELENGTH, fwhm=16e-15, peak_field=peak_field, phase=0.7
    )
    plane, _ = make_crystal_problem("plane_wave")
    tables = _tables(plane)
    state = launch(tables.admitted, tables.product_box, GRID, PlaneWaveGrid())
    spec = StatsSpec(names=("peak_power_total",))
    found = float(_collect(plane, spec, state)["peak_power_total"])
    intensity = 0.5 * EPS0 * C * peak_field**2
    edge = math.exp(-2.0 * math.log(2.0) * (GRID.n_t * GRID.dt / 2) ** 2 / 16e-15**2)
    _, _, conditioning = _solved_fields(plane, state)
    units = 2.0 * edge + fft_bound(GRID.n_t) + gamma(64) * conditioning
    assert abs(found - intensity) <= units * intensity
    # The same amplitudes in the line's q = 0 column alone: times its width, W/m.
    line, _ = make_crystal_problem("line")
    line_tables = _tables(line)
    assert np.array_equal(line_tables.admitted[0], tables.admitted[0])
    column = np.zeros((line_tables.admitted.shape[0], 2, GRID.n_omega), complex)
    column[0] = state[0]
    per_width = float(_collect(line, spec, column)["peak_power_total"])
    expected = found * float(line_tables.column_weight[0])
    assert abs(per_width - expected) <= fft_bound(GRID.n_t) * expected


# --- The real-space statistics (SEP 8 section 6.5 note 3, V-E6) ----------------------
#
# The references synthesise E and H at the nodes here: each column's E from the
# tables' gauged F_E and H from the solver's own h (forward_branches, see
# _solved_fields), the kernel's inverse transverse transform np.fft.ifft2 over the
# columns reshaped (n_y, n_x) (x fastest; it divides by the node count; node i sits at
# x[0] + i dx), and in time coarse_analytic. The intensity is the local axial flux
# S_z = Re(E_x H_y* - E_y H_x*) / 2, never eps0 c n |E|^2 / 2.

_BROAD = (
    (0, 1e8, 0.7, 0.0, 0.0, 3e14),
    (1, 8e7, -1.1, 6e-15, 1e-30, 3e14),
)
"""Two broadband pulses, one per branch, with distinct phases, delays and chirps."""


@functools.cache
def _square_problem():
    """A Cartesian problem on an 8 x 8 grid at a 300 um half-width (75 um spacing).

    The shared uniaxial crystal, the ordinary-branch frame, the test thresholds and the
    statistics' time grid. Degeneracy cone on this grid: 0.024 rad (degeneracy_cone),
    far inside the optic axis's 0.4 rad less the angular margin.
    """
    space = FreeGrid(300e-6, 8, 300e-6, 8)

    def dark(admitted, _box, grid, _space):
        return np.zeros((admitted.shape[0], 2, grid.n_omega), dtype=complex)

    case = crystal_case(
        space,
        MEDIUM,
        ORIENTATION,
        dark,
        frame=FRAME,
        length=LENGTH,
        steps=8,
        grid=GRID,
    )
    return case.translation.problem, space


def _nodes(columns: np.ndarray, space) -> np.ndarray:
    """The kernel's inverse transverse transform of columns, to (n_y, n_x, ...)."""
    grid = columns.reshape(space.n_y, space.n_x, *columns.shape[1:])
    return np.fft.ifft2(grid, axes=(0, 1))


def _real_space(problem, state, space, medium=MEDIUM, orientation=ORIENTATION):
    """E and H of both branches together at the nodes, (n_y, n_x, 3, n_omega) each.

    Also returns the largest eigenproblem conditioning over the admitted samples.
    """
    electric, magnetic, conditioning = _solved_fields(
        problem, state, medium, orientation
    )
    return (
        _nodes(electric.sum(axis=1), space),
        _nodes(magnetic.sum(axis=1), space),
        conditioning,
    )


def _centre(space) -> tuple[float, float]:
    """The window centre's offset from the first node, m: the beam's ``shift``."""
    return -float(space.x[0]), -float(space.y[0])


@pytest.mark.parametrize("name", ["8 x 8", "16 x 8 tilted and displaced"])
def test_crystal_peak_intensity_matches_real_space_synthesis(name):
    # V-E6, SEP 8 section 6.5 note 3: the peak over the nodes and times of the local
    # S_z of E and H synthesised in real space.
    if name == "8 x 8":
        problem, space = _square_problem()
        shift, tilt, node = _centre(space), (0.0, 0.0), (4, 4)
    else:
        # Displaced in x alone by three nodes and tilted in x on a non-square grid: a
        # magnetic field formed at q = +k^(s), the stored axis unnegated, differs from
        # the solver's by its walk-off term, and a transposed node layout moves the
        # beam.
        problem, _ = make_crystal_problem("cartesian")
        space = crystal_space("cartesian")
        assert isinstance(space, FreeGrid)
        dx = float(space.x[1] - space.x[0])
        centre_x, centre_y = _centre(space)
        shift, tilt, node = (centre_x + 3 * dx, centre_y), (1.5e4, 0.0), (4, 11)
    assert isinstance(space, FreeGrid)
    state = _pulses(problem, *_BROAD, waist=100e-6, shift=shift, tilt=tilt)
    electric, magnetic, conditioning = _real_space(problem, state, space)
    flux = _axial_flux(
        coarse_analytic(electric, GRID.n_t), coarse_analytic(magnetic, GRID.n_t)
    )
    peak = float(np.max(flux))
    # The reference's own convention: the beam is where its phase put it.
    assert np.unravel_index(np.argmax(flux), flux.shape)[:2] == node
    spec = StatsSpec(names=("peak_intensity", "peak_power_total"))
    values = _collect(problem, spec, state)
    # The transverse and temporal round trips and their products; the statistic's h
    # is k x e, the reference's the solver's eigenvector: the eigen-rounding.
    size = GRID.n_t * space.n_x * space.n_y
    bound = (fft_bound(size) + gamma(64) * conditioning) * peak
    assert abs(float(values["peak_intensity"]) - peak) <= bound
    assert values["peak_intensity"].shape == ()
    # Temporal and transverse Parseval: dt dA times the sum of S_z over times and
    # nodes is the equal-flux energy (the inverse transform divides by the node
    # count, which the column weight dA / n carries).
    area = float(space.x[1] - space.x[0]) * float(space.y[1] - space.y[0])
    energy = float(_collect(problem, StatsSpec(names=("energy",)), state)["energy"])
    integrated = GRID.dt * area * float(np.sum(flux))
    assert abs(integrated - energy) <= (bound / peak) * energy
    # The column chunk changes the order of the sums alone.
    for chunk in (1, state.shape[0]):
        again = _collect(problem, spec, state, node_chunk=chunk)
        assert abs(float(again["peak_intensity"]) - peak) <= bound, chunk


def test_crystal_on_axis_is_the_window_centre():
    # SEP 8 section 6.5 note 3: the axis is laboratory z through the window centre,
    # which on the 16 x 8 grid is the node (i_x, i_y) = (8, 4), column 8 + 16 * 4 = 72
    # (FreeGrid.on_axis, the free route's reconstruction at x = y = 0).
    problem, _ = make_crystal_problem("cartesian")
    space = crystal_space("cartesian")
    assert isinstance(space, FreeGrid)
    i_x, i_y = space.n_x // 2, space.n_y // 2
    assert (i_x + space.n_x * i_y, space.x[i_x], space.y[i_y]) == (72, 0.0, 0.0)
    dx = float(space.x[1] - space.x[0])
    centre_x, centre_y = _centre(space)
    names = ("on_axis_intensity", "on_axis_spectrum", "peak_intensity")
    density = energy_weights(GRID.n_omega, GRID.dt, kind="field") / GRID.d_omega
    found = []
    for offset in (0.0, 2 * dx):
        # A linear phase in q displaces the beam in x; the tilt keeps a phase on
        # every column.
        state = _pulses(
            problem,
            *_TWO_PULSES,
            waist=60e-6,
            shift=(centre_x + offset, centre_y),
            tilt=(1.5e4, 0.0),
        )
        electric, magnetic, conditioning = _real_space(problem, state, space)
        axis = _axial_flux(
            coarse_analytic(electric[i_y, i_x], GRID.n_t),
            coarse_analytic(magnetic[i_y, i_x], GRID.n_t),
        )
        size = GRID.n_t * space.n_x * space.n_y
        rounding = fft_bound(size) + gamma(64) * conditioning
        values = _collect(problem, StatsSpec(names=names), state)
        expected = float(np.max(axis))
        intensity = float(values["on_axis_intensity"])
        assert abs(intensity - expected) <= rounding * float(values["peak_intensity"])
        spectrum = values["on_axis_spectrum"]
        assert spectrum.shape == (GRID.n_omega,)
        # Per bin, (eps0 c / 2) Re(E . C*) / d_omega times the bin's energy weight.
        reference = density * _axial_flux(electric[i_y, i_x], magnetic[i_y, i_x])
        scale = float(np.max(np.abs(reference)))
        assert np.all(np.abs(spectrum - reference) <= rounding * scale)
        found.append((intensity, rounding * float(values["peak_intensity"])))
    # Displaced by two nodes, the axis sees the beam's wing, not its centre.
    (centred, bound), (displaced, _) = found
    assert centred - displaced > 1e3 * bound
    assert displaced > 1e3 * bound


def test_crystal_plane_wave_peak_intensity_is_peak_power_total():
    # The plane wave's one column is the axis: peak_intensity is peak_power_total,
    # the same computation, bit for bit, and the on-axis statistics are the column's.
    plane, _ = make_crystal_problem("plane_wave")
    state = _pulses(plane, *_TWO_PULSES)
    names = (
        "peak_intensity",
        "peak_power_total",
        "on_axis_intensity",
        "on_axis_spectrum",
        "beam_spectrum",
    )
    values = _collect(plane, StatsSpec(names=names), state)
    assert values["peak_intensity"] == values["peak_power_total"]
    # Equal, and not one writable array behind two names.
    assert values["peak_intensity"] is not values["peak_power_total"]
    assert not np.shares_memory(values["peak_intensity"], values["peak_power_total"])
    alone = _collect(plane, StatsSpec(names=("peak_intensity",)), state)
    assert tuple(alone) == ("peak_intensity",)
    assert alone["peak_intensity"] == values["peak_power_total"]
    _, _, conditioning = _solved_fields(plane, state)
    total = float(values["peak_power_total"])
    # The same flux, its branches' signals summed before or after the products.
    bound = (fft_bound(GRID.n_t) + gamma(64) * conditioning) * total
    assert abs(float(values["on_axis_intensity"]) - total) <= bound
    # Per bin, E x H of two branches at one q is the equal-flux sum: the branches are
    # flux-orthogonal and each carries eps0 c |a|^2 / 2, to the eigen-rounding.
    beam = values["beam_spectrum"]
    interior = _interior()
    spectral = (gamma(64) * conditioning + gamma(16)) * beam[interior]
    assert np.all(
        np.abs(values["on_axis_spectrum"][interior] - beam[interior]) <= (spectral)
    )


def _second_moment(space, fluence: np.ndarray) -> float:
    """The free route's second-moment width of a nodal fluence, written out here.

    ``sqrt(2 <r^2>)`` about the centroid on a plane, ``2 sqrt(<x^2>)`` on a line,
    the 1/e^2 radius (half-width) of a Gaussian fluence either way.
    """
    x, y = np.meshgrid(np.asarray(space.x), np.asarray(space.y))
    weights = fluence / np.sum(fluence)
    dx2 = np.sum(weights * (x - np.sum(weights * x)) ** 2)
    if space.n_y == 1:
        return 2.0 * math.sqrt(dx2)
    dy2 = np.sum(weights * (y - np.sum(weights * y)) ** 2)
    return math.sqrt(2.0 * (dx2 + dy2))


def _resolved_beam(waist: float, shift: float):
    """An ordinary 30 fs pulse at 1030 nm, its beam centred at ``x = shift`` (m)."""
    base = quasi_cw_launch(
        branch=0, wavelength=WAVELENGTH, fwhm=30e-15, peak_field=1e7, waist=waist
    )

    def spec(admitted, box, grid, space):
        # The kernel's inverse transverse transform takes exp(-i k^(s) x0) to x0.
        moved = np.exp(-1j * np.asarray(space.k_x) * shift)[:, None, None]
        return np.where(
            (admitted & box[:, None])[:, None, :],
            base(admitted, box, grid, space) * moved,
            0.0,
        )

    return spec


def test_crystal_beam_radius_of_a_resolved_gaussian():
    # SEP 8 section 6.5 note 3, against the analytic Gaussian on a grid that resolves
    # it: a 60 um waist on a 64-sample line (spacing 9.4 um), whose product box
    # (|k| <= 1.68e5 rad/m) keeps all but exp(-(k_box w)^2 / 2) = 1e-22 of the
    # launch. The ordinary branch's field is y at every q_x, with
    # E(q) = a (k_z / k)^(-1/2) and the closure Z0 (H_y, -H_x) = a (k_z / k)^(1/2) in
    # equal-flux units. The fluence's integral is then sum |a|^2 (the factors' product
    # is 1), and its second moment, by Parseval, int |a'|^2 + int a^2 f_E' f_H' dq with
    # f_E' f_H' = -(k_z' / k_z)^2 / 4 = -q^2 / (4 k_z^4): for a(q) ~ exp(-q^2 w^2 / 4),
    # <x^2> = (w^2 / 4)(1 - 1 / (k w)^4), so the radius 2 sqrt(<x^2>) is
    # w (1 - 1 / (2 (k w)^4)), -3.7e-12 here (k = 1.66 omega / c). The rest is the
    # sums' rounding. Taken about the centroid, it does not move with the beam.
    space = LineGrid(300e-6, 64)
    waist = 60e-6
    wavenumber = 1.66 * 2.0 * math.pi / WAVELENGTH
    radii = []
    for shift in (0.0, 5 * 600e-6 / 64):
        case = crystal_case(
            space,
            MEDIUM,
            ORIENTATION,
            _resolved_beam(waist, shift),
            frame=FRAME,
            length=LENGTH,
            steps=1,
            grid=GRID,
        )
        problem = case.translation.problem
        state = problem.initial.field0
        # The product box keeps the launch: the transverse spectrum outside it.
        nodes = np.exp(-(np.asarray(space.x) ** 2) / waist**2)
        spectrum = np.abs(np.fft.fft(nodes)) ** 2
        kept = float(np.sum(spectrum[case.tables.product_box]) / np.sum(spectrum))
        assert kept == pytest.approx(1.0, rel=0.0, abs=4.0 * EPS)
        values = _collect(problem, StatsSpec(names=("beam_radius",)), state)
        radii.append(float(values["beam_radius"][0]))
    expected = waist * (1.0 - 0.5 / (wavenumber * waist) ** 4)
    # Two sums over the 64 x 129 samples and a square root.
    rounding = fft_bound(64) + gamma(64 * GRID.n_omega)
    for radius in radii:
        assert radius == pytest.approx(expected, rel=rounding, abs=0.0)
    assert radii[1] == pytest.approx(radii[0], rel=rounding, abs=0.0)


@pytest.mark.parametrize("kind", ["line", "cartesian"])
def test_crystal_beam_radius_of_a_gaussian(kind):
    # V-E6: a single-branch Gaussian of 1/e^2 intensity radius 60 um; the widths
    # against the discrete fluence on the same nodes, from the solver's E x H.
    problem, _ = make_crystal_problem(kind)
    space = crystal_space(kind)
    assert isinstance(space, FreeGrid)
    tables = _tables(problem)
    launch = quasi_cw_launch(
        branch=1, wavelength=WAVELENGTH, fwhm=30e-15, peak_field=1e8, waist=60e-6
    )
    state = launch(tables.admitted, tables.product_box, GRID, space)
    names = ("beam_radius", "fwhm_r")
    values = _collect(problem, StatsSpec(names=names), state)
    assert values["beam_radius"].shape == (2,)
    assert values["fwhm_r"].shape == ()
    electric, magnetic, conditioning = _real_space(problem, state, space)
    # Fluence by Parseval in time: the analytic signal's dt sum over t of
    # Re(E H*) is sum_b w_b Re(E_b H_b*) with the field grid's energy weights.
    weights = energy_weights(GRID.n_omega, GRID.dt, kind="field")
    fluence = _axial_flux(electric, magnetic) @ weights
    # Rounding in the wings, read as zero as the statistic reads it.
    fluence = np.maximum(fluence, 0.0)
    size = GRID.n_t * space.n_x * space.n_y
    rounding = fft_bound(size) + gamma(64) * conditioning
    moment = _second_moment(space, fluence)
    assert abs(float(values["beam_radius"][0]) - moment) <= rounding * moment
    # The threshold widths read the same fluence through the free route's helper.
    _, radius, fwhm = cartesian_fluence_widths(space.x, space.y, fluence.ravel())
    assert abs(float(values["beam_radius"][1]) - radius) <= rounding * radius
    assert abs(float(values["fwhm_r"]) - fwhm) <= rounding * fwhm
    # Not compared with the analytic 60 um: the product box keeps |k| up to half the
    # grid's largest, where this waist's spectrum is still 0.67 (y) and 0.20 (x) of
    # its peak on the plane, so the launch is a clipped Gaussian whose ringing widens
    # the discrete moment.


def test_crystal_plane_wave_refuses_the_widths():
    # A plane wave has no transverse profile (SEP 8 section 6.5).
    problem, _ = make_crystal_problem("plane_wave")
    state = _random_on_mask(problem, 24)
    for name in ("fwhm_r", "beam_radius"):
        pattern = (
            rf"^{name} is unavailable on the plane-wave crystal route: a plane wave "
            "has no transverse profile"
        )
        with pytest.raises(BackendError, match=pattern):
            _collect(problem, StatsSpec(names=("energy", name)), state)


def test_crystal_widths_of_a_dark_plane_are_nan():
    # The catalogue's widths are NaN where the fluence defines none, as on the
    # free-space routes; every other statistic must still be finite.
    problem, _ = make_crystal_problem("cartesian")
    dark = np.zeros((_tables(problem).admitted.shape[0], 2, GRID.n_omega), complex)
    names = ("beam_radius", "fwhm_r", "peak_intensity")
    values = _collect(problem, StatsSpec(names=names), dark)
    assert np.all(np.isnan(values["beam_radius"]))
    assert np.isnan(values["fwhm_r"])
    assert values["peak_intensity"] == 0.0
    axis = _collect(problem, StatsSpec(names=("on_axis_intensity",)), dark)
    assert axis["on_axis_intensity"] == 0.0
    # A finite state whose energy overflows: refused by the statistic's name.
    huge = dark.copy()
    huge[_tables(problem).admitted[:, None, :] & (np.arange(2) == 0)[:, None]] = 1e200
    with (
        np.errstate(over="ignore"),
        pytest.raises(BackendError, match="statistic energy is not finite"),
    ):
        _collect(problem, StatsSpec(names=("energy",)), huge)


@pytest.mark.parametrize("value", [np.inf, np.nan])
@pytest.mark.parametrize("names", [("beam_radius",), ("fwhm_r", "energy")])
def test_crystal_statistics_refuse_a_state_that_is_not_finite(value, names):
    # Refused at the collector's entry by the statistics asked, as a BackendError,
    # before a reduction meets it: the widths' helper would raise a grid error after
    # a RuntimeWarning (inf times 0), which the suite's warnings-as-errors catches.
    problem, _ = make_crystal_problem("cartesian")
    broken = _random_on_mask(problem, 26)
    broken[0, 0, 40] = value
    pattern = rf"statistics \[{', '.join(repr(n) for n in names)}\] on the .* finite"
    with pytest.raises(BackendError, match=pattern):
        _collect(problem, StatsSpec(names=names), broken)


# --- The refusals of the collector ---------------------------------------------------

_TIME_DOMAIN = ("peak_power", "peak_power_window", "peak_power_total", "analytic_flux")

_REAL_SPACE = (
    "peak_intensity",
    "on_axis_intensity",
    "on_axis_spectrum",
    "fwhm_r",
    "beam_radius",
)

_READINGS = ("absorbed_power", "absorbed_energy", "mask_shares", "product_margin_share")


@functools.cache
def _odd_problem(name: str):
    """A dark problem on an odd transverse grid: 15 nodes on a line, 15 x 9 nodes.

    LineGrid and FreeGrid take any node count, odd ones included; the shared crystal,
    frame, thresholds and time grid (n_t = 256: the grid classes give a power of two
    here, so the odd sizes are the transverse ones).
    """
    space = (
        LineGrid(300e-6, 15) if name == "line_15" else FreeGrid(300e-6, 15, 300e-6, 9)
    )

    def dark(admitted, _box, grid, _space):
        return np.zeros((admitted.shape[0], 2, grid.n_omega), dtype=complex)

    case = crystal_case(
        space, MEDIUM, ORIENTATION, dark, frame=FRAME, length=LENGTH, steps=8, grid=GRID
    )
    return case.translation.problem, space


@pytest.mark.parametrize("name", ["line", "cartesian", "line_15", "cartesian_15x9"])
def test_every_statistic_is_the_same_at_any_node_chunk(name):
    # SEP 8 section 6.8: the node chunk bounds the temporaries and changes only the
    # grouping of the sums and of the batched transforms. Every admitted statistic of
    # a two-branch beam, at a chunk of one node and of every node, agrees to the
    # transforms' rounding (fft_bound of n_t and of the node count) and the sums'
    # (gamma of the state's size), of the statistic's largest entry; the readings,
    # passed in, come back as given. On the shared 16-node line and 16 x 8 grid and
    # on odd node counts, 15 and 15 x 9, whose last chunk is short at any chunk but
    # one and every node. Measured 1.1e-15 at most (analytic_flux, 16 x 8) against
    # 2.2e-12 to 9.6e-12: the bounds are the suite's worst cases for the transforms
    # and the sums, which a regrouping's typical rounding undercuts by three orders.
    if name in ("line", "cartesian"):
        problem, _ = make_crystal_problem(name)
        space = crystal_space(name)
    else:
        problem, space = _odd_problem(name)
    # The beam at the window's centre, where its widths are defined.
    assert not isinstance(space, PlaneWaveGrid)
    centre = (-float(space.x[0]), -float(space.y[0]))
    state = _pulses(problem, *_TWO_PULSES, shift=centre)
    windows = np.array([[-np.inf, 2e15], [2e15, np.inf]])
    regions = np.array([[-np.inf, 0.0, -np.inf, np.inf]])
    spec = StatsSpec(
        names=tuple(sorted(CRYSTAL_STATISTICS)),
        energy_windows=windows,
        spectral_regions=regions,
    )
    readings = CrystalReadings(
        absorbed_energy=np.array([1e-9, 2e-9]),
        mask_shares=MaskShares(below=2.0, above=0.0, off_mask=1e-4, on_mask=1.0),
    )
    n_columns = state.shape[0]
    one, every = (
        _collect(problem, spec, state, node_chunk=chunk, readings=readings)
        for chunk in (1, n_columns)
    )
    assert set(one) == set(every) == CRYSTAL_STATISTICS
    rounding = fft_bound(GRID.n_t) + fft_bound(n_columns) + gamma(state.size)
    for statistic in sorted(CRYSTAL_STATISTICS):
        found, reference = np.asarray(one[statistic]), np.asarray(every[statistic])
        assert found.shape == reference.shape, statistic
        # A width the fluence does not define is NaN at both chunks.
        defined = np.isfinite(reference)
        assert np.array_equal(defined, np.isfinite(found)), statistic
        assert np.any(defined), statistic
        scale = float(np.max(np.abs(reference[defined])))
        difference = np.abs(found[defined] - reference[defined])
        assert np.all(difference <= rounding * scale), statistic


_INTERPOLATED = (
    "energy",
    "branch_energy",
    "energy_window",
    "spectral_flux",
    "branch_spectrum",
    "peak_power",
    "peak_power_total",
    "analytic_flux",
    "peak_intensity",
    "on_axis_intensity",
    "beam_radius",
    "product_margin_share",
)
"""Statistics of each family: whole-plane, time-domain, real-space, a reading."""


def test_statistics_at_an_interpolated_plane_are_the_interpolated_state_s(
    monkeypatch,
):
    # A plane inside an accepted step (0.37 L, steps of at most L / 4) observes the
    # step's interpolated state, installed as the state: every statistic there is
    # the collector's evaluation of that state, bit for bit, at the run's node chunk,
    # and the stored field is that state. The shared line (d != 0), adaptive.
    problem, request = make_crystal_problem("line")
    plane = 0.37 * LENGTH
    stepper = dataclasses.replace(
        request.stepper,
        schedule=None,
        interpolate_planes=True,
        save_planes=[plane, LENGTH],
        dz_max=LENGTH / 4,
        dz_init=LENGTH / 4,
    )
    windows = np.array([[-np.inf, 2e15], [2e15, np.inf]])
    spec = StatsSpec(names=_INTERPOLATED, energy_windows=windows)
    request = describe_run(stepper, stats=spec)
    validate_run(problem, request)
    held: list[tuple[float, np.ndarray]] = []
    hold = workspace_module.NumpyWorkspace.hold_interpolated

    def spy(self, state, *, start, dz, position):
        held.append((position, np.array(state)))
        hold(self, state, start=start, dz=dz, position=position)

    monkeypatch.setattr(workspace_module.NumpyWorkspace, "hold_interpolated", spy)
    backend = NumpyRefBackend(problem, request, grid=GRID)
    workspace = backend.workspace
    workspace.bind_crystal_statistics(mask_warning=None)  # a test value
    result = run(backend, problem, request)
    chunk = workspace.node_chunk
    backend.close()
    assert [position for position, _ in held] == [plane]
    state = held[0][1]
    observed = result.observations[1]
    assert observed.z == plane
    assert np.array_equal(result.fields[1], state)
    expected = _collect(problem, spec, state, node_chunk=chunk)
    for name in _INTERPOLATED:
        assert np.array_equal(observed.stats[name], expected[name]), name
    # Not the end's: the landed end reads another state.
    assert not np.array_equal(
        result.observations[2].stats["peak_power"], observed.stats["peak_power"]
    )


def test_the_collector_builds_every_admitted_statistic():
    built = set(_WHOLE_PLANE) | set(_TIME_DOMAIN) | set(_REAL_SPACE) | set(_READINGS)
    assert built == CRYSTAL_STATISTICS


def test_crystal_absorbed_energy_reads_its_reading():
    problem, _ = make_crystal_problem("line")
    state = _random_on_mask(problem, 23)
    spec = StatsSpec(names=("absorbed_energy", "energy"))
    with pytest.raises(BackendError, match=r"CrystalReadings\.absorbed_energy"):
        _collect(problem, spec, state)
    empty = CrystalReadings(absorbed_energy=None, mask_shares=None)
    with pytest.raises(BackendError, match="absorbed_energy on the line crystal"):
        _collect(problem, spec, state, readings=empty)
    reading = np.array([1e-9, 2e-9])
    readings = CrystalReadings(absorbed_energy=reading, mask_shares=None)
    values = _collect(problem, spec, state, readings=readings)
    assert tuple(values) == ("absorbed_energy", "energy")
    assert np.array_equal(values["absorbed_energy"], reading)
    assert values["absorbed_energy"] is not reading
    alone = _collect(
        problem, StatsSpec(names=("absorbed_energy",)), state, readings=readings
    )
    assert tuple(alone) == ("absorbed_energy",)


@pytest.mark.parametrize(
    ("absorbed", "shares", "match"),
    [
        (np.zeros(3), None, "absorbed_energy must be"),
        (np.array([0.0, math.nan]), None, "absorbed_energy must be"),
        (np.zeros(2, dtype=np.float32), None, "absorbed_energy must be"),
        (None, (0.0, 0.0, 0.0, 1.0), "mask_shares must be a MaskShares"),
    ],
)
def test_crystal_readings_refuse_malformed_readings(absorbed, shares, match):
    with pytest.raises(BackendError, match=match):
        # Past the runtime check of the annotations, as production calls it.
        readings = CrystalReadings.__new__(CrystalReadings)
        unchecked(CrystalReadings.__init__)(
            readings, absorbed_energy=absorbed, mask_shares=shares
        )


@pytest.mark.parametrize(
    "first",
    ["solprop.backends.crystal_statistics", "solprop.backends.numpy_ref.crystal_pass"],
)
def test_crystal_statistics_imports_first_and_alone(tmp_path, first):
    # The collector and the reference backend's pass share the energy and the mask
    # record; whichever a fresh interpreter imports first, the other must follow.
    script = tmp_path / "first.py"
    script.write_text(
        f"import {first}\n"
        "from solprop.backends import crystal_statistics\n"
        "from solprop.backends.numpy_ref import crystal_pass\n"
        "assert crystal_pass.MaskShares is crystal_statistics.MaskShares\n"
        "assert crystal_pass.crystal_energy is crystal_statistics.crystal_energy\n"
        "assert crystal_pass.off_mask_energy is crystal_statistics.off_mask_energy\n",
        encoding="utf-8",
    )
    run_python(script)


def test_crystal_readings_hold_a_mask_diagnostic():
    shares = MaskShares(below=1.0, above=0.0, off_mask=0.0, on_mask=2.0)
    assert (
        CrystalReadings(absorbed_energy=None, mask_shares=shares).mask_shares is shares
    )


@pytest.mark.parametrize("level", [0.0, -1.0, math.inf, math.nan, True, "1e-3"])
def test_check_mask_warning_refuses_a_level_that_is_not_finite_and_positive(level):
    with pytest.raises(BackendError, match="mask-share warning level"):
        unchecked(check_mask_warning)(level)


def test_check_mask_warning_takes_none_and_numbers():
    assert check_mask_warning(None) is None
    assert check_mask_warning(np.float32(0.5)) == 0.5
    assert type(check_mask_warning(2)) is float


def test_collect_crystal_refuses_malformed_calls():
    problem, _ = make_crystal_problem("cartesian")
    state = _random_on_mask(problem, 24)
    spec = StatsSpec(names=("energy",))
    with pytest.raises(BackendError, match=r"^omega0 is unavailable on the crystal"):
        _collect(problem, StatsSpec(names=("energy", "omega0")), state)
    with pytest.raises(BackendError, match="at least 1, got 0"):
        _collect(problem, spec, state, node_chunk=0)
    with pytest.raises(BackendError, match=r"state of shape \(128, 2, 129\)"):
        unchecked(collect_crystal)(
            spec,
            state[:, :1],
            0.0,
            grid=GRID,
            problem=problem,
            tables=_tables(problem),
            node_chunk=5,
            mask_warning=None,
        )
    with pytest.raises(BackendError, match="mask-share warning level"):
        collect_crystal(
            spec,
            state,
            0.0,
            grid=GRID,
            problem=problem,
            tables=_tables(problem),
            node_chunk=5,
            mask_warning=math.nan,
        )
    broken = state.copy()
    broken[3, 0, 40] = math.inf
    with pytest.raises(BackendError, match=r"\['energy'\] .* need a finite state"):
        _collect(problem, spec, broken)
    free, _, initial, grid = _free_problem()
    with pytest.raises(BackendError, match=f"on a grid of {grid.n_omega} bins"):
        _collect(problem, spec, state, grid=grid)
    with pytest.raises(BackendError, match="need a crystal route, got the"):
        unchecked(collect_crystal)(
            spec,
            initial,
            0.0,
            grid=grid,
            problem=free,
            tables=_tables(problem),
            node_chunk=5,
            mask_warning=None,
        )


# --- The workspace's statistics on the crystal route --------------------------------


@pytest.mark.parametrize("kind", KINDS)
def test_workspace_stats_need_the_mask_warning_level_bound(kind):
    problem, request = make_crystal_problem(kind)
    workspace = NumpyRefBackend(problem, request, grid=GRID).workspace
    state = _random_on_mask(problem, 25)
    workspace.load(state, None, z=0.0, resume=False)
    spec = StatsSpec(names=("energy", "branch_energy"))
    # An empty request needs no level: the run loop asks at every observation.
    assert workspace.stats(StatsSpec(), 0.0) == {}
    with pytest.raises(BackendError, match="bind_crystal_statistics"):
        workspace.stats(spec, 0.0)
    workspace.bind_crystal_statistics(mask_warning=None)
    values = workspace.stats(spec, 0.0)
    direct = _collect(problem, spec, state, node_chunk=workspace.node_chunk)
    for name in spec.names:
        assert np.array_equal(values[name], direct[name])
    workspace.bind_crystal_statistics(mask_warning=_MASK_WARNING)
    assert np.array_equal(workspace.stats(spec, 0.0)["energy"], direct["energy"])


@pytest.mark.parametrize("level", [0.0, math.inf, math.nan, -2.0])
def test_workspace_bind_crystal_statistics_refuses_an_invalid_level(level):
    problem, request = make_crystal_problem("plane_wave")
    workspace = NumpyRefBackend(problem, request, grid=GRID).workspace
    with pytest.raises(BackendError, match="mask-share warning level"):
        workspace.bind_crystal_statistics(mask_warning=level)


def test_workspace_bind_crystal_statistics_refuses_another_route():
    problem, request, _, grid = _free_problem()
    workspace = NumpyRefBackend(problem, request, grid=grid).workspace
    with pytest.raises(BackendError, match="spatial route"):
        workspace.bind_crystal_statistics(mask_warning=None)


# --- The magnetic map from the route's tables (SEP 8 section 6.5) -------------------


def _square_tables(count: int):
    """The Cartesian case's tables cut to `count` columns and `count` bins.

    With as many columns as bins, a q passed flat would broadcast along frequency
    without an error.
    """
    problem, _ = make_crystal_problem("cartesian")
    tables = _tables(problem)
    columns = np.array([0, 1, 18, 37, 54, 75, 100, 127])[:count]
    active = np.flatnonzero(tables.admitted[0])
    bins = np.unique(
        np.concatenate([[tables.anchor_bin], active[:: len(active) // (count - 1)]])
    )[:count]
    assert tables.anchor_bin in bins and len(bins) == count
    q = tables.q[columns]
    margin = TEST_THRESHOLDS.product_margin
    box = np.all(np.abs(q) <= margin * np.max(np.abs(q), axis=0), axis=1)
    cut = CrystalTables(
        field_map=hold(np.ascontiguousarray(tables.field_map[columns][..., bins])),
        admitted=hold(np.ascontiguousarray(tables.admitted[columns][:, bins])),
        q=hold(np.ascontiguousarray(q)),
        column_weight=hold(tables.column_weight[columns].copy()),
        product_box=hold(box),
        d_lab=tables.d_lab,
        spectral_rate=hold(tables.spectral_rate[bins].copy()),
        transverse_rate=hold(tables.transverse_rate[columns].copy()),
        evanescent_rate=tables.evanescent_rate,
        beta1=tables.beta1,
        anchor_bin=int(np.flatnonzero(bins == tables.anchor_bin)[0]),
        gauge_rule=tables.gauge_rule,
        frame=tables.frame,
        thresholds=tables.thresholds,
    )
    operator = np.ascontiguousarray(_operator(problem)[columns][..., bins])
    return cut, operator, GRID.omega[bins]


def test_magnetic_field_map_takes_the_tables_layout():
    count = 8
    tables, operator, omega = _square_tables(count)
    assert tables.admitted.shape == (count, count)
    assert np.all(tables.admitted)
    magnetic = magnetic_field_map(tables, operator, omega)
    assert magnetic.shape == (count, 3, 2, count)
    # Per sample: the electric map's column, k_z from the per-sample solver.
    permittivity = MEDIUM.permittivity_lab(omega, ORIENTATION)
    looped = np.empty_like(magnetic)
    largest = 0.0
    for column in range(count):
        q_x, q_y = tables.q[column]
        solved = forward_branches(
            permittivity,
            omega,
            np.full(count, q_x),
            np.full(count, q_y),
            separation_margin=TEST_THRESHOLDS.separation_margin,
        )
        k_z = np.asarray(solved.k_z)
        recovered = -np.imag(operator[column]).T + tables.beta1 * omega[:, None]
        # Exact while 1/2 <= k_z / (beta1 omega) <= 2, as here (Sterbenz); the
        # rounding of beta1 omega otherwise.
        ratio = k_z / (tables.beta1 * omega[:, None])
        assert np.all((ratio >= 0.5) & (ratio <= 2.0))
        largest = max(largest, float(np.max(np.abs(recovered - k_z) / k_z)))
        for bin_ in range(count):
            looped[column, :, :, bin_] = magnetic_map(
                tables.field_map[column, :, :, bin_],
                k_z[bin_],
                np.array(omega[bin_]),
                np.array(q_x),
                np.array(q_y),
            )
    assert largest <= 4 * EPS
    scale = float(np.max(np.abs(looped)))
    assert np.all(np.abs(magnetic - looped) <= 4 * EPS * scale)


def test_magnetic_field_map_of_a_chunk_and_off_the_mask():
    problem, _ = make_crystal_problem("line")
    tables = _tables(problem)
    operator = _operator(problem)
    whole = magnetic_field_map(tables, operator, GRID.omega)
    chunk = magnetic_field_map(tables, operator, GRID.omega, columns=slice(3, 7))
    assert np.array_equal(chunk, whole[3:7])
    assert np.all(
        whole[np.broadcast_to(~tables.admitted[:, None, None, :], whole.shape)] == 0.0
    )
    with pytest.raises(BackendError, match="the magnetic map needs an operator"):
        unchecked(magnetic_field_map)(tables, operator[:, :1], GRID.omega)
