# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The crystal route's statistics at the backend doors (SEP 8 section 6.5).

Which statistics the crystal route admits, at the doors that hold a problem: the run
loop's gate, the reference backend's own admission, and the per-executor
``statistics_unavailable``. Each must take the crystal branch first, the plane wave
included, which has no geometry to say it is not modal.
"""

import functools
import importlib
import inspect
import math
import re
from pathlib import Path

import numpy as np
import pytest

from backends.crystal_cases import (
    GRID,
    KINDS,
    LENGTH,
    MEDIUM,
    ORIENTATION,
    TEST_THRESHOLDS,
    WAVELENGTH,
    make_crystal_problem,
)
from backends.spatial_cases import make_problem
from bounds import EPS, gamma
from builders import biaxial_medium, run_python
from runtime_types import unchecked
from solprop._ownership import hold
from solprop.backends.crystal_statistics import (
    CrystalReadings,
    check_mask_warning,
    collect_crystal,
    magnetic_field_map,
)
from solprop.backends.numpy_ref import NumpyRefBackend
from solprop.backends.numpy_ref import statistics as reference_statistics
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
from solprop.grid import FieldGrid, FreeGrid
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.spatial import SpatialMedium
from solprop.stats import StatsSpec
from solprop.stats.catalogue import CATALOGUE, CRYSTAL_STATISTICS
from solprop.stepper import FixedSchedule, PIController
from solprop.translate import crystal
from solprop.translate.crystal_assembly import assemble_crystal
from solprop.translate.crystal_tables import CrystalTables
from solprop.translate.routes import crystal_tables_of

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
def test_the_reference_backend_refuses_crystal_statistics_by_name(kind):
    # Translation admits them; the reference backend does not build every one yet,
    # and says which, rather than failing in a branch written for another route.
    problem, request = make_crystal_problem(kind)
    statistics = NumpyRefBackend(problem, request, grid=GRID).workspace.statistics
    names = ("energy", "peak_power", "absorbed_power")
    with pytest.raises(
        BackendError,
        match=r"\['peak_power', 'absorbed_power'\] on the .* not built yet",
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
    # Two sums of the same non-negative terms in different orders.
    assert abs(float(values["branch_energy"].sum()) - energy) <= 4 * EPS * energy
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


@functools.cache
def _biaxial_problem():
    """A Cartesian problem in a biaxial crystal tilted off every laboratory axis.

    Degeneracy cone on this grid: 0.039 rad (degeneracy_cone), far inside the optic
    axes' distance from z less the angular margin.
    """
    space = FreeGrid(300e-6, 16, 300e-6, 8)
    medium = biaxial_medium(1.5, 1.6, 1.7)
    orientation = CrystalOrientation.from_wave_normal(0.4, 0.3, 0.7)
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
    assert float(np.max(q_x)) == pytest.approx(nyquist, rel=8 * EPS, abs=0.0)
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


# --- The refusals of the collector ---------------------------------------------------

_NOT_BUILT = (
    "peak_power",
    "peak_power_window",
    "peak_power_total",
    "analytic_flux",
    "peak_intensity",
    "on_axis_intensity",
    "on_axis_spectrum",
    "fwhm_r",
    "beam_radius",
    "absorbed_power",
    "mask_shares",
    "product_margin_share",
)


def test_the_built_and_unbuilt_statistics_partition_the_admitted_set():
    built = set(_WHOLE_PLANE) | {"absorbed_energy"}
    assert built.isdisjoint(_NOT_BUILT)
    assert built | set(_NOT_BUILT) == CRYSTAL_STATISTICS


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("name", _NOT_BUILT)
def test_crystal_statistics_not_built_yet_are_refused_by_name(kind, name):
    problem, _ = make_crystal_problem(kind)
    state = _random_on_mask(problem, 22)
    windows = np.array([[-np.inf, np.inf]])
    spec = StatsSpec(names=("energy", name), energy_windows=windows)
    pattern = (
        "plane-wave crystal route: a plane wave has no transverse profile"
        if kind == "plane_wave" and name in ("fwhm_r", "beam_radius")
        else rf"\['{name}'\] on the .* route are not built yet"
    )
    with pytest.raises(BackendError, match=pattern):
        _collect(problem, spec, state)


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
    with pytest.raises(BackendError, match="statistic energy is not finite"):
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
