# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The boundary monitor on the crystal route (SEP 8 section 6.5).

The monitor reads the stored branch amplitudes with the tables' column weights,
``P(t) = sum_c w_c sum_j x_{j,c}(t)^2`` with ``x_{j,c}`` each column's real signal on
the coarse time samples (``numpy.fft.irfft``), through the unchanged
:class:`solprop.monitor.BoundaryMonitor`. It watches the time window's edges; a
transverse edge is refused, and so is a monitor built without the column weights, on
every path that binds one.
"""

import dataclasses
import math

import numpy as np
import pytest

from backends.crystal_cases import FRAME, GRID, KINDS
from backends.crystal_runs import centroid, crystal_case, extraordinary_index
from bounds import EPS, fft_bound, gamma
from builders import uniaxial_medium
from sessions.executors import IDENTITY, Started, drive
from sessions.runs import final_field, run
from solprop.backends.crystal_statistics import crystal_monitor_refusal
from solprop.backends.numpy_ref.backend import NumpyRefBackend
from solprop.backends.numpy_ref.session import HostPrepared, HostSession
from solprop.backends.session import Start
from solprop.boundaries import absorber
from solprop.constants import EPS0, C
from solprop.crystal import CrystalFrame, CrystalOrientation
from solprop.driver import Simulation
from solprop.exceptions import BackendError
from solprop.fourier import energy_weights
from solprop.grid import FreeGrid, LineGrid, PlaneWaveGrid
from solprop.monitor import BoundaryCheck, BoundaryMonitor
from solprop.stats import StatsSpec
from solprop.translate.problem import Translation, validate_run
from solprop.translate.run_request import describe_run
from solprop.transverse_monitor import TransverseEdge

LINEAR = uniaxial_medium(1.66, 1.55)
"""The builder's crystal with ``d = 0``: every run here is linear."""

THETA = 0.4
"""The optic axis's angle from laboratory z, rad, in the xz plane."""

ORIENTATION = CrystalOrientation.from_wave_normal(THETA, 0.0)

SPACES = {
    "plane_wave": PlaneWaveGrid(),
    "line": LineGrid(300e-6, 16),
    "cartesian": FreeGrid(300e-6, 16, 300e-6, 8),
}
"""The builder's grids (degeneracy cone 0 to 0.037 rad)."""

TEMPORAL = dataclasses.replace(
    absorber(GRID, boundary_length=1e-2), spectral_rate=np.zeros(GRID.n_omega)
)
"""The temporal collar alone (no spectral rate)."""

EDGE = 0.5 * GRID.n_t * GRID.dt
"""Half the time window, s."""

T0 = 6.0e-14
"""The pulse's centre, s: on the collar's ramp and in the high guard."""


BOTH = (1.0, 0.6 * np.exp(0.4j))
"""The two branches' amplitudes of a launch on both, their phases unequal."""


def _edge_pulse(*, shift: float = 0.0, branches=BOTH):
    """A 10 fs, 1030 nm pulse at :data:`T0` at every node of a 75 um beam.

    Its centre is displaced by `shift` in x (m); `branches` are the two branches'
    complex amplitudes. Periodic in time; zero off M and outside the box.
    """

    def spec(admitted, box, grid, space):
        t = np.asarray(grid.t)
        period = grid.n_t * grid.dt
        omega = 2.0 * math.pi * C / 1030e-9
        field = np.zeros_like(t)
        for image in (-1, 0, 1):
            delay = t - T0 - image * period
            envelope = np.exp(-2.0 * math.log(2.0) * delay**2 / (10e-15) ** 2)
            field += 1e7 * envelope * np.cos(omega * delay)
        temporal = np.fft.rfft(field)
        if isinstance(space, PlaneWaveGrid):
            transverse = np.ones(1, dtype=complex)
        else:
            x, y = np.asarray(space.x), np.asarray(space.y)
            squared = np.add.outer(y**2, (x - shift) ** 2)
            transverse = np.fft.fft2(np.exp(-squared / 75e-6**2)).ravel()
        launch = np.zeros((transverse.size, 2, grid.n_omega), dtype=complex)
        for branch, amplitude in enumerate(branches):
            launch[:, branch] = amplitude * transverse[:, None] * temporal
        return np.where((admitted & box[:, None])[:, None, :], launch, 0.0)

    return spec


def _case(kind, launch, *, steps=4, length=1e-4, frame=FRAME, absorber_=None):
    return crystal_case(
        SPACES[kind],
        LINEAR,
        ORIENTATION,
        launch,
        frame=frame,
        length=length,
        steps=steps,
        grid=GRID,
        absorber=absorber_,
        absorber_scheme="split_step" if absorber_ is not None else "nonlinear",
    )


def _requested(case, names: tuple[str, ...]) -> Translation:
    problem, request = case.translation
    request = describe_run(request.stepper, stats=StatsSpec(names=names))
    validate_run(problem, request)
    return Translation(problem, request)


def _monitor(
    case, *, rate=None, split=False, check: BoundaryCheck | None = None
) -> BoundaryMonitor:
    return BoundaryMonitor.build(
        GRID,
        rate,
        BoundaryCheck() if check is None else check,
        columns=case.tables.column_weight,
        split=split,
    )


def _proxy(state, columns) -> np.ndarray:
    """sum_c w_c sum_j x_{j,c}(t)^2, each column's real signal, written here."""
    signal = np.fft.irfft(state, GRID.n_t, axis=-1)
    return np.einsum("c,cjt->t", columns, signal**2)


def _node_signals(state, space) -> np.ndarray:
    """Each laboratory node's real signal, (n_nodes, 2, n_t), by the kernel's
    inverse transverse transform."""
    if isinstance(space, PlaneWaveGrid):
        nodes = state
    else:
        n_x, n_y = len(space.x), len(space.y)
        shaped = state.reshape(n_y, n_x, *state.shape[1:])
        nodes = np.fft.ifft2(shaped, axes=(0, 1)).reshape(state.shape)
    return np.fft.irfft(nodes, GRID.n_t, axis=-1)


@pytest.mark.parametrize("kind", KINDS)
def test_crystal_monitor_reads_the_branch_power(kind):
    # SEP 8 section 6.5's monitor row: built with columns=tables.column_weight and
    # bound with bind_monitor, it reads the proxy sum_c w_c sum_j sum_t x^2, and its
    # guards' and collar's energies, as written here with irfft, to a sum's rounding
    # (gamma(n) of the total: measured 0 to 6e-17). A pulse near the high edge reads
    # in the high guard, not the low one.
    case = _case(kind, _edge_pulse())
    problem, request = case.translation
    backend = NumpyRefBackend(problem, request, grid=GRID)
    workspace = backend.workspace
    state = np.array(problem.initial.field0)
    workspace.load(state, None, z=0.0, resume=False)
    monitor = _monitor(case)
    workspace.bind_monitor(monitor)
    reading = workspace.reading()
    power = _proxy(state, case.tables.column_weight)
    total = float(np.sum(power))
    bound = gamma(state.size) * total
    assert abs(reading.total - total) <= bound
    t = np.asarray(GRID.t)
    span = GRID.n_t * GRID.dt
    edge = 0.5 * span - BoundaryCheck().guard_fraction * span
    low = float(np.sum(power[t < -edge]))
    high = float(np.sum(power[t > edge]))
    collar = float(power @ (1.0 - np.asarray(GRID.t_collar.window(t))))
    found = np.asarray(reading.regions)
    assert abs(found[0] - low) <= bound
    assert abs(found[1] - high) <= bound
    assert abs(found[2] - collar) <= bound
    assert found[3] == 0.0  # no temporal collar rate
    assert found[1] > 10.0 * found[0]
    # The proxy's total is the laboratory field's (transverse Parseval, the node
    # weights being uniform): sum_nodes w_node x_node^2 summed over time.
    nodes = _node_signals(state, case.space)
    node_weight = case.tables.column_weight[0] * len(case.tables.column_weight)
    assert abs(node_weight * float(np.sum(nodes**2)) - total) <= 2 * bound
    backend.close()


def _after_split(state, space, rate, dz) -> np.ndarray:
    """The state after the split temporal collar at every node, before the mask."""
    nodes = _node_signals(state, space)
    spectra = np.fft.rfft(nodes * np.exp(-0.5 * rate * dz), axis=-1)
    if isinstance(space, PlaneWaveGrid):
        return spectra
    n_x, n_y = len(space.x), len(space.y)
    shaped = spectra.reshape(n_y, n_x, *spectra.shape[1:])
    return np.fft.fft2(shaped, axes=(0, 1)).reshape(spectra.shape)


@pytest.mark.parametrize("kind", ["plane_wave", "line"])
def test_crystal_monitor_split_sums_match_the_absorbed_account(kind):
    # SEP 8 sections 6.5 and 6.6, a beam real and even in x (centred): the split
    # monitor's removal is sum_c w_c sum_j sum_t x^2 (1 - exp(-alpha dz)), written
    # here, and times eps0 c dt it is the step's part of absorbed_energy[1] less the
    # mask's part, except for the after-split content at the zero and Nyquist bins,
    # which energy_weights weighs half of what the real-signal Parseval does:
    # eps0 c dt taken = (increment - mask) - (eps0 c / 2)(dt / n_t) sum_c w_c
    # (|b_0|^2 + |b_N|^2), b the after-split state (the test's own split). The
    # residual is rounding, bounded by the energies' sums (2 gamma(n) U) and the
    # transform pairs (measured 4e-19 U on the plane wave, 2e-16 U on the line, against
    # 1e-12 and 3e-12 U). The end-bin energy, 1.95e-12 of the increment (7e-15 U), is
    # below that bound, so the bound does not discriminate it.
    case = _case(kind, _edge_pulse(), steps=16, absorber_=TEMPORAL)
    problem, request = _requested(case, ("absorbed_energy",))
    tables = case.tables
    backend = NumpyRefBackend(problem, request, grid=GRID)
    workspace = backend.workspace
    rate = np.asarray(problem.responses.temporal_absorber)
    monitor = _monitor(case, rate=rate, split=True)
    state = np.array(problem.initial.field0)
    workspace.load(state, None, z=0.0, resume=False)
    workspace.bind_monitor(monitor)
    dz = 1e-4 / 16
    before = workspace.absorbed_ledger
    finished, record = workspace.finish(state, dz)
    workspace.install(finished)
    after = workspace.absorbed_ledger
    assert before is not None
    assert after is not None
    columns = tables.column_weight
    power = _proxy(state, columns)
    taken = float(power @ -np.expm1(-rate * dz))
    assert abs(record.removed - taken) <= gamma(GRID.n_t + state.size) * taken
    assert record.removed == float(monitor.split_sums(state, dz)[0])
    increment = after.temporal - before.temporal
    mask = after.mask_after_split - before.mask_after_split
    split = _after_split(state, case.space, rate, dz)
    end = (
        0.5
        * EPS0
        * C
        * GRID.dt
        / GRID.n_t
        * float(
            np.sum(
                columns[:, None]
                * (np.abs(split[..., 0]) ** 2 + np.abs(split[..., -1]) ** 2)
            )
        )
    )
    assert end > 1e-13 * increment
    weights = energy_weights(GRID.n_omega, GRID.dt, kind="field")
    energy = (
        0.5
        * EPS0
        * C
        * float(np.sum(columns[:, None, None] * np.abs(state) ** 2 * weights))
    )
    n_nodes = len(columns)
    bound = (2 * gamma(state.size) + fft_bound(GRID.n_t) + fft_bound(n_nodes)) * energy
    residual = EPS0 * C * GRID.dt * record.removed - (increment - mask - end)
    assert abs(residual) <= bound
    backend.close()


def test_crystal_monitor_reads_a_walked_off_beam():
    # SEP 8 section 6.5: on the crystal the extraordinary beam walks off its wave
    # normal (tan rho = n^2 (1/n_e^2 - 1/n_o^2) sin(2 theta) / 2 = 0.0516 here), toward
    # one transverse edge. The monitor watches the time window's edges only, summed
    # over every column, so its reading follows the light wherever the beam goes in
    # the transverse window: with the pulse near the high time edge (the frame on the
    # extraordinary branch, so the pulse stays there), the high guard reads more than
    # the low one before and after the walk, and its total is the laboratory field's
    # time-integrated power over the nodes. Its transverse edges are not watched (a
    # transverse edge is refused, below).
    n_o, n_e = 1.66, 1.55
    index = extraordinary_index(n_o, n_e, THETA)
    tan_rho = 0.5 * index**2 * (1.0 / n_e**2 - 1.0 / n_o**2) * math.sin(2 * THETA)
    length = 1.5e-3
    frame = CrystalFrame.branch("extraordinary", wavelength=1030e-9)
    case = _case(
        "line", _edge_pulse(branches=(0.0, 1.0)), steps=2, length=length, frame=frame
    )
    problem, request = case.translation
    launch = np.array(problem.initial.field0)
    final = final_field(NumpyRefBackend(problem, request, grid=GRID), problem, request)
    moved = centroid(final, case, branch=1)[0] - centroid(launch, case, branch=1)[0]
    # The walk: tan(rho) L = 77 um, two nodes; the centroid's shift is exact for a
    # real, even launch (crystal_runs.centroid), to the rounding of the run's two
    # steps and of the circular mean: measured 1.2e-13 relative.
    assert abs(abs(moved) - tan_rho * length) <= 1e-12 * tan_rho * length
    monitor = _monitor(case)
    columns = case.tables.column_weight
    node_weight = columns[0] * len(columns)
    for state in (launch, final):
        energies = monitor.energies(state)
        assert energies.regions[1] > 10.0 * energies.regions[0]
        nodes = _node_signals(state, case.space)
        lab = node_weight * float(np.sum(nodes**2))
        assert abs(energies.total - lab) <= 2 * gamma(state.size) * lab


def test_crystal_monitor_refuses_a_transverse_edge_and_modal_weights():
    # SEP 8 section 6.5: a transverse edge reads the columns as a free-space beam's
    # and spaces its reads by the diffraction reach, which walk-off does not enter;
    # a monitor without the column weights would weigh columns as modes.
    case = _case("line", _edge_pulse())
    problem, request = case.translation
    backend = NumpyRefBackend(problem, request, grid=GRID)
    workspace = backend.workspace
    edge = TransverseEdge(
        space=SPACES["line"],
        design=None,
        budget=1e-3,
        stop_factor=10.0,
        length=1e-4,
        band=np.flatnonzero(GRID.active_mask),
        k_min=0.0,
    )
    with_edge = dataclasses.replace(_monitor(case), transverse=edge)
    with pytest.raises(BackendError, match=r"line crystal route.*transverse edge"):
        workspace.bind_monitor(with_edge)
    modal = BoundaryMonitor.build(GRID, None, BoundaryCheck())
    with pytest.raises(BackendError, match=r"column_weight.*columns None"):
        workspace.bind_monitor(modal)
    scaled = BoundaryMonitor.build(
        GRID, None, BoundaryCheck(), columns=2.0 * case.tables.column_weight
    )
    with pytest.raises(BackendError, match=r"column_weight"):
        workspace.bind_monitor(scaled)
    workspace.bind_monitor(_monitor(case))
    workspace.bind_monitor(None)
    backend.close()


def test_crystal_monitor_refusal_holds_on_the_direct_paths():
    # A monitor bound by building HostPrepared or HostSession directly meets the same
    # refusal: HostPrepared before any session, a direct session where it binds the
    # monitor after the launch plane, before any step.
    case = _case("line", _edge_pulse())
    problem, request = case.translation
    backend = NumpyRefBackend(problem, request, grid=GRID)
    modal = request.for_run(monitor=BoundaryMonitor.build(GRID, None, BoundaryCheck()))
    with pytest.raises(BackendError, match="column_weight"):
        HostPrepared(backend, problem, modal)
    session = HostSession(backend, problem, modal, Start.entrance(problem), owns=False)
    with pytest.raises(BackendError, match="column_weight"):
        drive(Started(session), export=IDENTITY)
    session.close()
    backend.close()


def test_crystal_run_with_the_monitor_removes_what_the_account_removes():
    # A whole split run on the plane wave with the crystal monitor attached: the
    # monitor's removed fraction is the absorbed-energy account's removal less the
    # mask's part, over the launch energy, to the end bins' share (1.95e-12 of each
    # step's removal, above) and rounding: 1e-11 relative is five times that share.
    case = _case("plane_wave", _edge_pulse(), steps=16, absorber_=TEMPORAL)
    problem, request = _requested(case, ("absorbed_energy",))
    backend = NumpyRefBackend(problem, request, grid=GRID)
    backend.workspace.bind_crystal_statistics(mask_warning=None)
    rate = np.asarray(problem.responses.temporal_absorber)
    # The pulse fills the guards by design: a budget whose square (0.81) is above the
    # launch's guard share (0.154), so the monitor watches without warning.
    check = BoundaryCheck(budget=0.9)
    monitor = _monitor(case, rate=rate, split=True, check=check)
    record: dict[str, object] = {}
    result = run(backend, problem, request.for_run(monitor=monitor), monitor=record)
    absorbed = result.observations[-1].stats["absorbed_energy"][1]
    ledger = backend.workspace.absorbed_ledger
    assert ledger is not None
    weights = energy_weights(GRID.n_omega, GRID.dt, kind="field")
    launch = (
        0.5 * EPS0 * C * float(np.sum(np.abs(problem.initial.field0) ** 2 * weights))
    )
    expected = (absorbed - ledger.mask_after_split) / launch
    found = record["removed_fraction"]
    assert isinstance(found, float)
    assert found > 1e-3
    assert abs(found - expected) <= 1e-11 * expected
    assert EPS < 1e-11
    backend.close()


def test_crystal_monitor_refusal_leaves_other_routes_alone():
    # The check is the crystal route's: another route's monitor is its own business.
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
    monitor = BoundaryMonitor.build(simulation.grid, None, BoundaryCheck())
    assert crystal_monitor_refusal(monitor, simulation.translate()) is None
