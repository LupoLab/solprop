# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The boundary monitor on the crystal route (SEP 8 section 6.5).

The monitor reads the stored branch amplitudes with the tables' column weights as the
cycle-averaged power ``P(t) = (1/2) sum_c w_c sum_j |z_{j,c}(t)|^2``, ``z_{j,c}`` each
column's analytic signal on the coarse time samples
(:func:`solprop.backends.crystal_statistics.crystal_monitor_power`): under equal flux
the transverse-integrated, cycle-averaged ``S_z(t)`` over ``eps0 c``, the same
wherever the beam is. Its references here are laboratory syntheses: the field's
``S_z`` from the electric and magnetic maps at every node, and each node's real and
analytic signals. It watches the time window's edges; a transverse edge is refused,
and so is a monitor built without the column weights, on every path that binds one.
"""

import dataclasses
import math

import numpy as np
import pytest

from backends.crystal_cases import FRAME, GRID
from backends.crystal_runs import centroid, crystal_case, extraordinary_index
from bounds import fft_bound, gamma
from builders import uniaxial_medium
from sessions.executors import IDENTITY, Started, drive
from sessions.runs import final_field, run
from solprop.backends.crystal_statistics import (
    crystal_boundary_energies,
    crystal_energy,
    crystal_monitor_power,
    crystal_monitor_refusal,
    crystal_split_sums,
    magnetic_field_map,
)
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

WEIGHTS = energy_weights(GRID.n_omega, GRID.dt, kind="field")
"""The field grid's temporal energy weights."""

EDGE = 0.5 * GRID.n_t * GRID.dt
"""Half the time window, s."""

T0 = 6.0e-14
"""The pulse's centre, s: on the collar's ramp and in the high guard."""


BOTH = (1.0, 0.6 * np.exp(0.4j))
"""The two branches' amplitudes of a launch on both, their phases unequal."""


def _edge_pulse(*, shift: float = 0.0, branches=BOTH):
    """A 10 fs, 1030 nm pulse at :data:`T0` at every node of a 75 um beam.

    The beam is centred at ``x = 0`` and then displaced by `shift` in x (m), exactly:
    each column times ``exp(-i k_x shift)``, which the kernel's inverse transverse
    transform takes to the displaced beam. `branches` are the two branches' complex
    amplitudes. Periodic in time; zero off M and outside the box.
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
            squared = np.add.outer(y**2, x**2)
            transverse = np.fft.fft2(np.exp(-squared / 75e-6**2)).ravel()
            k_x = np.broadcast_to(np.asarray(space.k_x), squared.shape).ravel()
            transverse = transverse * np.exp(-1j * k_x * shift)
        launch = np.zeros((transverse.size, 2, grid.n_omega), dtype=complex)
        for branch, amplitude in enumerate(branches):
            launch[:, branch] = amplitude * transverse[:, None] * temporal
        return np.where((admitted & box[:, None])[:, None, :], launch, 0.0)

    return spec


def _case(
    kind,
    launch,
    *,
    steps=4,
    length=1e-4,
    frame=FRAME,
    absorber_=None,
    save_planes=None,
):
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
        save_planes=save_planes,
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


def _nodes(spectra, space) -> np.ndarray:
    """Each laboratory node's spectrum, by the kernel's inverse transverse transform."""
    if isinstance(space, PlaneWaveGrid):
        return spectra
    n_x, n_y = len(space.x), len(space.y)
    shaped = spectra.reshape(n_y, n_x, *spectra.shape[1:])
    return np.fft.ifft2(shaped, axes=(0, 1)).reshape(spectra.shape)


def _analytic(spectra) -> np.ndarray:
    """The analytic signal on the coarse samples: real part ``irfft(spectra)``."""
    factor = np.full(spectra.shape[-1], 2.0)
    factor[[0, -1]] = 1.0  # n_t is even
    return np.fft.ifft(spectra * factor, n=GRID.n_t, axis=-1)


def _node_weight(case) -> float:
    """The uniform node weight: column weight times the number of columns."""
    columns = case.tables.column_weight
    return float(columns[0] * len(columns))


def _laboratory_powers(state, case) -> tuple[np.ndarray, np.ndarray]:
    """``sum_n w_n sum_j x_{j,n}(t)^2`` and ``(1/2) sum_n w_n sum_j |z_{j,n}(t)|^2``.

    The laboratory field's instantaneous and cycle-averaged branch powers, from each
    node's real and analytic signals.
    """
    nodes = _nodes(state, case.space)
    real = np.fft.irfft(nodes, GRID.n_t, axis=-1)
    analytic = _analytic(nodes)
    weight = _node_weight(case)
    instantaneous = weight * np.einsum("njt->t", real**2)
    cycle = 0.5 * weight * np.einsum("njt->t", np.abs(analytic) ** 2)
    return instantaneous, cycle


def _turning_share(state, case) -> float:
    """The energy-weighted mean of sin^2 of each eigenpolarisation's turn in the band.

    Per column and branch, the angle between the gauged map's electric vector at
    each bin and at the state's most energetic bin, at the column's fixed q; its
    sin^2 averaged with the weights of the state's energy, ``w_c w_b |a|^2``.
    """
    fields = np.asarray(case.tables.field_map)  # (c, k, j, b)
    energies = case.tables.column_weight[:, None, None] * np.abs(state) ** 2 * WEIGHTS
    reference = fields[..., [int(np.argmax(energies.sum(axis=(0, 1))))]]
    overlap = np.abs(np.einsum("ckjb,ckjb->cjb", fields, np.conj(reference))) ** 2
    norms = np.sum(np.abs(fields) ** 2, axis=1) * np.sum(np.abs(reference) ** 2, axis=1)
    sine = 1.0 - np.divide(overlap, norms, out=np.ones_like(overlap), where=norms > 0)
    return float(np.sum(energies * sine) / np.sum(energies))


def _poynting(state, case, problem) -> np.ndarray:
    """The laboratory ``sum_n w_n <S_z>(x_n, t)``, W/m^2 times m or m^2, written here.

    ``E`` and ``H`` from the electric and magnetic maps per column, summed over the
    branches, taken to the nodes and to analytic signals in time; the cycle average
    ``(1/2) Re(E_x H_y* - E_y H_x*)`` at every node, summed with the node weight.
    """
    tables = case.tables
    magnetic = magnetic_field_map(
        tables, np.asarray(problem.linear.phi_constant), GRID.omega
    )
    electric = np.einsum("ckjb,cjb->ckb", tables.field_map, state)
    magnetic = np.einsum("ckjb,cjb->ckb", magnetic, state)
    e_t = _analytic(_nodes(electric, case.space))
    h_t = _analytic(_nodes(magnetic, case.space))
    flux = e_t[:, 0] * np.conj(h_t[:, 1]) - e_t[:, 1] * np.conj(h_t[:, 0])
    return 0.5 * _node_weight(case) * np.real(flux).sum(axis=0)


SHIFTS = (0.0, 75e-6, 150e-6)
"""The beam's displacements in x, m: none, one and two waists."""


@pytest.mark.parametrize("kind", ["line", "cartesian"])
def test_crystal_monitor_reads_the_cycle_averaged_flux(kind):
    # SEP 8 section 6.5: the monitor reads (eps0 c / 2)|a_j|^2, the cycle-averaged
    # flux. The reference is the laboratory S_z(t) of the field the state describes,
    # synthesised here from the E and H maps at every node and summed with the node
    # weight, over eps0 c. Summed over time, the cross-frequency terms of S_z vanish
    # and the flux of each sample is its equal-flux power, so the totals agree to
    # the transforms' rounding (measured 5e-16). The guards read S_z at times inside
    # the pulse, where the line's maps leave nothing between frequencies (measured
    # 4.6e-15 of the total, held at the transform pairs' rounding, 1.4e-12); the
    # Cartesian grid's out-of-plane columns carry a cross-frequency flux, their
    # eigenpolarisations turning with frequency at fixed q, which the equal-flux
    # power leaves out. A pair of bins whose polarisations differ by theta_12 departs
    # from the equal-flux pairing by 1 - cos(theta_12) <= sin^2(theta_12) <=
    # 2 (sin^2 theta_1 + sin^2 theta_2), the angles taken from a common reference,
    # so the guards' share departs by about 4 times the energy-weighted mean of
    # sin^2 theta (_turning_share; an estimate, not a proof): measured 1.36e-8 of the
    # total against 1.6e-7 (11 times), and 3.1e-8 against 6.9e-7 at 5 fs and 2.2e-9
    # against 4.1e-8 at 20 fs (probes). On the line the turn is in the plane of
    # incidence, which leaves S_z's pairing as it is (4.6e-15 measured against a
    # share of 2.4e-9). The beam displaced
    # by one and two waists reads the same guard shares to rounding (measured 6e-17):
    # a displacement is a phase per column, which |z|^2 does not see, where the
    # columns' instantaneous power moves the guard shares by 8.6e-4 (low) and 1.6e-3
    # (high) at two waists.
    readings, instantaneous = [], []
    rounding = 0.0
    for shift in SHIFTS:
        case = _case(kind, _edge_pulse(shift=shift))
        problem, request = case.translation
        backend = NumpyRefBackend(problem, request, grid=GRID)
        workspace = backend.workspace
        state = np.array(problem.initial.field0)
        workspace.load(state, None, z=0.0, resume=False)
        monitor = _monitor(case)
        workspace.bind_monitor(monitor)
        reading = workspace.reading()
        backend.close()
        flux = _poynting(state, case, problem) / (EPS0 * C)
        total = float(np.sum(flux))
        assert abs(reading.total - total) <= gamma(state.size) * total
        held = (
            fft_bound(GRID.n_t) + fft_bound(len(case.tables.column_weight))
            if kind == "line"
            else 4.0 * _turning_share(state, case)
        )
        expected = monitor.weights @ flux
        assert np.all(np.abs(np.asarray(reading.regions) - expected) <= held * total)
        assert reading.regions[1] > 10.0 * reading.regions[0]
        # The energy, by the field grid's weights, is eps0 c dt times the total.
        energy = crystal_energy(state, case.tables, WEIGHTS)
        found = EPS0 * C * GRID.dt * reading.total
        assert abs(found - energy) <= gamma(state.size) * energy
        readings.append(np.asarray(reading.regions) / reading.total)
        rounding = gamma(state.size)
        columns = np.fft.irfft(state, GRID.n_t, axis=-1)
        power = np.einsum("c,cjt->t", case.tables.column_weight, columns**2)
        instantaneous.append(monitor.weights[:2] @ power / np.sum(power))
    for found in readings[1:]:
        assert np.all(np.abs(found - readings[0]) <= rounding)
    assert np.max(np.abs(instantaneous[2] - instantaneous[0])) > 1e-4


def _after_split(state, space, rate, dz) -> np.ndarray:
    """The state after the split temporal collar at every node, before the mask."""
    nodes = np.fft.irfft(_nodes(state, space), GRID.n_t, axis=-1)
    spectra = np.fft.rfft(nodes * np.exp(-0.5 * rate * dz), axis=-1)
    if isinstance(space, PlaneWaveGrid):
        return spectra
    n_x, n_y = len(space.x), len(space.y)
    shaped = spectra.reshape(n_y, n_x, *spectra.shape[1:])
    return np.fft.fft2(shaped, axes=(0, 1)).reshape(spectra.shape)


def _end_bins(split, columns) -> float:
    """``(eps0 c / 2)(dt / n_t) sum_c w_c sum_j (|b_0|^2 + |b_N|^2)``, compensated."""
    ends = np.abs(split[..., 0]) ** 2 + np.abs(split[..., -1]) ** 2
    scale = 0.5 * EPS0 * C * GRID.dt / GRID.n_t
    return scale * math.fsum((columns[:, None] * ends).ravel())


def _twice_carrier_bound(state, case, factor) -> tuple[float, float]:
    """``sum_t D f`` and its Cauchy-Schwarz bound, D = cycle-averaged - instantaneous.

    ``D = -sum_c w_c 2 Re(A_c A_-c)`` holds only frequencies between twice the
    state's lowest and highest bins (circularly), so ``sum_t D f = sum_t D g`` with
    ``g`` the part of ``f`` there, and ``|sum_t D g| <= ||D|| ||g||``.
    """
    instantaneous, cycle = _laboratory_powers(state, case)
    difference = cycle - instantaneous
    occupied = np.flatnonzero(np.any(state != 0.0, axis=(0, 1)))
    span = np.arange(2 * occupied[0], 2 * occupied[-1] + 1) % GRID.n_t
    support = np.zeros(GRID.n_t, dtype=bool)
    support[span] = support[(-span) % GRID.n_t] = True
    part = np.real(np.fft.ifft(np.where(support, np.fft.fft(factor), 0.0)))
    exact = math.fsum(difference * factor)
    return exact, float(np.linalg.norm(difference) * np.linalg.norm(part))


@pytest.mark.parametrize(
    ("kind", "shift"), [("plane_wave", 0.0), ("line", 150e-6), ("cartesian", 150e-6)]
)
def test_crystal_monitor_split_sums_against_the_absorbed_account(kind, shift):
    # SEP 8 sections 6.5 and 6.6, one step of the split temporal collar (dz = L, so
    # that the split's end bins are resolved). The split multiplies each node's real
    # signal x_n(t) by exp(-alpha h / 2), so it removes sum_t P_inst(t) f(t), f = 1 -
    # exp(-alpha h), with P_inst the laboratory instantaneous power, of which the
    # account's increment less the mask's part is the energy difference: by Parseval
    # (energy_weights weighs the end bins half what the real signal does),
    # (increment - mask) = eps0 c dt sum_t P_inst f + E_end, E_end the after-split
    # state's zero and Nyquist bins. The monitor takes sum_t P f of its cycle-averaged
    # P = P_inst + D, so exactly
    #     eps0 c dt taken = (increment - mask) - E_end + eps0 c dt sum_t D f,
    # with D and E_end formed here from the laboratory nodes and the test's own split.
    # Its residual is the rounding of the account's and the monitor's sums: measured
    # 2.2e-16 U at most over the three kinds and two positions, held at 2e-15 U (ten
    # times that), against E_end = 1.7e-12 U, which a wrong end-bin weight changes by
    # its whole size. Only approximately, the monitor's removal is the account's: the
    # twice-carrier term is bounded by Cauchy-Schwarz on its band
    # (_twice_carrier_bound: measured 3.3e-8 U against a bound of 1.9e-4 U).
    case = _case(kind, _edge_pulse(shift=shift), steps=1, absorber_=TEMPORAL)
    problem, request = _requested(case, ("absorbed_energy",))
    tables = case.tables
    backend = NumpyRefBackend(problem, request, grid=GRID)
    workspace = backend.workspace
    rate = np.asarray(problem.responses.temporal_absorber)
    monitor = _monitor(case, rate=rate, split=True)
    state = np.array(problem.initial.field0)
    workspace.load(state, None, z=0.0, resume=False)
    workspace.bind_monitor(monitor)
    dz = 1e-4
    before = workspace.absorbed_ledger
    finished, record = workspace.finish(state, dz)
    workspace.install(finished)
    after = workspace.absorbed_ledger
    backend.close()
    assert before is not None
    assert after is not None
    sums = crystal_split_sums(monitor, state, dz)
    assert record.removed == float(sums[0])
    assert np.array_equal(record.found, sums[1:])
    factor = -np.expm1(-rate * dz)
    _, cycle = _laboratory_powers(state, case)
    taken = math.fsum(cycle * factor)
    rounding = gamma(GRID.n_t + state.size)
    assert abs(record.removed - taken) <= rounding * taken
    # After the split, P exp(-alpha h / 2): the energy, then the guards' and the
    # collar's shares by the monitor's weights, from the laboratory nodes; each
    # entry to the same rounding, of the whole energy after the split (the weights
    # lie in [0, 1]): measured 1.7e-16 at most, against 1.1e-13 to 7.4e-12, gamma(n)
    # being the worst case of a sum of n terms where the typical error grows as
    # sqrt(n) eps. A full factor exp(-alpha h) in place of the half moves the entries
    # by 3.0e-4 to 2.8e-2 of it.
    half = cycle * np.exp(-0.5 * rate * dz)
    remaining = math.fsum(half)
    expected = [remaining, *(math.fsum(row * half) for row in monitor.weights[:3])]
    assert np.all(np.abs(sums[1:] - np.array(expected)) <= rounding * remaining)
    energy = crystal_energy(state, tables, WEIGHTS)
    increment = after.temporal - before.temporal
    mask = after.mask_after_split - before.mask_after_split
    end = _end_bins(_after_split(state, case.space, rate, dz), tables.column_weight)
    twice, bound = _twice_carrier_bound(state, case, factor)
    scale = EPS0 * C * GRID.dt
    residual = scale * record.removed - (increment - mask - end + scale * twice)
    assert abs(residual) <= 2e-15 * energy
    assert end > 100.0 * 2e-15 * energy
    approximate = abs(scale * record.removed - (increment - mask))
    assert approximate <= end + scale * bound
    assert scale * bound <= 1e-2 * increment


def test_crystal_monitor_reads_a_walked_off_beam():
    # SEP 8 section 6.5: on the crystal the extraordinary beam walks off its wave
    # normal (tan rho = n^2 (1/n_e^2 - 1/n_o^2) sin(2 theta) / 2 = 0.0516 here), toward
    # one transverse edge. The monitor watches the time window's edges only, summed
    # over every column, so its reading follows the light wherever the beam goes in
    # the transverse window: with the pulse near the high time edge (the frame on the
    # extraordinary branch, so the pulse stays there), the high guard reads more than
    # the low one before and after the walk, and its total is the state's energy.
    # Its transverse edges are not watched (a transverse edge is refused, below).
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
    # steps: a relative change e of the state turns the circular mean by at most
    # about 2 e, which moves it by (W / 2 pi) 2 e, W the window, with e at most
    # fft_bound per transform pair and step: measured 1.2e-13 relative of the walk,
    # against 6.7e-12.
    window = 2.0 * 300e-6
    steps = 2
    pairs = fft_bound(GRID.n_t) + fft_bound(len(case.tables.column_weight))
    walk = tan_rho * length
    assert abs(abs(moved) - walk) <= window / math.pi * steps * pairs
    monitor = _monitor(case)
    for state in (launch, final):
        energies = crystal_boundary_energies(monitor, state)
        assert energies.regions[1] > 10.0 * energies.regions[0]
        energy = crystal_energy(state, case.tables, WEIGHTS)
        found = EPS0 * C * GRID.dt * energies.total
        assert abs(found - energy) <= gamma(state.size) * energy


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
    # A whole split run on the plane wave with the crystal monitor attached, every
    # step saved. With d = 0 each step before its split is the committed state carried
    # by the linear flow, rebuilt here from the saved planes, so the monitor's removed
    # fraction is the test's sum of each step's sum_t P f over the launch's sum_t P,
    # to the rounding of the two sums over four steps: measured 1.4e-16 relative,
    # against their worst case gamma(n), 5.7e-13, where the typical error grows as
    # sqrt(n) eps. The
    # account's removal less the mask's part differs from it by each step's
    # twice-carrier term less its end bins, as in the one-step identity above: exactly
    # to rounding (measured 1.9e-16 of the launch energy, held at 2e-15 as there),
    # and within their bounds.
    steps, length = 4, 1e-4
    planes = [length * (k + 1) / steps for k in range(steps)]
    case = _case(
        "plane_wave", _edge_pulse(), steps=steps, absorber_=TEMPORAL, save_planes=planes
    )
    problem, request = _requested(case, ("absorbed_energy",))
    backend = NumpyRefBackend(problem, request, grid=GRID)
    workspace = backend.workspace
    workspace.bind_crystal_statistics(mask_warning=None)
    rate = np.asarray(problem.responses.temporal_absorber)
    # The pulse fills the guards by design: a budget whose square (0.81) is above the
    # launch's guard share (0.154), so the monitor watches without warning.
    check = BoundaryCheck(budget=0.9)
    monitor = _monitor(case, rate=rate, split=True, check=check)
    record: dict[str, object] = {}
    result = run(backend, problem, request.for_run(monitor=monitor), monitor=record)
    absorbed = result.observations[-1].stats["absorbed_energy"][1]
    ledger = workspace.absorbed_ledger
    assert ledger is not None
    dz = length / steps
    factor = -np.expm1(-rate * dz)
    columns = case.tables.column_weight
    launch = np.array(problem.initial.field0)
    taken, ends, twice, bounds = [], [], [], []
    for k in range(steps):
        start = launch if k == 0 else result.fields[k]
        before = workspace.propagator(k * dz, (k + 1) * dz) * start
        _, cycle = _laboratory_powers(before, case)
        taken.append(math.fsum(cycle * factor))
        ends.append(_end_bins(_after_split(before, case.space, rate, dz), columns))
        exact, bound = _twice_carrier_bound(before, case, factor)
        twice.append(exact)
        bounds.append(bound)
    _, launch_power = _laboratory_powers(launch, case)
    expected = math.fsum(taken) / math.fsum(launch_power)
    found = record["removed_fraction"]
    assert isinstance(found, float)
    assert found > 1e-3
    rounding = gamma(steps * (GRID.n_t + launch.size)) + gamma(GRID.n_t + launch.size)
    assert abs(found - expected) <= rounding * expected
    energy = crystal_energy(launch, case.tables, WEIGHTS)
    account = (absorbed - ledger.mask_after_split) / energy
    scale = EPS0 * C * GRID.dt
    predicted = (scale * math.fsum(twice) - math.fsum(ends)) / energy
    assert abs(found - account - predicted) <= 2e-15
    assert abs(found - account) <= (math.fsum(ends) + scale * sum(bounds)) / energy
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


def test_crystal_monitor_power_sums_to_the_energy_at_every_bin():
    # The cycle-averaged power summed over time is the equal-flux energy over eps0 c
    # dt with the field grid's weights at every bin, the zero and Nyquist bins
    # included (half an interior bin's weight, as the analytic signal does not double
    # them): a state with content there, which no masked state has, to rounding.
    case = _case("plane_wave", _edge_pulse())
    rng = np.random.default_rng(5)
    state = rng.standard_normal((1, 2, GRID.n_omega)) + 0j
    state[..., 1:-1] += 1j * rng.standard_normal((1, 2, GRID.n_omega - 2))
    power = crystal_monitor_power(state, case.tables.column_weight, GRID.n_t)
    energy = crystal_energy(state, case.tables, WEIGHTS)
    found = EPS0 * C * GRID.dt * math.fsum(power)
    assert abs(found - energy) <= (gamma(state.size) + fft_bound(GRID.n_t)) * energy
