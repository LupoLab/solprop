# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""What each absorber removes on the crystal route (SEP 8 section 6.6; V-E2, V-E3).

``absorbed_power`` holds the operator's rates at a plane, in J/m^3, J/m^2 or J/m by
kind: the spectral collar's and the transverse ramp's power rates and the evanescent
cap's, which is zero at an accepted plane. ``absorbed_energy`` integrates the node
collar and the temporal absorber since the launch, in J/m^2, J/m or J: the trapezoid
rule over the accepted steps of an in-stage absorber's exact power at the step's two
ends, and, under the split scheme, the energy before the split less the energy after
it and the mask. Every run here is linear (``d = 0``), with only the absorbers under
test present, so the launch energy less the final energy is what they removed; each
reference is the test's own energy sum of SEP 8 section 4.4, and for the in-stage
temporal absorber on the plane wave the matrix exponential of the discrete problem.

The temporal absorber acts at each laboratory node, under both schemes: the stored
columns are taken to the nodes, each node's real time signal is multiplied, and the
result is taken back. A single stored column at ``q = 0`` is the same plane wave at
every node, so on a line it is treated exactly as the plane wave's one column, which
the units test uses.
"""

import dataclasses
import functools
import math
import weakref

import numpy as np
import pytest
import scipy.linalg

from backends.crystal_cases import (
    CUTOFF_ORIENTATION,
    CUTOFF_THRESHOLDS,
    FRAME,
    GRID,
    LENGTH,
    ORIENTATION,
    WAVELENGTH,
    make_crystal_problem,
)
from backends.crystal_runs import (
    CrystalCase,
    band,
    crystal_case,
    energy,
    quasi_cw_launch,
)
from bounds import EPS, assert_within, fft_bound, gamma
from builders import scaled_berreman, uniaxial_medium
from runtime_types import unchecked
from sessions.runs import run
from solprop.backends.numpy_ref import workspace as workspace_module
from solprop.backends.numpy_ref.backend import NumpyRefBackend
from solprop.backends.numpy_ref.crystal_pass import CrystalPass
from solprop.boundaries import absorber
from solprop.constants import EPS0, C
from solprop.crystal import forward_branches
from solprop.exceptions import BackendError
from solprop.fourier import energy_weights
from solprop.grid import FreeGrid, LineGrid, PlaneWaveGrid
from solprop.spatial_absorber import SpatialAbsorber
from solprop.stats import StatsSpec
from solprop.translate.masks import AbsorberScheme
from solprop.translate.problem import Translation, validate_run
from solprop.translate.routes import CrystalKind, CrystalRoute, crystal_tables_of
from solprop.translate.run_request import describe_run

LINEAR = uniaxial_medium(1.66, 1.55)
"""The builder's crystal with ``d = 0``: every run here is linear."""

SPECTRAL = absorber(GRID, boundary_length=1e-2, temporal=False)
"""The spectral collar alone: rates up to 6.0e3 1/m on bins 11 to 21 and 86 to 93."""

TEMPORAL = dataclasses.replace(
    absorber(GRID, boundary_length=1e-2), spectral_rate=np.zeros(GRID.n_omega)
)
"""The temporal collar alone (no spectral rate): in-stage it peaks at 1.26e3 1/m."""

WEIGHTS = energy_weights(GRID.n_omega, GRID.dt, kind="field")
"""The field grid's temporal energy weights, s."""

SPACES: dict[CrystalKind, PlaneWaveGrid | FreeGrid] = {
    "plane_wave": PlaneWaveGrid(),
    "line": LineGrid(300e-6, 16),
    "cartesian": FreeGrid(300e-6, 16, 300e-6, 8),
}
"""The builder's grids, on which the default crystal builds (cone 0 to 0.037 rad)."""

COLLAR_LINE = LineGrid(300e-6, 32, collar_fraction=1.5)
"""A line with room for a node collar: rates 0 to 430 1/m over 19 of its 32 nodes."""

COLLAR_CARTESIAN = FreeGrid(300e-6, 20, 320e-6, 22, collar_fraction=6.0)
"""A plane with room for a node collar: 25.6 1/m over 431 of its 440 nodes, with
:data:`COLLAR_KAPPA` (the protected band must lie below the safety ramps)."""

COLLAR_KAPPA = SpatialAbsorber(kappa=1.3e4)

EDGE_COLLAR = SpatialAbsorber(kappa=5.5e4)
"""The line collar's band declared, for a launch outside the requested wavelengths
(whose band the default would take from the launch there): 5.5e4 rad/m times the
450 um collar clears the Planck profile's floor of 22.3, below the ramp at 6.0e4."""

KINDS: tuple[CrystalKind, ...] = ("plane_wave", "line", "cartesian")


def _ae(name: str) -> int:
    """The index of an ``absorbed_energy`` channel."""
    return {"node_collar": 0, "temporal": 1}[name]


def _requested(case: CrystalCase, names: tuple[str, ...]) -> Translation:
    """The case's problem with a request that asks for `names` at its planes."""
    problem, request = case.translation
    request = describe_run(request.stepper, stats=StatsSpec(names=names))
    validate_run(problem, request)
    return Translation(problem, request)


def _run(case: CrystalCase, names: tuple[str, ...] = ("absorbed_energy",)):
    """Run a case asking for `names`; return the run and its backend."""
    problem, request = _requested(case, names)
    backend = NumpyRefBackend(problem, request, grid=case.grid)
    # A test value: no mask-share warning (SEP 8 Appendix E sets no level).
    backend.workspace.bind_crystal_statistics(mask_warning=None)
    return run(backend, problem, request), backend


def _planes(length: float, steps: int) -> list[float]:
    """Every accepted step's end on a uniform schedule, as save planes."""
    return [length * (k + 1) / steps for k in range(steps)]


def _linear_case(
    space,
    launch,
    *,
    length: float = LENGTH,
    steps: int = 8,
    absorber_=None,
    scheme: AbsorberScheme = "nonlinear",
    spatial_absorber=None,
    medium=LINEAR,
    orientation=ORIENTATION,
    thresholds=None,
    every_step: bool = False,
) -> CrystalCase:
    """A ``d = 0`` case on the builder's grid with the absorbers given."""
    extra = {} if thresholds is None else {"thresholds": thresholds}
    return crystal_case(
        space,
        medium,
        orientation,
        launch,
        frame=FRAME,
        length=length,
        steps=steps,
        grid=GRID,
        absorber=absorber_,
        absorber_scheme=scheme,
        spatial_absorber=spatial_absorber,
        save_planes=_planes(length, steps) if every_step else None,
        **extra,
    )


def _pulse(admitted, box, grid, space):
    """The ordinary 10 fs pulse at 1030 nm, 75 um waist, on both branches."""
    return sum(
        quasi_cw_launch(
            branch=branch,
            wavelength=WAVELENGTH,
            fwhm=10e-15,
            peak_field=amplitude,
            waist=75e-6,
            phase=0.3 * branch,
        )(admitted, box, grid, space)
        for branch, amplitude in ((0, 1e7), (1, 6e6))
    )


def _random_on(problem, selection: np.ndarray, seed: int) -> np.ndarray:
    """A random complex state on the samples `selection` (n_modes, n_omega) and M."""
    tables = crystal_tables_of(problem.route)
    assert tables is not None
    rng = np.random.default_rng(seed)
    values = rng.standard_normal(problem.shape) + 1j * rng.standard_normal(
        problem.shape
    )
    return np.where((selection & tables.admitted)[:, None, :], values, 0.0)


def _stats_at(problem, request, state: np.ndarray, names: tuple[str, ...]):
    """The workspace's statistics of `state`, loaded as a launch."""
    workspace = NumpyRefBackend(problem, request, grid=GRID).workspace
    workspace.load(state, None, z=0.0, resume=False)
    workspace.bind_crystal_statistics(mask_warning=None)  # no warning: a test value
    return workspace.stats(StatsSpec(names=names), 0.0), workspace


def _power(problem, state: np.ndarray, rate: np.ndarray) -> float:
    """The test's own ``(eps0 c / 2) sum rate |a|^2 w_c w_b``, rate per sample."""
    tables = crystal_tables_of(problem.route)
    assert tables is not None
    weighted = np.asarray(tables.column_weight)[:, None] * WEIGHTS * rate
    return 0.5 * EPS0 * C * float(np.sum(weighted[:, None, :] * np.abs(state) ** 2))


# --- absorbed_power (SEP 8 section 6.6; V-E3) ----------------------------------------


@pytest.mark.parametrize("kind", KINDS)
def test_absorbed_power_spectral_slot(kind):
    # V-E3: a state inside the spectral collar alone fills the spectral slot, at
    # (eps0 c / 2) sum alpha_S |a|^2 w with the collar's own rate vector, and nothing
    # else: the ramp is absent, the state is on M, the crystal transparent.
    problem, request = make_crystal_problem(kind, absorber=SPECTRAL)
    collar = np.broadcast_to(SPECTRAL.spectral_rate > 0.0, problem.shape[::2])
    state = _random_on(problem, collar, seed=1)
    values, _ = _stats_at(problem, request, state, ("absorbed_power",))
    found = values["absorbed_power"]
    assert found.shape == (5,)
    expected = _power(
        problem, state, np.broadcast_to(SPECTRAL.spectral_rate, collar.shape)
    )
    assert expected > 0.0
    # Two sums of n positive terms in different orders.
    assert_within(found[0], expected, gamma(state.size), what=kind)
    assert np.all(found[1:] == 0.0)


def _spectral_launch(admitted, box, grid, space):
    """A plane-wave launch on the spectral collar's bins only, unit scale."""
    rng = np.random.default_rng(2)
    shape = (1, 2, grid.n_omega)
    values = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    inside = (SPECTRAL.spectral_rate > 0.0) & admitted[0] & box[0]
    return np.where(inside, values, 0.0)


def test_absorbed_power_spectral_slot_normalisation():
    # V-E3, the units: on the plane wave absorbed_power is J/m^3, the J/m^2 lost per
    # metre. One exact step of length h (d = 0: the stepper applies exp(D h)), with
    # alpha_S,max h = 1e-6: (U(0) - U(h)) / h = sum alpha U_s (1 - alpha h / 2 + ...),
    # so the forward difference is low by at most alpha_max h / 2 relative; the two
    # energies' rounding, gamma(n) U each, is U / (P h) times that relative to P.
    alpha_max = float(SPECTRAL.spectral_rate.max())
    step = 1e-6 / alpha_max
    case = _linear_case(
        PlaneWaveGrid(), _spectral_launch, length=step, steps=1, absorber_=SPECTRAL
    )
    result, _ = _run(case, ("absorbed_power", "energy"))
    first, last = result.observations[0], result.observations[-1]
    assert first.z == 0.0
    launch = case.translation.problem.initial.field0
    initial, final = energy(launch, case), energy(result.fields[-1], case)
    power = float(first.stats["absorbed_power"][0])
    difference = (initial - final) / step
    rounding = 2.0 * gamma(launch.size) * initial / (power * step)
    bound = alpha_max * step / 2.0 + rounding
    assert_within(difference, power, bound, what="J/m^3")
    assert np.all(last.stats["absorbed_power"][1:] == 0.0)


@pytest.mark.parametrize("kind", ["line", "cartesian"])
def test_absorbed_power_transverse_slot(kind):
    # V-E3: a state in the safety ramp's columns alone fills the transverse slot, at
    # (eps0 c / 2) sum alpha_T |a|^2 w with the design's ramp rate, and nothing else.
    problem, request = make_crystal_problem(
        kind, spatial_absorber=SpatialAbsorber(real_space=False)
    )
    route = problem.route
    assert isinstance(route, CrystalRoute)
    design = route.transverse
    assert design is not None
    ramp = np.asarray(design.ramp_rate)
    assert np.count_nonzero(ramp) > 0
    columns = np.broadcast_to((ramp > 0.0)[:, None], problem.shape[::2])
    state = _random_on(problem, columns, seed=3)
    values, _ = _stats_at(problem, request, state, ("absorbed_power",))
    found = values["absorbed_power"]
    expected = _power(problem, state, np.broadcast_to(ramp[:, None], columns.shape))
    assert expected > 0.0
    assert_within(found[1], expected, gamma(state.size), what=kind)
    assert found[0] == 0.0
    assert np.all(found[2:] == 0.0)


@pytest.mark.parametrize("kind", ["line", "cartesian"])
def test_absorbed_power_evanescent_reads_the_cap_off_the_mask(kind):
    # SEP 8 section 6.6: the cap off M in the band is a field rate alpha_E, so a
    # power rate of 2 alpha_E: the slot is eps0 c alpha_E sum |a|^2 w there, computed,
    # not written as zero. A state handed to the collector directly has content off
    # M (the off-mask configuration has in-band samples off it).
    problem, request = make_crystal_problem(kind, off_mask=True)
    tables = crystal_tables_of(problem.route)
    assert tables is not None
    rng = np.random.default_rng(4)
    state = rng.standard_normal(problem.shape) + 1j * rng.standard_normal(problem.shape)
    capped = ~tables.admitted & problem.grids.active_mask
    assert np.count_nonzero(capped) > 0
    workspace = NumpyRefBackend(problem, request, grid=GRID).workspace
    values = workspace.statistics.collect(
        StatsSpec(names=("absorbed_power",)),
        state,
        0.0,
        alarm=math.nan,
        mask_warning=None,
    )
    expected = _power(problem, state, 2.0 * tables.evanescent_rate * capped)
    assert_within(values["absorbed_power"][2], expected, gamma(state.size), what=kind)
    assert np.all(values["absorbed_power"][[0, 1, 3, 4]] == 0.0)


@pytest.mark.parametrize(
    ("kind", "off_mask"),
    [(k, False) for k in KINDS] + [("line", True), ("cartesian", True)],
)
def test_absorbed_power_evanescent_and_material_are_zero_at_accepted_planes(
    kind, off_mask
):
    # SEP 8 sections 6.5 and 6.6: M is applied after every accepted step, so nothing
    # lies off it for the cap to take, and the crystal is transparent and a user's
    # rate refused: the last three slots are exactly 0.0 at every plane, with the
    # spectral collar on (and, on the off-mask grids, samples off M in the band).
    problem, request = make_crystal_problem(kind, absorber=SPECTRAL, off_mask=off_mask)
    request = describe_run(request.stepper, stats=StatsSpec(names=("absorbed_power",)))
    stepper = dataclasses.replace(
        request.stepper, save_planes=np.array(_planes(LENGTH, 8))
    )
    request = request.with_stepper(stepper)
    validate_run(problem, request)
    backend = NumpyRefBackend(problem, request, grid=GRID)
    backend.workspace.bind_crystal_statistics(mask_warning=None)  # a test value
    result = run(backend, problem, request)
    assert len(result.observations) == 9
    for plane in result.observations:
        assert np.all(plane.stats["absorbed_power"][2:] == 0.0)
    assert result.observations[-1].stats["absorbed_power"][0] > 0.0


# --- absorbed_energy: the node collar (V-E3) -----------------------------------------


def _beam_at(x0: float, waist: float = 75e-6):
    """An ordinary 10 fs, 1030 nm pulse whose beam is centred at ``x = x0`` (m)."""
    base = quasi_cw_launch(
        branch=0, wavelength=WAVELENGTH, fwhm=10e-15, peak_field=1e7, waist=waist
    )

    def spec(admitted, box, grid, space):
        # The kernel's inverse transverse transform takes exp(-i k^(s) x0) to x0.
        shift = np.exp(-1j * np.asarray(space.k_x) * x0)
        return base(admitted, box, grid, space) * shift[:, None, None]

    return spec


@functools.cache
def _collar_line(
    length: float,
    steps: int,
    grid_nodes: int = 32,
    fraction: float = 1.5,
    x0: float = 700e-6,
    every_step: bool = False,
) -> CrystalCase:
    """The node collar alone, in-stage, on a line, the beam inside the collar."""
    return _linear_case(
        LineGrid(300e-6, grid_nodes, collar_fraction=fraction),
        _beam_at(x0),
        length=length,
        steps=steps,
        spatial_absorber=SpatialAbsorber(),
        every_step=every_step,
    )


def _ramp_bound(result, length: float) -> float:
    """What the safety ramp removed, bounded by the length times its largest power.

    The ramp's columns lie outside the product box, so the launch has nothing there;
    the node collar's spectrum feeds them, at a power that grows along the run. The
    bound holds where it grows at every accepted step, which a run observed at every
    step shows: asserted here.
    """
    powers = [float(plane.stats["absorbed_power"][1]) for plane in result.observations]
    assert len(powers) > 2, "the ramp's growth is read at every accepted step"
    assert np.all(np.diff(powers) >= 0.0)
    return length * max(powers)


def _g(x):
    """The trapezoid's relative excess over ``int exp(-alpha z)``, ``x = alpha dz``."""
    return (x / 2.0) / np.tanh(x / 2.0) - 1.0


@pytest.mark.medium
def test_absorbed_energy_node_collar():
    # V-E3: the node collar alone, in-stage, on a line whose beam sits in the collar.
    # The launch energy less the final energy is what the collar removed; the ledger
    # integrates its exact power by the trapezoid, which overestimates a step by
    # g(alpha dz) <= (alpha dz)^2 / 12 relative per node (alternating series), so by
    # at most (alpha_max dz)^2 / 12 of the ledger; 32 steps put that at 6.3e-9 of U_0.
    # The stepper's error is below the rounding term: with d = 0 the stage is linear
    # and smooth, DOPRI5's error falls as dz^5 (the state moves by 7.9e-12 relative
    # from 1 to 2 steps and 2.4e-13 from 2 to 4 on the V-E2 collar line, 2^5 per
    # halving), and halving 32 steps here moves the final energy by 6e-17 of U_0.
    length, steps = LENGTH, 32
    case = _collar_line(length, steps, every_step=True)
    problem = case.translation.problem
    geometry = problem.transform.geometry
    assert geometry is not None
    alpha_max = float(geometry.absorber_rate.max())
    result, _ = _run(case, ("absorbed_energy", "absorbed_power"))
    initial = energy(problem.initial.field0, case)
    final = energy(result.fields[-1], case)
    found = result.observations[-1].stats["absorbed_energy"]
    assert found[_ae("temporal")] == 0.0
    trapezoid = (alpha_max * length / steps) ** 2 / 12.0 * found[0]
    assert trapezoid <= 1e-8 * initial
    ramp = _ramp_bound(result, length)
    # The removal's own rounding: the two energies, gamma(n) each.
    rounding = 2.0 * gamma(problem.initial.field0.size) * initial
    bound = trapezoid + ramp + rounding
    assert 0.0 <= found[0] - (initial - final) <= bound
    assert ramp <= 1e-2 * trapezoid


def test_absorbed_energy_node_collar_sees_the_trapezoid():
    # The trapezoid's error is seen, so the ledger fails if it integrates by another
    # rule: two steps with alpha_max dz = 0.22, where the beam barely moves between
    # nodes (Rayleigh range 0.11 m against 1.4 mm). Each node then decays as
    # exp(-alpha_n z) and the ledger's relative excess is the share-weighted mean of
    # g(alpha_n dz) over the nodes, the shares those of the exact removal: between
    # g(alpha_lo dz) times the share of the nodes at or above alpha_lo and
    # g(alpha_max dz). A left-endpoint rule would be about alpha dz / 2 = 0.11 high.
    length, steps = 1.4e-3, 2
    case = _collar_line(length, steps, grid_nodes=40, fraction=2.0, x0=800e-6)
    problem = case.translation.problem
    geometry = problem.transform.geometry
    assert geometry is not None
    rate = np.asarray(geometry.absorber_rate)
    dz = length / steps
    result, _ = _run(case, ("absorbed_energy",))
    launch = problem.initial.field0
    removed = energy(launch, case) - energy(result.fields[-1], case)
    excess = result.observations[-1].stats["absorbed_energy"][0] / removed - 1.0
    nodes = np.sum(WEIGHTS * np.abs(np.fft.ifft(launch, axis=0)) ** 2, axis=(1, 2))
    share = nodes * (1.0 - np.exp(-rate * length))
    share /= np.sum(share)
    held = share >= 1e-2
    lowest = float(rate[held].min())
    assert lowest * dz > 0.15  # the beam sits on the collar's plateau
    assert _g(lowest * dz) * float(np.sum(share[held])) <= excess <= _g(rate.max() * dz)
    # The per-node model itself, to diffraction and the stepper's error over two
    # steps (measured 2e-4 of the excess).
    model = float(np.sum(share * _g(np.maximum(rate, 1e-300) * dz)))
    assert excess == pytest.approx(model, rel=1e-2, abs=0.0)


def _collar_cartesian() -> CrystalCase:
    return _linear_case(
        COLLAR_CARTESIAN, _pulse, steps=8, spatial_absorber=COLLAR_KAPPA
    )


def _collar_case(kind: CrystalKind) -> CrystalCase:
    return _collar_line(LENGTH, 8) if kind == "line" else _collar_cartesian()


@pytest.mark.parametrize(
    "kind", ["line", pytest.param("cartesian", marks=pytest.mark.medium)]
)
def test_absorbed_energy_node_collar_rate_identity(kind):
    # SEP 8 section 6.6: the ledger's node-collar power at an accepted state is
    # -eps0 c sum w Re(a* g), g the collar's own term, and that is the real-space
    # (eps0 c / 2) sum_x w_node rate(x) sum_{j,b} w_b |ifft2(a_j)(x, b)|^2: the masked
    # term's rate is the unmasked one's, since a is zero off M. Without a channel
    # the term is the sum of the two channels'.
    case = _collar_case(kind)
    problem, _ = case.translation
    result, backend = _run(case, ("absorbed_energy",))
    workspace = backend.workspace
    state = result.fields[-1]
    ledger = workspace.absorbed_ledger
    assert ledger is not None
    crystal_pass = CrystalPass(problem, node_chunk=3)
    term = crystal_pass.absorber_term(state, channel="node_collar")
    assert term is not None
    column = np.asarray(case.tables.column_weight)[:, None, None]
    inner = -EPS0 * C * float(np.sum(column * WEIGHTS * np.real(np.conj(state) * term)))
    geometry = problem.transform.geometry
    assert geometry is not None
    n_x, n_y = geometry.shape
    nodes = np.fft.ifft2(state.reshape(n_y, n_x, 2, -1), axes=(0, 1)).reshape(
        state.shape
    )
    real_space = (
        0.5
        * EPS0
        * C
        * float(
            np.sum(
                geometry.spatial_weights
                * geometry.absorber_rate
                * np.sum(WEIGHTS * np.abs(nodes) ** 2, axis=(1, 2))
            )
        )
    )
    bound = fft_bound(problem.shape[0])
    assert_within(ledger.start_powers[0], inner, bound, what="inner product")
    assert_within(ledger.start_powers[0], real_space, bound, what="real space")
    whole = crystal_pass.absorber_term(state)
    temporal = crystal_pass.absorber_term(state, channel="temporal")
    assert whole is not None
    assert temporal is None  # no temporal absorber here
    assert np.array_equal(whole, term)


@pytest.mark.parametrize("kind", ["plane_wave", "line"])
def test_absorber_term_channels_sum_to_the_whole(kind):
    # The two channels' terms add to the term without a channel, to the rounding of
    # one addition and the in-place product's order (4 EPS of the largest entry).
    if kind == "plane_wave":
        problem, _ = make_crystal_problem("plane_wave", absorber=TEMPORAL)
        assert (
            CrystalPass(problem, node_chunk=2).absorber_term(
                problem.initial.field0, channel="node_collar"
            )
            is None
        )
    else:
        problem = _linear_case(
            COLLAR_LINE, _pulse, absorber_=TEMPORAL, spatial_absorber=SpatialAbsorber()
        ).translation.problem
    crystal_pass = CrystalPass(problem, node_chunk=5)
    state = problem.initial.field0
    whole = crystal_pass.absorber_term(state)
    parts = [
        crystal_pass.absorber_term(state, channel=c)
        for c in ("node_collar", "temporal")
    ]
    total = sum(part for part in parts if part is not None)
    assert whole is not None
    assert np.max(np.abs(whole - total)) <= 4.0 * EPS * np.max(np.abs(whole))
    with pytest.raises(BackendError, match="channel is 'node_collar', 'temporal'"):
        unchecked(CrystalPass.absorber_term)(crystal_pass, state, channel="spectral")


# --- absorbed_energy: the temporal absorber (V-E3) -----------------------------------

T0 = 6.0e-14
"""The delayed pulse's centre, s: on the temporal collar's ramp."""


def _delayed_pulse(admitted, box, grid, space):
    """An ordinary 10 fs pulse centred at :data:`T0`, periodic, on the plane wave."""
    t = np.asarray(grid.t)
    period = grid.n_t * grid.dt
    omega = 2.0 * math.pi * C / WAVELENGTH
    field = np.zeros_like(t)
    for image in (-1, 0, 1):
        delay = t - T0 - image * period
        envelope = np.exp(-2.0 * math.log(2.0) * delay**2 / (10e-15) ** 2)
        field += 1e7 * envelope * np.cos(omega * delay)
    launch = np.zeros((1, 2, grid.n_omega), dtype=complex)
    launch[:, 0] = np.where(admitted & box[:, None], np.fft.rfft(field), 0.0)
    return launch


def _in_stage_solution(problem, length: float) -> np.ndarray:
    """The exact final state of the in-stage temporal problem on the plane wave.

    ``a -> D a + M F[-alpha(t) a(t) / 2]`` on the ordinary branch, real-linear, as a
    real matrix on ``(Re a, Im a)``; ``expm`` of it times the length.
    """
    tables = crystal_tables_of(problem.route)
    assert tables is not None
    grids = problem.grids
    n_omega = grids.n_omega
    rate = problem.responses.temporal_absorber_fine
    basis = np.concatenate([np.eye(n_omega), 1j * np.eye(n_omega)])
    fine = np.zeros((2 * n_omega, grids.n_to // 2 + 1), dtype=complex)
    fine[:, grids.crop_index] = basis
    time = np.fft.irfft(fine, grids.n_to, axis=-1)
    product = np.fft.rfft(-0.5 * rate * time, axis=-1)[:, grids.crop_index]
    operator = np.asarray(problem.linear.phi_constant)[0, 0]
    images = operator * basis + np.where(tables.admitted[0], product, 0.0)
    generator = np.concatenate([images.real, images.imag], axis=1).T
    launch = problem.initial.field0[0, 0]
    solution = scipy.linalg.expm(generator * length) @ np.concatenate(
        [launch.real, launch.imag]
    )
    final = np.zeros(problem.shape, dtype=complex)
    final[0, 0] = solution[:n_omega] + 1j * solution[n_omega:]
    return final


@pytest.mark.medium
def test_absorbed_energy_temporal_in_stage():
    # V-E3: the temporal absorber alone, in-stage, on a plane-wave pulse on its ramp.
    # The exact removal is U_0 less the energy of expm(K L) a_0, K the discrete
    # in-stage generator (independent of the run). In the ordinary branch's own frame
    # with constant indices D vanishes on M to the frame's rounding, so K = -P alpha P
    # / 2 is symmetric with eigenvalues in [0, alpha_max / 2]: per eigenmode the
    # trapezoid overestimates by g(lambda dz), at most (alpha_max dz)^2 / 12 of the
    # ledger; 128 steps put it at 4.5e-9 of U_0. DOPRI5 on top: K is constant, so a
    # step multiplies by its stability polynomial R(z) = sum_{k <= 5} z^k / k! +
    # z^6 / 600, z = lambda dz, whose departure from exp(z) is z^6 (1/600 - 1/720)
    # and higher terms, below |z|^6 / 1000 for |z| <= 1/2: N steps move the energy
    # by at most 2 N |z|^6 / 1000 of U_0 (here 2e-30), rounding aside.
    length, steps = LENGTH, 128
    case = _linear_case(
        PlaneWaveGrid(),
        _delayed_pulse,
        steps=steps,
        absorber_=TEMPORAL,
        scheme="nonlinear",
    )
    problem = case.translation.problem
    rate = problem.responses.temporal_absorber_fine
    assert rate is not None
    alpha_max = float(rate.max())
    result, _ = _run(case, ("absorbed_energy",))
    found = result.observations[-1].stats["absorbed_energy"]
    assert found[_ae("node_collar")] == 0.0
    initial = energy(problem.initial.field0, case)
    exact = initial - energy(_in_stage_solution(problem, length), case)
    final = energy(result.fields[-1], case)
    trapezoid = (alpha_max * length / steps) ** 2 / 12.0 * found[1]
    assert trapezoid <= 1e-8 * initial
    z = 0.5 * alpha_max * length / steps
    assert z <= 0.5
    stepper = 2.0 * steps * z**6 / 1000.0 * initial
    rounding = 2.0 * gamma(problem.initial.field0.size) * initial
    # Measured 6.1e-16 of U_0 against a rounding term of 1.1e-13.
    assert abs((initial - final) - exact) <= stepper + rounding
    assert 0.0 <= found[1] - exact <= trapezoid + stepper + rounding
    assert exact > 1e-3 * initial  # the collar takes a measurable share


def _split_case(kind: CrystalKind, steps: int = 16) -> CrystalCase:
    return _linear_case(
        SPACES[kind],
        _pulse_at_t0,
        steps=steps,
        absorber_=TEMPORAL,
        scheme="split_step",
    )


def _pulse_at_t0(admitted, box, grid, space):
    """The delayed pulse at every node of a 75 um beam; one column on the plane wave."""
    temporal = _delayed_pulse(
        np.ones((1, grid.n_omega), dtype=bool), np.ones(1, dtype=bool), grid, space
    )[0, 0]
    if isinstance(space, PlaneWaveGrid):
        transverse = np.ones(1, dtype=complex)
    else:
        x, y = np.asarray(space.x), np.asarray(space.y)
        transverse = np.fft.fft2(np.exp(-np.add.outer(y**2, x**2) / 75e-6**2)).ravel()
    launch = np.zeros((transverse.size, 2, grid.n_omega), dtype=complex)
    launch[:, 0] = transverse[:, None] * temporal
    launch[:, 1] = 0.6 * np.exp(0.4j) * launch[:, 0]
    return np.where((admitted & box[:, None])[:, None, :], launch, 0.0)


@pytest.mark.parametrize("kind", KINDS)
def test_absorbed_energy_temporal_split_is_exact(kind):
    # V-E3: the split temporal absorber alone. Each step's removal is the energy
    # before the split less the energy after it and the mask, so the sum telescopes:
    # U_0 - U_N less it is the linear steps' departure from unitarity on M (D is
    # imaginary there with no spectral collar or ramp, and d = 0 makes the stage
    # exactly exp(D h)), a few EPS per step, plus the subtractions' rounding. That
    # holds for any split operator, the per-node one on a line or a plane included:
    # no transform's rounding enters, only the energies of the states the run holds.
    # The test's two energies are compensated sums, exact to an EPS or so, so the
    # bound is the steps' alone; the run's own sums, uncompensated, are measured
    # inside it (residuals 1e-15 U and below against 1.4e-14 U). The mask's removal
    # after the splits is 2.9e-11 U on every kind, 2000 times the bound, so the
    # bound sees it counted, dropped or doubled.
    steps = 8
    case = _split_case(kind, steps)
    problem = case.translation.problem
    result, backend = _run(case, ("absorbed_energy",))
    found = result.observations[-1].stats["absorbed_energy"]
    assert found[_ae("node_collar")] == 0.0
    initial = _compensated_energy(problem.initial.field0, case)
    removed = initial - _compensated_energy(result.fields[-1], case)
    assert removed > 1e-3 * initial
    bound = steps * 8.0 * EPS * initial
    assert abs(found[1] - removed) <= bound
    ledger = backend.workspace.absorbed_ledger
    assert ledger is not None
    assert 0.0 < ledger.mask_after_split < found[1]


def _compensated_energy(state: np.ndarray, case: CrystalCase) -> float:
    """:func:`energy` summed with :func:`math.fsum`: exact to an EPS or so."""
    grid = case.grid
    weights = np.asarray(case.tables.column_weight)[:, None, None] * energy_weights(
        grid.n_omega, grid.dt, kind="field"
    )
    return 0.5 * EPS0 * C * math.fsum((weights * np.abs(state) ** 2).ravel())


def _column_zero(admitted, box, grid, space):
    """The plane wave's delayed pulse in the stored column 0 alone (q = 0)."""
    launch = np.zeros((space.n_columns, 2, grid.n_omega), dtype=complex)
    plane = _pulse_at_t0(admitted[:1], box[:1], grid, PlaneWaveGrid())
    launch[0] = plane[0]
    return np.where((admitted & box[:, None])[:, None, :], launch, 0.0)


def test_absorbed_energy_units_by_kind():
    # V-E3, the units: J/m^2 on the plane wave, J/m on a line. A line's stored column
    # 0 alone is the same plane wave at every node (each node's spectrum is a / n), so
    # the per-node split acts on it as on the plane wave's column, and the forward
    # transform returns it to column 0 (other columns at rounding level). The line's
    # removal is the plane wave's times column_weight[0] (dx / n, m), to the transverse
    # transform pairs' rounding, one per step.
    steps = 8
    plane_case = _split_case("plane_wave", steps)
    line_case = _linear_case(
        LineGrid(300e-6, 16),
        _column_zero,
        steps=steps,
        absorber_=TEMPORAL,
        scheme="split_step",
    )
    assert np.array_equal(
        line_case.translation.problem.initial.field0[0],
        plane_case.translation.problem.initial.field0[0],
    )
    plane, _ = _run(plane_case)
    line, _ = _run(line_case)
    per_area = plane.observations[-1].stats["absorbed_energy"][1]
    per_length = line.observations[-1].stats["absorbed_energy"][1]
    weight = float(line_case.tables.column_weight[0])
    assert_within(per_length, per_area * weight, steps * fft_bound(16), what="J/m")


# --- V-E2: the mask's removal and the raw energy against E x H -----------------------


def _edge_launch(edge_kind: str):
    """A launch on samples one bin inside the edge of M at their column.

    ``"band"``: inside the active band's long-wavelength edge, on every column the
    box holds; ``"cutoff"``: inside the cutoff in q at the longest wavelengths of the
    off-mask configuration. Both branches, with different phases, so that the
    cross-branch terms of E x H enter.
    """

    def spec(admitted, box, grid, space):
        active = np.flatnonzero(grid.active_mask)
        if edge_kind == "band":
            near = band(grid, grid.omega[active[0]], grid.omega[active[6]])
            selection = admitted & near & box[:, None]
        else:
            off = grid.active_mask & ~admitted
            # On M, with the next bin down in the band off M.
            below = np.zeros_like(off)
            below[:, 1:] = off[:, :-1]
            selection = admitted & below & box[:, None]
            # And the next bins up, to a few, so the pulse is not a single tone.
            for shift in (1, 2):
                selection[:, shift:] |= selection[:, :-shift] & admitted[:, shift:]
        assert np.count_nonzero(selection) > 0
        rng = np.random.default_rng(7)
        values = rng.standard_normal((*admitted.shape, 2)) * 1e7
        launch = np.zeros((admitted.shape[0], 2, grid.n_omega), dtype=complex)
        launch[:, 0] = np.where(selection, values[..., 0], 0.0)
        launch[:, 1] = np.where(selection, values[..., 1] * np.exp(0.9j), 0.0)
        return launch

    return spec


@functools.cache
def _v_e2_case(
    configuration: str, scheme: AbsorberScheme = "split_step", refine: int = 1
) -> CrystalCase:
    if configuration == "collar":
        # Node collar and temporal absorber, no spectral collar; the ramp's columns
        # lie outside the box and receive only what the collar's spectrum feeds them.
        return _linear_case(
            COLLAR_LINE,
            _edge_launch("band"),
            steps=16 * refine,
            absorber_=TEMPORAL,
            scheme=scheme,
            spatial_absorber=EDGE_COLLAR,
            every_step=True,
        )
    # The cutoff grid: in-band samples off M next to populated ones. No node collar
    # fits a 5 um window (its design check returns 1e-4 to 1e-2 of the launch, above
    # the 4e-8 budget); 32 steps keep the split inside its crossing limit (3.7 um).
    return _linear_case(
        LineGrid(2.5e-6, 16),
        _edge_launch("cutoff"),
        steps=32 * refine,
        absorber_=TEMPORAL,
        scheme=scheme,
        medium=uniaxial_medium(1.6, 1.5),
        orientation=CUTOFF_ORIENTATION,
        thresholds=CUTOFF_THRESHOLDS,
        every_step=True,
    )


def _exh_energy(case: CrystalCase, state: np.ndarray, medium, orientation, margin):
    """The E x H energy of a state, and the eigenproblem conditioning it carries.

    E from the tables' gauged map, H from the solver's own h (forward_branches),
    signed by each sample's gauge, so not from k x e: sum_{c, b} w_c w_b
    Re(E x H*)_z / 2 over the admitted samples.
    """
    tables = case.tables
    columns, bins = np.nonzero(tables.admitted)
    omega = GRID.omega[bins]
    q = np.asarray(tables.q)[columns]
    permittivity = medium.permittivity_lab(omega, orientation)
    solved = forward_branches(
        permittivity, omega, q[:, 0], q[:, 1], separation_margin=margin
    )
    gauged = np.moveaxis(np.asarray(tables.field_map), -1, 1)[columns, bins]
    signs = np.sign(np.sum(np.asarray(solved.electric) * gauged, axis=-2))
    assert np.all(np.abs(signs) == 1.0)
    magnetic = np.asarray(solved.magnetic) * signs[:, None, :]
    amplitudes = state[columns, :, bins]  # (n, 2)
    electric_field = np.einsum("nkj,nj->nk", gauged, amplitudes)
    magnetic_field = np.einsum("nkj,nj->nk", magnetic, amplitudes)
    flux = 0.5 * np.real(
        electric_field[:, 0] * np.conj(magnetic_field[:, 1])
        - electric_field[:, 1] * np.conj(magnetic_field[:, 0])
    )
    weights = np.asarray(tables.column_weight)[columns] * WEIGHTS[bins]
    scaled, _ = scaled_berreman(permittivity, omega, q[:, 0], q[:, 1])
    _, vectors = np.linalg.eig(scaled)
    conditioning = float(
        np.max(
            np.linalg.cond(vectors)
            * np.linalg.norm(scaled, 2, axis=(-2, -1))
            / (omega / C)
        )
    )
    return float(np.sum(weights * flux)), conditioning


@pytest.mark.medium
@pytest.mark.parametrize("configuration", ["collar", "cutoff"])
def test_v_e2_mask_removal_is_counted_with_the_split_absorber(configuration):
    # V-E2 (SEP 8 sections 6.5 and 6.6): the split temporal absorber spreads content
    # off M, which the mask removes and the ledger counts with that absorber. After
    # every accepted step (a) the raw energy equals the E x H energy, (b) the mask
    # removed something, inside the temporal entry, and (c) the launch energy is the
    # final one plus what both absorbers removed, to the node collar's trapezoid and
    # the stepper (the spectral collar is off; the ramp's share is bounded).
    case = _v_e2_case(configuration)
    problem = case.translation.problem
    medium, orientation, margin = (
        (LINEAR, ORIENTATION, 1e-3)
        if configuration == "collar"
        else (uniaxial_medium(1.6, 1.5), CUTOFF_ORIENTATION, 1e-3)
    )
    steps = len(case.translation.request.stepper.save_planes)
    previous = 0.0
    problem_, request = _requested(case, ("absorbed_energy", "absorbed_power"))
    backend = NumpyRefBackend(problem_, request, grid=GRID)
    backend.workspace.bind_crystal_statistics(mask_warning=None)  # a test value
    # The mask's removal after the split, read at every observation.
    removals: list[float] = []

    def watch(session, batch):
        ledger = backend.workspace.absorbed_ledger
        assert ledger is not None
        removals.append(ledger.mask_after_split)

    result = run(backend, problem_, request, between=watch)
    for plane, state in zip(result.observations[1:], result.fields[1:], strict=True):
        raw = energy(state, case)
        exh, conditioning = _exh_energy(case, state, medium, orientation, margin)
        assert_within(
            exh,
            raw,
            gamma(64) * conditioning + gamma(state.size),
            what=f"z = {plane.z}",
        )
        absorbed = plane.stats["absorbed_energy"]
        assert absorbed[1] > previous
        previous = float(absorbed[1])
    assert len(result.observations) == steps + 1
    # (b): it grew at every step, so the mask removed something after every split.
    assert np.count_nonzero(np.diff([0.0, *removals]) > 0.0) == steps
    ledger = backend.workspace.absorbed_ledger
    assert ledger is not None
    assert (
        0.0
        < ledger.mask_after_split
        < float(result.observations[-1].stats["absorbed_energy"][1])
    )
    initial = energy(problem.initial.field0, case)
    final = energy(result.fields[-1], case)
    absorbed = result.observations[-1].stats["absorbed_energy"]
    geometry = problem.transform.geometry
    rate = (
        0.0
        if geometry is None or geometry.absorber_rate is None
        else float(np.max(geometry.absorber_rate))
    )
    dz = LENGTH / steps
    trapezoid = (rate * dz) ** 2 / 12.0 * absorbed[0]
    ramp = _ramp_bound(result, LENGTH)
    rounding = (steps * 8.0 * EPS + 2.0 * gamma(problem.initial.field0.size)) * initial
    balance = initial - final - float(np.sum(absorbed))
    # No stepper term: the split's removal is exact, and without an in-stage term
    # each stage is exp(D h) (d = 0), so the cutoff configuration has none; the
    # collar's in-stage term is linear and smooth, and DOPRI5's error on it falls as
    # dz^5 (the state moves by 7.9e-12 relative from 1 to 2 steps, 2.4e-13 from 2 to
    # 4, 7.6e-15 from 4 to 16 and 1.6e-15 from 16 to 32, with the temporal absorber
    # off), so at 16 steps it is about 1e-17 of the state, and halving 16 steps
    # leaves the final energy unchanged to the last bit: below the rounding term.
    assert abs(balance) <= trapezoid + ramp + rounding


@pytest.mark.parametrize("configuration", ["collar", "cutoff"])
def test_v_e2_in_stage_mask_removes_nothing(configuration, monkeypatch):
    # SEP 8 section 6.6: with both absorbers in-stage the stage term is masked, the
    # state stays on M, and the mask at each finish removes exactly nothing; the
    # masked term's energy rate is the whole term's, which the ledger integrates.
    case = _v_e2_case(configuration, "nonlinear")
    tables = case.tables
    seen: list[float] = []
    original = workspace_module.NumpyWorkspace._crystal_mask

    def spy(self, state, **options):
        seen.append(off_mask(state, tables))
        return original(self, state, **options)

    monkeypatch.setattr(workspace_module.NumpyWorkspace, "_crystal_mask", spy)
    result, backend = _run(case, ("absorbed_energy",))
    steps = len(case.translation.request.stepper.save_planes)
    # One at load, one at each finish.
    assert len(seen) == steps + 1
    assert all(value == 0.0 for value in seen)
    ledger = backend.workspace.absorbed_ledger
    assert ledger is not None
    assert ledger.mask_after_split == 0.0
    assert result.observations[-1].stats["absorbed_energy"][1] > 0.0


def off_mask(state: np.ndarray, tables) -> float:
    """The test's own energy off M: J/m^2, J/m or J."""
    weights = np.asarray(tables.column_weight)[:, None, None] * WEIGHTS
    off = ~tables.admitted[:, None, :]
    return (
        0.5 * EPS0 * C * float(np.sum(np.where(off, weights * np.abs(state) ** 2, 0.0)))
    )


# --- the account's cost and its commitment -------------------------------------------


@pytest.mark.parametrize("scheme", ["nonlinear", "split_step"])
def test_absorbed_energy_costs_nothing_unasked(scheme, monkeypatch):
    # SEP 8 section 6.6: the account runs only for a run that asks for
    # absorbed_energy; an unasked run calls the absorber term only from its stages
    # and sums no energy, so it is the run it was before the account existed.
    case = _linear_case(
        COLLAR_LINE,
        _pulse,
        steps=4,
        absorber_=TEMPORAL,
        scheme=scheme,
        spatial_absorber=SpatialAbsorber(),
    )
    counts = {"term": 0, "energy": 0}
    term = CrystalPass.absorber_term
    sums = workspace_module.crystal_energy

    def counted_term(self, lab, **options):
        # Only a call that forms a term costs anything: an absent channel's is None.
        found = term(self, lab, **options)
        counts["term"] += found is not None
        return found

    def counted_energy(*args):
        counts["energy"] += 1
        return sums(*args)

    monkeypatch.setattr(CrystalPass, "absorber_term", counted_term)
    monkeypatch.setattr(workspace_module, "crystal_energy", counted_energy)
    stages = len(case.translation.request.stepper.tableau.nodes)
    _run(case, ())
    # DOPRI5's first stage is the previous step's last (FSAL) on all but the first.
    unasked = dict(counts)
    assert unasked["energy"] == 0
    counts.update(term=0, energy=0)
    _run(case, ("absorbed_energy",))
    steps = 4
    channels = 2 if scheme == "nonlinear" else 1
    # In-stage: one term per channel per accepted state (the load's included); split:
    # the node collar at each step's two ends.
    extra = channels * (steps + 1) if scheme == "nonlinear" else 2 * steps + 1
    assert counts["term"] == unasked["term"] + extra
    assert counts["energy"] == (0 if scheme == "nonlinear" else 2 * steps)
    assert unasked["term"] <= steps * stages


def test_absorbed_energy_commits_only_the_installed_step():
    # A finished step is held until its state is installed: a trial that is finished
    # and never committed (a timing probe) adds nothing, and installing any other
    # state leaves the account alone.
    case = _split_case("plane_wave", 16)
    problem, request = _requested(case, ("absorbed_energy",))
    workspace = NumpyRefBackend(problem, request, grid=GRID).workspace
    launch = problem.initial.field0
    workspace.load(launch, None, z=0.0, resume=False)
    assert np.array_equal(workspace.absorbed_energy(), np.zeros(2))
    finished, _ = workspace.finish(workspace.committed(), LENGTH / 16)
    assert np.array_equal(workspace.absorbed_energy(), np.zeros(2))
    workspace.install(np.array(finished))
    assert np.array_equal(workspace.absorbed_energy(), np.zeros(2))
    workspace.install(finished)
    assert workspace.absorbed_energy()[1] > 0.0
    # A reload starts the account again.
    workspace.load(launch, None, z=0.0, resume=False)
    assert np.array_equal(workspace.absorbed_energy(), np.zeros(2))


def test_absorbed_energy_refused_without_the_account():
    problem, request = make_crystal_problem("line")
    workspace = NumpyRefBackend(problem, request, grid=GRID).workspace
    assert workspace.absorbed_ledger is None
    with pytest.raises(BackendError, match="absorbed_energy is kept only"):
        workspace.absorbed_energy()
    workspace.load(problem.initial.field0, None, z=0.0, resume=False)
    workspace.bind_crystal_statistics(mask_warning=None)  # a test value
    with pytest.raises(BackendError, match="keeps the account only for a run whose"):
        workspace.stats(StatsSpec(names=("absorbed_energy",)), 0.0)


def test_absorbed_energy_statistic_reads_the_account():
    # The statistic at a plane is the account at that plane, as a copy.
    case = _split_case("plane_wave", 16)
    result, backend = _run(case, ("absorbed_energy",))
    last = result.observations[-1].stats["absorbed_energy"]
    assert np.array_equal(last, backend.workspace.absorbed_energy())
    assert result.observations[0].stats["absorbed_energy"].tolist() == [0.0, 0.0]


# --- The account at an interpolated plane, and on a resumed start --------------------


def _dense(
    case: CrystalCase,
    planes: list[float],
    names: tuple[str, ...],
    dz_max: float = LENGTH / 8,
):
    """Run `case` adaptively, its planes interpolated, steps at most `dz_max`."""
    problem, request = case.translation
    stepper = dataclasses.replace(
        request.stepper,
        schedule=None,
        interpolate_planes=True,
        save_planes=planes,
        dz_max=dz_max,
        dz_init=dz_max,
    )
    request = describe_run(stepper, stats=StatsSpec(names=names))
    validate_run(problem, request)
    backend = NumpyRefBackend(problem, request, grid=case.grid)
    backend.workspace.bind_crystal_statistics(mask_warning=None)  # a test value
    return run(backend, problem, request), backend


def _in_stage_temporal(length: float, steps: int) -> CrystalCase:
    return _linear_case(
        PlaneWaveGrid(), _delayed_pulse, length=length, steps=steps, absorber_=TEMPORAL
    )


@pytest.mark.parametrize(
    "channel", [pytest.param("node_collar", marks=pytest.mark.medium), "temporal"]
)
def test_absorbed_energy_at_an_interpolated_plane(channel, monkeypatch):
    # A plane inside an accepted step (0.37 L, inside the step from L/4 to 3L/8 or a
    # shorter one) observes the step's interpolated state; the account there is the
    # step start's plus the trapezoid to the plane. U_0 less the interpolated state's
    # energy then closes it within the trapezoid's excess, (alpha_max dz_max)^2 / 12
    # of the account, plus the interpolated energy's own error: measured here as its
    # departure from a fixed-step run landing on the plane, 16 steps, whose own error
    # is its departure from 8 steps (both measured 1e-15 U_0 and below, against a
    # trapezoid term of 4e-8 and 4e-7 U_0). The account at the crossing step's end
    # would be off by the removal over the rest of the step, 2e-4 U_0.
    if channel == "node_collar":
        case_of = functools.partial(_collar_line, grid_nodes=32, fraction=1.5)
        names: tuple[str, ...] = ("absorbed_energy", "absorbed_power")
    else:
        case_of = _in_stage_temporal
        names = ("absorbed_energy",)
    case = case_of(LENGTH, 8)
    problem = case.translation.problem
    plane = 0.37 * LENGTH
    held: list[float] = []
    hold = workspace_module.NumpyWorkspace.hold_interpolated

    def spy(self, state, *, start, dz, position):
        held.append(position)
        hold(self, state, start=start, dz=dz, position=position)

    monkeypatch.setattr(workspace_module.NumpyWorkspace, "hold_interpolated", spy)
    result, backend = _dense(case, [plane, LENGTH], names)
    assert held == [plane]  # the plane is interpolated, the end is landed
    geometry = problem.transform.geometry
    rate = (
        (None if geometry is None else geometry.absorber_rate)
        if channel == "node_collar"
        else problem.responses.temporal_absorber_fine
    )
    assert rate is not None
    alpha_max = float(np.max(np.asarray(rate)))
    initial = energy(problem.initial.field0, case)
    observed = result.observations[1]
    assert observed.z == plane
    found = observed.stats["absorbed_energy"]
    assert found[1 - _ae(channel)] == 0.0
    account = float(found[_ae(channel)])
    interpolated = energy(result.fields[1], case)
    fine = energy(_run(case_of(plane, 16))[0].fields[-1], case)
    coarse = energy(_run(case_of(plane, 8))[0].fields[-1], case)
    interpolant = abs(interpolated - fine) + abs(fine - coarse)
    trapezoid = (alpha_max * LENGTH / 8) ** 2 / 12.0 * account
    # The safety ramp's removal (the node collar's case) and the two energies'
    # rounding lower the closure; neither is in the account.
    ramp = _ramp_bound(result, plane) if channel == "node_collar" else 0.0
    rounding = 2.0 * gamma(problem.initial.field0.size) * initial
    excess = account - (initial - interpolated)
    assert -(interpolant + ramp + rounding) <= excess
    assert excess <= trapezoid + interpolant + rounding
    assert trapezoid <= 1e-6 * initial
    # The landed end reads the committed account, unchanged.
    last = result.observations[-1].stats["absorbed_energy"]
    ledger = backend.workspace.absorbed_ledger
    assert ledger is not None
    assert last.tolist() == [ledger.node_collar, ledger.temporal]


@pytest.mark.medium
def test_absorbed_energy_at_an_interpolated_plane_of_one_step(monkeypatch):
    # The whole length in one step (dz = L), the node collar in-stage, a plane at
    # 0.37 L inside it: the account there is the launch's (zero) plus the trapezoid
    # to the plane, and U_0 less the interpolated state's energy closes it within the
    # trapezoid's excess over that interval, (alpha_max 0.37 L)^2 / 12 of the account,
    # plus the interpolant's error and the safety ramp's removal, measured as in the
    # test above against a fixed-step run landing on the plane.
    case = _collar_line(LENGTH, 1)
    problem = case.translation.problem
    plane = 0.37 * LENGTH
    held: list[float] = []
    hold = workspace_module.NumpyWorkspace.hold_interpolated

    def spy(self, state, *, start, dz, position):
        held.append(dz)
        hold(self, state, start=start, dz=dz, position=position)

    monkeypatch.setattr(workspace_module.NumpyWorkspace, "hold_interpolated", spy)
    result, _ = _dense(
        case, [plane, LENGTH], ("absorbed_energy", "absorbed_power"), dz_max=LENGTH
    )
    assert held == [LENGTH]  # one step over the whole length crossed the plane
    geometry = problem.transform.geometry
    assert geometry is not None
    alpha_max = float(np.max(np.asarray(geometry.absorber_rate)))
    initial = energy(problem.initial.field0, case)
    account = float(result.observations[1].stats["absorbed_energy"][0])
    interpolated = energy(result.fields[1], case)
    fine = energy(_run(_collar_line(plane, 16))[0].fields[-1], case)
    coarse = energy(_run(_collar_line(plane, 8))[0].fields[-1], case)
    interpolant = abs(interpolated - fine) + abs(fine - coarse)
    trapezoid = (alpha_max * plane) ** 2 / 12.0 * account
    ramp = _ramp_bound(result, plane)
    rounding = 2.0 * gamma(problem.initial.field0.size) * initial
    excess = account - (initial - interpolated)
    assert -(interpolant + ramp + rounding) <= excess
    assert excess <= trapezoid + interpolant + rounding
    assert account > 1e-3 * initial


def test_absorbed_energy_at_an_interpolated_plane_needs_its_step():
    # An interpolated state whose step is not the last one committed is refused by
    # name, rather than read against the wrong step's start.
    case = _in_stage_temporal(LENGTH, 8)
    problem, request = _requested(case, ("absorbed_energy",))
    workspace = NumpyRefBackend(problem, request, grid=GRID).workspace
    workspace.load(problem.initial.field0, None, z=0.0, resume=False)
    state = np.array(workspace.committed())
    workspace.install(state)
    workspace.hold_interpolated(state, start=0.0, dz=LENGTH / 8, position=LENGTH / 16)
    with pytest.raises(BackendError, match=r"interpolated plane .* \(length none\)"):
        workspace.absorbed_energy()
    # A committed step of another length is not the interpolated one's.
    finished, _ = workspace.finish(workspace.committed(), LENGTH / 4)
    workspace.install(finished)
    state = np.array(finished)
    workspace.install(state)
    workspace.hold_interpolated(state, start=0.0, dz=LENGTH / 8, position=LENGTH / 16)
    with pytest.raises(BackendError, match="is not the interpolated one"):
        workspace.absorbed_energy()
    # Another state installed forgets the interpolated one, and releases it.
    held = weakref.ref(state)
    workspace.install(np.array(state))
    del state
    assert held() is None
    assert workspace.absorbed_energy()[1] > 0.0


def test_absorbed_energy_refused_on_a_resumed_start():
    # The account runs from the launch; a resumed start would restart it at zero.
    case = _in_stage_temporal(LENGTH, 8)
    problem, request = _requested(case, ("absorbed_energy",))
    workspace = NumpyRefBackend(problem, request, grid=GRID).workspace
    with pytest.raises(BackendError, match="absorbed_energy is accounted from a run's"):
        workspace.load(problem.initial.field0, None, z=0.0, resume=True)
    # Without the account a resumed start loads as before.
    plain = NumpyRefBackend(*case.translation, grid=GRID).workspace
    plain.load(problem.initial.field0, None, z=0.0, resume=True)
    # and keeps no interpolated state for an account it does not run.
    state = np.array(plain.committed())
    held = weakref.ref(state)
    plain.hold_interpolated(state, start=0.0, dz=LENGTH / 8, position=LENGTH / 16)
    del state
    assert held() is None
