# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The reference backend runs the crystal route (SEP 8 sections 6.4 and 6.7).

The backend admits a crystal problem of each kind, dispatches its stage source to the
crystal pass before every shortcut that reads a response order of the accumulation
alone as no nonlinearity, resolves the propagator mode for it, refuses the multistep
integrator by name, and keeps the predicates written for the other routes from
treating the plane wave as a modal problem: the collar rule, the structurally zero
source, the export's power conversion and the statistics' power weight.

The linear core is checked against the exact exponential of the stored operator (V-L,
the constant operator of section 6.4); the quadratic source against undepleted,
phase-matched plane-wave SHG (section 4.11), in a medium chosen so that the time-sliced
reference is exact: constant indices and ``d22`` alone, ordinary in, ordinary out
(``o + o -> o``), with the frame on the ordinary branch, so that neither wave walks off.
"""

import functools
import math

import numpy as np
import pytest

from backends.crystal_cases import GRID, KINDS, LENGTH, make_crystal_problem
from backends.crystal_runs import (
    CrystalCase,
    band,
    branch_signal,
    crystal_case,
    energy,
    quasi_cw_launch,
    run_final,
    with_method,
)
from bounds import EPS, assert_within
from builders import uniaxial_medium
from sessions.executors import IDENTITY, STORED
from sessions.runs import final_field
from solprop.backends.ledger import source_absent
from solprop.backends.numpy_ref.backend import NumpyRefBackend
from solprop.backends.records import collar_rests
from solprop.boundaries import absorber
from solprop.constants import EPS0, C
from solprop.crystal import CrystalFrame, CrystalOrientation, branch_coupling
from solprop.crystal.limits import shg_undepleted_intensity
from solprop.exceptions import BackendError, TranslationError
from solprop.grid import FieldGrid, FreeGrid, LineGrid, PlaneWaveGrid
from solprop.spatial_absorber import SpatialAbsorber
from solprop.stats import StatsSpec
from solprop.stepper.low_storage import LowStorageRungeKutta
from solprop.stepper.multistep import Multistep
from solprop.stepper.settings import PropagatorMode

WAVELENGTH = 1030e-9
"""The fundamental's wavelength and the frame's, m."""

OMEGA_1 = 2.0 * math.pi * C / WAVELENGTH
"""The fundamental's angular frequency, rad/s."""

FWHM = 150e-15
"""The pulses' intensity FWHM, s."""

ORIENTATION = CrystalOrientation.from_wave_normal(0.4, 0.0)
"""The optic axis at 0.4 rad from laboratory z, in the xz plane."""

FRAME = CrystalFrame.branch("ordinary", wavelength=WAVELENGTH)
"""The ordinary branch's group delay: with constant indices, its phase index."""

ORDINARY = 0
"""The ordinary branch's index: the slow one (1.66 against at most 1.66 for e)."""

SH_BAND = (2.0 * math.pi * C / 600e-9, 2.0 * math.pi * C / 400e-9)
"""The second harmonic's band, 400 to 600 nm, rad/s: disjoint from the fundamental's
(1030 nm), the rectification's (near DC) and the third harmonic's (outside the active
band)."""


D22 = 2e-12
"""The medium's only tensor element, m/V (a test value)."""

N_O = 1.66
"""The ordinary index, constant."""


def _d22_medium():
    """Constant indices 1.66 and 1.55, ``d22 = 2 pm/V`` alone (a test value).

    ``d22`` drives ``P_y`` from ``E_y^2`` only. The ordinary field is ``y`` and the
    extraordinary field has no ``y`` component at ``q = 0`` with the optic axis in the
    xz plane, so on the plane wave the only product is ``o + o -> o``, phase-matched
    with no group-velocity mismatch.
    """
    d = np.zeros((3, 6))
    d[1, 1] = D22
    return uniaxial_medium(N_O, 1.55, d)


@functools.cache
def _shg_problem(*, peak_field: float, length: float, steps: int) -> CrystalCase:
    """A plane-wave ordinary 150 fs pulse at 1030 nm in the ``d22`` medium."""
    return crystal_case(
        PlaneWaveGrid(),
        _d22_medium(),
        ORIENTATION,
        quasi_cw_launch(
            branch=ORDINARY, wavelength=WAVELENGTH, fwhm=FWHM, peak_field=peak_field
        ),
        frame=FRAME,
        length=length,
        steps=steps,
    )


@functools.cache
def _shg_case(
    *,
    peak_field: float,
    length: float,
    steps: int,
    integrator: LowStorageRungeKutta | Multistep | None = None,
    mode: PropagatorMode = "auto",
) -> CrystalCase:
    """The SHG problem with an integrator and propagator mode: one table build each."""
    case = _shg_problem(peak_field=peak_field, length=length, steps=steps)
    if integrator is None and mode == "auto":
        return case
    return with_method(case, integrator=integrator, propagator_mode=mode)


# The plane-wave SHG run (SEP 8 section 4.11): 1e7 V/m over 10 um, a conversion of
# (Gamma L)^2 = 3e-7 with Gamma = omega_1 C peak / c = 57 1/m.
_SHORT = {"peak_field": 1e7, "length": 10e-6, "steps": 4}

# The integrator comparison: 2e8 V/m over 100 um on 64 steps of 1.6 um, Gamma = 1.1e3
# 1/m, Gamma L = 0.11.
_LONG = {"peak_field": 2e8, "length": 1e-4, "steps": 64}


def _collar():
    """The builder grid's absorber, weak enough for its 12.5 um steps in-stage.

    Its in-stage temporal collar peaks at 12.6 / 1e-2 = 1.3e3 1/m, so h alpha / 2 is
    8e-3, far inside the explicit scheme's limit.
    """
    return absorber(GRID, boundary_length=1e-2)


@functools.cache
def _final(**options) -> np.ndarray:
    """The final state of an SHG case, run once per configuration."""
    state = run_final(_shg_case(**options))
    state.setflags(write=False)
    return state


@pytest.mark.parametrize("kind", KINDS)
def test_crystal_route_runs_on_numpy_ref(kind):
    # SEP 8 section 6.7: the reference executes a crystal problem of each kind.
    problem, request = make_crystal_problem(kind)
    state = final_field(NumpyRefBackend(problem, request), problem, request)
    assert state.shape == problem.shape
    assert np.all(np.isfinite(state))
    assert np.any(state != 0.0)


_LINEAR_GRID = FieldGrid.from_limits(LENGTH, WAVELENGTH, (900e-9, 1200e-9), 1e-12)
"""The linear runs' time grid: the 150 fs pulse's band alone (309 active bins of
1280), so that the branch tables build in a fraction of a second. No
product is formed with d = 0, so the nonlinear grid's second-harmonic band is not
needed."""

_LINEAR_SPACES = {
    "plane_wave": PlaneWaveGrid(),
    "line": LineGrid(300e-6, 16),
    "cartesian": FreeGrid(300e-6, 8, 300e-6, 4),
}


def _both_branches(admitted, box, grid, space):
    """An ordinary pulse beside an extraordinary one, each with a 75 um waist."""
    ordinary, extraordinary = (
        quasi_cw_launch(
            branch=branch,
            wavelength=WAVELENGTH,
            fwhm=FWHM,
            peak_field=1e7,
            waist=75e-6,
        )
        for branch in (0, 1)
    )
    return ordinary(admitted, box, grid, space) + extraordinary(
        admitted, box, grid, space
    )


@pytest.mark.parametrize("kind", KINDS)
def test_crystal_linear_run_is_the_exponential(kind):
    # V-L, the linear core (SEP 8 section 6.4): with d = 0 every stage's source is
    # exactly zero, so the run is the stored operator's exponential. The frame is the
    # ordinary branch's phase index, so the ordinary phase at q = 0 is zero to
    # rounding: the extraordinary pulse (on every grid) and the off-axis columns (line
    # and Cartesian) carry the phase that tests the operator's sign.
    steps = 2
    case = crystal_case(
        _LINEAR_SPACES[kind],
        uniaxial_medium(1.66, 1.55),
        ORIENTATION,
        _both_branches,
        frame=FRAME,
        length=LENGTH,
        steps=steps,
        grid=_LINEAR_GRID,
    )
    problem = case.translation.problem
    field0 = problem.initial.field0
    phi = problem.linear.phi_constant
    assert phi is not None
    exact = np.exp(phi * LENGTH) * field0
    state = run_final(case)
    # Each step multiplies a sample by one computed exponential, exp(phi h), once:
    # the interaction-picture stages add exact zeros. Budget 7 roundings of 4 eps per
    # stage-carrying step (the exponential's own rounding and the complex multiply,
    # with a margin), times max|state|; plus the phase's own rounding, h phi rounded
    # differs from L phi split in two by 4 eps |Im phi L| radians at most.
    phase = float(np.max(np.abs(np.imag(phi) * LENGTH)))
    bound = (steps * 7 * 4 * EPS + 4 * EPS * phase) * float(np.max(np.abs(exact)))
    assert_within(state, exact, bound, elementwise=True, what=kind)
    # The test would pass for any operator if nothing turned: the phase is large.
    moved = np.abs(exact - field0)
    assert float(np.max(moved[:, 1])) > 0.5 * float(np.max(np.abs(field0[:, 1])))


def test_plane_wave_shg_source_is_not_dropped():
    # SEP 8 section 4.11, V-N1's undepleted limit: the quadratic source of the plane
    # wave, whose response order is the accumulation alone, reaches the stage.
    case = _shg_case(**_SHORT)
    state = _final(**_SHORT)
    harmonic_band = band(case.grid, *SH_BAND)
    harmonic = energy(np.where(harmonic_band, state, 0.0), case)
    # The launch holds only its transform's rounding in the band (4e-28 J/m^2, 1e-19
    # of the harmonic made), which a dropped source would carry through unchanged.
    launch = case.translation.problem.initial.field0
    assert harmonic > 1e10 * energy(np.where(harmonic_band, launch, 0.0), case)
    # The reference in equal-flux form: every index 1 and d_eff = C. For the ordinary
    # field y / sqrt(n_o) at q = 0, C = d22 / n_o^1.5, from the medium's own numbers;
    # the tables' ordinary vectors give the same to the rounding of their eigenvector
    # solve, so a wrong scale of the field map cannot cancel against the reference.
    coupling = D22 / N_O**1.5
    omega = np.asarray(case.grid.omega)
    fundamental = int(np.argmin(np.abs(omega - OMEGA_1)))
    second = int(np.argmin(np.abs(omega - 2.0 * OMEGA_1)))
    field_map = case.tables.field_map[0]
    tabulated = branch_coupling(
        case.tables.d_lab,
        e_3=field_map[:, ORDINARY, second],
        e_1=field_map[:, ORDINARY, fundamental],
        e_2=field_map[:, ORDINARY, fundamental],
    )
    assert tabulated == pytest.approx(coupling, rel=16 * EPS, abs=0.0)
    peak = _SHORT["peak_field"]
    length = _SHORT["length"]
    intensity = shg_undepleted_intensity(
        omega_1=OMEGA_1,
        n_1=1.0,
        n_2=1.0,
        d_eff=coupling,
        intensity_1=0.5 * EPS0 * C * peak**2,
        length=length,
        mismatch=0.0,
    )
    # I_2 is quadratic in I_1, whose profile is exp(-4 ln2 t^2 / fwhm^2): the
    # harmonic's fluence is I_2 at the peak times the integral of its square.
    expected = intensity * FWHM * math.sqrt(math.pi / (8.0 * math.log(2.0)))
    # Two corrections to the sinc^2 law, each derived for this pulse:
    # - Bandwidth, +9.2e-6. The source of each harmonic bin carries that bin's own
    #   frequency, the law 2 omega_1. The harmonic's envelope is exp(-a t^2) with
    #   a = 4 ln2 / fwhm^2 (the square of the fundamental's), whose spectral power has
    #   <delta^2> = a about its centre, so the fluence gains <(omega/2 omega_1)^2> =
    #   1 + a / (2 omega_1)^2.
    # - Depletion, -1.8e-7. Phase-matched SHG of equal-flux amplitudes is
    #   a_2 = a_1(0) tanh(Gamma z), Gamma = omega_1 C |a_1| / c, so the converted
    #   fraction is (Gamma L)^2 (1 - (2/3)(Gamma L)^2); per time slice Gamma^2 follows
    #   I_1, and averaged with the weight I_1^2 of the harmonic made, the I_1^3 term
    #   carries the integral of the profile cubed over the integral of its square,
    #   sqrt(2/3).
    bandwidth = 1.0 + 4.0 * math.log(2.0) / (FWHM**2 * (2.0 * OMEGA_1) ** 2)
    gamma_length = OMEGA_1 * coupling * peak / C * length
    depletion = 1.0 - (2.0 / 3.0) * gamma_length**2 * math.sqrt(2.0 / 3.0)
    # Envelope (class T): the next terms are of order (Gamma L)^4 = 1e-13 and the
    # stepper's error (measured residual 1.4e-11, the same at 4, 8 and 16 steps).
    assert harmonic == pytest.approx(
        expected * bandwidth * depletion, rel=1e-9, abs=0.0
    )


def _mode_of(**options) -> str:
    case = _shg_case(**options)
    problem, request = case.translation
    return NumpyRefBackend(problem, request)._propagator_mode


def test_crystal_auto_propagator_recomputes():
    # SEP 8 section 6.4 and C4: DOPRI5 with "auto" recomputes on the crystal route.
    # The low-storage march keeps its constant-operator rule, one held exp(h D / 2),
    # and an explicit "tabulate" is honoured.
    assert _mode_of(**_SHORT) == "recompute"
    low_storage = LowStorageRungeKutta()
    assert _mode_of(**_SHORT, integrator=low_storage) == "tabulate"
    assert _mode_of(**_SHORT, integrator=low_storage, mode="tabulate") == "tabulate"
    assert _mode_of(**_SHORT, integrator=low_storage, mode="recompute") == "recompute"


def test_crystal_low_storage_matches_dopri5():
    # SEP 8 section 6.4: the low-storage march on the crystal route. An accuracy
    # envelope (class T): schemes of order 4 and 5 at h = 1.6 um against a conversion
    # rate of 1.1e3 1/m (Gamma h = 1.7e-3). The truncation constants are not at hand,
    # so the bound is 100 times the measured difference, 2.2e-13.
    case = _shg_case(**_LONG)
    harmonic = band(case.grid, *SH_BAND)
    dopri5 = _final(**_LONG)
    low_storage = _final(**_LONG, integrator=LowStorageRungeKutta())
    assert_within(
        low_storage[..., harmonic], dopri5[..., harmonic], 2.2e-11, what="SH band"
    )


def _propagators(**options) -> tuple[int, int]:
    case = _shg_case(**options)
    problem, request = case.translation
    ledger = NumpyRefBackend(problem, request).memory_ledger()
    state = math.prod(problem.shape) * 16
    return ledger["propagators"], state


def test_crystal_low_storage_auto_tabulates_one_flow_volume():
    # SEP 8 section 6.4 item 3 and C4 resolve "auto" to recomputing on this route; the
    # low-storage march keeps its one volume of exp(h D / 2) instead, which the
    # memory ledger and the native admission already count (`low_storage_flows`).
    held, state = _propagators(**_SHORT, integrator=LowStorageRungeKutta())
    assert held == state
    # DOPRI5 holds the recomputed pair exp(+dPhi), exp(-dPhi) of one stage, not the
    # tabulated pair per distinct fraction.
    held, state = _propagators(**_SHORT)
    assert held == 2 * state


def test_crystal_low_storage_tabulate_equals_recompute():
    # The same exponentials, held or formed afresh at each use: agreement to the
    # rounding of one exponential and multiply per step over 64 steps (4 eps each).
    low_storage = LowStorageRungeKutta()
    tabulated = _final(**_LONG, integrator=low_storage, mode="tabulate")
    recomputed = _final(**_LONG, integrator=low_storage, mode="recompute")
    assert_within(tabulated, recomputed, 64 * 4 * EPS, what="tabulate vs recompute")


def test_crystal_refuses_multistep_by_name():
    # SEP 8 section 6.7: the multistep integrator is not admitted on the crystal
    # route by the reference, and says so by route and integrator.
    case = _shg_case(**_SHORT, integrator=Multistep())
    problem, request = case.translation
    with pytest.raises(BackendError, match=r"plane-wave crystal.*multistep"):
        NumpyRefBackend(problem, request)


@pytest.mark.parametrize("arm", ["temporal", "node collar"])
def test_crystal_refuses_an_absorber_until_the_pass_applies_it(arm):
    # SEP 8 section 6.7: a crystal absorber acts on the branch amplitudes, which the
    # reference does not apply yet: refused by name rather than dropped. Each arm of
    # the refusal: a temporal collar on the plane wave, a node collar on the line.
    if arm == "temporal":
        problem, request = make_crystal_problem("plane_wave", absorber=_collar())
        name = "plane-wave crystal"
    else:
        # A real-space collar needs room outside the requested size.
        problem, request = crystal_case(
            LineGrid(300e-6, 32, collar_fraction=1.5),
            uniaxial_medium(N_O, 1.55),
            ORIENTATION,
            _both_branches,
            frame=FRAME,
            length=LENGTH,
            steps=2,
            grid=_LINEAR_GRID,
            spatial_absorber=SpatialAbsorber(),
        ).translation
        assert problem.responses.temporal_absorber is None
        assert problem.transform.geometry is not None
        assert np.any(problem.transform.geometry.absorber_rate)
        name = "line crystal"
    with pytest.raises(BackendError, match=rf"{name} route with an absorber"):
        NumpyRefBackend(problem, request)


def test_crystal_case_refuses_a_launch_off_the_mask():
    # SEP 8 section 4.5: the launch built after the tables is validated with them.
    def off_mask(admitted, box, grid, space):
        launch = np.zeros((admitted.shape[0], 2, admitted.shape[1]), dtype=complex)
        launch[0, 0, 0] = 1.0  # the DC bin, outside the active band
        return launch

    with pytest.raises(TranslationError, match="mask"):
        crystal_case(
            PlaneWaveGrid(),
            _d22_medium(),
            ORIENTATION,
            off_mask,
            frame=FRAME,
            length=_SHORT["length"],
            steps=1,
        )


def test_crystal_export_stored_is_conjugate_with_alternating_sign():
    # SEP 8 section 4.4: the branch amplitudes are equal-flux already, so the stored
    # export makes no power conversion (a plane-wave crystal has no modal power
    # weight to make one with) and is the optics conversion alone, (-1)^k conj.
    case = _shg_case(**_SHORT)
    identity = run_final(case, export=IDENTITY)
    stored = run_final(case, export=STORED)
    sign = (-1.0) ** np.arange(case.grid.n_omega)
    assert np.array_equal(stored, sign * np.conj(identity))


def test_crystal_statistics_buffer_is_empty():
    # SEP 8 section 6.7: no statistic is built on the crystal route, and the modal
    # power weight would be a plane-wave crystal's only state-sized statistics buffer.
    problem, request = make_crystal_problem("plane_wave")
    statistics = NumpyRefBackend(problem, request).workspace.statistics
    assert statistics.power_weight_bytes == 0
    state = problem.initial.field0
    assert statistics.collect(StatsSpec(), state, 0.0, alarm=math.nan) == {}
    with pytest.raises(BackendError, match="plane-wave crystal route"):
        statistics.collect(StatsSpec(names=("energy",)), state, 0.0, alarm=math.nan)


@pytest.mark.parametrize("kind", KINDS)
def test_source_absent_is_false_on_crystal(kind):
    # SEP 8 section 6.7: the crystal route's response order is the accumulation
    # alone, yet its source is the quadratic pass's. Without an in-stage absorber,
    # nothing else in the problem's structure says so.
    problem, _ = make_crystal_problem(kind)
    assert not source_absent(problem)


@pytest.mark.parametrize("kind", KINDS)
def test_collar_rests_is_false_on_crystal(kind):
    # SEP 8 section 6.7 with SEP 21 D15: the temporal collar term stays in every stage
    # on the crystal route. The plane wave has no geometry, which the rule would
    # otherwise read as a modal problem.
    problem, request = make_crystal_problem(kind, absorber=_collar())
    assert problem.responses.absorber_scheme == "nonlinear"
    assert not collar_rests(problem, request.stepper)


def test_quasi_cw_launch_energy():
    # SEP 8 section 4.4 for the helper: eps0 c times the integral of e^2, analytic for
    # a Gaussian pulse. The 2 ps window truncates it below 1e-30; the rest is rounding.
    case = _shg_case(**_SHORT)
    launch = case.translation.problem.initial.field0
    peak = _SHORT["peak_field"]
    expected = (
        0.5 * EPS0 * C * peak**2 * FWHM * math.sqrt(math.pi / (4.0 * math.log(2.0)))
    )
    assert energy(launch, case) == pytest.approx(expected, rel=1e-10, abs=0.0)
    # The optics-convention analytic signal at t = 0 is the peak, in phase.
    signal = branch_signal(
        launch, case, branch=ORDINARY, band=np.ones(case.grid.n_omega, dtype=bool)
    )
    centre = case.grid.n_to // 2
    assert signal[0, centre] == pytest.approx(peak, rel=1e-10, abs=0.0)
