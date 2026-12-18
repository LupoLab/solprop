# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Focused second-harmonic generation through Simulation.from_crystal (SEP 8 section 7).

The rows V-N2 (*Focused SHG*) and V-N3 (*Focused SHG with walk-off*): a Gaussian beam
focused into the crystal by the launch's ``propz``, o + o -> e, undepleted and
quasi-continuous, on the reference backend, against the references of SEP 8 Appendix A
(``oracles/focused_shg.py``): the focusing integral ``J`` (A.1) and Boyd and
Kleinman's ``h(sigma, B, xi)`` (A.3), by quadrature over the crystal's own length.

**The set-up.** A synthetic, weakly birefringent uniaxial crystal: ordinary index 1.5,
the extraordinary index chosen per case for the mismatch, ``|dk| L = 3.2`` on V-N2.
The tensor is ``d31 = d32 = d15 = d24`` (2 pm/V, a test value): the ordinary pair
drives the polarisation along the optic axis whatever its direction in the plane
normal to it. A 90 fs pulse at 1030 nm (intensity FWHM) in a 30 um waist (1/e field
radius), the waist at the crystal's centre (``propz = -L / 2``), with the frame on the
ordinary branch (the launch's default). The energies (1e-14 J/m on the line, 1e-19 J
on the Cartesian grid) convert at most 2e-9 of the fundamental. The run is read at
its exit: the harmonic's energy, and on V-N2 the on-axis amplitude at the pulse's peak.

- V-N2: the optic axis along laboratory ``y`` (theta = 90 degrees), so the ordinary
  fundamental and the extraordinary harmonic diffract isotropically in ``xz``; on the
  Cartesian grid the harmonic's diffraction along ``y`` is scaled by
  ``n_e^2 / n_o^2`` (Appendix A.2).
- V-N3: the optic axis in the ``xz`` plane at 45 degrees from ``z`` (135 degrees for
  the opposite walk-off), so the harmonic walks off along ``x``. Constant indices
  cannot phase-match away from the axis: the mismatch would be tied to the walk-off,
  ``sigma / B = k_1 w_0 tan(theta) / sqrt(xi)``, a mismatch of hundreds at
  ``B = 1``. Each index is therefore a smooth step, constant over the fundamental's
  band and over the harmonic's (``_StepIndex``): no dispersion inside either band,
  and the ordinary index at the harmonic above the fundamental's, by the step that
  matches the mismatch at the chosen walk-off.

**The tolerance.** Two references, two assertions per run.

Against the pulsed, anisotropic overlap (:func:`~oracles.focused_shg.pulsed_overlap`,
with every frequency pair's own confocal parameters, ``kappa``'s ``omega_3``,
``dk(omega_3)``, the harmonic's paraxial curvatures and, with walk-off, the coupling's
slope) the residual is bounded by what that reference leaves out:

- paraxial, ``4 (1 / k_1 w_0)^2`` = 5.3e-5 (``PARAXIAL``: second order in the
  divergence, coefficient measured, not derived), and ``rho^2`` with walk-off;
- the launch's removed share, four times (the harmonic is quartic in the field);
- depletion, ``4 eta_p R``: ``eta_p`` the conversion at the field's peak and ``R``
  the references' sign asymmetry (derived in ``energies``), below 1e-7 at these
  energies.

Against Appendix A (``J`` or ``h``) the signed residual less the computed signed
ratios between the references is held to that bound times their product plus the
chain's second order. The ratios are SEP 8 section 7 notes 1 and 2's terms,
computed:

- the pulse's bandwidth and group-delay mismatch: the pulsed overlap against the same
  at a continuous wave, up to 3.3e-4 on V-N2's cases;
- with walk-off, a term the notes do not list: the coupling's dependence on the
  harmonic's direction. ``C`` follows the extraordinary field's component along the
  optic axis, which turns with the wave normal, so ``C(q) = C(0) (1 + s q_x)`` with
  ``s = (cot theta - tan rho) / k_2``
  (:func:`~oracles.focused_shg.extraordinary_coupling_slope`). The walk-off makes the
  generated wave's ``q_x`` spectrum asymmetric (it phase-matches at
  ``q_x ~ dk / rho``), so the term is first order in the divergence: up to 4.1e-3 at
  ``B = 1``, ``sigma = -0.57``, falling as ``1 / B`` and changing sign with sigma;
- the harmonic's diffraction anisotropy: the overlap with the harmonic's paraxial
  curvatures (:func:`~oracles.focused_shg.extraordinary_paraxial`) against an
  isotropic one (``n_e^2 / n_o^2 - 1`` on V-N2's Cartesian grid, of the order of the
  birefringence with walk-off);
- ``dk / k_1``: Appendix A takes ``k_2 = 2 k_1`` in the harmonic's diffraction; the
  isotropic overlap with the real ``k_2`` against ``J`` or ``h``.

A term of the wrong sign (a reversed walk-off or coupling slope) is therefore not
absorbed by its own magnitude.

**Grids.** ``FieldGrid.from_limits(L, 1030 nm, (470 nm, 1150 nm), 0.4 ps)``, 513
bins (a 0.54 ps window: the pulse's intensity is 2e-11 of its peak at the edges).
Transverse spacing ``w_0 / 5`` on the line and ``w_0 / 4`` on the Cartesian grid, a
half-width of 2.75 times the beam's radius at the faces plus half the walk-off (the
launch refuses a beam whose launch-plane fluence at the edge exceeds 1e-6 of its
peak; here it is 2.7e-7): the fundamental's spectrum outside the product box
(margin 0.5) is below 1e-10 of its energy, and its on-axis amplitude share there,
``erfc(f q_max w_0 / 2)``, enters the on-axis tolerance. A fixed schedule of 16
steps (32 at ``xi = 6``): the 16-to-32 difference was at most 3e-6 of the harmonic's
energy when written (line, ``xi = 6``: 2.3e-6; line, ``B = 2``: 1.3e-8). Every grid's
degeneracy cone and the optic axis's clearance are asserted, and the cutoff fraction
is chosen for a largest wave-normal angle of 1 rad, inside the gauge's tilt limit
``arccos(sign_bound)`` and 90 times the beam's divergence. The thresholds,
controller, launch budget and energies are test values: SEP 8 Appendix E sets none.

Slow tier: each test records its run times and the worker's peak resident set size
during each run (``record_property``). Every case holds below 6 GB: the largest,
V-N2's Cartesian case at ``xi = 2.84`` (4624 columns), runs its two signs in turn.
"""

import dataclasses
import math
import threading
import time
from typing import Literal

import numpy as np
import psutil
import pytest
from scipy.optimize import brentq
from scipy.special import erfc

from backends.crystal_runs import CrystalCase, band, branch_signal
from bounds import gamma
from builders import TEST_INDEX_RANGE, uniaxial_medium
from oracles.focused_shg import (
    FocusedPulse,
    boyd_kleinman_h,
    extraordinary_coupling_slope,
    extraordinary_paraxial,
    focused_j,
    pulsed_on_axis,
    pulsed_overlap,
)
from sessions.runs import final_field
from solprop.backends.numpy_ref.backend import NumpyRefBackend
from solprop.constants import EPS0, C
from solprop.crystal import (
    CrystalLaunch,
    CrystalMedium,
    CrystalOrientation,
    CrystalThresholds,
)
from solprop.crystal.limits import branch_coupling
from solprop.driver import Simulation, SimulationSettings
from solprop.driver.routes.crystal import cone_report, cutoff_fraction_for_angle
from solprop.fourier import energy_weights
from solprop.grid import FieldGrid, FreeGrid, LineGrid
from solprop.physdata.glasses import GlassIndex
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.stepper import PIController
from solprop.stepper.schedule import FixedSchedule
from solprop.translate.problem import Translation
from solprop.translate.routes import crystal_tables_of

pytestmark = pytest.mark.slow

Geometry = Literal["cartesian", "line"]

WAVELENGTH = 1030e-9
"""The fundamental's wavelength, m."""

OMEGA_1 = 2.0 * math.pi * C / WAVELENGTH
"""The fundamental's angular frequency, rad/s."""

N_ORDINARY = 1.5
"""The ordinary index over the fundamental's band."""

WAIST = 30e-6
"""The waist, the 1/e radius of the field (SpatialPulse's 1/e^2 intensity radius), m."""

K_1 = N_ORDINARY * OMEGA_1 / C
"""The fundamental's wavenumber, rad/m."""

CONFOCAL = K_1 * WAIST**2
"""The confocal parameter ``b = k_1 w_0^2``: 8.24 mm."""

D_ELEMENT = 2e-12
"""``d31 = d32 = d15 = d24``, m/V (a test value)."""

FWHM = 90e-15
"""The pulse's intensity FWHM, s."""

CURVATURE = 4.0 * math.log(2.0) / FWHM**2
"""``a`` of the field product ``exp(-a t^2)``, 1/s^2: the power is ``exp(-a t^2)``."""

MISMATCH_LENGTH = 3.2
"""``|dk| L`` of V-N2's cases, near Boyd and Kleinman's optimum at ``xi = 2.84``."""

PER_WAIST = {"line": 5.0, "cartesian": 4.0}
"""Transverse samples per waist: the spacing is ``w_0 / PER_WAIST``."""

REACH = 2.75
"""The window's half-width in units of the beam's radius at the faces."""

ENERGY = {"line": 1e-14, "cartesian": 1e-19}
"""The launched energies, J/m and J (test values): conversion at most 2e-9, so the
depletion's share of the residual (first order in the conversion) is below 1e-7."""

LAUNCH_BUDGET = 1e-5
"""The launch budget (a test value): the beams lose at most 3e-8 to the box."""

MAX_ANGLE = 1.0
"""The largest wave-normal angle the cutoff fraction admits, rad."""

SIGN_BOUND = 0.5
"""The gauge's sign bound (a test value)."""

PARAXIAL = 4.0 / (K_1 * WAIST) ** 2
"""SEP 8 section 7 note 1's paraxial term: 4 (1 / k_1 w_0)^2 = 5.3e-5.

``(1 / k_1 w_0)^2`` is ``<q_x^2> / k_1^2`` of the fundamental's intensity spectrum per
transverse axis, the square of the divergence in the medium. (The note's
``(lambda / pi w_0)^2`` with the vacuum wavelength is ``(2 n)^2 = 9`` times it.) The
residual against the pulsed overlap is second order in it: ``-2.575``, ``-2.575`` and
``-2.587`` times it at 15, 30 and 60 um (line, ``xi = 1``, ``dk < 0``), at every
``xi`` down to 0.1, so it comes from the fields, not the propagation: the equal-flux
field vectors and flux weights of the three waves, which tilt with ``q``. Its
coefficient is not derived here; measured -0.15 to -2.6 on the line and -1.0 to
-1.7 on the Cartesian grid. The bound takes 4: an allowance calibrated on those
measurements, 1.55 times the largest, not a derived bound. The ``rho^2`` term added
with walk-off is likewise an order estimate."""

STEP_CENTRE = 1.5 * OMEGA_1
"""Where the stepped indices change, between the fundamental's and harmonic's bands."""

STEP_WIDTH = 0.05 * OMEGA_1
"""The step's width: the bands lie 9 widths away, where its slope is 1e-8 of its
height per width."""


@dataclasses.dataclass(frozen=True, kw_only=True, eq=False)
class _StepIndex(GlassIndex):
    """A real index ``low + (high - low) (1 + tanh((omega - centre) / width)) / 2``."""

    low: float
    high: float

    # GlassIndex's only hook for a model is this abstract private method (no public
    # one exists); the built-in models override it the same way.
    def _index_and_derivative(self, omega: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        step = np.tanh((np.asarray(omega, dtype=np.float64) - STEP_CENTRE) / STEP_WIDTH)
        index = self.low + 0.5 * (self.high - self.low) * (1.0 + step)
        slope = 0.5 * (self.high - self.low) * (1.0 - step**2) / STEP_WIDTH
        return index.astype(complex), slope.astype(complex)


def _step(low: float, high: float) -> GlassIndex:
    return _StepIndex(
        name="step",
        source=f"step/{low}/{high}",
        wavelength_range=TEST_INDEX_RANGE,
        citation="a stepped test index",
        low=low,
        high=high,
    )


def _tensor() -> np.ndarray:
    """``d31 = d32 = d15 = d24``: ``P_3 = d (E_1^2 + E_2^2)``, Kleinman-symmetric."""
    d = np.zeros((3, 6))
    d[2, 0] = d[2, 1] = d[0, 4] = d[1, 3] = D_ELEMENT
    return d


@dataclasses.dataclass(frozen=True)
class Focused:
    """One run: the geometry, the medium and what the references need.

    ``n_2`` is the harmonic's index at ``q = 0``; ``walk_off`` and ``curvature`` its
    paraxial branch (:class:`~oracles.focused_shg.FocusedPulse`); ``axis`` the optic
    axis's laboratory direction, for the coupling's derivation.
    """

    geometry: Geometry
    xi: float
    mismatch: float
    medium: CrystalMedium
    orientation: CrystalOrientation
    n_2: float
    walk_off: float
    curvature: tuple[float, float]
    steps: int
    coupling: float
    coupling_slope: float = 0.0

    @property
    def length(self) -> float:
        return self.xi * CONFOCAL

    @property
    def sigma(self) -> float:
        return -CONFOCAL * self.mismatch / 2.0

    @property
    def walk_off_parameter(self) -> float:
        """Boyd and Kleinman's ``B = rho sqrt(L k_1) / 2``."""
        return abs(self.walk_off) * math.sqrt(self.length * K_1) / 2.0


def _mismatch(xi: float, sign: int) -> float:
    """``dk`` of ``|dk| L = 3.2`` with the given sign, rad/m."""
    return sign * MISMATCH_LENGTH / (xi * CONFOCAL)


def v_n2(geometry: Geometry, xi: float, sign: int, *, axis: str = "y") -> Focused:
    """V-N2's case: theta = 90 degrees, the optic axis along laboratory `axis`.

    Constant indices ``n_o = 1.5`` and ``n_e = n_o + dk c / (2 omega_1)``. Along
    ``y`` (``psi = pi / 2``: laboratory ``x, y, z`` are principal axes 2, 3, 1) the
    harmonic's curvatures are ``(1, n_e^2 / n_o^2)``; along ``x`` (``psi = 0``) they
    swap. The coupling: the ordinary field ``u_2 / sqrt(n_o)`` and the extraordinary
    ``u_3 / sqrt(n_e)`` give ``|C| = d32 / (n_o sqrt(n_e))``.
    """
    mismatch = _mismatch(xi, sign)
    n_e = N_ORDINARY + mismatch * C / (2.0 * OMEGA_1)
    anisotropy = n_e**2 / N_ORDINARY**2
    curvature = (1.0, anisotropy) if axis == "y" else (anisotropy, 1.0)
    return Focused(
        geometry=geometry,
        xi=xi,
        mismatch=mismatch,
        medium=uniaxial_medium(N_ORDINARY, n_e, _tensor()),
        orientation=CrystalOrientation.from_wave_normal(
            math.pi / 2.0, 0.0, math.pi / 2.0 if axis == "y" else 0.0
        ),
        n_2=n_e,
        walk_off=0.0,
        curvature=curvature,
        steps=32 if xi > 3.0 else 16,
        coupling=D_ELEMENT / (N_ORDINARY * math.sqrt(n_e)),
    )


V_N3_XI = 2.84
"""V-N3's fixed ``xi``, V-N2's optimum case, so that B = 0 is a V-N2 case."""

V_N3_THETA = math.pi / 4.0
"""The optic axis's angle from z on V-N3; ``pi - theta`` reverses the walk-off."""


def v_n3(
    geometry: Geometry,
    walk_off_parameter: float,
    sigma: float,
    sign: int,
    *,
    xi: float = V_N3_XI,
) -> Focused:
    """V-N3's case: ``B > 0`` at `xi` (2.84 by default), walk-off towards ``sign x``.

    The optic axis at 45 degrees (135 for ``-x``) in the ``xz`` plane. Stepped
    indices: ordinary ``1.5`` below the step and ``1.5 + delta`` above, the
    extraordinary principal index ``Delta`` below the ordinary in both bands. For the
    walk-off ``rho = 2 B / sqrt(L k_1)`` and the mismatch ``dk = -2 sigma / b``,
    ``Delta`` is solved so that ``rho(Delta) = rho`` with ``delta`` solved inside it
    so that the harmonic's ``n(theta) = 1.5 + dk c / (2 omega_1)``
    (:func:`~oracles.focused_shg.extraordinary_paraxial`). The coupling:
    ``|C| = d32 n(theta)^1.5 sin(theta) / (n_e2^2 n_o)``, the ordinary field
    ``u_2 / sqrt(n_o)`` and the extraordinary one's component along the axis
    ``n(theta)^1.5 sin(theta) / n_e2^2`` (its ``D`` along laboratory ``x`` with the
    axial flux of a unit amplitude).
    """
    length = xi * CONFOCAL
    rho = 2.0 * walk_off_parameter / math.sqrt(length * K_1)
    mismatch = -2.0 * sigma / CONFOCAL
    target = N_ORDINARY + mismatch * C / (2.0 * OMEGA_1)

    def step_for(birefringence: float) -> float:
        def index(step: float) -> float:
            n_o2 = N_ORDINARY + step
            return extraordinary_paraxial(n_o2, n_o2 - birefringence, V_N3_THETA)[0]

        low = target - N_ORDINARY
        return brentq(
            lambda step: index(step) - target, low, low + birefringence, xtol=1e-16
        )

    def walk(birefringence: float) -> float:
        n_o2 = N_ORDINARY + step_for(birefringence)
        return extraordinary_paraxial(n_o2, n_o2 - birefringence, V_N3_THETA)[1]

    birefringence = brentq(lambda value: walk(value) - rho, 1e-6, 0.2, xtol=1e-16)
    step = step_for(birefringence)
    n_o2 = N_ORDINARY + step
    n_e2 = n_o2 - birefringence
    n_2, walk_off, m_x, m_y = extraordinary_paraxial(n_o2, n_e2, V_N3_THETA)
    k_2 = n_2 * 2.0 * OMEGA_1 / C
    slope = extraordinary_coupling_slope(n_o2, n_e2, V_N3_THETA, k_2)
    medium = uniaxial_medium(
        _step(N_ORDINARY, n_o2), _step(N_ORDINARY - birefringence, n_e2), _tensor()
    )
    theta = V_N3_THETA if sign > 0 else math.pi - V_N3_THETA
    return Focused(
        geometry=geometry,
        xi=xi,
        mismatch=mismatch,
        medium=medium,
        orientation=CrystalOrientation.from_wave_normal(theta, 0.0),
        n_2=n_2,
        walk_off=sign * walk_off,
        curvature=(m_x, m_y),
        steps=16,
        coupling_slope=sign * slope,
        coupling=D_ELEMENT * n_2**1.5 * math.sin(V_N3_THETA) / (n_e2**2 * N_ORDINARY),
    )


@dataclasses.dataclass(frozen=True)
class Reading:
    """A finished run and its readings."""

    focused: Focused
    case: CrystalCase
    launch: np.ndarray
    state: np.ndarray
    removed_share: float
    built: float
    seconds: float
    peak_rss: float


def _space(focused: Focused) -> LineGrid | FreeGrid:
    """The transverse grid: spacing ``w_0 / PER_WAIST``, half-widths as documented."""
    spacing = WAIST / PER_WAIST[focused.geometry]
    face = WAIST * math.sqrt(1.0 + focused.xi**2)
    drift = abs(focused.walk_off) * focused.length / 2.0
    n_x = 2 * math.ceil((REACH * face + drift) / spacing)
    if focused.geometry == "line":
        return LineGrid(n_x * spacing / 2.0, n_x)
    n_y = 2 * math.ceil(REACH * face / spacing)
    return FreeGrid(n_x * spacing / 2.0, n_x, n_y * spacing / 2.0, n_y)


def _thresholds(medium: CrystalMedium, grid: FieldGrid) -> CrystalThresholds:
    samples = 16
    return CrystalThresholds(  # test values: SEP 8 Appendix E sets none yet
        cutoff_fraction=cutoff_fraction_for_angle(
            medium, grid, MAX_ANGLE, n_band_samples=samples
        ),
        separation_margin=1e-3,
        angular_margin=0.05,
        birefringence_tolerance=1e-7,
        n_band_samples=samples,
        anchor_tolerance=1e-3,
        sign_bound=SIGN_BOUND,
        product_margin=0.5,
    )


class _PeakRss:
    """The process's resident set size, sampled every 20 ms in a thread, bytes."""

    def __enter__(self) -> "_PeakRss":
        self._process = psutil.Process()
        self.peak = self._process.memory_info().rss
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()
        return self

    def _sample(self) -> None:
        while not self._stop.wait(0.02):
            self.peak = max(self.peak, self._process.memory_info().rss)

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._thread.join()
        self.peak = max(self.peak, self._process.memory_info().rss)


def run(focused: Focused) -> Reading:
    """Build the case with Simulation.from_crystal and run it to the exit.

    Not cached: a finished case holds its tables and operators, gigabytes on the
    Cartesian grid, and a worker that kept them would add each case to the next.
    """
    with _PeakRss() as memory:
        return _run(focused, memory)


def _run(focused: Focused, memory: _PeakRss) -> Reading:
    length = focused.length
    grid = FieldGrid.from_limits(length, WAVELENGTH, (470e-9, 1150e-9), 0.4e-12)
    space = _space(focused)
    thresholds = _thresholds(focused.medium, grid)
    # The cone (SEP 8 section 4.5) and the gauge (section 6.3): the optic axis clears
    # the cone by the margin, the cone lies inside the gauge's tilt limit, the cutoff
    # fraction is at least n_hi sign_bound, and the admitted angle is many times the
    # beam's divergence lambda / (pi w_0) = 0.011.
    report = cone_report(
        focused.medium, focused.orientation, grid, space, thresholds=thresholds
    )
    assert all(axis[-1] > 0.0 for axis in report.axes)
    assert report.cone <= report.gauge_tilt_limit
    assert thresholds.cutoff_fraction >= report.gauge_cutoff
    assert 10.0 * WAVELENGTH / (math.pi * WAIST) < MAX_ANGLE
    pulse = GaussianPulse(
        wavelength=WAVELENGTH, fwhm=FWHM, energy=ENERGY[focused.geometry]
    )
    displacement = (-focused.walk_off * length / 2.0, 0.0)
    launch = CrystalLaunch.ordinary(
        SpatialPulse(pulse, WAIST, propz=-length / 2.0, displacement=displacement)
    )
    steps = focused.steps
    settings = SimulationSettings(
        backend="numpy_ref",
        # A test value, recorded: the fixed schedule does not consult it.
        controller=PIController(rtol=1e-6, atol=0.0),
        n_save=2,
        schedule=FixedSchedule.uniform(0.0, length, length / steps),
        dz_init=length / steps,
        dz_max=length / steps,
    )
    start = time.perf_counter()
    simulation = Simulation.from_crystal(
        grid,
        space,
        focused.medium,
        focused.orientation,
        launch,
        thresholds=thresholds,
        settings=settings,
        mask_warning=None,  # a test choice: no warning
        launch_budget=LAUNCH_BUDGET,
        absorber=False,
        spatial_absorber=False,
    )
    problem = simulation.translate()
    request = simulation.run_request()
    built = time.perf_counter() - start
    tables = crystal_tables_of(problem.route)
    assert tables is not None and simulation.crystal is not None
    backend = NumpyRefBackend(problem, request, grid=grid)
    backend.bind_crystal_statistics(mask_warning=None)
    start = time.perf_counter()
    state = final_field(backend, problem, request)
    seconds = time.perf_counter() - start
    state.setflags(write=False)
    case = CrystalCase(
        Translation(problem, request), grid, space, focused.medium, tables
    )
    return Reading(
        focused,
        case,
        problem.initial.field0,
        state,
        simulation.crystal.launch_state.removed_share,
        built,
        seconds,
        memory.peak,
    )


FUNDAMENTAL = (0.5 * OMEGA_1, 1.5 * OMEGA_1)
HARMONIC = (1.5 * OMEGA_1, 2.5 * OMEGA_1)


def _energy(reading: Reading, state: np.ndarray, branch: int, limits) -> float:
    """``(eps0 c / 2) sum w_c w_b |a|^2`` of one branch in a band: J/m or J."""
    grid = reading.case.grid
    weights = np.asarray(reading.case.tables.column_weight)[:, None] * energy_weights(
        grid.n_omega, grid.dt, kind="field"
    )
    selected = band(grid, *limits)
    values = weights[:, selected] * np.abs(state[:, branch, selected]) ** 2
    return 0.5 * EPS0 * C * math.fsum(values.ravel())


def _branches(reading: Reading) -> tuple[int, int]:
    """The ordinary branch (the launch's) and the harmonic's, the other."""
    launched = [_energy(reading, reading.launch, j, FUNDAMENTAL) for j in (0, 1)]
    ordinary = int(np.argmax(launched))
    assert launched[1 - ordinary] == 0.0
    return ordinary, 1 - ordinary


def _coupling(reading: Reading) -> float:
    """``C`` from the tables at ``q = 0``, its magnitude checked against the derived.

    The tables' branch vectors are eigenvectors of the Berreman matrix, conditioned
    by ``n / |n_o - n_2|`` (here up to 1e5 for the weakest birefringence): the
    magnitudes agree to ``gamma(64)`` times that (V-N1's bound). The sign is the
    gauge's.
    """
    ordinary, harmonic = _branches(reading)
    grid, tables = reading.case.grid, reading.case.tables
    omega = np.asarray(grid.omega)

    def vector(branch: int, frequency: float) -> np.ndarray:
        return tables.field_map[0, :, branch, int(np.argmin(np.abs(omega - frequency)))]

    tabulated = branch_coupling(
        tables.d_lab,
        e_3=vector(harmonic, 2.0 * OMEGA_1),
        e_1=vector(ordinary, OMEGA_1),
        e_2=vector(ordinary, OMEGA_1),
    )
    focused = reading.focused
    gap = abs(N_ORDINARY - focused.n_2)
    bound = gamma(64) * max(1.0, 2.0 / gap)
    assert abs(tabulated) == pytest.approx(focused.coupling, rel=bound, abs=0.0)
    return math.copysign(focused.coupling, tabulated)


def _prefactor(geometry: Geometry, coupling: float) -> float:
    """``K`` of ``U_2 = K int P_1^2 dt <|J|^2>`` (Appendix A.1, equal-flux form)."""
    area = math.pi * WAIST**2 if geometry == "cartesian" else math.sqrt(math.pi) * WAIST
    return 2.0 * OMEGA_1**2 * coupling**2 / (area * EPS0 * C**3)


def _pulse(
    focused: Focused,
    *,
    fwhm: float = FWHM,
    isotropic: bool = False,
    slope: bool = True,
) -> FocusedPulse:
    return FocusedPulse(
        focused.geometry,
        OMEGA_1,
        N_ORDINARY,
        focused.n_2,
        WAIST,
        focused.length,
        focused.length / 2.0,
        fwhm,
        focused.walk_off,
        (1.0, 1.0) if isotropic else focused.curvature,
        focused.coupling_slope if slope else 0.0,
    )


@dataclasses.dataclass(frozen=True)
class Energies:
    """The harmonic's energy against its references, and the tolerance's terms."""

    measured: float
    pulsed: float  # K int P^2 <|J|^2> of the pulsed, anisotropic overlap
    appendix: float  # K int P^2 b L h(sigma, B, xi), Appendix A
    terms: dict[str, float]  # bounds, each non-negative
    signed: dict[str, float]  # the computed ratios between the references, minus 1

    @property
    def near(self) -> float:
        """The bound on the residual against the pulsed overlap: what it leaves out."""
        terms = self.terms
        return (
            terms["paraxial"] + terms["walk-off"] + terms["launch"] + terms["depletion"]
        )

    @property
    def tolerance(self) -> float:
        """The bound on the residual against Appendix A less the signed terms.

        ``measured / appendix = (1 + refined) prod (1 + t_i)``: the residual less
        ``sum t_i`` is bounded by ``near prod (1 + t_i)`` and the chain's own
        second order, ``|prod (1 + t_i) - 1 - sum t_i|``.
        """
        chain = math.prod(1.0 + value for value in self.signed.values())
        second = abs(chain - 1.0 - sum(self.signed.values()))
        return self.near * chain + second

    @property
    def refined(self) -> float:
        """The residual against the pulsed, anisotropic overlap."""
        return self.measured / self.pulsed - 1.0

    @property
    def residual(self) -> float:
        """The residual against Appendix A's reference."""
        return self.measured / self.appendix - 1.0


def energies(reading: Reading) -> Energies:
    """Read the harmonic's energy and build both references and the terms."""
    focused = reading.focused
    ordinary, harmonic = _branches(reading)
    launched = _energy(reading, reading.launch, ordinary, FUNDAMENTAL)
    measured = _energy(reading, reading.state, harmonic, HARMONIC)
    # int P_1^2 dt of a Gaussian power exp(-a t^2) of energy U_1: U_1^2 sqrt(a / 2 pi).
    squared = launched**2 * math.sqrt(CURVATURE / (2.0 * math.pi))
    scale = _prefactor(focused.geometry, _coupling(reading)) * squared
    pulsed = pulsed_overlap(_pulse(focused))
    steady = pulsed_overlap(_pulse(focused, fwhm=math.inf))
    fixed = pulsed_overlap(_pulse(focused, fwhm=math.inf, slope=False))
    isotropic = pulsed_overlap(
        _pulse(focused, fwhm=math.inf, isotropic=True, slope=False)
    )
    arguments = (focused.walk_off_parameter, focused.xi)
    h = boyd_kleinman_h(focused.sigma, *arguments, geometry=focused.geometry)
    appendix = CONFOCAL * focused.length * h
    # Depletion. The harmonic is A_2 = i kappa int G A_1^2 dz; the fundamental loses
    # dA_1 = i kappa int G' A_2 conj(A_1) dz, so A_1^2 changes by a relative 2 dA_1 /
    # A_1, of the order of the conversion at the field's peak eta_p reached by the
    # unsuppressed integral, eta_p R with R = max(1, h(-sigma) / h(sigma)) (the
    # suppressed sign's harmonic is small, but the fundamental's loss is set by the
    # generated wave along the crystal, of the favoured sign's size). The harmonic's
    # energy then changes by twice that again: 4 eta_p R. The peak's conversion is
    # the energy's times sqrt(2) in time (P^2 against P) and times 2 (Cartesian) or
    # sqrt(2) (line) across. Measured coefficient (line, xi = 2.84, dk > 0, energies
    # 1e-12 to 1e-14 J/m): about 0.4 of this bound at 30 and 60 um.
    peak = math.sqrt(2.0) * (2.0 if focused.geometry == "cartesian" else math.sqrt(2.0))
    other = boyd_kleinman_h(-focused.sigma, *arguments, geometry=focused.geometry)
    asymmetry = max(1.0, other / h)
    terms = {
        "paraxial": PARAXIAL,
        "walk-off": focused.walk_off**2,
        "launch": 4.0 * reading.removed_share,
        "depletion": 4.0 * peak * asymmetry * measured / launched,
    }
    signed = {
        "bandwidth": pulsed / steady - 1.0,
        "coupling direction": steady / fixed - 1.0,
        "anisotropy": fixed / isotropic - 1.0,
        "mismatch": isotropic / appendix - 1.0,
    }
    return Energies(measured, scale * pulsed, scale * appendix, terms, signed)


def _assert_energy(energies: Energies) -> None:
    # Against the pulsed overlap: only what it leaves out. Against Appendix A: the
    # signed residual less the computed signed terms, so a term of the wrong sign
    # (a reversed walk-off or coupling slope) is not absorbed by its magnitude.
    assert abs(energies.refined) <= energies.near
    expected = sum(energies.signed.values())
    assert abs(energies.residual - expected) <= energies.tolerance


def _record(record_property, name: str, reading: Reading, energies: Energies) -> None:
    record_property(f"{name} built s", reading.built)
    record_property(f"{name} run s", reading.seconds)
    record_property(f"{name} columns", reading.case.space.n_columns)
    record_property(f"{name} residual against Appendix A", energies.residual)
    record_property(f"{name} peak RSS GB", reading.peak_rss / 1e9)
    record_property(f"{name} residual against the pulsed overlap", energies.refined)
    record_property(f"{name} its bound", energies.near)
    record_property(
        f"{name} residual less signed terms",
        energies.residual - sum(energies.signed.values()),
    )
    record_property(f"{name} its tolerance", energies.tolerance)
    for term, value in {**energies.terms, **energies.signed}.items():
        record_property(f"{name} term {term}", value)


def _free(reading: Reading) -> FreeGrid:
    """The run's transverse grid, a line or a Cartesian grid."""
    space = reading.case.space
    assert isinstance(space, FreeGrid)
    return space


def _on_axis(reading: Reading) -> complex:
    """``A_2 / (i kappa A_1^2)`` at the exit, on the axis, at the pulse's peak, m.

    The optics-convention analytic signals of the two branches at the node
    ``x = 0`` (and ``y = 0``) and ``t = 0``
    (:func:`~backends.crystal_runs.branch_signal`), ``kappa = omega_1 C / c`` with
    the tables' ``C``.
    """
    case = reading.case
    ordinary, harmonic = _branches(reading)
    space = _free(reading)
    x = np.asarray(space.x)
    y = np.asarray(space.y) if isinstance(space, FreeGrid) else np.zeros(1)
    node = int(np.argmin(np.add.outer(y**2, x**2).ravel()))
    assert x[node % x.size] == 0.0 and y[node // x.size] == 0.0
    peak = case.grid.n_to // 2
    second = branch_signal(
        reading.state, case, branch=harmonic, band=band(case.grid, *HARMONIC)
    )[node, peak]
    first = branch_signal(
        reading.state, case, branch=ordinary, band=band(case.grid, *FUNDAMENTAL)
    )[node, peak]
    kappa = OMEGA_1 * _coupling(reading) / C
    return complex(second / (1j * kappa * first**2))


# --- V-N2: focused SHG ------------------------------------------------------------

V_N2_CASES = [
    ("line", 0.1),
    ("line", 1.0),
    ("line", 2.84),
    ("line", 6.0),
    ("cartesian", 0.1),
    ("cartesian", 1.0),
    ("cartesian", 2.84),
]
"""``(geometry, xi)``: the plane-wave limit, through the optimum, to a deep focus. The
Cartesian grid stops at 2.84: ``xi = 6`` needs 18 000 columns there."""


@pytest.mark.parametrize(("geometry", "xi"), V_N2_CASES)
def test_focused_shg_against_the_focusing_integral(geometry, xi, record_property):
    # V-N2 (SEP 8 section 7, note 1; Appendix A.1): the harmonic's energy against
    # K int P_1^2 |J|^2 and its on-axis amplitude against exp(i dk L / 2)
    # (1 + i xi)^p J, both signs of dk at |dk| L = 3.2. The asymmetry between the two
    # signs (dk < 0 favoured) fixes the sign of diffraction against the mismatch;
    # the on-axis phase is the harmonic's Gouy phase against the fundamental's.
    power = 1.0 if geometry == "cartesian" else 0.5
    results = {}
    for sign in (-1, 1):
        focused = v_n2(geometry, xi, sign)
        reading = run(focused)
        found = energies(reading)
        _record(record_property, f"dk sign {sign}", reading, found)
        _assert_energy(found)
        results[sign] = found
        # The on-axis amplitude: against the pulsed reference, the paraxial term and
        # the fundamental's on-axis amplitude outside the product box (an erfc per
        # axis, twice in A_1^2 and at most twice in A_2); against Appendix A's, also
        # the pulse's own conversion of it and the mismatch and anisotropy terms.
        measured = _on_axis(reading)
        pulsed = pulsed_on_axis(_pulse(focused))
        steady = pulsed_on_axis(_pulse(focused, fwhm=math.inf))
        isotropic = pulsed_on_axis(_pulse(focused, fwhm=math.inf, isotropic=True))
        length = focused.length
        appendix = (
            np.exp(0.5j * focused.mismatch * length)
            * (1.0 + 1j * xi) ** power
            * length
            * focused_j(xi, focused.sigma, geometry=geometry)
        )
        nodes = np.asarray(_free(reading).x)
        box = 0.5 * math.pi / float(nodes[1] - nodes[0])
        axes = 2 if geometry == "cartesian" else 1
        outside = 4.0 * axes * float(erfc(box * WAIST / 2.0))
        near = PARAXIAL + outside + found.terms["depletion"]
        # Signed, as for the energy: the complex ratios between the references.
        chain = [
            pulsed / steady - 1.0,
            steady / isotropic - 1.0,
            isotropic / appendix - 1.0,
        ]
        product = (1.0 + chain[0]) * (1.0 + chain[1]) * (1.0 + chain[2])
        far = near * abs(product) + abs(product - 1.0 - sum(chain))
        less = measured / appendix - 1.0 - sum(chain)
        record_property(f"dk sign {sign} on-axis pulsed", abs(measured / pulsed - 1))
        record_property(f"dk sign {sign} on-axis bound", near)
        record_property(f"dk sign {sign} on-axis less signed terms", abs(less))
        record_property(f"dk sign {sign} on-axis tolerance", far)
        assert abs(measured / pulsed - 1.0) <= near
        assert abs(less) <= far
    # The asymmetry is resolved: the references' ratio departs from 1 by more than
    # both tolerances, so a reversed sign of diffraction fails the assertions above.
    ratio = results[-1].appendix / results[1].appendix
    tolerance = sum(found.tolerance for found in results.values())
    assert abs(ratio - 1.0) > 10.0 * tolerance
    record_property("asymmetry of the references", ratio)


# --- V-N3: focused SHG with walk-off ----------------------------------------------


def test_focused_shg_at_no_walk_off_is_v_n2_turned(record_property):
    # V-N3 at B = 0 equals V-N2 (SEP 8 section 7, note 2): with the optic axis along
    # laboratory x instead of y, the Cartesian run on its square grid is V-N2's case
    # with x and y exchanged. An identity of the grid's symmetry, independent of its
    # size: run at xi = 1 (1024 columns). Their harmonic energies agree to rounding,
    # held to the a-priori bound of 16 steps of 6 stages, each a time transform
    # (2048 points) and a transverse one, fft_bound each: 2.3e-10 (a rounding bound,
    # not an estimate; the measured difference is recorded as the test's
    # "turned against V-N2" property).
    from bounds import fft_bound  # noqa: PLC0415

    readings = [run(v_n2("cartesian", 1.0, -1, axis=axis)) for axis in "yx"]
    found = [energies(reading) for reading in readings]
    for axis, reading, each in zip("yx", readings, found, strict=True):
        _record(record_property, f"axis {axis}", reading, each)
    _assert_energy(found[1])
    space = _free(readings[0])
    assert space.n_x == space.n_y
    each = fft_bound(readings[0].case.grid.n_to) + fft_bound(space.n_columns)
    bound = 6 * 16 * each
    difference = abs(found[1].measured / found[0].measured - 1.0)
    record_property("turned against V-N2", difference)
    assert difference <= bound


V_N3_LINE = [
    (b, sigma, sign)
    for b in (1.0, 2.0, 4.0)
    for sigma in (0.57, -0.57)
    for sign in (1, -1)
]
"""``(B, sigma, walk-off sign)`` on the line: both signs of sigma and of rho."""


@pytest.mark.parametrize(("b", "sigma", "sign"), V_N3_LINE)
def test_focused_shg_with_walk_off_on_the_line(b, sigma, sign, record_property):
    # V-N3 (SEP 8 section 7, note 2; Appendix A.3): the harmonic's energy against
    # K int P_1^2 b L h(sigma, B, xi) on the line with its axis in the walk-off plane,
    # B = 1, 2, 4 at xi = 2.84. The tolerance's terms add rho^2, the anisotropy of
    # the extraordinary harmonic's diffraction (of the order of the birefringence)
    # and the coupling's direction (module docstring), which dominates: measured
    # against h, -1.4e-3 to +4.1e-3, each within its tolerance by 4 to 50 %; against
    # the pulsed overlap with the coupling's slope, 2.3e-6 to 3.9e-6.
    focused = v_n3("line", b, sigma, sign)
    reading = run(focused)
    found = energies(reading)
    _record(record_property, "walk-off", reading, found)
    _assert_energy(found)
    # The walk-off is resolved: h at this B departs from h at B = 0 by more than ten
    # times the tolerance.
    still = boyd_kleinman_h(focused.sigma, 0.0, V_N3_XI, geometry="line")
    moving = boyd_kleinman_h(focused.sigma, b, V_N3_XI, geometry="line")
    assert abs(moving / still - 1.0) > 10.0 * found.tolerance


def test_focused_shg_with_walk_off_reverses_with_its_sign(record_property):
    # V-N3: the energy is even in rho (Appendix A.3, the weight exp(-4 s^2) is even):
    # the runs at 45 and 135 degrees are mirror images in x, on a grid whose
    # transverse wavenumbers are symmetric but whose nodes are not (one more on the
    # negative side), so they agree to rounding of the transforms, held to the
    # a-priori bound of 16 steps of 6 stages as above: 1.8e-10. Measured 1.7e-12
    # (at 32 steps, when written).
    from bounds import fft_bound  # noqa: PLC0415

    readings = [run(v_n3("line", 2.0, 0.57, sign)) for sign in (1, -1)]
    found = [energies(reading) for reading in readings]
    difference = abs(found[1].measured / found[0].measured - 1.0)
    record_property("mirror difference", difference)
    grid = readings[0].case.grid
    each = fft_bound(grid.n_to) + fft_bound(readings[0].case.space.n_columns)
    bound = 6 * 16 * each
    assert difference <= bound


@pytest.mark.parametrize(("geometry", "b"), [("line", 0.0), ("cartesian", 2.0)])
def test_focused_shg_with_walk_off_against_h(geometry, b, record_property):
    # V-N3: the line at B = 0 with its axis along the optic axis (the harmonic's
    # curvature n_e^2 / n_o^2 along x, the V-N2 case turned into the walk-off plane),
    # and the Cartesian grid at B = 2, sigma = 0.57, against b L h. The Cartesian
    # case runs at xi = 1 (1536 columns, about 4 GB less than at 2.84): the line
    # holds the fixed-xi series; this holds the Cartesian kernel's walk-off.
    focused = (
        v_n2("line", V_N3_XI, -1, axis="x")
        if b == 0.0
        else v_n3(geometry, b, 0.57, 1, xi=1.0)
    )
    reading = run(focused)
    found = energies(reading)
    _record(record_property, f"B {b}", reading, found)
    _assert_energy(found)


def test_focused_shg_large_walk_off_form(record_property):
    # V-N3, the large-B form (SEP 8 section 7, note 2; Appendix A.3): at B = 4,
    # sigma = 0 the line's energy against K int P_1^2 b L sqrt(pi) asinh(xi) /
    # (2 B sqrt(xi)). At B = 4 the form is not yet h: its remainder,
    # -|f(xi)|^2 / (4 B^2) + c_3 / B^3 + O(B^-4) (re-derived and held at B = 20, 40
    # for both geometries in the oracle's tests), is by quadrature -2.95 % of the
    # form at xi = 2.84. The run's departure from the form is held to that remainder
    # within the run's own tolerance against h. The Cartesian form is held in the
    # oracle's tests alone: the Cartesian run at B = 2 already holds a Cartesian run
    # against h, and a Cartesian run at B = 4 needs 8300 columns (about 10 GB).
    geometry = "line"
    b = 4.0
    focused = v_n3(geometry, b, 0.0, 1)
    reading = run(focused)
    found = energies(reading)
    _record(record_property, "large B", reading, found)
    _assert_energy(found)
    form = math.sqrt(math.pi) * math.asinh(V_N3_XI) / (2.0 * b * math.sqrt(V_N3_XI))
    h = boyd_kleinman_h(0.0, b, V_N3_XI, geometry=geometry)
    remainder = h / form - 1.0  # signed: h below the form
    measured = found.measured / (found.appendix / h * form) - 1.0
    record_property("residual against the large-B form", measured)
    record_property("large-B form remainder", remainder)
    # The remainder is resolved; the run's departure from the form is h's, less the
    # signed terms between the run and h, within the run's tolerance.
    assert remainder < -10.0 * found.tolerance
    expected = (1.0 + remainder) * (1.0 + sum(found.signed.values())) - 1.0
    assert abs(measured - expected) <= h / form * found.tolerance
