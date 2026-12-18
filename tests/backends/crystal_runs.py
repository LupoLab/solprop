# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Crystal runs beyond the shared builder's defaults, and plain-NumPy readers of them.

:func:`crystal_case` assembles a crystal problem (SEP 8) from an explicit medium,
orientation, transverse grid and launch on a fixed uniform schedule, with the test
thresholds of ``backends/crystal_cases.py``; :func:`run_final` runs it on the
reference backend. The readers reconstruct fields with NumPy alone, independently of
the backend's pass:

- :func:`with_stats` asks a translated problem's run for statistics at its planes;
- :func:`quasi_cw_launch` builds the branch amplitudes of a Gaussian pulse,
  :func:`both_branch_pulses` one on each branch and :func:`sum_launches` several
  together; :func:`periodic_pulse` is a pulse's coarse spectrum at a delay, and
  :func:`delayed_pulse` its launch on the plane wave's ordinary branch;
- :func:`d22_medium` is the ``d22`` crystal and :func:`extraordinary_index` the
  extraordinary index of a uniaxial one;
- :func:`band` selects the bins of a frequency band;
- :func:`branch_signal` returns one branch's optics-convention analytic signal at each
  node, and :func:`coarse_analytic` the kernel-convention analytic signal of spectra on
  the coarse samples;
- :func:`peak_amplitude` and :func:`peak_ratio` read that signal at the pulse peak;
- :func:`optics_signal` is the analytic signal of a stored (optics-convention)
  spectrum, and :func:`optics_spectrum` its inverse;
- :func:`centroid` and :func:`second_moment` are a branch's energy-weighted moments
  over the transverse nodes;
- :func:`energy` is the equal-flux energy of SEP 8 section 4.4.

Every array is in the kernel's convention: raw forward transforms (temporal ``rfft``,
transverse ``fft2`` over ``(y, x)`` with x fastest), the stored spectrum's phase origin
at the first time sample.

Two helpers share a name with another meaning: ``crystal_cases.crystal_case(kind)``
returns the shared builder's configuration of a kind (a ``crystal_cases.CrystalCase``:
grid, medium, orientation, thresholds, waist, launch energy), while this module's
:func:`crystal_case` assembles a problem from what it is given and returns this
module's :class:`CrystalCase`, which holds the assembled translation. A test that
needs both imports one under another name.
"""

import dataclasses
import functools
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import scipy.signal
from scipy.integrate import quad
from scipy.optimize import brentq

from backends.crystal_cases import TEST_THRESHOLDS
from builders import one_pole_index, uniaxial_medium
from sessions.executors import IDENTITY
from sessions.runs import final_field
from solprop.backends.export import ExportRecipe
from solprop.backends.numpy_ref.backend import NumpyRefBackend
from solprop.boundaries import Absorber
from solprop.constants import EPS0, C
from solprop.crystal import (
    CrystalFrame,
    CrystalMedium,
    CrystalOrientation,
    CrystalThresholds,
    ForwardBranches,
    forward_branches,
)
from solprop.fourier import energy_weights
from solprop.grid import FieldGrid, FreeGrid, PlaneWaveGrid
from solprop.physdata.glasses import GlassIndex
from solprop.spatial_absorber import SpatialAbsorber
from solprop.stats import StatsSpec
from solprop.stepper import FixedSchedule, PIController
from solprop.stepper.low_storage import LowStorageRungeKutta
from solprop.stepper.multistep import Multistep
from solprop.stepper.settings import PropagatorMode
from solprop.translate import crystal
from solprop.translate.crystal_assembly import assemble_crystal
from solprop.translate.crystal_tables import CrystalTables
from solprop.translate.masks import DEFAULT_ABSORBER_SCHEME, AbsorberScheme
from solprop.translate.problem import Initial, Translation, validate_run
from solprop.translate.routes import crystal_tables_of
from solprop.translate.run_request import describe_run

__all__ = [
    "FUNDAMENTAL_BAND",
    "HARMONIC_BAND",
    "MIXED_FIELD",
    "MIXED_FWHM",
    "MIXED_OMEGA",
    "MIXED_ORDINARY",
    "CrystalCase",
    "LaunchSpec",
    "band",
    "both_branch_pulses",
    "branch_signal",
    "branch_vector",
    "centroid",
    "coarse_analytic",
    "crystal_case",
    "d22_medium",
    "delayed_generation",
    "delayed_pulse",
    "energy",
    "extraordinary_index",
    "mixed_branches",
    "mixed_group_delay",
    "mixed_length",
    "mixed_matching_angle",
    "mixed_medium",
    "mixed_mismatch_o",
    "nonlinear_grid",
    "optics_signal",
    "optics_spectrum",
    "peak_amplitude",
    "peak_ratio",
    "periodic_pulse",
    "quasi_cw_launch",
    "run_final",
    "second_moment",
    "sum_launches",
    "with_method",
    "with_stats",
]

LaunchSpec = Callable[
    [np.ndarray, np.ndarray, FieldGrid, PlaneWaveGrid | FreeGrid], np.ndarray
]
"""``(admitted, box, grid, space) -> launch``: the branch amplitudes, shape
``(n_modes, 2, n_omega)``, built from the sample mask ``(n_modes, n_omega)`` and the
product box ``(n_modes,)`` the tables will hold."""


@dataclass(frozen=True)
class CrystalCase:
    """An assembled crystal problem and what a reader needs to interpret its state."""

    translation: Translation
    grid: FieldGrid
    space: PlaneWaveGrid | FreeGrid
    medium: CrystalMedium
    tables: CrystalTables


def nonlinear_grid(length: float, trange: float = 1e-12) -> FieldGrid:
    """The nonlinear tests' time grid: an active band from 409 nm about 1030 nm.

    The band's long edge is the first bin above half the lowest requested frequency:
    5908 nm at the default ``trange`` of 1 ps, 5953 nm at 2 ps. The second harmonic
    of 1030 nm (515 nm) is inside the active band, the third (343 nm) outside, and
    the fine Nyquist frequency reaches twice the band's top.
    """
    return FieldGrid.from_limits(length, 1030e-9, (450e-9, 3000e-9), trange)


def crystal_case(
    space: PlaneWaveGrid | FreeGrid,
    medium: CrystalMedium,
    orientation: CrystalOrientation,
    launch_spec: LaunchSpec,
    *,
    frame: CrystalFrame,
    length: float,
    steps: int,
    grid: FieldGrid | None = None,
    integrator: Multistep | LowStorageRungeKutta | None = None,
    propagator_mode: PropagatorMode = "auto",
    absorber: Absorber | None = None,
    absorber_scheme: AbsorberScheme = DEFAULT_ABSORBER_SCHEME,
    spatial_absorber: SpatialAbsorber | None = None,
    save_planes: Sequence[float] | None = None,
    thresholds: CrystalThresholds = TEST_THRESHOLDS,
) -> CrystalCase:
    """Assemble a crystal problem on `steps` uniform steps over `length`.

    The launch is built from the mask and box of the branch tables the problem holds.
    Without a spatial absorber or a split-step temporal one, nothing the assembly
    derives depends on the launch, so the tables are built once: the problem is
    assembled with no light, its launch replaced, and the pair validated again
    (:func:`~solprop.translate.problem.validate_run` refuses a launch off the mask or
    outside the box). Otherwise the transverse design and the split crossing read the
    launch, and the tables are built first for it, as
    ``crystal_cases.crystal_launch`` does, and again by the assembly. The thresholds
    are the shared test values unless given.
    """
    grid = nonlinear_grid(length) if grid is None else grid
    reads_launch = spatial_absorber is not None or (
        absorber is not None and absorber_scheme == "split_step"
    )
    shape = (space.n_columns, 2, grid.n_omega)
    if reads_launch:
        branch = crystal.branch_tiles(
            medium, orientation, grid, space, frame=frame, thresholds=thresholds
        )
        box = crystal.product_box(space, thresholds.product_margin)
        launch = launch_spec(branch.admitted, box, grid, space)
    else:
        launch = np.zeros(shape, dtype=complex)
    translation = assemble_crystal(
        grid,
        space,
        medium,
        orientation,
        launch,
        frame=frame,
        thresholds=thresholds,  # test values: SEP 8 Appendix E sets none yet
        controller=PIController(rtol=1e-8, atol=1e-14),
        save_planes=[length] if save_planes is None else list(save_planes),
        dz_max=length,
        dz_init=length / steps,
        schedule=FixedSchedule.uniform(0.0, length, length / steps),
        integrator=integrator,
        propagator_mode=propagator_mode,
        absorber=absorber,
        absorber_scheme=absorber_scheme,
        spatial_absorber=spatial_absorber,
    )
    tables = crystal_tables_of(translation.problem.route)
    assert tables is not None
    if not reads_launch:
        problem, request = translation
        launch = launch_spec(tables.admitted, tables.product_box, grid, space)
        problem = dataclasses.replace(problem, initial=Initial(launch, None, "none"))
        validate_run(problem, request)
        translation = Translation(problem, request)
    return CrystalCase(translation, grid, space, medium, tables)


def with_method(
    case: CrystalCase,
    *,
    integrator: Multistep | LowStorageRungeKutta | None = None,
    propagator_mode: PropagatorMode = "auto",
) -> CrystalCase:
    """Return the case with another integrator and propagator mode, validated.

    The problem and its tables are kept: only the request's method changes.
    """
    problem, request = case.translation
    settings = request.stepper
    interval_cap = (
        integrator.interval_cap
        if isinstance(integrator, Multistep)
        else settings.interval_cap
    )
    settings = dataclasses.replace(
        settings,
        integrator=integrator,
        propagator_mode=propagator_mode,
        interval_cap=interval_cap,
    )
    request = describe_run(settings, stats=request.observation.stats)
    validate_run(problem, request)
    return dataclasses.replace(case, translation=Translation(problem, request))


def quasi_cw_launch(
    *,
    branch: int,
    wavelength: float,
    fwhm: float,
    peak_field: float,
    waist: float | None = None,
    phase: float = 0.0,
) -> LaunchSpec:
    """Return the launch spec of a Gaussian pulse on one branch.

    The real equal-flux field ``e(t) = peak exp(-2 ln2 t^2 / fwhm^2) cos(omega t -
    phase)``, centred at ``t = 0``, so that its optics-convention analytic signal at
    ``t = 0`` is ``peak exp(i phase)``; ``fwhm`` is the intensity FWHM, s, and
    ``peak_field`` the equal-flux peak amplitude, V/m. With a `waist` (m), the field
    at the nodes is ``exp(-r^2 / waist^2)`` times that (a 1/e field radius); without
    one, it is uniform. Zero off the mask and outside the box.
    """
    omega = 2.0 * math.pi * C / wavelength

    def spec(
        admitted: np.ndarray,
        box: np.ndarray,
        grid: FieldGrid,
        space: PlaneWaveGrid | FreeGrid,
    ) -> np.ndarray:
        t = np.asarray(grid.t_fine)
        envelope = np.exp(-2.0 * math.log(2.0) * t**2 / fwhm**2)
        field = peak_field * envelope * np.cos(omega * t - phase)
        # The fine grid's raw transform, cropped and divided by the pad scale: the
        # coarse spectrum whose zero-padded inverse times the pad scale is `field`.
        spectral = np.fft.rfft(field)[grid.crop_index] / grid.pad_scale
        if isinstance(space, PlaneWaveGrid):
            transverse = np.ones(1, dtype=complex)
        else:
            x, y = np.asarray(space.x), np.asarray(space.y)
            squared = np.add.outer(y**2, x**2)
            nodes = (
                np.exp(-squared / waist**2)
                if waist is not None
                else np.ones_like(squared)
            )
            transverse = np.fft.fft2(nodes).ravel()
        values = transverse[:, None] * spectral[None, :]
        values = np.where(admitted & box[:, None], values, 0.0)
        launch = np.zeros((values.shape[0], 2, values.shape[1]), dtype=complex)
        launch[:, branch] = values
        return launch

    return spec


def periodic_pulse(
    grid: FieldGrid,
    *,
    centre: float,
    fwhm: float,
    wavelength: float = 1030e-9,
    peak_field: float = 1e7,
) -> np.ndarray:
    """Return the coarse spectrum of a pulse centred at `centre`, periodic in time.

    The real field ``peak exp(-2 ln2 (t - centre)^2 / fwhm^2) cos(omega (t -
    centre))`` on the coarse samples, with its images one window either side so that
    a pulse near an edge wraps, and its raw ``rfft``; `fwhm` is the intensity FWHM,
    s, and `peak_field` the peak, V/m.
    """
    t = np.asarray(grid.t)
    period = grid.n_t * grid.dt
    omega = 2.0 * math.pi * C / wavelength
    field = np.zeros_like(t)
    for image in (-1, 0, 1):
        delay = t - centre - image * period
        envelope = np.exp(-2.0 * math.log(2.0) * delay**2 / fwhm**2)
        field += peak_field * envelope * np.cos(omega * delay)
    return np.fft.rfft(field)


def delayed_pulse(*, centre: float, fwhm: float) -> LaunchSpec:
    """Return the launch spec of :func:`periodic_pulse` on the ordinary branch.

    On the plane wave's one column, branch 0, 1030 nm and 1e7 V/m; zero off the mask
    and outside the box.
    """

    def spec(
        admitted: np.ndarray,
        box: np.ndarray,
        grid: FieldGrid,
        space: PlaneWaveGrid | FreeGrid,
    ) -> np.ndarray:
        assert isinstance(space, PlaneWaveGrid)
        spectrum = periodic_pulse(grid, centre=centre, fwhm=fwhm)
        launch = np.zeros((1, 2, grid.n_omega), dtype=complex)
        launch[:, 0] = np.where(admitted & box[:, None], spectrum, 0.0)
        return launch

    return spec


def with_stats(translation: Translation, names: tuple[str, ...]) -> Translation:
    """Return the problem with a request that asks for `names` at its planes."""
    problem, request = translation
    request = describe_run(request.stepper, stats=StatsSpec(names=names))
    validate_run(problem, request)
    return Translation(problem, request)


def coarse_analytic(spectra: np.ndarray, n_t: int) -> np.ndarray:
    """The analytic signal of kernel spectra ``(..., n_omega)`` on `n_t` samples.

    The positive bins doubled, the zero and Nyquist bins kept once (`n_t` is even),
    inverted with ``numpy.fft.ifft``: its real part is ``irfft(spectra, n_t)`` where
    the zero and Nyquist bins are real.
    """
    factor = np.full(spectra.shape[-1], 2.0)
    factor[[0, -1]] = 1.0
    return np.fft.ifft(spectra * factor, n=n_t, axis=-1)


def sum_launches(*specs: LaunchSpec) -> LaunchSpec:
    """Return the launch spec of several launches together."""

    def spec(
        admitted: np.ndarray,
        box: np.ndarray,
        grid: FieldGrid,
        space: PlaneWaveGrid | FreeGrid,
    ) -> np.ndarray:
        return np.sum([each(admitted, box, grid, space) for each in specs], axis=0)

    return spec


def both_branch_pulses(*, fwhm: float, wavelength: float = 1030e-9) -> LaunchSpec:
    """Return a pulse on each branch, 75 um waist, 1e7 V/m peak, zero phase.

    The two are built alike (:func:`quasi_cw_launch`): `fwhm` is the intensity FWHM,
    s, and `wavelength` the carrier's, m.
    """
    ordinary, extraordinary = (
        quasi_cw_launch(
            branch=branch,
            wavelength=wavelength,
            fwhm=fwhm,
            peak_field=1e7,
            waist=75e-6,
        )
        for branch in (0, 1)
    )

    def spec(
        admitted: np.ndarray,
        box: np.ndarray,
        grid: FieldGrid,
        space: PlaneWaveGrid | FreeGrid,
    ) -> np.ndarray:
        return ordinary(admitted, box, grid, space) + extraordinary(
            admitted, box, grid, space
        )

    return spec


def d22_medium(
    n_o: float | GlassIndex = 1.66, n_e: float = 1.55, *, d22: float = 2e-12
) -> CrystalMedium:
    """A uniaxial crystal with ``d22`` alone (m/V; 2 pm/V is a test value).

    ``d22`` drives ``P_y`` from ``E_y^2`` only. The ordinary field is ``y`` and the
    extraordinary field has no ``y`` component at ``q = 0`` with the optic axis in the
    xz plane, so on the plane wave the only product is ``o + o -> o``.
    """
    d = np.zeros((3, 6))
    d[1, 1] = d22
    return uniaxial_medium(n_o, n_e, d)


def extraordinary_index(n_o: float, n_e: float, theta: float) -> float:
    """The extraordinary index of a wave normal at `theta` (rad) from the optic axis."""
    return 1.0 / math.sqrt(
        math.cos(theta) ** 2 / n_o**2 + math.sin(theta) ** 2 / n_e**2
    )


def run_final(case: CrystalCase, *, export: ExportRecipe = IDENTITY) -> np.ndarray:
    """Run a case on the reference backend; return the state at its last plane."""
    problem, request = case.translation
    backend = NumpyRefBackend(problem, request, grid=case.grid)
    return final_field(backend, problem, request, export=export)


def band(grid: FieldGrid, low: float, high: float) -> np.ndarray:
    """Whether each bin's angular frequency lies in ``[low, high]``, rad/s."""
    omega = np.asarray(grid.omega)
    return (omega >= low) & (omega <= high)


def branch_signal(
    state: np.ndarray, case: CrystalCase, *, branch: int, band: np.ndarray
) -> np.ndarray:
    """One branch's optics-convention analytic signal at each node, in a band.

    Shape ``(n_nodes, n_to)``, V/m, on ``grid.t_fine``: the equal-flux real field of
    the branch, restricted to the band, as ``Re[A(t) exp(-i omega t)]``.
    The transverse inverse comes first: a column's own time signal is complex, and
    only the sum over columns at a node is the spectrum of a real field.
    """
    grid = case.grid
    values = np.where(band, state[:, branch, :], 0.0)
    space = case.space
    if not isinstance(space, PlaneWaveGrid):
        n_x, n_y = space.n_x, space.n_y
        values = np.fft.ifft2(values.reshape(n_y, n_x, -1), axes=(0, 1)).reshape(
            n_y * n_x, -1
        )
    fine = np.zeros((values.shape[0], grid.n_to // 2 + 1), dtype=complex)
    fine[:, grid.crop_index] = values
    real = np.fft.irfft(fine, grid.n_to, axis=-1) * grid.pad_scale
    return np.conj(scipy.signal.hilbert(real, axis=-1))


def optics_signal(spectrum: np.ndarray, grid: FieldGrid) -> np.ndarray:
    """The optics-convention analytic signal of optics-convention spectra, V/m.

    `spectrum` ``(..., n_omega)`` as ``/field`` stores it (``(-1)^k`` times the
    conjugate of the kernel's raw transform: phase origin at the window's centre);
    the result ``(..., n_to)`` on ``grid.t_fine`` (centred), ``psi(t) = (2 / n_t)
    sum_k S_k exp(-i omega_k t)``, so that the real field is ``Re psi`` wherever the
    zero and Nyquist bins are empty. Written from the convention alone: it never
    passes through the kernel's conjugate.
    """
    full = np.zeros((*spectrum.shape[:-1], grid.n_to), dtype=complex)
    full[..., grid.crop_index] = spectrum
    # exp(-i omega_k (t_m - T/2)) = (-1)^k exp(-2 pi i k m / n_to): numpy's forward
    # transform, sample m = n_to / 2 at t = 0.
    centre = (-1.0) ** np.arange(grid.n_to)
    return (2.0 / grid.n_t) * np.fft.fft(full * centre, axis=-1)


def optics_spectrum(signal: np.ndarray, grid: FieldGrid) -> np.ndarray:
    """The inverse of :func:`optics_signal`: the coarse optics spectrum of a signal.

    ``S_k = (n_t / 2) (-1)^k ifft(psi)[k]`` at the coarse bins; exact for a signal of
    positive frequencies inside the coarse grid's bins.
    """
    centre = (-1.0) ** np.arange(grid.n_to)
    full = (grid.n_t / 2.0) * centre * np.fft.ifft(signal, axis=-1)
    return full[..., grid.crop_index]


def peak_amplitude(
    state: np.ndarray, case: CrystalCase, *, branch: int, band: np.ndarray
) -> complex:
    """One branch's optics-convention amplitude in a band at the pulse peak, V/m.

    The analytic signal of :func:`branch_signal` at the plane wave's one node and
    ``t = 0``, the centre of the time grid, where :func:`quasi_cw_launch` puts its
    peak. ``t = 0`` makes the carrier factor one, so this is the phasor ``A`` of
    ``Re[A exp(-i omega t)]`` there. A line or Cartesian case is refused with a
    ``ValueError``: its first node is a corner of the window, not the beam's peak.
    """
    if not isinstance(case.space, PlaneWaveGrid):
        msg = (
            "peak_amplitude reads the plane wave's one node; got a "
            f"{type(case.space).__name__} with transverse nodes"
        )
        raise ValueError(msg)
    signal = branch_signal(state, case, branch=branch, band=band)
    return complex(signal[0, case.grid.n_to // 2])


def peak_ratio(
    state: np.ndarray,
    case: CrystalCase,
    *,
    numerator: tuple[int, np.ndarray],
    denominator: tuple[int, np.ndarray],
) -> complex:
    """The ratio ``A_num / A_den^2`` of two peak amplitudes, m/V.

    Each of `numerator` and `denominator` is a ``(branch, band)`` pair read by
    :func:`peak_amplitude`: for second-harmonic generation, the harmonic over the
    fundamental squared, whose phase is the coupling's.
    """
    top = peak_amplitude(state, case, branch=numerator[0], band=numerator[1])
    bottom = peak_amplitude(state, case, branch=denominator[0], band=denominator[1])
    return top / bottom**2


def _node_energy(
    state: np.ndarray, case: CrystalCase, *, branch: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One branch's energy density at each node, and the axes ``x`` and ``y``.

    ``sum_b w_b |ifft2(a_j)[node, b]|^2``, shape ``(n_y, n_x)``, ``w_b`` the field
    grid's energy weights: up to a constant factor, the branch's fluence at each
    node. The axes are returned shaped ``(1, n_x)`` and ``(n_y, 1)``. The plane wave,
    with no node to weigh, is refused with a ``ValueError``.
    """
    space = case.space
    if isinstance(space, PlaneWaveGrid):
        msg = "a transverse moment needs nodes; got a PlaneWaveGrid"
        raise ValueError(msg)
    grid = case.grid
    values = state[:, branch, :].reshape(space.n_y, space.n_x, -1)
    nodes = np.fft.ifft2(values, axes=(0, 1))
    weights = energy_weights(grid.n_omega, grid.dt, kind="field")
    density = np.sum(weights * np.abs(nodes) ** 2, axis=-1)
    return density, np.asarray(space.x)[None, :], np.asarray(space.y)[:, None]


def centroid(
    state: np.ndarray, case: CrystalCase, *, branch: int
) -> tuple[float, float]:
    """One branch's energy-weighted centroid ``(x, y)`` on the periodic window, m.

    The circular mean of the energy density ``rho`` at each node
    (``sum_b w_b |ifft2(a_j)|^2``, ``w_b`` the field grid's energy weights): on each
    axis of period ``W = n dx`` (the whole window, twice the grid's half-width),
    ``(W / 2 pi) arg sum rho exp(2 pi i x / W)``, the phase of the density's first
    spatial harmonic, in ``[-W/2, W/2)``. It is defined however the beam wraps, and it
    equals the first moment for any beam symmetric about its centre (the harmonic's
    magnitude falls with the beam's width, its phase does not). Its shift under
    propagation by ``k_z = alpha . q + s(q)``, ``s`` even, is exactly ``-alpha L``
    when the launch ``a(q)`` is real up to a linear phase and even in ``q`` on a
    support symmetric in ``q``; ``|a|`` even is not enough (an even phase, a focus
    away from the launch plane, breaks the pairing of ``q`` with ``-q - K``). A
    line's ``y`` is zero. The plane wave is refused with a ``ValueError``.
    """
    density, x, y = _node_energy(state, case, branch=branch)

    def circular(axis: np.ndarray) -> float:
        if axis.size == 1:
            return 0.0
        flat = axis.ravel()
        period = flat.size * float(flat[1] - flat[0])
        harmonic = np.sum(density * np.exp(2j * math.pi * axis / period))
        return period / (2.0 * math.pi) * float(np.angle(harmonic))

    return circular(x), circular(y)


def second_moment(state: np.ndarray, case: CrystalCase, *, branch: int) -> float:
    """One branch's energy-weighted variance in ``x`` about its first moment, m^2.

    ``sum (x - x_m)^2 rho / sum rho`` over the nodes, ``x_m = sum x rho / sum rho``,
    with ``rho`` the energy density of :func:`centroid` and ``x`` the centred axis
    ``space.x``. Unlike the centroid it reads the window as the interval
    ``[-W/2, W/2)``: the beam must stay clear of the edges, and a launch cut by a hard
    spectral edge (the product box) departs from the continuum's variance by a
    periodic-window artefact that falls as the window grows, which the caller
    bounds.
    """
    density, x, _ = _node_energy(state, case, branch=branch)
    total = float(np.sum(density))
    mean = float(np.sum(density * x)) / total
    return float(np.sum(density * (x - mean) ** 2)) / total


def energy(state: np.ndarray, case: CrystalCase) -> float:
    """The equal-flux energy of SEP 8 section 4.4: J/m^2, J/m or J.

    ``U = (1/2) eps0 c sum_{c, j, b} |a_j[c, b]|^2 w_c w_b``, with ``w_c`` the
    column weight and ``w_b`` the field grid's energy weights.
    """
    grid = case.grid
    weights = np.asarray(case.tables.column_weight)[:, None, None] * energy_weights(
        grid.n_omega, grid.dt, kind="field"
    )
    return 0.5 * EPS0 * C * float(np.sum(weights * np.abs(state) ** 2))


# --- The mixed-process case of V-N7 -------------------------------------------------
#
# Shared by the fixed-step row (tests/backends/test_crystal_nonlinear.py) and the
# controller row (tests/backends/test_crystal_rows.py): a
# one-pole uniaxial crystal with d22 and d12 = d26, cut for type I o + o -> e at
# 1030 nm, where o + o -> o is mismatched.

MIXED_OMEGA = 2.0 * math.pi * C / 1030e-9
"""The mixed run's fundamental, 1030 nm, rad/s."""

FUNDAMENTAL_BAND = (0.5 * MIXED_OMEGA, 1.5 * MIXED_OMEGA)
"""The fundamental's band, rad/s."""

HARMONIC_BAND = (1.5 * MIXED_OMEGA, 2.5 * MIXED_OMEGA)
"""The second harmonic's band, rad/s."""

MIXED_FWHM = 300e-15
"""The mixed run's pulse, intensity FWHM, s."""

MIXED_FIELD = 1e7
"""The mixed run's peak equal-flux amplitude, V/m: undepleted, Gamma L below 1e-5."""

MIXED_ORDINARY = 0
"""The ordinary branch's index in the mixed run (the slow one at omega and 2 omega)."""

_MIXED_D = 2e-12
"""Every nonzero tensor element of the mixed crystal, m/V (a test value)."""


@functools.cache
def mixed_medium() -> CrystalMedium:
    """One-pole indices, ordinary (1.7, 0.15 um) and extraordinary (1.5, 0.15 um).

    ``d22`` drives ``o + o -> o``, ``d12`` ``o + o -> e`` and ``d26`` its
    back-conversion, each :data:`_MIXED_D`, Kleinman-symmetric.
    """
    d = np.zeros((3, 6))
    d[1, 1] = d[0, 1] = d[1, 5] = _MIXED_D
    return uniaxial_medium(one_pole_index(1.7, 0.15), one_pole_index(1.5, 0.15), d)


def mixed_branches(theta: float, omega: float) -> ForwardBranches:
    """The crystal package's forward branches at ``q = 0``, from the medium itself."""
    frequencies = np.array([omega])
    zero = np.zeros(1)
    return forward_branches(
        mixed_medium().permittivity_lab(
            frequencies, CrystalOrientation.from_wave_normal(theta, 0.0)
        ),
        frequencies,
        zero,
        zero,
        separation_margin=TEST_THRESHOLDS.separation_margin,
    )


def mixed_k_z(theta: float, omega: float, branch: int) -> float:
    """A branch's axial wavenumber at ``q = 0``, rad/m."""
    return float(mixed_branches(theta, omega).k_z[0, branch])


def mixed_group_delay(theta: float, omega: float, branch: int) -> float:
    """``d k_z / d omega`` at ``q = 0`` by a centred difference of 1e-3 omega, s/m.

    The truncation, of relative order 1e-7, and the rounding, about 1e-12 relative,
    are far below what the delay's correction needs.
    """
    step = 1e-3 * omega
    return (
        mixed_k_z(theta, omega + step, branch) - mixed_k_z(theta, omega - step, branch)
    ) / (2.0 * step)


@functools.cache
def mixed_matching_angle() -> float:
    """The ``theta`` of type I ``o + o -> e`` phase matching at 1030 nm: 0.818 rad."""

    def mismatch(theta: float) -> float:
        return mixed_k_z(theta, 2.0 * MIXED_OMEGA, 1 - MIXED_ORDINARY) - 2.0 * (
            mixed_k_z(theta, MIXED_OMEGA, MIXED_ORDINARY)
        )

    return brentq(mismatch, 0.3, 1.5, xtol=1e-15, rtol=1e-15)


def mixed_mismatch_o() -> float:
    """``dk`` of ``o + o -> o`` at the matching angle, from the branches' roots, 1/m."""
    theta = mixed_matching_angle()
    return mixed_k_z(theta, 2.0 * MIXED_OMEGA, MIXED_ORDINARY) - 2.0 * mixed_k_z(
        theta, MIXED_OMEGA, MIXED_ORDINARY
    )


@functools.cache
def mixed_length() -> float:
    """``15 pi / |dk|`` of ``o + o -> o``, 107.0 um: a maximum of the sinc law.

    There ``|e^{i dk L} - 1| = 2``, so the mismatched harmonic is as large as it gets
    and its magnitude is stationary in ``L``. Its sensitivity to ``dk`` is of order
    one (the ``1 / dk`` prefactor remains: ``d ln|A_2| / d ln dk = -1``), and so is
    its sensitivity to what the reference omits. Its phase is
    ``arg(i C) + dk L / 2 + pi`` (the ``pi`` is the sign of ``sin(dk L / 2)``, -1 at
    ``15 pi``), which carries the mismatch. Near a zero of the sinc law (100 um is
    14 pi + 0.06 rad) the harmonic is the small difference of its two ends'
    contributions, and every omitted term is magnified by their ratio, about 25.
    """
    return 15.0 * math.pi / abs(mixed_mismatch_o())


def delayed_generation(*, mismatch: float, delay: float) -> complex:
    """The undepleted harmonic's integral at the fundamental's peak, with group delay.

    ``int_0^L (1 + i a delta s / omega) exp(-a delta^2 s^2) exp(i dk s) ds`` over the
    distance ``s`` from the exit, ``L`` = :func:`mixed_length`, ``a`` the curvature
    ``4 ln2 / fwhm^2`` of the :data:`MIXED_FWHM` pulse's square and ``delta`` the
    harmonic's group delay per length against the fundamental's. By weighted
    quadrature (``weight="cos"``/``"sin"``), which takes the oscillation exactly.
    """
    curvature = 4.0 * math.log(2.0) / MIXED_FWHM**2
    length = mixed_length()

    def envelope(s: float) -> float:
        return math.exp(-curvature * delay**2 * s**2)

    def slope(s: float) -> float:
        return curvature * delay * s / MIXED_OMEGA * envelope(s)

    def weighted(
        function: Callable[[float], float], weight: Literal["cos", "sin"]
    ) -> float:
        return quad(
            function,
            0.0,
            length,
            weight=weight,
            wvar=mismatch,
            epsabs=1e-14 * length,
            epsrel=1e-12,
        )[0]

    # (1 + i x)(cos + i sin) = cos - x sin + i (sin + x cos).
    return complex(
        weighted(envelope, "cos") - weighted(slope, "sin"),
        weighted(envelope, "sin") + weighted(slope, "cos"),
    )


def branch_vector(case: CrystalCase, branch: int, omega: float) -> np.ndarray:
    """The equal-flux field of a branch at ``q = 0`` in the bin nearest `omega`."""
    nearest = int(np.argmin(np.abs(np.asarray(case.grid.omega) - omega)))
    return case.tables.field_map[0, :, branch, nearest]
