# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The crystal route's shared builder: a short χ⁽²⁾ crystal problem of each kind.

:func:`make_crystal_problem` assembles a valid crystal problem with
:func:`solprop.translate.crystal_assembly.assemble_crystal` over :data:`LENGTH` on a
fixed uniform schedule, as ``spatial_cases.make_problem`` does for the free-space
routes: the plane wave, a 16-sample line or a 16 x 8 Cartesian grid at a half-width
of 300 um (a 600 um window; spacing 37.5 um in x and 75 um in y), a
uniaxial crystal of constant indices cut at 0.4 rad from its optic axis, and a
Gaussian launch on both branches whose equal-flux energy is :data:`LAUNCH_ENERGY`
(SEP 8 section 4.4).

On these grids the degeneracy cone (SEP 8 section 4.5) is 0, 0.033 and 0.037 rad, set
by the lowest active frequency, far inside the optic axis's 0.4 rad less the angular
margin, and every active sample is on the mask.

A second configuration, ``off_mask=True`` (line and Cartesian only), has in-band
samples off the mask: a grid at a half-width of 2.5 um (a 5 um window, spacing
0.3125 um in x), whose steep columns are evanescent or below a
cutoff fraction of 0.9 (:data:`CUTOFF_THRESHOLDS`), in a crystal whose optic axis lies
along laboratory x, 34 degrees outside the 55.8 degree cone that cutoff admits. Its
launch (1 um waist, centred at 1030 nm) puts essentially no light near those samples:
inside the product box they lie only at wavelengths of 1.64 um and longer (line) or
1.42 um and longer (Cartesian), where the launch's spectral amplitude is about 3e-32
and 5e-18 of its peak, and the quadratic source puts about 4.5e-9 of the peak
amplitude off the mask (the difference-frequency tail at the long-wavelength band
edge). A test that needs the mask to remove something substantial supplies its own
state with content there, for example centred between 1.6 and 3.9 um.

The problems built with the default schedule and no absorber are cached and shared:
every array they hold is read-only and every record frozen.

:func:`crystal_case` and :class:`CrystalCase` here are a kind's configuration;
``crystal_runs.crystal_case`` and ``crystal_runs.CrystalCase``, of the same names,
assemble and hold a problem built from an explicit grid, medium and launch.

:func:`make_envelope_crystal_problem` assembles, uncached, a problem of the plane wave
or the line on a grid it is given, a field grid or an envelope one, with a launch it
is given: a crystal of constant indices with an optional Kerr term
(:func:`kerr_medium`), the frame :data:`ENVELOPE_FRAME` and the Kerr test thresholds,
so that a field grid and its envelope twin (SEP 8 section 4.9) are built alike.

:func:`make_crystal_variant` assembles, cached by its :class:`CrystalVariant`, a
problem beside the defaults for comparing two backends: a dense χ⁽²⁾ tensor with no
symmetry (:data:`GENERIC_D`, every laboratory entry non-zero and distinct), a Kerr
term with or without it, ``n_to / n_t`` of 2 or 4 (:data:`OVERSAMPLED`), a 9 x 12 plane
(:data:`VARIANT_CARTESIAN`) in place of the 16 x 8 one, phases on the launch's
branches, a tilted beam, and a spectral power rate folded into the operator's real
part (:func:`spectral_loss`). The default problems above are unchanged by it.
"""

import cmath
import dataclasses
import functools
import math
from dataclasses import dataclass

import numpy as np

from builders import uniaxial_medium
from solprop._ownership import hold
from solprop.boundaries import Absorber, SpatialAbsorber
from solprop.boundaries import absorber as build_absorber
from solprop.constants import EPS0, C
from solprop.crystal import (
    CrystalFrame,
    CrystalMedium,
    CrystalOrientation,
    CrystalThresholds,
)
from solprop.fourier import energy_weights
from solprop.grid import FieldGrid, FreeGrid, LineGrid, PlaneWaveGrid, TimeGrid
from solprop.stepper import FixedSchedule, PIController
from solprop.translate import crystal
from solprop.translate.crystal_assembly import assemble_crystal
from solprop.translate.crystal_tables import CrystalTables
from solprop.translate.problem import PropagationProblem, Translation
from solprop.translate.routes import CrystalKind, CrystalRoute

LENGTH = 1e-4
"""The crystal cases' length, m."""

KINDS: tuple[CrystalKind, ...] = ("plane_wave", "line", "cartesian")

TEST_THRESHOLDS = CrystalThresholds(  # test values: SEP 8 Appendix E sets none yet
    cutoff_fraction=0.05,
    separation_margin=1e-3,
    angular_margin=0.05,
    birefringence_tolerance=1e-4,
    n_band_samples=16,
    anchor_tolerance=1e-3,
    sign_bound=0.5,
    product_margin=0.5,
)

KERR_TEST_THRESHOLDS = dataclasses.replace(TEST_THRESHOLDS, product_margin=0.45)
"""TEST_THRESHOLDS for a run with a Kerr term: the margin a test value below one half.

The cubic's one-half rule is strict (SEP 8 section 6.7): TEST_THRESHOLDS' 0.5 is
refused with a nonzero chi3, and is kept for the chi(2) cases, whose boxes and hashes
it sets."""


def kerr_tables(tables: CrystalTables, chi3: float, **changes: object) -> CrystalTables:
    """`tables` with a Kerr coefficient, under KERR_TEST_THRESHOLDS and their box.

    The box is recomputed from the columns, ``|q| <= 0.45 max|q|`` per axis, as the
    tables check it; any other field may be replaced by `changes`.
    """
    q = np.abs(np.asarray(tables.q))
    box = np.all(q <= KERR_TEST_THRESHOLDS.product_margin * np.max(q, axis=0), axis=1)
    return dataclasses.replace(
        tables,
        chi3=chi3,
        thresholds=KERR_TEST_THRESHOLDS,
        product_box=hold(box),
        **changes,
    )


def kerr_bins(grid: FieldGrid) -> tuple[int, int]:
    """The fine Nyquist bin and the highest active bin, from the frequencies alone.

    The Kerr term's temporal rule (SEP 8 section 6.7) compares these two indices.
    """
    spacing = grid.omega[1] - grid.omega[0]
    nyquist = round(float(grid.omega_fine[-1]) / spacing)
    highest = round(float(grid.omega[grid.active_mask].max()) / spacing)
    return nyquist, highest


WAVELENGTH = 1030e-9
"""The pulse's and the frame's wavelength, m."""

GRID = FieldGrid.from_limits(LENGTH, WAVELENGTH, (5e-7, 2e-6), 1e-13)
"""256 time samples over 142 fs (the 100 fs asked, rounded up); band 0.46 to 3.9 um."""


def _kleinman_d() -> np.ndarray:
    """A Kleinman-symmetric ``d`` of order 1 pm/V (class 4mm or 6mm), m/V."""
    d = np.zeros((3, 6))
    # d31 = d32 = d15 = d24 (Kleinman: d_zxx = d_xxz, d_zyy = d_yyz), and d33.
    d[2, 0] = d[2, 1] = d[0, 4] = d[1, 3] = 1e-12
    d[2, 2] = 2e-12
    return d


MEDIUM = uniaxial_medium(1.66, 1.55, _kleinman_d())
"""A uniaxial crystal of constant indices, ordinary 1.66 and extraordinary 1.55."""

ORIENTATION = CrystalOrientation.from_wave_normal(0.4, 0.0)
"""Laboratory z at 0.4 rad from the optic axis, x in their plane."""

FRAME = CrystalFrame.branch("ordinary", wavelength=WAVELENGTH)
"""The ordinary branch's group delay at 1030 nm: the slow branch, group index 1.66."""

LAUNCH_ENERGY: dict[CrystalKind, float] = {
    "plane_wave": 10.0,  # J/m^2, 1 mJ/cm^2
    "line": 1e-3,  # J/m
    "cartesian": 1e-7,  # J
}
"""The launch's equal-flux energy: a fluence, an energy per unit length, an energy."""

BRANCH_AMPLITUDES = (1.0, 0.6)
"""The relative amplitude of the launch on branch 0 (slow) and branch 1, in phase."""

SPECTRAL_WIDTH = 8e13
"""The launch's spectral amplitude 1/e half-width, rad/s (29 fs intensity FWHM)."""

WAIST = 75e-6
"""The launch's 1/e field radius, m."""


CUTOFF_THRESHOLDS = CrystalThresholds(  # test values: SEP 8 Appendix E sets none yet
    cutoff_fraction=0.9,
    separation_margin=1e-3,
    angular_margin=0.05,
    birefringence_tolerance=1e-4,
    n_band_samples=16,
    anchor_tolerance=1e-3,
    sign_bound=0.5,
    product_margin=0.5,
)
"""The off-mask configuration's thresholds: a cutoff of 0.9 bounds the cone at
``arccos(0.9 / 1.6)`` = 55.8 degrees, inside the grazing incidence its grid reaches."""

CUTOFF_MEDIUM = uniaxial_medium(1.6, 1.5, _kleinman_d())
"""The off-mask configuration's crystal: constant indices, ordinary 1.6, extraordinary
1.5."""

CUTOFF_ORIENTATION = CrystalOrientation.from_wave_normal(math.pi / 2, 0.0)
"""The optic axis along laboratory x: 90 degrees from z, clear of the cone."""

CUTOFF_LAUNCH_ENERGY: dict[CrystalKind, float] = {
    "line": 1e-6,  # J/m
    "cartesian": 1e-12,  # J
}
"""The off-mask configuration's launch energy.

Its launch is centred at 1030 nm, far from the off-mask samples in the box (1.64 um
and longer on the line, 1.42 um and longer on the Cartesian grid): it holds almost no
light off the mask's edge, so a mask test must supply its own state there.
"""


@dataclass(frozen=True)
class CrystalCase:
    """One configuration of a kind: what :func:`make_crystal_problem` assembles."""

    space: PlaneWaveGrid | FreeGrid
    medium: CrystalMedium
    orientation: CrystalOrientation
    thresholds: CrystalThresholds
    waist: float
    """The launch's 1/e field radius, m."""
    energy: float
    """The launch's equal-flux energy: J/m^2, J/m or J."""


def crystal_space(kind: CrystalKind) -> PlaneWaveGrid | FreeGrid:
    """The transverse grid of a kind: the plane wave, a line, a 16 x 8 plane."""
    if kind == "plane_wave":
        return PlaneWaveGrid()
    return LineGrid(300e-6, 16) if kind == "line" else FreeGrid(300e-6, 16, 300e-6, 8)


def crystal_case(kind: CrystalKind, *, off_mask: bool = False) -> CrystalCase:
    """The configuration of a kind, the default one or the one with samples off M."""
    if not off_mask:
        return CrystalCase(
            crystal_space(kind),
            MEDIUM,
            ORIENTATION,
            TEST_THRESHOLDS,
            WAIST,
            LAUNCH_ENERGY[kind],
        )
    if kind == "plane_wave":
        msg = (
            "the off-mask configuration needs transverse columns: use kind 'line' or "
            "'cartesian', not the plane wave's one column at q = 0"
        )
        raise ValueError(msg)
    space = LineGrid(2.5e-6, 16) if kind == "line" else FreeGrid(2.5e-6, 16, 2.5e-6, 8)
    return CrystalCase(
        space,
        CUTOFF_MEDIUM,
        CUTOFF_ORIENTATION,
        CUTOFF_THRESHOLDS,
        1e-6,
        CUTOFF_LAUNCH_ENERGY[kind],
    )


@functools.cache
def crystal_launch(kind: CrystalKind, *, off_mask: bool = False) -> np.ndarray:
    """The launch of a kind, (n_columns, 2, n_omega), equal-flux V/m, read-only.

    A Gaussian in frequency about :data:`WAVELENGTH` and in the transverse wavevector,
    centred in the time window and on the transverse axes (internal convention:
    the phase origin is the first sample), :data:`BRANCH_AMPLITUDES` on the two
    branches, exactly zero off the sample mask and outside the product box. Scaled
    so that ``eps0 c / 2 sum |a|^2`` times the column weight and the field grid's
    temporal weights is the case's energy.
    """
    return _gaussian_launch(
        crystal_case(kind, off_mask=off_mask), GRID, BRANCH_AMPLITUDES, (0.0, 0.0)
    )


def _gaussian_launch(
    case: CrystalCase,
    grid: FieldGrid,
    amplitudes: tuple[complex, ...],
    tilt: tuple[float, float],
) -> np.ndarray:
    """:func:`crystal_launch`'s Gaussian of `case` on `grid`, read-only.

    `amplitudes` are the two branches' complex amplitudes; `tilt` is the centre of
    the transverse Gaussian, ``(k_x, k_y)`` in rad/m, zero for an untilted beam.
    """
    space = case.space
    tables = crystal.branch_tiles(
        case.medium,
        case.orientation,
        grid,
        space,
        frame=FRAME,
        thresholds=case.thresholds,
    )
    box = crystal.product_box(space, case.thresholds.product_margin)

    omega = grid.omega
    centre = 2.0 * math.pi * C / WAVELENGTH
    # (-1)^k moves the pulse from the first sample to the window centre.
    to_centre = (-1.0) ** np.arange(grid.n_omega)
    spectral = np.exp(-(((omega - centre) / SPECTRAL_WIDTH) ** 2)) * to_centre
    if isinstance(space, PlaneWaveGrid):
        transverse = np.ones(1, complex)
    else:
        k_x, k_y = np.asarray(space.k_x), np.asarray(space.k_y)
        k_squared = np.add.outer((k_y - tilt[1]) ** 2, (k_x - tilt[0]) ** 2).ravel()
        # exp(+i k^(s) . r_0), r_0 the first sample: centres the beam at x = y = 0.
        offset = np.add.outer(k_y * space.y[0], k_x * space.x[0]).ravel()
        transverse = np.exp(-k_squared * case.waist**2 / 4.0 + 1j * offset)
    envelope = transverse[:, None] * spectral[None, :]
    envelope = np.where(tables.admitted & box[:, None], envelope, 0.0)
    launch = np.stack([amplitude * envelope for amplitude in amplitudes], axis=1)

    weights = np.asarray(space.spectral_weights)[:, None, None] * energy_weights(
        grid.n_omega, grid.dt, kind="field"
    )
    energy = 0.5 * EPS0 * C * float(np.sum(weights * np.abs(launch) ** 2))
    launch *= math.sqrt(case.energy / energy)
    launch.setflags(write=False)
    return launch


def make_crystal_problem(
    kind: CrystalKind,
    *,
    steps: int = 8,
    spatial_absorber: SpatialAbsorber | None = None,
    absorber: Absorber | None = None,
    off_mask: bool = False,
) -> Translation:
    """Assemble a `kind` crystal problem over :data:`LENGTH` on `steps` fixed steps.

    With the defaults of `steps`, `spatial_absorber` and `absorber` the problem is
    built once per configuration and shared: it is read-only throughout.
    `off_mask` selects the configuration with in-band samples off the mask (line and
    Cartesian only; :func:`crystal_case`).
    """
    if steps == 8 and spatial_absorber is None and absorber is None:
        return _shared_problem(kind, off_mask)
    return _assembled(kind, off_mask, steps, spatial_absorber, absorber)


@functools.cache
def _shared_problem(kind: CrystalKind, off_mask: bool) -> Translation:
    return _assembled(kind, off_mask, 8, None, None)


def _assembled(
    kind: CrystalKind,
    off_mask: bool,
    steps: int,
    spatial_absorber: SpatialAbsorber | None,
    absorber: Absorber | None,
) -> Translation:
    case = crystal_case(kind, off_mask=off_mask)
    return assemble_crystal(
        GRID,
        case.space,
        case.medium,
        case.orientation,
        crystal_launch(kind, off_mask=off_mask),
        frame=FRAME,
        thresholds=case.thresholds,
        controller=PIController(rtol=1e-8, atol=1e-14),
        save_planes=[LENGTH],
        dz_max=LENGTH,
        dz_init=LENGTH / steps,
        schedule=FixedSchedule.uniform(0.0, LENGTH, LENGTH / steps),
        absorber=absorber,
        spatial_absorber=spatial_absorber,
    )


ENVELOPE_FRAME = CrystalFrame.branch("ordinary", wavelength=800e-9)
"""The ordinary branch's group delay at 800 nm: the frame of the envelope cases."""


def kerr_medium(chi3: float | None, *, quadratic: bool = True) -> CrystalMedium:
    """:data:`MEDIUM` with a Kerr coefficient `chi3` (m^2/V^2), or with ``d = 0``.

    With `quadratic` false the crystal has no χ⁽²⁾ tensor, so that the Kerr term is
    its only nonlinearity.
    """
    d = _kleinman_d() if quadratic else np.zeros((3, 6))
    return uniaxial_medium(1.66, 1.55, d, chi3=chi3)


def make_envelope_crystal_problem(
    kind: CrystalKind,
    grid: TimeGrid,
    launch: np.ndarray,
    *,
    chi3: float | None = None,
    quadratic: bool = True,
    steps: int = 8,
    spatial_absorber: SpatialAbsorber | None = None,
    absorber: Absorber | None = None,
    unqualified_envelope: bool = False,
) -> Translation:
    """Assemble a `kind` crystal problem on `grid` over :data:`LENGTH`, uncached.

    :func:`make_crystal_problem`'s assembly on a grid of the caller's: an envelope
    grid, or the field grid of its twin, so that the two of a twin pair are built
    alike, about :data:`ENVELOPE_FRAME`, under :data:`KERR_TEST_THRESHOLDS`, in
    :func:`kerr_medium` (`chi3`, and `quadratic` false for no χ⁽²⁾ tensor), with
    `launch` (shape ``(n_columns, 2, n_omega)``, equal-flux V/m) as the state at the
    entrance. An envelope grid that does not qualify (no temporal absorber, say) is
    assembled with `unqualified_envelope`; a field grid ignores it.
    """
    space = crystal_space(kind)
    return assemble_crystal(
        grid,
        space,
        kerr_medium(chi3, quadratic=quadratic),
        ORIENTATION,
        launch,
        frame=ENVELOPE_FRAME,
        thresholds=KERR_TEST_THRESHOLDS,
        controller=PIController(rtol=1e-8, atol=1e-14),
        save_planes=[LENGTH],
        dz_max=LENGTH,
        dz_init=LENGTH / steps,
        schedule=FixedSchedule.uniform(0.0, LENGTH, LENGTH / steps),
        absorber=absorber,
        spatial_absorber=spatial_absorber,
        unqualified_envelope=unqualified_envelope,
    )


GRID_X4 = FieldGrid.from_limits(LENGTH, WAVELENGTH, (5e-7, 2e-6), 1e-13, ffac=11)
""":data:`GRID`'s request at ``ffac`` 11: 216 time samples and 864 fine ones, four
times as many (:data:`GRID` has 256 and 512, twice as many); neither is a power of two.
"""

OVERSAMPLED: dict[int, FieldGrid] = {2: GRID, 4: GRID_X4}
"""The variants' field grids by ``n_to / n_t``."""

VARIANT_CARTESIAN = FreeGrid(300e-6, 9, 400e-6, 12)
"""A 9 x 12 plane at half-widths of 300 and 400 um: 108 columns, not a power of two,
spacing 66.7 um on both axes."""

VARIANT_WAIST: dict[CrystalKind, float] = {
    "plane_wave": WAIST,
    "line": WAIST,
    "cartesian": 150e-6,
}
"""The variants' 1/e field radius, m: on the 9 x 12 plane wide enough that the beam's
transverse spectrum (1/e half-width 13 000 rad/m) sits mostly inside the product box
(three by five columns at a product margin of 0.45)."""


def _generic_d() -> np.ndarray:
    """A dense ``d`` of order 1 pm/V with no symmetry, m/V, read-only.

    Each of the 18 entries drawn once (seed 0) with a random sign and a magnitude
    between 0.5 and 1.5 pm/V. Not Kleinman symmetric (its defect is 1.14 of the
    largest entry), so that no two contraction terms share a coefficient: in the
    laboratory, at :data:`ORIENTATION`, every entry of ``d_lab`` is non-zero (the
    least is 0.079 of the largest) and the 18 magnitudes are distinct (their
    closest pair is 0.008 of the largest apart).
    """
    rng = np.random.default_rng(0)
    d = rng.choice([-1.0, 1.0], (3, 6)) * rng.uniform(0.5, 1.5, (3, 6)) * 1e-12
    d.setflags(write=False)
    return d


GENERIC_D = _generic_d()
""":func:`_generic_d`'s tensor: the variants' χ⁽²⁾ tensor. It is not Kleinman
symmetric, so it describes no lossless crystal: it is for comparing two backends'
contractions only, never for a physical result."""

GENERIC_SYMMETRY_TOLERANCE = 10.0
"""The Kleinman defect the variants' medium accepts: any, so that :data:`GENERIC_D` is
taken as given (its defect is 1.14). The route's model is the symmetric tensor of an
energy-conserving interaction; a backend comparison needs only that both backends
contract the same ``d_lab``."""


def generic_medium(chi3: float | None, *, quadratic: bool = True) -> CrystalMedium:
    """:data:`MEDIUM`'s indices with :data:`GENERIC_D` (or ``d = 0``) and `chi3`."""
    d = GENERIC_D if quadratic else np.zeros((3, 6))
    return uniaxial_medium(
        1.66, 1.55, d, chi3=chi3, symmetry_tolerance=GENERIC_SYMMETRY_TOLERANCE
    )


@dataclass(frozen=True)
class CrystalVariant:
    """A crystal problem beside the defaults, for comparing two backends.

    ``chi3`` is the Kerr coefficient (m^2/V^2, zero for none) and ``quadratic``
    whether the crystal has its χ⁽²⁾ tensor, the dense :data:`GENERIC_D`
    (:func:`generic_medium`); ``oversampling`` is ``n_to / n_t``, 2
    or 4 (:data:`OVERSAMPLED`); ``phases`` the launch's phase on each branch, rad;
    ``tilt`` the centre of its transverse spectrum, ``(k_x, k_y)`` in rad/m, zero on
    the plane wave; ``loss`` the peak of a spectral power rate (1/m) that rises
    linearly from zero at the lowest active frequency, folded into the linear
    operator as ``Re D = -rate / 2`` (:func:`spectral_loss`). Every variant is under
    :data:`KERR_TEST_THRESHOLDS`, so that a Kerr term and its absence share a product
    box.
    """

    kind: CrystalKind
    chi3: float = 0.0
    quadratic: bool = True
    oversampling: int = 2
    phases: tuple[float, float] = (0.0, 0.0)
    tilt: tuple[float, float] = (0.0, 0.0)
    loss: float = 0.0
    steps: int = 8

    @property
    def grid(self) -> FieldGrid:
        """The field grid of this oversampling."""
        return OVERSAMPLED[self.oversampling]

    @property
    def space(self) -> PlaneWaveGrid | FreeGrid:
        """The plane wave, :func:`crystal_space`'s line, or the 9 x 12 plane."""
        if self.kind == "cartesian":
            return VARIANT_CARTESIAN
        return crystal_space(self.kind)


def spectral_loss(grid: FieldGrid, peak: float) -> Absorber:
    """A spectral-only absorber whose power rate ramps across the active band.

    Zero at the lowest active frequency, `peak` (1/m) at the highest, and zero
    outside the band; no temporal rate, so that it reaches the run through the linear
    operator alone (``-rate / 2`` in ``Re D``) and compiles no temporal absorber.
    Its reference length is :data:`LENGTH`, whose ceiling, 6e5 1/m, the peak must
    stay under.
    """
    base = build_absorber(grid, temporal=False, boundary_length=LENGTH)
    omega = np.asarray(grid.omega)
    active = np.asarray(grid.active_mask)
    low, high = omega[active].min(), omega[active].max()
    # The fraction first: at the highest active frequency it is exactly one, so the
    # rate there is exactly `peak` on any grid.
    rate = np.where(active, peak * ((omega - low) / (high - low)), 0.0)
    return dataclasses.replace(base, spectral_rate=rate)


@functools.cache
def make_crystal_variant(variant: CrystalVariant) -> Translation:
    """Assemble a variant over :data:`LENGTH` on its fixed steps, built once.

    :func:`make_crystal_problem`'s assembly with the variant's crystal, grid, launch
    and loss. The problem is shared: it is read-only throughout.
    """
    if variant.kind == "plane_wave" and variant.tilt != (0.0, 0.0):
        msg = "the plane wave has one column at q = 0: it cannot be tilted"
        raise ValueError(msg)
    case = CrystalCase(
        variant.space,
        generic_medium(variant.chi3 or None, quadratic=variant.quadratic),
        ORIENTATION,
        KERR_TEST_THRESHOLDS,
        VARIANT_WAIST[variant.kind],
        LAUNCH_ENERGY[variant.kind],
    )
    amplitudes = tuple(
        amplitude * cmath.exp(1j * phase)
        for amplitude, phase in zip(BRANCH_AMPLITUDES, variant.phases, strict=True)
    )
    grid = variant.grid
    length, steps = LENGTH, variant.steps
    return assemble_crystal(
        grid,
        case.space,
        case.medium,
        case.orientation,
        _gaussian_launch(case, grid, amplitudes, variant.tilt),
        frame=FRAME,
        thresholds=case.thresholds,
        controller=PIController(rtol=1e-8, atol=1e-14),
        save_planes=[length],
        dz_max=length,
        dz_init=length / steps,
        schedule=FixedSchedule.uniform(0.0, length, length / steps),
        absorber=spectral_loss(grid, variant.loss) if variant.loss else None,
    )


def with_tables(problem: PropagationProblem, **changes: object) -> PropagationProblem:
    """The crystal problem with its tables' fields replaced by `changes`."""
    route = problem.route
    assert isinstance(route, CrystalRoute)
    tables = dataclasses.replace(route.tables, **changes)
    return dataclasses.replace(problem, route=dataclasses.replace(route, tables=tables))


def flat_window(problem: PropagationProblem) -> PropagationProblem:
    """The problem with its fine temporal window set to one."""
    grids = problem.grids
    window = np.ones_like(grids.t_window_fine)
    return dataclasses.replace(
        problem, grids=dataclasses.replace(grids, t_window_fine=window)
    )
