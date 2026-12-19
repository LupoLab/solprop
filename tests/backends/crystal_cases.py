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
from typing import Literal

import numpy as np

from builders import uniaxial_medium
from crystal_route_cases import box_of_columns
from solprop._ownership import hold
from solprop.boundaries import Absorber, SpatialAbsorber
from solprop.boundaries import absorber as build_absorber
from solprop.constants import EPS0, C
from solprop.crystal import (
    CrystalFrame,
    CrystalLaunch,
    CrystalMedium,
    CrystalOrientation,
    CrystalThresholds,
)
from solprop.driver import Simulation, SimulationSettings
from solprop.driver.routes.crystal import monitor_columns
from solprop.fourier import energy_weights
from solprop.grid import FieldGrid, FreeGrid, LineGrid, PlaneWaveGrid, TimeGrid
from solprop.monitor import DEFAULT_BOUNDARY_CHECK, BoundaryCheck, BoundaryMonitor
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.stats import StatsSpec
from solprop.stepper import FixedSchedule, PIController
from solprop.translate import crystal
from solprop.translate.crystal_assembly import assemble_crystal
from solprop.translate.crystal_tables import CrystalTables
from solprop.translate.problem import PropagationProblem, Translation
from solprop.translate.routes import CrystalKind, CrystalRoute
from solprop.translate.run_request import describe_run
from solprop.translate.validation import validate_run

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

    The box is recomputed from the columns at the margin 0.45, by the product box's
    rule, as the tables check it; any other field may be replaced by `changes`.
    """
    box = box_of_columns(np.asarray(tables.q), KERR_TEST_THRESHOLDS.product_margin)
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


MEDIUM_INDEX_ORDINARY = 1.66
"""The ordinary index of :data:`MEDIUM` and of the variants' crystal."""

MEDIUM = uniaxial_medium(MEDIUM_INDEX_ORDINARY, 1.55, _kleinman_d())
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

MASK_LEVEL: float = 0.1063  # measured mask_shares[2] = 0.21255 at the last plane
"""A ``mask_warning`` level between zero and the off-mask row's share off the mask.

Half the reference's ``mask_shares[2]`` (the in-band share off the mask over the share
on it) at the last plane of the off-mask line launched from the white state on the
mask (``crystal_remaining_rows.off_mask_state``), after its eight steps: 0.21255 of
the part on the mask, measured; 0.2023 at its launch. The off-mask line's own launch
holds almost nothing off the mask (1.3e-7 at the last plane), so the white state is
the fixture of the warning."""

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


def _tables_and_box(
    case: CrystalCase, grid: FieldGrid
) -> tuple[crystal.BranchTables, np.ndarray]:
    """The branch tables of `case` on `grid` about :data:`FRAME`, and the box."""
    tables = crystal.branch_tiles(
        case.medium,
        case.orientation,
        grid,
        case.space,
        frame=FRAME,
        thresholds=case.thresholds,
    )
    return tables, crystal.product_box(case.space, case.thresholds.product_margin)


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
    tables, box = _tables_and_box(case, grid)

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

FINE_LINE = LineGrid(300e-6, 64)
"""The 600 um line at 64 samples (spacing 9.4 um): one on which the driver launches
the variants' 75 um beam, tilted. On :func:`crystal_space`'s 16 samples the product
box cuts that beam's transverse spectrum, which the assembly zeroes silently and the
driver's launch refuses (its field then rings to the window's edge)."""

FINE_CARTESIAN = FreeGrid(205e-6, 37, 230e-6, 42)
"""A 37 x 42 plane at half-widths of 205 and 230 um: 1554 columns, neither count a
power of two, spacing 11.08 um in x and 10.95 um in y. ``n_x`` is odd, so the axis
lies between two nodes along x (and on a node along y). The driver launches
:data:`FINE_CARTESIAN_WAIST`'s two displaced, tilted beams on it within the default
launch budget: a removed share of 7.7e-11 of the band's norm (measured) under the
rounding share ``8 n_columns n_omega eps``, 3.56e-10."""

FINE_CARTESIAN_WAIST = 50e-6
"""The 1/e field radius of both beams on :data:`FINE_CARTESIAN`, m: 4.5 spacings."""

FINE_CARTESIAN_DISPLACEMENTS = ((17e-6, -14e-6), (-5e-6, 20e-6))
"""The centres ``(x, y)`` of the beams on :data:`FINE_CARTESIAN`, m, slow then fast:
more than a spacing from the axis on at least one axis, so that the field on the axis
is not the peak's."""

FINE_CARTESIAN_TILTS = ((1.5e3, -1.2e3), (-1e3, 0.8e3))
"""The centres ``(k_x, k_y)`` of the beams' transverse spectra on
:data:`FINE_CARTESIAN`, rad/m, slow then fast: a tenth of a column spacing
(``2 pi / 410 um`` and ``2 pi / 460 um``) at most, and apart on the two beams."""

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
    operator as ``Re D = -rate / 2`` (:func:`spectral_loss`); ``steps`` the count of
    uniform steps over :data:`LENGTH`. Every variant but the cutoff one is under
    :data:`KERR_TEST_THRESHOLDS`, so that a Kerr term and its absence share a product
    box.

    The absorbers' fields: ``absorber`` ``"temporal"`` adds
    :func:`temporal_absorber`, applied as ``scheme`` says (in-stage under
    ``"nonlinear"``, after each step under ``"split_step"``); ``collar`` puts the
    beam on :data:`COLLAR_LINE` or :data:`COLLAR_CARTESIAN` with a designed node
    collar; ``node_rate_peak`` (1/m) replaces the geometry's node rate by
    :func:`with_node_rate`'s; ``cutoff`` takes the off-mask configuration
    (:func:`crystal_case`), a crystal with no nonlinearity and
    :func:`edge_launch`'s state; ``schedule`` the step lengths (m, summing to
    :data:`LENGTH`) in place of ``steps`` uniform ones; ``node_chunk`` the node chunk
    of the rows that run the variant (``None``: theirs by default). A variant with
    any of these but ``schedule`` and ``node_chunk`` is launched by
    :func:`absorber_launch`, a pulse centred at ``delay`` (s) and a beam centred
    ``offset`` (m) along x from the first node, or by :func:`edge_launch` when it
    is ``cutoff``; neither takes ``phases``. ``cutoff_launch`` ``"pulse"`` launches
    the cutoff configuration with :func:`absorber_launch`'s pulse on every admitted
    sample of the box in place of :func:`edge_launch`'s few bins, so that its light
    walks at many rates. ``fine_line`` puts a line variant on :data:`FINE_LINE`,
    where the driver can launch its beam (:func:`make_crystal_simulation`), and
    ``fine_cartesian`` a Cartesian one on :data:`FINE_CARTESIAN`. ``waist`` is the
    beams' 1/e field radius, m (``None``: :data:`VARIANT_WAIST`'s, or
    :data:`WAIST` on a collar grid). ``displacements`` and ``tilts`` are the driver's
    two beams' own centres ``(x, y)`` (m) and transverse spectral centres
    ``(k_x, k_y)`` (rad/m), slow then fast (``None``: both centred, and both at
    ``tilt``); the assembled launch is one centred beam, so
    :func:`make_crystal_variant` refuses them and :func:`make_crystal_simulation`
    alone builds them.

    The request's fields, which leave the problem as it is (the variant without them
    builds the same problem object): ``stats`` the statistics the request names, with
    the half-open spectral ``windows`` (``(lo, hi)``, rad/s, ``lo <= omega < hi``)
    and ``regions`` (``(x_lo, x_hi, y_lo, y_hi)`` on the tables' stored ``q``, 1/m,
    ``x_lo <= q_x < x_hi`` and ``y_lo <= q_y < y_hi``) they need; ``monitor`` a
    boundary monitor in the request, built as the driver's default check builds one
    (:func:`variant_monitor`).
    """

    kind: CrystalKind
    chi3: float = 0.0
    quadratic: bool = True
    oversampling: int = 2
    phases: tuple[float, float] = (0.0, 0.0)
    tilt: tuple[float, float] = (0.0, 0.0)
    loss: float = 0.0
    steps: int = 8
    absorber: Literal["none", "temporal"] = "none"
    scheme: Literal["nonlinear", "split_step"] = "nonlinear"
    collar: bool = False
    delay: float = 0.0
    offset: float = 0.0
    schedule: tuple[float, ...] | None = None
    cutoff: bool = False
    node_rate_peak: float = 0.0
    node_chunk: int | None = None
    cutoff_launch: Literal["edge", "pulse"] = "edge"
    fine_line: bool = False
    fine_cartesian: bool = False
    waist: float | None = None
    displacements: tuple[tuple[float, float], tuple[float, float]] | None = None
    tilts: tuple[tuple[float, float], tuple[float, float]] | None = None
    stats: tuple[str, ...] = ()
    windows: tuple[tuple[float, float], ...] = ()
    regions: tuple[tuple[float, float, float, float], ...] = ()
    monitor: bool = False

    @property
    def grid(self) -> FieldGrid:
        """The field grid of this oversampling."""
        return OVERSAMPLED[self.oversampling]

    @property
    def space(self) -> PlaneWaveGrid | FreeGrid:
        """The transverse grid.

        The cutoff configuration's, a collar grid, the plane wave,
        :func:`crystal_space`'s line or :data:`FINE_LINE`, or the 9 x 12 plane or
        :data:`FINE_CARTESIAN`.
        """
        if self.fine_cartesian and (
            self.kind != "cartesian" or self.cutoff or self.collar
        ):
            msg = (
                "fine_cartesian chooses the plane's sampling: it needs kind "
                "'cartesian', no cutoff and no collar"
            )
            raise ValueError(msg)
        if self.cutoff:
            return crystal_case(self.kind, off_mask=True).space
        if self.collar:
            if self.kind == "plane_wave":
                msg = "the plane wave has no transverse nodes: it has no node collar"
                raise ValueError(msg)
            return COLLAR_LINE if self.kind == "line" else COLLAR_CARTESIAN
        if self.kind == "cartesian":
            return FINE_CARTESIAN if self.fine_cartesian else VARIANT_CARTESIAN
        if self.fine_line:
            if self.kind != "line":
                msg = "fine_line chooses the line's sampling: it needs kind 'line'"
                raise ValueError(msg)
            return FINE_LINE
        return crystal_space(self.kind)

    @property
    def step_lengths(self) -> tuple[float, ...]:
        """The schedule's step lengths, m: ``schedule``, or ``steps`` uniform ones.

        The uniform ones as ``FixedSchedule.uniform`` forms them, which differ from
        ``LENGTH / steps`` by its rounding.
        """
        return tuple(float(step) for step in _schedule(self).steps)

    @property
    def absorbing(self) -> bool:
        """Whether the variant has an absorber or the cutoff configuration's launch."""
        return (
            self.absorber != "none"
            or self.collar
            or self.cutoff
            or self.node_rate_peak != 0.0
        )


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


COLLAR_LINE = LineGrid(300e-6, 32, collar_fraction=1.5)
"""The collar rows' line: 32 nodes over 1.5 mm (x from -750 to 703 um, spacing 46.9
um), a 300 um half-width inside a collar of 1.5 times it, a designed node collar."""

COLLAR_CARTESIAN = FreeGrid(300e-6, 20, 320e-6, 22, collar_fraction=6.0)
"""The collar rows' plane: 20 x 22 nodes, ``n_x != n_y``, a designed node collar.

Its first node is the corner at (-2.1 mm, -2.24 mm). The collar rows launch the beam
there (no offset), where the collar's rate is non-zero on 431 of the 440 nodes and
0.99997 of the launch's energy lies on them."""

COLLAR_KAPPA = 1.3e4
""":data:`COLLAR_CARTESIAN`'s protected band, ``SpatialAbsorber(kappa=...)``, rad/m;
the line's absorber takes the band from the launch (``SpatialAbsorber()``)."""

TEMPORAL_DELAY = 6.0e-14
"""The temporal absorber rows' pulse centre, s: on the absorber's ramp."""

COLLAR_OFFSET = 700e-6
"""The collar rows' beam offset on :data:`COLLAR_LINE` from its first node, m.

The first node is at x = -750 um, so the beam is centred at x = -50 um, between the
collar's two sides (nodes with a non-zero rate at |x| >= 328 um): 3.49e-3 of the
launch's energy lies on the collar's nodes."""

LINE_TILT = (1.5e4, 0.0)
"""The absorber rows' transverse spectrum's centre on the line, ``(k_x, k_y)``,
rad/m."""

CARTESIAN_TILT = (6e3, -5e3)
"""The absorber rows' transverse spectrum's centre on the plane, ``(k_x, k_y)``,
rad/m."""

_NONUNIFORM_WEIGHTS = (1.0, 3.0, 2.0, 0.5, 1.5, 2.5, 1.0, 0.5)

NONUNIFORM_STEPS = tuple(
    float(step)
    for step in LENGTH * np.asarray(_NONUNIFORM_WEIGHTS) / sum(_NONUNIFORM_WEIGHTS)
)
"""Eight unequal step lengths over :data:`LENGTH`, m, in the ratio 1 : 3 : 2 : 0.5 :
1.5 : 2.5 : 1 : 0.5: no two consecutive steps equal."""

PLANE_WAVE_STEPS = 8
"""The plane wave's absorber rows' uniform step count.

The assembly admits :func:`temporal_absorber` in-stage on the plane wave at eight
steps and the reference's march is finite there: the fine rate peaks at 1260 1/m, so
the largest ``0.5 rate dz`` is 7.875e-3."""

NODE_RATE_PEAK = 2.0e3
"""The hand-built node rate's peak, 1/m (:func:`with_node_rate`)."""


def temporal_absorber(grid: FieldGrid) -> Absorber:
    """The absorber rows' temporal absorber: no spectral rate.

    The default design over a reference length of 1 cm, whose temporal power rate
    ramps up towards both window edges; its spectral rate zeroed, so that only the
    temporal absorber (in-stage or split) acts.
    """
    base = build_absorber(grid, boundary_length=1e-2)
    return dataclasses.replace(base, spectral_rate=np.zeros(grid.n_omega))


def _periodic_pulse(grid: FieldGrid, centre: float) -> np.ndarray:
    """``crystal_runs.periodic_pulse``: 10 fs at 1030 nm, peak 1e7 V/m, at `centre`."""
    # A local import: crystal_runs imports this module.
    from backends.crystal_runs import periodic_pulse  # noqa: PLC0415

    return periodic_pulse(grid, centre=centre, fwhm=10e-15, peak_field=1e7)


def absorber_launch(
    case: CrystalCase,
    grid: FieldGrid,
    *,
    delay: float,
    offset: float,
    tilt: tuple[float, float],
    waist: float,
) -> np.ndarray:
    """The absorber rows' launch, (n_columns, 2, n_omega), V/m, read-only.

    A 10 fs pulse of peak field 1e7 V/m at 1030 nm centred at `delay` (s) on branch 0
    (``crystal_runs.periodic_pulse``), and ``0.6 exp(0.4i)`` of it on branch 1. Its
    transverse spectrum is a Gaussian of 1/e field radius `waist` (m) centred at
    `tilt` (``(k_x, k_y)``, rad/m), times ``exp(-i k_x offset)``: in the internal
    convention, whose phase origin is the first node, the beam centred `offset` (m)
    along x from the first node, built in k as a phase ramp. The collar rows keep
    this geometry because the faults of their absorbers were first measured on it:
    on :data:`COLLAR_LINE` the ramp of :data:`COLLAR_OFFSET` centres the beam at
    x = -50 um. Zero off the mask and outside the product box. Not normalised to an
    energy.
    """
    space = case.space
    tables, box = _tables_and_box(case, grid)
    temporal = _periodic_pulse(grid, delay)
    if isinstance(space, PlaneWaveGrid):
        transverse = np.ones(1, complex)
    else:
        k_x, k_y = np.asarray(space.k_x), np.asarray(space.k_y)
        k_squared = np.add.outer((k_y - tilt[1]) ** 2, (k_x - tilt[0]) ** 2)
        shift = np.exp(-1j * k_x * offset)[None, :] * np.ones_like(k_y)[:, None]
        transverse = (np.exp(-k_squared * waist**2 / 4.0) * shift).ravel()
    launch = np.zeros((transverse.size, 2, grid.n_omega), complex)
    launch[:, 0] = transverse[:, None] * temporal
    launch[:, 1] = 0.6 * cmath.exp(0.4j) * launch[:, 0]
    launch = np.where((tables.admitted & box[:, None])[:, None, :], launch, 0.0)
    launch.setflags(write=False)
    return launch


def edge_launch(
    tables: crystal.BranchTables, box: np.ndarray, grid: FieldGrid
) -> np.ndarray:
    """The cutoff rows' launch, (n_columns, 2, n_omega), V/m, read-only.

    On the mask, in the product box, one bin above an in-band sample off the mask and
    the two bins above that one while they stay on the mask: seeded normal values
    (seed 7) of 1e7 V/m on branch 0 and, rotated by 0.9 rad, on branch 1. So that the
    first step moves content off the mask, where a mask that is missed or misplaced
    leaves it.
    """
    admitted = np.asarray(tables.admitted)
    off = np.asarray(grid.active_mask) & ~admitted
    below = np.zeros_like(off)
    below[:, 1:] = off[:, :-1]
    selection = admitted & below & box[:, None]
    for shift in (1, 2):
        selection[:, shift:] |= selection[:, :-shift] & admitted[:, shift:]
    rng = np.random.default_rng(7)
    values = rng.standard_normal((*admitted.shape, 2)) * 1e7
    launch = np.zeros((admitted.shape[0], 2, grid.n_omega), complex)
    launch[:, 0] = np.where(selection, values[..., 0], 0.0)
    launch[:, 1] = np.where(selection, values[..., 1] * cmath.exp(0.9j), 0.0)
    launch.setflags(write=False)
    return launch


def with_node_rate(problem: PropagationProblem, peak: float) -> PropagationProblem:
    """The problem with the node rate ``peak (i / (n - 1))^2`` (1/m) at node ``i``.

    In place of the geometry's ``absorber_rate``: a hand-built rate, no design, so
    that a grid whose collar the assembly would not design (the cutoff line's) has
    an in-stage node term whose content off the mask is not zero.
    """
    geometry = problem.transform.geometry
    assert geometry is not None, "the plane wave has no nodes"
    n = geometry.absorber_rate.size
    rate = peak * (np.arange(n) / (n - 1.0)) ** 2
    rate.setflags(write=False)
    transform = dataclasses.replace(
        problem.transform, geometry=dataclasses.replace(geometry, absorber_rate=rate)
    )
    route = dataclasses.replace(problem.route, transform=transform)
    return dataclasses.replace(problem, route=route)


def _variant_case(variant: CrystalVariant) -> CrystalCase:
    """The variant's configuration: the cutoff one, or the variants' crystal."""
    if variant.cutoff:
        if variant.quadratic or variant.chi3:
            msg = "the cutoff configuration's crystal has no nonlinearity"
            raise ValueError(msg)
        off_mask = crystal_case(variant.kind, off_mask=True)
        return dataclasses.replace(off_mask, medium=uniaxial_medium(1.6, 1.5))
    if variant.waist is not None:
        waist = variant.waist
    else:
        waist = WAIST if variant.collar else VARIANT_WAIST[variant.kind]
    return CrystalCase(
        variant.space,
        generic_medium(variant.chi3 or None, quadratic=variant.quadratic),
        ORIENTATION,
        KERR_TEST_THRESHOLDS,
        waist,
        LAUNCH_ENERGY[variant.kind],
    )


def _variant_launch(variant: CrystalVariant, case: CrystalCase) -> np.ndarray:
    """The variant's launch: the Gaussian, :func:`absorber_launch` or the edge one."""
    grid = variant.grid
    if not variant.absorbing:
        amplitudes = tuple(
            amplitude * cmath.exp(1j * phase)
            for amplitude, phase in zip(BRANCH_AMPLITUDES, variant.phases, strict=True)
        )
        return _gaussian_launch(case, grid, amplitudes, variant.tilt)
    if variant.phases != (0.0, 0.0):
        msg = "an absorber variant's launch has fixed branch phases: phases must be 0"
        raise ValueError(msg)
    if not variant.cutoff or variant.cutoff_launch == "pulse":
        return absorber_launch(
            case,
            grid,
            delay=variant.delay,
            offset=variant.offset,
            tilt=variant.tilt,
            waist=case.waist,
        )
    return edge_launch(*_tables_and_box(case, grid), grid)


def _variant_spatial_absorber(variant: CrystalVariant) -> SpatialAbsorber | None:
    """The collar's spatial absorber: the launch's band on the line, a set one else."""
    if not variant.collar:
        return None
    return (
        SpatialAbsorber()
        if variant.kind == "line"
        else SpatialAbsorber(kappa=COLLAR_KAPPA)
    )


@functools.cache
def make_crystal_variant(variant: CrystalVariant) -> Translation:
    """Assemble a variant over :data:`LENGTH` on its fixed steps, built once.

    :func:`make_crystal_problem`'s assembly with the variant's crystal, grid, launch,
    loss, absorbers and schedule. The problem is shared: it is read-only throughout.
    A variant whose request names statistics or a monitor shares the problem object
    of the same variant without them, and carries a request of its own
    (:func:`_observed`).
    """
    bare = dataclasses.replace(variant, stats=(), windows=(), regions=(), monitor=False)
    if bare != variant:
        return _observed(variant, make_crystal_variant(bare))
    if variant.displacements is not None or variant.tilts is not None:
        msg = (
            "the assembled launch is one centred beam at one tilt: a variant with its "
            "beams' own displacements or tilts is built by make_crystal_simulation"
        )
        raise ValueError(msg)
    if variant.cutoff_launch != "edge" and not variant.cutoff:
        msg = "cutoff_launch chooses the cutoff configuration's launch: it needs cutoff"
        raise ValueError(msg)
    if variant.kind == "plane_wave" and variant.tilt != (0.0, 0.0):
        msg = "the plane wave has one column at q = 0: it cannot be tilted"
        raise ValueError(msg)
    if variant.loss and variant.absorber != "none":
        msg = "a variant has a spectral loss or an absorber, not both: loss must be 0"
        raise ValueError(msg)
    if variant.node_rate_peak and variant.collar:
        msg = (
            "a hand-built node rate replaces a designed collar's: node_rate_peak "
            "needs collar=False"
        )
        raise ValueError(msg)
    case = _variant_case(variant)
    grid = variant.grid
    absorber = variant_absorber(variant)
    first = LENGTH / variant.steps if variant.schedule is None else variant.schedule[0]
    problem, request = assemble_crystal(
        grid,
        case.space,
        case.medium,
        case.orientation,
        _variant_launch(variant, case),
        frame=FRAME,
        thresholds=case.thresholds,
        controller=PIController(rtol=1e-8, atol=1e-14),
        save_planes=[LENGTH],
        dz_max=LENGTH,
        dz_init=first,
        schedule=_schedule(variant),
        absorber=absorber,
        absorber_scheme=variant.scheme,
        spatial_absorber=_variant_spatial_absorber(variant),
    )
    if variant.node_rate_peak:
        problem = with_node_rate(problem, variant.node_rate_peak)
    return Translation(problem, request)


def variant_absorber(variant: CrystalVariant) -> Absorber | None:
    """The variant's absorber: the temporal one, a spectral loss, or none."""
    if variant.absorber == "temporal":
        return temporal_absorber(variant.grid)
    return spectral_loss(variant.grid, variant.loss) if variant.loss else None


def variant_stats(variant: CrystalVariant) -> StatsSpec:
    """The statistics the variant's request names, with its windows and regions.

    Windows ``(lo, hi)`` in rad/s, half-open in ``omega``; regions
    ``(x_lo, x_hi, y_lo, y_hi)`` half-open boxes, which the crystal route reads on
    its tables' stored ``q`` (1/m), not on ``k``.
    """
    return StatsSpec(
        names=variant.stats,
        energy_windows=np.array(variant.windows, dtype=float).reshape(-1, 2),
        spectral_regions=np.array(variant.regions, dtype=float).reshape(-1, 4),
    )


ABSORBER_CHECK = BoundaryCheck(budget=1.0)
"""The boundary check of an absorber variant's monitor: the default's guards (5 % of
the window at each edge), so the default's weights, with a budget of one, above
which no square root of a share can lie, so that it never warns or stops.

The absorber variants put their pulse on the absorber's ramp, in the guard: the
default check refuses their launch (measured: 0.155 to 0.156 of the energy in the
guards on the split rows, above ``(10 budget)^2 = 1e-4``), and their absorbers
remove several per cent of the energy, which it warns of. Their monitor is compared,
not its alarms."""


def monitor_check(variant: CrystalVariant) -> BoundaryCheck:
    """The check of the variant's monitor: :data:`ABSORBER_CHECK` with an absorber or
    the cutoff launch, :data:`~solprop.monitor.DEFAULT_BOUNDARY_CHECK` otherwise."""
    return ABSORBER_CHECK if variant.absorbing else DEFAULT_BOUNDARY_CHECK


def variant_monitor(
    variant: CrystalVariant, problem: PropagationProblem
) -> BoundaryMonitor:
    """A boundary monitor for the variant's problem, as the driver builds one.

    ``BoundaryMonitor.build`` under :func:`monitor_check`, reading with
    ``driver.routes.crystal.monitor_columns`` (the tables' column weights), the
    temporal absorber's coarse power rate (1/m) when the variant has one, and split
    when that absorber acts after each step: what ``Simulation._boundary_monitor``
    builds for a crystal run on a field grid under that check.
    """
    absorber = variant_absorber(variant)
    rate = (
        None
        if absorber is None or not np.any(absorber.temporal_rate)
        else absorber.temporal_rate
    )
    return BoundaryMonitor.build(
        variant.grid,
        rate,
        monitor_check(variant),
        columns=monitor_columns(problem),
        split=rate is not None and variant.scheme == "split_step",
    )


def _observed(variant: CrystalVariant, bare: Translation) -> Translation:
    """The bare variant's problem with the variant's statistics and monitor asked for.

    The problem object is the bare variant's own; the request is described afresh
    from its stepper with :func:`variant_stats` and, with ``monitor``,
    :func:`variant_monitor`, and validated against the problem.
    """
    problem, request = bare
    monitor = variant_monitor(variant, problem) if variant.monitor else None
    request = describe_run(
        request.stepper, stats=variant_stats(variant), monitor=monitor
    )
    validate_run(problem, request)
    return Translation(problem, request)


def make_crystal_simulation(case: CrystalVariant) -> Simulation:
    """Build the variant's run through ``Simulation.from_crystal``, uncached.

    The driver's own translation, so another problem than :func:`make_crystal_variant`
    assembles: the same grid, transverse grid, crystal, thresholds, frame, schedule
    and absorbers (none stated as ``False``, so that the driver adds none of its
    defaults), and a launch of two beams, one on each branch (``slow`` then ``fast``),
    each a Gaussian pulse of the assembled launch's shape (the variants' 29 fs, or
    the absorber launch's 10 fs at ``delay``), phase and that branch's equal-flux
    energy in the assembled launch, on a line or Cartesian grid a Gaussian beam of
    the variant's waist tilted to put its transverse spectrum's centre near the
    variant's ``tilt``. The settings: ``backend="numpy_ref"``, the variants'
    controller, the request's statistics (:func:`variant_stats`), and with
    ``monitor`` the check :func:`monitor_check` names, so that the run has the
    driver's own monitor (none without); ``mask_warning=None``; the default launch
    budget (the 64-sample line's launch loses 7.9e-16 of the band's norm to the
    mask, measured; the 16-sample line's loses 4.8e-2, which the driver refuses).
    The cutoff configuration, a hand-built node rate and a beam offset are refused.

    With ``displacements`` or ``tilts`` each beam takes its own centre and its own
    tilt, and no problem is assembled: the branches' energies are the assembled
    Gaussian launch's split, one envelope at :data:`BRANCH_AMPLITUDES`, so each holds
    its amplitude's square's share of the case's energy. An absorber's launch, of
    other shape, and the plane wave, which has no beam to place, are refused with
    them.
    """
    beams = case.displacements is not None or case.tilts is not None
    if case.cutoff or case.node_rate_peak or case.offset:
        msg = (
            "make_crystal_simulation builds a beam the driver can launch: no cutoff "
            "configuration, node_rate_peak or offset"
        )
        raise ValueError(msg)
    if beams and (case.absorbing or case.kind == "plane_wave"):
        msg = (
            "the beams' own displacements or tilts need a Gaussian beam on a line or "
            "a plane: no absorber's launch and no plane wave"
        )
        raise ValueError(msg)
    grid = case.grid
    medium_case = _variant_case(case)
    if beams:
        squares = [abs(amplitude) ** 2 for amplitude in BRANCH_AMPLITUDES]
        energies = [medium_case.energy * one / math.fsum(squares) for one in squares]
    else:
        launch = np.asarray(make_crystal_variant(case).problem.initial.field0)
        weights = np.asarray(case.space.spectral_weights)[:, None] * energy_weights(
            grid.n_omega, grid.dt, kind="field"
        )
        energies = [
            0.5 * EPS0 * C * math.fsum((weights * np.abs(launch[:, j]) ** 2).ravel())
            for j in (0, 1)
        ]
    if case.absorbing:
        fwhm, delay, phases = 10e-15, case.delay, (0.0, 0.4)
    else:
        fwhm = 2.0 * math.sqrt(2.0 * math.log(2.0)) / SPECTRAL_WIDTH
        delay, phases = 0.0, case.phases
    centre = 2.0 * math.pi * MEDIUM_INDEX_ORDINARY / WAVELENGTH
    tilts = (case.tilt, case.tilt) if case.tilts is None else case.tilts
    centres = ((0.0, 0.0),) * 2 if case.displacements is None else case.displacements
    members = []
    for branch, label in enumerate(("slow", "fast")):
        pulse = GaussianPulse(
            wavelength=WAVELENGTH,
            fwhm=fwhm,
            energy=energies[branch],
            t0=delay,
            phases=(phases[branch],),
        )
        tilt = (
            math.atan(-tilts[branch][0] / centre),
            math.atan(-tilts[branch][1] / centre),
        )
        beam = (
            pulse
            if case.kind == "plane_wave"
            else SpatialPulse(
                pulse, medium_case.waist, tilt=tilt, displacement=centres[branch]
            )
        )
        members.append(CrystalLaunch.branch(label, beam))
    absorber = variant_absorber(case)
    spatial = _variant_spatial_absorber(case)
    schedule = _schedule(case)
    return Simulation.from_crystal(
        grid,
        case.space,
        medium_case.medium,
        medium_case.orientation,
        members[0] + members[1],
        thresholds=medium_case.thresholds,
        settings=SimulationSettings(
            backend="numpy_ref",
            controller=PIController(rtol=1e-8, atol=1e-14),
            schedule=schedule,
            save_planes=[LENGTH],
            dz_init=float(schedule.steps[0]),
            dz_max=LENGTH,
            stats=variant_stats(case),
        ),
        mask_warning=None,
        frame=FRAME,
        absorber=False if absorber is None else absorber,
        absorber_scheme=case.scheme if case.absorber == "temporal" else None,
        spatial_absorber=False if spatial is None else spatial,
        boundary_check=monitor_check(case) if case.monitor else None,
    )


def _schedule(variant: CrystalVariant) -> FixedSchedule:
    """The variant's schedule: uniform as before, or its step lengths."""
    if variant.schedule is None:
        return FixedSchedule.uniform(0.0, LENGTH, LENGTH / variant.steps)
    return FixedSchedule(np.asarray(variant.schedule))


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


def with_launch_limit(problem: PropagationProblem, factor: float) -> PropagationProblem:
    """The split problem with its crossing's launch limit multiplied by `factor`.

    ``problem.split_crossing`` replaced with its ``launch_limit`` (m) times `factor`,
    as :func:`with_tables` replaces a table: no design. Assembly clamps an adaptive
    run's steps to the launch limit and refuses a fixed schedule whose longest step
    exceeds it, and the monitor's cap, read from the state's occupancy at each check,
    is never below it on these fixtures (measured along the adaptive runs of every
    split variant with a monitor): the launch limit binds, never the cap. Raised, it
    no longer does, and the monitor's cap is the binding one.
    """
    crossing = problem.split_crossing
    assert crossing is not None, "the problem has no split crossing"
    raised = dataclasses.replace(crossing, launch_limit=crossing.launch_limit * factor)
    return dataclasses.replace(problem, split_crossing=raised)
