# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""A crystal run's branch tables on its grid, built in tiles (SEP 8 sections 6.3, 6.4).

The tables are compared with the crystal package's own functions called sample by
sample (``forward_branches`` and ``apply_gauge`` at the physical ``q``): a table solved
at the wrong sign of ``q``, or in the wrong column or bin, differs by more than 1e-3.

Tolerances. The batched table against a sample solved alone is a fast path against
the general one (``docs/dev/testing.md`` section 3), compared within each sample's
eigensolver rounding, about 2.4e-12 of the field. The tables built in tiles of
different sizes are compared exactly: tile independence bit for bit is a stated
property of ``branch_tiles``. The angle bound of the degeneracy cone: an admitted
sample's root exceeds the cutoff as an eigenvalue of ``K``, and the Ritz root the
table returns differs from it by a few roundings of ``||K||``, about 1e-15 relative,
which moves ``arccos(k_z / |k|)`` by far less than the 1e-12 rad allowed.

Thresholds. Every threshold is a test value: SEP 8 Appendix E sets none yet.
"""

import dataclasses
import gc
import math
import re
import threading
import tracemalloc

import numpy as np
import pytest

from backends.crystal_cases import FRAME as CASE_FRAME
from backends.crystal_cases import GRID as CASE_GRID
from backends.crystal_cases import make_crystal_problem
from bounds import EPS, assert_within, gamma
from builders import (
    biaxial_medium,
    polynomial_index,
    scaled_berreman,
    uniaxial_medium,
)
from crystal_route_cases import box_of_columns
from runtime_types import unchecked
from solprop import _process
from solprop.constants import EPS0, C
from solprop.crystal import (
    BRANCH_BELOW_CUTOFF,
    BRANCH_CROWDED,
    BRANCH_EVANESCENT,
    CrystalFrame,
    CrystalMedium,
    CrystalOrientation,
    CrystalThresholds,
    apply_gauge,
    check_no_degeneracy,
    forward_branches,
    laboratory_permittivity,
    masked_branches,
    optic_axes,
    source_map,
)
from solprop.driver.routes.crystal import cone_report, cutoff_fraction_for_angle
from solprop.exceptions import (
    CrystalError,
    DriverError,
    SignAmbiguityError,
    TranslationError,
)
from solprop.grid import FieldGrid, FreeGrid, LineGrid, PlaneWaveGrid
from solprop.translate import crystal
from solprop.translate.linop import LinearOperator, delta_phi
from solprop.translate.responses import compile_responses

# Test values (SEP 8 Appendix E sets none). On the 300 um grid the degeneracy cone is
# about 0.04 rad, so every sample there is far inside the mask and the sign bound.
_THRESHOLDS = CrystalThresholds(
    cutoff_fraction=0.05,
    separation_margin=1e-3,
    angular_margin=0.05,
    birefringence_tolerance=1e-4,
    n_band_samples=16,
    anchor_tolerance=1e-3,
    sign_bound=0.5,
    product_margin=0.5,
)

_GRID = FieldGrid.from_limits(1e-3, 1e-6, (5e-7, 2e-6), 1e-13)
"""256 time samples; active band about 0.45 to 4 um, inside the test indices' range."""

_ACTIVE = np.flatnonzero(_GRID.active_mask)
_OMEGA_LOW = float(_GRID.omega[_ACTIVE].min())
_OMEGA_HIGH = float(_GRID.omega[_ACTIVE].max())

_SPACE = FreeGrid(3e-4, 16, 3e-4, 8)
"""The 16 x 8 Cartesian grid at 300 um: x spacing 37.5 um, y spacing 75 um."""

_FRAME = CrystalFrame.direct(5.4e-9)

_BIAXIAL = biaxial_medium(1.5, 1.6, 1.7)

_TILTED = CrystalOrientation.from_wave_normal(0.6, 0.4, 0.3)
"""No principal axis in a laboratory plane, so ``F_E(q) != F_E(-q)``.

Its optic axes lie 0.35 and 1.40 rad from laboratory z, far outside the 300 um
grid's cone and margin.
"""

_ROUNDING_ANGLE = 1e-12
"""rad: the Ritz root's rounding against the eigenvalue the cutoff compares."""


def _tables(
    medium: CrystalMedium,
    orientation: CrystalOrientation,
    space: FreeGrid | PlaneWaveGrid = _SPACE,
    thresholds: CrystalThresholds = _THRESHOLDS,
) -> crystal.BranchTables:
    return crystal.branch_tiles(
        medium, orientation, _GRID, space, frame=_FRAME, thresholds=thresholds
    )


def _cone(
    medium: CrystalMedium,
    space: FreeGrid | PlaneWaveGrid,
    thresholds: CrystalThresholds = _THRESHOLDS,
) -> float:
    return crystal.degeneracy_cone(
        medium,
        _TILTED,
        space,
        omega_bins=_GRID.omega[_ACTIVE],
        thresholds=thresholds,
    )


def _line_angle(direction: np.ndarray, line: np.ndarray) -> float:
    """The angle between a direction and a line (an optic axis has no sign), rad."""
    sine = float(np.linalg.norm(np.cross(direction, line)))
    return math.atan2(sine, abs(float(direction @ line)))


def _solve(permittivity: np.ndarray, omega, k_x, k_y):
    """The forward branches of the samples given, of the separation margin's tests."""
    return forward_branches(
        permittivity,
        np.asarray(omega),
        np.asarray(k_x),
        np.asarray(k_y),
        separation_margin=_THRESHOLDS.separation_margin,
    )


def _branch_rounding(
    permittivity: np.ndarray,
    omega: np.ndarray,
    q: tuple[float, float] | tuple[np.ndarray, np.ndarray],
) -> np.ndarray:
    """The rounding bound of one branch field at each bin, relative to its size.

    `q` is one wavevector for every bin, or one for each.

    ``gamma(64)`` times ``cond(V) ||K|| / (omega / c)`` of the scaled Berreman
    eigenproblem (the flux normalisation's bound, as the branches' own tests take
    it), times ``||K|| / gap`` for one branch's field near the other's root.
    """
    k_x, k_y = np.full(omega.shape, q[0]), np.full(omega.shape, q[1])
    scaled, _ = scaled_berreman(permittivity, omega, k_x, k_y)
    _, vectors = np.linalg.eig(scaled)
    norm = np.linalg.norm(scaled, 2, axis=(-2, -1))
    roots = _solve(permittivity, omega, k_x, k_y).k_z
    gap = np.abs(roots[:, 0] - roots[:, 1])
    conditioning = np.linalg.cond(vectors) * norm * C / omega
    return gamma(64) * conditioning * np.maximum(1.0, norm / gap)


def test_columns_are_solved_at_minus_the_stored_wavevector():
    # SEP 8 section 6.4: the stored axis k^(s) is the internal convention's, so
    # column c holds the table at q = -k^(s)_c, never +k^(s)_c, the Nyquist column
    # (stored -pi/dx, solved at +pi/dx) included. The batched table and each sample
    # solved and gauged alone are a fast path and the general one (docs/dev/testing.md
    # section 3), compared within the sample's eigensolver rounding (_branch_rounding:
    # 2.3e-12 to 2.4e-12 of the field here), far below the 1e-3 by which the table at
    # +k^(s) differs.
    k_x, k_y = _SPACE.k_x, _SPACE.k_y
    nyquist = 8  # fftfreq(16)[8] = -0.5: the stored -pi/dx
    assert k_x[nyquist] == -math.pi / (2 * 3e-4 / 16)
    picks = [(1, 0), (nyquist, 0), (3, 2), (nyquist, 4), (13, 5)]  # (i_x, i_y)
    tables = _tables(_BIAXIAL, _TILTED)
    omega = _GRID.omega[_ACTIVE]
    permittivity = _BIAXIAL.permittivity_lab(omega, _TILTED)
    at_anchor = int(np.flatnonzero(tables.anchor_bin == _ACTIVE)[0])
    anchor = _solve(permittivity[at_anchor], omega[at_anchor], 0.0, 0.0)

    def gauged(position: int, q: tuple[float, float]) -> np.ndarray:
        alone = _solve(permittivity[position], omega[position], *q)
        return apply_gauge(
            alone,
            anchor,
            anchor_tolerance=_THRESHOLDS.anchor_tolerance,
            sign_bound=_THRESHOLDS.sign_bound,
        ).electric

    for i_x, i_y in picks:
        column = i_x + 16 * i_y  # x fastest
        q = (0.0 - k_x[i_x], 0.0 - k_y[i_y])
        rounding = _branch_rounding(permittivity, omega, q)
        assert np.max(rounding) < 1e-11
        for position, bin_ in enumerate(_ACTIVE.tolist()):
            assert_within(
                tables.field_map[column, :, :, bin_],
                gauged(position, q),
                float(rounding[position]),
                what=f"column {column}, bin {bin_}",
            )
        # The test bites at every pick: the table at +k^(s) differs by more than
        # 1e-3 (measured 6.8e-3 at the smallest, column 1, to 5.9e-2 at the corner)
        # at the lowest bin, the largest |q| / k, where the two differ most.
        wrong = gauged(0, (k_x[i_x], k_y[i_y]))
        low = int(_ACTIVE[0])
        assert np.max(np.abs(tables.field_map[column, :, :, low] - wrong)) > 1e-3

    q_x, q_y = crystal.crystal_columns(_SPACE)
    assert q_x[nyquist] == math.pi / (2 * 3e-4 / 16)
    # 0.0 - 0.0 is +0.0: the anchor column carries no negative zero.
    assert math.copysign(1.0, q_x[0]) == 1.0 and math.copysign(1.0, q_y[0]) == 1.0
    for axis in crystal.crystal_columns(PlaneWaveGrid()):
        assert np.array_equal(axis, [0.0]) and math.copysign(1.0, axis[0]) == 1.0


# The off-mask grid reaches evanescence, so the degeneracy cone is the mask's,
# arccos(f_c / n_hi). Its test values follow from three constraints of the sections
# cited: an optic axis outside cone + margin (here the axis lies along laboratory x,
# pi/2 from z, so arccos(f_c / n_hi) + 0.05 < pi/2 needs f_c > 1.6 sin 0.05); every
# admitted p-polarised field within arccos(sign_bound) of the anchor's (section 6.3
# part 4: a field tilted with its wave normal by theta has a cosine of about cos
# theta, so f_c / n_hi > 0.5); and a crowded band f_c < k_z / (omega / c) <
# margin / 2 between the cutoff and evanescence (the roots are +-k_z here).
_WIDE = dataclasses.replace(_THRESHOLDS, cutoff_fraction=1.0, separation_margin=2.4)
_WIDE_SPACE = FreeGrid(2.5e-6, 16, 2.5e-6, 8)
"""Corner 1.1e7 rad/m against n_lo omega_low / c of about 2.4e6 rad/m."""

_ALONG_X = CrystalOrientation.from_wave_normal(math.pi / 2, 0.0)
"""The uniaxial optic axis (principal axis 3) along laboratory x."""


def _reasons(
    medium: CrystalMedium,
    orientation: CrystalOrientation,
    space: FreeGrid,
    thresholds: CrystalThresholds,
) -> np.ndarray:
    """Each active sample's mask reason, solved by the crystal package directly."""
    q_x = 0.0 - np.tile(space.k_x, space.n_y)
    q_y = 0.0 - np.repeat(space.k_y, space.n_x)
    omega = _GRID.omega[_ACTIVE]
    shape = (q_x.size, omega.size)
    return masked_branches(
        np.broadcast_to(medium.permittivity_lab(omega, orientation), (*shape, 3, 3)),
        np.broadcast_to(omega, shape),
        np.broadcast_to(q_x[:, None], shape),
        np.broadcast_to(q_y[:, None], shape),
        separation_margin=thresholds.separation_margin,
        cutoff_fraction=thresholds.cutoff_fraction,
    ).reason


def test_off_mask_samples_carry_no_field():
    # SEP 8 section 4.5: off M (each of the three reasons) and
    # outside the active band, F_E and k_z are exactly 0 and the sample is not
    # admitted.
    medium = uniaxial_medium(1.6, 1.5)
    corner = math.hypot(
        np.max(np.abs(_WIDE_SPACE.k_x)), np.max(np.abs(_WIDE_SPACE.k_y))
    )
    assert corner > 1.6 * _OMEGA_LOW / C
    tables = _tables(medium, _ALONG_X, _WIDE_SPACE, _WIDE)
    reasons = _reasons(medium, _ALONG_X, _WIDE_SPACE, _WIDE)
    for reason in (BRANCH_EVANESCENT, BRANCH_BELOW_CUTOFF, BRANCH_CROWDED):
        assert np.any(reasons == reason), reason

    active_field = tables.field_map[..., _ACTIVE]
    active_roots = tables.k_z[..., _ACTIVE]
    off = reasons != 0
    assert np.array_equal(tables.admitted[:, _ACTIVE], ~off)
    assert np.all(np.moveaxis(active_field, -1, 1)[off] == 0.0)
    assert np.all(np.moveaxis(active_roots, -1, 1)[off] == 0.0)
    # Every admitted sample carries a field.
    assert np.all(np.linalg.norm(np.moveaxis(active_field, -1, 1)[~off], axis=1) > 0)

    inactive = ~_GRID.active_mask
    assert np.all(tables.field_map[..., inactive] == 0.0)
    assert np.all(tables.k_z[..., inactive] == 0.0)
    assert not np.any(tables.admitted[:, inactive])
    for name in ("field_map", "admitted", "k_z"):
        assert not getattr(tables, name).flags.writeable, name


def test_tables_do_not_depend_on_the_tile_size(monkeypatch):
    # SEP 8 section 6.8 (tables built in bounded tiles): on the off-mask grid, whose
    # samples are off the mask for each of the three reasons, tiles of three columns
    # (which do not divide the 128 columns) give the tables of one tile, bit for bit:
    # field map, roots, mask and anchor. Exactness is the property branch_tiles
    # states; it has been observed on macOS arm64 only.
    medium = uniaxial_medium(1.6, 1.5)
    reference = _tables(medium, _ALONG_X, _WIDE_SPACE, _WIDE)
    monkeypatch.setattr(crystal, "TILE_SAMPLES", 3 * _ACTIVE.size)
    tiled = _tables(medium, _ALONG_X, _WIDE_SPACE, _WIDE)
    for name in ("field_map", "admitted", "k_z"):
        assert np.array_equal(getattr(tiled, name), getattr(reference, name)), name
    assert tiled.anchor_bin == reference.anchor_bin
    assert not np.all(reference.admitted[:, _ACTIVE])  # samples off the mask


def test_tables_do_not_depend_on_the_thread_count(monkeypatch):
    # The tiles write their own columns and no others, so four threads give the tables
    # of one. The fields and roots are matched floating-point computations
    # (docs/dev/testing.md section 3, class R), compared within each sample's
    # eigensolver rounding (_branch_rounding); the mask, the zeros off it and the
    # anchor are structural, so exact. The size from which the tiles thread is lifted
    # for the test.
    medium = uniaxial_medium(1.6, 1.5)
    monkeypatch.setattr(crystal, "TILE_SAMPLES", 3 * _ACTIVE.size)
    monkeypatch.setattr(_process, "PARALLEL_BYTES", 0)
    solve, solvers = crystal._solve_tile, set()
    # The first tile of each thread's run waits for another thread's.
    gate, claim = threading.Barrier(2, timeout=30), threading.Lock()

    def traced(*args, **kwargs):
        # The lock lets two threads claim a place, never three; none waits holding it.
        with claim:
            first = threading.get_ident() not in solvers and len(solvers) < 2
            if first:
                solvers.add(threading.get_ident())
        if first:
            gate.wait()
        return solve(*args, **kwargs)

    def budget(threads):
        # Set here, not read from the machine, which may allow one CPU only.
        fixed = _process.ThreadBudget(threads, "test")
        monkeypatch.setattr(_process, "thread_budget", lambda: fixed)

    budget(1)
    reference = _tables(medium, _ALONG_X, _WIDE_SPACE, _WIDE)
    budget(4)
    monkeypatch.setattr(crystal, "_solve_tile", traced)
    threaded = _tables(medium, _ALONG_X, _WIDE_SPACE, _WIDE)
    assert len(solvers) == 2
    assert threaded.anchor_bin == reference.anchor_bin
    assert np.array_equal(threaded.admitted, reference.admitted)
    column, bin_ = np.nonzero(reference.admitted)
    assert column.size > 0
    off = ~reference.admitted
    for tables in (threaded, reference):
        assert np.all(np.moveaxis(tables.field_map, -1, 1)[off] == 0.0)
        assert np.all(np.moveaxis(tables.k_z, -1, 1)[off] == 0.0)

    omega = _GRID.omega[bin_]
    q_x, q_y = crystal.crystal_columns(_WIDE_SPACE)
    rounding = _branch_rounding(
        medium.permittivity_lab(omega, _ALONG_X), omega, (q_x[column], q_y[column])
    )
    # 1.2e-12 to 1.7e-12 here, set by the eigenproblem's conditioning alone.
    assert np.max(rounding) < 1e-11
    field = reference.field_map[column, :, :, bin_]
    assert_within(
        threaded.field_map[column, :, :, bin_],
        field,
        (rounding * np.linalg.norm(field, axis=(1, 2)))[:, None, None],
        what="field_map",
        elementwise=True,
    )
    # The roots are the eigenvalues, so their rounding is absolute in omega / c.
    assert_within(
        threaded.k_z[column, :, bin_],
        reference.k_z[column, :, bin_],
        (rounding * omega / C)[:, None],
        what="k_z",
        elementwise=True,
    )


def test_degeneracy_is_checked_before_any_branch_is_solved(monkeypatch):
    # SEP 8 section 6.3 part 1: the degeneracy check runs over the band and cone
    # before any branch is solved; a biaxial crystal with an optic axis 0.02 rad from
    # laboratory z, inside the 300 um grid's cone of about 0.04 rad, is refused.
    axes = optic_axes(_BIAXIAL.principal_permittivity(np.array(_OMEGA_LOW)))
    tilt = math.atan2(axes[0][0], axes[0][2]) + 0.02  # in the 1-3 plane
    orientation = CrystalOrientation.from_wave_normal(tilt, 0.0)
    assert _line_angle(orientation.rotation[2], axes[0]) < _cone(_BIAXIAL, _SPACE)

    solved = []

    def spy(*args, **kwargs):
        solved.append(args)
        raise AssertionError("a branch was solved")  # pragma: no cover - must not run

    monkeypatch.setattr(crystal, "masked_branches", spy)
    monkeypatch.setattr(crystal, "forward_branches", spy)
    with pytest.raises(CrystalError, match="an optic axis"):
        _tables(_BIAXIAL, orientation)
    assert solved == []


def test_degeneracy_cone_bounds_every_admitted_wave_normal():
    # SEP 8 section 4.5 (the domain of the degeneracy check): every admitted wave
    # normal of the grid, inside and outside the product box, lies within the cone.
    # On the 300 um grid the grid's term bounds it; on the off-mask grid, the mask's.
    # The grid's term is nearly reached at the corner column and lowest bin, short of
    # it by the corner branches' indices against n_lo (about 1.55 against 1.5); the
    # mask's is not reached here, as the crowded band takes the samples between f_c
    # and margin / 2 (arccos(1.2 / 1.6) = 0.72 rad, 0.8 of the cone).
    cases = (
        (_BIAXIAL, _TILTED, _SPACE, _THRESHOLDS, 0.95),
        (uniaxial_medium(1.6, 1.5), _ALONG_X, _WIDE_SPACE, _WIDE, 0.7),
    )
    for medium, orientation, space, thresholds, reached in cases:
        cone = _cone(medium, space, thresholds)
        tables = _tables(medium, orientation, space, thresholds)
        q_x, q_y = crystal.crystal_columns(space)
        admitted = tables.admitted[:, None, :] & np.ones((1, 2, 1), dtype=bool)
        outside = ~crystal.product_box(space, thresholds.product_margin)
        assert np.any(tables.admitted[outside])
        k_z = tables.k_z[admitted]
        q = np.broadcast_to(np.hypot(q_x, q_y)[:, None, None], admitted.shape)[admitted]
        angle = np.arccos(k_z / np.hypot(q, k_z))
        assert np.max(angle) <= cone + _ROUNDING_ANGLE
        assert np.max(angle) > reached * cone

    # Where the grid reaches evanescence at the lowest active frequency (the corner
    # exceeds 1.6 omega_low / c, test_off_mask_samples_carry_no_field), the grid's
    # term saturates at pi / 2 and the mask's alone sets the cone: arccos(f_c / n_hi)
    # = arccos(1 / 1.6) = 0.8957 rad, not arccos(1 / n_lo) = 0.8411 rad. The bound is
    # the rounding of the principal index, sqrt(1.6^2) within an ulp or two, times
    # d(arccos)/dx = 1.28 there: about 1e-16 rad.
    cone = _cone(uniaxial_medium(1.6, 1.5), _WIDE_SPACE, _WIDE)
    assert cone == pytest.approx(
        math.acos(_WIDE.cutoff_fraction / 1.6), rel=0, abs=1e-15
    )

    # cutoff_fraction 0 on a grid reaching evanescence: grazing incidence.
    grazing = dataclasses.replace(_THRESHOLDS, cutoff_fraction=0.0)
    with pytest.raises(TranslationError, match="grazing incidence"):
        _cone(_BIAXIAL, _WIDE_SPACE, grazing)
    assert _cone(_BIAXIAL, PlaneWaveGrid()) == 0.0
    # Active bins not positive, not finite, empty or not one-dimensional (past the
    # runtime type check, as production calls it).
    for bins in (
        np.array([0.0, 1e15]),
        np.array([math.nan, 1e15]),
        np.array([1e15, math.inf]),
        np.zeros(0),
        np.full((1, 1), _OMEGA_LOW),
    ):
        with pytest.raises(TranslationError, match="omega_bins must be a non-empty"):
            unchecked(crystal.degeneracy_cone)(
                _BIAXIAL, _TILTED, _SPACE, omega_bins=bins, thresholds=_THRESHOLDS
            )


def _peaked_ordinary_case() -> tuple[CrystalMedium, CrystalOrientation, LineGrid]:
    """An ordinary index peaking at 1.72 on bin 52 of the case grid, an axis at 0.4.

    ``n_o = 1.72 - 0.06 ((omega - omega_52) / h)^2``, ``h`` half the span of bins 11
    to 93, and ``n_e = 1.55``; the optic axis 0.4 rad from z in the xz plane, and a
    96-column line on which column 20 lies along it at bin 52:
    ``q = n_o sin(0.4) omega_52 / c`` there, so its two forward roots coincide.
    """
    omega = CASE_GRID.omega
    half = (omega[93] - omega[11]) / 2
    ordinary = polynomial_index((1.72, 0.0, -0.06 / half**2), omega[52])
    medium = uniaxial_medium(ordinary, 1.55)
    orientation = CrystalOrientation.from_wave_normal(0.4, 0.0)
    width = math.pi * 20 / (1.72 * math.sin(0.4) * omega[52] / C)
    return medium, orientation, LineGrid(width, 96)


@pytest.mark.parametrize(
    ("samples", "cutoff_fraction", "angular_margin"),
    [(2, 1.56, 0.01), (16, 1.7199 * math.cos(0.4), 1e-4)],
)
def test_a_double_forward_root_on_an_active_bin_is_refused(
    samples, cutoff_fraction, angular_margin
):
    # SEP 8 sections 4.5 and 6.3 part 1: the cone covers every admitted sample, so
    # its index bound includes each active bin's principal index, not only those of
    # the band samples. Here the ordinary index peaks at 1.72 on an active bin
    # between the band samples (whose greatest index is below it), which narrowed the
    # mask's term below the optic axis's 0.4 rad and admitted column 20 at bin 52,
    # where both forward roots are equal. The bins' index widens the cone past the
    # axis, and the check refuses the crystal.
    medium, orientation, line = _peaked_ordinary_case()
    thresholds = dataclasses.replace(
        _THRESHOLDS,
        n_band_samples=samples,
        cutoff_fraction=cutoff_fraction,
        angular_margin=angular_margin,
    )
    active = CASE_GRID.omega[CASE_GRID.active_mask]
    band = np.linspace(active.min(), active.max(), samples)
    assert np.max(np.sqrt(medium.principal_permittivity(band))) < 1.72
    cone = crystal.degeneracy_cone(
        medium,
        orientation,
        line,
        omega_bins=active,
        thresholds=thresholds,
    )
    assert cone + angular_margin > 0.4
    with pytest.raises(CrystalError, match="an optic axis"):
        crystal.branch_tiles(
            medium,
            orientation,
            CASE_GRID,
            line,
            frame=CASE_FRAME,
            thresholds=thresholds,
        )


def test_the_cone_report_and_cutoff_helper_take_the_active_bins_index():
    # The report's cone is the run's, and the cutoff helper's n_hi the cone's: both
    # include the active bins' principal indices, here the ordinary index's peak of
    # 1.72 on bin 52, between the 16 band samples.
    medium, orientation, line = _peaked_ordinary_case()
    thresholds = dataclasses.replace(
        _THRESHOLDS, cutoff_fraction=1.7199 * math.cos(0.4), angular_margin=1e-4
    )
    active = CASE_GRID.omega[CASE_GRID.active_mask]
    cone = crystal.degeneracy_cone(
        medium,
        orientation,
        line,
        omega_bins=active,
        thresholds=thresholds,
    )
    report = cone_report(medium, orientation, CASE_GRID, line, thresholds=thresholds)
    assert report.cone == cone
    assert report.mask_term == cone
    fraction = cutoff_fraction_for_angle(medium, CASE_GRID, 0.3, n_band_samples=16)
    assert fraction == pytest.approx(1.72 * math.cos(0.3), rel=4 * EPS)


def test_the_report_and_cutoff_helper_read_a_normal_index_dip_on_an_active_bin():
    # The least forward index at normal incidence is read over the band samples and
    # the active bins. The extraordinary index dips to 1.55 on bin 52, between the 16
    # band samples, and stays below n_o = 1.66 over the band, so the extraordinary
    # wave's index at normal incidence (the axis 0.4 rad from z) is least there: the
    # report gives that bin's value, and the cutoff helper refuses a fraction between
    # it and the band samples' least.
    omega = CASE_GRID.omega
    half = (omega[93] - omega[11]) / 2
    extraordinary = polynomial_index((1.55, 0.0, 0.1 / half**2), omega[52])
    medium = uniaxial_medium(1.66, extraordinary)
    orientation = CrystalOrientation.from_wave_normal(0.4, 0.0)
    at_bin = (math.cos(0.4) ** 2 / 1.66**2 + math.sin(0.4) ** 2 / 1.55**2) ** -0.5
    active = omega[CASE_GRID.active_mask]
    band = np.linspace(active.min(), active.max(), 16)
    n_e = np.sqrt(medium.principal_permittivity(band)[:, 2])
    inverse_square = math.cos(0.4) ** 2 / 1.66**2 + math.sin(0.4) ** 2 / n_e**2
    at_samples = float(np.max(inverse_square) ** -0.5)  # the least over the samples
    assert at_samples > at_bin + 1e-5  # the nearest samples lie 2.7 bins away
    report = cone_report(
        medium, orientation, CASE_GRID, PlaneWaveGrid(), thresholds=_THRESHOLDS
    )
    assert report.least_normal_index == pytest.approx(at_bin, rel=8 * EPS)
    # n_hi is the ordinary 1.66, so this angle's fraction lies between the two.
    angle = math.acos(0.5 * (at_bin + at_samples) / 1.66)
    with pytest.raises(DriverError, match="the least index a forward branch has"):
        cutoff_fraction_for_angle(
            medium, CASE_GRID, angle, n_band_samples=16, orientation=orientation
        )


def test_an_optic_axis_outside_the_box_but_inside_the_grid_is_refused():
    # SEP 8 section 4.5: the degeneracy domain covers the whole stored grid, not the
    # product box. An optic axis between the box's cone and the grid's is refused.
    space = FreeGrid(2e-5, 16, 2e-5, 8)
    principal = _BIAXIAL.principal_permittivity(
        np.linspace(_OMEGA_LOW, _OMEGA_HIGH, _THRESHOLDS.n_band_samples)
    )
    index = np.sqrt(principal)
    corner = math.hypot(np.max(np.abs(space.k_x)), np.max(np.abs(space.k_y)))
    reach = corner * C / (float(np.min(index)) * _OMEGA_LOW)
    grid_cone = math.asin(min(1.0, reach))
    box_cone = math.asin(min(1.0, _THRESHOLDS.product_margin * reach))
    # Neither is the mask's term, which is near pi/2 at this cutoff.
    assert grid_cone < math.acos(_THRESHOLDS.cutoff_fraction / float(np.max(index)))
    assert crystal.degeneracy_cone(
        _BIAXIAL,
        _TILTED,
        space,
        omega_bins=_GRID.omega[_ACTIVE],
        thresholds=_THRESHOLDS,
    ) == pytest.approx(grid_cone, rel=0.0, abs=1e-15)  # the same formula, to rounding

    # Laboratory z in the principal 1-3 plane, midway between the cones from one
    # optic axis and further from the other.
    axes = optic_axes(_BIAXIAL.principal_permittivity(np.array(_OMEGA_LOW)))
    middle = 0.5 * (box_cone + grid_cone)
    tilt = math.atan2(axes[0][0], axes[0][2]) + middle
    orientation = CrystalOrientation.from_wave_normal(tilt, 0.0)
    lab_z = orientation.rotation[2]
    margin = _THRESHOLDS.angular_margin
    for omega in (_OMEGA_LOW, _OMEGA_HIGH):  # dispersionless: the axes do not move
        near, far = optic_axes(_BIAXIAL.principal_permittivity(np.array(omega)))
        assert box_cone + margin < _line_angle(lab_z, near) < grid_cone - margin
        assert _line_angle(lab_z, far) > grid_cone + margin

    keywords = _THRESHOLDS.degeneracy_keywords()
    band = {"omega_min": _OMEGA_LOW, "omega_max": _OMEGA_HIGH}
    # The box's cone would admit it ...
    check_no_degeneracy(
        _BIAXIAL, orientation, **band, cone_half_angle=box_cone, **keywords
    )
    # ... the grid's refuses it.
    with pytest.raises(CrystalError, match="an optic axis"):
        _tables(_BIAXIAL, orientation, space)


def test_anchor_bin_is_the_nearest_active_bin():
    # SEP 8 section 6.3 part 3: the anchor is the active bin nearest the frame.
    frame = CrystalFrame.branch("slow", wavelength=1.2e-6)
    target = 2.0 * math.pi * C / 1.2e-6  # as the frame's frequency is formed
    nearest = int(_ACTIVE[np.argmin(np.abs(_GRID.omega[_ACTIVE] - target))])
    assert crystal.anchor_bin(frame, _GRID) == nearest

    # A crafted axis: the frame's frequency exactly midway between bins b and b + 1.
    # The offset is a multiple of the frequency's spacing (0.25 rad/s between 2^50 and
    # 2^51), so both differences are exactly 1e12 rad/s.
    assert 2.0**50 < target < 2.0**51
    omega = _GRID.omega.copy()
    omega[nearest], omega[nearest + 1] = target - 1e12, target + 1e12
    assert target - omega[nearest] == omega[nearest + 1] - target
    crafted = dataclasses.replace(_GRID, omega=omega)
    assert crafted.active_mask[nearest] and crafted.active_mask[nearest + 1]
    assert crystal.anchor_bin(frame, crafted) == nearest

    # A direct frame takes the bin nearest grid.omega0.
    direct = crystal.anchor_bin(CrystalFrame.direct(5.4e-9), _GRID)
    assert _GRID.active_mask[direct]
    distances = np.abs(_GRID.omega[_ACTIVE] - _GRID.omega0)
    assert abs(_GRID.omega[direct] - _GRID.omega0) == np.min(distances)

    # Outside the active band: refused, naming the frequency.
    for wavelength in (1e-5, 3e-7):
        outside = CrystalFrame.branch("slow", wavelength=wavelength)
        with pytest.raises(TranslationError, match="active band") as refused:
            crystal.anchor_bin(outside, _GRID)
        assert repr(2.0 * math.pi * C / wavelength) in str(refused.value)
    off_band = dataclasses.replace(_GRID, reference_wavelength=1e-5)
    with pytest.raises(TranslationError, match=r"grid\.omega0"):
        crystal.anchor_bin(CrystalFrame.direct(5.4e-9), off_band)


def test_product_box_at_two_thirds():
    # SEP 8 sections 5.5 and 6.7, the product margin: |k^(s)_x| <= f max|k_x| and
    # |k^(s)_y| <= f max|k_y| per column. On the 16-sample x axis max|k_x| = 8 dk, and
    # f = 2/3 admits |k_x| <= 5 dk (5.33 floored); on the 8-sample y axis,
    # |k_y| <= 2 dk (2.67 floored).
    two_thirds = 2.0 / 3.0
    box = crystal.product_box(_SPACE, two_thirds).reshape(8, 16)  # (i_y, i_x)
    steps_x = np.abs(np.fft.fftfreq(16) * 16)
    steps_y = np.abs(np.fft.fftfreq(8) * 8)
    assert np.max(steps_x) == 8 and np.max(steps_y) == 4
    expected = (steps_y[:, None] <= 2) & (steps_x[None, :] <= 5)
    assert np.array_equal(box, expected)
    assert np.count_nonzero(box[0]) == 11  # -5 dk to 5 dk
    assert np.array_equal(crystal.product_box(PlaneWaveGrid(), two_thirds), [True])
    for margin in (float(np.nextafter(two_thirds, 1.0)), 0.0, math.nan):
        with pytest.raises(TranslationError, match="product_margin"):
            crystal.product_box(_SPACE, margin)


def test_product_box_keeps_the_folded_edge_product_outside_it():
    # SEP 8 section 6.7: the two-thirds limit is strict. On a 12-column line
    # max|k_x| = 6 dk, and f = 2/3 reaches 4 dk, but a product at 8 dk is stored at
    # 8 - 12 = -4 dk: the box must leave out +-4 dk (3 * 4 is not below 12). The same
    # physical column, 4 dk, stays in the box on 24 and 48 columns of the same width,
    # where its harmonic is resolved at 8 dk.
    two_thirds = 2.0 / 3.0
    expected = {12: 3, 24: 7, 48: 15}  # the largest |index| in the box
    for n, largest in expected.items():
        steps = np.abs(np.rint(np.fft.fftfreq(n) * n)).astype(int)
        box = crystal.product_box(LineGrid(300e-6, n), two_thirds)
        assert int(np.max(steps[box])) == largest, n
        assert np.array_equal(box, steps <= largest), n
        assert bool(box[4]) == (n > 12), n


def test_product_box_on_a_cartesian_grid_holds_each_axis_to_the_strict_limit():
    # SEP 8 section 6.7: the rule holds per axis, so on a 16 x 12 grid at f = 2/3 the
    # 12-sample y axis keeps |j_y| <= 3 (its 4 folds to -4) and the 16-sample x axis
    # |j_x| <= 5; the transposed grid swaps them. The rule rebuilt from the columns
    # alone, as the tables check it, gives the same box.
    two_thirds = 2.0 / 3.0
    for n_x, n_y, keep_x, keep_y in ((16, 12, 5, 3), (12, 16, 3, 5)):
        space = FreeGrid(300e-6, n_x, 300e-6, n_y)
        box = crystal.product_box(space, two_thirds).reshape(n_y, n_x)
        steps_x = np.abs(np.rint(np.fft.fftfreq(n_x) * n_x))
        steps_y = np.abs(np.rint(np.fft.fftfreq(n_y) * n_y))
        expected = (steps_y[:, None] <= keep_y) & (steps_x[None, :] <= keep_x)
        assert np.array_equal(box, expected), (n_x, n_y)
        q = np.column_stack(crystal.crystal_columns(space))
        assert np.array_equal(box.ravel(), box_of_columns(q, two_thirds))


@pytest.mark.parametrize("n", [1, 2, 3, 5, 6, 8, 9, 11, 12, 16, 24, 27, 30, 48])
@pytest.mark.parametrize("margin", [0.25, 0.5, 0.6, 2.0 / 3.0])
def test_product_box_holds_no_folded_quadratic_product(n, margin):
    # SEP 8 section 6.7: a product of two box columns is either stored at its own
    # index or folded outside the box, on every axis length and margin; the margin
    # alone still bounds the box.
    steps = np.rint(np.fft.fftfreq(n) * n).astype(int)
    space = LineGrid(300e-6, n) if n > 1 else PlaneWaveGrid()
    box = crystal.product_box(space, margin)
    inside = set(steps[box].tolist())
    assert box[0]
    assert np.all(np.abs(space.k_x)[box] <= margin * np.max(np.abs(space.k_x)))
    for one in inside:
        for two in inside:
            total = one + two
            stored = (total + n // 2) % n - n // 2
            assert stored == total or stored not in inside, (one, two, stored)


def test_a_sign_ambiguous_sample_is_refused_with_its_grid_sample_and_remedy(
    monkeypatch,
):
    # SEP 8 section 6.3 part 4: an admitted sample whose field's cosine with the
    # anchor's is below sign_bound is refused. On the off-mask grid with a cutoff
    # fraction of 0.1, the degeneracy check passes (cone 1.508 + 0.05 < pi/2 from the
    # axis along x) but p-polarised fields tilted with wave normals up to the cone
    # turn by more than arccos(0.5) from the anchor's. The refusal names the grid's
    # column and bin, found here sample by sample with the crystal package alone.
    medium = uniaxial_medium(1.6, 1.5)
    steep = dataclasses.replace(_THRESHOLDS, cutoff_fraction=0.1, separation_margin=0.3)
    with pytest.raises(CrystalError, match="is ambiguous against the anchor") as caught:
        _tables(medium, _ALONG_X, _WIDE_SPACE, steep)
    message = str(caught.value)
    # In tiles of one column the sample is named by its grid column all the same.
    monkeypatch.setattr(crystal, "TILE_SAMPLES", _ACTIVE.size)
    with pytest.raises(CrystalError) as tiled:
        _tables(medium, _ALONG_X, _WIDE_SPACE, steep)
    assert str(tiled.value) == message

    anchor_bin = crystal.anchor_bin(_FRAME, _GRID)

    def solve(omega, k_x, k_y):
        return masked_branches(
            medium.permittivity_lab(omega, _ALONG_X),
            omega,
            k_x,
            k_y,
            separation_margin=steep.separation_margin,
            cutoff_fraction=steep.cutoff_fraction,
        )

    anchor = forward_branches(
        medium.permittivity_lab(np.array(_GRID.omega[anchor_bin]), _ALONG_X),
        np.array(_GRID.omega[anchor_bin]),
        np.array(0.0),
        np.array(0.0),
        separation_margin=steep.separation_margin,
    )

    def refused(masked) -> bool:
        try:
            apply_gauge(
                masked.branches,
                anchor,
                admitted=masked.admitted,
                anchor_tolerance=steep.anchor_tolerance,
                sign_bound=steep.sign_bound,
            )
        except CrystalError:
            return True
        return False

    omega = _GRID.omega[_ACTIVE]
    q_x = 0.0 - np.tile(_WIDE_SPACE.k_x, _WIDE_SPACE.n_y)
    q_y = 0.0 - np.repeat(_WIDE_SPACE.k_y, _WIDE_SPACE.n_x)
    columns = np.full(omega.shape, 1.0)
    column = next(
        c
        for c in range(q_x.size)
        if refused(solve(omega, q_x[c] * columns, q_y[c] * columns))
    )
    position = next(
        b
        for b in range(omega.size)
        if refused(
            solve(np.array(omega[b]), np.array(q_x[column]), np.array(q_y[column]))
        )
    )
    bin_ = int(_ACTIVE[position])
    assert (column, position) != (0, 0)  # neither index is trivially the first
    assert f"grid column {column} and frequency bin {bin_} " in message
    assert (
        f"q_x = {float(q_x[column])!r} rad/m, q_y = {float(q_y[column])!r} rad/m"
        in message
    )
    assert f"omega = {float(_GRID.omega[bin_])!r} rad/s" in message
    sample = solve(
        np.array(_GRID.omega[bin_]), np.array(q_x[column]), np.array(q_y[column])
    )
    # The refused branch, from the gauge on this one sample alone.
    with pytest.raises(SignAmbiguityError) as alone:
        apply_gauge(
            sample.branches,
            anchor,
            admitted=sample.admitted,
            anchor_tolerance=steep.anchor_tolerance,
            sign_bound=steep.sign_bound,
        )
    branch = alone.value.branch
    assert f"the sign of branch {branch} at grid column {column} " in message
    k_z = float(sample.branches.k_z[branch])
    angle = math.atan2(math.hypot(q_x[column], q_y[column]), k_z)
    assert f"lies {angle!r} rad from the laboratory z axis" in message
    assert f"cosine with the anchor's is {alone.value.cosine!r}" in message
    assert "below sign_bound = 0.5" in message
    # cutoff_fraction 0.1 is below n_hi sign_bound = 0.8: the steep-tilt remedy.
    assert "raise cutoff_fraction (now 0.1) to about n_hi sign_bound = 0.8" in message
    assert "(n_hi = 1.6)" in message
    assert "or lower sign_bound" in message
    assert "angular_margin" not in message
    # The restatement keeps the gauge's class, with the grid's sample.
    refusal = caught.value
    assert isinstance(refusal, SignAmbiguityError)
    assert (refusal.sample, refusal.branch) == ((column, bin_), branch)
    assert refusal.cosine == alone.value.cosine
    assert isinstance(refusal.__cause__, SignAmbiguityError)


@pytest.mark.parametrize(
    ("sign_bound", "steep"),
    [
        (0.01, False),  # cutoff 0.05 exceeds n_hi sign_bound = 1.7 x 0.01
        (0.04, True),  # 0.05 exceeds sign_bound but not n_hi sign_bound = 0.068
    ],
)
def test_a_sign_ambiguity_at_moderate_tilt_names_the_angular_margin(
    monkeypatch, sign_bound, steep
):
    # SEP 8 section 6.3 part 4: where cutoff_fraction already exceeds n_hi sign_bound
    # a steep wave normal cannot be the cause, and the remedy names angular_margin;
    # below it, the cutoff. A real case of the first needs a field turned at moderate
    # tilt, which the degeneracy check makes rare, so the gauge is made to refuse the
    # second tile's sample (2, 5), branch 1; the test checks that the tile-local
    # sample is named by its grid column and bin.
    loose = dataclasses.replace(_THRESHOLDS, sign_bound=sign_bound)
    gauge = crystal.apply_gauge
    calls = []

    def refuse_second_tile(*args, **kwargs):
        calls.append(None)
        if len(calls) == 2:
            raise SignAmbiguityError("test", sample=(2, 5), branch=1, cosine=-0.004)
        return gauge(*args, **kwargs)

    monkeypatch.setattr(crystal, "TILE_SAMPLES", 3 * _ACTIVE.size)
    monkeypatch.setattr(crystal, "apply_gauge", refuse_second_tile)
    with pytest.raises(CrystalError, match="is ambiguous against the anchor") as caught:
        _tables(_BIAXIAL, _TILTED, _SPACE, loose)
    message = str(caught.value)
    column, bin_ = 3 + 2, int(_ACTIVE[5])
    q_x, q_y = crystal.crystal_columns(_SPACE)
    omega = _GRID.omega[bin_]
    assert (
        f"the sign of branch 1 at grid column {column} and frequency bin {bin_} "
        in (message)
    )
    assert (
        f"q_x = {float(q_x[column])!r} rad/m, q_y = {float(q_y[column])!r} rad/m"
        in (message)
    )
    assert f"omega = {float(omega)!r} rad/s" in message
    sample = masked_branches(
        _BIAXIAL.permittivity_lab(np.array(omega), _TILTED),
        np.array(omega),
        np.array(q_x[column]),
        np.array(q_y[column]),
        separation_margin=loose.separation_margin,
        cutoff_fraction=loose.cutoff_fraction,
    )
    k_z = float(sample.branches.k_z[1])
    angle = math.atan2(math.hypot(q_x[column], q_y[column]), k_z)
    assert f"lies {angle!r} rad from the laboratory z axis" in message
    assert f"cosine with the anchor's is -0.004, below sign_bound = {sign_bound}" in (
        message
    )
    if steep:
        assert "raise cutoff_fraction (now 0.05) to about n_hi sign_bound = 0.068" in (
            message
        )
        assert "angular_margin" not in message
    else:
        assert "raise angular_margin (now 0.05) or lower sign_bound" in message
        assert "raise cutoff_fraction" not in message
    refusal = caught.value
    assert isinstance(refusal, SignAmbiguityError)
    assert (refusal.sample, refusal.branch, refusal.cosine) == (
        (column, bin_),
        1,
        -0.004,
    )
    assert isinstance(refusal.__cause__, SignAmbiguityError)


@pytest.mark.parametrize(
    ("relation", "bound"),
    [
        ("below", 0.04002),  # n_hi sign_bound = 0.068034: three figures round down
        ("equal", 0.04),
        ("above", 0.0401),  # n_hi sign_bound = 0.06817: three figures round up
    ],
)
def test_a_sign_ambiguity_remedy_shows_its_value_on_the_right_side(
    monkeypatch, relation, bound
):
    # SEP 8 section 6.3 part 4: the remedy compares cutoff_fraction with n_hi
    # sign_bound, and the value it shows must lie on the same side of the current
    # cutoff as the value compared, however close the two are: a cutoff one part in
    # 1e9 below it is advised a value shown above it, one part in 1e9 above it is told
    # it already exceeds a value shown below it, and an equal one that it equals it.
    # Each bound is chosen so that three significant figures land on the wrong side.
    # The gauge is made to refuse the second tile's sample (2, 5), branch 1, as above;
    # n_hi is taken there as the restatement takes it.
    lab = _BIAXIAL.permittivity_lab(_GRID.omega[_ACTIVE], _TILTED)
    n_high = math.sqrt(float(np.max(np.linalg.eigvalsh(lab[5]))))
    target = n_high * bound
    cutoff = {
        "below": target * (1 - 1e-9),
        "equal": target,
        "above": target * (1 + 1e-9),
    }[relation]
    assert (cutoff < target, cutoff == target) == (
        relation == "below",
        relation == "equal",
    )
    loose = dataclasses.replace(_THRESHOLDS, sign_bound=bound, cutoff_fraction=cutoff)
    gauge = crystal.apply_gauge
    calls = []

    def refuse_second_tile(*args, **kwargs):
        calls.append(None)
        if len(calls) == 2:
            raise SignAmbiguityError("test", sample=(2, 5), branch=1, cosine=-0.004)
        return gauge(*args, **kwargs)

    monkeypatch.setattr(crystal, "TILE_SAMPLES", 3 * _ACTIVE.size)
    monkeypatch.setattr(crystal, "apply_gauge", refuse_second_tile)
    with pytest.raises(CrystalError, match="is ambiguous against the anchor") as caught:
        _tables(_BIAXIAL, _TILTED, _SPACE, loose)
    message = str(caught.value)
    if relation == "below":
        shown = re.search(r"to about n_hi sign_bound = (\S+) \(", message)
        assert shown is not None, message
        assert float(shown.group(1)) > cutoff, message
    else:
        verb = "equals" if relation == "equal" else "already exceeds"
        shown = re.search(
            rf"cutoff_fraction = (\S+) {verb} n_hi sign_bound = (\S+),", message
        )
        assert shown is not None, message
        assert float(shown.group(1)) == cutoff, message
        if relation == "equal":
            assert float(shown.group(2)) == cutoff, message
        else:
            assert float(shown.group(2)) < cutoff, message


def test_a_run_and_a_rebuild_state_one_remedy_at_an_equal_cutoff(monkeypatch):
    # SEP 8 section 6.3 part 4: a run's builder and a reader's rebuild from the
    # recorded principal permittivity and rotation take n_hi from one laboratory
    # tensor, so that at a cutoff equal to n_hi sign_bound, where the comparison is
    # decided by the last bit of n_hi, both state the same remedy. A biaxial crystal
    # cut off a principal plane, the refusal forced at the second tile's sample (2, 5).
    orientation = CrystalOrientation.from_wave_normal(0.3, 0.0)
    omega = _GRID.omega[_ACTIVE]
    principal = _BIAXIAL.principal_permittivity(omega)
    rebuilt = laboratory_permittivity(principal, orientation.rotation)
    n_high = math.sqrt(float(np.max(np.linalg.eigvalsh(rebuilt[5]))))
    thresholds = dataclasses.replace(
        _THRESHOLDS, sign_bound=0.04, cutoff_fraction=n_high * 0.04
    )
    gauge = crystal.apply_gauge
    calls = []

    def refuse_second_tile(*args, **kwargs):
        calls.append(None)
        if len(calls) % 2 == 0:
            raise SignAmbiguityError("test", sample=(2, 5), branch=1, cosine=-0.004)
        return gauge(*args, **kwargs)

    monkeypatch.setattr(crystal, "TILE_SAMPLES", 3 * _ACTIVE.size)
    monkeypatch.setattr(crystal, "apply_gauge", refuse_second_tile)
    with pytest.raises(CrystalError, match="is ambiguous against the anchor") as run:
        _tables(_BIAXIAL, orientation, _SPACE, thresholds)
    with pytest.raises(CrystalError, match="is ambiguous against the anchor") as read:
        crystal.branch_tiles_from_permittivity(
            rebuilt,
            _GRID,
            _SPACE,
            anchor_bin=crystal.anchor_bin(_FRAME, _GRID),
            thresholds=thresholds,
        )
    assert "equals n_hi sign_bound" in str(run.value), str(run.value)
    assert str(read.value) == str(run.value)


def test_beside_takes_seventeen_figures_where_sixteen_tie():
    # The remedy's value at one rounding from the current one: 0.1 + 0.2 lies one ulp
    # above 0.3, and only seventeen significant figures show it above.
    assert crystal._beside(0.1 + 0.2, 0.3) == "0.30000000000000004"
    assert crystal._beside(0.068034, 0.068033999) == "0.068034"


def _tables_peak(space: FreeGrid) -> int:
    """Return tracemalloc's peak, in bytes, over one build of the branch tables.

    tracemalloc traces the whole process, not the build alone: a container made
    before the window that grows inside it is traced whole. The package's registry of
    held arrays (``solprop._ownership._HELD``), a dict, is one: the build enters 26
    arrays in it and leaves none, and when its entry slots run out the dict
    allocates a new table inside the window (see the test below). As a guard,
    garbage is collected first and the collector is off inside the window, so that a
    collection there cannot run a finalizer of an earlier test's garbage; the build
    leaves no cyclic garbage, so its own peak is the same with the collector off.
    """
    enabled = gc.isenabled()
    gc.collect()
    tracemalloc.start()
    try:
        gc.disable()
        _tables(_BIAXIAL, _TILTED, space)
        return tracemalloc.get_traced_memory()[1]
    finally:
        try:
            tracemalloc.stop()
        finally:
            if enabled:
                gc.enable()


def test_one_tile_holds_a_bounded_memory_per_sample(monkeypatch):
    # SEP 8 section 6.8: the tables are built in bounded tiles, so the peak of a run of
    # two tiles is one tile's intermediates and the tables, not both tiles'. Tiles of
    # 64 columns: the 300 um grid's 128 columns take two, a grid of its first four
    # rows (the same spacing, 64 columns) one. The two-tile peak may exceed the
    # one-tile peak by the 64 further columns' tables alone (48 + 1 + 16 B per column
    # and bin: 0.54 MB). Measured on one machine: peaks 6.42 and 6.96 MB, their
    # difference within 1.5 kB of the tables'; keeping the previous tile's 275 B per
    # sample alive adds 1.46 MB and fails. Both peaks are measured here, so the bound
    # holds whatever a platform's bytes per sample are.
    #
    # Each peak is the least of two builds, alternated. The registry of held arrays
    # (_tables_peak) rebuilds its table when its entry slots run out, at a time set by
    # the arrays earlier tests entered, and a rebuild inside a window adds the whole
    # new table to that peak: 0.15 MB at 8 192 slots and 0.29 MB at 16 384, the
    # excesses of the one-tile peak on one Windows runner and of the two-tile peak on
    # another, while the other peak of each run agreed with the measuring machine's
    # to 2 kB. Measured on CPython 3.14, with a fixed number of live entries and
    # entries entered and dropped as a build does: rebuilds come at least as many
    # insertions apart as there are live entries (50 to 20 000 tried), and with 156
    # or fewer live entries the table is under 10 kB. The four builds make 104
    # insertions, so with more live entries than that at most one window holds a
    # rebuild, and with fewer a rebuild adds under 10 kB; each grid's lesser peak is
    # then the build's own, which varies by under 8 kB between builds, collector
    # settings and the tests run before it. The slack, 2 % of the one-tile peak
    # (0.13 MB), is well above that and well below the 1.46 MB of a tile kept alive.
    columns = 64
    monkeypatch.setattr(crystal, "TILE_SAMPLES", columns * _ACTIVE.size)
    one_tile = FreeGrid(3e-4, 16, 1.5e-4, 4)
    assert (one_tile.n_columns, _SPACE.n_columns) == (columns, 2 * columns)
    further_tables = columns * _GRID.n_omega * (48 + 1 + 16)
    # The degeneracy check runs before any tile and does not set the peak (with it,
    # 6.48 and 7.02 MB; without, 6.44 and 6.99 MB): it is skipped here, as it takes
    # most of the time under tracemalloc. The caches are the medium's and the band's,
    # not the grid's: one build on the plane wave warms them for both (the peaks then
    # agree with a warm-up on each grid to within 0.2 kB).
    monkeypatch.setattr(crystal, "check_no_degeneracy", lambda *_, **__: None)
    _tables(_BIAXIAL, _TILTED, PlaneWaveGrid())
    peaks = [(_tables_peak(one_tile), _tables_peak(_SPACE)) for _ in range(2)]
    one, two = (min(grid) for grid in zip(*peaks, strict=True))
    assert two <= one + further_tables + 0.02 * one, peaks
    # The bound is not loose: the second tile's tables are there.
    assert two > one + further_tables - 0.02 * one, peaks


def test_other_gauge_refusals_pass_through_unchanged():
    # SEP 8 section 6.3 part 3: an anchor whose sign is undecided (a component at half
    # its largest, here the ordinary field turned by psi = arctan(1/2) about z) is
    # refused by the gauge as it is, not restated as a sample's ambiguity.
    orientation = CrystalOrientation.from_wave_normal(0.5, 0.0, math.atan(0.5))
    with pytest.raises(CrystalError, match="of half the largest magnitude") as caught:
        _tables(uniaxial_medium(1.6, 1.5), orientation)
    assert "grid column" not in str(caught.value)
    # Raised once, by the gauge: neither chained from nor raised while handling another.
    assert caught.value.__cause__ is None and caught.value.__context__ is None


# The linear operator and the nonlinear prefactor of the crystal route (SEP 8 section
# 6.4). Test values: a frame group delay of 5.4e-9 s/m (group index about 1.62), an
# evanescent cap of 200 1/m, and absorber power rates drawn up to 50 1/m.
_BETA1 = 5.4e-9
_EVANESCENT = 200.0
_Z_MAX = 1e-3
_MARGIN = 0.05


def _rates(n_modes: int) -> tuple[np.ndarray, np.ndarray]:
    """Nonzero spectral (per bin) and transverse (per column) power rates, 1/m."""
    rng = np.random.default_rng(85)
    return rng.uniform(1.0, 50.0, _GRID.n_omega), rng.uniform(1.0, 50.0, n_modes)


def _operator(
    tables: crystal.BranchTables, spectral: np.ndarray, transverse: np.ndarray
) -> LinearOperator:
    return crystal.crystal_operator(
        tables.k_z,
        tables.admitted,
        omega=_GRID.omega,
        active=_GRID.active_mask,
        beta1=_BETA1,
        spectral_rate=spectral,
        transverse_rate=transverse,
        evanescent_rate=_EVANESCENT,
        z_max=_Z_MAX,
        margin=_MARGIN,
    )


def test_crystal_operator_values_on_and_off_the_mask():
    # SEP 8 section 6.4, the operator: on M, D = -i (k_z - beta1 omega) - (alpha_T +
    # alpha_S) / 2 with both absorbers' power rates halved; in the active band off M,
    # the real evanescent cap -alpha_E (a field rate, whole) and the same halved rates;
    # outside the band -alpha_S / 2, as the separable operator gives an inactive bin.
    medium = uniaxial_medium(1.6, 1.5)
    tables = _tables(medium, _ALONG_X, _WIDE_SPACE, _WIDE)
    n_modes = tables.admitted.shape[0]
    spectral, transverse = _rates(n_modes)
    linear = _operator(tables, spectral, transverse)
    assert linear.phi_representation == "constant"
    assert linear.separable is None
    operator = linear.phi_constant
    assert operator is not None
    assert operator.shape == (n_modes, 2, _GRID.n_omega)

    on = np.broadcast_to(tables.admitted[:, None, :], operator.shape)
    band = np.broadcast_to(_GRID.active_mask, operator.shape)
    off = band & ~on
    # Every case is present: on the mask, off it in the band, and out of the band.
    assert np.any(on) and np.any(off) and np.any(~band)
    half = np.broadcast_to(
        ((transverse[:, None] + spectral[None, :]) / 2)[:, None, :], operator.shape
    )
    phase = -1j * (tables.k_z - _BETA1 * _GRID.omega) - half
    assert np.array_equal(operator[on], phase[on])
    assert np.array_equal(operator[off], (-_EVANESCENT - half)[off])
    outside = np.broadcast_to(-spectral / 2, operator.shape)
    assert np.array_equal(operator[~band], outside[~band])
    assert np.all(np.imag(operator)[~on] == 0.0)  # real off the mask
    # The phase is the root's: every admitted sample carries a nonzero imaginary part.
    assert np.all(np.imag(operator)[on] != 0.0)

    # A constant operator's flow is D times the distance, to the last bit.
    assert np.array_equal(delta_phi(linear, 0.0, _Z_MAX), operator * _Z_MAX)
    assert linear.z_span == (0.0, _Z_MAX * (1.0 + _MARGIN))
    assert linear.beta1 is not None
    assert float(linear.beta1(0.5 * _Z_MAX)) == pytest.approx(_BETA1, rel=EPS, abs=0.0)


def test_crystal_operator_refuses_tables_of_mismatched_shapes():
    # SEP 8 section 6.4: one value per column, branch and bin, each table on its axis.
    tables = _tables(_BIAXIAL, _TILTED, PlaneWaveGrid())
    spectral, transverse = _rates(1)
    with pytest.raises(TranslationError, match="transverse_rate"):
        _operator(tables, spectral, np.zeros(2))
    with pytest.raises(TranslationError, match="spectral_rate"):
        _operator(tables, spectral[:-1], transverse)


def _call_operator(**changes: object) -> LinearOperator:
    """crystal_operator on a one-column table with valid scalars, any replaced."""
    tables = _tables(_BIAXIAL, _TILTED, PlaneWaveGrid())
    spectral, transverse = _rates(1)
    arguments: dict[str, object] = {
        "omega": _GRID.omega,
        "active": _GRID.active_mask,
        "beta1": _BETA1,
        "spectral_rate": spectral,
        "transverse_rate": transverse,
        "evanescent_rate": _EVANESCENT,
        "z_max": _Z_MAX,
        "margin": _MARGIN,
    } | changes
    return crystal.crystal_operator(tables.k_z, tables.admitted, **arguments)  # pyright: ignore[reportArgumentType]


@pytest.mark.parametrize(
    ("name", "value", "named"),
    [
        ("evanescent_rate", 0.0, "0.0"),
        ("evanescent_rate", -1.0, "-1.0"),
        ("evanescent_rate", math.inf, "inf"),
        ("beta1", math.nan, "nan"),
        ("z_max", 0.0, "0.0"),
        ("z_max", math.inf, "inf"),
    ],
)
def test_crystal_operator_refuses_an_invalid_scalar(name, value, named):
    # SEP 8 section 6.4: the cap is a positive field rate, the frame and the length
    # finite, the length positive; each refusal names the argument and its value.
    with pytest.raises(TranslationError, match=name) as refused:
        _call_operator(**{name: value})
    assert named in str(refused.value)


@pytest.mark.parametrize("name", ["spectral_rate", "transverse_rate"])
def test_crystal_operator_refuses_a_negative_or_infinite_power_rate(name):
    # SEP 8 section 6.4: the absorbers' rates are power rates, finite and
    # non-negative; the refusal names the rate and its minimum.
    spectral, transverse = _rates(1)
    rates = {"spectral_rate": spectral, "transverse_rate": transverse}
    negative = rates[name].copy()
    negative[0] = -2.5
    with pytest.raises(TranslationError, match=name) as refused:
        _call_operator(**{name: negative})
    assert "-2.5" in str(refused.value)
    infinite = rates[name].copy()
    infinite[-1] = math.inf
    with pytest.raises(TranslationError, match=f"{name} must be finite"):
        _call_operator(**{name: infinite})


def test_crystal_operator_phase_is_the_branch_wavenumber_in_the_frame():
    # SEP 8 section 6.4, the kernel's convention e^{i(omega t - k_z z)}: D = -i (k_z -
    # beta1 omega), so -Im D is the root less the frame. A uniaxial crystal (n_o 1.6,
    # n_e 1.5) cut at 0.5 rad, plane wave at q = 0: branch 0, the slow one, is the
    # ordinary wave, k_z = n_o omega / c at every bin. A sign error turns -Im D
    # negative and fails by 2 n_o omega / c.
    medium = uniaxial_medium(1.6, 1.5)
    orientation = CrystalOrientation.from_wave_normal(0.5, 0.0)
    tables = _tables(medium, orientation, PlaneWaveGrid())
    linear = _operator(tables, np.zeros(_GRID.n_omega), np.zeros(1))
    assert linear.phi_constant is not None
    omega = _GRID.omega[_ACTIVE]
    ordinary = 1.6 * omega / C
    expected = ordinary - _BETA1 * omega
    measured = -np.imag(linear.phi_constant[0, 0, _ACTIVE])
    # Class R: the Ritz root is within gamma(64) ||K|| of the eigenvalue, the solver's
    # bound of tests/crystal/test_crystal_degeneracy.py, and at q = 0 the impedance-
    # scaled Berreman matrix has ||K|| = max(1, eps_max) omega / c = n_o^2 omega / c.
    # The frame's product and difference, and the reference's n_o omega / c, add
    # gamma(4) of their magnitudes.
    bound = gamma(64) * 1.6**2 * omega / C + gamma(4) * (ordinary + _BETA1 * omega)
    assert np.all(np.abs(measured - expected) <= bound)


def test_crystal_operator_volumes():
    # SEP 8 section 6.8: the dense operator holds D (32 B per sample: two branches of
    # complex128) and the exact degree-1 coefficients beside it (64 B per sample), 96 B
    # per sample of the stored grid in all.
    tables = _tables(_BIAXIAL, _TILTED)
    n_modes = tables.admitted.shape[0]
    linear = _operator(tables, *_rates(n_modes))
    assert linear.phi_constant is not None and linear.phi_coefficients is not None
    assert linear.phi_constant.nbytes == 32 * n_modes * _GRID.n_omega
    assert linear.phi_coefficients.nbytes == 64 * n_modes * _GRID.n_omega
    # D is held as it was built, read-only, not copied again.
    assert not linear.phi_constant.flags.writeable


def test_crystal_operator_peak_memory_is_bounded():
    # SEP 8 section 6.8: building the operator holds at its peak D, the two degree-1
    # coefficient halves constant_phi forms and their stacked table: 32 + 64 + 64 =
    # 160 B per column and bin, 5/3 of the 96 B held. The slack of 1.1 covers the
    # scalar tables and the allocator; the bound (176 B) fails a build that keeps one
    # more full-size complex intermediate (32 B) alive at the peak, or lets
    # constant_phi copy D. The lower bound checks the measurement sees the tables.
    tables = _tables(_BIAXIAL, _TILTED)
    n_modes = tables.admitted.shape[0]
    rates = _rates(n_modes)
    held = 96 * n_modes * _GRID.n_omega
    _operator(tables, *rates)  # warm caches outside the measurement
    tracemalloc.start()
    try:
        _operator(tables, *rates)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert held <= peak <= 1.1 * (5.0 / 3.0) * held, (peak, held)


def test_crystal_prefactor_is_minus_i_times_the_source_map():
    # SEP 8 section 6.4 and validation row V-M5 (note 2): the kernel's source of branch
    # j is the prefactor times F_E^int^T P, and the prefactor -i omega crop / (2 eps0 c)
    # makes it -i crop times the crystal package's source map omega / (2 eps0 c)
    # F_E^T on the same sample. Class R: each side is three rounded products of the
    # same factors (the constant 2 eps0 c is the same bits on both), so the two agree
    # elementwise within 6 u = 3 eps; 4 eps is allowed.
    tables = _tables(_BIAXIAL, _TILTED)
    n_modes = tables.admitted.shape[0]
    prefactor = crystal.crystal_prefactor(_GRID, n_modes, z_max=_Z_MAX, margin=_MARGIN)
    values = prefactor(0.5 * _Z_MAX)
    assert values.shape == (n_modes, 2, _GRID.n_omega)
    assert np.all(values[..., ~_GRID.active_mask] == 0.0)

    omega = _GRID.omega[_ACTIVE]
    anchor = forward_branches(
        _BIAXIAL.permittivity_lab(np.array(_GRID.omega[tables.anchor_bin]), _TILTED),
        np.array(_GRID.omega[tables.anchor_bin]),
        np.array(0.0),
        np.array(0.0),
        separation_margin=_THRESHOLDS.separation_margin,
    )
    q_x, q_y = crystal.crystal_columns(_SPACE)
    for column in (0, 1, 8, 3 + 16 * 2, 13 + 16 * 5):
        gauged = apply_gauge(
            forward_branches(
                _BIAXIAL.permittivity_lab(omega, _TILTED),
                omega,
                np.full(omega.shape, q_x[column]),
                np.full(omega.shape, q_y[column]),
                separation_margin=_THRESHOLDS.separation_margin,
            ),
            anchor,
            anchor_tolerance=_THRESHOLDS.anchor_tolerance,
            sign_bound=_THRESHOLDS.sign_bound,
        )
        reference = -1j * _GRID.crop_scale * source_map(gauged)  # (bins, 2, 3)
        admitted = tables.admitted[column, _ACTIVE]
        assert np.all(admitted)  # every sample of this grid is on the mask
        for branch in (0, 1):
            kernel = (
                values[column, branch, _ACTIVE][:, None]
                * tables.field_map[column, :, branch, _ACTIVE]
            )  # (bins, 3)
            expected = reference[:, branch, :]
            assert np.all(np.abs(kernel - expected) <= 4 * EPS * np.abs(expected))
            assert np.any(expected != 0.0)


def test_crystal_prefactor_storage():
    # SEP 8 section 6.8: the prefactor is one value per bin broadcast over columns and
    # branches, held as a C-contiguous copy because every seam array but the initial
    # state must be (kernel contract section 1): 32 B per sample (one column and bin,
    # two branches of complex128), and the compiled responses' prefactor_constant is a
    # second copy of its own, 64 B per sample in all.
    n_modes = 128
    prefactor = crystal.crystal_prefactor(_GRID, n_modes, z_max=_Z_MAX, margin=_MARGIN)
    coefficients = prefactor.coefficients
    assert coefficients.flags.c_contiguous and not coefficients.flags.writeable
    assert coefficients.dtype == np.complex128
    assert coefficients.nbytes == 16 * n_modes * 2 * _GRID.n_omega
    assert np.array_equal(prefactor.degrees, [0])
    assert np.array_equal(prefactor.breakpoints, [0.0, _Z_MAX * (1.0 + _MARGIN)])
    vector = crystal.crystal_prefactor_values(
        _GRID.omega, _GRID.active_mask, _GRID.crop_scale
    )
    assert vector.shape == (_GRID.n_omega,)
    assert np.array_equal(
        coefficients[0, 0], np.broadcast_to(vector, (n_modes, 2, _GRID.n_omega))
    )
    expected = -1j * _GRID.omega * _GRID.crop_scale / (2.0 * EPS0 * C)
    active = _GRID.active_mask
    assert np.all(
        np.abs(vector[active] - expected[active]) <= 2 * EPS * abs(expected[active])
    )
    assert np.all(vector[~active] == 0.0)

    compiled = compile_responses(
        [],
        _GRID,
        None,
        density=1.0,
        z_max=_Z_MAX,
        n_pol=2,
        mode_averaged=False,
        margin=_MARGIN,
        translated_prefactor=prefactor,
    )
    assert compiled.prefactor is prefactor
    assert compiled.prefactor_representation == "constant"
    constant = compiled.prefactor_constant
    assert constant is not None
    assert constant.nbytes == 16 * n_modes * 2 * _GRID.n_omega
    assert not np.shares_memory(constant, coefficients)
    assert np.array_equal(constant, coefficients[0, 0])
    # An assembled problem's arrays, its prefactor among them, pass the seam's check.
    built = make_crystal_problem("cartesian").problem
    built._check_arrays(None)

    # The check bites: a zero-stride view of the vector is refused.
    held = built.responses.prefactor
    assert held is not None
    view = dataclasses.replace(
        held,
        coefficients=np.broadcast_to(
            crystal.crystal_prefactor_values(
                CASE_GRID.omega, CASE_GRID.active_mask, CASE_GRID.crop_scale
            ),
            held.coefficients.shape,
        ),
    )
    refused = dataclasses.replace(
        built, responses=dataclasses.replace(built.responses, prefactor=view)
    )
    with pytest.raises(TranslationError, match="not C-contiguous"):
        refused._check_arrays(None)


def test_crystal_prefactor_refuses_invalid_inputs():
    # SEP 8 section 6.4: a prefactor per bin over a positive number of columns.
    # Past the import hook's checks, as production calls it: the function's own
    # refusal is what a float or a bool meets there.
    prefactor = unchecked(crystal.crystal_prefactor)
    for n_modes in (0, -3, True, 2.0):
        with pytest.raises(TranslationError, match="n_modes") as refused:
            prefactor(_GRID, n_modes, z_max=_Z_MAX, margin=_MARGIN)
        assert f"got {n_modes!r}" in str(refused.value)
    # A NumPy integer is an integer.
    table = prefactor(_GRID, np.intp(2), z_max=_Z_MAX, margin=_MARGIN)
    assert table.coefficients.shape[2] == 2
    omega, active = _GRID.omega, _GRID.active_mask
    with pytest.raises(TranslationError, match="active") as refused:
        crystal.crystal_prefactor_values(omega, active[:-1], 0.5)
    assert "(128,)" in str(refused.value)
    with pytest.raises(TranslationError, match="omega"):
        crystal.crystal_prefactor_values(omega[:-1], active, 0.5)
