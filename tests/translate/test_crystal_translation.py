# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""A crystal run's branch tables on its grid, built in tiles (SEP 8 sections 6.3, 6.4).

The tables are compared with the crystal package's own functions called sample by
sample (``forward_branches`` and ``apply_gauge`` at the physical ``q``), which share
their arithmetic with the batched path, so the comparisons are exact
(``np.array_equal``): a table solved at the wrong sign of ``q``, in the wrong column
or bin, or changed by the tiling, differs in every bit that matters.

Tolerances. The one rounding tolerance is the angle bound of the degeneracy cone: an
admitted sample's root exceeds the cutoff as an eigenvalue of ``K``, and the Ritz root
the table returns differs from it by a few roundings of ``||K||``, about 1e-15
relative, which moves ``arccos(k_z / |k|)`` by far less than the 1e-12 rad allowed.

Thresholds. Every threshold is a test value: SEP 8 Appendix E sets none yet.
"""

import dataclasses
import math
import tracemalloc

import numpy as np
import pytest

from builders import biaxial_medium, uniaxial_medium
from solprop.constants import C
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
    masked_branches,
    optic_axes,
)
from solprop.exceptions import CrystalError, TranslationError
from solprop.grid import FieldGrid, FreeGrid, PlaneWaveGrid
from solprop.translate import crystal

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
        omega_low=_OMEGA_LOW,
        omega_high=_OMEGA_HIGH,
        thresholds=thresholds,
    )


def _line_angle(direction: np.ndarray, line: np.ndarray) -> float:
    """The angle between a direction and a line (an optic axis has no sign), rad."""
    sine = float(np.linalg.norm(np.cross(direction, line)))
    return math.atan2(sine, abs(float(direction @ line)))


def _gauged_sample(
    medium: CrystalMedium,
    orientation: CrystalOrientation,
    bin_: int,
    q: tuple[float, float],
    anchor_bin: int,
) -> np.ndarray:
    """``F_E`` of one sample, solved and gauged alone, shape (3, 2)."""

    def solve(omega: float, k_x: float, k_y: float):
        return forward_branches(
            medium.permittivity_lab(np.array(omega), orientation),
            np.array(omega),
            np.array(k_x),
            np.array(k_y),
            separation_margin=_THRESHOLDS.separation_margin,
        )

    anchor = solve(_GRID.omega[anchor_bin], 0.0, 0.0)
    table = solve(_GRID.omega[bin_], *q)
    return apply_gauge(
        table,
        anchor,
        anchor_tolerance=_THRESHOLDS.anchor_tolerance,
        sign_bound=_THRESHOLDS.sign_bound,
    ).electric


def test_columns_are_solved_at_minus_the_stored_wavevector():
    # SEP 8 section 6.4: the stored axis k^(s) is the internal convention's, so
    # column c holds the table at q = -k^(s)_c, never +k^(s)_c, the Nyquist column
    # (stored -pi/dx, solved at +pi/dx) included.
    k_x, k_y = _SPACE.k_x, _SPACE.k_y
    nyquist = 8  # fftfreq(16)[8] = -0.5: the stored -pi/dx
    assert k_x[nyquist] == -math.pi / (2 * 3e-4 / 16)
    picks = [(1, 0), (nyquist, 0), (3, 2), (nyquist, 4), (13, 5)]  # (i_x, i_y)
    tables = _tables(_BIAXIAL, _TILTED)
    low = int(_ACTIVE[0])  # the largest |q| / k, where the two tables differ most

    for i_x, i_y in picks:
        column = i_x + 16 * i_y  # x fastest
        q = (0.0 - k_x[i_x], 0.0 - k_y[i_y])
        for bin_ in _ACTIVE.tolist():
            stored = tables.field_map[column, :, :, bin_]
            expected = _gauged_sample(_BIAXIAL, _TILTED, bin_, q, tables.anchor_bin)
            assert np.array_equal(stored, expected), (column, bin_)
        wrong = _gauged_sample(
            _BIAXIAL, _TILTED, low, (k_x[i_x], k_y[i_y]), tables.anchor_bin
        )
        # The test bites at every pick: the table at +k^(s) differs by more than
        # 1e-3 (measured 6.8e-3 at the smallest, column 1, to 5.9e-2 at the corner),
        # far above the solver's rounding of about 1e-15.
        assert np.max(np.abs(tables.field_map[column, :, :, low] - wrong)) > 1e-3

    q_x, q_y = crystal.crystal_columns(_SPACE)
    assert q_x[nyquist] == math.pi / (2 * 3e-4 / 16)
    # 0.0 - 0.0 is +0.0: the anchor column carries no negative zero.
    assert math.copysign(1.0, q_x[0]) == 1.0 and math.copysign(1.0, q_y[0]) == 1.0
    for axis in crystal.crystal_columns(PlaneWaveGrid()):
        assert np.array_equal(axis, [0.0]) and math.copysign(1.0, axis[0]) == 1.0


def test_tables_do_not_depend_on_the_tile_size(monkeypatch):
    # SEP 8 section 6.8 (tables built in bounded tiles): tiles of one column, of three
    # (which does not divide the 128 columns) and of all columns give the same
    # tables, bit for bit.
    n_active = _ACTIVE.size
    built = {}
    for columns in (1, 3, _SPACE.n_columns):
        monkeypatch.setattr(crystal, "TILE_SAMPLES", columns * n_active)
        built[columns] = _tables(_BIAXIAL, _TILTED)
    reference = built[_SPACE.n_columns]
    for columns in (1, 3):
        for name in ("field_map", "admitted", "k_z"):
            assert np.array_equal(
                getattr(built[columns], name), getattr(reference, name)
            ), (columns, name)
        assert built[columns].anchor_bin == reference.anchor_bin
    # Fewer samples than one column's bins still solve a whole column per tile.
    monkeypatch.setattr(crystal, "TILE_SAMPLES", 1)
    assert np.array_equal(_tables(_BIAXIAL, _TILTED).k_z, reference.k_z)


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

    # cutoff_fraction 0 on a grid reaching evanescence: grazing incidence.
    grazing = dataclasses.replace(_THRESHOLDS, cutoff_fraction=0.0)
    with pytest.raises(TranslationError, match="grazing incidence"):
        _cone(_BIAXIAL, _WIDE_SPACE, grazing)
    assert _cone(_BIAXIAL, PlaneWaveGrid()) == 0.0
    for low, high in ((0.0, 1e15), (2e15, 1e15), (math.nan, 1e15)):
        with pytest.raises(TranslationError, match="omega_low"):
            crystal.degeneracy_cone(
                _BIAXIAL,
                _TILTED,
                _SPACE,
                omega_low=low,
                omega_high=high,
                thresholds=_THRESHOLDS,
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
        omega_low=_OMEGA_LOW,
        omega_high=_OMEGA_HIGH,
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
    angles = [
        math.atan2(math.hypot(q_x[column], q_y[column]), float(k_z))
        for k_z in sample.branches.k_z
    ]
    assert any(
        f"lies {angle!r} rad from the laboratory z axis" in message for angle in angles
    )
    assert "raise cutoff_fraction (now 0.1)" in message
    assert "n_hi sign_bound = 0.8 (n_hi = 1.6)" in message
    assert "or lower sign_bound" in message


_TILE_PEAK_PER_SAMPLE = 1112.0
"""B: tracemalloc's peak over one tile's masked branches and gauge, per sample.

Measured at 1328, 10624 and 84992 samples (1116, 1112 and 1112 B), so it scales with
the tile; the TILE_SAMPLES docstring states it.
"""


def test_one_tile_holds_a_bounded_memory_per_sample(monkeypatch):
    # SEP 8 section 6.8: the tables are built in bounded tiles, so the peak of a run of
    # two tiles is one tile's intermediates and the tables, not both tiles'. Two tiles
    # of 64 columns on the 300 um grid: one tile is 5.91 MB at the measured 1112 B per
    # sample and the tables 1.07 MB; the run's peak was measured at 6.96 MB, their
    # sum. The slack, 1.1 on the tile (bound 7.57 MB), covers the allocator's and the
    # type checker's small extra (the per-sample peak varies by 0.5 % across sizes),
    # and fails a regression that keeps the previous tile's 275 B per sample (8.4 MB)
    # or holds 11 % more per sample.
    n_active = _ACTIVE.size
    columns = 64
    monkeypatch.setattr(crystal, "TILE_SAMPLES", columns * n_active)
    tables_bytes = _SPACE.n_columns * _GRID.n_omega * (48 + 1 + 16)
    bound = 1.1 * _TILE_PEAK_PER_SAMPLE * columns * n_active + tables_bytes
    _tables(_BIAXIAL, _TILTED)  # warm caches outside the measurement
    tracemalloc.start()
    try:
        _tables(_BIAXIAL, _TILTED)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak <= bound, (peak, bound)
    # The tile dominates: the bound is not loose by more than the slack and tables.
    assert peak > 0.8 * _TILE_PEAK_PER_SAMPLE * columns * n_active, peak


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
