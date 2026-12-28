# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The crystal route's translation entry point (SEP 8 sections 5.5 and 6.4 to 6.8).

:func:`solprop.translate.crystal_assembly.assemble_crystal` builds a validated crystal
problem of each kind, refuses what the route cannot run by name, resolves the
transverse design (SEP 40) for a reference index, and reads the split collar's walk-off
on the sample mask alone.

Thresholds. Every crystal threshold is a test value: SEP 8 Appendix E sets none yet.
The grid, medium and orientation of the main cases are those of
``test_crystal_translation.py``, whose admitted cone lies inside the sign bound and
whose optic axes lie outside the degeneracy cone. The case with samples off the mask
in the band is a uniaxial crystal whose optic axis lies 1.2 rad from z, with a cutoff
fraction of 1.4: the cone is then ``arccos(1.4 / 1.66) = 0.57`` rad, clear of the
axis, and the steep samples of a 1 um-pitch line fall below the cutoff.
"""

import dataclasses
import inspect
import math
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from optmat.solid.models.registry import default_model

from backends.crystal_cases import kerr_bins
from bounds import EPS
from builders import biaxial_medium, uniaxial_medium
from envelope_grids import twin_envelope_grid
from solprop._ownership import hold
from solprop.boundaries import (
    SplitCrossing,
    absorber,
    split_bucket_rates,
    split_rate_buckets,
)
from solprop.constants import C
from solprop.crystal import (
    CrystalFrame,
    CrystalOrientation,
    CrystalThresholds,
    frame_group_delay,
)
from solprop.exceptions import CrystalError, TranslationError
from solprop.grid import (
    EnvelopeGrid,
    FieldGrid,
    FreeGrid,
    LineGrid,
    PlaneWaveGrid,
    RadialGrid,
    TimeGrid,
)
from solprop.physdata import SellmeierGlass
from solprop.physdata.glasses import OptmatGlass
from solprop.spatial import EVANESCENT_RATE, SpatialDispersion, SpatialMedium
from solprop.spatial_absorber import SpatialAbsorber
from solprop.stats import StatsSpec
from solprop.stepper import PIController
from solprop.translate import assembly as general
from solprop.translate import crystal
from solprop.translate import crystal_assembly as assembly
from solprop.translate.crystal_envelope import (
    carrier_lattice,
    carrier_samples,
    collar_qualifies,
    envelope_support_refusal,
    kerr_harmonics_on_band,
    moved_grid,
)
from solprop.translate.linop import walk_off_buckets
from solprop.translate.problem import LOG_DBL_MAX, _walk_arrays, validate_run
from solprop.translate.routes import CrystalKind, crystal_tables_of
from solprop.translate.run_request import describe_run
from solprop.translate.transverse import checked_design, resolve_transverse

_THRESHOLDS = CrystalThresholds(  # test values: SEP 8 Appendix E sets none yet
    cutoff_fraction=0.05,
    separation_margin=1e-3,
    angular_margin=0.05,
    birefringence_tolerance=1e-4,
    n_band_samples=16,
    anchor_tolerance=1e-3,
    sign_bound=0.5,
    product_margin=0.5,
)

_LENGTH = 1e-3
"""The run length, m."""

_GRID = FieldGrid.from_limits(_LENGTH, 1e-6, (5e-7, 2e-6), 1e-13)
_BETA1 = 5.4e-9
"""The direct frame's group delay per length, s/m."""

_FRAME = CrystalFrame.direct(_BETA1)
_MEDIUM = biaxial_medium(1.5, 1.6, 1.7)
_ORIENTATION = CrystalOrientation.from_wave_normal(0.6, 0.4, 0.3)
_CONTROLLER = PIController(rtol=1e-6, atol=1e-12)
_KINDS: tuple[CrystalKind, ...] = ("plane_wave", "line", "cartesian")
_COLLAR_LINE = LineGrid(3e-4, 64, 2.0)
"""A line with room for a collar: largest |k| 1.12e5 rad/m, collar 600 um wide.

Sixteen samples hold no collar: its Planck profile needs ``kappa_p w >= 22.3``, and
``kappa_p`` lies below the axis's largest ``|k| = pi n / (2 R (1 + f))``.
"""

_SPATIAL = SpatialAbsorber(kappa=6e4)
"""A collar protecting |k| <= 6e4 rad/m on the collar line."""


def _space(kind: CrystalKind) -> PlaneWaveGrid | FreeGrid:
    if kind == "plane_wave":
        return PlaneWaveGrid()
    return LineGrid(3e-4, 16) if kind == "line" else FreeGrid(3e-4, 16, 3e-4, 8)


def _launch(
    space: PlaneWaveGrid | FreeGrid,
    grid: TimeGrid = _GRID,
    margin: float = _THRESHOLDS.product_margin,
) -> np.ndarray:
    """A Gaussian beam and pulse on branch 0, zero off the active band and the box.

    The beam's width in ``q`` is 0.15 of each axis's largest ``|k|``, so that it is
    about 1e-5 of its peak at the box's edge. On these grids every active sample is
    admitted, so the active band is the mask.
    """
    spectrum = np.exp(-(((grid.omega - grid.omega0) / (0.1 * grid.omega0)) ** 2))
    q_x, q_y = crystal.crystal_columns(space)
    beam = np.exp(
        -((q_x / (0.15 * max(np.max(np.abs(q_x)), 1.0))) ** 2)
        - (q_y / (0.15 * max(np.max(np.abs(q_y)), 1.0))) ** 2
    )
    box = crystal.product_box(space, margin)
    launch = np.zeros((space.n_columns, 2, grid.n_omega), complex)
    launch[:, 0, :] = (beam * box)[:, None] * (spectrum * grid.active_mask)
    return launch


def _assemble(kind: CrystalKind, **changes: object):
    space = changes.pop("space", None) or _space(kind)
    arguments: dict[str, object] = {
        "grid": _GRID,
        "space": space,
        "medium": _MEDIUM,
        "orientation": _ORIENTATION,
        "frame": _FRAME,
        "thresholds": _THRESHOLDS,
        "controller": _CONTROLLER,
        "save_planes": [_LENGTH / 2, _LENGTH],
        "dz_max": _LENGTH / 8,
        "dz_init": _LENGTH / 100,
    }
    arguments |= changes
    if "launch" not in arguments:
        assert isinstance(space, PlaneWaveGrid | FreeGrid)
        arguments["launch"] = _launch(space)
    grid, space_ = arguments.pop("grid"), arguments.pop("space")
    medium, orientation = arguments.pop("medium"), arguments.pop("orientation")
    launch = arguments.pop("launch")
    # Past the import hook's wrappers, so that a refusal is the function's own, as in
    # production, where the hook is not installed.
    return inspect.unwrap(assembly.assemble_crystal)(
        grid, space_, medium, orientation, launch, **arguments
    )


@pytest.mark.parametrize("kind", _KINDS)
def test_assemble_crystal_builds_a_valid_problem_of_each_kind(kind):
    # SEP 8 sections 6.4 and 6.5: a crystal problem of each kind, with its tables in
    # exact agreement with the grid, the frame and the transform.
    space = _space(kind)
    problem, request = _assemble(kind, space=space)
    route, tables = problem.route, problem.route.tables
    assert route.kind == kind
    assert problem.shape == (space.n_columns, 2, _GRID.n_omega)
    assert problem.flags.constant_linop
    assert not problem.flags.has_noise
    assert problem.linear.power_weight is None
    assert problem.responses.separable is None
    validate_run(problem, request)

    # The column weights are the geometry's spectral weights, unchanged, and 1 on the
    # plane wave, which has one node and one mode.
    geometry = route.transform.geometry
    if kind == "plane_wave":
        assert geometry is None
        assert route.transform.n_nodes == 1
        assert route.transform.n_modes == 1
        assert np.array_equal(tables.column_weight, np.ones(1))
    else:
        assert tables.column_weight is geometry.spectral_weights
    # No transverse design: zero ramp. A direct frame's group delay, exactly.
    assert route.transverse is None
    assert np.array_equal(tables.transverse_rate, np.zeros(space.n_columns))
    assert tables.beta1 == _BETA1
    # Column c solved at 0.0 - k^(s)_c, x fastest, the sign of zero included.
    q_x, q_y = crystal.crystal_columns(space)
    expected = np.column_stack((q_x, q_y))
    assert np.array_equal(tables.q, expected)
    assert np.array_equal(np.signbit(tables.q), np.signbit(expected))
    assert not np.any(np.signbit(tables.q[0]))
    assert tables.evanescent_rate == EVANESCENT_RATE
    assert np.array_equal(tables.d_lab, _MEDIUM.d_lab(_ORIENTATION))
    assert np.array_equal(tables.spectral_rate, np.zeros(_GRID.n_omega))
    assert np.array_equal(
        tables.product_box, crystal.product_box(space, _THRESHOLDS.product_margin)
    )
    assert problem.split_crossing is None
    assert request.stepper.dz_max == _LENGTH / 8


def test_assemble_crystal_takes_a_branch_frame_group_delay():
    # SEP 8 section 4.8: a branch frame's beta1 is the frame's own group delay.
    frame = CrystalFrame.branch("slow", wavelength=1e-6)
    problem, _ = _assemble("plane_wave", frame=frame)
    expected = frame_group_delay(
        frame,
        _MEDIUM,
        _ORIENTATION,
        separation_margin=_THRESHOLDS.separation_margin,
    )
    assert problem.route.tables.beta1 == expected


def test_assemble_crystal_prefactor_meets_the_seam_rules():
    # SEP 8 sections 6.4 and 6.8: the assembled prefactor is -i omega crop / (2 eps0
    # c) broadcast over columns and branches, a C-contiguous frozen copy that passes
    # the production array checks.
    problem, _ = _assemble("cartesian")
    constant = problem.responses.prefactor_constant
    assert constant is not None
    assert constant.flags.c_contiguous and not constant.flags.writeable
    vector = crystal.crystal_prefactor_values(
        _GRID.omega, _GRID.active_mask, _GRID.crop_scale
    )
    assert np.array_equal(constant, np.broadcast_to(vector, problem.shape))
    problem._check_arrays(None)


def test_assemble_crystal_refusals():
    # SEP 8 section 5.5: each input the route cannot run is refused by name. A medium
    # with chi3 is admitted (test_assemble_crystal_admits_a_kerr_coefficient), and an
    # envelope grid that qualifies (test_assembly_builds_on_a_moved_envelope_grid).
    with pytest.raises(TranslationError, match=r"field or an envelope grid.*Plane"):
        _assemble(
            "plane_wave",
            grid=PlaneWaveGrid(),
            launch=np.zeros((1, 2, _GRID.n_omega), complex),
        )
    with pytest.raises(TranslationError, match=r"spatial_absorber.*plane wave"):
        _assemble("plane_wave", spatial_absorber=SpatialAbsorber(real_space=False))
    for shape in ((2, 2, _GRID.n_omega), (16, 1, _GRID.n_omega), (16, 2, 7)):
        with pytest.raises(TranslationError, match=r"launch must have shape"):
            _assemble("line", launch=np.zeros(shape, complex))
    with pytest.raises(TranslationError, match="RadialGrid"):
        _assemble(
            "plane_wave",
            space=RadialGrid(3e-4, 16),
            launch=np.zeros((16, 2, _GRID.n_omega), complex),
        )
    with pytest.raises(TranslationError, match="positive position"):
        _assemble("plane_wave", save_planes=[])
    # The product margin's bound is the thresholds' own: 2/3 at most.
    with pytest.raises(CrystalError, match="product_margin"):
        dataclasses.replace(_THRESHOLDS, product_margin=0.7)


def test_assemble_crystal_refuses_insufficient_product_support():
    # SEP 8 sections 5.5 and 6.7: a quadratic product reaches twice the highest active
    # frequency, which the fine grid's Nyquist frequency must hold. The least field
    # grid ffac (2.2) puts it near 1.1 omega_max, below; the default 6 near 3 omega_max.
    def holds(grid: FieldGrid) -> bool:
        return grid.omega_fine[-1] >= 2.0 * grid.omega[grid.active_mask].max()

    limits = (_LENGTH, 1e-6, (5e-7, 2e-6), 1e-13)
    coarse = FieldGrid.from_limits(*limits, ffac=2.2)
    fine = FieldGrid.from_limits(*limits, ffac=6.0)
    assert not holds(coarse)
    assert holds(fine)
    highest = float(coarse.omega[coarse.active_mask].max())
    nyquist = float(coarse.omega_fine[-1])
    with pytest.raises(TranslationError, match="product support") as refusal:
        _assemble("plane_wave", grid=coarse, launch=_launch(PlaneWaveGrid(), coarse))
    message = str(refusal.value)
    assert repr(nyquist) in message
    assert repr(highest) in message
    assert "ffac = 2.2" in message
    problem, _ = _assemble(
        "plane_wave", grid=fine, launch=_launch(PlaneWaveGrid(), fine)
    )
    assert problem.shape[2] == fine.n_omega


_KERR = 5e-22
"""A test value of chi3, m^2/V^2."""

_KERR_THRESHOLDS = dataclasses.replace(_THRESHOLDS, product_margin=0.45)
"""_THRESHOLDS with a margin below one half (a test value), as a Kerr term needs."""


@pytest.mark.parametrize("chi3", [None, 5e-22], ids=["chi2", "chi2+kerr"])
def test_assemble_crystal_refuses_a_field_grid_with_no_active_bin(chi3):
    # A window of 1e-13 s spaces the bins 2.07e12 rad/s apart, and no bin lies in the
    # active band of a 1 to 2 mm window, (0.5 omega_min, omega_max_window) = (4.71e11,
    # 2.07e12) rad/s: nothing would propagate, and the Nyquist rule's maximum over the
    # active bins has nothing to take. Refused by name, with or without a Kerr term
    # (whose own rule finds nothing to fold and passes).
    empty = FieldGrid.from_limits(_LENGTH, 1e-6, (1e-3, 2e-3), 1e-13, ffac=4.4)
    assert not np.any(empty.active_mask)
    medium = _MEDIUM if chi3 is None else _kerr_medium(chi3)
    with pytest.raises(TranslationError, match="needs an active band") as refusal:
        _assemble(
            "plane_wave",
            grid=empty,
            medium=medium,
            thresholds=_KERR_THRESHOLDS,
            launch=np.zeros((1, 2, empty.n_omega), complex),
        )
    message = str(refusal.value)
    assert f"n_omega = {empty.n_omega} bins" in message
    assert repr(empty.d_omega) in message
    assert repr(empty.omega_max_window) in message


def _assemble_kerr(kind: CrystalKind, **changes: object):
    """`_assemble` under the Kerr thresholds, the launch in their box."""
    space = changes.get("space") or _space(kind)
    assert isinstance(space, PlaneWaveGrid | FreeGrid)
    grid = changes.get("grid", _GRID)
    assert isinstance(grid, FieldGrid)
    arguments: dict[str, object] = {
        "thresholds": _KERR_THRESHOLDS,
        "launch": _launch(space, grid, _KERR_THRESHOLDS.product_margin),
    }
    return _assemble(kind, **(arguments | changes))


_EDGE = FieldGrid.from_limits(_LENGTH, 1e-6, (5e-7, 2e-6), 1e-13, ffac=4.4)
"""A grid whose fine Nyquist bin is exactly twice its highest active bin (192, 96)."""

_ABOVE_EDGE = FieldGrid.from_limits(_LENGTH, 1030e-9, (5e-7, 2e-6), 48e-15, ffac=4.45)
"""A grid whose fine Nyquist bin is one above twice its highest active bin (81, 40)."""


@pytest.mark.parametrize("kind", _KINDS)
@pytest.mark.parametrize("chi3", [_KERR, -_KERR, 0.0, None])
def test_assemble_crystal_admits_a_kerr_coefficient(kind, chi3):
    # SEP 8 sections 4.10 and 6.5 item 7: a medium with chi3 builds and validates on
    # every kind, and the tables carry the medium's coefficient (a negative one is
    # self-defocusing); None crosses the seam as 0.0, no Kerr term.
    problem, request = _assemble_kerr(
        kind, medium=biaxial_medium(1.5, 1.6, 1.7, chi3=chi3)
    )
    validate_run(problem, request)
    tables = crystal_tables_of(problem.route)
    assert tables is not None
    assert tables.chi3 == (0.0 if chi3 is None else chi3)
    assert type(tables.chi3) is float


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_the_kerr_term_s_temporal_rule_is_strict_at_the_nyquist_edge(sign):
    # SEP 8 section 6.7: a cubic product of the highest active bin h reaches 3 h,
    # which the fine Nyquist bin N folds back to 2 N - 3 h, above the band only when
    # N > 2 h. At N = 2 h (from_limits at ffac 4.4) it lands on bin h: refused with
    # chi3 of either sign (aliasing does not depend on it), naming both indices and
    # an ffac that suffices; one bin more is admitted; without chi3 (None or 0.0)
    # the quadratic rule admits equality, as before.
    assert kerr_bins(_EDGE) == (192, 96)
    assert kerr_bins(_ABOVE_EDGE) == (81, 40)
    kerr = biaxial_medium(1.5, 1.6, 1.7, chi3=sign * _KERR)
    with pytest.raises(TranslationError) as refused:
        _assemble_kerr("plane_wave", grid=_EDGE, medium=kerr)
    message = str(refused.value)
    for words in (
        "insufficient temporal product support for the Kerr term",
        "Nyquist bin index 192 is not above twice the highest active bin index, "
        "2 x 96 = 192",
        "folds back to bin 2 x 192 - 3 x 96 = 96",
        "ffac = 4.4",
        "ffac of about 4.5 or more",
    ):
        assert words in message, words
    suggested = FieldGrid.from_limits(_LENGTH, 1e-6, (5e-7, 2e-6), 1e-13, ffac=4.5)
    nyquist, highest = kerr_bins(suggested)
    assert nyquist > 2 * highest
    problem, _ = _assemble_kerr("plane_wave", grid=_ABOVE_EDGE, medium=kerr)
    tables = crystal_tables_of(problem.route)
    assert tables is not None and tables.chi3 == sign * _KERR
    for none in (None, 0.0):
        _assemble(
            "plane_wave",
            grid=_EDGE,
            medium=biaxial_medium(1.5, 1.6, 1.7, chi3=none),
            launch=_launch(PlaneWaveGrid(), _EDGE),
        )


_FEW_BINS = FieldGrid.from_limits(_LENGTH, 8e-7, (7e-7, 9e-7), 1e-14, ffac=2.9)
"""A grid of nine bins, active 3 to 6, whose Nyquist bin 8 is far below 2 x 6."""


def _aliased_bin(grid: FieldGrid, index: int) -> int:
    """The bin a real tone at bin `index` lands on when sampled on the fine grid.

    Independent of the code under test: a cosine of that frequency is sampled on the
    grid's ``n_to`` fine times and the bin of its largest spectral magnitude read.
    """
    spacing = float(grid.omega[1] - grid.omega[0])
    tone = np.cos(index * spacing * np.asarray(grid.t_fine))
    return int(np.argmax(np.abs(np.fft.rfft(tone))))


def _suggested_ffac(message: str) -> float:
    found = re.search(r"build it with ffac of about ([0-9.]+) or more", message)
    assert found is not None, message
    return float(found.group(1))


def test_following_the_kerr_term_s_suggested_ffac_is_admitted():
    # SEP 8 section 6.7: away from its 4.5 floor the suggestion is the least tenth
    # that, at the grid's bin spacing, puts the Nyquist bin N above 2 h (N scales
    # with ffac: N ffac' / ffac > 2 h, that is ffac' >= ffac (2 h + 1) / N); and a
    # grid rebuilt with it is admitted. On nine bins (N = 8, h = 6) it is 4.8, where
    # ffac 2 h / N would give 4.4, below the floor.
    nyquist, highest = kerr_bins(_FEW_BINS)
    assert (nyquist, highest) == (8, 6)
    kerr = biaxial_medium(1.5, 1.6, 1.7, chi3=_KERR)
    with pytest.raises(TranslationError) as refused:
        _assemble_kerr("plane_wave", grid=_FEW_BINS, medium=kerr)
    suggested = _suggested_ffac(str(refused.value))
    assert suggested == 4.8
    assert suggested * nyquist / _FEW_BINS.ffac >= 2 * highest + 1
    assert (suggested - 0.1) * nyquist / _FEW_BINS.ffac < 2 * highest + 1
    rebuilt = FieldGrid.from_limits(_LENGTH, 8e-7, (7e-7, 9e-7), 1e-14, ffac=suggested)
    nyquist, highest = kerr_bins(rebuilt)
    assert nyquist > 2 * highest
    problem, _ = _assemble_kerr("plane_wave", grid=rebuilt, medium=kerr)
    tables = crystal_tables_of(problem.route)
    assert tables is not None and tables.chi3 == _KERR


@pytest.mark.parametrize(
    ("grid", "lands", "where"),
    [
        (
            FieldGrid.from_limits(_LENGTH, 1e-6, (5e-7, 2e-6), 1e-13, ffac=3.0),
            "folds back, modulo the period 2 x 128, to bin 23, onto the band",
            (11, 93),
        ),
        (
            _FEW_BINS,
            "folds back, modulo the period 2 x 8, to bin 2, outside the active bins "
            "3 to 6",
            (3, 6),
        ),
    ],
    ids=["onto-the-band", "below-the-band"],
)
def test_the_kerr_refusal_names_the_bin_a_wrapped_product_lands_on(grid, lands, where):
    # Where 3 h exceeds the period 2 N the cubic product wraps before it folds: the
    # refusal names the bin it lands on, the one a sampled tone at 3 h shows (never
    # the negative 2 N - 3 h), whether that bin is in the active band, and that the
    # grid cannot hold the quadratic products either (N < 2 h).
    nyquist, highest = kerr_bins(grid)
    lowest = round(float(grid.omega[grid.active_mask].min() / grid.omega[1]))
    assert (lowest, highest) == where
    assert 3 * highest > 2 * nyquist
    landed = _aliased_bin(grid, 3 * highest)
    assert f"to bin {landed}," in lands
    kerr = biaxial_medium(1.5, 1.6, 1.7, chi3=_KERR)
    with pytest.raises(TranslationError) as refused:
        _assemble_kerr("plane_wave", grid=grid, medium=kerr)
    message = str(refused.value)
    assert lands in message
    assert "cannot hold the quadratic products either" in message
    assert " - 3 x " not in message


@pytest.mark.parametrize("kind", _KINDS)
def test_the_problem_s_own_check_applies_the_kerr_term_s_temporal_rule(kind):
    # SEP 8 section 6.7 at the seam: tables given a Kerr coefficient on a problem
    # whose grid has N = 2 h are refused by the problem's validation, with the
    # assembly's text, so that a second assembler cannot hand the kernel aliased
    # cubic products; with no Kerr term, or one bin more, the problem stands.
    space = _space(kind)
    edge, _ = _assemble(
        kind,
        grid=_EDGE,
        thresholds=_KERR_THRESHOLDS,
        launch=_launch(space, _EDGE, _KERR_THRESHOLDS.product_margin),
    )
    above, _ = _assemble_kerr(kind, grid=_ABOVE_EDGE)

    def with_chi3(problem, chi3: float):
        tables = crystal_tables_of(problem.route)
        assert tables is not None
        route = dataclasses.replace(
            problem.route, tables=dataclasses.replace(tables, chi3=chi3)
        )
        return dataclasses.replace(problem, route=route)

    with pytest.raises(TranslationError) as refused:
        with_chi3(edge, _KERR).validate()
    expected = assembly.kerr_support_refusal(_EDGE, _KERR, 0.45)
    assert expected is not None
    assert str(refused.value) == expected
    with_chi3(edge, 0.0).validate()
    with_chi3(above, -_KERR).validate()


@pytest.mark.parametrize("sign", [1.0, -1.0])
@pytest.mark.parametrize("kind", _KINDS)
def test_the_kerr_term_s_transverse_rule_is_below_one_half(kind, sign):
    # SEP 8 section 6.7, the one-half rule, strict: with chi3 of either sign, the
    # float below 0.5 is admitted and 0.5 itself refused by name, with the value and
    # the remedy (the box includes its edge, whose column's cube folds onto the
    # opposite edge); without chi3, the next test. The text is true on the plane
    # wave, which has no transverse axis: the margin is a stated threshold on every
    # kind.
    kerr = biaxial_medium(1.5, 1.6, 1.7, chi3=sign * _KERR)
    below = dataclasses.replace(_THRESHOLDS, product_margin=math.nextafter(0.5, 0.0))
    _assemble_kerr(kind, medium=kerr, thresholds=below)
    with pytest.raises(TranslationError) as refused:
        _assemble_kerr(kind, medium=kerr, thresholds=_THRESHOLDS)
    message = str(refused.value)
    assert "product_margin = 0.5" in message
    assert "(the one-half rule, SEP 8 section 6.7;" in message
    assert "below one half, on every kind, the plane wave included" in message
    assert "each transverse axis" not in message
    assert message.endswith("state product_margin < 0.5")


@pytest.mark.parametrize("margin", [0.5, 2.0 / 3.0])
@pytest.mark.parametrize("chi3", [None, 0.0])
@pytest.mark.parametrize("kind", _KINDS)
def test_without_the_kerr_term_a_margin_of_one_half_is_admitted(kind, chi3, margin):
    # SEP 8 section 6.7: without chi3 (None or 0.0) the quadratic's rule holds, so
    # 0.5 and the quadratic's 2/3 are admitted as before.
    thresholds = dataclasses.replace(_THRESHOLDS, product_margin=margin)
    _assemble(
        kind, medium=biaxial_medium(1.5, 1.6, 1.7, chi3=chi3), thresholds=thresholds
    )


@pytest.mark.parametrize("kind", _KINDS)
def test_assemble_crystal_refuses_a_launch_off_the_mask_or_box(kind):
    # SEP 8 sections 4.5 and 6.7: a launch with content off the sample mask (an
    # inactive bin is off it) or outside the product box is refused through the entry
    # point, however small.
    space = _space(kind)
    off_mask = _launch(space)
    off_mask[0, 1, int(np.flatnonzero(~_GRID.active_mask)[0])] = 1e-300
    with pytest.raises(TranslationError, match="exactly zero off the crystal"):
        _assemble(kind, space=space, launch=off_mask)
    if kind != "plane_wave":
        box = crystal.product_box(space, _THRESHOLDS.product_margin)
        off_box = _launch(space)
        off_box[int(np.flatnonzero(~box)[0]), 0, _GRID.active_mask] = 1e-300
        with pytest.raises(TranslationError, match="outside their product box"):
            _assemble(kind, space=space, launch=off_box)


@pytest.mark.parametrize("kind", ["line", "cartesian"])
def test_a_handed_over_state_may_fill_columns_outside_the_box(kind):
    # SEP 62 section 4.8: a state handed over from another run's plane is held to the
    # mask alone. Without the flag one sample outside the product box is refused, at
    # assembly and by the problem's own check; with it, it is launched as given. The
    # plane wave's one column lies in its box, so it has no such case.
    space = _space(kind)
    box = crystal.product_box(space, _THRESHOLDS.product_margin)
    launch = _launch(space)
    column = int(np.flatnonzero(~box)[0])
    bin_ = int(np.flatnonzero(_GRID.active_mask)[0])
    launch[column, 0, bin_] = 1e-3
    with pytest.raises(TranslationError, match="outside their product box"):
        _assemble(kind, space=space, launch=launch)
    problem, request = _assemble(kind, space=space, launch=launch, handed_over=True)
    tables = crystal_tables_of(problem.route)
    assert tables is not None
    assert tables.handed_over is True
    # The box itself is recorded as before, and the state is not cut.
    assert np.array_equal(tables.product_box, box)
    assert problem.initial.field0.tobytes() == launch.tobytes()
    validate_run(problem, request)
    held_to_box = dataclasses.replace(
        problem,
        route=dataclasses.replace(
            problem.route, tables=dataclasses.replace(tables, handed_over=False)
        ),
    )
    with pytest.raises(TranslationError, match="outside their product box"):
        held_to_box.validate()


@pytest.mark.parametrize("flag", [1, None, np.True_, "yes"])
def test_a_handed_over_flag_that_is_not_a_bool_is_refused(flag):
    with pytest.raises(TranslationError, match=r"handed_over must be a bool, got a"):
        _assemble("line", handed_over=flag)


@pytest.mark.parametrize("kind", _KINDS)
def test_the_handed_over_flag_changes_no_array(kind):
    # The flag changes what is checked, not what runs: for a launch inside the box the
    # two problems agree to the bit, the flag apart.
    plain, plain_request = _assemble(kind)
    handed, handed_request = _assemble(kind, handed_over=True)
    ours, theirs = _walk_arrays(handed, None), _walk_arrays(plain, None)
    assert [name for name, _ in ours] == [name for name, _ in theirs]
    for (name, mine), (_, other) in zip(ours, theirs, strict=True):
        assert mine.tobytes() == other.tobytes(), name
    assert handed_request.stepper.dz_max == plain_request.stepper.dz_max
    assert handed_request.stepper.dz_init == plain_request.stepper.dz_init
    assert plain.route.tables.handed_over is False


@pytest.mark.parametrize("kind", _KINDS)
def test_the_mask_holds_for_a_handed_over_state(kind):
    # SEP 62 section 4.8: only the box is lifted. A sample off the mask, here on an
    # inactive bin and on the plane wave's or a box column, or outside the box, is
    # refused at assembly and by the problem's own check, and the message no longer
    # names the box.
    space = _space(kind)
    box = crystal.product_box(space, _THRESHOLDS.product_margin)
    inactive = int(np.flatnonzero(~_GRID.active_mask)[0])
    columns = [0] if kind == "plane_wave" else [0, int(np.flatnonzero(~box)[0])]
    match = r"off the crystal tables' mask; 1 sample\(s\) are not"
    problem, _ = _assemble(kind, space=space, handed_over=True)
    for column in columns:
        launch = _launch(space)
        launch[column, 1, inactive] = 1e-300
        with pytest.raises(TranslationError, match=match):
            _assemble(kind, space=space, launch=launch, handed_over=True)
        spoiled = dataclasses.replace(
            problem, initial=dataclasses.replace(problem.initial, field0=hold(launch))
        )
        with pytest.raises(TranslationError, match=match):
            spoiled.validate()


def _off_mask_case():
    """A line whose steep samples at low frequency fall below the cutoff, in the box."""
    thresholds = dataclasses.replace(_THRESHOLDS, cutoff_fraction=1.4)
    medium = uniaxial_medium(1.66, 1.55)
    orientation = CrystalOrientation.from_wave_normal(1.2, 0.0)
    return thresholds, medium, orientation, LineGrid(8e-6, 16)


def test_off_mask_case_has_off_mask_samples_in_the_box():
    thresholds, medium, orientation, space = _off_mask_case()
    branches = crystal.branch_tiles(
        medium, orientation, _GRID, space, frame=_FRAME, thresholds=thresholds
    )
    box = crystal.product_box(space, thresholds.product_margin)
    off = ~branches.admitted & _GRID.active_mask
    assert np.count_nonzero(off[box]) > 0


def test_assemble_crystal_refuses_a_launch_off_the_mask_in_the_band(monkeypatch):
    # SEP 8 section 4.5: an admitted column's sample below the cutoff, in the band and
    # in the box, is off the mask. The box half of the refusal shares its message and
    # runs before the branch tables; the mask half runs after them, so the tables
    # having been built shows which fired.
    thresholds, medium, orientation, space = _off_mask_case()
    branches = crystal.branch_tiles(
        medium, orientation, _GRID, space, frame=_FRAME, thresholds=thresholds
    )
    box = crystal.product_box(space, thresholds.product_margin)
    column, bin_ = np.argwhere(~branches.admitted & _GRID.active_mask & box[:, None])[0]
    launch = np.zeros((space.n_columns, 2, _GRID.n_omega), complex)
    launch[column, 0, bin_] = 1.0
    built = []

    def spy(*args, **kwargs):
        built.append(None)
        return crystal.branch_tiles(*args, **kwargs)

    monkeypatch.setattr(assembly, "branch_tiles", spy)
    with pytest.raises(
        TranslationError, match=r"1 sample\(s\) are not, share 1\.000e\+00"
    ):
        _assemble(
            "line",
            space=space,
            medium=medium,
            orientation=orientation,
            thresholds=thresholds,
            launch=launch,
        )
    assert len(built) == 1


class _SpyMedium(SpatialMedium):
    """A reference medium that records the attributes read once it is armed."""

    def __getattribute__(self, name: str):
        reads = object.__getattribute__(type(self), "reads")
        # Only reads from outside the object: its own methods read their own fields.
        caller = sys._getframe(1).f_locals.get("self")
        if reads is not None and not name.startswith("__") and caller is not self:
            reads.append(("medium", name))
        return object.__getattribute__(self, name)

    reads: list[tuple[str, str]] | None = None


class _SpyDispersion(SpatialDispersion):
    """A reference dispersion that records the attributes read once it is armed."""

    def __getattribute__(self, name: str):
        reads = object.__getattribute__(type(self), "reads")
        # Only reads from outside the object: its own methods read their own fields.
        caller = sys._getframe(1).f_locals.get("self")
        if reads is not None and not name.startswith("__") and caller is not self:
            reads.append(("dispersion", name))
        return object.__getattribute__(self, name)

    reads: list[tuple[str, str]] | None = None


def test_transverse_design_reads_only_the_grid_and_the_index():
    # SEP 8 section 6.4 with SEP 40: the scalar transverse design of a crystal reads
    # the reference dispersion's time grid and its medium's index alone, so the
    # reference medium standing in for the crystal sets nothing else.
    space = _COLLAR_LINE
    reference = assembly._reference_dispersion(_MEDIUM, _GRID, _FRAME)
    medium = _SpyMedium(material=reference.medium.material)
    spy = _SpyDispersion(medium, reference.grid, reference.frame)
    launch = _launch(space)
    reads: list[tuple[str, str]] = []
    _SpyMedium.reads = _SpyDispersion.reads = reads
    try:
        design = resolve_transverse(_SPATIAL, space, spy, launch, _LENGTH)
        checked = checked_design(design, space, spy, launch, _LENGTH)
    finally:
        _SpyMedium.reads = _SpyDispersion.reads = None
    assert design.has_collar
    assert checked.check  # the design check ran
    assert {name for owner, name in reads if owner == "dispersion"} == {
        "grid",
        "medium",
    }
    # The design check also reads the medium's transverse index profile (SEP 57), to
    # march a guided launch; the reference medium has none, so it sets nothing there.
    assert {name for owner, name in reads if owner == "medium"} <= {
        "index",
        "parameter_paths",
        "profile",
    }
    assert ("medium", "index") in reads
    assert reference.medium.profile is None


def test_reference_dispersion_takes_the_least_index_at_the_frame():
    # The least principal index at the frame's frequency: 1.5 of (1.5, 1.6, 1.7), and
    # 1.55 of the uniaxial (1.66, 1.55) at a branch frame's wavelength.
    reference = assembly._reference_dispersion(_MEDIUM, _GRID, _FRAME)
    assert reference.medium.material is _MEDIUM.permittivity[0]
    uniaxial = uniaxial_medium(1.66, 1.55)
    frame = CrystalFrame.branch("slow", wavelength=1e-6)
    reference = assembly._reference_dispersion(uniaxial, _GRID, frame)
    assert reference.medium.material is uniaxial.permittivity[2]


def test_reference_dispersion_reads_the_index_at_the_branch_frames_wavelength():
    # A branch frame away from the grid's reference: an ordinary index with one pole
    # at 0.3 um, n_o^2 = 1 + 1.31 lambda^2 / (lambda^2 - 0.09), is 1.562 at the grid's
    # 1 um and 1.535 at 1.6 um, against n_e = 1.55, so the least index changes model
    # between the two. At a 1.6 um frame the ordinary model is taken, not the
    # extraordinary one taken at the grid's reference.
    ordinary = SellmeierGlass(
        name="test",
        source="one pole",
        wavelength_range=(2e-7, 5e-6),
        citation="a test index with a pole at 0.3 um",
        poles=((1.31, 0.3),),
    )
    medium = uniaxial_medium(ordinary, 1.55)
    for wavelength, below in ((1e-6, False), (1.6e-6, True)):
        omega = np.array([2.0 * math.pi * C / wavelength])
        n_o = math.sqrt(float(medium.principal_permittivity(omega)[0, 0]))
        assert (n_o < 1.55) is below, (wavelength, n_o)
    assert _GRID.reference_wavelength == 1e-6
    at_grid = assembly._reference_dispersion(medium, _GRID, CrystalFrame.direct(_BETA1))
    assert at_grid.medium.material is medium.permittivity[2]
    frame = CrystalFrame.branch("ordinary", wavelength=1.6e-6)
    at_frame = assembly._reference_dispersion(medium, _GRID, frame)
    assert at_frame.medium.material is medium.permittivity[0]


@pytest.mark.parametrize(
    ("kind", "specification"),
    [("line", _SPATIAL), ("cartesian", SpatialAbsorber(real_space=False))],
)
def test_transverse_ramp_enters_the_operator_and_the_tables(kind, specification):
    # SEP 8 section 6.4 with SEP 40: the design's ramp is the tables' transverse rate
    # exactly, the operator carries half of it as a power rate, and the collar, when
    # one is asked for, is the transform's real-space absorber. The Cartesian grid of
    # 16 x 8 has no room for a collar and takes the ramp alone.
    space = _COLLAR_LINE if kind == "line" else _space(kind)
    # A largest step of a metre, so that the design's limits are what hold it.
    problem, request = _assemble(
        kind, space=space, spatial_absorber=specification, dz_max=1.0
    )
    bare, _ = _assemble(kind, space=space)
    design = problem.route.transverse
    assert design is not None
    assert design.has_collar == specification.real_space
    tables = problem.route.tables
    assert np.array_equal(tables.transverse_rate, design.ramp_rate)
    assert np.any(design.ramp_rate > 0.0)
    # With no spectral absorber, D = -i (k_z - beta1 omega) - alpha_T / 2 on the band:
    # the real part is exactly minus half the ramp, the imaginary part the bare one's.
    active = _GRID.active_mask
    with_ramp = problem.linear.phi_constant[..., active]
    without = bare.linear.phi_constant[..., active]
    on_mask = np.broadcast_to(tables.admitted[:, None, active], with_ramp.shape)
    half = np.broadcast_to((design.ramp_rate / 2)[:, None, None], with_ramp.shape)
    assert np.array_equal(with_ramp.real[on_mask], -half[on_mask])
    assert np.array_equal(with_ramp.imag, without.imag)
    geometry = problem.route.transform.geometry
    collar = (
        np.zeros(space.n_columns) if design.collar_rate is None else design.collar_rate
    )
    assert np.array_equal(geometry.absorber_rate, collar)
    assert np.any(geometry.absorber_rate > 0.0) == specification.real_space
    # The ramp's exponent budget and the collar's crossing limit hold the largest
    # step (SEP 40 sections 4.7 and 6), exactly as the general assembly's rule sets.
    expected = min(1.0, LOG_DBL_MAX / design.ramp_strength, design.crossing_step)
    assert expected < 1.0
    assert request.stepper.dz_max == expected


@pytest.mark.parametrize("kind", _KINDS)
def test_split_crossing_reads_the_admitted_samples(kind):
    # SEP 8 section 6.4: under the split temporal collar the walk-off is read on the
    # sample mask, and the launch's occupancy with unit column weights.
    problem, request = _assemble(
        kind, absorber=absorber(_GRID), absorber_scheme="split_step"
    )
    crossing = problem.split_crossing
    assert crossing is not None
    tables = problem.route.tables
    # The sample mask reaches walk_off_buckets as a per-channel band (SEP 55's form,
    # one row per transverse column, serving both branches).
    band = _GRID.active_mask[None, :] & tables.admitted
    buckets, fastest = walk_off_buckets(problem.linear, _GRID.omega, band)
    assert np.array_equal(crossing.buckets, buckets)
    assert crossing.fastest == fastest
    # Exact: a sample off the band reads no rate and is in the slowest bucket.
    slowest = split_rate_buckets(np.zeros(1))[0]
    assert np.all(crossing.buckets[~band] == slowest)
    occupancy = crossing.occupancy(problem.initial.field0, None)
    assert np.array_equal(
        occupancy,
        SplitCrossing(buckets, crossing.width).occupancy(problem.initial.field0, None),
    )
    assert crossing.launch_limit == crossing.limit(occupancy)
    assert request.stepper.dz_max == min(_LENGTH / 8, crossing.launch_limit)
    assert np.array_equal(tables.spectral_rate, absorber(_GRID).spectral_rate)


def test_split_crossing_limit_is_the_physical_walk_off_on_the_mask():
    # SEP 8 section 6.4. The off-mask samples of the dense operator are real, so a
    # difference across the mask's edge reads the whole k_z - beta1 omega as a phase
    # slope. Read on the mask, the fastest occupied rate is the physical one.
    #
    # Expected value: the launch fills branch 0, the slow (ordinary, n_o = 1.66)
    # branch, on every admitted sample in the box. Its root is
    # k_z = sqrt(n_o^2 omega^2 / c^2 - q^2), so its walk-off against the frame is
    # |n_o^2 omega / (c^2 k_z) - beta1|, largest near the cutoff. The bins take the
    # fastest of both branches: the extraordinary branch's rate is taken from its
    # solved roots by the difference of every pair of neighbouring admitted bins
    # (each centred difference the operator reads is the mean of two of these, so
    # none exceeds their largest) and asserted slower, so that the ordinary branch
    # sets the expected value. The limit is factor * width / rate at that rate's
    # bucket, whose edges are 10^(9/128) apart: the tolerance is one bucket, which
    # also covers the centred difference's departure from the derivative.
    thresholds, medium, orientation, space = _off_mask_case()
    beta1 = 1.6 / C
    frame = CrystalFrame.direct(beta1)
    branches = crystal.branch_tiles(
        medium, orientation, _GRID, space, frame=frame, thresholds=thresholds
    )
    box = crystal.product_box(space, thresholds.product_margin)
    occupied = branches.admitted & box[:, None]
    launch = np.zeros((space.n_columns, 2, _GRID.n_omega), complex)
    launch[:, 0, :] = occupied
    problem, _ = _assemble(
        "line",
        space=space,
        medium=medium,
        orientation=orientation,
        thresholds=thresholds,
        frame=frame,
        launch=launch,
        absorber=absorber(_GRID),
        absorber_scheme="split_step",
        dz_max=1.0,
    )
    crossing = problem.split_crossing
    assert crossing is not None
    q = problem.route.tables.q[:, 0]
    omega = _GRID.omega[None, :]
    # Unoccupied samples take a placeholder root of 1 rad/m, never read.
    k_z = np.sqrt(np.where(occupied, (1.66 * omega / C) ** 2 - q[:, None] ** 2, 1.0))
    rate = np.abs(1.66**2 * omega / (C**2 * k_z) - beta1)
    fastest = float(np.max(rate[occupied]))
    pairs = occupied[:, :-1] & occupied[:, 1:]
    phase = branches.k_z[:, 1, :] - beta1 * _GRID.omega
    extraordinary_rate = np.abs(np.diff(phase, axis=1) / np.diff(_GRID.omega))
    assert float(np.max(extraordinary_rate[pairs])) < fastest
    expected = crossing.factor * crossing.width / fastest
    bucket = 10.0 ** (9.0 / 128.0)
    assert expected / bucket <= crossing.launch_limit <= expected * bucket

    # The mask reaches the reading as a per-channel band: every active sample off it
    # is in the slowest bucket (exact: it reads no rate), while read over the active
    # band alone some of those samples are faster.
    slowest = split_rate_buckets(np.zeros(1))[0]
    off = _GRID.active_mask[None, :] & ~problem.route.tables.admitted
    assert np.any(off)
    assert np.all(crossing.buckets[off] == slowest)
    # Without the mask the edges read spurious fast rates and the limit falls short.
    buckets, fastest_any = walk_off_buckets(
        problem.linear, _GRID.omega, _GRID.active_mask
    )
    assert np.any(buckets[off] < slowest)
    unmasked = SplitCrossing(buckets, crossing.width, fastest=fastest_any)
    unmasked_limit = unmasked.limit(unmasked.occupancy(problem.initial.field0, None))
    assert unmasked_limit < expected / bucket
    assert split_bucket_rates(fastest_any)[0] >= split_bucket_rates()[0]
    assert math.isfinite(unmasked_limit)


def test_assemble_crystal_operator_is_the_branch_operator():
    # SEP 8 section 6.4: the assembled operator is crystal_operator rebuilt here from
    # the branch roots, the spectral absorber's rate (halved on the band), the
    # evanescent cap off the mask and beta1 on it, exactly: the off-mask case has
    # samples of all three kinds.
    thresholds, medium, orientation, space = _off_mask_case()
    boundary = absorber(_GRID)
    problem, _ = _assemble(
        "line",
        space=space,
        medium=medium,
        orientation=orientation,
        thresholds=thresholds,
        launch=np.zeros((space.n_columns, 2, _GRID.n_omega), complex),
        absorber=boundary,
    )
    branches = crystal.branch_tiles(
        medium, orientation, _GRID, space, frame=_FRAME, thresholds=thresholds
    )
    tables = problem.route.tables
    assert np.any(boundary.spectral_rate > 0.0)
    assert np.array_equal(tables.spectral_rate, boundary.spectral_rate)
    rebuilt = crystal.crystal_operator(
        branches.k_z,
        branches.admitted,
        omega=_GRID.omega,
        active=_GRID.active_mask,
        beta1=_BETA1,
        spectral_rate=np.asarray(boundary.spectral_rate),
        transverse_rate=np.zeros(space.n_columns),
        evanescent_rate=EVANESCENT_RATE,
        z_max=_LENGTH,
        margin=0.05,
    )
    assert rebuilt.phi_constant is not None
    assert np.array_equal(problem.linear.phi_constant, rebuilt.phi_constant)


@pytest.mark.parametrize("kind", _KINDS)
def test_assemble_crystal_tables_span_the_run_margin(kind):
    # Every table along z covers the run and the same margin past its end as the
    # linear operator: a margin other than the default reaches every one of them.
    margin = 0.3
    problem, request = _assemble(kind, margin=margin, absorber=absorber(_GRID))
    validate_run(problem, request)
    span = float(problem.linear.phi_breakpoints[-1])
    assert span == _LENGTH * (1.0 + margin)
    tables = {
        name: values
        for name, values in _walk_arrays(problem, None)
        if name.endswith("breakpoints")
    }
    assert {"responses.density.breakpoints", "responses.prefactor.breakpoints"} <= set(
        tables
    )
    for name, values in tables.items():
        assert float(values[0]) == 0.0, name
        assert float(values[-1]) == span, name


def test_assemble_crystal_names_the_frame_plane_normal():
    # SEP 8 sections 4.8 and 5.4: a biaxial crystal cut along principal axis 1 (the
    # non-critical cut, theta = pi/2) puts axes 2 and 3 both normal to z, so a
    # polarisation-label frame names its plane on the frame. Its optic axes lie in the
    # plane of axes 1 and 3, about 0.8 rad from z, far outside the line's 0.03 rad
    # degeneracy cone.
    orientation = CrystalOrientation.from_wave_normal(math.pi / 2, 0.0)
    frame = CrystalFrame.branch("in_plane", wavelength=1e-6, plane_normal_axis=2)
    problem, _ = _assemble("line", orientation=orientation, frame=frame)
    tables = problem.route.tables
    assert tables.frame is frame
    expected = frame_group_delay(
        frame, _MEDIUM, orientation, separation_margin=_THRESHOLDS.separation_margin
    )
    assert tables.beta1 == expected
    # Polarised along axis 3, n_3 = 1.7, dispersionless: beta1 = 1.7 / c.
    assert tables.beta1 == pytest.approx(1.7 / C, rel=1e-9)
    bare = CrystalFrame.branch("in_plane", wavelength=1e-6)
    with pytest.raises(
        CrystalError, match=r"CrystalFrame\.branch\(.*plane_normal_axis"
    ):
        _assemble("line", orientation=orientation, frame=bare)


def _refuse_branch_tiles(*_args: object, **_kwargs: object):
    raise AssertionError("branch_tiles was called before a cheap refusal")


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"propagator_mode": "tabulate"}, "refuses propagator_mode='tabulate'"),
        ({"dz_init": 1.0}, "step caps"),
        ({"dz_min": -1.0}, "step caps"),
        (
            {"space": LineGrid(3e-4, 16), "spatial_absorber": SpatialAbsorber()},
            "collar_fraction",
        ),
        (
            {"stats_spec": StatsSpec(names=("energy", "omega0"))},
            "omega0 is unavailable on the crystal route",
        ),
        ({"launch": "outside the box"}, "outside their product box"),
    ],
    ids=["tabulate", "dz_init", "dz_min", "transverse design", "statistics", "box"],
)
def test_assemble_crystal_refuses_cheaply_before_the_branch_tables(
    monkeypatch, changes, match
):
    # The refusals that need no branch table are raised before the tables are built,
    # which on a large grid take seconds to minutes and about 1.1 kB per sample.
    monkeypatch.setattr(assembly, "branch_tiles", _refuse_branch_tiles)
    if changes.get("launch") == "outside the box":
        space = _space("line")
        launch = _launch(space)
        outside = int(np.flatnonzero(~crystal.product_box(space, 0.5))[0])
        launch[outside, 1, _GRID.active_mask] = 1e-300
        changes = {"launch": launch}
    with pytest.raises(TranslationError, match=match):
        _assemble("line", **changes)


def test_split_crossing_rule_matches_the_general_assembly():
    # The crystal route's split-crossing rule is the general assembly's with a mask:
    # with every active bin admitted, they agree exactly on the same operator.
    problem, _ = _assemble(
        "line", absorber=absorber(_GRID), absorber_scheme="split_step"
    )
    active = np.broadcast_to(_GRID.active_mask, (16, _GRID.n_omega))
    launch = problem.initial.field0
    ours = assembly._split_crossing(
        problem.responses, problem.linear, _GRID, launch, active
    )
    theirs = general._split_crossing(
        problem.responses, problem.linear, _GRID, None, launch, None
    )
    assert ours is not None and theirs is not None
    assert np.array_equal(ours.buckets, theirs.buckets)
    assert (ours.width, ours.fastest, ours.launch_limit) == (
        theirs.width,
        theirs.fastest,
        theirs.launch_limit,
    )
    # The narrower edge of the temporal collar sets the width: an asymmetric collar,
    # its falling edge half its rising one, tells the narrower from the wider.
    collar = _GRID.t_collar
    narrow = dataclasses.replace(
        collar, zero_high=collar.one_high + collar.width_low / 2
    )
    asymmetric = dataclasses.replace(_GRID, t_collar=narrow)
    crossing = assembly._split_crossing(
        problem.responses, problem.linear, asymmetric, launch, active
    )
    assert crossing is not None
    assert crossing.width == narrow.width_high < narrow.width_low


@pytest.mark.parametrize("kind", _KINDS)
def test_check_crystal_admits_crystal_statistics_and_refuses_the_rest(kind):
    # SEP 8 section 6.5: the route's statistics translate; any other is refused by
    # name, at assembly and again at the run's validation.
    spec = StatsSpec(names=("energy", "absorbed_energy"))
    problem, request = _assemble(kind, stats_spec=spec)
    assert request.observation.stats.names == spec.names
    validate_run(problem, request)
    with pytest.raises(TranslationError, match=r"^omega0 is unavailable on the"):
        _assemble(kind, stats_spec=StatsSpec(names=("omega0",)))
    refused = request.for_run(stats=StatsSpec(names=("energy", "zdw")))
    with pytest.raises(TranslationError, match=r"^zdw is unavailable on the crystal"):
        validate_run(problem, refused)
    source = Path(assembly.__file__).resolve().parents[1]
    for path in source.rglob("*.py"):
        assert "arrive with SEP 8 Phase 1" not in path.read_text(encoding="utf-8")


def test_check_crystal_refuses_radial_widths_on_the_plane_wave():
    # A plane wave has one column and no transverse profile.
    with pytest.raises(TranslationError, match=r"^fwhm_r is unavailable on the plane"):
        _assemble("plane_wave", stats_spec=StatsSpec(names=("fwhm_r",)))
    _assemble("line", stats_spec=StatsSpec(names=("fwhm_r", "beam_radius")))


@pytest.mark.parametrize("kind", _KINDS)
def test_check_crystal_refuses_periodic_statistics(kind):
    # Nothing routes the between-planes channel to the crystal statistics yet.
    spec = StatsSpec(names=("energy",), periodic=("energy",))
    with pytest.raises(
        TranslationError,
        match=re.escape(
            "the crystal route takes no periodic statistics (StatsSpec.periodic): "
            "its statistics are taken at the planes alone, so give them in "
            "StatsSpec.names; got periodic ('energy',)"
        ),
    ):
        _assemble(kind, stats_spec=spec)


@pytest.mark.parametrize("kind", _KINDS)
@pytest.mark.parametrize("name", ["energy_window", "peak_power_window"])
def test_assemble_crystal_refuses_a_windowed_statistic_without_a_window(
    kind, name, monkeypatch
):
    # The other routes refuse it as they collect it; the crystal route's collector
    # is its own, so assembly refuses it by name, before any branch table is built.
    # With a window it is admitted.
    tables = assembly.branch_tiles

    def unbuilt(*args, **kwargs):
        raise AssertionError("the refusal comes before the branch tables")

    monkeypatch.setattr(assembly, "branch_tiles", unbuilt)
    with pytest.raises(TranslationError) as refused:
        _assemble(kind, stats_spec=StatsSpec(names=("energy", name)))
    assert str(refused.value) == (
        f"the {name!r} statistic needs at least one energy window: give "
        "StatsSpec(energy_windows=...) a row (omega_low, omega_high) in rad/s"
    )
    monkeypatch.setattr(assembly, "branch_tiles", tables)
    windows = np.array([[2.0e15, 3.0e15]])
    problem, _ = _assemble(
        kind, stats_spec=StatsSpec(names=(name,), energy_windows=windows)
    )
    assert problem.shape[1] == 2


@pytest.mark.parametrize("kind", _KINDS)
@pytest.mark.parametrize("name", ["energy_window", "peak_power_window"])
def test_validate_run_refuses_a_windowed_crystal_statistic_without_a_window(kind, name):
    # SEP 8 section 6.5: a request built for an assembled problem without the
    # assembler, as a backend's caller may, meets the same refusal at validation;
    # unrefused, the run would fail in the file writer on a dataset with no rows.
    problem, request = _assemble(kind)
    asked = describe_run(request.stepper, stats=StatsSpec(names=("energy", name)))
    with pytest.raises(TranslationError) as refused:
        validate_run(problem, asked)
    assert str(refused.value) == (
        f"the {name!r} statistic needs at least one energy window: give "
        "StatsSpec(energy_windows=...) a row (omega_low, omega_high) in rad/s"
    )
    windows = np.array([[2.0e15, 3.0e15]])
    validate_run(
        problem,
        describe_run(
            request.stepper, stats=StatsSpec(names=(name,), energy_windows=windows)
        ),
    )


@pytest.mark.parametrize("kind", _KINDS)
def test_assemble_crystal_refuses_a_custom_absorber_rate(kind):
    # SEP 8 section 6.6: the custom channel is refused, loss being out of scope
    # (#957), and a user's rate is the only way it is filled.
    collar = absorber(_GRID)
    custom = dataclasses.replace(collar, user_rate=collar.spectral_rate / 2.0)
    with pytest.raises(TranslationError, match=r"user_rate.*#957"):
        _assemble(kind, absorber=custom)
    for share in (None, np.zeros_like(collar.spectral_rate)):
        problem, _ = _assemble(
            kind, absorber=dataclasses.replace(collar, user_rate=share)
        )
        tables = crystal_tables_of(problem.route)
        assert tables is not None
        assert np.array_equal(tables.spectral_rate, collar.spectral_rate)


# --- branch tables handed over -----------------------------------------------------


def _inputs(space: PlaneWaveGrid | FreeGrid) -> tuple[object, ...]:
    """The six objects the tables are built from, in the order the assembly reads."""
    return (_MEDIUM, _ORIENTATION, _GRID, space, _FRAME, _THRESHOLDS)


def _built(inputs: tuple[Any, ...]) -> crystal.BranchTables:
    # Any: the record holds the six inputs of the tables, each of its own type.
    medium, orientation, grid, space, frame, thresholds = inputs
    return crystal.branch_tiles(
        medium, orientation, grid, space, frame=frame, thresholds=thresholds
    )


@pytest.mark.parametrize("kind", _KINDS)
def test_handed_over_tables_give_the_same_problem(kind, monkeypatch):
    # The tables a launch built, handed to the assembly with the objects they were
    # built from, are used as they are (none is built again) and give the problem the
    # assembly builds without them, every array of it to the bit: the tables are a
    # deterministic function of those inputs.
    space = _space(kind)
    tables = _built(_inputs(space))
    built, built_request = _assemble(kind, space=space)

    def unbuilt(*_arguments, **_keywords):
        raise AssertionError("the assembly built tables it was handed")

    monkeypatch.setattr(assembly, "branch_tiles", unbuilt)
    handed, handed_request = _assemble(
        kind, space=space, branches=tables, branches_inputs=_inputs(space)
    )
    assert handed.route.tables.field_map is tables.field_map
    assert handed.route.tables.admitted is tables.admitted
    ours, theirs = _walk_arrays(handed, None), _walk_arrays(built, None)
    assert [name for name, _ in ours] == [name for name, _ in theirs]
    for (name, mine), (_, other) in zip(ours, theirs, strict=True):
        assert mine.dtype == other.dtype, name
        assert mine.shape == other.shape, name
        assert mine.tobytes() == other.tobytes(), name
    assert handed.route.tables.anchor_bin == built.route.tables.anchor_bin
    assert handed.route.tables.beta1 == built.route.tables.beta1
    assert handed_request.stepper.dz_max == built_request.stepper.dz_max
    assert handed_request.stepper.dz_init == built_request.stepper.dz_init


_NAMES = ("medium", "orientation", "grid", "space", "frame", "thresholds")
"""The inputs of the branch tables, in the order of ``branches_inputs``."""

_OTHERS: dict[str, tuple[object, object]] = {
    # Each input's stand-ins: an equal-valued distinct object, and another value.
    "medium": (biaxial_medium(1.5, 1.6, 1.7), biaxial_medium(1.5, 1.6, 1.75)),
    "orientation": (
        CrystalOrientation.from_wave_normal(0.6, 0.4, 0.3),
        CrystalOrientation.from_wave_normal(0.6, 0.4, 0.31),
    ),
    "grid": (
        FieldGrid.from_limits(_LENGTH, 1e-6, (5e-7, 2e-6), 1e-13),
        FieldGrid.from_limits(_LENGTH, 1e-6, (5e-7, 2e-6), 1.2e-13),
    ),
    "space": (LineGrid(3e-4, 16), LineGrid(3e-4, 32)),
    "frame": (CrystalFrame.direct(_BETA1), CrystalFrame.direct(1.01 * _BETA1)),
    "thresholds": (
        dataclasses.replace(_THRESHOLDS),
        dataclasses.replace(_THRESHOLDS, cutoff_fraction=0.06),
    ),
}


@pytest.mark.parametrize("value", ["equal", "different"])
@pytest.mark.parametrize("name", _NAMES)
def test_assembly_refuses_tables_built_for_other_inputs(name, value):
    # The tables belong to the very objects they were built from: a stand-in, even
    # one equal in value, is refused by name, and the tables are never used. The
    # assembly runs on a line, so that the space has a stand-in of its kind.
    space = _space("line")
    stand_in = _OTHERS[name][0 if value == "equal" else 1]
    assert stand_in is not _inputs(space)[_NAMES.index(name)]
    inputs = list(_inputs(space))
    inputs[_NAMES.index(name)] = stand_in
    tables = _built(tuple(inputs))
    with pytest.raises(TranslationError, match=rf"for another {name}\b") as refused:
        _assemble("line", space=space, branches=tables, branches_inputs=tuple(inputs))
    assert "the tables are not used" in str(refused.value)


def test_assembly_refuses_tables_built_for_an_equal_plane_wave_grid():
    # Of the six inputs' types only PlaneWaveGrid compares by value (the others
    # compare by identity, so their equal-valued stand-ins above are distinct by any
    # comparison): tables built for another PlaneWaveGrid, equal to the one given,
    # are refused all the same. A value comparison would accept them.
    space, stand_in = _space("plane_wave"), PlaneWaveGrid()
    assert stand_in == space and stand_in is not space
    inputs = list(_inputs(space))
    inputs[_NAMES.index("space")] = stand_in
    tables = _built(tuple(inputs))
    with pytest.raises(TranslationError, match=r"for another space\b"):
        _assemble(
            "plane_wave", space=space, branches=tables, branches_inputs=tuple(inputs)
        )


def test_assembly_refuses_tables_without_their_inputs():
    # Tables without the record of their inputs, or a record without tables, or a
    # record of the wrong length, cannot be checked: refused by name.
    space = _space("line")
    tables = _built(_inputs(space))
    with pytest.raises(TranslationError, match="branches_inputs is missing"):
        _assemble("line", space=space, branches=tables)
    with pytest.raises(TranslationError, match="branches is missing"):
        _assemble("line", space=space, branches_inputs=_inputs(space))
    with pytest.raises(TranslationError, match=r"six objects.*got 5"):
        _assemble(
            "line", space=space, branches=tables, branches_inputs=_inputs(space)[:5]
        )


# Envelope grids (SEP 8 sections 4.9, 4.10, 5.5 and 6.7). The route runs an envelope
# grid whose carrier sits on the frequency lattice, with a temporal collar of at least
# QUALIFIED_COLLAR_FRACTION of the window on each side and a temporal absorber; the
# product rules are the envelope grid's (crystal_envelope.envelope_support_refusal).

_REQUESTED = EnvelopeGrid.from_limits(_LENGTH, 1e-6, (5e-7, 2e-6), 1e-13, thg=True)
"""An envelope grid as requested: the carrier at 42.67 bins, off the lattice."""

_ENV = moved_grid(_REQUESTED)
"""_REQUESTED with its carrier moved to the lattice: bin 43 (odd, so the carrier's
sign (-1)^m shows), n_to 256, active bins 11 to 93; the quadratic rule holds (175),
the cubic one does not (268)."""

_FORM_A = twin_envelope_grid(
    FieldGrid.from_limits(_LENGTH, 800e-9, (400e-9, 1000e-9), 1e-13, ffac=4.5)
)
"""The envelope twin of a field grid: bins 20 to 105 about bin 48, n_to 348, above
both rules (190, 295); the Kerr harmonic groups reach the band (3 x 20 <= 105)."""

_NARROW = twin_envelope_grid(
    FieldGrid.from_limits(_LENGTH, 800e-9, (700e-9, 900e-9), 1e-13)
)
"""The envelope twin of a narrow band: bins 22 to 59, so 3 l > h and the Kerr
harmonic groups lie off the band; n_to 156."""


def _assemble_envelope(kind: CrystalKind, grid: EnvelopeGrid, **changes: object):
    """`_assemble` on an envelope grid, the launch on it; a temporal absorber unless
    `changes` gives one (a narrow collar holds none: its taper needs four samples)."""
    space = changes.get("space") or _space(kind)
    assert isinstance(space, PlaneWaveGrid | FreeGrid)
    thresholds = changes.get("thresholds", _THRESHOLDS)
    assert isinstance(thresholds, CrystalThresholds)
    arguments: dict[str, object] = {
        "grid": grid,
        "launch": _launch(space, grid, thresholds.product_margin),
    }
    if "absorber" not in changes:
        arguments["absorber"] = absorber(grid)
    return _assemble(kind, **(arguments | changes))


def _kerr_medium(chi3: float | None = _KERR):
    return biaxial_medium(1.5, 1.6, 1.7, chi3=chi3)


def test_envelope_cases_hold_their_premises():
    requested, moved = carrier_lattice(_REQUESTED), carrier_lattice(_ENV)
    assert not requested.on_lattice
    assert moved.on_lattice
    assert moved.bin == 43
    assert (_ENV.n_to, round(moved.lowest), round(moved.highest)) == (256, 11, 93)
    for grid in (_REQUESTED, _ENV, _FORM_A, _NARROW):
        assert collar_qualifies(grid)
    assert envelope_support_refusal(_REQUESTED, 0.0, 0.5) is None
    assert envelope_support_refusal(_ENV, 0.0, 0.5) is None
    assert envelope_support_refusal(_ENV, _KERR, 0.45) is not None
    assert envelope_support_refusal(_FORM_A, _KERR, 0.45) is None
    assert envelope_support_refusal(_NARROW, _KERR, 0.45) is None
    assert kerr_harmonics_on_band(carrier_lattice(_FORM_A))
    assert not kerr_harmonics_on_band(carrier_lattice(_NARROW))


@pytest.mark.parametrize("kind", _KINDS)
def test_assembly_builds_on_a_moved_envelope_grid(kind):
    # SEP 8 sections 4.9 and 6.7: the carrier crosses the seam as the kernel's
    # exp(+i omega0 t_fine) on the fine axis; the anchor is the active bin nearest
    # omega0 on the FFT-ordered axis; the problem is an envelope problem and validates.
    space = _space(kind)
    problem, request = _assemble_envelope(kind, _ENV, space=space)
    tables = crystal_tables_of(problem.route)
    assert tables is not None
    assert problem.grid_kind == "envelope"
    assert problem.shape == (space.n_columns, 2, _ENV.n_t)
    carrier = tables.carrier
    assert carrier is not None
    assert carrier.shape == (_ENV.n_to,)
    assert np.array_equal(carrier, carrier_samples(_ENV))
    # Independently: the float form, to a few roundings of the phase 2 pi m.
    float_form = np.exp(1j * _ENV.omega0 * _ENV.t_fine)
    assert np.max(np.abs(carrier - float_form)) <= 8e-15 * 43
    assert carrier[0] == -1.0  # (-1)^m at t_0 = -T/2, m = 43 odd
    assert tables.kerr_harmonics is True
    assert _ENV.active_mask[tables.anchor_bin]
    assert abs(_ENV.omega[tables.anchor_bin] - _ENV.omega0) <= _ENV.d_omega / 2
    assert problem.responses.temporal_absorber is not None
    constant = problem.responses.prefactor_constant
    assert constant is not None
    vector = crystal.crystal_prefactor_values(
        _ENV.omega, _ENV.active_mask, _ENV.crop_scale
    )
    assert np.array_equal(constant, np.broadcast_to(vector, problem.shape))
    problem.validate()
    validate_run(problem, request)


def test_assembly_refuses_a_grid_off_the_lattice(monkeypatch):
    # SEP 8 section 5.5: a carrier off the lattice is moved by the driver, not here.
    # The grid qualifies otherwise and passes the product rules (premises above), so
    # the lattice is the one reason.
    monkeypatch.setattr(assembly, "branch_tiles", _refuse_branch_tiles)
    lattice = carrier_lattice(_REQUESTED)
    with pytest.raises(TranslationError) as refusal:
        _assemble_envelope("plane_wave", _REQUESTED)
    message = str(refusal.value)
    assert (
        "the carrier is not on the frequency lattice; `Simulation.from_crystal` "
        "moves it"
    ) in message
    assert repr(lattice.mu) in message
    assert "unqualified_envelope" not in message


def test_assembly_refuses_a_narrow_collar(monkeypatch):
    # SEP 8 section 4.9: each temporal collar at least 0.1 of the window, the
    # measured case; the narrow grid is on the lattice and passes the product rules.
    # A collar fraction of 0.02 leaves each side about 0.03 of the window.
    monkeypatch.setattr(assembly, "branch_tiles", _refuse_branch_tiles)
    narrow = moved_grid(
        EnvelopeGrid.from_limits(
            _LENGTH, 1e-6, (5e-7, 2e-6), 1e-13, thg=True, collar_fraction=0.02
        )
    )
    assert not narrow.periodic
    assert carrier_lattice(narrow).on_lattice
    assert not collar_qualifies(narrow)
    assert envelope_support_refusal(narrow, 0.0, 0.5) is None
    with pytest.raises(TranslationError, match="temporal collar") as refusal:
        _assemble_envelope("plane_wave", narrow, absorber=None)
    message = str(refusal.value)
    assert repr(narrow.t_collar.width_low) in message
    assert repr(narrow.n_to * narrow.dt_fine) in message
    # A periodic window (collar_fraction=0) has no collar at all, and is refused as
    # periodic, not by the nominal widths of a collar outside the window.
    periodic = moved_grid(
        EnvelopeGrid.from_limits(
            _LENGTH, 1e-6, (5e-7, 2e-6), 1e-13, thg=True, collar_fraction=0.0
        )
    )
    assert periodic.periodic
    assert not collar_qualifies(periodic)
    with pytest.raises(TranslationError, match="periodic") as refusal:
        _assemble_envelope("plane_wave", periodic, absorber=None)
    assert "no temporal collar" in str(refusal.value)
    assert repr(periodic.t_collar.width_low) not in str(refusal.value)


@pytest.mark.parametrize("temporal", [None, False, "zeroed"])
def test_assembly_refuses_without_a_temporal_absorber(temporal, monkeypatch):
    # SEP 8 section 4.9: the qualified case ran with the temporal absorber on. The
    # compiled responses would carry none (temporal_rates), and the refusal comes
    # before the branch tables.
    monkeypatch.setattr(assembly, "branch_tiles", _refuse_branch_tiles)
    if temporal is None:
        boundary = None
    elif temporal is False:
        boundary = absorber(_ENV, temporal=False)
    else:
        # Built with its temporal part, then its temporal rates zeroed by hand.
        built = absorber(_ENV)
        boundary = dataclasses.replace(
            built,
            temporal_rate=np.zeros_like(built.temporal_rate),
            temporal_rate_fine=np.zeros_like(built.temporal_rate_fine),
        )
    with pytest.raises(TranslationError, match="temporal absorber") as refusal:
        _assemble_envelope("plane_wave", _ENV, absorber=boundary)
    message = str(refusal.value)
    assert ("absorber=None" in message) is (temporal is None)
    assert ("temporal rates are all zero" in message) is (temporal is not None)
    assert "nonzero temporal rate" in message or temporal is None


def test_assembly_accepts_all_three_when_unqualified():
    # The bypass of a measurement: off the lattice, a narrow collar and no absorber,
    # all admitted; the carrier is then the float form exp(1j omega0 t_fine).
    grid = EnvelopeGrid.from_limits(
        _LENGTH, 1030e-9, (5e-7, 2e-6), 1e-13, thg=True, collar_fraction=0.0
    )
    assert not carrier_lattice(grid).on_lattice
    assert not collar_qualifies(grid)
    problem, request = _assemble_envelope(
        "plane_wave", grid, absorber=None, unqualified_envelope=True
    )
    tables = crystal_tables_of(problem.route)
    assert tables is not None
    assert problem.responses.temporal_absorber is None
    assert tables.carrier is not None
    assert np.array_equal(tables.carrier, np.exp(1j * grid.omega0 * grid.t_fine))
    problem.validate()
    validate_run(problem, request)


def test_assembly_refuses_by_the_cubic_rule(monkeypatch):
    # SEP 8 section 4.10: the default thg grid at 800 nm has n_to 288, below
    # 3 h - l = 295; refused before the branch tables, in the rule's own words.
    monkeypatch.setattr(assembly, "branch_tiles", _refuse_branch_tiles)
    grid = moved_grid(
        EnvelopeGrid.from_limits(_LENGTH, 800e-9, (400e-9, 1000e-9), 1e-13, thg=True)
    )
    expected = envelope_support_refusal(grid, _KERR, 0.45)
    assert expected is not None
    with pytest.raises(TranslationError) as refusal:
        _assemble_envelope(
            "plane_wave", grid, medium=_kerr_medium(), thresholds=_KERR_THRESHOLDS
        )
    message = str(refusal.value)
    assert message == expected
    assert "288" in message
    assert "295" in message


def test_assembly_refuses_the_margin_before_tables(monkeypatch):
    # SEP 8 section 6.7: with a Kerr term the product margin lies below one half, on
    # every grid kind; refused before the branch tables. The grid holds both temporal
    # rules, so the margin is the one reason.
    assert envelope_support_refusal(_FORM_A, _KERR, 0.45) is None
    expected = assembly.kerr_support_refusal(_GRID, _KERR, 0.5)
    assert expected is not None
    assert expected.startswith("chi3 is")
    monkeypatch.setattr(assembly, "branch_tiles", _refuse_branch_tiles)
    with pytest.raises(TranslationError) as refusal:
        _assemble_envelope("plane_wave", _FORM_A, medium=_kerr_medium())
    assert str(refusal.value) == expected


@pytest.mark.parametrize(
    ("grid", "chi3", "harmonics"),
    [
        (_NARROW, _KERR, False),
        (_FORM_A, _KERR, True),
        (_FORM_A, 0.0, True),
        (_NARROW, 0.0, True),
        (_NARROW, None, True),
    ],
    ids=["narrow-kerr", "form-a-kerr", "form-a-no-kerr", "narrow-zero", "narrow-none"],
)
def test_assembly_sets_kerr_harmonics(grid, chi3, harmonics):
    # SEP 8 section 4.10: the Kerr groups at +/- 2 omega0 are skipped only when their
    # whole support lies off the band (3 l > h); without a Kerr term the flag is True.
    problem, request = _assemble_envelope(
        "plane_wave", grid, medium=_kerr_medium(chi3), thresholds=_KERR_THRESHOLDS
    )
    tables = crystal_tables_of(problem.route)
    assert tables is not None
    assert tables.kerr_harmonics is harmonics
    assert tables.chi3 == (0.0 if chi3 is None else chi3)
    problem.validate()
    validate_run(problem, request)


_SEAM_CASES = [
    (_ENV, 0.0, False),
    (_ENV, _KERR, False),
    (_REQUESTED, 0.0, True),
    (_REQUESTED, _KERR, True),
    (_FORM_A, _KERR, False),
    (_NARROW, _KERR, False),
    (
        moved_grid(
            EnvelopeGrid.from_limits(
                _LENGTH, 800e-9, (400e-9, 1000e-9), 1e-13, thg=True
            )
        ),
        _KERR,
        False,
    ),
    (
        EnvelopeGrid.from_limits(_LENGTH, 1030e-9, (400e-9, 1e-6), 1e-13, thg=True),
        _KERR,
        True,
    ),
    (
        EnvelopeGrid.from_limits(
            _LENGTH, 1030e-9, (400e-9, 1e-6), 1e-13, thg=True, ffac=2.0
        ),
        0.0,
        True,
    ),
]
"""(grid, chi3, unqualified_envelope): on and off the lattice, admitted and refused by
either rule; off the lattice the rules compare real band edges."""


@pytest.mark.parametrize(("grid", "chi3", "unqualified"), _SEAM_CASES)
def test_the_seam_agrees_with_the_assembly_on_envelope_grids(
    grid, chi3, unqualified, monkeypatch
):
    # The assembly refuses exactly what the envelope rule refuses, and every problem it
    # admits passes the problem's own checks, which apply the same rules from the
    # problem's data alone.
    expected = envelope_support_refusal(grid, chi3, _KERR_THRESHOLDS.product_margin)
    assert carrier_lattice(grid).on_lattice is not unqualified
    arguments = {
        "medium": _kerr_medium(chi3),
        "thresholds": _KERR_THRESHOLDS,
        "unqualified_envelope": unqualified,
    }
    if unqualified:
        # The bypass needs no absorber, and the coarse grid's collars hold none.
        arguments["absorber"] = None
    if expected is not None:
        # The assembly's own refusal, before the branch tables, not the problem's
        # check after them, which words it alike (the bypass skips the
        # qualification, never the product rules).
        monkeypatch.setattr(assembly, "branch_tiles", _refuse_branch_tiles)
        with pytest.raises(TranslationError) as refusal:
            _assemble_envelope("plane_wave", grid, **arguments)
        assert str(refusal.value) == expected
        return
    problem, request = _assemble_envelope("plane_wave", grid, **arguments)
    problem.validate()
    validate_run(problem, request)


def test_the_seam_cases_cover_both_verdicts_on_and_off_the_lattice():
    verdicts = {
        (
            carrier_lattice(grid).on_lattice,
            envelope_support_refusal(grid, chi3, 0.45) is None,
        )
        for grid, chi3, _ in _SEAM_CASES
    }
    assert verdicts == {(True, True), (True, False), (False, True), (False, False)}


def test_envelope_grid_takes_the_transverse_design_and_the_split_collar():
    # The transverse design (SEP 40) is resolved on the envelope grid, and the split
    # collar's walk-off is read on the FFT-ordered axis, whose wrap (the highest bin
    # stored just before the lowest) lies inside it: walk_off_buckets sorts the axis
    # before differencing it.
    problem, _ = _assemble_envelope(
        "line",
        _ENV,
        space=_COLLAR_LINE,
        spatial_absorber=_SPATIAL,
        absorber_scheme="split_step",
    )
    assert problem.route.transverse is not None
    crossing = problem.split_crossing
    assert crossing is not None
    tables = problem.route.tables
    band = _ENV.active_mask[None, :] & tables.admitted
    buckets, fastest = walk_off_buckets(problem.linear, _ENV.omega, band)
    slowest = split_rate_buckets(np.zeros(1))[0]
    assert np.all(crossing.buckets[~band] == slowest)
    assert np.array_equal(crossing.buckets, buckets)
    assert crossing.fastest == fastest
    assert np.argmax(_ENV.omega) + 1 == np.argmin(_ENV.omega)  # the wrap, inside
    problem.validate()


@pytest.mark.parametrize("chi3", [None, _KERR])
def test_field_grid_translation_unchanged(chi3):
    # A field grid carries no carrier and forms every Kerr group; the envelope
    # bypass changes nothing on it, its refusals included.
    medium = _kerr_medium(chi3)
    problem, request = _assemble_kerr("line", medium=medium)
    bypassed, bypassed_request = _assemble_kerr(
        "line", medium=medium, unqualified_envelope=True
    )
    for name in ("dz_max", "dz_init", "dz_min"):
        assert getattr(bypassed_request.stepper, name) == getattr(
            request.stepper, name
        ), name
    for each in (problem, bypassed):
        tables = crystal_tables_of(each.route)
        assert tables is not None
        assert each.grid_kind == "field"
        assert tables.carrier is None
        assert tables.kerr_harmonics is True
    assert np.array_equal(bypassed.initial.field0, problem.initial.field0)
    assert np.array_equal(
        bypassed.responses.prefactor_constant, problem.responses.prefactor_constant
    )
    for name in ("field_map", "admitted", "q", "d_lab", "spectral_rate"):
        assert np.array_equal(
            getattr(bypassed.route.tables, name), getattr(problem.route.tables, name)
        ), name
    coarse = FieldGrid.from_limits(_LENGTH, 1e-6, (5e-7, 2e-6), 1e-13, ffac=2.2)
    with pytest.raises(TranslationError, match="product support"):
        _assemble_kerr(
            "line",
            grid=coarse,
            launch=_launch(_space("line"), coarse, 0.45),
            unqualified_envelope=True,
        )


def test_envelope_grid_refuses_the_field_grid_statistics(monkeypatch):
    # SEP 8 section 6.5: the time-domain, real-space and absorber statistics are
    # refused on an envelope grid by name, before the branch tables; the same
    # specification is admitted on a field grid.
    statistics = StatsSpec(names=("energy", "peak_power"))
    _assemble("plane_wave", stats_spec=statistics)
    monkeypatch.setattr(assembly, "branch_tiles", _refuse_branch_tiles)
    with pytest.raises(
        TranslationError,
        match="peak_power is unavailable on an envelope grid of the crystal route",
    ):
        _assemble_envelope("plane_wave", _ENV, stats_spec=statistics)


def test_envelope_tables_equal_their_field_twin_per_absolute_bin():
    # The premise of V-P1's first form, the shared-lattice comparison (SEP 8 section
    # 7), checked at the seam: on one window and one lattice, the envelope problem's
    # quantities at its bin j are the field problem's at bin m + j. A dispersive
    # crystal (the package's BBO model), an odd carrier bin, a line with a spatial
    # absorber and the split collar, so that the operator, the polarisation vectors,
    # the spectral rate, the prefactor and the walk-off buckets are each built on the
    # FFT-ordered envelope axis. Each must use the absolute frequency, in the axis's
    # own order.
    field = FieldGrid.from_limits(_LENGTH, 800e-9, (400e-9, 1000e-9), 1e-13, ffac=4.5)
    m = 49
    twin = twin_envelope_grid(field, m=m)
    assert carrier_lattice(twin).bin == m
    assert round(field.omega0 / twin.d_omega) != m  # the twin's own carrier, moved
    medium = uniaxial_medium(
        OptmatGlass.from_model(default_model("BBO", axis="o")),
        OptmatGlass.from_model(default_model("BBO", axis="e")),
    )
    frame = CrystalFrame.branch("slow", wavelength=800e-9)
    problems = []
    for grid in (field, twin):
        problem, _ = _assemble(
            "line",
            grid=grid,
            space=_COLLAR_LINE,
            medium=medium,
            orientation=CrystalOrientation.from_wave_normal(0.5, 0.3),
            frame=frame,
            # Four samples per band in the degeneracy check, which reads the BBO
            # model thousands of times: the tables compared do not depend on it.
            thresholds=dataclasses.replace(_THRESHOLDS, n_band_samples=4),
            launch=np.zeros((_COLLAR_LINE.n_columns, 2, grid.n_omega), complex),
            absorber=absorber(grid),
            absorber_scheme="split_step",
            spatial_absorber=_SPATIAL,
        )
        problems.append(problem)
    pf, pe = problems
    # Envelope bin j (signed offset from the carrier) holds absolute bin m + j.
    offsets = np.rint((twin.omega - twin.omega0) / twin.d_omega).astype(int)
    active = twin.active_mask
    k = m + offsets[active]
    assert np.array_equal(field.active_mask[k], np.ones(k.size, bool))
    assert np.count_nonzero(field.active_mask) == k.size
    # The FFT order: the active band spans the axis's wrap, so a sorted or shifted
    # array would put other bins here.
    assert not np.all(np.diff(twin.omega[active]) > 0)
    d_omega = np.abs(twin.omega[active] - field.omega[k])
    assert float(np.max(d_omega)) <= 64 * EPS * float(np.max(field.omega))

    # The operator's phase per metre, k_z - beta1 omega (minus the rates). The axes
    # agree to the rounding d_omega above, so the phases differ by at most
    # |d phi / d omega| d_omega, with |d phi / d omega| <= |d k_z / d omega| + beta1
    # < 4 / c (group indices below 2 in BBO's band here), plus 8 roundings of the
    # terms of the difference, k_z and beta1 omega, each at most about beta1 omega_max
    # here (measured: 7.5e-9 rad/m against 4.6e-8, a fraction 0.16). An offset frame
    # term would differ by beta1 omega0.
    phi_f, phi_e = pf.linear.phi_constant, pe.linear.phi_constant
    assert phi_f is not None and phi_e is not None
    phi_f, phi_e = phi_f[..., k], phi_e[..., active]
    beta1 = pe.route.tables.beta1
    terms = beta1 * float(np.max(field.omega[k])) + float(np.max(np.abs(phi_f)))
    tolerance = 4.0 / C * d_omega[None, None, :] + 8 * EPS * terms
    assert np.all(np.abs(phi_e - phi_f) <= tolerance)
    # A frame term built at the offset frequency omega - omega0 would be off by
    # beta1 omega0 on every bin, far above the tolerance.
    assert beta1 * twin.omega0 > 1e6 * np.max(tolerance)

    tables_f, tables_e = pf.route.tables, pe.route.tables
    scale = np.max(np.abs(tables_f.field_map))
    assert (
        np.max(np.abs(tables_e.field_map[..., active] - tables_f.field_map[..., k]))
        <= 64 * EPS * scale
    )
    assert np.array_equal(tables_e.admitted[:, active], tables_f.admitted[:, k])
    rate_f = tables_f.spectral_rate[k]
    assert np.any(rate_f > 0.0)  # premise: the collar rate is not empty in the band
    assert np.all(
        np.abs(tables_e.spectral_rate[active] - rate_f)
        <= 64 * EPS * np.max(tables_f.spectral_rate)
    )
    # The prefactor -i omega crop / (2 eps0 c): the crop scales are the raw fine
    # DFT normalisations of the two grids.
    ratio = twin.crop_scale / field.crop_scale
    pre_f = pf.responses.prefactor_constant[..., k]
    pre_e = pe.responses.prefactor_constant[..., active] / ratio
    assert np.max(np.abs(pre_e - pre_f)) <= 64 * EPS * np.max(np.abs(pre_f))
    crossing_f, crossing_e = pf.split_crossing, pe.split_crossing
    assert crossing_f is not None and crossing_e is not None
    assert np.array_equal(crossing_e.buckets[:, active], crossing_f.buckets[:, k])
    assert len(np.unique(crossing_f.buckets[:, k])) > 1  # premise: rates vary
