# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The kernel contract's checks of a crystal problem (SEP 8 sections 6.4, 6.7 and 9).

Each problem is assembled by the shared builder (``backends/crystal_cases.py``, through
:func:`solprop.translate.crystal_assembly.assemble_crystal`): a valid problem of every
kind passes :meth:`PropagationProblem.validate` and :func:`validate_run`, and each
refusal below is reached by one change to it and named by the quantity it refuses
(items C1 to C5 and C9 of SEP 8 section 9).

Thresholds. Every crystal threshold is a test value: SEP 8 Appendix E sets none yet.
The builder's grids have their admitted cone inside the sign bound and their optic
axes outside the degeneracy cone.
"""

import dataclasses
import re

import numpy as np
import pytest

from backends.crystal_cases import (
    FRAME,
    GRID,
    KINDS,
    LENGTH,
    MEDIUM,
    ORIENTATION,
    TEST_THRESHOLDS,
    crystal_space,
    kerr_tables,
    make_crystal_problem,
    make_envelope_crystal_problem,
    with_tables,
)
from bounds import EPS
from envelope_grids import twin_envelope_grid
from solprop import fourier
from solprop._ownership import hold
from solprop.boundaries import SpatialAbsorber, absorber
from solprop.exceptions import TranslationError
from solprop.grid import EnvelopeGrid, FieldGrid, FreeGrid, LineGrid
from solprop.nonlinear.responses import KerrResponse
from solprop.spatial import EVANESCENT_RATE
from solprop.spatial_absorber import (
    CROSSING_ADAPTIVE,
    CROSSING_FIXED,
    SpatialAbsorberDesign,
)
from solprop.stats import StatsSpec
from solprop.stepper import DOPRI5, PIController
from solprop.stepper.low_storage import LowStorageRungeKutta
from solprop.stepper.schedule import FixedSchedule
from solprop.stepper.settings import StepperSettings
from solprop.translate import crystal
from solprop.translate.chebyshev import PiecewiseChebyshev
from solprop.translate.crystal_assembly import assemble_crystal
from solprop.translate.crystal_envelope import (
    LATTICE_TOLERANCE,
    _axis_lattice,
    carrier_lattice,
    envelope_support_refusal,
    kerr_harmonics_on_band,
    moved_grid,
)
from solprop.translate.free import free_transform
from solprop.translate.linop import DEFAULT_MARGIN
from solprop.translate.masks import Grids, build_masks
from solprop.translate.problem import (
    LOG_DBL_MAX,
    Flags,
    Initial,
    PropagationProblem,
    _envelope_crop_refusal,
    _envelope_product_refusal,
    validate_run,
)
from solprop.translate.radial import radial_rate_bounds
from solprop.translate.responses import compile_responses
from solprop.translate.routes import CrystalKind, CrystalRoute
from solprop.translate.run_request import describe_run
from solprop.translate.spatial import SeparableOperator

_LENGTH = LENGTH
"""The run length, m: the builder's, over which its tables are tabulated."""

_EVANESCENT = EVANESCENT_RATE

_KINDS = KINDS

_NO_CARRIER = "the crystal route on an envelope grid needs tables.carrier"
"""The contract's refusal of an envelope grid whose tables carry no carrier."""


def _with_design(
    problem: PropagationProblem, design: SpatialAbsorberDesign
) -> PropagationProblem:
    """The line or Cartesian problem with a transverse design attached.

    The design's ramp enters the operator and the tables, and its collar, if any, the
    transform, as the assembly places them; the branch roots are re-solved, since the
    tables do not store them.
    """
    route = problem.route
    assert isinstance(route, CrystalRoute)
    space = crystal_space(route.kind)
    assert isinstance(space, FreeGrid)  # a design needs a transverse axis
    branches = crystal.branch_tiles(
        MEDIUM, ORIENTATION, GRID, space, frame=FRAME, thresholds=TEST_THRESHOLDS
    )
    transverse = hold(np.array(design.ramp_rate, dtype=np.float64))
    linear = crystal.crystal_operator(
        branches.k_z,
        branches.admitted,
        omega=GRID.omega,
        active=GRID.active_mask,
        beta1=route.tables.beta1,
        spectral_rate=route.tables.spectral_rate,
        transverse_rate=transverse,
        evanescent_rate=route.tables.evanescent_rate,
        z_max=_LENGTH,
        margin=DEFAULT_MARGIN,
    )
    transform = free_transform(
        space,
        n_pol=2,
        z_max=_LENGTH,
        collar_rate=design.collar_rate,
        margin=DEFAULT_MARGIN,
    )
    geometry = transform.geometry
    assert geometry is not None
    tables = dataclasses.replace(
        route.tables,
        transverse_rate=transverse,
        column_weight=geometry.spectral_weights,
    )
    route = dataclasses.replace(
        route, transform=transform, tables=tables, transverse=design
    )
    flags = Flags.from_content(
        problem.shape, linear, transform, problem.responses, problem.initial
    )
    return dataclasses.replace(problem, linear=linear, route=route, flags=flags)


def _stepper(**changes: object) -> StepperSettings:
    """An adaptive DOPRI5 stepper over the run, with `changes` applied."""
    settings = StepperSettings(
        DOPRI5,
        PIController(rtol=1e-8, atol=1e-14),
        1e-9,
        _LENGTH / 8,
        _LENGTH / 100,
        1.1,
        None,
        [_LENGTH],
        "auto",
    )
    return dataclasses.replace(settings, **changes) if changes else settings


def _run(
    problem: PropagationProblem, stats: StatsSpec | None = None, /, **stepper: object
) -> None:
    """Validate the problem with a run of `stats`, the stepper changed by `stepper`."""
    validate_run(problem, describe_run(_stepper(**stepper), stats=stats or StatsSpec()))


def _fixed(step: float) -> dict[str, object]:
    """The stepper settings of a fixed schedule of steps `step` over the run, m."""
    return {
        "schedule": FixedSchedule.uniform(0.0, _LENGTH, step, save_planes=[_LENGTH]),
        "dz_min": step,
        "dz_init": step,
        "dz_max": step,
    }


def _launch(problem: PropagationProblem, field0: np.ndarray) -> PropagationProblem:
    return dataclasses.replace(problem, initial=Initial(field0, None, "none"))


def _problem(kind: CrystalKind) -> PropagationProblem:
    """The valid problem of one kind, which the builder builds once and shares."""
    return make_crystal_problem(kind).problem


@pytest.mark.parametrize("kind", _KINDS)
def test_a_built_crystal_problem_validates(kind):
    # SEP 8 section 9, C1 to C5: a crystal problem of each kind, with no power weight,
    # a dense constant operator and no separable record, passes the contract alone and
    # with an adaptive run.
    problem = _problem(kind)
    assert problem.linear.power_weight_representation is None
    assert problem.linear.separable is None
    problem.validate()
    _run(problem)


def _held(values: np.ndarray) -> np.ndarray:
    values = np.array(values)
    values.setflags(write=False)
    return values


def _taper_bin(problem: PropagationProblem) -> int:
    return int(np.flatnonzero(problem.grids.active_mask)[3])


def _with_window(problem: PropagationProblem, value: float = 0.5) -> PropagationProblem:
    window = problem.grids.omega_window.copy()
    window[_taper_bin(problem)] = value
    return dataclasses.replace(
        problem, grids=dataclasses.replace(problem.grids, omega_window=_held(window))
    )


def _with_separable(problem: PropagationProblem) -> PropagationProblem:
    n_omega = problem.grids.n_omega
    n_modes = problem.shape[0]
    separable = SeparableOperator(
        k_squared=np.full(n_omega, 1e14 + 0j),
        kperp_sq=np.zeros(n_modes),
        k_squared_low=np.zeros(n_omega, complex),
        kperp_sq_low=np.zeros(n_modes),
        frame=np.zeros(n_omega),
        spectral_rate=np.zeros(n_omega),
        prefactor_numerator=np.full(n_omega, -1j),
        prefactor_clamped=np.full(n_omega, -1j),
        active=problem.grids.active_mask,
        evanescent_rate=_EVANESCENT,
        n_pol=2,
        z_span=problem.linear.z_span,
    )
    # The operator is the separable kind's (a LinearOperator holds a separable record
    # with that representation alone); the prefactor stays the crystal one.
    linear = dataclasses.replace(
        problem.linear,
        phi_representation="separable",
        phi_coefficients=None,
        phi_constant=None,
        separable=separable,
    )
    return dataclasses.replace(problem, linear=linear)


def _prefactor_bin(problem: PropagationProblem) -> int:
    return int(np.flatnonzero(problem.grids.active_mask)[5])


def _with_prefactor_ulp(
    problem: PropagationProblem,
    samples: tuple[tuple[int, int, int], ...] | None = None,
) -> PropagationProblem:
    """The problem with its prefactor one ulp off at each ``(column, branch, bin)``.

    By default the one sample (column 0, branch 0, :func:`_prefactor_bin`).
    """
    constant = problem.responses.prefactor_constant
    assert constant is not None
    changed = constant.copy()
    if samples is None:
        samples = ((0, 0, _prefactor_bin(problem)),)
    for sample in samples:
        value = changed[sample]
        changed[sample] = complex(value.real, np.nextafter(value.imag, -np.inf))
    table = problem.responses.prefactor
    assert table is not None
    coefficients = table.coefficients.copy()
    coefficients[0, 0] = changed
    return dataclasses.replace(
        problem,
        responses=dataclasses.replace(
            problem.responses,
            prefactor=dataclasses.replace(table, coefficients=_held(coefficients)),
            prefactor_constant=_held(changed),
        ),
    )


def _with_prefactor_table(problem: PropagationProblem) -> PropagationProblem:
    """The crystal prefactor as a table without its constant fast path."""
    return dataclasses.replace(
        problem,
        responses=dataclasses.replace(
            problem.responses,
            prefactor_representation="table",
            prefactor_constant=None,
        ),
    )


def _with_inactive_admitted(problem: PropagationProblem) -> PropagationProblem:
    route = problem.route
    assert isinstance(route, CrystalRoute)
    admitted = route.tables.admitted.copy()
    admitted[0, int(np.flatnonzero(~problem.grids.active_mask)[0])] = True
    tables = dataclasses.replace(route.tables, admitted=_held(admitted))
    return dataclasses.replace(problem, route=dataclasses.replace(route, tables=tables))


def _with_noise(problem: PropagationProblem) -> PropagationProblem:
    noise = np.zeros(problem.shape, complex)
    return dataclasses.replace(
        problem, initial=Initial(problem.initial.field0, noise, "input")
    )


def _envelope(problem: PropagationProblem) -> None:
    # The contract's own check is reached by declaring the valid problem's grid an
    # envelope one, its tables still those of a field grid (no carrier).
    dataclasses.replace(problem, grid_kind="envelope").validate()


def _carrier(grids: Grids, n_to: int | None = None) -> np.ndarray:
    """``exp(+i omega0 t_n)`` of `grids` on a centred axis of `n_to` samples, frozen.

    ``t_n = (n - n_to / 2) dt_fine``, with ``n_to`` the grids' own by default.
    """
    count = grids.n_to if n_to is None else n_to
    times = (np.arange(count) - count / 2) * grids.dt_fine
    return hold(np.exp(1j * grids.omega0 * times))


def _as_envelope(problem: PropagationProblem, **tables: object) -> PropagationProblem:
    """The problem declared on an envelope grid, its tables changed by `tables`."""
    return dataclasses.replace(with_tables(problem, **tables), grid_kind="envelope")


@pytest.mark.parametrize("kind", _KINDS)
def test_contract_envelope_needs_a_carrier(kind):
    # SEP 8 section 4.9: on an envelope grid the products carry the carrier factor,
    # which crosses the seam in the tables. Without it the route is refused by name;
    # with one on the fine axis the route's own check passes. Without a Kerr term
    # the flag for its harmonic groups keeps its default, True, as on a field grid,
    # so that two tables of the same physics do not differ in it.
    problem = _problem(kind)
    n_to = problem.grids.n_to
    route = problem.route
    assert isinstance(route, CrystalRoute)
    assert route.tables.carrier is None  # the premise: field-grid tables
    assert route.tables.chi3 == 0.0  # the premise: no Kerr term
    with pytest.raises(TranslationError, match=re.escape(_NO_CARRIER)) as refused:
        _as_envelope(problem)._check_route(None)
    assert f"grids.n_to = {n_to}" in str(refused.value)
    admitted = _as_envelope(problem, carrier=_carrier(problem.grids))
    assert admitted._check_route(None) is None
    with pytest.raises(
        TranslationError,
        match=re.escape(
            "tables.kerr_harmonics must be True without a Kerr term (tables.chi3 = 0.0)"
        ),
    ):
        _as_envelope(
            problem, carrier=_carrier(problem.grids), kerr_harmonics=False
        )._check_route(None)
    # A Kerr term of either sign may skip its groups: the flag is refused only
    # without one.
    for chi3 in (_CHI3, -_CHI3):
        tables = kerr_tables(
            route.tables, chi3, carrier=_carrier(problem.grids), kerr_harmonics=False
        )
        skipped = dataclasses.replace(
            problem,
            grid_kind="envelope",
            route=dataclasses.replace(route, tables=tables),
        )
        assert skipped._check_route(None) is None


@pytest.mark.parametrize("kind", _KINDS)
def test_contract_field_refuses_a_carrier(kind):
    # A field grid resolves the carrier: its tables carry none, and its real cubic
    # has no harmonic groups to skip.
    problem = _problem(kind)
    n_to = problem.grids.n_to
    assert problem.grid_kind == "field"
    with pytest.raises(
        TranslationError,
        match=re.escape(
            "a field grid carries no carrier: tables.carrier must be None on "
            f"grid_kind 'field', got an array of {n_to} samples"
        ),
    ):
        with_tables(problem, carrier=_carrier(problem.grids)).validate()
    with pytest.raises(
        TranslationError, match=re.escape("tables.kerr_harmonics must be True")
    ):
        with_tables(problem, kerr_harmonics=False).validate()


@pytest.mark.parametrize("kind", _KINDS)
def test_contract_carrier_length_is_n_to(kind):
    # The carrier is sampled on the fine time axis, n_to samples, not the coarse n_t:
    # the grid's oversampling makes the two differ, so a check against the wrong one
    # admits a carrier of n_t samples and refuses one of n_to.
    problem = _problem(kind)
    n_to, n_t = problem.grids.n_to, problem.shape[-1]
    assert n_to != n_t and n_to - 1 != n_t  # the premise: three distinct lengths
    for length in (n_t, n_to - 1, n_to + 1):
        with pytest.raises(
            TranslationError,
            match=re.escape(
                f"tables.carrier has {length} samples; an envelope grid's carrier is "
                f"sampled on the fine time axis, grids.n_to = {n_to}"
            ),
        ):
            carrier = _carrier(problem.grids, length)
            _as_envelope(problem, carrier=carrier)._check_route(None)
    carrier = _carrier(problem.grids)
    assert _as_envelope(problem, carrier=carrier)._check_route(None) is None


# --- the temporal rules on an envelope grid (SEP 8 sections 4.9, 4.10, 6.7) -----------

_CHI3 = 5e-22
"""A Kerr coefficient, m^2/V^2: the temporal rules do not depend on its value."""


def _envelope_grid(
    limits: tuple[float, float],
    *,
    move: bool = True,
    reference: float = 800e-9,
    thg: bool = False,
    ffac: float | None = None,
) -> EnvelopeGrid:
    """An envelope grid, its carrier moved onto the lattice by default."""
    grid = EnvelopeGrid.from_limits(1e-4, reference, limits, 1e-13, thg=thg, ffac=ffac)
    return moved_grid(grid) if move else grid


_THG = _envelope_grid((400e-9, 1000e-9), thg=True)
"""n_to 288; active band on absolute bins 20 to 105, 3 x 105 - 20 = 295."""

_THG_FFAC7 = _envelope_grid((400e-9, 1000e-9), thg=True, ffac=7.0)
"""n_to 384; active band on absolute bins 22 to 120, 3 x 120 - 22 = 338."""

_NARROW_THG = _envelope_grid((700e-9, 900e-9), thg=True)
"""n_to 160; active band on absolute bins 22 to 60, so 3 x 22 > 60."""

_NARROW = _envelope_grid((700e-9, 900e-9), ffac=2.0)
"""n_to 64 (ffac 2: no oversampling); active band on absolute bins 26 to 72, 2 x 72 -
26 = 118."""

_OFF_LATTICE = _envelope_grid(
    (400e-9, 1000e-9), move=False, reference=1030e-9, thg=True
)
"""About 1030 nm, 0.365 bins off the lattice: n_to 384 and 3 h - l = 322.270."""

_OFF_LATTICE_FFAC2 = _envelope_grid(
    (400e-9, 1000e-9), move=False, reference=1030e-9, thg=True, ffac=2.0
)
"""The same with ffac 2: n_to 128 against 2 h - l = 185.635."""

_THG_FFAC2 = _envelope_grid((400e-9, 1000e-9), thg=True, ffac=2.0)
"""n_to 96; the active band, absolute bins 20 to 95, reaches the coarse axis's end."""

_TWIN_AXIS_END = twin_envelope_grid(
    FieldGrid.from_limits(1e-4, 800e-9, (400e-9, 1000e-9), 1e-13, ffac=4.5),
    m=49,
    n_t=114,
    n_to=228,
)
"""n_t 114 of n_to 228, carrier bin 49; the active band, absolute bins 20 to 105,
ends on the last coarse bin, offset 56 = n_t/2 - 1, inside the fine window: the rules
read n_t, not n_to, to find the axis's end."""


def _absolute_bins(grids: Grids) -> np.ndarray:
    """Each coarse bin's absolute bin omega / d_omega, from the frequencies alone."""
    return grids.omega * grids.n_to * grids.dt_fine / (2.0 * np.pi)


def _edges(grids: Grids) -> tuple[float, float, int]:
    """The active band's lowest and highest absolute bins, and n_to."""
    active = _absolute_bins(grids)[grids.active_mask]
    return float(active.min()), float(active.max()), grids.n_to


def _band(grids: Grids, lowest: int, highest: int) -> Grids:
    """`grids` with the active band set to the absolute bins `lowest` to `highest`."""
    bins = np.rint(_absolute_bins(grids))
    assert bins.min() <= lowest and highest <= bins.max()  # both on the axis
    return dataclasses.replace(grids, active_mask=(bins >= lowest) & (bins <= highest))


def _refusal(
    grids: Grids, chi3: float = _CHI3, *, harmonics: bool = True
) -> str | None:
    return _envelope_product_refusal(grids, chi3, kerr_harmonics=harmonics)


@pytest.mark.parametrize(
    "grid",
    [
        _THG,
        _THG_FFAC7,
        _NARROW_THG,
        _NARROW,
        _OFF_LATTICE,
        _OFF_LATTICE_FFAC2,
        _THG_FFAC2,
        _TWIN_AXIS_END,
    ],
    ids=[
        "thg",
        "thg-ffac7",
        "narrow-thg",
        "narrow",
        "off-lattice",
        "off-lattice-ffac2",
        "thg-ffac2",
        "twin-axis-end",
    ],
)
@pytest.mark.parametrize("chi3", [0.0, _CHI3, -_CHI3])
def test_the_envelope_seam_rule_is_the_assembly_s(grid, chi3):
    # The problem holds Grids, not the grid: from them it finds the same lattice,
    # bit for bit, and, with the Kerr groups evaluated exactly when they can reach
    # the band (as the assembly sets the tables), refuses exactly as the assembly's
    # rule does, in its words, on and off the lattice, the oversampling factor it
    # names included: the grids carry n_t, n_to and ffac as the grid does.
    grids = build_masks(grid)
    d_omega = 2.0 * np.pi / (grids.n_to * grids.dt_fine)
    lattice = carrier_lattice(grid)
    assert lattice == _axis_lattice(
        grids.omega, grids.omega0, d_omega, grids.active_mask
    )
    harmonics = kerr_harmonics_on_band(lattice) if chi3 else True
    expected = envelope_support_refusal(grid, chi3, 0.45)
    assert _refusal(grids, chi3, harmonics=harmonics) == expected
    if expected is not None:
        assert f"the grid has ffac = {grid.ffac!r}: build it with ffac of about" in (
            expected
        )


def test_the_envelope_seam_admits_a_kerr_grid_above_the_cubic_rule():
    # n_to = 384 > 3 h - l = 338 with the Kerr groups on the band (3 x 22 <= 120).
    grids = build_masks(_THG_FFAC7)
    assert _edges(grids) == pytest.approx((22.0, 120.0, 384), abs=1e-9)
    assert _refusal(grids) is None
    # The field grid's rule read on these grids would refuse them: its "highest
    # active bin" is the fine array's last index, the most negative offset.
    assert int(grids.crop_index[np.flatnonzero(grids.active_mask)[-1]]) == 383


def test_the_envelope_seam_s_cubic_rule_is_strict():
    # At n_to = 3 h - l the third harmonic of the band's top edge aliases onto its
    # bottom edge: refused, naming the numbers; one bin narrower is admitted.
    grids = build_masks(_THG_FFAC7)
    assert grids.n_to == 384
    at_limit = _band(grids, 24, 136)
    assert 3 * 136 - 24 == 384
    refusal = _refusal(at_limit)
    assert refusal is not None
    for words in (
        f"insufficient temporal product support for the Kerr term (chi3 = {_CHI3!r}",
        "the fine window's n_to = 384 samples are not more than 3 x 136 - 24 = 384 "
        "bins",
        "absolute bins 24 to 136",
    ):
        assert words in refusal, words
    assert _refusal(_band(grids, 25, 136)) is None
    # The default ffac's grid: its bottom edge, mu plus an offset, is 20 less a few
    # units in the last place; on the lattice the rule reads the integer bin.
    grids = build_masks(_THG)
    lowest, _, _ = _edges(grids)
    assert lowest != 20.0 and lowest == pytest.approx(20.0, abs=1e-9)
    refusal = _refusal(grids)
    assert refusal is not None
    assert "n_to = 288 samples are not more than 3 x 105 - 20 = 295 bins" in refusal


def test_the_envelope_seam_s_quadratic_rule_is_strict_without_a_kerr_term():
    # n_to > 2 h - l always: the narrow grid without its third-harmonic room fails it
    # (64 against 118); at the limit 2 x 45 - 26 = 64 it is refused, one bin narrower
    # admitted.
    grids = build_masks(_NARROW)
    assert _edges(grids) == pytest.approx((26.0, 72.0, 64), abs=1e-9)
    refusal = _refusal(grids, 0.0)
    assert refusal is not None
    assert "n_to = 64 samples are not more than 2 x 72 - 26 = 118 bins" in refusal
    at_limit = _refusal(_band(grids, 26, 45), 0.0)
    assert at_limit is not None
    assert "not more than 2 x 45 - 26 = 64 bins" in at_limit
    assert _refusal(_band(grids, 27, 45), 0.0) is None


@pytest.mark.parametrize("chi3", [_CHI3, -_CHI3])
def test_the_envelope_seam_skips_the_cubic_rule_with_the_kerr_groups(chi3):
    # Off the band (3 l > h) the Kerr groups may be skipped, and then the products
    # need only n_to > 2 h - l: 160 > 98. On a band where the cubic rule fails
    # (bins 30 to 80: 3 h - l = 210 > 160 > 130 = 2 h - l) the skipped groups are
    # admitted and the evaluated ones refused. A Kerr coefficient of either sign is a
    # Kerr term: a self-defocusing one forms the same groups.
    grids = build_masks(_NARROW_THG)
    assert _edges(grids) == pytest.approx((22.0, 60.0, 160), abs=1e-9)
    assert _refusal(grids, chi3, harmonics=False) is None
    band = _band(grids, 30, 80)
    assert _refusal(band, chi3, harmonics=False) is None
    refusal = _refusal(band, chi3)
    assert refusal is not None
    assert "not more than 3 x 80 - 30 = 210 bins" in refusal
    assert f"(chi3 = {chi3!r} m^2/V^2)" in refusal
    # Without a Kerr term there are no groups to evaluate.
    assert _refusal(band, 0.0) is None


@pytest.mark.parametrize("chi3", [_CHI3, -_CHI3])
def test_the_envelope_seam_refuses_skipping_kerr_groups_on_the_band(chi3):
    # kerr_harmonics False drops both groups; they are skipped only when they lie off
    # the band, 3 l > h, on the integer edges: at 3 l = h they touch it. Whatever the
    # sign of the coefficient.
    grids = build_masks(_THG_FFAC7)
    refusal = _refusal(grids, chi3, harmonics=False)
    assert refusal is not None
    for words in (
        "tables.kerr_harmonics is False, but the Kerr term's groups at +/- 2 omega0 "
        "reach the active band, absolute bins 22 to 120 (omega / d_omega)",
        "SEP 8 section 4.10",
    ):
        assert words in refusal, words
    touching = _refusal(_band(grids, 40, 120), chi3, harmonics=False)
    assert touching is not None
    assert "absolute bins 40 to 120 (" in touching
    assert _refusal(_band(grids, 41, 120), chi3, harmonics=False) is None


def test_the_skip_refusal_writes_its_edges_as_the_rules_do():
    # The band's edges in the skip refusal are written as the temporal rules write
    # theirs: integers on the lattice, three decimals off it (the unmoved 1030 nm
    # grid, 0.365 bins off), never in a floating-point format of six figures.
    grids = build_masks(_OFF_LATTICE)
    lowest, highest, _ = _edges(grids)
    assert 3 * lowest <= highest  # the premise: the groups reach the band
    refusal = _refusal(grids, harmonics=False)
    assert refusal is not None
    assert f"absolute bins {lowest:.3f} to {highest:.3f} (" in refusal


def test_the_envelope_seam_holds_an_incommensurate_grid_to_the_real_bins():
    # A grid whose carrier is not on the lattice, as a measurement hands one to the
    # assembly on purpose, is not refused for that: its edges are real bins and the
    # rules compare them as they stand (384 > 3 h - l = 322.27 with Kerr), as the
    # assembly does; with ffac 2 (128 samples) the quadratic rule fails against the
    # real 2 h - l = 185.635.
    grids = build_masks(_OFF_LATTICE)
    lowest, highest, n_to = _edges(grids)
    assert not carrier_lattice(_OFF_LATTICE).on_lattice
    assert abs(lowest - round(lowest)) > 0.1  # the premise: real, not integer, edges
    assert n_to == 384 and 3 * highest - lowest == pytest.approx(322.270, abs=1e-3)
    assert _refusal(grids) is None
    coarse = build_masks(_OFF_LATTICE_FFAC2)
    refusal = _refusal(coarse, 0.0)
    assert refusal is not None
    assert "n_to = 128 samples are not more than 2 x " in refusal
    assert "= 185.635 bins" in refusal


def test_the_envelope_seam_reads_no_band_without_active_bins():
    grids = build_masks(_THG)
    empty = dataclasses.replace(grids, active_mask=np.zeros(grids.n_omega, bool))
    assert _refusal(empty) is None


def _envelope_crop(grids: Grids) -> Grids:
    """`grids` with each coarse bin at its offset from omega0 modulo n_to.

    The crop index of an envelope grid's FFT-ordered spectrum, read from the axis
    whatever the axis is: a crop index the crop check alone admits.
    """
    d_omega = 2.0 * np.pi / (grids.n_to * grids.dt_fine)
    offsets = np.rint((grids.omega - grids.omega0) / d_omega).astype(np.intp)
    return dataclasses.replace(grids, crop_index=offsets % grids.n_to)


def _assembled(
    kind: CrystalKind, grid: EnvelopeGrid, chi3: float | None = None
) -> PropagationProblem:
    """A qualified `kind` problem assembled on `grid` (on the lattice), zero launch."""
    columns = 1 if kind == "plane_wave" else _problem(kind).shape[0]
    launch = np.zeros((columns, 2, grid.n_omega), complex)
    return make_envelope_crystal_problem(
        kind, grid, launch, chi3=chi3, steps=40, absorber=absorber(grid)
    ).problem


def test_an_envelope_problem_takes_the_envelope_rule():
    # Through the problem: a plane-wave problem assembled on an envelope grid with a
    # Kerr term, whose band spans more than a factor three, passes the envelope rule
    # with the Kerr groups evaluated, as the assembly sets them; skipping them on its
    # band is refused.
    kerr = _assembled("plane_wave", _THG_FFAC7, chi3=_CHI3)
    route = kerr.route
    assert isinstance(route, CrystalRoute)
    assert route.tables.chi3 == _CHI3 and route.tables.kerr_harmonics  # the premises
    lowest, highest, _ = _edges(kerr.grids)
    assert 3 * lowest <= highest  # the premise: the Kerr groups reach the band
    assert kerr.validate() is None
    skipped = dataclasses.replace(
        kerr,
        route=dataclasses.replace(
            route,
            tables=dataclasses.replace(route.tables, kerr_harmonics=False),
        ),
    )
    with pytest.raises(
        TranslationError, match=re.escape("tables.kerr_harmonics is False")
    ):
        skipped.validate()


_CROP_REFUSAL = (
    "grids.crop_index does not place an envelope grid's coarse bins at their offsets "
    "from the carrier"
)

_AXIS_REFUSAL = (
    "grids.omega is not an envelope grid's coarse axis, whose bins lie at the offsets "
    "0, 1, ..., n_t/2 - 1, -n_t/2, ..., -1 from omega0 in FFT order"
)

_SIZE_REFUSAL = (
    "an envelope grid stores the whole two-sided spectrum of its coarse samples, "
    "n_omega == n_t bins"
)


@pytest.mark.parametrize("kind", ["plane_wave", "line"])
def test_the_envelope_seam_refuses_a_crop_index_of_another_layout(kind):
    # SEP 8 section 4.9: the pass puts each coarse bin of an envelope grid at its
    # offset from the carrier modulo n_to in the fine spectrum, where the crop index
    # says. A problem assembled on an envelope grid is admitted. With a field grid's
    # layout, the leading bins 0, 1, ... of a one-sided spectrum, it is refused by
    # name, with the first bin that differs: the coarse Nyquist bin n_t/2, at the
    # offset -n_t/2, the first bin of the negative half. One pair of bins swapped is
    # refused again, at the first of them.
    problem = _assembled(kind, _THG)
    grids = problem.grids
    n_t, n_to = grids.n_t, grids.n_to
    assert problem.grid_kind == "envelope"
    assert problem.validate() is None
    half = n_t // 2
    leading = dataclasses.replace(grids, crop_index=np.arange(n_t, dtype=np.intp))
    assert _envelope_crop(grids).crop_index.tolist() == grids.crop_index.tolist()
    with pytest.raises(TranslationError, match=re.escape(_CROP_REFUSAL)) as refused:
        dataclasses.replace(problem, grids=leading).validate()
    for words in (
        f"{half} of {n_t} bins differ; bin {half}, {-half} bins from omega0",
        f"is at fine bin {half}, not at the offset modulo n_to = {n_to}, {n_to - half}",
    ):
        assert words in str(refused.value), words
    swapped = grids.crop_index.copy()
    swapped[[5, 9]] = swapped[[9, 5]]
    spoiled = dataclasses.replace(grids, crop_index=swapped)
    with pytest.raises(TranslationError, match=re.escape(_CROP_REFUSAL)) as refused:
        dataclasses.replace(problem, grids=spoiled).validate()
    assert f"2 of {n_t} bins differ; bin 5," in str(refused.value)


@pytest.mark.parametrize("kind", ["plane_wave", "line"])
def test_the_envelope_seam_refuses_an_axis_that_is_not_an_envelope_grid_s(kind):
    # SEP 8 section 4.9: an envelope grid's coarse axis is the whole two-sided spectrum,
    # n_t bins at the offsets 0, ..., n_t/2 - 1, -n_t/2, ..., -1 from the carrier. Each
    # case below has the crop index of its own axis, which the crop check alone admits.
    # A field problem declared envelope (n_omega = n_t/2 + 1, offsets from -omega0 /
    # d_omega up) is refused for its size. A problem assembled on an envelope grid with
    # omega0 one bin up, the axis not rebuilt about it (offsets -1, ..., n_t/2 - 2,
    # -n_t/2 - 1, ..., -2), is refused for its offsets, at bin 0.
    field = _problem(kind)
    route = field.route
    assert isinstance(route, CrystalRoute)
    relabelled = with_tables(
        dataclasses.replace(
            field, grid_kind="envelope", grids=_envelope_crop(field.grids)
        ),
        carrier=_carrier(field.grids),
    )
    n_omega, n_t = relabelled.grids.n_omega, relabelled.grids.n_t
    assert n_omega == n_t // 2 + 1  # the premise: a one-sided axis
    with pytest.raises(TranslationError, match=re.escape(_SIZE_REFUSAL)) as refused:
        relabelled.validate()
    assert f"got n_omega = {n_omega} with n_t = {n_t}" in str(refused.value)
    problem = _assembled(kind, _THG)
    grids = problem.grids
    d_omega = 2.0 * np.pi / (grids.n_to * grids.dt_fine)
    shifted = _envelope_crop(dataclasses.replace(grids, omega0=grids.omega0 + d_omega))
    assert not np.array_equal(shifted.crop_index, grids.crop_index)
    # The carrier moved with omega0, so that the axis is what is refused.
    moved = with_tables(problem, carrier=_carrier(shifted))
    with pytest.raises(TranslationError, match=re.escape(_AXIS_REFUSAL)) as refused:
        dataclasses.replace(moved, grids=shifted).validate()
    assert (
        f"(n_t = {grids.n_t}): {grids.n_t} of {grids.n_t} bins differ; bin 0 is -1 "
        "bins from omega0"
    ) in str(refused.value)
    assert str(refused.value).endswith("not 0 (SEP 8 section 4.9)")
    # The same offsets in ascending order, each once and all within [-n_t/2, n_t/2):
    # refused for their order, at bin 0. The check alone: the masks would have to be
    # sorted with the axis for a problem to hold it.
    ascending = _envelope_crop(dataclasses.replace(grids, omega=np.sort(grids.omega)))
    refusal = _envelope_crop_refusal(ascending)
    assert refusal is not None
    assert refusal.startswith(_AXIS_REFUSAL)
    assert f"bin 0 is {-(grids.n_t // 2)} bins from omega0" in refusal


_CARRIER_REFUSAL = "tables.carrier is not the kernel's carrier exp(+i omega0 t)"


@pytest.mark.parametrize("kind", ["plane_wave", "line"])
def test_the_envelope_seam_refuses_a_carrier_of_another_value(kind):
    # SEP 8 section 4.9: the carrier is exp(+i omega0 t_n) on the centred fine axis.
    # Its length, dtype and modulus do not fix it: the optics sign's carrier (the
    # conjugate) and the next bin's pass those checks and are refused by value. The
    # grid's carrier sits on bin 48; the neighbour, on odd bin 49, differs in its sign.
    problem = _assembled(kind, _THG)
    grids = problem.grids
    d_omega = 2.0 * np.pi / (grids.n_to * grids.dt_fine)
    # The premise: on the lattice, as the lattice module counts it.
    assert grids.omega0 / d_omega == pytest.approx(48.0, abs=LATTICE_TOLERANCE)
    route = problem.route
    assert isinstance(route, CrystalRoute) and route.tables.carrier is not None
    problem.validate()
    # The integer construction and the floating phase agree within the seam's bound.
    with_tables(problem, carrier=_carrier(grids)).validate()
    neighbour = _carrier(dataclasses.replace(grids, omega0=grids.omega0 + d_omega))
    for spoiled in (hold(np.conj(route.tables.carrier)), neighbour):
        with pytest.raises(TranslationError, match=re.escape(_CARRIER_REFUSAL)):
            with_tables(problem, carrier=spoiled).validate()
    # The bound is at rounding: a carrier 1e-12 off in frequency departs by about
    # pi mu 1e-12 = 1.5e-10 at the window's ends, some 550 times the bound
    # 8 eps (1 + pi mu) = 2.7e-13 at bin 48, and is refused.
    detuned = _carrier(dataclasses.replace(grids, omega0=grids.omega0 * (1.0 + 1e-12)))
    departure = np.max(np.abs(detuned - route.tables.carrier))
    assert 1e-10 < departure < 1e-9  # the premise
    with pytest.raises(TranslationError, match=re.escape(_CARRIER_REFUSAL)):
        with_tables(problem, carrier=detuned).validate()
    # Off the lattice the carrier is the floating phase, held to the same check.
    field = _problem(kind)
    fine = field.grids
    mu = fine.omega0 * fine.n_to * fine.dt_fine / (2.0 * np.pi)
    assert abs(mu - round(mu)) > 0.01  # the premise: off the lattice
    assert _as_envelope(field, carrier=_carrier(fine))._check_route(None) is None
    conjugate = hold(np.conj(_carrier(fine)))
    with pytest.raises(TranslationError, match=re.escape(_CARRIER_REFUSAL)):
        _as_envelope(field, carrier=conjugate)._check_route(None)


def _zero_launch(grid: EnvelopeGrid) -> np.ndarray:
    """A zero plane-wave state on `grid`: the check reads the grids alone."""
    return np.zeros((1, 2, grid.n_omega), complex)


@pytest.mark.parametrize("lattice", ["on", "off"])
def test_an_assembled_envelope_problem_passes_the_crop_check(lattice):
    # A problem assembled on an envelope grid holds the envelope layout: admitted,
    # through the full check of a run. On the lattice (the 400 to 1000 nm grid moved,
    # qualified, with its absorber) and off it (unmoved about 1030 nm, 0.365 bins off
    # the lattice, as a measurement assembles it with unqualified_envelope): the
    # offsets are counted from omega0, which need not be a lattice bin, so they are
    # integers on either grid and the check is the same.
    if lattice == "on":
        grid = _THG
        translation = make_envelope_crystal_problem(
            "plane_wave", grid, _zero_launch(grid), steps=40, absorber=absorber(grid)
        )
    else:
        grid = _OFF_LATTICE
        translation = make_envelope_crystal_problem(
            "plane_wave", grid, _zero_launch(grid), unqualified_envelope=True
        )
    problem, request = translation
    on = carrier_lattice(grid).on_lattice
    assert on is (lattice == "on")
    offsets = (grid.omega - grid.omega0) / grid.d_omega
    # The axis is offset times d_omega plus omega0: each sample carries a rounding of
    # its own size, which the difference and the quotient carry into the offset in
    # bins; four units of |omega| / d_omega cover the three (measured 1.4e-14 against
    # 1.1e-13 on both grids).
    rounding = 4.0 * EPS * float(np.max(np.abs(grid.omega))) / grid.d_omega
    assert np.max(np.abs(offsets - np.rint(offsets))) <= rounding
    assert np.array_equal(
        problem.grids.crop_index,
        fourier.crop_index(grid.n_t, grid.n_to, kind="envelope"),
    )
    assert _envelope_crop_refusal(problem.grids) is None
    validate_run(problem, request)


def _kerr(problem: PropagationProblem) -> None:
    compiled = compile_responses(
        (KerrResponse(chi3=1e-22),),
        GRID,
        None,
        density=1.0,
        z_max=_LENGTH,
        n_pol=2,
        mode_averaged=False,
        margin=DEFAULT_MARGIN,
        translated_prefactor=problem.responses.prefactor,
    )
    flags = Flags.from_content(
        problem.shape,
        problem.linear,
        problem.route.transform,
        compiled,
        problem.initial,
    )
    dataclasses.replace(problem, responses=compiled, flags=flags).validate()


_REFUSALS = {
    # SEP 8 section 4.9: an envelope grid's products need the carrier in the tables.
    "envelope": (_envelope, _NO_CARRIER),
    # SEP 8 section 6.7: one draw of noise would project onto both branches of every
    # sample; none is defined.
    "noise": (
        lambda problem: _with_noise(problem).validate(),
        "the crystal route carries no noise",
    ),
    # The crystal route's only response is the chi(2) tensor of its tables.
    "kerr": (_kerr, "admits only the χ⁽²⁾ tensor"),
    # SEP 8 section 6.7 (C10): the polarisation taper is refused.
    "taper": (
        lambda problem: _with_window(problem).validate(),
        "the polarisation taper",
    ),
    # SEP 8 section 6.4 item 1 (C2): a dense constant operator, no separable one.
    "separable": (
        lambda problem: _with_separable(problem).validate(),
        "linear.separable",
    ),
    # SEP 8 section 6.4: the prefactor is -i omega crop / (2 eps0 c), exactly.
    "prefactor": (
        lambda problem: _with_prefactor_ulp(problem).validate(),
        "prefactor_constant",
    ),
    "prefactor table": (
        lambda problem: _with_prefactor_table(problem).validate(),
        "prefactor_constant",
    ),
    # SEP 8 section 4.5: the mask lies inside the active band.
    "admitted": (
        lambda problem: _with_inactive_admitted(problem).validate(),
        "tables.admitted",
    ),
    # SEP 8 section 6.5: a statistic the route does not list is refused by name.
    "statistics": (
        lambda problem: _run(problem, StatsSpec(names=("energy", "omega0"))),
        "omega0 is unavailable on the crystal route",
    ),
    # The between-planes channel is not routed to the crystal statistics yet.
    "periodic": (
        lambda problem: _run(
            problem, StatsSpec(names=("energy",), periodic=("energy",))
        ),
        "periodic ('energy',)",
    ),
    # SEP 8 section 6.4 item 3 (C4): "tabulate" under the Runge-Kutta march would hold
    # six exponent volumes.
    "tabulate": (
        lambda problem: _run(problem, propagator_mode="tabulate"),
        "crystal propagation refuses propagator_mode='tabulate'",
    ),
}


@pytest.mark.parametrize("kind", _KINDS)
@pytest.mark.parametrize("change", sorted(_REFUSALS))
def test_crystal_refusals_by_name(kind, change):
    refused, match = _REFUSALS[change]
    with pytest.raises(TranslationError, match=re.escape(match)):
        refused(_problem(kind))


@pytest.mark.parametrize("kind", _KINDS)
def test_a_constant_that_is_not_its_tables_value_is_refused(kind):
    # The built constant is the table's own value at the start of its span, the very
    # array, so the shared agreement check passes it without comparing. A constant off
    # the table by a relative 1e-6, far above the check's 1e-12, is another array and is
    # refused by that shared check, which validation reaches before the crystal
    # route's own exact comparison.
    problem = _problem(kind)
    table = problem.responses.prefactor
    constant = problem.responses.prefactor_constant
    assert table is not None and constant is not None
    assert table(problem.responses.prefactor_span[0]) is constant
    scaled = dataclasses.replace(
        problem,
        responses=dataclasses.replace(
            problem.responses, prefactor_constant=_held(constant * (1.0 + 1e-6))
        ),
    )
    with pytest.raises(
        TranslationError,
        match=re.escape(
            "responses.prefactor_constant does not agree with the prefactor "
            "representation it stands in for"
        ),
    ):
        scaled.validate()


@pytest.mark.parametrize("kind", _KINDS)
def test_the_prefactor_refusal_names_what_differs(kind):
    # SEP 8 section 6.4: a missing constant names the representation; a wrong value
    # names its first sample, held and expected (repr round-trips both exactly).
    problem = _problem(kind)
    with pytest.raises(
        TranslationError, match=re.escape("prefactor_representation is 'table'")
    ):
        _with_prefactor_table(problem).validate()
    # The first offending sample in (column, branch, bin) order is named: on branch
    # 1 and, with more than one column, column 2, so that column and branch swapped
    # differ, before a second sample in a later column at a lower branch and bin, so
    # that an index read in another order names the second.
    active = np.flatnonzero(problem.grids.active_mask)
    if problem.shape[0] > 1:
        first, second = (2, 1, int(active[5])), (3, 0, int(active[2]))
    else:
        first, second = (0, 1, int(active[5])), (0, 1, int(active[7]))
    changed = _with_prefactor_ulp(problem, (second, first))
    held = changed.responses.prefactor_constant
    expected = problem.responses.prefactor_constant
    assert held is not None and expected is not None
    column, branch, bin_ = first
    sample = (
        f"2 sample(s) are not, the first (column {column}, branch {branch}, bin "
        f"{bin_}) holds {complex(held[first])!r}, expected {complex(expected[first])!r}"
    )
    with pytest.raises(TranslationError, match=re.escape(sample)):
        changed.validate()


@pytest.mark.parametrize("value", [0.5, 1.5])
def test_the_taper_refusal_names_the_first_bin_that_is_not_one(value):
    # SEP 8 section 6.7: a taper entry above 1 is named too (the minimum would be 1).
    problem = _problem("plane_wave")
    match = f"bin {_taper_bin(problem)} holds {value!r}"
    with pytest.raises(TranslationError, match=re.escape(match)):
        _with_window(problem, value).validate()


@pytest.mark.parametrize("kind", _KINDS)
def test_low_storage_tabulate_is_admitted_on_a_crystal_route(kind):
    # SEP 8 section 6.4 item 3: the low-storage march tabulates one volume; "recompute"
    # is admitted under any march.
    _run(
        _problem(kind),
        propagator_mode="tabulate",
        integrator=LowStorageRungeKutta(),
        **_fixed(_LENGTH / 8),
    )
    _run(_problem(kind), propagator_mode="recompute")


def _first_admitted(problem: PropagationProblem, *, in_box: bool) -> tuple[int, int]:
    """The first admitted ``(column, bin)`` of a column in or out of the box."""
    route = problem.route
    assert isinstance(route, CrystalRoute)
    tables = route.tables
    box = tables.product_box if in_box else ~tables.product_box
    column = int(np.flatnonzero(box)[0])
    return column, int(np.flatnonzero(tables.admitted[column])[0])


def _drop_from_mask(
    problem: PropagationProblem, column: int, bin_: int
) -> PropagationProblem:
    """The problem with one sample left off the mask, as the translation leaves one.

    Its field map is zeroed there and its operator is the evanescent cap's.
    """
    route = problem.route
    assert isinstance(route, CrystalRoute)
    tables = route.tables
    admitted = tables.admitted.copy()
    admitted[column, bin_] = False
    field_map = tables.field_map.copy()
    field_map[column, :, :, bin_] = 0.0
    phi = problem.linear.phi_constant
    assert phi is not None
    phi = phi.copy()
    half = (tables.transverse_rate[column] + tables.spectral_rate[bin_]) / 2
    phi[column, :, bin_] = -tables.evanescent_rate - half
    tables = dataclasses.replace(
        tables, admitted=_held(admitted), field_map=_held(field_map)
    )
    return dataclasses.replace(
        problem,
        route=dataclasses.replace(route, tables=tables),
        linear=dataclasses.replace(problem.linear, phi_constant=_held(phi)),
    )


@pytest.mark.parametrize("kind", _KINDS)
def test_launch_off_the_mask_or_box_is_refused(kind):
    # SEP 8 sections 4.5 and 6.7: the launch is exactly zero off the mask M and
    # outside the product box. Exactly: one sample of 1e-300 is refused, its count
    # and share named; the share is formed without underflow (1e-300 squared is 0).
    # Every active sample of these grids is admitted, so one is left off the mask.
    problem = _problem(kind)
    column, bin_ = _first_admitted(problem, in_box=True)
    off_mask = _drop_from_mask(problem, column, bin_)
    field0 = np.zeros(problem.shape, complex)
    field0[column, 1, bin_] = 1e-300
    with pytest.raises(
        TranslationError, match=r"1 sample\(s\) .* share 1\.000e\+00 of"
    ):
        _launch(off_mask, field0).validate()
    # A launch with a share below one: one admitted sample of amplitude 1, one off the
    # mask of 1e-3, so the share off is 1e-6 / (1 + 1e-6).
    field0[column, 1, bin_] = 1e-3
    field0[column, 0, bin_ + 1] = 1.0
    with pytest.raises(TranslationError, match=r"share 1\.000e-06 of"):
        _launch(off_mask, field0).validate()
    # A launch zero there passes.
    field0[column, 1, bin_] = 0.0
    _launch(off_mask, field0).validate()

    if kind == "plane_wave":  # the plane wave's one column is in its box
        return
    # On the mask, outside the product box.
    column, bin_ = _first_admitted(problem, in_box=False)
    field0 = np.zeros(problem.shape, complex)
    field0[column, 0, bin_] = 1e-300
    with pytest.raises(TranslationError, match=r"1 sample\(s\)"):
        _launch(problem, field0).validate()


@pytest.mark.parametrize("kind", _KINDS)
def test_a_power_weight_is_refused_on_every_crystal_kind(kind):
    # SEP 8 section 6.5: the equal-flux branches carry the common measure, so a crystal
    # problem of every kind carries no power weight, and one attached is refused.
    problem = _problem(kind)
    weight = PiecewiseChebyshev(
        _held(np.ones((1, 1, *problem.shape))),
        _held(np.array(problem.linear.z_span)),
        _held(np.zeros(1, dtype=np.intp)),
        _held(np.zeros(0)),
    )
    weighted = dataclasses.replace(
        problem,
        linear=dataclasses.replace(
            problem.linear,
            power_weight_representation="constant",
            power_weight=weight,
            power_weight_constant=_held(np.ones(problem.shape)),
        ),
    )
    with pytest.raises(
        TranslationError, match="power_weight must be absent on a crystal route"
    ):
        weighted.validate()


def _with_phi(
    problem: PropagationProblem, sample: tuple[int, int, int], value: complex
) -> PropagationProblem:
    phi = problem.linear.phi_constant
    assert phi is not None
    phi = phi.copy()
    phi[sample] = value
    linear = dataclasses.replace(problem.linear, phi_constant=_held(phi))
    return dataclasses.replace(problem, linear=linear)


def _operator_refusal(
    problem: PropagationProblem, changed: PropagationProblem, sample: tuple[int, ...]
) -> str:
    """The refusal's naming of `sample`, its held and expected values, from `changed`.

    The expected value is formed here from the changed tables, as SEP 8 section 6.4
    states the operator: on the mask only its real part is fixed by the tables.
    """
    route = changed.route
    assert isinstance(route, CrystalRoute)
    tables = route.tables
    phi = changed.linear.phi_constant
    assert phi is not None
    column, branch, bin_ = sample
    half = (tables.transverse_rate[column] + tables.spectral_rate[bin_]) / 2
    if not problem.grids.active_mask[bin_]:
        place, expected = (
            "outside the active band",
            repr(complex(-tables.spectral_rate[bin_] / 2)),
        )
    elif tables.admitted[column, bin_]:
        place, expected = "on the mask", f"a real part of {float(-half)!r}"
    else:
        place = "in the active band off the mask"
        expected = repr(complex(-tables.evanescent_rate - half))
    return (
        f"the first (column {column}, branch {branch}, bin {bin_}, {place}) holds "
        f"{complex(phi[sample])!r}, expected {expected}"
    )


def _first_off_mask(problem: PropagationProblem) -> tuple[int, int]:
    """The first in-band ``(column, bin)`` off the mask, in C order."""
    route = problem.route
    assert isinstance(route, CrystalRoute)
    off = ~route.tables.admitted & problem.grids.active_mask
    column, bin_ = np.argwhere(off)[0]
    return int(column), int(bin_)


@pytest.mark.parametrize(
    ("kind", "change"),
    [
        ("plane_wave", "spectral_rate"),
        ("line", "spectral_rate"),
        ("cartesian", "spectral_rate"),
        ("line", "transverse_rate"),
        ("line", "evanescent_rate"),
        ("cartesian", "evanescent_rate"),
    ],
)
def test_the_operator_must_carry_its_tables_rates(kind, change):
    # SEP 8 section 6.4: D is -alpha_E - (alpha_T[c] + alpha_S[b]) / 2 in the band off
    # M, -alpha_S[b] / 2 outside it, and of real part -(alpha_T + alpha_S) / 2 on M,
    # exactly as crystal_operator builds it from the same bits. Tables whose rates
    # differ from the operator's are refused, naming the first sample in (column,
    # branch, bin) order, its value and the one the tables give. The evanescent cap
    # reaches only samples off the mask, so it is changed on the off-mask cases; the
    # transverse ramp is the design's, so the design changes with the tables.
    off_mask = change == "evanescent_rate"
    problem = (
        make_crystal_problem(kind, off_mask=True).problem
        if off_mask
        else _problem(kind)
    )
    if change == "transverse_rate":
        problem = _with_design(problem, _ramp_design(problem.shape[0], 50.0))
    route = problem.route
    assert isinstance(route, CrystalRoute)
    tables = route.tables
    if change == "transverse_rate":
        assert route.transverse is not None
        ramp = _held(tables.transverse_rate + 1.0)
        design = dataclasses.replace(route.transverse, ramp_rate=ramp)
        changed = dataclasses.replace(
            problem,
            route=dataclasses.replace(
                route,
                tables=dataclasses.replace(tables, transverse_rate=ramp),
                transverse=design,
            ),
        )
    else:
        value = {
            "spectral_rate": lambda: _held(tables.spectral_rate + 5.0),
            "evanescent_rate": lambda: tables.evanescent_rate * 1e3,
        }[change]()
        changed = with_tables(problem, **{change: value})
    if off_mask:
        column, bin_ = _first_off_mask(problem)
        first = (column, 0, bin_)
    elif change == "transverse_rate":  # outside the band the ramp does not enter
        first = (0, 0, int(np.flatnonzero(problem.grids.active_mask)[0]))
    else:
        first = (0, 0, 0)  # every sample's rate changed: the first is the first
    with pytest.raises(TranslationError, match=r"linear\.phi_constant") as caught:
        changed.validate()
    assert _operator_refusal(problem, changed, first) in str(caught.value)


@pytest.mark.parametrize("kind", ["line", "cartesian"])
def test_the_operator_refusal_reaches_every_region_by_one_ulp(kind):
    # SEP 8 section 6.4: one ulp off D's real part on the mask, its value off the mask
    # in the band, its imaginary part there, or its value outside the band, is
    # refused, naming the sample; on the mask the imaginary part, -(k_z - beta1
    # omega), is not fixed by the tables and one ulp there passes.
    problem = make_crystal_problem(kind, off_mask=True).problem
    phi = problem.linear.phi_constant
    assert phi is not None
    route = problem.route
    assert isinstance(route, CrystalRoute)
    column, bin_ = _first_admitted(problem, in_box=True)
    on_mask = (column, 1, bin_)
    value = phi[on_mask]
    assert value.real == 0.0
    _with_phi(
        problem, on_mask, complex(value.real, np.nextafter(value.imag, 0.0))
    ).validate()
    column, bin_ = _first_off_mask(problem)
    inactive = int(np.flatnonzero(~problem.grids.active_mask)[-1])
    off_value = phi[column, 1, bin_]
    outside = phi[column, 0, inactive]
    for sample, changed_value in (
        # No rate reaches this sample (asserted below), so the real part is zero:
        # one ulp below it is the smallest negative subnormal.
        (on_mask, complex(np.nextafter(value.real, -np.inf), value.imag)),
        ((column, 1, bin_), complex(np.nextafter(off_value.real, 0.0), 0.0)),
        ((column, 1, bin_), complex(off_value.real, 5e-324)),
        ((column, 0, inactive), complex(np.nextafter(outside.real, -np.inf), 0.0)),
    ):
        changed = _with_phi(problem, sample, changed_value)
        with pytest.raises(TranslationError, match=r"linear\.phi_constant") as caught:
            changed.validate()
        message = str(caught.value)
        assert "1 sample(s) are not" in message
        assert _operator_refusal(problem, changed, sample) in message


def test_the_operator_must_move_at_the_tables_group_delay():
    # SEP 8 section 6.4: the frame term is beta1 omega with the tables' beta1, a
    # constant table along z. A beta1 one ulp from the tables', a table that varies
    # along z, and none at all are each refused, naming what they hold.
    problem = _problem("line")
    route = problem.route
    assert isinstance(route, CrystalRoute)
    beta1 = route.tables.beta1
    shifted = float(np.nextafter(beta1, np.inf))
    with pytest.raises(TranslationError, match=r"linear\.beta1") as caught:
        with_tables(problem, beta1=shifted).validate()
    assert f"tables.beta1 = {shifted!r}" in str(caught.value)
    assert f"holds {beta1!r}" in str(caught.value)
    table = problem.linear.beta1
    assert table is not None
    coefficients = np.zeros((table.coefficients.shape[0], 2))
    coefficients[:, 0] = beta1
    coefficients[:, 1] = 1e-20
    sloped = dataclasses.replace(
        table,
        coefficients=_held(coefficients),
        degrees=_held(np.ones_like(table.degrees)),
    )
    with pytest.raises(TranslationError, match="constant along z"):
        dataclasses.replace(
            problem, linear=dataclasses.replace(problem.linear, beta1=sloped)
        ).validate()
    with pytest.raises(TranslationError, match=r"linear\.beta1 is None"):
        dataclasses.replace(
            problem, linear=dataclasses.replace(problem.linear, beta1=None)
        ).validate()


def _ramp_design(n_columns: int, peak: float) -> SpatialAbsorberDesign:
    """A transverse design whose ramp, a power rate in 1/m, rises to `peak`."""
    ramp = np.linspace(0.0, peak, n_columns)
    return SpatialAbsorberDesign(
        specification=SpatialAbsorber(real_space=False),
        ramp_rate=ramp,
        ramp_strength=peak,
        kappa_s=(0.0,),
    )


def test_crystal_exponent_budget_names_the_crystal_operator():
    # SEP 8 section 6.4 item 2 (C3): the budget's bounds are the dense table's extremes
    # (radial_rate_bounds), and the refusal names the crystal operator. A ramp of
    # 2e8 1/m makes the step floor below breach the budget; the floor is set from the
    # bound itself, 2 % past log(DBL_MAX).
    problem = _with_design(_problem("line"), _ramp_design(16, 2e8))
    bounds = radial_rate_bounds(problem.linear)
    assert bounds.loss >= 1e7  # the ramp, halved, binds
    floor = 1.02 * LOG_DBL_MAX / bounds.loss
    assert floor < _LENGTH / 8
    with pytest.raises(TranslationError, match="overflows") as caught:
        _run(problem, dz_min=floor, dz_init=floor)
    assert "the crystal operator's attenuation" in str(caught.value)
    inside = 0.5 * LOG_DBL_MAX / bounds.loss
    _run(problem, dz_min=inside, dz_init=inside)


def test_crystal_collar_crossing_is_checked():
    # SEP 40 section 4.7 on the crystal route: a fixed schedule whose step is past the
    # requested collar's crossing limit is refused, read from the route's transverse
    # design. The collar is the one the assembly designs on a 64-sample line with room
    # for it (a 16-sample line has none); its crossing step, 2.5e-2 m, is far past
    # this 1e-4 m run, so the design is given a crossing step of 1e-5 m by hand.
    problem = assemble_crystal(
        GRID,
        LineGrid(3e-4, 64, 2.0),
        MEDIUM,
        ORIENTATION,
        np.zeros((64, 2, GRID.n_omega), complex),
        frame=FRAME,
        thresholds=TEST_THRESHOLDS,
        controller=PIController(rtol=1e-8, atol=1e-14),
        save_planes=[_LENGTH],
        dz_max=_LENGTH,
        dz_init=_LENGTH / 100,
        spatial_absorber=SpatialAbsorber(kappa=6e4),
    ).problem
    route = problem.route
    assert isinstance(route, CrystalRoute)
    assert route.transverse is not None and route.transverse.has_collar
    crossing = 1e-5
    design = dataclasses.replace(route.transverse, crossing_step=crossing)
    problem = dataclasses.replace(
        problem, route=dataclasses.replace(route, transverse=design)
    )
    bound = crossing * CROSSING_FIXED / CROSSING_ADAPTIVE
    assert _LENGTH / 4 > bound > _LENGTH / 2**10
    with pytest.raises(TranslationError, match="the collar-crossing limit"):
        _run(problem, **_fixed(_LENGTH / 4))
    _run(problem, **_fixed(_LENGTH / 2**10))


def _same_record(left: object, right: object) -> bool:
    """Whether two records hold the same values, arrays bit for bit, recursively."""
    if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
        return (
            isinstance(left, np.ndarray)
            and isinstance(right, np.ndarray)
            and left.dtype == right.dtype
            and np.array_equal(left, right)
        )
    if dataclasses.is_dataclass(left) and not isinstance(left, type):
        return type(left) is type(right) and all(
            _same_record(getattr(left, entry.name), getattr(right, entry.name))
            for entry in dataclasses.fields(left)
        )
    if isinstance(left, tuple) and isinstance(right, tuple):
        return len(left) == len(right) and all(
            map(_same_record, left, right, strict=True)
        )
    return left == right


def test_with_design_places_a_design_as_the_assembly_does():
    # SEP 40 on the crystal route: the design attached by hand above is the one the
    # assembly attaches, so the budget and collar tests read the assembly's operator.
    assembled = make_crystal_problem(
        "line", spatial_absorber=SpatialAbsorber(real_space=False)
    ).problem
    route = assembled.route
    assert isinstance(route, CrystalRoute) and route.transverse is not None
    assert np.any(route.tables.transverse_rate != 0.0)
    attached = _with_design(_problem("line"), route.transverse)
    attached_route = attached.route
    assert isinstance(attached_route, CrystalRoute)
    assert _same_record(attached.linear.phi_constant, assembled.linear.phi_constant)
    assert _same_record(
        attached_route.tables.transverse_rate, route.tables.transverse_rate
    )
    assert _same_record(attached_route.tables.column_weight, route.tables.column_weight)
    assert _same_record(attached_route.transform, route.transform)
