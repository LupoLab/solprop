# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The kernel contract's checks of a crystal problem (SEP 8 sections 6.4, 6.7 and 9).

Each problem is built by hand from the crystal translation's own functions: the branch
tables (:func:`solprop.translate.crystal.branch_tiles`), the dense operator and the
prefactor, compiled with no response. A valid problem of every kind passes
:meth:`PropagationProblem.validate` and :func:`validate_run`; each refusal below is
reached by one change to it and named by the quantity it refuses (items C1 to C5 and
C9 of SEP 8 section 9).

Thresholds. Every crystal threshold is a test value: SEP 8 Appendix E sets none yet.
The grid, medium and orientation are those of ``test_crystal_translation.py``, whose
admitted cone lies inside the sign bound and whose optic axes lie outside the
degeneracy cone.
"""

import dataclasses
import re

import numpy as np
import pytest

from builders import biaxial_medium
from solprop._ownership import hold
from solprop.boundaries import SpatialAbsorber
from solprop.crystal import (
    GAUGE_RULE,
    CrystalFrame,
    CrystalOrientation,
    CrystalThresholds,
)
from solprop.exceptions import TranslationError
from solprop.grid import EnvelopeGrid, FieldGrid, FreeGrid, LineGrid, PlaneWaveGrid
from solprop.nonlinear.responses import KerrResponse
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
from solprop.translate.crystal_tables import CrystalTables, plane_wave_transform
from solprop.translate.free import free_transform
from solprop.translate.masks import build_masks
from solprop.translate.problem import (
    LOG_DBL_MAX,
    Flags,
    Initial,
    PropagationProblem,
    validate_run,
)
from solprop.translate.radial import radial_rate_bounds
from solprop.translate.responses import compile_responses
from solprop.translate.routes import CrystalKind, CrystalRoute
from solprop.translate.run_request import describe_run
from solprop.translate.spatial import SeparableOperator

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

_MARGIN = 0.05

_GRID = FieldGrid.from_limits(_LENGTH, 1e-6, (5e-7, 2e-6), 1e-13)

_BETA1 = 5.4e-9
"""The frame's group delay per length, s/m."""

_FRAME = CrystalFrame.direct(_BETA1)
_MEDIUM = biaxial_medium(1.5, 1.6, 1.7)
_ORIENTATION = CrystalOrientation.from_wave_normal(0.6, 0.4, 0.3)
_EVANESCENT = 200.0

_KINDS: tuple[CrystalKind, ...] = ("plane_wave", "line", "cartesian")


def _space(kind: CrystalKind) -> PlaneWaveGrid | FreeGrid:
    if kind == "plane_wave":
        return PlaneWaveGrid()
    return LineGrid(3e-4, 16) if kind == "line" else FreeGrid(3e-4, 16, 3e-4, 8)


def _crystal_problem(
    kind: CrystalKind,
    *,
    grid: FieldGrid | EnvelopeGrid = _GRID,
    design: SpatialAbsorberDesign | None = None,
    responses: tuple[object, ...] = (),
) -> PropagationProblem:
    """A valid crystal problem of one kind, launched at zero, built by hand.

    `design` is a transverse design on a line or Cartesian grid: its ramp enters the
    operator and its collar, if any, the transform.
    """
    space = _space(kind)
    branches = crystal.branch_tiles(
        _MEDIUM, _ORIENTATION, grid, space, frame=_FRAME, thresholds=_THRESHOLDS
    )
    if isinstance(space, PlaneWaveGrid):
        transform = plane_wave_transform(grid, z_max=_LENGTH, margin=_MARGIN)
    else:
        collar = None if design is None else design.collar_rate
        transform = free_transform(
            space, n_pol=2, z_max=_LENGTH, collar_rate=collar, margin=_MARGIN
        )
    n_modes = branches.admitted.shape[0]
    q_x, q_y = crystal.crystal_columns(space)
    geometry = transform.geometry
    weight = np.ones(1) if geometry is None else geometry.spectral_weights
    spectral = np.zeros(grid.n_omega)
    transverse = np.zeros(n_modes) if design is None else design.ramp_rate
    tables = CrystalTables(
        field_map=branches.field_map,
        admitted=branches.admitted,
        q=hold(np.column_stack((q_x, q_y))),
        column_weight=hold(np.array(weight, dtype=np.float64)),
        product_box=crystal.product_box(space, _THRESHOLDS.product_margin),
        d_lab=hold(np.zeros((3, 6))),
        spectral_rate=hold(spectral),
        transverse_rate=hold(np.array(transverse, dtype=np.float64)),
        evanescent_rate=_EVANESCENT,
        beta1=_BETA1,
        anchor_bin=branches.anchor_bin,
        gauge_rule=GAUGE_RULE,
        frame=_FRAME,
        thresholds=_THRESHOLDS,
    )
    route = CrystalRoute(
        kind=kind, transform=transform, tables=tables, transverse=design
    )
    linear = crystal.crystal_operator(
        branches.k_z,
        branches.admitted,
        omega=grid.omega,
        active=grid.active_mask,
        beta1=_BETA1,
        spectral_rate=spectral,
        transverse_rate=transverse,
        evanescent_rate=_EVANESCENT,
        z_max=_LENGTH,
        margin=_MARGIN,
    )
    compiled = compile_responses(
        responses,
        grid,
        None,
        density=1.0,
        z_max=_LENGTH,
        n_pol=2,
        mode_averaged=False,
        margin=_MARGIN,
        translated_prefactor=crystal.crystal_prefactor(
            grid, n_modes, z_max=_LENGTH, margin=_MARGIN
        ),
    )
    shape = (n_modes, 2, grid.n_omega)
    initial = Initial(np.zeros(shape, complex), None, "none")
    return PropagationProblem(
        grid_kind="envelope" if isinstance(grid, EnvelopeGrid) else "field",
        shape=shape,
        flags=Flags.from_content(shape, linear, transform, compiled, initial),
        grids=build_masks(grid),
        linear=linear,
        responses=compiled,
        initial=initial,
        route=route,
    )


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


_PROBLEMS: dict[CrystalKind, PropagationProblem] = {}


def _problem(kind: CrystalKind) -> PropagationProblem:
    """The valid problem of one kind, built once (its arrays are read-only)."""
    if kind not in _PROBLEMS:
        _PROBLEMS[kind] = _crystal_problem(kind)
    return _PROBLEMS[kind]


@pytest.mark.parametrize("kind", _KINDS)
def test_a_hand_built_crystal_problem_validates(kind):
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


def _with_prefactor_ulp(problem: PropagationProblem) -> PropagationProblem:
    constant = problem.responses.prefactor_constant
    assert constant is not None
    changed = constant.copy()
    bin_ = _prefactor_bin(problem)
    value = changed[0, 0, bin_]
    changed[0, 0, bin_] = complex(value.real, np.nextafter(value.imag, -np.inf))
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
    grid = EnvelopeGrid.from_limits(_LENGTH, 1e-6, (5e-7, 2e-6), 1e-13)
    _crystal_problem(_kind(problem), grid=grid).validate()


def _kind(problem: PropagationProblem) -> CrystalKind:
    route = problem.route
    assert isinstance(route, CrystalRoute)
    return route.kind


def _kerr(problem: PropagationProblem) -> None:
    _crystal_problem(_kind(problem), responses=(KerrResponse(chi3=1e-22),)).validate()


_REFUSALS = {
    # SEP 8 section 4.9: an envelope grid's carrier lattice is not built yet.
    "envelope": (_envelope, "use a field grid"),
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
    # SEP 8 sections 6.5 and 6.6: the statistics of the branch amplitudes are not
    # built yet; a periodic one is refused alike.
    "statistics": (
        lambda problem: _run(problem, StatsSpec(names=("energy",))),
        "statistics on the crystal route",
    ),
    # A periodic statistic is one of the names (StatsSpec refuses one that is not).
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
def test_the_prefactor_refusal_names_what_differs(kind):
    # SEP 8 section 6.4: a missing constant names the representation; a wrong value
    # names its first sample, held and expected (repr round-trips both exactly).
    problem = _problem(kind)
    with pytest.raises(
        TranslationError, match=re.escape("prefactor_representation is 'table'")
    ):
        _with_prefactor_table(problem).validate()
    changed = _with_prefactor_ulp(problem)
    bin_ = _prefactor_bin(problem)
    held = changed.responses.prefactor_constant
    expected = problem.responses.prefactor_constant
    assert held is not None and expected is not None
    sample = (
        f"(column 0, branch 0, bin {bin_}) holds {complex(held[0, 0, bin_])!r}, "
        f"expected {complex(expected[0, 0, bin_])!r}"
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
    """The problem with one sample left off the mask, its field map zeroed there."""
    route = problem.route
    assert isinstance(route, CrystalRoute)
    admitted = route.tables.admitted.copy()
    admitted[column, bin_] = False
    field_map = route.tables.field_map.copy()
    field_map[column, :, :, bin_] = 0.0
    tables = dataclasses.replace(
        route.tables, admitted=_held(admitted), field_map=_held(field_map)
    )
    return dataclasses.replace(problem, route=dataclasses.replace(route, tables=tables))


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
    # 2e7 1/m makes the step floor below breach the budget; the floor is set from the
    # bound itself, 2 % past log(DBL_MAX).
    problem = _crystal_problem("line", design=_ramp_design(16, 2e7))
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
    # design. The collar is weak (10 1/m) so the stability limit is far longer.
    space = LineGrid(3e-4, 16)
    collar = np.zeros(space.n_x)
    collar[[0, -1]] = 10.0
    crossing = 1e-5
    design = dataclasses.replace(
        _ramp_design(16, 0.0),
        collar_rate=collar,
        alpha0=10.0,
        crossing_step=crossing,
    )
    problem = _crystal_problem("line", design=design)
    bound = crossing * CROSSING_FIXED / CROSSING_ADAPTIVE
    assert _LENGTH / 4 > bound > _LENGTH / 2**10
    with pytest.raises(TranslationError, match="the collar-crossing limit"):
        _run(problem, **_fixed(_LENGTH / 4))
    _run(problem, **_fixed(_LENGTH / 2**10))
