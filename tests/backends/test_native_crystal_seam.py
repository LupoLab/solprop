# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The crystal route's seam on native: its lowering and its checks (SEP 8 section 6.9).

Below the backend, which refuses the route until native runs its stage: each crystal
problem the parity rows build is lowered (``_lower``) and its ``Problem.Crystal``
group compared, value for value, with the tables, the operator and the prefactor it
came from; the grid's windows and counts with the reference pass's own. The native
checks admit every row, the spectral-only loss included, and then refuse it because
the stage is not built. Each feature the crystal route does not run is refused by
name, in the lowering or in the native checks, and so is a field map or tensor with
its axes swapped although its size is right.
"""

import dataclasses
import re
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from backends import crystal_rows
from backends.crystal_cases import (
    GRID,
    LENGTH,
    make_crystal_problem,
    make_envelope_crystal_problem,
)
from parity_ladder import Built, Row
from solprop.backends.node_chunk import plan_node_chunk
from solprop.backends.numpy_ref.crystal_pass import CrystalPass
from solprop.boundaries import absorber
from solprop.constants import EPS0
from solprop.exceptions import BackendError
from solprop.grid import EnvelopeGrid
from solprop.monitor import BoundaryCheck, BoundaryMonitor
from solprop.stats import StatsSpec
from solprop.stepper.lattice import layout_lattice
from solprop.stepper.multistep import Multistep
from solprop.translate.crystal_envelope import moved_grid
from solprop.translate.problem import PropagationProblem
from solprop.translate.routes import CrystalRoute
from solprop.translate.run_request import RunRequest
from solprop.translate.stage import terms

solprop_native = pytest.importorskip("solprop_native")

from solprop_native import _core  # noqa: E402 - after the importorskip
from solprop_native._device import native_node_chunk  # noqa: E402
from solprop_native._lowering import (  # noqa: E402
    _lower,  # pyright: ignore[reportPrivateUsage]
    _LowerPlan,  # pyright: ignore[reportPrivateUsage]
)

ADMITTED = "this crystal problem passes its checks"
"""The native checks' last refusal: every check before it admitted the problem."""

KINDS = (
    ("plane_wave", False),
    ("line", False),
    ("cartesian", False),
    ("line", True),
    ("cartesian", True),
)
"""Each kind's default problem, and the line and plane with in-band samples off M."""


def _param(row: Row):
    marks = [pytest.mark.medium] if row.medium else []
    return pytest.param(row, id=row.id, marks=marks)


ROWS = [_param(row) for row in crystal_rows.rows()]
"""Every crystal parity row: each kind, both oversamplings, the loss row."""


def _lowered(
    problem: PropagationProblem, request: RunRequest, built: Built | None = None
):
    """Lower `problem` as the backend would, in the row's node chunks when given."""
    options = None if built is None else built.options
    chunk = native_node_chunk(problem, plan_node_chunk(problem, options), device=False)
    plan = _LowerPlan(terms=terms(problem), node_chunk=chunk)
    return _lower(problem, request, plan)


def _kind(
    kind: str, *, off_mask: bool = False
) -> tuple[PropagationProblem, RunRequest, Any]:
    problem, request = make_crystal_problem(kind, off_mask=off_mask)  # pyright: ignore[reportArgumentType]
    return problem, request, _lowered(problem, request)


def _tables(problem: PropagationProblem):
    route = problem.route
    assert isinstance(route, CrystalRoute)
    return route.tables


def _transverse_shape(problem: PropagationProblem) -> tuple[int, int]:
    geometry = problem.transform.geometry
    return (1, 1) if geometry is None else tuple(geometry.shape)  # pyright: ignore[reportReturnType]


def _admitted_by_the_checks(native: Any) -> None:
    """Assert that every native check admits `native`, up to the stage's refusal.

    The workspace takes the problem it is built from: `native` is spent after.
    """
    native.validate()
    with pytest.raises(ValueError, match=re.escape(ADMITTED)):
        _core.Workspace(native)


# -- the lowering -------------------------------------------------------------------


def _same_group(problem: PropagationProblem, native: Any) -> None:
    """Assert `native`'s crystal group and geometry are `problem`'s, value for value."""
    tables = _tables(problem)
    crystal = native.crystal
    n_modes, n_pol, n_omega = problem.shape
    n_x, n_y = _transverse_shape(problem)
    phi = problem.linear.phi_constant
    prefactor = problem.responses.prefactor_constant
    assert phi is not None
    assert prefactor is not None
    rows = np.asarray(prefactor).reshape(-1, n_omega)
    # Premises: two branches, every prefactor row the first, the field map non-zero,
    # a sample mask that leaves bins out (so that its zeros are checked), the window
    # off one somewhere (so that its crossing is checked).
    assert n_pol == 2
    assert np.array_equal(rows, np.broadcast_to(rows[0], rows.shape))
    assert np.any(tables.field_map != 0.0)
    assert not np.all(tables.admitted)
    assert np.any(problem.grids.t_window_fine != 1.0)

    assert crystal.enabled
    assert crystal.epsilon0 == EPS0
    assert crystal.chi3 == tables.chi3
    assert np.array_equal(crystal.field_map, tables.field_map.reshape(-1))
    assert np.array_equal(crystal.phi, np.asarray(phi).reshape(-1))
    assert np.array_equal(crystal.prefactor, rows[0])
    assert np.array_equal(crystal.admitted, tables.admitted.reshape(-1))
    assert np.array_equal(crystal.d_lab, tables.d_lab.reshape(-1))
    assert np.array_equal(crystal.column_weight, tables.column_weight)
    geometry = problem.transform.geometry
    rate = np.zeros(1) if geometry is None else geometry.absorber_rate
    assert np.array_equal(crystal.node_rate, rate)

    # The transverse grid without the separable operator, and nothing modal.
    dims, spatial = native.dims, native.spatial
    assert (spatial.n_x, spatial.n_y) == (n_x, n_y)
    assert dims.n_modes == dims.n_nodes == n_x * n_y == n_modes
    assert (dims.n_pol_state, dims.n_pol_transform) == (2, 1)
    assert dims.family == _core.FieldFamily.field_real
    for name in (
        "k_squared",
        "numerator",
        "kperp_sq",
        "spectral_rate",
        "absorber_rate",
        "k_x",
        "spectral_weights",
        "on_axis",
        "absorber_matrix",
    ):
        assert getattr(spatial, name).size == 0, name
    assert spatial.evanescent_rate == 0.0
    linear = native.linear
    assert (linear.n_phi_terms, linear.n_prefactor_terms) == (1, 1)
    assert linear.phi_terms.size == linear.prefactor_terms.size == 0
    transform = native.transform
    assert transform.synthesis_matrix.size == transform.projection_matrix.size == 0
    assert (transform.synthesis, transform.projection) == (0.0, 0.0)
    assert native.grid.power_weight.size == 0


@pytest.mark.parametrize(("kind", "off_mask"), KINDS)
def test_each_kind_lowers_its_tables_as_they_are(kind: str, off_mask: bool):
    problem, _, native = _kind(kind, off_mask=off_mask)
    tables = _tables(problem)
    active = problem.grids.active_mask
    # The premise of the off-mask configurations: in-band samples off the mask.
    assert bool(np.any(~tables.admitted & active)) == off_mask
    _same_group(problem, native)
    _admitted_by_the_checks(native)


@pytest.mark.parametrize("row", ROWS)
def test_each_parity_row_lowers_and_is_admitted(row: Row):
    built = row.build()
    native = _lowered(built.problem, built.run_request, built)
    _same_group(built.problem, native)
    _admitted_by_the_checks(native)


def test_a_spectral_only_loss_is_admitted_through_the_operator():
    """The loss row: Re D non-zero, no temporal absorber, no collar, no crossing."""
    (row,) = [one for one in crystal_rows.rows() if crystal_rows.case_of(one).loss]
    built = row.build()
    problem = built.problem
    phi = problem.linear.phi_constant
    assert phi is not None
    assert np.min(np.real(phi)) < 0.0
    assert problem.responses.temporal_absorber is None
    assert problem.split_crossing is None
    native = _lowered(problem, built.run_request, built)
    assert np.array_equal(native.crystal.phi, np.asarray(phi).reshape(-1))
    assert not native.absorber.in_stage
    assert not native.absorber.split_step
    assert not np.any(native.crystal.node_rate)
    _admitted_by_the_checks(native)


@pytest.mark.parametrize("row", ROWS)
def test_the_grid_crosses_as_the_reference_pass_reads_it(row: Row):
    """The fine window, crop and counts the crystal pass reads, from other groups.

    The reference pass multiplies the polarisation by ``t_window_fine`` and scales
    the inverse temporal transform by ``pad_scale = n_to / n_t``; natively the window
    is ``grid.time_window`` and the scale is ``1 / n_t`` from ``dims``.
    """
    built = row.build()
    problem = built.problem
    native = _lowered(problem, built.run_request, built)
    reference = CrystalPass(problem, node_chunk=native.dims.node_chunk)
    window = reference._t_window  # pyright: ignore[reportPrivateUsage]
    crop = reference._crop_index  # pyright: ignore[reportPrivateUsage]
    n_to = reference._n_to  # pyright: ignore[reportPrivateUsage]
    pad_scale = reference._pad_scale  # pyright: ignore[reportPrivateUsage]
    assert np.any(window != 1.0)
    assert np.array_equal(native.grid.time_window, window)
    assert np.array_equal(native.grid.crop_index, crop)
    assert native.dims.n_to == n_to
    assert native.dims.n_t * pad_scale == n_to
    assert np.all(native.grid.omega_window == 1.0)
    # The row's own chunk, which leaves a remainder off the plane wave.
    if built.options is not None:
        assert native.dims.node_chunk == built.options.node_chunk


# -- the lowering's refusals --------------------------------------------------------


def test_a_prefactor_whose_rows_differ_is_refused():
    problem, request, _ = _kind("line")
    prefactor = np.array(problem.responses.prefactor_constant)
    prefactor[3, 1] *= 1.5
    responses = dataclasses.replace(problem.responses, prefactor_constant=prefactor)
    changed = dataclasses.replace(problem, responses=responses)
    with pytest.raises(
        BackendError, match=r"prefactor_constant's rows differ: 1 of 32"
    ):
        _lowered(changed, request)


def test_an_envelope_grid_is_refused():
    grid = moved_grid(EnvelopeGrid.from_limits(1e-4, 800e-9, (700e-9, 900e-9), 1e-13))
    launch = np.zeros((1, 2, grid.n_omega), complex)
    problem, request = make_envelope_crystal_problem(
        "plane_wave", grid, launch, steps=40, absorber=absorber(grid)
    )
    assert problem.grid_kind == "envelope"
    with pytest.raises(
        BackendError, match=r"an envelope grid \(grid_kind = 'envelope'\)"
    ):
        _lowered(problem, request)


def _observation(request: RunRequest, **changes: object) -> RunRequest:
    return dataclasses.replace(
        request, observation=dataclasses.replace(request.observation, **changes)
    )


REQUESTS: dict[str, tuple[Callable[[RunRequest], RunRequest], str]] = {
    "multistep": (
        lambda request: dataclasses.replace(
            request,
            integration=dataclasses.replace(request.integration, method=Multistep()),
        ),
        r"a multistep march \(Multistep\)",
    ),
    "dense": (
        lambda request: _observation(request, dense=True),
        r"dense output \(observation.dense = True\)",
    ),
    "lattice": (
        lambda request: dataclasses.replace(
            request, lattice=layout_lattice(0.0, LENGTH, spacing=LENGTH / 4)
        ),
        r"a phase-plane lattice",
    ),
    "monitor": (
        lambda request: dataclasses.replace(
            request,
            boundary=dataclasses.replace(
                request.boundary,
                monitor=BoundaryMonitor.build(GRID, None, BoundaryCheck()),
            ),
        ),
        r"a boundary monitor or transverse edge",
    ),
    "statistics": (
        lambda request: _observation(request, stats=StatsSpec(names=("energy",))),
        r"statistics \(names \('energy',\)",
    ),
}


@pytest.mark.parametrize("name", REQUESTS)
def test_a_request_the_route_does_not_run_is_refused(name: str):
    problem, request, _ = _kind("plane_wave")
    change, message = REQUESTS[name]
    with pytest.raises(BackendError, match=message):
        _lowered(problem, change(request))


# -- the native checks' refusals ----------------------------------------------------


def _set(native: Any, path: str, value: object) -> None:
    group, name = path.split(".")
    held = getattr(native, group)
    setattr(held, name, value)
    setattr(native, group, held)


def _array(native: Any, path: str) -> np.ndarray:
    """A copy of the array at `path`, in its declared shape (the getter's is flat)."""
    group, name = path.split(".")
    values = np.array(getattr(getattr(native, group), name))
    n_modes, n_omega = native.dims.n_modes, native.dims.n_omega
    shapes = {
        "crystal.field_map": (n_modes, 3, 2, n_omega),
        "crystal.phi": (n_modes, 2, n_omega),
        "crystal.admitted": (n_modes, n_omega),
        "crystal.d_lab": (3, 6),
    }
    return values.reshape(shapes.get(path, values.shape))


def _with(path: str, change: Callable[[np.ndarray], np.ndarray]):
    """A spoiler that sets the array at `path` to `change` of a copy of it."""

    def spoil(native: Any) -> None:
        _set(native, path, change(_array(native, path)))

    return spoil


def _value(path: str, value: object):
    def spoil(native: Any) -> None:
        _set(native, path, value)

    return spoil


def _at(values: np.ndarray, index: int, value: complex) -> np.ndarray:
    values.reshape(-1)[index] = value
    return values


def _field_map_off_mask(native: Any) -> None:
    """The field map's z component of branch 0 non-zero on a bin off the mask."""
    admitted = _array(native, "crystal.admitted")
    column, bin_ = np.argwhere(~admitted)[-1]
    values = _array(native, "crystal.field_map")
    values[column, 2, 0, bin_] = 1e-300
    _set(native, "crystal.field_map", values)


def _admitted_off_band(native: Any) -> None:
    active = _array(native, "grid.active_mask").astype(bool)
    values = _array(native, "crystal.admitted")
    values[2, int(np.flatnonzero(~active)[0])] = True
    _set(native, "crystal.admitted", values)


def _prefactor_off_band(native: Any) -> None:
    active = _array(native, "grid.active_mask").astype(bool)
    values = _array(native, "crystal.prefactor")
    values[int(np.flatnonzero(~active)[-1])] = 1e-300j
    _set(native, "crystal.prefactor", values)


def _reshaped(path: str, shape: Callable[[Any], tuple[int, ...]]):
    def spoil(native: Any) -> None:
        _set(native, path, _array(native, path).reshape(shape(native)))

    return spoil


def _fine(native: Any) -> None:
    _set(native, "absorber.fine", np.ones(native.dims.n_to))


def _separable(name: str, dtype: type):
    def spoil(native: Any) -> None:
        _set(native, f"spatial.{name}", np.ones(native.dims.n_omega, dtype=dtype))

    return spoil


def _phi_terms(native: Any) -> None:
    n = native.dims.n_omega * native.dims.n_modes * 2
    _set(native, "linear.phi_terms", np.zeros((1, n), dtype=complex))


def _synthesis(native: Any) -> None:
    _set(native, "transform.synthesis_matrix", np.ones((0, 0)))
    _set(native, "transform.synthesis", 1.0)


def _raman(native: Any) -> None:
    """A Raman response the problem's own shapes admit, one term."""
    _set(native, "raman.n_terms", 1)
    _set(native, "raman.undamped", np.zeros((1, 2 * native.dims.n_to)))
    _set(native, "raman.tensor_weights", np.array([[1.0, 0.0]]))
    _set(native, "raman.enabled", True)


def _disabled(native: Any) -> None:
    _set(native, "crystal.enabled", False)


REFUSALS: dict[str, tuple[Callable[[Any], None], str]] = {
    # The allow-list: each feature the native crystal route does not run.
    "envelope family": (
        _value("dims.family", _core.FieldFamily.envelope),
        r"an envelope grid .*\(dims.family = envelope\)",
    ),
    "analytic family": (
        _value("dims.family", _core.FieldFamily.field_analytic),
        r"analytic-signal field family \(dims.family = field_analytic\)",
    ),
    "Kerr group": (_value("kerr.nonlinear", True), r"\(kerr.nonlinear = true\)"),
    "plasma": (_value("plasma.enabled", True), r"a plasma response"),
    "Raman": (_raman, r"a Raman response"),
    "dispersive": (_value("dispersive.enabled", True), r"a dispersive response"),
    "general": (_value("general.enabled", True), r"the general modal route"),
    "flow": (_value("flow.enabled", True), r"a coupled flow"),
    "profile": (_value("profile.enabled", True), r"a transverse index profile"),
    "flux closure": (_value("flux.closure", True), r"the magnetic flux closure"),
    "flux measure": (_value("flux.table", True), r"a non-separable plane measure"),
    "modified noise": (_value("stepper.modified_noise", True), r"modified noise"),
    "weighted controller": (
        _value("stepper.weighted_controller", True),
        r"the weighted error controller",
    ),
    "low-storage march": (
        _value("stepper.low_storage", True),
        r"the low-storage march \(stepper.low_storage = true\)",
    ),
    "node collar": (
        _with("crystal.node_rate", lambda rate: _at(rate, 3, 250.0)),
        r"a node collar \(crystal.node_rate\[3\] = 250\)",
    ),
    "in-stage absorber": (
        _value("absorber.in_stage", True),
        r"an in-stage absorber \(absorber.in_stage = true\)",
    ),
    "split-step absorber": (
        _value("absorber.split_step", True),
        r"a split-step absorber \(absorber.split_step = true\)",
    ),
    "temporal absorber": (_fine, r"a temporal absorber"),
    # The layout: two branches, one transform slot, the transverse grid's columns.
    "one branch": (_value("dims.n_pol_state", 1), r"two branches per column, not 1"),
    "two transform slots": (
        _value("dims.n_pol_transform", 2),
        r"one transform slot, not 2",
    ),
    "no transverse grid": (_value("spatial.n_x", 0), r"n_x = 0, n_y = 1"),
    "columns off the grid": (_value("spatial.n_y", 2), r"n_x = 16, n_y = 2"),
    # The grid without the operator.
    "separable operator": (
        _separable("k_squared", complex),
        r"no separable operator: spatial.k_squared holds 129",
    ),
    "spectral weights": (
        _with("spatial.spectral_weights", lambda _: np.ones(16)),
        r"spatial.spectral_weights holds 16",
    ),
    "evanescent rate": (
        _value("spatial.evanescent_rate", 1.0),
        r"spatial.evanescent_rate = 1",
    ),
    "two phi terms": (_value("linear.n_phi_terms", 2), r"n_phi_terms = 2"),
    "phi term data": (_phi_terms, r"one empty fixed term of each"),
    "z table": (_value("linear.phi_table", True), r"no z table"),
    "modal transform": (_synthesis, r"no modal transform"),
    # Extents, declared shapes and values.
    "short prefactor": (
        _with("crystal.prefactor", lambda values: values[:-1]),
        r"crystal prefactor must have shape \(n_omega,\)",
    ),
    "transposed field map": (
        _reshaped(
            "crystal.field_map",
            lambda native: (native.dims.n_modes, 2, 3, native.dims.n_omega),
        ),
        r"field_map must have shape \(n_modes, 3, 2, n_omega\)",
    ),
    "transposed tensor": (
        _reshaped("crystal.d_lab", lambda _: (6, 3)),
        r"d_lab must have shape \(3, 6\)",
    ),
    "transposed mask": (
        _reshaped(
            "crystal.admitted",
            lambda native: (native.dims.n_omega, native.dims.n_modes),
        ),
        r"admitted must have shape \(n_modes, n_omega\)",
    ),
    "epsilon0": (_value("crystal.epsilon0", 0.0), r"crystal.epsilon0 must be finite"),
    "chi3": (_value("crystal.chi3", np.nan), r"crystal.chi3 must be finite"),
    "field map not finite": (
        _with("crystal.field_map", lambda values: _at(values, 7, np.inf)),
        r"crystal.field_map must be finite",
    ),
    "operator not finite": (
        _with("crystal.phi", lambda values: _at(values, 5, complex(0.0, np.nan))),
        r"crystal.phi must be finite",
    ),
    "prefactor not finite": (
        _with("crystal.prefactor", lambda values: _at(values, 40, complex(np.inf))),
        r"crystal.prefactor must be finite",
    ),
    "tensor not finite": (
        _with("crystal.d_lab", lambda values: _at(values, 17, np.nan)),
        r"crystal.d_lab must be finite",
    ),
    "column weight": (
        _with("crystal.column_weight", lambda values: _at(values, 9, 0.0)),
        r"crystal.column_weight\[9\] must be finite and positive, not 0",
    ),
    "polarisation taper": (
        _with("grid.omega_window", lambda values: _at(values, 60, 0.5)),
        r"polarisation taper .*omega_window\[60\] = 0.5",
    ),
    "prefactor off the band": (_prefactor_off_band, r"prefactor must be zero off"),
    "field map off the mask": (
        _field_map_off_mask,
        r"field_map must be exactly zero off the sample mask",
    ),
    "mask off the band": (_admitted_off_band, r"outside the active band"),
    "data while disabled": (_disabled, r"crystal data were supplied while"),
}


@pytest.mark.parametrize("name", REFUSALS)
def test_each_feature_the_route_does_not_run_is_refused_by_name(name: str):
    problem, request, native = _kind("line")
    # The premise: the line passes every check until the stage's refusal.
    _admitted_by_the_checks(native)
    native = _lowered(problem, request)
    spoil, message = REFUSALS[name]
    spoil(native)
    with pytest.raises(ValueError, match=message):
        _core.Workspace(native)


def test_a_transposed_field_map_or_tensor_is_refused_by_validate():
    """The declared extents, not the size: each swap keeps the size it had."""
    _, _, native = _kind("cartesian")
    n_modes, n_omega = native.dims.n_modes, native.dims.n_omega
    field_map = _array(native, "crystal.field_map").reshape(n_modes, 3, 2, n_omega)
    native.validate()
    _set(native, "crystal.field_map", np.ascontiguousarray(field_map.swapaxes(1, 2)))
    with pytest.raises(ValueError, match=r"field_map must have shape"):
        native.validate()
    _set(native, "crystal.field_map", field_map)
    native.validate()
    d_lab = _array(native, "crystal.d_lab").reshape(3, 6)
    _set(native, "crystal.d_lab", np.ascontiguousarray(d_lab.T))
    with pytest.raises(ValueError, match=r"d_lab must have shape \(3, 6\)"):
        native.validate()
