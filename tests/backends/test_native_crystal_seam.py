# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The crystal route's seam on native: its lowering and its checks (SEP 8 section 6.9).

Below the backend: each crystal problem the parity rows build is lowered (``_lower``)
and its ``Problem.Crystal`` group compared, value for value, with the tables, the
operator and the prefactor it came from; the grid's windows and counts with the
reference pass's own. The native checks admit every row, the spectral-only loss
included, and the workspace is built. Each feature the crystal route does not run is
refused by name, in the lowering or in the native checks, and so is a field map or
tensor with its axes swapped although its size is right.
"""

import contextlib
import dataclasses
import functools
import math
import re
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any, Literal
from unittest import mock

import numpy as np
import pytest

import parity_ladder
from backends import crystal_rows, crystal_statistics_rows
from backends.crystal_cases import (
    BRANCH_AMPLITUDES,
    FRAME,
    GRID,
    LENGTH,
    _gaussian_launch,  # pyright: ignore[reportPrivateUsage]
    crystal_case,
    make_crystal_problem,
    make_envelope_crystal_problem,
)
from parity_ladder import Built, Row
from sessions.runs import load_native, native_trial, pin_plans, run
from solprop import fourier
from solprop.backends.node_chunk import plan_node_chunk
from solprop.backends.numpy_ref.crystal_pass import CrystalPass
from solprop.backends.records import run_records
from solprop.backends.session import Start
from solprop.boundaries import absorber
from solprop.constants import EPS0, C
from solprop.driver import SimulationSettings
from solprop.driver.routes import crystal as crystal_routes
from solprop.exceptions import BackendError
from solprop.grid import EnvelopeGrid, LineGrid
from solprop.monitor import BoundaryCheck, BoundaryMonitor
from solprop.spatial_absorber import SpatialAbsorber
from solprop.stats import StatsSpec
from solprop.stats.catalogue import CRYSTAL_STATISTICS
from solprop.stepper import PIController
from solprop.stepper.lattice import layout_lattice
from solprop.stepper.low_storage import LowStorageRungeKutta
from solprop.stepper.multistep import Multistep
from solprop.stepper.schedule import FixedSchedule
from solprop.translate.crystal_assembly import assemble_crystal
from solprop.translate.crystal_envelope import moved_grid
from solprop.translate.problem import PropagationProblem
from solprop.translate.routes import CrystalRoute
from solprop.translate.run_request import RunRequest
from solprop.translate.stage import terms

solprop_native = pytest.importorskip("solprop_native")

from solprop_native import (  # noqa: E402 - after the importorskip  # pyright: ignore[reportMissingImports]
    NativeBackend,
    _core,  # pyright: ignore[reportMissingImports, reportMissingModuleSource]
    backend,
)
from solprop_native import (  # noqa: E402  # pyright: ignore[reportMissingImports]
    _lowering as lowering,  # pyright: ignore[reportMissingImports]
)
from solprop_native import (  # noqa: E402  # pyright: ignore[reportMissingImports]
    _statistics as statistics,  # pyright: ignore[reportMissingImports]
)
from solprop_native import (  # noqa: E402  # pyright: ignore[reportMissingImports]
    session as native_session,
)
from solprop_native._device import (  # noqa: E402  # pyright: ignore[reportMissingImports]
    native_node_chunk,
)
from solprop_native._lowering import (  # noqa: E402  # pyright: ignore[reportMissingImports]
    _lower,  # pyright: ignore[reportPrivateUsage]
    _LowerPlan,  # pyright: ignore[reportPrivateUsage]
)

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


ROWS = [_param(row) for row in crystal_rows.base_rows()]
"""Every crystal parity row without an absorber: each kind, both oversamplings, the
loss row."""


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
    """Assert that every native check admits `native`: the workspace is built.

    The workspace takes the problem it is built from: `native` is spent after.
    """
    native.validate()
    _core.Workspace(native).close()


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
    (row,) = [one for one in crystal_rows.base_rows() if crystal_rows.case_of(one).loss]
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
    # The row's own chunk, which leaves a remainder off the plane wave; the plane
    # wave's one node is one chunk.
    if built.options is not None:
        assert native.dims.node_chunk == built.options.node_chunk
    else:
        assert native.dims.n_nodes == native.dims.node_chunk == 1


# -- the lowering's refusals --------------------------------------------------------


def _with_prefactor(problem: PropagationProblem, prefactor: np.ndarray):
    responses = dataclasses.replace(problem.responses, prefactor_constant=prefactor)
    return dataclasses.replace(problem, responses=responses)


def test_a_zero_of_either_sign_is_one_prefactor_value():
    """Row 0's zeros are lowered; another row's negative zeros do not differ."""
    problem, request, _ = _kind("line")
    prefactor = np.array(problem.responses.prefactor_constant)
    zeros = prefactor[0, 0] == 0.0
    assert np.any(zeros)
    assert not np.any(np.signbit(prefactor[0, 0].real[zeros]))
    prefactor[5, 1, zeros] = complex(-0.0, -0.0)
    native = _lowered(_with_prefactor(problem, prefactor), request)
    lowered = np.asarray(native.crystal.prefactor)
    assert np.array_equal(lowered, prefactor[0, 0])
    assert not np.any(np.signbit(lowered.real[zeros]))


def test_a_prefactor_that_is_not_finite_is_refused():
    problem, request, _ = _kind("line")
    prefactor = np.array(problem.responses.prefactor_constant)
    prefactor[:, :, 40] = complex(np.nan, 0.0)
    with pytest.raises(
        BackendError, match=r"prefactor_constant holds 32 non-finite values"
    ):
        _lowered(_with_prefactor(problem, prefactor), request)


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
        r"this boundary monitor: .* with the tables' column weights",
    ),
    "statistics": (
        lambda request: _observation(request, stats=StatsSpec(names=("fwhm_t",))),
        r"statistics \('fwhm_t',\)",
    ),
}


@pytest.mark.parametrize("name", REQUESTS)
def test_a_request_the_route_does_not_run_is_refused(name: str):
    problem, request, _ = _kind("plane_wave")
    change, message = REQUESTS[name]
    with pytest.raises(BackendError, match=message):
        _lowered(problem, change(request))


# -- the native checks' refusals ----------------------------------------------------


def g(value: float) -> str:
    """`value` as the native checks print it (C's ``%.17g``)."""
    return f"{value:.17g}"


def gc(value: complex) -> str:
    return f"({g(value.real)}, {g(value.imag)})"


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


Spoil = Callable[[Any], str]
"""A change to a lowered line, returning the exact text its refusal must hold."""


def _value(path: str, value: object, shown: str) -> Spoil:
    """Set the scalar at `path`; the refusal names `path` and `shown`."""

    def spoil(native: Any) -> str:
        _set(native, path, value)
        return f"{path} = {shown}"

    return spoil


def _flag(path: str) -> Spoil:
    return _value(path, True, "true")


def _filled(path: str, size: int, dtype: type) -> Spoil:
    """Fill the empty array at `path`; the refusal names it and its size."""

    def spoil(native: Any) -> str:
        _set(native, path, np.ones(size, dtype=dtype))
        return f"{path} size = {size}"

    return spoil


def _separable(name: str, dtype: type) -> Spoil:
    def spoil(native: Any) -> str:
        _set(native, f"spatial.{name}", np.ones(3, dtype=dtype))
        return f"no separable operator: spatial.{name} holds 3"

    return spoil


def _at(path: str, index: int, value: complex) -> Spoil:
    """Write `value` at flat `index` of the array at `path`."""

    def spoil(native: Any) -> str:
        values = _array(native, path)
        values.reshape(-1)[index] = value
        _set(native, path, values)
        shown = gc(value) if np.iscomplexobj(values) else g(value.real)
        return f"{path}[{index}] = {shown}"

    return spoil


def _field_map_off_mask(row: int) -> Spoil:
    """One of the six component-branch rows non-zero on a bin off the mask."""

    def spoil(native: Any) -> str:
        admitted = _array(native, "crystal.admitted")
        column, bin_ = (int(one) for one in np.argwhere(~admitted)[-1])
        values = _array(native, "crystal.field_map")
        values[column, row // 2, row % 2, bin_] = 1e-300
        _set(native, "crystal.field_map", values)
        return (
            f"crystal.field_map[{column}, {row // 2}, {row % 2}, {bin_}] = {g(1e-300)}"
        )

    return spoil


def _admitted_off_band(native: Any) -> str:
    active = _array(native, "grid.active_mask").astype(bool)
    bin_ = int(np.flatnonzero(~active)[0])
    values = _array(native, "crystal.admitted")
    values[2, bin_] = True
    _set(native, "crystal.admitted", values)
    return f"crystal.admitted[2, {bin_}] = true"


def _prefactor_off_band(native: Any) -> str:
    active = _array(native, "grid.active_mask").astype(bool)
    bin_ = int(np.flatnonzero(~active)[-1])
    values = _array(native, "crystal.prefactor")
    values[bin_] = 1e-300j
    _set(native, "crystal.prefactor", values)
    return f"crystal.prefactor[{bin_}] = {gc(1e-300j)}"


def _short(path: str) -> Spoil:
    """Drop the last sample of a grid array, which `validate` does not hold."""

    def spoil(native: Any) -> str:
        values = _array(native, path)
        _set(native, path, np.ascontiguousarray(values[:-1]))
        return f"{path} holds {values.size - 1} values, not {values.size}"

    return spoil


def _raman(native: Any) -> str:
    """A Raman response the problem's own shapes admit, one term."""
    _set(native, "raman.n_terms", 1)
    _set(native, "raman.undamped", np.zeros((1, 2 * native.dims.n_to)))
    _set(native, "raman.tensor_weights", np.array([[1.0, 0.0]]))
    _set(native, "raman.enabled", True)
    return "raman.enabled = true"


def _envelope_plasma(native: Any) -> str:
    """An envelope plasma column the problem's own shapes admit (no channels)."""
    n_omega = native.dims.n_omega
    _set(native, "plasma.envelope_drude_factor", np.zeros(n_omega))
    _set(native, "plasma.envelope_loss_factor", np.zeros(n_omega, dtype=complex))
    _set(native, "plasma.envelope", True)
    return "plasma.envelope = true"


def _nodes(native: Any) -> str:
    _set(native, "dims.n_nodes", 8)
    _set(native, "dims.node_chunk", 8)
    _set(native, "crystal.node_rate", np.zeros(8))
    return "dims.n_nodes = 8, not n_modes = 16"


def _terms(path: str) -> Spoil:
    def spoil(native: Any) -> str:
        n = native.dims.n_omega * native.dims.n_modes * 2
        _set(native, path, np.zeros((1, n), dtype=complex))
        return f"{path} holds {n} values"

    return spoil


def _matrix(path: str, shape: tuple[int, ...]) -> Spoil:
    def spoil(native: Any) -> str:
        _set(native, path, np.ones(shape))
        return f"no modal transform: {path} holds {int(np.prod(shape))} values"

    return spoil


def _carrier(native: Any) -> str:
    values = _array(native, "grid.carrier")
    values[5] = 1j
    _set(native, "grid.carrier", values)
    return f"(grid.carrier[5] = {gc(1j)})"


FEATURES: dict[str, Spoil] = {
    # The allow-list: each feature the native crystal route does not run, by field.
    "envelope family": _value("dims.family", _core.FieldFamily.envelope, "envelope"),
    "analytic family": _value(
        "dims.family", _core.FieldFamily.field_analytic, "field_analytic"
    ),
    "kerr.nonlinear": _flag("kerr.nonlinear"),
    "kerr.take_real": _flag("kerr.take_real"),
    "kerr.coefficient": _value("kerr.coefficient", 0.5, "0.5"),
    "kerr.self_factor": _value("kerr.self_factor", 0.25, "0.25"),
    "kerr.conjugate_factor": _value("kerr.conjugate_factor", -1.0, "-1"),
    "kerr.harmonic_factor": _value("kerr.harmonic_factor", 2.0, "2"),
    "plasma.enabled": _flag("plasma.enabled"),
    "plasma.envelope": _envelope_plasma,
    "plasma.stash": _flag("plasma.stash"),
    "plasma.band": _flag("plasma.band"),
    "raman.enabled": _raman,
    "raman.thg": _flag("raman.thg"),
    "raman.tensor_capable": _flag("raman.tensor_capable"),
    "dispersive.enabled": _flag("dispersive.enabled"),
    "general.enabled": _flag("general.enabled"),
    "flow.enabled": _flag("flow.enabled"),
    "profile.enabled": _flag("profile.enabled"),
    "profile.remainder_in_stage": _flag("profile.remainder_in_stage"),
    "flux.closure": _flag("flux.closure"),
    "flux.table": _flag("flux.table"),
    "flux.k_squared": _filled("flux.k_squared", 129, complex),
    "flux.k_squared_low": _filled("flux.k_squared_low", 129, complex),
    "flux.kperp_sq": _filled("flux.kperp_sq", 16, float),
    "flux.kperp_sq_low": _filled("flux.kperp_sq_low", 16, float),
    "stepper.modified_noise": _flag("stepper.modified_noise"),
    "stepper.low_storage_flows": _value("stepper.low_storage_flows", 2, "2"),
    # The absorber group's fields, one at a time on a line without absorbers: each
    # meets the group's consistency checks before the stage's own refusal.
    "node collar": lambda native: (
        _at("crystal.node_rate", 3, 250.0)(native)
        and "a non-zero crystal.node_rate needs absorber.in_stage: "
        "crystal.node_rate[3] = 250, absorber.in_stage = false"
    ),
    "absorber.in_stage": lambda native: (
        _flag("absorber.in_stage")(native)
        and "absorber.in_stage without crystal.temporal_in_stage needs a non-zero "
        "crystal.node_rate: every entry is zero"
    ),
    "absorber.split_step": lambda native: (
        _flag("absorber.split_step")(native)
        and "absorber.split_step needs an absorber.coarse of n_t = 256 entries: "
        "absorber.coarse holds 0 values"
    ),
    "absorber.fine": lambda native: (
        _filled("absorber.fine", 512, float)(native)
        and "a non-empty absorber.fine needs n_to = 512 entries and absorber.in_stage: "
        "absorber.fine holds 512 values, absorber.in_stage = false"
    ),
    "absorber.coarse": lambda native: (
        _filled("absorber.coarse", 256, float)(native)
        and "a non-empty absorber.coarse needs n_t = 256 entries and "
        "crystal.temporal_in_stage or absorber.split_step: absorber.coarse holds 256 "
        "values, crystal.temporal_in_stage = false, absorber.split_step = false"
    ),
    "grid.power_weight": _filled("grid.power_weight", 129, float),
    "grid.time_window_derivative": _filled("grid.time_window_derivative", 512, float),
    "grid.carrier": _carrier,
}

LAYOUT: dict[str, Spoil] = {
    # Two branches, one transform slot, the transverse grid's columns and nodes.
    "dims.n_pol_state": _value("dims.n_pol_state", 1, "1"),
    "dims.n_pol_transform": _value("dims.n_pol_transform", 2, "2"),
    "spatial.n_x": _value("spatial.n_x", 0, "0"),
    "spatial.n_y": _value("spatial.n_y", 0, "0"),
    "spatial.n_p": _value("spatial.n_p", 1, "1"),
    "dims.n_modes": lambda native: (
        _value("spatial.n_y", 2, "2")(native) and "dims.n_modes = 16, not n_x n_y = 32"
    ),
    "dims.n_nodes": _nodes,
    # The grid without the operator: each separable or planar field.
    **{
        f"spatial.{name}": _separable(name, dtype)
        for name, dtype in (
            ("k_squared", complex),
            ("k_squared_low", complex),
            ("numerator", complex),
            ("clamped", complex),
            ("kperp_sq", float),
            ("kperp_sq_low", float),
            ("frame", float),
            ("spectral_rate", float),
            ("user_rate", float),
            ("absorber_rate", float),
            ("kperp_rate", float),
            ("aperture_edge", float),
            ("k_x", float),
            ("k_y", float),
            ("kappa_sq", complex),
            ("absorber_matrix", float),
            ("spectral_weights", float),
            ("on_axis", complex),
        )
    },
    "spatial.far_field_slots": lambda native: (
        _value("spatial.far_field_slots", 2, "2")(native)
        and "spatial.far_field_slots holds 2"
    ),
    "spatial.far_field_exact": lambda native: (
        _value("spatial.far_field_exact", 3, "3")(native)
        and "spatial.far_field_exact holds 3"
    ),
    "spatial.evanescent_rate": _value("spatial.evanescent_rate", 1.0, "1"),
    "spatial.far_field_launch": _flag("spatial.far_field_launch"),
    # One empty fixed term of each kind, no z table, no modal transform.
    "linear.n_phi_terms": _value("linear.n_phi_terms", 2, "2"),
    "linear.n_prefactor_terms": _value("linear.n_prefactor_terms", 2, "2"),
    "linear.phi_table": _flag("linear.phi_table"),
    "linear.prefactor_table": _flag("linear.prefactor_table"),
    "linear.phi_terms": _terms("linear.phi_terms"),
    "linear.prefactor_terms": _terms("linear.prefactor_terms"),
    "transform.synthesis_matrix": _matrix("transform.synthesis_matrix", (2, 2)),
    "transform.projection_matrix": _matrix("transform.projection_matrix", (2, 3)),
    "transform.projection_coarse_matrix": _matrix(
        "transform.projection_coarse_matrix", (5,)
    ),
    "transform.synthesis": _value("transform.synthesis", 1.0, "1"),
    "transform.projection": _value("transform.projection", 0.5, "0.5"),
}

VALUES: dict[str, Spoil] = {
    # Extents of the grid arrays (the crystal arrays' are validate's, below, and the
    # GoogleTest suite's for a problem built in C++).
    "grid.active_mask": _short("grid.active_mask"),
    "grid.omega_window": _short("grid.omega_window"),
    "grid.time_window": _short("grid.time_window"),
    # Values.
    "crystal.epsilon0 zero": _value("crystal.epsilon0", 0.0, "0"),
    "crystal.epsilon0 inf": _value("crystal.epsilon0", np.inf, "inf"),
    "crystal.chi3": _value("crystal.chi3", np.nan, "nan"),
    "crystal.field_map finite": _at("crystal.field_map", 7, np.inf),
    "crystal.phi finite": _at("crystal.phi", 5, complex(0.0, np.nan)),
    "crystal.prefactor finite": _at("crystal.prefactor", 40, complex(np.inf, 0.0)),
    "crystal.d_lab finite": _at("crystal.d_lab", 17, np.nan),
    "grid.time_window finite": _at("grid.time_window", 3, np.nan),
    "crystal.column_weight zero": _at("crystal.column_weight", 9, 0.0),
    "crystal.column_weight inf": _at("crystal.column_weight", 9, np.inf),
    "grid.omega_window taper": _at("grid.omega_window", 60, 0.5),
    "crystal.prefactor off the band": _prefactor_off_band,
    **{
        f"crystal.field_map off the mask, row {row}": _field_map_off_mask(row)
        for row in range(6)
    },
    "crystal.admitted off the band": _admitted_off_band,
}

REFUSALS = FEATURES | LAYOUT | VALUES


@pytest.mark.parametrize("name", REFUSALS)
def test_each_refusal_names_the_field_that_fired(name: str):
    problem, request, native = _kind("line")
    # The premise: the line passes every check until the stage's refusal.
    _admitted_by_the_checks(native)
    native = _lowered(problem, request)
    expected = REFUSALS[name](native)
    with pytest.raises(ValueError, match=re.escape(expected)):
        _core.Workspace(native)


DISABLED: dict[str, tuple[object, str]] = {
    "epsilon0": (EPS0, f"crystal.epsilon0 = {g(EPS0)}"),
    "chi3": (1e-22, f"crystal.chi3 = {g(1e-22)}"),
    "field_map": (np.zeros((1, 3, 2, 4)), "crystal.field_map holds 24 values"),
    "phi": (np.zeros((1, 2, 4), dtype=complex), "crystal.phi holds 8 values"),
    "prefactor": (np.zeros(4, dtype=complex), "crystal.prefactor holds 4 values"),
    "admitted": (np.zeros((1, 4), dtype=bool), "crystal.admitted holds 4 values"),
    "d_lab": (np.zeros((3, 6)), "crystal.d_lab holds 18 values"),
    "column_weight": (np.ones(2), "crystal.column_weight holds 2 values"),
    "node_rate": (np.zeros(3), "crystal.node_rate holds 3 values"),
    "temporal_in_stage": (True, "disabled: crystal.temporal_in_stage = true"),
    "q": (np.zeros((1, 2)), "crystal.q holds 2 values"),
    "product_box": (np.ones(1, dtype=bool), "crystal.product_box holds 1 values"),
    "spectral_rate": (np.zeros(4), "crystal.spectral_rate holds 4 values"),
    "transverse_rate": (np.zeros(2), "crystal.transverse_rate holds 2 values"),
    "evanescent_rate": (200.0, "crystal.evanescent_rate = 200"),
    "beta1": (5e-9, f"crystal.beta1 = {g(5e-9)}"),
    "on_axis": (np.ones(2, dtype=complex), "crystal.on_axis holds 2 values"),
    "inverse_mu0": (EPS0 * C**2, f"crystal.inverse_mu0 = {g(EPS0 * C**2)}"),
    "impedance": (1.0 / (EPS0 * C), f"crystal.impedance = {g(1.0 / (EPS0 * C))}"),
}


@pytest.mark.parametrize("name", DISABLED)
def test_each_field_of_a_disabled_group_is_refused_by_name(name: str):
    """Another route's problem with one crystal field supplied."""
    problem, request, _ = _kind("line")
    native = _lowered(problem, request)
    native.crystal = _core.Problem.Crystal()
    value, expected = DISABLED[name]
    _set(native, f"crystal.{name}", value)
    with pytest.raises(ValueError, match=re.escape(expected)):
        _core.Workspace(native)


# -- the absorbers, lowered -----------------------------------------------------------


def _assembled_with(
    kind: str,
    space: object = None,
    *,
    steps: int = 8,
    schedule: FixedSchedule | Literal["uniform"] | None = "uniform",
    **changes,
):
    """:func:`make_crystal_problem`'s assembly of `kind`, on `space` when given.

    First steps of ``LENGTH / steps``, on that uniform schedule by default; a
    `schedule` of ``None`` marches adaptively from them.
    """
    case = crystal_case(kind)  # pyright: ignore[reportArgumentType]
    if space is not None:
        case = dataclasses.replace(case, space=space)
    launch = _gaussian_launch(case, GRID, BRANCH_AMPLITUDES, (0.0, 0.0))  # pyright: ignore[reportPrivateUsage]
    return assemble_crystal(
        GRID,
        case.space,
        case.medium,
        case.orientation,
        launch,
        frame=FRAME,
        thresholds=case.thresholds,
        controller=PIController(rtol=1e-8, atol=1e-14),
        save_planes=[LENGTH],
        dz_max=LENGTH,
        dz_init=LENGTH / steps,
        schedule=FixedSchedule.uniform(0.0, LENGTH, LENGTH / steps)
        if schedule == "uniform"
        else schedule,
        **changes,
    )


def _runs(problem: PropagationProblem, request: RunRequest) -> None:
    """Assert native takes one finite trial of `problem` from its launch."""
    native = NativeBackend(problem, request)
    try:
        load_native(native, parity_ladder.masked_launch(problem))
        partials = native_trial(native, 0.0, LENGTH / 40)
    finally:
        native.close()
    assert np.all(np.isfinite(partials)) and np.any(partials != 0.0)


def test_an_in_stage_temporal_absorber_is_built_and_runs_as_lowered():
    """The temporal collar under the nonlinear scheme, on steps it is stable on."""
    problem, request = _assembled_with("plane_wave", steps=40, absorber=absorber(GRID))
    assert problem.responses.absorber_scheme == "nonlinear"
    native = _lowered(problem, request)
    assert native.absorber.in_stage
    assert native.crystal.temporal_in_stage
    assert native.absorber.fine.size == problem.grids.n_to
    _admitted_by_the_checks(native)
    _runs(problem, request)


def test_a_split_step_absorber_is_built_and_runs_as_lowered():
    """The temporal absorber under the split scheme: its coarse rate, no in-stage
    term, admitted by every check, and one finite trial."""
    problem, request = _assembled_with(
        "plane_wave", absorber=absorber(GRID), absorber_scheme="split_step"
    )
    native = _lowered(problem, request)
    assert native.absorber.split_step
    assert not native.absorber.in_stage
    assert not native.crystal.temporal_in_stage
    assert native.absorber.coarse.size == problem.grids.n_t
    _admitted_by_the_checks(native)
    _runs(problem, request)


def test_a_node_collar_is_built_and_runs_as_lowered():
    """A line with room for a real-space collar: its rate crosses as the node rate."""
    space = LineGrid(300e-6, 32, collar_fraction=1.5)
    problem, request = _assembled_with(
        "line", space, steps=40, spatial_absorber=SpatialAbsorber()
    )
    geometry = problem.transform.geometry
    assert geometry is not None
    rate = np.asarray(geometry.absorber_rate)
    assert np.any(rate > 0.0)
    native = _lowered(problem, request)
    assert np.array_equal(native.crystal.node_rate, rate)
    assert native.absorber.in_stage and not native.crystal.temporal_in_stage
    _admitted_by_the_checks(native)
    _runs(problem, request)


# -- the absorber group's own checks ---------------------------------------------------


@functools.cache
def _absorbing(config: str) -> tuple[PropagationProblem, RunRequest]:
    """One absorber configuration, assembled once on 40 steps (the in-stage temporal
    collar's stability check refuses 8): read-only throughout."""
    collar = LineGrid(300e-6, 32, collar_fraction=1.5)
    temporal = {"absorber": absorber(GRID)}
    split = temporal | {"absorber_scheme": "split_step"}
    on_line = {"spatial_absorber": SpatialAbsorber()}
    kind, space, changes = {
        "temporal in-stage": ("plane_wave", None, temporal),
        "temporal split": ("plane_wave", None, split),
        "collar": ("line", collar, on_line),
        "collar + temporal in-stage": ("line", collar, on_line | temporal),
        "collar + temporal split": ("line", collar, on_line | split),
        "no temporal rate": (
            "plane_wave",
            None,
            {"absorber": absorber(GRID, temporal=False)},
        ),
    }[config]
    return _assembled_with(kind, space, steps=40, **changes)


@pytest.mark.parametrize(
    ("config", "in_stage"),
    [
        ("temporal in-stage", True),
        ("temporal split", False),
        ("collar", False),
        ("collar + temporal in-stage", True),
        ("collar + temporal split", False),
        ("no temporal rate", False),
    ],
)
def test_the_lowering_marks_an_in_stage_temporal_absorber(config: str, in_stage: bool):
    """Set for a temporal absorber under the nonlinear scheme only, and admitted by the
    group's checks; an all-zero temporal rate compiles to no absorber, and no rate."""
    problem, request = _absorbing(config)
    native = _lowered(problem, request)
    assert native.crystal.temporal_in_stage is in_stage
    if config == "no temporal rate":
        assert problem.responses.temporal_absorber_fine is None
        assert native.absorber.fine.size == 0
        _admitted_by_the_checks(native)


def test_a_collar_beside_a_temporal_absorber_is_consistent():
    """Both combined configurations pass every check of the group and are built:
    the collar in-stage beside the temporal absorber in-stage or split."""
    _admitted_by_the_checks(_lowered(*_absorbing("collar + temporal in-stage")))
    _admitted_by_the_checks(_lowered(*_absorbing("collar + temporal split")))


def _written(native: Any, path: str, index: int, value: float) -> None:
    values = _array(native, path)
    values[index] = value
    _set(native, path, values)


@pytest.mark.parametrize(
    ("value", "shown"), [(-1.0, "-1"), (np.inf, "inf"), (np.nan, "nan")]
)
def test_a_node_rate_that_is_negative_or_not_finite_is_refused_by_name(
    value: float, shown: str
):
    native = _lowered(*_absorbing("collar"))
    _written(native, "crystal.node_rate", 3, value)
    expected = (
        "crystal.node_rate must be finite and not negative: "
        f"crystal.node_rate[3] = {shown}"
    )
    with pytest.raises(ValueError, match=re.escape(expected)):
        _core.Workspace(native)


@pytest.mark.parametrize(
    ("config", "path"),
    [("temporal in-stage", "absorber.fine"), ("temporal split", "absorber.coarse")],
)
@pytest.mark.parametrize(
    ("value", "shown"), [(-1.0, "-1"), (np.inf, "inf"), (np.nan, "nan")]
)
def test_an_absorber_rate_that_is_negative_or_not_finite_is_refused_by_name(
    config: str, path: str, value: float, shown: str
):
    native = _lowered(*_absorbing(config))
    _written(native, path, 5, value)
    expected = f"{path} must be finite and not negative: {path}[5] = {shown}"
    with pytest.raises(ValueError, match=re.escape(expected)):
        _core.Workspace(native)


def test_a_node_collar_on_the_plane_wave_is_refused_by_name():
    """The plane wave's one node has no transverse extent for a collar to act on."""
    _, _, native = _kind("plane_wave")
    _set(native, "crystal.node_rate", np.array([250.0]))
    expected = "the plane wave has no node collar: crystal.node_rate[0] = 250"
    with pytest.raises(ValueError, match=re.escape(expected)):
        _core.Workspace(native)


def _first_collar_node(native: Any) -> str:
    rate = _array(native, "crystal.node_rate")
    first = int(np.flatnonzero(rate)[0])
    return f"crystal.node_rate[{first}] = {g(rate[first])}"


def _zero_node_rate(native: Any) -> str:
    _set(native, "crystal.node_rate", np.zeros(native.dims.n_nodes))
    return (
        "absorber.in_stage without crystal.temporal_in_stage needs a non-zero "
        "crystal.node_rate: every entry is zero"
    )


def _no_in_stage_collar(native: Any) -> str:
    _set(native, "absorber.in_stage", False)
    return (
        "a non-zero crystal.node_rate needs absorber.in_stage: "
        f"{_first_collar_node(native)}, absorber.in_stage = false"
    )


INCONSISTENT: dict[str, tuple[str, Spoil]] = {
    # Each on a lowered assembled problem, one value changed. The letters label the
    # cases; the checks run in the order b, a, d, f, h, g, c, e.
    "a: in-stage temporal rate without the in-stage flag": (
        "temporal in-stage",
        lambda native: (
            _set(native, "absorber.in_stage", False)
            or "crystal.temporal_in_stage needs absorber.in_stage and an absorber.fine "
            "of n_to = 512 entries: absorber.in_stage = false, absorber.fine holds 512 "
            "values"
        ),
    ),
    "a: in-stage temporal rate one sample short": (
        "temporal in-stage",
        lambda native: (
            _short("absorber.fine")(native)
            and "crystal.temporal_in_stage needs absorber.in_stage and an "
            "absorber.fine of n_to = 512 entries: absorber.in_stage = true, "
            "absorber.fine holds 511 values"
        ),
    ),
    "b: in-stage temporal rate beside a split": (
        "temporal in-stage",
        lambda native: (
            _set(native, "absorber.split_step", True)
            or "crystal.temporal_in_stage needs absorber.split_step to be false: the "
            "temporal absorber acts inside each stage or as a split step, not both"
        ),
    ),
    "c: a temporal rate in the collar's zeros": (
        "collar",
        lambda native: (
            _written(native, "absorber.fine", 5, 1.0)
            or "a non-zero absorber.fine needs crystal.temporal_in_stage: "
            "absorber.fine[5] = 1"
        ),
    ),
    "d: a split one sample short": (
        "temporal split",
        lambda native: (
            _short("absorber.coarse")(native)
            and "absorber.split_step needs an absorber.coarse of n_t = 256 entries: "
            "absorber.coarse holds 255 values"
        ),
    ),
    "e: an in-stage flag with no rate": ("collar", _zero_node_rate),
    "f: a collar without the in-stage flag": ("collar", _no_in_stage_collar),
    "g: a split rate with no split": (
        "collar",
        lambda native: (
            _set(native, "absorber.coarse", np.ones(native.dims.n_t))
            or "a non-empty absorber.coarse needs n_t = 256 entries and "
            "crystal.temporal_in_stage or absorber.split_step: absorber.coarse holds "
            "256 values, crystal.temporal_in_stage = false, absorber.split_step = false"
        ),
    ),
    "h: an in-stage rate beside the split alone": (
        "temporal split",
        lambda native: (
            _set(native, "absorber.fine", np.zeros(native.dims.n_to))
            or "a non-empty absorber.fine needs n_to = 512 entries and "
            "absorber.in_stage: absorber.fine holds 512 values, absorber.in_stage = "
            "false"
        ),
    ),
}


@pytest.mark.parametrize("name", INCONSISTENT)
def test_an_inconsistent_absorber_group_is_refused_by_name(name: str):
    config, spoil = INCONSISTENT[name]
    native = _lowered(*_absorbing(config))
    expected = spoil(native)
    with pytest.raises(ValueError, match=re.escape(expected)):
        _core.Workspace(native)


def test_a_growing_operator_off_the_mask_is_refused_by_name():
    """Off the mask the stage input and the whole step's propagator multiply by
    exp(+delta D), delta = z1 - z0 > 0, which overflows for Re D > 0 and meets the
    state's zero there (exp(-delta D) acts on M only): one in-band sample off M is
    enough."""
    problem, _, native = _kind("line", off_mask=True)
    off = ~_tables(problem).admitted
    in_band = off & problem.grids.active_mask
    phi = _array(native, "crystal.phi")
    # The premise: the assembled operator does not grow at any sample off M, and M
    # leaves enough of the band that the middle in-band sample off it is no band edge.
    assert np.all(np.real(phi)[np.broadcast_to(off[:, None, :], phi.shape)] <= 0.0)
    samples = np.argwhere(in_band)
    assert len(samples) >= 250
    column, bin_ = (int(one) for one in samples[len(samples) // 2])
    value = complex(1.0, float(np.imag(phi[column, 1, bin_])))
    phi[column, 1, bin_] = value
    _set(native, "crystal.phi", phi)
    expected = (
        "crystal.phi must have a real part that is not positive off the sample mask: "
        f"crystal.phi[{column}, 1, {bin_}] = {gc(value)}"
    )
    with pytest.raises(ValueError, match=re.escape(expected)):
        _core.Workspace(native)


def test_the_phase_sum_diagnostic_is_refused_on_the_grid_by_name():
    """The stage kernels' Phi-term sum, a testing entry point: a crystal's operator
    is its own dense ``crystal.phi``, which no Phi term holds."""
    _, _, native = _kind("line")
    workspace = _core.Workspace(native)
    try:
        with pytest.raises(RuntimeError, match=r"on the crystal route, crystal\.phi"):
            _core._testing.phase_sum_to_host(workspace, np.ones(1))  # pyright: ignore[reportPrivateUsage]
    finally:
        workspace.close()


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


# -- the statistics' tables and plan ---------------------------------------------------


def _plain(request: RunRequest) -> RunRequest:
    """`request` without statistics or a monitor."""
    request = _observation(request, stats=StatsSpec())
    return dataclasses.replace(
        request, boundary=dataclasses.replace(request.boundary, monitor=None)
    )


def _statistics_row(name: str) -> Row:
    (row,) = [
        one for one in crystal_statistics_rows.statistics_rows() if one.id == name
    ]
    return row


def _bits(values: object) -> np.ndarray:
    """`values` as float64 bit patterns, so that a zero's sign counts."""
    return np.ascontiguousarray(values, dtype=np.float64).view(np.uint64)


TABLE_SOURCES = (
    *(pytest.param(kind, id=kind) for kind in ("plane_wave", "line", "cartesian")),
    pytest.param("crystal line chi2 n_to/n_t 2", id="tilted line"),
    pytest.param("crystal line Re D statistics", id="spectral rate"),
    pytest.param("crystal line collar statistics", id="transverse rate"),
    pytest.param(
        "crystal cartesian 9x12 statistics", id="tilted plane", marks=pytest.mark.medium
    ),
)
"""The three kinds' default problems; a tilted line; the line whose spectral rate and
the line whose transverse rate are non-zero; a tilted Cartesian plane."""


def _table_source(source: str) -> tuple[PropagationProblem, Any]:
    if source in {"plane_wave", "line", "cartesian"}:
        problem, _, native = _kind(source)
        return problem, native
    rows = {row.id: row for row in crystal_rows.base_rows()}
    row = rows[source] if source in rows else _statistics_row(source)
    built = row.build()
    return built.problem, _lowered(built.problem, _plain(built.run_request), built)


@pytest.mark.parametrize("source", TABLE_SOURCES)
def test_the_lowering_carries_the_statistics_tables(source: str):
    """Each of the five tables is the tables' field, bit for bit: ``q`` as stored,
    ``(n_modes, 2)`` with x fastest, copied and never recomputed (``0.0 - k`` leaves
    no negative zero; a negation would), the box, the two power rates and the cap's
    field rate."""
    problem, native = _table_source(source)
    tables = _tables(problem)
    crystal = native.crystal
    n_modes = problem.shape[0]
    assert np.array_equal(_bits(crystal.q), _bits(tables.q.reshape(-1)))
    assert np.array_equal(crystal.product_box, tables.product_box)
    assert crystal.product_box.dtype == np.bool_
    assert np.array_equal(_bits(crystal.spectral_rate), _bits(tables.spectral_rate))
    assert np.array_equal(_bits(crystal.transverse_rate), _bits(tables.transverse_rate))
    assert _bits([crystal.evanescent_rate]) == _bits([tables.evanescent_rate])
    q = np.asarray(crystal.q).reshape(n_modes, 2)
    assert not np.any(np.signbit(q) & (q == 0.0))
    # Premises: what each source shows.
    if source == "plane_wave":
        assert q.shape == (1, 2)
        assert np.array_equal(_bits(q), _bits(np.zeros((1, 2))))
    else:
        assert np.any(q[:, 0] > 0.0)
        assert np.any(q[:, 0] < 0.0)
        assert not np.all(crystal.product_box)
    if source == "crystal cartesian 9x12 statistics":
        assert np.any(q[:, 1] > 0.0)
        assert np.any(q[:, 1] < 0.0)
    if source == "crystal line Re D statistics":
        assert np.any(crystal.spectral_rate > 0.0)
    if source == "crystal line collar statistics":
        assert np.any(crystal.transverse_rate > 0.0)
    assert crystal.evanescent_rate > 0.0
    _admitted_by_the_checks(native)


RATES = {
    "crystal.spectral_rate": ("crystal.spectral_rate[5]", 5),
    "crystal.transverse_rate": ("crystal.transverse_rate[3]", 3),
    "crystal.evanescent_rate": ("crystal.evanescent_rate", None),
}


@pytest.mark.parametrize("path", RATES)
@pytest.mark.parametrize(
    ("value", "shown"), [(-1.0, "-1"), (np.inf, "inf"), (np.nan, "nan")]
)
def test_a_rate_that_is_negative_or_not_finite_is_refused_by_name(
    path: str, value: float, shown: str
):
    """The two power rates and the cap's field rate of a lowered assembled line."""
    _, _, native = _kind("line")
    where, index = RATES[path]
    if index is None:
        _set(native, path, value)
    else:
        _written(native, path, index, value)
    expected = f"{path} must be finite and not negative: {where} = {shown}"
    with pytest.raises(ValueError, match=re.escape(expected)):
        _core.Workspace(native)


def test_a_table_of_the_wrong_size_is_refused_by_name():
    """``q`` of ``n_modes`` entries and the box of ``n_omega``, each at a rank the
    binding admits: the declared layout refuses them, naming the field."""
    _, _, native = _kind("line")
    n_modes, n_omega = native.dims.n_modes, native.dims.n_omega
    _set(native, "crystal.q", np.zeros((n_modes // 2, 2)))
    with pytest.raises(ValueError, match=re.escape("crystal q must have shape")):
        _core.Workspace(native)
    _, _, native = _kind("line")
    _set(native, "crystal.product_box", np.ones(n_omega, dtype=bool))
    with pytest.raises(
        ValueError, match=re.escape("crystal product_box must have shape")
    ):
        _core.Workspace(native)


def test_a_negated_wavevector_is_refused_by_name():
    """A ``q`` negated rather than copied holds ``-0.0`` at its zero column."""
    problem, _, native = _kind("line")
    q = -np.asarray(_tables(problem).q)
    # The first negative zero in the stored order, x fastest.
    first = int(np.flatnonzero(np.signbit(q) & (q == 0.0))[0])
    _set(native, "crystal.q", np.ascontiguousarray(q))
    expected = (
        "crystal.q must hold no negative zero (it is the tables' q, copied): "
        f"crystal.q[{first // 2}, {first % 2}] = -0"
    )
    with pytest.raises(ValueError, match=re.escape(expected)):
        _core.Workspace(native)


# -- the time-domain and real-space statistics' own fields -----------------------------


@pytest.mark.parametrize("kind", ["plane_wave", "line", "cartesian"])
def test_the_lowering_carries_beta1(kind: str):
    """The frame's inverse velocity, s/m, bit for bit the reference's: the tables'
    ``beta1``, which its magnetic map reads."""
    problem, _, native = _kind(kind)
    beta1 = _tables(problem).beta1
    assert _bits([native.crystal.beta1]) == _bits([beta1])
    assert native.crystal.beta1 > 0.0
    _admitted_by_the_checks(native)


@pytest.mark.parametrize("kind", ["plane_wave", "line", "cartesian"])
def test_the_lowering_carries_the_on_axis_weights(kind: str):
    """Each column's on-axis weight, bit for bit the geometry's (``on_axis``), never
    recomputed; on the plane wave its one column's, exactly 1. The spatial group's
    ``on_axis`` stays empty on the route."""
    problem, _, native = _kind(kind)
    weights = np.asarray(native.crystal.on_axis)
    assert weights.dtype == np.complex128
    geometry = problem.transform.geometry
    if geometry is None:
        assert np.array_equal(
            weights.view(np.uint64), np.array([1.0 + 0.0j]).view(np.uint64)
        )
    else:
        expected = np.ascontiguousarray(geometry.on_axis, dtype=np.complex128)
        assert weights.shape == (problem.shape[0],)
        assert np.array_equal(weights.view(np.uint64), expected.view(np.uint64))
        # Premise: the weights are not all one value.
        assert np.unique(weights).size > 1
    assert np.asarray(native.spatial.on_axis).size == 0
    _admitted_by_the_checks(native)


def test_on_axis_weights_of_the_wrong_size_or_not_finite_are_refused_by_name():
    _, _, native = _kind("line")
    n_modes = native.dims.n_modes
    _set(native, "crystal.on_axis", np.ones(n_modes - 1, dtype=complex))
    expected = f"crystal.on_axis holds {n_modes - 1} values, not {n_modes} (n_modes)"
    with pytest.raises(ValueError, match=re.escape(expected)):
        _core.Workspace(native)
    _, _, native = _kind("line")
    weights = np.array(native.crystal.on_axis)
    weights[3] = complex(np.nan, 0.0)
    _set(native, "crystal.on_axis", weights)
    expected = f"crystal.on_axis must be finite: crystal.on_axis[3] = {gc(weights[3])}"
    with pytest.raises(ValueError, match=re.escape(expected)):
        _core.Workspace(native)


@pytest.mark.parametrize("kind", ["plane_wave", "line", "cartesian"])
def test_the_lowering_carries_the_two_constants(kind: str):
    """``1/mu0`` (m/H) and ``Z0`` (ohm), bit for bit as the reference forms them
    (``crystal/poynting.py``'s ``EPS0 * C**2``; the real-space pass's
    ``1 / (EPS0 * C)``)."""
    _, _, native = _kind(kind)
    assert _bits([native.crystal.inverse_mu0]) == _bits([EPS0 * C**2])
    assert _bits([native.crystal.impedance]) == _bits([1.0 / (EPS0 * C)])


@pytest.mark.parametrize("path", ["crystal.inverse_mu0", "crystal.impedance"])
@pytest.mark.parametrize(
    ("value", "shown"), [(0.0, "0"), (-1.0, "-1"), (np.inf, "inf"), (np.nan, "nan")]
)
def test_a_constant_that_is_not_finite_and_positive_is_refused_by_name(
    path: str, value: float, shown: str
):
    _, _, native = _kind("line")
    _set(native, path, value)
    expected = f"{path} must be finite and positive: {path} = {shown}"
    with pytest.raises(ValueError, match=re.escape(expected)):
        _core.Workspace(native)


@pytest.mark.parametrize(("value", "shown"), [(np.inf, "inf"), (np.nan, "nan")])
def test_a_beta1_that_is_not_finite_is_refused_by_name(value: float, shown: str):
    _, _, native = _kind("line")
    _set(native, "crystal.beta1", value)
    expected = f"crystal.beta1 must be finite: crystal.beta1 = {shown}"
    with pytest.raises(ValueError, match=re.escape(expected)):
        _core.Workspace(native)


def test_the_host_problem_arrays_count_the_on_axis_weights():
    """The weights stay on the host after upload (the real-space bind copies them to
    the device), 16 bytes a column, in ``host_problem_arrays``: the row is the stage's
    formula (``native_crystal_rows``), whose ``16 n_modes`` term they are. The term's
    exact bytes alone are held by the C++ ``on_axis`` case of
    ``CrystalChecks.TheStatisticsTablesAreCountedWithTheProblemsHostArrays``."""
    from backends.test_native_crystal_stage import (  # noqa: PLC0415
        _native,  # pyright: ignore[reportPrivateUsage]
        _row,  # pyright: ignore[reportPrivateUsage]
        native_crystal_rows,
    )

    built = _row("crystal line chi2 n_to/n_t 2").build()
    native = _native(built)
    try:
        ledger = native.memory_ledger()
        chunk = native.metadata()["node_chunk"]
    finally:
        native.close()
    host = native_crystal_rows(built, chunk)["host_problem_arrays"]
    assert ledger["host_problem_arrays"] == host


def test_the_field_map_accessor_is_the_lowered_table():
    """``CrystalSource::field_map()``, read back from the device, is the lowered field
    map bit for bit, ``(n_modes, 3, 2, n_omega)``: the table the time-domain kernels
    read, though the host copy is released at upload."""
    for kind in ("plane_wave", "line", "cartesian"):
        problem, _, native = _kind(kind)
        expected = np.ascontiguousarray(_tables(problem).field_map, dtype=np.float64)
        workspace = _core.Workspace(native)
        try:
            found = _core._testing.crystal_field_map(workspace)  # pyright: ignore[reportPrivateUsage]
        finally:
            workspace.close()
        assert found.shape == expected.shape == (problem.shape[0], 3, 2, GRID.n_omega)
        assert np.array_equal(_bits(found), _bits(expected)), kind


def test_the_pass_counts_are_zero_before_any_statistic():
    """The time-domain and the mask passes are counted from each load; none has run on
    a built and loaded workspace, and the two statistics rows of the ledger read zero
    until a bind plans one of theirs."""
    problem, request, native = _kind("line")
    workspace = _core.Workspace(native)
    try:
        assert _core._testing.crystal_pass_counts(workspace) == (0, 0)  # pyright: ignore[reportPrivateUsage]
        ledger = workspace.diagnostics()["memory_ledger"]
        assert ledger["crystal_time_domain"] == 0
        assert ledger["crystal_real_space"] == 0
    finally:
        workspace.close()
    del problem, request


def test_the_statistics_bind_binds_without_a_run_and_refuses_a_width_without_its_rule():
    """``_testing.crystal_bind_statistics`` binds a plan's time-domain and real-space
    parts as a run's start does, with its ``K`` and bin weights: a plan that asks
    neither binds nothing (no part's bytes in the ledger); one that asks a fluence
    width without its width rule is refused by name at the bind."""
    _, lowering = _crystal_lowering("line")
    _, _, native = _kind("line")
    workspace = _core.Workspace(native)
    try:
        energy = _core.StatisticsPlan(
            dict(lowering.values, outputs=[statistics.STATISTIC_IDS["energy"]])
        )
        _core._testing.crystal_bind_statistics(workspace, energy)  # pyright: ignore[reportPrivateUsage]
        ledger = workspace.diagnostics()["memory_ledger"]
        assert ledger["crystal_time_domain"] == 0
        assert ledger["crystal_real_space"] == 0
        ruleless = _core.StatisticsPlan(
            dict(
                lowering.values, outputs=[statistics.STATISTIC_IDS["fwhm_r"]], widths=0
            )
        )
        with pytest.raises(
            ValueError,
            match=re.escape(
                "the fluence widths (beam_radius, fwhm_r) on the crystal route need "
                "the plan's width rule, and this plan has none"
            ),
        ):
            _core._testing.crystal_bind_statistics(workspace, ruleless)  # pyright: ignore[reportPrivateUsage]
    finally:
        workspace.close()


@pytest.mark.parametrize(
    ("source", "chunk"),
    [
        pytest.param("line", 7, id="chunk 7 of 16"),
        pytest.param("line", 1, id="chunk 1 of 16"),
        pytest.param("line", 16, id="chunk 16 of 16"),
        pytest.param("line", 5, id="chunk 5 of 16"),
        pytest.param("plane_wave", 1, id="plane wave"),
        pytest.param("fine", 11, id="chunk 11 of 1554", marks=pytest.mark.medium),
    ],
)
def test_the_monitor_plans_two_rows(source: str, chunk: int):
    """The monitor's rows have a backward plan on their leading two rows: its own
    (``pair``), or the full chunk's or the tail's where that one already transforms two
    (a plan runs on its own extents only). Made at setup with the monitor's others,
    inside the planning window whose growth the ``fft_plan_*_growth`` rows count; on
    the 37 x 42 plane in its own chunks of 11 (tail 3) and on the line in chunks of
    7 (tail 2)."""
    if source == "fine":
        # The plane's extents in one centred beam: the plans read the extents alone.
        case = dataclasses.replace(
            crystal_statistics_rows.fine_cartesian(), displacements=None, tilts=None
        )
        built = crystal_rows.built(case)
        native = _lowered(built.problem, _plain(built.run_request), built)
    else:
        _, _, native = _kind(source)
    _set(native, "dims.node_chunk", chunk)
    n_modes = native.dims.n_modes
    tail = n_modes % chunk
    workspace = _core.Workspace(native)
    try:
        plans = _core._testing.crystal_monitor_plans(workspace)  # pyright: ignore[reportPrivateUsage]
        ledger = workspace.diagnostics()["memory_ledger"]
    finally:
        workspace.close()
    assert plans["chunk"] == 2 * chunk
    assert plans["tail"] == 2 * tail
    made = chunk != 1 and tail != 1
    assert plans["pair"] == (2 if made else 0)
    # Every two-row transform has a plan: the pair's, the full chunk's or the tail's.
    assert 2 in (plans["chunk"], plans["tail"], plans["pair"])
    assert "fft_plan_heap_growth" in ledger
    assert "fft_plan_device_growth" in ledger


def _crystal_lowering(kind: str, spec: StatsSpec | None = None):
    problem, request = make_crystal_problem(kind)  # pyright: ignore[reportArgumentType]
    held = request.observation.stats if spec is None else spec
    return problem, statistics.lower(problem, held, (), grid=GRID, z_end=LENGTH)


@pytest.mark.parametrize("kind", ["plane_wave", "line", "cartesian"])
def test_a_crystal_plan_is_lowered_on_its_own_route(kind: str):
    """Route 3 on every kind (a plane wave is not the modal route, nor a line or
    plane the spatial one); the bin weights and the spectral density from the
    reference's own functions, and as literals; the regions and windows as the spec
    holds them."""
    spec = StatsSpec(
        energy_windows=np.asarray(crystal_statistics_rows.WINDOWS),
        spectral_regions=np.asarray(crystal_statistics_rows.REGIONS),
    )
    problem, lowering = _crystal_lowering(kind, spec)
    values = lowering.values
    assert lowering.plan is None
    assert values["route"] == 3
    assert statistics._route(problem) == "crystal"  # pyright: ignore[reportPrivateUsage]
    n_omega, n_t, dt = GRID.n_omega, GRID.n_t, GRID.dt
    weights = np.asarray(values["bin_weights"])
    assert weights.shape == (n_omega,)
    assert np.array_equal(
        _bits(weights), _bits(fourier.energy_weights(n_omega, dt, kind="field"))
    )
    assert weights[0] == weights[-1] == dt / n_t
    assert np.all(weights[1:-1] == 4.0 * dt / n_t)
    density = values["spectral_density"]
    assert isinstance(density, float)
    reference = fourier.spectral_density(np.ones(n_omega, complex), dt, kind="field")
    assert np.all(reference == density)
    assert density == 2.0 * dt**2 / math.pi
    assert values["intensity_factor"] == 0.5 * EPS0 * C
    assert np.array_equal(np.asarray(values["regions"]), spec.spectral_regions)
    assert np.asarray(values["regions"]).shape == (2, 4)
    assert np.array_equal(
        np.asarray(values["windows"]), spec.energy_windows.reshape(-1)
    )
    assert (values["n_pol"], values["n_omega"]) == (2, n_omega)
    # The lowered values build a plan of each statistic the route evaluates.
    for name in crystal_statistics_rows.COMPARED_STATISTICS:
        plan = _core.StatisticsPlan(
            dict(values, outputs=[statistics.STATISTIC_IDS[name]])
        )
        assert plan.packed_size > 0


@pytest.mark.parametrize("kind", ["plane_wave", "line", "cartesian"])
def test_each_crystal_statistic_packs_at_its_catalogued_shape(kind: str):
    """The adapter's shape (``stats.catalogue``'s crystal shape) and the plan's width
    agree for each of the eleven, with windows and regions not square."""
    spec = StatsSpec(
        energy_windows=np.asarray(crystal_statistics_rows.WINDOWS),
        spectral_regions=np.asarray(crystal_statistics_rows.REGIONS),
    )
    problem, lowering = _crystal_lowering(kind, spec)
    values = lowering.values
    n_omega = GRID.n_omega
    expected = {
        "energy": (),
        "branch_energy": (2,),
        "energy_window": (3, 2),
        "beam_spectrum": (n_omega,),
        "spectral_flux": (n_omega,),
        "branch_spectrum": (2, n_omega),
        "region_spectrum": (2, n_omega),
        "product_margin_share": (2,),
        "absorbed_power": (5,),
        "analytic_flux": (),
        "absorbed_energy": (2,),
    }
    assert set(expected) == set(crystal_statistics_rows.COMPARED_STATISTICS)
    for name, shape in expected.items():
        found = statistics._shape(problem, name, spec.n_windows, values)  # pyright: ignore[reportPrivateUsage]
        assert found == shape, name
        plan = _core.StatisticsPlan(
            dict(values, outputs=[statistics.STATISTIC_IDS[name]])
        )
        assert plan.packed_size == math.prod(shape), name


@pytest.mark.parametrize("name", ["fwhm_t", "zdw"])
def test_the_adapter_refuses_a_statistic_outside_the_crystal_set_by_name(name: str):
    """``lower`` itself, on a crystal problem: a statistic the route never evaluates
    raises ``BackendError`` naming it."""
    problem, request = make_crystal_problem("line")
    with pytest.raises(BackendError, match=re.escape(repr((name,)))):
        statistics.lower(
            problem, request.observation.stats, (name,), grid=GRID, z_end=LENGTH
        )


@pytest.mark.parametrize("name", ["fwhm_t", "omega0"])
def test_a_statistic_outside_the_crystal_set_is_refused_by_the_plan(name: str):
    """Through ``Plan.validate`` on a crystal plan built from lowered values, by
    name."""
    _, lowering = _crystal_lowering("line")
    values = dict(lowering.values, outputs=[statistics.STATISTIC_IDS[name]])
    expected = f"statistic `{name}` is not evaluated on the crystal route"
    with pytest.raises(ValueError, match=re.escape(expected)):
        _core.StatisticsPlan(values)


def test_every_other_statistic_id_is_refused_by_its_name_on_the_crystal_route():
    """Every id outside the catalogue's crystal set, by the name the adapter gives
    it: the native names agree with ``STATISTIC_IDS``."""
    _, lowering = _crystal_lowering("line")
    others = [
        name for name in statistics.STATISTIC_IDS if name not in CRYSTAL_STATISTICS
    ]
    assert len(others) == len(statistics.STATISTIC_IDS) - 20 == 26
    for name in others:
        values = dict(lowering.values, outputs=[statistics.STATISTIC_IDS[name]])
        expected = f"statistic `{name}` is not evaluated on the crystal route"
        with pytest.raises(ValueError, match=re.escape(expected)):
            _core.StatisticsPlan(values)


def test_mask_shares_has_id_45_and_the_table_holds_twenty():
    """The five the crystal route adds follow the 41 the other routes use, whose ids
    are unchanged; native's table holds the catalogue's twenty crystal statistics."""
    ids = statistics.STATISTIC_IDS
    assert len(ids) == 46
    assert [ids[name] for name in ("omega0", "zdw", "edge_energy")] == [0, 35, 40]
    assert [
        ids[name]
        for name in (
            "branch_energy",
            "branch_spectrum",
            "absorbed_energy",
            "product_margin_share",
            "mask_shares",
        )
    ] == [41, 42, 43, 44, 45]
    table = _core._testing.crystal_statistic_ids()  # pyright: ignore[reportPrivateUsage]
    names = {index: name for name, index in ids.items()}
    assert len(table) == 20
    assert {names[index] for index in table} == set(CRYSTAL_STATISTICS)
    assert table == sorted(table)


REMAINING_WIDTHS = {
    "peak_power": lambda n_windows, n_omega: 2,
    "peak_power_window": lambda n_windows, n_omega: 2 * n_windows,
    "peak_power_total": lambda n_windows, n_omega: 1,
    "peak_intensity": lambda n_windows, n_omega: 1,
    "on_axis_intensity": lambda n_windows, n_omega: 1,
    "on_axis_spectrum": lambda n_windows, n_omega: n_omega,
    "beam_radius": lambda n_windows, n_omega: 2,
    "fwhm_r": lambda n_windows, n_omega: 1,
    "mask_shares": lambda n_windows, n_omega: 4,
}
"""The nine statistics' widths on the crystal route, by windows and bins."""


@pytest.mark.parametrize("n_windows", [1, 3])
def test_each_remaining_statistic_is_admitted_by_the_plan_at_its_width(n_windows: int):
    """``Plan.validate``'s part only: the plan admits each of the nine on the line and
    packs it at the catalogue's crystal shape's size (``peak_power`` per branch, the
    window statistic window-major with its two branches, ``mask_shares`` four). The
    fluence widths are admitted here without a width rule: that a width needs its rule
    is the real-space bind's to refuse, not the plan's."""
    windows = np.array([[float(k), k + 0.5] for k in range(n_windows)])
    spec = StatsSpec(energy_windows=windows)
    _, lowering = _crystal_lowering("line", spec)
    assert set(REMAINING_WIDTHS) == set(CRYSTAL_STATISTICS) - set(
        crystal_statistics_rows.COMPARED_STATISTICS
    )
    for name, width in REMAINING_WIDTHS.items():
        values = dict(lowering.values, outputs=[statistics.STATISTIC_IDS[name]])
        plan = _core.StatisticsPlan(values)
        assert plan.packed_size == width(n_windows, GRID.n_omega), name


def test_every_statistic_of_the_route_is_admitted_and_each_remaining_one_runs():
    """The adapter admits every name of the route's table: its set is the catalogue's
    crystal set, and the Python refusal passes each name alone and all twenty
    together on an assembled problem (the windows and regions in the spec). Each of
    the nine runs through the backend (:func:`_runs_each_admitted`). A name outside
    the table is refused by name at the adapter
    (``test_native_crystal_statistics.py``, ``fwhm_t``, the exact text), the plan and
    the run's start (``native/tests/native``)."""
    admitted = set(statistics.ADMITTED_CRYSTAL_STATISTICS)
    assert admitted == set(CRYSTAL_STATISTICS)
    problem, request = make_crystal_problem("line")
    for names in [(name,) for name in sorted(admitted)] + [tuple(sorted(admitted))]:
        spec = StatsSpec(
            names=names,
            energy_windows=np.asarray(crystal_statistics_rows.WINDOWS),
            spectral_regions=np.asarray(crystal_statistics_rows.REGIONS),
        )
        asked = _observation(request, stats=spec)
        assert lowering.crystal_refusal(problem, asked) is None, names
    _runs_each_admitted(sorted(admitted & set(REMAINING_WIDTHS)))


def _runs_each_admitted(names: list[str]) -> None:
    """Run each of `names` alone on the crystal line through the backend, as a user
    would: the windows and regions it reads in the spec, the statistics' level bound
    before each run (a session's close forgets it); its value is read at every
    observed plane and must be there and finite."""
    problem, request = make_crystal_problem("line")
    native = NativeBackend(problem, request)
    try:
        for name in names:
            spec = StatsSpec(
                names=(name,),
                energy_windows=np.asarray(crystal_statistics_rows.WINDOWS),
                spectral_regions=np.asarray(crystal_statistics_rows.REGIONS),
            )
            asked = request.for_run(stats=spec)
            native.bind_crystal_statistics(mask_warning=None)
            result = run(native, problem, asked)
            assert result.observations, name
            for one in result.observations:
                value = np.asarray(one.stats[name])
                assert value.size > 0, name
                assert np.all(np.isfinite(value)), name
    finally:
        native.close()


def test_periodic_statistics_stay_refused_on_the_crystal_route():
    """The translation refuses a periodic statistic on the crystal route (nothing
    routes the between-planes channel there), so the request is written into an
    assembled one by ``dataclasses.replace``: the lowering still refuses it, by its
    names."""
    problem, request, _ = _kind("line")
    spec = StatsSpec(names=("energy",), periodic=("energy",))
    with pytest.raises(BackendError, match=re.escape("periodic ('energy',)")):
        _lowered(problem, _observation(request, stats=spec))


# -- one refusal a feature ------------------------------------------------------------
# Each feature the crystal route does not run yet is refused by a function of its own,
# called where the route's combined refusal stood, so that the change that builds the
# feature deletes that function and its call alone. Each test holds one function to
# its text, character for character, and to its admission of what it does not refuse.

_ROUTE = "solprop-native's crystal route (CrystalRoute) does not run "
"""The backend's refusals' common head."""


# The backend: the low-storage march.
def test_each_refusal_is_one_function_refuse_crystal_low_storage():
    with pytest.raises(BackendError) as refused:
        backend._refuse_crystal_low_storage(LowStorageRungeKutta())  # pyright: ignore[reportPrivateUsage]
    assert str(refused.value) == _ROUTE + "the low-storage march (LowStorageRungeKutta)"
    backend._refuse_crystal_low_storage(None)  # pyright: ignore[reportPrivateUsage]


# The backend: a weighted controller.
def test_each_refusal_is_one_function_refuse_crystal_weights():
    problem, request, _ = _kind("line")
    stepper = request.stepper
    controller = stepper.controller
    weighted = dataclasses.replace(
        stepper,
        controller=PIController(
            rtol=controller.rtol,
            atol=controller.atol,
            weights=np.ones(problem.shape[-1]),
        ),
    )
    with pytest.raises(BackendError) as refused:
        backend._refuse_crystal_weights(weighted)  # pyright: ignore[reportPrivateUsage]
    assert str(refused.value) == _ROUTE + (
        "a weighted error controller (PIController(weights=...)): solprop-native "
        "does not yet build it for this route; numpy_ref runs it"
    )
    backend._refuse_crystal_weights(stepper)  # pyright: ignore[reportPrivateUsage]


# The backend: a device build.
def test_each_refusal_is_one_function_refuse_crystal_device(monkeypatch):
    backend._refuse_crystal_device()  # pyright: ignore[reportPrivateUsage]
    monkeypatch.setattr(backend, "_on_device", lambda: True)
    facts = SimpleNamespace(info={"device_backend": "cuda"})
    monkeypatch.setattr(backend, "_build_facts", lambda: facts)
    with pytest.raises(BackendError) as refused:
        backend._refuse_crystal_device()  # pyright: ignore[reportPrivateUsage]
    assert str(refused.value) == _ROUTE + (
        "a device build (this build is CUDA): install a CPU build of "
        "solprop-native, or give backend='numpy_ref'"
    )


# The driver: the low-storage march.
def test_each_refusal_is_one_function_native_lacks_low_storage():
    asked = SimulationSettings(backend="native", integrator=LowStorageRungeKutta())
    assert crystal_routes._native_lacks_low_storage(asked) == (  # pyright: ignore[reportPrivateUsage]
        "with the low-storage march (settings.integrator = LowStorageRungeKutta())"
    )
    assert crystal_routes._native_lacks_low_storage(SimulationSettings()) is None  # pyright: ignore[reportPrivateUsage]


# The driver: a weighted controller.
def test_each_refusal_is_one_function_native_lacks_weights():
    weighted = PIController(rtol=1e-6, atol=0.0, weights=np.ones(GRID.n_omega))
    asked = SimulationSettings(backend="native", controller=weighted)
    assert crystal_routes._native_lacks_weights(asked) == (  # pyright: ignore[reportPrivateUsage]
        "under a weighted controller (settings.controller = PIController(weights=...))"
    )
    plain = SimulationSettings(controller=PIController(rtol=1e-6, atol=0.0))
    assert crystal_routes._native_lacks_weights(plain) is None  # pyright: ignore[reportPrivateUsage]


# The session and the timing probe: a resumed start that keeps the account.
def test_each_refusal_is_one_function_refuse_crystal_resume():
    problem, request, _ = _kind("line")
    asked = _observation(request, stats=StatsSpec(names=("absorbed_energy",)))
    fresh = Start.entrance(problem)
    resumed = dataclasses.replace(Start.entrance(problem), resume=True)
    assert lowering._refuse_crystal_resume(problem, asked, resumed) == (  # pyright: ignore[reportPrivateUsage]
        "solprop-native's crystal route does not resume a run that keeps "
        "absorbed_energy (resume = True): the account is kept from the run's "
        "launch, and native restores none; numpy_ref continues the account a "
        "resumed file records: resume with backend='numpy_ref'"
    )
    assert lowering._refuse_crystal_resume(problem, asked, fresh) is None  # pyright: ignore[reportPrivateUsage]
    assert lowering._refuse_crystal_resume(problem, request, resumed) is None  # pyright: ignore[reportPrivateUsage]


# -- below the refusals ---------------------------------------------------------------


def built_below_the_refusals(
    problem: PropagationProblem, request: RunRequest, **options: Any
) -> NativeBackend:
    """Build a native backend for a crystal run that the adapter still refuses.

    The backend's own refusals of the low-storage march and of a weighted controller
    are passed over for the construction alone, so that what lies below them (the
    native checks, the workspace's views and its ledger) is reached as a user's run
    would reach it once the refusal is lifted; every other refusal stands. A refusal
    that no longer exists is not passed over.
    """
    passed = [
        name
        for name in ("_refuse_crystal_low_storage", "_refuse_crystal_weights")
        if hasattr(backend, name)
    ]
    with contextlib.ExitStack() as stack:
        for name in passed:
            stack.enter_context(mock.patch.object(backend, name, lambda *_: None))
        return NativeBackend(problem, request, **options)


def test_a_low_storage_crystal_workspace_is_built_and_refuses_to_step():
    """Under the low-storage march the native checks admit a crystal problem and the
    workspace holds the march's two registers beside the operator, 32 B a sample each
    (a sample is one node and bin with both branches); a step reaches the crystal's
    low-storage pass, which is not built and refuses by name, having built no table."""
    problem, request = _assembled_with("line", integrator=LowStorageRungeKutta())
    # Premise: the adapter refuses the run itself.
    with pytest.raises(BackendError, match="the low-storage march"):
        NativeBackend(problem, request)
    native = built_below_the_refusals(problem, request)
    try:
        samples = problem.shape[0] * problem.shape[-1]
        ledger = native.memory_ledger()
        for row in ("register_accumulator", "register_stage", "crystal_operator"):
            assert ledger[row] == 32 * samples, (row, ledger[row])
        workspace = load_native(native, parity_ladder.masked_launch(problem))
        _core._testing.configure_march(  # pyright: ignore[reportPrivateUsage]
            workspace, run_records(problem, request, Start.entrance(problem))
        )
        edges = [float(z) for z in np.asarray(request.stepper.schedule.edges)[:2]]  # pyright: ignore[reportOptionalMemberAccess]
        with pytest.raises(
            RuntimeError, match=r"^the crystal's low-storage pass is not built$"
        ):
            _core._testing.low_storage_norms(workspace, edges)  # pyright: ignore[reportPrivateUsage]
        assert _core._testing.crystal_low_storage_table_builds(workspace) == 0  # pyright: ignore[reportPrivateUsage]
    finally:
        native.close()


def test_a_weighted_crystal_workspace_is_built_below_the_refusals():
    """A weighted controller passes the native checks on the crystal route."""
    problem, request = _assembled_with("line")
    controller = request.error_control.controller
    weighted = PIController(
        rtol=controller.rtol,
        atol=controller.atol,
        weights=np.ones(problem.shape[-1]),
    )
    asked = dataclasses.replace(
        request,
        error_control=dataclasses.replace(request.error_control, controller=weighted),
    )
    # Premise: the request asks for the weighted norm, which the adapter refuses.
    assert asked.stepper.controller.weights is not None
    with pytest.raises(BackendError, match="a weighted error controller"):
        NativeBackend(problem, asked)
    built_below_the_refusals(problem, asked).close()


def test_the_scalar_propagators_are_chosen_on_a_crystal_workspace(monkeypatch):
    """The choice of the element-by-element propagators is taken, and a run after it
    is the run before it to the bit (one workspace, its plans pinned): nothing reads
    the choice yet."""
    pin_plans(monkeypatch)
    problem, request = make_crystal_problem("line")
    native = NativeBackend(problem, request)
    try:
        before = run(native, problem, request).all_planes()[-1].field
        _core._testing.crystal_scalar_propagators(native._workspace, True)  # pyright: ignore[reportPrivateUsage]
        after = run(native, problem, request).all_planes()[-1].field
        _core._testing.crystal_scalar_propagators(native._workspace, False)  # pyright: ignore[reportPrivateUsage]
    finally:
        native.close()
    np.testing.assert_array_equal(after, before)


# -- the resumed account in the start -------------------------------------------------

_RECORD = {
    "node_collar": 1.0,
    "temporal": 2.0,
    "mask_after_split": 0.5,
    "start_powers": [3.0, 4.0],
}
"""An account record as a resumed start carries it (``RunStart.crystal_account``)."""


def test_the_start_s_account_record_crosses_by_its_table():
    table = {one["name"]: one for one in _core.schemas()["RunStart"]["fields"]}
    assert table["crystal_account"]["kind"] == "optional"
    back = _core._testing.round_trip("CrystalAccount", _RECORD)  # pyright: ignore[reportPrivateUsage]
    assert back == _RECORD


def test_a_start_without_a_record_restores_nothing():
    """A start that keeps the account and carries no record never reaches the
    restore, which is not built and would refuse: the run completes."""
    problem, request = make_crystal_problem("line")
    asked = request.for_run(stats=StatsSpec(names=("absorbed_energy",)))
    native = NativeBackend(problem, asked)
    try:
        native.bind_crystal_statistics(mask_warning=None)
        result = run(native, problem, asked)
    finally:
        native.close()
    assert result.observations
    for one in result.observations:
        assert np.all(np.isfinite(np.asarray(one.stats["absorbed_energy"])))


def test_a_start_with_a_record_reaches_the_restore(monkeypatch):
    """A start that carries a record hands it to the state between the account's bind
    and the load, where the restore, not built, refuses by name."""
    problem, request = make_crystal_problem("line")
    asked = request.for_run(stats=StatsSpec(names=("absorbed_energy",)))
    prepare = native_session.NativeSession._prepare  # pyright: ignore[reportPrivateUsage]

    def carrying(self: Any, driver: Any, start: Start) -> dict[str, object]:
        return {**prepare(self, driver, start), "crystal_account": _RECORD}

    monkeypatch.setattr(native_session.NativeSession, "_prepare", carrying)
    native = NativeBackend(problem, asked)
    try:
        native.bind_crystal_statistics(mask_warning=None)
        with pytest.raises(
            RuntimeError,
            match=r"^the restore of the crystal's absorbed-energy account is not "
            r"built$",
        ):
            run(native, problem, asked)
    finally:
        native.close()
