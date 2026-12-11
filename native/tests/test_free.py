# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Private Cartesian native boundary and persistent buffer accounting."""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import pytest
from conftest import PhaseACase
from session_runs import run
from solprop.backends.numpy_ref import NumpyRefBackend
from solprop.backends.session import ExecutionOptions
from solprop.grid import EnvelopeGrid, FreeGrid, LineGrid
from solprop.modes.slab import PlanarGrid, SlabMode
from solprop.nonlinear.responses import KerrResponse
from solprop.pulses import GaussianPulse, PlanarPulse, SpatialPulse
from solprop.spatial import SpatialMedium
from solprop.stats import StatsSpec
from solprop.stepper import FixedSchedule, PIController
from solprop.translate.assembly import assemble
from solprop.translate.problem import PropagationProblem
from solprop.translate.run_request import RunRequest

from solprop_native import NativeBackend, _core
from solprop_native._core import _testing  # pyright: ignore[reportPrivateUsage]
from solprop_native._lowering import (
    _lower,  # pyright: ignore[reportPrivateUsage]
    _LowerPlan,  # pyright: ignore[reportPrivateUsage]
)

_GROUP = {
    "n_x": "spatial",
    "n_y": "spatial",
    "n_p": "spatial",
    "n_omega": "dims",
    "n_to": "dims",
    "node_chunk": "dims",
    "n_pol_state": "dims",
    "projection_matrix": "transform",
    "projection_coarse_matrix": "transform",
}


def _path(name: str) -> tuple[str, str]:
    """The native problem's group and field of a flat payload name."""
    if name.startswith("spatial_"):
        return "spatial", name.removeprefix("spatial_")
    return _GROUP[name], name


def _field(payload: _core.Problem, name: str) -> Any:
    group, field = _path(name)
    return getattr(getattr(payload, group), field)


def _set(payload: _core.Problem, name: str, value: object) -> None:
    group, field = _path(name)
    setattr(getattr(payload, group), field, value)


@pytest.fixture
def free_payload(phase_a_case: PhaseACase) -> _core.Problem:
    _, base_request, grid = phase_a_case
    space = FreeGrid(1e-3, 4, 1.5e-3, 6, collar_fraction=0)
    problem, run_request = assemble(
        grid,
        None,
        [],
        np.zeros((24, 1, grid.n_omega), complex),
        spatial_grid=space,
        medium=SpatialMedium(),
        controller=base_request.stepper.controller,
        save_planes=[1e-3],
        dz_max=1e-3,
        dz_init=1e-4,
    )
    backend = NativeBackend(
        problem, run_request, grid=grid, options=ExecutionOptions(node_chunk=5)
    )
    try:
        return _lower(
            problem,
            run_request,
            _LowerPlan(
                terms=backend._terms,  # pyright: ignore[reportPrivateUsage]
                node_chunk=backend.node_chunk,
            ),
        )
    finally:
        backend.close()


@pytest.mark.parametrize(
    "name",
    [
        "spatial_k_squared",
        "spatial_k_squared_low",
        "spatial_numerator",
        "spatial_clamped",
        "spatial_frame",
        "spatial_spectral_rate",
        "spatial_user_rate",
        "spatial_aperture_edge",
        "spatial_kperp_sq",
        "spatial_kperp_sq_low",
        "spatial_absorber_rate",
        "spatial_kperp_rate",
        "spatial_k_x",
        "spatial_k_y",
    ],
)
@pytest.mark.parametrize("spoiling", ["length", "nonfinite", "dtype"])
def test_free_native_vectors_reject_invalid_data(
    free_payload: _core.Problem, name: str, spoiling: str
) -> None:
    values = np.array(_field(free_payload, name), copy=True)
    if spoiling == "length":
        values = values[:-1]
    elif spoiling == "nonfinite":
        values[0] = np.nan
    else:
        values = values.astype(np.complex64 if np.iscomplexobj(values) else np.float32)

    def _spoil() -> None:
        _set(free_payload, name, values)
        _core.Workspace(free_payload)

    with pytest.raises((TypeError, ValueError)):
        _spoil()


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("n_x", 3),
        ("n_x", 1),
        ("n_y", 1),
        ("n_y", 0),
        ("spatial_evanescent_rate", 0.0),
        ("spatial_evanescent_rate", np.inf),
    ],
)
def test_free_native_axes_and_clamp_are_checked(
    free_payload: _core.Problem, name: str, value: float
) -> None:
    def _spoil() -> None:
        _set(free_payload, name, value)
        _core.Workspace(free_payload)

    with pytest.raises((TypeError, ValueError)):
        _spoil()


def test_the_far_field_payload_belongs_to_free_space(
    free_payload: _core.Problem, planar_payload: _core.Problem
) -> None:
    """solprop SEP 23: the axes and the slot count are free space's alone."""
    assert free_payload.spatial.far_field_slots == 0
    assert free_payload.spatial.k_x.shape == (4,)
    assert free_payload.spatial.k_y.shape == (6,)
    planar_payload.spatial.far_field_slots = 3
    with pytest.raises(ValueError, match="belong to free space"):
        _core.Workspace(planar_payload)


def test_free_native_ledger_retains_one_transverse_volume_and_chunked_time(
    free_payload: _core.Problem,
) -> None:
    # A workspace takes its problem's arrays and leaves it empty, so what the ledger
    # is checked against is read first.
    omega, time = free_payload.dims.n_omega, free_payload.dims.n_to
    expected = sum(
        _field(free_payload, name).nbytes
        for name in (
            "spatial_k_squared",
            "spatial_k_squared_low",
            "spatial_numerator",
            "spatial_clamped",
            "spatial_frame",
            "spatial_spectral_rate",
            "spatial_user_rate",
            "spatial_aperture_edge",
            "spatial_kperp_sq",
            "spatial_kperp_sq_low",
            "spatial_absorber_rate",
            "spatial_kperp_rate",
        )
    )
    assert expected > 0
    state = _core.Workspace(free_payload)
    try:
        ledger = state.diagnostics()["memory_ledger"]
        assert ledger["transverse_scratch"] == 24 * omega * 16
        assert ledger["modal_time"] == 5 * time * 16
        assert ledger["fine_spectrum"] == 5 * time * 16
        assert ledger["projected_spectrum"] == 5 * time * 16
        assert ledger["fixed_phi_terms"] == ledger["fixed_prefactor_terms"] == 0
        assert ledger["transform_matrices"] == 0
        assert ledger["spatial_coefficients"] == expected
    finally:
        state.close()


def _with_adams(payload: _core.Problem, slots: int, *, dense: bool) -> _core.Problem:
    """Return `payload`, this test's own, with a resident Adams history in its setup."""
    held: Any = payload
    held.adams = {
        "slots": slots,
        "compensated": False,
        "interpolate": dense,
        "fused": False,
        "rtol": 1e-6,
        "atol": 1e-12,
        "weights": np.empty(0),
    }
    return held


@pytest.mark.parametrize("slots", [3, 7, 8])
@pytest.mark.parametrize("dense", [False, True])
def test_adams_dense_storage_is_optional(
    free_payload: _core.Problem, slots: int, dense: bool
) -> None:
    state = _core.Workspace(_with_adams(free_payload, slots, dense=dense))
    try:
        ledger = state.diagnostics()["memory_ledger"]
        field_bytes = ledger["state"]
        omega = free_payload.dims.n_omega
        initial = np.zeros(field_bytes // 16, dtype=np.complex128)
        _testing.load(state, initial, np.empty(0, dtype=np.complex128))
        expected = (2 * slots + 4 + (slots + 4 if dense else 0)) * field_bytes
        # The divisor row, and the controller's magnitude sum the setup's scale forms.
        assert ledger["adams_history"] == expected + 8 * omega + 8
        if dense:
            _testing.adams_hold(state)
            _testing.adams_restore(state)
            np.testing.assert_array_equal(
                np.asarray(_testing.field(state)).reshape(-1), initial
            )
        else:
            with pytest.raises(RuntimeError, match="dense observation storage"):
                _testing.adams_hold(state)
            with pytest.raises(RuntimeError, match="dense observation storage"):
                _testing.adams_restore(state)
    finally:
        state.close()
        state.close()


def test_adams_rows_cross_to_the_host_and_back_exactly(
    free_payload: _core.Problem,
) -> None:
    # solprop SEP 29 G2: the resident history's rows are exported for a resume and
    # installed again; a copy, so exact, and refused by name, extent, dtype and order
    # before anything is copied.
    state = _core.Workspace(_with_adams(free_payload, 3, dense=False))
    try:
        diagnostics = state.diagnostics()
        columns = diagnostics["memory_ledger"]["state"] // 16
        omega = free_payload.dims.n_omega
        _testing.load(
            state,
            np.zeros(columns, dtype=np.complex128),
            np.empty(0, dtype=np.complex128),
        )
        assert diagnostics["history_rows"] == ["store"]
        shape = (3, columns // omega, omega)
        rng = np.random.default_rng(29)
        rows = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
        _testing.adams_rows_from_host(state, "store", rows)
        back = _testing.adams_rows_to_host(state, "store")
        assert back.shape == shape
        assert back.dtype == np.complex128
        np.testing.assert_array_equal(back, rows)
        with pytest.raises(ValueError, match="must have shape"):
            _testing.adams_rows_from_host(state, "store", rows[:2])
        with pytest.raises(ValueError, match="must have shape"):
            _testing.adams_rows_from_host(state, "store", rows.reshape(3, -1))
        with pytest.raises(TypeError):
            _testing.adams_rows_from_host(state, "store", cast("Any", rows.real.copy()))
        with pytest.raises(TypeError):
            _testing.adams_rows_from_host(state, "store", np.asfortranarray(rows))
        with pytest.raises(ValueError, match="unknown Adams history row"):
            _testing.adams_rows_to_host(state, "slopes")
        with pytest.raises(RuntimeError, match="not allocated"):
            _testing.adams_rows_to_host(state, "states")
        # Nothing was copied by a refused call.
        np.testing.assert_array_equal(_testing.adams_rows_to_host(state, "store"), rows)
    finally:
        state.close()


@pytest.mark.parametrize("collar", [0.0, 0.3])
def test_a_line_of_one_y_row_matches_the_reference(collar: float) -> None:
    """Solprop's LineGrid is the Cartesian contract with n_y = 1.

    The two-axis transverse plan then has a unit y extent, the collar and absorber
    act along x only, and the statistics read the same packed columns. Ten fixed
    Kerr steps and the spatial statistics agree with numpy_ref.
    """
    length = 1e-4
    grid = EnvelopeGrid.from_limits(
        length, 800e-9, (600e-9, 1.2e-6), 150e-15, thg=False
    )
    space = LineGrid(3e-4, 24, collar_fraction=collar)
    pulse = SpatialPulse(
        GaussianPulse(wavelength=800e-9, fwhm=30e-15, energy=1e-3),
        80e-6,
        jones=(1, 0.5j),
    )
    problem, run_request = assemble(
        grid,
        None,
        [KerrResponse(1e-22, thg=False)],
        pulse.build(grid, space, medium=SpatialMedium()),
        spatial_grid=space,
        medium=SpatialMedium(),
        controller=PIController(rtol=1e-8, atol=1e-14),
        save_planes=[length],
        dz_max=length,
        dz_init=length / 10,
        schedule=FixedSchedule.uniform(0.0, length, length / 10),
    )
    options = ExecutionOptions(node_chunk=7)
    geometry = problem.transform.geometry
    assert geometry is not None
    assert geometry.shape == (24, 1)
    names = ("energy", "peak_intensity", "on_axis_intensity", "beam_radius", "fwhm_r")
    run_request = run_request.for_run(stats=StatsSpec(names=names))
    rows: list[tuple[np.ndarray, dict[str, np.ndarray]]] = []
    for implementation in (NumpyRefBackend, NativeBackend):
        backend = implementation(problem, run_request, grid=grid, options=options)
        if isinstance(backend, NativeBackend):
            ledger = backend.memory_ledger()
            assert ledger["transverse_scratch"] == 2 * 24 * grid.n_omega * 16
        result = run(backend, problem, run_request, owns=True)
        last = result.all_planes()[-1]
        assert last.z == pytest.approx(length)
        rows.append((result.fields[-1], last.stats))
    (reference, reference_stats), (actual, actual_stats) = rows
    # Solprop's Cartesian ladder bound for ten steps (tests/backends/test_free_ladders):
    # 70 evaluations of 32 eps per FFT level over log2(n_to) + log2(24) levels.
    levels = int(np.ceil(np.log2(grid.n_to))) + int(np.ceil(np.log2(24)))
    bound = 70 * 32 * np.finfo(float).eps * levels
    scale = float(np.max(np.abs(reference)))
    assert scale > 0
    np.testing.assert_allclose(actual, reference, rtol=0, atol=bound * scale)
    for name in names:
        expected = np.asarray(reference_stats[name])
        np.testing.assert_allclose(
            actual_stats[name],
            expected,
            rtol=0,
            atol=2 * bound * float(np.max(np.abs(expected))),
        )


def _planar_problem(
    grid: EnvelopeGrid, controller: PIController, *, collar: float = 0.0
) -> tuple[PlanarGrid, PropagationProblem, RunRequest]:
    """Return a small Kerr slab problem: three orders, 5 y rows, two rows per chunk."""
    # A constant plate index: the fixture's band reaches beyond silica's fit.
    modes = [SlabMode(63.5e-6, order=p, cladding=1.45) for p in (1, 2, 3)]
    space = PlanarGrid(modes, 1e-3, 5, collar_fraction=collar)
    pulse = PlanarPulse(
        GaussianPulse(wavelength=835e-9, fwhm=100e-15, energy=1e-6),
        2e-4,
        waist_x=0.735 * 63.5e-6,
        offset_x=10e-6,
    )
    length = 1e-3
    problem, run_request = assemble(
        grid,
        None,
        [KerrResponse(1e-22, thg=False)],
        pulse.build(grid, space, medium=SpatialMedium()),
        spatial_grid=space,
        medium=SpatialMedium(),
        controller=controller,
        save_planes=[length],
        dz_max=length,
        dz_init=length / 10,
        schedule=FixedSchedule.uniform(0.0, length, length / 10),
    )
    return space, problem, run_request


def _planar_options(space: PlanarGrid) -> ExecutionOptions:
    """Return two y rows a chunk, which leaves a partial last chunk of rows."""
    return ExecutionOptions(node_chunk=2 * space.x.size)


def test_the_hybrid_planar_kind_matches_the_reference(phase_a_case: PhaseACase) -> None:
    """Schema 15's ``"slab"`` geometry (the hybrid planar kind) against numpy_ref.

    Columns ``(p, k_y)``, nodes ``(x, y)``: the y FFT around the slab rule's
    synthesis and projection, each column's operator with its channel's wall term.
    Ten fixed Kerr steps, with a partial last chunk of y rows, and the spatial
    statistics agree under solprop's planar ladder bound
    (``tests/backends/test_planar_native.py``).
    """
    _, base_request, grid = phase_a_case
    space, problem, run_request = _planar_problem(grid, base_request.stepper.controller)
    geometry = problem.transform.geometry
    assert geometry is not None
    assert geometry.kind == "slab"
    names = ("energy", "peak_intensity", "on_axis_intensity", "beam_radius", "fwhm_r")
    run_request = run_request.for_run(stats=StatsSpec(names=names))
    rows: list[tuple[np.ndarray, dict[str, np.ndarray]]] = []
    length = 1e-3
    for implementation in (NumpyRefBackend, NativeBackend):
        backend = implementation(
            problem, run_request, grid=grid, options=_planar_options(space)
        )
        result = run(backend, problem, run_request, owns=True)
        last = result.all_planes()[-1]
        assert last.z == pytest.approx(length)
        rows.append((result.fields[-1], last.stats))
    (reference, reference_stats), (actual, actual_stats) = rows
    # 70 evaluations of 32 eps per FFT level and per term of the two x contractions,
    # and the operator's square root over the run (8 eps beta_max L).
    depth = (
        int(np.ceil(np.log2(grid.n_to)))
        + int(np.ceil(np.log2(space.n_y)))
        + space.n_p
        + int(space.x.size)
    )
    beta = float(np.max(np.abs(grid.omega))) / 299792458.0
    bound = 70 * 32 * np.finfo(float).eps * depth
    bound += 8 * np.finfo(float).eps * beta * length
    scale = float(np.max(np.abs(reference)))
    assert scale > 0
    np.testing.assert_allclose(actual, reference, rtol=0, atol=bound * scale)
    for name in names:
        expected = np.asarray(reference_stats[name])
        np.testing.assert_allclose(
            actual_stats[name],
            expected,
            rtol=0,
            atol=2 * bound * float(np.max(np.abs(expected))),
        )


@pytest.fixture
def planar_payload(phase_a_case: PhaseACase) -> _core.Problem:
    _, base_request, grid = phase_a_case
    space, problem, run_request = _planar_problem(grid, base_request.stepper.controller)
    backend = NativeBackend(
        problem, run_request, grid=grid, options=_planar_options(space)
    )
    try:
        return _lower(
            problem,
            run_request,
            _LowerPlan(
                terms=backend._terms,  # pyright: ignore[reportPrivateUsage]
                node_chunk=backend.node_chunk,
            ),
        )
    finally:
        backend.close()


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("n_p", 2),
        ("n_y", 4),
        ("n_x", 5),
        ("node_chunk", 7),
        ("n_pol_state", 2),
        ("projection_coarse_matrix", "present"),
        ("spatial_kappa_sq", "short"),
        ("spatial_kappa_sq", "nonfinite"),
    ],
)
def test_the_planar_native_payload_is_checked(
    planar_payload: _core.Problem, name: str, value: int | str
) -> None:
    """The planar axes, whole-row chunks, scalar state and wall terms are validated."""
    kappa = planar_payload.spatial.kappa_sq

    def _spoil() -> None:
        if value == "present":
            _set(planar_payload, name, planar_payload.transform.projection_matrix)
        elif value == "short":
            _set(planar_payload, name, kappa[:-1])
        elif value == "nonfinite":
            kappa[0] = np.nan
            _set(planar_payload, name, kappa)
        else:
            _set(planar_payload, name, value)
        _core.Workspace(planar_payload)

    with pytest.raises((TypeError, ValueError)):
        _spoil()


def test_a_free_payload_with_slab_channels_is_refused(
    free_payload: _core.Problem,
) -> None:
    """Slab channels turn a plane into the planar kind, whose shapes it lacks."""
    free_payload.spatial.n_p = 1
    free_payload.spatial.kappa_sq = np.zeros(
        free_payload.dims.n_omega, dtype=np.complex128
    )
    with pytest.raises(ValueError, match="hybrid planar"):
        _core.Workspace(free_payload)
