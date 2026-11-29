# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The exact hard discs and the nonlinear apertures on both backends (SEP 53).

Section 7 of the proposal: native's exact weights, built on its own transforms and
Bessel function, against ``numpy_ref``'s within a bound fixed before measuring; its
nonlinear part, formed per element from the held launch, against the reference's;
a short run on both backends, exactly dark at the launch; the memory ledger to the
byte; and the refusal of a resume. The device variants restate the parity tests on a
CUDA or HIP build (``poe test-gpu``).
"""

import dataclasses
import math
from typing import Any

import numpy as np
import pytest

from backends.far_field_cases import bound_for, random_field, reference, time_grid
from backends.test_native_far_field import problem_of, require_device
from bounds import assert_within, gamma
from builders import grid_at
from sessions.runs import launched, load_native
from sessions.runs import run as session_run
from solprop import fourier
from solprop.backends import select
from solprop.backends import spatial as backend_spatial
from solprop.backends.session import Start
from solprop.constants import EPS0, C
from solprop.driver import Simulation, SimulationSettings
from solprop.exceptions import BackendError, OutputError
from solprop.grid import FreeGrid
from solprop.nonlinear.responses import KerrResponse
from solprop.output import MemoryOutput
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.spatial import SpatialMedium
from solprop.stats import ApertureSet, StatsSpec
from solprop.stepper import PIController, RungeKutta
from solprop.translate.routes import flux_of
from solprop.translate.spatial import aperture_tables, separable_values

_testing = pytest.importorskip("solprop_native._core")._testing
session_module = pytest.importorskip("solprop_native.session")
NativeBackend = pytest.importorskip("solprop_native").NativeBackend

DISTANCE = 0.25
"""Exit face to mask plane, m."""

THROUGH = ("aperture_spectrum", "aperture_on_axis_spectrum")

COLLECTED, AMPLITUDE = 1 << 9, 1 << 10
"""The pass's flags of the two aperture statistics (``far_field.hpp``)."""


def holes():
    """Two exact holes and a hard one, a few column images across on :func:`space`."""
    return ApertureSet(
        centres=[[0.0, 0.0], [1.0e-3, -0.5e-3], [-0.8e-3, 0.6e-3]],
        diameters=[2.0e-3, 1.2e-3, 1.0e-3],
        distances=[DISTANCE] * 3,
        profiles=("exact", "exact", "hard"),
        field="nonlinear",
    )


def space():
    return FreeGrid(3e-4, 16, 2.5e-4, 12)


def spec(names=THROUGH):
    return StatsSpec(names=tuple(names), apertures=holes())


def exact_bound(names, grid, problem, field, tables):
    """The rounding bound of the exact rows' statistics, fixed before measuring.

    The far-field pass's own bound (``bound_for``) on the magnitudes with ``|M|``, plus
    what an error ``delta`` in each weight adds: the statistics of the magnitudes with
    ``|M| + delta`` less those with ``|M|``, exact for the linear spectrum and the
    bilinear on-axis pairing. ``delta`` bounds two transforms of ``n`` points that each
    form ``M`` from ``W``, ``gamma(4 log2 n + 16)`` of ``sum |W|`` over the pixel area,
    and the Bessel function's absolute error, ``5e-16`` (SEP 53 section 7), in each
    ``W(r) = 2 pi R J_1(R r) / r``.
    """
    exact = backend_spatial.exact_weights(tables, problem.grids)
    n_x, n_y = tables.k_x.size, tables.k_y.size
    step_x, step_y = float(tables.k_x[1]), float(tables.k_y[1])
    x = (np.arange(n_x) - n_x // 2) * (2 * np.pi / (n_x * step_x))
    y = (np.arange(n_y) - n_y // 2) * (2 * np.pi / (n_y * step_y))
    distance = np.hypot(x[None, :], y[:, None])
    inverse = np.where(distance > 0, 1 / np.where(distance > 0, distance, 1.0), 0.0)
    count = n_x * n_y
    delta = {}
    for index, weights in exact.items():
        radius = tables.half_widths[index] / np.where(
            tables.scale[index] > 0, tables.scale[index], np.inf
        )
        # sum_l |W(x_l)| <= pi R^2 + 2 pi R max|J_1| sum 1/r, with |J_1| <= 0.582.
        magnitude = math.pi * radius**2 + 2 * math.pi * radius * 0.582 * inverse.sum()
        bessel = 2 * math.pi * radius * 5e-16 * inverse.sum()
        per_bin = (gamma(4 * int(math.log2(count)) + 16) * magnitude + bessel) / (
            count * step_x * step_y
        )
        delta[index] = np.repeat(per_bin[:, None], count, axis=1) * (weights != 0).any(
            axis=1, keepdims=True
        )
    absolute = dataclasses.replace(tables, on_axis=np.abs(tables.on_axis) + 0j)
    plain = np.abs(field) + 0j

    def magnitudes(weights):
        return reference(
            (*names, "beam_spectrum"), grid, problem, plain, absolute, exact=weights
        )

    base = magnitudes({index: np.abs(weights) for index, weights in exact.items()})
    grown = magnitudes({index: np.abs(exact[index]) + delta[index] for index in exact})
    # The difference of two sums of magnitudes, which can round to a negative value
    # where delta is far below the sums' own rounding: its magnitude, beside the larger
    # sums' bound.
    return {
        name: bound_for(grown, problem, name) + np.abs(grown[name] - base[name])
        for name in names
    }


def native_pass(owner, problem, tables, *, nonlinear=False, z=0.0):
    """The native pass's two aperture statistics of the loaded state."""
    apertures, regions, exponent = session_module._aperture_payload(
        tables, problem.shape[-1]
    )
    packed = _testing.aperture_statistics(
        owner,
        COLLECTED | AMPLITUDE,
        apertures,
        exponent,
        regions,
        0.5 * EPS0 * C,
        nonlinear=nonlinear,
        z=z,
    )
    packed = np.asarray(packed).ravel()
    n_rows, n_omega = tables.n_apertures, problem.shape[-1]
    collected = packed[: n_rows * n_omega].reshape(n_rows, n_omega)
    axis = packed[n_rows * n_omega :].reshape(n_rows, n_omega)
    return {"aperture_spectrum": collected, "aperture_on_axis_spectrum": axis}


def built(kind, n_pol):
    grid = time_grid(kind)
    plane = space()
    field = random_field(plane, n_pol, grid)
    problem, run_request = problem_of(grid, plane, field, spec())
    tables = aperture_tables(spec(), problem.grids, problem.transform.geometry)
    assert tables is not None
    return grid, problem, run_request, field, tables


@pytest.mark.parametrize(("kind", "n_pol"), [("envelope", 1), ("field", 2)])
def test_the_native_exact_weights_match_the_reference(kind, n_pol):
    grid, problem, run_request, field, tables = built(kind, n_pol)
    held = field * problem.grids.active_mask
    owner = NativeBackend(problem, run_request, grid=grid)
    try:
        values = native_pass(load_native(owner, field), problem, tables)
    finally:
        owner.close()
    exact = backend_spatial.exact_weights(tables, problem.grids)
    expected = reference(THROUGH, grid, problem, held, tables, exact=exact)
    bounds = exact_bound(THROUGH, grid, problem, held, tables)
    for name in THROUGH:
        # Positive wherever anything is collected; a dead bin's values are both zero.
        assert np.all(bounds[name][expected[name] != 0] > 0)
        assert_within(
            values[name], expected[name], bounds[name], elementwise=True, what=name
        )
    # Every row collects: the exact rows read the table, the hard one its outline.
    assert np.all(np.max(values["aperture_spectrum"], axis=1) > 0)


def nonlinear_case():
    grid, problem, run_request, launch, tables = built("envelope", 1)
    later = random_field(space(), 1, grid, seed=11)
    mask = problem.grids.active_mask
    return grid, problem, run_request, launch, later, tables, mask


def reference_nonlinear(problem, launch, later, distance, *, sign=-1.0):
    """``N = E - exp(distance D) E0`` with the reference's separable operator."""
    linear, _ = separable_values(problem.linear.separable)
    return later + sign * np.exp(distance * linear) * launch


def test_the_native_nonlinear_part_matches_the_reference():
    grid, problem, run_request, launch, later, tables, mask = nonlinear_case()
    z0, distance = float(problem.initial.z), 3e-5
    owner = NativeBackend(problem, run_request, grid=grid)
    try:
        native = load_native(owner, launch)
        _testing.hold_launch(native, z0)
        load_native(owner, later)
        values = native_pass(native, problem, tables, nonlinear=True, z=z0 + distance)
    finally:
        owner.close()
    exact = backend_spatial.exact_weights(tables, problem.grids)
    part = reference_nonlinear(problem, launch * mask, later * mask, distance)
    expected = reference(THROUGH, grid, problem, part, tables, exact=exact)
    # The part's own error, a product and an exponential per element, is far inside
    # the pass's bound, which is formed from |E| + |U E0|.
    carried = np.abs(later * mask) + np.abs(
        reference_nonlinear(problem, launch * mask, 0 * later, distance, sign=1.0)
    )
    bounds = exact_bound(THROUGH, grid, problem, carried, tables)
    for name in THROUGH:
        assert_within(
            values[name], expected[name], bounds[name], elementwise=True, what=name
        )
    # Not vacuous: the launch added instead of subtracted lands outside the bound.
    wrong = reference(
        THROUGH,
        grid,
        problem,
        reference_nonlinear(problem, launch * mask, later * mask, distance, sign=1.0),
        tables,
        exact=exact,
    )
    assert np.any(
        np.abs(values["aperture_spectrum"] - wrong["aperture_spectrum"])
        > bounds["aperture_spectrum"]
    )


@pytest.mark.gpu
@pytest.mark.parametrize(("kind", "n_pol"), [("envelope", 1), ("field", 2)])
def test_device_exact_weights_match_the_reference(kind, n_pol):
    require_device()
    test_the_native_exact_weights_match_the_reference(kind, n_pol)


@pytest.mark.gpu
def test_a_device_nonlinear_part_matches_the_reference():
    require_device()
    test_the_native_nonlinear_part_matches_the_reference()


def kerr_run(backend, statistics):
    grid = time_grid("envelope")
    launch = SpatialPulse(
        GaussianPulse(wavelength=800e-9, fwhm=30e-15, energy=2e-6), 6e-5
    )
    return Simulation.from_free(
        grid_at(grid, 1e-4),
        FreeGrid(3e-4, 16, 3e-4, 16),
        SpatialMedium(),
        [KerrResponse(3e-23, thg=False)],
        launch,
        settings=SimulationSettings(
            controller=PIController(rtol=1e-6, atol=1e-14),
            save_planes=[5e-5, 1e-4],
            dz_max=2.5e-5,
            dz_init=2.5e-5,
            backend=backend,
            integrator=RungeKutta(),
            stats=statistics,
            spatial_absorber=False,
            boundary_check=None,
        ),
        noise=None,
    ).run(MemoryOutput())


@pytest.mark.filterwarnings("ignore::solprop.exceptions.BoundaryWarning")
def test_a_run_reduces_the_nonlinear_field_alike_on_both_backends():
    statistics = spec((*THROUGH, "beam_spectrum"))
    native, oracle = kerr_run("native", statistics), kerr_run("numpy_ref", statistics)
    for name in THROUGH:
        # At the launch N = E0 - E0, exactly zero on both backends.
        assert np.all(native[f"stats/{name}"][0] == 0.0)
        assert np.all(oracle[f"stats/{name}"][0] == 0.0)
        # Two runs of four matched steps: an accuracy envelope, as SEP 23's run test.
        scale = float(np.max(np.abs(oracle[f"stats/{name}"][-1])))
        assert scale > 0
        np.testing.assert_allclose(
            native[f"stats/{name}"][-1], oracle[f"stats/{name}"][-1], atol=1e-9 * scale
        )
    # The beam spectrum reduces E, and is lit at the launch.
    assert np.max(native["stats/beam_spectrum"][0]) > 0


def test_the_native_ledger_holds_the_launch_and_the_weights_to_the_byte():
    grid, problem, run_request, _, _ = built("envelope", 1)
    plane = space()
    live = int(np.sum(problem.grids.active_mask & (problem.grids.omega > 0)))
    owner = select("native", problem, run_request, grid=grid)
    try:
        ledger = owner.memory_ledger()
    finally:
        owner.close()
    assert ledger["far_field_launch"] == 16 * math.prod(problem.shape)
    # Two exact rows on the live bins, and the two index tables of the bins.
    assert ledger["far_field_exact_weights"] == (
        8 * plane.n_columns * 2 * live + 8 * (live + grid.n_omega)
    )
    batch = min(max(1, (64 << 20) // (16 * plane.n_columns)), 2 * live)
    assert ledger["far_field_exact_build"] == 16 * batch * plane.n_columns


def test_the_reference_ledger_names_the_launch_and_the_weights():
    grid, problem, run_request, _, _ = built("envelope", 1)
    plane = space()
    owner = select("numpy_ref", problem, run_request, grid=grid)
    try:
        ledger = owner.memory_ledger()
    finally:
        owner.close()
    assert ledger["far_field_launch"] == 16 * math.prod(problem.shape)
    # The reference holds two exact rows on every bin, zero off the live ones.
    assert ledger["far_field_exact_weights"] == 8 * 2 * grid.n_omega * plane.n_columns


@pytest.mark.filterwarnings("ignore::solprop.exceptions.BoundaryWarning")
def test_closing_the_reference_releases_its_exact_weights():
    # The reference forms the weights on the first plane that reads them; closing the
    # backend releases them, so a closed preparation held alive keeps no table.
    grid, problem, request = kerr_problem(spec())
    owner = select("numpy_ref", problem, request, grid=grid)
    # The held cache, reached through the reference's own workspace.
    reference_backend: Any = owner
    tables = reference_backend._workspace.statistics._far_field
    try:
        session_run(owner, problem, request, export=None)
        assert tables.held_exact_bytes > 0
    finally:
        owner.close()
    assert tables.held_exact_bytes == 0


def test_a_run_requests_tables_and_weights_are_formed_once():
    # A backend built for `energy` serving a run of exact holes forms that run's tables
    # and weights once, not at every plane (RunRequest.for_run).
    grid, problem, _ = kerr_problem(StatsSpec(names=("energy",)))
    tables = backend_spatial.FarFieldTables(problem, StatsSpec(names=("energy",)))
    statistics = spec()
    first, again = tables.for_spec(statistics), tables.for_spec(statistics)
    assert first is not None and first is again
    weights = tables.exact_for(first)
    assert weights and tables.exact_for(again) is weights
    assert tables.held_exact_bytes == sum(one.nbytes for one in weights.values())
    tables.close()
    assert tables.held_exact_bytes == 0
    del grid


def test_tables_no_longer_held_get_fresh_weights_and_no_tables_get_none():
    # A later spec replaces the cached one; tables formed for the earlier spec still get
    # their weights, formed afresh and equal, and a call without tables gets none.
    grid, problem, _ = kerr_problem(StatsSpec(names=("energy",)))
    tables = backend_spatial.FarFieldTables(problem, StatsSpec(names=("energy",)))
    first = tables.for_spec(spec())
    kept = tables.exact_for(first)
    assert kept and tables.for_spec(spec()) is not first
    fresh = tables.exact_for(first)
    assert fresh is not kept and fresh.keys() == kept.keys()
    for index, weights in kept.items():
        np.testing.assert_array_equal(fresh[index], weights)
    assert tables.exact_for(None) == {}
    del grid


def test_nonlinear_holes_without_the_nonlinear_field_are_refused():
    # The backend forms N from the launch it holds; a call that passes none for holes
    # that reduce N is a backend fault, refused by name rather than reducing E.
    grid, problem, _, field, tables = built("envelope", 1)
    with pytest.raises(BackendError, match="launch field"):
        backend_spatial.collect_spatial(
            spec(),
            grid,
            problem.transform,
            field,
            z=1e-4,
            flux=flux_of(problem.route),
            tables=tables,
            operator=problem.linear.separable,
            exact=backend_spatial.exact_weights(tables, problem.grids),
        )


def test_exact_rows_without_their_weights_are_refused():
    grid, problem, _, field, tables = built("envelope", 1)
    weights = backend_spatial.exact_weights(tables, problem.grids)
    with pytest.raises(OutputError, match="aperture 0 is exact"):
        reference(THROUGH, grid, problem, field, tables)
    short = {index: one[:, :-1] for index, one in weights.items()}
    with pytest.raises(OutputError, match="aperture 0 is exact"):
        reference(THROUGH, grid, problem, field, tables, exact=short)


@pytest.mark.parametrize("backend", ["native", "numpy_ref"])
def test_a_resume_is_refused_by_name(backend):
    grid, problem, run_request, field, _ = built("envelope", 1)
    owner = select(backend, problem, run_request, grid=grid)
    start = Start(field=field, z=float(problem.initial.z), resume=True)
    try:
        with (
            pytest.raises(BackendError, match="resumed run"),
            launched(owner, problem, run_request, start),
        ):
            pass
    finally:
        owner.close()


# ------------------------------------------------- review R3: gain and a zero launch


def small_holes():
    """One exact hole at the centre, inside the Nyquist limits of an 8 x 8 grid."""
    return ApertureSet(
        centres=[[0.0, 0.0]],
        diameters=[0.6e-3],
        distances=[DISTANCE],
        profile="exact",
        field="nonlinear",
    )


@pytest.mark.parametrize("backend", ["native", "numpy_ref"])
def test_an_overflowing_flow_from_a_zero_launch_is_refused(backend):
    # A zero launch in a gain medium: every step's state is finite, but the flow
    # carried from the launch overflows binary64 near cutoff; exp(inf) times zero is
    # NaN. Both backends refuse before publishing anything (R3 of the review).
    grid = time_grid("envelope")
    plane = FreeGrid(3e-4, 8, 3e-4, 8)
    statistics = StatsSpec(names=THROUGH, apertures=small_holes())
    zeros = np.zeros((plane.n_columns, 1, grid.n_omega), complex)
    simulation = Simulation.from_free(
        grid_at(grid, 1e-4),
        plane,
        SpatialMedium(1.5 - 0.95j),
        [],
        zeros,
        settings=SimulationSettings(
            controller=PIController(rtol=1e-6, atol=1e-14),
            save_planes=[1e-4],
            dz_max=1e-5,
            dz_init=1e-5,
            backend=backend,
            integrator=RungeKutta(),
            stats=statistics,
            spatial_absorber=False,
            boundary_check=None,
        ),
        noise=None,
    )
    with pytest.raises(BackendError, match="overflows binary64"):
        simulation.run(MemoryOutput())


# --------------------------------------- review R4: the run's request decides


def kerr_problem(statistics, energy=2e-6):
    grid = time_grid("envelope")
    launch = SpatialPulse(
        GaussianPulse(wavelength=800e-9, fwhm=30e-15, energy=energy), 6e-5
    )
    simulation = Simulation.from_free(
        grid_at(grid, 1e-4),
        FreeGrid(3e-4, 16, 3e-4, 16),
        SpatialMedium(),
        [KerrResponse(3e-23, thg=False)],
        launch,
        settings=SimulationSettings(
            controller=PIController(rtol=1e-6, atol=1e-14),
            save_planes=[5e-5, 1e-4],
            dz_max=2.5e-5,
            dz_init=2.5e-5,
            integrator=RungeKutta(),
            stats=statistics,
            spatial_absorber=False,
            boundary_check=None,
        ),
        noise=None,
    )
    return grid, simulation.translate(), simulation.run_request()


@pytest.mark.filterwarnings("ignore::solprop.exceptions.BoundaryWarning")
def test_a_beam_only_request_beside_nonlinear_holes_allocates_nothing():
    statistics = StatsSpec(names=("beam_spectrum",), apertures=holes())
    grid, problem, request = kerr_problem(statistics)
    beams = {}
    for backend in ("native", "numpy_ref"):
        owner = select(backend, problem, request, grid=grid)
        try:
            ledger = owner.memory_ledger()
            result = session_run(owner, problem, request, export=None)
            if backend == "numpy_ref":
                # Nor does the reference form the weights it would not read.
                reference_backend: Any = owner
                held = reference_backend._workspace.statistics._far_field
                assert held.held_exact_bytes == 0
        finally:
            owner.close()
        assert ledger["far_field_launch"] == 0
        assert ledger["far_field_exact_weights"] == 0
        beams[backend] = np.array(result.observations[-1].stats["beam_spectrum"])
    scale = float(np.max(beams["numpy_ref"]))
    # Two runs of four matched steps: an accuracy envelope, as SEP 23's run test.
    np.testing.assert_allclose(beams["native"], beams["numpy_ref"], atol=1e-9 * scale)


@pytest.mark.filterwarnings("ignore::solprop.exceptions.BoundaryWarning")
def test_a_run_may_ask_for_nonlinear_holes_its_backend_was_not_built_for():
    # A backend prepared for `energy` serves a run of nonlinear exact apertures
    # (RunRequest.for_run): the launch and the weights are taken at the run's start.
    grid, problem, request = kerr_problem(StatsSpec(names=("energy",)))
    run_request = request.for_run(stats=spec((*THROUGH, "beam_spectrum")))
    spectra = {}
    for backend in ("native", "numpy_ref"):
        owner = select(backend, problem, request, grid=grid)
        try:
            result = session_run(owner, problem, run_request, export=None)
            ledger = owner.memory_ledger()
        finally:
            owner.close()
        assert ledger["far_field_launch"] == 16 * math.prod(problem.shape)
        first, last = result.observations[0].stats, result.observations[-1].stats
        assert np.all(np.asarray(first["aperture_spectrum"]) == 0.0)
        spectra[backend] = np.asarray(last["aperture_spectrum"])
    scale = float(np.max(np.abs(spectra["numpy_ref"])))
    assert scale > 0
    np.testing.assert_allclose(
        spectra["native"], spectra["numpy_ref"], atol=1e-9 * scale
    )


# ------------------------------------------- review R5: the smallest even axes


def tiny_holes():
    """One exact hole small enough for a two-sample axis's Nyquist limit."""
    return ApertureSet(
        centres=[[0.0, 0.0]],
        diameters=[0.4e-3],
        distances=[DISTANCE],
        profile="exact",
        field="nonlinear",
    )


@pytest.mark.parametrize(("n_x", "n_y"), [(2, 8), (8, 2), (2, 2)])
def test_the_smallest_even_axes_agree_between_the_backends(n_x, n_y):
    grid = time_grid("envelope")
    plane = FreeGrid(3e-4, n_x, 3e-4, n_y)
    statistics = StatsSpec(names=THROUGH, apertures=tiny_holes())
    field = random_field(plane, 1, grid)
    problem, run_request = problem_of(grid, plane, field, statistics)
    tables = aperture_tables(statistics, problem.grids, problem.transform.geometry)
    assert tables is not None
    held = field * problem.grids.active_mask
    owner = NativeBackend(problem, run_request, grid=grid)
    try:
        values = native_pass(load_native(owner, field), problem, tables)
    finally:
        owner.close()
    exact = backend_spatial.exact_weights(tables, problem.grids)
    # The area identity on every live bin: the weights sum to the disc over the pixel.
    step_x, step_y = abs(float(tables.k_x[1])), abs(float(tables.k_y[1]))
    live = np.flatnonzero(problem.grids.active_mask & (tables.scale[0] > 0))
    radius = tables.half_widths[0] / tables.scale[0, live]
    np.testing.assert_allclose(
        exact[0][live].sum(axis=1), np.pi * radius**2 / (step_x * step_y), rtol=1e-13
    )
    expected = reference(THROUGH, grid, problem, held, tables, exact=exact)
    bounds = exact_bound(THROUGH, grid, problem, held, tables)
    for name in THROUGH:
        assert_within(
            values[name], expected[name], bounds[name], elementwise=True, what=name
        )


# ------------------------------- review R6: a propagated weak signal, independently


def disc_quadrature(part, geometry, centre, radius, omega):
    """Integrate a field's continuous spectrum over one disc, true admittance included.

    The spectrum is ``N(k) = sum_l n_l e^{-i k.x_l}`` over the real-space samples at the
    grid's centred positions; a polar rule of 64 Gauss-Legendre radii and 128 periodic
    trapezoid angles integrates ``eta |N|^2``, ``N`` and ``eta N`` with the vacuum
    admittance ``eta = sqrt(1 - (c k / omega)^2)`` evaluated at each node: no weight
    table and no admittance interpolated on the grid.

    - ``part``: one bin of the field, shape ``(n_x n_y, n_pol)``.
    - Returns: the energy integral (summed over polarisations), and the amplitude and
      closure integrals per polarisation.
    """
    n_x, n_y = geometry.shape
    k_x, k_y = geometry.spectral_axes
    step_x, step_y = abs(float(k_x[1])), abs(float(k_y[1]))
    x = (np.arange(n_x) - n_x // 2) * (2 * np.pi / (n_x * step_x))
    y = (np.arange(n_y) - n_y // 2) * (2 * np.pi / (n_y * step_y))
    samples = np.fft.ifft2(part.reshape(n_y, n_x, -1), axes=(0, 1))
    nodes, node_weights = np.polynomial.legendre.leggauss(64)
    rho = 0.5 * radius * (nodes + 1)
    angles = 2 * np.pi * np.arange(128) / 128
    kx = (centre[0] + rho[:, None] * np.cos(angles)[None, :]).ravel()
    ky = (centre[1] + rho[:, None] * np.sin(angles)[None, :]).ravel()
    spectrum = np.einsum(
        "pi,ijq,pj->pq",
        np.exp(-1j * np.outer(ky, y)),
        samples,
        np.exp(-1j * np.outer(kx, x)),
    )
    square = 1 - (kx**2 + ky**2) * (C / omega) ** 2
    eta = np.where(square > 0, np.sqrt(np.where(square > 0, square, 1.0)), 0.0)
    rule = np.repeat(0.5 * radius * node_weights * rho, angles.size) * (
        2 * np.pi / angles.size
    )
    energy = float(np.sum(rule[:, None] * eta[:, None] * np.abs(spectrum) ** 2))
    amplitude = np.sum(rule[:, None] * spectrum, axis=0)
    closure = np.sum(rule[:, None] * eta[:, None] * spectrum, axis=0)
    return energy, amplitude, closure


@pytest.mark.medium
@pytest.mark.filterwarnings("ignore::solprop.exceptions.BoundaryWarning")
def test_a_weak_propagated_signal_matches_its_disc_integrals():
    # R6 of the review. A weak Kerr signal, so that E and the carried launch nearly
    # cancel; N formed here from the exported fields, independently of the backend.
    # Each exact hole's two published statistics, the closure included, against the
    # disc integrals of N's continuous spectrum with the true admittance at every node,
    # as a fraction of that hole's trace peak.
    apertures = holes()
    statistics = StatsSpec(names=THROUGH, apertures=apertures)
    grid, problem, request = kerr_problem(statistics, energy=2e-8)
    owner = select("numpy_ref", problem, request, grid=grid)
    try:
        result = session_run(owner, problem, request)
    finally:
        owner.close()
    launch, plane = result.fields[0], result.fields[-1]
    observation = result.observations[-1]
    distance = observation.z - result.observations[0].z
    operator = problem.linear.separable
    geometry = problem.transform.geometry
    assert operator is not None and geometry is not None
    linear, _ = separable_values(operator)
    part = plane - np.exp(distance * linear) * launch
    # The signal is weak: N is under 1 % of the field it is taken from.
    assert np.max(np.abs(part)) < 1e-2 * np.max(np.abs(plane))
    tables = aperture_tables(statistics, problem.grids, geometry)
    assert tables is not None
    n_x, n_y = geometry.shape
    # Compact: the samples' share of energy a quarter of the box or more from the
    # origin on either axis, where an autocorrelation would begin to wrap; measured
    # near 7e-6.
    samples = np.fft.ifft2(part.reshape(n_y, n_x, -1), axes=(0, 1))
    outer = (np.abs(np.arange(n_y) - n_y // 2) >= n_y // 4)[:, None] | (
        np.abs(np.arange(n_x) - n_x // 2) >= n_x // 4
    )[None, :]
    total = np.sum(np.abs(samples) ** 2)
    assert np.sum(np.abs(samples[outer]) ** 2) < 1e-4 * total
    step = abs(float(tables.k_x[1])) * abs(float(tables.k_y[1]))
    columns = n_x * n_y
    conversion = 0.5 * EPS0 * C
    density = np.real(
        fourier.spectral_density(
            np.ones(grid.n_omega, complex), grid.dt, kind=grid.kind
        )
    )
    per_frequency = fourier.energy_weights(grid.n_omega, grid.dt, kind=grid.kind) / (
        grid.d_omega
    )
    weight = float(geometry.spectral_weights[0])
    live = np.flatnonzero(problem.grids.active_mask & (tables.scale[0] > 0))
    for row, kind in enumerate(apertures.row_profiles):
        if kind != "exact":
            continue
        collected = np.zeros(grid.n_omega)
        on_axis = np.zeros(grid.n_omega)
        for bin_index in live:
            scale = tables.scale[row, bin_index]
            energy, amplitude, closure = disc_quadrature(
                part[:, :, bin_index],
                geometry,
                (-tables.centres[row, 0] / scale, -tables.centres[row, 1] / scale),
                tables.half_widths[row] / scale,
                grid.omega[bin_index],
            )
            collected[bin_index] = (
                conversion * weight * density[bin_index] * (energy / step)
            )
            on_axis[bin_index] = (
                conversion
                * per_frequency[bin_index]
                * np.sum(np.real(amplitude * np.conj(closure)))
                / (columns * step) ** 2
            )
        for name, expected in (
            ("aperture_spectrum", collected),
            ("aperture_on_axis_spectrum", on_axis),
        ):
            published = np.asarray(observation.stats[name])[row]
            peak = float(np.max(np.abs(published)))
            assert peak > 0
            # A third of the 3e-5 application target, fixed for this test; measured
            # near 3e-7 of the peak (SEP 53 Part III).
            assert np.max(np.abs(published - expected)) < 1e-5 * peak, (name, row)
