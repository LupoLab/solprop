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

import numpy as np
import pytest

from backends.far_field_cases import bound_for, random_field, reference, time_grid
from backends.test_native_far_field import problem_of, require_device
from bounds import assert_within, gamma
from builders import grid_at
from sessions.runs import launched, load_native
from solprop.backends import select
from solprop.backends import spatial as backend_spatial
from solprop.backends.session import Start
from solprop.constants import EPS0, C
from solprop.driver import Simulation, SimulationSettings
from solprop.exceptions import BackendError
from solprop.grid import FreeGrid
from solprop.nonlinear.responses import KerrResponse
from solprop.output import MemoryOutput
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.spatial import SpatialMedium
from solprop.stats import ApertureSet, StatsSpec
from solprop.stepper import PIController, RungeKutta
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
    return {
        name: bound_for(base, problem, name) + (grown[name] - base[name])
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
