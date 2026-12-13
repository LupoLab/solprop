# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Keep radial transforms on their fast paths: device BLAS and the retained spectrum."""

from __future__ import annotations

import math

import numpy as np
import pytest
from session_runs import load_native, native_trial
from solprop.backends.numpy_ref import NumpyRefBackend
from solprop.backends.session import ExecutionOptions
from solprop.grid import EnvelopeGrid, FieldGrid, RadialGrid
from solprop.nonlinear.responses import KerrResponse, PlasmaResponse
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.spatial import SpatialMedium
from solprop.stepper import PIController
from solprop.translate.assembly import assemble
from solprop.translate.ionisation import build_rate_table
from test_band_plasma import QuadraticRate

from solprop_native import NativeBackend, build_info
from solprop_native._core import _testing  # pyright: ignore[reportPrivateUsage]


@pytest.mark.parametrize(
    ("n_r", "n_pol", "chunk", "eligible"),
    [
        (256, 1, 256, True),
        (256, 1, 73, True),
        (256, 2, 256, False),
        (128, 1, 128, False),
    ],
)
def test_radial_short_envelope_uses_device_blas(
    n_r: int, n_pol: int, chunk: int, eligible: bool
) -> None:
    info = build_info()
    if info.device_backend == "none":
        pytest.skip("default device HYBRID dispatch qualification")
    if not info.tpl_blas_enabled:
        pytest.skip("device vendor BLAS is disabled")
    grid = EnvelopeGrid.from_limits(1e-4, 800e-9, (600e-9, 1.2e-6), 600e-15, thg=False)
    assert 256 <= grid.n_to < 1024
    space = RadialGrid(6e-4, n_r, collar_fraction=0)
    problem, run_request = assemble(
        grid,
        None,
        [],
        np.zeros((n_r, n_pol, grid.n_omega), dtype=complex),
        spatial_grid=space,
        medium=SpatialMedium(),
        controller=PIController(rtol=1e-8, atol=1e-16),
        save_planes=[1e-4],
        dz_init=1e-5,
        dz_max=1e-5,
    )
    options = ExecutionOptions(node_chunk=chunk)
    backend = NativeBackend(problem, run_request, grid=grid, options=options)
    try:
        metadata = backend.metadata()
        expected = "kokkosblas-tpl" if eligible else "custom"
        assert metadata["synthesis_provider"] == expected
        assert metadata["projection_provider"] == expected
        assert backend.memory_ledger()["radial_blas_buffers"] == 0
    finally:
        backend.close()


@pytest.mark.parametrize("n_r", [256, 512])
@pytest.mark.parametrize("chunk", [73, 156])
@pytest.mark.parametrize("family", ["analytic", "real", "envelope"])
def test_radial_partial_chunks_preserve_the_reference_source(
    n_r: int, chunk: int, family: str
) -> None:
    """Check both filament sizes, short tails and unchanged transform families."""
    grid = (
        EnvelopeGrid.from_limits(1e-4, 800e-9, (600e-9, 1.2e-6), 150e-15, thg=False)
        if family == "envelope"
        else FieldGrid.from_limits(1e-4, 800e-9, (600e-9, 1.2e-6), 150e-15)
    )
    space = RadialGrid(1e-3, n_r)
    start = SpatialPulse(
        GaussianPulse(wavelength=800e-9, fwhm=30e-15, energy=1e-6), 1e-4
    ).build(grid, space, medium=SpatialMedium())
    problem, run_request = assemble(
        grid,
        None,
        [KerrResponse(1e-22, thg=family == "real")],
        start,
        spatial_grid=space,
        medium=SpatialMedium(),
        controller=PIController(rtol=1e-8, atol=1e-14),
        save_planes=[1e-4],
        dz_max=1e-4,
        dz_init=1e-5,
        density=1.0,
    )
    options = ExecutionOptions(node_chunk=chunk)
    # The established radial source ladder: FFT depth and two length-n_r dot
    # products, with an absolute majorant for cancellation at dark bins.
    eps = np.finfo(float).eps
    bound = 16 * eps * math.ceil(math.log2(grid.n_to)) + 2 * (
        n_r * eps / (1 - n_r * eps)
    )
    assert bound > 0
    reference = NumpyRefBackend(problem, run_request, grid=grid, options=options)
    try:
        reference.workspace.load(
            np.ascontiguousarray(problem.initial.field0, dtype=complex),
            None,
            z=0.0,
            resume=False,
        )
        reference.workspace.hoist(0.0)  # pyright: ignore[reportPrivateUsage]
        expected = np.asarray(
            reference.workspace.nonlinear(  # pyright: ignore[reportPrivateUsage]
                reference.workspace.committed(),  # pyright: ignore[reportPrivateUsage]
                reference.workspace.stage_scalars(0.0, 0.0),  # pyright: ignore[reportPrivateUsage]
                np.ones(problem.shape, complex),
            )
        )
    finally:
        reference.close()
    backend = NativeBackend(problem, run_request, grid=grid, options=options)
    try:
        ledger = backend.memory_ledger()
        # An analytic field synthesises the retained spectrum, on a host and on a
        # device; the others keep their time-domain products.
        info = build_info()
        retained = family == "analytic"
        assert info.device_backend in {"none", "cuda", "hip"}
        assert (
            str(backend.metadata()["synthesis_provider"]).endswith(
                "-retained-interleaved-real"
            )
            == retained
        )
        assert (ledger["retained_synthesis"] > 0) == retained
        # Its projection mirrors it, with no modal time rows.
        assert (
            str(backend.metadata()["projection_provider"]).endswith(
                "-retained-interleaved-real"
            )
            == retained
        )
        assert (ledger["retained_projection"] > 0) == retained
        assert (ledger["projected"] == 0) == retained
        state = load_native(backend, problem.initial.field0)
        native_trial(backend, 0.0, 0.0)
        actual = np.asarray(_testing.stage_to_host(state, 0)).reshape(problem.shape)
        assert np.isfinite(actual).all()
        scale = float(np.max(np.abs(expected)))
        assert scale > 0
        np.testing.assert_allclose(actual, expected, rtol=0, atol=bound * scale)
        assert np.count_nonzero(actual[..., ~grid.active_mask]) == 0
        load_native(backend, np.zeros_like(problem.initial.field0))
        native_trial(backend, 0.0, 0.0)
        assert np.count_nonzero(_testing.stage_to_host(state, 0)) == 0
        assert backend.memory_ledger() == ledger
    finally:
        backend.close()


@pytest.mark.parametrize("plasma", [False, True])
def test_radial_field_projects_its_retained_bins_unless_a_plasma_holds_currents(
    plasma: bool,
) -> None:
    """A Kerr filament projects the retained bins; a field plasma keeps its own path.

    The plasma's currents already project after cropping (the held radial
    projection), so its stage takes the retained synthesis and refuses the retained
    projection, which would otherwise turn off unseen.
    """
    grid = FieldGrid.from_limits(1e-4, 800e-9, (600e-9, 1.2e-6), 150e-15)
    space = RadialGrid(1e-3, 32)
    start = SpatialPulse(
        GaussianPulse(wavelength=800e-9, fwhm=30e-15, energy=1e-6), 1e-4
    ).build(grid, space, medium=SpatialMedium())
    responses: list[KerrResponse | PlasmaResponse] = [KerrResponse(1e-22, thg=False)]
    if plasma:
        responses.append(
            PlasmaResponse("Ar", build_rate_table(QuadraticRate(), (1e3, 1e10)))
        )
    problem, run_request = assemble(
        grid,
        None,
        responses,
        start,
        spatial_grid=space,
        medium=SpatialMedium(),
        controller=PIController(rtol=1e-8, atol=1e-14),
        save_planes=[1e-4],
        dz_max=1e-4,
        dz_init=1e-5,
        density=1.0,
    )
    backend = NativeBackend(
        problem, run_request, grid=grid, options=ExecutionOptions(node_chunk=12)
    )
    try:
        metadata = backend.metadata()
        ledger = backend.memory_ledger()
        assert str(metadata["synthesis_provider"]).endswith(
            "-retained-interleaved-real"
        )
        assert ledger["retained_synthesis"] > 0
        assert (
            str(metadata["projection_provider"]).endswith("-retained-interleaved-real")
            != plasma
        )
        assert (ledger["retained_projection"] > 0) != plasma
        assert (ledger["projected"] > 0) == plasma
    finally:
        backend.close()
