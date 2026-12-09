# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Projecting a free-space run onto a modal guide's channels (SEP 57, V15)."""

import math

import numpy as np
import pytest
from benchmarks.guides import ScaledPermittivity

from oracles.graded_grid import Guide
from solprop.constants import C
from solprop.driver import SimulationSettings
from solprop.driver.simulation import Simulation
from solprop.exceptions import MaterialError, OutputError
from solprop.grid import EnvelopeGrid, RadialGrid
from solprop.linear import Frame
from solprop.modes import GradedIndexProvider, IndexMaterial, ModalGuide
from solprop.modes.graded_index import PowerLawPermittivity
from solprop.physdata import fused_silica
from solprop.processing import mode_amplitudes
from solprop.spatial import SpatialMedium
from solprop.transverse_profile import PowerLawProfile

pytestmark = pytest.mark.medium

RADIUS, CONTRAST = 26e-6, 0.0088
SPACE = RadialGrid(3 * RADIUS, 200)
GRID = EnvelopeGrid.from_limits(0.31e-3, 1064e-9, (1040e-9, 1090e-9), 1e-12)
SILICA = IndexMaterial(fused_silica())


@pytest.fixture(scope="module")
def guide():
    provider = GradedIndexProvider(
        permittivity=PowerLawPermittivity(SILICA, CONTRAST),
        exterior=ScaledPermittivity(SILICA, 1 - 2 * CONTRAST),
        radius=RADIUS,
        family="LP",
        count=4,
        elements=48,
        extent=3.0,
    )
    active = GRID.omega[GRID.active_mask]
    low, high = 0.99 * float(np.min(active)), 1.01 * float(np.max(active))
    return provider, ModalGuide.from_provider(
        provider,
        np.geomspace(low, high, 49),
        nodes=provider.node_rule(low, n_r=4, n_theta=2),
    )


def _launch(bins, orders):
    """The witness's bound modes on the run's grid, one per bin, at silica's index."""
    hankel = SPACE.hankel
    j1 = hankel.j1
    projection = hankel.forward_scale * (j1[:, None] / j1[None, :]) * hankel.matrix
    field = np.zeros((SPACE.n_r, 1, GRID.n_omega), dtype=complex)
    for index, order in zip(bins, orders, strict=True):
        omega = float(GRID.omega[index])
        k = float(np.sqrt(SILICA.permittivity(np.array([omega]))[0].real)) * omega / C
        witness = Guide("radial", k, RADIUS, CONTRAST, n_points=SPACE.n_r)
        _, vectors = witness.bound(order + 1)
        field[:, 0, index] = projection @ (vectors[:, order] * j1)
    return field


def test_a_launched_mode_projects_onto_its_own_channel(guide):
    """V15: one in its own channel, nothing in the others."""
    provider, modal = guide
    bins, orders = [0, 1, 2, 3], [0, 1, 2, 3]
    field = _launch(bins, orders)
    settings = SimulationSettings(
        save_planes=[GRID.length], backend="numpy_ref", boundary_check=None
    )
    medium = SpatialMedium(
        fused_silica(),
        profile=PowerLawProfile.from_provider(provider, GRID.omega[GRID.active_mask]),
    )
    output = Simulation.from_free(
        GRID,
        SPACE,
        medium,
        [],
        field,
        settings=settings,
        noise=None,
        absorber=False,
        frame=Frame(GRID.omega0, subtract_beta0=False, beta0=0.0, beta1=0.0),
    ).run()
    amplitudes = mode_amplitudes(output, modal, planes=[0, -1])
    hankel = SPACE.hankel
    for plane in (0, 1):
        for index, order in zip(bins, orders, strict=True):
            values = amplitudes[plane, :, 0, index]
            shares = np.abs(values) ** 2 / np.sum(np.abs(values) ** 2)
            # The witness's Hankel discretisation and the provider's 48 finite
            # elements solve the same scalar mode, which the quadrature of 4 radial
            # nodes an element integrates. Measured off the diagonal: 3e-7 (LP01) to
            # 6.5e-5 (LP03) of the power, before and after ten intervals.
            assert shares[order] > 1 - 2e-4
    del hankel
    # Off the active band nothing is projected.
    assert np.all(amplitudes[..., ~GRID.active_mask] == 0)


def test_from_provider_refuses_an_exterior_that_is_not_the_scaled_axis():
    provider = GradedIndexProvider(
        permittivity=PowerLawPermittivity(SILICA, CONTRAST),
        exterior=ScaledPermittivity(SILICA, 1 - 2.2 * CONTRAST),
        radius=RADIUS,
        family="LP",
        count=2,
        elements=16,
        extent=3.0,
    )
    with pytest.raises(MaterialError, match="exterior"):
        PowerLawProfile.from_provider(provider, np.array([GRID.omega0]))
    profile = PowerLawProfile.from_provider(
        GradedIndexProvider(
            permittivity=PowerLawPermittivity(SILICA, CONTRAST),
            exterior=ScaledPermittivity(SILICA, 1 - 2 * CONTRAST),
            radius=RADIUS,
            family="LP",
            count=2,
            elements=16,
            extent=3.0,
        ),
        np.array([GRID.omega0]),
    )
    assert (profile.contrast, profile.radius) == (CONTRAST, RADIUS)
    assert math.isfinite(profile.shortest_ray_period)


def test_mode_amplitudes_refuses_a_modal_run(guide):
    from solprop.output.memory import MemoryOutput  # noqa: PLC0415

    with pytest.raises((OutputError, AttributeError)):
        mode_amplitudes(MemoryOutput(), guide[1])
