# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Projecting a free-space run onto a modal guide's channels (SEP 57, V15)."""

import dataclasses
import math

import numpy as np
import pytest
from benchmarks.guides import ScaledPermittivity

from oracles.graded_grid import Guide
from solprop.constants import C
from solprop.driver import SimulationSettings
from solprop.driver.simulation import Simulation
from solprop.exceptions import ChannelSupportWarning, MaterialError, OutputError
from solprop.grid import EnvelopeGrid, FreeGrid, RadialGrid
from solprop.linear import Frame
from solprop.modes import GradedIndexProvider, IndexMaterial, ModalGuide
from solprop.modes.graded_index import PowerLawPermittivity
from solprop.physdata import fused_silica
from solprop.processing import mode_amplitudes
from solprop.profiles import Linear
from solprop.spatial import SpatialMedium
from solprop.transverse_profile import PowerLawProfile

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


@pytest.mark.medium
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
    with pytest.raises(OutputError, match="from_provider"):
        mode_amplitudes(output, dataclasses.replace(modal, sampling=None))
    # A guide that drops its channels at their cut-off projects on their raised
    # supports: sampled out to 2.5 um, LP04 ends inside its span; over the run's band
    # every channel is bound, so LP01's light is still LP01's.
    active = GRID.omega[GRID.active_mask]
    low, high = 2 * math.pi * C / 2.5e-6, 1.01 * float(np.max(active))
    with pytest.warns(ChannelSupportWarning, match="LP0,4"):
        dropping = ModalGuide.from_provider(
            provider,
            np.geomspace(low, high, 129),
            nodes=provider.node_rule(low, n_r=4, n_theta=2),
            cutoff="drop",
        )
    assert dropping.sampling is not None
    assert dropping.sampling.partial
    values = mode_amplitudes(output, dropping, planes=[0])[0, :, 0, bins[0]]
    assert np.abs(values[0]) ** 2 / np.sum(np.abs(values) ** 2) > 1 - 2e-4


@pytest.mark.medium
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
    with pytest.raises(MaterialError, match="GradedIndexProvider"):
        PowerLawProfile.from_provider(object(), np.array([GRID.omega0]))  # pyright: ignore[reportArgumentType]
    moving = GradedIndexProvider(
        permittivity=PowerLawPermittivity(SILICA, CONTRAST),
        exterior=ScaledPermittivity(SILICA, 1 - 2 * CONTRAST),
        radius=Linear(RADIUS, 0.8 * RADIUS, 1e-3),
        family="LP",
        count=2,
        elements=16,
        extent=3.0,
    )
    with pytest.raises(MaterialError, match="varies along z"):
        PowerLawProfile.from_provider(moving, np.array([GRID.omega0]))


@pytest.mark.medium
def test_mode_amplitudes_refuses_a_modal_run(guide):
    from solprop.output.memory import MemoryOutput  # noqa: PLC0415

    with pytest.raises((OutputError, AttributeError)):
        mode_amplitudes(MemoryOutput(), guide[1])


@pytest.mark.medium
def test_propagation_constants_agree_with_the_modal_route_s_provider():
    """V9: the grid's mode constants against GradedIndexProvider, extrapolated.

    The provider's constants converge as the square of its element count (issue #980):
    at 192 and 384 elements, Richardson's step to infinite resolution and its change
    from the 96/192 step bound its residual. The grid run's constants are V3's.
    """
    from index_profile_cases import measured_rates, unframed  # noqa: PLC0415

    omega0 = 2 * math.pi * C / 1064e-9
    estimates = {}
    for elements in (96, 192, 384):
        provider = GradedIndexProvider(
            permittivity=PowerLawPermittivity(SILICA, CONTRAST),
            exterior=ScaledPermittivity(SILICA, 1 - 2 * CONTRAST),
            radius=RADIUS,
            family="LP",
            count=5,
            elements=elements,
            extent=3.0,
        )
        sample = provider.solve(
            omega0, 0.0, nodes=provider.node_rule(omega0, n_r=2, n_theta=2)
        )
        estimates[elements] = np.sort(-np.imag(np.diag(sample.generator)))[::-1]
    fine = (4 * estimates[384] - estimates[192]) / 3
    coarse = (4 * estimates[192] - estimates[96]) / 3
    residual = np.abs(fine - coarse)
    # The grid run, at the carrier bin of a grid centred on 1064 nm.
    grid = EnvelopeGrid.from_limits(0.31e-3, 1064e-9, (1040e-9, 1090e-9), 1e-12)
    bins, orders = [0] * 1, [0]
    rates = []
    for order in range(5):
        field = np.zeros((SPACE.n_r, 1, grid.n_omega), dtype=complex)
        hankel = SPACE.hankel
        j1 = hankel.j1
        projection = hankel.forward_scale * (j1[:, None] / j1[None, :]) * hankel.matrix
        k = float(np.sqrt(SILICA.permittivity(np.array([omega0]))[0].real)) * omega0 / C
        witness = Guide("radial", k, RADIUS, CONTRAST, n_points=SPACE.n_r)
        beta, vectors = witness.bound(order + 1)
        field[:, 0, 0] = projection @ (vectors[:, order] * j1)
        settings = SimulationSettings(
            save_planes=[grid.length],
            backend="numpy_ref",
            boundary_check=None,
            index_planes=31e-6,
        )
        output = Simulation.from_free(
            grid,
            SPACE,
            SpatialMedium(fused_silica(), profile=PowerLawProfile(CONTRAST, RADIUS)),
            [],
            field,
            settings=settings,
            noise=None,
            absorber=False,
            frame=unframed(grid),
        ).run()
        guides = [(witness, beta, vectors)]
        rates.append(measured_rates(output, [0], guides, [order], grid.length)[0])
    del bins, orders
    rates = np.array(rates)
    # Spacings from LP01, which drop the common offset of the medium's index: the
    # provider's extrapolated spacings and the grid's agree within the lattice's
    # error at 31 um (under 0.35 rad/m, V3) and the extrapolation's residual.
    difference = (rates - rates[0]) - (fine - fine[0])
    assert np.all(np.abs(difference) < 0.35 + residual + residual[0])
    # Non-vacuity: the provider at 96 elements alone is off by more than this.
    assert np.max(np.abs((estimates[96] - estimates[96][0]) - (fine - fine[0]))) > 1.0


@pytest.mark.slow
# The grid's active band reaches 4.3 um, where silica absorbs and the lossless solve
# warns; the run's light is at 2.1 um, where the law is transparent.
@pytest.mark.filterwarnings("ignore::solprop.exceptions.MaterialRangeWarning")
# LP0,3 and LP0,4 end at their limits inside the band, as cutoff="drop" carries them;
# the launch's 2.1 um is above both.
@pytest.mark.filterwarnings("ignore::solprop.exceptions.ChannelSupportWarning")
def test_light_beyond_cut_off_leaves_and_the_bound_share_stays():
    """V11: a wide launch at 2.1 um, where the guide holds four radial modes.

    The radiated part leaves the core's neighbourhood; the energy left within three
    core radii falls to the launch's share in the bound modes, and the channels'
    amplitudes from ``mode_amplitudes`` do not change. Measured over 2 mm: the share
    0.98721 (the witness's bound modes), the energy inside 0.98873 and still falling,
    the channel powers constant to 0.5 % (LP04 nearest its cut-off).
    """
    from index_profile_cases import unframed  # noqa: PLC0415
    from solprop.stats import StatsSpec  # noqa: PLC0415
    from solprop.stepper import LowStorageRungeKutta  # noqa: PLC0415

    length = 2e-3
    grid = EnvelopeGrid.from_limits(length, 2.1e-6, (2.05e-6, 2.15e-6), 1e-12)
    space = RadialGrid(300e-6, 400)
    radii = np.asarray(space.r)
    field = np.zeros((space.n_r, 1, grid.n_omega), complex)
    field[:, 0, 0] = space.hankel.forward(np.exp(-((radii / 20e-6) ** 2)))
    provider = GradedIndexProvider(
        permittivity=PowerLawPermittivity(SILICA, CONTRAST),
        exterior=ScaledPermittivity(SILICA, 1 - 2 * CONTRAST),
        radius=RADIUS,
        family="LP",
        count=4,
        elements=64,
        extent=3.0,
    )
    active = grid.omega[grid.active_mask]
    low, high = 0.99 * float(np.min(active)), 1.01 * float(np.max(active))
    guide = ModalGuide.from_provider(
        provider,
        np.geomspace(low, high, 129),
        nodes=provider.node_rule(low, n_r=4, n_theta=2),
    )
    settings = SimulationSettings(
        save_planes=[length],
        backend="numpy_ref",
        boundary_check=None,
        integrator=LowStorageRungeKutta(),
        # The width statistics refuse the radiated tails' signed flux (issue #988);
        # the energies are read from the planes here.
        stats=StatsSpec(names=()),
    )
    output = Simulation.from_free(
        grid,
        space,
        SpatialMedium(fused_silica(), profile=PowerLawProfile(CONTRAST, RADIUS)),
        [],
        field,
        settings=settings,
        noise=None,
        absorber=False,
        frame=unframed(grid),
    ).run()
    hankel = space.hankel
    j1 = hankel.j1
    inverse = np.linalg.inv(
        hankel.forward_scale * (j1[:, None] / j1[None, :]) * hankel.matrix
    )
    inside = radii < 3 * RADIUS
    weights = space.radial_weights

    def energies(plane):
        values = np.abs(inverse @ output.plane_field(plane, convention="fft")[:, 0, 0])
        return float(np.sum((weights * values**2)[inside])), float(
            np.sum(weights * values**2)
        )

    start, end = energies(0), energies(-1)
    k = float(np.sqrt(SILICA.permittivity(grid.omega[:1])[0].real)) * grid.omega[0] / C
    witness = Guide("radial", k, RADIUS, CONTRAST, n_points=400, extent=300 / 26)
    values, vectors = witness.one_way()
    bound = values > k**2 * (1 - 2 * CONTRAST)
    launch = (inverse @ output.plane_field(0, convention="fft")[:, 0, 0]) / j1
    share = float(
        np.sum(np.abs(vectors[:, bound].T @ launch) ** 2) / np.vdot(launch, launch).real
    )
    assert int(bound.sum()) == 4
    # What leaves is the light beyond cut-off; what has not left yet is within 3e-3.
    assert share <= end[0] / start[1] < share + 3e-3
    assert end[0] / start[1] < 0.995
    amplitudes = mode_amplitudes(output, guide, planes=[0, -1])
    powers = np.abs(amplitudes[:, :, 0, 0]) ** 2
    assert np.max(np.abs(powers[1] / powers[0] - 1)) < 1e-2


def test_the_cartesian_node_basis_is_exact_at_the_grid_s_own_points():
    """A plane's columns, raw DFT ordered and x fastest, evaluated at its points."""
    from solprop.processing.modal import _node_basis  # noqa: PLC0415

    space = FreeGrid(20e-6, 8, 15e-6, 6)
    rng = np.random.default_rng(7)
    values = rng.normal(size=(6, 8)) + 1j * rng.normal(size=(6, 8))
    columns = np.fft.fft2(values).reshape(-1)
    spatial = {
        "kind": "free",
        "axes": [np.asarray(space.x), np.asarray(space.y)],
        "spectral_axes": [np.asarray(space.k_x), np.asarray(space.k_y)],
    }
    x, y = np.meshgrid(space.x, space.y)
    points = np.column_stack([x.reshape(-1), y.reshape(-1)])
    np.testing.assert_allclose(
        _node_basis(spatial, points) @ columns, values.reshape(-1), atol=1e-12
    )
