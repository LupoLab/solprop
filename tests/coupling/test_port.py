# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Input ports, bound launches and the same-basis model of ``couple`` (SEP 31)."""

import dataclasses

import numpy as np
import pytest

from legacy_geometry import LEGACY_GRID
from solprop.coupling import (
    CouplingLaunch,
    CouplingModel,
    FieldPlane,
    InputPort,
    PlaneBasis,
    PlaneGeometry,
    PlaneMetric,
    PlaneReference,
    ScalarModeBasis,
    basis_identity,
    couple,
    regrid,
)
from solprop.coupling.port import check_same_medium
from solprop.exceptions import CouplingError
from solprop.fourier import spectrum_to_internal, spectrum_to_optics
from solprop.grid import EnvelopeGrid, FieldGrid, LineGrid, RadialGrid
from solprop.pulses import GaussianPulse
from solprop.spatial import SpatialFlux, SpatialMedium

LIMITS = (600e-9, 1.2e-6)


def grid_of(trange=1e-12, limits=LIMITS):
    return EnvelopeGrid.from_limits(1.0, 800e-9, limits, trange, **LEGACY_GRID)


BASIS = PlaneBasis("modal", basis_identity("modal", {"modes": ["HE11"]}), ("HE11",))


def plane_of(grid=None, reference=None, metric=None):
    grid = grid_of() if grid is None else grid
    pulse = GaussianPulse(wavelength=800e-9, fwhm=30e-15, energy=1e-6)
    samples = spectrum_to_optics(pulse.build(grid), kind=grid.kind)
    samples[..., ~grid.active_mask] = 0.0
    return FieldPlane.from_samples(
        samples,
        grid,
        PlaneGeometry(0.02),
        exterior="zero",
        basis=BASIS,
        reference=PlaneReference(0.4, 3e-11) if reference is None else reference,
        metric=metric,
    )


def same_basis(plane, port):
    """Return the identity model's launch of a plane into a port."""
    return couple(plane, port, model=CouplingModel("same_basis")).launch


def port_of(grid=None, **changes):
    grid = grid_of() if grid is None else grid
    arguments = {
        "route": "modal",
        "grid": grid,
        "basis": BASIS,
        "shape": (1, 1, grid.n_omega),
        "geometry": PlaneGeometry(0.02),
        "frame": PlaneReference(0.1, 1e-11),
        "metric": PlaneMetric("identity"),
    }
    arguments.update(changes)
    return InputPort(**arguments)


def test_a_same_basis_launch_copies_the_field_and_inherits_the_delay():
    port = port_of()
    # The phase the port's frame accounts for is no part of the launch, and the
    # identity model copies the coefficients: an exact structural contract.
    level = plane_of(reference=PlaneReference(0.1, 3e-11))
    assert np.array_equal(same_basis(level, port).samples, level.samples)
    plane = plane_of()
    launch = same_basis(plane, port)
    # The rest goes into the samples, one unit factor: rounding of the product.
    np.testing.assert_allclose(
        launch.samples, plane.samples * np.exp(1j * (0.4 - 0.1)), rtol=1e-15
    )
    assert not launch.samples.flags.writeable
    assert launch.origin == PlaneReference(0.0, 3e-11 - 1e-11)
    assert np.array_equal(
        launch.internal(), spectrum_to_internal(launch.samples, kind="envelope")
    )
    record = launch.record()
    assert record["model"] == "same_basis"
    assert record["port"] == port.identity
    assert record["origin"] == launch.origin.record()
    assert "array(" not in repr(launch)
    assert port.accepts(port_of()) is None


def test_a_port_names_every_disagreement_with_another():
    port = port_of()
    other_basis = PlaneBasis("modal", basis_identity("modal", {"modes": ["HE12"]}))
    cases = {
        "basis": port_of(basis=other_basis),
        "lattice": port_of(grid_of(2e-12), shape=(1, 1, grid_of(2e-12).n_omega)),
        "side": port_of(geometry=PlaneGeometry(0.02, "after")),
        "enters at": port_of(geometry=PlaneGeometry(0.03)),
        "oriented": port_of(geometry=PlaneGeometry(0.02, x_axis=(0.0, 1.0, 0.0))),
        "metric": port_of(
            metric=PlaneMetric("dense", matrix=np.ones((1, 1, 512), complex))
        ),
    }
    for name, other in cases.items():
        refusal = port.accepts(other)
        assert refusal is not None and name in refusal, name


def test_same_basis_refuses_anything_but_the_identical_reference():
    plane = plane_of()
    other_basis = PlaneBasis("modal", basis_identity("modal", {"modes": ["HE12"]}))
    longer = grid_of(2e-12)
    cases = [
        (port_of(models=()), "not same_basis"),
        (port_of(basis=other_basis), "a coupling, not a relaunch"),
        (port_of(longer, shape=(1, 1, longer.n_omega)), "regrid it first"),
        (port_of(shape=(2, 1, 512)), "shape"),
        (port_of(geometry=PlaneGeometry(0.02, normal=(0.0, 1.0, 0.0))), "oriented"),
        (
            port_of(metric=PlaneMetric("dense", matrix=np.ones((1, 1, 512), complex))),
            "metric is identity",
        ),
    ]
    for port, match in cases:
        with pytest.raises(CouplingError, match=match):
            same_basis(plane, port)
    unknown = plane_of(metric=PlaneMetric("unknown", reason="no medium"))
    with pytest.raises(CouplingError, match="no medium"):
        same_basis(unknown, port_of())


def test_same_basis_refuses_light_the_receiving_band_would_remove():
    wide = grid_of(limits=(500e-9, 1.6e-6))
    plane = plane_of(wide)
    # The same lattice and a narrower requested band: the receiving run's hard mask
    # would remove light, and the relaunch refuses to do so silently.
    narrow = dataclasses.replace(
        wide, omega_collar=grid_of(limits=(780e-9, 820e-9)).omega_collar
    )
    with pytest.raises(CouplingError, match="outside the port's active band"):
        same_basis(plane, port_of(narrow))


def test_couple_refuses_light_off_the_plane_s_own_band():
    # The Gram says nothing of the guide where the plane's grid does not evaluate it,
    # and the receiving band would hold the light there.
    wide = grid_of(limits=(500e-9, 1.6e-6))
    narrow = dataclasses.replace(
        wide, omega_collar=grid_of(limits=(780e-9, 820e-9)).omega_collar
    )
    band = narrow.active_mask
    metric = PlaneMetric("dense", matrix=np.where(band, 1.0 + 0j, 0.0)[None, None])
    # The port's own phase, so that the samples are copied.
    plane = plane_of(wide, reference=PlaneReference(0.1, 3e-11))
    lit = dataclasses.replace(
        plane,
        grid=narrow,
        metric=metric,
        samples=np.where(wide.active_mask, plane.samples, 0.0),
    )
    port = port_of(wide, metric=metric)
    with pytest.raises(CouplingError, match="its own grid's active band"):
        same_basis(lit, port)
    # The message's way out.
    cropped, _ = regrid(lit, wide, crop_band=True)
    assert np.array_equal(
        same_basis(cropped, port).samples, np.where(band, lit.samples, 0.0)
    )
    kept = dataclasses.replace(lit, samples=np.where(band, plane.samples, 0.0))
    assert np.array_equal(same_basis(kept, port).samples, kept.samples)
    # Bare mode powers need no guide: they are measured alike in every bin.
    bare = dataclasses.replace(lit, metric=PlaneMetric("identity"))
    assert bare.energy() == pytest.approx(plane.energy(), rel=1e-12)
    launch = same_basis(bare, port_of(wide))
    assert np.array_equal(launch.samples, bare.samples)


def test_admittance_metrics_must_be_the_same_medium():
    grid = grid_of()
    gas = np.full((2, grid.n_omega), 1.0003 + 0j)

    def metric(admittance, scale=2.0):
        """Return a metric of two radial columns with unit weights."""
        return PlaneMetric(
            "admittance",
            admittance=admittance,
            weights=np.ones(2),
            scale=scale,
            space=RadialGrid(1e-4, 2),
        )

    port = port_of(metric=metric(gas))
    assert port.accepts(dataclasses.replace(port, metric=metric(gas.copy()))) is None
    for other in (metric(gas * 1.0001), metric(gas, scale=1.0)):
        assert port.accepts(dataclasses.replace(port, metric=other)) is not None


def test_ports_and_launches_refuse_malformed_parts():
    grid = grid_of()
    with pytest.raises(CouplingError, match="needs a radial basis"):
        port_of(route="radial")
    with pytest.raises(CouplingError, match="shape"):
        port_of(shape=(1, 1, 3))
    with pytest.raises(CouplingError, match="reference index"):
        port_of(reference_index=np.ones(3))
    with pytest.raises(CouplingError, match="entrance holds no shift"):
        port_of(geometry=PlaneGeometry(0.02, held=(0.0, -2e-5)))
    port = port_of(reference_index=np.ones(grid.n_omega))
    assert port.reference_index is not None and not port.reference_index.flags.writeable
    with pytest.raises(CouplingError, match="port's shape"):
        CouplingLaunch(
            port, np.zeros((2, 1, grid.n_omega), complex), PlaneReference(), "x", {}
        )


def test_a_port_s_profiles_describe_its_columns():
    grid = grid_of()
    profiles = ScalarModeBasis(
        "capillary",
        ("HE11", "HE12"),
        75e-6,
        np.array([2.405, 5.520]),
        np.zeros(2),
        np.array([[1.0, 0.0], [1.0, 0.0]]),
        np.ones((2, grid.n_omega)),
    )
    # Two profiles for a port of one column.
    with pytest.raises(CouplingError, match="one per mode"):
        port_of(profiles=profiles)


def test_a_port_s_channel_mask_is_its_columns_and_bins():
    """SEP 55: the mask is held read-only and read per bin; another shape is
    refused."""
    grid = grid_of()
    mask = np.zeros((1, grid.n_omega), dtype=bool)
    mask[0, grid.n_omega // 2 :] = True
    port = port_of(channel_mask=mask)
    assert port.channel_mask is not None and not port.channel_mask.flags.writeable
    assert port.present(0).tolist() == [False]
    assert port.present(grid.n_omega - 1).tolist() == [True]
    with pytest.raises(CouplingError, match=r"channel mask is \(n_modes, n_omega\)"):
        port_of(channel_mask=np.ones((2, grid.n_omega), dtype=bool))


def test_a_launch_of_unknown_metric_cannot_be_checked_for_its_medium():
    port = port_of()
    unknown = dataclasses.replace(
        port, metric=PlaneMetric("unknown", reason="the Gram was not at hand")
    )
    refusal = port.accepts(unknown)
    assert refusal is not None and "the Gram was not at hand" in refusal


def test_another_active_band_is_told_from_another_medium():
    first, second = (
        FieldGrid.from_limits(1e-3, 800e-9, (450e-9, longest), 400e-15)
        for longest in (0.9e-6, 1.6e-6)
    )
    line = LineGrid(1e-4, 16)
    metrics = [
        PlaneMetric.from_flux(SpatialFlux.resolve(grid, line, SpatialMedium(gas, 1.0)))
        for grid, gas in ((first, "Ar"), (second, "Ar"), (second, "Xe"))
    ]
    with pytest.raises(CouplingError, match=r"another active band .*regrid"):
        check_same_medium(metrics[0], metrics[1])
    with pytest.raises(CouplingError, match="a change of medium"):
        check_same_medium(metrics[0], metrics[2])
    dark = dataclasses.replace(
        metrics[0], admittance=np.zeros_like(metrics[0].admittance), flux=None
    )
    for pair in ((metrics[0], dark), (dark, metrics[0])):
        with pytest.raises(CouplingError):
            check_same_medium(*pair)


def test_metrics_of_another_shape_are_refused():
    two, three = (
        PlaneMetric("dense", matrix=np.repeat(np.eye(n)[:, :, None], 4, axis=2) + 0j)
        for n in (2, 3)
    )
    with pytest.raises(CouplingError, match="matrix differs from the port's"):
        check_same_medium(two, three)
