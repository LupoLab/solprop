# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The field plane, its references, geometry, metric and identities (SEP 31)."""

import dataclasses
import math

import numpy as np
import pytest
from numpy.testing import assert_allclose

from solprop.constants import C
from solprop.coupling import (
    FieldPlane,
    FreeSpace,
    NodalField,
    PlaneBasis,
    PlaneGeometry,
    PlaneMetric,
    PlaneProvenance,
    PlaneReference,
    ScalarModeBasis,
    basis_identity,
    lattice_identity,
    modal_basis_identity,
    reference_at,
    regrid,
    space_record,
    transport,
)
from solprop.coupling.plane import finite_copy, light_in_another_medium
from solprop.exceptions import CouplingError
from solprop.fourier import spectrum_to_optics
from solprop.grid import EnvelopeGrid, FieldGrid, FreeGrid, LineGrid, RadialGrid
from solprop.modes import MarcatiliMode
from solprop.output.serialisation import serialise
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.spatial import SpatialFlux, SpatialMedium, spatial_energy

EPS = np.finfo(float).eps


def envelope_grid(trange=1e-12):
    return EnvelopeGrid.from_limits(1.0, 800e-9, (600e-9, 1.2e-6), trange)


def modal_plane(grid=None, **changes):
    grid = envelope_grid() if grid is None else grid
    pulse = GaussianPulse(wavelength=800e-9, fwhm=30e-15, energy=1e-6)
    samples = spectrum_to_optics(pulse.build(grid), kind=grid.kind)
    basis = PlaneBasis("modal", basis_identity("modal", {"modes": ["test"]}))
    return FieldPlane.from_samples(
        samples, grid, PlaneGeometry(0.0), exterior="zero", basis=basis, **changes
    )


def test_a_plane_s_geometry_is_right_handed():
    geometry = PlaneGeometry(0.1, normal=(1.0, 0.0, 0.0), x_axis=(0.0, 1.0, 0.0))
    assert geometry.y_axis == (0.0, 0.0, 1.0)
    assert geometry.oriented_as(geometry)
    assert not geometry.oriented_as(PlaneGeometry(0.1))


def test_a_held_shift_is_part_of_where_a_plane_s_beam_is():
    centred, held = PlaneGeometry(0.1), PlaneGeometry(0.1, held=(2e-4, 0))
    assert centred.held == (0.0, 0.0)
    assert held.held == (2e-4, 0.0) and isinstance(held.held[1], float)
    assert held.oriented_as(PlaneGeometry(0.2, held=(2e-4, 0.0)))
    assert not held.oriented_as(centred)
    assert not centred.oriented_as(PlaneGeometry(0.1, held=(0.0, 1e-9)))


@pytest.mark.parametrize(
    "changes",
    [
        {"normal": (0.0, 0.0, 2.0)},
        {"x_axis": (0.0, 0.0, 1.0)},
        {"z": float("nan")},
        {"held": (0.0, float("inf"))},
    ],
)
def test_a_plane_s_geometry_refuses_what_is_not_a_frame(changes):
    arguments = {"z": 0.0, **changes}
    with pytest.raises(CouplingError):
        PlaneGeometry(**arguments)


@pytest.mark.parametrize("held", [(1e-4,), (1e-4, 0.0, 0.0), 1e-4])
def test_a_held_shift_is_two_lengths(held):
    # Past the annotation, which the session checks at the call.
    geometry = PlaneGeometry(0.0)
    object.__setattr__(geometry, "held", held)
    with pytest.raises(CouplingError, match="held shift"):
        geometry.__post_init__()


def test_a_plane_s_description_shows_a_held_shift():
    plane = modal_plane()
    assert "held" not in repr(plane)
    geometry = PlaneGeometry(0.0, held=(1.858e-4, -2e-5))
    shifted = dataclasses.replace(plane, geometry=geometry)
    assert "z=0 m, held (+185.8, -20) µm," in repr(shifted)


def test_a_reference_composes_and_keeps_only_shared_calibrations():
    one = PlaneReference(0.5, 2e-12)
    two = PlaneReference(0.25, 1e-12, ("delay",))
    assert two.clock() == PlaneReference(0.0, 1e-12, ("delay",))
    difference = one.minus(two)
    assert (difference.phase, difference.delay) == (0.25, 1e-12)
    assert difference.calibrated == ("delay",)
    assert one.plus(two).calibrated == ("delay",)
    assert PlaneReference.from_record(one.record()) == one
    omega = np.array([0.0, 2e15])
    # One exponential of a product of two doubles: a few rounding errors.
    assert_allclose(
        one.factor(omega), np.exp(1j * (0.5 + omega * 2e-12)), rtol=8 * EPS, atol=0
    )


@pytest.mark.parametrize("arguments", [(float("inf"), 0.0), (0.0, float("nan"))])
def test_a_reference_refuses_nonfinite_values(arguments):
    with pytest.raises(CouplingError):
        PlaneReference(*arguments)


def test_the_persisted_record_rebuilds_the_reference():
    frame = {
        "frequency_origin": 2e15,
        "phase": {"breakpoints": [0.0, 1.0], "coefficients": [[0.5, 0.5]]},
        "delay": {"breakpoints": [0.0, 1.0], "coefficients": [[1e-9, 1e-9]]},
    }
    record = {"origin": PlaneReference(0.1, 1e-12).record(), "frame": frame}
    # On [0, 1] the series 0.5 (T0 + T1) is z, so Phi0(z) = z and T(z) = 2e-9 z.
    reference = reference_at(record, 0.5)
    assert reference.delay == pytest.approx(1e-12 + 1e-9, rel=1e-15)
    assert reference.phase == pytest.approx(0.1 + 0.5 - 2e15 * 1e-9, rel=1e-14)
    assert reference.calibrated == ("phase", "delay")
    unknown = reference_at({"origin": record["origin"], "frame": None}, 0.5)
    assert unknown.calibrated == ()
    with pytest.raises(CouplingError, match="outside the frame record"):
        reference_at(record, 1.5)


def test_a_plane_owns_read_only_samples():
    grid = envelope_grid()
    pulse = GaussianPulse(wavelength=800e-9, fwhm=30e-15, energy=1e-6)
    samples = spectrum_to_optics(pulse.build(grid), kind=grid.kind)
    basis = PlaneBasis("modal", basis_identity("modal", {"modes": ["test"]}))
    plane = FieldPlane.from_samples(
        samples, grid, PlaneGeometry(0.0), exterior="zero", basis=basis
    )
    assert not plane.samples.flags.writeable
    before = plane.samples.copy()
    samples[...] = 0.0
    # An exact structural contract: the plane is a copy, untouched by its source.
    assert np.array_equal(plane.samples, before)
    with pytest.raises(ValueError, match="read-only"):
        plane.samples[0, 0, 0] = 1.0
    assert "array(" not in repr(plane)


def test_a_modal_plane_measures_its_energy_with_the_identity_metric():
    plane = modal_plane()
    # Parseval on 512 bins: a sum of squares, rounding of order n EPS.
    assert plane.energy() == pytest.approx(1e-6, rel=1e-12)
    # A mode's power has no axial share to leave out.
    assert plane.component_energy() == plane.energy()
    dense = modal_plane(
        metric=PlaneMetric(
            "dense", matrix=np.ones((1, 1, plane.grid.n_omega), dtype=complex)
        )
    )
    assert dense.energy() == pytest.approx(plane.energy(), rel=1e-14)


def test_a_plane_refuses_inconsistent_parts():
    plane = modal_plane()
    with pytest.raises(CouplingError, match="samples have shape"):
        FieldPlane(
            "modal",
            plane.samples[..., :-1],
            plane.grid,
            plane.units,
            plane.basis,
            plane.reference,
            plane.geometry,
            plane.metric,
        )
    with pytest.raises(CouplingError, match="needs a radial basis"):
        FieldPlane(
            "radial",
            plane.samples,
            plane.grid,
            plane.units,
            plane.basis,
            plane.reference,
            plane.geometry,
            plane.metric,
        )
    with pytest.raises(CouplingError, match="not known"):
        modal_plane(reference=PlaneReference(calibrated=("delay",))).absolute()


@pytest.mark.parametrize(
    ("kind", "arguments", "match"),
    [
        ("dense", {}, "carries"),
        ("identity", {"weights": np.ones(2)}, "carries"),
        # A spatial metric without its grid is refused, never read without E_z.
        (
            "admittance",
            {"admittance": np.ones((2, 3), complex), "weights": np.ones(2)},
            "'space'",
        ),
        ("unknown", {}, "says why"),
    ],
)
def test_a_metric_carries_exactly_what_its_kind_names(kind, arguments, match):
    with pytest.raises(CouplingError, match=match):
        PlaneMetric(kind, **arguments)  # pyright: ignore[reportArgumentType] - refused


def test_an_unknown_metric_measures_nothing():
    plane = modal_plane(metric=PlaneMetric("unknown", reason="not at hand"))
    with pytest.raises(CouplingError, match="not at hand"):
        plane.energy()


@pytest.mark.parametrize(
    "space", [RadialGrid(4e-4, 48), FreeGrid(3e-4, 32, 3e-4, 32)], ids=["radial", "xy"]
)
@pytest.mark.parametrize("kind", ["field", "envelope"])
def test_a_beam_plane_carries_its_physical_energy_and_node_round_trip(space, kind):
    constructor = FieldGrid if kind == "field" else EnvelopeGrid
    grid = constructor.from_limits(1e-3, 800e-9, (600e-9, 1.2e-6), 150e-15)
    medium = SpatialMedium("Ar", 1.0)
    beam = SpatialPulse(
        GaussianPulse(wavelength=800e-9, fwhm=30e-15, energy=3e-9), 6e-5
    )
    plane = FieldPlane.from_pulse(
        beam, grid, PlaneGeometry(0.0), space=space, medium=medium
    )
    flux = SpatialFlux.resolve(grid, space, medium)
    built = beam.build(grid, space, medium=medium)
    # The same weighted sum of squares as spatial_energy, in another order.
    assert plane.energy() == pytest.approx(spatial_energy(built, flux), rel=1e-12)
    # The requested energy is the physical flux through the plane (SEP 34).
    assert plane.energy() == pytest.approx(3e-9, rel=1e-9)
    assert plane.units == ("V m" if isinstance(space, RadialGrid) else "V/m")
    nodes = plane.node_spectra()
    again = FieldPlane.from_samples(
        nodes, grid, PlaneGeometry(0.0), exterior="zero", space=space, medium=medium
    )
    # A transform and its inverse: the QDHT and FFT are well conditioned, so the round
    # trip is a few hundred roundings of the largest sample.
    scale = float(np.max(np.abs(plane.samples)))
    assert_allclose(again.samples, plane.samples, rtol=0, atol=1e3 * EPS * scale)
    assert again.basis.identity == plane.basis.identity


def test_from_samples_refuses_ambiguous_or_incomplete_declarations():
    grid = envelope_grid()
    space = RadialGrid(4e-4, 16)
    values = np.zeros((16, 1, grid.n_omega), complex)
    basis = PlaneBasis("modal", basis_identity("modal", {"modes": []}))
    geometry = PlaneGeometry(0.0)
    with pytest.raises(CouplingError, match="space or coefficients"):
        FieldPlane.from_samples(values, grid, geometry, exterior="zero")
    with pytest.raises(CouplingError, match="medium"):
        FieldPlane.from_samples(values, grid, geometry, exterior="zero", space=space)
    with pytest.raises(CouplingError, match="16 nodes"):
        FieldPlane.from_samples(
            values[:4],
            grid,
            geometry,
            exterior="zero",
            space=space,
            medium=SpatialMedium(),
        )
    radial = PlaneBasis.of_space(space)
    with pytest.raises(CouplingError, match="modal basis"):
        FieldPlane.from_samples(values, grid, geometry, exterior="zero", basis=radial)
    with pytest.raises(CouplingError, match="from_pulse takes"):
        FieldPlane.from_pulse(
            object(), grid, geometry, space=space, medium=SpatialMedium()
        )
    assert basis.labels == ()


def test_the_record_of_a_grid_is_the_record_a_file_keeps():
    for space in (
        RadialGrid(1e-3, 64),
        FreeGrid(1e-3, 32, 2e-3, 16),
        LineGrid(1e-3, 64),
    ):
        assert space_record(space) == serialise(space)
    with pytest.raises(CouplingError, match="planar"):
        from solprop.modes.slab import PlanarGrid  # noqa: PLC0415

        space_record(object.__new__(PlanarGrid))


def test_a_lattice_is_its_samples_not_its_band_or_length():
    one = EnvelopeGrid.from_limits(1.0, 800e-9, (600e-9, 1.2e-6), 1e-12)
    longer = EnvelopeGrid.from_limits(5.0, 800e-9, (600e-9, 1.2e-6), 1e-12)
    wider = EnvelopeGrid.from_limits(1.0, 800e-9, (500e-9, 1.2e-6), 1e-12)
    assert lattice_identity(one) == lattice_identity(longer)
    assert lattice_identity(one) != lattice_identity(wider)
    assert lattice_identity(one) != lattice_identity(envelope_grid(2e-12))


def test_a_mode_set_s_basis_is_its_value_at_the_plane():
    grid = envelope_grid()
    short = [MarcatiliMode(75e-6, "He", 1.0)]
    same = [MarcatiliMode(75e-6, "He", 1.0)]
    wider = [MarcatiliMode(80e-6, "He", 1.0)]
    assert modal_basis_identity(short, grid, 0.0) == modal_basis_identity(
        same, grid, 0.3
    )
    assert modal_basis_identity(short, grid, 0.0) != modal_basis_identity(
        wider, grid, 0.0
    )


def test_a_run_s_basis_is_derived_from_its_kind_and_what_is_at_hand():
    """One derivation for a plane read from a file and a live simulation's port.

    A spatial basis is its grid, a general one the reference its modal record names,
    an ordinary mode set's its value at the plane -- unknown without the modes -- and
    a planar one has none.
    """
    grid = envelope_grid()
    space = RadialGrid(1e-3, 64)
    assert PlaneBasis.of_run("radial", space=space).identity == (
        PlaneBasis.of_space(space).identity
    )
    assert PlaneBasis.of_run("free", space=FreeGrid(1e-3, 8, 1e-3, 8)).kind == (
        "cartesian"
    )
    with pytest.raises(CouplingError, match="transverse grid"):
        PlaneBasis.of_run("radial")
    planar = PlaneBasis.of_run("slab", labels=("TE0",))
    assert (planar.kind, planar.identity, planar.labels) == ("planar", None, ("TE0",))
    record = {"channels": [{"n": 1}], "tables": {"z": 1}, "guide": {"g": 2}}
    general = PlaneBasis.of_run(
        "multimode",
        modal={"basis": "general_modal", **record, "metric": {"kind": "identity"}},
    )
    expected = {**record, "metric": {"kind": "identity", "gauge_id": None}}
    assert general.kind == "general_modal"
    assert general.identity == basis_identity("general_modal", expected)
    modes = [MarcatiliMode(75e-6, "He", 1.0)]
    known = PlaneBasis.of_run("mode_averaged", modes=modes, grid=grid, z=0.1)
    assert known.kind == "modal"
    assert known.identity == modal_basis_identity(modes, grid, 0.1)
    unknown = PlaneBasis.of_run("multimode", modal={"basis": "capillary HE_1m"})
    assert (unknown.kind, unknown.identity) == ("modal", None)
    # A mode set costly to rebuild is rebuilt when the identity is first read, once.
    calls: list[int] = []

    def rebuilt(found=modes):
        calls.append(1)
        return found

    deferred = PlaneBasis.of_run("multimode", modes=rebuilt, grid=grid, z=0.1)
    assert deferred.kind == "modal" and calls == []
    assert deferred.identity == known.identity
    assert deferred.identity == known.identity and calls == [1]
    nothing = PlaneBasis.of_run("multimode", modes=lambda: None, grid=grid)
    assert nothing.identity is None


def test_provenance_appends_its_history():
    provenance = PlaneProvenance("abc").then("one").then("two")
    assert provenance.history == ("one", "two")
    assert provenance.record()["source"] == "abc"


def test_a_basis_identity_is_a_digest():
    with pytest.raises(CouplingError, match="SHA-256"):
        PlaneBasis("modal", "short")
    assert PlaneBasis("modal", None).identity is None  # not known: matches no port
    with pytest.raises(CouplingError, match="transverse grid"):
        PlaneBasis("radial", basis_identity("radial", {}))


def test_a_nodal_field_owns_finite_copies_of_matching_shapes():
    n_omega = 4
    nodes, weights = np.zeros((2, 2)), np.ones(2)
    electric = np.ones((2, 3, n_omega), complex)
    nodal = NodalField(nodes, weights, electric)
    assert nodal.magnetic is None and not nodal.electric.flags.writeable
    with pytest.raises(CouplingError, match="nodes must be finite"):
        NodalField(np.full((2, 2), np.nan), weights, electric)
    # A magnetic field of another shape is refused at the boundary; under the test
    # session's runtime annotation checks it never reaches it, so the helper is
    # asked directly.
    with pytest.raises(CouplingError, match="magnetic has shape"):
        finite_copy(electric[..., :-1], np.complex128, "magnetic", electric.shape)


def test_a_metric_of_another_plane_s_shape_measures_nothing():
    plane = modal_plane()
    n_omega = plane.grid.n_omega
    dense = PlaneMetric("dense", matrix=np.ones((2, 2, n_omega), complex))
    with pytest.raises(CouplingError, match="metric shape"):
        dense.spectral_energy(plane.samples, plane.grid)
    admittance = PlaneMetric(
        "admittance",
        admittance=np.ones((2, n_omega), complex),
        weights=np.ones(2),
        scale=1.0,
        space=RadialGrid(1e-4, 2),
    )
    with pytest.raises(CouplingError, match="admittance shape"):
        admittance.spectral_energy(plane.samples, plane.grid)


def test_scalar_profiles_describe_the_columns_of_a_modal_plane():
    plane = modal_plane()
    profiles = ScalarModeBasis(
        "capillary",
        ("HE11", "HE12"),
        75e-6,
        np.array([2.405, 5.520]),
        np.zeros(2),
        np.array([[1.0, 0.0], [1.0, 0.0]]),
        np.ones((2, plane.grid.n_omega)),
    )
    # Two profiles for a plane of one column.
    with pytest.raises(CouplingError, match="scalar profiles"):
        modal_plane(profiles=profiles)


def test_a_modal_plane_has_no_node_samples():
    with pytest.raises(CouplingError, match="no node samples"):
        modal_plane().node_spectra()


def _two_waves(weak, *, cosine=1e-3, column=8):
    """A wave along the normal, and a weak p wave near grazing in another bin.

    - ``weak``: the squares of the p wave's samples, of the normal wave's.
    - ``column``: the p wave's; 8 has the `cosine` in the medium of index 1.5.
    - Returns: the samples, their grid, and the metrics of a medium of index 1.5 and of
      one that differs from it in the p wave's bin alone, where its index is 1.4.
    """
    grid = envelope_grid(2e-13)
    normal, oblique = np.flatnonzero(grid.active_mask)[[5, 9]]
    sine = np.sqrt(1 - cosine**2)
    line = LineGrid(8 * np.pi * C / (1.5 * grid.omega[oblique] * sine), 32)
    samples = np.zeros((32, 2, grid.n_omega), complex)
    samples[0, 0, normal] = 1.0
    samples[column, 0, oblique] = np.sqrt(weak)
    index = np.where(grid.active_mask, 1.5, 0.0)
    other = index.copy()
    other[oblique] = 1.4
    ratio = C * line.k_x[:, None] / grid.omega
    media = [
        PlaneMetric(
            "admittance",
            # Imaginary for an evanescent wave, and zero off the band.
            admittance=np.where(one > 0, np.sqrt(one**2 - ratio**2 + 0j), 0.0),
            weights=line.spectral_weights,
            space=line,
        )
        for one in (index, other)
    ]
    return samples, grid, *media


@pytest.mark.parametrize("swap", [False, True])
def test_the_light_two_media_measure_differently_is_weighed_by_its_energy(swap):
    samples, grid, one, other = _two_waves(9e-7)
    # In the index 1.4 the wave is evanescent, so only the first medium sees its energy.
    energy = one.spectral_energy(samples, grid)
    share = np.min(energy[energy > 0]) / np.sum(energy)
    assert share == pytest.approx(9e-4 / (1 + 9e-4), rel=1e-4)  # 1 / cos(theta)
    pair = (other, one) if swap else (one, other)
    assert light_in_another_medium(samples, grid, *pair) == pytest.approx(
        share, rel=1e-12
    )
    assert light_in_another_medium(samples, grid, one, one) == 0.0
    # The bin where they differ is dark.
    samples[8] = 0.0
    assert light_in_another_medium(samples, grid, *pair) == 0.0
    assert light_in_another_medium(0 * samples, grid, *pair) == 0.0


def test_light_that_carries_no_flux_in_either_medium_still_counts():
    samples, grid, one, other = _two_waves(1e-2, column=12)
    assert np.count_nonzero(one.spectral_energy(samples, grid)) == 1
    assert light_in_another_medium(samples, grid, one, other) == pytest.approx(
        1e-2 / 1.01, rel=1e-12
    )


@pytest.mark.parametrize("space", [RadialGrid(1e-4, 8), LineGrid(1e-4, 8)])
@pytest.mark.parametrize("n_pol", [0, 3])
def test_a_spatial_plane_holds_one_or_two_components(space, n_pol):
    grid = envelope_grid(2e-13)
    samples = np.ones((8, n_pol, grid.n_omega), complex)
    with pytest.raises(CouplingError, match=rf"\(8, {n_pol}, .*one or two transverse"):
        FieldPlane.from_samples(
            samples,
            grid,
            PlaneGeometry(0.0),
            exterior="zero",
            space=space,
            medium=SpatialMedium(),
        )


def test_a_modal_plane_holds_any_number_of_components():
    plane = modal_plane()
    three = np.repeat(plane.samples, 3, axis=1)
    assert dataclasses.replace(plane, samples=three).energy() == pytest.approx(
        3 * plane.energy(), rel=1e-14
    )


def test_an_analytic_plane_s_history_is_the_same_in_every_process():
    grid = envelope_grid(2e-13)
    spectrum = np.exp(-(((grid.omega - grid.omega0) * 2e-14) ** 2))

    def beam(r, omega):
        return np.exp(-((r / 3e-5) ** 2))[:, None] * spectrum[None, : omega.size]

    class Beam:
        def __call__(self, r, omega):
            return beam(r, omega)

    names = [
        FieldPlane.from_analytic(
            grid,
            PlaneGeometry(0.0),
            field,
            space=RadialGrid(2e-4, 32),
            medium=SpatialMedium(),
        ).provenance.history[0]
        for field in (beam, Beam())
    ]
    assert [name.rpartition(".")[2] for name in names] == ["beam", "Beam"]
    assert not any("0x" in name for name in names)


def test_a_gram_s_coverage_is_a_mask_of_its_channels_and_bins():
    matrix = np.ones((2, 2, 5), complex)
    mask = np.ones((2, 5), bool)
    covered = PlaneMetric("dense", matrix=matrix, covered=mask).covered
    assert covered is not None and not covered.flags.writeable
    mask[:] = False
    assert np.all(covered)
    with pytest.raises(CouplingError, match="covered marks the channels"):
        PlaneMetric("dense", matrix=matrix, covered=np.ones((2, 4), bool))
    with pytest.raises(CouplingError, match="covered marks the channels"):
        PlaneMetric("identity", covered=mask)


@pytest.mark.parametrize("carrier", [340e-9, 800e-9, 4e-6])
def test_an_energy_does_not_leave_out_light_off_the_plane_s_own_band(carrier):
    grid = FieldGrid.from_limits(1e-3, 800e-9, (410e-9, 1.778e-6), 200e-15)

    def beam(r, omega):
        width = 30e-15 / (2 * np.sqrt(np.log(2)))
        spectrum = np.exp(-(((omega - 2 * np.pi * C / carrier) * width) ** 2) / 2)
        return np.exp(-((r / 50e-6) ** 2))[:, None] * spectrum

    plane = FieldPlane.from_analytic(
        grid,
        PlaneGeometry(0.0),
        beam,
        space=RadialGrid(300e-6, 64),
        medium=SpatialMedium("Ar", 1.0),
    )
    kept, report = regrid(plane, grid, crop_band=True)
    if carrier == 800e-9:
        assert plane.energy() == pytest.approx(kept.energy(), rel=1e-9)
        return
    for read in (plane.energy, plane.spectral_energy, plane.component_energy):
        with pytest.raises(CouplingError, match="its own grid's active band"):
            read()
    # What a conversion measures is the light in the band, and it says what it removes.
    assert report.energy_in == pytest.approx(kept.energy(), rel=1e-12)
    assert report.band_loss > 0.1


@pytest.mark.parametrize(("beyond", "refuses"), [(0.9e-10, False), (1.1e-10, True)])
def test_an_energy_is_read_where_the_light_left_out_is_negligible(beyond, refuses):
    grid = FieldGrid.from_limits(1e-3, 800e-9, (410e-9, 1.778e-6), 200e-15)
    nodes = np.zeros((32, 1, grid.n_omega), dtype=complex)
    lit = np.flatnonzero(grid.active_mask)[10]
    nodes[:, :, lit] = 1.0
    plane = FieldPlane.from_samples(
        nodes,
        grid,
        PlaneGeometry(0.0),
        space=LineGrid(500e-6, 32),
        medium=SpatialMedium("Ar", 1.0),
        exterior="zero",
    )
    reads = ("energy", "spectral_energy", "component_energy")
    inside = [getattr(plane, read)() for read in reads]
    samples = plane.samples.copy()
    dark = np.flatnonzero(~grid.active_mask)[-2]
    samples[:, :, dark] = math.sqrt(beyond) * samples[:, :, lit]
    plane = dataclasses.replace(plane, samples=samples)
    for read, value in zip(reads, inside, strict=True):
        if refuses:
            with pytest.raises(CouplingError, match="its own grid's active band"):
                getattr(plane, read)()
        else:
            np.testing.assert_array_equal(getattr(plane, read)(), value)
    # A use refuses either: another grid may hold that light in its band.
    with pytest.raises(CouplingError, match="outside the active band"):
        transport(plane, [FreeSpace(1e-6, SpatialMedium("Ar", 1.0))])


@pytest.mark.parametrize("carrier", [340e-9, 4e-6])
def test_an_index_given_in_every_bin_measures_light_off_the_band(carrier):
    grid = FieldGrid.from_limits(1e-3, 800e-9, (410e-9, 1.778e-6), 200e-15)

    def plane(at, index):
        def beam(r, omega):
            spectrum = np.exp(-(((omega - 2 * np.pi * C / at) * 18e-15) ** 2) / 2)
            return np.exp(-((r / 50e-6) ** 2))[:, None] * spectrum

        return FieldPlane.from_analytic(
            grid, PlaneGeometry(0.0), beam, space=RadialGrid(300e-6, 64), index=index
        )

    given = np.where(grid.omega > 0, 1.0003, 0.0)
    off = plane(carrier, given)
    # The same field spectrum, moved along the band, with one index.
    assert off.energy() == pytest.approx(plane(800e-9, given).energy(), rel=1e-6)
    assert np.sum(off.spectral_energy()) == off.energy()
    assert off.component_energy() == pytest.approx(off.energy(), rel=1e-3)
    # A conversion on the same samples in time keeps it, and what measures it.
    wide = dataclasses.replace(
        grid,
        omega_collar=FieldGrid.from_limits(
            1e-3, 800e-9, (300e-9, 6e-6), 200e-15
        ).omega_collar,
    )
    moved, report = regrid(off, wide, tolerance=1e-6)
    assert report.band_loss < 1e-6
    assert moved.energy() == pytest.approx(off.energy(), rel=1e-6)
    # An index given in the band alone leaves the light out, and says so.
    banded = plane(carrier, np.where(grid.active_mask, given, 0.0))
    with pytest.raises(CouplingError, match="metric is not evaluated"):
        banded.energy()


def test_bare_mode_powers_are_measured_in_every_bin():
    plane = modal_plane()
    everywhere = dataclasses.replace(plane, samples=np.ones_like(plane.samples))
    assert everywhere.energy() > 0
