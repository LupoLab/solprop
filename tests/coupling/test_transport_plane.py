# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Transport of a field plane: its record follows the field (SEP 31 §4.5-4.7)."""

import dataclasses

import numpy as np
import pytest

from legacy_geometry import bare_absorber
from solprop.constants import C
from solprop.coupling import (
    Alignment,
    Aperture,
    Attenuator,
    CouplingModel,
    FieldPlane,
    FreeSpace,
    LinearPlate,
    Mirror,
    PlanarInterface,
    PlaneBasis,
    PlaneGeometry,
    PlaneMetric,
    PolarisationTransform,
    SpectralTransfer,
    ThinLens,
    TransmissionMask,
    basis_identity,
    couple,
    transport,
)
from solprop.coupling.elements import ElementResult, SpatialState
from solprop.coupling.state import plane_state
from solprop.driver import Simulation, SimulationSettings
from solprop.exceptions import (
    CouplingError,
    PlaneNormalRequiredError,
    WindowDelayWarning,
)
from solprop.grid import EnvelopeGrid, FreeGrid, LineGrid, RadialGrid
from solprop.linear import Frame
from solprop.optics import GratingPair, TaylorPhase, littrow_angle
from solprop.physdata import fused_silica
from solprop.processing import field_plane
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.spatial import SpatialMedium, aperture_profile
from solprop.stepper import PIController

ENERGY = 1e-6
CONDUCTOR = {"reflectivity_p": 1.0, "reflectivity_s": -1.0}


def _plane(grid, space, medium, waist=0.3e-3, jones=(1.0 + 0.0j,), geometry=None):
    """Return a Gaussian beam plane built by the package's beam builder."""
    pulse = GaussianPulse(wavelength=800e-9, fwhm=30e-15, energy=ENERGY)
    return FieldPlane.from_pulse(
        SpatialPulse(pulse, waist, jones=jones),
        grid,
        PlaneGeometry(0.0) if geometry is None else geometry,
        space=space,
        medium=medium,
    )


@pytest.fixture(scope="module")
def radial_run():
    """A short linear radial run in argon, saved at 1 mm and 2 mm."""
    grid = EnvelopeGrid.from_limits(2e-3, 800e-9, (600e-9, 1.2e-6), 400e-15)
    settings = SimulationSettings(
        controller=PIController(rtol=1e-8, atol=1e-14),
        save_planes=[1e-3, 2e-3],
        dz_max=2e-4,
        dz_init=2e-4,
        backend="numpy_ref",
        # The free-space transport applies no collar; nor does the run.
        absorber=bare_absorber(grid),
    )
    pulse = SpatialPulse(
        GaussianPulse(wavelength=800e-9, fwhm=30e-15, energy=3e-9), 2.5e-5
    )
    medium = SpatialMedium("Ar", 1.0)
    simulation = Simulation.from_free(
        grid, RadialGrid(3e-4, 64), medium, [], pulse, settings=settings, noise=None
    )
    return simulation, simulation.run(progress="none")


def test_free_space_continues_a_radial_run(radial_run):
    simulation, output = radial_run
    start = field_plane(output, 1, source=simulation)
    end = field_plane(output, 2, source=simulation)
    # A 25 um waist diffracts measurably over the millimetre (z_R ~ 2.5 mm).
    on_axis = np.sum(end.node_spectra()[0]) / np.sum(start.node_spectra()[0])
    assert abs(on_axis) < 0.95
    gap = FreeSpace(1e-3, simulation.medium)
    # Both apply the exact k_z on the same QDHT columns and lattice, the run in five
    # exponential steps: they agree to the rounding of those products, ~1e-13 of
    # the field (measured 6e-13); 1e-11 leaves margin across platforms.
    framed, report = transport(start, [gap], frame=simulation.frame)
    assert framed.reference.calibrated == ("phase", "delay")
    assert framed.reference.phase == pytest.approx(end.reference.phase, rel=1e-12)
    assert framed.reference.delay == pytest.approx(end.reference.delay, rel=1e-12)
    scale = np.linalg.norm(end.samples)
    assert np.linalg.norm(framed.samples - end.samples) <= 1e-11 * scale
    assert framed.geometry.z == pytest.approx(end.geometry.z, abs=1e-15)
    assert framed.basis.identity == end.basis.identity
    assert framed.energy() == pytest.approx(end.energy(), rel=1e-12)
    assert report.frame == "item 0: the plane's frame"
    # Without the frame only the group delay is removed; the stored spectrum
    # differs by the carrier phase, which the reference keeps, so the absolute
    # spectra agree.
    plain, report = transport(start, [gap])
    assert "no frame given" in report.frame
    assert plain.reference.phase == start.reference.phase
    assert plain.reference.delay == pytest.approx(end.reference.delay, rel=1e-12)
    difference = np.linalg.norm(plain.absolute() - end.absolute())
    assert difference <= 1e-11 * np.linalg.norm(end.absolute())
    assert plain.provenance.history[-2] == "transport[0]: FreeSpace(L=0.001 m)"
    assert plain.provenance.source == start.provenance.source


def test_the_plane_record_follows_the_elements():
    grid = EnvelopeGrid.from_limits(0.1, 800e-9, (750e-9, 850e-9), 200e-15)
    air = SpatialMedium()
    plane = _plane(grid, RadialGrid(4e-3, 128), air)
    pair = GratingPair(600e3, littrow_angle(600e3, 800e-9), 0.01, 800e-9)
    gdd = TaylorPhase((0.0, 0.0, 100e-30), 800e-9)
    # The declared delay is not the pulse's own, which leaves the window by it.
    with pytest.warns(WindowDelayWarning):
        focus, report = transport(
            plane,
            [
                ThinLens(1.0, model_error=1e-3),
                FreeSpace(0.25, air, frame_delay=1e-12, frame_phase=0.5),
                gdd,
                FreeSpace(0.25, air),
            ],
        )
    # Each gap adds what it removed: its declared term, or beta1 L of vacuum.
    assert focus.reference.delay == pytest.approx(1e-12 + 0.25 / 299792458.0)
    assert focus.reference.phase == 0.5
    # A Taylor phase keeps its affine terms, so the reference stays calibrated.
    assert focus.reference.calibrated == ("phase", "delay")
    assert report.reference_in == plane.reference
    assert report.reference_out == focus.reference
    assert focus.geometry.z == 0.5
    assert focus.geometry.origin == (0.0, 0.0, 0.5)
    assert focus.metric.flux is not None
    assert focus.energy() == pytest.approx(report.energy_out, rel=1e-12)
    assert abs(report.ledger_residual) <= 1e-14 * report.energy_in
    assert [step.split(":")[0] for step in focus.provenance.history[-5:]] == [
        "transport[0]",
        "transport[1]",
        "transport[2]",
        "transport[3]",
        "transport frame",
    ]
    # A grating pair removes its phase and group delay: both become unknown.
    compressed, _ = transport(focus, [SpectralTransfer(pair)])
    assert compressed.reference.calibrated == ()
    with pytest.raises(CouplingError, match="not known"):
        compressed.absolute()


def test_a_mirror_turns_the_plane_axes_with_the_polarisation():
    grid = EnvelopeGrid.from_limits(0.1, 800e-9, (750e-9, 850e-9), 200e-15)
    air = SpatialMedium()
    space = FreeGrid(1.5e-3, 32, 1.5e-3, 32)
    plane = _plane(grid, space, air, jones=(1.0, 0.5j))
    fold = Mirror(**CONDUCTOR, incident=(0, 0, 1), outgoing=(1, 0, 0), s_axis=(0, 1, 0))
    folded, report = transport(plane, [fold, FreeSpace(0.1, air)])
    assert folded.geometry.normal == pytest.approx((1.0, 0.0, 0.0), abs=1e-15)
    # The outgoing frame keeps the p/s components of the incoming axes: x (along
    # p_in = s x k_in) maps to p_out = s x k_out = -z.
    assert folded.geometry.x_axis == pytest.approx((0.0, 0.0, -1.0), abs=1e-15)
    assert np.cross(folded.geometry.x_axis, folded.geometry.y_axis) == pytest.approx(
        folded.geometry.normal
    )
    # The gap after the fold moves the plane along the new normal.
    assert folded.geometry.origin == pytest.approx((0.1, 0.0, 0.0), abs=1e-15)
    assert folded.samples.shape[1] == 2
    assert folded.energy() == pytest.approx(report.energy_out, rel=1e-12)
    declared = PlaneGeometry(
        0.0, normal=folded.geometry.normal, x_axis=folded.geometry.x_axis
    )
    received, _ = transport(plane, [fold, FreeSpace(0.1, air)], geometry=declared)
    assert received.geometry is declared
    with pytest.raises(CouplingError, match="arrives with normal"):
        transport(plane, [fold], geometry=PlaneGeometry(0.0))


FOLD_ABOUT_X = ((0.0, 1.0, 0.0), (1.0, 0.0, 0.0))
FOLD_ABOUT_Y = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
BACK = ((0.0, 0.0, -1.0), (0.0, 1.0, 0.0))


def _beam_position(plane: FieldPlane) -> np.ndarray:
    """Return the beam's centre in the laboratory, m: origin, held shift and window."""
    space = plane.basis.space
    assert isinstance(space, FreeGrid)
    weights = np.sum(np.abs(plane.node_spectra()) ** 2, axis=(1, 2))
    x, y = np.tile(space.x, space.n_y), np.repeat(space.y, space.n_x)
    window = np.array([weights @ x, weights @ y]) / np.sum(weights)
    geometry = plane.geometry
    across = window + geometry.held
    axes = np.array([geometry.x_axis, geometry.y_axis])
    return np.array(geometry.origin) + across @ axes


@pytest.mark.parametrize("space", ["cartesian", "line"])
@pytest.mark.parametrize(
    ("fold", "image"),
    [(FOLD_ABOUT_X, (1, -1)), (FOLD_ABOUT_Y, (-1, 1)), (BACK, (-1, 1))],
    ids=["about x", "about y", "back"],
)
def test_a_mirror_images_the_held_shift(space, fold, image):
    grid = EnvelopeGrid.from_limits(0.1, 800e-9, (750e-9, 850e-9), 200e-15)
    line = space == "line"
    shift = (1.7e-4, 0.0) if line else (1.7e-4, -0.9e-4)
    plane = _plane(
        grid,
        LineGrid(1.5e-3, 64) if line else FreeGrid(1.5e-3, 64, 1.5e-3, 64),
        SpatialMedium(),
        jones=(1.0, 0.5j),
    )
    held = dataclasses.replace(plane, geometry=PlaneGeometry(0.0, held=shift))
    outgoing, axis = fold
    mirror = Mirror(**CONDUCTOR, incident=(0, 0, 1), outgoing=outgoing, s_axis=axis)
    folded, _ = transport(held, [mirror])
    assert folded.geometry.held == (image[0] * shift[0], image[1] * shift[1])
    # The mirror's plane, through the origin, reflects the beam's laboratory position,
    # wherever the shift is kept.
    normal = np.array(outgoing) - (0.0, 0.0, 1.0)
    normal /= np.linalg.norm(normal)
    place = np.array([*shift, 0.0])
    reflected = place - 2 * (place @ normal) * normal
    moved, _ = transport(plane, [Alignment(displacement=shift), mirror])
    assert moved.geometry.held == (0.0, 0.0)
    for result in (folded, moved):
        # Rounding of millimetre positions; a 0.3 mm Gaussian at a node spacing of
        # 47 um has nothing at its band edge or at the window's end.
        np.testing.assert_allclose(
            _beam_position(result), reflected, rtol=0, atol=1e-15
        )


def test_an_oblique_fold_images_a_radial_plane_s_held_shift():
    # A radial field has no axis to be oblique to, but its held shift has: the image
    # through the diagonal exchanges the two parts.
    grid = EnvelopeGrid.from_limits(0.1, 800e-9, (750e-9, 850e-9), 200e-15)
    geometry = PlaneGeometry(0.0, held=(1.7e-4, -0.9e-4))
    plane = _plane(grid, RadialGrid(2e-3, 32), SpatialMedium(), geometry=geometry)
    mirror = Mirror(
        **CONDUCTOR, incident=(0, 0, 1), outgoing=(0, 0, -1), s_axis=(1, 1, 0)
    )
    folded, _ = transport(plane, [mirror])
    # A few roundings of a tenth of a millimetre.
    assert folded.geometry.held == pytest.approx((-0.9e-4, 1.7e-4), abs=1e-18)


@dataclasses.dataclass(frozen=True)
class _Slab:
    """An element that moves the plane on and holds a shift, and leaves the field."""

    advance: float
    shift: tuple[float, float]

    def apply(self, state: SpatialState) -> ElementResult:
        held = (state.held[0] + self.shift[0], state.held[1] + self.shift[1])
        report = Alignment().apply(state).report
        return ElementResult(
            state.with_spectrum(state.spectrum, held=held),
            dataclasses.replace(report, diagnostics={"axial_advance": self.advance}),
        )


def test_the_plane_moves_on_by_an_element_s_own_length():
    grid = EnvelopeGrid.from_limits(0.1, 800e-9, (750e-9, 850e-9), 200e-15)
    air = SpatialMedium()
    start = PlaneGeometry(0.5, origin=(0.0, 0.0, 0.5), held=(1e-5, 0.0))
    plane = _plane(grid, FreeGrid(1.5e-3, 32, 1.5e-3, 32), air, geometry=start)
    at_a_jump = dataclasses.replace(start, side="after")
    fold = Mirror(**CONDUCTOR, incident=(0, 0, 1), outgoing=(1, 0, 0), s_axis=(0, 1, 0))
    slab = _Slab(2e-3, (1e-4, 3e-5))
    end, _ = transport(plane, [slab, fold, FreeSpace(0.1, air), slab])
    # Sums of a few decimal lengths.
    assert end.geometry.z == pytest.approx(0.604, rel=1e-15)
    assert end.geometry.origin == pytest.approx((0.102, 0.0, 0.502), rel=1e-15)
    # Imaged by the fold, then added to in the turned axes.
    assert end.geometry.held == pytest.approx((-1.1e-4 + 1e-4, 6e-5), abs=1e-19)
    moved_on, _ = transport(dataclasses.replace(plane, geometry=at_a_jump), [slab])
    assert moved_on.geometry.side is None
    unmoved, _ = transport(plane, [_Slab(0.0, (0.0, 0.0))])
    assert unmoved.geometry == start


def test_a_declared_plane_keeps_the_held_shift():
    grid = EnvelopeGrid.from_limits(0.1, 800e-9, (750e-9, 850e-9), 200e-15)
    shift = (1e-4, 3e-5)
    plane = _plane(grid, FreeGrid(1.5e-3, 32, 1.5e-3, 32), SpatialMedium())
    declared = PlaneGeometry(0.0, origin=(0.0, 0.0, 1.0))
    slab = _Slab(2e-3, shift)
    received, _ = transport(plane, [slab], geometry=declared)
    assert received.geometry == dataclasses.replace(declared, held=shift)
    stated = dataclasses.replace(declared, held=shift)
    assert transport(plane, [slab], geometry=stated)[0].geometry is stated
    with pytest.raises(CouplingError, match="the beam arrives with"):
        transport(plane, [], geometry=stated)


def test_an_interface_changes_the_plane_medium_and_metric():
    grid = EnvelopeGrid.from_limits(0.1, 800e-9, (750e-9, 850e-9), 200e-15)
    air, glass = SpatialMedium(), SpatialMedium(1.5)
    plane = _plane(grid, RadialGrid(4e-3, 64), air)
    inside, report = transport(plane, [PlanarInterface(air, glass)])
    assert inside.medium is glass
    # The normal-incidence factor on every angular column raises an oblique column's
    # flux by cos(theta_t) / cos(theta_i): (1 - 1/n^2) <theta^2> / 2 = 1.0e-7 of the
    # energy for this 0.3 mm waist, which the report counts as approximation error.
    assert inside.energy() == pytest.approx(0.96 * ENERGY, rel=2e-7)
    assert report.specified_loss == pytest.approx(0.04 * ENERGY, rel=1e-7)


@pytest.mark.parametrize("weighting", ["amplitude", "quadrature"])
def test_aperture_weighting_matches_the_in_run_statistics(weighting):
    grid = EnvelopeGrid.from_limits(0.1, 800e-9, (750e-9, 850e-9), 200e-15)
    air = SpatialMedium()
    space = RadialGrid(2e-3, 128)
    plane = _plane(grid, space, air, waist=0.5e-3)
    radius, edge = 0.4e-3, 0.1e-3
    aperture = Aperture(
        radius, model_error=0.05, edge=edge, kind="tanh", weighting=weighting
    )
    clipped, report = transport(plane, [aperture])
    profile = aperture_profile(np.asarray(space.r), radius, edge, "tanh")
    factor = profile if weighting == "amplitude" else np.sqrt(profile)
    before, after = plane.node_spectra(), clipped.node_spectra()
    inside = space.r < radius
    # The screen multiplies the node samples; the QDHT round trip that carries it
    # back to columns is accurate to ~1e-9 of the field on this grid.
    np.testing.assert_allclose(
        after[inside],
        factor[inside, None, None] * before[inside],
        rtol=0,
        atol=1e-8 * np.max(np.abs(before)),
    )
    assert weighting in report.elements[0].element


def test_the_two_weightings_differ_on_a_soft_edge():
    grid = EnvelopeGrid.from_limits(0.1, 800e-9, (750e-9, 850e-9), 200e-15)
    air = SpatialMedium()
    plane = _plane(grid, RadialGrid(2e-3, 128), air, waist=0.5e-3)
    energies = {
        weighting: transport(
            plane,
            [
                Aperture(
                    0.4e-3,
                    model_error=0.05,
                    edge=0.1e-3,
                    kind="tanh",
                    weighting=weighting,
                )
            ],
        )[0].energy()
        for weighting in ("amplitude", "quadrature")
    }
    # W <= 1, so W^2 <= W: the amplitude reading transmits less.
    assert energies["amplitude"] < 0.99 * energies["quadrature"]
    # The literal is checked at the call in the test session; a value set past it
    # is still refused by the element.
    unknown = Aperture(0.4e-3, model_error=0.05)
    object.__setattr__(unknown, "weighting", "field")
    with pytest.raises(CouplingError, match="weighting"):
        transport(plane, [unknown])


def test_transport_refuses_what_it_cannot_carry():
    grid = EnvelopeGrid.from_limits(0.1, 800e-9, (750e-9, 850e-9), 200e-15)
    air = SpatialMedium()
    basis = PlaneBasis("modal", basis_identity("modal", {"modes": ["test"]}))
    samples = np.zeros((1, 1, grid.n_omega), complex)
    modal = FieldPlane.from_samples(
        samples, grid, PlaneGeometry(0.0), exterior="zero", basis=basis
    )
    with pytest.raises(CouplingError, match="Outcouple"):
        transport(modal, [FreeSpace(0.1, air)])
    space = RadialGrid(4e-3, 64)
    plane = _plane(grid, space, air)
    bare = FieldPlane(
        plane.kind,
        plane.samples,
        plane.grid,
        plane.units,
        plane.basis,
        plane.reference,
        plane.geometry,
        plane.metric,
    )
    with pytest.raises(CouplingError, match="source=simulation"):
        transport(bare, [])
    nodes = plane.node_spectra()
    cropped = FieldPlane.from_samples(
        nodes, grid, PlaneGeometry(0.0), exterior="unknown", space=space, medium=air
    )
    with pytest.raises(CouplingError, match="unknown"):
        transport(cropped, [FreeSpace(0.1, air)])
    # A local screen needs no exterior; the record is carried as it is.
    lensed, _ = transport(cropped, [ThinLens(1.0, model_error=1e-3)])
    assert lensed.exterior == "unknown"
    with pytest.raises(CouplingError, match="neither an element"):
        transport(plane, [object()])


@pytest.mark.parametrize(
    "space", [RadialGrid(1.5e-3, 64), LineGrid(1.5e-3, 64)], ids=["radial", "line"]
)
def test_a_gap_and_a_plate_of_its_medium_need_the_field_outside(grid, space):
    # A plate of the medium around it, with faces that reflect nothing, is a gap of its
    # thickness: both propagate the field, which light from outside the samples enters.
    air, distance = SpatialMedium(), 1e-3
    gap = FreeSpace(distance, air)
    plate = LinearPlate(air, distance, outside=air, face="reflectionless")
    known = _plane(grid, space, air)
    after = [transport(known, [element])[0] for element in (gap, plate)]
    omega = np.asarray(grid.omega)
    through_gap, through_plate = (
        plane.samples * plane.reference.factor(omega) for plane in after
    )
    np.testing.assert_allclose(
        through_plate,
        through_gap,
        rtol=0,
        # Rounding of a carrier phase of 1e4 rad, with a margin of a hundred.
        atol=1e-10 * np.max(np.abs(through_gap)),
    )
    unknown = dataclasses.replace(known, exterior="unknown")
    lens = ThinLens(1.0, model_error=1e-2)
    for element in (gap, plate):
        name = type(element).__name__
        with pytest.raises(CouplingError, match=rf"^transport\[1\]: {name}: .*unknown"):
            transport(unknown, [lens, element])


class _Closed:
    """An element of a user's own, which refuses with an error that holds a field."""

    def apply(self, state: SpatialState) -> ElementResult:
        """Refuse any plane."""
        raise PlaneNormalRequiredError("the shutter is closed", axes=(1, 2))


def test_a_refusal_in_a_sequence_names_the_element(grid):
    air = SpatialMedium()
    plane = _plane(grid, RadialGrid(1.5e-3, 64), air)
    lens = ThinLens(1.0, model_error=1e-2)
    wrong = PlanarInterface(SpatialMedium(1.5), air)
    with pytest.raises(CouplingError) as alone:
        wrong.apply(plane_state(plane))
    with pytest.raises(CouplingError) as caught:
        transport(plane, [lens, wrong])
    assert str(caught.value) == f"transport[1]: PlanarInterface: {alone.value}"
    # A message that already starts with the element's name does not repeat it.
    strong = ThinLens(1e-3, model_error=1e-2)
    with pytest.raises(
        CouplingError, match=r"^transport\[0\]: ThinLens\(f=0.001 m\): "
    ):
        transport(plane, [strong, lens])
    with pytest.raises(PlaneNormalRequiredError) as own:
        transport(plane, [lens, lens, _Closed()])
    assert str(own.value) == "transport[2]: _Closed: the shutter is closed"
    assert own.value.axes == (1, 2)


def test_a_fixed_frame_sets_the_removed_affine_term():
    grid = EnvelopeGrid.from_limits(0.1, 800e-9, (750e-9, 850e-9), 200e-15)
    air = SpatialMedium()
    plane = _plane(grid, RadialGrid(4e-3, 64), air)
    gap = FreeSpace(0.2, air)
    fixed = Frame(grid.omega0, subtract_beta0=True, beta0=3.0, beta1=4e-9)
    # Its beta1 is not the gap's, so the pulse leaves the window.
    with pytest.warns(WindowDelayWarning):
        moved, _ = transport(plane, [gap], frame=fixed)
    # The run's reference law: phase (beta0 - omega_o beta1) L, delay beta1 L.
    assert moved.reference.delay == pytest.approx(4e-9 * 0.2, rel=1e-15)
    assert moved.reference.phase == pytest.approx(
        (3.0 - grid.omega0 * 4e-9) * 0.2, rel=1e-15
    )
    kept = Frame(grid.omega0, subtract_beta0=False)
    moved, _ = transport(plane, [gap], frame=kept)
    # A frame that keeps the carrier phase is a pure delay: no phase at all.
    assert moved.reference.phase == 0.0
    back, _ = transport(moved, [FreeSpace(-0.2, air)], frame=kept)
    assert back.provenance.history[-2].endswith("(reconstruction)")
    assert back.reference.phase == pytest.approx(0.0, abs=1e-9)
    assert back.reference.delay == pytest.approx(0.0, abs=1e-24)


def test_a_planar_plane_is_refused():
    grid = EnvelopeGrid.from_limits(0.1, 800e-9, (750e-9, 850e-9), 200e-15)
    basis = PlaneBasis("planar", basis_identity("planar", {}))
    reference = _plane(grid, RadialGrid(4e-3, 16), SpatialMedium())
    planar = FieldPlane(
        "planar",
        np.zeros((4, 1, grid.n_omega), complex),
        grid,
        "sqrt(W/m)",
        basis,
        reference.reference,
        reference.geometry,
        PlaneMetric("identity"),
    )
    with pytest.raises(CouplingError, match="planar plane"):
        transport(planar, [])


def test_a_retarder_along_the_axes_still_launches_a_one_component_run():
    grid = EnvelopeGrid.from_limits(1e-3, 800e-9, (700e-9, 900e-9), 200e-15)
    space, medium, waist = FreeGrid(1e-4, 48, 1e-4, 48), SpatialMedium(), 25e-6
    retarder = PolarisationTransform(np.diag([1.0, 1j]))
    for jones in ((1.0,), (1.0, 0.0)):
        simulation = Simulation.from_free(
            grid,
            space,
            medium,
            [],
            SpatialPulse(
                GaussianPulse(wavelength=800e-9, fwhm=30e-15, energy=1e-9),
                waist,
                jones=jones,
            ),
            settings=SimulationSettings(
                save_planes=[1e-3], absorber=bare_absorber(grid), spatial_absorber=False
            ),
            noise=None,
        )
        plane = _plane(grid, space, medium, waist=waist, jones=jones)
        turned, report = transport(plane, [retarder])
        # The full map runs where the plane stores the second component, of zero.
        assert turned.samples.shape[1] == len(jones)
        assert np.any(turned.samples[:, 1:]) == (len(jones) == 2)
        # Products of a few roundings, summed over the columns.
        assert report.energy_out == pytest.approx(report.energy_in, rel=1e-13)
        assert report.removed == 0.0
        bound = couple(
            turned, simulation.input_port(), model=CouplingModel("same_basis")
        )
        assert bound.report.efficiency == pytest.approx(1.0, rel=1e-13)
        # The x field is the plane's own, to the fourth order in the angle.
        difference = np.linalg.norm(turned.samples[:, 0] - plane.samples[:, 0])
        assert difference <= 2e-9 * np.linalg.norm(plane.samples)


@pytest.fixture(scope="module")
def small():
    """A beam on a small radial plane in vacuum."""
    grid = EnvelopeGrid.from_limits(1e-3, 800e-9, (700e-9, 920e-9), 200e-15)
    return _plane(grid, RadialGrid(1e-3, 48), SpatialMedium(), waist=0.2e-3)


@pytest.mark.parametrize("name", ["evanescent", "sampling", "edge"])
@pytest.mark.parametrize("value", [float("nan"), -1e-6])
def test_a_gap_s_tolerance_is_a_share(small, name, value):
    gap = FreeSpace(1e-3, small.medium, **{f"{name}_tolerance": value})
    with pytest.raises(CouplingError, match=f"{name}_tolerance must be"):
        transport(small, [gap])


def test_a_gap_s_phase_needs_its_delay(small):
    # A sequence takes both from the frame, or both as stated.
    with pytest.raises(CouplingError, match="give frame_delay too"):
        transport(small, [FreeSpace(1e-3, small.medium, frame_phase=0.3)])
    stated = FreeSpace(1e-3, small.medium, frame_phase=0.3, frame_delay=1e-3 / C)
    after, _ = transport(small, [stated])
    before = small.reference
    assert after.reference.phase - before.phase == pytest.approx(0.3, abs=1e-15)


@pytest.mark.parametrize(
    ("element", "said"),
    [
        (Aperture(-1e-4, 0.5), "half-width must be finite and positive"),
        (Aperture(float("nan"), 0.5), "half-width must be finite and positive"),
        (
            SpectralTransfer(
                TaylorPhase((0.0, 0.0, 1e-29), 800e-9), efficiency=lambda _: 0.5 + 0.4j
            ),
            "efficiency must be real",
        ),
        (Attenuator(lambda _: "half"), "transmission is a number"),
    ],
)
def test_an_element_refuses_a_value_of_the_wrong_kind(small, element, said):
    with pytest.raises(CouplingError, match=said):
        transport(small, [element])


def test_a_lens_takes_its_focal_length_from_a_glass_s_complex_index(small):
    # f = R / (n - 1); silica's n has its absorption as imaginary part.
    glass = fused_silica()

    def focal(omega):
        return 0.0458 / (glass.index(omega) - 1)

    assert np.any(np.imag(focal(small.grid.omega[small.grid.active_mask])) != 0)
    lensed, plain = (
        transport(small, [ThinLens(one, 0.5)])[0]
        for one in (focal, lambda omega: np.real(focal(omega)))
    )
    assert np.array_equal(lensed.samples, plain.samples)


def test_an_efficiency_formed_from_an_amplitude_is_real_to_rounding(small):
    def amplitude(omega):
        return 0.9 * np.exp(1j * omega * 1e-15)

    def power(omega):
        # The rounding of t conj(t), whether or not this machine leaves one.
        return np.abs(amplitude(omega)) ** 2 * (1 + 1e-16j)

    shape = TaylorPhase((0.0, 0.0, 1e-29), 800e-9)
    after, _ = transport(small, [SpectralTransfer(shape, efficiency=power)])
    assert after.energy() == pytest.approx(0.81 * small.energy(), rel=1e-12)


def test_a_mask_keeps_its_own_samples(small):
    values = np.ones(small.samples.shape[0])
    mask = TransmissionMask(values, 0.5)
    values[:] = 0.0
    after, _ = transport(small, [mask])
    assert after.energy() == pytest.approx(small.energy(), rel=1e-12)
