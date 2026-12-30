# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Test reflection frames, interfaces, spectral optics, thin screens and refusals."""

import math
from collections.abc import Callable

import numpy as np
import pytest
from tests.coupling.sequence_cases import apply_sequence
from tests.coupling.test_flux import poynting

from solprop.constants import C
from solprop.coupling import PlaneMetric
from solprop.coupling._measure import measure_energy, plane_flux, reference_content
from solprop.coupling.elements import (
    Alignment,
    Aperture,
    Attenuator,
    FreeSpace,
    Mirror,
    PlanarInterface,
    PolarisationTransform,
    SpatialState,
    SpectralCalibration,
    SpectralTransfer,
    ThinLens,
    TransmissionMask,
    _apply_screen,
)
from solprop.coupling.flux import column_flux, per_component_flux
from solprop.exceptions import CouplingError, WindowDelayWarning
from solprop.fourier import energy_weights
from solprop.grid import (
    EnvelopeGrid,
    FreeGrid,
    LineGrid,
    PlaneWaveGrid,
    RadialGrid,
    TimeGrid,
)
from solprop.optics import (
    Chain,
    ChirpedMirror,
    GratingPair,
    Material,
    TaylorPhase,
    littrow_angle,
)
from solprop.output.records import SavedPlane
from solprop.output.serialisation import serialise
from solprop.profiles import Linear
from solprop.spatial import SpatialFlux, SpatialMedium
from solprop.stats import ApertureSet, StatsSpec, collect
from solprop.transverse_profile import PowerLawProfile

BeamFactory = Callable[..., SpatialState]
EPS = np.finfo(float).eps


def _lab_field(state: SpatialState, column: int, bin_index: int) -> np.ndarray:
    """Return a column's optics-convention field vector in laboratory axes."""
    stored = state.spectrum[column, :, bin_index]
    jones = np.conj(stored)
    if jones.size == 1:
        jones = np.array([jones[0], 0.0])
    return jones[0] * state.frame[0] + jones[1] * state.frame[1]


def _reflection(incident: np.ndarray, outgoing: np.ndarray) -> np.ndarray:
    """Return the improper reflection taking one direction into the other."""
    normal = outgoing - incident
    normal = normal / np.linalg.norm(normal)
    return np.eye(3) - 2 * np.outer(normal, normal)


CONDUCTOR = {"reflectivity_p": 1.0 + 0j, "reflectivity_s": -1.0 + 0j}


@pytest.mark.parametrize("s_sign", [1.0, -1.0])
def test_perfect_mirror_reverses_the_tangential_field_at_normal_incidence(
    beam: BeamFactory, centre: int, s_sign
):
    space = RadialGrid(1e-3, 32)
    state = beam(space, 0.3e-3, jones=(1.0, 0.4 + 0.3j))
    mirror = Mirror(
        **CONDUCTOR, incident=(0, 0, 1), outgoing=(0, 0, -1), s_axis=(0, s_sign, 0)
    )
    result = mirror.apply(state)
    # A perfect conductor cancels the tangential field: E_out = -E_in in the lab.
    np.testing.assert_allclose(
        _lab_field(result.state, 3, centre),
        -_lab_field(state, 3, centre),
        rtol=0,
        atol=8 * EPS * np.max(np.abs(state.spectrum)),
    )
    np.testing.assert_allclose(result.state.frame[2], [0, 0, -1])
    assert np.linalg.det(result.state.frame) == pytest.approx(1.0)
    back = Mirror(
        **CONDUCTOR, incident=(0, 0, -1), outgoing=(0, 0, 1), s_axis=(0, 1, 0)
    )
    twice = back.apply(result.state)
    np.testing.assert_allclose(twice.state.frame, np.eye(3), atol=1e-15)
    np.testing.assert_allclose(
        twice.state.spectrum,
        state.spectrum,
        rtol=0,
        atol=8 * EPS * np.max(np.abs(state.spectrum)),
    )
    assert result.report.specified_loss == pytest.approx(0.0, abs=1e-15 * 1e-6)


def test_dielectric_mirror_reflects_isotropically_at_normal_incidence(
    beam: BeamFactory, centre: int
):
    space = RadialGrid(1e-3, 32)
    state = beam(space, 0.3e-3, jones=(0.6, 0.8j))
    r_s = (1 - 1.5) / (1 + 1.5)
    # With p = s x k on both beams, normal incidence has r_p = -r_s.
    mirror = Mirror(
        -r_s, r_s, incident=(0, 0, 1), outgoing=(0, 0, -1), s_axis=(1, 0, 0)
    )
    result = mirror.apply(state)
    np.testing.assert_allclose(
        _lab_field(result.state, 0, centre),
        r_s * _lab_field(state, 0, centre),
        rtol=1e-14,
    )
    assert result.report.specified_loss == pytest.approx(
        (1 - r_s**2) * result.report.energy_in, rel=1e-12
    )


def test_fold_mirrors_follow_the_physical_reflection(beam: BeamFactory, centre: int):
    space = RadialGrid(1e-3, 32)
    state = beam(space, 0.3e-3, jones=(0.6, 0.8j))
    z, x, y = np.eye(3)[2], np.eye(3)[0], np.eye(3)[1]
    first = Mirror(**CONDUCTOR, incident=z, outgoing=x, s_axis=y).apply(state)
    # A perfect conductor's reflected field is -M E for the reflection M.
    np.testing.assert_allclose(
        _lab_field(first.state, 0, centre),
        -_reflection(z, x) @ _lab_field(state, 0, centre),
        atol=1e-12 * np.max(np.abs(state.spectrum)),
    )
    np.testing.assert_allclose(first.state.frame[2], x, atol=1e-15)
    second = Mirror(**CONDUCTOR, incident=x, outgoing=z, s_axis=y).apply(first.state)
    np.testing.assert_allclose(second.state.frame, np.eye(3), atol=1e-15)
    np.testing.assert_allclose(
        _lab_field(second.state, 0, centre),
        _reflection(x, z) @ _reflection(z, x) @ _lab_field(state, 0, centre),
        atol=1e-12 * np.max(np.abs(state.spectrum)),
    )


def test_mirror_images_a_displaced_cartesian_beam(beam: BeamFactory, centre: int):
    space = FreeGrid(1.5e-3, 32, 1.5e-3, 32)
    shift = 0.2e-3
    state = Alignment(displacement=(shift, 0.0)).apply(beam(space, 0.3e-3)).state
    result = Mirror(
        **CONDUCTOR, incident=(0, 0, 1), outgoing=(0, 0, -1), s_axis=(0, 1, 0)
    ).apply(state)
    samples = np.fft.ifft2(
        result.state.spectrum[:, 0, centre].reshape(space.n_y, space.n_x)
    ).ravel()
    intensity = np.abs(samples) ** 2
    local = np.sum(np.tile(space.x, space.n_y) * intensity) / np.sum(intensity)
    # The outgoing x axis is the lab -x, so the beam sits at -d locally and at the
    # same lab position.
    assert local == pytest.approx(-shift, rel=1e-9)
    np.testing.assert_allclose(result.state.frame[0], [-1, 0, 0], atol=1e-15)


def test_mirror_and_jones_refusals(beam: BeamFactory):
    space = RadialGrid(1e-3, 32)
    state = beam(space, 0.3e-3)
    with pytest.raises(CouplingError, match="perpendicular"):
        Mirror(**CONDUCTOR, incident=(0, 0, 1), outgoing=(0, 0, -1), s_axis=(0, 1, 1))
    with pytest.raises(CouplingError, match="three-vector"):
        Mirror(**CONDUCTOR, incident=(0, 0, 0), outgoing=(0, 0, -1), s_axis=(0, 1, 0))
    with pytest.raises(CouplingError, match="incident direction"):
        Mirror(
            **CONDUCTOR, incident=(1, 0, 0), outgoing=(0, 0, 1), s_axis=(0, 1, 0)
        ).apply(state)
    with pytest.raises(CouplingError, match="changes the propagation"):
        Mirror(
            **CONDUCTOR, incident=(0, 0, 1), outgoing=(0, 0, 1), s_axis=(0, 1, 0)
        ).apply(state)
    with pytest.raises(CouplingError, match="singular values"):
        Mirror(
            1.2, 1.0, incident=(0, 0, 1), outgoing=(0, 0, -1), s_axis=(0, 1, 0)
        ).apply(state)
    with pytest.raises(CouplingError, match="singular values"):
        PolarisationTransform(np.array([[1.0, 1.0], [0.0, 1.0]])).apply(state)
    with pytest.raises(CouplingError, match="2x2"):
        PolarisationTransform(np.eye(3)).apply(state)
    cartesian = FreeGrid(1e-3, 16, 1e-3, 16)
    with pytest.raises(CouplingError, match="oblique"):
        Mirror(
            **CONDUCTOR,
            incident=(0, 0, 1),
            outgoing=(0, 0, -1),
            s_axis=(1, 1, 0),
        ).apply(beam(cartesian, 0.3e-3))
    odd = FreeGrid(1e-3, 15, 1e-3, 16)
    with pytest.raises(CouplingError, match="odd sample count"):
        Mirror(
            **CONDUCTOR, incident=(0, 0, 1), outgoing=(0, 0, -1), s_axis=(0, 1, 0)
        ).apply(beam(odd, 0.3e-3))


def test_polarisation_transform_promotes_a_scalar_state_and_keeps_energy(
    beam: BeamFactory, centre: int
):
    space = RadialGrid(1e-3, 32)
    state = beam(space, 0.3e-3)
    quarter = np.array([[1.0, 0.0], [0.0, 1j]])
    kept = PolarisationTransform(quarter).apply(state)
    assert kept.state.n_pol == 1
    rotation = np.array(
        [[math.cos(0.3), -math.sin(0.3)], [math.sin(0.3), math.cos(0.3)]]
    )
    rotated = PolarisationTransform(rotation).apply(state)
    assert rotated.state.n_pol == 2
    field = _lab_field(rotated.state, 0, centre)
    original = _lab_field(state, 0, centre)
    np.testing.assert_allclose(field[:2], rotation @ original[:2], rtol=1e-14)
    report = rotated.report
    assert abs(report.specified_loss) <= 1e-14 * report.energy_in
    assert abs(report.approximation_error) <= 1e-14 * report.energy_in
    polariser = PolarisationTransform(np.diag([math.sqrt(0.3), 0.0])).apply(state)
    assert polariser.report.energy_out == pytest.approx(
        0.3 * polariser.report.energy_in, rel=1e-12
    )


def test_fresnel_interface_conserves_energy_and_tracks_the_medium(
    beam: BeamFactory, grid: EnvelopeGrid, air: SpatialMedium
):
    glass = SpatialMedium(1.5)
    space = RadialGrid(4e-3, 64)
    state = beam(space, 1e-3)
    interface = PlanarInterface(air, glass)
    result = interface.apply(state)
    report = result.report
    reflectance, transmittance = 0.04, 1.5 * (2 / 2.5) ** 2
    assert reflectance + transmittance == pytest.approx(1.0, abs=4 * EPS)
    assert report.diagnostics["fresnel_defect"] <= 4 * EPS
    assert report.specified_loss == pytest.approx(
        reflectance * report.energy_in, rel=1e-12
    )
    # A 1 mm beam's obliquity theta^2 ~ 6e-8 is all that departs from R + T = 1.
    assert report.energy_out == pytest.approx(
        transmittance * report.energy_in, rel=1e-7
    )
    assert abs(report.approximation_error) <= 1e-7 * report.energy_in
    assert result.state.medium is glass
    with pytest.raises(CouplingError, match="applied once"):
        interface.apply(result.state)
    with pytest.raises(CouplingError, match="PlanarInterface"):
        FreeSpace(0.1, air).apply(result.state)
    FreeSpace(0.1, glass).apply(result.state)
    with pytest.raises(CouplingError, match="second medium absorbs"):
        PlanarInterface(air, SpatialMedium(1.5 + 0.01j)).apply(state)
    assert grid.n_omega > 0


def test_an_interface_takes_no_medium_that_varies_across_the_beam(
    beam: BeamFactory, air: SpatialMedium
):
    graded = SpatialMedium(1.5, profile=PowerLawProfile(1e-3, 25e-6))
    state = beam(RadialGrid(4e-3, 64), 1e-3)
    with pytest.raises(CouplingError, match="varies across the beam"):
        PlanarInterface(air, graded).apply(state)


def test_spectral_transfer_attenuates_by_its_squared_modulus(
    beam: BeamFactory, grid: EnvelopeGrid
):
    space = RadialGrid(1e-3, 32)
    state = beam(space, 0.3e-3)
    lossy = Material("SiO2", 0.02, 800e-9, loss=True)
    result = SpectralTransfer(lossy).apply(state)
    band = grid.active_mask & (grid.omega > 0)
    factor = np.abs(lossy(grid.omega[band])) ** 2
    report = result.report
    np.testing.assert_allclose(
        report.spectrum_out[band], factor * report.spectrum_in[band], rtol=1e-12
    )
    # Silica absorbs too little over 2 cm at 800 nm for the energies to differ by more
    # than their rounding, so the loss is held at the rounding of energy_in.
    assert report.specified_loss == pytest.approx(
        report.energy_in - report.energy_out,
        rel=1e-12,
        abs=16 * EPS * report.energy_in,
    )
    assert report.calibration[0].removes_delay is True
    assert report.calibration[0].removes_phase is False


def test_phase_only_transfer_is_invariant_and_efficiency_is_per_frequency(
    beam: BeamFactory, grid: EnvelopeGrid
):
    space = RadialGrid(1e-3, 32)
    gdd = TaylorPhase((0.0, 0.0, 500e-30), 800e-9)
    narrow = beam(space, 0.3e-3, fwhm=60e-15)
    broad = beam(space, 0.3e-3, fwhm=15e-15, wavelength=790e-9)
    invariant = SpectralTransfer(gdd).apply(narrow).report
    assert invariant.energy_out == pytest.approx(invariant.energy_in, rel=1e-14)
    assert invariant.specified_loss == pytest.approx(0.0, abs=1e-14 * 1e-6)

    def efficiency(omega: np.ndarray) -> np.ndarray:
        return 0.5 + 0.4 * np.tanh((omega - 2.355e15) / 5e13)

    band = grid.active_mask & (grid.omega > 0)
    ratios = []
    for plane in (narrow, broad):
        report = (
            SpectralTransfer(gdd, efficiency=efficiency, predict_loss=True)
            .apply(plane)
            .report
        )
        np.testing.assert_allclose(
            report.spectrum_out[band],
            efficiency(grid.omega[band]) * report.spectrum_in[band],
            rtol=1e-12,
        )
        ratios.append(report.energy_out / report.energy_in)
    # The broadband efficiency depends on the spectrum it is applied to.
    assert abs(ratios[0] - ratios[1]) > 1e-2


def test_spectral_transfer_refusals_and_records(beam: BeamFactory, grid: EnvelopeGrid):
    space = RadialGrid(1e-3, 32)
    state = beam(space, 0.3e-3)
    gdd = TaylorPhase((0.0, 0.0, 500e-30), 800e-9)
    with pytest.raises(CouplingError, match="explicit efficiency"):
        SpectralTransfer(gdd, predict_loss=True).apply(state)
    with pytest.raises(CouplingError, match="twice"):
        SpectralTransfer(Material("SiO2", 1e-3, loss=True), efficiency=0.9).apply(state)
    with pytest.raises(CouplingError, match=r"\[0, 1\]"):
        SpectralTransfer(gdd, efficiency=1.2).apply(state)
    with pytest.raises(CouplingError, match="calibration"):
        apply_sequence(state, [lambda omega: np.ones_like(omega, dtype=complex)])
    record = SpectralCalibration(True, True, 800e-9, "measured compressor")
    custom = SpectralTransfer(
        lambda omega: np.exp(1j * 1e-30 * (omega - 2.35e15) ** 2), calibration=record
    ).apply(state)
    assert custom.report.calibration == (record,)
    inverse = SpectralTransfer(ChirpedMirror.lookup("PC70").bounces(-2)).apply(state)
    assert inverse.report.reconstruction
    assert inverse.report.calibration[0].removes_phase is True
    negative = SpectralTransfer(Material("SiO2", -1e-3, 800e-9)).apply(state)
    assert negative.report.reconstruction
    chained = SpectralTransfer(Chain((gdd, Material("SiO2", -1e-3)))).apply(state)
    assert chained.report.reconstruction
    assert chained.report.calibration[1].removes_delay is False
    grating = GratingPair(
        600e3,
        0.01,
        littrow_angle(600e3, 800e-9),
        800e-9,
        band=(790e-9, 810e-9),
    )
    selected = SpectralTransfer(grating).apply(state).report
    band = grid.active_mask & (grid.omega > 0)
    wavelength = 2 * math.pi * C / grid.omega[band]
    outside = (wavelength < 790e-9) | (wavelength > 810e-9)
    assert selected.removed == pytest.approx(
        float(np.sum(selected.spectrum_in[band][outside])), rel=1e-12
    )
    assert selected.calibration[0].removes_phase is True
    assert abs(selected.approximation_error) <= 1e-14 * selected.energy_in


def test_thin_screens_stay_inside_their_certificates(beam: BeamFactory):
    space = RadialGrid(4e-3, 256)
    state = beam(space, 1e-3)
    lens = ThinLens(0.5, model_error=1e-3).apply(state)
    certificate = lens.report.certificate
    assert certificate is not None
    # A phase screen keeps U_0; its axial-energy change stays inside the defects.
    assert lens.report.specified_loss == 0.0
    assert abs(lens.report.approximation_error) <= (
        certificate.defect_in + certificate.defect_out
    )
    aperture = Aperture(1e-3, model_error=1e-2, edge=0.1e-3, kind="tanh").apply(state)
    certificate = aperture.report.certificate
    assert certificate is not None
    assert aperture.report.specified_loss > 0
    # L0 minus the axial decrement is bounded by the same defects (SEP 31 4.6).
    assert abs(aperture.report.approximation_error) <= (
        certificate.defect_in + certificate.defect_out
    )
    chromatic = ThinLens(lambda omega: 0.5 * (omega / 2.35e15) ** 2, model_error=1e-3)
    assert chromatic.apply(state).report.element == "ThinLens(chromatic f)"


def test_thin_screen_refusals(beam: BeamFactory, grid: EnvelopeGrid):
    space = RadialGrid(4e-3, 256)
    state = beam(space, 1e-3)
    with pytest.raises(CouplingError, match="model_error"):
        ThinLens(0.5, model_error=1e-7).apply(state)
    with pytest.raises(CouplingError, match=r"\(0, 1\)"):
        ThinLens(0.5, model_error=0.0).apply(state)
    with pytest.raises(CouplingError, match="Nyquist"):
        ThinLens(5e-3, model_error=0.5).apply(state)
    with pytest.raises(CouplingError, match="nonzero focal"):
        ThinLens(0.0, model_error=1e-3).apply(state)
    with pytest.raises(CouplingError, match="passive"):
        TransmissionMask(np.full(space.n_r, 1.1), model_error=1e-3).apply(state)
    with pytest.raises(CouplingError, match="unit modulus"):
        TransmissionMask(
            np.full(space.n_r, 0.5), model_error=1e-3, phase_only=True
        ).apply(state)
    with pytest.raises(CouplingError, match="n_nodes"):
        TransmissionMask(np.ones(3), model_error=1e-3).apply(state)
    with pytest.raises(CouplingError, match="broadcast"):
        TransmissionMask(lambda x, y, omega: np.ones(3), model_error=1e-3).apply(
            state.with_spectrum(state.spectrum, space=space)
        )


def test_radial_grids_refuse_symmetry_breaking(beam: BeamFactory):
    space = RadialGrid(4e-3, 64)
    state = beam(space, 1e-3)
    with pytest.raises(CouplingError, match="azimuth"):
        TransmissionMask(
            lambda x, y, omega: np.exp(-((x / 2e-3) ** 2))[:, None] + 0 * omega,
            model_error=1e-2,
        ).apply(state)
    symmetric = TransmissionMask(
        lambda x, y, omega: np.exp(-((x**2 + y**2) / 4e-6))[:, None] + 0 * omega,
        model_error=1e-2,
    ).apply(state)
    assert symmetric.report.specified_loss > 0
    with pytest.raises(CouplingError, match="off-axis"):
        Aperture(1e-3, model_error=1e-2, centre=(1e-4, 0.0)).apply(state)
    with pytest.raises(CouplingError, match="cylindrical symmetry"):
        Alignment(displacement=(1e-4, 0.0)).apply(state)
    with pytest.raises(CouplingError, match="cylindrical symmetry"):
        Alignment(tilt=(1e-3, 0.0), model_error=1e-3).apply(state)
    assert Alignment().apply(state).report.element == "Alignment(none)"


def test_cartesian_masks_and_alignment_refusals(beam: BeamFactory):
    space = FreeGrid(1.5e-3, 32, 1.5e-3, 32)
    state = beam(space, 0.3e-3)
    offset = Aperture(
        0.3e-3, model_error=0.05, edge=50e-6, kind="rcos", centre=(0.1e-3, 0.0)
    ).apply(state)
    assert offset.report.specified_loss > 0
    phase = TransmissionMask(
        lambda x, y, omega: np.exp(1j * 1e3 * x)[:, None] + 0 * omega,
        model_error=1e-3,
        phase_only=True,
    ).apply(state)
    assert phase.report.specified_loss == 0.0
    with pytest.raises(CouplingError, match="tilt"):
        Alignment(tilt=(1e-3, 0.0)).apply(state)
    with pytest.raises(CouplingError, match="finite"):
        Alignment(tilt=(2.0, 0.0), model_error=1e-3).apply(state)


def test_state_validation(grid: EnvelopeGrid, air: SpatialMedium, beam: BeamFactory):
    space = RadialGrid(1e-3, 16)
    zero = np.zeros((16, 1, grid.n_omega), complex)
    line = LineGrid(1e-3, 16)
    accepted = SpatialState(grid, line, zero, air)
    assert accepted.space is line
    object.__setattr__(accepted, "space", PlaneWaveGrid())
    with pytest.raises(CouplingError, match="radial, Cartesian or line field plane"):
        accepted.__post_init__()
    with pytest.raises(CouplingError, match="shape"):
        SpatialState(grid, space, np.zeros((15, 1, grid.n_omega), complex), air)
    outside = zero.copy()
    outside[0, 0, np.flatnonzero(~grid.active_mask)[0]] = 1.0
    with pytest.raises(CouplingError, match="outside the active band"):
        SpatialState(grid, space, outside, air)
    taper = SpatialMedium("Ar", Linear(1.0, 2.0, 0.1))
    with pytest.raises(CouplingError, match="homogeneous"):
        SpatialState(grid, space, zero, taper)
    with pytest.raises(CouplingError, match="right-handed"):
        SpatialState(grid, space, zero, air, np.diag([1.0, 1.0, -1.0]))
    with pytest.raises(CouplingError, match="held shift"):
        SpatialState(grid, space, zero, air, held=(0.0, float("nan")))
    held = SpatialState(grid, space, zero, air, held=(1e-4, 0))
    three = SpatialState(grid, space, zero, air)
    object.__setattr__(three, "held", (0.0, 0.0, 0.0))
    with pytest.raises(CouplingError, match="held shift"):
        three.__post_init__()
    assert held.with_spectrum(zero).held == (1e-4, 0.0)
    assert held.with_spectrum(zero, held=(0.0, 0.0)).held == (0.0, 0.0)
    state = beam(space, 0.3e-3)
    assert state.held == (0.0, 0.0)
    assert not state.spectrum.flags.writeable
    assert not state.frame.flags.writeable
    with pytest.raises(CouplingError, match="neither"):
        apply_sequence(state, [3])


def test_nonfinite_and_out_of_range_inputs_are_refused(
    beam: BeamFactory, grid: EnvelopeGrid, air: SpatialMedium
):
    space = RadialGrid(1e-3, 32)
    state = beam(space, 0.3e-3)
    with pytest.raises(CouplingError, match="finite on every band"):
        ThinLens(lambda omega: np.full(omega.shape, np.nan), model_error=1e-3).apply(
            state
        )
    with pytest.raises(CouplingError, match="transmission must be finite"):
        TransmissionMask(np.full(space.n_r, np.nan), model_error=1e-3).apply(state)
    with pytest.raises(CouplingError, match="finite"):
        PolarisationTransform(np.full((2, 2), np.inf)).apply(state)
    record = SpectralCalibration(None, None, None)
    with pytest.raises(CouplingError, match=r"\|H\| <= 1"):
        SpectralTransfer(
            lambda omega: np.full(omega.shape, 2.0 + 0j), calibration=(record,)
        ).apply(state)
    unknown_member = Chain((lambda omega: np.ones(omega.shape, complex),))
    declared = SpectralTransfer(unknown_member, calibration=record).apply(state)
    assert declared.report.energy_out == pytest.approx(
        declared.report.energy_in, rel=1e-14
    )
    with pytest.raises(CouplingError, match="known optics element"):
        SpectralTransfer(Chain((lambda omega: np.ones(omega.shape, complex),))).apply(
            state
        )
    with pytest.raises(CouplingError, match="finite"):
        FreeSpace(math.inf, air).apply(state)
    unknown = FreeSpace(0.1, air)
    object.__setattr__(unknown, "output_method", "spherical")
    with pytest.raises(CouplingError, match="output_method"):
        unknown.apply(state)
    with pytest.raises(CouplingError, match="frame_phase must be finite"):
        FreeSpace(0.1, air, frame_phase=math.nan).apply(state)
    with pytest.raises(CouplingError, match="frame_delay must be finite"):
        FreeSpace(0.1, air, frame_delay=math.inf).apply(state)
    unknown = FreeSpace(0.1, air)
    object.__setattr__(unknown, "beyond_window", "clip")
    with pytest.raises(CouplingError, match="beyond_window"):
        unknown.apply(state)
    samples = np.ones((space.n_r, int(np.sum(grid.active_mask & (grid.omega > 0)))))
    sampled = TransmissionMask(0.5 * samples, model_error=1e-3).apply(state)
    assert sampled.report.energy_out == pytest.approx(
        0.25 * sampled.report.energy_in, rel=1e-10
    )


def test_a_field_with_no_forward_flux_cannot_be_certified(
    grid: EnvelopeGrid, air: SpatialMedium
):
    space = RadialGrid(10e-6, 64)
    band = grid.active_mask & (grid.omega > 0)
    spectrum = np.zeros((space.n_r, 1, grid.n_omega), complex)
    # Every column beyond the largest band wave number is nonpropagating.
    beyond = space.k_r > 1.1 * np.max(grid.omega[band]) / C
    spectrum[beyond, 0, :] = band
    state = SpatialState(grid, space, spectrum, air)
    with pytest.raises(CouplingError, match="no forward flux"):
        ThinLens(1.0, model_error=1e-3).apply(state)


MASK_NODES = 64
"""Nodes per axis of the mask plane in the offline comparison."""

MASK_SPACING = 40e-6
"""The node spacing of that plane, m."""

MASK_WAIST = 3e-4
"""The 1/e^2 intensity radius of its Gaussian, m."""

MASK_DISTANCE = 0.25
"""The distance the statistic's map uses, m."""


def _statistic_share(apertures, grid, centre):
    """Return an aperture's share of a far-field statistic's beam at one bin.

    A spectrum on the columns whose images land on the mask plane's nodes at that bin,
    with the amplitude the mask-plane Gaussian has there; the bin stands alone, since
    the map is chromatic.
    """
    scale = MASK_DISTANCE * C / grid.omega[centre]
    half_span = np.pi * scale / MASK_SPACING
    columns = FreeGrid(
        half_span, MASK_NODES, half_span, MASK_NODES, collar_fraction=0.0
    )
    kappa_x = -np.tile(columns.k_x, columns.n_y)
    kappa_y = -np.repeat(columns.k_y, columns.n_x)
    field = np.zeros((columns.n_columns, 1, grid.n_omega), dtype=complex)
    field[:, 0, centre] = np.exp(
        -(((scale * kappa_x) ** 2 + (scale * kappa_y) ** 2) / MASK_WAIST**2)
    )
    spec = StatsSpec(names=("aperture_spectrum", "beam_spectrum"), apertures=apertures)
    flux = SpatialFlux.resolve(grid, columns, SpatialMedium())
    values = collect(spec, grid, SavedPlane(z=0.0, field=field), flux=flux)
    return values["aperture_spectrum"][0, centre] / values["beam_spectrum"][centre]


@pytest.mark.parametrize(
    "case",
    [
        ("half_plane_x_ge", None, (1.1e-4, 0.0), {}),
        ("half_plane_x_lt", None, (1.1e-4, 0.0), {}),
        ("half_plane_y_ge", None, (0.0, -9e-5), {}),
        ("half_plane_y_lt", None, (0.0, -9e-5), {}),
        ("half_plane_x_ge", None, (1.1e-4, 0.0), {"edge": 6e-5, "kind": "tanh"}),
        ("rectangle", (5.1e-4, 3.1e-4), (5e-5, 0.0), {}),
        ("rectangle", (5.1e-4, 3.1e-4), (5e-5, 0.0), {"edge": 6e-5, "kind": "rcos"}),
        (
            "rectangle",
            (5.1e-4, 3.1e-4),
            (5e-5, 0.0),
            {"edge": 2e-5, "kind": "tanh", "weighting": "quadrature"},
        ),
        ("ellipse", (5.1e-4, 3.1e-4), (5e-5, 0.0), {}),
        ("ellipse", (5.1e-4, 3.1e-4), (5e-5, 0.0), {"edge": 6e-5, "kind": "rcos"}),
    ],
)
def test_the_offline_aperture_agrees_with_the_statistic(
    beam: BeamFactory, grid: EnvelopeGrid, centre: int, case
):
    # An offline mask in the plane, and the far-field statistic of the columns whose
    # images land on that plane's nodes. Both sum W^p over one lattice with Gaussian
    # weights. Their assumptions meet where the obliquity is one: each measure's axial
    # flux departs from the plain sum by at most theta^2 / 2, with theta = pi c /
    # (omega dx) on the mask's grid: 4.9e-5 here. The edges sit between the nodes, so
    # the two lattices' rounding cannot move a hard decision.
    shape, extent, at, options = case
    half_span = MASK_NODES * MASK_SPACING / 2
    space = FreeGrid(half_span, MASK_NODES, half_span, MASK_NODES, collar_fraction=0.0)
    state = beam(space, MASK_WAIST)
    report = (
        Aperture(0.0, model_error=0.9, centre=at, shape=shape, extent=extent, **options)
        .apply(state)
        .report
    )
    offline = report.spectrum_out[centre] / report.spectrum_in[centre]
    edge = options.get("edge")
    statistic = _statistic_share(
        ApertureSet(
            centres=[list(at)],
            diameters=[0.0],
            distances=[MASK_DISTANCE],
            shapes=(shape,),
            extents=None if extent is None else [list(extent)],
            edges=None if edge is None else [edge],
            profile=options.get("kind", "hard"),
            weighting=options.get("weighting", "amplitude"),
        ),
        grid,
        centre,
    )
    assert 0.0 < statistic < 1.0
    assert offline == pytest.approx(statistic, abs=1e-4)


@pytest.mark.parametrize(
    ("space", "options", "message"),
    [
        (RadialGrid(4e-3, 64), {"shape": "half_plane_x_ge"}, "cylindrical symmetry"),
        (
            RadialGrid(4e-3, 64),
            {"shape": "rectangle", "extent": (1e-3, 1e-3)},
            "cylindrical symmetry",
        ),
        (
            FreeGrid(4e-3, 32, 4e-3, 32),
            {"radius": 1e-3, "shape": "half_plane_x_ge"},
            "radius",
        ),
        (FreeGrid(4e-3, 32, 4e-3, 32), {"shape": "rectangle"}, "positive full widths"),
        (
            FreeGrid(4e-3, 32, 4e-3, 32),
            {"shape": "ellipse", "extent": (1e-3, 0.0)},
            "positive full widths",
        ),
        (
            FreeGrid(4e-3, 32, 4e-3, 32),
            {"shape": "half_plane_x_ge", "extent": (1e-3, 1e-3)},
            "needs no extent",
        ),
        (
            FreeGrid(4e-3, 32, 4e-3, 32),
            {"shape": "half_plane_x_lt", "centre": (0.0, 1e-3)},
            "other centre must be zero",
        ),
        (
            FreeGrid(4e-3, 32, 4e-3, 32),
            {"radius": 1e-3, "extent": (1e-3, 1e-3)},
            "a circle has a radius",
        ),
        (
            FreeGrid(4e-3, 32, 4e-3, 32),
            {"shape": "half_plane_x_lt", "centre": (float("nan"), 0.0)},
            "centre must be finite",
        ),
        (
            FreeGrid(4e-3, 32, 4e-3, 32),
            {"radius": 1e-3, "centre": (float("inf"), 0.0)},
            "centre must be finite",
        ),
        (
            FreeGrid(4e-3, 32, 4e-3, 32),
            {"shape": "ellipse", "extent": (float("nan"), 1e-3)},
            "positive full widths",
        ),
    ],
)
def test_a_shaped_aperture_refuses_by_name(beam: BeamFactory, space, options, message):
    state = beam(space, 5e-4)
    arguments = {"radius": 0.0, "model_error": 0.9, **options}
    with pytest.raises(CouplingError, match=message):
        Aperture(**arguments).apply(state)


def test_a_half_plane_refuses_a_supergauss_edge_offline(beam: BeamFactory):
    state = beam(FreeGrid(4e-3, 32, 4e-3, 32), 5e-4)
    with pytest.raises(CouplingError, match="a half-plane has none"):
        Aperture(
            0.0, model_error=0.9, edge=4.0, kind="supergauss", shape="half_plane_x_ge"
        ).apply(state)


def test_naming_the_default_circle_records_nothing_new():
    named = Aperture(1e-3, model_error=0.1, shape="circle")
    assert named.shape is None
    assert serialise(named) == serialise(Aperture(1e-3, model_error=0.1))


# --------------------------------------- the exact flux in screens and Jones maps
#
# SEP 62 section 4.2: the thin-screen certificate (V27) and the uniform maps (V28).


def _carrier(grid: TimeGrid) -> int:
    return int(np.argmin(np.abs(grid.omega - grid.omega0)))


def _wave_number(grid: TimeGrid) -> float:
    """Return the vacuum wave number of the bin nearest the carrier, rad/m."""
    return float(grid.omega[_carrier(grid)]) / C


def _one_bin(space, grid, field, medium=None) -> SpatialState:
    """Return a state holding ``field``, (n_columns, 2), on the carrier's bin alone."""
    spectrum = np.zeros((space.n_columns, 2, grid.n_omega), complex)
    spectrum[:, :, _carrier(grid)] = field
    return SpatialState(grid, space, spectrum, medium or SpatialMedium())


def _random_columns(space, grid, rng, *, reach=0.9, medium=None) -> SpatialState:
    """Return random content on the columns with ``q`` below ``reach`` times k_0."""
    size = np.sqrt(np.asarray(space.kperp_sq)) / _wave_number(grid)
    shape = (space.n_columns, 2)
    noise = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    return _one_bin(space, grid, noise * (size < reach)[:, None], medium)


def _column_energies(state: SpatialState) -> np.ndarray:
    """Return the exact flux of every column at the carrier, unscaled."""
    flux = SpatialFlux.resolve(state.grid, state.space, state.medium)
    density = column_flux(
        state.spectrum, flux.admittance(), state.grid.omega, state.space
    )
    return density[:, _carrier(state.grid)]


def _random_unitary(rng) -> np.ndarray:
    return np.linalg.qr(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)))[0]


SWAP = PolarisationTransform(np.array([[0.0, 1.0], [1.0, 0.0]]))
LONG_LINE = LineGrid(1.2e-3, 2**13)
# Nodes 0.5 um apart: the columns reach 0.8 of k_0 along each axis, and 1.12 of it on
# the diagonal, past cutoff in vacuum. The width keeps every column off cutoff itself.
OBLIQUE_SPACES = [
    pytest.param(LineGrid(16.1e-6, 64), id="line"),
    pytest.param(FreeGrid(16.1e-6, 64, 16.1e-6, 64), id="cartesian"),
]


def _grating_case(
    grid, jones, *, depth=0.02, cosine=0.05, width=200e-6, space=LONG_LINE
):
    """Return a beam on a line and a phase grating whose first orders are at `cosine`.

    Each order holds ``(depth / 2)**2`` of the light, 1e-4 for the default.
    """
    x = np.asarray(space.x)
    beam = np.fft.fft(np.exp(-((x / width) ** 2)))
    state = _one_bin(space, grid, beam[:, None] * np.asarray(jones))
    band = int(np.count_nonzero(grid.active_mask & (grid.omega > 0)))
    phase = depth * np.cos(math.sqrt(1 - cosine**2) * _wave_number(grid) * x)
    return state, np.repeat(np.exp(1j * phase)[:, None], band, axis=1)


def _screened(state, screen, model_error):
    """Apply a phase screen directly: `TransmissionMask` takes no line plane."""
    return _apply_screen(
        state, screen, element="grating", model_error=model_error, phase_only=True
    ).report


def _change_and_bound(report) -> tuple[float, float]:
    """Return a screen's change of energy and its certified bound, over the input."""
    certificate = report.certificate
    bound = certificate.defect_in + certificate.defect_out
    return report.energy_out / report.energy_in - 1, bound / report.energy_in


def test_a_grating_that_scatters_p_light_to_grazing_is_refused(grid: EnvelopeGrid):
    # The grating puts 2e-4 of the beam at cos(theta) = 0.05. An s wave there loses
    # 0.95 of its flux, 1.9e-4 of the beam's; a p wave's is 20 times what it was,
    # 3.8e-3 more. The beam's own spread of angles, 1.3e-3 rad, moves the steep
    # order's cosine, over which 1/cos is averaged: a few per cent.
    admitted = _screened(*_grating_case(grid, (0.0, 1.0)), 1e-3)
    change, bound = _change_and_bound(admitted)
    assert change == pytest.approx(-1.9e-4, rel=0.02)
    assert abs(change) <= bound < 1e-3
    state, screen = _grating_case(grid, (1.0, 0.0))
    with pytest.raises(CouplingError, match=r"thin-screen defect is 3\.\d+e-03"):
        _screened(state, screen, 1e-3)
    change, bound = _change_and_bound(_screened(state, screen, 1e-2))
    assert change == pytest.approx(3.9e-3, rel=0.02)
    assert bound == pytest.approx(3.9e-3, rel=0.02)


def test_no_grating_changes_the_flux_by_more_than_its_certificate():
    # One bin holds the light: a few of them, and a quarter of the line, are enough.
    grid = EnvelopeGrid.from_limits(0.1, 800e-9, (750e-9, 850e-9), 20e-15)
    space = LineGrid(0.3e-3, 2**11)
    rng = np.random.default_rng(5)
    closest = 0.0
    for _ in range(300):
        angle, phase = rng.uniform(0, 2 * np.pi, 2)
        case = _grating_case(
            grid,
            (np.cos(angle), np.sin(angle) * np.exp(1j * phase)),
            depth=10 ** rng.uniform(-3, -0.5),
            cosine=rng.uniform(0.05, 1.0),
            width=rng.uniform(15e-6, 60e-6),
            space=space,
        )
        change, bound = _change_and_bound(_screened(*case, 0.99))
        # Each energy is a sum of 2048 positive terms, rounded to 1e-13 at most.
        assert abs(change) <= bound + 1e-12
        closest = max(closest, abs(change) / bound)
    assert closest > 0.99  # Reached: no smaller bound would do.


def test_the_certificate_is_the_same_on_a_radial_and_a_cartesian_grid(
    beam: BeamFactory,
):
    # The s and the p defects have opposite signs: added before the magnitude they
    # would cancel on a ring, and certify the lens at the fourth order in the angle.
    radial, cartesian = RadialGrid(120e-6, 128), FreeGrid(120e-6, 96, 120e-6, 96)
    defects = []
    for space, jones in (
        (radial, (1.0,)),
        (cartesian, (1.0,)),
        (cartesian, (1 / math.sqrt(2), 1j / math.sqrt(2))),
    ):
        report = ThinLens(1e-3, model_error=0.05).apply(beam(space, 20e-6, jones=jones))
        certificate = report.report.certificate
        assert certificate is not None
        assert not hasattr(certificate, "cone_cosine")
        defects.append(certificate.defect_out / report.report.energy_in)
    # Half the mean square angle: w / f over the lens's focus and lambda / (pi w) of
    # the diffraction. The bandwidth and the next order in the angle are within 2 %.
    expected = 0.5 * ((20e-6 / 1e-3) ** 2 / 2 + 2 / (2 * np.pi / 800e-9 * 20e-6) ** 2)
    assert defects == pytest.approx([expected] * 3, rel=0.02)


@pytest.mark.parametrize("index", [1.0, 1.5 + 0.5j])
@pytest.mark.parametrize("space", OBLIQUE_SPACES)
def test_the_defect_adds_each_waves_departure_in_magnitude(
    space, index, grid: EnvelopeGrid
):
    # Against s and p waves built separately, their flux from E x H* and k x E.
    rng = np.random.default_rng(8)
    medium = SpatialMedium(material=index)
    state = _random_columns(space, grid, rng, reach=2.0, medium=medium)
    field = state.spectrum[:, :, _carrier(grid)]
    q_x, q_y = -np.tile(space.k_x, space.n_y), -np.repeat(space.k_y, space.n_x)
    size = np.hypot(q_x, q_y)
    unit = np.stack([q_x, q_y], axis=1) / np.where(size > 0, size, 1.0)[:, None]
    p_part = np.sum(unit * field, axis=1)[:, None] * unit
    omega = grid.omega[_carrier(grid)]
    k_z = np.sqrt((index * _wave_number(grid)) ** 2 - size**2 + 0j)
    expected = 0.0
    for part in (p_part, field - p_part):
        flux = poynting(q_x, q_y, k_z, omega, part[:, 0], part[:, 1])
        reference = np.real(index) * np.sum(np.abs(part) ** 2, axis=1)
        # An evanescent wave carries no flux, and its defect is its whole content.
        expected += np.sum(np.abs(np.where(np.real(k_z) > 0, flux, 0.0) - reference))
    content = reference_content(state, plane_flux(state))
    joules = Attenuator(1.0).apply(state).report.energy_in
    scale = joules / np.sum(_column_energies(state))
    # The test's own E x H* cancels a few digits near grazing.
    assert content.defect == pytest.approx(scale * expected, rel=1e-12)
    cutoff = np.sum(np.abs(field[np.real(k_z) == 0]) ** 2)
    assert content.evanescent == pytest.approx(scale * cutoff, rel=1e-12)


@pytest.mark.parametrize("space", OBLIQUE_SPACES)
def test_a_unitary_map_keeps_the_flux_of_every_wave(space, grid: EnvelopeGrid):
    rng = np.random.default_rng(1)
    state = _random_columns(space, grid, rng)
    before = _column_energies(state)
    for _ in range(4):
        result = PolarisationTransform(_random_unitary(rng)).apply(state)
        # Two square roots and two 2x2 products per column.
        np.testing.assert_allclose(
            _column_energies(result.state), before, rtol=1e-13, atol=0
        )
        report = result.report
        assert abs(report.specified_loss) <= 1e-13 * report.energy_in
    scaled = PolarisationTransform(0.8j * np.eye(2)).apply(state).state
    # A multiple of the identity leaves every wave's direction and frame alone: the
    # plain product, to the bit.
    band = grid.active_mask & (grid.omega > 0)
    np.testing.assert_array_equal(
        scaled.spectrum[..., band], np.conj(0.8j) * state.spectrum[..., band]
    )


@pytest.mark.parametrize("space", OBLIQUE_SPACES)
def test_a_passive_map_never_reports_a_negative_loss(space, grid: EnvelopeGrid):
    rng = np.random.default_rng(3)
    band = grid.active_mask & (grid.omega > 0)
    noise = rng.normal(size=(2, space.n_columns, 2, grid.n_omega))
    k_0 = grid.omega[band] / C
    live = np.zeros((space.n_columns, grid.n_omega), bool)
    live[:, band] = np.asarray(space.kperp_sq)[:, None] < (0.999 * k_0) ** 2
    spectrum = (noise[0] + 1j * noise[1]) * live[:, None, :]
    state = SpatialState(grid, space, spectrum, SpatialMedium())
    for _ in range(8):
        singular = np.diag(rng.uniform(0.0, 1.0, 2))
        singular[0, 0] = rng.choice([1.0, singular[0, 0]])
        jones = _random_unitary(rng) @ singular @ _random_unitary(rng)
        report = PolarisationTransform(jones).apply(state).report
        loss = report.spectrum_in - report.spectrum_out
        # Rounding of sums over the columns, whose maps round to a few eps.
        assert np.all(loss >= -1e-13 * report.spectrum_in)
        assert report.specified_loss >= -1e-13 * report.energy_in
        assert abs(report.approximation_error) <= 1e-13 * report.energy_in


@pytest.mark.parametrize("space", OBLIQUE_SPACES)
def test_a_half_wave_map_turns_an_oblique_s_wave_into_p_without_gain(
    space, grid: EnvelopeGrid
):
    # One wave near 30 degrees in the x-z plane. Applied to (E_x, E_y) as they are, the
    # map would raise its flux by 1 / cos^2(theta) = 4/3.
    column = round(math.sin(math.pi / 6) * _wave_number(grid) / float(space.k_x[1]))
    field = np.zeros((space.n_columns, 2), complex)
    field[column] = (0.0, 1.0)
    state = _one_bin(space, grid, field)
    turned = SWAP.apply(state)
    # One column's few products.
    assert turned.report.energy_out == pytest.approx(turned.report.energy_in, rel=1e-14)
    cosine = math.sqrt(1 - (float(space.k_x[column]) / _wave_number(grid)) ** 2)
    assert cosine == pytest.approx(math.cos(math.pi / 6), abs=0.02)  # the columns' step
    # The p wave's transverse part is cos(theta) of its field.
    assert turned.state.spectrum[column, 0, _carrier(grid)] == pytest.approx(
        cosine, rel=1e-14
    )
    back = SWAP.apply(turned.state)
    np.testing.assert_allclose(back.state.spectrum, state.spectrum, atol=1e-15)


@pytest.mark.parametrize("space", OBLIQUE_SPACES)
@pytest.mark.parametrize("s_axis", [(0, 1, 0), (1, 0, 0)])
def test_a_lossless_mirror_keeps_the_flux(space, s_axis, grid: EnvelopeGrid):
    # The columns off both axes reach their images, the Nyquist column and its
    # neighbour included.
    state = _random_columns(space, grid, np.random.default_rng(2))
    assert np.any(state.spectrum[space.n_x // 2 : space.n_x // 2 + 2])
    outgoing = np.cross(s_axis, (0, 0, 1))
    for r_p, r_s in ((1.0, 1j), (1.0, 1.0), (1.0, -1.0)):
        report = Mirror(r_p, r_s, (0, 0, 1), outgoing, s_axis).apply(state).report
        # As for a unitary map, summed over the columns.
        assert report.energy_out == pytest.approx(report.energy_in, rel=1e-13)


def test_a_perfect_conductor_acts_as_before_but_on_the_nyquist_column(
    grid: EnvelopeGrid,
):
    # 32 nodes 0.7 um apart put the Nyquist column at 35 degrees. The image x -> -x
    # maps it to itself, so the reflected direction is not on the grid.
    space = FreeGrid(11.2e-6, 32, 11.2e-6, 32)
    state = _random_columns(space, grid, np.random.default_rng(3), reach=2.0)
    fold = Mirror(**CONDUCTOR, incident=(0, 0, 1), outgoing=(1, 0, 0), s_axis=(0, 1, 0))

    def cube(plane: SpatialState) -> np.ndarray:
        return plane.spectrum[:, :, _carrier(grid)].reshape(32, 32, 2)

    after = cube(fold.apply(state).state)
    plain = cube(state)[:, (-np.arange(32)) % 32] * np.array([1.0, -1.0])
    others = np.arange(32) != 16
    # A square root and its inverse per column, on content of order one.
    np.testing.assert_allclose(after[:, others], plain[:, others], atol=1e-13)
    assert np.max(np.abs(after[:, 16] - plain[:, 16])) > 0.1
    # The Nyquist column alone: its flux is kept, where the plain map changes it.
    only = np.zeros_like(state.spectrum)
    column = np.arange(32) * 32 + 16
    only[column] = state.spectrum[column]
    alone = fold.apply(state.with_spectrum(only)).report
    assert alone.energy_out == pytest.approx(alone.energy_in, rel=1e-13)
    unmapped = np.zeros((space.n_columns, 2), complex)
    unmapped[column] = plain[:, 16]
    before = np.sum(_column_energies(state)[column])
    assert abs(
        np.sum(_column_energies(_one_bin(space, grid, unmapped))) / before - 1
    ) > (1e-3)


def test_evanescent_columns_take_the_plain_map(grid: EnvelopeGrid):
    space = FreeGrid(16.1e-6, 64, 16.1e-6, 64)
    state = _random_columns(space, grid, np.random.default_rng(6), reach=2.0)
    beyond = np.asarray(space.kperp_sq) > _wave_number(grid) ** 2
    assert np.any(beyond)
    swapped = SWAP.apply(state).state.spectrum[beyond]
    # Products with one and zero.
    np.testing.assert_allclose(swapped, state.spectrum[beyond][:, ::-1], rtol=1e-15)


@pytest.mark.parametrize("space", OBLIQUE_SPACES)
def test_uniform_maps_keep_the_poynting_flux_in_an_absorbing_medium(
    space, grid: EnvelopeGrid
):
    # k_z is complex, and the p weight is Re(Y) (1 + q^2 / |k_z|^2). With reciprocal
    # cosines in its place a swap at q = k_0 would gain 12 %.
    index = 1.5 + 0.5j
    rng = np.random.default_rng(4)
    state = _random_columns(
        space, grid, rng, reach=2.0, medium=SpatialMedium(material=index)
    )
    q_x, q_y = -np.tile(space.k_x, space.n_y), -np.repeat(space.k_y, space.n_x)
    k_z = np.sqrt((index * _wave_number(grid)) ** 2 - q_x**2 - q_y**2 + 0j)

    def flux(plane: SpatialState) -> np.ndarray:
        field = plane.spectrum[:, :, _carrier(grid)]
        omega = grid.omega[_carrier(grid)]
        return poynting(q_x, q_y, k_z, omega, field[:, 0], field[:, 1])

    before = flux(state)
    unitary = PolarisationTransform(_random_unitary(rng))
    for element in (SWAP, unitary):
        after = element.apply(state).state
        # The test's own E x H* cancels some digits in oblique columns.
        np.testing.assert_allclose(flux(after), before, rtol=1e-10)
    mirror = Mirror(1.0, 1j, (0, 0, 1), (1, 0, 0), (0, 1, 0)).apply(state)
    assert np.sum(flux(mirror.state)) == pytest.approx(np.sum(before), rel=1e-12)
    report = mirror.report
    assert report.energy_out == pytest.approx(report.energy_in, rel=1e-13)


RETARDER = PolarisationTransform(np.diag([1.0, 1j]))
# A dichroic fold, whose r_p and r_s are not the perfect conductor's.
FOLD = Mirror(0.9, -0.7j, (0, 0, 1), (1, 0, 0), (0, 1, 0))


def _imaged_columns(space: FreeGrid) -> np.ndarray:
    """Return the column each column of a Cartesian grid lands on by ``x -> -x``."""
    rows = np.arange(space.n_columns).reshape(space.n_y, space.n_x)
    return rows[:, (-np.arange(space.n_x)) % space.n_x].ravel()


@pytest.mark.parametrize("space", OBLIQUE_SPACES)
def test_a_one_component_plane_takes_the_x_coefficient_alone(space, grid: EnvelopeGrid):
    state = _random_columns(space, grid, np.random.default_rng(12), reach=2.0)
    scalar = state.with_spectrum(state.spectrum[:, :1])
    order = _imaged_columns(space)
    before = _column_energies(scalar)
    # The stored spectrum is the conjugate of the optics-convention field.
    for element, factor, columns in (
        (RETARDER, 1.0, slice(None)),
        (PolarisationTransform(np.diag([0.6j, 0.2])), -0.6j, slice(None)),
        (FOLD, 0.9, order),
    ):
        result = element.apply(scalar)
        assert result.state.n_pol == 1
        # One product per value.
        np.testing.assert_allclose(
            result.state.spectrum[:, 0, _carrier(grid)],
            factor * scalar.spectrum[columns, 0, _carrier(grid)],
            rtol=1e-14,
        )
        # A wave along x and its image carry one flux: passive in every column.
        np.testing.assert_allclose(
            _column_energies(result.state),
            abs(factor) ** 2 * before[columns],
            rtol=1e-13,
        )
        assert result.report.removed == 0.0
    # A map from x to y makes the second component.
    assert SWAP.apply(scalar).state.n_pol == 2


def test_a_direction_off_by_rounding_makes_no_second_component(beam: BeamFactory):
    state = beam(FreeGrid(60e-6, 32, 60e-6, 32), 20e-6)
    tilted = np.array([[1.0, 1e-17], [1e-17, -1.0]])
    assert PolarisationTransform(tilted).apply(state).state.n_pol == 1
    # 1e-14 is above the rounding of a rotation's products: a map the user gave.
    given = np.array([[1.0, 1e-14], [-1e-14, 1.0]])
    assert PolarisationTransform(given).apply(state).state.n_pol == 2


def test_the_full_map_acts_on_a_stored_zero_component(beam: BeamFactory):
    # Off both axes a wave along x holds s and p, which the retarder turns apart.
    space = FreeGrid(15e-6, 64, 15e-6, 64)
    state = beam(space, 5e-6)
    padded = np.concatenate([state.spectrum, np.zeros_like(state.spectrum)], axis=1)
    full = RETARDER.apply(state.with_spectrum(padded))
    alone = RETARDER.apply(state).state.spectrum[:, 0]
    norm = np.linalg.norm(state.spectrum)
    assert full.state.n_pol == 2
    # Of the second order in the angle, lambda / (pi w) = 0.05, for the field made.
    assert 1e-5 < np.linalg.norm(full.state.spectrum[:, 1]) / norm < 0.05**2
    # The x field differs from the short map's at the fourth.
    assert np.linalg.norm(full.state.spectrum[:, 0] - alone) / norm < 0.05**4
    report = full.report
    # As for any unitary map.
    assert abs(report.specified_loss) <= 1e-13 * report.energy_in


# Whole numbers of half wavelengths at 800 nm: a column lies on q = k_0, where rounding
# leaves a cosine of about 1e-8. The second width of each pair puts none there.
CUTOFF_CASES = [
    pytest.param(LineGrid(100e-6, 512), LineGrid(100.3e-6, 512), 30e-6, id="line"),
    pytest.param(
        FreeGrid(20e-6, 128, 20e-6, 128),
        FreeGrid(20.03e-6, 128, 20.03e-6, 128),
        5e-6,
        id="cartesian",
    ),
]


def test_a_slit_does_not_see_a_column_at_cutoff(beam: BeamFactory):
    ratios, kept = [], []
    slit = Aperture(0.0, model_error=0.01, shape="slit", extent=20e-6)
    for half in (100e-6, 100.3e-6):
        report = slit.apply(beam(LineGrid(half, 512), 30e-6)).report
        assert report.certificate is not None
        ratios.append(report.certificate.ratio)
        kept.append(report.energy_out / report.energy_in)
    # The slit keeps 51 nodes on either line, whose spacings differ by 0.3 %; the steep
    # end of the diffraction, near 1 / cos(theta), is sampled by a few columns.
    assert kept[0] == pytest.approx(kept[1], rel=5e-3)
    assert ratios == pytest.approx([2.9e-3, 2.9e-3], rel=0.1)


def _cutoff_columns(space: FreeGrid, grid: EnvelopeGrid) -> np.ndarray:
    size = np.sqrt(np.asarray(space.kperp_sq)) / _wave_number(grid)
    return np.flatnonzero(np.abs(size - 1) < 1e-12)


@pytest.mark.parametrize(("space", "other", "waist"), CUTOFF_CASES)
def test_a_column_at_cutoff_does_not_blow_up_a_map(
    beam: BeamFactory, grid: EnvelopeGrid, space, other, waist
):
    assert _cutoff_columns(space, grid).size and not _cutoff_columns(other, grid).size
    departures = []
    for each in (space, other):
        state = beam(each, waist)
        mapped = SWAP.apply(state)
        made = mapped.state.spectrum[:, 1] - state.spectrum[:, 0]
        departures.append(np.linalg.norm(made) / np.linalg.norm(state.spectrum))
        # Sums over the columns, each mapped with a few roundings.
        assert abs(mapped.report.specified_loss) <= 1e-13 * mapped.report.energy_in
    # The mean square angle's share, which the width of the window does not move.
    assert departures[0] == pytest.approx(departures[1], rel=0.01)


@pytest.mark.parametrize(("space", "other", "waist"), CUTOFF_CASES)
def test_light_at_cutoff_counts_as_evanescent(space, other, waist, grid: EnvelopeGrid):
    cutoff = _cutoff_columns(space, grid)
    rng = np.random.default_rng(13)
    state = _random_columns(space, grid, rng)
    field = np.array(state.spectrum)
    field[cutoff] = rng.normal(size=(cutoff.size, 2, 1)) * np.any(
        field, axis=(0, 1), keepdims=True
    )
    lit = state.with_spectrum(field)
    only = np.zeros_like(field)
    only[cutoff] = field[cutoff]
    alone = lit.with_spectrum(only)
    # No flux in either measure of the plane, and no weight in the maps.
    assert np.all(_column_energies(lit)[cutoff] == 0.0)
    metric = PlaneMetric.from_flux(plane_flux(lit))
    assert np.sum(metric.spectral_energy(np.conj(only), grid)) == 0.0
    content = reference_content(alone, plane_flux(lit))
    assert content.total == content.evanescent == content.defect > 0
    # It does not decay along z, on whichever side of cutoff rounding puts it.
    assert content.beyond_cutoff == 0.0
    # Each map takes it as it is, without gain.
    both = _random_unitary(rng)
    turned = PolarisationTransform(both).apply(alone).state.spectrum
    assert np.linalg.norm(turned) == pytest.approx(np.linalg.norm(only), rel=1e-13)
    folded = Mirror(1.0, 1j, (0, 0, 1), (1, 0, 0), (0, 1, 0)).apply(alone).state
    assert np.linalg.norm(folded.spectrum) == pytest.approx(
        np.linalg.norm(only), rel=1e-13
    )
    # An angular limit below 90 degrees removes it, as it does any steeper wave; it had
    # no flux to report as removed. At 90 degrees it stays.
    for angle, left in ((1.5, 0), (math.pi / 2, np.count_nonzero(field[cutoff]))):
        gap = FreeSpace(0.0, lit.medium, band_limit=angle, edge_tolerance=1.0)
        limited = gap.apply(lit)
        assert np.count_nonzero(limited.state.spectrum[cutoff]) == left
        lost = measure_energy(
            lit.with_spectrum(field - limited.state.spectrum), plane_flux(lit)
        )
        assert limited.report.removed == pytest.approx(
            lost.energy, abs=1e-13 * limited.report.energy_in
        )
    # Removing it alone removes no energy.
    clean = lit.with_spectrum(field - only)
    assert (
        measure_energy(clean, plane_flux(lit)).energy
        == measure_energy(lit, plane_flux(lit)).energy
    )


# Windows of a whole number of half wavelengths: rounding leaves k_z real at the cutoff
# column of some, and imaginary at that of others.
ROUNDED_LINES = [LineGrid(m * 400e-9, 2 * m + 12) for m in range(150, 170)]


def test_rounding_puts_cutoff_columns_on_both_sides(grid: EnvelopeGrid):
    signs = set()
    for space in ROUNDED_LINES:
        cutoff = _cutoff_columns(space, grid)
        assert cutoff.size
        flux = SpatialFlux.resolve(grid, space, SpatialMedium())
        signs |= set((np.real(flux.admittance())[cutoff, _carrier(grid)] > 0).tolist())
    assert signs == {True, False}


@pytest.mark.parametrize(
    "space", [*ROUNDED_LINES, *(c.values[0] for c in CUTOFF_CASES)]
)
def test_a_gap_carries_light_at_cutoff_unchanged(
    beam: BeamFactory, grid: EnvelopeGrid, space
):
    state = beam(space, 5e-6 if space.n_y > 1 else 20e-6)
    cutoff, carrier = _cutoff_columns(space, grid), _carrier(grid)
    field = np.array(state.spectrum)
    field[cutoff, 0, carrier] = 1e-2 * np.max(np.abs(field))
    lit = state.with_spectrum(field)
    # Its rays leave any window, whichever sign rounding gave k_z^2.
    with pytest.raises(CouplingError, match="travels beyond the window"):
        FreeSpace(1e-6, lit.medium).apply(lit)
    for distance in (1e-6, -1e-6):
        gap = FreeSpace(
            distance, lit.medium, sampling_tolerance=0.99, edge_tolerance=1.0
        )
        carried = gap.apply(lit).state.spectrum[cutoff, 0, carrier]
        np.testing.assert_allclose(
            np.abs(carried), np.abs(field[cutoff, 0, carrier]), rtol=1e-14
        )


@pytest.mark.parametrize(
    ("space", "waist"),
    [
        *((case.values[i], case.values[2]) for case in CUTOFF_CASES for i in (0, 1)),
        *((space, 20e-6) for space in ROUNDED_LINES[:6]),
    ],
)
def test_a_beam_goes_there_and_back_on_a_grid_with_a_column_at_cutoff(
    beam: BeamFactory, grid: EnvelopeGrid, space, waist
):
    state = beam(space, waist)
    there = FreeSpace(5e-6, state.medium, edge_tolerance=1e-3).apply(state).state
    back = FreeSpace(-5e-6, state.medium, edge_tolerance=1e-3).apply(there)
    assert back.report.reconstruction
    # Two phases of 40 rad per value, and the rounding of k_z times the distance.
    np.testing.assert_allclose(
        back.state.spectrum,
        state.spectrum,
        rtol=0,
        atol=1e-13 * np.max(np.abs(state.spectrum)),
    )
    # A trace of light beyond cutoff grows backwards, and is still refused; forward,
    # so is more than a trace.
    beyond = np.argmax(np.asarray(space.kperp_sq))
    for share, distance in ((1e-20, -5e-6), (1e-2, 5e-6)):
        steep = np.array(state.spectrum)
        steep[beyond, 0, _carrier(grid)] = share * np.max(np.abs(steep))
        with pytest.raises(CouplingError, match="nonpropagating"):
            FreeSpace(distance, state.medium).apply(state.with_spectrum(steep))


@pytest.mark.parametrize("half", [100e-6, 100.3e-6])
def test_a_gap_judges_a_slit_alike_with_and_without_a_column_at_cutoff(
    beam: BeamFactory, half
):
    slit = Aperture(0.0, model_error=0.01, shape="slit", extent=20e-6)
    cut = slit.apply(beam(LineGrid(half, 512), 30e-6)).state
    # The hard edge sends light beyond cutoff on either line; a run removes it.
    with pytest.raises(CouplingError, match="nonpropagating"):
        FreeSpace(1e-6, cut.medium).apply(cut)
    live = np.real(plane_flux(cut).admittance()) > 0
    cut = cut.with_spectrum(live[:, None, :] * cut.spectrum)
    # 1.4e-6 of it lies at cutoff on the first line and leaves the window by its rays.
    for distance in (1e-6, -1e-6):
        gap = FreeSpace(
            distance, cut.medium, sampling_tolerance=2e-6, edge_tolerance=1.0
        )
        # Its p light near grazing, up to 0.4 of the time window late, is 1 % of the
        # energy: 1 / cos(theta) more than its samples show.
        with pytest.warns(WindowDelayWarning):
            report = gap.apply(cut).report
        assert report.energy_out == pytest.approx(report.energy_in, rel=1e-13)


def test_a_report_gives_the_component_energy_beside_the_flux(
    beam: BeamFactory, grid: EnvelopeGrid
):
    space = FreeGrid(60e-6, 32, 60e-6, 32)
    state = beam(space, 20e-6)
    flux = SpatialFlux.resolve(grid, space, state.medium)

    def component_energy(plane: SpatialState) -> float:
        density = per_component_flux(plane.spectrum, flux.admittance())
        bins = energy_weights(grid.n_omega, grid.dt, kind=grid.kind)
        total = space.spectral_weights @ density @ bins
        return float(flux.energy_scale * total)

    for element in (
        SWAP,
        ThinLens(1e-2, model_error=1e-2),
        Alignment((1e-6, 0.0), (1e-3, 0.0), model_error=1e-2),
        FreeSpace(1e-6, state.medium, edge_tolerance=1.0),
    ):
        result = element.apply(state)
        diagnostics = result.report.diagnostics
        # Two orders of one sum.
        assert diagnostics["component_energy_in"] == pytest.approx(
            component_energy(state), rel=1e-13
        )
        assert diagnostics["component_energy_out"] == pytest.approx(
            component_energy(result.state), rel=1e-13
        )
        assert diagnostics["component_energy_in"] < result.report.energy_in
