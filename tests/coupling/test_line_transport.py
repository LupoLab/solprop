# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Line planes in transport (SEP 62 section 5.5), and what they refuse (section 5.6).

A Cartesian plane whose samples are the same in every row holds the line's spectrum,
times ``n_y``, in its ``k_y = 0`` row and zero elsewhere. Every element that keeps a
field uniform in y must therefore give the same field, row for row, and the same energy
per metre of y (the Cartesian energy over the window's y width), to rounding.
"""

import dataclasses
import math
import re
import warnings
from collections.abc import Callable

import numpy as np
import pytest
from scipy.special import erf

from legacy_geometry import bare_absorber
from solprop._validation import PACKAGE_FILES
from solprop.constants import EPS0, C
from solprop.coupling import (
    Alignment,
    Aperture,
    Attenuator,
    BasisChange,
    CouplingModel,
    FieldPlane,
    FreeSpace,
    Mirror,
    Outcouple,
    PlanarInterface,
    PlaneBasis,
    PlaneGeometry,
    PolarisationTransform,
    SpectralTransfer,
    ThinLens,
    TransmissionMask,
    couple,
    regrid,
    transport,
)
from solprop.coupling.elements import Element, ElementResult, SpatialState
from solprop.driver import Simulation, SimulationSettings
from solprop.exceptions import (
    CouplingError,
    MaterialRangeWarning,
    OutputSpacingWarning,
    OutputWindowWarning,
    SlitWidthWarning,
    WindowDelayWarning,
)
from solprop.grid import EnvelopeGrid, FieldGrid, FreeGrid, LineGrid, RadialGrid
from solprop.optics import TaylorPhase
from solprop.physdata import bk7, fused_silica
from solprop.processing import field_plane
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.spatial import SpatialMedium
from solprop.stepper import PIController

BeamFactory = Callable[..., SpatialState]

HALF_X, N_X = 1.5e-3, 64
# Even, for the mirror image in y; the outer tenth of the y window holds one row of
# twenty, which the screens' certificate counts as edge content (twice, 0.1).
N_Y = 20
BUDGET = 0.3  # covers that edge count of the uniform Cartesian copy
HARD_BUDGET = 0.9  # and the wide diffraction of a hard edge on top of it
WAIST = 0.3e-3
GLASS = SpatialMedium(1.45)
VACUUM = SpatialMedium()


def _uniform(line: SpatialState, space: FreeGrid) -> SpatialState:
    """Return the Cartesian state uniform in y that copies a line state."""
    spectrum = np.zeros((space.n_columns, *line.spectrum.shape[1:]), complex)
    spectrum[: space.n_x] = space.n_y * line.spectrum  # the k_y = 0 row of the DFT
    return SpatialState(line.grid, space, spectrum, line.medium)


def _nodes(state: SpatialState) -> np.ndarray:
    """Return a Cartesian or line state's samples, ``(n_y, n_x, n_pol, n_omega)``."""
    space = state.space
    assert isinstance(space, FreeGrid)
    shape = (space.n_y, space.n_x, *state.spectrum.shape[1:])
    return np.fft.ifft2(state.spectrum.reshape(shape), axes=(0, 1))


def _axes(space: object) -> tuple[np.ndarray, np.ndarray]:
    """Return a Cartesian or line grid's axes."""
    assert isinstance(space, FreeGrid)
    return space.x, space.y


def _steep(
    grid: EnvelopeGrid,
    space: LineGrid | FreeGrid,
    angle: float,
    waist: float,
    fwhm: float = 30e-15,
    *,
    arrival: float = 0.0,
    gdd: float = 0.0,
    medium: SpatialMedium = VACUUM,
) -> SpatialState:
    """Return a two-component Gaussian beam at an angle in x, built at the nodes.

    The pulse arrives ``arrival`` after the window's centre, with a chirp ``gdd``.
    """
    band = grid.active_mask & (grid.omega > 0)
    omega = grid.omega[band]
    width = fwhm / (2 * math.sqrt(math.log(2)))
    x, y = np.tile(space.x, space.n_y), np.repeat(space.y, space.n_x)
    offset = omega - grid.omega0
    # The stored spectrum's phase counts from the window's first sample.
    late = offset * (arrival - float(grid.t[0])) + gdd / 2 * offset**2
    pulse = np.exp(-((offset * width) ** 2) / 2 - 1j * late)
    # The stored spectrum is the conjugate of the optics-convention field.
    phase = np.exp(-1j * math.sin(angle) * np.outer(x, omega / C))
    field = np.exp(-(x**2 + y**2) / waist**2)[:, None] * phase * pulse
    samples = np.zeros((x.size, 2, grid.n_omega), complex)
    samples[:, 0, band], samples[:, 1, band] = field, 0.5j * field
    shaped = samples.reshape(space.n_y, space.n_x, 2, -1)
    spectrum = np.fft.fft2(shaped, axes=(0, 1)).reshape(samples.shape)
    return SpatialState(grid, space, spectrum, medium)


def _assert_same(line_result: ElementResult, flat_result: ElementResult) -> None:
    """Check field, frame, medium and energies per metre of y against each other."""
    line, flat = line_result.state, flat_result.state
    space = flat.space
    assert isinstance(space, FreeGrid)
    rows = flat.spectrum.reshape(space.n_y, space.n_x, *flat.spectrum.shape[1:])
    peak = np.max(np.abs(line.spectrum))
    # Rounding of the transforms and kernels, of order log2(N) eps = 1e-15 of the peak;
    # 1e-13 leaves margin (measured below 1e-15).
    np.testing.assert_allclose(
        rows[0] / space.n_y, line.spectrum, rtol=0, atol=1e-13 * peak
    )
    np.testing.assert_allclose(
        rows[1:] / space.n_y, np.zeros_like(rows[1:]), rtol=0, atol=1e-13 * peak
    )
    np.testing.assert_array_equal(line.frame, flat.frame)
    assert line.medium is flat.medium
    width = space.n_y * float(space.y[1] - space.y[0])
    for name in ("energy_in", "energy_out", "removed", "specified_loss"):
        # Sums of some thousand positive terms, each to a few eps; a loss that is
        # zero is so to the rounding of the energies it is the difference of.
        assert getattr(line_result.report, name) == pytest.approx(
            getattr(flat_result.report, name) / width,
            rel=1e-12,
            abs=1e-14 * line_result.report.energy_in,
        )


# Each case: the element on the line, and the one on the uniform Cartesian copy. The
# copy fills its y window, so its gaps admit the field it has at the y edge.
CASES: dict[str, tuple[Element, Element | None]] = {
    "free space": (
        FreeSpace(0.05, VACUUM),
        FreeSpace(0.05, VACUUM, edge_tolerance=0.2),
    ),
    "free space, band limited": (
        FreeSpace(0.05, VACUUM, band_limit=5e-4, edge_tolerance=0.2),
        FreeSpace(0.05, VACUUM, band_limit=5e-4, edge_tolerance=0.2),
    ),
    "free space, angular output": (
        FreeSpace(0.05, VACUUM, output=LineGrid(HALF_X, 48)),
        FreeSpace(
            0.05,
            VACUUM,
            output=FreeGrid(HALF_X, 48, HALF_X, N_Y),
            sampling_tolerance=0.2,
        ),
    ),
    "lens": (ThinLens(5.0, BUDGET), ThinLens(5.0, BUDGET, axis="x")),
    "lens, axis x": (ThinLens(5.0, BUDGET, axis="x"), None),
    "hard slit": (Aperture(0.0, HARD_BUDGET, shape="slit", extent=0.8e-3), None),
    "soft slit": (
        Aperture(
            0.0,
            HARD_BUDGET,
            shape="slit",
            extent=0.8e-3,
            edge=0.1e-3,
            kind="tanh",
            centre=(1e-4, 0.0),
            weighting="quadrature",
        ),
        None,
    ),
    "half-plane": (
        Aperture(0.0, HARD_BUDGET, shape="half_plane_x_ge", centre=(1e-4, 0.0)),
        None,
    ),
    "x tilt and displacement": (
        Alignment((2e-4, 3e-4), (1e-3, 0.0), model_error=BUDGET),
        # Moved in y, the copy, which fills its window, would wrap and be refused.
        Alignment((2e-4, 0.0), (1e-3, 0.0), model_error=BUDGET),
    ),
    "polariser": (
        PolarisationTransform(np.array([[0.5, 0.5j], [-0.5j, 0.5]])),
        None,
    ),
    "mirror, s along y": (Mirror(0.9, -0.9, (0, 0, 1), (1, 0, 0), (0, 1, 0)), None),
    "mirror, s along x": (Mirror(0.9, -0.9, (0, 0, 1), (0, 1, 0), (1, 0, 0)), None),
    "interface": (PlanarInterface(VACUUM, GLASS), None),
    "spectral transfer": (
        SpectralTransfer(TaylorPhase((0.0, 0.0, 200e-30), 800e-9)),
        None,
    ),
    "attenuator": (Attenuator(0.3), None),
}


@pytest.mark.parametrize("name", CASES)
def test_a_line_element_is_the_uniform_cartesian_one(beam: BeamFactory, name: str):
    element, counterpart = CASES[name]
    line = beam(LineGrid(HALF_X, N_X), WAIST, medium=VACUUM, jones=(1.0 + 0.0j, 0.3j))
    flat = _uniform(line, FreeGrid(HALF_X, N_X, HALF_X, N_Y))
    other = element if counterpart is None else counterpart
    _assert_same(element.apply(line), other.apply(flat))


def test_the_cylindrical_lens_is_an_x_phase_screen(beam: BeamFactory):
    space = FreeGrid(1.5e-3, 48, 1.5e-3, 48)
    # Off the axis by different amounts, so that x and y are not interchangeable.
    state = Alignment((1e-4, 3e-4)).apply(beam(space, WAIST)).state
    focal = 3.0

    def cylinder(x, y, omega):
        return np.exp(-1j * np.outer(x**2, omega / C) / (2 * focal))

    along_x = ThinLens(focal, BUDGET, axis="x").apply(state)
    screen = TransmissionMask(cylinder, BUDGET, phase_only=True).apply(state)
    peak = np.max(np.abs(state.spectrum))
    # Rounding of one phase and two transforms, as above.
    np.testing.assert_allclose(
        along_x.state.spectrum, screen.state.spectrum, rtol=0, atol=1e-13 * peak
    )
    assert np.max(np.abs(along_x.state.spectrum - state.spectrum)) > 1e-2 * peak

    def transposed(spectrum):
        shaped = spectrum.reshape(48, 48, *spectrum.shape[1:])
        return np.swapaxes(shaped, 0, 1).reshape(spectrum.shape)

    turned = state.with_spectrum(transposed(state.spectrum))
    along_y = ThinLens(focal, BUDGET, axis="y").apply(turned)
    np.testing.assert_allclose(
        transposed(along_y.state.spectrum),
        along_x.state.spectrum,
        rtol=0,
        atol=1e-13 * peak,
    )
    assert along_y.report.element == "ThinLens(f=3 m, axis=y)"


def test_a_phase_screen_is_judged_along_each_axis_by_its_own_spacing(
    beam: BeamFactory, grid: EnvelopeGrid
):
    # 12 um in x and 188 um in y, which only a gradient along y has to respect.
    line = LineGrid(HALF_X, 256)
    coarse = FreeGrid(HALF_X, 256, HALF_X, 16)
    states = beam(line, WAIST), beam(coarse, WAIST)
    tilt = Alignment(tilt=(0.02, 0.0), model_error=BUDGET)
    for screen in (ThinLens(0.1, BUDGET, axis="x"), tilt):
        steps = [
            screen.apply(state).report.diagnostics["phase_step"] for state in states
        ]
        # The Cartesian beam's occupied nodes reach as far in x, on its row y = 0.
        assert steps[1] == pytest.approx(steps[0], rel=1e-12)
        assert 0.5 < steps[0] < math.pi
    # The largest slope of the occupied field is k x / f, over one spacing in x.
    reach = WAIST * math.sqrt(math.log(1e12) / 2)
    largest = np.max(grid.omega[grid.active_mask]) / C * reach / 0.1 * HALF_X / 128
    lens = ThinLens(0.1, BUDGET, axis="x").apply(states[1])
    # The outermost node falls short of the reach by up to a spacing, 1 %.
    assert lens.report.diagnostics["phase_step"] == pytest.approx(largest, rel=0.02)
    refused = (
        (ThinLens(0.02, BUDGET, axis="x"), "x"),
        (ThinLens(0.1, BUDGET, axis="y"), "y"),
        (ThinLens(0.1, BUDGET), "y"),
        (Alignment(tilt=(0.0, 0.02), model_error=BUDGET), "y"),
        (Alignment(tilt=(0.05, 0.0), model_error=BUDGET), "x"),
    )
    for screen, axis in refused:
        with pytest.raises(
            CouplingError,
            match=f"nodes along {axis} where.*refine the transverse grid along {axis}",
        ):
            screen.apply(states[1])
    with pytest.raises(CouplingError, match="nodes along the radius where"):
        ThinLens(5e-3, BUDGET).apply(beam(RadialGrid(HALF_X, 128), WAIST))


def test_a_cylindrical_lens_focuses_a_line_to_its_one_dimensional_waist(
    beam: BeamFactory, centre: int
):
    waist, focus = 0.5e-3, 0.5
    line = beam(LineGrid(2e-3, 256), waist)
    state = ThinLens(focus, 1e-3).apply(line).state
    state = FreeSpace(focus, VACUUM).apply(state).state
    x, _ = _axes(line.space)
    intensity = np.abs(_nodes(state)[0, :, 0, centre]) ** 2
    second = float(np.sum(x**2 * intensity) / np.sum(intensity))
    # In the focal plane the 1/e^2 radius is lambda f / (pi w) for any input curvature
    # here zero; what is left is the exact k_z against the paraxial one, of order
    # (w / f)^2 = 1e-6, and the window's tails.
    expected = 2 * math.pi * C / line.grid.omega[centre] * focus / (math.pi * waist)
    assert 2 * math.sqrt(second) == pytest.approx(expected, rel=1e-5)


def test_the_line_fresnel_output_is_a_factor_of_the_cartesian_one(beam: BeamFactory):
    """The two-dimensional node sum factorises on a field uniform in y.

    What the Cartesian window cuts in y is no part of the comparison: the discrete y sum
    is computed here, with the rest of the prefactor, and divided out.
    """
    distance = 0.3
    line = beam(LineGrid(HALF_X, 128), WAIST)
    space = FreeGrid(HALF_X, 128, HALF_X, 128)
    flat = _uniform(line, space)
    out, out_flat = LineGrid(1.2e-3, 32), FreeGrid(1.2e-3, 32, 1.2e-3, 6)
    one = FreeSpace(distance, VACUUM, output=out, output_method="fresnel").apply(line)
    with pytest.warns(OutputWindowWarning, match="and y = 0 m"):
        # A field uniform in y fills the window there and spreads beyond the output.
        two = FreeSpace(
            distance, VACUUM, output=out_flat, output_method="fresnel"
        ).apply(flat)
    band = line.grid.active_mask & (line.grid.omega > 0)
    k = line.grid.omega[band] / C
    offset = np.subtract.outer(out_flat.y, space.y)
    chirp = np.exp(1j * k * offset[..., None] ** 2 / (2 * distance))
    spacing = float(space.y[1] - space.y[0])
    factor = np.sqrt(k / (2j * math.pi * distance)) * spacing * np.sum(chirp, axis=1)
    field_line = _nodes(one.state)[0][:, 0, band]
    field_flat = _nodes(two.state)[:, :, 0, band]
    # The stored samples are the conjugates; two sums of 128 terms and the output
    # transforms round at some 1e-15 of the peak (measured 6e-15).
    np.testing.assert_allclose(
        field_flat / np.conj(factor)[:, None, :],
        np.broadcast_to(field_line, field_flat.shape),
        rtol=0,
        atol=1e-12 * np.max(np.abs(field_line)),
    )
    # The cut y window makes the factor differ from one, so its form is exercised.
    assert np.max(np.abs(factor - 1)) > 0.1


def test_the_line_fresnel_output_against_the_angular_one(beam: BeamFactory):
    line = beam(LineGrid(HALF_X, 512), WAIST)
    output = LineGrid(1.2e-3, 40)
    exact = FreeSpace(0.3, VACUUM, output=output).apply(line)
    fresnel = FreeSpace(0.3, VACUUM, output=output, output_method="fresnel").apply(line)
    bound = fresnel.report.diagnostics["fresnel_phase_bound"]
    peak = np.max(np.abs(exact.state.spectrum))
    error = np.max(np.abs(fresnel.state.spectrum - exact.state.spectrum)) / peak
    # A model comparison: the paraxial kernel's phase error, which the element bounds
    # over the occupied nodes (measured 8e-8 of the peak against 1.2e-3 rad).
    assert error <= bound < 2e-3


THIRTY = math.radians(30.0)
ATTENUATED: dict[str, Callable[[EnvelopeGrid], SpatialState]] = {
    "line": lambda grid: _steep(grid, LineGrid(HALF_X, N_X), 0.0, WAIST),
    "line at 30 degrees": lambda grid: _steep(grid, LineGrid(64e-6, 256), THIRTY, 2e-5),
    "cartesian": lambda grid: _steep(
        grid, FreeGrid(HALF_X, 32, HALF_X, 32), 0.0, WAIST
    ),
    "cartesian at 30 degrees": lambda grid: _steep(
        grid, FreeGrid(16e-6, 64, 16e-6, 8), THIRTY, 5e-6
    ),
}


def _slope(omega: np.ndarray) -> np.ndarray:
    """Return a transmission that varies across the band, in (0, 1)."""
    return 0.5 + 0.4 * np.tanh((omega - 2.35e15) / 5e13)


@pytest.mark.parametrize("varies", [False, True], ids=["number", "function"])
@pytest.mark.parametrize("name", [*ATTENUATED, "radial"])
def test_an_attenuator_takes_its_fraction_of_every_bin(
    grid: EnvelopeGrid, beam: BeamFactory, name: str, varies: bool
):
    state = (
        beam(RadialGrid(HALF_X, 64), WAIST)
        if name == "radial"
        else ATTENUATED[name](grid)
    )
    band = grid.active_mask & (grid.omega > 0)
    share = np.zeros(grid.n_omega)
    share[band] = _slope(grid.omega[band]) if varies else 0.3
    taken = Attenuator(_slope if varies else 0.3)
    rest = Attenuator((lambda omega: 1 - _slope(omega)) if varies else 0.7)
    first, second = taken.apply(state), rest.apply(state)
    report = first.report
    # The square of a rounded root, and sums over up to 1024 columns whose rounding
    # grows as the root of their number: some 40 eps.
    np.testing.assert_allclose(
        report.spectrum_out, share * report.spectrum_in, rtol=1e-14, atol=0
    )
    np.testing.assert_allclose(
        report.spectrum_out + second.report.spectrum_out,
        report.spectrum_in,
        rtol=1e-14,
        atol=0,
    )
    # The loss is a difference of the two energies, so to their rounding.
    assert report.specified_loss == pytest.approx(
        float(np.sum((1 - share) * report.spectrum_in)), rel=1e-13
    )
    assert report.removed == 0.0
    assert abs(report.approximation_error) <= 1e-14 * report.energy_in


def test_a_lossless_map_of_an_oblique_beam_has_no_loss(grid: EnvelopeGrid):
    # The map turns an s beam at 0.1 rad into a p beam. On (E_x, E_y) as they are it
    # would raise the flux by 1 / cos^2, a specified loss of -1.0 % of the input.
    state = _steep(grid, LineGrid(0.2e-3, 512), 0.1, 40e-6)
    upright = np.zeros_like(state.spectrum)
    upright[:, 1] = state.spectrum[:, 0]
    swap = PolarisationTransform(np.array([[0.0, 1.0], [1.0, 0.0]]))
    result = swap.apply(state.with_spectrum(upright))
    report = result.report
    # Sums over 512 columns, each mapped with a few roundings.
    assert abs(report.specified_loss) <= 1e-13 * report.energy_in
    np.testing.assert_allclose(report.spectrum_out, report.spectrum_in, rtol=1e-13)
    assert not np.any(result.state.spectrum[:, 1])
    # Read without the axial field, the p beam has lost sin^2(0.1).
    readings = report.diagnostics
    assert readings["component_energy_out"] / readings["component_energy_in"] == (
        pytest.approx(1 - math.sin(0.1) ** 2, abs=1e-4)
    )


def test_an_attenuator_closed_and_open(grid: EnvelopeGrid):
    pulse = GaussianPulse(wavelength=800e-9, fwhm=30e-15, energy=1e-6)
    plane = FieldPlane.from_pulse(
        SpatialPulse(pulse, WAIST),
        grid,
        PlaneGeometry(0.2),
        space=LineGrid(HALF_X, N_X),
        medium=VACUUM,
    )
    whole, report = transport(plane, [Attenuator(1.0)])
    np.testing.assert_array_equal(whole.samples, plane.samples)
    assert report.specified_loss == 0.0
    assert whole.reference == plane.reference
    assert whole.geometry == plane.geometry
    dark, report = transport(plane, [Attenuator(0.0)])
    assert not np.any(dark.samples)
    assert report.specified_loss == report.energy_in > 0
    assert dark.reference == plane.reference
    assert dark.geometry == plane.geometry


def test_an_attenuator_refuses_what_is_no_power_fraction(
    grid: EnvelopeGrid, beam: BeamFactory
):
    state = beam(LineGrid(HALF_X, N_X), WAIST)
    band = grid.omega[grid.active_mask & (grid.omega > 0)]
    seen: list[np.ndarray] = []

    def recorded(omega):
        seen.append(omega)
        return np.where(omega == band[3], 1.0 + 1e-9, 0.5)

    def lossy(omega):
        return np.full(omega.shape, 0.5 + 0.1j)

    for transmission in (recorded, -0.1, 1.1, lossy):
        with pytest.raises(CouplingError, match=r"power fraction in \[0, 1\]"):
            Attenuator(transmission).apply(state)
    with pytest.raises(CouplingError, match="finite"):
        Attenuator(math.nan).apply(state)
    with pytest.raises(CouplingError, match=r"one per band frequency.*shape \(3,\)"):
        Attenuator(lambda omega: np.full(3, 0.5)).apply(state)
    # Off the band it is not evaluated.
    np.testing.assert_array_equal(seen[0], band)


@pytest.mark.parametrize("component", ["p", "s"])
def test_from_analytic_on_a_line(grid: EnvelopeGrid, component: str):
    """A sampled Gaussian's energy per metre against the vector flux in closed form.

    Each plane wave carries ``eps0 c |E|^2 / 2`` times ``cos(theta)`` for s and
    ``1 / cos(theta)`` for p. A Gaussian of 1/e radius w has ``<q^2> = 1 / w^2``, so the
    mean is ``1 -+ 1 / (2 k^2 w^2)``.
    """
    waist, duration, peak = 50e-6, 15e-15, 1e-5

    def field(x, y, omega):
        assert not np.any(y)
        spectral = peak * np.exp(-(((omega - grid.omega0) * duration) ** 2))
        beam = np.exp(-((x / waist) ** 2))[:, None] * spectral
        zero = np.zeros_like(beam)
        return np.stack((beam, zero) if component == "p" else (zero, beam), axis=1)

    plane = FieldPlane.from_analytic(
        grid, PlaneGeometry(0.0), field, space=LineGrid(300e-6, 128), medium=VACUUM
    )
    # The requested band: the grid's own reaches longer waves, where the next order of
    # the obliquity comes up to the tolerance.
    live = np.abs(2 * math.pi * C / grid.omega - 800e-9) <= 50e-9
    omega = grid.omega[live]
    spectral = peak * np.exp(-(((omega - grid.omega0) * duration) ** 2))
    # The energy of a real field over positive frequencies is eps0 c |E|^2 / pi, in
    # J/m^2 per rad/s; the bin width and the integral of exp(-2 x^2 / w^2) follow.
    spacing = 2 * math.pi / (grid.n_t * grid.dt)
    paraxial = EPS0 * C / math.pi * spectral**2 * spacing
    paraxial = paraxial * waist * math.sqrt(math.pi / 2)
    oblique = 1 / (2 * (omega / C * waist) ** 2)
    expected = paraxial * (1 + oblique if component == "p" else 1 - oblique)
    # The next order of the obliquity is below 1e-10, and the paraxial form 3e-6 off.
    np.testing.assert_allclose(plane.spectral_energy()[live], expected, rtol=1e-9)
    assert np.all(oblique > 2e-6)
    assert plane.analytic is not None
    # The Gaussian is exp(-72) in power at the window's edge: rounding of the sums.
    assert plane.analytic.domain_change < 1e-12
    assert plane.analytic.resolution_change < 1e-12


def test_a_declared_support_on_a_line_is_a_half_width(grid: EnvelopeGrid):
    def flat(x, y, omega):
        return np.ones((x.size, omega.size))

    space = LineGrid(300e-6, 128)
    plane = FieldPlane.from_analytic(
        grid, PlaneGeometry(0.0), flat, space=space, medium=VACUUM, support=100e-6
    )
    occupied = np.any(np.abs(plane.node_spectra()) > 1e-3 / grid.dt, axis=(1, 2))
    np.testing.assert_array_equal(occupied, np.abs(space.x) <= 100e-6)
    with pytest.raises(CouplingError, match="outside the window"):
        FieldPlane.from_analytic(
            grid, PlaneGeometry(0.0), flat, space=space, medium=VACUUM, support=1e-3
        )


def _slit(width: float, **options) -> Aperture:
    return Aperture(0.0, BUDGET, shape="slit", extent=width, **options)


def test_a_slit_passes_its_realised_width(beam: BeamFactory):
    waist = 300e-6
    errors = []
    # The widths whose edges fall midway between nodes, on grids of 10 and 5 um.
    for count, width in ((240, 50e-6), (480, 55e-6)):
        state = beam(LineGrid(1.2e-3, count), waist)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            report = _slit(width).apply(state).report
        realised = report.diagnostics["realised_width"]
        # A count of nodes times the spacing, rounded once or twice.
        assert realised == pytest.approx(width, rel=1e-12)
        share = 1 - report.specified_loss / report.energy_in
        expected = float(erf(math.sqrt(2) * realised / (2 * waist)))
        errors.append(abs(share / expected - 1))
    # The midpoint rule over the slit is h^2 / (6 w^2) off: 1.9e-4, then 4.6e-5.
    assert errors[0] < 5e-4
    assert errors[0] / errors[1] == pytest.approx(4.0, rel=0.05)


@pytest.mark.parametrize("cartesian", [False, True], ids=["line", "cartesian"])
def test_a_slit_near_the_spacing_warns_of_what_it_passes(
    beam: BeamFactory, cartesian: bool
):
    space = FreeGrid(1.2e-3, 240, 1.2e-3, 16) if cartesian else LineGrid(1.2e-3, 240)
    state = beam(space, 300e-6)
    with pytest.warns(SlitWidthWarning, match=r"1.5e-05 m .* one of 1e-05 m"):
        report = _slit(15e-6).apply(state).report
    # One node of a 10 um grid, whatever was asked.
    assert report.diagnostics["realised_width"] == pytest.approx(1e-5, rel=1e-12)
    with pytest.raises(CouplingError, match=r"keeps no node.*refine"):
        _slit(4e-6, centre=(5e-6, 0.0)).apply(state)
    # A soft edge reports no count of nodes; one that reaches none is refused as well.
    with pytest.raises(CouplingError, match=r"rcos slit.*keeps no node.*one grid spac"):
        _slit(4e-6, centre=(5e-6, 0.0), edge=1e-6, kind="rcos").apply(state)
    soft = Aperture(
        0.0, BUDGET, shape="slit", extent=55e-6, edge=20e-6, kind="tanh"
    ).apply(state)
    assert "realised_width" not in soft.report.diagnostics


@pytest.mark.parametrize("cartesian", [False, True], ids=["line", "cartesian"])
def test_a_soft_slit_the_grid_does_not_resolve_warns(
    beam: BeamFactory, cartesian: bool
):
    space = FreeGrid(1.2e-3, 240, 1.2e-3, 8) if cartesian else LineGrid(1.2e-3, 240)
    waist = 300e-6
    state = beam(space, waist)

    def soft(width: float, edge: float, kind: str = "tanh", **options) -> float:
        slit = _slit(width, edge=edge, kind=kind, **options)
        report = slit.apply(state).report
        return 1 - report.specified_loss / report.energy_in

    # A 4 um slit on a node of the 10 um grid: the light of 10 um passes.
    with pytest.warns(SlitWidthWarning, match=r"slit of 4e-06 m.*of 1e-05 m.*two sp"):
        share = soft(4e-6, 1e-6, "rcos")
    # Of a Gaussian beam, sqrt(2/pi) d / w to second order in the slit's width d.
    assert share == pytest.approx(math.sqrt(2 / math.pi) * 1e-5 / waist, rel=1e-3)
    unresolved = (
        (15e-6, 1e-6, "tanh", {}),  # narrow, with a sharp edge
        (15e-6, 10e-6, "tanh", {}),  # an edge of a spacing on too narrow a slit
        (0.1e-6, 0.01e-6, "rcos", {}),  # narrower than any sampling of the profile
        (55e-6, 0.5e-6, "tanh", {"centre": (5e-6, 0.0)}),  # a wide one, off by a node
    )
    for width, edge, kind, options in unresolved:
        with pytest.warns(SlitWidthWarning) as caught:
            soft(width, edge, kind, **options)
        assert not caught[0].filename.startswith(PACKAGE_FILES)
    # The remedy the message names, in both weightings and wherever the centre lies.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for weighting in ("amplitude", "quadrature"):
            for centre in (0.0, 2.5e-6, 5e-6):
                for kind in ("tanh", "rcos"):
                    options = {"weighting": weighting, "centre": (centre, 0.0)}
                    soft(20e-6, 10e-6, kind, **options)
        soft(3e-3, 1e-6)  # wider than the window, it clips nothing
        soft(60e-6, 4.0, "supergauss")


@pytest.mark.parametrize("nodes", [5, 6, 10, 20])
def test_a_slit_of_whole_spacings_keeps_as_many_nodes_wherever_it_is(
    beam: BeamFactory, nodes: int
):
    # The edges fall on nodes or midway between them, where rounding must not count.
    space = LineGrid(1.2e-3, 240)
    state = beam(space, 300e-6)
    centres = [*space.x[60:180:7], *(space.x[60:180:7] + 5e-6), 3e-6]
    for centre in centres:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            slit = Aperture(
                0.0, 0.95, shape="slit", extent=nodes * 1e-5, centre=(float(centre), 0)
            )
            result = slit.apply(state)
        assert result.report.diagnostics["realised_width"] == pytest.approx(
            nodes * 1e-5, rel=1e-12
        )
        lit = np.max(np.abs(_nodes(result.state)), axis=(0, 2, 3))
        kept = space.x[lit > 1e-9 * np.max(lit)]
        assert kept.size == nodes
        # Half-open: the left edge's node is in, the right edge's is out.
        assert kept[0] - centre >= -nodes * 5e-6 - 1e-10
        assert kept[-1] - centre < nodes * 5e-6 - 1e-10


def test_a_slit_wider_than_the_window_clips_nothing(beam: BeamFactory):
    state = beam(LineGrid(1.2e-3, 240), 300e-6)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = _slit(3e-3).apply(state)
    # The transform round trip alone.
    np.testing.assert_allclose(
        result.state.spectrum,
        state.spectrum,
        rtol=0,
        atol=1e-13 * np.max(np.abs(state.spectrum)),
    )


@pytest.fixture(scope="module")
def long_grid() -> EnvelopeGrid:
    """Return the band of the shared grid in a window of about 650 fs."""
    return EnvelopeGrid.from_limits(0.1, 800e-9, (750e-9, 850e-9), 500e-15)


def _share_outside(state: SpatialState, half: float) -> float:
    """Return the share of a state's energy later or earlier than ``half``.

    Read from the profile in the state's own window, which must hold the whole pulse.
    """
    grid = state.grid
    record = np.zeros((*state.spectrum.shape[:2], grid.n_t), complex)
    bins = np.rint((grid.omega - grid.omega0) / grid.d_omega).astype(int)
    record[:, :, bins % grid.n_t] = state.spectrum
    columns = np.sum(np.abs(np.fft.ifft(record, axis=2)) ** 2, axis=1)
    power = state.space.spectral_weights @ columns
    # A sample stands for the cell around it, half of which is out at either edge.
    past = (np.abs(grid.t) - half) / grid.dt
    return float(np.sum(power * np.clip(past + 0.5, 0.0, 1.0)) / np.sum(power))


NARROW, BROAD = (750e-9, 850e-9), (650e-9, 1.05e-6)
SILICA = SpatialMedium(fused_silica())
STEEP = LineGrid(7e-3, 2048)
STRAIGHT = LineGrid(1e-3, 64)
FAR_LINE = LineGrid(4.4e-3, 176)  # 50 um apart, a quarter of the beam's radius there
# Each case: the band, the window asked for, the beam, its gap and whether it warns.
# The delay past the one removed is L (1 / cos(0.05) - 1) / c, 4.2 ps/m, and fused
# silica's dispersion at 800 nm is 36 fs^2/mm.
ARRIVALS: dict[str, tuple[tuple[float, float], float, dict, FreeSpace, bool]] = {
    "steep, inside": (
        NARROW,
        500e-15,
        {"space": STEEP, "angle": 0.05, "waist": 0.2e-3},
        FreeSpace(0.05, VACUUM),
        False,
    ),
    "steep, a long pulse's tail outside": (
        NARROW,
        500e-15,
        {"space": STEEP, "angle": 0.05, "waist": 0.2e-3, "fwhm": 70e-15},
        FreeSpace(0.065, VACUUM),
        True,
    ),
    "steep, outside": (
        NARROW,
        500e-15,
        {"space": STEEP, "angle": 0.05, "waist": 0.2e-3},
        FreeSpace(0.1, VACUUM),
        True,
    ),
    "steep, late at the input": (
        NARROW,
        500e-15,
        {"space": STEEP, "angle": 0.05, "waist": 0.2e-3, "arrival": 150e-15},
        FreeSpace(0.04, VACUUM),
        True,
    ),
    "steep, early at the input": (
        NARROW,
        500e-15,
        {"space": STEEP, "angle": 0.05, "waist": 0.2e-3, "arrival": -200e-15},
        FreeSpace(0.09, VACUUM),
        False,
    ),
    "steep, Fresnel output": (
        NARROW,
        500e-15,
        {"space": LineGrid(4e-4, 320), "angle": 0.05, "waist": 1e-4, "fwhm": 70e-15},
        FreeSpace(0.07, VACUUM, output=FAR_LINE, output_method="fresnel"),
        True,
    ),
    "stretched in glass": (
        BROAD,
        600e-15,
        {"space": STRAIGHT, "waist": 0.3e-3, "fwhm": 12e-15, "gdd": 540e-30},
        FreeSpace(30e-3, SILICA),
        True,
    ),
    "compressed in glass": (
        BROAD,
        600e-15,
        {"space": STRAIGHT, "waist": 0.3e-3, "fwhm": 12e-15, "gdd": -540e-30},
        FreeSpace(30e-3, SILICA),
        False,
    ),
    "a narrow pulse in a broad band of glass": (
        (200e-9, 2e-6),
        300e-15,
        {"space": STRAIGHT, "waist": 0.3e-3, "fwhm": 50e-15},
        FreeSpace(10e-3, SILICA),
        False,
    ),
}


@pytest.mark.medium
@pytest.mark.parametrize("name", ARRIVALS)
def test_the_delay_share_is_what_a_long_window_finds_outside(name: str):
    limits, window, beam, gap, warns = ARRIVALS[name]
    options = {"angle": 0.0, "medium": gap.medium, **beam}
    short, long = (
        EnvelopeGrid.from_limits(0.1, 800e-9, limits, length)
        for length in (window, 8 * window)
    )
    truth = gap.apply(_steep(long, **options)).state
    outside = _share_outside(truth, short.n_t * short.dt / 2)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        report = gap.apply(_steep(short, **options)).report
    share = report.diagnostics["delay_wrap_share"]
    assert [one.category for one in caught] == [WindowDelayWarning] * warns
    assert (outside > 1e-6) == warns
    # The share in a steep tail moves by 1 % for a boundary moved by 0.1 fs. Below 1e-7
    # the two windows' own tails, of the band's hard edges, differ.
    assert share == pytest.approx(outside, rel=0.03, abs=1e-7)
    # Every output holds the whole beam, the Fresnel one 3.5 mm off the axis: its energy
    # is kept to the obliquity's 1e-3 that the paraxial kernel leaves in the angle.
    assert report.energy_out == pytest.approx(report.energy_in, rel=5e-3)


def _steep_mixture(space: LineGrid, scale: float, grid: EnvelopeGrid) -> FieldPlane:
    """An s beam along the normal, and `scale` times it as p light at 60 degrees."""
    x = space.x[:, None]
    spectral = np.exp(-(((grid.omega - grid.omega0) * 24e-15) ** 2)) * grid.active_mask
    beam = np.exp(-((x / 40e-6) ** 2)) * spectral
    tilted = scale * beam * np.exp(2j * np.pi * math.sin(math.pi / 3) * x / 800e-9)
    return FieldPlane.from_samples(
        np.stack([tilted, beam], axis=1),
        grid,
        PlaneGeometry(0.0),
        space=space,
        medium=VACUUM,
        exterior="zero",
    )


def _waves(space: LineGrid, grid: EnvelopeGrid, waves: dict) -> FieldPlane:
    """Plane waves: the amplitude of each component by its bin of the line's k_x."""
    samples = np.zeros((space.n_x, 2, grid.n_omega), dtype=complex)
    spectral = np.exp(-(((grid.omega - grid.omega0) * 24e-15) ** 2)) * grid.active_mask
    for (column, component), amplitude in waves.items():
        wave = np.exp(1j * space.k_x[column] * space.x)
        samples[:, component] += amplitude * wave[:, None] * spectral
    return FieldPlane.from_samples(
        samples, grid, PlaneGeometry(0.0), space=space, medium=VACUUM, exterior="zero"
    )


@pytest.mark.parametrize("beyond", ["refuse", "remove"])
@pytest.mark.parametrize("component", [0, 1], ids=["p", "s"])
@pytest.mark.parametrize("energy", [0.9e-6, 1.1e-6])
def test_light_that_wraps_is_weighed_by_its_energy(energy, component, beyond):
    grid = EnvelopeGrid.from_limits(1e-3, 800e-9, (750e-9, 850e-9), 1.5e-12)
    space = LineGrid(100e-6, 512)
    # The column nearest 60 degrees at the carrier, whose rays leave the window.
    steep = int(np.argmin(np.abs(space.k_x - math.sqrt(0.75) * grid.omega0 / C)))
    alone = [
        _waves(space, grid, {wave: 1.0}).energy()
        for wave in ((0, 1), (steep, component))
    ]
    scale = math.sqrt(energy * alone[0] / alone[1])
    plane = _waves(space, grid, {(0, 1): 1.0, (steep, component): scale})
    share = energy / (1 + energy)
    gap = FreeSpace(1e-4, VACUUM, edge_tolerance=1.0, beyond_window=beyond)
    if beyond == "refuse" and energy > 1e-6:
        with pytest.raises(CouplingError, match="travels beyond the window"):
            transport(plane, [gap])
        return
    report = transport(plane, [gap])[1].elements[0]
    assert report.diagnostics["wrap_share"] == pytest.approx(share, rel=1e-9)
    lost = (report.removed, report.numerical_error)
    if beyond == "refuse":
        lost = lost[::-1]
    # What is removed is the difference of two energies.
    assert lost[0] == pytest.approx(share * plane.energy(), rel=1e-6)
    assert lost[1] == 0.0


def test_a_wave_at_grazing_wraps_though_it_carries_no_energy():
    # The window holds 250 waves of 800 nm, so that one column is at q = k.
    grid = EnvelopeGrid.from_limits(1e-3, 800e-9, (750e-9, 850e-9), 1.5e-12)
    space = LineGrid(100e-6, 512)
    samples = np.zeros((space.n_x, 2, grid.n_omega), dtype=complex)
    carrier = int(np.argmin(np.abs(grid.omega - grid.omega0)))
    assert space.k_x[250] == pytest.approx(grid.omega[carrier] / C, rel=1e-12)
    samples[:, 1, carrier] = 1.0
    samples[:, 0, carrier] = 0.01 * np.exp(1j * space.k_x[250] * space.x)
    plane = FieldPlane.from_samples(
        samples, grid, PlaneGeometry(0.0), space=space, medium=VACUUM, exterior="zero"
    )
    gap = FreeSpace(1e-4, VACUUM, edge_tolerance=1.0)
    with pytest.raises(CouplingError, match="e-05 of the field travels beyond"):
        transport(plane, [gap])
    allowed = dataclasses.replace(gap, sampling_tolerance=1e-3)
    report = transport(plane, [allowed])[1].elements[0]
    assert report.diagnostics["wrap_share"] == pytest.approx(1e-4, rel=2e-4)
    assert report.numerical_error < 1e-20 * report.energy_in


@pytest.mark.parametrize(
    ("scale", "warns"), [(1.0, True), (1.1e-3, True), (6e-4, False)]
)
def test_the_delay_share_weighs_steep_p_light_by_its_energy(scale, warns):
    grid = EnvelopeGrid.from_limits(1e-3, 800e-9, (750e-9, 850e-9), 200e-15)
    gap = [FreeSpace(1.2 * C * grid.n_t * grid.dt, VACUUM)]
    plane = _steep_mixture(LineGrid(400e-6, 2048), scale, grid)
    energies, shares = [], []
    # On a line the components do not interfere, so the parts' shares add.
    for part in (0, 1):
        samples = np.zeros_like(plane.samples)
        samples[:, part] = plane.samples[:, part]
        alone = dataclasses.replace(plane, samples=samples)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", WindowDelayWarning)
            report = transport(alone, gap)[1].elements[0]
        energies.append(alone.energy())
        shares.append(report.diagnostics["delay_wrap_share"])
    assert shares[0] > 0.99 and shares[1] < 1e-12
    expected = np.dot(energies, shares) / plane.energy()
    # Twice the energy of its samples' squares: 1 / cos(60 degrees) over 1.
    assert expected == pytest.approx(2 * scale**2 / (1 + 2 * scale**2), rel=0.02)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        report = transport(plane, gap)[1].elements[0]
    # The emptiest columns, together below 1e-9 of the energy, are left out.
    assert report.diagnostics["delay_wrap_share"] == pytest.approx(expected, abs=2e-9)
    assert [one.category for one in caught] == [WindowDelayWarning] * warns


@pytest.mark.parametrize(
    ("space", "distance", "fresnel"),
    [
        (LineGrid(200e-6, 128), 1e-3, False),
        (FreeGrid(200e-6, 24, 200e-6, 24), 1e-3, False),
        (LineGrid(200e-6, 256), 20e-3, True),  # far enough for the kernel
    ],
    ids=["line", "cartesian", "line, Fresnel output"],
)
def test_a_gap_is_silent_where_a_glass_has_no_index_and_no_light(
    space: FreeGrid, distance: float, fresnel: bool
):
    # Schott's formula for N-BK7 has no real index in the band's far infrared.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", MaterialRangeWarning)
        glass = SpatialMedium(bk7())
        grid = FieldGrid.from_limits(0.1, 800e-9, (200e-9, 5e-6), 400e-15)
        lit = grid.active_mask & (grid.omega > 0)
        assert np.any(np.real(glass.index(grid.omega[lit])) == 0)
        pulse = GaussianPulse(wavelength=800e-9, fwhm=50e-15, energy=1e-6)
        plane = FieldPlane.from_pulse(
            SpatialPulse(pulse, 50e-6),
            grid,
            PlaneGeometry(0.0),
            space=space,
            medium=glass,
        )
    options = {"output": space, "output_method": "fresnel"} if fresnel else {}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warnings.simplefilter("ignore", MaterialRangeWarning)
        out, report = transport(plane, [FreeSpace(distance, glass, **options)])
    assert np.all(np.isfinite(out.samples))
    # The warning's own threshold: 20 mm of glass lengthens the pulse to 70 fs.
    assert report.elements[0].diagnostics["delay_wrap_share"] < 1e-6


def test_a_chain_of_gaps_warns_where_the_light_leaves(long_grid: EnvelopeGrid):
    state = _steep(long_grid, LineGrid(14e-3, 4096), 0.05, 0.2e-3)
    gap = FreeSpace(0.05, VACUUM)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        first = gap.apply(state)
    with pytest.warns(
        WindowDelayWarning, match=r"FreeSpace\(L=0.05 m\).*longer time window"
    ):
        second = gap.apply(first.state)
    assert second.report.diagnostics["delay_wrap_share"] > 0.99


def test_either_remedy_the_delay_warning_names_clears_it():
    pulse = GaussianPulse(wavelength=800e-9, fwhm=30e-15, energy=1e-6)
    short, longer = (
        EnvelopeGrid.from_limits(0.1, 800e-9, (750e-9, 850e-9), window)
        for window in (500e-15, 2e-12)
    )
    plane = FieldPlane.from_pulse(
        SpatialPulse(pulse, 0.2e-3, tilt=(0.05, 0.0)),
        short,
        PlaneGeometry(0.0),
        space=LineGrid(8e-3, 2560),
        medium=VACUUM,
    )
    both = "longer time window, or, if all the light is late together, a frame_delay"
    with pytest.warns(WindowDelayWarning, match=both) as caught:
        wrapped, _ = transport(plane, [FreeSpace(0.1, VACUUM)])
    # Nothing was said of a delay, so nothing is said of the phase k L.
    assert "plane.absolute()" not in str(caught[0].message)

    delay = 0.1 / C * (1 + 0.05**2 / 2)  # the message's own estimate, 417 fs late
    moved, _ = regrid(plane, longer)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        late, first = transport(plane, [FreeSpace(0.1, VACUUM, frame_delay=delay)])
        _, second = transport(moved, [FreeSpace(0.1, VACUUM)])
    for report in (first, second):  # measured 5e-12 and 1e-15
        assert report.elements[0].diagnostics["delay_wrap_share"] < 1e-10
    # The window follows the light: the same field, at its true arrival.
    np.testing.assert_allclose(
        np.abs(late.samples),
        np.abs(wrapped.samples),
        rtol=0,
        atol=1e-12 * np.max(np.abs(late.samples)),
    )
    assert late.reference.delay - plane.reference.delay == pytest.approx(delay)


def _mean_sine(plane: FieldPlane, axis: str) -> float:
    """Return the mean sine of the light's angle to the normal along x or y."""
    space = plane.basis.space
    assert isinstance(space, FreeGrid)
    if axis == "x":
        size = np.tile(space.k_x, space.n_y)
    else:
        size = np.repeat(space.k_y, space.n_x)
    lit = plane.grid.active_mask & (plane.grid.omega > 0)
    light = np.sum(np.abs(plane.samples[:, :, lit]) ** 2, axis=1)
    sine = -size[:, None] * C / plane.grid.omega[lit]
    return float(np.sum(sine * light) / np.sum(light))


@pytest.mark.parametrize("axis", ["line", "x", "y"])
def test_an_output_too_coarse_for_the_angle_warns_and_names_the_spacing(
    long_grid: EnvelopeGrid, axis: str
):
    # 0.1 rad at 800 nm needs a spacing below 4 um, less for the beam's own spread.
    sine, along = math.sin(0.1), "y" if axis == "y" else "x"
    tilt = (0.0, 0.1) if axis == "y" else (0.1, 0.0)
    pulse = GaussianPulse(wavelength=800e-9, fwhm=100e-15, energy=1e-6)
    beam = SpatialPulse(pulse, 40e-6, tilt=tilt)

    def grid_of(n: int) -> FreeGrid:
        if axis == "line":
            return LineGrid(120e-6, n)
        if axis == "x":
            return FreeGrid(120e-6, n, 120e-6, 24)
        return FreeGrid(120e-6, 24, 120e-6, n)

    plane = FieldPlane.from_pulse(
        beam, long_grid, PlaneGeometry(0.0), space=grid_of(120), medium=VACUUM
    )
    coarse, fine = grid_of(48), grid_of(72)  # 5.0 and 3.3 um
    with pytest.warns(OutputSpacingWarning, match=f"um in {along}") as caught:
        folded, report = transport(plane, [FreeSpace(0.0, VACUUM, output=coarse)])
    assert len(caught) == 1
    assert not caught[0].filename.startswith(PACKAGE_FILES)
    assert report.elements[0].diagnostics["output_folded_share"] > 0.99
    assert abs(_mean_sine(folded, along) - sine) > 0.05  # read at another angle
    # The remedy named is met by the fine grid, and not by the coarse one.
    named = re.search(rf"([\d.]+) um in {along}", str(caught[0].message))
    assert named is not None and 10 / 3 < float(named[1]) < 4.0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        held, report = transport(plane, [FreeSpace(0.0, VACUUM, output=fine)])
    assert report.elements[0].diagnostics["output_folded_share"] < 1e-6
    # The spread of angles and the band-limited sampling: far below the fold.
    assert _mean_sine(held, along) == pytest.approx(sine, rel=1e-3)


@pytest.mark.parametrize("radial", [False, True], ids=["line", "radial"])
def test_an_ordinary_beam_folds_nothing_and_a_fresnel_screen_only_reports(
    long_grid: EnvelopeGrid, radial: bool
):
    def grid_of(half: float, n: int) -> RadialGrid | LineGrid:
        return RadialGrid(half, n) if radial else LineGrid(half, 2 * n)

    pulse = GaussianPulse(wavelength=800e-9, fwhm=100e-15, energy=1e-6)
    plane = FieldPlane.from_pulse(
        SpatialPulse(pulse, 40e-6),
        long_grid,
        PlaneGeometry(0.0),
        space=grid_of(200e-6, 64),
        medium=VACUUM,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _, own = transport(plane, [FreeSpace(1e-3, VACUUM)])
        _, near = transport(
            plane, [FreeSpace(1e-3, VACUUM, output=grid_of(200e-6, 32))]
        )
        # The nodes, 0.4 mm apart, hold none of the beam's angles, 6 mrad.
        screen = grid_of(12.8e-3, 32)
        gap = FreeSpace(0.5, VACUUM, output=screen, output_method="fresnel")
        _, far = transport(plane, [gap])
    assert "output_folded_share" not in own.elements[0].diagnostics
    assert near.elements[0].diagnostics["output_folded_share"] < 1e-10
    assert far.elements[0].diagnostics["output_folded_share"] > 0.5
    with pytest.warns(OutputSpacingWarning):
        transport(plane, [FreeSpace(1e-3, VACUUM, output=grid_of(200e-6, 5))])


def _screen(kind: str, half: float, n: int) -> RadialGrid | FreeGrid:
    """Return a centred output grid of a half-width and a count of nodes."""
    if kind == "radial":
        return RadialGrid(half, n // 2)
    return LineGrid(half, n) if kind == "line" else FreeGrid(half, n, 1.5 * half, n)


def _inside(screen: RadialGrid | FreeGrid, centre: float, radius: float) -> float:
    """Return a Gaussian beam's share within a screen, its centre off the axis in x."""
    if isinstance(screen, RadialGrid):
        return 1 - math.exp(-2 * screen.outer_radius**2 / radius**2)
    share = 1.0
    for axis, at in ((screen.x, centre), (screen.y, 0.0)):
        if axis.size == 1:
            continue  # a line's y
        half = (axis[1] - axis[0]) / 2
        ends = [axis[0] - half - at, axis[-1] + half - at]
        low, high = (float(erf(math.sqrt(2) * end / radius)) for end in ends)
        share *= (high - low) / 2
    return share


@pytest.mark.medium
@pytest.mark.parametrize(
    ("kind", "angle", "half"),
    [
        ("line", 0.0, 0.3e-3),
        ("line", 6e-3, 0.3e-3),
        ("cartesian", 0.0, 0.25e-3),
        ("cartesian", 6e-3, 0.25e-3),
        ("radial", 0.0, 0.3e-3),
        ("line", 25e-3, 0.3e-3),  # nothing arrives on the screen
    ],
)
def test_light_beyond_a_fresnel_output_is_removed_and_said_to_be(
    kind: str, angle: float, half: float
):
    # 4 nm wide, so that one wavelength describes the beam.
    grid = EnvelopeGrid.from_limits(0.1, 800e-9, (785e-9, 815e-9), 1.2e-12)
    pulse = GaussianPulse(wavelength=800e-9, fwhm=0.25e-12, energy=1e-6)
    waist, distance = 40e-6, 0.05
    plane = FieldPlane.from_pulse(
        SpatialPulse(pulse, waist, tilt=(angle, 0.0) if angle else (0.0, 0.0)),
        grid,
        PlaneGeometry(0.0),
        space=_screen(kind, 160e-6, 64),
        medium=VACUUM,
    )
    radius = waist * math.hypot(1, distance * 800e-9 / (math.pi * waist**2))
    centre = distance * math.sin(angle)
    for n in (16, 32):  # two spacings, one error of the node rule each
        screen = _screen(kind, half, n)
        gap = FreeSpace(distance, VACUUM, output=screen, output_method="fresnel")
        with pytest.warns(OutputWindowWarning) as caught:
            _, report = transport(plane, [gap])
        assert [one.category for one in caught] == [OutputWindowWarning]
        assert not caught[0].filename.startswith(PACKAGE_FILES)
        item = report.elements[0]
        missed = 1 - _inside(screen, centre, radius)
        # The band's own spread, (4 nm / 800 nm)^2, and the steep edge's part of it.
        assert item.diagnostics["output_missed_share"] == pytest.approx(
            missed, abs=1e-4
        )
        assert item.removed == pytest.approx(missed * item.energy_in, rel=2e-4)
        # The share takes no error from the screen's nodes. The energy that is read on
        # them does, and it stays in the approximation error: on 8 and 16 radii, whose
        # rule meets the edge badly, 4e-2 and 2e-2, and on the others below 1e-3.
        node_rule = {"radial": 1.0 / n}.get(kind, 5e-3)
        assert abs(item.approximation_error) < node_rule * item.energy_in
        assert report.ledger_residual == pytest.approx(0, abs=1e-15 * item.energy_in)

    message = str(caught[0].message)
    named = re.search(r"rms radius of ([\d.]+) um", message)
    # The rms radius over the plane is w / sqrt(2), and w / 2 along one axis.
    expected = radius / (2 if kind == "line" else math.sqrt(2))
    assert named is not None
    assert float(named[1]) * 1e-6 == pytest.approx(expected, rel=2e-3)
    # The edge that the share counts to: the outermost node lies half a cell inside it.
    reach = f"{1e6 * half:g} um"
    if kind == "cartesian":
        reach += f" in x and {1.5e6 * half:g} um in y"
    assert f"the plane reaches {reach} from its centre" in message
    if kind != "radial":
        place = re.search(r"centred at x = (-?[\d.e-]+) ([a-z]*)m", message)
        assert place is not None
        scale = {"": 1.0, "m": 1e-3, "u": 1e-6}.get(place[2], 0.0)
        assert float(place[1]) * scale == pytest.approx(centre, abs=1e-6)


@pytest.mark.parametrize("cure", ["widen", "tilt"])
def test_either_remedy_of_a_missed_output_brings_the_light_back(cure: str):
    grid = EnvelopeGrid.from_limits(0.1, 800e-9, (750e-9, 850e-9), 400e-15)
    pulse = GaussianPulse(wavelength=800e-9, fwhm=60e-15, energy=1e-6)
    plane = FieldPlane.from_pulse(
        SpatialPulse(pulse, 40e-6, tilt=(25e-3, 0.0)),
        grid,
        PlaneGeometry(0.0),
        space=LineGrid(160e-6, 128),
        medium=VACUUM,
    )
    gap = FreeSpace(0.05, VACUUM, output=LineGrid(0.8e-3, 128), output_method="fresnel")
    with pytest.warns(OutputWindowWarning, match=r"Widen.*tilt of an Alignment"):
        transport(plane, [gap])
    # The message puts the light 1.25 mm off the axis with an rms radius of 0.16 mm.
    elements = {
        "widen": [dataclasses.replace(gap, output=LineGrid(2.2e-3, 400))],
        "tilt": [Alignment(tilt=(-25e-3, 0.0), model_error=1e-2), gap],
    }[cure]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _, report = transport(plane, elements)
    assert report.elements[-1].diagnostics["output_missed_share"] < 1e-5
    assert report.energy_out == pytest.approx(report.energy_in, rel=1e-3)


def test_a_band_limit_and_an_absorbing_gap_close_the_fresnel_ledger(
    beam: BeamFactory,
):
    glass = SpatialMedium(1.5 + 2e-6j)
    state = beam(LineGrid(160e-6, 128), 20e-6, medium=glass, fwhm=50e-15)
    options = {"output": LineGrid(1.5e-3, 400), "output_method": "fresnel"}
    gap = FreeSpace(0.05, glass, band_limit=8e-3, **options)
    report = gap.apply(state).report
    assert report.removed > 0.05 * report.energy_in
    assert report.specified_loss > 0.3 * report.energy_in
    # Each part of the light is lost once. The kernel is paraxial, to theta^2 / 2, and
    # the cut's ringing leaves the screen, a part in 1e4 of which is counted as missed.
    assert abs(report.approximation_error) < 1e-4 * report.energy_in


def test_a_dark_plane_misses_no_output(beam: BeamFactory):
    state = beam(LineGrid(160e-6, 64), 40e-6)
    dark = state.with_spectrum(0 * state.spectrum)
    gap = FreeSpace(0.05, VACUUM, output=LineGrid(0.3e-3, 16), output_method="fresnel")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        report = gap.apply(dark).report
    assert report.diagnostics["output_missed_share"] == 0.0
    assert report.removed == 0.0


@pytest.mark.parametrize("fresnel", [False, True], ids=["same grid", "fresnel"])
def test_a_kept_phase_warns_and_is_read_with_the_delay_removed(
    grid: EnvelopeGrid, fresnel: bool
):
    pulse = GaussianPulse(wavelength=800e-9, fwhm=30e-15, energy=1e-6)
    space = LineGrid(HALF_X, 256)
    plane = FieldPlane.from_pulse(
        SpatialPulse(pulse, WAIST),
        grid,
        PlaneGeometry(0.0),
        space=space,
        medium=VACUUM,
    )
    options = {"output": space, "output_method": "fresnel"} if fresnel else {}
    with pytest.warns(WindowDelayWarning, match=r"plane\.absolute\(\)") as caught:
        kept, _ = transport(plane, [FreeSpace(0.1, VACUUM, frame_delay=0.0, **options)])
    # The first line outside the package, which the type checks of a test run may hold.
    assert len(caught) == 1
    assert not caught[0].filename.startswith(PACKAGE_FILES)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        moved, _ = transport(plane, [FreeSpace(0.1, VACUUM, **options)])
    # The phase omega tau is some 8e5 rad, so rounding leaves 1e-10 of the peak.
    np.testing.assert_allclose(
        moved.absolute(),
        kept.samples,
        rtol=0,
        atol=1e-9 * np.max(np.abs(kept.samples)),
    )


@pytest.mark.parametrize("paraxial", [False, True], ids=["exact", "paraxial"])
@pytest.mark.parametrize("margin", [-60e-15, 0.0, 15e-15])
def test_the_delay_share_follows_the_medium_and_the_kernel(
    beam: BeamFactory, paraxial: bool, margin: float
):
    """The light's own delay at fixed transverse wavenumber, against a difference.

    ``frame_delay`` puts the arrival a margin past the window's edge, where the share is
    that of a Gaussian pulse beyond it.
    """
    straight = beam(LineGrid(0.6e-3, 2048), 0.1e-3, medium=SILICA, fwhm=100e-15)
    state = Alignment(tilt=(0.05, 0.0), model_error=0.05).apply(straight).state
    grid, distance = state.grid, 5e-3
    omega0 = grid.omega0
    index0 = float(np.real(SILICA.index(np.array([omega0])))[0])
    q = index0 * omega0 / C * math.sin(0.05)

    def phase(omega: float) -> float:
        k = float(np.real(SILICA.index(np.array([omega])))[0]) * omega / C
        return distance * (k - q**2 / (2 * k) if paraxial else math.sqrt(k**2 - q**2))

    step = 1e-4 * omega0
    arrival = (phase(omega0 + step) - phase(omega0 - step)) / (2 * step)
    gap = FreeSpace(
        distance,
        SILICA,
        output=LineGrid(0.45e-3, 400),
        output_method="fresnel" if paraxial else "angular",
        frame_delay=arrival - grid.n_t * grid.dt / 2 - margin,
    )
    with pytest.warns(WindowDelayWarning):
        report = gap.apply(state).report
    # The beam's own spread of delays, a few fs, is all that is left out.
    expected = (1 + erf(2 * math.sqrt(math.log(2)) * margin / 100e-15)) / 2
    assert report.diagnostics["delay_wrap_share"] == pytest.approx(expected, abs=0.01)


def test_a_dark_plane_has_no_delay_share(beam: BeamFactory):
    state = beam(LineGrid(HALF_X, N_X), WAIST)
    dark = state.with_spectrum(np.zeros_like(state.spectrum))
    report = FreeSpace(0.05, VACUUM, frame_delay=1e-9).apply(dark).report
    assert report.diagnostics["delay_wrap_share"] == 0.0


def _line_run(space: LineGrid, jones: tuple[complex, ...] = (1.0,)) -> Simulation:
    """Return a short linear line run in argon."""
    grid = EnvelopeGrid.from_limits(2e-3, 800e-9, (600e-9, 1.2e-6), 400e-15)
    pulse = GaussianPulse(wavelength=800e-9, fwhm=30e-15, energy=3e-9)
    return Simulation.from_free(
        grid,
        space,
        SpatialMedium("Ar", 1.0),
        [],
        SpatialPulse(pulse, 2.5e-5, jones=jones),
        settings=SimulationSettings(
            controller=PIController(rtol=1e-8, atol=1e-14),
            save_planes=[1e-3, 2e-3],
            dz_max=2e-4,
            dz_init=2e-4,
            backend="numpy_ref",
            absorber=bare_absorber(grid),
        ),
        noise=None,
    )


def test_free_space_continues_a_line_run():
    simulation = _line_run(LineGrid(3e-4, 128))
    output = simulation.run(progress="none")
    start = field_plane(output, 1, source=simulation)
    end = field_plane(output, 2, source=simulation)
    argon = SpatialMedium("Ar", 1.0)
    framed, report = transport(start, [FreeSpace(1e-3, argon)], frame=simulation.frame)
    assert isinstance(framed.basis.space, LineGrid)
    # The same exact k_z on the same columns as the run's five steps, whose phases of
    # some 1e4 rad round at 1e-12 (measured 6e-13).
    scale = np.linalg.norm(end.samples)
    assert np.linalg.norm(framed.samples - end.samples) <= 1e-11 * scale
    assert framed.reference.phase == pytest.approx(end.reference.phase, rel=1e-12)
    assert framed.reference.delay == pytest.approx(end.reference.delay, rel=1e-12)
    assert framed.basis.identity == end.basis.identity
    # Sums of the same positive terms.
    assert framed.energy() == pytest.approx(end.energy(), rel=1e-12)
    assert abs(report.ledger_residual) <= 1e-14 * report.energy_in


def _line_plane(
    port, space: LineGrid, jones: tuple[complex, ...] = (1.0,)
) -> FieldPlane:
    """Return a microjoule-per-metre line plane on a port's temporal grid."""
    pulse = GaussianPulse(wavelength=800e-9, fwhm=30e-15, energy=1e-6)
    return FieldPlane.from_pulse(
        SpatialPulse(pulse, 5e-5, jones=jones),
        port.grid,
        PlaneGeometry(0.0),
        space=space,
        medium=SpatialMedium("Ar", 1.0),
    )


def test_a_line_coupling_report_reads_per_metre():
    space = LineGrid(3e-4, 128)
    port = _line_run(space).input_port()
    report = couple(
        _line_plane(port, space), port, model=CouplingModel("same_basis")
    ).report
    assert report.energy_unit == "J/m"
    line = repr(report)
    assert "uJ/m incident" in line
    assert "uJ/m launched" in line
    rows = dict(report._describe()[1])
    for name in ("incident", "launched", "uncaptured"):
        assert str(rows[name]).endswith("J/m")


@pytest.mark.parametrize("cartesian", [False, True], ids=["line", "cartesian"])
def test_the_reports_and_the_plane_print_what_a_line_s_energy_is(
    grid: EnvelopeGrid, cartesian: bool
):
    space = FreeGrid(HALF_X, 32, HALF_X, 32) if cartesian else LineGrid(HALF_X, 32)
    unit, kind = ("J", "cartesian") if cartesian else ("J/m", "line")
    pulse = GaussianPulse(wavelength=800e-9, fwhm=30e-15, energy=1e-6)
    plane = FieldPlane.from_pulse(
        SpatialPulse(pulse, WAIST),
        grid,
        PlaneGeometry(0.0),
        space=space,
        medium=VACUUM,
    )
    assert plane.kind == "cartesian"
    assert repr(plane).startswith(f"FieldPlane({kind}, {space.n_columns}x")

    half, report = transport(plane, [Attenuator(0.5), FreeSpace(1e-3, VACUUM)])
    assert report.energy_unit == unit
    assert repr(report) == f"TransportReport(2 elements, 1 u{unit} in, 500 n{unit} out)"
    text = str(report)
    assert f"specified loss:      500 n{unit}" in text
    assert "[1]:" in text
    assert "FreeSpace(L=0.001 m)" in text
    _, nothing = transport(half, [])
    assert nothing.energy_unit == unit
    assert repr(nothing).startswith("TransportReport(0 elements, 500 n")

    longer = EnvelopeGrid.from_limits(0.1, 800e-9, (750e-9, 850e-9), 400e-15)
    _, moved = regrid(plane, longer)
    assert moved.energy_unit == unit
    assert repr(moved) == f"RegridReport(direct, 1 u{unit} in, 1 u{unit} out)"
    assert f"1 u{unit}" in str(moved)
    unknown = dataclasses.replace(moved, energy_in=None, energy_out=None)
    assert repr(unknown) == "RegridReport(direct, unknown in, unknown out)"


@pytest.mark.medium
def test_a_two_component_plane_names_what_a_one_component_run_needs():
    space, same = LineGrid(3e-4, 128), CouplingModel("same_basis")
    port = _line_run(space).input_port()
    plane = _line_plane(port, space, jones=(0.8, 0.6j))
    with pytest.raises(CouplingError, match=r"one component.*jones=\(1, 0\)"):
        couple(plane, port, model=same)
    # The remedy, on the receiving run's own beam.
    receiver = _line_run(space, jones=(1.0, 0.0))
    launch = couple(plane, receiver.input_port(), model=same).launch
    continued = receiver.with_input(launch)
    first = field_plane(continued.run(progress="none"), 0, source=continued)
    assert first.samples.shape == plane.samples.shape
    # Both components, 0.64 and 0.36 of the energy, are launched as they are.
    shares = np.sum(np.abs(first.samples) ** 2, axis=(0, 2))
    assert shares[1] / shares[0] == pytest.approx(0.36 / 0.64, rel=1e-12)


def test_couple_refuses_a_line_plane_into_any_other_port():
    space = LineGrid(3e-4, 128)
    port = _line_run(space).input_port()
    other = _line_plane(port, LineGrid(3e-4, 64))
    assert other.basis.identity is not None
    assert port.basis.identity is not None
    change = BasisChange(
        np.ones((128, 64), complex), other.basis.identity, port.basis.identity
    )
    guide = Simulation.from_capillary(
        75e-6,
        2e-3,
        "Ar",
        1.0,
        modes=2,
        n_save=2,
        noise=None,
        energy=1e-6,
        fwhm=30e-15,
        wavelength=800e-9,
        grid=port.grid,
        envelope=True,
    ).input_port()
    for target, model in (
        (port, CouplingModel("same_basis")),
        (port, CouplingModel("same_basis", basis_change=change)),
        (guide, CouplingModel("scalar_paraxial", model_error=0.1)),
        (guide, CouplingModel("same_basis")),
    ):
        with pytest.raises(CouplingError, match=r"J/m.*FreeGrid"):
            couple(other, target, model=model)


LINE, FLAT, ROUND = "line", "cartesian", "radial"
SPACES: dict[str, LineGrid | FreeGrid | RadialGrid] = {
    LINE: LineGrid(HALF_X, N_X),
    FLAT: FreeGrid(HALF_X, 32, HALF_X, 32),
    ROUND: RadialGrid(HALF_X, 32),
}
OBLIQUE_S = (math.sqrt(0.5), math.sqrt(0.5), 0.0)
REFUSED: dict[str, tuple[str, Element, str]] = {
    "circle": (LINE, Aperture(5e-4, BUDGET), "slit.*not 'circle'.*FreeGrid"),
    "ellipse": (
        LINE,
        Aperture(0.0, BUDGET, shape="ellipse", extent=(1e-3, 1e-3)),
        "slit.*not 'ellipse'.*FreeGrid",
    ),
    "rectangle": (
        LINE,
        Aperture(0.0, BUDGET, shape="rectangle", extent=(1e-3, 1e-3)),
        "slit.*not 'rectangle'.*FreeGrid",
    ),
    "y half-plane": (
        LINE,
        Aperture(0.0, BUDGET, shape="half_plane_y_ge"),
        "half-plane in x, not 'half_plane_y_ge'.*FreeGrid",
    ),
    "mask": (LINE, TransmissionMask(np.ones(N_X), BUDGET), "uniform in y.*FreeGrid"),
    "y tilt": (
        LINE,
        Alignment(tilt=(0.0, 1e-3), model_error=BUDGET),
        "x-z plane.*FreeGrid",
    ),
    "y lens": (LINE, ThinLens(1.0, BUDGET, axis="y"), "axis='x'.*FreeGrid"),
    "oblique mirror": (
        LINE,
        Mirror(1.0, -1.0, (0, 0, 1), (0, 0, -1), OBLIQUE_S),
        "align the s axis with the local x or y axis.*FreeGrid whose x or y axis",
    ),
    "output of another kind": (
        LINE,
        FreeSpace(0.05, VACUUM, output=FreeGrid(1e-3, 32, 1e-3, 32)),
        "same kind of grid as the source.*LineGrid",
    ),
    "a line output of a plane": (
        FLAT,
        FreeSpace(0.05, VACUUM, output=LineGrid(1e-3, 32)),
        "same kind of grid as the source.*FreeGrid",
    ),
    "radial x lens": (ROUND, ThinLens(1.0, BUDGET, axis="x"), "axis=None.*FreeGrid"),
    "radial y lens": (ROUND, ThinLens(1.0, BUDGET, axis="y"), "axis=None.*FreeGrid"),
    "radial slit": (ROUND, _slit(1e-3), "slit breaks cylindrical symmetry.*FreeGrid"),
    "slit off centre in y": (FLAT, _slit(1e-3, centre=(0.0, 1e-4)), "must be zero"),
    "slit with a radius": (
        FLAT,
        Aperture(1e-3, BUDGET, shape="slit", extent=1e-3),
        "give zero for a slit",
    ),
    "slit with two widths": (
        LINE,
        Aperture(0.0, BUDGET, shape="slit", extent=(1e-3, 1e-3)),
        "one finite, positive full width, extent=D_x",
    ),
    "slit with no width": (
        LINE,
        Aperture(0.0, BUDGET, shape="slit"),
        "one finite, positive full width, extent=D_x",
    ),
    "slit of zero width": (LINE, _slit(0.0), "one finite, positive full width"),
    "slit with a bad edge": (LINE, _slit(1e-3, kind="tanh"), "edge"),
    "rectangle with one width": (
        FLAT,
        Aperture(0.0, BUDGET, shape="rectangle", extent=1e-3),
        r"extent=\(D_x, D_y\)",
    ),
}


@pytest.mark.parametrize("name", REFUSED)
def test_an_element_refuses_a_grid_it_does_not_fit(beam: BeamFactory, name: str):
    space, element, match = REFUSED[name]
    with pytest.raises(CouplingError, match=match):
        element.apply(beam(SPACES[space], WAIST))


def test_a_lens_axis_is_x_y_or_none(beam: BeamFactory):
    lens = ThinLens(1.0, BUDGET)
    object.__setattr__(lens, "axis", "z")
    with pytest.raises(CouplingError, match="'x', 'y' or None"):
        lens.apply(beam(SPACES[FLAT], WAIST))


def test_outcouple_refuses_a_line():
    with pytest.raises(CouplingError, match=r"not uniform in y.*FreeGrid"):
        Outcouple(LineGrid(HALF_X, N_X))


def test_a_line_basis_is_cartesian():
    assert PlaneBasis.of_space(LineGrid(HALF_X, N_X)).kind == "cartesian"
