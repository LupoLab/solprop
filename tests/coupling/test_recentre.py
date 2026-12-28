# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Rigid moves of a beam: Recentre, and what a move carries off (SEP 62 section 5.5)."""

import dataclasses
import math

import numpy as np
import pytest
from tests.coupling.off_axis_cases import (
    AIR,
    LINE,
    ROUND,
    SHIFT,
    SPACE,
    beam_plane,
    both_storages,
    relative,
    window_centroid,
)

from solprop.constants import C
from solprop.coupling import (
    Alignment,
    CouplingModel,
    FieldPlane,
    Mirror,
    Recentre,
    couple,
    transport,
)
from solprop.coupling.elements import SpatialState
from solprop.driver import Simulation, SimulationSettings
from solprop.exceptions import CouplingError
from solprop.grid import EnvelopeGrid, LineGrid
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.spatial import SpatialFlux

SHIFTS = pytest.mark.parametrize(
    ("space", "shift"),
    [
        pytest.param(SPACE, (SHIFT, 0.0), id="x"),
        pytest.param(SPACE, (0.0, -SHIFT), id="y"),
        pytest.param(SPACE, (SHIFT, -0.5 * SHIFT), id="both"),
        pytest.param(LINE, (SHIFT, 0.0), id="line"),
    ],
)


@SHIFTS
def test_recentre_gives_one_field_from_either_storage(space, shift):
    outputs = []
    for plane in both_storages(space, shift, jones=(1.0, 0.5j)):
        out, report = transport(plane, [Recentre()])
        assert out.geometry.held == (0.0, 0.0)
        assert out.geometry.origin == plane.geometry.origin
        # Rounding of nodes some 1e-4 m from the centre.
        assert window_centroid(out) == pytest.approx((0.0, 0.0), abs=1e-17)
        moved = report.elements[0].diagnostics
        # Likewise: the whole move is the same, however the shift was stored.
        assert (moved["recentred_x"], moved["recentred_y"]) == pytest.approx(
            (-shift[0], -shift[1]), abs=1e-17
        )
        for axis, held in zip("xy", plane.geometry.held, strict=True):
            assert moved[f"held_cleared_{axis}"] == held
            assert moved[f"recentred_{axis}"] == pytest.approx(
                moved[f"window_shift_{axis}"] - held, abs=1e-18
            )
        # A translation changes no column's modulus: rounding of the sums.
        assert report.energy_out == pytest.approx(report.energy_in, rel=1e-14)
        outputs.append(out.samples)
    peak = np.max(np.abs(outputs[0]))
    # The translation is exact in the DFT representation: rounding of its phases.
    np.testing.assert_allclose(outputs[0], outputs[1], rtol=0, atol=1e-14 * peak)


def _lobes(parts: dict[float, float]) -> FieldPlane:
    """Return a line plane of period 2.4 mm with energy shares at given places, m."""
    line = LineGrid(1.2e-3, 240)
    grid = beam_plane(line).grid
    band = grid.active_mask & (grid.omega > 0)
    field = np.zeros(line.n_x)
    for at, share in parts.items():
        field += math.sqrt(share) * np.exp(-(((line.x - at) / 60e-6) ** 2))
    pulse = np.exp(-(((grid.omega - grid.omega0) / 5e13) ** 2)) * band
    # The plane's samples are the conjugate of the stored transform.
    spectrum = np.conj(np.fft.fft(field))[:, None, None] * pulse
    plane = beam_plane(line)
    return dataclasses.replace(plane, samples=spectrum.astype(complex))


def test_a_move_that_wraps_is_refused():
    # 80 % at -0.9 mm and 20 % at +0.9 mm: centring moves both by +0.54 mm, the second
    # past the edge at 1.2 mm and back in at -0.96 mm.
    plane = _lobes({-0.9e-3: 0.8, 0.9e-3: 0.2})
    for element in (Recentre(), Alignment(displacement=(0.54e-3, 0.0))):
        name = type(element).__name__
        with pytest.raises(
            CouplingError, match=rf"{name} .*carries 2\.000e-01 .*Widen"
        ):
            transport(plane, [element])
    # At 0.6 mm the same lobes move by 0.36 mm and stay inside.
    out, report = transport(_lobes({-0.6e-3: 0.8, 0.6e-3: 0.2}), [Recentre()])
    assert window_centroid(out)[0] == pytest.approx(
        0.0, abs=1e-17
    )  # rounding, as above
    # The 60 um lobes' own tails at 0.24 mm from the edge.
    assert report.elements[0].diagnostics["wrapped_share"] < 1e-12


def test_a_small_share_wraps_and_is_reported():
    plane = _lobes({-0.9e-3: 1 - 5e-5, 0.9e-3: 5e-5})
    for element in (Recentre(), Alignment(displacement=(0.9e-3, 0.0))):
        _, report = transport(plane, [element])
        share = report.elements[0].diagnostics["wrapped_share"]
        # The lobe whole; the first lobe's tail is below 1e-100.
        assert share == pytest.approx(5e-5, rel=1e-9)


def test_an_alignment_that_displaces_nothing_wraps_nothing():
    for tilt in ((0.0, 0.0), (1e-3, 0.0)):
        _, report = transport(beam_plane(), [Alignment(tilt=tilt, model_error=0.5)])
        assert report.elements[0].diagnostics["wrapped_share"] == 0.0


def test_the_centroid_is_that_of_the_energy_flux():
    # Two packets at 30 degrees and +-80 um with equal transverse fields, one p and one
    # s: their fluxes are as 1/cos to cos, 4/3 to 1, so the centroid lies a/7 towards
    # the p one, where the squared field puts it at 0.
    line = LineGrid(200e-6, 1600)
    grid = EnvelopeGrid.from_limits(0.1, 800e-9, (750e-9, 850e-9), 200e-15)
    bin_index = int(np.argmin(np.abs(grid.omega - grid.omega0)))
    k_x = 0.5 * grid.omega[bin_index] / C
    k_x = float(line.k_x[np.argmin(np.abs(line.k_x - k_x))])
    ratio = 1 - (k_x * C / grid.omega[bin_index]) ** 2  # cos^2: flux s over flux p
    at = 80e-6
    samples = np.zeros((line.n_x, 2, grid.n_omega), complex)
    for component, place in ((0, at), (1, -at)):
        packet = np.exp(-(((line.x - place) / 15e-6) ** 2) + 1j * k_x * line.x)
        samples[:, component, bin_index] = np.fft.fft(packet)
    state = SpatialState(grid, line, samples, AIR)
    report = Recentre().apply(state).report
    expected = -at * (1 - ratio) / (1 + ratio)
    # The packets' own spread of angles, (lambda / pi w)^2 = 3e-4 of cos^2, moves the
    # ratio of the fluxes in second order.
    assert report.diagnostics["recentred_x"] == pytest.approx(expected, rel=2e-3)
    assert expected == pytest.approx(-at / 7, rel=1e-2)  # to the nearest column's angle


def test_a_column_at_cutoff_does_not_move_the_centroid():
    # A window of a whole number of half wavelengths puts a column on q = k, where
    # rounding leaves some k_z real and its 1/cos some 1e8. Light there carries no flux.
    grid = EnvelopeGrid.from_limits(0.1, 800e-9, (750e-9, 850e-9), 200e-15)
    bin_index = int(np.argmin(np.abs(grid.omega - grid.omega0)))
    wave_number = grid.omega[bin_index] / C
    real = 0
    for halves in range(150, 170):
        line = LineGrid(halves * 400e-9, 2 * halves + 12)
        column = int(np.argmin(np.abs(line.k_x - wave_number)))
        assert abs(line.k_x[column] / wave_number - 1) < 1e-12  # rounding
        flux = SpatialFlux.resolve(grid, line, AIR)
        real += flux.admittance()[column, bin_index].real > 0
        beam = np.zeros((line.n_x, 1, grid.n_omega), complex)
        beam[:, 0, bin_index] = np.fft.fft(np.exp(-(((line.x - 2e-6) / 5e-6) ** 2)))
        beam[column, 0, bin_index] = 1.0
        report = Recentre().apply(SpatialState(grid, line, beam, AIR)).report
        # The beam's own centre, to the rounding of nodes some 60 um off.
        assert report.diagnostics["recentred_x"] == pytest.approx(-2e-6, abs=1e-18)
    assert real > 0


def test_a_folded_beam_is_recentred_alike():
    fold = Mirror(1.0, -1.0, (0, 0, 1), (1, 0, 0), (0, 1, 0))
    outputs = [
        transport(plane, [fold, Recentre()])[0]
        for plane in both_storages(SPACE, (SHIFT, 0.5 * SHIFT))
    ]
    # Rounding of the translations.
    assert relative(outputs[0].samples, outputs[1].samples) < 1e-14
    assert outputs[0].geometry == outputs[1].geometry


def test_recentre_ignores_a_line_s_y():
    # A field uniform in y is not moved along it, but the plane then holds nothing.
    out, report = transport(beam_plane(LINE, held=(SHIFT, 3e-5)), [Recentre()])
    moved = report.elements[0].diagnostics
    assert moved["recentred_y"] == moved["window_shift_y"] == 0.0
    assert moved["held_cleared_y"] == 3e-5
    assert out.geometry.held == (0.0, 0.0)


def test_recentre_of_a_dark_plane_clears_its_shift():
    plane = beam_plane(held=(SHIFT, 0.0))
    dark = dataclasses.replace(plane, samples=np.zeros_like(plane.samples))
    out, report = transport(dark, [Recentre()])
    assert out.geometry.held == (0.0, 0.0)
    assert report.elements[0].diagnostics["recentred_x"] == -SHIFT
    assert report.elements[0].diagnostics["wrapped_share"] == 0.0


def test_recentre_on_a_radial_plane_is_the_identity():
    plane = beam_plane(ROUND)
    out, report = transport(plane, [Recentre()])
    np.testing.assert_array_equal(out.samples, plane.samples)
    assert report.elements[0].element == "Recentre(none)"
    assert report.elements[0].diagnostics["recentred_x"] == 0.0
    with pytest.raises(CouplingError, match=r"radial plane holds a shift.*FreeGrid"):
        transport(beam_plane(ROUND, held=(1e-5, 0.0)), [Recentre()])


def test_a_beam_on_the_axis_is_reported_as_not_moved():
    out, report = transport(beam_plane(held=(SHIFT, 5e-5)), [Recentre(), Recentre()])
    first, second = report.elements
    assert first.element == "Recentre(moved by (-0.00018576, -5e-05) m)"
    # The second moves it by the rounding of the first.
    assert second.element == "Recentre(none)"
    assert abs(second.diagnostics["recentred_x"]) < 1e-17
    _, report = transport(beam_plane(held=(SHIFT, 0.0)), [Recentre()])
    assert report.elements[0].element == "Recentre(moved by (-0.00018576, 0) m)"
    assert out.geometry.held == (0.0, 0.0)


@pytest.mark.parametrize("nodes", [32, 64, 90, 100, 128, 250])
def test_a_field_that_fills_the_window_is_recentred(nodes):
    # Its nodes' mean lies half a spacing off, a move that brings the last node to the
    # edge of its cell and no further, on whichever side rounding puts it.
    line = LineGrid(1e-3, nodes)
    plane = beam_plane(line)
    samples = np.zeros_like(plane.samples)
    samples[0] = plane.samples[0]
    _, report = transport(dataclasses.replace(plane, samples=samples), [Recentre()])
    spacing = line.x[1] - line.x[0]
    moved = report.elements[0].diagnostics
    assert moved["recentred_x"] == pytest.approx(0.5 * spacing, rel=1e-9)  # rounding
    assert moved["wrapped_share"] == 0.0


def test_recentre_takes_no_arguments():
    with pytest.raises(TypeError):
        Recentre((1e-4, 0.0))  # pyright: ignore[reportCallIssue]


@pytest.mark.parametrize(
    ("space", "held"),
    [
        pytest.param(SPACE, (SHIFT, -5e-5), id="plane"),
        pytest.param(LINE, (SHIFT, 0.0), id="line"),
        pytest.param(LINE, (0.0, 3e-5), id="line, held in y"),
    ],
)
def test_recentre_brings_a_held_beam_onto_a_port_s_axis(space, held):
    """A port takes the beam where the plane holds it, and re-centred on its axis."""
    plane = beam_plane(space, held=held)
    pulse = GaussianPulse(wavelength=800e-9, fwhm=30e-15, energy=1e-6)
    port = Simulation.from_free(
        plane.grid,
        space,
        AIR,
        [],
        SpatialPulse(pulse, 100e-6),
        settings=SimulationSettings(backend="numpy_ref"),
        noise=None,
    ).input_port()
    same = CouplingModel("same_basis")
    centred, _ = transport(plane, [Recentre()])
    # A line is uniform in y: a shift held there is no displacement.
    seen = (held[0], 0.0 if space is LINE else held[1])
    for each, place in ((plane, seen), (centred, (0.0, 0.0))):
        report = couple(each, port, model=same).report
        # The centroid's rounding, in a window of 1.6 mm.
        assert report.offset == pytest.approx(place, rel=1e-12, abs=1e-15)
        # One basis: the whole beam enters, to the rounding of the energy sums.
        assert report.launched_energy == pytest.approx(plane.energy(), rel=1e-12)
