# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The oblique and reflectionless models of a planar interface (SEP 62, 4.3 and 4.4)."""

import dataclasses
import math
import re
import warnings
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest

from runtime_types import unchecked
from solprop._validation import PACKAGE_FILES
from solprop.constants import C
from solprop.coupling import FreeSpace, PlanarInterface
from solprop.coupling.elements import ElementResult, SpatialState
from solprop.exceptions import CouplingError, ObliqueInterfaceWarning
from solprop.grid import EnvelopeGrid, FreeGrid, LineGrid, RadialGrid
from solprop.physdata import GlassIndex, fused_silica
from solprop.spatial import SpatialMedium

EPS = float(np.finfo(float).eps)
WAVELENGTH = 800e-9
K_0 = 2 * math.pi / WAVELENGTH
VACUUM, GLASS = SpatialMedium(), SpatialMedium(1.5)
OBLIQUE = ("fresnel", "reflectionless")


def _waves(
    grid: EnvelopeGrid,
    space: RadialGrid | FreeGrid,
    amplitudes: dict[int, Sequence[complex]],
    medium: SpatialMedium = VACUUM,
    bin_: int | None = None,
) -> SpatialState:
    """Return plane waves, column to ``(E_x[, E_y])``, in one bin (the carrier's)."""
    bin_ = int(np.argmin(np.abs(grid.omega - grid.omega0))) if bin_ is None else bin_
    n_pol = len(next(iter(amplitudes.values())))
    spectrum = np.zeros((space.n_columns, n_pol, grid.n_omega), complex)
    for column, field in amplitudes.items():
        spectrum[column, :, bin_] = field
    return SpatialState(grid, space, spectrum, medium)


def _tilted(sine: float, column: int = 5, n_x: int = 16) -> LineGrid:
    """Return a line whose `column` has the transverse wave number ``sine k_0``."""
    return LineGrid(math.pi * column / (sine * K_0), n_x)


def _beam(
    grid: EnvelopeGrid,
    space: FreeGrid,
    medium: SpatialMedium,
    spread: float,
    angle: float = 0.0,
) -> SpatialState:
    """Return an x-polarised Gaussian beam of a 1/e^2 half-angle, tilted in x.

    `angle` and `spread` are in rad in `medium`; the pulse is 30 fs long.
    """
    band = grid.active_mask & (grid.omega > 0)
    omega = grid.omega[band]
    k = np.real(medium.index(omega)) * omega / C
    k_x = np.tile(space.k_x, space.n_y)[:, None]
    k_y = np.repeat(space.k_y, space.n_x)[:, None]
    # The stored column holds the physical wave vector's negative.
    offset = (k_x + k * math.sin(angle)) ** 2 + k_y**2
    profile = np.exp(-offset / (k * spread) ** 2)
    pulse = np.exp(-(((omega - grid.omega0) * 30e-15 / 2.355) ** 2))
    spectrum = np.zeros((space.n_columns, 1, grid.n_omega), complex)
    spectrum[:, 0, band] = profile * pulse
    return SpatialState(grid, space, spectrum, medium)


def _quietly(interface: PlanarInterface, state: SpatialState) -> ElementResult:
    """Apply an interface whose default model may warn of its error."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ObliqueInterfaceWarning)
        return interface.apply(state)


def _closed(report) -> None:
    """Check a ledger whose loss is formed from the reflected waves themselves."""
    # A few hundred roundings of sums of positive terms.
    assert abs(report.approximation_error) <= 1e-12 * report.energy_in


ANGLES = np.radians([0.5, 10.0, 25.0, 33.0, 40.0, 60.0, 80.0, 89.0, 89.9])
CRITICAL = math.asin(1 / 1.5)


@pytest.mark.parametrize(
    ("n_1", "n_2", "angles"),
    [
        (1.0, 1.5, ANGLES),
        (1.5, 1.0, CRITICAL * np.array([0.02, 0.3, 0.7, 0.95])),
        (1.5, 1.0, CRITICAL - np.radians([1.0, 0.1])),
    ],
    ids=["into glass", "into air", "near the critical angle"],
)
def test_the_coefficients_are_byrnes_at_every_angle(
    grid: EnvelopeGrid, centre: int, n_1, n_2, angles
):
    for angle in angles:
        space = _tilted(n_1 * math.sin(angle))
        first, second = SpatialMedium(n_1), SpatialMedium(n_2)
        sine = float(space.k_x[5]) / (n_1 * grid.omega[centre] / C)
        cos_1 = math.sqrt(1 - sine**2)
        cos_2 = math.sqrt(1 - (n_1 * sine / n_2) ** 2)
        # Byrnes, arXiv:1603.02720, eq. (6), on the full field amplitudes.
        t_s = 2 * n_1 * cos_1 / (n_1 * cos_1 + n_2 * cos_2)
        t_p = 2 * n_1 * cos_1 / (n_2 * cos_1 + n_1 * cos_2)
        r_s = (n_1 * cos_1 - n_2 * cos_2) / (n_1 * cos_1 + n_2 * cos_2)
        r_p = (n_2 * cos_1 - n_1 * cos_2) / (n_2 * cos_1 + n_1 * cos_2)
        root = math.sqrt(n_2 * cos_2 / (n_1 * cos_1))
        for axis, t, r in ((1, t_s, r_s), (0, t_p, r_p)):
            field = [0.0, 0.0]
            field[axis] = 1.0
            state = _waves(grid, space, {5: field}, first)
            result = PlanarInterface(first, second, "fresnel").apply(state)
            out = result.state.spectrum[5, :, centre]
            # A p wave's transverse part is cos(theta) of its field.
            scale = cos_1 / cos_2 if axis == 0 else 1.0
            # Rounding: the relative error of a cosine 0.1 degrees from grazing is
            # eps / cos^2 = 1e-10 of a coefficient that has fallen with it.
            np.testing.assert_allclose(root * scale * out[axis], root * t, atol=1e-12)
            assert out[1 - axis] == 0
            report = result.report
            reflectance = report.specified_loss / report.energy_in
            assert reflectance == pytest.approx(r**2, abs=1e-12)
            assert reflectance + (root * t) ** 2 == pytest.approx(1.0, abs=1e-12)
            assert report.energy_out / report.energy_in == pytest.approx(
                (root * t) ** 2, abs=1e-12
            )
            _closed(report)


@pytest.mark.parametrize(("n_1", "n_2"), [(1.0, 1.5), (1.5, 1.0)])
def test_no_p_wave_is_reflected_at_brewsters_angle(grid: EnvelopeGrid, n_1, n_2):
    space = _tilted(n_1 * math.sin(math.atan(n_2 / n_1)))
    first, second = SpatialMedium(n_1), SpatialMedium(n_2)
    state = _waves(grid, space, {5: (1.0,)}, first)
    report = PlanarInterface(first, second, "fresnel").apply(state).report
    # r_p vanishes to rounding, and its square far below it.
    assert 0 <= report.specified_loss <= 1e-14 * report.energy_in
    assert report.energy_out == pytest.approx(report.energy_in, rel=1e-13)


def test_the_oblique_model_mixes_s_and_p_off_the_axes(grid: EnvelopeGrid, centre: int):
    # A column whose wave vector is 30 degrees from x, at 40 degrees to the axis.
    sine = math.sin(math.radians(40.0))
    azimuth = math.radians(30.0)
    space = FreeGrid(
        math.pi * 3 / (sine * math.cos(azimuth) * K_0),
        8,
        math.pi * 3 / (sine * math.sin(azimuth) * K_0),
        8,
    )
    column = 3 + 8 * 3
    result = PlanarInterface(VACUUM, GLASS, "fresnel").apply(
        _waves(grid, space, {column: (1.0,)})
    )
    k = grid.omega[centre] / C
    q_x, q_y = float(space.k_x[3]), float(space.k_y[3])
    sine = math.hypot(q_x, q_y) / k
    turn = np.array([[q_x, q_y], [-q_y, q_x]]) / math.hypot(q_x, q_y)
    cos_1, cos_2 = math.sqrt(1 - sine**2), math.sqrt(1 - (sine / 1.5) ** 2)
    t_s = 2 * cos_1 / (cos_1 + 1.5 * cos_2)
    t_p = 2 * cos_1 / (1.5 * cos_1 + cos_2) * cos_2 / cos_1  # of the transverse part
    expected = turn.T @ np.diag([t_p, t_s]) @ turn @ np.array([1.0, 0.0])
    assert result.state.n_pol == 2
    # A dozen products of numbers of order one.
    np.testing.assert_allclose(
        result.state.spectrum[column, :, centre], expected, rtol=1e-13
    )
    assert abs(expected[1]) > 0.02
    _closed(result.report)
    # On the grid's axes s and p are y and x, and one component stays one.
    straight = PlanarInterface(VACUUM, GLASS, "fresnel").apply(
        _waves(grid, space, {3: (1.0,), 8 * 3: (0.5j,)})
    )
    assert straight.state.n_pol == 1


def test_normal_incidence_is_unchanged(grid: EnvelopeGrid):
    space = LineGrid(1e-3, 16)
    band = grid.active_mask & (grid.omega > 0)
    first, second = SpatialMedium(1.3), SpatialMedium(1.7)
    spectrum = np.zeros((16, 2, grid.n_omega), complex)
    spectrum[:, :, band] = 1.0 + 0.5j
    spectrum[1:] *= 1e-3
    state = SpatialState(grid, space, spectrum, first)
    normal = PlanarInterface(first, second).apply(state)
    # The coefficient as it has always been formed, exactly: a structural contract.
    factor = 2 * np.full(band.sum(), 1.3) / (np.full(band.sum(), 1.3) + 1.7)
    assert np.array_equal(
        normal.state.spectrum[..., band], factor * spectrum[..., band]
    )
    assert PlanarInterface(first, second).model == "normal"
    assert normal.report.element == "PlanarInterface(normal incidence)"
    fresnel = PlanarInterface(first, second, "fresnel").apply(state)
    # Some ten roundings of products of order one.
    np.testing.assert_allclose(
        fresnel.state.spectrum[0], normal.state.spectrum[0], rtol=1e-14
    )
    assert fresnel.report.element == "PlanarInterface(fresnel)"


def test_the_default_warns_on_steep_light(grid: EnvelopeGrid):
    line = LineGrid(60e-6, 512)
    interface = PlanarInterface(GLASS, VACUUM)
    steep = _beam(grid, line, GLASS, 0.02, math.radians(12.0))
    with pytest.warns(ObliqueInterfaceWarning, match='model="fresnel"') as caught:
        report = interface.apply(steep).report
    # The first line outside the package, which the type checks of a test run may hold.
    assert len(caught) == 1 and not caught[0].filename.startswith(PACKAGE_FILES)
    # The plane wave's own ratio, cos_1 / cos_2 = 1.029 of the transmitted share: 0.988
    # of the input, moved by the beam's own spread of angles.
    assert report.energy_out / report.energy_in == pytest.approx(0.988, abs=2e-3)
    assert report.diagnostics["oblique_departure"] == pytest.approx(0.028, abs=2e-3)
    # The remedy it names is exact, and creates no energy.
    exact = PlanarInterface(GLASS, VACUUM, "fresnel").apply(steep).report
    assert exact.energy_out < exact.energy_in
    _closed(exact)

    gentle = interface.apply(_beam(grid, line, GLASS, 0.005, math.radians(5.0)))
    # 0.96 (cos_1 / cos_2 - 1) at 5 degrees, and the beam's spread.
    assert gentle.report.diagnostics["oblique_departure"] == pytest.approx(
        0.0046, abs=3e-4
    )


def test_the_default_warns_where_s_and_p_cancel(grid: EnvelopeGrid):
    space = FreeGrid(8.3e-6, 48, 8.3e-6, 48)
    state = _beam(grid, space, GLASS, math.radians(15.0))
    with pytest.warns(ObliqueInterfaceWarning):
        report = PlanarInterface(GLASS, VACUUM).apply(state).report
    # Half s and half p, whose errors have opposite signs: the net one is far smaller.
    net = abs(report.approximation_error) / report.energy_in
    assert net < 0.1 * report.diagnostics["oblique_departure"]
    assert report.diagnostics["oblique_departure"] > 0.01


STEEP = re.compile(r"^PlanarInterface: .* gives out (\(1 \+ )?([\d.e+-]+)\)? times")


def _gain(caught: pytest.ExceptionInfo[CouplingError]) -> float:
    """Return the ratio of the energies that a refusal states."""
    stated = STEEP.match(str(caught.value))
    assert stated is not None, str(caught.value)
    return float(stated[2]) + (stated[1] is not None)


@pytest.mark.parametrize(
    ("first", "second", "degrees", "field"),
    [(GLASS, VACUUM, 35.0, (1.0,)), (VACUUM, GLASS, 60.0, (0.0, 1.0))],
    ids=["p, into air", "s, into glass"],
)
def test_the_default_refuses_to_create_energy(
    grid: EnvelopeGrid, centre: int, first, second, degrees, field
):
    n_1, n_2 = (
        float(np.real(one.index(grid.omega)[centre])) for one in (first, second)
    )
    space = _tilted(n_1 * math.sin(math.radians(degrees)))
    state = _waves(grid, space, {5: field}, first)
    with pytest.raises(CouplingError, match='model="fresnel"') as caught:
        PlanarInterface(first, second).apply(state)
    sine = float(space.k_x[5]) * C / (n_1 * grid.omega[centre])
    cos_1, cos_2 = math.sqrt(1 - sine**2), math.sqrt(1 - (n_1 * sine / n_2) ** 2)
    # The flux of a p wave of given transverse field goes as n / cos, of an s as n cos.
    ratio = cos_1 / cos_2 if len(field) == 1 else cos_2 / cos_1
    expected = (n_2 / n_1) * (2 * n_1 / (n_1 + n_2)) ** 2 * ratio
    assert expected > 1.5
    # The message has four digits.
    assert _gain(caught) == pytest.approx(expected, rel=5e-4)
    assert "reflectionless" in str(caught.value)
    assert "FreeGrid" not in str(caught.value) and "band_limit" not in str(caught.value)
    # Either remedy, on the same plane.
    for model in OBLIQUE:
        _closed(PlanarInterface(first, second, model).apply(state).report)


def test_the_default_is_refused_from_where_it_creates_energy(grid: EnvelopeGrid):
    # 0.96 cos_1 / cos_2 = 1, with sin_2 = 1.5 sin_1.
    edge = math.sqrt((1 - 0.96**2) / (1.5**2 - 0.96**2))
    assert math.degrees(math.asin(edge)) == pytest.approx(14.06, abs=0.01)
    interface = PlanarInterface(GLASS, VACUUM)

    def wave(sine: float, *field: complex) -> SpatialState:
        return _waves(grid, _tilted(1.5 * sine), {5: field}, GLASS)

    # The carrier's bin lies within 1e-3 of 800 nm, and so does the wave's sine.
    with pytest.warns(ObliqueInterfaceWarning, match='model="fresnel"'):
        report = interface.apply(wave(edge * (1 - 2e-3), 1.0)).report
    assert 0.999 < report.energy_out / report.energy_in < 1
    with pytest.raises(CouplingError, match="gives out") as caught:
        interface.apply(wave(edge * (1 + 2e-3), 1.0))
    assert 1 < _gain(caught) < 1.001
    # s light loses energy there, and as much of it as of p light hides the gain.
    steep = math.sin(math.radians(35.0))
    for field in ((0.0, 1.0), (0.5, 1.0)):
        with pytest.warns(ObliqueInterfaceWarning):
            report = interface.apply(wave(steep, *field)).report
        assert report.energy_out < report.energy_in


@pytest.mark.parametrize("n_1", [1.0003, 1.0])
def test_a_gain_far_below_the_warning_is_silent(grid: EnvelopeGrid, n_1: float):
    # From a gas into vacuum R is 2e-8, less than p light at 5 degrees gains; between
    # equal indices only rounding is left.
    first = SpatialMedium(n_1)
    state = _waves(grid, _tilted(math.sin(math.radians(5.0))), {5: (1.0,)}, first)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        report = PlanarInterface(first, VACUUM).apply(state).report
    gain = report.energy_out / report.energy_in - 1
    sine = math.sin(math.radians(5.0)) / n_1
    expected = math.sqrt((1 - sine**2) / (1 - (n_1 * sine) ** 2)) * (
        1 - ((n_1 - 1) / (n_1 + 1)) ** 2
    )
    # The carrier's bin moves the square of the sine by up to 2e-3 of itself; rounding.
    assert gain == pytest.approx(expected - 1, rel=3e-3, abs=1e-14)
    assert n_1 == 1.0 or gain > 1e-6


def test_a_radial_gain_is_refused_and_names_a_grid_that_works(grid: EnvelopeGrid):
    space = RadialGrid(20e-6, 64)
    column = int(np.argmin(np.abs(space.k_r - 1.5 * K_0 * math.sin(0.65))))
    state = _waves(grid, space, {column: (1.0,)}, GLASS)
    with pytest.raises(CouplingError, match=r"plane built on.*FreeGrid") as caught:
        PlanarInterface(GLASS, VACUUM).apply(state)
    assert _gain(caught) > 1 and 'model="fresnel"' in str(caught.value)
    # The remedy: the same ring of light on a Cartesian grid.
    square = FreeGrid(8.3e-6, 48, 8.3e-6, 48)
    k_r = np.hypot(np.tile(square.k_x, 48), np.repeat(square.k_y, 48))
    ring = np.flatnonzero(np.abs(k_r - space.k_r[column]) < square.k_x[1])
    built = _waves(grid, square, dict.fromkeys(ring.tolist(), (1.0,)), GLASS)
    report = PlanarInterface(GLASS, VACUUM, "fresnel").apply(built).report
    assert report.energy_out < report.energy_in
    _closed(report)


def test_a_gain_with_some_evanescent_light_names_both_remedies(grid: EnvelopeGrid):
    # s light at 64 degrees gains more than the weak evanescent wave is given.
    state = _waves(grid, _tilted(1.2, 8, 32), {6: (0.0, 1.0), 8: (0.0, 1e-2)})
    interface = PlanarInterface(VACUUM, GLASS)
    with pytest.raises(CouplingError, match=r'fresnel".*band_limit=1\.57'):
        interface.apply(state)
    gap = FreeSpace(0.0, VACUUM, band_limit=1.57, edge_tolerance=1.0)
    cleared = gap.apply(state).state
    _closed(PlanarInterface(VACUUM, GLASS, "fresnel").apply(cleared).report)


def test_a_warning_with_some_evanescent_light_names_both_remedies(grid: EnvelopeGrid):
    # p light at 64 degrees loses more than the weak evanescent wave is given.
    space = _tilted(1.2, 8, 32)
    interface = PlanarInterface(VACUUM, GLASS)
    state = _waves(grid, space, {6: (1.0, 0.0), 8: (0.0, 1e-2)})
    with pytest.warns(ObliqueInterfaceWarning) as caught:
        interface.apply(state)
    message = str(caught[0].message)
    assert 'Use model="fresnel"' in message
    assert "Both oblique models refuse light that is evanescent" in message
    with pytest.raises(CouplingError, match="evanescent"):
        PlanarInterface(VACUUM, GLASS, "fresnel").apply(state)
    gap = FreeSpace(0.0, VACUUM, band_limit=1.57, edge_tolerance=1.0)
    cleared = gap.apply(state).state
    _closed(PlanarInterface(VACUUM, GLASS, "fresnel").apply(cleared).report)
    # Without such light there is nothing to remove, and nothing is said of it.
    with pytest.warns(ObliqueInterfaceWarning) as caught:
        interface.apply(_waves(grid, space, {6: (1.0,)}))
    assert "evanescent" not in str(caught[0].message)


def test_a_radial_plane_keeps_the_normal_model_and_names_the_grid(
    grid: EnvelopeGrid,
):
    space = RadialGrid(20e-6, 64)
    column = int(np.argmin(np.abs(space.k_r - 1.5 * K_0 * math.sin(0.35))))
    state = _waves(grid, space, {column: (1.0,)}, GLASS)
    with pytest.warns(ObliqueInterfaceWarning, match="Cartesian grid"):
        report = PlanarInterface(GLASS, VACUUM).apply(state).report
    sine = float(space.k_r[column]) / (1.5 * K_0)
    ratio = math.sqrt(1 - (1.5 * sine) ** 2) / math.sqrt(1 - sine**2)
    # Half the transverse field is s and half p, each off by its own flux ratio. The
    # carrier's bin is within 1e-3 of 800 nm.
    weights = np.array([1.0, 1 / (1 - sine**2)])
    errors = 0.96 * np.abs(np.array([ratio, 1 / ratio]) - 1)
    assert report.diagnostics["oblique_departure"] == pytest.approx(
        float(np.sum(weights * errors) / np.sum(weights)), rel=1e-2
    )
    for model in OBLIQUE:
        with pytest.raises(CouplingError, match="Cartesian or line grid"):
            PlanarInterface(GLASS, VACUUM, model).apply(state)


def test_light_beyond_the_critical_angle_is_reported(grid: EnvelopeGrid, centre: int):
    space = _tilted(1.2)
    state = _waves(grid, space, {0: (1.0, 0.5), 5: (1.0, 2.0j)}, GLASS)
    alone = _waves(grid, space, {5: (1.0, 2.0j)}, GLASS)
    for model in OBLIQUE:
        result = PlanarInterface(GLASS, VACUUM, model).apply(state)
        assert not np.any(result.state.spectrum[5])
        report = result.report
        lost = PlanarInterface(GLASS, VACUUM, model).apply(alone).report
        assert lost.energy_out == 0
        # One column's energy, by two routes of a few products each.
        assert lost.specified_loss == pytest.approx(lost.energy_in, rel=1e-13)
        assert report.diagnostics["totally_reflected"] == pytest.approx(
            lost.energy_in, rel=1e-13
        )
        assert lost.diagnostics["grazing_share"] == 0
        reflected = 0.04 if model == "fresnel" else 0.0
        assert report.specified_loss == pytest.approx(
            lost.energy_in + reflected * (report.energy_in - lost.energy_in), rel=1e-13
        )
        _closed(report)
    # The default lets nothing out there either, and says so as its error.
    with pytest.warns(ObliqueInterfaceWarning):
        report = PlanarInterface(GLASS, VACUUM).apply(alone).report
    assert report.energy_out == 0
    assert report.diagnostics["oblique_departure"] == pytest.approx(0.96, rel=1e-13)
    assert grid.omega[centre] > 0


@pytest.mark.parametrize("model", OBLIQUE)
def test_light_that_could_tunnel_is_refused(grid: EnvelopeGrid, centre: int, model):
    space = _tilted(1.2)  # evanescent in vacuum, propagating in glass
    interface = PlanarInterface(VACUUM, GLASS, model)
    lit = _waves(grid, space, {0: (1.0,), 5: (1e-4,)})
    with pytest.raises(CouplingError, match="tunnel") as caught:
        interface.apply(lit)
    # The remedy it names. Plane waves fill the window, which it says how to admit.
    assert "band_limit=1.57) (with edge_tolerance=1.0 if" in str(caught.value)
    with pytest.raises(CouplingError, match="edge_tolerance"):
        FreeSpace(0.0, VACUUM, band_limit=1.57).apply(lit)
    cleared = FreeSpace(0.0, VACUUM, band_limit=1.57, edge_tolerance=1.0).apply(lit)
    assert interface.apply(cleared.state).report.energy_out > 0
    # Rounding of a transform is admitted, removed and counted.
    result = interface.apply(_waves(grid, space, {0: (1.0,), 5: (1e-10,)}))
    assert not np.any(result.state.spectrum[5])
    assert result.report.diagnostics["evanescent_share"] == pytest.approx(
        1e-20, rel=1e-6
    )
    assert np.any(result.state.spectrum[0, 0, centre])


@pytest.mark.parametrize("model", OBLIQUE)
def test_a_column_exactly_at_cutoff_is_not_amplified(
    grid: EnvelopeGrid, centre: int, model
):
    # 100 um holds 250 half periods of 800 nm: column 250 grazes in vacuum, and only
    # rounding would say on which side.
    space = LineGrid(100e-6, 512)
    assert float(space.k_x[250]) * C / grid.omega[centre] == pytest.approx(
        1.0, abs=4 * EPS
    )
    state = _waves(grid, space, {0: (1.0, 1.0), 250: (1.0, 1.0)}, GLASS)
    result = PlanarInterface(GLASS, VACUUM, model).apply(state)
    assert not np.any(result.state.spectrum[250])
    assert result.report.diagnostics["totally_reflected"] > 0
    assert result.report.diagnostics["grazing_share"] == 0
    _closed(result.report)
    # From vacuum the wave carries no flux, as an evanescent one.
    with pytest.raises(CouplingError, match="tunnel"):
        PlanarInterface(VACUUM, GLASS, model).apply(
            _waves(grid, space, {0: (1.0, 1.0), 250: (1.0, 1.0)})
        )
    speck = _waves(grid, space, {0: (1.0, 1.0), 250: (1e-10, 1e-10)})
    result = PlanarInterface(VACUUM, GLASS, model).apply(speck)
    assert not np.any(result.state.spectrum[250])


def test_the_default_does_not_amplify_a_column_at_cutoff(grid: EnvelopeGrid):
    space = LineGrid(100e-6, 512)
    state = _waves(grid, space, {0: (1.0, 1.0), 250: (1e-2, 1e-2)}, GLASS)
    report = PlanarInterface(GLASS, VACUUM).apply(state).report
    # The column's light counts as totally reflected, 1e-4 of the content on the axis;
    # its p part, over a cosine that rounding sets, would be 1e4 times the plane.
    assert report.energy_out / report.energy_in == pytest.approx(0.96, abs=2e-4)
    assert report.diagnostics["oblique_departure"] < 2e-4


@pytest.fixture(scope="module")
def broad() -> EnvelopeGrid:
    """Return a grid from 500 to 1400 nm, where silica's model begins to absorb."""
    return EnvelopeGrid.from_limits(0.1, WAVELENGTH, (500e-9, 1400e-9), 200e-15)


@pytest.mark.parametrize("model", ["normal", *OBLIQUE])
def test_fused_silica_into_air(broad: EnvelopeGrid, model):
    silica = SpatialMedium(fused_silica())
    band = broad.active_mask & (broad.omega > 0)
    index = silica.index(broad.omega[band])
    assert np.max(np.abs(np.imag(index)) / np.real(index)) > 4e-4
    state = _beam(broad, LineGrid(1e-3, 32), silica, 1e-3)
    report = PlanarInterface(silica, VACUUM, model).apply(state).report
    n = float(np.real(silica.index(np.array([broad.omega0])))[0])
    # At the carrier; the index's change over the pulse sets the tolerance.
    expected = 1.0 if model == "reflectionless" else 4 * n / (1 + n) ** 2
    assert report.energy_out / report.energy_in == pytest.approx(expected, rel=1e-4)


@pytest.mark.parametrize("model", ["normal", *OBLIQUE])
def test_absorption_is_judged_where_the_light_is(broad: EnvelopeGrid, model):
    silica = SpatialMedium(fused_silica())
    line = _tilted(0.5)
    red = np.flatnonzero(broad.active_mask & (broad.omega > 0))
    red = int(red[np.argmin(broad.omega[red])])
    for first, second, name in (
        (silica, VACUUM, "first"),
        (VACUUM, silica, "second"),
    ):
        interface = PlanarInterface(first, second, model)
        dark = _waves(broad, line, {0: (1.0,)}, first)
        assert interface.apply(dark).report.energy_out > 0
        lit = _waves(broad, line, {0: (1.0,)}, first, red)
        with pytest.raises(CouplingError, match=f"{name} medium absorbs"):
            interface.apply(lit)


@pytest.mark.parametrize("model", ["normal", *OBLIQUE])
def test_absorption_counts_more_near_the_critical_angle(grid: EnvelopeGrid, model):
    # |Im n| / Re n = 5e-5 is admitted along the axis, at half the limit; 80 degrees in
    # the second medium multiplies it by 33.
    tinted = SpatialMedium(1.0 + 5e-5j)
    interface = PlanarInterface(GLASS, tinted, model)
    space = _tilted(math.sin(math.radians(80.0)))
    interface.apply(_waves(grid, space, {0: (1.0,)}, GLASS))
    with pytest.raises(CouplingError, match="critical angle"):
        _quietly(interface, _waves(grid, space, {5: (1.0,)}, GLASS))


@pytest.mark.parametrize("model", ["normal", *OBLIQUE])
def test_a_metal_absorbs_and_does_not_reflect_totally(grid: EnvelopeGrid, model):
    # Its square index is negative, so its own k_z propagates nowhere.
    metal = PlanarInterface(VACUUM, SpatialMedium(0.2 + 5j), model)
    with pytest.raises(CouplingError, match="second medium absorbs"):
        metal.apply(_waves(grid, LineGrid(1e-3, 8), {0: (1.0,)}))


@pytest.mark.parametrize("noise", [0.0, 1e-16])
@pytest.mark.parametrize(
    ("n_1", "second", "angle", "model", "refused"),
    [
        (1.0, 0.2 + 5j, 45.0, "normal", True),
        (1.0, 0.2 + 5j, 45.0, "fresnel", True),
        (1.5, 1.0 + 1e-7j, 60.0, "fresnel", False),
        (1.5, 1.0 + 1e-5j, 60.0, "fresnel", False),
        (1.5, 1.0 + 0.3j, 60.0, "fresnel", True),
    ],
)
def test_absorption_beyond_the_critical_angle_is_judged_alike(
    grid: EnvelopeGrid, n_1, second, angle, model, refused, noise
):
    # Nothing crosses here but the beam's vanishing tail, or the noise that a transform
    # leaves: neither may decide.
    line, first = LineGrid(60e-6, 512), SpatialMedium(n_1)
    clean = _beam(grid, line, first, 0.02, math.radians(angle))
    band = grid.active_mask & (grid.omega > 0)
    floor = (np.abs(line.k_x) < 0.9 * n_1 * K_0)[:, None, None] * band
    peak = np.max(np.abs(clean.spectrum))
    state = clean.with_spectrum(clean.spectrum + noise * peak * floor)
    interface = PlanarInterface(first, SpatialMedium(second), model)
    if refused:
        with pytest.raises(CouplingError, match="second medium absorbs"):
            interface.apply(state)
    else:
        report = interface.apply(state).report
        # All of it is reflected; round-off in sums over the plane.
        assert report.specified_loss == pytest.approx(report.energy_in, rel=1e-12)


@pytest.mark.parametrize("half_width", [60e-6, 61.3e-6])
def test_no_grid_decides_for_a_beam_at_the_critical_angle(
    grid: EnvelopeGrid, half_width
):
    # Of 60 um a column falls on the critical angle at 800 nm; of 61.3 um none does.
    state = _beam(grid, LineGrid(half_width, 512), GLASS, 0.02, math.asin(1 / 1.5))
    result = PlanarInterface(GLASS, SpatialMedium(1.0 + 1e-10j), "fresnel").apply(state)
    assert 0 < result.report.energy_out < result.report.energy_in


@pytest.mark.parametrize("polarisation", [(1.0, 0.0), (0.0, 1.0)])
def test_the_weight_bounds_what_absorption_changes(grid: EnvelopeGrid, polarisation):
    # At the critical angle, where the weight is capped: the exact change of the
    # reflected share, from the complex index, against the energy the rule reports.
    state = _waves(grid, _tilted(1.0), {5: polarisation}, GLASS)
    loss, cosine = 1e-6, math.sqrt(1 - 1 / 1.5**2)
    index = 1 + 1j * loss
    beyond = np.sqrt(1 - 1 / index**2)
    if polarisation[0]:
        ratio = (index * cosine - 1.5 * beyond) / (index * cosine + 1.5 * beyond)
    else:
        ratio = (1.5 * cosine - index * beyond) / (1.5 * cosine + index * beyond)
    change = 1 - abs(ratio) ** 2  # the real index reflects it all
    with pytest.raises(CouplingError, match="averaged over") as caught:
        PlanarInterface(GLASS, SpatialMedium(index), "fresnel").apply(state)
    found = re.search(r"energy, is ([\d.e+-]+),", str(caught.value))
    assert found is not None
    weight = float(found[1])
    # The cap is set to the larger change, p between glass and air; 1 % for its last
    # digits. The s change is under half of it.
    assert 0.4 * weight < change < 1.01 * weight


def test_a_beam_reflected_inside_glass_against_air_is_admitted(broad: EnvelopeGrid):
    # Both media from their models, whose loss is nothing where the light is.
    silica = SpatialMedium(fused_silica())
    state = _beam(broad, LineGrid(60e-6, 512), silica, 0.02, math.radians(60.0))
    air = SpatialMedium("Air", pressure=1.0)
    for model in OBLIQUE:
        report = PlanarInterface(silica, air, model).apply(state).report
        # All of it is reflected; round-off in sums over the plane.
        assert report.specified_loss == pytest.approx(report.energy_in, rel=1e-12)


@pytest.mark.parametrize("propagating", [1e-6, 1e-1, 9.0])
def test_evanescent_light_that_gains_energy_names_its_removal(
    grid: EnvelopeGrid, propagating: float
):
    # 1e-12, 1e-2 and 81 times the evanescent light, by |E|^2, travels along the axis.
    # The default model gives the evanescent light energy in the glass: more than came
    # in, and in the last case less than the axis loses to reflection.
    state = _waves(grid, _tilted(1.2), {0: (propagating,), 5: (1.0,)})
    interface = PlanarInterface(VACUUM, GLASS)
    if propagating < 1:
        with pytest.raises(CouplingError, match="evanescent") as refused:
            interface.apply(state)
        assert 10 < _gain(refused) < math.inf
        message = str(refused.value)
    else:
        with pytest.warns(ObliqueInterfaceWarning, match="evanescent") as caught:
            report = interface.apply(state).report
        assert report.energy_out < report.energy_in
        assert report.diagnostics["oblique_departure"] > 0.01
        message = str(caught[0].message)
    # The oblique models would refuse the plane, so neither names one.
    assert "model=" not in message and "of the incident energy" not in message
    # The remedy leaves the light along the axis, for which the default is exact. One
    # plane wave fills the window, as a beam would not, and the message says what then.
    assert "with edge_tolerance=1.0 if it refuses" in message
    gap = FreeSpace(0.0, VACUUM, band_limit=1.57, edge_tolerance=1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        report = interface.apply(gap.apply(state).state).report
    assert report.energy_out / report.energy_in == pytest.approx(0.96, rel=1e-12)


@pytest.mark.parametrize("radial", [False, True], ids=["line", "radial"])
def test_evanescent_light_alone_is_refused_by_the_default(
    grid: EnvelopeGrid, radial: bool
):
    space, column = _tilted(1.2), 5
    if radial:
        space = RadialGrid(10e-6, 64)
        column = int(np.argmin(np.abs(space.k_r - 1.2 * K_0)))
    interface = PlanarInterface(VACUUM, GLASS)
    state = _waves(grid, space, {column: (1.0,)})
    with pytest.raises(CouplingError, match="evanescent") as caught:
        interface.apply(state)
    message = str(caught.value)
    assert "gives out energy where none came in: light" in message
    assert "inf" not in message
    # No model fits, so the message does not name one.
    assert "model=" not in str(caught.value) and "FreeGrid" not in str(caught.value)
    # The remedy it names: no light is left, and nothing is said.
    gap = FreeSpace(0.0, VACUUM, band_limit=1.57)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        empty = interface.apply(gap.apply(state).state).report
    assert empty.energy_out == 0 and empty.diagnostics["oblique_departure"] == 0


def test_light_evanescent_in_both_media_gives_nothing_out(grid: EnvelopeGrid):
    beyond = _waves(grid, _tilted(1.8), {5: (1.0,)})
    assert PlanarInterface(VACUUM, GLASS).apply(beyond).report.energy_out == 0


@dataclasses.dataclass(frozen=True)
class _Stepped(GlassIndex):
    """A material of index 1.5, and of another beyond 820 nm."""

    beyond: complex = 1.5

    def _index_and_derivative(self, omega):
        long = omega <= 2 * math.pi * C / 820e-9
        return np.where(long, self.beyond, 1.5 + 0j), np.zeros(omega.shape) + 0j


@pytest.mark.parametrize("model", ["normal", *OBLIQUE])
@pytest.mark.parametrize("beyond", [-1.5 + 0j, 0.2j])
def test_a_lit_bin_needs_a_positive_index(grid: EnvelopeGrid, model, beyond):
    material = _Stepped(
        name="test",
        source="two constants",
        wavelength_range=(0.0, math.inf),
        citation="a step at 820 nm",
        beyond=beyond,
    )
    space = LineGrid(1e-3, 8)
    interface = PlanarInterface(VACUUM, SpatialMedium(material), model)
    dark = _waves(grid, space, {0: (1.0,)})
    plain = PlanarInterface(VACUUM, GLASS, model).apply(dark)
    assert np.array_equal(interface.apply(dark).state.spectrum, plain.state.spectrum)
    band = np.flatnonzero(grid.active_mask & (grid.omega > 0))
    red = int(band[np.argmin(grid.omega[band])])
    with pytest.raises(CouplingError, match="second medium must have a positive real"):
        interface.apply(_waves(grid, space, {0: (1.0,)}, bin_=red))


def test_an_empty_plane_crosses_empty(grid: EnvelopeGrid):
    space = LineGrid(1e-3, 8)
    tinted = SpatialMedium(1.5 + 0.1j)
    for model in ("normal", *OBLIQUE):
        result = PlanarInterface(VACUUM, tinted, model).apply(
            _waves(grid, space, {0: (0.0,)})
        )
        assert result.report.energy_out == 0 and result.report.specified_loss == 0
        assert not np.any(result.state.spectrum)


def test_the_reflectionless_interface_keeps_the_flux(grid: EnvelopeGrid):
    space = FreeGrid(4e-6, 12, 5e-6, 10)
    rng = np.random.default_rng(62)
    band = grid.active_mask & (grid.omega > 0)
    shape = (space.n_columns, 2, grid.n_omega)
    spectrum = (rng.normal(size=shape) + 1j * rng.normal(size=shape)) * band
    square = np.asarray(space.kperp_sq)[:, None, None]
    # Below grazing in vacuum in every bin.
    spectrum *= square < (0.9 * np.min(grid.omega[band]) / C) ** 2
    state = SpatialState(grid, space, spectrum, VACUUM)
    inside = PlanarInterface(VACUUM, GLASS, "reflectionless").apply(state)
    report = inside.report
    # Sums of some hundred products a bin.
    np.testing.assert_allclose(report.spectrum_out, report.spectrum_in, rtol=1e-12)
    assert report.specified_loss == 0
    back = PlanarInterface(GLASS, VACUUM, "reflectionless").apply(inside.state)
    # Two maps of some ten products each, on values of order one.
    np.testing.assert_allclose(back.state.spectrum, spectrum, rtol=0, atol=1e-12)


def test_light_near_grazing_is_refused_without_reflection(grid: EnvelopeGrid):
    space = _tilted(math.sin(math.radians(85.0)))
    interface = PlanarInterface(GLASS, VACUUM, "reflectionless")

    def energy(field: dict[int, Sequence[complex]]) -> float:
        report = PlanarInterface(GLASS, VACUUM, "fresnel")
        return report.apply(_waves(grid, space, field, GLASS)).report.energy_in

    ratio = energy({5: (1.0,)}) / energy({0: (1.0,)})

    def beam(share: float) -> SpatialState:
        """Return a wave on the axis with `share` of the energy 5 degrees off."""
        steep = math.sqrt(share / (1 - share) / ratio)
        return _waves(grid, space, {0: (1.0,), 5: (steep,)}, GLASS)

    admitted = interface.apply(beam(0.99e-4)).report
    # The share as set, through a square root and a few sums.
    assert admitted.diagnostics["grazing_share"] == pytest.approx(0.99e-4, rel=1e-12)
    with pytest.raises(CouplingError, match=r'of the transmitted light.*"fresnel"'):
        interface.apply(beam(1.01e-4))
    # A totally reflected beam transmits a trace, all of it near grazing.
    line = LineGrid(60e-6, 512)
    beam_60 = _beam(grid, line, GLASS, 0.02, math.radians(60.0))
    report = interface.apply(beam_60).report
    # The first bound is the model's own; the second only says that the trace grazes.
    assert report.energy_out < 1e-12 * report.energy_in
    assert report.diagnostics["grazing_share"] > 0.9
    # Fresnel's model reflects that light, and only reports what is left of it.
    report = PlanarInterface(GLASS, VACUUM, "fresnel").apply(beam(1.01e-4)).report
    assert 0 < report.diagnostics["grazing_share"] < 1.01e-4


def test_a_beam_near_the_critical_angle_reports_its_grazing_share(grid: EnvelopeGrid):
    # V18, with a beam whose edge passes the critical angle, 41.8 degrees.
    line = LineGrid(100e-6, 1024)
    plain = PlanarInterface(GLASS, VACUUM, "reflectionless")
    band = grid.active_mask & (grid.omega > 0)
    shares = []
    for degrees in (38.8, 39.4):
        state = _beam(grid, line, GLASS, 0.02, math.radians(degrees))
        # By hand: the p waves' flux in the glass, |E_x|^2 n / cos(theta), which this
        # model keeps, over the waves that cross. An envelope grid's bins weigh alike.
        square = (np.asarray(line.k_x)[:, None] * C / grid.omega[band]) ** 2
        energy = np.abs(state.spectrum[:, 0, band]) ** 2 / np.sqrt(
            np.maximum(1.5**2 - square, 1e-30)
        )
        crosses, grazes = square < 1, (square < 1) & (square > 1 - 0.1**2)
        share = np.sum(energy[grazes]) / np.sum(energy[crosses])
        shares.append(share)
        if share > 1e-4:
            with pytest.raises(CouplingError, match=re.escape(f"{share:.3e}")):
                plain.apply(state)
            continue
        report = plain.apply(state).report
        assert report.diagnostics["grazing_share"] == pytest.approx(share, rel=1e-10)
        _closed(report)
    assert 1e-6 < shares[0] < 1e-4 < shares[1]


def test_a_large_plane_is_mapped_in_tiles(monkeypatch, grid: EnvelopeGrid):
    space = FreeGrid(6e-6, 12, 6e-6, 10)
    state = _beam(grid, space, GLASS, 0.1)
    interface = PlanarInterface(GLASS, VACUUM, "fresnel")
    whole = interface.apply(state)
    monkeypatch.setattr("solprop.coupling.interface._TILE_SAMPLES", 200)
    tiled = interface.apply(state)
    # The same products, perhaps in another SIMD lane, and the sums regrouped.
    peak = float(np.max(np.abs(whole.state.spectrum)))
    np.testing.assert_allclose(
        tiled.state.spectrum, whole.state.spectrum, rtol=0, atol=1e-14 * peak
    )
    assert tiled.report.specified_loss == pytest.approx(
        whole.report.specified_loss, rel=1e-12
    )


def test_an_unknown_model_is_refused():
    # Called past the test session's annotation checks, as production calls it.
    interface = object.__new__(PlanarInterface)
    with pytest.raises(CouplingError, match=r"model must be one of .*'brewster'"):
        unchecked(PlanarInterface.__init__)(interface, VACUUM, GLASS, model="brewster")


def test_threads_change_nothing(monkeypatch, grid: EnvelopeGrid):
    space = FreeGrid(6e-6, 12, 6e-6, 10)
    state = _beam(grid, space, GLASS, 0.1)
    interface = PlanarInterface(GLASS, VACUUM, "fresnel")
    monkeypatch.setattr("solprop.coupling.interface._TILE_SAMPLES", 200)
    alone = interface.apply(state)
    pools = []

    class Pool(ThreadPoolExecutor):
        """A pool that notes its size."""

        def __init__(self, workers):
            pools.append(workers)
            super().__init__(workers)

    monkeypatch.setattr("solprop._process.PARALLEL_BYTES", 1)
    monkeypatch.setattr("solprop._process.BLOCK_BYTES", 2**17)
    monkeypatch.setattr("solprop._process.ThreadPoolExecutor", Pool)
    monkeypatch.setattr(
        "solprop._process.thread_budget", lambda: SimpleNamespace(threads=3)
    )
    threaded = interface.apply(state)
    assert 3 in pools
    # The same tiles, summed in the same order: a structural contract.
    assert np.array_equal(threaded.state.spectrum, alone.state.spectrum)
    assert threaded.report.specified_loss == alone.report.specified_loss
