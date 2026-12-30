# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Elements act about the path axis, and transport warns of a beam off it.

SEP 62 sections 4.8 and 5.5. A lens, an aperture, a mask and a tilt act at the window
position ``centre - held``, so where a plane keeps its beam's displacement changes
nothing behind them. The transverse wave number is read from the stored spectrum, whose
axis is ``k = -q``: a beam steered towards +x has a negative stored mean.
"""

import dataclasses
import math
import re
import warnings
from typing import Any

import numpy as np
import pytest
from tests.coupling.off_axis_cases import (
    AIR,
    FINE,
    FINE_LINE,
    LINE,
    ROUND,
    SHIFT,
    SPACE,
    WAVELENGTH,
    beam_plane,
    both_storages,
    relative,
)

from solprop.coupling import (
    Alignment,
    Aperture,
    Attenuator,
    FieldPlane,
    FreeSpace,
    Mirror,
    PolarisationTransform,
    Recentre,
    SpectralTransfer,
    ThinLens,
    TransmissionMask,
    transport,
)
from solprop.coupling.elements import ElementResult, SpatialState
from solprop.coupling.off_axis import OFFSET_THRESHOLD, OffAxisLedger
from solprop.exceptions import CouplingError, OffAxisWarning, SlitWidthWarning
from solprop.fourier import spectrum_to_internal
from solprop.grid import FreeGrid, LineGrid
from solprop.optics import TaylorPhase

K0 = 2 * math.pi / WAVELENGTH
"""The carrier's wave number in vacuum, rad/m."""
QUIET: dict[str, Any] = {"model_error": 0.5, "warn_offset": False}


def _mean_k(plane: FieldPlane) -> np.ndarray:
    """Return the mean stored (k_x, k_y) of a plane, rad/m, weighted by |E|^2."""
    space = plane.basis.space
    assert isinstance(space, FreeGrid)
    internal = spectrum_to_internal(plane.samples, kind=plane.grid.kind)
    weight = np.sum(np.abs(internal) ** 2, axis=(1, 2))
    axes = np.stack([np.tile(space.k_x, space.n_y), np.repeat(space.k_y, space.n_x)])
    return axes @ weight / np.sum(weight)


def _mask(x, y, omega):
    """A smooth mask without symmetry about its own origin."""
    shape = np.exp(-((x - 50e-6) ** 2 + (y + 30e-6) ** 2) / (300e-6) ** 2)
    return shape[:, None] * np.ones(omega.size)


# --------------------------------------------------------------------- the storage

ELEMENTS = {
    "lens": ThinLens(0.1, **QUIET),
    "lens, x": ThinLens(0.1, axis="x", **QUIET),
    "lens, y": ThinLens(0.1, axis="y", **QUIET),
    "lens off the axis": ThinLens(0.1, 0.5, centre=(9e-5, -4e-5)),
    "chromatic lens": ThinLens(lambda omega: 0.3 * (omega / 2.35e15) ** 2, **QUIET),
    "mask": TransmissionMask(_mask, **QUIET),
    "mask off the axis": TransmissionMask(_mask, 0.5, centre=(9e-5, -4e-5)),
    "tilt": Alignment(tilt=(1e-3, -5e-4), model_error=0.5),
    "tilt and displacement": Alignment((3e-5, 2e-5), (1e-3, 0.0), model_error=0.5),
    "attenuator": Attenuator(0.4),
    "gap": FreeSpace(0.01, AIR),
    "mirror": Mirror(1.0, -1.0, (0, 0, 1), (1, 0, 0), (0, 1, 0)),
    "retarder": PolarisationTransform(np.array([[0.6, 0.8j], [0.8j, 0.6]])),
    "transfer": SpectralTransfer(TaylorPhase((0.0, 0.0, 200e-30), WAVELENGTH)),
}
LINE_ELEMENTS = {
    name: element
    for name, element in ELEMENTS.items()
    if name in ("lens", "lens, x", "attenuator", "gap", "mirror", "retarder")
} | {
    "lens off the axis": ThinLens(0.1, 0.5, centre=(9e-5, 0.0)),
    "tilt": Alignment(tilt=(1e-3, 0.0), model_error=0.5),
}
# Edges as smooth as the grid resolves: a super-Gaussian of order 4, and a raised
# cosine over 0.4 mm where the shape takes no super-Gaussian.
SOFT = {"model_error": 0.9, "edge": 4, "kind": "supergauss"}
RAISED = {"model_error": 0.9, "edge": 400e-6, "kind": "rcos", "warn_offset": False}
APERTURES = {
    "circle": Aperture(150e-6, centre=(SHIFT, 0.0), **SOFT),
    "slit": Aperture(0.0, shape="slit", extent=3e-4, centre=(SHIFT, 0.0), **SOFT),
    "ellipse": Aperture(
        0.0, shape="ellipse", extent=(3e-4, 4e-4), centre=(SHIFT, 0.0), **SOFT
    ),
    "x half-plane": Aperture(0.0, shape="half_plane_x_ge", **RAISED),
    "y half-plane": Aperture(0.0, shape="half_plane_y_lt", **RAISED),
}


def _behind(space, shift, element) -> float:
    """Return how far the two storages of a shift are apart behind an element."""
    first, second = (
        transport(plane, [element, Recentre()])[0]
        for plane in both_storages(space, shift, jones=(1.0, 0.5j))
    )
    return relative(first.samples, second.samples)


@pytest.mark.parametrize(
    "shift",
    [(SHIFT, 0.0), (0.0, SHIFT), (-0.7 * SHIFT, 0.5 * SHIFT)],
    ids=["x", "y", "both"],
)
@pytest.mark.parametrize("name", ELEMENTS)
def test_storage_changes_nothing(name, shift):
    # The grid resolves the field behind each screen, so the two storages sample one
    # band-limited field at different points: rounding.
    assert _behind(FINE, shift, ELEMENTS[name]) < 1e-12


@pytest.mark.parametrize("name", LINE_ELEMENTS)
def test_storage_changes_nothing_on_a_line(name):
    # As above.
    assert _behind(FINE_LINE, (SHIFT, 0.0), LINE_ELEMENTS[name]) < 1e-12


@pytest.mark.parametrize("name", APERTURES)
def test_an_aperture_agrees_to_its_edge_sampling(name):
    # The two storages sample the edge at different points, and a soft edge is resolved
    # to this: 3e-7 to 6e-7 measured.
    assert _behind(SPACE, (SHIFT, 0.0), APERTURES[name]) < 1e-6


def test_a_soft_slit_is_judged_where_it_lies_in_the_window():
    # 50.5 um with a sharp edge, on nodes 8.3 um apart: centred on a node it keeps 7 of
    # them, 15 % too much light, and off one 6, within 1 %. The held shift counts as a
    # stated centre does.
    space = LineGrid(400e-6, 96)

    def warned(held: float, centre: tuple[float, float] | None) -> bool:
        plane = beam_plane(space, held=(held, 0.0))
        slit = Aperture(
            0.0,
            shape="slit",
            extent=50.5e-6,
            edge=0.1e-6,
            kind="tanh",
            centre=centre,
            **QUIET,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            transport(plane, [slit])
        return any(one.category is SlitWidthWarning for one in caught)

    step = 800e-6 / 96
    at = [warned(0.0, (share * step, 0.0)) for share in (0.0, 0.25, 0.5)]
    assert at == [True, False, False]
    assert at == [warned(-share * step, None) for share in (0.0, 0.25, 0.5)]


def test_a_lens_steers_a_beam_by_its_distance():
    # The phase -k (r - c)^2 / 2f steers a beam at a from the lens's centre by -a/f.
    centre, focal = (150e-6, -40e-6), 0.2
    per_metre = K0 / focal
    lens = ThinLens(focal, 0.5, centre=centre)
    for plane in (beam_plane(), beam_plane(held=centre)):
        distance = np.array(plane.geometry.held) - centre
        out, _ = transport(plane, [lens])
        # Rounding of phases of some radians; the carrier is the mean frequency of a
        # symmetric pulse to that of its spectrum's sampling.
        np.testing.assert_allclose(
            _mean_k(out), per_metre * distance, rtol=0, atol=1e-10 * K0
        )
    # A cylindrical lens steers along its own axis alone, and a line's along x.
    along_x = ThinLens(focal, axis="x", **QUIET)
    along_y = ThinLens(focal, axis="y", **QUIET)
    for cylinder, kept in ((along_x, (1, 0)), (along_y, (0, 1))):
        out, _ = transport(beam_plane(held=centre), [cylinder])
        np.testing.assert_allclose(
            _mean_k(out), per_metre * np.array(centre) * kept, rtol=0, atol=1e-10 * K0
        )
    out, _ = transport(beam_plane(LINE), [ThinLens(focal, 0.5, centre=(1e-4, 0.0))])
    np.testing.assert_allclose(_mean_k(out)[0], -per_metre * 1e-4, atol=1e-10 * K0)


def test_a_tilt_pivots_on_the_path_axis():
    # A beam held at h gains the phase k h sin(theta), here on the stored conjugate.
    angle, held = 1e-3, (SHIFT, 0.0)
    tilt = Alignment(tilt=(angle, 0.0), model_error=0.5)
    on_axis, _ = transport(beam_plane(), [tilt])
    off_axis, _ = transport(beam_plane(held=held), [tilt])
    omega = on_axis.grid.omega
    pivot = np.exp(1j * omega / 299792458.0 * SHIFT * math.sin(angle))
    # Rounding.
    assert relative(off_axis.samples, on_axis.samples * pivot) < 1e-13


# --------------------------------------------------------------------- refusals


def test_centres_a_grid_cannot_hold_are_refused():
    off = (1e-5, 0.0)
    for name, build in {
        "lens": lambda **more: ThinLens(0.1, 0.5, **more),
        "aperture": lambda **more: Aperture(1e-4, 0.5, **more),
        "mask": lambda **more: TransmissionMask(np.ones(ROUND.n_r), 0.5, **more),
    }.items():
        with pytest.raises(CouplingError, match=f"off-axis {name} breaks cylindrical"):
            transport(beam_plane(ROUND), [build(centre=off)])
        with pytest.raises(
            CouplingError, match=f"holds a shift.*the {name} .*FreeGrid"
        ):
            transport(beam_plane(ROUND, held=off), [build()])
        with pytest.raises(CouplingError, match=f"{name}'s centre must be finite"):
            transport(beam_plane(), [build(centre=(math.nan, 0.0))])
        transport(beam_plane(ROUND), [build(centre=(0.0, 0.0))])
    with pytest.raises(CouplingError, match="uniform in y, so the lens's centre"):
        transport(beam_plane(LINE), [ThinLens(0.1, 0.5, centre=(0.0, 1e-5))])


def test_a_line_ignores_a_shift_held_in_y():
    lens = ThinLens(0.1, 0.5)
    outputs = [
        transport(beam_plane(LINE, held=held), [lens])[0].samples
        for held in ((0.0, 0.0), (0.0, 3e-4))
    ]
    np.testing.assert_array_equal(outputs[0], outputs[1])


def test_mask_samples_need_the_window_on_the_axis():
    samples = np.ones(SPACE.n_columns)
    with pytest.raises(CouplingError, match=r"samples are the window's own.*Recentre"):
        transport(beam_plane(held=(SHIFT, 0.0)), [TransmissionMask(samples, 0.5)])
    with pytest.raises(CouplingError, match="samples are the window's own"):
        transport(beam_plane(), [TransmissionMask(samples, 0.5, centre=(1e-5, 0.0))])
    # Both remedies the message names.
    held = beam_plane(held=(SHIFT, 0.0))
    transport(held, [Recentre(), TransmissionMask(samples, 0.5)])
    transport(held, [TransmissionMask(_mask, 0.5, centre=(SHIFT, 0.0))])


def test_a_slit_off_the_window_says_so():
    slit = Aperture(0.0, 0.5, shape="slit", extent=2e-4, warn_offset=False)
    with pytest.raises(CouplingError, match="outside the window, and passes nothing"):
        transport(beam_plane(LINE, held=(2e-3, 0.0)), [slit])


# --------------------------------------------------------------------- the warning


@dataclasses.dataclass(frozen=True)
class _Plate:
    """An element that displaces the beam as a side effect, and reports it."""

    shift: tuple[float, float]
    hold: bool = True
    reported: tuple[float, float] | None = None

    def apply(self, state: SpatialState) -> ElementResult:
        move = (0.0, 0.0) if self.hold else self.shift
        moved = Alignment(displacement=move).apply(state)
        added = self.shift if self.hold else (0.0, 0.0)
        held = (state.held[0] + added[0], state.held[1] + added[1])
        x, y = self.shift if self.reported is None else self.reported
        report = dataclasses.replace(
            moved.report,
            element="Plate",
            diagnostics={"side_shift_x": x, "side_shift_y": y},
        )
        after = moved.state.with_spectrum(moved.state.spectrum, held=held)
        return ElementResult(after, report)


PLATE = _Plate((SHIFT, 0.0))
LENS = ThinLens(0.1, model_error=0.5)
FOLD = Mirror(1.0, -1.0, (0, 0, 1), (1, 0, 0), (0, 1, 0))
SHIFTED = beam_plane(held=(150e-6, 0.0))


def _warnings(plane, elements) -> list[str]:
    """Return the texts of a transport's warnings, all of them off-axis ones."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        transport(plane, elements)
    assert all(one.category is OffAxisWarning for one in caught)
    return [str(one.message) for one in caught]


@pytest.mark.parametrize("hold", [True, False], ids=["held", "in the window"])
def test_a_plate_before_a_lens_is_named(hold):
    (message,) = _warnings(beam_plane(), [_Plate((SHIFT, 0.0), hold), LENS])
    # 100 um / sqrt(2) = 70.71 um; 185.76 / 70.71 = 2.63; 185.76 um / 0.1 m.
    assert message == (
        "ThinLens(f=0.1 m) (element 1) is centred on the optical axis, but Plate "
        "(element 0) displaced the beam by +185.8 µm in x (2.63 of its rms radius, "
        "70.71 µm); the lens will steer it by -1.858 mrad in x. To centre the beam, "
        "add Recentre() before the lens or use LinearPlate(..., "
        'displacement="recentre"); to keep the offset, give the lens '
        "centre=(0.0001858, 0) m; if the offset is "
        "intended, pass warn_offset=False."
    )


def test_an_offset_from_the_plane_warns():
    sources = {
        "from the plane's field (for example walk-off in a preceding crystal run)": (
            beam_plane(at=(150e-6, 0.0))
        ),
        "from the shift that the plane holds (geometry.held)": SHIFTED,
        "from the plane's field and the shift that it holds (geometry.held)": (
            beam_plane(at=(90e-6, 0.0), held=(60e-6, 0.0))
        ),
        "from the plane's field;": beam_plane(at=(149e-6, 0.0), held=(1e-6, 0.0)),
    }
    for source, plane in sources.items():
        (message,) = _warnings(plane, [LENS])
        assert source in message
        assert "the beam's centroid is +150 µm in x off it (2.12 of its" in message
        assert "LinearPlate" not in message
        assert "the lens will steer it by -1.5 mrad in x" in message
    # A tenth of the rms radius is 7.07 um.
    assert _warnings(beam_plane(held=(7.0e-6, 0.0)), [LENS]) == []
    assert len(_warnings(beam_plane(held=(7.2e-6, 0.0)), [LENS])) == 1
    assert OFFSET_THRESHOLD == 0.1


BUILDERS = {
    "lens": lambda **more: ThinLens(0.1, 0.5, **more),
    "x lens": lambda **more: ThinLens(0.1, 0.5, axis="x", **more),
    "slit": lambda **more: Aperture(0.0, 0.9, shape="slit", extent=3e-4, **more),
    "half-plane": lambda **more: Aperture(0.0, 0.9, shape="half_plane_x_ge", **more),
    "circle": lambda **more: Aperture(3e-4, 0.9, **more),
    "mask": lambda **more: TransmissionMask(_mask, 0.5, **more),
}


@pytest.mark.parametrize(
    ("space", "name"),
    [(SPACE, name) for name in BUILDERS]
    + [(LINE, name) for name in list(BUILDERS)[:4]],
    ids=[*BUILDERS, *(f"{name} on a line" for name in list(BUILDERS)[:4])],
)
def test_each_remedy_of_the_warning_works(space, name):
    build = BUILDERS[name]
    element = build()
    # Off the axis in y too: a slit's centre and a line's have no y.
    plane = beam_plane(space, held=(100e-6, 0.0 if space is LINE else 80e-6))
    (message,) = _warnings(plane, [element])
    assert "add Recentre() before the" in message
    assert _warnings(plane, [Recentre(), element]) == []
    assert "pass warn_offset=False" in message
    assert _warnings(plane, [build(warn_offset=False)]) == []
    found = re.search(r"centre=\((\S+), (\S+)\) m", message)
    assert found is not None
    centre = (float(found[1]), float(found[2]))
    assert _warnings(plane, [build(centre=centre)]) == []
    if isinstance(element, ThinLens):
        out, _ = transport(plane, [build(centre=centre)])
        # The printed centre has four digits of 100 um: 0.05 um over 0.1 m.
        kept = [element.axis != "y", element.axis != "x"]
        assert np.all(np.abs(_mean_k(out) * kept) < K0 * 0.05e-6 / 0.1)


def test_a_sampled_mask_is_not_told_to_move_its_samples():
    # Its centre= is refused, so the message does not offer one for the samples.
    mask = TransmissionMask(np.ones(SPACE.n_columns), 0.5)
    (message,) = _warnings(beam_plane(at=(150e-6, 0.0)), [mask])
    assert "the mask acts about the path axis, not about the beam" in message
    assert "give the mask as a function with centre=(0.00015, 0) m" in message


@pytest.mark.parametrize(
    "elements",
    [
        pytest.param([Alignment(displacement=(SHIFT, 0.0)), LENS], id="deliberate"),
        pytest.param(
            [Alignment(displacement=(SHIFT, 0.0)), FOLD, LENS], id="deliberate, folded"
        ),
        pytest.param([PLATE, Recentre(), LENS], id="recentred"),
        pytest.param([PLATE, ThinLens(0.1, 0.5, centre=(0.0, 0.0))], id="stated"),
        pytest.param([PLATE, ThinLens(0.1, **QUIET)], id="silenced"),
        pytest.param([PLATE, _Plate((-SHIFT, 0.0)), LENS], id="cancelled"),
        pytest.param([PLATE, ThinLens(0.1, 0.5, axis="y")], id="across a lens"),
        pytest.param([PLATE, Attenuator(0.5)], id="no position"),
        pytest.param([_Plate((3.4e-6, 0.0)), LENS], id="small"),
        pytest.param(
            [PLATE, Aperture(0.0, 0.9, shape="half_plane_y_ge")], id="across an edge"
        ),
    ],
)
def test_no_warning(elements):
    assert _warnings(beam_plane(), elements) == []


def test_a_move_along_a_line_s_uniform_axis_is_none():
    # A beam uniform in y is where it was, so the lens meets it at its place in x.
    moved = Alignment(displacement=(2e-4, 5e-4))
    assert _warnings(beam_plane(LINE), [moved, LENS]) == []


def test_an_empty_plane_has_no_centroid():
    plane = beam_plane(held=(SHIFT, 0.0))
    dark = dataclasses.replace(plane, samples=np.zeros_like(plane.samples))
    assert _warnings(dark, [LENS]) == []


def test_light_on_a_single_node_warns():
    # Its rms radius is zero, or the rounding of it.
    plane = beam_plane()
    nodes = np.zeros((SPACE.n_y, SPACE.n_x))
    nodes[15, 40] = 1.0  # at (200, -37.5) um
    samples = np.conj(np.fft.fft2(nodes)).reshape(-1, 1, 1) * plane.samples[:1]
    aperture = Aperture(5e-4, 0.9)
    assert len(_warnings(dataclasses.replace(plane, samples=samples), [aperture])) == 1


def test_each_element_warns_once():
    other = ThinLens(0.1, model_error=0.5)
    gap = FreeSpace(1e-3, AIR)
    assert len(_warnings(beam_plane(), [PLATE, LENS, gap, LENS])) == 1
    messages = _warnings(beam_plane(), [PLATE, LENS, gap, other])
    assert len(messages) == 2
    assert "(element 3) is centred" in messages[1]
    # A second call starts empty: the same beam, now without a cause.
    held, _ = transport(beam_plane(), [PLATE])
    (message,) = _warnings(held, [LENS])
    assert "Plate (element" not in message
    assert "that the plane holds" in message


def test_an_aperture_and_a_mask_give_their_own_consequence():
    first, second = _warnings(
        beam_plane(), [PLATE, Aperture(3e-4, 0.9), TransmissionMask(_mask, 0.5)]
    )
    assert first.startswith("Aperture(radius=0.0003 m, hard, amplitude) (element 1)")
    assert "the aperture will clip it off-centre" in first
    assert second.startswith("TransmissionMask (element 2)")
    assert "the mask acts about the path axis" in second


def test_a_lens_without_one_focal_length_gives_no_angle():
    chromatic = ThinLens(lambda omega: 0.1 + 0 * omega, model_error=0.5)
    (message,) = _warnings(SHIFTED, [chromatic])
    assert "will steer it by minus the offset over f at each frequency" in message
    with (
        pytest.warns(OffAxisWarning, match="at each frequency"),
        pytest.raises(CouplingError, match="nonzero focal length"),
    ):
        transport(SHIFTED, [ThinLens(0.0, model_error=0.5)])


def test_two_plates_are_both_named_with_their_sum():
    second = _Plate((20e-6, 60e-6))
    (message,) = _warnings(beam_plane(), [PLATE, second, LENS])
    assert "Plate (element 0) and Plate (element 1) displaced the beam by" in message
    assert "+205.8 µm in x and +60 µm in y (" in message
    assert "centre=(0.0002058, 6e-05) m" in message


def test_a_mirror_images_the_ledger():
    along_y = Mirror(1.0, -1.0, (0, 0, 1), (0, 1, 0), (1, 0, 0))
    plate = _Plate((SHIFT, 60e-6))
    (about_y,) = _warnings(beam_plane(), [plate, FOLD, LENS])
    assert "displaced the beam by -185.8 µm in x and +60 µm in y" in about_y
    (about_x,) = _warnings(beam_plane(), [plate, along_y, LENS])
    assert "displaced the beam by +185.8 µm in x and -60 µm in y" in about_x
    turned = "The figures are along the plane's own x and y, which a mirror has turned."
    for message in (about_x, about_y):
        assert "its centroid is now" not in message
        assert message.endswith(turned)
    # A second fold, back to the first direction, turns the axes back.
    unfold = Mirror(1.0, -1.0, (1, 0, 0), (0, 0, 1), (0, 1, 0))
    (twice,) = _warnings(beam_plane(), [plate, FOLD, unfold, LENS])
    assert turned not in twice
    # The offset the plane came with is imaged too: still the plane's.
    (came,) = _warnings(SHIFTED, [FOLD, LENS])
    assert "-150 µm in x off it" in came
    assert "from the shift that the plane holds" in came


def test_a_beam_elsewhere_than_its_plate_put_it_is_said_to_be():
    # The plate moved it by 186 um, a deliberate move by -300 um more: recentring the
    # plate would not put it on the axis, so that is not offered.
    back = Alignment(displacement=(-300e-6, 0.0))
    (message,) = _warnings(beam_plane(), [PLATE, back, LENS])
    assert "displaced the beam by +185.8 µm in x" in message
    assert "its centroid is now -114.2 µm in x off the axis" in message
    assert "steer it by +1.142 mrad in x" in message
    assert "LinearPlate" not in message
    assert "centre=(-0.0001142, 0) m" in message


def test_a_beam_steered_in_the_call_is_not_blamed_on_the_plane():
    # 5 mrad over 30 mm is 150 um; the plane arrived on the axis.
    steered = [Alignment(tilt=(5e-3, 0.0), model_error=0.5), FreeSpace(0.03, AIR)]
    (message,) = _warnings(beam_plane(), [*steered, LENS])
    assert "+150 µm in x off it" in message
    assert "where the elements before it have sent it" in message
    assert "from the plane's field" not in message
    # Nor where the plane arrived off it and was put on it before.
    back = Alignment(displacement=(-150e-6, 0.0))
    held_line = beam_plane(LINE, held=(150e-6, 0.0))
    for plane, first in (
        (SHIFTED, Recentre()),
        (SHIFTED, back),
        (held_line, back),
    ):
        (message,) = _warnings(plane, [first, *steered, LENS])
        assert "+150 µm in x off it" in message
        assert "where the elements before it have sent it" in message
        assert "plane's field" not in message


@pytest.mark.parametrize("fold", [[], [FOLD]], ids=["straight", "folded"])
@pytest.mark.parametrize(
    ("space", "arrived", "moves", "offset"),
    [
        # A small offset that the call makes a large one: 5 mrad over 30 mm.
        pytest.param(
            LINE,
            8e-6,
            [Alignment(tilt=(5e-3, 0.0), model_error=0.5), FreeSpace(0.03, AIR)],
            158,
            id="steered",
        ),
        pytest.param(SPACE, 150e-6, [Alignment((100e-6, 0.0))], 250, id="moved on"),
        pytest.param(
            SPACE, 150e-6, [Alignment((-300e-6, 0.0))], -150, id="moved across"
        ),
    ],
)
def test_both_causes_of_an_offset_are_named(space, arrived, moves, offset, fold):
    sign = -1 if fold else 1
    plane = beam_plane(space, held=(arrived, 0.0))
    (message,) = _warnings(plane, [*moves, *fold, LENS])
    assert f"centroid is {sign * offset:+d} µm in x off it" in message
    assert (
        "of which the shift that the plane holds (geometry.held) brought "
        f"{sign * arrived * 1e6:+.4g} µm in x and the elements before this one the rest"
    ) in message


@pytest.mark.parametrize(
    ("arrived", "steered", "said"),
    [
        (0.5e-6, 5.4e-6, "where the elements before it have sent it"),
        (4e-6, 5e-6, "(geometry.held) brought +4 µm in x and the elements before"),
        (5.4e-6, 0.5e-6, "from the shift that the plane holds"),
    ],
)
def test_the_cause_is_right_just_above_the_threshold(arrived, steered, said):
    # A gap of 20 mm spreads the sheet to an rms width of 56.1 um, so the warning begins
    # at 5.61 um, more than the larger of the two parts alone.
    gap = 0.02
    tilt = Alignment(tilt=(steered / gap, 0.0), model_error=0.5)
    plane = beam_plane(LINE, held=(arrived, 0.0))
    (message,) = _warnings(plane, [tilt, FreeSpace(gap, AIR), LENS])
    assert f"{1e6 * (arrived + steered):+.4g} µm in x off it" in message
    assert "56.1" in message
    assert said in message


def test_a_plane_on_the_axis_brought_none_of_an_offset():
    # Moved 100 um on purpose, then steered by 150 um.
    ahead = Alignment(displacement=(100e-6, 0.0))
    steered = [Alignment(tilt=(5e-3, 0.0), model_error=0.5), FreeSpace(0.03, AIR)]
    (message,) = _warnings(beam_plane(), [ahead, *steered, LENS])
    assert "+250 µm in x off it" in message
    assert "where the elements before it have sent it" in message


def test_a_displacement_that_is_not_a_number_leaves_the_warning_on():
    # A plate that cannot say how far it moved the beam: the measured offset does.
    unknown = _Plate((SHIFT, 0.0), reported=(math.nan, 0.0))
    (message,) = _warnings(beam_plane(), [unknown, LENS])
    assert "+185.8 µm in x off it" in message
    (message,) = _warnings(beam_plane(), [unknown, _Plate((20e-6, 0.0)), LENS])
    assert "Plate (element 1) displaced the beam by +20 µm in x" in message


def test_a_ledger_starts_empty():
    state = Attenuator(1.0).apply(
        SpatialState(SHIFTED.grid, SPACE, np.zeros_like(SHIFTED.samples), AIR)
    )
    ledger = OffAxisLedger()
    ledger.check(LENS, state.state, 0)
    ledger.after(LENS, state.report, 0)
