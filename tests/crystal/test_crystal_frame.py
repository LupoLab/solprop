# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The moving frame of a crystal run (SEP 8 sections 4.8 and 6.3 part 3).

A frame is either a named branch at a wavelength, whose group delay per length is the
centred difference of its axial root at ``q = 0``, or a group delay given directly.
The branch frames are checked against closed forms that do not pass through the
solver: ``n / c`` for a dispersionless index (the uniaxial extraordinary index from
its ellipse, a biaxial pair from the transverse block of the inverse permittivity), and
``(n + omega dn/domega) / c`` for a one-pole Sellmeier index.

Tolerances. The centred difference of relative step ``h = 1e-5`` divides the
difference of two roots ``2 h k`` apart, so a root's rounding of a few ``eps k``
becomes ``eps / h``, about 2e-11, relative; a factor 50 covers the solver's own
rounding (its Ritz values carry a few tens of roundings of ``eps ||K||``): 1e-9
relative. The dispersive case adds the truncation ``h^2 omega^2 |k'''| / (6 |k'|)``,
evaluated from the closed form and asserted below 1e-9, for 1e-8 in all.

No test has the labelled branch at a different root index at the two frequencies of
the centred difference. That needs the two roots to cross within ``omega_f (1 +- h)``,
a degeneracy at ``q = 0`` that the frame excludes (``frame_group_delay``'s docstring)
and the degeneracy check refuses for a run; the difference is meaningless there.
"""

import dataclasses
import math
import re

import numpy as np
import pytest

from builders import biaxial_medium, one_pole_index, uniaxial_medium
from runtime_types import unchecked
from solprop.constants import C
from solprop.crystal import (
    CrystalFrame,
    CrystalMedium,
    CrystalOrientation,
    frame_group_delay,
)
from solprop.exceptions import CrystalError, PlaneNormalRequiredError

_WAVELENGTH = 800e-9
"""The frame wavelength, inside every test model's range, m."""
_OMEGA = 2.0 * np.pi * C / _WAVELENGTH

# A test value: SEP 8 Appendix E sets no separation margin. At q = 0 every root here
# is about 3 omega / c from its backward pair.
_SEPARATION_MARGIN = 1e-3

# The rounding of the centred difference, eps / h with h = 1e-5, times 50 for the
# solver's rounding (module docstring).
_ROUNDING = 1e-9

_TILT = 0.4
"""Angle of the uniaxial optic axis from the laboratory z axis, rad.

Not zero: along the axis both roots are ``n_o`` at ``q = 0``, so a wrong choice of
root would pass.
"""

# The optic axis (principal axis 3) at _TILT from laboratory z, in the laboratory
# x-z plane: a rotation about laboratory y.
_TILTED = CrystalOrientation.from_wave_normal(_TILT, 0.0)


def _delay(
    frame: CrystalFrame,
    medium: CrystalMedium,
    orientation: CrystalOrientation,
    plane_normal_axis: int | None = None,
) -> float:
    return frame_group_delay(
        frame,
        medium,
        orientation,
        separation_margin=_SEPARATION_MARGIN,
        plane_normal_axis=plane_normal_axis,
    )


def _extraordinary_index(n_o: float, n_e: float, theta: float) -> float:
    """The index ellipse: ``1 / n^2 = cos^2 theta / n_o^2 + sin^2 theta / n_e^2``."""
    return (math.cos(theta) ** 2 / n_o**2 + math.sin(theta) ** 2 / n_e**2) ** -0.5


def test_branch_frame_of_a_dispersionless_index_is_n_over_c() -> None:
    """Section 4.8: a branch frame's group delay is its group index over c."""
    medium = uniaxial_medium(1.6, 1.5)
    ordinary = _delay(
        CrystalFrame.branch("ordinary", wavelength=_WAVELENGTH), medium, _TILTED
    )
    extraordinary = _delay(
        CrystalFrame.branch("extraordinary", wavelength=_WAVELENGTH), medium, _TILTED
    )
    n_e = _extraordinary_index(1.6, 1.5, _TILT)
    assert ordinary == pytest.approx(1.6 / C, rel=_ROUNDING)
    assert extraordinary == pytest.approx(n_e / C, rel=_ROUNDING)
    # The two labels are told apart far beyond the tolerance.
    assert abs(n_e - 1.6) / 1.6 > 1e3 * _ROUNDING


def _one_pole_group_index(
    strength: float, pole: float, omega: float
) -> tuple[float, float]:
    """Return ``(n + omega dn/domega, h^2 omega^2 |k'''| / (6 |k'|))`` in closed form.

    ``n^2 = 1 + B lambda^2 / (lambda^2 - lambda_0^2) = 1 + B w0^2 / (w0^2 - omega^2)``
    with ``w0 = 2 pi c / lambda_0``. Then
    ``(c k)^2 = g = omega^2 - B w0^2 + B w0^4 / D`` with
    ``D = w0^2 - omega^2``, and ``c k = s = sqrt(g)`` has
    ``s' = g' / (2 s)`` and ``s''' = g''' / (2 s) - 3 g' g'' / (4 s^3)
    + 3 g'^3 / (8 s^5)``. The group index is also computed as ``n + omega n'``,
    which checks ``s'`` independently.
    """
    w0 = 2.0 * math.pi * C / (pole * 1e-6)
    d = w0**2 - omega**2
    n = math.sqrt(1.0 + strength * w0**2 / d)
    dn = strength * w0**2 * 2.0 * omega / d**2 / (2.0 * n)
    group_index = n + omega * dn
    g = omega**2 - strength * w0**2 + strength * w0**4 / d
    g1 = 2.0 * omega + strength * w0**4 * 2.0 * omega / d**2
    g2 = 2.0 + strength * w0**4 * (2.0 / d**2 + 8.0 * omega**2 / d**3)
    g3 = strength * w0**4 * (24.0 * omega / d**3 + 48.0 * omega**3 / d**4)
    s = math.sqrt(g)
    s1 = g1 / (2.0 * s)
    s3 = g3 / (2.0 * s) - 3.0 * g1 * g2 / (4.0 * s**3) + 3.0 * g1**3 / (8.0 * s**5)
    # Two routes to the same derivative agree to rounding.
    assert s1 == pytest.approx(group_index, rel=1e-13)
    truncation = (1e-5 * omega) ** 2 * abs(s3) / (6.0 * abs(s1))
    return group_index, truncation


def test_branch_frame_follows_a_dispersive_label() -> None:
    """Section 4.8: the group delay ``(n + omega dn/domega) / c`` of a labelled branch.

    The optic axis is tilted, so the ordinary pair is not coincident at q = 0, where
    ``root_of_label``'s index would be arbitrary.
    """
    strength, pole = 1.4, 0.1
    medium = uniaxial_medium(one_pole_index(strength, pole), 1.45)
    group_index, truncation = _one_pole_group_index(strength, pole, _OMEGA)
    assert truncation < 1e-9
    delay = _delay(
        CrystalFrame.branch("ordinary", wavelength=_WAVELENGTH), medium, _TILTED
    )
    # Truncation below 1e-9 plus the rounding of the difference (module docstring).
    assert delay == pytest.approx(group_index / C, rel=1e-8)
    # Far from the phase index: the derivative is what is measured.
    n = math.sqrt(1.0 + strength / (1.0 - (pole * 1e-6 / _WAVELENGTH) ** 2))
    assert abs(group_index - n) / n > 1e3 * 1e-8


def test_slow_and_fast_frames_follow_root_order() -> None:
    """Sections 4.8 and 6.3 part 2: "slow" is root 0, the larger index, "fast" root 1.

    At ``q = 0`` the wave normal is laboratory ``z`` and ``D`` is transverse, so
    ``1 / n^2`` are the eigenvalues of the transverse block of the inverse laboratory
    permittivity. The orientation is off every principal plane, where no polarisation
    label applies but root order does.
    """
    medium = biaxial_medium(1.5, 1.6, 1.7)
    orientation = CrystalOrientation.from_wave_normal(0.7, 0.3)
    inverse = np.linalg.inv(medium.permittivity_lab(np.array(_OMEGA), orientation))
    slow, fast = np.linalg.eigvalsh(inverse[:2, :2]) ** -0.5
    assert slow - fast > 1e-2
    slow_delay = _delay(
        CrystalFrame.branch("slow", wavelength=_WAVELENGTH), medium, orientation
    )
    fast_delay = _delay(
        CrystalFrame.branch("fast", wavelength=_WAVELENGTH), medium, orientation
    )
    assert slow_delay == pytest.approx(slow / C, rel=_ROUNDING)
    assert fast_delay == pytest.approx(fast / C, rel=_ROUNDING)


def test_branch_frame_passes_the_plane_normal_through() -> None:
    """Section 5.4: a biaxial label needs the principal plane; the frame passes it on.

    The wave normal lies in the plane of principal axes 1 and 3 at 0.5 rad from axis
    3; the plane's normal is axis 2. The out-of-plane wave has ``n_2`` and the in-plane
    one the ellipse of ``n_1`` and ``n_3``.
    """
    medium = biaxial_medium(1.5, 1.6, 1.7)
    orientation = CrystalOrientation.from_wave_normal(0.5, 0.0)
    in_plane = CrystalFrame.branch("in_plane", wavelength=_WAVELENGTH)
    out_of_plane = CrystalFrame.branch("out_of_plane", wavelength=_WAVELENGTH)
    assert _delay(out_of_plane, medium, orientation, 2) == pytest.approx(
        1.6 / C, rel=_ROUNDING
    )
    assert _delay(in_plane, medium, orientation) == pytest.approx(
        _extraordinary_index(1.5, 1.7, 0.5) / C, rel=_ROUNDING
    )
    # Axis 1 is not normal to laboratory z: label_rule's refusal comes through.
    with pytest.raises(CrystalError, match="plane_normal_axis 1 must be normal"):
        _delay(in_plane, medium, orientation, 1)


def test_direct_frame_returns_its_group_delay() -> None:
    """Section 4.8: a group delay given directly is the frame's, exactly."""
    frame = CrystalFrame.direct(5.4e-9)
    assert (frame.label, frame.wavelength, frame.group_delay) == (None, None, 5.4e-9)
    # Exact: the value is returned, not computed.
    assert _delay(frame, uniaxial_medium(1.6, 1.5), _TILTED) == 5.4e-9
    branch = CrystalFrame.branch("slow", wavelength=_WAVELENGTH)
    assert (branch.label, branch.wavelength, branch.group_delay) == (
        "slow",
        _WAVELENGTH,
        None,
    )
    with pytest.raises(dataclasses.FrozenInstanceError):
        frame.group_delay = 1.0  # pyright: ignore[reportAttributeAccessIssue]


@pytest.mark.parametrize("value", [0.0, -800e-9, math.nan, math.inf])
def test_frame_refusals_of_a_wavelength(value: float) -> None:
    """Section 5.2: a frame wavelength is finite and positive."""
    with pytest.raises(CrystalError, match=r"^wavelength must be finite and positive"):
        CrystalFrame.branch("ordinary", wavelength=value)


@pytest.mark.parametrize("value", [0.0, -5e-9, math.nan, math.inf])
def test_frame_refusals_of_a_group_delay(value: float) -> None:
    """Section 5.2: a direct group delay is finite and positive."""
    with pytest.raises(CrystalError, match=r"^group_delay must be finite and positive"):
        CrystalFrame.direct(value)


@pytest.mark.parametrize(
    ("label", "wavelength", "group_delay"),
    [
        ("slow", _WAVELENGTH, 5e-9),
        ("slow", None, None),
        (None, _WAVELENGTH, None),
        (None, _WAVELENGTH, 5e-9),
        (None, None, None),
        ("slow", None, 5e-9),
    ],
)
def test_frame_refusals_of_an_inconsistent_combination(
    label: str | None, wavelength: float | None, group_delay: float | None
) -> None:
    """Section 5.2: a frame is a branch at a wavelength or a group delay, not both."""
    with pytest.raises(CrystalError, match="a frame is either"):
        CrystalFrame(label, wavelength, group_delay)  # pyright: ignore[reportArgumentType]


@pytest.mark.parametrize(
    "frame",
    [
        CrystalFrame.direct(5e-9),
        CrystalFrame.branch("slow", wavelength=_WAVELENGTH),
        CrystalFrame.branch("fast", wavelength=_WAVELENGTH),
    ],
    ids=["direct", "slow", "fast"],
)
def test_frame_refuses_a_plane_normal_it_cannot_use(frame: CrystalFrame) -> None:
    """Section 5.4: only a polarisation label reads the principal plane's normal.

    An argument with no effect is refused, naming it, its value and the frame kind.
    """
    kind = (
        "direct frame" if frame.label is None else f"root-order frame ('{frame.label}')"
    )
    with pytest.raises(
        CrystalError,
        match=rf"^plane_normal_axis must be None for a {re.escape(kind)}, got 2",
    ):
        _delay(
            frame,
            biaxial_medium(1.5, 1.6, 1.7),
            CrystalOrientation.from_wave_normal(0.5, 0.0),
            2,
        )


def test_frame_refusals() -> None:
    """Sections 5.2 and 5.4: an unknown label, and a label of the wrong family."""
    # The test session's annotation check would refuse the label before the
    # constructor's own check runs; a user's session has none.
    with pytest.raises(CrystalError, match=r"^label must be"):
        unchecked(CrystalFrame.__init__)(
            object.__new__(CrystalFrame), "sideways", _WAVELENGTH, None
        )
    in_plane = CrystalFrame.branch("in_plane", wavelength=_WAVELENGTH)
    # root_of_label's refusal: a uniaxial rule knows only its own family's labels.
    with pytest.raises(CrystalError, match="'ordinary' or 'extraordinary'"):
        _delay(in_plane, uniaxial_medium(1.6, 1.5), _TILTED)
    with pytest.raises(CrystalError, match=r"^separation_margin must be"):
        frame_group_delay(
            CrystalFrame.direct(5e-9),
            uniaxial_medium(1.6, 1.5),
            _TILTED,
            separation_margin=0.0,
        )


# A biaxial crystal cut along principal axis 1 (theta = pi/2, phi = 0): axes 2 and 3
# are both normal to the laboratory z axis, so a polarisation label needs the plane's
# normal named. With normal 2 the in-plane wave is polarised along axis 3 (n_3 = 1.7).
_ALONG_AXIS_1 = CrystalOrientation.from_wave_normal(math.pi / 2, 0.0)


def test_frame_carries_its_plane_normal() -> None:
    """Section 5.4: the plane normal names the branch, so the frame holds it."""
    frame = CrystalFrame.branch("in_plane", wavelength=_WAVELENGTH, plane_normal_axis=2)
    assert frame.plane_normal_axis == 2
    assert "plane_normal_axis=2" in repr(frame)
    assert (
        CrystalFrame.branch("in_plane", wavelength=_WAVELENGTH).plane_normal_axis
        is None
    )
    assert CrystalFrame.direct(5e-9).plane_normal_axis is None
    # A NumPy integer is an axis number and is stored as a Python int. The test
    # session's annotation check would refuse it before the constructor's own check.
    numpy_axis = object.__new__(CrystalFrame)
    unchecked(CrystalFrame.__init__)(
        numpy_axis, "in_plane", _WAVELENGTH, None, np.int64(3)
    )
    stored = numpy_axis.plane_normal_axis
    assert stored == 3
    assert type(stored) is int


@pytest.mark.parametrize("axis", [0, 4, -1, 2.0, True])
def test_frame_refuses_a_plane_normal_that_is_no_axis(axis: object) -> None:
    """Section 5.4: the plane normal is principal axis 1, 2 or 3."""
    with pytest.raises(CrystalError, match=r"^plane_normal_axis must be 1, 2 or 3"):
        unchecked(CrystalFrame.__init__)(
            object.__new__(CrystalFrame), "in_plane", _WAVELENGTH, None, axis
        )


@pytest.mark.parametrize(
    ("label", "wavelength", "group_delay", "kind"),
    [
        (None, None, 5e-9, "direct frame"),
        ("slow", _WAVELENGTH, None, "root-order frame ('slow')"),
        ("fast", _WAVELENGTH, None, "root-order frame ('fast')"),
    ],
)
def test_frame_field_refuses_a_plane_normal_it_cannot_use(
    label: str | None, wavelength: float | None, group_delay: float | None, kind: str
) -> None:
    """Section 5.4: as the keyword is refused, so is the field, naming the frame."""
    with pytest.raises(
        CrystalError,
        match=rf"^plane_normal_axis must be None for a {re.escape(kind)}, got 2",
    ):
        CrystalFrame(label, wavelength, group_delay, 2)  # pyright: ignore[reportArgumentType]


def test_frame_plane_normal_gives_the_keyword_delay() -> None:
    """Section 4.8: the field and the keyword name the same branch, bit for bit."""
    medium = biaxial_medium(1.5, 1.6, 1.7)
    for axis, index in ((2, 1.7), (3, 1.6)):
        held = CrystalFrame.branch(
            "in_plane", wavelength=_WAVELENGTH, plane_normal_axis=axis
        )
        bare = CrystalFrame.branch("in_plane", wavelength=_WAVELENGTH)
        through_field = _delay(held, medium, _ALONG_AXIS_1)
        assert through_field == _delay(bare, medium, _ALONG_AXIS_1, axis)
        # Both, agreeing, are accepted.
        assert through_field == _delay(held, medium, _ALONG_AXIS_1, axis)
        assert through_field == pytest.approx(index / C, rel=_ROUNDING)


def test_frame_plane_normal_disagreeing_with_the_keyword_is_refused() -> None:
    """Section 5.4: two different planes for one branch are refused, naming both."""
    held = CrystalFrame.branch("in_plane", wavelength=_WAVELENGTH, plane_normal_axis=2)
    with pytest.raises(
        CrystalError, match=r"plane_normal_axis=3 .* frame's plane_normal_axis 2"
    ):
        _delay(held, biaxial_medium(1.5, 1.6, 1.7), _ALONG_AXIS_1, 3)


def test_frame_without_a_plane_normal_names_the_frame_field() -> None:
    """Section 5.4: a principal-axis cut with no plane named says where to name it."""
    bare = CrystalFrame.branch("in_plane", wavelength=_WAVELENGTH)
    with pytest.raises(
        PlaneNormalRequiredError,
        match=r"either plane is principal.*CrystalFrame\.branch\(.*plane_normal_axis",
    ) as raised:
        _delay(bare, biaxial_medium(1.5, 1.6, 1.7), _ALONG_AXIS_1)
    # The frame's restatement keeps the class and the candidate axes: along axis 1
    # either principal plane through it is named by its normal, axis 2 or axis 3.
    assert raised.value.axes == (2, 3)


def test_frame_hint_follows_only_the_plane_normal_refusal() -> None:
    """Section 5.4: another refusal of the label rule passes through unchanged.

    Off a principal plane no plane can be named, so the hint would mislead.
    """
    bare = CrystalFrame.branch("in_plane", wavelength=_WAVELENGTH)
    off_plane = CrystalOrientation.from_wave_normal(0.5, 0.3)
    with pytest.raises(CrystalError, match="off a principal plane") as raised:
        _delay(bare, biaxial_medium(1.5, 1.6, 1.7), off_plane)
    assert "CrystalFrame.branch" not in str(raised.value)
    assert not isinstance(raised.value, PlaneNormalRequiredError)
