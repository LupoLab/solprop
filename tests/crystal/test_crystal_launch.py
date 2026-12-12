# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The crystal launch's description and its construction-time checks (SEP 8 5.2)."""

import pickle

import pytest

from runtime_types import unchecked
from solprop.crystal import CrystalLaunch
from solprop.crystal.launch import LaunchMember
from solprop.exceptions import CrystalError
from solprop.pulses import (
    CWPulse,
    GaussianPulse,
    PlanarPulse,
    PulseSum,
    SpatialPulse,
    SpatialPulseSum,
)

PULSE = GaussianPulse(wavelength=1030e-9, fwhm=30e-15, energy=1e-6)
BEAM = SpatialPulse(PULSE, 60e-6)
VECTOR_BEAM = SpatialPulse(PULSE, 60e-6, jones=(0.6, 0.8j))


def _member(beam, label, jones=None) -> None:
    """A member built past the test session's annotation check, as production builds
    it: the check would refuse a value of the wrong type before the member's own."""
    unchecked(LaunchMember.__init__)(object.__new__(LaunchMember), beam, label, jones)


def _launch(members) -> None:
    """A launch built past the annotation check (see :func:`_member`)."""
    unchecked(CrystalLaunch.__init__)(object.__new__(CrystalLaunch), members)


@pytest.mark.parametrize(
    ("build", "match"),
    [
        (lambda: CrystalLaunch(()), "at least one member, got none"),
        (lambda: _launch((BEAM,)), "LaunchMember instances, got SpatialPulse"),
        (
            lambda: _member(SpatialPulseSum((BEAM, BEAM)), "ordinary"),
            "one beam, got a SpatialPulseSum",
        ),
        (
            lambda: CrystalLaunch.ordinary(PlanarPulse(PULSE, 60e-6, waist_x=5e-6)),
            "PlanarPulse launches into a planar guide",
        ),
        (lambda: _member(1.0, "ordinary"), "SpatialPulse or a temporal Pulse, got"),
        (lambda: CrystalLaunch.ordinary(VECTOR_BEAM), "one component .a phase."),
        (lambda: LaunchMember(BEAM, "slow", (1.0, 0.0)), "jones must be None, got"),
        (lambda: _member(BEAM, "sideways"), "label must be one of"),
        (lambda: CrystalLaunch.fields(PULSE), "has no polarisation: give"),
        (
            lambda: CrystalLaunch.fields(VECTOR_BEAM, jones=(1.0, 0.0)),
            "keyword must be None beside it",
        ),
        (lambda: CrystalLaunch.fields(BEAM), "jones must hold two finite components"),
        (
            lambda: CrystalLaunch.fields(PULSE, jones=(0.0, 0.0)),
            "not both zero, got",
        ),
        (
            lambda: CrystalLaunch.fields(PULSE, jones=(complex("nan"), 1.0)),
            "two finite components",
        ),
        (
            lambda: LaunchMember(VECTOR_BEAM, None, (1.0, 0.0)),
            "must be its SpatialPulse's own",
        ),
        (
            lambda: CrystalLaunch.fields(
                SpatialPulse(PULSE, 60e-6, jones=(1.0, 0.0), tilt=(0.01, 0.0))
            ),
            "takes no tilt, got tilt=",
        ),
        (
            lambda: CrystalLaunch.ordinary(
                GaussianPulse(wavelength=1030e-9, fwhm=30e-15, peak_power=1e6)
            ),
            "GaussianPulse given peak_power=1000000.0 requests a peak power",
        ),
        (
            lambda: CrystalLaunch.ordinary(
                SpatialPulse(CWPulse(wavelength=1030e-9, average_power=1.0), 60e-6)
            ),
            "CWPulse requests an average power",
        ),
        (
            lambda: CrystalLaunch.ordinary(
                PulseSum(
                    (
                        PULSE,
                        GaussianPulse(wavelength=800e-9, fwhm=30e-15, peak_power=1.0),
                    )
                )
            ),
            "given peak_power=1.0",
        ),
    ],
)
def test_crystal_launch_refusals(build, match):
    # SEP 8 section 5.2: a launch is beams on named branches or laboratory x/y
    # fields, each requesting an energy; every other form is refused by name.
    with pytest.raises(CrystalError, match=match):
        build()


def test_crystal_launch_members_and_labels():
    # The constructors name their branch; a sum keeps both launches' members in
    # order; only a launch of one labelled member has a single label (the frame
    # defaults to it).
    for name in ("ordinary", "extraordinary", "slow", "fast"):
        launch = getattr(CrystalLaunch, name)(BEAM)
        assert launch.single_label == name
        assert launch.members[0].beam is BEAM and launch.members[0].jones is None
    fields = CrystalLaunch.fields(VECTOR_BEAM)
    assert fields.single_label is None
    assert fields.members[0].jones == (0.6, 0.8j)
    assert CrystalLaunch.fields(PULSE, jones=(1.0, 1j)).members[0].jones == (1.0, 1j)
    both = CrystalLaunch.slow(BEAM) + fields
    assert [member.label for member in both.members] == ["slow", None]
    assert both.single_label is None
    assert CrystalLaunch.branch("in_plane", PULSE).single_label == "in_plane"
    # A sum of energy-scaled pulses is one temporal pulse requesting an energy.
    two_colour = PulseSum(
        (PULSE, GaussianPulse(wavelength=515e-9, fwhm=30e-15, energy=1.0))
    )
    assert CrystalLaunch.ordinary(two_colour).members[0].beam is two_colour
    with pytest.raises(TypeError, match="unsupported operand"):
        _ = both + 1  # pyright: ignore[reportOperatorIssue]


def test_crystal_launch_fields_reads_jones_given_as_an_iterator_once():
    # A generator is read once and kept as its values; a spent one is refused with
    # what it held.
    launch = unchecked(CrystalLaunch.fields.__func__)(
        CrystalLaunch, PULSE, jones=(value for value in (0.6, 0.8j))
    )
    assert launch.members[0].jones == (0.6, 0.8j)
    with pytest.raises(CrystalError, match=r"two numbers, got \(1\.0,\)"):
        unchecked(CrystalLaunch.fields.__func__)(
            CrystalLaunch, PULSE, jones=iter((1.0,))
        )


@pytest.mark.parametrize("jones", [1.0, ("x", "y"), (1.0, 0.0, 0.0), (True, False)])
def test_crystal_launch_fields_refuses_jones_that_is_not_two_numbers(jones):
    # Past the test session's type hook, as production runs: a scalar, strings, three
    # components or bools are refused by name, by the constructor and by a member
    # made directly.
    with pytest.raises(CrystalError, match="two numbers"):
        unchecked(CrystalLaunch.fields.__func__)(CrystalLaunch, PULSE, jones=jones)
    with pytest.raises(CrystalError, match="jones must hold two finite components"):
        unchecked(LaunchMember.__init__)(
            LaunchMember.__new__(LaunchMember), PULSE, None, jones
        )


def test_crystal_launch_survives_pickling():
    # Scan workers receive the launch by pickle: its members, labels, beams and
    # polarisation come back equal.
    launch = CrystalLaunch.extraordinary(BEAM) + CrystalLaunch.fields(
        PULSE, jones=(0.6, 0.8j)
    )
    copy = pickle.loads(pickle.dumps(launch))
    assert isinstance(copy, CrystalLaunch)
    assert [member.label for member in copy.members] == ["extraordinary", None]
    assert copy.members[1].jones == (0.6, 0.8j)
    # The pulses compare by identity: their descriptions and fields are compared.
    assert repr(copy.members[0].beam) == repr(BEAM)
    beam, pulse = copy.members[0].beam, copy.members[1].beam
    assert isinstance(beam, SpatialPulse) and beam.waist == BEAM.waist
    assert isinstance(pulse, GaussianPulse) and pulse.wavelength == PULSE.wavelength


def test_crystal_launch_prints_its_members():
    launch = CrystalLaunch.ordinary(BEAM) + CrystalLaunch.fields(VECTOR_BEAM)
    assert repr(launch) == "CrystalLaunch(members=ordinary + fields)"
    text = str(launch)
    assert "the light launched into a crystal" in text
    assert "member 0: ordinary branch: SpatialPulse" in text
    assert "member 1: laboratory fields" in text
