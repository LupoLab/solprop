# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The crystal launch's description and its construction-time checks (SEP 8 5.2)."""

import copy
import json
import math
import pickle
from typing import cast

import numpy as np
import pytest

from runtime_types import unchecked
from solprop.crystal import CrystalLaunch, ExternalBeam, SampledLaunch
from solprop.crystal.launch import LaunchMember, member_text
from solprop.exceptions import CrystalError
from solprop.output.serialisation import serialise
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


def _member(beam, label, jones=None, **others) -> None:
    """A member built past the test session's annotation check, as production builds
    it: the check would refuse a value of the wrong type before the member's own."""
    member = object.__new__(LaunchMember)
    unchecked(LaunchMember.__init__)(member, beam, label, jones, **others)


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
        (
            lambda: _member(BEAM, None, external=(0.1, 0.0)),
            "external must be an ExternalBeam, got tuple",
        ),
        (
            lambda: _member(None, None, sampled=np.ones(3)),
            "sampled must be a SampledLaunch, got ndarray",
        ),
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


def _external(angle=(0.1, 0.0), polarisation: object = "p", beam=BEAM, azimuth=None):
    """An external launch built past the annotation check (see :func:`_member`)."""
    return unchecked(CrystalLaunch.external.__func__)(
        CrystalLaunch,
        beam,
        angle=angle,
        polarisation=polarisation,
        azimuth=azimuth,
    )


def _crossing(angle=(0.1, 0.0), polarisation: object = "p", azimuth=None):
    """An :class:`ExternalBeam` built past the annotation check."""
    record = object.__new__(ExternalBeam)
    unchecked(ExternalBeam.__init__)(record, angle, polarisation, azimuth)
    return record


def _outside(launch: CrystalLaunch) -> ExternalBeam:
    """The first member's crossing."""
    return cast("ExternalBeam", launch.members[0].external)


def _held(launch: CrystalLaunch, index: int = 0) -> SampledLaunch:
    """A member's sampled field."""
    return cast("SampledLaunch", launch.members[index].sampled)


def _samples() -> np.ndarray:
    """Three columns, two components, four bins, with exact zeros among them."""
    values = np.zeros((3, 2, 4), dtype=np.complex128)
    values[1, 0] = [1.0 + 2.0j, 0.5, -3.0j, 0.25]
    return values


def _sampled(**changes):
    """A sampled launch built past the annotation check (see :func:`_member`)."""
    keywords = {"fields": _samples(), "convention": "optics"} | changes
    return unchecked(CrystalLaunch.sampled.__func__)(CrystalLaunch, **keywords)


def _member_of(**changes) -> None:
    """A member of the two new kinds, its other parts changed."""
    parts = {"beam": None, "label": None, "jones": None} | changes
    unchecked(LaunchMember.__init__)(object.__new__(LaunchMember), **parts)


EXTERNAL = ExternalBeam((0.1, 0.0), "p")
SAMPLED = SampledLaunch(_samples(), "fields", "optics", None)
NOT_FINITE = np.full((1, 2, 4), np.nan + 0j)


@pytest.mark.parametrize(
    ("build", "match"),
    [
        (lambda: _external(angle=0.1), "one angle needs the azimuth"),
        (lambda: _external(azimuth=0.0), "two tilts take no azimuth"),
        (lambda: _external(angle=-0.1, azimuth=0.0), "0 <= angle < pi/2"),
        (lambda: _external(angle=math.pi / 2, azimuth=0.0), "0 <= angle < pi/2"),
        (lambda: _external(angle=math.nan, azimuth=0.0), "angle must be finite"),
        (lambda: _external(angle=True, azimuth=0.0), "angle must be finite and real"),
        (lambda: _external(angle="0.1", azimuth=0.0), "angle must be finite and real"),
        (lambda: _external(angle=0.1, azimuth=True), "azimuth must be finite and real"),
        (lambda: _external(angle=0.1, azimuth=math.inf), "azimuth must be finite"),
        (lambda: _crossing((math.pi / 2, 0.0)), "below pi/2 in magnitude"),
        (lambda: _crossing((0.0, -2.0)), "below pi/2 in magnitude"),
        (lambda: _crossing((math.nan, 0.0)), "two finite tilts"),
        (lambda: _crossing((0.1,)), "two finite tilts"),
        (lambda: _crossing(("0.1", "0")), "two finite tilts"),
        (lambda: _crossing((True, 0.0)), "two finite tilts"),
        (lambda: _crossing((0.1 + 0j, 0.0)), "two finite tilts"),
        (lambda: _crossing("01"), "two finite tilts"),
        (lambda: _crossing(0.1), "two finite tilts"),
        (lambda: _crossing((0.1, 0.0, 0.0)), "two finite tilts"),
        (lambda: _crossing(((0.1, 0.2), 0.3)), "two finite tilts"),
        (lambda: _crossing((1.0, 1.0)), r"sin\^2\(theta_y\) < 1"),
        (lambda: ExternalBeam((0.1, 0.0), "p", 0.0), "azimuth is kept only"),
        (
            lambda: ExternalBeam((0.0, 0.0), (1.0, 0.0), 0.0),
            "azimuth is kept only",
        ),
        (lambda: ExternalBeam((0.0, 0.0), "s", math.nan), "azimuth must be finite"),
        (lambda: _crossing(polarisation="x"), "'s', 'p' or a Jones vector"),
        (lambda: _crossing(polarisation=(0.0, 0.0)), "not both zero"),
        (lambda: _crossing(polarisation=(math.nan, 1.0)), "two finite components"),
        (lambda: _crossing(polarisation=(1.0,)), "two finite components"),
        (
            lambda: _external(beam=SpatialPulse(PULSE, 60e-6, tilt=(0.01, 0.0))),
            "takes its direction from angle",
        ),
        (lambda: _external(beam=VECTOR_BEAM), "takes its direction from angle"),
        (
            lambda: _external(
                beam=SpatialPulse(CWPulse(wavelength=1030e-9, average_power=1.0), 60e-6)
            ),
            "CWPulse requests an average power",
        ),
        (
            lambda: _member_of(beam=BEAM, label="slow", external=EXTERNAL),
            "label and jones must be None",
        ),
        (
            lambda: _member_of(beam=PULSE, jones=(1.0, 0.0), external=EXTERNAL),
            "label and jones must be None",
        ),
        (_member_of, "SpatialPulse or a temporal Pulse, got NoneType"),
        (lambda: _member_of(beam=BEAM, sampled=SAMPLED), "holds its field"),
        (lambda: _member_of(label="slow", sampled=SAMPLED), "holds its field"),
        (lambda: _member_of(jones=(1.0, 0.0), sampled=SAMPLED), "holds its field"),
        (lambda: _member_of(external=EXTERNAL, sampled=SAMPLED), "holds its field"),
        (lambda: _sampled(fields=None), "exactly one of branches and fields"),
        (
            lambda: _sampled(branches=_samples(), gauge="rule"),
            "exactly one of branches and fields",
        ),
        (lambda: _sampled(fields=np.ones((2, 4))), r"got shape \(2, 4\)"),
        (lambda: _sampled(fields=np.ones((3, 1, 4))), r"got shape \(3, 1, 4\)"),
        (lambda: _sampled(fields=NOT_FINITE), "must be finite"),
        (lambda: _sampled(fields=np.zeros((3, 2, 4))), "all zero"),
        (lambda: _sampled(fields=None, branches=_samples()), "needs the gauge"),
        (
            lambda: _sampled(fields=None, branches=_samples(), gauge=""),
            "needs the gauge",
        ),
        (lambda: _sampled(gauge="rule"), "take no gauge"),
        (
            lambda: unchecked(SampledLaunch.__init__)(
                object.__new__(SampledLaunch), _samples(), "modes", "optics", None
            ),
            "'branches' or 'fields'",
        ),
        (
            lambda: unchecked(SampledLaunch.__init__)(
                object.__new__(SampledLaunch), _samples(), "fields", "physics", None
            ),
            "'optics' or 'internal'",
        ),
    ],
)
def test_external_and_sampled_refusals(build, match):
    # SEP 62 sections 5.2, 5.3 and 5.6: every malformed statement of a beam from
    # outside or of a sampled field is refused by name.
    with pytest.raises(CrystalError, match=match):
        build()


def test_an_azimuth_of_pi_gives_a_tilt_in_x_alone():
    crossing = _outside(
        CrystalLaunch.external(BEAM, angle=0.1, azimuth=math.pi, polarisation="p")
    )
    # 1e-15 rad: a few ulp of asin(sin(0.1)); the y tilt, sin(0.1) sin(pi) = 1e-17
    # in floating point, is stored as exactly 0.
    assert crossing.angle == (pytest.approx(-0.1, abs=1e-15), 0.0)
    assert crossing.azimuth is None


def test_one_angle_and_azimuth_give_the_direction_they_name():
    theta_x, theta_y = _outside(_external(angle=0.3, azimuth=2.0)).angle
    # 1e-15: rounding of two elementary functions and their product.
    assert math.sin(theta_x) == pytest.approx(math.sin(0.3) * math.cos(2.0), abs=1e-15)
    assert math.sin(theta_y) == pytest.approx(math.sin(0.3) * math.sin(2.0), abs=1e-15)
    across = _outside(_external(angle=np.float32(0.25), azimuth=math.pi / 2)).angle
    assert across[0] == 0.0
    assert across[1] == pytest.approx(0.25, abs=1e-15)


@pytest.mark.parametrize("polarisation", ["s", "p"])
def test_the_azimuth_is_kept_for_s_and_p_at_normal_incidence_alone(polarisation):
    # There the tilts name no plane of incidence, so the azimuth alone says where s
    # and p point (SEP 62 section 5.2).
    crossing = _outside(_external(angle=0.0, azimuth=0.7, polarisation=polarisation))
    assert crossing == _crossing((0.0, 0.0), polarisation, 0.7)
    jones = _external(angle=0.0, azimuth=0.7, polarisation=(1.0, 0.0))
    assert _outside(jones).azimuth is None


def test_an_external_member_stores_its_direction_and_polarisation_one_way():
    crossing = _crossing([0, -0.0], iter((1, 1j)))
    assert crossing == _crossing((0.0, 0.0), (1 + 0j, 1j))
    assert math.copysign(1.0, crossing.angle[1]) == 1.0
    assert all(type(value) is complex for value in crossing.polarisation)
    azimuth = _crossing((0, 0), "s", 1).azimuth
    assert type(azimuth) is float and azimuth == 1.0


@pytest.mark.parametrize(
    "beam",
    [
        SpatialPulse(PULSE, 60e-6, m=4),
        SpatialPulse(PULSE, 60e-6, propz=2e-3, displacement=(1e-4, 0.0)),
        SpatialPulse(PULSE, 60e-6, jones=(1j,)),
        PULSE,
    ],
)
def test_an_external_member_takes_any_scalar_untilted_beam_or_a_pulse(beam):
    launch = _external(beam=beam)
    assert launch.members[0].beam is beam
    assert launch.single_label is None


def test_the_digest_ignores_the_sign_of_zero():
    values = _samples()
    signed = values.copy()
    signed[signed == 0] = complex(-0.0, -0.0)
    assert np.signbit(np.real(signed)).any() and np.signbit(np.imag(signed)).any()
    assert _held(_sampled(fields=values)).digest == (
        _held(_sampled(fields=signed)).digest
    )


def test_the_digest_is_of_the_shape_and_the_rounded_samples():
    def digest(values) -> str:
        return _held(_sampled(fields=values)).digest

    values = _samples()
    assert digest(values).startswith("(3, 2, 4):")
    # A last-bit difference is below the 40 bits kept; 1e-9 is far above it.
    assert digest(values * (1 + 2**-52)) == digest(values)
    assert digest(values * (1 + 1e-9)) != digest(values)
    # The imaginary parts enter, and not as the real ones.
    assert digest(values.conj()) != digest(values)
    assert digest(np.imag(values) + 1j * np.real(values)) != digest(values)
    # The same numbers in another layout are another field.
    assert digest(values.reshape(6, 2, 2)) != digest(values)


def test_sampled_keeps_a_read_only_copy():
    values = _samples()
    sampled = _held(_sampled(fields=values))
    digest = sampled.digest
    values[1, 0, 0] = 7.0
    assert sampled.samples[1, 0, 0] == 1.0 + 2.0j
    assert sampled.digest == digest
    with pytest.raises(ValueError, match="read-only"):
        sampled.samples[1, 0, 0] = 7.0


def test_sampled_takes_the_arrays_as_given():
    fields = _held(_sampled(convention="internal"))
    assert (fields.kind, fields.convention) == ("fields", "internal")
    assert fields.gauge is None
    real = np.real(_samples())
    launch = _sampled(fields=None, branches=real, gauge="rule")
    member, held = launch.members[0], _held(launch)
    assert (member.beam, member.label, member.jones) == (None, None, None)
    assert (held.kind, held.gauge) == ("branches", "rule")
    assert held.samples.dtype == np.complex128
    np.testing.assert_array_equal(held.samples, real)
    assert launch.single_label is None


def test_the_record_of_a_sampled_launch_holds_no_samples():
    launch = _sampled()
    stored = cast("dict[str, list[dict[str, dict[str, object]]]]", serialise(launch))
    record = stored["members"][0]["sampled"]
    assert record["digest"] == _held(launch).digest
    assert set(record) == {"__class__", "kind", "convention", "gauge", "digest"}


def test_external_and_sampled_members_survive_pickling():
    launch = _external() + _sampled()
    copy = pickle.loads(pickle.dumps(launch))
    assert _outside(copy) == EXTERNAL
    assert _held(copy, 1).digest == _held(launch, 1).digest
    np.testing.assert_array_equal(_held(copy, 1).samples, _samples())


def test_member_text_describes_every_kind():
    labelled = CrystalLaunch.ordinary(BEAM).members[0]
    assert member_text(labelled) == f"ordinary branch: {BEAM!r}"
    fields = CrystalLaunch.fields(VECTOR_BEAM).members[0]
    assert member_text(fields) == f"laboratory fields ((0.6+0j), 0.8j): {VECTOR_BEAM!r}"
    external = _external().members[0]
    assert member_text(external) == f"from outside at (0.1, 0.0) rad, 'p': {BEAM!r}"
    normal = _external(angle=0.0, azimuth=0.5, polarisation="s").members[0]
    assert member_text(normal) == (
        f"from outside at (0.0, 0.0) rad, 's', azimuth 0.5 rad: {BEAM!r}"
    )
    sampled = _sampled().members[0]
    assert member_text(sampled) == (
        "sampled fields in the optics convention, as given: samples "
        f"{_held(_sampled()).digest}"
    )
    branches = _sampled(fields=None, branches=_samples(), gauge="rule").members[0]
    assert member_text(branches).startswith(
        "sampled branches in the optics convention, gauge 'rule', as given: samples "
    )


def test_external_and_sampled_members_are_printed():
    launch = CrystalLaunch.slow(BEAM) + _external() + _sampled()
    assert repr(launch) == "CrystalLaunch(members=slow + external + sampled)"
    text = str(launch)
    assert "member 1: from outside at" in text
    assert "member 2: sampled fields" in text


def _record(angle=(0.0, 0.0), polarisation: object = "p", azimuth=None) -> str:
    """The text of an external launch's record, which shows the sign of a zero."""
    return json.dumps(serialise(_external(angle, polarisation, azimuth=azimuth)))


@pytest.mark.parametrize(
    ("one", "other"),
    [
        ({}, {"angle": 0.0, "azimuth": 0.0}),
        ({}, {"angle": 0.0, "azimuth": -0.0}),
        ({}, {"angle": 0.0, "azimuth": 2 * math.pi}),
        ({}, {"angle": -0.0, "azimuth": 0.0}),
        (
            {"angle": 0.0, "azimuth": math.pi},
            {"angle": 0.0, "azimuth": -math.pi},
        ),
        ({"angle": 0.1, "azimuth": math.pi}, {"angle": 0.1, "azimuth": -math.pi}),
        ({"polarisation": (1.0, 0.0)}, {"polarisation": (1.0, -0.0)}),
        ({"polarisation": (1.0, 0.0)}, {"polarisation": (1.0, np.conj(0j))}),
        (
            {"polarisation": (1j, 1.0)},
            {"polarisation": (complex(-0.0, 1.0), complex(1.0, -0.0))},
        ),
    ],
)
def test_one_external_launch_has_one_record(one, other):
    # The record is the run's resume key (SEP 62 section 6.6).
    assert _record(**one) == _record(**other)


@pytest.mark.parametrize("azimuth", [math.pi, -math.pi, math.pi / 2])
def test_azimuths_that_turn_the_field_have_their_own_records(azimuth):
    # Half a turn flips the sign of s and p: it is not reduced away.
    normal = _record(angle=0.0, azimuth=0.0)
    assert _record(angle=0.0, azimuth=azimuth) != normal


def test_the_record_of_an_external_launch():
    stored = cast(
        "dict[str, list[dict[str, object]]]",
        serialise(_external(angle=0.0, azimuth=-math.pi, polarisation="s")),
    )
    member = stored["members"][0]
    assert member["external"] == {
        "__class__": "solprop.crystal.launch.ExternalBeam",
        "angle": [0.0, 0.0],
        "polarisation": "s",
        "azimuth": math.pi,
    }
    assert (member["label"], member["jones"], member["sampled"]) == (None, None, None)


def test_a_small_tilt_keeps_its_plane_of_incidence():
    # The zero rule is relative to sin(angle): a tiny angle, and a small share of
    # an ordinary one, survive. 1e-12 relative: rounding of the elementary functions.
    theta_x, theta_y = _outside(_external(angle=5e-15, azimuth=0.15)).angle
    assert theta_x == pytest.approx(5e-15 * math.cos(0.15), rel=1e-12, abs=0.0)
    assert theta_y == pytest.approx(5e-15 * math.sin(0.15), rel=1e-12, abs=0.0)
    theta_y = _outside(_external(angle=0.1, azimuth=1e-12)).angle[1]
    assert theta_y == pytest.approx(math.sin(0.1) * 1e-12, rel=1e-12, abs=0.0)
    for azimuth, axis in ((math.pi / 2, 0), (math.pi, 1)):
        assert _outside(_external(angle=5e-15, azimuth=azimuth)).angle[axis] == 0.0


@pytest.mark.parametrize("azimuth", [0.0, 0.7])
def test_a_grazing_angle_is_refused_by_the_angle_given(azimuth):
    # sin(pi/2 - 1e-8) rounds to 1, so the tilts formed name no direction.
    angle = math.pi / 2 - 1e-8
    with pytest.raises(CrystalError, match=f"angle={angle!r} with azimuth={azimuth!r}"):
        _external(angle=angle, azimuth=azimuth)


def test_an_angle_held_in_a_zero_dimensional_array_is_one_angle():
    crossing = _outside(_external(angle=np.array(0.1), azimuth=0.0))
    assert crossing == _crossing((math.asin(math.sin(0.1)), 0.0), "p")


def test_a_deep_copy_of_a_sampled_launch_stays_read_only():
    launch = _sampled()
    for held in (_held(copy.deepcopy(launch)), _held(copy.copy(launch))):
        assert not held.samples.flags.writeable
        assert held.digest == _held(launch).digest
