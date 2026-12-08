# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Per-channel frequency support in the modes layer (SEP 55, phase 2).

A graded-index provider ends its valid block at the first channel it cannot certify
(:meth:`GradedIndexProvider.solve_partial`), a table carries each channel over its own
knots, and a guide built with ``cutoff="drop"`` reports where each channel begins.
The fixture is a 25 um parabolic core of contrast 0.005 with five LP0 channels over
0.6 to 1.8 um on 41 knots: LP04 starts at knot 7 and LP05 at knot 16 (V1, V3, V14 of
the SEP's section 7; V2 is ``tests/modes/test_graded_index.py``).
"""

import dataclasses
import warnings

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.interpolate import CubicSpline

from solprop.constants import C
from solprop.exceptions import ChannelSupportWarning, ModeError, NoZeroDispersionError
from solprop.modes import GradedIndexProvider, IndexMaterial, PowerLawPermittivity
from solprop.modes.base import zdw
from solprop.modes.graded_index import MAX_EXTERIOR_TAIL_FRACTION
from solprop.modes.guide import ModalGuide, ModalSampling, ProviderChannelMode
from solprop.modes.tables import (
    channel_supports,
    raised_supports,
    sample_modal_table,
    transformed_sample,
)
from solprop.modes.vector import PartialModalProvider, masked_sample

RADIUS = 25e-6
KNOTS = np.geomspace(2 * np.pi * C / 1.8e-6, 2 * np.pi * C / 0.6e-6, 41)
SUPPORTS = (0, 0, 0, 7, 16)
FIELDS = ("electric", "magnetic", "generator", "flux_metric", "boundary_residual")


def _sampling(guide: ModalGuide) -> ModalSampling:
    assert guide.sampling is not None
    return guide.sampling


def _channels(guide: ModalGuide) -> list[ProviderChannelMode]:
    modes = list(guide.mode_collection)
    assert all(isinstance(one, ProviderChannelMode) for one in modes)
    return [one for one in modes if isinstance(one, ProviderChannelMode)]


def _provider(count: int = 5) -> GradedIndexProvider:
    return GradedIndexProvider(
        permittivity=PowerLawPermittivity(IndexMaterial(1.45), 0.005),
        exterior=IndexMaterial(1.45 * np.sqrt(0.99)),
        radius=RADIUS,
        family="LP",
        count=count,
        elements=16,
        extent=2.0,
    )


@pytest.fixture(scope="module")
def provider() -> GradedIndexProvider:
    return _provider()


@pytest.fixture(scope="module")
def rule(provider):
    return provider.node_rule(float(KNOTS[0]), n_r=2)


@pytest.fixture(scope="module")
def guide(provider, rule) -> ModalGuide:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ChannelSupportWarning)
        return ModalGuide.from_provider(provider, KNOTS, nodes=rule)


@pytest.fixture(scope="module")
def table(provider, rule):
    return sample_modal_table(provider, KNOTS, np.array([0.0]), rule, partial=True)


# ------------------------------------------------------------------ the provider


def test_the_partial_solve_is_the_strict_one_where_every_channel_is_bound(
    provider, rule
):
    assert isinstance(provider, PartialModalProvider)
    omega = float(KNOTS[-1])
    strict = provider.solve(omega, 0.0, nodes=rule)
    partial = provider.solve_partial(omega, 0.0, nodes=rule)
    assert np.all(partial.valid)
    for name in (*FIELDS, "reciprocal_gram", "backward_electric"):
        assert np.array_equal(getattr(strict, name), getattr(partial, name)), name


def test_the_partial_solve_ends_the_valid_block_at_the_first_failing_channel(
    provider, rule
):
    omega = float(KNOTS[SUPPORTS[-1] - 1])
    with pytest.raises(ModeError):
        provider.solve(omega, 0.0, nodes=rule)
    sample = provider.solve_partial(omega, 0.0, nodes=rule)
    assert sample.valid.tolist() == [True, True, True, True, False]
    # The present channels are the strict solve of the four-channel sector.
    four = _provider(4).solve(omega, 0.0, nodes=rule)
    assert np.array_equal(sample.electric[..., :4], four.electric)
    assert np.array_equal(sample.generator[:4, :4], four.generator)
    # An absent channel holds no physics, and the metric keeps it positive definite.
    assert not np.any(sample.electric[..., 4]) and not np.any(sample.magnetic[..., 4])
    assert not np.any(sample.generator[4]) and not np.any(sample.generator[:, 4])
    assert sample.flux_metric[4, 4] == 1.0 and sample.boundary_residual[4] == 0.0


def test_the_rule_certifies_the_bound_channels_and_the_tail_is_nan_beyond(provider):
    omega = float(KNOTS[0])
    tails = provider.tail_bound(omega, outer_radius=2.0 * RADIUS)
    assert np.all(np.isfinite(tails[:3])) and np.all(np.isnan(tails[3:]))
    assert np.all(tails[:3] <= MAX_EXTERIOR_TAIL_FRACTION)
    identity = provider.node_rule(omega, n_r=2).identity
    assert identity["certified_channels"] == ["LP0,1", "LP0,2", "LP0,3"]
    assert identity["tail_power_bound"] == [float(one) for one in tails[:3]]
    # The first channel is the one a rule cannot do without.
    single = _provider(1)
    with pytest.raises(ModeError):
        single.node_rule(2 * np.pi * C / 40e-6, n_r=2)


# ------------------------------------------------------------- the sample record


def test_an_absent_channel_holding_physics_is_refused(provider, rule):
    sample = provider.solve(float(KNOTS[-1]), 0.0, nodes=rule)
    absent = np.array([True, True, True, True, False])
    masked = masked_sample(sample, absent)
    assert masked.valid.tolist() == absent.tolist()
    assert np.array_equal(masked.electric[..., :4], sample.electric[..., :4])
    with pytest.raises(ModeError, match="holds no physics"):
        dataclasses.replace(masked, electric=sample.electric)
    with pytest.raises(ModeError, match="holds no physics"):
        dataclasses.replace(masked, flux_metric=sample.flux_metric)


def test_a_change_of_coordinates_may_not_touch_an_absent_channel(provider, rule):
    sample = provider.solve_partial(float(KNOTS[0]), 0.0, nodes=rule)
    swap = np.eye(5, dtype=complex)[:, [0, 1, 2, 4, 3]]
    with pytest.raises(ModeError, match="absent channel"):
        transformed_sample(sample, swap, gauge_id="swapped")
    phase = np.diag(np.exp(1j * np.array([0.3, 0.0, 0.0, 0.0, 0.0])))
    turned = transformed_sample(sample, phase, gauge_id="phased")
    assert np.array_equal(turned.valid, sample.valid)
    assert turned.boundary_residual[4] == 0.0


def test_a_support_is_one_run_of_four_knots_reaching_the_top():
    valid = np.ones((8, 3), dtype=bool)
    valid[:3, 2] = False
    assert channel_supports(valid) == (0, 0, 3)
    gap = valid.copy()
    gap[5, 1] = False
    with pytest.raises(ModeError, match="LP0,2 is valid at knots that are not one"):
        channel_supports(gap, labels=["LP0,1", "LP0,2", "LP0,3"])
    short = valid.copy()
    short[:5, 2] = False
    with pytest.raises(ModeError, match="only 3 frequency knots"):
        channel_supports(short)
    top = valid.copy()
    top[-1, 0] = False
    with pytest.raises(ModeError, match="reaching the top"):
        channel_supports(top)


# --------------------------------------------------------------------- the table


def test_a_table_with_full_supports_is_the_same_under_either_solve():
    """V1, the tables: no partial channel, today's joint spline, bit for bit."""
    provider = _provider(3)
    rule = provider.node_rule(float(KNOTS[0]), n_r=2)
    strict = sample_modal_table(provider, KNOTS, np.array([0.0]), rule)
    partial = sample_modal_table(provider, KNOTS, np.array([0.0]), rule, partial=True)
    assert partial.supports == (0, 0, 0) and not partial.partial
    for omega in (float(KNOTS[3]), float(np.mean(KNOTS[10:12]))):
        left, right = strict.evaluate(omega, 0.0), partial.evaluate(omega, 0.0)
        for name in (*FIELDS, "reciprocal_gram"):
            assert np.array_equal(getattr(left, name), getattr(right, name)), name


def test_a_partial_table_interpolates_each_channel_over_its_own_knots(table):
    assert table.supports == SUPPORTS
    assert_allclose(table.limits, KNOTS[list(SUPPORTS)], rtol=0, atol=0)
    # No ringing: LP05 between its knots is the cubic through its own knots alone.
    start = SUPPORTS[-1]
    alone = CubicSpline(
        KNOTS[start:],
        np.array([sample.electric[..., 4] for sample in table.samples[0][start:]]),
        axis=0,
    )
    omega = float(np.mean(KNOTS[start : start + 2]))
    assert np.array_equal(table.evaluate(omega, 0.0).electric[..., 4], alone(omega))
    # Below its limit the channel is absent: zero fields, the identity's metric.
    below = table.evaluate(float(np.mean(KNOTS[start - 2 : start])), 0.0)
    assert below.valid.tolist() == [True, True, True, True, False]
    assert not np.any(below.electric[..., 4]) and below.flux_metric[4, 4] == 1.0
    band = np.array([KNOTS[start - 1], KNOTS[start]])
    electric, _ = table.evaluate_band(band, 0.0)
    assert not np.any(electric[0, ..., 4]) and np.any(electric[1, ..., 4])
    assert table.channel_valid(band)[:, 4].tolist() == [False, True]


def test_a_raised_support_is_masked_and_never_lowered(table):
    raised = raised_supports(table, (0, 0, 0, 7, 20))
    assert raised.supports == (0, 0, 0, 7, 20)
    assert not np.any(raised.samples[0][19].electric[..., 4])
    assert np.array_equal(
        raised.samples[0][20].electric[..., 4], table.samples[0][20].electric[..., 4]
    )
    with pytest.raises(ModeError, match="may only be raised"):
        raised_supports(table, (0, 0, 0, 6, 16))


def test_a_partial_table_refuses_a_second_position(provider, rule):
    with pytest.raises(ModeError, match="several positions"):
        sample_modal_table(
            provider, KNOTS, np.linspace(0.0, 1.0, 4), rule, partial=True
        )


# --------------------------------------------------------------------- the guide


def test_a_guide_that_drops_a_channel_warns_and_reports_its_limit(provider, rule):
    with pytest.warns(ChannelSupportWarning, match="LP0,4 below .*LP0,5 below"):
        guide = ModalGuide.from_provider(provider, KNOTS, nodes=rule)
    assert _sampling(guide).supports == SUPPORTS
    identity = _sampling(guide).identity
    assert identity["cutoff"] == "drop" and identity["limits"] == {}
    assert identity["supports"] == [float(KNOTS[one]) for one in SUPPORTS]
    for mode, start in zip(_channels(guide), SUPPORTS, strict=True):
        assert mode.support == (float(KNOTS[start]), float(KNOTS[-1]))
    assert "LP0,5" in str(guide) and "Gram defect" in str(guide)


def test_a_guide_with_full_supports_does_not_warn(rule):
    provider = _provider(3)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ChannelSupportWarning)
        ModalGuide.from_provider(provider, KNOTS, nodes=rule)


def test_the_limit_report_is_the_direct_evaluation(provider, guide):
    """V14: each limit's tail fraction and Gram defect, against direct evaluation."""
    table = sample_modal_table(
        provider, KNOTS, np.array([0.0]), _sampling(guide).nodes, partial=True
    )
    for channel, limit in enumerate(_sampling(guide).limit_report):
        assert limit.knot == SUPPORTS[channel]
        assert limit.omega == float(KNOTS[limit.knot])
        tails = provider.tail_bound(limit.omega, outer_radius=2.0 * RADIUS)
        assert limit.tail_fraction == float(tails[channel])
        # The defect over the first gap, sampled four times as densely: the report's
        # seventeen points sit on this grid, so it can only be smaller, and the
        # interpolated Gram is smooth enough across a gap to keep it within 1 %.
        dense = np.linspace(limit.omega, float(KNOTS[limit.knot + 1]), 65)
        direct = max(
            float(
                np.linalg.norm(
                    (table.flux_metric(float(one), 0.0) - np.eye(5))[:, channel]
                )
            )
            for one in dense
        )
        assert direct * (1 - 1e-2) <= limit.gram_defect <= direct * (1 + 1e-12)


def test_a_partial_channel_s_held_out_profile_is_within_the_guide_s_budget(
    provider, guide
):
    """V3: LP05's field in its first knot gaps, against fresh solves."""
    table = sample_modal_table(
        provider, KNOTS, np.array([0.0]), _sampling(guide).nodes, partial=True
    )
    start = SUPPORTS[-1]
    for gap in range(start, start + 3):
        omega = float(np.mean(KNOTS[gap : gap + 2]))
        interpolated = table.evaluate(omega, 0.0).electric[..., 4]
        solved = provider.solve(omega, 0.0, nodes=_sampling(guide).nodes).electric[
            ..., 4
        ]
        # The solve's sign convention is the table's at its first knot, and tracking
        # keeps the overlap positive: the phase is the same.
        defect = float(np.max(np.abs(interpolated - solved)) / np.max(np.abs(solved)))
        assert defect <= _sampling(guide).profile_error


def test_refuse_turns_the_partial_guide_back_into_the_provider_s_refusal(
    provider, rule
):
    with pytest.raises(ModeError, match="below cutoff"):
        ModalGuide.from_provider(provider, KNOTS, nodes=rule, cutoff="refuse")


def test_a_raised_limit_snaps_to_a_knot_and_is_recorded(rule):
    provider = _provider(3)
    asked = float(0.5 * (KNOTS[12] + KNOTS[13]))
    with pytest.warns(ChannelSupportWarning, match="LP0,3"):
        guide = ModalGuide.from_provider(
            provider, KNOTS, nodes=rule, limits={"LP0,3": asked}
        )
    assert _sampling(guide).supports == (0, 0, 13)
    assert _sampling(guide).identity["limits"] == {"LP0,3": asked}
    labels = {mode.label.display_label: mode.label for mode in _channels(guide)}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ChannelSupportWarning)
        by_label = ModalGuide.from_provider(
            provider, KNOTS, nodes=rule, limits={labels["LP0,3"]: asked}
        )
    assert _sampling(by_label).supports == (0, 0, 13)


@pytest.mark.parametrize(
    ("limits", "message"),
    [
        ({"LP0,1": KNOTS[5]}, "sets the run's frame"),
        ({"LP0,9": KNOTS[5]}, "not one of this guide's channels"),
        ({"LP0,3": KNOTS[-2]}, "a cubic needs 4"),
        ({"LP0,3": -1.0}, "positive frequency"),
    ],
)
def test_a_limit_the_guide_cannot_carry_is_refused_by_name(rule, limits, message):
    with pytest.raises(ModeError, match=message):
        ModalGuide.from_provider(_provider(3), KNOTS, nodes=rule, limits=limits)


def test_a_limit_below_the_provider_s_own_is_refused(provider, rule):
    with pytest.raises(ModeError, match="below the provider's own"):
        ModalGuide.from_provider(
            provider, KNOTS, nodes=rule, limits={"LP0,5": float(KNOTS[10])}
        )


def test_a_partial_channel_in_a_degenerate_block_is_refused(provider, rule):
    with pytest.raises(ModeError, match="degenerate block"):
        ModalGuide.from_provider(
            provider, KNOTS, nodes=rule, degenerate_blocks=((3, 4),)
        )


def test_a_rule_short_of_a_channel_is_refused_when_nothing_is_dropped():
    """Under "refuse" a rule that certifies fewer than every channel is refused by
    the provider's own name, even where every knot is above the channel's limit."""
    provider = _provider(5)
    rule = provider.node_rule(float(KNOTS[0]), n_r=2)
    upper = KNOTS[SUPPORTS[-1] :]
    with pytest.raises(ModeError, match=r"below cutoff|matching radius"):
        ModalGuide.from_provider(provider, upper, nodes=rule, cutoff="refuse")
    # Under "drop" the same rule serves: each other channel's certificate is taken
    # at its own limit.
    guide = ModalGuide.from_provider(provider, upper, nodes=rule)
    assert _sampling(guide).supports == (0,) * 5
    assert _sampling(guide).limit_report[-1].tail_fraction is not None


def test_the_zero_dispersion_search_stays_inside_a_channel_s_support(guide):
    mode = list(_channels(guide))[-1]
    lower, upper = mode.support
    try:
        found = zdw(mode, wavelength_limits=(0.6e-6, 1.8e-6))
    except NoZeroDispersionError:
        # No zero over the support is an answer; reading outside it would raise a
        # ModeError instead, which this does not catch.
        return
    assert lower <= 2 * np.pi * C / found <= upper


def test_the_route_refuses_a_partial_guide_until_it_masks_one(guide):
    """SEP 0: a feature not yet built is refused by name (phase 3 builds it)."""
    from solprop.exceptions import TranslationError  # noqa: PLC0415
    from solprop.grid import FieldGrid  # noqa: PLC0415
    from solprop.translate.general import general_modal_route  # noqa: PLC0415

    grid = FieldGrid.from_limits(1e-3, 1.0e-6, (0.7e-6, 1.6e-6), 200e-15)
    with pytest.raises(TranslationError, match="LP0,4, LP0,5 over part of its band"):
        general_modal_route(guide, grid, z_max=1e-3, omega_reference=grid.omega0)


def test_a_limit_given_twice_is_refused(provider):
    labels = provider.channel_labels
    with pytest.raises(ModeError, match="given twice"):
        ModalGuide.from_provider(
            provider,
            KNOTS,
            limits={labels[4]: KNOTS[20], labels[4].display_label: KNOTS[22]},
        )


def test_a_present_channel_s_area_is_solved_where_a_higher_one_is_absent(guide):
    """A partial guide's lower channel is solved with the channels present there."""
    channels = _channels(guide)
    below = float(KNOTS[2])
    assert below < channels[-1].support[0]
    area = channels[0].solved_area(below)
    assert np.isfinite(area) and area > 0.0
    with pytest.raises(ModeError, match="not certified"):
        channels[-1].solved_area(below)
