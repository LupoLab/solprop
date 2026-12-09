# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Previews: the mode set and the input pulse, before the run (SEP 41, S18)."""

import warnings
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest

from solprop.exceptions import ToolsError
from solprop.modes.base import (
    BETA2_RELATIVE_STEP,
    BETA3_RELATIVE_STEP,
    beta1,
    beta2,
    beta3,
    zdw,
)
from solprop.recipe import Recipe, RecipeError
from solprop.recipe.preview import _phase_matching, _pump, _spread, _support
from solprop.stats.evaluation import _zdw_or_nan
from solprop.tools import (
    lambda_rdw_all,
    nonlinear_coefficient,
    phase_mismatch,
    pulse_peak_power,
)
from solprop.tools.waveguide import _fill_n2


@pytest.fixture(autouse=True)
def _quiet():
    """Ignore the warnings the examples' builds give by design."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def test_the_mode_preview_is_the_run_s_mode_set_at_the_launch():
    recipe = Recipe.example("rdw")
    preview = recipe.modes()
    simulation = recipe.build()
    assert preview.z == 0.0
    assert [mode.label for mode in preview.modes] == [
        mode.channel_label.display_label for mode in simulation.modes
    ]
    first = simulation.modes[0]
    assert np.array_equal(preview.modes[0].beta2, beta2(first, preview.omega))
    limits = (
        2 * np.pi * 299_792_458.0 / preview.omega[-1],
        2 * np.pi * 299_792_458.0 / preview.omega[0],
    )
    assert preview.modes[0].zdw == pytest.approx(zdw(first, wavelength_limits=limits))
    assert np.all(np.diff(preview.omega) > 0)
    assert preview.modes[0].aeff > preview.modes[1].aeff


def test_the_mode_preview_carries_the_index_the_dispersion_and_gamma():
    recipe = Recipe.example("rdw")
    preview = recipe.modes()
    simulation = recipe.build()
    first, omega = simulation.modes[0], preview.omega
    mode = preview.modes[0]
    assert np.array_equal(mode.beta1, beta1(first, omega))
    assert np.array_equal(mode.beta3, beta3(first, omega))
    assert np.array_equal(mode.neff_minus_one, np.real(first.neff_minus_one(omega)))
    index = mode.beta * 299_792_458.0 / omega  # beta = omega Re(n_eff) / c
    assert mode.neff_minus_one == pytest.approx(index - 1.0, abs=1e-12)
    carrier = simulation.grid.reference_wavelength
    n2, _ = _fill_n2(getattr(first, "mixture"), carrier)  # noqa: B009 - not on Mode
    wavelengths = 2 * np.pi * 299_792_458.0 / omega[[0, -1]]
    expected = [nonlinear_coefficient(first, n2, w) for w in wavelengths]
    assert mode.gamma is not None
    assert mode.gamma[[0, -1]] == pytest.approx(expected, rel=1e-12)


def test_a_mode_without_a_fill_or_kerr_data_has_no_gamma(monkeypatch):
    assert all(
        mode.gamma is None for mode in Recipe.example("planar_hybrid").modes().modes
    )

    def refuse(*_args):
        raise ToolsError("no Kerr data")

    monkeypatch.setattr("solprop.tools.waveguide._fill_n2", refuse)
    linear = Recipe.example("rdw").modes()
    assert linear.modes[0].gamma is None
    # Without the fill's Kerr data the phase matching is the linear condition.
    assert not linear.nonlinear and linear.modes[0].phase_mismatch is not None


def test_the_mode_preview_is_taken_where_asked():
    recipe = Recipe.example("rdw")  # a pressure gradient: the modes change along z
    entrance, exit_ = recipe.modes(), recipe.modes(z=1.5)
    assert exit_.z == 1.5
    assert not np.array_equal(entrance.modes[0].beta, exit_.modes[0].beta)


def test_a_route_without_modes_has_no_mode_preview():
    with pytest.raises(RecipeError, match="builds no mode set"):
        Recipe.example("cartesian_beam").modes()


def test_the_gnlse_s_mode_is_its_specified_one():
    recipe = Recipe.example("soliton")
    (mode,) = recipe.modes().modes
    assert mode.gamma is None  # no fill
    beta2_given = -0.01183e-24  # ps^2/m, the recipe's
    assert mode.beta2 == pytest.approx(beta2_given, rel=1e-9)
    # Phase-matched with the recipe's own gamma; a pure beta2 has no wave to match.
    assert recipe.modes().nonlinear and mode.rdw == ()
    # A mode with no fill, and no gamma given: no coefficient, the linear condition.
    unfilled = recipe.build().modes[0]
    pulse = {"wavelength": 8e-7, "fwhm": 1e-14, "energy": 1e-6, "shape": "sech"}
    assert _pump(pulse, unfilled) == (8e-7, {})


@pytest.mark.parametrize(
    ("name", "energy", "peak_power"),
    [("rdw", 275e-6, None), ("soliton", None, 96.79090909090908)],
)
def test_the_input_preview_carries_the_recipe_s_pulse(name, energy, peak_power):
    preview = Recipe.example(name).preview_input()
    if energy is not None:
        assert preview.energy == pytest.approx(energy, rel=1e-4)
    if peak_power is not None:
        assert preview.peak_power == pytest.approx(peak_power, rel=1e-6)
    assert preview.time.shape == preview.power.shape


def test_the_input_preview_has_no_noise_and_draws_nothing():
    recipe = Recipe.example("rdw")
    first, second = recipe.preview_input(), recipe.preview_input()
    assert np.array_equal(first.power, second.power)
    document = recipe.to_dict()
    document["build"]["noise"] = "none"
    document["build"].pop("seed", None)
    quiet = Recipe.from_dict(document).preview_input()
    assert np.array_equal(first.spectrum, quiet.spectrum)


def test_a_preview_solves_the_pins_first():
    document = Recipe.example("soliton_self_compression").to_dict()
    del document["build"]["energy"]
    document["pins"] = {"energy": {"target": "soliton_order", "order": 4}}
    recipe = Recipe.from_dict(document)
    solved = recipe.resolve().get("energy")
    assert isinstance(solved, float)
    assert recipe.preview_input().energy == pytest.approx(solved, rel=1e-4)


def test_a_mode_without_a_zero_in_the_band_has_none():
    document = Recipe.example("rdw").to_dict()
    document["build"]["wavelength_limits"] = ["700 nm", "900 nm"]
    preview = Recipe.from_dict(document).modes()
    assert preview.modes[0].zdw is None


def _krypton_capillary():
    """A krypton capillary whose band reaches its own zero at 108.9 nm."""
    document = Recipe.example("rdw").to_dict()
    document["build"].update(
        radius="14 um",
        gas="Kr",
        pressure="15 bar",
        wavelength_limits=["100 nm", "2000 nm"],
        modes=1,
    )
    return document


def _silica_strand():
    """A 0.6 um silica strand in air, with zeros at 588.3 and 1496.9 nm in band."""
    document = Recipe.example("step_index_fibre").to_dict()
    document["build"].update(
        fibre={
            "type": "StepIndexMode",
            "radius": "0.6 um",
            "profile_wavelength": "800 nm",
        },
        wavelength="800 nm",
        wavelength_limits=["450 nm", "1600 nm"],
        trange="0.5 ps",
    )
    return document


@pytest.mark.parametrize(
    "document",
    [
        pytest.param(_krypton_capillary, marks=pytest.mark.medium),
        # A step-index fibre is solved point by point: a minute under the type hooks.
        pytest.param(_silica_strand, marks=pytest.mark.slow),
    ],
)
def test_the_mode_preview_shows_the_zero_the_statistic_records(document):
    """Of several zeros in the band, the one nearest the reference, as a run records."""
    recipe = Recipe.from_dict(document())
    preview = recipe.modes()
    simulation = recipe.build()
    recorded = _zdw_or_nan(list(simulation.modes), 0.0, simulation.grid)
    assert preview.modes[0].zdw is not None
    # The preview's window ends at the outermost in-band bins, the statistic's at the
    # band's limits: other brackets, each stopping on the noise of the differenced
    # beta2 (5e-9, BETA2_RELATIVE_STEP).
    assert preview.modes[0].zdw == pytest.approx(recorded[0], rel=1e-8)


def test_each_mode_is_phase_matched_to_the_launch_soliton():
    recipe = Recipe.example("rdw")
    preview = recipe.modes()
    simulation = recipe.build()
    keywords = recipe.resolve().keywords()
    soliton, omega, pump = simulation.modes[0], preview.omega, 800e-9
    energy, fwhm = keywords["energy"], keywords["fwhm"]
    assert isinstance(energy, float) and isinstance(fwhm, float)
    assert preview.pump == pump and preview.nonlinear
    n2, _ = _fill_n2(getattr(soliton, "mixture"), pump)  # noqa: B009 - not on Mode
    pulse = {
        "peak_power": pulse_peak_power(energy, fwhm, "gauss"),
        "gamma": nonlinear_coefficient(soliton, n2, pump),
        "fwhm": fwhm,
        "shape": "gauss",  # the route's default
    }
    window = (2 * np.pi * 299_792_458.0 / omega[-1], 0.9 * pump)
    for built, mode in zip(simulation.modes, preview.modes, strict=True):
        expected = phase_mismatch(built, omega, pump, soliton_mode=soliton, **pulse)
        assert mode.phase_mismatch == pytest.approx(expected, rel=1e-6)
        roots = lambda_rdw_all(
            built, pump, soliton_mode=soliton, wavelength_limits=window, **pulse
        )
        assert mode.rdw == pytest.approx(roots, rel=1e-9)
    # The intermodal wave in the second mode is bluer than the launch mode's own.
    assert 0 < preview.modes[1].rdw[0] < preview.modes[0].rdw[0] < pump


def test_a_band_short_of_the_window_has_no_phase_matched_wave():
    document = Recipe.example("rdw").to_dict()
    document["build"]["wavelength_limits"] = ["750 nm", "900 nm"]
    mode = Recipe.from_dict(document).modes().modes[0]
    assert mode.rdw == () and mode.phase_mismatch is not None


def test_without_a_pump_there_is_no_phase_matching(monkeypatch):
    mode = Recipe.example("rdw").build().modes[0]
    assert _pump({"wavelength": None}, mode) == (None, {})
    assert _pump({"wavelength": 8e-7}, mode) == (8e-7, {})  # no width: linear
    omega = np.linspace(2e15, 4e15, 8)
    nothing = (None, ())
    assert (
        _phase_matching(
            mode, mode, omega, z=0.0, pump=None, pulse={}, limits=(1e-7, 1e-6)
        )
        == nothing
    )

    def refuse(*_args, **_kwargs):
        raise ToolsError("outside the band")

    monkeypatch.setattr("solprop.tools.phase_mismatch", refuse)
    assert (
        _phase_matching(
            mode, mode, omega, z=0.0, pump=8e-7, pulse={}, limits=(1e-7, 1e-6)
        )
        == nothing
    )


def test_a_pump_in_normal_dispersion_is_phase_matched_linearly():
    preview = Recipe.example("hollow_rectangular").modes()  # beta2 > 0 at 800 nm
    assert preview.modes[0].beta2[np.argmin(abs(preview.omega - 2.355e15))] > 0
    assert not preview.nonlinear and preview.modes[0].phase_mismatch is not None


def test_a_chirped_or_weak_pump_is_phase_matched_linearly():
    document = Recipe.example("rdw").to_dict()
    chirped = {**document, "build": {**document["build"], "phases": [0, 0, "50 fs^2"]}}
    preview = Recipe.from_dict(chirped).modes()
    assert not preview.nonlinear and preview.modes[0].phase_mismatch is not None
    # Below the soliton threshold there is no constituent to take the term from.
    weak = {**document, "build": {**document["build"], "energy": "1 nJ"}}
    preview = Recipe.from_dict(weak).modes()
    assert not preview.nonlinear and preview.modes[0].phase_mismatch is not None


def test_the_nonlinear_term_is_taken_at_the_preview_s_position():
    recipe = Recipe.example("rdw")  # a pressure gradient: the fill changes along z
    z = 0.75
    preview = recipe.modes(z=z)
    soliton = recipe.build().modes[0]
    keywords = recipe.resolve().keywords()
    energy, fwhm = keywords["energy"], keywords["fwhm"]
    assert isinstance(energy, float) and isinstance(fwhm, float)
    pump = 800e-9
    n2, _ = _fill_n2(getattr(soliton, "mixture"), pump, z)  # noqa: B009 - not on Mode
    expected = phase_mismatch(
        soliton,
        preview.omega,
        pump,
        z=z,
        peak_power=pulse_peak_power(energy, fwhm, "gauss"),
        gamma=nonlinear_coefficient(soliton, n2, pump, z=z),
        fwhm=fwhm,
        shape="gauss",
    )
    assert preview.nonlinear
    assert preview.modes[0].phase_mismatch == pytest.approx(expected, rel=1e-6)


def test_a_channel_with_a_support_is_read_over_it_and_nan_outside():
    """SEP 55: a mode declaring a ``support`` is read over the bins inside it, the
    wavelength limits cut to it; the values are put back on the band, nan outside.
    A mode over the whole band keeps its values as they are."""
    c = 299_792_458.0
    omega = np.linspace(1.0e15, 2.0e15, 11)
    limits = (2 * np.pi * c / 2.0e15, 2 * np.pi * c / 1.0e15)
    mode = cast("Any", SimpleNamespace(support=(1.25e15, 1.75e15)))
    inside, own = _support(mode, omega, limits)
    assert inside.tolist() == [False] * 3 + [True] * 5 + [False] * 3
    # The window starts where the lowest stencil point of beta3, the larger step, is
    # at the limit.
    assert own == (2 * np.pi * c / 1.75e15, 2 * np.pi * c / (1.25e15 / (1 - 0.004)))
    spread = _spread(inside, np.arange(5.0))
    assert np.all(np.isnan(spread[~inside]))
    assert spread[inside].tolist() == [0.0, 1.0, 2.0, 3.0, 4.0]
    whole, same = _support(cast("Any", SimpleNamespace()), omega, limits)
    values = np.arange(11.0)
    assert np.all(whole) and same == limits
    assert _spread(whole, values) is values


def test_the_preview_of_a_channel_with_a_limit_stays_inside_its_support():
    """SEP 55: previewing a guide whose channel has a limit inside the band reads
    beta2 and beta3 only where their stencils stay above the limit; it does not
    raise at the first bins above it, and holds nan below."""
    recipe = Recipe.example("graded_index_fibre")
    recipe.set("provider.limits", {"LP0,2": 1.75e15})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        preview = recipe.modes()
    second = preview.modes[1]
    # The limit snaps up to a knot, so the support starts at or above 1.75e15; the
    # preview is nan below one bin and finite from it on, a difference step above.
    for values in (second.beta2, second.beta3):
        finite = np.isfinite(values)
        first = int(np.argmax(finite))
        assert first > 0 and np.all(finite[first:]) and not np.any(finite[:first])
        assert preview.omega[first] * (1 - 0.004) >= 1.75e15
    assert np.all(np.isfinite(preview.modes[0].beta2))


def test_a_bin_whose_stencil_would_reach_below_a_limit_is_left_out():
    """The lowest point of the beta2 and beta3 stencils is omega (1 - h): a bin at
    limit (1 + h) would put it below the limit, one at limit / (1 - h) does not."""
    limit = 1.75e15
    step = max(BETA2_RELATIVE_STEP, BETA3_RELATIVE_STEP)
    omega = np.array([limit * (1.0 + step), limit / (1.0 - step)])
    mode = cast("Any", SimpleNamespace(support=(limit, 3e15)))
    inside, _ = _support(mode, omega, (500e-9, 2e-6))
    assert inside.tolist() == [False, True]
    assert omega[1] * (1.0 - step) >= limit
