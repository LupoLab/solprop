# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The design check of a requested collar (SEP 40 section 4.4, Part II's witnesses).

The scaled suite case is the full case with its lengths scaled paraxially by 1/8, so
its returned energies are the full case's: the direct check reads 8.91e-7, 6.88e-9,
1.24e-10 and 2.74e-12 at f = 1, 1.5, 2 and 2.6 on one frequency, and first passes the
4e-8 budget near f = 1.3.
"""

import dataclasses
import math
import warnings
from typing import cast

import numpy as np
import pytest

from solprop.boundaries import SpatialAbsorber
from solprop.constants import C
from solprop.driver import Simulation
from solprop.exceptions import BoundaryWarning, DriverError, TranslationError
from solprop.grid import EnvelopeGrid, FieldGrid, FreeGrid, LineGrid, RadialGrid
from solprop.linear import Frame
from solprop.modes import PlanarGrid, SlabMode
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.spatial import SpatialDispersion, SpatialMedium
from solprop.translate.collar_check import (
    BUDGET,
    REFINED_BUDGET,
    _periodic_return,
    _radial_return,
    design_check,
)
from solprop.translate.routes import transverse_of
from solprop.translate.transverse import (
    _relaunched,
    _trial_grid,
    checked_design,
    resolve_transverse,
)
from test_transverse_resolution import LENGTH, W0, suite


@pytest.mark.parametrize(
    ("fraction", "alpha0", "expected"),
    [(1.0, 698.5, 8.91e-7), (1.5, 436.0, 6.88e-9), (2.0, 318.4, 1.24e-10)],
)
def test_the_radial_check_reproduces_the_phase_0_estimates(
    fraction: float, alpha0: float, expected: float
) -> None:
    # Part II: the full suite case at 800 nm, the strengths designed on the requested
    # band; within 10 % (the phase-0 reference's quadrature floor is 5e-13).
    spacing, radius, waist = 4.6875e-6, 300e-6, 100e-6
    space = RadialGrid(
        radius, round(radius * (1 + fraction) / spacing), collar_fraction=fraction
    )
    rate = alpha0 * (1 - np.asarray(space.window))
    hankel = space.hankel
    forward = (
        hankel.forward_scale * (hankel.j1[:, None] / hankel.j1[None, :]) * hankel.matrix
    )
    launch = (forward @ np.exp(-((np.asarray(space.r) / waist) ** 2))).astype(complex)
    planes = np.linspace(0, 0.08, 9)[1:]
    difference, energy = _radial_return(
        space, rate, launch, 2 * math.pi / 800e-9, planes, 8 * radius
    )
    assert float(np.max(difference)) / energy == pytest.approx(expected, rel=0.1)


def test_the_linear_witnesses_read_their_truth() -> None:
    # Part II: a linear Gaussian, R 150 um, spacing 3 um, 2 cm, f 0.9, alpha0 6880,
    # waists 10 and 15 um: the direct check over the truth 5.25 and 6.70 (x 1e-4).
    radius, fraction, alpha0 = 150e-6, 0.9, 6880.0
    space = RadialGrid(
        radius, round(radius * (1 + fraction) / 3e-6), collar_fraction=fraction
    )
    rate = alpha0 * (1 - np.asarray(space.window))
    hankel = space.hankel
    forward = (
        hankel.forward_scale * (hankel.j1[:, None] / hankel.j1[None, :]) * hankel.matrix
    )
    for waist, truth in ((10e-6, 5.25e-4), (15e-6, 6.70e-4)):
        launch = (forward @ np.exp(-((np.asarray(space.r) / waist) ** 2))).astype(
            complex
        )
        difference, energy = _radial_return(
            space,
            rate,
            launch,
            2 * math.pi / 800e-9,
            np.linspace(0, 0.02, 65)[1:],
            8 * radius * (1 + fraction),
        )
        assert float(np.max(difference)) / energy == pytest.approx(truth, rel=0.05)


def test_the_profile_s_floor_refuses_before_the_check() -> None:
    # On the suite beam the launch-derived band has kappa_p w = 12.7 at f = 1, below
    # Planck's floor of 22.3 (section 4.3), whatever the check would say.
    with pytest.raises(TranslationError, match="floor") as caught:
        suite(1.0, SpatialAbsorber()).translate()
    assert "collar_fraction of at least 1.75" in str(caught.value)


def test_a_design_that_returns_too_much_is_refused_naming_a_fraction() -> None:
    # A declared band clears the floor at f = 1; the stronger collar returns 2.6e-6.
    with pytest.raises(TranslationError, match="design check returns") as caught:
        suite(1.0, SpatialAbsorber(kappa=2.2e5)).translate()
    message = str(caught.value)
    assert "collar_fraction=1.5" in message
    # On a slow beam a bare wall at the same size returns less, and the message says
    # so (section 4.4).
    assert "bare wall" in message


def test_a_wide_design_passes_and_records_its_check() -> None:
    design = transverse_of(suite(2.6, SpatialAbsorber()).translate().route)
    assert design is not None
    check = design.check
    assert check["status"] == "passed"
    returned = check["returned"]
    assert isinstance(returned, float)
    assert returned < 1e-9
    assert cast("int", check["planes"]) >= 64
    assert len(check["nodes"]) >= 1  # pyright: ignore[reportArgumentType]


def test_a_design_near_the_budget_is_refined() -> None:
    # f = 1.5 with kappa = 2.2e5 returns about 2.4e-8, within a factor of two of the
    # budget: the estimate is refined once and decides at 3e-8.
    design = transverse_of(suite(1.5, SpatialAbsorber(kappa=2.2e5)).translate().route)
    assert design is not None
    assert design.check["refined"] is True
    assert design.check["status"] == "passed"
    returned = design.check["returned"]
    assert isinstance(returned, float)
    assert 0.5 * BUDGET <= returned <= REFINED_BUDGET


def test_a_zero_launch_with_a_declared_band_leaves_the_check_pending() -> None:
    design = transverse_of(
        suite(2.6, SpatialAbsorber(kappa=1.2e5), energy=0.0).translate().route
    )
    assert design is not None
    assert design.check["status"] == "pending"


def test_no_check_is_run_without_a_collar() -> None:
    design = transverse_of(suite(1.0, None).translate().route)
    assert design is not None
    assert design.check == {}


def _pulse(waist: float = W0, energy: float = 1e-9) -> SpatialPulse:
    """Return the scaled suite's launch, or another waist."""
    return SpatialPulse(
        GaussianPulse(wavelength=800e-9, fwhm=30e-15, energy=energy), waist
    )


def test_a_rescaled_launch_reuses_the_verdict() -> None:
    # The check is linear and normalised by the launch's energy (section 5.2).
    parent = suite(2.6, SpatialAbsorber())
    design = transverse_of(parent.translate().route)
    child = parent.with_input(_pulse(energy=3e-9))
    assert transverse_of(child.translate().route) is design


@pytest.mark.medium
def test_a_new_launch_gets_its_own_check() -> None:
    # A narrower beam spreads beyond the band the collar was derived from: it warns,
    # and its own check decides, on the shared grid.
    parent = suite(2.6, SpatialAbsorber())
    with pytest.warns(BoundaryWarning, match="spreads beyond the band"):
        try:
            child = parent.with_input(_pulse(waist=0.6 * W0))
        except DriverError as error:
            assert "translate a new simulation" in str(error)
            return
    design = transverse_of(child.translate().route)
    assert design is not None
    assert design.check["status"] == "passed"
    assert design.check is not transverse_of(parent.translate().route).check  # pyright: ignore[reportOptionalMemberAccess]


def test_a_chain_of_launches_is_held_to_the_collar_s_own_band() -> None:
    # The collar was made for the first launch: a second narrow one spreads beyond it
    # as the first did, and the first launch again does not.
    run = suite(2.6, SpatialAbsorber())
    for waist in (0.8 * W0, 0.82 * W0):
        with pytest.warns(BoundaryWarning, match="spreads beyond the band"):
            run = run.with_input(_pulse(waist=waist))
    with warnings.catch_warnings():
        warnings.simplefilter("error", BoundaryWarning)
        run.with_input(_pulse())


def test_the_ramp_s_share_is_the_new_launch_s() -> None:
    # Without a collar too, as a fresh translation of the launch records it.
    parent = suite(1.0, None)
    launched = parent.with_input(_pulse(waist=0.08 * W0))
    child = launched.metadata().transverse
    before = parent.metadata().transverse
    assert child is not None and before is not None
    design = transverse_of(parent.translate().route)
    assert design is not None
    space = cast("RadialGrid", parent.spatial_grid)
    field0 = np.asarray(launched.translate().initial.field0)
    band = parent.grid.inband_mask & parent.grid.active_mask
    power = space.spectral_weights * np.sum(np.abs(field0[..., band]) ** 2, axis=(1, 2))
    share = np.sum(power[design.ramp_rate > 0.0]) / np.sum(power)
    assert cast("dict[str, float]", child["notes"])["ramp_band_share"] == pytest.approx(
        share,
        rel=1e-12,  # the rounding of the sums
    )
    assert share > cast("dict[str, float]", before["notes"])["ramp_band_share"]


def test_a_pending_check_runs_on_the_launch_it_is_given() -> None:
    # A coupled child is translated before its launch exists (section 5.2): it cannot
    # start pending, and with_input checks the launch it is given.
    child = suite(2.6, SpatialAbsorber(kappa=1.2e5), energy=0.0)
    with pytest.raises(DriverError, match="has not been checked"):
        child.run(progress="none")
    launched = child.with_input(_pulse())
    design = transverse_of(launched.translate().route)
    assert design is not None
    assert design.check["status"] == "passed"


def _periodic(kind: str) -> Simulation:
    """Return a small periodic run with room for a collar, a 20 um beam on 10 um."""
    from capability_routes import (  # noqa: PLC0415
        SPATIAL_GRID,
        _argon,
        _spatial_settings,
    )

    medium, responses = _argon()
    pulse = SpatialPulse(
        GaussianPulse(wavelength=800e-9, fwhm=30e-15, energy=3e-9), 20e-6
    )
    if kind == "planar":
        from solprop.modes import PlanarGrid, SlabMode  # noqa: PLC0415
        from solprop.pulses import PlanarPulse  # noqa: PLC0415

        modes = [SlabMode(63.5e-6, "Ar", 1.0, order=p) for p in (1, 3)]
        return Simulation.from_planar(
            EnvelopeGrid.from_limits(2e-4, 800e-9, (650e-9, 1000e-9), 600e-15),
            PlanarGrid(modes, 1e-4, 40, collar_fraction=1.0),
            responses,
            PlanarPulse(
                GaussianPulse(wavelength=800e-9, fwhm=100e-15, energy=1e-3),
                20e-6,
                waist_x=0.735 * 63.5e-6,
            ),
            settings=dataclasses.replace(_spatial_settings(), spatial_absorber=None),
            spatial_absorber=SpatialAbsorber(kappa=2.5e5),
        )
    space = (
        LineGrid(1e-4, 40, collar_fraction=1.0)
        if kind == "line"
        else FreeGrid(1e-4, 40, 1e-4, 40, collar_fraction=1.0)
    )
    return Simulation.from_free(
        SPATIAL_GRID,
        space,
        medium,
        responses,
        pulse,
        settings=dataclasses.replace(_spatial_settings(), spatial_absorber=None),
        noise=None,
        spatial_absorber=SpatialAbsorber(kappa=2.5e5),
    )


@pytest.mark.parametrize("kind", ["cartesian", "line", "planar"])
def test_the_periodic_check_runs_on_every_periodic_route(kind: str) -> None:
    # The Strang march (section 4.4): a design either passes with its check recorded,
    # or is refused by the check by name; nothing else.
    try:
        design = transverse_of(_periodic(kind).translate().route)
    except TranslationError as error:
        assert "design check" in str(error)
        return
    assert design is not None
    assert design.check["status"] in ("passed", "pending")
    assert cast("int", design.check["planes"]) >= 1


def test_the_periodic_march_absorbs_what_a_wrap_returns() -> None:
    # The linear witness on a Cartesian box (R 150 um, spacing 3 um, f 0.9, alpha0
    # 6880 1/m, 2 cm, waist 10 um): the collar returns 3.6e-4 of the launch where the
    # bare wrap returns far more; 64 Strang steps converge to 0.3 % (a phase-1
    # measurement, recorded here as a regression).
    radius, fraction = 150e-6, 0.9
    count = round(2 * radius * (1 + fraction) / 3e-6)
    space = FreeGrid(radius, count, radius, count, collar_fraction=fraction)
    x, y = np.meshgrid(space.x, space.y)
    launch = np.fft.fftn(np.exp(-(x**2 + y**2) / 10e-6**2)).reshape(-1)
    planes = np.linspace(0, 0.02, 65)[1:]
    half = 4 * radius * (1 + fraction)
    returns = []
    for alpha0 in (6880.0, 0.0):
        rate = alpha0 * (1 - np.asarray(space.window))
        difference, energy = _periodic_return(
            (np.asarray(space.x), np.asarray(space.y)),
            (radius, radius),
            rate,
            launch,
            2 * math.pi / 800e-9,
            planes,
            0.02 / 64,
            (half, half),
        )
        returns.append(float(np.max(difference)) / energy)
    collar, wrap = returns
    assert collar == pytest.approx(3.62e-4, rel=0.05)
    assert collar < 0.1 * wrap


@pytest.mark.medium
def test_a_fixed_schedule_beyond_the_collar_s_limits_is_refused() -> None:
    # Section 4.7: a fixed in-stage schedule is checked at c_x = 0.15 and at
    # alpha0 h / 2 <= 1.3; the scaled suite's f = 2.6 design allows about 1.35 mm.
    from solprop.stepper import FixedSchedule  # noqa: PLC0415

    def scheduled(step: float) -> Simulation:
        simulation = suite(2.6, SpatialAbsorber())
        simulation.settings = dataclasses.replace(
            simulation.settings,
            schedule=FixedSchedule.uniform(0.0, LENGTH, step, save_planes=[LENGTH]),
        )
        return simulation

    with pytest.raises(TranslationError, match=r"section 4\.7"):
        scheduled(LENGTH / 4).translate()
    assert transverse_of(scheduled(LENGTH / 16).translate().route) is not None


def _line(
    samples: int, length: float, waist: float, fraction: float = 1.0
) -> tuple[LineGrid, SpatialDispersion, np.ndarray]:
    """Return a line of 200 um with room, argon, and a beam over a 0.8 um band."""
    grid = FieldGrid.from_limits(length, 800e-9, (600e-9, 1.2e-6), 150e-15)
    space = LineGrid(100e-6, samples, collar_fraction=fraction)
    dispersion = SpatialDispersion(SpatialMedium("Ar", 1.0), grid, Frame.comoving(grid))
    omega0 = 2 * math.pi * C / 800e-9
    spectrum = np.exp(-(((grid.omega - omega0) / (0.1 * omega0)) ** 2))
    columns = np.fft.fft(np.exp(-((np.asarray(space.x) / waist) ** 2)))
    launch = columns[:, None, None] * spectrum[None, None, :]
    return space, dispersion, launch.astype(complex)


def test_a_line_s_ladder_passes_over_what_it_cannot_design() -> None:
    # A band just under the safety ramp's start on 68 samples: the 1.5 trial's grid
    # rounds to a coarser spacing whose ramp starts below the band, so it cannot be
    # designed and is passed over. The 10 um beam spreads past eight times the grid
    # over 10 cm, so the design's check and every trial's is inconclusive: none is
    # named, and inconclusive is not a pass (section 4.4).
    space, dispersion, launch = _line(68, 0.1, 10e-6)
    top = float(np.max(np.abs(space.k_x)))
    kappa = 0.995 * 0.9 * top
    trial = _trial_grid(space, 1.5)
    assert isinstance(trial, LineGrid)
    assert 0.9 * float(np.max(np.abs(trial.k_x))) < kappa
    design = resolve_transverse(
        SpatialAbsorber(kappa=kappa), space, dispersion, launch, 0.1
    )
    with pytest.raises(TranslationError, match="outgrows the bare reference") as caught:
        checked_design(design, space, dispersion, launch, 0.1)
    assert "none of the trial fractions 1.5, 2, 3 passes" in str(caught.value)


def test_a_refined_estimate_that_disagrees_is_inconclusive() -> None:
    # A 5 um beam on a 1.6 um spacing under a tenth of its designed collar, over 2 mm:
    # the first estimate, 6.1e-8, is within a factor of two of the budget, and the
    # refined one moves by more than a quarter, so the check cannot decide.
    space, dispersion, launch = _line(128, 2e-3, 5e-6)
    top = float(np.max(np.abs(space.k_x)))
    design = resolve_transverse(
        SpatialAbsorber(kappa=0.45 * top), space, dispersion, launch, 2e-3
    )
    assert design.collar_rate is not None
    result = design_check(
        space,
        0.1 * design.collar_rate,
        launch,
        dispersion,
        2e-3,
        min(design.width),
    )
    assert result.refined
    assert result.status == "inconclusive"
    assert "disagrees with the first" in result.reason


def test_a_polarisation_that_carries_nothing_changes_nothing() -> None:
    space, dispersion, launch = _line(68, 5e-3, 20e-6)
    rate = 1e3 * (1 - np.asarray(space.window))
    one = design_check(space, rate, launch, dispersion, 5e-3, 100e-6)
    both = np.concatenate([launch, np.zeros_like(launch)], axis=1)
    two = design_check(space, rate, both, dispersion, 5e-3, 100e-6)
    assert two.returned == pytest.approx(one.returned, rel=1e-12)
    assert two.status == one.status == "passed"


def test_a_launch_with_nothing_in_the_requested_band_returns_nothing() -> None:
    # Light outside the requested band is not the collar's to return: the check
    # passes with nothing returned.
    space, dispersion, launch = _line(68, 5e-3, 20e-6)
    band = dispersion.grid.inband_mask & dispersion.grid.active_mask
    outside = np.where(band, 0.0, 1.0) * np.abs(launch).max()
    rate = 1e3 * (1 - np.asarray(space.window))
    result = design_check(space, rate, launch * 0 + outside, dispersion, 5e-3, 1e-4)
    assert result.status == "passed"
    assert result.returned == 0.0


@pytest.mark.parametrize("kind", ["line", "box", "slab"])
def test_a_trial_grid_keeps_the_spacing_and_the_launch(kind: str) -> None:
    # The ladder's trial grids (section 4.4): another collar fraction at the same
    # spacing, onto which the launch is carried with its energy, zero in the new room.
    def beam(axis: np.ndarray) -> np.ndarray:
        return np.exp(-((axis / 20e-6) ** 2))

    if kind == "line":
        space: LineGrid | FreeGrid | PlanarGrid = LineGrid(
            1e-4, 40, collar_fraction=1.0
        )
        axis = np.asarray(space.x)
        columns = np.fft.fft(beam(axis))
    elif kind == "box":
        space = FreeGrid(1e-4, 40, 1e-4, 40, collar_fraction=1.0)
        axis = np.asarray(space.x)
        columns = np.fft.fft2(np.outer(beam(np.asarray(space.y)), beam(axis)))
    else:
        modes = [SlabMode(63.5e-6, "Ar", 1.0, order=p) for p in (1, 3)]
        space = PlanarGrid(modes, 1e-4, 40, collar_fraction=1.0)
        axis = np.asarray(space.y)
        # Columns p + n_p * iy: the same line in both modes.
        columns = np.repeat(np.fft.fft(beam(axis)), space.n_p)
    trial = _trial_grid(space, 3.0)
    assert trial.collar_fraction == 3.0
    assert trial.spectral_weights.size == 2 ** (2 if kind == "box" else 1) * len(
        np.asarray(space.spectral_weights)
    )
    launch = columns.reshape(-1, 1, 1)
    carried = _relaunched(space, trial, launch)
    before = float(np.sum(space.spectral_weights * np.abs(launch[:, 0, 0]) ** 2))
    after = float(np.sum(trial.spectral_weights * np.abs(carried[:, 0, 0]) ** 2))
    assert after == pytest.approx(before, rel=1e-12)


@pytest.mark.medium
def test_a_new_launch_its_collar_cannot_absorb_is_refused_by_name() -> None:
    # A beam 2.5 times wider fills the requested aperture: its own band is narrower
    # than the collar's, so it does not warn of spreading, but the collar returns
    # more than the budget, and the shared grid cannot take the larger fraction.
    parent = suite(2.6, SpatialAbsorber())
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", BoundaryWarning)
        with pytest.raises(DriverError, match="translate a new simulation") as refusal:
            parent.with_input(_pulse(waist=2.5 * W0))
    assert "bare wall" in str(refusal.value)
    assert not [one for one in caught if "spreads beyond" in str(one.message)]
