# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Sampled fields launched inside the crystal (SEP 62 sections 4.5 and 5.3).

A run's own amplitudes given back in either convention, laboratory fields projected
on the branches that made them, the arrival time, the cut at the mask and the product
box and its budget, the refusals, and the resume key (V14).
"""

import dataclasses
import math
import re
from typing import Literal

import h5py
import numpy as np
import pytest

from backends.crystal_cases import (
    FRAME,
    GRID,
    LENGTH,
    MEDIUM,
    ORIENTATION,
    TEST_THRESHOLDS,
    WAVELENGTH,
)
from bounds import gamma
from solprop import fourier
from solprop.constants import EPS0, C
from solprop.crystal import GAUGE_RULE
from solprop.crystal.face import Face
from solprop.crystal.launch import CrystalLaunch
from solprop.driver import Simulation, SimulationSettings
from solprop.exceptions import DriverError, TranslationError
from solprop.grid import EnvelopeGrid, FreeGrid, LineGrid, PlaneWaveGrid, TimeGrid
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.spatial import SpatialMedium
from solprop.stepper import PIController
from solprop.stepper.schedule import FixedSchedule
from solprop.translate.crystal import product_box
from solprop.translate.crystal_envelope import moved_grid
from solprop.translate.crystal_launch import crystal_launch_state

LINE = LineGrid(300e-6, 64)
"""A 600 um line of 64 samples: spacing 9.4 um."""

CARTESIAN = FreeGrid(300e-6, 16, 300e-6, 8)
"""A 600 um square of 16 x 8 samples; its x and y columns differ in number."""

ENVELOPE = EnvelopeGrid.from_limits(1e-4, WAVELENGTH, (5e-7, 2e-6), 1.2e-13)
"""An envelope grid whose carrier lies 0.447 of a bin off the lattice."""

CASES = {
    "plane_wave": (GRID, PlaneWaveGrid()),
    "line": (GRID, LINE),
    "cartesian": (GRID, CARTESIAN),
    "envelope": (moved_grid(ENVELOPE), PlaneWaveGrid()),
}


def _launched(
    launch,
    grid: TimeGrid = GRID,
    space: PlaneWaveGrid | FreeGrid = LINE,
    **keywords,
):
    return crystal_launch_state(
        launch,
        grid,
        space,
        MEDIUM,
        ORIENTATION,
        frame=FRAME,
        thresholds=TEST_THRESHOLDS,
        **keywords,
    )


def _branches(
    array,
    convention: Literal["optics", "internal"] = "internal",
    gauge: str = GAUGE_RULE,
) -> CrystalLaunch:
    return CrystalLaunch.sampled(branches=array, convention=convention, gauge=gauge)


def _beam(space, *, t0: float = 0.0) -> CrystalLaunch:
    """Laboratory fields that put light on both branches, delayed by `t0`."""
    pulse = GaussianPulse(wavelength=WAVELENGTH, fwhm=30e-15, energy=1e-3, t0=t0)
    if isinstance(space, PlaneWaveGrid):
        return CrystalLaunch.fields(pulse, jones=(0.6, 0.8j))
    return CrystalLaunch.fields(SpatialPulse(pulse, 60e-6, jones=(0.6, 0.8j)))


def _made(case: str):
    """A launch's state and branch tables; the coarse Cartesian grid cuts some."""
    grid, space = CASES[case]
    realised, tables = _launched(_beam(space, t0=5e-15), grid, space, launch_budget=0.5)
    assert np.all(np.any(realised.state != 0.0, axis=(0, 2)))
    return realised.state, tables


def _energy(array, grid, space) -> float:
    """``(eps0 c / 2) sum w_c w_b |a|^2``, written out."""
    weights = fourier.energy_weights(grid.n_omega, grid.dt, kind=grid.kind)
    column = np.asarray(space.spectral_weights)[:, None, None]
    return 0.5 * EPS0 * C * float(np.sum(column * weights * np.abs(array) ** 2))


def _simulation(launch, grid: TimeGrid = GRID) -> Simulation:
    return Simulation.from_crystal(
        grid,
        PlaneWaveGrid(),
        MEDIUM,
        ORIENTATION,
        launch,
        frame=FRAME,
        thresholds=TEST_THRESHOLDS,
        settings=SimulationSettings(
            backend="numpy_ref",
            controller=PIController(rtol=1e-6, atol=0.0),
            n_save=2,
            schedule=FixedSchedule.uniform(0.0, LENGTH, LENGTH / 2),
            dz_init=LENGTH / 2,
            dz_max=LENGTH / 2,
        ),
        mask_warning=1e-3,
    )


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("convention", ["internal", "optics"])
def test_a_run_s_own_amplitudes_relaunch_exactly(case, convention):
    # Exact: the conversion conjugates and changes signs, nothing is scaled, and what
    # the mask and the box cut is zero already.
    grid, space = CASES[case]
    state, _ = _made(case)
    given = state
    if convention == "optics":
        given = fourier.spectrum_to_optics(state, kind=grid.kind)
    again = _launched(_branches(given, convention), grid, space)[0]
    assert np.array_equal(again.state, state)
    assert again.removed_share == 0.0
    assert again.condition == 1.0
    (account,) = again.members
    assert not account.crossed
    assert account.reflected == 0.0
    assert account.component_reading is None
    assert account.directions is None
    assert account.given == float(np.sum(account.launched))
    # The two sums differ in the order of their products and additions alone.
    np.testing.assert_allclose(
        account.given, _energy(state, grid, space), rtol=gamma(state.size), atol=0
    )


# The 30 fs pulse's skirts reach the 142 fs window's guard; nothing here reads them.
@pytest.mark.filterwarnings("ignore::solprop.exceptions.BoundaryWarning")
def test_the_first_plane_of_a_file_relaunches_the_run(tmp_path):
    grid, space = CASES["plane_wave"]
    simulation = _simulation(_beam(space, t0=5e-15))
    path = tmp_path / "run.h5"
    simulation.run(path)
    with h5py.File(path) as file:
        field = file["field"]
        assert isinstance(field, h5py.Dataset)
        stored = np.asarray(field[0])
    assert simulation.crystal is not None
    state = simulation.crystal.launch_state.state
    again = _launched(_branches(stored, "optics"), grid, space)[0].state
    # The file's own round trip: a run may carry its first plane to the interaction
    # picture and back, a few roundings of each sample.
    np.testing.assert_allclose(again, state, rtol=1e-15, atol=0)


@pytest.mark.parametrize("case", ["plane_wave", "envelope"])
def test_an_optics_spectrum_arrives_at_the_time_it_states(case):
    # In the optics convention a delay is exp(+i omega tau) from the window's centre
    # (conventions, section 2), written here by hand: the pulse must peak at tau. The
    # conjugation alone would put it half the window away, a wrong sign at -tau.
    grid, space = CASES[case]
    omega = np.asarray(grid.omega)
    delay = 20 * grid.dt
    centre, width = 2 * math.pi * C / WAVELENGTH, 1e14
    given = np.zeros((1, 2, grid.n_omega), dtype=complex)
    shape = np.exp(-(((omega - centre) / width) ** 2))
    given[0, 0] = np.where(grid.active_mask, shape, 0) * np.exp(1j * omega * delay)
    state = _launched(_branches(given, "optics"), grid, space)[0].state[0, 0]
    if grid.kind == "field":
        envelope = np.abs(fourier.analytic_signal(fourier.inverse(state, kind="field")))
    else:
        envelope = np.abs(fourier.inverse(state, kind="envelope"))
    assert int(np.argmax(envelope)) == int(np.argmin(np.abs(grid.t - delay)))


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("convention", ["internal", "optics"])
def test_fields_relaunch_the_branches_that_made_them(case, convention):
    grid, space = CASES[case]
    state, tables = _made(case)
    fields = np.einsum("cijw,cjw->ciw", tables.field_map[:, :2], state)
    if convention == "optics":
        fields = fourier.spectrum_to_optics(fields, kind=grid.kind)
    launch = CrystalLaunch.sampled(fields=fields, convention=convention)
    again = _launched(launch, grid, space)[0]
    assert again.condition > 1.0
    # 1e-12 is slack over the 2 x 2 solve's backward error, some 1e-15, which the
    # projection's condition number multiplies.
    departure = np.max(np.abs(again.state - state)) / np.max(np.abs(state))
    assert departure < 1e-12 * again.condition
    (account,) = again.members
    # Everything admitted is launched: the energy of the amplitudes, not |E|^2.
    np.testing.assert_allclose(
        account.given, _energy(state, grid, space), rtol=1e-12, atol=0
    )


def _by_hand(space: FreeGrid, centre, slope, delay) -> np.ndarray:
    """A real pulse E(x, y, t) polarised along y, V/m, shape (n_y, n_x, n_t).

    A 45 um Gaussian at `centre` whose plane waves go towards the transverse
    wavevector `slope`, rad/m, and that peaks there at `delay`: written from
    ``cos(q . r - omega (t - tau))``.
    """
    x, y = space.x[None, :, None], space.y[:, None, None]
    late = np.asarray(GRID.t) - delay
    omega = 2 * math.pi * C / WAVELENGTH
    radius = ((x - centre[0]) ** 2 + (y - centre[1]) ** 2) / 45e-6**2
    phase = slope[0] * (x - centre[0]) + slope[1] * (y - centre[1]) - omega * late
    return 1e9 * np.exp(-radius - (late / 15e-15) ** 2) * np.cos(phase)


def _centroid(state, tables, space: FreeGrid, z: float) -> tuple[float, float, float]:
    """Where a state's ordinary wave is after `z` of the crystal: x, y and t."""
    carried = state[:, 0] * np.exp(-1j * np.nan_to_num(tables.k_z[:, 0]) * z)
    grouped = np.exp(1j * 1.66 / C * np.asarray(GRID.omega) * z)  # its own time
    planes = (carried * grouped).reshape(space.n_y, space.n_x, -1)
    nodes = np.fft.ifft2(planes, axes=(0, 1))
    envelope = fourier.analytic_signal(fourier.inverse(nodes, kind="field"))
    density = np.abs(envelope) ** 2 / np.sum(np.abs(envelope) ** 2)
    return (
        float(np.sum(density * space.x[None, :, None])),
        float(np.sum(density * space.y[:, None, None])),
        float(np.sum(density * np.asarray(GRID.t))),
    )


def test_a_field_transformed_by_hand_is_launched_where_and_how_it_travels():
    # The recipe of `SampledLaunch`, on unequal axes with x fastest: the plain forward
    # transforms of the real field over t, y and x, then `spectrum_to_optics`; or, from
    # the optics-convention spectrum at each node, the transform with exp(+i k . r).
    # Position, arrival and the way it moves are read from the launched state, the last
    # by carrying the state through the crystal with its own k_z.
    space = FreeGrid(220e-6, 48, 200e-6, 36)
    centre, slope, delay = (45e-6, -20e-6), (3e4, -6e4), 12e-15
    waveform = _by_hand(space, centre, slope, delay)
    shape = (space.n_columns, GRID.n_omega)
    plain = np.fft.fft2(np.fft.rfft(waveform, axis=-1), axes=(0, 1)).reshape(shape)
    spectrum = fourier.spectrum_to_optics(np.fft.rfft(waveform, axis=-1), kind="field")
    size = space.n_x * space.n_y
    raised = (size * np.fft.ifft2(spectrum, axes=(0, 1))).reshape(shape)
    given = fourier.spectrum_to_optics(plain, kind="field")
    rounding = 1e-13 * float(np.max(np.abs(given)))
    np.testing.assert_allclose(raised, given, rtol=0, atol=rounding)

    def launched(column_values):
        fields = np.stack([np.zeros(shape), column_values], axis=1)
        launch = CrystalLaunch.sampled(fields=fields, convention="optics")
        # The band and box cut under 1e-3 of the 15 fs pulse; nothing below reads it.
        return _launched(launch, GRID, space, launch_budget=1e-3)

    realised, tables = launched(given)
    x, y, t = _centroid(realised.state, tables, space, 0.0)
    # The cut of up to 1e-3 of the energy, 1e-2 of the size of what it is read over.
    np.testing.assert_allclose((x, y), centre, rtol=0, atol=0.5e-6)
    assert t == pytest.approx(delay, abs=0.2e-15)
    # Over z it moves by z q / k along the slope, 1.66 the ordinary index.
    z = 3e-3
    moved = np.array(_centroid(realised.state, tables, space, z)[:2]) - (x, y)
    wavenumber = 2 * math.pi * 1.66 / WAVELENGTH
    # The pulse's band: k is not its mean's to within 1 % of the 9 and 18 um.
    np.testing.assert_allclose(moved, z * np.array(slope) / wavenumber, rtol=0.03)

    # The transform with exp(-i k . r) of the optics-convention field is the mirror
    # image, launched without a word.
    mirrored = np.fft.fft2(spectrum, axes=(0, 1)).reshape(shape)
    realised, tables = launched(mirrored)
    x, y, _ = _centroid(realised.state, tables, space, 0.0)
    step = (space.x[1] - space.x[0], space.y[1] - space.y[0])
    # The even count puts the image's centre one node off -centre.
    np.testing.assert_allclose((x, y), (-centre[0], -centre[1]), atol=1.1 * max(step))
    back = np.array(_centroid(realised.state, tables, space, z)[:2]) - (x, y)
    np.testing.assert_allclose(back, -moved, rtol=0.03)


def _spilt(where: str) -> np.ndarray:
    """A line's branch amplitudes with a sample added where the run keeps none."""
    state, tables = _made("line")
    box = product_box(LINE, TEST_THRESHOLDS.product_margin)
    peak = int(np.argmax(np.abs(state[0, 0])))
    column, bin_ = (0, 1) if where == "band" else (int(np.flatnonzero(~box)[0]), peak)
    assert tables.admitted[column, bin_] == (where == "box")
    assert bool(GRID.active_mask[bin_]) == (where == "box")
    given = state.copy()
    given[column, 1, bin_] = 0.3 * np.max(np.abs(state))
    return given


@pytest.mark.parametrize("kind", ["branches", "fields"])
def test_a_sampled_launch_is_never_rescaled(kind):
    # Part of the array lies outside the box and is cut: what is left keeps its own
    # energy, and is not scaled up to the array's.
    state, tables = _made("line")
    array = _spilt("box")
    if kind == "fields":
        array = np.einsum("cijw,cjw->ciw", tables.field_map[:, :2], array)
    gauge = GAUGE_RULE if kind == "branches" else None
    once, twice = (
        _launched(
            CrystalLaunch.sampled(
                **{kind: factor * array}, convention="internal", gauge=gauge
            ),
            launch_budget=0.5,
        )[0].members[0]
        for factor in (1.0, 2.0)
    )
    # 1e-12 is slack for the 2 x 2 solve and the sums over the line's samples; the
    # cut is a share of 1e-4 or more.
    kept, whole = _energy(state, GRID, LINE), _energy(_spilt("box"), GRID, LINE)
    assert whole > (1 + 1e-4) * kept
    np.testing.assert_allclose(once.launched.sum(), kept, rtol=1e-12)
    np.testing.assert_allclose(once.given, whole, rtol=1e-12)
    np.testing.assert_allclose(twice.launched.sum(), 4 * kept, rtol=1e-12)
    np.testing.assert_allclose(twice.given, 4 * whole, rtol=1e-12)


@pytest.mark.parametrize(
    ("where", "named"),
    [("band", "outside the active band"), ("box", "outside the product box")],
)
def test_light_outside_the_band_or_box_is_refused_above_the_budget(where, named):
    state, _ = _made("line")
    given = _spilt(where)
    cut = _energy(given - state, GRID, LINE)
    share = cut / _energy(given, GRID, LINE)
    assert 1e-4 < share < 0.5
    # The message gives the share to three decimals, all of it in the place named.
    match = re.escape(f"{share:.3e} {named}")
    with pytest.raises(TranslationError, match=match) as refused:
        _launched(_branches(given), launch_budget=0.99 * share)
    assert f"put {share:.3e} of their squared norm" in str(refused.value)
    assert f"launch budget of {0.99 * share:.3e}" in str(refused.value)
    assert "a grid whose band and box hold it" in str(refused.value)
    assert "cutoff_fraction" not in str(refused.value)

    realised = _launched(_branches(given), launch_budget=1.01 * share)[0]
    assert np.array_equal(realised.state, state)
    (account,) = realised.members
    # Sums over the line's samples, and a difference that loses the ratio of the
    # energy to what is cut, below 1e4.
    rtol = 1e4 * gamma(given.size)
    np.testing.assert_allclose(account.removed_share, share, rtol=rtol, atol=0)
    np.testing.assert_allclose(
        account.given - account.launched.sum(), cut, rtol=rtol, atol=0
    )
    assert realised.removed_share == account.removed_share


@pytest.mark.parametrize("where", ["band", "box"])
def test_the_energy_of_fields_is_counted_where_the_mask_admits_branches(where):
    # Off the mask a field has no branch amplitudes, so its energy there is unknown
    # and in the share alone; outside the box it has them, and they are in `given`.
    state, tables = _made("line")
    given = _spilt(where)
    share = _energy(given - state, GRID, LINE) / _energy(given, GRID, LINE)
    launch = CrystalLaunch.sampled(fields=given, convention="internal")
    (account,) = _launched(launch, launch_budget=1.01 * share)[0].members
    # As above: sums over the line's samples.
    np.testing.assert_allclose(
        account.removed_share, share, rtol=1e4 * gamma(given.size), atol=0
    )
    cut = account.given - account.launched.sum()
    if where == "band":
        assert cut == 0.0
        return
    column, _, bin_ = np.argwhere(given != state)[0]
    solved = np.zeros_like(given)
    solved[column, :, bin_] = np.linalg.solve(
        tables.field_map[column, :2, :, bin_], given[column, :, bin_]
    )
    # The 2 x 2 solve and a difference of sums, each far inside 1e-9.
    np.testing.assert_allclose(cut, _energy(solved, GRID, LINE), rtol=1e-9, atol=0)


def test_a_sample_the_mask_removes_inside_the_band_and_box_is_named():
    # A cutoff fraction of 0.9 on a 5 um window leaves steep columns off the mask
    # inside the box; the optic axis along x keeps clear of the wide cone.
    space = LineGrid(2.5e-6, 16)
    thresholds = dataclasses.replace(TEST_THRESHOLDS, cutoff_fraction=0.9)
    orientation = type(ORIENTATION).from_wave_normal(math.pi / 2, 0.0)

    def launched(launch, budget):
        return crystal_launch_state(
            launch,
            GRID,
            space,
            MEDIUM,
            orientation,
            frame=FRAME,
            thresholds=thresholds,
            launch_budget=budget,
        )

    centre = np.zeros((16, 2, GRID.n_omega), dtype=complex)
    peak = int(np.argmin(np.abs(GRID.omega - 2 * math.pi * C / WAVELENGTH)))
    centre[0, 0, peak] = 1.0
    _, tables = launched(_branches(centre), 0.0)
    box = product_box(space, thresholds.product_margin)
    removed = np.argwhere(~tables.admitted & box[:, None] & GRID.active_mask)
    column, bin_ = removed[0]
    given = centre.copy()
    given[column, 0, bin_] = 1.0
    with pytest.raises(
        TranslationError, match=r"5\.000e-01 on samples inside both"
    ) as (refused):
        launched(_branches(given), 0.0)
    # No other grid holds what the mask removes: the remedy is the threshold's.
    assert "lower cutoff_fraction" in str(refused.value)
    assert "a grid whose band and box hold it" not in str(refused.value)


def test_a_sampled_member_beside_others_keeps_its_own_account():
    # Members add, in the launch's order, and a sampled one does not cross the
    # entrance: a medium no outside beam could lie in is not looked at.
    state, _ = _made("line")
    beam = _beam(LINE)
    face = Face(SpatialMedium(material=1.5 + 0.1j), "fresnel")
    both = _launched(beam + _branches(state), entrance=face)[0]
    alone = _launched(beam)[0]
    assert np.array_equal(both.state, alone.state + state)
    assert both.condition == alone.condition
    assert [account.crossed for account in both.members] == [False, False]
    assert both.members[0].given == alone.members[0].given
    assert np.array_equal(
        both.members[1].launched, _launched(_branches(state))[0].members[0].launched
    )
    # The other members are still held to the grid.
    pulse = CrystalLaunch.ordinary(
        GaussianPulse(wavelength=WAVELENGTH, fwhm=30e-15, energy=1.0)
    )
    with pytest.raises(TranslationError, match="wrap it in a SpatialPulse"):
        _launched(_branches(state) + pulse)


@pytest.mark.parametrize(
    "shape",
    [(63, 2, GRID.n_omega), (64, 2, GRID.n_omega - 1), (1, 2, GRID.n_omega)],
)
def test_samples_of_another_grid_are_refused(shape):
    expected = re.escape(f"{shape}, and the run's grid takes (64, 2, {GRID.n_omega})")
    with pytest.raises(TranslationError, match=expected):
        _launched(_branches(np.ones(shape)))


def test_branches_in_another_gauge_are_refused():
    state, _ = _made("line")
    with pytest.raises(TranslationError, match="'another-rule'") as refused:
        _launched(_branches(state, gauge="another-rule"))
    assert repr(GAUGE_RULE) in str(refused.value)


@pytest.mark.parametrize("size", [1e-200, 1e200])
def test_samples_with_no_energy_in_floating_point_are_refused(size):
    # |a|^2 underflows to zero or overflows: no share can be judged.
    given = np.zeros((64, 2, GRID.n_omega))
    given[0, 0, 40] = size
    with pytest.raises(TranslationError, match="cannot be counted in floating point"):
        _launched(_branches(given))


def test_samples_on_an_envelope_grid_whose_carrier_moves_are_refused():
    # The run's grid is the moved one, whose bins are not those the array is on.
    moved = moved_grid(ENVELOPE)
    assert moved.omega0 != ENVELOPE.omega0
    launch = _branches(_made("envelope")[0])
    with pytest.raises(DriverError, match=r"crystal_envelope\.moved_grid") as refused:
        _simulation(launch, ENVELOPE)
    assert refused.value.parameter == "launch"
    crystal = _simulation(launch, moved).crystal
    assert crystal is not None
    assert np.array_equal(crystal.launch_state.state, _made("envelope")[0])
    # A beam is built on whichever grid the run takes.
    assert _simulation(_beam(PlaneWaveGrid()), ENVELOPE).grid.omega0 == moved.omega0


def _with_launch(simulation: Simulation, launch: CrystalLaunch) -> Simulation:
    """A simulation of a copied specification that holds another launch."""
    assert simulation.crystal is not None
    return Simulation(
        simulation.grid,
        (),
        (),
        launch,
        settings=simulation.settings,
        crystal=dataclasses.replace(simulation.crystal, launch=launch),
    )


def test_a_copied_specification_refuses_samples_on_a_moved_carrier():
    # The copy launches as a fresh simulation of it does: the refusal too.
    state = _made("envelope")[0]
    launch, beam = _branches(state), _beam(PlaneWaveGrid())
    with pytest.raises(DriverError, match=r"crystal_envelope\.moved_grid") as refused:
        _with_launch(_simulation(beam, ENVELOPE), launch)
    assert refused.value.parameter == "launch"
    for grid, given in ((moved_grid(ENVELOPE), state), (GRID, _made("plane_wave")[0])):
        copy = _with_launch(_simulation(beam, grid), _branches(given)).crystal
        assert copy is not None
        assert np.array_equal(copy.launch_state.state, given)


def test_the_configuration_hash_keys_the_samples():
    # V14, exact: the same array has one key, a change of 1e-9 another.
    state, _ = _made("plane_wave")

    def key(array) -> str:
        return _simulation(_branches(array)).metadata().configuration_hash()

    assert key(state.copy()) == key(state)
    assert key(state * (1 + 1e-9)) != key(state)
