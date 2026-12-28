# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Simulation.from_crystal on an envelope grid (SEP 8 sections 4.9 and 5.5).

Construction moves the grid's carrier to the nearest bin of the frequency lattice and
builds every table, the launch, the absorber and the simulation on the moved grid; the
default frame and the launch's pulses stay at the carrier as requested. An envelope
grid with a narrow temporal collar, a run without a temporal absorber, a product
margin or a window the products would alias on, a statistic the route refuses there
and a boundary check other than the default are each refused by name, before any
table is built. The default statistics drop those the route refuses there, and the
run has no boundary monitor. A short run through the driver equals the backend's run
of the same problem; runs with the tensor and with the Kerr term keep their energy to
the stepper's error, under fixed steps and under the controller; and a run resumed by
a simulation built again from the requested grid is the unbroken run, bit for bit.

The grids are built with ``thg=True``: without it the quadratic rule refuses most
default envelope grids, the 1030 nm one among them. The tolerances, budgets and
warning levels are test values: SEP 8 Appendix E sets none.
"""

import dataclasses
import json
import math

import h5py
import jaxtyping
import numpy as np
import pytest

from backends.crystal_cases import (
    KERR_TEST_THRESHOLDS,
    LENGTH,
    MEDIUM,
    ORIENTATION,
    TEST_THRESHOLDS,
    WAVELENGTH,
)
from bounds import gamma
from builders import one_pole_index, uniaxial_medium
from driver.test_resume import CrashError, Interrupt
from sessions.executors import IDENTITY
from sessions.runs import final_field
from solprop import fourier
from solprop.backends.numpy_ref.backend import NumpyRefBackend
from solprop.backends.session import statistics_unavailable
from solprop.boundaries import absorber, custom_absorber
from solprop.constants import C
from solprop.crystal import (
    CrystalFrame,
    CrystalLaunch,
    Face,
    construction_memory,
    frame_group_delay,
)
from solprop.driver import Simulation, SimulationSettings
from solprop.driver import run as driver_run
from solprop.driver import settings as driver_settings
from solprop.driver.crystal_record import crystal_record
from solprop.driver.metadata import metadata_for
from solprop.driver.routes import crystal as crystal_route
from solprop.driver.routes import crystal_memory as memory_route
from solprop.exceptions import DriverError, GridError, OutputError
from solprop.grid import (
    EnvelopeGrid,
    FieldGrid,
    LineGrid,
    PlaneWaveGrid,
    TimeGrid,
    _fft_order,
)
from solprop.monitor import DEFAULT_BOUNDARY_CHECK, BoundaryCheck
from solprop.output import open_file
from solprop.output.metadata import _example_metadata
from solprop.output.records import GridRecord
from solprop.processing.axes import grid_from_record
from solprop.processing.crystal import requested_frame_wavelength
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.spatial import SpatialMedium
from solprop.stats import StatsSpec, default_spec
from solprop.stats.catalogue import CRYSTAL_ENVELOPE_REFUSED, crystal_refusal
from solprop.stepper import FixedSchedule, PIController, RungeKutta
from solprop.translate.crystal_assembly import assemble_crystal
from solprop.translate.crystal_envelope import (
    KERR_HARMONIC_GROUPS,
    carrier_lattice,
    carrier_samples,
    collar_qualifies,
    envelope_support_refusal,
    moved_grid,
)
from solprop.translate.routes import crystal_tables_of

REQUESTED = EnvelopeGrid.from_limits(LENGTH, WAVELENGTH, (5e-7, 2e-6), 1e-13, thg=True)
"""1030 nm, 500 nm to 2 um, 100 fs: carrier at 40.25 bins, moved by -0.25 of a bin."""

FAR = EnvelopeGrid.from_limits(LENGTH, WAVELENGTH, (6e-7, 1.6e-6), 2e-13, thg=True)
"""1030 nm, 600 nm to 1.6 um, 200 fs: carrier at 74.42 bins, moved by -0.42 of a bin."""

LINE = LineGrid(300e-6, 64)
"""A 600 um line of 64 samples, as the field-grid driver tests use."""

KERR = 5e-22
"""A test value of chi3, m^2/V^2."""

KERR_MEDIUM = uniaxial_medium(1.66, 1.55, MEDIUM.d, chi3=KERR)
"""MEDIUM with a Kerr term."""

DISPERSIVE = uniaxial_medium(
    one_pole_index(1.7, 0.1), one_pole_index(1.4, 0.1), MEDIUM.d
)
"""MEDIUM's tensor in a normally dispersive crystal (one-pole indices, pole 100 nm)."""

ENVELOPE_DEFAULTS = ("energy", "branch_energy", "mask_shares", "product_margin_share")
"""The crystal route's default statistics less those it refuses on an envelope grid."""

STEPS = 4
"""The fixed schedule's uniform steps over LENGTH."""


def _settings(**overrides) -> SimulationSettings:
    # Test values: a stated tolerance, recorded under the fixed schedule.
    fields = {
        "backend": "numpy_ref",
        "controller": PIController(rtol=1e-6, atol=0.0),
        "n_save": 2,
        "schedule": FixedSchedule.uniform(0.0, LENGTH, LENGTH / STEPS),
        "dz_init": LENGTH / STEPS,
        "dz_max": LENGTH / STEPS,
    }
    fields.update(overrides)
    return SimulationSettings(**fields)


def _beam(kind: str):
    if kind == "plane_wave":
        return GaussianPulse(wavelength=WAVELENGTH, fwhm=30e-15, energy=1.0)
    pulse = GaussianPulse(wavelength=WAVELENGTH, fwhm=30e-15, energy=1e-3)
    return SpatialPulse(pulse, 60e-6)


def _envelope(
    kind: str = "plane_wave", grid: TimeGrid = REQUESTED, medium=MEDIUM, **keywords
) -> Simulation:
    """Build a crystal run on `grid` (test values throughout)."""
    arguments = {
        "thresholds": TEST_THRESHOLDS,
        "settings": _settings(),
        "mask_warning": 1e-3,
        "launch_budget": 1e-6,
    }
    arguments.update(keywords)
    launch = arguments.pop("launch", None)
    return Simulation.from_crystal(
        grid,
        PlaneWaveGrid() if kind == "plane_wave" else LINE,
        medium,
        ORIENTATION,
        CrystalLaunch.ordinary(_beam(kind)) if launch is None else launch,
        **arguments,
    )


@pytest.fixture
def as_production():
    """Call past the test session's annotation checks, as production calls."""
    disabled = jaxtyping.config.jaxtyping_disable
    jaxtyping.config.update("jaxtyping_disable", True)
    try:
        yield
    finally:
        jaxtyping.config.update("jaxtyping_disable", disabled)


@pytest.fixture
def no_tables(monkeypatch):
    """Fail if the launch is realised: a refusal must come before any table."""

    def realised(*_args, **_kwargs):
        raise AssertionError("a table was built before the refusal")

    monkeypatch.setattr(crystal_route, "crystal_launch_state", realised)


def test_envelope_cases_hold_their_premises():
    # Both grids are off the lattice, by a quarter and by four tenths of a bin, and
    # once moved qualify and hold the quadratic rule; the cubic rule refuses the
    # first, and with the margin at one half the margin's rule refuses it first.
    shifts = []
    for grid in (REQUESTED, FAR):
        lattice = carrier_lattice(grid)
        assert not lattice.on_lattice
        shifts.append(lattice.bin - lattice.mu)
        moved = moved_grid(grid)
        assert carrier_lattice(moved).on_lattice
        assert collar_qualifies(moved)
        assert envelope_support_refusal(moved, 0.0, 0.5) is None
    assert -0.3 < shifts[0] < -0.2
    assert -0.5 < shifts[1] < -0.4
    moved = moved_grid(REQUESTED)
    cubic = envelope_support_refusal(moved, KERR, KERR_TEST_THRESHOLDS.product_margin)
    assert cubic is not None and "for the Kerr term" in cubic
    margin = envelope_support_refusal(moved, KERR, TEST_THRESHOLDS.product_margin)
    assert margin is not None and "one half" in margin


def test_a_beam_from_outside_launches_the_same_on_both_grid_kinds():
    # SEP 62 section 4.5: a beam through a Fresnel face has one account whether the
    # run holds its real field or its envelope on the moved carrier.
    accounts = []
    for grid in (
        FieldGrid.from_limits(LENGTH, WAVELENGTH, (5e-7, 2e-6), 1e-13),
        REQUESTED,
    ):
        simulation = _envelope(
            "line",
            grid,
            launch=CrystalLaunch.external(
                _beam("line"), angle=(0.005, 0.0), polarisation=(0.6, 0.8j)
            ),
            entrance=Face(SpatialMedium(material=1.0 + 0j), "fresnel"),
            frame=CrystalFrame.branch("ordinary", wavelength=WAVELENGTH),
        )
        assert simulation.crystal is not None
        (account,) = simulation.crystal.launch_state.members
        slow, fast = np.sum(account.launched, axis=1)
        accounts.append(
            (account.given, account.reflected, account.component_reading, slow, fast)
        )
    field, envelope = accounts
    assert min(field) > 0.0
    # Rounding: each account is a sum of some 1e4 terms (2e-14 off when written).
    assert envelope == pytest.approx(field, rel=1e-12)


def test_simulation_holds_the_moved_grid(monkeypatch):
    # The simulation's grid is the requested one with its carrier on a lattice bin
    # and the same time axes; the launch, the default absorber and the tables
    # (their carrier among them) are built on that very object.
    seen: dict[str, list[object]] = {"launch": [], "collar": [], "assembly": []}

    def spy(name, function, position):
        def recorded(*args, **kwargs):
            seen[name].append(args[position])
            return function(*args, **kwargs)

        return recorded

    for name, owner, attribute, position in (
        ("launch", crystal_route, "crystal_launch_state", 1),
        ("collar", driver_settings, "default_collar", 0),
        ("assembly", crystal_route, "assemble_crystal", 0),
    ):
        monkeypatch.setattr(
            owner, attribute, spy(name, getattr(owner, attribute), position)
        )
    simulation = _envelope()
    grid = simulation.grid
    assert isinstance(grid, EnvelopeGrid)
    lattice = carrier_lattice(REQUESTED)
    mu = grid.omega0 / grid.d_omega
    assert abs(mu - lattice.bin) <= 1e-9
    assert grid.d_omega == REQUESTED.d_omega
    for name in ("t", "t_fine"):
        assert np.array_equal(getattr(grid, name), getattr(REQUESTED, name))
    assert (grid.dt, grid.dt_fine) == (REQUESTED.dt, REQUESTED.dt_fine)
    spec = simulation.crystal
    assert spec is not None and spec.requested_grid is REQUESTED
    # The shift the record will state: the moved carrier less the requested one.
    shift = grid.omega0 - REQUESTED.omega0
    assert math.isclose(shift, (lattice.bin - lattice.mu) * grid.d_omega, rel_tol=1e-9)
    assert seen["launch"] and all(one is grid for one in seen["launch"])
    assert seen["collar"] and all(one is grid for one in seen["collar"])
    tables = crystal_tables_of(simulation.translate().route)
    assert tables is not None and tables.carrier is not None
    assert seen["assembly"] and all(one is grid for one in seen["assembly"])
    assert np.array_equal(tables.carrier, carrier_samples(grid))
    # The requested grid's carrier differs from it by a phase ramp of a quarter bin.
    requested = np.exp(1j * REQUESTED.omega0 * REQUESTED.t_fine)
    assert np.max(np.abs(tables.carrier - requested)) > 0.1


def _rebuilt_with(simulation: Simulation, spec) -> Simulation:
    """Build `simulation`'s grid again with the crystal `spec`."""
    return Simulation(
        simulation.grid, (), (), spec.launch, settings=_settings(), crystal=spec
    )


def test_a_requested_grid_the_run_was_not_moved_from_is_refused():
    # The record reads the carrier's shift from the pair: a requested grid the run's
    # grid was not moved from would be recorded as a move of more than half a bin.
    simulation = _envelope()
    spec = simulation.crystal
    assert spec is not None
    other = EnvelopeGrid.from_limits(LENGTH, 1080e-9, (5e-7, 2e-6), 1e-13, thg=True)
    shift = simulation.grid.omega0 - other.omega0
    assert abs(shift) > 0.5 * simulation.grid.d_omega  # the premise: not a move
    # The same requested carrier, another time window: not the mover's output.
    longer = EnvelopeGrid.from_limits(LENGTH, WAVELENGTH, (5e-7, 2e-6), 2e-13, thg=True)
    differ = "The requested grid, moved, and the run's grid differ in: "
    for requested, named in (
        (other, "differ in: reference_wavelength, "),
        (longer, "; t, shape (256,) against (128,);"),
    ):
        with pytest.raises(DriverError) as refused:
            _rebuilt_with(
                simulation, dataclasses.replace(spec, requested_grid=requested)
            )
        text = str(refused.value)
        assert f"at {requested.reference_wavelength!r} m" in text
        assert f"at {simulation.grid.reference_wavelength!r} m" in text
        assert differ in text and named in text
        assert refused.value.parameter == "crystal"
    # A run grid one ulp off in its collar's outer edge: the refusal names the one
    # field and its two values, so that a rounding difference shows as one.
    grid = simulation.grid
    edge = grid.t_collar.zero_high
    nudged = dataclasses.replace(
        grid,
        t_collar=dataclasses.replace(
            grid.t_collar, zero_high=float(np.nextafter(edge, 1.0))
        ),
    )
    with pytest.raises(DriverError) as refused:
        Simulation(nudged, (), (), spec.launch, settings=_settings(), crystal=spec)
    text = str(refused.value)
    assert differ + f"t_collar, {grid.t_collar!r} against {nudged.t_collar!r}." in text
    # A requested grid with a field grid is no pair either.
    field = _envelope(grid=FIELD)
    field_spec = field.crystal
    assert field_spec is not None
    with pytest.raises(DriverError, match=r"FieldGrid .* A field grid is never moved"):
        _rebuilt_with(field, dataclasses.replace(field_spec, requested_grid=REQUESTED))


@pytest.mark.parametrize(
    "grid", [REQUESTED, FAR, moved_grid(REQUESTED)], ids=["moved", "far", "on"]
)
def test_every_pair_the_driver_builds_is_its_own(grid):
    # A grid moved by construction, and one already on the lattice (kept as given),
    # pass with their own spec, as does a copy of the run's grid.
    simulation = _envelope(grid=grid)
    spec = simulation.crystal
    assert spec is not None and spec.requested_grid is grid
    assert _rebuilt_with(simulation, spec).crystal is spec
    copy = dataclasses.replace(simulation.grid)
    assert copy is not simulation.grid
    Simulation(copy, (), (), spec.launch, settings=_settings(), crystal=spec)


def test_default_frame_reads_the_requested_carrier():
    # SEP 8 section 5.5: the frame stays at the physical carrier, the requested one.
    simulation = _envelope()
    spec = simulation.crystal
    assert spec is not None
    assert spec.frame.label == "ordinary"
    assert spec.frame.wavelength == REQUESTED.reference_wavelength
    assert simulation.grid.reference_wavelength != REQUESTED.reference_wavelength


@pytest.mark.medium  # three runs: 0.8 s
def test_a_run_keeps_the_requested_carrier_and_its_frame():
    # A grid moved by 0.42 of a bin in a dispersive crystal. The launch's spectrum is
    # centred on the requested carrier, not the moved one; the run's frame is the
    # requested wavelength's group delay, and the run equals, bit for bit, the run
    # given that frame and differs from the run given the moved wavelength's.
    simulation = _envelope(grid=FAR, medium=DISPERSIVE)
    grid = simulation.grid
    spec = simulation.crystal
    assert spec is not None
    # The power spectrum is a Gaussian of rms width 1.6 bins: its sampled centroid
    # is its centre to within exp(-2 pi^2 1.6^2), 1e-22 of a bin, and the sums'
    # rounding, gamma(n_omega) of the largest frequency each (measured: 0).
    power = np.sum(np.abs(spec.launch_state.state[0]) ** 2, axis=0)
    centroid = float(np.sum(grid.omega * power) / np.sum(power))
    rounding = 2.0 * gamma(grid.n_omega) * float(np.max(grid.omega))
    assert abs(centroid - FAR.omega0) <= rounding < 1e-6 * grid.d_omega
    assert abs(centroid - grid.omega0) >= 0.4 * grid.d_omega
    margin = TEST_THRESHOLDS.separation_margin
    requested, moved = (
        CrystalFrame.branch("ordinary", wavelength=wavelength)
        for wavelength in (FAR.reference_wavelength, grid.reference_wavelength)
    )
    tables = crystal_tables_of(simulation.translate().route)
    assert tables is not None
    beta1 = frame_group_delay(
        requested, DISPERSIVE, ORIENTATION, separation_margin=margin
    )
    assert tables.beta1 == beta1
    other = frame_group_delay(moved, DISPERSIVE, ORIENTATION, separation_margin=margin)
    assert abs(other - beta1) > 1e-6 * beta1  # the premise: the crystal disperses
    ends = [
        np.asarray(one.run().fields("fft")[-1])
        for one in (
            simulation,
            _envelope(grid=FAR, medium=DISPERSIVE, frame=requested),
            _envelope(grid=FAR, medium=DISPERSIVE, frame=moved),
        )
    ]
    assert np.array_equal(ends[0], ends[1])
    assert np.max(np.abs(ends[2] - ends[0])) > 1e-3 * np.max(np.abs(ends[0]))


NARROW = EnvelopeGrid.from_limits(
    LENGTH, WAVELENGTH, (5e-7, 2e-6), 1e-13, thg=True, collar_fraction=0.0
)
"""REQUESTED without its collar fraction."""


def _refusal_cases() -> list[tuple[str, dict, str, str]]:
    moved = moved_grid(REQUESTED)
    stats = ("energy", "peak_power_total")
    cubic = envelope_support_refusal(moved, KERR, KERR_TEST_THRESHOLDS.product_margin)
    margin = envelope_support_refusal(moved, KERR, TEST_THRESHOLDS.product_margin)
    assert cubic is not None and margin is not None
    return [
        ("no absorber", {"absorber": False}, "absorber", "needs a temporal absorber"),
        (
            "no temporal rate",
            {"absorber": absorber(REQUESTED, temporal=False)},
            "absorber",
            "needs a temporal absorber",
        ),
        ("narrow collar", {"grid": NARROW}, "grid", "measurement 3"),
        (
            "boundary check",
            {"boundary_check": BoundaryCheck(budget=1e-4)},
            "boundary_check",
            "does not run on an envelope grid",
        ),
        (
            "statistic",
            {"settings": _settings(stats=StatsSpec(names=stats))},
            "stats",
            crystal_refusal(stats, "plane_wave", "envelope") or "",
        ),
        (
            "cubic rule",
            {"medium": KERR_MEDIUM, "thresholds": KERR_TEST_THRESHOLDS},
            "grid",
            cubic,
        ),
        ("margin", {"medium": KERR_MEDIUM}, "thresholds", margin),
    ]


@pytest.mark.usefixtures("no_tables")
@pytest.mark.parametrize(
    ("case", "keywords", "parameter", "text"),
    _refusal_cases(),
    ids=[case[0] for case in _refusal_cases()],
)
def test_refusals_by_name(case, keywords, parameter, text):
    # Each refusal names its input and comes before the launch is realised.
    if case == "narrow collar":
        assert not collar_qualifies(moved_grid(NARROW))  # the premise
    with pytest.raises(DriverError) as refused:
        _envelope(**keywords)
    assert text in str(refused.value)
    assert refused.value.parameter == parameter


@pytest.mark.parametrize("grid", [REQUESTED, FAR], ids=["requested", "far"])
@pytest.mark.parametrize("path", ["keyword", "settings", "assigned"])
def test_an_absorber_of_the_requested_grid_is_rebuilt_on_the_moved_one(grid, path):
    # A grid-derived absorber built on the requested grid is rebuilt on the moved
    # one at its own strength, whichever way it is given: its spectral rates are
    # those of the same absorber built on the moved grid, bin for bin. Copied by
    # index they would be shifted by the move, leaving bin 51 of REQUESTED undamped
    # once it enters the active band, and 36 rates of FAR wrong although its active
    # mask does not change. Its temporal rates are unchanged: so are the time axes.
    supplied = absorber(grid, boundary_N=5)
    if path == "keyword":
        simulation = _envelope(grid=grid, absorber=supplied)
    elif path == "settings":
        simulation = _envelope(grid=grid, settings=_settings(absorber=supplied))
    else:
        simulation = _envelope(grid=grid)
        simulation.settings = _settings(absorber=supplied)
    moved = simulation.grid
    expected = absorber(moved, boundary_N=5)
    assert not np.array_equal(expected.spectral_rate, supplied.spectral_rate)
    used = simulation.settings.absorber
    assert used is not None
    assert np.array_equal(used.band_mask, moved.active_mask)
    assert np.array_equal(used.spectral_rate, expected.spectral_rate)
    assert np.array_equal(used.temporal_rate, supplied.temporal_rate)
    assert used.reference_length == supplied.reference_length
    tables = crystal_tables_of(simulation.translate().route)
    assert tables is not None
    assert np.array_equal(tables.spectral_rate, expected.spectral_rate)


def test_the_derived_record_refuses_the_requested_grid():
    # metadata_for derives an envelope run's record on the grid it is given; the
    # requested grid, not the moved one the problem was translated on, would record
    # no carrier shift and the requested carrier's feedback frequency: refused by
    # name. The simulation's own grid gives the record Simulation.metadata writes.
    simulation = _envelope()
    problem, request = simulation.translate(), simulation.run_request()
    with pytest.raises(DriverError, match=r"not the one this crystal problem"):
        metadata_for(problem, request, REQUESTED)
    derived = metadata_for(problem, request, simulation.grid).crystal
    expected = simulation.metadata().crystal
    assert derived is not None and expected is not None
    assert derived["carrier"] == expected["carrier"]


WALKOFF = 2e-14
"""A test value of the temporal collar's walk-off, s."""


def _on_the_moved_grid(case: str):
    """An absorber built on REQUESTED's moved grid, by name."""
    moved = moved_grid(REQUESTED)
    return {
        "collar": lambda: absorber(moved, boundary_N=5),
        "custom 1": lambda: custom_absorber(moved, 1.0),
        "custom 1e5": lambda: custom_absorber(moved, 1e5),
        "custom 1e6": lambda: custom_absorber(moved, 1e6),
        "walk-off custom": lambda: custom_absorber(
            moved, 1e6, collar=absorber(moved, walkoff=WALKOFF)
        ),
    }[case]()


@pytest.mark.parametrize(
    "case", ["collar", "custom 1", "custom 1e5", "custom 1e6", "walk-off custom"]
)
def test_an_absorber_of_the_moved_grid_is_taken_as_it_is(case):
    # Built on the moved grid, the absorber is the run's already, a user's rate
    # beside the collar included, however strong (the collar's part is matched to a
    # rounding of the sum) and on a collar sized by a walk-off, whose reference
    # length the user's rate raises (the collar's length is fitted): kept, by
    # identity.
    supplied = _on_the_moved_grid(case)
    assert _envelope(absorber=supplied).settings.absorber is supplied


def test_an_absorber_without_a_spectral_rate_keeps_none_on_the_moved_grid():
    # One with no spectral rate on the requested grid keeps none on the moved one,
    # under the moved band mask, with its temporal rates.
    collar = absorber(REQUESTED)
    silent = dataclasses.replace(collar, spectral_rate=np.zeros(REQUESTED.n_omega))
    used = _envelope(absorber=silent).settings.absorber
    assert used is not None and not np.any(used.spectral_rate)
    assert np.array_equal(used.band_mask, moved_grid(REQUESTED).active_mask)
    assert np.array_equal(used.temporal_rate, collar.temporal_rate)


def test_a_scaled_collar_of_the_requested_grid_is_rebuilt_at_its_own_length():
    # A collar scaled by hand on FAR, whose active mask the move leaves as it is, is
    # identified by the length that fits it (twice the stored one, for half the
    # rate) and rebuilt there on the moved grid: half the moved grid's collar, to a
    # rounding, where copied by index it was wrong by 23 % on 9 collar bins.
    collar = absorber(FAR)
    half = dataclasses.replace(collar, spectral_rate=0.5 * collar.spectral_rate)
    simulation = _envelope(grid=FAR, absorber=half)
    used = simulation.settings.absorber
    assert used is not None
    expected = absorber(simulation.grid, boundary_length=2.0 * collar.reference_length)
    np.testing.assert_allclose(used.spectral_rate, expected.spectral_rate, rtol=1e-14)
    # Relative alone (atol=0): the requested grid's half collar, copied by index,
    # differs from the rebuilt one by far more than 0.1 % on its collar bins.
    assert not np.allclose(
        half.spectral_rate, expected.spectral_rate, rtol=1e-3, atol=0.0
    )


def test_an_absorber_is_kept_as_it_is_when_the_carrier_does_not_move():
    # A grid already on the lattice is not moved, so nothing is rebuilt or refused:
    # a rescaled collar and a strong user's rate run as given.
    grid = moved_grid(REQUESTED)
    assert moved_grid(grid) is grid  # the premise: on the lattice
    collar = absorber(grid)
    for supplied in (
        dataclasses.replace(collar, spectral_rate=0.5 * collar.spectral_rate),
        custom_absorber(grid, 1e5),
        custom_absorber(grid, 1e6, collar=absorber(grid, walkoff=WALKOFF)),
    ):
        assert _envelope(grid=grid, absorber=supplied).settings.absorber is supplied


def test_settings_resolved_with_no_requested_grid_keep_the_absorber_as_given():
    # Given no requested grid, the envelope grid is taken as the run's own: there
    # is no move to rebuild the absorber for, so it is kept, by identity.
    grid = moved_grid(REQUESTED)
    supplied = absorber(grid)
    settings = crystal_route.resolved_settings(
        _settings(), grid, PlaneWaveGrid(), absorber=supplied
    )
    assert settings.absorber is supplied


@pytest.mark.usefixtures("no_tables")
def test_an_absorber_that_cannot_be_moved_with_the_carrier_is_refused():
    # A user's spectral rate is given per bin of the requested grid, and a rate built
    # on another grid is not this one's: neither can be rebuilt on the moved grid,
    # and the refusal says how to build one there. Identified by the requested
    # grid's collar, or by a band mask other than the moved grid's.
    for grid, supplied in (
        (REQUESTED, custom_absorber(REQUESTED, 1.0)),
        (
            REQUESTED,
            custom_absorber(
                REQUESTED, 1e6, collar=absorber(REQUESTED, walkoff=WALKOFF)
            ),
        ),
        # FAR's active mask does not move: identified by its fitted collar alone.
        (FAR, custom_absorber(FAR, 1e6, collar=absorber(FAR, walkoff=WALKOFF))),
        (REQUESTED, absorber(FAR)),
    ):
        with pytest.raises(DriverError) as refused:
            _envelope(grid=grid, absorber=supplied)
        assert "moved_grid(grid)" in str(refused.value)
        assert refused.value.parameter == "absorber"


@pytest.mark.usefixtures("no_tables")
def test_a_rate_that_is_no_collar_is_refused_with_the_custom_absorber_remedy():
    # A spectral rate of no known shape, even on the moved grid's band mask, cannot be
    # told from one built per bin of the requested grid, so it is not kept
    # unidentified after a move; the refusal names the way to give a rate of one's
    # own, custom_absorber on the moved grid, and that way is taken.
    moved = moved_grid(REQUESTED)
    collar = absorber(moved)
    flat = np.flatnonzero(moved.active_mask & (collar.spectral_rate == 0.0))[0]
    rate = collar.spectral_rate.copy()
    rate[flat] = 1.0  # 1/m, a test value: one bin off the collar's shape
    with pytest.raises(DriverError) as refused:
        _envelope(absorber=dataclasses.replace(collar, spectral_rate=rate))
    assert "custom_absorber(moved_grid(grid), rate, collar=...)" in str(refused.value)
    assert refused.value.parameter == "absorber"


def test_the_custom_absorber_remedy_is_taken_after_a_move():
    moved = moved_grid(REQUESTED)
    rate = np.zeros(moved.n_omega)
    rate[np.flatnonzero(moved.active_mask)[0]] = 1.0  # 1/m, a test value
    silent = absorber(moved)
    silent = dataclasses.replace(silent, spectral_rate=np.zeros(moved.n_omega))
    supplied = custom_absorber(moved, rate, collar=silent)
    assert _envelope(absorber=supplied).settings.absorber is supplied


SHORT = EnvelopeGrid.from_limits(LENGTH, 8e-7, (7e-7, 9e-7), 6e-14, thg=True)
"""800 nm, 700 to 900 nm, 60 fs: 32 coarse samples, 3 on each edge of the collar."""


@pytest.mark.usefixtures("no_tables")
@pytest.mark.parametrize("keywords", [{}, {"absorber": False}], ids=["default", "off"])
def test_a_collar_too_short_for_a_taper_is_refused_by_the_grid(keywords):
    # The collar is wide enough by fraction but spans too few coarse samples for a
    # taper, so the default absorber is spectral-only and no absorber has temporal
    # rates: the refusal names the grid and the remedy that works.
    moved = moved_grid(SHORT)
    assert collar_qualifies(moved)  # the premise: refused by samples, not by width
    assert not driver_settings.default_collar(moved).temporal
    with pytest.raises(GridError, match="spans 3 grid samples"):
        absorber(moved)
    with pytest.raises(DriverError) as refused:
        _envelope(grid=SHORT, **keywords)
    assert "longer time window (trange)" in str(refused.value)
    assert "at least 4 coarse samples" in str(refused.value)
    assert refused.value.parameter == "grid"
    # The remedy: a longer window at the same band holds a temporal taper.
    longer = EnvelopeGrid.from_limits(LENGTH, 8e-7, (7e-7, 9e-7), 9e-14, thg=True)
    assert driver_settings.default_collar(moved_grid(longer)).temporal


@pytest.mark.usefixtures("no_tables")
def test_a_statistic_is_refused_for_the_run_s_kind():
    # On a line the route's reasons are a line's: fwhm_r is refused there by the
    # envelope grid's reason, where a plane wave would refuse it as a plane wave.
    names = ("energy", "fwhm_r")
    line_text = crystal_refusal(names, "line", "envelope")
    plane_text = crystal_refusal(names, "plane_wave", "envelope")
    assert line_text is not None and line_text != plane_text  # the premise
    with pytest.raises(DriverError) as refused:
        _envelope("line", settings=_settings(stats=StatsSpec(names=names)))
    assert str(refused.value) == line_text
    assert refused.value.parameter == "stats"


@pytest.mark.usefixtures("as_production", "no_tables")
def test_a_grid_of_another_type_is_refused_by_name():
    with pytest.raises(DriverError, match="FieldGrid or an EnvelopeGrid, got Plane"):
        _envelope(grid=PlaneWaveGrid())  # pyright: ignore[reportArgumentType]


def test_default_statistics_on_an_envelope_grid():
    # The route's defaults less those it refuses there, and no boundary monitor.
    simulation = _envelope()
    stats = simulation.settings.stats
    assert stats is not None and stats.names == ENVELOPE_DEFAULTS
    assert simulation.settings.boundary_check is None
    assert simulation._boundary_monitor() is None  # pyright: ignore[reportPrivateUsage]
    # The default check given explicitly is the default, compared by equality: an
    # equal but distinct object in the settings is dropped as the default is.
    given = _envelope(boundary_check=BoundaryCheck())
    assert given.settings.boundary_check is None
    distinct = BoundaryCheck()
    assert distinct == DEFAULT_BOUNDARY_CHECK and distinct is not DEFAULT_BOUNDARY_CHECK
    held = _envelope(settings=_settings(boundary_check=distinct))
    assert held.settings.boundary_check is None
    # The default statistics are the route's defaults less the refused ones.
    assert (
        tuple(
            name
            for name in default_spec("crystal").names
            if name not in CRYSTAL_ENVELOPE_REFUSED
        )
        == ENVELOPE_DEFAULTS
    )


def test_assigned_settings_on_an_envelope_grid():
    # Settings assigned to an envelope simulation are resolved as the constructor's.
    simulation = _envelope()
    simulation.settings = _settings()
    stats = simulation.settings.stats
    assert stats is not None and stats.names == ENVELOPE_DEFAULTS
    assert simulation.settings.boundary_check is None
    assert simulation._boundary_monitor() is None  # pyright: ignore[reportPrivateUsage]
    names = ("energy", "peak_power_total")
    with pytest.raises(DriverError) as refused:
        simulation.settings = _settings(stats=StatsSpec(names=names))
    assert str(refused.value) == crystal_refusal(names, "plane_wave", "envelope")
    with pytest.raises(DriverError, match="does not run on an envelope grid"):
        simulation.settings = _settings(boundary_check=BoundaryCheck(budget=1e-4))


def test_memory_check_counts_the_envelope_buffers(monkeypatch):
    # The bound on an envelope grid is the per-sample rows, numpy_ref's seven-stage
    # march among them, plus the pass's node buffers at its chunk (the plane wave's
    # one node), twelve complex fine signals, and the n_to complex carrier: refused
    # one byte below it, admitted at it; the report prints the same figure.
    moved = moved_grid(REQUESTED)
    rows = construction_memory(
        n_columns=1, n_omega=moved.n_omega, integrator=RungeKutta()
    ).bound
    extra = 12 * 16 * moved.n_to + 16 * moved.n_to
    expected = rows + extra
    assert expected == (
        construction_memory(
            n_columns=1,
            n_omega=moved.n_omega,
            integrator=RungeKutta(),
            n_t=moved.n_t,
            n_to=moved.n_to,
            kind="envelope",
        ).bound
    )
    monkeypatch.setattr(memory_route, "_memory_limit", lambda: expected - 1)
    with pytest.raises(DriverError, match=rf"\({expected} B\)") as refused:
        _envelope()
    text = str(refused.value)
    assert f"n_to = {moved.n_to}" in text
    assert "a smaller ffac, as far as the temporal rules admit" in text
    assert "the rest by the backend's march and the run's record." in text
    assert "on the envelope grid the pass's node buffers and the carrier" in text
    monkeypatch.setattr(memory_route, "_memory_limit", lambda: expected)
    simulation = _envelope()
    spec = simulation.crystal
    assert spec is not None and spec.memory_limit == expected
    assert simulation.crystal_report().memory == expected


FIELD = FieldGrid.from_limits(LENGTH, WAVELENGTH, (5e-7, 2e-6), 1e-13)
"""The field-grid driver tests' grid."""


def test_field_grid_construction_unchanged(monkeypatch):
    # On a field grid nothing moves and nothing is reduced: the grid as given, the
    # route's default statistics and boundary check, and the memory bound the rows'
    # alone.
    simulation = _envelope(grid=FIELD)
    assert simulation.grid is FIELD
    spec = simulation.crystal
    assert spec is not None and spec.requested_grid is None
    assert (spec.frame.label, spec.frame.wavelength) == ("ordinary", WAVELENGTH)
    stats = simulation.settings.stats
    assert stats is not None and stats.names == default_spec("crystal").names
    assert simulation.settings.boundary_check == DEFAULT_BOUNDARY_CHECK
    assert simulation._boundary_monitor() is not None  # pyright: ignore[reportPrivateUsage]
    rows = construction_memory(
        n_columns=1,
        n_omega=FIELD.n_omega,
        integrator=RungeKutta(),
        n_t=FIELD.n_t,
        n_to=FIELD.n_to,
    ).bound
    monkeypatch.setattr(memory_route, "_memory_limit", lambda: rows)
    assert _envelope(grid=FIELD).crystal is not None
    monkeypatch.setattr(memory_route, "_memory_limit", lambda: rows - 1)
    with pytest.raises(DriverError, match=rf"\({rows} B\)") as refused:
        _envelope(grid=FIELD)
    assert str(refused.value).endswith(
        "lower bound (it leaves out the transients, the transforms' plans, the "
        "statistics and the fields the output keeps): use fewer transverse columns "
        "or frequency bins"
    )


def test_the_run_gate_refuses_an_envelope_statistic_first():
    # The driver's first door reads the grid's kind: a statistic the route refuses on
    # an envelope grid stops there, with the text the backend's door would give.
    simulation = _envelope()
    problem = simulation.translate()
    assert problem.grid_kind == "envelope"
    names = ("energy", "peak_power_total")
    later = statistics_unavailable(problem, list(names))
    assert later is not None and later == crystal_refusal(
        names, "plane_wave", "envelope"
    )
    record = dataclasses.replace(
        _example_metadata(), simulation_kind="crystal", crystal={"kind": "cartesian"}
    )
    with pytest.raises(DriverError) as refused:
        driver_run._refuse_unrunnable(  # pyright: ignore[reportPrivateUsage]
            problem,
            simulation.run_request(),
            StatsSpec(names=names),
            0,
            1,
            metadata=record,
        )
    assert str(refused.value) == later


@pytest.mark.medium  # a run through the driver and one through the backend
@pytest.mark.parametrize("kind", ["plane_wave", "line"])
def test_a_driver_run_equals_the_backend_run(kind):
    # The driver's run of an envelope crystal equals, bit for bit, the reference
    # backend's run of the problem assembled straight from the same inputs on the
    # moved grid; the premise, that the run changed the launch, is asserted.
    simulation = _envelope(kind)
    output = simulation.run()
    settings, spec = simulation.settings, simulation.crystal
    assert spec is not None
    problem, request = assemble_crystal(
        simulation.grid,
        PlaneWaveGrid() if kind == "plane_wave" else LINE,
        MEDIUM,
        ORIENTATION,
        spec.launch_state.state,
        frame=spec.frame,
        thresholds=TEST_THRESHOLDS,
        controller=PIController(rtol=1e-6, atol=0.0),
        save_planes=np.asarray(settings.save_planes),
        dz_max=LENGTH / STEPS,
        dz_init=LENGTH / STEPS,
        dz_min=settings.dz_min,
        schedule=settings.schedule,
        absorber=settings.absorber,
        absorber_scheme=settings.absorber_scheme or "nonlinear",
        spatial_absorber=spec.spatial_absorber,
        stats_spec=settings.stats,
    )
    backend = NumpyRefBackend(problem, request, grid=simulation.grid)
    backend.workspace.bind_crystal_statistics(mask_warning=1e-3)
    end = final_field(backend, problem, request, export=IDENTITY)
    ours = np.asarray(output.fields("fft")[-1])
    assert np.array_equal(ours, end)
    scale = float(np.max(np.abs(end)))
    assert np.max(np.abs(end - spec.launch_state.state)) > 1e-3 * scale
    assert set(ENVELOPE_DEFAULTS) <= set(output.stat_names)


# --- runs -----------------------------------------------------------------------

RUN_LENGTH = 2e-5
"""The runs' crystal length, m: 20 um."""

RUN_GRID = EnvelopeGrid.from_limits(RUN_LENGTH, 8e-7, (4e-7, 1e-6), 2e-13, thg=True)
"""800 nm, 400 nm to 1 um, 200 fs: carrier at bin 96, already on the lattice.

The 200 fs window keeps a 30 fs pulse's tails out of the temporal collar (the linear
run's premise below); in a 100 fs window the collar takes 5e-5 of its energy, which
the energy statistic alone cannot tell from a conservation defect, since the route
records no absorbed energy on an envelope grid."""

KERR_GRID = EnvelopeGrid.from_limits(
    RUN_LENGTH, 8e-7, (4e-7, 1e-6), 2e-13, thg=True, ffac=7.0
)
"""RUN_GRID sampled finely enough for the Kerr term's rule: carrier at 109.71 bins,
moved by 0.29 of a bin."""

RUN_PULSE = GaussianPulse(wavelength=9e-7, fwhm=30e-15, energy=1e3)
"""A 900 nm, 30 fs pulse of 1e3 J/m^2 (test values).

At 900 nm its second harmonic, 450 nm, lies inside the band, clear of the spectral
collar above 400 nm: at 800 nm the collar takes 1e-4 of the energy from the
harmonic's blue wing."""

HARMONIC_WINDOWS = np.array([[0.0, 3.0e15], [3.0e15, np.inf]])
"""Energy windows, rad/s: the pump (900 nm, 2.09e15) and its harmonic (4.19e15)."""


def _run_settings(steps: int | None, **overrides) -> SimulationSettings:
    """Settings of `steps` fixed steps over RUN_LENGTH, or adaptive for None."""
    fields: dict[str, object] = {
        "backend": "numpy_ref",
        "controller": PIController(rtol=1e-6, atol=0.0),  # a test tolerance
        "n_save": 2,
        "stats": StatsSpec(
            names=("energy", "branch_energy", "energy_window"),
            energy_windows=HARMONIC_WINDOWS,
        ),
    }
    if steps is None:
        fields |= {"dz_init": RUN_LENGTH, "dz_max": RUN_LENGTH}
    else:
        fields |= {
            "schedule": FixedSchedule.uniform(0.0, RUN_LENGTH, RUN_LENGTH / steps),
            "dz_init": RUN_LENGTH / steps,
            "dz_max": RUN_LENGTH / steps,
        }
    fields.update(overrides)
    return SimulationSettings(**fields)  # pyright: ignore[reportArgumentType]


def _run(grid: EnvelopeGrid, medium, steps: int | None, **keywords):
    """Run RUN_PULSE through `medium` on `grid`; return the simulation and output."""
    thresholds = KERR_TEST_THRESHOLDS if medium.chi3 else TEST_THRESHOLDS
    simulation = Simulation.from_crystal(
        grid,
        PlaneWaveGrid(),
        medium,
        ORIENTATION,
        CrystalLaunch.ordinary(RUN_PULSE),
        thresholds=thresholds,
        settings=_run_settings(steps),
        mask_warning=1e-3,
        launch_budget=1e-6,
        **keywords,
    )
    return simulation, simulation.run()


def _drift(output) -> float:
    """The relative change of the energy statistic from the entrance to the exit."""
    energy = np.asarray(output["stats/energy"])
    return float(energy[-1] / energy[0] - 1.0)


def _assert_inert_absorber(grid: EnvelopeGrid, **keywords) -> None:
    """Premise: with no tensor the run keeps its energy to rounding.

    The run then multiplies each sample by exp(D h), |.| = 1 on the band: only
    rounding moves the energy, gamma of the samples times the stages (as the
    field-grid run test bounds it). So the absorbers act on nothing the pulse
    holds (measured 2.6e-15 on RUN_GRID). The fixed-step runs rely on this: their
    steps (2.5 and 5 um) exceed the in-stage temporal absorber's explicit stability
    limit, ``stable_step`` of its rate (0.52 um on RUN_GRID's moved grid), which is
    harmless only while the temporal collar holds nothing; a pulse reaching the
    collar on these steps would grow there.
    """
    _, output = _run(grid, uniaxial_medium(1.66, 1.55), 4, **keywords)
    assert abs(_drift(output)) <= gamma(6 * 4 * grid.n_omega)


@pytest.mark.medium
def test_from_crystal_runs_on_an_envelope_grid():
    # SEP 8 section 4.9, through the driver, under the default scheme, DOPRI5
    # (order 5). With the absorbers inert on this pulse (the premise), the energy
    # drift is the stepper's error alone. The test pins convergence faster than
    # third order, the fall of a fourth-order scheme, drift(8) <= drift(4) / 2^4,
    # which a conservation defect's floor or a third-order scheme (a fall of 8)
    # would fail (measured 3.37e-7 and 2.75e-9, a fall of 123); and the same of the
    # final state against a 32-step run (measured 2.0e-7 and 3.9e-9 of its peak, a
    # fall of 52, the reference's own error 8.9e-11). Four steps are not yet in the
    # asymptotic regime, so neither fall is a clean power of two.
    _assert_inert_absorber(RUN_GRID)
    drifts, ends = [], []
    for steps in (4, 8, 32):
        simulation, output = _run(RUN_GRID, MEDIUM, steps)
        assert simulation.grid is RUN_GRID  # on the lattice already: not moved
        windows = np.asarray(output["stats/energy_window"])[-1].sum(axis=-1)
        energy = np.asarray(output["stats/energy"])[-1]
        assert windows[1] / energy > 1e-6  # the premise: the tensor converts
        drifts.append(abs(_drift(output)))
        ends.append(np.asarray(output.fields("fft")[-1]))
    assert drifts[0] > 1e3 * gamma(6 * 4 * RUN_GRID.n_omega)  # the error is seen
    assert drifts[1] <= drifts[0] / 2**4
    peak = float(np.max(np.abs(ends[2])))
    errors = [float(np.max(np.abs(end - ends[2]))) / peak for end in ends[:2]]
    assert errors[1] <= errors[0] / 2**4


def _spectral_free(grid: EnvelopeGrid):
    """The default absorber of `grid`'s moved grid with no spectral rate.

    The temporal collar stays, as the route requires. The spectral collar takes
    1.3e-9 of the energy from this Kerr run's broadened spectrum (measured: the
    floor drift(16) = -1.3e-9 vanishes to 4.9e-12 without it), a removal the energy
    statistic cannot tell from a conservation defect.
    """
    boundary = absorber(moved_grid(grid))
    return dataclasses.replace(
        boundary, spectral_rate=np.zeros_like(boundary.spectral_rate)
    )


@pytest.mark.medium
def test_kerr_runs_on_an_envelope_grid():
    # SEP 8 section 4.10: the tensor and the Kerr term on a moved grid, every Kerr
    # group formed (3 l is not above h). The same two-level check of the energy
    # drift under DOPRI5, faster than third order (measured 6.7e-7 and 4.8e-9, a
    # fall of 140); the premise that the Kerr term acts: its run ends
    # away from the tensor's alone by more than 1e-3 of the field.
    boundary = _spectral_free(KERR_GRID)
    _assert_inert_absorber(KERR_GRID, absorber=boundary)
    drifts, ends = [], []
    for steps in (4, 8):
        simulation, output = _run(KERR_GRID, KERR_MEDIUM, steps, absorber=boundary)
        assert not carrier_lattice(KERR_GRID).on_lattice
        moved = simulation.grid
        assert isinstance(moved, EnvelopeGrid)
        assert carrier_lattice(moved).on_lattice  # the premise: moved
        drifts.append(abs(_drift(output)))
        ends.append(np.asarray(output.fields("fft")[-1]))
    tables = crystal_tables_of(simulation.translate().route)
    assert tables is not None and tables.kerr_harmonics
    _, alone = _run(KERR_GRID, MEDIUM, 4, absorber=boundary)
    quadratic = np.asarray(alone.fields("fft")[-1])
    assert np.max(np.abs(ends[0] - quadratic)) > 1e-3 * np.max(np.abs(quadratic))
    assert drifts[0] > 1e3 * gamma(6 * 4 * KERR_GRID.n_omega)
    assert drifts[1] <= drifts[0] / 2**4


@pytest.mark.medium
def test_adaptive_steps_on_an_envelope_grid():
    # The controller's norm is the plain Euclidean norm of the spectral samples on
    # the norm mask, with no weights by grid kind (numpy_ref passes/stepping.py
    # error_norm), so it reads an envelope state as it reads a field one. The first
    # step is the whole crystal, which alone leaves 1.9e-3 of the field and 2.6e-5
    # of the energy wrong, so the controller has to cut it. Its run ends with the
    # energy of the fixed 8-step run within its tolerance rtol (measured 5.2e-8
    # apart), and its field within rtol of the fixed 16-step run's (measured
    # 1.06e-7; the 16-step run is within 3.4e-10 of one of 128 steps). That the
    # global error stays within the local tolerance is not a guarantee: measured
    # 0.1 rtol here and 0.2 rtol at rtol = 1e-4.
    rtol = 1e-6
    _, fixed = _run(RUN_GRID, MEDIUM, 8)
    _, adaptive = _run(RUN_GRID, MEDIUM, None)
    end = np.asarray(adaptive["stats/energy"])[-1]
    reference = np.asarray(fixed["stats/energy"])[-1]
    assert abs(end / reference - 1.0) <= rtol
    _, fine = _run(RUN_GRID, MEDIUM, 16)
    field = np.asarray(adaptive.fields("fft")[-1])
    exact = np.asarray(fine.fields("fft")[-1])
    assert np.linalg.norm(field - exact) <= rtol * np.linalg.norm(exact)
    assert np.asarray(adaptive["z"])[-1] == RUN_LENGTH


def _read(path, key) -> np.ndarray:
    with h5py.File(path, "r") as file:
        dataset = file[key]
        assert isinstance(dataset, h5py.Dataset), key
        return np.asarray(dataset[()])


def _planed_envelope(**keywords) -> Simulation:
    """A run on REQUESTED of 4 fixed steps saving a plane after each."""
    planes = [LENGTH / 4, LENGTH / 2, 3 * LENGTH / 4]
    settings = _settings(
        n_save=5,
        schedule=FixedSchedule.uniform(0.0, LENGTH, LENGTH / STEPS, save_planes=planes),
    )
    return _envelope(settings=settings, **keywords)


@pytest.mark.medium
def test_resume_repeats_the_move(tmp_path):
    # A simulation built again from the same requested grid moves it to the same
    # grid: the same configuration hash, and a run stopped after its second saved
    # plane, resumed by a fresh simulation, equals the unbroken run bit for bit:
    # the field, the planes and every statistic.
    simulation = _planed_envelope()
    again = _planed_envelope()
    assert again.grid is not simulation.grid
    assert again.grid.omega0 == simulation.grid.omega0 != REQUESTED.omega0
    assert (
        again.metadata().configuration_hash()
        == simulation.metadata().configuration_hash()
    )
    whole, part = tmp_path / "whole.h5", tmp_path / "part.h5"
    simulation.run(whole)
    with pytest.raises(CrashError):
        simulation.run(part, progress=Interrupt(2))  # after its second saved plane
    assert _read(part, "z").size == 3  # the entrance and two planes
    again.run(part, resume=True)
    with h5py.File(whole, "r") as file:
        keys = ["field", "z", *(f"stats/{name}" for name in file["stats"])]  # pyright: ignore[reportGeneralTypeIssues]
    assert "stats/energy" in keys
    for key in keys:
        assert np.array_equal(_read(part, key), _read(whole, key)), key


# --- report and record ---------------------------------------------------------------

SKIPPING = EnvelopeGrid.from_limits(LENGTH, 8e-7, (7e-7, 9e-7), 1e-13, thg=True)
"""800 nm, 700 to 900 nm: an active band of 1.8 um to 636 nm, under a factor 3."""


def _band(grid: EnvelopeGrid) -> tuple[int, int]:
    """The lowest and highest active bins omega / d_omega, read off the axis."""
    bins = np.rint(grid.omega[grid.active_mask] / grid.d_omega).astype(int)
    return int(bins.min()), int(bins.max())


def _rows(report) -> dict[str, str]:
    """The report's printed rows, each value joined onto one line."""
    _, rows = report._describe()  # pyright: ignore[reportPrivateUsage]
    return {key: " ".join(str(value).split()) for key, value in rows}


def test_report_prints_the_shift():
    # SEP 8 section 5.5: the report states the requested and used carriers, the
    # shift between them in rad/s and in bins (at most half a bin), the used bin,
    # the temporal rule's numbers and the statistics the defaults leave out.
    simulation = _envelope()
    grid = simulation.grid
    assert isinstance(grid, EnvelopeGrid)
    report = simulation.crystal_report()
    shift = grid.omega0 - REQUESTED.omega0
    assert report.carrier_shift == shift
    spacing = REQUESTED.d_omega
    assert report.bin_spacing == spacing
    assert abs(shift) <= spacing / 2
    # Independently of the lattice helper: the requested carrier in bins, rounded.
    mu = REQUESTED.omega0 / spacing
    assert report.carrier_bin == round(mu) == 40
    assert math.isclose(shift / spacing, round(mu) - mu, rel_tol=1e-9)
    assert report.requested_reference_wavelength == WAVELENGTH
    # The feedback estimate is the moved grid's, as the simulation's repr shows its
    # reference; the report's repr and carrier row tie the two together.
    assert report.feedback_wavelength == grid.reference_wavelength != WAVELENGTH
    assert "reference=1.036 um" in repr(simulation)
    assert repr(report).endswith(", carrier moved -0.2516 bin from 1030 nm)")
    lowest, highest = _band(grid)
    assert report.band_bins == (lowest, highest)
    assert report.fine_samples == grid.n_to
    assert report.skipped_terms == ()
    assert report.left_out == ("peak_power_total", "absorbed_power", "absorbed_energy")
    rows = _rows(report)
    used = grid.reference_wavelength * 1e9
    assert rows["carrier"] == (
        "moved onto the frequency lattice (SEP 8 section 5.5): requested 1030 nm, "
        f"used {used:.6g} nm at bin 40. Shift {shift:.6g} rad/s, "
        f"{shift / spacing:+.4f} of the bin spacing {spacing:.6g} rad/s."
    )
    assert f"{shift / spacing:+.4f}" == "-0.2516"
    assert rows["temporal rules"] == (
        f"n_to = {grid.n_to} fine samples; the active band lies on absolute bins "
        f"{lowest} to {highest} (omega / d_omega). Quadratic rule: n_to above 2 x "
        f"{highest} - {lowest} = {2 * highest - lowest}."
    )
    assert grid.n_to > 2 * highest - lowest  # the rule the report states holds
    assert rows["left out"] == (
        "peak_power_total, absorbed_power, absorbed_energy: default statistics of "
        "the crystal route that it refuses on an envelope grid. The run has no "
        "boundary monitor."
    )
    # Statistics named by the settings: nothing is left out of them, and the row
    # says only that the run has no boundary monitor.
    named = _envelope(
        settings=_settings(stats=StatsSpec(names=("energy", "spectral_flux")))
    ).crystal_report()
    assert named.left_out == ()
    assert _rows(named)["left out"] == "The run has no boundary monitor."
    # The default names with energy windows are statistics the settings name, not
    # the defaults: the report does not say the defaults left anything out.
    windows = StatsSpec(
        names=ENVELOPE_DEFAULTS, energy_windows=np.array([[1e15, 3e15]])
    )
    windowed = _envelope(settings=_settings(stats=windows)).crystal_report()
    assert windowed.left_out == ()
    assert _rows(windowed)["left out"] == "The run has no boundary monitor."


def test_the_skipped_row_names_bin_zero_where_the_support_ends_on_it():
    # At h = 2 l the doubly conjugated group's support ends on bin 0, which the mask
    # diagnostic weighs at one quarter, so the row says its share leaves that bin
    # out; one bin lower the support ends below zero, weighed 0, and the row does
    # not.
    name = KERR_HARMONIC_GROUPS[1]
    text = crystal_route._skipped_text(name, 10, 20)
    assert text.endswith("leaves out its part at bins 0 to 0.")
    assert "leaves out" not in crystal_route._skipped_text(name, 10, 19)


SKIPPED_SENTENCE = (
    "The mask diagnostic's share above the band therefore leaves out the third "
    "harmonic generated there: a small share above the band does not mean that "
    "none is generated."
)


def _kerr_report(grid: EnvelopeGrid):
    """The report of a Kerr run on `grid`, and its tables."""
    simulation = Simulation.from_crystal(
        grid,
        PlaneWaveGrid(),
        KERR_MEDIUM,
        ORIENTATION,
        CrystalLaunch.ordinary(GaussianPulse(wavelength=8e-7, fwhm=30e-15, energy=1.0)),
        thresholds=KERR_TEST_THRESHOLDS,
        settings=_settings() if grid.length == LENGTH else _run_settings(4),
        mask_warning=1e-3,
        launch_budget=1e-6,
    )
    tables = crystal_tables_of(simulation.translate().route)
    assert tables is not None
    return simulation.crystal_report(), tables, simulation.grid


def test_report_names_skipped_terms():
    # SEP 8 section 4.10: on a band under a factor 3 (3 l > h) the Kerr term's
    # groups at +/- 2 omega0 lie wholly off it and are skipped; the report names
    # both, each with its support and the condition, says that the mask
    # diagnostic's share above the band then leaves the third harmonic out, and
    # states that the Kerr term's rule does not apply. On a wider band (and without
    # a Kerr term) nothing is skipped and the sentence is absent.
    report, tables, grid = _kerr_report(SKIPPING)
    assert isinstance(grid, EnvelopeGrid)
    lowest, highest = _band(grid)
    assert 3 * lowest > highest  # the premise, read off the axis
    assert not tables.kerr_harmonics
    assert report.skipped_terms == (
        "Kerr third-harmonic group",
        "Kerr doubly conjugated group",
    )
    rows = _rows(report)
    condition = f"since 3 x {lowest} = {3 * lowest} is above {highest}"
    assert rows["Kerr third-harmonic group"] == (
        f"not evaluated: its support, absolute bins {3 * lowest} to {3 * highest}, "
        f"lies wholly above the band ({lowest} to {highest}), {condition} (SEP 8 "
        f"section 4.10). {SKIPPED_SENTENCE}"
    )
    assert 0 <= highest - 2 * lowest < lowest  # below the band, its top above 0
    assert rows["Kerr doubly conjugated group"] == (
        f"not evaluated: its support, absolute bins {lowest - 2 * highest} to "
        f"{highest - 2 * lowest}, lies wholly below the band ({lowest} to "
        f"{highest}), {condition} (SEP 8 section 4.10). The mask diagnostic's share "
        "below the band therefore leaves out its part at bins 0 to "
        f"{highest - 2 * lowest}."
    )
    assert rows["temporal rules"].endswith(
        f"Kerr rule (n_to above 3 x {highest} - {lowest} = {3 * highest - lowest}): "
        "not applied, since the Kerr term's groups at +/- 2 omega0 are skipped."
    )
    # The grid is on the lattice as requested: the report says it was not moved.
    bin_ = round(grid.omega0 / grid.d_omega)
    assert SKIPPING.omega0 == grid.omega0 and report.carrier_shift == 0.0
    assert rows["carrier"] == (
        "on the frequency lattice as requested (SEP 8 section 5.5): "
        f"{SKIPPING.reference_wavelength * 1e9:.6g} nm at bin {bin_}, not moved."
    )
    assert repr(report).endswith(f", carrier on bin {bin_} as requested)")
    assert str(report).count("does not mean that") == 1
    # Every group formed: a band over a factor 3.
    report, tables, grid = _kerr_report(KERR_GRID)
    assert isinstance(grid, EnvelopeGrid)
    lowest, highest = _band(grid)
    assert 3 * lowest <= highest and tables.kerr_harmonics
    assert report.skipped_terms == ()
    rows = _rows(report)
    assert rows["temporal rules"].endswith(
        f"Kerr rule: n_to above 3 x {highest} - {lowest} = {3 * highest - lowest}."
    )
    assert "group" not in " ".join(rows)
    assert "does not mean that" not in str(report)
    # No Kerr term: no Kerr rule and nothing skipped.
    report = _envelope().crystal_report()
    assert report.skipped_terms == ()
    assert "Kerr" not in str(report)


@pytest.mark.medium
def test_file_stores_requested_and_used_carrier(tmp_path):
    # SEP 8 section 5.6: an envelope run's file holds the carrier group: the
    # requested and used wavelengths (m), the shift (rad/s) and the used bin, read
    # back with h5py alone, and the reader returns the requested wavelength.
    simulation = _envelope()
    grid = simulation.grid
    path = tmp_path / "run.h5"
    simulation.run(path)
    expected = {
        "requested_reference_wavelength": (WAVELENGTH, "m"),
        "reference_wavelength": (grid.reference_wavelength, "m"),
        "shift": (grid.omega0 - REQUESTED.omega0, "rad/s"),
        "bin": (40, "index"),
    }
    assert expected["reference_wavelength"][0] != WAVELENGTH  # the premise: moved
    with h5py.File(path, "r") as file:
        group = file["crystal/carrier"]
        assert isinstance(group, h5py.Group)
        assert set(group) == set(expected)
        for name, (value, units) in expected.items():
            dataset = group[name]
            assert isinstance(dataset, h5py.Dataset)
            assert dataset[()].item() == value, name
            assert dataset.attrs["units"] == units, name
    with open_file(path) as handler:
        metadata = handler.metadata
    assert metadata is not None and metadata.crystal is not None
    assert requested_frame_wavelength(metadata.crystal) == WAVELENGTH


@pytest.mark.medium
def test_rebuild_from_a_file_grid(tmp_path):
    # The grid read back from an envelope file is the moved one, on the lattice.
    # Rebuilt from it with the default frame, the run is framed at the moved
    # carrier, not the requested one the file's run was framed at: the resume key
    # holds the frame, so its resume is refused, naming the frame's wavelength.
    # Rebuilt with the frame at the file's requested carrier, it resumes, and the
    # run equals the unbroken one bit for bit.
    simulation = _planed_envelope()
    whole, part = tmp_path / "whole.h5", tmp_path / "part.h5"
    simulation.run(whole)
    with pytest.raises(CrashError):
        simulation.run(part, progress=Interrupt(2))
    with open_file(part) as handler:
        metadata = handler.metadata
    assert metadata is not None and metadata.crystal is not None
    grid = grid_from_record(metadata.grid)
    assert isinstance(grid, EnvelopeGrid)
    assert carrier_lattice(grid).on_lattice
    assert grid.omega0 == simulation.grid.omega0
    with pytest.raises(OutputError, match="cannot be resumed") as refused:
        _planed_envelope(grid=grid).run(part, resume=True)
    assert "crystal.frame.wavelength" in str(refused.value)
    requested = requested_frame_wavelength(metadata.crystal)
    assert requested is not None and requested == WAVELENGTH
    frame = CrystalFrame.branch("ordinary", wavelength=requested)
    _planed_envelope(grid=grid, frame=frame).run(part, resume=True)
    with h5py.File(whole, "r") as file:
        keys = ["field", "z", *(f"stats/{name}" for name in file["stats"])]  # pyright: ignore[reportGeneralTypeIssues]
    for key in keys:
        assert np.array_equal(_read(part, key), _read(whole, key)), key


EDGE_ULP = EnvelopeGrid.from_limits(LENGTH, 790e-9, (6.9e-7, 9.1e-7), 2.5e-13, thg=True)
"""790 nm, 690 to 910 nm, 250 fs: half of n_t dt is an ulp from the collar's edge."""


def _planed_edge_ulp(grid: TimeGrid, **keywords) -> Simulation:
    """A run of 4 fixed steps on `grid` about 790 nm, saving a plane after each."""
    planes = [LENGTH / 4, LENGTH / 2, 3 * LENGTH / 4]
    settings = _settings(
        n_save=5,
        schedule=FixedSchedule.uniform(0.0, LENGTH, LENGTH / STEPS, save_planes=planes),
    )
    pulse = GaussianPulse(wavelength=790e-9, fwhm=30e-15, energy=1.0)
    return Simulation.from_crystal(
        grid,
        PlaneWaveGrid(),
        MEDIUM,
        ORIENTATION,
        CrystalLaunch.ordinary(pulse),
        thresholds=TEST_THRESHOLDS,
        settings=settings,
        mask_warning=1e-3,
        launch_budget=1e-6,
        **keywords,
    )


@pytest.mark.medium
def test_a_rebuild_from_the_file_grid_resumes_where_the_collar_edge_rounds(tmp_path):
    # On this grid half of n_t dt differs from the collar's edge, half of n_to dt_fine,
    # by an ulp. The file's grid comes back equal to the run's all the same, so a run
    # rebuilt from it with the file's frame resumes and equals the unbroken run bit
    # for bit, and the original run's crystal is admitted on it.
    simulation = _planed_edge_ulp(EDGE_ULP)
    grid = simulation.grid
    assert isinstance(grid, EnvelopeGrid)
    record = GridRecord.from_grid(grid)
    assert 0.5 * record.n_t * record.dt != grid.t_collar.zero_high  # the premise
    whole, part = tmp_path / "whole.h5", tmp_path / "part.h5"
    simulation.run(whole)
    with pytest.raises(CrashError):
        simulation.run(part, progress=Interrupt(2))
    with open_file(part) as handler:
        metadata = handler.metadata
    assert metadata is not None and metadata.crystal is not None
    rebuilt = grid_from_record(metadata.grid)
    assert rebuilt.t_collar == grid.t_collar
    spec = simulation.crystal
    assert spec is not None
    Simulation(rebuilt, (), (), spec.launch, settings=_settings(), crystal=spec)
    requested = requested_frame_wavelength(metadata.crystal)
    assert requested is not None and requested == 790e-9
    frame = CrystalFrame.branch("ordinary", wavelength=requested)
    _planed_edge_ulp(rebuilt, frame=frame).run(part, resume=True)
    with h5py.File(whole, "r") as file:
        keys = ["field", "z", *(f"stats/{name}" for name in file["stats"])]  # pyright: ignore[reportGeneralTypeIssues]
    for key in keys:
        assert np.array_equal(_read(part, key), _read(whole, key)), key


def _rebuilt(path) -> Simulation:
    """The run of `path`'s file rebuilt from its grid and frame, as the manual says.

    In the dispersive crystal, so that the frame's wavelength changes the run.
    """
    with open_file(path) as handler:
        metadata = handler.metadata
    assert metadata is not None and metadata.crystal is not None
    stored = metadata.crystal["frame"]
    assert isinstance(stored, dict)
    wavelength = requested_frame_wavelength(metadata.crystal)
    assert wavelength is not None
    frame = CrystalFrame.branch(
        stored["label"],
        wavelength=wavelength,
        plane_normal_axis=stored["plane_normal_axis"],
    )
    grid = grid_from_record(metadata.grid)
    return _envelope(grid=grid, medium=DISPERSIVE, frame=frame)


def _carrier_of(path) -> dict[str, float]:
    """The file's carrier group, read with h5py alone."""
    names = ("requested_reference_wavelength", "reference_wavelength", "shift", "bin")
    return {name: _read(path, f"crystal/carrier/{name}").item() for name in names}


@pytest.mark.medium  # four runs: about 1 s
def test_a_chain_of_rebuilds_keeps_the_requested_frame(tmp_path):
    # Built at 1030 nm (moved by -0.25 of a bin) in a dispersive crystal, run, and
    # rebuilt twice in turn from each file's grid with the reader's frame: the
    # frame stays the requested one in every file, and the third run equals the
    # first bit for bit. Each file's carrier group states the grid its run was
    # built from: the second's is the lattice grid, with shift 0.
    first = _envelope(medium=DISPERSIVE)
    grid = first.grid
    assert grid.reference_wavelength != WAVELENGTH  # the premise: moved
    paths = [tmp_path / f"run{index}.h5" for index in range(3)]
    first.run(paths[0])
    second = _rebuilt(paths[0])
    second.run(paths[1])
    third = _rebuilt(paths[1])
    third.run(paths[2])
    for simulation in (second, third):
        spec = simulation.crystal
        assert spec is not None and spec.frame.wavelength == WAVELENGTH
        assert simulation.grid.omega0 == grid.omega0
    for key in ("field", "z"):
        assert np.array_equal(_read(paths[2], key), _read(paths[0], key)), key
    assert _carrier_of(paths[0])["requested_reference_wavelength"] == WAVELENGTH
    assert _carrier_of(paths[1]) == {
        "requested_reference_wavelength": grid.reference_wavelength,
        "reference_wavelength": grid.reference_wavelength,
        "shift": 0.0,
        "bin": 40,
    }
    # The premise: framed at the moved carrier instead, the run differs visibly.
    moved = _envelope(
        grid=grid,
        medium=DISPERSIVE,
        frame=CrystalFrame.branch("ordinary", wavelength=grid.reference_wavelength),
    )
    first_end = np.asarray(first.run().fields("fft")[-1])
    moved_end = np.asarray(moved.run().fields("fft")[-1])
    assert np.max(np.abs(moved_end - first_end)) > 1e-3 * np.max(np.abs(first_end))


def test_field_report_and_record_unchanged():
    # On a field grid the report has no carrier, rule, skipped or left-out row and
    # the fields' defaults, and the record no carrier group: it is the record
    # written without a carrier. (The bytes of field files, their hashes and the
    # report's text are held against the code before envelope grids by a
    # comparison outside the suite.)
    simulation = _envelope(grid=FIELD)
    report = simulation.crystal_report()
    for name in (
        "requested_reference_wavelength",
        "carrier_shift",
        "carrier_bin",
        "bin_spacing",
        "fine_samples",
        "band_bins",
    ):
        assert getattr(report, name) is None, name
    assert (report.skipped_terms, report.left_out) == ((), ())
    assert "carrier" not in repr(report)
    rows = _rows(report)
    assert not {"carrier", "temporal rules", "left out"} & set(rows)
    assert "group" not in " ".join(rows)
    spec = simulation.crystal
    assert spec is not None
    problem = simulation.translate()
    record = crystal_route.record(spec, problem, FIELD)
    assert "carrier" not in record
    tables = crystal_tables_of(problem.route)
    assert tables is not None
    plain = crystal_record(
        problem,
        tables,
        medium=spec.medium,
        orientation=spec.orientation,
        space=spec.space,
        feedback_omega=2.0 * math.pi * C / FIELD.reference_wavelength,
        mask_warning=spec.mask_warning,
        launch=spec.launch_state.members,
    )
    assert json.dumps(record, sort_keys=True, default=repr) == json.dumps(
        plain, sort_keys=True, default=repr
    )


TIE_BASE = EnvelopeGrid.from_limits(
    LENGTH, WAVELENGTH, (4.5e-7, 1.6e-6), 2e-13, thg=True
)
"""1030 nm, 450 nm to 1.6 um, 200 fs: the grid the ties below are offset from."""


def _tied(k: int) -> EnvelopeGrid:
    """TIE_BASE with its carrier exactly half-way between bins k and k + 1.

    The wavelength is searched unit by unit in the last place around
    2 pi c / ((k + 1/2) d_omega) until omega0 / d_omega is k + 1/2 exactly; the
    axes are the class's own formula about that carrier.
    """
    target = 2.0 * math.pi * C / ((k + 0.5) * TIE_BASE.d_omega)
    for step in range(-200, 201):
        wavelength = target + step * float(np.spacing(target))
        omega0 = 2.0 * math.pi * C / wavelength
        if omega0 / TIE_BASE.d_omega == k + 0.5:
            fine = _fft_order(TIE_BASE.n_to) * TIE_BASE.d_omega + omega0
            crop = fourier.crop_index(TIE_BASE.n_t, TIE_BASE.n_to, kind="envelope")
            grid = dataclasses.replace(
                TIE_BASE,
                reference_wavelength=wavelength,
                omega_fine=fine,
                omega=fine[crop],
            )
            grid.validate()
            return grid
    raise AssertionError(f"no exact tie at {k} + 1/2")  # pragma: no cover


@pytest.mark.parametrize(("k", "even"), [(74, 74), (75, 76)])
def test_a_tie_moves_the_carrier_to_the_even_bin(k, even):
    # A carrier exactly half-way between two bins goes to the even one, down from
    # 74.5 and up from 75.5, by half a bin either way.
    requested = _tied(k)
    assert requested.omega0 / requested.d_omega == k + 0.5  # the premise: a tie
    grid = _envelope(grid=requested).grid
    assert grid.omega0 / grid.d_omega == pytest.approx(even, abs=1e-9)
    assert abs(grid.omega0 - requested.omega0) == pytest.approx(
        0.5 * requested.d_omega, rel=1e-9
    )
