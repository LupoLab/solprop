# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""A crystal run through the rest of the driver (SEP 8 sections 5.6, 6.5 and 6.6).

What it prints and summarises, the record it writes, the boundary monitor it binds,
how it resumes (the absorbed-energy account included) and which session methods it
refuses. The plane wave has no geometry, as a modal run has none; none of the modal
predicates keyed on that may take it. The tolerances, budgets and warning levels are
test values: SEP 8 Appendix E sets none.
"""

import dataclasses
import functools
import json
import logging
import math
import shutil
import warnings
from typing import Any, cast

import h5py
import numpy as np
import pytest

from backends.crystal_cases import (
    CUTOFF_MEDIUM,
    CUTOFF_ORIENTATION,
    CUTOFF_THRESHOLDS,
    FRAME,
    GRID,
    KERR_TEST_THRESHOLDS,
    LENGTH,
    MEDIUM,
    ORIENTATION,
    TEST_THRESHOLDS,
    WAVELENGTH,
    crystal_case,
    make_crystal_problem,
)
from bounds import fft_bound
from builders import uniaxial_medium
from driver.test_crystal_simulation import (
    _FRESNEL,
    BUDGET,
    KERR,
    KERR_MEDIUM,
    LINE,
    MIXTURE,
    _assert_clear,
    _beam,
    _settings,
)
from driver.test_resume import CrashError, Interrupt, StopAtTheEntrance
from runtime_types import unchecked
from solprop._ownership import hold
from solprop.backends.numpy_ref import NumpyRefBackend
from solprop.backends.numpy_ref import workspace as workspace_module
from solprop.boundaries import absorber
from solprop.constants import C
from solprop.crystal import CrystalFrame, CrystalLaunch, CrystalOrientation
from solprop.driver import Simulation
from solprop.driver import resume as resume_module
from solprop.driver import simulation as simulation_module
from solprop.driver.crystal_record import (
    ENVELOPE_SYNTHESIS_RECIPE,
    SYNTHESIS_RECIPE,
    crystal_record,
)
from solprop.driver.metadata import metadata_for
from solprop.driver.routes import crystal as crystal_route
from solprop.driver.routes.crystal import orientation_text
from solprop.driver.summary import _representation, run_summary
from solprop.exceptions import (
    BackendError,
    BoundaryWarning,
    CalibrationError,
    DriverError,
    OutputError,
)
from solprop.grid import EnvelopeGrid, FieldGrid, FreeGrid, LineGrid, PlaneWaveGrid
from solprop.monitor import BoundaryCheck
from solprop.output import MemoryOutput, open_file, read_resume_state
from solprop.output.hdf5 import HDF5Output
from solprop.output.metadata import (
    _CRYSTAL_ENTRIES,
    _CRYSTAL_GROUPS,
    _ENVELOPE_CRYSTAL_DESCRIPTIONS,
)
from solprop.output.records import SavedPlane
from solprop.output.snapshots import SnapshotController
from solprop.pulses import DataPulse, GaussianPulse, SpatialPulse
from solprop.stats import StatsSpec
from solprop.stepper import PIController
from solprop.stepper.schedule import FixedSchedule
from solprop.translate.crystal import branch_tiles, crystal_operator
from solprop.translate.crystal_envelope import (
    carrier_lattice,
    carrier_samples,
    envelope_support_refusal,
    moved_grid,
)
from solprop.translate.crystal_tables import CrystalTables
from solprop.translate.masks import build_masks
from solprop.translate.problem import PropagationProblem
from solprop.translate.routes import crystal_tables_of
from solprop.translate.run_request import RunRequest

KINDS = ("plane_wave", "line", "cartesian")

EPSILON = np.finfo(np.float64).eps
"""The float64 rounding unit."""

MASK_LOGGER = "solprop.backends.crystal_statistics"
"""The logger the mask-share warning is written to."""

SMALL_CARTESIAN = FreeGrid(300e-6, 16, 300e-6, 8)
"""A 16 x 8 Cartesian grid: a state on the grid, not a resolved beam."""

WIDE_WAIST = 120e-6
"""The Cartesian beam's waist, m: the 8-node y axis keeps all but 8.7e-4 of it."""

CARTESIAN_BUDGET = 1e-2
"""The Cartesian launch's budget (a test value), above the 8.7e-4 it zeroes."""

KERR_CARTESIAN_BUDGET = 5e-2
"""The Cartesian launch budget under KERR_TEST_THRESHOLDS (a test value)."""

N_PLANES = 4
"""The saved planes after the entrance, every second step of the schedule."""


def _crystal(kind: str = "plane_wave", **keywords) -> Simulation:
    """A crystal run of `kind`, 8 fixed steps, its planes given by `n_save`."""
    space = {"plane_wave": PlaneWaveGrid(), "line": LINE, "cartesian": SMALL_CARTESIAN}[
        kind
    ]
    beam = _beam("line" if kind == "line" else "plane_wave")
    if kind == "cartesian":
        _assert_clear(space)
        beam = SpatialPulse(
            GaussianPulse(wavelength=WAVELENGTH, fwhm=30e-15, energy=1e-7), WIDE_WAIST
        )
    elif kind == "line":
        _assert_clear(space)
    arguments: dict[str, object] = {
        "thresholds": TEST_THRESHOLDS,
        "settings": _settings(),
        "mask_warning": 1e-3,  # a test value
        "launch_budget": CARTESIAN_BUDGET if kind == "cartesian" else BUDGET,
    }
    arguments.update(keywords)
    launch = arguments.pop("launch", CrystalLaunch.ordinary(beam))
    orientation = arguments.pop("orientation", ORIENTATION)
    medium = arguments.pop("medium", MEDIUM)
    # A Kerr term needs a product margin below one half: its own test thresholds.
    # Their smaller box clips 4.3 % of the Cartesian beam's field norm, so that run
    # states a larger budget (a test value).
    if getattr(medium, "chi3", None) and "thresholds" not in keywords:
        arguments["thresholds"] = KERR_TEST_THRESHOLDS
        if kind == "cartesian" and "launch_budget" not in keywords:
            arguments["launch_budget"] = KERR_CARTESIAN_BUDGET
    return Simulation.from_crystal(
        GRID,
        space,
        medium,  # pyright: ignore[reportArgumentType]
        orientation,  # pyright: ignore[reportArgumentType]
        launch,  # pyright: ignore[reportArgumentType]
        **arguments,  # pyright: ignore[reportArgumentType]
    )


def _planed(steps: int = 8, **overrides):
    """Settings of `steps` fixed steps that save N_PLANES equally spaced planes."""
    planes = [LENGTH * (k + 1) / N_PLANES for k in range(N_PLANES)]
    fields = {
        "n_save": N_PLANES + 1,
        "schedule": FixedSchedule.uniform(
            0.0, LENGTH, LENGTH / steps, save_planes=planes[:-1]
        ),
        "dz_init": LENGTH / steps,
        "dz_max": LENGTH / steps,
    }
    fields.update(overrides)
    return _settings(**fields)


def _read(path, key) -> np.ndarray:
    with h5py.File(path, "r") as file:
        dataset: Any = file[key]
        return np.asarray(dataset[()])


def _stat_keys(path) -> list[str]:
    with h5py.File(path, "r") as file:
        group: Any = file["stats"]
        return [f"stats/{name}" for name in group]


# --- repr and summary -------------------------------------------------------------


@pytest.mark.parametrize("kind", KINDS)
def test_crystal_repr_and_summary_line(kind):
    # The representation names the crystal, its columns and its two branches: no mode
    # count and no polarisation suffix (the state holds branches, not x and y). The
    # repr's header names the kind.
    simulation = _crystal(kind)
    problem = simulation.translate()
    metadata = simulation.metadata()
    name, columns = {
        "plane_wave": ("plane-wave crystal", "1 column"),
        "line": ("line crystal", "64 columns"),
        "cartesian": ("Cartesian crystal", "128 columns"),
    }[kind]
    assert _representation(problem, metadata) == (
        f"{name}, {columns}, two forward branches (slow first)"
    )
    assert repr(simulation).startswith("Simulation(FieldGrid(n_t=256, window=")
    assert f"), {name}, responses=[], backend=numpy_ref)" in repr(simulation)
    assert str(simulation).splitlines()[0] == f"Simulation: {name}"


@pytest.mark.parametrize("kind", KINDS)
def test_crystal_summary_states_the_crystal(kind):
    # SEP 8 section 5.6: the summary states the kind, the medium, the orientation,
    # the launch's members and the thresholds as stated, with units; it prints no
    # mode count and no transverse-edge row (the monitor watches time edges only).
    simulation = _crystal(kind)
    summary = run_summary(
        simulation.translate(),
        simulation.run_request(),
        simulation.metadata(),
        backend="numpy_ref",
        execution={},
        output=MemoryOutput(),
        boundary_check=simulation.settings.boundary_check,
    )
    rows = dict(summary.rows)
    assert "transverse edge" not in rows
    assert rows["frame"] == (
        "CrystalFrame(label='ordinary', wavelength=1.03e-06, group_delay=None, "
        "plane_normal_axis=None)"
    )
    assert rows["mask warning"] == "0.001"
    if kind == "plane_wave":
        assert "transverse boundary" not in rows
    else:
        # The default boundary: the safety ramp, no requested collar.
        assert rows["transverse boundary"] == (
            "wall or wrap with the safety ramp; not watched (a crystal run's monitor "
            "watches the time window's edges only)"
        )
    assert "mode" not in rows["representation"]
    assert rows["medium"] == (
        "uniaxial crystal; principal indices constant (constant/1.66), constant "
        "(constant/1.66), constant (constant/1.55); d tensor: a test tensor, largest "
        f"|d_lab| {np.max(np.abs(MEDIUM.d_lab(ORIENTATION))) * 1e12:.4g} pm/V"
    )
    assert rows["orientation"] == (
        "wave normal theta 0.4 rad, phi 0 rad, psi 0 rad (lab z from principal axis 3)"
    )
    unit = {"plane_wave": "J/m^2", "line": "J/m", "cartesian": "J"}[kind]
    beam = simulation.crystal.launch.members[0].beam  # pyright: ignore[reportOptionalMemberAccess]
    budget = simulation.crystal.launch_budget  # pyright: ignore[reportOptionalMemberAccess]
    assert rows["launch"] == (
        f"ordinary branch: {beam!r}; energies read in {unit}, each member rescaled "
        f"to its request; launch budget in force {budget!r} of a member's in-band "
        "field norm"
    )
    assert rows["thresholds"] == (
        "cutoff_fraction 0.05, separation_margin 0.001 omega/c, angular_margin 0.05 "
        "rad, birefringence_tolerance 0.0001, n_band_samples 16, anchor_tolerance "
        "0.001, sign_bound 0.5, product_margin 0.5"
    )
    assert rows["responses"] == "χ⁽²⁾ of the crystal's d tensor; no χ⁽³⁾, no Raman"
    printed = dict(simulation._describe()[1])
    for key in (
        "medium",
        "orientation",
        "frame",
        "launch",
        "thresholds",
        "mask warning",
    ):
        assert printed[key] == rows[key], key


def test_crystal_orientation_text_inverts_from_wave_normal():
    # The printed angles are those from_wave_normal was given: angles of four
    # decimals, which six significant digits print exactly, come back as they went
    # in (the inverse's rounding, a few eps over sin theta near theta's ends, is far
    # below the printed digits for theta in [0.05, 3]).
    rng = np.random.default_rng(8)
    draws = rng.uniform([0.05, -3.0, -3.0], [3.0, 3.0, 3.0], (16, 3)).round(4)
    for theta, phi, psi in draws:
        rotation = CrystalOrientation.from_wave_normal(theta, phi, psi).rotation
        text = orientation_text(np.asarray(rotation))
        parts = text.removeprefix("wave normal ").split(" rad")[:3]
        angles = [float(part.split()[-1]) for part in parts]
        assert angles == [theta, phi, psi], text


# --- the record ---------------------------------------------------------------------


def test_crystal_record_reaches_the_file(tmp_path):
    # The record is the crystal's, written into the file; its feedback estimate is at
    # the grid's reference frequency exactly; the plane wave's measure is J/m^2 and it
    # carries no spatial record (the plane wave is not a spatial run).
    simulation = _crystal()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", BoundaryWarning)
        simulation.run(tmp_path / "run.h5")
    with open_file(tmp_path / "run.h5") as handler:
        metadata = handler.metadata
    assert metadata is not None
    assert metadata.simulation_kind == "crystal"
    assert metadata.spatial is None
    assert metadata.crystal is not None
    assert metadata.crystal["longitudinal_feedback_omega"] == (
        2.0 * math.pi * C / GRID.reference_wavelength
    )
    assert metadata.crystal["transverse_measure"] == "per_unit_area"
    assert metadata.configuration["energy_unit"] == "J/m^2"


def _two_members() -> Simulation:
    """A line run of one inside member and one that crosses a Fresnel face."""
    beam = _beam("line")
    return _crystal(
        "line",
        launch=CrystalLaunch.ordinary(beam)
        + CrystalLaunch.external(beam, angle=(0.005, 0.0), polarisation="p"),
        entrance=_FRESNEL,
        frame=FRAME,
    )


def test_the_crystal_file_records_the_launch(tmp_path):
    # SEP 62 section 5.2: each member's energy account is in the file, in the launch's
    # order, with units and meaning, and reads back as written.
    simulation = _two_members()
    assert simulation.crystal is not None
    accounts = simulation.crystal.launch_state.members
    path = tmp_path / "run.h5"
    _quietly(simulation, path)
    kinds = ["branch", "external"]
    expected = {
        "crossed": np.array([False, True]),
        "given": np.array([one.given for one in accounts]),
        "reflected": np.array([one.reflected for one in accounts]),
        "removed_share": np.array([one.removed_share for one in accounts]),
        "component_reading": np.array([math.nan, accounts[1].component_reading]),
        "launched": np.stack([one.launched for one in accounts]),
        # Of a field plane alone, and this launch has none.
        "cut": np.array([math.nan, math.nan]),
        "outside_box": np.array([math.nan, math.nan]),
    }
    assert expected["launched"].shape == (2, 2, GRID.n_omega)
    assert expected["reflected"][0] == 0.0 < expected["reflected"][1]
    energy = "J/m^2 (plane wave), J/m (line) or J (Cartesian)"
    with h5py.File(path, "r") as file:
        group: Any = file["crystal/launch"]
        assert set(group) == {"kind", *expected}
        assert list(group["kind"].asstr()[()]) == kinds
        assert group["kind"].attrs["units"] == "text"
        assert group.attrs["description"] == _CRYSTAL_GROUPS["launch"]
        for name, value in expected.items():
            np.testing.assert_array_equal(group[name][()], value, err_msg=name)
            shares = name in ("crossed", "removed_share", "outside_box")
            assert group[name].attrs["units"] == ("1" if shares else energy), name
            assert group[name].attrs["description"], name
    with open_file(path) as handler:
        read = handler.metadata
    assert read is not None and read.crystal is not None
    launch = cast("dict[str, np.ndarray]", read.crystal["launch"])
    assert set(launch) == {"kind", *expected}
    assert list(launch["kind"]) == kinds
    for name, value in expected.items():
        assert launch[name].dtype == value.dtype, name
        np.testing.assert_array_equal(launch[name], value, err_msg=name)
    assert read.configuration_hash() == simulation.metadata().configuration_hash()


def test_a_crystal_record_without_a_launch_group_is_read(tmp_path):
    # A file written before the group existed, of the same schema, has none: it
    # reads, and the group is outside the resume key.
    metadata = _two_members().metadata()
    assert metadata.crystal is not None
    older = {key: value for key, value in metadata.crystal.items() if key != "launch"}
    assert len(older) == len(metadata.crystal) - 1
    path = tmp_path / "older.h5"
    with HDF5Output(path) as handler:
        handler.open(dataclasses.replace(metadata, crystal=older))
    with h5py.File(path, "r") as file:
        assert "launch" not in cast("h5py.Group", file["crystal"])
    read = open_file(path).metadata
    assert read is not None and read.crystal is not None
    assert set(read.crystal) == set(older)
    assert read.configuration_hash() == metadata.configuration_hash()


# --- the boundary monitor -------------------------------------------------------------


@pytest.mark.parametrize("kind", ["plane_wave", "line"])
def test_crystal_monitor_is_bound(kind, monkeypatch):
    # SEP 8 section 6.5: the driver binds the crystal monitor, built with the tables'
    # column weights and no transverse edge, and it reads the time window's edges:
    # the 30 fs pulse's tails reach the 142 fs window's collar, the monitor warns and
    # its record counts what the split collar took.
    bound = []
    bind = workspace_module.NumpyWorkspace.bind_monitor

    def spy(self, monitor):
        bound.append(monitor)
        return bind(self, monitor)

    monkeypatch.setattr(workspace_module.NumpyWorkspace, "bind_monitor", spy)
    simulation = _crystal(kind)
    with pytest.warns(BoundaryWarning, match="temporal collar removed"):
        output = cast("MemoryOutput", simulation.run())
    monitors = [monitor for monitor in bound if monitor is not None]
    assert monitors
    columns = crystal_route.monitor_columns(simulation.translate())
    for monitor in monitors:
        assert monitor.transverse is None
        assert monitor.columns is not None
        assert np.array_equal(monitor.columns, columns)
    assert output.outcome is not None
    record = output.outcome.execution["boundary_monitor"]
    assert record["removed_fraction"] > 1e-5  # pyright: ignore[reportIndexIssue]


def test_crystal_monitor_refuses_a_transverse_edge(monkeypatch):
    # The monitor reads each column's cycle-averaged power, which has no edge in node
    # space: a transverse edge asked for by a transverse budget is refused by name,
    # at construction and on settings assigned later. Given as the boundary_check
    # keyword, it is refused once the keyword is applied and before the launch is
    # realised (no table is built).
    simulation = _crystal("line")
    check = BoundaryCheck(transverse_budget=1e-3)  # a test value

    def realised(*_args, **_kwargs):
        raise AssertionError("a table was built before the refusal")

    with monkeypatch.context() as patch:
        patch.setattr(crystal_route, "crystal_launch_state", realised)
        with pytest.raises(
            DriverError, match=r"transverse_budget = 0\.001.*cycle-averaged power"
        ):
            _crystal("line", boundary_check=check)
    with pytest.raises(DriverError, match="transverse_budget"):
        simulation.settings = dataclasses.replace(
            simulation.settings, boundary_check=check
        )


# --- resume ----------------------------------------------------------------------


def _interrupted(build, path, *, after=2):
    """Run `build()` into `path` and stop it once `after` planes are saved."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", BoundaryWarning)
        with pytest.raises(CrashError):
            build().run(path, progress=Interrupt(after))


def _quietly(simulation, *arguments, **keywords):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", BoundaryWarning)
        return simulation.run(*arguments, **keywords)


@pytest.fixture(scope="module")
def fixed_files(tmp_path_factory):
    """A plane-wave run of 8 fixed split steps: unbroken, and stopped after plane 2.

    One simulation writes both, as a caller runs one simulation into two files;
    tests resume copies of the stopped file.
    """
    root = tmp_path_factory.mktemp("fixed")
    simulation = _crystal(settings=_planed())
    whole, part = root / "whole.h5", root / "part.h5"
    _quietly(simulation, whole)
    _interrupted(lambda: simulation, part)
    return whole, part


def _copy(path, tmp_path):
    """A copy of `path` in this test's directory, for a resume to append to."""
    copy = tmp_path / path.name
    shutil.copyfile(path, copy)
    return copy


def _assert_same_run(part, whole) -> None:
    """Every dataset of the two files is equal to the bit: field, z, statistics."""
    keys = ["field", "z", *_stat_keys(whole)]
    assert "stats/absorbed_energy" in keys
    assert _stat_keys(part) == _stat_keys(whole)
    for key in keys:
        assert np.array_equal(_read(part, key), _read(whole, key)), key
    absorbed = _read(whole, "stats/absorbed_energy")
    # The temporal channel removes something after the interruption, so the test
    # sees a lost account.
    assert absorbed[-1, 1] > absorbed[2, 1] > 0.0


@pytest.fixture
def no_power_conversion(monkeypatch):
    """Fail if a crystal resume takes the modal power conversion."""

    def guarded(*arguments, **keywords):
        raise AssertionError("a crystal resume took the modal power conversion")

    monkeypatch.setattr(resume_module, "power_amplitude", guarded)


@pytest.mark.medium
@pytest.mark.usefixtures("no_power_conversion")
def test_crystal_resume_equals_unbroken_twice_interrupted(fixed_files, tmp_path):
    # SEP 8 section 6.6 and the resume contract, on the plane wave under the split
    # scheme: a run of 8 fixed steps with the temporal absorber on, stopped after its
    # second saved plane, resumed, stopped again after one more and resumed again, is
    # the unbroken run bit for bit: the field, every statistic, and the absorbed-energy
    # account, which each resumed run continues from the file's outcome. A fixed
    # schedule takes the same steps either way, the stored field is the state to a
    # conjugation and a sign flip, and the account restored is the one committed with
    # that state, its start-of-step powers included, so every later trapezoid and
    # split difference is the unbroken run's own. The plane wave stores its
    # amplitudes as they are: the modal power conversion would fail on it.
    whole, stopped = fixed_files
    part = _copy(stopped, tmp_path)
    assert _read(part, "z").size == 3  # the entrance and two planes
    simulation = _crystal(settings=_planed())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", BoundaryWarning)
        with pytest.raises(CrashError):
            simulation.run(part, resume=True, progress=Interrupt(1))
    assert _read(part, "z").size == 4
    _quietly(simulation, part, resume=True)
    _assert_same_run(part, whole)


@pytest.mark.medium
@pytest.mark.usefixtures("no_power_conversion")
def test_crystal_account_is_in_the_outcome_not_the_opening_record(
    fixed_files, tmp_path
):
    # The opening record's backend entry is written before the first step, so an
    # account there would be the launch's zeros beside the true one in the outcome;
    # it is left out. The outcome carries the account from the launch plane on: a run
    # stopped there, before any step, resumes to the unbroken run bit for bit.
    whole, _ = fixed_files
    part = tmp_path / "part.h5"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", BoundaryWarning)
        with pytest.raises(CrashError):
            _crystal(settings=_planed()).run(part, progress=StopAtTheEntrance())
    with open_file(part) as handler:
        metadata, outcome = handler.metadata, handler.outcome
    assert metadata is not None and metadata.backend is not None
    assert outcome is not None
    assert "absorbed_energy" not in metadata.backend.settings
    account = cast("dict[str, object]", outcome.execution["absorbed_energy"])
    assert account["interpolated"] is False
    assert [account[name] for name in ("node_collar", "temporal")] == [0.0, 0.0]
    assert _read(part, "z").size == 1  # the entrance alone
    _quietly(_crystal(settings=_planed()), part, resume=True)
    _assert_same_run(part, whole)
    with open_file(part) as handler:
        backend = handler.metadata.backend if handler.metadata else None
        assert backend is not None and "absorbed_energy" not in backend.settings


@pytest.mark.medium
@pytest.mark.usefixtures("no_power_conversion")
@pytest.mark.parametrize(
    ("kind", "scheme", "medium"),
    [
        ("plane_wave", "nonlinear", MEDIUM),
        ("line", "split_step", MEDIUM),
        ("cartesian", "split_step", MEDIUM),
        ("plane_wave", "split_step", KERR_MEDIUM),
        ("line", "split_step", KERR_MEDIUM),
        ("cartesian", "split_step", KERR_MEDIUM),
    ],
    ids=[
        "plane_wave-nonlinear",
        "line-split_step",
        "cartesian-split_step",
        "plane_wave-kerr",
        "line-kerr",
        "cartesian-kerr",
    ],
)
def test_crystal_resume_equals_unbroken(kind, scheme, medium, tmp_path):
    # As above, on each other kind once under the split scheme, and once under the
    # in-stage scheme on the cheapest kind, the plane wave: 40 fixed steps, whose
    # explicit stages need h alpha / 2 below 3.3 at the collar's 2.52e6 1/m. A fresh
    # simulation resumes, as a new process would. With a Kerr term (SEP 8 section
    # 4.10) on each kind, under the split scheme: the coefficient reaches the
    # resumed run's tables from the medium as it reached the unbroken run's.
    steps = 8 if scheme == "split_step" else 40

    def build():
        return _crystal(
            kind, settings=_planed(steps), absorber_scheme=scheme, medium=medium
        )

    simulation = build()
    whole, part = tmp_path / "whole.h5", tmp_path / "part.h5"
    _quietly(simulation, whole)
    _interrupted(lambda: simulation, part)
    assert _read(part, "z").size == 3  # the entrance and two planes
    _quietly(build(), part, resume=True)
    _assert_same_run(part, whole)


@pytest.mark.medium
def test_crystal_resume_continues_the_account_adaptively(tmp_path):
    # Under a controller the resumed run starts afresh at dz_init, so its steps are
    # not the unbroken run's, and the account, like the field, follows its own steps:
    # the split collar is first order in the step, and the two totals differ by
    # measured 9e-4 of the account on the plane wave. What is exact is continuity:
    # the resumed file holds the interrupted run's values at the planes it kept.
    #
    # What is bounded is set by the run's own discretisation error. Each run is within
    # its error e of the exact solution, so by the triangle inequality the resumed and
    # unbroken fields differ by at most e_resumed + e_unbroken, about 2 e when the two
    # step sequences are alike; e is estimated by the unbroken run against one at
    # rtol / 100. Measured: 1.42e-5 resumed against unbroken and 3.83e-5 unbroken
    # against refined (ratio 0.37). The test asks for "of the order of the
    # discretisation error": at most 2 e, the triangle bound for alike step
    # sequences. That factor is empirical for this case, not a guarantee: in-stage
    # the two are 6.9e-8 and 3.7e-8 (ratio 1.9), and an adaptive two-colour line run
    # gave 1.5; the split case is the one tested here.
    #
    # The energy closes: the launch energy less the state's and the account is what
    # the account does not integrate (the spectral collar's removal, 4.4e-7 of the
    # launch here), the same physics in both runs. The factor 2 below is empirical
    # and specific to this case, not derived: measured 4.447e-7 resumed against
    # 4.370e-7 unbroken. An account
    # restarted at zero would leave the first leg's removal, 2.9e-5 of the launch,
    # 65 times the unbroken closure, unclosed.
    def settings(rtol):
        return _settings(
            n_save=N_PLANES + 1,
            schedule=None,
            controller=PIController(rtol=rtol, atol=0.0),  # test tolerances
            dz_init=LENGTH / 64,
            dz_max=LENGTH / 4,
        )

    simulation = _crystal(settings=settings(1e-6))
    whole, part = tmp_path / "whole.h5", tmp_path / "part.h5"
    refined = tmp_path / "refined.h5"
    _quietly(simulation, whole)
    _interrupted(lambda: simulation, part)
    kept = _read(part, "stats/absorbed_energy")
    _quietly(_crystal(settings=settings(1e-6)), part, resume=True)
    assert np.array_equal(_read(part, "stats/absorbed_energy")[:3], kept)
    _quietly(_crystal(settings=settings(1e-8)), refined)

    def last(path):
        return _read(path, "field")[-1]

    scale = float(np.linalg.norm(last(whole)))
    resumed = float(np.linalg.norm(last(part) - last(whole))) / scale
    discretisation = float(np.linalg.norm(last(refined) - last(whole))) / scale
    assert 0.0 < resumed <= 2.0 * discretisation

    def unclosed(path):
        energy = _read(path, "stats/energy")
        account = _read(path, "stats/absorbed_energy").sum(axis=1)
        return (energy[0] - energy[-1] - account[-1]) / energy[0]

    reference = unclosed(whole)
    assert 0.0 < reference < 1e-6
    assert abs(unclosed(part)) <= 2.0 * reference
    assert kept[2].sum() / _read(whole, "stats/energy")[0] > 50.0 * reference


@pytest.mark.medium
@pytest.mark.parametrize("backend", ["numpy_ref", "native"])
@pytest.mark.parametrize("fallback", ["entrance", "saved_plane", "running_checkpoint"])
def test_crystal_resume_after_an_abandoned_step_charges_each_step_once(
    backend, fallback, tmp_path, monkeypatch
):
    # A low-storage step abandoned in flight leaves no terminal checkpoint: the file
    # falls back to its last saved plane, the entrance (two planes) or the middle
    # (three), or to a running checkpoint after the first step (a snapshot asked for
    # before it), while the backend's account has run on through six committed steps.
    # The failure's record carries the account the file held with that state, so the
    # resumed run charges those steps once: the account, like the field, is the
    # unbroken run's to rounding. Charged twice, the entrance case reads about
    # double. Medium: three runs of 8 fixed steps (about a second).
    from driver.test_abandoned_step import (  # noqa: PLC0415
        _abandon_a_step,
        _abandon_natively,
    )
    from solprop.stepper import LowStorageRungeKutta  # noqa: PLC0415

    n_save = 3 if fallback == "saved_plane" else 2

    def build():
        return _crystal(
            settings=_settings(
                backend=backend, n_save=n_save, integrator=LowStorageRungeKutta()
            )
        )

    whole, part = tmp_path / "whole.h5", tmp_path / "part.h5"
    _quietly(build(), whole, progress="none")
    snapshots = None
    if fallback == "running_checkpoint":
        snapshots = SnapshotController(tmp_path / "snapshots")
        snapshots.request()
    with monkeypatch.context() as patch:
        # The seventh step fails after its first stage, six steps committed.
        if backend == "numpy_ref":
            _abandon_a_step(patch, after=4 * 6 + 2)
        else:
            _abandon_natively(patch, after=6)
        with pytest.raises(RuntimeError) as caught:
            _quietly(build(), part, progress="none", snapshots=snapshots)
    assert "abandoned in flight" in " ".join(caught.value.__notes__)
    restart = {
        "entrance": 0.0,
        "saved_plane": LENGTH / 2,
        "running_checkpoint": LENGTH / 8,
    }[fallback]
    with open_file(part) as handler:
        assert handler.outcome is not None and handler.outcome.z == restart
        account = cast("dict[str, Any]", handler.outcome.execution["absorbed_energy"])
        checkpoint = handler.terminal_checkpoint
    if fallback == "running_checkpoint":
        assert checkpoint is not None and checkpoint.plane.z == restart
        # The checkpoint keeps no statistics row; the resume below checks its account.
        assert 0.0 < account["temporal"] < _read(whole, "stats/absorbed_energy")[-1, 1]
    else:
        held = _read(part, "stats/absorbed_energy")[-1]
        assert [account["node_collar"], account["temporal"]] == held.tolist()
    _quietly(build(), part, progress="none", resume=True)
    expected = _read(whole, "stats/absorbed_energy")
    assert expected[-1, 1] > 0.0
    np.testing.assert_allclose(
        _read(part, "stats/absorbed_energy"), expected, rtol=1e-12, atol=0.0
    )
    field, unbroken = _read(part, "field")[-1], _read(whole, "field")[-1]
    assert np.linalg.norm(field - unbroken) <= 1e-12 * np.linalg.norm(unbroken)


@pytest.mark.medium
def test_an_abandoned_step_with_no_account_at_its_plane_records_none(
    tmp_path, monkeypatch, caplog
):
    # Where the file's latest record is not at the plane it falls back to, it holds
    # no account for that state: the failure's record carries none rather than the
    # backend's, which has run on, so the resume is refused by name. Medium: two
    # runs of 8 fixed steps.
    from driver.test_abandoned_step import _abandon_a_step  # noqa: PLC0415
    from solprop.driver import session_loop  # noqa: PLC0415
    from solprop.stepper import LowStorageRungeKutta  # noqa: PLC0415

    def build():
        return _crystal(settings=_settings(n_save=3, integrator=LowStorageRungeKutta()))

    held = session_loop._account_held
    path = tmp_path / "part.h5"
    with monkeypatch.context() as patch:
        _abandon_a_step(patch, after=4 * 6 + 2)
        # As if the latest record were at another position than the plane.
        patch.setattr(
            session_loop, "_account_held", lambda output, z: held(output, z + 1.0)
        )
        with caplog.at_level(logging.WARNING), pytest.raises(RuntimeError):
            _quietly(build(), path, progress="none")
    assert "holds no absorbed-energy account" in caplog.text
    with open_file(path) as handler:
        assert handler.outcome is not None
        assert "absorbed_energy" not in handler.outcome.execution
    with pytest.raises(BackendError, match="absorbed_energy is accounted from a run"):
        _quietly(build(), path, progress="none", resume=True)


@pytest.mark.medium
def test_crystal_resume_refuses_an_account_from_another_position(fixed_files, tmp_path):
    # The account is integrated with the field: a file whose outcome records it at
    # another position than the state it resumes, its last saved plane, is refused,
    # naming both.
    path = _copy(fixed_files[1], tmp_path)
    with h5py.File(path, "r+") as file:
        dataset: Any = file["meta/outcome"]
        outcome = json.loads(str(dataset.asstr()[()]))
        outcome["z"] = 0.0
        del file["meta/outcome"]
        del file["terminal_checkpoint"]
        file.create_dataset(
            "meta/outcome", data=json.dumps(outcome), dtype=h5py.string_dtype()
        )
    with pytest.raises(DriverError, match=r"account is recorded at z = 0 m"):
        _quietly(_crystal(settings=_planed()), path, resume=True)


@pytest.mark.medium
def test_crystal_resume_without_the_account_is_refused(
    fixed_files, tmp_path, monkeypatch
):
    # A resumed start that keeps the account but is handed none (a file whose outcome
    # does not carry it) is refused by name, rather than restarted at zero.
    path = _copy(fixed_files[1], tmp_path)
    monkeypatch.setattr(resume_module, "resumed_ledgers", lambda *arguments: {})
    with pytest.raises(BackendError, match="absorbed_energy is accounted from a run"):
        _quietly(_crystal(settings=_planed()), path, resume=True)


@pytest.mark.medium
def test_crystal_resume_of_a_file_without_an_outcome_is_refused(fixed_files, tmp_path):
    # A file that records no outcome (as one whose writer stopped before it wrote
    # one, and so wrote no terminal checkpoint either) carries neither call ledgers
    # nor the absorbed-energy account; a resumed run that keeps the account is
    # refused by name rather than restarted at zero.
    path = _copy(fixed_files[1], tmp_path)
    with h5py.File(path, "r+") as file:
        del file["meta/outcome"]
        del file["terminal_checkpoint"]
    assert read_resume_state(path).outcome is None
    with pytest.raises(BackendError, match="records no account at its last plane"):
        _quietly(_crystal(settings=_planed()), path, resume=True)


def test_crystal_account_is_not_recorded_for_an_interpolated_plane():
    # The account a record carries is the committed one; at a plane interpolated
    # inside a step it is not, and the restore refuses it by name. A record that is
    # incomplete or not finite is refused too, and a workspace that keeps no account
    # ignores one handed to it.
    simulation = _crystal()
    problem, request = simulation.translate(), simulation.run_request()
    workspace = NumpyRefBackend(problem, request, grid=GRID).workspace
    workspace.load(np.array(problem.initial.field0), None, z=0.0, resume=False)
    state = np.array(workspace.committed())
    workspace.install(state)
    workspace.hold_interpolated(state, start=0.0, dz=LENGTH / 8, position=LENGTH / 16)
    record = workspace.metadata()["absorbed_energy"]
    assert record["interpolated"] is True  # pyright: ignore[reportIndexIssue]
    with pytest.raises(BackendError, match="interpolated inside a step"):
        workspace.restore_absorbed_ledger(record)  # pyright: ignore[reportArgumentType]
    landed = {**record, "interpolated": False}  # pyright: ignore[reportGeneralTypeIssues]
    workspace.restore_absorbed_ledger(landed)
    for broken, match in (
        ({**landed, "temporal": math.nan}, "not finite"),
        ({**landed, "start_powers": [0.0]}, "incomplete"),
        (
            {key: value for key, value in landed.items() if key != "temporal"},
            "temporal",
        ),
    ):
        with pytest.raises(BackendError, match=match):
            workspace.restore_absorbed_ledger(broken)
    # The restored account is the one handed in, at a resumed load only.
    handed = {**landed, "temporal": 2.5, "node_collar": 0.5}
    workspace.restore_absorbed_ledger(handed)
    workspace.load(state, None, z=0.0, resume=True)
    assert workspace.absorbed_energy().tolist() == [0.5, 2.5]
    workspace.restore_absorbed_ledger(handed)
    workspace.load(state, None, z=0.0, resume=False)
    assert workspace.absorbed_energy().tolist() == [0.0, 0.0]
    plain = NumpyRefBackend(
        problem,
        dataclasses.replace(
            request,
            observation=dataclasses.replace(request.observation, stats=StatsSpec()),
        ),
        grid=GRID,
    ).workspace
    plain.restore_absorbed_ledger(handed)
    plain.load(state, None, z=0.0, resume=True)
    assert "absorbed_energy" not in plain.metadata()


@pytest.mark.medium
def test_crystal_resume_refuses_another_configuration(fixed_files, tmp_path):
    # Each input the entry point keys refuses a resume under another value through the
    # configuration hash, by name of what differs: the temporal absorber, the launch,
    # its budget, the thresholds, the orientation and the frame on the plane wave; the
    # spatial absorber on the line.
    path = _copy(fixed_files[0], tmp_path)
    fixed = _planed()
    other = dataclasses.replace(TEST_THRESHOLDS, product_margin=0.45)
    variants = {
        "configuration.absorber.temporal": _crystal(
            settings=fixed, absorber=absorber(GRID, temporal=False)
        ),
        "configuration.initial.members[0].beam.energy": _crystal(
            settings=fixed,
            launch=CrystalLaunch.ordinary(_beam("plane_wave", energy=2.0)),
        ),
        "configuration.launch_budget": _crystal(settings=fixed, launch_budget=2e-6),
        "crystal.thresholds.product_margin": _crystal(settings=fixed, thresholds=other),
        "crystal.rotation": _crystal(
            settings=fixed, orientation=CrystalOrientation.from_wave_normal(0.41, 0.0)
        ),
        "crystal.frame.label": _crystal(
            settings=fixed, frame=CrystalFrame.branch("slow", wavelength=WAVELENGTH)
        ),
        # The file holds no Kerr term (chi3 None): one is another run, and so is a
        # stated 0.0, which runs the same fields but is another stated input.
        "crystal.medium.chi3": _crystal(settings=fixed, medium=KERR_MEDIUM),
    }
    for field, simulation in variants.items():
        with pytest.raises(OutputError, match="cannot be resumed") as error:
            _quietly(simulation, path, resume=True)
        assert field in str(error.value), str(error.value)
    with pytest.raises(OutputError, match=r"crystal\.medium\.chi3"):
        _quietly(_crystal(settings=fixed, medium=_with_chi3(0.0)), path, resume=True)
    # The budget in force is keyed: the default (the grid's rounding share) is not
    # the budget the file was written under, so a resume under it is refused.
    with pytest.raises(OutputError, match=r"configuration\.launch_budget"):
        _quietly(_crystal(settings=fixed, launch_budget=0.0), path, resume=True)
    line = tmp_path / "line.h5"
    _quietly(_crystal("line"), line)
    with pytest.raises(OutputError, match="spatial_absorber"):
        _quietly(_crystal("line", spatial_absorber=False), line, resume=True)


def _with_chi3(chi3: float | None):
    """MEDIUM with `chi3`, sourced as a test value."""
    return uniaxial_medium(1.66, 1.55, MEDIUM.d, chi3=chi3)


@pytest.mark.medium
def test_crystal_file_keys_its_kerr_coefficient(tmp_path):
    # The file records the medium's chi3 and its source, and a file written with one
    # chi3 is refused on resume with another, naming it: chi3 is part of the run's
    # identity (its configuration hash).
    path = tmp_path / "kerr.h5"
    _quietly(_crystal(settings=_planed(), medium=KERR_MEDIUM), path)
    assert float(_read(path, "crystal/medium/chi3")) == KERR_MEDIUM.chi3 == KERR
    source = _read(path, "crystal/medium/chi3_source")
    assert source.item().decode() == KERR_MEDIUM.chi3_source == "a test chi3"
    with pytest.raises(OutputError, match=r"crystal\.medium\.chi3") as refused:
        _quietly(
            _crystal(settings=_planed(), medium=_with_chi3(2.0 * KERR)),
            path,
            resume=True,
        )
    assert "cannot be resumed" in str(refused.value)


@pytest.mark.medium
@pytest.mark.parametrize("kind", ["plane_wave", "line", "cartesian"])
def test_no_kerr_term_and_a_zero_one_run_alike_under_two_hashes(kind, tmp_path):
    # chi3 = None and chi3 = 0.0 both mean no Kerr term: the fields of a run are the
    # same to the bit on each saved plane, on every kind. They stay distinct stated
    # inputs, keyed by the configuration hash; a nonzero chi3 changes the fields.
    # All three runs share the Kerr thresholds and budget, so that they differ in
    # chi3 alone. The Kerr term's change of the final field, relative to its norm,
    # measured: 7.4e-4 (plane wave), 7.5e-3 (line), 1.4e-3 (Cartesian); the floor
    # 1e-4 is far above the bit-level differences a stray input would leave.
    same = {
        "thresholds": KERR_TEST_THRESHOLDS,
        "launch_budget": KERR_CARTESIAN_BUDGET if kind == "cartesian" else BUDGET,
        "settings": _planed(),
    }
    runs = {
        "none": _crystal(kind, medium=MEDIUM, **same),
        "zero": _crystal(kind, medium=_with_chi3(0.0), **same),
        "kerr": _crystal(kind, medium=KERR_MEDIUM, **same),
    }
    hashes = {name: run.metadata().configuration_hash() for name, run in runs.items()}
    assert len(set(hashes.values())) == 3, hashes
    fields = {}
    for name, run in runs.items():
        path = tmp_path / f"{name}.h5"
        _quietly(run, path)
        fields[name] = _read(path, "field")
    assert fields["none"].tobytes() == fields["zero"].tobytes()
    change = np.linalg.norm(fields["kerr"][-1] - fields["none"][-1])
    assert change > 1e-4 * np.linalg.norm(fields["none"][-1])


def test_a_negative_zero_chi3_is_the_zero_one():
    # -0.0 is held as 0.0 by the medium: one stated input, one configuration hash,
    # and the record stores +0.0.
    zero = _crystal(medium=_with_chi3(0.0)).metadata().configuration_hash()
    negative = _with_chi3(-0.0)
    assert negative.chi3 is not None and negative.chi3 == 0.0
    assert math.copysign(1.0, negative.chi3) == 1.0
    assert _crystal(medium=negative).metadata().configuration_hash() == zero
    assert _crystal(medium=MEDIUM).metadata().configuration_hash() != zero


def _budgeted(**budget) -> Simulation:
    """The plane-wave run of `fixed_files`, its launch budget stated or omitted."""
    return Simulation.from_crystal(
        GRID,
        PlaneWaveGrid(),
        MEDIUM,
        ORIENTATION,
        CrystalLaunch.ordinary(_beam("plane_wave")),
        thresholds=TEST_THRESHOLDS,
        settings=_planed(),
        mask_warning=1e-3,  # a test value
        **budget,
    )


@pytest.mark.medium
@pytest.mark.usefixtures("no_power_conversion")
def test_crystal_budget_in_force_is_the_run_identity(tmp_path):
    # The configuration holds the budget in force, max(launch_budget, rounding
    # share), not the stated one: the keyword omitted, 0.0, 1e-20 and the rounding
    # share 8 n_columns n_omega eps (written out) are one run, with one hash, and a
    # file written under 0.0 resumes under each of the others to the unbroken run
    # bit for bit; a stated budget above the rounding share is another run.
    rounding = 8 * GRID.n_omega * float(np.finfo(float).eps)
    same = {
        "omitted": _budgeted(),
        "0.0": _budgeted(launch_budget=0.0),
        "1e-20": _budgeted(launch_budget=1e-20),
        "rounding": _budgeted(launch_budget=rounding),
    }
    hashes = {name: run.metadata().configuration_hash() for name, run in same.items()}
    assert len(set(hashes.values())) == 1, hashes
    larger = _budgeted(launch_budget=2.0 * rounding)
    assert larger.metadata().configuration_hash() != hashes["0.0"]
    whole, part = tmp_path / "whole.h5", tmp_path / "part.h5"
    _quietly(same["0.0"], whole)
    _interrupted(lambda: same["0.0"], part)
    for name in ("omitted", "1e-20", "rounding"):
        copy = tmp_path / f"part-{name}.h5"
        shutil.copyfile(part, copy)
        _quietly(same[name], copy, resume=True)
        _assert_same_run(copy, whole)
    with pytest.raises(OutputError, match=r"configuration\.launch_budget"):
        _quietly(larger, part, resume=True)


@pytest.mark.medium
def test_crystal_resume_refuses_another_warning_level(fixed_files, tmp_path):
    # The level is not keyed (it changes what the run reports, not what it computes),
    # but an appended run keeps the file's record, level included: a resume under
    # another level, or under none where one is recorded, is refused by name; the
    # recorded level resumes.
    path = _copy(fixed_files[1], tmp_path)
    for level in (2e-3, None):
        with pytest.raises(DriverError, match=r"mask_warning = .* records, 0\.001"):
            _quietly(
                _crystal(settings=_planed(), mask_warning=level), path, resume=True
            )
    resumed = _quietly(_crystal(settings=_planed()), path, resume=True)
    assert resumed.n_saved == N_PLANES + 1


# --- the session methods ----------------------------------------------------------


def _members(kind):
    """Every public member of Simulation, and how it must behave on a crystal run."""
    simulation = _crystal(kind)
    refused = r"Simulation\.{} is not offered on the crystal route"
    expected = {
        "calibrate": (lambda: simulation.calibrate(1.0), CalibrationError, "native"),
        "crystal_report": (simulation.crystal_report, None, None),
        "estimate": (simulation.estimate, None, None),
        "input_port": (
            simulation.input_port,
            DriverError if kind == "plane_wave" else None,
            "plane-wave crystal run has no input port",
        ),
        "material_manifest": (simulation.material_manifest, None, None),
        "metadata": (simulation.metadata, None, None),
        "output_bytes": (simulation.output_bytes, None, None),
        "run": (lambda: _quietly(simulation), None, None),
        "run_request": (simulation.run_request, None, None),
        "runner": (lambda: simulation.runner().close(), None, None),
        "translate": (simulation.translate, None, None),
        "with_input": (
            lambda: simulation.with_input(cast("Any", simulation.crystal).launch),
            None,
            None,
        ),
        "with_mixture": (
            lambda: simulation.with_mixture(MIXTURE),
            DriverError,
            refused,
        ),
    }
    for name in (
        "configuration",
        "crystal",
        "frame",
        "general",
        "grid",
        "guide",
        "initial",
        "initial_z",
        "materials",
        "medium",
        "modes",
        "noise",
        "noise_resolution",
        "profiles",
        "responses",
        "settings",
        "spatial_grid",
        "taper_coupling",
        "wall",
    ):
        expected[name] = (lambda name=name: getattr(simulation, name), None, None)
    return expected


@pytest.mark.parametrize("kind", ["plane_wave", "line"])
def test_crystal_public_members_work_or_refuse_by_name(kind):
    # Every public member of Simulation, found by introspection, either works on a
    # crystal run or refuses it by name before anything runs; a member added later
    # must be classified here. The constructors build other runs and are not called.
    constructors = {
        name
        for name, value in vars(Simulation).items()
        if isinstance(value, classmethod)
    }
    public = {
        name
        for name in vars(Simulation)
        if not name.startswith("_") and name not in constructors
    }
    expected = _members(kind)
    assert public == set(expected)
    for name, (call, error, match) in expected.items():
        if error is None:
            call()
            continue
        with pytest.raises(error, match=match.format(name)):
            call()


@pytest.mark.parametrize("kind", KINDS)
def test_crystal_takes_no_modal_or_flux_branch(kind, monkeypatch):
    # Every driver predicate keyed on a missing geometry or spatial grid takes the
    # crystal branch: no SpatialMedium is read for a transverse edge, the adiabatic
    # taper's warning is not reached, the statistics gate admits the crystal's own
    # statistics, and the record is the crystal's, with no spatial record. The
    # resume's modal power conversion is guarded in the resume tests.
    def refuse(*arguments, **keywords):
        raise AssertionError("a crystal run reached a modal or free-space branch")

    monkeypatch.setattr(simulation_module, "band_wavenumbers", refuse)
    monkeypatch.setattr(simulation_module, "_warn_adiabatic_taper", refuse)
    simulation = _crystal(kind)
    output = _quietly(simulation)
    assert output.n_saved == 2
    assert "absorbed_energy" in output.stat_names
    metadata = simulation.metadata()
    assert metadata.simulation_kind == "crystal"
    assert metadata.spatial is None


CUTOFF_LINE = LineGrid(5e-6, 32)
"""The backend tests' cutoff spacing, 0.3125 um, on a 10 um line: in-band samples lie
off the mask, and the quadratic product puts a little of the polarisation there."""


@pytest.mark.medium
def test_mask_warning_reaches_the_run(monkeypatch, caplog):
    # SEP 8 section 5.6, through the driver: the stated level reaches the run's check
    # at every saved plane, and None reaches it as None. On the cutoff line the
    # off-mask ratio mask_shares[2] grows from 5.9e-14 at the launch to 2.0e-10 (a
    # 1.5 um beam at 1030 nm; the 300 um grids hold no in-band sample off the mask),
    # so a level of 1e-12 (a test value) warns, once per run, and None never does.
    seen: list[float | None] = []
    check = workspace_module.warn_mask_share

    def spy(shares, level, *, z):
        seen.append(level)
        return check(shares, level, z=z)

    monkeypatch.setattr(workspace_module, "warn_mask_share", spy)
    beam = SpatialPulse(
        GaussianPulse(wavelength=WAVELENGTH, fwhm=30e-15, energy=1e-6), 1.5e-6
    )
    shares = {}
    for level in (1e-12, None):
        seen.clear()
        simulation = Simulation.from_crystal(
            GRID,
            CUTOFF_LINE,
            CUTOFF_MEDIUM,
            CUTOFF_ORIENTATION,
            CrystalLaunch.ordinary(beam),
            thresholds=CUTOFF_THRESHOLDS,
            settings=_planed(),
            mask_warning=level,
            launch_budget=BUDGET,
        )
        with caplog.at_level(logging.WARNING, logger=MASK_LOGGER):
            caplog.clear()
            output = cast("MemoryOutput", _quietly(simulation))
            warned = [
                record
                for record in caplog.records
                if record.name == MASK_LOGGER
                and "mask_shares[2]" in record.getMessage()
            ]
        shares[level] = np.array(
            [plane.stats["mask_shares"][2] for plane in output.planes()]
        )
        # The run checks each saved plane until it has warned once.
        crossed = np.flatnonzero(shares[level] > (math.inf if level is None else level))
        checked = N_PLANES + 1 if crossed.size == 0 else int(crossed[0]) + 1
        assert seen == [level] * checked
        assert len(warned) == (0 if level is None else 1)
    assert np.array_equal(shares[1e-12], shares[None])
    assert shares[None][0] < 1e-12 < shares[None][-1]


@pytest.mark.parametrize("backend", ["numpy_ref", "native"])
@pytest.mark.parametrize(
    ("level", "names"),
    [(None, ("energy", "mask_shares")), (1e-3, ("energy",)), (None, ("energy",))],
    ids=["statistic", "warning", "neither"],
)
def test_nothing_on_the_mask_reads_inf_and_the_run_completes(backend, level, names):
    # A single-bin launch on a periodic field grid: its quadratic products land at DC
    # and at twice its bin, both outside the active band, so only the transforms'
    # rounding reaches the mask, and the parts below and above it are nonzero. With
    # nothing on the mask the catalogue defines those ratios as inf; with a rounding
    # residue there they are finite and huge. Either way neither the statistic nor
    # the warning (logged, never raised) refuses the finite state.
    grid = FieldGrid.from_limits(
        LENGTH, WAVELENGTH, (5e-7, 2e-6), 1e-13, collar_fraction=0
    )
    bin_ = grid.n_t // 4
    pulse = DataPulse(
        omega=grid.omega[bin_] + np.linspace(-0.49, 0.49, 5) * grid.omega[1],
        spectrum=np.ones(5, complex),
        energy=1.0,
    )
    simulation = Simulation.from_crystal(
        grid,
        PlaneWaveGrid(),
        MEDIUM,
        ORIENTATION,
        CrystalLaunch.ordinary(pulse),
        thresholds=TEST_THRESHOLDS,
        launch_budget=BUDGET,
        mask_warning=level,
        settings=_settings(backend=backend, stats=StatsSpec(names=names)),
        absorber=False,
        boundary_check=None,
    )
    output = simulation.run(progress="none")
    assert np.allclose(output["stats/energy"], 1.0, rtol=1e-12, atol=0.0)
    if "mask_shares" in names:
        shares = np.asarray(output["stats/mask_shares"])
        assert shares.shape == (2, 4)
        assert not np.any(np.isnan(shares))
        assert np.all(shares >= 0.0)
        # The part on the mask is rounding alone: the products' transforms leave at
        # most a few units of (n_t eps)^2 ~ 3e-27 of the total there (n_t = 256);
        # 1e-20 is that with a margin of more than 1e6. Exactly 0.0 when none lands.
        assert np.all(shares[:, 3] <= 1e-20)
        # The parts below and above the band are each about a third or more of the
        # total (DC and twice the launch bin), so over a share of at most 1e-20 they
        # read above 1e19, or inf with nothing on the mask; 1e12 is far above any
        # ratio of physical content on the mask.
        assert np.all(shares[:, :2] > 1e12)


# --- an envelope run's record: the carrier and the synthesis recipe -----------------

EVEN_CARRIER = 1030e-9
"""A requested carrier, m, that the envelope grid below moves to bin 40 (asserted)."""

ODD_CARRIER = 1020e-9
"""A requested carrier, m, that the envelope grid below moves to bin 41 (asserted).

An odd bin shows what an even one hides: the carrier's samples on the centred time
axis carry ``(-1)^m``, so a wrong time origin changes the field's sign at odd ``m``
only.
"""


@dataclasses.dataclass(frozen=True)
class EnvelopeCase:
    """A plane-wave crystal problem on an envelope grid, built by hand."""

    requested: EnvelopeGrid
    grid: EnvelopeGrid
    problem: PropagationProblem
    request: RunRequest
    tables: CrystalTables
    carrier: dict[str, float | int]


@functools.cache
def envelope_case(wavelength: float, *, moved: bool = True) -> EnvelopeCase:
    """The shared plane-wave problem moved onto an envelope grid at `wavelength`.

    With ``moved=False`` the grid is the requested one, off the lattice, as the
    assembly's bypass runs it.

    The grid is moved onto the frequency lattice as a run moves it; the branch
    tables and the operator are built on it by the functions the assembly calls,
    and they, the grids and the tables with their carrier replace the field
    problem's. Only what the record reads is the envelope's: the problem is not run.
    Built once per wavelength and read-only. The grid is one the route admits: it
    is oversampled (``thg=True``: n_to = 2 n_t) so that the quadratic temporal rule
    holds, and the premises assert it.
    """
    requested = EnvelopeGrid.from_limits(
        LENGTH, wavelength, (5e-7, 2e-6), 1e-13, thg=True
    )
    grid = moved_grid(requested) if moved else requested
    assert (grid is not requested) == moved  # premise: the carrier moves, if asked
    problem, request = make_crystal_problem("plane_wave")
    tables = crystal_tables_of(problem.route)
    assert tables is not None
    case = crystal_case("plane_wave")
    # Premises: the route's temporal rule holds, and the fine and coarse sample
    # counts differ, so that one taken for the other is seen.
    assert envelope_support_refusal(grid, 0.0, case.thresholds.product_margin) is None
    assert grid.n_to != grid.n_t
    branches = branch_tiles(
        MEDIUM, ORIENTATION, grid, case.space, frame=FRAME, thresholds=case.thresholds
    )
    spectral = hold(np.zeros(grid.n_omega))
    linear = crystal_operator(
        branches.k_z,
        branches.admitted,
        omega=grid.omega,
        active=grid.active_mask,
        beta1=tables.beta1,
        spectral_rate=spectral,
        transverse_rate=tables.transverse_rate,
        evanescent_rate=tables.evanescent_rate,
        z_max=LENGTH,
        margin=1.0,
    )
    envelope_tables = dataclasses.replace(
        tables,
        field_map=branches.field_map,
        admitted=branches.admitted,
        anchor_bin=branches.anchor_bin,
        spectral_rate=spectral,
        carrier=hold(carrier_samples(grid)),
    )
    envelope_problem = dataclasses.replace(
        problem,
        grid_kind="envelope",
        shape=(1, 2, grid.n_omega),
        grids=build_masks(grid),
        linear=linear,
        route=dataclasses.replace(problem.route, tables=envelope_tables),
    )
    carrier = {
        "requested_reference_wavelength": requested.reference_wavelength,
        "reference_wavelength": grid.reference_wavelength,
        "shift": grid.omega0 - requested.omega0,
        "bin": carrier_lattice(grid).bin,
    }
    return EnvelopeCase(
        requested, grid, envelope_problem, request, envelope_tables, carrier
    )


def envelope_record(case: EnvelopeCase, **changes: Any) -> dict[str, object]:
    """The crystal record of an envelope case, with its carrier unless changed.

    ``carrier=None`` gives the record without its carrier group, as a file written
    without one holds it: the record is written with the group, which is then
    taken out, since the case's grid is on the lattice, where the record refuses
    ``None``.
    """
    arguments: dict[str, Any] = {
        "medium": MEDIUM,
        "orientation": ORIENTATION,
        "space": PlaneWaveGrid(),
        "feedback_omega": None,
        "mask_warning": None,
        "carrier": case.carrier,
    }
    if "carrier" in changes and changes["carrier"] is None:
        record = envelope_record(case, **(changes | {"carrier": case.carrier}))
        return {key: value for key, value in record.items() if key != "carrier"}
    return crystal_record(case.problem, case.tables, **(arguments | changes))


def envelope_metadata(case: EnvelopeCase, record: dict[str, object] | None = None):
    """The run record of an envelope case, with its crystal record."""
    return metadata_for(
        case.problem,
        case.request,
        case.grid,
        crystal=envelope_record(case) if record is None else record,
    )


def test_envelope_cases_have_the_carrier_bins_they_name():
    # Premises of the tests below: one even and one odd carrier bin, a shift that
    # is not zero, and the tables' carrier on the moved grid's fine axis.
    bins = {}
    for wavelength in (EVEN_CARRIER, ODD_CARRIER):
        case = envelope_case(wavelength)
        bins[wavelength] = case.carrier["bin"]
        assert case.carrier["bin"] * case.grid.d_omega == pytest.approx(
            case.grid.omega0, rel=1e-12
        )
        assert abs(case.carrier["shift"]) > 1e-6 * case.grid.omega0
        assert case.tables.carrier is not None
        assert case.tables.carrier.shape == (case.grid.n_to,)
        assert case.grid.n_omega == case.grid.n_t
    assert bins == {EVEN_CARRIER: 40, ODD_CARRIER: 41}


def test_record_carrier_group_is_unkeyed():
    # The carrier group is stored beside the resume key: the keyed grid holds the
    # carrier the run used and the keyed frame the request. A record with the group,
    # without it, or with any entry changed, has one configuration hash.
    case = envelope_case(EVEN_CARRIER)
    record = envelope_record(case)
    assert record["carrier"] == case.carrier
    keyed = envelope_metadata(case, record)
    without = envelope_metadata(
        case, {key: value for key, value in record.items() if key != "carrier"}
    )
    assert keyed.to_json() != without.to_json()
    assert keyed.configuration_hash() == without.configuration_hash()
    for name, value in case.carrier.items():
        nudged = value + 1 if isinstance(value, int) else value * (1 + 1e-9)
        changed = record | {"carrier": case.carrier | {name: nudged}}
        moved = envelope_metadata(case, changed)
        assert moved.to_json() != keyed.to_json(), name
        assert moved.configuration_hash() == keyed.configuration_hash(), name


FIELD_RECORD_ENTRIES = frozenset({
    "kind", "transverse_measure", "mask_warning", "field_map", "admitted", "k_z",
    "space", "q", "column_weight", "product_box", "active", "omega_active",
    "handed_over", "principal_permittivity", "rotation", "medium", "frame", "beta1",
    "anchor_bin", "gauge_rule", "label_rule", "thresholds", "evanescent_rate",
    "spectral_rate", "transverse_rate", "flux_convention", "field_units",
    "longitudinal_feedback_omega", "longitudinal_feedback_n2",
    "longitudinal_feedback_refused", "synthesis",
})  # fmt: skip
"""A field-grid crystal record's entries, as before envelope grids were admitted."""

FIELD_SYNTHESIS_ENTRIES = frozenset(
    {"omega", "n_t", "dt", "t_first", "t_origin", "x", "y", "recipe"}
)
"""A field-grid record's synthesis entries, as before envelope grids were admitted."""


@pytest.mark.parametrize("kind", KINDS)
def test_record_without_carrier_is_byte_identical(kind):
    # A field grid's record gains nothing: no carrier group, no envelope synthesis
    # entry, the field recipe; with carrier=None and without the argument the
    # record, its text and its hash are one. (The bytes of every dataset are held
    # against the code before envelope grids by a comparison outside the suite.)
    problem, request = make_crystal_problem(kind)
    tables = crystal_tables_of(problem.route)
    assert tables is not None
    case = crystal_case(kind)
    arguments: dict[str, Any] = {
        "medium": case.medium,
        "orientation": case.orientation,
        "space": case.space,
        "feedback_omega": None,
        "mask_warning": 0.5,  # a test value
    }
    plain = crystal_record(problem, tables, **arguments)
    explicit = crystal_record(problem, tables, **arguments, carrier=None)
    assert set(plain) == FIELD_RECORD_ENTRIES
    synthesis = cast("dict[str, object]", plain["synthesis"])
    assert set(synthesis) == FIELD_SYNTHESIS_ENTRIES
    assert synthesis["recipe"] == SYNTHESIS_RECIPE
    first = metadata_for(problem, request, GRID, crystal=plain)
    second = metadata_for(problem, request, GRID, crystal=explicit)
    stored = [json.loads(one.to_json()) for one in (first, second)]
    for one in stored:
        one.pop("created")  # the time of building the record, not its content
    assert stored[0] == stored[1]
    assert "carrier" not in stored[0]["crystal"]
    assert first.configuration_hash() == second.configuration_hash()
    # A carrier on a field grid is refused, not written.
    with pytest.raises(DriverError, match="only an envelope grid has a carrier"):
        crystal_record(
            problem, tables, **arguments, carrier=envelope_case(EVEN_CARRIER).carrier
        )


def _dataset(file: h5py.File, name: str) -> h5py.Dataset:
    """The dataset `name` of an open file."""
    dataset = file[name]
    assert isinstance(dataset, h5py.Dataset), name
    return dataset


def _field_record(problem) -> dict[str, object]:
    """The crystal record of the shared plane-wave field problem."""
    tables = crystal_tables_of(problem.route)
    assert tables is not None
    return crystal_record(
        problem,
        tables,
        medium=MEDIUM,
        orientation=ORIENTATION,
        space=PlaneWaveGrid(),
        feedback_omega=None,
        mask_warning=None,
    )


def test_every_carrier_entry_is_described(tmp_path):
    # Read with h5py alone: the carrier group and each of its four entries, and the
    # envelope's two synthesis entries, carry their units and meaning, and hold the
    # values given; solprop reads the same back from meta/json.
    case = envelope_case(ODD_CARRIER)
    metadata = envelope_metadata(case)
    record = cast("dict[str, Any]", metadata.crystal)
    leaves = [
        f"{group}.{name}"
        for group in ("carrier", "synthesis")
        for name in record[group]
    ]
    assert all(path in _CRYSTAL_ENTRIES for path in leaves)
    path = tmp_path / "envelope.h5"
    with HDF5Output(path) as handler:
        handler.open(metadata)
    expected_units = {
        "carrier/requested_reference_wavelength": "m",
        "carrier/reference_wavelength": "m",
        "carrier/shift": "rad/s",
        "carrier/bin": "index",
        "synthesis/omega0": "rad/s",
        "synthesis/carrier_sign": "1",
    }
    with h5py.File(path, "r") as file:
        group = file["crystal/carrier"]
        assert isinstance(group, h5py.Group)
        assert group.attrs["description"] == _CRYSTAL_GROUPS["carrier"]
        assert set(group) == set(case.carrier)
        for name, units in expected_units.items():
            dataset = file[f"crystal/{name}"]
            assert isinstance(dataset, h5py.Dataset)
            assert dataset.attrs["units"] == units, name
            assert str(dataset.attrs["description"]), name
        # On an envelope grid n_omega = n_t and the axis is in FFT order: the
        # field grid's text of these two entries would be false here.
        texts = {
            name: str(_dataset(file, f"crystal/synthesis/{name}").attrs["description"])
            for name in ("n_t", "omega")
        }
        for name, text in texts.items():
            assert text == _ENVELOPE_CRYSTAL_DESCRIPTIONS[f"synthesis.{name}"], name
            assert text != _CRYSTAL_ENTRIES[f"synthesis.{name}"][1], name
        assert "n_t // 2 + 1" not in texts["n_t"]
        # The formulas each text states, pinned as written: the bin spacing from
        # the coarse samples, the offsets in FFT order, n_omega = n_t, and the
        # used carrier from the stored omega0 and its bin.
        pinned = {
            "synthesis/omega": (
                "in FFT order, not sorted",
                "omega0 + p domega",
                "p = 0, 1, ..., n_t / 2 - 1, -n_t / 2, ..., -1",
                "domega = 2 pi / (n_t dt)",
            ),
            "synthesis/n_t": ("on an envelope grid n_omega = n_t",),
            "carrier/reference_wavelength": (
                "2 pi c / synthesis/omega0",
                "omega0 = bin domega",
                "domega = 2 pi / (n_t dt) from synthesis/n_t and synthesis/dt",
            ),
            "carrier/bin": (
                "omega0 = m domega",
                "domega = 2 pi / (n_t dt) from synthesis/n_t and synthesis/dt",
            ),
        }
        for name, statements in pinned.items():
            text = str(_dataset(file, f"crystal/{name}").attrs["description"])
            for statement in statements:
                assert statement in text, (name, statement)
        for name, value in case.carrier.items():
            stored = np.asarray(cast("h5py.Dataset", group[name])[()])
            assert stored.item() == value, name
            assert isinstance(stored.item(), type(value)), name
    read = open_file(path).metadata
    assert read is not None and read.crystal is not None
    assert read.crystal["carrier"] == case.carrier
    assert read.configuration_hash() == metadata.configuration_hash()
    # The requested and used carriers differ, and the shift is used less requested.
    carrier = case.carrier
    assert carrier["requested_reference_wavelength"] == 1020e-9
    assert carrier["reference_wavelength"] != carrier["requested_reference_wavelength"]
    assert carrier["shift"] == case.grid.omega0 - 2 * math.pi * C / 1020e-9
    # A field grid's file keeps the field text of both.
    problem, request = make_crystal_problem("plane_wave")
    field_path = tmp_path / "field.h5"
    with HDF5Output(field_path) as handler:
        handler.open(
            metadata_for(problem, request, GRID, crystal=_field_record(problem))
        )
    with h5py.File(field_path, "r") as file:
        for name in ("n_t", "omega"):
            text = _dataset(file, f"crystal/synthesis/{name}").attrs["description"]
            assert str(text) == _CRYSTAL_ENTRIES[f"synthesis.{name}"][1], name


def _swapped(carrier):
    return carrier | {
        "requested_reference_wavelength": carrier["reference_wavelength"],
        "reference_wavelength": carrier["requested_reference_wavelength"],
    }


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (_swapped, r"carrier\['reference_wavelength'\] = 1.02e-06 gives"),
        (
            lambda carrier: carrier | {"shift": -carrier["shift"]},
            r"carrier\['shift'\] = .* is not the used carrier's angular frequency",
        ),
        (
            lambda carrier: carrier | {"bin": carrier["bin"] + 1},
            r"carrier\['bin'\] = 42 is not the grid's carrier bin",
        ),
        (lambda carrier: carrier | {"bin": 41.0}, r"carrier\['bin'\] must be an int"),
        (lambda carrier: carrier | {"bin": True}, r"carrier\['bin'\] must be an int"),
        (
            lambda carrier: carrier | {"shift": math.nan},
            r"carrier\['shift'\] must be a finite number",
        ),
        (
            lambda carrier: carrier | {"reference_wavelength": -1e-6},
            r"carrier\['reference_wavelength'\] must be a finite, positive wave",
        ),
        (
            lambda carrier: carrier | {"requested_reference_wavelength": 0.0},
            r"carrier\['requested_reference_wavelength'\] must be a finite, pos",
        ),
        (
            lambda carrier: {k: v for k, v in carrier.items() if k != "bin"},
            "carrier must be a mapping of exactly",
        ),
        (
            lambda carrier: carrier | {"omega0": 1.0},
            "carrier must be a mapping of exactly",
        ),
    ],
)
def test_record_refuses_a_carrier_that_is_not_the_grid_s(change, match):
    case = envelope_case(ODD_CARRIER)
    with pytest.raises(DriverError, match=match):
        envelope_record(case, carrier=change(dict(case.carrier)))


@pytest.mark.parametrize("wavelength", [EVEN_CARRIER, ODD_CARRIER])
def test_record_holds_the_carrier_to_its_rounding(wavelength):
    # The shift is compared within 8 eps of omega0: one off by 7 eps is the run's,
    # one off by 9 eps is not.
    case = envelope_case(wavelength)
    unit = EPSILON * case.grid.omega0
    shift = case.carrier["shift"]
    inside, outside = shift + 7 * unit, shift + 9 * unit
    # Premise: the shift's own rounding is far below a unit, so the offsets are
    # held as written.
    assert abs((inside - shift) - 7 * unit) < 0.01 * unit
    assert abs((outside - shift) - 9 * unit) < 0.01 * unit
    assert envelope_record(case, carrier=case.carrier | {"shift": inside})
    with pytest.raises(DriverError, match=r"carrier\['shift'\] = .* is not the used"):
        envelope_record(case, carrier=case.carrier | {"shift": outside})


def test_record_refuses_a_carrier_without_its_wavelengths():
    # None passes no annotation; production does not check annotations, so the
    # record refuses it itself.
    case = envelope_case(ODD_CARRIER)
    carrier = case.carrier | {"requested_reference_wavelength": None}
    with pytest.raises(DriverError, match="must be a finite, positive wavelength"):
        unchecked(crystal_record)(
            case.problem,
            case.tables,
            medium=MEDIUM,
            orientation=ORIENTATION,
            space=PlaneWaveGrid(),
            feedback_omega=None,
            mask_warning=None,
            carrier=carrier,
        )


def _record_arguments() -> dict[str, Any]:
    """The plane-wave envelope case's record arguments, carrier left out."""
    return {
        "medium": MEDIUM,
        "orientation": ORIENTATION,
        "space": PlaneWaveGrid(),
        "feedback_omega": None,
        "mask_warning": None,
    }


@pytest.mark.parametrize("wavelength", [EVEN_CARRIER, ODD_CARRIER])
def test_record_refuses_no_carrier_on_a_lattice_envelope_grid(wavelength):
    # A run on an envelope grid on the lattice moved its carrier there: a record
    # without the group would not say which carrier was requested, so None is
    # refused, by name, given or defaulted.
    case = envelope_case(wavelength)
    mu = case.grid.omega0 / case.grid.d_omega
    assert abs(mu - round(mu)) <= 1e-9  # the premise: on the lattice
    given: dict[str, Any]
    for given in ({"carrier": None}, {}):
        with pytest.raises(
            DriverError, match=r"carrier=None was given .* on the frequency lattice"
        ):
            crystal_record(case.problem, case.tables, **_record_arguments(), **given)


def test_record_without_a_carrier_off_the_lattice_has_no_group():
    # An envelope grid off the lattice, whose carrier was not moved (the requested
    # grid, as the assembly's bypass runs it), has no bin: None is its carrier,
    # and the group is not written. The envelope's synthesis is written all the
    # same.
    case = envelope_case(EVEN_CARRIER, moved=False)
    mu = case.grid.omega0 / case.grid.d_omega
    assert abs(mu - round(mu)) > 0.1  # the premise: off the lattice
    arguments = _record_arguments()
    record = crystal_record(case.problem, case.tables, **arguments, carrier=None)
    assert "carrier" not in record
    synthesis = cast("dict[str, object]", record["synthesis"])
    assert synthesis["recipe"] == ENVELOPE_SYNTHESIS_RECIPE
    assert set(synthesis) == FIELD_SYNTHESIS_ENTRIES | {"omega0", "carrier_sign"}
    assert synthesis["omega0"] == case.requested.omega0
    # A carrier given there is refused: it has no bin.
    with pytest.raises(DriverError, match=r"carrier\['bin'\] = 40 is not the grid's"):
        crystal_record(case.problem, case.tables, **arguments, carrier=case.carrier)


def _stored_synthesis(path) -> dict[str, Any]:
    """The /crystal/synthesis parameters and the first saved plane, read with h5py."""
    with h5py.File(path, "r") as file:
        synthesis: dict[str, Any] = {
            name: np.asarray(
                cast("h5py.Dataset", file[f"crystal/synthesis/{name}"])[()]
            )
            for name in ("n_t", "dt", "t_first", "t_origin", "omega0", "carrier_sign")
        }
        synthesis["omega"] = np.asarray(
            cast("h5py.Dataset", file["crystal/synthesis/omega"])[()]
        )
        synthesis["field_map"] = np.asarray(
            cast("h5py.Dataset", file["crystal/field_map"])[()]
        )
        synthesis["plane"] = np.asarray(cast("h5py.Dataset", file["field"])[0])
        recipe = cast("h5py.Dataset", file["crystal/synthesis/recipe"])
        synthesis["recipe"] = recipe.asstr()[()]
    return synthesis


def _envelope_synthesis(spectrum, stored, *, sign=None, t_first=None) -> np.ndarray:
    """Step (4) of the stored recipe on a kernel spectrum, with the stored values.

    `sign` and `t_first` replace the stored carrier sign and first time, to show
    that the result depends on them.
    """
    n_t = int(stored["n_t"])
    sign = int(stored["carrier_sign"]) if sign is None else sign
    first = float(stored["t_first"]) if t_first is None else t_first
    times = first + float(stored["dt"]) * np.arange(n_t)
    envelope = np.fft.ifft(spectrum, n=n_t)
    return np.real(envelope * np.exp(sign * 1j * float(stored["omega0"]) * times))


@pytest.mark.parametrize("offset", [3, 4, -5])
@pytest.mark.parametrize("wavelength", [EVEN_CARRIER, ODD_CARRIER])
def test_envelope_recipe_reconstructs_a_tone(wavelength, offset, tmp_path):
    # A one-bin kernel state n_t (-1)^j at offset j is the unit tone
    # cos((omega0 + j domega) t) on the grid's centred time axis. Written to a file
    # and formed by the recipe the file states, with the parameters it stores (read
    # with h5py alone): step (1) a = (-1)^k conj(A), step (2) the map, step (4)
    # Re(ifft(.) exp(s 1j omega0 t_n)), t_n = t_first + n dt. The plane wave has one
    # column, so step (3) is the identity.
    case = envelope_case(wavelength)
    grid = case.grid
    n_t = grid.n_t
    k = offset % n_t
    state = np.zeros((1, 2, n_t), complex)
    state[0, 0, k] = n_t * (-1.0) ** offset
    path = tmp_path / "tone.h5"
    with HDF5Output(path) as handler:
        handler.open(envelope_metadata(case))
        handler.save(SavedPlane(z=0.0, field=state))
    stored = _stored_synthesis(path)
    assert stored["recipe"] == ENVELOPE_SYNTHESIS_RECIPE
    # The text's load-bearing statements, pinned: the time axis, the full sum, the
    # bin spacing, and the tone in each convention.
    for statement in (
        "exp(s 1j omega0 t_n)",
        "t_n = t_first + n dt = (n - n_t / 2) dt",
        "every bin with weight 1",
        "domega = 2 pi / (n_t dt)",
        "the kernel's spectrum n_t (-1)^p at offset p",
        "the stored (optics) spectrum n_t.",
        "(-1)^k conj(A[c, j, k])",
    ):
        assert statement in stored["recipe"], statement
    plane = stored["plane"]
    kernel = (-1.0) ** np.arange(n_t) * np.conj(plane)
    # The file's (optics) spectrum of the tone is n_t, its sign gone.
    assert plane[0, 0, k] == n_t
    field_map = stored["field_map"]
    component = int(np.argmax(np.abs(field_map[0, :, 0, k])))
    weight = field_map[0, component, 0, k]
    assert abs(weight) > 0.1  # premise: the tone's bin carries the slow branch
    spectrum = np.einsum("jk,jk->k", field_map[0, component], kernel[0])
    # The reference: the grid's own time axis and frequency, not the file's.
    phase = (grid.omega0 + offset * grid.d_omega) * grid.t
    expected = weight * np.cos(phase)
    # One inverse transform, then the carrier exp(1j omega0 t_n), whose phase, up to
    # about m pi, is rounded at eps of itself: measured 1.8e-14 to 3.0e-14, the
    # carrier's part, against about 9e-13.
    tolerance = fft_bound(n_t) + 4 * EPSILON * np.max(np.abs(phase))
    formed = _envelope_synthesis(spectrum, stored)
    assert np.max(np.abs(formed - expected)) <= tolerance
    # The optics form the recipe states, on the stored plane: weight 1 on every
    # bin, exp(-1j omega_k t), t from the window centre.
    times = grid.t - float(stored["t_origin"])
    phases = np.outer(stored["omega"], times)
    optics = np.real(
        np.einsum("k,kt->t", field_map[0, component, 0] * plane[0, 0],
                  np.exp(-1j * phases)) / n_t
    )  # fmt: skip
    # One bin's term, whose phase omega_k t is rounded at eps of itself (up to about
    # (m + n_t / 2) pi); four of those. Measured 0 to 2.2e-16, a thousand times or
    # more below: the reference forms the same phase from an axis equal to the
    # stored one to the last bit or two, so most of the rounding cancels; the bound
    # is the phase's own.
    assert np.max(np.abs(optics - expected)) <= 4 * EPSILON * np.max(np.abs(phases))
    # Premises: each stored parameter and factor matters. Without (-1)^j an odd
    # offset gives the negative tone; without the 1/n_t of ifft, n_t times it; the
    # carrier conjugated, or the time origin at the first sample at an odd carrier
    # bin, differ by more than 0.1; a field grid's recipe (a one-sided real inverse
    # transform) is not this field at all.
    unsigned = _envelope_synthesis(spectrum * (-1.0) ** offset, stored)
    if offset % 2:
        assert np.max(np.abs(unsigned + expected)) <= tolerance
        assert np.max(np.abs(unsigned - expected)) > 0.1
    else:
        assert np.max(np.abs(unsigned - expected)) <= tolerance
    assert np.max(np.abs(n_t * formed - expected)) > 0.1
    conjugated = _envelope_synthesis(spectrum, stored, sign=-1)
    assert np.max(np.abs(conjugated - expected)) > 0.1
    shifted = _envelope_synthesis(spectrum, stored, t_first=0.0)
    if case.carrier["bin"] % 2:
        assert np.max(np.abs(shifted - expected)) > 0.1
    assert np.max(np.abs(np.fft.irfft(spectrum, n_t) - expected)) > 0.1
