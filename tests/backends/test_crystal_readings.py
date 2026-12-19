# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The crystal route's readings: the mask diagnostic and the product box (SEP 8).

``mask_shares`` (section 5.6, V-E1) and ``product_margin_share`` (section 6.7) at
saved planes, the once-per-run mask warning, and the warning level's path from
:func:`solprop.driver.run.run_problem` to the workspace, with the doors a request
could take around the crystal statistics' refusals.
"""

import dataclasses
import logging
import math
import types
from typing import Any

import numpy as np
import pytest

from backends.crystal_cases import FRAME, GRID, KINDS, make_crystal_problem
from backends.crystal_cases import crystal_case as builder_case
from backends.crystal_runs import (
    crystal_case,
    d22_medium,
    quasi_cw_launch,
    sum_launches,
    with_stats,
)
from bounds import EPS, fft_bound, gamma
from driver.test_crystal_simulation import _simulation as _crystal_simulation
from output.test_crystal_record import _assert_same as _assert_same_record
from runtime_types import unchecked
from sessions.executors import IDENTITY, Started, drive
from solprop.backends.crystal_statistics import (
    CrystalReadings,
    MaskShares,
    collect_crystal,
    crystal_energy,
    mask_share_ratios,
    off_mask_energy,
    warn_mask_share,
)
from solprop.backends.numpy_ref.backend import NumpyRefBackend
from solprop.backends.numpy_ref.crystal_pass import CrystalPass
from solprop.backends.numpy_ref.session import HostPrepared, HostSession
from solprop.backends.registry import select
from solprop.backends.session import Start
from solprop.constants import EPS0, C
from solprop.crystal import CrystalOrientation
from solprop.driver import Simulation
from solprop.driver import run as driver_run
from solprop.driver.crystal_record import crystal_record
from solprop.driver.estimate import plane_bytes
from solprop.driver.metadata import metadata_for
from solprop.driver.run import run_problem
from solprop.exceptions import BackendError, DriverError
from solprop.fourier import energy_weights
from solprop.grid import PlaneWaveGrid
from solprop.output import HDF5Output, MemoryOutput, open_file
from solprop.processing.crystal import branch_amplitudes
from solprop.stats import StatsSpec
from solprop.translate.routes import crystal_tables_of

LOGGER = "solprop.backends.crystal_statistics"
"""The logger the mask warning goes to."""

WAVELENGTH = 1030e-9
"""The fundamental, m; its second harmonic, 515 nm, lies inside the active band."""

ORIENTATION = CrystalOrientation.from_wave_normal(0.4, 0.0)
"""The optic axis at 0.4 rad from laboratory z, in the xz plane."""

LEVEL = 1e-3
"""A test value of the mask-share warning level: SEP 8 Appendix E sets none."""


def _tables(problem):
    tables = crystal_tables_of(problem.route)
    assert tables is not None
    return tables


def _two_pulse_case():
    """The plane wave in the d22 crystal, co-timed 1030 nm and 515 nm pulses.

    On the nonlinear grid (active band 409 to 5908 nm, n_t = 2560): rectification
    lies below the band, the sum frequency (343 nm) and the fourth harmonic (257 nm)
    above it. One 1030 nm pulse alone would put nothing above the band.
    """
    launch = sum_launches(
        *(
            quasi_cw_launch(
                branch=0, wavelength=wavelength, fwhm=150e-15, peak_field=1e8
            )
            for wavelength in (WAVELENGTH, WAVELENGTH / 2.0)
        )
    )
    return crystal_case(
        PlaneWaveGrid(),
        d22_medium(),
        ORIENTATION,
        launch,
        frame=FRAME,
        length=1e-4,
        steps=2,
    )


def _synthesised_shares(case, state) -> tuple[float, float, float]:
    """Below, in and above the band, as shares of sum nu |P~|^2, synthesised here.

    The d22 crystal's only product on the plane wave is o + o -> o, P_y = 2 eps0 d22
    E_y^2, with E_y the ordinary field: so P is a constant times E_y(t)^2 and its
    shares are those of the windowed square of E_y on the fine grid, unmasked. E_y is
    the zero-padded coarse spectrum's inverse transform; the constants cancel.
    """
    grids = case.translation.problem.grids
    field = case.tables.field_map[0, 1, 0, :] * state[0, 0, :]
    padded = np.zeros(grids.n_to // 2 + 1, dtype=complex)
    padded[grids.crop_index] = field
    signal = np.fft.irfft(padded, grids.n_to)
    spectrum = np.fft.rfft(grids.t_window_fine * signal**2)
    # One-sided: the zero and Nyquist bins stand for themselves, the rest for two.
    weight = np.full(spectrum.size, 2.0)
    weight[[0, -1]] = 1.0
    power = weight * np.abs(spectrum) ** 2
    active = grids.crop_index[grids.active_mask]
    assert np.all(np.diff(active) == 1)
    bins = np.arange(spectrum.size)
    total = float(np.sum(power))
    below = float(np.sum(power[bins < active[0]])) / total
    above = float(np.sum(power[bins > active[-1]])) / total
    return below, 1.0 - below - above, above


def test_v_e1_mask_shares_statistic_is_the_diagnostic():
    # SEP 8 V-E1, section 5.6: run through run_problem with the level, the launch
    # plane's mask_shares is the mask diagnostic of the state there, relative to its
    # part on M, and the shares of the total it determines are the test's own
    # unmasked synthesis of the polarisation. About 0.5 s (the nonlinear grid).
    case = _two_pulse_case()
    problem, request = with_stats(case.translation, ("mask_shares", "energy"))
    backend = NumpyRefBackend(problem, request, grid=case.grid)
    handler = MemoryOutput()
    record = crystal_record(
        problem,
        case.tables,
        medium=case.medium,
        orientation=ORIENTATION,
        space=case.space,
        feedback_omega=None,
        mask_warning=None,
    )
    run_problem(
        problem,
        backend,
        handler,
        start=Start.entrance(problem),
        metadata=metadata_for(problem, request, case.grid, crystal=record),
        mask_warning=None,
    )
    found = np.asarray(handler["stats/mask_shares"])[0]
    assert found.shape == (4,)
    # The launch plane's committed state is the launch, which lies on M.
    crystal_pass = backend.workspace._crystal
    assert crystal_pass is not None
    shares = crystal_pass.mask_shares(problem.initial.field0)
    backend.close()
    expected = np.array(
        [
            shares.below / shares.on_mask,
            shares.above / shares.on_mask,
            shares.off_mask / shares.on_mask,
            shares.on_mask / shares.total,
        ]
    )
    assert np.array_equal(found, expected)
    assert shares.below > 0.0
    assert shares.above > 0.0
    # The shares of the total, r_i r_3 and r_3, add to 1 (three products and a sum).
    on = found[3]
    recovered = [found[0] * on, found[1] * on, found[2] * on, on]
    assert abs(math.fsum(recovered) - 1.0) <= 8 * EPS
    # Against the test's own synthesis, to the rounding of the transform pairs
    # (measured 5.6e-17): below, on M (nothing is off M at q = 0), above.
    below, inside, above = _synthesised_shares(case, problem.initial.field0)
    bound = fft_bound(problem.grids.n_to)
    assert abs(recovered[0] - below) <= bound
    assert abs(recovered[3] - inside) <= bound
    assert abs(recovered[1] - above) <= bound
    assert recovered[2] == 0.0
    # Equal envelopes on cos(wt) and cos(2wt): the mean squares of E^2's terms give
    # 4/9 below (DC), 5/18 above (3w, 4w) and 5/18 in band (w, 2w).
    assert abs(below - 4 / 9) <= bound
    assert abs(above - 5 / 18) <= bound


def test_mask_shares_of_a_zero_part_on_the_mask():
    # Section 5.6, as the statistic documents: with nothing on M the ratios are inf
    # where their part is nonzero and 0.0 where it is zero, the fourth 0.0; a zero
    # polarisation gives four zeros.
    problem, _ = make_crystal_problem("line")
    state = np.zeros(problem.shape, dtype=complex)
    spec = StatsSpec(names=("mask_shares",))

    def collect(shares: MaskShares) -> np.ndarray:
        values = collect_crystal(
            spec,
            state,
            0.0,
            grid=GRID,
            problem=problem,
            tables=_tables(problem),
            node_chunk=4,
            mask_warning=LEVEL,
            readings=CrystalReadings(absorbed_energy=None, mask_shares=shares),
        )
        return values["mask_shares"]

    found = collect(MaskShares(below=1.0, above=0.0, off_mask=2.0, on_mask=0.0))
    assert np.array_equal(found, [math.inf, 0.0, math.inf, 0.0])
    found = collect(MaskShares(below=0.0, above=0.0, off_mask=0.0, on_mask=0.0))
    assert np.array_equal(found, np.zeros(4))
    # Through the workspace, the zero state's own diagnostic.
    backend = NumpyRefBackend(*make_crystal_problem("line"), grid=GRID)
    workspace = backend.workspace
    workspace.load(state, None, z=0.0, resume=False)
    workspace.bind_crystal_statistics(mask_warning=LEVEL)
    assert np.array_equal(workspace.stats(spec, 0.0)["mask_shares"], np.zeros(4))
    backend.close()


def _off_mask_state(problem, seed: int) -> np.ndarray:
    """A random two-branch state on every in-band sample, on M and off it, V/m."""
    rng = np.random.default_rng(seed)
    shape = problem.shape
    state = 1e6 * (rng.standard_normal(shape) + 1j * rng.standard_normal(shape))
    return state * problem.grids.active_mask[None, None, :]


@pytest.mark.parametrize("kind", ["line", "cartesian"])
def test_v_e1_off_mask_content_reads_zero_after_a_step(kind):
    # SEP 8 V-E1, on the cutoff grid (the 300 um grids hold no in-band sample off M):
    # content off M inside the band, handed to finish (translation refuses such a
    # launch and load zeroes it), is exactly zero after it, stronger than the SEP's
    # "decays": the cap of D is never exercised by a run. The statistics then read
    # the energy of the part on M, and an evanescent removal of 0.0.
    problem, request = make_crystal_problem(kind, off_mask=True)
    tables = _tables(problem)
    weights = energy_weights(GRID.n_omega, GRID.dt, kind="field")
    state = _off_mask_state(problem, 31)
    off = ~tables.admitted & problem.grids.active_mask
    assert off.any()
    assert off_mask_energy(state, tables, weights) > 0.0
    backend = NumpyRefBackend(problem, request, grid=GRID)
    workspace = backend.workspace
    workspace.load(state, None, z=0.0, resume=False)
    workspace.bind_crystal_statistics(mask_warning=None)
    spec = StatsSpec(names=("energy", "absorbed_power"))
    # Read off M before the step: the cap's rate is seen.
    workspace.install(state)
    assert workspace.stats(spec, 0.0)["absorbed_power"][2] > 0.0
    finished, _ = workspace.finish(state, 1e-5)
    workspace.install(finished)
    assert np.all(finished.transpose(0, 2, 1)[off] == 0.0)
    on_mask = state * tables.admitted[:, None, :]
    assert np.array_equal(finished, on_mask)
    values = workspace.stats(spec, 1e-5)
    assert values["energy"] == crystal_energy(on_mask, tables, weights)
    assert values["absorbed_power"][2] == 0.0
    backend.close()


def _warning_records(caplog) -> list[logging.LogRecord]:
    return [
        record
        for record in caplog.records
        if record.name == LOGGER and record.levelno == logging.WARNING
    ]


def test_mask_warning_logs_once(caplog):
    # Section 5.6: on the cutoff line with off-M content in the polarisation (a
    # random state on M; the quadratic product falls partly off M), a level below the
    # measured mask_shares[2] warns once over two saved planes, naming the value and
    # the level; a new run (a load) may warn again; None never warns.
    problem, request = make_crystal_problem("line", off_mask=True)
    tables = _tables(problem)
    state = _off_mask_state(problem, 32) * tables.admitted[:, None, :]
    backend = NumpyRefBackend(problem, request, grid=GRID)
    workspace = backend.workspace
    spec = StatsSpec(names=("mask_shares",))
    workspace.load(state, None, z=0.0, resume=False)
    workspace.bind_crystal_statistics(mask_warning=None)
    measured = workspace.stats(spec, 0.0)["mask_shares"][2]
    assert measured > 0.0
    level = 0.5 * float(measured)
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        workspace.stats(spec, 0.0)
        assert not _warning_records(caplog)
        workspace.bind_crystal_statistics(mask_warning=level)
        workspace.stats(spec, 0.0)
        workspace.stats(spec, 1e-5)
        records = _warning_records(caplog)
        assert len(records) == 1
        message = records[0].getMessage()
        assert f"{measured:.3g}" in message
        assert f"{level:.3g}" in message
        assert "mask_shares[2]" in message
        workspace.load(state, None, z=0.0, resume=False)
        workspace.stats(spec, 0.0)
        assert len(_warning_records(caplog)) == 2
        workspace.bind_crystal_statistics(mask_warning=2.0 * float(measured))
        workspace.load(state, None, z=0.0, resume=False)
        workspace.stats(spec, 0.0)
        assert len(_warning_records(caplog)) == 2
    backend.close()


def test_warn_mask_share_reads_the_off_mask_ratio(caplog):
    shares = np.array([5.0, 5.0, 1e-4, 0.1])
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        # The ratios below and above the band (rectification, a Kerr term's third
        # harmonic) never warn, whatever they are.
        assert not warn_mask_share(shares, 1e-3, z=0.0)
        assert not warn_mask_share(shares, None, z=0.0)
        assert warn_mask_share(shares, 1e-5, z=0.0)
        assert not warn_mask_share(np.array([0, 0, 1e-3, 1.0]), 1e-3, z=0.0)
    (record,) = _warning_records(caplog)
    # The diagnostic reads the whole source, the cubic part included with a Kerr term:
    # the message names the nonlinear polarisation, not only the quadratic one.
    message = record.getMessage()
    assert "nonlinear polarisation" in message
    assert "in-band part off" in message
    assert "quadratic" not in message
    assert "mask is 0.0001 of its part on the mask (mask_shares[2])" in message


def _gnlse():
    simulation = Simulation.from_gnlse(
        0.11,
        0.01,
        [0.0, 0.0, -1.183e-26],
        wavelength=835e-9,
        wavelength_limits=(500e-9, 2e-6),
        trange=1e-12,
        width=100e-15,
        peak_power=9.8,
        shape="sech",
        n_save=2,
    )
    problem = simulation.translate()
    request = simulation.run_request()
    backend = select(
        "numpy_ref", problem, request, grid=simulation.grid, modes=simulation.modes
    )
    return problem, request, backend, simulation


def test_crystal_statistics_need_the_warning_level():
    # Section 5.6, Appendix E: no level is defaulted anywhere.
    problem, request = with_stats(make_crystal_problem("line"), ("energy",))
    backend = NumpyRefBackend(problem, request, grid=GRID)
    workspace = backend.workspace
    workspace.load(np.array(problem.initial.field0), None, z=0.0, resume=False)
    with pytest.raises(BackendError, match=r"bind_crystal_statistics"):
        workspace.stats(request.observation.stats, 0.0)
    record = crystal_record(problem, _tables(problem), **_record_arguments("line"))
    metadata = metadata_for(problem, request, GRID, crystal=record)
    # Left out on a crystal run with statistics: refused by name, before the run.
    with pytest.raises(
        DriverError, match=r"\['energy'\].*need mask_warning.*Appendix E"
    ):
        run_problem(
            problem,
            backend,
            MemoryOutput(),
            start=Start.entrance(problem),
            metadata=metadata,
        )
    # A backend that cannot take it.
    stub = types.SimpleNamespace(request=request, name="stub")
    with pytest.raises(DriverError, match="stub backend takes no mask_warning"):
        # Past the runtime check of the annotations, as production calls it.
        unchecked(driver_run._crystal_binding)(
            problem, stub, request.observation.stats, metadata, mask_warning=LEVEL
        )
    # An invalid level is refused by the backend, by name.
    with pytest.raises(BackendError, match="mask-share warning level"):
        run_problem(
            problem,
            backend,
            MemoryOutput(),
            start=Start.entrance(problem),
            metadata=metadata,
            mask_warning=0.0,
        )
    backend.close()
    # Given on any other route: refused by name.
    gnlse, gnlse_request, gnlse_backend, simulation = _gnlse()
    with pytest.raises(DriverError, match=r"mask_warning.*modal|mask_warning is the"):
        run_problem(
            gnlse,
            gnlse_backend,
            MemoryOutput(),
            start=Start.entrance(gnlse),
            metadata=metadata_for(
                gnlse, gnlse_request, simulation.grid, modes=simulation.modes
            ),
            mask_warning=0.1,
        )
    gnlse_backend.close()


def test_run_problem_binds_the_level_where_the_session_reads_it(monkeypatch):
    # The level reaches bind_crystal_statistics once the session exists; a crystal
    # run without statistics needs none beside a record that states none.
    problem, request = with_stats(make_crystal_problem("plane_wave"), ("energy",))
    record = crystal_record(
        problem,
        _tables(problem),
        **_record_arguments("plane_wave"),
    )
    metadata = metadata_for(problem, request, GRID, crystal=record)
    backend = NumpyRefBackend(problem, request, grid=GRID)
    bound = []
    original = backend.workspace.bind_crystal_statistics

    def spy(*, mask_warning):
        bound.append(mask_warning)
        original(mask_warning=mask_warning)

    monkeypatch.setattr(backend.workspace, "bind_crystal_statistics", spy)
    handler = MemoryOutput()
    run_problem(
        problem,
        backend,
        handler,
        start=Start.entrance(problem),
        metadata=metadata,
        mask_warning=LEVEL,
    )
    assert bound == [LEVEL]
    assert np.asarray(handler["stats/energy"]).size == handler.n_saved
    backend.close()
    plain, plain_request = make_crystal_problem("plane_wave")
    assert not plain_request.observation.stats.names
    arguments = _record_arguments("plane_wave", level=None)
    unstated = crystal_record(plain, _tables(plain), **arguments)
    backend = NumpyRefBackend(plain, plain_request, grid=GRID)
    run_problem(
        plain,
        backend,
        MemoryOutput(),
        start=Start.entrance(plain),
        metadata=metadata_for(plain, plain_request, GRID, crystal=unstated),
    )
    backend.close()


@pytest.mark.parametrize("backend", ["numpy_ref", "native"])
def test_metadata_for_derives_the_record_of_a_translated_crystal_simulation(
    backend, tmp_path
):
    # The low-level path: a crystal simulation's own translation, run through
    # run_problem with metadata_for called without its crystal record. The record is
    # derived, equal to the one Simulation.metadata writes, so the file is read as a
    # crystal file: the energy formed from its saved amplitudes and its own record's
    # column weights is the saved statistic.
    simulation = _crystal_simulation(mask_warning=None)
    problem, request = simulation.translate(), simulation.run_request()
    metadata = metadata_for(problem, request, simulation.grid)
    assert metadata.simulation_kind == "crystal"
    expected = simulation.metadata()
    assert expected.crystal is not None and metadata.crystal is not None
    _assert_same_record(expected.crystal, metadata.crystal)
    assert metadata.transverse_measure == expected.transverse_measure
    path = tmp_path / "record.h5"
    run = select(backend, problem, request, grid=simulation.grid)
    try:
        run_problem(
            problem,
            run,
            HDF5Output(path),
            start=Start.entrance(problem),
            metadata=metadata,
            mask_warning=None,
            progress="none",
        )
    finally:
        run.close()
    grid = simulation.grid
    weights = energy_weights(grid.n_omega, grid.dt, kind=grid.kind)
    with open_file(path) as output:
        written = output.metadata
        assert written is not None and written.simulation_kind == "crystal"
        record = written.crystal
        assert record is not None
        columns = np.asarray(record["column_weight"])
        saved = np.asarray(output["stats/energy"])
        formed = [
            EPS0
            * C
            / 2
            * np.sum(
                columns
                * (np.abs(branch_amplitudes(output, z)) ** 2 @ weights).sum(axis=1)
            )
            for z in np.asarray(output["z"])
        ]
    np.testing.assert_allclose(formed, saved, rtol=1e-12)


def test_metadata_for_refuses_a_crystal_problem_it_cannot_derive_a_record_for():
    # A crystal problem assembled directly carries no crystal (medium, orientation,
    # transverse grid) to record: metadata_for names the record to pass rather than
    # write a record of another basis.
    problem, request = make_crystal_problem("plane_wave")
    with pytest.raises(DriverError, match=r"crystal=crystal_record\("):
        metadata_for(problem, request, GRID)


def test_run_problem_refuses_a_record_that_misnames_the_crystal_basis():
    # Both directions, before anything is written: a crystal problem with a record of
    # another basis would be read back as ordinary modal data; a crystal record beside
    # another route's problem would promise a field map nothing in the run used.
    problem, request = make_crystal_problem("plane_wave")
    crystal = crystal_record(
        problem, _tables(problem), **_record_arguments("plane_wave", level=None)
    )
    metadata = metadata_for(problem, request, GRID, crystal=crystal)
    modal = dataclasses.replace(metadata, simulation_kind="multimode", crystal=None)
    backend = NumpyRefBackend(problem, request, grid=GRID)
    with pytest.raises(DriverError, match=r"crystal route .* read back as .*modal"):
        run_problem(
            problem,
            backend,
            MemoryOutput(),
            start=Start.entrance(problem),
            metadata=modal,
        )
    backend.close()
    gnlse, _, gnlse_backend, _ = _gnlse()
    with pytest.raises(DriverError, match=r"crystal record .* not on the crystal"):
        run_problem(
            gnlse,
            gnlse_backend,
            MemoryOutput(),
            start=Start.entrance(gnlse),
            metadata=metadata,
        )
    gnlse_backend.close()


@pytest.mark.parametrize(
    ("recorded", "stated", "match"),
    [
        (LEVEL, 2.0 * LEVEL, r"mask_warning = 0\.002 is not .* states, 0\.001"),
        (LEVEL, None, r"mask_warning = None is not .* states, 0\.001"),
        (None, LEVEL, r"mask_warning = 0\.001 is not .* states, None"),
        (LEVEL, "unstated", r"mask_warning was not stated.* level 0\.001"),
    ],
)
def test_run_problem_refuses_a_level_its_record_does_not_state(
    recorded, stated, match, monkeypatch
):
    # Section 5.6: the file records the level the run used. A stated level that is
    # not the record's, or a level left out beside a record that states one, is
    # refused by name before the session starts, and nothing is bound.
    plain, plain_request = make_crystal_problem("plane_wave")
    record = crystal_record(
        plain,
        _tables(plain),
        **_record_arguments("plane_wave", level=recorded),
    )
    backend = NumpyRefBackend(plain, plain_request, grid=GRID)
    bound = []
    monkeypatch.setattr(
        backend.workspace, "bind_crystal_statistics", lambda **kw: bound.append(kw)
    )
    stated_level = {} if stated == "unstated" else {"mask_warning": stated}
    handler = MemoryOutput()
    with pytest.raises(DriverError, match=match):
        run_problem(
            plain,
            backend,
            handler,
            start=Start.entrance(plain),
            metadata=metadata_for(plain, plain_request, GRID, crystal=record),
            **stated_level,
        )
    assert bound == []
    assert handler.metadata is None
    backend.close()


def _record_arguments(
    kind, *, level: float | None = LEVEL, **options
) -> dict[str, Any]:
    """The crystal record's arguments for a kind's case, with the warning `level`."""
    case = builder_case(kind, **options)
    return {
        "medium": case.medium,
        "orientation": case.orientation,
        "space": case.space,
        "feedback_omega": None,
        "mask_warning": level,
    }


@pytest.mark.parametrize("kind", KINDS)
def test_crystal_statistics_refusals_hold_on_every_path(kind):
    # The crystal refusals (admission by kind, the plane-wave widths, the level) are
    # met whatever the path: backend.prepare and HostPrepared check the run's
    # request (check_preparation); a HostSession built directly skips that check, and
    # meets the collector's own refusal by name at its first plane.
    problem, request = make_crystal_problem(kind)
    backend = NumpyRefBackend(problem, request, grid=GRID)
    foreign = "omega0"
    for name in (foreign, *(("fwhm_r",) if kind == "plane_wave" else ())):
        run = request.for_run(stats=StatsSpec(names=(name,)))
        with pytest.raises(BackendError, match=name):
            backend.prepare(problem, run)
        with pytest.raises(BackendError, match=name):
            HostPrepared(backend, problem, run)
        backend.workspace.bind_crystal_statistics(mask_warning=None)
        session = HostSession(
            backend, problem, run, Start.entrance(problem), owns=False
        )
        with pytest.raises(BackendError, match=name):
            drive(Started(session), export=IDENTITY)
        session.close()
    backend.close()
    # The level is required on the direct path too.
    backend = NumpyRefBackend(problem, request, grid=GRID)
    run = request.for_run(stats=StatsSpec(names=("energy",)))
    session = HostSession(backend, problem, run, Start.entrance(problem), owns=False)
    with pytest.raises(BackendError, match="bind_crystal_statistics"):
        drive(Started(session), export=IDENTITY)
    session.close()
    backend.close()


@pytest.mark.parametrize("kind", KINDS)
def test_product_margin_share_counts_columns_outside_the_box(kind):
    # SEP 8 section 6.7: energy in exactly the columns outside the product box, on
    # branch 1 only (admitted samples; a constructed state), reads (0.0, 1.0); the
    # plane wave's one column is inside: (0.0, 0.0) exactly.
    problem, _ = make_crystal_problem(kind)
    tables = _tables(problem)
    rng = np.random.default_rng(41)
    shape = problem.shape
    state = 1e6 * (rng.standard_normal(shape) + 1j * rng.standard_normal(shape))
    state *= tables.admitted[:, None, :]
    spec = StatsSpec(names=("product_margin_share", "branch_energy"))

    def collect(values: np.ndarray) -> dict[str, np.ndarray]:
        return collect_crystal(
            spec,
            values,
            0.0,
            grid=GRID,
            problem=problem,
            tables=tables,
            node_chunk=5,
            mask_warning=None,
        )

    outside = ~tables.product_box
    if kind == "plane_wave":
        assert not outside.any()
        assert np.array_equal(collect(state)["product_margin_share"], [0.0, 0.0])
        return
    assert (tables.admitted & outside[:, None]).any()
    held = state * outside[:, None, None]
    held[:, 0] = 0.0
    assert np.array_equal(collect(held)["product_margin_share"], [0.0, 1.0])
    # A mixed state, against the test's own sums with branch_energy's weights; the
    # ratio of two sums of the same order differs by gamma(n) of each.
    weights = energy_weights(GRID.n_omega, GRID.dt, kind="field")
    per = tables.column_weight[:, None] * np.einsum(
        "cjb,b->cj", np.abs(state) ** 2, weights
    )
    expected = per[outside].sum(axis=0) / per.sum(axis=0)
    found = collect(state)["product_margin_share"]
    assert np.all(found > 0.0)
    assert np.all(np.abs(found - expected) <= 2 * gamma(state.size) * expected)


@pytest.mark.parametrize("kind", KINDS)
def test_crystal_reading_rows_are_counted_at_their_shapes(kind):
    # The estimate's plane bytes count each reading at its stored shape, (4,) and
    # (2,) float64 on every kind.
    problem, _ = make_crystal_problem(kind)
    base = StatsSpec(names=("energy",))
    for name, size in (("mask_shares", 4), ("product_margin_share", 2)):
        spec = StatsSpec(names=("energy", name))
        assert plane_bytes(problem, spec) - plane_bytes(problem, base) == 8 * size


# --- A stated level takes the diagnostic at every plane (SEP 8 section 5.6) ----------


def _cutoff_run(level: float | None, names: tuple[str, ...]) -> MemoryOutput:
    """Run the cutoff line through run_problem with `names` and the level."""
    problem, request = with_stats(make_crystal_problem("line", off_mask=True), names)
    case = builder_case("line", off_mask=True)
    record = crystal_record(
        problem,
        _tables(problem),
        medium=case.medium,
        orientation=case.orientation,
        space=case.space,
        feedback_omega=None,
        mask_warning=level,
    )
    backend = NumpyRefBackend(problem, request, grid=GRID)
    handler = MemoryOutput()
    run_problem(
        problem,
        backend,
        handler,
        start=Start.entrance(problem),
        metadata=metadata_for(problem, request, GRID, crystal=record),
        mask_warning=level,
    )
    backend.close()
    return handler


def test_a_stated_level_warns_without_mask_shares(caplog, monkeypatch):
    # A run that states a level and collects ("energy",) alone takes the diagnostic
    # at every saved plane and warns once (the cutoff line's launch puts 2.7e-13 of
    # its on-M part off M, above a test level of 1e-13); with None it takes none (no
    # source pass is counted); and the level changes nothing the run records.
    calls: list[int] = []
    original = CrystalPass.mask_shares

    def spy(self, lab):
        calls.append(1)
        return original(self, lab)

    monkeypatch.setattr(CrystalPass, "mask_shares", spy)
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        plain = _cutoff_run(None, ("energy",))
        assert calls == []
        assert not _warning_records(caplog)
        warned = _cutoff_run(1e-13, ("energy",))
    assert len(calls) == warned.n_saved
    assert len(_warning_records(caplog)) == 1
    for key in ("field", "z", "stats/energy"):
        assert np.array_equal(plain[key], warned[key])


def test_a_stated_level_warns_at_a_plane_with_no_statistics(caplog):
    # A plane that collects nothing still takes the diagnostic when a level is
    # stated, and returns no statistic for it.
    problem, request = make_crystal_problem("line", off_mask=True)
    backend = NumpyRefBackend(problem, request, grid=GRID)
    workspace = backend.workspace
    workspace.load(problem.initial.field0, None, z=0.0, resume=False)
    workspace.bind_crystal_statistics(mask_warning=1e-13)
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        assert "mask_shares" not in workspace.stats(StatsSpec(), 0.0)
    assert len(_warning_records(caplog)) == 1
    backend.close()


@pytest.mark.parametrize("bad", [math.nan, math.inf])
def test_a_non_finite_mask_diagnostic_is_refused(bad):
    # A state carrying NaN or Inf gives non-finite mask parts, which fail every
    # comparison: the ratios would read 0.0 and the warning would never fire. With a
    # level stated and no statistics asked the plane is refused by name instead, as
    # it is with mask_shares asked; so are the functions called directly.
    problem, request = make_crystal_problem("line", off_mask=True)
    backend = NumpyRefBackend(problem, request, grid=GRID)
    workspace = backend.workspace
    state = np.array(problem.initial.field0)
    state[0, 0, np.flatnonzero(_tables(problem).admitted[0])[0]] = bad
    workspace.load(state, None, z=0.0, resume=False)
    refusal = r"mask diagnostic is not finite.*mask_shares"
    workspace.bind_crystal_statistics(mask_warning=1e-13)
    with pytest.raises(BackendError, match=refusal):
        workspace.stats(StatsSpec(), 0.0)
    workspace.bind_crystal_statistics(mask_warning=None)
    with pytest.raises(BackendError, match=r"\['mask_shares'\].*need a finite state"):
        workspace.stats(StatsSpec(names=("mask_shares",)), 0.0)
    backend.close()
    with pytest.raises(BackendError, match=refusal):
        mask_share_ratios(MaskShares(1.0, 0.0, bad, 2.0))
    with pytest.raises(BackendError, match=r"not finite at z = 0\.5 m"):
        warn_mask_share(np.array([2.0, 0.0, -bad, 0.3]), None, z=0.5)


def test_an_infinite_mask_ratio_is_read_as_defined(caplog):
    # With nothing on the mask, a nonzero part reads +inf (mask_share_ratios): a
    # defined ratio of a finite state, which the warning compares with its level.
    assert mask_share_ratios(MaskShares(1.0, 2.0, 0.0, 0.0)).tolist() == [
        math.inf,
        math.inf,
        0.0,
        0.0,
    ]
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        assert not warn_mask_share(
            np.array([math.inf, math.inf, 0.0, 0.0]), 1e-3, z=0.0
        )
        assert not warn_mask_share(np.array([0.0, 0.0, math.inf, 0.0]), None, z=0.0)
        assert warn_mask_share(np.array([0.0, 0.0, math.inf, 0.0]), 1e-3, z=0.0)
    assert len(_warning_records(caplog)) == 1


def test_a_stated_level_is_forgotten_when_the_session_ends():
    # A level bound by run_problem for one run does not serve a session started
    # directly afterwards on the same backend: that session's statistics meet the
    # unbound-level refusal.
    problem, request = with_stats(make_crystal_problem("plane_wave"), ("energy",))
    record = crystal_record(
        problem, _tables(problem), **_record_arguments("plane_wave")
    )
    backend = NumpyRefBackend(problem, request, grid=GRID)
    run_problem(
        problem,
        backend,
        MemoryOutput(),
        start=Start.entrance(problem),
        metadata=metadata_for(problem, request, GRID, crystal=record),
        mask_warning=LEVEL,
    )
    session = HostSession(
        backend, problem, request, Start.entrance(problem), owns=False
    )
    with pytest.raises(BackendError, match="bind_crystal_statistics"):
        drive(Started(session), export=IDENTITY)
    session.close()
    backend.close()


class _FailingOutput(MemoryOutput):
    """A memory output whose second saved plane raises, inside the run's session."""

    def save(self, plane, *args, **kwargs):
        if self.n_saved == 1:
            msg = "a failure inside the run"
            raise RuntimeError(msg)
        return super().save(plane, *args, **kwargs)


def _session_fails(*_args: Any, **_kwargs: Any) -> Any:
    msg = "the session failed to start"
    raise RuntimeError(msg)


@pytest.mark.parametrize("backend_name", ["numpy_ref", "native"])
@pytest.mark.parametrize(
    "path", ["refused", "interrupted at the bind", "start fails", "raised"]
)
def test_no_path_leaves_a_stated_level_bound(path, backend_name, caplog, monkeypatch):
    # A run that states a level and is refused before its session starts (a start
    # plane outside the run), that is interrupted once its level is bound and before
    # its session starts, whose session fails to start (the level is bound just
    # before it), or that raises inside its session, leaves no level bound: a later
    # run on the same backend that states none and asks no statistics neither warns
    # nor takes the diagnostic, and statistics asked directly meet the unbound-level
    # refusal. The level, 1e-30, is below the off-mask ratio of the cutoff line's
    # launch (2.7e-13), so a level left bound would warn. On both backends. The normal
    # end is test_a_stated_level_is_forgotten_when_the_session_ends.
    problem, request = make_crystal_problem("line", off_mask=True)
    tables = _tables(problem)
    stated, unstated = (
        crystal_record(
            problem, tables, **_record_arguments("line", off_mask=True, level=level)
        )
        for level in (1e-30, None)
    )
    backend: Any
    if backend_name == "native":
        native = pytest.importorskip("solprop_native")
        backend = native.NativeBackend(problem, request, grid=GRID)
    else:
        backend = NumpyRefBackend(problem, request, grid=GRID)
    start = Start.entrance(problem)
    output = MemoryOutput()
    if path == "refused":
        start.plane_index = 99
        error, match = DriverError, "start_plane must be a save plane"
    elif path == "interrupted at the bind":
        bind = backend.bind_crystal_statistics

        def interrupted(*, mask_warning: float | None) -> None:
            bind(mask_warning=mask_warning)
            raise KeyboardInterrupt

        monkeypatch.setattr(backend, "bind_crystal_statistics", interrupted)
        error, match = KeyboardInterrupt, "^$"
    elif path == "start fails":
        monkeypatch.setattr("solprop.backends.sessions.start_session", _session_fails)
        error, match = RuntimeError, "the session failed to start"
    else:
        output = _FailingOutput()
        error, match = RuntimeError, "a failure inside the run"
    with pytest.raises(error, match=match):
        run_problem(
            problem,
            backend,
            output,
            start=start,
            metadata=metadata_for(problem, request, GRID, crystal=stated),
            mask_warning=1e-30,
        )
    monkeypatch.undo()
    calls: list[int] = []
    original = CrystalPass.mask_shares

    def spy(self, lab):
        calls.append(1)
        return original(self, lab)

    monkeypatch.setattr(CrystalPass, "mask_shares", spy)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        run_problem(
            problem,
            backend,
            MemoryOutput(),
            start=Start.entrance(problem),
            metadata=metadata_for(problem, request, GRID, crystal=unstated),
        )
    assert not _warning_records(caplog)
    if backend_name == "native":
        from solprop_native._core import (  # noqa: PLC0415  # pyright: ignore[reportMissingImports, reportMissingModuleSource]
            _testing,
        )

        # The session's close forgot the earlier level: no mask pass, and nothing
        # bound for statistics asked outside a run.
        assert _testing.crystal_pass_counts(backend._workspace)[1] == 0  # pyright: ignore[reportPrivateUsage]
        assert not backend._crystal_statistics_bound  # pyright: ignore[reportPrivateUsage]
        assert backend._crystal_mask_warning is None  # pyright: ignore[reportPrivateUsage]
    else:
        assert calls == []
        with pytest.raises(BackendError, match="bind_crystal_statistics"):
            backend.workspace.stats(StatsSpec(names=("energy",)), 0.0)
    backend.close()


def test_a_session_that_fails_to_start_on_another_route_raises_its_own_error(
    monkeypatch,
):
    """A run on another route whose session fails to start raises that very error.

    The GNLSE (generalised nonlinear Schrödinger equation) route binds no level, so
    the run has nothing to forget: the backend's ``forget_crystal_statistics`` is
    never called, and the session's error reaches the caller as it was raised.
    """
    gnlse, gnlse_request, gnlse_backend, simulation = _gnlse()
    failure = RuntimeError("the session failed to start")

    def fails(*_args: Any, **_kwargs: Any) -> Any:
        raise failure

    forgotten: list[int] = []
    monkeypatch.setattr("solprop.backends.sessions.start_session", fails)
    monkeypatch.setattr(
        gnlse_backend, "forget_crystal_statistics", lambda: forgotten.append(1)
    )
    with pytest.raises(RuntimeError) as raised:
        run_problem(
            gnlse,
            gnlse_backend,
            MemoryOutput(),
            start=Start.entrance(gnlse),
            metadata=metadata_for(
                gnlse, gnlse_request, simulation.grid, modes=simulation.modes
            ),
        )
    assert raised.value is failure
    assert forgotten == []
    gnlse_backend.close()


def _laboratory_off_mask_ratio(problem, state, space) -> float:
    """``mask_shares[2]`` synthesised here, for a line or a Cartesian grid.

    The field ``F_E a`` per column, summed over the branches, to the nodes (inverse
    transverse transform) and to the fine time grid (the coarse spectrum zero-padded);
    the Voigt products ``(Ex^2, Ey^2, Ez^2, 2EyEz, 2ExEz, 2ExEy)`` contracted with the
    laboratory tensor, times the temporal window; back to the fine spectrum and the
    columns; ``nu |P~|^2`` with the column weights, on the active band, split by the
    admission mask. The constants (2 eps0, the pad scale) cancel in the ratio.
    """
    tables = _tables(problem)
    grids = problem.grids
    electric = np.einsum("ckjb,cjb->ckb", tables.field_map, state)
    n_x, n_y = len(space.x), len(space.y)
    shape = (n_y, n_x, *electric.shape[1:])
    nodes = np.fft.ifft2(electric.reshape(shape), axes=(0, 1)).reshape(electric.shape)
    padded = np.zeros((*nodes.shape[:2], grids.n_to // 2 + 1), dtype=complex)
    padded[..., grids.crop_index] = nodes
    x, y, z = np.moveaxis(np.fft.irfft(padded, grids.n_to, axis=-1), 1, 0)
    voigt = np.stack([x * x, y * y, z * z, 2 * y * z, 2 * x * z, 2 * x * y], axis=1)
    polarisation = np.einsum("iJ,nJt->nit", tables.d_lab, voigt) * grids.t_window_fine
    spectrum = np.fft.rfft(polarisation, axis=-1)
    shape = (n_y, n_x, *spectrum.shape[1:])
    columns = np.fft.fft2(spectrum.reshape(shape), axes=(0, 1)).reshape(spectrum.shape)
    one_sided = np.full(spectrum.shape[-1], 2.0)
    one_sided[[0, -1]] = 1.0
    power = (
        one_sided * np.sum(np.abs(columns) ** 2, axis=1) * tables.column_weight[:, None]
    )
    band = np.zeros(spectrum.shape[-1], dtype=bool)
    band[grids.crop_index[grids.active_mask]] = True
    admitted = np.zeros(power.shape, dtype=bool)
    admitted[:, grids.crop_index] = tables.admitted
    on_mask = math.fsum(power[admitted & band].ravel())
    off_mask = math.fsum(power[~admitted & band].ravel())
    return off_mask / on_mask


@pytest.mark.parametrize("kind", ["line", "cartesian"])
def test_off_mask_ratio_against_a_laboratory_synthesis(kind):
    # SEP 8 V-E1 on the cutoff grids, a random state on M: the statistic's off-mask
    # ratio is the test's own synthesis of the polarisation (above), to the rounding
    # of the transforms of the two passes, each within fft_bound of the norm: measured
    # 4.0e-16 (line) and 1.4e-16 (Cartesian) relative, for ratios of 0.41
    # and 0.79.
    problem, request = make_crystal_problem(kind, off_mask=True)
    tables = _tables(problem)
    state = _off_mask_state(problem, 7) * tables.admitted[:, None, :]
    backend = NumpyRefBackend(problem, request, grid=GRID)
    workspace = backend.workspace
    workspace.load(state, None, z=0.0, resume=False)
    workspace.bind_crystal_statistics(mask_warning=None)
    found = float(
        workspace.stats(StatsSpec(names=("mask_shares",)), 0.0)["mask_shares"][2]
    )
    backend.close()
    space = builder_case(kind, off_mask=True).space
    expected = _laboratory_off_mask_ratio(problem, state, space)
    assert expected > 0.1
    grids = problem.grids
    bound = 4.0 * (fft_bound(grids.n_to) + fft_bound(len(tables.column_weight)))
    assert abs(found - expected) <= bound * expected


def test_the_timing_probe_releases_its_held_account():
    # A trial read back by the timing probe is never committed: its finished state is
    # not held with an account afterwards, and the committed account is unchanged.
    problem, request = with_stats(
        make_crystal_problem("plane_wave"), ("absorbed_energy",)
    )
    backend = NumpyRefBackend(problem, request, grid=GRID)
    probe = backend.timing_probe(Start.entrance(problem))
    probe.trial()
    probe.field()
    workspace = backend.workspace
    assert workspace._pending is None
    assert np.array_equal(workspace.absorbed_energy(), np.zeros(2))
    backend.close()
