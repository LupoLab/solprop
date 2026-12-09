# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""SEP 55, phase 4: what a run launches into a channel over part of the band.

The noise draw masked to each channel's band (V10); a beam coupled with
``vector_paraxial`` on the channels present at each bin (V11, and the launch of
V20); a named-channel launch masked and warned of, or refused when nothing of it is
left; and an input or a problem with light where a channel is absent, refused.

The guide is the parabolic graded-index sector of ``test_channel_mask``: three LP0m
channels on the 65-bin grid of :func:`modal_provider_cases.grin_grid`, with limits
raised into the lit band through ``limits``.
"""

import copy
import dataclasses
import warnings
from typing import Any, cast

import numpy as np
import pytest

from modal_provider_cases import grin_grid
from solprop.coupling import CouplingModel, FieldPlane, PlaneGeometry, couple
from solprop.driver import Simulation
from solprop.driver.inputs import _general_noise, _shot_noise
from solprop.driver.routes import general as general_route
from solprop.exceptions import (
    ChannelEdgeWarning,
    ChannelSupportWarning,
    DriverError,
    GeneralModalBasisWarning,
    OutputError,
    TranslationError,
)
from solprop.grid import RadialGrid
from solprop.linear import channel_band
from solprop.modes.guide import EDGE_WARNING_FRACTION, edge_bands
from solprop.output.memory import MemoryOutput
from solprop.processing.modal import channel_amplitudes, reference_tables
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.stats import StatsSpec
from solprop.translate.modal_tables import project_transverse_field
from solprop.translate.routes import GeneralRoute

pytestmark = [
    pytest.mark.filterwarnings("ignore::solprop.exceptions.GeneralModalBasisWarning"),
    pytest.mark.filterwarnings("ignore::solprop.exceptions.BoundaryWarning"),
]

LENGTH = 1e-3
"""The runs' length, m, the grid's own: two steps where a test propagates."""

VECTOR = CouplingModel("vector_paraxial", model_error=0.2)


def _guide(count=3, **options):
    """The graded-index guide of the phase-3 tests, its build warning silenced."""
    from backends.test_channel_mask import _guide as built  # noqa: PLC0415

    return built(count, **options)


def _simulation(guide, **options):
    """Return a short general modal simulation of a guide on the grid, noise off."""
    grid = grin_grid()
    arguments = {
        "wavelength": 2 * np.pi * 299792458.0 / float(grid.omega0),
        "energy": 1e-12,
        "fwhm": 10e-15,
        "shape": "gauss",
        "backend": "numpy_ref",
        "dz_max": LENGTH / 2,
        "dz_init": LENGTH / 2,
        "n_save": 2,
        "noise": None,
        # A launch cut at a limit has a step in frequency and so a slow tail in time,
        # which reaches the window's guards: that is the edge these tests make, and
        # not the window's.
        "boundary_check": None,
    } | options
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", GeneralModalBasisWarning)
        return Simulation.from_waveguide(
            (), LENGTH, provider=guide, grid=grid, **arguments
        )


def _channel_mask(problem):
    """Return a general problem's channel mask, the route narrowed."""
    route = problem.route
    assert isinstance(route, GeneralRoute)
    return np.asarray(route.channel_mask)


def _sampling(guide):
    """Return a guide's sampling, which every guide here declares."""
    sampling = guide.sampling
    assert sampling is not None
    return sampling


def _bands(guide, grid):
    """Each channel's bins, shape (n_modes, n_omega)."""
    return np.stack([channel_band(one, grid) for one in guide.mode_collection])


@pytest.fixture(scope="module")
def raised():
    """Three channels, LP0,3's limit raised to the grid's centre."""
    return _guide(3, limits={"LP0,3": float(grin_grid().omega0)})


def test_the_noise_draw_is_the_unmasked_one_inside_each_band(raised):
    """V10: one seed; equal in present bins, zero in absent ones."""
    grid = grin_grid()
    bands = _bands(raised, grid)
    for model in ("input", "modified"):
        masked = _general_noise(model, grid, 7, raised)
        plain = _shot_noise(model, grid, 7, n_modes=3)
        assert masked is not None and plain is not None
        present = bands[:, None, :]
        assert np.array_equal(
            masked.spectrum[np.broadcast_to(present, masked.spectrum.shape)],
            plain.spectrum[np.broadcast_to(present, plain.spectrum.shape)],
        )
        assert np.all(masked.spectrum[:, 0][~bands] == 0.0)
        assert np.any(plain.spectrum[2, 0][grid.active_mask & ~bands[2]] != 0.0)


def test_the_problem_carries_the_masked_noise_floor(raised):
    """The floor the monitor and the processing subtract holds nothing absent."""
    simulation = _simulation(raised, noise="input", seed=3)
    problem = simulation.translate()
    noise0 = problem.initial.noise0
    assert noise0 is not None
    assert np.all(noise0[:, 0][~_channel_mask(problem)] == 0.0)
    assert np.any(noise0[2, 0][_channel_mask(problem)[2]] != 0.0)


def test_a_named_channel_launch_is_masked_and_warned_of(raised, monkeypatch):
    """The pulse meets its energy first; what lies below the limit is removed, and
    what lies above it is the launch as built, not rescaled."""
    seen = []
    original = general_route._within_supports

    def spy(field0, guide, grid):
        kept = original(field0, guide, grid)
        seen.append((np.array(field0), kept))
        return kept

    monkeypatch.setattr(general_route, "_within_supports", spy)
    with pytest.warns(ChannelSupportWarning, match=r"LP0,3 0\.\d+"):
        simulation = _simulation(raised, channel="LP0,3")
    grid = grin_grid()
    launch = simulation.translate().initial.field0
    absent = grid.active_mask & ~_bands(raised, grid)[2]
    assert np.all(launch[2, 0][absent] == 0.0)
    assert np.any(launch[2, 0] != 0.0)
    ((built, kept),) = seen
    present = ~absent
    assert np.array_equal(kept[2, 0][present], built[2, 0][present])
    assert np.array_equal(kept[:2], built[:2])


def test_a_full_guide_launches_and_draws_noise_bit_for_bit_under_either_cutoff():
    """V1 for the driver: a guide with every channel over the band builds the same
    launch, noise floor and statistics under ``"drop"`` and ``"refuse"``."""
    built = {}
    for cutoff in ("drop", "refuse"):
        simulation = _simulation(
            _guide(3, cutoff=cutoff), channel="LP0,2", noise="input", seed=5
        )
        problem = simulation.translate()
        built[cutoff] = (
            problem.initial.field0,
            problem.initial.noise0,
            simulation.run_request().observation.stats,
        )
    (drop_field, drop_noise, drop_stats) = built["drop"]
    (refuse_field, refuse_noise, refuse_stats) = built["refuse"]
    assert drop_field.tobytes() == refuse_field.tobytes()
    assert drop_noise is not None and refuse_noise is not None
    assert drop_noise.tobytes() == refuse_noise.tobytes()
    assert drop_stats.names == refuse_stats.names
    assert "edge_energy" not in drop_stats.names


def test_noise_given_with_an_input_is_cut_to_each_band(raised):
    """A realisation handed to with_input is cut as the build's own draw is."""
    grid = grin_grid()
    simulation = _simulation(raised, noise="input", seed=3)
    state = np.zeros((3, 1, grid.n_omega), dtype=complex)
    state[0, 0] = grid.active_mask * 1e-3
    replaced = simulation.with_input(
        state, noise=_shot_noise("input", grid, 7, n_modes=3)
    )
    problem = replaced.translate()
    noise0 = problem.initial.noise0
    assert noise0 is not None
    assert np.all(noise0[:, 0][~_channel_mask(problem)] == 0.0)
    assert np.any(noise0[2, 0][_channel_mask(problem)[2]] != 0.0)


def test_noise_given_with_an_input_to_a_full_guide_is_not_cut(raised):
    """With every channel over the whole band nothing is cut: LP0,3 keeps the noise
    below the limit the raised guide would cut it at."""
    grid = grin_grid()
    simulation = _simulation(_guide(3), noise="input", seed=3)
    state = np.zeros((3, 1, grid.n_omega), dtype=complex)
    state[0, 0] = grid.active_mask * 1e-3
    replaced = simulation.with_input(
        state, noise=_shot_noise("input", grid, 7, n_modes=3)
    )
    problem = replaced.translate()
    noise0 = problem.initial.noise0
    assert noise0 is not None
    assert np.all(_channel_mask(problem) == grid.active_mask)
    below = grid.active_mask & ~_bands(raised, grid)[2]
    assert np.all(noise0[2, 0][below] != 0.0)


def test_a_launch_entirely_below_a_limit_is_refused(raised):
    """Nothing of the named channel's launch is inside its band."""
    grid = grin_grid()
    field0 = np.zeros((3, 1, grid.n_omega), dtype=complex)
    field0[2, 0] = grid.active_mask & ~_bands(raised, grid)[2]
    with pytest.raises(DriverError, match=r"share kept: LP0,3 0\)"):
        general_route._within_supports(field0, raised, grid)


def test_a_launch_that_keeps_only_its_far_tail_is_refused(raised):
    """A pulse centred well below the limit keeps a sliver above it: refused, not
    run on what is left."""
    grid = grin_grid()
    with pytest.raises(DriverError, match=r"keeps less than 0\.001"):
        _simulation(
            raised,
            channel="LP0,3",
            fwhm=400e-15,
            wavelength=2 * np.pi * 299792458.0 / (0.7 * float(grid.omega0)),
        )


def test_an_input_with_light_where_a_channel_is_absent_is_refused(raised):
    """Simulation.with_input refuses, rather than masks, what a caller built."""
    simulation = _simulation(raised)
    grid = grin_grid()
    state = np.zeros((3, 1, grid.n_omega), dtype=complex)
    state[2, 0] = grid.active_mask * 1e-3
    with pytest.raises(DriverError, match="below their limits"):
        simulation.with_input(state)
    state[2, 0] *= _bands(raised, grid)[2]
    simulation.with_input(state)


def test_a_problem_whose_launch_holds_light_where_a_channel_is_absent_is_refused(
    raised,
):
    """The translation layer's own check, whatever built the launch."""
    import dataclasses  # noqa: PLC0415

    problem = _simulation(raised).translate()
    field0 = np.array(problem.initial.field0)
    field0[2, 0] = problem.grids.active_mask * 1e-3
    field0.setflags(write=False)
    spoiled = dataclasses.replace(
        problem, initial=dataclasses.replace(problem.initial, field0=field0)
    )
    with pytest.raises(TranslationError, match="below their limits"):
        spoiled.validate()


def _coupled(guide):
    """Return a beam's launch into a guide's port by vector_paraxial."""
    simulation = _simulation(guide)
    port = simulation.input_port()
    grid = grin_grid()
    beam = SpatialPulse(
        GaussianPulse(wavelength=1.03e-6, fwhm=10e-15, energy=1e-12), 12e-6
    )
    plane = FieldPlane.from_pulse(
        beam,
        grid,
        PlaneGeometry(0.0),
        space=RadialGrid(100e-6, 128),
        index=np.asarray(port.reference_index),
    )
    return couple(plane, port, model=VECTOR).launch.samples[:, 0, :], port


def test_a_beam_couples_on_the_channels_present_at_each_bin(raised, record_property):
    """V11: where all are present, the full guide's amplitudes; where two are, the
    amplitudes of the same provider declared with two channels.

    Where all are present the agreement is to interpolation, not rounding: a raised
    channel takes its own cubic from its limit (phase 2), so its fields above the
    limit are the full guide's to the held-out profile budget, and F carries that into
    every channel's amplitude. Measured: 1.8e-7 of the largest amplitude.
    """
    grid = grin_grid()
    bands = _bands(raised, grid)
    partial, port = _coupled(raised)
    full, _ = _coupled(_guide(3))
    pair, _ = _coupled(_guide(2))
    assert port.channel_mask is not None
    assert np.all(partial[~bands] == 0.0)
    everywhere = np.all(bands, axis=0)
    scale = float(np.max(np.abs(full)))
    departure = float(np.max(np.abs(partial[:, everywhere] - full[:, everywhere])))
    record_property("v11_full_departure", departure / scale)
    assert departure <= 1e-6 * scale
    two = grid.active_mask & ~bands[2]
    assert np.any(np.abs(partial[0, two]) > 1e-6 * scale)
    np.testing.assert_allclose(
        partial[:2, two], pair[:, two], rtol=0.0, atol=1e-10 * scale
    )


def _flux(reference, k):
    """Return the port's flux pairing F at one bin from its own fields."""
    e, h, w = reference.electric, reference.magnetic, reference.weights
    cross = np.einsum("qm,qn,q->mn", h[:, 1, :, k].conj(), e[:, 0, :, k], w)
    cross -= np.einsum("qm,qn,q->mn", h[:, 0, :, k].conj(), e[:, 1, :, k], w)
    return (cross + cross.conj().T) / 4


def test_a_beam_couples_where_the_present_channels_are_not_the_first():
    """V20's launch: LP0,2 raised, LP0,3 over the whole band, so below LP0,2's limit
    the channels present are LP0,1 and LP0,3.

    ``B`` is local to each channel, and LP0,1 and LP0,3 take the same cubic as on the
    guide without limits, so the full guide's ``B = F a`` is this block's too: the
    launch there is ``F_block^-1 B_block``, solved here from the port's own fields.
    """
    grid = grin_grid()
    guide = _guide(3, limits={"LP0,2": float(grid.omega0)})
    assert _sampling(guide).supports == (0, _sampling(guide).supports[1], 0)
    bands = _bands(guide, grid)
    launch, port = _coupled(guide)
    full, full_port = _coupled(_guide(3))
    block = grid.active_mask & ~bands[1]
    assert np.any(block)
    assert np.all(launch[1, block] == 0.0)
    present = np.array([True, False, True])
    scale = float(np.max(np.abs(full)))
    for k in np.flatnonzero(block):
        pairing = _flux(full_port.reference, k) @ full[:, k]
        flux = _flux(port.reference, k)[np.ix_(present, present)]
        expected = np.linalg.solve(flux, pairing[present])
        np.testing.assert_allclose(
            launch[present, k], expected, rtol=0.0, atol=1e-10 * scale
        )


def test_a_run_records_each_channel_s_edge_energy_and_warns_above_the_threshold(
    raised,
):
    """V18: the statistic against a direct sum over the band; the warning on each
    side of its threshold."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ChannelSupportWarning)
        simulation = _simulation(raised, channel="LP0,3")
    assert "edge_energy" in simulation.run_request().observation.stats.names
    with pytest.warns(ChannelEdgeWarning, match="channel LP0,3 holds"):
        output = cast("MemoryOutput", simulation.run(progress="none"))
    grid = grin_grid()
    bands = simulation.run_request().observation.stats.edge_bands
    np.testing.assert_array_equal(bands, edge_bands(raised, resolution=grid.d_omega))
    assert np.all(np.isinf(bands[:2])) and bands[2, 0] > 0
    plane = output.planes()[-1]
    field = np.asarray(plane.field)
    weights = np.concatenate(([1.0], np.full(grid.n_omega - 2, 4.0), [1.0]))
    inside = (grid.omega >= bands[2, 0]) & (grid.omega < bands[2, 1])
    direct = grid.dt / grid.n_t * np.sum(np.abs(field[2, 0]) ** 2 * weights * inside)
    recorded = np.asarray(plane.stats["edge_energy"])
    assert recorded[:2].tolist() == [0.0, 0.0]
    assert recorded[2] == pytest.approx(direct, rel=1e-12)
    fraction = recorded[2] / float(np.asarray(plane.stats["physical_energy"]))
    # A threshold the caller sets is the one the run warns at.
    spec = StatsSpec(
        names=("physical_energy",), edge_threshold=min(0.999, 2 * fraction)
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ChannelSupportWarning)
        quiet = _simulation(raised, channel="LP0,3", stats=spec)
    assert quiet.run_request().observation.stats.edge_threshold == spec.edge_threshold
    with warnings.catch_warnings():
        warnings.simplefilter("error", ChannelEdgeWarning)
        quiet.run(progress="none")


def test_each_channel_is_warned_of_once_over_the_planes_of_a_run():
    """Two channels with light at their limits over four planes: two warnings."""
    grid = grin_grid()
    limit = float(grid.omega0)
    guide = _guide(3, limits={"LP0,2": limit, "LP0,3": limit})
    bands = _bands(guide, grid)
    state = np.zeros((3, 1, grid.n_omega), dtype=complex)
    spectrum = np.exp(-(((grid.omega - limit) / (0.05 * limit)) ** 2))
    for channel in (1, 2):
        state[channel, 0] = 1e-3 * spectrum * bands[channel]
    state[0, 0] = 1e-3 * spectrum * grid.active_mask
    simulation = _simulation(guide, n_save=4).with_input(state)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        simulation.run(progress="none")
    edges = [str(one.message) for one in caught if one.category is ChannelEdgeWarning]
    assert len(edges) == 2
    assert sorted(message.split()[1] for message in edges) == ["LP0,2", "LP0,3"]


def test_a_run_with_no_energy_warns_of_no_edge(raised):
    """A plane holding nothing has no fraction at its edges to warn of, and the
    run divides by no zero total to find one."""
    grid = grin_grid()
    simulation = _simulation(raised).with_input(
        np.zeros((3, 1, grid.n_omega), dtype=complex)
    )
    assert "edge_energy" in simulation.run_request().observation.stats.names
    with warnings.catch_warnings():
        warnings.simplefilter("error", ChannelEdgeWarning)
        warnings.simplefilter("error", RuntimeWarning)
        output = cast("MemoryOutput", simulation.run(progress="none"))
    for plane in output.planes():
        assert float(np.asarray(plane.stats["physical_energy"])) == 0.0


def test_the_default_threshold_is_the_guide_s_constant():
    """StatsSpec's default edge_threshold is the measured EDGE_WARNING_FRACTION."""
    assert StatsSpec().edge_threshold == EDGE_WARNING_FRACTION


def test_a_guide_with_the_whole_band_records_no_edge_statistic():
    """V1 for the driver's statistics: nothing is added to a full guide's spec."""
    simulation = _simulation(_guide(3))
    names = simulation.run_request().observation.stats.names
    assert "edge_energy" not in names


def test_a_resume_across_a_change_of_supports_is_refused(raised, tmp_path):
    """V13: the supports are in the guide's identity, so a resume refuses them."""
    path = tmp_path / "run.h5"
    _simulation(raised).run(path, progress="none")
    other = _guide(3, limits={"LP0,3": 0.95 * float(grin_grid().omega0)})
    assert _sampling(other).supports != _sampling(raised).supports
    with pytest.raises((DriverError, OutputError), match=r"configuration|identity"):
        _simulation(other).run(path, progress="none", resume=True)


def test_the_processing_rebuild_is_the_run_s_tables_and_refuses_an_older_identity(
    raised,
):
    """V13: the rebuilt reference equals the run's; a stored identity without the new
    fields is refused by name."""
    simulation = _simulation(raised)
    output = cast("MemoryOutput", simulation.run(progress="none"))
    rebuilt = reference_tables(output, guide=raised)
    run_tables = simulation.translate().transform.modal_tables
    assert run_tables is not None
    assert rebuilt.tables.identity == run_tables.identity
    assert np.array_equal(rebuilt.tables.synthesis, run_tables.synthesis)
    assert np.array_equal(rebuilt.tables.projection, run_tables.projection)
    metadata = output.metadata
    assert metadata is not None and metadata.modal is not None
    modal: dict[str, Any] = dict(metadata.modal)
    guide: dict[str, Any] = dict(modal["guide"])
    guide["sampling"] = {
        key: value
        for key, value in dict(guide["sampling"]).items()
        if key not in ("supports", "cutoff_collar", "limits", "cutoff")
    }
    modal["guide"] = guide
    older = copy.copy(output)
    older._metadata = dataclasses.replace(metadata, modal=modal)
    with pytest.raises(OutputError, match=r"guide identity .*sampling\.cutoff"):
        reference_tables(older, guide=raised)


def test_a_0_4_record_is_refused_by_name_where_its_fields_are_reconstructed(raised):
    """A general modal file written by solprop 0.4 records `has_*` entries for the
    reference it held; the reconstruction refuses it by name, naming 0.4.x."""
    output = cast("MemoryOutput", _simulation(raised).run(progress="none"))
    metadata = output.metadata
    assert metadata is not None and metadata.modal is not None
    modal: dict[str, Any] = dict(metadata.modal)
    stored = dict(modal["tables"])
    del stored["reference"]
    modal["tables"] = stored | {
        "has_synthesis": True,
        "has_projection": True,
        "has_reciprocal": True,
        "has_coordinate_dual": True,
    }
    older = copy.copy(output)
    older._metadata = dataclasses.replace(metadata, modal=modal)
    with pytest.raises(OutputError, match=r"solprop 0\.4 or earlier.*0\.4\.x"):
        reference_tables(older, guide=raised)


def test_amplitudes_are_recovered_where_a_channel_is_absent(raised):
    """The coordinate dual of a partial guide: a channel absent at a bin has zero
    fields there, so its flux Gram row and column are zero and the dual inverts the
    present block alone, giving the absent channel zero. Amplitude recovery and a
    declared-field launch both read it."""
    output = cast("MemoryOutput", _simulation(raised).run(progress="none"))
    rebuilt = reference_tables(output, guide=raised)
    reference = rebuilt.fields
    assert reference is not None
    bands = _bands(raised, grin_grid())
    assert np.array_equal(reference.present, bands & reference.inside)
    absent = reference.inside & ~reference.present[2]
    assert np.any(absent)
    rng = np.random.default_rng(55)
    shape = reference.present.shape
    amplitudes = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) * (
        reference.present
    )
    electric = np.einsum("qcmw,mw->qcw", reference.electric, amplitudes)
    magnetic = np.einsum("qcmw,mw->qcw", reference.magnetic, amplitudes)
    recovered = channel_amplitudes(electric, magnetic, rebuilt)
    np.testing.assert_allclose(recovered, amplitudes, rtol=0.0, atol=1e-9)
    assert np.all(recovered[2, absent] == 0.0)
    launch = project_transverse_field(reference, electric)
    assert np.all(np.isfinite(launch.amplitudes))
    assert np.all(launch.amplitudes[2, absent] == 0.0)
