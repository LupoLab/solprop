# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Reading a crystal file: the stored map, its rebuild and the laboratory field (SEP 8).

SEP 8 section 5.6 and validation rows V-G1, V-G2 and V-G5. Each kind's shared problem
(``backends/crystal_cases.py``) is run to its plane into an HDF5 file; the readers of
:mod:`solprop.processing.crystal` must return the run's own map and fields, rebuild
the map bit for bit from the record, keep it under any sign the eigensolver returns,
and read the stored optics convention so that a beam displaced in x appears at +x and
a delayed branch at +t, as a reconstruction from the file with h5py and NumPy alone
finds them.
"""

import dataclasses
import json
import math
import shutil

import h5py
import numpy as np
import pytest

from backends.crystal_cases import (
    FRAME,
    GRID,
    LENGTH,
    MEDIUM,
    ORIENTATION,
    crystal_case,
    crystal_space,
    make_crystal_problem,
)
from backends.crystal_runs import crystal_case as assembled_case
from bounds import fft_bound
from driver.test_crystal_records import (
    ODD_CARRIER,
    envelope_case,
    envelope_metadata,
    envelope_record,
)
from runtime_types import unchecked
from solprop.backends.numpy_ref import NumpyRefBackend
from solprop.backends.session import Start
from solprop.constants import EPS0, C
from solprop.crystal import GAUGE_RULE, CrystalFrame, ForwardBranches
from solprop.driver.crystal_record import crystal_record
from solprop.driver.metadata import metadata_for
from solprop.driver.run import run_problem
from solprop.exceptions import OutputError, SignAmbiguityError, TranslationError
from solprop.grid import FreeGrid, PlaneWaveGrid
from solprop.output import MemoryOutput
from solprop.output.hdf5 import HDF5Output, open_file
from solprop.output.records import SavedPlane
from solprop.processing._examples import example_crystal_output, example_output
from solprop.processing.axes import grid_of
from solprop.processing.crystal import (
    branch_amplitudes,
    crystal_field_map,
    crystal_statistic,
    laboratory_field,
    rebuilt_field_map,
    requested_frame_wavelength,
)
from solprop.processing.fields import nearest_plane
from solprop.stats import StatsSpec
from solprop.translate import crystal
from solprop.translate.problem import validate_run
from solprop.translate.routes import CrystalKind, crystal_tables_of
from solprop.translate.run_request import describe_run

KINDS: tuple[CrystalKind, ...] = ("plane_wave", "line", "cartesian")

EPSILON = np.finfo(np.float64).eps
"""The float64 rounding unit."""


def _write(path, problem, request, *, space) -> np.ndarray:
    """Run a crystal problem to its planes into an HDF5 file at `path`.

    Returns the run's final state, the backend's committed one, a copy.
    """
    tables = crystal_tables_of(problem.route)
    assert tables is not None
    record = crystal_record(
        problem,
        tables,
        medium=MEDIUM,
        orientation=ORIENTATION,
        space=space,
        feedback_omega=None,
        mask_warning=None,
    )
    backend = NumpyRefBackend(problem, request, grid=GRID)
    try:
        with HDF5Output(path) as handler:
            run_problem(
                problem,
                backend,
                handler,
                start=Start.entrance(problem),
                metadata=metadata_for(problem, request, GRID, crystal=record),
                mask_warning=None,
            )
        return np.array(backend.workspace.committed())
    finally:
        backend.close()


@pytest.fixture(scope="module")
def shared_runs(tmp_path_factory):
    """Each kind's shared problem run into a file, with the run's final state."""
    runs = {}
    for kind in KINDS:
        problem, request = make_crystal_problem(kind)
        path = tmp_path_factory.mktemp(kind) / "crystal.h5"
        state = _write(path, problem, request, space=crystal_case(kind).space)
        runs[kind] = (path, state)
    return runs


def _tables(kind: CrystalKind):
    """The tables of a kind's shared problem."""
    problem, _ = make_crystal_problem(kind)
    tables = crystal_tables_of(problem.route)
    assert tables is not None
    return tables


# ------------------------------------------------------------ the map and its rebuild


@pytest.mark.parametrize("kind", KINDS)
def test_v_g5_rebuilt_field_map_equals_the_stored_map(kind, shared_runs):
    # V-G5 and the output half of V-G1 (SEP 8 section 5.6): the stored map is the
    # run's, and the rebuild from the record runs the run's own function on the same
    # inputs, so it is exact on the machine and NumPy/LAPACK build that wrote the
    # file. On another, each sample may differ by the branch solver's eigen-rounding
    # bound, _EIGEN_ROUNDING times _conditioning(permittivity, k_x, k_y) times its
    # largest entry (tests/crystal): the gauge fixes the signs, not the last bits.
    path, _ = shared_runs[kind]
    output = open_file(path)
    stored = crystal_field_map(output)
    assert np.array_equal(stored, _tables(kind).field_map)
    assert np.any(stored != 0.0)
    assert np.array_equal(rebuilt_field_map(output), stored)


@pytest.mark.parametrize("kind", KINDS)
def test_v_g5_laboratory_field_matches_the_run_conversion(kind, shared_runs):
    # SEP 8 section 5.6: E = F_E a at the last plane, from the run's tables and final
    # state, written out as the sum over the two branches; in the optics convention
    # it is (-1)^k times its conjugate. Products and one addition: exact.
    path, state = shared_runs[kind]
    output = open_file(path)
    field_map = _tables(kind).field_map
    expected = (
        field_map[:, :, 0, :] * state[:, np.newaxis, 0, :]
        + field_map[:, :, 1, :] * state[:, np.newaxis, 1, :]
    )
    kernel = laboratory_field(output, LENGTH, optics=False)
    assert np.array_equal(kernel, expected)
    sign = (-1.0) ** np.arange(GRID.n_omega)
    assert np.array_equal(laboratory_field(output, LENGTH), sign * np.conj(expected))
    # The branch amplitudes are the stored state, and its optics form.
    assert np.array_equal(branch_amplitudes(output, LENGTH, convention="kernel"), state)
    assert np.array_equal(branch_amplitudes(output, LENGTH), sign * np.conj(state))


def _edited(source, target, **entries) -> None:
    """Copy a crystal file and set entries of its record, in the text and the group."""
    shutil.copyfile(source, target)
    with h5py.File(target, "r+") as file:
        stored = file["meta/json"]
        assert isinstance(stored, h5py.Dataset)
        record = json.loads(str(stored.asstr()[()]))
        for key, value in entries.items():
            assert key in record["crystal"]
            # The record's text writes an array with its dtype and shape.
            text = (
                {
                    "__ndarray__": value.tolist(),
                    "dtype": str(value.dtype),
                    "shape": list(value.shape),
                }
                if isinstance(value, np.ndarray)
                else value
            )
            record["crystal"][key] = text
            del file[f"crystal/{key}"]
            file[f"crystal/{key}"] = value
        del file["meta/json"]
        file.create_dataset(
            "meta/json", data=json.dumps(record), dtype=h5py.string_dtype()
        )


def test_v_g5_another_gauge_rule_refuses_the_rebuild_only(shared_runs, tmp_path):
    # SEP 8 section 5.6 and V-G5: the rebuild applies this code's rule alone, and
    # names both rules when the file's differs; the stored map is what the run used,
    # and is read whatever rule made it.
    source, _ = shared_runs["line"]
    path = tmp_path / "other-rule.h5"
    _edited(source, path, gauge_rule="sep8-other-1")
    output = open_file(path)
    with pytest.raises(OutputError) as refused:
        rebuilt_field_map(output)
    assert "sep8-other-1" in str(refused.value)
    assert GAUGE_RULE in str(refused.value)
    original = open_file(source)
    assert np.array_equal(crystal_field_map(output), crystal_field_map(original))
    assert np.array_equal(
        laboratory_field(output, LENGTH), laboratory_field(original, LENGTH)
    )


def test_rebuilt_field_map_takes_the_anchor_the_record_names(shared_runs, tmp_path):
    # SEP 8 section 6.3 part 3: the anchor is the record's bin, not one placed again
    # from the frame; a record naming an inactive bin is refused by name.
    source, _ = shared_runs["line"]
    path = tmp_path / "inactive-anchor.h5"
    _edited(source, path, anchor_bin=0)
    assert not GRID.active_mask[0]
    with pytest.raises(OutputError, match="anchor_bin 0 is not an active bin"):
        rebuilt_field_map(open_file(path))


@pytest.mark.parametrize(
    ("entry", "value", "match"),
    [
        ("omega_active", "nudged", "active bins or their frequencies"),
        ("q", "nudged", "column wavevectors q"),
    ],
)
def test_rebuilt_field_map_refuses_a_record_off_its_own_grids(
    shared_runs, tmp_path, entry, value, match
):
    # SEP 8 section 5.6: the rebuild runs on the samples the record names, rebuilt
    # from the file's grid records; a record whose samples are not theirs is refused.
    source, _ = shared_runs["line"]
    stored = open_file(source).metadata
    assert stored is not None and stored.crystal is not None
    assert value == "nudged"
    nudged = np.asarray(stored.crystal[entry]) * (1.0 + 4.0 * EPSILON)
    path = tmp_path / "nudged.h5"
    _edited(source, path, **{entry: nudged})
    with pytest.raises(OutputError, match=match):
        rebuilt_field_map(open_file(path))


def _flipping(signs_of):
    """Return wrappers of the branch solvers that reverse the signs `signs_of` gives.

    `signs_of(shape)` returns +1 or -1 per sample and branch, shape ``shape + (2,)``;
    each branch's electric and magnetic fields are multiplied by it before the gauge,
    as an eigensolver may return either sign.
    """
    masked, forward = crystal.masked_branches, crystal.forward_branches
    calls = []

    def reversed_(branches: ForwardBranches) -> ForwardBranches:
        signs = signs_of(np.shape(branches.k_z)[:-1])
        calls.append(signs)
        return dataclasses.replace(
            branches,
            electric=np.asarray(branches.electric) * signs[..., np.newaxis, :],
            magnetic=np.asarray(branches.magnetic) * signs[..., np.newaxis, :],
        )

    def masked_reversed(*args, **kwargs):
        result = masked(*args, **kwargs)
        return dataclasses.replace(result, branches=reversed_(result.branches))

    def forward_reversed(*args, **kwargs):
        return reversed_(forward(*args, **kwargs))

    return masked_reversed, forward_reversed, calls


@pytest.mark.parametrize("kind", KINDS)
def test_v_g1_resigned_tables_give_the_same_laboratory_output(
    kind, shared_runs, monkeypatch
):
    # V-G1: the gauge rule is symmetric under the eigensolver's sign of each sample
    # and branch, so a rebuild whose solver returns random signs (seeded) gives the
    # stored map bit for bit, and the laboratory field is unchanged. No absorber.
    path, _ = shared_runs[kind]
    output = open_file(path)
    random = np.random.default_rng(20261212)
    masked, _, calls = _flipping(
        lambda shape: random.choice(np.array([-1.0, 1.0]), size=(*shape, 2))
    )
    monkeypatch.setattr(crystal, "masked_branches", masked)
    rebuilt = rebuilt_field_map(output)
    flipped = np.concatenate([signs.ravel() for signs in calls])
    assert np.any(flipped < 0.0) and np.any(flipped > 0.0)
    stored = crystal_field_map(output)
    assert np.array_equal(rebuilt, stored)
    amplitudes = branch_amplitudes(output, LENGTH)
    assert np.array_equal(
        np.einsum("cujk,cjk->cuk", rebuilt, amplitudes),
        laboratory_field(output, LENGTH),
    )


# ------------------------------------------------------------------ a launch to locate

X_OFFSET = 112.5e-6
"""The launch's displacement along +x, m: three node spacings of the 600 um window."""

Y_OFFSET = -75e-6
"""The launch's displacement along y on the Cartesian grid, m: one node spacing down.

The line is uniform in y and the plane wave has no nodes: neither is displaced in y.
"""

DELAY = 25e-15
"""The fast branch's delay after the slow one, s."""

PHASES = (0.7, -1.1)
"""Each branch's optics-convention carrier phase at its peak, rad."""

PEAK = 1e7
"""Each branch's equal-flux peak amplitude, V/m."""

FWHM = 12e-15
"""The pulses' intensity FWHM, s."""

WAIST = 75e-6
"""The launch's 1/e field radius, m."""

CARRIER = 2.0 * math.pi * C / 1030e-9
"""The pulses' carrier, rad/s."""


def _located_launch(admitted, box, grid, space):
    """Two branches' pulses, displaced by X_OFFSET (and Y_OFFSET), the fast one delayed.

    The real equal-flux field of branch ``j`` is ``PEAK g(t - tau_j) cos(omega_0
    (t - tau_j) - phase_j)`` times ``exp(-((x - X_OFFSET)^2 + (y - y_0)^2) /
    WAIST^2)`` at the nodes, ``y_0`` Y_OFFSET on the Cartesian grid and 0 on the
    line, ``tau = (0, DELAY)``, ``t`` from the window centre, so that its optics
    analytic signal at ``t = tau_j`` at the beam's centre is ``PEAK exp(1j
    phase_j)``. In the kernel's convention: raw forward transforms, the temporal one
    of the fine grid cropped and divided by its pad scale, the transverse ``fft2``
    over (y, x) of the nodes from the first. Zero off the mask and outside the box.
    """
    t = np.asarray(grid.t_fine)
    if isinstance(space, PlaneWaveGrid):
        transverse = np.ones(1, dtype=complex)
    else:
        x, y = np.asarray(space.x), np.asarray(space.y)
        y_0 = Y_OFFSET if y.size > 1 else 0.0
        nodes = np.exp(-np.add.outer((y - y_0) ** 2, (x - X_OFFSET) ** 2) / WAIST**2)
        transverse = np.fft.fft2(nodes).ravel()
    launch = np.zeros((transverse.size, 2, grid.n_omega), dtype=complex)
    for branch, (delay, phase) in enumerate(zip((0.0, DELAY), PHASES, strict=True)):
        late = t - delay
        envelope = np.exp(-2.0 * math.log(2.0) * late**2 / FWHM**2)
        field = PEAK * envelope * np.cos(CARRIER * late - phase)
        spectral = np.fft.rfft(field)[grid.crop_index] / grid.pad_scale
        launch[:, branch] = transverse[:, np.newaxis] * spectral[np.newaxis, :]
    return np.where((admitted & box[:, np.newaxis])[:, np.newaxis, :], launch, 0.0)


@pytest.fixture(scope="module")
def located_runs(tmp_path_factory):
    """Each kind with the located launch, run over two steps into a file."""
    paths = {}
    for kind in KINDS:
        space = crystal_space(kind)
        case = assembled_case(
            space,
            MEDIUM,
            ORIENTATION,
            _located_launch,
            frame=FRAME,
            length=LENGTH,
            steps=2,
            grid=GRID,
        )
        problem, request = case.translation
        path = tmp_path_factory.mktemp(f"located-{kind}") / "crystal.h5"
        _write(path, problem, request, space=space)
        paths[kind] = path
    return paths


def _read(file: h5py.File, name: str) -> np.ndarray:
    """The whole of dataset `name` of an open file, as an array."""
    dataset = file[name]
    assert isinstance(dataset, h5py.Dataset)
    return np.asarray(dataset[()])


def _from_file(path, plane: int) -> tuple[np.ndarray, ...]:
    """E(x, y, t) by the file's recipe with h5py and NumPy alone, and its axes.

    Returns the field, V/m, shape (n_y, n_x, 3, n_t), and the node axes x and y, m,
    and the times t, s, from the window centre. Steps (1)-(4) of the recipe: the
    kernel's spectrum, the map, the transverse sum, the inverse real transform.
    """
    with h5py.File(path, "r") as file:

        def read(name: str) -> np.ndarray:
            return _read(file, name)

        stored = read("field")[plane]
        field_map, q = read("crystal/field_map"), read("crystal/q")
        n_t, dt = (
            int(read("crystal/synthesis/n_t")),
            float(read("crystal/synthesis/dt")),
        )
        t_first = float(read("crystal/synthesis/t_first"))
        t_origin = float(read("crystal/synthesis/t_origin"))
        x, y = read("crystal/synthesis/x"), read("crystal/synthesis/y")
    kernel = (-1.0) ** np.arange(stored.shape[-1]) * np.conj(stored)
    columns = np.einsum("cujk,cjk->cuk", field_map, kernel)
    nodes_x, nodes_y = np.meshgrid(x - x[0], y - y[0])
    phases = np.exp(-1j * np.einsum("yxa,ca->yxc", np.stack((nodes_x, nodes_y), -1), q))
    nodes = np.einsum("yxc,cuk->yxuk", phases, columns) / len(q)
    times = t_first - t_origin + dt * np.arange(n_t)
    return np.fft.irfft(nodes, n_t, axis=-1), x, y, times


def _optics_synthesis(spectra: np.ndarray, space, times: np.ndarray) -> np.ndarray:
    """The optics form of the recipe on column spectra: the analytic signal E(x, y, t).

    ``spectra`` has shape (n_columns, n_u, n_omega) in the optics convention;
    returns the analytic signal ``(2 / n_t) sum_k E[k](r) exp(-1j omega_k t)`` over
    the bins above zero and below Nyquist, shape (n_y, n_x, n_u, n_t), whose real
    part is the field where the zero and Nyquist bins hold nothing.
    """
    if isinstance(space, PlaneWaveGrid):
        nodes = spectra[np.newaxis]
    else:
        x, y = np.asarray(space.x), np.asarray(space.y)
        q = np.column_stack(crystal.crystal_columns(space))
        nodes_x, nodes_y = np.meshgrid(x - x[0], y - y[0])
        offsets = np.stack((nodes_x, nodes_y), -1)
        phases = np.exp(1j * np.einsum("yxa,ca->yxc", offsets, q)) / len(q)
        nodes = np.einsum("yxc,cuk->yxuk", phases, spectra)
    nodes = nodes.reshape((-1, *nodes.shape[-3:])) if nodes.ndim == 3 else nodes
    inner = np.arange(1, GRID.n_omega - 1)
    factor = np.exp(-1j * np.outer(GRID.omega[inner], times)) * (2.0 / GRID.n_t)
    return np.einsum("...k,kt->...t", nodes[..., inner], factor)


@pytest.mark.parametrize("kind", KINDS)
def test_laboratory_field_is_the_file_s_and_places_the_beam_and_the_delay(
    kind, located_runs
):
    # SEP 8 section 5.6: the reader's laboratory field is F_E A on the stored optics
    # plane, as h5py and NumPy alone form it from the file; synthesised by the
    # recipe's optics form, the beam launched at +X_OFFSET is there, the fast branch
    # (laboratory x, the extraordinary wave) arrives DELAY after the slow one
    # (laboratory y, the ordinary wave), and each branch's carrier phase is the
    # launch's. A conjugation or a reversed q would put them at -x, -t, -phase.
    path = located_runs[kind]
    output = open_file(path)
    space = crystal_space(kind)
    formed, x, y, times = _from_file(path, 0)
    with h5py.File(path, "r") as file:
        stored = _read(file, "field")[0]
        field_map = _read(file, "crystal/field_map")
    optics = laboratory_field(output, 0.0)
    # Two products and one addition per entry, as the reader forms them: exact.
    assert np.array_equal(optics, np.einsum("cujk,cjk->cuk", field_map, stored))
    signal = _optics_synthesis(optics, space, times)
    # The direct sum over bins whose phases omega_k t reach pi n_t / 2 against the
    # file's inverse FFT: rounding of 4 eps per unit phase (measured 48 eps of the
    # peak, against 1608).
    peak = np.max(np.abs(formed))
    assert peak > 0.0
    bound = 4.0 * (math.pi * GRID.n_t / 2) * EPSILON * peak
    assert np.max(np.abs(np.real(signal) - formed)) <= bound
    fluence = np.sum(np.abs(signal) ** 2, axis=(-2, -1))
    row, column = np.unravel_index(np.argmax(fluence), fluence.shape)
    if not isinstance(space, PlaneWaveGrid):
        assert isinstance(space, FreeGrid)
        assert x[column] == pytest.approx(X_OFFSET, abs=1e-12)
        y_0 = Y_OFFSET if y.size > 1 else 0.0
        assert y[row] == pytest.approx(y_0, abs=1e-12)
        mirror = int(np.argmin(np.abs(x + X_OFFSET)))
        # exp(-2 (2 X_OFFSET)^2 / WAIST^2) = 1.5e-8 of the peak fluence for a beam
        # held exactly; the product box's clipping leaves 4.3e-5 (measured).
        assert fluence[row, mirror] < 1e-3 * fluence[row, column]
        if y.size > 1:
            # Mirrored in y: exp(-2 (2 Y_OFFSET)^2 / WAIST^2) = 3.4e-4 for a beam held
            # exactly; 5.2e-4 measured, the product box clipping it as in x.
            flipped = int(np.argmin(np.abs(y + Y_OFFSET)))
            assert fluence[flipped, column] < 1e-3 * fluence[row, column]
    centre = signal[row, column]
    # The arrival of each laboratory component: the intensity-weighted mean time.
    weights = np.abs(centre) ** 2
    arrival = np.sum(weights * times, axis=-1) / np.sum(weights, axis=-1)
    # A Gaussian of 12 fs sampled every 0.55 fs: the mean is its centre to 1.1e-12 of
    # the delay at most (measured), the spectrum's tail beyond the band. Held at
    # 1e-10 of the delay, 90 times that and ten orders inside what a reversed or
    # conjugated delay would move it by (the whole delay).
    assert arrival[1] == pytest.approx(0.0, abs=1e-10 * DELAY)
    assert arrival[0] == pytest.approx(DELAY, abs=1e-10 * DELAY)
    # Each branch's own amplitude at its peak carries its launch phase; its laboratory
    # component carries it too, signed by the map's real field there.
    # Evaluated at each branch's peak time exactly: a sample 0.02 fs away turns the
    # carrier by omega_0 times that, 0.04 rad.
    peaks = np.array([0.0, DELAY])
    amplitudes = _optics_synthesis(branch_amplitudes(output, 0.0), space, peaks)
    fields = _optics_synthesis(optics, space, peaks)[row, column]
    carrier = int(np.argmin(np.abs(GRID.omega - CARRIER)))
    for branch, component in ((0, 1), (1, 0)):
        value = amplitudes[row, column, branch, branch]
        # Measured 1.8e-12 rad at most: the pulse's spectrum beyond the band. Held at
        # 1e-10 rad, 56 times that, against 1.4 and 2.2 rad for a conjugated phase.
        assert np.angle(value) == pytest.approx(PHASES[branch], abs=1e-10)
        sign = np.sign(field_map[0, component, branch, carrier])
        assert np.angle(fields[component, branch] * sign) == pytest.approx(
            PHASES[branch], abs=1e-10
        )


# ----------------------------------------------------------- the anchor and the frame

_NEAREST = float(GRID.omega[np.argmin(np.abs(GRID.omega - CARRIER))])
BETWEEN = 2.0 * math.pi * C / (_NEAREST + 0.37 * GRID.d_omega)
"""A branch frame's wavelength between two grid bins, 0.37 of a bin above 1030 nm's."""


@pytest.fixture(scope="module")
def framed_runs(tmp_path_factory):
    """The located launch on the line, under a branch frame between bins and a direct
    one."""
    frames = {
        "branch": CrystalFrame.branch("ordinary", wavelength=BETWEEN),
        "direct": CrystalFrame.direct(1.6 / C),
    }
    paths = {}
    space = crystal_space("line")
    for name, frame in frames.items():
        case = assembled_case(
            space,
            MEDIUM,
            ORIENTATION,
            _located_launch,
            frame=frame,
            length=LENGTH,
            steps=2,
            grid=GRID,
        )
        problem, request = case.translation
        path = tmp_path_factory.mktemp(f"frame-{name}") / "crystal.h5"
        _write(path, problem, request, space=space)
        paths[name] = path
    return paths


@pytest.mark.parametrize("frame", ["branch", "direct"])
def test_v_g2_anchor_sign_reversal_on_read_both_frames(frame, framed_runs, monkeypatch):
    # V-G2: every sign the eigensolver returns reversed, the anchor's included, in the
    # rebuild of a file under a branch frame placed between bins and under a direct
    # frame. The rebuilt map is the stored one bit for bit, so every laboratory field
    # formed from it, and every branch's phase against another, is the stored map's.
    output = open_file(framed_runs[frame])
    metadata = output.metadata
    assert metadata is not None and metadata.crystal is not None
    anchor = int(np.asarray(metadata.crystal["anchor_bin"]))
    assert GRID.active_mask[anchor]
    masked, forward, calls = _flipping(lambda shape: -np.ones((*shape, 2)))
    monkeypatch.setattr(crystal, "masked_branches", masked)
    monkeypatch.setattr(crystal, "forward_branches", forward)
    rebuilt = rebuilt_field_map(output)
    assert len(calls) >= 2  # the anchor and at least one tile
    stored = crystal_field_map(output)
    assert np.array_equal(rebuilt, stored)


# --------------------------------------------------------------- the readers' refusals


@pytest.mark.parametrize(
    ("name", "reader"),
    [
        ("crystal_field_map", crystal_field_map),
        ("rebuilt_field_map", rebuilt_field_map),
        ("laboratory_field", lambda output: laboratory_field(output, 0.0)),
        ("branch_amplitudes", lambda output: branch_amplitudes(output, 0.0)),
        ("crystal_statistic", lambda output: crystal_statistic(output, "energy")),
    ],
)
def test_crystal_readers_refuse_a_run_that_is_not_a_crystal_one(name, reader):
    # SEP 8 section 5.6: the crystal readers read a crystal record; a modal run holds
    # none, and a handler opened without a record has nothing to read.
    with pytest.raises(OutputError) as refused:
        reader(example_output())
    assert "'mode_averaged' run, which holds no crystal record" in str(refused.value)
    assert str(refused.value).startswith(f"{name} reads a crystal file")
    with pytest.raises(OutputError, match="carries no metadata"):
        reader(MemoryOutput())


def test_branch_amplitudes_refuses_an_unknown_convention(shared_runs):
    # A caller without a type checker meets the refusal the annotation states.
    output = open_file(shared_runs["plane_wave"][0])
    with pytest.raises(OutputError, match="convention must be 'optics' or 'kernel'"):
        unchecked(branch_amplitudes)(output, 0.0, convention="fft")


def test_rebuilt_field_map_refuses_a_transverse_grid_that_is_not_free(
    shared_runs, tmp_path
):
    # SEP 8 section 6.4: a crystal's transverse grid is the plane wave, a line or a
    # Cartesian grid; a record naming another is refused.
    source, _ = shared_runs["line"]
    path = tmp_path / "radial.h5"
    shutil.copyfile(source, path)
    with h5py.File(path, "r+") as file:
        stored = file["meta/json"]
        assert isinstance(stored, h5py.Dataset)
        record = json.loads(str(stored.asstr()[()]))
        record["crystal"]["space"] = {
            "__class__": "solprop.grid.RadialGrid",
            "radius": 1e-3,
            "n_r": 8,
        }
        del file["meta/json"]
        file.create_dataset(
            "meta/json", data=json.dumps(record), dtype=h5py.string_dtype()
        )
    with pytest.raises(OutputError, match="must be a FreeGrid, got RadialGrid"):
        rebuilt_field_map(open_file(path))


# ------------------------------------------------------- the builder the rebuild runs


def _laboratory() -> np.ndarray:
    """The laboratory permittivity of the shared problems at their active bins."""
    return MEDIUM.permittivity_lab(GRID.omega[GRID.active_mask], ORIENTATION)


def test_branch_tiles_from_permittivity_refuses_samples_it_cannot_place():
    # SEP 8 sections 6.3 and 6.4: one tensor per active bin, and an active anchor.
    space, tables = crystal_space("line"), _tables("line")
    lab = _laboratory()
    with pytest.raises(TranslationError, match=r"shape \(83, 3, 3\), got \(82, 3, 3\)"):
        crystal.branch_tiles_from_permittivity(
            lab[1:],
            GRID,
            space,
            anchor_bin=tables.anchor_bin,
            thresholds=crystal_case("line").thresholds,
        )
    with pytest.raises(TranslationError, match="anchor_bin 0 is not an active bin"):
        crystal.branch_tiles_from_permittivity(
            lab, GRID, space, anchor_bin=0, thresholds=crystal_case("line").thresholds
        )


def test_branch_tiles_from_permittivity_names_n_hi_from_the_laboratory_tensor(
    monkeypatch,
):
    # SEP 8 section 6.3 part 4: a sign-ambiguity refusal states the largest index at
    # its sample, the root of the laboratory tensor's largest eigenvalue there, which
    # a run and a rebuild from the recorded permittivity both hold (here 1.66, printed
    # to four figures).
    def refuse(*args, **kwargs):
        raise SignAmbiguityError("test", sample=(2, 5), branch=1, cosine=-0.004)

    lab = _laboratory()
    arguments = {
        "anchor_bin": _tables("line").anchor_bin,
        "thresholds": crystal_case("line").thresholds,
    }
    monkeypatch.setattr(crystal, "apply_gauge", refuse)
    with pytest.raises(SignAmbiguityError) as alone:
        crystal.branch_tiles_from_permittivity(
            lab, GRID, crystal_space("line"), **arguments
        )
    assert "(n_hi = 1.66)" in str(alone.value)
    eigen = math.sqrt(float(np.max(np.linalg.eigvalsh(lab[5]))))
    assert abs(eigen - 1.66) <= 8 * EPSILON * 1.66


# ------------------------------------------------------------ the record and its group


def _group_value(item: object) -> object:
    """A /crystal dataset's value, as the record's text holds the entry."""
    assert isinstance(item, h5py.Dataset)
    if item.shape is None:
        return None
    if h5py.check_string_dtype(item.dtype) is not None:
        text = item.asstr()[()]
        return text.tolist() if isinstance(text, np.ndarray) else str(text)
    return np.asarray(item[()])


def _assert_mirrored(record: object, item: object, path: str) -> None:
    """Assert the /crystal group holds `record` entry for entry, bit for bit."""
    if isinstance(item, h5py.Group):
        assert isinstance(record, dict), path
        assert set(item) == set(record), path
        for key, value in record.items():
            _assert_mirrored(value, item[key], f"{path}/{key}")
        return
    stored = _group_value(item)
    if isinstance(record, dict):
        # The transverse grid's record is its JSON text.
        assert isinstance(stored, str), path
        assert json.loads(stored) == record, path
    elif isinstance(record, np.ndarray):
        assert isinstance(stored, np.ndarray), path
        assert stored.dtype == record.dtype and stored.shape == record.shape, path
        assert stored.tobytes() == record.tobytes(), path
    elif isinstance(record, str | list) or record is None:
        assert stored == record, path
    else:
        assert isinstance(stored, np.ndarray) and stored.shape == (), path
        assert stored.item() == record, path
        assert isinstance(stored.item(), type(record)), path


@pytest.mark.parametrize("kind", KINDS)
def test_the_crystal_group_mirrors_the_record_solprop_reads(kind, shared_runs):
    # SEP 8 section 5.6: solprop reads the record from meta/json; the /crystal group,
    # what h5py alone reads, must hold the same entries, bit for bit, on every kind.
    path, _ = shared_runs[kind]
    record = open_file(path).metadata
    assert record is not None and record.crystal is not None
    with h5py.File(path, "r") as file:
        _assert_mirrored(dict(record.crystal), file["crystal"], "crystal")


def _edited_group(source, target, **entries) -> None:
    """Copy a crystal file and set entries of its /crystal group alone."""
    shutil.copyfile(source, target)
    with h5py.File(target, "r+") as file:
        for key, value in entries.items():
            assert f"crystal/{key}" in file
            del file[f"crystal/{key}"]
            file[f"crystal/{key}"] = value


@pytest.mark.parametrize(
    ("entry", "value"), [("gauge_rule", "sep8-other-1"), ("anchor_bin", 0)]
)
def test_rebuilt_field_map_refuses_a_group_that_is_not_the_record(
    shared_runs, tmp_path, entry, value
):
    # The rebuild reads the gauge rule and the anchor from meta/json; a /crystal group
    # that says otherwise is refused by the entry's name, both values shown.
    source, _ = shared_runs["line"]
    path = tmp_path / "group.h5"
    _edited_group(source, path, **{entry: value})
    with pytest.raises(OutputError) as refused:
        rebuilt_field_map(open_file(path))
    message = str(refused.value)
    assert f"meta/json, whose {entry} is" in message
    assert f"mirrors it as {value!r}" in message
    # The stored map is still read: neither entry enters it.
    assert np.array_equal(
        crystal_field_map(open_file(path)), crystal_field_map(open_file(source))
    )


def test_a_file_without_its_crystal_group_is_read_from_its_record(
    shared_runs, tmp_path
):
    # The record solprop reads is meta/json: a file whose /crystal group is gone has
    # nothing to compare, and the rebuild and the plane wave's map read as before.
    for kind in ("plane_wave", "line"):
        source, _ = shared_runs[kind]
        path = tmp_path / f"{kind}.h5"
        shutil.copyfile(source, path)
        with h5py.File(path, "r+") as file:
            del file["crystal"]
        output = open_file(path)
        stored = crystal_field_map(output)
        assert np.array_equal(stored, crystal_field_map(open_file(source)))
        assert np.array_equal(rebuilt_field_map(output), stored)


def test_the_plane_wave_s_two_copies_of_the_map_must_agree(shared_runs, tmp_path):
    # The plane wave's map is held in the record's text and in /crystal/field_map; the
    # readers of the map refuse a file on which the two differ, by a sign or by one
    # bit of one sample.
    source, _ = shared_runs["plane_wave"]
    stored = crystal_field_map(open_file(source))
    flat = stored.ravel()
    sample = int(np.flatnonzero(flat)[0])
    for label, change in (("sign", -1.0), ("bit", 1.0 + EPSILON)):
        altered = flat.copy()
        altered[sample] *= change
        assert altered[sample] != flat[sample]
        path = tmp_path / f"{label}.h5"
        _edited_group(source, path, field_map=altered.reshape(stored.shape))
        output = open_file(path)
        for name, read in (
            ("crystal_field_map", crystal_field_map),
            ("laboratory_field", lambda output: laboratory_field(output, 0.0)),
        ):
            with pytest.raises(OutputError, match=f"^{name}: the plane wave's field"):
                read(output)
    # A line's map is held once, linked: nothing to compare, nothing refused.
    with h5py.File(shared_runs["line"][0], "r") as file:
        linked = file["crystal/field_map"]
        arrays = file["meta/arrays"]
        assert isinstance(linked, h5py.Dataset) and isinstance(arrays, h5py.Group)
        assert any(arrays[name].id == linked.id for name in arrays)


# ------------------------------------------------------------------ malformed records


@pytest.mark.parametrize(
    ("entry", "value", "match"),
    [
        ("space", "line", "entry 'space' must be the transverse grid's record"),
        ("thresholds", "loose", "entry 'thresholds' must be a mapping"),
        ("thresholds", {"extra": 1.0}, r"unknown \['extra'\], missing \[\]"),
        ("thresholds", {}, r"unknown \[\], missing \['angular_margin'"),
        ("principal_permittivity", "nan", "'principal_permittivity' holds a non-fin"),
        ("rotation", "inf", "'rotation' holds a non-finite value"),
    ],
)
def test_rebuilt_field_map_refuses_a_malformed_record_by_entry(
    shared_runs, tmp_path, entry, value, match
):
    # Each entry the rebuild reads is checked as it is read: a grid record that is not
    # a mapping, thresholds that are not this code's, a non-finite permittivity or
    # rotation. Each is refused by the entry's name, not as a TypeError or a NaN map.
    source, _ = shared_runs["line"]
    record = open_file(source).metadata
    assert record is not None and record.crystal is not None
    if entry == "thresholds" and isinstance(value, dict):
        thresholds = dict(_mapping(record.crystal["thresholds"]))
        if value:
            thresholds.update(value)
        else:
            thresholds = {
                key: number
                for key, number in thresholds.items()
                if key != "angular_margin"
            }
        value = thresholds
    elif value in ("nan", "inf"):
        array = np.array(record.crystal[entry], dtype=float)
        array.flat[3] = float(value)
        value = array
    path = tmp_path / "malformed.h5"
    _edited_text(source, path, **{entry: value})
    with pytest.raises(OutputError, match=match):
        rebuilt_field_map(open_file(path))


def _mapping(value: object) -> dict[str, object]:
    """A record entry known to be a mapping."""
    assert isinstance(value, dict)
    return value


def _edited_text(source, target, **entries) -> None:
    """Copy a crystal file and set entries of the record's text alone."""
    shutil.copyfile(source, target)
    with h5py.File(target, "r+") as file:
        stored = file["meta/json"]
        assert isinstance(stored, h5py.Dataset)
        record = json.loads(str(stored.asstr()[()]))
        for key, value in entries.items():
            assert key in record["crystal"]
            record["crystal"][key] = (
                {
                    "__ndarray__": value.tolist(),
                    "dtype": str(value.dtype),
                    "shape": list(value.shape),
                }
                if isinstance(value, np.ndarray)
                else value
            )
        del file["meta/json"]
        file.create_dataset(
            "meta/json", data=json.dumps(record), dtype=h5py.string_dtype()
        )


# ---------------------------------------------------------------- planes and statistics


def test_a_position_reads_the_nearest_saved_plane_as_every_reader_does(shared_runs):
    # A plane is chosen by position as every reader chooses one: the nearest saved
    # plane, the first or the last for a position outside them, so that rounding at
    # the end plane cannot refuse it. A NaN position names no plane and is refused.
    output = open_file(shared_runs["line"][0])
    z = np.asarray(output["z"])
    assert z.tolist() == [0.0, LENGTH]
    first, last = branch_amplitudes(output, 0.0), branch_amplitudes(output, LENGTH)
    assert not np.array_equal(first, last)
    for position, expected in (
        (0.4 * LENGTH, first),
        (LENGTH * (1.0 + EPSILON), last),
        (-1e-9, first),
        (-1.0, first),
        (1e3, last),
    ):
        assert np.array_equal(branch_amplitudes(output, position), expected), position
        assert nearest_plane(output, position) == (0 if expected is first else 1)
    assert np.array_equal(
        laboratory_field(output, 1e3), laboratory_field(output, LENGTH)
    )
    for name, read in (
        ("branch_amplitudes", branch_amplitudes),
        ("laboratory_field", laboratory_field),
    ):
        with pytest.raises(OutputError) as refused:
            read(output, math.nan)
        assert str(refused.value) == (
            f"{name}: z is NaN, which names no saved plane; give a position in m"
        )


def test_a_sum_that_rounds_past_a_plane_reads_that_plane():
    # 0.1 + 0.2 is one ulp above 0.3: a last plane saved at 0.3 is read for it.
    output = example_crystal_output()
    launch = output.plane_field(0, "fft")
    output.save(SavedPlane(z=0.3, field=2.0 * launch, stats={"energy": np.array(0.0)}))
    assert 0.1 + 0.2 > 0.3
    assert np.array_equal(
        branch_amplitudes(output, 0.1 + 0.2, convention="kernel"), 2.0 * launch
    )
    assert np.array_equal(
        laboratory_field(output, 0.1 + 0.2), laboratory_field(output, 0.3)
    )


@pytest.fixture(scope="module")
def statistic_runs(tmp_path_factory):
    """Each kind's shared problem run into a file with its energies at each plane."""
    paths = {}
    for kind in KINDS:
        problem, request = make_crystal_problem(kind)
        request = describe_run(
            request.stepper, stats=StatsSpec(names=("energy", "branch_energy"))
        )
        validate_run(problem, request)
        path = tmp_path_factory.mktemp(f"statistics-{kind}") / "crystal.h5"
        _write(path, problem, request, space=crystal_case(kind).space)
        paths[kind] = path
    return paths


@pytest.mark.parametrize("kind", KINDS)
def test_crystal_statistic_is_the_file_s_against_z(kind, statistic_runs):
    # SEP 8 section 6.5: a crystal statistic against z is the file's stats/<name>
    # against its z, as h5py alone reads them; an absent name is refused, naming the
    # statistics the file holds.
    path = statistic_runs[kind]
    output = open_file(path)
    with h5py.File(path, "r") as file:
        z = _read(file, "z")
        stored = {
            name: _read(file, f"stats/{name}") for name in ("energy", "branch_energy")
        }
    assert z.size == 2
    for name, values in stored.items():
        found_z, found = crystal_statistic(output, name)
        assert np.array_equal(found_z, z)
        assert found.dtype == values.dtype
        assert np.array_equal(found, values)
        assert found.shape[0] == z.size
    assert np.all(stored["energy"] > 0.0)
    assert stored["branch_energy"].shape == (2, 2)
    with pytest.raises(OutputError) as refused:
        crystal_statistic(output, "peak_power")
    assert str(refused.value) == (
        "crystal_statistic: the file holds no statistic 'peak_power'; it holds "
        "branch_energy, energy"
    )


def test_the_example_s_energy_is_its_launch_s():
    # The examples' crystal run saves its launch's energy per unit area, (eps0 c / 2)
    # sum w_b |a|^2 on the plane wave's one column of weight 1, as the route's
    # collector forms it (SEP 8 section 6.5). Against the time domain: each branch's
    # real equal-flux field e(t) carries the flux eps0 c e^2, so the energy is eps0 c
    # sum e^2 dt over the fine grid, e the kernel spectrum's inverse transform times
    # the pad scale. Parseval, to the transforms' rounding (measured 1.2e-14).
    output = example_crystal_output()
    grid = grid_of(output)
    metadata = output.metadata
    assert metadata is not None and metadata.crystal is not None
    assert np.array_equal(np.asarray(metadata.crystal["column_weight"]), [1.0])
    state = output.plane_field(0, "fft")[0]
    padded = np.zeros((2, grid.n_to // 2 + 1), dtype=complex)
    padded[:, grid.crop_index] = state * grid.pad_scale
    field = np.fft.irfft(padded, grid.n_to, axis=-1)
    expected = EPS0 * C * float(np.sum(field**2)) * float(np.diff(grid.t_fine[:2])[0])
    z, energy = crystal_statistic(output, "energy")
    assert (z.tolist(), energy.shape) == ([0.0], (1,))
    assert expected > 0.0
    assert abs(float(energy[0]) - expected) <= fft_bound(grid.n_to) * expected


# ------------------------------------------------------------ a run on an envelope grid


def test_readers_on_an_envelope_record(tmp_path):
    # A file of a plane-wave run on an envelope grid, its carrier moved to the odd
    # bin 41, holding a hand-made state of the complex envelope. Every reader takes
    # the bins in the file's (FFT) order: the rebuild compares the record's active
    # bins and frequencies with the rebuilt grid's in that order and reproduces the
    # stored map; the amplitudes and the laboratory field come back as written; the
    # requested carrier is the record's, not the one the run used.
    case = envelope_case(ODD_CARRIER)
    grid = case.grid
    rng = np.random.default_rng(20261213)
    state = rng.standard_normal((1, 2, grid.n_omega)) + 1j * rng.standard_normal(
        (1, 2, grid.n_omega)
    )
    path = tmp_path / "envelope.h5"
    with HDF5Output(path) as handler:
        handler.open(envelope_metadata(case))
        handler.save(SavedPlane(z=0.0, field=state))
    output = open_file(path)
    rebuilt = grid_of(output)
    assert rebuilt.kind == "envelope"
    assert np.array_equal(rebuilt.omega, grid.omega)
    # Premise: the axis is not sorted, so a reader that sorted it would be caught.
    assert np.any(np.diff(grid.omega) < 0)
    stored = crystal_field_map(output)
    assert np.array_equal(stored, case.tables.field_map)
    assert np.any(stored != 0.0)
    assert np.array_equal(rebuilt_field_map(output), stored)
    sign = (-1.0) ** np.arange(grid.n_omega)
    kernel = branch_amplitudes(output, 0.0, convention="kernel")
    assert np.array_equal(kernel, state)
    assert np.array_equal(branch_amplitudes(output, 0.0), sign * np.conj(state))
    expected = (
        stored[:, :, 0, :] * state[:, np.newaxis, 0, :]
        + stored[:, :, 1, :] * state[:, np.newaxis, 1, :]
    )
    assert np.array_equal(laboratory_field(output, 0.0, optics=False), expected)
    assert np.array_equal(laboratory_field(output, 0.0), sign * np.conj(expected))
    metadata = output.metadata
    assert metadata is not None and metadata.crystal is not None
    # The reader gives the frame the run was built with, here given explicitly at
    # another wavelength than the requested carrier, which the carrier group keeps.
    requested = requested_frame_wavelength(metadata.crystal)
    assert requested == FRAME.wavelength
    assert requested not in (ODD_CARRIER, case.carrier["reference_wavelength"])
    carrier = metadata.crystal["carrier"]
    assert isinstance(carrier, dict)
    assert carrier["requested_reference_wavelength"] == ODD_CARRIER
    assert case.requested.reference_wavelength == ODD_CARRIER


def test_requested_frame_wavelength_reads_the_frame_without_a_carrier_group():
    # An envelope record written without its carrier group (a grid off the lattice,
    # not moved) still holds its frame: the reader returns the frame's wavelength,
    # not a field grid's None.
    record = envelope_record(envelope_case(ODD_CARRIER), carrier=None)
    assert "carrier" not in record
    frame = record["frame"]
    assert isinstance(frame, dict) and frame["wavelength"] is not None
    assert requested_frame_wavelength(record) == frame["wavelength"]


def test_requested_frame_wavelength_is_none_on_a_field_record(shared_runs):
    path, _ = shared_runs["plane_wave"]
    metadata = open_file(path).metadata
    assert metadata is not None and metadata.crystal is not None
    assert requested_frame_wavelength(metadata.crystal) is None


@pytest.mark.parametrize(
    "frame",
    [
        "1.03e-6",
        {"label": "ordinary"},
        {"label": "ordinary", "wavelength": math.nan},
        {"label": "ordinary", "wavelength": math.inf},
        {"label": "ordinary", "wavelength": 0.0},
        {"label": "ordinary", "wavelength": -1.03e-6},
        {"label": "ordinary", "wavelength": True},
    ],
)
def test_requested_frame_wavelength_refuses_a_malformed_frame(frame):
    record = {"carrier": {"requested_reference_wavelength": 1.03e-6}, "frame": frame}
    with pytest.raises(OutputError, match="entry 'frame'"):
        requested_frame_wavelength(record)


def test_requested_frame_wavelength_refuses_a_direct_frame():
    # A direct frame has no wavelength: the rebuild passes its group delay.
    record = {
        "carrier": {"requested_reference_wavelength": 1.03e-6},
        "frame": {"label": None, "wavelength": None, "group_delay": 5.4e-9},
    }
    with pytest.raises(OutputError, match=r"CrystalFrame\.direct\(group_delay\)"):
        requested_frame_wavelength(record)


def test_rebuilt_field_map_refuses_an_envelope_record_in_another_order():
    # The record's active bins in sorted order are the same set as the grid's but
    # not in its order: the rebuild compares in the grid's own order and refuses.
    case = envelope_case(ODD_CARRIER)
    crystal = envelope_metadata(case).crystal
    assert crystal is not None
    record = dict(crystal)
    order = np.argsort(np.asarray(record["omega_active"]))
    assert np.any(order != np.arange(order.size))  # premise: the order differs
    record["omega_active"] = np.asarray(record["omega_active"])[order]
    record["active"] = np.asarray(record["active"])[order]
    output = MemoryOutput()
    output.open(envelope_metadata(case, record))
    with pytest.raises(OutputError, match="active bins or their frequencies"):
        rebuilt_field_map(output)
