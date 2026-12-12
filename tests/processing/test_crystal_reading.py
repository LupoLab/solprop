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
from runtime_types import unchecked
from sessions.runs import final_field
from solprop.backends.numpy_ref import NumpyRefBackend
from solprop.backends.session import Start
from solprop.constants import C
from solprop.crystal import GAUGE_RULE, CrystalFrame, ForwardBranches
from solprop.driver.crystal_record import crystal_record
from solprop.driver.metadata import metadata_for
from solprop.driver.run import run_problem
from solprop.exceptions import OutputError, SignAmbiguityError, TranslationError
from solprop.grid import FreeGrid, PlaneWaveGrid
from solprop.output import MemoryOutput
from solprop.output.hdf5 import HDF5Output, open_file
from solprop.processing._examples import example_output
from solprop.processing.crystal import (
    branch_amplitudes,
    crystal_field_map,
    laboratory_field,
    rebuilt_field_map,
)
from solprop.translate import crystal
from solprop.translate.routes import CrystalKind, crystal_tables_of

KINDS: tuple[CrystalKind, ...] = ("plane_wave", "line", "cartesian")

EPSILON = np.finfo(np.float64).eps
"""The float64 rounding unit."""


def _write(path, problem, request, *, space) -> None:
    """Run a crystal problem to its planes into an HDF5 file at `path`."""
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
    backend = NumpyRefBackend(problem, request)
    try:
        with HDF5Output(path) as handler:
            run_problem(
                problem,
                backend,
                handler,
                start=Start.entrance(problem),
                metadata=metadata_for(problem, request, GRID, crystal=record),
            )
    finally:
        backend.close()


@pytest.fixture(scope="module")
def shared_runs(tmp_path_factory):
    """Each kind's shared problem run into a file, with the run's final state."""
    runs = {}
    for kind in KINDS:
        problem, request = make_crystal_problem(kind)
        path = tmp_path_factory.mktemp(kind) / "crystal.h5"
        _write(path, problem, request, space=crystal_case(kind).space)
        state = final_field(NumpyRefBackend(problem, request), problem, request)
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
    """Two branches' pulses, displaced by X_OFFSET, the fast one delayed by DELAY.

    The real equal-flux field of branch ``j`` is ``PEAK g(t - tau_j) cos(omega_0
    (t - tau_j) - phase_j)`` times ``exp(-((x - X_OFFSET)^2 + y^2) / WAIST^2)`` at the
    nodes, ``tau = (0, DELAY)``, ``t`` from the window centre, so that its optics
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
        nodes = np.exp(-np.add.outer(y**2, (x - X_OFFSET) ** 2) / WAIST**2)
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
        assert y[row] == 0.0
        mirror = int(np.argmin(np.abs(x + X_OFFSET)))
        # exp(-2 (2 X_OFFSET)^2 / WAIST^2) = 1.5e-8 of the peak fluence for a beam
        # held exactly; the product box's clipping leaves 4.3e-5 (measured).
        assert fluence[row, mirror] < 1e-3 * fluence[row, column]
    centre = signal[row, column]
    # The arrival of each laboratory component: the intensity-weighted mean time.
    weights = np.abs(centre) ** 2
    arrival = np.sum(weights * times, axis=-1) / np.sum(weights, axis=-1)
    # A Gaussian of 12 fs sampled every 0.55 fs: the mean is its centre to 1.1e-12 of
    # the delay at most (measured), the spectrum's tail beyond the band.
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
        # Measured 1.8e-12 rad at most: the pulse's spectrum beyond the band.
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
    # frame. The rebuilt map is the stored one bit for bit; the laboratory fields of a
    # coherent two-branch launch formed from it, and the slow branch's phase against
    # the fast one at the anchor sample, are unchanged to rounding.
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
    amplitudes = branch_amplitudes(output, LENGTH)
    fields = [
        np.einsum("cujk,cjk->cuk", each, amplitudes) for each in (stored, rebuilt)
    ]
    times = GRID.t
    synthesised = [
        _optics_synthesis(each, crystal_space("line"), times) for each in fields
    ]
    peak = np.max(np.abs(synthesised[0]))
    assert np.max(np.abs(synthesised[1] - synthesised[0])) <= fft_bound(GRID.n_t) * peak
    # The slow branch's laboratory field on its largest component against the fast
    # one's, at q = 0 and the anchor bin.
    slow = int(np.argmax(np.abs(stored[0, :, 0, anchor])))
    fast = int(np.argmax(np.abs(stored[0, :, 1, anchor])))
    relative = [
        np.angle(
            (each[0, slow, 0, anchor] * amplitudes[0, 0, anchor])
            * np.conj(each[0, fast, 1, anchor] * amplitudes[0, 1, anchor])
        )
        for each in (stored, rebuilt)
    ]
    assert abs(relative[1] - relative[0]) <= fft_bound(GRID.n_t)


# --------------------------------------------------------------- the readers' refusals


@pytest.mark.parametrize(
    ("name", "reader"),
    [
        ("crystal_field_map", crystal_field_map),
        ("rebuilt_field_map", rebuilt_field_map),
        ("laboratory_field", lambda output: laboratory_field(output, 0.0)),
        ("branch_amplitudes", lambda output: branch_amplitudes(output, 0.0)),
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


def test_branch_tiles_from_permittivity_names_n_hi_without_a_medium(monkeypatch):
    # SEP 8 section 6.3 part 4: a sign-ambiguity refusal states the largest index at
    # its sample; without the medium's principal permittivity it is the largest
    # eigenvalue's root of the laboratory tensor, the same index to rounding (here
    # 1.66, printed to four figures either way).
    gauge = crystal.apply_gauge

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
    with pytest.raises(SignAmbiguityError) as medium:
        crystal.branch_tiles_from_permittivity(
            lab,
            GRID,
            crystal_space("line"),
            principal_permittivity=MEDIUM.principal_permittivity,
            **arguments,
        )
    monkeypatch.setattr(crystal, "apply_gauge", gauge)
    assert "(n_hi = 1.66)" in str(alone.value)
    assert str(alone.value) == str(medium.value)
    eigen = math.sqrt(float(np.max(np.linalg.eigvalsh(lab[5]))))
    assert abs(eigen - 1.66) <= 8 * EPSILON * 1.66
