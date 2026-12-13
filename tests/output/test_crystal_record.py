# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""A crystal run's record, its kind and output schema 4 (SEP 8 sections 5.6 and 9 C10).

The record carries the run's gauged field map, so that a reader forms laboratory fields
without the solver; the resume key covers what determines the map, not its bytes; and
no other kind's record or key changes but for the schema number.
"""

import dataclasses
import functools
import json
import math
import re
from collections.abc import Mapping
from typing import Any

import h5py
import numpy as np
import pytest

from backends.crystal_cases import (
    FRAME,
    GRID,
    MEDIUM,
    ORIENTATION,
    crystal_case,
    kerr_tables,
    make_crystal_problem,
)
from builders import biaxial_medium, polynomial_index, uniaxial_medium
from sessions.runs import final_field
from solprop import fourier
from solprop._identity import canonical_digest
from solprop.backends.numpy_ref import NumpyRefBackend
from solprop.backends.session import Start
from solprop.constants import C
from solprop.crystal import (
    GAUGE_RULE,
    CrystalFrame,
    CrystalMedium,
    CrystalOrientation,
    longitudinal_feedback_index,
)
from solprop.crystal.tensor import expand_contracted, rotate_tensor
from solprop.driver.crystal_record import crystal_record
from solprop.driver.metadata import metadata_for
from solprop.driver.run import run_problem
from solprop.exceptions import DriverError, OutputError
from solprop.grid import FreeGrid, PlaneWaveGrid
from solprop.output import hdf5 as hdf5_module
from solprop.output import serialisation
from solprop.output.hdf5 import HDF5Output
from solprop.output.metadata import RunMetadata, _crystal_rows, _example_metadata
from solprop.physdata.glasses import GlassIndex
from solprop.processing._examples import example_crystal_output
from solprop.spatial import _synthesise
from solprop.stepper import PIController
from solprop.translate import crystal
from solprop.translate.crystal_assembly import assemble_crystal
from solprop.translate.masks import build_masks
from solprop.translate.routes import CrystalKind, crystal_tables_of

KINDS: tuple[CrystalKind, ...] = ("plane_wave", "line", "cartesian")

LEVEL = 0.5
"""A test value of the mask-share warning level: SEP 8 Appendix E sets none yet."""


def _record(kind: CrystalKind, **changes: Any) -> dict[str, Any]:
    """The crystal record of a shared test problem of `kind`."""
    problem, _ = make_crystal_problem(kind)
    tables = crystal_tables_of(problem.route)
    assert tables is not None
    case = crystal_case(kind)
    arguments: dict[str, Any] = {
        "medium": case.medium,
        "orientation": case.orientation,
        "space": case.space,
        "feedback_omega": None,
        "mask_warning": LEVEL,
    }
    return crystal_record(problem, tables, **(arguments | changes))


def _metadata(kind: CrystalKind, record: Mapping[str, object] | None = None):
    """The run record of a shared test problem of `kind`, with its crystal record."""
    problem, request = make_crystal_problem(kind)
    return metadata_for(
        problem, request, GRID, crystal=_record(kind) if record is None else record
    )


def _assert_same(written: object, read: object, path: str = "crystal") -> None:
    """Assert two records equal entry for entry, arrays bit for bit with their dtype."""
    if isinstance(written, np.ndarray):
        assert isinstance(read, np.ndarray), path
        assert read.dtype == written.dtype, path
        # Bit for bit: the bytes, not the values, so that -0.0 and 0.0 differ.
        assert read.shape == written.shape, path
        assert read.tobytes() == written.tobytes(), path
        return
    if isinstance(written, Mapping):
        assert isinstance(read, Mapping), path
        assert set(read) == set(written), path
        for key, value in written.items():
            _assert_same(value, read[key], f"{path}.{key}")
        return
    if isinstance(written, list):
        assert isinstance(read, list), path
        assert len(read) == len(written), path
        for index, (one, other) in enumerate(zip(written, read, strict=True)):
            _assert_same(one, other, f"{path}[{index}]")
        return
    assert type(read) is type(written), path
    assert read == written, path


EPSILON = np.finfo(np.float64).eps
"""The float64 rounding unit."""

# ------------------------------------------------------------- the record and its file


@pytest.mark.parametrize("kind", ["plane_wave", "cartesian"])
def test_crystal_record_round_trips_through_hdf5(kind, tmp_path):
    # SEP 8 section 5.6, the record's round trip (V-G1's output half is the
    # random-sign rebuild of tests/processing/test_crystal_reading.py). The plane
    # wave's map is written into the
    # record's text, the Cartesian one's (15 480 values) beside it.
    problem, _ = make_crystal_problem(kind)
    tables = crystal_tables_of(problem.route)
    assert tables is not None
    metadata = _metadata(kind)
    record = metadata.crystal
    assert record is not None
    assert record["field_map"] is tables.field_map
    path = tmp_path / "crystal.h5"
    with HDF5Output(path) as handler:
        handler.open(metadata)
    stored = hdf5_module.open_file(path)
    read = stored.metadata
    assert read is not None
    assert read.crystal is not None
    _assert_same(dict(record), dict(read.crystal))
    assert np.array_equal(np.asarray(read.crystal["field_map"]), tables.field_map)
    assert read.configuration_hash() == metadata.configuration_hash()
    # Rebuilt from its text, the record is the one written, and hashes the same.
    again = RunMetadata.from_json(read.to_json(), read.record_arrays())
    assert again.configuration_hash() == metadata.configuration_hash()


def test_crystal_record_hash_covers_the_gauge_rule_and_not_the_map():
    # SEP 8 section 5.6: the key covers what determines the map; the map's bytes are
    # stored, not hashed, so a resume on another eigensolver build is not refused.
    record = _record("cartesian")
    metadata = _metadata("cartesian", record)
    changed_rule = _metadata("cartesian", record | {"gauge_rule": "another-rule-1"})
    assert changed_rule.configuration_hash() != metadata.configuration_hash()
    assert changed_rule.differences(metadata) == ("crystal.gauge_rule",)
    perturbed = {}
    for name in ("field_map", "k_z"):
        values = np.array(record[name])
        values.flat[7] = np.nextafter(values.flat[7], np.inf)
        perturbed[name] = values
    admitted = np.array(record["admitted"])
    admitted.flat[0] = not admitted.flat[0]
    perturbed["admitted"] = admitted
    moved = _metadata("cartesian", record | perturbed)
    assert moved.configuration_hash() == metadata.configuration_hash()
    # The stored record holds the perturbed tables: stored, not hashed.
    assert set(moved.record_arrays()) != set(metadata.record_arrays())


def _changed(record: Mapping[str, Any], path: str, value: object) -> dict[str, Any]:
    """A copy of `record` with the entry at dotted `path` replaced by `value`."""
    head, _, rest = path.partition(".")
    copy = dict(record)
    copy[head] = _changed(record[head], rest, value) if rest else value
    return copy


def _nudged(value: Any) -> Any:
    """`value` moved by a rounding step, or a text replaced: an entry that differs."""
    if isinstance(value, str):
        return value + " (another wording)"
    array = np.array(value, dtype=np.float64)
    array.flat[0] = np.nextafter(array.flat[0], np.inf)
    return array if array.shape else float(array)


def _leaf(record: Mapping[str, Any], path: str) -> Any:
    """The entry of `record` at dotted `path`."""
    for name in path.split("."):
        record = record[name]
    return record


@pytest.mark.parametrize(
    "path",
    [
        "beta1",
        "mask_warning",
        "label_rule.direction",
        "longitudinal_feedback_n2",
        "synthesis.recipe",
        "synthesis.omega",
    ],
)
def test_crystal_record_keys_no_solver_derived_number_nor_level(path):
    # The key holds what the caller asked for and the exact inputs: a number the
    # solver derives (beta1 is a centred difference through the eigensolver; the
    # label direction and the feedback index come from it too), the warning level,
    # which changes what a run reports and not what it computes, and the synthesis
    # axes, which follow from the keyed grid, are stored beside it.
    record = _record("line")
    metadata = _metadata("line", record)
    moved = _metadata("line", _changed(record, path, _nudged(_leaf(record, path))))
    assert moved.configuration_hash() == metadata.configuration_hash()
    assert moved.to_json() != metadata.to_json()


@pytest.mark.parametrize(
    "path", ["label_rule.refused", "longitudinal_feedback_refused"]
)
def test_crystal_record_keys_no_refusal_text(path):
    # Neither is a number of the run: another wording of a message is the same run.
    record = _changed(_record("line"), path, "a reason")
    metadata = _metadata("line", record)
    reworded = _metadata("line", _changed(record, path, "another reason"))
    assert reworded.configuration_hash() == metadata.configuration_hash()


@pytest.mark.parametrize(
    "path",
    [
        "frame.wavelength",
        "frame.label",
        "thresholds.sign_bound",
        "gauge_rule",
        "anchor_bin",
        "rotation",
        "principal_permittivity",
        "omega_active",
        "medium.d_lab",
        "longitudinal_feedback_omega",
        "label_rule.family",
        "spectral_rate",
    ],
)
def test_crystal_record_keys_the_request_and_the_exact_inputs(path):
    record = _record("line")
    metadata = _metadata("line", record)
    value = _leaf(record, path)
    changed = value + 1 if isinstance(value, int) else _nudged(value)
    moved = _metadata("line", _changed(record, path, changed))
    assert moved.configuration_hash() != metadata.configuration_hash()
    # An array's difference is named down to its first differing element.
    differences = moved.differences(metadata)
    assert differences
    assert all(name.startswith(f"crystal.{path}") for name in differences)


@pytest.mark.parametrize(
    ("medium", "orientation", "match"),
    [
        # Another crystal of the same tensor: its wavenumbers at q = 0 differ.
        (uniaxial_medium(1.6, 1.5, MEDIUM.d), ORIENTATION, "beyond rounding"),
        # The run's crystal turned: its laboratory tensor differs.
        (
            MEDIUM,
            CrystalOrientation.from_wave_normal(0.5, 0.0),
            "laboratory tensor differs",
        ),
        # The run's indices with another tensor.
        (uniaxial_medium(1.66, 1.55), ORIENTATION, "laboratory tensor differs"),
    ],
)
def test_crystal_record_refuses_another_crystal(medium, orientation, match):
    with pytest.raises(DriverError, match=match):
        _record("line", medium=medium, orientation=orientation)


def _kerr_record(tables_chi3: float, medium_chi3: float | None) -> dict[str, Any]:
    """The plane wave's record with tables carrying `tables_chi3`, of a medium of
    the shared crystal's indices and tensor with `medium_chi3` (test values)."""
    problem, _ = make_crystal_problem("plane_wave")
    tables = crystal_tables_of(problem.route)
    assert tables is not None
    if tables_chi3 != 0.0:
        tables = kerr_tables(tables, tables_chi3)
        route = dataclasses.replace(problem.route, tables=tables)
        problem = dataclasses.replace(problem, route=route)
    case = crystal_case("plane_wave")
    return crystal_record(
        problem,
        tables,
        medium=uniaxial_medium(1.66, 1.55, MEDIUM.d, chi3=medium_chi3),
        orientation=case.orientation,
        space=case.space,
        feedback_omega=None,
        mask_warning=LEVEL,
    )


@pytest.mark.parametrize(
    ("tables_chi3", "medium_chi3"),
    [
        (0.0, 5e-22),
        (5e-22, None),
        (5e-22, -5e-22),
        (5e-22, 0.0),
        (5e-22, math.nextafter(5e-22, 1.0)),
    ],
)
def test_crystal_record_refuses_another_kerr_coefficient(tables_chi3, medium_chi3):
    # The record states the medium's chi3 and keys it: a medium whose coefficient is
    # not the one the run's tables carry would state a Kerr term the run did not
    # have, or hide one it had. The comparison is exact: one ulp apart is refused.
    with pytest.raises(DriverError, match=r"medium's chi3 .* is not the Kerr"):
        _kerr_record(tables_chi3, medium_chi3)


@pytest.mark.parametrize(
    ("tables_chi3", "medium_chi3"),
    [(0.0, None), (0.0, 0.0), (5e-22, 5e-22), (-5e-22, -5e-22)],
)
def test_crystal_record_takes_the_run_s_kerr_coefficient(tables_chi3, medium_chi3):
    # No Kerr term is 0.0 in the tables, from None or from 0.0.
    record = _kerr_record(tables_chi3, medium_chi3)
    assert record["kind"] == "plane_wave"


ZERO_TENSOR = uniaxial_medium(1.66, 1.55)
"""The shared crystal's indices with d = 0: no tensor tells an orientation apart."""


@functools.cache
def _zero_tensor_problem(kind: CrystalKind):
    """A `kind` crystal problem of :data:`ZERO_TENSOR`, its tables, and its space."""
    case = crystal_case(kind)
    problem, _ = assemble_crystal(
        GRID,
        case.space,
        ZERO_TENSOR,
        ORIENTATION,
        np.zeros((len(case.space.k_x) * len(case.space.k_y), 2, GRID.n_omega), complex),
        frame=FRAME,
        thresholds=case.thresholds,
        controller=PIController(rtol=1e-8, atol=1e-14),
        save_planes=[1e-4],
        dz_max=1e-4,
        dz_init=1e-5,
    )
    tables = crystal_tables_of(problem.route)
    assert tables is not None
    return problem, tables, case.space


def _zero_tensor_record(kind: CrystalKind, medium, orientation) -> dict[str, Any]:
    problem, tables, space = _zero_tensor_problem(kind)
    return crystal_record(
        problem,
        tables,
        medium=medium,
        orientation=orientation,
        space=space,
        feedback_omega=None,
        mask_warning=None,
    )


@pytest.mark.parametrize("kind", ["line", "cartesian"])
def test_crystal_record_refuses_a_crystal_right_at_the_anchor_alone(kind):
    # An ordinary index equal to the run's at the anchor bin and up to 4.1 % off it
    # at the admitted bins: the anchor alone passes it; every admitted bin at q = 0
    # does not.
    _, tables, _ = _zero_tensor_problem(kind)
    anchor = GRID.omega[tables.anchor_bin]
    medium = uniaxial_medium(polynomial_index((1.66, 3e-17), anchor), 1.55)
    with pytest.raises(DriverError, match="beyond rounding"):
        _zero_tensor_record(kind, medium, ORIENTATION)


@pytest.mark.parametrize("kind", ["plane_wave", "line", "cartesian"])
def test_crystal_record_refuses_by_the_wavenumbers_what_the_products_pass(kind):
    # Both indices scaled by 1 + 5e-13: k_z moves by about 5e-13 relative (2.5e-13
    # on the scale |k_z| + |beta1 omega|, about 18 times its 64 eps bound), and the
    # equal-flux field products by 5e-13 relative, within their bound of 64 eps over
    # the separation margin (1e-3 here, the forward split being larger): the
    # wavenumber comparison alone refuses it.
    scale = 1.0 + 5e-13
    medium = uniaxial_medium(1.66 * scale, 1.55 * scale)
    with pytest.raises(DriverError, match="beyond rounding") as refused:
        _zero_tensor_record(kind, medium, ORIENTATION)
    found = re.search(
        r"axial wavenumber by (\S+), field products by (\S+), relative",
        str(refused.value),
    )
    assert found is not None
    wavenumber, products = (float(value) for value in found.groups())
    rounding = 64 * EPSILON
    margin = crystal_case(kind).thresholds.separation_margin
    assert wavenumber > 10.0 * rounding
    assert products * margin < 0.1 * rounding


@pytest.mark.parametrize("kind", ["plane_wave", "line", "cartesian"])
@pytest.mark.parametrize(
    "mirrored",
    [
        CrystalOrientation.from_wave_normal(-0.4, 0.0),
        CrystalOrientation.from_wave_normal(0.4, 0.0, math.pi),
    ],
    ids=["theta=-0.4", "psi=pi"],
)
def test_crystal_record_refuses_a_mirrored_orientation(kind, mirrored):
    # With d = 0 and the same wavenumbers at q = 0, a mirror reverses each branch's
    # E_z against its E_x (and, off the axis, the wavenumbers): refused on every
    # kind, the plane wave's one column included.
    with pytest.raises(DriverError, match="beyond rounding"):
        _zero_tensor_record(kind, ZERO_TENSOR, mirrored)


@dataclasses.dataclass(frozen=True, kw_only=True, eq=False)
class _InverseSquareIndex(GlassIndex):
    """``n = (eta + slope (omega - reference)^2)^(-1/2)``: an inverse permittivity
    quadratic in frequency about `reference`, in rad/s."""

    eta: float
    slope: float
    reference: float

    def _index_and_derivative(self, omega: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        offset = np.asarray(omega, dtype=np.float64) - self.reference
        inverse = self.eta + self.slope * offset**2
        index = inverse**-0.5
        derivative = -self.slope * offset * inverse**-1.5
        return index.astype(complex), derivative.astype(complex)


def _right_transversely_alone(kind: CrystalKind) -> CrystalMedium:
    """A crystal whose inverse laboratory permittivity has the run's transverse block
    at every frequency, and is the run's at the anchor bin alone.

    With the wave normal at ``theta`` from axis 3 in the plane of axes 1 and 3,
    ``eta_xx = cos^2 theta eta_1 + sin^2 theta eta_3``: moving ``eta_1`` by
    ``delta`` and ``eta_3`` by ``-delta cot^2 theta`` leaves it, and ``eta_yy =
    eta_2``, unchanged. ``delta = a (omega - omega_anchor)^2`` is 0.5 % of ``eta_1``
    at the active band's farther edge.
    """
    _, tables, _ = _zero_tensor_problem(kind)
    omega = GRID.omega
    anchor = omega[tables.anchor_bin]
    active = omega[build_masks(GRID).active_mask]
    edge = np.max(np.abs(active - anchor))
    eta_1, eta_3 = 1.66**-2, 1.55**-2
    slope = 0.005 * eta_1 / edge**2
    cot2 = 1.0 / math.tan(0.4) ** 2

    def index(eta: float, factor: float) -> GlassIndex:
        return _InverseSquareIndex(
            name="inverse square",
            source="a test index",
            wavelength_range=(2e-7, 5e-6),
            citation="a test index",
            eta=eta,
            slope=factor * slope,
            reference=anchor,
        )

    return biaxial_medium(index(eta_1, 1.0), 1.66, index(eta_3, -cot2))


@pytest.mark.parametrize("kind", ["plane_wave", "line", "cartesian"])
def test_crystal_record_refuses_a_crystal_right_transversely_and_at_the_anchor(kind):
    # The transverse block of eta is the run's at every bin, and the whole tensor at
    # the anchor; eta_xz is not, away from it: the field products at q = 0 (E_z)
    # refuse it on every kind, the plane wave included.
    medium = _right_transversely_alone(kind)
    with pytest.raises(DriverError, match="beyond rounding") as refused:
        _zero_tensor_record(kind, medium, ORIENTATION)
    if kind == "plane_wave":
        # The one column: E_z, with k_z the run's to rounding.
        assert "column q = [0.0, 0.0]" in str(refused.value)


def _differs_in_eta_zz_alone():
    """A crystal and orientation whose inverse laboratory permittivity is the run's
    but for ``eta_zz``, 5 % larger: what a ``q = 0`` sample cannot see."""
    omega = np.array([GRID.omega0])
    eta = np.linalg.inv(ZERO_TENSOR.permittivity_lab(omega, ORIENTATION)[0])
    eta[2, 2] *= 1.05
    principal, axes = np.linalg.eigh(np.linalg.inv(eta))
    if np.linalg.det(axes) < 0.0:
        axes[:, 0] *= -1.0
    return biaxial_medium(*np.sqrt(principal)), CrystalOrientation(axes)


@pytest.mark.parametrize("kind", ["plane_wave", "line", "cartesian"])
def test_crystal_record_sees_eta_zz_off_the_axis_only(kind):
    # The column of the largest |q_x| sees eta_zz; the plane wave's one column does
    # not, and nothing its run computes depends on it: it is accepted there.
    medium, orientation = _differs_in_eta_zz_alone()
    if kind == "plane_wave":
        record = _zero_tensor_record(kind, medium, orientation)
        assert np.array_equal(record["rotation"], orientation.rotation)
        return
    with pytest.raises(DriverError, match="beyond rounding"):
        _zero_tensor_record(kind, medium, orientation)


@pytest.mark.parametrize("kind", ["plane_wave", "line"])
def test_crystal_record_accepts_a_rotation_that_is_the_same_crystal(kind):
    # A uniaxial crystal turned by pi about its optic axis (azimuth pi) has the run's
    # laboratory permittivity and, at d = 0, tensor: the same crystal to the run. Its
    # own rotation is recorded, and gives the run's laboratory permittivity.
    turned = CrystalOrientation.from_wave_normal(0.4, math.pi)
    record = _zero_tensor_record(kind, ZERO_TENSOR, turned)
    assert np.array_equal(record["rotation"], turned.rotation)
    rotation = np.asarray(record["rotation"])
    principal = np.asarray(record["principal_permittivity"])
    rebuilt = np.einsum("ji,bi,ki->bjk", rotation, principal, rotation)
    run = ZERO_TENSOR.permittivity_lab(np.asarray(record["omega_active"]), ORIENTATION)
    assert np.max(np.abs(rebuilt - run)) <= 8 * EPSILON * np.max(np.abs(run))


@pytest.fixture(scope="module")
def crystal_runs(tmp_path_factory):
    """Each kind's shared problem run to its plane into a file, with its final state."""
    runs = {}
    for kind in ("plane_wave", "line", "cartesian"):
        problem, request = make_crystal_problem(kind)
        path = tmp_path_factory.mktemp(kind) / "crystal.h5"
        backend = NumpyRefBackend(problem, request)
        try:
            with HDF5Output(path) as handler:
                run_problem(
                    problem,
                    backend,
                    handler,
                    start=Start.entrance(problem),
                    metadata=_metadata(kind),
                    mask_warning=LEVEL,  # the level the record states
                )
        finally:
            backend.close()
        state = final_field(NumpyRefBackend(problem, request), problem, request)
        runs[kind] = (path, state)
    return runs


@pytest.mark.parametrize("kind", ["plane_wave", "line", "cartesian"])
def test_crystal_file_stores_the_optics_field_it_states(kind, crystal_runs):
    # The stored field is the optics convention, (-1)^k conj of the kernel's state,
    # as the file's field_convention and spectral_convention say, not the state.
    path, state = crystal_runs[kind]
    with h5py.File(path, "r") as file:
        field = file["field"]
        assert isinstance(field, h5py.Dataset)
        stored = np.asarray(field[-1])
        assert field.attrs["spectral_convention"] == "optics"
        assert "optics convention" in str(file.attrs["field_convention"])
    assert np.array_equal(stored, fourier.spectrum_to_optics(state, kind="field"))
    assert not np.array_equal(stored, state)


def _dataset(file: h5py.File, name: str) -> np.ndarray:
    """The whole of dataset `name` of an open file, as an array."""
    dataset = file[name]
    assert isinstance(dataset, h5py.Dataset)
    return np.asarray(dataset[()])


def _laboratory_field(path, plane: int) -> np.ndarray:
    """E(r, t), V/m, shape (n_nodes, 3, n_t), by the file's recipe: h5py and numpy only.

    It reads only the file's datasets; nodes are flattened x fastest.
    """
    with h5py.File(path, "r") as file:
        stored = _dataset(file, "field")[plane]
        field_map = _dataset(file, "crystal/field_map")
        q = _dataset(file, "crystal/q")
        n_t = int(_dataset(file, "crystal/synthesis/n_t"))
        x = _dataset(file, "crystal/synthesis/x")
        y = _dataset(file, "crystal/synthesis/y")
    bins = np.arange(stored.shape[-1])
    kernel = (-1.0) ** bins * np.conj(stored)
    columns = np.einsum("cijk,cjk->cik", field_map, kernel)
    nodes_x, nodes_y = np.meshgrid(x - x[0], y - y[0])
    offsets = np.column_stack((nodes_x.ravel(), nodes_y.ravel()))
    phases = np.exp(-1j * (offsets @ q.T)) / len(q)
    return np.fft.irfft(np.einsum("nc,cik->nik", phases, columns), n_t, axis=-1)


def _optics_field(path, plane: int) -> np.ndarray:
    """E(r, t) as :func:`_laboratory_field`, but in the optics convention throughout.

    The transverse factor exp(+1j q_c . (r - r_0)) and the time factor
    exp(-1j omega_k t) on the stored plane itself, as the recipe states them.
    """
    with h5py.File(path, "r") as file:
        stored = _dataset(file, "field")[plane]
        field_map = _dataset(file, "crystal/field_map")
        q = _dataset(file, "crystal/q")
        n_t = int(_dataset(file, "crystal/synthesis/n_t"))
        x = _dataset(file, "crystal/synthesis/x")
        y = _dataset(file, "crystal/synthesis/y")
        omega = _dataset(file, "crystal/synthesis/omega")
        dt = float(_dataset(file, "crystal/synthesis/dt"))
        t_first = float(_dataset(file, "crystal/synthesis/t_first"))
        t_origin = float(_dataset(file, "crystal/synthesis/t_origin"))
    columns = np.einsum("cijk,cjk->cik", field_map, stored)
    nodes_x, nodes_y = np.meshgrid(x - x[0], y - y[0])
    offsets = np.column_stack((nodes_x.ravel(), nodes_y.ravel()))
    optics = np.einsum("nc,cik->nik", np.exp(1j * (offsets @ q.T)) / len(q), columns)
    # The optics time factor exp(-1j omega_k t), t from the window centre, as a real
    # sum: weight 1 at the zero and Nyquist bins, 2 elsewhere, over n_t.
    times = t_first - t_origin + dt * np.arange(n_t)
    weights = np.full(omega.size, 2.0)
    weights[0] = weights[-1] = 1.0
    factor = weights[:, None] * np.exp(-1j * np.outer(omega, times)) / n_t
    return np.real(np.einsum("nik,kt->nit", optics, factor))


@pytest.mark.parametrize("kind", ["plane_wave", "line", "cartesian"])
def test_crystal_file_forms_the_laboratory_field_without_solprop(kind, crystal_runs):
    # The recipe the file states, followed with h5py and numpy alone, gives the field
    # the library synthesises from the run's own state: the kernel's inverse
    # transverse transform and its inverse real transform.
    path, state = crystal_runs[kind]
    problem, _ = make_crystal_problem(kind)
    tables = crystal_tables_of(problem.route)
    assert tables is not None
    columns = np.einsum("cijk,cjk->cik", tables.field_map, state)
    space = crystal_case(kind).space
    nodes = columns if isinstance(space, PlaneWaveGrid) else _synthesise(space, columns)
    expected = fourier.inverse(nodes, kind="field")
    formed = _laboratory_field(path, -1)
    assert formed.shape == expected.shape
    # A direct sum over the columns against the FFTs: rounding, measured 0.8, 1.6
    # and 1.8 eps of the peak on the plane wave, the line and the Cartesian grid,
    # held at an eps of the peak per level of the two transforms (log2 of the columns
    # and of n_t: 8, 12 and 15 eps).
    peak = np.max(np.abs(expected))
    assert peak > 0.0
    levels = math.ceil(math.log2(len(tables.column_weight))) + math.ceil(
        math.log2(GRID.n_t)
    )
    assert np.max(np.abs(formed - expected)) <= levels * EPSILON * peak
    with h5py.File(path, "r") as file:
        recipe = file["crystal/synthesis/recipe"]
        assert isinstance(recipe, h5py.Dataset)
        text = recipe.asstr()[()]
    assert "exp(-1j q_c . (r - r_0))" in text
    assert "exp(+1j q_c . (r - r_0))" in text
    # The optics form the text states, on the stored plane itself: its transverse
    # and time factors. A direct sum over bins whose phases omega_k t reach
    # pi n_t / 2 rounds at eps times that (measured 40 eps of the peak at most).
    phases = math.pi * GRID.n_t / 2
    optics = _optics_field(path, -1)
    assert np.max(np.abs(optics - expected)) <= 4 * phases * EPSILON * peak


def test_crystal_record_tables_are_the_run_s():
    # SEP 8 section 5.6: the map and mask the run used, and k_z read off the
    # operator as -Im D + beta1 omega on M, 0.0 off it.
    problem, _ = make_crystal_problem("line")
    tables = crystal_tables_of(problem.route)
    assert tables is not None
    phi = problem.linear.phi_constant
    assert phi is not None
    record = _record("line")
    assert record["admitted"] is tables.admitted
    assert record["q"] is tables.q
    assert record["column_weight"] is tables.column_weight
    k_z = np.asarray(record["k_z"])
    on_mask = np.broadcast_to(tables.admitted[:, None, :], k_z.shape)
    assert np.all(k_z[~on_mask] == 0.0)
    # Against the branch solver itself: the recovery is exact while
    # k_z / (beta1 omega) lies in [1/2, 2] (Sterbenz), as it does on every sample of
    # this problem (0.987 to 1).
    case = crystal_case("line")
    solved = crystal.branch_tiles(
        case.medium,
        case.orientation,
        GRID,
        case.space,
        frame=tables.frame,
        thresholds=tables.thresholds,
    )
    ratio = (
        solved.k_z[on_mask]
        / (tables.beta1 * np.broadcast_to(GRID.omega, k_z.shape))[on_mask]
    )
    assert ratio.min() >= 0.5 and ratio.max() <= 2.0
    assert np.array_equal(k_z[on_mask], solved.k_z[on_mask])
    # And a closed form: the slow branch at q = 0 is the ordinary wave, k_z = n_o
    # omega / c with the constant index 1.66 (measured 2 eps; the solver's and this
    # product's roundings), held at 8 eps: two products and a quotient here, and the
    # solver's square root of the index and its scaling by omega / c.
    bins = np.flatnonzero(tables.admitted[0])
    reference = 1.66 * GRID.omega[bins] / C
    assert np.max(np.abs(k_z[0, 0, bins] / reference - 1.0)) <= 8 * np.finfo(float).eps
    assert (
        np.asarray(record["active"]).tolist()
        == np.flatnonzero(build_masks(GRID).active_mask).tolist()
    )


def test_crystal_record_permittivity_matches_the_run():
    # SEP 8 section 5.6: the stored principal permittivity and rotation give, by the
    # medium's own einsum and symmetrisation, the laboratory permittivity the run
    # used, bit for bit.
    record = _record("cartesian")
    principal = np.asarray(record["principal_permittivity"])
    rotation = np.asarray(record["rotation"])
    omega = np.asarray(record["omega_active"])
    lab = np.einsum("ia,...a,ja->...ij", rotation, principal, rotation)
    lab = 0.5 * (lab + np.swapaxes(lab, -1, -2))
    assert np.array_equal(lab, MEDIUM.permittivity_lab(omega, ORIENTATION))
    assert np.array_equal(omega, GRID.omega[build_masks(GRID).active_mask])
    # The principal values themselves: constant indices 1.66, 1.66 and 1.55.
    assert np.all(principal == np.array([1.66**2, 1.66**2, 1.55**2]))


def test_crystal_record_medium_frame_labels_and_feedback():
    record = _record("plane_wave")
    medium = record["medium"]
    assert isinstance(medium, dict)
    # d_lab in m/V, the full tensor of the model rotated into the laboratory.
    full = rotate_tensor(expand_contracted(MEDIUM.d), ORIENTATION.rotation)
    assert np.array_equal(medium["d_lab"], full)
    assert medium["d_lab"][2, 2, 2] != 0.0
    assert medium["optic_class"] == "uniaxial"
    assert medium["form"] == "d"
    assert medium["chi3"] is None
    assert record["frame"] == {
        "label": "ordinary",
        "wavelength": FRAME.wavelength,
        "group_delay": None,
        "plane_normal_axis": None,
    }
    labels = record["label_rule"]
    assert isinstance(labels, dict)
    assert labels["family"] == "uniaxial"
    assert labels["labels"] == ["ordinary", "extraordinary"]
    assert labels["refused"] is None
    # The optic axis, principal axis 3, in laboratory components: the third entries
    # of the rows x_l = (cos t, 0, -sin t), y_l = (0, 1, 0), z_l = (sin t, 0, cos t)
    # of from_wave_normal(t = 0.4, 0).
    assert np.allclose(
        labels["direction"],
        [-math.sin(0.4), 0.0, math.cos(0.4)],
        atol=4 * np.finfo(float).eps,  # three rounded trigonometric products
    )
    # The frame's frequency, by default, and the estimate's total (SEP 8 section 4.6).
    omega = 2.0 * math.pi * C / FRAME.wavelength  # type: ignore[operator]
    assert record["longitudinal_feedback_omega"] == omega
    assert np.array_equal(
        record["longitudinal_feedback_n2"],
        longitudinal_feedback_index(
            MEDIUM, ORIENTATION, omega=omega, separation_margin=1e-3
        ).total,
    )
    assert record["longitudinal_feedback_refused"] is None
    assert record["flux_convention"] == "equal-flux"
    assert record["field_units"] == "V/m"
    assert record["mask_warning"] == LEVEL
    assert record["space"] == {"__class__": "solprop.grid.PlaneWaveGrid"}


def test_crystal_record_states_why_an_estimate_or_a_label_is_missing():
    # A pump at 1.5 times the models' shortest wavelength, whose second harmonic lies
    # outside their range: no estimate, and why.
    shortest = MEDIUM.permittivity[0].wavelength_range[0]
    far = _record("plane_wave", feedback_omega=2.0 * math.pi * C / (1.5 * shortest))
    assert far["longitudinal_feedback_n2"] is None
    assert "outside the range" in str(far["longitudinal_feedback_refused"])
    # A biaxial crystal whose wave normal is off every principal plane has no
    # polarisation labels (root order still names the branches): the record says why.
    biaxial = biaxial_medium(1.5, 1.6, 1.7)
    oblique = CrystalOrientation.from_wave_normal(0.7, 0.3)
    problem, _ = assemble_crystal(
        GRID,
        PlaneWaveGrid(),
        biaxial,
        oblique,
        np.zeros((1, 2, GRID.n_omega), complex),
        frame=CrystalFrame.branch("slow", wavelength=1.03e-6),
        thresholds=crystal_case("plane_wave").thresholds,
        controller=PIController(rtol=1e-8, atol=1e-14),
        save_planes=[1e-4],
        dz_max=1e-4,
        dz_init=1e-5,
    )
    tables = crystal_tables_of(problem.route)
    assert tables is not None
    record = crystal_record(
        problem,
        tables,
        medium=biaxial,
        orientation=oblique,
        space=PlaneWaveGrid(),
        feedback_omega=None,
        mask_warning=None,
    )
    labels = record["label_rule"]
    assert isinstance(labels, dict)
    assert labels["family"] is labels["direction"] is labels["labels"] is None
    assert "off a principal plane" in str(labels["refused"])
    assert record["mask_warning"] is None


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"mask_warning": 0.0}, "mask_warning must be finite and positive"),
        ({"mask_warning": math.nan}, "mask_warning must be finite and positive"),
        ({"mask_warning": True}, "mask_warning must be finite and positive"),
        ({"feedback_omega": -1.0}, "feedback_omega must be finite and positive"),
        ({"space": FreeGrid(300e-6, 16, 300e-6, 8)}, "not the grid the tables'"),
    ],
)
def test_crystal_record_refuses_by_name(change, match):
    with pytest.raises(DriverError, match=match):
        _record("line", **change)


def test_crystal_record_refuses_another_problem_s_tables():
    problem, _ = make_crystal_problem("line")
    other, _ = make_crystal_problem("cartesian")
    tables = crystal_tables_of(other.route)
    assert tables is not None
    with pytest.raises(DriverError, match="tables the problem's route carries"):
        crystal_record(
            problem,
            tables,
            medium=MEDIUM,
            orientation=ORIENTATION,
            space=crystal_case("line").space,
            feedback_omega=None,
            mask_warning=None,
        )


def test_crystal_file_attributes_are_self_describing(tmp_path):
    # Read with h5py alone, not through solprop: the attributes and every dataset of
    # the crystal group carry their units and meaning.
    path = tmp_path / "crystal.h5"
    metadata = _metadata("line")
    with HDF5Output(path) as handler:
        handler.open(metadata)
    datasets: dict[str, Any] = {}
    with h5py.File(path, "r") as file:
        attributes = dict(file.attrs)
        group = file["crystal"]
        assert isinstance(group, h5py.Group)
        assert str(group.attrs["description"])

        def visit(name: str, item: object) -> None:
            if isinstance(item, h5py.Group):
                assert str(item.attrs["description"]), name
            else:
                assert isinstance(item, h5py.Dataset)
                datasets[name] = (
                    str(item.attrs["units"]),
                    str(item.attrs["description"]),
                    item.shape,
                )

        group.visititems(visit)
        field_map = np.asarray(group["field_map"])
        # None is an empty dataset: of strings for a text entry, float64 otherwise.
        for name, string in (
            ("longitudinal_feedback_refused", True),
            ("label_rule/refused", True),
            ("medium/chi3_source", True),
            ("medium/chi3", False),
        ):
            empty = group[name]
            assert isinstance(empty, h5py.Dataset)
            assert empty.shape is None, name
            assert (h5py.check_string_dtype(empty.dtype) is not None) is string, name
    assert attributes["simulation_kind"] == "crystal"
    assert attributes["field_units"] == "V/m"
    assert attributes["field_convention"] == (
        "equal-flux branch amplitudes in V/m, optics convention: (-1)^k times the "
        "conjugate of the kernel's DFT samples, k the frequency bin; column c holds "
        "the physical transverse wavevector q_c"
    )
    assert attributes["transverse_spectral_axis"] == (
        "physical q_x, q_y of the column (x fastest; the kernel grid's wavenumber "
        "axes are -q), then branch (slow, fast)"
    )
    assert attributes["transverse_measure"] == "per_unit_width"
    assert attributes["schema_version"] == 4
    for name in (
        "field_map",
        "admitted",
        "k_z",
        "principal_permittivity",
        "omega_active",
        "rotation",
        "thresholds/cutoff_fraction",
        "thresholds/product_margin",
        "label_rule/labels",
        "frame/label",
        "frame/wavelength",
        "mask_warning",
        "medium/d_lab",
        "longitudinal_feedback_n2",
        "synthesis/omega",
        "synthesis/n_t",
        "synthesis/dt",
        "synthesis/t_first",
        "synthesis/t_origin",
        "synthesis/x",
        "synthesis/y",
        "synthesis/recipe",
    ):
        assert name in datasets, name
    for name, (units, description, _) in datasets.items():
        assert units, name
        assert description, name
    assert datasets["field_map"][0] == "1"
    assert datasets["k_z"][0] == "rad/m"
    assert datasets["column_weight"][0] == "m"
    assert datasets["medium/d_lab"][0] == "m/V"
    # SEP 8 section 4.10: the Kerr coefficient's entry names the model, its
    # convention and that it is an approximation, also when the run has none.
    assert datasets["medium/chi3"][:2] == (
        "m^2/V^2",
        "the coefficient of the isotropic, instantaneous Kerr term "
        "P = eps0 chi3 (E.E) E on the real three-component field, an approximation "
        "to the crystal's anisotropic third-order response; empty for none",
    )
    assert datasets["synthesis/omega"][0] == "rad/s"
    assert datasets["synthesis/omega"][2] == (GRID.n_omega,)
    assert datasets["synthesis/dt"][0] == datasets["synthesis/t_first"][0] == "s"
    assert datasets["field_map"][2] == (16, 3, 2, GRID.n_omega)
    assert np.array_equal(field_map, np.asarray(metadata.crystal["field_map"]))  # type: ignore[index]


def test_crystal_file_holds_the_field_map_once(tmp_path):
    # 48 B per transverse-spectral sample, once per file: the group links the array
    # stored beside the record rather than copying it.
    path = tmp_path / "crystal.h5"
    with HDF5Output(path) as handler:
        handler.open(_metadata("cartesian"))
    with h5py.File(path, "r") as file:
        linked = file["crystal/field_map"]
        stored = [
            item
            for item in file["meta/arrays"].values()  # type: ignore[union-attr]
            if item.shape == linked.shape  # type: ignore[union-attr]
        ]
        assert len(stored) == 1
        assert stored[0].id == linked.id  # type: ignore[union-attr]
        assert linked.nbytes == 48 * 128 * GRID.n_omega  # type: ignore[union-attr]


def test_crystal_file_links_each_stored_array_to_one_entry(tmp_path, monkeypatch):
    # Two entries of equal bytes name one stored array; a link shares its attributes,
    # so the second entry gets a dataset of its own with its own description. With
    # the record-array limit lowered, the 128 column weights are stored beside the
    # record, and a transverse rate equal to them names the same array.
    monkeypatch.setattr(serialisation, "RECORD_ARRAY_LIMIT", 100)
    record = _record("cartesian")
    record["transverse_rate"] = np.array(record["column_weight"])
    path = tmp_path / "crystal.h5"
    with HDF5Output(path) as handler:
        handler.open(_metadata("cartesian", record))
    with h5py.File(path, "r") as file:
        weight = file["crystal/column_weight"]
        rate = file["crystal/transverse_rate"]
        assert isinstance(weight, h5py.Dataset)
        assert isinstance(rate, h5py.Dataset)
        assert weight.id != rate.id
        assert weight.attrs["units"] == "m^2"
        assert rate.attrs["units"] == "1/m"
        assert np.array_equal(weight[()], rate[()])


def test_crystal_file_replaces_its_group_with_a_forced_record(tmp_path):
    record = _record("plane_wave")
    path = tmp_path / "crystal.h5"
    with HDF5Output(path) as handler:
        handler.open(_metadata("plane_wave", record))
        handler.open(
            _metadata("plane_wave", record | {"gauge_rule": "another-rule-1"}),
            force=True,
        )
    with h5py.File(path, "r") as file:
        rule = file["crystal/gauge_rule"]
        assert isinstance(rule, h5py.Dataset)
        assert rule.asstr()[()] == "another-rule-1"


def test_crystal_file_refuses_an_undescribed_entry(tmp_path):
    record = _record("plane_wave") | {"unexplained": 1.0}
    with (
        HDF5Output(tmp_path / "crystal.h5") as handler,
        pytest.raises(OutputError, match="'unexplained' has no stated units"),
    ):
        handler.open(_metadata("plane_wave", record))


# ------------------------------------------------------------------ the kind and key


def test_a_printed_crystal_record_names_its_route():
    # SEP 8 section 5.6: the printed block says which crystal route made the file;
    # the rows are absent on every other route.
    # 1e-3 is a test value: SEP 8 Appendix E sets none yet.
    rows = dict(_metadata("line", _record("line", mask_warning=1e-3))._describe()[1])
    assert rows["crystal"] == (
        "line, 16 column(s) of two forward branches, per_unit_width"
    )
    assert rows["frame"] == "ordinary branch at 1.03 um"
    assert rows["gauge rule"] == GAUGE_RULE
    assert rows["mask warning"] == 1e-3
    example = example_crystal_output().metadata
    assert example is not None
    direct = dict(example._describe()[1])
    assert str(direct["frame"]).startswith("direct, group delay ")
    assert direct["mask warning"] == "none stated"
    assert "crystal" not in dict(_example_metadata()._describe()[1])
    # A record without its arrays or frame still prints.
    bare = dict(_crystal_rows({"kind": "line", "transverse_measure": "per_unit_width"}))
    assert str(bare["crystal"]).startswith("line, unknown column(s)")
    assert bare["frame"] == "none"


def test_crystal_record_requires_kind():
    # A crystal run carries its record and no spatial one; any other kind carries none.
    example = _example_metadata()
    with pytest.raises(OutputError, match="requires its crystal record"):
        dataclasses.replace(example, simulation_kind="crystal")
    with pytest.raises(OutputError, match="simulation_kind is 'free'"):
        dataclasses.replace(
            example,
            simulation_kind="free",
            spatial={"geometry": "free", "flux_model": "scalar-axial-admittance"},
            crystal={"kind": "line"},
        )
    with pytest.raises(OutputError, match="kind must be one of"):
        dataclasses.replace(example, simulation_kind="crystal", crystal={"kind": "x"})
    with pytest.raises(OutputError, match="has no spatial record"):
        dataclasses.replace(
            example,
            simulation_kind="crystal",
            crystal={"kind": "line"},
            spatial={"geometry": "free", "flux_model": "scalar-axial-admittance"},
        )


def test_transverse_measure_per_unit_area_only_on_crystal():
    example = _example_metadata()
    plane = dataclasses.replace(
        example, simulation_kind="crystal", crystal={"kind": "plane_wave"}
    )
    assert plane.transverse_measure == "per_unit_area"
    claimed = dataclasses.replace(
        example, configuration={"transverse_measure": "per_unit_area"}
    )
    with pytest.raises(OutputError, match="'per_unit_area' on a plane-wave crystal"):
        _ = claimed.transverse_measure
    line = dataclasses.replace(
        claimed, simulation_kind="crystal", crystal={"kind": "line"}
    )
    with pytest.raises(OutputError, match="'per_unit_area' on a plane-wave crystal"):
        _ = line.transverse_measure


@pytest.mark.parametrize(
    ("kind", "measure"),
    [
        ("plane_wave", "per_unit_area"),
        ("line", "per_unit_width"),
        ("cartesian", "area"),
    ],
)
def test_crystal_record_power_convention_and_measure(kind, measure):
    metadata = _metadata(kind)
    assert metadata.simulation_kind == "crystal"
    assert metadata.spatial is None
    assert metadata.power_convention == "equal-flux"
    assert metadata.hashed()["power_convention"] == "equal-flux"
    assert metadata.transverse_measure == measure
    assert metadata.crystal is not None
    assert metadata.crystal["transverse_measure"] == measure
    free = dataclasses.replace(
        _example_metadata(),
        simulation_kind="free",
        spatial={"geometry": "free", "flux_model": "scalar-axial-admittance"},
    )
    assert free.power_convention == "poynting"


def _unchanged_records() -> dict[str, RunMetadata]:
    """The example record and a free one, with every unhashed volatile entry fixed."""
    base = dataclasses.replace(
        _example_metadata(), created="2026-01-01T00:00:00+00:00", versions={}, git=None
    )
    free = dataclasses.replace(
        base,
        simulation_kind="free",
        spatial={"geometry": "free", "flux_model": "scalar-axial-admittance"},
    )
    return {"example": base, "free": free}


# Digests written from main at 369467e3 under output schema 3, before schema 4: of the
# hashed part and of the stored record, each without its schema_version entry, and the
# resume key with schema_version 3, which was the record's whole key then.
_BEFORE = {
    "example": (
        "ca8a63bf704932aef190dff504ed225d5293f457b4cebe9f7fb31fe4dc465f46",
        "8cebb74a565ae72b1c1a1327a7162e2c245ec5a9e243b1faf2d6427829ab608b",
        "d66bc3f0fb7fc5e0102923bf067ab7ee3c5f455d0ac84a61cdea283d99afa612",
    ),
    "free": (
        "93f0c1070f210ca3573653d763e6ba3949422087f56a7a291b0b570bec2c90db",
        "b356df976baa0256d7ab0e168856e8b899e52d88c1ede3b53e0f0371035a8da6",
        "6a8d6d14dec9eff19747d06217f4e77f3b3475925c7c216a3f8f95fc6324b017",
    ),
}


@pytest.mark.parametrize("name", ["example", "free"])
def test_non_crystal_record_and_hash_unchanged(name):
    # The schema number is the one change of every other kind's record and key.
    record = _unchanged_records()[name]
    hashed = record.hashed()
    stored = json.loads(record.to_json())
    assert "crystal" not in hashed
    assert "crystal" not in stored
    assert hashed.pop("schema_version") == stored.pop("schema_version") == 4
    as_schema_3 = record.hashed() | {"schema_version": 3}
    assert (
        canonical_digest(hashed),
        canonical_digest(stored),
        canonical_digest(as_schema_3),
    ) == _BEFORE[name]
    # A stored record without the entry reads it as None, and digests as written.
    back = RunMetadata.from_json(record.to_json())
    assert back.crystal is None
    assert back.configuration_hash() == record.configuration_hash()
