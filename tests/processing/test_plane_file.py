# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""A field plane's file form: every part comes back, and a loaded plane couples."""

import dataclasses
import json

import h5py
import numpy as np
import pytest

from processing.test_planes import capillary, general_simulation_and_output, spatial
from runtime_types import unchecked
from solprop.constants import C
from solprop.coupling import (
    CouplingModel,
    FieldPlane,
    FreeSpace,
    PlaneBasis,
    PlaneGeometry,
    PlaneKind,
    PlaneMetric,
    PlaneReference,
    basis_identity,
    couple,
    transport,
)
from solprop.exceptions import CouplingError, OutputError, ProcessingError
from solprop.fourier import spectrum_to_optics
from solprop.grid import EnvelopeGrid, FreeGrid, LineGrid, RadialGrid
from solprop.output.hdf5 import open_file
from solprop.processing import (
    PLANE_FILE_SCHEMA,
    field_plane,
    load_field_plane,
    plane_file,
    save_field_plane,
)
from solprop.processing.plane_file import _plain
from solprop.profiles import PressureGradient
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.spatial import SpatialMedium
from translate.test_crystal_external import _stepped

pytestmark = [
    pytest.mark.filterwarnings("ignore::solprop.exceptions.BoundaryWarning"),
    pytest.mark.filterwarnings("ignore::solprop.exceptions.MaterialRangeWarning"),
]


def round_trip(plane: FieldPlane, tmp_path) -> FieldPlane:
    path = tmp_path / "plane.h5"
    save_field_plane(plane, path)
    return load_field_plane(path)


def equal(first: object, second: object) -> bool:
    """Compare two parts: arrays exactly, dataclasses field by field.

    The file's contract is lossless, so the comparison is a structural one.
    """
    if first is None or second is None:
        return first is second
    if isinstance(first, np.ndarray):
        return np.array_equal(first, np.asarray(second))
    if dataclasses.is_dataclass(first):
        return all(
            equal(getattr(first, field.name), getattr(second, field.name))
            for field in dataclasses.fields(first)
            if field.name not in ("identity", "_norms")
            or isinstance(getattr(first, field.name), str)
        )
    if isinstance(first, tuple | list):
        return len(first) == len(second) and all(  # type: ignore[arg-type]
            equal(a, b)
            for a, b in zip(first, second, strict=True)  # type: ignore[arg-type]
        )
    return first == second


def assert_same_plane(loaded: FieldPlane, plane: FieldPlane) -> None:
    """Assert every part but the grid object, which is rebuilt, came back."""
    assert np.array_equal(loaded.samples, plane.samples)
    assert np.array_equal(loaded.grid.omega, plane.grid.omega)
    assert np.array_equal(loaded.grid.t, plane.grid.t)
    assert loaded.grid.kind == plane.grid.kind
    assert loaded.grid.omega0 == plane.grid.omega0
    for name in (
        "kind",
        "units",
        "exterior",
        "reference",
        "geometry",
        "provenance",
        "analytic",
    ):
        assert getattr(loaded, name) == getattr(plane, name), name
    assert loaded.basis.identity == plane.basis.identity
    assert loaded.basis.labels == plane.basis.labels
    assert type(loaded.basis.space) is type(plane.basis.space)
    assert equal(loaded.metric, plane.metric)
    assert equal(loaded.nodal, plane.nodal)
    assert equal(loaded.profiles, plane.profiles)
    assert loaded.medium is None


def test_a_modal_plane_comes_back_whole(tmp_path):
    output = capillary().run(progress="none")
    plane = field_plane(output)
    loaded = round_trip(plane, tmp_path)
    assert_same_plane(loaded, plane)
    # Read without its source, a script's plane has no basis identity, and keeps none.
    assert plane.basis.identity is None and loaded.basis.identity is None


def test_a_modal_plane_with_its_profiles_comes_back_whole(tmp_path):
    simulation = capillary()
    plane = field_plane(simulation.run(progress="none"), source=simulation)
    assert plane.profiles is not None
    loaded = round_trip(plane, tmp_path)
    assert_same_plane(loaded, plane)
    assert loaded.profiles is not None
    assert loaded.profiles.identity == plane.profiles.identity


@pytest.mark.parametrize(
    "space",
    [RadialGrid(6e-4, 32), FreeGrid(6e-4, 24, 5e-4, 16), LineGrid(4e-4, 32)],
    ids=["radial", "cartesian", "line"],
)
def test_a_spatial_plane_comes_back_whole(space, tmp_path):
    plane = field_plane(spatial(space).run(progress="none"))
    loaded = round_trip(plane, tmp_path)
    assert_same_plane(loaded, plane)
    # The energy is a function of the stored parts: a structural check, to the bit.
    assert loaded.energy() == plane.energy()


def test_a_plane_read_from_a_file_saves_as_it_read(tmp_path):
    source = tmp_path / "run.h5"
    spatial(RadialGrid(6e-4, 32)).run(source, progress="none")
    plane = field_plane(open_file(source))
    assert_same_plane(round_trip(plane, tmp_path), plane)


def test_a_gradient_plane_keeps_its_certificate_through_two_saves(tmp_path):
    gradient = PressureGradient.two_point(1.0, 1.2, 2e-3)
    plane = field_plane(spatial(RadialGrid(6e-4, 32), gradient).run(progress="none"))
    assert plane.certificate is not None
    first = tmp_path / "first"
    first.mkdir()
    loaded = round_trip(plane, first)
    assert loaded.certificate is not None
    again = round_trip(loaded, tmp_path)
    assert again.certificate is not None
    assert again.certificate.identity == loaded.certificate.identity
    assert again.certificate.field_error == plane.certificate.field_error
    assert again.certificate.z_span == plane.certificate.z_span
    assert np.array_equal(again.certificate.support, plane.certificate.support)
    assert again.certificate.accuracy == plane.certificate.accuracy


def test_a_general_plane_keeps_its_nodal_fields(tmp_path):
    simulation, output = general_simulation_and_output()
    plane = field_plane(output, source=simulation)
    assert plane.nodal is not None
    assert_same_plane(round_trip(plane, tmp_path), plane)


def test_a_dense_metric_comes_back(tmp_path):
    plane = _bare_plane()
    n_omega = plane.grid.n_omega
    matrix = np.ones((1, 1, n_omega), dtype=complex)
    for name, covered in (("stated", None), ("guide", plane.grid.active_mask[None])):
        dense = PlaneMetric("dense", matrix=matrix, covered=covered)
        with_dense = dataclasses.replace(plane, metric=dense)
        folder = tmp_path / name
        folder.mkdir()
        assert_same_plane(round_trip(with_dense, folder), with_dense)


def test_an_older_file_s_gram_is_read_as_a_guide_s(tmp_path):
    # Written before a Gram recorded where it was evaluated: the identity's row is a
    # filling, unless a channel has it in every bin.
    plane = _bare_plane()
    n_omega = plane.grid.n_omega
    samples = np.repeat(plane.samples, 2, axis=0)
    band = plane.grid.active_mask
    overlapping = np.repeat(np.eye(2, dtype=complex)[:, :, None], n_omega, axis=2)
    stated = overlapping.copy()
    overlapping[0, 1, band] = overlapping[1, 0, band] = 0.1
    for name, matrix, expected in (
        ("guide", overlapping, np.repeat(band[None], 2, axis=0)),
        ("stated", stated, None),
    ):
        metric = PlaneMetric("dense", matrix=matrix)
        path = tmp_path / name
        save_field_plane(
            dataclasses.replace(plane, samples=samples, metric=metric), path
        )
        with h5py.File(path, "r+") as file:
            group = file["metric"]
            scalars = json.loads(str(group.attrs["scalars"]))
            del scalars["covered"]
            group.attrs["scalars"] = json.dumps(scalars)
        assert equal(load_field_plane(path).metric.covered, expected)


def test_a_loaded_plane_launches_as_the_original_does(tmp_path):
    simulation = capillary()
    plane = field_plane(simulation.run(progress="none"), source=simulation)
    port = simulation.input_port()
    model = CouplingModel("same_basis")
    direct = couple(plane, port, model=model)
    loaded = couple(round_trip(plane, tmp_path), port, model=model)
    # Same bits in, same arithmetic: the identity model copies the coefficients.
    assert np.array_equal(direct.launch.samples, loaded.launch.samples)
    assert loaded.launch.origin == direct.launch.origin
    assert loaded.launch.provenance == direct.launch.provenance


def test_an_analytic_record_comes_back(tmp_path):
    grid = EnvelopeGrid.from_limits(1e-3, 800e-9, (700e-9, 900e-9), 300e-15)

    def beam(r, omega):
        spectral = np.exp(-(((omega - grid.omega0) * 20e-15) ** 2))
        return np.exp(-((r / 50e-6) ** 2))[:, None] * spectral[None, :]

    plane = FieldPlane.from_analytic(
        grid,
        PlaneGeometry(0.0),
        beam,
        space=RadialGrid(300e-6, 128),
        index=np.where(grid.omega > 0, 1.0, 0.0),
    )
    assert plane.analytic is not None
    assert_same_plane(round_trip(plane, tmp_path), plane)


def test_a_failed_save_leaves_no_file(tmp_path, monkeypatch):
    path = tmp_path / "plane.h5"
    plane = _bare_plane()

    def fail(*_):
        raise OSError("no space left")

    with monkeypatch.context() as patch:
        patch.setattr(plane_file, "_write", fail)
        with pytest.raises(OutputError, match="no space left"):
            save_field_plane(plane, path)
    assert not path.exists()
    save_field_plane(plane, path)
    before = path.read_bytes()
    with pytest.raises(OutputError, match="cannot create"):
        save_field_plane(plane, path)
    assert path.read_bytes() == before


AIR = SpatialMedium()


def _beam_plane(
    medium: SpatialMedium = AIR, space: RadialGrid | FreeGrid | None = None
) -> FieldPlane:
    """A pulse in a medium it holds, with its measure; radial by default."""
    grid = EnvelopeGrid.from_limits(1e-3, 800e-9, (600e-9, 1.2e-6), 200e-15)
    return FieldPlane.from_pulse(
        SpatialPulse(GaussianPulse(wavelength=800e-9, fwhm=30e-15, energy=1e-9), 1e-4),
        grid,
        PlaneGeometry(0.0),
        space=RadialGrid(6e-4, 32) if space is None else space,
        medium=medium,
    )


@pytest.mark.parametrize(
    "space", [RadialGrid(6e-4, 32), LineGrid(6e-4, 64)], ids=["radial", "line"]
)
@pytest.mark.parametrize("material", ["constant", "gas"])
def test_a_plane_is_transported_after_a_file_as_before_it(tmp_path, material, space):
    # The file leaves out the medium; the load takes it back and resolves the measure.
    medium = AIR if material == "constant" else SpatialMedium("Air", 1.0)
    plane = _beam_plane(medium, space)
    gap = [FreeSpace(0.02, medium)]
    path = tmp_path / "plane.h5"
    save_field_plane(plane, path)
    loaded = load_field_plane(path)
    assert type(loaded.basis.space) is type(space)
    assert loaded.medium is None and loaded.metric.flux is None
    assert loaded.energy() == plane.energy()
    with pytest.raises(CouplingError, match=r"load_field_plane\(path, medium="):
        transport(loaded, gap)
    whole = load_field_plane(path, medium=medium)
    assert whole.medium is medium and whole.metric.flux is not None
    assert equal(whole.metric.admittance, plane.metric.admittance)
    (far, _), (direct, _) = transport(whole, gap), transport(plane, gap)
    # The same numbers in, the same arithmetic: to the last bit.
    assert np.array_equal(far.samples, direct.samples)
    assert far.energy() == direct.energy()


def test_a_run_s_plane_takes_its_medium_from_a_file(tmp_path):
    # The run's file records its measure; the medium gives the same one.
    simulation = spatial(RadialGrid(6e-4, 32))
    medium = simulation.medium
    assert medium is not None
    output = simulation.run(progress="none")
    path = tmp_path / "plane.h5"
    save_field_plane(field_plane(output), path)
    loaded = load_field_plane(path, medium=medium)
    direct = field_plane(output, source=simulation)
    gap = [FreeSpace(0.02, medium)]
    np.testing.assert_array_equal(
        transport(loaded, gap)[0].samples, transport(direct, gap)[0].samples
    )


def test_a_medium_that_is_not_the_plane_s_is_refused(tmp_path):
    path = tmp_path / "plane.h5"
    save_field_plane(_beam_plane(), path)
    for index in (1.5, 1.0 + 1e-8):
        with pytest.raises(ProcessingError, match="not the medium this plane was"):
            load_field_plane(path, medium=SpatialMedium(material=index))
    # The agreement is of 1e-9, far above rounding.
    load_field_plane(path, medium=SpatialMedium(material=1.0 + 1e-10))
    # Beyond 1.2 um, where this pulse has no light, any index will do.
    load_field_plane(path, medium=_stepped(1.0 + 0j, 1.4 + 0j))
    with pytest.raises(ProcessingError, match=r"must be a SpatialMedium .* got str"):
        unchecked(load_field_plane)(path, medium="Air")


def test_a_medium_is_refused_for_a_faint_wave_near_grazing(tmp_path):
    # 9e-7 of the samples' squares, and 9e-4 of the energy: 1 / cos(theta) more.
    # The two media differ beyond 1.2 um alone, where the faint wave is.
    grid = EnvelopeGrid.from_limits(1e-3, 1.1e-6, (0.9e-6, 1.5e-6), 200e-15)
    normal, oblique = (
        int(np.argmin(np.abs(grid.omega - 2 * np.pi * C / one)))
        for one in (1.0e-6, 1.3e-6)
    )
    line = LineGrid(8 * np.pi * C / (grid.omega[oblique] * np.sqrt(1 - 1e-6)), 32)
    wave = np.exp(2j * np.pi * 8 * np.arange(32) / 32)
    samples = np.zeros((32, 2, grid.n_omega), complex)
    samples[:, 0, normal] = 1e6
    samples[:, 0, oblique] = 1e6 * np.sqrt(9e-7) * wave
    media = AIR, _stepped(1.0 + 0j, 1.4 + 0j)
    for number, (own, other) in enumerate((media, media[::-1])):
        plane = FieldPlane.from_samples(
            samples, grid, PlaneGeometry(0.0), exterior="zero", space=line, medium=own
        )
        path = tmp_path / f"{number}.h5"
        save_field_plane(plane, path)
        assert load_field_plane(path, medium=own).energy() == plane.energy()
        with pytest.raises(ProcessingError, match="not the medium this plane was"):
            load_field_plane(path, medium=other)


def test_a_plane_with_no_measure_takes_no_medium(tmp_path):
    modal = tmp_path / "modal.h5"
    save_field_plane(_bare_plane(), modal)
    with pytest.raises(ProcessingError, match=r"a modal plane with a.* 'identity' met"):
        load_field_plane(modal, medium=AIR)


def _bare_plane(kind: PlaneKind = "modal") -> FieldPlane:
    grid = EnvelopeGrid.from_limits(1e-3, 800e-9, (600e-9, 1.2e-6), 200e-15)
    pulse = GaussianPulse(wavelength=800e-9, fwhm=30e-15, energy=1e-9)
    return FieldPlane(
        kind,
        spectrum_to_optics(pulse.build(grid), kind=grid.kind),
        grid,
        "sqrt(W)",
        PlaneBasis(kind, basis_identity(kind, {"modes": ["one"]})),
        PlaneReference(0.0, 0.0),
        PlaneGeometry(0.0),
        PlaneMetric("identity"),
    )


def test_a_planar_plane_is_refused_by_name(tmp_path):
    with pytest.raises(ProcessingError, match="not exchanged"):
        save_field_plane(_bare_plane("planar"), tmp_path / "plane.h5")


def test_an_existing_file_is_not_replaced(tmp_path):
    path = tmp_path / "plane.h5"
    save_field_plane(_bare_plane(), path)
    before = path.read_bytes()
    with pytest.raises(OutputError, match="cannot create"):
        save_field_plane(_bare_plane(), path)
    assert path.read_bytes() == before


def test_a_file_that_is_not_a_plane_is_refused(tmp_path):
    missing = tmp_path / "missing.h5"
    with pytest.raises(OutputError, match="cannot read"):
        load_field_plane(missing)
    other = tmp_path / "other.h5"
    with h5py.File(other, "w") as file:
        file.create_dataset("samples", data=np.zeros(3))
    with pytest.raises(OutputError, match="not a field-plane file"):
        load_field_plane(other)
    text = tmp_path / "text.h5"
    text.write_text("not hdf5", encoding="utf-8")
    with pytest.raises(OutputError, match="cannot read"):
        load_field_plane(text)


def test_another_schema_is_refused_by_name(tmp_path):
    path = tmp_path / "plane.h5"
    save_field_plane(_bare_plane(), path)
    with h5py.File(path, "a") as file:
        file.attrs["field_plane_schema"] = PLANE_FILE_SCHEMA + 1
    with pytest.raises(OutputError, match=r"schema 3.*reads schemas 1 to 2"):
        load_field_plane(path)


@pytest.mark.parametrize("part", ["samples", "grid", "metric"])
def test_a_damaged_file_is_refused(tmp_path, part):
    path = tmp_path / "plane.h5"
    save_field_plane(_bare_plane(), path)
    with h5py.File(path, "a") as file:
        del file[part]
    with pytest.raises(OutputError, match="cannot read"):
        load_field_plane(path)


def test_damaged_scalars_are_refused(tmp_path):
    path = tmp_path / "plane.h5"
    save_field_plane(_bare_plane(), path)
    with h5py.File(path, "a") as file:
        file.attrs["scalars"] = "{not json"
    with pytest.raises(OutputError, match="cannot read"):
        load_field_plane(path)


@pytest.mark.parametrize("shift", [(1.8576e-4, -3e-5), (0.0, 0.0)])
def test_held_survives_a_file(tmp_path, shift):
    geometry = PlaneGeometry(0.1, origin=(1e-3, 0.0, 0.2), held=shift)
    plane = dataclasses.replace(_bare_plane(), geometry=geometry)
    path = tmp_path / "declared.h5"
    save_field_plane(plane, path)
    with h5py.File(path, "r") as file:
        # A release that knows of no held shift reads 1, and refuses 2.
        assert file.attrs["field_plane_schema"] == (2 if any(shift) else 1)
    # Lossless, as every part of the file: a structural check.
    assert round_trip(plane, tmp_path).geometry == geometry


def _drop_held(path) -> None:
    """Take the held shift's entry out of a plane file."""
    with h5py.File(path, "a") as file:
        attributes = file["geometry"].attrs
        scalars = json.loads(str(attributes["scalars"]))
        del scalars["held"]
        attributes["scalars"] = json.dumps(scalars)


def test_an_old_plane_file_has_no_held_shift(tmp_path):
    path = tmp_path / "plane.h5"
    plane = _bare_plane()
    save_field_plane(plane, path)
    _drop_held(path)  # as a release that knew of no held shift wrote it
    assert load_field_plane(path).geometry == plane.geometry
    assert load_field_plane(path).geometry.held == (0.0, 0.0)


def test_a_file_that_lost_its_held_shift_is_refused(tmp_path):
    # Schema 2 says that the plane holds one, so its absence is damage, not zero.
    path = tmp_path / "plane.h5"
    geometry = PlaneGeometry(0.0, held=(1.8576e-4, 0.0))
    save_field_plane(dataclasses.replace(_bare_plane(), geometry=geometry), path)
    _drop_held(path)
    with pytest.raises(OutputError, match=r"cannot read.*held"):
        load_field_plane(path)


def test_a_path_may_be_text(tmp_path):
    path = str(tmp_path / "plane.h5")
    save_field_plane(_bare_plane(), path)
    assert load_field_plane(path).kind == "modal"


def test_a_numpy_value_is_written_as_json_and_nothing_else_is():
    assert _plain(np.bool_(True)) is True
    assert _plain(np.arange(2)) == [0, 1]
    with pytest.raises(TypeError, match="object has no form"):
        _plain(object())
