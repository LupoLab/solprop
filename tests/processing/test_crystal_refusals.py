# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Every reader of an output handler refuses a crystal file but the crystal readers.

SEP 8 section 5.6: a crystal file's column axis holds equal-flux branch amplitudes in
V/m per transverse column, which no reader of modal or spatial columns interprets.
The readers are enumerated, not listed by hand: every public callable of
:mod:`solprop.processing` and :mod:`solprop.plotting` whose first parameter is
annotated as an output handler, ``Output``, ``Output | None`` or
``Sequence[Output]``, matched on the resolved type. Each refuses a crystal file by
name, pointing to :mod:`solprop.processing.crystal`, or is one of the readers a
crystal file admits; a new reader without a row here fails the test.
"""

import collections.abc
import importlib
import inspect
import pkgutil
import types
import typing
from collections.abc import Callable, Mapping

import pytest

import solprop.plotting
import solprop.processing
from compressor_reference import MALITSON_SILICA
from modal_provider_cases import general_grid, general_guide
from processing.test_crystal_exit import _output
from solprop.crystal import Face
from solprop.exceptions import OutputError
from solprop.optics import (
    GratingPair,
    PrismGeometry,
    PrismPair,
    brewster_angle,
    brewster_apex,
    littrow_angle,
)
from solprop.output import MemoryOutput
from solprop.output.capability import CRYSTAL_READERS
from solprop.output.store import Output
from solprop.processing._examples import example_crystal_output, example_output
from solprop.processing.axes import refuse_crystal
from solprop.spatial import SpatialMedium

READERS_AT_LEAST = 67
"""The enumerated readers when the crystal readers arrived: 62 others and five."""

REASONS: Mapping[str, tuple[str, str]] = {
    "plot_stats": (
        "plots statistics in the units of modal and spatial runs",
        "solprop.processing.crystal.crystal_statistic(output, name)",
    ),
    "per_width": (
        "gives the units of a modal or spatial run's transverse integrals",
        "per_unit_area on the plane wave",
    ),
    "transverse_units": (
        "gives the units of a modal or spatial run's transverse integrals",
        "per_unit_area on the plane wave",
    ),
    "field_modes": ("reads a modal run's modes or channels", "branch_amplitudes"),
    "mode_labels": ("reads a modal run's modes or channels", "branch_amplitudes"),
    "channel_labels": ("reads a modal run's modes or channels", "branch_amplitudes"),
    "get_power_weight": ("reads a modal run's modes or channels", "branch_amplitudes"),
    "species_ionisation": (
        "reads a gas's species and their ionisation",
        "a crystal run has no gas",
    ),
    "species_ionisation_energy": (
        "reads a gas's species and their ionisation",
        "a crystal run has no gas",
    ),
    "absorbed_spectral_energy": (
        "reads a gas's species and their ionisation",
        "a crystal run has no gas",
    ),
    "spatial_grid_of": (
        "rebuilds a spatial run's transverse grid",
        "solprop.processing.crystal",
    ),
    "default_spec_range": (
        "sets the spectral range of the plots of modal and spatial columns",
        "solprop.processing.crystal",
    ),
}
"""The readers that read no columns: what each refusal says it reads, and the way on.

Every other refusing reader reads modal or spatial columns and says so, pointing to
:mod:`solprop.processing.crystal`.
"""


def _is_handler(annotation: object) -> bool:
    """Whether an annotation is an output handler, optional or a sequence of them."""
    if annotation is Output:
        return True
    origin, arguments = typing.get_origin(annotation), typing.get_args(annotation)
    if origin in (typing.Union, types.UnionType):
        return any(_is_handler(each) for each in arguments if each is not type(None))
    if origin is collections.abc.Sequence:
        return arguments == (Output,)
    return False


def _readers() -> dict[str, Callable[..., object]]:
    """Every public reader of an output handler, by name, once each."""
    found: dict[str, Callable[..., object]] = {}
    for package in (solprop.processing, solprop.plotting):
        for module in pkgutil.iter_modules(package.__path__):
            if module.name.startswith("_"):
                continue
            loaded = importlib.import_module(f"{package.__name__}.{module.name}")
            for name in getattr(loaded, "__all__", ()):
                if name == "refuse_crystal":
                    continue  # the refusal every reader calls, not a reader
                value = getattr(loaded, name)
                if not inspect.isfunction(value):
                    continue
                parameters = list(inspect.signature(value).parameters)
                if not parameters:
                    continue
                hints = typing.get_type_hints(value)
                if _is_handler(hints.get(parameters[0])):
                    assert found.get(name, value) is value, name
                    found[name] = value
    return found


def _grating() -> GratingPair:
    return GratingPair(600e3, 4e-4, littrow_angle(600e3, 800e-9), 800e-9)


def _prisms() -> PrismPair:
    geometry = PrismGeometry(
        0.6,
        0.015,
        0.003,
        brewster_apex(MALITSON_SILICA, 800e-9),
        brewster_angle(MALITSON_SILICA, 800e-9),
    )
    return PrismPair(MALITSON_SILICA, geometry, 800e-9)


def _arguments() -> Mapping[str, tuple[tuple[object, ...], dict[str, object]]]:
    """Each refused reader's arguments beyond the handler: valid, the least it takes."""
    guide: dict[str, object] = {"guide": general_guide(grid=general_grid())}
    none: tuple[tuple[object, ...], dict[str, object]] = ((), {})
    return {
        # plotting
        "default_spec_range": (("wavelength",), {}),
        "plot_energy": none,
        "prop_2d": none,
        "spec_1d": none,
        "time_1d": none,
        "spectrogram": none,
        "plot_stats": none,
        "field_modes": none,
        "mode_labels": ((2,), {}),
        "per_width": none,
        # processing.axes
        "spatial_grid_of": none,
        "transverse_units": none,
        # processing.beams
        "far_field": none,
        "fluence_along": none,
        "on_axis_power": none,
        "on_axis_spectra": none,
        "on_axis_spectrogram": none,
        "radial_intensity": none,
        "radial_spectrum": none,
        # processing.coherence: a sequence of handlers
        "g12_of": none,
        # processing.compression
        "apply_transfer": ((_grating(),), {}),
        "compress_gratings": (
            (),
            {"pair": _grating(), "separation_range": (0.0, 1e-3)},
        ),
        "compress_material": ((), {"medium": "silica", "thickness_range": (0.0, 1e-3)}),
        "compress_mirrors": ((), {"mirror": "a mirror", "max_reflections": 2}),
        "compress_prisms": ((), {"pair": _prisms()}),
        "compress_taylor": none,
        "optimise_cep": none,
        "transform_limit": none,
        # processing.fields
        "get_field": none,
        "get_phase": none,
        "get_power": none,
        "get_spectral_density": none,
        "get_spectrogram": none,
        "get_spectrum": none,
        # processing.mixtures
        "absorbed_spectral_energy": none,
        "get_power_weight": none,
        "node_fluence": none,
        "species_ionisation": none,
        "species_ionisation_energy": none,
        # processing.modal
        "channel_labels": none,
        "coordinate_intensity": ((), guide),
        "electric_field": ((), guide),
        "instantaneous_flux": ((), guide),
        "magnetic_field": ((), guide),
        "mode_amplitudes": ((), guide),
        "physical_energy": none,
        "plane_nodes": ((), guide),
        "reconstructed_flux": ((), guide),
        "reference_tables": ((), guide),
        # processing.planes
        "fluence_map": none,
        # processing.time
        "arrival_time": none,
        "coherence_time": none,
        "energy": none,
        "field_autocorrelation": none,
        "fwhm_f": none,
        "fwhm_t": none,
        "intensity_autocorrelation": none,
        "peak_power": none,
        "time_bandwidth": none,
    }


AIR = Face(SpatialMedium(), "fresnel")
"""An exit face into vacuum."""


ADMITTED: Mapping[str, tuple[tuple[object, ...], dict[str, object]]] = {
    "grid_of": ((), {}),
    "nearest_plane": ((0.0,), {}),
    "layout": ((), {}),
    "crystal_field_map": ((), {}),
    "rebuilt_field_map": ((), {}),
    "laboratory_field": ((0.0,), {}),
    "branch_amplitudes": ((0.0,), {}),
    "crystal_statistic": (("energy",), {}),
    "crystal_exit": ((AIR,), {}),
    "field_plane": ((), {"exit": AIR}),
}
"""The readers a crystal file admits, with the least arguments each takes."""

FIELD_PLANES = frozenset({"crystal_exit", "field_plane"})
"""The admitted readers that need a transverse grid, so no plane-wave file."""


@pytest.fixture(scope="module")
def crystal_output():
    """A crystal run's handler: a plane wave's record and its entrance plane."""
    return example_crystal_output()


@pytest.fixture(scope="module")
def line_output():
    """A crystal run on a line grid."""
    return _output("line")


def test_every_reader_refuses_a_crystal_file(crystal_output, line_output):
    # SEP 8 section 5.6: every reader of an output handler but the crystal file's own
    # refuses it by name, pointing to the crystal readers; the table covers every
    # enumerated reader and no other.
    readers = _readers()
    assert len(readers) >= READERS_AT_LEAST
    arguments = _arguments()
    assert set(ADMITTED) == CRYSTAL_READERS
    assert set(readers) == set(arguments) | set(ADMITTED)
    assert not set(arguments) & set(ADMITTED)
    assert set(REASONS) <= set(arguments)
    for name, (positional, keywords) in arguments.items():
        handler = [crystal_output] if name == "g12_of" else crystal_output
        with pytest.raises(OutputError) as refused:
            readers[name](handler, *positional, **keywords)
        message = str(refused.value)
        reason, way = REASONS.get(
            name, ("reads modal or spatial columns", "solprop.processing.crystal")
        )
        assert message.startswith(f"{name} {reason}"), message
        assert way in message, message
    for name, (positional, keywords) in ADMITTED.items():
        handler = line_output if name in FIELD_PLANES else crystal_output
        readers[name](handler, *positional, **keywords)


def test_every_reader_refuses_a_crystal_file_among_others(crystal_output):
    # The coherence of several runs refuses a crystal file wherever it stands.
    readers = _readers()
    with pytest.raises(OutputError, match=r"^g12_of reads modal or spatial columns"):
        readers["g12_of"]([example_output(), crystal_output])


def test_crystal_refusal_passes_what_is_not_a_crystal_file(crystal_output):
    # The refusal reads only a crystal record: no handler, a handler without a
    # record, a file of another kind and a reader a crystal file admits all pass.
    refuse_crystal(None, "compress_taylor")
    refuse_crystal(MemoryOutput(), "get_field")
    refuse_crystal([example_output()], "g12_of")
    refuse_crystal(crystal_output, "grid_of")
