# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Post-processing of saved runs, in the optics convention and in SI units.

Every reader takes an :class:`solprop.output.store.Output` -- a memory handler or an
HDF5 file, through the same accessors -- and nothing here touches a backend or applies a
window the call did not ask for. The package re-exports the public names of:

- :mod:`~solprop.processing.axes` (axes and layout rebuilt from the grid record),
  :mod:`~solprop.processing.fields` (fields, spectra, densities, spectrograms),
  :mod:`~solprop.processing.time` (pulse metrics), :mod:`~solprop.processing.spectra`
  (instrument resolution and bandpass windows) and :mod:`~solprop.processing.coherence`;
- :mod:`~solprop.processing.compression` (linear-optics compressors);
- :mod:`~solprop.processing.beams` (radial beams), :mod:`~solprop.processing.modal`
  (E and H of a general modal run), :mod:`~solprop.processing.mixtures` (populations
  and deposition), :mod:`~solprop.processing.planes` and
  :mod:`~solprop.processing.plane_file` (one plane, for a map or another run);
- :mod:`~solprop.processing.crystal` (a χ⁽²⁾ crystal run's file, SEP 8);
- :mod:`~solprop.processing.scans` (scan reductions and the scan reader).

The manual page is ``docs/guide/results/processing.md``.
"""

from solprop.processing._examples import example_output
from solprop.processing.axes import (
    BANDS,
    SPECTRAL_AXES,
    Band,
    ModeSelection,
    SpectralAxis,
    TransverseUnits,
    band_mask,
    grid_from_record,
    grid_of,
    layout,
    spatial_grid_of,
    spectral_axis,
    spectral_order,
    transverse_units,
)
from solprop.processing.beams import (
    far_field,
    fluence_along,
    on_axis_power,
    on_axis_spectra,
    on_axis_spectrogram,
    radial_intensity,
    radial_spectrum,
)
from solprop.processing.coherence import band_coherence, g12, g12_of, spectral_bands
from solprop.processing.compression import (
    CepOptimum,
    Compression,
    apply_transfer,
    compress_gratings,
    compress_material,
    compress_mirrors,
    compress_prisms,
    compress_taylor,
    optimise_cep,
    transform_limit,
)
from solprop.processing.crystal import (
    branch_amplitudes,
    crystal_field_map,
    crystal_statistic,
    laboratory_field,
    rebuilt_field_map,
    requested_frame_wavelength,
)
from solprop.processing.fields import (
    FIELD_KINDS,
    NOISE_FLOORS,
    FieldKind,
    NoiseFloor,
    field_spectrogram,
    get_field,
    get_phase,
    get_power,
    get_spectral_density,
    get_spectrogram,
    get_spectrum,
    nearest_plane,
    real_field_oversampling,
    time_axis,
)
from solprop.processing.mixtures import (
    absorbed_spectral_energy,
    get_power_weight,
    node_fluence,
    species_ionisation,
    species_ionisation_energy,
)
from solprop.processing.modal import (
    channel_amplitudes,
    channel_labels,
    coordinate_intensity,
    electric_field,
    instantaneous_flux,
    magnetic_field,
    mode_amplitudes,
    physical_energy,
    reconstructed_flux,
)
from solprop.processing.plane_file import (
    PLANE_FILE_SCHEMA,
    load_field_plane,
    save_field_plane,
)
from solprop.processing.planes import (
    PLANE_TOLERANCE,
    FluenceMap,
    field_plane,
    fluence_map,
)
from solprop.processing.spectra import (
    DEFAULT_BANDPASS_BINS,
    DEFAULT_BANDPASS_FRACTION,
    Passband,
    bandpass,
    specres,
)
from solprop.processing.time import (
    ARRIVAL_METHODS,
    ArrivalMethod,
    arrival_time,
    coherence_time,
    energy,
    field_autocorrelation,
    fwhm,
    fwhm_f,
    fwhm_t,
    half_max_range,
    intensity_autocorrelation,
    moment,
    peak_power,
    time_bandwidth,
)

__all__ = [
    "ARRIVAL_METHODS",
    "BANDS",
    "DEFAULT_BANDPASS_BINS",
    "DEFAULT_BANDPASS_FRACTION",
    "FIELD_KINDS",
    "NOISE_FLOORS",
    "PLANE_FILE_SCHEMA",
    "PLANE_TOLERANCE",
    "SPECTRAL_AXES",
    "ArrivalMethod",
    "Band",
    "CepOptimum",
    "Compression",
    "FieldKind",
    "FluenceMap",
    "ModeSelection",
    "NoiseFloor",
    "Passband",
    "SpectralAxis",
    "TransverseUnits",
    "absorbed_spectral_energy",
    "apply_transfer",
    "arrival_time",
    "band_coherence",
    "band_mask",
    "bandpass",
    "branch_amplitudes",
    "channel_amplitudes",
    "channel_labels",
    "coherence_time",
    "compress_gratings",
    "compress_material",
    "compress_mirrors",
    "compress_prisms",
    "compress_taylor",
    "coordinate_intensity",
    "crystal_field_map",
    "crystal_statistic",
    "electric_field",
    "energy",
    "example_output",
    "far_field",
    "field_autocorrelation",
    "field_plane",
    "field_spectrogram",
    "fluence_along",
    "fluence_map",
    "fwhm",
    "fwhm_f",
    "fwhm_t",
    "g12",
    "g12_of",
    "get_field",
    "get_phase",
    "get_power",
    "get_power_weight",
    "get_spectral_density",
    "get_spectrogram",
    "get_spectrum",
    "grid_from_record",
    "grid_of",
    "half_max_range",
    "instantaneous_flux",
    "intensity_autocorrelation",
    "laboratory_field",
    "layout",
    "load_field_plane",
    "magnetic_field",
    "mode_amplitudes",
    "moment",
    "nearest_plane",
    "node_fluence",
    "on_axis_power",
    "on_axis_spectra",
    "on_axis_spectrogram",
    "optimise_cep",
    "peak_power",
    "physical_energy",
    "radial_intensity",
    "radial_spectrum",
    "real_field_oversampling",
    "rebuilt_field_map",
    "reconstructed_flux",
    "requested_frame_wavelength",
    "save_field_plane",
    "spatial_grid_of",
    "species_ionisation",
    "species_ionisation_energy",
    "specres",
    "spectral_axis",
    "spectral_bands",
    "spectral_order",
    "time_axis",
    "time_bandwidth",
    "transform_limit",
    "transverse_units",
]
