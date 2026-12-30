# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Measure one free-space plane: the row the live run, the Overview and the Plane share.

A spatial run's columns are field samples, which the modal readers refuse; a plane is
measured instead with :mod:`solprop.spatial`'s functionals and the run's
``SpatialFlux``. Both the run's worker (:mod:`solprop.service.run`, from the plane
observer's view) and the kernel (:mod:`solprop.service.results`, from the file) call
:func:`beam_reading` here, so the live view and the results agree. Its three readings:

- the energy per bin over the grid's active band, on wavelength and on frequency (per
  bin, not a density, so either axis reads the same bins);
- the axial power through the plane (``spatial_power``), within a bandpass if given;
- the fluence across the beam's centre (``spatial_fluence``, :func:`across`): along r
  for a radial grid, x for a line, and the row nearest y = 0 for a Cartesian grid.

:func:`profile_row` puts the fluence profile into a row, and :func:`beam_slice` gives
the intensity across the centre against time. A radial, Cartesian or line beam's
dedicated pages, read only from a finished file, are
:mod:`solprop.service.radial_pages`.
"""

from collections.abc import Mapping

import numpy as np

from solprop.grid import FreeGrid, LineGrid, RadialGrid, TimeGrid
from solprop.processing.fields import time_axis
from solprop.processing.spectra import bandpass as spectral_window
from solprop.service.reduce import TIME_OVERSAMPLING, C
from solprop.spatial import (
    SpatialFlux,
    spatial_energy_spectrum,
    spatial_fluence,
    spatial_intensity,
    spatial_power,
)

__all__ = ["across", "beam_reading", "beam_slice", "profile_row"]


def across(space: object, values: np.ndarray) -> tuple[str, np.ndarray, np.ndarray]:
    """Return the nodes across a beam's centre, and values there.

    Parameters
    ----------
    space : solprop.grid.RadialGrid, LineGrid or FreeGrid
        The transverse grid.
    values : numpy.ndarray
        Values at its nodes, first axis in node order (``(n_nodes, ...)``).

    Returns
    -------
    tuple
        The axis's name (``"r"`` or ``"x"``), its coordinates (m) and the values on
        it: a Cartesian grid's row nearest y = 0.

    Raises
    ------
    TypeError
        For another transverse grid.
    """
    if isinstance(space, RadialGrid):
        return "r", np.asarray(space.r), values
    if isinstance(space, LineGrid):
        return "x", np.asarray(space.x), values
    if isinstance(space, FreeGrid):
        grid = values.reshape(space.n_y, space.n_x, *values.shape[1:])
        row = int(np.argmin(np.abs(np.asarray(space.y))))
        return "x", np.asarray(space.x), grid[row]
    msg = f"no profile across a {type(space).__name__}"
    raise TypeError(msg)


def _flux(grid: TimeGrid, space: object, medium: object, z: float) -> SpatialFlux:
    """Return the plane's measure: the run's grids and medium at the position.

    - ``z``: the plane's position, m.
    """
    return SpatialFlux.resolve(grid, space, medium, z=z)  # pyright: ignore[reportArgumentType]


def beam_reading(
    grid: TimeGrid,
    space: object,
    medium: object,
    z: float,
    stored: np.ndarray,
    *,
    bandpass: tuple[float, float] | None = None,
) -> dict[str, object]:
    """Measure one free-space plane.

    The spectrum and the power take the energy in one measure, the flux of each field
    component by itself, as the run's statistics do; without a bandpass they hold the
    same energy. The exact flux of a wave at an angle, with its axial field, is
    ``field_plane(...).spectral_energy()``.

    Parameters
    ----------
    grid : solprop.grid.TimeGrid
        The run's time grid.
    space : object
        Its transverse grid.
    medium : object
        Its medium.
    z : float
        The plane's position, m.
    stored : numpy.ndarray
        The plane's stored spectrum, ``(n_modes, n_pol, n_omega)``.
    bandpass : tuple of float or None, optional
        A wavelength band, m, the power is measured within.

    Returns
    -------
    dict
        ``spectra``, by axis (``"wavelength"``, ``"f"``), the bins' abscissae and
        energies (J, or J/m on a line) over the active band; ``t`` and ``power`` (W, or
        W/m on a line); and ``profile``, the fluence across the centre: ``axis``,
        ``x`` (m) and ``y`` (J/m^2).
    """
    flux = _flux(grid, space, medium, z)
    omega = np.asarray(grid.omega)
    active = np.asarray(grid.active_mask) & (omega > 0)
    frequency = omega[active] / (2 * np.pi)
    per_bin = np.asarray(spatial_energy_spectrum(stored, flux))[active]
    windowed = stored if bandpass is None else stored * spectral_window(grid, bandpass)
    axis, coordinates, fluence = across(
        space, np.asarray(spatial_fluence(stored, flux))
    )
    return {
        "spectra": {
            "wavelength": (C / frequency, per_bin),
            "f": (frequency, per_bin),
        },
        "t": time_axis(grid, TIME_OVERSAMPLING),
        "power": np.asarray(
            spatial_power(windowed, flux, oversampling=TIME_OVERSAMPLING)
        ),
        "profile": {"axis": axis, "x": coordinates, "y": fluence},
    }


def beam_slice(
    grid: TimeGrid,
    space: object,
    medium: object,
    z: float,
    stored: np.ndarray,
    *,
    bandpass: tuple[float, float] | None = None,
) -> dict[str, object]:
    """Return the intensity across a free-space beam's centre against time.

    Parameters
    ----------
    grid : solprop.grid.TimeGrid
        The run's time grid.
    space : object
        Its transverse grid.
    medium : object
        Its medium.
    z : float
        The plane's position, m.
    stored : numpy.ndarray
        The plane's stored spectrum.
    bandpass : tuple of float or None, optional
        A wavelength band, m, the intensity is measured within.

    Returns
    -------
    dict
        ``t`` (s), ``x`` (m, across the centre), ``axis`` (``"r"`` or ``"x"``) and
        ``values``, the axial flux (``spatial_intensity``, W/m^2), shape
        ``(x.size, t.size)``.
    """
    flux = _flux(grid, space, medium, z)
    windowed = stored if bandpass is None else stored * spectral_window(grid, bandpass)
    intensity = spatial_intensity(windowed, flux, oversampling=TIME_OVERSAMPLING)
    axis, coordinates, values = across(space, np.asarray(intensity))
    return {
        "t": time_axis(grid, TIME_OVERSAMPLING),
        "x": coordinates,
        "axis": axis,
        "values": values,
    }


def profile_row(reading: Mapping[str, object]) -> dict[str, object]:
    """Return a reading's fluence profile as a row carries it.

    Parameters
    ----------
    reading : Mapping
        :func:`beam_reading`'s result.

    Returns
    -------
    dict
        ``axis``, and ``x`` and ``y`` as float32.

    Examples
    --------
    >>> import numpy as np
    >>> row = profile_row({"profile": {"axis": "r", "x": np.ones(2), "y": np.ones(2)}})
    >>> row["axis"], row["y"].dtype
    ('r', dtype('float32'))
    """
    profile: Mapping[str, object] = reading["profile"]  # pyright: ignore[reportAssignmentType]
    return {
        "axis": profile["axis"],
        "x": np.asarray(profile["x"], dtype=np.float32),
        "y": np.asarray(profile["y"], dtype=np.float32),
    }
