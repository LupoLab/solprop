# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The standard figures of a propagation: the maps, the slices and the energy.

- :func:`prop_2d` draws the false-colour propagation maps, one figure per mode;
  :func:`time_1d` and :func:`spec_1d` the time-domain and spectral slices at one or
  more positions, into a caller's ``ax`` when given one, so a figure of several panels
  is assembled by the caller; :func:`plot_energy` the energy along the propagation.
- :func:`default_time_range` and :func:`default_spec_range` choose what a plot shows
  when it is given no range (where the light is; the run's band).

Display units are :mod:`solprop.plotting.style`'s. These figures draw modes, so a
radial, Cartesian, line or planar file is refused by the figure's name, naming the
spatial functionals to draw instead
(:data:`solprop.output.capability.COLUMN_READINGS`). The manual page is
``docs/guide/results/plotting.md``.
"""

from collections.abc import Sequence
from typing import Literal

import numpy as np
from jaxtyping import Float
from matplotlib.axes import Axes
from matplotlib.colors import Colormap
from matplotlib.figure import Figure

from solprop._validation import choice
from solprop.constants import C
from solprop.exceptions import ProcessingError
from solprop.optics import TransferFunction
from solprop.output.store import Output
from solprop.plotting.style import (
    ENERGY_TO_UJ,
    T_TO_FS,
    Z_TO_CM,
    _display_limits,
    _figure_of,
    cmap_colours,
    field_modes,
    mode_labels,
    per_width,
    power_unit,
    spectral_display,
    wavelength_to_axis,
)
from solprop.processing import spectra, time
from solprop.processing.axes import (
    ModeSelection,
    SpectralAxis,
    _refuse_by_basis,
    _refuse_crystal,
    grid_of,
)
from solprop.processing.fields import (
    NoiseFloor,
    _power,
    _spectral_density,
    get_field,
    nearest_plane,
)
from solprop.processing.time import _energy

__all__ = [
    "SLICE_QUANTITIES",
    "TIME_ENERGY_FRACTION",
    "TIME_MARGIN",
    "SliceQuantity",
    "default_spec_range",
    "default_time_range",
    "plot_energy",
    "prop_2d",
    "spec_1d",
    "time_1d",
]

TIME_ENERGY_FRACTION = 5e-4
"""Fraction of a trace's energy a default time range may leave out on each side.

With no ``time_range``, a plot shows the span between the instants where each drawn
trace's running energy passes this fraction and one less it, joined over the traces and
widened by :data:`TIME_MARGIN` of its width on each side, within the run's time window
(:func:`default_time_range`).
"""

TIME_MARGIN = 0.25
"""Fraction of the occupied time span added on each side of a default time range."""


SliceQuantity = Literal["power", "field", "field_squared"]
"""What a time-domain slice draws: the power, the real field, or its square."""

SLICE_QUANTITIES: tuple[SliceQuantity, ...] = ("power", "field", "field_squared")
"""The three time-domain quantities: power, field and squared field."""

# One decade below the colour floor, so that an empty bin plots at the bottom of the
# scale instead of raising a divide-by-zero on its way to minus infinity.
_DB_FLOOR_MARGIN = 10.0


def default_spec_range(output: Output, axis: SpectralAxis) -> tuple[float, float]:
    """Return the spectral range a plot shows when it is given none: the run's band.

    The band the run's grid was declared over (its ``wavelength_limits``), on the
    abscissa asked for, so a deep-ultraviolet, a near-infrared and a mid-infrared run
    each fill their figure.

    Parameters
    ----------
    output : solprop.output.store.Output
        An opened output handler.
    axis : {'wavelength', 'f', 'omega'}
        The spectral abscissa.

    Returns
    -------
    tuple of float
        The ascending limits in m, Hz or rad/s.

    Examples
    --------
    >>> from solprop.plotting.propagation import default_spec_range
    >>> from solprop.processing._examples import example_output
    >>> low, high = default_spec_range(example_output(), "wavelength")
    >>> f"{low * 1e9:.0f} nm to {high * 1e9:.0f} nm"
    '400 nm to 2000 nm'
    """
    _refuse_crystal(output, "default_spec_range", "plot_range")
    grid = grid_of(output)
    band = (2.0 * np.pi * C / grid.omega_max, 2.0 * np.pi * C / grid.omega_min)
    return wavelength_to_axis(axis, band)


def default_time_range(
    t: Float[np.ndarray, " n_t"], power: Float[np.ndarray, "*traces n_t"]
) -> tuple[float, float]:
    """Return the time range a plot shows when it is given none: where the light is.

    Each trace's running energy is followed from the start of the window: the range
    runs from the earliest instant any trace passes :data:`TIME_ENERGY_FRACTION` of its
    energy to the latest it passes one less that fraction, widened by
    :data:`TIME_MARGIN` of its width on each side and kept within the window. A
    picosecond fibre pulse and a few-cycle one both fill their figure, and a pulse
    that walks off or spreads along a run is followed, without a fixed window clipping
    one or drowning the other.

    Parameters
    ----------
    t : numpy.ndarray
        The time axis, s, ascending, shape ``(n_t,)``.
    power : numpy.ndarray
        The traces to show, W or any non-negative density in time, with ``t`` as their
        last axis.

    Returns
    -------
    tuple of float
        The lower and upper limits, s; the whole window when no trace carries energy.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.plotting.propagation import default_time_range
    >>> t = np.linspace(-1e-12, 1e-12, 2001)
    >>> low, high = default_time_range(t, np.exp(-(t / 30e-15) ** 2))
    >>> -0.2e-12 < low < -30e-15 and 30e-15 < high < 0.2e-12
    True
    """
    rows = np.reshape(np.abs(power), (-1, t.size))
    totals = rows.sum(axis=1)
    lit = rows[totals > 0.0] / totals[totals > 0.0, np.newaxis]
    window = (float(t[0]), float(t[-1]))
    if lit.size == 0:
        return window
    running = np.cumsum(lit, axis=1)
    first = np.argmax(running > TIME_ENERGY_FRACTION, axis=1)
    last = np.argmax(running >= 1.0 - TIME_ENERGY_FRACTION, axis=1)
    low, high = float(t[first.min()]), float(t[last.max()])
    # A trace concentrated in one sample still gets a few samples around it.
    margin = max(TIME_MARGIN * (high - low), 2.0 * float(t[1] - t[0]))
    return max(low - margin, window[0]), min(high + margin, window[1])


def prop_2d(
    output: Output,
    axis: SpectralAxis = "wavelength",
    *,
    spec_range: tuple[float, float] | None = None,
    time_range: tuple[float, float] | None = None,
    db_min: float = -60.0,
    resolution: float | None = None,
    modes: ModeSelection = None,
    oversampling: int = 4,
    bandpass: spectra.Bandpass | None = None,
    cmap: str | Colormap | None = None,
    noise_floor: NoiseFloor = "keep",
) -> list[Figure]:
    """Return the false-colour propagation maps of a run, one figure per mode.

    Each figure carries the spectral energy density in decibels beside the instantaneous
    power, both against distance. A multimode run gets one figure per mode and a last
    one for the modal sum; a single-mode run gets one figure.

    The decibel scale is shared: every map is normalised by the peak of the modal sum,
    so the modes are comparable and none goes above 0 dB; normalising by the peak of
    the per-mode maps and then summing would take the summed map off the top of the
    scale. The bandpass reaches the temporal panel only: a window drawn on the spectrum
    it is displayed beside would be circular.

    Parameters
    ----------
    output : solprop.output.store.Output
        An opened output handler.
    axis : {'wavelength', 'f', 'omega'}
        Spectral abscissa of the left panel, as for every other plot.
    spec_range : tuple of float or None
        Spectral limits in the units of ``axis``: m, Hz or rad/s. By default the run's
        band (:func:`default_spec_range`);
        :func:`~solprop.plotting.style.wavelength_to_axis` converts a wavelength range.
        A range that selects no sample of the axis is refused.
    time_range : tuple of float or None
        Time limits, s. By default where the light is at every plane
        (:func:`default_time_range`).
    db_min : float
        Bottom of the colour scale, dB below the peak.
    resolution : float or None
        Instrument resolution of the spectral panel, in the units of ``axis``.
    modes : int, sequence of int, 'sum' or None
        Which modes to draw.
    oversampling : int
        Time-domain resampling factor of the temporal panel.
    bandpass : tuple of float, Passband, numpy.ndarray or None
        Wavelength limits, m, or a :class:`~solprop.processing.spectra.Passband` on any
        axis, of a window applied to the temporal panel.
    cmap : str, matplotlib.colors.Colormap or None
        Colour map of both panels.
    noise_floor : {'keep', 'subtract'}
        Whether the spectral panel keeps or removes the input noise's seed
        (:func:`~solprop.processing.fields.get_spectral_density`). A value at or below
        zero, which the subtraction can leave, is drawn at the bottom of the colour
        scale, as everything below ``db_min`` is.

    Returns
    -------
    list of matplotlib.figure.Figure
        One figure per drawn mode, and one for the modal sum when there is more than
        one.

    Raises
    ------
    solprop.exceptions.OutputError
        If the stored run is a spatial one, whose columns are not modal amplitudes.

    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> from solprop.plotting.propagation import prop_2d
    >>> from solprop.processing._examples import example_output
    >>> figures = prop_2d(example_output())
    >>> len(figures), len(figures[0].axes)
    (1, 4)
    >>> figures = prop_2d(example_output(), "f", spec_range=(0.0, 2e15))
    >>> figures[0].axes[0].get_xlim() == (0.0, 2.0)
    True
    >>> plt.close("all")
    """
    _refuse_by_basis(output, "prop_2d")
    limits = _limits(output, axis, spec_range)
    x, density = _spectral_density(
        output,
        axis,
        modes=modes,
        spec_range=limits,
        resolution=resolution,
        noise_floor=noise_floor,
    )
    t, power = _power(output, modes=modes, oversampling=oversampling, bandpass=bandpass)
    z = output["z"] * Z_TO_CM
    density, power = _with_mode_axis(density), _with_mode_axis(power)
    shown = default_time_range(t, power) if time_range is None else time_range
    labels = _drawn_labels(output, density.shape[1], modes)
    if density.shape[1] > 1:
        density = np.concatenate([density, density.sum(axis=1, keepdims=True)], axis=1)
        power = np.concatenate([power, power.sum(axis=1, keepdims=True)], axis=1)
        labels = [*labels, "sum"]
    reference = float(np.max(density[:, -1]))
    factor, label = spectral_display(axis)
    figures = []
    for index, name in enumerate(labels):
        import matplotlib.pyplot as plt  # noqa: PLC0415 - pyplot loads on first plot

        figure, (spectral, temporal) = plt.subplots(1, 2, figsize=(12, 4))
        _spectral_map(
            spectral,
            x * factor,
            z,
            density[:, index],
            reference=reference,
            db_min=db_min,
            cmap=cmap,
        )
        spectral.set_xlabel(label)
        spectral.set_xlim(*_display_limits(axis, limits))
        _temporal_map(
            temporal,
            t * T_TO_FS,
            z,
            power[:, index],
            cmap=cmap,
            width=per_width(output),
        )
        temporal.set_xlim(shown[0] * T_TO_FS, shown[1] * T_TO_FS)
        figure.suptitle(f"Propagation ({name})")
        figure.tight_layout()
        figures.append(figure)
    return figures


def time_1d(
    output: Output,
    z: float | Sequence[float] | None = None,
    *,
    plane: int | Sequence[int] | None = None,
    quantity: SliceQuantity = "power",
    modes: ModeSelection = None,
    oversampling: int = 4,
    time_range: tuple[float, float] | None = None,
    bandpass: spectra.Bandpass | None = None,
    widths: bool = True,
    ax: Axes | None = None,
    transfer: TransferFunction | None = None,
    transform_limit: bool = False,
) -> Figure:
    """Return time-domain slices of a run at one or more positions.

    Parameters
    ----------
    output : solprop.output.store.Output
        An opened output handler.
    z : float, sequence of float or None
        Positions to draw, m; the end of the run by default.
    plane : int, sequence of int or None
        Saved planes to draw, by index, negative from the end; refused beside `z`.
    quantity : {'power', 'field', 'field_squared'}
        What to draw: the instantaneous power, the real field, or its square.
    modes : int, sequence of int, 'sum' or None
        Which modes to draw; only a power may be summed over modes.
    oversampling : int
        Time-domain resampling factor.
    time_range : tuple of float or None
        Time limits, s. By default where the drawn traces' light is
        (:func:`default_time_range`).
    bandpass : tuple of float, Passband, numpy.ndarray or None
        Wavelength limits, m, or a :class:`~solprop.processing.spectra.Passband` on any
        axis, of a window applied before the transform.
    widths : bool
        Whether to append each trace's width at half maximum to its legend entry.
    ax : matplotlib.axes.Axes or None
        Axis to draw into; a new figure is made when none is given.
    transfer : TransferFunction or None
        A linear optical element of :mod:`solprop.optics` applied before the transform:
        draw the pulse after a compressor.
    transform_limit : bool
        Whether to draw the transform-limited pulse of each spectrum.

    Returns
    -------
    matplotlib.figure.Figure
        The figure the traces were drawn on.

    Raises
    ------
    solprop.exceptions.OutputError
        If the stored run is a spatial one, whose columns are not modal amplitudes.
    solprop.exceptions.ProcessingError
        If both `z` and `plane` are given.

    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> from solprop.plotting.propagation import time_1d
    >>> from solprop.processing._examples import example_output
    >>> figure = time_1d(example_output(), [0.0, 0.1])
    >>> len(figure.axes[0].lines)
    2
    >>> plt.close(figure)
    """
    _refuse_by_basis(output, "time_1d")
    choice(quantity, "quantity", SLICE_QUANTITIES, ProcessingError)
    ax = _axis(ax, (8.5, 5.0))
    planes = _plane_indices(output, z, plane)
    traces = []
    for index in planes:
        if quantity == "power":
            t, values = _power(
                output,
                plane=index,
                modes=modes,
                oversampling=oversampling,
                bandpass=bandpass,
                transfer=transfer,
                transform_limit=transform_limit,
            )
        else:
            t, field = get_field(
                output,
                kind="real",
                plane=index,
                modes=modes,
                oversampling=oversampling,
                bandpass=bandpass,
                transfer=transfer,
                transform_limit=transform_limit,
            )
            values = field**2 if quantity == "field_squared" else field
        traces.append((index, t, _with_mode_axis(values, leading=False)))
    drawn = np.abs(np.concatenate([one[2] for one in traces]))
    # The unit always comes from a power: a field is the square root of one, so its
    # scale and its label are the square roots of the power's.
    scale, unit = power_unit(drawn**2 if quantity == "field" else drawn)
    unit += per_width(output)
    if quantity == "field":
        wrapped = f"({unit})" if "/" in unit else unit
        scale, unit = float(np.sqrt(scale)), f"{wrapped}$^{{1/2}}$"
    labels = _drawn_labels(output, traces[0][2].shape[0], modes)
    colours = cmap_colours(len(traces))
    for (index, t, values), colour in zip(traces, colours, strict=True):
        for mode, name in enumerate(labels):
            trace = values[mode] * scale
            entry = _legend_entry(float(output["z"][index]), name, len(labels))
            if widths:
                entry += f" [{time.fwhm(t * T_TO_FS, np.abs(trace)):.2f} fs]"
            ax.plot(t * T_TO_FS, trace, color=colour, dashes=_dashes(mode), label=entry)
    if time_range is None:
        # A field's square is what is distributed in time, not the signed field.
        time_range = default_time_range(
            traces[0][1], drawn**2 if quantity == "field" else drawn
        )
    ax.set_xlim(time_range[0] * T_TO_FS, time_range[1] * T_TO_FS)
    ax.set_xlabel("Time (fs)")
    ax.set_ylabel(("Field" if quantity == "field" else "Power") + f" ({unit})")
    if quantity != "field":
        ax.set_ylim(bottom=0.0)
    ax.legend(frameon=False)
    return _figure_of(ax)


def spec_1d(
    output: Output,
    z: float | Sequence[float] | None = None,
    axis: SpectralAxis = "wavelength",
    *,
    plane: int | Sequence[int] | None = None,
    modes: ModeSelection = None,
    spec_range: tuple[float, float] | None = None,
    log: bool = True,
    db_min: float = -60.0,
    resolution: float | None = None,
    ax: Axes | None = None,
    noise_floor: NoiseFloor = "keep",
) -> Figure:
    """Return spectral slices of a run at one or more positions.

    Parameters
    ----------
    output : solprop.output.store.Output
        An opened output handler.
    z : float, sequence of float or None
        Positions to draw, m; the end of the run by default.
    axis : {'wavelength', 'f', 'omega'}
        Spectral abscissa.
    plane : int, sequence of int or None
        Saved planes to draw, by index, negative from the end; refused beside `z`.
    modes : int, sequence of int, 'sum' or None
        Which modes to draw.
    spec_range : tuple of float or None
        Spectral limits in the units of ``axis``: m, Hz or rad/s. By default the run's
        band (:func:`default_spec_range`);
        :func:`~solprop.plotting.style.wavelength_to_axis` converts a wavelength range.
    log : bool
        Whether to use a logarithmic ordinate.
    db_min : float
        Bottom of a logarithmic ordinate, dB below the largest value drawn.
    resolution : float or None
        Instrument resolution, in the units of ``axis``.
    ax : matplotlib.axes.Axes or None
        Axis to draw into; a new figure is made when none is given.
    noise_floor : {'keep', 'subtract'}
        Whether the slices keep or remove the input noise's seed
        (:func:`~solprop.processing.fields.get_spectral_density`). On a logarithmic
        ordinate a value at or below zero, which the subtraction can leave, is masked
        rather than drawn.

    Returns
    -------
    matplotlib.figure.Figure
        The figure the traces were drawn on.

    Raises
    ------
    solprop.exceptions.OutputError
        If the stored run is a spatial one, whose columns are not modal amplitudes.
    solprop.exceptions.ProcessingError
        If both `z` and `plane` are given.

    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> from solprop.plotting.propagation import spec_1d
    >>> from solprop.processing._examples import example_output
    >>> figure = spec_1d(example_output(), 0.0)
    >>> figure.axes[0].get_xlabel()
    'Wavelength (nm)'
    >>> plt.close(figure)
    """
    _refuse_by_basis(output, "spec_1d")
    ax = _axis(ax, (8.5, 5.0))
    planes = _plane_indices(output, z, plane)
    limits = _limits(output, axis, spec_range)
    factor, label = spectral_display(axis)
    traces = [
        _spectral_density(
            output,
            axis,
            plane=index,
            modes=modes,
            spec_range=limits,
            resolution=resolution,
            noise_floor=noise_floor,
        )
        for index in planes
    ]
    n_drawn = _with_mode_axis(traces[0][1], leading=False).shape[0]
    labels = _drawn_labels(output, n_drawn, modes)
    colours = cmap_colours(len(traces))
    peak = max(float(np.max(density)) for _, density in traces)
    for index, (x, density), colour in zip(planes, traces, colours, strict=True):
        values = _with_mode_axis(density, leading=False)
        if log:
            # A logarithmic axis has no place for a value at or below zero, which a
            # floor-subtracted density can hold; a gap says so where a clipped line
            # would draw a false dip to the axis.
            values = np.where(values > 0.0, values, np.nan)
        for mode, name in enumerate(labels):
            ax.plot(
                x * factor,
                values[mode],
                color=colour,
                dashes=_dashes(mode),
                label=_legend_entry(float(output["z"][index]), name, len(labels)),
            )
    if log:
        ax.set_yscale("log")
        ax.set_ylim(10.0 ** (db_min / 10.0) * peak, 3.0 * peak)
    ax.set_xlim(*_display_limits(axis, limits))
    ax.set_xlabel(label)
    ax.set_ylabel(_density_label(axis, per_width(output)))
    ax.legend(frameon=False)
    return _figure_of(ax)


def plot_energy(
    output: Output,
    *,
    modes: ModeSelection = None,
    bandpass: spectra.Bandpass | None = None,
    ax: Axes | None = None,
) -> Figure:
    """Return the energy along the propagation, with a conversion-efficiency axis.

    The right-hand axis is the same data as a percentage of the total energy of every
    mode at the first saved plane, before any bandpass, which is what a conversion
    efficiency means. Its limits are set from the left axis analytically rather than by
    drawing an invisible line for matplotlib to autoscale.

    Parameters
    ----------
    output : solprop.output.store.Output
        An opened output handler.
    modes : int, sequence of int, 'sum' or None
        Which modes to draw.
    bandpass : tuple of float, Passband, numpy.ndarray or None
        Wavelength limits, m, or a :class:`~solprop.processing.spectra.Passband` on any
        axis, of a window applied before the measurement, which is how the energy in one
        spectral region is followed along z.
    ax : matplotlib.axes.Axes or None
        Axis to draw into; a new figure is made when none is given.

    Returns
    -------
    matplotlib.figure.Figure
        The figure the traces were drawn on.

    Raises
    ------
    solprop.exceptions.OutputError
        If the stored run is a spatial one, whose columns are not modal amplitudes,
        or a general modal one, whose coordinate energies do not add.

    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> from solprop.plotting.propagation import plot_energy
    >>> from solprop.processing._examples import example_output
    >>> figure = plot_energy(example_output())
    >>> figure.axes[1].get_ylabel()
    'Conversion efficiency (%)'
    >>> plt.close(figure)
    """
    _refuse_by_basis(output, "plot_energy")
    ax = _axis(ax, (7.0, 5.0))
    values = _energy(output, modes=modes, bandpass=bandpass)
    if values.ndim == 1:
        # One value per plane, because one mode was asked for or they were summed.
        values = values[:, np.newaxis]
    reference = float(np.sum(_energy(output, plane=0, modes="sum")))
    z = output["z"] * Z_TO_CM
    labels = _drawn_labels(output, values.shape[1], modes)
    for index, name in enumerate(labels):
        ax.plot(z, values[:, index] * ENERGY_TO_UJ, label=name)
    ax.set_xlim(float(z[0]), float(z[-1]))
    ax.set_ylim(bottom=0.0)
    ax.set_xlabel("Distance (cm)")
    ax.set_ylabel(f"Energy (uJ{per_width(output)})")
    if len(labels) > 1:
        ax.legend(frameon=False)
    efficiency = ax.twinx()
    low, high = ax.get_ylim()
    per_cent = 100.0 / (ENERGY_TO_UJ * reference)
    efficiency.set_ylim(per_cent * low, per_cent * high)
    efficiency.set_ylabel("Conversion efficiency (%)")
    return _figure_of(ax)


# --- private helpers -----------------------------------------------------------------


def _axis(ax: Axes | None, figsize: tuple[float, float]) -> Axes:
    """Return the axis to draw on, making a figure when none was given.

    - ``ax``: the caller's axis, or ``None``.
    """
    if ax is not None:
        return ax
    import matplotlib.pyplot as plt  # noqa: PLC0415 - pyplot loads on first plot

    return plt.subplots(figsize=figsize)[1]


def _with_mode_axis(
    values: Float[np.ndarray, "*rest"], *, leading: bool = True
) -> Float[np.ndarray, "*with_modes"]:
    """Restore the mode axis an accessor squeezed away.

    - ``values``: what an accessor returned, with or without a mode axis.
    - ``leading``: whether a plane axis comes before the mode axis.
    - Returns: the same values with a mode axis, of length one when there was none.
    """
    wanted = 3 if leading else 2
    if values.ndim == wanted:
        return values
    return values[:, np.newaxis] if leading else values[np.newaxis]


def _drawn_labels(output: Output, count: int, modes: ModeSelection) -> list[str]:
    """Return the label of each drawn trace."""
    if modes == "sum":
        return ["sum"]
    every = mode_labels(output, max(field_modes(output), count))
    if modes is None:
        return every[:count]
    chosen = [modes] if isinstance(modes, int) else list(modes)
    return [every[one] for one in chosen]


def _plane_time_range(
    output: Output,
    plane: int,
    modes: ModeSelection,
    transfer: TransferFunction | None,
) -> tuple[float, float]:
    """Return the default time range of one plane's power (:func:`default_time_range`).

    - ``plane``: the saved plane, an index.
    - ``modes``, ``transfer``: as the plot drawing it was given them.
    """
    t, power = _power(output, plane=plane, modes=modes, transfer=transfer)
    return default_time_range(t, power)


def _limits(
    output: Output, axis: SpectralAxis, spec_range: tuple[float, float] | None
) -> tuple[float, float]:
    """Return a plot's spectral limits, ascending, in the units of ``axis``.

    - ``spec_range``: the range asked for, in either order; ``None`` for the run's band.
    """
    if spec_range is None:
        return default_spec_range(output, axis)
    return float(min(spec_range)), float(max(spec_range))


def _plane_indices(
    output: Output,
    z: float | Sequence[float] | None,
    plane: int | Sequence[int] | None = None,
) -> list[int]:
    """Return the plane indices a slice plot draws.

    - ``z``: positions, m; ``plane``: indices, negative from the end. Neither means the
      last saved plane; both are refused, as by the processing readers.
    """
    if plane is not None and z is not None:
        msg = f"give plane indices or positions, not both: plane={plane}, z={z}"
        raise ProcessingError(msg)
    if plane is not None:
        return [plane] if isinstance(plane, int) else list(plane)
    if z is None:
        return [output.n_saved - 1]
    positions = [z] if isinstance(z, float | int) else list(z)
    return [nearest_plane(output, float(one)) for one in positions]


def _legend_entry(z: float, name: str, n_labels: int) -> str:
    """Return the legend entry of one trace.

    - ``z``: position of the plane, m.
    - ``n_labels``: how many modes are drawn; the mode is named only when there is more
      than one.
    """
    entry = f"{z * Z_TO_CM:.2f} cm"
    return entry if n_labels == 1 else f"{entry} ({name})"


def _dashes(index: int) -> tuple[float, ...]:
    """Return the dash pattern of a mode, so that modes differ within one colour."""
    patterns: tuple[tuple[float, ...], ...] = (
        (),
        (4.0, 2.0),
        (1.0, 1.0),
        (6.0, 2.0, 1.0, 2.0),
        (3.0, 1.0, 1.0, 1.0, 1.0, 1.0),
    )
    return patterns[index % len(patterns)]


def _density_label(axis: SpectralAxis, width: str = "") -> str:
    """Return the ordinate label of a spectral energy density.

    - ``width``: :func:`solprop.plotting.style.per_width` of the run: ``"/m"`` makes the
      density one per metre of y as well.
    """
    units = {"wavelength": "J/m", "f": "J/Hz", "omega": "J/(rad/s)"}
    per_y = " per m of y" if width else ""
    return f"Spectral energy density ({units[axis]}{per_y})"


def _spectral_map(
    ax: Axes,
    x: Float[np.ndarray, " n_x"],
    z: Float[np.ndarray, " n_z"],
    density: Float[np.ndarray, "n_z n_x"],
    *,
    reference: float,
    db_min: float,
    cmap: str | Colormap | None,
) -> None:
    """Draw one spectral density map in decibels.

    - ``ax``: the axis to draw on.
    """
    floor = reference * 10.0 ** ((db_min - _DB_FLOOR_MARGIN) / 10.0)
    decibels = 10.0 * np.log10(np.maximum(density, floor) / reference)
    mesh = ax.pcolormesh(x, z, decibels, shading="auto", cmap=cmap, rasterized=True)
    mesh.set_clim(db_min, 0.0)
    _figure_of(ax).colorbar(mesh, ax=ax).set_label("SED (dB)")
    ax.set_ylabel("Distance (cm)")


def _temporal_map(
    ax: Axes,
    t: Float[np.ndarray, " n_t"],
    z: Float[np.ndarray, " n_z"],
    power: Float[np.ndarray, "n_z n_t"],
    *,
    cmap: str | Colormap | None,
    width: str = "",
) -> None:
    """Draw one instantaneous-power map.

    - ``ax``: the axis to draw on.
    - ``power``: instantaneous power, W, shape ``(n_z, n_t)``.
    - ``width``: ``"/m"`` for a power per metre of y
      (:func:`solprop.plotting.style.per_width`).
    """
    scale, unit = power_unit(power)
    mesh = ax.pcolormesh(
        t, z, power * scale, shading="auto", cmap=cmap, rasterized=True
    )
    _figure_of(ax).colorbar(mesh, ax=ax).set_label(f"Power ({unit}{width})")
    ax.set_xlabel("Time (fs)")
    ax.set_ylabel("Distance (cm)")
