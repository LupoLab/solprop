# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

r"""An outside beam on a crystal run's columns, as equal-flux s and p (SEP 62 4.5).

:func:`outside_amplitudes` builds the field of a member launched from outside
(:class:`~solprop.crystal.launch.ExternalBeam`) on the face plane, at every column and
bin, as the equal-flux ``(b_s, b_p)`` of the outside medium (SEP 62 section 4.2),
unscaled: the launch's realisation scales it to the request in the outside vector flux
and carries it through the face. :func:`share_on_no_column` holds the beam to the
grid's columns, and :func:`refuse_wrap`, which it calls, to the time and space windows.

**Conventions.** Kernel (internal) convention, the layout ``(n_modes, 2, n_omega)``,
column ``c`` holding physical ``q_c = -k^(s)_c``. The stored transverse spectrum is
the raw DFT of the samples at the grid's nodes ``space.x`` (and ``space.y``), whose
first node ``x_0`` is its phase origin: a field ``f`` centred at the origin with
continuous transform ``F(k^(s))`` is stored as ``F(k^(s)) exp(i k^(s) x_0) / dx`` (up
to aliasing), and for an even count that factor is ``(-1)^m``. The closed form below
carries it, so that its result matches what
:meth:`~solprop.pulses.SpatialPulse.build` stores for the same beam.

**The beam in its own frame** (SEP 62 sections 4.5 and 6.4, option A). The beam's axes
are the laboratory ``x``, ``y`` and ``z`` carried by the least rotation from ``z`` to
its axis ``u``: ``e_1``, ``e_2``, ``e_3 = u``. A laboratory plane wave
``k = (q, k_z^a)`` has beam-frame components ``kappa' = (e_1 . k, e_2 . k)`` and
``k'_z = u . k``. A beam of profile ``exp(-(r/w)^(2m))`` normal to its axis has the
angular spectrum ``S(|kappa'| w)``, its transverse transform, per unit
``d^2 kappa'`` (per
``d kappa'`` on a line), and per unit ``d^2 q`` in the laboratory it is that times
``k'_z / k_z^a``, since ``d^2 kappa / k_z`` (and ``d kappa / k_z`` in two dimensions)
is invariant under a rotation. Its polarisation is the beam-frame Jones vector ``J``
read as a transverse field in the beam frame,
``E' = (J_1, J_2, -(kappa' . J) / k'_z)``, turned to the laboratory. A plane wave going
backwards in the beam frame (``k'_z <= 0``) is not part of the beam and is left at
zero. With `propz` the waist lies that far before the face along ``u``: each plane wave
gains ``exp(i (k'_z - beta_a omega) propz)`` in the optics convention, conjugated here,
``beta_a`` the outside medium's inverse group velocity at the grid's reference
frequency. A carrier at that reference then still crosses the face at the pulse's own
time ``t0``; another colour arrives
``propz (1 / v_g(carrier) - 1 / v_g(reference))`` away from it: 17.7 fs for 515 nm
against 800 nm over 0.5 m of air.
"""

import dataclasses
import math
from collections.abc import Callable
from typing import NamedTuple, cast

import numpy as np
from jaxtyping import Bool, Complex, Float, Int
from scipy.integrate import cumulative_simpson, cumulative_trapezoid
from scipy.interpolate import CubicSpline
from scipy.special import j0, roots_legendre

from solprop import fourier
from solprop.constants import EPS0, C
from solprop.crystal.face import sp_frame
from solprop.crystal.launch import ExternalBeam, LaunchMember
from solprop.exceptions import MaterialError, TranslationError
from solprop.grid import FreeGrid, LineGrid, PlaneWaveGrid, TimeGrid
from solprop.optics import taylor_phase
from solprop.pulses import (
    DataPulse,
    Pulse,
    ShapedPulse,
    SpatialPulse,
    TimeDataPulse,
    reaches_window_edge,
)
from solprop.spatial import CUTOFF_COSINE, SpatialMedium
from solprop.translate.crystal import TILE_SAMPLES, crystal_columns
from solprop.translate.crystal_face import (
    active_bins,
    column_tiles,
    equal_flux_energy,
    sp_to_transverse,
)

__all__ = [
    "beam_axes",
    "central_polarisation",
    "measured_shares_in_band",
    "outside_amplitudes",
    "outside_group_delay",
    "pulse_spectrum",
    "refuse_window_edge",
    "refuse_wrap",
    "share_in_band",
    "share_on_no_column",
]

_FOOTPRINT_FLUENCE = 1e-6
"""The share of the peak fluence a beam's footprint reaches out to (SEP 62 4.5)."""

_DIVERGED_SHARE = 1e-6
"""The share of a beam's energy left beyond the angle its divergence is read at."""

_ARRIVAL_SHARE = 1e-6
"""The share of a pulse's energy that may lie beyond its reach in time."""

_MEASURED_PULSE = 0.1
"""The share of its peak power above which measured light counts as the pulse."""

_LONGER_WINDOW = 8
"""The least number of the run's time windows measured data's arrival is read on."""

_OCCUPIED_BIN = 1e-6
"""The share of the strongest bin's energy above which a bin counts as occupied."""

_COLUMN_ERROR = 1e-6
"""The error of the columns' energies allowed a steep beam under any smaller budget.

What the 1e-6 of peak fluence that :func:`~solprop.pulses.reaches_window_edge` lets
through at the window's edge can already do to a sum over columns."""

_TABLE_SPACING = 0.02
"""The step in ``|kappa'| w`` of a beam's tabulated transform.

A cubic spline through it is within about 1e-9 of the peak."""

_TABLE_BLOCK = 400
"""The entries of one block of the table: 8 in ``|kappa'| w``."""

_TABLE_FLOOR = 1e-12
"""The share of the peak below which two successive blocks end the table.

The quadrature's own rounding reaches 1e-13."""

_AZIMUTHS = 256
"""The azimuths about a round beam's axis at which its lost light is integrated.

The part of a cone beyond a limit opens as ``sqrt(2) / s`` in azimuth, ``s = kappa' w``
there: 0.2 rad where 1e-9 of a Gaussian is beyond, over eight steps."""


def beam_axes(angle: tuple[float, float]) -> Float[np.ndarray, "3 3"]:
    """Return the beam's axes ``e_1``, ``e_2``, ``u`` as rows, laboratory components.

    ``u = (sin(theta_x), sin(theta_y), sqrt(1 - sin^2(theta_x) - sin^2(theta_y)))``;
    ``e_1`` and ``e_2`` are ``x`` and ``y`` turned by the least rotation taking ``z``
    to ``u`` (Rodrigues' formula about ``z x u``). The matrix ``R`` with these rows
    maps a laboratory vector to beam-frame components.

    Parameters
    ----------
    angle : tuple of float
        ``(theta_x, theta_y)``, rad, with ``sin^2(theta_x) + sin^2(theta_y) < 1``.

    Returns
    -------
    numpy.ndarray
        Shape (3, 3), orthogonal, determinant 1.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.translate.crystal_external import beam_axes
    >>> np.round(beam_axes((np.pi / 6, 0.0)), 6).tolist()
    [[0.866025, 0.0, -0.5], [0.0, 1.0, 0.0], [0.5, 0.0, 0.866025]]
    """
    sin_x, sin_y = math.sin(angle[0]), math.sin(angle[1])
    cosine = math.sqrt(1.0 - sin_x**2 - sin_y**2)
    sine = math.hypot(sin_x, sin_y)
    if sine == 0.0:
        return np.eye(3)
    # Rodrigues for z -> u about n = z x u / |z x u|: 1 + sin [n] + (1 - cos) [n]^2.
    n_x, n_y = -sin_y / sine, sin_x / sine
    skew = np.array([[0.0, 0.0, n_y], [0.0, 0.0, -n_x], [-n_y, n_x, 0.0]])
    rotation = np.eye(3) + sine * skew + (1.0 - cosine) * (skew @ skew)
    # The rotation's columns are the turned x, y and z: the rows of R.
    return rotation.T


def central_polarisation(
    external: ExternalBeam,
) -> Complex[np.ndarray, " 2"]:
    """Return the beam-frame Jones vector of a member from outside, optics convention.

    "s" and "p" are those of the central ray ``u``: ``s = z x u / |z x u|`` and
    ``p = s x u``. At normal incidence ``s = z x (cos(phi), sin(phi), 0)`` for the
    member's azimuth ``phi``, and ``s = y``, ``p = x`` without one. A Jones vector is
    used as given, normalised.

    Parameters
    ----------
    external : ExternalBeam
        The member's direction and polarisation.

    Returns
    -------
    numpy.ndarray
        Of unit norm, in the beam's axes ``(e_1, e_2)``, shape (2,).

    Examples
    --------
    >>> from solprop.crystal.launch import ExternalBeam
    >>> from solprop.translate.crystal_external import central_polarisation
    >>> central_polarisation(ExternalBeam((0.0, 0.0), "p")).tolist()
    [(1+0j), 0j]
    """
    axes = beam_axes(external.angle)
    if any(external.angle):
        incidence = np.array([axes[2, 0], axes[2, 1]]) / math.hypot(*axes[2, :2])
    else:
        phi = external.azimuth or 0.0
        incidence = np.array([math.cos(phi), math.sin(phi)])
    if isinstance(external.polarisation, str):
        lab = np.array([0.0 - incidence[1], incidence[0], 0.0])
        if external.polarisation == "p":
            lab = np.cross(lab, axes[2])
        return (axes[:2] @ lab).astype(np.complex128)
    given = np.asarray(external.polarisation, dtype=np.complex128)
    # Dividing by the largest part first keeps the norm in range.
    given = given / np.max(np.abs(given))
    return given / np.linalg.norm(given)


def _beam_transform(
    s: Float[np.ndarray, " n_s"], m: int, *, line: bool
) -> Float[np.ndarray, " n_s"]:
    """Return the transform of ``u = exp(-r^(2m))`` at ``s >= 0``, by quadrature.

    ``2 pi int u J0(s r) r dr``, or on a line ``2 int u cos(s r) dr``, by the
    Gauss-Legendre rule out to where ``u`` is exp(-40). The node count follows the
    oscillation at the largest `s`: converged to 1e-13 of the peak for ``m`` from 1
    to 50.
    """
    reach = 40.0 ** (1.0 / (2.0 * m))
    n_nodes = 64 + 8 * m + math.ceil(float(np.max(s)) * reach)
    nodes, weights = roots_legendre(n_nodes)
    r = 0.5 * reach * (nodes + 1.0)
    weighted = 0.5 * reach * weights * np.exp(-(r ** (2 * m)))
    if line:
        return 2.0 * (np.cos(np.outer(s, r)) @ weighted)
    return 2.0 * math.pi * (j0(np.outer(s, r)) @ (weighted * r))


def _beam_profile(
    m: int, largest: float, *, line: bool
) -> Callable[[np.ndarray], np.ndarray]:
    """Return a beam's angular spectrum over its peak, a function of ``|kappa'| w``.

    The transverse transform of ``exp(-(r/w)^(2m))``, for arguments up to `largest`:
    ``exp(-(kappa' w)^2 / 4)`` for ``m = 1``, and for another order a cubic spline
    through its quadrature, within about 1e-9 of the peak and zero beyond the point
    where it has fallen to 1e-12. One table serves every tile of a beam.
    """
    if m == 1:
        return lambda s: np.exp(-(s**2) / 4.0)
    blocks: list[np.ndarray] = []
    last, quiet = -1.0, 0
    while last < largest and quiet < 2:
        first = _TABLE_BLOCK * len(blocks)
        s = _TABLE_SPACING * np.arange(first, first + _TABLE_BLOCK)
        blocks.append(_beam_transform(s, m, line=line))
        last = float(s[-1])
        below = np.max(np.abs(blocks[-1])) < _TABLE_FLOOR * blocks[0][0]
        quiet = quiet + 1 if below else 0
    values = np.concatenate(blocks)
    spline = CubicSpline(_TABLE_SPACING * np.arange(values.size), values / values[0])
    # Beyond a table that ended early the transform is below its rounding.
    return lambda s: np.where(s <= last, spline(np.minimum(s, last)), 0.0)


class _BeamFrame(NamedTuple):
    """The wavevectors of a tile's samples about a beam's axis, rad/m.

    Shape (n_columns, n_active) each. `live`: whether the outside medium propagates
    the sample, not at cutoff (:data:`~solprop.spatial.CUTOFF_COSINE`), and it goes
    forwards along the axis; elsewhere the roots hold 1.
    """

    kappa_1: Float[np.ndarray, "n_columns n_active"]
    kappa_2: Float[np.ndarray, "n_columns n_active"]
    along: Float[np.ndarray, "n_columns n_active"]
    k_z: Float[np.ndarray, "n_columns n_active"]
    live: Bool[np.ndarray, "n_columns n_active"]

    @classmethod
    def of(
        cls,
        axes: Float[np.ndarray, "3 3"],
        wavenumber: Float[np.ndarray, " n_active"],
        q_x: Float[np.ndarray, "n_columns 1"],
        q_y: Float[np.ndarray, "n_columns 1"],
    ) -> "_BeamFrame":
        """Turn each sample's laboratory wavevector to the beam's axes."""
        k_z_squared = wavenumber**2 - q_x**2 - q_y**2
        propagating = k_z_squared > (CUTOFF_COSINE * wavenumber) ** 2
        k_z = np.sqrt(np.where(propagating, k_z_squared, 1.0))
        kappa_1, kappa_2, along = (
            axis[0] * q_x + axis[1] * q_y + axis[2] * k_z for axis in axes
        )
        live = propagating & (along > 0.0)
        return cls(kappa_1, kappa_2, np.where(live, along, 1.0), k_z, live)

    def radius(self) -> Float[np.ndarray, "n_columns n_active"]:
        """Return ``|kappa'|`` on the live samples, zero elsewhere."""
        return np.where(self.live, np.hypot(self.kappa_1, self.kappa_2), 0.0)


def outside_group_delay(medium: SpatialMedium, grid: TimeGrid) -> float:
    """Return a medium's group delay per length at a grid's reference frequency, s/m.

    ``(n + omega0 dn/domega) / c`` from the medium's own index and derivative, as
    :class:`~solprop.coupling.elements.FreeSpace` takes its frame, so that a beam from
    outside keeps the same time and phase through a gap, whichever of the two carries
    it. The grid's reference may lie outside its active band.

    Parameters
    ----------
    medium : SpatialMedium
        The homogeneous medium before the entrance face.
    grid : TimeGrid
        The run's temporal grid.

    Returns
    -------
    float
        ``dk / d omega`` at ``grid.omega0``, s/m.

    Raises
    ------
    TranslationError
        If the medium has no positive real index and finite derivative there.

    Examples
    --------
    >>> from solprop.constants import C
    >>> from solprop.grid import FieldGrid
    >>> from solprop.spatial import SpatialMedium
    >>> from solprop.translate.crystal_external import outside_group_delay
    >>> grid = FieldGrid.from_limits(1e-3, 800e-9, (500e-9, 1.6e-6), 300e-15)
    >>> outside_group_delay(SpatialMedium(material=1.5 + 0j), grid) * C
    1.5
    """
    reference = np.array([grid.omega0])
    try:
        index = float(np.real(medium.index(reference))[0])
        slope = float(np.real(medium.dindex_domega(reference))[0])
        cause = None
    except MaterialError as error:
        index, slope, cause = math.nan, math.nan, error
    if not (index > 0.0 and math.isfinite(slope)):
        msg = (
            "propz of a beam from outside is counted in a frame that moves at the "
            "outside medium's group velocity at the grid's reference, and the medium "
            f"has no positive index there, at {2e9 * math.pi * C / grid.omega0:.4g} "
            "nm: choose a reference wavelength at which it has one, or launch with "
            "propz=0"
        )
        raise TranslationError(msg) from cause
    return (index + grid.omega0 * slope) / C


def pulse_spectrum(pulse: Pulse, grid: TimeGrid) -> Complex[np.ndarray, " n_omega"]:
    """Return a temporal pulse's one scalar spectrum, kernel convention.

    Parameters
    ----------
    pulse : Pulse
        The temporal pulse of a beam from outside.
    grid : TimeGrid
        The run's temporal grid.

    Returns
    -------
    numpy.ndarray
        The spectrum as the pulse builds it, shape (n_omega,).

    Raises
    ------
    TranslationError
        If it is not one scalar spectrum, or not finite.

    Examples
    --------
    >>> from solprop.grid import FieldGrid
    >>> from solprop.pulses import GaussianPulse
    >>> from solprop.translate.crystal_external import pulse_spectrum
    >>> grid = FieldGrid.from_limits(1e-3, 800e-9, (500e-9, 1.6e-6), 300e-15)
    >>> pulse = GaussianPulse(wavelength=800e-9, fwhm=50e-15, energy=1e-6)
    >>> pulse_spectrum(pulse, grid).shape == (grid.n_omega,)
    True
    """
    spectrum = np.asarray(pulse.build(grid), dtype=np.complex128)
    if spectrum.shape != (1, 1, grid.n_omega):
        msg = (
            "a member launched from outside takes one scalar temporal spectrum, its "
            f"polarisation from the launch: the pulse built shape {spectrum.shape}, "
            f"not (1, 1, {grid.n_omega})"
        )
        raise TranslationError(msg)
    if not np.all(np.isfinite(spectrum)):
        msg = (
            f"the {type(pulse).__name__} of a member launched from outside built a "
            "spectrum that is not finite"
        )
        raise TranslationError(msg)
    return spectrum[0, 0]


def measured_shares_in_band(pulse: Pulse, grid: TimeGrid) -> tuple[float, float] | None:
    """Return the two shares of a measured pulse's energy in a grid's active band.

    Read from the data, which are cut to the band as they are built. The first is of
    what exceeds a tenth of the peak spectral density, so that a noise floor across all
    frequencies does not count; the second is of the whole record, so that no faint,
    broad spectrum is left out. The data do not tell a floor from such a spectrum:
    where the two shares differ much, only their owner can.

    Parameters
    ----------
    pulse : Pulse
        A temporal pulse, not a sum.
    grid : TimeGrid
        The run's temporal grid.

    Returns
    -------
    tuple of float or None
        The two shares, in [0, 1]; None for a pulse that is not measured data
        (:class:`~solprop.pulses.DataPulse`, :class:`~solprop.pulses.TimeDataPulse`).

    Examples
    --------
    A narrow line at 800 nm and a fainter, broad one at 500 nm, on a band from 600 nm:

    >>> import numpy as np
    >>> from solprop.constants import C
    >>> from solprop.grid import FieldGrid
    >>> from solprop.pulses import DataPulse
    >>> from solprop.translate.crystal_external import measured_shares_in_band
    >>> omega = np.linspace(1.2e15, 4.2e15, 6001)
    >>> line, broad = (
    ...     np.exp(-(((omega - 2 * np.pi * C / wavelength) / width) ** 2))
    ...     for wavelength, width in ((800e-9, 1e13), (500e-9, 3e14)))
    >>> pulse = DataPulse(
    ...     omega=omega, spectrum=np.sqrt(line + 0.09 * broad) + 0j, energy=1e-6)
    >>> grid = FieldGrid.from_limits(1e-3, 800e-9, (600e-9, 3.2e-6), 600e-15)
    >>> [round(share, 2) for share in measured_shares_in_band(pulse, grid)]
    [1.0, 0.32]
    """
    if isinstance(pulse, DataPulse):
        omega = np.asarray(pulse.omega, dtype=np.float64)
        density = np.abs(pulse.spectrum) ** 2
        power = density * np.gradient(omega)
    elif isinstance(pulse, TimeDataPulse):
        step = float(pulse.t[-1] - pulse.t[0]) / (pulse.t.size - 1)
        # A field exp(-i omega t) lies at minus omega in the transform.
        omega = -2.0 * math.pi * np.fft.fftfreq(pulse.t.size, step)
        density = np.abs(np.fft.fft(pulse.field - np.mean(pulse.field))) ** 2
        density = np.where(omega > 0.0, density, 0.0)
        power = density
    else:
        return None
    active = np.asarray(grid.omega)[grid.active_mask]
    held = (omega >= np.min(active)) & (omega <= np.max(active))
    bright = np.where(density > _MEASURED_PULSE * np.max(density), power, 0.0)
    return (
        float(np.sum(bright[held]) / np.sum(bright)),
        float(np.sum(power[held]) / np.sum(power)),
    )


def share_in_band(
    pulse: Pulse, spectrum: Complex[np.ndarray, "..."], grid: TimeGrid
) -> float:
    """Return the share of a pulse's energy in a grid's active band.

    Of its built spectrum, except for measured data: theirs is the larger of the two
    shares of :func:`measured_shares_in_band`. So neither a noise floor nor a narrow
    line outside the band counts against light in it, and a faint, broad spectrum
    outside the band is taken as noise. A sum's launch warns where the two shares lie on
    either side of one half.

    Parameters
    ----------
    pulse : Pulse
        A temporal pulse, not a sum.
    spectrum : numpy.ndarray
        The spectrum it builds on `grid`, shape (..., n_omega).
    grid : TimeGrid
        The run's temporal grid.

    Returns
    -------
    float
        The share, in [0, 1]; 1.0 for a pulse with no light.

    Examples
    --------
    >>> from solprop.grid import FieldGrid
    >>> from solprop.pulses import GaussianPulse
    >>> from solprop.translate.crystal_external import share_in_band
    >>> grid = FieldGrid.from_limits(1e-3, 800e-9, (600e-9, 1.6e-6), 300e-15)
    >>> for wavelength in (800e-9, 400e-9):
    ...     pulse = GaussianPulse(wavelength=wavelength, fwhm=50e-15, energy=1e-6)
    ...     print(round(share_in_band(pulse, pulse.build(grid), grid), 3))
    1.0
    0.0
    """
    measured = measured_shares_in_band(pulse, grid)
    if measured is not None:
        return max(measured)
    weights = fourier.energy_weights(grid.n_omega, grid.dt, kind=grid.kind)
    power = weights * np.abs(spectrum) ** 2
    whole = float(np.sum(power))
    return float(np.sum(power[..., grid.active_mask])) / whole if whole else 1.0


def outside_amplitudes(  # noqa: PLR0917 - called positionally
    member: LaunchMember,
    grid: TimeGrid,
    space: PlaneWaveGrid | FreeGrid,
    index: Float[np.ndarray, " n_omega"],
    beta1: float,
    spectrum: Complex[np.ndarray, " n_omega"] | None = None,
) -> Complex[np.ndarray, "n_modes 2 n_omega"]:
    """Return an outside member's equal-flux ``(b_s, b_p)`` on every column, unscaled.

    In the kernel (internal) convention: a positive tilt puts the content at negative
    stored ``k^(s)`` (module docstring). Formed a tile of columns at a time, so that
    the memory is the result's and one tile's.

    Parameters
    ----------
    member : LaunchMember
        A member with an :class:`~solprop.crystal.launch.ExternalBeam`: a
        :class:`~solprop.pulses.SpatialPulse` on a line or Cartesian grid, a temporal
        pulse on the plane wave.
    grid : TimeGrid
        The run's temporal grid.
    space : PlaneWaveGrid or FreeGrid
        The run's transverse grid.
    index : numpy.ndarray
        The outside medium's real index per bin
        (:func:`~solprop.translate.crystal_face.outside_index`), shape (n_omega,).
    beta1 : float
        The outside medium's group delay per length at the grid's reference, s/m
        (:func:`outside_group_delay`); it counts with a `propz` only.
    spectrum : numpy.ndarray or None, optional
        The member's :func:`pulse_spectrum`, from a caller that has it. None (the
        default) builds it.

    Returns
    -------
    numpy.ndarray
        Shape (n_modes, 2, n_omega), proportional to V/m by one positive factor; zero
        on samples the outside medium does not propagate and off the active band.

    Raises
    ------
    TranslationError
        For an angle or displacement the grid cannot carry, or a temporal pulse that
        is not one scalar spectrum.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.constants import C
    >>> from solprop.crystal import CrystalLaunch
    >>> from solprop.grid import FieldGrid, LineGrid
    >>> from solprop.pulses import GaussianPulse, SpatialPulse
    >>> from solprop.translate.crystal_external import outside_amplitudes
    >>> grid = FieldGrid.from_limits(1e-3, 800e-9, (500e-9, 1.6e-6), 300e-15)
    >>> space = LineGrid(200e-6, 256)
    >>> pulse = GaussianPulse(wavelength=800e-9, fwhm=50e-15, energy=1e-6)
    >>> launch = CrystalLaunch.external(
    ...     SpatialPulse(pulse, 30e-6), angle=(0.05, 0.0), polarisation="s")
    >>> b = outside_amplitudes(
    ...     launch.members[0], grid, space, np.ones(grid.n_omega), 1 / C)
    >>> column, component, _ = np.unravel_index(np.argmax(np.abs(b)), b.shape)
    >>> bool(space.k_x[column] < 0), int(component)
    (True, 0)
    """
    external = cast("ExternalBeam", member.external)
    beam = member.beam if isinstance(member.beam, SpatialPulse) else None
    _refuse_geometry(external, beam, space)
    active = active_bins(grid)
    spectrum = _spectrum(member, grid, spectrum)[active]
    omega = np.asarray(grid.omega, dtype=np.float64)[active]
    wavenumber = index[active] * omega / C
    axes = beam_axes(external.angle)
    jones = central_polarisation(external)
    phase = _origin_phase(space, beam)
    if beam is not None:
        # A scalar beam's one component sets its phase.
        jones = jones * (beam.jones[0] / abs(beam.jones[0]))
    jones = fourier.to_internal(jones)
    q_x, q_y = crystal_columns(space)
    tiles = list(column_tiles(grid, q_x.size))

    def _frame(tile: slice) -> _BeamFrame:
        return _BeamFrame.of(axes, wavenumber, q_x[tile, None], q_y[tile, None])

    profile = None
    if beam is not None:
        largest = 0.0
        if beam.m > 1:
            largest = max(float(np.max(_frame(tile).radius())) for tile in tiles)
        profile = _beam_profile(
            beam.m, largest * beam.waist, line=isinstance(space, LineGrid)
        )
    out = np.zeros((q_x.size, 2, grid.n_omega), dtype=np.complex128)
    for tile in tiles:
        frame = _frame(tile)
        # sqrt(eta) k'_z / k_z, with eta = c k_z / omega: the equal-flux amplitude of
        # a unit field and the Jacobian.
        scale = np.where(
            frame.live, frame.along * np.sqrt(C / (omega * frame.k_z)), 0.0
        )
        scale = scale * spectrum * phase[tile, None]
        if beam is not None and profile is not None:
            scale = scale * profile(frame.radius() * beam.waist)
            if beam.propz != 0.0:
                carried = (frame.along - beta1 * omega) * beam.propz
                scale = scale * np.exp(-1j * carried)
        out[tile][..., active] = scale[:, None, :] * _projected(
            frame, axes, jones, wavenumber, q_x[tile, None], q_y[tile, None]
        )
    return out


def _projected(  # noqa: PLR0917 - called positionally
    frame: _BeamFrame,
    axes: Float[np.ndarray, "3 3"],
    jones: Complex[np.ndarray, " 2"],
    wavenumber: Float[np.ndarray, " n_active"],
    q_x: Float[np.ndarray, "n_columns 1"],
    q_y: Float[np.ndarray, "n_columns 1"],
) -> Complex[np.ndarray, "n_columns 2 n_active"]:
    """Return ``(E_s, E_p)`` of the beam's unit field on each live sample.

    ``E' = (J_1, J_2, -(kappa' . J) / k'_z)``, turned to the laboratory and projected
    on the column's own ``s_hat`` and ``p_hat = cos(theta) q_hat - sin(theta) z``.
    """
    longitudinal = -(frame.kappa_1 * jones[0] + frame.kappa_2 * jones[1]) / frame.along
    e_x, e_y, e_z = (
        jones[0] * axes[0, i] + jones[1] * axes[1, i] + longitudinal * axes[2, i]
        for i in range(3)
    )
    s_hat, q_hat = sp_frame(q_x, q_y)
    along_q = q_hat[..., 0] * e_x + q_hat[..., 1] * e_y
    e_s = s_hat[..., 0] * e_x + s_hat[..., 1] * e_y
    e_p = (frame.k_z * along_q - np.hypot(q_x, q_y) * e_z) / wavenumber
    return np.stack([e_s, e_p], axis=1)


def _refuse_geometry(
    external: ExternalBeam, beam: SpatialPulse | None, space: PlaneWaveGrid | FreeGrid
) -> None:
    """Refuse an angle or a displacement the transverse grid cannot carry."""
    if isinstance(space, PlaneWaveGrid) and any(external.angle):
        msg = (
            "the plane wave holds the column q = 0 only: a member launched from "
            f"outside takes normal incidence there, got angle={external.angle!r}"
        )
        raise TranslationError(msg)
    if not isinstance(space, LineGrid):
        return
    shift = 0.0 if beam is None else beam.displacement[1]
    if external.angle[1] != 0.0 or shift != 0.0:
        msg = (
            "a line grid is uniform in y: a member launched from outside takes no y "
            f"tilt or displacement there, got angle={external.angle!r} and a "
            f"displacement of {shift!r} m in y"
        )
        raise TranslationError(msg)


def _pulse(member: LaunchMember) -> Pulse:
    """Return the temporal pulse of a member's beam."""
    beam = member.beam
    return cast("Pulse", beam.temporal if isinstance(beam, SpatialPulse) else beam)


def _spectrum(
    member: LaunchMember,
    grid: TimeGrid,
    spectrum: Complex[np.ndarray, " n_omega"] | None,
) -> Complex[np.ndarray, " n_omega"]:
    """Return the member's temporal spectrum: the one a caller has, or a built one."""
    return pulse_spectrum(_pulse(member), grid) if spectrum is None else spectrum


def _origin_phase(
    space: PlaneWaveGrid | FreeGrid, beam: SpatialPulse | None
) -> Complex[np.ndarray, " n_modes"]:
    """Return ``exp(i k^(s) . (r_0 - d))``: the first node as phase origin, displaced.

    Kernel convention: the shift by ``d`` is ``exp(-i k^(s) . d)``.
    """
    if beam is None or isinstance(space, PlaneWaveGrid):
        return np.ones(space.n_columns, dtype=np.complex128)
    x = float(space.x[0]) - beam.displacement[0]
    y = float(space.y[0]) - beam.displacement[1]
    phase = np.exp(1j * space.k_y[:, None] * y) * np.exp(1j * space.k_x[None, :] * x)
    return phase.reshape(-1)


def share_on_no_column(  # noqa: PLR0917 - called positionally
    member: LaunchMember,
    formed: Complex[np.ndarray, "n_modes 2 n_omega"],
    grid: TimeGrid,
    space: PlaneWaveGrid | FreeGrid,
    index: Float[np.ndarray, " n_omega"],
    beta1: float,
    budget: float,
    spectrum: Complex[np.ndarray, " n_omega"] | None = None,
) -> tuple[float, float]:
    """Return the shares of one pulse's energy that are lost outside, or refuse it.

    That on no column of the grid, and that of measured data beyond the time window.

    :func:`outside_amplitudes` samples the beam on the grid's columns, so the plane
    waves beyond the outermost columns, and those a steep beam sends away from the face,
    appear nowhere in it: a beam wholly off the grid leaves no trace. Their energy is
    integrated in the beam's own frame, summed over the active bins. Three refusals, in
    this order:

    - more than `budget` of the energy on no column. It comes first, as a beam cut at
      the grid's transverse band also fills the window, whose refusal would name the
      wrong remedy;
    - a beam that would wrap (:func:`refuse_wrap`);
    - a column on grazing, or next to it, that misreads the beam's energies by more than
      `budget` and 1e-6. ``|b|^2`` grows as ``1 / k_z`` there: its integral is finite,
      but one column that lands on ``k_z = 0`` to rounding can outweigh all the others
      in its bin, and the scaling to the request then takes the energy from the other
      bins. It comes after the window, whose images also change the columns' sums.

    Parameters
    ----------
    member : LaunchMember
        A member launched from outside, of one pulse: the pulses of a sum are each a
        beam of their own, with their own energy, and are judged one by one.
    formed : numpy.ndarray
        Its amplitudes as :func:`outside_amplitudes` returns them, unscaled.
    grid : TimeGrid
        The run's temporal grid, whose active band alone is judged.
    space : PlaneWaveGrid or FreeGrid
        The run's transverse grid; the plane wave loses nothing.
    index : numpy.ndarray
        The outside medium's real index per bin, shape (n_omega,).
    beta1 : float
        The outside medium's group delay per length at the grid's reference, s/m.
    budget : float
        The launch budget in force, a share of the energy.
    spectrum : numpy.ndarray or None, optional
        The member's :func:`pulse_spectrum`, from a caller that has it. None (the
        default) builds it.

    Returns
    -------
    tuple of float
        The share on no column, in [0, `budget`]; exactly 0.0 for a beam whose cone lies
        inside the grid's limits at every bin, which is not integrated. Then the share
        :func:`refuse_wrap` returns.

    Raises
    ------
    TranslationError
        For each of the three.

    Examples
    --------
    A beam at 0.3 rad on a spacing of 1.5 um, whose columns end at 0.27 rad for its
    800 nm: none of it is on the grid.

    >>> from solprop.constants import C
    >>> from solprop.crystal import CrystalLaunch
    >>> from solprop.grid import FieldGrid, LineGrid
    >>> from solprop.pulses import GaussianPulse, SpatialPulse
    >>> from solprop.spatial import SpatialMedium
    >>> from solprop.translate.crystal_external import (
    ...     outside_amplitudes, share_on_no_column)
    >>> from solprop.translate.crystal_face import outside_index
    >>> grid = FieldGrid.from_limits(1e-3, 800e-9, (600e-9, 1.2e-6), 600e-15)
    >>> pulse = GaussianPulse(wavelength=800e-9, fwhm=80e-15, energy=1e-6)
    >>> member = CrystalLaunch.external(SpatialPulse(pulse, 40e-6),
    ...     angle=(0.3, 0.0), polarisation="s").members[0]
    >>> run = grid, LineGrid(300e-6, 400), outside_index(SpatialMedium(), grid), 1 / C
    >>> formed = outside_amplitudes(member, *run)
    >>> share_on_no_column(member, formed, *run, budget=0.6)
    Traceback (most recent call last):
        ...
    solprop.exceptions.TranslationError: the launch member from outside has 1.000e+00...
    """
    spectrum = _spectrum(member, grid, spectrum)
    energy = _beam_energy(member, grid, space, index, spectrum)
    if energy is None:
        return 0.0, refuse_wrap(member, formed, grid, space, index, beta1, spectrum)
    band, grazing = energy.unreached
    share = band + grazing
    if share > budget:
        if band >= grazing:
            where = "beyond the grid's transverse band"
            remedy = (
                "sample each transverse axis more finely (a wavelength lambda at an "
                "angle theta needs a spacing below lambda / (2 n sin(theta)), and "
                "below product_margin times that for the product box, less the beam's "
                "own divergence), or use a smaller angle"
            )
        else:
            where = "past grazing, away from the face"
            remedy = (
                "use a smaller angle or a wider waist, as finer sampling does not help"
            )
        msg = (
            f"the launch member from outside has {share:.3e} of its energy in the "
            f"active band on no column of the grid, above the launch budget of "
            f"{budget:.3e}, most of it {where}: {remedy}"
        )
        raise TranslationError(msg)
    late = refuse_wrap(member, formed, grid, space, index, beta1, spectrum)
    error = _column_error(energy, formed, grid, space)
    allowed = max(budget, _COLUMN_ERROR)
    if error > allowed:
        window = "window"
        if not isinstance(space, LineGrid):
            tilts = cast("ExternalBeam", member.external).angle
            window += " along y" if abs(tilts[1]) > abs(tilts[0]) else " along x"
        msg = (
            "a column of the grid falls on grazing, k_z = 0 in the outside medium, or "
            "next to it, where the launch member from outside still has light: the "
            f"columns' energy per frequency is off by {error:.3e} of the beam's, above "
            f"{allowed:.3e}. Change the {window} by a fraction of a wavelength (more "
            "points in the same window leave its columns where they are), or use a "
            "smaller angle or a wider waist"
        )
        raise TranslationError(msg)
    return share, late


class _BeamEnergy(NamedTuple):
    """An outside beam's own energy per active bin, before a grid samples it.

    On the scale of :func:`outside_amplitudes`, each shape (n_active,): of every plane
    wave, of those beyond the outermost columns, of those that go away from the face or
    along it, and whether the beam's cone reaches grazing. ``whole - band - grazing`` is
    what the columns' ``|b|^2`` should sum to.
    """

    whole: Float[np.ndarray, " n_active"]
    band: Float[np.ndarray, " n_active"]
    grazing: Float[np.ndarray, " n_active"]
    steep: Bool[np.ndarray, " n_active"]

    @property
    def unreached(self) -> tuple[float, float]:
        """The shares beyond the columns and past grazing; zero for a dark beam."""
        total = float(np.sum(self.whole))
        if total == 0.0:
            return 0.0, 0.0
        return float(np.sum(self.band)) / total, float(np.sum(self.grazing)) / total


def _beam_energy(
    member: LaunchMember,
    grid: TimeGrid,
    space: PlaneWaveGrid | FreeGrid,
    index: Float[np.ndarray, " n_omega"],
    spectrum: Complex[np.ndarray, " n_omega"],
) -> _BeamEnergy | None:
    """Return an outside beam's energy per bin, integrated in its own frame.

    None, without integrating, for the plane wave and for a beam whose cone lies inside
    the limits at every bin. A plane wave at ``theta'`` from the axis carries ``n_a
    cos(theta') |E'|^2`` per ``d^2 kappa'`` (``d kappa'`` on a line), what the columns'
    ``|b|^2`` sum to when divided by the area ``dk_x dk_y`` (the step ``dk_x``) that a
    column stands for. Along each azimuth about the axis the limits are met at angles
    known in closed form, and the energy between two angles is read from a cumulative
    table. Energy beyond the cone that holds all but a rounding unit is left out.
    """
    beam = member.beam
    if isinstance(space, PlaneWaveGrid) or not isinstance(beam, SpatialPulse):
        return None
    external = cast("ExternalBeam", member.external)
    line = isinstance(space, LineGrid)
    active = active_bins(grid)
    omega = np.asarray(grid.omega, dtype=np.float64)[active]
    wavenumber = index[active] * omega / C
    axes = beam_axes(external.angle)
    normals, limits = _column_limits(space)
    s, squared = _beam_support(beam, float(np.max(wavenumber)), line=line)
    # The largest component along each limit's normal of a direction in the cone.
    cone = np.arcsin(np.minimum(s[-1] / (wavenumber * beam.waist), 1.0))
    apart = np.arccos(np.clip(normals @ axes[2], -1.0, 1.0))
    reach = np.cos(np.maximum(apart - cone[:, None], 0.0))
    beyond = wavenumber[:, None] * reach > limits
    clipped = np.any(beyond, axis=1)
    if not np.any(clipped):
        return None
    rays = _Rays.about(axes, central_polarisation(external), line=line)
    weights = fourier.energy_weights(grid.n_omega, grid.dt, kind=grid.kind)[active]
    # The tables are over s = kappa' w, and the columns' weights are all one.
    area = float(space.k_x[1] - space.k_x[0]) * beam.waist
    if not line:
        area *= float(space.k_y[1] - space.k_y[0]) * beam.waist
    scale = 0.5 * EPS0 * C * float(space.spectral_weights[0]) / area
    flux = np.abs(spectrum[active]) ** 2 * weights
    flux = scale * flux * index[active]
    whole, lost = np.zeros(active.size), np.zeros((active.size, 2))
    for at in np.flatnonzero(flux):
        table = _ConeEnergy.of(s, squared, wavenumber[at] * beam.waist, line=line)
        whole[at] = flux[at] * rays.whole(table)
        if clipped[at]:
            lost[at] = flux[at] * rays.lost(table, normals, limits / wavenumber[at])
    return _BeamEnergy(whole, lost[:, 0], lost[:, 1], beyond[:, -1])


def _column_error(
    energy: _BeamEnergy,
    formed: Complex[np.ndarray, "n_modes 2 n_omega"],
    grid: TimeGrid,
    space: PlaneWaveGrid | FreeGrid,
) -> float:
    """Return how far the columns' energies are from a steep beam's own.

    ``sum |S_b - I_b| / sum I_b``, with ``S_b`` the columns' energy and ``I_b`` the
    beam's own less what no column stands for. The first sum is over the bins whose cone
    reaches grazing, the second over all. Zero for a beam that reaches grazing nowhere.
    """
    carried = energy.whole - energy.band - energy.grazing
    total = float(np.sum(carried))
    if total <= 0.0 or not np.any(energy.steep):
        return 0.0
    found = np.sum(equal_flux_energy(formed, grid, space), axis=0)[active_bins(grid)]
    return float(np.sum(np.abs(found - carried)[energy.steep])) / total


def _column_limits(
    space: FreeGrid,
) -> tuple[Float[np.ndarray, "n_limits 3"], Float[np.ndarray, " n_limits"]]:
    """Return the limits ``normal . k <= limit`` (rad/m) that the columns set on ``k``.

    The outermost columns' physical wavevectors, then ``k_z >= 0``, last. Each side of
    an axis has its own: an even axis ends a step sooner on one.
    """
    normals, limits = [], []
    for axis, q in enumerate(crystal_columns(space)):
        if axis == 1 and isinstance(space, LineGrid):
            continue  # uniform in y, and so are the beam's plane waves
        for sign in (1.0, -1.0):
            normals.append(sign * np.eye(3)[axis])
            limits.append(float(np.max(sign * q)))
    return np.array([*normals, [0.0, 0.0, -1.0]]), np.array([*limits, 0.0])


def _beam_support(
    beam: SpatialPulse, largest: float, *, line: bool
) -> tuple[Float[np.ndarray, " n_s"], Float[np.ndarray, " n_s"]]:
    """Return ``s = kappa' w`` and the squared spectrum there, out to the beam's end.

    `largest` is the largest wavenumber, rad/m. What lies beyond the end is under a
    rounding unit of ``int S^2 d^2 kappa'``.
    """
    top = largest * beam.waist
    s = _TABLE_SPACING * np.arange(math.ceil(top / _TABLE_SPACING) + 1)
    squared = _beam_profile(beam.m, top, line=line)(s) ** 2
    density = squared if line else squared * s
    beyond = np.cumsum(density[::-1])[::-1]
    count = int(np.count_nonzero(beyond > np.finfo(float).eps * beyond[0])) + 1
    return s[:count], squared[:count]


class _ConeEnergy(NamedTuple):
    """The energy of one bin's plane waves beyond an angle from a beam's axis.

    Per unit azimuth. `across` is of the part of ``cos(theta') |E'|^2`` that does not
    depend on the azimuth, ``cos(theta')``; `along` of ``sin^2(theta') / cos(theta')``,
    which the longitudinal field adds times ``|J . e|^2`` in the direction ``e``.
    """

    angle: Float[np.ndarray, " n_angles"]
    across: Float[np.ndarray, " n_angles"]
    along: Float[np.ndarray, " n_angles"]

    @classmethod
    def of(
        cls,
        s: Float[np.ndarray, " n_s"],
        squared: Float[np.ndarray, " n_s"],
        size: float,
        *,
        line: bool,
    ) -> "_ConeEnergy":
        """Integrate from the outside in, for a beam of `size` ``k w``."""
        # A tightly focused beam ends at 90 degrees, before its spectrum does.
        # The last step is half a spacing at least, as the rule divides by the steps.
        inside = int(np.searchsorted(s, size - 0.5 * _TABLE_SPACING))
        if inside < s.size:
            squared = np.append(squared[:inside], np.interp(size, s, squared))
            s = np.append(s[:inside], size)
        angle = np.arcsin(np.minimum(s / size, 1.0))
        # ds = k w cos(theta') dtheta', which also takes the 1 / cos(theta') away.
        density = size * squared if line else size * squared * s

        def _beyond(values: np.ndarray) -> np.ndarray:
            # From the outside in, so that a small outer part keeps its own accuracy.
            inward = cumulative_simpson(values[::-1], x=-angle[::-1], initial=0.0)
            return inward[::-1]

        return cls(
            angle,
            _beyond(density * np.cos(angle) ** 2),
            _beyond(density * np.sin(angle) ** 2),
        )


class _Rays(NamedTuple):
    """Azimuths about a beam's axis ``u``: two on a line, `_AZIMUTHS` round a beam.

    `directions` are the unit vectors ``e`` across the axis, laboratory components,
    `along` is ``|J . e|^2``, and `weight` the azimuth each stands for.
    """

    axis: Float[np.ndarray, " 3"]
    directions: Float[np.ndarray, "n_rays 3"]
    along: Float[np.ndarray, " n_rays"]
    weight: float

    @classmethod
    def about(
        cls,
        axes: Float[np.ndarray, "3 3"],
        jones: Complex[np.ndarray, " 2"],
        *,
        line: bool,
    ) -> "_Rays":
        """Place the azimuths about a beam's axes, its unit Jones vector `jones`."""
        if line:
            own, weight = np.array([[1.0, 0.0], [-1.0, 0.0]]), 1.0
        else:
            weight = 2.0 * math.pi / _AZIMUTHS
            azimuth = weight * (np.arange(_AZIMUTHS) + 0.5)
            own = np.stack([np.cos(azimuth), np.sin(azimuth)], axis=1)
        return cls(axes[2], own @ axes[:2], np.abs(own @ jones) ** 2, weight)

    def whole(self, table: _ConeEnergy) -> float:
        """Return the energy of the whole beam."""
        along = np.sum(self.along) * table.along[0]
        return float(self.weight * (self.along.size * table.across[0] + along))

    def lost(
        self,
        table: _ConeEnergy,
        normals: Float[np.ndarray, "n_limits 3"],
        cosines: Float[np.ndarray, " n_limits"],
    ) -> Float[np.ndarray, " 2"]:
        """Return the energy beyond the columns' limits, and beyond grazing.

        The directions ``d = cos(theta') u + sin(theta') e`` of one ray meet the limit
        ``normal . d = cosine`` at two angles; as no cosine is negative, a turn more
        would not bring either into the cone's 0 to 90 degrees. Between neighbouring
        angles of all the limits a ray is wholly inside or wholly outside each.
        """
        on_axis, across = normals @ self.axis, self.directions @ normals.T
        size = np.maximum(np.hypot(on_axis, across), np.finfo(float).tiny)
        nearest = np.arctan2(across, on_axis)
        half = np.arccos(np.clip(cosines / size, -1.0, 1.0))
        met = np.concatenate([nearest - half, nearest + half], axis=1)
        end = float(table.angle[-1])
        ends = np.zeros((met.shape[0], 1)), np.full((met.shape[0], 1), end)
        angles = np.concatenate([np.clip(met, 0.0, end), *ends], 1)
        angles = np.sort(angles, axis=1)
        middle = 0.5 * (angles[:, 1:] + angles[:, :-1])[..., None]
        direction = np.cos(middle) * self.axis + (
            np.sin(middle) * self.directions[:, None, :]
        )
        over = direction @ normals.T > cosines
        grazing = over[..., -1]
        band = np.any(over[..., :-1], axis=-1) & ~grazing
        beyond = np.interp(angles, table.angle, table.across)
        beyond += self.along[:, None] * np.interp(angles, table.angle, table.along)
        energy = self.weight * (beyond[:, :-1] - beyond[:, 1:])
        return np.array([np.sum(energy[band]), np.sum(energy[grazing])])


def refuse_wrap(  # noqa: PLR0917 - called positionally
    member: LaunchMember,
    formed: Complex[np.ndarray, "n_modes 2 n_omega"],
    grid: TimeGrid,
    space: PlaneWaveGrid | FreeGrid,
    index: Float[np.ndarray, " n_omega"],
    beta1: float,
    spectrum: Complex[np.ndarray, " n_omega"] | None = None,
) -> float:
    """Refuse one pulse from outside that would wrap round the time or space window.

    The beam is written in closed form on the columns and bins of periodic windows, so
    nothing else reports a part that leaves one. In order (SEP 62 section 4.5): its
    centre lies inside the space window; the fluence of its transverse field at the
    window's edge is at most 1e-6 of the peak
    (:func:`~solprop.pulses.reaches_window_edge`); the delay of the pulse front
    across its footprint is at most half the time window; and a pulse that arrives away
    from the window's centre keeps inside the window. The delay of the front is
    ``2 (L + C)``:

    - ``L = n_a X sin(theta_a) / c``, the tilt's. ``X`` is the largest distance from
      the beam's centre, along the plane of incidence, of a node whose fluence exceeds
      1e-6 of the peak, plus one node spacing: the formed beam's own width, `propz` and
      shape included.
    - ``C = n_a |propz| (1 / cos(theta'_e) - 1) / c``, the divergence's, which SEP 62
      section 4.5 does not have. A plane wave at the angle ``theta'`` to the beam's axis
      is later than the axis by this much after `propz`, at every node, whatever the
      beam's shape. ``theta'_e`` is the angle beyond which 1e-6 of the beam's energy
      lies, read on the formed amplitudes at the strongest bin. At the waist ``C = 0``.

    In both terms ``n_a`` is the phase index, the largest over the occupied bins, while
    the front moves with the group index: about 1 % more in silica, inside the rule's
    factor of two.

    The last rule, which section 4.5 does not have, is ``T + L + C`` at most half the
    window. ``T`` is the furthest the pulse reaches from the window's centre:
    the reach of the pulse without its delay and phases, beyond which 1e-6 of the
    energy lies, plus the largest group delay that they and the outside medium over
    `propz` together give a bin holding light (all but 1e-6 of the energy). The group
    delays are read from the phases and not from a field, which a delay of a whole
    window leaves unchanged. The rule is for a pulse that they move by a time step or
    more: one at the centre is held to the rule of the front alone, however short its
    window.

    Measured data (:class:`~solprop.pulses.DataPulse`,
    :class:`~solprop.pulses.TimeDataPulse`) hold a delay and phases of their own. Such a
    pulse is formed on a window at least eight times longer with those, `phases`, `t0`
    and `propz` together, so that one may undo another, and ``T`` is the furthest time
    at which its power exceeds a tenth of its peak, whether it is moved or not. Fainter
    light, a noise floor or a second pulse, is never refused: the share of the energy
    beyond the window is returned, over the footprint and with the delay of its tilt,
    but not that of the divergence. To take a noise floor away, cut a record to the
    pulse, or subtract the noise floor and taper the dark part of a spectrum to zero. A
    spike of noise above a tenth of the peak counts as the pulse.

    A delay inside a pulse class of the caller's own, or inside the shape of a
    :class:`~solprop.pulses.CustomPulse`, is not known, and does not count as moving
    the pulse: alone it is never refused. Where something else moves the pulse, its
    reach includes that delay as the field on the grid shows it, wrapped or not.

    Parameters
    ----------
    member : LaunchMember
        A member launched from outside, of one pulse: the pulses of a sum are judged
        one by one, each by its own energy.
    formed : numpy.ndarray
        Its amplitudes (:func:`outside_amplitudes`), any scale.
    grid : TimeGrid
        The run's temporal grid.
    space : PlaneWaveGrid or FreeGrid
        The run's transverse grid; the plane wave has no edge and no tilt, and only
        its pulse's arrival is held.
    index : numpy.ndarray
        The outside medium's real index per bin, shape (n_omega,).
    beta1 : float
        The outside medium's group delay per length at the grid's reference, s/m.
    spectrum : numpy.ndarray or None, optional
        The member's :func:`pulse_spectrum`, from a caller that has it. None (the
        default) builds it.

    Returns
    -------
    float
        The share of a measured pulse's energy beyond the time window; 0.0 for a pulse
        that is not measured data.

    Raises
    ------
    TranslationError
        For a beam that would wrap.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.constants import C
    >>> from solprop.crystal import CrystalLaunch
    >>> from solprop.grid import FieldGrid, LineGrid
    >>> from solprop.pulses import GaussianPulse, SpatialPulse
    >>> from solprop.translate.crystal_external import outside_amplitudes, refuse_wrap
    >>> grid = FieldGrid.from_limits(1e-3, 800e-9, (500e-9, 1.6e-6), 300e-15)
    >>> space, index = LineGrid(200e-6, 256), np.ones(grid.n_omega)
    >>> pulse = GaussianPulse(wavelength=800e-9, fwhm=50e-15, energy=1e-6)
    >>> member = CrystalLaunch.external(SpatialPulse(pulse, 100e-6),
    ...     angle=(0.0, 0.0), polarisation="s").members[0]
    >>> formed = outside_amplitudes(member, grid, space, index, 1 / C)
    >>> refuse_wrap(member, formed, grid, space, index, 1 / C)
    Traceback (most recent call last):
        ...
    solprop.exceptions.TranslationError: the beam from outside, displaced by ...
    """
    beam = member.beam
    spectrum = _spectrum(member, grid, spectrum)
    if isinstance(space, PlaneWaveGrid) or not isinstance(beam, SpatialPulse):
        front = _Front(0.0, 0.0, np.zeros(1), np.ones(1))
        return _refuse_late_arrival(member, front, index, grid, beta1, spectrum)
    external = cast("ExternalBeam", member.external)
    d_x, d_y = beam.displacement
    # A line has no window in y, and takes no displacement along it.
    if abs(d_x) >= space.radius_x or (
        not isinstance(space, LineGrid) and abs(d_y) >= space.radius_y
    ):
        msg = (
            "the centre of the beam from outside lies outside the window, displaced "
            f"by {beam.displacement} m: keep it inside the window or widen the grid"
        )
        raise TranslationError(msg)
    fluence = refuse_window_edge(
        sp_to_transverse(formed, index, grid, space),
        grid,
        space,
        beam=f"from outside, displaced by {beam.displacement} m at {external.angle!r}",
        plane="face",
    )
    if not np.any(fluence):
        # No light in the band: the launch's realisation refuses it for that.
        return 0.0
    front = _front_delays(member, formed, fluence, space, index, grid)
    tilt, divergence = front.tilt, front.divergence
    delay = 2.0 * (tilt + divergence)
    span = float(grid.t[-1] - grid.t[0])
    if delay > span / 2.0:
        if divergence > tilt:
            cause = f"propz={beam.propz!r} m curves the pulse front, delaying it"
            remedy = "a beam nearer its waist or a wider waist"
        else:
            cause = f"the angle {external.angle!r} rad delays the pulse front"
            remedy = "a smaller beam or angle"
        msg = (
            f"{cause} by {delay:.3g} s across the beam's footprint, more than half of "
            f"the {span:.3g} s time window, so that the pulse would wrap round it: "
            f"widen the window, or use {remedy}"
        )
        raise TranslationError(msg)
    return _refuse_late_arrival(member, front, index, grid, beta1, spectrum)


class _Front(NamedTuple):
    """How late a pulse front is across the beam, s.

    ``L`` and ``C`` of :func:`refuse_wrap`, both nonnegative, and the tilt's signed
    delay at each node of the footprint beside the node's fluence.
    """

    tilt: float
    divergence: float
    delays: Float[np.ndarray, " n_inside"]
    fluence: Float[np.ndarray, " n_inside"]


def _refuse_late_arrival(  # noqa: PLR0917 - called positionally
    member: LaunchMember,
    front: _Front,
    index: Float[np.ndarray, " n_omega"],
    grid: TimeGrid,
    beta1: float,
    spectrum: Complex[np.ndarray, " n_omega"],
) -> float:
    """Refuse a pulse that its delay, phases or `propz` carry past the window's end.

    Return the share of a measured pulse's energy beyond the window.
    """
    span = float(grid.t[-1] - grid.t[0])
    arrival = _arrival(member, grid, index, front, beta1, spectrum)
    tilt, divergence = front.tilt, front.divergence
    reach = arrival.reach + tilt + divergence
    if reach <= span / 2.0:
        return arrival.beyond
    beam = member.beam
    propz = beam.propz if isinstance(beam, SpatialPulse) else 0.0
    angle = cast("ExternalBeam", member.external).angle
    causes = [
        *arrival.causes,
        _Cause(
            tilt,
            f"the angle {angle!r} rad delays the pulse front by",
            "a smaller beam or angle",
        ),
        _Cause(
            divergence,
            f"propz={propz!r} m curves the pulse front, delaying it by",
            "a beam nearer its waist or a wider waist",
        ),
    ]
    time, cause, remedy = max(causes, key=lambda entry: entry.time)
    if arrival.off_centre is not None:
        if reach - arrival.off_centre.time <= span / 2.0:
            time, cause, remedy = arrival.off_centre
        elif arrival.off_centre.time >= grid.dt:
            remedy = f"{remedy}, together with {arrival.off_centre.remedy}"
        remedy = (
            f"{remedy}. A spike of noise above a tenth of the peak power counts as the "
            "pulse and can cause this: if there is one, cut the record to the pulse"
        )
    msg = (
        f"{cause} {time:.3g} s: with its own length and every other delay the pulse "
        f"reaches {reach:.3g} s from the window's centre, more than half of the "
        f"{span:.3g} s time window, and would wrap round it: widen the window, or use "
        f"{remedy}"
    )
    raise TranslationError(msg)


class _Cause(NamedTuple):
    """One thing that brings a pulse near the window's end: s, its name, a remedy."""

    time: float
    name: str
    remedy: str


class _Arrival(NamedTuple):
    """How far from the window's centre a pulse reaches in time, s, and what does it.

    For measured data `off_centre` is the part of the reach that a delay takes away, and
    `beyond` the share of the energy outside the window.
    """

    reach: float
    causes: tuple[_Cause, ...]
    off_centre: _Cause | None = None
    beyond: float = 0.0


def _arrival(  # noqa: PLR0917 - called positionally
    member: LaunchMember,
    grid: TimeGrid,
    index: Float[np.ndarray, " n_omega"],
    front: _Front,
    beta1: float,
    spectrum: Complex[np.ndarray, " n_omega"],
) -> _Arrival:
    """Return the reach of a member's pulse, zero for one that is not moved."""
    active = active_bins(grid)
    active = active[np.argsort(np.asarray(grid.omega)[active])]
    omega = np.asarray(grid.omega, dtype=np.float64)[active]
    beam = member.beam
    outside = _Outside(active, omega, np.zeros(omega.size), 0.0)
    if isinstance(beam, SpatialPulse):
        wavenumber = index[active] * omega / C
        carried = beam.propz * (np.gradient(wavenumber, omega) - beta1)
        outside = _Outside(active, omega, carried, beam.propz)
    pulse = _pulse(member)
    if isinstance(pulse, DataPulse | TimeDataPulse):
        return _measured_arrival(pulse, grid, outside, front)
    return _stated_arrival(pulse, spectrum, grid, outside)


class _Outside(NamedTuple):
    """The group delay, s, that the outside medium adds over `propz`, m.

    On the active bins `active`, in the order of rising `omega`.
    """

    active: Int[np.ndarray, " n_active"]
    omega: Float[np.ndarray, " n_active"]
    delay: Float[np.ndarray, " n_active"]
    propz: float


def _stated_phase(
    pulse: ShapedPulse | DataPulse | TimeDataPulse,
    omega: Float[np.ndarray, " n_omega"],
    wavelength: float,
) -> Float[np.ndarray, " n_omega"]:
    """Return the optics-convention phase of a pulse's `phases` and `t0`, rad."""
    phases = np.asarray(pulse.phases, dtype=np.float64)
    return taylor_phase(omega, phases, 2.0 * math.pi * C / wavelength, pulse.t0)


def _stated_arrival(
    pulse: Pulse,
    spectrum: Complex[np.ndarray, " n_omega"],
    grid: TimeGrid,
    outside: _Outside,
) -> _Arrival:
    """Return the reach of a pulse whose whole delay is stated.

    That of the pulse without its delay and phases, plus the largest group delay that
    they and `propz` together give a bin holding light.
    """
    phase = np.zeros(grid.n_omega)
    if isinstance(pulse, ShapedPulse):
        phase = _stated_phase(pulse, np.asarray(grid.omega), pulse.wavelength)
    weights = fourier.energy_weights(grid.n_omega, grid.dt, kind=grid.kind)
    power = weights * np.abs(spectrum) ** 2
    allowed = _ARRIVAL_SHARE * float(np.sum(power))
    power = power[outside.active]
    faintest = np.argsort(power)
    holds = np.zeros(power.size, dtype=bool)
    holds[faintest] = np.cumsum(power[faintest]) > allowed
    stated = np.gradient(phase[outside.active], outside.omega)
    moved = np.where(holds, np.abs(stated + outside.delay), 0.0)
    at = int(np.argmax(moved))
    if moved[at] < grid.dt:
        return _Arrival(0.0, ())
    # The kernel's spectrum carries the conjugate of the optics-convention phase.
    power_t = _power_in_time(spectrum * np.exp(1j * phase), grid)
    away = np.abs(np.asarray(grid.t))
    outermost = np.argsort(away)[::-1]
    beyond = np.cumsum(power_t[outermost]) * grid.dt
    own = float(away[outermost[int(np.argmax(beyond > allowed))]])
    causes = (
        _Cause(
            abs(float(stated[at])),
            "the pulse's own delay and phases move its light by",
            "a t0 nearer zero or weaker phases",
        ),
        _Cause(
            abs(float(outside.delay[at])),
            f"propz={outside.propz!r} m in the outside medium moves the pulse's light "
            "by",
            "a propz nearer zero",
        ),
    )
    return _Arrival(own + float(moved[at]), causes)


def _measured_arrival(
    pulse: DataPulse | TimeDataPulse, grid: TimeGrid, outside: _Outside, front: _Front
) -> _Arrival:
    """Return the reach of a pulse of measured data, all its delays together.

    The data hold a delay and phases that no parameter states, so the pulse is formed
    with `phases`, `t0` and `propz` on a window several times longer, about the time its
    light is centred at, and the pulse is read there above the noise.
    """
    window = grid.n_t * grid.dt
    centre, length = _data_delay(pulse)
    long = _longer(grid, _LONGER_WINDOW + 2 * math.ceil(length / window))
    omega = np.asarray(long.omega, dtype=np.float64)
    order = np.argsort(omega)
    carried = np.empty(omega.size)
    carried[order] = cumulative_trapezoid(
        np.interp(omega[order], outside.omega, outside.delay), omega[order], initial=0
    )
    phase = _stated_phase(pulse, omega, pulse.reference_wavelength) + carried
    bare = dataclasses.replace(pulse, t0=0.0, phases=())
    spectrum = np.asarray(bare.build(long), dtype=np.complex128)[0, 0]
    power = np.abs(spectrum[order]) ** 2
    added = np.gradient(phase[order], omega[order])
    centre += float(np.sum(power * added) / np.sum(power))
    # The kernel's spectrum carries the conjugate of the optics-convention phase.
    formed = spectrum * np.exp(-1j * (phase - (omega - grid.omega0) * centre))
    in_time = _power_in_time(formed, long)
    times = centre + np.asarray(long.t)
    pulse_times = times[in_time > _MEASURED_PULSE * np.max(in_time)]
    first, last = float(pulse_times[0]), float(pulse_times[-1])
    middle, half = 0.5 * (first + last), 0.5 * (last - first)
    # Taken off t0, the middle leaves the least reach a delay can give.
    t0 = pulse.t0 - middle
    off_centre = _Cause(
        abs(middle),
        "the delay in the measured data, t0, phases and propz together centre the "
        "pulse at a time off zero by",
        f"t0={t0:.4g} s, which centres it"
        if abs(t0) < 0.5 * window
        else f"data whose own delay is taken out, {middle:.4g} s",
    )
    length = _Cause(
        half,
        "the measured pulse, with its phases and propz, lasts on either side of its "
        "middle for",
        "phases that undo its chirp, if it has one",
    )
    # The share before each time, and so outside the window at a node that the light
    # reaches later by the front's delay.
    before = np.cumsum(in_time) / np.sum(in_time)
    outside_window = np.interp(-0.5 * window - front.delays, times, before) + (
        1.0 - np.interp(0.5 * window - front.delays, times, before)
    )
    beyond = float(np.average(outside_window, weights=front.fluence))
    return _Arrival(max(-first, last), (length,), off_centre, beyond)


def _data_delay(pulse: DataPulse | TimeDataPulse) -> tuple[float, float]:
    """Return when the light of measured data is centred and how long the data last, s.

    Without `phases` and `t0`. A spectrum's length is not known from its samples: 0.
    """
    if isinstance(pulse, TimeDataPulse):
        power = np.abs(pulse.field - np.mean(pulse.field)) ** 2
        centre = float(np.sum(power * pulse.t) / np.sum(power))
        return centre, float(pulse.t[-1] - pulse.t[0])
    phase = pulse.spectral_phase
    if phase is None:
        phase = np.unwrap(np.angle(pulse.spectrum))
    power = np.abs(pulse.spectrum) ** 2
    delay = np.gradient(phase, pulse.omega)
    return float(np.sum(power * delay) / np.sum(power)), 0.0


def _longer(grid: TimeGrid, times: int) -> TimeGrid:
    """Return the grid with its windows `times` as long, at the same steps in time."""

    def spread(n: int) -> Float[np.ndarray, " n"]:
        if grid.kind == "field":
            return np.arange(n // 2 + 1) * grid.d_omega / times
        return grid.omega0 + np.fft.fftfreq(n, 1.0 / n) * grid.d_omega / times

    n_t, n_to = times * grid.n_t, times * grid.n_to
    return dataclasses.replace(
        grid,
        t=(np.arange(n_t) - n_t // 2) * grid.dt,
        omega=spread(n_t),
        t_fine=(np.arange(n_to) - n_to // 2) * grid.dt_fine,
        omega_fine=spread(n_to),
    )


def _power_in_time(
    spectrum: Complex[np.ndarray, " n_omega"], grid: TimeGrid
) -> Float[np.ndarray, " n_t"]:
    """Return a stored spectrum's power on the grid's times, W."""
    samples = fourier.inverse(spectrum, kind=grid.kind)
    if grid.kind == "field":
        samples = fourier.analytic_signal(np.real(samples))
    return np.abs(samples) ** 2


def _front_delays(  # noqa: PLR0917 - called positionally
    member: LaunchMember,
    formed: Complex[np.ndarray, "n_modes 2 n_omega"],
    fluence: Float[np.ndarray, "n_y n_x"],
    space: FreeGrid,
    index: Float[np.ndarray, " n_omega"],
    grid: TimeGrid,
) -> _Front:
    """Return how late the beam's light is, by its tilt and by its divergence."""
    beam = cast("SpatialPulse", member.beam)
    angle = cast("ExternalBeam", member.external).angle
    sin_x, sin_y = abs(math.sin(angle[0])), abs(math.sin(angle[1]))
    x = (space.x - beam.displacement[0])[None, :]
    y = (space.y - beam.displacement[1])[:, None]
    inside = fluence > _FOOTPRINT_FLUENCE * np.max(fluence)
    # The distance along the plane of incidence times sin(theta_a).
    projection = (x * math.sin(angle[0]) + y * math.sin(angle[1]))[inside]
    along = float(np.max(np.abs(projection)))
    # One node further: the footprint ends between two nodes. A line has one y.
    along += sin_x * float(space.x[1] - space.x[0])
    if sin_y != 0.0:
        along += sin_y * float(space.y[1] - space.y[0])
    energy = np.sum(equal_flux_energy(formed, grid, space), axis=0)
    strongest = int(np.argmax(energy))
    occupied = energy > _OCCUPIED_BIN * energy[strongest]
    slowness = float(np.max(index[occupied])) / C
    wavenumber = np.array([index[strongest] * grid.omega[strongest] / C])
    cosine = _edge_cosine(formed[..., strongest], beam_axes(angle), wavenumber, space)
    return _Front(
        slowness * along,
        slowness * abs(beam.propz) * (1.0 / cosine - 1.0),
        slowness * projection,
        fluence[inside],
    )


def _edge_cosine(
    amplitudes: Complex[np.ndarray, "n_modes 2"],
    axes: Float[np.ndarray, "3 3"],
    wavenumber: Float[np.ndarray, " 1"],
    space: FreeGrid,
) -> float:
    """Return ``cos(theta')`` of the cone about a beam's axis that holds its light.

    All but :data:`_DIVERGED_SHARE` of one bin's energy. The columns of these grids
    weigh alike.
    """
    q_x, q_y = crystal_columns(space)
    frame = _BeamFrame.of(axes, wavenumber, q_x[:, None], q_y[:, None])
    power = np.sum(np.abs(amplitudes) ** 2, axis=1)
    order = np.argsort(frame.radius()[:, 0])[::-1]
    beyond = np.cumsum(power[order])
    edge = order[int(np.argmax(beyond > _DIVERGED_SHARE * beyond[-1]))]
    return float(frame.along[edge, 0] / wavenumber[0])


def refuse_window_edge(
    field: Complex[np.ndarray, "n_modes 2 n_omega"],
    grid: TimeGrid,
    space: FreeGrid,
    *,
    beam: str,
    plane: str,
) -> Float[np.ndarray, "n_y n_x"]:
    """Return a beam's fluence at the nodes, refusing it at the window's edge.

    A node at or beyond the window's half-width may hold at most 1e-6 of the peak
    (:func:`~solprop.pulses.reaches_window_edge`).

    Parameters
    ----------
    field : numpy.ndarray
        The spectrum on the stored columns, shape (n_modes, 2, n_omega), of two
        components whose squares add: ``(E_x, E_y)`` outside, not ``(b_s, b_p)``, since
        s and p turn with the azimuth of ``q``; or the two branch amplitudes.
    grid : TimeGrid
        The run's temporal grid.
    space : FreeGrid
        The run's line or Cartesian grid.
    beam : str
        Which beam, for the message: what follows "the beam" and ends in an angle.
    plane : str
        The plane, for the message.

    Returns
    -------
    numpy.ndarray
        The sum over the components and active bins, shape (n_y, n_x), any unit.

    Raises
    ------
    TranslationError
        For a beam that reaches the edge.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.grid import FieldGrid, LineGrid
    >>> from solprop.translate.crystal_external import refuse_window_edge
    >>> grid = FieldGrid.from_limits(1e-3, 800e-9, (500e-9, 1.6e-6), 100e-15)
    >>> wide = np.zeros((16, 2, grid.n_omega), dtype=complex)
    >>> wide[0] = 1.0  # one plane wave fills the window
    >>> refuse_window_edge(wide, grid, LineGrid(1e-4, 16), beam="at 0", plane="face")
    Traceback (most recent call last):
        ...
    solprop.exceptions.TranslationError: the beam at 0 rad, reaches the window's edge...
    """
    fluence = _node_fluence(field, grid, space)
    if reaches_window_edge(fluence, space):
        msg = (
            f"the beam {beam} rad, reaches the window's edge at the {plane}: keep it "
            "inside the window or widen the grid"
        )
        raise TranslationError(msg)
    return fluence


def _node_fluence(
    field: Complex[np.ndarray, "n_modes 2 n_omega"], grid: TimeGrid, space: FreeGrid
) -> Float[np.ndarray, "n_y n_x"]:
    """Return the fluence at the nodes, transformed a few active bins at a time."""
    fluence = np.zeros((space.n_y, space.n_x))
    active = active_bins(grid)
    step = max(1, TILE_SAMPLES // space.n_columns)
    for start in range(0, active.size, step):
        part = field[..., active[start : start + step]]
        cube = part.reshape(space.n_y, space.n_x, -1)
        fluence += np.sum(np.abs(np.fft.ifft2(cube, axes=(0, 1))) ** 2, axis=2)
    return fluence
