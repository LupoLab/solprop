# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

r"""An outside beam on a crystal run's columns, as equal-flux s and p (SEP 62 4.5).

:func:`outside_amplitudes` builds the field of a member launched from outside
(:class:`~solprop.crystal.launch.ExternalBeam`) on the face plane, at every column and
bin, as the equal-flux ``(b_s, b_p)`` of the outside medium (SEP 62 section 4.2),
unscaled: the launch's realisation scales it to the request in the outside vector flux
and carries it through the face. :func:`refuse_wrap` holds it to the time and space
windows.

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
angular spectrum :func:`beam_spectrum` of ``|kappa'| w`` per unit ``d^2 kappa'`` (per
``d kappa'`` on a line), and per unit ``d^2 q`` in the laboratory it is that times
``k'_z / k_z^a``, since ``d^2 kappa / k_z`` (and ``d kappa / k_z`` in two dimensions)
is invariant under a rotation. Its polarisation is the beam-frame Jones vector ``J``
read as a transverse field in the beam frame,
``E' = (J_1, J_2, -(kappa' . J) / k'_z)``, turned to the laboratory. A plane wave going
backwards in the beam frame (``k'_z <= 0``) is not part of the beam and is left at
zero. With `propz` the waist lies that far before the face along ``u``: each plane wave
gains ``exp(i (k'_z - beta_a omega) propz)`` in the optics convention, conjugated here,
``beta_a`` the outside medium's inverse group velocity at the grid's reference
frequency, so that the pulse still crosses the face at ``t = 0``.
"""

import math
from collections.abc import Callable
from typing import NamedTuple, cast

import numpy as np
from jaxtyping import Bool, Complex, Float
from scipy.interpolate import CubicSpline
from scipy.special import j0, roots_legendre

from solprop import fourier
from solprop.constants import C
from solprop.crystal.face import sp_frame
from solprop.crystal.launch import ExternalBeam, LaunchMember
from solprop.exceptions import TranslationError
from solprop.grid import FreeGrid, LineGrid, PlaneWaveGrid, TimeGrid
from solprop.pulses import Pulse, SpatialPulse, reaches_window_edge
from solprop.translate.crystal import TILE_SAMPLES, crystal_columns
from solprop.translate.crystal_face import (
    active_bins,
    column_tiles,
    equal_flux_energy,
    sp_to_transverse,
)

__all__ = [
    "beam_axes",
    "beam_spectrum",
    "central_polarisation",
    "outside_amplitudes",
    "refuse_wrap",
]

_FOOTPRINT_FLUENCE = 1e-6
"""The share of the peak fluence a beam's footprint reaches out to (SEP 62 4.5)."""

_DIVERGED_SHARE = 1e-6
"""The share of a beam's energy left beyond the angle its divergence is read at."""

_OCCUPIED_BIN = 1e-6
"""The share of the strongest bin's energy above which a bin counts as occupied."""

_TABLE_SPACING = 0.02
"""The step in ``|kappa'| w`` of a beam's tabulated transform.

A cubic spline through it is within about 1e-9 of the peak."""

_TABLE_BLOCK = 400
"""The entries of one block of the table: 8 in ``|kappa'| w``."""

_TABLE_FLOOR = 1e-12
"""The share of the peak below which two successive blocks end the table.

The quadrature's own rounding reaches 1e-13."""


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
) -> tuple[Complex[np.ndarray, " 2"], Float[np.ndarray, " 3"], Float[np.ndarray, " 3"]]:
    """Return the beam-frame Jones vector (optics), and the central ray's s and p.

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
    jones : numpy.ndarray
        Optics convention, unit norm, in the beam's axes ``(e_1, e_2)``, shape (2,).
    s_central, p_central : numpy.ndarray
        Laboratory unit vectors, shape (3,).

    Examples
    --------
    >>> from solprop.crystal.launch import ExternalBeam
    >>> from solprop.translate.crystal_external import central_polarisation
    >>> central_polarisation(ExternalBeam((0.0, 0.0), "p"))[0].tolist()
    [(1+0j), 0j]
    """
    axes = beam_axes(external.angle)
    if any(external.angle):
        incidence = np.array([axes[2, 0], axes[2, 1]]) / math.hypot(*axes[2, :2])
    else:
        phi = external.azimuth or 0.0
        incidence = np.array([math.cos(phi), math.sin(phi)])
    s_central = np.array([0.0 - incidence[1], incidence[0], 0.0])
    p_central = np.cross(s_central, axes[2])
    if isinstance(external.polarisation, str):
        lab = s_central if external.polarisation == "s" else p_central
        return (axes[:2] @ lab).astype(np.complex128), s_central, p_central
    given = np.asarray(external.polarisation, dtype=np.complex128)
    # Dividing by the largest part first keeps the norm in range.
    given = given / np.max(np.abs(given))
    return given / np.linalg.norm(given), s_central, p_central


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
    """Return :func:`beam_spectrum` as a function of ``|kappa'| w`` up to `largest`.

    One table serves every tile of a beam, so that the tiles read one function.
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


def beam_spectrum(
    kappa_w: Float[np.ndarray, "*shape"], m: int, *, line: bool
) -> Float[np.ndarray, "*shape"]:
    """Return a super-Gaussian beam's angular spectrum in its own frame, 1 at 0.

    The transverse Fourier transform of ``exp(-(r/w)^(2m))``, real and even, a
    function of ``kappa' w`` alone: ``exp(-(kappa' w)^2 / 4)`` for ``m = 1``, and for
    another order a cubic spline through its quadrature, within about 1e-9 of the
    peak. It is taken as zero beyond the point where it has fallen to 1e-12.

    Parameters
    ----------
    kappa_w : numpy.ndarray
        ``kappa' w``, the transverse wavenumber about the beam's axis times its
        waist, dimensionless, any shape, of either sign.
    m : int
        The super-Gaussian order, at least 1.
    line : bool
        Whether the beam is uniform in ``y`` (a transform in one dimension) rather
        than round.

    Returns
    -------
    numpy.ndarray
        The spectrum over its peak, dimensionless, the shape of `kappa_w`.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.translate.crystal_external import beam_spectrum
    >>> beam_spectrum(np.array([0.0, 2.0, 4.0]), 1, line=True).round(4).tolist()
    [1.0, 0.3679, 0.0183]
    >>> beam_spectrum(np.array([0.0, 2.0, 4.0]), 4, line=True).round(4).tolist()
    [1.0, 0.4856, -0.136]
    """
    s = np.abs(kappa_w)
    return _beam_profile(m, float(np.max(s, initial=0.0)), line=line)(s)


class _BeamFrame(NamedTuple):
    """The wavevectors of a tile's samples about a beam's axis, rad/m.

    Shape (n_columns, n_active) each. `live`: whether the outside medium propagates
    the sample and it goes forwards along the axis; elsewhere the roots hold 1.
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
        propagating = k_z_squared > 0.0
        k_z = np.sqrt(np.where(propagating, k_z_squared, 1.0))
        kappa_1, kappa_2, along = (
            axis[0] * q_x + axis[1] * q_y + axis[2] * k_z for axis in axes
        )
        live = propagating & (along > 0.0)
        return cls(kappa_1, kappa_2, np.where(live, along, 1.0), k_z, live)

    def radius(self) -> Float[np.ndarray, "n_columns n_active"]:
        """Return ``|kappa'|`` on the live samples, zero elsewhere."""
        return np.where(self.live, np.hypot(self.kappa_1, self.kappa_2), 0.0)


def outside_amplitudes(
    member: LaunchMember,
    grid: TimeGrid,
    space: PlaneWaveGrid | FreeGrid,
    index: Float[np.ndarray, " n_omega"],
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
    >>> from solprop.crystal import CrystalLaunch
    >>> from solprop.grid import FieldGrid, LineGrid
    >>> from solprop.pulses import GaussianPulse, SpatialPulse
    >>> from solprop.translate.crystal_external import outside_amplitudes
    >>> grid = FieldGrid.from_limits(1e-3, 800e-9, (500e-9, 1.6e-6), 300e-15)
    >>> space = LineGrid(200e-6, 256)
    >>> pulse = GaussianPulse(wavelength=800e-9, fwhm=50e-15, energy=1e-6)
    >>> launch = CrystalLaunch.external(
    ...     SpatialPulse(pulse, 30e-6), angle=(0.05, 0.0), polarisation="s")
    >>> b = outside_amplitudes(launch.members[0], grid, space, np.ones(grid.n_omega))
    >>> column, component, _ = np.unravel_index(np.argmax(np.abs(b)), b.shape)
    >>> bool(space.k_x[column] < 0), int(component)
    (True, 0)
    """
    external = cast("ExternalBeam", member.external)
    beam = member.beam if isinstance(member.beam, SpatialPulse) else None
    _refuse_geometry(external, beam, space)
    active = active_bins(grid)
    spectrum = _temporal_spectrum(member, grid)[active]
    omega = np.asarray(grid.omega, dtype=np.float64)[active]
    wavenumber = index[active] * omega / C
    axes = beam_axes(external.angle)
    jones = central_polarisation(external)[0]
    phase = _origin_phase(space, beam)
    delay = 0.0
    if beam is not None:
        # A scalar beam's one component sets its phase.
        jones = jones * (beam.jones[0] / abs(beam.jones[0]))
        delay = _inverse_group_velocity(omega, wavenumber, grid.omega0)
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
                carried = (frame.along - delay * omega) * beam.propz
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


def _temporal_spectrum(
    member: LaunchMember, grid: TimeGrid
) -> Complex[np.ndarray, " n_omega"]:
    """Return the member's temporal spectrum, kernel convention."""
    beam = member.beam
    temporal = beam.temporal if isinstance(beam, SpatialPulse) else beam
    spectrum = np.asarray(cast("Pulse", temporal).build(grid), dtype=np.complex128)
    if spectrum.shape != (1, 1, grid.n_omega):
        msg = (
            "a member launched from outside takes one scalar temporal spectrum, its "
            f"polarisation from the launch: the pulse built shape {spectrum.shape}, "
            f"not (1, 1, {grid.n_omega})"
        )
        raise TranslationError(msg)
    return spectrum[0, 0]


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


def _inverse_group_velocity(
    omega: Float[np.ndarray, " n_active"],
    wavenumber: Float[np.ndarray, " n_active"],
    reference: float,
) -> float:
    """Return ``dk/d omega`` of the outside medium at a frequency, s/m.

    By central differences on the grid: it sets when the pulse arrives, not its shape,
    so their error, of second order in the bin, moves it by far less than one sample.
    """
    order = np.argsort(omega)
    slope = np.gradient(wavenumber[order], omega[order])
    return float(np.interp(reference, omega[order], slope))


def refuse_wrap(
    member: LaunchMember,
    formed: Complex[np.ndarray, "n_modes 2 n_omega"],
    grid: TimeGrid,
    space: PlaneWaveGrid | FreeGrid,
    index: Float[np.ndarray, " n_omega"],
) -> None:
    """Refuse an outside beam that would wrap round the time or the space window.

    The beam is written in closed form on the columns and bins of periodic windows, so
    nothing else reports a part that leaves one. In order (SEP 62 section 4.5): its
    centre lies inside the space window; the fluence of its transverse field at the
    window's edge is at most 1e-6 of the peak
    (:func:`~solprop.pulses.reaches_window_edge`); and the delay of the pulse front
    across its footprint is at most half the time window. That delay is ``2 (L + C)``:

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

    Parameters
    ----------
    member : LaunchMember
        A member launched from outside.
    formed : numpy.ndarray
        Its amplitudes (:func:`outside_amplitudes`), any scale.
    grid : TimeGrid
        The run's temporal grid.
    space : PlaneWaveGrid or FreeGrid
        The run's transverse grid; the plane wave has no edge and no tilt.
    index : numpy.ndarray
        The outside medium's real index per bin, shape (n_omega,).

    Raises
    ------
    TranslationError
        For a beam that would wrap.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.crystal import CrystalLaunch
    >>> from solprop.grid import FieldGrid, LineGrid
    >>> from solprop.pulses import GaussianPulse, SpatialPulse
    >>> from solprop.translate.crystal_external import outside_amplitudes, refuse_wrap
    >>> grid = FieldGrid.from_limits(1e-3, 800e-9, (500e-9, 1.6e-6), 300e-15)
    >>> space, index = LineGrid(200e-6, 256), np.ones(grid.n_omega)
    >>> pulse = GaussianPulse(wavelength=800e-9, fwhm=50e-15, energy=1e-6)
    >>> member = CrystalLaunch.external(SpatialPulse(pulse, 100e-6),
    ...     angle=(0.0, 0.0), polarisation="s").members[0]
    >>> formed = outside_amplitudes(member, grid, space, index)
    >>> refuse_wrap(member, formed, grid, space, index)
    Traceback (most recent call last):
        ...
    solprop.exceptions.TranslationError: the beam from outside, displaced by ...
    """
    beam = member.beam
    if isinstance(space, PlaneWaveGrid) or not isinstance(beam, SpatialPulse):
        return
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
    fluence = _node_fluence(formed, index, grid, space)
    if not np.any(fluence):
        # No light in the band: the launch's realisation refuses it for that.
        return
    if reaches_window_edge(fluence, space):
        msg = (
            f"the beam from outside, displaced by {beam.displacement} m at "
            f"{external.angle!r} rad, reaches the window's edge at the face: keep it "
            "inside the window or widen the grid"
        )
        raise TranslationError(msg)
    tilt, divergence = _front_delays(member, formed, fluence, space, index, grid)
    delay = 2.0 * (tilt + divergence)
    span = float(grid.t[-1] - grid.t[0])
    if delay <= span / 2.0:
        return
    if divergence > tilt:
        cause = f"propz={beam.propz!r} m curves the pulse front, delaying it"
        remedy = "a beam nearer its waist or a wider waist"
    else:
        cause = f"the angle {external.angle!r} rad delays the pulse front"
        remedy = "a smaller beam or angle"
    msg = (
        f"{cause} by {delay:.3g} s across the beam's footprint, more than half the "
        f"time window ({span:.3g} s), so that the pulse would wrap round it: widen "
        f"the window, or use {remedy}"
    )
    raise TranslationError(msg)


def _front_delays(  # noqa: PLR0917 - called positionally
    member: LaunchMember,
    formed: Complex[np.ndarray, "n_modes 2 n_omega"],
    fluence: Float[np.ndarray, "n_y n_x"],
    space: FreeGrid,
    index: Float[np.ndarray, " n_omega"],
    grid: TimeGrid,
) -> tuple[float, float]:
    """Return how late the beam's last light is: by its tilt and by its divergence.

    ``L`` and ``C`` of :func:`refuse_wrap`, s, both nonnegative.
    """
    beam = cast("SpatialPulse", member.beam)
    angle = cast("ExternalBeam", member.external).angle
    sin_x, sin_y = abs(math.sin(angle[0])), abs(math.sin(angle[1]))
    x = (space.x - beam.displacement[0])[None, :]
    y = (space.y - beam.displacement[1])[:, None]
    inside = fluence > _FOOTPRINT_FLUENCE * np.max(fluence)
    # The distance along the plane of incidence times sin(theta_a).
    projection = np.abs(x * math.sin(angle[0]) + y * math.sin(angle[1]))
    along = float(np.max(projection[inside]))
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
    return slowness * along, slowness * abs(beam.propz) * (1.0 / cosine - 1.0)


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


def _node_fluence(
    formed: Complex[np.ndarray, "n_modes 2 n_omega"],
    index: Float[np.ndarray, " n_omega"],
    grid: TimeGrid,
    space: FreeGrid,
) -> Float[np.ndarray, "n_y n_x"]:
    """Return the fluence of the transverse field at the nodes, any unit.

    Of ``(E_x, E_y)``, not of ``(b_s, b_p)``: s and p turn with the azimuth of ``q``.
    Transformed a few bins at a time.
    """
    field = sp_to_transverse(formed, index, grid, space)
    fluence = np.zeros((space.n_y, space.n_x))
    active = active_bins(grid)
    step = max(1, TILE_SAMPLES // space.n_columns)
    for start in range(0, active.size, step):
        part = field[..., active[start : start + step]]
        cube = part.reshape(space.n_y, space.n_x, -1)
        fluence += np.sum(np.abs(np.fft.ifft2(cube, axes=(0, 1))) ** 2, axis=2)
    return fluence
