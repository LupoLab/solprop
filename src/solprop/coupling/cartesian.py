# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

r"""Put a radial field plane on a Cartesian grid (SEP 62, section 4.8).

An axisymmetric run is far cheaper than a Cartesian one, but a crystal, a tilted plate
or an off-axis element needs two transverse dimensions. :func:`to_cartesian` is the one
controlled conversion. The two-dimensional Fourier transform of a field
:math:`E(\rho)` depends on :math:`|\kappa|` alone and is its Hankel transform, so each
Cartesian column takes

.. math:: \tilde E(\kappa_x, \kappa_y)
    = 2\pi\int_0^R E(\rho) J_0(|\kappa|\rho)\,\rho\,d\rho ,

evaluated with the radial grid's own quadrature, which on the grid's own wavenumbers
is :math:`2\pi` times its stored Hankel spectrum. Nothing is interpolated in space, and
a wave beyond the Cartesian band is left out, not folded back. Each polarisation
component is converted alike, so the energy, whose radial measure is the azimuthal mean
of the Cartesian one, is kept without a renormalisation.

The field must be resolved by the radial grid itself, whose nodes fix it only up to the
end of their band. What the Cartesian grid cannot hold is the light outside its window
and the waves beyond its band. All three shares are measured on the radial plane before
the conversion, and the two planes' norm and flux are compared after it.
"""

import dataclasses
import math
from dataclasses import dataclass

import numpy as np
from jaxtyping import Complex, Float
from scipy.special import j0

from solprop import fourier
from solprop._process import host_blas
from solprop.constants import EPS0, C
from solprop.coupling.elements import (
    SpatialState,
    _flux,
    _index,
    _reference_norm,
    _to_field,
)
from solprop.coupling.flux import column_flux, polarised_weights
from solprop.coupling.plane import FieldPlane, PlaneBasis, PlaneMetric
from solprop.coupling.transport import _state
from solprop.exceptions import CouplingError
from solprop.grid import FreeGrid, LineGrid, RadialGrid, TimeGrid
from solprop.spatial import SpatialFlux

__all__ = ["CartesianReport", "to_cartesian"]

_CHUNK_ELEMENTS = 2**22
"""Largest number of Bessel values held at once (32 MiB)."""
_EDGE = 0.9
"""Where the outer part of a radial grid's band starts, as a share of its end."""
_EDGE_SHARE = 1e-4
"""Largest share of the field in the outer part of the radial grid's band.

The nodes do not fix a field there between them. Over Gaussian foci and rings on 32 to
128 nodes this pair of limits left error energies below 1e-4; a band that starts at 0.95
let 2e-3 through.
"""


@dataclass(frozen=True, eq=False)
class CartesianReport:
    """What a radial plane's conversion kept and what it could not hold.

    Attributes
    ----------
    energy_in, energy_out : float
        Vector-flux energy of the radial and of the Cartesian plane, J.
    window_loss : float
        Share of the field, weighted by ``n |E|^2``, outside the Cartesian grid's
        requested half-widths. The part beyond the corners of its period is left out;
        the rest of what lies beyond the period wraps.
    band_loss : float
        Share of the energy in waves beyond the Cartesian grid's band, left out.
    omega : numpy.ndarray
        The active frequencies, rad/s, shape ``(n_active,)``.
    window_spectrum, band_spectrum : numpy.ndarray
        The two shares of each active frequency's own content, zero where it has none:
        a weak wing of a broad spectrum can lose most of its light within a small
        total.
    source_edge : float
        Share of the field, weighted by ``n |E|^2`` so that evanescent waves count,
        above 0.9 of the radial plane's own band.
    edge_spectrum : numpy.ndarray
        `source_edge` of each active frequency's own content, zero where it has none. A
        frequency with a large share is not resolved by the radial grid, even when the
        total passes: look at the ones that are to be used, such as a seed's. A
        frequency that holds only noise has a large share by nature.
    """

    energy_in: float
    energy_out: float
    window_loss: float
    band_loss: float
    omega: Float[np.ndarray, " n_active"]
    window_spectrum: Float[np.ndarray, " n_active"]
    band_spectrum: Float[np.ndarray, " n_active"]
    source_edge: float
    edge_spectrum: Float[np.ndarray, " n_active"]

    def __post_init__(self) -> None:
        """Freeze the arrays."""
        for name in ("omega", "window_spectrum", "band_spectrum", "edge_spectrum"):
            values = np.array(getattr(self, name), dtype=np.float64)
            values.setflags(write=False)
            object.__setattr__(self, name, values)


def _refuse_above(value: float, limit: float, message: str) -> None:
    """Refuse a value above its limit, or one that is not a number."""
    if not value <= limit:
        raise CouplingError(message)


def _outside_rectangle(
    radius: Float[np.ndarray, " n"], half_x: float, half_y: float
) -> Float[np.ndarray, " n"]:
    """Return the fraction of each centred circle that lies outside a rectangle.

    A circle leaves each pair of sides over the arcs ``4 arccos(half / radius)``; the
    two pairs' arcs meet when it passes the corners, and nothing is then left inside.
    """
    arcs = sum(
        np.arccos(np.minimum(1.0, half / radius)) * 2.0 / math.pi
        for half in (half_x, half_y)
    )
    return np.minimum(1.0, arcs)


def _outside_band(
    state: SpatialState,
    source: RadialGrid,
    admittance: Complex[np.ndarray, "n_columns n_omega"],
    half_x: float,
    half_y: float,
) -> Float[np.ndarray, "n_columns n_omega"]:
    r"""Return the fraction of each ring's vector flux beyond a rectangular band.

    The field points one way all round a ring, so its split into s and p, whose fluxes
    per ``|E|^2`` are ``Y_s`` and ``Y_p``, turns with the azimuth. Over the arcs lost,
    of half-angles ``a_x`` and ``a_y`` about the two axes, the flux integrates to

    .. math:: \frac{2}{\pi}(a_x + a_y) + \frac{\sin 2a_x - \sin 2a_y}{\pi}
        \frac{Y_p - Y_s}{Y_p + Y_s}\frac{|E_x|^2 - |E_y|^2}{|E_x|^2 + |E_y|^2}

    of the ring's own. The second term is zero for a square band. A scalar plane is
    polarised along x.
    """
    q = source.k_r
    a_x, a_y = (np.arccos(np.minimum(1.0, half / q)) for half in (half_x, half_y))
    arcs = _outside_rectangle(q, half_x, half_y)
    # Where the arcs meet the whole ring is lost.
    skew = np.where(arcs < 1.0, np.sin(2.0 * a_x) - np.sin(2.0 * a_y), 0.0) / math.pi
    across, along = polarised_weights(admittance, state.grid.omega, source)
    total = along + across
    power = np.abs(state.spectrum) ** 2
    density = np.sum(power, axis=1)
    balance = 2.0 * power[:, 0] - density  # |E_x|^2 - |E_y|^2
    lean = np.divide(along - across, total, out=np.zeros_like(total), where=total != 0)
    lean *= np.divide(balance, density, out=np.zeros_like(density), where=density != 0)
    return arcs[:, None] + skew[:, None] * lean


def _shares(
    lost: Float[np.ndarray, " n"], total: Float[np.ndarray, " n"]
) -> tuple[float, Float[np.ndarray, " n"]]:
    """Return the share lost over all bins and in each, zero where there is nothing.

    A total that is not a number gives a share that is not one.
    """
    each = np.divide(lost, total, out=np.zeros_like(total), where=total != 0)
    whole = np.sum(total)
    return (float(np.sum(lost) / whole) if whole != 0 else 0.0), each


def _source_edge(
    state: SpatialState, source: RadialGrid, weights: Float[np.ndarray, " n_omega"]
) -> tuple[float, Float[np.ndarray, " n_omega"]]:
    """Return the share of the norm in the outer part of the radial grid's band.

    In total and of each frequency's own.
    """
    rings = np.sum(np.abs(state.spectrum) ** 2, axis=1) * weights
    rings *= source.spectral_weights[:, None]
    outer = source.k_r > _EDGE * _band_end(source)
    return _shares(np.sum(rings[outer], axis=0), np.sum(rings, axis=0))


def _band_end(source: RadialGrid) -> float:
    """Return the end of a radial grid's band, rad/m: just above its last column."""
    return float(source.hankel.zeros[-1]) / source.outer_radius


def _energies(
    samples: Complex[np.ndarray, "n_modes n_pol n_omega"],
    admittance: Complex[np.ndarray, "n_modes n_omega"],
    grid: TimeGrid,
    space: RadialGrid | FreeGrid,
    columns: slice = slice(None),
) -> Float[np.ndarray, "n_chunk n_omega"]:
    """Return the vector-flux energy of each sample of some columns, J."""
    weights = fourier.energy_weights(grid.n_omega, grid.dt, kind=grid.kind)
    density = column_flux(
        samples[columns], admittance[columns], grid.omega, space, columns=columns
    )
    scale = 0.5 * EPS0 * C * space.spectral_weights[columns, None]
    return scale * weights * density


def _check_sums(
    energies: tuple[float, float],
    norms: tuple[float, float],
    moved: float,
    tolerance: float,
) -> None:
    """Refuse a conversion whose two grids do not sum the same waves alike.

    Each pair holds the radial plane's value first. Two comparisons, to `tolerance`:

    - The flux per ``n |E|^2``. It fails where a p wave's ``1/cos(theta)`` is not
      resolved, as at a column that happens to lie near grazing, and where nothing
      propagates. Light lost or folded at the window's edge changes both parts alike.
    - The norm, ``n |E|^2`` summed, beyond what a change of the field by `moved` of its
      norm, the field left out and the field folded, can make. It fails for a field that
      the radial grid does not resolve.
    """
    if norms[0] == 0.0:
        return
    change = norms[1] / norms[0]
    # Without a flux, or with nothing left, there is no ratio: not a number, refused.
    held = energies[0] != 0.0 and change != 0.0
    error = energies[1] / energies[0] / change - 1.0 if held else math.nan
    _refuse_above(
        abs(error),
        tolerance,
        f"the field's flux on the Cartesian grid departs by {error:.3e} from that on "
        f"the radial one, above {tolerance:.1e}: it reaches grazing angles, where the "
        "grids do not resolve it. Remove the steep and the evanescent light on the "
        "radial plane with FreeSpace(0.0, medium, band_limit=1.2), an angle in rad, in "
        "a window wide enough for the cut beam, or raise the tolerance",
    )
    # By the triangle inequality.
    slack = (2.0 + moved) * moved
    _refuse_above(
        abs(change - 1.0),
        tolerance + slack,
        f"the field's norm changes by {change - 1.0:.3e} on the Cartesian grid, beyond "
        f"what its losses allow ({slack:.3e}) by over {tolerance:.1e}: the radial grid "
        "does not resolve the field. Rerun the radial stage with more nodes, or in a "
        "wider window if the field reaches its edge. If the norm falls, the waves of "
        "such an edge may lie beyond the Cartesian band: a finer spacing keeps them",
    )


def _images(space: FreeGrid, periods: tuple[float, float], radius: float) -> int:
    """Return the most periodic images of one node inside a centred disc, at least one.

    The node itself is not counted. A disc through the corners of a square period holds
    one image of a node near a side; that of a long, narrow one holds several.
    """
    counts = np.zeros(space.n_columns, dtype=int)
    x, y = np.tile(space.x, space.n_y), np.repeat(space.y, space.n_x)
    reach_x, reach_y = (math.ceil(radius / period) for period in periods)
    for m in range(-reach_x, reach_x + 1):
        for n in range(-reach_y, reach_y + 1):
            if m or n:
                far = np.hypot(x + m * periods[0], y + n * periods[1])
                # A corner's image is another corner, on the circle to rounding.
                counts += far < radius * (1.0 - 1e-12)
    return max(1, int(np.max(counts)))


def _columns(
    field: Complex[np.ndarray, "n_r n_values"], source: RadialGrid, space: FreeGrid
) -> Complex[np.ndarray, "n_columns n_values"]:
    """Return the Cartesian columns of nodal radial fields.

    One Hankel sum for each distinct ``|kappa|``, zero beyond the radial grid's own
    band, where its quadrature no longer resolves the Bessel function. All factors are
    real, so the columns are in the temporal convention of the field.
    """
    kappa, place = np.unique(np.sqrt(space.kperp_sq), return_inverse=True)
    held = np.flatnonzero(kappa <= _band_end(source))
    values = np.zeros((kappa.size, field.shape[1]), dtype=np.complex128)
    # Real and imaginary parts side by side: a real product, half the work.
    weighted = np.ascontiguousarray(source.radial_weights[:, None] * field)
    parts = weighted.view(np.float64)
    size = max(1, _CHUNK_ELEMENTS // source.n_r)
    for start in range(0, held.size, size):
        some = held[start : start + size]
        product = j0(np.outer(kappa[some], source.r)) @ parts
        values[some] = product.view(np.complex128)
    # The raw DFT starts at the first node, half a period from the centre: a sign that
    # alternates along each axis; and it sums nodes, not area.
    order_x = np.rint(np.fft.fftfreq(space.n_x) * space.n_x).astype(int)
    order_y = np.rint(np.fft.fftfreq(space.n_y) * space.n_y).astype(int)
    odd = (np.tile(order_x, space.n_y) + np.repeat(order_y, space.n_x)) % 2
    area = float(space.spatial_weights[0])
    columns = values[place]
    columns *= ((1.0 - 2.0 * odd) / area)[:, None]
    return columns


def _check_input(plane: FieldPlane, space: FreeGrid, tolerance: float) -> None:
    """Refuse a plane, a grid or a tolerance that the conversion does not take."""
    if not 0.0 <= tolerance < 1.0:
        msg = f"tolerance is a share in [0, 1), got {tolerance!r}"
        raise CouplingError(msg)
    if plane.kind != "radial":
        msg = f"to_cartesian takes a radial plane, got a {plane.kind} plane"
        raise CouplingError(msg)
    if plane.geometry.held != (0.0, 0.0):
        msg = (
            "a radial plane is centred on its path axis and holds no shift, got "
            f"held={plane.geometry.held}"
        )
        raise CouplingError(msg)
    if isinstance(space, LineGrid):
        msg = (
            "to_cartesian needs a FreeGrid with two axes; a round beam has no line "
            "plane, which would be uniform in y"
        )
        raise CouplingError(msg)


@host_blas()
def to_cartesian(
    plane: FieldPlane, space: FreeGrid, *, tolerance: float = 1e-4
) -> tuple[FieldPlane, CartesianReport]:
    """Return a radial plane's field on a Cartesian grid.

    The temporal grid, reference, geometry and medium are unchanged. The polarisation
    is kept: a scalar plane stays scalar, along the plane's x axis. The field is checked
    against the radial grid's own band, the Cartesian window, the Cartesian band, the
    flux and the norm, in this order, and the first that fails is the one named.

    The radial plane must hold at most 1e-4 of its field above 0.9 of its own grid's
    band, whatever `tolerance` is: its nodes do not fix a field there between them, and
    no Cartesian grid repairs that. The remedy is to run the radial stage with more
    nodes. The limit is on the total. A weak wing of the spectrum can be unresolved
    within it, so look at :attr:`CartesianReport.edge_spectrum` at the colours to be
    used. The test sees what the plane holds. Light that a run made well beyond the
    band, above some 1.1 times its end, has already folded to smaller angles and cannot
    be told from light that belongs there, and a wave at the very end of the band
    vanishes at every node: a radial run is converged by refining it.

    Parameters
    ----------
    plane : FieldPlane
        A radial plane with its medium.
    space : solprop.grid.FreeGrid
        The Cartesian grid. A line grid is refused: a round beam is not uniform in y.
        Its size is set by the light at this plane, not by the radial grid: a wave at
        the angle ``theta`` in a medium of index ``n`` needs a node spacing of at most
        ``wavelength / (2 n sin(theta))``.
    tolerance : float, optional
        A share in [0, 1). It is the largest share of the field outside the grid's
        requested half-widths, times the number of periods it can fold from (one for a
        square window), and the largest share of the energy beyond its band. The two
        planes' flux per ``n |E|^2`` must also agree to it, which fails for a field that
        reaches grazing angles, and their norms, beyond what the losses allow. Default
        1e-4, the budget of a hand-over.

    Returns
    -------
    tuple
        The Cartesian :class:`~solprop.coupling.plane.FieldPlane` and its
        :class:`CartesianReport`.

    Raises
    ------
    CouplingError
        If the plane is not radial, holds a shift or has no medium, `space` is a line
        grid, the tolerance is not a share, or the field fails one of the checks above.

    Examples
    --------
    >>> from solprop.coupling import FieldPlane, PlaneGeometry, to_cartesian
    >>> from solprop.grid import EnvelopeGrid, FreeGrid, RadialGrid
    >>> from solprop.pulses import GaussianPulse, SpatialPulse
    >>> from solprop.spatial import SpatialMedium
    >>> grid = EnvelopeGrid.from_limits(1.0, 800e-9, (600e-9, 1.2e-6), 2e-13)
    >>> pulse = GaussianPulse(wavelength=800e-9, fwhm=30e-15, energy=1e-6)
    >>> plane = FieldPlane.from_pulse(SpatialPulse(pulse, 1e-4), grid,
    ...     PlaneGeometry(0.0), space=RadialGrid(6e-4, 48), medium=SpatialMedium())
    >>> square, report = to_cartesian(plane, FreeGrid(4e-4, 32, 4e-4, 32))
    >>> square.kind, bool(abs(report.energy_out / report.energy_in - 1) < 1e-9)
    ('cartesian', True)
    """
    _check_input(plane, space, tolerance)
    state = _state(plane)
    source = state.space
    assert isinstance(source, RadialGrid)
    grid = state.grid
    index = np.real(_index(state.medium, grid))
    weights = fourier.energy_weights(grid.n_omega, grid.dt, kind=grid.kind) * index

    source_edge, edge_spectrum = _source_edge(state, source, weights)
    _refuse_above(
        source_edge,
        _EDGE_SHARE,
        f"{source_edge:.3e} of the field lies above {_EDGE} of the radial grid's own "
        f"band, over the limit of {_EDGE_SHARE:.0e}: the plane's {source.n_r} nodes do "
        "not resolve it. Rerun the radial stage with more nodes",
    )

    nodal = _to_field(source, state.spectrum)
    content = np.sum(np.abs(nodal) ** 2, axis=1) * weights
    content *= source.radial_weights[:, None]
    beyond = _outside_rectangle(source.r, space.radius_x, space.radius_y)
    window_loss, window_spectrum = _shares(beyond @ content, np.sum(content, axis=0))
    # The columns sum every periodic image of the field, in phase for a wide halo. The
    # field beyond the period's corners is outside the window at every azimuth and is
    # left out; what remains outside folds onto a node at most `images` times.
    step_x, step_y = (float(axis[1] - axis[0]) for axis in (space.x, space.y))
    periods = space.n_x * step_x, space.n_y * step_y
    corner = math.hypot(*periods) / 2.0
    images = _images(space, periods, corner)
    _refuse_above(
        images * window_loss,
        tolerance,
        f"{window_loss:.3e} of the field lies outside the Cartesian window of "
        f"half-widths {space.radius_x:.4g} m and {space.radius_y:.4g} m and can fold "
        f"onto a node from {images} period(s), above {tolerance:.1e}: widen it, or "
        "image the beam down on the radial plane first",
    )

    admittance = _flux(state).admittance()
    before = _energies(state.spectrum, admittance, grid, source)
    steep = _outside_band(state, source, admittance, math.pi / step_x, math.pi / step_y)
    band_loss, band_spectrum = _shares(
        np.sum(steep * before, axis=0), np.sum(before, axis=0)
    )
    _refuse_above(
        band_loss,
        tolerance,
        f"{band_loss:.3e} of the energy is in waves beyond the Cartesian grid's band, "
        f"node spacings {step_x:.4g} m and {step_y:.4g} m, above {tolerance:.1e}: "
        "refine it, or collimate the beam on the radial plane first",
    )

    lit = np.flatnonzero(np.any(state.spectrum != 0, axis=(0, 1)))
    kept = np.where((source.r <= corner)[:, None, None], nodal, 0.0)[:, :, lit]
    spectrum = np.zeros(
        (space.n_columns, state.n_pol, grid.n_omega), dtype=np.complex128
    )
    spectrum[:, :, lit] = _columns(
        kept.reshape(source.n_r, state.n_pol * lit.size), source, space
    ).reshape(space.n_columns, state.n_pol, lit.size)
    flux = SpatialFlux.resolve(grid, space, state.medium, z=0.0)
    metric = PlaneMetric.from_flux(flux)
    assert metric.admittance is not None
    energy_in = float(np.sum(before))
    energy_out = 0.0
    for columns in flux.chunks():
        after = _energies(spectrum, metric.admittance, grid, space, columns)
        energy_out += float(np.sum(after))
    _check_sums(
        (energy_in, energy_out),
        (
            _reference_norm(source, grid, index, state.spectrum),
            _reference_norm(space, grid, index, spectrum),
        ),
        # The norms of what was left out, at the corners and beyond the band, and of
        # what folded.
        (1.0 + math.sqrt(images)) * math.sqrt(window_loss) + math.sqrt(band_loss),
        tolerance,
    )
    basis = PlaneBasis.of_space(space)
    history = (
        f"to_cartesian: {source!r} -> {space!r}, window loss {window_loss:.3e}, "
        f"band loss {band_loss:.3e}, source edge {source_edge:.3e}"
    )
    moved = dataclasses.replace(
        plane,
        kind=basis.kind,
        # In place: the plane keeps a copy of its own.
        samples=fourier.spectrum_to_optics(spectrum, kind=grid.kind, out=spectrum),
        units="V/m",
        basis=basis,
        metric=metric,
        nodal=None,
        analytic=None,  # its checks were made on the radial nodes
        provenance=plane.provenance.then(history),
    )
    band = grid.active_mask & (grid.omega > 0)
    report = CartesianReport(
        energy_in,
        energy_out,
        window_loss,
        band_loss,
        grid.omega[band],
        window_spectrum[band],
        band_spectrum[band],
        source_edge,
        edge_spectrum[band],
    )
    return moved, report
