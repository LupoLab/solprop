# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Build a crystal run's branch tables on its grid, in tiles of bounded memory (SEP 8).

The translation of a χ⁽²⁾ crystal (:mod:`solprop.crystal`) onto the kernel's grid:
for every transverse column and active frequency, the gauged map from the two branch
amplitudes to the laboratory electric field, the sample mask and the axial roots
(SEP 8 sections 6.3 and 6.4).

- :func:`crystal_columns`: the physical transverse wavevector ``q`` of each stored
  column, ``0.0 - k^(s)`` (section 6.4: the stored axis is the internal
  convention's, whose conjugation reverses ``q``).
- :func:`product_box`: the columns within the product margin of the stored grid's
  largest ``|k_x|`` and ``|k_y|`` whose quadratic products do not fold back into it,
  where the launch may put light.
- :func:`degeneracy_cone`: the half-angle of a cone that holds the wave normal of
  every sample the grid can admit (section 4.5), which the degeneracy check covers.
- :func:`anchor_bin`: the active bin of the gauge's anchor, nearest the frame's
  frequency (section 6.3 part 3).
- :func:`branch_tiles`: the tables themselves (:class:`BranchTables`), built a tile of
  whole columns at a time, at most :data:`TILE_SAMPLES` samples each, through
  :func:`branch_tiles_from_permittivity`, which builds them from the laboratory
  permittivity alone, as a reader rebuilding a run's field map does.
- :func:`crystal_operator`: the dense linear operator ``D`` of the branch roots, the
  absorbers and the evanescent cap (section 6.4).
- :func:`crystal_prefactor` and :func:`crystal_prefactor_values`: the nonlinear
  prefactor ``-i omega crop / (2 eps0 c)`` that turns the field map into the kernel's
  source (sections 4.4 and 6.4).
"""

import logging
import math
from dataclasses import dataclass
from typing import Final

import numpy as np
from jaxtyping import Bool, Complex, Float

from solprop._ownership import hold
from solprop._process import parallel_rows
from solprop.constants import EPS0, C
from solprop.crystal.branches import (
    ForwardBranches,
    MaskedBranches,
    forward_branches,
    masked_branches,
)
from solprop.crystal.frame import CrystalFrame
from solprop.crystal.gauge import apply_gauge, check_no_degeneracy
from solprop.crystal.medium import CrystalMedium, CrystalOrientation
from solprop.crystal.thresholds import PRODUCT_LIMIT, CrystalThresholds
from solprop.exceptions import SignAmbiguityError, TranslationError
from solprop.grid import FreeGrid, PlaneWaveGrid, TimeGrid
from solprop.translate.chebyshev import PiecewiseChebyshev
from solprop.translate.linop import (
    LinearOperator,
    _checked_span,
    constant_phi,
    tabulate,
)
from solprop.translate.masks import build_masks

__all__ = [
    "TILE_SAMPLES",
    "BranchTables",
    "anchor_bin",
    "branch_tiles",
    "branch_tiles_from_permittivity",
    "crystal_columns",
    "crystal_operator",
    "crystal_prefactor",
    "crystal_prefactor_values",
    "degeneracy_cone",
    "product_box",
]

logger = logging.getLogger(__name__)

TILE_SAMPLES: Final = 2**13
"""The most samples (columns times active bins) one tile of :func:`branch_tiles` solves.

A tile is a whole number of columns, at least one, so a column with more active bins
than this is solved alone. The tables do not depend on it, bit for bit; it bounds
the memory of one tile's intermediates and nothing else. Measured with
:mod:`tracemalloc` over one tile's masked branches and gauge, the peak is about
1.1 kB per sample (1112 B at 1328, 10624 and 84992 samples): about 9 MB for a full
tile, one in each thread, on top of the tables themselves (65 B per sample of the
whole grid). Of it, about 275 B per sample outlive the calls until the tile is
scattered. No test pins the figure per sample: the tests bound a run of two tiles
against one. On one thread tiles of 2**13 to 2**18 samples take the same time; on
eight the small ones share the work evenly.
"""

_SAMPLE_BYTES: Final = 1100
"""The bytes a sample's solve touches (above), which decide whether the tiles thread."""


@dataclass(frozen=True, eq=False)
class BranchTables:
    """The gauged branch tables of a crystal run, on every column and frequency bin.

    Built by :func:`branch_tiles`. Off the sample mask, and outside the active band,
    every field and root is exactly zero and the sample is not admitted. The arrays
    are read-only. Two instances compare by identity.

    Attributes
    ----------
    field_map : numpy.ndarray
        ``F_E``, the laboratory electric field of unit amplitude on each branch,
        dimensionless, shape (n_modes, 3, 2, n_omega): column, field component
        ``x, y, z``, branch (0 the slow one), bin. Equal-flux and signed by
        :func:`~solprop.crystal.gauge.apply_gauge`.
    admitted : numpy.ndarray
        Whether each sample is on the mask ``M`` (SEP 8 section 4.5), bool, shape
        (n_modes, n_omega); false outside the active band.
    k_z : numpy.ndarray
        The forward roots in rad/m, shape (n_modes, 2, n_omega); zero off
        `admitted`.
    anchor_bin : int
        The bin of the gauge's anchor (:func:`anchor_bin`), whose column 0 is the
        sample at ``q = 0``.
    """

    field_map: Float[np.ndarray, "n_modes 3 2 n_omega"]
    admitted: Bool[np.ndarray, "n_modes n_omega"]
    k_z: Float[np.ndarray, "n_modes 2 n_omega"]
    anchor_bin: int


def crystal_columns(
    space: PlaneWaveGrid | FreeGrid,
    columns: slice = slice(None),
) -> tuple[Float[np.ndarray, " n_columns"], Float[np.ndarray, " n_columns"]]:
    """Return the physical transverse wavevector ``(q_x, q_y)`` of each column.

    The stored transverse axes ``space.k_x`` and ``space.k_y`` are those of the
    internal (FFT) convention, whose spectra are the optics convention's conjugated,
    and conjugation reverses the transverse wavevector: column ``c`` with stored
    ``k^(s)_c = (k_x[i_x], k_y[i_y])`` holds the plane wave of
    ``q_c = 0.0 - k^(s)_c`` (SEP 8 section 6.4). Subtracting from ``0.0`` rather than
    negating keeps ``q = +0.0`` at a zero column, and the Nyquist column's
    ``k^(s) = -pi / dx`` becomes ``+pi / dx``. Columns are ``c = i_x + n_x i_y``,
    ``x`` fastest.

    Parameters
    ----------
    space : PlaneWaveGrid or FreeGrid
        The transverse grid: the plane wave, a line (:class:`~solprop.grid.LineGrid`)
        or a Cartesian grid.
    columns : slice, optional
        The columns to form, such as one tile of them; all by default.

    Returns
    -------
    tuple of numpy.ndarray
        ``q_x`` and ``q_y`` in rad/m, each of shape (n_columns,).

    Examples
    --------
    >>> from solprop.grid import FreeGrid, PlaneWaveGrid
    >>> from solprop.translate.crystal import crystal_columns
    >>> q_x, q_y = crystal_columns(FreeGrid(2e-6, 4, 2e-6, 2))
    >>> (q_x * 1e-6).round(4).tolist()  # the Nyquist column -pi/dx becomes +pi/dx
    [0.0, -1.5708, 3.1416, 1.5708, 0.0, -1.5708, 3.1416, 1.5708]
    >>> (q_y * 1e-6).round(4).tolist()
    [0.0, 0.0, 0.0, 0.0, 1.5708, 1.5708, 1.5708, 1.5708]
    >>> crystal_columns(PlaneWaveGrid())
    (array([0.]), array([0.]))
    """
    k_x, k_y = np.asarray(space.k_x), np.asarray(space.k_y)
    column = np.arange(*columns.indices(k_x.size * k_y.size))
    q_x = 0.0 - k_x[column % k_x.size]
    q_y = 0.0 - k_y[column // k_x.size]
    return hold(q_x), hold(q_y)


def product_box(
    space: PlaneWaveGrid | FreeGrid, product_margin: float
) -> Bool[np.ndarray, " n_modes"]:
    """Return the columns within the product margin of the stored grid's extent.

    Column ``c`` is in the box when, on each transverse axis, ``|k^(s)| <= f max|k|``,
    with ``f`` the product margin, and ``3 |j| < N``, with ``j`` the column's integer
    DFT index on that axis and ``N`` the axis's sample count (SEP 8 sections 5.5 and
    6.7). Two columns within ``|j| <= J`` make a quadratic product at up to ``2 J``,
    which the axis's period stores at ``2 J - N``: outside the box exactly when
    ``N - 2 J > J``. The margin alone, compared in floating point and including its
    edge, can admit ``3 |j| = N`` at ``f = 2.0 / 3.0`` (on 12 columns, ``|j| = 4``,
    whose product at 8 is stored at -4), so the integer condition keeps the
    two-thirds limit strict. It binds only at margins within rounding of 2/3;
    elsewhere the margin alone decides. The box is where the launch may put light;
    it is not part of the sample mask. The plane wave's one column is in its box.

    Parameters
    ----------
    space : PlaneWaveGrid or FreeGrid
        The transverse grid.
    product_margin : float
        ``f``, in ``(0, 2/3]``, as
        :attr:`CrystalThresholds.product_margin
        <solprop.crystal.thresholds.CrystalThresholds.product_margin>` holds it.

    Returns
    -------
    numpy.ndarray
        Whether each column is in the box, bool, shape (n_modes,), column order of
        :func:`crystal_columns`.

    Raises
    ------
    TranslationError
        If `product_margin` is not finite and in ``(0, 2/3]``.

    Examples
    --------
    >>> from solprop.grid import FreeGrid, PlaneWaveGrid
    >>> from solprop.translate.crystal import product_box
    >>> product_box(FreeGrid(2e-6, 8, 2e-6, 2), 0.5).reshape(2, 8).astype(int)
    array([[1, 1, 1, 0, 0, 0, 1, 1],
           [0, 0, 0, 0, 0, 0, 0, 0]])
    >>> product_box(PlaneWaveGrid(), 2.0 / 3.0)
    array([ True])
    """
    # The thresholds' own bound, checked again for a margin given here as a number.
    if not (math.isfinite(product_margin) and 0.0 < product_margin <= PRODUCT_LIMIT):
        msg = f"product_margin must be finite and in (0, 2/3], got {product_margin!r}"
        raise TranslationError(msg)
    inside_x, inside_y = (
        _inside_product_margin(np.asarray(k), product_margin)
        for k in (space.k_x, space.k_y)
    )
    return hold((inside_y[:, None] & inside_x[None, :]).ravel())


def _inside_product_margin(
    k: Float[np.ndarray, " n"], product_margin: float
) -> Bool[np.ndarray, " n"]:
    """Return which samples of one stored axis, in FFT order, lie in the box.

    ``|k| <= f max|k|`` and ``3 |j| < n``, ``j`` the integer DFT index of the sample.
    """
    n = k.size
    index = np.abs(np.rint(np.fft.fftfreq(n) * n))
    magnitude = np.abs(k)
    return (magnitude <= product_margin * np.max(magnitude)) & (3 * index < n)


def degeneracy_cone(
    medium: CrystalMedium,
    orientation: CrystalOrientation,  # noqa: ARG001 - the bound holds for every orientation
    space: PlaneWaveGrid | FreeGrid,
    *,
    omega_bins: Float[np.ndarray, " n_bins"],
    thresholds: CrystalThresholds,
) -> float:
    r"""Return the half-angle of a cone holding every wave normal the grid can admit.

    The degeneracy check (:func:`~solprop.crystal.gauge.check_no_degeneracy`) covers
    every wave normal within this angle of the laboratory ``z`` axis, over the band
    ``[omega_low, omega_high]`` spanned by the active bins `omega_bins` (SEP 8
    section 4.5). With ``q_max`` the corner of the stored grid,
    ``sqrt(max k_x^2 + max k_y^2)``, ``n_lo`` and ``n_hi`` the least and greatest
    principal index over the band's ``n_band_samples`` equally spaced samples and the
    active bins, and ``f_c`` the cutoff fraction,

    .. math::

        \theta_c = \min\left(
            \arcsin\min\left(1, \frac{q_{\max} c}{n_{lo}\,\omega_{low}}\right),\;
            \arccos\frac{f_c}{n_{hi}}\right).

    The first term bounds every wave normal on the grid: ``sin theta = |q| / |k|``
    and ``|k| >= n_lo omega / c``, as each branch's index lies between the least and
    greatest principal index. The second bounds every sample on the mask:
    ``cos theta = k_z / |k| > f_c / n_hi``, as an admitted forward root exceeds
    ``f_c omega / c`` and ``|k| <= n_hi omega / c``. The cone covers the whole
    stored grid, not the product box: light generated outside the box populates
    admitted samples there. It is one cone for the band, set by its lowest
    frequency, so it is conservative. The plane wave's cone is 0.

    Samples are admitted only on the active bins, so taking the bins' indices makes
    the bounds hold for every admitted sample: an index peaking between two band
    samples, on a bin, would otherwise lower ``n_hi`` below the index there and
    narrow the mask's term past wave normals the mask admits.

    Once the grid reaches evanescence at the lowest active frequency (``q_max c >=
    n_lo omega_low``) the grid term saturates at ``pi / 2`` and the cutoff fraction
    alone sets the cone, ``cos theta_c = f_c / n_hi``: the cutoff fraction must then
    be chosen with the crystal's orientation, so that its optic axes lie outside the
    cone and its margin. The lowest active frequency is the lower edge of the time
    grid's active band, half its lowest in-band frequency, which lies below the
    pulse's own band, so the grid term saturates sooner than the pulse's spectrum
    alone would suggest.

    Parameters
    ----------
    medium : CrystalMedium
        The crystal, whose models must cover the band.
    orientation : CrystalOrientation
        The rotation from the principal frame to the laboratory. This bound depends
        only on the principal indices, not on it; it is taken with the medium, as the
        degeneracy check takes them, so that a cone that depends on where the optic
        axes lie can replace this one without changing callers.
    space : PlaneWaveGrid or FreeGrid
        The transverse grid.
    omega_bins : numpy.ndarray
        The active bins' frequencies, rad/s, one-dimensional, non-empty, finite and
        positive. Their least and greatest are the band's edges ``omega_low`` and
        ``omega_high``, and their principal indices join the band samples' in
        ``n_lo`` and ``n_hi``.
    thresholds : CrystalThresholds
        The run's thresholds: `cutoff_fraction` and `n_band_samples` are read.

    Returns
    -------
    float
        ``theta_c`` in rad, in ``[0, pi / 2)``.

    Raises
    ------
    TranslationError
        If `omega_bins` is not a non-empty one-dimensional array of finite positive
        frequencies; and if ``theta_c`` reaches ``pi / 2``, where the grid reaches
        grazing incidence.
    CrystalError
        As :meth:`~solprop.crystal.medium.CrystalMedium.principal_permittivity`, if
        the band is outside a model's range.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.constants import C
    >>> from solprop.crystal import (
    ...     CrystalMedium, CrystalOrientation, CrystalThresholds)
    >>> from solprop.grid import FreeGrid, PlaneWaveGrid
    >>> from solprop.physdata import SellmeierGlass
    >>> from solprop.translate.crystal import degeneracy_cone
    >>> def constant(n):
    ...     return SellmeierGlass(
    ...         name="test", source="constant", wavelength_range=(2e-7, 5e-6),
    ...         citation="a dispersionless index", poles=((n**2 - 1.0, 0.0),))
    >>> medium = CrystalMedium.uniaxial(
    ...     ordinary=constant(1.6), extraordinary=constant(1.5),
    ...     chi2=np.zeros((3, 6)), form="d", source="no tensor",
    ...     symmetry_tolerance=0.0)
    >>> thresholds = CrystalThresholds(  # illustrative values: SEP 8 sets none yet
    ...     cutoff_fraction=0.05, separation_margin=1e-3, angular_margin=0.05,
    ...     birefringence_tolerance=1e-4, n_band_samples=16, anchor_tolerance=1e-3,
    ...     sign_bound=0.5, product_margin=0.5)
    >>> bins = np.linspace(2 * np.pi * C / 2e-6, 2 * np.pi * C / 5e-7, 64)
    >>> orientation = CrystalOrientation.from_wave_normal(0.5, 0.0)
    >>> cone = degeneracy_cone(
    ...     medium, orientation, FreeGrid(3e-4, 16, 3e-4, 8), omega_bins=bins,
    ...     thresholds=thresholds)
    >>> round(cone, 6)  # arcsin(q_max c / (1.5 omega_low))
    0.019877
    >>> degeneracy_cone(
    ...     medium, orientation, PlaneWaveGrid(), omega_bins=bins,
    ...     thresholds=thresholds)
    0.0
    """
    bins = np.asarray(omega_bins, dtype=np.float64)
    usable = np.isfinite(bins) & (bins > 0)
    if bins.ndim != 1 or bins.size == 0 or not np.all(usable):
        offending = (
            f", offending values {bins[~usable][:8].tolist()!r}"
            if bins.ndim == 1 and bins.size
            else ""
        )
        msg = (
            "omega_bins must be a non-empty one-dimensional array of finite, positive "
            f"frequencies in rad/s, got shape {bins.shape}{offending}"
        )
        raise TranslationError(msg)
    omega_low, omega_high = float(np.min(bins)), float(np.max(bins))
    band = np.linspace(omega_low, omega_high, thresholds.n_band_samples)
    index = np.sqrt(medium.principal_permittivity(np.concatenate((band, bins))))
    n_low, n_high = float(np.min(index)), float(np.max(index))
    corner = math.hypot(np.max(np.abs(space.k_x)), np.max(np.abs(space.k_y)))
    on_grid = math.asin(min(1.0, corner * C / (n_low * omega_low)))
    # A cutoff fraction above n_hi admits no sample at all; the cone is then 0.
    on_mask = math.acos(min(1.0, thresholds.cutoff_fraction / n_high))
    cone = min(on_grid, on_mask)
    if cone >= math.pi / 2.0:
        msg = (
            "the grid reaches grazing incidence; raise cutoff_fraction or use a "
            f"coarser transverse grid: the degeneracy cone's half-angle is {cone!r} "
            f"rad, with cutoff_fraction = {thresholds.cutoff_fraction!r} and a grid "
            f"corner of {corner!r} rad/m against n_lo omega_low / c = "
            f"{n_low * omega_low / C!r} rad/m"
        )
        raise TranslationError(msg)
    return cone


def anchor_bin(frame: CrystalFrame, grid: TimeGrid) -> int:
    """Return the bin of the gauge's anchor: the active bin nearest the frame's.

    The frame's frequency is ``2 pi c / wavelength`` for a branch frame and
    ``grid.omega0`` for a direct one (SEP 8 section 6.3 part 3). The nearest active
    bin is taken, the lower index on a tie.

    Parameters
    ----------
    frame : CrystalFrame
        The run's moving frame.
    grid : TimeGrid
        The run's time grid.

    Returns
    -------
    int
        The index of the bin on ``grid.omega``.

    Raises
    ------
    TranslationError
        Naming the frequency, if it lies outside the span of the active bins.

    Examples
    --------
    >>> from solprop.crystal import CrystalFrame
    >>> from solprop.grid import FieldGrid
    >>> from solprop.translate.crystal import anchor_bin
    >>> grid = FieldGrid.from_limits(1e-3, 1e-6, (5e-7, 2e-6), 1e-13)
    >>> bin_ = anchor_bin(CrystalFrame.direct(5e-9), grid)
    >>> bool(abs(grid.omega[bin_] - grid.omega0) <= grid.d_omega / 2)
    True
    >>> anchor_bin(CrystalFrame.branch("slow", wavelength=1e-5), grid)
    Traceback (most recent call last):
    ...
    solprop.exceptions.TranslationError: the frame's frequency must lie in the ...
    """
    if frame.wavelength is None:
        target, source = grid.omega0, "grid.omega0 (a direct frame)"
    else:
        target = 2.0 * math.pi * C / frame.wavelength
        source = f"2 pi c / wavelength, wavelength = {frame.wavelength!r} m"
    active = np.flatnonzero(build_masks(grid).active_mask)
    omega = grid.omega[active]
    low, high = float(np.min(omega)), float(np.max(omega))
    if not low <= target <= high:
        msg = (
            f"the frame's frequency must lie in the active band, {low!r} to {high!r} "
            f"rad/s, got {target!r} rad/s from {source}"
        )
        raise TranslationError(msg)
    # argmin returns the first of equal distances; the active bins are in index
    # order, so a tie takes the lower index.
    return int(active[np.argmin(np.abs(omega - target))])


def branch_tiles(
    medium: CrystalMedium,
    orientation: CrystalOrientation,
    grid: TimeGrid,
    space: PlaneWaveGrid | FreeGrid,
    *,
    frame: CrystalFrame,
    thresholds: CrystalThresholds,
) -> BranchTables:
    """Return the gauged branch tables of every column and bin, built in tiles.

    In order (SEP 8 sections 6.3 and 6.4):

    1. the active band, from :func:`~solprop.translate.masks.build_masks`;
    2. the degeneracy check
       (:func:`~solprop.crystal.gauge.check_no_degeneracy`) over the band and the
       :func:`degeneracy_cone`, before any branch is solved;
    3. the anchor: the forward branches at ``q = 0`` on the :func:`anchor_bin`;
    4. for each tile of whole columns, at most :data:`TILE_SAMPLES` samples and at
       least one column: the masked branches
       (:func:`~solprop.crystal.branches.masked_branches`) at each active bin and
       column's physical ``q`` (:func:`crystal_columns`), signed against the
       anchor by :func:`~solprop.crystal.gauge.apply_gauge` on the mask, and
       scattered into the full tables.

    A large grid's tiles are shared among the threads of the process's budget
    (:func:`~solprop.backends.thread_budget`). Only one tile's intermediates per thread
    and the three tables are held at once. The tables do not depend on the tile size,
    bit for bit, nor on the thread count beyond rounding, and a refusal names the first
    tile's sample.

    Parameters
    ----------
    medium : CrystalMedium
        The crystal, whose models must cover the active band.
    orientation : CrystalOrientation
        The rotation from the principal frame to the laboratory.
    grid : TimeGrid
        The run's time grid.
    space : PlaneWaveGrid or FreeGrid
        The transverse grid.
    frame : CrystalFrame
        The run's moving frame, which places the anchor.
    thresholds : CrystalThresholds
        The run's thresholds (SEP 8 Appendix E).

    Returns
    -------
    BranchTables
        The field map, mask and roots, with the anchor's bin.

    Raises
    ------
    TranslationError
        As :func:`degeneracy_cone` and :func:`anchor_bin`.
    CrystalError
        As :func:`~solprop.crystal.gauge.check_no_degeneracy` (a degeneracy in the
        band and cone), :func:`~solprop.crystal.branches.forward_branches` (an anchor
        that is not separated) and :func:`~solprop.crystal.gauge.apply_gauge` (an
        anchor whose sign is ambiguous). An admitted sample whose sign is ambiguous
        against the anchor (a cosine below ``sign_bound``) is refused with a
        :class:`~solprop.exceptions.SignAmbiguityError` whose ``sample`` is its grid
        ``(column, bin)``, naming its grid column, frequency bin and branch, its
        ``q`` and ``omega``, its wave normal's angle from ``z``, the cosine and the
        remedy: a larger cutoff fraction, about ``n_hi sign_bound``, where the
        cutoff is below that (a steep wave normal), otherwise a larger angular
        margin; or a smaller sign bound.

    Examples
    --------
    A plane wave in a uniaxial crystal cut at 0.5 rad: one column, every active bin
    on the mask.

    >>> import numpy as np
    >>> from solprop.crystal import (
    ...     CrystalFrame, CrystalMedium, CrystalOrientation, CrystalThresholds)
    >>> from solprop.grid import FieldGrid, PlaneWaveGrid
    >>> from solprop.physdata import SellmeierGlass
    >>> from solprop.translate.crystal import branch_tiles
    >>> def constant(n):
    ...     return SellmeierGlass(
    ...         name="test", source="constant", wavelength_range=(2e-7, 5e-6),
    ...         citation="a dispersionless index", poles=((n**2 - 1.0, 0.0),))
    >>> medium = CrystalMedium.uniaxial(
    ...     ordinary=constant(1.6), extraordinary=constant(1.5),
    ...     chi2=np.zeros((3, 6)), form="d", source="no tensor",
    ...     symmetry_tolerance=0.0)
    >>> thresholds = CrystalThresholds(  # illustrative values: SEP 8 sets none yet
    ...     cutoff_fraction=0.05, separation_margin=1e-3, angular_margin=0.05,
    ...     birefringence_tolerance=1e-4, n_band_samples=16, anchor_tolerance=1e-3,
    ...     sign_bound=0.5, product_margin=0.5)
    >>> grid = FieldGrid.from_limits(1e-3, 1e-6, (5e-7, 2e-6), 1e-13)
    >>> tables = branch_tiles(
    ...     medium, CrystalOrientation.from_wave_normal(0.5, 0.0), grid,
    ...     PlaneWaveGrid(), frame=CrystalFrame.direct(5e-9), thresholds=thresholds)
    >>> tables.field_map.shape, tables.k_z.shape
    ((1, 3, 2, 129), (1, 2, 129))
    >>> bool(np.array_equal(tables.admitted[0], grid.active_mask))
    True
    """
    active = np.flatnonzero(build_masks(grid).active_mask)
    omega = grid.omega[active]
    omega_low, omega_high = float(np.min(omega)), float(np.max(omega))
    anchor_index = anchor_bin(frame, grid)
    cone = degeneracy_cone(
        medium, orientation, space, omega_bins=omega, thresholds=thresholds
    )
    check_no_degeneracy(
        medium,
        orientation,
        omega_min=omega_low,
        omega_max=omega_high,
        cone_half_angle=cone,
        **thresholds.degeneracy_keywords(),
    )

    return branch_tiles_from_permittivity(
        medium.permittivity_lab(omega, orientation),
        grid,
        space,
        anchor_bin=anchor_index,
        thresholds=thresholds,
    )


def branch_tiles_from_permittivity(
    permittivity: Float[np.ndarray, "n_active 3 3"],
    grid: TimeGrid,
    space: PlaneWaveGrid | FreeGrid,
    *,
    anchor_bin: int,
    thresholds: CrystalThresholds,
) -> BranchTables:
    """Return the gauged branch tables of a laboratory permittivity, built in tiles.

    Steps 3 and 4 of :func:`branch_tiles`, which calls it, so that a run and a reader
    that rebuilds a run's field map from its recorded permittivity
    (:func:`solprop.processing.crystal.rebuilt_field_map`) run one function: the
    anchor's forward branches at ``q = 0`` on `anchor_bin`, then, a tile of whole
    columns at a time, the masked branches at each active bin and column's physical
    ``q``, signed against the anchor by :func:`~solprop.crystal.gauge.apply_gauge`
    (SEP 8 sections 6.3 and 6.4). It takes no medium and makes no degeneracy check:
    :func:`branch_tiles` makes that check before it calls this.

    Parameters
    ----------
    permittivity : numpy.ndarray
        The laboratory relative permittivity at the grid's active bins, in index
        order, dimensionless, shape (n_active, 3, 3), as
        :meth:`~solprop.crystal.medium.CrystalMedium.permittivity_lab` gives it there.
    grid : TimeGrid
        The run's time grid, whose active band
        (:func:`~solprop.translate.masks.build_masks`) gives the bins.
    space : PlaneWaveGrid or FreeGrid
        The transverse grid.
    anchor_bin : int
        The bin of the gauge's anchor on ``grid.omega`` (:func:`anchor_bin`); it
        must be active.
    thresholds : CrystalThresholds
        The run's thresholds (SEP 8 Appendix E).

    Returns
    -------
    BranchTables
        The field map, mask and roots, with `anchor_bin`.

    Raises
    ------
    TranslationError
        If `permittivity` does not hold one tensor per active bin, or `anchor_bin`
        is not an active bin.
    CrystalError
        As :func:`branch_tiles`, but for the degeneracy check.

    Examples
    --------
    The tables of :func:`branch_tiles`' example, from its laboratory permittivity.

    >>> import numpy as np
    >>> from solprop.crystal import (
    ...     CrystalFrame, CrystalMedium, CrystalOrientation, CrystalThresholds)
    >>> from solprop.grid import FieldGrid, PlaneWaveGrid
    >>> from solprop.physdata import SellmeierGlass
    >>> from solprop.translate.crystal import (
    ...     anchor_bin, branch_tiles, branch_tiles_from_permittivity)
    >>> def constant(n):
    ...     return SellmeierGlass(
    ...         name="test", source="constant", wavelength_range=(2e-7, 5e-6),
    ...         citation="a dispersionless index", poles=((n**2 - 1.0, 0.0),))
    >>> medium = CrystalMedium.uniaxial(
    ...     ordinary=constant(1.6), extraordinary=constant(1.5),
    ...     chi2=np.zeros((3, 6)), form="d", source="no tensor",
    ...     symmetry_tolerance=0.0)
    >>> thresholds = CrystalThresholds(  # illustrative values: SEP 8 sets none yet
    ...     cutoff_fraction=0.05, separation_margin=1e-3, angular_margin=0.05,
    ...     birefringence_tolerance=1e-4, n_band_samples=16, anchor_tolerance=1e-3,
    ...     sign_bound=0.5, product_margin=0.5)
    >>> grid = FieldGrid.from_limits(1e-3, 1e-6, (5e-7, 2e-6), 1e-13)
    >>> orientation = CrystalOrientation.from_wave_normal(0.5, 0.0)
    >>> frame = CrystalFrame.direct(5e-9)
    >>> lab = medium.permittivity_lab(grid.omega[grid.active_mask], orientation)
    >>> rebuilt = branch_tiles_from_permittivity(
    ...     lab, grid, PlaneWaveGrid(), anchor_bin=anchor_bin(frame, grid),
    ...     thresholds=thresholds)
    >>> tables = branch_tiles(
    ...     medium, orientation, grid, PlaneWaveGrid(), frame=frame,
    ...     thresholds=thresholds)
    >>> bool(np.array_equal(rebuilt.field_map, tables.field_map))
    True
    """
    active = np.flatnonzero(build_masks(grid).active_mask)
    omega = grid.omega[active]
    if permittivity.shape != (active.size, 3, 3):
        msg = (
            f"the permittivity must hold one 3 x 3 tensor per active bin, shape "
            f"({active.size}, 3, 3), got {permittivity.shape}"
        )
        raise TranslationError(msg)
    position = np.flatnonzero(active == anchor_bin)
    if position.size == 0:
        msg = (
            f"anchor_bin {anchor_bin!r} is not an active bin of the grid, whose "
            f"active bins run from {int(active[0])} to {int(active[-1])}"
        )
        raise TranslationError(msg)
    at_anchor = int(position[0])
    anchor = forward_branches(
        permittivity[at_anchor],
        np.asarray(omega[at_anchor]),
        np.asarray(0.0),
        np.asarray(0.0),
        separation_margin=thresholds.separation_margin,
    )

    q_x, q_y = crystal_columns(space)
    n_modes, n_active = q_x.size, active.size
    field_map = np.zeros((n_modes, 3, 2, grid.n_omega))
    admitted = np.zeros((n_modes, grid.n_omega), dtype=bool)
    k_z = np.zeros((n_modes, 2, grid.n_omega))
    columns = max(1, TILE_SAMPLES // n_active)
    logger.debug(
        "branch tables: %d columns x %d active bins in tiles of %d columns",
        n_modes,
        n_active,
        columns,
    )

    def _solve_run(tiles: slice) -> None:
        """Solve and scatter a run of tiles, one at a time."""
        for number in range(tiles.start, tiles.stop):
            start = number * columns
            _solve_tile(
                slice(start, min(start + columns, n_modes)),
                permittivity=permittivity,
                omega=omega,
                transverse=(q_x, q_y),
                anchor=anchor,
                active=active,
                thresholds=thresholds,
                tables=(field_map, admitted, k_z),
            )

    n_tiles = math.ceil(n_modes / columns)
    # A sample refused in several tiles is reported from the first of them: the threads'
    # results are taken in the tiles' order.
    parallel_rows(n_tiles, n_modes * n_active * _SAMPLE_BYTES, _solve_run)
    return BranchTables(
        field_map=hold(field_map),
        admitted=hold(admitted),
        k_z=hold(k_z),
        anchor_bin=anchor_bin,
    )


def _solve_tile(
    tile: slice,
    *,
    permittivity: np.ndarray,
    omega: np.ndarray,
    transverse: tuple[np.ndarray, np.ndarray],
    anchor: ForwardBranches,
    active: np.ndarray,
    thresholds: CrystalThresholds,
    tables: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> None:
    """Solve the branches of one tile of columns and scatter them into the tables.

    `tables` holds the field map, mask and roots of the whole grid; the tile writes its
    own columns and no others, so tiles may be solved at the same time.
    """
    field_map, admitted, k_z = tables
    q_x, q_y = transverse
    shape = (tile.stop - tile.start, active.size)
    masked = masked_branches(
        np.broadcast_to(permittivity, (*shape, 3, 3)),
        np.broadcast_to(omega, shape),
        np.broadcast_to(q_x[tile, None], shape),
        np.broadcast_to(q_y[tile, None], shape),
        **thresholds.masked_keywords(),
    )
    try:
        gauged = apply_gauge(
            masked.branches,
            anchor,
            admitted=masked.admitted,
            **thresholds.gauge_keywords(),
        )
    except SignAmbiguityError as refusal:
        # The one refusal of the gauge a grid's extent causes: restated with the
        # run's grid sample. Every other refusal passes through as it is.
        raise _ambiguous_sign(
            refusal,
            masked,
            thresholds,
            columns=tile,
            bins=active,
            n_high=_largest_index(permittivity, refusal.sample[1]),
        ) from refusal
    # Bins last, as the kernel's layout has them; inactive bins stay zero.
    field_map[tile, :, :, active] = np.moveaxis(gauged.electric, 1, -1)
    admitted[tile, active] = masked.admitted
    k_z[tile, :, active] = np.moveaxis(gauged.k_z, 1, -1)


def _largest_index(permittivity: np.ndarray, position: int) -> float:
    """Return the largest principal index at the active bin `position`.

    The root of the largest eigenvalue of the laboratory tensor there: the one value
    a run and a reader rebuilding its tables from the laboratory permittivity both
    hold, so that both state one remedy. It is the medium's largest principal index
    to a unit or two of rounding.
    """
    return math.sqrt(float(np.max(np.linalg.eigvalsh(permittivity[position]))))


def crystal_operator(
    k_z: Float[np.ndarray, "n_modes 2 n_omega"],
    # Each table's axes carry their own names, so that the check of their agreement
    # below, which names the table, is reached in production too.
    admitted: Bool[np.ndarray, "n_modes_m n_omega_m"],
    *,
    omega: Float[np.ndarray, " n_omega_w"],
    active: Bool[np.ndarray, " n_omega_a"],
    beta1: float,
    spectral_rate: Float[np.ndarray, " n_omega_s"],
    transverse_rate: Float[np.ndarray, " n_modes_t"],
    evanescent_rate: float,
    z_max: float,
    margin: float,
) -> LinearOperator:
    r"""Return the crystal route's dense linear operator, constant along z.

    In the kernel's convention, plane waves ``exp(i (omega t - k_z z))``, a branch
    amplitude in the frame moving at the group delay ``beta1`` evolves as
    ``exp(D z)`` with, at column ``c``, branch ``j`` and bin ``b`` (SEP 8 section
    6.4):

    .. math::

        D_{cjb} = \begin{cases}
            -i\,(k_{z,cjb} - \beta_1\omega_b)
                - \tfrac12(\alpha_T[c] + \alpha_S[b])
                & \text{on the mask } M, \\
            -\alpha_E - \tfrac12(\alpha_T[c] + \alpha_S[b])
                & \text{in the active band, off } M, \\
            -\tfrac12\alpha_S[b] & \text{outside the active band.}
        \end{cases}

    The transverse ramp's ``alpha_T`` and the spectral absorber's ``alpha_S`` are
    power rates, so the amplitude decays at half of each; the evanescent cap
    ``alpha_E`` is a field rate and enters whole. Off the mask ``D`` is real, for both
    branches. Outside the band it is what the separable operator gives an inactive
    bin. No ``beta0`` is removed: the frame term is ``beta1 omega`` through the origin.

    ``D`` is stored as it is (``phi_constant``, two complex values per sample, 32 B)
    beside the exact degree-1 coefficients that
    :func:`~solprop.translate.linop.constant_phi` builds (64 B per sample): 96 B per
    sample of the stored grid (SEP 8 section 6.8). ``D`` is built in place and handed
    over without a copy; the peak while building is that of
    :func:`~solprop.translate.linop.constant_phi`'s coefficients, ``D`` with two
    degree-1 halves and their stacked table, measured with :mod:`tracemalloc` at 160 B
    per sample (2000 columns by 513 bins, and 128 by 129).

    Parameters
    ----------
    k_z : numpy.ndarray
        The forward roots, rad/m, shape (n_modes, 2, n_omega), as
        :attr:`BranchTables.k_z`; read only on `admitted`.
    admitted : numpy.ndarray
        Bool, shape (n_modes, n_omega): the mask ``M``, false outside `active`.
    omega : numpy.ndarray
        The angular frequency of each bin, rad/s, shape (n_omega,).
    active : numpy.ndarray
        Bool, shape (n_omega,): the active band.
    beta1 : float
        The frame's group delay per length, s/m.
    spectral_rate : numpy.ndarray
        The spectral absorber's power rate per bin, 1/m, shape (n_omega,).
    transverse_rate : numpy.ndarray
        The transverse ramp's power rate per column, 1/m, shape (n_modes,).
    evanescent_rate : float
        The field rate of samples off the mask in the band, 1/m, chosen by the caller.
    z_max : float
        The run's length, m, positive and finite.
    margin : float
        The fraction of `z_max` the table extends past the end, non-negative.

    Returns
    -------
    LinearOperator
        Representation ``"constant"``, value shape (n_modes, 2, n_omega), with
        ``phi_constant`` the operator ``D`` in 1/m, ``beta1`` a constant table of
        `beta1` and no separable record.

    Raises
    ------
    TranslationError
        If a table's shape does not match `k_z`'s columns and bins; if `beta1` is not
        finite, `evanescent_rate` not finite and positive, or a power rate not finite
        and non-negative; and as :func:`~solprop.translate.linop.constant_phi` (a
        span or an operator that is not finite).

    Examples
    --------
    One column, three bins: the middle one on the mask, the first in the band but off
    it, the last outside the band.

    >>> import numpy as np
    >>> from solprop.translate.crystal import crystal_operator
    >>> linear = crystal_operator(
    ...     np.array([[[0.0, 7e6, 0.0], [0.0, 6e6, 0.0]]]),
    ...     np.array([[False, True, False]]),
    ...     omega=np.array([1e15, 2e15, 3e15]), active=np.array([True, True, False]),
    ...     beta1=3e-9, spectral_rate=np.array([0.0, 0.0, 40.0]),
    ...     transverse_rate=np.array([10.0]), evanescent_rate=200.0, z_max=1e-3,
    ...     margin=0.05)
    >>> linear.phi_constant[0, 0]  # -200 - 10 / 2; -i (7e6 - 6e6) - 10 / 2; -40 / 2
    array([-205.      +0.j,   -5.-1000000.j,  -20.      +0.j])
    >>> linear.phi_representation, linear.separable is None
    ('constant', True)
    """
    n_modes, n_branches, n_omega = np.shape(k_z)
    for name, values, shape in (
        ("admitted", admitted, (n_modes, n_omega)),
        ("omega", omega, (n_omega,)),
        ("active", active, (n_omega,)),
        ("spectral_rate", spectral_rate, (n_omega,)),
        ("transverse_rate", transverse_rate, (n_modes,)),
    ):
        if np.shape(values) != shape:
            msg = (
                f"{name} must have shape {shape} to match k_z's shape "
                f"{(n_modes, n_branches, n_omega)}, got {np.shape(values)}"
            )
            raise TranslationError(msg)
    span = _checked_span(z_max, margin)
    _check_operator_scalars(beta1, evanescent_rate, spectral_rate, transverse_rate)
    # Power rates, halved for the amplitude: (n_modes, 1, n_omega) over the branches.
    half = ((transverse_rate[:, None] + spectral_rate[None, :]) / 2)[:, None, :]
    # D is built in place in the one array the operator holds, so that no other
    # full-size volume is alive beside it: the frame's difference, then -i, then
    # the rates; the off-mask cap and the out-of-band rate are written over it.
    operator = np.empty((n_modes, n_branches, n_omega), dtype=np.complex128)
    np.subtract(k_z, beta1 * omega, out=operator)
    np.multiply(operator, -1j, out=operator)
    np.subtract(operator, half, out=operator)
    off_mask = ~admitted[:, None, :]
    np.copyto(operator, -evanescent_rate - half, where=off_mask)
    # Written last: outside the band nothing is admitted, so the cap was written there.
    np.copyto(operator, -spectral_rate / 2, where=~active)
    del half, off_mask
    # Held, so that constant_phi keeps this array as phi_constant without a copy.
    return constant_phi(
        hold(operator),
        z_max,
        n_pol=2,
        margin=margin,
        beta1=tabulate(lambda z: np.full_like(z, beta1), 0.0, span),
    )


def _check_operator_scalars(
    beta1: float,
    evanescent_rate: float,
    spectral_rate: np.ndarray,
    transverse_rate: np.ndarray,
) -> None:
    """Refuse a frame, cap or power rate the operator cannot carry, naming it."""
    if not math.isfinite(beta1):
        msg = f"beta1 must be finite, got {beta1!r} s/m"
        raise TranslationError(msg)
    if not (math.isfinite(evanescent_rate) and evanescent_rate > 0.0):
        msg = (
            f"evanescent_rate must be finite and positive, got {evanescent_rate!r} 1/m"
        )
        raise TranslationError(msg)
    for name, rate in (
        ("spectral_rate", spectral_rate),
        ("transverse_rate", transverse_rate),
    ):
        if not np.all(np.isfinite(rate)):
            count = int(np.sum(~np.isfinite(rate)))
            msg = f"{name} must be finite; {count} of {rate.size} entries are not"
            raise TranslationError(msg)
        if np.any(rate < 0.0):
            msg = (
                f"{name} is a power rate and must be non-negative, got minimum "
                f"{float(np.min(rate))!r} 1/m"
            )
            raise TranslationError(msg)


def crystal_prefactor_values(
    omega: Float[np.ndarray, " n_omega"],
    # Its own axis name, so that the check of the shapes below is reached.
    active: Bool[np.ndarray, " n_omega_a"],
    crop_scale: float,
) -> Complex[np.ndarray, " n_omega"]:
    """Return the crystal route's nonlinear prefactor of each bin.

    ``-i omega crop / (2 eps0 c)`` on the active band and exactly 0 outside it: the
    kernel's source of branch ``j`` is this times ``sum_k F_E^int_kj P_k``, which is
    ``-i crop`` times the crystal package's source map
    (:func:`~solprop.crystal.branches.source_map`) on the internal spectrum (SEP 8
    sections 4.4 and 6.4). The field map is already zero off the mask, so no mask is
    folded in here.

    Parameters
    ----------
    omega : numpy.ndarray
        The angular frequency of each bin, rad/s, shape (n_omega,).
    active : numpy.ndarray
        Bool, shape (n_omega,): the active band.
    crop_scale : float
        The time grid's crop scale ``n_t / n_to``, dimensionless.

    Returns
    -------
    numpy.ndarray
        Complex, shape (n_omega,), in 1/F (s/m over ``eps0`` in F/m), so that the
        prefactor times the field map times ``P`` in C/m^2 is in V/m^2.

    Raises
    ------
    TranslationError
        If `omega` is not one-dimensional or `active` not of its shape.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.constants import EPS0, C
    >>> from solprop.translate.crystal import crystal_prefactor_values
    >>> values = crystal_prefactor_values(
    ...     np.array([1e15, 2e15]), np.array([True, False]), 0.5)
    >>> bool(np.isclose(values[0], -0.5j * 1e15 / (2 * EPS0 * C), rtol=1e-15, atol=0))
    True
    >>> complex(values[1])
    0j
    """
    if np.ndim(omega) != 1 or np.shape(active) != np.shape(omega):
        msg = (
            "omega and active must be of one shape (n_omega,), got omega "
            f"{np.shape(omega)} and active {np.shape(active)}"
        )
        raise TranslationError(msg)
    value = -1j * (omega * crop_scale) / (2.0 * EPS0 * C)
    return np.where(active, value, 0.0)


def crystal_prefactor(
    grid: TimeGrid, n_modes: int, *, z_max: float, margin: float
) -> PiecewiseChebyshev:
    """Return the crystal route's nonlinear prefactor as a table constant along z.

    One interval of degree 0 over ``[0, z_max (1 + margin)]``, the span of
    :func:`crystal_operator`'s table, whose value at every column and branch is
    :func:`crystal_prefactor_values` of the grid's bins. The coefficients are a
    C-contiguous copy of that vector broadcast to (n_modes, 2, n_omega), not a
    zero-stride view: every array crossing the seam but the initial state must be
    C-contiguous (kernel contract section 1). It is 32 B per sample (one column and
    bin, two branches of complex128), and the compiled responses hold a second copy as
    their constant prefactor: 64 B per sample in all (not counted in SEP 8 section
    6.8). Building it holds no other full-size volume: the peak, measured with
    :mod:`tracemalloc`, is the 32 B per sample held.

    Parameters
    ----------
    grid : TimeGrid
        The run's time grid: its bins, active band and crop scale.
    n_modes : int
        The transverse columns, positive.
    z_max : float
        The run's length, m, positive and finite.
    margin : float
        The fraction of `z_max` the table extends past the end, non-negative.

    Returns
    -------
    PiecewiseChebyshev
        Complex, value shape (n_modes, 2, n_omega), read-only, for
        :func:`~solprop.translate.responses.compile_responses`'
        ``translated_prefactor``.

    Raises
    ------
    TranslationError
        If `n_modes` is not positive, or `z_max` or `margin` is invalid.

    Examples
    --------
    >>> from solprop.grid import FieldGrid
    >>> from solprop.translate.crystal import crystal_prefactor
    >>> grid = FieldGrid.from_limits(1e-3, 1e-6, (5e-7, 2e-6), 1e-13)
    >>> table = crystal_prefactor(grid, 4, z_max=1e-3, margin=0.05)
    >>> table.coefficients.shape, table.coefficients.flags.c_contiguous
    ((1, 1, 4, 2, 129), True)
    """
    # bool is an int subclass but no count; a NumPy integer is one.
    is_integer = isinstance(n_modes, int | np.integer) and not isinstance(n_modes, bool)
    if not (is_integer and n_modes >= 1):
        msg = f"n_modes must be a positive integer, got {n_modes!r}"
        raise TranslationError(msg)
    span = _checked_span(z_max, margin)
    vector = crystal_prefactor_values(grid.omega, grid.active_mask, grid.crop_scale)
    shape = (1, 1, n_modes, 2, grid.n_omega)
    return PiecewiseChebyshev(
        hold(np.ascontiguousarray(np.broadcast_to(vector, shape))),
        hold(np.array([0.0, span])),
        hold(np.zeros(1, dtype=np.intp)),
        hold(np.zeros(0)),
    )


def _ambiguous_sign(
    refusal: SignAmbiguityError,
    masked: MaskedBranches,
    thresholds: CrystalThresholds,
    *,
    columns: slice,
    bins: np.ndarray,
    n_high: float,
) -> SignAmbiguityError:
    """Return the gauge's sign-ambiguity refusal restated with the grid's sample.

    The gauge names the sample by its tile-local index ``(column, active bin)``;
    `columns` is the tile's slice of the grid's columns and `bins` the active bins'
    indices on ``grid.omega``. The restatement's ``sample`` is the grid's
    ``(column, bin)``; its branch and cosine are the gauge's. The remedy depends on
    the cause: below ``cutoff_fraction = n_hi sign_bound`` the mask admits wave
    normals steep enough to turn the field past the bound; above it the field has
    turned at a moderate tilt, near an optic axis or under strong walk-off;
    `n_high` is the largest principal index at the sample (:func:`_largest_index`).
    """
    column, position = refusal.sample
    branch = refusal.branch
    grid_column, grid_bin = columns.start + column, int(bins[position])
    branches = masked.branches
    q_x = float(branches.k_x[column, position])
    q_y = float(branches.k_y[column, position])
    omega = float(branches.omega[column, position])
    k_z = float(branches.k_z[column, position, branch])
    angle = math.atan2(math.hypot(q_x, q_y), k_z)
    cutoff, bound = thresholds.cutoff_fraction, thresholds.sign_bound
    target = n_high * bound
    shown = _beside(target, cutoff)
    if cutoff < target:
        remedy = (
            "wave normals this steep turn the field past the bound: raise "
            f"cutoff_fraction (now {cutoff!r}) to about n_hi sign_bound = "
            f"{shown} (n_hi = {n_high:.4g}), so that they are off the "
            "mask, or lower sign_bound"
        )
    else:
        verb = "equals" if cutoff == target else "already exceeds"
        remedy = (
            f"the field has turned at a moderate tilt (cutoff_fraction = {cutoff!r} "
            f"{verb} n_hi sign_bound = {shown}, n_hi = {n_high:.4g}), near an optic "
            "axis or under strong walk-off: raise angular_margin (now "
            f"{thresholds.angular_margin!r}) or lower sign_bound"
        )
    msg = (
        f"the sign of branch {branch} at grid column {grid_column} and "
        f"frequency bin {grid_bin} (q_x = {q_x!r} rad/m, q_y = {q_y!r} "
        f"rad/m, omega = {omega!r} rad/s) is ambiguous against the anchor: its "
        f"field's cosine with the anchor's is {refusal.cosine!r}, below sign_bound = "
        f"{bound!r}, and its wave normal lies {angle!r} rad from the laboratory z "
        f"axis; {remedy}"
    )
    return SignAmbiguityError(
        msg, sample=(grid_column, grid_bin), branch=branch, cosine=refusal.cosine
    )


def _beside(value: float, other: float) -> str:
    """Return `value` to three significant figures, or as many more as it takes.

    The text shows `value` on the same side of `other` as it lies, or equal to it: a
    remedy that advises a value above the current one must not print it below.
    """
    for digits in range(3, 17):
        text = f"{value:.{digits}g}"
        if np.sign(float(text) - other) == np.sign(value - other):
            return text
    return f"{value:.17g}"  # seventeen significant figures give the float back
