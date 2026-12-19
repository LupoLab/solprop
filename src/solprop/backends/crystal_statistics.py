# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

r"""The crystal route's statistics, from the stored branch amplitudes (SEP 8 6.5).

On the crystal route the state holds equal-flux branch amplitudes ``a_j`` in V/m, one
column per transverse wavevector, and each carries the axial flux
``eps0 c |a_j|^2 / 2`` (section 4.4). The whole-plane statistics are therefore exact
sums of ``|a_j|^2`` with the transverse weight ``w_c`` (``CrystalTables.column_weight``:
m^2, m or 1) and the temporal weights of :func:`solprop.fourier.energy_weights`:

.. math::

    U = \frac{\varepsilon_0 c}{2} \sum_{c, j, b} |a_{j, c, b}|^2\, w_c\, w_b ,

per branch for ``branch_energy``, per half-open window ``lo <= omega < hi`` for
``energy_window``, and per bin with :func:`solprop.fourier.spectral_density`'s
prefactor for the spectra. Regions of ``region_spectrum`` are half-open boxes of the
physical wavevector each column was solved at, ``CrystalTables.q``, compared as stored:
``q = -k^(s)`` is already the physical wavevector, so it is never negated again.

:func:`collect_crystal` answers the reference backend's statistics on a crystal
problem. :func:`crystal_energy`, the route's one definition of the energy,
:func:`off_mask_energy` and the mask diagnostic's record :class:`MaskShares` live here,
in a module that imports no backend, so that a backend's pass and this collector share
them without importing each other. :func:`magnetic_field_map` forms the branches'
magnetic field map ``F_H`` from the route's tables and operator, which the tables do not
hold (section 6.5). :func:`warn_mask_share` is the mask diagnostic's warning, and
:func:`crystal_monitor_refusal` says why a boundary monitor cannot watch a crystal
problem.
"""

import itertools
import logging
import math
import numbers
from dataclasses import dataclass

import numpy as np
from jaxtyping import Complex, Float

from solprop import fourier
from solprop.backends.spatial import _axis_statistics, _local_statistics
from solprop.constants import EPS0, C
from solprop.crystal import magnetic_map
from solprop.exceptions import BackendError
from solprop.grid import TimeGrid
from solprop.monitor import BoundaryEnergies, BoundaryMonitor
from solprop.stats import StatsSpec
from solprop.stats.catalogue import crystal_refusal
from solprop.stats.definitions import analytic_field
from solprop.translate.crystal_tables import CrystalTables
from solprop.translate.problem import PropagationProblem
from solprop.translate.routes import CrystalRoute, route_name

__all__ = [
    "REAL_SPACE_STATISTICS",
    "TIME_DOMAIN_STATISTICS",
    "WHOLE_PLANE_STATISTICS",
    "CrystalReadings",
    "MaskShares",
    "check_mask_warning",
    "collect_crystal",
    "crystal_boundary_energies",
    "crystal_energy",
    "crystal_monitor_power",
    "crystal_monitor_refusal",
    "crystal_split_sums",
    "magnetic_field_map",
    "mask_share_ratios",
    "off_mask_energy",
    "warn_mask_share",
]

logger = logging.getLogger(__name__)

WHOLE_PLANE_STATISTICS: frozenset[str] = frozenset(
    {
        "energy",
        "branch_energy",
        "energy_window",
        "spectral_flux",
        "beam_spectrum",
        "branch_spectrum",
        "region_spectrum",
    }
)
"""The statistics :func:`collect_crystal` forms as sums of ``|a_j|^2`` per sample."""

TIME_DOMAIN_STATISTICS: frozenset[str] = frozenset(
    {"peak_power", "peak_power_window", "peak_power_total", "analytic_flux"}
)
"""The statistics :func:`collect_crystal` forms from each column's analytic signals."""

REAL_SPACE_STATISTICS: frozenset[str] = frozenset(
    {"peak_intensity", "on_axis_intensity", "on_axis_spectrum", "fwhm_r", "beam_radius"}
)
"""The statistics :func:`collect_crystal` forms from E and H at the nodes."""


@dataclass(frozen=True)
class MaskShares:
    r"""Where a nonlinear polarisation's spectral content falls (SEP 8 V-E1).

    Four sums of ``nu_m w |P~_k|^2`` over the fine spectrum of the windowed
    polarisation, classified by the stored sample each part belongs to
    (:meth:`~solprop.backends.numpy_ref.crystal_pass.CrystalPass.mask_shares`). Each
    is in (C/m^2)^2 times the transverse measure: m^2 (Cartesian), m (line) or 1
    (plane wave). The raw transforms carry no sample spacing, so :attr:`total` is
    ``n_to`` times the node-weighted sum of ``P_k(t)^2`` over the fine time samples;
    the shares are meant as ratios to it.

    Attributes
    ----------
    below : float
        Fine bins below the lowest active bin, the zero frequency included.
    above : float
        Fine bins above the highest active bin, up to the fine Nyquist bin.
    off_mask : float
        Active bins at a column whose sample is off the mask ``M``.
    on_mask : float
        Active bins at a column whose sample is on ``M``: what the projection keeps.

    Examples
    --------
    >>> from solprop.backends.crystal_statistics import MaskShares
    >>> MaskShares(below=1.0, above=0.5, off_mask=0.25, on_mask=2.25).total
    4.0
    """

    below: float
    above: float
    off_mask: float
    on_mask: float

    @property
    def total(self) -> float:  # numpydoc ignore=RT01
        """The four shares' sum, in their unit."""
        return self.below + self.above + self.off_mask + self.on_mask


def crystal_energy(
    state: Complex[np.ndarray, "n_modes 2 n_omega"],
    tables: CrystalTables,
    weights: Float[np.ndarray, " n_omega"],
) -> float:
    r"""Return the equal-flux energy of a two-branch state (SEP 8 section 4.4).

    ``U = (eps0 c / 2) sum_{c, j, b} |a_j[c, b]|^2 w_c w_b``: each branch amplitude
    carries the axial flux ``eps0 c |a|^2 / 2``, and the two branches are
    flux-orthogonal, so their energies add. ``w_c`` is the column weight and ``w_b``
    the temporal energy weights. It holds one real volume of ``|a|^2`` (8 B per
    sample) and NumPy's temporaries of the weighted product.

    Parameters
    ----------
    state : numpy.ndarray
        The branch amplitudes, complex128, shape ``(n_modes, 2, n_omega)``, in V/m,
        in either picture (the picture's phase does not enter).
    tables : CrystalTables
        The route's tables, whose ``column_weight`` is the transverse weight: m^2
        (Cartesian), m (line) or 1 (plane wave).
    weights : numpy.ndarray
        The temporal energy weights, s, shape ``(n_omega,)``:
        :func:`solprop.fourier.energy_weights` of the state's grid, of its kind.

    Returns
    -------
    float
        The energy: J (Cartesian), J/m (line) or J/m^2 (plane wave).

    Raises
    ------
    BackendError
        If `state` is not ``(n_modes, 2, n_omega)`` of the tables' mask, or
        `weights` is not ``(n_omega,)``.

    Examples
    --------
    The plane wave's one column, of unit measure, and four bins, the middle two on
    the mask; a unit amplitude on one branch at a bin of weight 1e-15 s:

    >>> import numpy as np
    >>> from solprop._ownership import hold
    >>> from solprop.constants import C
    >>> from solprop.crystal import GAUGE_RULE, CrystalFrame, CrystalThresholds
    >>> from solprop.translate.crystal_tables import CrystalTables
    >>> thresholds = CrystalThresholds(  # illustrative values: SEP 8 sets none yet
    ...     cutoff_fraction=0.01, separation_margin=1e-3, angular_margin=1e-3,
    ...     birefringence_tolerance=1e-6, n_band_samples=8, anchor_tolerance=1e-3,
    ...     sign_bound=0.5, product_margin=0.5)
    >>> field_map = np.zeros((1, 3, 2, 4))
    >>> field_map[0, 0, 0, 1:3] = field_map[0, 1, 1, 1:3] = 1.0
    >>> tables = CrystalTables(
    ...     field_map=hold(field_map),
    ...     admitted=hold(np.array([[False, True, True, False]])),
    ...     q=hold(np.zeros((1, 2))), column_weight=hold(np.ones(1)),
    ...     product_box=hold(np.ones(1, bool)), d_lab=hold(np.zeros((3, 6))),
    ...     spectral_rate=hold(np.zeros(4)), transverse_rate=hold(np.zeros(1)),
    ...     evanescent_rate=200.0, beta1=1.65 / C, anchor_bin=1,
    ...     gauge_rule=GAUGE_RULE, frame=CrystalFrame.direct(1.65 / C),
    ...     thresholds=thresholds)
    >>> from solprop.backends.crystal_statistics import crystal_energy
    >>> state = np.zeros((1, 2, 4), complex)
    >>> state[0, 0, 1] = 1.0
    >>> f"{crystal_energy(state, tables, np.full(4, 1e-15)):.4e} J/m^2"
    '1.3272e-18 J/m^2'
    """
    _check_energy_shapes(state, tables, weights)
    column = np.asarray(tables.column_weight)[:, None, None]
    return 0.5 * EPS0 * C * float(np.sum(column * weights * np.abs(state) ** 2))


def off_mask_energy(
    state: Complex[np.ndarray, "n_modes 2 n_omega"],
    tables: CrystalTables,
    weights: Float[np.ndarray, " n_omega"],
) -> float:
    r"""Return the energy the sample mask would remove from a state.

    :func:`crystal_energy` of the state's samples off the mask ``M``
    (``tables.admitted``; SEP 8 section 4.5), in band or outside it: zero for a
    state on ``M``, as every state of a run is. It holds a masked copy of the state
    (16 B per sample) beside :func:`crystal_energy`'s buffers.

    Parameters
    ----------
    state : numpy.ndarray
        The branch amplitudes, complex128, shape ``(n_modes, 2, n_omega)``, in V/m.
    tables : CrystalTables
        The route's tables: the mask ``admitted`` and the column weight.
    weights : numpy.ndarray
        The temporal energy weights, s, shape ``(n_omega,)``.

    Returns
    -------
    float
        The energy off ``M``: J (Cartesian), J/m (line) or J/m^2 (plane wave).

    Raises
    ------
    BackendError
        As :func:`crystal_energy`.

    Examples
    --------
    The tables of :func:`crystal_energy`'s example, whose mask admits two of the
    four bins; ones everywhere:

    >>> import numpy as np
    >>> from solprop._ownership import hold
    >>> from solprop.constants import C
    >>> from solprop.crystal import GAUGE_RULE, CrystalFrame, CrystalThresholds
    >>> from solprop.translate.crystal_tables import CrystalTables
    >>> thresholds = CrystalThresholds(  # illustrative values: SEP 8 sets none yet
    ...     cutoff_fraction=0.01, separation_margin=1e-3, angular_margin=1e-3,
    ...     birefringence_tolerance=1e-6, n_band_samples=8, anchor_tolerance=1e-3,
    ...     sign_bound=0.5, product_margin=0.5)
    >>> field_map = np.zeros((1, 3, 2, 4))
    >>> field_map[0, 0, 0, 1:3] = field_map[0, 1, 1, 1:3] = 1.0
    >>> tables = CrystalTables(
    ...     field_map=hold(field_map),
    ...     admitted=hold(np.array([[False, True, True, False]])),
    ...     q=hold(np.zeros((1, 2))), column_weight=hold(np.ones(1)),
    ...     product_box=hold(np.ones(1, bool)), d_lab=hold(np.zeros((3, 6))),
    ...     spectral_rate=hold(np.zeros(4)), transverse_rate=hold(np.zeros(1)),
    ...     evanescent_rate=200.0, beta1=1.65 / C, anchor_bin=1,
    ...     gauge_rule=GAUGE_RULE, frame=CrystalFrame.direct(1.65 / C),
    ...     thresholds=thresholds)
    >>> from solprop.backends.crystal_statistics import (
    ...     crystal_energy, off_mask_energy)
    >>> state = np.ones((1, 2, 4), complex)
    >>> weights = np.full(4, 1e-15)
    >>> bool(off_mask_energy(state, tables, weights)
    ...      == crystal_energy(state, tables, weights) / 2.0)
    True
    """
    _check_energy_shapes(state, tables, weights)
    off = np.where(~tables.admitted[:, None, :], state, 0.0)
    return crystal_energy(off, tables, weights)


def _check_energy_shapes(
    state: np.ndarray, tables: CrystalTables, weights: np.ndarray
) -> None:
    """Refuse a state or weights that would broadcast against the tables' samples.

    A state of one column against many column weights would otherwise give a wrong
    energy silently.
    """
    n_modes, n_omega = tables.admitted.shape
    if np.shape(state) != (n_modes, 2, n_omega) or np.shape(weights) != (n_omega,):
        msg = (
            f"the crystal energy needs a state of shape {(n_modes, 2, n_omega)} and "
            f"weights of shape {(n_omega,)}, the tables' (n_modes, 2, n_omega); got "
            f"state {np.shape(state)} and weights {np.shape(weights)}"
        )
        raise BackendError(msg)


@dataclass(frozen=True, kw_only=True)
class CrystalReadings:
    """What a run has recorded beside its state, for the statistics that read it.

    A statistic that reads a reading the caller does not supply is refused by name.

    Attributes
    ----------
    absorbed_energy : numpy.ndarray or None
        The energy the node collar and the temporal absorber have removed since the
        launch, float64, shape ``(2,)``, J/m^2, J/m or J by kind, in the order of
        :data:`solprop.stats.catalogue.ABSORBED_ENERGY_CHANNELS`; ``None`` when not
        recorded.
    mask_shares : MaskShares or None
        The mask diagnostic of the state at the plane; ``None`` when not taken.

    Raises
    ------
    BackendError
        If `absorbed_energy` is not a finite float64 array of shape ``(2,)``, or
        `mask_shares` is not a ``MaskShares``.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.backends.crystal_statistics import CrystalReadings
    >>> readings = CrystalReadings(absorbed_energy=np.zeros(2), mask_shares=None)
    >>> readings.absorbed_energy.shape
    (2,)
    """

    absorbed_energy: Float[np.ndarray, "2"] | None
    mask_shares: MaskShares | None

    def __post_init__(self) -> None:
        """Refuse a reading of the wrong shape or kind.

        Raises
        ------
        BackendError
            As the class says.
        """
        absorbed = self.absorbed_energy
        if absorbed is not None and not (
            isinstance(absorbed, np.ndarray)
            and absorbed.shape == (2,)
            and absorbed.dtype == np.float64
            and bool(np.all(np.isfinite(absorbed)))
        ):
            msg = (
                "CrystalReadings.absorbed_energy must be a finite float64 array of "
                f"shape (2,), got {absorbed!r}"
            )
            raise BackendError(msg)
        if self.mask_shares is not None and not isinstance(
            self.mask_shares, MaskShares
        ):
            msg = (
                "CrystalReadings.mask_shares must be a MaskShares, got a "
                f"{type(self.mask_shares).__name__}"
            )
            raise BackendError(msg)


def check_mask_warning(level: object) -> float | None:
    """Return the mask-share warning level as a float, or ``None`` for no warning.

    SEP 8 Appendix E sets no value, so the level is always the caller's: a finite
    positive number, or ``None``, which says that no warning is wanted.

    Parameters
    ----------
    level : float or None
        The level of the off-mask share of the polarisation, relative to its part on
        the mask, above which a run warns; dimensionless.

    Returns
    -------
    float or None
        `level` as a float, or ``None``.

    Raises
    ------
    BackendError
        If `level` is neither ``None`` nor a finite real number in ``(0, inf)``.

    Examples
    --------
    >>> from solprop.backends.crystal_statistics import check_mask_warning
    >>> check_mask_warning(1e-3), check_mask_warning(None)
    (0.001, None)
    """
    if level is None:
        return None
    if isinstance(level, numbers.Real) and not isinstance(level, bool):
        value = float(level)
        if math.isfinite(value) and value > 0.0:
            return value
    msg = (
        "the mask-share warning level must be finite and positive, or None for no "
        f"warning, got {level!r}"
    )
    raise BackendError(msg)


def collect_crystal(
    spec: StatsSpec,
    state: Complex[np.ndarray, "n_columns 2 n_omega"],
    z: float,
    *,
    grid: TimeGrid,
    problem: PropagationProblem,
    tables: CrystalTables,
    node_chunk: int,
    mask_warning: float | None,
    readings: CrystalReadings | None = None,
) -> dict[str, np.ndarray]:
    r"""Collect the requested statistics of a crystal state (SEP 8 section 6.5).

    The whole-plane statistics of :data:`WHOLE_PLANE_STATISTICS`, in one pass over
    the columns, `node_chunk` at a time; ``energy`` is
    :func:`~solprop.backends.numpy_ref.crystal_pass.crystal_energy`, the one
    definition of the route's energy. Every sample of the state is counted, on the
    mask or off it: at an accepted plane the state is zero off the mask, so the sums
    are then the energy E x H carries.

    - ``energy``, ``()``, and ``branch_energy``, ``(2,)``: J/m^2, J/m or J.
    - ``energy_window``, ``(n_windows, 2)``: the energy of each branch in each window
      ``lo <= omega < hi`` of ``spec.energy_windows``, summed over the columns.
    - ``beam_spectrum`` and ``spectral_flux``, ``(n_omega,)``, the same array;
      ``branch_spectrum``, ``(2, n_omega)``; ``region_spectrum``,
      ``(n_regions, n_omega)``, the columns whose ``tables.q`` lies in each half-open
      box of ``spec.spectral_regions``. Each is ``eps0 c / 2`` times the column-weighted
      ``|a|^2`` times :func:`solprop.fourier.spectral_density`'s prefactor: J s/(rad
      m^2), J s/(rad m) or J s/rad. Summed times ``d_omega`` it is the energy on every
      interior bin; it overcounts the two end bins, as that function says.

    The time-domain statistics of :data:`TIME_DOMAIN_STATISTICS` synthesise, per
    column and `node_chunk` columns at a time, the analytic signals of the transverse
    components of ``E = F_E a`` and ``H = F_H a``
    (:func:`solprop.stats.definitions.analytic_field`), with ``F_H`` from
    :func:`magnetic_field_map`, and sum the cycle-averaged axial flux
    ``S_c(t) = Re(E_x H_y* - E_y H_x*) / 2`` over the columns with the column weights
    (transverse Parseval; section 6.5 note 1). No transverse transform is taken. Each
    is a peak over the grid's ``n_t`` time samples, in W/m^2, W/m or W by kind. A
    peak between two samples is underestimated: for a Gaussian of intensity FWHM
    ``tau`` whose peak lies ``delta <= dt / 2`` from the nearest sample, by the
    relative amount ``1 - exp(-4 ln2 delta^2 / tau^2) <= 4 ln2 delta^2 / tau^2``;
    ``peak_intensity`` and ``on_axis_intensity`` are sampled the same way.

    - ``peak_power_total``, ``()``: the peak of ``sum_c w_c S_c(t)`` of both
      branches' fields together, the cross-branch and cross-frequency flux included;
    - ``peak_power``, ``(2,)``: the same of each branch's field alone;
    - ``peak_power_window``, ``(n_windows, 2)``: ``peak_power`` of the light in each
      window ``lo <= omega < hi``;
    - ``analytic_flux``, ``()``: the branch-diagonal peak
      ``max_t sum_c w_c (eps0 c / 2) sum_j |a_{j,c}(t)|^2``, what equal-flux
      bookkeeping gives in time; it differs from ``peak_power_total`` by the flux of
      the cross-frequency and cross-branch terms. It reads the state at every
      sample, on the mask or off it, as ``energy`` does; the fields are zero off it.

    The real-space statistics of :data:`REAL_SPACE_STATISTICS` synthesise the
    transverse ``E`` and ``H`` at the nodes (section 6.5 note 3) by the kernel's
    inverse transverse transform of the columns, which sit at ``q = -k^(s)`` as
    stored, and reduce them as the free-space routes do, with the local axial flux
    ``S_z = Re(E_x H_y* - E_y H_x*) / 2`` as the intensity, never
    ``eps0 c n |E|^2 / 2``:

    - ``peak_intensity``, ``()``, W/m^2: the peak of ``S_z`` over the nodes and the
      ``n_t`` time samples;
    - ``on_axis_intensity``, ``()``, W/m^2, and ``on_axis_spectrum``, ``(n_omega,)``,
      J s/(rad m^2): the peak in time and the spectral density of ``S_z`` on the
      axis, laboratory ``z`` through the window centre, reconstructed there from the
      columns (``FreeGrid.on_axis``);
    - ``beam_radius``, ``(2,)``, and ``fwhm_r``, ``()``, m: the fluence's
      second-moment and 1/e^2 radii and its full width at half maximum, as the
      free-space routes define them (:func:`solprop.spatial.cartesian_fluence_widths`;
      one-dimensional on a line), NaN where the fluence does not define them. They
      are taken about the fluence centroid, so a walked-off beam's own size is
      measured, while the on-axis statistics stay at the window centre. On a
      Cartesian grid ``beam_radius[0]`` is the radial second-moment radius
      ``sqrt(2 <r^2>)``, for an elliptical Gaussian ``sqrt((w_x^2 + w_y^2) / 2)``,
      not a width per axis; on a line it is ``2 sqrt(<x^2>)``, a Gaussian's 1/e^2
      half-width. ``beam_radius[1]`` is the ring-averaged first 1/e^2 radius,
      which carries the shared helper's bilinear interpolation (an error of 0.5 to
      2 % measured on Gaussians).

    On the plane wave the one column is the axis: ``peak_intensity`` is
    ``peak_power_total``, the same number, and the on-axis statistics are the
    column's; it has no widths, which are refused.

    The absorbers (section 6.6):

    - ``absorbed_power``, ``(5,)``, J/m^3, J/m^2 or J/m by kind, the energy each
      channel of the operator removes per metre at the plane, in the order of
      :data:`solprop.spatial.ABSORBED_CHANNELS`: ``spectral`` and ``transverse``,
      ``(eps0 c / 2) sum alpha |a|^2 w`` with the tables' spectral collar and ramp
      rates; ``evanescent``, ``eps0 c alpha_E sum |a|^2 w`` over the in-band samples
      off the mask (a field rate, so twice it as a power rate), zero at an accepted
      plane; ``material`` and ``custom`` zero (a transparent crystal; a user's rate
      is refused at translation);
    - ``absorbed_energy``, ``(2,)``, J/m^2, J/m or J: the run's account of what the
      node collar and the temporal absorber removed since the launch, read from
      `readings`.

    The readings of the mask and the product box (sections 5.6 and 6.7), both
    dimensionless, the same shape on every kind:

    - ``mask_shares``, ``(4,)``: from the :class:`MaskShares` ``s`` of the state at
      the plane, read from `readings`, ``(s.below / s.on_mask, s.above / s.on_mask,
      s.off_mask / s.on_mask, s.on_mask / s.total)``: the first three relative to the
      part on the mask, the fourth that part's share of the total. The share of the
      total of part ``i`` is ``r_i r_3`` (and ``r_3`` for the mask itself), so the
      four add to 1. The ratios read ``sum nu |P~|^2`` over the fine grid, of which
      optical rectification puts most below the band (two thirds for one
      narrowband carrier), so only ``r_2``, the in-band part off the mask beside the
      part on it, says how much of the source the mask discards. When the part on
      the mask is zero each of the first three is ``inf`` where its part is nonzero
      and 0.0 where it is zero, and the fourth is 0.0 (all four 0.0 for a zero
      polarisation);
    - ``product_margin_share``, ``(2,)``: per branch, the energy in the columns where
      ``tables.product_box`` is False divided by the branch's energy, every bin
      counted with the weights of ``branch_energy``; 0.0 for an empty branch, and
      exactly 0.0 on the plane wave, whose one column is in the box.

    On an envelope grid the statistics of
    :data:`solprop.stats.catalogue.CRYSTAL_ENVELOPE_REFUSED` are refused by name. The
    others take the grid's own weights and spectral density
    (:func:`solprop.fourier.energy_weights` and
    :func:`solprop.fourier.spectral_density` of its kind): the envelope's two-sided
    spectrum about the carrier, each bin of weight ``dt / n_t``, where a field grid
    weighs its one-sided bins ``4 dt / n_t``. A field-grid state and the envelope state
    it maps to on the same lattice so give the same energies, and the same spectra at
    the same absolute frequencies.

    No warning is issued here: a run warns once when ``mask_shares[2]`` exceeds its
    level (:func:`warn_mask_share`).

    Memory (:mod:`tracemalloc`, a 16 x 8 grid of 129 bins and 256 time samples):

    - ``energy`` is :func:`crystal_energy` on the whole state, for bit-for-bit
      agreement with it: 1.38 times the state asked alone, whatever the chunk, when
      the chunked pass below is skipped;
    - the other whole-plane statistics are chunked: 0.26 times the state at a chunk of
      16 columns, a few real arrays of the chunk's size;
    - the time-domain statistics hold, per column of a chunk, four complex signals of
      ``n_t`` samples and the analytic signal's temporaries: measured at 140 B per
      column and time sample at a chunk of 16 (76 B for ``analytic_flux`` alone,
      184 B with every time-domain statistic and three windows). At a chunk of 16
      that is below what the crystal pass holds per node of its chunk, 96 B per fine
      time sample, 192 B per time sample here (padded twice). At a chunk of one the
      fixed accumulators, ``(n_windows + 3)`` arrays of ``n_t`` reals, add to it:
      200 B per time sample, 290 B with three windows;
    - the real-space statistics hold the pair ``(E_x, E_y)`` and
      ``Z0 (H_y, -H_x)`` of every column, two state-sized complex volumes, and the
      pair synthesised at the nodes, two more: four times the state. The peak of
      ``peak_intensity``, ``beam_radius`` or ``fwhm_r``, with the node chunk's
      analytic signals, is measured at 5.0 times the state at a chunk of one node,
      5.6 at a chunk of 16 and 14 with every node in one chunk; the on-axis
      statistics alone synthesise nothing at the nodes: 2.1, 2.7 and 5.8 times;
    - ``product_margin_share`` is chunked as the whole-plane statistics are;
      ``mask_shares`` holds nothing here (its pass is the caller's).

    Parameters
    ----------
    spec : solprop.stats.StatsSpec
        The statistics, windows and regions asked for.
    state : numpy.ndarray
        The committed branch amplitudes, complex128, shape
        ``(n_columns, 2, n_omega)``, in V/m, kernel convention.
    z : float
        The state's position, m. No statistic formed here depends on it.
    grid : solprop.grid.TimeGrid
        The temporal grid the state lives on: its spacing and kind fix the temporal
        weights and the spectral density's prefactor.
    problem : solprop.translate.problem.PropagationProblem
        The crystal problem, whose route names the refusals.
    tables : solprop.translate.crystal_tables.CrystalTables
        The route's tables: the column weights and wavevectors.
    node_chunk : int
        The columns a pass holds at once, at least 1.
    mask_warning : float or None
        The mask-share warning level, finite and positive, or ``None`` for no
        warning. Required: SEP 8 Appendix E sets no value. Checked here; the warning
        is the run's (:func:`warn_mask_share`).
    readings : CrystalReadings or None, optional
        What the run recorded beside the state, for the statistics that read it.

    Returns
    -------
    dict
        Small host arrays keyed by statistic name.

    Raises
    ------
    BackendError
        If a name is not admitted on the route or its grid kind (naming it), or
        reads a reading not supplied; if the state, the grid and the tables disagree
        in shape; if the state is not finite (naming the statistics asked); if
        `node_chunk` is below 1 or `mask_warning` is invalid; or if a value is not
        finite, other than a width NaN where the fluence does not define it and a
        ``mask_shares`` ratio ``inf`` where the part on the mask is zero.
    """
    del z  # No statistic here depends on the position.
    route = problem.route
    if not isinstance(route, CrystalRoute):
        msg = (
            f"the crystal statistics need a crystal route, got the {route_name(route)} "
            "route"
        )
        raise BackendError(msg)
    refusal = crystal_refusal(spec.names, route.kind, problem.grid_kind)
    if refusal is not None:
        raise BackendError(refusal)
    check_mask_warning(mask_warning)
    n_columns, n_omega = tables.admitted.shape
    if state.shape != (n_columns, 2, n_omega) or grid.n_omega != n_omega:
        msg = (
            f"the crystal statistics need a state of shape {(n_columns, 2, n_omega)} "
            f"on a grid of {n_omega} bins, the tables'; got a state of shape "
            f"{state.shape} on a grid of {grid.n_omega} bins"
        )
        raise BackendError(msg)
    if spec.names and not bool(np.all(np.isfinite(state))):
        # Refused here, by the statistics asked, before a reduction meets it (the
        # widths' helper would refuse it as a grid error, with a warning).
        msg = (
            f"statistics {list(spec.names)!r} on the {route_name(route)} route need "
            "a finite state, and this one holds a value that is not finite"
        )
        raise BackendError(msg)
    if node_chunk < 1:
        msg = (
            f"the crystal statistics' column chunk must be at least 1, got {node_chunk}"
        )
        raise BackendError(msg)
    wanted = set(spec.names)
    plane_wave = problem.transform.geometry is None
    values = _whole_plane(spec, state, grid, tables, node_chunk)
    # The plane wave's peak intensity is its peak_power_total: one computation.
    timed = wanted | (
        {"peak_power_total"} if plane_wave and "peak_intensity" in wanted else set()
    )
    values |= _time_domain(
        timed,
        spec.energy_windows,
        state,
        grid=grid,
        problem=problem,
        tables=tables,
        node_chunk=node_chunk,
    )
    if plane_wave and "peak_intensity" in wanted:
        # A copy: the two entries must not share one writable array.
        values["peak_intensity"] = values["peak_power_total"].copy()
    values |= _real_space(
        wanted, state, grid=grid, problem=problem, tables=tables, node_chunk=node_chunk
    )
    if "absorbed_power" in wanted:
        values["absorbed_power"] = _absorbed_power(state, grid, tables, node_chunk)
    if "absorbed_energy" in wanted:
        values["absorbed_energy"] = _absorbed_reading(readings, route_name(route))
    if "mask_shares" in wanted:
        values["mask_shares"] = _mask_ratios(readings, route_name(route))
    if "product_margin_share" in wanted:
        values["product_margin_share"] = _product_margin_share(
            state, grid, tables, node_chunk
        )
    for name, value in values.items():
        # A width the profile does not define is NaN by the catalogue's definition,
        # and a mask ratio is inf where the part on the mask is zero.
        undefined = (
            np.isnan(value)
            if name in _WIDTHS
            else np.isposinf(value)
            if name == "mask_shares"
            else False
        )
        if not np.all(np.isfinite(value) | undefined):
            msg = f"the crystal statistic {name} is not finite at this plane"
            raise BackendError(msg)
    return {name: values[name] for name in spec.names}


_WIDTHS = frozenset({"beam_radius", "fwhm_r"})
"""The widths: NaN where the fluence defines none, as ``cartesian_fluence_widths``."""


def _mask_ratios(
    readings: CrystalReadings | None, route: str
) -> Float[np.ndarray, "4"]:
    """Return ``mask_shares`` from the mask diagnostic, or refuse it without one.

    The first three parts relative to the part on the mask, then that part's share
    of the total; ``inf`` and 0.0 where the part on the mask is zero, as
    :func:`collect_crystal` documents.
    """
    if readings is None or readings.mask_shares is None:
        msg = (
            f"mask_shares on the {route} route reads the mask diagnostic of the state "
            "at the plane (CrystalReadings.mask_shares), and this collection was not "
            "given one"
        )
        raise BackendError(msg)
    return mask_share_ratios(readings.mask_shares)


def mask_share_ratios(shares: MaskShares) -> Float[np.ndarray, "4"]:
    """Return the ``mask_shares`` statistic of a mask diagnostic.

    The parts below the band, above it and in band off the mask relative to the part
    on the mask, then that part's share of the total; with nothing on the mask, each
    of the first three is ``inf`` where its part is nonzero and 0.0 where it is
    zero, and the fourth is 0.0 (:func:`collect_crystal`).

    Parameters
    ----------
    shares : MaskShares
        The diagnostic's four parts.

    Returns
    -------
    numpy.ndarray
        The four ratios, float64, shape ``(4,)``.

    Raises
    ------
    BackendError
        If a part is not finite, as for a state that carries NaN or Inf.

    Examples
    --------
    >>> from solprop.backends.crystal_statistics import MaskShares, mask_share_ratios
    >>> mask_share_ratios(MaskShares(5.0, 0.0, 1.0, 4.0)).tolist()
    [1.25, 0.0, 0.25, 0.4]
    """
    parts = (shares.below, shares.above, shares.off_mask)
    on_mask, total = shares.on_mask, shares.total
    if not all(math.isfinite(part) for part in (*parts, on_mask)):
        # NaN fails every comparison below, and would read as 0.0: refused instead.
        msg = (
            f"the mask diagnostic is not finite ({shares}): the state carries NaN or "
            "Inf, so mask_shares and the mask-share warning cannot be evaluated"
        )
        raise BackendError(msg)
    if on_mask > 0.0:
        return np.array([*(part / on_mask for part in parts), on_mask / total])
    return np.array([*(math.inf if part > 0.0 else 0.0 for part in parts), 0.0])


def _product_margin_share(
    state: Complex[np.ndarray, "n_columns 2 n_omega"],
    grid: TimeGrid,
    tables: CrystalTables,
    node_chunk: int,
) -> Float[np.ndarray, "2"]:
    """Return each branch's share of its energy in the columns outside the box.

    Section 6.7: a quadratic product of columns outside the product box aliases. The
    box is the tables' own per-column rule; the energy has ``branch_energy``'s
    weights, its ``eps0 c / 2`` cancelling. The branch's energy is the sum of the
    parts inside and outside, so a branch held wholly outside reads exactly 1.0.
    """
    weights = fourier.energy_weights(grid.n_omega, grid.dt, kind=grid.kind)
    inside = tables.product_box
    # Per part (inside, outside) and branch: sum_c w_c sum_b w_b |a|^2.
    parts = np.zeros((2, 2))
    for first in range(0, len(state), node_chunk):
        stop = min(first + node_chunk, len(state))
        per_column = tables.column_weight[first:stop, None] * (
            np.abs(state[first:stop]) ** 2 @ weights
        )
        box = inside[first:stop]
        parts[0] += np.sum(per_column[box], axis=0)
        parts[1] += np.sum(per_column[~box], axis=0)
    total = parts[0] + parts[1]
    return np.divide(parts[1], total, out=np.zeros(2), where=total > 0.0)


def warn_mask_share(
    mask_shares: Float[np.ndarray, "4"], level: float | None, *, z: float
) -> bool:
    """Log the mask diagnostic's warning when the share off the mask exceeds a level.

    The warning reads ``mask_shares[2]``, the in-band part of the polarisation off the
    sample mask relative to its part on it, which the mask discards (SEP 8 section
    5.6): the parts below and above the band follow the source (optical
    rectification, and a Kerr term's third harmonic) and say nothing about the mask.
    Logged at ``WARNING`` through this module's logger, never raised; a run calls
    this until it has warned once.

    Parameters
    ----------
    mask_shares : numpy.ndarray
        The ``mask_shares`` statistic at a plane, shape ``(4,)``, dimensionless.
    level : float or None
        The level, dimensionless, as :func:`check_mask_warning` returns it; ``None``
        never warns.
    z : float
        The plane's position, m, for the message.

    Returns
    -------
    bool
        Whether the warning was logged.

    Raises
    ------
    BackendError
        If a share is NaN or negative, as on a state that carries NaN or Inf; a
        share of ``+inf``, a nonzero part with nothing on the mask, is a defined
        ratio and is compared with the level as it stands.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.backends.crystal_statistics import warn_mask_share
    >>> warn_mask_share(np.array([2.0, 0.0, 1e-4, 0.3]), 1e-3, z=0.01)
    False
    """
    ratio = float(mask_shares[2])
    if np.any(np.isnan(mask_shares)) or np.any(mask_shares < 0.0):
        # A non-finite state would fail `ratio > level` silently: never a warning
        # that cannot fire. +inf is a defined ratio, a nonzero part over nothing on
        # the mask (mask_share_ratios, which has refused non-finite parts already).
        msg = (
            f"the mask diagnostic is not finite at z = {z:.6g} m (mask_shares = "
            f"{np.asarray(mask_shares).tolist()}): the state carries NaN or Inf, so "
            "the mask-share warning cannot be evaluated"
        )
        raise BackendError(msg)
    if level is None or not ratio > level:
        return False
    logger.warning(
        "the nonlinear polarisation's in-band part off the sample mask is %.3g of its "
        "part on the mask (mask_shares[2]) at z = %.6g m, above the warning level "
        "mask_warning = %.3g: the mask discards that much of the source (SEP 8 "
        "section 5.6); warned once per run",
        ratio,
        z,
        level,
    )
    return True


def crystal_monitor_power(
    state: Complex[np.ndarray, "n_modes 2 n_omega"],
    columns: Float[np.ndarray, " n_modes"],
    n_t: int,
    *,
    chunk: int = 64,
) -> Float[np.ndarray, " n_t"]:
    r"""Return the crystal monitor's power: the cycle-averaged equal-flux power.

    ``P(t) = (1/2) sum_c w_c sum_j |z_{j,c}(t)|^2``, with ``z_{j,c}`` the analytic
    signal of column ``c`` and branch ``j`` on the coarse time samples, whose real
    part is the column's real signal ``numpy.fft.irfft(a, n_t)``: the spectrum
    doubled at every bin but the zero and Nyquist bins, and inverted on ``n_t``
    samples. Under equal flux it is the transverse-integrated cycle-averaged
    ``S_z(t)`` without its ``eps0 c``: the modal monitor's ``x(t)^2`` averaged over
    a cycle (SEP 8 section 6.5). A transverse displacement multiplies each
    ``z_{j,c}`` by a phase, so ``P`` does not depend on where the beam is; the
    columns' instantaneous ``sum_c w_c x_{j,c}^2`` would, through its terms at twice
    the carrier, which pair ``q`` with ``q`` where the laboratory field pairs ``q``
    with ``-q``. Its sum over time is the state's equal-flux energy over
    ``eps0 c dt`` (:func:`crystal_energy`), the zero and Nyquist bins included.

    Parameters
    ----------
    state : numpy.ndarray
        Branch amplitudes, ``(n_modes, 2, n_omega)``, the FFT convention.
    columns : numpy.ndarray
        The tables' column weights, ``(n_modes,)``.
    n_t : int
        The coarse time samples.
    chunk : int, optional
        Columns transformed at a time, which bounds the temporaries.

    Returns
    -------
    numpy.ndarray
        ``P(t)``, float64, shape ``(n_t,)``.

    Examples
    --------
    One column, a unit cosine at bin 2 of 8 samples: ``|z|^2 = 1``, so ``P = 1/2``
    at every sample, where ``x(t)^2 = cos^2`` swings between 0 and 1.

    >>> import numpy as np
    >>> spectrum = np.zeros((1, 2, 5), dtype=complex)
    >>> spectrum[0, 0, 2] = 4.0
    >>> crystal_monitor_power(spectrum, np.ones(1), 8).round(12).tolist()
    [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]
    """
    # The statistics' analytic signal (stats.definitions.analytic_field) weights the
    # bins alike, 1 at the zero and Nyquist bins and 2 between; it inverts the real
    # signal (irfft), which drops those two bins' imaginary parts, so the two agree to
    # rounding (3e-16 relative measured) when both are real, as on M, where both are
    # zero. Built here a column chunk at a time, without the real signal's second
    # transform pair; not bit-identical to it.
    values = np.asarray(state, dtype=np.complex128)
    factor = np.full(values.shape[-1], 2.0)
    # A field grid's n_t is even (2 (n_omega - 1)), so the last bin is Nyquist.
    factor[0] = factor[-1] = 1.0
    power = np.zeros(n_t)
    for start in range(0, values.shape[0], chunk):
        block = slice(start, start + chunk)
        analytic = np.fft.ifft(values[block] * factor, n=n_t, axis=-1)
        density = analytic.real**2 + analytic.imag**2
        power += 0.5 * np.einsum("c,cjt->t", columns[block], density)
    return power


def crystal_boundary_energies(
    monitor: BoundaryMonitor, state: Complex[np.ndarray, "n_modes 2 n_omega"]
) -> BoundaryEnergies:
    """Return a crystal state's monitor energies, as the monitor's ``energies`` does.

    As :meth:`~solprop.monitor.BoundaryMonitor.energies`.

    The same sums with the same weights, of :func:`crystal_monitor_power` in place
    of the real-signal power the other routes read.

    Parameters
    ----------
    monitor : solprop.monitor.BoundaryMonitor
        The monitor, built with the tables' column weights.
    state : numpy.ndarray
        Branch amplitudes, ``(n_modes, 2, n_omega)``.

    Returns
    -------
    solprop.monitor.BoundaryEnergies
        ``sum_t P(t)`` and ``weights @ P``.
    """
    assert monitor.columns is not None
    power = crystal_monitor_power(state, monitor.columns, monitor.weights.shape[1])
    return BoundaryEnergies(float(power.sum()), monitor.weights @ power)


def crystal_split_sums(
    monitor: BoundaryMonitor,
    state: Complex[np.ndarray, "n_modes 2 n_omega"],
    step: float,
) -> Float[np.ndarray, " 5"]:
    """Return a crystal step's split sums, as the monitor's ``split_sums`` does.

    As :meth:`~solprop.monitor.BoundaryMonitor.split_sums`.

    The same sums, of :func:`crystal_monitor_power`: what the split takes,
    ``P (1 - exp(-alpha h))`` summed over time, then the energy and the guards' and
    the collar's energies of ``P exp(-alpha h / 2)``.

    What the split takes is the cycle-averaged removal, of ``P(t)``. The
    absorbed-energy account takes the real signal's energies before and after the
    split, so the two differ by the split's weighting of the real power's term at
    twice the carrier, which ``P`` averages out, and by the zero and Nyquist bins.

    Parameters
    ----------
    monitor : solprop.monitor.BoundaryMonitor
        The monitor, built with the tables' column weights.
    state : numpy.ndarray
        The accepted state before the split.
    step : float
        The step's length, m.

    Returns
    -------
    numpy.ndarray
        Shape ``(5,)``, in the proxy's units.
    """
    assert monitor.columns is not None
    power = crystal_monitor_power(state, monitor.columns, monitor.weights.shape[1])
    rate = monitor.weights[3]
    taken = power @ -np.expm1(-rate * step)
    half = power * np.exp(-0.5 * rate * step)
    return np.concatenate([[taken, half.sum()], monitor.weights[:3] @ half])


def crystal_monitor_refusal(
    monitor: BoundaryMonitor, problem: PropagationProblem
) -> str | None:
    r"""Return why a boundary monitor cannot watch a crystal problem, or ``None``.

    On the crystal route the monitor reads the stored branch amplitudes as the
    cycle-averaged power :func:`crystal_monitor_power` (SEP 8 section 6.5), whose
    column weights are the tables', so it must be built with
    ``columns=tables.column_weight``
    (:meth:`~solprop.monitor.BoundaryMonitor.build`); one built without them would
    weigh a line's or a plane's columns as modes. It watches the time window's edges
    only: summed over every column, it reads a pulse at a time edge wherever the
    beam is in the transverse window, the same for any transverse displacement. A
    transverse edge (:class:`~solprop.transverse_monitor.TransverseEdge`) is refused:
    each column's cycle-averaged power, summed over the transverse wavevectors, has
    no edge in node space to watch.

    Parameters
    ----------
    monitor : solprop.monitor.BoundaryMonitor
        The monitor.
    problem : solprop.translate.problem.PropagationProblem
        The problem; ``None`` is returned for a route that is not a crystal route.

    Returns
    -------
    str or None
        The reason, naming the monitor and the route, or ``None``.
    """
    route = problem.route
    if not isinstance(route, CrystalRoute):
        return None
    tables = route.tables
    name = route_name(route)
    if monitor.transverse is not None:
        return (
            f"a boundary monitor on the {name} route watches the time window's edges "
            "only: it reads each column's cycle-averaged power, summed over the "
            "transverse wavevectors, which has no edge in node space (SEP 8 section "
            "6.5 asks for one; Part II records the reduction); build it without a "
            "transverse edge"
        )
    columns = monitor.columns
    if (
        columns is None
        or columns.shape != tables.column_weight.shape
        or not np.array_equal(columns, tables.column_weight)
        or monitor.kind != problem.grid_kind
    ):
        given = None if columns is None else columns.shape
        return (
            f"a boundary monitor on the {name} route reads the branch amplitudes "
            "with the tables' column weights (SEP 8 section 6.5): build it with "
            "columns=tables.column_weight on the problem's "
            f"{problem.grid_kind!r} grid; it was built with columns {given} on a "
            f"{monitor.kind!r} grid"
        )
    return None


def _absorbed_reading(
    readings: CrystalReadings | None, route: str
) -> Float[np.ndarray, "2"]:
    """Return the absorbed-energy reading, or refuse its statistic without it."""
    if readings is None or readings.absorbed_energy is None:
        msg = (
            f"absorbed_energy on the {route} route reads the run's absorbed-energy "
            "reading (CrystalReadings.absorbed_energy), and this collection was not "
            "given one: the reference backend keeps the account only for a run whose "
            "request asks for absorbed_energy"
        )
        raise BackendError(msg)
    return readings.absorbed_energy.copy()


def _absorbed_power(
    state: Complex[np.ndarray, "n_columns 2 n_omega"],
    grid: TimeGrid,
    tables: CrystalTables,
    node_chunk: int,
) -> Float[np.ndarray, "5"]:
    """Return the power each channel of the operator ``D`` removes at the plane.

    In the order of :data:`solprop.spatial.ABSORBED_CHANNELS`, from the power rates
    the tables hold: the spectral collar's ``alpha_S`` per bin and the transverse
    ramp's ``alpha_T`` per column, each ``(eps0 c / 2) sum alpha |a|^2 w``; the
    evanescent cap's ``alpha_E``, a field rate, so twice it as a power rate, on the
    in-band samples off ``M``; nothing for the transparent crystal (``material``)
    or a user's rate, which translation refuses (``custom``). Chunked over the
    columns as the whole-plane statistics are.
    """
    conversion = 0.5 * EPS0 * C
    weights = fourier.energy_weights(grid.n_omega, grid.dt, kind=grid.kind)
    spectral_rate = tables.spectral_rate * weights
    # Off M in the active band: where D holds the cap (outside the band it does not).
    capped = ~tables.admitted & grid.active_mask
    sums = np.zeros(3)
    for first in range(0, len(state), node_chunk):
        stop = min(first + node_chunk, len(state))
        # sum_j |a_j|^2 per column and bin, times the column weight.
        power = tables.column_weight[first:stop, None] * np.sum(
            np.abs(state[first:stop]) ** 2, axis=1
        )
        sums[0] += np.sum(power @ spectral_rate)
        sums[1] += tables.transverse_rate[first:stop] @ (power @ weights)
        sums[2] += np.sum(np.where(capped[first:stop], power, 0.0) @ weights)
    return np.array(
        [
            conversion * sums[0],
            conversion * sums[1],
            conversion * 2.0 * tables.evanescent_rate * sums[2],
            0.0,
            0.0,
        ]
    )


def _whole_plane(
    spec: StatsSpec,
    state: Complex[np.ndarray, "n_columns 2 n_omega"],
    grid: TimeGrid,
    tables: CrystalTables,
    node_chunk: int,
) -> dict[str, np.ndarray]:
    """Form the requested whole-plane statistics in one pass over column chunks."""
    wanted = set(spec.names) & WHOLE_PLANE_STATISTICS
    if not wanted:
        return {}
    conversion = 0.5 * EPS0 * C
    weights = fourier.energy_weights(grid.n_omega, grid.dt, kind=grid.kind)
    if wanted == {"energy"}:
        return {"energy": np.asarray(crystal_energy(state, tables, weights))}
    regions = spec.spectral_regions if "region_spectrum" in wanted else np.zeros((0, 4))
    # sum_c w_c |a_j|^2 per branch and bin, and per region and bin over both branches.
    branches = np.zeros((2, grid.n_omega))
    in_regions = np.zeros((len(regions), grid.n_omega))
    q = tables.q
    for first in range(0, len(state), node_chunk):
        stop = min(first + node_chunk, len(state))
        weighted = (
            tables.column_weight[first:stop, None, None]
            * np.abs(state[first:stop]) ** 2
        )
        branches += np.sum(weighted, axis=0)
        q_x, q_y = q[first:stop, 0], q[first:stop, 1]
        for row, (x_low, x_high, y_low, y_high) in enumerate(regions):
            # Half-open on both axes, on the solved wavevector as stored, so that
            # regions tiling the plane tile the columns, the Nyquist column included.
            member = (x_low <= q_x) & (q_x < x_high) & (y_low <= q_y) & (q_y < y_high)
            in_regions[row] += np.sum(weighted[member], axis=(0, 1))
    # The spectral density's prefactor per bin, from its one definition.
    density = fourier.spectral_density(
        np.ones(grid.n_omega, dtype=np.complex128), grid.dt, kind=grid.kind
    )
    beam = conversion * density * np.sum(branches, axis=0)
    # Half-open windows lo <= omega < hi, as the modal energy_window gates them.
    gates = (
        (grid.omega >= spec.energy_windows[:, :1])
        & (grid.omega < spec.energy_windows[:, 1:])
    ).astype(np.float64)
    windowed = np.einsum("jb,kb,b->kj", branches, gates, weights)
    values = {
        "branch_energy": conversion * (branches @ weights),
        "energy_window": conversion * windowed,
        "beam_spectrum": beam,
        "spectral_flux": beam.copy(),
        "branch_spectrum": conversion * density * branches,
        "region_spectrum": conversion * density * in_regions,
    }
    if "energy" in wanted:
        values["energy"] = np.asarray(crystal_energy(state, tables, weights))
    return {name: values[name] for name in wanted}


def _time_domain(
    names: set[str],
    energy_windows: Float[np.ndarray, "n_windows 2"],
    state: Complex[np.ndarray, "n_columns 2 n_omega"],
    *,
    grid: TimeGrid,
    problem: PropagationProblem,
    tables: CrystalTables,
    node_chunk: int,
) -> dict[str, np.ndarray]:
    """Form the requested time-domain statistics in one pass over column chunks."""
    wanted = names & TIME_DOMAIN_STATISTICS
    if not wanted:
        return {}
    operator = _operator(problem)
    fields = wanted - {"analytic_flux"}
    windows = energy_windows if "peak_power_window" in wanted else np.zeros((0, 2))
    gates = (grid.omega >= windows[:, :1]) & (grid.omega < windows[:, 1:])
    # sum_c w_c S_c(t): of both branches, per branch, per window and branch; and the
    # branch-diagonal sum_c w_c sum_j |a_j(t)|^2.
    total = np.zeros(grid.n_t)
    branches = np.zeros((2, grid.n_t))
    windowed = np.zeros((len(windows), 2, grid.n_t))
    diagonal = np.zeros(grid.n_t)
    for first in range(0, len(state), node_chunk):
        columns = slice(first, min(first + node_chunk, len(state)))
        weight = tables.column_weight[columns]
        amplitudes = state[columns]
        for branch in (0, 1) if "analytic_flux" in wanted else ():
            signal = analytic_field(grid, amplitudes[:, branch])
            diagonal += weight @ (np.real(signal) ** 2 + np.imag(signal) ** 2)
        if not fields:
            continue
        electric = tables.field_map[columns]
        magnetic = magnetic_field_map(tables, operator, grid.omega, columns=columns)
        # S_z = Re(E_x H_y*) / 2 - Re(E_y H_x*) / 2, one product of components and
        # one branch at a time: a chunk holds four of its columns' signals at most.
        for e_component, h_component, half in ((0, 1, 0.5), (1, 0, -0.5)):
            pair = (electric[:, e_component], magnetic[:, h_component])
            summed = [
                np.zeros((len(amplitudes), grid.n_t), np.complex128) for _ in range(2)
            ]
            for branch in (0, 1):
                e_t, h_t = (
                    analytic_field(grid, table[:, branch] * amplitudes[:, branch])
                    for table in pair
                )
                branches[branch] += half * (weight @ _product(e_t, h_t))
                summed = [summed[0] + e_t, summed[1] + h_t]
                del e_t, h_t
            if "peak_power_total" in wanted:
                total += half * (weight @ _product(*summed))
            del summed
            for (row, gate), branch in itertools.product(enumerate(gates), (0, 1)):
                gated = np.where(gate, amplitudes[:, branch], 0.0)
                e_t, h_t = (
                    analytic_field(grid, table[:, branch] * gated) for table in pair
                )
                windowed[row, branch] += half * (weight @ _product(e_t, h_t))
    conversion = 0.5 * EPS0 * C
    values = {
        "peak_power_total": np.asarray(np.max(total)),
        "peak_power": np.max(branches, axis=-1),
        "peak_power_window": np.max(windowed, axis=-1),
        "analytic_flux": np.asarray(conversion * np.max(diagonal)),
    }
    return {name: values[name] for name in wanted}


def _operator(
    problem: PropagationProblem,
) -> Complex[np.ndarray, "n_columns 2 n_omega"]:
    """Return the route's constant operator ``D``, whose imaginary part holds k_z."""
    operator = problem.linear.phi_constant
    # A crystal problem's operator is constant in z; validation refuses any other.
    assert operator is not None
    return operator


def _real_space(
    names: set[str],
    state: Complex[np.ndarray, "n_columns 2 n_omega"],
    *,
    grid: TimeGrid,
    problem: PropagationProblem,
    tables: CrystalTables,
    node_chunk: int,
) -> dict[str, np.ndarray]:
    """Form the requested real-space statistics from the transverse E and its closure.

    The free route's reductions read a pair of spectra, ``field`` and ``closure``, and
    form ``(eps0 c / 2) Re(field . closure*)``. With ``field = (E_x, E_y)`` and
    ``closure = Z0 (H_y, -H_x)``, ``Z0 = 1 / (eps0 c)``, that is
    ``Re(E_x H_y* - E_y H_x*) / 2 = S_z``. Their syntheses are the kernel's inverse
    transverse transform of the stored columns, which already sit at ``q = -k^(s)``:
    nothing is negated.
    """
    wanted = names & REAL_SPACE_STATISTICS
    geometry = problem.transform.geometry
    if geometry is None:
        # The plane wave's peak intensity is formed with peak_power_total.
        wanted -= {"peak_intensity"}
    if not wanted:
        return {}
    operator = _operator(problem)
    impedance = 1.0 / (EPS0 * C)
    field = np.empty_like(state)
    closure = np.empty_like(state)
    for first in range(0, len(state), node_chunk):
        columns = slice(first, min(first + node_chunk, len(state)))
        amplitudes = state[columns]
        electric = tables.field_map[columns]
        magnetic = magnetic_field_map(tables, operator, grid.omega, columns=columns)
        # Sum over the branches j of a component's map times the amplitudes.
        field[columns] = np.einsum("ckjb,cjb->ckb", electric[:, :2], amplitudes)
        closure[columns, 0] = impedance * np.einsum(
            "cjb,cjb->cb", magnetic[:, 1], amplitudes
        )
        closure[columns, 1] = -impedance * np.einsum(
            "cjb,cjb->cb", magnetic[:, 0], amplitudes
        )
    if geometry is None:
        # The one column is the axis.
        values, _ = _axis_statistics(wanted, grid, field[0], closure[0])
        return values
    values: dict[str, np.ndarray] = {}
    axis_fluence = 0.0
    if wanted & {"on_axis_intensity", "on_axis_spectrum"}:
        values, axis_fluence = _axis_statistics(
            wanted,
            grid,
            np.einsum("r,rpw->pw", geometry.on_axis, field),
            np.einsum("r,rpw->pw", geometry.on_axis, closure),
        )
    if wanted & {"peak_intensity", "beam_radius", "fwhm_r"}:
        values |= _local_statistics(
            wanted,
            grid,
            problem.transform,
            field,
            closure,
            physical=None,
            axis_fluence=axis_fluence,
            chunk=node_chunk,
        )
    return values


def _product(
    electric: Complex[np.ndarray, "n_chunk n_t"],
    magnetic: Complex[np.ndarray, "n_chunk n_t"],
) -> Float[np.ndarray, "n_chunk n_t"]:
    """``Re(E H*)`` of an electric and a magnetic component's signals."""
    return np.real(electric) * np.real(magnetic) + np.imag(electric) * np.imag(magnetic)


def magnetic_field_map(
    tables: CrystalTables,
    operator: Complex[np.ndarray, "n_columns 2 n_omega"],
    omega: Float[np.ndarray, " n_omega"],
    *,
    columns: slice = slice(None),
) -> Float[np.ndarray, "n_chunk 3 2 n_omega"]:
    r"""Return the magnetic field map ``F_H`` of a crystal route's columns.

    The tables hold the electric map ``F_E`` only (SEP 8 section 6.5: ``F_H`` is never
    tabulated). The axial wavenumbers are recovered from the stored operator, whose
    imaginary part on the mask is ``-(k_z - beta1 omega)``:
    ``k_z = -Im D + beta1 omega``, with ``beta1`` the frame's (``tables.beta1``);
    the real part (the absorbers' rates) does not enter. Off the mask ``k_z`` is set
    to zero, where ``F_E`` and so ``F_H`` are zero. The recovery is exact while
    ``1/2 <= k_z / (beta1 omega) <= 2`` (the subtraction is then exact); near the
    transverse cutoff it is good to about one rounding of ``beta1 omega``.

    :func:`solprop.crystal.poynting.magnetic_map` wants the components last
    (``... 3 2``): the field map's frequency axis is moved before the branches, and
    ``q`` is passed as ``(n_chunk, 1)`` so that it broadcasts along frequency, not
    across columns (a flat ``q`` of ``n_chunk`` entries would broadcast silently
    against a frequency axis of the same length).

    Parameters
    ----------
    tables : solprop.translate.crystal_tables.CrystalTables
        The route's tables: ``field_map``, ``admitted``, ``q`` and ``beta1``.
    operator : numpy.ndarray
        The route's operator ``D`` (``problem.linear.phi_constant``), 1/m, complex128,
        shape ``(n_columns, 2, n_omega)``.
    omega : numpy.ndarray
        The frequency of each bin, rad/s, shape ``(n_omega,)``.
    columns : slice, optional
        The columns to form, all by default.

    Returns
    -------
    numpy.ndarray
        ``F_H`` in S (A/V), float64, shape ``(n_chunk, 3, 2, n_omega)``, the tables'
        layout: a view, frequency last, of an array whose components are contiguous.

    Raises
    ------
    BackendError
        If `operator` or `omega` does not match the tables' samples.
    solprop.exceptions.CrystalError
        As :func:`solprop.crystal.poynting.magnetic_map` does.
    """
    n_columns, n_omega = tables.admitted.shape
    if operator.shape != (n_columns, 2, n_omega) or omega.shape != (n_omega,):
        msg = (
            f"the magnetic map needs an operator of shape {(n_columns, 2, n_omega)} "
            f"and frequencies of shape {(n_omega,)}, the tables'; got "
            f"{operator.shape} and {omega.shape}"
        )
        raise BackendError(msg)
    admitted = tables.admitted[columns]
    k_z = np.where(
        admitted[:, None, :],
        -np.imag(operator[columns]) + tables.beta1 * omega,
        0.0,
    )
    q = tables.q[columns]
    magnetic = magnetic_map(
        np.moveaxis(tables.field_map[columns], -1, 1),
        np.moveaxis(k_z, -1, 1),
        omega,
        q[:, :1],
        q[:, 1:],
    )
    return np.moveaxis(magnetic, 1, -1)
