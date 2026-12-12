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
hold (section 6.5).
"""

import math
import numbers
from dataclasses import dataclass

import numpy as np
from jaxtyping import Complex, Float

from solprop import fourier
from solprop.constants import EPS0, C
from solprop.crystal import magnetic_map
from solprop.exceptions import BackendError
from solprop.grid import TimeGrid
from solprop.stats import StatsSpec
from solprop.stats.catalogue import crystal_refusal
from solprop.translate.crystal_tables import CrystalTables
from solprop.translate.problem import PropagationProblem
from solprop.translate.routes import CrystalRoute, route_name

__all__ = [
    "WHOLE_PLANE_STATISTICS",
    "CrystalReadings",
    "MaskShares",
    "check_mask_warning",
    "collect_crystal",
    "crystal_energy",
    "magnetic_field_map",
    "off_mask_energy",
]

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


@dataclass(frozen=True)
class MaskShares:
    r"""Where a quadratic polarisation's spectral content falls (SEP 8 V-E1).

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
        :func:`solprop.fourier.energy_weights` of the field grid.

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

    Besides a chunk's temporaries (8 B per sample of the chunk, a few times over), it
    holds :func:`crystal_energy`'s when ``energy`` is asked: a real array the size of
    the state and its weighted product, 16 B per sample.

    Parameters
    ----------
    spec : solprop.stats.StatsSpec
        The statistics, windows and regions asked for.
    state : numpy.ndarray
        The committed branch amplitudes, complex128, shape
        ``(n_columns, 2, n_omega)``, in V/m, kernel convention.
    z : float
        The state's position, m. No whole-plane statistic depends on it.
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
        warning. Required: SEP 8 Appendix E sets no value.
    readings : CrystalReadings or None, optional
        What the run recorded beside the state, for the statistics that read it.

    Returns
    -------
    dict
        Small host arrays keyed by statistic name.

    Raises
    ------
    BackendError
        If a name is not admitted on the route (naming it), is admitted but not
        built here yet, or reads a reading not supplied; if the state, the grid and
        the tables disagree in shape; if `node_chunk` is below 1 or `mask_warning`
        is invalid; or if a value is not finite.
    """
    del z  # The whole-plane statistics do not depend on the position.
    route = problem.route
    if not isinstance(route, CrystalRoute):
        msg = (
            f"the crystal statistics need a crystal route, got the {route_name(route)} "
            "route"
        )
        raise BackendError(msg)
    refusal = crystal_refusal(spec.names, route.kind)
    if refusal is not None:
        raise BackendError(refusal)
    check_mask_warning(mask_warning)
    _refuse_unbuilt(spec.names, route_name(route))
    n_columns, n_omega = tables.admitted.shape
    if state.shape != (n_columns, 2, n_omega) or grid.n_omega != n_omega:
        msg = (
            f"the crystal statistics need a state of shape {(n_columns, 2, n_omega)} "
            f"on a grid of {n_omega} bins, the tables'; got a state of shape "
            f"{state.shape} on a grid of {grid.n_omega} bins"
        )
        raise BackendError(msg)
    if node_chunk < 1:
        msg = (
            f"the crystal statistics' column chunk must be at least 1, got {node_chunk}"
        )
        raise BackendError(msg)
    values = _whole_plane(spec, state, grid, tables, node_chunk)
    if "absorbed_energy" in spec.names:
        values["absorbed_energy"] = _absorbed_reading(readings, route_name(route))
    for name, value in values.items():
        if not np.all(np.isfinite(value)):
            msg = f"the crystal statistic {name} is not finite at this plane"
            raise BackendError(msg)
    return {name: values[name] for name in spec.names}


_NOT_BUILT_YET = frozenset(
    {
        "peak_power",
        "peak_power_window",
        "peak_power_total",
        "analytic_flux",
        "peak_intensity",
        "on_axis_intensity",
        "on_axis_spectrum",
        "fwhm_r",
        "beam_radius",
        "absorbed_power",
        "mask_shares",
        "product_margin_share",
    }
)
"""Admitted statistics the reference backend does not form on the crystal route yet."""


def _refuse_unbuilt(names: tuple[str, ...], route: str) -> None:
    """Refuse the admitted statistics not formed on the crystal route yet, by name."""
    unbuilt = [name for name in names if name in _NOT_BUILT_YET]
    if unbuilt:
        msg = f"statistics {unbuilt!r} on the {route} route are not built yet"
        raise BackendError(msg)


def _absorbed_reading(
    readings: CrystalReadings | None, route: str
) -> Float[np.ndarray, "2"]:
    """Return the absorbed-energy reading, or refuse its statistic without it."""
    if readings is None or readings.absorbed_energy is None:
        msg = (
            f"absorbed_energy on the {route} route reads the run's absorbed-energy "
            "reading (CrystalReadings.absorbed_energy), and this collection was not "
            "given one; the reference backend does not record it yet"
        )
        raise BackendError(msg)
    return readings.absorbed_energy.copy()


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

    :func:`solprop.crystal.magnetic_map` wants the components last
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
        As :func:`solprop.crystal.magnetic_map` does.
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
