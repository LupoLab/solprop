# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The crystal route's leaf, and the one-node transform of the plane wave (SEP 8 6.5).

:class:`CrystalTables` is what a crystal problem carries across the seam beside its
transform: the branch field map on the sample mask, the transverse wavevector each
column was solved at, the column weights and product box, the laboratory tensor, the
rates, the frame and its anchor, the gauge rule and the thresholds that built them
(``docs/dev/kernel-contract.md``, "The route union"). It checks its own rows; the route
(:class:`solprop.translate.routes.CrystalRoute`) checks them against its transform.

:func:`plane_wave_transform` is the transform the plane-wave kind carries: one node of
kind ``"modal"`` with no geometry, whose matrices satisfy the contract and which the
crystal route's executor does not read.
"""

import math
import numbers
from dataclasses import dataclass
from typing import Final

import numpy as np
from jaxtyping import Bool, Complex, Float

from solprop._ownership import hold
from solprop._validation import is_real
from solprop.crystal import GAUGE_RULE, CrystalFrame, CrystalThresholds
from solprop.crystal.thresholds import CUBIC_PRODUCT_LIMIT
from solprop.exceptions import TranslationError
from solprop.grid import TimeGrid
from solprop.translate.chebyshev import PiecewiseChebyshev
from solprop.translate.modal import Transform

__all__ = ["CrystalTables", "plane_wave_transform"]

_CARRIER_MODULUS_TOLERANCE: Final = 4.0 * float(np.finfo(np.float64).eps)
"""How far the modulus of a carrier sample may depart from 1, absolutely.

A carrier built as ``exp(1j phase)``, or from integers on the carrier lattice as
``(-1)^m exp(2 pi i (m n mod n_to) / n_to)``, rounds its cosine and sine and the modulus
once each, so its modulus departs from 1 by at most about one ``eps`` (one ``eps``
exactly, the largest seen over fine axes of 64 to 98 304 samples); four leaves a factor
four, and refuses a carrier that is not a pure phase."""

_KERR_LEAST_FFAC: Final = 4.5
"""The least ``ffac`` the Kerr term's temporal rule suggests, a tenth above 4.4.

:meth:`~solprop.grid.FieldGrid.from_limits` puts the fine Nyquist frequency at
``ffac omega_max / 2`` and keeps active bins out to just past ``1.1 omega_max``, so its
grids meet the strict rule for ``ffac`` above 4.4; at 4.4 they can sit at equality."""


def _kerr_temporal_refusal(
    chi3: float,
    *,
    n_to: int,
    crop_index: np.ndarray,
    active_mask: np.ndarray,
    ffac: float,
) -> str | None:
    """Return why a fine grid cannot hold the Kerr term's cubic products, or ``None``.

    The temporal rule of SEP 8 section 6.7, strict: a cubic product of the highest
    active bin ``h`` reaches bin ``3 h``, which the fine grid's ``n_to`` samples, with
    Nyquist bin ``N = n_to // 2``, store at ``3 h`` modulo ``2 N``, folded onto
    ``[0, N]``; that lies above the band exactly when ``N > 2 h``. The text names both
    indices, the bin the product lands on and an ``ffac`` that suffices: the least
    tenth that puts ``N`` above ``2 h`` at the same bin spacing, and at least
    :data:`_KERR_LEAST_FFAC`. One rule for the assembly and for the problem's own
    check, so that both refuse alike.

    - ``chi3``: nonzero (the caller's condition for a Kerr term).
    - ``crop_index``, ``active_mask``: each coarse bin's fine index and the active
      bins, of a field grid or of a problem's grids.
    """
    active = np.flatnonzero(active_mask)
    # No active bin, nothing to fold. The assembly refuses a field grid with none by
    # name before it asks this (`crystal_assembly._refuse_inputs`); a problem with
    # none is refused by its prefactor's checks (`_check_prefactor_constant`,
    # `_check_crystal_prefactor`).
    if active.size == 0:
        return None
    nyquist = n_to // 2
    highest = int(crop_index[active[-1]])
    if nyquist > 2 * highest:
        return None
    lowest = int(crop_index[active[0]])
    if 3 * highest <= 2 * nyquist:
        lands = 2 * nyquist - 3 * highest
        fold = f"folds back to bin 2 x {nyquist} - 3 x {highest} = {lands}"
    else:  # the product wraps past the whole period before it folds
        wrapped = (3 * highest) % (2 * nyquist)
        lands = min(wrapped, 2 * nyquist - wrapped)
        fold = f"folds back, modulo the period 2 x {nyquist}, to bin {lands}"
    where = (
        "onto the band"
        if lowest <= lands <= highest
        else f"outside the active bins {lowest} to {highest}"
    )
    quadratic = (
        "; the grid cannot hold the quadratic products either, which need the "
        "Nyquist bin at twice the highest active bin or above"
        if nyquist < 2 * highest
        else ""
    )
    suffices = max(
        math.ceil(10.0 * ffac * (2 * highest + 1) / nyquist) / 10.0, _KERR_LEAST_FFAC
    )
    return (
        f"insufficient temporal product support for the Kerr term (chi3 = "
        f"{chi3!r} m^2/V^2): the fine grid's Nyquist bin index {nyquist} is not "
        f"above twice the highest active bin index, 2 x {highest} = "
        f"{2 * highest}; a cubic product of the highest active frequency reaches "
        f"bin 3 x {highest} and {fold}, {where} (SEP 8 section 6.7){quadratic}; the "
        f"grid has ffac = {ffac!r}: build it with ffac of about {suffices:g} or more"
    )


@dataclass(frozen=True, eq=False)
class CrystalTables:
    r"""The tables a crystal route carries (SEP 8 section 6.5).

    Columns are the stored transverse columns of the route's transform, ``x`` fastest
    (one column on the plane wave); frequencies are the kernel's bins. Every array is
    read-only, C-contiguous and finite. Two instances compare by identity.

    Attributes
    ----------
    field_map : numpy.ndarray
        The branch field map :math:`F_E^{\rm int}`, float64, shape
        ``(n_modes, 3, 2, n_omega)``, dimensionless: the laboratory ``(x, y, z)``
        components of each equal-flux branch, frequency contiguous. Exactly zero
        where `admitted` is false.
    admitted : numpy.ndarray
        The sample mask :math:`M`, bool, shape ``(n_modes, n_omega)``; false outside
        the active band.
    q : numpy.ndarray
        The physical transverse wavevector ``(k_x, k_y)`` each column was solved at,
        rad/m, float64, shape ``(n_modes, 2)``: ``0.0 - k^(s)`` of the column's
        stored wavevector, with no negative zero.
    column_weight : numpy.ndarray
        The column's weight in a transverse sum, float64, shape ``(n_modes,)``,
        positive: the grid's spectral weights, in m^2 (Cartesian), m (line) or 1
        (plane wave).
    product_box : numpy.ndarray
        Bool, shape ``(n_modes,)``: whether the column lies in the box
        ``|q_x| <= f max|q_x|`` and ``|q_y| <= f max|q_y|``, ``f`` the thresholds'
        product margin, and ``3 |j| < N`` on each axis, ``j`` the column's integer
        DFT index and ``N`` the axis's sample count, within which the launch may put
        light (:func:`~solprop.translate.crystal.product_box`), unless it is handed
        over (`handed_over`).
    d_lab : numpy.ndarray
        The contracted second-order tensor in the laboratory frame, m/V, float64,
        shape ``(3, 6)``, columns (xx, yy, zz, yz, xz, xy).
    spectral_rate : numpy.ndarray
        The spectral absorber's power rate per bin, 1/m, float64, shape
        ``(n_omega,)``, non-negative.
    transverse_rate : numpy.ndarray
        The transverse safety ramp's power rate per column, 1/m, float64, shape
        ``(n_modes,)``, non-negative; zeros without a transverse design.
    evanescent_rate : float
        The field rate of samples off the mask in the active band, 1/m, positive.
    beta1 : float
        The frame's group delay per length, s/m, positive.
    anchor_bin : int
        The frequency bin of the gauge's anchor, an index into the frequency axis at
        which the column at ``q = 0`` (column 0) is admitted.
    gauge_rule : str
        The gauge and labelling rule the field map is signed by; equal to
        :data:`solprop.crystal.gauge.GAUGE_RULE`.
    frame : solprop.crystal.CrystalFrame
        The frame as requested.
    thresholds : solprop.crystal.CrystalThresholds
        The thresholds the tables were built with.
    chi3 : float, optional
        The coefficient of the isotropic instantaneous Kerr term
        ``P = eps0 chi3 (E.E) E`` on the laboratory field (SEP 8 section 4.10), m^2/V^2,
        finite and real, of either sign; ``0.0``, the default, for none (``-0.0`` is
        held as ``0.0``). Nonzero only with a product margin below one half (SEP 8
        section 6.7).
    carrier : numpy.ndarray or None, optional
        The carrier factor of an envelope grid's products (SEP 8 section 4.9),
        complex128, one-dimensional, read-only and C-contiguous, a pure phase (modulus
        1 within four ``eps``): the kernel's ``exp(+i omega0 t)`` on the grid's own
        ``t_fine``, the centred fine time axis ``t_n = (n - n_to / 2) dt_fine``,
        ``n_to`` samples, the conjugate of the optics convention's factor, since the
        kernel holds the envelope as ``A exp(+i omega0 t)``.
        :func:`~solprop.translate.crystal_envelope.carrier_samples` returns it so, held,
        and the tables take that array as it stands.
        ``None``, the default, on a field grid, which resolves the carrier. Its length
        is the problem's to check against the grid (``PropagationProblem.validate``).
    kerr_harmonics : bool, optional
        Whether the Kerr term's two carrier-harmonic groups are formed on an envelope
        grid: the third-harmonic group, ``2 omega0`` above the carrier, and the doubly
        conjugated one, ``2 omega0`` below it. ``False`` skips both, which the problem
        admits only with a Kerr term whose groups lie off the active band. ``True`` is
        the default, and the only value the problem admits on a field grid, whose real
        cubic is evaluated whole, and in tables without a Kerr term.
    handed_over : bool, optional
        Whether the launch holds a state handed over from an earlier stage's field
        plane (SEP 62 section 4.8). Such a state may fill columns outside
        `product_box`, as a running state does, so the problem's validation holds it to
        the sample mask `admitted` alone. ``False``, the default, holds the launch to
        the box as well. It changes what is checked, not what runs.

    Raises
    ------
    TranslationError
        As :meth:`validate` does, on construction.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop._ownership import hold
    >>> from solprop.constants import C
    >>> from solprop.crystal import GAUGE_RULE, CrystalFrame, CrystalThresholds
    >>> from solprop.translate.crystal_tables import CrystalTables
    >>> thresholds = CrystalThresholds(  # illustrative values: SEP 8 sets none yet
    ...     cutoff_fraction=0.01, separation_margin=1e-3, angular_margin=1e-3,
    ...     birefringence_tolerance=1e-6, n_band_samples=8, anchor_tolerance=1e-3,
    ...     sign_bound=0.5, product_margin=0.5)
    >>> admitted = hold(np.array([[False, True, True, False]]))
    >>> field_map = np.zeros((1, 3, 2, 4))
    >>> field_map[0, 0, 0, 1:3] = field_map[0, 1, 1, 1:3] = 1.0
    >>> tables = CrystalTables(
    ...     field_map=hold(field_map), admitted=admitted, q=hold(np.zeros((1, 2))),
    ...     column_weight=hold(np.ones(1)), product_box=hold(np.ones(1, bool)),
    ...     d_lab=hold(np.zeros((3, 6))), spectral_rate=hold(np.zeros(4)),
    ...     transverse_rate=hold(np.zeros(1)), evanescent_rate=200.0,
    ...     beta1=1.65 / C, anchor_bin=1, gauge_rule=GAUGE_RULE,
    ...     frame=CrystalFrame.direct(1.65 / C), thresholds=thresholds)
    >>> tables.validate() is None
    True
    """

    field_map: Float[np.ndarray, "n_modes 3 2 n_omega"]
    admitted: Bool[np.ndarray, "n_modes n_omega"]
    q: Float[np.ndarray, "n_modes 2"]
    column_weight: Float[np.ndarray, " n_modes"]
    product_box: Bool[np.ndarray, " n_modes"]
    d_lab: Float[np.ndarray, "3 6"]
    spectral_rate: Float[np.ndarray, " n_omega"]
    transverse_rate: Float[np.ndarray, " n_modes"]
    evanescent_rate: float
    beta1: float
    anchor_bin: int
    gauge_rule: str
    frame: CrystalFrame
    thresholds: CrystalThresholds
    chi3: float = 0.0
    carrier: Complex[np.ndarray, " n_to"] | None = None
    kerr_harmonics: bool = True
    handed_over: bool = False

    def __post_init__(self) -> None:
        """Check the tables on construction (:meth:`validate`).

        Raises
        ------
        TranslationError
            As :meth:`validate` does.
        """
        self.validate()

    def validate(self) -> None:
        """Check every row of the contract's table, naming the field it refuses.

        Shapes, dtypes, frozen storage and finiteness; the field map exactly zero off
        the mask; the rates' signs; the anchor on an admitted bin; the gauge rule; the
        frame's and thresholds' types; the product box reproduced exactly from `q` and
        the thresholds' product margin, with the strict two-thirds limit; the Kerr
        coefficient finite and real, and zero unless that margin is below one half;
        the carrier, when present, a frozen, finite, one-dimensional complex128 array
        of pure phases; and ``kerr_harmonics`` and ``handed_over`` each a ``bool``.

        Raises
        ------
        TranslationError
            Naming the field (``CrystalTables.<field>``) and what is wrong with it.
        """
        n_modes, n_omega = self._check_field_map()
        for name, shape, dtype in (
            ("admitted", (n_modes, n_omega), np.bool_),
            ("q", (n_modes, 2), np.float64),
            ("column_weight", (n_modes,), np.float64),
            ("product_box", (n_modes,), np.bool_),
            ("d_lab", (3, 6), np.float64),
            ("spectral_rate", (n_omega,), np.float64),
            ("transverse_rate", (n_modes,), np.float64),
        ):
            _check_array(name, getattr(self, name), shape, dtype)
        # One component and branch at a time, so that the check holds a bool or two
        # per sample, not a copy of the field map.
        off_mask = ~self.admitted
        nonzero = sum(
            int(np.count_nonzero((self.field_map[:, i, j, :] != 0.0) & off_mask))
            for i in range(3)
            for j in range(2)
        )
        if nonzero:
            msg = (
                "CrystalTables.field_map must be exactly zero where admitted is false; "
                f"{nonzero} such entries are not"
            )
            raise TranslationError(msg)
        if not np.all(self.column_weight > 0.0):
            msg = (
                "CrystalTables.column_weight must be positive, got minimum "
                f"{float(np.min(self.column_weight))!r}"
            )
            raise TranslationError(msg)
        for name in ("spectral_rate", "transverse_rate"):
            rate = getattr(self, name)
            if np.any(rate < 0.0):
                msg = (
                    f"CrystalTables.{name} is a power rate and must be non-negative, "
                    f"got minimum {float(np.min(rate))!r}"
                )
                raise TranslationError(msg)
        for name in ("evanescent_rate", "beta1"):
            value = getattr(self, name)
            if not (is_real(value) and math.isfinite(value) and float(value) > 0.0):
                msg = f"CrystalTables.{name} must be finite and positive, got {value!r}"
                raise TranslationError(msg)
        self._check_anchor(n_omega)
        self._check_records()
        self._check_product_box()
        self._check_chi3()
        self._check_carrier()
        for name in ("kerr_harmonics", "handed_over"):
            value = getattr(self, name)
            if not isinstance(value, bool):
                msg = (
                    f"CrystalTables.{name} must be a bool, got a "
                    f"{type(value).__name__} ({value!r})"
                )
                raise TranslationError(msg)

    def _check_field_map(self) -> tuple[int, int]:
        """Check the field map, whose shape sets ``(n_modes, n_omega)``."""
        values = self.field_map
        if not isinstance(values, np.ndarray):
            msg = (
                "CrystalTables.field_map must be an array, got a "
                f"{type(values).__name__}"
            )
            raise TranslationError(msg)
        shape = values.shape
        if len(shape) != 4 or shape[1:3] != (3, 2):
            msg = (
                "CrystalTables.field_map must have shape (n_modes, 3, 2, n_omega), got "
                f"{shape}"
            )
            raise TranslationError(msg)
        _check_array("field_map", values, shape, np.float64)
        return shape[0], shape[3]

    def _check_anchor(self, n_omega: int) -> None:
        """Check the anchor indexes an admitted bin of the ``q = 0`` column."""
        anchor = self.anchor_bin
        if (
            not isinstance(anchor, numbers.Integral)
            or isinstance(anchor, bool)
            or not 0 <= anchor < n_omega
            or not self.admitted[0, anchor]
        ):
            msg = (
                "CrystalTables.anchor_bin must index a bin admitted at q = 0 on an "
                f"axis of {n_omega} bins, got {anchor!r}"
            )
            raise TranslationError(msg)

    def _check_records(self) -> None:
        """Check the gauge rule, the frame and the thresholds, and beta1 against both.

        A direct frame states the group delay per length itself, so ``beta1`` is it,
        exactly (:func:`solprop.crystal.frame.frame_group_delay` returns it unchanged).
        """
        if self.gauge_rule != GAUGE_RULE:
            msg = (
                f"CrystalTables.gauge_rule must be {GAUGE_RULE!r}, the rule this "
                f"release signs the branches by, got {self.gauge_rule!r}"
            )
            raise TranslationError(msg)
        for name, kind in (("frame", CrystalFrame), ("thresholds", CrystalThresholds)):
            value = getattr(self, name)
            if not isinstance(value, kind):
                msg = (
                    f"CrystalTables.{name} must be a {kind.__name__}, got a "
                    f"{type(value).__name__}"
                )
                raise TranslationError(msg)
        delay = self.frame.group_delay
        if delay is not None and self.beta1 != delay:
            msg = (
                f"CrystalTables.beta1 is {self.beta1!r} and the direct frame's group "
                f"delay {delay!r}; they must be equal"
            )
            raise TranslationError(msg)

    def _check_product_box(self) -> None:
        """Check the box is ``|q| <= f max|q|`` and ``3 |j| < N`` per axis, exactly.

        SEP 8 6.7, as :func:`~solprop.translate.crystal.product_box` builds it.
        ``|q|`` equals ``|k^(s)|`` exactly, since negation is exact, so the box of the
        solved wavevectors is the box of the stored ones. An axis's sample count
        ``N`` is the number of distinct values of ``q`` on it, and a column's integer
        DFT index ``|j|`` is ``|q|`` in units of ``max|q| / (N // 2)``, the largest
        index being ``N // 2`` on either parity.
        """
        margin = self.thresholds.product_margin
        magnitude = np.abs(self.q)
        inside = np.all(magnitude <= margin * np.max(magnitude, axis=0), axis=1)
        for axis in (0, 1):
            count = int(np.unique(self.q[:, axis]).size)
            largest = float(np.max(magnitude[:, axis]))
            if largest > 0.0:
                index = np.rint(magnitude[:, axis] * ((count // 2) / largest))
                inside &= 3 * index < count
        if not np.array_equal(self.product_box, inside):
            disagree = int(np.count_nonzero(self.product_box != inside))
            msg = (
                f"CrystalTables.product_box disagrees in {disagree} of "
                f"{inside.size} columns with |q| <= {margin!r} max|q| and "
                "3 |j| < N per axis, j a column's DFT index and N the axis's count"
            )
            raise TranslationError(msg)

    def _check_chi3(self) -> None:
        """Check the Kerr coefficient, held as a float, and the margin it needs.

        A cubic product of a band ``|k| <= K`` on an axis whose stored wavenumbers
        reach the Nyquist value ``k_max`` reaches ``3K`` and is stored at
        ``3K - 2 k_max``, outside the band exactly when ``K < k_max / 2`` (SEP 8
        section 6.7). The product box includes its edge and 0.5 is exact, so at a
        margin of 0.5 an axis of an even number of samples holds the column at half
        the Nyquist index, whose cubic folds onto the opposite edge column, in the
        box: the margin must lie below
        :data:`~solprop.crystal.thresholds.CUBIC_PRODUCT_LIMIT`. A ``bool``, a
        complex number or an array is refused, never truncated; a real value is held
        as a Python float, so that a single-precision one does not lower the
        coefficient's precision, and ``-0.0`` as ``0.0``.
        """
        chi3 = self.chi3
        try:
            finite = is_real(chi3) and math.isfinite(chi3)
        except OverflowError:  # an int beyond the float range
            finite = False
        if not finite:
            msg = f"CrystalTables.chi3 must be a finite real number, got {chi3!r}"
            raise TranslationError(msg)
        object.__setattr__(self, "chi3", float(chi3) + 0.0)
        margin = self.thresholds.product_margin
        if chi3 != 0.0 and margin >= CUBIC_PRODUCT_LIMIT:
            msg = (
                f"CrystalTables.chi3 is {chi3!r} with a product margin of {margin!r}: "
                "with a Kerr term the stated margin must lie below one half on every "
                "kind, the plane wave included (the one-half rule: on a transverse "
                "axis a cubic Kerr product folds back into a box reaching one half "
                f"or more of it); state product_margin < {CUBIC_PRODUCT_LIMIT!r}"
            )
            raise TranslationError(msg)

    def _check_carrier(self) -> None:
        """Check the carrier, when present: a frozen, finite vector of pure phases.

        Finiteness is checked before the modulus, which a NaN would pass.
        """
        carrier = self.carrier
        if carrier is None:
            return
        if not isinstance(carrier, np.ndarray) or carrier.ndim != 1 or not carrier.size:
            shape = carrier.shape if isinstance(carrier, np.ndarray) else None
            msg = (
                "CrystalTables.carrier must be None or a one-dimensional array of at "
                f"least one sample, got a {type(carrier).__name__}"
                + ("" if shape is None else f" of shape {shape}")
            )
            raise TranslationError(msg)
        _check_array("carrier", carrier, carrier.shape, np.complex128)
        departure = float(np.max(np.abs(np.abs(carrier) - 1.0)))
        if departure > _CARRIER_MODULUS_TOLERANCE:
            msg = (
                "CrystalTables.carrier must lie on the unit circle within "
                f"{_CARRIER_MODULUS_TOLERANCE!r}; its modulus departs from 1 by up to "
                f"{departure!r}"
            )
            raise TranslationError(msg)


def _check_array(
    name: str, values: object, shape: tuple[int, ...], dtype: type
) -> None:
    """Refuse a table that is not a frozen, C-contiguous, finite array of its kind.

    - ``shape``: the shape the contract and the field map's size give the row.
    """
    if not isinstance(values, np.ndarray):
        msg = f"CrystalTables.{name} must be an array, got a {type(values).__name__}"
        raise TranslationError(msg)
    if values.shape != shape or values.dtype != dtype:
        msg = (
            f"CrystalTables.{name} must be {np.dtype(dtype).name} of shape {shape}, "
            f"got {values.dtype} of shape {values.shape}"
        )
        raise TranslationError(msg)
    if values.flags.writeable or not values.flags.c_contiguous:
        msg = (
            f"CrystalTables.{name} must be read-only and C-contiguous; arrays crossing "
            "the seam are frozen"
        )
        raise TranslationError(msg)
    if dtype is not np.bool_ and not np.all(np.isfinite(values)):
        bad = int(np.count_nonzero(~np.isfinite(values)))
        msg = f"CrystalTables.{name} has {bad} of {values.size} entries not finite"
        raise TranslationError(msg)


def plane_wave_transform(grid: TimeGrid, *, z_max: float, margin: float) -> Transform:
    """Build the one-node transform the plane-wave crystal route carries.

    The plane wave crosses the seam as a transform of kind ``"modal"`` with no
    geometry (SEP 8 section 6.4, item 7): one node whose synthesis is the grid's
    oversampling pad scale, as every route's synthesis carries it, an identity
    projection, no taper, a constant effective area of 1 m^2 and a node weight of 1.
    These satisfy the contract, which derives ``n_modes`` from the matrices; the
    crystal route's executor reads its tables, not them.

    Parameters
    ----------
    grid : solprop.grid.TimeGrid
        The temporal grid; supplies the pad scale ``n_to / n_t``.
    z_max : float
        Length the run covers, m, positive and finite.
    margin : float
        Fraction of `z_max` the effective-area table extends beyond the end,
        non-negative and finite: the linear operator's own margin.

    Returns
    -------
    solprop.translate.modal.Transform
        One node, one mode and one component, with ``geometry is None``.

    Raises
    ------
    TranslationError
        If `z_max` or `margin` is invalid.

    Examples
    --------
    >>> from solprop.grid import FieldGrid
    >>> from solprop.translate.crystal_tables import plane_wave_transform
    >>> grid = FieldGrid.from_limits(1e-3, 800e-9, (400e-9, 2e-6), 200e-15)
    >>> transform = plane_wave_transform(grid, z_max=1e-3, margin=0.05)
    >>> transform.kind, transform.n_modes, transform.geometry is None
    ('modal', 1, True)
    >>> float(transform.synthesis[0, 0]) == grid.pad_scale
    True
    """
    if not (math.isfinite(z_max) and z_max > 0.0):
        msg = f"z_max must be positive and finite, got {z_max!r}"
        raise TranslationError(msg)
    if not (math.isfinite(margin) and margin >= 0.0):
        msg = f"margin must be non-negative and finite, got {margin!r}"
        raise TranslationError(msg)
    # One interval of degree zero: the area is constant, and 1 m^2 makes the plane
    # wave's per-unit-area measure explicit wherever the area is read as a diagnostic.
    aeff = PiecewiseChebyshev(
        hold(np.ones((1, 1))),
        hold(np.array([0.0, z_max * (1.0 + margin)])),
        hold(np.zeros(1, dtype=np.intp)),
        hold(np.zeros(0)),
    )
    identity = hold(np.ones((1, 1)))
    return Transform(
        synthesis=hold(np.array([[grid.pad_scale]])),
        projection=identity,
        projection_coarse=identity,
        taper_scale=None,
        aeff=aeff,
        node_weights=hold(np.ones(1)),
        kind="modal",
    )
