# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The degeneracy cone of a crystal run's grid against the optic axes (SEP 8 section 4.5).

:func:`cone_report` states the cone a grid admits, each optic axis's clearance, and
the cutoff fraction and the spacing that would clear the nearest one;
:func:`cutoff_fraction_for_angle` turns a chosen wave-normal angle into the cutoff
fraction that sets the cone to it, over the same band samples and active bins. The
crystal route (:mod:`solprop.driver.routes.crystal`) puts both in its construction
report and in its refusal of an optic axis inside the cone. Layer D of
``docs/dev/architecture.md`` section 3.
"""

import math
import numbers
from dataclasses import dataclass
from typing import cast

import numpy as np

from solprop._display import engineering
from solprop.constants import C
from solprop.crystal import (
    CrystalMedium,
    CrystalOrientation,
    CrystalThresholds,
    optic_axes,
)
from solprop.exceptions import CrystalError, DriverError
from solprop.grid import FreeGrid, LineGrid, PlaneWaveGrid, TimeGrid
from solprop.translate.crystal import degeneracy_cone
from solprop.translate.masks import build_masks

__all__ = ["ConeReport", "cone_report", "cutoff_fraction_for_angle"]


@dataclass(frozen=True)
class ConeReport:
    """The degeneracy cone a grid admits, against the crystal's optic axes.

    Every angle is in rad, measured from the laboratory ``z`` axis; an optic axis is a
    line, so its angle lies in ``[0, pi / 2]``.

    Attributes
    ----------
    cone : float
        The half-angle :func:`~solprop.translate.crystal.degeneracy_cone` returns,
        the lesser of the two terms below.
    grid_term : float
        ``arcsin(min(1, q_max c / (n_lo omega_lo)))``: every wave normal the grid
        holds, ``q_max`` its corner and ``omega_lo`` the lowest active frequency.
    mask_term : float
        ``arccos(min(1, cutoff_fraction / n_hi))``: every wave normal on the mask.
    axes : tuple
        Per optic axis: its laboratory direction at the band sample where it lies
        nearest ``z`` (a unit vector), that least angle over the band samples, the
        sample's frequency in rad/s, and its clearance, the angle less the cone and
        the angular margin. The degeneracy check refuses a clearance of zero or less.
    cutoff_to_clear : float or None
        ``n_hi cos(angle - angular_margin)`` for the nearest axis: a cutoff fraction
        above it, and below `least_normal_index`, keeps the mask term clear of the
        axis. ``None`` when the axis lies within the margin of ``z``, or when the
        fraction reaches `least_normal_index`: then no usable cutoff fraction
        clears it.
    spacing_to_clear : tuple of float or None
        The transverse spacings, m, ``(x, y)``, above which the grid term clears the
        nearest axis, scaled together from the grid's own (``0.0`` for an axis the
        grid does not sample: the plane wave's two, a line's ``y``). ``None`` when
        no spacing clears it.
    gauge_tilt_limit : float
        ``arccos(sign_bound)``: the gauge's sign rule refuses an in-plane branch
        tilted beyond about this angle (SEP 8 section 6.3 part 4).
    gauge_cutoff : float
        ``n_hi sign_bound``: a cutoff fraction at or above it keeps the cone inside
        that limit in principal-plane geometry.
    least_normal_index : float
        The least index of a forward branch at normal incidence over the band
        samples and the active bins. A cutoff fraction at or above it leaves bins of
        the band with no sample on the mask, so `cutoff_to_clear` is ``None`` when
        it would reach it.
    branch_reach : tuple of float
        Per forward branch, slow first: the angle from ``z`` of its wave normal at
        the edge of the mask, the least over the band samples and the active bins.
        The mask compares a
        sample's smaller forward root with ``cutoff_fraction omega / c`` (SEP 8
        section 4.5, condition 2), so both branches stop at the transverse
        wavenumber ``q_e = (omega / c) sqrt(n_f^2 - cutoff_fraction^2)``, ``n_f``
        the smaller forward index, and branch ``j`` of index ``n_j`` reaches
        ``arcsin(q_e c / (n_j omega))``: ``arccos(cutoff_fraction / n_f)`` for the
        smaller root, less for the larger, and both within the cone. The indices
        are those at normal incidence: exact for a branch whose index does not turn
        with the wave normal (an ordinary wave), an estimate otherwise. The grid's
        corner can stop a branch sooner (the grid term).

    Examples
    --------
    See :func:`cone_report`.
    """

    cone: float
    grid_term: float
    mask_term: float
    axes: tuple[tuple[tuple[float, float, float], float, float, float], ...]
    cutoff_to_clear: float | None
    spacing_to_clear: tuple[float, float] | None
    gauge_tilt_limit: float
    gauge_cutoff: float
    least_normal_index: float
    branch_reach: tuple[float, float]


def _active_bins(grid: TimeGrid) -> np.ndarray:
    """Return the active bins' frequencies, rad/s, in bin order."""
    return np.asarray(grid.omega)[build_masks(grid).active_mask]


def _band_samples(grid: TimeGrid, n_band_samples: int) -> np.ndarray:
    """Return the band samples, rad/s, the degeneracy check takes.

    ``n_band_samples`` equally spaced frequencies from the lowest to the highest
    active bin, as :func:`~solprop.translate.crystal.branch_tiles` finds them; the
    thresholds have checked the count.
    """
    omega = _active_bins(grid)
    return np.linspace(float(np.min(omega)), float(np.max(omega)), n_band_samples)


def _band_indices(
    medium: CrystalMedium, grid: TimeGrid, n_band_samples: int
) -> tuple[np.ndarray, float, float]:
    """Return the band samples, rad/s, and the least and greatest principal index.

    The indices are taken over the band samples and the active bins, as
    :func:`~solprop.translate.crystal.degeneracy_cone` takes them from
    :func:`~solprop.translate.crystal.branch_tiles`.
    """
    band = _band_samples(grid, n_band_samples)
    sampled = np.concatenate((band, _active_bins(grid)))
    index = np.sqrt(medium.principal_permittivity(sampled))
    return band, float(np.min(index)), float(np.max(index))


def cone_report(
    medium: CrystalMedium,
    orientation: CrystalOrientation,
    grid: TimeGrid,
    space: PlaneWaveGrid | LineGrid | FreeGrid,
    *,
    thresholds: CrystalThresholds,
) -> ConeReport:
    r"""Return the degeneracy cone a grid admits and the clearance of each optic axis.

    The cone is :func:`~solprop.translate.crystal.degeneracy_cone` over the active
    band of `grid`, with ``n_lo`` and ``n_hi`` the least and greatest principal index
    over its ``n_band_samples`` equally spaced samples and its active bins, as the
    run's tables take it (SEP 8 section 4.5). Each optic axis is taken at the band
    samples alone; the degeneracy check also searches between them, so it can
    refuse an axis whose clearance here is positive.

    For the nearest axis, at angle :math:`\theta` and margin :math:`m`, the cone
    clears it when :math:`\theta_c<\theta-m`: through the mask term when the cutoff
    fraction exceeds :math:`n_{hi}\cos(\theta-m)`, or through the grid term when the
    corner :math:`q_{\max}<n_{lo}\,\omega_{lo}\sin(\theta-m)/c`, that is when every
    transverse spacing is scaled up by :math:`q_{\max}c/(n_{lo}\,\omega_{lo}
    \sin(\theta-m))`.

    Parameters
    ----------
    medium : solprop.crystal.CrystalMedium
        The crystal, whose models must cover the active band.
    orientation : solprop.crystal.CrystalOrientation
        The rotation from its principal frame to the laboratory.
    grid : solprop.grid.TimeGrid
        The run's time grid; its active bins set the band.
    space : solprop.grid.PlaneWaveGrid, LineGrid or FreeGrid
        The transverse grid.
    thresholds : solprop.crystal.CrystalThresholds
        The run's thresholds: `cutoff_fraction`, `angular_margin`,
        `n_band_samples` and `sign_bound` are read.

    Returns
    -------
    ConeReport
        The cone, its terms, each axis's clearance and the remedies.

    Raises
    ------
    DriverError
        If `medium` is not a :class:`~solprop.crystal.medium.CrystalMedium`,
        `orientation` not a :class:`~solprop.crystal.medium.CrystalOrientation` or
        `thresholds` not a :class:`~solprop.crystal.thresholds.CrystalThresholds`.
    CrystalError
        If the crystal is isotropic at a band sample (every direction is an optic
        axis), or the band is outside a model's range.
    TranslationError
        As :func:`~solprop.translate.crystal.degeneracy_cone`, where the grid reaches
        grazing incidence.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.crystal import CrystalMedium, CrystalOrientation, CrystalThresholds
    >>> from solprop.driver.routes.crystal_cone import cone_report
    >>> from solprop.grid import FieldGrid, LineGrid
    >>> from solprop.physdata import SellmeierGlass
    >>> def constant(n):
    ...     return SellmeierGlass(
    ...         name="test", source="constant", wavelength_range=(2e-7, 5e-6),
    ...         citation="a dispersionless index", poles=((n**2 - 1.0, 0.0),))
    >>> medium = CrystalMedium.uniaxial(
    ...     ordinary=constant(1.66), extraordinary=constant(1.55),
    ...     chi2=np.zeros((3, 6)), form="d", source="no tensor",
    ...     symmetry_tolerance=0.0)
    >>> thresholds = CrystalThresholds(  # illustrative values: SEP 8 sets none yet
    ...     cutoff_fraction=0.05, separation_margin=1e-3, angular_margin=0.05,
    ...     birefringence_tolerance=1e-4, n_band_samples=16, anchor_tolerance=1e-3,
    ...     sign_bound=0.5, product_margin=0.5)
    >>> grid = FieldGrid.from_limits(1e-3, 800e-9, (4e-7, 2e-6), 200e-15)
    >>> report = cone_report(
    ...     medium, CrystalOrientation.from_wave_normal(np.radians(29.0), 0.0), grid,
    ...     LineGrid(64e-6, 64), thresholds=thresholds)
    >>> round(report.cone, 3), round(report.axes[0][1], 3), report.axes[0][3] < 0
    (0.668, 0.506, True)
    >>> round(report.cutoff_to_clear, 3), round(report.spacing_to_clear[0] * 1e6, 2)
    (1.49, 2.81)
    """
    _refuse_medium(medium)
    if not isinstance(orientation, CrystalOrientation):
        msg = (
            "orientation must be a CrystalOrientation, got "
            f"{type(orientation).__name__}: {orientation!r}"
        )
        raise DriverError(msg, parameter="orientation")
    if not isinstance(thresholds, CrystalThresholds):
        msg = (
            "thresholds must be a CrystalThresholds, got "
            f"{type(thresholds).__name__}: {thresholds!r}"
        )
        raise DriverError(msg, parameter="thresholds")
    band, n_low, n_high = _band_indices(medium, grid, thresholds.n_band_samples)
    omega_low = float(band[0])
    bins = _active_bins(grid)
    cone = degeneracy_cone(
        medium, orientation, space, omega_bins=bins, thresholds=thresholds
    )
    corner = math.hypot(np.max(np.abs(space.k_x)), np.max(np.abs(space.k_y)))
    margin = thresholds.angular_margin
    axes = _axis_angles(medium, orientation, band, cone + margin)
    nearest = min(axes, key=lambda axis: axis[3])
    clear = nearest[1] - margin
    normal = _normal_indices(medium, orientation, np.concatenate((band, bins)))
    least_normal = float(np.min(normal))
    cutoff = spacing = None
    if clear > 0.0:
        fraction = n_high * math.cos(clear)
        # At or above the smaller forward index the mask empties bins of the band
        # (cutoff_fraction_for_angle refuses such a fraction for the same reason).
        cutoff = fraction if fraction < least_normal else None
        scale = corner * C / (n_low * omega_low * math.sin(clear))
        spacing = cast(
            "tuple[float, float]", tuple(scale * one for one in _spacings(space))
        )
    return ConeReport(
        cone=cone,
        grid_term=math.asin(min(1.0, corner * C / (n_low * omega_low))),
        mask_term=math.acos(min(1.0, thresholds.cutoff_fraction / n_high)),
        axes=axes,
        cutoff_to_clear=cutoff,
        spacing_to_clear=spacing,
        gauge_tilt_limit=math.acos(thresholds.sign_bound),
        gauge_cutoff=n_high * thresholds.sign_bound,
        least_normal_index=least_normal,
        branch_reach=_branch_reach(normal, thresholds.cutoff_fraction),
    )


def _refuse_medium(medium: object) -> None:
    """Refuse, by name, a `medium` that is not a CrystalMedium."""
    if not isinstance(medium, CrystalMedium):
        msg = f"medium must be a CrystalMedium, got {type(medium).__name__}: {medium!r}"
        raise DriverError(msg, parameter="medium")


def _normal_indices(
    medium: CrystalMedium, orientation: CrystalOrientation, band: np.ndarray
) -> np.ndarray:
    """Return the two forward indices at normal incidence per frequency, slow first.

    For a wave normal along ``z`` they are ``1 / sqrt(lambda)`` for the eigenvalues
    ``lambda`` of the ``xy`` block of the inverse laboratory permittivity (the
    transverse ``D`` field's); shape ``(n_band, 2)`` for the ``n_band`` frequencies
    of `band`, rad/s.
    """
    impermeability = np.linalg.inv(medium.permittivity_lab(band, orientation))
    # eigvalsh sorts ascending, so the larger index, the slow branch, comes first.
    return 1.0 / np.sqrt(np.linalg.eigvalsh(impermeability[..., :2, :2]))


def cutoff_fraction_for_angle(
    medium: CrystalMedium,
    grid: TimeGrid,
    max_angle: float,
    *,
    n_band_samples: int,
    orientation: CrystalOrientation | None = None,
) -> float:
    r"""Return the cutoff fraction that sets the degeneracy cone to an angle from z.

    Once a transverse grid reaches evanescence at the lowest active frequency, the
    cutoff fraction alone sets the degeneracy cone, ``cos(theta_c) = f_c / n_hi``
    (:func:`~solprop.translate.crystal.degeneracy_cone`), so it is chosen with the
    crystal's orientation so that its optic axes lie outside the cone and its
    angular margin. This returns

    .. math::

        f_c = n_{hi} \cos\theta_{\max},

    with ``n_hi`` the greatest principal index over `n_band_samples` equally spaced
    samples of the grid's active band and its active bins, as
    :func:`~solprop.translate.crystal.degeneracy_cone` computes it for a run. With this
    fraction the cone is at most `max_angle`, equal to it to rounding where the mask
    term binds.

    The cone bounds the admitted wave normals; it is not what each branch reaches.
    The mask compares a sample's smaller forward root with ``f_c omega / c`` (SEP 8
    section 4.5, condition 2), so both branches stop at the transverse wavenumber
    where the smaller root, of index ``n_s`` at normal incidence, meets the cutoff:
    ``q = (omega / c) sqrt(n_s^2 - f_c^2)``. The branch of the smaller root reaches
    about ``arccos(f_c / n_s)`` there, less than `max_angle`; the other, of index
    ``n_j > n_s``, reaches only ``arcsin(sqrt(n_s^2 - f_c^2) / n_j)``, less again.
    No sample of a frequency is admitted at all once ``f_c`` reaches ``n_s``.
    Given `orientation`, a fraction at or above the least forward index at ``q = 0``
    over the band samples and the active bins is refused, since it leaves bins of
    the band with no admitted sample; without it, the caller must make that check.

    It is a convenience for a value the caller states: nothing takes it by default,
    and the number goes into
    :class:`~solprop.crystal.thresholds.CrystalThresholds` by hand.
    The gauge's sign rule needs the fraction above about ``n_hi sign_bound`` as well
    (SEP 8 section 6.3 part 4).

    Parameters
    ----------
    medium : CrystalMedium
        The crystal, whose models must cover the active band.
    grid : TimeGrid
        The run's time grid: its active bins set the band.
    max_angle : float
        The cone's angle from the laboratory ``z`` axis, rad, in ``(0, pi / 2)``.
    n_band_samples : int
        The band samples, at least 2: the run's
        :attr:`~solprop.crystal.thresholds.CrystalThresholds.n_band_samples`.
    orientation : CrystalOrientation or None, optional
        The crystal's orientation, to check the fraction against the forward
        indices at normal incidence; ``None`` makes no such check.

    Returns
    -------
    float
        The cutoff fraction, dimensionless, in ``(0, n_hi)``.

    Raises
    ------
    DriverError
        If `medium` is not a :class:`~solprop.crystal.medium.CrystalMedium` or
        `orientation` not a
        :class:`~solprop.crystal.medium.CrystalOrientation` or None, if `max_angle`
        is not a real number in ``(0, pi / 2)``, if `n_band_samples` is not an
        integer of at least 2, or, given `orientation`, if the fraction is at or
        above the least forward index over the band at normal incidence.
    CrystalError
        As :meth:`~solprop.crystal.medium.CrystalMedium.principal_permittivity`, if
        the band is outside a model's range.

    Examples
    --------
    >>> import math
    >>> import numpy as np
    >>> from solprop.crystal import CrystalMedium, CrystalOrientation
    >>> from solprop.grid import FieldGrid
    >>> from solprop.physdata import SellmeierGlass
    >>> from solprop.driver.routes.crystal_cone import cutoff_fraction_for_angle
    >>> def constant(n):
    ...     return SellmeierGlass(
    ...         name="test", source="constant", wavelength_range=(2e-7, 5e-6),
    ...         citation="a dispersionless index", poles=((n**2 - 1.0, 0.0),))
    >>> medium = CrystalMedium.uniaxial(
    ...     ordinary=constant(1.66), extraordinary=constant(1.55),
    ...     chi2=np.zeros((3, 6)), form="d", source="no tensor",
    ...     symmetry_tolerance=0.0)
    >>> grid = FieldGrid.from_limits(1e-3, 800e-9, (4e-7, 2e-6), 200e-15)
    >>> orientation = CrystalOrientation.from_wave_normal(math.radians(29.0), 0.0)
    >>> fraction = cutoff_fraction_for_angle(
    ...     medium, grid, 0.45, n_band_samples=16, orientation=orientation)
    >>> round(fraction, 6), round(1.66 * math.cos(0.45), 6)
    (1.494742, 1.494742)
    """
    _refuse_medium(medium)
    if orientation is not None and not isinstance(orientation, CrystalOrientation):
        msg = (
            "orientation must be a CrystalOrientation or None, got "
            f"{type(orientation).__name__}: {orientation!r}"
        )
        raise DriverError(msg, parameter="orientation")
    if (
        isinstance(max_angle, bool)
        or not isinstance(max_angle, numbers.Real)
        or not math.isfinite(float(max_angle))
        or not 0.0 < float(max_angle) < math.pi / 2.0
    ):
        msg = f"max_angle must be a real number in (0, pi / 2) rad, got {max_angle!r}"
        raise DriverError(msg, parameter="max_angle")
    if (
        isinstance(n_band_samples, bool)
        or not isinstance(n_band_samples, numbers.Integral)
        or n_band_samples < 2
    ):
        msg = f"n_band_samples must be an integer of at least 2, got {n_band_samples!r}"
        raise DriverError(msg, parameter="n_band_samples")
    # The band and indices cone_report and degeneracy_cone take.
    band, _, n_high = _band_indices(medium, grid, int(n_band_samples))
    fraction = n_high * math.cos(float(max_angle))
    if orientation is not None:
        sampled = np.concatenate((band, _active_bins(grid)))
        least = float(np.min(_normal_indices(medium, orientation, sampled)))
        if fraction >= least:
            msg = (
                f"the cutoff fraction for max_angle = {float(max_angle)!r} rad is "
                f"{fraction:.6g}, at or above {least:.6g}, the least index a "
                "forward branch has over the band at normal incidence: the mask "
                "compares the smaller forward root, so bins of the band would keep "
                "no sample at all; give a larger max_angle"
            )
            raise DriverError(msg, parameter="max_angle")
    return fraction


def _branch_reach(normal: np.ndarray, cutoff_fraction: float) -> tuple[float, float]:
    """Return each branch's least wave-normal angle from z at the mask's edge, rad.

    - ``normal``: the forward indices at normal incidence, ``(n_band, 2)``, slow
      first; the second column is the smaller root's, which the mask compares.
    """
    # q_e c / omega; zero where the cutoff reaches the smaller index (no sample).
    edge = np.sqrt(np.maximum(normal[:, 1] ** 2 - cutoff_fraction**2, 0.0))
    reach = np.min(np.arcsin(np.minimum(1.0, edge[:, None] / normal)), axis=0)
    return float(reach[0]), float(reach[1])


def _axis_angles(
    medium: CrystalMedium,
    orientation: CrystalOrientation,
    band: np.ndarray,
    limit: float,
) -> tuple[tuple[tuple[float, float, float], float, float, float], ...]:
    """Return each optic axis's least angle from z over the band samples.

    - ``limit``: the cone plus the angular margin, rad, which the clearance subtracts.
    - Returns: per axis (as :func:`~solprop.crystal.optic_axes` orders them), its
      laboratory direction, angle and frequency there, and its clearance.
    """
    rotation = np.asarray(orientation.rotation)
    found: list[list[tuple[float, float, np.ndarray]]] = []
    for omega, principal in zip(band, medium.principal_permittivity(band), strict=True):
        for index, axis in enumerate(optic_axes(principal)):
            laboratory = rotation @ axis
            angle = math.acos(min(1.0, abs(float(laboratory[2]))))
            if index == len(found):
                found.append([])
            found[index].append((angle, float(omega), laboratory))
    report = []
    for samples in found:
        angle, omega, laboratory = min(samples, key=lambda sample: sample[0])
        direction = cast(
            "tuple[float, float, float]", tuple(float(one) for one in laboratory)
        )
        report.append((direction, angle, omega, angle - limit))
    return tuple(report)


def _spacings(space: PlaneWaveGrid | FreeGrid) -> tuple[float, float]:
    """Return a grid's node spacings in x and y, m; 0.0 for an axis it lacks."""
    if isinstance(space, PlaneWaveGrid):
        return 0.0, 0.0
    return tuple(  # pyright: ignore[reportReturnType] - two axes
        float(axis[1] - axis[0]) if axis.size > 1 else 0.0
        for axis in (space.x, space.y)
    )


def _cone_refusal(
    error: CrystalError,
    medium: CrystalMedium,
    orientation: CrystalOrientation,
    grid: TimeGrid,
    space: PlaneWaveGrid | FreeGrid,
    *,
    thresholds: CrystalThresholds,
) -> DriverError | None:
    """Return a refusal of an optic axis inside the cone, with its remedies, or None.

    ``None`` when no axis at the band samples has a clearance of zero or less, or the
    report cannot be formed (an isotropic crystal): the original error then stands.
    """
    try:
        report = cone_report(medium, orientation, grid, space, thresholds=thresholds)
    except CrystalError:
        return None
    direction, angle, omega, clearance = min(report.axes, key=lambda axis: axis[3])
    if clearance > 0.0:
        return None
    text = (
        f"{error}; on this grid the degeneracy cone is {report.cone:.4g} rad (grid "
        f"term {report.grid_term:.4g} rad, mask term {report.mask_term:.4g} rad), and "
        f"the optic axis along {_vector(direction)} lies {angle:.4g} rad from z at "
        f"omega = {omega:.4g} rad/s, a clearance of {clearance:.4g} rad after "
        f"angular_margin = {thresholds.angular_margin!r} rad: "
    )
    if report.spacing_to_clear is None:
        text += (
            "no cutoff fraction or spacing clears an axis that close to z; choose "
            "another orientation"
        )
        return DriverError(text, parameter="thresholds")
    spacing_x, spacing_y = report.spacing_to_clear
    coarser = f"{spacing_x * 1e6:.3g} um in x" + (
        f" and {spacing_y * 1e6:.3g} um in y" if spacing_y > 0.0 else ""
    )
    if report.cutoff_to_clear is None:
        text += (
            f"coarsen the transverse spacing above {coarser}; no cutoff fraction "
            f"clears it, as one would reach {report.least_normal_index:.4g}, the "
            "least forward index at normal incidence, and leave bins of the band "
            "with no sample on the mask"
        )
    else:
        text += (
            f"raise cutoff_fraction above {report.cutoff_to_clear:.4g} and below "
            f"{report.least_normal_index:.4g} "
            "(cutoff_fraction_for_angle(medium, grid, angle, n_band_samples=..., "
            "orientation=orientation) computes one from an angle), or coarsen the "
            f"transverse spacing above {coarser}; keep cutoff_fraction at or above "
            f"n_hi sign_bound = {report.gauge_cutoff:.4g} for the gauge's sign rule "
            "(the manual's crystal page explains both)"
        )
    return DriverError(text, parameter="thresholds")


def _vector(values: tuple[float, float, float]) -> str:
    """Return a unit vector as a short tuple of rounded components."""
    return "(" + ", ".join(f"{one:.4g}" for one in values) + ")"


def _angle(value: float) -> str:
    """Return an angle in rad and in degrees."""
    return f"{value:.4g} rad ({math.degrees(value):.4g} deg)"


def _least_clearance(cone: ConeReport) -> float:
    """Return the least clearance of an optic axis, rad."""
    return min(axis[3] for axis in cone.axes)


def _remedy_text(cone: ConeReport) -> str:
    """Return the cutoff fraction and the spacing that would clear the nearest axis."""
    if cone.spacing_to_clear is None:
        return "no cutoff fraction or spacing: the axis lies within the margin of z"
    spacings = [
        f"{engineering(value, 'm')} in {axis}"
        for axis, value in zip("xy", cone.spacing_to_clear, strict=True)
        if value > 0.0
    ]
    spacing = (
        f"a spacing above {' and '.join(spacings)}"
        if spacings
        else "no spacing (the grid has no transverse axis)"
    )
    clearance = _least_clearance(cone)
    if cone.cutoff_to_clear is None:
        remedy = f"{spacing}; no cutoff_fraction below the least forward index"
    else:
        remedy = f"cutoff_fraction above {cone.cutoff_to_clear:.6g}, or {spacing}"
    if clearance > 0.0:
        return (
            f"already clear by {_angle(clearance)}; each alone would clear the "
            f"nearest axis: {remedy}"
        )
    return remedy
