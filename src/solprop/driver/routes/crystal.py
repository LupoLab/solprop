# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The crystal route's constructor body and translation (SEP 8 section 5).

:meth:`solprop.driver.simulation.Simulation.from_crystal` builds a χ⁽²⁾ crystal run
here: :func:`from_crystal_body` refuses by name what the crystal route does not take,
resolves the frame, the statistics and the boundaries, realises the launch
(:func:`~solprop.translate.crystal_launch.crystal_launch_state`) and builds the
simulation around a :class:`CrystalSpec`; :func:`crystal_translation` maps the
settings onto :func:`~solprop.translate.crystal_assembly.assemble_crystal`.
:func:`cone_report` states the degeneracy cone a grid admits against the crystal's
optic axes, with the cutoff fraction and the spacing that would clear the nearest one
(SEP 8 section 4.5): a launch refused for an optic axis inside the cone is re-raised
with those numbers. Layer D of ``docs/dev/architecture.md`` section 3.
"""

import dataclasses
import logging
import math
import numbers
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Literal, cast

import numpy as np

from solprop.boundaries import Absorber, SpatialAbsorber
from solprop.constants import C
from solprop.crystal import (
    CrystalFrame,
    CrystalMedium,
    CrystalOrientation,
    CrystalThresholds,
    optic_axes,
)
from solprop.crystal.launch import CrystalLaunch
from solprop.driver.crystal_record import crystal_record
from solprop.driver.routes.spatial import (
    _refuse_plane_wave,
    _transverse_specification,
)
from solprop.driver.settings import (
    SimulationSettings,
    _adopted,
    _same_setting,
    _scheme,
    _spatial_default,
    _spatial_settings,
)
from solprop.exceptions import CrystalError, DriverError
from solprop.grid import FieldGrid, FreeGrid, LineGrid, PlaneWaveGrid, TimeGrid
from solprop.monitor import DEFAULT_BOUNDARY_CHECK, BoundaryCheck
from solprop.stats import default_spec
from solprop.stepper.controller import PIController
from solprop.stepper.multistep import Multistep
from solprop.stepper.runge_kutta import RungeKutta
from solprop.stepper.tableau import DOPRI5
from solprop.translate.crystal import degeneracy_cone
from solprop.translate.crystal_assembly import assemble_crystal
from solprop.translate.crystal_launch import (
    LaunchState,
    _principal_band,
    crystal_launch_state,
)
from solprop.translate.masks import AbsorberScheme
from solprop.translate.problem import PropagationProblem, Translation
from solprop.translate.routes import crystal_tables_of, route_name

if TYPE_CHECKING:
    from solprop.driver.simulation import Simulation

__all__ = [
    "RESPONSES",
    "ConeReport",
    "CrystalSpec",
    "adopted_settings",
    "check_crystal",
    "cone_report",
    "crystal_kind_name",
    "crystal_translation",
    "describe",
    "from_crystal_body",
    "launch_text",
    "medium_text",
    "monitor_columns",
    "orientation_text",
    "record",
    "refuse_session_method",
    "refuse_settings",
    "representation",
    "resolved_settings",
    "resumed_ledgers",
    "run_options",
    "summary_rows",
    "thresholds_text",
]

logger = logging.getLogger(__name__)

_KIND_NAMES: Final = {
    PlaneWaveGrid: "plane-wave crystal",
    LineGrid: "line crystal",
    FreeGrid: "Cartesian crystal",
}
"""The name of each crystal kind, as the translation's route names it."""

_ENERGY_UNITS: Final = {
    "plane-wave crystal": "J/m^2",
    "line crystal": "J/m",
    "Cartesian crystal": "J",
}
"""The unit of a crystal run's energies on each kind: a fluence, per metre of y, J."""

_UNTAKEN: Final[Mapping[str, tuple[object, str]]] = {
    "stretch": (None, "the crystal translation lands with the stepper's own stretch"),
    "interval_cap": (None, "the crystal operator is constant along z"),
    "interpolate_planes": (False, "the crystal translation lands on every plane"),
    "step_planes": (0, "the crystal translation saves the requested planes alone"),
    "density": (None, "a crystal has no number density"),
    "shock": (True, "the crystal prefactor keeps its whole frequency dependence"),
    "prefactor_index": (None, "the crystal prefactor is the route's own"),
    "quadrature": (None, "a crystal has no modal transform"),
    "components": (None, "a crystal has no modal transform"),
    "ionisation_field_range": (None, "a crystal has no ionisation"),
    "polarisation_taper": (
        False,
        "the polarisation taper is refused in a crystal (SEP 8 section 6.7, V-E4)",
    ),
    "evanescent_rate": (None, "the crystal route fixes its evanescent rate"),
    "adiabatic_accuracy": (None, "a crystal does not vary along z"),
    "tdse_execution": (None, "a crystal has no TDSE response"),
}
"""The settings the crystal translation does not take: their defaults, and why.

Each must be left at its default, or :func:`from_crystal_body` refuses it by name
rather than dropping it."""

_NO_TOLERANCE = (
    "the crystal route has no qualified tolerance yet (SEP 8 Q9): give "
    "SimulationSettings(controller=PIController(rtol=..., atol=...)); under a fixed "
    "schedule it is recorded and does not step"
)


@dataclass(frozen=True, eq=False)
class CrystalSpec:
    """What a crystal simulation is built from beside its time grid and settings.

    Held by a :class:`~solprop.driver.simulation.Simulation` built with
    :meth:`~solprop.driver.simulation.Simulation.from_crystal`, which reads its
    translation, record and run from it. Compares by identity.

    Attributes
    ----------
    space : solprop.grid.PlaneWaveGrid, LineGrid or FreeGrid
        The transverse grid.
    medium : solprop.crystal.CrystalMedium
        The crystal.
    orientation : solprop.crystal.CrystalOrientation
        The rotation from its principal frame to the laboratory.
    frame : solprop.crystal.CrystalFrame
        The moving frame, as given or defaulted.
    thresholds : solprop.crystal.CrystalThresholds
        The thresholds of SEP 8 Appendix E, every one stated.
    launch : solprop.crystal.CrystalLaunch
        The launch as described.
    spatial_absorber : solprop.boundaries.SpatialAbsorber or None
        The transverse boundary the translation resolves: ``None`` on the plane wave
        and for no ramp.
    launch_state : solprop.translate.crystal_launch.LaunchState
        The realised launch: the branch amplitudes the run starts from, read-only,
        with the removed share and the projection's condition number.
    mask_warning : float or None
        The mask-share warning level the run and its record use, finite and
        positive, or ``None`` for no warning.
    launch_budget : float
        The share of a launch member's field norm that may be zeroed off the mask
        or outside the product box, as stated.
    """

    space: PlaneWaveGrid | LineGrid | FreeGrid
    medium: CrystalMedium
    orientation: CrystalOrientation
    frame: CrystalFrame
    thresholds: CrystalThresholds
    launch: CrystalLaunch
    spatial_absorber: SpatialAbsorber | None
    launch_state: LaunchState
    mask_warning: float | None
    launch_budget: float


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
        above it keeps the mask term clear of the axis. ``None`` when the axis lies
        within the margin of ``z``, where no cutoff fraction clears it.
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


def crystal_kind_name(space: PlaneWaveGrid | LineGrid | FreeGrid) -> str:
    """Return the name of the crystal kind a transverse grid makes.

    Parameters
    ----------
    space : solprop.grid.PlaneWaveGrid, LineGrid or FreeGrid
        The transverse grid.

    Returns
    -------
    str
        ``"plane-wave crystal"``, ``"line crystal"`` or ``"Cartesian crystal"``, as
        :func:`solprop.translate.routes.route_name` names the translated route.

    Examples
    --------
    >>> from solprop.driver.routes.crystal import crystal_kind_name
    >>> from solprop.grid import LineGrid, PlaneWaveGrid
    >>> crystal_kind_name(PlaneWaveGrid()), crystal_kind_name(LineGrid(3e-4, 16))
    ('plane-wave crystal', 'line crystal')
    """
    for kind, name in _KIND_NAMES.items():
        # LineGrid before FreeGrid, its base: the table's order.
        if isinstance(space, kind):
            return name
    msg = (
        "space must be a PlaneWaveGrid, LineGrid or FreeGrid, got "
        f"{type(space).__name__}"
    )
    raise DriverError(msg, parameter="space")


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
    over its ``n_band_samples`` equally spaced samples, as the run's tables take it
    (SEP 8 section 4.5). Each optic axis is taken at those samples alone; the
    degeneracy check also searches between them, so it can refuse an axis whose
    clearance here is positive.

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
    >>> from solprop.driver.routes.crystal import cone_report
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
    band, n_low, n_high = _principal_band(medium, grid, thresholds.n_band_samples)
    omega_low = float(band[0])
    cone = degeneracy_cone(
        medium,
        orientation,
        space,
        omega_low=omega_low,
        omega_high=float(band[-1]),
        thresholds=thresholds,
    )
    corner = math.hypot(np.max(np.abs(space.k_x)), np.max(np.abs(space.k_y)))
    margin = thresholds.angular_margin
    axes = _axis_angles(medium, orientation, band, cone + margin)
    nearest = min(axes, key=lambda axis: axis[3])
    clear = nearest[1] - margin
    cutoff = spacing = None
    if clear > 0.0:
        cutoff = n_high * math.cos(clear)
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
    )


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
    if report.cutoff_to_clear is None or report.spacing_to_clear is None:
        text += (
            "no cutoff fraction or spacing clears an axis that close to z; choose "
            "another orientation"
        )
    else:
        spacing_x, spacing_y = report.spacing_to_clear
        coarser = f"{spacing_x * 1e6:.3g} um in x" + (
            f" and {spacing_y * 1e6:.3g} um in y" if spacing_y > 0.0 else ""
        )
        text += (
            f"raise cutoff_fraction above {report.cutoff_to_clear:.4g} "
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


def _checked_level(mask_warning: object) -> float | None:
    """Return the mask-share warning level as a float, or ``None``; refuse the rest."""
    if mask_warning is None:
        return None
    if isinstance(mask_warning, numbers.Real) and not isinstance(mask_warning, bool):
        level = float(mask_warning)
        if math.isfinite(level) and level > 0.0:
            return level
    msg = f"mask_warning must be finite and positive, or None, got {mask_warning!r}"
    raise DriverError(msg, parameter="mask_warning")


def refuse_settings(settings: SimulationSettings) -> None:
    """Refuse settings the crystal route cannot run, each by name (SEP 8 section 5.5).

    Read on the settings as given, again on those the run finally uses, and on any
    assigned to a crystal simulation, since a copy resolves defaults afresh. The
    route's own row holds no tolerance, so a controller must be stated; settings
    resolved for another route carry that route's defaults and are refused whole
    rather than re-resolved.

    Parameters
    ----------
    settings : SimulationSettings
        The settings.

    Raises
    ------
    DriverError
        Naming the setting: settings resolved for another route, a missing or
        defaulted controller, the native backend, a multistep integrator, a
        boundary check that asks for a transverse edge (``transverse_budget``), or a
        setting the crystal route does not take away from its default.
    """
    route = settings._route
    if route not in {None, "crystal"}:
        msg = (
            f"settings resolved for the {route} route carry its defaults (its "
            "integrator, tolerance and collar scheme); a crystal run takes settings "
            "of its own: build a SimulationSettings for it"
        )
        raise DriverError(msg, parameter="settings")
    if settings.controller is None:
        raise DriverError(_NO_TOLERANCE, parameter="controller")
    if settings.controller_defaulted:
        msg = (
            f"settings.controller is a route's default tolerance (rtol="
            f"{settings.controller.rtol!r}), carried by a copy; {_NO_TOLERANCE}"
        )
        raise DriverError(msg, parameter="controller")
    if settings.backend == "native":
        msg = (
            "the crystal route runs on numpy_ref only in SEP 8 Phase 1 (backend='auto',"
            " the default, resolves to native): give SimulationSettings("
            "backend='numpy_ref')"
        )
        raise DriverError(msg, parameter="backend")
    if isinstance(settings.integrator, Multistep) and settings.integrator_named:
        # An integrator left unnamed resolves to the crystal row's Runge-Kutta.
        _refuse_multistep()
    if route is None and settings.auto_init and settings.dz_init is not None:
        # Adoption sets auto_init where dz_init was left None, and the crystal run
        # then starts at the default first step; asked for beside a dz_init, the
        # start-up rule would be dropped.
        msg = (
            "settings.auto_init = True asks for a start-up rule, which the crystal "
            "translation lacks: it starts at dz_init (the default first step when "
            "dz_init is None); leave auto_init False"
        )
        raise DriverError(msg, parameter="auto_init")
    check = settings.boundary_check
    if check is not None and check.transverse_budget is not None:
        msg = (
            f"boundary_check.transverse_budget = {check.transverse_budget!r} asks for "
            "a transverse edge, which a crystal run's monitor does not watch: it "
            "reads the columns as a free-space beam's and spaces its reads by the "
            "spectrum's diffraction reach, which the beam's walk-off does not enter "
            "(SEP 8 section 6.5); the monitor watches the time window's edges only: "
            "leave transverse_budget None"
        )
        raise DriverError(msg, parameter="boundary_check")
    for name, (default, reason) in _UNTAKEN.items():
        value = getattr(settings, name)
        if not _same_setting(value, default):
            msg = (
                f"settings.{name} = {value!r} is not taken by the crystal route "
                f"({reason}): leave it at {default!r}"
            )
            raise DriverError(msg, parameter=name)


def _refuse_multistep() -> None:
    """Refuse the multistep integrator, which numpy_ref does not run on a crystal."""
    msg = (
        "numpy_ref does not run the crystal route with a multistep integrator: give "
        "integrator=RungeKutta() or LowStorageRungeKutta()"
    )
    raise DriverError(msg, parameter="integrator")


def _refuse_inputs(
    grid: TimeGrid,
    space: object,
    medium: CrystalMedium,
    launch: object,
    spatial_absorber: object,
) -> None:
    """Refuse a grid, a medium, a launch or a boundary the crystal route cannot take."""
    if not isinstance(space, PlaneWaveGrid | FreeGrid):
        msg = (
            "space must be a PlaneWaveGrid, LineGrid or FreeGrid on the crystal route, "
            f"got {type(space).__name__}"
        )
        raise DriverError(msg, parameter="space")
    if not isinstance(grid, FieldGrid):
        msg = (
            f"the crystal route runs on a FieldGrid; an envelope grid "
            f"({type(grid).__name__}) waits for SEP 8 Phase 2"
        )
        raise DriverError(msg, parameter="grid")
    if medium.chi3 is not None:
        msg = (
            f"χ⁽³⁾ in a crystal waits for SEP 8 Phase 2: give a medium with chi3=None, "
            f"got chi3={medium.chi3!r}"
        )
        raise DriverError(msg, parameter="medium")
    if not isinstance(launch, CrystalLaunch):
        msg = f"launch must be a CrystalLaunch, got {type(launch).__name__}"
        raise DriverError(msg, parameter="launch")
    if isinstance(space, PlaneWaveGrid) and isinstance(
        spatial_absorber, SpatialAbsorber
    ):
        msg = (
            "a spatial_absorber sets a transverse boundary, and the plane wave has no "
            f"transverse axis: give none, got {spatial_absorber!r}"
        )
        raise DriverError(msg, parameter="spatial_absorber")


def _check_budget(launch_budget: object) -> None:
    """Refuse a launch budget that is not a finite share in ``[0, 1)``, by name."""
    if (
        isinstance(launch_budget, bool)
        or not isinstance(launch_budget, numbers.Real)
        or not 0.0 <= float(launch_budget) < 1.0
    ):
        msg = f"launch_budget must be finite and in [0, 1), got {launch_budget!r}"
        raise DriverError(msg, parameter="launch_budget")


def _default_frame(launch: CrystalLaunch, grid: TimeGrid) -> CrystalFrame:
    """Return the frame of a launch's one branch at the grid's reference wavelength."""
    label = launch.single_label
    if label is None:
        what = (
            f"a launch of {len(launch.members)} members"
            if len(launch.members) > 1
            else "a launch of laboratory fields"
        )
        msg = (
            f"{what} has no single branch to default the frame to (SEP 8 section "
            "5.2): give frame=CrystalFrame.branch(...) or CrystalFrame.direct(...)"
        )
        raise DriverError(msg, parameter="frame")
    return CrystalFrame.branch(label, wavelength=grid.reference_wavelength)


def _transverse_boundary(
    space: PlaneWaveGrid | LineGrid | FreeGrid, settings: SimulationSettings
) -> SpatialAbsorber | None:
    """Return the transverse boundary the translation resolves from the settings."""
    if isinstance(space, PlaneWaveGrid):
        return None
    return _transverse_specification(settings.spatial_absorber, space)


def resolved_settings(
    settings: SimulationSettings,
    grid: TimeGrid,
    space: PlaneWaveGrid | LineGrid | FreeGrid,
    *,
    absorber: Absorber | Literal[False] | None = None,
    absorber_scheme: AbsorberScheme | None = None,
    boundary_check: BoundaryCheck | None = DEFAULT_BOUNDARY_CHECK,
    spatial_absorber: SpatialAbsorber | Literal[False] | None = None,
) -> SimulationSettings:
    """Resolve settings for a crystal run, at construction or assigned later.

    In order: :func:`refuse_settings` on the settings as given; the statistics,
    ``default_spec("crystal")`` when they name none; the boundary keywords; the
    default collars and the route's row; the adoption over ``[0, grid.length]``,
    with ``auto_init`` cleared, since the crystal translation has no start-up rule
    and starts at ``dz_init`` (the default first step when it was ``None``); then
    :func:`refuse_settings` again, on what a keyword added (a boundary check asking
    for a transverse edge), and the plane wave's refusal of a spatial absorber.
    Settings already resolved are returned as they are, so settings assigned to a
    crystal simulation give the same simulation, record and run as the same
    settings passed to the constructor.

    Parameters
    ----------
    settings : SimulationSettings
        The settings as given.
    grid : solprop.grid.TimeGrid
        The field grid, which sizes the default collar and the run's length.
    space : solprop.grid.PlaneWaveGrid, LineGrid or FreeGrid
        The transverse grid.
    absorber, absorber_scheme, boundary_check, spatial_absorber : optional
        As :meth:`~solprop.driver.settings.SimulationSettings.with_boundaries`.

    Returns
    -------
    SimulationSettings
        The settings the run is translated with.

    Raises
    ------
    DriverError
        As :func:`refuse_settings`, or for a spatial absorber on the plane wave.
    """
    refuse_settings(settings)
    if settings.stats is None:
        settings = dataclasses.replace(settings, stats=default_spec("crystal"))
    settings = settings.with_boundaries(
        grid,
        absorber=absorber,
        absorber_scheme=absorber_scheme,
        boundary_check=boundary_check,
        spatial_absorber=spatial_absorber,
    )
    settings = _spatial_settings(_spatial_default(settings, grid), "crystal")
    settings = _adopted(settings, entrance=0.0, length=float(grid.length))
    if settings.auto_init:
        settings = dataclasses.replace(settings, auto_init=False)
    refuse_settings(settings)
    if isinstance(space, PlaneWaveGrid) and isinstance(
        settings.spatial_absorber, SpatialAbsorber
    ):
        msg = (
            "a spatial_absorber sets a transverse boundary, and the plane wave has no "
            f"transverse axis: give none, got {settings.spatial_absorber!r}"
        )
        raise DriverError(msg, parameter="spatial_absorber")
    return settings


def adopted_settings(
    spec: CrystalSpec, settings: SimulationSettings, grid: TimeGrid
) -> tuple[SimulationSettings, CrystalSpec]:
    """Resolve settings assigned to a crystal simulation, and its transverse boundary.

    Parameters
    ----------
    spec : CrystalSpec
        The simulation's crystal.
    settings : SimulationSettings
        The settings assigned.
    grid : solprop.grid.TimeGrid
        The simulation's field grid.

    Returns
    -------
    tuple of SimulationSettings and CrystalSpec
        The settings as :func:`resolved_settings` resolves them, and the crystal,
        itself unless the settings' spatial absorber resolves to another transverse
        boundary, which a copy then holds.

    Raises
    ------
    DriverError
        As :func:`resolved_settings`.
    """
    settings = resolved_settings(settings, grid, spec.space)
    boundary = _transverse_boundary(spec.space, settings)
    if _same_setting(spec.spatial_absorber, boundary):
        return settings, spec
    return settings, dataclasses.replace(spec, spatial_absorber=boundary)


def from_crystal_body(  # noqa: PLR0917 - called positionally, as the constructor is
    cls: type["Simulation"],
    grid: TimeGrid,
    space: PlaneWaveGrid | LineGrid | FreeGrid,
    medium: CrystalMedium,
    orientation: CrystalOrientation,
    launch: CrystalLaunch,
    *,
    thresholds: CrystalThresholds,
    settings: SimulationSettings,
    mask_warning: float | None,
    launch_budget: float,
    frame: CrystalFrame | None,
    absorber: Absorber | Literal[False] | None,
    absorber_scheme: AbsorberScheme | None,
    spatial_absorber: SpatialAbsorber | Literal[False] | None,
    boundary_check: BoundaryCheck | None,
) -> "Simulation":
    """Build a crystal simulation: the body of ``Simulation.from_crystal``.

    In order: the refusals, before any table is built; the frame, defaulted to the
    launch's branch at the grid's reference wavelength for a launch of one labelled
    member; the statistics, ``default_spec("crystal")`` when the settings name none;
    the boundary keywords, the default collars and the route's row; the launch's
    realisation, a refusal of an optic axis inside the degeneracy cone re-raised with
    :func:`cone_report`'s numbers; and the simulation.

    Parameters
    ----------
    cls : type
        :class:`~solprop.driver.simulation.Simulation`, or a subclass.
    grid : solprop.grid.TimeGrid
        The field grid.
    space : solprop.grid.PlaneWaveGrid, LineGrid or FreeGrid
        The transverse grid.
    medium : solprop.crystal.CrystalMedium
        The crystal, with no ``chi3``.
    orientation : solprop.crystal.CrystalOrientation
        The rotation from its principal frame to the laboratory.
    launch : solprop.crystal.CrystalLaunch
        The launch.
    thresholds : solprop.crystal.CrystalThresholds
        The thresholds of SEP 8 Appendix E, every one stated.
    settings : SimulationSettings
        The settings, with a stated controller.
    mask_warning : float or None
        The mask-share warning level, finite and positive, or ``None`` for none.
    launch_budget : float
        The launch's budget for content off the mask or outside the box, in
        ``[0, 1)``: recorded in the run's configuration, as it sets the launch.
    frame : solprop.crystal.CrystalFrame or None
        The moving frame, or ``None`` for the default above.
    absorber : solprop.boundaries.Absorber, False or None
        As :meth:`~solprop.driver.settings.SimulationSettings.with_boundaries`.
    absorber_scheme : {'nonlinear', 'split_step'} or None
        As :meth:`~solprop.driver.settings.SimulationSettings.with_boundaries`.
    spatial_absorber : solprop.boundaries.SpatialAbsorber, False or None
        As :meth:`~solprop.driver.settings.SimulationSettings.with_boundaries`.
    boundary_check : solprop.monitor.BoundaryCheck or None
        As :meth:`~solprop.driver.settings.SimulationSettings.with_boundaries`.

    Returns
    -------
    Simulation
        The crystal simulation, untranslated.

    Raises
    ------
    DriverError
        Before any table is built: the native backend (``"auto"`` resolves to it), a
        missing or defaulted controller, settings resolved for another route, a
        multistep integrator, a setting the route does not take (the polarisation
        taper among them), a boundary check asking for a transverse edge, ``chi3``, a
        plane-wave spatial absorber, an envelope, radial or planar grid, a missing
        frame, a bad `mask_warning` or `launch_budget`; then an optic axis inside the
        cone.
    TranslationError
        As :func:`~solprop.translate.crystal_launch.crystal_launch_state`.
    CrystalError
        As :func:`~solprop.translate.crystal.branch_tiles`, but for an optic axis
        inside the cone, which is re-raised as a DriverError with its remedies.
    """
    _refuse_inputs(grid, space, medium, launch, spatial_absorber)
    level = _checked_level(mask_warning)
    _check_budget(launch_budget)
    settings = resolved_settings(
        settings,
        grid,
        space,
        absorber=absorber,
        absorber_scheme=absorber_scheme,
        boundary_check=boundary_check,
        spatial_absorber=spatial_absorber,
    )
    if frame is None:
        frame = _default_frame(launch, grid)
    try:
        realised = crystal_launch_state(
            launch,
            grid,
            space,
            medium,
            orientation,
            frame=frame,
            thresholds=thresholds,
            launch_budget=launch_budget,
        )
    except CrystalError as error:
        refusal = _cone_refusal(
            error, medium, orientation, grid, space, thresholds=thresholds
        )
        if refusal is None:
            raise
        raise refusal from error
    realised.state.setflags(write=False)
    kind = crystal_kind_name(space)
    spec = CrystalSpec(
        space=space,
        medium=medium,
        orientation=orientation,
        frame=frame,
        thresholds=thresholds,
        launch=launch,
        spatial_absorber=_transverse_boundary(space, settings),
        launch_state=realised,
        mask_warning=level,
        launch_budget=float(launch_budget),
    )
    simulation = cls(
        grid,
        (),
        (),
        launch,
        settings=settings,
        configuration={
            "energy_unit": _ENERGY_UNITS[kind],
            "launch_budget": float(launch_budget),
        },
        crystal=spec,
    )
    logger.info(
        "built a %s run of %d column(s); its construction report is "
        "Simulation.crystal_report()",
        kind,
        space.n_columns,
    )
    return simulation


def crystal_translation(
    spec: CrystalSpec,
    grid: FieldGrid,
    field0: np.ndarray,
    settings: SimulationSettings,
) -> Translation:
    """Translate a crystal simulation: its settings mapped onto ``assemble_crystal``.

    Each setting the crystal translation takes is mapped as
    :meth:`~solprop.driver.simulation.Simulation.translate` maps it for
    :func:`~solprop.translate.assembly.assemble`: a ``RungeKutta()`` integrator as its
    tableau, any other as the integrator beside DOPRI5; the collar scheme resolved;
    the steps as adopted. The settings it does not take were refused when the
    simulation was built.

    Parameters
    ----------
    spec : CrystalSpec
        The crystal, its grids, frame, thresholds and resolved transverse boundary.
    grid : solprop.grid.FieldGrid
        The field grid.
    field0 : numpy.ndarray
        The launch's branch amplitudes, complex128, ``(n_columns, 2, n_omega)``,
        equal-flux V/m, kernel convention.
    settings : SimulationSettings
        The simulation's settings, adopted for the run.

    Returns
    -------
    solprop.translate.problem.Translation
        The problem and the request of a fresh run of it.
    """
    integrator = settings.integrator
    runge_kutta = isinstance(integrator, RungeKutta)
    return assemble_crystal(
        grid,
        spec.space,
        spec.medium,
        spec.orientation,
        field0,
        frame=spec.frame,
        thresholds=spec.thresholds,
        # The constructor refuses a missing controller and adopts the steps.
        controller=cast("PIController", settings.controller),
        save_planes=np.asarray(settings.save_planes),
        dz_max=cast("float", settings.dz_max),
        dz_init=cast("float", settings.dz_init),
        dz_min=settings.dz_min,
        schedule=settings.schedule,
        integrator=None if runge_kutta else cast("Multistep", integrator),
        tableau=integrator.tableau if isinstance(integrator, RungeKutta) else DOPRI5,
        propagator_mode=settings.propagator_mode,
        absorber=settings.absorber,
        absorber_scheme=_scheme(settings),
        spatial_absorber=spec.spatial_absorber,
        stats_spec=settings.stats,
    )


def record(
    spec: CrystalSpec, problem: PropagationProblem, grid: TimeGrid
) -> dict[str, object]:
    """Return a crystal run's record, with the warning level its run uses.

    Parameters
    ----------
    spec : CrystalSpec
        The simulation's crystal.
    problem : solprop.translate.problem.PropagationProblem
        Its translated problem.
    grid : solprop.grid.TimeGrid
        Its field grid: the longitudinal-feedback estimate is taken at its
        reference frequency.

    Returns
    -------
    dict
        :func:`~solprop.driver.crystal_record.crystal_record`'s record.
    """
    tables = crystal_tables_of(problem.route)
    assert tables is not None  # a crystal simulation translates to the crystal route
    return crystal_record(
        problem,
        tables,
        medium=spec.medium,
        orientation=spec.orientation,
        space=spec.space,
        feedback_omega=2.0 * math.pi * C / grid.reference_wavelength,
        mask_warning=spec.mask_warning,
    )


def run_options(spec: CrystalSpec | None) -> dict[str, float | None]:
    """Return what a crystal run passes to ``run_problem`` beside other routes'.

    Parameters
    ----------
    spec : CrystalSpec or None
        The simulation's crystal, or ``None`` for another route.

    Returns
    -------
    dict
        ``{"mask_warning": level}`` for a crystal, the level :func:`record` keeps;
        empty otherwise.
    """
    return {} if spec is None else {"mask_warning": spec.mask_warning}


def monitor_columns(problem: PropagationProblem) -> np.ndarray:
    """Return the column weights a crystal run's boundary monitor reads with.

    Parameters
    ----------
    problem : solprop.translate.problem.PropagationProblem
        The translated crystal problem.

    Returns
    -------
    numpy.ndarray
        The column weights, float64, ``(n_columns,)``: 1, m or m^2.
    """
    tables = crystal_tables_of(problem.route)
    assert tables is not None  # a crystal simulation translates to the crystal route
    return np.asarray(tables.column_weight, dtype=np.float64)


def resumed_ledgers(
    spec: CrystalSpec, recorded: Mapping[str, object] | None, execution: object
) -> dict[str, object]:
    """Check a crystal run resumed from a file; return the account it continues.

    The mask-share warning level is not keyed, but the file keeps the record of the
    run that opened it, level included, and an appended run writes no other: a level
    other than the recorded one would be applied by a run whose file says it was not.
    The absorbed-energy account leaves a run in its outcome's execution record (the
    backend's ``absorbed_energy`` entry, as the call ledgers do) and is handed back
    for the resumed run's session to continue.

    Parameters
    ----------
    spec : CrystalSpec
        The resuming simulation's crystal.
    recorded : collections.abc.Mapping or None
        The file's crystal record.
    execution : object
        The execution record of the file's last outcome, or ``None`` for none.

    Returns
    -------
    dict
        ``{"absorbed_energy": record}`` where the file's run kept the account;
        empty otherwise, and a resumed run that keeps one then refuses to load.

    Raises
    ------
    DriverError
        If the level is not the one the file records, naming both.
    """
    level = None if recorded is None else recorded.get("mask_warning")
    if level != spec.mask_warning:
        msg = (
            f"mask_warning = {spec.mask_warning!r} is not the mask-share warning level "
            f"the resumed file records, {level!r}: an appended run keeps the file's "
            "record, so the level would differ from the one it states; resume with "
            f"mask_warning={level!r}"
        )
        raise DriverError(msg, parameter="mask_warning")
    account = (
        execution.get("absorbed_energy") if isinstance(execution, Mapping) else None
    )
    return {} if account is None else {"absorbed_energy": account}


def describe(simulation: "Simulation") -> tuple[str, list[tuple[str, object]]]:
    """Return the title and rows a crystal simulation prints.

    Parameters
    ----------
    simulation : Simulation
        A crystal simulation.

    Returns
    -------
    tuple
        The title, its kind, and ``(key, value)`` rows: the grids, the crystal, its
        orientation, frame and thresholds as stated, the launch and the settings.
    """
    spec = simulation.crystal
    assert spec is not None  # the caller dispatches on it
    medium = spec.medium
    kind = crystal_kind_name(spec.space)
    rows: list[tuple[str, object]] = [
        ("grid", repr(simulation.grid)),
        ("space", repr(spec.space)),
        (
            "medium",
            medium_text(
                medium.optic_class,
                [(model.name, model.source) for model in medium.permittivity],
                medium.source,
                np.asarray(medium.d_lab(spec.orientation)),
            ),
        ),
        ("orientation", orientation_text(np.asarray(spec.orientation.rotation))),
        ("frame", repr(spec.frame)),
        ("thresholds", thresholds_text(_threshold_values(spec.thresholds))),
        ("launch", launch_text(spec.launch, _ENERGY_UNITS[kind], spec.launch_budget)),
        ("mask warning", repr(spec.mask_warning)),
        ("noise", "none (SEP 8 refuses noise in a crystal)"),
        ("settings", str(simulation.settings)),
    ]
    return f"Simulation: {kind}", rows


def summary_rows(
    problem: PropagationProblem,
    record: Mapping[str, object],
    configuration: Mapping[str, object],
) -> list[tuple[str, str]]:
    """Return the rows a crystal run's summary shows in place of a modal run's.

    Parameters
    ----------
    problem : solprop.translate.problem.PropagationProblem
        The translated crystal problem.
    record : collections.abc.Mapping
        The run's crystal record
        (:func:`~solprop.driver.crystal_record.crystal_record`).
    configuration : collections.abc.Mapping
        The run's configuration, which holds the launch, its energy unit and its
        budget.

    Returns
    -------
    list
        ``(key, value)`` rows: the representation, the medium, the orientation, the
        launch and the thresholds.
    """
    medium = cast("Mapping[str, object]", record["medium"])
    names = cast("list[str]", medium["model_names"])
    sources = cast("list[str]", medium["model_sources"])
    launch = configuration.get("initial")
    return [
        ("representation", representation(problem)),
        (
            "medium",
            medium_text(
                str(medium["optic_class"]),
                list(zip(names, sources, strict=True)),
                str(medium["source"]),
                np.asarray(medium["d_lab"]),
            ),
        ),
        ("orientation", orientation_text(np.asarray(record["rotation"]))),
        (
            "launch",
            launch_text(
                launch,
                str(configuration.get("energy_unit")),
                cast("float", configuration.get("launch_budget")),
            )
            if isinstance(launch, CrystalLaunch)
            else repr(launch),
        ),
        (
            "thresholds",
            thresholds_text(cast("Mapping[str, float]", record["thresholds"])),
        ),
    ]


RESPONSES: Final = "χ⁽²⁾ of the crystal's d tensor; no χ⁽³⁾, no Raman"
"""What a crystal run's summary says of its responses."""


def representation(problem: PropagationProblem) -> str:
    """Return a crystal run's representation: its kind, columns and branches.

    Its state holds two forward branch amplitudes per column, not ``x`` and ``y``
    polarisations, so it carries no polarisation suffix.

    Parameters
    ----------
    problem : solprop.translate.problem.PropagationProblem
        The translated crystal problem.

    Returns
    -------
    str
        For example ``"line crystal, 16 columns, two forward branches (slow
        first)"``.
    """
    n_columns = problem.shape[0]
    return (
        f"{route_name(problem.route)}, {n_columns} column"
        f"{'s' if n_columns != 1 else ''}, two forward branches (slow first)"
    )


def medium_text(
    optic_class: str,
    models: list[tuple[str, str]],
    source: str,
    d_lab: np.ndarray,
) -> str:
    """Return a crystal's description: its class, index models and tensor.

    Parameters
    ----------
    optic_class : str
        ``"uniaxial"``, ``"biaxial"`` or ``"isotropic"``.
    models : list of tuple of str
        Each principal axis's index model, its name and source, axes 1, 2, 3.
    source : str
        Where the χ⁽²⁾ tensor comes from.
    d_lab : numpy.ndarray
        The laboratory tensor, m/V, in any layout.

    Returns
    -------
    str
        For example ``"uniaxial crystal; principal indices constant (constant/1.66),
        ...; d tensor: a test tensor, largest |d_lab| 1 pm/V"``.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.driver.routes.crystal import medium_text
    >>> text = medium_text("uniaxial", [("o", "a"), ("o", "a"), ("e", "b")], "model",
    ...                    np.full((3, 6), 2e-12))
    >>> text.split("; ")[1:]
    ['principal indices o (a), o (a), e (b)', 'd tensor: model, largest |d_lab| 2 pm/V']
    """
    indices = ", ".join(f"{name} ({where})" for name, where in models)
    largest = float(np.max(np.abs(d_lab))) * 1e12
    return (
        f"{optic_class} crystal; principal indices {indices}; d tensor: {source}, "
        f"largest |d_lab| {largest:.4g} pm/V"
    )


def orientation_text(rotation: np.ndarray) -> str:
    r"""Return an orientation as the wave-normal angles that build it.

    The inverse of :meth:`~solprop.crystal.CrystalOrientation.from_wave_normal`:
    the rotation's rows are the laboratory axes in the principal frame, so ``z_l``
    gives :math:`\theta=\arccos z_3` and :math:`\phi=\operatorname{atan2}(z_2, z_1)`,
    and ``x_l`` against the ``x`` and ``y`` axes of :math:`\psi=0` gives
    :math:`\psi`.

    Parameters
    ----------
    rotation : numpy.ndarray
        The rotation from the principal frame to the laboratory, ``(3, 3)``.

    Returns
    -------
    str
        The three angles in rad.

    Examples
    --------
    >>> from solprop.crystal import CrystalOrientation
    >>> from solprop.driver.routes.crystal import orientation_text
    >>> orientation_text(CrystalOrientation.from_wave_normal(0.4, 0.0).rotation)
    'wave normal theta 0.4 rad, phi 0 rad, psi 0 rad (lab z from principal axis 3)'
    """
    x_lab, z_lab = rotation[0], rotation[2]
    theta = math.acos(min(1.0, max(-1.0, float(z_lab[2]))))
    phi = math.atan2(float(z_lab[1]), float(z_lab[0]))
    unturned_x = np.array(
        [
            math.cos(theta) * math.cos(phi),
            math.cos(theta) * math.sin(phi),
            -math.sin(theta),
        ]
    )
    unturned_y = np.array([-math.sin(phi), math.cos(phi), 0.0])
    psi = math.atan2(float(x_lab @ unturned_y), float(x_lab @ unturned_x))
    # Adding 0.0 turns a negative zero into the zero it stands for.
    angles = ", ".join(
        f"{name} {value + 0.0:.6g} rad"
        for name, value in (("theta", theta), ("phi", phi), ("psi", psi))
    )
    return f"wave normal {angles} (lab z from principal axis 3)"


_THRESHOLD_UNITS: Final = {
    "separation_margin": " omega/c",
    "angular_margin": " rad",
}
"""The unit of each threshold that has one; the others are dimensionless."""


def _threshold_values(thresholds: CrystalThresholds) -> dict[str, float]:
    """Return every threshold by name, as stated."""
    return {
        entry.name: getattr(thresholds, entry.name)
        for entry in dataclasses.fields(thresholds)
    }


def thresholds_text(values: Mapping[str, float]) -> str:
    """Return the thresholds as stated, with their units.

    Parameters
    ----------
    values : collections.abc.Mapping
        Each threshold by name.

    Returns
    -------
    str
        ``name value unit`` for each, in order.

    Examples
    --------
    >>> from solprop.driver.routes.crystal import thresholds_text
    >>> thresholds_text({"angular_margin": 0.05, "sign_bound": 0.5})
    'angular_margin 0.05 rad, sign_bound 0.5'
    """
    return ", ".join(
        f"{name} {value!r}{_THRESHOLD_UNITS.get(name, '')}"
        for name, value in values.items()
    )


def launch_text(launch: CrystalLaunch, energy_unit: str, budget: float) -> str:
    """Return a launch's members, the unit its energies are read in, and its budget.

    Parameters
    ----------
    launch : solprop.crystal.CrystalLaunch
        The launch.
    energy_unit : str
        The unit a member's requested energy is read in on the run's grid.
    budget : float
        The launch budget, a share of a member's field norm.

    Returns
    -------
    str
        One part per member, then the unit and the budget.
    """
    members = "; ".join(
        f"{member.label} branch: {member.beam!r}"
        if member.label is not None
        else f"laboratory fields {member.jones!r}: {member.beam!r}"
        for member in launch.members
    )
    return (
        f"{members}; energies read in {energy_unit}; launch budget {budget!r} of a "
        "member's field norm"
    )


def refuse_session_method(method: str) -> None:
    """Refuse a session method a crystal simulation does not offer in SEP 8 Phase 1.

    Parameters
    ----------
    method : str
        The method's name.

    Raises
    ------
    DriverError
        Always, naming the method.
    """
    # Simulation.runner is among these: driver/runner.py's run_problem call passes no
    # mask_warning (run_options), so a crystal run through it would warn at no level;
    # lifting this refusal for runner() must pass run_options(spec) there as well.
    msg = (
        f"Simulation.{method} is not offered on the crystal route in SEP 8 Phase 1: "
        "build a new simulation with Simulation.from_crystal"
    )
    raise DriverError(msg)


def check_crystal(
    crystal: CrystalSpec | None,
    initial: object,
    transverse: object,
    **given: bool,
) -> CrystalSpec | None:
    """Refuse a simulation that mixes the crystal route's inputs with others'.

    A crystal simulation takes its physics from its spec and its input from the
    spec's launch; a :class:`~solprop.crystal.CrystalLaunch` and a
    :class:`~solprop.grid.PlaneWaveGrid` run only there.

    Parameters
    ----------
    crystal : CrystalSpec or None
        The simulation's crystal, or ``None``.
    initial : object
        The simulation's input.
    transverse : object
        The simulation's ``spatial_grid`` argument.
    **given : bool
        Each other constructor argument by name, with whether it was set.

    Returns
    -------
    CrystalSpec or None
        `crystal`.

    Raises
    ------
    DriverError
        If a PlaneWaveGrid is given as the spatial grid or a CrystalLaunch without
        a crystal, or a crystal with any other argument set or an input other than
        its launch, naming them.
    """
    _refuse_plane_wave(transverse, "spatial_grid")
    if crystal is None:
        if isinstance(initial, CrystalLaunch):
            msg = (
                "a CrystalLaunch is launched into a crystal: build the run with "
                "Simulation.from_crystal"
            )
            raise DriverError(msg, parameter="initial")
        return None
    named = sorted(name for name, value in given.items() if value)
    if named:
        msg = (
            "a crystal simulation takes its physics from its CrystalSpec "
            f"(Simulation.from_crystal): give no {', '.join(named)}"
        )
        raise DriverError(msg)
    if initial is not crystal.launch:
        msg = (
            "a crystal simulation's input is its spec's launch, got "
            f"{type(initial).__name__}"
        )
        raise DriverError(msg, parameter="initial")
    return crystal
