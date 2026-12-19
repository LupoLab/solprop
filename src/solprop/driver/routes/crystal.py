# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The crystal route's constructor body and translation (SEP 8 section 5).

:meth:`solprop.driver.simulation.Simulation.from_crystal` builds a χ⁽²⁾ crystal run
here: :func:`from_crystal` refuses by name what the crystal route does not take,
resolves the frame, the statistics and the boundaries, realises the launch
(:func:`~solprop.translate.crystal_launch.crystal_launch_state`) and builds the
simulation around a :class:`CrystalSpec`; :func:`crystal_translation` maps the
settings onto :func:`~solprop.translate.crystal_assembly.assemble_crystal`.
:func:`cone_report` states the degeneracy cone a grid admits against the crystal's
optic axes, with the cutoff fraction and the spacing that would clear the nearest one
(SEP 8 section 4.5): a launch refused for an optic axis inside the cone is re-raised
with those numbers, and :func:`cutoff_fraction_for_angle` turns a chosen wave-normal
angle into the cutoff fraction that sets the cone to it, over the same band samples
and active bins.
:func:`crystal_report` (``Simulation.crystal_report``) gives what
construction found: the estimate of the omitted 2 omega self-phase (the longitudinal
feedback and the backward-harmonic cascade) and its limit, the Kerr index the model
applies to each branch when the medium has a Kerr term, the cone, the band, the
launch and, on request, the phase-matching angles (SEP 8 sections 4.6, 5.4
and 5.6). Layer D of ``docs/dev/architecture.md`` section 3.
"""

import dataclasses
import functools
import logging
import math
import numbers
from collections.abc import Mapping
from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    Any,
    Final,
    Literal,
    NamedTuple,
    NoReturn,
    TypeIs,
    cast,
)

import numpy as np

from solprop import fourier
from solprop._display import Displayed, engineering, line
from solprop.backends.node_chunk import crystal_planned_chunk
from solprop.backends.registry import device_build as _device_build
from solprop.boundaries import (
    MIN_COLLAR_SAMPLES,
    Absorber,
    SpatialAbsorber,
    collar_rate,
)
from solprop.boundaries import absorber as default_absorber
from solprop.constants import C
from solprop.crystal import (
    ConstructionMemory,
    CrystalFrame,
    CrystalMedium,
    CrystalOrientation,
    CrystalThresholds,
    PhaseMatch,
    construction_memory,
    crystal_phase_matching,
    forward_branches,
    kerr_index,
    longitudinal_feedback_index,
    optic_axes,
)
from solprop.crystal.launch import CrystalLaunch
from solprop.driver.crystal_record import (
    _remember_crystal_record,  # pyright: ignore[reportPrivateUsage] - the driver's own derivation
    crystal_record,
)
from solprop.driver.routes.spatial import (
    _refuse_plane_wave,
    _transverse_boundary_text,
    _transverse_specification,
)
from solprop.driver.run import field_retention
from solprop.driver.settings import (
    SimulationSettings,
    _adopted,
    _same_setting,
    _scheme,
    _spatial_default,
    _spatial_settings,
)
from solprop.exceptions import CrystalError, DriverError, ExecutorError, GridError
from solprop.grid import (
    EnvelopeGrid,
    FieldGrid,
    FreeGrid,
    LineGrid,
    PlaneWaveGrid,
    TimeGrid,
)
from solprop.monitor import DEFAULT_BOUNDARY_CHECK, BoundaryCheck
from solprop.output.memory import MemoryOutput
from solprop.output.store import FieldRetention, Output
from solprop.stats import StatsSpec, default_spec
from solprop.stats.catalogue import CRYSTAL_ENVELOPE_REFUSED, crystal_refusal
from solprop.stepper.controller import PIController
from solprop.stepper.low_storage import LowStorageRungeKutta
from solprop.stepper.multistep import Multistep
from solprop.stepper.runge_kutta import RungeKutta
from solprop.stepper.tableau import DOPRI5
from solprop.translate.crystal import BranchTables, degeneracy_cone
from solprop.translate.crystal_assembly import assemble_crystal, kerr_support_refusal
from solprop.translate.crystal_envelope import (
    KERR_HARMONIC_GROUPS,
    QUALIFIED_COLLAR_FRACTION,
    carrier_lattice,
    collar_qualifies,
    envelope_support_refusal,
    moved_grid,
)
from solprop.translate.crystal_launch import (
    LaunchState,
    crystal_launch_state,
    launch_budget_refusal,
)
from solprop.translate.crystal_tables import CrystalTables
from solprop.translate.masks import AbsorberScheme, build_masks, temporal_rates
from solprop.translate.problem import PropagationProblem, Translation
from solprop.translate.routes import crystal_tables_of, route_name

if TYPE_CHECKING:
    from solprop.driver.simulation import Simulation
    from solprop.translate.run_request import RunRequest

__all__ = [
    "RESPONSES",
    "ConeReport",
    "CrystalReport",
    "CrystalSpec",
    "adopted_settings",
    "check_crystal",
    "cone_report",
    "crystal_kind_name",
    "crystal_report",
    "crystal_translation",
    "cutoff_fraction_for_angle",
    "describe",
    "from_crystal",
    "launch_identity",
    "launch_text",
    "medium_text",
    "monitor_columns",
    "native_refusal",
    "orientation_text",
    "realised",
    "record",
    "refuse_session_method",
    "refuse_settings",
    "representation",
    "resolved_backend",
    "resolved_settings",
    "responses_text",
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
    "nonlinear_aperture": (
        None,
        "the crystal prefactor is the route's own and has no transverse aperture",
    ),
    "index_planes": (None, "a crystal medium has no transverse index profile"),
}
"""The settings the crystal translation does not take: their defaults, and why.

Each must be left at its default, or :func:`from_crystal` refuses it by name
rather than dropping it."""

_NATIVE_MARCHES = "integrator=RungeKutta() or LowStorageRungeKutta()"
"""The marches the native backend runs on the crystal route, as its refusals say."""
_NATIVE_CONTROLLERS = "a controller with or without weights"
"""The controllers the native backend runs on the crystal route, as its refusals say."""

_NO_TOLERANCE = (
    "the crystal route has no qualified tolerance yet (SEP 8 Q9): give "
    "SimulationSettings(controller=PIController(rtol=..., atol=...)); under a fixed "
    "schedule it is recorded and does not step"
)


class _TableHandover:
    """The launch's branch tables, kept for the run's first translation to take.

    The launch is realised on the tables the assembly needs, about 65 B per sample
    and the costliest part of construction, so they are built once per simulation:
    :meth:`take` returns them, with the six objects they were built from (medium,
    orientation, grid, space, frame, thresholds, which the assembly checks by
    identity), once, and ``None`` afterwards. Taken, they are held by nothing here.
    A pickled or deep-copied holder is empty, so a copy builds its own: the tables
    are a cache of the run's description, not part of it.
    """

    def __init__(
        self,
        tables: BranchTables | None = None,
        inputs: tuple[object, ...] = (),
    ) -> None:
        self._tables = tables
        self._inputs = inputs

    def take(
        self, inputs: tuple[object, ...] | None = None
    ) -> tuple[BranchTables, tuple[object, ...]] | None:
        """Return the tables and their inputs, once; then ``None``.

        - ``inputs``: the six objects of the translation that asks, in the same
          order; when given and not the very objects the tables were built from (a
          specification copied with another medium, say), ``None`` is returned and
          the tables stay for the translation they belong to.
        """
        if inputs is not None and (
            len(inputs) != len(self._inputs)
            or any(
                given is not built
                for given, built in zip(inputs, self._inputs, strict=False)
            )
        ):
            return None
        tables, recorded = self._tables, self._inputs
        self._tables, self._inputs = None, ()
        return None if tables is None else (tables, recorded)

    def give_back(self, taken: tuple[BranchTables, tuple[object, ...]] | None) -> None:
        """Keep what :meth:`take` returned again, for a translation that failed."""
        if taken is not None:
            self._tables, self._inputs = taken

    def __getstate__(self) -> dict[str, object]:
        """Drop the tables from a pickled or copied holder."""
        return {"_tables": None, "_inputs": ()}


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
        with the removed share and the projection's condition number. A simulation
        realises it again from the fields above, and replaces it, when they are not
        the ones it was realised from (`realised_from`): a launch state given by hand
        or copied beside another medium is not run.
    mask_warning : float or None
        The mask-share warning level the run and its record use, finite and
        positive, or ``None`` for no warning.
    launch_budget : float
        The budget in force for a launch member's in-band field norm zeroed off
        the mask or outside the product box: the larger of the stated
        `launch_budget` (0.0 by default) and the grid's rounding share
        (:func:`~solprop.pulses.rounding_share`).
    handover : object
        Internal: the branch tables the launch was realised on, kept for the first
        translation, which takes them rather than build them again; empty from
        then on, and in a pickled copy, whose translation builds its own. Until
        then an untranslated simulation holds them, about 65 B per sample beside
        its launch state; only its translation (which the construction report
        makes) releases them. A copy made with :func:`dataclasses.replace` shares
        it; one that replaced any of their six inputs realises its launch again
        (`realised_from`), on tables of its own. Empty by default.
    memory_limit : int or None
        The machine's memory limit construction checked the run against, bytes;
        ``None`` (the default) when it was unknown and construction skipped the
        check.
    memory_unknown : str
        Why the limit was unknown (the memory query's failure, or the non-positive
        value it returned); empty when it was known. By default, that the
        specification was not built by construction's memory check.
    requested_grid : solprop.grid.EnvelopeGrid or None
        On an envelope grid, the grid as given, before construction moved its carrier
        onto the frequency lattice (SEP 8 section 5.5): the simulation's grid is the
        moved one, and the shift of the carrier is ``grid.omega0 -
        requested_grid.omega0``, at most half a bin, and zero for a grid already on
        the lattice, which is kept as given. A carrier exactly half-way between two
        bins goes to the even one (NumPy's ``rint``). The default frame was resolved
        at its reference wavelength. ``None`` (the default) on a field grid.
    realised_from : tuple
        Internal: `launch_state` and what it was realised from: the launch, the run's
        grid, the space, medium, orientation, frame and thresholds, the budget as
        stated and the budget in force. A simulation built on a specification whose
        fields are not those (a copy made with :func:`dataclasses.replace` that
        changed any of them, or one built by hand) realises its launch again from
        its own fields (:func:`realised`). Empty by default.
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
    handover: _TableHandover = dataclasses.field(
        default_factory=_TableHandover, repr=False
    )
    memory_limit: int | None = None
    memory_unknown: str = "the specification was not built by Simulation.from_crystal"
    requested_grid: EnvelopeGrid | None = None
    realised_from: tuple[object, ...] = dataclasses.field(default=(), repr=False)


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
    >>> from solprop.driver.routes.crystal import cutoff_fraction_for_angle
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


_PHASE_MATCHING_KEYS: Final = (
    "omega_pair",
    "branches",
    "interval",
    "tangential_fraction",
    "n_scan",
)
"""The keywords of the phase-matching helper a report needs.

Those of :func:`~solprop.crystal.phase_matching.crystal_phase_matching`.
"""

_FEEDBACK_LIMIT: Final = (
    "The index is the 2 omega self-phase the forward model omits, at normal incidence "
    "(q = 0), for one branch carrying the whole pump at the reference wavelength, "
    "with the harmonic driven but not converted (SEP 8 section 4.6).\n"
    "It is the sum of two parts: the driven E_z(2 omega) = -P_z(2 omega) / (eps0 "
    "eps_zz(2 omega)) mixing back (longitudinal), and the driven backward harmonic "
    "waves mixing back (cascade).\n"
    "It is an estimate, not an error bar.\n"
    "A negative value lowers the branch's index (self-defocusing).\n"
    "Not included: the cross terms between the branches, the feedback on the "
    "harmonic, q other than zero, and "
)
"""What every feedback note states, one short sentence a line, so that the printed
report keeps each whole: the limit of the estimate."""

_RECTIFIED_CONDITIONS: Final = (
    "The rectified part assumes an open circuit (D_z = 0) at zero frequency, as in "
    "an isolated slab.\n"
    "It mixes through the optical tensor, which holds the electronic response alone: "
    "any ionic part of the quasi-static (electro-optic) response is left out.\n"
)
"""The conditions of the rectified part, one sentence a line."""

_FEEDBACK_MANUAL: Final = (
    "\nThe manual's crystal page compares the estimate with the Maxwell slab "
    "reference (SEP 8 section 7, V-N9)."
)


@dataclass(frozen=True)
class CrystalReport(Displayed):
    """What a crystal run's construction reports before it runs (SEP 8 5.4, 5.6).

    Every reading stands beside the threshold the caller stated for it; no level is
    filled in. Angles are in rad. The cone's and the optic axes' are from the
    laboratory ``z`` axis; a phase match's ``theta`` is from principal axis 3 at the
    helper's ``phi``, whatever the run's orientation.

    Attributes
    ----------
    feedback_index : tuple of float or None
        The estimate of the ``2 omega`` self-phase the forward model omits, as the
        nonlinear index of each forward branch, slow first, m^2/W
        (:func:`~solprop.crystal.feedback.longitudinal_feedback_index`'s total at the
        grid's reference wavelength): the longitudinal feedback plus the
        backward-harmonic cascade, at normal incidence. An estimate, not an error
        bar; it excludes the rectified field, the cross terms between the branches,
        the feedback on the harmonic and ``q`` other than zero. ``None`` where the
        estimate cannot be formed, `feedback_note` saying why.
    feedback_parts : tuple of tuple of float or None
        The two parts of `feedback_index`, ``(longitudinal, cascade)``, each
        ``(slow, fast)`` in m^2/W; ``None`` with it.
    feedback_wavelength : float
        The pump wavelength of the estimate, m: the grid's reference wavelength.
    feedback_note : str
        The limit in which the estimate holds and what it leaves out, always
        present; with the rectified part's factor ``2 eps_zz(2 omega) /
        eps_zz(0)`` evaluated when the static permittivity was stated, and saying
        that it was not evaluated otherwise.
    rectified_factor : float or None
        ``2 eps_zz(2 omega) / eps_zz(0)``, the rectified field's index over the
        longitudinal part of `feedback_parts` (same sign), from the stated static
        permittivity; ``None`` when none was stated or the estimate has none.
    cone : ConeReport
        The degeneracy cone, its terms, each optic axis's least angle from ``z``
        over the band samples and its clearance, each branch's reach under the
        mask, and the cutoff fraction and spacing that would clear the nearest axis
        (:func:`cone_report`).
    least_birefringence : float
        The least ``|n_a - n_b|`` over the pairs of principal indices and the band
        samples, dimensionless, beside ``birefringence_tolerance``. A uniaxial
        crystal's pair of ordinary axes is left out, as the degeneracy check leaves
        it out; the check also searches between the samples, which this does not.
    admitted_share : float
        The share of the samples of every column in the active band that lie on the
        sample mask, in ``[0, 1]``. Samples outside the active band are not counted.
    launch_removed_share : float
        The largest share of a launch member's weighted squared field norm in the
        active band zeroed off the mask or outside the product box; each member was
        then rescaled to its requested energy. Spectrum outside the active band is
        cut and not counted, as on the free-space route.
    launch_condition : float
        The largest 2 x 2 condition number of the ``F_xy`` solves that project a
        laboratory-field member onto the branches; 1.0 when every member is
        labelled, since a labelled member is placed on its branch without a solve.
    phase_matching : tuple of solprop.crystal.PhaseMatch or None
        The zeros :func:`~solprop.crystal.phase_matching.crystal_phase_matching`
        finds over the run's length, when asked for; ``None`` otherwise.
    phase_matching_phi : float or None
        The azimuth the helper scanned at, rad from principal axis 1: the ``phi``
        given, 0.0 when none was; ``None`` when no phase matching was asked for.
    kind : str
        The run's kind: ``'plane-wave crystal'``, ``'line crystal'`` or
        ``'Cartesian crystal'``.
    thresholds : solprop.crystal.CrystalThresholds
        The thresholds as the caller stated them.
    launch_budget : float
        The launch budget in force: the larger of the stated one (0.0 by default)
        and the grid's rounding share.
    memory : int
        The lower bound on what the run holds at one time, bytes
        (:func:`~solprop.crystal.memory.construction_memory`'s ``bound``), for the
        simulation's present settings: the translated rows, the backend's march with
        its pass's node rows at the chunk it will take, and the run record's axial
        wavenumbers. Construction checked it against `memory_limit`, and so does
        every assignment of settings after it. The fields the output keeps are not
        in it: the start of the run counts them, by the output it is given
        (`memory_kept_fields`).
    memory_limit : int or None
        The machine's memory limit construction read and checked against, bytes
        (:func:`~solprop.driver.executors.pool.memory_limit`), not read again for
        the report; ``None`` when it was unknown and construction skipped the check.
    memory_unknown : str
        Why the limit was unknown: the operating system refused the query, an
        environment variable it reads was malformed, or it returned 0 B or less.
        Empty when the limit was known.
    memory_device_march : str or None
        On a device build running native, the march the device holds, named as the
        backend's device check names it (for example ``"low-storage march with no
        propagator table"``): `memory` is then the host's part alone, and the
        device's check counts the march, its column mask and its node rows at the
        chunk it chooses. A CUDA
        build runs that march; any other device build (HIP) refuses the run by
        name when it starts. ``None`` on the host.
    saved_planes : int
        The planes the run saves, the entrance included.
    kept_planes : int or None
        Those of them that keep their field, by the settings' ``fields`` and
        ``field_planes`` resolved as the run resolves them; ``None`` where the run
        refuses them (`output_refusal`).
    output_refusal : str
        Why the run refuses the settings' field retention when it starts (a field
        plane outside the run, for example), which construction does not check;
        empty when it accepts it.
    memory_samples : int
        The samples, transverse columns times frequency bins: the unit of the
        per-sample figures.
    memory_plane : int
        One saved plane's field as an output holds it, bytes: 32 B per sample. A
        file or a callback output holds one at a time.
    memory_kept_fields : int
        What an in-memory output holds of the fields for these settings, bytes:
        `kept_planes` times `memory_plane`, to the end of the run (0 where the run
        refuses the settings' field retention). The start of the run counts the
        output it is given, beside `memory`, before the backend is selected;
        construction does not count it. A scan's point is counted by the fields the
        scan keeps, not by the builder's settings, which keep every field.
    kerr_chi3 : float or None
        The coefficient of the medium's isotropic, instantaneous Kerr term
        ``P = eps0 chi3 (E.E) E``, m^2/V^2, either sign; ``None`` when the run has no
        Kerr term (``chi3`` of ``None`` or ``0.0``).
    kerr_source : str or None
        Where `kerr_chi3` comes from, as the medium states it; ``None`` with it.
    kerr_index : tuple of float or None
        The Kerr index the model applies to each forward branch, slow first, m^2/W:
        :func:`~solprop.crystal.limits.kerr_index` of the branch's equal-flux field
        at the grid's reference wavelength and normal incidence (``q = 0``), the
        fields the feedback estimate uses. It equals ``3 chi3 / (4 eps0 c n^2)``
        where the field is transverse to the wave vector and is larger by
        ``1 / cos^4 rho`` on an extraordinary branch of walk-off ``rho``. Part of the
        model, unlike `feedback_index`, which estimates what the forward model
        omits. ``None`` with `kerr_chi3`.
    requested_reference_wavelength : float or None
        On an envelope grid, the carrier asked for, m: the reference wavelength of
        the grid as given, before its carrier was moved onto the frequency lattice
        (SEP 8 section 5.5); the grid the run uses, and its reference wavelength,
        are the moved ones. ``None`` on a field grid.
    carrier_shift : float or None
        The moved carrier's angular frequency less the requested one's, rad/s, at
        most half of `bin_spacing` either way; ``None`` on a field grid.
    carrier_bin : int or None
        The moved carrier's bin ``m`` of the lattice, ``omega0 = m d_omega``;
        ``None`` on a field grid.
    bin_spacing : float or None
        The lattice's bin spacing ``d_omega = 2 pi / (n_to dt_fine)``, rad/s;
        ``None`` on a field grid.
    fine_samples : int or None
        The fine window's ``n_to`` samples, which the temporal rules hold against
        the band; ``None`` on a field grid.
    band_bins : tuple of int or None
        ``(l, h)``, the lowest and highest absolute bins ``omega / d_omega`` of the
        active band on the lattice; ``None`` on a field grid.
    skipped_terms : tuple of str
        The product terms the run does not evaluate, whose whole support lies off
        the band (:func:`~solprop.translate.crystal_envelope.skipped_terms`): the
        names in :data:`~solprop.translate.crystal_envelope.KERR_HARMONIC_GROUPS`
        on an envelope grid whose Kerr term's groups at ``+/- 2 omega0`` cannot
        reach the band (``3 l > h``), and none otherwise.
    left_out : tuple of str
        On an envelope grid whose run takes the default statistics, the crystal
        route's default statistics (``default_spec("crystal")``) that the route
        refuses there and leaves out of them. Empty on a field grid and on a run
        whose settings name their own statistics. An envelope grid's run has no
        boundary monitor either way.

    Examples
    --------
    See :func:`crystal_report`.
    """

    feedback_index: tuple[float, float] | None
    feedback_parts: tuple[tuple[float, float], tuple[float, float]] | None
    feedback_wavelength: float
    feedback_note: str
    rectified_factor: float | None
    cone: ConeReport
    least_birefringence: float
    admitted_share: float
    launch_removed_share: float
    launch_condition: float
    phase_matching: tuple[PhaseMatch, ...] | None
    phase_matching_phi: float | None
    kind: str
    thresholds: CrystalThresholds
    launch_budget: float
    memory: int
    memory_limit: int | None
    memory_unknown: str
    kerr_chi3: float | None
    kerr_source: str | None
    kerr_index: tuple[float, float] | None
    requested_reference_wavelength: float | None = None
    carrier_shift: float | None = None
    carrier_bin: int | None = None
    bin_spacing: float | None = None
    fine_samples: int | None = None
    band_bins: tuple[int, int] | None = None
    skipped_terms: tuple[str, ...] = ()
    left_out: tuple[str, ...] = ()
    memory_device_march: str | None = None
    saved_planes: int = 0
    kept_planes: int | None = 0
    output_refusal: str = ""
    memory_samples: int = 0
    memory_plane: int = 0
    memory_kept_fields: int = 0

    def __repr__(self) -> str:
        """Return a one-line description: the feedback, the cone and its clearance.

        Returns
        -------
        str
            For example ``CrystalReport(feedback index -1.2e-22, 0 m^2/W, cone
            0.1339 rad, least clearance 0.2161 rad, admitted 100 %)``; on an envelope
            grid it ends with the carrier's move, for example ``carrier moved
            -0.2516 bin from 1030 nm``, or ``carrier on bin 96 as requested``.
        """
        parts = [
            ("", f"feedback index {_feedback_text(self.feedback_index)}"),
            ("", f"cone {self.cone.cone:.4g} rad"),
            ("", f"least clearance {_least_clearance(self.cone):.4g} rad"),
            ("", f"admitted {100.0 * self.admitted_share:.4g} %"),
        ]
        requested, shift = self.requested_reference_wavelength, self.carrier_shift
        if requested is not None and shift is not None and self.bin_spacing:
            parts.append(
                (
                    "",
                    f"carrier on bin {self.carrier_bin} as requested"
                    if shift == 0.0
                    else f"carrier moved {shift / self.bin_spacing:+.4f} bin from "
                    f"{requested * 1e9:.6g} nm",
                )
            )
        return line("CrystalReport", parts)

    def _describe(self) -> tuple[str, list[tuple[str, object]]]:
        """Return the title and the rows of the printed block."""
        cone, stated = self.cone, self.thresholds
        rows: list[tuple[str, object]] = [
            (
                "feedback index",
                f"{_feedback_text(self.feedback_index)} (slow, fast) at "
                f"{engineering(self.feedback_wavelength, 'm')}",
            ),
            ("feedback parts", _parts_text(self.feedback_parts)),
            ("feedback note", self.feedback_note),
            *self._kerr_rows(),
            *self._envelope_rows(),
            (
                "degeneracy cone",
                f"{_angle(cone.cone)}: grid term {_angle(cone.grid_term)}, mask "
                f"term {_angle(cone.mask_term)} at cutoff_fraction "
                f"{stated.cutoff_fraction!r} (stated)",
            ),
        ]
        for number, (direction, angle, omega, clearance) in enumerate(cone.axes, 1):
            rows.append(
                (
                    f"optic axis {number}",
                    f"along {_vector(direction)}, {_angle(angle)} from z at "
                    f"{omega:.4g} rad/s; clearance {_angle(clearance)} after "
                    f"angular_margin {stated.angular_margin!r} rad (stated)",
                )
            )
        slow, fast = cone.branch_reach
        if self.kind != "plane-wave crystal":
            # The plane wave's one column is at q = 0: no reach, nothing to clear.
            rows += [
                (
                    "branch reach",
                    f"slow {_angle(slow)}, fast {_angle(fast)} under the mask; least "
                    f"forward index at normal incidence {cone.least_normal_index:.6g}",
                ),
                ("to clear", _remedy_text(cone)),
            ]
        rows += [
            (
                "gauge",
                f"tilt limit {_angle(cone.gauge_tilt_limit)} at sign_bound "
                f"{stated.sign_bound!r} (stated); a cutoff_fraction at or above "
                f"{cone.gauge_cutoff:.4g} keeps the cone inside it",
            ),
            (
                "birefringence",
                f"least |n_a - n_b| {self.least_birefringence:.4g} over "
                f"{stated.n_band_samples} band samples; birefringence_tolerance "
                f"{stated.birefringence_tolerance!r} (stated)",
            ),
            (
                "admitted",
                f"{100.0 * self.admitted_share:.4g} % of the active band's samples",
            ),
            (
                "launch",
                f"removed share {self.launch_removed_share:.4g} of the band's "
                f"norm, launch budget in force {self.launch_budget:.4g}; rescaled to "
                "the requested energy; 2 x 2 condition number "
                f"{self.launch_condition:.4g}",
            ),
            (
                "phase matching",
                _matches_text(self.phase_matching, self.phase_matching_phi),
            ),
            (
                "memory",
                _memory_text(
                    self.memory,
                    self.memory_limit,
                    self.memory_unknown,
                    self.memory_device_march,
                ),
            ),
            (
                "output",
                _output_text(self),
            ),
        ]
        return f"CrystalReport: what the {self.kind} run's construction found", rows

    def _envelope_rows(self) -> list[tuple[str, object]]:
        """Return an envelope grid's rows: carrier, temporal rules, skips, left out."""
        requested, shift = self.requested_reference_wavelength, self.carrier_shift
        spacing, bin_ = self.bin_spacing, self.carrier_bin
        if (
            requested is None
            or shift is None
            or spacing is None
            or bin_ is None
            or self.band_bins is None
        ):
            return []
        used = 2.0 * math.pi * C / (bin_ * spacing)
        carrier = (
            f"on the frequency lattice as requested (SEP 8 section 5.5): "
            f"{requested * 1e9:.6g} nm at bin {bin_}, not moved."
            if shift == 0.0
            else "moved onto the frequency lattice (SEP 8 section 5.5): requested "
            f"{requested * 1e9:.6g} nm, used {used * 1e9:.6g} nm at bin {bin_}.\n"
            f"Shift {shift:.6g} rad/s, {shift / spacing:+.4f} of the bin spacing "
            f"{spacing:.6g} rad/s."
        )
        rows: list[tuple[str, object]] = [
            ("carrier", carrier),
            ("temporal rules", _rules_text(self)),
        ]
        lowest, highest = self.band_bins
        for name in self.skipped_terms:
            rows.append((name, _skipped_text(name, lowest, highest)))
        monitor = "The run has no boundary monitor."
        if self.left_out:
            monitor = (
                f"{', '.join(self.left_out)}: default statistics of the crystal "
                f"route that it refuses on an envelope grid.\n{monitor}"
            )
        rows.append(("left out", monitor))
        return rows

    def _kerr_rows(self) -> list[tuple[str, object]]:
        """Return the Kerr term's rows, one short sentence a line; none without it."""
        if self.kerr_chi3 is None or self.kerr_index is None:
            return []
        return [
            (
                "Kerr term",
                "isotropic instantaneous Kerr term, an approximation to the crystal's "
                "anisotropic third-order response.\n"
                f"chi3 {self.kerr_chi3:.4g} m^2/V^2 ({self.kerr_source}).",
            ),
            (
                "Kerr index",
                f"{_feedback_text(self.kerr_index)} (slow, fast) at "
                f"{engineering(self.feedback_wavelength, 'm')} and normal incidence: "
                "the index the model applies to each forward branch.\n"
                "It equals 3 chi3 / (4 eps0 c n^2) when the field is transverse to the "
                "wave vector.\n"
                "On an extraordinary branch it is larger by 1 / cos^4 rho (rho the "
                "walk-off).\n"
                "This index is part of the model; the feedback index beside it "
                "estimates what the forward model omits.",
            ),
        ]


def _rules_text(report: CrystalReport) -> str:
    """Return the temporal rules' row: ``n_to`` against each rule's bound, in bins."""
    lowest, highest = cast("tuple[int, int]", report.band_bins)
    quadratic, cubic = 2 * highest - lowest, 3 * highest - lowest
    lines = [
        f"n_to = {report.fine_samples} fine samples; the active band lies on absolute "
        f"bins {lowest} to {highest} (omega / d_omega).",
        f"Quadratic rule: n_to above 2 x {highest} - {lowest} = {quadratic}.",
    ]
    if report.kerr_chi3 is not None:
        lines.append(
            f"Kerr rule (n_to above 3 x {highest} - {lowest} = {cubic}): not applied, "
            "since the Kerr term's groups at +/- 2 omega0 are skipped."
            if report.skipped_terms
            else f"Kerr rule: n_to above 3 x {highest} - {lowest} = {cubic}."
        )
    return "\n".join(lines)


_SKIPPED_ABOVE: Final = (
    "The mask diagnostic's share above the band therefore leaves out the third "
    "harmonic generated there: a small share above the band does not mean that "
    "none is generated."
)
"""What a run whose Kerr harmonic groups are skipped says of its mask shares."""


def _skipped_text(name: str, lowest: int, highest: int) -> str:
    """Return a skipped term's row: its support and why it lies off the band."""
    condition = f"3 x {lowest} = {3 * lowest} is above {highest}"
    if name == KERR_HARMONIC_GROUPS[0]:
        return (
            f"not evaluated: its support, absolute bins {3 * lowest} to {3 * highest}, "
            f"lies wholly above the band ({lowest} to {highest}), since {condition} "
            f"(SEP 8 section 4.10).\n{_SKIPPED_ABOVE}"
        )
    text = (
        f"not evaluated: its support, absolute bins {lowest - 2 * highest} to "
        f"{highest - 2 * lowest}, lies wholly below the band ({lowest} to {highest}), "
        f"since {condition} (SEP 8 section 4.10)"
    )
    if highest - 2 * lowest >= 0:
        text += (
            ".\nThe mask diagnostic's share below the band therefore leaves out its "
            f"part at bins 0 to {highest - 2 * lowest}."
        )
    return text


def _bytes_text(size: int) -> str:
    """Return a size in bytes in binary units, as the run summary prints memory."""
    # The summary imports this module, so its helper is imported when called.
    from solprop.driver.summary import memory_size  # noqa: PLC0415

    return memory_size(size)


def _memory_text(
    memory: int, limit: int | None, unknown: str, device_march: str | None = None
) -> str:
    """Return the report's memory row: the lower bound and the limit, or why none.

    On a device build, the bound is the host's and the row names the march the
    device holds.
    """
    if limit is None:
        text = (
            f"holds at least {_bytes_text(memory)} (limit unknown: {unknown}, and "
            "construction did not check it)"
        )
    else:
        text = f"holds at least {_bytes_text(memory)} (limit {_bytes_text(limit)})"
    if device_march is None:
        return text
    return (
        f"{text} on the host; its {device_march} is in the device's memory, which "
        "the backend checks against the device's free memory"
    )


def _output_text(report: "CrystalReport") -> str:
    """Return the report's output row: the kept planes and what outputs hold of them."""
    saved, kept, plane = report.saved_planes, report.kept_planes, report.memory_plane
    if kept is None:
        return (
            f"{saved} saved planes; the run refuses its fields: {report.output_refusal}"
        )
    verb = "keeps its field" if kept == 1 else "keep their field"
    planes = f"{kept} of {saved} saved planes {verb}"
    if kept == 0 or plane == 0:
        return f"{planes}: the output holds none"
    per_sample = plane // report.memory_samples
    fields = report.memory_kept_fields
    held = "it" if kept == 1 else "them all"
    return (
        f"{planes}, counted when the run starts: an in-memory output holds {held}, "
        f"{fields // report.memory_samples} B per sample ({_bytes_text(fields)}), "
        f"{_bytes_text(report.memory + fields)} with the bound; a file or callback "
        f"output one at a time, {per_sample} B per sample ({_bytes_text(plane)}), "
        f"{_bytes_text(report.memory + plane)}"
    )


def _memory_limit() -> int:
    """Return :func:`~solprop.driver.executors.pool.memory_limit`'s answer."""
    # The executors import the driver, so the pool is imported when called.
    from solprop.driver.executors.pool import memory_limit  # noqa: PLC0415

    return memory_limit()


def _read_limit() -> tuple[int | None, str]:
    """Return the machine's memory limit and ``""``, or ``None`` and why it is unknown.

    A failed query is an unknown limit, not an error of the run: the operating
    system refusing it (``ExecutorError``), or a malformed CPU-slice environment
    variable it reads (``DriverError``, a scan instance's variables). So is a limit
    of 0 B or less, which SLURM's ``--mem=0`` or an empty CPU slice can give.
    """
    try:
        limit = _memory_limit()
    except (ExecutorError, DriverError) as error:
        return None, f"the memory query failed ({error})"
    if limit <= 0:
        return None, f"the memory query returned {limit} B"
    return limit, ""


def _construction_memory(
    space: PlaneWaveGrid | FreeGrid,
    grid: TimeGrid,
    settings: SimulationSettings,
    output_planes: int = 0,
) -> ConstructionMemory:
    """Return :func:`~solprop.crystal.memory.construction_memory` for a run's settings.

    Its backend and integrator, whether that backend runs on an accelerator in
    this installation, from the build's facts (never from a free-memory figure),
    and the node chunk its pass will take (:func:`_node_chunk`).

    - ``output_planes``: the planes of field the output holds at one time, which the
      start of a run counts (``_check_output_memory``); none by default, the
      bound alone.
    """
    device = _device_build(settings.backend)
    kind: Literal["field", "envelope"] = (
        "envelope" if isinstance(grid, EnvelopeGrid) else "field"
    )
    return construction_memory(
        n_columns=space.n_columns,
        n_omega=grid.n_omega,
        backend=settings.backend,
        integrator=settings.integrator,
        device=device,
        n_t=grid.n_t,
        n_to=grid.n_to,
        propagators=_native_flows(settings, device=device),
        node_chunk=_node_chunk(space, grid, settings, kind),
        kind=kind,
        output_planes=output_planes,
    )


def _node_chunk(
    space: PlaneWaveGrid | FreeGrid,
    grid: TimeGrid,
    settings: SimulationSettings,
    kind: Literal["field", "envelope"],
) -> int:
    """Return the node chunk the run's pass will take on the host, before translation.

    The host plan from the grid's counts and the settings' execution options
    (:func:`~solprop.backends.node_chunk.crystal_planned_chunk`), the chunk either
    backend takes on the host. 1 where the budget cannot hold one node, which the
    backend refuses itself. Native on a device build chooses its own chunk from the
    device's free memory when it is built, and counts it there.
    """
    chunk = crystal_planned_chunk(
        space.n_columns,
        grid.n_to,
        kind,
        settings.execution_options(),
        spatial=not isinstance(space, PlaneWaveGrid),
    )
    return 1 if chunk is None else chunk


def _native_flows(settings: SimulationSettings, *, device: bool) -> int:
    """Return the propagator volumes native's low-storage march holds on this route.

    The mode resolved as the native backend resolves it (SEP 24 section 4.3), less
    its test of a constant operator (``problem.flags.constant_linop``), which every
    crystal problem passes: ``"auto"`` tabulates the one flow,
    ``exp(h D / 2)``, on a host build and recomputes on a device, and
    ``"tabulate"`` holds it on either. Another backend or march holds none here.
    """
    if settings.backend != "native":
        return 0
    if not isinstance(settings.integrator, LowStorageRungeKutta):
        return 0
    mode = settings.propagator_mode
    return int(mode == "tabulate" or (mode == "auto" and not device))


def _device_march(settings: SimulationSettings) -> str | None:
    """Name the march native holds on a device, as its device check does, or None.

    ``None`` off a device build. An integrator left unnamed is the route's DOPRI5.
    """
    if settings.backend != "native" or not _device_build(settings.backend):
        return None
    integrator = settings.integrator
    if isinstance(integrator, LowStorageRungeKutta):
        held = _native_flows(settings, device=True)
        table = "a propagator table" if held else "no propagator table"
        return f"low-storage march with {table}"
    tableau = integrator.tableau if isinstance(integrator, RungeKutta) else DOPRI5
    return f"Runge-Kutta march of {tableau.n_stages} stages"


def _held_memory(
    space: PlaneWaveGrid | FreeGrid, grid: TimeGrid, settings: SimulationSettings
) -> int:
    """Return the lower bound on what a crystal run holds, bytes (SEP 8 section 6.8).

    :func:`_construction_memory`'s bound for the settings' backend and integrator:
    the one the memory check compares and the report prints.
    """
    return _construction_memory(space, grid, settings).bound


_LEFT_OUT: Final[Mapping[str, str]] = {
    "numpy_ref": (
        "it leaves out the transients, the transforms' plans, the statistics and the "
        "fields the output keeps"
    ),
    "native": (
        "it leaves out the transients, the transforms' plans, the statistics and the "
        "fields the output keeps"
    ),
    "device": (
        "on this device build it counts the host's part alone, and leaves out the "
        "transients and the fields the output keeps: the backend's own check counts "
        "what the device holds against its free memory"
    ),
}
"""What the memory refusal says its bound leaves out, by backend and on a device."""


def _row_text(name: str, size: int, samples: int) -> str:
    """Return a row of the memory refusal: per sample, or whole for a fine-grid row.

    A row is ``(name, bytes)`` (:class:`~solprop.crystal.memory.ConstructionMemory`),
    so its name says what it scales with: the node rows (``"node buffers (N
    nodes)"``, ``"node monitor rows (N nodes)"``) and the envelope grid's
    ``"carrier"`` scale with the fine grid, every other row with the samples.
    """
    if name.startswith("node ") or name == "carrier":
        return f"{name} ({_bytes_text(size)})"
    return f"{name} {size // samples} B per sample ({_bytes_text(size)})"


def _check_memory(
    space: PlaneWaveGrid | FreeGrid,
    grid: TimeGrid,
    *,
    settings: SimulationSettings,
) -> tuple[int | None, str]:
    """Refuse a run whose lower bound on held memory exceeds the machine's limit.

    The bound is the host's (:func:`_held_memory`), for the resolved settings'
    backend and integrator, compared with the host's limit alone: on a device build
    native's march is in the device's memory, which the backend's own check compares
    with the device's free memory. The output's fields are not counted here: the
    output is not known before the run, whose start counts them
    (``_check_output_memory``). Returns the limit checked against and ``""``, or
    ``None`` and why it was unknown (:func:`_read_limit`), when the check was
    skipped.
    """
    limit, unknown = _read_limit()
    if limit is not None:
        _refuse_memory(space, grid, settings, limit)
    return limit, unknown


@dataclass(frozen=True)
class _OutputHold:
    """What a run's output holds of its fields, for the memory check.

    - ``planes``: the planes of field it holds at one time, 32 B per sample each.
    - ``what``: which planes keep their field and what holds them, in words.
    - ``remedy``: how to hold fewer.
    """

    planes: int
    what: str
    remedy: str


_STORE_HOOKS: Final = ("save", "_append", "_stored_field")
"""The methods through which a plane store keeps a plane's field: where a
:class:`~solprop.output.memory.MemoryOutput` has its own, it keeps the fields in its
block."""


def _keeps_block(output: Output) -> TypeIs[MemoryOutput]:
    """Return whether `output` keeps its fields in a MemoryOutput's block of rows."""
    if not isinstance(output, MemoryOutput):
        return False
    kind = type(output)
    return all(
        getattr(kind, name) is getattr(MemoryOutput, name) for name in _STORE_HOOKS
    )


def _run_hold(
    output: Output,
    retention: FieldRetention,
    n_planes: int,
    next_plane: int | None,
) -> _OutputHold:
    """Return what a run's output holds of the fields of the planes it has left.

    - ``retention``: the rule, resolved against the run's `n_planes` saved planes,
      the entrance included.
    - ``next_plane``: on a resumed run, the index among the save positions of the
      next plane to save, which is saved plane ``next_plane + 1``; ``None`` on a
      fresh run, which saves every plane.

    A :class:`~solprop.output.memory.MemoryOutput` keeps every kept plane in its
    block to the end of the run, the block allocated whole at the first one; one
    that does not take exported fields is handed each as a new array, which it
    copies into its row, so it holds the plane being written as well. Any other
    output (a file, a callback, a store with its own ``save``, ``_append`` or
    ``_stored_field``) is counted with the plane it is writing: a file or a
    callback holds no more, and what another store keeps is its own code's choice.
    An output that says what it holds of the fields (``held_fields``, a scan's
    capture) is counted by its own answer.
    """
    first = 0 if next_plane is None else next_plane + 1
    left = n_planes - first
    kept = sum(1 for index in range(first, n_planes) if retention.keeps(index))
    verb = "keeps its field" if kept == 1 else "keep their field"
    planes = f"{kept} of {left} saved planes {verb}"
    name = type(output).__name__
    if kept == 0:
        return _OutputHold(0, planes, "")
    held_fields = getattr(output, "held_fields", None)
    if callable(held_fields):
        held, what = cast("tuple[int, str]", held_fields())
        return _OutputHold(
            held,
            f"{planes} and {what}",
            "keep fewer fields in the scan (run_scan's fields='planes' with fewer "
            "field_planes, or fields='none'), or reductions that read no field, or "
            "use fewer transverse columns or frequency bins",
        )
    fewer = (
        "keep fewer fields (fields='planes' or 'none'), or write to a file, which "
        "holds one plane at a time: run(output=path)"
    )
    if _keeps_block(output):
        if output.takes_exports:
            what = (
                f"the in-memory output ({name}) holds every one to the end of the run"
            )
            return _OutputHold(kept, f"{planes} and {what}", fewer)
        what = (
            f"{name}, a MemoryOutput that does not take exported fields, holds every "
            "one to the end of the run and the plane being written"
        )
        return _OutputHold(kept + 1, f"{planes} and {what}", fewer)
    what = f"the output ({name}) holds one plane at a time, the plane it is writing"
    return _OutputHold(1, f"{planes} and {what}", "keep no field (fields='none')")


def _check_output_memory(
    simulation: "Simulation",
    output: Output,
    request: "RunRequest",
    retention: FieldRetention,
    next_plane: int | None,
) -> None:
    """Refuse a crystal run whose output's fields take it past the memory limit.

    The run stage of the memory check, where the output is known: before the
    backend is selected, the bound of construction and the fields `output` holds
    of the planes the run has left are compared with the limit construction read,
    and :class:`DriverError` is raised where they exceed it. The planes are the
    entrance and `request`'s save positions, `retention` resolved against them;
    `next_plane` is, on a resumed run, the index among the save positions of the
    next plane to save, ``None`` on a fresh run. A
    :class:`~solprop.output.memory.MemoryOutput` holds every kept plane to the end
    of the run, and the plane being written as well where it does not take exported
    fields; any other output (a file, a callback, a store with its own ``save``,
    ``_append`` or ``_stored_field``) is counted with the plane it is writing; a
    scan's capture, by what it says it holds. A run whose limit was unknown is not
    checked.
    """
    spec = simulation.crystal
    assert spec is not None  # called for a crystal simulation alone
    if spec.memory_limit is None:
        return
    n_planes = request.observation.save_planes.size + 1
    hold = _run_hold(output, retention, n_planes, next_plane)
    _refuse_memory(
        spec.space, simulation.grid, simulation.settings, spec.memory_limit, hold=hold
    )


def _refuse_memory(
    space: PlaneWaveGrid | FreeGrid,
    grid: TimeGrid,
    settings: SimulationSettings,
    limit: int,
    *,
    assigned: bool = False,
    hold: _OutputHold | None = None,
) -> None:
    """Raise :class:`DriverError` where the settings' bound exceeds `limit`, bytes.

    What :func:`_check_memory` compares, against a limit already read: construction's,
    for settings given there or `assigned` later (:func:`adopted_settings`). The
    message names the backend (a backend left at ``"auto"`` as that, with the
    reference's bound beside it), the bound, the two largest rows, the part held once
    translated and what the bound leaves out; for assigned settings, that the
    assignment is refused and the simulation keeps its settings.

    Then, at the start of a run (``_check_output_memory``), the output's fields,
    `hold`: a run whose bound fits but not with them is refused as such, with the
    bound, the fields' figure and what holds them. Construction and assigned
    settings give no `hold`, and `assigned` applies to the bound's refusal alone:
    the output is not known before the run.
    """
    memory = _construction_memory(space, grid, settings, hold.planes if hold else 0)
    bound = memory.bound
    if bound > limit:
        _refuse_bound(memory, settings, grid, space, limit, assigned=assigned)
    total = memory.with_output
    if hold is None or total <= limit:
        return
    backend = f"backend={settings.backend!r}"
    if not settings.backend_named:
        backend = f"backend='auto', which resolves to {settings.backend},"
    samples = (
        f"{_columns_text(space.n_columns)} x {grid.n_omega} frequency bins = "
        f"{memory.samples} samples"
    )
    machine = (
        f"this machine's memory limit of {_bytes_text(limit)} ({limit} B; the least "
        "of the physical memory, the control group's limit and the SLURM allocation)"
    )
    left_out = _LEFT_OUT[settings.backend if memory.run else "device"]
    fields = total - bound
    per_sample = fields // memory.samples
    msg = (
        f"the crystal run on {backend} would exceed {machine} with the fields its "
        f"output holds; its arrays fit: at least {_bytes_text(bound)} ({bound} B) on "
        f"{samples}, but its output does not: {hold.what}, {per_sample} B per "
        f"sample, {_bytes_text(fields)} ({fields} B), {_bytes_text(total)} "
        f"({total} B) in all. The arrays' figure is a lower bound ({left_out}): "
        f"{hold.remedy}"
    )
    raise DriverError(msg)


def _refuse_bound(
    memory: ConstructionMemory,
    settings: SimulationSettings,
    grid: TimeGrid,
    space: PlaneWaveGrid | FreeGrid,
    limit: int,
    *,
    assigned: bool,
) -> NoReturn:
    """Raise :class:`DriverError` for a run whose bound alone exceeds `limit`."""
    bound = memory.bound
    largest = sorted(
        (*memory.translated, *memory.run, *memory.record), key=lambda row: -row[1]
    )
    rows = ", ".join(
        _row_text(name, size, memory.samples) for name, size in largest[:2]
    )
    remedy = "use fewer transverse columns or frequency bins"
    held_by = (
        "the backend's march and the run's record" if memory.run else "the run's record"
    )
    left_out = _LEFT_OUT[settings.backend if memory.run else "device"]
    fine = sum(
        size
        for name, size in memory.run
        if name.startswith("node buffers") or name == "carrier"
    )
    if isinstance(grid, EnvelopeGrid) and fine:
        rows += (
            f"; on the envelope grid the pass's node buffers and the carrier, "
            f"{_bytes_text(fine)} on n_to = {grid.n_to} fine samples"
        )
        remedy += (
            ", or, on the envelope grid, fewer fine samples (a smaller ffac, as far "
            "as the temporal rules admit)"
        )
    march = f" and the rest by {held_by}"
    backend = f"backend={settings.backend!r}"
    if not settings.backend_named:
        # Left at "auto": named as given, and the reference's bound, which its march
        # keeps lower, beside the remedy.
        backend = f"backend='auto', which resolves to {settings.backend},"
        reference = dataclasses.replace(settings, backend="numpy_ref")
        held = _held_memory(space, grid, reference)
        remedy += (
            f"; or give SimulationSettings(backend='numpy_ref'), whose bound is "
            f"{_bytes_text(held)} ({held} B)"
        )
    subject = "the crystal run"
    if assigned:
        subject = (
            "the settings assigned to this crystal simulation are refused: the run"
        )
        remedy += ", or keep the settings the simulation holds"
    msg = (
        f"{subject} on {backend} would hold at least "
        f"{_bytes_text(bound)} ({bound} B) on {_columns_text(space.n_columns)} x "
        f"{grid.n_omega} frequency bins = {memory.samples} samples, more than this "
        "machine's memory limit of "
        f"{_bytes_text(limit)} ({limit} B; the least of the physical memory, the "
        f"control group's limit and the SLURM allocation); the largest rows: {rows}. "
        f"Of it, {_bytes_text(memory.total)} ({memory.total} B) is held once the run "
        f"is translated{march}. The figure is a lower bound ({left_out}): {remedy}"
    )
    raise DriverError(msg)


def _columns_text(count: int) -> str:
    """Return a count of transverse columns, singular for one."""
    return "1 column" if count == 1 else f"{count} columns"


def _angle(value: float) -> str:
    """Return an angle in rad and in degrees."""
    return f"{value:.4g} rad ({math.degrees(value):.4g} deg)"


def _feedback_text(index: tuple[float, float] | None) -> str:
    """Return the feedback estimate of both branches in m^2/W, or why it has none."""
    if index is None:
        return "not evaluated"
    # Adding 0.0 turns a negative zero into 0, which would print "-0".
    return f"{index[0] + 0.0:.4g}, {index[1] + 0.0:.4g} m^2/W"


def _parts_text(
    parts: tuple[tuple[float, float], tuple[float, float]] | None,
) -> str:
    """Return the longitudinal and cascade parts of the feedback estimate, m^2/W."""
    if parts is None:
        return "not evaluated"
    longitudinal, cascade = parts
    return (
        f"longitudinal {_feedback_text(longitudinal)}; backward-harmonic cascade "
        f"{_feedback_text(cascade)} (slow, fast)"
    )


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


def _matches_text(matches: tuple[PhaseMatch, ...] | None, phi: float | None) -> str:
    """Return the phase-matching zeros, one line each, or that none was asked for."""
    if matches is None:
        return "not requested"
    if not matches:
        return f"none in the interval at phi {_angle(cast('float', phi))}"
    return "\n".join(
        f"{match.kind} at theta {_angle(match.theta)} from principal axis 3, phi "
        f"{_angle(cast('float', phi))}, mismatch "
        f"{match.mismatch:.4g} rad/m, branches "
        f"{match.branches if match.labels is None else match.labels}"
        for match in matches
    )


def crystal_report(
    simulation: "Simulation",
    *,
    phase_matching: Mapping[str, object] | None = None,
    static_permittivity_zz: float | None = None,
) -> CrystalReport:
    r"""Return what a crystal run's construction found (SEP 8 sections 4.6, 5.4, 5.6).

    Bound as ``Simulation.crystal_report``. Computed when called: the feedback
    estimate, the Kerr index of each branch when the medium has a Kerr term, the cone
    and the band from the crystal; the admitted share from the
    run's branch tables, which the first call builds by translating the simulation
    (the run then reuses them). On a fresh simulation the first report therefore
    costs a full translation, in time and in memory, which the run would otherwise
    spend when it starts; later reports, and the run, reuse it. A summary line is
    logged at construction.

    The phase-matching helper runs only when `phase_matching` is given:
    ``crystal_phase_matching(medium, length=grid.length, **phase_matching)``. It is
    not an input of the run.

    Parameters
    ----------
    simulation : Simulation
        A crystal simulation (:meth:`Simulation.from_crystal
        <solprop.driver.simulation.Simulation.from_crystal>`).
    phase_matching : collections.abc.Mapping or None, optional
        The keywords of
        :func:`~solprop.crystal.phase_matching.crystal_phase_matching` other than the
        medium and the length: ``omega_pair``, ``branches``, ``interval``,
        ``tangential_fraction`` and ``n_scan``, and optionally ``phi``. Default
        None: no search.
    static_permittivity_zz : float or None, optional
        The laboratory ``zz`` static relative permittivity, lattice response
        included, finite and positive, which the medium's optical models do not
        give. Given, the note states the rectified part's factor
        ``2 eps_zz(2 omega) / eps_zz(0)``; default None, it states that the
        rectified part was not evaluated.

    Returns
    -------
    CrystalReport
        The report.

    Raises
    ------
    DriverError
        If `simulation` is not a crystal run; if `phase_matching` is neither a
        mapping nor None; naming the keyword, if `phase_matching` holds one the
        helper does not take here (``length`` is the run's) or lacks a required
        one; if `static_permittivity_zz` is not a finite positive number.
    CrystalError
        As :func:`~solprop.crystal.phase_matching.crystal_phase_matching`.

    Notes
    -----
    The longitudinal part's sign, re-derived by eliminating the longitudinal field.
    With ``chi_zxx = chi_xzx = chi_xxz = gamma`` and an ``x``-polarised pump at
    ``q = 0``, ``D_z = 0`` gives ``E_z = -P_z / (eps0 eps_zz)`` with ``P_z = eps0
    gamma E_x^2``, and ``P_x = 2 eps0 gamma E_x E_z = -2 eps0 gamma^2 E_x^3 /
    eps_zz``: in the limit where ``eps_zz`` does not disperse, an instantaneous
    Kerr term of ``chi3 = -2 gamma^2 / eps_zz``, of index
    ``3 chi3 / (4 n_x^2 eps0 c) = -3 gamma^2 / (2 n_x^2 eps0 c eps_zz)``. The
    ``2 omega`` part of that is ``-gamma^2 / (2 n_x^2 eps0 c eps_zz)``, the
    reported longitudinal part, and the rest, twice it, the rectified part:
    negative, so self-defocusing, and ``2 eps_zz(2 omega) / eps_zz(0)`` at equal
    permittivities. That tensor drives no harmonic wave at ``q = 0``, so its cascade
    part is zero; :func:`~solprop.crystal.feedback.longitudinal_feedback_index`
    derives the cascade part in general.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.crystal import (
    ...     CrystalLaunch, CrystalMedium, CrystalOrientation, CrystalThresholds)
    >>> from solprop.driver import Simulation, SimulationSettings
    >>> from solprop.grid import FieldGrid, PlaneWaveGrid
    >>> from solprop.physdata import SellmeierGlass
    >>> from solprop.pulses import GaussianPulse
    >>> from solprop.stepper import PIController
    >>> def constant(n):
    ...     return SellmeierGlass(
    ...         name="test", source="constant", wavelength_range=(2e-7, 5e-6),
    ...         citation="a dispersionless index", poles=((n**2 - 1.0, 0.0),))
    >>> d = np.zeros((3, 6))
    >>> d[2, 0] = d[0, 4] = 1e-12  # d_zxx = d_xxz, an illustrative tensor
    >>> medium = CrystalMedium.uniaxial(
    ...     ordinary=constant(1.66), extraordinary=constant(1.55), chi2=d,
    ...     form="d", source="an illustrative tensor", symmetry_tolerance=1e-12)
    >>> thresholds = CrystalThresholds(  # illustrative values: SEP 8 sets none yet
    ...     cutoff_fraction=0.05, separation_margin=1e-3, angular_margin=0.05,
    ...     birefringence_tolerance=1e-4, n_band_samples=16, anchor_tolerance=1e-3,
    ...     sign_bound=0.5, product_margin=0.5)
    >>> simulation = Simulation.from_crystal(
    ...     FieldGrid.from_limits(1e-4, 1030e-9, (5e-7, 2e-6), 1e-13),
    ...     PlaneWaveGrid(), medium, CrystalOrientation.from_wave_normal(0.4, 0.0),
    ...     CrystalLaunch.ordinary(
    ...         GaussianPulse(wavelength=1030e-9, fwhm=30e-15, energy=1.0)),
    ...     thresholds=thresholds,
    ...     settings=SimulationSettings(  # an illustrative tolerance
    ...         backend="numpy_ref", controller=PIController(rtol=1e-6, atol=0.0)),
    ...     mask_warning=1e-3)  # illustrative
    >>> report = simulation.crystal_report()
    >>> report.cone.cone, round(report.cone.axes[0][1], 6)  # a plane wave: q = 0
    (0.0, 0.4)
    >>> report.admitted_share, report.phase_matching is None
    (1.0, True)
    >>> longitudinal, cascade = report.feedback_parts  # each (slow, fast), m^2/W
    >>> report.feedback_index[0] == longitudinal[0] + cascade[0]
    True
    >>> "not an error bar" in report.feedback_note
    True
    >>> report.kerr_index is None  # the medium has no Kerr term
    True
    """
    spec = simulation.crystal
    if spec is None:
        msg = (
            "Simulation.crystal_report reports on a crystal run: build one with "
            "Simulation.from_crystal"
        )
        raise DriverError(msg)
    static = _checked_static(static_permittivity_zz)
    arguments = None if phase_matching is None else _phase_matching(phase_matching)
    grid = simulation.grid
    index, parts, note, factor = _feedback(spec, grid, static)
    chi3, source, kerr = _kerr(spec, grid)
    tables = crystal_tables_of(simulation.translate().route)
    assert tables is not None  # a crystal simulation translates to the crystal route
    active = build_masks(grid).active_mask
    admitted = np.asarray(tables.admitted)[:, active]
    defaults = _takes_defaults(simulation.settings.stats, grid)
    envelope = _envelope_report(spec, grid, tables, defaults=defaults)
    settings = simulation.settings
    memory = _construction_memory(spec.space, grid, settings)
    request = simulation.run_request()
    saved = request.observation.save_planes.size + 1
    kept: int | None = None
    refusal = ""
    try:
        kept = field_retention(request, settings.fields, settings.field_planes).kept(
            saved
        )
    except DriverError as error:
        # The run refuses it when it starts; the report says so rather than raise.
        refusal = str(error)
    return CrystalReport(
        feedback_index=index,
        feedback_parts=parts,
        feedback_wavelength=float(grid.reference_wavelength),
        feedback_note=note,
        rectified_factor=factor,
        cone=cone_report(
            spec.medium, spec.orientation, grid, spec.space, thresholds=spec.thresholds
        ),
        least_birefringence=_least_birefringence(spec, grid),
        admitted_share=float(np.count_nonzero(admitted)) / admitted.size,
        launch_removed_share=spec.launch_state.removed_share,
        launch_condition=spec.launch_state.condition,
        phase_matching=None
        if arguments is None
        else crystal_phase_matching(
            spec.medium, length=float(grid.length), **arguments
        ),
        phase_matching_phi=None
        if arguments is None
        else float(arguments.get("phi", 0.0)),
        kind=crystal_kind_name(spec.space),
        thresholds=spec.thresholds,
        launch_budget=spec.launch_budget,
        memory=memory.bound,
        memory_limit=spec.memory_limit,
        memory_unknown=spec.memory_unknown,
        memory_device_march=_device_march(simulation.settings),
        saved_planes=saved,
        kept_planes=kept,
        output_refusal=refusal,
        memory_samples=memory.samples,
        memory_plane=memory.plane,
        memory_kept_fields=(kept or 0) * memory.plane,
        kerr_chi3=chi3,
        kerr_source=source,
        kerr_index=kerr,
        **envelope,
    )


def _envelope_report(
    spec: CrystalSpec, grid: TimeGrid, tables: CrystalTables, *, defaults: bool
) -> dict[str, Any]:
    """Return the report's envelope fields: the carrier, the rules, skips, left out.

    Empty on a field grid, whose report has the fields' defaults. Nothing is left
    out unless the run takes the default statistics (`defaults`).
    """
    requested = spec.requested_grid
    if requested is None or not isinstance(grid, EnvelopeGrid):
        return {}
    lattice = carrier_lattice(grid)
    skipped = (
        KERR_HARMONIC_GROUPS if tables.chi3 != 0.0 and not tables.kerr_harmonics else ()
    )
    return {
        "requested_reference_wavelength": float(requested.reference_wavelength),
        "carrier_shift": float(grid.omega0 - requested.omega0),
        "carrier_bin": lattice.bin,
        "bin_spacing": float(grid.d_omega),
        "fine_samples": int(grid.n_to),
        "band_bins": (round(lattice.lowest), round(lattice.highest)),
        "skipped_terms": skipped,
        "left_out": tuple(
            name
            for name in default_spec("crystal").names
            if defaults and name in CRYSTAL_ENVELOPE_REFUSED
        ),
    }


def _kerr(
    spec: CrystalSpec, grid: TimeGrid
) -> tuple[float | None, str | None, tuple[float, float] | None]:
    """Return the Kerr coefficient, its source and each forward branch's Kerr index.

    The index is taken on the branch fields at the grid's reference frequency and
    ``q = 0``, solved as the feedback estimate solves them; all three are ``None``
    when the run has no Kerr term.
    """
    chi3 = spec.medium.chi3
    if chi3 is None or chi3 == 0.0:
        return None, None, None
    omega = np.array(2.0 * math.pi * C / grid.reference_wavelength)
    normal = np.array(0.0)
    branches = forward_branches(
        spec.medium.permittivity_lab(omega, spec.orientation),
        omega,
        normal,
        normal,
        separation_margin=spec.thresholds.separation_margin,
    )
    slow, fast = (
        kerr_index(chi3, field=np.asarray(branches.electric[:, column]))
        for column in (0, 1)
    )
    return chi3, spec.medium.chi3_source, (slow, fast)


def _checked_static(value: object) -> float | None:
    """Return a stated static permittivity as a float, or ``None``; refuse the rest."""
    if value is None:
        return None
    if isinstance(value, numbers.Real) and not isinstance(value, bool):
        number = float(value)
        if math.isfinite(number) and number > 0.0:
            return number
    msg = f"static_permittivity_zz must be finite and positive, or None, got {value!r}"
    raise DriverError(msg, parameter="static_permittivity_zz")


def _phase_matching(given: object) -> dict[str, Any]:
    """Return the phase-matching keywords as given; refuse a foreign or missing one."""
    if not isinstance(given, Mapping):
        msg = (
            "phase_matching must be a mapping of crystal_phase_matching's keywords, "
            f"or None, got {type(given).__name__}: {given!r}"
        )
        raise DriverError(msg, parameter="phase_matching")
    unknown = sorted(set(given) - {*_PHASE_MATCHING_KEYS, "phi"})
    if unknown:
        msg = (
            f"phase_matching takes {', '.join(_PHASE_MATCHING_KEYS)} and phi, got "
            f"{', '.join(map(repr, unknown))}"
            + (" (the length is the run's grid.length)" if "length" in unknown else "")
        )
        raise DriverError(msg, parameter="phase_matching")
    missing = [key for key in _PHASE_MATCHING_KEYS if key not in given]
    if missing:
        msg = f"phase_matching needs {', '.join(missing)}: SEP 8 sets no default"
        raise DriverError(msg, parameter="phase_matching")
    # The helper checks each value and type itself, by name.
    return dict(given)


def _feedback(
    spec: CrystalSpec, grid: TimeGrid, static: float | None
) -> tuple[
    tuple[float, float] | None,
    tuple[tuple[float, float], tuple[float, float]] | None,
    str,
    float | None,
]:
    """Return the feedback estimate, its two parts, its note and the rectified factor.

    The estimate is the record's (taken at the grid's reference frequency); a refusal
    of it (a harmonic outside a model's range) is its note's reason.
    """
    omega = 2.0 * math.pi * C / grid.reference_wavelength
    try:
        index = longitudinal_feedback_index(
            spec.medium,
            spec.orientation,
            omega=omega,
            separation_margin=spec.thresholds.separation_margin,
        )
    except CrystalError as refusal:
        note = (
            f"Not evaluated: {refusal}.\n{_FEEDBACK_LIMIT}the rectified field "
            f"E_z(0).{_FEEDBACK_MANUAL}"
        )
        return None, None, note, None
    total, longitudinal, cascade = ((float(part[0]), float(part[1])) for part in index)
    harmonic = float(
        spec.medium.permittivity_lab(np.array(2.0 * omega), spec.orientation)[2, 2]
    )
    note = (
        f"{_FEEDBACK_LIMIT}the rectified field E_z(0), of the same sign and "
        f"2 eps_zz(2 omega) / eps_zz(0) = {2.0 * harmonic:.6g} / eps_zz(0) times the "
        "longitudinal part.\n"
    )
    if static is None:
        note += (
            "eps_zz(0) is the static permittivity, lattice response included, which "
            "the medium's optical models do not give.\n"
            "The rectified part was not evaluated: state static_permittivity_zz.\n"
            f"{_RECTIFIED_CONDITIONS.rstrip()}{_FEEDBACK_MANUAL}"
        )
        return total, (longitudinal, cascade), note, None
    factor = 2.0 * harmonic / static
    note += (
        f"With the stated eps_zz(0) = {static!r} the factor is {factor:.6g}: the "
        "rectified part is that many times the longitudinal part.\n"
        f"{_RECTIFIED_CONDITIONS.rstrip()}{_FEEDBACK_MANUAL}"
    )
    return total, (longitudinal, cascade), note, factor


def _least_birefringence(spec: CrystalSpec, grid: TimeGrid) -> float:
    """Return the least principal-index difference over the band samples.

    The pairs are those the degeneracy check compares: a uniaxial crystal's axes 1
    and 2 share one model, a symmetry rather than a crossing, and are left out.
    """
    band = _band_samples(grid, spec.thresholds.n_band_samples)
    index = np.sqrt(spec.medium.principal_permittivity(band))
    pairs = [(0, 1), (0, 2), (1, 2)]
    if spec.medium.optic_class == "uniaxial":
        pairs.remove((0, 1))
    return float(min(np.min(np.abs(index[:, a] - index[:, b])) for a, b in pairs))


def _construction_summary(spec: CrystalSpec, grid: TimeGrid) -> str:
    """Return the line logged at construction: the feedback, the cone, the clearance."""
    index, _, _, _ = _feedback(spec, grid, None)
    cone = cone_report(
        spec.medium, spec.orientation, grid, spec.space, thresholds=spec.thresholds
    )
    wavelength = engineering(grid.reference_wavelength, "m")
    return (
        f"omitted 2 omega self-phase index {_feedback_text(index)} (slow, fast; "
        f"longitudinal feedback plus backward-harmonic cascade at normal incidence, at "
        f"{wavelength}: an estimate, not an error bar; see the report's note), "
        f"degeneracy cone {_angle(cone.cone)}, least "
        f"optic-axis clearance {_angle(_least_clearance(cone))} after angular_margin "
        f"{spec.thresholds.angular_margin!r} rad"
    )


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
        defaulted controller, a multistep integrator (which no backend runs on the
        route; the remedy names ``RungeKutta()`` and ``LowStorageRungeKutta()``), a
        start-up rule (``auto_init``) asked beside a stated ``dz_init``, a boundary
        check that asks for a transverse edge (``transverse_budget``), or a setting
        the crystal route does not take away from its default.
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
    if isinstance(settings.integrator, Multistep) and settings.integrator_named:
        # An integrator left unnamed resolves to the crystal row's Runge-Kutta.
        _refuse_multistep(settings)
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
            "reads each column's cycle-averaged power, summed over the transverse "
            "wavevectors, which has no edge in node space, so it watches the time "
            "window's edges only (SEP 8 section 6.5 asks for both; Part II records "
            "the reduction): leave transverse_budget None"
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


def resolved_backend(settings: SimulationSettings, grid: object) -> str:
    """Return the backend a crystal run uses, or refuse by name what native lacks.

    The route's policy for its backend, in one place. :func:`refuse_settings` first,
    so that what the route refuses on every backend (settings of another route, a
    multistep integrator, a setting it does not take) is named as the route names it;
    then :func:`native_refusal`. A named backend is returned as named, once the
    native backend, if it is the one named, is known to run the run. A backend left at
    ``"auto"``, which
    :class:`~solprop.driver.settings.SimulationSettings` resolves to ``"native"``
    (:func:`~solprop.backends.registry.resolve_name`, which refuses where native is
    not installed), is ``"native"`` when the native backend runs the run, and
    otherwise a refusal naming what it lacks and ``backend='numpy_ref'`` as the
    remedy: never a fallback to the reference. Read by :func:`from_crystal` on the
    settings as given, so that ``stats=None`` is still the default statistics, and
    by :func:`adopted_settings` on settings assigned to a crystal simulation; both
    run the backend it returns.

    Parameters
    ----------
    settings : SimulationSettings
        The settings as given or assigned.
    grid : object
        The run's time grid.

    Returns
    -------
    str
        The backend the run uses: the settings' own today, since nothing falls back.

    Raises
    ------
    DriverError
        As :func:`refuse_settings`; and with ``parameter="backend"``, the refusal
        :func:`native_refusal` returns.

    Examples
    --------
    >>> from solprop.driver import SimulationSettings
    >>> from solprop.driver.routes.crystal import resolved_backend
    >>> from solprop.stepper import PIController
    >>> resolved_backend(
    ...     SimulationSettings(
    ...         backend="numpy_ref", controller=PIController(rtol=1e-6, atol=0.0)),
    ...     None)
    'numpy_ref'
    """
    refuse_settings(settings)
    refusal = native_refusal(settings, grid)
    if refusal is None:
        return settings.backend
    # A refusal under "auto" too, never a fallback. A fallback would return another
    # name here for settings left at "auto" (not settings.backend_named), and the
    # callers would run it (_with_resolved_backend).
    raise DriverError(refusal, parameter="backend")


def _with_resolved_backend(
    settings: SimulationSettings, grid: object
) -> SimulationSettings:
    """Return `settings` with the backend :func:`resolved_backend` returns.

    The settings themselves while it is theirs, as it is unless the policy changes; a
    copy given the other name otherwise.
    """
    backend = resolved_backend(settings, grid)
    if backend == settings.backend:
        return settings
    return dataclasses.replace(settings, backend=backend)


def native_refusal(settings: SimulationSettings, grid: object) -> str | None:
    """Return why solprop-native does not run this crystal run, or None.

    The native backend runs a field grid with any statistics of the route
    (:data:`~solprop.stats.catalogue.CRYSTAL_STATISTICS`) and any warning level,
    under ``RungeKutta()`` or ``LowStorageRungeKutta()`` and any controller,
    weighted or not. What the route refuses on every backend (settings of another
    route, dense output, a step lattice, a transverse edge, a multistep integrator)
    is left to :func:`refuse_settings`, which :func:`resolved_backend` reads first.
    A CUDA device build runs the route; any other device backend (HIP) is refused
    by name by the native backend itself, at the run's start.

    Parameters
    ----------
    settings : SimulationSettings
        The settings as given or assigned.
    grid : object
        The run's time grid.

    Returns
    -------
    str or None
        The refusal, naming what the native backend does not run and the remedy,
        ``backend='numpy_ref'``: for a named backend, with what native runs; for one
        left at ``"auto"``, saying that ``"auto"`` resolves to native. ``None`` for
        another backend or a run the native backend takes.

    Examples
    --------
    >>> from solprop.driver import SimulationSettings
    >>> from solprop.driver.routes.crystal import native_refusal
    >>> from solprop.grid import EnvelopeGrid
    >>> from solprop.stepper import PIController
    >>> grid = EnvelopeGrid.from_limits(1.0, 835e-9, (400e-9, 2e-6), 20e-12)
    >>> settings = SimulationSettings(
    ...     backend="native", controller=PIController(rtol=1e-6, atol=0.0))
    >>> native_refusal(settings, grid).split(". ")[0]
    "backend='native' does not run the crystal route on an EnvelopeGrid"
    """
    if settings.backend != "native":
        return None
    what = _native_lacks(grid)
    if what is None:
        return None
    if not settings.backend_named:
        return (
            "backend='auto' resolves to native, which does not run the crystal "
            f"route {what} (settings copied from ones left at 'auto' and given "
            "backend='native' read as left at 'auto'); for this run, give "
            "SimulationSettings(backend='numpy_ref')"
        )
    return (
        f"backend='native' does not run the crystal route {what}. The native "
        f"backend runs a FieldGrid with {_NATIVE_MARCHES} under "
        f"{_NATIVE_CONTROLLERS}, and every statistic of the route; for this run, give "
        "SimulationSettings(backend='numpy_ref')"
    )


def _native_lacks(grid: object) -> str | None:
    """Name what the native backend does not run on this route, or None."""
    if isinstance(grid, EnvelopeGrid):
        return "on an EnvelopeGrid"
    return None


def _refuse_multistep(settings: SimulationSettings) -> None:
    """Refuse the multistep integrator, which no backend runs on a crystal.

    The remedy names the marches every backend runs on the route.
    """
    del settings
    msg = (
        "the crystal route does not run a multistep integrator on any backend: give "
        "integrator=RungeKutta() or LowStorageRungeKutta()"
    )
    raise DriverError(msg, parameter="integrator")


_INPUT_TYPES: Final[tuple[tuple[str, type, str], ...]] = (
    ("medium", CrystalMedium, "a CrystalMedium"),
    ("orientation", CrystalOrientation, "a CrystalOrientation"),
    ("thresholds", CrystalThresholds, "a CrystalThresholds, every threshold stated"),
    ("settings", SimulationSettings, "a SimulationSettings with a stated controller"),
)
"""The inputs of ``Simulation.from_crystal`` refused by type, with what each takes."""


def _refuse_input_types(given: Mapping[str, object], frame: object) -> None:
    """Refuse an input of the wrong type by name, before any of it is read."""
    for name, kind, expected in _INPUT_TYPES:
        value = given[name]
        if not isinstance(value, kind):
            msg = f"{name} must be {expected}, got {type(value).__name__}: {value!r}"
            raise DriverError(msg, parameter=name)
    if frame is not None and not isinstance(frame, CrystalFrame):
        msg = (
            "frame must be a CrystalFrame (CrystalFrame.branch(...) or "
            f"CrystalFrame.direct(...)) or None, got {type(frame).__name__}: "
            f"{frame!r}"
        )
        raise DriverError(msg, parameter="frame")


def _refuse_inputs(
    grid: object,
    space: object,
    launch: object,
    spatial_absorber: object,
) -> None:
    """Refuse a grid, a launch or a boundary of a type the crystal route cannot take.

    By type alone, before anything reads them: the annotations do not stop a radial
    grid at run time. The rules on what the grids hold are :func:`_refuse_support`'s.
    """
    if not isinstance(space, PlaneWaveGrid | FreeGrid):
        msg = (
            "space must be a PlaneWaveGrid, LineGrid or FreeGrid on the crystal route, "
            f"got {type(space).__name__}"
        )
        raise DriverError(msg, parameter="space")
    if not isinstance(grid, FieldGrid | EnvelopeGrid):
        msg = (
            "the crystal route runs on a FieldGrid or an EnvelopeGrid, got "
            f"{type(grid).__name__}"
        )
        raise DriverError(msg, parameter="grid")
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


def _refuse_support(
    grid: TimeGrid, medium: CrystalMedium, thresholds: CrystalThresholds
) -> None:
    """Refuse a grid or a product margin the crystal route's products cannot run on.

    On a field grid, with a nonzero ``chi3``: the Kerr term's rules
    (:func:`~solprop.translate.crystal_assembly.kerr_support_refusal`). On an envelope
    grid, the moved one: a temporal collar narrower than the qualified one
    (:func:`~solprop.translate.crystal_envelope.collar_qualifies`), then the product
    margin and the temporal rules of
    :func:`~solprop.translate.crystal_envelope.envelope_support_refusal`.
    """
    if isinstance(grid, EnvelopeGrid):
        if not collar_qualifies(grid):
            window = grid.n_to * grid.dt_fine
            collar = (
                "the envelope grid's time window is periodic (collar_fraction=0) and "
                "has no temporal collar"
                if grid.periodic
                else "the envelope grid's temporal collar is "
                f"{grid.t_collar.width_low!r} s wide below the window and "
                f"{grid.t_collar.width_high!r} s above it"
            )
            msg = (
                f"{collar}, in a window n_to dt_fine = "
                f"{window!r} s: the crystal route on an envelope grid needs each side "
                f"at least {QUALIFIED_COLLAR_FRACTION:g} of the window, "
                f"{QUALIFIED_COLLAR_FRACTION * window!r} s, the collar its products "
                "were measured with (SEP 8 section 4.9; Part II, Phase 0 report, "
                "measurement 3); build the grid with the default collar_fraction"
            )
            raise DriverError(msg, parameter="grid")
        reason = envelope_support_refusal(grid, medium.chi3, thresholds.product_margin)
    else:
        assert isinstance(grid, FieldGrid)  # _refuse_inputs refused the rest
        reason = kerr_support_refusal(grid, medium.chi3, thresholds.product_margin)
    if reason is not None:
        # The temporal rule's remedy is the grid, the one-half rule's the margin.
        temporal = reason.startswith("insufficient temporal product support")
        raise DriverError(reason, parameter="grid" if temporal else "thresholds")


def _check_budget(launch_budget: object) -> None:
    """Refuse a launch budget the launch's realisation would refuse, by name."""
    reason = launch_budget_refusal(launch_budget)
    if reason is not None:
        raise DriverError(reason, parameter="launch_budget")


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
    requested: EnvelopeGrid | None = None,
) -> SimulationSettings:
    """Resolve settings for a crystal run, at construction or assigned later.

    In order: :func:`refuse_settings` on the settings as given; the statistics,
    ``default_spec("crystal")`` when they name none; the boundary keywords (an
    ``absorber=False`` in the settings, outside the field's type, is refused); the
    default collars and the route's row; the adoption over ``[0, grid.length]``,
    with ``auto_init`` cleared, since the crystal translation has no start-up rule
    and starts at ``dz_init`` (the default first step when it was ``None``); then
    :func:`refuse_settings` again, on what a keyword added (a boundary check asking
    for a transverse edge), and the plane wave's refusal of a spatial absorber; on an
    envelope grid, last, an absorber built on the requested grid rebuilt on the moved
    one (below), then its own refusals and reductions, below.
    Settings already resolved are returned as they are, so settings assigned to a
    crystal simulation give the same simulation, record and run as the same
    settings passed to the constructor.

    On an envelope grid the statistics named by default are ``energy``,
    ``branch_energy``, ``mask_shares`` and ``product_margin_share``:
    ``default_spec("crystal")`` less those the route refuses there
    (:data:`~solprop.stats.catalogue.CRYSTAL_ENVELOPE_REFUSED`); an explicit one the
    route refuses is refused by name; the default boundary check (equal to
    :data:`~solprop.monitor.DEFAULT_BOUNDARY_CHECK`) is dropped, the run having no
    boundary monitor there, and any other is refused; and a temporal absorber is
    required.

    An absorber given explicitly, in the settings or as the keyword, is kept as it
    is when the carrier did not move. When it moved, an absorber whose collar (its
    spectral rate less a user's share, at the length that fits it) is the moved
    grid's is kept; one that :func:`solprop.boundaries.absorber` or
    :func:`solprop.boundaries.no_absorber` built on the requested grid, or a collar
    scaled from one, is rebuilt on the moved grid at that length, so that its
    spectral rate is the one it would have there, its temporal rates kept with the
    time axes; any other, a :func:`solprop.boundaries.custom_absorber` on the
    requested grid among them, is refused, since a spectral rate is given per bin
    of the grid it was built on.

    Parameters
    ----------
    settings : SimulationSettings
        The settings as given.
    grid : solprop.grid.TimeGrid
        The run's time grid (on an envelope grid, the moved one), which sizes the
        default collar and the run's length.
    space : solprop.grid.PlaneWaveGrid, LineGrid or FreeGrid
        The transverse grid.
    absorber, absorber_scheme, boundary_check, spatial_absorber : optional
        As :meth:`~solprop.driver.settings.SimulationSettings.with_boundaries`.
    requested : solprop.grid.EnvelopeGrid or None, optional
        The envelope grid as requested, which `grid` was moved from; ``None`` on a
        field grid.

    Returns
    -------
    SimulationSettings
        The settings the run is translated with.

    Raises
    ------
    DriverError
        As :func:`refuse_settings`, for ``absorber=False`` in the settings, or for a
        spatial absorber on the plane wave; on an envelope grid, for a statistic the
        route refuses there, a run without a temporal absorber, a boundary check
        other than the default, or an absorber that cannot be rebuilt on the moved
        grid.
    """
    refuse_settings(settings)
    if settings.absorber is False:
        # The field holds an Absorber or None; False there is not a supported value
        # on any route, and the crystal route does not make it one.
        msg = (
            "SimulationSettings.absorber takes an Absorber or None, got False: to run "
            "without the temporal collar, pass absorber=False to "
            "Simulation.from_crystal"
        )
        raise DriverError(msg, parameter="absorber")
    if settings.stats is None:
        settings = dataclasses.replace(settings, stats=_default_statistics(grid))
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
    if isinstance(grid, EnvelopeGrid):
        if requested is not None and settings.absorber is not None:
            moved = _moved_absorber(settings.absorber, requested, grid)
            if moved is not settings.absorber:
                settings = dataclasses.replace(settings, absorber=moved)
        return _envelope_settings(settings, grid, space)
    return settings


def _grid_spectral_rate(grid: TimeGrid, reference_length: float) -> np.ndarray:
    """Return the spectral rate :func:`solprop.boundaries.absorber` builds on a grid."""
    rate = collar_rate(grid.omega_window, reference_length)
    rate[~grid.active_mask] = 0.0
    return rate


_COLLAR_ROUNDING = 8 * np.finfo(np.float64).eps
"""The rounding a collar's rate is matched to, relative to the absorber's total rate.

A user's share is added to the collar's rate, and subtracting it again loses about
one rounding of the sum, which at the collar's inner edge is many times the collar's
own rate there: the bound follows the sum, not the collar."""


def _collar_length(boundary: Absorber, grid: TimeGrid) -> float | None:
    """Return the length at which an absorber's spectral part is a grid's own collar.

    Its band mask is the grid's active mask, and its spectral rate, less a user's
    share, is :func:`solprop.boundaries.absorber`'s on the grid at some reference
    length, within a rounding of the total rate; ``0.0`` stands for no collar at all
    (a zero rate), and ``None`` for no match. A collar's rate is ``1/L`` times one
    profile, its cap included, so the length is fitted, not read: a collar scaled by
    hand, or one whose stored reference length a user's rate raised
    (:func:`solprop.boundaries.custom_absorber`), is matched too. A stored length
    that matches is preferred, so that a rebuild is exact.
    """
    mask = boundary.band_mask
    if mask.shape != grid.active_mask.shape or not np.array_equal(
        mask, grid.active_mask
    ):
        return None
    total = boundary.spectral_rate
    rate = total if boundary.user_rate is None else total - boundary.user_rate
    bound = _COLLAR_ROUNDING * total
    if np.all(np.abs(rate) <= bound):
        return 0.0
    profile = _grid_spectral_rate(grid, 1.0)
    fitted = float(np.max(profile) / np.max(rate))
    for length in (boundary.reference_length, boundary.in_stage_length, fitted):
        if np.all(np.abs(rate - profile / length) <= bound):
            return length
    return None


def _moved_absorber(
    boundary: Absorber, requested: EnvelopeGrid, grid: EnvelopeGrid
) -> Absorber:
    """Return an absorber on the moved grid: as given, rebuilt, or refused by name.

    The move keeps the time axes
    (:func:`~solprop.translate.crystal_envelope.moved_grid`), so the temporal rates
    hold as given; the spectral rate is per frequency bin, and bin ``k`` of the moved
    grid is not bin ``k`` of the requested one. Copied by index, a bin that enters
    the active band would stay undamped, and the rest of the collar would be shifted
    by the move. So after a move an absorber is kept only when its collar is the
    moved grid's, rebuilt at its own length when it is the requested grid's and
    carries no user's rate, and refused otherwise.
    """
    if grid is requested or _collar_length(boundary, grid) is not None:
        return boundary
    length = _collar_length(boundary, requested)
    if length is not None and boundary.user_rate is None:
        rate = (
            _grid_spectral_rate(grid, length)
            if length > 0.0
            else np.zeros(grid.n_omega)
        )
        return dataclasses.replace(
            boundary, spectral_rate=rate, band_mask=grid.active_mask
        )
    if length is None and np.array_equal(boundary.band_mask, grid.active_mask):
        msg = (
            "the absorber's spectral rate is not a collar of this run's grid, nor a "
            "collar plus a custom_absorber's rate: on an envelope grid the carrier "
            "moves onto the frequency lattice, by "
            f"{(grid.omega0 - requested.omega0) / grid.d_omega:+.4f} of a bin, and a "
            "rate of no known shape cannot be told apart from one built per bin of "
            "the requested grid. Give a rate of your own with custom_absorber on the "
            "moved grid: custom_absorber(moved_grid(grid), rate, collar=...), with "
            "moved_grid from solprop.translate.crystal_envelope (the simulation's "
            "grid) and the collar absorber(moved_grid(grid)), or one with its "
            "spectral rate set to zero"
        )
        raise DriverError(msg, parameter="absorber")
    msg = (
        "the absorber's spectral rate is not this run's grid's: on an envelope grid "
        "the carrier moves onto the frequency lattice, by "
        f"{(grid.omega0 - requested.omega0) / grid.d_omega:+.4f} of a bin, and the "
        "run is built on the moved grid. A collar that solprop.boundaries.absorber "
        "or no_absorber built on the requested grid, or one scaled from it, is "
        "rebuilt there at its own strength; a custom_absorber's rate, or any other "
        "spectral rate, is given per bin of the grid it was built on. Build it on the "
        "moved grid, solprop.translate.crystal_envelope.moved_grid(grid) (the "
        "simulation's grid)"
    )
    raise DriverError(msg, parameter="absorber")


_ENVELOPE_STATISTICS: Final = tuple(
    name
    for name in default_spec("crystal").names
    if name not in CRYSTAL_ENVELOPE_REFUSED
)
"""The statistics a crystal run on an envelope grid records when its settings name none.

``default_spec("crystal")`` less the statistics an envelope grid refuses
(:data:`~solprop.stats.catalogue.CRYSTAL_ENVELOPE_REFUSED`): the peak power and the
absorbed power and energy."""


def _default_statistics(grid: TimeGrid) -> StatsSpec:
    """Return the statistics of a crystal run whose settings name none, by grid kind."""
    if isinstance(grid, EnvelopeGrid):
        return StatsSpec(names=_ENVELOPE_STATISTICS)
    return default_spec("crystal")


def _takes_defaults(stats: StatsSpec | None, grid: TimeGrid) -> bool:
    """Return whether `stats` asks for exactly the default statistics on `grid`.

    Field by field, since a :class:`~solprop.stats.StatsSpec` compares by identity.
    """
    default = _default_statistics(grid)
    return (
        stats is not None
        and stats.names == default.names
        and stats.periodic == default.periodic
        and stats.period == default.period
        and stats.apertures is None
        and stats.energy_windows.size == 0
        and stats.spectral_regions.size == 0
    )


def _statistics_kind(
    space: PlaneWaveGrid | LineGrid | FreeGrid,
) -> Literal["plane_wave", "line", "cartesian"]:
    """Return the crystal kind a transverse grid makes, as the statistics name it."""
    if isinstance(space, PlaneWaveGrid):
        return "plane_wave"
    return "line" if isinstance(space, LineGrid) else "cartesian"


def _refuse_narrow_collar(grid: EnvelopeGrid) -> None:
    """Refuse an envelope grid on which no temporal absorber can be built.

    :func:`solprop.boundaries.absorber`'s own test of the collar's edges, so that the
    two agree; on such a grid the default absorber is spectral-only.
    """
    try:
        default_absorber(grid)
    except GridError as error:
        msg = (
            "the crystal route on an envelope grid needs a temporal absorber in its "
            "temporal collar (SEP 8 section 4.9), and this grid's collar is too "
            f"narrow to hold one: {error}. Build the grid with a longer time window "
            f"(trange), so that each edge of its temporal collar spans at least "
            f"{MIN_COLLAR_SAMPLES} coarse samples of dt = {grid.dt!r} s"
        )
        raise DriverError(msg, parameter="grid") from error


def _envelope_settings(
    settings: SimulationSettings,
    grid: EnvelopeGrid,
    space: PlaneWaveGrid | LineGrid | FreeGrid,
) -> SimulationSettings:
    """Refuse or reduce resolved settings an envelope grid's crystal run cannot take.

    On resolved settings, so that settings assigned later take the same path: a
    statistic the route refuses on an envelope grid, named
    (:func:`~solprop.stats.catalogue.crystal_refusal`); no temporal absorber
    (``absorber=False``, or an absorber with no temporal rate), which the envelope
    products need (SEP 8 section 4.9), refused by the grid when its temporal collar is
    too narrow to hold one (the default absorber is then spectral-only); the default
    boundary check, which the run
    drops, since the crystal route runs no boundary monitor on an envelope grid; any
    other boundary check, refused by name.
    """
    stats = cast("StatsSpec", settings.stats)
    refusal = crystal_refusal(
        [*stats.names, *stats.periodic], _statistics_kind(space), "envelope"
    )
    if refusal is not None:
        raise DriverError(refusal, parameter="stats")
    if temporal_rates(settings.absorber)[0] is None:
        _refuse_narrow_collar(grid)
        msg = (
            "the crystal route on an envelope grid needs a temporal absorber in its "
            "temporal collar, the absorber its products were measured with (SEP 8 "
            "section 4.9); absorber=False, or an absorber whose temporal rates are "
            "all zero, leaves none: leave absorber at its default, or pass "
            "solprop.boundaries.absorber(grid)"
        )
        raise DriverError(msg, parameter="absorber")
    check = settings.boundary_check
    if check == DEFAULT_BOUNDARY_CHECK:
        return dataclasses.replace(settings, boundary_check=None)
    if check is not None:
        msg = (
            f"boundary_check = {check!r} asks for the boundary monitor, which the "
            "crystal route does not run on an envelope grid: leave boundary_check at "
            "its default, which an envelope run drops, or give None"
        )
        raise DriverError(msg, parameter="boundary_check")
    return settings


def _refuse_requested_grid(spec: CrystalSpec, grid: TimeGrid) -> None:
    """Refuse a spec whose requested grid is not the one `grid` was moved from.

    The run's envelope grid must be
    :func:`~solprop.translate.crystal_envelope.moved_grid` of the requested one, field
    by field: the record and the report read the carrier's shift (at most half a bin)
    from the pair, so another grid would be recorded as a move it never made.
    """
    requested = spec.requested_grid
    if requested is None:
        return
    if isinstance(grid, EnvelopeGrid):
        differences = _grid_differences(moved_grid(requested), grid)
        if not differences:
            return
        reason = (
            "the requested grid, moved, and the run's grid differ in: "
            f"{'; '.join(differences)}"
        )
    else:
        reason = "a field grid is never moved"
    msg = (
        f"the crystal's requested_grid, at {requested.reference_wavelength!r} m, is "
        f"not the grid this {type(grid).__name__} at {grid.reference_wavelength!r} m "
        "was moved from onto the frequency lattice (SEP 8 section 5.5). "
        f"{reason[0].upper()}{reason[1:]}. Build the run with Simulation.from_crystal, "
        "which keeps the pair"
    )
    raise DriverError(msg, parameter="crystal")


def _grid_differences(moved: EnvelopeGrid, grid: EnvelopeGrid) -> list[str]:
    """Name each field in which two grids differ, with the two values.

    An array by its first differing sample (or its two shapes), anything else by
    its two values; empty when the grids agree in every field.
    """
    differences = []
    for one in dataclasses.fields(grid):
        first, second = getattr(moved, one.name), getattr(grid, one.name)
        if _same_setting(first, second):
            continue
        if isinstance(first, np.ndarray) and isinstance(second, np.ndarray):
            if first.shape != second.shape:
                text = f"shape {first.shape} against {second.shape}"
            else:
                index = int(np.flatnonzero(first != second)[0])
                text = (
                    f"sample {index}: {float(first.flat[index])!r} against "
                    f"{float(second.flat[index])!r}"
                )
        else:
            text = f"{first!r} against {second!r}"
        differences.append(f"{one.name}, {text}")
    return differences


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
        The simulation's time grid (on an envelope grid, the moved one).

    Returns
    -------
    tuple of SimulationSettings and CrystalSpec
        The settings as :func:`resolved_settings` resolves them, and the crystal,
        itself unless the settings' spatial absorber resolves to another transverse
        boundary, which a copy then holds.

    Raises
    ------
    DriverError
        As :func:`resolved_backend` and :func:`resolved_settings`; if the crystal's
        requested grid is not the one `grid` was moved from, naming both reference
        wavelengths; or if the settings' lower bound on held memory (their backend's
        and integrator's) exceeds the memory limit construction read, as
        construction refuses it.
    """
    _refuse_requested_grid(spec, grid)
    settings = _with_resolved_backend(settings, grid)
    settings = resolved_settings(
        settings, grid, spec.space, requested=spec.requested_grid
    )
    # The bound moves with the backend and the integrator: compared again with the
    # limit construction read, so that the report never prints a bound above it.
    if spec.memory_limit is not None:
        _refuse_memory(
            spec.space,
            grid,
            settings,
            spec.memory_limit,
            assigned=True,
        )
    boundary = _transverse_boundary(spec.space, settings)
    if _same_setting(spec.spatial_absorber, boundary):
        return settings, spec
    return settings, dataclasses.replace(spec, spatial_absorber=boundary)


def from_crystal(  # noqa: PLR0917 - called positionally, as the constructor is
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
    launch_budget: float = 0.0,
    frame: CrystalFrame | None = None,
    absorber: Absorber | Literal[False] | None = None,
    absorber_scheme: AbsorberScheme | None = None,
    spatial_absorber: SpatialAbsorber | Literal[False] | None = None,
    boundary_check: BoundaryCheck | None = DEFAULT_BOUNDARY_CHECK,
) -> "Simulation":
    """Build a χ⁽²⁾ crystal run on a plane wave, a line or a Cartesian grid (SEP 8).

    Each transverse-spectral sample carries two forward branch amplitudes,
    equal-flux V/m, slow branch first. The transverse grid sets the measure of every
    energy: J/m^2 on a :class:`~solprop.grid.PlaneWaveGrid`, J/m (per metre of y) on
    a :class:`~solprop.grid.LineGrid`, J on a :class:`~solprop.grid.FreeGrid`. No
    threshold has a default (SEP 8 Appendix E). An optic axis inside the degeneracy
    cone, or nearer it than the angular margin, is refused, naming the cutoff
    fraction or spacing that would clear it. Construction builds the branch tables.

    Parameters
    ----------
    cls : type
        :class:`~solprop.driver.simulation.Simulation`, or a subclass: the class
        the method is called on.
    grid : solprop.grid.FieldGrid or EnvelopeGrid
        An envelope grid needs collars of 0.1 of the window, a temporal absorber and
        a fine grid wide enough for the quadratic products: the default ``ffac`` of 4
        where that suffices, else ``thg=True`` or the larger ``ffac`` the refusal
        names. Its carrier moves at most half a bin onto
        the lattice (``crystal_report()``, the file's ``/crystal/carrier``); its
        defaults drop ``peak_power_total`` and the absorbed power and energy; no
        boundary monitor runs. A file's grid takes the frame at
        :func:`~solprop.processing.crystal.requested_frame_wavelength`.
    space : solprop.grid.PlaneWaveGrid, LineGrid or FreeGrid
        The transverse grid.
    medium, orientation : solprop.crystal.CrystalMedium, CrystalOrientation
        The crystal (a ``chi3`` adds the isotropic Kerr term) and its rotation.
    launch : solprop.crystal.CrystalLaunch
        Temporal pulses on the plane wave, spatial beams otherwise.
    thresholds : solprop.crystal.CrystalThresholds
        Every threshold of SEP 8 Appendix E.
    settings : SimulationSettings
        Required: a stated ``controller`` (SEP 8 Q9); the settings the route does
        not take left at their defaults. The backend left at ``"auto"`` resolves
        to ``"native"``, as on every route, and ``backend="native"`` runs a field
        grid with any statistics of the route and any ``mask_warning``, under
        ``RungeKutta()`` or ``LowStorageRungeKutta()`` and any controller,
        weighted or not; native, named or left at ``"auto"``, is refused by name
        for anything else (an envelope grid), with ``backend="numpy_ref"`` as the
        remedy and never a fallback
        (:func:`~solprop.driver.routes.crystal.resolved_backend`). A CUDA build
        runs the route; any other GPU build (HIP) is refused by name later, when
        the run starts and before any step. A resumed run
        that keeps ``absorbed_energy``, as the default statistics do, continues
        the account the file records on either backend, and is refused on both
        where the file records none.
    mask_warning : float or None
        Required (SEP 8 Appendix E, section 5.6): the in-band nonlinear
        polarisation's part off the mask over its part on it (``mask_shares[2]``)
        above which the run warns, finite and positive, or ``None``.
    launch_budget : float, optional
        The share of a member's in-band field norm, in ``[0, 1)``, that may lie off
        the mask or outside the product box, zeroed before the member is rescaled
        to its request; 0.0, the default, admits rounding only (as ``from_free``).
    frame : solprop.crystal.CrystalFrame or None, optional
        The moving frame. None takes the branch of a launch of one labelled member
        at the grid's requested reference wavelength. A labelled launch along a
        biaxial principal axis names its plane here (``plane_normal_axis``).
    absorber, absorber_scheme, spatial_absorber, boundary_check : optional
        As :meth:`~solprop.driver.settings.SimulationSettings.with_boundaries`;
        the plane wave takes no spatial absorber.

    Returns
    -------
    Simulation
        The run, its launch realised, not yet translated.

    Raises
    ------
    DriverError
        Before any table is built: the native backend, named or left at
        ``"auto"``, asked for what it does not run (named by
        :func:`~solprop.driver.routes.crystal.native_refusal`), a missing or
        defaulted controller, settings resolved for another route, a
        multistep integrator, a setting the route does not take (the polarisation
        taper among them), a boundary check asking for a transverse edge, a
        `medium`, `orientation`, `thresholds`, `settings` or `frame` of the wrong
        type, a plane-wave spatial absorber, a radial or planar grid, a missing
        frame, a bad `mask_warning` or `launch_budget`; with a nonzero ``chi3`` on a
        field grid, a fine Nyquist bin not above twice the highest active bin or a
        product margin of one half or more
        (:func:`~solprop.translate.crystal_assembly.kerr_support_refusal`); on an
        envelope grid, a temporal collar narrower than the qualified one or a periodic
        window, the
        temporal rules and the margin of
        :func:`~solprop.translate.crystal_envelope.envelope_support_refusal`, a
        statistic the route refuses there, no temporal absorber, or a boundary check
        other than the default
        (:func:`~solprop.driver.routes.crystal.resolved_settings`); a run whose
        lower bound on held memory exceeds the machine's memory limit, naming both
        and the sample count; then an optic axis inside the cone.
    BackendError
        As :func:`~solprop.backends.registry.device_build`: the memory check reads
        whether the installed native build runs on a device, so a native package that
        does not load is refused here, with the remedy.
    GridError
        As :func:`~solprop.translate.crystal_envelope.moved_grid`: an envelope grid
        whose carrier lies nearer lattice bin 0 than bin 1.
    TranslationError
        As :func:`~solprop.translate.crystal_launch.crystal_launch_state`: a member
        on the plane wave with no light on the mask, among others.
    CrystalError
        As :func:`~solprop.translate.crystal.branch_tiles`, but for an optic axis
        inside the cone, which is re-raised as a DriverError with its remedies.
    PulseError
        As :func:`~solprop.translate.crystal_launch.crystal_launch_state`: a tilt
        that reaches the grid's transverse band, or a member on a line or Cartesian
        grid with no light in the active band, among others.

    Notes
    -----
    In order: the refusals of a type; on an envelope grid, the move of its carrier to
    the nearest bin of the frequency lattice
    (:func:`~solprop.translate.crystal_envelope.moved_grid`, SEP 8 section 5.5; a
    carrier exactly half-way between two bins goes to the even one), the grid
    everything after is built on; the refusals of the grids' rules, before any
    table is built; the route's refusals of the settings as given
    (:func:`~solprop.driver.routes.crystal.refuse_settings`), then the backend
    (:func:`~solprop.driver.routes.crystal.resolved_backend`); the
    settings as
    :func:`~solprop.driver.routes.crystal.resolved_settings` resolves them; the
    frame, defaulted to the launch's branch at the reference wavelength of the grid
    as given (before the move) for a launch of one labelled member; the memory
    check, which refuses a run whose lower bound on held memory, that of the
    resolved backend and the settings' integrator
    (:func:`~solprop.crystal.memory.construction_memory`), exceeds the machine's limit,
    and is skipped when the limit is unknown (the query fails or returns 0 B or
    less), the spec keeping the limit or the reason; the launch's
    realisation, a refusal of an optic axis inside the degeneracy cone re-raised with
    :func:`~solprop.driver.routes.crystal.cone_report`'s numbers; and the
    simulation, whose spec keeps the branch tables of the realisation for its first
    translation.

    Examples
    --------
    A 1 J/m^2, 30 fs pulse on the ordinary branch of a plane wave:

    >>> import numpy as np
    >>> from solprop.crystal import (
    ...     CrystalLaunch, CrystalMedium, CrystalOrientation, CrystalThresholds)
    >>> from solprop.driver import Simulation, SimulationSettings
    >>> from solprop.grid import FieldGrid, PlaneWaveGrid
    >>> from solprop.physdata import SellmeierGlass
    >>> from solprop.pulses import GaussianPulse
    >>> from solprop.stepper import PIController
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
    >>> simulation = Simulation.from_crystal(
    ...     FieldGrid.from_limits(1e-4, 1030e-9, (5e-7, 2e-6), 1e-13),
    ...     PlaneWaveGrid(), medium, CrystalOrientation.from_wave_normal(0.4, 0.0),
    ...     CrystalLaunch.ordinary(
    ...         GaussianPulse(wavelength=1030e-9, fwhm=30e-15, energy=1.0)),
    ...     thresholds=thresholds,
    ...     settings=SimulationSettings(  # an illustrative tolerance
    ...         backend="numpy_ref", controller=PIController(rtol=1e-6, atol=0.0)),
    ...     mask_warning=1e-3)  # illustrative
    >>> simulation
    Simulation(FieldGrid(...), plane-wave crystal, responses=[], backend=numpy_ref)
    """
    _refuse_input_types(
        {
            "medium": medium,
            "orientation": orientation,
            "thresholds": thresholds,
            "settings": settings,
        },
        frame,
    )
    _refuse_inputs(grid, space, launch, spatial_absorber)
    # The run's grid: an envelope grid's carrier moved onto the frequency lattice
    # (SEP 8 section 5.5); every table, the launch and the simulation are built on it.
    # The default frame below reads the grid as given.
    requested = grid if isinstance(grid, EnvelopeGrid) else None
    if requested is not None:
        grid = moved_grid(requested)
    _refuse_support(grid, medium, thresholds)
    level = _checked_level(mask_warning)
    _check_budget(launch_budget)
    # On the settings as given, where stats=None still means the default statistics.
    settings = _with_resolved_backend(settings, grid)
    settings = resolved_settings(
        settings,
        grid,
        space,
        absorber=absorber,
        absorber_scheme=absorber_scheme,
        boundary_check=boundary_check,
        spatial_absorber=spatial_absorber,
        requested=requested,
    )
    if frame is None:
        # At the physical carrier, the requested one: a frame at the moved carrier
        # would delay every output by beta2 times the shift times the length.
        frame = _default_frame(launch, grid if requested is None else requested)
    memory_limit, memory_unknown = _check_memory(space, grid, settings=settings)
    inputs = _LaunchInputs(launch, grid, space, medium, orientation, frame, thresholds)
    state, tables = _realise(inputs, float(launch_budget))
    kind = crystal_kind_name(space)
    spec = CrystalSpec(
        space=space,
        medium=medium,
        orientation=orientation,
        frame=frame,
        thresholds=thresholds,
        launch=launch,
        spatial_absorber=_transverse_boundary(space, settings),
        launch_state=state,
        mask_warning=level,
        launch_budget=state.budget,
        handover=inputs.handover(tables),
        memory_limit=memory_limit,
        memory_unknown=memory_unknown,
        requested_grid=requested,
        realised_from=(state, *inputs, float(launch_budget), state.budget),
    )
    simulation = cls(
        grid,
        (),
        (),
        launch,
        settings=settings,
        configuration={
            "energy_unit": _ENERGY_UNITS[kind],
            "launch_budget": state.budget,
        },
        crystal=spec,
    )
    logger.info(
        "built a %s run of %d column(s): %s; the full report is "
        "Simulation.crystal_report()",
        kind,
        space.n_columns,
        _construction_summary(spec, grid),
    )
    return simulation


def crystal_translation(
    spec: CrystalSpec,
    grid: TimeGrid,
    field0: np.ndarray,
    settings: SimulationSettings,
) -> Translation:
    """Translate a crystal simulation: its settings mapped onto ``assemble_crystal``.

    Each setting the crystal translation takes is mapped as
    :meth:`~solprop.driver.simulation.Simulation.translate` maps it for
    :func:`~solprop.translate.assembly.assemble`: a ``RungeKutta()`` integrator as its
    tableau, any other as the integrator beside DOPRI5; the collar scheme resolved;
    the steps as adopted. The settings it does not take were refused when the
    simulation was built. The first call on a spec takes the branch tables its launch
    was realised on (the spec's ``handover``), and gives them back if it fails; a later
    call builds them again, and so does a spec copied with other inputs than those the
    tables were built from.

    Parameters
    ----------
    spec : CrystalSpec
        The crystal, its grids, frame, thresholds and resolved transverse boundary.
    grid : solprop.grid.TimeGrid
        The simulation's grid: a field grid, or an envelope grid with its carrier on
        the frequency lattice.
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
    # The first translation takes the tables the launch was realised on; any later
    # one (a pickled copy's, or a caller's own) builds them, as does a spec whose
    # inputs were replaced (dataclasses.replace shares the holder).
    handed = spec.handover.take(
        (
            spec.medium,
            spec.orientation,
            grid,
            spec.space,
            spec.frame,
            spec.thresholds,
        )
    )
    try:
        translation = _assembled(spec, grid, field0, settings, handed)
    except BaseException:
        spec.handover.give_back(handed)  # a retry takes them, rather than build them
        raise
    # The problem carries the tables, not the crystal its record states: remembered,
    # so that metadata_for without a record derives the one record() writes.
    _remember_crystal_record(translation.problem, functools.partial(record, spec))
    return translation


def _assembled(
    spec: CrystalSpec,
    grid: TimeGrid,
    field0: np.ndarray,
    settings: SimulationSettings,
    handed: tuple[BranchTables, tuple[object, ...]] | None,
) -> Translation:
    """Return :func:`crystal_translation`'s assembly, given the tables taken or none."""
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
        branches=None if handed is None else handed[0],
        branches_inputs=None if handed is None else handed[1],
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
        Its time grid: the estimate of the omitted ``2 omega`` self-phase (the
        longitudinal part plus the backward-harmonic cascade) is taken at its
        reference frequency. On an envelope grid, the moved one: the record's
        ``carrier`` group holds the carrier the spec's requested grid asked for,
        the one the run used, the shift between them and the used carrier's bin.

    Returns
    -------
    dict
        :func:`~solprop.driver.crystal_record.crystal_record`'s record.
    """
    tables = crystal_tables_of(problem.route)
    assert tables is not None  # a crystal simulation translates to the crystal route
    requested = spec.requested_grid
    carrier = None
    if requested is not None and isinstance(grid, EnvelopeGrid):
        carrier = {
            "requested_reference_wavelength": float(requested.reference_wavelength),
            "reference_wavelength": float(grid.reference_wavelength),
            "shift": float(grid.omega0 - requested.omega0),
            "bin": carrier_lattice(grid).bin,
        }
    return crystal_record(
        problem,
        tables,
        medium=spec.medium,
        orientation=spec.orientation,
        space=spec.space,
        feedback_omega=2.0 * math.pi * C / grid.reference_wavelength,
        mask_warning=spec.mask_warning,
        carrier=carrier,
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
                chi3=medium.chi3,
                chi3_source=medium.chi3_source,
            ),
        ),
        ("orientation", orientation_text(np.asarray(spec.orientation.rotation))),
        ("frame", repr(spec.frame)),
        *(
            ()
            if isinstance(spec.space, PlaneWaveGrid)
            else (("transverse boundary", _boundary_text(simulation)),)
        ),
        ("thresholds", thresholds_text(_threshold_values(spec.thresholds))),
        ("launch", launch_text(spec.launch, _ENERGY_UNITS[kind], spec.launch_budget)),
        ("mask warning", repr(spec.mask_warning)),
        ("noise", "none (SEP 8 refuses noise in a crystal)"),
        ("settings", str(simulation.settings)),
    ]
    return f"Simulation: {kind}", rows


def _boundary_text(simulation: "Simulation") -> str:
    """Return a line or Cartesian crystal's transverse boundary, as its summary says.

    The run summary's wording once the simulation is translated; before that, the
    same wording from the specification, a requested collar's rate and design check
    being what translation resolves.
    """
    spec = simulation.crystal
    assert spec is not None  # the caller dispatches on it
    problem = simulation._problem
    boundary = spec.spatial_absorber
    if problem is not None:
        text = _transverse_boundary_text(problem)
    elif boundary is None:
        text = "wall or wrap, no safety ramp"
    elif boundary.real_space:
        text = "requested collar, rate and design check at translation; safety ramp"
    else:
        text = "wall or wrap with the safety ramp"
    return (
        f"{text}; not watched (a crystal run's monitor watches the time window's "
        "edges only)"
    )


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
                chi3=cast("float | None", medium.get("chi3")),
                chi3_source=cast("str | None", medium.get("chi3_source")),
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
"""What a crystal run's summary says of its responses without a Kerr term."""

_KERR_RESPONSES: Final = (
    "χ⁽²⁾ of the crystal's d tensor; isotropic instantaneous Kerr term (an "
    "approximation); no Raman"
)
"""What a crystal run's summary says of its responses with a Kerr term."""


def responses_text(problem: PropagationProblem) -> str:
    """Return what a crystal run's summary says of its responses.

    Parameters
    ----------
    problem : solprop.translate.problem.PropagationProblem
        The translated crystal problem.

    Returns
    -------
    str
        :data:`RESPONSES` when the tables carry no Kerr term (``chi3`` of ``0.0``),
        and the χ⁽²⁾ term with the isotropic instantaneous Kerr term otherwise.
    """
    tables = crystal_tables_of(problem.route)
    assert tables is not None  # the summary calls this on a crystal run alone
    return RESPONSES if tables.chi3 == 0.0 else _KERR_RESPONSES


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
    *,
    chi3: float | None = None,
    chi3_source: str | None = None,
) -> str:
    """Return a crystal's description: its class, index models, tensor and Kerr term.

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
    chi3 : float or None, optional
        The coefficient of the isotropic, instantaneous Kerr term, m^2/V^2; ``None``
        or ``0.0`` (the default ``None``) for none, which adds nothing to the text.
    chi3_source : str or None, optional
        Where `chi3` comes from.

    Returns
    -------
    str
        For example ``"uniaxial crystal; principal indices constant (constant/1.66),
        ...; d tensor: a test tensor, largest |d_lab| 1 pm/V"``, followed with a Kerr
        term by ``"; isotropic instantaneous Kerr term (an approximation): chi3
        5e-22 m^2/V^2 (its source)"``.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.driver.routes.crystal import medium_text
    >>> text = medium_text("uniaxial", [("o", "a"), ("o", "a"), ("e", "b")], "model",
    ...                    np.full((3, 6), 2e-12))
    >>> text.split("; ")[1:]
    ['principal indices o (a), o (a), e (b)', 'd tensor: model, largest |d_lab| 2 pm/V']
    >>> kerr = medium_text("uniaxial", [("o", "a"), ("o", "a"), ("e", "b")], "model",
    ...                    np.full((3, 6), 2e-12), chi3=5e-22, chi3_source="a value")
    >>> kerr.split("; ")[-1]
    'isotropic instantaneous Kerr term (an approximation): chi3 5e-22 m^2/V^2 (a value)'
    """
    indices = ", ".join(f"{name} ({where})" for name, where in models)
    largest = float(np.max(np.abs(d_lab))) * 1e12
    text = (
        f"{optic_class} crystal; principal indices {indices}; d tensor: {source}, "
        f"largest |d_lab| {largest:.4g} pm/V"
    )
    if chi3 is None or chi3 == 0.0:
        return text
    return (
        f"{text}; isotropic instantaneous Kerr term (an approximation): chi3 "
        f"{chi3:.4g} m^2/V^2 ({chi3_source})"
    )


def orientation_text(rotation: np.ndarray) -> str:
    r"""Return an orientation as the wave-normal angles that build it.

    The inverse of :meth:`~solprop.crystal.medium.CrystalOrientation.from_wave_normal`:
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
        The launch budget in force, a share of a member's in-band field norm.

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
        f"{members}; energies read in {energy_unit}, each member rescaled to its "
        f"request; launch budget in force {budget!r} of a member's in-band field norm"
    )


def refuse_session_method(method: str) -> None:
    """Refuse a session method a crystal simulation does not offer.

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
        f"Simulation.{method} is not offered on the crystal route: "
        "build a new simulation with Simulation.from_crystal"
    )
    raise DriverError(msg)


class _LaunchInputs(NamedTuple):
    """What a crystal launch is realised from beside its budget."""

    launch: CrystalLaunch
    grid: TimeGrid
    space: PlaneWaveGrid | LineGrid | FreeGrid
    medium: CrystalMedium
    orientation: CrystalOrientation
    frame: CrystalFrame
    thresholds: CrystalThresholds

    def handover(self, tables: BranchTables) -> _TableHandover:
        """Return a holder of `tables`, with the six inputs they were built from."""
        return _TableHandover(
            tables,
            (
                self.medium,
                self.orientation,
                self.grid,
                self.space,
                self.frame,
                self.thresholds,
            ),
        )


def _realise(inputs: _LaunchInputs, budget: float) -> tuple[LaunchState, BranchTables]:
    """Realise a launch, read-only, with its tables; an axis in the cone explained.

    As :func:`~solprop.translate.crystal_launch.crystal_launch_state`, whose refusal
    of an optic axis inside the degeneracy cone is re-raised as a DriverError with
    :func:`cone_report`'s numbers.
    """
    launch, grid, space, medium, orientation, frame, thresholds = inputs
    try:
        realised, tables = crystal_launch_state(
            launch,
            grid,
            space,
            medium,
            orientation,
            frame=frame,
            thresholds=thresholds,
            launch_budget=budget,
        )
    except CrystalError as error:
        refusal = _cone_refusal(
            error, medium, orientation, grid, space, thresholds=thresholds
        )
        if refusal is None:
            raise
        raise refusal from error
    realised.state.setflags(write=False)
    return realised, tables


def realised(spec: CrystalSpec, grid: TimeGrid) -> CrystalSpec:
    """Return a specification whose launch is realised from its own fields.

    A specification is returned as it is when its `launch_state` was realised from
    its launch, space, medium, orientation, frame, thresholds and budget in force,
    the very objects it holds, and from `grid`
    (:attr:`CrystalSpec.realised_from`), as one built by
    :func:`from_crystal` and a copy that replaced none of these are. Otherwise the
    launch is realised again from them, as :func:`from_crystal` realises it, and a
    copy holding it and the tables it was realised on is returned: so a copy made
    with :func:`dataclasses.replace` that changed the medium launches as a fresh
    simulation of that medium does, on whichever branch the launch's labels name in
    it.

    Parameters
    ----------
    spec : CrystalSpec
        The simulation's crystal.
    grid : solprop.grid.TimeGrid
        The simulation's grid: on an envelope grid, the moved one.

    Returns
    -------
    CrystalSpec
        `spec`, or a copy with its launch realised again: its `launch_state`,
        `launch_budget` (the budget in force: the larger of the budget as stated
        and the grid's rounding share; the stated budget is the one `spec` was
        realised with, or its `launch_budget` when the copy replaced that),
        `handover` and `realised_from` replaced.

    Raises
    ------
    DriverError, TranslationError, CrystalError, PulseError
        As :func:`from_crystal`'s realisation of the launch.
    """
    inputs = _LaunchInputs(
        spec.launch,
        grid,
        spec.space,
        spec.medium,
        spec.orientation,
        spec.frame,
        spec.thresholds,
    )
    held = (spec.launch_state, *inputs)
    recorded = spec.realised_from
    known = len(recorded) == len(held) + 2
    kept = known and recorded[-1] == spec.launch_budget
    if kept and all(
        given is built for given, built in zip(held, recorded, strict=False)
    ):
        return spec
    # The budget as stated, as from_crystal took it, while the budget in force is the
    # one it resolved: on another grid the rounding share is that grid's own.
    stated = cast("float", recorded[-2]) if kept else float(spec.launch_budget)
    state, tables = _realise(inputs, stated)
    return dataclasses.replace(
        spec,
        launch_state=state,
        launch_budget=state.budget,
        handover=inputs.handover(tables),
        realised_from=(state, *inputs, stated, state.budget),
    )


def launch_identity(spec: CrystalSpec, grid: TimeGrid) -> dict[str, object]:
    """Return what a crystal run's resume key holds of its realised launch.

    Its exact inputs are keyed already (the launch as requested, the grid, the
    space, the medium, the orientation, the frame and the thresholds). Beside them
    the key holds the budget in force and the share of the launched energy on each
    forward branch, rounded to six decimal places: what tells a launch realised on
    one branch from one realised on the other (a medium whose ordinary wave is the
    fast branch rather than the slow one, say). The shares are rounded so that an
    eigensolver that rounds the last bit differently on another build still resumes,
    as the solver's other derived numbers are stored but not keyed.

    Parameters
    ----------
    spec : CrystalSpec
        The simulation's crystal.
    grid : solprop.grid.TimeGrid
        The simulation's grid.

    Returns
    -------
    dict
        ``budget``, the budget in force (a float), and ``branch_shares``, the slow
        and the fast branch's share of ``sum_c w_c sum_b w_b |a|^2`` (``w_c`` the
        column weights, ``w_b`` the grid's energy weights), each rounded to six
        decimal places; ``[0.0, 0.0]`` for a launch with no energy.
    """
    state = spec.launch_state.state
    columns = np.asarray(spec.space.spectral_weights, dtype=np.float64)
    weights = fourier.energy_weights(grid.n_omega, grid.dt, kind=grid.kind)
    energy = np.einsum("c,cjb,b->j", columns, np.abs(state) ** 2, weights)
    total = float(np.sum(energy))
    shares = [0.0, 0.0] if total == 0.0 else [float(e) / total for e in energy]
    return {
        "budget": float(spec.launch_state.budget),
        "branch_shares": [round(share, 6) for share in shares],
    }


def check_crystal(
    crystal: CrystalSpec | None,
    initial: object,
    transverse: object,
    **given: bool,
) -> CrystalSpec | None:
    """Refuse a simulation that mixes the crystal route's inputs with others'.

    A crystal simulation takes its physics from its spec and its input from the
    spec's launch; a :class:`~solprop.crystal.launch.CrystalLaunch` and a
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
