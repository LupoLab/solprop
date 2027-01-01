# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

r"""Assemble a validated kernel problem of a χ⁽²⁾ crystal (SEP 8 sections 5.5, 6.4-6.8).

:func:`assemble_crystal` is the crystal route's translation entry point, beside
:func:`~solprop.translate.assembly.assemble`, which is built around scalar media. It
runs on a field grid or on an envelope grid whose carrier sits on the frequency
lattice (:mod:`~solprop.translate.crystal_envelope`, SEP 8 section 4.9). It
builds the branch tables (:func:`~solprop.translate.crystal.branch_tiles`), the dense
linear operator and the constant prefactor, the transform of the plane wave, the line
or the Cartesian grid, the compiled responses (none but the crystal's own prefactor)
and the step limits, and returns the validated
:class:`~solprop.translate.problem.Translation`. A crystal problem is never built
without :func:`~solprop.translate.problem.validate_run`.

Conventions (SI units throughout; ``docs/dev/conventions.md``):

- Interface (optics) convention: spectra :math:`\int E e^{+i\omega t}dt`, plane waves
  :math:`e^{i(\mathbf k\cdot\mathbf r-\omega t)}`, :math:`\mathbf q=(k_x,k_y)`
  physical. Kernel (internal FFT) convention: forward transforms unscaled, the inverse
  divides by ``n``.
- Columns are ``c = i_x + n_x i_y``, ``x`` fastest, on the stored transverse axes
  ``space.k_x`` and ``space.k_y`` in unshifted ``2 pi fftfreq`` order. Column ``c``
  is solved at ``q_c = 0.0 - k^(s)_c``, with no negative zero (section 6.4).
- The field map is :math:`F_E^{\rm int}(\omega,k^{(s)})=F_E(\omega,\mathbf q)`, real.
  The kernel's source of branch ``j`` is ``-i omega crop / (2 eps0 c)`` times
  :math:`\sum_k F^{\rm int}_{E,kj}\tilde P_k`.
- Amplitudes are equal-flux, in V/m: the energy is ``eps0 c / 2 sum_j |a_j|^2``
  times the column weight times the temporal measure, in J/m^2 on the plane wave
  (its energies are fluences), J/m on a line and J on a Cartesian grid.
- ``n_pol = 2``: branch 0 is the slow one (the larger ``k_z``), signed by
  :data:`~solprop.crystal.gauge.GAUGE_RULE`.
- Power rates (the transverse ramp, the spectral absorber) enter the operator halved;
  the evanescent cap is a field rate and enters whole.
"""

import logging
import math
from collections.abc import Sequence
from dataclasses import replace
from typing import Final, TypedDict

import numpy as np
from jaxtyping import Bool, Complex

from solprop._ownership import hold
from solprop._process import host_blas
from solprop.boundaries import Absorber, SplitCrossing
from solprop.constants import C
from solprop.crystal import (
    GAUGE_RULE,
    CrystalFrame,
    CrystalMedium,
    CrystalOrientation,
    CrystalThresholds,
    frame_group_delay,
)
from solprop.crystal.thresholds import CUBIC_PRODUCT_LIMIT
from solprop.exceptions import TranslationError
from solprop.grid import (
    EnvelopeGrid,
    FieldGrid,
    FreeGrid,
    LineGrid,
    PlaneWaveGrid,
    TimeGrid,
)
from solprop.linear import Frame
from solprop.spatial import EVANESCENT_RATE, SpatialDispersion, SpatialMedium
from solprop.spatial_absorber import SpatialAbsorber, SpatialAbsorberDesign
from solprop.stats import StatsSpec
from solprop.stepper.controller import PIController, default_dz_min
from solprop.stepper.low_storage import LowStorageRungeKutta
from solprop.stepper.multistep import Multistep
from solprop.stepper.schedule import FixedSchedule
from solprop.stepper.settings import PropagatorMode, StepperSettings
from solprop.stepper.tableau import DOPRI5, Tableau
from solprop.translate.assembly import (
    _crossing_clamped,
    _split_clamped,
    _stepper_settings,
)
from solprop.translate.crystal import (
    BranchTables,
    branch_tiles,
    crystal_columns,
    crystal_operator,
    crystal_prefactor,
    product_box,
)
from solprop.translate.crystal_envelope import (
    QUALIFIED_COLLAR_FRACTION,
    carrier_lattice,
    carrier_samples,
    collar_qualifies,
    envelope_support_refusal,
    kerr_harmonics_on_band,
)
from solprop.translate.crystal_tables import (
    CrystalTables,
    _kerr_temporal_refusal,
    plane_wave_transform,
)
from solprop.translate.free import free_transform
from solprop.translate.linop import DEFAULT_MARGIN, LinearOperator, walk_off_buckets
from solprop.translate.masks import (
    DEFAULT_ABSORBER_SCHEME,
    AbsorberScheme,
    build_masks,
    temporal_rates,
)
from solprop.translate.problem import (
    DEFAULT_STRETCH,
    Flags,
    Initial,
    PropagationProblem,
    Translation,
    _refuse_crystal_launch,
    _refuse_crystal_statistics,
    _state,
)
from solprop.translate.responses import CompiledResponses, compile_responses
from solprop.translate.routes import CrystalKind, CrystalRoute
from solprop.translate.run_request import RunRequest, describe_run
from solprop.translate.transverse import checked_design, resolve_transverse
from solprop.translate.validation import _refuse_split_crossing, _validated

__all__ = [
    "assemble_crystal",
    "kerr_support_refusal",
    "problem_branches",
    "reference_dispersion",
    "relaunch_crystal",
]

logger = logging.getLogger(__name__)


@host_blas()
def assemble_crystal(
    grid: TimeGrid,
    space: PlaneWaveGrid | LineGrid | FreeGrid,
    medium: CrystalMedium,
    orientation: CrystalOrientation,
    launch: Complex[np.ndarray, "n_modes 2 n_omega"],
    *,
    frame: CrystalFrame,
    thresholds: CrystalThresholds,
    controller: PIController,
    save_planes: Sequence[float] | np.ndarray,
    dz_max: float,
    dz_init: float,
    dz_min: float | None = None,
    schedule: FixedSchedule | None = None,
    integrator: Multistep | LowStorageRungeKutta | None = None,
    tableau: Tableau = DOPRI5,
    propagator_mode: PropagatorMode = "auto",
    absorber: Absorber | None = None,
    absorber_scheme: AbsorberScheme = DEFAULT_ABSORBER_SCHEME,
    spatial_absorber: SpatialAbsorber | None = None,
    stats_spec: StatsSpec | None = None,
    margin: float = DEFAULT_MARGIN,
    branches: BranchTables | None = None,
    branches_inputs: tuple[object, ...] | None = None,
    unqualified_envelope: bool = False,
    handed_over: bool = False,
) -> Translation:
    r"""Turn a χ⁽²⁾ crystal and its launch into a validated kernel problem (SEP 8).

    In order: the refusals below; the frame's group delay
    (:func:`~solprop.crystal.frame.frame_group_delay`); on a line or Cartesian grid
    with a `spatial_absorber`, the transverse design (SEP 40); the step sizes, the
    propagator mode, the statistics and the launch against the product box, checked
    as the stepper settings and the contract check them, so that these refusals come
    before the costly tables; the branch tables
    (:func:`~solprop.translate.crystal.branch_tiles`), or those handed over in
    `branches`; the spectral absorber's
    rate; the dense operator
    (:func:`~solprop.translate.crystal.crystal_operator`) and the prefactor
    (:func:`~solprop.translate.crystal.crystal_prefactor`); the transform; the
    compiled responses, which hold no response but the prefactor; the route's
    :class:`~solprop.translate.crystal_tables.CrystalTables` and
    :class:`~solprop.translate.routes.CrystalRoute`; the masks and the launch; the
    step bounds; and :func:`~solprop.translate.problem.validate_run`.

    The transverse design is SEP 40's scalar design, resolved for a reference
    isotropic medium: the principal index model with the least index at the frame's
    frequency (``2 pi c / wavelength`` of a branch frame, ``grid.omega0`` of a direct
    one), whose propagating cone is the widest, so that the design covers the
    faster-spreading branch. It reads only the time grid and that index. The
    reflection the design is qualified for is the scalar one: a birefringent
    crystal's reflection off the ramp is not qualified.

    Samples in the active band off the sample mask ``M`` decay at the evanescent cap
    :data:`solprop.spatial.EVANESCENT_RATE` (200 1/m, a field rate), the free-space
    routes' value. The operator's samples off ``M`` carry no phase, so the split
    temporal collar's walk-off is read on ``M`` alone
    (:func:`~solprop.translate.linop.walk_off_buckets` with ``M`` as its per-channel
    band).

    Parameters
    ----------
    grid : solprop.grid.FieldGrid or solprop.grid.EnvelopeGrid
        The time grid. A field grid's fine Nyquist frequency must reach twice its
        highest active frequency, for the quadratic products (``ffac`` of about 4.4 or
        more); with a Kerr term, its fine Nyquist bin must lie strictly above twice
        the highest active bin (:func:`kerr_support_refusal`). An envelope grid must
        qualify (SEP 8 section 4.9): its carrier on the frequency lattice
        (:func:`~solprop.translate.crystal_envelope.moved_grid`), each side of its
        temporal collar at least
        :data:`~solprop.translate.crystal_envelope.QUALIFIED_COLLAR_FRACTION` of the
        window, and a temporal `absorber`; and its fine window must hold the products
        (:func:`~solprop.translate.crystal_envelope.envelope_support_refusal`). The
        tables then carry its carrier, ``exp(+i omega0 t_fine)`` in the kernel
        convention, and whether the Kerr term's groups at ``+/- 2 omega0`` are formed.
    space : solprop.grid.PlaneWaveGrid, LineGrid or FreeGrid
        The transverse grid: the plane wave, a line or a Cartesian grid.
    medium : solprop.crystal.CrystalMedium
        The crystal; its models must cover the active band. A nonzero ``chi3`` adds
        the isotropic, instantaneous Kerr term to the source (``tables.chi3``).
    orientation : solprop.crystal.CrystalOrientation
        The rotation from the principal frame to the laboratory.
    launch : numpy.ndarray
        The initial branch amplitudes, complex, shape ``(space.n_columns, 2,
        grid.n_omega)``, equal-flux, in V/m, in the internal convention, columns
        ``x`` fastest and branch 0 the slow one. It must already be exactly zero off
        the sample mask ``M`` (every inactive bin included) and in every column
        outside the product box (:func:`~solprop.translate.crystal.product_box`),
        unless `handed_over`.
    frame : solprop.crystal.CrystalFrame
        The moving frame, which places the gauge's anchor.
    thresholds : solprop.crystal.CrystalThresholds
        The thresholds of SEP 8 Appendix E, every one given.
    controller : solprop.stepper.controller.PIController
        Tolerances, norm and step-control parameters.
    save_planes : array_like
        Positions in z the driver will ask for, m, increasing and positive.
    dz_max : float
        Cap on the controller's proposal, m.
    dz_init : float
        First step, m.
    dz_min : float or None, optional
        Floor on the controller's proposal, m. ``None`` uses
        :func:`solprop.stepper.controller.default_dz_min` of the run length.
    schedule : solprop.stepper.schedule.FixedSchedule or None, optional
        A fixed schedule to replay.
    integrator : solprop.stepper.multistep.Multistep or LowStorageRungeKutta, optional
        A low-call Adams method instead of the tableau, or the low-storage march,
        which replays `schedule`.
    tableau : solprop.stepper.tableau.Tableau, optional
        The Runge-Kutta tableau. Default DOPRI5.
    propagator_mode : {'auto', 'tabulate', 'recompute'}, optional
        Whether the backend tabulates the stage propagators; ``'tabulate'`` is
        refused except under the low-storage march.
    absorber : solprop.boundaries.Absorber or None, optional
        The collar rates: the spectral part enters the operator as a power rate, the
        temporal part crosses the seam as a rate. A nonzero ``user_rate`` is refused:
        loss in a crystal is out of scope (SEP 8 section 6.6, #957).
    absorber_scheme : {'split_step', 'nonlinear'}, optional
        Which application of the temporal absorber the backend uses.
    spatial_absorber : solprop.spatial_absorber.SpatialAbsorber or None, optional
        The transverse boundary of a line or Cartesian grid (SEP 40): its safety ramp
        enters the operator and the tables, its collar the transform. Refused on the
        plane wave, which has no transverse axis.
    stats_spec : solprop.stats.StatsSpec or None, optional
        Which statistics the run collects, those of the crystal route only (SEP 8
        section 6.5, :data:`solprop.stats.catalogue.CRYSTAL_STATISTICS`) and none
        between planes; ``None`` collects none.
    margin : float, optional
        Fraction of the run length the tables extend beyond its end.
    branches : solprop.translate.crystal.BranchTables or None, optional
        Branch tables already built for this run, as
        :func:`~solprop.translate.crystal_launch.crystal_launch_state` returns them,
        to be used instead of a new build; ``None`` (the default) builds them. The
        problem is the same to the bit either way. The problem keeps the field map
        and the mask and not the roots ``k_z``, which are freed once no caller
        holds the tables.
    branches_inputs : tuple or None, optional
        With `branches`, the six objects they were built from, in this order:
        `medium`, `orientation`, `grid`, `space`, `frame` and `thresholds`. Each
        must be the very object given here (compared by identity, not value), so
        that tables built for another crystal, cut, grid, frame or threshold are
        never used.
    unqualified_envelope : bool, optional
        Admit an envelope grid that does not qualify: off the lattice, with a narrow
        collar or without a temporal absorber, for a measurement of what
        qualification protects against. Off the lattice its carrier is
        ``exp(1j omega0 t_fine)``, which jumps at the window's wrap, and the product
        rules are necessary, not sufficient: products leak across all bins there.
        The product rules, the margin and every other refusal still apply. Default
        False; no effect on a field grid.
    handed_over : bool, optional
        `launch` holds a state handed over from an earlier stage's field plane (SEP 62
        section 4.8), which may fill columns outside the product box: it is then held
        to the sample mask alone, here and by the problem's validation
        (``CrystalTables.handed_over``). The launch is taken as given either way.
        Default False.

    Returns
    -------
    Translation
        The problem and the request of a fresh run of it, validated together.

    Raises
    ------
    TranslationError
        Naming the quantity: a transverse grid that is not a plane wave, line or
        Cartesian grid (a radial grid among them); a time grid that is not a field or
        an envelope grid; unless `unqualified_envelope`, an envelope grid whose
        carrier is off the frequency lattice, whose temporal collar is too narrow, or
        that runs without a temporal absorber; an envelope grid whose fine window
        does not hold the products, or with a nonzero ``chi3`` a product margin of
        one half or more
        (:func:`~solprop.translate.crystal_envelope.envelope_support_refusal`); a
        `spatial_absorber` on the plane wave; a launch of the wrong shape; a field
        grid with no active bin, or whose fine Nyquist frequency is below twice the
        highest active frequency; with a nonzero ``chi3``, a field grid's fine
        Nyquist bin not above twice the highest active bin or a product margin of
        one half or more (:func:`kerr_support_refusal`); no positive save plane; a
        statistic the route does not admit, or a periodic one (SEP 8 section 6.5);
        ``energy_window`` or ``peak_power_window`` with no energy window; a nonzero
        ``absorber.user_rate``; `branches` without `branches_inputs` or the
        reverse, a record of other than six inputs, or one whose input is not the
        object given here, naming it; a `handed_over` that is not a bool; and as
        :func:`~solprop.translate.crystal.branch_tiles`, the transverse design and
        :func:`~solprop.translate.problem.validate_run`, which refuses a launch that
        is not exactly zero off the mask and, unless `handed_over`, outside the
        product box. The box half of that refusal is also made before the branch
        tables are built, with the same message, whose count then covers the samples
        outside the box alone.
    CrystalError
        As :func:`~solprop.crystal.frame.frame_group_delay` and
        :func:`~solprop.translate.crystal.branch_tiles` (a degeneracy in the domain, an
        ambiguous sign).

    Examples
    --------
    A plane wave in a uniaxial crystal cut at 0.5 rad, launched empty.

    >>> import numpy as np
    >>> from solprop.crystal import (
    ...     CrystalFrame, CrystalMedium, CrystalOrientation, CrystalThresholds)
    >>> from solprop.grid import FieldGrid, PlaneWaveGrid
    >>> from solprop.physdata import SellmeierGlass
    >>> from solprop.stepper import PIController
    >>> from solprop.translate.crystal_assembly import assemble_crystal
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
    >>> problem, request = assemble_crystal(
    ...     grid, PlaneWaveGrid(), medium, orientation,
    ...     np.zeros((1, 2, grid.n_omega), complex),
    ...     frame=CrystalFrame.direct(5.4e-9), thresholds=thresholds,
    ...     controller=PIController(rtol=1e-6, atol=1e-12), save_planes=[1e-3],
    ...     dz_max=1e-4, dz_init=1e-5)
    >>> problem.shape, problem.route.kind
    ((1, 2, 129), 'plane_wave')
    """
    _refuse_inputs(
        grid,
        space,
        medium,
        launch,
        spatial_absorber,
        absorber=absorber,
        thresholds=thresholds,
        unqualified_envelope=unqualified_envelope,
    )
    _refuse_branches(
        branches,
        branches_inputs,
        (medium, orientation, grid, space, frame, thresholds),
    )
    planes = np.asarray(save_planes, dtype=np.float64).reshape(-1)
    z_max = float(np.max(planes)) if planes.size else 0.0
    if not z_max > 0.0:
        msg = f"save_planes must contain a positive position, got {planes}"
        raise TranslationError(msg)
    state = _state(launch, grid.n_omega)
    n_columns = state.shape[0]

    beta1 = frame_group_delay(
        frame, medium, orientation, separation_margin=thresholds.separation_margin
    )
    # The transverse design, the stepper's own checks, the statistics and the product
    # box need no branch table, which costs about 1.1 kB per sample at its peak: their
    # refusals come first.
    design = None
    if spatial_absorber is not None:
        # A plane wave with a spatial absorber was refused above.
        assert isinstance(space, FreeGrid)
        design = _transverse_design(
            spatial_absorber, space, medium, grid, frame, state, z_max
        )
    dz_max, dz_init = _crossing_clamped(design, dz_max, dz_init)
    dz_min = default_dz_min(z_max) if dz_min is None else dz_min
    PropagationProblem.check_propagator_mode(
        "crystal",
        StepperSettings(
            tableau,
            controller,
            dz_min,
            dz_max,
            dz_init,
            DEFAULT_STRETCH,
            schedule,
            planes,
            propagator_mode,
            integrator=integrator,
        ),
    )
    statistics = StatsSpec() if stats_spec is None else stats_spec
    _refuse_crystal_statistics(statistics, _kind(space), grid.kind)
    _refuse_custom_rate(absorber)
    # The box half of the launch's check, in the shared message, whose count here
    # covers the samples outside the box alone; the mask half needs the tables.
    box = product_box(space, thresholds.product_margin)
    _refuse_crystal_launch(state, _launch_columns(box, handed_over))
    branches = (
        branch_tiles(
            medium, orientation, grid, space, frame=frame, thresholds=thresholds
        )
        if branches is None
        else branches
    )
    transverse = hold(
        np.zeros(n_columns)
        if design is None
        else np.array(design.ramp_rate, dtype=np.float64)
    )
    spectral = hold(
        np.zeros(grid.n_omega)
        if absorber is None
        else np.array(absorber.spectral_rate, dtype=np.float64)
    )
    linear = crystal_operator(
        branches.k_z,
        branches.admitted,
        omega=grid.omega,
        active=grid.active_mask,
        beta1=beta1,
        spectral_rate=spectral,
        transverse_rate=transverse,
        evanescent_rate=EVANESCENT_RATE,
        z_max=z_max,
        margin=margin,
    )
    # The roots are in the operator now and the tables do not store them (SEP 8
    # section 6.5): released, so that they are not held beside the prefactor.
    field_map, admitted, anchor = (
        branches.field_map,
        branches.admitted,
        branches.anchor_bin,
    )
    del branches
    prefactor = crystal_prefactor(grid, n_columns, z_max=z_max, margin=margin)
    if isinstance(space, PlaneWaveGrid):
        transform = plane_wave_transform(grid, z_max=z_max, margin=margin)
    else:
        transform = free_transform(
            space,
            n_pol=2,
            z_max=z_max,
            collar_rate=None if design is None else design.collar_rate,
            margin=margin,
        )
    compiled = compile_responses(
        (),
        grid,
        None,
        density=1.0,
        z_max=z_max,
        n_pol=2,
        mode_averaged=False,
        absorber=absorber,
        absorber_scheme=absorber_scheme,
        margin=margin,
        translated_prefactor=prefactor,
    )

    geometry = transform.geometry
    q_x, q_y = crystal_columns(space)
    tables = CrystalTables(
        field_map=field_map,
        admitted=admitted,
        q=hold(np.column_stack((q_x, q_y))),
        # The geometry's own weights, unchanged, as the route compares them.
        column_weight=space.spectral_weights
        if geometry is None
        else geometry.spectral_weights,
        product_box=box,
        d_lab=hold(np.array(medium.d_lab(orientation), dtype=np.float64)),
        spectral_rate=spectral,
        transverse_rate=transverse,
        evanescent_rate=EVANESCENT_RATE,
        beta1=beta1,
        anchor_bin=anchor,
        gauge_rule=GAUGE_RULE,
        frame=frame,
        thresholds=thresholds,
        chi3=0.0 if medium.chi3 is None else medium.chi3,
        **_carrier_tables(grid, medium.chi3),
        handed_over=handed_over,
    )
    route = CrystalRoute(
        kind=_kind(space), transform=transform, tables=tables, transverse=design
    )

    shape = (n_columns, 2, grid.n_omega)
    initial = Initial(state, None, "none")
    grids = build_masks(
        grid,
        polarisation_taper=False,
        region=controller.region,
        harmonic_carrier=False,
    )
    crossing = _split_crossing(compiled, linear, grid, state, admitted)
    dz_max, dz_init = _split_clamped(crossing, schedule, dz_max, dz_init)
    settings = _stepper_settings(
        linear,
        tableau=tableau,
        controller=controller,
        dz_min=dz_min,
        dz_max=dz_max,
        dz_init=dz_init,
        stretch=DEFAULT_STRETCH,
        schedule=schedule,
        save_planes=planes,
        propagator_mode=propagator_mode,
        integrator=integrator,
        interval_cap=None,
        auto_init=False,
    )
    problem = PropagationProblem(
        grid_kind=grid.kind,
        shape=shape,
        flags=Flags.from_content(shape, linear, transform, compiled, initial),
        grids=grids,
        linear=linear,
        responses=compiled,
        initial=initial,
        route=route,
        split_crossing=crossing,
    )
    request = describe_run(settings, stats=statistics)
    _validated(problem, request)
    # After validation, as the general assembly orders it: a schedule the contract's
    # checks refuse names them.
    _refuse_split_crossing(crossing, schedule)
    logger.debug(
        "crystal problem: %s, shape %s, %.3f MB operator, %d save planes",
        route.kind,
        shape,
        linear.nbytes / 2**20,
        planes.size,
    )
    return Translation(problem, request)


def problem_branches(problem: PropagationProblem) -> BranchTables:
    """Return the branch tables a crystal problem was assembled from.

    The problem's tables hold them all but the roots (SEP 8 section 6.5), which are read
    back from its linear operator, ``-i (k_z - beta1 omega)`` less half the absorbers'
    power rates. They are the ones assembled from, to the bit where ``beta1 omega`` lies
    within a factor of 2 of the root, and to the rounding of the difference elsewhere.

    Parameters
    ----------
    problem : PropagationProblem
        A crystal problem.

    Returns
    -------
    BranchTables
        The field map, the sample mask and the anchor's bin, the problem's own arrays,
        and the roots in rad/m, zero off the mask, read-only.

    Raises
    ------
    TranslationError
        If the problem is of another route.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.crystal import (
    ...     CrystalFrame, CrystalMedium, CrystalOrientation, CrystalThresholds)
    >>> from solprop.grid import FieldGrid, PlaneWaveGrid
    >>> from solprop.physdata import SellmeierGlass
    >>> from solprop.stepper import PIController
    >>> from solprop.translate.crystal_assembly import (
    ...     assemble_crystal, problem_branches)
    >>> def constant(n):
    ...     return SellmeierGlass(
    ...         name="test", source="constant", wavelength_range=(2e-7, 5e-6),
    ...         citation="a dispersionless index", poles=((n**2 - 1.0, 0.0),))
    >>> medium = CrystalMedium.uniaxial(
    ...     ordinary=constant(1.6), extraordinary=constant(1.5),
    ...     chi2=np.zeros((3, 6)), form="d", source="no tensor",
    ...     symmetry_tolerance=0.0)
    >>> grid = FieldGrid.from_limits(1e-3, 1e-6, (5e-7, 2e-6), 1e-13)
    >>> problem, request = assemble_crystal(
    ...     grid, PlaneWaveGrid(), medium,
    ...     CrystalOrientation.from_wave_normal(0.5, 0.0),
    ...     np.zeros((1, 2, grid.n_omega), complex),
    ...     frame=CrystalFrame.direct(5.4e-9),
    ...     thresholds=CrystalThresholds(  # illustrative values
    ...         cutoff_fraction=0.05, separation_margin=1e-3, angular_margin=0.05,
    ...         birefringence_tolerance=1e-4, n_band_samples=16, anchor_tolerance=1e-3,
    ...         sign_bound=0.5, product_margin=0.5),
    ...     controller=PIController(rtol=1e-6, atol=1e-12), save_planes=[1e-3],
    ...     dz_max=1e-4, dz_init=1e-5)
    >>> branches = problem_branches(problem)
    >>> branches.admitted is problem.route.tables.admitted, branches.k_z.shape
    (True, (1, 2, 129))
    """
    tables = _crystal_route(problem).tables
    # float64 phase: Im(-i (k_z - beta1 omega)).
    phase = -np.imag(np.asarray(problem.linear.phi_constant)) + tables.beta1 * (
        np.asarray(problem.grids.omega)
    )
    return BranchTables(
        field_map=tables.field_map,
        admitted=tables.admitted,
        k_z=hold(np.where(tables.admitted[:, np.newaxis, :], phase, 0.0)),
        anchor_bin=tables.anchor_bin,
    )


def _crystal_route(problem: PropagationProblem) -> CrystalRoute:
    """Return a problem's crystal route, refusing any other."""
    route = problem.route
    if not isinstance(route, CrystalRoute):
        msg = f"this needs a crystal problem, got the route {type(route).__name__}"
        raise TranslationError(msg)
    return route


def relaunch_crystal(
    problem: PropagationProblem,
    request: RunRequest,
    launch: Complex[np.ndarray, "n_modes 2 n_omega"],
    *,
    handed_over: bool,
    dz_max: float,
    dz_init: float,
) -> Translation:
    """Return a crystal problem and its request with another launch (SEP 62 5.3).

    The operator, the responses, the transform and the tables' arrays are `problem`'s
    own, by identity. What :func:`assemble_crystal` forms from the launch is formed
    again: the state, the tables' `handed_over`, the split temporal collar's crossing
    limit and the step bounds it holds. A new launch is so checked, and stepped, as a
    fresh translation of it would be. The transverse collar's check is the one part left
    to the caller, since the collar itself is in the operator.

    Parameters
    ----------
    problem : PropagationProblem
        The translated crystal problem; it is not changed.
    request : RunRequest
        Its request, of a fresh run.
    launch : numpy.ndarray
        The branch amplitudes, shape ``(n_modes, 2, n_omega)``, kernel convention,
        equal-flux V/m, zero off the sample mask.
    handed_over : bool
        Whether the launch has a field plane, whose light may lie outside the product
        box (SEP 62 section 4.8).
    dz_max, dz_init : float
        The largest and the first step as asked for, m, before any limit held them.

    Returns
    -------
    Translation
        The problem and the request.

    Raises
    ------
    TranslationError
        If the problem is of another route; if a sample off the mask, or outside the box
        of a launch that is not handed over, is not zero; or if a fixed schedule steps
        beyond the crossing limit of the launch.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.crystal import (
    ...     CrystalFrame, CrystalMedium, CrystalOrientation, CrystalThresholds)
    >>> from solprop.grid import FieldGrid, PlaneWaveGrid
    >>> from solprop.physdata import SellmeierGlass
    >>> from solprop.stepper import PIController
    >>> from solprop.translate.crystal_assembly import (
    ...     assemble_crystal, relaunch_crystal)
    >>> def constant(n):
    ...     return SellmeierGlass(
    ...         name="test", source="constant", wavelength_range=(2e-7, 5e-6),
    ...         citation="a dispersionless index", poles=((n**2 - 1.0, 0.0),))
    >>> medium = CrystalMedium.uniaxial(
    ...     ordinary=constant(1.6), extraordinary=constant(1.5),
    ...     chi2=np.zeros((3, 6)), form="d", source="no tensor",
    ...     symmetry_tolerance=0.0)
    >>> grid = FieldGrid.from_limits(1e-3, 1e-6, (5e-7, 2e-6), 1e-13)
    >>> problem, request = assemble_crystal(
    ...     grid, PlaneWaveGrid(), medium,
    ...     CrystalOrientation.from_wave_normal(0.5, 0.0),
    ...     np.zeros((1, 2, grid.n_omega), complex),
    ...     frame=CrystalFrame.direct(5.4e-9),
    ...     thresholds=CrystalThresholds(  # illustrative values
    ...         cutoff_fraction=0.05, separation_margin=1e-3, angular_margin=0.05,
    ...         birefringence_tolerance=1e-4, n_band_samples=16, anchor_tolerance=1e-3,
    ...         sign_bound=0.5, product_margin=0.5),
    ...     controller=PIController(rtol=1e-6, atol=1e-12), save_planes=[1e-3],
    ...     dz_max=1e-4, dz_init=1e-5)
    >>> launch = np.where(problem.route.tables.admitted[:, None], 1.0 + 0j, 0.0)
    >>> launch = np.broadcast_to(launch, problem.shape)
    >>> again, _ = relaunch_crystal(
    ...     problem, request, launch, handed_over=False, dz_max=1e-4, dz_init=1e-5)
    >>> again.linear is problem.linear, bool(np.any(again.initial.field0))
    (True, True)
    """
    route = _crystal_route(problem)
    state = _state(launch, problem.shape[2])
    if route.tables.handed_over != handed_over:
        route = replace(route, tables=replace(route.tables, handed_over=handed_over))
    crossing = problem.split_crossing
    if crossing is not None:
        crossing = _launch_limited(crossing, state)
    stepper = request.stepper
    bounds = _split_clamped(
        crossing,
        stepper.schedule,
        *_crossing_clamped(route.transverse, dz_max, dz_init),
    )
    if bounds != (stepper.dz_max, stepper.dz_init):
        request = request.with_stepper(
            replace(stepper, dz_max=bounds[0], dz_init=bounds[1])
        )
    relaunched = replace(
        problem,
        initial=Initial(state, None, "none"),
        route=route,
        split_crossing=crossing,
    )
    relaunched.validate_launch(request)
    _refuse_split_crossing(crossing, stepper.schedule)
    return Translation(relaunched, request)


def kerr_support_refusal(
    grid: FieldGrid, chi3: float | None, product_margin: float
) -> str | None:
    """Return why a Kerr term cannot run on these grids, or ``None`` if it can.

    The isotropic Kerr term's cubic products need more room than the quadratic ones
    (SEP 8 sections 4.10 and 6.7):

    - in time: a cubic product of the highest active bin ``h`` reaches bin ``3 h``,
      which the fine grid's Nyquist bin ``N`` folds back to ``2 N - 3 h`` (modulo the
      period ``2 N`` when ``3 h > 2 N``); that lies above the band exactly when
      ``N > 2 h``. The rule compares the bin indices as integers. At ``N = 2 h`` the
      fold lands on bin ``h`` itself. The problem's own check applies the same rule
      (:meth:`~solprop.translate.problem.PropagationProblem.validate`).
    - across: three fields within the product box ``|k| <= f k_max`` of a transverse
      axis make a product reaching ``3 f k_max``, which the period ``2 k_max`` folds
      back into the box unless ``f < 1/2``
      (:data:`~solprop.crystal.thresholds.CUBIC_PRODUCT_LIMIT`), whatever the kind,
      as :class:`~solprop.translate.crystal_tables.CrystalTables` checks it. The
      rule is strict: the box includes its edge, so at ``f = 1/2`` an axis of an
      even number of samples holds the column at half the Nyquist index, whose cube
      folds onto the opposite edge column, inside the box (the transverse twin of
      ``N = 2 h``).

    A ``chi3`` of ``None`` or ``0.0`` is no Kerr term, and the quadratic rules alone
    apply (checked by :func:`assemble_crystal`).

    Parameters
    ----------
    grid : solprop.grid.FieldGrid
        The field grid.
    chi3 : float or None
        The medium's Kerr coefficient, m^2/V^2, or ``None``.
    product_margin : float
        The stated product margin, the box's half-width over ``k_max``.

    Returns
    -------
    str or None
        The refusal's text, naming both bin indices and an ``ffac`` that suffices
        (starting "insufficient temporal product support"), or the margin and the
        one-half rule; ``None`` when both rules hold or there is no Kerr term.

    Examples
    --------
    >>> from solprop.grid import FieldGrid
    >>> from solprop.translate.crystal_assembly import kerr_support_refusal
    >>> grid = FieldGrid.from_limits(1e-3, 1e-6, (5e-7, 2e-6), 1e-13, ffac=4.4)
    >>> print(kerr_support_refusal(grid, 5e-22, 0.45).split(";")[0])
    insufficient temporal product support for the Kerr term (chi3 = 5e-22 m^2/V^2): \
the fine grid's Nyquist bin index 192 is not above twice the highest active bin \
index, 2 x 96 = 192
    >>> kerr_support_refusal(grid, None, 2 / 3) is None
    True
    """
    if chi3 is None or chi3 == 0.0:
        return None
    temporal = _kerr_temporal_refusal(
        chi3,
        n_to=grid.n_to,
        crop_index=grid.crop_index,
        active_mask=grid.active_mask,
        ffac=grid.ffac,
    )
    if temporal is not None:
        return temporal
    if product_margin >= CUBIC_PRODUCT_LIMIT:
        return (
            f"chi3 is {chi3!r} m^2/V^2 with product_margin = {product_margin!r}: "
            "with a Kerr term the stated product margin must lie below one half, "
            "on every kind, the plane wave included (the one-half rule, SEP 8 "
            "section 6.7; on a transverse axis a cubic Kerr product of three fields "
            "in the product box reaches three times its half-width, which the "
            "grid's period folds back into the box unless the box lies within less "
            "than one half of the axis, and at exactly one half the edge column's "
            "cube folds onto the opposite edge); state product_margin < "
            f"{CUBIC_PRODUCT_LIMIT:g}"
        )
    return None


def _refuse_inputs(
    grid: object,
    space: object,
    medium: CrystalMedium,
    launch: np.ndarray,
    spatial_absorber: SpatialAbsorber | None,
    *,
    absorber: Absorber | None,
    thresholds: CrystalThresholds,
    unqualified_envelope: bool,
) -> None:
    """Refuse by name what the crystal route cannot run (SEP 8 sections 5.5, 6.7).

    The transverse and time grids are checked before anything reads them: the
    annotations alone do not stop a radial grid at run time. An envelope grid is
    checked for its carrier and collar (unless `unqualified_envelope`), then for its
    own product rules
    (:func:`~solprop.translate.crystal_envelope.envelope_support_refusal`), then for
    a temporal absorber (unless `unqualified_envelope`): the compiled responses carry
    one exactly when :func:`~solprop.translate.masks.temporal_rates` returns one, so
    the refusal comes before the branch tables. A field grid is checked for an active
    bin, then for its Kerr rules and its fine Nyquist frequency.
    """
    if not isinstance(space, PlaneWaveGrid | FreeGrid):
        msg = (
            "the crystal route runs on a plane wave, a line or a Cartesian grid, got "
            f"{type(space).__name__}"
        )
        raise TranslationError(msg)
    if isinstance(grid, EnvelopeGrid):
        if not unqualified_envelope:
            _refuse_unqualified(grid)
    elif not isinstance(grid, FieldGrid):
        msg = (
            "the crystal route runs on a field or an envelope grid, got "
            f"{type(grid).__name__}"
        )
        raise TranslationError(msg)
    if spatial_absorber is not None and isinstance(space, PlaneWaveGrid):
        msg = (
            "a spatial_absorber acts on a transverse axis, and the plane wave has "
            "none; pass spatial_absorber=None"
        )
        raise TranslationError(msg)
    expected = (space.n_columns, 2, grid.n_omega)
    if np.shape(launch) != expected:
        msg = (
            "launch must have shape (n_columns, 2, n_omega) = "
            f"{expected}, one column per transverse sample and the two branches, got "
            f"{np.shape(launch)}"
        )
        raise TranslationError(msg)
    if isinstance(grid, EnvelopeGrid):
        chi3 = 0.0 if medium.chi3 is None else medium.chi3
        support = envelope_support_refusal(grid, chi3, thresholds.product_margin)
        if support is not None:
            raise TranslationError(support)
        if not unqualified_envelope and temporal_rates(absorber)[0] is None:
            raise TranslationError(_absorber_refusal(absorber))
        return
    if not np.any(grid.active_mask):
        msg = (
            "the crystal route needs an active band: the field grid's active_mask "
            f"selects none of its n_omega = {grid.n_omega} bins, spaced "
            f"d_omega = {grid.d_omega!r} rad/s, strictly between 0.5 omega_min = "
            f"{0.5 * grid.omega_min!r} rad/s and omega_max_window = "
            f"{grid.omega_max_window!r} rad/s; a longer time window spaces the bins "
            "more finely"
        )
        raise TranslationError(msg)
    kerr = kerr_support_refusal(grid, medium.chi3, thresholds.product_margin)
    if kerr is not None:
        raise TranslationError(kerr)
    # A real quadratic product reaches twice the highest frequency present, which the
    # fine grid must hold before cropping (SEP 8 section 6.7, "Resolution of the
    # products"). The fine Nyquist frequency is about ffac omega_max / 2.
    nyquist = float(grid.omega_fine[-1])
    highest = float(np.max(grid.omega[grid.active_mask]))
    if nyquist < 2.0 * highest:
        msg = (
            "insufficient temporal product support: the fine grid's Nyquist frequency "
            f"{nyquist!r} rad/s is below twice the highest active frequency, 2 x "
            f"{highest!r} rad/s = {2.0 * highest!r} rad/s, which a quadratic product "
            f"reaches; the grid has ffac = {grid.ffac!r}: build it with ffac of about "
            f"{math.ceil(10.0 * grid.ffac * 2.0 * highest / nyquist) / 10.0:g} or more"
        )
        raise TranslationError(msg)


def _refuse_unqualified(grid: EnvelopeGrid) -> None:
    """Refuse an envelope grid off the lattice or with a narrow collar (section 4.9).

    The route's envelope products are exact on a grid whose carrier is a lattice bin
    and were measured harmless with a temporal collar of
    :data:`~solprop.translate.crystal_envelope.QUALIFIED_COLLAR_FRACTION` of the window
    on each side (SEP 8 Part II, Phase 0 report, measurement 3); the temporal
    absorber, the third condition, is checked in :func:`_refuse_inputs` after the
    product rules, before the branch tables.
    """
    lattice = carrier_lattice(grid)
    if not lattice.on_lattice:
        msg = (
            f"the envelope grid's carrier omega0 = {grid.omega0!r} rad/s sits at "
            f"mu = {lattice.mu!r} bins of d_omega = {grid.d_omega!r} rad/s, "
            f"{abs(lattice.mu - lattice.bin):.3g} of a bin from the lattice bin "
            f"{lattice.bin}: the carrier is not on the frequency lattice; "
            "`Simulation.from_crystal` moves it (SEP 8 sections 4.9 and 5.5), and "
            "solprop.translate.crystal_envelope.moved_grid builds the moved grid"
        )
        raise TranslationError(msg)
    if not collar_qualifies(grid):
        window = grid.n_to * grid.dt_fine
        collar = (
            "the envelope grid's time window is periodic (collar_fraction=0) and has "
            "no temporal collar"
            if grid.periodic
            else "the envelope grid's temporal collar is "
            f"{grid.t_collar.width_low!r} s wide below the window and "
            f"{grid.t_collar.width_high!r} s above it"
        )
        msg = (
            f"{collar}, in a window n_to dt_fine = "
            f"{window!r} s: the crystal route on an envelope grid needs each side at "
            f"least {QUALIFIED_COLLAR_FRACTION:g} of the window, "
            f"{QUALIFIED_COLLAR_FRACTION * window!r} s, the collar it was measured "
            "with (SEP 8 section 4.9); build the grid with the default "
            "collar_fraction"
        )
        raise TranslationError(msg)


def _absorber_refusal(absorber: Absorber | None) -> str:
    """Write the refusal of an envelope grid run without a temporal absorber.

    An absorber whose temporal rates are all zero compiles no temporal absorber
    (:func:`~solprop.translate.masks.temporal_rates`), however it was built.
    """
    if absorber is None:
        given = "absorber=None"
        remedy = "pass absorber=solprop.boundaries.absorber(grid)"
    else:
        given = (
            "an absorber whose temporal rates are all zero on both time axes "
            "(as solprop.boundaries.absorber(grid, temporal=False) builds)"
        )
        remedy = (
            "pass an absorber with a nonzero temporal rate in the collar, such as "
            "solprop.boundaries.absorber(grid) with its default temporal=True"
        )
    return (
        "the crystal route on an envelope grid needs a temporal absorber in its "
        "temporal collar, the absorber the envelope products were measured with "
        f"(SEP 8 section 4.9); got {given}: {remedy}"
    )


class _CarrierTables(TypedDict, total=False):
    """The fields of the tables that depend on the grid's kind."""

    carrier: Complex[np.ndarray, " n_to"]
    kerr_harmonics: bool


def _carrier_tables(grid: TimeGrid, chi3: float | None) -> _CarrierTables:
    """Return the tables' carrier and Kerr flag of the grid's kind (section 4.9).

    A field grid has no carrier and evaluates every Kerr group. An envelope grid's
    carrier is the kernel's ``exp(+i omega0 t_fine)``
    (:func:`~solprop.translate.crystal_envelope.carrier_samples`), and its Kerr groups
    at ``+/- 2 omega0`` are formed unless their whole support lies off the band
    (:func:`~solprop.translate.crystal_envelope.kerr_harmonics_on_band`); without a
    Kerr term the flag is True, as the problem's check requires.
    """
    if not isinstance(grid, EnvelopeGrid):
        return {}
    harmonics = not chi3 or kerr_harmonics_on_band(carrier_lattice(grid))
    return {"carrier": carrier_samples(grid), "kerr_harmonics": bool(harmonics)}


_BRANCH_INPUTS: Final = (
    "medium",
    "orientation",
    "grid",
    "space",
    "frame",
    "thresholds",
)
"""The inputs of the branch tables, in the order ``branches_inputs`` records them."""


def _refuse_branches(
    branches: BranchTables | None,
    recorded: tuple[object, ...] | None,
    given: tuple[object, ...],
) -> None:
    """Refuse handed-over branch tables that are not this problem's own.

    Compared by identity: the inputs are frozen objects that the driver passes on
    unchanged, and equal values (a medium whose models compare equal) need not mean
    equal tables, so only the very objects vouch for the tables.
    """
    if branches is None and recorded is None:
        return
    if recorded is None:
        msg = (
            "branches_inputs is missing: handed-over branch tables need the six "
            f"objects they were built from ({', '.join(_BRANCH_INPUTS)}), so that "
            "tables built for other inputs are refused; the tables are not used"
        )
        raise TranslationError(msg)
    if branches is None:
        msg = (
            "branches is missing: branches_inputs records the inputs of tables that "
            "were not given; give both or neither"
        )
        raise TranslationError(msg)
    if len(recorded) != len(_BRANCH_INPUTS):
        msg = (
            "branches_inputs must hold six objects "
            f"({', '.join(_BRANCH_INPUTS)}), got {len(recorded)}; the tables are "
            "not used"
        )
        raise TranslationError(msg)
    for name, built, used in zip(_BRANCH_INPUTS, recorded, given, strict=True):
        if built is not used:
            msg = (
                f"the handed-over branch tables were built for another {name} "
                f"(a {type(built).__name__}) than the {type(used).__name__} given, "
                "compared by identity; the tables are not used: hand over tables "
                "built from this problem's own objects, or none, to build them here"
            )
            raise TranslationError(msg)


def _launch_columns(
    box: Bool[np.ndarray, " n_modes"], handed_over: object
) -> Bool[np.ndarray, "n_modes 1 1"]:
    """Return the columns a launch may fill, refusing a flag that is not a bool.

    A handed-over state is exempt from the box (SEP 62 section 4.8), not the mask.
    """
    if not isinstance(handed_over, bool):
        msg = (
            "handed_over must be a bool, got a "
            f"{type(handed_over).__name__} ({handed_over!r})"
        )
        raise TranslationError(msg)
    return (box | handed_over)[:, np.newaxis, np.newaxis]


def _refuse_custom_rate(absorber: Absorber | None) -> None:
    """Refuse a user's spectral rate: loss is out of scope (SEP 8 section 6.6, #957).

    ``absorbed_power``'s ``custom`` entry is refused on the crystal route, and a user's
    rate is the one way it is filled; refused here, the tables' spectral rate is the
    collar's alone and that entry is exactly zero.
    """
    if absorber is None or absorber.user_rate is None:
        return
    custom = np.asarray(absorber.user_rate, dtype=np.float64)
    if np.any(custom != 0.0):
        msg = (
            "absorber.user_rate is nonzero on "
            f"{int(np.count_nonzero(custom))} bin(s), largest "
            f"{float(np.max(custom))!r} 1/m: a custom spectral rate is a loss, and "
            "loss in a crystal is out of scope (#957); build the absorber without "
            "custom_absorber"
        )
        raise TranslationError(msg)


def reference_dispersion(
    medium: CrystalMedium, grid: TimeGrid, frame: CrystalFrame
) -> SpatialDispersion:
    """Return the isotropic reference the transverse design is resolved for.

    The principal index model with the least index at the frame's frequency, the
    first on a tie: the widest propagating cone, so that the scalar design (SEP 40)
    covers the faster-spreading branch.

    Parameters
    ----------
    medium : CrystalMedium
        The crystal.
    grid : TimeGrid
        The run's temporal grid.
    frame : CrystalFrame
        The run's moving frame; one given as a group delay is taken at the grid's
        reference frequency.

    Returns
    -------
    solprop.spatial.SpatialDispersion
        The dispersion of an isotropic medium of that index, in its comoving frame.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.crystal import CrystalFrame, CrystalMedium
    >>> from solprop.grid import FieldGrid
    >>> from solprop.physdata import SellmeierGlass
    >>> from solprop.translate.crystal_assembly import reference_dispersion
    >>> def constant(n):
    ...     return SellmeierGlass(
    ...         name="test", source="constant", wavelength_range=(2e-7, 5e-6),
    ...         citation="a dispersionless index", poles=((n**2 - 1.0, 0.0),))
    >>> medium = CrystalMedium.uniaxial(
    ...     ordinary=constant(1.6), extraordinary=constant(1.5),
    ...     chi2=np.zeros((3, 6)), form="d", source="no tensor",
    ...     symmetry_tolerance=0.0)
    >>> grid = FieldGrid.from_limits(1e-3, 1e-6, (5e-7, 2e-6), 1e-13)
    >>> reference = reference_dispersion(medium, grid, CrystalFrame.direct(5.4e-9))
    >>> reference.medium.index(np.array([1.9e15])).real.round(3).tolist()
    [1.5]
    """
    omega = (
        grid.omega0
        if frame.wavelength is None
        else 2.0 * math.pi * C / frame.wavelength
    )
    principal = medium.principal_permittivity(np.array([omega]))[0]
    model = medium.permittivity[int(np.argmin(principal))]
    return SpatialDispersion(SpatialMedium(material=model), grid, Frame.comoving(grid))


def _transverse_design(  # noqa: PLR0917 - the design's inputs, in order
    specification: SpatialAbsorber,
    space: FreeGrid,
    medium: CrystalMedium,
    grid: TimeGrid,
    frame: CrystalFrame,
    launch: np.ndarray,
    z_max: float,
) -> SpatialAbsorberDesign:
    """Return the checked transverse design of a line or Cartesian grid (SEP 40)."""
    dispersion = reference_dispersion(medium, grid, frame)
    design = resolve_transverse(specification, space, dispersion, launch, z_max)
    return checked_design(design, space, dispersion, launch, z_max)


def _kind(space: PlaneWaveGrid | FreeGrid) -> CrystalKind:
    """Return the crystal kind of a transverse grid (SEP 8 section 6.5)."""
    if isinstance(space, PlaneWaveGrid):
        return "plane_wave"
    return "line" if isinstance(space, LineGrid) else "cartesian"


def _split_crossing(
    compiled: CompiledResponses,
    linear: LinearOperator,
    grid: TimeGrid,
    launch: np.ndarray,
    admitted: Bool[np.ndarray, "n_modes n_omega"],
) -> SplitCrossing | None:
    """Return the split temporal collar's crossing limit, read on the sample mask.

    The general assembly's rule (``assembly._split_crossing``), with the operator's
    walk-off read on ``M`` alone: off it the dense operator is real, and a difference
    across the mask's edge would read the whole ``k_z`` as a walk-off. The column
    weights are unit, as the general assembly passes for every geometry but radial.
    """
    if compiled.absorber_scheme != "split_step" or compiled.temporal_absorber is None:
        return None
    width = min(grid.t_collar.width_low, grid.t_collar.width_high)
    # A per-channel band (SEP 55's form): ``M`` within the active band, each branch's
    # row serving its polarisations.
    band = grid.active_mask[None, :] & admitted
    buckets, fastest = walk_off_buckets(linear, grid.omega, band)
    return _launch_limited(SplitCrossing(buckets, width, fastest=fastest), launch)


def _launch_limited(crossing: SplitCrossing, launch: np.ndarray) -> SplitCrossing:
    """Return a crossing limit read from `launch`, on the same table of walk-offs."""
    return replace(
        crossing, launch_limit=crossing.limit(crossing.occupancy(launch, None))
    )
