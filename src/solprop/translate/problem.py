# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The kernel contract: the one object that crosses into a backend.

:class:`PropagationProblem` is a frozen dataclass of plain NumPy arrays and scalars,
validated and documented field by field in ``docs/dev/kernel-contract.md``: a backend
may assume everything stated there and nothing else, and
``tests/translate/test_problem.py`` checks the document's tables against this dataclass
tree in both directions.

- One frozen dataclass per section: :class:`Flags` (1),
  :class:`~solprop.translate.masks.Grids` (2),
  :class:`~solprop.translate.linop.LinearOperator` (3),
  :class:`~solprop.translate.modal.Transform` (4),
  :class:`~solprop.translate.responses.CompiledResponses` (5) and :class:`Initial` (6),
  beside the route variant of :mod:`solprop.translate.routes`.
- Run policy is not a field of the problem: the stepper section (7),
  :class:`~solprop.stepper.settings.StepperSettings` of the run-specification layer, is
  what a :class:`~solprop.translate.run_request.RunRequest` carries beside the
  statistics request (8).
- :class:`Translation` is what :func:`solprop.translate.assembly.assemble` returns,
  ``(problem, request)``; :func:`validate_run` checks the pair before anything is
  allocated; :class:`TranslationReuse` carries prequalified data into a material-path
  update; :func:`debug_summary` describes a problem for a log.

**Sign convention.** Every complex array here is in the internal **FFT convention** of
``docs/dev/conventions.md`` section 2; backends never conjugate.
"""

import hashlib
import json
import math
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass
from decimal import ROUND_FLOOR, Decimal
from typing import TYPE_CHECKING, Literal, NamedTuple, cast

import numpy as np
from jaxtyping import Bool, Complex, Float, Num

from solprop._ownership import frozen_copy, is_held
from solprop.boundaries import (
    STABILITY_RADIUS,
    SplitCrossing,
    stable_step,
)
from solprop.constants import EPS0, C
from solprop.exceptions import (
    ExponentBudgetWarning,
    TranslationError,
)
from solprop.fourier import GridKind, n_omega_for
from solprop.grid import Collar
from solprop.nonlinear.responses import MAX_N_POL
from solprop.spatial_absorber import (
    CROSSING_ADAPTIVE,
    CROSSING_FIXED,
    DAMPING_BOUND,
    SpatialAbsorberDesign,
)
from solprop.stats import StatsSpec
from solprop.stats.catalogue import CATALOGUE, crystal_refusal
from solprop.stepper.low_storage import LowStorageRungeKutta
from solprop.stepper.multistep import Multistep
from solprop.stepper.settings import StepperSettings
from solprop.translate.admission import check_general_route, check_leaf_types
from solprop.translate.chebyshev import PiecewiseChebyshev
from solprop.translate.coupled import flow_edge_slack
from solprop.translate.crystal import crystal_prefactor_values
from solprop.translate.crystal_envelope import (
    LATTICE_TOLERANCE,
    _axis_lattice,
    _bins,
    _edges,
    _lattice_carrier,
    _temporal_rules_refusal,
    _Window,
    kerr_harmonics_on_band,
)
from solprop.translate.crystal_tables import CrystalTables, _kerr_temporal_refusal
from solprop.translate.expansion import ParameterExpansion
from solprop.translate.linop import LinearOperator
from solprop.translate.masks import Grids
from solprop.translate.modal import Transform
from solprop.translate.plasma_source import plasma_source_record
from solprop.translate.radial import radial_rate_bounds
from solprop.translate.responses import CompiledResponses, ResponseStage
from solprop.translate.routes import (
    CrystalKind,
    CrystalRoute,
    GeneralRoute,
    ModalRoute,
    Route,
    SpatialRoute,
    TDSESource,
    crystal_tables_of,
    route_name,
    tdse_of,
    transverse_of,
)
from solprop.translate.spatial import (
    RateBounds,
    SeparableOperator,
    rate_bounds,
)
from solprop.translate.tdse_source import (
    STEADY_CURRENT_CERTIFICATE_LIMIT,
    TDSE_UNAVAILABLE_STATISTICS,
    steady_current_certificate,
)

if TYPE_CHECKING:
    # The request module builds on this one: it imports the stepper section.
    from solprop.translate.run_request import RunRequest

__all__ = [
    "DEFAULT_COMPONENTS",
    "DEFAULT_STRETCH",
    "EXPONENT_BUDGET",
    "LOG_DBL_MAX",
    "MAX_N_COMPONENTS",
    "Flags",
    "Initial",
    "NoiseModel",
    "PropagationProblem",
    "Translation",
    "TranslationReuse",
    "debug_summary",
    "validate_run",
]

DEFAULT_COMPONENTS = ("x",)
"""Canonical component of an unrotated HE_1m mode.

The component an HE_1m Marcatili mode points along at ``phi = 0`` (see
``docs/dev/decisions.md``). Assembly derives its actual default from the mode set's
``principal_component`` traits, so a rotated or vector set is resolved correctly.
"""


MAX_N_COMPONENTS = 3
"""Cartesian components of the local physical field a general modal guide resolves.

The count of :class:`solprop.translate.modal_tables.ModalTransformTables`' component
axis -- E_x, E_y and E_z, and the matching H -- which is a property of the provider's
fields and not of the state's polarisation axis. The distinct check
:data:`solprop.nonlinear.responses.MAX_N_POL` performs for the channel routes is kept
beside it, unchanged.
"""


_SEAM_DTYPES: tuple[type, ...] = (np.float64, np.complex128, np.bool_, np.intp)

"""The four dtypes every array crossing the seam may have."""


_INT32_LEAVES = frozenset(
    {
        "transform.modal_tables.region_index",
        "responses.regional_responses.response_region",
        "responses.regional_responses.kernel_valid_samples",
        "responses.dispersive_kerr.regions",
    }
)
"""The leaves that may be ``int32`` as well, by dotted name.

Kernel schema 12 admits ``int32`` for the index leaves of the general modal route --
the per-node material region of :class:`~solprop.translate.modal_tables.
ModalTransformTables` and the region and kernel-support indices of
:class:`~solprop.translate.responses.RegionalResponseTables` -- schema 24 for the
region of each dispersive channel on that route
(:class:`~solprop.translate.responses.DispersiveKerrTerms`), and for nothing else.
The set is keyed by name rather than widened globally because
:func:`_walk_arrays` applies the dtype rule to every leaf in the tree, so a global
``int32`` would also have admitted, say, an ``int32`` ``stepper.save_planes``.
"""


_UNBOUNDED_LEAVES = frozenset(
    {
        "stats_spec.energy_windows",
        "stats_spec.spectral_regions",
        "stats_spec.edge_bands",
    }
)
"""The leaves that may hold infinite entries, by dotted name.

A region of transverse wavevector is a half-open box whose edges may be infinite, so
that half-planes and quadrants tile the columns (SEP 23 section 4.7), and an energy
window is a half-open frequency interval whose edges may be infinite, as its manual
documents. Both are read by the statistics alone, only in comparisons, and never enter
a kernel's arithmetic. NaN stays refused.
"""


_UINT8_LEAVES = frozenset({"split_crossing.buckets"})
"""The leaves that may be ``uint8``, by dotted name: the split collar's walk-off
bucket of every bin (kernel schema 43), a byte where a float would be a state's worth
of memory again."""


_STRIDED_LEAVES = frozenset({"initial.field0"})
"""The leaves that need not be C-contiguous, by dotted name.

The initial state is never indexed by a kernel: a backend's session loads it from the
run's start, accepting any strides and copying it into its own state. So it may
be a zero-stride broadcast view, which the problem keeps instead of a full copy
(:class:`Initial`; kernel schema 42).
"""


DEFAULT_STRETCH = 1.1
"""Landing stretch factor (``stepper.md`` section 3).

It stays 1.1 whatever the growth cap: stretching a step by 2 to reach a plane could
multiply an order-five defect by 32 (SEP 14 section 4.2).
"""


NoiseModel = Literal["none", "input", "modified"]
"""Which shot-noise model the run carries (see ``docs/dev/decisions.md``)."""


@dataclass(frozen=True)
class Flags:
    """Static booleans a kernel specialises on at compile time.

    Section 1 of the kernel contract. They are *derived* from the content of the problem
    by :meth:`from_content`, which every solprop path that builds or changes a problem
    calls, so that a flag agrees with the arrays it describes. The problem's
    constructor and :meth:`PropagationProblem.validate` do not re-derive them: a problem
    built by hand keeps them consistent itself.

    Attributes
    ----------
    single_mode : bool
        One mode: ``n_modes == 1``.
    scalar_pol : bool
        One polarisation component: ``n_pol == 1``.
    has_plasma : bool
        A plasma response is compiled.
    has_raman : bool
        A Raman kernel is compiled.
    has_noise : bool
        A shot-noise realisation is carried and added at every stage.
    has_temporal_absorber : bool
        A temporal collar rate is present.
    constant_linop : bool
        The linear operator does not vary along z, so the propagator is exact and cheap.
    mode_averaged : bool
        The single-node, effective-area case of the multimode pipeline.
    n_channels : int
        Number of independent labelled plasma populations, non-negative.
    n_raman : int
        Number of Raman-active components, non-negative; each may have several terms.

    Examples
    --------
    >>> from solprop.translate.problem import Flags
    >>> flags = Flags(True, True, False, False, False, False, True, True)
    >>> flags.constant_linop, flags.has_raman
    (True, False)
    """

    single_mode: bool
    scalar_pol: bool
    has_plasma: bool
    has_raman: bool
    has_noise: bool
    has_temporal_absorber: bool
    constant_linop: bool
    mode_averaged: bool
    n_channels: int = 0
    n_raman: int = 0

    @classmethod
    def from_content(
        cls,
        shape: tuple[int, int, int],
        linear: LinearOperator,
        transform: Transform,
        responses: CompiledResponses,
        initial: "Initial",
    ) -> "Flags":
        """Derive the flags from the problem's own content.

        Parameters
        ----------
        shape : tuple of int
            The canonical state shape ``(n_modes, n_pol, n_omega)``.
        linear : solprop.translate.linop.LinearOperator
            The cumulative operator.
        transform : solprop.translate.modal.Transform
            The modal transform.
        responses : solprop.translate.responses.CompiledResponses
            The compiled nonlinear term.
        initial : Initial
            The initial state and noise.

        Returns
        -------
        Flags
            The derived flags.

        Examples
        --------
        >>> import numpy as np
        >>> from solprop.grid import EnvelopeGrid
        >>> from solprop.nonlinear.gnlse import problem_from
        >>> from solprop.pulses import SechPulse
        >>> from solprop.stepper import PIController
        >>> from solprop.translate.assembly import assemble
        >>> grid = EnvelopeGrid.from_limits(1.0, 835e-9, (500e-9, 2e-6), 4e-12)
        >>> gnlse = problem_from([0.0, 0.0, -1.2e-26], omega_ref=grid.omega0,
        ...                      gamma=0.11, shock=False)
        >>> start = SechPulse(wavelength=835e-9, width=1e-13,
        ...                   peak_power=1.0).build(grid)
        >>> problem, request = assemble(
        ...     grid, gnlse.mode, [gnlse.kerr], start,
        ...     controller=PIController(rtol=1e-8, atol=1e-14),
        ...     save_planes=[1.0], dz_max=0.1, dz_init=1e-3,
        ...     shock=False, prefactor_index=1.0, density=1.0,
        ... )
        >>> problem.flags.mode_averaged, problem.flags.constant_linop
        (True, True)
        """
        return cls(
            single_mode=shape[0] == 1,
            scalar_pol=shape[1] == 1,
            has_plasma=bool(responses.population_channels),
            has_raman=bool(responses.raman_terms),
            has_noise=initial.noise0 is not None,
            has_temporal_absorber=responses.temporal_absorber is not None,
            constant_linop=linear.phi_representation in ("constant", "separable"),
            mode_averaged=transform.mode_averaged,
            n_channels=len(responses.population_channels),
            n_raman=len(responses.raman_terms),
        )


@dataclass(frozen=True, eq=False)
class Initial:
    """The initial state and the noise realisation of one trajectory.

    Section 6 of the kernel contract. Both arrays are in the lab frame and the FFT
    convention and read-only; the noise is C-contiguous, and so is the state unless it
    is a broadcast view.

    Every array is the problem's own, so that nothing the caller does to an array it
    passed, afterwards, changes the problem, and the caller's array is never frozen:

    - the state and the noise are copied, complex128, C-contiguous and read-only;
    - a broadcast state (zero strides, as from :func:`numpy.broadcast_to`) copies only
      the block it repeats, converted first, and broadcasts that copy, so it costs the
      block's bytes rather than one state's;
    - an array the problem already holds, which a replaced or re-translated problem
      passes back, is taken as it is, and so is one solprop built for the problem
      itself (``hold``), so that neither is copied twice.

    Attributes
    ----------
    field0 : numpy.ndarray
        Initial state, complex128, shape ``(n_modes, n_pol, n_omega)``, in the square
        root of watts; possibly a read-only broadcast view, never written.
    noise0 : numpy.ndarray or None
        The shot-noise realisation in the same layout, or ``None``. What a backend
        does with it depends on ``noise_model``: an ``'input'`` draw is added once to
        a fresh state at ``z`` (not again on a resume) and is kept as the boundary
        monitor's vacuum floor; a ``'modified'`` draw is carried along z by the
        unitary part of the linear flow and added at every stage, so the propagating
        field never contains it.
    noise_model : {'none', 'input', 'modified'}
        Which model the realisation belongs to.
    z : float, optional
        Absolute launch position in m, finite and non-negative. Input power
        normalisation uses the effective index at this position.

    Raises
    ------
    TranslationError
        If the noise layout does not match the state, or the model and the realisation
        disagree.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.translate.problem import Initial
    >>> state = np.zeros((1, 1, 8), dtype=complex)
    >>> Initial(state, None, "none").noise_model
    'none'

    A broadcast input stays a broadcast, over a copy of the row it repeats:

    >>> row = np.ones((1, 1, 8), dtype=complex)
    >>> held = Initial(np.broadcast_to(row, (4, 1, 8)), None, "none").field0
    >>> held.shape, held.strides[0], np.shares_memory(held, row)
    ((4, 1, 8), 0, False)
    """

    field0: Complex[np.ndarray, "n_modes n_pol n_omega"]
    noise0: Complex[np.ndarray, "n_modes_n n_pol_n n_omega_n"] | None
    noise_model: NoiseModel
    z: float = 0.0

    def __post_init__(self) -> None:
        """Adopt the state as the class docstring says and check the noise against it.

        Raises
        ------
        TranslationError
            Naming the offending field.
        """
        if not math.isfinite(self.z) or self.z < 0.0:
            raise TranslationError("initial.z must be finite and non-negative")
        state = _held_state(self.field0)
        object.__setattr__(self, "field0", state)
        if self.noise0 is not None:
            noise = frozen_copy(self.noise0, np.complex128)
            object.__setattr__(self, "noise0", noise)
            if noise.shape != state.shape:
                msg = (
                    f"noise0 has shape {noise.shape}, expected {state.shape} to match "
                    "field0"
                )
                raise TranslationError(msg)
        if (self.noise_model == "none") != (self.noise0 is None):
            msg = (
                f"noise_model is {self.noise_model!r} but the realisation is "
                f"{'absent' if self.noise0 is None else 'present'}"
            )
            raise TranslationError(msg)


class _RunPolicy(NamedTuple):
    """The run's policy the request-aware checks read (:func:`validate_run`).

    Attributes
    ----------
    stepper : StepperSettings
        The method, step limits, schedule and planes.
    stats : solprop.stats.StatsSpec
        The statistics.
    """

    stepper: StepperSettings
    stats: StatsSpec


def _held_block(values: np.ndarray, dtype: np.dtype | type[np.generic]) -> np.ndarray:
    """Return an array as solprop holds it, a broadcast copying its block alone.

    - Returns: read-only, held and of `dtype`: for a broadcast view, a broadcast of the
      block it repeats, which is copied unless already held and C-contiguous; otherwise
      :func:`~solprop._ownership.frozen_copy` of `values`, so a strided view is copied
      to a C-contiguous array even when it views a held one.
    """
    repeated = tuple(
        size > 1 and stride == 0
        for size, stride in zip(values.shape, values.strides, strict=True)
    )
    if not any(repeated):
        return frozen_copy(values, dtype)
    sliced = values[tuple(slice(0, 1) if axis else slice(None) for axis in repeated)]
    block = frozen_copy(sliced, dtype)
    if block is sliced and is_held(values):
        # Already a broadcast of a held block: taken back as it is.
        return values
    # A read-only view of a held block, so itself held.
    return np.broadcast_to(block, values.shape)


def _held_state(field0: Num[np.ndarray, "*shape"]) -> Complex[np.ndarray, "*shape"]:
    """Return the initial state as :class:`Initial` holds it, copying only the block.

    - Returns: Complex128 and read-only: `field0` itself when it is already held as
      complex128; for a broadcast view, a broadcast of a held copy of the block it
      repeats; otherwise a held C-contiguous copy (:func:`_held_block`).
    """
    return _held_block(np.asarray(field0), np.complex128)


@dataclass(frozen=True, eq=False)
class PropagationProblem:
    """Everything a backend needs, and nothing it does not.

    The seam of ``docs/dev/architecture.md`` section 3: the numerical meaning of a
    run and nothing of how it is run. The tableau, controller, step limits, schedule,
    planes and statistics are the run's policy, which a
    :class:`~solprop.translate.run_request.RunRequest` carries beside it (SEP 47
    section 5.2; kernel contract sections 7 and 8). Construct both with
    :func:`~solprop.translate.assembly.assemble` rather than by hand; a backend checks
    the pair with :func:`validate_run` before it allocates, which
    :func:`~solprop.translate.assembly.assemble` already does.

    Attributes
    ----------
    grid_kind : {'field', 'envelope'}
        Selects r2c/c2r against c2c transforms and the response formulas.
    shape : tuple of int
        The canonical single-trajectory state shape ``(n_modes, n_pol, n_omega)``.
    flags : Flags
        Static booleans, derived from the content (section 1).
    grids : solprop.translate.masks.Grids
        Frequency axis, masks and oversampling data (section 2).
    linear : solprop.translate.linop.LinearOperator
        The cumulative linear operator (section 3).
    responses : solprop.translate.responses.CompiledResponses
        The compiled nonlinear term (section 5).
    initial : Initial
        Initial state and noise (section 6).
    route : solprop.translate.routes.Route
        ``ModalRoute``, ``GeneralRoute``, ``SpatialRoute`` or ``CrystalRoute``.
        What differs between routes, in exactly one variant of a closed union, each
        with the fields its executor needs (SEP 47 section 6.2): the transform
        (section 4) and the route's own leaves (:mod:`solprop.translate.routes`).
    split_crossing : solprop.boundaries.SplitCrossing or None, optional
        The split temporal collar's crossing limit (version 43): each bin's walk-off
        bucket, the collar's width and the launch's limit, which the boundary
        monitor reads again from the state at every check. ``None`` under the
        in-stage scheme or without a temporal collar.

    Examples
    --------
    >>> from solprop.grid import EnvelopeGrid
    >>> from solprop.nonlinear.gnlse import problem_from
    >>> from solprop.pulses import SechPulse
    >>> from solprop.stepper import PIController
    >>> from solprop.translate.assembly import assemble
    >>> grid = EnvelopeGrid.from_limits(1.0, 835e-9, (500e-9, 2e-6), 4e-12)
    >>> gnlse = problem_from([0.0, 0.0, -1.2e-26], omega_ref=grid.omega0, gamma=0.11,
    ...                      shock=False)
    >>> start = SechPulse(wavelength=835e-9, width=1e-13, peak_power=1.0).build(grid)
    >>> problem, request = assemble(
    ...     grid, gnlse.mode, [gnlse.kerr], start,
    ...     controller=PIController(rtol=1e-8, atol=1e-14), save_planes=[1.0],
    ...     dz_max=0.1, dz_init=1e-3, shock=False, prefactor_index=1.0, density=1.0,
    ... )
    >>> problem.shape, problem.grid_kind
    ((1, 1, 3072), 'envelope')
    """

    grid_kind: GridKind
    shape: tuple[int, int, int]
    flags: Flags
    grids: Grids
    linear: LinearOperator
    responses: CompiledResponses
    initial: Initial
    route: Route
    split_crossing: SplitCrossing | None = None

    @property
    def transform(self) -> Transform:  # numpydoc ignore=RT01
        """The route's transform, which every route variant carries.

        Synthesis and projection (section 4).
        """
        return self.route.transform

    @property
    def device_ready(self) -> bool:  # numpydoc ignore=RT01
        """Whether both z-varying arrays are in the seam's device form.

        True when ``Phi`` and the prefactor each evaluate as a weighted sum of a fixed
        set of arrays over host scalars -- the constant fast path with one term and the
        distance as its weight, or a parameter expansion with ``n_terms`` of them
        (:mod:`solprop.translate.stage`). False when either took the z table, whose
        evaluation is a Clenshaw pass over an array of the state's size times the
        degree: the general representation, which the CPU backends evaluate (the
        native CPU build into term slots of its own, SEP 29 section 6.6) and an
        accelerator build refuses through
        :func:`solprop.translate.stage.require_device_ready`.

        Whether neither representation is ``"table"``.

        Examples
        --------
        >>> from solprop.grid import EnvelopeGrid
        >>> from solprop.nonlinear.gnlse import problem_from
        >>> from solprop.pulses import SechPulse
        >>> from solprop.stepper import PIController
        >>> from solprop.translate.assembly import assemble
        >>> grid = EnvelopeGrid.from_limits(1.0, 835e-9, (500e-9, 2e-6), 4e-12)
        >>> gnlse = problem_from([0.0, 0.0, -1.2e-26], omega_ref=grid.omega0,
        ...                      gamma=0.11, shock=False)
        >>> start = SechPulse(wavelength=835e-9, width=1e-13,
        ...                   peak_power=1.0).build(grid)
        >>> assemble(grid, gnlse.mode, [gnlse.kerr], start,
        ...          controller=PIController(rtol=1e-8, atol=1e-14),
        ...          save_planes=[1.0], dz_max=0.1, dz_init=1e-3, shock=False,
        ...          prefactor_index=1.0, density=1.0).problem.device_ready
        True
        """
        return (
            self.linear.phi_representation != "table"
            and self.responses.prefactor_representation != "table"
        )

    def validate(self) -> None:
        """Check every promise the problem makes alone, raising on the first that fails.

        The part of :func:`validate_run` that needs no run request: every array
        finite, read-only, of the stated dtype and shape, and C-contiguous but for the
        initial state, which may be a broadcast view (:class:`Initial`); the masks
        Boolean; the breakpoints strictly increasing and every table along z spanning
        the same range and, for the prefactor, carrying the state's value shape; a
        constant prefactor, when present, standing in for a table that is one interval
        of degree zero and agreeing with it; the hard kinks interval edges; the Raman
        rows agreeing with the fine grid and with each other; the general modal route
        and the coupled flow ones solprop executes
        (:func:`solprop.translate.admission.check_general_route`). What depends on the
        method, the step limits, the schedule, the planes or the statistics -- the
        tables covering the run, the schedule landing on its targets, the collar's
        stability, the exponent budget, the split collar's crossing and the method's
        admission -- is checked by :func:`validate_run`, which a backend calls before
        it allocates.

        Quadrature weights are checked where they exist, in
        :mod:`solprop.modes.quadrature`: by the time the transform is built only their
        product with the mode fields survives, so this checks that product is finite
        instead.

        Raises
        ------
        TranslationError
            Naming the field that failed.

        Examples
        --------
        >>> from solprop.grid import EnvelopeGrid
        >>> from solprop.nonlinear.gnlse import problem_from
        >>> from solprop.pulses import SechPulse
        >>> from solprop.stepper import PIController
        >>> from solprop.translate.assembly import assemble
        >>> grid = EnvelopeGrid.from_limits(1.0, 835e-9, (500e-9, 2e-6), 4e-12)
        >>> gnlse = problem_from([0.0, 0.0, -1.2e-26], omega_ref=grid.omega0,
        ...                      gamma=0.11, shock=False)
        >>> start = SechPulse(wavelength=835e-9, width=1e-13,
        ...                   peak_power=1.0).build(grid)
        >>> problem, request = assemble(
        ...     grid, gnlse.mode, [gnlse.kerr], start,
        ...     controller=PIController(rtol=1e-8, atol=1e-14), save_planes=[1.0],
        ...     dz_max=0.1, dz_init=1e-3, shock=False, prefactor_index=1.0,
        ...     density=1.0,
        ... )
        >>> problem.validate() is None
        True
        """
        self._validate(None)

    def _validate(self, run: _RunPolicy | None) -> None:
        """Run the checks in their one order, those of the run only with a request.

        - ``run``: the run's stepper section and statistics, or ``None`` for the checks
          the problem makes alone.
        """
        if run is not None:
            self._check_integrator(run.stepper)
        self._check_route(run)
        if run is not None and not self.initial.z < run.stepper.save_planes[0]:
            raise TranslationError("save planes must follow the initial position")
        self._check_arrays(run)
        self._check_shapes()
        tables = crystal_tables_of(self.route)
        if tables is not None:
            self._check_crystal_contract(tables, run)
        self._check_power_weight()
        self._check_spatial(run)
        self._check_carrier()
        self._check_species()
        self._check_plasma()
        self._check_envelope_factors()
        self._check_raman()
        self._check_dispersive()
        self._check_modal_leaves(run)
        check_general_route(self)  # the route's policy, once its leaves are consistent
        self._check_tables(run)

    def validate_launch(self, request: "RunRequest") -> None:
        """Check the launch against the save planes, and a schedule against them.

        The part of :func:`validate_run` a replaced input needs again
        (:meth:`solprop.driver.simulation.Simulation.with_input`): every other leaf is
        shared, unchanged, with a problem that was validated whole. A crystal's launch
        is also held to its tables' sample mask and, unless it is handed over from an
        earlier stage, to their product box (SEP 62 section 4.8).

        Parameters
        ----------
        request : solprop.translate.run_request.RunRequest
            The run's request, with the planes left beyond the new launch.

        Raises
        ------
        TranslationError
            If a save plane does not follow the launch, a replayed schedule does
            not land on every save plane and hard kink, or a crystal's launch has a
            sample off its mask or box.

        Examples
        --------
        >>> from solprop.driver import Simulation
        >>> simulation = Simulation.from_gnlse(
        ...     0.11, 0.01, [0.0, 0.0, -1.183e-26], wavelength=835e-9,
        ...     wavelength_limits=(500e-9, 2e-6), trange=1e-12,
        ...     width=100e-15, peak_power=9.8, shape="sech",
        ... )
        >>> problem = simulation.translate()
        >>> problem.validate_launch(simulation.run_request()) is None
        True
        """
        stepper = request.stepper
        if not self.initial.z < stepper.save_planes[0]:
            raise TranslationError("save planes must follow the initial position")
        if stepper.schedule is not None:
            self._check_schedule(stepper)
        if isinstance(self.route, CrystalRoute):
            self._check_crystal_launch(self.route.tables)

    def _check_route(self, run: _RunPolicy | None) -> None:
        """Visit the route variant and check what it shares with the other groups.

        Each variant checks its own fields (``validate``, also run on construction);
        what spans groups is checked here, one variant at a time (SEP 47 section 6.2).
        """
        # Again here, as every group's own checks are: a problem may hold a route
        # that was changed after it was built.
        self.route.validate()
        match self.route:
            case ModalRoute(tdse=TDSESource() as source):
                self._check_tdse(source, None if run is None else run.stepper)
                unavailable = (
                    set()
                    if run is None
                    else TDSE_UNAVAILABLE_STATISTICS.intersection(
                        (*run.stats.names, *run.stats.periodic)
                    )
                )
                if unavailable:
                    msg = (
                        "TDSE does not define the rate-model statistics "
                        f"{sorted(unavailable)}; request explicitly labelled atomic "
                        "diagnostics"
                    )
                    raise TranslationError(msg)
            case GeneralRoute(channel_mask=mask) as general:
                self._check_channel_mask(mask)
                held = {
                    "launch": self.initial.field0,
                    "noise floor": self.initial.noise0,
                }
                for what, values in held.items():
                    if values is None:
                        continue
                    absent = general.absent_energy(np.asarray(values))
                    if np.any(absent > 0.0):
                        named = ", ".join(
                            str(int(one)) for one in np.flatnonzero(absent)
                        )
                        msg = (
                            f"the {what} holds light in channel(s) {named} below "
                            "their limits, where they are absent (SEP 55): mask it "
                            "with each channel's band (solprop.linear.channel_band)"
                        )
                        raise TranslationError(msg)
            case ModalRoute():
                pass
            case SpatialRoute(flux=flux):
                if not np.array_equal(flux.base.active, self.grids.active_mask):
                    msg = "the plane measure's active mask must match the temporal grid"
                    raise TranslationError(msg)
            case CrystalRoute(tables=tables):
                self._check_crystal(tables)
            case _:  # pragma: no cover - the union is closed and every variant is above
                msg = f"a problem carries a route of type {type(self.route).__name__}"
                raise TranslationError(msg)

    def _check_crystal(self, tables: CrystalTables) -> None:
        """Check a crystal route's tables against the state (SEP 8 section 6.5, C1).

        Before the shapes' own check, which runs later: the state's two polarisation
        slots are the two forward branches, and the field map and mask index the
        state's columns and bins. The tables' carrier follows the grid kind: an
        envelope grid needs one of ``grids.n_to`` samples (SEP 8 section 4.9); a field
        grid carries none and forms the Kerr term's harmonics whole
        (``tables.kerr_harmonics``). Without a Kerr term ``tables.kerr_harmonics`` keeps
        its default, True, on either kind. What the route admits beside its tables, the
        run's statistics included, is checked once the shapes are
        (:meth:`_check_crystal_contract`).
        """
        n_modes, n_pol, n_omega = self.shape
        if n_pol != 2:
            msg = (
                "a crystal route's state carries its two forward branches as n_pol = "
                f"2, got shape {self.shape}"
            )
            raise TranslationError(msg)
        if self.initial.field0.shape != self.shape:
            msg = (
                f"initial.field0 has shape {self.initial.field0.shape}, expected "
                f"{self.shape} on a crystal route"
            )
            raise TranslationError(msg)
        if (tables.field_map.shape, tables.admitted.shape) != (
            (n_modes, 3, 2, n_omega),
            (n_modes, n_omega),
        ):
            msg = (
                f"tables.field_map has shape {tables.field_map.shape} and "
                f"tables.admitted {tables.admitted.shape}, expected "
                f"{(n_modes, 3, 2, n_omega)} and {(n_modes, n_omega)} for a state of "
                f"shape {self.shape}"
            )
            raise TranslationError(msg)
        carrier = tables.carrier
        n_to = self.grids.n_to
        if self.grid_kind == "envelope":
            if carrier is None:
                msg = (
                    "the crystal route on an envelope grid needs tables.carrier, the "
                    "kernel's carrier factor exp(+i omega0 t) on the fine time axis "
                    f"of grids.n_to = {n_to} samples (SEP 8 section 4.9); got None"
                )
                raise TranslationError(msg)
            if carrier.shape != (n_to,):
                msg = (
                    f"tables.carrier has {carrier.size} samples; an envelope grid's "
                    "carrier is sampled on the fine time axis, grids.n_to = "
                    f"{n_to} (SEP 8 section 4.9)"
                )
                raise TranslationError(msg)
            wrong = _carrier_value_refusal(self.grids, carrier)
            if wrong is not None:
                raise TranslationError(wrong)
            if tables.chi3 == 0.0 and not tables.kerr_harmonics:
                msg = (
                    "tables.kerr_harmonics must be True without a Kerr term "
                    "(tables.chi3 = 0.0): it says whether the Kerr term's "
                    "carrier-harmonic groups are formed, and tables without one "
                    "carry the default"
                )
                raise TranslationError(msg)
        else:
            if carrier is not None:
                msg = (
                    "a field grid carries no carrier: tables.carrier must be None on "
                    f"grid_kind {self.grid_kind!r}, got an array of {carrier.size} "
                    "samples"
                )
                raise TranslationError(msg)
            if not tables.kerr_harmonics:
                msg = (
                    "tables.kerr_harmonics must be True on a field grid, whose real "
                    "cubic is evaluated whole; the Kerr term's carrier-harmonic "
                    "groups are skipped only on an envelope grid"
                )
                raise TranslationError(msg)

    def _check_crystal_contract(
        self, tables: CrystalTables, run: _RunPolicy | None
    ) -> None:
        """Refuse what a crystal route admits not beside its tables (SEP 8 6.4, 6.7).

        After the shapes, which every check here indexes by. The field map's zeros off
        the mask are the tables' own check (:meth:`CrystalTables.validate`).

        The temporal rules follow the grid kind. On a field grid a Kerr term
        (``tables.chi3`` nonzero) needs the fine grid's Nyquist bin above twice the
        highest active bin, the assembly's strict rule in its words (SEP 8 section
        6.7). On an envelope grid the crop index places each coarse bin at its offset
        from the carrier (:func:`_envelope_crop_refusal`), and the products obey the
        assembly's rules in absolute bins (:func:`_envelope_product_refusal`). The
        one-half rule on the margin is the tables' own.

        - ``run``: a statistic the route does not admit is refused by name, and any
          periodic one; ``None`` leaves them to :func:`validate_run`.
        """
        if self.grid_kind == "field":
            if tables.chi3 != 0.0:
                grids = self.grids
                kerr = _kerr_temporal_refusal(
                    tables.chi3,
                    n_to=grids.n_to,
                    crop_index=grids.crop_index,
                    active_mask=grids.active_mask,
                    ffac=grids.ffac,
                )
                if kerr is not None:
                    raise TranslationError(kerr)
        else:
            refusal = _envelope_crop_refusal(self.grids) or _envelope_product_refusal(
                self.grids, tables.chi3, kerr_harmonics=tables.kerr_harmonics
            )
            if refusal is not None:
                raise TranslationError(refusal)
        initial = self.initial
        if initial.noise0 is not None or initial.noise_model != "none":
            msg = (
                "the crystal route carries no noise; got noise_model "
                f"{initial.noise_model!r}"
            )
            raise TranslationError(msg)
        order = self.responses.response_order
        if order != (ResponseStage.ACCUMULATE,):
            stages = [str(stage) for stage in order[:-1]]
            msg = (
                "the crystal route admits only the χ⁽²⁾ tensor of its tables; got the "
                f"response stages {stages}"
            )
            raise TranslationError(msg)
        window = self.grids.omega_window
        tapered = np.flatnonzero(window != 1.0)
        if tapered.size:
            first = int(tapered[0])
            msg = (
                "the crystal route refuses the polarisation taper: grids.omega_window "
                f"must be 1 at every bin; {tapered.size} bin(s) are not, the first "
                f"bin {first} holds {float(window[first])!r}"
            )
            raise TranslationError(msg)
        linear = self.linear
        if (
            linear.phi_representation != "constant"
            or linear.separable is not None
            or self.responses.separable is not None
        ):
            msg = (
                "the crystal route's operator is dense and constant: "
                "linear.phi_representation must be 'constant' and linear.separable "
                "and responses.separable None, got "
                f"{linear.phi_representation!r}, a "
                f"{type(linear.separable).__name__} and a "
                f"{type(self.responses.separable).__name__}"
            )
            raise TranslationError(msg)
        self._check_crystal_prefactor()
        stray = int(np.count_nonzero(tables.admitted & ~self.grids.active_mask))
        if stray:
            msg = (
                "the crystal route's tables.admitted must be false outside "
                f"grids.active_mask; {stray} sample(s) are admitted at inactive bins"
            )
            raise TranslationError(msg)
        self._check_crystal_operator(tables)
        self._check_crystal_launch(tables)
        if run is not None and isinstance(self.route, CrystalRoute):
            _refuse_crystal_statistics(run.stats, self.route.kind, self.grid_kind)

    def _check_crystal_operator(self, tables: CrystalTables) -> None:
        """Check the operator carries its tables' rates and group delay (SEP 8 6.4).

        Exactly what the tables fix, in the bits
        :func:`~solprop.translate.crystal.crystal_operator` builds from them: ``D =
        -alpha_E - (alpha_T[c] + alpha_S[b]) / 2`` in the active band off the mask,
        ``-alpha_S[b] / 2`` outside it, and on the mask the real part ``-(alpha_T[c] +
        alpha_S[b]) / 2``, which is exact there because the frame's difference is real
        and its product with ``-i`` has a real part of zero. On the mask the imaginary
        part, ``-(k_z - beta1 omega)``, is not in the tables. ``linear.beta1`` is a
        constant table of ``tables.beta1``.
        """
        linear = self.linear
        beta1 = linear.beta1
        if beta1 is None:
            msg = (
                "the crystal route's linear.beta1 is None; it must be a constant table "
                f"of tables.beta1 = {tables.beta1!r} s/m"
            )
            raise TranslationError(msg)
        coefficients = beta1.coefficients
        if np.any(coefficients[:, 1:] != 0.0):
            msg = (
                "the crystal route's linear.beta1 must be constant along z, a table of "
                f"tables.beta1 = {tables.beta1!r} s/m; it has coefficients of degree "
                "1 or more that are not zero"
            )
            raise TranslationError(msg)
        differ = np.flatnonzero(coefficients[:, 0] != tables.beta1)
        if differ.size:
            msg = (
                "the crystal route's linear.beta1 must equal tables.beta1 = "
                f"{tables.beta1!r} s/m; interval {int(differ[0])} holds "
                f"{float(coefficients[differ[0], 0])!r}"
            )
            raise TranslationError(msg)
        phi = linear.phi_constant
        assert phi is not None
        active = self.grids.active_mask
        # (n_modes, 1, n_omega) over the branches, as crystal_operator forms it.
        half = ((tables.transverse_rate[:, None] + tables.spectral_rate[None, :]) / 2)[
            :, None, :
        ]
        admitted = tables.admitted[:, None, :]
        real = np.where(admitted, -half, -tables.evanescent_rate - half)
        real = np.where(active, real, -tables.spectral_rate / 2)
        differ = (np.real(phi) != real) | (~admitted & (np.imag(phi) != 0.0))
        if not np.any(differ):
            return
        column, branch, bin_ = (int(index) for index in np.argwhere(differ)[0])
        expected = complex(real[column, 0, bin_])
        if not active[bin_]:
            place, shown = "outside the active band", repr(expected)
        elif tables.admitted[column, bin_]:
            place, shown = "on the mask", f"a real part of {expected.real!r}"
        else:
            place, shown = "in the active band off the mask", repr(expected)
        msg = (
            "the crystal route's linear.phi_constant must be what its tables give, "
            "exactly: -evanescent_rate - (transverse_rate[c] + spectral_rate[b]) / 2 "
            "in the active band off the mask, -spectral_rate[b] / 2 outside it, and a "
            "real part of -(transverse_rate[c] + spectral_rate[b]) / 2 on the mask; "
            f"{int(np.count_nonzero(differ))} sample(s) are not, the first (column "
            f"{column}, branch {branch}, bin {bin_}, {place}) holds "
            f"{complex(phi[column, branch, bin_])!r}, expected {shown}"
        )
        raise TranslationError(msg)

    def _check_crystal_prefactor(self) -> None:
        """Check the crystal prefactor is the one of its bins, exactly (SEP 8 6.4).

        ``-i omega crop / (2 eps0 c)`` on the active band and 0 outside it, at every
        column and branch: the constant the translation builds from the same bits.
        """
        grids = self.grids
        expected = crystal_prefactor_values(
            grids.omega, grids.active_mask, grids.crop_scale
        )
        constant = self.responses.prefactor_constant
        if constant is None:
            msg = (
                "the crystal route needs its constant prefactor, "
                "responses.prefactor_constant, -i omega crop / (2 eps0 c) per bin; "
                "responses.prefactor_representation is "
                f"{self.responses.prefactor_representation!r} with none"
            )
            raise TranslationError(msg)
        differ = constant != expected
        if np.any(differ):
            column, branch, bin_ = (int(index) for index in np.argwhere(differ)[0])
            msg = (
                "the crystal route's responses.prefactor_constant must be -i omega "
                "crop / (2 eps0 c) on the active band and 0 outside it, exactly, at "
                f"every column and branch; {int(np.count_nonzero(differ))} sample(s) "
                f"are not, the first (column {column}, branch {branch}, bin {bin_}) "
                f"holds {complex(constant[column, branch, bin_])!r}, expected "
                f"{complex(expected[bin_])!r}"
            )
            raise TranslationError(msg)

    def _check_crystal_launch(self, tables: CrystalTables) -> None:
        """Refuse a launch with any sample off the mask or outside the product box.

        Exactly zero there (SEP 8 sections 4.5 and 6.7), as
        :func:`_refuse_crystal_launch` states it. A state handed over from an earlier
        stage is exempt from the box and held to the mask alone (SEP 62 section 4.8).
        """
        allowed = tables.admitted[:, np.newaxis, :]
        if not tables.handed_over:
            allowed = allowed & tables.product_box[:, np.newaxis, np.newaxis]
        _refuse_crystal_launch(self.initial.field0, allowed, box=not tables.handed_over)

    def _check_channel_mask(self, mask: Bool[np.ndarray, "n_modes n_omega"]) -> None:
        """Refuse a general route's channel mask that is not inside the active band.

        Each row is the active band from a channel's limit up (SEP 55): it covers the
        state's frequency axis, holds no bin outside the active band, and has no gap,
        so that it is one interval reaching the top of the band; the first channel,
        which sets the frame, has the whole band.
        """
        active = self.grids.active_mask
        if mask.shape != (self.shape[0], active.size):
            msg = (
                f"a general route's channel_mask is ({self.shape[0]}, "
                f"{active.size}), one row per channel over the state's bins; got "
                f"{mask.shape}"
            )
            raise TranslationError(msg)
        if np.any(mask & ~active):
            msg = "a general route's channel_mask holds a bin outside the active band"
            raise TranslationError(msg)
        empty = np.flatnonzero(~np.any(mask, axis=1))
        if empty.size:
            msg = (
                f"a general route's channel_mask holds no bin for channel(s) "
                f"{', '.join(str(int(one)) for one in empty)}: a channel present "
                "nowhere is not carried at all"
            )
            raise TranslationError(msg)
        if not np.array_equal(mask[0], active):
            msg = (
                "a general route's first channel sets the frame and has the whole "
                "active band, and its channel_mask row does not"
            )
            raise TranslationError(msg)
        # A row is the active band above one frequency: once a bin is present, every
        # active bin above it is.
        order = np.argsort(self.grids.omega)
        rows = mask[:, order]
        seen = np.maximum.accumulate(rows, axis=1)
        if np.any(seen & active[order] & ~rows):
            msg = (
                "a general route's channel_mask row is not the active band from one "
                "limit up: a channel present at a bin is present at every active bin "
                "above it"
            )
            raise TranslationError(msg)

    def _check_integrator(self, stepper: StepperSettings) -> None:
        """Refuse what the low-storage march does not step, by name (SEP 24 section 5).

        Its half-step flows are exact exponentials of commuting diagonal values, so a
        coupled flow, whose flows are not, would leave an error outside the
        Runge-Kutta order; the TDSE response is the Adams route's alone.
        """
        method = stepper.integrator
        if not isinstance(method, LowStorageRungeKutta):
            return
        if self.linear.coupled_flow is not None:
            msg = (
                f"the {method.name} march steps a diagonal linear flow only: a coupled "
                "flow's half-step flows are not exponentials of commuting values, and "
                "their error would lie outside the Runge-Kutta order. Step it with "
                "RungeKutta() or Multistep(formulation='exponential')"
            )
            raise TranslationError(msg)
        if tdse_of(self.route) is not None:
            msg = (
                f"the {method.name} march does not step the TDSE response, which "
                "runs on the Adams route alone; use Multistep()"
            )
            raise TranslationError(msg)

    def _tdse_route_departures(self, stepper: StepperSettings | None) -> list[str]:
        """Return how the problem departs from the TDSE's route, each by name."""
        flags = self.flags
        checks = [
            (self.grid_kind != "field", "an envelope grid"),
            (self.shape[:2] != (1, 1), "more than one mode or polarisation"),
            (self.transform.n_pol != 1, "a polarised transform"),
            (flags.mode_averaged, "a mode-averaged transform"),
            # The input draw is part of the launch and drives the atom with it; the
            # modified one is kept apart and is not (SEP 37, section 6).
            (self.initial.noise_model == "modified", "the 'modified' noise model"),
            (flags.has_plasma, "a plasma response"),
            (flags.has_raman, "a Raman response"),
            (self.linear.coupled_flow is not None, "a coupled linear flow"),
        ]
        if stepper is not None:
            checks += [
                (
                    not isinstance(stepper.integrator, Multistep),
                    "a method other than Adams",
                ),
                (stepper.interpolate_planes, "interpolated save planes"),
                (stepper.schedule is not None, "a fixed schedule"),
            ]
        scheme = self.responses.absorber_scheme
        checks.append(
            (
                scheme != "nonlinear",
                f"the {scheme!r} absorber scheme (it takes the in-stage 'nonlinear' "
                "one)",
            )
        )
        return [reason for failed, reason in checks if failed]

    def _check_tdse(self, source: TDSESource, stepper: StepperSettings | None) -> None:
        """Refuse a manually constructed atomic seam outside the admitted route.

        - ``stepper``: the run's stepper section; ``None`` leaves the method to
          :func:`validate_run`.
        """
        descriptor = source.descriptor
        reasons = self._tdse_route_departures(stepper)
        if reasons:
            msg = (
                "TDSE requires the scalar resolved modal Adams route, not "
                f"{', '.join(reasons)}"
            )
            raise TranslationError(msg)
        if (
            descriptor.samples != self.grids.n_to
            or descriptor.spacing != self.grids.dt_fine
            or descriptor.time_origin != -self.grids.n_to * self.grids.dt_fine / 2
        ):
            raise TranslationError(
                "TDSE descriptor sampling differs from the response grid"
            )
        if descriptor.gated:
            configuration = json.loads(descriptor.configuration_json)
            collar = Collar(**configuration["lattice"]["time_collar"])
            times = (
                np.arange(self.grids.n_to) - self.grids.n_to / 2
            ) * self.grids.dt_fine
            if not np.array_equal(self.grids.t_window_fine, collar.window(times)):
                raise TranslationError(
                    "TDSE source collar differs from its recorded policy"
                )
        if descriptor.gated:
            certificate = steady_current_certificate(
                descriptor, self.grids.omega, self.grids.active_mask
            )
            if not certificate <= STEADY_CURRENT_CERTIFICATE_LIMIT:
                raise TranslationError(
                    "the gated TDSE source is not certified on this "
                    "lattice and band: its steady-current certificate "
                    f"{certificate:.3g} exceeds {STEADY_CURRENT_CERTIFICATE_LIMIT:g}: "
                    "the sampled tapers do not resolve the gate; widen the tapers or "
                    "refine the response lattice (TDSESampling)"
                )
        expected = np.where(
            self.grids.active_mask, -self.grids.crop_scale / (2 * EPS0 * C), 0.0
        )
        if source.current_numerator.shape != self.shape or not np.array_equal(
            source.current_numerator, expected[None, None, :]
        ):
            raise TranslationError(
                "TDSE current numerator differs from the physical coefficient"
            )
        cubic = self.responses.kerr_coefficients
        if descriptor.kerr_model in ("optmat_cubic", "optmat_complement"):
            if cubic is None or cubic.cubic_form != "real" or cubic.analytic_signal:
                raise TranslationError(
                    f"TDSE {descriptor.kerr_model} requires its real full cubic "
                    "coefficient"
                )
        elif cubic is not None:
            raise TranslationError(
                "TDSE shadow/native model must not also own an optmat cubic"
            )
        if self.responses.dispersive_kerr is not None:
            raise TranslationError(
                "TDSE owns the complete electronic response of its gas and refuses a "
                "dispersive Kerr response beside it"
            )

    def _check_arrays(self, run: _RunPolicy | None) -> None:
        """Check every stored array is finite, contiguous, read-only and typed.

        The initial state alone may be strided (:data:`_STRIDED_LEAVES`).

        - ``run``: the run's stepper section and statistics, whose arrays are held to
          the same rules under their names ``stepper`` and ``stats_spec``; ``None``
          checks the problem's alone.
        """
        for name, values in _walk_arrays(self, run):
            if not values.flags.c_contiguous and name not in _STRIDED_LEAVES:
                msg = f"{name} is not C-contiguous; a kernel indexes it directly"
                raise TranslationError(msg)
            if values.flags.writeable:
                msg = f"{name} is writeable; arrays crossing the seam are frozen"
                raise TranslationError(msg)
            allowed = (
                _SEAM_DTYPES
                + ((np.int32,) if name in _INT32_LEAVES else ())
                + ((np.uint8,) if name in _UINT8_LEAVES else ())
            )
            if values.dtype not in allowed:
                msg = (
                    f"{name} has dtype {values.dtype}; the contract carries float64, "
                    "complex128, bool and intp, and int32 and uint8 only at the "
                    "leaves it declares"
                )
                raise TranslationError(msg)
            if name in _UNBOUNDED_LEAVES and not np.any(np.isnan(values)):
                continue
            if values.dtype != np.bool_ and not np.all(np.isfinite(values)):
                bad = int(np.sum(~np.isfinite(values)))
                msg = f"{name} has {bad} of {values.size} entries that are not finite"
                raise TranslationError(msg)
        for name in ("inband_mask", "active_mask", "norm_mask"):
            mask = getattr(self.grids, name)
            if mask.dtype != np.bool_:
                msg = f"grids.{name} must be Boolean, got {mask.dtype}"
                raise TranslationError(msg)

    def _check_shapes(self) -> None:
        """Check every array agrees with the canonical state shape."""
        n_modes, n_pol, n_omega = self.shape
        # First: a state that carries the components the transform resolves too fails
        # every shape below, and this names why.
        if self.transform.n_pol * n_pol > MAX_N_POL:
            msg = (
                f"transform resolves {self.transform.n_pol} transverse components and "
                f"the state carries {n_pol}; the components belong to one of the two "
                "and not to both (solprop.modes.collection.ModeCollection."
                "with_polarisations builds the polarisation-resolved mode set a "
                "component-resolving transform expects)"
            )
            raise TranslationError(msg)
        if self.initial.field0.shape != self.shape:
            msg = (
                f"initial.field0 has shape {self.initial.field0.shape}, expected "
                f"{self.shape}"
            )
            raise TranslationError(msg)
        if self.grids.n_omega != n_omega:
            msg = (
                f"grids.omega has {self.grids.n_omega} bins, expected {n_omega} to "
                "match the state"
            )
            raise TranslationError(msg)
        value = self.linear.value_shape
        if value != self.shape:
            msg = f"linear carries values of shape {value}, expected {self.shape}"
            raise TranslationError(msg)
        value = self.responses.prefactor_value_shape
        if value != (n_modes, n_pol, n_omega):
            msg = (
                f"responses.prefactor carries values of shape {value}, expected "
                f"{(n_modes, n_pol, n_omega)}"
            )
            raise TranslationError(msg)
        self._check_prefactor_constant()
        if self.transform.n_modes != n_modes:
            msg = (
                f"transform carries {self.transform.n_modes} modes, expected {n_modes}"
            )
            raise TranslationError(msg)
        for name, expected in (
            ("temporal_absorber", self.grids.n_t),
            ("temporal_absorber_fine", self.grids.n_to),
        ):
            rate = getattr(self.responses, name)
            if rate is not None and rate.size != expected:
                msg = f"responses.{name} has {rate.size} samples, expected {expected}"
                raise TranslationError(msg)

    def _check_power_weight(self) -> None:
        """Require a positive modal weight representation with matching shape."""
        linear = self.linear
        kind = linear.power_weight_representation
        table = linear.power_weight
        expansion = linear.power_weight_expansion
        constant = linear.power_weight_constant
        if isinstance(self.route, CrystalRoute):
            if any(value is not None for value in (kind, table, expansion, constant)):
                msg = (
                    "power_weight must be absent on a crystal route, whose branches "
                    f"carry the equal-flux measure; got representation {kind!r}"
                )
                raise TranslationError(msg)
            return
        if self.transform.geometry is not None:
            if any(value is not None for value in (kind, table, expansion, constant)):
                msg = "power_weight must be absent for spatial geometry"
                raise TranslationError(msg)
            return
        if (
            kind not in ("constant", "expansion", "table")
            or (table is not None) != (kind in ("constant", "table"))
            or (expansion is not None) != (kind == "expansion")
            or (constant is not None) != (kind == "constant")
        ):
            msg = "power_weight representation and present arrays disagree"
            raise TranslationError(msg)
        value = expansion if expansion is not None else table
        assert value is not None
        if value.value_shape != self.shape:
            msg = f"power_weight shape {value.value_shape} does not match {self.shape}"
            raise TranslationError(msg)
        for z in value.z_span:
            if np.any(value(z) <= 0):
                msg = "power_weight must be positive"
                raise TranslationError(msg)
        if constant is not None and (
            table is None
            or table.degrees.tolist() != [0]
            or constant.shape != self.shape
            or not np.array_equal(table(0.0), constant)
        ):
            msg = "power_weight_constant must match its degree-zero table"
            raise TranslationError(msg)

    def _check_spatial(self, run: _RunPolicy | None) -> None:
        """Check spatial geometry and the shared separable representation agree.

        - ``run``: the run's stepper section and statistics; ``None`` leaves the
          propagator mode to :func:`validate_run`.
        """
        geometry = self.transform.geometry
        separable = self.linear.separable
        if self.responses.separable is not separable:
            msg = "linear and responses must share the same separable coefficients"
            raise TranslationError(msg)
        if separable is not None:
            if geometry is None or geometry.kind not in ("free", "slab"):
                msg = "a separable spatial operator requires free or slab geometry"
                raise TranslationError(msg)
            if not np.array_equal(separable.active, self.grids.active_mask):
                msg = "separable active mask must match the temporal grid"
                raise TranslationError(msg)
            if geometry.kind == "slab":
                self._check_slab(separable)
            else:
                if separable.kappa_sq is not None:
                    msg = "separable kappa_sq belongs to the slab geometry alone"
                    raise TranslationError(msg)
                kx, ky = geometry.spectral_axes
                expected = (kx[None, :] ** 2 + ky[:, None] ** 2).reshape(-1)
                if not np.array_equal(separable.kperp_sq, expected):
                    msg = (
                        "separable kperp_sq must match the spatial FFT axes with x "
                        "fastest"
                    )
                    raise TranslationError(msg)
        # A crystal route's dense operator is checked with its tables
        # (_check_crystal_contract); it takes the free kinds' propagator rule, on every
        # kind (SEP 8 section 6.4 item 3).
        kind = None if geometry is None else geometry.kind
        spatial = kind in ("free", "slab")
        crystal = isinstance(self.route, CrystalRoute)
        if spatial and not crystal and separable is None:
            msg = (
                f"{kind} propagation requires a constant separable "
                "operator; varying media are unsupported"
            )
            raise TranslationError(msg)
        if run is not None and (spatial or crystal):
            self.check_propagator_mode("crystal" if crystal else str(kind), run.stepper)

    @staticmethod
    def check_propagator_mode(name: str, stepper: StepperSettings) -> None:
        """Refuse ``"tabulate"`` on a free, slab or crystal route but under low storage.

        Parameters
        ----------
        name : str
            The route's kind, as the refusal names it: ``"free"``, ``"slab"`` or
            ``"crystal"``.
        stepper : solprop.stepper.settings.StepperSettings
            The run's stepper settings.

        Raises
        ------
        TranslationError
            If `stepper` asks for ``propagator_mode="tabulate"`` with an integrator
            other than :class:`~solprop.stepper.low_storage.LowStorageRungeKutta`.

        Examples
        --------
        >>> from solprop.stepper import DOPRI5, PIController
        >>> from solprop.stepper.settings import StepperSettings
        >>> from solprop.translate.problem import PropagationProblem
        >>> stepper = StepperSettings(
        ...     DOPRI5, PIController(rtol=1e-6, atol=1e-12), 1e-9, 1e-4, 1e-5, 1.1,
        ...     None, [1e-3], "tabulate")
        >>> PropagationProblem.check_propagator_mode("crystal", stepper)
        Traceback (most recent call last):
        ...
        solprop.exceptions.TranslationError: crystal propagation refuses ...
        """
        # The low-storage march tabulates one volume, exp(h D / 2), which every
        # step of a fixed schedule reuses (SEP 24 section 4.3); the Runge-Kutta
        # march's six fractions would need twelve.
        if stepper.propagator_mode == "tabulate" and not isinstance(
            stepper.integrator, LowStorageRungeKutta
        ):
            msg = (
                f"{name} propagation refuses propagator_mode='tabulate' "
                "except under LowStorageRungeKutta(); use 'recompute'"
            )
            raise TranslationError(msg)

    def _check_slab(self, separable: SeparableOperator) -> None:
        """Check the hybrid planar operator against its geometry and transform.

        - ``separable``: the shared coefficients, which must carry one wall term per
          channel.
        """
        geometry = self.transform.geometry
        assert geometry is not None
        n_channels = self.transform.synthesis.shape[1]
        if separable.kappa_sq is None or separable.n_channels != n_channels:
            msg = (
                "slab propagation requires separable kappa_sq with one row per "
                f"channel of the transform ({n_channels})"
            )
            raise TranslationError(msg)
        (k_y,) = geometry.spectral_axes
        if not np.array_equal(separable.kperp_sq, np.repeat(k_y**2, n_channels)):
            msg = (
                "separable kperp_sq must be k_y**2 per column with the channel fastest"
            )
            raise TranslationError(msg)

    def _check_prefactor_constant(self) -> None:
        """Check a present constant prefactor against the representation beside it.

        The fast path is a claim about the prefactor's own representation, not about
        the operator: a table must be one interval of degree zero, an
        expansion one term, and either must hold this array, so that a backend taking
        the array sees what a Clenshaw pass would.
        """
        constant = self.responses.prefactor_constant
        if constant is None:
            return
        table = self.responses.prefactor
        expansion = self.responses.prefactor_expansion
        if table is not None and (
            table.degrees.size != 1 or int(table.degrees[0]) != 0
        ):
            msg = (
                "responses.prefactor_constant is present but the prefactor table "
                f"has {table.degrees.size} interval(s) of degree up to "
                f"{int(table.degrees.max())}; the fast path is only for a prefactor "
                "that does not vary along z"
            )
            raise TranslationError(msg)
        if expansion is not None and expansion.n_terms != 1:
            msg = (
                "responses.prefactor_constant is present but the prefactor expansion "
                f"has {expansion.n_terms} terms; the fast path is only for a prefactor "
                "that does not vary along z"
            )
            raise TranslationError(msg)
        # Evaluated from the representation itself and not through `prefactor_at`,
        # which would hand back the very array under test.
        low = self.responses.prefactor_span[0]
        sampled = (
            expansion(low)
            if expansion is not None
            else cast("PiecewiseChebyshev", table)(low)
        )
        # The same object means agreement: the constant was taken from this table's
        # own evaluation at the start of its span, which the table keeps and returns
        # again. A non-finite constant was refused by `_check_arrays`, which runs
        # before this, so `allclose` of the array with itself could only say yes, at
        # the cost of temporaries of its size.
        if sampled is not constant and not np.allclose(
            sampled, constant, rtol=1e-12, atol=0.0
        ):
            msg = (
                "responses.prefactor_constant does not agree with the prefactor "
                "representation it stands in for"
            )
            raise TranslationError(msg)

    def _check_collar_stability(self, stepper: StepperSettings) -> None:
        """Refuse a step the run cannot avoid that is too long for an in-stage collar.

        The ``"nonlinear"`` absorber scheme makes the collar's largest rate an
        eigenvalue of the linearised problem, so an explicit method must keep
        ``h alpha / 2`` inside its stability region
        (:func:`solprop.boundaries.stable_step`). An
        *adaptive* run finds that for itself -- it costs steps rather than correctness,
        and only until the limit is above the step accuracy wants -- and is not
        refused. Two configurations cannot find it: a replayed schedule, whose steps are
        already fixed, and a floor ``dz_min`` set above the limit. Past the limit the
        collar amplifies the field it should absorb, and the run diverges, so they are
        refused rather than run.
        """
        geometry = self.transform.geometry
        if geometry is not None and np.any(geometry.absorber_rate):
            self._check_spatial_collar_stability(stepper)
            self._check_collar_crossing(stepper)
            return
        rate = self.responses.temporal_absorber
        if rate is None or self.responses.absorber_scheme != "nonlinear":
            return
        radius = self._stability_radius(stepper)
        limit = stable_step(rate) * radius / STABILITY_RADIUS
        schedule = stepper.schedule
        longest, source = (
            (float(np.max(schedule.steps)), "the replayed schedule's longest step")
            if schedule is not None
            else (stepper.dz_min, "the step floor dz_min")
        )
        if longest <= limit:
            return
        printed = _printed_down(limit)
        advice = (
            _history_replay_advice(printed, split_step=True, integrator=True)
            if schedule is not None
            else ""
        )
        msg = (
            f"{source} is {longest:.3e} m and the temporal collar is stable in the "
            f"nonlinear absorber scheme only up to {printed} m: the collar reaches "
            f"{float(np.max(rate)):.3e} 1/m, and an explicit method needs "
            f"h alpha / 2 below {radius}, so the run would diverge. "
            "Take shorter steps, weaken the collar with a larger boundary_length, "
            f"{self._runge_kutta_advice(stepper)}or "
            'ask for absorber_scheme="split_step", which integrates the rate exactly '
            "and is unconditionally stable at the cost of first-order convergence."
            f"{advice}"
        )
        raise TranslationError(msg)

    def _check_exponent_budget(self, stepper: StepperSettings) -> None:
        """Refuse a step the run cannot shrink whose propagator factor overflows.

        SEP 22 section 4.5, on the separable operator: a replayed schedule's longest
        step, or the floor ``dz_min``, ``h``, forms ``exp(h lambda)`` with ``lambda``
        the larger of the loss bound and ``sigma`` times the gain bound
        (:func:`solprop.translate.spatial.rate_bounds`), ``sigma`` being one for the
        Runge-Kutta and low-storage marches and ``q + 1`` for an Adams method of
        largest order ``q``, whose exponential carry spans that many steps. Past
        ``log(DBL_MAX)`` the factor is infinite on the first such step, so the run
        cannot complete and is refused; past nine tenths of it the run completes only
        while its field stays small, and translation warns. An adaptive run is held to
        the budget only at its floor ``dz_min``; above it, its controller rejects a
        non-finite trial and shrinks. The radial kind carries a dense operator and
        forms the same inverse factor from it, so it is bounded by
        :func:`solprop.translate.radial.radial_rate_bounds` instead (SEP 22, Q16), as
        is a crystal route's dense operator on every kind (SEP 8 section 6.4 item 2).

        The modal kinds are not checked because they need no check: a mode's loss
        reaches ``D`` through :func:`solprop.linear.dispersion_operator`, whose default
        :class:`solprop.linear.LossPolicy` clamps the power attenuation to
        ``2 * MAX_ATTENUATION_EXPONENT / length``, so no step within the run's length
        forms an amplitude exponent past 708, below ``log(DBL_MAX)``. Outside that
        reason, and so unchecked here: gain, which the policy lets through; a
        ``max_alpha`` raised above the default limit; and the absorber's rates, which
        are added to ``D`` after the clamp.
        """
        operator = self.linear.separable
        geometry = self.transform.geometry
        if isinstance(self.route, CrystalRoute):
            bounds = radial_rate_bounds(self.linear)
            attenuation = "the crystal operator's attenuation"
        elif operator is not None:
            bounds = rate_bounds(operator)
            attenuation = "the medium's attenuation"
        elif geometry is not None and geometry.kind == "radial":
            bounds = radial_rate_bounds(self.linear)
            attenuation = "the radial operator's attenuation"
        else:
            return
        schedule = stepper.schedule
        step, source = (
            (float(np.max(schedule.steps)), "replayed step")
            if schedule is not None
            else (stepper.dz_min, "step floor dz_min")
        )
        method = stepper.integrator
        span = method.order + 1 if isinstance(method, Multistep) else 1
        rate = max(bounds.loss, span * bounds.gain)
        exponent = step * rate
        if exponent <= EXPONENT_BUDGET * LOG_DBL_MAX:
            return
        message = _budget_message(source, step, bounds, span, exponent, attenuation)
        if exponent > LOG_DBL_MAX:
            raise TranslationError(
                message
                + " that overflows; "
                + _budget_remedy(step, bounds, span, LOG_DBL_MAX, attenuation)
            )
        warnings.warn(
            message
            + f" within a tenth of the overflow limit exp({LOG_DBL_MAX:.2f}): the run "
            "completes only while the field stays below exp of the difference; "
            + _budget_remedy(
                step, bounds, span, EXPONENT_BUDGET * LOG_DBL_MAX, attenuation
            ),
            ExponentBudgetWarning,
            stacklevel=5,
        )

    @staticmethod
    def _runge_kutta_advice(stepper: StepperSettings) -> str:
        """Name the Runge-Kutta march where an Adams method's interval is the limit.

        - Returns: a clause ending in ", " for an Adams run, otherwise empty.
        """
        if not isinstance(stepper.integrator, Multistep):
            return ""
        return (
            f"step with integrator=RungeKutta(), whose interval is {STABILITY_RADIUS}, "
        )

    @staticmethod
    def _stability_radius(stepper: StepperSettings) -> float:
        """Return the stepper's negative-real stability interval for a damping term.

        DOPRI5's :data:`solprop.boundaries.STABILITY_RADIUS`, the Adams method's far
        smaller one at its highest order (SEP 16 admits Adams schedules), or RK4's
        2.785 under the low-storage march (SEP 24 section 4.6).
        """
        method = stepper.integrator
        if method is None:
            return STABILITY_RADIUS
        return min(STABILITY_RADIUS, method.real_stability_interval)

    def _check_spatial_collar_stability(self, stepper: StepperSettings) -> None:
        """Refuse a step past the spatial collar's limit in the energy-weighted basis.

        The step checked is a replayed schedule's longest, or else the step floor.
        """
        geometry = self.transform.geometry
        if geometry is None:
            return
        # Weighted inverse synthesis is T for the radial QDHT. F is its weighted
        # adjoint, so the damping operator is negative semidefinite and its largest
        # rate is at most max(alpha)*||T||_2^2. Include the SVD/scale rounding model;
        # exact orthogonality is neither assumed nor enforced.
        operations = 128 * self.transform.n_modes
        rounding = operations * np.finfo(float).eps
        rounding /= 1 - rounding
        if geometry.kind == "radial":
            inverse = self.transform.synthesis / self.grids.pad_scale
            weighted = (
                np.sqrt(geometry.spatial_weights)[:, None]
                * inverse
                / np.sqrt(geometry.spectral_weights)[None, :]
            )
            factor = (float(np.linalg.norm(weighted, ord=2)) * (1 + rounding)) ** 2
        else:
            factor = 1 + rounding
        largest = float(np.max(geometry.absorber_rate)) * factor
        temporal = self.responses.temporal_absorber_fine
        if temporal is not None and self.responses.absorber_scheme == "nonlinear":
            largest += float(np.max(temporal))
        limit = 2 * self._stability_radius(stepper) / largest
        schedule = stepper.schedule
        longest = stepper.dz_min if schedule is None else float(np.max(schedule.steps))
        if longest > limit:
            printed = _printed_down(limit)
            advice = (
                _history_replay_advice(printed, split_step=False, integrator=True)
                if schedule is not None
                else ""
            )
            msg = (
                f"the fixed step or step floor {longest:.3e} m exceeds the spatial "
                f"collar stability limit {printed} m (effective power rate at most "
                f"{largest:.3e} 1/m). Take shorter steps, "
                f"{self._runge_kutta_advice(stepper)}or widen the collar (a larger "
                "collar_fraction designs a weaker one); the spatial absorber is "
                f"always in-stage and cannot use split_step.{advice}"
            )
            raise TranslationError(msg)

    def _check_collar_crossing(self, stepper: StepperSettings) -> None:
        """Refuse a fixed schedule a requested collar cannot be accurate under.

        SEP 40 section 4.7: a fixed in-stage schedule is checked at the crossing
        limit's ``c_x = 0.15`` (:data:`solprop.spatial_absorber.CROSSING_FIXED`),
        because it is bound first by damping accuracy, ``alpha0 h / 2 <= 1.3``
        (:data:`solprop.spatial_absorber.DAMPING_BOUND`). An adaptive run is held to
        the crossing limit through ``dz_max`` instead (:func:`assemble`).
        """
        design = transverse_of(self.route)
        schedule = stepper.schedule
        if design is None or not design.has_collar or schedule is None:
            return
        longest = float(np.max(schedule.steps))
        crossing = design.crossing_step * CROSSING_FIXED / CROSSING_ADAPTIVE
        damping = 2.0 * DAMPING_BOUND / design.alpha0
        bound, name = min(
            (crossing, "the collar-crossing limit"), (damping, "the damping bound")
        )
        if longest > bound:
            printed = _printed_down(bound)
            advice = _history_replay_advice(printed, split_step=False, integrator=False)
            msg = (
                f"the fixed schedule's longest step {longest:.3e} m exceeds {name} of "
                f"the requested collar, {printed} m (SEP 40 section 4.7): a step "
                "that long could carry the protected band across the collar unseen or "
                "damp it inaccurately. Take shorter steps, or an adaptive run, which "
                f"the crossing limit holds.{advice}"
            )
            raise TranslationError(msg)

    def _check_carrier(self) -> None:
        """Check the harmonic carrier against the Kerr term that needs it."""
        wanted = self.responses.harmonic_carrier
        if (self.grids.carrier_2w0 is not None) != wanted:
            msg = (
                "grids.carrier_2w0 must be present exactly when a third-harmonic Kerr "
                "term, constant or dispersive, is compiled; the term is "
                f"{'present' if wanted else 'absent'} "
                f"and the carrier is "
                f"{'present' if self.grids.carrier_2w0 is not None else 'absent'}"
            )
            raise TranslationError(msg)

    def _check_plasma(self) -> None:
        """Validate every channel and its identity with the reported rate tuple."""
        responses = self.responses
        if bool(responses.plasma_channels):
            plasma_source_record(self.grids)
        channels = responses.population_channels
        if not channels:
            return
        expected_grid = "envelope" if responses.envelope_plasma is not None else "field"
        if self.grid_kind != expected_grid:
            raise TranslationError(
                f"the compiled plasma requires a {expected_grid!r} grid, "
                f"got {self.grid_kind!r}"
            )
        if len(responses.ionisation_table) != len(channels):
            raise TranslationError(
                "ionisation_table must contain one rate per plasma channel"
            )
        seen = set()
        for channel, table in zip(channels, responses.ionisation_table, strict=True):
            if channel.label in seen or channel.label not in responses.labels:
                raise TranslationError(
                    f"invalid or duplicate plasma channel label {channel.label!r}"
                )
            seen.add(channel.label)
            if channel.rate is not table:
                raise TranslationError(
                    "ionisation_table is not the rate table plasma channel "
                    f"{channel.label!r} carries"
                )
            if float(table(0.0)) != 0.0:
                raise TranslationError(
                    f"plasma channel {channel.label!r}: rate must be zero at zero field"
                )
            _check_scalar_domain(channel.density, f"density:{channel.label}")
            _check_scalar_domain(
                channel.preionisation, f"preionisation:{channel.label}", upper=1.0
            )

    def _check_envelope_factors(self) -> None:
        """Bind source multipliers to the coarse absolute-frequency axis."""
        assembly = self.responses.envelope_plasma
        if assembly is None:
            return
        factors = assembly.factors
        active = self.grids.active_mask & (self.grids.omega > 0)
        if factors.omega0 != self.grids.omega0 or not np.array_equal(
            factors.active, active
        ):
            raise TranslationError("envelope source factors disagree with the grid")
        inverse = np.zeros_like(self.grids.omega)
        inverse[active] = 1 / (
            self.grids.omega[active]
            if factors.carrier_policy == "absolute-frequency"
            else self.grids.omega0
        )
        if not np.array_equal(
            factors.drude, -(inverse * inverse)
        ) or not np.array_equal(factors.loss, -1j * inverse):
            raise TranslationError("envelope source factors have incorrect multipliers")

    def _check_raman(self) -> None:
        """Check every Raman component's shape, amplitude and compatible drive."""
        terms = self.responses.raman_terms
        if not terms:
            return
        if self.transform.n_pol * self.shape[1] > 1 and not all(
            term.tensor_capable for term in terms
        ):
            raise TranslationError(
                "vector Raman requires tensor-capable terms; found scalar_only"
            )
        expected = 2 * self.grids.n_to
        seen = set()
        for compiled in terms:
            if compiled.label not in self.responses.labels or compiled.label in seen:
                raise TranslationError(
                    f"invalid or duplicate Raman component label {compiled.label!r}"
                )
            seen.add(compiled.label)
            if compiled.undamped.shape[1] != expected:
                raise TranslationError(
                    f"raman_terms[{compiled.label!r}].undamped has shape "
                    f"{compiled.undamped.shape}, "
                    f"expected (n_terms, {expected}) on the doubled fine grid"
                )
            if compiled.density is None:
                raise TranslationError(
                    f"Raman component {compiled.label!r} needs a density table"
                )
            _check_scalar_domain(compiled.density, f"Raman density:{compiled.label}")
            if self.grid_kind == "field":
                electronic = self.responses.electronic_thg
                if electronic is None or compiled.thg != electronic:
                    raise TranslationError(
                        f"Raman component {compiled.label!r} and Kerr must agree on thg"
                    )
        if len({term.thg for term in terms}) != 1:
            raise TranslationError("Raman component terms must agree on thg")

    def _check_dispersive(self) -> None:
        """Check the dispersive electronic leaf against the grid and the species.

        On the general modal route each channel names a node region of the guide
        rather than a population of the run's material.
        """
        leaf = self.responses.dispersive_kerr
        if leaf is None:
            return
        n_omega_fine = n_omega_for(self.grids.n_to, self.grid_kind)
        if leaf.positive.shape != (n_omega_fine,):
            msg = (
                f"responses.dispersive_kerr is sampled on {leaf.positive.shape[0]} "
                f"bins and the fine {self.grid_kind} grid has {n_omega_fine}"
            )
            raise TranslationError(msg)
        tables = self.transform.modal_tables
        if (leaf.regions is None) != (tables is None):
            raise TranslationError(
                "responses.dispersive_kerr.regions is present exactly on the general "
                "modal route, whose channels act in the guide's node regions"
            )
        if tables is not None and leaf.regions is not None:
            if tables.n_components != MAX_N_COMPONENTS:
                # The backends execute the dispersive channels on the three
                # Cartesian components; translation keeps three beside a gas fill.
                msg = (
                    f"responses.dispersive_kerr acts on {MAX_N_COMPONENTS} Cartesian "
                    f"components and the modal tables carry {tables.n_components}"
                )
                raise TranslationError(msg)
            declared = int(np.max(tables.region_index)) + 1
            if int(np.max(leaf.regions)) >= declared:
                msg = (
                    "responses.dispersive_kerr names region "
                    f"{int(np.max(leaf.regions))} and the node rule declares "
                    f"{declared}"
                )
                raise TranslationError(msg)
        else:
            unknown = sorted(set(leaf.labels) - set(self.responses.labels))
            if unknown:
                msg = f"responses.dispersive_kerr names unknown populations {unknown}"
                raise TranslationError(msg)
        wanted = self.grid_kind == "envelope" and leaf.sector == "full"
        if leaf.carrier != wanted:
            raise TranslationError(
                "responses.dispersive_kerr.carrier must be true exactly for the full "
                "sector on an envelope grid"
            )
        for label, table in zip(leaf.labels, leaf.densities, strict=True):
            _check_scalar_domain(table, f"dispersive Kerr density:{label}")

    def _check_species(self) -> None:
        """Validate the declared species order and all population density tables."""
        responses = self.responses
        labels = responses.labels
        if (
            not labels
            or len(set(labels)) != len(labels)
            or any(not label for label in labels)
        ):
            raise TranslationError("species labels must be nonempty and unique")
        if len(labels) != len(responses.species_names) or len(labels) != len(
            responses.species_densities
        ):
            raise TranslationError(
                "species labels, names and densities must have matching lengths"
            )
        for label, table in zip(labels, responses.species_densities, strict=True):
            _check_scalar_domain(table, f"species density:{label}")
        _check_scalar_domain(responses.density, "total density")
        if (
            responses.kerr_coefficients is not None
            and responses.kerr_coefficients.density is None
        ):
            raise TranslationError("Kerr coefficients need their own density table")

    def _check_modal_leaves(self, run: _RunPolicy | None) -> None:
        """Check the four schema-12 general-guide leaves against the state.

        The contract's tree walk *does* recurse into these records: every array they
        hold is checked for dtype, finiteness, contiguity and ownership like any
        other leaf. What the walk does not do is relate any of them to the canonical
        state, and that is this method's work -- each leaf's type, the channel and
        component counts, the frequency axes and the positions along z.

        - ``run``: the run's stepper section and statistics; ``None`` leaves the run's
          extent along z to :func:`validate_run`.
        """
        n_modes, n_pol, _ = self.shape
        tables = self.transform.modal_tables
        metric = self.linear.modal_metric
        flow = self.linear.coupled_flow
        regional = self.responses.regional_responses
        check_leaf_types(self)
        if tables is not None:
            if self.transform.geometry is not None:
                msg = (
                    "transform.modal_tables is a modal E/H reference and "
                    "transform.geometry is spatial; a problem carries one or the "
                    "other"
                )
                raise TranslationError(msg)
            if n_pol != 1:
                msg = (
                    f"transform.modal_tables carries {MAX_N_COMPONENTS} physical "
                    f"components per channel and the state has n_pol = {n_pol}; a "
                    "general modal guide puts every physical channel, including a "
                    "selected parity partner, in n_modes and keeps n_pol = 1"
                )
                raise TranslationError(msg)
            channels = tables.n_modes
            if channels != n_modes:
                msg = (
                    f"transform.modal_tables describes {channels} channel(s) and the "
                    f"state carries {n_modes}"
                )
                raise TranslationError(msg)
        if metric is not None and metric.n_modes not in (0, n_modes):
            msg = (
                f"linear.modal_metric describes {metric.n_modes} channel(s) and the "
                f"state carries {n_modes}"
            )
            raise TranslationError(msg)
        if metric is not None:  # its rows, before the route's policy reads them
            metric.check_rows()
        if flow is not None and flow.n_modes != n_modes:
            msg = (
                f"linear.coupled_flow couples {flow.n_modes} channel(s) and the state "
                f"carries {n_modes}"
            )
            raise TranslationError(msg)
        if regional is not None:
            if tables is None:
                msg = (
                    "responses.regional_responses indexes the node regions of "
                    "transform.modal_tables, which is absent"
                )
                raise TranslationError(msg)
            regions = int(np.max(tables.region_index)) + 1
            if int(np.max(regional.response_region)) >= regions:
                msg = (
                    "responses.regional_responses names region "
                    f"{int(np.max(regional.response_region))} and the node rule "
                    f"declares {regions}"
                )
                raise TranslationError(msg)
            components = tables.n_components
            if regional.n_components != components:
                msg = (
                    f"responses.regional_responses contracts over "
                    f"{regional.n_components} Cartesian component(s) and "
                    f"transform.modal_tables resolves {components}"
                )
                raise TranslationError(msg)
        self._check_modal_grids(run)

    def _check_modal_grids(self, run: _RunPolicy | None) -> None:
        """Check each general-guide leaf is tabulated on the canonical grids.

        The canonical state lives on the coarse grid, so a leaf's
        ``omega`` is ``grids.omega`` itself -- not a sub-band, not a resampling --
        with the bins outside the guide's active support explicitly zero rather than
        evaluated, and ``modal_tables.omega_fine`` is the problem's fine spectrum.
        The fine axis is not a contract row of its own, so it is pinned by the two
        facts the contract does carry: it is as long as the fine spectrum, and the
        coarse bins sit in it exactly where ``grids.crop_index`` says they do.

        Every leaf tabulated along z must also cover the run, as
        :meth:`_check_tables` requires of every other z table.

        - ``run``: the run's stepper section and statistics, whose last plane the leaves
          must reach; ``None`` checks the axes alone.
        """
        omega = self.grids.omega
        z_end = None if run is None else run.stepper.z_end
        for name, leaf in (
            ("transform.modal_tables", self.transform.modal_tables),
            ("linear.modal_metric", self.linear.modal_metric),
            ("linear.coupled_flow", self.linear.coupled_flow),
        ):
            if leaf is None:
                continue
            if not np.array_equal(leaf.omega, omega):
                msg = (
                    f"{name}.omega is not grids.omega: it carries "
                    f"{leaf.omega.size} frequencies and the canonical coarse grid "
                    f"has {omega.size}, and the values must agree bin for bin, in "
                    "the grid's own order. A general-modal leaf is tabulated on the "
                    "state's own grid, zero outside its active support"
                )
                raise TranslationError(msg)
            low, high = float(leaf.z_edges[0]), float(leaf.z_edges[-1])
            if z_end is not None and (low > 0.0 or high < z_end):
                msg = (
                    f"{name}.z_edges covers [{low}, {high}] m, which does not "
                    f"contain the run [0, {z_end}] m"
                )
                raise TranslationError(msg)
        tables = self.transform.modal_tables
        if tables is None:
            return
        grids = self.grids
        expected = grids.n_to // 2 + 1 if self.grid_kind == "field" else grids.n_to
        if tables.omega_fine.size != expected or not np.array_equal(
            tables.omega_fine[grids.crop_index], omega
        ):
            msg = (
                f"transform.modal_tables.omega_fine carries "
                f"{tables.omega_fine.size} frequencies and the problem's fine "
                f"spectrum has {expected}, with the coarse bins at grids.crop_index"
            )
            raise TranslationError(msg)

    def _check_tables(self, run: _RunPolicy | None) -> None:
        """Check the z tables cover the run, and the schedule contains its targets.

        - ``run``: the run's stepper section and statistics; ``None`` checks the tables
          against each other alone, and leaves the run's extent, its schedule, the
          collar's stability and the exponent budget to :func:`validate_run`.
        """
        edges = self.linear.phi_breakpoints
        if not np.all(np.diff(edges) > 0.0):
            msg = f"linear.phi_breakpoints must be strictly increasing, got {edges}"
            raise TranslationError(msg)
        low, high = self.linear.z_span
        z_end = None if run is None else run.stepper.z_end
        if z_end is not None and (low > 0.0 or high < z_end):
            msg = (
                f"the Phi table covers [{low}, {high}] m, which does not contain the "
                f"run [0, {z_end}] m"
            )
            raise TranslationError(msg)
        interior = edges[1:-1]
        for kink in self.linear.hard_kinks:
            if interior.size == 0 or np.min(np.abs(interior - kink)) > _EDGE_SLACK * (
                high - low
            ):
                msg = (
                    f"linear.hard_kinks: the kink at z = {float(kink)!r} m is not an "
                    "interval edge, so the table was built across it"
                )
                raise TranslationError(msg)
        for name, table in _walk_tables(self):
            span = table.z_span
            if abs(span[0] - low) > _SPAN_SLACK * (high - low) or abs(
                span[1] - high
            ) > _SPAN_SLACK * (high - low):
                msg = (
                    f"{name} covers {span} m while the Phi table covers "
                    f"{(low, high)} m; every table along z must span the same range"
                )
                raise TranslationError(msg)
        if run is None:
            return
        if run.stepper.schedule is not None:
            self._check_schedule(run.stepper)
        self._check_collar_stability(run.stepper)
        self._check_exponent_budget(run.stepper)

    def _check_schedule(self, stepper: StepperSettings) -> None:
        """Check a replayed schedule lands on every save plane and hard kink.

        A coupled flow makes the hard kinks stricter. Its sections are placed on
        them, and the section a stage is evaluated on is matched within
        :func:`solprop.translate.coupled.flow_edge_slack` -- a far tighter window
        than this check's own ``1e-9`` of the run. A schedule edge between the two
        is accepted here, anchors its step in the section that **closes** at the
        kink, and then runs past the corner against a frozen block none of its
        stages read: the residual one stage sees jumps by the whole connection and
        the run falls from fifth order to first with nothing said. Such a schedule
        is refused by name rather than integrated; adaptive
        stepping needs no such rule, because the driver lands on every hard kink
        itself.
        """
        schedule = stepper.schedule
        assert schedule is not None
        edges = schedule.edges
        scale = max(schedule.total_length, 1.0)
        flow = self.linear.coupled_flow
        flow_slack = None if flow is None else flow_edge_slack(flow)
        for name, targets in (
            ("save plane", stepper.save_planes),
            ("hard kink", self.linear.hard_kinks),
        ):
            for target in targets:
                offset = float(np.min(np.abs(edges - target)))
                if offset > _EDGE_SLACK * scale:
                    msg = (
                        f"stepper.schedule does not land on the {name} at z = "
                        f"{float(target)!r} m; a fixed schedule must contain every one "
                        "of them, which FixedSchedule.uniform guarantees"
                    )
                    raise TranslationError(msg)
                if (
                    name == "hard kink"
                    and flow_slack is not None
                    and offset > flow_slack
                ):
                    msg = (
                        f"stepper.schedule comes within {offset!r} m of the hard kink "
                        f"at z = {float(target)!r} m but does not land on it, and "
                        "linear.coupled_flow places a section edge there: a step that "
                        f"straddles it by more than {flow_slack!r} m is integrated "
                        "against a frozen block its own stages do not read, which "
                        "costs the run its order. Land the schedule on the kink "
                        "exactly, which FixedSchedule.uniform guarantees"
                    )
                    raise TranslationError(msg)


class Translation(NamedTuple):
    """What translation returns: the numerical problem and its run's request.

    Attributes
    ----------
    problem : PropagationProblem
        The numerical meaning (SEP 47 section 5.2).
    request : solprop.translate.run_request.RunRequest
        Every policy of a fresh run of it, its step limits resolved against the
        problem; :meth:`~solprop.translate.run_request.RunRequest.for_run` adapts it
        to one run.
    """

    problem: PropagationProblem
    request: "RunRequest"


def validate_run(problem: PropagationProblem, request: "RunRequest") -> None:
    """Check a problem and the request it is run with, before anything is allocated.

    Everything :meth:`PropagationProblem.validate` checks, in the same order, and
    with it what depends on the run's policy: the method's admission on the route,
    the save planes following the launch, the statistics the route admits, the
    request's own arrays, the propagator mode on a separable route, the tables and a
    general guide's leaves covering the run, a replayed schedule landing on every save
    plane and hard kink, the in-stage collar's stability, the split collar's crossing,
    the exponent budget and, last, dense observation's admission (SEP 14 section 5).
    A backend calls this where it is built (SEP 47 section 5.2), so an unsupported
    combination is refused by name before any workspace exists.

    Parameters
    ----------
    problem : PropagationProblem
        The translated problem.
    request : solprop.translate.run_request.RunRequest
        The run's request.

    Raises
    ------
    TranslationError
        Naming the field or setting that failed.

    Warns
    -----
    solprop.exceptions.ExponentBudgetWarning
        When a step the run cannot shrink comes within a tenth of the exponent limit.

    Examples
    --------
    >>> from solprop.driver import Simulation
    >>> from solprop.translate.problem import validate_run
    >>> simulation = Simulation.from_gnlse(
    ...     0.11, 0.01, [0.0, 0.0, -1.183e-26], wavelength=835e-9,
    ...     wavelength_limits=(500e-9, 2e-6), trange=1e-12,
    ...     width=100e-15, peak_power=9.8, shape="sech",
    ... )
    >>> validate_run(simulation.translate(), simulation.run_request()) is None
    True
    """
    problem._validate(_RunPolicy(request.stepper, request.observation.stats))
    _admit_dense(problem, request.stepper)


def _admit_dense(problem: PropagationProblem, stepper: StepperSettings) -> None:
    """Refuse dense observation where its interpolant is not the run's field.

    SEP 14 section 5's admission matrix, for the Runge-Kutta extension and for SEP 13's
    Adams interpolant alike. The per-step temporal collar changes the state after the
    step, so an interpolated plane would be uncollared; a coupled flow's action and the
    ``modified`` noise's draw are outside the interpolant.
    """
    if not stepper.interpolate_planes:
        return
    responses = problem.responses
    reasons = []
    if (
        responses.temporal_absorber is not None
        and responses.absorber_scheme == "split_step"
    ):
        reasons.append("the per-step temporal collar (absorber_scheme='split_step')")
    if problem.linear.coupled_flow is not None:
        reasons.append("a coupled linear flow")
    if problem.initial.noise_model == "modified":
        reasons.append("the 'modified' noise model")
    if reasons:
        msg = (
            "dense observation interpolates inside an accepted step and is refused "
            f"beside {', '.join(reasons)}: land on the save planes instead"
        )
        raise TranslationError(msg)


_EDGE_SLACK = 1e-9
"""Relative window within which a position counts as landing on a plane or a kink.

A hard kink must lie this fraction of the Phi table's span from an interval edge, a
fixed schedule must reach every save plane and hard kink within it (of the schedule's
length, at least 1 m), and assembly holds a response's kinks to the operator's
within it. It is wider than a table's own window
(:data:`solprop.translate.chebyshev.EDGE_SLACK_FRACTION`); beside a coupled flow a
schedule's kinks are held to that narrower one as well, for the reason
:func:`solprop.translate.coupled.flow_edge_slack` gives.
"""


_SPAN_SLACK = 1e-12


LOG_DBL_MAX = math.log(np.finfo(np.float64).max)
"""``log(DBL_MAX)``, about 709.78: the largest exponent ``exp`` returns finite.

IEEE Std 754-2019, doi:10.1109/IEEESTD.2019.8766229. A propagator factor
``exp(h lambda)`` past it is infinite on every backend (SEP 22 section 4.5).
"""


EXPONENT_BUDGET = 0.9
"""Fraction of :data:`LOG_DBL_MAX` above which translation warns of a step it cannot
shrink: such a run completes only while its field stays below ``exp`` of the margin.
"""


def _budget_term(
    bounds: RateBounds, span: int, attenuation: str
) -> tuple[str, float, float | None]:
    """Return the exponent budget's binding term: its name, value and what remains.

    - Returns: the term's description, its rate in m^-1, and the rest of the loss bound
      beside it (``None`` for a term no setting moves).
    """
    if span * bounds.gain > bounds.loss:
        return f"the medium's gain over {span} step(s)", span * bounds.gain, None
    terms = (
        ("evanescent_rate", bounds.evanescent, 1.0),
        ("safety ramp strength", bounds.transverse, 2.0),
        ("spectral absorber rate", bounds.spectral, 2.0),
        (attenuation, bounds.propagating, 0.0),
    )
    name, value, scale = max(terms, key=lambda term: term[1])
    if scale == 0.0:
        return name, value, None
    return name, scale * value, bounds.loss - value


def _budget_message(  # noqa: PLR0917 - called positionally
    source: str,
    step: float,
    bounds: RateBounds,
    span: int,
    exponent: float,
    attenuation: str,
) -> str:
    """Describe the factor a step forms, naming the binding term.

    - ``step``: the step, m.
    """
    name, value, _ = _budget_term(bounds, span, attenuation)
    return (
        f"{source} {step:.3g} m with {name} {value:.3g} 1/m forms a propagator "
        f"factor exp({exponent:.0f})"
    )


def _budget_remedy(
    step: float, bounds: RateBounds, span: int, limit: float, attenuation: str
) -> str:
    """Name the admissible step, and the admissible rate when a setting binds.

    - ``step``: the step, m.
    """
    name, value, rest = _budget_term(bounds, span, attenuation)
    rate = max(bounds.loss, span * bounds.gain)
    remedy = f"take steps of at most {limit / rate:.3g} m"
    if rest is not None:
        scale = 1.0 if name == "evanescent_rate" else 2.0
        admissible = scale * (limit / step - rest)
        if name == "safety ramp strength":
            # The ramp is designed, not set: its levers are the specification's.
            remedy += (
                " or a weaker safety ramp (a smaller SpatialAbsorber attenuation or a "
                "wider safety_fraction; spatial_absorber=False removes it)"
            )
        elif 0 < admissible < value:
            remedy += f" or {name} at most {admissible:.3g} 1/m"
    return remedy


def _check_scalar_domain(
    table: PiecewiseChebyshev, name: str, *, upper: float = math.inf
) -> None:
    """Check a scalar polynomial at endpoints and every real stationary point.

    ``upper`` is inclusive, in the table's value units.
    """
    if table.value_shape != ():
        raise TranslationError(f"{name} must be a scalar table")
    for row, degree in zip(table.coefficients, table.degrees, strict=True):
        coefficients = row[: int(degree) + 1]
        roots = np.polynomial.chebyshev.chebroots(
            np.polynomial.chebyshev.chebder(coefficients)
        )
        # Only exactly real roots are kept, and that misses nothing beyond rounding: an
        # interior minimum is a sign change of the derivative, a root cluster of odd
        # size, and the eigenvalues of a real companion matrix come in conjugate pairs,
        # so such a cluster keeps at least one exactly real root. Only an even cluster,
        # where the polynomial has no extremum, can lose all of its roots.
        interior = np.real(roots[np.isreal(roots) & (np.abs(roots) < 1)])
        values = np.polynomial.chebyshev.chebval(
            np.r_[-1.0, interior, 1.0], coefficients
        )
        if np.any(values < 0.0) or np.any(values > upper):
            raise TranslationError(f"{name} must lie in [0, {upper}]")


def _walk_arrays(
    problem: PropagationProblem, run: _RunPolicy | None = None
) -> list[tuple[str, np.ndarray]]:
    """Collect every NumPy array in the problem tree, with its dotted name.

    - Returns: ``(name, array)`` pairs, in field order.
    """
    found: list[tuple[str, np.ndarray]] = []

    def visit(prefix: str, node: object) -> None:
        """Add every array reachable from one node.

        - ``node``: a dataclass, an array, or anything else.
        """
        if isinstance(node, np.ndarray):
            found.append((prefix, node))
        elif isinstance(node, PiecewiseChebyshev):
            for name in ("coefficients", "breakpoints", "degrees", "hard_kinks"):
                found.append((f"{prefix}.{name}", getattr(node, name)))
        elif isinstance(node, Mapping):
            for key, value in node.items():
                visit(f"{prefix}[{key!r}]", value)
        elif isinstance(node, tuple | list):
            for index, value in enumerate(node):
                visit(f"{prefix}[{index}]", value)
        elif is_dataclass(node) and not isinstance(node, type):
            for entry in fields(node):
                if node is problem and entry.name == "route":
                    if run is not None:
                        visit("stepper", run.stepper)
                        visit("stats_spec", run.stats)
                    # The route's leaves are named without the route prefix:
                    # ``transform.synthesis``, ``flux.base.kperp_sq``.
                    visit(prefix, getattr(node, entry.name))
                    continue
                name = f"{prefix}.{entry.name}" if prefix else entry.name
                visit(name, getattr(node, entry.name))

    visit("", problem)
    return found


def _walk_tables(problem: PropagationProblem) -> list[tuple[str, PiecewiseChebyshev]]:
    """Collect every Chebyshev table along z, with its dotted name.

    - Returns: ``(name, table)`` pairs.
    """
    candidates = [
        ("linear.beta0", problem.linear.beta0),
        ("linear.power_weight", problem.linear.power_weight),
        (
            "linear.power_weight_expansion.weights",
            None
            if problem.linear.power_weight_expansion is None
            else problem.linear.power_weight_expansion.weights,
        ),
        ("linear.beta1", problem.linear.beta1),
        ("transform.taper_scale", problem.transform.taper_scale),
        ("transform.aeff", problem.transform.aeff),
        ("responses.density", problem.responses.density),
        ("responses.prefactor", problem.responses.prefactor),
        (
            "responses.prefactor_expansion.weights",
            None
            if problem.responses.prefactor_expansion is None
            else problem.responses.prefactor_expansion.weights,
        ),
        (
            "linear.phi_expansion.weights",
            None
            if problem.linear.phi_expansion is None
            else problem.linear.phi_expansion.weights,
        ),
    ]
    responses = problem.responses
    if responses.kerr_coefficients is not None:
        candidates.append(
            ("responses.kerr_coefficients.density", responses.kerr_coefficients.density)
        )
    if responses.dispersive_kerr is not None:
        candidates.extend(
            (f"responses.dispersive_kerr.densities[{i}]", table)
            for i, table in enumerate(responses.dispersive_kerr.densities)
        )
    candidates.extend(
        (f"responses.species_densities[{i}]", table)
        for i, table in enumerate(responses.species_densities)
    )
    for i, channel in enumerate(responses.population_channels):
        candidates.extend(
            (
                (f"responses.plasma_channels[{i}].density", channel.density),
                (
                    f"responses.plasma_channels[{i}].preionisation",
                    channel.preionisation,
                ),
            )
        )
    for i, term in enumerate(responses.raman_terms):
        candidates.append((f"responses.raman_terms[{i}].density", term.density))
        candidates.extend(
            (f"responses.raman_terms[{i}].decay_rates[{j}]", table)
            for j, table in enumerate(term.decay_rates)
        )
    return [(name, table) for name, table in candidates if table is not None]


def _carrier_value_refusal(
    grids: Grids, carrier: Complex[np.ndarray, " n_to"]
) -> str | None:
    """Return why an envelope grid's carrier is not ``exp(+i omega0 t)``, or None.

    The samples are compared with those
    :func:`~solprop.translate.crystal_envelope.carrier_samples` builds from the same
    numbers: on lattice bin ``m`` (``omega0 / d_omega`` within
    :data:`~solprop.translate.crystal_envelope.LATTICE_TOLERANCE` of it, ``d_omega = 2
    pi / (n_to dt_fine)``) from integers, otherwise ``exp(1j omega0 t_n)`` on the
    centred axis ``t_n = (n - n_to / 2) dt_fine``. Two correct constructions differ by
    the rounding of a phase of at most ``pi |mu|`` and of the exponential, a few units
    of ``eps (1 + pi |mu|)``; the bound below is eight. A conjugated carrier or another
    bin's departs by order one wherever its phase is not a multiple of ``pi``.
    """
    n_to = grids.n_to
    mu = grids.omega0 / (2.0 * math.pi / (n_to * grids.dt_fine))
    nearest = int(np.rint(mu))
    if abs(mu - nearest) <= LATTICE_TOLERANCE:
        expected = _lattice_carrier(nearest, n_to)
    else:
        times = (np.arange(n_to, dtype=float) - n_to / 2) * grids.dt_fine
        expected = np.exp(1j * grids.omega0 * times)
    bound = 8.0 * float(np.finfo(np.float64).eps) * (1.0 + math.pi * abs(mu))
    departure = np.abs(carrier - expected)
    wrong = np.flatnonzero(departure > bound)
    if not wrong.size:
        return None
    first = int(wrong[0])
    return (
        "tables.carrier is not the kernel's carrier exp(+i omega0 t) on the fine time "
        f"axis t_n = (n - n_to / 2) dt_fine, omega0 = {grids.omega0!r} rad/s at "
        f"{mu!r} bins: {wrong.size} of {n_to} samples depart by more than "
        f"{bound:.3g}; sample {first} is {complex(carrier[first])!r}, not "
        f"{complex(expected[first])!r} (SEP 8 section 4.9)"
    )


def _envelope_crop_refusal(grids: Grids) -> str | None:
    """Return why an envelope grid's coarse axis or crop index is wrong, or None.

    An envelope grid stores the whole two-sided spectrum of its ``n_t`` coarse samples,
    ``n_omega == n_t`` bins at the offsets ``j = rint((omega - omega0) / d_omega)``,
    ``d_omega = 2 pi / (n_to dt_fine)``, of ``0, 1, ..., n_t/2 - 1, -n_t/2, ..., -1``
    in FFT order (:class:`~solprop.grid.EnvelopeGrid`). Its fine spectrum is in FFT
    order about the carrier too, so the coarse bin at the offset ``j`` sits at the fine
    bin ``j mod n_to`` (:func:`~solprop.fourier.crop_index`): the pass's temporal
    transforms put each bin there, and the temporal rules read the band from the same
    offsets. The offsets are counted from ``omega0``, not from the zero frequency, so
    the checks are the same whether the carrier is on the frequency lattice or not.
    They run in that order, the axis's size, its offsets, the crop index: a field
    grid's one-sided axis is refused on a problem declared envelope whatever its crop
    index, and a field grid's crop index, the leading bins of a one-sided spectrum, on
    an envelope grid's axis.
    """
    n_t, n_to = grids.n_t, grids.n_to
    if grids.n_omega != n_t:
        return (
            "an envelope grid stores the whole two-sided spectrum of its coarse "
            f"samples, n_omega == n_t bins; got n_omega = {grids.n_omega} with "
            f"n_t = {n_t} (a field grid's one-sided spectrum has n_t // 2 + 1 = "
            f"{n_t // 2 + 1}) (SEP 8 section 4.9)"
        )
    d_omega = 2.0 * math.pi / (n_to * grids.dt_fine)
    offsets = np.rint((grids.omega - grids.omega0) / d_omega).astype(np.int64)
    order = np.arange(n_t, dtype=np.int64)
    order[n_t // 2 :] -= n_t
    misplaced = np.flatnonzero(offsets != order)
    if misplaced.size:
        first = int(misplaced[0])
        return (
            "grids.omega is not an envelope grid's coarse axis, whose bins lie at the "
            f"offsets 0, 1, ..., n_t/2 - 1, -n_t/2, ..., -1 from omega0 in FFT order "
            f"(n_t = {n_t}): {misplaced.size} of {n_t} bins differ; bin {first} is "
            f"{int(offsets[first])} bins from omega0 (rint((omega - omega0) / "
            f"d_omega), d_omega = 2 pi / (n_to dt_fine)), not {int(order[first])} "
            "(SEP 8 section 4.9)"
        )
    expected = offsets % n_to
    wrong = np.flatnonzero(grids.crop_index != expected)
    if not wrong.size:
        return None
    first = int(wrong[0])
    return (
        "grids.crop_index does not place an envelope grid's coarse bins at their "
        f"offsets from the carrier: {wrong.size} of {grids.n_omega} bins differ; bin "
        f"{first}, {int(offsets[first])} bins from omega0 (rint((omega - omega0) / "
        f"d_omega), d_omega = 2 pi / (n_to dt_fine)), is at fine bin "
        f"{int(grids.crop_index[first])}, not at the offset modulo n_to = {n_to}, "
        f"{int(expected[first])} (SEP 8 section 4.9; solprop.fourier.crop_index)"
    )


def _envelope_product_refusal(
    grids: Grids, chi3: float, *, kerr_harmonics: bool
) -> str | None:
    """Return why an envelope grid cannot hold a crystal route's products, or None.

    The assembly's temporal rules
    (:func:`~solprop.translate.crystal_envelope.envelope_support_refusal`, SEP 8
    sections 4.9, 4.10 and 6.7), applied from the grids alone: with ``l`` and ``h``
    the lowest and highest active bins in absolute bins ``omega / d_omega``, ``d_omega
    = 2 pi / (n_to dt_fine)``, the quadratic products need ``n_to > 2 h - l`` always,
    and the Kerr term's ``+/- 2 omega0`` groups, when ``chi3`` is nonzero and
    ``kerr_harmonics`` says they are evaluated, ``n_to > 3 h - l``. They may be
    skipped (``kerr_harmonics`` False) only when they lie wholly off the band,
    ``3 l > h``. On a grid whose carrier is on the lattice the edges are integers;
    off it they are the real bins the assembly compares, so an incommensurate grid is
    held to the same, necessary, rules and is not refused for its carrier. No active
    bin leaves nothing to alias onto.
    """
    if not grids.active_mask.any():
        return None
    d_omega = 2.0 * math.pi / (grids.n_to * grids.dt_fine)
    lattice = _axis_lattice(grids.omega, grids.omega0, d_omega, grids.active_mask)
    if not kerr_harmonics and kerr_harmonics_on_band(lattice):
        lowest, highest = _edges(lattice)
        return (
            "tables.kerr_harmonics is False, but the Kerr term's groups at +/- 2 "
            "omega0 reach the active band, absolute bins "
            f"{_bins(lowest)} to {_bins(highest)} (omega / d_omega): "
            "three times the lowest is not above the highest; they may be skipped "
            "only when they lie off the band (SEP 8 section 4.10)"
        )
    return _temporal_rules_refusal(
        _Window(grids.n_t, grids.n_to, grids.ffac),
        lattice,
        chi3,
        harmonics=chi3 != 0.0 and kerr_harmonics,
    )


def _refuse_crystal_statistics(
    stats: StatsSpec, kind: CrystalKind, grid_kind: GridKind = "field"
) -> None:
    """Refuse a statistic the crystal route does not admit (SEP 8 section 6.5), by name.

    On the route's `kind` and the problem's `grid_kind` (an envelope grid refuses
    :data:`~solprop.stats.catalogue.CRYSTAL_ENVELOPE_REFUSED` besides). And a windowed
    statistic asked for with no energy window: the other routes refuse it as they
    collect it, with this text, and the crystal route's collector is its own. And any
    periodic statistic: nothing routes the between-planes channel to the crystal
    statistics yet.
    """
    refusal = crystal_refusal(stats.names, kind, grid_kind)
    if refusal is not None:
        raise TranslationError(refusal)
    for name in stats.names:
        if "windows" in CATALOGUE[name].requires and stats.n_windows == 0:
            msg = (
                f"the {name!r} statistic needs at least one energy window: give "
                "StatsSpec(energy_windows=...) a row (omega_low, omega_high) in rad/s"
            )
            raise TranslationError(msg)
    if stats.periodic:
        msg = (
            "the crystal route takes no periodic statistics (StatsSpec.periodic): "
            "its statistics are taken at the planes alone, so give them in "
            f"StatsSpec.names; got periodic {stats.periodic!r}"
        )
        raise TranslationError(msg)


def _refuse_crystal_launch(
    field0: Complex[np.ndarray, "n_modes n_pol n_omega"],
    allowed: Bool[np.ndarray, "..."],
    *,
    box: bool = True,
) -> None:
    """Refuse a crystal launch with any nonzero sample where `allowed` is false.

    Exactly zero there (SEP 8 sections 4.5 and 6.7); `allowed` broadcasts against the
    launch, and `box` says whether the product box is part of it, for the message. The
    share of ``sum |a|^2`` is formed on the launch scaled by its largest
    magnitude, so that a launch whose square underflows still states it.
    """
    stray = (field0 != 0.0) & ~allowed
    count = int(np.count_nonzero(stray))
    if not count:
        return
    magnitude = np.abs(field0)
    power = (magnitude / np.max(magnitude)) ** 2
    share = float(np.sum(power[stray]) / np.sum(power))
    where = "off the crystal tables' mask"
    if box:
        where += " and outside their product box"
    msg = (
        f"initial.field0 must be exactly zero {where}; {count} sample(s) are not, "
        f"share {share:.3e} of the launch's sum |a|^2"
    )
    raise TranslationError(msg)


def _state(
    field0: Complex[np.ndarray, "*shape"],
    n_omega: int,
) -> Complex[np.ndarray, "n_modes n_pol n_omega"]:
    """Bring an initial field to the canonical single-trajectory layout.

    The shape is checked here rather than by an annotation, so that a wrong rank is
    reported by name in production too.

    - Returns: the state, complex128, the problem's own: copied once here as
      :class:`Initial` holds it, so that it is not copied again there, and taken as it
      is when the problem already holds it.
    """
    values = np.asarray(field0)
    if values.ndim != 3:
        msg = f"field0 must have shape (n_modes, n_pol, n_omega), got {values.shape}"
        raise TranslationError(msg)
    if values.shape[-1] != n_omega:
        raise TranslationError(
            f"field0 has {values.shape[-1]} spectral bins, expected {n_omega} "
            "to match the grid"
        )
    return _held_state(values)


@dataclass(frozen=True, eq=False)
class TranslationReuse:
    """Carry prequalified reusable data into a material-path update.

    This host-side construction record is outside the kernel contract. Its caller
    must establish unchanged geometry, grid and operator functions before supplying
    their data; :meth:`solprop.driver.simulation.Simulation.with_mixture` performs
    those checks. New parameter paths are checked against each expansion's ranges.

    Attributes
    ----------
    transform : Transform
        Unchanged transverse geometry, quadrature and grid transform.
    initial : Initial
        Unchanged initial field and noise parameters.
    phi_expansion : ParameterExpansion or None
        Cumulative-operator coefficients, only if its sampled function is unchanged.
    prefactor_expansion : ParameterExpansion or None
        Prefactor coefficients, under the same function-identity requirement.
    raman_undamped : Mapping
        Component label to undamped rows, for unchanged Raman models and time grid.
    transverse : SpatialAbsorberDesign or None
        The transverse boundary the reused transform and expansions were built with,
        kept as they are (SEP 40).
    """

    transform: Transform
    initial: Initial
    phi_expansion: ParameterExpansion | None
    prefactor_expansion: ParameterExpansion | None
    raman_undamped: Mapping[str, Float[np.ndarray, "... n_to_doubled"]]
    transverse: SpatialAbsorberDesign | None = None


def _printed_down(value: float) -> str:
    """Return a positive limit in the ``.3e`` form, rounded down rather than to nearest.

    A refusal prints the step a caller has to stay under, so the printed number must
    not exceed the limit itself: ``5.2386e-03`` prints as ``5.238e-03``, where rounding
    to nearest would give ``5.239e-03``, a step the check still refuses. The decimal
    expansion of the double is exact, so the floor is too.

    - ``value``: the limit, positive and finite.
    """
    exact = Decimal(value)
    exponent = exact.adjusted()
    mantissa = exact.scaleb(-exponent).quantize(Decimal("0.001"), rounding=ROUND_FLOOR)
    return f"{mantissa}e{exponent:+03d}"


def _history_replay_advice(printed: str, *, split_step: bool, integrator: bool) -> str:
    """Return the remedies for replaying an adaptive run's own step history.

    An adaptive run is not held to a fixed schedule's limits: an empty collar produces
    no error, and a requested spatial collar holds an adaptive step only to its
    crossing limit, so its accepted steps can be longer than a replay may take, and
    a schedule read from them
    (:meth:`solprop.stepper.schedule.FixedSchedule.from_history`) is then refused.
    Capping the discovery run with ``dz_max`` under the limit always replays; the
    split temporal collar lifts the temporal collar's limit alone.

    - ``printed``: the limit as the refusal prints it, rounded down, m.
    """
    split = (
        'either give absorber_scheme="split_step" to both the discovery run and '
        "the replay, or "
        if split_step
        else ""
    )
    method = (
        " The limit is the replay's integrator's, so run the discovery with that "
        "integrator."
        if integrator
        else ""
    )
    return (
        " To replay an adaptive run's own steps (FixedSchedule.from_history), "
        f"{split}hold the discovery run below this limit with dz_max at or under "
        f"{printed} m and replay its history.{method}"
    )


def debug_summary(problem: PropagationProblem, stats: StatsSpec | None = None) -> str:
    """Return a short array-free description of an assembled problem, for a log.

    The translation summary ``AGENTS.md`` asks the translation layer to log: what
    was built, in which representation, and with which certificates. It reads the
    assembled record and nothing else, so it can be called on a problem from any
    source, and it is not a kernel-contract field -- adding a row here is not a
    seam change.

    For a **general modal guide** it carries the certificates that route rests on
    and that nothing downstream reads again: the sampled Gram defect the identity
    metric was admitted with, the declared profile error of the frequency
    interpolation, the gauge, and the guide's own support in wavelength.

    Parameters
    ----------
    problem : PropagationProblem
        A problem, assembled and validated.
    stats : solprop.stats.StatsSpec or None, optional
        The statistics its run collects, listed when given; they are the run's
        policy, not the problem's.

    Returns
    -------
    str
        Several lines of ``key: value``, with no array in them.

    Examples
    --------
    >>> from solprop.driver import Simulation
    >>> from solprop.translate.problem import debug_summary
    >>> simulation = Simulation.from_gnlse(
    ...     0.11, 0.01, [0.0, 0.0, -1.183e-26], wavelength=835e-9,
    ...     wavelength_limits=(500e-9, 2e-6), trange=1e-12,
    ...     width=100e-15, peak_power=9.8, shape="sech", n_save=3,
    ... )
    >>> print(debug_summary(simulation.translate()).splitlines()[0])
    kernel problem: envelope grid, route modal
    """
    linear, transform = problem.linear, problem.transform
    tables, metric = transform.modal_tables, linear.modal_metric
    rows = [
        f"kernel problem: {problem.grid_kind} grid, route {route_name(problem.route)}",
        f"  shape:         {problem.shape} (modes, pol, omega)",
        f"  flow:          phi {linear.phi_representation}, "
        f"{linear.n_intervals} interval(s), {linear.nbytes / 2**20:.3f} MB",
        f"  power weight:  {linear.power_weight_representation}",
        "  responses:     order "
        f"{[str(one.value) for one in problem.responses.response_order]}",
        f"  noise:         {problem.initial.noise_model}",
    ]
    if stats is not None:
        rows.append(f"  statistics:    {', '.join(stats.names) or 'none'}")
    if metric is not None:
        rows.append(
            f"  modal metric:  {metric.kind}, defect "
            f"{float(np.max(metric.error)):.3e}, certificate "
            f"{metric.certificate_id}"
        )
    if tables is not None:
        # The union of the channels' supports; a channel from a limit up is listed
        # beneath (SEP 55).
        present = np.all(tables.valid, axis=0)
        support = np.flatnonzero(np.any(present, axis=0))
        low = float(tables.omega_fine[support[0]])
        high = float(tables.omega_fine[support[-1]])
        rows.extend(
            [
                f"  modal tables:  {tables.n_modes} channel(s) on "
                f"{tables.n_nodes} nodes, "
                f"{tables.omega.size} coarse and {tables.omega_fine.size} fine bins",
                f"  guide support: {2 * np.pi * C / high * 1e9:.1f} to "
                f"{2 * np.pi * C / low * 1e9:.1f} nm, frozen rule "
                f"{tables.frozen_rule}",
                *(
                    f"  channel {channel}:     from "
                    f"{2 * np.pi * C / float(tables.omega_fine[first]) * 1e9:.1f} nm"
                    for channel, first in enumerate(np.argmax(present, axis=1))
                    if first > support[0]
                ),
                f"  profile error: {float(np.max(tables.profile_error)):.3e}",
                f"  gauge:         {tables.gauge_id}, policy {tables.policy_id}",
                # The physical model identity is the provider's whole serialised
                # state and runs to hundreds of characters; a summary prints what
                # distinguishes two of them, which is exactly a digest of it.
                "  model digest:  "
                f"{hashlib.sha256(tables.model_id.encode()).hexdigest()[:16]}",
            ]
        )
    regional = problem.responses.regional_responses
    if regional is not None:
        rows.append(
            f"  region source: {regional.n_responses} region(s), "
            f"{regional.model_id}, {regional.n_components} components"
        )
    return "\n".join(rows)
