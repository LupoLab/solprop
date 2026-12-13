# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The reference's workspace: its state and every state-sized operation (SEP 52).

:class:`NumpyWorkspace` holds one run's state and does every operation a march, an
engine or the session asks of it: loading it with its noise and band mask; the stage
scalars, propagators and exponents of a step; the source, which its
:class:`~solprop.backends.numpy_ref.source.StageSource` evaluates; the coupled flow's
actions and residual (:mod:`~solprop.backends.numpy_ref.coupled_flow`); the accepted
step's finish; the boundary monitor's and the transverse edge's readings; the
statistics, which its
:class:`~solprop.backends.numpy_ref.statistics.ReferenceStatistics` forms; the host
source's reservation; and the memory ledger. It holds no march state -- no position,
proposal, history or ledger -- and is reused across a scan's points, a load replacing
its state. The engines (:mod:`~solprop.backends.numpy_ref.engines`,
:mod:`~solprop.backends.numpy_ref.multistep`) are what the marches ask of it.

The contract is consumed only through its evaluation functions --
:func:`solprop.translate.linop.delta_phi`,
:func:`solprop.translate.linop.unitary_phase`,
:func:`solprop.translate.responses.prefactor_at`, and the scalar tables
``responses.density`` and ``transform.taper_scale`` -- never through the coefficient
arrays, so the representation of the z tables can change without touching a backend.
"""

import dataclasses
import functools
import logging
import math
from collections.abc import Callable, Mapping, Sequence
from typing import cast

import numpy as np
from jaxtyping import Complex, Float

from solprop._helpers import PLAIN
from solprop.backends import tdse_source
from solprop.backends.crystal_statistics import (
    CrystalReadings,
    check_mask_warning,
    crystal_boundary_energies,
    crystal_energy,
    crystal_monitor_refusal,
    crystal_split_sums,
    mask_share_ratios,
    off_mask_energy,
    warn_mask_share,
)
from solprop.backends.engines import AcceptRecord, BoundaryReading
from solprop.backends.memory import (
    adams_memory,
    index_profile_memory,
    reference_base_memory,
)
from solprop.backends.node_chunk import (
    NodeChunkPlan,
)
from solprop.backends.numpy_ref.adams_kernels import CoupledBlock
from solprop.backends.numpy_ref.coupled_flow import (
    BlockResidual,
    apply_flow,
    check_flow_conditioning,
    flow_action,
    held_flow,
    residual_action,
    residual_drive,
)
from solprop.backends.numpy_ref.crystal_pass import CrystalPass, crystal_ledger
from solprop.backends.numpy_ref.general_modal import (
    general_memory,
)
from solprop.backends.numpy_ref.passes.stepping import (
    apply_hard_mask,
    apply_sample_mask,
    apply_temporal_rate,
    band_mask,
    error_norm,
)
from solprop.backends.numpy_ref.planes import IndexPlanes
from solprop.backends.numpy_ref.source import StageSource
from solprop.backends.numpy_ref.statistics import ReferenceStatistics
from solprop.backends.spatial import (
    holds_launch,
    slab_columns,
    slab_rows,
)
from solprop.constants import EPS0, C
from solprop.exceptions import BackendError
from solprop.fourier import GridKind, energy_weights
from solprop.grid import TimeGrid
from solprop.modes.protocol import Mode
from solprop.monitor import BoundaryMonitor
from solprop.noise import NoiseRealisation
from solprop.profiles import ZProfile
from solprop.stats import (
    StatsSpec,
)
from solprop.stepper.lattice import PlaneKind
from solprop.stepper.settings import PropagatorMode, StepperSettings
from solprop.translate.crystal_tables import CrystalTables
from solprop.translate.linop import delta_phi, unitary_phase
from solprop.translate.masks import noise_spectrum
from solprop.translate.problem import PropagationProblem
from solprop.translate.responses import prefactor_at
from solprop.translate.routes import (
    crystal_tables_of,
    route_name,
    transverse_of,
)
from solprop.translate.run_request import RunRequest
from solprop.translate.stage import (
    StageScalars,
    anchor,
    combine,
    scalars,
    scalars_at,
    terms,
)
from solprop.translate.tdse import AtomicCallLedger, TDSEBinding, TDSEPurpose
from solprop.transverse_monitor import TransverseEdge, _EdgeReading

__all__ = ["AbsorbedLedger", "NumpyWorkspace"]

logger = logging.getLogger(__name__)

_State = Complex[np.ndarray, "n_modes n_pol n_omega"]


@dataclasses.dataclass(frozen=True)
class AbsorbedLedger:
    """The crystal route's account of what its absorbers removed (SEP 8 section 6.6).

    Energies since the launch, J/m^2, J/m or J by kind, and powers, the energies per
    metre of propagation, J/m^3, J/m^2 or J/m: the order of ``absorbed_energy``'s
    entries, ``("node_collar", "temporal")``, throughout.

    Attributes
    ----------
    node_collar : float
        What the node collar has removed: the trapezoid rule over each accepted step
        of its power at the step's two ends.
    temporal : float
        What the temporal absorber has removed: the same rule in-stage; under the
        split scheme each step's energy before the split less the energy after the
        split and the mask, the mask's removal included.
    mask_after_split : float
        The part of `temporal` that the mask removed after the splits.
    start_powers : tuple of float
        The in-stage absorbers' powers at the committed state, the start of the next
        step; 0.0 for an absorber that does not act in-stage.
    """

    node_collar: float = 0.0
    temporal: float = 0.0
    mask_after_split: float = 0.0
    start_powers: tuple[float, float] = (0.0, 0.0)


def _ledger_values(ledger: AbsorbedLedger) -> tuple[float, ...]:
    """Return every number an absorbed-energy account holds."""
    return (
        ledger.node_collar,
        ledger.temporal,
        ledger.mask_after_split,
        *ledger.start_powers,
    )


class NumpyWorkspace:
    """The reference's state and every state-sized operation on it (SEP 52 section 5.1).

    Built once per backend from the validated problem and request, and reused for every
    run the backend serves: :meth:`load` replaces the state and everything that
    describes it. It keeps no march state. The engines read and write the state only
    through these operations, and the session reads the statistics and the boundary
    readings from them.

    Parameters
    ----------
    problem : solprop.translate.problem.PropagationProblem
        The validated problem.
    request : solprop.translate.run_request.RunRequest
        Its run's request: the stepper's tableau and controller, which the trials read,
        and the statistics, whose far-field tables are formed here.
    chunk_plan : solprop.backends.node_chunk.NodeChunkPlan
        The node chunk the response passes hold at once.
    propagator_mode : {'tabulate', 'recompute'}
        The resolved propagator mode: whether a step's exponents are kept for the step.
    grid : solprop.grid.TimeGrid, optional
        The grid the state lives on, which the statistics need.
    modes : collections.abc.Sequence, optional
        The propagated modes, in state order, for the statistics that need them.
    profiles : collections.abc.Mapping, optional
        The z-profiles keyed by statistic name.
    tdse_binding : solprop.translate.tdse.TDSEBinding, optional
        The host response binding a TDSE problem declares; ``None`` otherwise.
    name : str, optional
        The backend's name, for messages.

    Attributes
    ----------
    statistics : solprop.backends.numpy_ref.statistics.ReferenceStatistics
        The statistics the reference forms itself, which :meth:`stats` asks.
    stage_source : solprop.backends.numpy_ref.source.StageSource
        The stage derivative's evaluation, which :meth:`nonlinear` asks.
    """

    def __init__(
        self,
        problem: PropagationProblem,
        request: RunRequest,
        *,
        chunk_plan: NodeChunkPlan,
        propagator_mode: PropagatorMode,
        grid: TimeGrid | None = None,
        modes: Sequence[Mode] | None = None,
        profiles: Mapping[str, ZProfile] | None = None,
        tdse_binding: TDSEBinding | None = None,
        name: str = "numpy_ref",
    ) -> None:
        """Gather the problem's tables; no state is loaded yet."""
        self.name = name
        self._problem = problem
        # The mask every hard mask of a march writes through (band_mask).
        self._band_mask = band_mask(problem)
        self._stepper = request.stepper
        self._chunk_plan = chunk_plan
        self._propagator_mode = propagator_mode
        self._state: _State | None = None
        self._noise: _State | None = None
        # The input draw rides in the state, a resumed one's too; the boundary monitor
        # reads it as the vacuum floor beneath the light it judges (SEP 21, Q24).
        self._input_floor: _State | None = None
        self._clean_columns: Float[np.ndarray, " n_columns"] | None = None
        self._monitor: BoundaryMonitor | None = None
        # The fixed arrays of the seam's device form, held for the whole run; the
        # weights that multiply them are a bundle of host floats per stage.
        self._terms = terms(problem)
        # Hoisted per step by `hoist`; the entrance's until the first step asks.
        self._anchor = anchor(problem, 0.0, helpers=PLAIN)
        # A step's bundles taken together by `stage_bundles`, by anchor and position;
        # `hoist` drops them.
        self._prepared: dict[tuple[float, float], StageScalars] = {}
        self._tdse_binding = tdse_binding
        self._kind: GridKind = problem.grid_kind
        self.statistics = ReferenceStatistics(
            problem,
            request,
            node_chunk=chunk_plan.chunk,
            grid=grid,
            modes=modes,
            profiles=profiles,
            name=name,
        )
        # The launch field the nonlinear aperture statistics subtract once carried
        # to the plane (SEP 53), captured at a fresh load when the request asks.
        self._wants_launch = holds_launch(request.observation.stats)
        self._launch: _State | None = None
        self._launch_z = 0.0
        tables = crystal_tables_of(problem.route)
        # A crystal route's sample mask M, which takes the active band's place.
        self._admitted = None if tables is None else tables.admitted
        self._crystal = (
            None
            if tables is None
            else CrystalPass(problem, node_chunk=chunk_plan.chunk)
        )
        # The crystal statistics' mask-share warning level: the caller's to state
        # (bind_crystal_statistics), since SEP 8 Appendix E sets no value.
        self._mask_warning: float | None = None
        self._mask_warning_bound = False
        # Whether this run has logged the mask-share warning, which it does once;
        # forgotten at every load, where a run starts.
        self._mask_warned = False
        # The absorbers' energy account (SEP 8 section 6.6), kept only for a run that
        # asks for absorbed_energy: each accepted step then pays one absorber term per
        # in-stage absorber and, under the split scheme, two energy sums. A finished
        # step's account waits beside its state until that state is installed, so a
        # trial that is finished and never committed (a timing probe) adds nothing.
        self._ledger: AbsorbedLedger | None = None
        # A resumed run's account, handed in before its state is loaded.
        self._restored: AbsorbedLedger | None = None
        self._pending: tuple[_State, AbsorbedLedger, float] | None = None
        # The account as it stood at the start of the last committed step, and that
        # step's length, m: what a plane interpolated inside the step reads from.
        self._step_start: tuple[AbsorbedLedger, float] | None = None
        # A dense observation's interpolated state, its distance from the start of
        # the step that crossed it, m, and that step's length, while it is the state.
        self._interpolated: tuple[_State, float, float] | None = None
        self._energy_weights: Float[np.ndarray, " n_omega"] | None = None
        if tables is not None and "absorbed_energy" in request.observation.stats.names:
            self._ledger = AbsorbedLedger()
            self._energy_weights = energy_weights(
                problem.grids.n_omega, problem.grids.dt, kind="field"
            )
        geometry = problem.transform.geometry
        # A transverse index profile's planes and remainder (SEP 57), or None.
        self.index_planes = (
            IndexPlanes(problem, chunk_plan.chunk, request.profile_path)
            if geometry is not None and geometry.profile is not None
            else None
        )
        self.stage_source = StageSource(
            problem,
            chunk_plan=chunk_plan,
            prefactor=self.prefactor,
            tdse_binding=tdse_binding,
            crystal=self._crystal,
            remainder=None
            if self.index_planes is None
            else self.index_planes.remainder,
        )
        # The coupled flow's factors, the residual's kept actions, and the one step's
        # forward and inverse actions held for the section and length last seen.
        self._flow = held_flow(problem)
        self._block_residual: BlockResidual | None = None
        self._flow_cache: (
            tuple[
                tuple[int, float],
                dict[float, tuple[np.ndarray | None, np.ndarray | None]],
            ]
            | None
        ) = None
        # A propagator `propagator` holds for the next `source` at the same pair.
        self._held: (
            tuple[float, float, StageScalars, Complex[np.ndarray, ...]] | None
        ) = None
        # The lab-frame source's unit "propagator": one element broadcast to the state's
        # shape, so it holds no volume beside the state.
        self._lab_frame = np.broadcast_to(
            np.ones((), dtype=np.complex128), problem.shape
        )

    @property
    def collar_quiet(self) -> bool:  # numpydoc ignore=RT01
        """Whether the modal stage leaves a quiet in-stage temporal collar out (SEP 21).

        Set by the session from the boundary monitor, read by every stage.
        """
        return self.stage_source.collar_quiet

    @collar_quiet.setter
    def collar_quiet(self, quiet: bool) -> None:  # numpydoc ignore=PR01
        """Set whether the in-stage temporal collar is left out while quiet."""
        self.stage_source.collar_quiet = quiet

    # --- the state ---------------------------------------------------------------

    @property
    def problem(self) -> PropagationProblem:  # numpydoc ignore=RT01
        """The problem the workspace was built for."""
        return self._problem

    @property
    def stepper(self) -> StepperSettings:  # numpydoc ignore=RT01
        """The run's stepper settings: the tableau, controller and schedule."""
        return self._stepper

    @property
    def node_chunk(self) -> int:  # numpydoc ignore=RT01
        """The nodes a response pass holds at once."""
        return self._chunk_plan.chunk

    @property
    def state(self) -> _State | None:  # numpydoc ignore=RT01
        """The committed state, internal units and FFT convention; ``None`` unloaded."""
        return self._state

    @property
    def noise(self) -> _State | None:  # numpydoc ignore=RT01
        """The ``modified`` noise model's realisation, or ``None`` with any other."""
        return self._noise

    @property
    def input_floor(self) -> _State | None:  # numpydoc ignore=RT01
        """The ``input`` noise draw the state carries (the monitor's floor), or None."""
        return self._input_floor

    def load(
        self,
        field: _State,
        noise: NoiseRealisation | None,
        *,
        z: float,
        resume: bool,
    ) -> None:
        """Load a state and its noise realisation, masked to the active band.

        The ``input`` noise model's draw is added at the run's launch, never on a
        resume; the ``modified`` model keeps it apart and adds it at every stage. The
        quadrature alarm of a previous run is forgotten (SEP 22 section 4.7).

        Parameters
        ----------
        field : numpy.ndarray
            The state, ``complex128``, shape ``(n_modes, n_pol, n_omega)``, which the
            caller has checked against the problem's.
        noise : solprop.noise.NoiseRealisation or None
            The realisation to carry, or ``None`` for the problem's own.
        z : float
            The position the state belongs to, m, inside the operator table.
        resume : bool
            Whether `field` came back from a saved plane, and so never takes the
            ``input`` draw.
        """
        values = field
        drawn = self._noise_field(noise)
        model = self._problem.initial.noise_model
        self._clean_columns = None
        if (
            model == "input"
            and drawn is not None
            and not resume
            and z == self._problem.initial.z
        ):
            if transverse_of(self._problem.route) is not None:
                self._clean_columns = _clean_launch_columns(
                    values, drawn, self._problem.grids.active_mask
                )
            values = values + drawn
        restored, self._restored = self._restored, None
        if self._ledger is not None and resume and restored is None:
            # The account is kept from a run's launch; a resumed start would restart
            # it at zero and report the resumed leg's removal as the run's.
            msg = (
                "absorbed_energy is accounted from a run's launch (SEP 8 section 6.6), "
                "and the resumed file records no account at its last plane: it was "
                "written before the account was recorded; rerun from the launch (a "
                "crystal run cannot start from a saved plane)"
            )
            raise BackendError(msg)
        self._state = self.mask(values)
        if self._ledger is not None:
            # The account starts at the loaded state, the run's launch, or continues
            # the account of the run a resumed start continues.
            self._ledger = (
                AbsorbedLedger(start_powers=self._absorber_powers(self._state))
                if restored is None or not resume
                else restored
            )
            self._pending = None
            self._step_start = None
            self._interpolated = None
        self._noise = drawn if model == "modified" else None
        self._input_floor = drawn if model == "input" else None
        self.stage_source.reset_alarm()
        self._launch = None
        self._mask_warned = False

    def hold_launch(self, z: float, *, resume: bool) -> None:
        """Keep the loaded state as the launch field nonlinear apertures subtract.

        SEP 53: a session whose run asks for apertures with ``field="nonlinear"`` calls
        this after loading its start, whatever request the workspace was built for.

        Parameters
        ----------
        z : float
            The launch position, m.
        resume : bool
            Whether the loaded state is a resumed plane.

        Raises
        ------
        BackendError
            On a resume, which carries no launch field.
        """
        if resume:
            msg = (
                "apertures with field='nonlinear' subtract the launch field carried to "
                "each plane, and a resumed run does not carry it; start the run from "
                "its launch"
            )
            raise BackendError(msg)
        self._launch = self.committed().copy()
        self._launch_z = z

    def phase_plane(self, kind: PlaneKind, delta: float, plane: int = 0) -> None:
        """Multiply the committed state by one phase plane of the profile, and mask it.

        Parameters
        ----------
        kind : solprop.stepper.lattice.PlaneKind
            Which plane of a unit (SEP 57 section 4.4).
        delta : float
            The unit's interval, m.
        plane : int, optional
            The plane's number on the lattice, which a taper's numbers are read at.

        Raises
        ------
        BackendError
            If the problem carries no profile.
        """
        if self.index_planes is None:
            raise BackendError("the problem carries no transverse index profile")
        self._state = self.mask(
            self.index_planes.apply(self.committed(), kind, delta, plane)
        )

    def install(self, state: _State) -> None:
        """Make an array the committed state, as it is.

        A dense observation's interpolated field and the accepted state it restores
        afterwards, and a resumed snapshot's state, go in here; nothing is masked.

        A crystal run's absorbed-energy account takes the step :meth:`finish` last
        accounted when the state installed is the one it returned; any other state
        leaves the account where it is, and forgets an interpolated state
        (:meth:`hold_interpolated`) that is no longer the state.

        Parameters
        ----------
        state : numpy.ndarray
            The state, shape ``(n_modes, n_pol, n_omega)``.
        """
        pending = self._pending
        if pending is not None and state is pending[0]:
            self._step_start = (
                None if self._ledger is None else (self._ledger, pending[2])
            )
            self._ledger = pending[1]
            self._pending = None
        interpolated = self._interpolated
        if interpolated is not None and state is not interpolated[0]:
            self._interpolated = None
        self._state = state

    def drop_pending(self) -> None:
        """Drop the account :meth:`finish` holds for a state that is not installed.

        A trial read back and never committed (a timing probe) leaves its finished
        state held with its account until the next :meth:`finish`; this releases it.
        The committed account is unchanged.
        """
        self._pending = None

    def hold_interpolated(
        self, state: _State, *, start: float, dz: float, position: float
    ) -> None:
        """Note that the state is a dense observation's, inside the last step.

        A dense observation installs the crossing step's interpolated field as the
        state and calls this, so that :meth:`absorbed_energy` reads the account at
        the plane rather than at the step's end. Nothing is kept without the account.

        Parameters
        ----------
        state : numpy.ndarray
            The interpolated state, already installed.
        start : float
            Where the crossing step started, m.
        dz : float
            Its length, m.
        position : float
            The plane, m, inside ``[start, start + dz]``.
        """
        if self._ledger is None:
            return
        self._interpolated = (state, position - start, dz)

    def _warn_mask(self, ratios: Float[np.ndarray, "4"], z: float) -> None:
        """Log the mask-share warning at the first plane above the level, once."""
        if not self._mask_warned:
            self._mask_warned = warn_mask_share(ratios, self._mask_warning, z=z)

    def bind_crystal_statistics(self, *, mask_warning: float | None) -> None:
        """State the crystal statistics' mask-share warning level, for :meth:`stats`.

        Until it is called, :meth:`stats` refuses a crystal problem's statistics:
        SEP 8 Appendix E sets no level, so the crystal entry point states one.

        Parameters
        ----------
        mask_warning : float or None
            The level of the off-mask share of the polarisation, relative to its part
            on the mask, finite and positive; ``None`` for no warning.

        Raises
        ------
        BackendError
            If the problem is not a crystal problem, or the level is invalid.
        """
        if self._crystal is None:
            msg = (
                "bind_crystal_statistics states the crystal statistics' warning "
                f"level, and the {route_name(self._problem.route)} route has none"
            )
            raise BackendError(msg)
        self._mask_warning = check_mask_warning(mask_warning)
        self._mask_warning_bound = True

    def forget_crystal_statistics(self) -> None:
        """Forget the bound warning level, as before :meth:`bind_crystal_statistics`.

        A session calls this when it ends, so that a level bound for one run never
        serves another: the next run's crystal statistics are refused until a level
        is stated again.
        """
        self._mask_warning = None
        self._mask_warning_bound = False

    def bind_monitor(self, monitor: BoundaryMonitor | None) -> None:
        """Read a boundary monitor's energies from now on, or stop with ``None``.

        A monitor of the ``"split_step"`` scheme also has each accepted step's
        :meth:`finish` take the split collar's sums. On a crystal problem the monitor
        reads the branch amplitudes with the tables' column weights, and one that
        cannot is refused here, where every session binds its monitor
        (:func:`~solprop.backends.crystal_statistics.crystal_monitor_refusal`).

        Parameters
        ----------
        monitor : solprop.monitor.BoundaryMonitor or None
            The run's monitor.

        Raises
        ------
        BackendError
            If the problem is a crystal problem and the monitor was not built for it.
        """
        if monitor is not None:
            refusal = crystal_monitor_refusal(monitor, self._problem)
            if refusal is not None:
                raise BackendError(f"{self.name}: {refusal}")
        self._monitor = monitor

    def reading(self) -> BoundaryReading:
        """Return the boundary monitor's reading of the committed state (SEP 21).

        The state's energy, its four weighted energies and, under a split collar's
        crossing limit, its occupancy; the split's own sums travel in each step's
        :class:`~solprop.backends.engines.AcceptRecord`.

        Returns
        -------
        solprop.backends.engines.BoundaryReading
            The reading.

        Raises
        ------
        BackendError
            If no monitor is bound or no state is loaded.
        """
        monitor = self._monitor
        if monitor is None:
            raise BackendError(f"{self.name}: no boundary monitor is attached")
        field = self.committed()
        # The crystal route reads the cycle-averaged power (SEP 8 section 6.5).
        energies = (
            monitor.energies(field)
            if self._admitted is None
            else crystal_boundary_energies(monitor, field)
        )
        crossing = monitor.crossing
        return BoundaryReading(
            total=energies.total,
            regions=energies.regions,
            occupancy=None
            if crossing is None
            else crossing.occupancy(field, monitor.columns),
        )

    def edge_reading(
        self,
        edge: TransverseEdge,
        *,
        faces: bool = True,
        current: bool = False,
        full: bool = False,
    ) -> _EdgeReading:
        """Return what the transverse edge asks of the committed state (SEP 44).

        Parameters
        ----------
        edge : solprop.transverse_monitor.TransverseEdge
            The run's edge.
        faces : bool, optional
            Whether the faces are read.
        current : bool, optional
            Whether a collar's inward current is wanted.
        full : bool, optional
            Whether every node is wanted, not only the rows a read uses.

        Returns
        -------
        object
            The edge's reading of the host state.
        """
        return edge.reduction.reading(
            np.asarray(self.committed()),
            faces=faces,
            current=current,
            full=full,
        )

    def clean_columns(
        self, edge: TransverseEdge
    ) -> Float[np.ndarray, " n_columns"] | None:
        """Return each column's launched energy without the input noise, or ``None``.

        What the safety ramp is judged on, so a run with no ramp needs none. It is
        formed where the load has both parts; only a resume that found no record of
        the monitor has none, and then it is formed from the state.

        Parameters
        ----------
        edge : solprop.transverse_monitor.TransverseEdge
            The run's edge.

        Returns
        -------
        numpy.ndarray or None
            The unweighted energies, or ``None`` with no noise, no ramp or on a resumed
            launch.
        """
        floor = self._input_floor
        if floor is None or edge.resumed or edge.design is None:
            return None
        if self._clean_columns is not None:
            return self._clean_columns
        state = np.asarray(self.committed())
        return edge.reduction.column_power(state - np.asarray(floor))

    def mask(self, state: _State) -> _State:
        """Zero a state outside the active band, or off the sample mask of a crystal.

        On a crystal route the mask ``M`` of SEP 8 section 4.5 is applied instead,
        sample by sample; it implies the active band.

        Parameters
        ----------
        state : numpy.ndarray
            A state, shape ``(n_modes, n_pol, n_omega)``.

        Returns
        -------
        numpy.ndarray
            A new masked array.
        """
        if self._admitted is not None:
            return self._crystal_mask(state)
        return apply_hard_mask(state, self._band_mask)

    def _crystal_mask(
        self, state: _State, *, removed: list[float] | None = None
    ) -> _State:
        """Zero a crystal state off its sample mask ``M`` (SEP 8 section 4.5).

        The one place a crystal state is masked: at load, at the finish of an
        accepted step and at the end of every branch of the split collar, each through
        :meth:`mask`, so what ``M`` removes from the state can be counted here: with
        `removed`, its energy off ``M`` is appended to it. The other place ``M``
        removes content is the in-stage absorber term, whose part off ``M`` is zeroed
        inside
        :meth:`~solprop.backends.numpy_ref.crystal_pass.CrystalPass.absorber_term`.
        That part removes no energy from the state: a state is zero off ``M``, so the
        masked term's energy rate is the whole term's (SEP 8 section 6.6).
        """
        assert self._admitted is not None
        if removed is not None:
            removed.append(
                off_mask_energy(state, self._crystal_tables(), self._weights())
            )
        return apply_sample_mask(state, self._admitted)

    def _crystal_tables(self) -> CrystalTables:
        """Return the crystal route's tables; the caller is on that route."""
        tables = crystal_tables_of(self._problem.route)
        assert tables is not None
        return tables

    def _weights(self) -> Float[np.ndarray, " n_omega"]:
        """Return the temporal energy weights the absorbed-energy account uses."""
        assert self._energy_weights is not None
        return self._energy_weights

    def _absorber_powers(self, state: _State) -> tuple[float, float]:
        """Return the in-stage absorbers' powers at a state, J/m^3, J/m^2 or J/m.

        ``-eps0 c sum_{c, j, b} w_c w_b Re(a* T)``, with ``T`` each absorber's term
        alone (:meth:`CrystalPass.absorber_term
        <solprop.backends.numpy_ref.crystal_pass.CrystalPass.absorber_term>`): the
        energy per metre it removes; 0.0 for one that does not act in-stage. The term
        is zero off ``M``, where the state is too, so masking it changes no power.
        """
        crystal = self._crystal
        assert crystal is not None
        column = self._crystal_tables().column_weight
        weights = self._weights()
        powers = []
        for channel in ("node_collar", "temporal"):
            term = crystal.absorber_term(state, channel=channel)
            if term is None:
                powers.append(0.0)
                continue
            inner = np.einsum(
                "cjb,cjb,c,b->", np.real(state), np.real(term), column, weights
            ) + np.einsum(
                "cjb,cjb,c,b->", np.imag(state), np.imag(term), column, weights
            )
            powers.append(-EPS0 * C * float(inner))
        return powers[0], powers[1]

    @property
    def absorbed_ledger(self) -> AbsorbedLedger | None:  # numpydoc ignore=RT01
        """The committed absorbed-energy account; ``None`` when the run keeps none."""
        return self._ledger

    def absorbed_energy(self) -> Float[np.ndarray, "2"]:
        """Return what the node collar and the temporal absorber removed since launch.

        SEP 8 section 6.6, at the committed state's last accepted step, in the order
        of :data:`solprop.stats.catalogue.ABSORBED_ENERGY_CHANNELS`. The node collar
        and an in-stage temporal absorber are each the trapezoid rule over the
        accepted steps of the absorber's exact power at the step's two ends: for a
        constant rate ``alpha`` it overestimates a step's removal by the factor
        ``(x / 2) coth(x / 2) = 1 + x^2 / 12 + O(x^4)``, ``x = alpha dz``, and for a
        rate that varies over the nodes or in time the largest rate bounds it. The end
        of a step is the state before the split and the mask. A split temporal
        absorber is exact: each step's energy before the split less the energy after
        it and after the mask, whose removal is counted there. The spectral collar
        and the transverse ramp are rates at a plane (``absorbed_power``), not
        integrated here, so the launch energy is the state's energy plus this sum
        only while they remove nothing.

        At a plane a dense observation interpolates inside a step
        (:meth:`hold_interpolated`), the account is the one at the step's start plus
        the trapezoid from there to the plane, ``(z_p - z_s) / 2 (P(z_s) + P(z_p))``,
        with ``P(z_p)`` each in-stage absorber's power at the interpolated state: the
        same rule over a shorter last interval, its error the trapezoid's plus the
        interpolant's. A split temporal absorber's channel is the account at the
        step's start: the interpolated state has not been through the step's split.

        Returns
        -------
        numpy.ndarray
            The two energies, float64, shape ``(2,)``: J/m^2 (plane wave), J/m
            (line) or J (Cartesian).

        Raises
        ------
        BackendError
            If the run keeps no account: the problem is not a crystal problem or its
            request does not ask for ``absorbed_energy``.
            At an interpolated plane whose step is not the last one committed.
        """
        ledger = self._ledger
        if ledger is None:
            msg = (
                "absorbed_energy is kept only on the crystal route for a run whose "
                "request asks for it; this run's "
                f"{route_name(self._problem.route)} workspace keeps no account"
            )
            raise BackendError(msg)
        interpolated = self._interpolated
        if interpolated is None or self._state is not interpolated[0]:
            return np.array([ledger.node_collar, ledger.temporal])
        state, offset, dz = interpolated
        step_start = self._step_start
        if step_start is None or step_start[1] != dz:
            msg = (
                "absorbed_energy at an interpolated plane reads the account at the "
                "start of the step that crossed it, and the last committed step "
                "(length "
                f"{'none' if step_start is None else f'{step_start[1]:.6g} m'}) is "
                f"not the interpolated one ({dz:.6g} m)"
            )
            raise BackendError(msg)
        before = step_start[0]
        # The trapezoid from the step's start to the plane; a split temporal
        # absorber has no in-stage power, so its channel stays at the start's.
        powers = self._absorber_powers(state)
        return np.array(
            [
                before.node_collar
                + 0.5 * offset * (before.start_powers[0] + powers[0]),
                before.temporal + 0.5 * offset * (before.start_powers[1] + powers[1]),
            ]
        )

    def restore_absorbed_ledger(self, record: Mapping[str, object]) -> None:
        """Hand a resumed run the absorbed-energy account of the run it continues.

        The account leaves a run in its execution record (:meth:`metadata`'s
        ``absorbed_energy``) and comes back here, before the resumed state is loaded:
        the next :meth:`load` of a resumed start continues it, where without it the
        load refuses a run that keeps the account. A workspace whose run keeps none
        ignores it. The account is the one committed with the state the record was
        written at, its start-of-step powers included, so a resume from a saved plane
        continues it exactly as the unbroken run would.

        Parameters
        ----------
        record : collections.abc.Mapping
            ``node_collar``, ``temporal`` and ``mask_after_split``, J/m^2, J/m or J,
            and ``start_powers``, two powers, J/m^3, J/m^2 or J/m; and
            ``interpolated``, whether the record was written at a plane interpolated
            inside a step.

        Raises
        ------
        BackendError
            If the record was written at an interpolated plane, where the account is
            not one a step committed, or an entry is missing or not finite.
        """
        if record.get("interpolated") is not False:
            msg = (
                "absorbed_energy cannot continue from a plane interpolated inside a "
                "step: the account there is the step's start plus a trapezoid to the "
                "plane, not one a step committed (SEP 8 section 6.6); rerun from the "
                "launch with planes the steps land on"
            )
            raise BackendError(msg)
        try:
            powers = cast("Sequence[float]", record["start_powers"])
            ledger = AbsorbedLedger(
                node_collar=float(cast("float", record["node_collar"])),
                temporal=float(cast("float", record["temporal"])),
                mask_after_split=float(cast("float", record["mask_after_split"])),
                start_powers=(float(powers[0]), float(powers[1])),
            )
        except (KeyError, IndexError, TypeError, ValueError) as error:
            msg = f"the absorbed-energy record {dict(record)!r} is incomplete: {error}"
            raise BackendError(msg) from error
        if not all(math.isfinite(value) for value in _ledger_values(ledger)):
            msg = f"the absorbed-energy record {dict(record)!r} is not finite"
            raise BackendError(msg)
        self._restored = ledger

    def committed(self) -> _State:
        """Return the committed state, refusing an unloaded workspace.

        Returns
        -------
        numpy.ndarray
            The state itself, not a copy.

        Raises
        ------
        BackendError
            If no state is loaded.
        """
        if self._state is None:
            msg = "no initial state: start a session before propagating or observing"
            raise BackendError(msg)
        return self._state

    # --- the host source (SEP 49) ---------------------------------------------------

    def reserve_calls(self, count: int) -> None:
        """Reserve a whole trial's host-source calls before its first evaluation.

        Parameters
        ----------
        count : int
            The trial's logical response calls.

        Raises
        ------
        solprop.exceptions.ResponseBudgetError
            If the bound source's budget cannot pay for them.
        """
        if self._tdse_binding is not None:
            self._tdse_binding.reserve(count)

    def release_calls(self) -> None:
        """Release the unspent part of a trial's reservation."""
        if self._tdse_binding is not None:
            self._tdse_binding.release_reservation()

    def record_trial(self, *, accepted: bool) -> None:
        """Tell the bound source how the last reserved trial ended (SEP 20 5.8).

        Parameters
        ----------
        accepted : bool
            Whether it was accepted.
        """
        if self._tdse_binding is not None:
            self._tdse_binding.record_trial(accepted=accepted)

    def restore_atomic_ledger(self, atomic: Mapping[str, object]) -> None:
        """Restore a resumed run's atomic call counts into the bound source.

        Parameters
        ----------
        atomic : collections.abc.Mapping
            The persisted counts.

        Raises
        ------
        BackendError
            If no host source is bound.
        """
        if self._tdse_binding is None:
            raise BackendError("atomic call ledger requires a TDSE binding")
        self._tdse_binding.restore_ledger(AtomicCallLedger.from_record(atomic))

    def metadata(self) -> dict[str, object]:
        """Return the workspace's execution facts for the run's record.

        Returns
        -------
        dict
            With a host source, its ledger, execution and last evaluation; empty
            otherwise. JSON-serialisable.
        """
        record: dict[str, object] = {}
        ledger = self._ledger
        if ledger is not None:
            # The crystal route's account, which a resumed run continues
            # (restore_absorbed_ledger): JSON floats, which round-trip exactly.
            interpolated = self._interpolated
            record["absorbed_energy"] = {
                **dataclasses.asdict(ledger),
                "start_powers": list(ledger.start_powers),
                "interpolated": interpolated is not None
                and self._state is interpolated[0],
            }
        if self._tdse_binding is not None:
            record["atomic_calls"] = dataclasses.asdict(self._tdse_binding.ledger)
            record["tdse_execution"] = dict(self._tdse_binding.metadata())
            record["tdse_last_evaluation"] = self.stage_source.tdse_last_evaluation
            record["tdse_source"] = tdse_source.source_record(self._problem)
        return record

    # --- the quadrature alarm --------------------------------------------------------

    def reset_quadrature(self) -> None:
        """Forget the alarm, so that the next plane reports its own."""
        self.stage_source.reset_alarm()

    def hoist(self, z0: float) -> None:
        """Evaluate once per step what every stage of it subtracts.

        ``Phi`` is cumulative, so each stage's increment is against the same anchor.
        On the RDW gradient the Clenshaw pass over the scalar tables is the largest
        part of what the host does per step, and this is a sixth of it. The bundles
        :meth:`stage_bundles` kept are dropped.

        Parameters
        ----------
        z0 : float
            The step's anchor, m.
        """
        self._anchor = anchor(self._problem, z0, helpers=PLAIN)
        self._prepared.clear()

    def stage_bundles(
        self, z0: float, positions: Sequence[float]
    ) -> tuple[StageScalars, ...]:
        """Return the host scalars of several stages of one step, taken together.

        A trial knows all its stage positions before its first stage, and reading each
        scalar table once over all of them (:func:`solprop.translate.stage.scalars_at`)
        costs a Python call and a Clenshaw dispatch per table rather than per table and
        position. The bundles equal :meth:`stage_scalars`'s bit for bit, and are kept
        until the next :meth:`hoist`: a later :meth:`stage_scalars` at the same anchor
        and position returns the kept bundle, so a step loop written one stage at a
        time takes them without change. Bundles of several anchors are kept side by
        side (kernel schema 29): the low-storage engine reads each of its three
        positions as its own anchor. A caller passes only positions the trial will
        evaluate.

        Parameters
        ----------
        z0 : float
            The step's anchor, m.
        positions : collections.abc.Sequence of float
            The stages' positions, m.

        Returns
        -------
        tuple of solprop.translate.stage.StageScalars
            One bundle per position, in order.
        """
        prepared = self._prepared
        missing = [z1 for z1 in dict.fromkeys(positions) if (z0, z1) not in prepared]
        if missing:
            held = self._anchor if self._anchor.z == z0 else None
            for bundle in scalars_at(
                self._problem, z0, missing, at=held, helpers=PLAIN
            ):
                prepared[z0, bundle.z1] = bundle
        return tuple(prepared[z0, z1] for z1 in positions)

    def stage_scalars(self, z0: float, z1: float) -> StageScalars:
        """Return the host scalars of one stage, from the anchor to the node.

        The anchor's own weights come from :meth:`hoist` when the caller has already
        taken them for this step, and are evaluated here otherwise. A bundle
        :meth:`stage_bundles` took for this anchor and position is returned as kept.

        Parameters
        ----------
        z0 : float
            The step's anchor, m.
        z1 : float
            The stage's position, m.

        Returns
        -------
        solprop.translate.stage.StageScalars
            The bundle.
        """
        kept = self._prepared.get((z0, z1))
        if kept is not None:
            return kept
        held = self._anchor if self._anchor.z == z0 else None
        return scalars(self._problem, z0, z1, at=held, helpers=PLAIN)

    def delta_phi(
        self, bundle: StageScalars
    ) -> Complex[np.ndarray, "n_modes n_pol n_omega"]:
        """Return the stage's propagator exponent from the bundle.

        One linear combination of the terms the workspace holds over the bundle's
        floats. A problem that took the z table has no such form and falls back to
        :func:`solprop.translate.linop.delta_phi`.

        Parameters
        ----------
        bundle : solprop.translate.stage.StageScalars
            The stage's scalars.

        Returns
        -------
        numpy.ndarray
            ``Phi(z1) - Phi(z0)`` in the state's layout.
        """
        if bundle.phi_delta is None or self._terms.phi is None:
            return delta_phi(self._problem.linear, bundle.z0, bundle.z1, helpers=PLAIN)
        return combine(bundle.phi_delta, self._terms.phi)

    def prefactor(
        self, bundle: StageScalars
    ) -> Complex[np.ndarray, "n_modes n_pol n_omega"]:
        """Return the response prefactor at the stage's position, from the bundle.

        Parameters
        ----------
        bundle : solprop.translate.stage.StageScalars
            The stage's scalars.

        Returns
        -------
        numpy.ndarray
            The prefactor times the crop scale, in the unit
            :class:`~solprop.translate.responses.CompiledResponses` states.
        """
        if bundle.prefactor is None or self._terms.prefactor is None:
            return prefactor_at(self._problem.responses, bundle.z1, helpers=PLAIN)
        return combine(bundle.prefactor, self._terms.prefactor)

    def unitary_phase(
        self, bundle: StageScalars
    ) -> Float[np.ndarray, "n_modes n_pol n_omega"]:
        """Return ``Im Phi`` at the stage's position, from the same terms.

        An expansion of ``Phi`` is cumulative and vanishes at the start of the range,
        so its value at a position is the bundle's ``phi_at`` against the same arrays
        and the noise costs no second representation.

        Parameters
        ----------
        bundle : solprop.translate.stage.StageScalars
            The stage's scalars.

        Returns
        -------
        numpy.ndarray
            The phase, rad, in the state's layout.
        """
        if bundle.phi_at is None or self._terms.phi is None:
            return unitary_phase(self._problem.linear, bundle.z1)
        return np.imag(combine(bundle.phi_at, self._terms.phi))

    def _noise_field(
        self, noise: NoiseRealisation | None
    ) -> Complex[np.ndarray, "n_modes n_pol n_omega"] | None:
        """Return the noise realisation to carry, in the canonical layout.

        - Returns: the noise spectrum, or ``None`` when no noise model is active.
        """
        if self._problem.initial.noise_model == "none":
            return None
        if noise is not None:
            return noise_spectrum(noise, self._problem.shape)
        return self._problem.initial.noise0

    def noise_at(
        self, bundle: StageScalars
    ) -> Complex[np.ndarray, "n_modes n_pol n_omega"] | None:
        """Return the shot-noise field advanced to a stage's position.

        ``N(z) = N0 exp(i Im Phi(omega, z))``: dispersion yes, loss and gain no, from
        the same terms as the linear flow, so the noise costs one multiply-add per
        element per stage and no transform.

        Parameters
        ----------
        bundle : solprop.translate.stage.StageScalars
            The stage's scalars.

        Returns
        -------
        numpy.ndarray or None
            The advanced noise, or ``None`` when the modified model is not in use.
        """
        if self._noise is None:
            return None
        return self._noise * np.exp(1j * self.unitary_phase(bundle))

    def noise_phase(
        self, z: float
    ) -> Float[np.ndarray, "n_modes n_pol n_omega"] | None:
        """Return ``Im Phi`` at a position, or ``None`` without a noise model.

        Parameters
        ----------
        z : float
            The position, m.

        Returns
        -------
        numpy.ndarray or None
            The phase in radians, in the state's layout.
        """
        if self._problem.initial.noise_model == "none":
            return None
        phase = self.unitary_phase(self.stage_scalars(z, z))
        return np.ascontiguousarray(np.broadcast_to(phase, self._problem.shape))

    def source(
        self,
        lab: Complex[np.ndarray, "n_modes n_pol n_omega"],
        anchor: float,
        position: float,
        *,
        purpose: TDSEPurpose = "predictor",
    ) -> tuple[
        Complex[np.ndarray, "n_modes n_pol n_omega"],
        Complex[np.ndarray, "n_modes n_pol n_omega"],
    ]:
        """Evaluate the source once, in the interaction frame of a step's anchor.

        The one expensive evaluation of an interaction-formulation Adams step: the
        nonlinear source at a lab-frame field, with the run's noise and in-stage
        absorber. A propagator :meth:`propagator` held for the same pair is reused.

        Parameters
        ----------
        lab : numpy.ndarray
            The lab-frame field at `position`, in the state's layout.
        anchor, position : float
            The step's anchor and the evaluation position, m.
        purpose : {'startup', 'predictor', 'corrected', 'diagnostic'}, optional
            The host source's accounting label; ignored when none is bound.

        Returns
        -------
        numpy.ndarray
            ``U(anchor, position) N(lab, position)``.
        numpy.ndarray
            ``U(position, anchor)``, with ``U(z_2, z_1) = exp(Phi(z_2) - Phi(z_1))``.
        """
        held = self._held
        if held is not None and held[0] == anchor and held[1] == position:
            bundle, propagator = held[2], held[3]
        else:
            bundle = self.stage_scalars(anchor, position)
            propagator = np.exp(self.delta_phi(bundle))
        self._held = None
        noise = self.noise_at(bundle)
        field_in = lab if noise is None else lab + noise
        return (
            self.nonlinear(field_in, bundle, 1.0 / propagator, purpose=purpose),
            propagator,
        )

    def coupled_block(self, z: float, dz: float) -> CoupledBlock | None:
        """Return the frozen block of the section a step from `z` is anchored in.

        The exponential formulation steps a coupled flow's constant-Schur and
        frozen-residual sections against the reference ``(Delta Phi / h) I + G_s``
        (SEP 16 section 4.5), with ``G_s`` the frozen block of the step's section.

        Parameters
        ----------
        z : float
            Where the step starts, m.
        dz : float
            The step, m.

        Returns
        -------
        solprop.backends.numpy_ref.adams_kernels.CoupledBlock or None
            The step's frozen block, or ``None`` without a coupled flow.
        """
        flow = self._flow
        if flow is None:
            return None
        bundle = self.stage_scalars(z, z + dz)
        section = bundle.flow_section
        assert section is not None
        residual = None
        if flow.residual_terms is not None:
            if self._block_residual is None:
                self._block_residual = BlockResidual(flow)
            residual = functools.partial(self._block_residual, section)
        return CoupledBlock(
            active=flow.active,
            vectors=flow.vectors[section],
            triangular=flow.triangular[section],
            section=section,
            end_weights=bundle.flow_weights,
            residual=residual,
        )

    def lab_source(
        self,
        lab: Complex[np.ndarray, "n_modes n_pol n_omega"],
        position: float,
        *,
        purpose: TDSEPurpose = "predictor",
    ) -> Complex[np.ndarray, "n_modes n_pol n_omega"]:
        """Evaluate the source once, untransported, at a lab-frame field.

        The same passes as :meth:`source`, with the stage's inverse propagator
        replaced by ones: a multiplication by one is exact, so the sample is the
        lab-frame source bit for bit, and every route's evaluation stays the one the
        Runge-Kutta trial uses. The sample the exponential formulation and the
        low-storage step integrate.

        `lab` is taken as given: it is not masked to the active band, as
        :meth:`load` masks the state it loads. On a masked field the sample equals the
        hoisted first stage at the same position bit for bit; a field with content
        outside the band (an unmasked launch) is another input, whose source differs by
        what that content makes (4.3e-13 of the peak on the optmat argon capillary).
        The stage scalars at ``(position, position)`` do not depend on the anchor last
        hoisted: a held anchor is reused only at its own position.

        Parameters
        ----------
        lab : numpy.ndarray
            The lab-frame field at `position`, in the state's layout.
        position : float
            The evaluation position, m.
        purpose : {'startup', 'predictor', 'corrected', 'diagnostic'}, optional
            The host source's accounting label; ignored when none is bound.

        Returns
        -------
        numpy.ndarray
            The complete source ``F`` in the lab frame.
        """
        bundle = self.stage_scalars(position, position)
        noise = self.noise_at(bundle)
        field_in = lab if noise is None else lab + noise
        return self.nonlinear(field_in, bundle, self._lab_frame, purpose=purpose)

    def propagator(
        self, anchor: float, position: float, *, hold: bool = False
    ) -> Complex[np.ndarray, "n_modes n_pol n_omega"]:
        """Return the linear propagator ``U(position, anchor)``.

        Only the Adams engine holds it for the step's source call (:meth:`source`): the
        low-storage engine applies its flows at once, and a held one would be a volume
        its ledger does not name.

        Parameters
        ----------
        anchor, position : float
            The step's anchor and its end, m.
        hold : bool, optional
            Whether to keep it for the next :meth:`source` at the same pair.

        Returns
        -------
        numpy.ndarray
            ``exp(Phi(position) - Phi(anchor))`` in the state's layout, an array the
            caller owns.
        """
        bundle = self.stage_scalars(anchor, position)
        propagator = np.exp(self.delta_phi(bundle))
        if hold:
            self._held = (anchor, position, bundle, propagator)
        return propagator

    def channels(
        self,
        values: Complex[np.ndarray, "n_modes n_pol n_omega"],
        action: Complex[np.ndarray, "n_active_c n_modes_c_out n_modes_c_in"] | None,
    ) -> Complex[np.ndarray, "n_modes n_pol n_omega"]:
        """Mix the channel axis by one coupled-flow action, or return the values.

        Parameters
        ----------
        values : numpy.ndarray
            Any array of the state's layout.
        action : numpy.ndarray or None
            The action on the active bins, or ``None`` for a problem with no coupled
            flow, which is every route but the coherent wall.

        Returns
        -------
        numpy.ndarray
            The mixed values, or `values` itself.
        """
        if self._flow is None or action is None:
            return values
        return apply_flow(values, action, self._flow.active)

    def residual(
        self,
        lab: Complex[np.ndarray, "n_modes n_pol n_omega"],
        section: int,
        bundle: StageScalars,
    ) -> Complex[np.ndarray, "n_modes n_pol n_omega"] | None:
        """Return the explicit residual's lab-frame source term, or nothing.

        ``None`` for every problem but a ``"frozen_residual"`` coupled flow: the
        constant section has an identically zero residual and is not multiplied by
        one, so its arithmetic is bit for bit what it was.

        Parameters
        ----------
        lab : numpy.ndarray
            The stage's lab-frame field.
        section : int
            The step's flow section.
        bundle : solprop.translate.stage.StageScalars
            The stage's scalars, with the section's weights.

        Returns
        -------
        numpy.ndarray or None
            ``R_s(z_1) u`` in the state's layout, or ``None``.
        """
        flow = self._flow
        if flow is None or flow.residual_terms is None:
            return None
        assert bundle.flow_weights is not None
        return residual_drive(
            lab,
            residual_action(flow, section, bundle.flow_weights),
            flow.active,
            flow.residual_bins,
        )

    def flow_actions(
        self, section: int, dz: float
    ) -> Callable[
        [float],
        tuple[
            Complex[np.ndarray, "n_active_a n_modes_a_out n_modes_a_in"] | None,
            Complex[np.ndarray, "n_active_b n_modes_b_out n_modes_b_in"] | None,
        ],
    ]:
        """Return the memoised forward and inverse flow actions of one step.

        The generator is **frozen** across the step -- at the midpoint of the section
        the step's anchor lies in -- so an action depends on the stage fraction only
        through the length ``c_i h`` it covers, and the six distinct DOPRI5 fractions
        need at most six pairs; the tableau uses the last one twice and the zero
        fraction is the identity. The whole step's pair is checked against that
        section's declared conditioning row, which bounds every shorter one because
        ``exp(c dz (mu_max - mu_min))`` increases with ``c``.

        The pairs also survive **between** steps, for the one section and trial length
        last seen: a fixed schedule and an accepted adaptive step both repeat their
        ``dz``, and an action that depends on nothing but ``dz`` and a frozen generator
        is then the same matrix. Exactly one pair of them is held, so what a step has
        resident at its peak -- which is what :meth:`memory_ledger` reports -- is
        unchanged, and a step that crosses into the next section rebuilds, which is a
        cache invalidation at the section edge and is what makes the edge a kink of
        the flow (``docs/dev/stepper.md`` section 2). The conditioning of a held
        length was measured when it was built.

        Parameters
        ----------
        section : int
            The section the step's anchor lies in.
        dz : float
            The length of the trial step, m.

        Returns
        -------
        callable
            ``fraction -> (U, U^-1)``, each ``None`` when no coupled flow is carried.
        """
        flow = self._flow
        if flow is None:
            return lambda fraction: (None, None)  # noqa: ARG005
        held = self._flow_cache
        key = (section, dz)
        cache: dict[float, tuple[np.ndarray | None, np.ndarray | None]] = (
            held[1] if held is not None and held[0] == key else {}
        )
        self._flow_cache = (key, cache)

        def _action(
            fraction: float,
        ) -> tuple[np.ndarray | None, np.ndarray | None]:
            """Return the pair at a stage fraction, computing it at most once.

            - ``fraction``: the tableau node ``c_i``, dimensionless, in ``[0, 1]``.
            - Returns: the forward and inverse actions, or ``(None, None)`` at fraction
              zero, where both are the identity.
            """
            if fraction == 0.0:
                return None, None
            if fraction not in cache:
                pair = flow_action(flow, section, fraction * dz)
                if fraction == 1.0:
                    check_flow_conditioning(flow, section, pair, dz)
                cache[fraction] = pair
            return cache[fraction]

        return _action

    def finish(
        self,
        state: Complex[np.ndarray, "n_modes n_pol n_omega"],
        dz: float,
    ) -> tuple[Complex[np.ndarray, "n_modes n_pol n_omega"], AcceptRecord]:
        """Apply the once-per-accepted-step boundary treatments to a kept step.

        The hard band mask and, when the ``"split_step"`` absorber scheme is active,
        the temporal collar, followed by the mask again: its product in time spreads
        content into every bin, so the band is imposed last. On a crystal route the
        mask is the sample mask ``M`` (:meth:`mask`). Applied only to a step
        that is kept, never to one about to be thrown away. While a monitor of that
        scheme is bound, the split collar's sums are taken here from the masked field
        **before** the split, the field the removal and the occupancies describe
        (SEP 52 section 4): what the split removes, ``P (1 - exp(-alpha h))``, and
        the energies of ``P exp(-alpha h / 2)``.

        On a crystal run that keeps the absorbed-energy account (SEP 8 section 6.6;
        :meth:`absorbed_energy`), the step's removal is accounted here and committed
        when the returned state is installed: the in-stage absorbers' powers at
        `state`, before the mask and the split, close the step's trapezoid; a split
        temporal absorber's removal is the energy before the split less the energy
        after it and the mask; and the in-stage powers of the returned state open the
        next step's trapezoid.

        The account costs memory while it runs: each in-stage absorber's power forms
        that absorber's term, a state-sized array with the transverse transforms'
        temporaries beside it, twice per step (at `state` and at the returned state),
        and the returned state is held with the step's account until it is installed.
        Measured on a 32-node line, the local peak above the call's inputs is about
        7.0 states with an in-stage absorber against 1.1 without the account, and 5.8
        against 5.0 under the split scheme.

        Parameters
        ----------
        state : numpy.ndarray
            The state at the end of an accepted step, shape ``(n_modes, n_pol,
            n_omega)``; not modified.
        dz : float
            The length of that step, m, which the collar's rate needs.

        Returns
        -------
        numpy.ndarray
            The finished state, a new array.
        solprop.backends.engines.AcceptRecord
            The split collar's sums; the defaults (nothing removed, nothing found)
            without a split collar or a bound monitor of its scheme.
        """
        ledger = self._ledger
        # The trapezoid's end: the state as the step left it, before the split.
        end = None if ledger is None else self._absorber_powers(state)
        masked = self.mask(state)
        responses = self._problem.responses
        rate = responses.temporal_absorber
        if rate is None or responses.absorber_scheme != "split_step":
            # Either there is no collar, or ADR-025's other scheme applied it inside
            # every stage, where it is already in the accepted state.
            if ledger is not None and end is not None:
                # The masked state is the state itself (a stage leaves nothing off
                # M), so its powers open the next step as they closed this one.
                self._hold_account(masked, ledger, dz, end, end)
            return masked, AcceptRecord()
        record = AcceptRecord()
        monitor = self._monitor
        if monitor is not None and monitor.split:
            # The time factor acts alike on every column of any transverse basis, so
            # the stored state's power is what the split takes of, wherever it acts.
            # What it finds is what the occupancies are judged on. On a crystal
            # problem `removed` is the cycle-averaged removal (crystal_split_sums),
            # not the account's below, which differences the real signal's energies.
            sums = (
                monitor.split_sums(masked, dz)
                if self._admitted is None
                else crystal_split_sums(monitor, masked, dz)
            )
            record = AcceptRecord(removed=float(sums[0]), found=sums[1:])
        if ledger is None or end is None:
            return self._split(masked, rate, dz), record
        # Exact: the energies around the split, the mask's removal after it included.
        tables, weights = self._crystal_tables(), self._weights()
        removed: list[float] = []
        before = crystal_energy(masked, tables, weights)
        finished = self._split(masked, rate, dz, removed=removed)
        split = before - crystal_energy(finished, tables, weights)
        self._hold_account(
            finished,
            ledger,
            dz,
            end,
            self._absorber_powers(finished),
            split=(split, math.fsum(removed)),
        )
        return finished, record

    def _hold_account(
        self,
        finished: _State,
        ledger: AbsorbedLedger,
        dz: float,
        end: tuple[float, float],
        start: tuple[float, float],
        *,
        split: tuple[float, float] | None = None,
    ) -> None:
        """Hold a step's absorbed-energy account until `finished` is installed.

        `end` closes the step's trapezoid, `start` opens the next one's, and `split`
        is the split's removal and the mask's part of it.
        """
        node_collar = ledger.node_collar + 0.5 * dz * (ledger.start_powers[0] + end[0])
        temporal = ledger.temporal + 0.5 * dz * (ledger.start_powers[1] + end[1])
        after_split = ledger.mask_after_split
        if split is not None:
            temporal += split[0]
            after_split += split[1]
        self._pending = (
            finished,
            AbsorbedLedger(
                node_collar=node_collar,
                temporal=temporal,
                mask_after_split=after_split,
                start_powers=start,
            ),
            dz,
        )

    def _split(
        self,
        masked: Complex[np.ndarray, "n_modes n_pol n_omega"],
        rate: np.ndarray,
        dz: float,
        *,
        removed: list[float] | None = None,
    ) -> Complex[np.ndarray, "n_modes n_pol n_omega"]:
        """Apply the split temporal collar to a masked state, and the mask after it.

        On a crystal route the line and Cartesian kinds take the free branch and the
        plane wave the last one, each ending in the sample mask, whose removal is
        appended to `removed` when it is given. The free branch applies the temporal
        rate at each laboratory node alone: the node collar is an in-stage term under
        both schemes, so applying it here too would apply it twice.
        """
        geometry = self._problem.transform.geometry
        if geometry is not None and geometry.kind == "slab":
            # A (p, y) row is a modal amplitude whose time signal is a real field's,
            # and the rate is the same at every node, so it is applied row by row.
            transform = self._problem.transform
            physical = slab_rows(transform, masked)
            chunk = self.node_chunk
            for first in range(0, len(physical), chunk):
                rows = slice(first, first + chunk)
                physical[rows] = apply_temporal_rate(
                    physical[rows], rate, dz, kind=self._kind
                )
            return self.mask(slab_columns(transform, physical))
        if geometry is not None and geometry.kind == "free":
            nx, ny = geometry.shape
            shape = (ny, nx, *masked.shape[1:])
            physical = np.fft.ifft2(masked.reshape(shape), axes=(0, 1)).reshape(
                masked.shape
            )
            chunk = self.node_chunk
            for first in range(0, len(physical), chunk):
                rows = slice(first, first + chunk)
                physical[rows] = apply_temporal_rate(
                    physical[rows], rate, dz, kind=self._kind
                )
            result = np.fft.fft2(physical.reshape(shape), axes=(0, 1)).reshape(
                masked.shape
            )
            return self._split_mask(result, removed)
        # The product in time spreads content across every bin, the DC among them, so
        # the band is imposed again after it, as the in-stage term is masked.
        return self._split_mask(
            apply_temporal_rate(masked, rate, dz, kind=self._kind), removed
        )

    def _split_mask(self, state: _State, removed: list[float] | None) -> _State:
        """Apply the mask that ends the split, counting its removal when asked."""
        if removed is None:
            return self.mask(state)
        return self._crystal_mask(state, removed=removed)

    def score_quadrature(self) -> tuple[float, float]:
        """Score the quadrature from the last stage of an accepted step.

        :meth:`StageSource.score_quadrature
        <solprop.backends.numpy_ref.source.StageSource.score_quadrature>`: a statistic
        and a warning, never a controller input.

        Returns
        -------
        float
            The alarm, dimensionless, or NaN.
        float
            Where the last stage was evaluated, m, or NaN without one.
        """
        return self.stage_source.score_quadrature()

    def error_norm(
        self,
        error: Complex[np.ndarray, "n_modes n_pol n_omega"],
        state: Complex[np.ndarray, "n_modes n_pol n_omega"],
        advanced: Complex[np.ndarray, "n_modes n_pol n_omega"],
    ) -> float:
        """Return the controller's scaled norm of a trial step's embedded difference.

        Parameters
        ----------
        error : numpy.ndarray
            The embedded difference, carried to the step's end.
        state : numpy.ndarray
            The state before the step.
        advanced : numpy.ndarray
            The state after it.

        Returns
        -------
        float
            The scaled norm.
        """
        return error_norm(
            error,
            state,
            advanced,
            self._problem.grids.norm_mask,
            self._stepper.controller,
        )

    def stats(self, spec: StatsSpec, z: float) -> dict[str, np.ndarray]:
        """Collect the requested statistics of the committed state at a position.

        On a crystal problem the level bound by :meth:`bind_crystal_statistics` is
        passed on. With a level stated (not ``None``) the mask diagnostic is taken at
        every plane, whether or not ``mask_shares`` is asked, and the first plane whose
        off-mask ratio (``mask_shares[2]``) exceeds the level since the last
        :meth:`load` logs the warning
        (:func:`~solprop.backends.crystal_statistics.warn_mask_share`); later planes
        do not. With ``None`` the diagnostic is taken only for ``mask_shares``.

        Parameters
        ----------
        spec : solprop.stats.StatsSpec
            Which statistics and which windows.
        z : float
            The committed state's position, m.

        Returns
        -------
        dict
            Small host arrays keyed by statistic name
            (:meth:`~solprop.backends.numpy_ref.statistics.ReferenceStatistics.collect`).
        """
        state = self.committed()
        crystal = self._crystal
        if crystal is not None and not spec.names and self._mask_warning is not None:
            # The warning stated for the run reads the diagnostic at every plane.
            self._warn_mask(mask_share_ratios(crystal.mask_shares(state)), z)
        if crystal is not None and spec.names:
            if not self._mask_warning_bound:
                msg = (
                    f"statistics {list(spec.names)!r} on the "
                    f"{route_name(self._problem.route)} route need "
                    "NumpyWorkspace.bind_crystal_statistics(mask_warning=...) first: "
                    "the crystal entry point states the mask-share warning level, or "
                    "None for no warning; SEP 8 Appendix E sets no value"
                )
                raise BackendError(msg)
            # The absorbed-energy account where the run keeps one; a statistic that
            # reads a reading not kept is refused by name. The mask diagnostic is one
            # more pass of the quadratic source, taken where it is asked or a warning
            # level is stated.
            diagnose = "mask_shares" in spec.names or self._mask_warning is not None
            shares = crystal.mask_shares(state) if diagnose else None
            readings = CrystalReadings(
                absorbed_energy=None
                if self._ledger is None
                else self.absorbed_energy(),
                mask_shares=shares,
            )
            values = self.statistics.collect(
                spec,
                state,
                z,
                alarm=self.stage_source.alarm,
                mask_warning=self._mask_warning,
                readings=readings,
            )
            if shares is not None:
                self._warn_mask(mask_share_ratios(shares), z)
            return values
        nonlinear = None
        if self._launch is not None and holds_launch(spec):
            # N = E - U(z, z0) E0: at the launch U is exp(0) = 1 and the state is the
            # loaded launch, so N is exactly zero there (SEP 53 section 4.1).
            with np.errstate(over="ignore", invalid="ignore"):
                flow = self.propagator(self._launch_z, z)
            if not np.all(np.isfinite(flow)):
                # SEP 53 (R3): a gain bin's flow from the launch overflows binary64,
                # so N cannot be formed; refused before anything is published.
                msg = (
                    "the launch field carried by the linear flow over "
                    f"{z - self._launch_z:g} m overflows binary64 on an active bin (a "
                    "gain medium): apertures with field='nonlinear' cannot form the "
                    "nonlinear part there"
                )
                raise BackendError(msg)
            nonlinear = state - flow * self._launch
        return self.statistics.collect(
            spec, state, z, alarm=self.stage_source.alarm, nonlinear=nonlinear
        )

    def nonlinear(
        self,
        lab: Complex[np.ndarray, "n_modes n_pol n_omega"],
        bundle: StageScalars,
        inverse_propagator: Complex[np.ndarray, "n_modes n_pol n_omega"],
        *,
        purpose: TDSEPurpose = "predictor",
    ) -> Complex[np.ndarray, "n_modes n_pol n_omega"]:
        """Evaluate one stage derivative through the transform passes.

        :meth:`StageSource.evaluate
        <solprop.backends.numpy_ref.source.StageSource.evaluate>`, on every route.

        Parameters
        ----------
        lab : numpy.ndarray
            The stage's lab-frame field, in the state's layout.
        bundle : solprop.translate.stage.StageScalars
            The stage's scalars.
        inverse_propagator : numpy.ndarray
            The factor that carries the derivative back to the step's anchor.
        purpose : {'startup', 'predictor', 'corrected', 'diagnostic'}, optional
            The host source's accounting label; ignored when none is bound.

        Returns
        -------
        numpy.ndarray
            The stage derivative in the anchor's frame.
        """
        return self.stage_source.evaluate(
            lab, bundle, inverse_propagator, purpose=purpose
        )

    def exponents(
        self,
    ) -> Callable[[float, StageScalars], Complex[np.ndarray, "n_modes n_pol n_omega"]]:
        """Return the memoised ``dPhi`` of a step, keyed by the stage fraction.

        The anchor is hoisted once per step and each exponent is evaluated once and
        negated for the inverse, never evaluated forward and backward independently
        (``docs/dev/stepper.md`` section 4). The propagator mode decides whether the
        exponents are kept for the whole step or evaluated per stage; the exponent
        itself is one linear combination of the terms over the bundle's weights,
        whatever the representation (:mod:`solprop.translate.stage`).

        Returns
        -------
        callable
            ``(fraction, bundle) -> dPhi``, of the state's broadcast shape.
        """
        if self._propagator_mode == "recompute":
            return lambda fraction, bundle: self.delta_phi(bundle)  # noqa: ARG005
        cache: dict[float, Complex[np.ndarray, "n_modes n_pol n_omega"]] = {}

        def _exponent(
            fraction: float, bundle: StageScalars
        ) -> Complex[np.ndarray, "n_modes n_pol n_omega"]:
            """Return ``dPhi`` at a stage fraction, computing it at most once.

            - ``fraction``: the tableau node ``c_i``, dimensionless, in ``[0, 1]``.
            """
            if fraction not in cache:
                cache[fraction] = self.delta_phi(bundle)
            return cache[fraction]

        return _exponent

    def memory_ledger(self) -> dict[str, int]:
        """Return the size of every buffer the workspace works in, in bytes.

        The reference backend allocates its stage and transform buffers per pass instead
        of keeping a preallocated pool, so this reports what one step has resident at
        its peak -- which is what the optimised backends hold for the whole run, and
        what the budget of ``docs/dev/architecture.md`` section 8 is measured against.
        Every buffer is named even when it is empty.

        The space-domain entries are sized by
        :attr:`node_chunk` and not by the
        node count, which is the whole point of the chunk loop (``architecture.md``
        section 13): holding ``(n_to, n_pol n_nodes)`` for every node at once would be
        210 MB against 45 MB on the comb-to-continuum target.

        Returns
        -------
        dict
            Buffer name to bytes.
        """
        problem = self._problem
        distinct = int(np.unique(np.append(self._stepper.tableau.nodes, 1.0)).size)
        general: dict[str, int] = dict.fromkeys(_GENERAL_LEDGER_ROWS, 0)
        maps = self.stage_source.general
        if maps is not None:
            general = general_memory(maps, problem.grids.n_to, problem.grid_kind)
        crystal = self._crystal
        return adams_memory(problem, self._stepper) | {
            # The rows' one definition, in `solprop.backends.memory`.
            **reference_base_memory(
                problem,
                self._stepper,
                tabulating=self._propagator_mode == "tabulate",
                embedded=self.stage_source.embedded,
                noise=self._noise is not None,
                statistics_weight=self.statistics.power_weight_bytes,
                spatial_absorber=self.stage_source.spatial_absorber_bytes,
                node_chunk=self.node_chunk,
            ),
            # The coupled flow's own resident arrays: the frozen block of every
            # section with its Schur factors, the residual's terms, and the one
            # forward/inverse action pair held for the section and length last seen.
            # All of them are on the active bins alone.
            # The held launch field and the exact apertures' weights (SEP 53).
            "far_field_launch": (
                16 * math.prod(problem.shape)
                if self._wants_launch or self._launch is not None
                else 0
            ),
            "far_field_exact_weights": self.statistics.exact_weight_bytes,
            # A transverse index profile's matrices and column factor (SEP 57).
            **index_profile_memory(problem, "numpy_ref"),
            "coupled_flow_factors": 0
            if self._flow is None
            else self._flow.vectors.nbytes
            + self._flow.triangular.nbytes
            + self._flow.frozen.nbytes,
            "coupled_flow_residual_terms": 0
            if self._flow is None or self._flow.residual_terms is None
            else self._flow.residual_terms.nbytes,
            "coupled_flow_actions": 0
            if self._flow is None
            else 2 * distinct * self._flow.frozen[0].nbytes,
            # The general modal route's buffers are its own: the two execution maps,
            # the per-node tensor and the record's resident E/H reference are
            # whole-problem allocations no chunk shrinks, and its chunk buffers are
            # three components wide and complex on a grid where the channel ones are
            # one or two and real. Every row is zero on every
            # other route.
            **general,
            # The crystal pass's buffers and the route's held tables, operator and
            # prefactor (SEP 8 section 6.8); every row is zero on every other route.
            **crystal_ledger(
                problem,
                node_chunk=self.node_chunk,
                absorbing=crystal is not None and crystal.absorbing,
            ),
            # A low-storage march's state at its last field-free plane (SEP 22, Q14),
            # held from the first such plane; the admission charges it beforehand.
            **(
                {}
                if self._tdse_binding is None
                else {
                    f"tdse_{name}": size
                    for name, size in self._tdse_binding.memory_ledger().items()
                }
            ),
        }

    def close(self) -> None:
        """Release the buffers. Idempotent."""
        self._state = None
        self._noise = None
        self._launch = None
        self.stage_source.close()
        self._flow_cache = None
        self.statistics.close()
        self._held = None


_GENERAL_LEDGER_ROWS = (
    "general_synthesis",
    "general_projection",
    "general_stage_maps",
    "general_tensor",
    "general_scaled_state",
    "general_node_spectrum",
    "general_node_field",
    "general_node_pair",
    "general_node_weighted",
    "general_node_polarisation",
    "general_node_source",
    "general_node_drive",
    "general_node_histories",
    "general_node_drive_spectrum",
    "general_node_delayed",
    "general_delayed_tensor",
    "general_delayed_spectrum",
)
"""The ledger rows of the general modal route, named even when they are empty.

``memory_ledger`` names every buffer on every route, so a problem that is not a
general modal guide reports these as zero rather than omitting them
(:func:`solprop.backends.numpy_ref.general_modal.general_memory` fills them).
"""


def _clean_launch_columns(
    field: Complex[np.ndarray, "n_modes n_pol n_omega"],
    noise: Complex[np.ndarray, "n_modes n_pol n_omega"],
    active: np.ndarray,
) -> Float[np.ndarray, " n_modes"]:
    """Return each column's energy in a masked launch, less the input noise it carries.

    That is ``mask(field + noise) - noise``: the launch on the active band, and the
    noise alone off it, as a supplied realisation needn't be masked. Formed from the
    parts, so that no state has to come back from where it lives to subtract the noise.

    - ``active``: the active band's mask, shape ``(n_omega,)``.
    """
    inside = np.abs(field[..., active]) ** 2
    outside = np.abs(noise[..., ~active]) ** 2
    return np.sum(inside, axis=(1, 2)) + np.sum(outside, axis=(1, 2))
