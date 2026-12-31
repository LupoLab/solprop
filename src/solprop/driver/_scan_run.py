# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Build scan points, collect bounded output, and coordinate durable results.

The engine behind :func:`solprop.driver.scan.run_scan`. :func:`execute_scan` validates
the retention options, resolves the executor (the CLI policy of
:mod:`solprop.driver._scan_context`, else ``Local``) and hands it one ``_Job`` per point
with a ``_Work``: the picklable per-point callable that builds the point's simulation,
runs it into a ``_Capture`` and returns a :class:`~solprop.output.scan.PointResult`.
``_Capture`` is a bounded memory output that keeps only the statistics, the selected
field planes and the reductions. Results are committed on one of two paths: under
``Local`` and ``Pool`` this process claims each point in its own
:class:`~solprop.output.scan.ScanWriter` and commits it as it arrives (``_jobs``,
``_collect``); under ``Queue`` and ``Slurm`` the controllers publish artifacts to the
queue directory, which is collected into the scan file at the end
(:func:`~solprop.driver.executors.queue.collect`). ``_Display`` and ``_ScanEvents``
carry the outer progress display and a scan reporter's point events;
:func:`launch_statistics` loads a probed backend's launch plane for resource admission.
"""

import copy
import dataclasses
import hashlib
import inspect
import logging
import math
import time
import traceback
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast

import numpy as np

from solprop.backends import select
from solprop.backends.events import ObservationReady, Terminal
from solprop.backends.protocol import Backend
from solprop.backends.registry import device_build as _device_build
from solprop.backends.session import Start
from solprop.backends.sessions import start_session
from solprop.driver._scan_context import current_executor
from solprop.driver._scan_model import Scan, ScanPoint, name_seed
from solprop.driver.executors import Executor, Local
from solprop.driver.executors._request import ScanRequest
from solprop.driver.executors.pool import PlaneScalars, peak_rss
from solprop.driver.executors.queue import Queue, collect
from solprop.driver.executors.slurm import Slurm
from solprop.driver.routes import crystal as crystal_route
from solprop.driver.run import _crystal_binding, _forget_crystal_binding
from solprop.driver.runner import SimulationRunner
from solprop.driver.simulation import Simulation
from solprop.exceptions import DriverError, ExecutorError, OutputError, StopRequested
from solprop.fourier import spectrum_to_optics
from solprop.log import (
    BarReporter,
    NullScanReporter,
    ProgressChoice,
    ProgressReporter,
    ScanReporter,
    StopFlag,
    is_interactive,
)
from solprop.output.hdf5 import HDF5Output, _dataset, open_file
from solprop.output.memory import MemoryOutput
from solprop.output.metadata import RunMetadata
from solprop.output.records import RecipeRecord, SavedPlane
from solprop.output.scan import PointResult, ScanWriter
from solprop.output.store import FieldRetention, field_retention_refusal
from solprop.processing.scans import Reduction, ScanOutput, _Builtin, _provenance
from solprop.translate.problem import PropagationProblem
from solprop.translate.routes import tdse_of

logger = logging.getLogger(__name__)

STOPPED = "stopped by the caller's stop flag; not committed, so a rerun computes it"
"""The error text of a point the scan's stop flag stopped (SEP 41, S17)."""

_PROGRESS_CHOICES = ("auto", "bar", "log", "none")

_DURABLE_STOP = (
    "{name} refuses stop=: its points run in other processes or on other machines, "
    "which a flag in this process cannot reach. Stop them with the queue's own tools: "
    "scancel for a Slurm job, or SIGTERM to a queue's controller processes; a rerun "
    "then claims what they left"
)


@dataclass(frozen=True)
class _Options:
    """Declare which worker results to retain."""

    reductions: tuple[Reduction, ...]
    fields: str
    field_planes: tuple[int, ...]
    stats: str | tuple[str, ...]


@dataclass(frozen=True)
class _Job:
    """Carry a global point and its existing configuration digest."""

    point: ScanPoint
    cached_hash: str = ""


def launch_statistics(
    backend: Backend,
    problem: PropagationProblem,
    bind_level: Callable[[], None] | None = None,
) -> Mapping[str, np.ndarray]:
    """Load a probed backend at its problem's entrance and return the launch statistics.

    A probe for resource admission: the backend's session loads the entrance, as a
    run's would, and reports the launch plane; the backend stays loaded and open for
    the caller to measure and close. The realisation is the one the problem was
    assembled with: the builders' own is in true sqrt(W), while ``initial.noise0``
    is already divided by the entrance weight.

    - ``bind_level``: the run's binding of a crystal run's mask-share warning level
      (``solprop.driver.run._crystal_binding``), made just before the session starts
      as the run makes it, and forgotten if the start fails; ``None`` for nothing to
      bind.
    - Returns: the launch plane's statistics.
    """
    try:
        if bind_level is not None:
            bind_level()
        session = start_session(
            backend, problem, backend.request, Start.entrance(problem), owns=False
        )
    except BaseException:
        if bind_level is not None:
            _forget_crystal_binding(backend)
        raise
    try:
        launch = session.advance().events[-1]
    finally:
        session.close()
    if isinstance(launch, Terminal) and launch.error is not None:
        # The launch plane's statistics failed: the probe fails with that error.
        raise launch.error
    # A fresh session's first batch ends at its launch plane, or at the failure above.
    assert isinstance(launch, ObservationReady)
    return dict(launch.stats)


def _plane_index(index: int, count: int) -> int:
    """Resolve a saved-plane index and reject out-of-range selections.

    - ``index``: global point index, or saved-plane index where specified.
    """
    resolved = index + count if index < 0 else index
    if not 0 <= resolved < count:
        raise DriverError(
            f"field/reduction plane {index} is outside {count} saved planes"
        )
    return resolved


def _checked(
    reduction: Reduction, value: np.ndarray, metadata: RunMetadata
) -> np.ndarray:
    """Validate a reduction against its declared array contract.

    - ``reduction``: reduction declaration including shape, dtype and units.
    """
    array = np.asarray(value)
    expected = reduction.shape(metadata)
    if array.shape != expected or array.dtype != reduction.dtype:
        raise OutputError(
            f"reduction {reduction.name!r} returned {array.shape}/{array.dtype}, "
            f"expected {expected}/{reduction.dtype}"
        )
    if array.dtype.kind in "fc" and not np.all(np.isfinite(array)):
        raise OutputError(f"reduction {reduction.name!r} returned non-finite values")
    return array.copy()


class _Capture(MemoryOutput):
    """Keep statistics, selected fields and plane-local reductions only.

    - ``simulation``: simulation whose translated shape determines storage.
    """

    def __init__(
        self, options: _Options, simulation: Simulation, scratch: Path
    ) -> None:
        """Initialize the declared scan component."""
        super().__init__(block=1)
        self.options = options
        self.count = len(np.asarray(simulation.settings.save_planes)) + 1
        problem = simulation.translate()
        self._field_shape = tuple(problem.shape)
        self.selected = (
            set(range(self.count))
            if options.fields == "all"
            else {_plane_index(i, self.count) for i in options.field_planes}
        )
        self.targets = {
            r.name: _plane_index(r.plane, self.count)
            for r in options.reductions
            if isinstance(r, _Builtin)
        }
        self.arrays: dict[str, list[np.ndarray]] = {}
        self.reduced: dict[str, np.ndarray] = {}
        self.steps = 0
        self.rejected = 0
        self.custom_path = scratch / "output.h5"
        self.spool = (
            HDF5Output(self.custom_path)
            if any(not isinstance(r, _Builtin) for r in options.reductions)
            else None
        )

    def retain(self, retention: FieldRetention, field_shape: tuple[int, ...]) -> None:
        """Adopt the run's field retention, and hand it to the spool of a reduction.

        - ``field_shape``: ``(n_modes, n_pol, n_omega)`` of the run's state.
        """
        super().retain(retention, field_shape)
        if self.spool is not None:
            self.spool.retain(retention, field_shape)

    def held_fields(self) -> tuple[int, str]:
        """Return the planes of field the capture holds at one time, at least, and why.

        For the crystal route's memory check, before a run that keeps the field of at
        least one plane left (one that keeps none is counted with none, without
        asking). The capture keeps a copy of each plane it selects, to the end of the
        point, and holds the plane in hand while it copies the last; a plane kept only
        for a reduction (the spool, which writes one plane at a time, or a built-in
        reduction's target) is held while it is in hand.
        """
        selected = len(self.selected)
        if selected:
            noun = "plane" if selected == 1 else "planes"
            return selected + 1, (
                f"the scan's capture keeps a copy of the {selected} {noun} it selects "
                "and holds the plane being written"
            )
        return 1, (
            "the scan's capture holds the plane being written, which its "
            "reductions read"
        )

    def open(self, metadata: RunMetadata, *, force: bool = False) -> None:
        """Initialize retained statistics and any temporary field spool."""
        super().open(metadata, force=force)
        if self.spool is not None:
            self.spool.open(metadata)

    def _keep(self, name: str, value: np.ndarray | float) -> None:
        """Copy retained data before the backend reuses its buffers."""
        self.arrays.setdefault(name, []).append(np.asarray(value).copy())

    def save(self, plane: SavedPlane) -> None:
        """Capture requested fields and statistics before the next step.

        - ``plane``: saved plane in the internal Fourier convention, or its index.
        """
        metadata = self.metadata
        if metadata is None:
            raise OutputError("scan capture must be opened before saving")
        index = self._n_saved
        self._keep("z", plane.z)
        if index in self.selected:
            # The run keeps the field of every selected plane (`_retained`).
            assert plane.field is not None
            self._keep(
                "fields/values",
                spectrum_to_optics(plane.field, kind=metadata.grid.kind),
            )
            self._keep("fields/planes", index)
            if plane.noise_phase is not None:
                self._keep("fields/noise_phase", plane.noise_phase)
        self.steps += plane.step_history.n_steps
        self.rejected += plane.step_history.n_rejected
        keep = self.options.stats
        for name, value in plane.stats.items():
            if keep == "all" or (not isinstance(keep, str) and name in keep):
                self._keep(f"stats/{name}", value)
        if keep != "none":
            self._keep("step_stats/z", plane.step_stats.z)
            self._keep("step_stats/step", plane.step_stats.step)
            self._keep("step_stats/counts", plane.step_stats.n_rows)
            for name, value in plane.step_stats.values.items():
                if keep == "all" or (not isinstance(keep, str) and name in keep):
                    self._keep(f"step_stats/{name}", value)
        chosen = [
            r
            for r in self.options.reductions
            if isinstance(r, _Builtin) and self.targets[r.name] == index
        ]
        if chosen:
            view = MemoryOutput(block=1)
            view.open(metadata)
            if plane.field is None:
                # A plane kept without its field serves the reductions of its
                # statistics; the run keeps the field of any other's target plane.
                view.retain(FieldRetention("none"), self.field_shape)
            view.save(plane)
            shape_metadata = dataclasses.replace(
                metadata,
                configuration=dict(metadata.configuration)
                | {"scan_field_shape": self.field_shape},
            )
            for reduction in chosen:
                self.reduced[reduction.name] = _checked(
                    reduction, reduction.evaluate(view, 0), shape_metadata
                )
            view.close()
        if self.spool is not None:
            self.spool.save(plane)
        self._n_saved += 1

    def _last_saved_z(self) -> float:
        """Return the position of the last plane the capture kept.

        The capture keeps its columns itself rather than in the store; a stopped run
        reads this back before it records its terminal checkpoint.

        - Returns: the position, m.
        """
        return float(self.arrays["z"][-1])

    def close(self) -> None:
        """Close the temporary spool and the capture lifecycle."""
        if self.spool is not None:
            self.spool.close()
        super().close()

    def results(self) -> dict[str, np.ndarray]:
        """Combine retained columns and evaluate complete-output reducers.

        - Returns: retained arrays keyed by their storage paths.
        """
        if self.spool is not None:
            with open_file(self.custom_path) as output:
                if output.metadata is None:
                    raise OutputError("custom reduction output has no metadata")
                for reduction in self.options.reductions:
                    if not isinstance(reduction, _Builtin):
                        self.reduced[reduction.name] = _checked(
                            reduction, reduction(output), output.metadata
                        )
        result = {
            name: (
                np.concatenate(parts, axis=0)
                if name.startswith("step_stats/") and name != "step_stats/counts"
                else np.stack(parts)
            )
            for name, parts in self.arrays.items()
        }
        result.update(
            {f"reduced/{name}": value for name, value in self.reduced.items()}
        )
        return result


class _Display(NullScanReporter):
    """The outer display a named progress choice means: one bar, log lines, or nothing.

    - ``choice``: the named choice; ``"auto"`` draws a bar when the process is
      interactive.
    """

    def __init__(self, choice: ProgressChoice) -> None:
        """Hold the choice, with no bar drawn."""
        self.choice = choice
        self.bar: BarReporter | None = None
        self.started = time.perf_counter()

    def scan_started(self, n_points: int) -> None:
        """Draw the bar, when one is chosen."""
        self.started = time.perf_counter()
        if self.choice == "bar" or (self.choice == "auto" and is_interactive()):
            self.bar = BarReporter(position=0, leave=True, echo=False)
            self.bar.started(0.0, float(max(1, n_points)), n_points)

    def point_finished(self, index: int, status: str, wall: float) -> None:
        """Log a point that did not fail, and advance the bar.

        - ``status``: its status; a failure is logged with its traceback when it is
          collected.
        - ``wall``: its build and run time, s.
        """
        if status != "failed" and self.choice != "none":
            logger.info("scan point %d: %s (%.3f s)", index, status, wall)
        if self.bar is not None and self.bar.bar is not None:
            self.bar.bar.update(1)

    def close(self) -> None:
        """Close the bar, if one was drawn."""
        if self.bar is not None:
            self.bar.finished(time.perf_counter() - self.started)
            self.bar = None


class _ScanEvents:
    """Deliver a scan's point boundaries, and its points' runs, to a scan reporter.

    Lives in the controlling process only. A point's start is reported when it is
    dispatched (``Local``, ``Pool``) or, for an executor that reports none, just before
    its result is collected.
    """

    def __init__(self, reporter: ScanReporter, scan: Scan) -> None:
        """Hold the reporter, with no point started."""
        self.reporter = reporter
        self.scan = scan
        self.started: set[int] = set()
        self.watchers: dict[int, ProgressReporter] = {}

    def begin(self, point: ScanPoint) -> ProgressReporter | None:
        """Report a point's start and return the reporter for its run, if any.

        - Returns: the reporter :meth:`solprop.log.ScanReporter.point_reporter`
          returned, or ``None``.
        """
        self.started.add(point.index)
        self.reporter.point_started(point.index, point)
        watcher = self.reporter.point_reporter(point.index)
        if watcher is not None:
            self.watchers[point.index] = watcher
        return watcher

    def relay(
        self,
        index: int,
        call: str,
        args: tuple[object, ...],
        stop: StopFlag | None,
    ) -> None:
        """Make a reporter call a pool worker sent for its point's run.

        - ``call``: ``"summary"``, ``"started"``, ``"plane"``, ``"finished"`` or
          ``"interrupted"``.
        """
        watcher = self.watchers.get(index)
        if watcher is None:
            return
        if call == "summary":
            watcher.summary(cast(str, args[0]))
        elif call == "started":
            z_start, z_end, n_planes = cast(tuple[float, float, int], args)
            watcher.started(z_start, z_end, n_planes)
        elif call == "plane":
            z, summary = cast(tuple[float, PlaneScalars], args)
            watcher.plane(z, summary)
        elif call == "finished":
            watcher.finished(cast(float, args[0]))
        else:  # "interrupted", the last of the five calls a worker sends
            z, stopped, text = cast(tuple[float, bool, str], args)
            error: BaseException = (
                StopRequested(stop)
                if stopped and stop is not None
                else ExecutorError(f"scan point {index} was interrupted: {text}")
            )
            watcher.interrupted(z, error)

    def finish(self, result: PointResult) -> None:
        """Report a collected point, starting it first if nothing has."""
        if result.index not in self.started:
            self.started.add(result.index)
            self.reporter.point_started(result.index, self.scan.point(result.index))
        self.started.discard(result.index)
        self.watchers.pop(result.index, None)
        self.reporter.point_finished(result.index, result.status, result.wall_time)


@dataclass
class _Work:
    """Build and run independent simulations inside the chosen executor.

    ``keeps_backend`` is true of the Local executor, whose points run in the controlling
    process. ``stop`` and ``events`` belong to that process and are not pickled: a
    pool worker receives the work without them, and runs each point under a stop flag
    and a reporter of its pipe's (``run_point``).
    """

    build: Callable[[ScanPoint], Simulation]
    options: _Options
    scan_name: str
    watched: bool = False
    stop: StopFlag | None = None
    events: _ScanEvents | None = None
    keeps_backend: bool = False
    _kept: SimulationRunner | None = field(default=None, init=False, repr=False)

    def __getstate__(self) -> dict[str, object]:
        """Drop the controller's flag and reporter, which stay in its process."""
        state: dict[str, object] = dict(self.__dict__)
        return state | {"stop": None, "events": None, "_kept": None}

    def close(self) -> None:
        """Close the backend a point left, if one is kept."""
        if self._kept is not None:
            self._kept.close()
            self._kept = None

    def _run_point(
        self,
        simulation: Simulation,
        capture: _Capture,
        *,
        progress: ProgressReporter | ProgressChoice | None,
        stop: StopFlag | None,
    ) -> None:
        """Run a point, on the backend the last point left where it can be kept.

        A device backend takes long to build beside a point's march (solprop #298), so
        a scan in this process keeps it while each point is the last but for its input,
        which a builder arranges with :meth:`Simulation.with_input`. A point that isn't
        closes it first, so that two are never held, and one that raises takes it down.
        A TDSE or crystal run, which offers no runner, runs on its own backend.
        """
        if (
            not self.keeps_backend
            or simulation.crystal is not None
            or tdse_of(simulation.translate().route) is not None
            or not _device_build(simulation.settings.backend)
        ):
            self.close()
            simulation.run(capture, progress=progress, stop=stop)
            return
        if self._kept is not None and not self._kept._takes(simulation):
            self.close()
        if self._kept is None:
            self._kept = simulation.runner()
        try:
            self._kept._run_point(simulation, capture, progress=progress, stop=stop)
        except BaseException:
            self.close()
            raise

    def dispatched(self, job: _Job) -> None:
        """Report that a pool sent a point to a worker."""
        if self.events is not None:
            self.events.begin(job.point)

    def relay(self, job: _Job, call: str, args: tuple[object, ...]) -> None:
        """Make a reporter call a pool worker sent for its point's run."""
        if self.events is not None:
            self.events.relay(job.point.index, call, args, self.stop)

    def stopped(self, job: _Job, wall_time: float = 0.0) -> PointResult:
        """Return the result of a point the stop flag stopped, which is not committed.

        - ``wall_time``: what it ran for before it stopped, s.
        """
        return PointResult(
            job.point.index, "stopped", error=STOPPED, wall_time=wall_time
        )

    def simulation(self, job: _Job) -> Simulation:
        """Construct a simulation and give its noise the point's seed.

        Noise the builder left unseeded is drawn again from ``point.seed``, or from
        :func:`~solprop.driver._scan_model.name_seed` on a scan without seeds, so
        that the point is reproducible and a rerun matches the record of its first
        run; noise the builder seeded must have used ``point.seed``. The draw goes on
        a copy: a builder may return one object for every point.
        """
        simulation = self.build(job.point)
        if not isinstance(simulation, Simulation):
            raise DriverError("scan builder must return a Simulation")
        point = job.point
        if simulation.settings.tdse_law is not None and not self.keeps_backend:
            raise DriverError(
                "an in-process law runs in a scan on the Local executor only: a point "
                "built elsewhere would run whatever version of the law that process "
                "imports, which nothing records. Declare the atom with "
                "ExternalAtom(form='factory'), which every executor runs"
            )
        if simulation.settings.fields != "all" or simulation.settings.field_planes:
            raise DriverError(
                "a scan keeps the fields run_scan's fields= and field_planes= ask for, "
                "and its point builders keep their settings' default fields='all': "
                "drop fields and field_planes from the builder's SimulationSettings"
            )
        if simulation.settings.step_planes:
            raise DriverError(
                "a scan saves the same planes at every point; step_planes saves each "
                "point's own steps, so it is not scanned: pass step_planes=0"
            )
        simulation = simulation._reseeded(
            name_seed(self.scan_name, point.index) if point.seed is None else point.seed
        )
        requested = self.options.stats
        available = simulation.run_request().observation.stats.names
        if not isinstance(requested, str) and set(requested) - set(available):
            raise DriverError(
                "requested scan statistics are not collected by the simulation"
            )
        for reduction in self.options.reductions:
            if (
                isinstance(reduction, _Builtin)
                and reduction.operation in ("beam_radius", "on_axis_intensity")
                and reduction.operation not in available
            ):
                raise DriverError(
                    f"reduction {reduction.name} requires its simulation statistic"
                )
        noise = simulation.noise
        if noise is not None and (
            noise.seed is None or (point.seed is not None and noise.seed != point.seed)
        ):
            msg = (
                f"scan noise must have a recorded seed matching point.seed: point "
                f"{point.index} drew its noise from seed {noise.seed} and the point's "
                f"is {point.seed}; pass seed=point.seed to the constructor, or leave "
                "the seed unset so the scan supplies it"
            )
            raise DriverError(msg)
        return simulation

    def probe(self, job: _Job) -> Mapping[str, int]:
        """Measure backend allocations without propagating a point.

        - Returns: peak RSS, baseline RSS and named backend allocation bytes.
        """
        baseline = peak_rss()
        simulation = self.simulation(job)
        problem = simulation.translate()
        backend = select(
            simulation.settings.backend,
            problem,
            simulation.run_request(),
            grid=simulation.grid,
            modes=simulation.modes,
            profiles=simulation.profiles,
            options=simulation.settings.execution_options(),
        )
        try:
            # The crystal route's statistics read the run's warning level, bound as the
            # run binds it; another route's probe is unchanged.
            bind_level = (
                None
                if simulation.crystal is None
                else _crystal_binding(
                    problem,
                    backend,
                    backend.request.observation.stats,
                    simulation.metadata(),
                    **crystal_route.run_options(simulation.crystal),
                )
            )
            statistics = launch_statistics(backend, problem, bind_level)
            return {
                "baseline_rss": baseline,
                "rss": peak_rss(),
                "ledger": sum(backend.memory_ledger().values()),
                "output_bytes": self._output_bytes(simulation, statistics),
            }
        finally:
            backend.close()

    def failure(self, job: _Job, error: str) -> PointResult:
        """Record an abnormal worker exit without losing other completed points."""
        # A crash is a crash whatever the point's stored state: only `__call__`
        # can see a genuine configuration disagreement, and only it reports one.
        # Calling a dead worker a conflict aborted the whole scan through
        # `ScanWriter.commit` and presented the traceback as different physics.
        return PointResult(job.point.index, "failed", error=error)

    def _output_bytes(
        self, simulation: Simulation, statistics: Mapping[str, np.ndarray]
    ) -> int:
        """Estimate retained plane data and reductions for resource admission.

        - ``statistics``: one plane of statistics with resolved species and mode axes.
        - Returns: retained array bytes; adaptive periodic rows use the memory headroom.
        """
        count = len(np.asarray(simulation.settings.save_planes)) + 1
        selected = (
            count
            if self.options.fields == "all"
            else len(
                {_plane_index(index, count) for index in self.options.field_planes}
            )
        )
        field_bytes = math.prod(simulation.translate().shape) * 16 * selected
        if simulation.noise is not None:
            field_bytes *= 2
        keep = self.options.stats
        stat_bytes = count * sum(
            value.nbytes
            for name, value in statistics.items()
            if keep == "all" or (not isinstance(keep, str) and name in keep)
        )
        request = simulation.run_request()
        spec = request.observation.stats
        schedule = request.stepper.schedule
        periodic_bytes = 0
        if keep != "none" and schedule is not None and spec.periodic:
            rows = schedule.n_steps // spec.period
            periodic_bytes = (
                rows
                * (
                    16
                    + sum(
                        value.nbytes
                        for name, value in statistics.items()
                        if name in spec.periodic
                        and (
                            keep == "all"
                            or (not isinstance(keep, str) and name in keep)
                        )
                    )
                )
                + count * 8
            )
        metadata = dataclasses.replace(
            simulation.metadata(),
            configuration=dict(simulation.metadata().configuration)
            | {"scan_field_shape": simulation.translate().shape},
        )
        reduced_bytes = sum(
            math.prod(reduction.shape(metadata)) * reduction.dtype.itemsize
            for reduction in self.options.reductions
        )
        return field_bytes + stat_bytes + periodic_bytes + reduced_bytes + count * 8

    def __call__(self, job: _Job) -> PointResult:
        """Run a point in this process, under the caller's flag and reporter."""
        reporter = None if self.events is None else self.events.begin(job.point)
        return self.run_point(job, self.stop, reporter)

    def run_point(
        self, job: _Job, stop: StopFlag | None, reporter: ProgressReporter | None
    ) -> PointResult:
        """Execute the declared worker calculation.

        - ``stop``: the flag the point's run polls; when it stops the run, the point is
          ``"stopped"``, not done.
        - ``reporter``: where the point's run reports; ``None`` runs it silently.
        """
        started = time.perf_counter()
        metadata_json = digest = ""
        metadata_arrays: Mapping[str, np.ndarray] = {}
        capture: _Capture | None = None
        if stop is not None and stop.is_set():
            return self.stopped(job)
        try:
            simulation = self.simulation(job)
            metadata = simulation.metadata()
            digest = metadata.configuration_hash()
            metadata_json = metadata.to_json()
            metadata_arrays = metadata.record_arrays()
            if job.cached_hash:
                if job.cached_hash != digest:
                    return PointResult(
                        job.point.index,
                        "conflict",
                        digest,
                        metadata_json,
                        error=f"point {job.point.index} has a different configuration",
                        metadata_arrays=metadata_arrays,
                    )
                return PointResult(
                    job.point.index, "skipped", configuration_hash=digest
                )
            # The run closes the spool and results() closes its reader before this
            # exits; ignoring cleanup errors keeps a file Windows still holds open
            # from turning a finished point into a failed one.
            with TemporaryDirectory(
                prefix="solprop-scan-", ignore_cleanup_errors=True
            ) as scratch:
                capture = _Capture(self.options, simulation, Path(scratch))
                self._run_point(
                    _retained(simulation, capture),
                    capture,
                    progress="none" if reporter is None else reporter,
                    stop=stop,
                )
                outcome = capture.outcome
                # The run returns normally only when complete or stopped by `stop`.
                if outcome is not None and outcome.status != "complete":
                    return self.stopped(job, time.perf_counter() - started)
                arrays = capture.results()
                if capture.metadata is not None:
                    metadata_json = capture.metadata.to_json()
                    metadata_arrays = capture.metadata.record_arrays()
                return PointResult(
                    job.point.index,
                    "done",
                    digest,
                    metadata_json,
                    arrays,
                    {
                        r.name: _provenance(r, metadata=metadata)
                        for r in self.options.reductions
                    },
                    wall_time=time.perf_counter() - started,
                    n_steps=capture.steps,
                    n_rejected=capture.rejected,
                    boundary_monitor=_closing_monitor(capture),
                    metadata_arrays=metadata_arrays,
                )
        except Exception:
            if capture is not None and capture.metadata is not None:
                metadata_json = capture.metadata.to_json()
                metadata_arrays = capture.metadata.record_arrays()
            return PointResult(
                job.point.index,
                "failed",
                digest,
                metadata_json,
                error=traceback.format_exc(),
                wall_time=time.perf_counter() - started,
                boundary_monitor=_closing_monitor(capture),
                metadata_arrays=metadata_arrays,
            )


def _closing_monitor(capture: _Capture | None) -> Mapping[str, object] | None:
    """Return a point's closing boundary-monitor record from its capture.

    - Returns: the record, or ``None`` when the point was not watched or never ran.
    """
    outcome = None if capture is None else capture.outcome
    record = None if outcome is None else outcome.execution.get("boundary_monitor")
    return cast("Mapping[str, object]", record) if isinstance(record, Mapping) else None


def _field_retention(capture: _Capture) -> FieldRetention:
    """Return which planes of a point keep the field, for what the scan reads of them.

    The fields the scan retains, those its built-in reductions read at their target
    planes, and, while a custom reduction that reads fields spools the run, every
    field (SEP 22, Q3).
    """
    options = capture.options
    spooled = any(
        not isinstance(reduction, _Builtin) and getattr(reduction, "reads_fields", True)
        for reduction in options.reductions
    )
    if options.fields == "all" or spooled:
        return FieldRetention("all")
    needed = set(capture.selected) | {
        capture.targets[reduction.name]
        for reduction in options.reductions
        if isinstance(reduction, _Builtin) and reduction.reads_fields
    }
    return (
        FieldRetention("planes", tuple(sorted(needed)))
        if needed
        else FieldRetention("none")
    )


def _retained(simulation: Simulation, capture: _Capture) -> Simulation:
    """Return the point's simulation keeping only the fields the scan reads.

    The builder's own simulation is left as it is: a builder may return one object for
    every point.
    """
    retention = _field_retention(capture)
    if retention.fields == "all":
        return simulation
    retained = copy.copy(simulation)
    retained.settings = dataclasses.replace(
        simulation.settings,
        fields=retention.fields,
        field_planes=retention.field_planes,
    )
    return retained


def _jobs(
    scan: Scan,
    writer: ScanWriter,
    retry: bool,
    stop: StopFlag | None,
    claims: dict[int, tuple[str, float]],
) -> Iterator[_Job]:
    """Claim eligible points lazily as dispatch capacity becomes available.

    A ``running`` point is claimed whatever its age: the writer holds the file's lock
    for its whole session, so that mark was left by a controller that has gone.

    - ``claims``: filled with each claimed point's state and update time before the
      claim, so that a point not committed is given back as it was (`_release`).
    """
    for point in scan.points():
        if stop is not None and stop.is_set():
            return
        state, digest, updated = writer.state(point.index)
        if state == "failed" and not retry:
            continue
        if state != "done":
            claims[point.index] = state, updated
            writer.mark_running(point.index, time.time())
        yield _Job(point, digest if state == "done" else "")


def _release(writer: ScanWriter, index: int, claim: tuple[str, float]) -> None:
    """Give a point not committed back as it was before this scan claimed it.

    A stopped point, or one still claimed when the scan raises, is not committed, so
    the file shows it as it was and a rerun computes it again.

    - ``claim``: its state and update time before the claim.
    """
    state, updated = claim
    _dataset(writer.file, "points/status")[index] = state
    _dataset(writer.file, "points/updated")[index] = updated
    writer.file.flush()


def _release_uncommitted(
    writer: ScanWriter | None, claims: Mapping[int, tuple[str, float]]
) -> None:
    """Give back every point still claimed when the scan ends, whatever ended it.

    - ``writer``: local controller writer, or None for a durable queue, whose claims
      are leases.
    """
    if writer is not None:
        for index, claim in claims.items():
            _release(writer, index, claim)


def _end_execution(
    executor: Executor,
    build: Callable[[ScanPoint], Simulation],
    writer: ScanWriter | None,
    output: Path | str,
    claims: Mapping[int, tuple[str, float]],
    *,
    failing: bool,
) -> None:
    """Give back the uncommitted claims, then record provenance and close the writer.

    The writer, and the lock it holds, are closed whatever the release did. A scan
    already failing, most likely on the same file, reports its own error rather than
    the release's, which follows from it and is logged.
    """
    try:
        _release_uncommitted(writer, claims)
    except Exception:
        if not failing:
            raise
        logger.exception("the failing scan could not give back its claimed points")
    finally:
        _finish_execution(executor, build, writer, output)


def execute_scan(
    scan: Scan,
    build: Callable[[ScanPoint], Simulation],
    *,
    output: Path | str,
    executor: Executor | None,
    reductions: Sequence[Reduction],
    fields: str,
    field_planes: Sequence[int],
    stats: str | Sequence[str],
    retry_failed: bool,
    progress: ProgressChoice | ScanReporter,
    stop: StopFlag | None = None,
    recipe: RecipeRecord | None = None,
) -> ScanOutput:
    """Validate, dispatch and commit a scan through one writer.

    - ``executor``: execution policy; None selects the CLI policy or Local.
    """
    _validate_options(fields, field_planes, stats, reductions)
    if progress not in _PROGRESS_CHOICES and not isinstance(
        progress, ScanReporter
    ):  # pragma: no cover - refused by the annotation where it is checked
        raise DriverError(
            "progress must be 'auto', 'bar', 'log', 'none' or a ScanReporter, got "
            f"{progress!r}"
        )
    if executor is None:
        executor = current_executor() or Local()
    if stop is not None and isinstance(executor, (Queue, Slurm)):
        raise DriverError(_DURABLE_STOP.format(name=type(executor).__name__))
    options = _Options(
        tuple(reductions),
        fields,
        tuple(field_planes),
        stats if isinstance(stats, str) else tuple(stats),
    )
    display: _Display | None = None
    if isinstance(progress, str):
        display = _Display(progress)
        reporter: ScanReporter = display
    else:
        reporter = progress
    events = _ScanEvents(reporter, scan)
    work = _Work(
        build,
        options,
        scan.name,
        watched=display is None,
        stop=stop,
        events=events,
        keeps_backend=isinstance(executor, Local),
    )
    validate = getattr(executor, "validate", None)
    if callable(validate):
        validate(work)
    settings = {
        "fields": fields,
        "field_planes": list(field_planes),
        "stats": stats,
        "reductions": {r.name: _provenance(r) for r in reductions},
    }
    writer = None
    claims: dict[int, tuple[str, float]] = {}
    if isinstance(executor, (Queue, Slurm)):
        executor.prepare(
            ScanRequest(scan, settings, output, work, retry_failed, recipe)
        )
        jobs = (_Job(point) for point in scan.points())
    else:
        writer = ScanWriter(output, scan, settings)
        writer.record_recipe(recipe)
        jobs = _jobs(scan, writer, retry_failed, stop, claims)
    counts = dict.fromkeys(("finished", "stopped"), 0)
    completed = False
    try:
        events.reporter.scan_started(len(scan))
        for result in executor.run(jobs, work):
            _collect(result, writer, claims.get(result.index))
            # Only once committed: a point whose commit raised is given back below.
            claims.pop(result.index, None)
            counts["stopped" if result.status == "stopped" else "finished"] += 1
            events.finish(result)
        if stop is not None and stop.is_set():
            logger.info(
                "scan %r stopped by the caller's stop flag: %d points collected, %d "
                "stopped and not committed; a rerun computes the stopped and the "
                "undispatched points",
                scan.name,
                counts["finished"],
                counts["stopped"],
            )
        events.reporter.scan_finished()
        completed = True
    finally:
        work.close()
        if display is not None:
            display.close()
        _end_execution(executor, build, writer, output, claims, failing=not completed)
    return ScanOutput(output)


def _collect(
    result: PointResult, writer: ScanWriter | None, claim: tuple[str, float] | None
) -> None:
    """Commit a collected point, or give a stopped one back, and log a failure.

    - ``writer``: local controller writer, or None for a durable queue.
    - ``claim``: the point's state and update time before this scan claimed it.
    """
    if result.status == "stopped":
        if writer is not None and claim is not None:
            _release(writer, result.index, claim)
        return
    # Re-deriving a committed point can fail without that point being any
    # less complete: an edited builder, a moved data file, a worker killed
    # while it only rehashed. `ScanWriter.commit` refuses such a demotion
    # outright, so the failure is reported and the remaining points run.
    stale = (
        result.status == "failed"
        and writer is not None
        and writer.state(result.index)[0] == "done"
    )
    if writer is not None and not stale:
        writer.commit(result)
    if result.status == "failed":
        logger.error(
            "scan point %d failed%s:\n%s",
            result.index,
            " while revisiting a completed point, which is kept as it is"
            if stale
            else "",
            result.error,
        )


def _finish_execution(
    executor: Executor,
    build: Callable[[ScanPoint], Simulation],
    writer: ScanWriter | None,
    output: Path | str,
) -> None:
    """Record controller provenance and consolidate the durable output.

    - ``writer``: local controller writer, or None for a durable queue.
    """
    policy = (
        dataclasses.asdict(executor)
        if dataclasses.is_dataclass(executor) and not isinstance(executor, type)
        else {}
    )
    try:
        source = inspect.getsourcefile(
            build if inspect.isfunction(build) else type(build)
        )
    except TypeError:
        source = None
    if source is not None and Path(source).is_file():
        policy["script_hash"] = hashlib.sha256(Path(source).read_bytes()).hexdigest()
        policy["script"] = source
    if writer is not None:
        try:
            writer.record_execution(type(executor).__qualname__, policy)
        finally:
            writer.close()
    elif isinstance(executor, Queue) and executor.path is not None:
        collect(executor.path, output)
    elif isinstance(executor, Slurm) and executor.queue_path is not None:
        collect(executor.queue_path, output)


def _validate_options(
    fields: str,
    field_planes: Sequence[int],
    stats: str | Sequence[str],
    reductions: Sequence[Reduction],
) -> None:
    """Reject ambiguous retention controls before opening the output."""
    refusal = field_retention_refusal(fields, field_planes)
    if refusal is not None:
        raise DriverError(refusal)
    if isinstance(stats, str) and stats not in ("all", "none"):
        raise DriverError("stats must be all, none or a sequence of names")
    names = [r.name for r in reductions]
    if len(set(names)) != len(names) or any(not n or "/" in n for n in names):
        raise DriverError("reduction names must be unique nonempty dataset names")
