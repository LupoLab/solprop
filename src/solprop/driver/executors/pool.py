# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Run bounded spawned workers with explicit threads and memory admission control.

:class:`Pool` is the executor: it spawns worker interpreters (persistent, or one per
point with ``fresh``), each with its thread environment, CPU affinity and BLAS limit set
before NumPy or a backend loads, probes the first point's memory, and starts as many
workers as :class:`MemoryBudget`, the CPU and memory admission calculation, allows.
Each worker serves commands over its own pipe (``_serve``): ``("run", point)``,
``("probe", point)``, the ``STOP`` message while a point runs, and ``None`` to exit; a
watched point's reporter calls come back as ``PROGRESS`` messages, each plane's summary
as :class:`PlaneScalars`, a small picklable copy. :class:`ControlledWork` is what a
scan's work offers to be stopped and watched through that pipe; :func:`peak_rss` is the
resident-memory probe and :func:`memory_limit` the machine's memory limit. The
admission rule is in ``docs/dev/scans.md``.
"""

import multiprocessing as mp
import os
import pickle
import sys
import traceback
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import suppress
from dataclasses import dataclass, field
from itertools import chain
from multiprocessing.connection import Connection, wait
from multiprocessing.process import BaseProcess
from typing import Protocol, cast, runtime_checkable

from solprop import _host
from solprop._process import (
    LOAD_TIME_BLAS_VARIABLES,
    THREAD_VARIABLES,
    allowed_cpus,
    cgroup_memory,
    sizes_blas_after_load,
    spawn_environment,
    thread_budget,
)
from solprop.exceptions import (
    DriverError,
    ExecutorError,
    RunTerminated,
    StopRequested,
)
from solprop.log import PlaneSummary, ProgressReporter, StopFlag

__all__ = [
    "ControlledWork",
    "MemoryBudget",
    "PlaneScalars",
    "Pool",
    "memory_limit",
    "peak_rss",
]

# A worker's pipe end: Connection on POSIX, but PipeConnection on Windows, which is a
# sibling class rather than a subclass, so the annotations name both there.
if sys.platform == "win32":
    from multiprocessing.connection import PipeConnection

    type _Pipe = Connection | PipeConnection  # pyright: ignore[reportRedeclaration]
else:
    type _Pipe = Connection

# The worker pipe's messages. Controller to worker: ``("run", point)`` or
# ``("probe", point)``, the ``STOP`` string while a point runs, and ``None`` to exit.
# Worker to controller: ``(ok, value)`` once per command, ``(INTERRUPTED, text)`` in its
# place when Ctrl-C, SIGTERM or a stop flag ended the command, and while a watched point
# runs ``(PROGRESS, call, args)``, one of that run's reporter calls (`_WorkerReporter`).
STOP = "stop"
PROGRESS = "progress"
INTERRUPTED = "interrupted"


class _WorkerError(ExecutorError):
    """Report an abnormal child exit separately from an invalid resource budget."""


class _WorkerInterruptedError(_WorkerError):
    """Report a worker whose command was interrupted, which is a stop, not a crash."""


@runtime_checkable
class ControlledWork(Protocol):
    """Point work a pool can stop and watch (SEP 41, S4 and S17).

    Optional, beside the ``probe`` and ``failure`` hooks: a pool runs any callable, and
    only work with these members is stopped through its worker's pipe and has its
    run's progress sent back. The scan's own work implements it.
    """

    @property
    def stop(self) -> StopFlag | None:  # numpydoc ignore=RT01
        """The caller's stop flag, read in the controlling process, or ``None``."""
        ...

    @property
    def watched(self) -> bool:  # numpydoc ignore=RT01
        """Whether a worker sends its point's progress to the controller."""
        ...

    def run_point(
        self, point: object, stop: StopFlag, reporter: ProgressReporter | None
    ) -> object:
        """Run one point in a worker under a stop flag and reporter of the worker's.

        Parameters
        ----------
        point : object
            The point description.
        stop : StopFlag
            Set when the controller asks the worker to stop.
        reporter : ProgressReporter or None
            Sends the run's calls to the controller; ``None`` when not watched.

        Returns
        -------
        object
            The point's result.
        """
        ...

    def dispatched(self, point: object) -> None:
        """Record in the controller that a point was sent to a worker.

        Parameters
        ----------
        point : object
            The point description.
        """
        ...

    def relay(self, point: object, call: str, args: tuple[object, ...]) -> None:
        """Make, in the controller, a reporter call a worker sent for a point.

        Parameters
        ----------
        point : object
            The point description the worker is running.
        call : str
            The reporter method: summary, started, plane, finished or interrupted.
        args : tuple
            Its arguments, as `_WorkerReporter` sends them.
        """
        ...


@dataclass(frozen=True)
class PlaneScalars:
    """The four scalars of a plane's summary, as a worker sends them to its controller.

    Satisfies :class:`solprop.log.PlaneSummary`; a frozen copy rather than the backend's
    own summary so that what crosses the pipe is small and always pickles.

    Attributes
    ----------
    n_steps : int
        Steps taken to reach the plane, accepted and rejected together.
    n_rejected : int
        Rejected steps among them.
    max_norm : float
        Largest scaled error norm over the accepted steps.
    wall_time : float
        Seconds the plane took, s.

    Examples
    --------
    >>> from solprop.log import PlaneSummary
    >>> isinstance(PlaneScalars(8, 0, 0.4, 0.1), PlaneSummary)
    True
    """

    n_steps: int
    n_rejected: int
    max_norm: float
    wall_time: float

    @classmethod
    def of(cls, summary: PlaneSummary) -> "PlaneScalars":
        """Copy the scalars a reporter reads from a plane's summary.

        Parameters
        ----------
        summary : solprop.log.PlaneSummary
            The summary the run handed its reporter.

        Returns
        -------
        PlaneScalars
            Its picklable copy.
        """
        return cls(
            int(summary.n_steps),
            int(summary.n_rejected),
            float(summary.max_norm),
            float(summary.wall_time),
        )


def _is_stop(message: object) -> bool:
    """Return whether a message from the controller asks the worker to stop."""
    return isinstance(message, str) and message == STOP


class _Channel:
    """The worker's end of its pipe: commands in, a stop flag, progress out.

    :meth:`is_set` is the stop flag the worker's run polls, as any run polls its flag.
    It reads what has arrived without waiting, remembers a stop, and keeps any other
    message for :meth:`command`, so polling never consumes a command.
    """

    def __init__(self, connection: _Pipe) -> None:
        """Hold the pipe, with no stop and nothing held back."""
        self.connection = connection
        self._held: deque[object] = deque()
        self._stopped = False

    def is_set(self) -> bool:
        """Return whether the controller has asked the worker to stop."""
        while not self._stopped and self.connection.poll():
            message = self.connection.recv()
            if _is_stop(message):
                self._stopped = True
            else:
                self._held.append(message)
        return self._stopped

    def command(self) -> object:
        """Return the next command, waiting for it; a stop message is remembered.

        - Returns: ``("run" or "probe", point)``, or ``None`` to exit.
        """
        while not self._held:
            message = self.connection.recv()
            if _is_stop(message):
                self._stopped = True
            else:
                return message
        return self._held.popleft()

    def send(self, call: str, args: tuple[object, ...]) -> None:
        """Send one reporter call to the controller."""
        self.connection.send((PROGRESS, call, args))


class _WorkerReporter:
    """Send a worker's run's reporter calls to the controller, never a field.

    ``step``, on the hot path, is not sent. A plane carries its position and the
    :class:`PlaneScalars` of its summary. An interruption carries its position,
    whether the worker's stop flag caused it, and its text: the exception itself may
    not pickle, and the stop flag that stopped it is the worker's, not the caller's.
    """

    def __init__(self, channel: _Channel) -> None:
        """Hold the pipe."""
        self.channel = channel

    def summary(self, text: str) -> None:
        """Send the run's summary block."""
        self.channel.send("summary", (text,))

    def started(self, z_start: float, z_end: float, n_planes: int) -> None:
        """Send the run's start."""
        self.channel.send("started", (float(z_start), float(z_end), int(n_planes)))

    def step(self, z: float, dz: float, accepted: bool) -> None:
        """Send nothing: a step is on the hot path."""

    def plane(self, z: float, summary: PlaneSummary) -> None:
        """Send a plane's position and summary."""
        self.channel.send("plane", (float(z), PlaneScalars.of(summary)))

    def finished(self, total: float) -> None:
        """Send the run's end."""
        self.channel.send("finished", (float(total),))

    def interrupted(self, z: float, error: BaseException) -> None:
        """Send that the run stopped before its end."""
        self.channel.send(
            "interrupted",
            (
                float(z),
                isinstance(error, StopRequested),
                f"{type(error).__name__}: {error}",
            ),
        )


def peak_rss() -> int:
    """Return this process's peak resident memory in bytes.

    Returns
    -------
    int
        Peak RSS, converting Linux KiB and retaining Darwin bytes; on Windows the
        peak working set.

    Raises
    ------
    ExecutorError
        When the operating system refuses the process memory query.
    """
    value = _host.peak_rss()
    if value is None:
        raise ExecutorError("the operating system refused the process memory query")
    return value


def memory_limit() -> int:
    """Return the machine's memory limit: the least of the memory allocations.

    The least of the physical memory, the control group's limit (POSIX) and the SLURM
    allocation (``SLURM_MEM_PER_NODE``, or ``SLURM_MEM_PER_CPU`` times the CPUs this
    process may use).

    Returns
    -------
    int
        The smallest memory limit, bytes.

    Raises
    ------
    ExecutorError
        When the operating system refuses the physical memory query, or the control
        group's limit cannot be read.
    DriverError
        With ``SLURM_MEM_PER_CPU`` set, when an environment variable it reads to
        count the CPUs is malformed: ``SOLPROP_SCAN_CPU_OFFSET``,
        ``SOLPROP_SCAN_CPU_COUNT``, ``SOLPROP_THREADS`` or ``SOLPROP_OVERSUBSCRIBE``.
    """
    physical = _host.physical_memory()
    if physical is None:
        raise ExecutorError("the operating system refused the physical memory query")
    limits = [physical]
    if sys.platform != "win32":
        try:
            group = cgroup_memory()
        except (OSError, ValueError) as error:
            raise ExecutorError(
                f"cannot read the control-group memory limit: {error}"
            ) from error
        if group is not None:
            limits.append(group)
    slurm = os.environ.get("SLURM_MEM_PER_NODE")
    if slurm and slurm.isdecimal():
        limits.append(int(slurm) * 1024**2)
    per_cpu = os.environ.get("SLURM_MEM_PER_CPU")
    if per_cpu and per_cpu.isdecimal():
        limits.append(int(per_cpu) * len(_cpus()) * 1024**2)
    return min(limits)


def _cpus() -> tuple[int, ...]:
    """Restrict CPU choices to affinity, scheduler and cgroup allocations."""
    try:
        budget = thread_budget()
    except ValueError as error:
        raise DriverError(str(error)) from error
    available = allowed_cpus()
    allocated = os.environ.get("SLURM_CPUS_PER_TASK")
    if allocated and allocated.isdecimal():
        available = available[: int(allocated)]
    offset = _integer("SOLPROP_SCAN_CPU_OFFSET", 0)
    count = _integer("SOLPROP_SCAN_CPU_COUNT", len(available))
    if offset < 0 or count < 1:
        raise DriverError(
            "scan instance CPU offsets/counts must be non-negative/positive"
        )
    # The instance's own CPUs first, then the controller's budget (ADR-052) over them:
    # cut first, a budget smaller than the allocation would empty a later instance.
    return available[offset : offset + count][: budget.threads]


def _integer(variable: str, default: int) -> int:
    """Read an integer environment variable, refusing a malformed one by name."""
    value = os.environ.get(variable)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError:
        raise DriverError(f"{variable}={value!r} is not an integer") from None


@dataclass(frozen=True)
class MemoryBudget:
    """Record the admission calculation without treating it as a hard RSS limit.

    Attributes
    ----------
    limit : int
        Effective memory allocation, bytes, positive.
    controller : int
        Controller resident memory and output allowance, bytes, non-negative.
    per_worker : int
        Worker estimate, bytes, positive; backend RSS is counted once.
    cores : int
        CPUs available to this controller, positive.
    threads : int
        Threads per worker, positive.
    """

    limit: int
    controller: int
    per_worker: int
    cores: int
    threads: int

    def workers(self, requested: int | None = None) -> int:
        """Choose a count within both CPU and memory allocations.

        Parameters
        ----------
        requested : int or None, optional
            Optional upper bound on workers, positive.

        Returns
        -------
        int
            Admitted workers after reserving 20 percent of memory.

        Raises
        ------
        DriverError
            If inputs are invalid or one worker cannot fit.
        """
        if (
            min(self.limit, self.per_worker, self.cores, self.threads) < 1
            or self.controller < 0
        ):
            raise DriverError("memory budget requires positive limits and worker sizes")
        if requested is not None and requested < 1:
            raise DriverError("workers must be positive")
        memory_count = (self.limit * 4 // 5 - self.controller) // self.per_worker
        count = min(self.cores // self.threads, memory_count)
        if requested is not None:
            count = min(count, requested)
        if count < 1:
            raise DriverError("the CPU/memory allocation cannot fit one scan worker")
        return count


def _limit_blas(threads: int) -> None:
    """Hold this worker's NumPy and SciPy BLAS libraries to its thread allowance."""
    # Delayed: only this platform's workers load these before their first command.
    import scipy.linalg  # noqa: F401, PLC0415 - loads SciPy's own BLAS, to be limited
    import threadpoolctl  # noqa: PLC0415

    threadpoolctl.threadpool_limits(threads, user_api="blas")


def _serve(
    connection: _Pipe,
    work: Callable,
    cpus: tuple[int, ...],
    blas_threads: int | None = None,
) -> None:
    """Process bounded commands inside one spawned interpreter.

    - ``cpus``: allocated logical CPU identifiers; empty leaves affinity unchanged.
    - ``blas_threads``: threads to hold BLAS to after loading it, where the environment
      can't.
    """
    channel = _Channel(connection)
    try:
        if cpus and hasattr(os, "sched_setaffinity"):
            os.sched_setaffinity(0, cpus)
        if blas_threads is not None:
            _limit_blas(blas_threads)
        while True:
            message = channel.command()
            if message is None:
                break
            operation, point = cast(tuple[str, object], message)
            if operation == "probe":
                probe = getattr(work, "probe", None)
                value = (
                    probe(point)
                    if callable(probe)
                    else {"baseline_rss": peak_rss(), "rss": peak_rss(), "ledger": 0}
                )
            elif isinstance(work, ControlledWork):
                reporter = _WorkerReporter(channel) if work.watched else None
                value = work.run_point(point, channel, reporter)
            else:
                value = work(point)
            connection.send((True, value))
    except (KeyboardInterrupt, RunTerminated, StopRequested) as error:
        # Ctrl-C reaches every worker of a terminal's scan; the run has written its
        # state, and the point is stopped rather than failed.
        connection.send((INTERRUPTED, f"{type(error).__name__}: {error}"))
    except BaseException:
        connection.send((False, traceback.format_exc()))
    finally:
        connection.close()


def _spawn(
    work: Callable, threads: int, cpus: tuple[int, ...]
) -> tuple[BaseProcess, _Pipe]:
    """Set the child environment before interpreter startup.

    - ``cpus``: allocated logical CPU identifiers; empty leaves affinity unchanged.
    """
    context = mp.get_context("spawn")
    parent, child = context.Pipe()
    after_load = sizes_blas_after_load()
    process = context.Process(
        target=_serve, args=(child, work, cpus, threads if after_load else None)
    )
    # Workers sleep between regions unless the user chose, or a calibration's row for
    # the workers' allocation did (solprop SEP 46); they never calibrate themselves.
    environment = dict.fromkeys(THREAD_VARIABLES, str(threads)) | {
        "SOLPROP_NATIVE_WAIT_REQUEST": "passive",
        "SOLPROP_CALIBRATION_ROLE": "worker",
    }
    removed = LOAD_TIME_BLAS_VARIABLES if after_load else ()
    with spawn_environment(environment, removed):
        process.start()
    child.close()
    return process, cast(_Pipe, parent)


@dataclass(frozen=True)
class _Progress:
    """One reporter call a worker sent while its point runs."""

    call: str
    args: tuple[object, ...]


def _receive(connection: _Pipe) -> object:
    """Read a completed result or report abnormal worker termination."""
    try:
        message = connection.recv()
    except EOFError as error:
        raise _WorkerError("scan worker exited without returning its result") from error
    if len(message) == 3 and isinstance(message[0], str) and message[0] == PROGRESS:
        return _Progress(message[1], message[2])
    success, value = message
    if isinstance(success, str) and success == INTERRUPTED:
        raise _WorkerInterruptedError(f"scan worker was interrupted: {value}")
    if not success:
        raise _WorkerError(f"scan worker failed:\n{value}")
    return value


def _failed_work(work: Callable, point: object, error: _WorkerError) -> object:
    """Let a scan record a crashed point while generic executors still raise.

    - Returns: explicit failed result, if the work supports one.
    """
    failed = getattr(work, "failure", None)
    if not callable(failed):
        raise error
    return failed(point, str(error))


def _interrupted_work(
    work: Callable, point: object, error: _WorkerInterruptedError
) -> object:
    """Let a scan give back a point its worker was interrupted in; others raise.

    - Returns: the work's stopped result, if it has a ``stopped`` hook.
    """
    stopped = getattr(work, "stopped", None)
    if not callable(stopped):
        raise error
    return stopped(point)


def _stop(process: BaseProcess, connection: _Pipe) -> None:
    """Close a worker and release its pipe even after a failure."""
    try:
        if process.is_alive():
            connection.send(None)
    except BrokenPipeError, EOFError, OSError:
        pass
    finally:
        connection.close()
        process.join(timeout=2.0)
        if process.is_alive():
            process.terminate()
            process.join(timeout=2.0)
        if process.is_alive():
            process.kill()
            process.join()


@dataclass
class Pool:
    """Execute independent points in memory-sized spawned processes.

    Attributes
    ----------
    workers : int or None
        Positive maximum workers; None uses the CPU and memory admission rule.
    memory_limit : int or None
        Positive memory cap, bytes; None reads the allocation and physical memory.
    threads : int
        Threads per worker, positive and one by default.
    pin : bool
        Pin workers within Linux CPU affinity; unavailable on macOS.
    fresh : bool
        Start a fresh interpreter for every point instead of persistent workers.
    budget : MemoryBudget or None
        Last measured admission calculation, absent before execution.
    """

    workers: int | None = None
    memory_limit: int | None = None
    threads: int = 1
    pin: bool = True
    fresh: bool = False
    budget: MemoryBudget | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        """Validate the explicit resource controls."""
        if self.threads < 1 or (self.workers is not None and self.workers < 1):
            raise DriverError("workers and threads must be positive")
        if self.memory_limit is not None and self.memory_limit < 1:
            raise DriverError("memory_limit must be positive bytes")

    def validate(self, work: Callable) -> None:
        """Reject unpickleable builders before creating output or claiming work.

        Parameters
        ----------
        work : callable
            Worker operation, including its builder and reducers.

        Raises
        ------
        DriverError
            If standard-library pickle cannot transfer the callable.
        """
        try:
            pickle.dumps(work)
        except (pickle.PickleError, AttributeError, TypeError) as error:
            raise DriverError(
                "Pool requires importable pickleable builders and reducers"
            ) from error

    def run[T, R](self, points: Iterable[T], work: Callable[[T], R]) -> Iterator[R]:
        """Probe memory and run bounded work, yielding results as they finish.

        Work that implements :class:`ControlledWork` is stopped and watched through
        each worker's pipe (SEP 41, S4 and S17). Once its caller's flag is set, the
        pool sends every busy worker the stop message, which that worker's run polls,
        collects their results, dispatches nothing more and shuts the workers down;
        the abrupt ``terminate`` of a worker that does not
        exit stays the last resort. While a watched point runs, its worker sends the
        run's reporter calls, which the pool hands to :meth:`ControlledWork.relay`.
        A point whose worker is interrupted (Ctrl-C, which a terminal sends to every
        worker, SIGTERM, or another stop flag) is handed to the work's ``stopped``
        hook rather than its ``failure`` hook: a stop, not a crash.

        Parameters
        ----------
        points : iterable
            Independent point descriptions with global indices.
        work : callable
            Pickleable worker operation; an optional probe reports RSS and ledger.

        Yields
        ------
        object
            Results in completion order, each retaining its input identity.

        Raises
        ------
        DriverError
            If resource admission fails.
        ExecutorError
            If a worker exits abnormally or fails, and the work has no ``failure``
            hook to record it; or is interrupted, and the work has no ``stopped``
            hook.
        """
        self.validate(work)
        iterator = iter(points)
        while True:
            try:
                first = next(iterator)
            except StopIteration:
                return
            try:
                available, count = self._admit(work, first)
                break
            except _WorkerInterruptedError as error:
                yield cast(R, _interrupted_work(work, first, error))
            except _WorkerError as error:
                yield cast(R, _failed_work(work, first, error))
        session = _Session(self, work)
        try:
            session.start(chain((first,), iterator), available, count)
            yield from cast(Iterator[R], session.drain())
        finally:
            session.close()

    def _admit(self, work: Callable, first: object) -> tuple[tuple[int, ...], int]:
        """Probe the first point and calculate the worker allocation.

        - Returns: allocated CPUs and admitted worker count.
        """
        available = _cpus()
        # SEP 46: the workers' allocation is calibrated at the standard level before
        # they start, in children pinned like one worker, unless a profile row of
        # that level already matches.
        from solprop.calibration.first_use import for_workers  # noqa: PLC0415 - lazy

        for_workers(available[: self.threads])
        process, connection = _spawn(
            work, self.threads, available[: self.threads] if self.pin else ()
        )
        try:
            connection.send(("probe", first))
            report = cast(Mapping[str, int], _receive(connection))
        finally:
            _stop(process, connection)
        # Reserve both worker retention and controller transfer buffers per active
        # worker; resident backend pages are already represented by max().
        per_worker = max(
            report["rss"], report["baseline_rss"] + report["ledger"]
        ) + 2 * report.get("output_bytes", 0)
        limit = memory_limit()
        if self.memory_limit is not None:
            limit = min(limit, self.memory_limit)
        self.budget = MemoryBudget(
            limit, peak_rss(), per_worker, len(available), self.threads
        )
        count = self.budget.workers(self.workers)
        return available, count


class _Session:
    """The workers of one :meth:`Pool.run`, the points they run, and the stop."""

    def __init__(self, policy: Pool, work: Callable) -> None:
        """Hold the work, with no worker started and no stop asked for."""
        self.policy = policy
        self.work = work
        self.controlled = work if isinstance(work, ControlledWork) else None
        self.stop = None if self.controlled is None else self.controlled.stop
        self.active: dict[_Pipe, tuple[BaseProcess, tuple[int, ...], object]] = {}
        self.pending: Iterator[object] = iter(())
        self.stopping = False

    def start(
        self, pending: Iterator[object], available: tuple[int, ...], count: int
    ) -> None:
        """Start up to `count` workers, each with its first point."""
        self.pending = pending
        threads = self.policy.threads
        for slot in range(count):
            try:
                point = next(pending)
            except StopIteration:
                break
            cpus = (
                available[slot * threads : (slot + 1) * threads]
                if self.policy.pin
                else ()
            )
            process, connection = _spawn(self.work, threads, cpus)
            self._dispatch(process, connection, cpus, point)

    def drain(self) -> Iterator[object]:
        """Collect results as they finish, and keep the free workers busy."""
        # A short wait while a flag can stop the pool: it is read between messages.
        timeout = 0.5 if self.stop is None else 0.1
        while self.active:
            self._halt()
            for ready in wait(list(self.active), timeout=timeout):
                connection = cast(_Pipe, ready)
                _, _, point = self.active[connection]
                crashed = False
                try:
                    received = _receive(connection)
                except _WorkerInterruptedError as error:
                    # Its worker has left its loop, so it is replaced as after a crash.
                    received = _interrupted_work(self.work, point, error)
                    crashed = True
                except _WorkerError as error:
                    received = _failed_work(self.work, point, error)
                    crashed = True
                if isinstance(received, _Progress):
                    # Only a controlled work's worker sends progress (`_serve`).
                    controlled = cast(ControlledWork, self.controlled)
                    controlled.relay(point, received.call, received.args)
                    continue
                yield received
                self._next(connection, crashed=crashed)

    def close(self) -> None:
        """Shut every remaining worker down."""
        for connection, (process, _, _) in self.active.items():
            _stop(process, connection)
        self.active.clear()

    def _dispatch(
        self,
        process: BaseProcess,
        connection: _Pipe,
        cpus: tuple[int, ...],
        point: object,
    ) -> None:
        """Send a point to a worker and record it."""
        self.active[connection] = process, cpus, point
        connection.send(("run", point))
        if self.controlled is not None:
            self.controlled.dispatched(point)

    def _next(self, connection: _Pipe, *, crashed: bool) -> None:
        """Give a worker that returned its result the next point, or shut it down."""
        process, cpus, _ = self.active[connection]
        point: object = None
        if not self._halt():
            point = next(self.pending, _EXHAUSTED)
        if self.stopping or point is _EXHAUSTED:
            _stop(process, connection)
            del self.active[connection]
            return
        if self.policy.fresh or crashed:
            _stop(process, connection)
            del self.active[connection]
            process, connection = _spawn(self.work, self.policy.threads, cpus)
        self._dispatch(process, connection, cpus, point)

    def _halt(self) -> bool:
        """Ask every busy worker to stop once the caller's flag is set."""
        if not self.stopping and self.stop is not None and self.stop.is_set():
            self.stopping = True
            for busy in self.active:
                # A dead worker is collected as a crash.
                with suppress(BrokenPipeError, EOFError, OSError):
                    busy.send(STOP)
        return self.stopping


_EXHAUSTED = object()
