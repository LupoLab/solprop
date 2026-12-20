# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The memory a crystal run needs, by allocation (SEP 8 section 6.8).

A sample is one transverse column at one frequency; a grid of ``n_columns`` columns
(``n_x`` on a line, ``n_x * n_y`` on a Cartesian grid) and ``n_omega`` frequencies has
``n_columns * n_omega`` of them. Per sample the route holds

- the state, two complex128 amplitudes (the two forward branches): 32 B;
- the tables, the real field map ``F_E`` of six float64 (the axial wavenumbers are
  not stored): 48 B;
- the dense linear operator ``D``, two complex128, with the degree-1 coefficient arrays
  stored beside it, four complex128: 96 B;
- the stepper's registers, ``stepper_registers`` state volumes (about nine for the
  default seven-stage 5(4) Runge-Kutta pair: its stages, the state and the error);
- the nonlinear pass's scratch: the three electric components on the coarse grid
  padded to twice each transverse axis, which is 3 state volumes on a line and 6 on
  a Cartesian grid (three components of 16 B over 2 or 4 times the samples, against
  32 B per sample of state), or 1.5 state volumes unpadded (three components of 16 B).

:func:`crystal_memory` is an estimate, to be replaced by the memory ledger of the
crystal route; it counts the arrays above and nothing else (no grid vectors, output or
Python objects).

:func:`construction_memory` is what ``Simulation.from_crystal`` checks against the
machine's memory limit before it realises the launch: a lower bound on what the run
holds at one time, from the arrays held between construction and the run (the branch
tables and the launch, then the translated problem) and the rows the backend's march
holds beside them on the host (its registers, the pass's scratch and, on native, its
tables, column mask and its node chunk's buffers), and the run record's axial
wavenumbers, without any transient. Apart from that bound it can count the fields the
run's output holds, which ``Simulation.run`` checks when the run starts, where the
output is known; construction does not count them.
"""

import numbers
from dataclasses import dataclass
from typing import Literal

from solprop.exceptions import CrystalError

__all__ = [
    "ConstructionMemory",
    "CrystalMemory",
    "construction_memory",
    "crystal_memory",
]

_STATE_BYTES = 32
"""Bytes of state per sample: the two forward-branch amplitudes, complex128."""

_TABLE_BYTES = 48
"""Bytes of tables per sample: the real field map ``F_E``, six float64."""

_OPERATOR_BYTES = 96
"""Bytes of the dense operator ``D`` per sample: ``D`` itself, two complex128, and the
degree-1 coefficient arrays stored beside it, four complex128 (SEP 8 section 6.8)."""

_BRANCH_TABLE_BYTES = 65
"""Bytes of the branch tables per sample, as the launch builds them: the field map
``F_E`` (six float64), the sample mask (one bool) and the axial wavenumbers (two
float64)."""

_MASK_BYTES = 1
"""Bytes of the sample mask per sample, one bool."""

_PASS_NODE_VALUES = 12
"""Fine-grid signals the reference's pass holds per node of its chunk while it
contracts: the three field components, the six quadratic products and the three
polarisation components, each ``n_to`` values (float64 on a field grid, complex128 on
an envelope grid)."""

_COLUMN_MASK_BYTES = 2
"""Bytes of native's column mask per sample: one byte for each of a column's two
branch rows, held where its march runs (the host on a host build, the device on a
device build)."""

_RECORD_BYTES = 16
"""Bytes of the run record's axial wavenumbers per sample: the two branches' ``k_z``,
float64, zero off the mask, held on the host by the simulation's metadata."""

_PLANE_BYTES = 32
"""Bytes per sample of one saved plane's field as an output holds it: the two branch
amplitudes, complex128."""

_PREFACTOR_BYTES = 64
"""Bytes of the translated prefactor per sample: its table and the compiled copy, each
two complex128."""

_FIELD_COMPONENT_BYTES = 16
"""Bytes of one electric-field component per coarse-grid node, complex128."""

_SCRATCH_BYTES = 48
"""Bytes of the nonlinear pass's scratch per sample: the three electric components,
complex128, unpadded (native pads each volume to a multiple of four values, which is
not counted)."""

_NATIVE_LOW_STORAGE_VOLUMES = 4
"""State volumes native's low-storage march holds on the crystal route, each allocated
whole at setup, beside its propagator table: the state, the two registers (the
accumulator and the stage) and the dense operator ``D`` (32 B per sample). The least
march native runs: a Runge-Kutta pair of ``s >= 2`` stages holds ``s + 8``."""

_NATIVE_MARCH_VOLUMES = 8
"""State volumes native's Runge-Kutta march holds beside its stages, each allocated
whole at setup: the state, the advanced state, the two accumulators (solution and
error), the weighted residual, the recycled stage, the whole-step propagator and the
dense operator ``D`` (32 B per sample)."""

_LOW_STORAGE_REGISTERS = 2
"""The reference's low-storage march's registers beside the state: its accumulator
and its stage."""

_RUNGE_KUTTA_REGISTERS = 2
"""State volumes the reference's Runge-Kutta trial holds beyond its stage count while
it evaluates its last stage: the stages before it (``n_stages - 1``), the solution and
the error accumulators and the stage input's combination, ``n_stages + 2`` in all,
beside the pass's scratch (``numpy_ref/engines.py``, ``NumpyRungeKutta.trial``)."""


@dataclass(frozen=True)
class CrystalMemory:
    """The bytes a crystal run holds, by allocation (SEP 8 section 6.8).

    Attributes
    ----------
    state : int
        The propagated state, two complex128 per sample, in bytes.
    tables : int
        The real field-map tables, six float64 per sample, in bytes.
    operator : int
        The dense linear operator ``D`` with its coefficient arrays, six complex128 per
        sample, in bytes.
    stepper : int
        The stepper's registers, a whole number of state volumes, in bytes.
    scratch : int
        The scratch of the nonlinear pass, in bytes.
    """

    state: int
    tables: int
    operator: int
    stepper: int
    scratch: int

    @property
    def total(self) -> int:  # numpydoc ignore=RT01
        """The sum of the five allocations, in bytes."""
        return self.state + self.tables + self.operator + self.stepper + self.scratch


def _count(value: object, name: str, *, least: int = 1) -> int:
    """Return an integer count of at least `least` as an ``int``.

    A bool or a float is refused.
    """
    if (
        isinstance(value, bool)
        or not isinstance(value, numbers.Integral)
        or value < least
    ):
        kind = "positive" if least == 1 else "non-negative"
        msg = f"{name} must be a {kind} integer, got {value!r}"
        raise CrystalError(msg)
    return int(value)


def crystal_memory(
    *,
    n_columns: int,
    n_omega: int,
    transverse_axes: Literal[1, 2],
    padded: bool,
    stepper_registers: int = 9,
) -> CrystalMemory:
    """Estimate the bytes a crystal run holds, by allocation (SEP 8 section 6.8).

    Parameters
    ----------
    n_columns : int
        Transverse columns, positive: ``n_x`` on a line, ``n_x * n_y`` on a Cartesian
        grid.
    n_omega : int
        Frequency samples, positive.
    transverse_axes : {1, 2}
        1 for a line, 2 for a Cartesian grid; sets the padded scratch, 3 or 6 state
        volumes.
    padded : bool
        Whether the nonlinear pass pads each transverse axis to twice its length; the
        unpadded scratch is 1.5 state volumes on either grid.
    stepper_registers : int, optional
        State volumes the stepper holds, positive. The default, 9, is section 6.8's
        estimate for the seven-stage 5(4) Runge-Kutta pair.

    Returns
    -------
    CrystalMemory
        The bytes of each allocation, exact integers.

    Raises
    ------
    CrystalError
        If a count is not a positive integer (a bool or a float included), if
        `transverse_axes` is not 1 or 2, or if `padded` is not a bool.

    Examples
    --------
    The line grid of section 6.8, 256 columns by 2049 frequencies, padded:

    >>> from solprop.crystal import crystal_memory
    >>> memory = crystal_memory(
    ...     n_columns=256, n_omega=2049, transverse_axes=1, padded=True
    ... )
    >>> memory.state, memory.operator, memory.scratch
    (16785408, 50356224, 50356224)
    >>> round(memory.total / 2**20)
    280
    """
    columns = _count(n_columns, "n_columns")
    frequencies = _count(n_omega, "n_omega")
    registers = _count(stepper_registers, "stepper_registers")
    # True and 1.0 compare equal to 1, so membership alone would take them for a line.
    if type(transverse_axes) is not int or transverse_axes not in {1, 2}:
        msg = f"transverse_axes must be 1 or 2, got {transverse_axes!r}"
        raise CrystalError(msg)
    if not isinstance(padded, bool):
        msg = f"padded must be True or False, got {padded!r}"
        raise CrystalError(msg)

    samples = columns * frequencies
    state = _STATE_BYTES * samples
    # Three field components on the coarse grid; padding doubles each transverse axis.
    padding = 2**transverse_axes if padded else 1
    scratch = 3 * _FIELD_COMPONENT_BYTES * padding * samples
    return CrystalMemory(
        state=state,
        tables=_TABLE_BYTES * samples,
        operator=_OPERATOR_BYTES * samples,
        stepper=registers * state,
        scratch=scratch,
    )


@dataclass(frozen=True)
class ConstructionMemory:
    """What a crystal run holds at one time, in bytes, by row.

    A lower bound, itemised: each row is an array held whole at that time, at its
    exact size, and nothing else is counted (no transient, grid vector or Python
    object). Built by :func:`construction_memory`.

    Attributes
    ----------
    samples : int
        ``n_columns * n_omega``.
    construction : tuple of tuple of (str, int)
        The rows held when the launch has been realised: the branch tables (field map,
        sample mask and axial wavenumbers, 65 B per sample) and the launch state
        (32 B), each ``(name, bytes)``.
    translated : tuple of tuple of (str, int)
        The rows held once the run is translated: the field map (48 B per sample) and
        the sample mask (1 B), which are the launch's own tables, the operator
        (96 B), the prefactor (64 B), the launch state the simulation keeps (32 B)
        and the problem's copy of it, its initial field (32 B); the axial wavenumbers
        are freed. They stay held while the run steps.
    run : tuple of tuple of (str, int)
        The rows the backend's march holds on the host beside `translated` at one
        moment of every run, each ``(name, bytes)``; empty for native on a device
        build, whose march holds them in the device's memory
        (:func:`construction_memory`). Empty by default.
    record : tuple of tuple of (str, int)
        The rows the run's record holds on the host beside `translated` and `run`
        from before the backend is built to the end of the run, each ``(name,
        bytes)``: the axial wavenumbers of the record's crystal group (16 B per
        sample) on every backend and build. Not held at translation, so outside
        `total`. Empty by default, where `bound` is `total` and `run`.
    output : tuple of tuple of (str, int)
        The fields the run's output holds on the host beside the rows above, 32 B per
        sample a plane, one row ``(name, bytes)``; empty where it holds none, the
        default. Outside `bound`, which stays the figure of the run's own arrays;
        :attr:`with_output` adds it. Counted when the run starts, where the output
        is known.
    """

    samples: int
    construction: tuple[tuple[str, int], ...]
    translated: tuple[tuple[str, int], ...]
    run: tuple[tuple[str, int], ...] = ()
    record: tuple[tuple[str, int], ...] = ()
    output: tuple[tuple[str, int], ...] = ()

    @property
    def held(self) -> tuple[tuple[str, int], ...]:  # numpydoc ignore=RT01
        """The rows of `translated`, largest first: the larger of the two sets.

        Its 273 B per sample exceed the 97 B of `construction` whatever the counts,
        since both scale with the samples; `construction` is listed for information.
        """
        return tuple(sorted(self.translated, key=lambda row: row[1], reverse=True))

    @property
    def total(self) -> int:  # numpydoc ignore=RT01
        """The sum of `translated`, 273 B per sample, in bytes: held once translated.

        Before any run and on every backend; it leaves `run` and `record` out.
        """
        return _sum(self.translated)

    @property
    def bound(self) -> int:  # numpydoc ignore=RT01
        """`total` plus the sums of `run` and `record`, in bytes: the check's bound.

        The rows held together while the run steps.
        """
        return self.total + _sum(self.run) + _sum(self.record)

    @property
    def plane(self) -> int:  # numpydoc ignore=RT01
        """One saved plane's field as an output holds it, in bytes: 32 B per sample.

        The unit of `output`.
        """
        return _PLANE_BYTES * self.samples

    @property
    def with_output(self) -> int:  # numpydoc ignore=RT01
        """`bound` plus the sum of `output`, in bytes: the run and its output's fields.

        The figure a run whose arrays fit is refused by, when its output does not.
        """
        return self.bound + _sum(self.output)


def _sum(rows: tuple[tuple[str, int], ...]) -> int:
    """Return the bytes of a set of rows."""
    return sum(size for _, size in rows)


def construction_memory(
    *,
    n_columns: int,
    n_omega: int,
    backend: str = "numpy_ref",
    integrator: object | None = None,
    device: bool = False,
    n_t: int | None = None,
    n_to: int | None = None,
    propagators: int = 0,
    node_chunk: int = 1,
    kind: Literal["field", "envelope"] = "field",
    output_planes: int = 0,
    block_nodes: int | None = None,
) -> ConstructionMemory:
    """Return a lower bound on what a crystal run holds, by row (SEP 8 section 6.8).

    Arithmetic on the counts alone: nothing the size of the grid is allocated.
    ``Simulation.from_crystal`` refuses a run whose :attr:`ConstructionMemory.bound`
    exceeds the machine's memory limit before it builds any table, and
    ``Simulation.run`` one whose :attr:`ConstructionMemory.with_output`, for the
    output it is given, exceeds it before it selects a backend. Every row is an
    array the run holds whole at one moment, beside every other row, so the bound
    never refuses a run that would fit; the run needs more, chiefly its transients,
    the transforms' plans, the statistics, the table build's tiles and the fields
    its output keeps.

    On every backend and build the run's record holds the axial wavenumbers of its
    crystal group, two float64 per sample (:attr:`ConstructionMemory.record`), from
    before the backend is built to the end of the run.

    The fields the run's output holds are counted apart, in
    :attr:`ConstructionMemory.output`: `output_planes` planes of 32 B per sample,
    outside the bound.

    The rows of the backend's march (:attr:`ConstructionMemory.run`), with
    ``samples = n_columns * n_omega``:

    - ``numpy_ref`` under a Runge-Kutta method of ``s`` stages: ``stepper
      registers``, ``32 (s + 2)`` B per sample, held while its last stage is
      evaluated (the stages before it, the two accumulators and the stage's input);
      under the low-storage march, two registers, ``64`` B per sample (its
      accumulator and its stage). Then ``scratch``, the pass's three field
      components, 48 B per sample, held beside them, and with `n_to` given, at
      `node_chunk` nodes, ``node buffers``, the signals the pass holds per node
      while it contracts (the three field components, the six products and the
      three polarisation components): ``12 n_to`` float64 a node on a field grid,
      ``12 n_to`` complex128 on an envelope grid, where the tables' ``carrier``,
      ``n_to`` complex128, is held too.
    - ``native`` on a host build, its views allocated whole at setup: ``march``,
      under a Runge-Kutta method ``32 (s + 8)`` B per sample (the stages, the state,
      the advanced state, two accumulators, the weighted residual, the recycled
      stage, the whole-step propagator and the operator ``D``), and under the
      low-storage march ``32 (4 + propagators)`` B per sample (the state, its two
      registers, the operator ``D`` and the propagator volumes its table holds);
      ``scratch`` (48 B per sample, unpadded); ``tables`` (the field map, 48 B per
      sample); ``column mask`` (2 B per sample, a byte for each branch row);
      ``node buffers``, ``3 ((n_to // 2 + 1) 16 + 8 n_to)`` B a node, at
      `block_nodes` nodes where given (the pass's per-thread node blocks can hold
      fewer nodes than the chunk) and otherwise at `node_chunk`; and at `node_chunk`
      nodes ``node monitor rows``, ``32 n_t`` B a node, each row named with its node
      count. Native on a device build holds them in the device's memory: `run`
      is then empty, and the device's own check counts them against its free
      memory, at the chunk it chose.

    Parameters
    ----------
    n_columns : int
        Transverse columns, positive: 1 on the plane wave, ``n_x`` on a line,
        ``n_x * n_y`` on a Cartesian grid.
    n_omega : int
        Frequency samples of the field grid, positive.
    backend : {'numpy_ref', 'native'}, optional
        The backend that runs it.
    integrator : object or None, optional
        The run's integrator. A Runge-Kutta method is read by its ``tableau``'s
        ``n_stages``; one without a tableau is the low-storage march, two registers
        on ``numpy_ref`` and four state volumes and `propagators` on native.
        ``None`` counts the least march the backend runs, the low-storage one on
        either backend, so that a caller that does not know the integrator never
        over-counts: on a native host build the bound is then 515 B per sample and
        the node rows, still a lower bound.
    device : bool, optional
        Whether the backend runs on an accelerator, from the installed build's facts
        (never from a free-memory figure); ``numpy_ref`` never does.
    n_t, n_to : int or None, optional
        The coarse and fine time samples, positive; native's node rows need both on
        a host build, and they are unused otherwise.
    propagators : int, optional
        The propagator volumes native's low-storage march holds beside its state, a
        non-negative integer: 1 where it tabulates the crystal's constant operator,
        0 where it recomputes each flow, as a device does under ``"auto"``. Read
        under native's low-storage march alone (a Runge-Kutta march's propagator is
        among its eight volumes, and ``numpy_ref`` counts its registers alone); the
        default, 0, never over-counts.
    node_chunk : int, optional
        The nodes the backend's pass holds at once, positive: its node rows are
        counted this many times, here and nowhere else. Unread for native on a
        device build; the default, 1, the least chunk a run takes, never
        over-counts.
    kind : {'field', 'envelope'}, optional
        The time grid's kind; on an envelope grid ``numpy_ref``'s pass holds
        complex signals and the carrier. Native runs field grids alone.
    output_planes : int, optional
        The saved planes whose field the run's output holds at one time, a
        non-negative integer: 0, the default, counts none.
    block_nodes : int or None, optional
        The nodes native's host pass holds node buffers for, between 1 and
        `node_chunk`, where it runs per-thread node blocks rather than the chunk
        (``solprop_native``'s ``crystal_host_nodes`` says how many on this machine);
        ``None``, the default, counts the buffers at `node_chunk`. Native on a host
        build alone: refused for ``numpy_ref`` and on a device build. The row counts
        the blocks' rows unpadded: the ledger's ``crystal_node_buffers`` adds each
        thread's padding to 64 bytes (under 64 B a buffer), the mask's two sums a
        block (16 B a block) and an 8-byte block counter, which this lower bound
        leaves out.

    Returns
    -------
    ConstructionMemory
        The rows, exact integers.

    Raises
    ------
    CrystalError
        If a count, `node_chunk` or `block_nodes` is not a positive integer (a
        bool or a float included), `block_nodes` exceeds `node_chunk` or is given
        for ``numpy_ref`` or a device build, or `propagators` or `output_planes` not a
        non-negative one, `kind` is neither ``'field'`` nor ``'envelope'``, the
        backend is not one of the two,
        `device` is not a bool or is set for ``numpy_ref``, or native on a host
        build is not given `n_t` and `n_to`.

    Examples
    --------
    >>> from solprop.crystal import construction_memory
    >>> from solprop.stepper import RungeKutta
    >>> memory = construction_memory(
    ...     n_columns=64, n_omega=129, integrator=RungeKutta()
    ... )
    >>> memory.total // memory.samples  # bytes per sample, once translated
    273
    >>> memory.held[:2]
    (('operator', 792576), ('prefactor', 528384))
    >>> memory.run[0][0], memory.bound // memory.samples  # seven stages of DOPRI5
    ('stepper registers', 625)
    >>> kept = construction_memory(
    ...     n_columns=64, n_omega=129, integrator=RungeKutta(), output_planes=1
    ... )
    >>> kept.output[0][0], kept.with_output // kept.samples  # one plane's field
    ("output's field", 657)
    """
    samples = _count(n_columns, "n_columns") * _count(n_omega, "n_omega")
    chunk = _count(node_chunk, "node_chunk")
    blocks = None if block_nodes is None else _count(block_nodes, "block_nodes")
    if blocks is not None and blocks > chunk:
        msg = (
            f"block_nodes must be at most node_chunk ({chunk}), the most nodes the "
            f"pass holds at once, got {blocks}"
        )
        raise CrystalError(msg)
    planes = _count(output_planes, "output_planes", least=0)
    launch = ("launch state", _STATE_BYTES * samples)
    return ConstructionMemory(
        samples=samples,
        construction=(("branch tables", _BRANCH_TABLE_BYTES * samples), launch),
        translated=(
            ("field map", _TABLE_BYTES * samples),
            ("sample mask", _MASK_BYTES * samples),
            ("operator", _OPERATOR_BYTES * samples),
            ("prefactor", _PREFACTOR_BYTES * samples),
            launch,
            ("initial field", _STATE_BYTES * samples),
        ),
        run=_run_rows(
            samples,
            backend=backend,
            stages=_stage_count(integrator),
            device=device,
            n_t=n_t,
            n_to=n_to,
            propagators=_count(propagators, "propagators", least=0),
            node_chunk=chunk,
            block_nodes=blocks,
            kind=kind,
        ),
        record=(("record's axial wavenumbers", _RECORD_BYTES * samples),),
        output=_output_rows(samples, planes),
    )


def _output_rows(samples: int, planes: int) -> tuple[tuple[str, int], ...]:
    """Return the output's row: `planes` planes of the field, or none."""
    if planes == 0:
        return ()
    name = "output's field" if planes == 1 else f"output's fields ({planes} planes)"
    return ((name, _PLANE_BYTES * planes * samples),)


def _stage_count(integrator: object | None) -> int | None:
    """Return a Runge-Kutta method's stage count, or ``None`` without a tableau.

    Read by its attributes: the stepper's classes lie in a layer this module may not
    import.
    """
    tableau = getattr(integrator, "tableau", None)
    stages = getattr(tableau, "n_stages", None)
    return None if stages is None else _count(stages, "the tableau's n_stages")


def _run_rows(
    samples: int,
    *,
    backend: object,
    stages: int | None,
    device: object,
    n_t: object,
    n_to: object,
    propagators: int,
    node_chunk: int,
    block_nodes: int | None,
    kind: object,
) -> tuple[tuple[str, int], ...]:
    """Return the host rows of `backend`'s march (:func:`construction_memory`)."""
    if not isinstance(device, bool):
        msg = f"device must be True or False, got {device!r}"
        raise CrystalError(msg)
    if kind not in {"field", "envelope"}:
        msg = f"kind must be 'field' or 'envelope', got {kind!r}"
        raise CrystalError(msg)
    coarse = None if n_t is None else _count(n_t, "n_t")
    fine = None if n_to is None else _count(n_to, "n_to")
    scratch = ("scratch", _SCRATCH_BYTES * samples)
    nodes = f"{node_chunk} node" if node_chunk == 1 else f"{node_chunk} nodes"
    if block_nodes is not None and (backend != "native" or device):
        msg = (
            "block_nodes is native's host pass's: given for backend "
            f"{backend!r}{' on a device build' if device else ''}"
        )
        raise CrystalError(msg)
    if backend == "numpy_ref":
        if device:
            msg = "device must be False for backend 'numpy_ref', which runs on the host"
            raise CrystalError(msg)
        registers = (
            _LOW_STORAGE_REGISTERS
            if stages is None
            else stages + _RUNGE_KUTTA_REGISTERS
        )
        rows = (("stepper registers", _STATE_BYTES * registers * samples), scratch)
        if fine is None:
            return rows
        # Real signals on a field grid, complex ones on an envelope grid.
        value = _FIELD_COMPONENT_BYTES if kind == "envelope" else 8
        per_node = _PASS_NODE_VALUES * value * fine
        rows += ((f"node buffers ({nodes})", node_chunk * per_node),)
        if kind == "envelope":
            rows += (("carrier", _FIELD_COMPONENT_BYTES * fine),)
        return rows
    if backend != "native":
        msg = f"backend must be 'numpy_ref' or 'native', got {backend!r}"
        raise CrystalError(msg)
    if device:
        return ()
    if coarse is None or fine is None:
        msg = "native's rows on a host build need n_t and n_to, the time samples"
        raise CrystalError(msg)
    if block_nodes is None:
        block_nodes = node_chunk
    held = f"{block_nodes} node" if block_nodes == 1 else f"{block_nodes} nodes"
    volumes = (
        _NATIVE_LOW_STORAGE_VOLUMES + propagators
        if stages is None
        else stages + _NATIVE_MARCH_VOLUMES
    )
    return (
        ("march", _STATE_BYTES * volumes * samples),
        scratch,
        ("tables", _TABLE_BYTES * samples),
        ("column mask", _COLUMN_MASK_BYTES * samples),
        (f"node buffers ({held})", block_nodes * _node_buffer_bytes(fine)),
        (
            f"node monitor rows ({nodes})",
            node_chunk * 2 * _FIELD_COMPONENT_BYTES * coarse,
        ),
    )


def _node_buffer_bytes(n_to: int) -> int:
    """Return one node of native's pass buffers, bytes.

    The three components' one-sided fine spectra, ``n_to // 2 + 1`` complex128 each,
    and their fine time signals, ``n_to`` float64 each.
    """
    return 3 * ((n_to // 2 + 1) * _FIELD_COMPONENT_BYTES + 8 * n_to)
