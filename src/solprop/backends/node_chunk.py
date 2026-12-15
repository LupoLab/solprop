# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""How many nodes a response pass holds at once: the backend's node-chunk plan.

A response pass synthesises the field at a chunk of the transform's nodes, evaluates
the responses there and projects back; the chunk bounds the space-domain buffers. It is
an execution choice, not part of the scientific problem (SEP 47 sections 4.3 and 6.5):
two runs that differ only in their chunks compute the same fields to rounding, which
the ``chunked`` rows of ``tests/data/convergence/spatial_accuracy.json`` assert. So the
translation records none, and each backend plans its chunk when it is prepared, from the
problem and its :class:`~solprop.backends.session.ExecutionOptions`
(:func:`plan_node_chunk`).

The rule is the one the translation applied before SEP 47 moved it here, so that every
default and every explicit budget chooses the chunk it chose then:

- **The budget.** An explicit ``node_budget`` is authoritative; without one a
  free-space problem (radial, Cartesian, line or planar) takes
  :data:`DEFAULT_SPATIAL_NODE_BUDGET` and every other :data:`DEFAULT_NODE_BUDGET`.
- **The base chunk.** A modal or radial node holds :data:`BUFFERS_PER_NODE` complex
  temporal columns per component; a Cartesian or planar column holds
  :data:`FREE_COLUMN_BUFFERS`. A mode-averaged run has one node, and a general modal
  guide's static matrices are a placeholder of one (its route sizes its own chunk from
  :func:`general_node_chunk` at the same
  budget).
- **The crystal route** (SEP 8) takes the chunk its pass's own buffers admit,
  :func:`crystal_node_bytes` per node, three field components wide; it admits no
  response with buffers of its own, and its plane wave has one node.
- **The response admissions** then shrink the chunk until each node's envelope plasma,
  Raman, dispersive and held-current buffers fit the same budget, refusing a budget that
  cannot hold one node (or one planar row), and the last step spreads the nodes evenly
  over the passes the admitted chunk needs.

The counts are conservative inventories, not the live buffers of each route: the twenty
Cartesian column-equivalents are about three times the live group buffers (solprop
issue #349). An inventory fixed per route makes the chunk an explicit budget buys
predictable.

A device backend may choose differently when no budget is given (solprop issue #361);
the native backend's rule is ``solprop_native._device.device_node_chunk``, and an
explicit budget or chunk is never overridden by it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np

from solprop.backends.session import ExecutionOptions
from solprop.exceptions import BackendError
from solprop.fourier import GridKind
from solprop.translate.responses import ResponseStage
from solprop.translate.routes import crystal_tables_of, route_name

if TYPE_CHECKING:
    from solprop.translate.modal import Transform
    from solprop.translate.problem import PropagationProblem
    from solprop.translate.responses import CompiledResponses, DispersiveKerrTerms

__all__ = [
    "BUFFERS_PER_GENERAL_NODE",
    "BUFFERS_PER_NODE",
    "DEFAULT_NODE_BUDGET",
    "DEFAULT_SPATIAL_NODE_BUDGET",
    "FREE_COLUMN_BUFFERS",
    "GENERAL_MIN_NODE_CHUNK",
    "PAIR_BUFFERS_PER_GENERAL_NODE",
    "ChunkSource",
    "NodeChunkPlan",
    "crystal_node_bytes",
    "crystal_planned_chunk",
    "default_node_budget",
    "dispersive_node_buffers",
    "general_dispersive_buffers",
    "general_node_chunk",
    "general_planned_chunk",
    "plan_node_chunk",
]

DEFAULT_NODE_BUDGET = 64 * 2**20
"""Bytes of node-chunk buffers a problem may hold, before the chunk size is reduced.

Architecture section 13 chooses the whole node set when it fits a per-problem budget and
the largest chunk that fits otherwise. Sixty-four mebibytes reproduces the chunk of
about sixteen nodes that section 8 tabulates for the comb-to-continuum target (32768
time samples, six modes, Raman) while leaving a small problem un-chunked. It is an
estimate until the benchmark suite measures the crossover.

The free-space grids, radial, Cartesian, line and planar, default to
:data:`DEFAULT_SPATIAL_NODE_BUDGET`.
"""

GENERAL_MIN_NODE_CHUNK = 16
"""Nodes a general modal chunk holds at least under the default budget (SEP 55).

Each chunk transforms its rows -- a node and component each -- as one batch, and a
batch threads by its rows: a chunk of four nodes at 163840 time samples, which is all
the default budget admits there, left twelve of sixteen threads waiting. Measured on the
52 um graded-index cases (``grin_long``: 163840 samples, ``grin_wide``: 24576; 384
folded nodes, one component; Intel Xeon Gold 6240, 16 threads), the step took 0.748 s
and 0.094 s at 16 nodes a chunk, against 1.858 s at the long case's budgeted 4 and 0.107
s at the wide case's 28, and no larger chunk up to 192 was faster than 16 on either. The
floor is a fixed count, not the thread count, so that a run's chunks, and the order of
its projection sums, do not depend on the machine; it costs the long case 250 MB of
chunk buffers, a quarter of its maps. An explicit budget is not raised by it.
"""

DEFAULT_SPATIAL_NODE_BUDGET = 2**30
"""Node-chunk bytes a free-space, line or planar problem may hold by default (SEP 28).

A spatial evaluation pays a fixed cost per node chunk: its launches, its temporal
transforms' thread wake-ups, and its gather and scatter. A field volume is gigabytes, so
a larger group is cheap in memory. With the per-chunk copies and clears removed, one
gibibyte was the fastest of 64, 256 and 1024 MiB for the 384- and 768-square Kerr beams
on Zen 5 and on Apple silicon, 2.3 to 2.4 times faster than 64 MiB on the native
backend's march;
on an H200, IP-DOPRI5 was 1.3 times faster at one gibibyte than at 64 MiB.

The radial grid takes it too. At 64 MiB a radial evaluation on 163 840 fine time samples
held eight of 200 nodes a chunk, and each of its 25 chunks streamed the whole projection
again; SEP 57's ``index_radial_plain`` took 31 to 36 s at 64 MiB, 16 s at 256 MiB and
11.7 s at one gibibyte (native, six threads, Apple M5 Max).
"""

BUFFERS_PER_NODE = 3
"""Node-chunk buffers the fused pass holds: ``E``, ``P`` and the Raman drive."""

BUFFERS_PER_GENERAL_NODE = 4
"""Chunk buffers the general source holds per node, each ``n_components`` wide.

The synthesised fine spectrum, the analytic time field, the polarisation in time and
its one-sided spectrum.
"""

PAIR_BUFFERS_PER_GENERAL_NODE = 2
"""Chunk buffers the general source holds per node, each ``n_components`` **squared**.

The tensor contraction is written in two steps rather than as one four-operand
``einsum``, so that every intermediate it allocates is a buffer this module names:
the pair history ``E_k conj(E_l)`` and the tensor contracted against it. A single
``einsum`` with ``optimize=True`` allocates the same intermediates and names none of
them, which a memory ledger cannot report.

The static maps ``S`` and ``Q``, the per-node tensor, the dense E/H reference, its
reciprocal partners and the coefficient dual are whole-problem allocations, counted
row by row by :func:`solprop.backends.numpy_ref.general_modal.general_memory`; they do
not shrink with the chunk, which is why the counts here and :data:`BUFFERS_PER_NODE` are
different and neither reuses the other.
"""


FREE_COLUMN_BUFFERS = 20
"""Complex-equivalent buffers per component a Cartesian or planar column holds.

Eight response and FFT buffers, three doubled Raman buffers, 3.5 device plasma buffers,
two split-step buffers and 2.5 statistic buffers: 19, and one more column for the real
FFT's endpoint bins. The transverse scratch and the opaque FFT plans are named
separately in the memory ledgers. A conservative inventory, about three times the live
group buffers (solprop issue #349); the dispersive admission adds its own to it.
"""


def crystal_node_bytes(n_to: int, kind: GridKind = "field") -> int:
    """Return the bytes one node of a chunk adds to the crystal route's pass.

    The crystal pass (SEP 8 section 6.7) takes a chunk of laboratory nodes to the
    fine time grid. On a field grid, per node, the source pass holds the three field
    components, the contraction's six quadratic products and the three polarisation
    components, 12 ``n_to`` float64 (96 ``n_to`` B), and its temporal transforms
    hold the three components' fine one-sided spectra, ``3 (n_to // 2 + 1)``
    complex128. Measured with :mod:`tracemalloc`, the source pass adds 12.0 to 12.6
    ``n_to`` reals per node (its fine spectra are not live beside the products) and
    the in-stage absorber term, two branches per node, 4.3 to 5.94, at most 6.0; the
    two are never live together, since the absorber term is formed before the source
    pass starts. So the larger, the source pass, sizes the chunk, and the sum of its
    two parts bounds it with room to spare. The isotropic Kerr term, when the tables
    carry one, adds no transform and is added in place once the contraction's
    products are freed, holding two ``n_to`` reals beside the field and the
    polarisation: the source pass's measured peak is the same with it, and this
    value does not depend on it, so neither does a run's node chunk.

    On an envelope grid every fine signal is complex: the three field components,
    the six products and the three polarisation components are 12 ``n_to``
    complex128, and the transforms' full fine spectra and the core's temporaries
    (the difference products' real contraction, a conjugate, the carrier products)
    are counted as 6 more, 18 ``n_to`` complex128 (288 ``n_to`` B) in all. Measured
    with :mod:`tracemalloc` on a 16-node line, the source pass adds per node, in
    ``n_to`` reals: 31.5 at a chunk of four with ``n_to = 4096`` (31.0 per node
    beyond the first, with or without the Kerr term and its harmonic groups), more
    at smaller chunks, where the chunk's carrier-sized temporaries count most: 33.1
    and 34.0 at one and two nodes, and at most 34.4 (two nodes, ``n_to = 348``).
    This value, 36, is 1.05 times the largest; the mask diagnostic's node loop
    holds 32.0 and the absorber term 8.3.

    Any other `kind` is refused, so that a misspelt kind is not sized as a field
    grid.

    Parameters
    ----------
    n_to : int
        Samples of the fine (oversampled) time grid, positive.
    kind : {'field', 'envelope'}, optional
        The grid's kind, the problem's
        :attr:`~solprop.translate.problem.PropagationProblem.grid_kind`.

    Returns
    -------
    int
        ``8 * 12 * n_to + 16 * 3 * (n_to // 2 + 1)`` bytes on a field grid,
        ``16 * 18 * n_to`` on an envelope grid.

    Raises
    ------
    BackendError
        If `kind` is neither ``'field'`` nor ``'envelope'``.

    Examples
    --------
    >>> from solprop.backends.node_chunk import crystal_node_bytes
    >>> crystal_node_bytes(512)
    61488
    >>> crystal_node_bytes(512, "envelope")
    147456
    """
    if kind == "envelope":
        return 16 * 18 * n_to
    if kind != "field":
        msg = f"crystal_node_bytes takes kind 'field' or 'envelope', got {kind!r}"
        raise BackendError(msg)
    return 8 * 12 * n_to + 16 * 3 * (n_to // 2 + 1)


ChunkSource = Literal["default", "explicit", "forced"]
"""Where a plan's chunk came from: the default budget, an explicit one, or a chunk."""


@dataclass(frozen=True)
class NodeChunkPlan:
    """A backend's node chunk and what chose it, recorded as execution metadata.

    Attributes
    ----------
    chunk : int
        Nodes a response pass holds at once, between 1 and the transform's node count;
        one on a general modal guide, whose static matrices are a placeholder.
    budget : int
        The budget the chunk was planned within, bytes: the explicit one, or the
        problem's default (:func:`default_node_budget`).
    source : {'default', 'explicit', 'forced'}
        ``"default"`` without an explicit budget (the route's default budget),
        ``"explicit"`` with one, and ``"forced"`` for an exact chunk
        (:attr:`solprop.backends.session.ExecutionOptions.node_chunk`).
    requested : int or None
        The exact chunk asked for, before it was bounded by the node count; ``None``
        unless `source` is ``"forced"``. A general modal guide's route takes it in
        place of its own budgeted chunk.

    Examples
    --------
    >>> from solprop.backends.node_chunk import NodeChunkPlan
    >>> NodeChunkPlan(16, 2**26, "default").record()
    {'node_chunk': 16, 'node_budget': 67108864, 'node_chunk_source': 'default'}
    """

    chunk: int
    budget: int
    source: ChunkSource
    requested: int | None = None

    @property
    def automatic(self) -> bool:  # numpydoc ignore=RT01
        """Whether no budget or chunk was given, so a machine rule may apply.

        ``True`` when `source` is ``"default"``.
        """
        return self.source == "default"

    def record(self) -> dict[str, object]:
        """Return the plan as execution metadata, outside every identity.

        Returns
        -------
        dict
            ``node_chunk``, ``node_budget`` and ``node_chunk_source``.
        """
        return {
            "node_chunk": self.chunk,
            "node_budget": self.budget,
            "node_chunk_source": self.source,
        }


def default_node_budget(transform: Transform) -> int:
    """Return the node budget a problem takes when none is given.

    Parameters
    ----------
    transform : solprop.translate.modal.Transform
        The problem's transform.

    Returns
    -------
    int
        :data:`DEFAULT_SPATIAL_NODE_BUDGET` on a free-space transform (radial,
        Cartesian, line or planar), :data:`DEFAULT_NODE_BUDGET` otherwise.
    """
    return (
        DEFAULT_SPATIAL_NODE_BUDGET
        if transform.geometry is not None
        else DEFAULT_NODE_BUDGET
    )


def plan_node_chunk(
    problem: PropagationProblem, options: ExecutionOptions | None = None
) -> NodeChunkPlan:
    """Plan a problem's node chunk on the host rule, before anything is allocated.

    Parameters
    ----------
    problem : solprop.translate.problem.PropagationProblem
        The validated problem.
    options : solprop.backends.session.ExecutionOptions or None, optional
        The run's execution options; ``None`` for the defaults.

    Returns
    -------
    NodeChunkPlan
        The chunk, its budget and its source.

    Raises
    ------
    solprop.exceptions.BackendError
        If the budget cannot hold one node's buffers (one complete temporal column,
        or one planar transverse row, with every response's own; on a crystal route
        :func:`crystal_node_bytes`).

    Examples
    --------
    >>> from solprop.grid import EnvelopeGrid
    >>> from solprop.nonlinear.gnlse import problem_from
    >>> from solprop.pulses import SechPulse
    >>> from solprop.stepper import PIController
    >>> from solprop.translate.assembly import assemble
    >>> from solprop.backends.node_chunk import plan_node_chunk
    >>> grid = EnvelopeGrid.from_limits(0.01, 835e-9, (500e-9, 2e-6), 1e-12)
    >>> gnlse = problem_from([0.0, 0.0, -1.2e-26], omega_ref=grid.omega0, gamma=0.11)
    >>> start = SechPulse(wavelength=835e-9, width=1e-13, peak_power=1.0).build(grid)
    >>> problem, request = assemble(grid, gnlse.mode, [gnlse.kerr], start,
    ...                    controller=PIController(rtol=1e-8, atol=1e-14),
    ...                    save_planes=[0.01], dz_max=0.01, dz_init=1e-3,
    ...                    density=1.0, shock=False, prefactor_index=1.0)
    >>> plan_node_chunk(problem).chunk
    1
    """
    options = ExecutionOptions() if options is None else options
    transform = problem.transform
    explicit = options.budget
    budget = default_node_budget(transform) if explicit is None else explicit
    requested = options.chunk
    if requested is not None:
        chunk = (
            1
            if transform.modal_tables is not None
            else min(requested, transform.n_nodes)
        )
        return NodeChunkPlan(chunk, budget, "forced", requested)
    source: ChunkSource = "default" if explicit is None else "explicit"
    return NodeChunkPlan(_host_chunk(problem, budget), budget, source)


def _host_chunk(problem: PropagationProblem, budget: int) -> int:
    """Return the host rule's chunk within `budget`: the base chunk, then admissions.

    - ``budget``: node workspace budget, bytes, positive.
    """
    transform = problem.transform
    if transform.modal_tables is not None:
        # A general modal guide's static matrices are a checked placeholder of one
        # node; its route sizes its own chunk from the same budget.
        return 1
    n_pol = problem.shape[1]
    n_to = problem.grids.n_to
    if crystal_tables_of(problem.route) is not None:
        # The crystal pass's own buffers, three components wide; the route admits no
        # response with buffers of its own.
        chunk = _crystal_chunk(transform.n_nodes, n_to, problem.grid_kind, budget)
        if chunk is None:
            per_node = crystal_node_bytes(n_to, problem.grid_kind)
            msg = (
                f"the {route_name(problem.route)} route's node_budget of {budget} B "
                f"cannot hold one node's fine-grid buffers, {per_node} B"
            )
            raise BackendError(msg)
        return chunk
    responses = problem.responses
    chunk = _base_chunk(transform, n_pol, n_to, budget)
    if responses.envelope_plasma is not None:
        chunk = _envelope_chunk(chunk, transform, n_pol, n_to, budget)
    chunk = _raman_chunk(chunk, transform, responses, n_pol, n_to, budget)
    chunk = _dispersive_chunk(chunk, transform, responses, n_pol, n_to, budget)
    chunk = _held_current_chunk(chunk, transform, responses, n_pol, n_to, budget)
    return _balanced_chunk(chunk, transform)


def crystal_planned_chunk(
    n_nodes: int,
    n_to: int,
    kind: GridKind = "field",
    options: ExecutionOptions | None = None,
    *,
    spatial: bool = True,
) -> int | None:
    """Return the crystal route's host chunk from the grid's counts, before translation.

    The chunk :func:`plan_node_chunk` plans for a crystal problem of these counts,
    without the problem: the crystal route's nodes are its transverse columns, its
    transforms (a plane wave, a line or a Cartesian plane) group them in rows of
    one, and its pass admits no response with buffers of its own, so the plan
    depends on the counts and the options alone. The driver's memory check counts
    native's node rows at this chunk before it translates anything.

    Parameters
    ----------
    n_nodes : int
        The transform's nodes, the transverse columns: 1 on the plane wave, ``n_x``
        on a line, ``n_x * n_y`` on a Cartesian plane.
    n_to : int
        Samples of the fine time grid, positive.
    kind : {'field', 'envelope'}, optional
        The grid's kind, as :func:`crystal_node_bytes` takes it.
    options : solprop.backends.session.ExecutionOptions or None, optional
        The run's execution options; ``None`` for the defaults.
    spatial : bool, optional
        Whether the transform is a free-space one (a line or a Cartesian plane),
        whose default budget is :data:`DEFAULT_SPATIAL_NODE_BUDGET`; the plane
        wave's is :data:`DEFAULT_NODE_BUDGET`.

    Returns
    -------
    int or None
        The chunk, between 1 and `n_nodes`: a forced chunk bounded by the node
        count, otherwise the most nodes the budget holds, spread evenly over the
        passes they need. ``None`` where the budget cannot hold one node, which
        :func:`plan_node_chunk` refuses.

    Examples
    --------
    >>> from solprop.backends.node_chunk import crystal_planned_chunk
    >>> crystal_planned_chunk(4096, 4096)  # two passes of the default 1 GiB
    2048
    >>> crystal_planned_chunk(64, 512)
    64
    """
    options = ExecutionOptions() if options is None else options
    requested = options.chunk
    if requested is not None:
        return min(requested, n_nodes)
    budget = options.budget
    if budget is None:
        budget = DEFAULT_SPATIAL_NODE_BUDGET if spatial else DEFAULT_NODE_BUDGET
    return _crystal_chunk(n_nodes, n_to, kind, budget)


def _crystal_chunk(n_nodes: int, n_to: int, kind: GridKind, budget: int) -> int | None:
    """Return the crystal pass's chunk within `budget`, or ``None`` below one node.

    The most nodes of :func:`crystal_node_bytes` the budget holds, spread evenly over
    the passes they need (:func:`_balanced_chunk` on a transform whose rows are one
    node, as every crystal transform's are).
    """
    per_node = crystal_node_bytes(n_to, kind)
    if budget < per_node:
        return None
    chunk = min(n_nodes, budget // per_node)
    return chunk if chunk >= n_nodes else _even_chunk(n_nodes, chunk)


def _base_chunk(transform: Transform, n_pol: int, n_to: int, budget: int) -> int:
    """Return the chunk a node's temporal columns admit, before the responses.

    - ``budget``: node workspace budget, bytes.
    """
    geometry = transform.geometry
    if transform.mode_averaged:
        return 1
    if geometry is not None and _cartesian(transform):
        column_bytes = FREE_COLUMN_BUFFERS * 16 * n_pol * n_to
        if budget < column_bytes:
            name = "Cartesian" if geometry.kind == "free" else "planar"
            msg = f"{name} node_budget cannot hold one complete temporal column"
            raise BackendError(msg)
        return min(transform.n_nodes, budget // column_bytes)
    # A modal node's components are the transform's; a radial node's, the state's.
    components = n_pol if geometry is not None else transform.n_pol
    per_node = BUFFERS_PER_NODE * components * n_to * np.dtype(np.complex128).itemsize
    return int(min(transform.n_nodes, max(1, budget // per_node)))


def _cartesian(transform: Transform) -> bool:
    """Return whether the transform's nodes are Cartesian or planar columns."""
    return transform.geometry is not None and transform.geometry.kind in (
        "free",
        "slab",
    )


def _row_nodes(transform: Transform) -> int:
    """Return the physical nodes of one planar transverse row, one elsewhere.

    - Returns: ``n_x`` on the planar kind, else one.
    """
    geometry = transform.geometry
    return geometry.shape[0] if geometry is not None and geometry.kind == "slab" else 1


def _even_chunk(count: int, limit: int) -> int:
    """Return the smallest chunk that covers `count` items in as few passes as `limit`.

    - ``count``: items to cover (positive).
    - ``limit``: largest admitted chunk (positive).
    - Returns: ``ceil(count / ceil(count / limit))``, at most `limit` and `count`.
    """
    passes = -(-count // limit)
    return -(-count // passes)


def _balanced_chunk(chunk: int, transform: Transform) -> int:
    """Spread the nodes evenly over the passes the admitted chunk already needs.

    The budget admissions each take ``budget // per_node``, which can leave a
    last pass of a node or two: 33 RDW nodes under a limit of 32 ran a whole
    32-node pass and then a one-node tail on one thread, about 1.6 times the cost
    of one 33-node pass. The same number of passes of near-equal size (17 and 16)
    never exceeds the admitted chunk, so every budget still holds. A planar chunk
    of whole transverse rows stays whole rows; one shorter than a row is kept.
    """
    row_nodes = _row_nodes(transform)
    rows = transform.n_nodes // row_nodes
    rows_per_chunk, partial = divmod(chunk, row_nodes)
    if partial or rows_per_chunk >= rows:
        return chunk
    return _even_chunk(rows, rows_per_chunk) * row_nodes


def _envelope_chunk(
    chunk: int, transform: Transform, n_pol: int, n_to: int, budget: int
) -> int:
    """Admit envelope plasma's current streams and histories into the chunk.

    Modal projected arrays are accounted separately by the backends' ledgers, because
    they do not scale with the chunk.

    - ``budget``: node workspace budget in bytes.
    """
    components = transform.n_pol * n_pol
    free = _cartesian(transform)
    baseline = (FREE_COLUMN_BUFFERS if free else BUFFERS_PER_NODE) * 16 * components
    # Bound both host and device storage: two complex sources, up to six float
    # histories, per-sample angular status, and fixed256 scan totals/carries.
    # Cartesian chunks also own projected spectra and projection scratch.
    extra = 32 * components + 56 + (80 * components if free else 0)
    per_node = n_to * (baseline + extra) + 16 * ((n_to + 255) // 256) + 8
    if budget < per_node:
        raise BackendError("node_budget cannot hold one envelope plasma source history")
    return min(chunk, budget // per_node)


def _held_current_chunk(  # noqa: PLR0917 - called positionally
    chunk: int,
    transform: Transform,
    responses: CompiledResponses,
    n_pol: int,
    n_to: int,
    budget: int,
) -> int:
    """Admit complete held-current histories and their nodal transforms.

    Modal projected streams do not scale with the node chunk and belong to
    total-memory admission. The allowance here includes the largest nodal
    transform layout (radial), the band scan, Raman and dispersive buffers
    together, so a mixed response cannot consume the same budget twice.

    - ``budget``: node workspace budget, bytes.
    """
    if not responses.plasma_channels:
        return chunk
    spatial = transform.geometry is not None
    free = _cartesian(transform)
    components = transform.n_pol * n_pol
    baseline = FREE_COLUMN_BUFFERS if free else BUFFERS_PER_NODE
    planar = transform.geometry is not None and transform.geometry.kind == "slab"
    # J and its two products; three real FFT inputs and spectra; cropped nodal
    # output. Each complex FFT row is bounded by n_to complex values, including
    # the DC/Nyquist pair. The device band's three scalar and three component
    # histories bound the host layouts too; tiled prefixes need one total per
    # component per minimum-size tile. Channels reuse those histories.
    source_bytes = (
        components * n_to * (3 * 8 + (3 * 8 + 4 * 16 if spatial and not planar else 0))
    )
    histories = (
        (3 + 3 * components) * n_to * 8
        + components * math.ceil(n_to / 256) * 8
        + len(responses.plasma_channels) * 4 * 8
    )
    radial_projection = (
        transform.n_modes * transform.n_pol * 8 if spatial and not free else 0
    )
    raman = (3 * (48 * n_to + 16)) if responses.raman_terms else 0
    dispersive = dispersive_node_buffers(responses, spatial=free)
    per_node = (
        (baseline + dispersive) * components * n_to * 16
        + source_bytes
        + histories
        + radial_projection
        + raman
    )
    row_nodes = _row_nodes(transform)
    # A planar row contracts n_x physical nodes to n_p modal columns before its
    # temporal FFT. Charge the two projected sources and spectra, plus a shared
    # projection scratch, per modal column rather than per physical node.
    # This matters when a full row is the smallest possible chunk.
    projected_row = (
        transform.synthesis.shape[1]
        * components
        * (3 * n_to * 8 + 2 * (n_to // 2 + 1) * 16)
        if planar
        else 0
    )
    per_row = per_node * row_nodes + projected_row
    if budget < per_row:
        raise BackendError(
            "node_budget cannot hold one held plasma current history"
            " (one full transverse row for a planar grid)"
        )
    # Planar projection contracts complete x rows. Admit the rounded row here,
    # before a backend would otherwise have to increase a sub-row allocation.
    return min(max(1, chunk // row_nodes), budget // per_row) * row_nodes


def _raman_chunk(  # noqa: PLR0917 - called positionally
    chunk: int,
    transform: Transform,
    responses: CompiledResponses,
    n_pol: int,
    n_to: int,
    budget: int,
) -> int:
    """Admit complete Raman histories, including combined envelope plasma storage.

    - ``budget``: node workspace budget in bytes.
    """
    if not responses.raman_terms:
        return chunk
    components = transform.n_pol * n_pol
    drives = (
        3
        if components == 2
        and any(np.any(term.tensor_weights[:, 1]) for term in responses.raman_terms)
        else 1
    )
    free = _cartesian(transform)
    # Cartesian admission already reserves three complex-equivalent Raman rows
    # per component. Replace that allowance by the selected real drive layout.
    baseline = (17 if free else 3) * 16 * components * n_to
    extra = (48 * n_to + 16) * drives
    if responses.envelope_plasma is not None:
        extra += n_to * (32 * components + 56 + (80 * components if free else 0))
        extra += 16 * ((n_to + 255) // 256) + 8
    per_node = baseline + extra
    if budget < per_node:
        raise BackendError("node_budget cannot hold one complete Raman node history")
    # Full and actual-width tail plans share these arrays. Opaque provider plan
    # storage and node-independent kernels appear separately in backend ledgers.
    return min(chunk, budget // per_node)


def dispersive_node_buffers(responses: CompiledResponses, *, spatial: bool) -> int:
    """Return the buffers per node and component SEP 6's dispersive response adds.

    On the fused node path a backend forms the response's products at the nodes:
    one node buffer beside other responses for the symmetric evaluator, which a lone
    one shares with the bare field, and two for the polynomial, whose cube and
    derivative products take them in turn. A Cartesian or planar column also holds
    its filtered fields and products in time and their spectra: two buffers per
    product, the symmetric evaluator's one (a mixture's under its mixture filter) and
    the polynomial's ``1 + 2 G`` for ``G`` groups of equal leg bound
    (:meth:`~solprop.translate.responses.DispersiveKerrTerms.groups`), and the planar
    nodes' one or two besides.

    Parameters
    ----------
    responses : solprop.translate.responses.CompiledResponses
        The compiled responses, with or without the dispersive leaf.
    spatial : bool
        Whether the route's nodes are Cartesian or planar columns.

    Returns
    -------
    int
        Complex-equivalent buffers per node and component; zero without the leaf.
    """
    leaf = responses.dispersive_kerr
    if leaf is None:
        return 0
    symmetric = leaf.evaluator == "symmetric"
    alone = (
        set(responses.response_order) - {ResponseStage.ACCUMULATE}
        == {ResponseStage.DISPERSIVE_KERR}
        and responses.envelope_plasma is None
    )
    groups = len(leaf.groups())
    nodes = (0 if alone and groups == 1 else 1) if symmetric else 2
    if not spatial:
        return nodes
    products = groups if symmetric else 1 + 2 * groups
    return nodes + 2 * products


def _dispersive_chunk(  # noqa: PLR0917 - called positionally
    chunk: int,
    transform: Transform,
    responses: CompiledResponses,
    n_pol: int,
    n_to: int,
    budget: int,
) -> int:
    """Admit the dispersive response's node buffers into the chunk's budget.

    - ``budget``: node workspace budget in bytes.
    """
    if responses.dispersive_kerr is None:
        return chunk
    spatial = _cartesian(transform)
    components = transform.n_pol * n_pol
    baseline = FREE_COLUMN_BUFFERS if spatial else BUFFERS_PER_NODE
    extra = dispersive_node_buffers(responses, spatial=spatial)
    per_node = (baseline + extra) * components * n_to * 16
    if budget < per_node:
        raise BackendError(
            "node_budget cannot hold one node of the dispersive electronic response"
        )
    return min(chunk, budget // per_node)


def general_dispersive_buffers(leaf: DispersiveKerrTerms | None) -> int:
    """Return the buffers per node and component SEP 6's response adds to a chunk.

    The compiled general workspace holds, for each node of a chunk and each of its
    components, every filtered field's spectrum and time series and every product and
    its spectrum: two complex-equivalent buffers per field and two per product. The
    symmetric evaluator has one field and one product per region with a gas fill (a
    mixture's under its mixture filter); the polynomial two fields and two products per
    group of equal leg bound, and one cube per region
    (:meth:`~solprop.translate.responses.DispersiveKerrTerms.groups`).

    Parameters
    ----------
    leaf : solprop.translate.responses.DispersiveKerrTerms or None
        The route's dispersive channels, or ``None``.

    Returns
    -------
    int
        Complex-equivalent buffers per node and component; zero without the leaf.
    """
    if leaf is None:
        return 0
    groups = len(leaf.groups())
    if leaf.evaluator == "symmetric":
        fields = products = groups
    else:
        regions = 1 if leaf.regions is None else len(set(leaf.regions.tolist()))
        fields, products = 2 * groups, regions + 2 * groups
    return 2 * (fields + products)


def general_node_chunk(
    n_components: int,
    n_to: int,
    n_omega_fine: int,
    budget: int,
    *,
    dispersive: int = 0,
) -> int:
    """Return the nodes the general source may hold at once within a byte budget.

    The chunk bounds the space-domain work alone:
    :data:`BUFFERS_PER_GENERAL_NODE` complex buffers per node and component,
    :data:`PAIR_BUFFERS_PER_GENERAL_NODE` per node and component squared, and SEP 6's
    dispersive response's own (:func:`general_dispersive_buffers`), over the longer of
    the fine time axis and the fine spectrum. The maps, the reference and the dual are
    whole-problem allocations that no chunk shrinks
    (:func:`solprop.backends.numpy_ref.general_modal.general_memory`).

    Parameters
    ----------
    n_components : int
        Cartesian components of the local field, positive.
    n_to : int
        Fine time samples, positive.
    n_omega_fine : int
        Fine spectral bins, positive.
    budget : int
        Bytes the chunk buffers may occupy in total, positive.
    dispersive : int, optional
        The dispersive response's complex buffers per node and component; zero, the
        default, without one.

    Returns
    -------
    int
        The chunk size, at least one.

    Raises
    ------
    BackendError
        If the budget is not positive.

    Examples
    --------
    >>> from solprop.backends.node_chunk import general_node_chunk
    >>> general_node_chunk(3, 1024, 513, 64 * 2**20)
    136
    """
    if budget <= 0:
        msg = f"the general node budget must be positive, got {budget!r}"
        raise BackendError(msg)
    samples = max(n_to, n_omega_fine)
    columns = (BUFFERS_PER_GENERAL_NODE + dispersive) * n_components + (
        PAIR_BUFFERS_PER_GENERAL_NODE * n_components**2
    )
    per_node = columns * samples * np.dtype(np.complex128).itemsize
    return int(max(1, budget // per_node))


def general_planned_chunk(problem: PropagationProblem, plan: NodeChunkPlan) -> int:
    """Return the general route's node chunk under a backend's node-chunk plan.

    The route's own rule (:func:`general_node_chunk`) within the plan's budget -- the
    explicit one, or :data:`~solprop.backends.node_chunk.DEFAULT_NODE_BUDGET` raised
    to at least :data:`GENERAL_MIN_NODE_CHUNK` nodes -- or the plan's exact chunk when
    one was forced, bounded by the node count. Both compiled backends take it, so that
    they execute the same chunks.

    Parameters
    ----------
    problem : solprop.translate.problem.PropagationProblem
        A problem that carries ``transform.modal_tables``.
    plan : solprop.backends.node_chunk.NodeChunkPlan
        The backend's plan (:func:`solprop.backends.node_chunk.plan_node_chunk`).

    Returns
    -------
    int
        Nodes the general source holds at once, between one and the node count.
    """
    tables = problem.transform.modal_tables
    assert tables is not None
    nodes = int(tables.region_index.size)
    chunk = (
        plan.requested
        if plan.requested is not None
        else general_node_chunk(
            tables.n_components,
            problem.grids.n_to,
            int(tables.omega_fine.size),
            plan.budget,
            dispersive=general_dispersive_buffers(problem.responses.dispersive_kerr),
        )
    )
    if plan.source == "default":
        chunk = max(chunk, GENERAL_MIN_NODE_CHUNK)
    return min(chunk, nodes)
