# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The crystal route's memory ledger and node chunk (SEP 8 section 6.8).

The reference backend names the crystal pass's buffers and the route's held tables in
its memory ledger, sizes the node chunk of a crystal problem by the pass's own
per-node buffers, and agrees with the design-time model
:func:`solprop.crystal.crystal_memory` where the two count the same allocation.
"""

import dataclasses
import functools
import gc
import math
import tracemalloc
import warnings
from typing import Literal

import numpy as np
import pytest

from backends import crystal_statistics_rows
from backends.crystal_cases import (
    FINE_LINE,
    GRID,
    KINDS,
    CrystalVariant,
    kerr_tables,
    make_crystal_problem,
    make_crystal_simulation,
    make_crystal_variant,
    make_envelope_crystal_problem,
    temporal_absorber,
)
from envelope_grids import twin_envelope_grid
from runtime_types import unchecked
from solprop.backends.memory import reference_base_memory
from solprop.backends.node_chunk import (
    FREE_COLUMN_BUFFERS,
    _even_chunk,
    crystal_node_bytes,
    crystal_planned_chunk,
    plan_node_chunk,
)
from solprop.backends.numpy_ref.backend import NumpyRefBackend
from solprop.backends.numpy_ref.crystal_pass import (
    CRYSTAL_LEDGER_ROWS,
    CrystalPass,
    crystal_ledger,
)
from solprop.backends.numpy_ref.passes.transforms import to_frequency
from solprop.backends.session import ExecutionOptions
from solprop.boundaries import absorber
from solprop.crystal import crystal_memory
from solprop.driver import Simulation, SimulationSettings
from solprop.driver.routes import crystal_memory as memory_route
from solprop.exceptions import BackendError, CrystalError, DriverError
from solprop.grid import EnvelopeGrid, FieldGrid, PlaneWaveGrid
from solprop.monitor import BoundaryWarning
from solprop.nonlinear.gnlse import problem_from
from solprop.pulses import SechPulse
from solprop.stepper import (
    DOPRI5,
    LowStorageRungeKutta,
    PIController,
    RungeKutta,
)
from solprop.stepper.schedule import FixedSchedule
from solprop.translate.assembly import assemble
from solprop.translate.routes import crystal_tables_of

ABSORBER = absorber(GRID, boundary_length=1e-2)
"""The builder grid's temporal absorber, in-stage under the default scheme."""

SLACK = 64 * 1024
"""Bytes of NumPy temporaries below a page that a peak may hold beyond the ledger:
the projection's einsum holds 26 KiB of casting buffers whatever the size, and the
chunk copies a few KiB (measured)."""

GENERIC_PASS_ROWS = (
    "fine_spectrum",
    "modal_time",
    "projected",
    "projected_coarse",
    "node_field",
    "node_polarisation",
    "transverse_scratch",
)
"""The free and modal passes' rows, which the crystal pass never allocates."""

STEPPER_ROWS = (
    "stages",
    "accumulator_solution",
    "accumulator_error",
    "register_accumulator",
    "register_stage",
    "propagators",
)
"""The march's own field-sized rows."""


def _ledger(problem, request, *, chunk: int | None = None) -> dict[str, int]:
    """The reference backend's ledger for a problem, at a forced chunk if given."""
    options = None if chunk is None else ExecutionOptions(node_chunk=chunk)
    backend = NumpyRefBackend(problem, request, options=options)
    try:
        return backend.memory_ledger()
    finally:
        backend.close()


def _state(problem) -> np.ndarray:
    """A random state on the mask, zero off it: what the pass is given."""
    tables = crystal_tables_of(problem.route)
    assert tables is not None
    rng = np.random.default_rng(8)
    values = rng.standard_normal(problem.shape) + 1j * rng.standard_normal(
        problem.shape
    )
    return np.where(tables.admitted[:, None, :], 1e8 * values, 0.0)


def _traced_evaluation(problem, chunk: int) -> int:
    """The traced peak of one stage's source and absorber term, in bytes.

    As the stage source calls them: the absorber term first, held beside the
    evaluation. The arguments are the caller's, built before tracing.
    """
    crystal_pass = CrystalPass(problem, node_chunk=chunk)
    state = _state(problem)
    prefactor = problem.responses.prefactor_constant
    assert prefactor is not None
    window, unit = np.ones(problem.shape[-1]), np.ones_like(state)

    def evaluate() -> None:
        crystal_pass.evaluate(
            state, prefactor, window, unit, crystal_pass.absorber_term(state)
        )

    evaluate()  # warm-up: the transform library's plan caches
    tracemalloc.start()
    try:
        base = tracemalloc.get_traced_memory()[0]
        evaluate()
        return tracemalloc.get_traced_memory()[1] - base
    finally:
        tracemalloc.stop()


@pytest.mark.parametrize("kind", KINDS)
def test_crystal_ledger_counts_what_is_allocated(kind):
    # SEP 8 section 6.8: the ledger's table, operator and prefactor rows are the held
    # arrays' bytes. Each is C-contiguous and owns its memory, so its nbytes is
    # resident memory: a zero-stride view or a view of another counted array would
    # be overstated. Per sample: 96 B of operator (the constant 32 and its expansion
    # coefficients 64) and 64 B of prefactor (the table's coefficients and the
    # compiled constant, two copies).
    problem, request = make_crystal_problem(kind)
    tables = crystal_tables_of(problem.route)
    assert tables is not None
    n_modes, _, n_omega = problem.shape
    samples = n_modes * n_omega
    ledger = _ledger(problem, request)

    table_arrays = (
        tables.field_map,
        tables.admitted,
        tables.q,
        tables.column_weight,
        tables.product_box,
        tables.d_lab,
        tables.spectral_rate,
        tables.transverse_rate,
    )
    linear, responses = problem.linear, problem.responses
    assert linear.phi_constant is not None
    assert linear.phi_coefficients is not None
    assert responses.prefactor is not None
    assert responses.prefactor_constant is not None
    operator = (linear.phi_constant, linear.phi_coefficients)
    prefactor = (responses.prefactor.coefficients, responses.prefactor_constant)
    counted = (*table_arrays, *operator, *prefactor)
    assert all(array.flags.c_contiguous for array in counted)
    for index, array in enumerate(counted):
        for other in counted[index + 1 :]:
            assert not np.shares_memory(array, other)

    assert ledger["crystal_tables"] == sum(array.nbytes for array in table_arrays)
    assert ledger["crystal_operator"] == sum(array.nbytes for array in operator)
    assert ledger["crystal_operator"] == 96 * samples
    assert ledger["crystal_prefactor"] == sum(array.nbytes for array in prefactor)
    assert ledger["crystal_prefactor"] == 64 * samples
    assert ledger["crystal_scratch"] == 48 * samples
    assert ledger["crystal_projection"] == 32 * samples
    chunk = plan_node_chunk(problem).chunk
    assert ledger["crystal_node_buffers"] == chunk * crystal_node_bytes(
        problem.grids.n_to
    )
    assert ledger["crystal_absorber"] == 0
    assert ledger["crystal_split_transient"] == 0
    # The crystal pass allocates none of the generic pass's buffers.
    assert all(ledger[name] == 0 for name in GENERIC_PASS_ROWS)
    assert ledger["state"] == 32 * samples


@pytest.mark.parametrize("kind", ["line", "cartesian"])
def test_crystal_ledger_matches_crystal_memory_where_it_applies(kind):
    # SEP 8 section 6.8's model against the build, unpadded (the pass pads no
    # transverse axis), with DOPRI5 recomputing its propagators: 7 stages, 2
    # accumulators and the propagator pair, 11 state volumes. Stated differences:
    # - tables: the model counts the field map alone (48 B per sample); the build also
    #   holds the mask M (1 B per sample), the per-column q, column weight, product
    #   box and transverse rate, the per-frequency spectral rate and the 3 x 6 tensor;
    # - operator: no difference; both count the constant D (32 B per sample) and its
    #   expansion coefficients (64 B per sample), 96 B per sample;
    # - prefactor: a row the model lacks, 64 B per sample (the table's coefficients
    #   and the compiled constant);
    # - the pass's projection (32 B per sample), node buffers and in-stage absorber
    #   term (32 B per sample when one acts): rows the model lacks.
    problem, request = make_crystal_problem(kind)
    tables = crystal_tables_of(problem.route)
    assert tables is not None
    n_modes, _, n_omega = problem.shape
    ledger = _ledger(problem, request)
    model = crystal_memory(
        n_columns=n_modes,
        n_omega=n_omega,
        transverse_axes=1 if kind == "line" else 2,
        padded=False,
        stepper_registers=11,
    )
    assert ledger["state"] == model.state
    assert sum(ledger[name] for name in STEPPER_ROWS) == model.stepper
    assert ledger["crystal_scratch"] == model.scratch
    assert ledger["crystal_tables"] - model.tables == sum(
        array.nbytes
        for array in (
            tables.admitted,
            tables.q,
            tables.column_weight,
            tables.product_box,
            tables.d_lab,
            tables.transverse_rate,
            tables.spectral_rate,
        )
    )
    assert ledger["crystal_operator"] == model.operator == 96 * n_modes * n_omega


def test_crystal_memory_has_no_plane_wave():
    # SEP 8 section 6.8: the model takes one or two transverse axes, so the plane wave
    # is not compared with it (its own refusal, past the annotation's check).
    with pytest.raises(CrystalError, match="transverse_axes must be 1 or 2, got 0"):
        unchecked(crystal_memory)(
            n_columns=1, n_omega=129, transverse_axes=0, padded=False
        )


@pytest.mark.parametrize("kind", KINDS)
def test_crystal_pass_peak_is_within_the_ledger(kind):
    # SEP 8 section 6.8: one stage's absorber term and evaluation at a chunk of four
    # nodes peak within the pass's rows, plus one state volume for the stage
    # derivative stage_output returns (the march's stage row holds it after), plus
    # SLACK. Measured on the builder's grids: 61880, 364408 and 2114272 B against
    # sums of 80064, 543168 and 2623680 B (ratios 0.77, 0.67, 0.81).
    problem, request = make_crystal_problem(kind, absorber=ABSORBER)
    n_modes, _, n_omega = problem.shape
    ledger = _ledger(problem, request, chunk=4)
    assert ledger["crystal_absorber"] == 32 * n_modes * n_omega
    rows = (
        "crystal_scratch",
        "crystal_node_buffers",
        "crystal_projection",
        "crystal_absorber",
    )
    bound = sum(ledger[name] for name in rows) + ledger["state"]
    peak = _traced_evaluation(problem, chunk=4)
    assert peak <= bound + SLACK, (peak, bound)


def test_crystal_pass_never_holds_a_fine_volume():
    # SEP 8 section 6.7: the pass's fine-grid arrays are node-chunk-sized. The node
    # phase is the source pass's polarisation, which holds the scratch and, per node
    # of a chunk, the fine-grid buffers; nothing else of the stage is live then. With
    # a chunk of 4 of the 128 nodes, its peak less the scratch is within four nodes'
    # buffers and SLACK, and that allowance is below one fine three-component volume.
    # Measured: the peak less the scratch, 199192 B, is 0.13 of the fine volume,
    # 1579008 B; the allowance, 311488 B, is 0.20 of it. A pass that takes all 128
    # nodes at once holds 6.3 MB beside the scratch and fails the first assertion.
    problem, request = make_crystal_problem("cartesian")
    n_modes = problem.shape[0]
    n_to = problem.grids.n_to
    scratch = _ledger(problem, request, chunk=4)["crystal_scratch"]
    crystal_pass = CrystalPass(problem, node_chunk=4)
    state = _state(problem)
    crystal_pass.polarisation(state)  # warm-up: the transform library's plan caches
    tracemalloc.start()
    try:
        base = tracemalloc.get_traced_memory()[0]
        crystal_pass.polarisation(state)
        peak = tracemalloc.get_traced_memory()[1] - base
    finally:
        tracemalloc.stop()
    allowance = 4 * crystal_node_bytes(n_to) + SLACK
    fine_volume = 16 * 3 * n_modes * (n_to // 2 + 1)
    assert peak - scratch <= allowance, (peak, scratch, allowance)
    assert allowance < fine_volume, (allowance, fine_volume)


@pytest.mark.parametrize("kind", ["plane_wave", "line"])
def test_crystal_node_bytes_bound_each_pass_per_node(kind):
    # SEP 8 section 6.8: crystal_node_bytes bounds what each node of a chunk adds to
    # the peak of either pass that takes nodes to the fine grid: the source pass
    # (above its 48 B per coarse sample of scratch) and the absorber term (above its
    # 33 B). Measured per node, at chunks of 1 and 16: the source pass 12.03 to 12.54
    # n_to reals, the absorber term 5.05 to 5.94, against 15 n_to reals and 48 B.
    problem, _ = make_crystal_problem(kind, absorber=ABSORBER)
    n_modes, _, n_omega = problem.shape
    samples = n_modes * n_omega
    state = _state(problem)
    for chunk in (1, 16):
        crystal_pass = CrystalPass(problem, node_chunk=chunk)
        crystal_pass.polarisation(state)  # warm-up
        crystal_pass.absorber_term(state)
        tracemalloc.start()
        try:
            base = tracemalloc.get_traced_memory()[0]
            crystal_pass.polarisation(state)
            source = tracemalloc.get_traced_memory()[1] - base
            tracemalloc.reset_peak()
            base = tracemalloc.get_traced_memory()[0]
            crystal_pass.absorber_term(state)
            term = tracemalloc.get_traced_memory()[1] - base
        finally:
            tracemalloc.stop()
        nodes = min(chunk, n_modes)
        limit = nodes * crystal_node_bytes(problem.grids.n_to)
        assert source - 48 * samples <= limit, (chunk, source)
        assert term - 33 * samples <= limit, (chunk, term)


def test_crystal_node_bytes_counts_three_components():
    # SEP 8 section 6.7: per node, the three field components, the core's six
    # products and the three polarisation components (12 n_to reals) and the
    # temporal transforms' three fine spectra.
    n_to = 512
    assert crystal_node_bytes(n_to) == 8 * 12 * n_to + 16 * 3 * (n_to // 2 + 1)


def test_plan_node_chunk_uses_three_components():
    # SEP 8 section 6.8: a crystal column is sized by the crystal pass's buffers, not
    # by the free route's inventory of two components. Under a budget of ten crystal
    # nodes the free rule would admit one.
    problem, _ = make_crystal_problem("cartesian")
    n_nodes = problem.transform.n_nodes
    n_to = problem.grids.n_to
    budget = 10 * crystal_node_bytes(n_to)
    free_rule = budget // (FREE_COLUMN_BUFFERS * 16 * problem.shape[1] * n_to)
    crystal_rule = _even_chunk(n_nodes, budget // crystal_node_bytes(n_to))
    assert free_rule != crystal_rule
    plan = plan_node_chunk(problem, ExecutionOptions(node_budget=budget))
    assert plan.chunk == crystal_rule
    assert plan_node_chunk(problem).chunk == n_nodes  # the default budget holds all
    refusal = "Cartesian crystal route's node_budget of 61487 B cannot hold one node"
    with pytest.raises(BackendError, match=refusal):
        plan_node_chunk(
            problem, ExecutionOptions(node_budget=crystal_node_bytes(n_to) - 1)
        )


def test_plane_wave_node_chunk_is_one():
    # SEP 8 section 6.8: the plane wave has one node.
    problem, _ = make_crystal_problem("plane_wave")
    assert plan_node_chunk(problem).chunk == 1


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize(
    "per_node", [None, 1, 3, 10, 10**6], ids=["default", "1", "3", "10", "all"]
)
def test_the_planned_chunk_is_the_plan_s_from_the_counts_alone(kind, per_node):
    # The memory check counts the node rows before translation, from the grid's
    # counts and the options: the chunk it reads is the plan's on the problem, under
    # the default budget, a budget of a few nodes and a forced chunk; below one
    # node it reads none, where the plan refuses.
    problem, _ = make_crystal_problem(kind)
    n_nodes, n_to = problem.transform.n_nodes, problem.grids.n_to
    spatial = kind != "plane_wave"
    budgets = (
        [ExecutionOptions()]
        if per_node is None
        else [
            ExecutionOptions(node_budget=per_node * crystal_node_bytes(n_to)),
            ExecutionOptions(node_chunk=per_node),
        ]
    )
    for options in budgets:
        planned = crystal_planned_chunk(
            n_nodes, n_to, "field", options, spatial=spatial
        )
        assert planned == plan_node_chunk(problem, options).chunk
    short = ExecutionOptions(node_budget=crystal_node_bytes(n_to) - 1)
    assert crystal_planned_chunk(n_nodes, n_to, options=short, spatial=spatial) is None
    with pytest.raises(BackendError, match="cannot hold one node"):
        plan_node_chunk(problem, short)


def test_ledger_rows_are_named_on_every_route():
    # The ledger names every buffer on every route: a route that is not a crystal's
    # holds every crystal row at zero.
    grid = EnvelopeGrid.from_limits(0.01, 835e-9, (500e-9, 2e-6), 1e-12)
    gnlse = problem_from([0.0, 0.0, -1.2e-26], omega_ref=grid.omega0, gamma=0.11)
    start = SechPulse(wavelength=835e-9, width=1e-13, peak_power=1.0).build(grid)
    problem, request = assemble(
        grid,
        gnlse.mode,
        [gnlse.kerr],
        start,
        controller=PIController(rtol=1e-8, atol=1e-14),
        save_planes=[0.01],
        dz_max=0.01,
        dz_init=1e-3,
        density=1.0,
        shock=False,
        prefactor_index=1.0,
    )
    ledger = _ledger(problem, request)
    assert all(ledger[name] == 0 for name in CRYSTAL_LEDGER_ROWS)
    assert crystal_ledger(problem, node_chunk=1, absorbing=False) == dict.fromkeys(
        CRYSTAL_LEDGER_ROWS, 0
    )
    # The generic rows stay this route's.
    base = reference_base_memory(
        problem,
        request.stepper,
        tabulating=True,
        embedded=False,
        noise=False,
        statistics_weight=0,
        spatial_absorber=0,
        node_chunk=1,
    )
    assert base["node_field"] > 0
    assert math.prod(problem.shape) * 16 == ledger["state"]


def _with_kerr(problem):
    """The problem with a Kerr coefficient in its tables (a test value, m^2/V^2)."""
    tables = crystal_tables_of(problem.route)
    assert tables is not None
    tables = kerr_tables(tables, 5e-22)
    return dataclasses.replace(
        problem, route=dataclasses.replace(problem.route, tables=tables)
    )


def _source_peak(problem, chunk: int) -> int:
    """The source pass's traced peak above its 48 B per sample of scratch, bytes."""
    n_modes, _, n_omega = problem.shape
    state = _state(problem)
    crystal_pass = CrystalPass(problem, node_chunk=chunk)
    crystal_pass.polarisation(state)  # warm-up
    tracemalloc.start()
    try:
        base = tracemalloc.get_traced_memory()[0]
        crystal_pass.polarisation(state)
        peak = tracemalloc.get_traced_memory()[1] - base
    finally:
        tracemalloc.stop()
    return peak - 48 * n_modes * n_omega


@pytest.mark.parametrize("kind", ["plane_wave", "line"])
def test_crystal_node_bytes_bound_the_pass_with_kerr(kind):
    # SEP 8 sections 6.7 and 6.8: the Kerr term adds no transform and is added into
    # the polarisation once the quadratic core's products are freed, holding E.E and
    # one product (2 n_to reals) beside the field and the polarisation (6): 8 n_to
    # reals per node against the core's 12. So the pass's peak is the same with the
    # term as without it, crystal_node_bytes (whose value does not depend on the
    # term) still bounds it per node, and a run's node chunk is the same. Measured
    # per node, at chunks of 1 and 16, with and without the term alike: 13.08 n_to
    # reals on the plane wave (one node), 13.46 and 12.07 on the line, against 15.
    problem, _ = make_crystal_problem(kind)
    kerr = _with_kerr(problem)
    n_to = problem.grids.n_to
    for chunk in (1, 16):
        plain = _source_peak(problem, chunk)
        with_kerr = _source_peak(kerr, chunk)
        nodes = min(chunk, problem.shape[0])
        assert with_kerr <= nodes * crystal_node_bytes(n_to), (chunk, with_kerr)
        # 2 KiB for small objects; a cubic formed beside the polarisation and summed
        # into a new array (3 more n_to reals per node, 12 KiB here) fails it.
        assert with_kerr <= plain + 2048, (chunk, plain, with_kerr)
    budget = 3 * crystal_node_bytes(n_to)
    options = ExecutionOptions(node_budget=budget)
    assert plan_node_chunk(kerr, options) == plan_node_chunk(problem, options)


def test_node_bytes_refuse_an_unknown_kind():
    # Past the type hook, so that the refusal is the function's own, as in
    # production: a misspelt kind is not sized as a field grid.
    with pytest.raises(BackendError, match="got 'envlope'"):
        unchecked(crystal_node_bytes)(64, "envlope")


def test_field_node_bytes_unchanged():
    # SEP 8 section 6.8: a field grid's value, and so its runs' node chunks, are what
    # they were before the grid kind was an argument.
    for n_to in (64, 1000):
        expected = 8 * 12 * n_to + 16 * 3 * (n_to // 2 + 1)
        assert crystal_node_bytes(n_to) == expected
        assert crystal_node_bytes(n_to, "field") == expected


_ENVELOPE_N_TO = 4096


@functools.cache
def _envelope_line(terms: str, n_to: int | None = _ENVELOPE_N_TO):
    """A 16-node line on an envelope twin of the wide band, n_to = 4096 by default.

    `n_to` None takes the twin's own (348 on 174 samples).

    `terms`: "chi2" (no Kerr), "harmonics" (Kerr with its +/- 2 omega0 groups, as
    the band asks), "no_harmonics" (the same tables told to skip them). The temporal
    absorber is weak (1 cm), so the problem validates on 8 steps.
    """
    field = FieldGrid.from_limits(1e-4, 800e-9, (400e-9, 1000e-9), 1e-13, ffac=4.5)
    if n_to is None:
        grid = twin_envelope_grid(field, m=48)
    else:
        grid = twin_envelope_grid(field, m=48, n_t=128, n_to=n_to)
    launch = np.zeros((16, 2, grid.n_omega), complex)
    chi3 = None if terms == "chi2" else 1e-21
    problem, request = make_envelope_crystal_problem(
        "line", grid, launch, chi3=chi3, absorber=absorber(grid, boundary_length=1e-2)
    )
    if terms == "no_harmonics":
        tables = crystal_tables_of(problem.route)
        assert tables is not None and tables.kerr_harmonics is True
        tables = dataclasses.replace(tables, kerr_harmonics=False)
        problem = dataclasses.replace(
            problem, route=dataclasses.replace(problem.route, tables=tables)
        )
    return problem, request


def _peak(work) -> int:
    """The traced peak of `work()` above what was held when it started, bytes."""
    work()  # warm-up: the transform library's plan caches
    tracemalloc.start()
    try:
        base = tracemalloc.get_traced_memory()[0]
        work()
        return tracemalloc.get_traced_memory()[1] - base
    finally:
        tracemalloc.stop()


def _node_steps(crystal_pass, problem, state, chunk: int = 4):
    """The source pass's and the absorber term's steps on the first chunk of nodes."""
    rows = slice(0, chunk)
    scratch = crystal_pass._synthesise(state)  # pyright: ignore[reportPrivateUsage]
    temporal = crystal_pass._temporal_factor  # pyright: ignore[reportPrivateUsage]
    assert temporal is not None

    def source() -> None:
        polarisation = crystal_pass._node_polarisation(  # pyright: ignore[reportPrivateUsage]
            scratch, rows
        )
        to_frequency(polarisation, problem.grids.crop_index, kind="envelope")

    def timed() -> None:
        crystal_pass._timed_term(  # pyright: ignore[reportPrivateUsage]
            state[rows].copy(), temporal, None
        )

    return source, timed


def test_envelope_node_bytes_bound_the_measured_peak():
    # SEP 8 section 6.8: on an envelope grid every fine signal of the pass is complex.
    # crystal_node_bytes(n_to, "envelope") is set from the traced peak of one chunk of
    # 4 nodes at n_to = 4096: the source pass's node step (the field to the fine time
    # grid, the contraction, the Kerr term, the window and the forward transform),
    # which holds nothing at zero nodes (its scratch is the caller's). The bound is
    # at least the peak and at most 1.25 times it, with and without the Kerr term and
    # its harmonic groups; the absorber term's node step (the two branches' envelopes
    # in time) and the mask diagnostic's stay below it. Measured: 31.5 n_to reals per
    # node for every term set (31.0 per node beyond the first), against 36; the
    # absorber term's step 8.3. Smaller chunks hold more per node (test below).
    per_node = crystal_node_bytes(_ENVELOPE_N_TO, "envelope")
    assert per_node != crystal_node_bytes(_ENVELOPE_N_TO)
    measured = {}
    for terms in ("chi2", "harmonics", "no_harmonics"):
        problem, _ = _envelope_line(terms)
        assert problem.grid_kind == "envelope"
        assert problem.grids.n_to == _ENVELOPE_N_TO
        crystal_pass = CrystalPass(problem, node_chunk=4)
        state = _state(problem)
        source, timed = _node_steps(crystal_pass, problem, state)
        measured[terms] = _peak(source)
        assert _peak(timed) <= 4 * per_node, terms
    largest = max(measured.values())
    assert largest <= 4 * per_node <= 1.25 * largest, (measured, per_node)


@pytest.mark.parametrize("n_to", [None, _ENVELOPE_N_TO])
@pytest.mark.parametrize("chunk", [1, 2])
def test_envelope_node_bytes_bound_the_peak_at_small_chunks(chunk, n_to):
    # The per-node peak of the source pass's node step is larger at chunks of one
    # and two nodes than at four, where the chunk's fixed temporaries count most:
    # the bound must hold there too (Kerr with its groups, the largest term set).
    # Measured single-threaded, n_to reals per node: 33.1 (chunk 1) and 34.0 (chunk
    # 2) at n_to 4096, 33.8 and 34.4 on the twin's own n_to 348, against 36.
    problem, _ = _envelope_line("harmonics", n_to)
    n_fine = problem.grids.n_to
    assert problem.grid_kind == "envelope"
    assert n_fine == (348 if n_to is None else n_to)
    per_node = crystal_node_bytes(n_fine, "envelope")
    crystal_pass = CrystalPass(problem, node_chunk=chunk)
    source, _ = _node_steps(crystal_pass, problem, _state(problem), chunk)
    measured = _peak(source)
    assert measured <= chunk * per_node, measured / (16 * n_fine * chunk)


def test_envelope_ledger_and_chunk_take_the_grid_kind():
    # SEP 8 section 6.8: the ledger's node-buffer row and the node chunk's plan read
    # the envelope value on an envelope problem, so a budget of one field-grid node
    # holds no envelope node.
    problem, request = _envelope_line("chi2")
    per_node = crystal_node_bytes(_ENVELOPE_N_TO, "envelope")
    ledger = crystal_ledger(problem, node_chunk=4, absorbing=True)
    assert ledger["crystal_node_buffers"] == 4 * per_node
    budget = 5 * per_node
    plan = plan_node_chunk(problem, ExecutionOptions(node_budget=budget))
    assert plan.chunk == _even_chunk(16, 5)
    refusal = f"cannot hold one node's fine-grid buffers, {per_node} B"
    with pytest.raises(BackendError, match=refusal):
        plan_node_chunk(
            problem,
            ExecutionOptions(node_budget=crystal_node_bytes(_ENVELOPE_N_TO) + 1),
        )
    assert _ledger(problem, request, chunk=4)["crystal_node_buffers"] == 4 * per_node


SCHEMES = ("nonlinear", "split_step")
"""The temporal absorber's two schemes: in each stage, or after each accepted step."""

MARCHES = (
    pytest.param(RungeKutta(tableau=DOPRI5), id="dopri5"),
    pytest.param(LowStorageRungeKutta(), id="low-storage"),
)
"""The marches pinned, each on the variant's fixed schedule (the low-storage march
replays a prescribed one; the settings refuse it without): a seven-stage pair, whose
bound is the other's, and the low-storage march. The bound reads no schedule."""

PIN_CASES = [
    pytest.param(kind, scheme, *march.values, id=f"{kind}-{scheme}-{march.id}")
    for kind in ("line", "cartesian")
    for scheme in SCHEMES
    for march in MARCHES
]
"""The pinned runs: each march on the 64-column line and the 37 x 42 plane under
each scheme, each a driver run (medium)."""


def _driver_run(
    kind: str, scheme: Literal["nonlinear", "split_step"], integrator
) -> Simulation:
    """A driver-built numpy_ref run under a temporal absorber of `scheme`.

    The 64-column line's absorber variant, or the 37 x 42 plane (its launch is not
    the absorber's, so the absorber is given through the settings); `integrator`, on
    the variant's fixed schedule.
    """
    if kind == "line":
        case = CrystalVariant(
            "line", absorber="temporal", scheme=scheme, fine_line=True
        )
        simulation = make_crystal_simulation(case)
        changes: dict[str, object] = {}
    else:
        simulation = make_crystal_simulation(crystal_statistics_rows.fine_cartesian())
        assert isinstance(simulation.grid, FieldGrid)
        changes = {
            "absorber": temporal_absorber(simulation.grid),
            "absorber_scheme": scheme,
        }
    changes["integrator"] = integrator
    simulation.settings = dataclasses.replace(simulation.settings, **changes)
    return simulation


def _traced_run_peak(simulation: Simulation) -> int:
    """The traced peak of an untranslated simulation's run, bytes, from after its
    translation to its end.

    Traced from before the translation, so that the arrays it makes and keeps (the
    translated rows) are in the figure; the peak is reset once it is translated, so
    that the table build's tiles are not.
    """
    gc.collect()
    tracemalloc.start()
    try:
        simulation.translate()
        tracemalloc.reset_peak()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", BoundaryWarning)
            simulation.run(progress="none")
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


@pytest.mark.medium
@pytest.mark.parametrize(("kind", "scheme", "integrator"), PIN_CASES)
def test_the_check_s_bound_is_under_what_a_run_holds(kind, scheme, integrator):
    # The check must never refuse a run that would fit (SEP 8 section 6.8). Each row
    # of its numpy_ref run is at most the ledger rows it stands for, and its bound,
    # the translated rows and the march's, at most what a driver run holds at its
    # peak, traced from before its translation (the table build's tiles left out).
    simulation = _driver_run(kind, scheme, integrator)
    spec = simulation.crystal
    assert spec is not None
    memory = memory_route._construction_memory(  # pyright: ignore[reportPrivateUsage]
        spec.space, simulation.grid, simulation.settings
    )
    samples = memory.samples
    run = dict(memory.run)
    peak = _traced_run_peak(simulation)
    assert memory.bound <= peak, (memory.bound, peak)
    # The run writes to a plain MemoryOutput, whose block holds every kept plane from
    # the first to the end, beside the march: the bound and those planes are under
    # the peak too. (A file holds its plane while it is written, between steps, when
    # this backend's registers need not be held: not asserted for a file.)
    kept = memory_route._construction_memory(  # pyright: ignore[reportPrivateUsage]
        spec.space,
        simulation.grid,
        simulation.settings,
        simulation.run_request().observation.save_planes.size + 1,
    )
    assert kept.with_output <= peak, (kept.with_output, peak)
    ledger = _ledger(simulation.translate(), simulation.run_request())
    if isinstance(integrator, LowStorageRungeKutta):
        held = ledger["register_accumulator"] + ledger["register_stage"]
        assert run["stepper registers"] == 64 * samples <= held
    else:
        held = ledger["stages"] + ledger["accumulator_solution"]
        held += ledger["accumulator_error"] + ledger["state"]
        assert run["stepper registers"] == 32 * 9 * samples <= held
    assert run["scratch"] == 48 * samples <= ledger["crystal_scratch"]
    (nodes,) = (size for name, size in memory.run if name.startswith("node buffers"))
    assert nodes <= ledger["crystal_node_buffers"]
    assert memory.total == 273 * samples


@pytest.mark.medium
@pytest.mark.parametrize("kind", KINDS)
def test_the_split_s_transient_volumes_are_in_the_reference_s_ledger(kind):
    # SEP 8 section 6.8: under the split scheme the finish of each accepted step
    # holds, beside the masked state, the state in space and its transform back on
    # a line or a plane (two complex volumes, 64 B per sample), and on the plane wave
    # each branch's coarse time signal and its product with the absorber's factor
    # (2 x 2 x n_t float64 per column on this field grid). Each is at most the
    # split's traced peak, and the peak at most 2.25 times the row: the rest is the
    # transforms' own temporaries, about as much again (measured when written: the
    # row is 0.50 to 0.52 of the peak), so a third volume of the row's half held in
    # the split fails. The row is 0 in-stage and without an absorber.
    split, request = make_crystal_variant(
        CrystalVariant(kind, absorber="temporal", scheme="split_step")
    )
    n_modes, _, n_omega = split.shape
    samples = n_modes * n_omega
    expected = (
        2 * 2 * split.grids.n_t * 8 * n_modes if kind == "plane_wave" else 64 * samples
    )
    row = crystal_ledger(split, node_chunk=1, absorbing=False)[
        "crystal_split_transient"
    ]
    assert row == expected
    backend = NumpyRefBackend(split, request)
    try:
        assert backend.memory_ledger()["crystal_split_transient"] == expected
        workspace = backend._workspace  # pyright: ignore[reportPrivateUsage]
        masked = workspace.mask(np.array(split.initial.field0))
        rate = split.responses.temporal_absorber
        assert rate is not None
        workspace._split(masked, rate, 1e-6)  # pyright: ignore[reportPrivateUsage]  # warm-up
        tracemalloc.start()
        try:
            base = tracemalloc.get_traced_memory()[0]
            workspace._split(masked, rate, 1e-6)  # pyright: ignore[reportPrivateUsage]
            peak = tracemalloc.get_traced_memory()[1] - base
        finally:
            tracemalloc.stop()
    finally:
        backend.close()
    assert row <= peak <= 2 * row + row // 4, (row, peak)
    for scheme in ("nonlinear", None):
        variant = (
            CrystalVariant(kind)
            if scheme is None
            else CrystalVariant(kind, absorber="temporal", scheme=scheme)
        )
        problem, _ = make_crystal_variant(variant)
        ledger = crystal_ledger(problem, node_chunk=1, absorbing=False)
        assert ledger["crystal_split_transient"] == 0


def _check_settings(backend: str, integrator) -> SimulationSettings:
    """Settings the check reads, their backend and integrator named (test values).

    They keep no field, so that the check compares the bound alone: the output's
    plane beside it is tested with the driver's crystal runs.
    """
    return SimulationSettings(
        backend=backend,
        controller=PIController(rtol=1e-6, atol=0.0),
        integrator=integrator,
        schedule=FixedSchedule.uniform(0.0, 1e-4, 1e-5),
        fields="none",
    )


def _hold_native_nodes(monkeypatch, held: int | None) -> None:
    """Make the check count native's host pass at `held` nodes, or at the chunk.

    How many nodes native's per-thread node blocks hold follows the machine's threads
    and cache (``solprop_native``'s ``crystal_host_nodes``); the chunk is what its
    chunked pass holds, which these tests' figures assume unless they say otherwise.
    """
    monkeypatch.setattr(
        memory_route,
        "_native_host_nodes",
        lambda n_columns, grid, chunk: chunk if held is None else min(held, chunk),
    )


def test_the_check_refuses_by_the_backend_s_own_bound(monkeypatch):
    # On the 64-column line at 129 bins: numpy_ref's bound is 401 B per sample under
    # the low-storage march and 625 B under a seven-stage pair, with its pass's
    # twelve fine signals a node; native's 867 B and its node rows; each at the
    # line's chunk, all 64 nodes. A limit between two bounds refuses the larger, by
    # name, with its backend, its two largest rows and the part held once
    # translated, and admits the smaller; the limit is the host's.
    space, grid = FINE_LINE, GRID
    _hold_native_nodes(monkeypatch, None)
    samples = space.n_columns * grid.n_omega
    settings = {
        "low-storage": _check_settings("numpy_ref", LowStorageRungeKutta()),
        "numpy_ref": _check_settings("numpy_ref", RungeKutta()),
        "native": _check_settings("native", RungeKutta()),
    }
    bounds = {
        name: memory_route._held_memory(space, grid, given)  # pyright: ignore[reportPrivateUsage]
        for name, given in settings.items()
    }
    node = 3 * ((grid.n_to // 2 + 1) * 16 + 8 * grid.n_to) + 32 * grid.n_t
    signals = 12 * 8 * grid.n_to
    assert bounds == {
        "low-storage": 401 * samples + 64 * signals,
        "numpy_ref": 625 * samples + 64 * signals,
        "native": 867 * samples + 64 * node,
    }

    def check(name: str, limit: int) -> tuple[int | None, str]:
        monkeypatch.setattr(memory_route, "_memory_limit", lambda: limit)
        return memory_route._check_memory(space, grid, settings=settings[name])  # pyright: ignore[reportPrivateUsage]

    between = bounds["numpy_ref"]
    assert check("numpy_ref", between) == (between, "")
    with pytest.raises(DriverError) as refused:
        check("native", between)
    text = str(refused.value)
    for words in (
        f"the crystal run on backend='native' would hold at least 8.83 MiB "
        f"({bounds['native']} B)",
        f"64 columns x 129 frequency bins = {samples} samples",
        f"memory limit of 7.92 MiB ({between} B;",
        "the largest rows: march 480 B per sample (3.78 MiB), node buffers (64 "
        "nodes) (1.5 MiB)",
        f"Of it, 2.15 MiB ({273 * samples} B) is held once the run is translated",
        "it leaves out the transients, the transforms' plans, the statistics and "
        "the fields the output keeps",
    ):
        assert words in text, (words, text)
    between = bounds["low-storage"]
    assert check("low-storage", between) == (between, "")
    with pytest.raises(DriverError) as refused:
        check("numpy_ref", between)
    text = str(refused.value)
    for words in (
        f"backend='numpy_ref' would hold at least 7.92 MiB ({bounds['numpy_ref']} B)",
        "the largest rows: node buffers (64 nodes) (3 MiB), stepper registers 288 B "
        "per sample (2.27 MiB)",
        "it leaves out the transients, the transforms' plans, the statistics and "
        "the fields the output keeps",
    ):
        assert words in text, (words, text)


def test_native_s_bound_counts_the_mask_the_record_and_the_nodes_its_pass_holds(
    monkeypatch,
):
    # On the 64-column line native's bound is 867 B per sample and the node rows of
    # the nodes its pass holds, here all 64 (the chunked pass), with the column mask
    # (2 B) and the record's axial wavenumbers (16 B). A limit at 849 B per sample
    # and one node's rows, the bound without them, refuses the run by name with the
    # bound that counts them.
    space, grid = FINE_LINE, GRID
    _hold_native_nodes(monkeypatch, None)
    samples = space.n_columns * grid.n_omega
    node = 3 * ((grid.n_to // 2 + 1) * 16 + 8 * grid.n_to) + 32 * grid.n_t
    without = 849 * samples + node
    bound = 867 * samples + 64 * node
    settings = _check_settings("native", RungeKutta())
    assert memory_route._held_memory(space, grid, settings) == bound  # pyright: ignore[reportPrivateUsage]
    monkeypatch.setattr(memory_route, "_memory_limit", lambda: without)
    with pytest.raises(DriverError) as refused:
        memory_route._check_memory(space, grid, settings=settings)  # pyright: ignore[reportPrivateUsage]
    text = str(refused.value)
    assert text.startswith(
        f"the crystal run on backend='native' would hold at least 8.83 MiB ({bound} B)"
    ), text
    assert f"memory limit of 6.72 MiB ({without} B;" in text


def test_the_check_names_a_backend_left_at_auto_and_the_reference_s_bound(monkeypatch):
    # Left at "auto" (resolved to native, forced here), the refusal names the
    # backend as given, what it resolves to, and as a remedy the reference with its
    # own bound (625 B per sample and its pass's node buffers on the 64-column
    # line), which a user who named no backend can choose; native's bound is the one
    # compared.
    monkeypatch.setattr(
        "solprop.driver.settings.resolve_name",
        lambda name="auto": "native" if name == "auto" else name,
    )
    space, grid = FINE_LINE, GRID
    _hold_native_nodes(monkeypatch, None)
    samples = space.n_columns * grid.n_omega
    auto = _check_settings("auto", RungeKutta())
    assert auto.backend == "native"
    assert not auto.backend_named
    native = memory_route._held_memory(space, grid, auto)  # pyright: ignore[reportPrivateUsage]
    assert native == memory_route._held_memory(  # pyright: ignore[reportPrivateUsage]
        space, grid, _check_settings("native", RungeKutta())
    )
    limit = 625 * samples + 64 * 12 * 8 * grid.n_to
    monkeypatch.setattr(memory_route, "_memory_limit", lambda: limit)
    with pytest.raises(DriverError) as refused:
        memory_route._check_memory(space, grid, settings=auto)  # pyright: ignore[reportPrivateUsage]
    text = str(refused.value)
    assert text.startswith(
        "the crystal run on backend='auto', which resolves to native, would hold at "
        f"least 8.83 MiB ({native} B)"
    ), text
    assert text.endswith(
        "use fewer transverse columns or frequency bins; or give "
        f"SimulationSettings(backend='numpy_ref'), whose bound is 7.92 MiB ({limit} B)"
    ), text


def test_the_reference_is_offered_only_where_its_bound_fits(monkeypatch):
    # Left at "auto", the reference is named as a remedy only where its bound is
    # under the limit: with native's pass at 4 nodes its bound, 7.42 MiB on the
    # 64-column line, is below the reference's 7.92 MiB, so a limit just under
    # native's offers no reference; native counted at the line's chunk, 8.83 MiB,
    # refused at the reference's own bound, offers it.
    monkeypatch.setattr(
        "solprop.driver.settings.resolve_name",
        lambda name="auto": "native" if name == "auto" else name,
    )
    space, grid = FINE_LINE, GRID
    auto = _check_settings("auto", RungeKutta())
    reference = memory_route._held_memory(  # pyright: ignore[reportPrivateUsage]
        space, grid, _check_settings("numpy_ref", RungeKutta())
    )
    for held, offered in ((4, False), (None, True)):
        _hold_native_nodes(monkeypatch, held)
        native = memory_route._held_memory(space, grid, auto)  # pyright: ignore[reportPrivateUsage]
        limit = reference if offered else native - 1
        assert native > limit
        assert (reference <= limit) is offered
        monkeypatch.setattr(memory_route, "_memory_limit", lambda limit=limit: limit)
        with pytest.raises(DriverError) as refused:
            memory_route._check_memory(space, grid, settings=auto)  # pyright: ignore[reportPrivateUsage]
        text = str(refused.value)
        assert ("SimulationSettings(backend='numpy_ref')" in text) is offered, text
        assert text.endswith("use fewer transverse columns or frequency bins") is (
            not offered
        ), text


def test_a_node_s_row_is_named_whole_in_the_refusal(monkeypatch):
    # On the plane wave (one column, 129 samples, a chunk of its one node) native's
    # node buffers, 24624 B, are the second largest row after the march (480 x 129
    # B): named by their size and node count, not per sample.
    space = PlaneWaveGrid()
    settings = _check_settings("native", RungeKutta())
    monkeypatch.setattr(memory_route, "_memory_limit", lambda: 1)
    with pytest.raises(DriverError) as refused:
        memory_route._check_memory(space, GRID, settings=settings)  # pyright: ignore[reportPrivateUsage]
    assert (
        "the largest rows: march 480 B per sample (60.5 KiB), node buffers (1 node) "
        "(24 KiB)"
    ) in str(refused.value)


def test_a_device_build_s_check_counts_the_host_s_part_alone(monkeypatch):
    # On a device build native's march is in the device's memory: the host's bound
    # is the translated rows and the record's axial wavenumbers, compared with the
    # host's limit alone, and the refusal says the device's own check counts the
    # rest.
    monkeypatch.setattr(memory_route, "_device_build", lambda name: name == "native")
    space, grid = FINE_LINE, GRID
    settings = _check_settings("native", RungeKutta())
    held = memory_route._held_memory(space, grid, settings)  # pyright: ignore[reportPrivateUsage]
    samples = space.n_columns * grid.n_omega
    assert held == 289 * samples
    monkeypatch.setattr(memory_route, "_memory_limit", lambda: held - 1)
    with pytest.raises(DriverError, match="counts the host's part alone") as refused:
        memory_route._check_memory(space, grid, settings=settings)  # pyright: ignore[reportPrivateUsage]
    text = str(refused.value)
    assert f"({held} B)" in text
    assert (
        f"({273 * samples} B) is held once the run is translated and the rest by "
        "the run's record. The figure"
    ) in text
