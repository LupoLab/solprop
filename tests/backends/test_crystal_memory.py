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
import math
import tracemalloc

import numpy as np
import pytest

from backends.crystal_cases import GRID, KINDS, make_crystal_problem
from runtime_types import unchecked
from solprop.backends.memory import reference_base_memory
from solprop.backends.node_chunk import (
    FREE_COLUMN_BUFFERS,
    _even_chunk,
    crystal_node_bytes,
    plan_node_chunk,
)
from solprop.backends.numpy_ref.backend import NumpyRefBackend
from solprop.backends.numpy_ref.crystal_pass import (
    CRYSTAL_LEDGER_ROWS,
    CrystalPass,
    crystal_ledger,
)
from solprop.backends.session import ExecutionOptions
from solprop.boundaries import absorber
from solprop.crystal import crystal_memory
from solprop.exceptions import BackendError, CrystalError
from solprop.grid import EnvelopeGrid
from solprop.nonlinear.gnlse import problem_from
from solprop.pulses import SechPulse
from solprop.stepper import PIController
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
    tables = dataclasses.replace(tables, chi3=5e-22)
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
