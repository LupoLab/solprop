# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The memory model of a crystal run: the table of SEP 8 section 6.8 and the refusals.

The model is allocation arithmetic: per sample (one transverse column at one frequency)
a state of 32 B, tables of 48 B and an operator of 96 B, a stepper of a number of state
volumes, and the nonlinear scratch of section 6.8's pass. The construction estimate is
the same arithmetic on the arrays held between construction and the run; it is checked
against built simulations in ``tests/driver/test_crystal_simulation.py``.
"""

from typing import Any

import numpy as np
import pytest

from backends.crystal_cases import GRID, make_crystal_problem
from runtime_types import unchecked
from solprop.crystal import (
    ConstructionMemory,
    CrystalMemory,
    construction_memory,
    crystal_memory,
)
from solprop.exceptions import CrystalError
from solprop.stepper import DOPRI5, TSIT5, LowStorageRungeKutta, RungeKutta
from solprop.stepper.tableau import Tableau
from solprop.translate.problem import _walk_arrays

_MIB = 2**20
_GIB = 2**30

# SEP 8 section 6.8, the memory table: grid, then State, Tables, D (three states),
# Stepper (about nine states) and the unpadded Nonlinear scratch (1.5 states), each as
# (value, unit) as printed. D is 96 B per sample, the operator and the coefficient
# arrays stored beside it, which a built problem holds
# (test_crystal_memory_counts_the_operator_at_its_size); the model counted it at 32 B
# before. The padded scratch, which section 6.8 no longer prints, is the model's own
# arithmetic: three components of 16 B over 2 or 4 times the samples.
_SECTION_6_8_TABLE = [
    pytest.param(
        {"n_columns": 256, "n_omega": 2049, "transverse_axes": 1},
        {
            "state": (16, _MIB),
            "tables": (24, _MIB),
            "operator": (48, _MIB),
            "stepper": (144, _MIB),
            "scratch_padded": (48, _MIB),
            "scratch_unpadded": (24, _MIB),
        },
        id="line-256x2049",
    ),
    pytest.param(
        {"n_columns": 64 * 64, "n_omega": 1025, "transverse_axes": 2},
        {
            "state": (128, _MIB),
            "tables": (192, _MIB),
            "operator": (384, _MIB),
            "stepper": (1.1, _GIB),
            "scratch_padded": (768, _MIB),
            "scratch_unpadded": (192, _MIB),
        },
        id="cartesian-64x64x1025",
    ),
    pytest.param(
        {"n_columns": 256 * 256, "n_omega": 2049, "transverse_axes": 2},
        {
            "state": (4, _GIB),
            "tables": (6, _GIB),
            "operator": (12, _GIB),
            "stepper": (36, _GIB),
            "scratch_padded": (24, _GIB),
            "scratch_unpadded": (6, _GIB),
        },
        id="cartesian-256x256x2049",
    ),
]

# The table prints two significant figures (1.1 GiB for 1.126 GiB, 16 MiB for
# 16.008 MiB), so its rounding sets the tolerance: at most half a unit in the second
# figure, 0.05 relative at the worst (1.05 printed as 1.1). The largest departure of the
# model from the table is 2.4 % (the stepper of the small Cartesian grid).
_TABLE_ROUNDING = 0.05


@pytest.mark.parametrize("padded", [True, False])
@pytest.mark.parametrize(("grid", "table"), _SECTION_6_8_TABLE)
def test_memory_model_reproduces_the_table_of_section_6_8(grid, table, padded):
    # SEP 8 section 6.8, the memory table.
    memory = crystal_memory(**grid, padded=padded)
    scratch = table["scratch_padded" if padded else "scratch_unpadded"]
    for name, (printed, unit) in (
        ("state", table["state"]),
        ("tables", table["tables"]),
        ("operator", table["operator"]),
        ("stepper", table["stepper"]),
        ("scratch", scratch),
    ):
        assert getattr(memory, name) / unit == pytest.approx(
            printed, rel=_TABLE_ROUNDING, abs=0.0
        ), name


@pytest.mark.parametrize("transverse_axes", [1, 2])
@pytest.mark.parametrize("padded", [True, False])
def test_memory_model_counts_exact_bytes_per_sample(transverse_axes, padded):
    # SEP 8 section 6.8: two complex128 of state, six float64 of tables, the dense D,
    # a stepper of nine state volumes, and the scratch of the pass in state volumes.
    # Byte counts are exact integers, so equality is the contract.
    n_columns, n_omega = 3, 7  # odd, so a half state volume must still be exact
    samples = n_columns * n_omega
    memory = crystal_memory(
        n_columns=n_columns,
        n_omega=n_omega,
        transverse_axes=transverse_axes,
        padded=padded,
    )
    padded_volumes = {1: 3, 2: 6}[transverse_axes]
    expected = CrystalMemory(
        state=32 * samples,
        tables=48 * samples,
        operator=96 * samples,
        stepper=9 * 32 * samples,
        scratch=(padded_volumes * 32 * samples if padded else 3 * 16 * samples),
    )
    assert memory == expected
    for name in ("state", "tables", "operator", "stepper", "scratch"):
        assert type(getattr(memory, name)) is int, name
    assert memory.total == (
        memory.state + memory.tables + memory.operator + memory.stepper + memory.scratch
    )
    assert type(memory.total) is int


def test_memory_model_stepper_scales_with_its_registers():
    # SEP 8 section 6.8: "about nine state volumes" is an estimate, so the register
    # count is an argument; the stepper is that many state volumes, exactly.
    memory = crystal_memory(
        n_columns=4, n_omega=5, transverse_axes=1, padded=True, stepper_registers=4
    )
    assert memory.stepper == 4 * memory.state


def test_memory_model_accepts_numpy_integers_as_counts():
    # A grid size read from an array's shape or a NumPy scalar is an integer. The
    # import hook holds the annotation to int; production calls run unchecked.
    memory = unchecked(crystal_memory)(
        n_columns=np.int64(256), n_omega=np.int32(2049), transverse_axes=1, padded=True
    )
    assert memory.state == 32 * 256 * 2049
    assert type(memory.state) is int


@pytest.mark.parametrize("argument", ["n_columns", "n_omega", "stepper_registers"])
@pytest.mark.parametrize("value", [0, -3, 2.0, 2.5, True, "4", None])
def test_memory_model_refuses_a_count_that_is_not_a_positive_integer(argument, value):
    # SEP 8 section 6.8 counts samples and volumes: positive integers only, booleans
    # and floats included in the refusal, named with the value. Past the import hook,
    # which would refuse a float first, as production calls it.
    arguments = {
        "n_columns": 4,
        "n_omega": 5,
        "transverse_axes": 1,
        "padded": True,
        "stepper_registers": 9,
        argument: value,
    }
    with pytest.raises(CrystalError, match=rf"^{argument} must be a positive integer"):
        unchecked(crystal_memory)(**arguments)
    with pytest.raises(CrystalError, match=repr(value).replace(".", r"\.")):
        unchecked(crystal_memory)(**arguments)


@pytest.mark.parametrize("value", [0, 3, True, 1.0])
def test_memory_model_refuses_other_transverse_axes(value):
    # SEP 8 section 6.8 has a line (one transverse axis) and a Cartesian grid (two).
    with pytest.raises(CrystalError, match=r"^transverse_axes must be 1 or 2, got "):
        unchecked(crystal_memory)(
            n_columns=4, n_omega=5, transverse_axes=value, padded=True
        )


@pytest.mark.parametrize("value", [1, 0, "yes", None])
def test_memory_model_refuses_a_padding_flag_that_is_not_a_bool(value):
    with pytest.raises(CrystalError, match=r"^padded must be True or False, got "):
        unchecked(crystal_memory)(
            n_columns=4, n_omega=5, transverse_axes=1, padded=value
        )


def test_crystal_memory_counts_the_operator_at_its_size():
    # SEP 8 section 6.8: D is three state volumes, 96 B per sample: two complex128 of
    # the operator and four of the degree-1 coefficients stored beside it. Read off a
    # built line problem's operator arrays, independently of the model's constants.
    problem = make_crystal_problem("line").problem
    arrays = dict(_walk_arrays(problem, None))
    n_columns, _, n_omega = problem.initial.field0.shape
    held = sum(
        array.nbytes for name, array in arrays.items() if name.startswith("linear.")
    )
    memory = crystal_memory(
        n_columns=n_columns, n_omega=n_omega, transverse_axes=1, padded=False
    )
    # Exact bytes: the operator's per-sample arrays, plus its small vectors (the
    # interval's breakpoints and the like), which the model does not count.
    per_sample = (
        arrays["linear.phi_coefficients"].nbytes + arrays["linear.phi_constant"].nbytes
    )
    assert memory.operator == per_sample == 96 * n_columns * n_omega
    assert 0 <= held - per_sample < n_omega
    assert n_omega == GRID.n_omega


def test_construction_memory_rows_are_exact_per_sample_arithmetic():
    # The rows held at one time: the launch's branch tables (field map 48, mask 1,
    # roots 16) with the launch state (32); once translated, the field map and mask,
    # the operator (96), the prefactor (64), the launch state and the problem's copy of
    # it (32 each). The bound is the larger sum: 273 B per sample once translated.
    # With no integrator named, numpy_ref counts its fewest registers, the low-storage
    # march's two (64 B per sample), and the pass's scratch (48 B); without the fine
    # time samples, no node of its pass. The run's record holds the axial
    # wavenumbers (16 B) on every backend: 401 B per sample in all.
    n_columns, n_omega = 3, 7
    samples = n_columns * n_omega
    memory = construction_memory(n_columns=n_columns, n_omega=n_omega)
    assert memory == ConstructionMemory(
        samples=samples,
        construction=(("branch tables", 65 * samples), ("launch state", 32 * samples)),
        translated=(
            ("field map", 48 * samples),
            ("sample mask", 1 * samples),
            ("operator", 96 * samples),
            ("prefactor", 64 * samples),
            ("launch state", 32 * samples),
            ("initial field", 32 * samples),
        ),
        run=(("stepper registers", 64 * samples), ("scratch", 48 * samples)),
        record=(("record's axial wavenumbers", 16 * samples),),
    )
    assert memory.total == 273 * samples
    assert memory.bound == 401 * samples
    assert type(memory.total) is int
    assert memory.held[:2] == (("operator", 96 * samples), ("prefactor", 64 * samples))
    assert sorted(memory.held) == sorted(memory.translated)


@pytest.mark.parametrize("argument", ["n_columns", "n_omega"])
@pytest.mark.parametrize("value", [0, -3, 2.0, True, None])
def test_construction_memory_refuses_a_count_that_is_not_a_positive_integer(
    argument, value
):
    arguments = {"n_columns": 4, "n_omega": 5, argument: value}
    with pytest.raises(CrystalError, match=rf"^{argument} must be a positive integer"):
        unchecked(construction_memory)(**arguments)


BOGACKI_SHAMPINE = Tableau(
    name="Bogacki-Shampine 3(2)",
    nodes=np.array([0.0, 1 / 2, 3 / 4, 1.0]),
    matrix=np.array(
        [
            [0.0, 0.0, 0.0, 0.0],
            [1 / 2, 0.0, 0.0, 0.0],
            [0.0, 3 / 4, 0.0, 0.0],
            [2 / 9, 1 / 3, 4 / 9, 0.0],
        ]
    ),
    solution_weights=np.array([2 / 9, 1 / 3, 4 / 9, 0.0]),
    error_weights=np.array([2 / 9 - 7 / 24, 1 / 3 - 1 / 4, 4 / 9 - 1 / 3, -1 / 8]),
    order=3,
    embedded_order=2,
    first_same_as_last=True,
)
"""A pair of four stages (Bogacki and Shampine 1989, doi:10.1016/0893-9659(89)90079-7):
fewer than DOPRI5's and TSIT5's seven."""

LINE_COLUMNS = 64
"""The 64-column line of the driver's tests."""

PLANE_COLUMNS = 37 * 42
"""The 37 x 42 plane of the native driver's fixture."""

N_OMEGA, N_T, N_TO = 129, 256, 512
"""The tests' field grid: its bins and its coarse and fine time samples."""


def _memory(n_columns: int = LINE_COLUMNS, **keywords: Any) -> ConstructionMemory:
    """:func:`construction_memory` at the tests' bins, with native's time samples."""
    times = {"n_t": N_T, "n_to": N_TO} if keywords.get("backend") == "native" else {}
    return construction_memory(
        n_columns=n_columns, n_omega=N_OMEGA, **times, **keywords
    )


@pytest.mark.parametrize("tableau", [DOPRI5, TSIT5])
def test_the_reference_s_bound_is_625_bytes_a_sample_at_seven_stages(tableau):
    # numpy_ref's Runge-Kutta trial, at its last stage's evaluation, holds the six
    # stages before it, the two accumulators and the stage input's combination, nine
    # state volumes of 32 B, beside the pass's scratch (48 B) and the record's axial
    # wavenumbers (16 B): 273 + 288 + 48 + 16.
    for columns in (LINE_COLUMNS, PLANE_COLUMNS):
        memory = _memory(columns, integrator=RungeKutta(tableau=tableau))
        samples = memory.samples
        assert memory.run == (
            ("stepper registers", 9 * 32 * samples),
            ("scratch", 48 * samples),
        )
        assert memory.bound == 625 * samples == memory.total + 352 * samples


def test_the_reference_s_bound_under_the_low_storage_march_is_401_bytes_a_sample():
    # Its accumulator and its stage register (64 B), the scratch (48 B) and the
    # record's axial wavenumbers (16 B) over 273.
    for columns in (LINE_COLUMNS, PLANE_COLUMNS):
        memory = _memory(columns, integrator=LowStorageRungeKutta())
        samples = memory.samples
        assert memory.run == (
            ("stepper registers", 64 * samples),
            ("scratch", 48 * samples),
        )
        assert memory.bound == 401 * samples


@pytest.mark.parametrize(("kind", "value"), [("field", 8), ("envelope", 16)])
def test_the_reference_s_pass_holds_twelve_fine_signals_a_node_of_its_chunk(
    kind, value
):
    # Given the fine time samples, numpy_ref's run rows add its pass's node buffers
    # at the chunk: the three field components, the six products and the three
    # polarisation components it holds per node while it contracts, 12 n_to float64
    # on a field grid and complex128 on an envelope grid, where the carrier (n_to
    # complex128) is held too. Counted at the chunk given, once.
    for chunk in (1, 7):
        memory = _memory(
            integrator=RungeKutta(), n_t=N_T, n_to=N_TO, node_chunk=chunk, kind=kind
        )
        samples = memory.samples
        nodes = "1 node" if chunk == 1 else f"{chunk} nodes"
        carrier = (("carrier", 16 * N_TO),) if kind == "envelope" else ()
        assert memory.run == (
            ("stepper registers", 9 * 32 * samples),
            ("scratch", 48 * samples),
            (f"node buffers ({nodes})", chunk * 12 * value * N_TO),
            *carrier,
        )
        assert memory.bound == 625 * samples + chunk * 12 * value * N_TO + sum(
            size for _, size in carrier
        )


def test_the_bound_takes_the_tableau_s_stage_count():
    # Four stages: 32 (4 + 2) + 48 = 240 B over 273 and the record's 16 on numpy_ref;
    # on native the
    # march's views, 32 (4 + 8) = 384 B, with its scratch and tables.
    assert BOGACKI_SHAMPINE.n_stages == 4
    method = RungeKutta(tableau=BOGACKI_SHAMPINE)
    reference = _memory(integrator=method)
    samples = reference.samples
    assert dict(reference.run) == {
        "stepper registers": 32 * 6 * samples,
        "scratch": 48 * samples,
    }
    assert reference.bound == (273 + 32 * 6 + 48 + 16) * samples
    native = _memory(backend="native", integrator=method)
    assert dict(native.run)["march"] == 32 * 12 * samples


def _node_terms(n_t: int = N_T, n_to: int = N_TO) -> int:
    """One node of native's pass buffers and monitor rows, bytes: the three
    components' one-sided fine spectra (complex128) and fine signals (float64), and
    the two branches' coarse complex rows."""
    return 3 * ((n_to // 2 + 1) * 16 + 8 * n_to) + 2 * 16 * n_t


@pytest.mark.parametrize("tableau", [DOPRI5, TSIT5])
def test_native_s_bound_is_867_bytes_a_sample_and_the_node_rows_of_its_chunk(
    tableau,
):
    # Native's views, held whole from setup: the march (seven stages and eight state
    # volumes: the state, the advanced state, two accumulators, the weighted
    # residual, the recycled stage, the whole-step propagator and D), 480 B; the
    # scratch, 48 B; the field map, 48 B; the column mask, 2 B; and the node buffers
    # and monitor rows of its chunk, one node by default. Beside them the record's
    # axial wavenumbers, 16 B: 273 + 480 + 48 + 48 + 2 + 16.
    for columns in (LINE_COLUMNS, PLANE_COLUMNS):
        memory = _memory(
            columns, backend="native", integrator=RungeKutta(tableau=tableau)
        )
        samples = memory.samples
        assert memory.run == (
            ("march", 480 * samples),
            ("scratch", 48 * samples),
            ("tables", 48 * samples),
            ("column mask", 2 * samples),
            ("node buffers (1 node)", 3 * (257 * 16 + 8 * 512)),
            ("node monitor rows (1 node)", 32 * 256),
        )
        assert memory.bound == 867 * samples + _node_terms()
    # The line's figure at one node and at its whole chunk of 64 nodes.
    line = _memory(backend="native", integrator=RungeKutta())
    assert line.bound == 867 * 8256 + 24624 + 8192 == 7_190_768
    whole = _memory(backend="native", integrator=RungeKutta(), node_chunk=64)
    assert dict(whole.run)["node buffers (64 nodes)"] == 64 * 24624
    assert dict(whole.run)["node monitor rows (64 nodes)"] == 64 * 8192
    assert whole.bound == 867 * 8256 + 64 * 32_816 == 9_258_176


@pytest.mark.parametrize(("blocks", "held"), [(1, "1 node"), (24, "24 nodes")])
def test_the_node_blocks_hold_fewer_node_buffers_than_the_chunk(blocks, held):
    # Per-thread node blocks: the buffers at the blocks' nodes, the monitor rows still
    # at the chunk's 64, and no other row changed.
    chunked = _memory(backend="native", integrator=RungeKutta(), node_chunk=64)
    memory = _memory(
        backend="native", integrator=RungeKutta(), node_chunk=64, block_nodes=blocks
    )
    assert memory.run[:4] == chunked.run[:4]
    assert memory.run[4:] == (
        (f"node buffers ({held})", blocks * 24624),
        ("node monitor rows (64 nodes)", 64 * 8192),
    )
    assert chunked.bound - memory.bound == (64 - blocks) * 24624


def test_the_native_low_storage_bound_is_515_bytes_a_sample_and_the_node_rows():
    # Native's low-storage march recomputing its flows: the state, its two registers
    # and D, 128 B; the scratch, 48 B; the field map, 48 B; the column mask, 2 B;
    # over the 273 translated and beside the record's 16 B; and the node buffers and
    # monitor rows of the chunk. Exact on the 37 x 42 plane.
    for columns in (LINE_COLUMNS, PLANE_COLUMNS):
        memory = _memory(columns, backend="native", integrator=LowStorageRungeKutta())
        samples = memory.samples
        assert memory.run == (
            ("march", 128 * samples),
            ("scratch", 48 * samples),
            ("tables", 48 * samples),
            ("column mask", 2 * samples),
            ("node buffers (1 node)", 3 * (257 * 16 + 8 * 512)),
            ("node monitor rows (1 node)", 32 * 256),
        )
        assert memory.bound == 515 * samples + _node_terms()
    plane = _memory(PLANE_COLUMNS, backend="native", integrator=LowStorageRungeKutta())
    assert plane.samples == 200_466
    assert plane.bound == 515 * 200_466 + 32_816 == 103_272_806


def test_the_native_low_storage_bound_is_547_tabulated():
    # The table of the crystal's constant operator, exp(h D / 2), one state volume
    # more: 160 B of march, 547 B per sample over the node rows.
    for columns in (LINE_COLUMNS, PLANE_COLUMNS):
        memory = _memory(
            columns,
            backend="native",
            integrator=LowStorageRungeKutta(),
            propagators=1,
        )
        samples = memory.samples
        assert dict(memory.run)["march"] == 160 * samples
        assert memory.bound == 547 * samples + _node_terms()
    plane = _memory(
        PLANE_COLUMNS,
        backend="native",
        integrator=LowStorageRungeKutta(),
        propagators=1,
    )
    assert plane.bound == 547 * 200_466 + 32_816 == 109_687_718


def test_no_integrator_counts_the_least_march_a_backend_runs():
    # Without an integrator each backend counts its least march, the low-storage one
    # with no table: numpy_ref's two registers, native's four volumes (515 B per
    # sample and one node), fewer than native's Runge-Kutta march of the fewest
    # stages an embedded pair has, two (32 x 10). A method without a tableau counts
    # the same as no integrator.
    reference = _memory()
    assert dict(reference.run)["stepper registers"] == 64 * reference.samples
    for integrator in (None, LowStorageRungeKutta()):
        native = _memory(backend="native", integrator=integrator)
        march = dict(native.run)["march"]
        assert march == 32 * 4 * native.samples < 32 * (2 + 8) * native.samples
        assert native.bound == 515 * native.samples + _node_terms()


def test_the_propagators_are_read_under_native_s_low_storage_march_alone():
    # A Runge-Kutta march's propagator is among its eight volumes, and numpy_ref
    # counts its registers alone: the count changes neither.
    cases: list[dict[str, Any]] = [
        {"backend": "native", "integrator": RungeKutta()},
        {"integrator": RungeKutta()},
        {"integrator": LowStorageRungeKutta()},
        {"backend": "native", "device": True, "integrator": LowStorageRungeKutta()},
    ]
    for arguments in cases:
        assert _memory(**arguments, propagators=2) == _memory(**arguments)


@pytest.mark.parametrize(
    "arguments",
    [
        {},
        {"integrator": RungeKutta()},
        {"integrator": LowStorageRungeKutta()},
        {"backend": "native", "integrator": RungeKutta(tableau=TSIT5)},
        {"backend": "native", "device": True},
    ],
)
def test_total_is_what_is_held_once_translated(arguments):
    # total, held, construction and translated keep their 273 B per sample whatever
    # the backend and its march: the march's rows are in run alone, and the record's
    # axial wavenumbers, 16 B per sample, in record on every backend and build.
    for columns in (LINE_COLUMNS, PLANE_COLUMNS):
        memory = _memory(columns, **arguments)
        bare = _memory(columns)
        assert memory.total == 273 * memory.samples
        assert (memory.held, memory.construction, memory.translated) == (
            bare.held,
            bare.construction,
            bare.translated,
        )
        assert memory.record == (("record's axial wavenumbers", 16 * memory.samples),)
        assert memory.bound == memory.total + sum(
            size for _, size in (*memory.run, *memory.record)
        )


def test_a_device_build_s_host_bound_is_the_translated_rows_and_the_record():
    # On a device native's march, column mask and node rows are in the device's
    # memory, which its own check counts at the chunk it chooses: the host's rows are
    # the translated ones and the record's axial wavenumbers, 289 B per sample, and
    # no time counts or chunk are needed.
    memory = construction_memory(
        n_columns=PLANE_COLUMNS,
        n_omega=N_OMEGA,
        backend="native",
        device=True,
        integrator=RungeKutta(),
    )
    assert memory.run == ()
    assert memory.total == 273 * memory.samples
    assert memory.bound == 289 * memory.samples
    chunked = construction_memory(
        n_columns=PLANE_COLUMNS,
        n_omega=N_OMEGA,
        backend="native",
        device=True,
        integrator=RungeKutta(),
        node_chunk=64,
    )
    assert chunked == memory


@pytest.mark.parametrize(
    ("arguments", "refusal"),
    [
        ({"backend": "auto"}, "backend must be 'numpy_ref' or 'native', got 'auto'"),
        ({"device": True}, "device must be False for backend 'numpy_ref'"),
        ({"device": 1}, "device must be True or False, got 1"),
        ({"backend": "native"}, "native's rows on a host build need n_t and n_to"),
        ({"backend": "native", "n_t": 256}, "native's rows on a host build need"),
        ({"n_t": 0}, "n_t must be a positive integer"),
        ({"n_to": 2.0}, "n_to must be a positive integer"),
        ({"propagators": -1}, "propagators must be a non-negative integer, got -1"),
        ({"propagators": True}, "propagators must be a non-negative integer"),
        ({"propagators": 1.0}, "propagators must be a non-negative integer"),
        ({"node_chunk": 0}, "node_chunk must be a positive integer, got 0"),
        ({"node_chunk": True}, "node_chunk must be a positive integer"),
        ({"node_chunk": 2.0}, "node_chunk must be a positive integer"),
        ({"kind": "modal"}, "kind must be 'field' or 'envelope', got 'modal'"),
        ({"block_nodes": 0}, "block_nodes must be a positive integer, got 0"),
        (
            {"node_chunk": 4, "block_nodes": 5},
            r"block_nodes must be at most node_chunk \(4\), .*, got 5$",
        ),
        (
            {"node_chunk": 4, "block_nodes": 2},
            "block_nodes is native's host pass's: given for backend 'numpy_ref'$",
        ),
        (
            {"backend": "native", "device": True, "node_chunk": 4, "block_nodes": 2},
            "block_nodes is native's host pass's: .* 'native' on a device build$",
        ),
        ({"output_planes": -1}, "output_planes must be a non-negative integer"),
        ({"output_planes": True}, "output_planes must be a non-negative integer"),
        ({"output_planes": 1.0}, "output_planes must be a non-negative integer"),
    ],
)
def test_construction_memory_refuses_what_it_cannot_count(arguments, refusal):
    with pytest.raises(CrystalError, match=f"^{refusal}"):
        unchecked(construction_memory)(n_columns=64, n_omega=N_OMEGA, **arguments)


def test_a_tableau_s_stage_count_is_read_as_a_count():
    # Read by attribute: a method whose tableau's count is not a positive integer is
    # refused, not counted.
    class _Tableau:
        n_stages = 0

    class _Method:
        tableau = _Tableau()

    with pytest.raises(CrystalError, match=r"^the tableau's n_stages must be"):
        construction_memory(n_columns=64, n_omega=N_OMEGA, integrator=_Method())


@pytest.mark.parametrize("planes", [0, 1, 9])
def test_the_output_s_fields_are_a_row_outside_the_bound(planes):
    # The fields an output holds, 32 B per sample a plane (the two branches,
    # complex128), are a row of their own beside the record: the bound, the march's
    # figure, is the same with or without them, and with_output adds them to it.
    samples = 64 * N_OMEGA
    without = construction_memory(
        n_columns=64, n_omega=N_OMEGA, integrator=RungeKutta()
    )
    memory = construction_memory(
        n_columns=64, n_omega=N_OMEGA, integrator=RungeKutta(), output_planes=planes
    )
    assert memory.bound == without.bound
    assert without.output == ()
    assert without.with_output == without.bound
    if planes == 0:
        assert memory.output == ()
    else:
        name = "output's field" if planes == 1 else f"output's fields ({planes} planes)"
        assert memory.output == ((name, 32 * planes * samples),)
    assert memory.with_output == memory.bound + 32 * planes * samples
