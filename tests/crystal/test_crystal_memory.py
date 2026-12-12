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
    )
    assert memory.total == 273 * samples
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
