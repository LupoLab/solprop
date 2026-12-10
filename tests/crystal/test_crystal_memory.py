# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The memory model of a crystal run: the table of SEP 8 section 6.8 and the refusals.

The model is allocation arithmetic: per sample (one transverse column at one frequency)
a state of 32 B, tables of 48 B and an operator of 32 B, a stepper of a number of state
volumes, and the nonlinear scratch of section 6.8's pass.
"""

import numpy as np
import pytest

from runtime_types import unchecked
from solprop.crystal import CrystalMemory, crystal_memory
from solprop.exceptions import CrystalError

_MIB = 2**20
_GIB = 2**30

# SEP 8 section 6.8, the memory table: grid, then State, Tables, D, Stepper (about nine
# states), Nonlinear scratch padded and unpadded, each as (value, unit) as printed.
_SECTION_6_8_TABLE = [
    pytest.param(
        {"n_columns": 256, "n_omega": 2049, "transverse_axes": 1},
        {
            "state": (16, _MIB),
            "tables": (24, _MIB),
            "operator": (16, _MIB),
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
            "operator": (128, _MIB),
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
            "operator": (4, _GIB),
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
        operator=32 * samples,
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
