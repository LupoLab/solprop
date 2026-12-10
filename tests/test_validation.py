# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The shared refusals of plain argument conditions, in their one wording."""

import math

import numpy as np
import pytest

from runtime_types import unchecked
from solprop._validation import (
    choice,
    finite,
    first_non_finite,
    positive,
    real_array,
    real_finite,
    shape,
)
from solprop.exceptions import CrystalError, ModeError, PulseError, ToolsError


@pytest.mark.parametrize("value", [2, 2.5, np.float64(3.0), True])
def test_positive_returns_the_number_as_a_float(value):
    result = positive(value, "width", ToolsError)
    assert type(result) is float
    assert result == float(value)


@pytest.mark.parametrize("value", [0.0, -1.0, math.nan, math.inf, "1.0", b"1"])
def test_positive_refuses_by_name_in_the_callers_class(value):
    # A string reaches the check only past the annotation, as in production.
    with pytest.raises(ToolsError, match=r"width must be finite and positive, got "):
        unchecked(positive)(value, "width", ToolsError)


def test_positive_carries_the_parameter_and_can_refuse_a_boolean():
    with pytest.raises(PulseError, match="energy must be finite and positive") as hit:
        positive(-1.0, "energy", PulseError, parameter="energy")
    assert hit.value.parameter == "energy"
    with pytest.raises(ModeError, match="cut must be finite and positive, got True"):
        positive(True, "cut", ModeError, reject_bool=True)


def test_finite_returns_a_float_and_refuses_what_is_not_finite():
    assert finite(-2, "z", ToolsError) == -2.0
    for value in (math.nan, -math.inf, "0"):
        with pytest.raises(ToolsError, match="z must be finite, got "):
            unchecked(finite)(value, "z", ToolsError)


def test_choice_lists_every_allowed_value():
    choice("b", "kind", ("a", "b"), ToolsError)
    with pytest.raises(ToolsError, match="kind must be 'a', 'b' or 'c', got 'd'"):
        choice("d", "kind", ("a", "b", "c"), ToolsError)
    with pytest.raises(ToolsError, match="kind must be 'a', got 'd'"):
        choice("d", "kind", ("a",), ToolsError)


def test_shape_refuses_another_shape():
    shape((2, 3), (2, 3), "table", ModeError)
    expected = r"table must have shape \(2, 3\), got \(3, 2\)"
    with pytest.raises(ModeError, match=expected):
        shape((3, 2), (2, 3), "table", ModeError)


@pytest.mark.parametrize(
    "value", [np.array([1.0, 2j]), [1 + 0j], np.array(["1.0"]), np.array([None])]
)
def test_real_array_refuses_complex_and_non_numeric_values_by_name(value):
    # Never truncated to the real part, never parsed.
    with pytest.raises(CrystalError, match=r"^d must be real, got an array of dtype "):
        unchecked(real_array)(value, "d", CrystalError)


def test_real_array_converts_booleans_and_integers_to_float64():
    for value in (np.array([True, False]), [1, 2], np.int32(3)):
        result = real_array(value, "d", CrystalError)
        assert result.dtype == np.float64
        assert np.array_equal(result, np.asarray(value, dtype=np.float64))


def test_real_finite_names_the_first_non_finite_entry_by_its_index():
    values = np.zeros((2, 3))
    values[1, 2], values[1, 0] = np.inf, np.nan
    with pytest.raises(
        ToolsError, match=r"^v must be finite, got nan at index \(1, 0\)$"
    ):
        real_finite(values, "v", ToolsError)
    with pytest.raises(ToolsError, match=r"^v must be finite, got inf at index \(\)$"):
        real_finite(np.inf, "v", ToolsError)
    assert first_non_finite(np.ones(4)) is None


def test_real_finite_checks_the_shape_when_one_is_expected():
    assert real_finite([[1, 2]], "v", ToolsError, expected=(1, 2)).shape == (1, 2)
    with pytest.raises(ToolsError, match=r"v must have shape \(3,\), got \(2,\)"):
        real_finite([1.0, 2.0], "v", ToolsError, expected=(3,))
