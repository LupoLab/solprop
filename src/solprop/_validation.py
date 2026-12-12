# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Refuse an argument by name, in one wording across the package.

:func:`positive`, :func:`finite`, :func:`choice`, :func:`shape`, :func:`real_array`
and :func:`real_finite` each take the value, the name the message gives it and the
exception class of the calling layer, so a refusal
reads the same wherever it is raised and is still the caller's own error. Bespoke
physics checks stay where they are; these are only the plain conditions that recur
everywhere. A warning, which cannot refuse, is attributed to the caller's line the same
way everywhere too: :data:`PACKAGE_FILES` is the ``skip_file_prefixes`` that steps out
of the package.

This module imports nothing from the rest of the package except the exception hierarchy,
so that any module may use it; of other packages only NumPy, for the array checks.
"""

import math
import numbers
from collections.abc import Sequence
from pathlib import Path
from typing import Final, TypeIs

import numpy as np
from numpy.typing import ArrayLike

from solprop.exceptions import ParameterPath, SolpropError

__all__ = [
    "PACKAGE_FILES",
    "choice",
    "finite",
    "finite_real",
    "first_non_finite",
    "is_real",
    "positive",
    "real_array",
    "real_finite",
    "shape",
]

PACKAGE_FILES: Final = (str(Path(__file__).resolve().parent),)
"""The package's own files, as ``skip_file_prefixes`` for :func:`warnings.warn`.

A warning raised several calls deep inside solprop -- through a constructor, a recipe,
a scan or the service -- skips every frame under the package root, so that it names the
caller's line; no fixed ``stacklevel`` reaches the user's code from all of those paths.
"""


def positive(
    value: float,
    name: str,
    error: type[SolpropError],
    *,
    parameter: ParameterPath | None = None,
    reject_bool: bool = False,
) -> float:
    """Return a finite, strictly positive number as a float, or refuse it by name.

    A string is refused rather than parsed.

    - ``parameter``: the recipe path the error carries, where the caller has one.
    - ``reject_bool``: also refuse ``True``, which would otherwise count as 1.
    """
    refused = isinstance(value, str | bytes) or (
        reject_bool and isinstance(value, bool)
    )
    number = math.nan if refused else float(value)
    if not (math.isfinite(number) and number > 0.0):
        raise error(
            f"{name} must be finite and positive, got {value!r}", parameter=parameter
        )
    return number


def finite(
    value: float,
    name: str,
    error: type[SolpropError],
    *,
    parameter: ParameterPath | None = None,
) -> float:
    """Return a finite number as a float, or refuse it by name; a string is refused."""
    number = math.nan if isinstance(value, str | bytes) else float(value)
    if not math.isfinite(number):
        raise error(f"{name} must be finite, got {value!r}", parameter=parameter)
    return number


def is_real(value: object) -> TypeIs[numbers.Real]:
    """Whether `value` is a real number and not a boolean, Python's or NumPy's.

    Any :class:`numbers.Real` passes (``int``, ``float``, :class:`fractions.Fraction`,
    NumPy integer and floating scalars); ``bool``, ``numpy.bool_``, complex numbers,
    :class:`decimal.Decimal`, strings and arrays do not.
    """
    return isinstance(value, numbers.Real) and not isinstance(value, bool | np.bool_)


def finite_real(
    value: object,
    name: str,
    error: type[SolpropError],
    *,
    parameter: ParameterPath | None = None,
) -> float:
    """Return a finite real scalar as a float, or refuse it by name.

    A real number (any :class:`numbers.Real`: ``int``, ``float``,
    :class:`fractions.Fraction`, a NumPy integer or floating scalar) or a 0-d array
    of one is returned as its float. Refused, never converted: ``bool`` and NumPy
    booleans (not a count of one), complex numbers of Python or NumPy (whose
    imaginary part a float would drop), :class:`decimal.Decimal` (not a
    :class:`numbers.Real`), strings, arrays of one or more dimensions, any other
    object, and NaN or an infinity.
    """
    item = value
    if isinstance(value, np.ndarray) and value.ndim == 0:
        item = value[()]
    try:
        number = float(item) if is_real(item) else math.nan
    except OverflowError:  # an int beyond the float range
        number = math.inf
    if not math.isfinite(number):
        msg = f"{name} must be finite and real, got {value!r}"
        raise error(msg, parameter=parameter)
    return number


def choice(
    value: object,
    name: str,
    choices: Sequence[object],
    error: type[SolpropError],
    *,
    parameter: ParameterPath | None = None,
) -> None:
    """Refuse a keyword outside its documented values, listing them.

    The annotations already say which values are allowed; this is the check a caller
    without a type checker meets.
    """
    if value not in choices:
        *head, last = (repr(option) for option in choices)
        allowed = f"{', '.join(head)} or {last}" if head else last
        raise error(f"{name} must be {allowed}, got {value!r}", parameter=parameter)


def shape(
    actual: tuple[int, ...],
    expected: tuple[int, ...],
    name: str,
    error: type[SolpropError],
    *,
    parameter: ParameterPath | None = None,
) -> None:
    """Refuse an array whose shape is not the one expected."""
    if tuple(actual) != tuple(expected):
        raise error(
            f"{name} must have shape {tuple(expected)}, got {tuple(actual)}",
            parameter=parameter,
        )


def real_array(value: ArrayLike, name: str, error: type[SolpropError]) -> np.ndarray:
    """Return an array of real numbers as float64, or refuse it by name.

    A complex array is refused, never truncated to its real part, as is one of strings,
    objects or any other non-numeric type; booleans and integers are converted.
    """
    array = np.asarray(value)
    if array.dtype.kind not in "biuf":
        raise error(f"{name} must be real, got an array of dtype {array.dtype}")
    return array.astype(np.float64, copy=False)


def first_non_finite(array: np.ndarray) -> tuple[int, ...] | None:
    """Return the index of the first non-finite entry of a float array, or None."""
    bad = ~np.isfinite(array)
    if not np.any(bad):
        return None
    return tuple(int(i) for i in np.argwhere(bad)[0])


def real_finite(
    value: ArrayLike,
    name: str,
    error: type[SolpropError],
    *,
    expected: tuple[int, ...] | None = None,
) -> np.ndarray:
    """Return an array of finite real numbers as float64, or refuse it by name.

    As :func:`real_array`, then of shape ``expected`` if one is given; a non-finite
    entry is named with its index.
    """
    array = real_array(value, name, error)
    if expected is not None:
        shape(array.shape, expected, name, error)
    index = first_non_finite(array)
    if index is not None:
        value_at = float(array[index])
        raise error(f"{name} must be finite, got {value_at!r} at index {index}")
    return array
