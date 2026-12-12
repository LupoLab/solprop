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
tables and the launch, then the translated problem), without the stepper, the scratch
or any transient.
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

_PREFACTOR_BYTES = 64
"""Bytes of the translated prefactor per sample: its table and the compiled copy, each
two complex128."""

_FIELD_COMPONENT_BYTES = 16
"""Bytes of one electric-field component per coarse-grid node, complex128."""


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


def _count(value: object, name: str) -> int:
    """Return a positive integer count as an ``int``; a bool or a float is refused."""
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value <= 0:
        msg = f"{name} must be a positive integer, got {value!r}"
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
    """What a crystal run holds at one time between construction and the run, in bytes.

    A lower bound, itemised: each row is an array held whole at that time, at its
    exact size, and nothing else is counted (no stepper, scratch, transient, grid
    vector or Python object). Built by :func:`construction_memory`.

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
        are freed.
    """

    samples: int
    construction: tuple[tuple[str, int], ...]
    translated: tuple[tuple[str, int], ...]

    @property
    def held(self) -> tuple[tuple[str, int], ...]:  # numpydoc ignore=RT01
        """The rows of the set with the larger sum, largest row first.

        That set is always `translated`: its 273 B per sample exceed the 97 B of
        `construction` whatever the counts, which both scale with the samples.
        """
        larger = max((self.construction, self.translated), key=_sum)
        return tuple(sorted(larger, key=lambda row: row[1], reverse=True))

    @property
    def total(self) -> int:  # numpydoc ignore=RT01
        """The larger of the two sets' sums, in bytes: the lower bound.

        Always the sum of `translated`, 273 B per sample (see `held`).
        """
        return max(_sum(self.construction), _sum(self.translated))


def _sum(rows: tuple[tuple[str, int], ...]) -> int:
    """Return the bytes of a set of rows."""
    return sum(size for _, size in rows)


def construction_memory(*, n_columns: int, n_omega: int) -> ConstructionMemory:
    """Return a lower bound on what a crystal run holds, by row (SEP 8 section 6.8).

    Arithmetic on the counts alone: nothing the size of the grid is allocated.
    ``Simulation.from_crystal`` refuses a run whose :attr:`ConstructionMemory.total`
    exceeds the machine's memory limit before it builds any table. As a lower bound
    it never refuses a run that would fit; the run needs more, chiefly the stepper's
    registers, the pass's scratch and the transients of the table build.

    Parameters
    ----------
    n_columns : int
        Transverse columns, positive: 1 on the plane wave, ``n_x`` on a line,
        ``n_x * n_y`` on a Cartesian grid.
    n_omega : int
        Frequency samples of the field grid, positive.

    Returns
    -------
    ConstructionMemory
        The rows, exact integers.

    Raises
    ------
    CrystalError
        If a count is not a positive integer (a bool or a float included).

    Examples
    --------
    >>> from solprop.crystal import construction_memory
    >>> memory = construction_memory(n_columns=64, n_omega=129)
    >>> memory.total // memory.samples  # bytes per sample, once translated
    273
    >>> memory.held[:2]
    (('operator', 792576), ('prefactor', 528384))
    """
    samples = _count(n_columns, "n_columns") * _count(n_omega, "n_omega")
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
    )
