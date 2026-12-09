# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Lay out the phase planes of a transverse index profile along z (SEP 57).

A profile's stiff part is applied as phase multiplications at planes on a fixed
lattice (SEP 57 section 4.4). The lattice is cut at the run's saved planes into
segments; each segment holds a whole number of equal *units*, and each unit two equal
intervals of length ``delta``. A unit is the composition

    exp(-i delta/3 U) Phi(delta) exp(-i 4 delta/3 U~) Phi(delta) exp(-i delta/3 U),

so the planes are the units' boundaries (even planes) and their middles (odd planes).
The state is the field only at a unit's boundary, so every saved plane and the end of
the run is one.

Every position is laid out from integers: plane ``m`` of a segment that starts at
``z_s`` is ``z_s + m delta_s``, and its last plane is the segment's end itself, copied
rather than computed. A metre is tens of thousands of intervals, and a running sum
would drift from the saved planes by that many ulps; this layout reproduces the same
positions to the bit in every run, in a resume and on either backend.

A march finds its next plane from an integer cursor (:meth:`PlaneLattice.position`),
never by searching a list of positions.
"""

import bisect
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import IntEnum

import numpy as np
from jaxtyping import Float, Int

from solprop.exceptions import StepperError

__all__ = [
    "PlaneKind",
    "PlaneLattice",
    "layout_lattice",
]


class PlaneKind(IntEnum):
    """What a plane applies, by the composition of SEP 57 section 4.4.

    ``OPEN`` is the first third-interval phase of a unit, applied at the start of the
    step that begins it; ``MIDDLE`` the gradient-corrected phase at its middle;
    ``CLOSE`` the last third-interval phase, applied at the end of the step that lands
    on the unit's end. A boundary between two units is a ``CLOSE`` and then an
    ``OPEN``, two multiplications and never one merged factor, so that the committed
    state at a boundary is the field.
    """

    OPEN = 0
    MIDDLE = 1
    CLOSE = 2


@dataclass(frozen=True, eq=False)
class PlaneLattice:  # numpydoc ignore=PR02
    """The planes of one run: segments between saved planes, each of equal units.

    Equality is by identity (``eq=False``) because the fields are arrays. Planes are
    numbered from 0, the run's start, to :attr:`n_planes` - 1, its end; even planes are
    unit boundaries.

    Parameters
    ----------
    starts : numpy.ndarray
        Where each segment starts, m, shape ``(n_segments,)``; the first is the run's
        start and each later one the previous segment's end.
    ends : numpy.ndarray
        Where each segment ends, m, shape ``(n_segments,)``, strictly after its start:
        the saved planes and the end of the run.
    units : numpy.ndarray
        Units in each segment, at least one, shape ``(n_segments,)``.

    Attributes
    ----------
    half_lengths : numpy.ndarray
        Each segment's interval ``delta = (end - start) / (2 units)``, m.
    offsets : tuple of int
        The number of the plane each segment starts at.
    n_planes : int
        Planes in the run, both ends included: ``2 sum(units) + 1``.

    Raises
    ------
    StepperError
        If the segments do not tile the run or a count is not positive.

    Examples
    --------
    >>> from solprop.stepper.lattice import layout_lattice
    >>> lattice = layout_lattice(0.0, 1e-3, spacing=3e-4, save_planes=[4e-4])
    >>> lattice.units.tolist(), lattice.n_planes
    ([1, 1], 5)
    >>> lattice.position(2), lattice.position(4)
    (0.0004, 0.001)
    """

    starts: Float[np.ndarray, " n_segments"]
    ends: Float[np.ndarray, " n_segments"]
    units: Int[np.ndarray, " n_segments"]
    half_lengths: Float[np.ndarray, " n_segments"] = field(init=False, repr=False)
    offsets: tuple[int, ...] = field(init=False, repr=False)
    n_planes: int = field(init=False)

    def __post_init__(self) -> None:
        """Validate the tiling and derive the intervals and offsets."""
        starts = np.array(self.starts, dtype=np.float64)
        ends = np.array(self.ends, dtype=np.float64)
        units = np.array(self.units, dtype=np.int64)
        if not starts.ndim == ends.ndim == units.ndim == 1 or not (
            starts.size == ends.size == units.size > 0
        ):
            raise StepperError(
                "a lattice needs one start, end and unit count a segment"
            )
        if not (np.all(np.isfinite(starts)) and np.all(np.isfinite(ends))):
            raise StepperError("the lattice's segment ends must be finite")
        if np.any(ends <= starts) or np.any(starts[1:] != ends[:-1]):
            raise StepperError(
                "the lattice's segments must tile the run: each starts where the "
                "last ended, and ends after it starts"
            )
        if np.any(units < 1):
            raise StepperError("every segment of the lattice holds at least one unit")
        half = (ends - starts) / (2 * units)
        for name, values in (
            ("starts", starts),
            ("ends", ends),
            ("units", units),
            ("half_lengths", half),
        ):
            values.setflags(write=False)
            object.__setattr__(self, name, values)
        counts = (2 * units).tolist()
        offsets = [0]
        for count in counts[:-1]:
            offsets.append(offsets[-1] + int(count))
        object.__setattr__(self, "offsets", tuple(offsets))
        object.__setattr__(self, "n_planes", offsets[-1] + int(counts[-1]) + 1)

    @property
    def z_start(self) -> float:  # numpydoc ignore=RT01
        """Where the lattice starts, m: its first plane."""
        return float(self.starts[0])

    @property
    def z_end(self) -> float:  # numpydoc ignore=RT01
        """Where the lattice ends, m: its last plane."""
        return float(self.ends[-1])

    @property
    def longest_interval(self) -> float:  # numpydoc ignore=RT01
        """The longest interval between neighbouring planes, m."""
        return float(np.max(self.half_lengths))

    @property
    def shortest_interval(self) -> float:  # numpydoc ignore=RT01
        """The shortest interval between neighbouring planes, m."""
        return float(np.min(self.half_lengths))

    def _segment(self, plane: int) -> int:
        """Find the segment whose planes hold `plane`; a shared end is the later's."""
        self._check(plane)
        return min(bisect.bisect_right(self.offsets, plane) - 1, len(self.offsets) - 1)

    def _check(self, plane: int) -> None:
        if not 0 <= plane < self.n_planes:
            msg = f"plane {plane} is outside the lattice's 0..{self.n_planes - 1}"
            raise StepperError(msg)

    def position(self, plane: int) -> float:
        """Return the position of a plane, laid out from integers.

        Parameters
        ----------
        plane : int
            The plane's number, from 0 to :attr:`n_planes` - 1.

        Returns
        -------
        float
            Its position in m. A segment's first and last planes are its ends exactly.

        Raises
        ------
        StepperError
            If the number is outside the lattice.
        """
        segment = self._segment(plane)
        offset = plane - self.offsets[segment]
        if offset == 0:
            return float(self.starts[segment])
        if offset == 2 * int(self.units[segment]):
            return float(self.ends[segment])
        return float(self.starts[segment] + offset * self.half_lengths[segment])

    def interval_before(self, plane: int) -> float:
        """Return the length of the interval that ends at a plane, m.

        Parameters
        ----------
        plane : int
            The plane's number, from 1 to :attr:`n_planes` - 1.

        Returns
        -------
        float
            The interval ``delta`` of the unit the plane closes or divides, m.

        Raises
        ------
        StepperError
            If the plane is the first or outside the lattice.
        """
        if plane < 1:
            raise StepperError("the first plane closes no interval")
        return float(self.half_lengths[self._segment(plane - 1)])

    def interval_after(self, plane: int) -> float:
        """Return the length of the interval that starts at a plane, m.

        Parameters
        ----------
        plane : int
            The plane's number, from 0 to :attr:`n_planes` - 2.

        Returns
        -------
        float
            The interval ``delta`` of the unit the plane opens or divides, m.

        Raises
        ------
        StepperError
            If the plane is the last or outside the lattice.
        """
        if plane >= self.n_planes - 1:
            raise StepperError("the last plane opens no interval")
        return float(self.half_lengths[self._segment(plane)])

    @staticmethod
    def is_boundary(plane: int) -> bool:
        """Return whether a plane is a unit boundary, where the state is the field.

        Parameters
        ----------
        plane : int
            The plane's number.

        Returns
        -------
        bool
            True for even planes.
        """
        return plane % 2 == 0

    def index_at(self, z: float, tolerance: float) -> int | None:
        """Return the plane at a position, or ``None`` if none is within `tolerance`.

        For loading a position (a resume, a checkpoint), never in a march's loop.

        Parameters
        ----------
        z : float
            The position, m.
        tolerance : float
            How far the position may be from the plane, m, nonnegative.

        Returns
        -------
        int or None
            The plane's number.
        """
        if not math.isfinite(z):
            return None
        segment = min(
            max(bisect.bisect_right(self.starts.tolist(), z) - 1, 0),
            len(self.offsets) - 1,
        )
        candidates = []
        for s in {max(segment - 1, 0), segment}:
            delta = float(self.half_lengths[s])
            count = round((z - float(self.starts[s])) / delta)
            count = min(max(count, 0), 2 * int(self.units[s]))
            candidates.append(self.offsets[s] + count)
        best = min(candidates, key=lambda j: abs(self.position(j) - z))
        return best if abs(self.position(best) - z) <= tolerance else None

    def edges(self) -> Float[np.ndarray, " n_planes"]:
        """Return every plane's position, m: a schedule of one interval a step.

        Returns
        -------
        numpy.ndarray
            Shape ``(n_planes,)``, strictly increasing, the same values as
            :meth:`position`.
        """
        pieces = [self.starts[:1]]
        for start, end, half, units in zip(
            self.starts, self.ends, self.half_lengths, self.units, strict=True
        ):
            inner = start + np.arange(1, 2 * int(units)) * half
            pieces.extend((inner, np.array([end])))
        return np.concatenate(pieces)

    def record(self) -> dict[str, object]:
        """Return the lattice as plain values for a run's record.

        Returns
        -------
        dict
            ``starts``, ``ends`` and ``units`` as lists.
        """
        return {
            "starts": self.starts.tolist(),
            "ends": self.ends.tolist(),
            "units": self.units.tolist(),
        }


def layout_lattice(
    z_start: float,
    z_end: float,
    *,
    spacing: float,
    save_planes: Sequence[float] | np.ndarray = (),
) -> PlaneLattice:
    """Lay out the planes of a run: the fewest equal units between saved planes.

    Each segment between consecutive saved planes (and the run's ends) holds the fewest
    equal units whose interval is at most `spacing`, so a unit is no longer than twice
    the spacing (SEP 57 section 4.4).

    Parameters
    ----------
    z_start, z_end : float
        The run's ends, m, with ``z_end > z_start``.
    spacing : float
        The largest interval between neighbouring planes, m, finite and positive.
    save_planes : collections.abc.Sequence or numpy.ndarray, optional
        The saved planes, m; those at either end or outside the run are dropped.

    Returns
    -------
    PlaneLattice
        The lattice.

    Raises
    ------
    StepperError
        If the ends or the spacing are invalid.

    Examples
    --------
    >>> from solprop.stepper.lattice import layout_lattice
    >>> lattice = layout_lattice(0.0, 1e-3, spacing=1e-4)
    >>> lattice.units.tolist(), lattice.longest_interval
    ([5], 0.0001)
    """
    if not (math.isfinite(z_start) and math.isfinite(z_end)) or z_end <= z_start:
        raise StepperError(f"need z_end > z_start, got {z_start} and {z_end}")
    if not math.isfinite(spacing) or spacing <= 0:
        raise StepperError(f"the plane spacing must be positive, got {spacing}")
    planes = np.unique(np.asarray(save_planes, dtype=np.float64).ravel())
    inner = planes[(planes > z_start) & (planes < z_end)]
    cuts = np.concatenate(([z_start], inner, [z_end]))
    starts, ends = cuts[:-1], cuts[1:]
    # The fewest units whose interval is at most `spacing`; the guard keeps a segment
    # that is an exact multiple of 2 * spacing at that count despite rounding.
    ratio = (ends - starts) / (2 * spacing)
    units = np.maximum(np.ceil(ratio * (1 - 1e-12)), 1).astype(np.int64)
    return PlaneLattice(starts, ends, units)
