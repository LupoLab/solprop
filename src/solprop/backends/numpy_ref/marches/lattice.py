# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Where a reference march stands on the lattice of phase planes (SEP 57 section 4.4).

A unit of the lattice is ``CLOSE . Phi . MIDDLE . Phi . OPEN`` read right to left: the
``OPEN`` phase is applied at the start of the step that begins the unit, the
``MIDDLE`` phase at the end of the step that lands on its middle, and the ``CLOSE``
phase at the end of the step that lands on its end. A boundary between two units is
therefore two multiplications, ``CLOSE`` and then, at the start of the next step,
``OPEN``, and never one merged factor: the committed state at a unit boundary is the
field, whoever reads it (SEP 57, response to the third review).

A step never crosses a plane: the landing rule stops it on the next one
(:func:`~solprop.stepper.schedule.landing`), and a replayed schedule has every plane as
an edge. The cursor counts the planes by integer, so a plane is recognised by its
position from :meth:`~solprop.stepper.lattice.PlaneLattice.position`, never by a search.
"""

from collections.abc import Callable

from solprop.exceptions import BackendError
from solprop.stepper.lattice import PlaneKind, PlaneLattice

__all__ = ["LatticeCursor"]


class LatticeCursor:
    """The last plane a march reached, and whether a unit is open.

    Parameters
    ----------
    lattice : solprop.stepper.lattice.PlaneLattice
        The run's planes.
    apply : callable
        ``apply(kind, delta, plane)`` multiplies the committed state by one plane's
        phase and masks it; ``plane`` is the plane's number, which a taper's numbers
        are read at. The march calls it inside the commit it belongs to.

    Attributes
    ----------
    plane : int
        The last plane reached.
    opened : bool
        Whether the unit after `plane` has had its ``OPEN`` phase: the state is the
        field only when it has not.
    """

    def __init__(
        self, lattice: PlaneLattice, apply: Callable[[PlaneKind, float, int], None]
    ) -> None:
        """Stand at the lattice's first plane, before its first unit opens."""
        self._lattice = lattice
        self._apply = apply
        self.plane = 0
        self.opened = False

    @property
    def lattice(self) -> PlaneLattice:  # numpydoc ignore=RT01
        """The run's planes."""
        return self._lattice

    @property
    def at_boundary(self) -> bool:  # numpydoc ignore=RT01
        """Whether the committed state is the field: no unit is open."""
        return not self.opened

    def load(self, z: float, tolerance: float) -> None:
        """Stand at a loaded position, which must be a unit boundary.

        Parameters
        ----------
        z : float
            The position, m: the run's start, a saved plane or a checkpoint.
        tolerance : float
            How far it may be from its plane, m.

        Raises
        ------
        BackendError
            If the position is not a unit boundary of the lattice.
        """
        plane = self._lattice.index_at(z, tolerance)
        if plane is None or not PlaneLattice.is_boundary(plane):
            msg = (
                f"z = {z:.9g} m is not a boundary of the index profile's lattice: a "
                "run with a profile starts and resumes at a unit boundary only"
            )
            raise BackendError(msg)
        self.plane = plane
        self.opened = False

    def open_unit(self) -> tuple[float, float] | None:
        """Return the open unit's start and length, m, or ``None`` at a boundary.

        Returns
        -------
        tuple of float or None
            Where the unit the state is inside began, and its length: what a run
            that fails there falls back over, as a step abandoned in flight.
        """
        if not self.opened:
            return None
        start = self.plane - (self.plane % 2)
        z = self._lattice.position(start)
        return z, self._lattice.position(start + 2) - z

    def next_position(self) -> float | None:
        """Return the next plane's position, m, or ``None`` past the last.

        Returns
        -------
        float or None
            The position the next step must land on, at the latest.
        """
        following = self.plane + 1
        if following >= self._lattice.n_planes:
            return None
        return self._lattice.position(following)

    def open(self) -> None:
        """Apply the next unit's ``OPEN`` phase if it has not been applied."""
        if self.opened:
            return
        self._apply(
            PlaneKind.OPEN, self._lattice.interval_after(self.plane), self.plane
        )
        self.opened = True

    def committed(self, end: float, tolerance: float) -> PlaneKind | None:
        """Apply the plane a committed step landed on, if it landed on one.

        Parameters
        ----------
        end : float
            Where the committed step ended, m.
        tolerance : float
            How far a replayed edge may be from the plane, m; zero for an adaptive
            landing, which snaps to the plane's position.

        Returns
        -------
        solprop.stepper.lattice.PlaneKind or None
            The plane applied, or ``None`` if the step ended short of the next.
        """
        ahead = self.next_position()
        if ahead is None or end < ahead - tolerance:
            return None
        if end > ahead + tolerance:
            msg = (
                f"a step ended at z = {end:.9g} m, past the index profile's plane at "
                f"{ahead:.9g} m: a step never crosses a plane"
            )
            raise BackendError(msg)
        self.plane += 1
        boundary = PlaneLattice.is_boundary(self.plane)
        kind = PlaneKind.CLOSE if boundary else PlaneKind.MIDDLE
        self._apply(kind, self._lattice.interval_before(self.plane), self.plane)
        if kind is PlaneKind.CLOSE:
            self.opened = False
        return kind
