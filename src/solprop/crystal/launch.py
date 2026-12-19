# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The input field of a crystal run, stated by branch or by laboratory field (SEP 8).

A :class:`CrystalLaunch` says what light enters the crystal (SEP 8 section 5.2); it
holds no array. Its realisation on a run's grid and branch tables is
:func:`solprop.translate.crystal_launch.crystal_launch_state`. Each
:class:`LaunchMember` is one beam, launched one of two ways:

- **on one branch**, named by a polarisation label
  (:data:`~solprop.crystal.labels.BranchLabel`: "ordinary", "extraordinary",
  "in_plane", "out_of_plane") or by its root order ("slow" or "fast"): the beam's
  scalar shape is put on that branch at every sample, keeping the branch's own
  frequency-dependent polarisation (section 6.3 part 2). The label is turned into a
  root at each frequency at ``q = 0`` and used for every column;
- **as laboratory fields**: the beam's two optics-convention Jones components are the
  laboratory ``x`` and ``y`` fields inside the crystal, projected on the two forward
  branches at each sample by the 2 x 2 inverse of the ``x`` and ``y`` rows of the
  branch field map.

The beam is a :class:`~solprop.pulses.SpatialPulse` on a line or Cartesian grid, and a
temporal :class:`~solprop.pulses.Pulse` on the plane wave. What each member requests is
its **energy**, in the grid's transverse measure: J on a Cartesian grid, J/m on a line
and J/m^2 (a fluence) on the plane wave, read from the energy of its temporal
pulse's built spectrum, as :class:`~solprop.pulses.SpatialPulse` reads it. The
realisation scales each member alone to the equal-flux energy
``(eps0 c / 2) sum |a|^2`` of its branch amplitudes (section 4.4): the time-integrated
axial Poynting flux. A member's field off the crystal's sample mask (outside the
active band, below cutoff, evanescent) or outside the product box is zeroed. The
share of the member's in-band norm so removed is judged against the launch budget in
force, the larger of the budget the caller states and
:func:`~solprop.pulses.rounding_share`, and refused beyond it; spectrum outside the
active band is cut and not judged. Each member is then rescaled to its requested
energy, so the launched energy is the request
(:func:`~solprop.translate.crystal_launch.crystal_launch_state`). A temporal pulse
whose request is not an energy (a
:class:`~solprop.pulses.ShapedPulse` given ``peak_power``, or a
:class:`~solprop.pulses.CWPulse`) is refused by name.

The launch lies **inside** the crystal, at its entrance plane: no Fresnel factor of a
crossing from outside is applied. As for :class:`~solprop.pulses.SpatialPulse` on the
free-space route, a beam's `tilt` and `displacement` are applied at the launch plane,
after `propz`: the beam's centre enters at `displacement`, and `propz` carries the
centred, untilted waist to the launch plane by each branch's own linear operator, so
that a negative `propz` puts the waist at ``z = -propz`` inside the crystal. The waist
lies where the physics puts it: an extraordinary beam's is displaced from the
ordinary one's by the walk-off over ``|propz|``. `tilt` is the internal wave-normal
angle, the same on every branch: a branch's transverse wavenumber is
``n_j(s) (omega / c) sin(tilt)``, with ``n_j(s)`` its phase index along the requested
wave normal ``s`` (Fresnel's wave-normal equation in the laboratory frame, in or out
of a principal plane), so one tilt gives transverse wavenumbers in the ratio
``q_e / q_o = n_e(s) / n_o``, and an extraordinary beam moves at ``tan(tilt)`` plus
its walk-off. A laboratory-field member takes no tilt.

The run's moving frame defaults, in :meth:`Simulation.from_crystal
<solprop.driver.simulation.Simulation.from_crystal>`, to the branch of a launch of
one labelled member (:attr:`CrystalLaunch.single_label`) at the grid's reference
wavelength; any other launch states its frame.
"""

import cmath
import numbers
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal, cast, get_args

from solprop._display import Displayed, line
from solprop.crystal.labels import BranchLabel
from solprop.exceptions import CrystalError
from solprop.pulses import (
    CWPulse,
    PlanarPulse,
    Pulse,
    PulseSum,
    ShapedPulse,
    SpatialPulse,
    SpatialPulseSum,
)

__all__ = ["CrystalLaunch", "LaunchLabel", "LaunchMember"]

type LaunchLabel = BranchLabel | Literal["slow", "fast"]
"""The branch of a labelled launch member: a polarisation label or a root order."""

_LABELS: tuple[str, ...] = (
    *get_args(BranchLabel.__value__),
    "slow",
    "fast",
)
"""Every accepted label, polarisation labels first."""


@dataclass(frozen=True, eq=False)
class LaunchMember:
    """One beam of a :class:`CrystalLaunch`, on a branch or as laboratory fields.

    Build members through :class:`CrystalLaunch`'s constructors; a member made
    directly is checked alike. Two members compare by identity.

    Attributes
    ----------
    beam : SpatialPulse or Pulse
        The beam: a :class:`~solprop.pulses.SpatialPulse` for a line or Cartesian
        grid, a temporal pulse for the plane wave. Its temporal pulse's energy is
        the member's requested energy (J, J/m or J/m^2 by grid).
    label : str or None
        The branch the beam is launched on ("ordinary", "extraordinary",
        "in_plane", "out_of_plane", "slow" or "fast"), or None for laboratory
        ``x``/``y`` fields.
    jones : tuple of complex or None
        For laboratory fields, the optics-convention ``(x, y)`` components: a
        spatial beam's own two-component Jones vector, or the one given beside a
        temporal pulse. None for a labelled member.

    Raises
    ------
    CrystalError
        Naming the beam, label or polarisation, if a check of
        :class:`CrystalLaunch` fails.

    Examples
    --------
    >>> from solprop.crystal.launch import LaunchMember
    >>> from solprop.pulses import GaussianPulse
    >>> pulse = GaussianPulse(wavelength=1030e-9, fwhm=50e-15, energy=1.0)
    >>> LaunchMember(pulse, "ordinary").label
    'ordinary'
    """

    beam: SpatialPulse | Pulse
    label: LaunchLabel | None
    jones: tuple[complex, complex] | None = None

    def __post_init__(self) -> None:
        """Refuse a beam, label or polarisation the launch cannot carry."""
        beam = self.beam
        if isinstance(beam, SpatialPulseSum):
            msg = (
                "a launch member is one beam, got a SpatialPulseSum: give each beam as "
                "its own member and add the launches (CrystalLaunch + CrystalLaunch)"
            )
            raise CrystalError(msg)
        if isinstance(beam, PlanarPulse):
            msg = (
                "a PlanarPulse launches into a planar guide, not a crystal: give a "
                "SpatialPulse on a line or Cartesian grid"
            )
            raise CrystalError(msg)
        # Pulse is a protocol of one method: what it checks, read directly.
        if not callable(getattr(beam, "build", None)):
            msg = (
                "beam must be a SpatialPulse or a temporal Pulse, got "
                f"{type(beam).__name__}"
            )
            raise CrystalError(msg)
        spatial = isinstance(beam, SpatialPulse)
        temporal = beam.temporal if isinstance(beam, SpatialPulse) else beam
        _refuse_non_energy(temporal)
        if self.label is not None:
            if self.label not in _LABELS:
                msg = f"label must be one of {_LABELS!r} or None, got {self.label!r}"
                raise CrystalError(msg)
            if self.jones is not None:
                msg = (
                    f"a member on the {self.label!r} branch takes that branch's own "
                    f"polarisation: jones must be None, got {self.jones!r}"
                )
                raise CrystalError(msg)
            if spatial and len(cast("SpatialPulse", beam).jones) != 1:
                msg = (
                    f"a member on the {self.label!r} branch takes a scalar beam: its "
                    "SpatialPulse jones must have one component (a phase), got "
                    f"{cast('SpatialPulse', beam).jones!r}"
                )
                raise CrystalError(msg)
            return
        components = None if self.jones is None else _two_components(self.jones)
        if (
            components is None
            or not all(cmath.isfinite(value) for value in components)
            or not any(components)
        ):
            msg = (
                "a laboratory-field member needs the (x, y) components of its "
                "polarisation: jones must hold two finite components, not both "
                f"zero, got {self.jones!r}"
            )
            raise CrystalError(msg)
        if spatial and tuple(map(complex, cast("SpatialPulse", beam).jones)) != (
            components
        ):
            msg = (
                "a laboratory-field member's jones must be its SpatialPulse's own, "
                f"{cast('SpatialPulse', beam).jones!r}, got {self.jones!r}"
            )
            raise CrystalError(msg)
        if spatial and any(cast("SpatialPulse", beam).tilt):
            msg = (
                "a laboratory-field member takes no tilt, got tilt="
                f"{cast('SpatialPulse', beam).tilt!r}: a tilted beam is launched on a "
                "branch (CrystalLaunch.branch), each with its own wavenumber"
            )
            raise CrystalError(msg)


@dataclass(frozen=True, eq=False)
class CrystalLaunch(Displayed):
    """The light launched into a crystal: beams on branches or as laboratory fields.

    A launch of one or more :class:`LaunchMember`, built with :meth:`branch` (or its
    shorthands :meth:`ordinary`, :meth:`extraordinary`, :meth:`slow` and
    :meth:`fast`) and :meth:`fields`, and combined with ``+``. Each member is
    normalised to its own requested energy (module docstring); members on one branch
    with overlapping spectra then interfere, as fields do. Two launches compare by
    identity.

    Attributes
    ----------
    members : tuple of LaunchMember
        The beams, at least one.

    Raises
    ------
    CrystalError
        If there is no member or a member is not a :class:`LaunchMember`.

    Examples
    --------
    >>> from solprop.crystal import CrystalLaunch
    >>> from solprop.pulses import GaussianPulse, SpatialPulse
    >>> pump = SpatialPulse(
    ...     GaussianPulse(wavelength=1030e-9, fwhm=50e-15, energy=1e-6), 60e-6)
    >>> CrystalLaunch.ordinary(pump).single_label
    'ordinary'
    >>> seed = SpatialPulse(
    ...     GaussianPulse(wavelength=515e-9, fwhm=50e-15, energy=1e-8), 60e-6,
    ...     jones=(1.0, 1.0j))
    >>> both = CrystalLaunch.ordinary(pump) + CrystalLaunch.fields(seed)
    >>> len(both.members), both.single_label
    (2, None)
    """

    members: tuple[LaunchMember, ...]

    def __post_init__(self) -> None:
        """Refuse an empty launch and members of another type."""
        members = tuple(self.members)
        if not members:
            msg = "a CrystalLaunch needs at least one member, got none"
            raise CrystalError(msg)
        for member in members:
            if not isinstance(member, LaunchMember):
                msg = (
                    "members must be LaunchMember instances, got "
                    f"{type(member).__name__}"
                )
                raise CrystalError(msg)
        object.__setattr__(self, "members", members)

    @classmethod
    def branch(cls, label: LaunchLabel, beam: SpatialPulse | Pulse) -> "CrystalLaunch":
        """Return a launch of one beam on a named branch.

        Parameters
        ----------
        label : str
            The branch: "ordinary", "extraordinary", "in_plane", "out_of_plane",
            "slow" (root 0) or "fast" (root 1).
        beam : SpatialPulse or Pulse
            A scalar beam (a one-component Jones vector, which sets only its phase)
            or, on the plane wave, a temporal pulse.

        Returns
        -------
        CrystalLaunch
            The launch of one labelled member.

        Raises
        ------
        CrystalError
            As :class:`LaunchMember`.

        Examples
        --------
        >>> from solprop.crystal import CrystalLaunch
        >>> from solprop.pulses import GaussianPulse
        >>> pulse = GaussianPulse(wavelength=1030e-9, fwhm=50e-15, energy=1.0)
        >>> CrystalLaunch.branch("fast", pulse).single_label
        'fast'
        """
        return cls((LaunchMember(beam, label),))

    @classmethod
    def ordinary(cls, beam: SpatialPulse | Pulse) -> "CrystalLaunch":
        """Return a launch of one beam on the ordinary branch.

        Parameters
        ----------
        beam : SpatialPulse or Pulse
            As :meth:`branch`.

        Returns
        -------
        CrystalLaunch
            ``branch("ordinary", beam)``.

        Examples
        --------
        >>> from solprop.crystal import CrystalLaunch
        >>> from solprop.pulses import GaussianPulse
        >>> pulse = GaussianPulse(wavelength=1030e-9, fwhm=50e-15, energy=1.0)
        >>> CrystalLaunch.ordinary(pulse).members[0].label
        'ordinary'
        """
        return cls.branch("ordinary", beam)

    @classmethod
    def extraordinary(cls, beam: SpatialPulse | Pulse) -> "CrystalLaunch":
        """Return a launch of one beam on the extraordinary branch.

        Parameters
        ----------
        beam : SpatialPulse or Pulse
            As :meth:`branch`.

        Returns
        -------
        CrystalLaunch
            ``branch("extraordinary", beam)``.

        Examples
        --------
        >>> from solprop.crystal import CrystalLaunch
        >>> from solprop.pulses import GaussianPulse
        >>> pulse = GaussianPulse(wavelength=1030e-9, fwhm=50e-15, energy=1.0)
        >>> CrystalLaunch.extraordinary(pulse).members[0].label
        'extraordinary'
        """
        return cls.branch("extraordinary", beam)

    @classmethod
    def slow(cls, beam: SpatialPulse | Pulse) -> "CrystalLaunch":
        """Return a launch of one beam on the slow branch, root 0.

        Parameters
        ----------
        beam : SpatialPulse or Pulse
            As :meth:`branch`.

        Returns
        -------
        CrystalLaunch
            ``branch("slow", beam)``.

        Examples
        --------
        >>> from solprop.crystal import CrystalLaunch
        >>> from solprop.pulses import GaussianPulse
        >>> pulse = GaussianPulse(wavelength=1030e-9, fwhm=50e-15, energy=1.0)
        >>> CrystalLaunch.slow(pulse).members[0].label
        'slow'
        """
        return cls.branch("slow", beam)

    @classmethod
    def fast(cls, beam: SpatialPulse | Pulse) -> "CrystalLaunch":
        """Return a launch of one beam on the fast branch, root 1.

        Parameters
        ----------
        beam : SpatialPulse or Pulse
            As :meth:`branch`.

        Returns
        -------
        CrystalLaunch
            ``branch("fast", beam)``.

        Examples
        --------
        >>> from solprop.crystal import CrystalLaunch
        >>> from solprop.pulses import GaussianPulse
        >>> pulse = GaussianPulse(wavelength=1030e-9, fwhm=50e-15, energy=1.0)
        >>> CrystalLaunch.fast(pulse).members[0].label
        'fast'
        """
        return cls.branch("fast", beam)

    @classmethod
    def fields(
        cls,
        beam: SpatialPulse | Pulse,
        *,
        jones: tuple[complex, complex] | None = None,
    ) -> "CrystalLaunch":
        """Return a launch of one beam as laboratory ``x`` and ``y`` fields.

        The polarisation is optics-convention ``(x, y)``: a spatial beam's own
        two-component Jones vector, or, for a temporal pulse on the plane wave,
        which has none, the `jones` keyword. It is projected on the two forward
        branches at each sample (module docstring).

        Parameters
        ----------
        beam : SpatialPulse or Pulse
            A spatial beam with a two-component Jones vector and no tilt, or a
            temporal pulse.
        jones : tuple of complex or None, optional
            The ``(x, y)`` components for a temporal pulse; refused beside a
            spatial beam, which carries its own. Default None.

        Returns
        -------
        CrystalLaunch
            The launch of one laboratory-field member.

        Raises
        ------
        CrystalError
            If `jones` is missing for a temporal pulse, is not two numbers, or is
            given beside a spatial beam, and as :class:`LaunchMember`.

        Examples
        --------
        >>> from solprop.crystal import CrystalLaunch
        >>> from solprop.pulses import GaussianPulse
        >>> pulse = GaussianPulse(wavelength=1030e-9, fwhm=50e-15, energy=1.0)
        >>> CrystalLaunch.fields(pulse, jones=(1.0, 0.0)).members[0].jones
        (1.0, 0.0)
        """
        if isinstance(beam, SpatialPulse):
            if jones is not None:
                msg = (
                    "a SpatialPulse carries its own polarisation in its jones: the "
                    f"jones keyword must be None beside it, got {jones!r}"
                )
                raise CrystalError(msg)
            if len(beam.jones) != 2:
                msg = (
                    "a laboratory-field member needs the (x, y) components of its "
                    "polarisation: the SpatialPulse's jones must hold two finite "
                    f"components, got {beam.jones!r}"
                )
                raise CrystalError(msg)
            vector = (complex(beam.jones[0]), complex(beam.jones[1]))
        elif jones is None:
            msg = (
                "a temporal pulse has no polarisation: give the laboratory (x, y) "
                "components with jones=(x, y)"
            )
            raise CrystalError(msg)
        else:
            # Read once: an iterator given as jones is spent by its first reading.
            values: object = (
                tuple(cast("Iterable[object]", jones))
                if isinstance(jones, Iterable) and not isinstance(jones, str | bytes)
                else jones
            )
            if _two_components(values) is None:
                msg = (
                    "jones must hold the two (x, y) components of the polarisation, "
                    f"two numbers, got {values!r}"
                )
                raise CrystalError(msg)
            # Kept as given: the member's record shows the caller's values.
            vector = cast("tuple[complex, complex]", values)
        return cls((LaunchMember(beam, None, vector),))

    def __add__(self, other: "CrystalLaunch") -> "CrystalLaunch":
        """Return the launch of both launches' members, this one's first.

        Parameters
        ----------
        other : CrystalLaunch
            The launch to add.

        Returns
        -------
        CrystalLaunch
            Every member of both.
        """
        if not isinstance(other, CrystalLaunch):
            return NotImplemented
        return CrystalLaunch((*self.members, *other.members))

    @property
    def single_label(self) -> LaunchLabel | None:  # numpydoc ignore=RT01
        """The label of a launch of one labelled member; None otherwise."""
        if len(self.members) == 1:
            return self.members[0].label
        return None

    def __repr__(self) -> str:
        """Return a one-line description: the members' labels.

        Returns
        -------
        str
            For example ``CrystalLaunch(members=ordinary + fields)``.
        """
        names = " + ".join(
            "fields" if member.label is None else member.label
            for member in self.members
        )
        return line("CrystalLaunch", [("members", names)])

    def _describe(self) -> tuple[str, list[tuple[str, object]]]:
        """Return the title and rows of the printed block.

        - Returns: the title and one ``(key, value)`` row per member.
        """
        rows: list[tuple[str, object]] = [
            (
                f"member {index}",
                (
                    f"{member.label} branch: {member.beam!r}"
                    if member.label is not None
                    else f"laboratory fields {member.jones!r}: {member.beam!r}"
                ),
            )
            for index, member in enumerate(self.members)
        ]
        return "CrystalLaunch: the light launched into a crystal", rows


def _refuse_non_energy(pulse: Pulse) -> None:
    """Refuse a temporal pulse whose request is not an energy, by name.

    A pulse sum is checked member by member.
    """
    if isinstance(pulse, PulseSum):
        for member in pulse.pulses:
            _refuse_non_energy(member)
        return
    if isinstance(pulse, CWPulse):
        msg = (
            "a CWPulse requests an average power, which the crystal launch cannot "
            "carry: the launch requests an energy (J, J/m or J/m^2 by grid)"
        )
        raise CrystalError(msg)
    if isinstance(pulse, ShapedPulse) and pulse.peak_power is not None:
        msg = (
            f"a {type(pulse).__name__} given peak_power={pulse.peak_power!r} requests "
            "a peak power, which the crystal launch cannot carry: give its energy "
            "(J, J/m or J/m^2 by grid)"
        )
        raise CrystalError(msg)


def _two_components(jones: object) -> tuple[complex, complex] | None:
    """Return a Jones vector's two components as complex numbers, or ``None``.

    ``None`` for anything but an iterable of exactly two numbers (a string, a bool
    or a scalar among the refused).
    """
    if isinstance(jones, str | bytes) or not isinstance(jones, Iterable):
        return None
    values = tuple(cast("Iterable[object]", jones))
    if len(values) != 2 or not all(
        isinstance(value, numbers.Number) and not isinstance(value, bool)
        for value in values
    ):
        return None
    first, second = cast("tuple[complex, complex]", values)
    return complex(first), complex(second)
