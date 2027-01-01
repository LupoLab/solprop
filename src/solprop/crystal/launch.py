# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The input field of a crystal run, stated by branch or by laboratory field (SEP 8).

A :class:`CrystalLaunch` says what light enters the crystal (SEP 8 section 5.2,
SEP 62 sections 5.2 and 5.3). Its realisation on a run's grid and branch tables is
:func:`solprop.translate.crystal_launch.crystal_launch_state`. Each
:class:`LaunchMember` is one beam, one sampled field or one field plane, launched one of
five ways:

- **on one branch**, named by a polarisation label
  (:data:`~solprop.crystal.labels.BranchLabel`: "ordinary", "extraordinary",
  "in_plane", "out_of_plane") or by its root order ("slow" or "fast"): the beam's
  scalar shape is put on that branch at every sample, keeping the branch's own
  frequency-dependent polarisation (section 6.3 part 2). The label is turned into a
  root at each frequency at ``q = 0`` and used for every column;
- **as laboratory fields**: the beam's two optics-convention Jones components are the
  laboratory ``x`` and ``y`` fields inside the crystal, projected on the two forward
  branches at each sample by the 2 x 2 inverse of the ``x`` and ``y`` rows of the
  branch field map;
- **from outside**, through the run's entrance face: the beam lies in the medium
  before the face, its direction and polarisation stated by an :class:`ExternalBeam`
  and its energy measured there, before the face;
- **as a sampled field** inside the crystal, a :class:`SampledLaunch`: an array of
  branch amplitudes or of laboratory fields, used as given and never rescaled;
- **as a field plane** before the entrance face, a :class:`PlaneLaunch`: light from
  another stage, used as given, at the position and time the plane states (SEP 62
  section 4.8).

An external member is described by :class:`ExternalBeam`; the rest of this
description is of members on a branch or as laboratory fields, which hold no array.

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

Such a member lies **inside** the crystal, at its entrance plane: no Fresnel factor of a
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
import math
import numbers
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Literal, cast, get_args

import numpy as np

from solprop._display import Displayed, line
from solprop._validation import finite_real
from solprop.coupling.plane import FieldPlane, quantised_digest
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
from solprop.spatial import SpatialMedium

__all__ = [
    "CrystalLaunch",
    "ExternalBeam",
    "LaunchLabel",
    "LaunchMember",
    "MemberKind",
    "PlaneLaunch",
    "SampledLaunch",
    "member_text",
]

type MemberKind = Literal[
    "branch", "fields", "external", "sampled branches", "sampled fields", "plane"
]
"""What a launch member is: a beam on a branch, as laboratory fields or from outside the
crystal, a sampled array of branch amplitudes or of laboratory fields, or a field
plane."""

type LaunchLabel = BranchLabel | Literal["slow", "fast"]
"""The branch of a labelled launch member: a polarisation label or a root order."""

_LABELS: tuple[str, ...] = (
    *get_args(BranchLabel.__value__),
    "slow",
    "fast",
)
"""Every accepted label, polarisation labels first."""

_NO_TILT = 1e-15
"""From one angle and its azimuth, a tilt's sine below this share of ``sin(angle)``
in magnitude is 0: the rounding of an azimuth of pi/2 or pi, not a tilt."""


@dataclass(frozen=True)
class ExternalBeam:
    """The direction and polarisation of a beam outside the crystal (SEP 62 5.2).

    Attributes
    ----------
    angle : tuple of float
        The external direction, two tilts ``(theta_x, theta_y)`` in rad: the beam's
        axis in the outside medium is ``(sin(theta_x), sin(theta_y),
        sqrt(1 - sin^2(theta_x) - sin^2(theta_y)))``. A positive ``theta_x`` puts the
        content at physical ``q_x > 0``.
    polarisation : str or tuple of complex
        "s" or "p" of the beam's central plane of incidence, or an optics-convention
        Jones vector in the beam's own transverse axes: the laboratory ``x`` and
        ``y`` carried by the least rotation that takes ``z`` to the beam's axis. With
        ``u`` the beam's axis, "s" is the field along ``z x u / |z x u|`` and "p" along
        ``s x u``: in the x-z plane ``+y`` and nearly ``+x`` for a positive tilt, and
        ``-y`` and nearly ``-x`` for a negative one. Both change sign as a tilt passes
        through zero, so two beams crossed about the normal, both "s", meet in
        antiphase. Where the relative sign of two beams matters, give Jones vectors,
        whose axes turn smoothly through normal incidence.
    azimuth : float or None, optional
        The azimuth of the plane of incidence in rad, from ``x`` towards ``y``, for
        "s" or "p" at normal incidence, where the tilts name no plane. None
        (default) takes "s" along ``y`` and "p" along ``x`` there. Stored in
        ``(-pi, pi]``, and as None where that gives 0; half a turn stays, since it
        flips the sign of the field.

    Raises
    ------
    CrystalError
        If the tilts are not two finite angles below pi/2 naming a direction, the
        polarisation is none of the three forms, or `azimuth` is not finite or is
        given where it decides nothing.

    Examples
    --------
    >>> from solprop.crystal import ExternalBeam
    >>> ExternalBeam((0.1, 0.0), (1.0, 1j)).polarisation
    ((1+0j), 1j)
    """

    angle: tuple[float, float]
    polarisation: Literal["s", "p"] | tuple[complex, complex]
    azimuth: float | None = None

    def __post_init__(self) -> None:
        """Refuse a direction, polarisation or azimuth that is not one."""
        needed = "each of the two finite tilts of angle"
        if _shape(self.angle) != (2,):
            msg = f"angle must be two finite tilts, got {self.angle!r}"
            raise CrystalError(msg)
        # Adding 0.0 turns -0.0 into 0.0: one direction has one record.
        angle = tuple(
            finite_real(value, needed, CrystalError) + 0.0 for value in self.angle
        )
        if _too_steep(angle):
            msg = f"each tilt must be below pi/2 in magnitude, got {self.angle!r}"
            raise CrystalError(msg)
        if _no_direction(angle):
            msg = (
                "the tilts name no direction: they need sin^2(theta_x) + "
                f"sin^2(theta_y) < 1, got {self.angle!r}"
            )
            raise CrystalError(msg)
        object.__setattr__(self, "angle", angle)
        linear = isinstance(self.polarisation, str)
        if linear:
            if self.polarisation not in ("s", "p"):
                msg = (
                    "polarisation must be 's', 'p' or a Jones vector, got "
                    f"{self.polarisation!r}"
                )
                raise CrystalError(msg)
        else:
            components = _two_components(self.polarisation)
            if (
                components is None
                or not all(cmath.isfinite(value) for value in components)
                or not any(components)
            ):
                msg = (
                    "a Jones polarisation needs two finite components, not both zero, "
                    f"got {self.polarisation!r}"
                )
                raise CrystalError(msg)
            # Adding 0j turns a -0.0 part into 0.0: one vector has one record.
            object.__setattr__(
                self, "polarisation", tuple(value + 0j for value in components)
            )
        if self.azimuth is None:
            return
        azimuth = finite_real(self.azimuth, "azimuth", CrystalError)
        if not linear or any(angle):
            msg = (
                "azimuth is kept only for 's' or 'p' at normal incidence, where the "
                f"tilts name no plane of incidence, got azimuth={self.azimuth!r} with "
                f"angle={angle!r} and polarisation={self.polarisation!r}"
            )
            raise CrystalError(msg)
        # One plane of incidence has one record. -pi and pi are one direction; 0 is
        # what None states. Nothing is reduced by pi, which would flip the field.
        turn = math.remainder(azimuth, 2 * math.pi)
        kept = math.pi if turn == -math.pi else turn
        object.__setattr__(self, "azimuth", kept or None)


@dataclass(frozen=True, eq=False)
class SampledLaunch:
    """A sampled field inside the crystal, launched as given (SEP 62 section 5.3).

    Two sampled launches compare by identity. The run's record holds everything but
    the array, which its digest stands for (section 6.6).

    The values are coefficients of the raw (unscaled) forward transforms in time and
    across the beam, so their scale depends on the grid. The run's grid must have the
    spacings and windows of the grid they were sampled on: only the shape can be
    checked, and samples from another grid of the same shape are launched with another
    energy, unrefused.

    Columns are flattened with x fastest, ``c = i_x + n_x i_y``. In both conventions
    column ``c`` holds the plane wave that travels towards the physical transverse
    wavevector ``-(k_x[i_x], k_y[i_y])`` of the grid's axes: the conventions differ by
    a conjugation and the origin of time, not in the order of the columns. For a real
    field ``e`` in V/m, shape ``(n_y, n_x, n_t)`` on the grid's nodes and times, one
    component's columns in the optics convention are::

        across = np.fft.fft2(np.fft.rfft(e, axis=-1), axes=(0, 1))
        columns = spectrum_to_optics(across.reshape(-1, n_omega), kind="field")

    with :func:`~solprop.fourier.spectrum_to_optics`. From an optics-convention
    spectrum at each node, ``spectrum``, they are
    ``n_x * n_y * np.fft.ifft2(spectrum, axes=(0, 1))``, the transform with
    ``exp(+i k . r)``. ``np.fft.fft2`` of it gives the field's mirror image, displaced
    and tilted the other way, which nothing can tell from a field meant so.

    Attributes
    ----------
    samples : numpy.ndarray
        Complex128, shape ``(n_modes, 2, n_omega)``: a read-only copy of the array
        given, on the grid's stored transverse columns, x fastest, and frequency bins.
        For "branches" the two rows are the equal-flux branch amplitudes (SEP 8
        section 4.4); for "fields" the laboratory ``E_x`` and ``E_y`` in V/m.
    kind : str
        "branches" or "fields".
    convention : str
        "optics" or "internal" (the kernel's conjugate), as the array is stated.
    gauge : str or None
        The identifier of the branch amplitudes' gauge (SEP 8 section 6.3),
        required for "branches" and None for "fields". Its value is checked where
        the launch is realised.
    digest : str
        The shape and the :func:`~solprop.coupling.plane.quantised_digest` of the
        real and imaginary parts, ``"(n_modes, 2, n_omega):<hex>"``; a value given
        is replaced by it. It is not proof against last-bit differences in a large
        array: with 40 of 53 significant bits kept, a change of one unit in the last
        place alters the rounding of about one value in 8192, so another machine's
        recomputed array gives another key and a refused resume, never a wrong
        result.

    Raises
    ------
    CrystalError
        If `kind` or `convention` is not one, the gauge does not suit the kind, or
        the array does not have three axes with a middle one of 2, is not finite or
        is all zero.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.crystal import SampledLaunch
    >>> sampled = SampledLaunch(np.ones((1, 2, 4)), "fields", "optics", None)
    >>> sampled.samples.dtype.name, sampled.digest[:10]
    ('complex128', '(1, 2, 4):')
    """

    samples: np.ndarray = field(metadata={"record": False}, repr=False)
    kind: Literal["branches", "fields"]
    convention: Literal["optics", "internal"]
    gauge: str | None
    digest: str = ""

    def __deepcopy__(self, memo: dict[int, object]) -> "SampledLaunch":
        """Return this record itself, which nothing can change.

        A copied array would be writeable, and editing it would leave the digest
        behind.

        Parameters
        ----------
        memo : dict
            The memo of :func:`copy.deepcopy`.

        Returns
        -------
        SampledLaunch
            This object.
        """
        return self

    def __post_init__(self) -> None:
        """Copy the array, refuse a malformed statement and form the digest."""
        if self.kind not in ("branches", "fields"):
            msg = f"kind must be 'branches' or 'fields', got {self.kind!r}"
            raise CrystalError(msg)
        if self.convention not in ("optics", "internal"):
            msg = f"convention must be 'optics' or 'internal', got {self.convention!r}"
            raise CrystalError(msg)
        if self.kind == "branches" and not self.gauge:
            msg = (
                "branch amplitudes mean nothing without their basis: a sampled "
                f"launch of branches needs the gauge they are stated in, got "
                f"{self.gauge!r}"
            )
            raise CrystalError(msg)
        if self.kind == "fields" and self.gauge is not None:
            msg = f"laboratory fields take no gauge, got {self.gauge!r}"
            raise CrystalError(msg)
        samples = np.array(self.samples, dtype=np.complex128)
        if samples.ndim != 3 or samples.shape[1] != 2:
            msg = (
                f"the sampled {self.kind} must have shape (n_modes, 2, n_omega), "
                f"got shape {samples.shape}"
            )
            raise CrystalError(msg)
        if not np.all(np.isfinite(samples)):
            msg = f"the sampled {self.kind} must be finite"
            raise CrystalError(msg)
        if not np.any(samples):
            msg = f"the sampled {self.kind} are all zero: there is no light to launch"
            raise CrystalError(msg)
        samples.setflags(write=False)
        object.__setattr__(self, "samples", samples)
        # Adding 0.0 turns -0.0 into 0.0, which the digest would tell apart.
        parts = np.stack([samples.real, samples.imag]) + 0.0
        object.__setattr__(self, "digest", f"{samples.shape}:{quantised_digest(parts)}")


@dataclass(frozen=True, eq=False)
class PlaneLaunch:
    """A field plane launched through the entrance face, as given (SEP 62 5.3).

    Two plane launches compare by identity. The run's record holds what tells one
    plane from another -- its medium, provenance, reference, place and a digest of its
    samples -- and not the plane (section 6.6). These parts are formed from the plane,
    and a value given for one is replaced.

    Attributes
    ----------
    plane : FieldPlane
        A line or Cartesian plane in the medium outside the entrance face. One stored
        component is polarised along the plane's x axis.
    port : str or None
        The identity of the input port the plane was coupled to
        (:func:`~solprop.coupling.coupler.couple`), which alone the launch then enters,
        or None; not recorded.
    outside : SpatialMedium
        The plane's medium.
    source : dict
        The plane's provenance record: the run, the saved plane and the history.
    reference : dict
        The plane's reference record: phase (rad), delay (s) and which are calibrated.
    digest : str
        The shape and the :func:`~solprop.coupling.plane.quantised_digest` of the
        samples' real and imaginary parts, as :attr:`SampledLaunch.digest`.
    geometry : dict
        The plane's path origin (m), normal, x axis and held shift (m), which place it
        in the run.

    Raises
    ------
    CrystalError
        If `plane` is not a :class:`~solprop.coupling.plane.FieldPlane` on a line or a
        Cartesian grid, has no medium, or holds no light.

    Examples
    --------
    >>> from solprop.coupling import FieldPlane, PlaneGeometry
    >>> from solprop.crystal.launch import PlaneLaunch
    >>> from solprop.grid import FieldGrid, LineGrid
    >>> from solprop.pulses import GaussianPulse, SpatialPulse
    >>> from solprop.spatial import SpatialMedium
    >>> beam = SpatialPulse(
    ...     GaussianPulse(wavelength=800e-9, fwhm=30e-15, energy=1e-6), 100e-6)
    >>> plane = FieldPlane.from_pulse(
    ...     beam, FieldGrid.from_limits(1e-3, 800e-9, (500e-9, 2e-6), 200e-15),
    ...     PlaneGeometry(0.0), space=LineGrid(500e-6, 32), medium=SpatialMedium())
    >>> PlaneLaunch(plane).geometry["origin"]
    [0.0, 0.0, 0.0]
    """

    plane: FieldPlane = field(metadata={"record": False}, repr=False)
    port: str | None = field(default=None, metadata={"record": False}, repr=False)
    outside: SpatialMedium = field(kw_only=True, default_factory=SpatialMedium)
    source: dict[str, object] = field(kw_only=True, default_factory=dict)
    reference: dict[str, object] = field(kw_only=True, default_factory=dict)
    digest: str = field(kw_only=True, default="")
    geometry: dict[str, object] = field(kw_only=True, default_factory=dict)

    def __deepcopy__(self, memo: dict[int, object]) -> "PlaneLaunch":
        """Return this record itself, as :class:`SampledLaunch` does.

        Parameters
        ----------
        memo : dict
            The memo of :func:`copy.deepcopy`.

        Returns
        -------
        PlaneLaunch
            This object.
        """
        return self

    def __post_init__(self) -> None:
        """Refuse a plane that cannot be launched, and form the recorded parts."""
        plane = self.plane
        if not isinstance(plane, FieldPlane):
            msg = f"plane must be a FieldPlane, got {type(plane).__name__}"
            raise CrystalError(msg)
        if plane.kind == "radial":
            msg = (
                "a crystal has no axial symmetry, so it takes no radial plane: put it "
                "on the run's Cartesian grid first, solprop.coupling.to_cartesian"
            )
            raise CrystalError(msg)
        if plane.kind != "cartesian":
            msg = (
                "a crystal launches a line or Cartesian field plane, whose columns are "
                f"plane waves, got a {plane.kind!r} plane: bring the light into free "
                "space first (Outcouple)"
            )
            raise CrystalError(msg)
        if plane.medium is None:
            msg = (
                "the plane has no medium, which must be the one outside the entrance "
                "face. A plane read from a file leaves it out: give it back with "
                "load_field_plane(path, medium=...). For one from a waveguide, state "
                "it at the exit, Outcouple(space, medium=...)"
            )
            raise CrystalError(msg)
        samples = np.asarray(plane.samples, dtype=np.complex128)
        if not np.any(samples):
            msg = "the plane holds no light to launch"
            raise CrystalError(msg)
        # Adding 0.0 turns -0.0 into 0.0, which the record would tell apart.
        parts = np.stack([samples.real, samples.imag]) + 0.0
        reference = plane.reference
        where = plane.geometry
        formed = {
            "outside": plane.medium,
            "source": plane.provenance.record(),
            "reference": {
                **reference.record(),
                "phase": reference.phase + 0.0,
                "delay": reference.delay + 0.0,
            },
            "digest": f"{samples.shape}:{quantised_digest(parts)}",
            "geometry": {
                name: [value + 0.0 for value in getattr(where, name)]
                for name in ("origin", "normal", "x_axis", "held")
            },
        }
        for name, value in formed.items():
            object.__setattr__(self, name, value)


@dataclass(frozen=True, eq=False)
class LaunchMember:
    """One beam, sampled field or field plane of a :class:`CrystalLaunch`.

    Build members through :class:`CrystalLaunch`'s constructors; a member made
    directly is checked alike. Two members compare by identity.

    Attributes
    ----------
    beam : SpatialPulse or Pulse or None
        The beam: a :class:`~solprop.pulses.SpatialPulse` for a line or Cartesian
        grid, a temporal pulse for the plane wave. Its temporal pulse's energy is
        the member's requested energy (J, J/m or J/m^2 by grid). None for a sampled
        member or a field plane.
    label : str or None
        The branch the beam is launched on ("ordinary", "extraordinary",
        "in_plane", "out_of_plane", "slow" or "fast"), or None for laboratory
        ``x``/``y`` fields, an external member, a sampled one or a field plane.
    jones : tuple of complex or None
        For laboratory fields, the optics-convention ``(x, y)`` components: a
        spatial beam's own two-component Jones vector, or the one given beside a
        temporal pulse. None for every other member.
    external : ExternalBeam or None
        How a beam from outside the crystal is aimed and polarised, or None. Such a
        beam is scalar and untilted in itself; its `displacement` is where its axis
        crosses the face, and `propz` the distance from its waist to the face.
    sampled : SampledLaunch or None
        The sampled field of a member that has no beam, or None.
    plane : PlaneLaunch or None
        The field plane of a member that is one, or None.

    Raises
    ------
    CrystalError
        Naming the beam, label or polarisation, if a check of
        :class:`CrystalLaunch` fails, or if the parts of an external or sampled
        member or of a field plane contradict each other.

    Examples
    --------
    >>> from solprop.crystal.launch import LaunchMember
    >>> from solprop.pulses import GaussianPulse
    >>> pulse = GaussianPulse(wavelength=1030e-9, fwhm=50e-15, energy=1.0)
    >>> LaunchMember(pulse, "ordinary").label
    'ordinary'
    """

    beam: SpatialPulse | Pulse | None
    label: LaunchLabel | None
    jones: tuple[complex, complex] | None = None
    external: ExternalBeam | None = None
    sampled: SampledLaunch | None = None
    plane: PlaneLaunch | None = None

    @property
    def kind(self) -> MemberKind:  # numpydoc ignore=RT01
        """What the member is, a :data:`MemberKind`."""
        if self.plane is not None:
            return "plane"
        if self.sampled is not None:
            return (
                "sampled branches"
                if self.sampled.kind == "branches"
                else "sampled fields"
            )
        if self.external is not None:
            return "external"
        return "fields" if self.label is None else "branch"

    def __post_init__(self) -> None:
        """Refuse a beam, label or polarisation the launch cannot carry."""
        beam = self.beam
        _refuse_other_records(self)
        if self.plane is not None or self.sampled is not None:
            _refuse_beside_samples(self)
            return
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
        _refuse_non_energy(cast("Pulse", temporal))
        if self.external is not None:
            _refuse_external(self)
            return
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
    """The light launched into a crystal: beams, sampled fields and field planes.

    A launch of one or more :class:`LaunchMember`, built with :meth:`branch` (or its
    shorthands :meth:`ordinary`, :meth:`extraordinary`, :meth:`slow` and
    :meth:`fast`), :meth:`fields`, :meth:`external`, :meth:`sampled` and
    :meth:`plane`, and combined with ``+``. Each beam is normalised to its own requested
    energy, and a sampled field and a field plane are used as given (module docstring);
    members with overlapping spectra then interfere, as fields do. The first field plane
    sets the run's axis and time origin (:meth:`plane`), so among planes the order
    matters. Two launches compare by identity.

    Attributes
    ----------
    members : tuple of LaunchMember
        The beams, sampled fields and field planes, at least one.

    Raises
    ------
    CrystalError
        If there is no member, a member is not a :class:`LaunchMember`, or two field
        planes were coupled to different input ports.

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
        if len({one.plane.port for one in members if one.plane and one.plane.port}) > 1:
            msg = (
                "the field planes of one launch were coupled to different input ports, "
                "and a launch enters one run: couple each to that run's input_port()"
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

    @classmethod
    def external(
        cls,
        beam: SpatialPulse | Pulse,
        *,
        angle: float | tuple[float, float],
        polarisation: Literal["s", "p"] | tuple[complex, complex],
        azimuth: float | None = None,
    ) -> "CrystalLaunch":
        """Return a launch of one beam from outside, through the entrance face.

        The beam lies in the medium outside the run's entrance face, and its energy
        is measured there, before the face (SEP 62 section 4.5).

        Parameters
        ----------
        beam : SpatialPulse or Pulse
            A spatial beam with a one-component Jones vector and no tilt, or, on the
            plane wave, a temporal pulse. Its `displacement` (m) is where its axis
            crosses the face, and its waist lies `propz` metres before the face along
            its axis. Light at the grid's reference frequency crosses the face at the
            pulse's `t0`; another colour arrives
            ``propz (1 / v_g(carrier) - 1 / v_g(reference))`` away from it, in the
            outside medium (17.7 fs for 515 nm against 800 nm over 0.5 m of air).
        angle : float or tuple of float
            The external direction in rad: two tilts ``(theta_x, theta_y)``, or one
            angle from ``z`` in ``[0, pi/2)`` with `azimuth`.
        polarisation : str or tuple of complex
            "s", "p" or a Jones vector in the beam's own transverse axes, with the
            signs :class:`ExternalBeam` states: "s" and "p" flip through normal
            incidence, a Jones vector does not.
        azimuth : float or None, optional
            The azimuth of the plane of incidence in rad, from ``x`` towards ``y``:
            required with one `angle`, refused with two tilts. Default None.

        Returns
        -------
        CrystalLaunch
            The launch of one external member.

        Raises
        ------
        CrystalError
            If `angle` and `azimuth` do not state one direction, and as
            :class:`ExternalBeam` and :class:`LaunchMember`.

        Examples
        --------
        >>> from solprop.crystal import CrystalLaunch
        >>> from solprop.pulses import GaussianPulse, SpatialPulse
        >>> beam = SpatialPulse(
        ...     GaussianPulse(wavelength=800e-9, fwhm=30e-15, energy=1e-6), 100e-6)
        >>> launch = CrystalLaunch.external(beam, angle=(0.05, 0.0), polarisation="p")
        >>> launch.members[0].external.angle
        (0.05, 0.0)
        """
        if _shape(angle) == ():
            angle = finite_real(angle, "angle", CrystalError)
            if azimuth is None:
                msg = (
                    "one angle needs the azimuth of its plane of incidence: give "
                    f"azimuth (rad), or angle as two tilts, got angle={angle!r}"
                )
                raise CrystalError(msg)
            if not 0.0 <= angle < math.pi / 2:
                msg = f"one angle must satisfy 0 <= angle < pi/2, got {angle!r}"
                raise CrystalError(msg)
            azimuth = finite_real(azimuth, "azimuth", CrystalError)
            sine = math.sin(angle)
            sines = (sine * math.cos(azimuth), sine * math.sin(azimuth))
            theta_x, theta_y = (
                0.0 if abs(value) < _NO_TILT * sine else math.asin(value)
                for value in sines
            )
            tilts = (theta_x, theta_y)
            # Within about 1e-8 rad of pi/2 the sine rounds to 1.
            if _too_steep(tilts) or _no_direction(tilts):
                msg = (
                    "the angle is too close to pi/2 to name a direction in double "
                    f"precision, got angle={angle!r} with azimuth={azimuth!r}"
                )
                raise CrystalError(msg)
            # Kept where it still says something: s or p with no tilt.
            kept = azimuth if isinstance(polarisation, str) and not any(tilts) else None
        else:
            if azimuth is not None:
                msg = (
                    "two tilts take no azimuth, which they already state: got "
                    f"angle={angle!r} with azimuth={azimuth!r}"
                )
                raise CrystalError(msg)
            tilts, kept = cast("tuple[float, float]", angle), None
        crossing = ExternalBeam(tilts, polarisation, kept)
        return cls((LaunchMember(beam, None, external=crossing),))

    @classmethod
    def sampled(
        cls,
        *,
        branches: np.ndarray | None = None,
        fields: np.ndarray | None = None,
        convention: Literal["optics", "internal"],
        gauge: str | None = None,
    ) -> "CrystalLaunch":
        """Return a launch of a sampled field inside the crystal, used as given.

        The values are raw forward-transform coefficients in time and across the beam,
        whose scale depends on the grid. The run's grid must have the same spacings
        and windows as theirs, not only the same shape, which is all that is checked.
        :class:`SampledLaunch` says which plane wave a column holds and how to transform
        a field onto the columns: an optics-convention field put through ``np.fft.fft``
        across the beam is launched as its mirror image.

        Parameters
        ----------
        branches : numpy.ndarray or None, optional
            Equal-flux branch amplitudes, shape ``(n_modes, 2, n_omega)``, the columns
            flattened with x fastest. Give this or `fields`.
        fields : numpy.ndarray or None, optional
            The laboratory ``E_x`` and ``E_y`` in V/m, the same shape.
        convention : str
            "optics" or "internal", as the array is stated.
        gauge : str or None, optional
            The identifier of the amplitudes' gauge: required with `branches`,
            refused with `fields`. Default None.

        Returns
        -------
        CrystalLaunch
            The launch of one sampled member.

        Raises
        ------
        CrystalError
            If not exactly one of `branches` and `fields` is given, and as
            :class:`SampledLaunch`.

        Examples
        --------
        >>> import numpy as np
        >>> from solprop.crystal import CrystalLaunch
        >>> launch = CrystalLaunch.sampled(
        ...     fields=np.ones((1, 2, 4)), convention="optics")
        >>> launch.members[0].sampled.kind
        'fields'
        """
        if (branches is None) == (fields is None):
            msg = "a sampled launch takes exactly one of branches and fields"
            raise CrystalError(msg)
        if branches is not None:
            sampled = SampledLaunch(branches, "branches", convention, gauge)
        else:
            sampled = SampledLaunch(
                cast("np.ndarray", fields), "fields", convention, gauge
            )
        return cls((LaunchMember(None, None, sampled=sampled),))

    @classmethod
    def plane(cls, plane: FieldPlane) -> "CrystalLaunch":
        """Return a launch of a field plane through the entrance face, as given.

        The plane comes from an earlier stage -- a crystal's exit, a fibre brought into
        free space, anything :func:`~solprop.coupling.transport` returns -- and lies in
        the medium outside the run's entrance face, on the run's transverse grid and
        time samples. It is never rescaled: set its energy on the plane, with an
        :class:`~solprop.coupling.elements.Attenuator`.

        The run's laboratory frame is the plane's own axes, against which the crystal's
        orientation is stated: a :class:`~solprop.coupling.elements.Mirror` before the
        crystal turns them. The first plane of a launch sets the run's axis, its path
        origin along its normal, and the run's time origin, the delay of its reference.
        A later plane is launched at its true position and time relative to the first's:
        moved by its held shift and the offset of its path origin, and delayed by the
        difference of the delays. The constant phase of each plane's reference is put
        into its light: the light a crystal makes depends on it. Every other member lies
        where it is requested relative to that axis and to the first plane's ``t = 0``,
        with the phase it states (SEP 62 section 4.8).

        A run with a temporal absorber refuses a plane with more than 1e-4 of its energy
        where the absorber acts, at the ends of the time window: move the pulse in the
        window, or widen it, with :func:`~solprop.coupling.remap.regrid`.

        Build the run on ``dataclasses.replace(plane.grid, length=length)``: a crystal
        is as long as its grid says, and the plane's own grid has the length of the
        stage that made the plane.

        Parameters
        ----------
        plane : FieldPlane
            A line or Cartesian plane with its medium.

        Returns
        -------
        CrystalLaunch
            The launch of one plane member.

        Raises
        ------
        CrystalError
            As :class:`PlaneLaunch`.

        Examples
        --------
        >>> from solprop.coupling import FieldPlane, PlaneGeometry
        >>> from solprop.crystal import CrystalLaunch
        >>> from solprop.grid import FieldGrid, LineGrid
        >>> from solprop.pulses import GaussianPulse, SpatialPulse
        >>> from solprop.spatial import SpatialMedium
        >>> beam = SpatialPulse(
        ...     GaussianPulse(wavelength=800e-9, fwhm=30e-15, energy=1e-6), 100e-6)
        >>> plane = FieldPlane.from_pulse(
        ...     beam, FieldGrid.from_limits(1e-3, 800e-9, (500e-9, 2e-6), 200e-15),
        ...     PlaneGeometry(0.0), space=LineGrid(500e-6, 32), medium=SpatialMedium())
        >>> pump = CrystalLaunch.external(beam, angle=(0.0, 0.0), polarisation="s")
        >>> CrystalLaunch.plane(plane) + pump
        CrystalLaunch(members=plane + external)
        """
        return cls((LaunchMember(None, None, plane=PlaneLaunch(plane)),))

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

        Raises
        ------
        CrystalError
            If the two hold field planes coupled to different input ports.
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
        """Return a one-line description: the members' labels or kinds.

        Returns
        -------
        str
            For example ``CrystalLaunch(members=ordinary + fields)``.
        """
        names = " + ".join(
            member.label or member.kind.partition(" ")[0] for member in self.members
        )
        return line("CrystalLaunch", [("members", names)])

    def _describe(self) -> tuple[str, list[tuple[str, object]]]:
        """Return the title and rows of the printed block.

        - Returns: the title and one ``(key, value)`` row per member.
        """
        rows: list[tuple[str, object]] = [
            (f"member {index}", member_text(member))
            for index, member in enumerate(self.members)
        ]
        return "CrystalLaunch: the light launched into a crystal", rows


def member_text(member: LaunchMember) -> str:
    """Return a member's description, as a printed launch shows it.

    Parameters
    ----------
    member : LaunchMember
        The member.

    Returns
    -------
    str
        Its branch, laboratory fields or direction outside (rad), then its beam; for
        a sampled member its kind, convention, gauge and digest; for a field plane its
        shape, place, reference and digest.

    Examples
    --------
    >>> from solprop.crystal import CrystalLaunch
    >>> from solprop.crystal.launch import member_text
    >>> from solprop.pulses import GaussianPulse
    >>> pulse = GaussianPulse(wavelength=1030e-9, fwhm=50e-15, energy=1.0)
    >>> member_text(CrystalLaunch.slow(pulse).members[0])[:24]
    'slow branch: GaussianPul'
    """
    if member.plane is not None:
        launched = member.plane
        reference = launched.plane.reference
        return (
            f"field plane as given: {launched.plane!r}, path origin "
            f"{launched.plane.geometry.origin!r} m, reference {reference.phase:.6g} "
            f"rad and {reference.delay:.6g} s, samples "
            f"{launched.digest.rpartition(':')[2][:12]}"
        )
    if member.sampled is not None:
        sampled = member.sampled
        gauge = "" if sampled.gauge is None else f", gauge {sampled.gauge!r}"
        return (
            f"sampled {sampled.kind} in the {sampled.convention} convention{gauge}, "
            f"as given: samples {sampled.digest}"
        )
    if member.external is not None:
        crossing = member.external
        azimuth = (
            "" if crossing.azimuth is None else f", azimuth {crossing.azimuth!r} rad"
        )
        return (
            f"from outside at {crossing.angle!r} rad, {crossing.polarisation!r}"
            f"{azimuth}: {member.beam!r}"
        )
    if member.label is not None:
        return f"{member.label} branch: {member.beam!r}"
    return f"laboratory fields {member.jones!r}: {member.beam!r}"


def _too_steep(tilts: tuple[float, ...]) -> bool:
    """Return whether a tilt reaches pi/2 in magnitude."""
    return any(abs(value) >= math.pi / 2 for value in tilts)


def _no_direction(tilts: tuple[float, ...]) -> bool:
    """Return whether the two tilts' sines leave no axial component."""
    return sum(math.sin(value) ** 2 for value in tilts) >= 1.0


def _refuse_other_records(member: LaunchMember) -> None:
    """Refuse an `external` or a `sampled` that is not the record it stands for."""
    if not isinstance(member.external, ExternalBeam | None):
        msg = f"external must be an ExternalBeam, got {type(member.external).__name__}"
        raise CrystalError(msg)
    if not isinstance(member.sampled, SampledLaunch | None):
        msg = f"sampled must be a SampledLaunch, got {type(member.sampled).__name__}"
        raise CrystalError(msg)


def _refuse_beside_samples(member: LaunchMember) -> None:
    """Refuse a sampled field or a plane beside a beam, each other or how to aim."""
    if member.plane is None:
        _refuse_beside_sampled(member)
        return
    if not isinstance(member.plane, PlaneLaunch):
        msg = (
            f"plane must be a PlaneLaunch, got {type(member.plane).__name__}: use "
            "CrystalLaunch.plane(plane)"
        )
        raise CrystalError(msg)
    parts = (member.beam, member.label, member.jones, member.external, member.sampled)
    if any(part is not None for part in parts):
        msg = (
            "a plane member holds its field itself: beam, label, jones, external and "
            f"sampled must be None, got {parts!r}"
        )
        raise CrystalError(msg)


def _refuse_beside_sampled(member: LaunchMember) -> None:
    """Refuse a sampled member that also states a beam or how to launch one."""
    parts = (member.beam, member.label, member.jones, member.external)
    if any(part is not None for part in parts):
        msg = (
            "a sampled member holds its field itself: beam, label, jones and "
            f"external must be None, got {parts!r}"
        )
        raise CrystalError(msg)


def _refuse_external(member: LaunchMember) -> None:
    """Refuse an external member with a label, a jones or a beam that aims itself."""
    if member.label is not None or member.jones is not None:
        msg = (
            "a member from outside takes its polarisation from its ExternalBeam: "
            f"label and jones must be None, got {member.label!r} and {member.jones!r}"
        )
        raise CrystalError(msg)
    beam = member.beam
    if isinstance(beam, SpatialPulse) and (any(beam.tilt) or len(beam.jones) != 1):
        msg = (
            "a beam from outside takes its direction from angle and its polarisation "
            "from polarisation: its SpatialPulse is untilted with a one-component "
            f"jones, got tilt={beam.tilt!r} and jones={beam.jones!r}"
        )
        raise CrystalError(msg)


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


def _shape(value: object) -> tuple[int, ...] | None:
    """Return a value's shape as an array, ``None`` for a ragged sequence."""
    try:
        return np.shape(cast("np.ndarray", value))
    except ValueError:
        return None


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
