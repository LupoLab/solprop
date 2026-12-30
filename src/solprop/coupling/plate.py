# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

r"""A linear plate as an element between planes (SEP 62 section 4.7).

:class:`LinearPlate` takes a plane through a waveplate, a compensator, a window or a
tilted slab. Every plane wave of a Cartesian or line plane is solved exactly by
:class:`~solprop.crystal.plate.PlateSolver`, and a radial plane takes one matrix a ring
(:func:`~solprop.coupling.plate_radial.radial_plate`). This module decides which waves
those are, what is moved out of the field into the plane's reference and position, and
what must be refused or warned of.

**From face to face.** The input plane passes through the point where the beam's axis
meets the entrance face, the output plane through the exit-face point opposite,
:math:`d\cos\alpha` downstream and :math:`d\sin\alpha` aside. In the input's window
coordinates the field that leaves is, in the optics convention,

.. math::

    \mathbf E'(\omega,\boldsymbol\kappa)=
    e^{-i(\phi_0+\omega\tau_0)}\,
    e^{-i\boldsymbol\kappa\cdot(\hat{\mathbf n}_\perp d-\boldsymbol\Delta)}\,
    J(\omega,\boldsymbol\kappa)\,\mathbf E(\omega,\boldsymbol\kappa),

with :math:`J` the plate's matrix, :math:`\phi_0` and :math:`\tau_0` the phase and
delay that go to the plane's reference, and :math:`\boldsymbol\Delta` the shift that is
held or removed. The stored spectrum is the conjugate, on the axis
:math:`\mathbf k=-\boldsymbol\kappa`.

**The energy.** What enters is shared out per plane wave, by its axial flux: what the
faces reflect, what the bulk absorbs and what is totally reflected are losses of the
plate; light that it cannot carry is removed and, above 1e-4 of the energy, refused.
"""

import math
import warnings
from collections.abc import Sequence
from dataclasses import KW_ONLY, dataclass, field
from typing import Final, Literal, NamedTuple, NoReturn

import numpy as np
from jaxtyping import Complex, Float

from solprop import fourier
from solprop._process import parallel_rows
from solprop._validation import PACKAGE_FILES, choice, finite_real, positive
from solprop.constants import C
from solprop.coupling._measure import (
    ReportExtras,
    close_report,
    edge_share,
    measure_energy,
    plane_flux,
    same_medium,
)
from solprop.coupling.flux import column_flux
from solprop.coupling.plate_radial import (
    SAMPLE_BYTES,
    radial_plate,
    rms_radius,
)
from solprop.coupling.plate_wrap import (
    ModeMoves,
    late_share,
    mode_parts,
    shifted_shares,
)
from solprop.coupling.position import (
    crossing_shares,
    judge_crossing,
    translation_factor,
)
from solprop.coupling.state import ElementReport, ElementResult, SpatialState
from solprop.crystal.face import (
    GRAZING_COSINE,
    LARGEST_LOSS,
    FaceModel,
    inhomogeneity,
)
from solprop.crystal.medium import CrystalMedium, CrystalOrientation
from solprop.crystal.plate import (
    PlateCentre,
    PlateReference,
    PlateSolver,
    PlateTransfer,
    reference_branch,
    tilt_rotation,
)
from solprop.exceptions import (
    CouplingError,
    CrystalError,
    MaterialError,
    WindowDelayWarning,
    WindowShiftWarning,
)
from solprop.grid import FreeGrid, LineGrid, RadialGrid
from solprop.spatial import SpatialMedium

__all__ = ["LinearPlate"]

_BLOCK = 16384
"""Plane waves solved in one call, whatever the thread count."""
_UNMOVED = 1e-12
"""Displacement that counts as none, m: the solver leaves some 1e-20 of its rounding."""
_UNMODELLED: Final = 1e-4
"""Energy share above which light that the plate cannot carry is refused."""
_WEAK: Final = 1e-4
"""Largest content floor that a message offers.

A floor cuts the beam's own wings too: at 1e-3 what is left can fail the edge check.
"""
_RANGE_FLOOR: Final = 1e-12
"""Largest share of the strongest sample dropped where a medium has no index."""
_LATE: Final = 1e-6
"""Energy share moved out of the time window above which the plate warns."""
_SHIFTED: Final = 1e-4
"""The same across the beam. A hard edge alone reads up to 2e-4 with 128 nodes."""
_MODES: Final = ("slow", "fast")


@dataclass(frozen=True, eq=False)
class LinearPlate:
    r"""A plate of a crystal or an isotropic medium, tilted or not, between equal media.

    An element of :func:`~solprop.coupling.transport`, exact for every plane wave of a
    Cartesian or line plane: refraction, birefringence, walk-off, dispersion and
    diffraction inside the plate, and its faces' losses. It goes from face to face, with
    no air of its own: the output plane lies ``thickness * cos(angle)`` downstream.

    A radial plane takes an untilted plate only. Its field is kept axisymmetric, by one
    matrix a ring that is exact on the axis and keeps each ring's energy; the error of
    that, computed from the plane's own light, is reported and warned of. It is exact
    for an isotropic plate with reflectionless faces, and drops a birefringent one's
    walk-off (SEP 62 section 4.7).

    A scalar plane stays scalar only through an isotropic plate with reflectionless
    faces; any other gives it two components.

    Attributes
    ----------
    medium : solprop.crystal.CrystalMedium or solprop.spatial.SpatialMedium
        The plate's material. A crystal's nonlinear terms are not used. An isotropic
        medium is homogeneous and may absorb.
    thickness : float
        ``d`` in m, along the plate's normal, positive.
    outside : solprop.spatial.SpatialMedium
        The homogeneous medium on both sides, which must be the plane's.
    face : {"reflectionless", "fresnel"}
        The model of the two faces: ideal coatings, or bare faces.
    orientation : solprop.crystal.CrystalOrientation or None
        A crystal's orientation in the plate's frame, whose z is the normal and whose x
        and y are the plane's own when untilted; None for an isotropic medium.
    tilt : tuple or None
        ``(axis, angle)``: the axis ``"x"``, ``"y"`` or an ``(x, y)`` direction in the
        plane's own axes, and the right-handed angle in rad, below ``pi / 2`` in size. A
        positive angle about ``"y"`` moves the beam towards +x. Held as a unit axis with
        the sign on the angle, None for no tilt. Default None. On a line the axis is y.
    reference : {"slow", "fast", "x", "y"} or float
        Whose group delay and phase, at the carrier on the axis, go to the plane's
        reference: a mode's, by speed or as the one that carries at least 90 % of light
        polarised along the plane's own x or y; or a stated group delay in s, with no
        phase. Default ``"slow"``.
    displacement : {"origin", "window", "recentre"}
        What becomes of the reference mode's sideways shift: held in the plane's
        geometry with the beam centred in the window (``"origin"``, the default), left
        in the field (``"window"``), or removed as if the optics behind were realigned
        (``"recentre"``). A stated delay names no mode, and the slow mode's shift is
        then taken. A shift of at most 1e-12 m stays in the field whichever is chosen,
        and is reported as zero under ``held_shift`` and ``recentred``. A radial plane
        holds no shift, and all three are the same there.
    content_floor : float
        Plane waves at or below this share of the strongest one's energy are dropped,
        in [0, 1). Default 0: every wave with light is solved.
    warning_level : float
        On a radial plane, the rms relative field error above which the plate warns.
        Default 1e-3. A Cartesian or line plane has no such error.
    edge_tolerance : float
        Largest share of the light that may leave the space window, or lie in its outer
        band behind the plate. Default 1e-4.

    Raises
    ------
    CrystalError
        If a field is not as above.

    Notes
    -----
    The report's ``diagnostics`` hold, in SI units, energies in J (J/m on a line) and
    NaN where a mode has no such value (on a biaxial crystal's optic axis):

    - for each mode, ``slow`` and ``fast``, at the carrier on the beam's axis:
      ``group_delay_slow``; ``transmission_slow``, the energy fraction that passes both
      faces and the bulk of light in the mode's own polarisation (an isotropic plate has
      no such modes: ``slow`` is then light polarised along x and ``fast`` along y);
      ``displacement_slow_x`` and ``_y``; ``round_trip_delay_slow``, by which a pulse
      reflected at both faces follows the main one;
    - ``reference_branch`` (0 slow, 1 fast, NaN for a stated delay),
      ``reference_share`` of the light polarised along x or y where that names the
      mode, ``delay_removed``, ``phase_removed``, and ``branch_kink_delay`` (as a group
      index) and ``branch_kink_shift`` (rad), which are large at an optic axis;
    - ``axial_advance``; ``translation_x`` and ``_y``, the exit-face point's; and of the
      reference mode's shift ``held_shift_x``, ``side_shift_x`` (how far the beam moved
      in space, zero when recentred) and ``recentred_x`` (the move that took the shift
      away, so against it, as :class:`~solprop.coupling.off_axis.Recentre` gives it),
      each with its ``_y``. On an optic axis the side shift is the modes' mean;
    - ``face_loss``, ``absorbed`` and ``totally_reflected``, which add up to the
      specified loss; ``out_of_range_energy`` where a medium has no real index or a
      crystal's models do not reach, at most 1e-12 (or `content_floor`) of the
      strongest plane wave in each wave, more being refused; ``floor_energy`` below the
      content floor; and ``evanescent_energy``, the ``n |E|^2`` of waves that decay
      outside and carry no flux. Light where the *outside* medium has no index carries
      none either: ``out_of_range_energy`` holds its ``|E|^2`` at an index of one, which
      is not part of the report's ``removed``;
    - ``back_facing_share`` that would meet the other face, ``grazing_share`` within
      5.7 degrees of a face outside or inside, and ``masked_share`` with only one
      propagating wave inside: the three (without grazing under ``"fresnel"``) may add
      up to 1e-4;
    - ``wrap_share_space``, the input that the modes' shifts at the beam's centre carry
      past the window's edge; ``delay_wrap_share`` and ``shift_wrap_share_x`` and
      ``_y``, the energy that leaves the window when every wave moves by its own delay
      and shift, by its split into the two modes on entry and without the faces' own
      losses: with Fresnel faces wrong by about the relative difference of their
      transmittances; ``edge_share`` of the
      output; and ``solved_samples``;
    - on a radial plane only, ``radial_error_estimate``, the rms relative field error,
      the ``radial_azimuths`` a ring behind it, and ``walkoff_over_radius_slow`` and
      ``_fast`` with ``light_share_slow`` and ``_fast``: each mode's walk-off over the
      beam's rms radius, and its share of the light.

    Examples
    --------
    A beam through 1 mm of glass at 30 degrees moves by ``d sin(a - b) / cos(b)``:

    >>> import numpy as np
    >>> from solprop.coupling import FieldPlane, LinearPlate, PlaneGeometry, transport
    >>> from solprop.grid import EnvelopeGrid, LineGrid
    >>> from solprop.pulses import GaussianPulse, SpatialPulse
    >>> from solprop.spatial import SpatialMedium
    >>> air = SpatialMedium(material=1.0 + 0j)
    >>> pulse = GaussianPulse(wavelength=1e-6, fwhm=100e-15, energy=1e-6)
    >>> plane = FieldPlane.from_pulse(SpatialPulse(pulse, 100e-6),
    ...     EnvelopeGrid.from_limits(0.1, 1e-6, (900e-9, 1100e-9), 600e-15),
    ...     PlaneGeometry(0.0), space=LineGrid(500e-6, 32), medium=air)
    >>> plate = LinearPlate(SpatialMedium(material=1.5 + 0j), 1e-3, outside=air,
    ...     face="reflectionless", tilt=("y", np.pi / 6))
    >>> after, report = transport(plane, [plate])
    >>> f"{after.geometry.held[0] * 1e3:.4f} mm, {after.geometry.z * 1e3:.4f} mm"
    '0.1938 mm, 0.8660 mm'
    >>> known = report.elements[0].diagnostics
    >>> f"{known['delay_removed'] * 1e12:.3f} ps"
    '4.717 ps'
    """

    medium: CrystalMedium | SpatialMedium
    thickness: float
    _: KW_ONLY
    outside: SpatialMedium
    face: FaceModel
    orientation: CrystalOrientation | None = None
    tilt: tuple[Literal["x", "y"] | tuple[float, float], float] | None = None
    reference: PlateReference = "slow"
    displacement: Literal["origin", "window", "recentre"] = "origin"
    content_floor: float = 0.0
    warning_level: float = 1e-3
    edge_tolerance: float = 1e-4
    _solver: PlateSolver = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Refuse a plate that is none, and hold each tilt in one form."""
        tilt = _one_tilt(self.tilt)
        solver = PlateSolver(
            medium=self.medium,
            thickness=self.thickness,
            outside=self.outside,
            face=self.face,
            orientation=self.orientation,
            rotation=np.eye(3) if tilt is None else tilt_rotation(*tilt),
        )
        reference = self.reference
        if isinstance(reference, str):
            choice(reference, "reference", ("slow", "fast", "x", "y"), CrystalError)
        else:
            reference = finite_real(reference, "reference", CrystalError)
        stores = ("origin", "window", "recentre")
        choice(self.displacement, "displacement", stores, CrystalError)
        floor = finite_real(self.content_floor, "content_floor", CrystalError)
        if not 0.0 <= floor < 1.0:
            msg = f"content_floor must be a share in [0, 1), got {floor!r}"
            raise CrystalError(msg)
        for name, value in (
            ("tilt", tilt),
            ("thickness", solver.thickness),
            ("reference", reference),
            ("content_floor", floor),
            ("warning_level", self._level("warning_level")),
            ("edge_tolerance", self._level("edge_tolerance")),
            ("_solver", solver),
        ):
            object.__setattr__(self, name, value)

    def _level(self, name: str) -> float:
        """Return a level, refused unless positive."""
        return positive(getattr(self, name), name, CrystalError, reject_bool=True)

    def apply(self, state: SpatialState) -> ElementResult:
        """Take a plane through the plate.

        Parameters
        ----------
        state : SpatialState
            The input plane, in the medium `outside`.

        Returns
        -------
        ElementResult
            The output plane and the report (class docstring).

        Raises
        ------
        CouplingError
            If the plane lies in another medium; if it is a line and the tilt is not
            about y, or radial and the plate is tilted or the plane holds a shift; if
            the outside medium or the plate absorbs too strongly for faces that take
            the real index; if a mode's shift would carry light round the window; if
            more than 1e-4 of the energy is light that the plate cannot carry; or if
            the output fills the window's outer band.
        CrystalError
            If the plate has no index at the grid's reference wavelength, or does not
            carry the central wave there; if `reference`
            names no mode there; or if a medium has no index where there is light.

        Warns
        -----
        RadialPlateWarning
            If a radial plane's field error exceeds `warning_level`.
        WindowDelayWarning
            If the plate moves more than 1e-6 of the energy out of the time window.
        WindowShiftWarning
            If it moves more than 1e-4 of the energy out of the space window.
        """
        self._check_plane(state)
        space, omega0 = state.space, float(state.grid.omega0)
        frame = self._frame(self._centre(omega0), omega0, space)
        light = _Light.of(state)
        solvable = self._solvable(light)
        self._check_losses(light, solvable.bins)
        wrapped, own = 0.0, {}
        if isinstance(space, FreeGrid):
            wrapped = self._check_wrap(light, space, frame, omega0)
            waves = _Waves(self._solver, light, space, solvable, frame)
            spectrum, counts = waves.solve()
            moves = waves.moves
            del waves
        else:
            spectrum, counts, moves, own = self._rings(light, space, solvable, frame)
        shares = counts.shares(light.total)
        self._check_carried(shares)
        late, aside = 0.0, (0.0, 0.0)
        if solvable.samples.size:
            late = late_share(moves, frame.delay, light.window[0])
            if isinstance(space, FreeGrid):
                aside = shifted_shares(moves, frame.removed, space)
        self._warn(late, aside, counts, light)
        del moves  # with the spectrum below, twice the plane that comes after

        held = (0.0, 0.0) if self.displacement == "recentre" else frame.removed
        after = state.with_spectrum(
            spectrum, held=(state.held[0] + held[0], state.held[1] + held[1])
        )
        del spectrum
        edge = edge_share(after)
        self._check_edge(edge)
        known = {
            **self._mode_report(frame, omega0),
            **self._geometry_report(frame, held),
            "face_loss": counts.face_loss if self.face == "fresnel" else 0.0,
            "absorbed": counts.absorbed,
            "totally_reflected": counts.totally_reflected,
            "out_of_range_energy": solvable.out_of_range + float(np.sum(light.dark[1])),
            "floor_energy": solvable.floor_energy,
            "evanescent_energy": light.decaying + counts.evanescent,
            **shares,
            "wrap_share_space": wrapped,
            "delay_wrap_share": late,
            "shift_wrap_share_x": aside[0],
            "shift_wrap_share_y": aside[1],
            "edge_share": edge,
            "solved_samples": solvable.samples.size * own.get("radial_azimuths", 1.0),
            **own,
        }
        return ElementResult(
            after, self._account(state, after, solvable, counts, known)
        )

    # ------------------------------------------------------------ before the solve

    def _check_plane(self, state: SpatialState) -> None:
        """Refuse a plane that the plate cannot take."""
        varies = inhomogeneity(state.medium)
        if varies or not same_medium(state.medium, self.outside, state.grid):
            msg = (
                "the plate's outside medium is not the plane's"
                + (f", which is not homogeneous: {varies}" if varies else "")
                + ". Bring the plane into it first, through a PlanarInterface, or name "
                "the plane's own medium"
            )
            raise CouplingError(msg)
        space = state.space
        if isinstance(space, RadialGrid) and (self.tilt or any(state.held)):
            what = (
                "a tilted plate moves the beam"
                if self.tilt
                else f"a held shift of {state.held} m puts the beam"
            )
            msg = (
                f"{what} off the axis of a radial plane, which cannot hold it: use a "
                "Cartesian plane (FreeGrid)"
            )
            raise CouplingError(msg)
        if isinstance(space, LineGrid) and self.tilt and self.tilt[0] != (0.0, 1.0):
            msg = (
                "a line plane is uniform in y and takes a plate tilted about y only: a "
                f"tilt about {self.tilt[0]} moves the beam in y. Use a Cartesian plane "
                "(FreeGrid)"
            )
            raise CouplingError(msg)

    def _frame(
        self, centre: PlateCentre, omega0: float, space: RadialGrid | FreeGrid
    ) -> "_Frame":
        """Return what goes from the field to the plane's reference and position.

        A radial plane holds no shift, and a line, uniform in y, none in y.
        """
        reference = self.reference
        stated = not isinstance(reference, str)
        branch, share, degenerate = 0, math.nan, False
        try:
            named = reference if isinstance(reference, str) else "slow"
            branch, share = reference_branch(centre, named)
        except CrystalError:
            if not (stated and self.displacement == "window"):
                raise
            degenerate = True
        if not isinstance(reference, str):
            delay, phase = reference, 0.0
        else:
            delay = float(centre.delay[branch])
            phase = float(centre.phase[branch]) - omega0 * delay
        shift = np.mean(centre.shift, axis=0) if degenerate else centre.shift[branch]
        moved = (
            0.0 if isinstance(space, RadialGrid) else float(shift[0]),
            0.0 if isinstance(space, RadialGrid | LineGrid) else float(shift[1]),
        )
        return _Frame(
            centre=centre,
            branch=math.nan if stated else float(branch),
            share=share,
            degenerate=degenerate,
            delay=delay,
            phase=phase,
            moved=moved,
            # A shift of rounding stays in the field, exactly, and is not written down.
            removed=(0.0, 0.0)
            if self.displacement == "window" or max(map(abs, moved)) <= _UNMOVED
            else moved,
        )

    def _centre(self, omega0: float) -> PlateCentre:
        """Return the plate's modes at the carrier; refuse one outside its models."""
        wavelength = 2 * np.pi * C / omega0
        if isinstance(self.medium, CrystalMedium):
            for model in self.medium.permittivity:
                shortest, longest = model.wavelength_range
                if not shortest <= wavelength <= longest:
                    msg = (
                        f"{self.label}: the grid's reference wavelength, "
                        f"{1e9 * wavelength:.4g} nm, is outside the range of "
                        f"{model.name}, {1e9 * shortest:.4g} to "
                        f"{1e9 * longest:.4g} nm. The plate's delay and shift are "
                        "given there, whether or not there is light: build the "
                        "plane on a grid referred to a wavelength inside that range"
                    )
                    raise CrystalError(msg)
        return self._solver.centre(omega0)

    def _check_losses(self, light: "_Light", bins: np.ndarray) -> None:
        """Refuse absorption that the faces, which take real indices, do not model.

        They are right to ``|Im n| / (Re n cos^2)``, with the cosine to the face's
        normal in that medium (SEP 62 section 4.4), averaged here over the energy. A
        wave that does not enter the medium does not count.

        - ``bins``: where both media have an index.
        """
        lit = np.flatnonzero(np.any(light.energy > 0.0, axis=0) & bins)
        media = {"outside": self.outside, "plate's": self.medium}
        for name, medium in media.items():
            if isinstance(medium, CrystalMedium) or not lit.size:
                continue
            index = medium.index(light.omega[lit])
            loss = np.abs(np.imag(index)) / np.real(index)
            if not np.any(loss):
                continue
            wave = light.wave[lit]
            cosine = _cosine_outside(
                self._solver.rotation, light.k_x[:, None], light.k_y[:, None], wave
            )
            ratio = wave / (np.real(index) * light.omega[lit] / C)
            square = 1.0 - (1.0 - cosine**2) * ratio**2
            enters = (cosine > 0.0) & (square > 0.0)
            oblique = np.divide(
                light.energy[:, lit], square, out=np.zeros_like(square), where=enters
            )
            shares = loss * np.sum(oblique, axis=0) / light.total
            average = float(np.sum(shares))
            if average <= LARGEST_LOSS:
                continue
            worst = int(np.argmax(shares))
            msg = (
                f"the {name} medium absorbs the light at the plate's faces, which take "
                "its real index: |Im n| / (Re n cos^2(theta)), averaged over the "
                f"energy, is {average:.3e}, above {LARGEST_LOSS:g}, most of it from "
                f"the light at {_nanometres(light.omega[lit[worst]])} nm, where "
                f"|Im n| / Re n is {loss[worst]:.3e}. Keep the light clear of that "
                "wavelength, or state a medium with a real index if its absorption is "
                "to be neglected"
            )
            raise CouplingError(msg)

    def _solvable(self, light: "_Light") -> "_Solvable":
        """Choose the plane waves to solve; refuse light where a medium has no index.

        A band often reaches beyond a crystal's index models, or to colours where a
        glass's formula gives no real index, with nothing but a pulse's rounding there.
        """
        energy, floor = light.energy, self.content_floor
        peak = float(np.max(energy, initial=0.0))
        inside = np.ones(light.omega.size, dtype=bool)
        none = "has no real index there"
        causes = [("the outside medium " + none, ~light.known, light.dark)]
        weight = np.array([np.max(energy, axis=0, initial=0.0), np.sum(energy, axis=0)])
        if isinstance(self.medium, CrystalMedium):
            wavelength = 2 * np.pi * C / light.omega
            for model in self.medium.permittivity:
                shortest, longest = model.wavelength_range
                missing = (wavelength < shortest) | (wavelength > longest)
                why = (
                    f"{model.name} is outside its model's range, "
                    f"{1e9 * shortest:.4g} to {1e9 * longest:.4g} nm"
                )
                causes.append((why, missing, weight))
        else:
            missing = np.any(energy > 0.0, axis=0)
            missing[missing] = ~_has_index(self.medium, light.omega[missing])
            causes.append(("the plate's medium " + none, missing, weight))
        for why, missing, (strongest, sums) in causes:
            inside &= ~missing
            if np.any(strongest[missing] > max(_RANGE_FLOOR, floor) * peak):
                self._refuse_unknown(why, light, peak, strongest * missing, sums)
        above = energy > floor * peak
        return _Solvable(
            bins=inside,
            samples=np.flatnonzero(above & inside),
            floor_energy=float(np.sum(energy[~above & inside])),
            out_of_range=float(np.sum(energy[:, ~inside])),
        )

    def _refuse_unknown(
        self,
        why: str,
        light: "_Light",
        peak: float,
        strongest: np.ndarray,
        sums: np.ndarray,
    ) -> NoReturn:
        """Refuse light at colours where a medium has no index.

        - ``strongest``, ``sums``: per bin, the strongest plane wave, J, zero where
          there is an index, and the sum of all, J.
        """
        worst = int(np.argmax(strongest))
        share = np.sum(sums[strongest > 0.0]) / (light.total + np.sum(light.dark[1]))
        level = strongest[worst] / peak if peak else math.inf
        where = _nanometres(light.omega[worst])
        msg = (
            f"{self.label}: {share:.3e} of the energy lies at colours that the "
            f"plate cannot carry, most strongly near {where} nm: {why}. The strongest "
            f"plane wave there holds {level:.3e} of the field's strongest, above "
            f"{max(_RANGE_FLOOR, self.content_floor):g}. Keep the light clear of these "
            "colours, or state a medium with an index there"
        )
        if 1.01 * level < _WEAK:
            msg += (
                "; or drop every plane wave as weak as that, the beam's own weak waves "
                f"included, with content_floor={1.01 * level:.3g}"
            )
        raise CrystalError(msg)

    def _check_wrap(
        self, light: "_Light", space: FreeGrid, frame: "_Frame", omega0: float
    ) -> float:
        """Refuse a plate that would carry a mode's light round the space window.

        Each mode's part of the input is moved, unwrapped, by the mode's shift at the
        carrier and the beam's mean wavevector. The whole field moved by a period looks
        untouched afterwards, so this comes before the solve.

        - Returns: the share carried past the window's edge.
        """
        if light.total == 0.0:
            return 0.0
        kappa = [np.array(float(one)) for one in light.mean_kappa()]
        near = self._solver.solve(np.array([omega0]), np.array(0), *kappa, moves=True)
        assert near.shift is not None
        shift = near.shift if near.live else frame.centre.shift
        contents = light.mode_contents(space, frame.centre.axes)

        def crossing(removed: Sequence[float]) -> tuple[bool, float, float]:
            """Return whether the window holds the moves, and the shares it loses."""
            shares = crossing_shares(contents, space, shift - np.asarray(removed))
            admitted, _ = judge_crossing(shares, self.edge_tolerance)
            return admitted, shares[0], shares[2]

        fits, after, past = crossing(frame.removed)
        if fits:
            return past
        places = " and ".join(
            f"({_microns(x)}, {_microns(y)}) um for the {mode} mode"
            for mode, (x, y) in zip(_MODES, shift, strict=True)
        )
        msg = (
            f"the plate moves {after:.3e} of the light beyond the space window less "
            f"its outer band and {past:.3e} past its edge (edge_tolerance "
            f"{self.edge_tolerance:.1e}), where it would come back in at the other "
            f"side: the beam's shift is {places}"
        )
        if any(frame.removed):
            x, y = map(_microns, frame.removed)
            msg += f", of which ({x}, {y}) um is kept out of the window"
        msg += ". Use a wider window"
        if not (any(frame.removed) or frame.degenerate) and crossing(frame.moved)[0]:
            msg += (
                ", or keep the reference mode's shift in the plane's geometry with "
                "displacement='origin'"
            )
        raise CouplingError(msg)

    # -------------------------------------------------------------- a radial plane

    def _rings(
        self,
        light: "_Light",
        space: RadialGrid,
        solvable: "_Solvable",
        frame: "_Frame",
    ) -> tuple[np.ndarray, "_Counts", ModeMoves, dict[str, float]]:
        """Take the light through an untilted plate, one matrix a ring.

        - Returns: the stored spectrum behind the plate, the energies, the moves of each
          azimuth, and the numbers that a radial plane adds to the report.
        """
        n_r, n_pol, n_omega = light.spectrum.shape
        taken = np.zeros(light.energy.shape, dtype=bool)
        taken.flat[solvable.samples] = True
        optics = np.zeros((n_r, 2, light.bins.size), complex)
        optics[:, :n_pol] = np.conj(light.spectrum[:, :, light.bins]) * taken[:, None]
        rings = radial_plate(
            self._solver,
            np.asarray(space.k_r),
            light.omega,
            optics,
            light.energy * taken,
            radius=rms_radius(space, np.conj(optics), light.content),
            warning_level=self.warning_level,
        )
        affine = np.exp(1j * (frame.phase + light.omega * frame.delay))
        n_out = _components(self._solver, n_pol)
        out = np.zeros((n_r, n_out, n_omega), complex)
        out[:, :, light.bins] = np.conj(rings.field[:, :n_out]) * affine
        lost = rings.losses
        counts = _Counts(
            face_loss=lost.faces,
            absorbed=lost.absorbed,
            totally_reflected=lost.totally_reflected,
            masked=lost.masked,
            back_facing=0.0,
            evanescent=lost.evanescent,
            grazing=rings.grazing,
            far=_far_in_time(rings.moves, light, frame.delay),
        )
        own = {
            "radial_error_estimate": rings.error,
            "radial_azimuths": float(rings.azimuths),
        }
        for at, mode in enumerate(_MODES):
            own[f"walkoff_over_radius_{mode}"] = float(rings.walk_off[at])
            own[f"light_share_{mode}"] = float(rings.shares[at])
        return out, counts, rings.moves, own

    # ------------------------------------------------------------- after the solve

    def _check_carried(self, shares: dict[str, float]) -> None:
        """Refuse more than a little light that the plate cannot carry."""
        fresnel = self.face == "fresnel"
        parts = {
            "back_facing_share": (
                "travels away from the plate's entrance face and would meet its other "
                "face",
                "reduce the tilt or the beam's divergence",
            ),
            "grazing_share": (
                "grazes a face, outside or inside, where no coating is without "
                "reflection",
                "use bare faces, face='fresnel', or a smaller angle",
            ),
            "masked_share": (
                "enters the crystal as only one of its two waves, or grazes the face "
                "inside",
                "reduce the angle to the plate's normal",
            ),
        }
        if fresnel:
            del parts["grazing_share"]
        total = sum(shares[name] for name in parts)
        if total <= _UNMODELLED:
            return
        told = [(shares[name], *parts[name]) for name in parts if shares[name] > 0.0]
        msg = (
            f"the plate cannot carry {total:.3e} of the energy, above "
            f"{_UNMODELLED:g}: "
            + "; ".join(f"{share:.3e} {what} ({how})" for share, what, how in told)
        )
        raise CouplingError(msg)

    def _warn(
        self,
        late: float,
        aside: tuple[float, float],
        counts: "_Counts",
        light: "_Light",
    ) -> None:
        """Warn of light that leaves the window in time or across the beam."""
        if late > _LATE:
            where, move = counts.furthest(0, light.omega, late * light.total)
            msg = (
                f"the plate moves {late:.3e} of the energy out of the time window of "
                f"{light.window[0]:.4g} s, most strongly near {where} nm, by "
                f"{move:.3g} s from the delay it removes. That light wraps round the "
                "window and is read at a wrong time. Use a longer time window or, for "
                "a pulse displaced as a whole, reference=<its arrival in seconds>. "
                "Neither helps light that fills the window however long it is, such as "
                "a noise floor: a part of it always wraps, and it reads the same after"
            )
            warnings.warn(WindowDelayWarning(msg), skip_file_prefixes=PACKAGE_FILES)
        for axis, share in enumerate(aside):
            if share <= _SHIFTED:
                continue
            where, move = counts.furthest(1 + axis, light.omega, share * light.total)
            msg = (
                f"the plate moves {share:.3e} of the energy out of the window in "
                f"{'xy'[axis]}, most strongly near {where} nm, by {move:.3g} m. That "
                "light comes back in at the other side. Use a wider window. A beam "
                "with a hard edge reads up to 2e-4 with 128 nodes across the window, "
                "and 9e-4 with 64, where nothing leaves: soften the edge or refine the "
                "grid"
            )
            warnings.warn(WindowShiftWarning(msg), skip_file_prefixes=PACKAGE_FILES)

    def _check_edge(self, edge: float) -> None:
        """Refuse an output that fills the window's outer band."""
        if edge <= self.edge_tolerance:
            return
        msg = (
            f"behind the plate {edge:.3e} of the field lies in the window's outer band "
            f"(edge_tolerance {self.edge_tolerance:.1e}), where a periodic grid wraps "
            "it: use a wider window"
        )
        raise CouplingError(msg)

    # ------------------------------------------------------------------ the report

    def _mode_report(self, frame: "_Frame", omega0: float) -> dict[str, float]:
        """Return the modes' and the reference's numbers."""
        centre = frame.centre
        zero = np.array(0.0)
        wave = self._solver.solve(np.array([omega0]), np.array(0), zero, zero)
        entering = wave.forward @ centre.axes
        passed = np.sum(np.abs(wave.middle @ entering) ** 2, axis=0)
        passed /= np.sum(entering**2, axis=0)
        known: dict[str, float] = {}
        for at, mode in enumerate(_MODES):
            values = {
                f"group_delay_{mode}": centre.delay[at],
                f"transmission_{mode}": passed[at],
                f"displacement_{mode}_x": centre.shift[at, 0],
                f"displacement_{mode}_y": centre.shift[at, 1],
                f"round_trip_delay_{mode}": centre.round_trip[at],
            }
            known |= dict.fromkeys(values, math.nan) if frame.degenerate else values
        return known | {
            "reference_branch": frame.branch,
            "reference_share": frame.share,
            "delay_removed": frame.delay,
            "phase_removed": frame.phase,
            "branch_kink_delay": centre.kink_delay,
            "branch_kink_shift": centre.kink_shift,
        }

    def _geometry_report(
        self, frame: "_Frame", held: tuple[float, float]
    ) -> dict[str, float]:
        """Return where the output plane lies and where the beam went."""
        normal = self.thickness * self._solver.rotation[:, 2]
        recentred = self.displacement == "recentre"
        nowhere = (0.0, 0.0)
        pairs = {
            "translation": normal[:2],
            "held_shift": held,
            "side_shift": nowhere if recentred else frame.moved,
            # The move, as Recentre reports it: against the shift.
            "recentred": tuple(0.0 - one for one in frame.removed)
            if recentred
            else nowhere,
        }
        return {"axial_advance": normal[2]} | {
            f"{name}_{axis}": pair[at]
            for name, pair in pairs.items()
            for at, axis in enumerate("xy")
        }

    def _account(
        self,
        state: SpatialState,
        after: SpatialState,
        solvable: "_Solvable",
        counts: "_Counts",
        known: dict[str, float],
    ) -> ElementReport:
        """Close the plate's energy account."""
        # One NaN object: a report then equals another of the same plate.
        numbers = {
            name: math.nan if math.isnan(value) else float(value)
            for name, value in known.items()
        }
        removed = (
            solvable.out_of_range
            + solvable.floor_energy
            + counts.masked
            + counts.back_facing
            + counts.evanescent
        )
        return close_report(
            self.label,
            measure_energy(state, plane_flux(state)),
            measure_energy(after, plane_flux(after)),
            specified_loss=numbers["face_loss"]
            + numbers["absorbed"]
            + numbers["totally_reflected"],
            removed=removed,
            extras=ReportExtras(diagnostics=numbers),
        )

    @property
    def label(self) -> str:  # numpydoc ignore=RT01
        """The plate's name in a report and in a plane's history."""
        parts = [_material(self.medium)]
        if isinstance(self.medium, CrystalMedium):
            assert self.orientation is not None
            axes = self.orientation.rotation.T
            if self.medium.optic_class == "uniaxial":
                parts.append(f"optic axis {_direction(axes[2])}")
            else:
                parts += [f"axis {i} {_direction(axes[i - 1])}" for i in (1, 3)]
        parts.append(f"d={self.thickness:g} m")
        if self.tilt is not None:
            axis, angle = self.tilt
            parts.append(f"tilt={angle:g} rad about {_direction(np.asarray(axis))}")
        stated = not isinstance(self.reference, str)
        named = f"{self.reference:g} s" if stated else self.reference
        parts += [self.face, f"reference={named}"]
        if self.displacement == "recentre":
            # This moves the beam; the other two store one light in two ways.
            parts.append("displacement=recentre")
        if self.content_floor > 0:  # it removes light
            parts.append(f"content_floor={self.content_floor:g}")
        return f"LinearPlate({', '.join(parts)})"


# ---------------------------------------------------------------------- names and tilts


def _one_tilt(
    tilt: tuple[Literal["x", "y"] | tuple[float, float], float] | None,
) -> tuple[tuple[float, float], float] | None:
    """Return a tilt as a unit axis and an angle, one form for one plate.

    The axis points to +y, or to +x along x. A unit axis is kept to the last bit.
    """
    if tilt is None:
        return None
    axis, angle = tilt
    if isinstance(axis, str):
        choice(axis, "a tilt axis given by name", ("x", "y"), CrystalError)
        axis = (1.0, 0.0) if axis == "x" else (0.0, 1.0)
    angle = float(angle)
    tilt_rotation(axis, angle)  # refuses an axis or an angle that is none
    if angle == 0.0:
        return None
    x, y = float(axis[0]), float(axis[1])
    # cos(pi / 2) is 6e-17: a component that is rounding of the other is none.
    rounding = 4 * np.finfo(float).eps * max(abs(x), abs(y))
    x, y = (0.0 if abs(one) <= rounding else one for one in (x, y))
    if y < 0.0 or (y == 0.0 and x < 0.0):
        x, y, angle = -x, -y, -angle
    if abs(math.hypot(x, y) - 1.0) > 4 * np.finfo(float).eps:
        # By the larger first, so that multiples of an axis give one quotient.
        size = max(abs(x), abs(y))
        x, y = x / size, y / size
        length = math.hypot(x, y)
        x, y = x / length, y / length
    return (x + 0.0, y), angle  # + 0.0 turns -0.0 to 0.0


def _has_index(medium: SpatialMedium, omega: Float[np.ndarray, " n_bin"]) -> np.ndarray:
    """Return where a medium's real index is positive and finite.

    A medium refuses a set of frequencies of which one has no finite index, so they are
    then asked one by one, in silence: the whole set has warned already.
    """
    if not omega.size:
        return np.zeros(0, dtype=bool)
    with np.errstate(divide="ignore", invalid="ignore"):
        try:
            return np.real(medium.index(omega)) > 0.0
        except MaterialError:
            if omega.size == 1:
                return np.zeros(1, dtype=bool)
        # Not in a thread: the filters belong to the whole process.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return np.concatenate([_has_index(medium, one) for one in omega[:, None]])


def _material(medium: CrystalMedium | SpatialMedium) -> str:
    """Return a medium's name."""
    if isinstance(medium, CrystalMedium):
        return "/".join(dict.fromkeys(model.name for model in medium.permittivity))
    material = medium.material
    if isinstance(material, int | float | complex):
        value = complex(material)
        return f"n={value:g}" if value.imag else f"n={value.real:g}"
    return str(getattr(material, "name", material))


def _direction(vector: np.ndarray) -> str:
    """Return a unit vector's components, to 1e-6."""
    return f"({', '.join(f'{round(float(one), 6) + 0.0:g}' for one in vector)})"


def _microns(length: float) -> str:
    """Return a length in m as micrometres, to 1 pm."""
    return f"{round(1e6 * float(length), 6) + 0.0:.4g}"


def _nanometres(omega: float | np.ndarray) -> str:
    """Return the vacuum wavelength of an angular frequency, in nm."""
    return f"{2e9 * np.pi * C / float(omega):.4g}"


def _cosine_outside(
    rotation: np.ndarray, k_x: np.ndarray, k_y: np.ndarray, wave: np.ndarray
) -> np.ndarray:
    """Return the cosine of waves outside to the plate's normal, broadcast.

    - ``k_x``, ``k_y``: the *stored* transverse wavenumbers, minus the physical ones.
    - ``wave``: the wavenumber outside, rad/m. An evanescent wave counts as along the
      plane.
    """
    axial = np.sqrt(np.maximum(wave**2 - k_x**2 - k_y**2, 0.0))
    normal = rotation[:, 2]
    return (axial * normal[2] - k_x * normal[0] - k_y * normal[1]) / wave


# -------------------------------------------------------------- the light and its solve


class _Frame(NamedTuple):
    """What leaves the field for the plane's reference and position."""

    centre: PlateCentre
    branch: float
    """The reference mode; NaN for a stated delay."""
    share: float
    degenerate: bool
    """The central wave lies on an optic axis, and no mode has a delay or a shift."""
    delay: float
    phase: float
    moved: tuple[float, float]
    """The reference mode's shift, m; on an optic axis the modes' mean."""
    removed: tuple[float, float]
    """What of it is taken out of the field."""


class _Solvable(NamedTuple):
    """The plane waves to solve."""

    bins: np.ndarray
    """Where both media have an index, (n_bin,)."""
    samples: np.ndarray
    """Flat indices into (column, bin), ascending."""
    floor_energy: float
    out_of_range: float
    """Axial flux at the other bins, J."""


@dataclass(frozen=True, eq=False)
class _Light:
    """A plane's light on the bins that hold any, neighbours in ascending frequency."""

    spectrum: np.ndarray
    """The stored spectrum on the whole grid."""
    bins: np.ndarray
    omega: np.ndarray
    wave: np.ndarray
    """Real wavenumber outside, rad/m, (n_bin,)."""
    known: np.ndarray
    """Where the outside medium has a positive real index, (n_bin,)."""
    dark: np.ndarray
    """Per bin where it has none: the strongest column's ``|E|^2`` and their sum, J at
    an index of one, since such a field carries no flux; (2, n_bin)."""
    k_x: np.ndarray
    k_y: np.ndarray
    """Stored transverse wavenumbers of the columns, minus the physical ones; a ring's
    wavenumber and zero on a radial plane."""
    energy: np.ndarray
    """Axial flux per column and bin, J."""
    content: np.ndarray
    """Weight per bin of a node's ``|E|^2``, n times the bin's."""
    total: float
    decaying: float
    """``n |E|^2`` of the field that carries no flux, J."""
    window: tuple[float, float, float]
    """The periods in time, s, and in x and y, m; infinite in y on a line, and in both
    on a radial plane."""

    @classmethod
    def of(cls, state: SpatialState) -> "_Light":
        """Measure a state's light."""
        grid, space, spectrum = state.grid, state.space, state.spectrum
        order = np.argsort(grid.omega)
        lit = np.flatnonzero(np.any(spectrum, axis=(0, 1))[order])
        bins = order[lit[0] : lit[-1] + 1] if lit.size else order[:0]
        omega = np.asarray(grid.omega)[bins]
        index = np.real(state.medium.index(omega)) if bins.size else omega
        flux = plane_flux(state)
        weights = fourier.energy_weights(grid.n_omega, grid.dt, kind=grid.kind)[bins]
        known = index > 0.0
        energy = np.zeros((space.n_columns, bins.size))
        decaying, dark = 0.0, np.zeros((2, bins.size))
        for columns in flux.chunks():
            samples = spectrum[columns][:, :, bins]
            scale = flux.energy_scale * weights * space.spectral_weights[columns, None]
            admittance = flux.admittance(columns)[:, bins]
            energy[columns] = scale * column_flux(
                samples, admittance, omega, space, columns=columns
            )
            square = scale * np.sum(np.abs(samples) ** 2, axis=1)
            unseen = np.where(known, 0.0, square)
            dark[0] = np.maximum(dark[0], np.max(unseen, axis=0, initial=0.0))
            dark[1] += np.sum(unseen, axis=0)
            content = index * square
            decaying += float(np.sum(content[energy[columns] <= 0.0]))
        if isinstance(space, RadialGrid):
            k_x, k_y = np.asarray(space.k_r), np.zeros(space.n_columns)
            periods = [math.inf, math.inf]
        else:
            k_x, k_y = np.tile(space.k_x, space.n_y), np.repeat(space.k_y, space.n_x)
            periods = [
                2 * np.pi / float(k[1]) if k.size > 1 else math.inf
                for k in (space.k_x, space.k_y)
            ]
        return cls(
            spectrum=spectrum,
            bins=bins,
            omega=omega,
            wave=index * omega / C,
            known=known,
            dark=dark,
            k_x=k_x,
            k_y=k_y,
            energy=energy,
            content=weights * index,
            total=float(np.sum(energy)),
            decaying=decaying,
            window=(grid.n_t * grid.dt, periods[0], periods[1]),
        )

    def mean_kappa(self) -> tuple[float, float]:
        """Return the energy's mean physical transverse wavevector, rad/m."""
        columns = np.sum(self.energy, axis=1) / self.total
        return -float(columns @ self.k_x), -float(columns @ self.k_y)

    def mode_contents(
        self, space: FreeGrid, axes: np.ndarray
    ) -> Float[np.ndarray, "2 n_nodes"]:
        """Return each mode's ``n |E|^2`` at the nodes, any unit.

        - ``axes``: the modes' polarisations, columns; real, so that they serve the
          stored field too.
        """
        parts = np.linalg.inv(axes)[:, : self.spectrum.shape[1]]

        def content(some: slice) -> np.ndarray:
            """Return the content of some bins."""
            field = np.moveaxis(self.spectrum[:, :, self.bins[some]], 1, -1) @ parts.T
            square = field.reshape(space.n_y, space.n_x, -1, 2)
            nodes = np.abs(np.fft.ifft2(square, axes=(0, 1))) ** 2
            return np.einsum("yxbm,b->myx", nodes, self.content[some])

        size = self.spectrum[:, :, :1].nbytes * self.bins.size
        whole = sum(parallel_rows(self.bins.size, size, content))
        return np.asarray(whole).reshape(2, -1)


@dataclass(frozen=True, eq=False)
class _Counts:
    """Energies, J, of the light solved."""

    face_loss: float
    absorbed: float
    totally_reflected: float
    masked: float
    back_facing: float
    evanescent: float
    """Flux of waves that decay outside, which only an absorbing medium gives them."""
    grazing: float
    far: np.ndarray
    """Per move (time, x, y) and bin, the weight of the light by how far it moves, and
    that weight times the move: of all light, and of that which moves by more than half
    a window, whose weight is its energy, J; (2, 2, 3, n_bin)."""

    def shares(self, total: float) -> dict[str, float]:
        """Return the shares of the light that the plate cannot, or barely, carry."""
        whole = total if total > 0.0 else 1.0
        return {
            "back_facing_share": self.back_facing / whole,
            "grazing_share": self.grazing / whole,
            "masked_share": self.masked / whole,
        }

    def furthest(self, move: int, omega: np.ndarray, gone: float) -> tuple[str, float]:
        """Return the wavelength, nm, of the light that leaves, and how far it moves.

        Light that moves by more than half a window decides, however weak beside what
        stays, if it makes up most of `gone`, the energy, J, that leaves. Otherwise what
        leaves was near the window's end before, and the soft weight finds it: the light
        past half a window may then be only the rounding of a spectrum.
        """
        every, beyond = self.far[:, :, move]
        weight, weighted = beyond if np.sum(beyond[0]) > gone / 2 else every
        at = int(np.argmax(weight))
        return _nanometres(omega[at]), float(weighted[at] / weight[at])


class _Waves:
    """The plate's solution on a plane's light."""

    def __init__(
        self,
        solver: PlateSolver,
        light: _Light,
        space: FreeGrid,
        solvable: _Solvable,
        frame: _Frame,
    ) -> None:
        """Prepare the stores and what every wave of a column or a bin shares."""
        self.solver, self.light, self.samples = solver, light, solvable.samples
        shape = light.energy.shape
        self.n_out = _components(solver, light.spectrum.shape[1])
        self.delay, self.removed = frame.delay, np.asarray(frame.removed)
        # On the stored spectrum, the conjugate of the module docstring's factors.
        aside = solver.thickness * solver.rotation[:2, 2] - self.removed
        self.aside = translation_factor(space, (float(aside[0]), float(aside[1])))
        self.affine = np.exp(1j * (frame.phase + light.omega * frame.delay))
        self.moves = ModeMoves(
            field=np.zeros((shape[0], 2, shape[1]), np.complex64),
            direction=np.zeros(shape, np.float32),
            retardance=np.zeros(shape),
            delay=np.zeros(shape, np.float32),
            shift=np.zeros((shape[0], 2, shape[1]), np.float32),
        )

    def solve(self) -> tuple[Complex[np.ndarray, "n_modes n_pol n_omega"], _Counts]:
        """Solve every wave, in blocks on threads.

        - Returns: the stored spectrum behind the plate, and the energies.
        """
        light, samples = self.light, self.samples
        n_columns, _, n_omega = light.spectrum.shape
        out = np.zeros((n_columns, self.n_out, n_omega), complex)
        n_bin = light.omega.size
        sums, far = np.zeros(7), np.zeros((2, 2, 3, n_bin))
        if samples.size:
            solved = np.zeros(n_bin, dtype=bool)
            solved[samples % n_bin] = True
            # The media are evaluated here once: not in the threads.
            solve = self.solver.at(light.omega[solved], moves=True)
            place = np.cumsum(solved) - 1
            starts = range(0, samples.size, _BLOCK)

            def some(blocks: slice) -> list[tuple[np.ndarray, np.ndarray]]:
                """Solve some blocks, each into its own samples of the stores."""
                parts = []
                for first in starts[blocks]:
                    column, at = np.divmod(samples[first : first + _BLOCK], n_bin)
                    waves = solve(place[at], -light.k_x[column], -light.k_y[column])
                    parts.append(self._block(waves, column, at, out))
                return parts

            size = samples.size * SAMPLE_BYTES
            for run in parallel_rows(len(starts), size, some):
                for energies, moved in run:
                    sums += energies
                    far += moved
        lost, absorbed, *rest = map(float, sums)
        return out, _Counts(lost - absorbed, absorbed, *rest, far=far)

    def _block(
        self, waves: PlateTransfer, column: np.ndarray, at: np.ndarray, out: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Store one block's field and moves; return its energies and far light."""
        light, moves = self.light, self.moves
        stored = light.spectrum[column, :, light.bins[at]]
        optics = np.zeros((column.size, 2), complex)
        optics[:, : stored.shape[1]] = np.conj(stored)
        energy = light.energy[column, at]

        sent = np.conj((waves.jones @ optics[..., None])[:, : self.n_out, 0])
        factor = self.aside[column] * self.affine[at]
        out[column, :, light.bins[at]] = sent * factor[:, None]

        inside = (waves.forward @ optics[..., None])[..., 0]
        size = np.sum(np.abs(inside) ** 2, axis=-1)
        # A dark wave has no field inside; its energy is counted by what darkens it.
        size = np.where(size > 0.0, size, 1.0)
        passed = np.sum(
            np.abs((waves.middle @ inside[..., None])[..., 0]) ** 2, axis=-1
        )
        passed *= energy / size
        axes = (waves.transverse @ optics[..., None])[..., 0] / np.sqrt(size)[:, None]
        # As if the faces let all the light in and out. Behind a Fresnel exit the two
        # modes need not be orthogonal: `passed` then beats with frequency at their
        # delay, and its root would write echoes into the record that no field has.
        carried = waves.live * waves.attenuation[:, 0] * np.sqrt(energy)
        moves.field[column, :, at] = axes * carried[:, None]
        moves.direction[column, at] = waves.direction
        moves.retardance[column, at] = waves.phase[:, 0] - waves.phase[:, 1]
        assert waves.delay is not None and waves.shift is not None
        moves.delay[column, at] = np.mean(waves.delay, axis=1)
        moves.shift[column, :, at] = np.mean(waves.shift, axis=1)

        parts = mode_parts(waves.direction, axes[:, 0], axes[:, 1])
        each = energy[:, None] * np.abs(np.stack(parts, axis=1)) ** 2
        outside = _cosine_outside(
            self.solver.rotation, light.k_x[column], light.k_y[column], light.wave[at]
        )
        grazes = (outside[:, None] < GRAZING_COSINE) | (
            waves.cos_inside < GRAZING_COSINE
        )
        lost_as = (waves.totally_reflected, waves.masked, ~waves.facing)
        other = ~(waves.live | np.any(lost_as, axis=0))
        energies = [
            np.sum((energy - passed)[waves.live]),
            np.sum(energy / size * waves.absorbed(inside)),
            *(np.sum(energy[kind]) for kind in (*lost_as, other)),
            np.sum(each[grazes]),
        ]
        return np.array(energies), self._far(waves, each, at)

    def _far(
        self, waves: PlateTransfer, each: np.ndarray, at: np.ndarray
    ) -> np.ndarray:
        """Return what :attr:`_Counts.far` holds, for one block.

        - ``each``: the energy in each mode, (n, 2).
        """
        assert waves.delay is not None and waves.shift is not None
        shift = np.abs(waves.shift - self.removed)
        moved = [np.abs(waves.delay - self.delay), shift[..., 0], shift[..., 1]]
        n_bin = self.light.omega.size
        far = np.zeros((2, 2, 3, n_bin))
        for which, (move, window) in enumerate(
            zip(moved, self.light.window, strict=True)
        ):
            for kind, weight in enumerate(_far_weights(each, move, window)):
                for row, values in enumerate((weight, weight * move)):
                    summed = np.bincount(at, np.sum(values, axis=1), n_bin)
                    far[kind, row, which] = summed
        return far


def _far_weights(
    energy: np.ndarray, move: np.ndarray, window: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return the weights of :attr:`_Counts.far`, of all light and of what goes far.

    The first is the energy times the eighth power of the move over half a window, at
    most 1. It is soft because a pulse that is already late leaves by a smaller move.
    """
    part = 2.0 * move / window
    return energy * np.minimum(part, 1.0) ** 8, energy * (part > 1.0)


def _components(solver: PlateSolver, n_pol: int) -> int:
    """Return how many field components leave a plate that `n_pol` enter."""
    scalar = solver.orientation is None and solver.face == "reflectionless"
    return n_pol if scalar else 2


def _far_in_time(
    moves: ModeMoves, light: _Light, removed: float
) -> Float[np.ndarray, "2 2 3 n_bin"]:
    """Return :attr:`_Counts.far` from the records of a radial plane's azimuths.

    Each mode's delay is the mean one and half the slope of the retardance either way.
    """
    far = np.zeros((2, 2, 3, light.omega.size))
    half = np.zeros(moves.delay.shape)
    if light.omega.size > 1:
        half = np.gradient(moves.retardance, light.omega, axis=1) / 2
    slow, fast = mode_parts(moves.direction, moves.field[:, 0], moves.field[:, 1])
    for sign, along in ((1, slow), (-1, fast)):
        move = np.abs(moves.delay + sign * half - removed)
        weights = _far_weights(np.abs(along) ** 2, move, light.window[0])
        for kind, weight in enumerate(weights):
            far[kind, :, 0] += np.sum(weight, axis=0), np.sum(weight * move, axis=0)
    return far
