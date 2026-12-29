# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

r"""A linear plate per plane wave: a slab's Jones matrix between equal media (SEP 62).

A plate of thickness ``d`` lies between two identical isotropic media of index
``n_a``. In the frame of the plane that meets it (the *beam frame*, axes ``x``, ``y``,
``z``) its normal is ``n_hat = R z_hat``: the columns of the rotation ``R``
(:func:`tilt_rotation`) are the plate's axes in beam coordinates, so a beam-frame vector
``v`` has plate-frame components ``R^T v``. The plate is a crystal, oriented in the
plate's frame, or an isotropic medium.

For one plane wave ``(omega, kappa)`` of the beam frame, ``k = (kappa, k_z^a)`` and
``K = R^T k``; its tangential part ``Q = (K_x, K_y)`` is conserved at both faces. Then
(SEP 62 section 4.7)::

    J = P^-1 T_out diag(exp(i K_zj d)) T_in P ,

with ``T_in``, ``T_out`` the face maps of :func:`~solprop.crystal.face.face_maps`, which
share one overlap because both faces see the same outside medium and the same ``Q``, and
``P`` the map from the beam-frame transverse field ``(E_x, E_y)`` of the plane wave,
through its full vector ``E_z = -(kappa . E_perp) / k_z^a``, to its (s, p) field
amplitudes relative to ``n_hat``.

**What J relates (face to face, no outside medium).** The input is the beam-frame plane
through the point where the beam's axis meets the entrance face; the output is the
beam-frame plane through the exit-face point ``d n_hat``, its transverse origin at that
point, ``d n_hat_z`` downstream and ``d n_hat_perp`` to the side. On both planes the
field is the outside field extended by its plane waves. In the input's window
coordinates the output field is ``J exp(-i kappa . n_hat_perp d)``, whose phase per mode
is ``phi_j = K_zj d - kappa . n_hat_perp d``; delays and displacements are the
derivatives of that phase, taken from the energy flux of the fields and not from
differences.

**Conventions.** Everything is in the optics convention, ``exp(i (k . r - omega t))``,
with ``kappa`` the physical transverse wavevector. On stored arrays (kernel convention,
``k^(s) = -kappa``) the caller evaluates ``J`` at ``kappa = -k^(s)`` and applies its
elementwise complex conjugate, not its conjugate transpose. Mode 0 is the slow one, of
the larger ``K_z``.

**What the plate does not carry.** A wave has no transfer, and ``J`` is zero, where it
is evanescent outside, travels away from the entrance face (``facing``), is totally
reflected at the entrance (``totally_reflected``) or is cut by the crystal's sample mask
although a wave propagates inside (``masked``; SEP 8 section 4.5).
"""

import dataclasses
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Final, Literal, NamedTuple, get_args

import numpy as np
from jaxtyping import Bool, Complex, Float, Int

from solprop._validation import choice, positive
from solprop.constants import EPS0, C
from solprop.crystal.branches import (
    BRANCH_EVANESCENT,
    REAL_ROOT_TOLERANCE,
    berreman_matrices,
    masked_branches,
)
from solprop.crystal.face import (
    FaceMaps,
    FaceModel,
    branch_vectors,
    face_maps,
    inhomogeneity,
    outside_vectors,
    sp_frame,
)
from solprop.crystal.medium import (
    CrystalMedium,
    CrystalOrientation,
    laboratory_permittivity,
)
from solprop.crystal.poynting import magnetic_map
from solprop.crystal.uniaxial import uniaxial_branches
from solprop.exceptions import CrystalError
from solprop.spatial import SpatialMedium

__all__ = [
    "PlateCentre",
    "PlateReference",
    "PlateSolver",
    "PlateTransfer",
    "reference_branch",
    "tilt_rotation",
]

type PlateReference = Literal["slow", "fast", "x", "y"] | float
"""Whose phase a plate refers to: a mode, by speed or polarisation, or a delay in s."""

_SEPARATION_MARGIN: Final = 1e-3
"""The mask's least distance of forward and backward roots, in ``omega / c``."""

_CUTOFF_FRACTION: Final = 0.05
"""The mask's least forward root, in ``omega / c``."""

_CUTOFF_ROUNDING: Final = 8 * float(np.finfo(float).eps)
"""``K_z^2`` over ``(n omega / c)^2`` that is zero within rounding, without a mask."""

_STEP: Final = 1e-5
"""Relative step in frequency, and in ``kappa / k``, of the one-sided differences."""

_AGREEMENT: Final = 1e-3
"""What two slopes of a phase may differ by, as a group index and as an angle in rad.

One mode's slopes on either side of a branch degeneracy, where the two modes' phases
bend apart: by twice the cone's angle at a conical point, 0.1 for indices 1.5, 1.6 and
1.7 (SEP 62 section 4.7). And the slopes of the two modes: where they agree to this,
1 um per mm, one stands for the other.
"""

_DEEPEST: Final = 300.0
"""Exponent of a wave's decay above which the plate is opaque and passes zero.

``exp(-300)`` squared is no underflow, so what entered can still be read below it.
"""

_LEAST_SHARE: Final = 0.9
"""The least share of light polarised along x or y that names the mode carrying it."""


def _through(
    maps: FaceMaps, phase: Float[np.ndarray, "n 2"], depth: Float[np.ndarray, "n 2"]
) -> tuple[
    Float[np.ndarray, "n 2"],
    Float[np.ndarray, "n 2"],
    Complex[np.ndarray, "n 2 2"],
]:
    """Return a plate's `attenuation`, `entered` and `middle` (:class:`PlateTransfer`).

    - ``depth``: each mode's decay exponent; both modes' alike in what absorbs.
    """
    attenuation = np.exp(-np.minimum(depth, _DEEPEST))
    carried = (attenuation * np.exp(1j * phase))[..., None] * maps.entrance
    middle = maps.exit @ carried
    # The two faces' amplitudes make one face's transmittance.
    entered = np.abs(np.diagonal(middle, axis1=-2, axis2=-1)) / attenuation
    opaque = depth > _DEEPEST
    if np.any(opaque):
        attenuation = np.where(opaque, 0.0, attenuation)
        middle = np.where(np.all(opaque, axis=-1)[:, None, None], 0.0, middle)
    return attenuation, entered, middle


def tilt_rotation(axis: tuple[float, float], angle: float) -> Float[np.ndarray, "3 3"]:
    """Return the rotation of a plate tilted about a transverse axis, right-handed.

    A positive angle about ``+y`` turns the normal towards ``+x``. The axis's length
    does not matter, and an axis turned round with the angle's sign changed is the same
    tilt: both give the same matrix to the last bit.

    Parameters
    ----------
    axis : tuple of float
        The tilt axis's ``(x, y)`` components in the beam frame, finite and not both
        zero.
    angle : float
        The tilt angle in rad, less than ``pi / 2`` in size.

    Returns
    -------
    numpy.ndarray
        ``R``, shape (3, 3): its columns are the plate's axes in beam coordinates, the
        normal the last.

    Raises
    ------
    CrystalError
        If the axis is zero or not finite, or the angle is not below ``pi / 2``.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.crystal.plate import tilt_rotation
    >>> np.round(tilt_rotation((0.0, 1.0), np.pi / 6)[:, 2], 6).tolist()
    [0.5, 0.0, 0.866025]
    """
    x, y, angle = float(axis[0]), float(axis[1]), float(angle)
    size = max(abs(x), abs(y))
    if not (math.isfinite(x) and math.isfinite(y) and size > 0.0):
        msg = f"a tilt axis must be finite and not zero, got {axis!r}"
        raise CrystalError(msg)
    if not abs(angle) < math.pi / 2:
        msg = (
            "a tilt angle must be less than pi / 2 rad in size, for the beam to meet "
            f"the entrance face, got {angle!r}"
        )
        raise CrystalError(msg)
    if y < 0.0 or (y == 0.0 and x < 0.0):
        x, y, angle = -x, -y, -angle
    # By the larger component first: exact multiples of an axis then give one quotient.
    x, y = x / size, y / size
    length = math.hypot(x, y)
    unit = np.array([x / length, y / length, 0.0])
    cross = np.array(
        [[0.0, 0.0, unit[1]], [0.0, 0.0, -unit[0]], [-unit[1], unit[0], 0.0]]
    )
    normal_part = np.eye(3) - np.outer(unit, unit)
    # 2 sin^2(a / 2) is 1 - cos(a) without its cancellation; + 0.0 turns -0.0 to 0.0.
    turned = 2.0 * math.sin(0.5 * angle) ** 2
    return np.eye(3) + math.sin(angle) * cross - turned * normal_part + 0.0


@dataclass(frozen=True, eq=False)
class PlateTransfer:
    """A plate's transfer on an array of samples, zero where it carries none.

    Attributes
    ----------
    jones : numpy.ndarray
        ``J`` in the optics convention, acting on the beam-frame ``(E_x, E_y)``,
        shape (..., 2, 2).
    phase : numpy.ndarray
        ``Re(K_zj) d`` per mode, rad, shape (..., 2): the full phase from face to face,
        slow mode first.
    attenuation : numpy.ndarray
        ``exp(-Im(K_zj) d)``, the factor on each mode's field, shape (..., 2); 1 for a
        crystal and where `live` is False. Exactly 0 below ``exp(-300)``, where `middle`
        and `jones` are too: an opaque plate passes nothing.
    entered : numpy.ndarray
        The share of an (s, p) wave's flux that a face of an isotropic plate lets in,
        shape (..., 2), which :meth:`absorbed` weighs the bulk's loss with; 0 where
        `live` is False. For a crystal, whose modes are not s and p, only the size of
        `middle`'s diagonal.
    forward : numpy.ndarray
        ``P``, beam-frame ``(E_x, E_y)`` to the plate's (s, p) field amplitudes, shape
        (..., 2, 2), real.
    middle : numpy.ndarray
        ``M = T_out diag(exp(i K_zj d)) T_in`` on (s, p) amplitudes, shape (..., 2, 2).
        The share of an input ``e``'s flux transmitted is ``|M P e|^2 / |P e|^2``.
    transverse : numpy.ndarray
        Beam-frame ``(E_x, E_y)`` to the equal-flux field on the plate's x and y axes,
        shape (..., 2, 2), real: the (s, p) amplitudes turned by the azimuth of ``Q``,
        so of the same size ``|P e|`` and continuous through ``Q = 0``.
    direction : numpy.ndarray
        The angle of the slow mode's polarisation from the plate's x axis, in those
        axes, rad, modulo ``pi``, shape (...); the fast mode's is at right angles.
        That of the reflectionless face under either model. 0 for an isotropic medium,
        whose two modes are one.
    cos_inside : numpy.ndarray
        ``K_zj / |K_j|``, the cosine of each mode's angle to the normal inside, shape
        (..., 2).
    live : numpy.ndarray
        Where the plate carries the sample, bool, shape (...).
    facing : numpy.ndarray
        Where the wave outside travels towards the entrance face, bool, shape (...). A
        propagating wave off it meets the plate's other face; an evanescent one counts
        as facing.
    totally_reflected : numpy.ndarray
        Where the wave reaches the entrance and no wave propagates inside, bool, shape
        (...).
    masked : numpy.ndarray
        Where the wave reaches the entrance and at least one propagates inside, but the
        crystal's sample mask cuts the sample: one of the two evanescent, or a root
        below 0.05 ``omega / c``. Bool, shape (...).
    delay : numpy.ndarray or None
        ``d phi_j / d omega`` at fixed ``kappa``, s, shape (..., 2): each mode's group
        delay between the two planes. None unless asked for.
    shift : numpy.ndarray or None
        ``-d phi_j / d kappa``, m, shape (..., 2, 2), modes by (x, y): each mode's
        displacement in the input's window coordinates. None likewise.

    Examples
    --------
    A wave that air carries and one that it does not, on a plate of glass:

    >>> import numpy as np
    >>> from solprop.constants import C
    >>> from solprop.crystal.plate import PlateSolver
    >>> from solprop.spatial import SpatialMedium
    >>> plate = PlateSolver(medium=SpatialMedium(material=1.5 + 0j), thickness=1e-3,
    ...     outside=SpatialMedium(material=1.0 + 0j), face="fresnel", orientation=None,
    ...     rotation=np.eye(3))
    >>> omega = np.array([2 * np.pi * C / 1e-6])
    >>> kappa = np.array([0.0, 1.2]) * omega / C
    >>> transfer = plate.solve(omega, np.array([0, 0]), kappa, np.zeros(2))
    >>> transfer.live.tolist(), transfer.totally_reflected.tolist()
    ([True, False], [False, False])
    >>> np.round(np.abs(transfer.jones[:, 0, 0]) ** 2, 4).tolist()  # 0.96^2
    [0.9216, 0.0]
    """

    jones: Complex[np.ndarray, "... 2 2"]
    phase: Float[np.ndarray, "... 2"]
    attenuation: Float[np.ndarray, "... 2"]
    entered: Float[np.ndarray, "... 2"]
    forward: Float[np.ndarray, "... 2 2"]
    middle: Complex[np.ndarray, "... 2 2"]
    transverse: Float[np.ndarray, "... 2 2"]
    direction: Float[np.ndarray, "..."]
    cos_inside: Float[np.ndarray, "... 2"]
    live: Bool[np.ndarray, "..."]
    facing: Bool[np.ndarray, "..."]
    totally_reflected: Bool[np.ndarray, "..."]
    masked: Bool[np.ndarray, "..."]
    delay: Float[np.ndarray, "... 2"] | None = None
    shift: Float[np.ndarray, "... 2 2"] | None = None

    def absorbed(
        self, incident: Complex[np.ndarray, "... 2"]
    ) -> Float[np.ndarray, "..."]:
        """Return the flux that the plate's bulk takes of each wave.

        An isotropic plate's two modes decay alike and its faces do not mix (s, p):
        what a face lets in, `entered`, loses the decay squared. A crystal's decay is 1,
        and it takes nothing.

        Parameters
        ----------
        incident : numpy.ndarray
            The (s, p) amplitudes outside, `forward` times the field, shape (..., 2).

        Returns
        -------
        numpy.ndarray
            The flux taken, in the units of ``abs(incident)**2``, shape (...).
        """
        taken = (1.0 - self.attenuation**2) * self.entered
        return np.sum(taken * np.abs(incident) ** 2, axis=-1)


@dataclass(frozen=True, eq=False)
class PlateCentre:
    """A plate's two modes at one plane wave, slow first.

    Attributes
    ----------
    phase : numpy.ndarray
        ``phi_j = K_zj d - kappa . n_hat_perp d``, rad, shape (2,); at ``kappa = 0``
        the full phase from face to face.
    delay : numpy.ndarray
        ``d phi_j / d omega``, the group delay between the two planes, s, shape (2,).
    round_trip : numpy.ndarray
        The delay of light reflected at both faces behind the main pulse, s, shape
        (2,): there on the mode's forward root and back on its backward one. NaN where
        the wave back is off the crystal's mask.
    shift : numpy.ndarray
        ``-d phi_j / d kappa``, the displacement from the input's axis, m, shape
        (2, 2), modes by (x, y).
    axes : numpy.ndarray
        The incident polarisations ``(E_x, E_y)`` that each mode alone carries through
        a reflectionless face, unit vectors, shape (2, 2), columns the modes.
    shares : numpy.ndarray
        The share of the energy of light polarised along x and along y that each mode
        carries through a reflectionless face, shape (2, 2), modes by (x, y); each
        column sums to 1.
    kink_delay : float
        What the slopes of a mode's phase on either side in frequency differ by, as a
        group index, where the two modes bend apart: large where they meet and neither
        has a delay. 0 where they bend the same way, as one smooth mode does.
    kink_shift : float
        The same in ``kappa``, as an angle, rad.
    thickness : float
        The plate's thickness ``d``, m, over which delays and displacements become
        group indices and angles.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.constants import C
    >>> from solprop.crystal.plate import PlateSolver, tilt_rotation
    >>> from solprop.spatial import SpatialMedium
    >>> plate = PlateSolver(medium=SpatialMedium(material=1.5 + 0j), thickness=1e-3,
    ...     outside=SpatialMedium(material=1.0 + 0j), face="reflectionless",
    ...     orientation=None, rotation=tilt_rotation((0.0, 1.0), np.pi / 6))
    >>> centre = plate.centre(2 * np.pi * C / 1e-6)
    >>> f"{centre.shift[0, 0] * 1e3:.4f} mm"  # d sin(a - b) / cos(b)
    '0.1938 mm'
    """

    phase: Float[np.ndarray, "2"]
    delay: Float[np.ndarray, "2"]
    round_trip: Float[np.ndarray, "2"]
    shift: Float[np.ndarray, "2 2"]
    axes: Float[np.ndarray, "2 2"]
    shares: Float[np.ndarray, "2 2"]
    kink_delay: float
    kink_shift: float
    thickness: float


class _Bins(NamedTuple):
    """The media at each frequency bin, the plate's in the form its solve takes."""

    outside: np.ndarray
    """The outside medium's real index, (n_bin,)."""
    inside: np.ndarray
    """An isotropic plate's complex index, (n_bin,), or a crystal's principal
    permittivities, (n_bin, 3)."""
    outside_group: np.ndarray | None
    """The outside medium's group index, (n_bin,); None unless moves are asked for."""
    inside_group: np.ndarray | None
    """``d(omega f)/d(omega)`` of `inside`; None likewise."""


class _Samples(NamedTuple):
    """Flat samples in the plate's frame, all of shape (n,)."""

    which: np.ndarray
    omega: np.ndarray
    q_x: np.ndarray
    q_y: np.ndarray


class _Inside(NamedTuple):
    """The two forward waves inside the plate at each sample, slow first."""

    vectors: np.ndarray
    """The equal-flux pair ``V_+``, (n, 4, 2)."""
    roots: np.ndarray
    """``K_zj``, (n, 2), complex for an isotropic medium, of positive real part on
    `propagating`."""
    propagating: np.ndarray
    evanescent: np.ndarray
    """Neither wave propagates."""
    electric: np.ndarray | None
    """A crystal's fields, (n, 3, 2)."""


def _real_index(
    medium: SpatialMedium, omega: np.ndarray, name: str
) -> tuple[np.ndarray, np.ndarray]:
    """Return a medium's complex index and its real part, refused unless positive."""
    index = medium.index(omega)
    real = np.real(index)
    if not np.all(real > 0.0):
        at = int(np.argmin(real))
        msg = (
            f"the {name} medium must have a positive real index, got "
            f"{complex(index[at])!r} at omega={float(omega[at])!r} rad/s"
        )
        raise CrystalError(msg)
    return index, real


@dataclass(frozen=True, eq=False)
class PlateSolver:
    """A linear plate between two equal media, solved per plane wave.

    Attributes
    ----------
    medium : CrystalMedium or SpatialMedium
        The plate: a crystal, whose χ⁽²⁾ and Kerr terms are not used, or an isotropic
        medium. An isotropic medium may absorb; one with gain is refused.
    thickness : float
        ``d`` in m, along the plate's normal, positive.
    outside : SpatialMedium
        The medium on both sides, whose real index is used.
    face : {"reflectionless", "fresnel"}
        The model of the two faces.
    orientation : CrystalOrientation or None
        A crystal's orientation in the plate's frame, whose z is the normal; None for
        an isotropic medium.
    rotation : numpy.ndarray
        ``R``, shape (3, 3), the plate's axes in beam coordinates as columns
        (:func:`tilt_rotation`; the identity for an untilted plate). Held as a
        read-only copy.

    Raises
    ------
    CrystalError
        If a field is not as above.

    Examples
    --------
    A quarter-wave plate with its axis at 45 degrees turns x light circular:

    >>> import numpy as np
    >>> from solprop.constants import C
    >>> from solprop.crystal import CrystalMedium, CrystalOrientation
    >>> from solprop.crystal.plate import PlateSolver
    >>> from solprop.physdata import magnesium_fluoride
    >>> from solprop.spatial import SpatialMedium
    >>> o, e = magnesium_fluoride(axis="o"), magnesium_fluoride(axis="e")
    >>> medium = CrystalMedium.uniaxial(ordinary=o, extraordinary=e,
    ...     chi2=np.zeros((3, 6)), form="d", source="none", symmetry_tolerance=0.0)
    >>> omega = 2 * np.pi * C / 800e-9
    >>> split = float(np.real(e.index(omega) - o.index(omega)))
    >>> plate = PlateSolver(medium=medium, thickness=800e-9 / 4 / split,
    ...     outside=SpatialMedium(material=1.0 + 0j), face="reflectionless",
    ...     orientation=CrystalOrientation.from_wave_normal(np.pi / 2, 0.0, np.pi / 4),
    ...     rotation=np.eye(3))
    >>> jones = plate.solve(np.array([omega]), np.array(0), np.array(0.0),
    ...     np.array(0.0)).jones
    >>> np.round(np.abs(jones @ np.array([1.0, 0.0])) ** 2, 6).tolist()
    [0.5, 0.5]
    """

    medium: CrystalMedium | SpatialMedium
    thickness: float
    outside: SpatialMedium
    face: FaceModel
    orientation: CrystalOrientation | None
    rotation: Float[np.ndarray, "3 3"]

    def __post_init__(self) -> None:
        """Refuse a plate that is none, by name."""
        if not isinstance(self.medium, CrystalMedium | SpatialMedium):
            msg = (
                "medium must be a CrystalMedium or a SpatialMedium, got "
                f"{self.medium!r}: SpatialMedium(material=...) holds a glass"
            )
            raise CrystalError(msg)
        if not isinstance(self.outside, SpatialMedium):
            msg = f"outside must be a SpatialMedium, got {self.outside!r}"
            raise CrystalError(msg)
        for name, medium in (("plate's", self.medium), ("outside", self.outside)):
            if isinstance(medium, CrystalMedium):
                continue
            varies = inhomogeneity(medium)
            if varies is not None:
                msg = f"the {name} medium must be homogeneous, but {varies}"
                raise CrystalError(msg)
        thickness = positive(self.thickness, "thickness", CrystalError)
        choice(self.face, "face", get_args(FaceModel.__value__), CrystalError)
        if isinstance(self.medium, SpatialMedium):
            if self.orientation is not None:
                msg = "an isotropic plate takes no orientation"
                raise CrystalError(msg)
        elif not isinstance(self.orientation, CrystalOrientation):
            msg = (
                "a crystal plate needs its orientation in the plate's frame, a "
                f"CrystalOrientation, got {self.orientation!r}"
            )
            raise CrystalError(msg)
        object.__setattr__(self, "thickness", thickness)
        # The same conditions as an orientation's: a proper rotation, held read-only.
        rotation = CrystalOrientation(self.rotation).rotation
        object.__setattr__(self, "rotation", rotation)

    def solve(
        self,
        omega: Float[np.ndarray, " n_bin"],
        which: Int[np.ndarray, "..."],
        kappa_x: Float[np.ndarray, "..."],
        kappa_y: Float[np.ndarray, "..."],
        *,
        moves: bool = False,
    ) -> PlateTransfer:
        """Return the plate's transfer of each plane wave (module docstring).

        Parameters
        ----------
        omega : numpy.ndarray
            The angular frequencies of the bins, rad/s, positive, shape (n_bin,), at
            least one. The index models are evaluated once on each, so give only bins
            that hold light: a medium may have no index on the others.
        which : numpy.ndarray
            Each sample's bin, an index into `omega`, shape (...).
        kappa_x, kappa_y : numpy.ndarray
            The physical transverse wavevector in the beam frame, rad/m, shape (...).
            Broadcast with `which`.
        moves : bool, optional
            Whether to return each mode's `delay` and `shift` too. Default False.

        Returns
        -------
        PlateTransfer
            The transfer, on the samples' broadcast shape.

        Raises
        ------
        CrystalError
            If a medium has no positive real index at a bin, the plate has gain, or a
            crystal's index models do not hold there.
        """
        return self.at(omega, moves=moves)(which, kappa_x, kappa_y)

    def at(
        self, omega: Float[np.ndarray, " n_bin"], *, moves: bool = False
    ) -> Callable[[np.ndarray, np.ndarray, np.ndarray], PlateTransfer]:
        """Evaluate the media at some frequencies, for solves in several calls.

        A solve in blocks evaluates the index models once this way, and may run its
        blocks in threads: a crystal's evaluation sets warning filters, which belong to
        the whole process.

        Parameters
        ----------
        omega : numpy.ndarray
            The angular frequencies of the bins, as for :meth:`solve`.
        moves : bool, optional
            As for :meth:`solve`. Default False.

        Returns
        -------
        callable
            :meth:`solve` on these bins, as a function of `which`, `kappa_x` and
            `kappa_y`.

        Raises
        ------
        CrystalError
            As :meth:`solve`.
        """
        bins = self._bins(omega, moves)

        def _solve(
            which: np.ndarray, kappa_x: np.ndarray, kappa_y: np.ndarray
        ) -> PlateTransfer:
            """Solve some waves on these bins."""
            arrays = (np.asarray(which), np.asarray(kappa_x), np.asarray(kappa_y))
            shape = np.broadcast_shapes(*(array.shape for array in arrays))
            flat = (np.broadcast_to(array, shape).reshape(-1) for array in arrays)
            transfer = self._solve_flat(bins, omega, *flat)
            shaped = {
                name: value.reshape(shape + value.shape[1:])
                for name, value in vars(transfer).items()
                if value is not None
            }
            return dataclasses.replace(transfer, **shaped)

        return _solve

    def centre(
        self, omega0: float, kappa: tuple[float, float] = (0.0, 0.0)
    ) -> PlateCentre:
        """Return the plate's modes at one plane wave.

        Parameters
        ----------
        omega0 : float
            The angular frequency, rad/s, positive.
        kappa : tuple of float, optional
            The physical transverse wavevector in the beam frame, rad/m. Default the
            beam's axis.

        Returns
        -------
        PlateCentre
            The phases, delays, displacements and polarisations.

        Raises
        ------
        CrystalError
            If the plate does not carry the wave, naming why; and as :meth:`solve`.
        """
        # The centre, then its neighbours in frequency, in kappa_x and in kappa_y.
        h, d = _STEP, self.thickness
        omega = omega0 * np.array([1.0, 1.0 - h, 1.0 + h])
        k = float(_real_index(self.outside, omega[:1], "outside")[1][0]) * omega0 / C
        k_x = kappa[0] + h * k * np.array([0.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0])
        k_y = kappa[1] + h * k * np.array([0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 1.0])
        near = self.solve(omega, np.array([0, 1, 2, 0, 0, 0, 0]), k_x, k_y, moves=True)
        self._refuse_dark(near, omega0, kappa)
        assert near.delay is not None and near.shift is not None

        lateral = (k_x * self.rotation[0, 2] + k_y * self.rotation[1, 2]) * d
        phase = near.phase - lateral[:, None]
        # Second differences: a centred slope would be the mean of the two at a kink.
        # Where two modes meet the slow one's phase bends up and the fast one's down, by
        # as much. Away from there both bend the same way, however strongly: near the
        # critical angle as 1 / cos^3, which is no degeneracy.
        bends = (phase[2::2] - 2.0 * phase[0] + phase[1::2]) / h
        kinks = np.maximum(np.minimum(bends[:, 0], -bends[:, 1]), 0.0)

        # The permittivity is even in K, so the backward root at Q is minus the forward
        # one at -Q, which a half turn about the normal gives.
        half_turn = self.rotation * np.array([-1.0, -1.0, 1.0])
        back = dataclasses.replace(self, rotation=half_turn).solve(
            omega[:1], np.zeros(1, int), k_x[:1], k_y[:1], moves=True
        )
        assert back.delay is not None

        # The modes' polarisations are orthonormal on the plate's axes.
        angle = float(near.direction[0])
        modes = np.array(
            [[math.cos(angle), math.sin(angle)], [-math.sin(angle), math.cos(angle)]]
        )
        amplitudes = modes @ near.transverse[0]
        shares = amplitudes**2
        axes = np.linalg.inv(amplitudes)
        return PlateCentre(
            phase=phase[0],
            delay=near.delay[0],
            round_trip=near.delay[0] + (back.delay[0] if back.live[0] else math.nan),
            shift=near.shift[0],
            axes=axes / np.linalg.norm(axes, axis=0),
            shares=shares / np.sum(shares, axis=0),
            kink_delay=float(kinks[0]) / omega0 * C / d,
            kink_shift=float(np.max(kinks[1:])) / k / d,
            thickness=d,
        )

    @staticmethod
    def _refuse_dark(
        transfer: PlateTransfer, omega0: float, kappa: tuple[float, float]
    ) -> None:
        """Refuse a central wave, or a neighbour, that the plate does not carry."""
        if np.all(transfer.live):
            return
        if np.any(transfer.totally_reflected):
            why = "it is totally reflected at the entrance face"
        elif np.any(transfer.masked):
            why = (
                "it grazes the face inside the crystal, or only one of its two waves "
                "propagates there"
            )
        elif not np.all(transfer.facing):
            why = "it does not travel towards the entrance face"
        else:
            why = "it is evanescent outside the plate"
        msg = (
            f"the plate does not carry the plane wave at omega={omega0!r} rad/s and "
            f"kappa={kappa!r} rad/m, where its reference is taken: {why}. Reduce "
            "kappa, or the wave's angle to the plate's normal"
        )
        raise CrystalError(msg)

    def _bins(self, omega: np.ndarray, moves: bool) -> _Bins:
        """Evaluate the media at the bins, with their group forms if `moves`."""
        _, outside = _real_index(self.outside, omega, "outside")
        if isinstance(self.medium, CrystalMedium):
            inside = self.medium.principal_permittivity(omega)
        else:
            inside, _ = _real_index(self.medium, omega, "plate's")
            gain = np.imag(inside) < 0.0
            if np.any(gain):
                msg = (
                    "the plate's medium must not have gain (Im n < 0), got an index of "
                    f"{complex(inside[gain][0])!r}"
                )
                raise CrystalError(msg)
        if not moves:
            return _Bins(outside, inside, None, None)
        outside_slope = np.real(self.outside.dindex_domega(omega))
        if isinstance(self.medium, CrystalMedium):
            slope = np.stack(
                [
                    np.real(model.dpermittivity_domega(omega))
                    for model in self.medium.permittivity
                ],
                axis=-1,
            )
            group = inside + omega[:, None] * slope
        else:
            group = inside + omega * self.medium.dindex_domega(omega)
        return _Bins(outside, inside, outside + omega * outside_slope, group)

    def _solve_flat(
        self,
        bins: _Bins,
        omega: np.ndarray,
        which: np.ndarray,
        kappa_x: np.ndarray,
        kappa_y: np.ndarray,
    ) -> PlateTransfer:
        """Solve flat samples; the moves too, where `bins` holds the group forms."""
        rotation, d = self.rotation, self.thickness
        n_a, w = bins.outside[which], omega[which]
        wavenumber = n_a * w / C
        k_z_squared = wavenumber**2 - kappa_x**2 - kappa_y**2
        travels = k_z_squared > 0.0
        k_z = np.sqrt(np.where(travels, k_z_squared, 1.0))
        wave = np.stack([kappa_x, kappa_y, k_z], axis=-1)
        q_x, q_y, k_n = np.moveaxis(wave @ rotation, -1, 0)  # K = R^T k
        # Within rounding of grazing, k_n and k_a^2 - Q^2 can differ in sign: a wave
        # faces the entrance where both are positive.
        outside, _, oblique = outside_vectors(n_a, w, q_x, q_y)
        reaches = travels & oblique & (k_n > 0.0)
        facing = ~travels | reaches

        samples = _Samples(which, w, q_x, q_y)
        inside = self._inside(bins, samples, reaches)
        live = reaches & inside.propagating
        lossless = face_maps(outside, inside.vectors, live, "reflectionless")
        maps = lossless
        if self.face == "fresnel":
            maps = face_maps(outside, inside.vectors, live, "fresnel")
        roots = np.where(live[:, None], inside.roots, 0.0)
        phase = np.real(roots) * d
        attenuation, entered, middle = _through(maps, phase, np.imag(roots) * d)

        # P: beam (E_x, E_y) -> full E -> (s, p). The s and p vectors span the plane of
        # E, so P's inverse is the sum of the two, each times its amplitude.
        s_hat, q_hat = sp_frame(q_x, q_y)
        cos_theta, sin_theta = k_n / wavenumber, np.hypot(q_x, q_y) / wavenumber
        zero = np.zeros_like(cos_theta)
        s_row = np.stack([s_hat[:, 0], s_hat[:, 1], zero], axis=-1)
        p_row = np.stack(
            [cos_theta * q_hat[:, 0], cos_theta * q_hat[:, 1], -sin_theta], axis=-1
        )
        rows = np.stack([s_row, p_row], axis=-2) @ rotation.T  # in beam coordinates
        steer = wave[:, None, :2] / k_z[:, None, None]
        on = live[:, None, None]
        forward = np.where(on, rows[..., :2] - rows[..., 2:] * steer, 0.0)
        backward = np.swapaxes(rows[..., :2], -1, -2)

        # Back from (s, p) to fixed axes, whose azimuth does not matter at Q = 0.
        turn = np.stack([s_hat, q_hat], axis=-1)
        direction = zero
        if inside.electric is not None:
            slow = (turn @ lossless.exit[..., :1])[..., 0]
            direction = np.arctan2(slow[:, 1], slow[:, 0]) % math.pi
        delay = shift = None
        if bins.inside_group is not None and bins.outside_group is not None:
            slope, per_depth = self._rays(bins.inside_group, bins, samples, inside)
            axial = wavenumber * bins.outside_group[which] / (C * k_z)
            delay, shift = self._moves(slope, per_depth, steer, axial)
            delay = np.where(live[:, None], delay, 0.0)
            shift = np.where(on, shift, 0.0)
        size = np.sqrt((q_x**2 + q_y**2)[:, None] + np.real(inside.roots) ** 2)
        return PlateTransfer(
            jones=backward @ middle @ forward,
            phase=phase,
            attenuation=attenuation,
            entered=entered,
            forward=forward,
            middle=middle,
            transverse=turn @ forward,
            direction=np.where(live, direction, 0.0),
            cos_inside=np.real(roots) / np.where(live[:, None], size, 1.0),
            live=live,
            facing=facing,
            totally_reflected=reaches & inside.evanescent,
            masked=reaches & ~inside.propagating & ~inside.evanescent,
            delay=delay,
            shift=shift,
        )

    def _inside(self, bins: _Bins, samples: _Samples, reaches: np.ndarray) -> _Inside:
        """Return the forward waves inside the plate.

        - ``reaches``: the samples that arrive at the entrance face; the others'
          entries mean nothing.
        """
        which, omega, q_x, q_y = samples
        if self.orientation is None:
            # The faces take the real index (section 4.4), the bulk the complex root.
            index = bins.inside[which]
            vectors, _, passes = outside_vectors(np.real(index), omega, q_x, q_y)
            square = (index * omega / C) ** 2 - q_x**2 - q_y**2
            # K_z = 0 within rounding is no wave: its delay would be infinite. Where the
            # medium absorbs, K_z has an imaginary part.
            floor = _CUTOFF_ROUNDING * (np.real(index) * omega / C) ** 2
            passes = passes & ((np.real(square) > floor) | (np.imag(index) > 0.0))
            vectors = np.where(passes[:, None, None], vectors, 0.0)
            # The principal root: Im K_z >= 0 for Im n >= 0.
            root = np.sqrt(np.where(passes, square, 1.0))
            both = np.stack([root, root], axis=-1)
            return _Inside(vectors, both, passes, ~passes, None)
        assert isinstance(self.medium, CrystalMedium)
        thresholds = {
            "separation_margin": _SEPARATION_MARGIN,
            "cutoff_fraction": _CUTOFF_FRACTION,
        }
        if self.medium.optic_class == "uniaxial":
            table = uniaxial_branches(
                bins.inside[which, 0],
                bins.inside[which, 2],
                self.orientation.rotation[:, 2],
                omega,
                q_x,
                q_y,
                **thresholds,
            )
            admitted, evanescent = table.admitted, table.evanescent
            roots, electric = table.k_z, table.electric
        else:
            lab = laboratory_permittivity(bins.inside, self.orientation.rotation)
            eps = lab[which]
            masked = masked_branches(eps, omega, q_x, q_y, **thresholds)
            admitted = masked.admitted
            roots, electric = masked.branches.k_z, masked.branches.electric
            # The reason names a sample with one evanescent wave as one with two.
            evanescent = reaches & (masked.reason == BRANCH_EVANESCENT)
            some = np.flatnonzero(evanescent)
            matrices, _ = berreman_matrices(
                eps[some], omega[some], q_x[some], q_y[some]
            )
            imaginary = np.abs(np.imag(np.linalg.eigvals(matrices)))
            floor = REAL_ROOT_TOLERANCE * omega[some, None] / C
            evanescent[some] = np.all(imaginary > floor, axis=-1)
        vectors = branch_vectors(electric, roots, omega, q_x, q_y)
        return _Inside(vectors, roots, admitted, evanescent, electric)

    def _rays(
        self, group: np.ndarray, bins: _Bins, samples: _Samples, inside: _Inside
    ) -> tuple[np.ndarray, np.ndarray]:
        r"""Return each mode's ray slopes and delay per depth from its group velocity.

        For a lossless wave the group velocity is the energy flux over the energy
        density: :math:`-\partial K_z/\partial\mathbf Q=\mathbf S_\perp/S_z` and
        :math:`\partial K_z/\partial\omega=(\varepsilon_0\mathbf e\cdot
        \partial_\omega(\omega\varepsilon)\mathbf e+\mu_0h^2)/2S_z`, with no difference
        taken. An isotropic medium's follow from :math:`K_z^2=n^2\omega^2/c^2-Q^2`,
        their real parts where it absorbs.

        - ``group``: ``bins.inside_group``.
        - Returns: ``-dK_z/dQ``, (n, 2, 2) with the modes first, and ``dK_z/domega``,
          s/m, (n, 2).
        """
        which, omega, q_x, q_y = samples
        if inside.electric is None:
            inverse = 1.0 / inside.roots
            slope = np.real(inverse)[..., None] * np.stack([q_x, q_y], -1)[:, None]
            product = bins.inside[which] * group[which] * omega / C**2
            return slope, np.real(product[:, None] * inverse)
        assert self.orientation is not None
        tensor = laboratory_permittivity(group, self.orientation.rotation)
        e = inside.electric
        h = magnetic_map(e, inside.roots, omega, q_x, q_y)
        flux = np.cross(e, h, axis=-2)
        # The equal flux, eps0 c per unit amplitude, but zero off the mask.
        axial = np.where(flux[:, 2] > 0.0, flux[:, 2], 1.0)
        electric = EPS0 * np.sum(e * (tensor[which] @ e), axis=-2)
        magnetic = np.sum(h * h, axis=-2) / (EPS0 * C**2)
        slope = np.swapaxes(flux[:, :2] / axial[:, None], -1, -2)
        return slope, (electric + magnetic) / (2.0 * axial)

    def _moves(
        self,
        slope: np.ndarray,
        per_depth: np.ndarray,
        steer: np.ndarray,
        axial_delay: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return each mode's delay, s, and displacement, m, in window coordinates.

        The slopes of :meth:`_rays` are at fixed ``Q``; these are at fixed ``kappa``,
        where the beam's ``k_z``, and with it ``Q = R^T k``, moves with both.

        - ``steer``: ``kappa / k_z``, (n, 1, 2); ``axial_delay``: ``dk_z/domega``, (n,).
        """
        rotation = self.rotation
        along = slope @ rotation[2, :2]
        delay = per_depth - along * axial_delay[:, None]
        shift = slope @ rotation[:2, :2].T - along[..., None] * steer + rotation[:2, 2]
        return self.thickness * delay, self.thickness * shift


def reference_branch(
    centre: PlateCentre, reference: Literal["slow", "fast", "x", "y"]
) -> tuple[int, float]:
    """Return the mode a reference names, and its share of the light it is named by.

    ``"x"`` names the mode that carries at least 90 % of the energy of light polarised
    along the plane's own x axis, at the plane wave of `centre`, and ``"y"`` that of
    light along y. After a mirror those are the turned axes, not the laboratory's. The
    share is that of a reflectionless face, so the face's model cannot change the mode.
    Where neither mode has 90 % but their group indices and ray angles agree within
    1e-3, either stands for the other and the slow one is taken.

    Parameters
    ----------
    centre : PlateCentre
        The plate's modes, from :meth:`PlateSolver.centre`.
    reference : {"slow", "fast", "x", "y"}
        The mode's name. A stated group delay names none.

    Returns
    -------
    branch : int
        0 for the slow mode, 1 for the fast one.
    share : float
        That mode's share of the named polarisation; NaN for ``"slow"`` and ``"fast"``.

    Raises
    ------
    CrystalError
        If `reference` is none of these; if the wave lies on a biaxial crystal's optic
        axis, where neither mode has one delay or displacement; or if ``"x"`` or
        ``"y"`` is shared between two modes that differ.

    Examples
    --------
    Calcite's indices, the optic axis along x: x light is the fast wave.

    >>> import numpy as np
    >>> from solprop.constants import C
    >>> from solprop.crystal import CrystalMedium, CrystalOrientation
    >>> from solprop.crystal.plate import PlateSolver, reference_branch
    >>> from solprop.physdata import SellmeierGlass
    >>> from solprop.spatial import SpatialMedium
    >>> def constant(n):
    ...     return SellmeierGlass(
    ...         name="test", source="constant", wavelength_range=(2e-7, 5e-6),
    ...         citation="a dispersionless index", poles=((n**2 - 1.0, 0.0),))
    >>> medium = CrystalMedium.uniaxial(ordinary=constant(1.65),
    ...     extraordinary=constant(1.48), chi2=np.zeros((3, 6)), form="d",
    ...     source="none", symmetry_tolerance=0.0)
    >>> plate = PlateSolver(medium=medium, thickness=1e-3,
    ...     outside=SpatialMedium(material=1.0 + 0j), face="reflectionless",
    ...     orientation=CrystalOrientation.from_wave_normal(np.pi / 2, 0.0),
    ...     rotation=np.eye(3))
    >>> branch, share = reference_branch(plate.centre(2 * np.pi * C / 1e-6), "x")
    >>> branch, round(share, 12)
    (1, 1.0)
    """
    choice(reference, "reference", ("slow", "fast", "x", "y"), CrystalError)
    if max(centre.kink_delay, centre.kink_shift) > _AGREEMENT:
        msg = (
            "the plate's central wave lies at a branch degeneracy (an optic axis): the "
            "slopes of a mode's phase on either side of it disagree by "
            f"{centre.kink_shift:.3e} rad in its displacement and "
            f"{centre.kink_delay:.3e} in its group index, above {_AGREEMENT:g}, so no "
            "mode has one displacement or delay there. State the reference group delay "
            "(reference=<seconds>) and keep the displacement in the field "
            "(displacement='window'); the plate's transfer itself is exact"
        )
        raise CrystalError(msg)
    if reference in ("slow", "fast"):
        return ("slow", "fast").index(reference), math.nan
    shares = centre.shares[:, ("x", "y").index(reference)]
    branch = int(np.argmax(shares))
    if shares[branch] >= _LEAST_SHARE:
        return branch, float(shares[branch])
    index = abs(float(centre.delay[0] - centre.delay[1])) * C / centre.thickness
    angle = math.hypot(*(centre.shift[0] - centre.shift[1])) / centre.thickness
    if max(index, angle) <= _AGREEMENT:
        return 0, float(shares[0])
    msg = (
        f"reference={reference!r} names no mode of this plate: light polarised along "
        f"{reference} goes {100 * shares[0]:.1f} % into its slow mode and "
        f"{100 * shares[1]:.1f} % into its fast one, and one must take "
        f"{100 * _LEAST_SHARE:g} %. Name the mode itself, 'slow' or 'fast'"
    )
    raise CrystalError(msg)
