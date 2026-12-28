# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

r"""An untilted linear plate on a radial plane, and the error of keeping it radial.

A radial plane holds one amplitude per ring :math:`|\boldsymbol\kappa|` and polarisation
component, the same at every azimuth. A birefringent plate's transfer
:math:`J(\boldsymbol\kappa)` is not: the extraordinary wave is astigmatic, walks off
where the optic axis is oblique, and off the axis of the beam the modes' polarisations
turn with the azimuth. :func:`radial_plate` applies the one matrix per ring that stands
for the plate best (SEP 62 section 4.7),

.. math::

    J_{\rm rad}=UH,\qquad U=\operatorname{polar}\langle J\rangle_\varphi,\qquad
    H=\left[\frac{\langle(MP)^\dagger MP\rangle_\varphi}
    {1+\kappa^2/2k_z^2}\right]^{1/2},

with the mean over the ring's azimuths: the unitary matrix nearest the ring's own, times
the root of its mean transmittance in the axial flux, so that each ring passes the
energy that the exact plate passes, for every input. It is exact at the ring's centre.

What it drops is the rms distance between :math:`J_{\rm rad}` and :math:`J` on the
plane's own light, by Parseval's theorem the relative field error itself. The mean over
the azimuths is taken at 8, 16, ... 128 of them until that error settles
(:func:`converge`).
"""

import math
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Final, NamedTuple

import numpy as np
from jaxtyping import Complex, Float

from solprop._process import parallel_rows
from solprop._validation import PACKAGE_FILES
from solprop.constants import C
from solprop.coupling.plate_wrap import ModeMoves
from solprop.crystal.plate import PlateSolver, PlateTransfer
from solprop.exceptions import CouplingError, RadialPlateWarning
from solprop.grid import RadialGrid

__all__ = [
    "PlateLosses",
    "RadialPlate",
    "converge",
    "radial_plate",
    "ring_transfer",
    "rms_radius",
]

_FEWEST: Final = 8
"""Azimuths of the first estimate."""

_MOST: Final = 128
"""Azimuths at which an estimate that has not settled is given up."""

_SETTLED: Final = 0.1
"""The change of a settled estimate, over the larger of itself and the level."""

_GRAZING: Final = 0.1
"""Cosine of the angle to the normal below which a wave grazes a face.

There a reflectionless face passes light that a real one mostly reflects.
"""

_NO_LIGHT: Final = 1e-8
"""Share of the energy below which a mode counts as dark.

Whatever the mode does to it, the field's relative error stays below 2e-4.
"""

_BLOCK: Final = 2**14
"""Samples solved at once: some 20 MiB of work, whatever the plane's size."""

_SAMPLE_BYTES: Final = 1024
"""Bytes of work a sample, by which a large plane takes the process's threads."""


@dataclass(frozen=True)
class PlateLosses:
    """The energy that does not leave a plate, by what became of it, J.

    The energy in is the energy out plus :attr:`total`, to rounding.

    Attributes
    ----------
    faces : float
        Reflected at the two faces, zero to rounding for reflectionless ones.
    absorbed : float
        Absorbed in an isotropic medium's bulk. Where nothing at all is left at the far
        face the entrance's reflection is counted here too.
    totally_reflected : float
        On waves that no wave inside takes up.
    masked : float
        On waves that a crystal's sample mask cuts although a wave propagates inside
        (:attr:`solprop.crystal.plate.PlateTransfer.masked`): the plate has no transfer
        for them, and part of the light would cross a real one.
    evanescent : float
        Given on waves that are evanescent outside, or within rounding of grazing.

    Examples
    --------
    >>> from solprop.coupling.plate_radial import PlateLosses
    >>> PlateLosses(0.25, 0.0, 0.5, 0.0, 0.0).total
    0.75
    """

    faces: float
    absorbed: float
    totally_reflected: float
    masked: float
    evanescent: float

    @property
    def total(self) -> float:  # numpydoc ignore=RT01
        """All the energy that does not leave, J."""
        return math.fsum(
            (
                self.faces,
                self.absorbed,
                self.totally_reflected,
                self.masked,
                self.evanescent,
            )
        )


@dataclass(frozen=True, eq=False)
class RadialPlate:
    r"""A radial plane behind an untilted plate, and what the approximation drops.

    Attributes
    ----------
    field : numpy.ndarray
        The output spectrum in the optics convention, in the input's unit, shape
        ``(n_r, 2, n_bin)``, with the whole phase from face to face.
    error : float
        The rms relative field error of the axisymmetric field: the distance from the
        exact plate's field over the input's, both weighed by the flux. For light close
        to grazing it is not bounded by 2, and can differ from the error in the energy
        flux either way.
    azimuths : int
        Azimuths per ring behind every number here.
    converged : bool
        Whether the error had settled there (:func:`converge`).
    walk_off : numpy.ndarray
        Each mode's walk-off over the beam's rms radius, slow mode first, shape (2,):
        its displacement on the axis, rms over the light in it. Zero for a mode that
        holds less than 1e-8 of the energy. It is not the error, which depends on the
        light's angles alone: where a small walk-off makes the error of light in that
        mode, the error is :math:`1/\sqrt2` of it for a Gaussian beam at its waist, and
        more of it behind the waist. On a biaxial crystal's optic axis the modes have no
        displacement of their own, and it gives only the size of their cone.
    shares : numpy.ndarray
        The share of the energy in each mode, by the light's polarisation and the modes'
        on the axis, slow mode first, shape (2,): how much light `walk_off` moves.
    losses : PlateLosses
        The energy that does not leave.
    grazing : float
        The energy, J, on waves closer to a face than 0.1 in the cosine to its normal,
        outside or, mode by mode, inside. It is not lost: a reflectionless face passes
        it, a real one mostly does not.
    moves : solprop.coupling.plate_wrap.ModeMoves
        Every azimuth's record, ring by ring, for the count of the light that leaves the
        time window (:func:`solprop.coupling.plate_wrap.late_share`). The shifts are
        zero: a radial plane holds none. The field is that behind reflectionless faces:
        it has the bulk's absorption, and not the Fresnel transmission of the entrance
        nor of the exit. A share can be wrong by about the relative difference of the
        two modes' transmittances.
    """

    field: Complex[np.ndarray, "n_r 2 n_bin"]
    error: float
    azimuths: int
    converged: bool
    walk_off: Float[np.ndarray, "2"]
    shares: Float[np.ndarray, "2"]
    losses: PlateLosses
    grazing: float
    moves: ModeMoves


def converge(estimate: Callable[[int], float], level: float) -> tuple[int, float, bool]:
    r"""Double the azimuths of a ring until an estimate settles.

    From 8 to 128 azimuths, until the estimate changes by no more than 10 % of the
    larger of its new value and `level`. That can stop too early: a phase of
    :math:`44.2\cos2\varphi` stops at 16 with an error of 0.158, where it is 1.34.

    Parameters
    ----------
    estimate : callable
        The estimate, not negative, from a number of azimuths; called with 8, 16, and so
        on in turn.
    level : float
        The value below which the estimate does not matter, not negative.

    Returns
    -------
    azimuths : int
        The last number asked for.
    value : float
        The estimate there.
    converged : bool
        False where the estimate had not settled at 128, or is not a number.

    Examples
    --------
    >>> from solprop.coupling.plate_radial import converge
    >>> converge(lambda azimuths: 1.0 + 1.0 / azimuths, 1e-3)
    (16, 1.0625, True)
    """
    azimuths = _FEWEST
    value = estimate(azimuths)
    while azimuths < _MOST:
        azimuths *= 2
        before, value = value, estimate(azimuths)
        if abs(value - before) <= _SETTLED * max(value, level):
            return azimuths, value, True
    return azimuths, value, False


def ring_transfer(
    jones: Complex[np.ndarray, "n_r n_azimuth n_band 2 2"],
    forward: Float[np.ndarray, "n_r n_azimuth n_band 2 2"],
    middle: Complex[np.ndarray, "n_r n_azimuth n_band 2 2"],
) -> Complex[np.ndarray, "n_r n_band 2 2"]:
    """Return the one matrix per ring and bin that stands for the ring's own.

    ``J_rad = U H`` (module docstring). An azimuth that the plate does not carry, where
    all three are zero, counts as one that passes nothing.

    Parameters
    ----------
    jones, forward, middle : numpy.ndarray
        ``J``, ``P`` and ``M`` of :class:`solprop.crystal.plate.PlateTransfer` at
        equally spaced azimuths of each ring, shape ``(n_r, n_azimuth, n_band, 2, 2)``.

    Returns
    -------
    numpy.ndarray
        The matrix on ``(E_x, E_y)``, shape ``(n_r, n_band, 2, 2)``.

    Examples
    --------
    A ring whose phase varies as ``0.1 cos(2 phi)`` passes all its energy, at the mean
    phase:

    >>> import numpy as np
    >>> from solprop.coupling.plate_radial import ring_transfer
    >>> phase = 1.0 + 0.1 * np.cos(4 * np.pi * np.arange(8) / 8)
    >>> jones = np.exp(1j * phase)[None, :, None, None, None] * np.eye(2)
    >>> one = ring_transfer(jones, np.broadcast_to(np.eye(2), jones.shape), jones)
    >>> one.shape, round(float(np.abs(one[0, 0, 0, 0])), 12)
    ((1, 1, 2, 2), 1.0)
    >>> round(float(np.angle(one[0, 0, 0, 0])), 12)
    1.0
    """
    passed, _ = _passed(forward, middle)
    square = np.conj(np.swapaxes(passed, -1, -2)) @ passed
    return _one_matrix(np.mean(jones, axis=1), np.mean(square, axis=1))


def _passed(forward: np.ndarray, middle: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ``M P`` over the root of the ring's flux per ``|E|^2``, and that root.

    Half the trace of ``P^+ P`` is that flux, ``1 + kappa^2 / (2 k_z^2)``, at every
    azimuth. 1 where the plate carries nothing and ``P`` is zero.
    """
    flux = 0.5 * np.sum(forward**2, axis=(-2, -1))
    root = np.sqrt(np.where(flux > 0.0, flux, 1.0))
    return middle @ forward / root[..., None, None], root


def _one_matrix(jones: np.ndarray, square: np.ndarray) -> np.ndarray:
    """Return ``U H`` from the means of ``J`` and of the transmittance ``H^2``."""
    left, _, right = np.linalg.svd(jones)
    values, vectors = np.linalg.eigh(square)
    root = np.sqrt(np.maximum(values, 0.0))[..., None, :]
    return left @ right @ (vectors * root) @ np.conj(np.swapaxes(vectors, -1, -2))


class _Means(NamedTuple):
    """Means over a set of a ring's azimuths."""

    jones: np.ndarray
    """``J``, (n_r, n_lit, 2, 2)."""
    square: np.ndarray
    """The transmittance ``(M P)^+ M P`` over the ring's flux, (n_r, n_lit, 2, 2)."""
    spread: np.ndarray
    """``|J u - <J> u|^2`` for the light's unit polarisation ``u``, (n_r, n_lit)."""
    energies: np.ndarray
    """J: absorbed, totally reflected, masked, evanescent, grazing, (5,)."""


class _Records(NamedTuple):
    """The azimuths of a set, one record each, axes (ring, azimuth, ..., bin)."""

    field: np.ndarray
    """In units where ``|field|^2`` is the energy of a ring with this azimuth's flux."""
    direction: np.ndarray
    retardance: np.ndarray
    """The slow mode's phase less the fast one's, in full: it needs double precision."""
    delay: np.ndarray
    """The mean of the two modes' delays."""


class _Rings:
    """The plate's transfer round every ring, solved at more and more azimuths."""

    def __init__(
        self,
        solver: PlateSolver,
        k_r: Float[np.ndarray, " n_r"],
        omega: Float[np.ndarray, " n_bin"],
        optics: Complex[np.ndarray, "n_r 2 n_bin"],
        energy: Float[np.ndarray, "n_r n_bin"],
    ) -> None:
        """Keep the bins that hold light: a medium may have no index on the others."""
        self.lit = np.flatnonzero(np.any(energy != 0.0, axis=0))
        self.n_bin = omega.size
        self.solver, self.k_r, self.omega = solver, k_r, omega[self.lit]
        self.energy = energy[:, self.lit]
        self.total = float(np.sum(self.energy))
        self.optics = np.moveaxis(optics[:, :, self.lit], 1, -1)
        size = np.linalg.norm(self.optics, axis=-1, keepdims=True)
        self.unit = self.optics / np.where(size > 0.0, size, 1.0)
        if self.lit.size:
            index = np.real(solver.outside.index(self.omega))
            self.k_z_square = np.maximum(
                (index * self.omega / C) ** 2 - k_r[:, None] ** 2, 0.0
            )
        self.matrix = np.zeros((k_r.size, self.lit.size, 2, 2), complex)
        self.means: _Means | None = None
        self.records: list[_Records] = []

    def estimate(self, azimuths: int) -> float:
        """Return the field error with `azimuths`, twice the last call's or the first's.

        The new azimuths lie half way between the old ones, so that the two sets weigh
        the same.
        """
        if self.means is None:
            means = self._solve(2 * np.pi * np.arange(azimuths) / azimuths)
        else:
            half = azimuths // 2
            old = self.means
            new = self._solve(2 * np.pi * (np.arange(half) + 0.5) / half)
            jones, square, spread, energies = (
                (one + two) / 2 for one, two in zip(old, new, strict=True)
            )
            # The spread about the common mean, with no difference of large numbers.
            spread += self._distance(old.jones - new.jones) / 4
            means = _Means(jones, square, spread, energies)
        self.means = means
        self.matrix = _one_matrix(means.jones, means.square)
        dropped = means.spread + self._distance(self.matrix - means.jones)
        return math.sqrt(self._weigh(dropped))

    def _distance(self, difference: np.ndarray) -> np.ndarray:
        """Return ``|D u|^2`` of a matrix per ring and bin."""
        return np.sum(np.abs((difference @ self.unit[..., None])[..., 0]) ** 2, axis=-1)

    def _weigh(self, values: np.ndarray) -> float:
        """Return the mean over the light of a value per ring and bin; 0 for none."""
        if self.total == 0.0:
            return 0.0
        return float(np.sum(self.energy * values)) / self.total

    def _solve(self, angles: Float[np.ndarray, " n_azimuth"]) -> _Means:
        """Solve a set of azimuths, block by block, and keep its records.

        A block holds whole sets of azimuths, on some rings and bins.
        """
        n_r, n_lit, count = self.k_r.size, self.lit.size, angles.size
        means = _Means(
            jones=np.zeros((n_r, n_lit, 2, 2), complex),
            square=np.zeros((n_r, n_lit, 2, 2), complex),
            spread=np.zeros((n_r, n_lit)),
            energies=np.zeros(5),
        )
        records = _Records(
            field=np.zeros((n_r, count, 2, self.n_bin), np.complex64),
            direction=np.zeros((n_r, count, self.n_bin), np.float32),
            retardance=np.zeros((n_r, count, self.n_bin)),
            delay=np.zeros((n_r, count, self.n_bin), np.float32),
        )
        self.records.append(records)
        bins = max(1, _BLOCK // count)
        rings = max(1, _BLOCK // (count * max(1, min(bins, n_lit))))
        blocks = [
            (slice(ring, ring + rings), slice(first, first + bins))
            for ring in range(0, n_r, rings)
            for first in range(0, n_lit, bins)
        ]

        def some(chosen: slice) -> list[np.ndarray]:
            """Solve some blocks."""
            return [self._block(angles, *one, means, records) for one in blocks[chosen]]

        size = n_r * count * n_lit * _SAMPLE_BYTES
        parts = parallel_rows(len(blocks), size, some)
        return means._replace(
            energies=sum((one for part in parts for one in part), means.energies)
        )

    def _block(
        self,
        angles: np.ndarray,
        rings: slice,
        bins: slice,
        means: _Means,
        records: _Records,
    ) -> np.ndarray:
        """Solve one block, fill its part of the stores and return its energies."""
        omega = self.omega[bins]
        kappa = self.k_r[rings, None, None]
        cosine, sine = np.cos(angles)[:, None], np.sin(angles)[:, None]
        which = np.arange(omega.size)
        waves = self.solver.solve(
            omega, which, kappa * cosine, kappa * sine, moves=True
        )
        unit = self.unit[rings, None, bins]
        energy = self.energy[rings, None, bins]

        passed, root = _passed(waves.forward, waves.middle)
        sent = (waves.jones @ unit[..., None])[..., 0]
        mean = np.mean(sent, axis=1, keepdims=True)
        here = (rings, bins)
        means.jones[here] = np.mean(waves.jones, axis=1)
        means.square[here] = np.mean(
            np.conj(np.swapaxes(passed, -1, -2)) @ passed, axis=1
        )
        means.spread[here] = np.mean(np.sum(np.abs(sent - mean) ** 2, -1), axis=1)

        # The equal-flux field on the plate's axes, |.|^2 in units of the ring's flux.
        axes = (waves.transverse @ unit[..., None])[..., 0] / root[..., None]
        carried = axes * (waves.attenuation[..., :1] * np.sqrt(energy)[..., None])
        columns = self.lit[bins]
        records.field[rings][..., columns] = np.swapaxes(carried, -1, -2)
        records.direction[rings][..., columns] = waves.direction
        phase = waves.phase
        records.retardance[rings][..., columns] = phase[..., 0] - phase[..., 1]
        assert waves.delay is not None
        records.delay[rings][..., columns] = np.mean(waves.delay, axis=-1)

        # Each azimuth's share of its ring's flux, |E|^2 + |E_z|^2, on every wave, the
        # dark ones too, and without a division by k_z.
        along = np.abs(unit[..., 0] * cosine + unit[..., 1] * sine) ** 2
        k_z_square = self.k_z_square[rings, None, bins]
        share = (k_z_square + kappa**2 * along) / (k_z_square + 0.5 * kappa**2)
        incident = energy * share
        carried_in = (waves.forward @ unit[..., None])[..., 0] / root[..., None]
        other = ~(waves.live | waves.totally_reflected | waves.masked)
        kinds = [
            energy * _absorbed(waves, carried_in),
            np.where(waves.totally_reflected, incident, 0.0),
            np.where(waves.masked, incident, 0.0),
            np.where(other, incident, 0.0),
            energy * self._grazing(waves, axes, np.sqrt(k_z_square), kappa),
        ]
        return np.array([np.sum(one) for one in kinds]) / angles.size

    @staticmethod
    def _grazing(
        waves: PlateTransfer, axes: np.ndarray, k_z: np.ndarray, kappa: np.ndarray
    ) -> np.ndarray:
        """Return the flux of each wave that grazes a face, outside or inside."""
        cosine, sine = np.cos(waves.direction), np.sin(waves.direction)
        slow = np.abs(cosine * axes[..., 0] + sine * axes[..., 1]) ** 2
        fast = np.abs(cosine * axes[..., 1] - sine * axes[..., 0]) ** 2
        outside = k_z < _GRAZING * np.hypot(k_z, kappa)
        inside = waves.cos_inside < _GRAZING
        # A dark wave's field on the plate's axes is zero.
        return slow * (outside | inside[..., 0]) + fast * (outside | inside[..., 1])

    def plate(
        self, azimuths: int, error: float, converged: bool, radius: float
    ) -> RadialPlate:
        """Return the result at the last estimate, and give the records up to it."""
        assert self.means is not None
        out = (self.matrix @ self.optics[..., None])[..., 0]
        field = np.zeros((self.k_r.size, 2, self.n_bin), complex)
        field[:, :, self.lit] = np.moveaxis(out, -1, 1)
        kept = np.sum(
            np.abs((self.matrix @ self.unit[..., None])[..., 0]) ** 2, axis=-1
        )
        gone = float(np.sum(self.energy * (1.0 - kept)))
        absorbed, reflected, masked, evanescent, grazing = map(
            float, self.means.energies
        )
        # What is left is the faces', so that the account closes.
        faces = gone - absorbed - reflected - masked - evanescent
        moved, shares = self._walk_off() if self.total else (np.zeros(2), np.zeros(2))
        return RadialPlate(
            field=field,
            error=error,
            azimuths=azimuths,
            converged=converged,
            walk_off=moved / radius if self.total else moved,
            shares=shares,
            losses=PlateLosses(faces, absorbed, reflected, masked, evanescent),
            grazing=grazing,
            moves=_mode_moves(self.records, azimuths),
        )

    def _walk_off(self) -> tuple[np.ndarray, np.ndarray]:
        """Return each mode's displacement on the axis, m, and its share of the light.

        The displacement is rms over the mode's light.
        """
        axis = np.zeros(self.lit.size)
        waves = self.solver.solve(
            self.omega, np.arange(self.lit.size), axis, axis, moves=True
        )
        assert waves.shift is not None
        moved, shares = np.zeros(2), np.zeros(2)
        for mode, square in enumerate(np.sum(waves.shift**2, axis=-1).T):
            angle = waves.direction + mode * np.pi / 2
            along = (
                np.cos(angle) * self.unit[..., 0] + np.sin(angle) * self.unit[..., 1]
            )
            light = np.abs(along) ** 2
            shares[mode] = self._weigh(light)
            if shares[mode] > _NO_LIGHT:
                moved[mode] = math.sqrt(self._weigh(light * square) / shares[mode])
        return moved, shares


def _absorbed(waves: PlateTransfer, incident: np.ndarray) -> np.ndarray:
    """Return the flux that an isotropic plate's bulk takes of each wave.

    Its two modes decay alike, so ``M`` is diagonal in (s, p), each element the decay
    ``a`` times a face's transmittance, which the wave has met once before the bulk.

    - ``incident``: the (s, p) amplitudes outside.
    """
    decay = waves.attenuation
    both = np.abs(np.diagonal(waves.middle, axis1=-2, axis2=-1))
    entered = np.divide(both, decay, out=np.ones_like(both), where=decay > 0.0)
    return np.sum((1.0 - decay**2) * entered * np.abs(incident) ** 2, axis=-1)


def _mode_moves(records: list[_Records], azimuths: int) -> ModeMoves:
    """Return every azimuth as its own record, with its part of the ring's energy.

    Empties `records`, and frees each set as it is copied: they are the most of the
    plate's memory.
    """
    sets = [list(one) for one in records]
    records.clear()

    def joined(which: int) -> np.ndarray:
        """Return one quantity of every set, a row for each ring and azimuth."""
        n_r, _, *rest = sets[0][which].shape
        whole = np.empty((n_r, azimuths, *rest), sets[0][which].dtype)
        first = 0
        for one in sets:
            count = one[which].shape[1]
            whole[:, first : first + count] = one[which]
            one[which] = np.empty(0)
            first += count
        return whole.reshape(n_r * azimuths, *rest)

    field, direction, retardance, delay = map(joined, range(4))
    field /= math.sqrt(azimuths)
    return ModeMoves(
        field=field,
        direction=direction,
        retardance=retardance,
        delay=delay,
        shift=np.broadcast_to(np.float32(0.0), field.shape),
    )


def rms_radius(
    space: RadialGrid,
    spectrum: Complex[np.ndarray, "n_r n_pol n_bin"],
    weights: Float[np.ndarray, " n_bin"],
) -> float:
    r"""Return the beam's rms radius, the root of the mean of :math:`r^2`.

    The mean is over the nodes and the bins, weighed by
    :math:`n(\omega)|\mathbf E_\perp|^2` (SEP 62 section 5.5). For a Gaussian beam it is
    :math:`w/\sqrt2`, with :math:`w` the :math:`1/e^2` radius where the plane is, not at
    the waist. One inverse transform of the plane.

    Parameters
    ----------
    space : solprop.grid.RadialGrid
        The radial grid of the plane.
    spectrum : numpy.ndarray
        The transverse spectrum in either convention and any unit, shape
        ``(n_r, n_pol, n_bin)``.
    weights : numpy.ndarray
        Weight of each bin's squared field, not negative, shape ``(n_bin,)``:
        :func:`solprop.fourier.energy_weights` times the medium's real index.

    Returns
    -------
    float
        The radius, m; 0 for a plane without light.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.coupling.plate_radial import rms_radius
    >>> from solprop.grid import RadialGrid
    >>> space = RadialGrid(500e-6, 64)
    >>> beam = np.exp(-((space.k_r * 60e-6 / 2) ** 2))[:, None, None] + 0j
    >>> f"{rms_radius(space, beam, np.ones(1)):.4g}"
    '4.243e-05'
    """
    lit = np.flatnonzero(np.any(spectrum, axis=(0, 1)))

    def _content(chosen: slice) -> np.ndarray:
        """Return the content of some bins at each node."""
        bins = lit[chosen]
        samples = space.hankel.inverse(np.moveaxis(spectrum[:, :, bins], 0, -1))
        return np.sum(weights[bins] @ np.abs(samples) ** 2, axis=0)

    size = spectrum[:, :, :1].nbytes * lit.size
    content = space.radial_weights * sum(parallel_rows(lit.size, size, _content))
    total = float(np.sum(content))
    if total == 0.0:
        return 0.0
    return math.sqrt(float(np.sum(content * np.square(space.r))) / total)


def radial_plate(
    solver: PlateSolver,
    k_r: Float[np.ndarray, " n_r"],
    omega: Float[np.ndarray, " n_bin"],
    optics: Complex[np.ndarray, "n_r 2 n_bin"],
    energy: Float[np.ndarray, "n_r n_bin"],
    *,
    radius: float,
    warning_level: float,
) -> RadialPlate:
    """Take a radial plane through an untilted plate, one matrix a ring.

    Parameters
    ----------
    solver : solprop.crystal.plate.PlateSolver
        The plate, in the plane's medium, its normal along the beam.
    k_r : numpy.ndarray
        The rings' transverse wavenumbers, rad/m, not negative, shape ``(n_r,)``.
    omega : numpy.ndarray
        Neighbouring frequency bins in ascending order, rad/s, positive, shape
        ``(n_bin,)``. A bin where no ring holds energy is not solved, and the media need
        no index there.
    optics : numpy.ndarray
        The spectrum's ``(E_x, E_y)`` in the optics convention (the conjugate of the
        stored one), in any unit, shape ``(n_r, 2, n_bin)``; its phase counts from the
        window's first sample.
    energy : numpy.ndarray
        The energy each ring and bin carries, J: its axial flux, the axial field's
        included (:func:`solprop.coupling.flux.column_flux`), times the quadrature's
        weights; shape ``(n_r, n_bin)``, not negative, zero where `optics` is. A bin
        without energy on any ring leaves the plate dark, whatever `optics` holds there.
    radius : float
        The beam's rms radius at the plate, m, positive where there is light
        (:func:`rms_radius`). It only scales the walk-off that is reported.
    warning_level : float
        The error above which the plate warns.

    Returns
    -------
    RadialPlate
        The field behind the plate, the error and the energy's account.

    Raises
    ------
    CouplingError
        If the plate is tilted, `omega` does not ascend, `optics` or `energy` is not
        finite, `energy` is negative or is not zero where `optics` is, or `radius` is
        not positive and finite where there is light.
    CrystalError
        As :meth:`solprop.crystal.plate.PlateSolver.solve`.

    Warns
    -----
    RadialPlateWarning
        If the error exceeds `warning_level`, or has not settled at 128 azimuths.

    Examples
    --------
    A ring of light polarised along x at 0.1 rad, through 20 um of a crystal cut across
    its axis:

    >>> import numpy as np
    >>> from solprop.constants import C
    >>> from solprop.coupling.plate_radial import radial_plate
    >>> from solprop.crystal import CrystalMedium, CrystalOrientation
    >>> from solprop.crystal.plate import PlateSolver
    >>> from solprop.physdata import magnesium_fluoride
    >>> from solprop.spatial import SpatialMedium
    >>> medium = CrystalMedium.uniaxial(ordinary=magnesium_fluoride(axis="o"),
    ...     extraordinary=magnesium_fluoride(axis="e"), chi2=np.zeros((3, 6)),
    ...     form="d", source="none", symmetry_tolerance=0.0)
    >>> plate = PlateSolver(medium=medium, thickness=20e-6,
    ...     outside=SpatialMedium(material=1.0 + 0j), face="reflectionless",
    ...     orientation=CrystalOrientation(np.eye(3)), rotation=np.eye(3))
    >>> omega = np.array([2 * np.pi * C / 800e-9])
    >>> light = np.array([[[1.0], [0.0]]]) + 0j
    >>> result = radial_plate(plate, 0.1 * omega / C, omega, light, np.ones((1, 1)),
    ...     radius=50e-6, warning_level=0.05)
    >>> result.azimuths, f"{result.error:.4f}", abs(result.losses.total) < 1e-12
    (16, '0.0048', True)
    """
    if np.any(solver.rotation[:2, 2] != 0.0):
        msg = (
            "a tilted plate moves the beam off the axis of a radial plane, which "
            "cannot hold it: use a Cartesian plane, or an untilted plate"
        )
        raise CouplingError(msg)
    if np.any(np.diff(omega) <= 0.0):
        msg = "a plate takes its frequency bins in ascending order"
        raise CouplingError(msg)
    if not (np.all(np.isfinite(optics)) and np.all(np.isfinite(energy))):
        msg = "a radial plane's field and energy must be finite to pass a plate"
        raise CouplingError(msg)
    if np.any(energy < 0.0) or np.any(energy[~np.any(optics, axis=1)]):
        msg = (
            "a radial plane's energy must be not negative on every ring and bin, and "
            "zero where its field is zero"
        )
        raise CouplingError(msg)
    if np.any(energy) and not (radius > 0.0 and math.isfinite(radius)):
        msg = f"the beam's rms radius must be positive and finite, got {radius!r} m"
        raise CouplingError(msg)
    rings = _Rings(solver, k_r, omega, optics, energy)
    azimuths, error, converged = converge(rings.estimate, warning_level)
    result = rings.plate(azimuths, error, converged, radius)
    if error > warning_level or not converged:
        mode = int(np.argmax(result.walk_off))
        unsettled = f", not converged at {azimuths} azimuths" if not converged else ""
        msg = (
            "this plate does not keep a radial plane's field axisymmetric: "
            f"the field kept has an rms relative field error of {error:.3e}{unsettled} "
            f"(warning level {warning_level:g}; walk-off {result.walk_off[mode]:.3g} "
            f"rms radii of the beam, on {result.shares[mode]:.1g} of the energy). For "
            "the exact plate use a Cartesian plane"
        )
        warnings.warn(RadialPlateWarning(msg), skip_file_prefixes=PACKAGE_FILES)
    return result
