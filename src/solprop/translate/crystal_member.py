# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""What the members of a crystal launch share: the run they are realised on, and steps.

:func:`~solprop.translate.crystal_launch.crystal_launch_state` realises each member of a
launch as branch amplitudes: a beam or a sampled field there, a field plane in
:mod:`~solprop.translate.crystal_plane`. Both take a :class:`LaunchRun`, judge what is
zeroed by :func:`removed_share`, carry light from outside through the entrance face by
:func:`cross_face`, and return a :class:`MemberAccount` of the member's energies.
"""

from typing import NamedTuple

import numpy as np
from jaxtyping import Bool, Complex, Float

from solprop import fourier
from solprop.constants import C
from solprop.crystal.face import Face, entrance_reflection, outside_vectors
from solprop.crystal.launch import MemberKind
from solprop.crystal.medium import CrystalMedium, CrystalOrientation
from solprop.crystal.thresholds import CrystalThresholds
from solprop.grid import FreeGrid, PlaneWaveGrid, TimeGrid
from solprop.translate.crystal import BranchTables, crystal_columns
from solprop.translate.crystal_face import (
    active_bins,
    column_tiles,
    crystal_branch_vectors,
    crystal_face_maps,
    equal_flux_energy,
)

__all__ = [
    "LaunchRun",
    "MemberAccount",
    "component_energy",
    "cross_face",
    "removed_share",
]


class MemberAccount(NamedTuple):
    """The energy account of one launch member (SEP 62 section 4.5).

    Energies are in J on a Cartesian grid, J/m on a line and J/m^2 on the plane wave.
    To rounding, ``given = launched.sum() + reflected + cut`` for a member that crossed
    the face and ``given = launched.sum()`` for a beam inside. A sampled field and a
    field plane are never rescaled. For branch amplitudes ``given - launched.sum()`` is
    all the energy cut; for laboratory fields it is the part outside the product box
    alone, since light off the mask has no branch amplitudes and counts in
    `removed_share` only.

    Attributes
    ----------
    kind : str
        What the member is, as :attr:`~solprop.crystal.launch.LaunchMember.kind`.
    given : float
        The member's requested energy: for a member from outside the vector flux of
        its field before the face, for one inside the crystal's. For a sum of pulses,
        each scaled to its own request, that of the summed field, which is the sum of
        the requests where the spectra do not overlap. For a field plane its
        own vector flux in the run's active band. For sampled branch
        amplitudes the energy of the array as given, over every column and bin; for
        sampled laboratory fields that of the amplitudes they project to wherever the
        mask admits the branches, in the product box or not.
    launched : numpy.ndarray
        The crystal's energy per branch and bin, shape (2, n_omega).
    reflected : float
        The energy reflected at the face: under a Fresnel face that of the reflected
        waves themselves, under a reflectionless one the incident energy less the
        launched, zero to rounding. 0.0 for a member that does not cross.
    component_energy : float or None
        The outside field's energy before the face as the per-component measure of a
        plane reads it, low by ``cos^2(theta)`` for p light; None for a member that
        does not cross. A field plane's is of the light the mask admits.
    directions : numpy.ndarray or None
        The unit wave normal inside, laboratory ``(x, y, z)``, of the beam's axis at
        each carrier of its pulse and on each branch, shape (n_carriers, 2, 3); a
        pulse without a stated carrier (a measured one) has none. NaN at a carrier
        outside the active band, or at which the axis is off the crystal's mask. None
        for a member that does not cross and for a field plane, which states no axis.
    removed_share : float
        The share of the member's in-band norm zeroed off the mask or outside the box,
        before it was scaled to its request; for a member from outside, also of its
        light that no column stands for; for a sum of pulses the largest of their own
        shares; for a sampled field, which is not scaled, the
        share over every bin of the array as given. A field plane is not scaled either:
        its share is of light that is evanescent outside or off the mask, and what lies
        outside the box is kept (`outside_box`).
    cut : float
        The vector flux of a field plane's light that propagates outside and is off the
        mask; 0.0 for any other member. Evanescent light carries none.
    outside_box : float
        The share of `given` that a field plane launches outside the product box; 0.0
        for any other member, which is cut there.
    power : numpy.ndarray or None
        A field plane's cycle-averaged power at each time sample of the run, where its
        delay puts it, any unit, shape (n_t,); None for any other member.

    Examples
    --------
    A plane wave of 1 J/m^2, 5 % reflected at the face and the rest on the slow branch:

    >>> import numpy as np
    >>> from solprop.translate.crystal_member import MemberAccount
    >>> account = MemberAccount(
    ...     kind="external", given=1.0, launched=np.array([[0.25, 0.7], [0.0, 0.0]]),
    ...     reflected=0.05, component_energy=1.0, directions=None, removed_share=0.0)
    >>> np.sum(account.launched, axis=1).tolist()  # per branch
    [0.95, 0.0]
    >>> bool(np.isclose(np.sum(account.launched) + account.reflected, account.given))
    True
    """

    kind: MemberKind
    given: float
    launched: Float[np.ndarray, "2 n_omega"]
    reflected: float
    component_energy: float | None
    directions: Float[np.ndarray, "n_carriers 2 3"] | None
    removed_share: float
    cut: float = 0.0
    outside_box: float = 0.0
    power: Float[np.ndarray, " n_t"] | None = None

    @property
    def crossed(self) -> bool:  # numpydoc ignore=RT01
        """Whether the member came from outside, through the entrance face."""
        return self.kind in ("external", "plane")


class LaunchRun(NamedTuple):
    """What a run's members are realised on.

    :func:`~solprop.translate.crystal_launch.crystal_launch_state` builds it once, from
    the run's configuration.

    Attributes
    ----------
    grid : solprop.grid.TimeGrid
        The run's temporal grid.
    space : solprop.grid.PlaneWaveGrid or solprop.grid.FreeGrid
        The run's transverse grid.
    medium : solprop.crystal.medium.CrystalMedium
        The crystal.
    orientation : solprop.crystal.medium.CrystalOrientation
        How the crystal is cut and turned.
    thresholds : solprop.crystal.thresholds.CrystalThresholds
        The limits of the branch tables and of the product box.
    plane_normal_axis : int or None
        The principal axis whose plane a branch label names in a biaxial crystal.
    tables : solprop.translate.crystal.BranchTables
        The run's branch tables.
    beta1 : float
        The frame's group delay per length, s/m.
    largest_index : float
        The crystal's largest principal index at the grid's reference wavelength.
    band : numpy.ndarray
        The active bins, all of positive frequency, bool, shape (n_omega,).
    box : numpy.ndarray
        The columns inside the product box, bool, shape (n_modes,).
    column_weight : numpy.ndarray
        The transverse Parseval weight of each column, shape (n_modes,).
    budget : float
        The launch budget in force.
    """

    grid: TimeGrid
    space: PlaneWaveGrid | FreeGrid
    medium: CrystalMedium
    orientation: CrystalOrientation
    thresholds: CrystalThresholds
    plane_normal_axis: int | None
    tables: BranchTables
    beta1: float
    largest_index: float
    band: Bool[np.ndarray, " n_omega"]
    box: Bool[np.ndarray, " n_modes"]
    column_weight: Float[np.ndarray, " n_modes"]
    budget: float

    def kept(self) -> Bool[np.ndarray, "n_modes n_omega"]:
        """Return the samples a member may fill: on the mask and in the box.

        Returns
        -------
        numpy.ndarray
            True where it may, bool, shape (n_modes, n_omega).
        """
        return self.tables.admitted & self.box[:, None]


def cross_face(
    formed: Complex[np.ndarray, "n_modes 2 n_omega"],
    run: LaunchRun,
    entrance: Face,
    index: Float[np.ndarray, " n_omega"],
) -> tuple[Complex[np.ndarray, "n_modes 2 n_omega"], float]:
    """Carry outside ``(b_s, b_p)`` onto the branches; also the reflected energy.

    Parameters
    ----------
    formed : numpy.ndarray
        The equal-flux amplitudes before the face, V/m, shape (n_modes, 2, n_omega),
        zero where the run carries no light.
    run : LaunchRun
        What the run's members are realised on.
    entrance : solprop.crystal.face.Face
        The entrance face.
    index : numpy.ndarray
        The real index per bin of the medium outside it, shape (n_omega,).

    Returns
    -------
    amplitudes : numpy.ndarray
        The branch amplitudes behind the face, V/m equal-flux, the shape of `formed`.
    reflected : float
        A Fresnel face's is the energy of the reflected waves, formed from the fields
        and not as a difference. A reflectionless face has no reflected waves: it is
        what the incident flux exceeds the launched by, zero to rounding.
    """
    grid, space = run.grid, run.space
    active = active_bins(grid)
    omega = np.asarray(grid.omega, dtype=np.float64)[active]
    q_x, q_y = crystal_columns(space)
    fresnel = entrance.model == "fresnel"
    amplitudes = np.zeros_like(formed)
    returned = np.zeros_like(formed) if fresnel else formed
    for tile in column_tiles(grid, q_x.size):
        inside = crystal_branch_vectors(run.tables, grid, space, columns=tile)
        maps = crystal_face_maps(
            entrance,
            run.tables,
            grid,
            space,
            index=index,
            columns=tile,
            inside=inside,
        )
        # The pair last, as a column vector per sample.
        incident = np.moveaxis(formed[tile][..., active], 1, 2)[..., None]
        crossing = (maps.entrance @ incident)[..., 0]
        amplitudes[tile][..., active] = np.moveaxis(crossing, 2, 1)
        if fresnel:
            backward, _, _ = outside_vectors(
                index[active], omega, q_x[tile, None], q_y[tile, None], direction=-1
            )
            reflected = entrance_reflection(backward, inside, crossing)
            returned[tile][..., active] = np.moveaxis(reflected, 2, 1)
    energy = float(np.sum(equal_flux_energy(returned, grid, space)))
    if not fresnel:
        energy -= float(np.sum(equal_flux_energy(amplitudes, grid, space)))
    return amplitudes, energy


def component_energy(
    amplitudes: Complex[np.ndarray, "n_modes 2 n_omega"],
    index: Float[np.ndarray, " n_omega"],
    grid: TimeGrid,
    space: PlaneWaveGrid | FreeGrid,
) -> float:
    """Return the per-component measure ``(eps0 c / 2) sum eta |E_perp|^2``.

    As :class:`~solprop.spatial.SpatialFlux` weighs a plane. With ``E_perp =
    (b_s s_hat + b_p cos(theta) q_hat) / sqrt(eta)`` it is the equal-flux energy of
    ``(b_s, cos(theta) b_p)``.

    Parameters
    ----------
    amplitudes : numpy.ndarray
        The equal-flux ``(b_s, b_p)`` outside, V/m, shape (n_modes, 2, n_omega).
    index : numpy.ndarray
        The real index per bin of the medium outside, shape (n_omega,).
    grid : solprop.grid.TimeGrid
        The run's temporal grid.
    space : solprop.grid.PlaneWaveGrid or solprop.grid.FreeGrid
        The run's transverse grid.

    Returns
    -------
    float
        The energy: J on a Cartesian grid, J/m on a line, J/m^2 on the plane wave.
    """
    active = active_bins(grid)
    wavenumber = index[active] * np.asarray(grid.omega, dtype=np.float64)[active] / C
    q_x, q_y = crystal_columns(space)
    sine = np.hypot(q_x, q_y)[:, None] / wavenumber
    weighted = amplitudes.copy()
    weighted[:, 1, active] *= np.sqrt(np.maximum(1.0 - sine**2, 0.0))
    return float(np.sum(equal_flux_energy(weighted, grid, space)))


def removed_share(
    field: Complex[np.ndarray, "n_modes n_pol n_omega"],
    keep: Bool[np.ndarray, "n_modes n_omega"],
    band: Bool[np.ndarray, " n_omega"],
    grid: TimeGrid,
    column_weight: Float[np.ndarray, " n_modes"],
) -> float:
    """Return the share of the weighted squared norm in `band` that lies off `keep`.

    ``sum_c w_c sum_b w_b sum_pol |field|^2`` over the bins of `band`, with ``w_b``
    the grid's energy weights by its kind, as
    :meth:`~solprop.pulses.SpatialPulse.build` judges its nonpropagating columns
    against its in-band norm: what lies outside the band is cut and not judged. Zero
    for a field with no norm there.

    Parameters
    ----------
    field : numpy.ndarray
        The field, shape (n_modes, n_pol, n_omega).
    keep : numpy.ndarray
        The samples that are kept, bool, shape (n_modes, n_omega).
    band : numpy.ndarray
        The bins that are judged, bool, shape (n_omega,).
    grid : solprop.grid.TimeGrid
        The temporal grid.
    column_weight : numpy.ndarray
        The transverse weight ``w_c`` of each column, shape (n_modes,).

    Returns
    -------
    float
        The share, from 0 to 1.
    """
    weights = fourier.energy_weights(grid.n_omega, grid.dt, kind=grid.kind)
    norm = column_weight[:, None] * weights[None, :] * np.sum(np.abs(field) ** 2, 1)
    total = float(np.sum(norm[:, band]))
    if total == 0.0:
        return 0.0
    return float(np.sum(norm[~keep & band[None, :]])) / total
