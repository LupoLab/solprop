# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

r"""Launch a field plane into a crystal at its true position and time (SEP 62).

A plane member (:meth:`solprop.crystal.launch.CrystalLaunch.plane`) is the light of
another stage in the medium before the entrance face. It is used as given: it is moved,
masked and carried through the face, and never resampled or rescaled.
:func:`~solprop.translate.crystal_launch.crystal_launch_state` realises it here.

**The run's frame** (SEP 62 section 4.8). The first plane member sets the run's
transverse axis, the line through its path origin along its normal, its laboratory axes,
the plane's own (:func:`plane_axis`), and its time origin, the delay of the plane's
reference. The phase of a reference is no part of the origin: light at ``2 omega`` must
gain twice the phase of light at ``omega``, so a run's quadratic source needs it in the
samples (:meth:`~solprop.coupling.plane.PlaneReference.clock`).

**One member, in order** (:func:`realise_plane`). In the optics convention a plane's
absolute spectrum is its samples times ``exp(i (phi + omega tau))``, and the physical
transverse wavevector is ``kappa = -k^(s)``.

1. The samples become the kernel's: conjugated, with the phase origin at the first time
   sample.
2. *Time and phase.* The reference less the run's origin, ``(phi, dtau)``, is applied as
   ``exp(-i (phi + omega dtau))``, the conjugate of the optics factor, with ``omega``
   absolute on field and envelope grids alike: the member arrives ``dtau`` later. Every
   plane, the first included, takes its whole ``phi``.
3. *Position.* The window's centre lies at the held shift plus the offset of the path
   origin from the run's, ``d``. The field is multiplied by ``exp(-i k^(s) . d)``, the
   conjugate of ``exp(-i kappa . d)``: the beam moves by ``+d``.
4. *The mask.* The field becomes equal-flux ``(b_s, b_p)``, and what is evanescent
   outside or off the crystal's mask is zeroed. The product box is not applied: a run
   holds light beyond it, which a cut would take from the run that continues it. The
   share outside the box is reported, and warned about.
5. *The face.* ``(b_s, b_p)`` crosses onto the two branches.

Steps 2 and 3 are one number per column and bin, so they commute with the change to
``(s, p)``.

**Both moves are periodic**, and light that crosses an edge comes back in at the other
side, where nothing in the result shows it. Each is therefore judged beforehand on
unwrapped positions and times, of the axial flux, before the mask
(:func:`~solprop.coupling.position.crossing_shares`,
:func:`~solprop.coupling.moves.delayed_shares`).

**What the absorber would take.** The moves are not at fault for light that a plane
brought to the ends of its own window, but a run with a temporal absorber removes it.
Its share is judged where the plane arrives (:func:`refuse_absorbed`), by the driver,
which knows the run's absorber.

**Two measures.** Energies are the axial flux (SEP 62 section 4.2), in which evanescent
light has none: ``given = launched + reflected + cut``. The launch budget judges the
share of the weighted squared field instead, as for every member, which counts it.
"""

import logging
import math
from collections.abc import Sequence
from typing import cast

import numpy as np
from jaxtyping import Complex, Float

from solprop import fourier
from solprop.constants import EPS0, C
from solprop.coupling.moves import delayed_shares
from solprop.coupling.plane import (
    FieldPlane,
    PlaneGeometry,
    PlaneReference,
)
from solprop.coupling.port import plane_grid_refusal, plane_medium_refusal
from solprop.coupling.position import (
    WRAPPED_SHARE,
    crossing_shares,
    flux_content,
    judge_crossing,
    translation_factor,
)
from solprop.crystal.face import Face
from solprop.crystal.launch import CrystalLaunch, LaunchMember, PlaneLaunch
from solprop.exceptions import TranslationError
from solprop.grid import FreeGrid, LineGrid, PlaneWaveGrid, TimeGrid
from solprop.translate.crystal_face import (
    column_tiles,
    equal_flux_energy,
    oblique_energy,
    transverse_to_sp,
)
from solprop.translate.crystal_member import (
    LaunchRun,
    MemberAccount,
    component_energy,
    cross_face,
    removed_share,
)

__all__ = [
    "plane_axis",
    "realise_plane",
    "refuse_absorbed",
    "refuse_another_medium",
    "refuse_planes",
]

logger = logging.getLogger(__name__)

_SAME_AXES = 1e-12
"""The largest difference of a component of two members' normals or x axes."""

_SAME_PLANE = 1e-9
"""The largest distance along the normal between two members' path origins, m: a delay
of 3.3e-18 s."""

_UNMOVED = 1e-12
"""The largest offset of a beam from the run's axis that counts as none, m: that of
:func:`~solprop.coupling.coupler.couple`."""

_BOX_SHARE = 1e-6
"""The least share outside the product box that is warned about: a split run's own exit
has some 1e-9 there, above a launch budget that admits rounding only."""

_DECLARED = (
    "a beam built on its own, whose path was never carried here, is stated on the "
    "first plane and its clock: dataclasses.replace(plane, "
    "geometry=dataclasses.replace(first.geometry, held=(0.0, 0.0)), "
    "reference=first.reference.clock().plus(PlaneReference(0, delay))), which puts it "
    "on the axis of the first plane's path; for a beam that follows the first one "
    "where that is held aside, keep held=first.geometry.held"
)
"""The way out for a beam that shares no path with the first plane."""


def _planes(launch: CrystalLaunch) -> list[FieldPlane]:
    """Return the launch's field planes, in order."""
    return [member.plane.plane for member in launch.members if member.plane]


def refuse_planes(
    launch: CrystalLaunch, grid: TimeGrid, space: PlaneWaveGrid | FreeGrid
) -> None:
    """Refuse a field plane whose record the run cannot take (SEP 62 section 4.8).

    By :func:`~solprop.coupling.port.plane_grid_refusal`.

    Parameters
    ----------
    launch : CrystalLaunch
        The launch; members of other kinds are not looked at.
    grid : TimeGrid
        The run's temporal grid.
    space : PlaneWaveGrid or FreeGrid
        The run's transverse grid.

    Raises
    ------
    TranslationError
        If the run is a plane wave; if a plane's time samples or transverse grid are
        not the run's; if its field outside its samples is unknown; or if
        it holds light outside the active band of the run or of its own grid, where no
        medium is evaluated and the light has no flux to report.

    Examples
    --------
    A launch without a plane is not judged:

    >>> from solprop.crystal import CrystalLaunch
    >>> from solprop.grid import FieldGrid, PlaneWaveGrid
    >>> from solprop.pulses import GaussianPulse
    >>> from solprop.translate.crystal_plane import refuse_planes
    >>> pulse = GaussianPulse(wavelength=800e-9, fwhm=30e-15, energy=1.0)
    >>> grid = FieldGrid.from_limits(1e-3, 800e-9, (500e-9, 2e-6), 200e-15)
    >>> refuse_planes(CrystalLaunch.ordinary(pulse), grid, PlaneWaveGrid())
    """
    for plane in _planes(launch):
        refusal = plane_grid_refusal(plane, grid, space)
        if refusal is not None:
            raise TranslationError(refusal)


def refuse_another_medium(launch: CrystalLaunch, entrance: Face | None) -> None:
    """Refuse a field plane in another medium than the entrance face's (SEP 62 V15).

    By :func:`~solprop.coupling.port.plane_medium_refusal`.

    Parameters
    ----------
    launch : CrystalLaunch
        The launch, whose planes are on grids :func:`refuse_planes` admits.
    entrance : Face or None
        The entrance face; None only for a launch that nothing crosses.

    Raises
    ------
    TranslationError
        If more than 1e-6 of a plane's light would be measured otherwise.

    Examples
    --------
    >>> from solprop.crystal import CrystalLaunch
    >>> from solprop.pulses import GaussianPulse
    >>> from solprop.translate.crystal_plane import refuse_another_medium
    >>> pulse = GaussianPulse(wavelength=800e-9, fwhm=30e-15, energy=1.0)
    >>> refuse_another_medium(CrystalLaunch.ordinary(pulse), None)
    """
    if entrance is None:
        return
    for plane in _planes(launch):
        refusal = plane_medium_refusal(plane, entrance.outside)
        if refusal is not None:
            raise TranslationError(refusal)


def plane_axis(launch: CrystalLaunch) -> tuple[PlaneGeometry | None, float]:
    """Return the axis a launch's field planes give the run, and how far they are apart.

    Parameters
    ----------
    launch : CrystalLaunch
        The launch.

    Returns
    -------
    axis : PlaneGeometry or None
        The first plane's geometry: its path origin along its normal is the run's axis,
        and its axes are the run's laboratory frame. None without a plane.
    mismatch : float
        The largest distance along the normal of another plane's path origin from the
        first's, m.

    Raises
    ------
    TranslationError
        If two planes' normals or x axes differ by more than 1e-12, which no
        translation makes up for; if their path origins lie more than 1e-9 m apart along
        the normal; or if one of several planes has a reference not calibrated in both
        phase and delay, so that their relative phase or delay is unknown.

    Examples
    --------
    >>> from solprop.crystal import CrystalLaunch
    >>> from solprop.pulses import GaussianPulse
    >>> from solprop.translate.crystal_plane import plane_axis
    >>> pulse = GaussianPulse(wavelength=800e-9, fwhm=30e-15, energy=1.0)
    >>> plane_axis(CrystalLaunch.ordinary(pulse))
    (None, 0.0)
    """
    planes = _planes(launch)
    if not planes:
        return None, 0.0
    axis = planes[0].geometry
    mismatch = 0.0
    for plane in planes[1:]:
        where = plane.geometry
        turned = np.subtract((where.normal, where.x_axis), (axis.normal, axis.x_axis))
        if not np.max(np.abs(turned)) <= _SAME_AXES:
            msg = (
                f"the field planes of one launch share their axes: one has normal "
                f"{where.normal} and x axis {where.x_axis}, the first {axis.normal} "
                f"and {axis.x_axis}. A turned plane is not a moved one: turn it with "
                "the optics that turn the light (transport with a Mirror). Beams that "
                "cross at a small angle share one normal, and the angle is in the "
                "field: build both on one plane and tilt one, transport with "
                "Alignment(tilt=(x, y), model_error=...), or launch it from outside, "
                "CrystalLaunch.external(beam, angle=...)"
            )
            raise TranslationError(msg)
        along = float(np.subtract(where.origin, axis.origin) @ np.array(axis.normal))
        if not abs(along) <= _SAME_PLANE:
            msg = (
                f"a field plane's path origin lies {along:.3e} m along the normal from "
                f"the first's, more than {_SAME_PLANE:g} m: field planes are launched "
                "from one plane, so carry the nearer one on to the other's "
                f"(transport with FreeSpace); {_DECLARED}"
            )
            raise TranslationError(msg)
        mismatch = max(mismatch, abs(along))
    for plane in planes if len(planes) > 1 else ():
        known = plane.reference.calibrated
        if set(known) != {"phase", "delay"}:
            msg = (
                "field planes launched together need references calibrated in phase "
                f"and delay, and one is calibrated in {known!r}: when and with what "
                "phase it meets the others is not known. State it, "
                "dataclasses.replace(plane, reference=PlaneReference(phase, delay)), "
                "or launch that plane alone"
            )
            raise TranslationError(msg)
    return axis, mismatch


def realise_plane(
    member: LaunchMember,
    run: LaunchRun,
    entrance: Face,
    index: Float[np.ndarray, " n_omega"],
    *,
    origin: PlaneReference,
    axis: PlaneGeometry,
) -> tuple[
    Complex[np.ndarray, "n_modes 2 n_omega"],
    MemberAccount,
    Float[np.ndarray, " n_omega"],
]:
    """Realise a field plane as branch amplitudes at its true position and time.

    The steps are in the module docstring. A warning is logged when the share of its
    energy launched outside the product box exceeds the budget in force and 1e-6.

    Parameters
    ----------
    member : LaunchMember
        A plane member on the run's grids and in the entrance's medium.
    run : LaunchRun
        What the run's members are realised on
        (:func:`~solprop.translate.crystal_launch.crystal_launch_state`).
    entrance : Face
        The entrance face.
    index : numpy.ndarray
        The real index per bin of the medium outside it, positive, shape (n_omega,).
    origin : PlaneReference
        The run's time origin, which has no phase.
    axis : PlaneGeometry
        The run's axis (:func:`plane_axis`).

    Returns
    -------
    state : numpy.ndarray
        The branch amplitudes, V/m equal-flux, kernel convention, shape (n_modes, 2,
        n_omega).
    account : MemberAccount
        The member's energies.
    oblique : numpy.ndarray
        The :func:`~solprop.translate.crystal_face.oblique_energy` of its light before
        the face, shape (n_omega,).

    Raises
    ------
    TranslationError
        If the plane's energy is not a finite positive number; if its place or its delay
        carries more than 1e-4 of its energy past the window's edge or end, or more out
        of the window less its outer band or collar than the larger of 1e-4 and what lay
        there before; or if more than the launch budget of its field norm lies where the
        run carries no light.
    """
    grid, space = run.grid, cast("FreeGrid", run.space)
    plane = cast("PlaneLaunch", member.plane).plane
    samples = plane.samples
    if samples.shape[1] == 1:
        # One stored component is E_x (SEP 62 section 4.2).
        samples = np.concatenate([samples, np.zeros_like(samples)], axis=1)
    field = fourier.spectrum_to_internal(samples, kind=grid.kind)
    with np.errstate(over="ignore", invalid="ignore"):  # refused by name just below
        formed, eta = transverse_to_sp(field, index, grid, space)
        given = float(np.sum(equal_flux_energy(formed, grid, space)))
    if not 0.0 < given < math.inf:
        msg = (
            f"the field plane carries an energy of {given} through its own medium: it "
            "holds only evanescent light, or its samples under- or overflow. Check "
            "their unit, V/m"
        )
        raise TranslationError(msg)
    relative = plane.reference.minus(origin)
    _refuse_late(formed, relative.delay, grid, space)
    move = _place(plane.geometry, axis, space)
    _refuse_aside(field, eta, move, grid, space)
    # Both in the kernel's convention, the conjugates of the optics factors.
    factor = np.conj(relative.factor(grid.omega))
    if move != (0.0, 0.0):
        factor = factor * translation_factor(space, move)[:, None]
    formed *= np.broadcast_to(factor, eta.shape)[:, None, :]
    arriving = _power(formed, grid, space)

    propagating = eta > 0.0
    keep = run.tables.admitted & propagating
    removed = _refuse_lost(field, keep, propagating, run)
    cut = float(
        np.sum(equal_flux_energy(np.where(keep[:, None], 0.0, formed), grid, space))
    )
    formed = np.where(keep[:, None], formed, 0.0)
    beyond = np.where(run.box[:, None, None], 0.0, formed)
    outside_box = float(np.sum(equal_flux_energy(beyond, grid, space))) / given
    if outside_box > max(run.budget, _BOX_SHARE):
        logger.warning(
            "%.3e of the energy of a field plane is launched outside the product box, "
            "at angles so steep that the light it generates can fold back onto the "
            "grid. If the plane is the exit of a crystal run on the same grid, nothing "
            "needs doing, since that run held this light too: see its statistic "
            "product_margin_share. Optics that steepen the beam "
            "(a lens, a telescope) can add more: then sample the transverse grid more "
            "finely, from the stage that made the plane on",
            outside_box,
        )
    amplitudes, reflected = cross_face(formed, run, entrance, index)
    account = MemberAccount(
        kind=member.kind,
        given=given,
        launched=equal_flux_energy(amplitudes, grid, space),
        reflected=reflected,
        component_energy=component_energy(formed, index, grid, space),
        directions=None,
        removed_share=removed,
        cut=cut,
        outside_box=outside_box,
        power=arriving,
    )
    return amplitudes, account, oblique_energy(formed, index, grid, space)


def refuse_absorbed(
    accounts: Sequence[MemberAccount],
    rate: Float[np.ndarray, " n_t"] | None,
    grid: TimeGrid,
) -> None:
    """Refuse a field plane whose light starts where the temporal absorber acts.

    At most :data:`~solprop.coupling.position.WRAPPED_SHARE` of a plane's energy may lie
    at samples where the absorber's rate is not zero, whether the plane's own delay put
    it there or it was there in the plane's record.

    Parameters
    ----------
    accounts : sequence of MemberAccount
        The accounts of the launch's members; those without a `power` are not judged.
    rate : numpy.ndarray or None
        The run's temporal absorber on the time samples, 1/m, shape (n_t,); None for a
        run without one, which removes nothing.
    grid : TimeGrid
        The run's temporal grid.

    Raises
    ------
    TranslationError
        If a plane has more there, with its share and the way out: a wider window for
        any launch, or for a plane alone a later time origin, where that helps. Beside
        another member a later origin would change the delay between the two, or carry
        another plane into the absorber.

    Examples
    --------
    >>> from solprop.translate.crystal_plane import refuse_absorbed
    >>> from solprop.grid import FieldGrid
    >>> grid = FieldGrid.from_limits(1e-3, 800e-9, (500e-9, 2e-6), 200e-15)
    >>> refuse_absorbed([], None, grid)
    """
    if rate is None:
        return
    acting = rate != 0.0
    for power in (one.power for one in accounts if one.power is not None):
        total = float(np.sum(power))
        share = float(np.sum(power[acting])) / total
        if share <= WRAPPED_SHARE:
            continue
        t = np.asarray(grid.t)
        arrival = float(power @ t) / total
        ways = (
            "put every plane on a wider time window, regrid(plane, grid, "
            "truncate=True), and run the crystal on it"
        )
        after, _, past = delayed_shares(power, grid, -arrival)
        if len(accounts) > 1:
            ways += (
                ". Starting this window later instead means moving every other member "
                "of the launch by the same time"
            )
        elif max(after, past) <= WRAPPED_SHARE:  # not so with light at both ends
            ways += (
                f", or, since it is centred at {arrival:.3e} s, start the window "
                "later: regrid(plane, plane.grid, delay=plane.reference.delay + "
                f"{arrival:.3e}, truncate=True)"
            )
        collar = grid.t_collar
        msg = (
            f"a field plane arrives with {share:.3e} of its energy at the ends of the "
            "time window, where the run's temporal absorber would remove it, above "
            f"{WRAPPED_SHARE:g}. The window less its collar is "
            f"[{collar.one_low:.3e}, {collar.one_high:.3e}] s: {ways}"
        )
        raise TranslationError(msg)


def _place(
    where: PlaneGeometry, axis: PlaneGeometry, space: FreeGrid
) -> tuple[float, float]:
    """Return where a plane's window centre lies on the run's axes, m.

    The held shift plus the transverse offset of the path origin, exactly zero within
    1e-12 m; a line, uniform in y, has no y.
    """
    apart = np.subtract(where.origin, axis.origin)
    x = where.held[0] + float(apart @ np.array(axis.x_axis))
    y = where.held[1] + float(apart @ np.array(axis.y_axis))
    if isinstance(space, LineGrid):
        y = 0.0
    return (0.0, 0.0) if max(abs(x), abs(y)) <= _UNMOVED else (x, y)


def _refuse_late(
    formed: Complex[np.ndarray, "n_modes 2 n_omega"],
    delay: float,
    grid: TimeGrid,
    space: FreeGrid,
) -> None:
    """Refuse a delay that carries a member's light out of the time window.

    The share in the collar after the periodic delay needs no test: what lies there was
    beyond the inner window in unwrapped time, so the first share bounds it, to half a
    time step.
    """
    if delay == 0.0:
        return
    after, before, past = delayed_shares(_power(formed, grid, space), grid, delay)
    collar = grid.t_collar
    window = f"[{collar.one_low:.3e}, {collar.one_high:.3e}] s"
    _refuse_crossing(
        (after, before, past),
        cause=f"a field plane arrives {abs(delay):.3e} s "
        f"{'after' if delay > 0.0 else 'before'} the first plane's time origin, by "
        "their references",
        inner=f"out of the time window less its collar, {window}",
        edge="past the window's end",
        remedy="put the planes on a wider time window, regrid(plane, grid, "
        "truncate=True), and run the crystal on it, or delay one of the beams on its "
        f"way; {_DECLARED}",
    )


def _refuse_aside(
    field: Complex[np.ndarray, "n_modes 2 n_omega"],
    eta: Float[np.ndarray, "n_modes n_omega"],
    move: tuple[float, float],
    grid: TimeGrid,
    space: FreeGrid,
) -> None:
    """Refuse a place that carries a member's light out of the transverse window.

    The share in the outer band after the periodic move is bounded by the first share,
    as in time (:func:`_refuse_late`).
    """
    if move == (0.0, 0.0):
        return
    weights = (
        0.5 * EPS0 * C * fourier.energy_weights(grid.n_omega, grid.dt, kind=grid.kind)
    )
    lit = np.where(eta[:, None] > 0.0, field, 0.0)
    content = flux_content(
        lit, eta.astype(np.complex128), np.asarray(grid.omega), weights, space
    )
    _refuse_crossing(
        crossing_shares(content[None], space, np.array([move])),
        cause=f"a field plane lies at ({move[0]:.3e}, {move[1]:.3e}) m on the run's "
        "axis, by its held shift and its path origin",
        inner="out of the window less its outer band",
        edge="past the window's edge",
        remedy="widen the window, from the stage that made the plane on, or bring the "
        "beam nearer the axis on its way",
    )


def _refuse_crossing(
    shares: tuple[float, float, float],
    *,
    cause: str,
    inner: str,
    edge: str,
    remedy: str,
) -> None:
    """Refuse the shares of a move that :func:`judge_crossing` does not admit.

    - ``shares``: after the move beyond the inner window, there before it, and past the
      window's edge; NaN passes neither rule.
    """
    admitted, allowed = judge_crossing(shares)
    if admitted:
        return
    after, _, past = shares
    if past <= WRAPPED_SHARE:
        share, where = after, inner
    else:
        share, allowed, where = past, WRAPPED_SHARE, edge
    msg = (
        f"{cause}, which carries {share:.3e} of its energy {where}, above "
        f"{allowed:.3e}. The move is periodic, and light that leaves on one side would "
        f"come back in on the other: {remedy}"
    )
    raise TranslationError(msg)


def _power(
    formed: Complex[np.ndarray, "n_modes 2 n_omega"], grid: TimeGrid, space: FreeGrid
) -> Float[np.ndarray, " n_t"]:
    """Return the cycle-averaged power at each time sample, over the plane, any unit."""
    weights = np.asarray(space.spectral_weights)
    power = np.zeros(grid.n_t)
    for tile in column_tiles(grid, weights.size):
        waves = fourier.inverse(formed[tile], kind=grid.kind)
        if grid.kind == "field":
            waves = fourier.analytic_signal(np.real(waves))
        power += np.einsum("c,cjt->t", weights[tile], np.abs(waves) ** 2)
    return power


def _refuse_lost(
    field: Complex[np.ndarray, "n_modes 2 n_omega"],
    keep: np.ndarray,
    propagating: np.ndarray,
    run: LaunchRun,
) -> float:
    """Return the share of a member's in-band norm off `keep`, within the budget."""
    share = removed_share(field, keep, run.band, run.grid, run.column_weight)
    if share <= run.budget:
        return share
    evanescent = removed_share(
        field, propagating, run.band, run.grid, run.column_weight
    )
    msg = (
        f"the field plane puts {share:.3e} of its field norm where the run carries "
        f"no light, above the launch budget of {run.budget:.3e}: {evanescent:.3e} is "
        "evanescent outside the entrance face, and the rest is off the crystal's "
        "sample mask (below cutoff, crowded or evanescent). It would be removed, and a "
        "plane is never rescaled to make up for it: lower cutoff_fraction, where a "
        "branch is cut off (the construction report gives each branch's reach), take "
        "the steep light out on the way, or state a larger launch_budget"
    )
    raise TranslationError(msg)
