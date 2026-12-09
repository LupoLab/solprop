# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Shared cases of SEP 57's backend parity: ten intervals of the fibre on the lattice.

The fibre of SEP 57 section 2 (``index_profile_cases``) on the smallest radial and line
grids that resolve its aperture at the band's top, a 10 um beam over ten intervals of
its lattice on an envelope or a field grid, linear or with a Kerr response; the class R
budget of two runs of one march on the lattice (:func:`class_r_bound`), fixed from the
operation counts; and the profile switched off for a guard (:func:`without_profile`).
Native's run tests (``backends/test_native_index_profile.py``) and the parity
catalogue's rows (``backends/free_rows.py``) build on them.
"""

import dataclasses
import math

import numpy as np

from bounds import UNIT_ROUNDOFF, propagation_growth
from index_profile_cases import FIBRE, INDEX, RADIUS, unframed
from solprop.driver import SimulationSettings
from solprop.driver.simulation import Simulation
from solprop.grid import EnvelopeGrid, FieldGrid, LineGrid, RadialGrid
from solprop.nonlinear.responses import KerrResponse
from solprop.profiles import Linear
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.spatial import SpatialMedium
from solprop.stepper import FixedSchedule, LowStorageRungeKutta, PIController
from solprop.translate.index_profile import profile_lattice
from solprop.translate.problem import PropagationProblem
from solprop.transverse_profile import PowerLawProfile, TransverseProfile

SPACING = 25e-6
"""The lattice's interval, m: inside the fibre's largest, ``z_p / 10``."""

INTERVALS = 10
LENGTH = INTERVALS * SPACING

SPACES = {
    # The smallest grids that resolve the guide's aperture at the band's top.
    "radial": RadialGrid(3 * RADIUS, 128, collar_fraction=0.0),
    "line": LineGrid(3 * RADIUS, 256, collar_fraction=0.0),
}

GRIDS = {
    "envelope": EnvelopeGrid.from_limits(
        LENGTH, 1064e-9, (1000e-9, 1150e-9), 0.3e-12, thg=False
    ),
    "field": FieldGrid.from_limits(LENGTH, 1064e-9, (1000e-9, 1150e-9), 0.3e-12),
}

KERR = 2.5e-22
"""The Kerr response's chi3, m^2/V^2."""

ENERGY = {False: 1e-12, True: 2e-8}
"""The launch's energy, J: a linear beam, and one whose Kerr term changes the field by
a tenth to a third of its norm over the run (measured by the test's guard)."""

KERR_PHASE = 1.0
"""The Kerr runs' nonlinear phase over the run, rad, at most: the case's stated
Lipschitz assumption (``bounds.propagation_growth``)."""

MARGIN = 4.0
"""The safety factor of the class R bound, fixed before the runs."""


def lattice(space, length=LENGTH, profile: TransverseProfile = FIBRE):
    """Return the run's lattice: a constant profile's at :data:`SPACING`, a taper's
    following its local ray period (``translate.index_profile.profile_lattice``)."""
    return profile_lattice(
        profile, space, z_start=0.0, save_planes=np.array([length]), spacing=SPACING
    )


def simulation(
    space,
    grid,
    *,
    march="rk",
    kerr=False,
    backend="native",
    profile: TransverseProfile | None = FIBRE,
    save_planes=None,
    stats=None,
    **settings,
):
    """A ten-interval run of the 10 um beam through the fibre, on the lattice."""
    planes = [LENGTH] if save_planes is None else save_planes
    if march == "rk":
        # The lattice's own positions, as the low-storage march takes them.
        settings.setdefault(
            "schedule",
            FixedSchedule.from_edges(
                lattice(space, profile=FIBRE if profile is None else profile).edges()
            ),
        )
    else:
        settings.setdefault("integrator", LowStorageRungeKutta())
    pulse = SpatialPulse(
        GaussianPulse(wavelength=1064e-9, fwhm=100e-15, energy=ENERGY[kerr]), 10e-6
    )
    settings.setdefault("controller", PIController(rtol=1e-8, atol=0.0))
    chosen = SimulationSettings(
        save_planes=planes,
        backend=backend,
        index_planes=settings.pop("index_planes", SPACING),
        boundary_check=None,
        stats=stats,
        **settings,
    )
    return Simulation.from_free(
        grid,
        space,
        SpatialMedium(INDEX, profile=profile),
        [KerrResponse(KERR, thg=False)] if kerr else [],
        pulse,
        settings=chosen,
        noise=None,
        absorber=False,
        frame=unframed(grid),
    )


def class_r_bound(space, grid, *, march, kerr, intervals=INTERVALS, taper=False):
    """The relative normwise budget of two runs of one march on the lattice.

    Both runs' roundings, per interval, relative to the state (``march_bounds``):

    - the linear half, ``32 u``;
    - each evaluation (seven a ``RungeKutta()`` step, four a low-storage one): the
      remainder, which reaches the step scaled by ``dz |R| <= 1``
      (:data:`~solprop.translate.index_profile.REMAINDER_STEP_LIMIT`): radially a
      gather, an ``n_r``-term product and the column factor, ``2 (2 n_r + 16) u``; on
      the line the transverse pair at Higham's ``eta = 7`` per level and the factor,
      ``2 (4 eta d + 16) u``, ``d`` the transverse depth. A Kerr evaluation adds its
      temporal round trip and the tensor's 30 roundings, ``2 (2 eta ceil(log2 n_to)
      + 30) u``, and on the line its transverse pair;
    - at most two planes an interval, each the radial pair of ``n_r``-term products,
      ``2 (4 n_r + 16) u``, or the transverse pair, and the phase's ``sin``, ``cos``
      and ``exp`` (16 roundings);
    - on a taper, each plane's fields formed from its two numbers (the power, the
      root and the quotients, 16 more roundings), and the remainder's re-formed at
      each interval, which the remainder's count above already holds;
    - the Kerr runs carry an early departure by at most ``exp(Phi)``
      (:data:`KERR_PHASE`); :data:`MARGIN` over all, over `intervals`.
    """
    eta = 7
    evaluations = 7 if march == "rk" else 4
    if isinstance(space, RadialGrid):
        remainder = 2 * (2 * space.n_r + 16)
        plane = 2 * (4 * space.n_r + 16)
        transverse = 0
    else:
        depth = math.ceil(math.log2(space.x.size)) + math.ceil(math.log2(space.y.size))
        transverse = 4 * eta * depth
        remainder = 2 * (transverse + 16)
        plane = 2 * (transverse + 16)
    if taper:
        plane += 2 * 16
    source = 2 * (2 * eta * math.ceil(math.log2(grid.n_to)) + 30 + transverse)
    per_interval = 32 + evaluations * (remainder + (source if kerr else 0)) + 2 * plane
    growth = propagation_growth(KERR_PHASE / LENGTH, LENGTH) if kerr else 1.0
    return MARGIN * growth * intervals * per_interval * UNIT_ROUNDOFF


def without_profile(problem: PropagationProblem) -> PropagationProblem:
    """Return the problem with its profile acting nowhere: the guard's switch-off.

    The wavenumber zeroed on every bin leaves no active bin, so every plane is the
    identity and the remainder is zero, on both backends, with the lattice unchanged.
    """
    geometry = problem.transform.geometry
    assert geometry is not None and geometry.profile is not None
    profile = dataclasses.replace(
        geometry.profile, wavenumber=np.zeros_like(geometry.profile.wavenumber)
    )
    transform = dataclasses.replace(
        problem.transform, geometry=dataclasses.replace(geometry, profile=profile)
    )
    return dataclasses.replace(
        problem, route=dataclasses.replace(problem.route, transform=transform)
    )


TAPER = PowerLawProfile(0.0088, Linear(26e-6, 18e-6, LENGTH))
"""A linear radius taper of the fibre, 26 um to 18 um over the run, at its contrast:
the radius changes by a third over the run, so that every plane and interval reads
numbers of its own."""
