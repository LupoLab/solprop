# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The spatial routes: free space and planar grids, and their transverse design.

``_from_spatial`` builds a radial or Cartesian propagation of physical fields for
:meth:`~solprop.driver.simulation.Simulation.from_free`; ``_selected_planar`` and
``_planar_medium`` give :meth:`~solprop.driver.simulation.Simulation.from_planar` its
grid's built-in materials under a material selection and its modes' fill as a bulk
medium, and ``_selected_medium`` resolves a bulk medium's built-in gas likewise. The
transverse design: the transverse boundary a translation resolves
(``_transverse_specification``, SEP 40), a derived run's design rechecked on its new
launch (``_rechecked``, ``_launch_band``), and a refusal to start a run whose collar's
check never saw a launch (``_refuse_pending_check``). ``_refuse_plane_wave`` refuses the
crystal route's plane-wave grid on these routes by name, before anything reads it.
"""

import dataclasses
import warnings
from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal, cast

import numpy as np
from jaxtyping import Float

from solprop.boundaries import SpatialAbsorber
from solprop.driver.defaults import resolve_noise
from solprop.driver.inputs import (
    _bind_spatial_rates,
    _check_spatial_input,
    _redrawable,
    _spatial_draw,
)
from solprop.driver.mixtures import mixture_profiles
from solprop.driver.settings import (
    NoiseSetting,
    SimulationSettings,
    _spatial_default,
    _spatial_settings,
)
from solprop.exceptions import BoundaryWarning, DriverError, TranslationError
from solprop.grid import FreeGrid, PlaneWaveGrid, RadialGrid, TimeGrid
from solprop.linear import Frame
from solprop.modes.slab import PlanarGrid, SlabMode
from solprop.physdata import Gas, Mixture, as_gas, fused_silica, species
from solprop.physdata.selection import MaterialSelection
from solprop.physdata.species import default_species
from solprop.profiles import ZProfile
from solprop.pulses import SpatialPulse, SpatialPulseSum
from solprop.spatial import SpatialDispersion, SpatialMedium
from solprop.spatial_absorber import SpatialAbsorberDesign
from solprop.stats import default_spec
from solprop.translate.problem import PropagationProblem
from solprop.translate.responses import declares_harmonic_carrier
from solprop.translate.routes import transverse_of
from solprop.translate.transverse import (
    checked_design,
    launch_band,
    relaunched_notes,
)

if TYPE_CHECKING:
    from solprop.driver.simulation import Simulation

__all__ = ["rechecked_design"]


def _refuse_plane_wave(space: object, parameter: str) -> None:
    """Refuse the crystal route's plane-wave grid where another route was asked for.

    A :class:`~solprop.grid.PlaneWaveGrid` has no real-space axis, window or collar,
    which every non-crystal route reads (SEP 8 section 5.1).

    - ``space``: the transverse grid as given, checked before any attribute is read.
    - ``parameter``: the argument's name, which the refusal names.
    - Raises: :class:`~solprop.exceptions.DriverError` for a plane-wave grid.
    """
    if isinstance(space, PlaneWaveGrid):
        msg = (
            f"{parameter}: a PlaneWaveGrid is the crystal route's grid: build the run "
            "with Simulation.from_crystal"
        )
        raise DriverError(msg, parameter=parameter)


def _from_spatial(  # noqa: PLR0917 - called positionally
    cls: type["Simulation"],
    grid: TimeGrid,
    space: RadialGrid | FreeGrid,
    medium: SpatialMedium,
    responses: Sequence[object],
    initial: SpatialPulse | SpatialPulseSum | np.ndarray,
    *,
    settings: SimulationSettings,
    frame: Frame | None = None,
    noise: NoiseSetting = "default",
    seed: int | None = None,
    materials: MaterialSelection | None = None,
) -> "Simulation":
    """Build a radial or Cartesian propagation using physical fields.

    - ``space``: radial nodes, outer radius and spatial collar, or the Cartesian
      axes and their collar.
    - ``initial``: beam specification or internal spectrum, a Hankel spectrum in V m
      or a raw Cartesian DFT spectrum in V/m, with shape ``(n_columns, n_pol,
      n_omega)``.
    - ``settings``: step tolerances, positive save positions in m, statistics and
      backend. Absolute tolerance has the input spectrum's units.
    - ``frame``: moving frame. None uses the declared responses' THG choice.
    - ``seed``: random generator seed; None draws and records system entropy.
    """
    _refuse_plane_wave(space, "space")
    chosen_frame = frame
    if chosen_frame is None:
        chosen_frame = Frame.comoving(
            grid, thg=declares_harmonic_carrier(responses, grid)
        )
    if settings.stats is None:
        # The route's statistics, as the modal routes take theirs; a mixture's
        # populations add their own.
        base = default_spec("radial" if isinstance(space, RadialGrid) else "free")
        if isinstance(medium.material, Mixture):
            base = dataclasses.replace(
                base,
                names=(
                    *base.names,
                    "species_ionisation",
                    "species_electron_density",
                    "species_peak_ionisation_rate",
                    "species_density",
                    "species_ionisation_energy",
                ),
            )
        settings = dataclasses.replace(settings, stats=base)
    settings = _spatial_default(settings, grid)
    if isinstance(initial, np.ndarray):
        # Refused before the simulation copies it.
        _check_spatial_input(initial.shape, space.n_columns, grid.n_omega)
    simulation = cls(
        grid,
        (),
        responses,
        initial,
        settings=_spatial_settings(
            settings,
            "radial" if isinstance(space, RadialGrid) else "free",
            guided=medium.profile is not None and not medium.profile.vanishes,
        ),
        profiles=mixture_profiles(medium.material)
        if isinstance(medium.material, Mixture)
        else {"density": medium.density},
        spatial_grid=space,
        medium=medium,
        frame=chosen_frame,
        materials=materials,
    )
    _check_spatial_input(simulation._field0.shape, space.n_columns, grid.n_omega)
    noise_model, resolution = resolve_noise(
        "radial" if isinstance(space, RadialGrid) else "free",
        noise,
        seed,
    )
    simulation._noise_resolution = resolution
    if noise_model is not None:
        draw = _spatial_draw(noise_model, simulation, medium)
        simulation._noise = draw(seed)
        _redrawable(simulation, draw, seed)
    _bind_spatial_rates(simulation, initial)
    return simulation


def _rechecked(
    simulation: "Simulation",
    original: PropagationProblem,
    derived: PropagationProblem,
    planes: Float[np.ndarray, " n_z"],
) -> SpatialAbsorberDesign | None:
    """Return a derived run's transverse design, its check rerun on the new launch.

    SEP 40 section 5.2: a derived run keeps its parent's design, which its shared
    operator and transform were built with, but not its verdict, which belongs to a
    launch. Only a scalar multiple of the checked launch reuses it, because the check
    is linear and normalised by the launch's energy. A new launch whose own band lies
    above the design's warns as well, and the shares the design notes of its launch are
    the new one's, without a collar too.

    - ``planes``: the derived run's save planes, m.
    """
    design = transverse_of(original.route)
    if design is None:
        return None
    space = simulation.spatial_grid
    medium = simulation.medium
    assert isinstance(space, RadialGrid | FreeGrid | PlanarGrid)
    assert medium is not None
    return rechecked_design(
        design,
        space,
        SpatialDispersion(medium, simulation.grid, Frame.comoving(simulation.grid)),
        (original.initial.field0, derived.initial.field0),
        float(np.max(planes)) - float(derived.initial.z),
        stacklevel=4,
    )


_SAME_BAND = 1e-2
"""How far a launch's band may lie above its collar's and count as the same, relative.

The same beam from its constructor and from a field plane differs by up to 0.5 % on a
coarse Cartesian grid, and no collar's design turns on a hundredth of its band.
"""


def rechecked_design(
    design: SpatialAbsorberDesign,
    space: RadialGrid | FreeGrid | PlanarGrid,
    dispersion: SpatialDispersion,
    launches: tuple[np.ndarray, np.ndarray],
    length: float,
    *,
    stacklevel: int,
) -> SpatialAbsorberDesign:
    """Return a run's design with what it says of its launch formed for a new one.

    That is the shares in its notes and, with a collar, the check, unless the new launch
    is a multiple of the old one. The band is compared with the design's own, whatever
    launches came between.

    Parameters
    ----------
    design : solprop.spatial_absorber.SpatialAbsorberDesign
        The run's design.
    space : solprop.grid.RadialGrid, solprop.grid.FreeGrid or solprop.modes.PlanarGrid
        The run's transverse grid.
    dispersion : SpatialDispersion
        The run's dispersion, with its temporal grid.
    launches : tuple of numpy.ndarray
        The launch that the notes and the check of `design` belong to and the new one,
        canonical layout.
    length : float
        The run's length, m.
    stacklevel : int
        The caller's frame, for the warning.

    Returns
    -------
    solprop.spatial_absorber.SpatialAbsorberDesign
        The design with its notes and check for the new launch.
    """
    old, new = (np.asarray(launch) for launch in launches)
    if design.has_collar and design.specification.band_source == "launch":
        for asked, made in zip(
            launch_band(space, dispersion.grid, new), design.kappa_p, strict=True
        ):
            if asked > made * (1 + _SAME_BAND):
                warnings.warn(
                    "the new launch spreads beyond the band its run's collar was "
                    f"designed for ({asked:.3g} > {made:.3g} rad/m): what it carries "
                    "above that band is absorbed only partly; translate afresh",
                    BoundaryWarning,
                    stacklevel=stacklevel,
                )
                break
    if _is_multiple(old, new):
        return design
    design = relaunched_notes(design, space, dispersion, new, length)
    if not design.has_collar:
        return design
    try:
        return checked_design(
            dataclasses.replace(design, check={}), space, dispersion, new, length
        )
    except TranslationError as error:
        msg = (
            f"{error}. The grid is shared with the parent run, so translate a new "
            "simulation with that collar_fraction for this launch"
        )
        raise DriverError(msg) from error


def _is_multiple(old: np.ndarray, new: np.ndarray) -> bool:
    """Return whether a launch is a multiple of another, to 1e-12 of its norm.

    Column by column, so that no temporary is as large as a launch; the first column
    that differs settles it.
    """
    reference = float(np.vdot(old, old).real)
    if reference == 0.0:
        return False
    scale = np.vdot(old, new) / reference
    allowed, squared = 1e-24 * float(np.vdot(new, new).real), 0.0
    for before, after in zip(old, new, strict=True):
        difference = after - scale * before
        squared += float(np.vdot(difference, difference).real)
        if squared > allowed:
            return False
    return True


def _refuse_pending_check(problem: PropagationProblem) -> None:
    """Refuse to start a run whose collar's design check never saw a launch.

    A coupled child is translated before its launch exists; its check runs when
    :meth:`Simulation.with_input` gives it one (SEP 40 section 5.2).
    """
    design = transverse_of(problem.route)
    if design is not None and design.check.get("status") == "pending":
        msg = (
            "this run's collar has not been checked against a launch: give it one "
            "with with_input before running it (SEP 40 section 5.2)"
        )
        raise DriverError(msg)


def _selected_medium(
    medium: SpatialMedium, materials: MaterialSelection
) -> SpatialMedium:
    """Resolve a bulk medium's built-in gas under a material selection.

    A medium that names a built-in gas meant the built-in gas: it becomes that gas's
    one-population mixture with the selection's models, at the same pressure path and
    temperature, so that it is recorded; a supplied susceptibility is kept beside
    optmat's equation of state, as for a capillary fill. Any other medium is taken as
    it is.
    """
    if not isinstance(medium.material, Gas):
        return medium
    gas = medium.material
    selected = species(gas, selection=materials)
    if medium.susceptibility != default_species(gas).susceptibility:
        selected = dataclasses.replace(selected, susceptibility=medium.susceptibility)
    # A constructed medium holds its resolved temperature, a number.
    fill = Mixture.fill(
        {selected: 1.0},
        cast("float | ZProfile", medium.pressure),
        temperature=cast("float", medium.temperature),
    )
    return SpatialMedium(fill)


def _selected_planar(space: PlanarGrid, materials: MaterialSelection) -> PlanarGrid:
    """Resolve a planar grid's built-in materials under a material selection.

    The slab modes' fill of a built-in gas with its default susceptibility meant the
    built-in gas: it takes the selection's single-species susceptibility
    (:func:`solprop.physdata.species.species`), and keeps its pressure, temperature
    and optmat density path, so no mixture -- which the hybrid transform does not
    admit -- is needed (SEP 3, Q5). A slab declared without a cladding takes optmat's
    recommended silica. A supplied susceptibility and a declared cladding are the
    caller's.

    - Returns: the grid given when nothing resolves; otherwise the same grid rebuilt on
      the resolved slab modes.
    """
    _refuse_plane_wave(space, "space")
    modes = cast("tuple[SlabMode, ...]", tuple(space.modes))
    first = modes[0]
    changes: dict[str, object] = {}
    if first.mixture is None and first.gas is not None:
        gas = as_gas(first.gas)
        if first.susceptibility == default_species(gas).susceptibility:
            # The modes share one fill (`PlanarGrid` refuses any other), so one
            # resolved susceptibility serves them all and the medium is checked
            # against them by identity.
            resolved = species(gas, selection=materials).susceptibility
            if resolved != first.susceptibility:
                changes["susceptibility"] = resolved
    cladding = fused_silica()
    rebuilt = tuple(
        dataclasses.replace(
            mode,
            **changes,
            **({"cladding": cladding} if mode.cladding is None else {}),
        )
        if changes or mode.cladding is None
        else mode
        for mode in modes
    )
    if all(one is two for one, two in zip(rebuilt, modes, strict=True)):
        return space
    with warnings.catch_warnings():
        # The caller's own grid already said so if its n_x is below the bound.
        warnings.filterwarnings(
            "ignore", message=r"PlanarGrid n_x = ", category=UserWarning
        )
        return dataclasses.replace(space, modes=rebuilt)


def _planar_medium(space: PlanarGrid) -> SpatialMedium:
    """Return the fill of a planar grid's modes as a constant bulk medium."""
    mode = cast("SlabMode", space.modes[0])
    if mode.mixture is not None:
        msg = (
            "a planar run takes a single-gas fill: a mixture on the hybrid planar "
            "transform is not admitted yet; fill the slab with gas= and pressure="
        )
        raise DriverError(msg)
    if not mode.density.is_constant:
        msg = (
            "the hybrid planar transform requires constant media: a gas path along z "
            "(a varying pressure or temperature) is refused, as for Cartesian free "
            "space, whose seam evaluates a constant operator exactly and has no "
            "varying-medium expansion"
        )
        raise DriverError(msg)
    if mode.gas is None:
        return SpatialMedium()
    return SpatialMedium(
        mode.gas,
        cast("float | ZProfile", mode.pressure),
        temperature=cast("float", mode.temperature),
        susceptibility=mode.susceptibility,
    )


def _transverse_specification(
    setting: SpatialAbsorber | Literal[False] | None,
    spatial_grid: object,
) -> SpatialAbsorber | None:
    """Return the transverse boundary a run's translation resolves (SEP 40).

    - ``spatial_grid``: the run's transverse grid, ``None`` for a modal run.
    - Returns: the specification; ``None`` for no ramp and no collar.
    """
    if spatial_grid is None:
        if isinstance(setting, SpatialAbsorber):
            msg = (
                "spatial_absorber sets a free-space run's transverse boundary; a "
                "modal route has no transverse window"
            )
            raise DriverError(msg)
        return None
    if setting is False:
        return None
    return SpatialAbsorber(real_space=False) if setting is None else setting


def _transverse_boundary_text(problem: PropagationProblem) -> str:
    """Describe a free-space or crystal run's transverse boundary.

    - Returns: the requested collar with its rate and design check, and the safety
      ramp; or the wall or wrap, with the ramp or without one.
    """
    design = transverse_of(problem.route)
    if design is None:
        return "wall or wrap, no safety ramp"
    if design.has_collar:
        return (
            f"requested collar, alpha0 {design.alpha0:.3g} 1/m, design check "
            f"{design.check.get('status', 'not run')}; safety ramp"
        )
    return "wall or wrap with the safety ramp"
