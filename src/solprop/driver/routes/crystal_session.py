# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The session methods of a crystal simulation: port and replaced launch (SEP 62 5.6).

:func:`crystal_port` is the entrance another stage couples into, and
:func:`crystal_with_input` the simulation of another launch into the same crystal. The
crystal's tables, its operator and its transform do not depend on the launch and are
shared by identity. All that does is formed again and belongs to the new launch: its
state and account, the budget in force, the hand-over flag, the split collar's step
bounds, the transverse collar's check, the coupling record and the resume key. So the
result is the run that :meth:`Simulation.from_crystal
<solprop.driver.simulation.Simulation.from_crystal>` builds with that launch and the
same stated frame, but for a transverse collar that was made for the parent's launch.

These are what :meth:`~solprop.driver.simulation.Simulation.input_port`,
:meth:`~solprop.driver.simulation.Simulation.with_input` and
:meth:`~solprop.driver.simulation.Simulation.runner` call on this route.
"""

import dataclasses
import functools
from collections.abc import Mapping
from typing import TYPE_CHECKING, cast

import numpy as np

from solprop.coupling.plane import (
    PlaneBasis,
    PlaneGeometry,
    PlaneMetric,
    PlaneReference,
)
from solprop.coupling.port import CrystalEntrance, InputPort
from solprop.crystal.launch import CrystalLaunch
from solprop.driver.crystal_record import _remember_crystal_record
from solprop.driver.inputs import _check_input_identity
from solprop.driver.routes.crystal import (
    CrystalSpec,
    check_crystal,
    coupling_record,
    record,
    relaunched_spec,
)
from solprop.driver.routes.spatial import _rechecked_design
from solprop.exceptions import DriverError
from solprop.grid import LineGrid, PlaneWaveGrid
from solprop.spatial import SpatialFlux
from solprop.translate.crystal_assembly import (
    problem_branches,
    reference_dispersion,
    relaunch_crystal,
)
from solprop.translate.crystal_face import complex_outside_index
from solprop.translate.problem import PropagationProblem
from solprop.translate.routes import CrystalRoute

if TYPE_CHECKING:
    from solprop.driver.simulation import Simulation

__all__ = ["crystal_port", "crystal_with_input", "launch_input"]


def _spec(simulation: "Simulation") -> CrystalSpec:
    """Return a crystal simulation's specification."""
    spec = simulation.crystal
    assert spec is not None  # called for a crystal simulation alone
    return spec


def crystal_port(simulation: "Simulation", z: float | None = None) -> InputPort:
    """Return what a crystal simulation can receive at its entrance (SEP 62 5.6).

    Parameters
    ----------
    simulation : Simulation
        A crystal simulation on a line or a Cartesian grid.
    z : float or None, optional
        Refused unless None: light enters a crystal at its face.

    Returns
    -------
    InputPort
        A ``cartesian`` port that admits the ``crystal`` model alone. Its metric and
        reference index are those of the medium outside the entrance face, m and V/m as
        a field plane's; its `crystal` holds the face and the energy unit.

    Raises
    ------
    DriverError
        For an interior position, or a plane-wave run, which has no transverse shape to
        receive.
    TranslationError
        If the medium outside the face is not homogeneous
        (:func:`~solprop.translate.crystal_face.complex_outside_index`).

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.crystal import (
    ...     CrystalFrame, CrystalLaunch, CrystalMedium, CrystalOrientation,
    ...     CrystalThresholds, Face)
    >>> from solprop.driver import Simulation, SimulationSettings
    >>> from solprop.driver.routes.crystal_session import crystal_port
    >>> from solprop.grid import FieldGrid, LineGrid
    >>> from solprop.physdata import SellmeierGlass
    >>> from solprop.pulses import GaussianPulse, SpatialPulse
    >>> from solprop.spatial import SpatialMedium
    >>> from solprop.stepper import PIController
    >>> def constant(n):
    ...     return SellmeierGlass(
    ...         name="test", source="constant", wavelength_range=(2e-7, 5e-6),
    ...         citation="a dispersionless index", poles=((n**2 - 1.0, 0.0),))
    >>> simulation = Simulation.from_crystal(  # illustrative values throughout
    ...     FieldGrid.from_limits(1e-5, 1e-6, (6e-7, 2e-6), 1e-13), LineGrid(2e-4, 32),
    ...     CrystalMedium.uniaxial(
    ...         ordinary=constant(1.6), extraordinary=constant(1.5),
    ...         chi2=np.zeros((3, 6)), form="d", source="none", symmetry_tolerance=0.0),
    ...     CrystalOrientation.from_wave_normal(0.5, 0.0),
    ...     CrystalLaunch.ordinary(SpatialPulse(
    ...         GaussianPulse(wavelength=1e-6, fwhm=2e-14, energy=1e-3), 5e-5)),
    ...     entrance=Face(SpatialMedium(), "fresnel"),
    ...     thresholds=CrystalThresholds(
    ...         cutoff_fraction=0.05, separation_margin=1e-3, angular_margin=0.05,
    ...         birefringence_tolerance=1e-4, n_band_samples=16, anchor_tolerance=1e-3,
    ...         sign_bound=0.5, product_margin=0.5),
    ...     settings=SimulationSettings(
    ...         controller=PIController(rtol=1e-6, atol=0.0), backend="numpy_ref"),
    ...     mask_warning=None, launch_budget=1e-3)
    >>> port = crystal_port(simulation)
    >>> port.models, port.crystal.energy_unit, port.shape[:2]
    (('crystal',), 'J/m', (32, 2))
    """
    spec, grid = _spec(simulation), simulation.grid
    space, face = spec.space, spec.entrance
    if z is not None:
        msg = (
            f"the input port of a crystal run takes no position, got z = {z!r} m: "
            "light enters a crystal at its entrance face. Continue a run from inside "
            "with resume=True, or split the crystal in two runs"
        )
        raise DriverError(msg)
    if isinstance(space, PlaneWaveGrid):
        msg = (
            "a plane-wave crystal run has no input port, because a field plane has a "
            "transverse shape: run the crystal on a LineGrid or a FreeGrid, or give "
            "with_input() a CrystalLaunch"
        )
        raise DriverError(msg)
    index = None
    metric = PlaneMetric("unknown", reason="the run has no entrance face")
    if face is not None:
        index = np.real(complex_outside_index(face.outside, grid))
        metric = PlaneMetric.from_flux(SpatialFlux.resolve(grid, space, face.outside))
    return InputPort(
        "cartesian",
        grid,
        PlaneBasis.of_space(space),
        (space.n_columns, 2, grid.n_omega),
        PlaneGeometry(0.0),
        PlaneReference(),
        metric,
        index,
        models=("crystal",),
        crystal=CrystalEntrance(face, "J/m" if isinstance(space, LineGrid) else "J"),
    )


def launch_input(
    simulation: "Simulation",
    initial: object,
    *,
    noise: object,
    initial_z: float | None,
    identity: str | None,
) -> CrystalLaunch:
    """Return the launch given to a crystal simulation, refusing any other input.

    Parameters
    ----------
    simulation : Simulation
        The simulation that is to take it.
    initial : object
        The input given to :meth:`~solprop.driver.simulation.Simulation.with_input`.
    noise : object
        Its `noise`: ``"keep"`` or None, which mean the same here.
    initial_z : float or None
        Its `initial_z`, None.
    identity : str or None
        Its `input_identity`, None.

    Returns
    -------
    CrystalLaunch
        `initial`.

    Raises
    ------
    DriverError
        If the simulation is not a crystal's, the input is not a
        :class:`~solprop.crystal.launch.CrystalLaunch`, or any of the others is given.

    Examples
    --------
    >>> from solprop.crystal import CrystalLaunch
    >>> from solprop.driver import Simulation
    >>> from solprop.driver.routes.crystal_session import launch_input
    >>> from solprop.pulses import GaussianPulse
    >>> fibre = Simulation.from_gnlse(
    ...     0.11, 0.01, [0.0, 0.0, -1.183e-26], wavelength=835e-9,
    ...     wavelength_limits=(500e-9, 2e-6), trange=1e-12,
    ...     width=100e-15, peak_power=9.8, shape="sech")
    >>> launch = CrystalLaunch.ordinary(
    ...     GaussianPulse(wavelength=835e-9, fwhm=30e-15, energy=1.0))
    >>> launch_input(fibre, launch, noise="keep", initial_z=None, identity=None)
    ... # doctest: +ELLIPSIS
    Traceback (most recent call last):
        ...
    solprop.exceptions.DriverError: a CrystalLaunch is launched into a crystal: ...
    """
    if simulation.crystal is None:
        check_crystal(None, initial, None)
    if not isinstance(initial, CrystalLaunch):
        msg = (
            "a crystal run takes its input as a CrystalLaunch, got a "
            f"{type(initial).__name__}: CrystalLaunch.ordinary(beam) and its other "
            "constructors launch a beam, CrystalLaunch.sampled(...) an array, and "
            'couple(plane, port, model="crystal") a field plane'
        )
        raise DriverError(msg, parameter="initial")
    if noise is not None and not (isinstance(noise, str) and noise == "keep"):
        msg = (
            "noise= is not taken on the crystal route, which draws none: add the noise "
            "to the light, as a member CrystalLaunch.sampled(...) of the launch"
        )
        raise DriverError(msg, parameter="noise")
    if initial_z is not None:
        msg = (
            f"initial_z= is not taken on the crystal route, got {initial_z!r} m: every "
            "crystal run starts at its entrance, z = 0"
        )
        raise DriverError(msg, parameter="initial_z")
    _check_input_identity(identity, initial)
    return initial


def _refuse_another_port(simulation: "Simulation", launch: CrystalLaunch) -> None:
    """Refuse a launch with a field plane coupled to another run's port."""
    bound = {one.plane.port for one in launch.members if one.plane and one.plane.port}
    if bound and bound != {crystal_port(simulation).identity}:
        msg = (
            "this launch was computed for another input port: its field plane was "
            "coupled to a run on other grids or with another entrance face. Couple the "
            'plane to this run, couple(plane, simulation.input_port(), model="crystal")'
        )
        raise DriverError(msg, parameter="initial")


def crystal_with_input(
    simulation: "Simulation",
    launch: CrystalLaunch,
    *,
    configuration: Mapping[str, object] | None,
) -> "Simulation":
    """Return the simulation of another launch into the same crystal (SEP 62 5.6).

    The parent is translated and does not change: its specification, launch and record
    stay its own. Called in the material context the derived run is to keep, which the
    simulation built here adopts.

    While it works it holds the axial wavenumbers of the branch tables, read back from
    the operator: 16 B per sample (transverse column and frequency), beside the parent's
    problem. The run's memory check does not count them, as it leaves out every
    transient.

    Parameters
    ----------
    simulation : Simulation
        The crystal simulation.
    launch : CrystalLaunch
        The launch, of any members, realised on the parent's branch tables under its
        entrance face, frame and stated launch budget.
    configuration : collections.abc.Mapping or None
        Caller keys for the derived run's record.

    Returns
    -------
    Simulation
        The derived simulation, translated.

    Raises
    ------
    DriverError
        If a field plane is bound to another port, a `configuration` key is one the run
        records itself, or the parent's transverse collar does not hold the launch.
    TranslationError, CrystalError, PulseError
        As :meth:`Simulation.from_crystal
        <solprop.driver.simulation.Simulation.from_crystal>` refuses the launch.

    Warns
    -----
    BoundaryWarning
        If the launch spreads beyond the band that the parent's transverse collar was
        made for.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.crystal import (
    ...     CrystalFrame, CrystalLaunch, CrystalMedium, CrystalOrientation,
    ...     CrystalThresholds)
    >>> from solprop.driver import Simulation, SimulationSettings
    >>> from solprop.driver.routes.crystal_session import crystal_with_input
    >>> from solprop.grid import FieldGrid, PlaneWaveGrid
    >>> from solprop.physdata import SellmeierGlass
    >>> from solprop.pulses import GaussianPulse
    >>> from solprop.stepper import PIController
    >>> def constant(n):
    ...     return SellmeierGlass(
    ...         name="test", source="constant", wavelength_range=(2e-7, 5e-6),
    ...         citation="a dispersionless index", poles=((n**2 - 1.0, 0.0),))
    >>> medium = CrystalMedium.uniaxial(
    ...     ordinary=constant(1.6), extraordinary=constant(1.5),
    ...     chi2=np.zeros((3, 6)), form="d", source="no tensor",
    ...     symmetry_tolerance=0.0)
    >>> def launched(energy):  # J/m^2
    ...     return CrystalLaunch.ordinary(
    ...         GaussianPulse(wavelength=1e-6, fwhm=2e-14, energy=energy))
    >>> simulation = Simulation.from_crystal(
    ...     FieldGrid.from_limits(1e-5, 1e-6, (6e-7, 2e-6), 1e-13), PlaneWaveGrid(),
    ...     medium, CrystalOrientation.from_wave_normal(0.5, 0.0), launched(1.0),
    ...     thresholds=CrystalThresholds(  # illustrative values
    ...         cutoff_fraction=0.05, separation_margin=1e-3, angular_margin=0.05,
    ...         birefringence_tolerance=1e-4, n_band_samples=16, anchor_tolerance=1e-3,
    ...         sign_bound=0.5, product_margin=0.5),
    ...     settings=SimulationSettings(
    ...         controller=PIController(rtol=1e-6, atol=0.0), backend="numpy_ref"),
    ...     mask_warning=None)
    >>> weaker = crystal_with_input(simulation, launched(0.25), configuration=None)
    >>> weaker.translate().linear is simulation.translate().linear
    True
    >>> fields = [one.translate().initial.field0 for one in (weaker, simulation)]
    >>> bool(np.allclose(fields[0], 0.5 * fields[1]))
    True
    """
    original = simulation.translate()
    _refuse_another_port(simulation, launch)
    spec = relaunched_spec(
        _spec(simulation), launch, simulation.grid, problem_branches(original)
    )
    derived = type(simulation)(
        simulation._base_grid,
        (),
        (),
        launch,
        settings=simulation.settings,
        configuration=simulation._derived_configuration(launch, configuration),
        crystal=spec,
    )
    settings = derived.settings
    problem, request = relaunch_crystal(
        original,
        simulation.run_request(),
        spec.launch_state.state,
        handed_over=spec.launch_state.handed_over,
        dz_max=cast("float", settings.dz_max),
        dz_init=cast("float", settings.dz_init),
    )
    problem = _collar_checked(spec, simulation, original, problem)
    # The problem is another object, whose record is the new launch's.
    _remember_crystal_record(
        problem,
        functools.partial(record, spec),
        functools.partial(coupling_record, spec),
    )
    derived._problem, derived._request = problem, request
    return derived


def _collar_checked(
    spec: CrystalSpec,
    simulation: "Simulation",
    original: PropagationProblem,
    problem: PropagationProblem,
) -> PropagationProblem:
    """Return the problem with its transverse collar's check run on its own launch.

    The collar is the parent's, since the operator and the transform hold it
    (SEP 40 section 5.2).
    """
    route = cast("CrystalRoute", problem.route)
    if route.transverse is None or not route.transverse.has_collar:
        return problem
    # A plane wave has no transverse design.
    assert not isinstance(spec.space, PlaneWaveGrid)
    design = _rechecked_design(
        route.transverse,
        spec.space,
        reference_dispersion(spec.medium, simulation.grid, spec.frame),
        (original.initial.field0, problem.initial.field0),
        float(np.max(np.asarray(simulation.settings.save_planes))),
    )
    return dataclasses.replace(
        problem, route=dataclasses.replace(route, transverse=design)
    )
