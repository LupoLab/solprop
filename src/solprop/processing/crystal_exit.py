# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

r"""Read a crystal run's plane outside the crystal, through its exit face (SEP 62).

:func:`crystal_exit` takes one saved plane of a crystal run on a line or Cartesian grid
through a declared :class:`~solprop.crystal.face.Face` and returns the field in the
medium outside as a :class:`~solprop.coupling.plane.FieldPlane`, which
:func:`~solprop.coupling.transport` carries on, with the exit's account, an
:class:`ExitReport`. :func:`~solprop.processing.planes.field_plane` with ``exit=``
returns the plane alone.

It is a pure read. The branch tables are the ones the run recorded; the state crosses
the face per plane wave (:func:`~solprop.translate.crystal_face.apply_exit`), becomes
the stored transverse field (:func:`~solprop.translate.crystal_face.sp_to_transverse`)
and is converted to the optics convention, as a free-space run's planes are. The
transverse phase origin stays the grid's first node.

**Reference and geometry** (SEP 62 section 4.6). The reference is the run's own record's
(:func:`~solprop.coupling.plane.reference_at`): the origin's, and the delay ``beta1 (z -
z0)`` that the run's moving frame removed, with no phase, on field and envelope grids
alike. A crystal file written without a frame record reads as uncalibrated. The plane
lies at ``(0, 0, z - z0)`` on the laboratory axis, ``z0`` the run's first position; a
walk-off is in the field. A run launched from field planes has an axis of its own (SEP
62 section 4.8), which its exit continues: the plane lies ``z - z0`` along that axis's
normal from its origin, and has its axes and no held shift.

**Energy.** The account and the plane's own energy are the same quantity, the axial flux
of the waves outside (SEP 62 section 4.2): J on a Cartesian grid, J/m on a line.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, cast

import numpy as np
from jaxtyping import Complex, Float

from solprop import fourier
from solprop._display import Displayed, engineering, line
from solprop.coupling import (
    FieldPlane,
    PlaneBasis,
    PlaneGeometry,
    PlaneMetric,
    PlaneProvenance,
    reference_at,
)
from solprop.coupling.plane import medium_text
from solprop.crystal.face import Face, FaceModel
from solprop.exceptions import ProcessingError
from solprop.grid import FreeGrid, PlaneWaveGrid, TimeGrid
from solprop.output.metadata import RunMetadata
from solprop.output.store import Output
from solprop.processing._saved import (
    checked_field_map,
    crystal_record,
    crystal_space,
    plane_reference,
    run_lineage,
    selected_plane,
    stored_spectrum,
)
from solprop.processing.axes import grid_of
from solprop.processing.planes import PLANE_TOLERANCE
from solprop.spatial import SpatialFlux
from solprop.translate.crystal import BranchTables
from solprop.translate.crystal_face import (
    ExitFluxes,
    apply_exit,
    column_tiles,
    sp_to_transverse,
)

__all__ = ["ExitReport", "crystal_exit"]

_UNITS: Mapping[object, Literal["J", "J/m"]] = {"area": "J", "per_unit_width": "J/m"}
"""The unit of an energy by the record's transverse measure."""


@dataclass(frozen=True, eq=False)
class ExitReport(Displayed):
    """The account of a crystal run's exit (SEP 62 section 5.4).

    ``inside = transmitted + reflected + totally_reflected`` in every bin. Energies are
    in J on a Cartesian grid and in J/m on a line.

    Attributes
    ----------
    model : str
        The face's model, "reflectionless" or "fresnel".
    inside : numpy.ndarray
        The crystal's energy at the face per bin, shape (n_omega,).
    transmitted : numpy.ndarray
        The energy that leaves per bin, the plane's own, shape (n_omega,).
    reflected : numpy.ndarray
        The energy a Fresnel face reflects of the waves that propagate outside, per
        bin, shape (n_omega,); zero to rounding, of either sign, for a reflectionless
        one.
    totally_reflected : numpy.ndarray
        The energy per bin of the waves beyond the critical angle, shape (n_omega,).
    component_energy : float
        The transmitted energy as the stored field components alone carry it
        (:meth:`~solprop.coupling.plane.FieldPlane.component_energy`), the axial field
        left out: low by ``sin^2(theta)`` for p-polarised light.
    grazing_share : float
        The share of the transmitted energy within 5.7 degrees of grazing outside.
    round_trip : tuple of float
        The delay of light reflected at both faces, on the slow and the fast branch, s:
        two group delays along the axis over the length run, at the strongest bin. NaN
        where it is undefined: no three neighbouring bins of the axial wave are on the
        crystal's mask.
    duration : float
        Twice the root-mean-square width of the transmitted power in time, summed over
        the plane, s; 0 if nothing leaves. The run follows a single pass, and a pulse
        much shorter than `round_trip` does not overlap its own echo.
    energy_unit : {'J', 'J/m'}
        The unit of every energy here: J on a Cartesian grid, J/m on a line.
    """

    model: FaceModel
    inside: Float[np.ndarray, " n_omega"]
    transmitted: Float[np.ndarray, " n_omega"]
    reflected: Float[np.ndarray, " n_omega"]
    totally_reflected: Float[np.ndarray, " n_omega"]
    component_energy: float
    grazing_share: float
    round_trip: tuple[float, float]
    duration: float
    energy_unit: Literal["J", "J/m"]

    def _sums(self) -> list[tuple[str, str]]:
        """Return each energy's name and its sum over the bins, with its unit."""
        return [
            (name.replace("_", " "), _text(getattr(self, name), self.energy_unit))
            for name in ("inside", "transmitted", "reflected", "totally_reflected")
        ]

    def __repr__(self) -> str:
        """Return a one-line description, never an array.

        Returns
        -------
        str
            For example ``ExitReport(fresnel, 1 uJ inside, 938.3 nJ transmitted, ...)``.
        """
        sums = [("", f"{value} {name}") for name, value in self._sums()]
        return line("ExitReport", [("", self.model), *sums])

    def _describe(self) -> tuple[str, list[tuple[str, object]]]:
        """Return the title and rows of the printed block.

        - Returns: the title and ``(key, value)`` rows.
        """
        slow, fast = self.round_trip
        rows: list[tuple[str, object]] = [
            ("model", self.model),
            *self._sums(),
            ("component energy", engineering(self.component_energy, self.energy_unit)),
            ("grazing share", f"{self.grazing_share:.3e} of the transmitted energy"),
            (
                "round trip",
                "undefined (too few axial bins on the mask)"
                if math.isnan(slow)
                else f"{engineering(slow, 's')} slow, {engineering(fast, 's')} fast",
            ),
            ("pulse duration", f"{engineering(self.duration, 's')} (twice the rms)"),
        ]
        return "ExitReport: light leaving a crystal through its exit face", rows


def crystal_exit(
    output: Output,
    face: Face,
    plane: int | None = None,
    *,
    z: float | None = None,
) -> tuple[FieldPlane, ExitReport]:
    """Read a crystal run's saved plane through its exit face, with the account.

    Any saved plane may be read, as if the crystal ended there. Each call forms the
    face's maps again, on every column: a sweep over z costs that per plane.

    Parameters
    ----------
    output : solprop.output.store.Output
        An opened handler of a crystal run on a line or Cartesian grid.
    face : solprop.crystal.Face
        The exit face: the medium outside it, and its model.
    plane : int or None, optional
        Index of the saved plane, negative from the end; default the last. In the file
        of a run that stopped before its first saved plane inside the crystal, the last
        is the launch plane, at the entrance.
    z : float or None, optional
        Position of the plane instead, m; it must be a stored plane's to
        :data:`~solprop.processing.planes.PLANE_TOLERANCE`. Refused beside a `plane`.

    Returns
    -------
    plane : solprop.coupling.FieldPlane
        The transverse field ``(E_x, E_y)`` in the outside medium, V/m, of kind
        ``cartesian`` (a line is one with a single y row). Its history names the face
        and sums the account.
    report : ExitReport
        The energies per bin, the grazing share, and the round trip beside the pulse's
        duration.

    Raises
    ------
    solprop.exceptions.OutputError
        If the handler holds no crystal run, or the plane kept no field.
    ProcessingError
        If `face` is not a :class:`~solprop.crystal.face.Face`; if the run is a plane
        wave, which has no transverse grid to lay a plane on; if the selection names no
        stored plane; or if the record has no plane reference, or names a parent plane
        and not the run's axis.
    solprop.exceptions.TranslationError
        As :func:`~solprop.translate.crystal_face.apply_exit`: an unsuitable outside
        medium, or a reflectionless exit too close to grazing.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.crystal import (
    ...     CrystalLaunch, CrystalMedium, CrystalOrientation, CrystalThresholds, Face)
    >>> from solprop.driver import Simulation, SimulationSettings
    >>> from solprop.grid import FieldGrid, LineGrid
    >>> from solprop.physdata import SellmeierGlass
    >>> from solprop.processing.crystal_exit import crystal_exit
    >>> from solprop.pulses import GaussianPulse, SpatialPulse
    >>> from solprop.spatial import SpatialMedium
    >>> from solprop.stepper import PIController
    >>> ordinary, extraordinary = (
    ...     SellmeierGlass(name="constant", source="example", citation="none",
    ...         wavelength_range=(2e-7, 5e-6), poles=((n**2 - 1.0, 0.0),))
    ...     for n in (1.6, 1.5))
    >>> simulation = Simulation.from_crystal(
    ...     FieldGrid.from_limits(1e-5, 1e-6, (5e-7, 2e-6), 1e-13),
    ...     LineGrid(2e-4, 32),
    ...     CrystalMedium.uniaxial(ordinary=ordinary, extraordinary=extraordinary,
    ...         chi2=np.zeros((3, 6)), form="d", source="none", symmetry_tolerance=0.0),
    ...     CrystalOrientation.from_wave_normal(0.5, 0.0),
    ...     CrystalLaunch.ordinary(SpatialPulse(
    ...         GaussianPulse(wavelength=1e-6, fwhm=2e-14, energy=1e-3), 5e-5)),
    ...     thresholds=CrystalThresholds(
    ...         cutoff_fraction=0.05, separation_margin=1e-3, angular_margin=0.05,
    ...         birefringence_tolerance=1e-4, n_band_samples=16, anchor_tolerance=1e-3,
    ...         sign_bound=0.5, product_margin=0.5),
    ...     settings=SimulationSettings(
    ...         controller=PIController(rtol=1e-6, atol=0.0), save_planes=[1e-5],
    ...         backend="numpy_ref"),
    ...     mask_warning=None, launch_budget=1e-3)
    >>> output = simulation.run(progress="none")
    >>> plane, report = crystal_exit(output, Face(SpatialMedium(), "fresnel"))
    >>> plane.kind, plane.units, plane.geometry.origin
    ('cartesian', 'V/m', (0.0, 0.0, 1e-05))
    >>> share = report.transmitted.sum() / report.inside.sum()
    >>> round(float(share), 4), round(4 * 1.6 / 2.6**2, 4)  # 4 n / (1 + n)^2
    (0.9467, 0.9467)
    """
    _refuse_no_face(face, "face")
    record = crystal_record(output, "crystal_exit")
    metadata = output.metadata
    assert metadata is not None  # crystal_record refuses a handler without one
    space = crystal_space(record)
    if isinstance(space, PlaneWaveGrid):
        msg = (
            "crystal_exit returns a field plane, which needs a transverse grid, and "
            "this crystal run is a plane wave: run it on a LineGrid or a FreeGrid"
        )
        raise ProcessingError(msg)
    reference_record = plane_reference(metadata)
    grid = grid_of(output)
    index, position = selected_plane(output, plane, z, tolerance=PLANE_TOLERANCE)
    length = position - metadata.initial_z
    state = stored_spectrum(output, index, None, convention="fft")
    tables = BranchTables(
        field_map=checked_field_map(output, "crystal_exit"),
        admitted=np.asarray(record["admitted"], dtype=bool),
        k_z=np.asarray(record["k_z"], dtype=np.float64),
        anchor_bin=int(cast("int", record["anchor_bin"])),
    )
    amplitudes, fluxes = apply_exit(face, tables, state, grid, space)
    field = sp_to_transverse(amplitudes, fluxes.index, grid, space)
    geometry = _geometry(metadata, position, length)
    flux = SpatialFlux.resolve(grid, space, face.outside, z=position)
    basis = PlaneBasis.of_space(space)
    unit = _UNITS[record["transverse_measure"]]
    result = FieldPlane(
        basis.kind,
        fourier.spectrum_to_optics(field, kind=grid.kind),
        grid,
        "V/m",
        basis,
        reference_at(reference_record, position),
        geometry,
        PlaneMetric.from_flux(flux),
        "zero",
        face.outside,
        provenance=PlaneProvenance(
            metadata.configuration_hash(),
            index,
            position,
            run_lineage(metadata),
            (_history(face, fluxes, unit),),
        ),
    )
    report = ExitReport(
        model=face.model,
        inside=fluxes.inside,
        transmitted=fluxes.transmitted,
        reflected=fluxes.reflected,
        totally_reflected=fluxes.totally_reflected,
        component_energy=result.component_energy(),
        grazing_share=fluxes.grazing_share,
        round_trip=_round_trip(tables, fluxes.inside, length, grid),
        duration=_duration(amplitudes, grid, space),
        energy_unit=unit,
    )
    return result, report


def _geometry(metadata: RunMetadata, position: float, length: float) -> PlaneGeometry:
    """Return where a plane lies: on the run's axis, or at `position` without one."""
    launch = cast(
        "Mapping[str, object]", metadata.configuration.get("realised_launch", {})
    )
    if "axis" not in launch:
        if plane_reference(metadata).get("parent") is not None:
            msg = (
                "this record says that the crystal run was launched from a field "
                "plane, and not on which axis "
                "(configuration['realised_launch']['axis']), so the place of its "
                "exit is unknown. Write the run with the record that "
                "Simulation.metadata() returns"
            )
            raise ProcessingError(msg)
        return PlaneGeometry(position, origin=(0.0, 0.0, length))
    axis = cast("Mapping[str, object]", launch["axis"])
    start, normal, x_axis = (
        np.asarray(axis[name], dtype=np.float64)
        for name in ("origin", "normal", "x_axis")
    )
    x, y, z = (float(value) for value in start + length * normal)
    return PlaneGeometry(
        cast("float", axis["z"]) + length,
        origin=(x, y, z),
        normal=cast("tuple[float, float, float]", tuple(normal.tolist())),
        x_axis=cast("tuple[float, float, float]", tuple(x_axis.tolist())),
    )


def _history(face: Face, fluxes: ExitFluxes, unit: str) -> str:
    """Return the plane's history line: the account's sums in `unit`, and the face."""
    return (
        f"exit: transmitted {np.sum(fluxes.transmitted):.6e} {unit}, reflected "
        f"{np.sum(fluxes.reflected):.6e} {unit}, totally reflected "
        f"{np.sum(fluxes.totally_reflected):.6e} {unit}; {face.model} face into "
        f"{medium_text(face.outside)}"
    )


def _text(energies: Float[np.ndarray, " n_omega"], unit: str) -> str:
    """Return the sum of energies per bin as a person would write it."""
    return engineering(float(np.sum(energies)), unit)


def _refuse_no_face(face: object, name: str) -> None:
    """Refuse an exit that is not a :class:`~solprop.crystal.face.Face`, by name."""
    if not isinstance(face, Face):
        msg = (
            f"{name} must be a Face (the outside medium and the face's model), got "
            f"{type(face).__name__}: {face!r}"
        )
        raise ProcessingError(msg)


def _round_trip(
    tables: BranchTables,
    inside: Float[np.ndarray, " n_omega"],
    length: float,
    grid: TimeGrid,
) -> tuple[float, float]:
    """Return ``2 length dk_z/domega`` of the slow and the fast branch at ``q = 0``, s.

    A central difference at the strongest bin whose two neighbours are on the mask; NaN
    if there is none. It informs only, so it refuses nothing.
    """
    order = np.argsort(np.asarray(grid.omega))  # an envelope grid is in FFT order
    omega = np.asarray(grid.omega, dtype=np.float64)[order]
    admitted = tables.admitted[0, order]
    centred = np.flatnonzero(admitted[:-2] & admitted[1:-1] & admitted[2:]) + 1
    if centred.size == 0:
        return math.nan, math.nan
    at = int(centred[np.argmax(inside[order][centred])])
    roots = tables.k_z[0][:, order]
    slope = (roots[:, at + 1] - roots[:, at - 1]) / (omega[at + 1] - omega[at - 1])
    slow, fast = 2.0 * length * slope
    return float(slow), float(fast)


def _duration(
    amplitudes: Complex[np.ndarray, "n_modes 2 n_omega"],
    grid: TimeGrid,
    space: FreeGrid,
) -> float:
    """Return twice the rms width of the plane's cycle-averaged power, s; 0 if dark."""
    weights = np.asarray(space.spectral_weights)
    power = np.zeros(grid.n_t)
    for tile in column_tiles(grid, weights.size):
        waves = fourier.inverse(amplitudes[tile], kind=grid.kind)
        if grid.kind == "field":
            waves = fourier.analytic_signal(np.real(waves))
        power += np.einsum("c,cjt->t", weights[tile], np.abs(waves) ** 2)
    total = float(np.sum(power))
    if total == 0.0:
        return 0.0
    time = np.asarray(grid.t)
    centre = float(np.sum(time * power)) / total
    return 2.0 * math.sqrt(float(np.sum((time - centre) ** 2 * power)) / total)
