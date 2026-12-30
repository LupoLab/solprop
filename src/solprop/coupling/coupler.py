# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Couple a field plane into a simulation's input port (SEP 31, sections 4.3 and 4.7).

:func:`couple` is the one public path from a :class:`~solprop.coupling.plane.FieldPlane`
to a target-bound :class:`~solprop.coupling.port.CouplingLaunch`. It applies one of
the three models of :class:`~solprop.coupling.models.CouplingModel` (``same_basis``,
``scalar_paraxial``, ``vector_paraxial``) and returns a :class:`CouplingResult`: the
launch and an immutable :class:`CouplingReport`. An approximate coupling is admitted
against its ``model_error`` budget through a list of :class:`AdmissionItem` s, each a
relative energy discrepancy with its :data:`ItemScope`, whose counted items must sum
to at most the budget; an apparent gain below :data:`PASSIVITY_ROUNDING` is rounding.
:func:`target_columns` gives a scalar target profile's columns in a spatial plane's
own spectral quadrature, where the overlaps are taken by Parseval.

Three quadratic forms are kept apart throughout: ``F``, the Hermitian E/H flux pairing
of a modal basis; ``G = S^H M S``, the scalar least-squares Gram in the common
paraxial measure ``M_0``; and ``Q``, a representation's native power metric. Only the
scalar model, in ``M_0``, reports an uncaptured energy. The measures, the models, every
admission item and the recorded envelopes are in ``docs/guide/workflows/coupling.md``,
section "Coupling between different representations".
"""

import contextlib
import math
import warnings
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal, cast, overload

import numpy as np
from jaxtyping import Bool, Complex, Float, Inexact, Int
from scipy.special import factorial, j0, j1

from solprop import fourier
from solprop._display import Displayed, engineering, line
from solprop._process import host_blas
from solprop._validation import PACKAGE_FILES
from solprop.adiabatic import AdiabaticAdmission
from solprop.constants import EPS0, C
from solprop.coupling import _leaky
from solprop.coupling.envelopes import (
    CAPILLARY_ENVELOPE,
    STEP_INDEX_BEAM_ENVELOPE,
    STEP_INDEX_ENVELOPE,
    VECTOR_STEP_INDEX_ENVELOPE,
    FieldEnvelope,
    PairEnvelope,
)
from solprop.coupling.models import (
    CouplingModel,
    ScalarModeBasis,
    radial_rule,
)
from solprop.coupling.off_axis import (
    _Beam,
    _in_microns,
    _in_radii,
    _locate_plane,
    _plane_content,
)
from solprop.coupling.plane import (
    FieldPlane,
    PlaneGeometry,
    PlaneMetric,
    lattice_identity,
)
from solprop.coupling.port import (
    METRIC_TOLERANCE,
    CouplingLaunch,
    InputPort,
    band_rounding,
    check_same_medium,
    moved_carrier_refusal,
    occupied_outside,
    own_band_refusal,
    plane_grid_refusal,
    plane_medium_refusal,
)
from solprop.coupling.position import (
    WRAPPED_SHARE,
    crossing_shares,
    judge_crossing,
    translation_factor,
)
from solprop.exceptions import CouplingError, OffAxisWarning
from solprop.grid import FreeGrid, LineGrid, RadialGrid

if TYPE_CHECKING:
    from solprop.crystal.launch import CrystalLaunch

__all__ = [
    "PASSIVITY_ROUNDING",
    "AdmissionItem",
    "CouplingReport",
    "CouplingResult",
    "ItemScope",
    "couple",
    "target_columns",
]

PASSIVITY_ROUNDING = 1e-10
"""Apparent gain of a whitened map below which it is rounding, not a model defect.

The certificate's largest squared singular value is formed from sums over at most
a few thousand columns of terms within a few ulp of each other, then whitened by a
Cholesky factor of a Gram whose condition is checked; 1e-10 is well above that
rounding and well below any model defect worth naming.
"""

_OCCUPIED = 1e-14
"""Share of the peak bin's energy below which a bin is not occupied.

The per-bin admission items are maxima over occupied bins; a bin carrying less than
this share of the peak carries less energy than the rounding of the total.
"""

_TARGET_BINS = 5
"""Occupied bins at which a general guide's angular content is evaluated.

The node Fourier transform of every channel at every bin would cost nodes times
cone samples times bins; the content varies smoothly with frequency, so the two
band edges, the peak bin and two between them bound it.
"""

_PHASE_BLOCK = 1 << 22
"""Entries of the cone by node phase matrix formed at once (64 MiB of complex).

A fine node table and a wide cone make the whole matrix several GiB.
"""

_UNMOVED = 1e-12
"""Held shift that counts as none, m: the tolerance of a plane's origin and axes."""

_SCALE = 0.5 * EPS0 * C
"""``eps0 c / 2``: joules per weighted ``|E|^2`` sum of a field in V/m."""

ItemScope = Literal["field", "map", "model"]
"""What an admission item bounds: this field, every input of the map, or the model."""


@dataclass(frozen=True)
class AdmissionItem:
    r"""One term of a coupling's admission budget (SEP 31, section 4.3).

    Attributes
    ----------
    name : str
        ``angular``, ``contrast``, ``target metric``, ``source metric``,
        ``closure``, ``passivity``, ``envelope`` or ``numerical``.
    value : float or None
        The relative energy discrepancy it bounds, dimensionless; None where the
        item does not apply (`note` says why).
    allowance : float or None
        Its own cap, where the model gives it one (:math:`\epsilon_m/8`); None
        when only the total budget limits it.
    counted : bool
        Whether `value` is part of the budget's sum. A screen (``contrast``)
        bounds a model's validity, not an energy, and is not counted.
    scope : {'field', 'map', 'model'}
        Whether it bounds this field only, every input of the map, or the model.
    note : str, optional
        What it measured, or why it does not apply.
    """

    name: str
    value: float | None
    allowance: float | None
    counted: bool
    scope: ItemScope
    note: str = ""

    @property
    def passed(self) -> bool:  # numpydoc ignore=RT01
        """Whether the item is within its own cap.

        True when it has no value or no cap, or its value is at most the cap.
        """
        return (
            self.value is None or self.allowance is None or self.value <= self.allowance
        )


@dataclass(frozen=True, eq=False)
class CouplingReport(Displayed):
    r"""The structured account of one coupling (SEP 31, sections 4.7 and 5.3).

    Energies are per bin, J, in the measure each names; the totals are their sums. For
    a line plane they are per metre of y, J/m, as `energy_unit` says.

    Attributes
    ----------
    model : str
        The coupling model.
    model_error : float or None
        Its budget; None for ``same_basis``.
    reference_index : numpy.ndarray
        :math:`n_{\rm ref}` of the common measure at each bin, shape
        ``(n_omega,)``; zero where it is not defined.
    incident : numpy.ndarray
        The incident field's energy over its whole plane, shape ``(n_omega,)``: in
        the common measure :math:`M_0` for the approximate models, the plane's own
        metric for ``same_basis``.
    launched : numpy.ndarray
        The launch's energy in the target's native metric, shape ``(n_omega,)``:
        what the receiving run's entrance plane carries.
    captured : numpy.ndarray or None
        The captured energy :math:`a^\dagger Ga` in the common metric, shape
        ``(n_omega,)``; None where the model has no common positive metric.
    captured_reason : str
        Why `captured` is None; empty otherwise.
    items : tuple of AdmissionItem
        The admission budget's terms.
    exterior : str
        What the source plane says beyond its record: ``'zero'`` or ``'unknown'``
        (unobserved tails are unknown, not lost).
    certificate : solprop.adiabatic.AdiabaticAdmission or None
        The source plane's SEP 34 path certificate, carried separately: its scope
        is the linear background's forward field, so it bounds the source's
        background path, not the coupling.
    source : collections.abc.Mapping
        The source plane's provenance.
    port : str
        The target port's identity.
    energy_unit : {'J', 'J/m'}
        The unit of every energy here: J/m for a plane on a
        :class:`solprop.grid.LineGrid`, and J, the default, otherwise.
    offset : tuple of float or None, optional
        ``(x, y)`` from the port's axis to the beam, the centroid of its energy flux, m
        along the plane's axes: the shift the plane held and the place in its window
        together. None for a modal or radial plane, whose field is on its axis, and for
        one without energy.
    radius : float or None, optional
        The beam's rms radius about that centroid, m, to set the offset against (along
        x alone on a line). None where `offset` is.
    """

    model: str
    model_error: float | None
    reference_index: Float[np.ndarray, " n_omega"]
    incident: Float[np.ndarray, " n_omega"]
    launched: Float[np.ndarray, " n_omega"]
    captured: Float[np.ndarray, " n_omega"] | None
    captured_reason: str
    items: tuple[AdmissionItem, ...]
    exterior: str
    certificate: AdiabaticAdmission | None
    source: Mapping[str, object]
    port: str
    energy_unit: Literal["J", "J/m"] = "J"
    offset: tuple[float, float] | None = None
    radius: float | None = None

    def __post_init__(self) -> None:
        """Own read-only arrays and mappings, checked against one another."""
        n_omega = np.shape(self.incident)
        for name in ("reference_index", "incident", "launched", "captured"):
            value = getattr(self, name)
            if value is None:
                continue
            array = np.array(value, dtype=np.float64, copy=True)
            if array.shape != n_omega or not np.all(np.isfinite(array)):
                msg = f"a coupling report's {name} is finite, one value per bin"
                raise CouplingError(msg)
            array.setflags(write=False)
            object.__setattr__(self, name, array)
        object.__setattr__(self, "items", tuple(self.items))
        object.__setattr__(self, "source", MappingProxyType(dict(self.source)))

    @property
    def uncaptured(
        self,
    ) -> Float[np.ndarray, " n_omega"] | None:  # numpydoc ignore=RT01
        """Incident energy each bin leaves outside the target, not clipped.

        ``incident - captured``, J, in the common positive metric where the
        orthogonal-residual identity makes it a nonnegative physical share;
        None where `captured` is None.
        """
        return None if self.captured is None else self.incident - self.captured

    @property
    def incident_energy(self) -> float:  # numpydoc ignore=RT01
        """Whole incident energy, J."""
        return float(np.sum(self.incident))

    @property
    def launched_energy(self) -> float:  # numpydoc ignore=RT01
        """Energy the launch carries into the target, J."""
        return float(np.sum(self.launched))

    @property
    def captured_energy(self) -> float | None:  # numpydoc ignore=RT01
        """Captured energy in the common metric, J, or ``None`` where undefined."""
        return None if self.captured is None else float(np.sum(self.captured))

    @property
    def uncaptured_energy(self) -> float | None:  # numpydoc ignore=RT01
        """Uncaptured energy in the common metric, J, not clipped.

        ``None`` where it is not defined.
        """
        uncaptured = self.uncaptured
        return None if uncaptured is None else float(np.sum(uncaptured))

    @property
    def efficiency(self) -> float | None:  # numpydoc ignore=RT01
        """Launched energy as a share of the incident energy.

        ``None`` when nothing is incident, where it is undefined.
        """
        incident = self.incident_energy
        return None if incident == 0.0 else self.launched_energy / incident

    @property
    def budget(self) -> float:  # numpydoc ignore=RT01
        """Sum of the counted admission items.

        At most `model_error` for an admitted coupling.
        """
        return float(
            sum(item.value for item in self.items if item.counted and item.value)
        )

    def __repr__(self) -> str:
        """Return a one-line description, never an array.

        Returns
        -------
        str
            For example ``CouplingReport(scalar_paraxial, 1 uJ incident, 906 nJ
            launched)``.
        """
        unit = self.energy_unit
        return line(
            "CouplingReport",
            [
                ("", self.model),
                ("", f"{engineering(self.incident_energy, unit)} incident"),
                ("", f"{engineering(self.launched_energy, unit)} launched"),
            ],
        )

    def _describe(self) -> tuple[str, list[tuple[str, object]]]:
        """Return the title and rows of the printed block.

        - Returns: the title and ``(key, value)`` rows.
        """
        efficiency = self.efficiency
        unit = self.energy_unit
        # A tilted beam can pass the budget and couple next to nothing: say how little.
        digits = ".3e" if efficiency and efficiency < 1e-3 else ".4f"
        rows: list[tuple[str, object]] = [
            ("model", self.model),
            ("incident", engineering(self.incident_energy, unit)),
            ("launched", engineering(self.launched_energy, unit)),
            (
                "launched share",
                "undefined (nothing incident)"
                if efficiency is None
                else f"{efficiency:{digits}} of the incident energy",
            ),
        ]
        uncaptured = self.uncaptured_energy
        rows.append(
            (
                "uncaptured",
                engineering(uncaptured, unit)
                if uncaptured is not None
                else "not defined",
            )
        )
        if self.offset is not None and self.radius is not None:
            # Below a ten-thousandth of the beam it is the rounding of a centroid.
            floor = 1e-4 * self.radius
            x, y = (one if abs(one) > floor else 0.0 for one in self.offset)
            rows.append(
                (
                    "beam offset",
                    f"({1e6 * x:+.4g}, {1e6 * y:+.4g}) µm from the port's axis; "
                    f"rms radius {1e6 * self.radius:.4g} µm",
                )
            )
        if self.model_error is not None:
            rows.append(
                ("budget", f"{self.budget:.3e} of model_error {self.model_error:g}")
            )
        for item in self.items:
            value = "n/a" if item.value is None else f"{item.value:.3e}"
            rows.append((item.name, f"{value} ({item.scope}) {item.note}".rstrip()))
        rows.append(("exterior", self.exterior))
        if self.certificate is not None:
            certificate = self.certificate
            rows.append(
                (
                    "path certificate",
                    f"field error {certificate.field_error:.3e}, reflection "
                    f"{certificate.reflection:.3e} (source's linear background path)",
                )
            )
        return "CouplingReport: a field coupled into an input port", rows


@dataclass(frozen=True, eq=False)
class CouplingResult:
    """A launch bound to its port, and the account of how it was computed.

    Attributes
    ----------
    launch : solprop.coupling.port.CouplingLaunch
        What :meth:`solprop.driver.simulation.Simulation.with_input` takes.
    report : CouplingReport
        The energies, the admission budget and the provenance.
    """

    launch: CouplingLaunch
    report: CouplingReport


@overload
def couple(  # numpydoc ignore=GL08
    plane: FieldPlane, port: InputPort, *, model: Literal["crystal"]
) -> "CrystalLaunch": ...


@overload
def couple(  # numpydoc ignore=GL08
    plane: FieldPlane, port: InputPort, *, model: CouplingModel
) -> CouplingResult: ...


@host_blas()
def couple(
    plane: FieldPlane, port: InputPort, *, model: CouplingModel | Literal["crystal"]
) -> "CouplingResult | CrystalLaunch":
    r"""Couple a field plane into an input port under a declared model.

    SEP 31 section 4.3. The plane must already be on the port's temporal lattice
    (:func:`~solprop.coupling.remap.regrid` moves it), at an identically oriented
    plane, and inside the port's active band. Every pair the model is not
    qualified for is refused by name; nothing restores energy the target does not
    take, and nothing is rescaled.

    The port acts about the plane's path axis (SEP 62 section 4.8). A Cartesian or line
    plane that holds a shift (:attr:`~solprop.coupling.plane.PlaneGeometry.held`) is
    first moved by it into the port's window, so a displaced beam couples alike whether
    the plane holds its displacement or shows it. The report gives the beam's offset
    from the axis.

    The constant phase of the plane's reference goes into the launched samples, and its
    delay becomes the run's time origin (:meth:`PlaneReference.clock
    <solprop.coupling.plane.PlaneReference.clock>`): the run starts from the plane's
    absolute field, however that is split between samples and reference.

    ``same_basis``
        Exact recovery: a copy for an identical basis, up to that phase; a declared
        :class:`~solprop.coupling.models.BasisChange`; or, for a general modal
        plane carrying E/H at the port's own nodes, :math:`a = F^{-1}B`.
    ``scalar_paraxial``
        A radial or Cartesian plane into a capillary port or a weakly guiding
        step-index fibre's, a capillary plane into another capillary (any radii and
        mode sets), or a weakly guiding step-index fibre's plane into another's,
        within the recorded envelopes.
    ``vector_paraxial``
        A radial or Cartesian plane, or an ordinary modal plane with its profiles,
        into a general modal guide that carries E/H at fixed nodes, with the
        forward closure :math:`H_t = Y_0\hat z\times E_t`.
    ``"crystal"``
        A line or Cartesian plane into the port of a χ⁽²⁾ crystal run, named by the word
        alone (SEP 62 section 5.3). It is bound to the port and not changed: the run
        launches it through its entrance face. Only its time samples, transverse grid,
        band and medium are checked here. The port's path is not, because the first
        plane of a launch sets the run's axis, wherever it lies. The launch is the one
        :meth:`CrystalLaunch.plane <solprop.crystal.launch.CrystalLaunch.plane>` builds,
        and can be added to others.

    Parameters
    ----------
    plane : solprop.coupling.plane.FieldPlane
        The source plane.
    port : solprop.coupling.port.InputPort
        The receiving port.
    model : solprop.coupling.models.CouplingModel or {'crystal'}
        The model and its budget, or ``"crystal"`` for a crystal run's port.

    Returns
    -------
    CouplingResult or solprop.crystal.CrystalLaunch
        The launch, bound to `port`, and its report. For ``"crystal"`` the launch alone:
        its account is the receiving run's, which knows the other members and the
        crystal (:meth:`Simulation.crystal_report
        <solprop.driver.simulation.Simulation.crystal_report>`).

    Raises
    ------
    CouplingError
        If a line plane is coupled into anything but a line run of its own basis,
        the port does not admit the model, the lattice, path or band differ, a held
        shift would carry light past the edge of the window or into its outer band, or
        is held by a radial or modal plane, the pair is not one the model is qualified
        for, or an admission item or the total budget is exceeded. For ``"crystal"``, if
        the port is not a crystal run's, its run has no entrance face, or the plane is
        on other grids than the run's, has an unknown exterior, holds light outside the
        run's band or its own, or lies in another medium than the one outside the face,
        or the run moved its envelope grid's carrier.
    CrystalError
        For ``"crystal"``, if the plane is radial or modal, has no medium or holds no
        light.

    Warns
    -----
    OffAxisWarning
        If the beam's centroid lies more than a tenth of its rms radius off the axis of
        a guide's port and the plane holds a shift larger than that; the warning states
        both. ``same_basis`` launches the beam where it is, and a shift in the window
        may be meant: neither warns.
    """
    if model == "crystal":
        return _crystal(plane, port)
    model = cast("CouplingModel", model)
    _refuse_line(plane, port)
    if model.kind not in port.models:
        msg = f"this port admits {port.models}, not {model.kind}"
        if port.crystal is not None:
            msg += ': it is a crystal run\'s, couple(plane, port, model="crystal")'
        raise CouplingError(msg)
    _check_common(plane, port)
    placed = _on_port_axis(plane)
    if model.kind == "same_basis":
        samples, report = _same_basis(placed, port, model)
    elif model.kind == "scalar_paraxial":
        samples, report = _scalar_paraxial(placed, port, model)
    else:
        _refuse_unknown_nodes(plane, port)
        samples, report = _vector_paraxial(placed, port, model)
    beam = _locate_plane(plane)
    if beam is not None:
        x, y = beam.offset
        radius = math.hypot(*beam.widths)
        report = replace(report, offset=(float(x), float(y)), radius=radius)
        if model.kind != "same_basis":
            _warn_off_axis(plane, beam)
    provenance = {
        "plane": placed.provenance.record(),
        "reference": plane.reference.record(),
    }
    # The phase the receiving run's own frame does not account for goes into the samples
    # (PlaneReference.clock). What its frame did remove up to an interior entrance stays
    # out: only an envelope run whose terms all carry a common phase removes any.
    origin = plane.reference.minus(port.frame)
    if origin.phase != 0.0:
        samples = samples * np.exp(1j * origin.phase)
    launch = CouplingLaunch(port, samples, origin.clock(), model.kind, provenance)
    return CouplingResult(launch, report)


def _crystal(plane: FieldPlane, port: InputPort) -> "CrystalLaunch":
    """Bind a plane to a crystal run's port, as given (SEP 62 section 5.3)."""
    # The crystal package imports the planes of this one.
    from solprop.crystal.launch import (  # noqa: PLC0415 - as said above
        CrystalLaunch,
        LaunchMember,
        PlaneLaunch,
    )

    if port.crystal is None:
        msg = (
            f"this port admits {port.models}, not crystal, which is the model of a "
            "run built with Simulation.from_crystal"
        )
        raise CouplingError(msg)
    bound = PlaneLaunch(plane, port.identity)
    face = port.crystal.face
    if face is None:
        msg = (
            "this crystal run has no entrance face for a field plane to cross: build "
            "it with entrance=Face(plane.medium, ...)"
        )
        raise CouplingError(msg)
    # A crystal's port lies on a line or a Cartesian grid.
    space = cast("FreeGrid", port.basis.space)
    refusal = (
        moved_carrier_refusal("a field plane", port.crystal.carrier_shift)
        or plane_grid_refusal(plane, port.grid, space)
        or plane_medium_refusal(plane, face.outside)
    )
    if refusal is not None:
        raise CouplingError(refusal)
    return CrystalLaunch((LaunchMember(None, None, plane=bound),))


def _refuse_line(plane: FieldPlane, port: InputPort) -> None:
    """Refuse a line plane into any port but an identical line basis.

    A line is uniform and unbounded in y and measured in J/m, a guide captures a finite
    energy in J from it, and so the two energies have no common measure (SEP 62 section
    5.6).
    """
    if (
        not isinstance(plane.basis.space, LineGrid)
        or plane.basis.identity == port.basis.identity
    ):
        return
    msg = (
        "a line plane (LineGrid, uniform in y, energy in J/m) couples only into a line "
        "run on the identical grid, by same_basis: it has no common measure with any "
        "other port. Give the run the plane's own LineGrid, or build the beam on a "
        "Cartesian FreeGrid"
    )
    raise CouplingError(msg)


def _refuse_held(plane: FieldPlane) -> None:
    """Refuse a shift held by a plane whose field cannot be moved across the axis."""
    x, y = plane.geometry.held
    if plane.kind == "cartesian" or max(abs(x), abs(y)) <= _UNMOVED:
        return
    msg = (
        f"the plane's beam is held ({1e6 * x:+.4g}, {1e6 * y:+.4g}) µm off the "
        f"entrance's axis: a {plane.kind} plane cannot be moved across it. If the beam "
        "is really on the axis, declare the plane with held=(0.0, 0.0) in its "
        "geometry; if not, use a Cartesian plane"
    )
    raise CouplingError(msg)


def _refuse_unknown_nodes(plane: FieldPlane, port: InputPort) -> None:
    """Refuse a general guide's nodes where a plane's field is not known.

    - ``plane``: as given. Its held shift is moved into the samples later, and the
      nodes are asked of the window that it was sampled in.
    """
    space = plane.basis.space
    if port.reference is None or space is None or plane.exterior == "zero":
        return
    if not isinstance(space, RadialGrid | FreeGrid):
        return
    at = port.reference.node_xy - np.array(plane.geometry.held)
    if np.any(np.hypot(at[:, 0], at[:, 1]) > _window(space)):
        msg = (
            "the port's nodes reach beyond the plane's window, where its exterior "
            "is unknown: widen the plane or declare its exterior zero"
        )
        raise CouplingError(msg)


def _on_port_axis(plane: FieldPlane) -> FieldPlane:
    """Return a plane whose window is centred on its path axis, as a port's is.

    A held shift is moved into the samples (SEP 62 section 4.8). The translation is
    exact and periodic, so light carried past the window's edge would come back in at
    the other side; both limits count it by its unwrapped position. No third test of
    the outer band after the move is needed: what lies there was beyond the inner
    window unwrapped, and is counted.
    """
    space, held = plane.basis.space, plane.geometry.held
    shift = held[0], 0.0 if isinstance(space, LineGrid) else held[1]
    if plane.kind != "cartesian" or max(map(abs, shift)) <= _UNMOVED:
        return plane
    admittance = plane.metric.admittance
    label = f"the held shift ({1e6 * shift[0]:+.4g}, {1e6 * shift[1]:+.4g}) µm"
    if not isinstance(space, FreeGrid) or admittance is None:
        why = f" ({plane.metric.reason})" if plane.metric.reason else ""
        msg = (
            f"{label} is moved into the plane's window before the port, by a metric "
            "that weighs its light; read the plane with source=, or build it with its "
            f"medium: its metric is {plane.metric.kind}{why}"
        )
        raise CouplingError(msg)
    content = _plane_content(plane, space, admittance)
    shares = crossing_shares(content[None], space, np.array([shift]))
    admitted, allowed = judge_crossing(shares)
    if not admitted:
        beyond, _, past = shares
        msg = (
            f"{label}, moved into the plane's window to centre it on the port's axis, "
            f"carries {beyond:.3e} of the field into the window's outer band or beyond "
            f"(at most {allowed:.3g}) and {past:.3e} past its edge (at most "
            f"{WRAPPED_SHARE:g}), where it would come back in at the other side. Widen "
            "the window, or put the beam on the axis with Recentre() before the port"
        )
        raise CouplingError(msg)
    internal = fourier.spectrum_to_internal(plane.samples, kind=plane.grid.kind)
    moved = translation_factor(space, shift)[:, None, None] * internal
    return replace(
        plane,
        samples=fourier.spectrum_to_optics(moved, kind=plane.grid.kind),
        geometry=replace(plane.geometry, held=(0.0, 0.0)),
        provenance=plane.provenance.then(f"couple: moved by {label}"),
    )


def _warn_off_axis(plane: FieldPlane, beam: _Beam) -> None:
    """Warn of a guide that meets, off its axis, a beam whose plane holds a shift.

    A plane holds a shift only as an element's side effect. One in the window cannot be
    told from a deliberate one, so nothing is said where it alone moves the beam. The
    held shift may also undo part of it, so both are stated.
    """
    axes = np.ones(2)
    if not beam.off(axes) or math.hypot(*plane.geometry.held) <= beam.limit(axes):
        return
    msg = (
        "the port is centred on the plane's path axis, but the beam's centroid lies "
        f"{_in_microns(beam.offset)} {_in_radii(beam.offset, beam, axes)} off it, the "
        f"plane's held shift of {_in_microns(np.array(plane.geometry.held))} included: "
        "it couples as a displaced beam. To centre it, add Recentre() to the transport "
        'before the port; LinearPlate(..., displacement="recentre") takes away the '
        "held part alone, where a plate made it"
    )
    # host_blas decorates couple through contextlib, whose frame lies in between.
    skipped = (*PACKAGE_FILES, contextlib.__file__)
    warnings.warn(OffAxisWarning(msg), skip_file_prefixes=skipped)


def _check_common(plane: FieldPlane, port: InputPort) -> None:
    """Refuse a plane on another lattice or path, or with light outside a band."""
    _refuse_held(plane)
    if lattice_identity(plane.grid) != port.lattice or not np.array_equal(
        plane.grid.omega, port.grid.omega
    ):
        msg = "the plane's temporal lattice is not the port's: regrid it first"
        raise CouplingError(msg)
    here, there = plane.geometry, port.geometry
    # The path alone: a held shift is the beam's place beside it.
    if not replace(here, held=there.held).oriented_as(there):
        msg = (
            "the plane and the entrance are placed or oriented differently: origins "
            f"{here.origin} and {there.origin} m, normals {here.normal} and "
            f"{there.normal}, x axes {here.x_axis} and {there.x_axis}. "
            f"{_path_remedy(plane, there)}"
        )
        raise CouplingError(msg)
    outside = occupied_outside(plane.samples, port.grid)
    if outside > band_rounding(plane.grid):
        msg = (
            f"{outside:.3e} of the plane lies outside the port's active band, which "
            "the receiving run would remove: regrid with crop_band=True to remove "
            "it explicitly"
        )
        raise CouplingError(msg)
    refusal = own_band_refusal(plane)
    if refusal is not None:
        raise CouplingError(refusal)


def _path_remedy(plane: FieldPlane, entrance: PlaneGeometry) -> str:
    """Say how to declare a plane on another path in the port's coordinates.

    Every plane's axes are right-handed with its light going forward, and its samples
    are read on them. Restating the geometry is therefore a rotation of the laboratory,
    which leaves the light as it is; a mirror's image is already in the samples.
    """
    here = plane.geometry
    turned = not replace(here, origin=entrance.origin, held=entrance.held).oriented_as(
        entrance
    )
    if plane.kind not in ("radial", "cartesian"):
        restated = "dataclasses.replace(plane, geometry=port.geometry)"
    elif turned:
        restated = (
            "dataclasses.replace(plane, geometry=dataclasses.replace(port.geometry, "
            "held=plane.geometry.held))"
        )
    else:
        restated = "transport(plane, [], geometry=port.geometry)"
    remedy = (
        f"Declare the plane in the port's coordinates with {restated}, which says that "
        f"the run's entrance is at the plane's origin, {here.origin}"
    )
    if turned:
        remedy += (
            ". That is right where the run is mounted along the beam, its x axis along "
            f"the plane's, {here.x_axis}, as after a mirror"
        )
        return remedy
    offset = np.subtract(here.origin, entrance.origin)
    aside = [float(np.dot(offset, one)) for one in (entrance.x_axis, entrance.y_axis)]
    if max(map(abs, aside)) > _UNMOVED:
        remedy += (
            f". The plane also lies {engineering(aside[0], 'm')} along x and "
            f"{engineering(aside[1], 'm')} along y off the entrance's axis: restating "
            "it drops that offset, and the light enters as if there were none"
        )
    return remedy


def _report(
    plane: FieldPlane,
    port: InputPort,
    model: CouplingModel,
    *,
    index: Float[np.ndarray, " n_omega"],
    incident: Float[np.ndarray, " n_omega"],
    launched: Float[np.ndarray, " n_omega"],
    captured: Float[np.ndarray, " n_omega"] | None,
    captured_reason: str = "",
    items: tuple[AdmissionItem, ...] = (),
) -> CouplingReport:
    """Assemble a report, refusing a coupling whose budget is exceeded.

    - ``incident``, ``launched``: Per-bin energies, J.
    - ``captured``: Per-bin captured energy in the common metric, J.
    - ``captured_reason``: why `captured` is None.
    """
    report = CouplingReport(
        model.kind,
        model.model_error,
        index,
        incident,
        launched,
        captured,
        captured_reason,
        items,
        plane.exterior,
        plane.certificate,
        plane.provenance.record(),
        port.identity,
        "J/m" if isinstance(plane.basis.space, LineGrid) else "J",
    )
    failed = [item for item in items if not item.passed]
    if failed:
        named = ", ".join(
            f"{item.name} {cast('float', item.value):.3e} > {item.allowance:.3e}"
            f" ({item.note})"
            for item in failed
        )
        msg = f"{model.kind} is not admitted for this pair: {named}"
        raise CouplingError(msg)
    if model.model_error is not None and report.budget > model.model_error:
        terms = ", ".join(
            f"{item.name} {item.value:.3e}"
            for item in items
            if item.counted and item.value
        )
        msg = (
            f"{model.kind}'s defects sum to {report.budget:.3e}, more than its "
            f"model_error {model.model_error:g}: {terms}"
        )
        raise CouplingError(msg)
    return report


def _bin_weights(port: InputPort) -> Float[np.ndarray, " n_omega"]:
    """Return the energy weight of each stored bin of the port's lattice.

    - Returns: :func:`solprop.fourier.energy_weights`, s per bin.
    """
    grid = port.grid
    return fourier.energy_weights(grid.n_omega, grid.dt, kind=grid.kind)


def _occupied(energy: Float[np.ndarray, " n_omega"]) -> np.ndarray:
    """Return the bins that carry energy above rounding of the peak.

    - Returns: boolean mask, shape ``(n_omega,)``.
    """
    peak = float(np.max(energy)) if energy.size else 0.0
    return energy > _OCCUPIED * peak if peak > 0.0 else np.zeros(energy.shape, bool)


def _weighted(
    defect: Float[np.ndarray, " n_omega"], energy: Float[np.ndarray, " n_omega"]
) -> float:
    """Return a per-bin relative defect weighted by energy: a bound on the total."""
    total = float(np.sum(energy))
    return 0.0 if total == 0.0 else float(np.sum(np.abs(defect) * energy) / total)


def _metric_matrices(
    metric: PlaneMetric, n_modes: int, n_omega: int
) -> Complex[np.ndarray, "n_omega n_modes n_modes"]:
    """Return a modal metric as one Hermitian matrix per bin.

    - ``metric``: an ``identity`` or ``dense`` metric.
    - Returns: shape ``(n_omega, n_modes, n_modes)``, optics convention.
    """
    if metric.kind == "identity":
        return np.broadcast_to(
            np.eye(n_modes, dtype=np.complex128), (n_omega, n_modes, n_modes)
        )
    if metric.kind == "dense":
        return np.moveaxis(cast("np.ndarray", metric.matrix), 2, 0)
    msg = f"a modal metric is identity or dense, got {metric.kind}"
    raise CouplingError(msg)


def _whitened_extremes(
    form: Inexact[np.ndarray, "n n"], metric: Inexact[np.ndarray, "n n"]
) -> tuple[float, float]:
    """Return the extreme generalised eigenvalues of ``form`` against ``metric``.

    - ``metric``: Hermitian positive-definite metric.
    - Returns: the smallest and largest eigenvalue of ``metric^{-1/2} form
      metric^{-1/2}``.
    """
    try:
        factor = np.linalg.cholesky(0.5 * (metric + metric.conj().T))
    except np.linalg.LinAlgError as error:
        msg = "a native metric is not positive definite: it cannot whiten a map"
        raise CouplingError(msg) from error
    left = np.linalg.solve(factor, 0.5 * (form + form.conj().T))
    whitened = np.linalg.solve(factor, left.conj().T).conj().T
    values = np.linalg.eigvalsh(0.5 * (whitened + whitened.conj().T))
    return float(values[0]), float(values[-1])


# --------------------------------------------------------------------- same basis


def _same_basis(
    plane: FieldPlane, port: InputPort, model: CouplingModel
) -> tuple[Complex[np.ndarray, "n_modes n_pol n_omega"], CouplingReport]:
    """Recover a plane's coordinates exactly in the port's basis.

    - Returns: the target samples and the report.
    """
    incident = plane.spectral_energy()
    recovery: tuple[AdmissionItem, ...] = ()
    if plane.kind == "modal" and plane.basis.identity is None:
        # A file records no basis identity: a plane read from one takes it from its
        # mode set, rebuilt from source= or the file's recipe (field_plane).
        msg = (
            "this modal plane's basis is not known: it was read without the "
            "simulation that wrote it, and its output records no recipe to rebuild "
            "the mode set from, so neither an exact copy nor a declared BasisChange "
            "can be checked against the port's basis. Read it with "
            "field_plane(run, source=simulation)"
        )
        raise CouplingError(msg)
    if model.basis_change is not None:
        samples = _declared_change(plane, port, model)
        note = "declared basis change"
    elif (
        plane.kind == port.route
        and plane.basis.identity is not None
        and plane.basis.identity == port.basis.identity
    ):
        if plane.samples.shape != port.shape:
            msg = (
                f"the plane's shape {plane.samples.shape} is not the port's "
                f"{port.shape}"
            )
            if plane.samples.shape[1] == 2 and port.shape[1] == 1:
                msg += (
                    ": the plane has two polarisation components and the run one "
                    "component. Give the run two, with jones=(1, 0) in its own beam"
                )
            raise CouplingError(msg)
        check_same_medium(plane.metric, port.metric)
        samples = np.array(plane.samples)
        note = "identical basis: exact copy"
    elif plane.kind == "general_modal" and port.route == "general_modal":
        samples, recovery = _flux_recovery(plane, port)
        note = "F^-1 B recovery at common nodes"
    else:
        msg = (
            f"a {plane.kind} plane of basis {str(plane.basis.identity)[:12]} is not "
            f"the {port.route} port's basis {str(port.basis.identity)[:12]}: a "
            "different basis is a coupling, not a relaunch; declare a BasisChange or "
            "choose an approximate model"
        )
        raise CouplingError(msg)
    launched = port.metric.spectral_energy(samples, port.grid)
    return samples, _report(
        plane,
        port,
        model,
        index=np.zeros(port.grid.n_omega)
        if port.reference_index is None
        else np.asarray(port.reference_index),
        incident=incident,
        launched=launched,
        captured=launched,
        items=(AdmissionItem("numerical", None, None, False, "map", note), *recovery),
    )


def _declared_change(
    plane: FieldPlane, port: InputPort, model: CouplingModel
) -> Complex[np.ndarray, "n_modes n_pol n_omega"]:
    """Apply a declared basis change after checking it preserves energy."""
    change = model.basis_change
    assert change is not None
    if change.source != plane.basis.identity or change.target != port.basis.identity:
        msg = "the basis change was declared for another pair of bases"
        raise CouplingError(msg)
    n_target, n_pol, n_omega = port.shape
    n_source = plane.samples.shape[0]
    matrices = change.at(n_omega)
    if matrices.shape[1:] != (n_target, n_source) or plane.samples.shape[1] != n_pol:
        msg = (
            f"the basis change maps {matrices.shape[2]} columns to "
            f"{matrices.shape[1]}, "
            f"not the plane's {n_source} to the port's {n_target}"
        )
        raise CouplingError(msg)
    source = _metric_matrices(plane.metric, n_source, n_omega)
    target = _metric_matrices(port.metric, n_target, n_omega)
    pulled = np.einsum("wtm,wtu,wun->wmn", matrices.conj(), target, matrices)
    scale = np.max(np.abs(source), axis=(1, 2))
    defect = np.max(np.abs(pulled - source), axis=(1, 2))
    if np.any(defect > METRIC_TOLERANCE * np.maximum(scale, 1e-300)):
        msg = (
            f"the declared basis change does not preserve energy (largest relative "
            f"defect {float(np.max(defect / np.maximum(scale, 1e-300))):.3e}): it is "
            "not a relabelling of the same field"
        )
        raise CouplingError(msg)
    return np.einsum("wtm,mpw->tpw", matrices, plane.samples)


def _flux_recovery(
    plane: FieldPlane, port: InputPort
) -> tuple[Complex[np.ndarray, "n_modes n_pol n_omega"], tuple[AdmissionItem, ...]]:
    r"""Recover a general modal plane's coordinates in the port's basis by F.

    :math:`a = F^{-1}B` with
    :math:`B_m = \frac14\int(\mathbf E\times\mathbf h_m^* +
    \mathbf e_m^*\times\mathbf H)\cdot\hat z\,dA` on the common nodes, using the
    plane's own E and H. The field must lie in the port's span, which is checked
    against its flux :math:`P = \frac12\operatorname{Re}\int(\mathbf E\times
    \mathbf H^*)\cdot\hat z\,dA` on the same nodes. A field in the span has
    :math:`P = a^\dagger Fa` exactly, so its recovered energy :math:`a^\dagger Q_Ba`
    is within the port's metric defect :math:`d_B` (the whitened extremes of F
    against :math:`Q_B`) of P, and the plane's own energy :math:`c^\dagger Q_Ac` is
    within its measured defect :math:`|c^\dagger Q_Ac - P|` of P. The recovered and
    the plane's energies must therefore agree to the sum of the two defects, or the
    field is refused as outside the span. Both defects are reported (not counted:
    ``same_basis`` has no budget).

    - Returns: the target samples, shape ``port.shape``, and the ``target metric`` and
      ``source metric`` items.
    """
    nodal = plane.nodal
    if nodal is None or nodal.magnetic is None:
        msg = (
            "an F^-1 B recovery needs the plane's E and H: read it with source=, and "
            "couple it before a regrid, which keeps them only in a copy on the same "
            "time samples"
        )
        raise CouplingError(msg)
    reference = port.reference
    if reference is None:
        msg = "an F^-1 B recovery needs the port's E/H at fixed nodes"
        raise CouplingError(msg)
    if nodal.nodes.shape != reference.node_xy.shape or not np.allclose(
        nodal.nodes,
        reference.node_xy,
        rtol=0.0,
        atol=1e-12 * float(np.max(np.abs(reference.node_xy))),
    ):
        msg = "the plane's nodes are not the port's: F^-1 B needs a common quadrature"
        raise CouplingError(msg)
    weights = reference.weights
    # The plane's samples are in the optics convention, so the basis is conjugated
    # to it before the pairing.
    electric, magnetic = np.conj(reference.electric), np.conj(reference.magnetic)
    flux = _flux_matrix(electric, magnetic, weights)
    pairing = _pairing(nodal.electric, nodal.magnetic, electric, magnetic, weights)
    original = plane.spectral_energy()
    occupied = np.flatnonzero(_occupied(original))
    # Only the occupied bins are solved: off the guide's support its stored E/H
    # are explicit zeros, F is singular there and the plane carries nothing.
    # A channel absent at a bin (SEP 55) holds zero there and is not solved for.
    coordinates = np.zeros(pairing.shape, dtype=np.complex128)
    for k in occupied:
        present = port.present(int(k))
        block = np.ix_(present, present)
        coordinates[present, k] = np.linalg.solve(flux[k][block], pairing[present, k])
    samples = coordinates[:, None, :]
    recovered = port.metric.spectral_energy(samples, port.grid)
    q_matrices = _metric_matrices(port.metric, port.shape[0], port.grid.n_omega)
    defect = 0.0
    for k in occupied:
        present = port.present(int(k))
        block = np.ix_(present, present)
        low, high = _whitened_extremes(flux[k][block], q_matrices[k][block])
        defect = max(defect, abs(low - 1.0), abs(high - 1.0))
    # The field's own flux on the common nodes, per bin (J): 1/2 Re (E x H*).z.
    cross = (
        nodal.electric[:, 0] * nodal.magnetic[:, 1].conj()
        - nodal.electric[:, 1] * nodal.magnetic[:, 0].conj()
    )
    field_flux = (
        _bin_weights(port) * 0.5 * np.real(np.einsum("q,qw->w", weights, cross))
    )
    total = max(float(np.sum(original)), 1e-300)
    source_defect = float(np.sum(np.abs(original - field_flux)[occupied])) / total
    allowed = defect * float(np.sum(recovered)) + (source_defect + 1e-10) * total
    mismatch = abs(float(np.sum(recovered)) - float(np.sum(original)))
    if mismatch > allowed:
        msg = (
            f"the recovered energy differs from the plane's by "
            f"{mismatch / total:.3e}, beyond the port's metric defect {defect:.3e} "
            f"and the plane's {source_defect:.3e}: the field is not in the port's span"
        )
        raise CouplingError(msg)
    items = (
        AdmissionItem(
            "target metric",
            defect,
            None,
            False,
            "map",
            "whitened extremes of the port's F against its native Q",
        ),
        AdmissionItem(
            "source metric",
            source_defect,
            None,
            False,
            "field",
            "the plane's native energy against its flux on the common nodes",
        ),
    )
    return samples, items


_FLUX_CHUNK = 256
"""Bins :func:`_flux_matrix` forms at a time."""


def _flux_matrix(
    electric: Complex[np.ndarray, "n_nodes 3 n_modes n_omega"],
    magnetic: Complex[np.ndarray, "n_nodes 3 n_modes n_omega"],
    weights: Float[np.ndarray, " n_nodes"],
) -> Complex[np.ndarray, "n_omega n_modes n_modes"]:
    r"""Return the flux pairing :math:`F_{mn}` of a basis at its nodes, per bin.

    :math:`F_{mn} = \frac14\sum_q w_q[(\mathbf e_n\times\mathbf h_m^*) +
    (\mathbf e_m^*\times\mathbf h_n)]_z`; conjugating every field (optics against
    internal convention) conjugates F, so the formula holds in either.

    - ``electric``, ``magnetic``: basis E and H per √W, shape ``(n_nodes, 3, n_modes,
      n_omega)``.
    - ``weights``: node area weights, m^2.
    """
    n_omega = electric.shape[-1]
    flux = np.empty((n_omega, electric.shape[2], electric.shape[2]), np.complex128)
    # A few hundred bins at a time: the conjugates are temporaries of the chunk, not
    # copies of a reference that can be the largest array a launch reads.
    for start in range(0, n_omega, _FLUX_CHUNK):
        bins = slice(start, start + _FLUX_CHUNK)
        ex, ey = electric[:, 0, :, bins], electric[:, 1, :, bins]
        hx, hy = magnetic[:, 0, :, bins], magnetic[:, 1, :, bins]
        first = np.einsum("q,qnw,qmw->wmn", weights, ex, hy.conj()) - np.einsum(
            "q,qnw,qmw->wmn", weights, ey, hx.conj()
        )
        second = np.einsum("q,qmw,qnw->wmn", weights, ex.conj(), hy) - np.einsum(
            "q,qmw,qnw->wmn", weights, ey.conj(), hx
        )
        flux[bins] = 0.25 * (first + second)
    return flux


def _pairing(
    field_e: Complex[np.ndarray, "n_nodes 3 n_omega"],
    field_h: Complex[np.ndarray, "n_nodes 3 n_omega"],
    electric: Complex[np.ndarray, "n_nodes 3 n_modes n_omega"],
    magnetic: Complex[np.ndarray, "n_nodes 3 n_modes n_omega"],
    weights: Float[np.ndarray, " n_nodes"],
) -> Complex[np.ndarray, "n_modes n_omega"]:
    r"""Return the flux pairing of a field against each basis member, per bin.

    :math:`B_m = \frac14\sum_q w_q[\mathbf E\times\mathbf h_m^* +
    \mathbf e_m^*\times\mathbf H]_z`.

    - ``field_e``, ``field_h``: the field's E (V/m) and H (A/m) spectra at the nodes,
      shape ``(n_nodes, 3, n_omega)``.
    - ``electric``, ``magnetic``: basis E and H per √W, shape ``(n_nodes, 3, n_modes,
      n_omega)``.
    - ``weights``: node area weights, m^2.
    - Returns: in √W, shape ``(n_modes, n_omega)``.
    """
    first = np.einsum("q,qw,qmw->mw", weights, field_e[:, 0], magnetic[:, 1].conj())
    first -= np.einsum("q,qw,qmw->mw", weights, field_e[:, 1], magnetic[:, 0].conj())
    second = np.einsum("q,qmw,qw->mw", weights, electric[:, 0].conj(), field_h[:, 1])
    second -= np.einsum("q,qmw,qw->mw", weights, electric[:, 1].conj(), field_h[:, 0])
    return 0.25 * (first + second)


# ---------------------------------------------------------------- scalar paraxial


def target_columns(
    profiles: ScalarModeBasis, space: RadialGrid | FreeGrid
) -> Complex[np.ndarray, "n_modes n_columns"]:
    r"""Return scalar profiles in a spatial grid's own column representation.

    The columns a profile centred on the grid's axis would have if it were that
    grid's field: on a radial grid its Hankel transform at the grid's
    :math:`k_r`; on a Cartesian grid its Fourier transform
    :math:`2\pi\tilde v(|\mathbf k|)` at the grid's :math:`\mathbf k`, with the
    raw DFT's origin phase :math:`e^{i\mathbf k\cdot\mathbf x_0}/(\Delta x\Delta y)`.
    Both are the continuous transform, in closed form, so a profile's kink at the
    core radius is not sampled. Then
    :math:`\int v^*f\,dA = \sum_j w_j\,c_j^*s_j` with the grid's spectral weights.

    Parameters
    ----------
    profiles : solprop.coupling.models.ScalarModeBasis
        The profiles.
    space : solprop.grid.RadialGrid or solprop.grid.FreeGrid
        The grid.

    Returns
    -------
    numpy.ndarray
        Shape ``(n_modes, n_columns)``: in V m per (V/m) on a radial grid, V/m per
        (V/m) on a Cartesian one, in the internal convention of the grid's forward
        transform (the optics-convention columns of a field are conjugated in the
        transverse phase as well).
    """
    return _columns(profiles.hankel, space)


def _columns(
    hankel: Callable[[np.ndarray], np.ndarray], space: RadialGrid | FreeGrid
) -> Complex[np.ndarray, "n_modes n_columns"]:
    """Return axisymmetric profiles in a grid's column representation.

    - ``hankel``: each profile's order-zero Hankel transform at given wavenumbers
      (rad/m), in m, shape ``(n_modes, n_k)``.
    - Returns: as :func:`target_columns`.
    """
    kappa, phase = _column_geometry(space)
    transform = hankel(kappa)
    if phase is None:
        return transform.astype(np.complex128)
    return transform * phase[None, :]


def _column_geometry(
    space: RadialGrid | FreeGrid,
) -> tuple[Float[np.ndarray, " n_columns"], Complex[np.ndarray, " n_columns"] | None]:
    r"""Return each column's transverse wavenumber and its factor on a Hankel transform.

    - Returns: the wavenumbers, rad/m, and None on a radial grid, whose columns are
      the transform itself; on a Cartesian grid :math:`2\pi` times the raw DFT's
      origin phase over the cell area.
    """
    if isinstance(space, RadialGrid):
        return np.asarray(space.k_r), None
    kx = np.tile(space.k_x, space.n_y)
    ky = np.repeat(space.k_y, space.n_x)
    area = float(space.spatial_weights[0])
    phase = 2.0 * np.pi * np.exp(1j * (kx * space.x[0] + ky * space.y[0])) / area
    return np.hypot(kx, ky), phase


def _channels(
    profiles: ScalarModeBasis, n_pol: int
) -> tuple[Float[np.ndarray, "n_channels 2"], Int[np.ndarray, " n_channels"]]:
    """Return each channel's Jones vector and mode index, channel order m-major.

    - ``n_pol``: 1, each mode with its own polarisation; 2, each mode in x and in y.
    - Returns: Jones vectors, shape ``(n_channels, 2)``, and the mode of each channel.
    """
    if n_pol == 1:
        return np.asarray(profiles.jones), np.arange(profiles.n_modes)
    jones = np.tile(np.eye(2), (profiles.n_modes, 1))
    return jones, np.repeat(np.arange(profiles.n_modes), 2)


@dataclass
class _Fit:
    """The per-bin quantities of a scalar least-squares fit.

    Attributes
    ----------
    overlap : numpy.ndarray
        ``S^H M f`` per bin, shape ``(n_omega, n_channels)``.
    norm : numpy.ndarray
        ``||f||_M^2`` per bin, shape ``(n_omega,)``.
    gram : numpy.ndarray
        ``G`` per bin, shape ``(n_omega, n_channels, n_channels)``.
    items : list of AdmissionItem
        The admission items the fit measured.
    gain_form : numpy.ndarray or None
        ``S^H M Q_A^-1 M S`` per bin, from which the passivity certificate is
        whitened.
    leaky : numpy.ndarray or None
        A capillary target's leaky-field discrepancy per bin
        (:mod:`solprop.coupling._leaky`), shape ``(n_omega,)``; None otherwise.
    """

    overlap: np.ndarray
    norm: np.ndarray
    gram: np.ndarray
    items: list[AdmissionItem] = field(default_factory=list)
    gain_form: np.ndarray | None = None
    leaky: np.ndarray | None = None


def _scalar_paraxial(
    plane: FieldPlane, port: InputPort, model: CouplingModel
) -> tuple[Complex[np.ndarray, "n_modes n_pol n_omega"], CouplingReport]:
    """Fit a scalar field onto a port's scalar profiles in the common measure.

    - Returns: the target samples and the report.
    """
    profiles = port.profiles
    if profiles is None or port.reference_index is None:
        msg = (
            f"this {port.route} port has no scalar profiles: scalar_paraxial couples "
            "into a capillary's HE1m modes or a weakly guiding step-index fibre's"
        )
        raise CouplingError(msg)
    epsilon = cast("float", model.model_error)
    index = np.asarray(port.reference_index)
    bins = _bin_weights(port)
    n_modes, n_pol, n_omega = port.shape
    jones, mode_of = _channels(profiles, n_pol)
    if plane.kind in ("radial", "cartesian"):
        fit, native, envelope_parameters = _spatial_fit(
            plane, profiles, jones, mode_of, index, epsilon
        )
    elif plane.kind == "modal":
        source = plane.profiles
        if source is None:
            msg = (
                "this modal plane carries no mode profiles, which regrid keeps only "
                "where they cover its light on the same time samples: read it with "
                "field_plane(run, source=simulation)"
            )
            raise CouplingError(msg)
        if source.family != profiles.family:
            msg = (
                f"scalar_paraxial is not qualified for a {source.family} plane into a "
                f"{profiles.family} port: no recorded envelope covers the pair"
            )
            raise CouplingError(msg)
        fit, native, envelope_parameters = _modal_fit(
            plane,
            source,
            profiles,
            jones=jones,
            mode_of=mode_of,
            index=index,
            epsilon=epsilon,
        )
    else:
        msg = (
            "scalar_paraxial takes a radial, Cartesian or modal plane, not "
            f"{plane.kind}"
        )
        raise CouplingError(msg)
    coordinates = np.zeros((n_omega, jones.shape[0]), dtype=np.complex128)
    occupied = _occupied(fit.norm)
    for k in np.flatnonzero(occupied):
        coordinates[k] = np.linalg.solve(fit.gram[k], fit.overlap[k])
    captured = bins * np.real(np.einsum("wc,wc->w", fit.overlap.conj(), coordinates))
    # The fit is formed in the internal convention, where a Cartesian plane's
    # transverse DFT carries its origin phase; the launch is stored in the optics one.
    samples = fourier.spectrum_to_optics(
        coordinates.T.reshape(n_modes, n_pol, n_omega), kind=port.grid.kind
    )
    launched = port.metric.spectral_energy(samples, port.grid)
    incident = bins * fit.norm
    items = list(fit.items)
    items.append(_target_metric(profiles, mode_of, index, occupied, epsilon))
    items.append(
        _target_angular_scalar(
            profiles, (jones, mode_of), index, port, occupied, epsilon
        )
    )
    items.append(_source_metric_item(incident, native, epsilon))
    if profiles.family == "capillary":
        # A pair outside the mode range was not evaluated; the envelope refuses it.
        discrepancy = np.zeros(plane.grid.n_omega) if fit.leaky is None else fit.leaky
        envelope_parameters.update(
            _leaky_parameters(profiles, plane, incident, discrepancy)
        )
    elif plane.kind == "modal":
        # A step-index modal source is a step-index fibre with its profiles.
        envelope_parameters["uncovered"] = _uncovered_v_share(
            {"v_source": cast("ScalarModeBasis", plane.profiles), "v_target": profiles},
            STEP_INDEX_ENVELOPE,
            plane.grid.omega,
            incident,
        )
    else:
        envelope_parameters["uncovered"] = _uncovered_v_share(
            {"v_target": profiles},
            STEP_INDEX_BEAM_ENVELOPE,
            plane.grid.omega,
            incident,
        )
    items.extend(
        _contrast_items(profiles, plane, index, occupied, epsilon, envelope_parameters)
    )
    items.append(_gain_item(_scalar_gain(fit, occupied), items))
    return samples, _report(
        plane,
        port,
        model,
        index=index,
        incident=incident,
        launched=launched,
        captured=captured,
        items=tuple(items),
    )


def _highest_order(profiles: ScalarModeBasis) -> float:
    """Return the highest radial order m of a basis's profiles, an envelope's ``modes``.

    The envelopes were measured on the first N orders, so what bounds a set is its
    highest order, not its count: HE1,25 to HE1,33 are nine profiles beyond 24. Two
    polarisations of one mode are two channels of one profile, and count once.
    """
    return float(np.max(_leaky.radial_order(profiles.u)))


def _kappa_star(
    index: Float[np.ndarray, " n_omega"],
    omega: Float[np.ndarray, " n_omega"],
    epsilon: float,
) -> Float[np.ndarray, " n_omega"]:
    r"""Return the admitted cone's transverse wavenumber at each bin.

    :math:`\kappa_* = n_{\rm ref}(\omega/c)\sin\theta_*`, with
    :math:`1 - \cos\theta_* = \epsilon_m/8`.

    - ``omega``: angular frequency per bin, rad/s.
    - Returns: transverse wavenumber in rad/m, zero where the index or the frequency is
      not positive.
    """
    sine = math.sin(math.acos(1.0 - epsilon / 8.0))
    return np.where((index > 0) & (omega > 0), index * omega / C * sine, 0.0)


def _admittance_of(plane: FieldPlane) -> Complex[np.ndarray, "n_modes n_omega"]:
    """Return a spatial plane's admittance; refuse one whose measure is unknown."""
    metric = plane.metric
    if metric.admittance is None:
        why = f": {metric.reason}" if metric.reason else ""
        msg = f"a spatial plane's metric is an admittance, got {metric.kind}{why}"
        raise CouplingError(msg)
    return metric.admittance


def _spatial_fit(  # noqa: PLR0917 - called positionally
    plane: FieldPlane,
    profiles: ScalarModeBasis,
    jones: Float[np.ndarray, "n_channels 2"],
    mode_of: np.ndarray,
    index: Float[np.ndarray, " n_omega"],
    epsilon: float,
) -> tuple[_Fit, Float[np.ndarray, " n_omega"], dict[str, float]]:
    """Return the scalar fit of a spatial plane onto a port's scalar profiles.

    - Returns: the fit, the plane's native energy per bin (J) and the envelope's range
      parameters.
    """
    space = cast("RadialGrid | FreeGrid", plane.basis.space)
    admittance = np.real(_admittance_of(plane))
    weights = np.asarray(space.spectral_weights)
    columns = target_columns(profiles, space)
    samples = fourier.spectrum_to_internal(plane.samples, kind=plane.grid.kind)
    n_pol_source = samples.shape[1]
    # The field's projection onto each target channel's polarisation, per column.
    projected = np.einsum(
        "cp,jpw->cjw", jones[:, :n_pol_source].astype(complex), samples
    )
    rows = columns[mode_of]
    overlap_raw = np.einsum("j,cj,cjw->wc", weights, rows.conj(), projected)
    # The profiles are orthonormal over the whole plane, so their exact Gram is the
    # identity (times the Jones overlaps). It, and not the Gram of their transforms
    # truncated to the plane's window, is the least-squares matrix: the overlaps are
    # exact for a field the plane resolves, whatever of a profile lies beyond the
    # window, and then the orthogonal-residual identity holds in the continuum.
    exact = profiles.gram()[np.ix_(mode_of, mode_of)] * (jones @ jones.T)
    effective = profiles.effective_index[mode_of]
    root = np.sqrt(np.where(effective > 0, effective, 1.0))
    density = np.einsum("j,jpw->w", weights, np.abs(samples) ** 2)
    norm = _SCALE * index * density
    overlap = index[:, None] * math.sqrt(_SCALE) * overlap_raw / root.T
    gram = (
        index[:, None, None] * exact[None] / (root.T[:, :, None] * root.T[:, None, :])
    )
    native = plane.spectral_energy()
    fit = _Fit(overlap, norm, gram)
    occupied = _occupied(norm)
    # Nonpropagating content carries no energy and no coupling model.
    column_energy = weights[:, None] * np.sum(np.abs(samples) ** 2, axis=1)
    _refuse_nonpropagating(column_energy, admittance, occupied)
    fit.items.append(_spatial_angular(plane, column_energy, index, epsilon))
    # The overlaps are exact for a field the plane resolves: what the plane holds
    # near its spectral edge bounds what it may miss beyond it.
    edge = _spectral_edge_share(space, column_energy)
    analytic = plane.analytic
    domain = 0.0 if analytic is None else analytic.error
    fit.items.append(
        AdmissionItem(
            "numerical",
            edge + domain,
            None,
            True,
            "field",
            f"source content at the plane's spectral edge {edge:.1e}, "
            f"source domain/resolution {domain:.1e}",
        )
    )
    # The passivity form: C Q_A^-1 C^H = G^-1 X G^-1 with X weighted by 1/Re Y.
    live = admittance > 0.0
    inverse = np.where(live, 1.0 / np.where(live, admittance, 1.0), 0.0)
    cross = np.einsum("j,cj,dj,jw->wcd", weights, rows.conj(), rows, inverse)
    cross = cross * (jones @ jones.T)[None]
    fit.gain_form = (
        index[:, None, None] ** 2 * cross / (root.T[:, :, None] * root.T[:, None, :])
    )
    if profiles.family == "capillary":
        parameters = {"modes": _highest_order(profiles), "radius_ratio": 1.0}
        if _leaky_range(parameters):
            fit.leaky = _beam_leaky(
                plane, profiles, samples, (jones, mode_of), occupied=occupied
            )
    else:
        parameters = _beam_step_index_parameters(profiles)
    return fit, native, parameters


def _spectral_edge_share(
    space: RadialGrid | FreeGrid, column_energy: Float[np.ndarray, "n_columns n_omega"]
) -> float:
    """Return a spatial field's energy share in the outer fifth of its spectral window.

    - Returns: dimensionless; columns with a transverse wavenumber above 0.8 of the
      window's largest along an axis.
    """
    if isinstance(space, RadialGrid):
        k_r = np.asarray(space.k_r)
        outer = k_r > 0.8 * float(np.max(k_r))
    else:
        kx = np.abs(np.tile(space.k_x, space.n_y))
        ky = np.abs(np.repeat(space.k_y, space.n_x))
        outer = (kx > 0.8 * float(np.max(kx))) | (ky > 0.8 * float(np.max(ky)))
    total = float(np.sum(column_energy))
    return 0.0 if total == 0.0 else float(np.sum(column_energy[outer]) / total)


def _bin_like(plane: FieldPlane) -> Float[np.ndarray, " n_omega"]:
    """Return the plane's bin energy weights."""
    grid = plane.grid
    return fourier.energy_weights(grid.n_omega, grid.dt, kind=grid.kind)


def _modal_fit(
    plane: FieldPlane,
    source: ScalarModeBasis,
    profiles: ScalarModeBasis,
    *,
    jones: Float[np.ndarray, "n_channels 2"],
    mode_of: np.ndarray,
    index: Float[np.ndarray, " n_omega"],
    epsilon: float,
) -> tuple[_Fit, Float[np.ndarray, " n_omega"], dict[str, float]]:
    """Return the scalar fit of a modal plane's synthesised field onto target profiles.

    - Returns: the fit, the plane's native energy per bin (J) and the envelope's range
      parameters.
    """
    source_jones, source_mode = _channels(source, plane.samples.shape[1])
    overlap_matrix, gram_source, _, error = _profile_overlaps(source, profiles)
    pol = jones @ source_jones.T
    cross = overlap_matrix[np.ix_(mode_of, source_mode)] * pol
    k_source = gram_source[np.ix_(source_mode, source_mode)] * (
        source_jones @ source_jones.T
    )
    n_source = source.effective_index[source_mode]
    n_target = profiles.effective_index[mode_of]
    root_source = np.sqrt(np.where(n_source > 0, n_source, 1.0)).T
    root_target = np.sqrt(np.where(n_target > 0, n_target, 1.0)).T
    coefficients = (
        fourier.spectrum_to_internal(plane.samples, kind=plane.grid.kind)
        .reshape(-1, plane.grid.n_omega)
        .T
    )
    scaled = coefficients / root_source
    overlap = index[:, None] * np.einsum("cs,ws->wc", cross, scaled) / root_target
    norm = index * np.real(np.einsum("ws,st,wt->w", scaled.conj(), k_source, scaled))
    # The closed-form normalisation makes both profile sets orthonormal; their
    # quadrature Grams' departure from the identity is part of the numerical item.
    exact = profiles.gram()[np.ix_(mode_of, mode_of)] * (jones @ jones.T)
    gram = (
        index[:, None, None]
        * exact[None]
        / (root_target[:, :, None] * root_target[:, None, :])
    )
    fit = _Fit(overlap, norm, gram)
    fit.items.append(
        _modal_angular(
            source,
            jones=source_jones,
            mode_of=source_mode,
            scaled=scaled.T,
            norm=norm,
            index=index,
            plane=plane,
            epsilon=epsilon,
        )
    )
    # The quadrature error bounds overlap (field-amplitude) entries; as an energy
    # discrepancy it enters as 2 delta + delta^2 (section 4.7).
    fit.items.append(
        AdmissionItem(
            "numerical",
            2.0 * error + error**2,
            None,
            True,
            "map",
            f"profile overlap quadrature, amplitude error {error:.1e}",
        )
    )
    # Native source metric is the identity, so C Q_A^-1 C^H = G^-1 R R^H G^-1.
    cross_scaled = (
        index[:, None, None]
        * cross[None]
        / (root_target[:, :, None] * root_source[:, None, :])
    )
    fit.gain_form = np.einsum("wcs,wds->wcd", cross_scaled, cross_scaled.conj())
    parameters = {
        "modes": max(_highest_order(source), _highest_order(profiles)),
        "radius_ratio": source.radius / profiles.radius,
    }
    if profiles.family == "step_index":
        parameters.update(_step_index_parameters(source, profiles))
    elif _leaky_range(parameters):
        fit.leaky = _modal_leaky(
            plane,
            (source, profiles),
            scaled,
            (source_jones, source_mode),
            (jones, mode_of),
            occupied=_occupied(norm),
        )
    return fit, plane.spectral_energy(), parameters


_LEAKY_TOP = CAPILLARY_ENVELOPE.ranges["leaky"][1]
"""The largest delta the envelope covers; a bin beyond it is counted in full."""

_LEAKY_CHUNK = 128
"""Bins per block of the leaky-field discrepancy, which holds a few
``(n_bins, n_channels, n_basis)`` complex arrays at a time."""


def _leaky_range(parameters: Mapping[str, float]) -> bool:
    """Return whether a capillary pair's mode order and radius ratio lie in range.

    Outside them the envelope refuses the pair whatever its field, so the leaky-field
    evaluation, whose cost grows with the highest order, is not run.
    """
    ranges = CAPILLARY_ENVELOPE.ranges
    return all(
        ranges[name][0] <= parameters[name] <= ranges[name][1]
        for name in ("modes", "radius_ratio")
    )


def _beam_leaky(
    plane: FieldPlane,
    profiles: ScalarModeBasis,
    samples: Complex[np.ndarray, "n_columns n_pol n_omega"],
    channels: tuple[Float[np.ndarray, "n_channels 2"], np.ndarray],
    *,
    occupied: np.ndarray,
) -> Float[np.ndarray, " n_omega"]:
    """Return a beam's leaky-field launch discrepancy into capillary profiles.

    The beam's overlaps with the leaky profiles' Taylor terms are formed once on the
    plane; each bin's leaky overlap is their polynomial in its delta, the remainder
    bounded by Cauchy--Schwarz (:mod:`solprop.coupling._leaky`). Everything is in the
    plane's L2 measure, the incident power the beam's energy on the plane.

    - ``samples``: the plane's columns in the internal convention.
    - ``channels``: each channel's Jones vector and profile index.
    - Returns: dimensionless, zero off the occupied bins inside the leaky range
      (the bins beyond it are counted in full elsewhere).
    """
    jones, mode_of = channels
    space = cast("RadialGrid | FreeGrid", plane.basis.space)
    delta_all = cast("np.ndarray", profiles.leaky(plane.grid.omega))
    result = np.zeros(plane.grid.n_omega)
    live = np.flatnonzero(occupied & (delta_all > 0.0) & (delta_all <= _LEAKY_TOP))
    if live.size == 0:
        return result
    radius = profiles.radius
    u, profile_of = np.unique(profiles.u, return_inverse=True)
    count = _leaky.taylor_count(float(np.max(u) * np.max(delta_all[live])))
    n_pol = samples.shape[1]
    terms_all, energy_all = _taylor_overlaps(samples, space, live, (u, radius, count))
    projection = jones[:, :n_pol]
    exact = profiles.gram()[np.ix_(mode_of, mode_of)] * (jones @ jones.T)
    pairs = jones @ jones.T
    channel_profile = profile_of[mode_of]
    scalar_norm = np.sqrt(math.pi) * radius * np.abs(j1(u))
    powers = np.arange(count)
    for rows in np.array_split(np.arange(live.size), -(-live.size // _LEAKY_CHUNK)):
        block = live[rows]
        terms = terms_all[rows].reshape(block.size, n_pol, count, u.size)
        per_channel = np.einsum(
            "cp,wpnc->wcn", projection, terms[:, :, :, channel_profile]
        )
        energy = energy_all[rows]
        power = np.real(np.einsum("wpp->w", energy))
        channel_energy = np.real(
            np.einsum("cp,wpq,cq->wc", projection, energy, projection)
        )
        delta = delta_all[block]
        # The internal samples are the optics-convention field conjugated (times a
        # per-bin sign), and Marcatili's field is an optics-convention one:
        # <v_L, f> = conj(int v_L f_internal), v_L's own series in -i delta.
        series = (-1j * delta[:, None]) ** powers[None, :] / factorial(powers)
        leaky_norm = _leaky.leaky_norms(u, radius, delta)[:, channel_profile]
        scalar = np.conj(per_channel[:, :, 0]) / scalar_norm[channel_profile]
        leaky = np.conj(np.einsum("wcn,wn->wc", per_channel, series)) / np.sqrt(
            leaky_norm
        )
        # The series' remainder on the core, in L2, against the channel's field.
        tail = _leaky.taylor_tail(u[channel_profile][None, :] * delta[:, None], count)
        error = (
            tail
            * np.sqrt(math.pi)
            * radius
            * np.sqrt(np.maximum(channel_energy, 0.0) / leaky_norm)
        )
        wavenumbers = _leaky.leaky_wavenumbers(profiles.u, radius, delta)
        gram = _leaky.inner_products(wavenumbers, radius, wavenumbers, radius)
        result[block] = _leaky.launch_discrepancy(
            (scalar, np.broadcast_to(exact, (block.size, *exact.shape))),
            (leaky, gram[:, mode_of][:, :, mode_of] * pairs),
            power,
            error,
        )
    return result


_COLUMN_BLOCK = 1 << 22
"""Most complex values of a block of a plane's columns held at once, about 64 MiB:
the Taylor overlaps stream over a plane's columns in blocks of this size."""


def _taylor_overlaps(
    samples: Complex[np.ndarray, "n_columns n_pol n_omega"],
    space: RadialGrid | FreeGrid,
    live: np.ndarray,
    taylor: tuple[Float[np.ndarray, " n_modes"], float, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Return a plane's overlaps with the Taylor terms, and its energy, on given bins.

    Streamed over the plane's columns, so no array of the plane's size times the
    terms or the bins is ever formed: a 512 x 512 plane with 14 terms of 24 profiles
    would otherwise need gigabytes.

    - ``live``: the bins, indices into the frequency axis.
    - ``taylor``: the profiles' J0 zeros, the core radius in m and the term count.
    - Returns: ``int conj(column) f`` per bin, polarisation and term, shape
      ``(n_live, n_pol, n_terms)``, and the energy matrix ``sum_j w f_p^* f_q`` per
      bin, shape ``(n_live, n_pol, n_pol)``.
    """
    u, radius, count = taylor
    kappa, phase = _column_geometry(space)
    weights = np.asarray(space.spectral_weights)
    n_pol = samples.shape[1]
    terms = np.zeros((live.size, n_pol, count * u.size), dtype=np.complex128)
    energy = np.zeros((live.size, n_pol, n_pol), dtype=np.complex128)
    radii, weighted_profiles = _taylor_rule(
        u, radius, count, float(np.max(kappa, initial=0.0))
    )
    # The block bounds the kernel J0(kappa r), (n_nodes, step), as well as the
    # plane's columns and the transforms.
    widest = max(n_pol * live.size, count * u.size, radii.size)
    step = max(64, _COLUMN_BLOCK // widest)
    for start in range(0, kappa.size, step):
        cols = slice(start, start + step)
        factor = (
            weights[cols] if phase is None else weights[cols] * np.conj(phase[cols])
        )
        transforms = weighted_profiles @ j0(np.outer(radii, kappa[cols]))
        weighted = transforms * factor[None, :]
        field = samples[cols][:, :, live]
        terms += np.einsum("tj,jpw->wpt", weighted, field)
        energy += np.einsum("j,jpw,jqw->wpq", weights[cols], field.conj(), field)
    return terms, energy


def _taylor_rule(
    u: Float[np.ndarray, " n_modes"],
    radius: float,
    count: int,
    kappa_max: float,
) -> tuple[Float[np.ndarray, " n_nodes"], Float[np.ndarray, "n_terms n_nodes"]]:
    """Return the radial rule for the Hankel transforms of the Taylor terms.

    Gauss--Legendre on the core, where the terms are smooth; the rule resolves the
    profiles' and the kernel's oscillation up to `kappa_max` together and the terms'
    powers of x, with 64 nodes to spare. A term's transform at wavenumbers kappa is
    its row times ``j0(outer(radii, kappa))``, in m.

    - ``kappa_max``: the largest transverse wavenumber transformed, rad/m.
    - Returns: the nodes' radii, m, and the terms weighted by the rule's area
      element, m^2, term-major: term n of profile m is row ``n * n_modes + m``.
    """
    reach = float(np.max(u)) + kappa_max * radius
    nodes, rule = np.polynomial.legendre.leggauss(int(reach) + count + 64)
    x = 0.5 * (nodes + 1.0)
    area = 0.5 * rule * x * radius * radius
    profiles = _leaky.taylor_profiles(u, x, count).reshape(count * u.size, x.size)
    return x * radius, profiles * area[None, :]


def _modal_leaky(
    plane: FieldPlane,
    bases: tuple[ScalarModeBasis, ScalarModeBasis],
    scaled: Complex[np.ndarray, "n_omega n_source"],
    source_channels: tuple[Float[np.ndarray, "n_source 2"], np.ndarray],
    channels: tuple[Float[np.ndarray, "n_channels 2"], np.ndarray],
    *,
    occupied: np.ndarray,
) -> Float[np.ndarray, " n_omega"]:
    """Return a capillary exit's leaky-field launch discrepancy into capillary profiles.

    Exact: the source is a finite sum of profiles, so the field under either model
    and its overlaps are closed forms (:mod:`solprop.coupling._leaky`). The incident
    power is the exit's modal power, the same under both models: an exit into an
    identical capillary launches the same amplitudes, with no discrepancy.

    - ``bases``: the source's and the target's profiles.
    - ``scaled``: each source channel's coefficient of its unit scalar profile.
    - Returns: dimensionless, zero off the occupied bins inside the leaky range.
    """
    source, target = bases
    source_jones, source_mode = source_channels
    jones, mode_of = channels
    omega = plane.grid.omega
    delta_t = cast("np.ndarray", target.leaky(omega))
    delta_s = cast("np.ndarray", source.leaky(omega))
    result = np.zeros(plane.grid.n_omega)
    larger = np.maximum(delta_t, delta_s)
    live = np.flatnonzero(occupied & (larger > 0.0) & (larger <= _LEAKY_TOP))
    if live.size == 0:
        return result
    a_t, a_s = target.radius, source.radius
    pairs = jones @ jones.T
    picks = np.ix_(mode_of, mode_of)
    for block in np.array_split(live, -(-live.size // _LEAKY_CHUNK)):
        n = block.size
        # Each polarisation's coefficients on the source's unit profiles, in the
        # optics convention of Marcatili's field: the internal ones conjugated (the
        # per-bin sign is common to every overlap of a bin).
        amplitudes = np.zeros((n, 2, source.n_modes), dtype=np.complex128)
        for channel, profile in enumerate(source_mode):
            amplitudes[:, :, profile] += (
                np.conj(scaled[block, channel])[:, None]
                * source_jones[channel][None, :]
            )
        power = np.sum(np.abs(amplitudes) ** 2, axis=(1, 2))
        models = []
        for d_t, d_s in ((np.zeros(n), np.zeros(n)), (delta_t[block], delta_s[block])):
            p_t = _leaky.leaky_wavenumbers(target.u, a_t, d_t)
            p_s = _leaky.leaky_wavenumbers(source.u, a_s, d_s)
            cross = _leaky.inner_products(p_t, a_t, p_s, a_s)
            target_gram = _leaky.inner_products(p_t, a_t, p_t, a_t)
            projected = np.einsum("wmj,wpj->wpm", cross, amplitudes)
            overlap = np.einsum("cp,wpc->wc", jones, projected[:, :, mode_of])
            models.append((overlap, target_gram[:, picks[0], picks[1]] * pairs))
        result[block] = _leaky.launch_discrepancy(
            models[0], models[1], power, np.zeros(models[0][0].shape)
        )
    return result


def _profile_overlaps(
    source: ScalarModeBasis, target: ScalarModeBasis
) -> tuple[
    Float[np.ndarray, "n_target n_source"],
    Float[np.ndarray, "n_source n_source"],
    Float[np.ndarray, "n_target n_target"],
    float,
]:
    """Return the profiles' overlaps on a composite rule, with its error estimate.

    The rule breaks at both core radii and extends to where both sets are
    negligible; panels hold at most a quarter period of the most oscillatory
    profile. The same overlaps on the rule refined by halving every panel bound the
    quadrature error, together with each Gram's departure from the identity the
    profiles' closed-form normalisation fixes.

    - Returns: the target-by-source overlaps, both Grams and the error estimate.
    """
    radii = (source.radius, target.radius)
    outer = max(source.outer(), target.outer())
    wavenumber = max(
        float(np.max(source.u)) / source.radius, float(np.max(target.u)) / target.radius
    )
    panel = 0.5 * math.pi / wavenumber

    def overlaps(step: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return the three overlap matrices on a rule of the given panel length.

        - ``step``: largest panel length, m.
        - Returns: Target-by-source overlaps and the two Grams.
        """
        r, w = radial_rule(radii, outer, panel=step)
        vs = source.values(r)
        vt = target.values(r)
        return (vt * w) @ vs.T, (vs * w) @ vs.T, (vt * w) @ vt.T

    cross, gram_source, gram_target = overlaps(panel)
    fine = overlaps(0.5 * panel)
    error = max(
        float(np.max(np.abs(a - b)))
        for a, b in zip((cross, gram_source, gram_target), fine, strict=True)
    )
    error = max(
        error,
        float(np.max(np.abs(gram_source - source.gram()))),
        float(np.max(np.abs(gram_target - target.gram()))),
    )
    return cross, gram_source, gram_target, error


def _step_index_parameters(
    source: ScalarModeBasis, target: ScalarModeBasis
) -> dict[str, float]:
    """Return a step-index pair's envelope parameters at each profile wavelength.

    - Returns: ``v_source`` and ``v_target``: each fibre's V at its profile wavelength,
      from its LP01 U and W.
    """
    return {
        "v_source": float(math.hypot(source.u[0], source.w[0])),
        "v_target": float(math.hypot(target.u[0], target.w[0])),
    }


def _beam_step_index_parameters(profiles: ScalarModeBasis) -> dict[str, float]:
    """Return a beam-into-fibre pair's envelope parameters at the profile wavelength.

    - Returns: ``v_target``: the fibre's V from its LP01 U and W; ``modes``: the highest
      LP0m radial order (two polarisations of one profile count once).
    """
    return {
        "v_target": float(math.hypot(profiles.u[0], profiles.w[0])),
        "modes": _highest_order(profiles),
    }


def _target_metric(
    profiles: ScalarModeBasis,
    mode_of: np.ndarray,
    index: Float[np.ndarray, " n_omega"],
    occupied: np.ndarray,
    epsilon: float,
) -> AdmissionItem:
    r"""Return the relative defect between the exact G and the target's native Q.

    The profiles are orthonormal, so in true-power coordinates
    :math:`G = \operatorname{diag}(n_{\rm ref}/\operatorname{Re}n_{\rm eff})` and
    ``Q`` is the identity: the whitened eigenvalues are the ratios.
    """
    effective = profiles.effective_index[mode_of][:, occupied]
    if effective.size == 0:
        value = 0.0
    else:
        value = float(np.max(np.abs(index[occupied][None, :] / effective - 1.0)))
    return AdmissionItem(
        "target metric",
        value,
        epsilon / 8.0,
        True,
        "map",
        "G (n_ref/Re n_eff) against the native identity",
    )


def _target_angular_scalar(  # noqa: PLR0917 - called positionally
    profiles: ScalarModeBasis,
    channels: tuple[np.ndarray, np.ndarray],
    index: Float[np.ndarray, " n_omega"],
    port: InputPort,
    occupied: np.ndarray,
    epsilon: float,
) -> AdmissionItem:
    """Return the retained target subspace's angular defect, its worst unit field.

    - ``channels``: each channel's Jones vector and mode (:func:`_channels`).
    - Returns: ``angular`` of the target subspace: the largest eigenvalue of ``(1 - cos
      theta*) K + (1 - (1 - cos theta*)) T`` against the channel Gram ``K``, with T the
      tail Gram.
    """
    jones, mode_of = channels
    polarisation = jones @ jones.T
    gram = profiles.gram()[np.ix_(mode_of, mode_of)] * polarisation
    star = _kappa_star(index, port.grid.omega, epsilon)
    worst = 0.0
    for k in np.flatnonzero(occupied):
        cone = profiles.cone_gram(float(star[k]))[np.ix_(mode_of, mode_of)]
        tail = gram - cone * polarisation
        defect = (epsilon / 8.0) * gram + (1.0 - epsilon / 8.0) * tail
        worst = max(worst, _whitened_extremes(defect, gram)[1])
    return AdmissionItem(
        "angular",
        worst if np.any(occupied) else 0.0,
        None,
        True,
        "map",
        "retained target subspace: cone-rule allocation (1 - cos theta*) = "
        "model_error/8 of the cone, not a measured defect, plus the tail",
    )


def _source_metric_item(
    incident: Float[np.ndarray, " n_omega"],
    native: Float[np.ndarray, " n_omega"],
    epsilon: float,
) -> AdmissionItem:
    """Return the relative defect between the common measure and the source's own.

    For a spatial plane the native measure is the exact axial flux: against ``M0`` it
    weighs an s wave by ``cos(theta)`` and a p wave by ``1 / cos(theta)``. The defect is
    taken per bin, so where a beam holds both, as a round one does, the two cancel to
    leading order, and what it bounds is the energy and not the angles, which the
    angular item bounds.

    - ``incident``: the incident energy per bin in the common measure, J.
    - ``native``: the plane's energy per bin in its native metric, J.
    """
    total = float(np.sum(native))
    value = 0.0 if total == 0.0 else float(np.sum(np.abs(incident - native)) / total)
    return AdmissionItem(
        "source metric",
        value,
        epsilon / 8.0,
        True,
        "field",
        "common measure M0 against the plane's native metric",
    )


def _leaky_parameters(
    profiles: ScalarModeBasis,
    plane: FieldPlane,
    incident: Float[np.ndarray, " n_omega"],
    discrepancy: Float[np.ndarray, " n_omega"],
) -> dict[str, float]:
    r"""Return a capillary pair's leaky-field parameters and its field's discrepancy.

    At each bin the larger :math:`\delta = |\nu_n|c/(\omega a)` of the target and a
    capillary source. ``leaky`` is its mean weighted by the incident energy, as the
    other per-bin items are. ``field`` is the leaky-field discrepancy evaluated for
    this field, weighted the same way over the bins inside the range;
    ``uncovered`` is the incident energy share of the bins beyond it, which the
    envelope does not bound and the item counts in full.

    - ``incident``: incident energy per bin, J.
    - ``discrepancy``: the field's leaky-field discrepancy per bin.
    - Returns: ``leaky``, ``field`` and ``uncovered``, dimensionless.
    """
    omega = plane.grid.omega
    delta = cast("np.ndarray", profiles.leaky(omega))
    source = None if plane.profiles is None else plane.profiles.leaky(omega)
    if source is not None:
        delta = np.maximum(delta, source)
    beyond = delta > CAPILLARY_ENVELOPE.ranges["leaky"][1]
    return {
        "leaky": _weighted(delta, incident),
        "field": _weighted(np.where(beyond, 0.0, discrepancy), incident),
        "uncovered": _weighted(beyond.astype(float), incident),
    }


def _uncovered_v_share(
    fibres: Mapping[str, ScalarModeBasis],
    envelope: PairEnvelope,
    omega: Float[np.ndarray, " n_omega"],
    incident: Float[np.ndarray, " n_omega"],
) -> float:
    r"""Return the incident share of bins where a fibre's V leaves the range.

    The profiles are frozen at the profile wavelength, which the envelope's range
    must contain, but the vector physics it bounds depends on the actual
    :math:`V(\omega) = (\omega a/c)\sqrt{n_{\rm core}^2 - n_{\rm clad}^2}` at
    each bin. A bin where any fibre's V is outside the range is not bounded by
    the envelope, so its share of the incident energy is counted in full.

    - ``fibres``: each fibre's LP set, with its core and cladding indices, by the name
      of its V range in `envelope` (``v_source``, ``v_target``).
    - ``omega``: absolute angular frequency of each bin, rad/s.
    - ``incident``: incident energy per bin, J.
    """
    beyond = np.zeros(omega.shape, bool)
    for name, basis in fibres.items():
        core = cast("np.ndarray", basis.core_index)
        cladding = cast("np.ndarray", basis.cladding_index)
        aperture = np.sqrt(np.maximum(core**2 - cladding**2, 0.0))
        v = omega * basis.radius * aperture / C
        low, high = envelope.ranges[name]
        beyond |= (incident > 0.0) & ((v < low) | (v > high))
    return _weighted(beyond.astype(float), incident)


def _contrast_items(  # noqa: PLR0917 - called positionally
    profiles: ScalarModeBasis,
    plane: FieldPlane,
    index: Float[np.ndarray, " n_omega"],
    occupied: np.ndarray,
    epsilon: float,
    parameters: dict[str, float],
) -> list[AdmissionItem]:
    r"""Return the contrast screen and the pair envelope of a scalar coupling.

    A capillary wall is not a weakly guiding dielectric, so the screen does not
    apply there; a step-index pair is screened by
    :math:`\Delta \le \epsilon_m/8` over both fibres' regions (the target's alone
    for an incident beam), unless its recorded envelope covers it. Every pair needs
    its envelope to cover it: the capillary one, the fibre-pair one, or for a beam
    into a fibre :data:`~solprop.coupling.envelopes.STEP_INDEX_BEAM_ENVELOPE`.
    """
    envelope: PairEnvelope | FieldEnvelope = CAPILLARY_ENVELOPE
    if profiles.family == "step_index":
        envelope = (
            STEP_INDEX_ENVELOPE if plane.kind == "modal" else STEP_INDEX_BEAM_ENVELOPE
        )
    if profiles.family == "capillary":
        screen = AdmissionItem(
            "contrast",
            None,
            None,
            False,
            "model",
            "not applied: a capillary wall is not a weakly guiding dielectric",
        )
    else:
        contrast = 0.0
        # A step-index modal source is a fibre with its own profiles; a beam's
        # medium is measured by the source-metric item instead.
        fibres = (
            (profiles, cast("ScalarModeBasis", plane.profiles))
            if plane.kind == "modal"
            else (profiles,)
        )
        for one in fibres:
            for values in (one.core_index, one.cladding_index):
                values = cast("np.ndarray", values)
                ratio = np.abs(values[occupied] ** 2 - index[occupied] ** 2) / (
                    2.0 * index[occupied] ** 2
                )
                contrast = max(contrast, float(np.max(ratio)) if ratio.size else 0.0)
        parameters["contrast"] = contrast
        within = contrast <= epsilon / 8.0
        screen = AdmissionItem(
            "contrast",
            contrast,
            None if not within else epsilon / 8.0,
            False,
            "model",
            "weak-guidance screen Delta"
            + ("" if within else f" > model_error/8, replaced by {envelope.identity}"),
        )
    uncovered = parameters.get("uncovered", 0.0)
    outside = envelope.covers(parameters)
    if outside is not None:
        msg = (
            f"scalar_paraxial is not qualified for this {profiles.family} pair: "
            f"{outside}"
        )
        raise CouplingError(msg)
    return [
        screen,
        AdmissionItem(
            "envelope",
            envelope.allowance(parameters) + uncovered,
            None,
            True,
            "field" if isinstance(envelope, FieldEnvelope) else "model",
            envelope.identity
            + (
                f", plus the {uncovered:.1e} incident share outside its range"
                if uncovered > 0.0
                else ""
            ),
        ),
    ]


def _scalar_gain(fit: _Fit, occupied: np.ndarray) -> float:
    """Return the largest apparent gain of a scalar fit's map over occupied bins.

    The largest whitened squared singular value of ``C = G^-1 S^H M`` from the
    source's native coordinates to the target's, ``C Q_A^-1 C^H`` against ``Q_B``
    (the identity), minus one.

    - Returns: dimensionless; negative for a strictly contracting map.
    """
    form = cast("np.ndarray", fit.gain_form)
    gain = -1.0
    for k in np.flatnonzero(occupied):
        inverse = np.linalg.inv(fit.gram[k])
        whitened = inverse @ form[k] @ inverse.conj().T
        largest = float(np.linalg.eigvalsh(0.5 * (whitened + whitened.conj().T))[-1])
        gain = max(gain, largest - 1.0)
    return gain


@dataclass(frozen=True, eq=False)
class _Source:
    """How a plane's coordinates make a field at a general guide's nodes.

    Attributes
    ----------
    transfer : collections.abc.Callable
        ``transfer(k)``: the internal-convention transverse field at the nodes per
        unit source coordinate at bin k, shape ``(n_nodes, 2, n_source)``.
    coordinates : numpy.ndarray
        Internal-convention source coordinates, shape ``(n_source, n_omega)``.
    native : numpy.ndarray
        Each coordinate's native metric weight, J per squared coordinate before the
        bin weight, shape ``(n_source, n_omega)``.
    norm : numpy.ndarray
        The incident norm in the common measure per bin, before the bin weight.
    items : tuple of AdmissionItem
        The source's admission items.
    """

    transfer: Callable[[int], np.ndarray]
    coordinates: np.ndarray
    native: np.ndarray
    norm: np.ndarray
    items: tuple[AdmissionItem, ...]


def _vector_paraxial(
    plane: FieldPlane, port: InputPort, model: CouplingModel
) -> tuple[Complex[np.ndarray, "n_modes n_pol n_omega"], CouplingReport]:
    r"""Recover a beam's coordinates in a general guide with the flux pairing F.

    The incident E is the plane's field at the port's nodes (a spatial plane's
    spectral interpolant, zero beyond its window, or an ordinary modal plane's
    synthesis from its profiles); its H is the forward closure
    :math:`H_t = Y_0\hat z\times E_t`. Then :math:`a = F^{-1}B`. Everything is formed
    in the internal convention, where the port's tables live, and the launch is
    converted to the optics convention at the end.

    - Returns: the target samples and the report.
    """
    if (
        port.route != "general_modal"
        or port.reference is None
        or port.reference_index is None
    ):
        msg = (
            "vector_paraxial couples into a general modal guide that carries its E/H "
            "at fixed nodes; this port does not"
        )
        raise CouplingError(msg)
    epsilon = cast("float", model.model_error)
    index = np.asarray(port.reference_index)
    # The reference is in the internal convention the formulas below are written in.
    weights = port.reference.weights
    electric = port.reference.electric
    magnetic = port.reference.magnetic
    admittance = index * EPS0 * C
    source = _vector_source(plane, port, index, epsilon)
    occupied = _occupied(source.norm)
    amplitudes, gain, metric_defect = _vector_coordinates(
        source, port, admittance, occupied
    )
    samples = fourier.spectrum_to_optics(amplitudes, kind=port.grid.kind)[:, None, :]
    contrast_values = (
        np.zeros(0) if port.contrast is None else np.asarray(port.contrast)[occupied]
    )
    probes = _probe_bins(occupied, source.norm, port.channel_mask)
    incident = _bin_weights(port) * source.norm
    items = [
        *source.items,
        AdmissionItem(
            "target metric",
            metric_defect,
            epsilon / 8.0,
            True,
            "map",
            "F at the port's nodes against the native Q",
        ),
        AdmissionItem(
            "contrast",
            float(np.max(contrast_values)) if contrast_values.size else 0.0,
            epsilon / 8.0,
            False,
            "model",
            "weak-guidance screen Delta over the guide's regions",
        ),
        _closure_item(
            electric, magnetic, weights, admittance, probes, epsilon, port.present
        ),
        _target_angular_vector(electric, weights, port, index, probes, epsilon),
        _vector_envelope_item(port, incident),
    ]
    items.append(_gain_item(gain, items, "field"))
    return samples, _report(
        plane,
        port,
        model,
        index=index,
        incident=incident,
        launched=port.metric.spectral_energy(samples, port.grid),
        captured=None,
        captured_reason=(
            "vector_paraxial recovers coordinates with the flux pairing F; F and the "
            "incident measure M0 are not one positive metric, so no orthogonal "
            "remainder is a physical loss (section 4.3)"
        ),
        items=tuple(items),
    )


def _vector_envelope_item(
    port: InputPort, incident: Float[np.ndarray, " n_omega"]
) -> AdmissionItem:
    r"""Return the vector model's recorded facet envelope item, or refuse the guide.

    Only a :class:`~solprop.modes.stepindex_vector.StepIndexProvider` guide has a
    recorded envelope (:data:`~solprop.coupling.envelopes.VECTOR_STEP_INDEX_ENVELOPE`);
    its port carries the guide's normalised frequency. Its parameters are the contrast,
    V and squared contrast weighted by the incident energy, as the other per-bin
    items are: the allowance is linear in the squared contrast, so the weighted
    mean bounds the whole field over the bins inside the range. Bins whose contrast
    or V leave the range are not bounded, and their incident share is counted in
    full. Any other general guide (a graded index) keeps an uncounted item without
    a value: its omitted facet reflection is bounded only by the contrast screen
    and the closure.

    - ``incident``: incident energy per bin, J.
    """
    if port.normalised_frequency is None:
        return AdmissionItem(
            "envelope",
            None,
            None,
            False,
            "model",
            "no recorded pair envelope for this provider (only a step-index guide "
            "has one): omitted facet reflection is bounded only by the contrast "
            "screen and the closure",
        )
    envelope = VECTOR_STEP_INDEX_ENVELOPE
    frequency = np.asarray(port.normalised_frequency)
    # A step-index port carries its contrast beside its frequency.
    contrast = np.asarray(port.contrast)
    parameters = {
        "contrast": _weighted(contrast, incident),
        "v": _weighted(frequency, incident),
        "contrast_squared": _weighted(contrast**2, incident),
    }
    if float(np.sum(incident)) > 0.0:
        outside = envelope.covers(parameters)
        if outside is not None:
            msg = (
                f"vector_paraxial is not qualified for this step-index guide: {outside}"
            )
            raise CouplingError(msg)
    low, high = envelope.ranges["v"]
    beyond = (
        (contrast > envelope.ranges["contrast"][1])
        | (frequency < low)
        | (frequency > high)
    )
    uncovered = _weighted(beyond.astype(float), incident)
    return AdmissionItem(
        "envelope",
        envelope.allowance(parameters) + uncovered,
        None,
        True,
        "model",
        envelope.identity
        + (
            f", plus the {uncovered:.1e} incident share outside its range"
            if uncovered > 0.0
            else ""
        ),
    )


def _vector_coordinates(
    source: _Source,
    port: InputPort,
    admittance: Float[np.ndarray, " n_omega"],
    occupied: np.ndarray,
) -> tuple[Complex[np.ndarray, "n_modes n_omega"], float, float]:
    r"""Return the recovered coordinates, the map's apparent gain and F's defect.

    At each occupied bin :math:`a = F^{-1}B` with
    :math:`B_m = \frac14\sum_q w_q[\mathbf E\times\mathbf h_m^* +
    \mathbf e_m^*\times Y_0\hat z\times\mathbf E]_z`, and the whitened certificate
    of ``C = F^-1 L`` (``L`` the pairing per unit source coordinate) against the
    native metrics.

    - Returns: Internal-convention amplitudes, shape ``(n_modes, n_omega)``; the largest
      apparent gain; the largest whitened defect of F against the native Q.
    """
    reference = port.reference
    assert reference is not None
    weights = reference.weights
    electric = reference.electric
    magnetic = reference.magnetic
    n_modes = port.shape[0]
    flux = _flux_matrix(electric, magnetic, weights)
    target_q = _metric_matrices(port.metric, n_modes, port.grid.n_omega)
    amplitudes = np.zeros((n_modes, port.grid.n_omega), dtype=np.complex128)
    gain = 0.0
    metric_defect = 0.0
    for k in np.flatnonzero(occupied):
        # The channels present at the bin (SEP 55): the pairing and F are formed on
        # them alone, and an absent channel's amplitude stays zero.
        present = port.present(int(k))
        block = np.ix_(present, present)
        # The bracket of B for a unit transverse field along x (last index 0) or y.
        hx, hy = magnetic[:, 0, present, k], magnetic[:, 1, present, k]
        ex, ey = electric[:, 0, present, k], electric[:, 1, present, k]
        bracket = np.stack(
            (
                hy.conj() + admittance[k] * ex.conj(),
                -hx.conj() + admittance[k] * ey.conj(),
            ),
            axis=2,
        )
        pairing = 0.25 * np.einsum(
            "q,qmp,qps->ms", weights, bracket, source.transfer(int(k))
        )
        amplitudes[present, k] = np.linalg.solve(
            flux[k][block], pairing @ source.coordinates[:, k]
        )
        # The certificate covers the coordinates this field occupies: a column the
        # guide's node rule cannot resolve has an aliased pairing, and a field with
        # nothing in it is not mapped through it (section 4.6, a single field's
        # certificate is labelled as such).
        energy = source.native[:, k] * np.abs(source.coordinates[:, k]) ** 2
        live = (source.native[:, k] > 0.0) & (
            energy > _OCCUPIED * float(np.max(energy))
        )
        mapped = np.linalg.solve(flux[k][block], pairing[:, live])
        form = (mapped / source.native[live, k][None, :]) @ mapped.conj().T
        native_q = np.conj(target_q[k][block])
        gain = max(gain, _whitened_extremes(form, native_q)[1] - 1.0)
        low, high = _whitened_extremes(flux[k][block], native_q)
        metric_defect = max(metric_defect, abs(low - 1.0), abs(high - 1.0))
    return amplitudes, gain, metric_defect


def _gain_item(
    gain: float, items: list[AdmissionItem], scope: ItemScope = "map"
) -> AdmissionItem:
    """Return the passivity item of a map's apparent gain, or refuse it.

    Its excess over one is rounding below :data:`PASSIVITY_ROUNDING`, a model
    defect within the model's own metric, angular and closure items, and refused
    beyond them. It is never rescaled or clipped.
    """
    allowance = sum(
        item.value
        for item in items
        if item.value is not None
        and item.name in ("target metric", "source metric", "angular", "closure")
    )
    if gain <= PASSIVITY_ROUNDING:
        return AdmissionItem("passivity", 0.0, None, True, scope, "passive to rounding")
    if gain > allowance:
        msg = (
            f"the coupling map has an apparent gain {gain:.3e}, beyond the model's "
            f"own defects {allowance:.3e}: refine the planes or refuse the pair"
        )
        raise CouplingError(msg)
    return AdmissionItem(
        "passivity",
        gain,
        None,
        True,
        scope,
        "apparent gain within the model's defects, reported as a model defect",
    )


def _vector_source(
    plane: FieldPlane,
    port: InputPort,
    index: Float[np.ndarray, " n_omega"],
    epsilon: float,
) -> _Source:
    """Return how a plane's coordinates make a field at a port's nodes."""
    assert port.reference is not None
    nodes = port.reference.node_xy
    if plane.kind in ("radial", "cartesian"):
        return _spatial_source(plane, nodes, index, epsilon)
    if plane.kind == "modal" and plane.profiles is not None:
        return _modal_source(plane, nodes, index, epsilon)
    msg = (
        f"vector_paraxial takes a radial or Cartesian plane, or an ordinary modal "
        f"plane with its profiles, not a {plane.kind} plane"
        + (
            " without profiles, which regrid keeps only where they cover its light on "
            "the same time samples"
            if plane.kind == "modal"
            else ""
        )
    )
    raise CouplingError(msg)


def _spatial_angular(
    plane: FieldPlane,
    column_energy: Float[np.ndarray, "n_columns n_omega"],
    index: Float[np.ndarray, " n_omega"],
    epsilon: float,
) -> AdmissionItem:
    """Return a spatial plane's angular defect, energy-weighted (section 4.6)."""
    space = cast("RadialGrid | FreeGrid", plane.basis.space)
    kappa = np.sqrt(
        np.asarray(space.k_r) ** 2
        if isinstance(space, RadialGrid)
        else np.asarray(space.kperp_sq)
    )
    star = _kappa_star(index, plane.grid.omega, epsilon)
    tail = kappa[:, None] > star[None, :]
    density = np.sum(column_energy, axis=0)
    defect = (epsilon / 8.0) * np.sum(np.where(tail, 0.0, column_energy), axis=0)
    defect += np.sum(np.where(tail, column_energy, 0.0), axis=0)
    relative = np.where(density > 0, defect / np.where(density > 0, density, 1.0), 0.0)
    return AdmissionItem(
        "angular",
        _weighted(relative, density * _bin_like(plane)),
        None,
        True,
        "field",
        "incident field: cone-rule allocation (1 - cos theta*) = model_error/8 "
        "of the cone, not a measured defect, plus the tail",
    )


def _refuse_nonpropagating(
    column_energy: Float[np.ndarray, "n_columns n_omega"],
    admittance: Float[np.ndarray, "n_columns n_omega"],
    occupied: np.ndarray,
) -> None:
    """Refuse a plane with more than rounding in nonpropagating columns."""
    dead = (admittance <= 0.0) & occupied[None, :]
    total = float(np.sum(column_energy[:, occupied]))
    share = 0.0 if total == 0.0 else float(np.sum(column_energy[dead])) / total
    if share > 1e-12:
        msg = (
            f"the plane puts {share:.3e} of its field norm in columns that do not "
            "propagate: remove that content with its own report before coupling"
        )
        raise CouplingError(msg)


def _spatial_source(
    plane: FieldPlane,
    nodes: Float[np.ndarray, "n_nodes 2"],
    index: Float[np.ndarray, " n_omega"],
    epsilon: float,
) -> _Source:
    """Return a radial or Cartesian plane's field map at a guide's nodes.

    - ``nodes``: the guide's nodes, m.
    """
    grid = plane.grid
    space = cast("RadialGrid | FreeGrid", plane.basis.space)
    inside = np.hypot(nodes[:, 0], nodes[:, 1]) <= _window(space)
    samples = fourier.spectrum_to_internal(plane.samples, kind=grid.kind)
    n_columns, n_pol = samples.shape[:2]
    spectral = np.asarray(space.spectral_weights)
    admittance = np.real(_admittance_of(plane))
    column_energy = spectral[:, None] * np.sum(np.abs(samples) ** 2, axis=1)
    norm = _SCALE * index * np.sum(column_energy, axis=0)
    _refuse_nonpropagating(column_energy, admittance, _occupied(norm))
    functions = _column_functions(space, nodes, inside)
    cache = np.zeros((nodes.shape[0], 2, n_columns * n_pol), dtype=np.complex128)
    for p in range(n_pol):
        cache[:, p, p::n_pol] = functions
    analytic = plane.analytic
    domain = 0.0 if analytic is None else analytic.error
    edge = _window_edge_share(space, samples, inside)
    items = (
        _spatial_angular(plane, column_energy, index, epsilon),
        AdmissionItem(
            "numerical",
            domain + edge,
            None,
            True,
            "field",
            f"source domain/resolution {domain:.1e}, field beyond the window "
            f"{edge:.1e}",
        ),
        _source_metric_item(_bin_like(plane) * norm, plane.spectral_energy(), epsilon),
    )
    return _Source(
        lambda _bin: cache,
        samples.reshape(n_columns * n_pol, grid.n_omega),
        np.repeat(_SCALE * spectral[:, None] * admittance, n_pol, axis=0),
        norm,
        items,
    )


def _modal_source(
    plane: FieldPlane,
    nodes: Float[np.ndarray, "n_nodes 2"],
    index: Float[np.ndarray, " n_omega"],
    epsilon: float,
) -> _Source:
    """Return an ordinary modal plane's synthesised field map at a guide's nodes.

    - ``nodes``: the guide's nodes, m.
    """
    grid = plane.grid
    source = cast("ScalarModeBasis", plane.profiles)
    jones, mode_of = _channels(source, plane.samples.shape[1])
    values = source.values(np.hypot(nodes[:, 0], nodes[:, 1]))[mode_of]
    effective = source.effective_index[mode_of]
    root = np.sqrt(np.where(effective > 0, effective, 1.0))
    coordinates = fourier.spectrum_to_internal(plane.samples, kind=grid.kind).reshape(
        -1, grid.n_omega
    )

    def transfer(k: int) -> np.ndarray:
        """Return the field at the nodes per unit true-power coefficient.

        - Returns: shape ``(n_nodes, 2, n_channels)``, V/m per √W.
        """
        scale = np.sqrt(2.0 / (EPS0 * C)) / root[:, k]
        return values.T[:, None, :] * (jones.T * scale[None, :])[None, :, :]

    scaled = coordinates / root
    norm = index * np.sum(np.abs(scaled) ** 2, axis=0)
    bins = _bin_like(plane)
    items = (
        _modal_angular(
            source,
            jones=jones,
            mode_of=mode_of,
            scaled=scaled,
            norm=norm,
            index=index,
            plane=plane,
            epsilon=epsilon,
        ),
        _source_metric_item(bins * norm, plane.spectral_energy(), epsilon),
    )
    return _Source(transfer, coordinates, np.ones(coordinates.shape), norm, items)


def _modal_angular(
    source: ScalarModeBasis,
    *,
    jones: Float[np.ndarray, "n_channels 2"],
    mode_of: np.ndarray,
    scaled: Complex[np.ndarray, "n_channels n_omega"],
    norm: Float[np.ndarray, " n_omega"],
    index: Float[np.ndarray, " n_omega"],
    plane: FieldPlane,
    epsilon: float,
) -> AdmissionItem:
    """Return a modal source field's angular defect, energy-weighted.

    - ``scaled``: the vacuum-normalised source amplitudes ``b / sqrt(Re n_eff)``.
    """
    star = _kappa_star(index, plane.grid.omega, epsilon)
    defect = np.zeros(plane.grid.n_omega)
    for k in np.flatnonzero(_occupied(norm)):
        tail = source.gram() - source.cone_gram(float(star[k]))
        tail_c = tail[np.ix_(mode_of, mode_of)] * (jones @ jones.T)
        tail_energy = index[k] * float(
            np.real(scaled[:, k].conj() @ tail_c @ scaled[:, k])
        )
        defect[k] = (epsilon / 8.0) * (norm[k] - tail_energy) + tail_energy
    relative = np.where(norm > 0, defect / np.where(norm > 0, norm, 1.0), 0.0)
    return AdmissionItem(
        "angular",
        _weighted(relative, norm * _bin_like(plane)),
        None,
        True,
        "field",
        "incident field: cone-rule allocation (1 - cos theta*) = model_error/8 "
        "of the cone, not a measured defect, plus the tail",
    )


def _window(space: RadialGrid | FreeGrid) -> float:
    """Return the radius inside which a spatial plane's interpolant is its field, m."""
    if isinstance(space, RadialGrid):
        return float(space.hankel.radius)
    return float(min(np.max(np.abs(space.x)), np.max(np.abs(space.y))))


def _column_functions(
    space: RadialGrid | FreeGrid,
    nodes: Float[np.ndarray, "n_nodes 2"],
    inside: np.ndarray,
) -> Complex[np.ndarray, "n_nodes n_columns"]:
    """Return each column's internal-convention field at given nodes, per unit sample.

    On a radial grid the inverse Hankel series
    ``f(r) = sum_j w_j H_j J0(k_j r) / (2 pi)``; on a Cartesian grid the inverse
    DFT's trigonometric interpolant ``f(x) = sum_j S_j exp(i k_j (x - x0)) / N``.
    Zero at nodes outside the window.

    - ``nodes``: node positions ``(x, y)``, m, shape ``(n_nodes, 2)``.
    """
    if isinstance(space, RadialGrid):
        radius = np.hypot(nodes[:, 0], nodes[:, 1])
        values = (
            np.asarray(space.spectral_weights)[None, :]
            * j0(np.outer(radius, space.k_r))
            / (2.0 * np.pi)
        )
        return np.where(inside[:, None], values, 0.0).astype(np.complex128)
    kx = np.tile(space.k_x, space.n_y)
    ky = np.repeat(space.k_y, space.n_x)
    phase = np.exp(
        1j
        * (
            np.outer(nodes[:, 0] - space.x[0], kx)
            + np.outer(nodes[:, 1] - space.y[0], ky)
        )
    ) / (space.n_x * space.n_y)
    return np.where(inside[:, None], phase, 0.0)


def _window_edge_share(
    space: RadialGrid | FreeGrid,
    samples: Complex[np.ndarray, "n_columns n_pol n_omega"],
    inside: np.ndarray,
) -> float:
    """Return a bound on the share of the field the port's nodes miss beyond the window.

    Zero when every node lies inside the window; otherwise the plane's energy
    share in the outer tenth of its window, which bounds the tail the zero
    exterior discards to leading order.

    - ``samples``: Internal-convention columns.
    """
    if np.all(inside):
        return 0.0
    if isinstance(space, RadialGrid):
        nodal = space.hankel.inverse(np.moveaxis(samples, 0, -1))
        weights = np.asarray(space.radial_weights)
        radius = np.asarray(space.r)
        energy = np.sum(np.abs(nodal) ** 2, axis=(0, 1)) * weights
        outer = radius > 0.9 * _window(space)
    else:
        shaped = samples.reshape(space.n_y, space.n_x, *samples.shape[1:])
        nodal = np.fft.ifft2(shaped, axes=(0, 1)).reshape(samples.shape)
        energy = np.sum(np.abs(nodal) ** 2, axis=(1, 2))
        outer = np.asarray(space.r) > 0.9 * _window(space)
    total = float(np.sum(energy))
    return 0.0 if total == 0.0 else float(np.sum(energy[outer]) / total)


def _probe_bins(
    occupied: np.ndarray,
    norm: Float[np.ndarray, " n_omega"],
    channel_mask: Bool[np.ndarray, "n_modes n_omega"] | None = None,
) -> np.ndarray:
    """Return up to :data:`_TARGET_BINS` occupied bins spanning the band.

    With a channel mask (SEP 55), the occupied bins on each side of every channel's
    limit are added, where the channels present change and a model defect of the
    block that loses a channel would otherwise go unsampled.

    - Returns: bin indices: the edges, the peak, points between and the limits' sides.
    """
    live = np.flatnonzero(occupied)
    if live.size == 0:
        return live
    picks = {int(live[0]), int(live[-1]), int(np.argmax(norm))}
    picks.update(
        int(one)
        for one in live[np.linspace(0, live.size - 1, _TARGET_BINS).astype(int)]
    )
    chosen = set(sorted(picks)[: max(_TARGET_BINS, 3)])
    if channel_mask is not None:
        for row in channel_mask:
            first = int(np.argmax(row))
            if first == 0 or not row[first]:
                continue
            chosen.update(one for one in (first - 1, first) if occupied[one])
    return np.array(sorted(chosen), dtype=int)


def _closure_item(  # noqa: PLR0917 - called positionally
    electric: np.ndarray,
    magnetic: np.ndarray,
    weights: Float[np.ndarray, " n_nodes"],
    admittance: Float[np.ndarray, " n_omega"],
    probes: np.ndarray,
    epsilon: float,
    present: Callable[[int], np.ndarray] | None = None,
) -> AdmissionItem:
    r"""Return the H-closure's energy discrepancy over the retained target subspace.

    :math:`\delta^2 = \lambda_{\max}(X, Y)` with :math:`X` the Gram of
    :math:`\mathbf h_t - Y_0\hat z\times\mathbf e_t` and :math:`Y` that of
    :math:`Y_0\hat z\times\mathbf e_t`; the energy discrepancy is
    :math:`2\delta + \delta^2` (section 4.7).

    - ``electric``, ``magnetic``: basis E and H at the nodes, internal convention.
    - ``present``: the channels present at a bin (SEP 55); every channel when None.
    """
    worst = 0.0
    for k in probes:
        columns = slice(None) if present is None else present(int(k))
        ex, ey = electric[:, 0, columns, k], electric[:, 1, columns, k]
        hx, hy = magnetic[:, 0, columns, k], magnetic[:, 1, columns, k]
        closed_x, closed_y = -admittance[k] * ey, admittance[k] * ex
        dx, dy = hx - closed_x, hy - closed_y
        gram_d = np.einsum("q,qm,qn->mn", weights, dx.conj(), dx) + np.einsum(
            "q,qm,qn->mn", weights, dy.conj(), dy
        )
        gram_c = np.einsum(
            "q,qm,qn->mn", weights, closed_x.conj(), closed_x
        ) + np.einsum("q,qm,qn->mn", weights, closed_y.conj(), closed_y)
        worst = max(worst, _whitened_extremes(gram_d, gram_c)[1])
    delta = math.sqrt(max(worst, 0.0))
    return AdmissionItem(
        "closure",
        2.0 * delta + delta * delta,
        epsilon / 8.0,
        True,
        "map",
        f"H_t = Y0 z x E_t against provider H, field error {delta:.2e}",
    )


def _target_angular_vector(  # noqa: PLR0917 - called positionally
    electric: np.ndarray,
    weights: Float[np.ndarray, " n_nodes"],
    port: InputPort,
    index: Float[np.ndarray, " n_omega"],
    probes: np.ndarray,
    epsilon: float,
) -> AdmissionItem:
    """Return a general guide's retained subspace angular defect from its node FT.

    The transverse E of each channel is Fourier transformed by its node quadrature
    on a polar rule inside the cone; the tail is the node Gram minus the cone.

    - ``electric``: basis E at the nodes, internal convention.
    """
    assert port.reference is not None
    nodes = port.reference.node_xy
    extent = float(np.max(np.hypot(nodes[:, 0], nodes[:, 1])))
    star = _kappa_star(index, port.grid.omega, epsilon)
    angles = 2.0 * np.pi * np.arange(16) / 16
    worst = 0.0
    for k in probes:
        radial, area = radial_rule([], float(star[k]) * extent, panel=0.5 * math.pi)
        kappa_r = radial / extent
        area_k = area / extent**2 / 16
        kx = np.outer(kappa_r, np.cos(angles)).ravel()
        ky = np.outer(kappa_r, np.sin(angles)).ravel()
        cone_w = np.repeat(area_k, 16) / (2.0 * np.pi) ** 2
        transverse = electric[:, :2, port.present(int(k)), k]
        gram = np.einsum("q,qcm,qcn->mn", weights, transverse.conj(), transverse)
        weighted = weights[:, None, None] * transverse
        cone = np.zeros_like(gram)
        # Cone points in blocks: the cone x node phase matrix is never whole.
        step = max(1, _PHASE_BLOCK // nodes.shape[0])
        for start in range(0, kx.size, step):
            block = slice(start, start + step)
            phase = np.exp(
                -1j
                * (np.outer(kx[block], nodes[:, 0]) + np.outer(ky[block], nodes[:, 1]))
            )
            spectra = np.einsum("kq,qcm->kcm", phase, weighted)
            cone += np.einsum("k,kcm,kcn->mn", cone_w[block], spectra.conj(), spectra)
        tail = gram - cone
        defect = (epsilon / 8.0) * gram + (1.0 - epsilon / 8.0) * tail
        worst = max(worst, _whitened_extremes(defect, gram)[1])
    return AdmissionItem(
        "angular",
        worst,
        None,
        True,
        "map",
        "retained target subspace: cone-rule allocation (1 - cos theta*) = "
        "model_error/8 of the cone, not a measured defect, plus the tail",
    )
