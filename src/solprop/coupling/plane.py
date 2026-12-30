# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

r"""One physical plane of an ultrafast field, with everything needed to use it.

A :class:`FieldPlane` binds a field's **native coefficients** to what they mean (SEP
31, sections 4.1, 4.5 and 5.1). It is immutable and owns read-only copies of its
arrays, so a validated plane cannot be changed through an alias. Its parts are their
own records: :class:`PlaneBasis` (the representation, :data:`PlaneKind`),
:class:`PlaneReference` (the affine reference of the spectrum; :func:`reference_at`
rebuilds a run's from its persisted record), :class:`PlaneGeometry` (the oriented
plane), :class:`PlaneMetric` (the native power metric, :data:`MetricKind`),
:class:`PlaneProvenance`, and for a sampled field :class:`NodalField` and
:class:`AnalyticRecord`. :func:`basis_identity`, :func:`modal_basis_identity`,
:func:`lattice_identity` and :func:`space_record` form the identities it is checked by.

The stored array is what an output file stores: the optics-convention raw forward
DFT of each column, referenced to the centre of the time window, shape
``(n_modes, n_pol, n_omega)``; the absolute spectrum is it times
:math:`\exp[i(\phi + \omega\tau)]`, the frame integral the linear operator removed.
The columns of each kind and the reference are in ``docs/guide/workflows/coupling.md``,
section "A plane, and what it means".

The plane is a P-layer value type: it imports no translation module, though its
spatial metric, a :class:`solprop.spatial.SpatialFlux`, resolves through translation
code imported lazily. Extracting one from a run is
:func:`solprop.processing.planes.field_plane`, and a receiving simulation is described
by :class:`solprop.coupling.port.InputPort`.
"""

import dataclasses
import hashlib
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal, cast

import numpy as np
from jaxtyping import Bool, Complex, Float, Inexact

from solprop import fourier
from solprop._identity import canonical_digest
from solprop._process import host_blas
from solprop.adiabatic import AdiabaticAdmission
from solprop.constants import EPS0, C
from solprop.coupling.flux import column_flux, per_component_flux
from solprop.coupling.models import ScalarModeBasis
from solprop.exceptions import CouplingError, PulseError
from solprop.grid import FreeGrid, LineGrid, RadialGrid, TimeGrid
from solprop.modes.protocol import Mode
from solprop.modes.slab import PlanarGrid
from solprop.physdata import Gas, GlassIndex, Mixture
from solprop.profiles import ZProfile
from solprop.spatial import FluxSide, SpatialFlux, SpatialMedium

__all__ = [
    "PLANE_KINDS",
    "AnalyticField",
    "AnalyticRecord",
    "Calibration",
    "Exterior",
    "FieldPlane",
    "MetricKind",
    "NodalField",
    "PlaneBasis",
    "PlaneGeometry",
    "PlaneKind",
    "PlaneMetric",
    "PlaneProvenance",
    "PlaneReference",
    "basis_identity",
    "finite_copy",
    "lattice_identity",
    "light_in_another_medium",
    "medium_text",
    "modal_basis_identity",
    "quantised_digest",
    "reference_at",
    "space_record",
]

PlaneKind = Literal["modal", "general_modal", "radial", "cartesian", "planar"]
"""The native representation of a plane's columns."""

PLANE_KINDS: tuple[PlaneKind, ...] = (
    "modal",
    "general_modal",
    "radial",
    "cartesian",
    "planar",
)
"""Every :data:`PlaneKind`, in a fixed order."""

Exterior = Literal["zero", "unknown"]
"""What a finite record says outside its samples: zero, or not known."""

Calibration = Literal["phase", "delay"]
"""An affine reference term a plane knows absolutely."""

MetricKind = Literal["identity", "dense", "admittance", "unknown"]
"""How a plane's native power metric is represented."""

_UNIT_TOLERANCE = 1e-12
"""Allowed departure of a declared axis from unit length and orthogonality."""

_SAME_ADMITTANCE = 1e-9
"""The largest relative change of a sample's admittance that is the same medium's: far
above rounding, and far below the 3e-6 that 1 % more air at 1 bar makes."""


def finite_copy(
    values: object, dtype: type, name: str, shape: tuple[int, ...] | None = None
) -> np.ndarray:
    """Return an owned, read-only, finite copy of an array.

    Parameters
    ----------
    values : array_like
        The values.
    dtype : type
        The copy's element type.
    name : str
        What the values are, for a refusal.
    shape : tuple of int or None, optional
        The required shape; None takes any.

    Returns
    -------
    numpy.ndarray
        The copy, which cannot be written to.

    Raises
    ------
    CouplingError
        If the shape is another, or a value is not finite.

    Examples
    --------
    >>> from solprop.coupling.plane import finite_copy
    >>> finite_copy((1, 2), float, "a shift", (2,)).flags.writeable
    False
    """
    array = np.array(values, dtype=dtype, copy=True)
    if shape is not None and array.shape != shape:
        msg = f"{name} has shape {array.shape}, expected {shape}"
        raise CouplingError(msg)
    if not np.all(np.isfinite(array)):
        msg = f"{name} must be finite"
        raise CouplingError(msg)
    array.setflags(write=False)
    return array


def _digest(identity: str | None) -> str | None:
    """Return a basis identity once it is checked to be a digest, or None."""
    if identity is not None and len(identity) != 64:
        msg = "a basis identity is a SHA-256 hex digest, or None where not known"
        raise CouplingError(msg)
    return identity


def basis_identity(route: PlaneKind, record: Mapping[str, object]) -> str:
    """Return the identity of a plane's basis: a digest of its route and record.

    The one function both ends of a transfer call, so that a plane read from a
    file and the port of a receiving simulation compare the same digest. The
    record is JSON-ready: for a spatial route, :func:`space_record` of the grid; for
    a modal route, the run's serialised mode records and general-modal identity.

    Parameters
    ----------
    route : {'modal', 'general_modal', 'radial', 'cartesian', 'planar'}
        The representation.
    record : collections.abc.Mapping
        The JSON-ready description of the basis.

    Returns
    -------
    str
        Sixty-four lowercase hexadecimal characters.

    Examples
    --------
    >>> from solprop.coupling import basis_identity, space_record
    >>> from solprop.grid import RadialGrid
    >>> record = space_record(RadialGrid(1e-3, 64))
    >>> basis_identity("radial", record) == basis_identity("radial", dict(record))
    True
    """
    return canonical_digest({"route": route, "record": dict(record)})


_QUANTUM_BITS = 40
"""Significant bits sampled quantities enter an identity with.

The same guide evaluated at the same plane agrees to a few ulp whatever path led
there (a constant fill of another length, a gradient met at the same pressure); forty
bits (a relative step of 9e-13, about twelve digits) sit well above that and far below
any physical difference of guide."""


def quantised_digest(values: np.ndarray) -> str:
    """Return the digest of real values rounded to 40 significant bits.

    The rounding is exact binary arithmetic (scaling by powers of two and rounding
    half to even), so every platform gives the same bytes. The values are read flat,
    in C order: the shape is not part of the digest.

    It is not proof against last-bit differences in a large array. With 40 of the 53
    significant bits kept, a change of one unit in the last place alters the rounding
    of about one value in 8192, so another machine's recomputed array of that size
    can give another digest. As the key of a run, that refuses a resume; it never
    accepts a wrong result.

    Parameters
    ----------
    values : numpy.ndarray
        Real numbers of any shape and any unit, read as float64.

    Returns
    -------
    str
        Sixty-four lowercase hexadecimal characters.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.coupling.plane import quantised_digest
    >>> one = quantised_digest(np.array([1.0]))
    >>> len(one), one == quantised_digest(np.array([1.0 + 2**-52]))
    (64, True)
    """
    mantissa, exponent = np.frexp(np.ravel(np.asarray(values, dtype=np.float64)))
    rounded = np.ldexp(
        np.rint(np.ldexp(mantissa, _QUANTUM_BITS)), exponent - _QUANTUM_BITS
    )
    return hashlib.sha256(rounded.astype("<f8").tobytes()).hexdigest()


def modal_basis_identity(modes: Sequence[Mode], grid: TimeGrid, z: float) -> str:
    """Return the identity of an ordinary mode set's basis at one plane.

    An ordinary mode's saved coefficient is a true-power amplitude of the mode's
    own profile at the plane, so the basis there is fixed by each mode's class and
    channel label, its effective area and its real effective index on the grid's
    active band at that plane, quantised to forty significant bits. The guide's
    path elsewhere does not enter: the exit of one capillary and the entrance of an
    identical one of another length are the same basis.

    Parameters
    ----------
    modes : sequence of solprop.modes.protocol.Mode
        The mode set, in state order.
    grid : solprop.grid.TimeGrid
        The temporal grid; its active band is sampled.
    z : float
        The plane's position along the guide, m.

    Returns
    -------
    str
        Sixty-four lowercase hexadecimal characters.
    """
    omega = grid.omega[grid.active_mask & (grid.omega > 0)]
    record = {
        "modes": [
            {
                "kind": f"{type(mode).__module__}.{type(mode).__qualname__}",
                "label": dict(mode.channel_label.as_mapping()),
                "aeff": quantised_digest(np.array([mode.aeff(z)])),
                "neff": quantised_digest(np.real(np.asarray(mode.neff(omega, z)))),
            }
            for mode in modes
        ],
        "lattice": lattice_identity(grid),
    }
    return basis_identity("modal", record)


def space_record(space: RadialGrid | FreeGrid | PlanarGrid) -> dict[str, object]:
    """Return the JSON-ready record of a transverse grid: its class and arguments.

    The grid's constructor arguments determine every axis, weight and transform, so
    they are its identity; the record has the form the output layer serialises a
    grid in, which is what makes a plane read from a file comparable with a live
    grid. A :class:`~solprop.modes.slab.PlanarGrid` carries slab modes and has no
    such record.

    Parameters
    ----------
    space : solprop.grid.RadialGrid or solprop.grid.FreeGrid
        The transverse grid.

    Returns
    -------
    dict
        ``{"__class__": "module.Name", <init fields>...}``.

    Raises
    ------
    CouplingError
        For a planar grid.

    Examples
    --------
    >>> from solprop.coupling import space_record
    >>> from solprop.grid import RadialGrid
    >>> space_record(RadialGrid(1e-3, 64))["n_r"]
    64
    """
    if isinstance(space, PlanarGrid):
        msg = (
            "a planar grid's columns are slab amplitudes of its own modes and it has "
            "no plain grid record; planar planes are not exchanged in this release"
        )
        raise CouplingError(msg)
    kind = type(space)
    record: dict[str, object] = {"__class__": f"{kind.__module__}.{kind.__qualname__}"}
    for one in dataclasses.fields(space):
        if one.init:
            value = getattr(space, one.name)
            record[one.name] = float(value) if isinstance(value, float) else value
    return record


def lattice_identity(grid: TimeGrid) -> str:
    """Return the identity of a temporal lattice: its layout, samples and reference.

    Two grids with the same identity have the same time samples and the same
    absolute frequency of every bin, so their spectra can be copied bin for bin.
    The spectral collar (the requested band) is not part of the lattice.

    Parameters
    ----------
    grid : solprop.grid.TimeGrid
        The grid.

    Returns
    -------
    str
        Sixty-four lowercase hexadecimal characters.

    Examples
    --------
    >>> from solprop.coupling import lattice_identity
    >>> from solprop.grid import EnvelopeGrid
    >>> one = EnvelopeGrid.from_limits(1.0, 800e-9, (600e-9, 1.2e-6), 1e-12)
    >>> two = EnvelopeGrid.from_limits(2.0, 800e-9, (600e-9, 1.2e-6), 1e-12)
    >>> lattice_identity(one) == lattice_identity(two)
    True
    """
    record = {
        "kind": grid.kind,
        "n_t": grid.n_t,
        "n_to": grid.n_to,
        "dt": float(grid.dt),
        "dt_fine": float(grid.dt_fine),
        "reference_wavelength": float(grid.reference_wavelength),
    }
    return canonical_digest(record)


@dataclass(frozen=True)
class PlaneGeometry:
    """An oriented physical plane: its position, side, origin and local axes.

    The local transverse basis is right-handed: ``x_axis`` cross ``y_axis`` =
    ``normal``, and the field's propagation is forward along ``normal``
    (SEP 31, section 4.1). A reflection changes these axes and the polarisation
    together; it is never an unexplained conjugation.

    Attributes
    ----------
    z : float
        Position of the plane along its own path, m.
    side : {'before', 'after'} or None, optional
        Side of a declared index jump at ``z``; None away from one.
    origin : tuple of float, optional
        Physical origin of the transverse coordinates, m, in the laboratory frame.
    normal : tuple of float, optional
        Unit forward normal, laboratory frame. Default ``(0, 0, 1)``.
    x_axis : tuple of float, optional
        Unit local x axis, orthogonal to the normal. Default ``(1, 0, 0)``.
    held : tuple of float, optional
        Held shift ``(h_x, h_y)`` along the local axes, m: a displacement of the beam
        kept here and not in the samples, so that a beam moved further than its window
        reaches stays in it. The point ``(x, y)`` of the window lies at ``origin +
        (h_x + x) x_axis + (h_y + y) y_axis``, and the path axis runs through `origin`
        (SEP 62 section 4.7). Default ``(0, 0)``: the window is centred on the axis.

    Raises
    ------
    CouplingError
        If a value is not finite, an axis is not of unit length, the two axes are not
        orthogonal, or the held shift is not two lengths.

    Examples
    --------
    >>> from solprop.coupling import PlaneGeometry
    >>> PlaneGeometry(0.02).y_axis
    (0.0, 1.0, 0.0)
    """

    z: float
    side: FluxSide | None = None
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0)
    normal: tuple[float, float, float] = (0.0, 0.0, 1.0)
    x_axis: tuple[float, float, float] = (1.0, 0.0, 0.0)
    held: tuple[float, float] = (0.0, 0.0)

    def __post_init__(self) -> None:
        """Check the position, the side, the axes and the held shift."""
        held = finite_copy(self.held, float, "a plane's held shift", (2,))
        values = [self.z, *self.origin, *self.normal, *self.x_axis]
        if not all(math.isfinite(value) for value in values):
            msg = "a plane's position, origin and axes must be finite"
            raise CouplingError(msg)
        normal = np.asarray(self.normal, dtype=float)
        x_axis = np.asarray(self.x_axis, dtype=float)
        if (
            abs(float(np.linalg.norm(normal)) - 1.0) > _UNIT_TOLERANCE
            or abs(float(np.linalg.norm(x_axis)) - 1.0) > _UNIT_TOLERANCE
            or abs(float(normal @ x_axis)) > _UNIT_TOLERANCE
        ):
            msg = (
                "a plane's normal and x axis are orthogonal unit vectors; got normal "
                f"{self.normal} and x axis {self.x_axis}"
            )
            raise CouplingError(msg)
        object.__setattr__(self, "z", float(self.z))
        object.__setattr__(self, "origin", tuple(float(one) for one in self.origin))
        object.__setattr__(self, "normal", tuple(float(one) for one in self.normal))
        object.__setattr__(self, "x_axis", tuple(float(one) for one in self.x_axis))
        object.__setattr__(self, "held", (float(held[0]), float(held[1])))

    @property
    def y_axis(self) -> tuple[float, float, float]:  # numpydoc ignore=RT01
        """Local y axis, ``normal`` cross ``x_axis``."""
        value = np.cross(np.asarray(self.normal), np.asarray(self.x_axis))
        return (float(value[0]), float(value[1]), float(value[2]))

    def oriented_as(self, other: "PlaneGeometry") -> bool:
        """Return whether two planes share their normal, axes, origin and held shift.

        Parameters
        ----------
        other : PlaneGeometry
            The other plane.

        Returns
        -------
        bool
            True when origin, normal, x axis and held shift agree to rounding.
        """
        return all(
            np.allclose(getattr(self, name), getattr(other, name), rtol=0.0, atol=1e-12)
            for name in ("origin", "normal", "x_axis", "held")
        )


@dataclass(frozen=True)
class PlaneReference:
    r"""The affine reference a stored spectrum is written in.

    The absolute optics-convention spectrum is the stored one times
    :math:`\exp[i(\phi + \omega\tau)]`, with ω the absolute angular frequency of
    each bin (SEP 31, section 4.5). In the time domain τ is the absolute time of the
    record's ``t = 0``: the field at record time t happened at ``t + delay``.

    Attributes
    ----------
    phase : float, optional
        Carrier phase φ, rad.
    delay : float, optional
        Time origin τ, s.
    calibrated : tuple of {'phase', 'delay'}, optional
        Which terms are known absolutely. A run knows both from its frame; a
        phase-only optical model may leave the constant unknown.

    Raises
    ------
    CouplingError
        If a value is not finite.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.coupling import PlaneReference
    >>> reference = PlaneReference(phase=0.5, delay=1e-12)
    >>> bool(np.isclose(np.angle(reference.factor(np.array([0.0]))[0]), 0.5))
    True
    """

    phase: float = 0.0
    delay: float = 0.0
    calibrated: tuple[Calibration, ...] = ("phase", "delay")

    def __post_init__(self) -> None:
        """Check the values and order the calibration names."""
        if not (math.isfinite(self.phase) and math.isfinite(self.delay)):
            msg = "a plane reference's phase and delay must be finite"
            raise CouplingError(msg)
        object.__setattr__(self, "phase", float(self.phase))
        object.__setattr__(self, "delay", float(self.delay))
        object.__setattr__(
            self,
            "calibrated",
            tuple(name for name in ("phase", "delay") if name in self.calibrated),
        )

    def factor(
        self, omega: Float[np.ndarray, " n_omega"]
    ) -> Complex[np.ndarray, " n_omega"]:
        r"""Return the factor taking stored to absolute spectra.

        Parameters
        ----------
        omega : numpy.ndarray
            Absolute angular frequencies, rad/s, shape ``(n_omega,)``.

        Returns
        -------
        numpy.ndarray
            :math:`\exp[i(\phi + \omega\tau)]`, complex128, shape ``(n_omega,)``.
        """
        return np.exp(1j * (self.phase + np.asarray(omega, dtype=float) * self.delay))

    def minus(self, other: "PlaneReference") -> "PlaneReference":
        """Return this reference measured from another.

        Parameters
        ----------
        other : PlaneReference
            The reference subtracted.

        Returns
        -------
        PlaneReference
            ``(phase - other.phase, delay - other.delay)``, calibrated where both
            are.
        """
        return PlaneReference(
            self.phase - other.phase,
            self.delay - other.delay,
            tuple(name for name in self.calibrated if name in other.calibrated),
        )

    def plus(self, other: "PlaneReference") -> "PlaneReference":
        """Return the sum of two references, calibrated where both are.

        Parameters
        ----------
        other : PlaneReference
            The reference added.

        Returns
        -------
        PlaneReference
            ``(phase + other.phase, delay + other.delay)``.
        """
        return PlaneReference(
            self.phase + other.phase,
            self.delay + other.delay,
            tuple(name for name in self.calibrated if name in other.calibrated),
        )

    def clock(self) -> "PlaneReference":
        r"""Return the time origin of a run launched from a plane of this reference.

        A nonlinear run is unchanged by a shift in time, so :math:`\tau` may stay
        outside its samples, as the origin of its clock. A constant phase on every
        colour is no such shift: light made at :math:`2\omega` must gain
        :math:`2\phi`, at :math:`3\omega` :math:`3\phi`. So :math:`\phi` goes into the
        samples of every plane a run is launched from, and the origin has none. The
        absolute field is the same.

        Returns
        -------
        PlaneReference
            ``(0, delay)``, calibrated as this one is.

        Examples
        --------
        >>> from solprop.coupling import PlaneReference
        >>> PlaneReference(phase=0.5, delay=1e-12).clock()
        PlaneReference(phase=0.0, delay=1e-12, calibrated=('phase', 'delay'))
        """
        return PlaneReference(0.0, self.delay, self.calibrated)

    def record(self) -> dict[str, object]:
        """Return the JSON-ready record of the reference.

        Returns
        -------
        dict
            ``phase``, ``delay`` and ``calibrated``.
        """
        return {
            "phase": self.phase,
            "delay": self.delay,
            "calibrated": list(self.calibrated),
        }

    @classmethod
    def from_record(cls, record: Mapping[str, object]) -> "PlaneReference":
        """Return the reference a record describes.

        Parameters
        ----------
        record : collections.abc.Mapping
            As :meth:`record` writes it.

        Returns
        -------
        PlaneReference
            The reference.
        """
        return cls(
            float(cast("float", record["phase"])),
            float(cast("float", record["delay"])),
            tuple(cast("Sequence[Calibration]", record["calibrated"])),
        )


def _chebyshev_at(table: Mapping[str, object], z: float) -> float:
    """Evaluate a persisted piecewise Chebyshev series at one position.

    - ``table``: ``breakpoints`` (increasing interval edges, m) and ``coefficients``
      (one list per interval, lowest degree first).
    """
    edges = np.asarray(table["breakpoints"], dtype=float)
    slack = 1e-9 * max(1.0, abs(float(edges[-1])))
    if not float(edges[0]) - slack <= z <= float(edges[-1]) + slack:
        msg = (
            f"z = {z!r} m is outside the frame record's span "
            f"[{edges[0]}, {edges[-1]}] m"
        )
        raise CouplingError(msg)
    coefficients = cast("Sequence[Sequence[float]]", table["coefficients"])
    index = int(np.clip(np.searchsorted(edges, z, side="right") - 1, 0, edges.size - 2))
    lo, hi = float(edges[index]), float(edges[index + 1])
    x = min(1.0, max(-1.0, (2.0 * z - lo - hi) / (hi - lo)))
    return float(np.polynomial.chebyshev.chebval(x, np.asarray(coefficients[index])))


def reference_at(record: Mapping[str, object], z: float) -> PlaneReference:
    r"""Return the reference of a run's plane at ``z`` from its persisted record.

    The record is the run's plane-reference record (SEP 31):
    ``origin``, the reference of the run's own path origin (its parent's, for a run
    launched from another), and ``frame``, the antiderivatives
    :math:`\Phi_0(z)=\int_0^z\beta_0` and :math:`T(z)=\int_0^z\beta_1` of the terms
    its linear operator removed, with the frequency origin :math:`\omega_o` of the
    linear term (:func:`solprop.linear.frame_origin`: the reference frequency on
    an envelope grid whose frame removes :math:`\beta_0`, and zero on a field grid
    or on an envelope grid that keeps :math:`\beta_0`). Then
    :math:`\phi = \phi_0 + \Phi_0 - \omega_oT` and :math:`\tau = \tau_0 + T`. A
    record without a frame (an operator supplied directly) leaves both terms
    uncalibrated.

    Parameters
    ----------
    record : collections.abc.Mapping
        The persisted plane-reference record.
    z : float
        Position of the plane along the run's path, m.

    Returns
    -------
    PlaneReference
        The reference of the stored spectrum at ``z``.

    Raises
    ------
    CouplingError
        If ``z`` lies outside the frame record's span.

    Examples
    --------
    >>> from solprop.coupling import reference_at
    >>> record = {
    ...     "origin": {"phase": 0.0, "delay": 1e-12, "calibrated": ["phase", "delay"]},
    ...     "frame": {"frequency_origin": 0.0,
    ...               "phase": {"breakpoints": [0.0, 1.0], "coefficients": [[0.0]]},
    ...               "delay": {"breakpoints": [0.0, 1.0],
    ...                         "coefficients": [[2e-9, 2e-9]]}},
    ... }
    >>> f"{reference_at(record, 1.0).delay:.3e}"
    '4.001e-09'
    """
    origin = PlaneReference.from_record(cast("Mapping[str, object]", record["origin"]))
    frame = record.get("frame")
    if frame is None:
        return PlaneReference(origin.phase, origin.delay, ())
    frame = cast("Mapping[str, object]", frame)
    phase = _chebyshev_at(cast("Mapping[str, object]", frame["phase"]), z)
    delay = _chebyshev_at(cast("Mapping[str, object]", frame["delay"]), z)
    removed = PlaneReference(
        phase - float(cast("float", frame["frequency_origin"])) * delay, delay
    )
    return origin.plus(removed)


@dataclass(frozen=True, eq=False)
class PlaneMetric:
    """The native power metric of a plane's columns at its own position.

    Each kind gives the energy crossing the plane per stored bin as a quadratic
    form of the samples (SEP 31, section 4.3, the metric Q):

    ==============  ==============================================================
    ``identity``    ``e_k sum |s|^2``: ordinary true-power coefficients
    ``dense``       ``e_k s_k^H Q_k s_k``: a general basis Gram, optics convention
    ``admittance``  ``scale e_k sum_j v_j Re(Y_jk) (|s_jk|^2 + |s_z,jk|^2)``: a
                    spatial plane's axial Poynting flux, with the admittance ``Y =
                    c k_z / omega`` and the axial field ``s_z = -q . s / k_z`` of
                    each column (:func:`solprop.coupling.flux.column_flux`)
    ``unknown``     no energy can be formed; `reason` says why
    ==============  ==============================================================

    with ``e_k`` the bin weights of :func:`solprop.fourier.energy_weights`. A
    dense metric's per-channel diagonal is not a set of channel powers.

    Attributes
    ----------
    kind : {'identity', 'dense', 'admittance', 'unknown'}
        The representation.
    matrix : numpy.ndarray or None, optional
        The optics-convention Gram ``Q = conj(W)``, shape ``(n_modes, n_modes,
        n_omega)``, dimensionless; exactly for ``dense``.
    admittance : numpy.ndarray or None, optional
        Dimensionless ``c k_z / omega`` of each column, shape ``(n_modes,
        n_omega)``; exactly for ``admittance``.
    weights : numpy.ndarray or None, optional
        Transverse Parseval weights of the columns, shape ``(n_modes,)``; with
        ``admittance``.
    scale : float, optional
        Factor turning the weighted sum into joules: ``eps0 c / 2`` for a field in
        V/m, one otherwise.
    flux : solprop.spatial.SpatialFlux or None, optional
        The plane's measure, when its medium is at hand; it can be resolved again
        on another temporal grid.
    reason : str, optional
        Why an ``unknown`` metric is unknown.
    space : solprop.grid.RadialGrid, solprop.grid.FreeGrid or None, optional
        The transverse grid of the columns, whose wave vectors give the axial field;
        exactly for ``admittance``.
    covered : numpy.ndarray or None, optional
        Where a ``dense`` metric's guide was evaluated, boolean, shape ``(n_modes,
        n_omega)``. Elsewhere `matrix` holds a filling, the identity's row
        (:func:`~solprop.translate.modal_tables.band_metric`), and measures nothing.
        None, the default, for a matrix that is stated in every bin.

    Raises
    ------
    CouplingError
        If the parts present are not the ones `kind` names, an unknown metric gives no
        reason, or `covered` is not a mask of the matrix's channels and bins.
    """

    kind: MetricKind
    matrix: Complex[np.ndarray, "n_modes n_modes_q n_omega"] | None = None
    admittance: Complex[np.ndarray, "n_modes n_omega"] | None = None
    weights: Float[np.ndarray, " n_modes"] | None = None
    scale: float = 1.0
    flux: SpatialFlux | None = None
    reason: str = ""
    space: RadialGrid | FreeGrid | None = None
    covered: Bool[np.ndarray, "n_modes_covered n_omega_covered"] | None = None

    def __post_init__(self) -> None:
        """Own the arrays and check the parts are the ones the kind names."""
        wanted = {
            "identity": (),
            "dense": ("matrix",),
            "admittance": ("admittance", "weights", "space"),
            "unknown": (),
        }
        present = tuple(
            name
            for name in ("matrix", "admittance", "weights", "space")
            if getattr(self, name) is not None
        )
        if present != wanted[self.kind]:
            msg = f"a {self.kind} metric carries {wanted[self.kind]}, got {present}"
            raise CouplingError(msg)
        if self.kind == "unknown" and not self.reason:
            msg = "an unknown metric says why it is unknown"
            raise CouplingError(msg)
        for name, dtype in (
            ("matrix", np.complex128),
            ("admittance", np.complex128),
            ("weights", np.float64),
        ):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, finite_copy(value, dtype, name))
        if self.covered is None:
            return
        covered = np.array(self.covered, dtype=bool)
        if self.matrix is None or covered.shape != self.matrix.shape[1:]:
            msg = (
                "covered marks the channels and bins of a dense metric's matrix, got "
                f"shape {covered.shape} for a {self.kind} metric"
            )
            raise CouplingError(msg)
        covered.setflags(write=False)
        object.__setattr__(self, "covered", covered)

    def _measured(self) -> Bool[np.ndarray, "n_rows n_omega"] | None:
        """Return where the metric was evaluated; None for everywhere.

        A table that is zero for every column says nothing of the light there, while one
        column alone may carry no energy.

        - Returns: per bin of all columns, shape ``(1, n_omega)``, for an admittance,
          and per channel and bin for a Gram.
        """
        if self.admittance is not None:
            return np.any(self.admittance != 0.0, axis=0)[None]
        if self.matrix is None:
            return None
        lit = np.any(self.matrix != 0.0, axis=0)
        return lit if self.covered is None else lit & self.covered

    @classmethod
    def from_flux(cls, flux: SpatialFlux) -> "PlaneMetric":
        """Return the admittance metric of a resolved spatial measure.

        Parameters
        ----------
        flux : solprop.spatial.SpatialFlux
            The plane's measure (SEP 34).

        Returns
        -------
        PlaneMetric
            The ``admittance`` metric, keeping `flux`.
        """
        space = flux.space
        return cls(
            "admittance",
            admittance=flux.admittance(),
            weights=space.spectral_weights,
            scale=flux.energy_scale,
            flux=flux,
            # A planar grid's slab amplitudes have no E_z here: left out, and refused.
            space=None if isinstance(space, PlanarGrid) else space,
        )

    @classmethod
    def paraxial(
        cls,
        space: RadialGrid | FreeGrid,
        index: Float[np.ndarray, " n_omega"],
        grid: TimeGrid,
    ) -> "PlaneMetric":
        r"""Return the axial admittance metric of a lossless medium given by its index.

        Each column's admittance is :math:`ck_z/\omega = \sqrt{n^2 -
        (c\kappa/\omega)^2}`, zero where the column does not propagate and on bins
        where the index is zero: the definition SEP 34's flux uses, for a medium
        known only by its real phase index.

        Parameters
        ----------
        space : solprop.grid.RadialGrid or solprop.grid.FreeGrid
            The transverse grid.
        index : numpy.ndarray
            Real phase index at each bin, shape ``(n_omega,)``, non-negative.
        grid : solprop.grid.TimeGrid
            The temporal grid.

        Returns
        -------
        PlaneMetric
            The ``admittance`` metric, with ``eps0 c / 2``; no `flux`.

        Raises
        ------
        CouplingError
            If the index has the wrong shape or is negative or nonfinite.
        """
        values = np.asarray(index, dtype=np.float64)
        if values.shape != (grid.n_omega,) or not np.all(
            np.isfinite(values) & (values >= 0.0)
        ):
            msg = "a reference index is finite and non-negative, one value per bin"
            raise CouplingError(msg)
        kappa_sq = _kappa_squared(space)
        live = (grid.omega > 0) & (values > 0)
        ratio = np.zeros(grid.n_omega)
        ratio[live] = C / grid.omega[live]
        square = values[None, :] ** 2 - kappa_sq[:, None] * ratio[None, :] ** 2
        admittance = np.where(
            live[None, :] & (square > 0), np.sqrt(np.abs(square)), 0.0
        )
        return cls(
            "admittance",
            admittance=admittance.astype(np.complex128),
            weights=space.spectral_weights,
            scale=0.5 * EPS0 * C,
            space=space,
        )

    def spectral_energy(
        self, samples: Complex[np.ndarray, "n_modes n_pol n_omega"], grid: TimeGrid
    ) -> Float[np.ndarray, " n_omega"]:
        """Return the energy each bin carries through the plane, J.

        A spatial plane's is its axial Poynting flux, the axial field included.

        Parameters
        ----------
        samples : numpy.ndarray
            Stored spectrum, shape ``(n_modes, n_pol, n_omega)``.
        grid : solprop.grid.TimeGrid
            Its temporal grid.

        Returns
        -------
        numpy.ndarray
            Energy per bin, J (J/m per unit width on a line), shape ``(n_omega,)``.

        Raises
        ------
        CouplingError
            For an ``unknown`` metric, or arrays of the wrong shape.
        """
        bins = fourier.energy_weights(grid.n_omega, grid.dt, kind=grid.kind)
        if self.kind == "unknown":
            msg = f"this plane's power metric is unknown: {self.reason}"
            raise CouplingError(msg)
        if self.kind == "identity":
            return bins * np.sum(np.abs(samples) ** 2, axis=(0, 1))
        if self.kind == "dense":
            matrix = cast("np.ndarray", self.matrix)
            if matrix.shape != (samples.shape[0], samples.shape[0], samples.shape[2]):
                msg = f"metric shape {matrix.shape} does not match {samples.shape}"
                raise CouplingError(msg)
            form = np.einsum("mpw,mnw,npw->w", np.conj(samples), matrix, samples)
            return bins * np.real(form)
        admittance = cast("np.ndarray", self.admittance)
        weights = cast("np.ndarray", self.weights)
        space = cast("RadialGrid | FreeGrid", self.space)
        if admittance.shape != (samples.shape[0], samples.shape[2]):
            msg = f"admittance shape {admittance.shape} does not match {samples.shape}"
            raise CouplingError(msg)
        density = column_flux(samples, admittance, grid.omega, space)
        return self.scale * bins * np.sum(weights[:, None] * density, axis=0)

    def _component_energy(
        self,
        samples: Complex[np.ndarray, "n_modes n_pol n_omega"],
        grid: TimeGrid,
        admittance: Inexact[np.ndarray, "#n_modes n_omega"],
    ) -> Float[np.ndarray, " n_omega"]:
        """Return each bin's energy in a measure of the stored components alone, J.

        - ``admittance``: the weight of ``|s|^2``: an ``admittance`` metric's own, or
          a medium's index for the paraxial measure.
        """
        bins = fourier.energy_weights(grid.n_omega, grid.dt, kind=grid.kind)
        # The column weights go first, the order of spatial_energy_spectrum's sum.
        weighted = cast("np.ndarray", self.weights)[:, None] * admittance
        return self.scale * bins * np.sum(per_component_flux(samples, weighted), axis=0)

    def _rescaled(
        self,
        samples: Complex[np.ndarray, "n_modes n_pol n_omega"],
        grid: TimeGrid,
        admittance: Inexact[np.ndarray, "#n_modes n_omega"],
    ) -> Complex[np.ndarray, "n_modes n_pol n_omega"]:
        """Return samples whose energy in this metric is theirs in another, per bin.

        One real factor per bin, both energies being taken on the samples as given: what
        the window left out stays out, and overlapping pulses still interfere. A bin
        without flux keeps its samples.

        - ``admittance``: that of the other measure, as :meth:`_component_energy`'s.
        """
        met = self._component_energy(samples, grid, admittance)
        exact = self.spectral_energy(samples, grid)
        return samples * np.sqrt(
            np.divide(met, exact, out=np.ones_like(met), where=exact > 0)
        )


def medium_text(medium: SpatialMedium, z: float = 0.0) -> str:
    """Return a plane's medium in a few words, without its models' tables.

    Parameters
    ----------
    medium : SpatialMedium
        A medium uniform across the beam.
    z : float, optional
        Where a pressure that varies along z is read, m. Default 0.

    Returns
    -------
    str
        For example ``"Ar at 3 bar and 293.15 K"``.

    Examples
    --------
    >>> from solprop.coupling.plane import medium_text
    >>> from solprop.spatial import SpatialMedium
    >>> medium_text(SpatialMedium("Ar", pressure=3.0))
    'Ar at 3 bar and 293.15 K'
    >>> medium_text(SpatialMedium())
    'a constant index of 1'
    """
    material = medium.material
    if isinstance(material, Mixture):
        return repr(material)  # its species, pressure and temperature
    if isinstance(material, Gas):
        path = medium.pressure
        pressure = path(np.array([z]))[0] if isinstance(path, ZProfile) else path
        return f"{material.value} at {pressure:g} bar and {medium.temperature:g} K"
    if isinstance(material, GlassIndex):
        return f"{material.name} at {medium.temperature:g} K"
    index = complex(material)
    return f"a constant index of {index if index.imag else index.real:.8g}"


def light_in_another_medium(
    samples: Complex[np.ndarray, "n_modes n_pol n_omega"],
    grid: TimeGrid,
    one: PlaneMetric,
    other: PlaneMetric,
) -> float:
    """Return the share of a plane's light that two media would measure differently.

    Media are compared where the light is, by the admittance ``c k_z / omega`` they give
    each column and bin, and not by what they are made of: two spellings of one medium
    are one, and a model's gaps in the dark do not matter. The light is weighed by its
    energy in either medium, since a wave near grazing carries far more than its samples
    show if it is polarised in the plane of incidence, and by the squares of its samples
    too, since a wave that is evanescent in both media carries nothing.

    Parameters
    ----------
    samples : numpy.ndarray
        The plane's samples, shape ``(n_modes, n_pol, n_omega)``.
    grid : solprop.grid.TimeGrid
        Their temporal grid.
    one, other : PlaneMetric
        The two media's ``admittance`` metrics on the plane's grids
        (:meth:`PlaneMetric.from_flux`).

    Returns
    -------
    float
        The largest of the three shares, of the energy in each medium and of the
        weighted squares, in the samples where the two admittances differ by more than
        1e-9 of the larger; zero for a dark plane.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.coupling.plane import PlaneMetric, light_in_another_medium
    >>> from solprop.grid import EnvelopeGrid, LineGrid
    >>> grid = EnvelopeGrid.from_limits(1e-3, 800e-9, (700e-9, 900e-9), 100e-15)
    >>> line = LineGrid(1e-4, 8)
    >>> samples = np.zeros((8, 1, grid.n_omega), dtype=complex)
    >>> samples[0] = 1.0  # at normal incidence
    >>> media = [
    ...     PlaneMetric.paraxial(line, np.full(grid.n_omega, index), grid)
    ...     for index in (1.0, 1.5)
    ... ]
    >>> light_in_another_medium(samples, grid, media[0], media[0])
    0.0
    >>> light_in_another_medium(samples, grid, *media)
    1.0
    """
    media = [cast("np.ndarray", metric.admittance) for metric in (one, other)]
    larger = np.maximum(*(np.abs(admittance) for admittance in media))
    differs = ~(np.abs(media[1] - media[0]) <= _SAME_ADMITTANCE * larger)
    space = cast("RadialGrid | FreeGrid", one.space)
    share = 0.0
    for density in (
        *(column_flux(samples, admittance, grid.omega, space) for admittance in media),
        np.sum(np.abs(samples) ** 2, axis=1),
    ):
        light = cast("np.ndarray", one.weights)[:, None] * density
        total = float(np.sum(light))
        if total > 0.0:
            share = max(share, float(np.sum(light, where=differs)) / total)
    return share


@dataclass(frozen=True, eq=False, init=False)
class PlaneBasis:
    """What the columns of a plane are, and the identity they are checked by.

    Parameters
    ----------
    kind : {'modal', 'general_modal', 'radial', 'cartesian', 'planar'}
        The representation.
    identity : str or None
        :func:`basis_identity` of the basis: a plane and a port with the same
        identity have the same columns. None where it is not known -- an ordinary
        mode set's plane read without its mode set (:meth:`of_run`), or a planar
        basis -- which matches no port.
    labels : sequence of str, optional
        Channel labels of a modal basis, in column order.
    space : solprop.grid.RadialGrid, solprop.grid.FreeGrid or None, optional
        The transverse grid of a spatial basis.

    Attributes
    ----------
    kind : {'modal', 'general_modal', 'radial', 'cartesian', 'planar'}
        The representation.
    identity : str or None
        The identity; a basis :meth:`of_run` derives from a mode set it rebuilds
        computes it the first time it is read, and keeps it.
    labels : tuple of str
        Channel labels, in column order.
    space : solprop.grid.RadialGrid, solprop.grid.FreeGrid or None
        The transverse grid of a spatial basis.

    Raises
    ------
    CouplingError
        If the identity is not a digest, or a spatial basis has no grid.
    """

    kind: PlaneKind
    labels: tuple[str, ...]
    space: RadialGrid | FreeGrid | None
    _identity: str | None = field(repr=False)
    _resolve: Callable[[], str | None] | None = field(repr=False)

    def __init__(
        self,
        kind: PlaneKind,
        identity: str | None,
        labels: Sequence[str] = (),
        space: RadialGrid | FreeGrid | None = None,
    ) -> None:
        """Check the digest and the grid."""
        if kind in ("radial", "cartesian") and space is None:
            msg = f"a {kind} basis carries its transverse grid"
            raise CouplingError(msg)
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "labels", tuple(labels))
        object.__setattr__(self, "space", space)
        object.__setattr__(self, "_identity", _digest(identity))
        object.__setattr__(self, "_resolve", None)

    @classmethod
    def _deferred(
        cls, kind: PlaneKind, labels: Sequence[str], resolve: Callable[[], str | None]
    ) -> "PlaneBasis":
        """Return a basis whose identity `resolve` computes when it is first read."""
        basis = cls(kind, None, labels)
        object.__setattr__(basis, "_resolve", resolve)
        return basis

    @property
    def identity(self) -> str | None:  # numpydoc ignore=RT01
        """The basis identity, a SHA-256 hex digest, or None where it is not known."""
        resolve = self._resolve
        if resolve is not None:
            # Computed once, on the first read: only coupling reads it.
            object.__setattr__(self, "_identity", _digest(resolve()))
            object.__setattr__(self, "_resolve", None)
        return self._identity

    @classmethod
    def of_space(cls, space: RadialGrid | FreeGrid) -> "PlaneBasis":
        """Return the basis of a spatial grid.

        Parameters
        ----------
        space : solprop.grid.RadialGrid or solprop.grid.FreeGrid
            The grid.

        Returns
        -------
        PlaneBasis
            ``radial`` for a radial grid and ``cartesian`` for a Cartesian one.
        """
        kind: PlaneKind = "radial" if isinstance(space, RadialGrid) else "cartesian"
        return cls(kind, basis_identity(kind, space_record(space)), space=space)

    @classmethod
    def of_run(
        cls,
        kind: str,
        *,
        labels: Sequence[str] = (),
        space: RadialGrid | FreeGrid | None = None,
        modal: Mapping[str, object] | None = None,
        modes: Sequence[Mode] | Callable[[], Sequence[Mode] | None] | None = None,
        grid: TimeGrid | None = None,
        z: float = 0.0,
    ) -> "PlaneBasis":
        """Return the basis of a run's planes at one position, from what the run is.

        The one place a plane read from a file and the port of a live simulation
        derive their basis, so the two compare the same identity. A radial or
        Cartesian basis is its transverse grid (:meth:`of_space`) and a general modal
        one the reference its modal identity names, the same at every plane; an
        ordinary mode set's is :func:`modal_basis_identity` at `z`, and unknown
        without the mode set. A planar basis has no identity.

        Parameters
        ----------
        kind : str
            The run's kind, as
            :attr:`solprop.output.metadata.RunMetadata.simulation_kind` records it:
            ``'radial'``, ``'free'`` (Cartesian) or ``'slab'`` (planar) for a
            spatial run, any other for a modal one.
        labels : sequence of str, optional
            Channel labels of a modal basis, in column order.
        space : solprop.grid.RadialGrid or solprop.grid.FreeGrid or None, optional
            The transverse grid of a radial or Cartesian run.
        modal : collections.abc.Mapping or None, optional
            The run's modal identity
            (:attr:`~solprop.output.metadata.RunMetadata.modal`); one whose
            ``basis`` is ``'general_modal'`` makes the basis a general modal one.
        modes : sequence of solprop.modes.protocol.Mode, callable or None, optional
            An ordinary mode set, in state order; or a callable returning one, or
            None, called the first time the basis identity is read and not at all
            otherwise, for a mode set that is costly to rebuild; None when it is not
            at hand.
        grid : solprop.grid.TimeGrid or None, optional
            The temporal grid, sampled with `modes`.
        z : float, optional
            The plane's position along the guide, m, at which `modes` are sampled.

        Returns
        -------
        PlaneBasis
            The basis; its identity is None for a planar run, and for an ordinary
            mode set without `modes` and `grid`.

        Raises
        ------
        CouplingError
            If a radial or Cartesian run comes without its grid.

        Examples
        --------
        >>> from solprop.coupling import PlaneBasis
        >>> from solprop.grid import RadialGrid
        >>> PlaneBasis.of_run("radial", space=RadialGrid(1e-3, 64)).kind
        'radial'
        >>> PlaneBasis.of_run("multimode", labels=("HE11",)).identity is None
        True
        """
        if kind in ("radial", "free"):
            if space is None:
                msg = f"a {kind} run's basis is its transverse grid, and none was given"
                raise CouplingError(msg)
            return cls.of_space(space)
        if kind == "slab":
            return cls("planar", None, tuple(labels))
        if modal is not None and modal.get("basis") == "general_modal":
            metric = cast("Mapping[str, object]", modal.get("metric") or {})
            record = {
                "channels": modal.get("channels"),
                "tables": modal.get("tables"),
                "guide": modal.get("guide"),
                "metric": {
                    "kind": metric.get("kind"),
                    "gauge_id": metric.get("gauge_id"),
                },
            }
            return cls(
                "general_modal", basis_identity("general_modal", record), tuple(labels)
            )
        if callable(modes):
            rebuild = modes

            def _resolve() -> str | None:
                rebuilt = rebuild()
                if rebuilt is None or grid is None:
                    return None
                return modal_basis_identity(rebuilt, grid, z)

            return cls._deferred("modal", labels, _resolve)
        identity = (
            None
            if modes is None or grid is None
            else modal_basis_identity(modes, grid, z)
        )
        return cls("modal", identity, tuple(labels))


@dataclass(frozen=True, eq=False)
class NodalField:
    """A plane's physical electric and magnetic fields at transverse nodes.

    Attributes
    ----------
    nodes : numpy.ndarray
        Node positions ``(x, y)`` in m, shape ``(n_nodes, 2)``.
    weights : numpy.ndarray
        Area weights in m^2, shape ``(n_nodes,)``.
    electric : numpy.ndarray
        Optics-convention raw spectra of ``E_x, E_y, E_z`` in V/m, shape
        ``(n_nodes, 3, n_omega)``.
    magnetic : numpy.ndarray or None, optional
        The same of ``H`` in A/m, when the basis supplies it.
    """

    nodes: Float[np.ndarray, "n_nodes 2"]
    weights: Float[np.ndarray, " n_nodes"]
    electric: Complex[np.ndarray, "n_nodes 3 n_omega"]
    magnetic: Complex[np.ndarray, "n_nodes 3 n_omega"] | None = None

    def __post_init__(self) -> None:
        """Own read-only copies."""
        object.__setattr__(self, "nodes", finite_copy(self.nodes, np.float64, "nodes"))
        object.__setattr__(
            self, "weights", finite_copy(self.weights, np.float64, "weights")
        )
        object.__setattr__(
            self, "electric", finite_copy(self.electric, np.complex128, "electric")
        )
        if self.magnetic is not None:
            object.__setattr__(
                self,
                "magnetic",
                finite_copy(
                    self.magnetic, np.complex128, "magnetic", self.electric.shape
                ),
            )


@dataclass(frozen=True)
class PlaneProvenance:
    """Where a plane came from and what was done to it.

    Attributes
    ----------
    source : str, optional
        The source: a run's configuration hash, ``"pulse"`` or ``"samples"``.
    plane : int or None, optional
        The saved-plane index it was read from, counted from the start.
    z : float or None, optional
        The saved plane's position, m.
    lineage : tuple of str, optional
        Configuration hashes of the runs this one descends from, oldest first.
    history : tuple of str, optional
        The preparation steps applied, in order.
    """

    source: str = "samples"
    plane: int | None = None
    z: float | None = None
    lineage: tuple[str, ...] = ()
    history: tuple[str, ...] = ()

    def then(self, step: str) -> "PlaneProvenance":
        """Return the provenance with one more preparation step.

        Parameters
        ----------
        step : str
            What was done.

        Returns
        -------
        PlaneProvenance
            The same source, with `step` appended to the history.
        """
        return dataclasses.replace(self, history=(*self.history, step))

    def record(self) -> dict[str, object]:
        """Return the JSON-ready record of the provenance.

        Returns
        -------
        dict
            Every field.
        """
        return {
            "source": self.source,
            "plane": self.plane,
            "z": self.z,
            "lineage": list(self.lineage),
            "history": list(self.history),
        }


AnalyticField = Callable[..., np.ndarray]
"""An analytic field: ``field(r, omega)`` or ``field(x, y, omega)``, see
:meth:`FieldPlane.from_analytic`."""


@dataclass(frozen=True)
class AnalyticRecord:
    """What a plane sampled from an analytic field declares and was checked for.

    Attributes
    ----------
    support : float or None
        The declared radius beyond which the field is zero, m; None for an
        unbounded field.
    domain_change : float
        Relative change of the plane's energy when its window is doubled at the
        same node spacing: the share of the beam the window misses, to leading
        order.
    resolution_change : float
        Relative change of the plane's energy when the node spacing is halved in the
        same window: the sampling error of the energy.
    """

    support: float | None
    domain_change: float
    resolution_change: float

    @property
    def error(self) -> float:  # numpydoc ignore=RT01
        """Larger of the two checks, the energy's numerical error bound.

        ``max(domain_change, resolution_change)``, dimensionless.
        """
        return max(self.domain_change, self.resolution_change)


@dataclass(frozen=True, eq=False)
class FieldPlane:
    """A coherent field at one physical plane, in its native representation.

    Build one with :func:`solprop.processing.planes.field_plane` from a saved run, with
    :meth:`from_pulse` from the package's beam builder, or with :meth:`from_samples`
    from arrays; never by hand unless the parts are already validated.

    Attributes
    ----------
    kind : {'modal', 'general_modal', 'radial', 'cartesian', 'planar'}
        The native representation; the module's table gives each one's columns.
    samples : numpy.ndarray
        Optics-convention raw spectrum of each column referenced to the window
        centre, complex128, shape ``(n_modes, n_pol, n_omega)``, read-only.
    grid : solprop.grid.TimeGrid
        The temporal grid: layout (``field`` or ``envelope``), time samples, the
        absolute frequency of each bin and the carrier (``grid.omega0``).
    units : str
        Units of `samples`: ``"sqrt(W)"``, ``"V m"``, ``"V/m"`` or ``"sqrt(W/m)"``.
    basis : PlaneBasis
        What the columns are, with their identity.
    reference : PlaneReference
        The affine reference of the stored spectrum.
    geometry : PlaneGeometry
        The oriented plane.
    metric : PlaneMetric
        The native power metric at the plane.
    exterior : {'zero', 'unknown'}, optional
        What the record says outside its samples. A run's own planes are zero
        outside their window and grid; a cropped measurement may not be.
    medium : solprop.spatial.SpatialMedium or None, optional
        The bulk medium at a spatial plane, when it is at hand.
    certificate : solprop.adiabatic.AdiabaticAdmission or None, optional
        The path certificate of the producing run through a varying medium (SEP 34,
        section 4.5), as its record rebuilds it, the path's identity kept as the
        recorded text. Its scope is the linear background's forward field: it
        bounds the background path, not the nonlinear run or an omitted reflection.
    nodal : NodalField or None, optional
        Physical E (and H) at transverse nodes, for a general modal plane read with
        its source simulation.
    provenance : PlaneProvenance, optional
        Source identity, plane index, lineage and preparation history.
    profiles : solprop.coupling.models.ScalarModeBasis or None, optional
        The scalar transverse profiles of an ordinary modal plane's columns, for a
        plane read with its source simulation; what a coupling model or
        :class:`~solprop.coupling.outcouple.Outcouple` synthesises the field from.
    analytic : AnalyticRecord or None, optional
        The declared support and the domain and resolution checks of a plane
        sampled from an analytic field (:meth:`from_analytic`).

    Raises
    ------
    CouplingError
        If the samples are not finite and three-dimensional, disagree with the grid
        or the basis kind, or hold more than two components on a spatial plane.
    """

    kind: PlaneKind
    samples: Complex[np.ndarray, "n_modes n_pol n_omega"]
    grid: TimeGrid
    units: str
    basis: PlaneBasis
    reference: PlaneReference
    geometry: PlaneGeometry
    metric: PlaneMetric
    exterior: Exterior = "zero"
    medium: SpatialMedium | None = None
    certificate: AdiabaticAdmission | None = None
    nodal: NodalField | None = None
    provenance: PlaneProvenance = field(default_factory=PlaneProvenance)
    profiles: ScalarModeBasis | None = None
    analytic: AnalyticRecord | None = None

    def __post_init__(self) -> None:
        """Own read-only samples and check them against the grid and the basis."""
        samples = finite_copy(self.samples, np.complex128, "samples")
        if samples.ndim != 3 or samples.shape[2] != self.grid.n_omega:
            msg = (
                f"samples have shape {samples.shape}; a plane holds (n_modes, n_pol, "
                f"n_omega) with n_omega = {self.grid.n_omega}"
            )
            raise CouplingError(msg)
        if self.kind in ("radial", "cartesian") and samples.shape[1] not in (1, 2):
            msg = (
                f"samples have shape {samples.shape}; a {self.kind} plane holds one or "
                "two transverse components, E_x or E_x and E_y: the axial one follows "
                "from them"
            )
            raise CouplingError(msg)
        if self.basis.kind != self.kind:
            msg = (
                f"a {self.kind} plane needs a {self.kind} basis, got {self.basis.kind}"
            )
            raise CouplingError(msg)
        if self.profiles is not None and (
            self.kind != "modal" or self.profiles.n_modes != samples.shape[0]
        ):
            msg = "scalar profiles describe the columns of an ordinary modal plane"
            raise CouplingError(msg)
        object.__setattr__(self, "samples", samples)

    def __repr__(self) -> str:
        """Return a one-line description without arrays.

        Returns
        -------
        str
            The kind (``line`` for a Cartesian plane on a line), shape, layout and
            position, with the held shift if there is one.
        """
        n_modes, n_pol, n_omega = self.samples.shape
        kind = "line" if isinstance(self.basis.space, LineGrid) else self.kind
        x, y = self.geometry.held
        held = f"held ({1e6 * x:+.4g}, {1e6 * y:+.4g}) µm, " if x or y else ""
        return (
            f"FieldPlane({kind}, {n_modes}x{n_pol}x{n_omega} {self.grid.kind}, "
            f"z={self.geometry.z:.6g} m, {held}{self.units})"
        )

    @property
    def omega(self) -> Float[np.ndarray, " n_omega"]:  # numpydoc ignore=RT01
        """Absolute angular frequency of each stored bin, rad/s.

        Shape ``(n_omega,)``, in storage order.
        """
        return self.grid.omega

    def absolute(self) -> Complex[np.ndarray, "n_modes n_pol n_omega"]:
        """Return the samples in the absolute reference.

        Returns
        -------
        numpy.ndarray
            ``samples * reference.factor(omega)``, shape ``(n_modes, n_pol,
            n_omega)``.

        Raises
        ------
        CouplingError
            If the reference is not calibrated in both terms.
        """
        if self.reference.calibrated != ("phase", "delay"):
            msg = (
                "this plane's absolute reference is not known in "
                f"{sorted({'phase', 'delay'} - set(self.reference.calibrated))}"
            )
            raise CouplingError(msg)
        return self.samples * self.reference.factor(self.omega)[None, None, :]

    def _refuse_unmeasured(self) -> None:
        """Refuse an energy that would leave out light where there is no measure."""
        # The module imports this one.
        from solprop.coupling.remap import DEFAULT_TOLERANCE  # noqa: PLC0415 - as said

        measured = self.metric._measured()
        if measured is None:
            return
        power = np.sum(np.abs(self.samples) ** 2, axis=1)
        total = float(np.sum(power))
        beyond = float(np.sum(power, where=~measured))
        if beyond > DEFAULT_TOLERANCE * total:
            msg = (
                f"{beyond / total:.3e} of the field plane lies where its metric is "
                "not evaluated, and its energy would leave that light out: "
                "a medium or a guide is evaluated on its own grid's active band only. "
                "Build the plane on a grid whose band holds the light, or remove it "
                "and see how much it was, "
                "solprop.coupling.regrid(plane, grid, crop_band=True)"
            )
            raise CouplingError(msg)

    def spectral_energy(self) -> Float[np.ndarray, " n_omega"]:
        """Return the energy each bin carries through the plane, J.

        Returns
        -------
        numpy.ndarray
            :meth:`PlaneMetric.spectral_energy` of the samples, shape
            ``(n_omega,)``.

        Raises
        ------
        CouplingError
            If the plane's metric is unknown, or more than
            :data:`~solprop.coupling.remap.DEFAULT_TOLERANCE` (1e-10) of the plane's
            squared samples lies where the metric is not evaluated: outside its grid's
            active band for one from a medium or a guide. A smaller share is only
            missing from the energy. An index given in every bin, and the identity of
            mode powers, leave nothing out.
        """
        self._refuse_unmeasured()
        return self.metric.spectral_energy(self.samples, self.grid)

    def energy(self) -> float:
        """Return the physical energy crossing the plane, J.

        A spatial plane's is its exact axial Poynting flux, the axial field component
        included (SEP 62, section 4.2).

        Returns
        -------
        float
            The sum of :meth:`spectral_energy`; J per metre of y on a line.

        Raises
        ------
        CouplingError
            As :meth:`spectral_energy`.
        """
        return float(np.sum(self.spectral_energy()))

    def component_energy(self) -> float:
        """Return the energy the stored field components carry by themselves, J.

        A diagnostic beside :meth:`energy`: SEP 34's per-component measure, which a
        run's ``stats/energy`` takes. It leaves out the axial field component, and so
        is low by the square of the angle for light polarised in its plane of
        incidence. A modal plane has no such component, and this is its energy.

        Returns
        -------
        float
            The per-component energy; J per metre of y on a line.

        Raises
        ------
        CouplingError
            As :meth:`spectral_energy`.
        """
        admittance = self.metric.admittance
        if admittance is None:
            return self.energy()
        self._refuse_unmeasured()
        return float(
            np.sum(self.metric._component_energy(self.samples, self.grid, admittance))
        )

    def node_spectra(self) -> Complex[np.ndarray, "n_nodes n_pol n_omega"]:
        """Return a spatial plane's electric field at its grid's nodes.

        Returns
        -------
        numpy.ndarray
            Optics-convention raw spectra in V/m, shape ``(n_nodes, n_pol,
            n_omega)``, nodes in the grid's order.

        Raises
        ------
        CouplingError
            For a plane that is not radial or Cartesian.
        """
        space = self.basis.space
        if space is None or self.kind not in ("radial", "cartesian"):
            msg = f"a {self.kind} plane has no node samples of its own"
            raise CouplingError(msg)
        internal = fourier.spectrum_to_internal(self.samples, kind=self.grid.kind)
        return fourier.spectrum_to_optics(
            _transverse(internal, space, inverse=True), kind=self.grid.kind
        )

    @classmethod
    @host_blas()
    def from_pulse(
        cls,
        pulse: object,
        grid: TimeGrid,
        geometry: PlaneGeometry,
        *,
        space: RadialGrid | FreeGrid,
        medium: SpatialMedium | None = None,
        index: Float[np.ndarray, " n_omega"] | None = None,
        reference: PlaneReference | None = None,
    ) -> "FieldPlane":
        r"""Build a spatial plane from the package's beam builder.

        No second Gaussian is written: the beam is the
        :class:`~solprop.pulses.SpatialPulse`'s own, in one of its two measures.

        - With `medium`, it is :meth:`solprop.pulses.SpatialPulse.build` on the grid,
          its requested energy or peak power the physical axial flux through the
          plane in that medium (SEP 34).
        - With `index` -- the real phase index of a medium for which no
          :class:`~solprop.spatial.SpatialMedium` exists, such as a guide's core --
          it is :meth:`solprop.pulses.SpatialPulse.incident` sampled at the grid's
          nodes: the request is met over the beam's whole plane in the paraxial
          measure :math:`M_0 = n\varepsilon_0c\,dA/2`, in closed form, and the
          plane's metric is the axial admittance :math:`\sqrt{n^2 - (c\kappa/
          \omega)^2}` of that index.

        On a :class:`~solprop.grid.LineGrid` both take the request per metre of y.
        They treat a beam that the window cuts differently: `medium` meets the
        request with the light on the grid, and `index` loses the light outside.

        Both measures leave out the axial field component, and the second the beam's
        obliquity too. The samples are therefore rescaled, by one real factor per
        frequency, so that the plane's exact energy (:meth:`energy`) is what that
        measure gives for the beam as sampled. The change is second order in the
        beam's angles: for an untilted 800 nm beam, 1.6e-4 of the energy at a waist
        of 10 um with `medium`. Overlapping pulses still interfere, so their plane's
        energy need not be the sum of their requests.

        The exterior is zero: the closed-form beam is resolved on the grid's window.

        Parameters
        ----------
        pulse : solprop.pulses.SpatialPulse
            The beam, launched at its waist with `index`.
        grid : solprop.grid.TimeGrid
            Temporal grid.
        geometry : PlaneGeometry
            The plane; its ``z`` and ``side`` select the medium's sample. The pulse's
            own displacement is a position in the window, and the held shift adds to it.
        space : solprop.grid.RadialGrid or solprop.grid.FreeGrid
            Transverse grid.
        medium : solprop.spatial.SpatialMedium or None, optional
            The medium at the plane.
        index : numpy.ndarray or None, optional
            Real phase index at each bin, shape ``(n_omega,)``, instead of `medium`;
            zero on bins that carry no flux.
        reference : PlaneReference or None, optional
            The reference of the built spectrum; default zero phase and delay.

        Returns
        -------
        FieldPlane
            A radial or Cartesian plane with its admittance metric.

        Raises
        ------
        CouplingError
            If `pulse` is not a spatial beam, or not exactly one of `medium` and
            `index` is given, or the beam builder refuses it.
        """
        build = getattr(pulse, "build", None)
        incident = getattr(pulse, "incident", None)
        if not (callable(build) and callable(incident)):
            msg = "from_pulse takes a SpatialPulse"
            raise CouplingError(msg)
        if (medium is None) == (index is None):
            msg = "from_pulse measures the beam in a medium= or an index=, one of them"
            raise CouplingError(msg)
        basis = PlaneBasis.of_space(space)
        provenance = PlaneProvenance("pulse", history=(repr(pulse),))
        reference = PlaneReference() if reference is None else reference
        units = "V m" if basis.kind == "radial" else "V/m"
        if medium is not None:
            spectrum = cast(
                "np.ndarray",
                build(grid, space, medium=medium, z=geometry.z, side=geometry.side),
            )
            flux = SpatialFlux.resolve(
                grid, space, medium, z=geometry.z, side=geometry.side
            )
            metric = PlaneMetric.from_flux(flux)
            samples = fourier.spectrum_to_optics(spectrum, kind=grid.kind)
            return cls(
                basis.kind,
                metric._rescaled(samples, grid, cast("np.ndarray", metric.admittance)),
                grid,
                units,
                basis,
                reference,
                geometry,
                metric,
                "zero",
                medium,
                provenance=provenance,
            )
        values = np.asarray(index, dtype=np.float64)
        xy = _node_positions(space)
        try:
            sampled = incident(grid, xy, index=values, line=isinstance(space, LineGrid))
        except PulseError as error:
            raise CouplingError(str(error)) from error
        nodal = np.asarray(getattr(sampled, "field"), dtype=np.complex128)  # noqa: B009 - the pulse is duck-typed in this P module
        if len(getattr(pulse, "jones", (1.0,))) == 1:
            nodal = nodal[:, :1]
        columns = fourier.spectrum_to_optics(
            _transverse(nodal, space, inverse=False), kind=grid.kind
        )
        metric = PlaneMetric.paraxial(space, values, grid)
        return cls(
            basis.kind,
            metric._rescaled(columns, grid, values[None, :]),
            grid,
            units,
            basis,
            reference,
            geometry,
            metric,
            "zero",
            provenance=provenance,
        )

    @classmethod
    def from_analytic(
        cls,
        grid: TimeGrid,
        geometry: PlaneGeometry,
        field: "AnalyticField",
        *,
        space: RadialGrid | FreeGrid,
        medium: SpatialMedium | None = None,
        index: Float[np.ndarray, " n_omega"] | None = None,
        support: float | None = None,
        exterior: Exterior = "zero",
        reference: PlaneReference | None = None,
    ) -> "FieldPlane":
        r"""Sample a physical analytic field on a transverse grid (SEP 31, section 5.1).

        `field` is called with the grid's node positions and the absolute angular
        frequency of every positive bin, and returns the optics-convention Fourier
        transform :math:`\tilde E(\mathbf r,\omega) = \int E(\mathbf r,t)
        e^{+i\omega t}\,dt` of the real electric field, in V s/m, with t measured
        from the plane's reference time (the window centre, plus `reference`):

        - on a radial grid ``field(r, omega)`` with ``r`` of shape ``(n_nodes,)``;
        - on a Cartesian grid ``field(x, y, omega)`` with ``x`` and ``y`` of shape
          ``(n_nodes,)``;
        - on a line ``field(x, y, omega)`` too, with ``y`` zero: the field is taken to
          be uniform in y, and the plane's energies are per metre of y, J/m;

        each returning shape ``(n_nodes, n_pol, n_bins)`` (``n_pol`` 1 for x, 2 for
        x and y) or ``(n_nodes, n_bins)`` for an x-polarised field. A raw DFT bin of
        a localised record is :math:`q\tilde E/\Delta t`, with :math:`q = 1` on a
        field grid and 2 on an envelope grid, whose envelope is the analytic signal.

        **Support and exterior.** `support` declares the field zero beyond a radius
        (m; on a line a distance ``|x|``), where it is not evaluated; without it the
        field is unbounded and only a convergence check bounds what the window misses.
        The plane records
        (:class:`AnalyticRecord`) the relative change of its energy when the window
        is doubled at the same spacing (the domain check) and when the spacing is
        halved in the same window (the resolution check), on a line in x alone, so a
        coupling counts both as numerical error rather than assuming a crop is the
        whole beam. `exterior` is what the record says beyond the window: ``'zero'`` for
        a field whose tails the domain check bounds, ``'unknown'`` where they are not
        known.

        Parameters
        ----------
        grid : solprop.grid.TimeGrid
            Temporal grid.
        geometry : PlaneGeometry
            The plane. The callable's coordinates are positions in the window, and the
            held shift adds to them.
        field : callable
            The analytic field, as above.
        space : RadialGrid, FreeGrid or LineGrid
            Transverse grid (:mod:`solprop.grid`).
        medium : solprop.spatial.SpatialMedium or None, optional
            The medium at the plane.
        index : numpy.ndarray or None, optional
            Real phase index at each bin instead of `medium`, shape ``(n_omega,)``.
        support : float or None, optional
            Radius beyond which the field is declared zero, m; inside the window.
        exterior : {'zero', 'unknown'}, optional
            What the record says beyond its window.
        reference : PlaneReference or None, optional
            Reference of the spectrum; default zero phase and delay.

        Returns
        -------
        FieldPlane
            A radial or Cartesian plane with its admittance metric and its
            :class:`AnalyticRecord`.

        Raises
        ------
        CouplingError
            If not exactly one of `medium` and `index` is given, the support lies
            outside the window, or the field returns the wrong shape or nonfinite
            values.

        Examples
        --------
        >>> import numpy as np
        >>> from solprop.coupling import FieldPlane, PlaneGeometry
        >>> from solprop.grid import EnvelopeGrid, RadialGrid
        >>> grid = EnvelopeGrid.from_limits(1e-3, 800e-9, (700e-9, 900e-9), 300e-15)
        >>> def beam(r, omega):
        ...     spectral = np.exp(-(((omega - grid.omega0) * 20e-15) ** 2))
        ...     return np.exp(-((r / 50e-6) ** 2))[:, None] * spectral[None, :]
        >>> index = np.where(grid.omega > 0, 1.0, 0.0)
        >>> plane = FieldPlane.from_analytic(
        ...     grid, PlaneGeometry(0.0), beam, space=RadialGrid(300e-6, 128),
        ...     index=index,
        ... )
        >>> plane.analytic.domain_change < 1e-12
        True
        """
        if (medium is None) == (index is None):
            msg = "from_analytic measures the field in a medium= or an index=, one"
            raise CouplingError(msg)
        extent = _extent(space)
        if support is not None and not (
            math.isfinite(support) and 0 < support <= extent
        ):
            msg = (
                f"the declared support {support!r} m lies outside the window "
                f"({extent:.6g} m): widen the grid"
            )
            raise CouplingError(msg)
        values = None if index is None else np.asarray(index, dtype=np.float64)
        columns = _analytic_columns(field, grid, space, support)
        metric = (
            PlaneMetric.from_flux(
                SpatialFlux.resolve(
                    grid, space, medium, z=geometry.z, side=geometry.side
                )
            )
            if medium is not None
            else PlaneMetric.paraxial(space, cast("np.ndarray", values), grid)
        )
        energy = float(np.sum(metric.spectral_energy(columns, grid)))
        checks = []
        for wider in (_enlarged(space), _refined(space)):
            wide_metric = (
                PlaneMetric.from_flux(
                    SpatialFlux.resolve(
                        grid, wider, medium, z=geometry.z, side=geometry.side
                    )
                )
                if medium is not None
                else PlaneMetric.paraxial(wider, cast("np.ndarray", values), grid)
            )
            wide = float(
                np.sum(
                    wide_metric.spectral_energy(
                        _analytic_columns(field, grid, wider, support), grid
                    )
                )
            )
            checks.append(
                0.0 if wide == energy else abs(wide - energy) / max(wide, energy)
            )
        basis = PlaneBasis.of_space(space)
        # Not its repr, which holds a memory address: the history enters a run's hash.
        name = str(getattr(field, "__qualname__", type(field).__qualname__))
        return cls(
            basis.kind,
            columns,
            grid,
            "V m" if basis.kind == "radial" else "V/m",
            basis,
            PlaneReference() if reference is None else reference,
            geometry,
            metric,
            exterior,
            medium,
            provenance=PlaneProvenance("analytic", history=(name,)),
            analytic=AnalyticRecord(support, checks[0], checks[1]),
        )

    @classmethod
    def from_samples(
        cls,
        samples: Complex[np.ndarray, "n_nodes n_pol n_omega"],
        grid: TimeGrid,
        geometry: PlaneGeometry,
        *,
        exterior: Exterior,
        space: RadialGrid | FreeGrid | None = None,
        medium: SpatialMedium | None = None,
        basis: PlaneBasis | None = None,
        metric: PlaneMetric | None = None,
        reference: PlaneReference | None = None,
        profiles: ScalarModeBasis | None = None,
    ) -> "FieldPlane":
        """Bind physical arrays to explicit axes, units, domain, medium and reference.

        Two forms. With `space` and `medium`, `samples` is the electric field at the
        grid's nodes: optics-convention raw temporal spectra in V/m, referenced to
        the window centre, shape ``(n_nodes, n_pol, n_omega)``; they are transformed
        to the grid's native columns and measured with the medium's axial
        admittance. With `basis` (a modal basis), `samples` is already the
        optics-convention coefficient spectrum in sqrt(W), shape ``(n_modes,
        n_pol, n_omega)``, measured with `metric` (the identity by default).

        Parameters
        ----------
        samples : numpy.ndarray
            The arrays, as above.
        grid : solprop.grid.TimeGrid
            Temporal grid of the samples.
        geometry : PlaneGeometry
            The plane.
        exterior : {'zero', 'unknown'}
            Whether the field is declared zero outside the samples, or unknown
            there. There is no default: a crop of a measured beam is not a
            complete beam.
        space : solprop.grid.RadialGrid or solprop.grid.FreeGrid or None, optional
            Transverse grid of node samples.
        medium : solprop.spatial.SpatialMedium or None, optional
            Medium at the plane, required with `space`.
        basis : PlaneBasis or None, optional
            Modal basis of coefficient samples, instead of `space`.
        metric : PlaneMetric or None, optional
            Metric of a modal basis; default the identity.
        reference : PlaneReference or None, optional
            Reference of the spectrum; default zero phase and delay.
        profiles : solprop.coupling.models.ScalarModeBasis or None, optional
            The scalar profiles of an ordinary modal basis's columns.

        Returns
        -------
        FieldPlane
            The plane.

        Raises
        ------
        CouplingError
            If neither or both forms are given, the shapes disagree, or a spatial
            form has no medium.
        """
        values = np.asarray(samples, dtype=np.complex128)
        reference = PlaneReference() if reference is None else reference
        provenance = PlaneProvenance("samples")
        if (space is None) == (basis is None):
            msg = (
                "from_samples takes node samples on a space or coefficients on a basis"
            )
            raise CouplingError(msg)
        if space is not None:
            if medium is None:
                msg = "node samples are measured in their medium: give medium="
                raise CouplingError(msg)
            n_nodes = space.r.size
            if values.ndim != 3 or values.shape[0] != n_nodes:
                msg = f"node samples need {n_nodes} nodes, got shape {values.shape}"
                raise CouplingError(msg)
            internal = fourier.spectrum_to_internal(values, kind=grid.kind)
            columns = fourier.spectrum_to_optics(
                _transverse(internal, space, inverse=False), kind=grid.kind
            )
            flux = SpatialFlux.resolve(
                grid, space, medium, z=geometry.z, side=geometry.side
            )
            plane_basis = PlaneBasis.of_space(space)
            return cls(
                plane_basis.kind,
                columns,
                grid,
                "V m" if plane_basis.kind == "radial" else "V/m",
                plane_basis,
                reference,
                geometry,
                PlaneMetric.from_flux(flux),
                exterior,
                medium,
                provenance=provenance,
            )
        assert basis is not None
        if basis.kind not in ("modal", "general_modal"):
            msg = f"coefficient samples need a modal basis, got {basis.kind}"
            raise CouplingError(msg)
        return cls(
            basis.kind,
            values,
            grid,
            "sqrt(W)",
            basis,
            reference,
            geometry,
            PlaneMetric("identity") if metric is None else metric,
            exterior,
            provenance=provenance,
            profiles=profiles,
        )


def _transverse(
    values: Complex[np.ndarray, "n_columns n_pol n_omega"],
    space: RadialGrid | FreeGrid,
    *,
    inverse: bool,
) -> Complex[np.ndarray, "n_columns n_pol n_omega"]:
    """Apply a grid's transverse transform along the column axis.

    - ``values``: Internal-convention spectra, shape ``(n_columns, n_pol, n_omega)``.
    - ``space``: the grid whose QDHT or two-dimensional FFT is applied.
    - ``inverse``: True for columns to nodes, False for nodes to columns.
    """
    if isinstance(space, RadialGrid):
        moved = np.moveaxis(values, 0, -1)
        result = space.hankel.inverse(moved) if inverse else space.hankel.forward(moved)
        return np.moveaxis(np.asarray(result), -1, 0)
    shaped = values.reshape(space.n_y, space.n_x, *values.shape[1:])
    result = (
        np.fft.ifft2(shaped, axes=(0, 1))
        if inverse
        else np.fft.fft2(shaped, axes=(0, 1))
    )
    return result.reshape(values.shape)


def _kappa_squared(space: RadialGrid | FreeGrid) -> Float[np.ndarray, " n_columns"]:
    """Return each transverse column's squared wavenumber, m^-2."""
    if isinstance(space, RadialGrid):
        return np.asarray(space.k_r, dtype=np.float64) ** 2
    return np.asarray(space.kperp_sq, dtype=np.float64)


def _node_positions(space: RadialGrid | FreeGrid) -> Float[np.ndarray, "n_nodes 2"]:
    """Return a grid's nodes as ``(x, y)`` pairs; radial nodes lie on the x axis.

    - Returns: positions in m, shape ``(n_nodes, 2)``, in the grid's node order.
    """
    if isinstance(space, RadialGrid):
        return np.column_stack((space.r, np.zeros_like(space.r)))
    x = np.tile(space.x, space.n_y)
    y = np.repeat(space.y, space.n_x)
    return np.column_stack((x, y))


def _extent(space: RadialGrid | FreeGrid) -> float:
    """Return the radius of the largest centred disc inside a grid's window, m.

    A line's window is bounded in x alone.
    """
    if isinstance(space, RadialGrid):
        return float(space.hankel.radius)
    if isinstance(space, LineGrid):
        return float(np.max(np.abs(space.x)))
    return float(min(np.max(np.abs(space.x)), np.max(np.abs(space.y))))


def _enlarged(space: RadialGrid | FreeGrid) -> RadialGrid | FreeGrid:
    """Return the grid with its window doubled at the same node spacing."""
    if isinstance(space, RadialGrid):
        return RadialGrid(2.0 * space.radius, 2 * space.n_r, space.collar_fraction)
    if isinstance(space, LineGrid):
        return LineGrid(2.0 * space.radius_x, 2 * space.n_x, space.collar_fraction)
    return FreeGrid(
        2.0 * space.radius_x,
        2 * space.n_x,
        2.0 * space.radius_y,
        2 * space.n_y,
        space.collar_fraction,
    )


def _refined(space: RadialGrid | FreeGrid) -> RadialGrid | FreeGrid:
    """Return the grid with its node spacing halved in the same window."""
    if isinstance(space, RadialGrid):
        return RadialGrid(space.radius, 2 * space.n_r, space.collar_fraction)
    if isinstance(space, LineGrid):
        return LineGrid(space.radius_x, 2 * space.n_x, space.collar_fraction)
    return FreeGrid(
        space.radius_x,
        2 * space.n_x,
        space.radius_y,
        2 * space.n_y,
        space.collar_fraction,
    )


def _analytic_columns(
    field: AnalyticField,
    grid: TimeGrid,
    space: RadialGrid | FreeGrid,
    support: float | None,
) -> Complex[np.ndarray, "n_columns n_pol n_omega"]:
    """Sample an analytic field at a grid's nodes and return its plane columns.

    - ``support``: declared support radius, m.
    - Returns: Optics-convention raw column spectra referenced to the window centre,
      shape ``(n_columns, n_pol, n_omega)``.
    """
    xy = _node_positions(space)
    radius = np.hypot(xy[:, 0], xy[:, 1])
    inside = np.ones(radius.size, dtype=bool) if support is None else radius <= support
    live = grid.omega > 0
    omega = grid.omega[live]
    if isinstance(space, RadialGrid):
        raw = field(radius[inside], omega)
    else:
        raw = field(xy[inside, 0], xy[inside, 1], omega)
    values = np.asarray(raw, dtype=np.complex128)
    if values.ndim == 2:
        values = values[:, None, :]
    if (
        values.ndim != 3
        or values.shape[0] != int(np.count_nonzero(inside))
        or values.shape[1] not in (1, 2)
        or values.shape[2] != omega.size
    ):
        msg = (
            "an analytic field returns (n_nodes, n_pol, n_bins) or (n_nodes, n_bins) "
            f"with n_pol 1 or 2; got {values.shape}"
        )
        raise CouplingError(msg)
    if not np.all(np.isfinite(values)):
        msg = "the analytic field returned nonfinite values"
        raise CouplingError(msg)
    # A raw DFT bin of a localised record is q E~/dt: q = 2 on an envelope grid,
    # whose envelope is the analytic signal (twice the positive-frequency part).
    factor = (2.0 if grid.kind == "envelope" else 1.0) / grid.dt
    nodal = np.zeros((radius.size, values.shape[1], grid.n_omega), dtype=np.complex128)
    nodal[np.ix_(inside, np.arange(values.shape[1]), np.flatnonzero(live))] = (
        factor * values
    )
    internal = fourier.spectrum_to_internal(nodal, kind=grid.kind)
    return fourier.spectrum_to_optics(
        _transverse(internal, space, inverse=False), kind=grid.kind
    )
