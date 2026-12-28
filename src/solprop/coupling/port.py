# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

r"""The receiving side of a transfer: a simulation's input port and its launch.

An :class:`InputPort` describes what a simulation can receive at its entrance,
already sampled (SEP 31, section 5.1): the route, the temporal lattice and basis
with their identities, the entrance plane and the frame accumulated there, the
native metric Q, the reference index of the medium, and the coupling models it
admits. :meth:`solprop.driver.simulation.Simulation.input_port` returns one; the
translation layer fills it. It is a P-layer value type, so that computing a coupling
never imports the translation layer (a spatial plane's metric still calls it lazily,
through :class:`solprop.spatial.SpatialFlux`).

A :class:`CouplingLaunch` is bound to one port: it carries the port, the target
coefficients and the reference origin the launched run inherits, and
:meth:`solprop.driver.simulation.Simulation.with_input` refuses it for any other port,
whatever the array shapes. :func:`solprop.coupling.coupler.couple` computes one.
:func:`check_same_medium` refuses a relaunch across a change of medium or metric
(to :data:`METRIC_TOLERANCE`; two ports' entrances agree to
:data:`ENTRANCE_TOLERANCE`), and :func:`occupied_outside` measures a record's share
outside a grid's active band.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, cast

import numpy as np
from jaxtyping import Bool, Complex, Float

from solprop import fourier
from solprop._identity import canonical_digest
from solprop.coupling.models import ScalarModeBasis
from solprop.coupling.plane import (
    PlaneBasis,
    PlaneGeometry,
    PlaneKind,
    PlaneMetric,
    PlaneReference,
    lattice_identity,
)
from solprop.exceptions import CouplingError
from solprop.grid import TimeGrid

if TYPE_CHECKING:
    # translate imports this module through translate.coupling.
    from solprop.translate.modal_tables import ModalReference

__all__ = [
    "ENTRANCE_TOLERANCE",
    "METRIC_TOLERANCE",
    "CouplingLaunch",
    "InputPort",
    "check_same_medium",
    "held_refusal",
    "occupied_outside",
]

ENTRANCE_TOLERANCE = 1e-12
"""Relative agreement of two entrance positions, of the larger of 1 m and abs(z).

A launch names its entrance by position; within this, two positions are the same
plane, as a plane the run reached by summing steps sits within a few ulp of it.
"""

METRIC_TOLERANCE = 1e-10
"""Largest relative difference of two admittance metrics that counts as one medium.

The same medium at the same plane evaluates its admittance through one arithmetic
path (SEP 34) and agrees to rounding; a different medium differs by its index, a
few parts in a million for a gas. Anything between is a different medium.
"""


def occupied_outside(
    samples: Complex[np.ndarray, "n_modes n_pol n_omega"], grid: TimeGrid
) -> float:
    """Return the share of a record's squared samples outside a grid's active band.

    Parameters
    ----------
    samples : numpy.ndarray
        Stored spectrum, shape ``(n_modes, n_pol, n_omega)``.
    grid : solprop.grid.TimeGrid
        The receiving grid, on the same lattice.

    Returns
    -------
    float
        The share, zero for a zero record.
    """
    power = np.sum(np.abs(samples) ** 2, axis=(0, 1))
    total = float(np.sum(power))
    return 0.0 if total == 0.0 else float(np.sum(power[~grid.active_mask]) / total)


def held_refusal(plane: PlaneGeometry, entrance: PlaneGeometry) -> str | None:
    """Return why a plane's held shift keeps it out of an entrance, or None.

    The samples alone would put the beam on the entrance's axis, where it is not.

    Parameters
    ----------
    plane, entrance : PlaneGeometry
        The plane the beam arrives on and the one that receives it.

    Returns
    -------
    str or None
        The shift between them in µm and its remedies; None where the two agree to
        rounding.

    Examples
    --------
    >>> from solprop.coupling import PlaneGeometry
    >>> from solprop.coupling.port import held_refusal
    >>> entrance = PlaneGeometry(0.0)
    >>> held_refusal(PlaneGeometry(0.0, held=(2e-4, 0.0)), entrance).split(":")[0]
    "beam is held (+200, +0) µm off the entrance's axis"
    """
    if np.allclose(plane.held, entrance.held, rtol=0.0, atol=1e-12):
        return None
    x, y = (1e6 * (a - b) for a, b in zip(plane.held, entrance.held, strict=True))
    return (
        f"beam is held ({x:+.4g}, {y:+.4g}) µm off the entrance's axis: put it on the "
        "axis with Recentre() before the coupling, or with displacement="
        '"recentre" in the plate that moved it; displacement="window" keeps the beam '
        "off the axis, in a window wide enough for the shift"
    )


@dataclass(frozen=True, eq=False)
class InputPort:
    r"""What a simulation can receive at its entrance, already sampled.

    Attributes
    ----------
    route : {'modal', 'general_modal', 'radial', 'cartesian', 'planar'}
        The receiving representation.
    grid : solprop.grid.TimeGrid
        The receiving temporal grid.
    basis : PlaneBasis
        The receiving basis, with its identity, labels and transverse grid.
    shape : tuple of int
        The launch's ``(n_modes, n_pol, n_omega)``.
    geometry : PlaneGeometry
        The entrance plane: its position along the receiving path and side.
    frame : PlaneReference
        The receiving run's own frame accumulated from its path origin to the
        entrance, without any inherited origin: zero at a path's start.
    metric : PlaneMetric
        The native metric Q at the entrance: the identity for ordinary
        true-power coefficients, the basis Gram (optics convention) for a general
        guide, the axial admittance for a spatial grid.
    reference_index : numpy.ndarray or None, optional
        Real phase index of the entrance medium at each bin, shape
        ``(n_omega,)``, where the route defines one (a spatial medium).
    reference : solprop.translate.modal_tables.ModalReference or None, optional
        A general guide's E/H at its entrance nodes over the port's bins, in the
        **internal** convention the reference is built in, with the nodes and their
        area weights. Held as given, not copied: it is the largest array a launch
        reads, and a frozen record already. None where no basis is sampled at
        nodes.
    models : tuple of str, optional
        The coupling models of :class:`~solprop.coupling.models.CouplingModel` the
        port admits; ``same_basis`` always.
    profiles : solprop.coupling.models.ScalarModeBasis or None, optional
        The scalar transverse profiles of an ordinary mode set's columns: a
        capillary's HE1m modes or a weakly guiding step-index fibre's LP0m modes.
    contrast : numpy.ndarray or None, optional
        The weak-guidance screen
        :math:`\Delta = \max|n^2 - n_{\rm ref}^2|/(2n_{\rm ref}^2)` over the
        guide's dielectric regions at each bin, shape ``(n_omega,)``, zero off the
        active band; None where the screen does not apply (a capillary wall, a
        spatial medium).
    normalised_frequency : numpy.ndarray or None, optional
        A step-index general guide's normalised frequency
        :math:`V = (\omega/c)\,a\sqrt{n_{\rm co}^2 - n_{\rm cl}^2}` at its entrance
        at each bin, shape ``(n_omega,)``, zero off the active band: what the
        recorded vector envelope's range is checked against. None for every other
        port.
    channel_mask : numpy.ndarray or None, optional
        A general guide's channel bins, Boolean, shape ``(n_modes, n_omega)``: the
        route's ``channel_mask`` (SEP 55). A launch is solved at each bin on the
        channels present there and holds zero in the others. None where every channel
        has the whole band.

    Raises
    ------
    CouplingError
        If the shape disagrees with the grid or the basis kind with the route.
    """

    route: PlaneKind
    grid: TimeGrid
    basis: PlaneBasis
    shape: tuple[int, int, int]
    geometry: PlaneGeometry
    frame: PlaneReference
    metric: PlaneMetric
    reference_index: Float[np.ndarray, " n_omega"] | None = None
    reference: "ModalReference | None" = None
    models: tuple[str, ...] = ("same_basis",)
    profiles: ScalarModeBasis | None = None
    contrast: Float[np.ndarray, " n_omega"] | None = None
    normalised_frequency: Float[np.ndarray, " n_omega"] | None = None
    channel_mask: Bool[np.ndarray, "n_modes n_omega"] | None = None

    def __post_init__(self) -> None:
        """Check the shape, the basis and the reference index."""
        if self.basis.kind != self.route:
            msg = f"a {self.route} port needs a {self.route} basis"
            raise CouplingError(msg)
        shape = tuple(int(one) for one in self.shape)
        if len(shape) != 3 or shape[2] != self.grid.n_omega or min(shape) < 1:
            msg = f"a port's shape is (n_modes, n_pol, n_omega), got {self.shape}"
            raise CouplingError(msg)
        object.__setattr__(self, "shape", shape)
        object.__setattr__(self, "models", tuple(self.models))
        if self.reference_index is not None:
            index = np.array(self.reference_index, dtype=np.float64, copy=True)
            if index.shape != (self.grid.n_omega,) or not np.all(np.isfinite(index)):
                msg = "a reference index is finite, one value per bin"
                raise CouplingError(msg)
            index.setflags(write=False)
            object.__setattr__(self, "reference_index", index)
        if self.profiles is not None and self.profiles.n_modes != shape[0]:
            msg = "a port's scalar profiles describe its columns, one per mode"
            raise CouplingError(msg)
        if self.reference is not None and self.reference.electric.shape[2:] != (
            shape[0],
            shape[2],
        ):
            msg = (
                f"a port's reference holds (n_modes, n_omega) = "
                f"{self.reference.electric.shape[2:]} columns, not {shape[0::2]}"
            )
            raise CouplingError(msg)
        for name, dtype in (
            ("contrast", np.float64),
            ("normalised_frequency", np.float64),
        ):
            value = getattr(self, name)
            if value is not None:
                array = np.array(value, dtype=dtype, copy=True)
                array.setflags(write=False)
                object.__setattr__(self, name, array)
        if self.channel_mask is not None:
            mask = np.array(self.channel_mask, dtype=bool, copy=True)
            if mask.shape != (shape[0], shape[2]):
                msg = (
                    f"a port's channel mask is (n_modes, n_omega) = "
                    f"{shape[0::2]}, got {mask.shape}"
                )
                raise CouplingError(msg)
            mask.setflags(write=False)
            object.__setattr__(self, "channel_mask", mask)

    def present(self, index: int) -> Bool[np.ndarray, " n_modes"]:
        """Return which channels are present at one bin.

        Parameters
        ----------
        index : int
            The bin.

        Returns
        -------
        numpy.ndarray
            One flag per channel; every channel where the port has no mask.
        """
        if self.channel_mask is None:
            return np.ones(self.shape[0], dtype=bool)
        return self.channel_mask[:, index]

    @property
    def lattice(self) -> str:  # numpydoc ignore=RT01
        """Identity of the receiving temporal lattice.

        :func:`~solprop.coupling.plane.lattice_identity` of `grid`.
        """
        return lattice_identity(self.grid)

    @property
    def identity(self) -> str:  # numpydoc ignore=RT01
        """The port's identity: route, lattice, basis and entrance.

        A SHA-256 hex digest; two ports with the same identity accept the same
        launch.
        """
        record = {
            "route": self.route,
            "lattice": self.lattice,
            "basis": self.basis.identity,
            "shape": list(self.shape),
            "z": self.geometry.z,
            "side": self.geometry.side,
        }
        return canonical_digest(record)

    def accepts(self, other: "InputPort") -> str | None:
        """Return why a launch bound to `other` cannot enter this port, or None.

        Parameters
        ----------
        other : InputPort
            The port a launch was bound to.

        Returns
        -------
        str or None
            The first disagreement -- route, lattice, basis, shape, entrance, held
            shift, orientation or metric (the medium) -- named; None when the two are
            the same port.
        """
        for name, mine, theirs in (
            ("route", self.route, other.route),
            ("lattice", self.lattice, other.lattice),
            ("basis", self.basis.identity, other.basis.identity),
            ("shape", self.shape, other.shape),
            ("side", self.geometry.side, other.geometry.side),
        ):
            if mine != theirs:
                return f"the launch's {name} is not this simulation's"
        scale = max(1.0, abs(self.geometry.z))
        if abs(self.geometry.z - other.geometry.z) > ENTRANCE_TOLERANCE * scale:
            return (
                f"the launch enters at z = {other.geometry.z!r} m and this simulation "
                f"at z = {self.geometry.z!r} m"
            )
        if (shifted := held_refusal(other.geometry, self.geometry)) is not None:
            return f"the launch's {shifted}"
        if not self.geometry.oriented_as(other.geometry):
            return "the launch's entrance plane is oriented differently"
        try:
            check_same_medium(other.metric, self.metric)
        except CouplingError as refused:
            return f"the launch's metric is not this simulation's: {refused}"
        return None


@dataclass(frozen=True, eq=False)
class CouplingLaunch:
    """A launch bound to one input port.

    Attributes
    ----------
    port : InputPort
        The port it was computed for; its grid, basis, metric and entrance are the
        launch's identity.
    samples : numpy.ndarray
        The target coefficients, optics-convention stored spectrum, shape
        ``port.shape``, read-only, in the port's native units.
    origin : PlaneReference
        The reference of the launched run's path origin: the launched spectrum's
        reference minus the frame the port has accumulated at its entrance. The
        launched run's planes add their own frame to it.
    model : str
        The coupling model that produced it.
    provenance : collections.abc.Mapping
        JSON-ready record of where it came from: the source plane's provenance and
        the model, recorded in the launched run's configuration.

    Raises
    ------
    CouplingError
        If the samples do not have the port's shape or are not finite.
    """

    port: InputPort
    samples: Complex[np.ndarray, "n_modes n_pol n_omega"]
    origin: PlaneReference
    model: str
    provenance: Mapping[str, object]

    def __post_init__(self) -> None:
        """Own read-only samples of the port's shape."""
        samples = np.array(self.samples, dtype=np.complex128, copy=True)
        if samples.shape != self.port.shape or not np.all(np.isfinite(samples)):
            msg = (
                f"a launch holds finite samples of its port's shape {self.port.shape}, "
                f"got {samples.shape}"
            )
            raise CouplingError(msg)
        samples.setflags(write=False)
        object.__setattr__(self, "samples", samples)
        object.__setattr__(self, "provenance", MappingProxyType(dict(self.provenance)))

    def __repr__(self) -> str:
        """Return a one-line description without arrays.

        Returns
        -------
        str
            The model, route and entrance.
        """
        return (
            f"CouplingLaunch({self.model}, {self.port.route}, "
            f"z={self.port.geometry.z:.6g} m)"
        )

    def internal(self) -> Complex[np.ndarray, "n_modes n_pol n_omega"]:
        """Return the samples in the internal convention a simulation takes.

        Returns
        -------
        numpy.ndarray
            :func:`solprop.fourier.spectrum_to_internal` of `samples`.
        """
        return np.asarray(
            fourier.spectrum_to_internal(self.samples, kind=self.port.grid.kind),
            dtype=np.complex128,
        )

    def record(self) -> dict[str, object]:
        """Return the coupling provenance a launched run records.

        Returns
        -------
        dict
            The model, the port identity, the origin and the source provenance.
        """
        return {
            "model": self.model,
            "port": self.port.identity,
            "origin": self.origin.record(),
            "source": dict(self.provenance),
        }


def check_same_medium(source: PlaneMetric, target: PlaneMetric) -> None:
    """Refuse a relaunch across a change of medium or metric.

    Used by :meth:`InputPort.accepts` and by the ``same_basis`` model.

    Parameters
    ----------
    source : PlaneMetric
        The plane's metric.
    target : PlaneMetric
        The port's metric.

    Raises
    ------
    CouplingError
        If the kinds differ, or the admittances or Grams differ by more than
        :data:`METRIC_TOLERANCE`.
    """
    if source.kind == "unknown":
        msg = (
            f"the plane's metric is unknown ({source.reason}), so its medium cannot "
            "be checked"
        )
        raise CouplingError(msg)
    if source.kind != target.kind:
        msg = f"the plane's metric is {source.kind} and the port's {target.kind}"
        raise CouplingError(msg)
    for name in ("admittance", "matrix", "weights"):
        mine = getattr(source, name)
        theirs = getattr(target, name)
        if mine is None:
            continue
        mine = cast("np.ndarray", mine)
        theirs = cast("np.ndarray", theirs)
        scale = float(np.max(np.abs(theirs))) if theirs.size else 0.0
        if mine.shape != theirs.shape or (
            scale > 0.0
            and float(np.max(np.abs(mine - theirs))) > METRIC_TOLERANCE * scale
        ):
            msg = (
                f"the plane's {name} differs from the port's: a change of medium "
                "needs an interface, not a relaunch"
            )
            raise CouplingError(msg)
    if not math.isclose(source.scale, target.scale, rel_tol=1e-15):
        msg = "the plane's metric scale is not the port's"
        raise CouplingError(msg)
