# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Couple simulations through a coherent field at a reference plane (SEP 31).

- :mod:`~solprop.coupling.plane`: :class:`~solprop.coupling.plane.FieldPlane`, one
  physical plane of a field in its native representation, with its references, geometry,
  medium, metric and provenance.
- :mod:`~solprop.coupling.remap`: :func:`~solprop.coupling.remap.regrid` moves a plane
  onto another temporal lattice or reference.
- :mod:`~solprop.coupling.port`: :class:`~solprop.coupling.port.InputPort`, what a
  receiving simulation accepts at its entrance, and the
  :class:`~solprop.coupling.port.CouplingLaunch` bound to it.
- :mod:`~solprop.coupling.coupler` and :mod:`~solprop.coupling.models`:
  :func:`~solprop.coupling.coupler.couple` launches a plane into a port under a declared
  :class:`~solprop.coupling.models.CouplingModel`, admitted against the recorded pair
  envelopes of :mod:`~solprop.coupling.envelopes`.
- :mod:`~solprop.coupling.outcouple`: :class:`~solprop.coupling.outcouple.Outcouple`
  synthesises a guide's exit field on a spatial grid.
- :mod:`~solprop.coupling.elements` and the ``transport`` module (whose function shadows
  it): :func:`solprop.coupling.transport` carries a spatial plane through an
  ordered sequence of linear elements, with its
  :class:`~solprop.coupling.transport.TransportReport`.
- :mod:`~solprop.coupling.state` and :mod:`~solprop.coupling.free_space`: the state that
  an element acts on with the report it returns, and the element for a homogeneous gap;
  :mod:`~solprop.coupling.elements` exports both beside the others.
- :mod:`~solprop.coupling.interface`: the plane waves of a field at an interface between
  two isotropic media, for :class:`~solprop.coupling.elements.PlanarInterface`.
- :mod:`~solprop.coupling.off_axis`: :class:`~solprop.coupling.off_axis.Recentre` puts a
  beam back on its path axis, and the ledger behind the warning of a beam off it
  (SEP 62).
- :mod:`~solprop.coupling.moves`: the share of a plane's energy that an element's delays
  move out of the time window.
- :mod:`~solprop.coupling.position`: where a beam sits on its transverse grid by its
  energy flux, and the share of it that a move carries past the window's edge (SEP 62).
- :mod:`~solprop.coupling.plate`: :class:`~solprop.coupling.plate.LinearPlate`, the
  element for a waveplate, a window or a tilted slab (SEP 62).
- :mod:`~solprop.coupling.plate_wrap`: the shares that a birefringent plate moves out of
  the window in time and in space (SEP 62).
- :mod:`~solprop.coupling.plate_radial`: an untilted plate on a radial plane, one matrix
  a ring, with the error of keeping the field axisymmetric (SEP 62).
- :mod:`~solprop.coupling.cartesian`: :func:`~solprop.coupling.cartesian.to_cartesian`
  puts a radial plane on a Cartesian grid, for a stage that has no radial form (SEP 62).

A physics-layer package: it imports no translation, driver or backend module. A
spatial plane's power metric is its exact axial Poynting flux
(:mod:`solprop.coupling.flux`), with the admittance of a
:class:`solprop.spatial.SpatialFlux` (SEP 34). Its resolution and admittance call
translation code through lazy imports in :mod:`solprop.spatial`, so a coupling that
measures a plane runs it at runtime.
Extraction from a saved run is :func:`solprop.processing.planes.field_plane`;
installing a launch is :meth:`solprop.driver.simulation.Simulation.with_input`. The
manual page is ``docs/guide/workflows/coupling.md``.
"""

from solprop.coupling.cartesian import CartesianReport, to_cartesian
from solprop.coupling.coupler import (
    AdmissionItem,
    CouplingReport,
    CouplingResult,
    couple,
)
from solprop.coupling.elements import (
    Alignment,
    Aperture,
    Attenuator,
    FreeSpace,
    Mirror,
    PlanarInterface,
    PolarisationTransform,
    SpectralCalibration,
    SpectralTransfer,
    ThinLens,
    TransmissionMask,
)
from solprop.coupling.envelopes import (
    CAPILLARY_ENVELOPE,
    STEP_INDEX_BEAM_ENVELOPE,
    STEP_INDEX_ENVELOPE,
    VECTOR_STEP_INDEX_ENVELOPE,
    FieldEnvelope,
    PairEnvelope,
)
from solprop.coupling.interface import InterfaceModel
from solprop.coupling.models import (
    BasisChange,
    CouplingModel,
    ScalarModeBasis,
)
from solprop.coupling.off_axis import Recentre
from solprop.coupling.outcouple import Outcouple, OutcoupleResult
from solprop.coupling.plane import (
    PLANE_KINDS,
    AnalyticRecord,
    Calibration,
    Exterior,
    FieldPlane,
    MetricKind,
    NodalField,
    PlaneBasis,
    PlaneGeometry,
    PlaneKind,
    PlaneMetric,
    PlaneProvenance,
    PlaneReference,
    basis_identity,
    lattice_identity,
    modal_basis_identity,
    reference_at,
    space_record,
)
from solprop.coupling.plate import LinearPlate
from solprop.coupling.port import (
    ENTRANCE_TOLERANCE,
    METRIC_TOLERANCE,
    CouplingLaunch,
    CrystalEntrance,
    InputPort,
)
from solprop.coupling.remap import DEFAULT_TOLERANCE, RegridReport, regrid
from solprop.coupling.transport import TransportReport, transport

__all__ = [
    "CAPILLARY_ENVELOPE",
    "DEFAULT_TOLERANCE",
    "ENTRANCE_TOLERANCE",
    "METRIC_TOLERANCE",
    "PLANE_KINDS",
    "STEP_INDEX_BEAM_ENVELOPE",
    "STEP_INDEX_ENVELOPE",
    "VECTOR_STEP_INDEX_ENVELOPE",
    "AdmissionItem",
    "Alignment",
    "AnalyticRecord",
    "Aperture",
    "Attenuator",
    "BasisChange",
    "Calibration",
    "CartesianReport",
    "CouplingLaunch",
    "CouplingModel",
    "CouplingReport",
    "CouplingResult",
    "CrystalEntrance",
    "Exterior",
    "FieldEnvelope",
    "FieldPlane",
    "FreeSpace",
    "InputPort",
    "InterfaceModel",
    "LinearPlate",
    "MetricKind",
    "Mirror",
    "NodalField",
    "Outcouple",
    "OutcoupleResult",
    "PairEnvelope",
    "PlanarInterface",
    "PlaneBasis",
    "PlaneGeometry",
    "PlaneKind",
    "PlaneMetric",
    "PlaneProvenance",
    "PlaneReference",
    "PolarisationTransform",
    "Recentre",
    "RegridReport",
    "ScalarModeBasis",
    "SpectralCalibration",
    "SpectralTransfer",
    "ThinLens",
    "TransmissionMask",
    "TransportReport",
    "basis_identity",
    "couple",
    "lattice_identity",
    "modal_basis_identity",
    "reference_at",
    "regrid",
    "space_record",
    "to_cartesian",
    "transport",
]
