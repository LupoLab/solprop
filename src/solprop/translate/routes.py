# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The closed union of route descriptions a propagation problem carries (SEP 47 6.2).

What differs between routes is carried by exactly one of four frozen variants, each
holding the fields its executor needs and checking them on construction:

- :class:`ModalRoute`: modal amplitudes through the transform's static synthesis and
  projection -- the mode-averaged route and the resolved quadrature, a wall's coupled
  flow among them -- with the TDSE response as its extension (:class:`TDSESource`).
- :class:`GeneralRoute`: a general modal guide, whose transform carries the full E/H
  reference (``transform.modal_tables``).
- :class:`SpatialRoute`: free space on a radial, Cartesian, planar or line grid
  (:data:`SPATIAL_KINDS`, :func:`spatial_kind`), with its plane measure and transverse
  boundary.
- :class:`CrystalRoute`: a second-order crystal on the plane wave, a line or a
  Cartesian grid (:data:`CRYSTAL_KINDS`, SEP 8 section 6.5), with its tables
  (:class:`solprop.translate.crystal_tables.CrystalTables`) and transverse boundary.

:func:`route_name` names a route in a refusal; :func:`tdse_of`, :func:`flux_of`,
:func:`transverse_of`, :func:`crystal_tables_of` and :func:`tdse_descriptor` read a
variant's optional parts. A backend visits ``problem.route`` with ``match`` and
refuses, by name and before it allocates, what it does not execute
(``docs/dev/kernel-contract.md``, "The route union", and section 10 for extending it).
"""

from dataclasses import dataclass
from typing import Literal

import numpy as np
from jaxtyping import Bool, Complex, Float

from solprop.exceptions import TranslationError
from solprop.spatial_absorber import SpatialAbsorberDesign
from solprop.translate.crystal_tables import CrystalTables
from solprop.translate.modal import Transform
from solprop.translate.spatial import FluxPlan, SpatialGeometry
from solprop.translate.tdse import TDSEDescriptor

__all__ = [
    "CRYSTAL_KINDS",
    "SPATIAL_KINDS",
    "CrystalKind",
    "CrystalRoute",
    "GeneralRoute",
    "ModalRoute",
    "Route",
    "SpatialKind",
    "SpatialRoute",
    "TDSESource",
    "crystal_tables_of",
    "flux_of",
    "route_name",
    "spatial_kind",
    "tdse_descriptor",
    "tdse_of",
    "transverse_of",
]

type SpatialKind = Literal["radial", "cartesian", "planar", "line"]
"""The four kinds of transverse grid a spatial route runs on."""

SPATIAL_KINDS: tuple[SpatialKind, ...] = ("radial", "cartesian", "planar", "line")
"""Every spatial kind, in the order the manual lists them."""

type CrystalKind = Literal["plane_wave", "line", "cartesian"]
"""The three kinds of transverse grid a crystal route runs on (SEP 8 section 6.4)."""

CRYSTAL_KINDS: tuple[CrystalKind, ...] = ("plane_wave", "line", "cartesian")
"""Every crystal kind: the plane wave, a line and a Cartesian plane."""

_CRYSTAL_NAMES: dict[CrystalKind, str] = {
    "plane_wave": "plane-wave crystal",
    "line": "line crystal",
    "cartesian": "Cartesian crystal",
}
"""The name a refusal gives each crystal kind."""


def spatial_kind(geometry: SpatialGeometry) -> SpatialKind:
    """Return the spatial kind a transverse geometry is.

    Parameters
    ----------
    geometry : solprop.translate.spatial.SpatialGeometry
        The transform's spatial leaf.

    Returns
    -------
    str
        ``"radial"`` for a Hankel geometry, ``"planar"`` for the hybrid slab transform,
        ``"line"`` for a Cartesian grid one sample wide in y
        (:class:`solprop.grid.LineGrid`) and ``"cartesian"`` for any other Cartesian
        grid.
    """
    if geometry.kind == "radial":
        return "radial"
    if geometry.kind == "slab":
        return "planar"
    return "line" if geometry.shape[1] == 1 else "cartesian"


@dataclass(frozen=True, eq=False)
class TDSESource:
    """The TDSE response: the modal route's extension (SEP 26).

    The NumPy reference and the native CPU build execute it; a native device build
    refuses it by name (``docs/dev/kernel-contract.md`` section 6). The atomic binding
    itself is an execution resource, owned by the driver and handed to the backend
    explicitly; this record is its immutable scientific identity.

    Attributes
    ----------
    descriptor : solprop.translate.tdse.TDSEDescriptor
        The atomic specification, the resolved response lattice and the scientific
        identity.
    current_numerator : numpy.ndarray
        The independent current source numerator ``-crop_scale/(2 epsilon_0 c)``,
        float64, shape ``(n_modes, n_pol, n_omega)``, read-only and C-contiguous, zero
        outside the retained band and nowhere positive. A stage divides it by its real
        effective index without dividing by frequency.

    Raises
    ------
    TranslationError
        If the numerator is not a frozen, finite, non-positive float64 row.
    """

    descriptor: TDSEDescriptor
    current_numerator: Float[np.ndarray, "n_modes n_pol n_omega"]

    def __post_init__(self) -> None:
        """Check the record on construction (:meth:`validate`).

        Raises
        ------
        TranslationError
            As :meth:`validate` does.
        """
        self.validate()

    def validate(self) -> None:
        """Check the numerator is a frozen source row.

        Raises
        ------
        TranslationError
            If it is not.
        """
        values = self.current_numerator
        if (
            values.dtype != np.float64
            or values.flags.writeable
            or not values.flags.c_contiguous
            or not np.all(np.isfinite(values))
            or np.any(values > 0.0)
        ):
            raise TranslationError(
                "current numerator must be a frozen finite source row"
            )


@dataclass(frozen=True, eq=False)
class ModalRoute:
    """Modal amplitudes through the transform's static synthesis and projection.

    The mode-averaged effective-area route and the resolved quadrature, with or without
    a coupled flow (a capillary wall's). Its transform carries neither a spatial
    geometry nor general modal tables.

    Attributes
    ----------
    transform : solprop.translate.modal.Transform
        Synthesis and projection, of kind ``"mode_averaged"`` or ``"modal"``.
    tdse : TDSESource or None, optional
        The TDSE response, executed by the reference and the native CPU build;
        ``None`` without one.

    Raises
    ------
    TranslationError
        If the transform is not a modal one.
    """

    transform: Transform
    tdse: TDSESource | None = None

    def __post_init__(self) -> None:
        """Check the record on construction (:meth:`validate`).

        Raises
        ------
        TranslationError
            As :meth:`validate` does.
        """
        self.validate()

    def validate(self) -> None:
        """Refuse a transform that belongs to another route.

        Raises
        ------
        TranslationError
            Naming the transform's kind.
        """
        if self.transform.kind not in ("mode_averaged", "modal") or (
            self.transform.modal_tables is not None
        ):
            kind = self.transform.kind
            tables = " with general modal tables" if self.transform.modal_tables else ""
            msg = f"a modal route carries a modal transform, not a {kind!r} one{tables}"
            raise TranslationError(msg)
        if self.tdse is not None:
            self.tdse.validate()


@dataclass(frozen=True, eq=False)
class GeneralRoute:
    """A general modal guide, its transform carrying the full E/H reference.

    The route of :class:`solprop.translate.general.GeneralModalRoute`, the record a run
    is assembled from. Its transform's static matrices are declared placeholders
    (``docs/dev/kernel-contract.md`` section 4).

    Attributes
    ----------
    transform : solprop.translate.modal.Transform
        A modal transform with ``modal_tables``.
    channel_mask : numpy.ndarray
        Boolean, shape ``(n_modes, n_omega)``: the bins each channel is carried
        over, the grid's active band from the channel's limit up (SEP 55,
        :func:`solprop.linear.channel_band`). On this route it takes the place of
        ``grids.active_mask`` wherever a channel's spectrum is written: the in-stage
        absorber term and the hard mask of every march. A channel with the guide's
        whole band has the active band as its row.

    Raises
    ------
    TranslationError
        If the transform carries no general modal tables, or the mask is not one
        Boolean row per channel.
    """

    transform: Transform
    channel_mask: Bool[np.ndarray, "n_modes_mask n_omega_mask"]

    def __post_init__(self) -> None:
        """Check the record on construction (:meth:`validate`).

        Raises
        ------
        TranslationError
            As :meth:`validate` does.
        """
        self.validate()

    def validate(self) -> None:
        """Refuse a transform without the general modal tables.

        Raises
        ------
        TranslationError
            If ``transform.modal_tables`` is absent, or the mask is not one Boolean
            row per channel of the tables.
        """
        tables = self.transform.modal_tables
        if tables is None:
            raise TranslationError(
                "a general modal route carries transform.modal_tables, and this "
                "transform has none"
            )
        mask = np.asarray(self.channel_mask)
        if mask.dtype != np.bool_ or mask.ndim != 2 or mask.shape[0] != tables.n_modes:
            raise TranslationError(
                f"a general modal route's channel_mask is one Boolean row per channel, "
                f"shape ({tables.n_modes}, n_omega); got {mask.dtype} {mask.shape}"
            )

    def absent_energy(
        self, state: Complex[np.ndarray, "n_modes n_pol n_omega"]
    ) -> Float[np.ndarray, " n_modes"]:
        """Return the sum of ``|a|^2`` each channel holds where it is absent.

        The active bins outside a channel's row of :attr:`channel_mask`, below its
        limit, in the units of the state squared: what a launch would put where the
        channel holds no physics (SEP 55). The first row is the whole active band,
        and a bin outside it is every route's to mask and none of this.

        Parameters
        ----------
        state : numpy.ndarray
            A state on the route, shape ``(n_modes, n_pol, n_omega)``.

        Returns
        -------
        numpy.ndarray
            One sum per channel, float64.
        """
        mask = np.asarray(self.channel_mask)
        absent = (mask[0] & ~mask)[:, None, :]
        return np.sum(np.abs(state) ** 2 * absent, axis=(1, 2))


@dataclass(frozen=True, eq=False)
class SpatialRoute:
    """Free space on a transverse grid of one of four kinds.

    Attributes
    ----------
    kind : {'radial', 'cartesian', 'planar', 'line'}
        The transverse grid: Hankel, two-dimensional Cartesian, the hybrid planar slab
        transform, or a Cartesian grid one sample wide in y. It equals
        :func:`spatial_kind` of the transform's geometry.
    transform : solprop.translate.modal.Transform
        A transform with a spatial ``geometry``.
    flux : solprop.translate.spatial.FluxPlan
        The plane measure every spatial statistic is weighted by (SEP 34).
    transverse : solprop.spatial_absorber.SpatialAbsorberDesign or None, optional
        The resolved transverse boundary (SEP 40); ``None`` for none.

    Raises
    ------
    TranslationError
        If the transform has no geometry or the kind is not the geometry's.
    """

    kind: SpatialKind
    transform: Transform
    flux: FluxPlan
    transverse: SpatialAbsorberDesign | None = None

    def __post_init__(self) -> None:
        """Check the record on construction (:meth:`validate`).

        Raises
        ------
        TranslationError
            As :meth:`validate` does.
        """
        self.validate()

    def validate(self) -> None:
        """Check the kind against the transform's geometry.

        Raises
        ------
        TranslationError
            Naming the disagreement.
        """
        geometry = self.transform.geometry
        if geometry is None:
            raise TranslationError(
                "a spatial route carries a transform with a spatial geometry"
            )
        if not isinstance(
            self.flux, FluxPlan
        ):  # pragma: no cover - refused by the annotation where it is checked
            raise TranslationError(
                "a spatial route requires its plane measure (flux), a FluxPlan"
            )
        actual = spatial_kind(geometry)
        if self.kind != actual:
            msg = f"a {self.kind!r} spatial route carries a {actual!r} geometry"
            raise TranslationError(msg)


@dataclass(frozen=True, eq=False)
class CrystalRoute:
    """A second-order crystal: forward branch amplitudes on a crystal's tables.

    SEP 8 section 6.5. The state's two polarisation slots are the two forward branches
    of each column, and every reader of the state goes through `tables`. There is no
    plane measure (``FluxPlan``): the equal-flux branches carry the common
    ``epsilon_0 c / 2`` measure with the grid's own weights.

    Attributes
    ----------
    kind : {'plane_wave', 'line', 'cartesian'}
        The transverse grid: the one-node plane wave
        (:func:`solprop.translate.crystal_tables.plane_wave_transform`), a Cartesian
        grid one sample wide in y, or a two-dimensional Cartesian grid. It is read off
        the transform: no geometry is the plane wave, a free geometry one sample wide
        in y a line, and any other free geometry Cartesian.
    transform : solprop.translate.modal.Transform
        The plane wave's one-node modal transform, or a free transform.
    tables : solprop.translate.crystal_tables.CrystalTables
        The branch field map, mask and the rest of the route's leaf; column ``c`` is
        solved at ``q = 0.0 - k^(s)_c`` of the transform's stored axes, ``x`` fastest.
    transverse : solprop.spatial_absorber.SpatialAbsorberDesign or None, optional
        The resolved transverse boundary (SEP 40) of a line or Cartesian grid;
        ``None`` for none, and always on the plane wave, which has no transverse axis.

    Raises
    ------
    TranslationError
        If the transform is not one a crystal runs on, the kind is not the
        transform's, the tables are invalid or were solved elsewhere than at
        ``0.0 - k^(s)``, or the plane wave carries a transverse design.
    """

    kind: CrystalKind
    transform: Transform
    tables: CrystalTables
    transverse: SpatialAbsorberDesign | None = None

    def __post_init__(self) -> None:
        """Check the record on construction (:meth:`validate`).

        Raises
        ------
        TranslationError
            As :meth:`validate` does.
        """
        self.validate()

    def validate(self) -> None:
        """Check the kind, the tables and their columns against the transform.

        Raises
        ------
        TranslationError
            Naming the disagreement.
        """
        actual = _crystal_kind(self.transform)
        if self.kind != actual:
            msg = f"a {self.kind!r} crystal route carries a {actual!r} transform"
            raise TranslationError(msg)
        self.tables.validate()
        if actual == "plane_wave" and self.transverse is not None:
            raise TranslationError(
                "a plane-wave crystal route has no transverse axis for a boundary to "
                "act on; transverse must be None"
            )
        self._check_q()
        self._check_weights()

    def _check_q(self) -> None:
        """Check each column was solved at ``q = 0.0 - k^(s)`` (SEP 8 section 6.4).

        Exactly, sign bits included: the anchor column is solved at +0.0, and a table
        built at +k^(s) differs from one at -k^(s) for a tilted biaxial crystal and at
        the Nyquist column, which has no +k^(s) partner on the grid.
        """
        expected = _solved_q(self.transform)
        q = self.tables.q
        if q.shape != expected.shape:
            msg = (
                f"the crystal route's tables.q has shape {q.shape}, and the transform "
                f"has {expected.shape[0]} columns, expected {expected.shape}"
            )
            raise TranslationError(msg)
        differs = np.any(
            (q != expected) | (np.signbit(q) != np.signbit(expected)), axis=1
        )
        if np.any(differs):
            column = int(np.flatnonzero(differs)[0])
            got = tuple(float(v) for v in q[column])
            want = tuple(float(v) for v in expected[column])
            sign = " (the sign of zero)" if np.array_equal(q[column], want) else ""
            msg = (
                "the crystal route's tables.q must be 0.0 - k^(s) of the transform's "
                f"stored axes, x fastest; column {column} holds {got!r} and must hold "
                f"{want!r}{sign}"
            )
            raise TranslationError(msg)

    def _check_weights(self) -> None:
        """Check the column weights and ramp rates are the grid's and the design's.

        The column weight is the grid's spectral weight (1 on the plane wave), and
        the transverse rate is the design's ramp rate on the columns, or zero without
        a design: each exactly, as the tables are built from them.
        """
        geometry = self.transform.geometry
        weight = np.ones(1) if geometry is None else geometry.spectral_weights
        if not np.array_equal(self.tables.column_weight, weight):
            msg = (
                "the crystal route's tables.column_weight must equal the grid's "
                f"spectral weights over its {weight.size} columns"
            )
            raise TranslationError(msg)
        design = self.transverse
        rate = (
            np.zeros(self.tables.transverse_rate.shape)
            if design is None
            else design.ramp_rate
        )
        if not np.array_equal(self.tables.transverse_rate, rate):
            source = (
                "zero without a transverse design"
                if design is None
                else ("the transverse design's ramp_rate")
            )
            msg = f"the crystal route's tables.transverse_rate must be {source}"
            raise TranslationError(msg)


def _crystal_kind(transform: Transform) -> CrystalKind:
    """Return the crystal kind a transform is (SEP 8 sections 6.4, 6.5), or refuse it.

    No geometry is the plane wave's one-node transform; a free geometry one sample wide
    in y is a line, and any other free geometry Cartesian.
    """
    geometry = transform.geometry
    if geometry is None:
        if transform.kind != "modal" or transform.modal_tables is not None:
            msg = (
                "a crystal route carries a free transform or the plane wave's "
                f"one-node modal one, not a {transform.kind!r} one"
            )
            raise TranslationError(msg)
        if transform.n_nodes != 1 or transform.n_modes != 1:
            msg = (
                "the plane wave's transform has one node and one mode, got "
                f"{transform.n_nodes} node(s) and {transform.n_modes} mode(s)"
            )
            raise TranslationError(msg)
        return "plane_wave"
    if geometry.kind != "free":
        msg = (
            "a crystal route carries a free transform or the plane wave's one-node "
            f"modal one, not a {geometry.kind!r} one"
        )
        raise TranslationError(msg)
    return "line" if geometry.shape[1] == 1 else "cartesian"


def _solved_q(transform: Transform) -> Float[np.ndarray, "n_modes 2"]:
    """Return where each column is solved, ``0.0 - k^(s)``, ``x`` fastest (SEP 8 6.4).

    ``0.0 - k`` rather than ``-k``: it gives ``+0.0`` for ``k = 0``, never ``-0.0``.
    """
    geometry = transform.geometry
    if geometry is None:
        return np.zeros((1, 2))
    k_x, k_y = geometry.spectral_axes
    n_x, n_y = geometry.shape
    return np.column_stack((0.0 - np.tile(k_x, n_y), 0.0 - np.repeat(k_y, n_x)))


type Route = ModalRoute | GeneralRoute | SpatialRoute | CrystalRoute
"""The closed union of route descriptions."""


def route_name(route: object) -> str:
    """Return the name a refusal gives a route.

    Parameters
    ----------
    route : object
        The route: a variant of ``Route``, or anything else a refusal names.

    Returns
    -------
    str
        ``"modal"``, ``"general modal"``, ``"<kind> spatial"`` or, for a crystal route,
        ``"plane-wave crystal"``, ``"line crystal"`` or ``"Cartesian crystal"``, with
        ``" with TDSE"`` for the modal route's extension; any other object's type
        name.
    """
    match route:
        case ModalRoute(tdse=None):
            return "modal"
        case ModalRoute():
            return "modal with TDSE"
        case GeneralRoute():
            return "general modal"
        case SpatialRoute(kind=kind):
            return f"{kind} spatial"
        case CrystalRoute(kind=kind):
            return _CRYSTAL_NAMES[kind]
        case _:
            # A variant this release does not know, named by its type for a refusal.
            return type(route).__name__


def tdse_of(route: Route) -> TDSESource | None:
    """Return the modal route's TDSE extension, or ``None`` on every other route.

    Parameters
    ----------
    route : Route
        The route.

    Returns
    -------
    TDSESource or None
        The extension, when the route is a modal one carrying it.
    """
    match route:
        case ModalRoute(tdse=source):
            return source
        case _:
            return None


def flux_of(route: Route) -> FluxPlan | None:
    """Return a spatial route's plane measure, or ``None`` on every other route.

    Parameters
    ----------
    route : Route
        The route.

    Returns
    -------
    solprop.translate.spatial.FluxPlan or None
        The plane measure, which every spatial route carries; a crystal route has
        none.
    """
    match route:
        case SpatialRoute(flux=flux):
            return flux
        case _:
            return None


def transverse_of(route: Route) -> SpatialAbsorberDesign | None:
    """Return a spatial or crystal route's transverse boundary, or ``None``.

    Parameters
    ----------
    route : Route
        The route.

    Returns
    -------
    solprop.spatial_absorber.SpatialAbsorberDesign or None
        The resolved design, ``None`` on a modal route or without a boundary.
    """
    match route:
        case SpatialRoute(transverse=design) | CrystalRoute(transverse=design):
            return design
        case _:
            return None


def crystal_tables_of(route: Route) -> CrystalTables | None:
    """Return a crystal route's tables, or ``None`` on every other route.

    Parameters
    ----------
    route : Route
        The route.

    Returns
    -------
    solprop.translate.crystal_tables.CrystalTables or None
        The crystal route's leaf.
    """
    match route:
        case CrystalRoute(tables=tables):
            return tables
        case _:
            return None


def tdse_descriptor(route: Route) -> TDSEDescriptor | None:
    """Return the TDSE extension's scientific identity, or ``None`` without one.

    Parameters
    ----------
    route : Route
        The route.

    Returns
    -------
    solprop.translate.tdse.TDSEDescriptor or None
        The descriptor of the modal route's TDSE extension.
    """
    source = tdse_of(route)
    return None if source is None else source.descriptor
