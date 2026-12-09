# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Build a general modal guide from a vector provider, sampled over frequency and z.

:class:`ModalGuide` pairs a :class:`~solprop.modes.vector.ModalProvider` with the
ordered mode collection and the material regions a general modal run propagates.
:meth:`ModalGuide.from_provider` samples the provider into tracked tables
(:mod:`solprop.modes.tables`) and, for a moving geometry, along its path
(:mod:`solprop.modes.path`), and records what it solved on and measured in
:class:`ModalSampling` and its :class:`~solprop.modes.path.ModalPath`. Each channel is a
:class:`ProviderChannelMode`, carrying its sampled dispersion and the
:class:`ChannelSource` it can be solved again from; the guide's tables are checked
against the provider to :data:`PROVIDER_BETA_RTOL`. A guide built with
``cutoff="drop"`` carries each channel over the part of the band where a
:class:`~solprop.modes.vector.PartialModalProvider` certifies it, from its limit up,
and reports each limit as a :class:`ChannelLimit` (SEP 55). The basis declarations
(:class:`ChannelBasis`, :func:`circular_pair`, :func:`provider_channels`) are
re-exported from :mod:`solprop.modes.vector`, and the path record :class:`ModalPath`
from :mod:`solprop.modes.path`.
"""

import math
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal, cast

import numpy as np
from jaxtyping import Complex, Float

from solprop._display import Displayed, engineering, line
from solprop._ownership import frozen_copy
from solprop._process import host_blas
from solprop.constants import C
from solprop.exceptions import ChannelSupportWarning, ModeError
from solprop.grid import TimeGrid
from solprop.modes.collection import ModeCollection
from solprop.modes.material import (
    JsonValue,
    MaterialRegion,
    PermittivityLaw,
    quantised_measurement,
)
from solprop.modes.path import (
    PATH_RTOL_FLOOR,
    ModalPath,
    path_rule,
    path_snapshot,
    sample_modal_path,
)
from solprop.modes.protocol import ChannelLabel, CrossSection, PolarisationComponent
from solprop.modes.stepindex import StepIndexMode
from solprop.modes.stepindex_vector import StepIndexProvider
from solprop.modes.tables import (
    MIN_SUPPORT_KNOTS,
    DenseModalTable,
    align_modal_sample,
    apply_channel_basis,
    area_knot,
    channel_area,
    channel_index_table,
    generator_is_coupled,
    raised_supports,
    sample_modal_table,
    solved_in_table_basis,
)
from solprop.modes.tabulated import IndexTable
from solprop.modes.vector import (
    BASIS_UNITARY_ATOL,
    ChannelBasis,
    ModalNodeRule,
    ModalProvider,
    ModalSample,
    PartialModalProvider,
    circular_pair,
    provider_channels,
)
from solprop.profiles import FromCallable, ZProfile, as_profile

__all__ = [
    "BASIS_UNITARY_ATOL",
    "DEFAULT_CUTOFF_COLLAR",
    "EDGE_BAND_WIDTH",
    "EDGE_WARNING_FRACTION",
    "LIMIT_GAP_POINTS",
    "PROVIDER_BETA_RTOL",
    "ChannelBasis",
    "ChannelLimit",
    "ChannelSource",
    "ModalGuide",
    "ModalPath",
    "ModalSampling",
    "ProviderChannelMode",
    "circular_pair",
    "edge_bands",
    "provider_channels",
]

DEFAULT_CUTOFF_COLLAR = 0.0
"""The channel collar's relative width a guide takes by default: none (SEP 55, Q1).

Measured on a graded-index guide with light across a raised limit: every width tried
(0.01 to 0.1) moved the run further from the same guide with full supports, because
the collar absorbs the light that lives just above the limit, and it lowered the
temporal window's edge energy only by removing that light. A collar stands for the
radiation of a mode driven to cut-off, which a guide whose limits move needs; a fixed
guide does better without one."""

EDGE_BAND_WIDTH = 0.02
"""The relative width ``epsilon`` of the edge band ``[w_m, w_m (1 + epsilon))``.

The band above a channel's limit whose energy a run records as ``edge_energy`` and
warns of (SEP 55, section 4.4 and Q4), and never narrower than one bin. It does not
follow the channel collar.

Measured on the GRIN fixture with three channels, LP0,2 and LP0,3 raised together to
six limits between 0.81 and 1.02 of the carrier, under Gaussian spectra of relative
widths 0.02, 0.04 and 0.08 (18 runs of a millimetre): the edge fraction at the end
against the raised channels' departure from the full guide. At 0.02 the two track
each other with a log-log correlation of 0.98 (0.995 at 0.01, which is about one bin
of that grid and so a statement about the grid; 0.94 at 0.05, which reaches into the
light that is faithfully carried)."""

EDGE_WARNING_FRACTION = 1e-3
"""The fraction of a plane's energy in one channel's edge band above which a run warns.

With :data:`EDGE_BAND_WIDTH`, it divided the runs of that measurement cleanly: every run
above it departed from the full guide by at least 8e-3 of the raised channels' field,
and every run below by at most 1.3e-3."""

PROVIDER_BETA_RTOL = 1e-6
"""Largest relative disagreement a guide admits between its tables and its provider.

:meth:`ModalGuide.from_provider` reads each channel's propagation constant out of
a tracked dense table and then asks the provider again, at the entrance frequency
and at three frequencies the table did not sample -- midway across the first, the
middle and the last gap between knots. The held-out ones are what means something:
they measure the frequency interpolation the table performs, which is the model
the guide's linear operator will use, and the ends of a band are where a
not-a-knot cubic is worst.

It certifies **``beta`` alone**. ``beta_1`` is the interpolant's and is not checked
against anything here; ``beta_2`` is uncertified and diagnostic
(:class:`ProviderChannelMode`).

The margin is measured, with this guard's own quantity on the reference parabolic
sector of ``tests/modes/test_modal_tables.py``, by a development study of the
provider-table derivatives. At the frequency the
guard tests: 1.11e-12 over a +-2 % band with five knots, 7.03e-14 with nine,
1.96e-8 over +-20 % with four knots and 2.08e-7 over +-40 % with four. So 1e-6 has
orders of margin on any band a run would use and **a factor of five** on the
widest band measured at the middle gap. Taken over every knot midpoint, that widest
case reaches 3.10e-6 at an end gap, above this budget, which is why the guard now
samples the first and the last gap as well: a four-knot table over +-40 % is
refused, and needs more knots.
"""


@dataclass(frozen=True, eq=False)
class ChannelSource:
    """What a provider channel is solved again from: its provider, index and rule.

    A :class:`ProviderChannelMode` is a sampled snapshot, and some questions need
    the fields again at a frequency or a position the snapshot did not keep -- a
    scalar model's effective area **at its pump**, above all.
    :meth:`ModalGuide.from_provider` gives every channel one, so that the
    channel can ask the provider itself rather than its caller reaching into the
    translation layer.

    Attributes
    ----------
    provider : ModalProvider
        The guide's full-vector provider.
    index : int
        The channel's index on the provider's mode axis, after `basis`, from zero.
    nodes : ModalNodeRule
        The rule the guide was sampled on: the entrance rule of a moving guide,
        which the provider is asked for again at every position
        (:func:`solprop.modes.path.path_rule`).
    z : float
        The position in m the snapshot, or a moving guide's entrance, was solved at.
    basis : ChannelBasis or None
        The guide's declared change of channel basis, applied to every fresh solve
        before the channel is read, or ``None`` for the provider's own.
    """

    provider: ModalProvider
    index: int
    nodes: ModalNodeRule
    z: float
    basis: ChannelBasis | None = None


@dataclass(frozen=True, eq=False)
class ProviderChannelMode(Displayed):
    """One labelled channel of a modal provider, carrying its sampled dispersion.

    The dispersion carrier the ordered ``modes`` of a :class:`ModalGuide` need for a
    provider that solves its own fields: its index comes from the table bridge
    (:func:`solprop.modes.tables.sample_provider_table`), and its identity
    is the provider's own channel label. It is **not** a second mode solver behind a
    :class:`~solprop.modes.protocol.Mode` interface, and it has no transverse profile
    of its own: :meth:`field` refuses, because the physical fields of this channel are
    the provider's three-component E and H, not two real transverse components.

    **What is certified and what is not.** :meth:`ModalGuide.from_provider` certifies
    ``beta`` and nothing else: it compares the table's propagation constant with a
    fresh provider solve at the entrance and at one held-out frequency, against
    :data:`PROVIDER_BETA_RTOL`. ``beta_1`` is the interpolant's own derivative, and
    nothing checks it at construction; measured held-out against fresh-solve
    five-point differences on the reference parabolic sector it is 4.4e-13 relative
    at nine knots over a +-2 % band. ``beta_2`` -- what
    :func:`solprop.modes.base.beta2` differences out of that derivative, and so what
    :func:`solprop.modes.base.zdw`, :func:`solprop.tools.soliton.dispersion_length` and
    :func:`solprop.tools.soliton.soliton_order` are given for this channel -- is
    **diagnostic only and uncertified**: on the same sector and the same held-out
    frequencies it is 2.8e-2 relative at nine knots, 3.2e-3 at seventeen and 2.1e-3
    at thirty-three over +-2 %, and worse than unity over a +-20 % band at any knot
    count measured. A table's cubic reproduces a nearly constant group delay to
    twelve digits and still has no useful curvature; read ``beta_2`` here as an
    order of magnitude, and take a dispersion length or a soliton order from it as
    the same (measured by a development study of the provider-table derivatives).

    Attributes
    ----------
    table : solprop.modes.tabulated.IndexTable
        Snapshot of this channel's complex index, with the interpolant's slopes.
    label : ChannelLabel
        The provider's own label for this channel.
    outer_radius : float
        Positive radius in m of the provider's declared physical domain, shared by
        every channel of one guide, so that a collection has one cross-section.
    area : float
        Positive surrogate effective area in m²
        (:func:`solprop.modes.tables.channel_area`) at the **median knot**
        of the band the guide was sampled on, the middle of that band. The table's
        ``source_identity["channel_area_omega"]`` names that frequency. The
        frequency is part of the number: on the reference parabolic sector the
        lowest knot's area is 2.0 %, 25 % and 66 % above the median knot's over
        +-2 %, +-20 % and +-40 % bands. On a moving guide, the entrance's.
    path : ModalPath or None
        How a guide whose geometry moves was sampled along z, or ``None`` for a
        snapshot. With it the channel is **not** z-constant:
        its index and its surrogate area are the path's, interpolated between the
        sampled positions exactly as the run's maps are.
    path_tables : tuple of IndexTable
        The channel's index table at every position of `path`, in
        :attr:`ModalPath.positions` order flattened; empty for a snapshot.
    path_areas : tuple of float
        Its surrogate area at every position of `path`, in m², same order; empty
        for a snapshot.
    limit : float or None
        The channel's limit in rad/s when it is absent from the lower part of its
        guide's band, the first frequency of `table` (SEP 55); ``None`` for a
        channel with the guide's whole band. A run carries the channel over the
        bins from its limit up only (:func:`solprop.linear.channel_band`).
    collar : float
        The relative width of the channel collar above its limit (SEP 55 §4.4,
        :func:`solprop.boundaries.channel_collar_rate`); zero for none, and zero on
        a channel with no limit.
    source : ChannelSource or None
        The provider, index and rule the channel can be solved again from, set by
        :meth:`ModalGuide.from_provider`; ``None`` for a channel built by hand,
        which then cannot answer :meth:`solved_area`. A live handle, not
        configuration: it is left out of the channel's serialised record, since
        the run records the provider's identity beside its channels.
    """

    table: IndexTable
    label: ChannelLabel
    outer_radius: float
    area: float
    path: ModalPath | None = None
    path_tables: tuple[IndexTable, ...] = ()
    path_areas: tuple[float, ...] = ()
    limit: float | None = None
    collar: float = 0.0
    source: ChannelSource | None = field(default=None, metadata={"record": False})

    def __repr__(self) -> str:
        """Return a one-line description: the channel and the domain.

        Returns
        -------
        str
            For example ``ProviderChannelMode(TE0,1, 50 um domain)``.
        """
        return line(
            "ProviderChannelMode",
            [
                ("", self.label.display_label),
                ("", f"{engineering(self.outer_radius, 'm')} domain"),
            ],
        )

    def _describe(self) -> tuple[str, list[tuple[str, object]]]:
        """Return the title and rows of the printed block.

        - Returns: the title and ``(key, value)`` rows.
        """
        low, high = self.table.wavelength_range
        return f"ProviderChannelMode: {self.label.display_label}, from a provider", [
            ("family", self.label.family),
            ("support", f"{engineering(low, 'm')} to {engineering(high, 'm')}"),
            ("domain", engineering(self.outer_radius, "m")),
            ("effective area", f"{self.area * 1e12:.4g} um^2"),
        ]

    def __post_init__(self) -> None:
        """Check the declared domain and area.

        Raises
        ------
        ModeError
            If the domain radius or the effective area is not positive and finite,
            or a limit is not the first frequency of the channel's table.
        """
        for name, value in (
            ("outer_radius", self.outer_radius),
            ("area", self.area),
            *(("path_areas", one) for one in self.path_areas),
        ):
            if not np.isfinite(value) or value <= 0:
                raise ModeError(f"{name} must be positive and finite, got {value!r}")
        if self.limit is not None and (
            self.path is not None
            or self.limit != float(np.asarray(self.table.omega)[0])
        ):
            raise ModeError(
                f"a channel's limit is the first frequency of its own table, "
                f"{float(np.asarray(self.table.omega)[0]):.6e} rad/s, on a guide that "
                f"does not move; got {self.limit!r}"
            )
        if (
            not math.isfinite(self.collar)
            or self.collar < 0.0
            or (self.collar and self.limit is None)
        ):
            raise ModeError(
                "a channel collar's width is non-negative and finite, and a channel "
                f"has one only above a limit; got {self.collar!r} with limit "
                f"{self.limit!r}"
            )
        count = 0 if self.path is None else self.path.positions.size
        if len(self.path_tables) != count or len(self.path_areas) != count:
            raise ModeError(
                f"a provider channel carries one index table and one area per position "
                f"of its path, {count} of each, and got {len(self.path_tables)} and "
                f"{len(self.path_areas)}"
            )

    @property
    def support(self) -> tuple[float, float]:  # numpydoc ignore=RT01
        """Band the channel is present over, ``(lower, upper)`` in rad/s.

        Its limit and the top of the guide's band: the whole band for a channel
        with full support, from its limit up for one a guide built with
        ``cutoff="drop"`` or ``limits`` carries over part of it. Its index is
        tabulated over this band alone, and a caller that asks for ``beta``
        anywhere is restricted to it (:func:`solprop.modes.base.zdw`).
        """
        omega = np.asarray(self.table.omega)
        return float(omega[0]), float(omega[-1])

    @property
    def z_constant(self) -> bool:  # numpydoc ignore=RT01
        """Whether the channel is independent of position.

        ``True`` for a snapshot at one declared position; ``False`` on a guide
        whose geometry moves, whose channel carries a sampled path.
        """
        return self.path is None

    def entrance(self) -> "ProviderChannelMode":
        """Return this channel's snapshot at the entrance, with no path.

        What a moving guide's cumulative ``Phi`` is carried by: the run puts one
        reference channel's entrance dispersion in ``Phi`` and every channel's
        departure from it, the motion included, in the coupled flow
        (``solprop.translate.assembly._general_assembly``).

        Returns
        -------
        ProviderChannelMode
            The same channel, z-constant, with its entrance table and area.
        """
        return ProviderChannelMode(
            self.table, self.label, self.outer_radius, self.area, source=self.source
        )

    @property
    def area_path(self) -> ZProfile | None:  # numpydoc ignore=RT01
        """Surrogate area along a moving guide's path, m².

        Declared under the cross-section name a moving mode declares its area by
        (:data:`solprop.modes.protocol.GEOMETRY_PATH_NAMES`), so that the tables of
        a run split on the path's section edges, where the interpolant's slope may
        jump.

        ``None`` for a snapshot.
        """
        path = self.path
        if path is None:
            return None
        edges = path.z_edges
        return FromCallable(
            _PathArea(self),
            (float(edges[0]), float(edges[-1])),
            np.asarray(edges[1:-1], dtype=float),
        )

    def _along(self, values: Sequence[np.ndarray], z: float) -> np.ndarray:
        """Interpolate per-position values of this channel's path at one position.

        - ``z``: position in m.
        """
        path = self.path
        assert path is not None
        return path.interpolate(np.asarray(values), z)

    @property
    def scale_invariant(self) -> bool:  # numpydoc ignore=RT01
        """Whether the profile scales exactly with a core radius.

        Always ``False``: a provider channel has no scaling law, and its
        normalised frequency changes with the geometry.
        """
        return False

    @property
    def azimuthal_order(self) -> int:  # numpydoc ignore=RT01
        """The label's azimuthal order, or zero where it has none."""
        return self.label.azimuthal_order or 0

    @property
    def channel_label(self) -> ChannelLabel:  # numpydoc ignore=RT01
        """The provider's own label for this channel.

        The label the provider published in its identity.
        """
        return self.label

    def principal_component(self, z: float = 0.0) -> PolarisationComponent | None:
        """Declare that a vector channel needs both transverse components.

        Parameters
        ----------
        z : float, optional
            Position in m; ignored, the snapshot is one position.

        Returns
        -------
        None
            Always ``None``.
        """
        del z
        return None

    def neff(
        self, omega: Float[np.ndarray, " n_omega"], z: float = 0.0
    ) -> Complex[np.ndarray, " n_omega"]:
        """Return the tabulated complex effective index.

        Parameters
        ----------
        omega : numpy.ndarray
            Positive angular frequencies in rad/s inside the table, shape (n_omega,).
        z : float, optional
            Position in m; ignored for a snapshot, interpolated along a moving
            guide's path.

        Returns
        -------
        numpy.ndarray
            ``n_eff(omega)``, complex, shape (n_omega,).
        """
        if self.path is None:
            return self.table.neff(omega)
        return self._along([table.neff(omega) for table in self.path_tables], z)

    def neff_minus_one(
        self, omega: Float[np.ndarray, " n_omega"], z: float = 0.0
    ) -> Complex[np.ndarray, " n_omega"]:
        """Return ``n_eff - 1`` formed without cancellation.

        Parameters
        ----------
        omega : numpy.ndarray
            Positive angular frequencies in rad/s inside the table, shape (n_omega,).
        z : float, optional
            Position in m; ignored for a snapshot, interpolated along a moving
            guide's path.

        Returns
        -------
        numpy.ndarray
            ``n_eff - 1``, complex, shape (n_omega,), the first of the table's
            refractivity pair; its second is the derivative
            :meth:`dneff_domega` returns.
        """
        if self.path is None:
            return self.table.refractivity(omega)[0]
        return self._along(
            [table.refractivity(omega)[0] for table in self.path_tables], z
        )

    def dneff_domega(
        self, omega: Float[np.ndarray, " n_omega"], z: float = 0.0
    ) -> Complex[np.ndarray, " n_omega"]:
        """Return the frequency derivative of the effective index.

        It is the **interpolant's**, not an analytic model derivative (ADR-006): a
        provider declares no closed form, so the table carries the slopes of the
        dense generator interpolant and this differentiates them. Nothing certifies
        it: :func:`solprop.modes.tables.validate_modal_table` measures no
        frequency derivative, and
        :meth:`ModalGuide.from_provider` checks ``beta`` alone. Measured held-out
        against fresh-solve five-point differences on the reference parabolic
        sector, the ``beta_1`` it gives is 4.4e-13 relative at nine knots over a
        +-2 % band; the second derivative taken from it is a diagnostic
        (:class:`ProviderChannelMode`).

        Parameters
        ----------
        omega : numpy.ndarray
            Positive angular frequencies in rad/s inside the table, shape (n_omega,).
        z : float, optional
            Position in m; ignored for a snapshot, interpolated along a moving
            guide's path.

        Returns
        -------
        numpy.ndarray
            ``d n_eff / d omega`` in s/rad, complex, shape (n_omega,).
        """
        if self.path is None:
            return self.table.dneff_domega(omega)
        return self._along([table.dneff_domega(omega) for table in self.path_tables], z)

    def aeff(self, z: float = 0.0) -> float:
        """Return the declared surrogate effective area.

        Parameters
        ----------
        z : float, optional
            Position in m; ignored for a snapshot, interpolated along a moving
            guide's path.

        Returns
        -------
        float
            ``A_eff`` in m², the scalar surrogate of
            :func:`solprop.modes.tables.channel_area` at the median knot
            of the sampled band (``source_identity["channel_area_omega"]``), not
            the nonlinear coefficient of this vector channel and not a function of
            frequency: a scalar route has one area and this is the one declared.
        """
        if self.path is None:
            return self.area
        return float(self._along([np.asarray(one) for one in self.path_areas], z))

    def solved_area(self, omega: float, z: float = 0.0) -> float:
        """Return the surrogate effective area from a fresh provider solve.

        The same definition as :attr:`area` and :meth:`aeff` --
        :func:`solprop.modes.tables.channel_area`, ``(int |E|^2 dA)^2 /
        int |E|^4 dA`` over the three Cartesian components, the longitudinal one
        included -- but at the frequency asked for rather than at the median knot of
        the sampled band, which is where a scalar model's pump usually is not. The
        provider is solved at `omega` on the guide's own rule: the sampling rule
        for a snapshot, and for a moving guide the rule the provider builds at `z`
        on the same request (:func:`solprop.modes.path.path_rule`), which
        is the rule the path's own samples were taken on. The declared channel
        basis is applied first; no tracking gauge is, so a channel inside a
        degenerate block that no basis declares has the provider's own member of
        that block.

        Parameters
        ----------
        omega : float
            Positive angular frequency in rad/s, inside the provider's domain.
        z : float, optional
            Position in m; ignored for a snapshot, which is solved where it was
            sampled.

        Returns
        -------
        float
            ``A_eff`` in m².

        Raises
        ------
        ModeError
            If the channel carries no :class:`ChannelSource`, or the provider
            refuses the frequency or the position.
        """
        source = self.source
        if source is None:
            raise ModeError(
                f"{self.label.display_label} was built without its provider, so its "
                "area cannot be solved again: build the guide with "
                "ModalGuide.from_provider, or pass the area explicitly"
            )
        if self.path is None:
            position, rule = source.z, source.nodes
        else:
            position = float(z)
            rule = path_rule(source.provider, source.nodes, position)
        lower = self.support[0]
        if self.path is None and isinstance(source.provider, PartialModalProvider):
            # A channel present at `omega` is solved with the channels the provider
            # certifies there, so a higher channel's cut-off does not refuse it.
            sample = source.provider.solve_partial(float(omega), position, nodes=rule)
            if not sample.valid[source.index]:
                raise ModeError(
                    f"{self.label.display_label} is not certified at "
                    f"{float(omega):.6e} rad/s, below its limit {lower:.6e} rad/s"
                )
        else:
            sample = source.provider.solve(float(omega), position, nodes=rule)
        if source.basis is not None:
            sample = apply_channel_basis(sample, source.basis)
        return channel_area(sample, rule, source.index)

    def area_at(self, omega: float) -> float | ZProfile:
        """Return the surrogate area at one frequency, along z for a moving guide.

        :meth:`solved_area` at every position the channel's own area is sampled at:
        once for a snapshot, and at each position of a moving guide's
        :attr:`path` -- the positions :attr:`path_areas` holds -- interpolated
        between them exactly as :attr:`area_path` interpolates the median-knot
        areas, with the same span and the same section edges. It is what
        :meth:`solprop.nonlinear.gnlse.SpecifiedMode.from_mode` hands a scalar
        model given the pump's `wavelength`.

        Parameters
        ----------
        omega : float
            Positive angular frequency in rad/s, inside the provider's domain.

        Returns
        -------
        float or solprop.profiles.ZProfile
            The area in m², a number for a snapshot and a path along z for a
            moving guide.

        Raises
        ------
        ModeError
            As :meth:`solved_area`.
        """
        path = self.path
        if path is None:
            return self.solved_area(omega)
        areas = tuple(
            self.solved_area(omega, z) for z in path.positions.ravel().tolist()
        )
        edges = path.z_edges
        return FromCallable(
            _SolvedPathArea(path, areas),
            (float(edges[0]), float(edges[-1])),
            np.asarray(edges[1:-1], dtype=float),
        )

    def dimlimits(
        self, z: float = 0.0
    ) -> tuple[CrossSection, tuple[float, float], tuple[float, float]]:
        """Return the provider's declared physical domain.

        Parameters
        ----------
        z : float, optional
            Position in m; ignored, the snapshot is one position.

        Returns
        -------
        tuple
            ``("polar", (0, 0), (outer_radius, 2 pi))`` in m and rad, the same for
            every channel of one guide.
        """
        del z
        return "polar", (0.0, 0.0), (self.outer_radius, 2.0 * np.pi)

    def field(
        self, points: Float[np.ndarray, "n_points 2"], z: float = 0.0
    ) -> Float[np.ndarray, "n_points 2"]:
        """Refuse a two-component transverse profile this channel does not have.

        Parameters
        ----------
        points : numpy.ndarray
            Cross-section positions, shape (n_points, 2).
        z : float, optional
            Position in m.

        Returns
        -------
        numpy.ndarray
            Never returns.

        Raises
        ------
        ModeError
            Always: the physical fields of a provider channel are the provider's
            three-component E and H on its node rule, and squeezing them into two
            real transverse components would be a different, unqualified mode.
        """
        del points, z
        raise ModeError(
            f"{self.label.display_label} is a provider channel: ask its provider for "
            "the three-component E and H on a node rule; it has no two-component "
            "real transverse profile"
        )


@dataclass(frozen=True, eq=False)
class _PathArea:
    """Evaluate a moving channel's surrogate area over an array of positions."""

    channel: ProviderChannelMode

    def __call__(self, z: Float[np.ndarray, " n_z"]) -> Float[np.ndarray, " n_z"]:
        """Return the area at every position, m².

        - ``z``: positions in m.
        """
        return np.array([self.channel.aeff(float(one)) for one in np.asarray(z)])


@dataclass(frozen=True, eq=False)
class _SolvedPathArea:
    """Evaluate areas solved at a moving channel's path positions, along z."""

    path: ModalPath
    areas: tuple[float, ...]

    def __call__(self, z: Float[np.ndarray, " n_z"]) -> Float[np.ndarray, " n_z"]:
        """Return the area at every position, m².

        - ``z``: positions in m.
        """
        values = np.asarray(self.areas)
        return np.array(
            [float(self.path.interpolate(values, float(one))) for one in np.asarray(z)]
        )


def _profile_defect(
    interpolated: ModalSample,
    solved: ModalSample,
    channels: Sequence[int] | None = None,
) -> float:
    """Return the relative maximum-norm defect between two aligned samples' fields.

    ``solved`` is a fresh provider solve, already rotated onto the table's frequency
    interpolation by :func:`solprop.modes.tables.align_modal_sample`.

    - ``channels``: the channels compared, all of them for ``None``.
    - Returns: the larger of the electric and magnetic relative defects, dimensionless
      and non-negative.
    """
    pairs = (
        (interpolated.electric, solved.electric),
        (interpolated.magnetic, solved.magnetic),
    )
    if channels is not None:
        index = list(channels)
        pairs = tuple((left[..., index], right[..., index]) for left, right in pairs)
    # Neither scale can vanish: a validated sample's flux metric is positive
    # definite on its present channels, which no identically zero E or H produces.
    return max(
        float(np.max(np.abs(left - right))) / float(np.max(np.abs(right)))
        for left, right in pairs
    )


@dataclass(frozen=True)
class ChannelLimit(Displayed):
    """Where a guide's channel begins, and what its model is worth there (SEP 55).

    A channel is present from its limit, the lowest knot of its support, to the top
    of the band. The limit is where the channel's certificate is weakest and its
    basis furthest from orthonormal, so the two are reported here, before a run.

    Attributes
    ----------
    label : str
        The channel's display label.
    knot : int
        Index of the limit on the guide's frequency knots; zero for a channel with
        full support.
    omega : float
        The limit, the frequency of that knot, rad/s.
    tail_fraction : float or None
        The channel's power beyond the rule's matching radius at its limit,
        dimensionless, from the provider's certificate there (its node rule's
        ``tail_power_bound``); ``None`` where the provider's rule declares none.
    gram_defect : float
        The largest 2-norm of the channel's own column of ``W - I``, with W the
        interpolated flux Gram, over the guide's first knot gap above the limit,
        dimensionless: how far the channel is from unit power and from orthogonal
        to the others where it begins.
    """

    label: str
    knot: int
    omega: float
    tail_fraction: float | None
    gram_defect: float

    def __repr__(self) -> str:
        """Return a one-line description: the channel and its limit.

        Returns
        -------
        str
            For example ``ChannelLimit(LP0,5, from 1.75 um)``.
        """
        return line(
            "ChannelLimit",
            [
                ("", self.label),
                ("", f"from {engineering(2 * np.pi * C / self.omega, 'm')}"),
            ],
        )

    def _describe(self) -> tuple[str, list[tuple[str, object]]]:
        """Return the title and rows of the printed block.

        - Returns: the title and ``(key, value)`` rows.
        """
        return f"ChannelLimit: {self.label}", [
            ("knot", self.knot),
            ("limit", f"{self.omega:.6e} rad/s"),
            ("wavelength", engineering(2 * np.pi * C / self.omega, "m")),
            (
                "tail fraction",
                "not declared"
                if self.tail_fraction is None
                else f"{self.tail_fraction:.3e}",
            ),
            ("gram defect", f"{self.gram_defect:.3e}"),
        ]

    @property
    def text(self) -> str:  # numpydoc ignore=RT01
        """The limit in one line of a guide's printed block."""
        tail = (
            "no tail declared"
            if self.tail_fraction is None
            else f"tail {self.tail_fraction:.2e}"
        )
        return (
            f"from {engineering(2 * np.pi * C / self.omega, 'm')} "
            f"(knot {self.knot}), {tail}, Gram defect {self.gram_defect:.2e}"
        )


@dataclass(frozen=True, eq=False)
class ModalSampling(Displayed):
    """Record what a guide's channels were solved on, and what that measured.

    Everything a dense reference table of this guide is rebuilt from -- the knots,
    the position, the node rule and the declared degenerate blocks -- together with
    the profile interpolation error those knots were measured to give. A guide
    built by :meth:`ModalGuide.from_provider` carries one; a guide built from
    constructed modes does not, and cannot be propagated, because nothing declares
    the resolution its reference would be sampled at.

    Attributes
    ----------
    omega : numpy.ndarray
        The knots the provider was solved at, increasing positive angular
        frequencies in rad/s, shape (n_omega_sampling,), at least four.
    z : float
        The one position in m the snapshot was taken at.
    nodes : ModalNodeRule
        The common Cartesian rule every knot was solved on, with its own certified
        tail bound and material ownership.
    degenerate_blocks : tuple of tuple of int
        Channel indices the provider's own order declares degenerate, as the
        tracking took them.
    basis : ChannelBasis or None
        The declared unitary change of channel coordinates the reference carries
        on top of the tracking gauge, or ``None`` for the provider's own. It is
        here because it is part of *what the reference is*, exactly as the knots
        and the node rule are: a table rebuilt from this sampling without it is a
        different basis.
    profile_error : float
        Largest relative departure, in the maximum norm over nodes, components and
        channels, between the table's frequency interpolation of E and H and a
        fresh provider solve, measured at the **entrance knot**, where the table
        interpolates nothing, and at the midpoints of the first, the middle and
        the last knot gap, where a not-a-knot cubic is worst.
        Non-negative and dimensionless. It is the budget
        :func:`solprop.translate.modal_tables.modal_transform_tables` records on
        the run's own record, and it is a measurement at four frequencies, not a
        proof over the band.
    path : ModalPath or None
        How a guide whose geometry moves was sampled along z -- its sections, the
        degree its accuracy check demanded and what that measured -- or ``None``
        for a snapshot. With it `z` is the path's entrance
        and `nodes` the entrance rule, which the provider is asked for again at
        every sampled position.
    cutoff : {'drop', 'refuse'}
        What the guide did with a channel its provider could not certify at a knot:
        carried it from its limit up (``"drop"``, the default), or refused it.
    limits : tuple of tuple
        The limits raised from outside, ``(label, omega)`` pairs in rad/s in the
        guide's channel order, as declared; empty for none.
    cutoff_collar : float
        The relative width of the channel collar above each limit; zero for none.
    supports : tuple of int
        Per channel, the index on `omega` of the lowest knot of its support: zero
        for a channel with full support. Empty for a sampling built by hand, which
        then says nothing about them and is read as every channel full.
    limit_report : tuple of ChannelLimit
        Per channel, its limit, its certificate there and the Gram defect above it;
        empty for a sampling built by hand. A report, not part of the identity: it
        is measured.

    Raises
    ------
    ModeError
        If the knots are not at least four increasing positive finite values, the
        position is not finite, the profile error is negative or not finite, the
        cutoff is not one of the two, or a support is not a knot that leaves four.
    """

    omega: Float[np.ndarray, " n_omega_sampling"]
    z: float
    nodes: ModalNodeRule
    degenerate_blocks: tuple[tuple[int, ...], ...]
    profile_error: float
    basis: ChannelBasis | None = None
    path: ModalPath | None = None
    cutoff: Literal["drop", "refuse"] = "drop"
    limits: tuple[tuple[str, float], ...] = ()
    cutoff_collar: float = 0.0
    supports: tuple[int, ...] = ()
    limit_report: tuple["ChannelLimit", ...] = ()

    def __post_init__(self) -> None:
        """Adopt a read-only knot array and check it.

        Raises
        ------
        ModeError
            Naming what is out of range.
        """
        knots = frozen_copy(np.reshape(self.omega, -1), np.float64)
        if (
            knots.size < 4
            or not np.all(np.isfinite(knots))
            or knots[0] <= 0.0
            or not np.all(np.diff(knots) > 0.0)
        ):
            raise ModeError(
                "a guide's sampling knots must be at least four increasing "
                f"positive finite frequencies, got {knots}"
            )
        object.__setattr__(self, "omega", knots)
        if not np.isfinite(self.z):
            raise ModeError(f"a guide's snapshot position must be finite, got {self.z}")
        if not np.isfinite(self.profile_error) or self.profile_error < 0.0:
            raise ModeError(
                "a guide's measured profile error must be non-negative and finite, "
                f"got {self.profile_error!r}"
            )
        _check_cutoff(self.cutoff)
        _check_collar(self.cutoff_collar)
        if any(not 0 <= one <= knots.size - MIN_SUPPORT_KNOTS for one in self.supports):
            raise ModeError(
                f"a support starts at a knot that leaves at least {MIN_SUPPORT_KNOTS} "
                f"of the {knots.size}, got {list(self.supports)}"
            )

    @property
    def partial(self) -> bool:  # numpydoc ignore=RT01
        """Whether some channel is absent from part of the band."""
        return any(self.supports)

    @property
    def omega_span(self) -> tuple[float, float]:  # numpydoc ignore=RT01
        """Band the guide was solved over: lowest and highest knot, rad/s."""
        return float(self.omega[0]), float(self.omega[-1])

    @property
    def identity(self) -> Mapping[str, JsonValue]:  # numpydoc ignore=RT01
        """What a run records of this sampling, and a resume compares.

        Everything a reader needs to say **what resolution the reference was built
        at** -- the knots themselves, the snapshot position, the node rule's own
        construction and tail certificate, the declared degenerate blocks and the
        measured profile error -- and no array the rule owns by value: a rule's
        node coordinates and area weights are the megabytes
        :class:`~solprop.translate.modal_tables.ModalTransformTables` already
        describes by extent, and the rule's own ``identity`` is a mapping of
        scalars, as the run record holds it.

        The profile error is **measured**, by a dense solve and a reduction, so it
        enters at :data:`~solprop.modes.material.MEASURED_DIGITS` significant
        digits: the same guide re-solved on another BLAS differs in the last bits
        of it and in nothing else, and a resume key and a reconstruction gate must
        not refuse a run that did not change. The knots, the position, the blocks
        and a declared basis are declared and enter exactly.

        JSON-serialisable scalars and lists of scalars, stable across
        processes.

        Examples
        --------
        >>> import numpy as np
        >>> from solprop.modes.guide import ModalSampling
        >>> from solprop.modes.vector import ModalNodeRule
        >>> rule = ModalNodeRule(
        ...     np.zeros((1, 2)), np.ones(1), np.zeros(1, np.int32), {"rule": "demo"}
        ... )
        >>> sampling = ModalSampling(
        ...     np.array([1.0, 2.0, 3.0, 4.0]), 0.0, rule, ((0,),), 1e-5
        ... )
        >>> sampling.identity["n_knots"], sampling.identity["n_nodes"]
        (4, 1)
        """
        record: dict[str, JsonValue] = {
            "n_knots": int(self.omega.size),
            "omega": [float(one) for one in self.omega],
            "z": float(self.z),
            "n_nodes": int(self.nodes.weights.size),
            "nodes": dict(self.nodes.identity),
            "degenerate_blocks": [
                [int(one) for one in block] for block in self.degenerate_blocks
            ],
            "profile_error": quantised_measurement(self.profile_error),
            # At their defaults too (SEP 55): the supports are part of what the
            # reference is, and a guide's cutoff and declared limits decide them.
            "cutoff": self.cutoff,
            "limits": {label: float(omega) for label, omega in self.limits},
            "cutoff_collar": float(self.cutoff_collar),
            "supports": [float(self.omega[one]) for one in self.supports],
        }
        # Present only where one is declared, so that every general modal file
        # written without a basis keeps the identity it was stamped with and
        # still resumes. That is not a hole: a declared basis composes its
        # `gauge_id` into both `tables.gauge_id` and `metric.gauge_id`, which are
        # always in the key, so the two directions of a basis mismatch are each
        # refused by a field that is always compared.
        if self.basis is not None:
            record["basis"] = dict(self.basis.identity)
        # Present only on a moving guide, for the same reason: a snapshot's file keeps
        # the key it was stamped with, and a moving guide's is refused a resume by
        # the path that changed.
        if self.path is not None:
            record["path"] = dict(self.path.identity)
        return record

    def __repr__(self) -> str:
        """Return a one-line description, never an array.

        Returns
        -------
        str
            For example ``ModalSampling(9 knots, 1.1 to 2.5 Prad/s, 288 nodes)``.
        """
        low, high = self.omega_span
        return line(
            "ModalSampling",
            [
                ("", f"{self.omega.size} knots"),
                (
                    "",
                    f"{engineering(low, 'rad/s')} to {engineering(high, 'rad/s')}",
                ),
                ("", f"{self.nodes.weights.size} nodes"),
            ],
        )

    def _describe(self) -> tuple[str, list[tuple[str, object]]]:
        """Return the title and rows of the printed block.

        - Returns: the title and ``(key, value)`` rows.
        """
        low, high = self.omega_span
        blocks = self.degenerate_blocks
        return "ModalSampling: what a guide's channels were solved on", [
            ("knots", self.omega.size),
            ("band", f"{engineering(low, 'rad/s')} to {engineering(high, 'rad/s')}"),
            (
                "wavelengths",
                f"{engineering(2 * np.pi * C / high, 'm')} to "
                f"{engineering(2 * np.pi * C / low, 'm')}",
            ),
            ("position", engineering(self.z, "m")),
            ("nodes", self.nodes.weights.size),
            (
                "degenerate",
                "none" if not blocks else ", ".join(str(list(b)) for b in blocks),
            ),
            ("basis", "the provider's own" if self.basis is None else repr(self.basis)),
            ("profile error", f"{self.profile_error:.3e}"),
            ("path", "none (a snapshot)" if self.path is None else repr(self.path)),
            ("cutoff", self.cutoff),
            ("cutoff collar", f"{self.cutoff_collar:g}"),
            *(
                (limit.label, limit.text)
                for limit in self.limit_report
                if self.partial and limit.knot
            ),
        ]


@dataclass(frozen=True)
class ModalGuide(Displayed):
    """Associate a vector provider with the existing ordered mode collection.

    Attributes
    ----------
    field_provider : ModalProvider
        Internal-convention full-vector field provider.
    mode_collection : ModeCollection
        Physical modes and their channel labels in matching order.
    regions : tuple of MaterialRegion
        Ordered material regions owned by the guide, each declaring its own
        response (:class:`~solprop.modes.material.MaterialKerr`) or none, which
        is how a linear cladding is said to be linear.
    sampling : ModalSampling or None
        What the guide's channels were solved on, filled by
        :meth:`from_provider` and ``None`` for a guide built from constructed
        modes. A guide without it can be inspected and compared against, and
        cannot be propagated:
        :meth:`solprop.driver.simulation.Simulation.from_waveguide` refuses it by
        name, because the resolution its dense reference would be sampled at is
        nowhere declared.
    """

    field_provider: ModalProvider
    mode_collection: ModeCollection
    regions: tuple[MaterialRegion, ...]
    sampling: ModalSampling | None = None

    def __repr__(self) -> str:
        """Return a one-line description: the provider and the channel count.

        Returns
        -------
        str
            For example ``ModalGuide(StepIndexProvider(HE11, 2 regions), 1 channel)``.
        """
        count = len(self.mode_collection)
        return line(
            "ModalGuide",
            [
                ("", repr(self.field_provider)),
                ("", f"{count} channel{'' if count == 1 else 's'}"),
            ],
        )

    def _describe(self) -> tuple[str, list[tuple[str, object]]]:
        """Return the title and rows of the printed block.

        - Returns: the title and ``(key, value)`` rows.
        """
        labels = [label.display_label for label in self.mode_collection.channel_labels]
        sampling = self.sampling
        return "ModalGuide: a mode collection and its full-vector provider", [
            ("provider", repr(self.field_provider)),
            ("channels", ", ".join(labels)),
            (
                "regions",
                ", ".join(
                    f"{region.name}"
                    + (
                        ""
                        if (electronic := region.kerr or region.gas) is None
                        else f" ({electronic!r})"
                    )
                    for region in self.regions
                ),
            ),
            (
                "sampling",
                "none (built from constructed modes; cannot be propagated)"
                if sampling is None
                else repr(sampling),
            ),
            *(
                ()
                if sampling is None
                else ((limit.label, limit.text) for limit in sampling.limit_report)
            ),
        ]

    def __post_init__(self) -> None:
        """Require the provider's own regions and channels, in order and count.

        Raises
        ------
        ModeError
            If the declared regions or the ordered channel labels disagree with
            the field provider's, or if the provider names no channels.
        """
        if tuple(self.regions) != tuple(self.field_provider.regions):
            raise ModeError(
                "guide regions must be the field provider's own material regions"
            )
        declared = self.field_provider.identity.get("channels")
        if not isinstance(declared, list):
            raise ModeError(
                "a modal guide needs a provider that names its channels; "
                f"{type(self.field_provider).__name__} declares none, so the "
                "mode order cannot be checked against it"
            )
        labels = [
            dict(label.as_mapping()) for label in self.mode_collection.channel_labels
        ]
        sampling = self.sampling
        # A declared change of basis relabels the channels it mixes -- a parity
        # pair becomes a handedness pair -- so the guide's labels are then the
        # declaration's and not the provider's, and this check compares against
        # the declaration. The declaration itself was built from the provider's
        # labels, so the chain back to the provider is unbroken.
        expected = (
            list(declared)
            if sampling is None or sampling.basis is None
            else [dict(label.as_mapping()) for label in sampling.basis.labels]
        )
        if expected != labels:
            raise ModeError(
                "guide channel labels disagree with the provider's channels in "
                f"order or count: {labels} against {expected}"
            )

    @classmethod
    def from_step_index(
        cls,
        modes: Sequence[StepIndexMode],
        *,
        core: PermittivityLaw,
        cladding: PermittivityLaw,
        regions: Sequence[MaterialRegion] = (),
    ) -> "ModalGuide":
        """Build a bound provider from existing exact step-index modes.

        Parameters
        ----------
        modes : sequence of StepIndexMode
            Ordered unique bound channels of one guide.
        core : PermittivityLaw
            Core law, matching the modes' core index.
        cladding : PermittivityLaw
            Explicit exterior law, matching the modes' cladding index.
        regions : sequence of MaterialRegion, optional
            Core/exterior response ownership; empty builds two linear regions.

        Returns
        -------
        ModalGuide
            Guide with a separate full-vector physics provider.
        """
        collection = ModeCollection(modes)
        radius = modes[0].core_radius
        material_regions = tuple(regions) or (
            MaterialRegion("core", 0.0, radius, core),
            MaterialRegion("cladding", radius, None, cladding),
        )
        return cls(
            StepIndexProvider(tuple(modes), material_regions),
            collection,
            material_regions,
        )

    @classmethod
    def on_grid(
        cls,
        grid: TimeGrid,
        provider: ModalProvider,
        *,
        knots: int,
        n_r: int,
        cutoff: Literal["drop", "refuse"] = "drop",
        limits: Mapping[str | ChannelLabel, float] | None = None,
        cutoff_collar: float = DEFAULT_CUTOFF_COLLAR,
    ) -> "ModalGuide":
        """Build a guide from a provider, sampled across a time grid's active band.

        :meth:`from_provider` with its frequencies and node rule taken from the grid:
        `knots` frequencies evenly spaced from 1 % below the active band's lowest
        frequency to 1 % above its highest, so that the interpolant is never asked to
        extrapolate, and the provider's own rule at the lowest, where a bound field
        reaches furthest (:meth:`from_provider`). Both counts are the caller's: the
        general modal route refuses too few knots and warns about a marginal count
        by name, for the band it runs on.

        Parameters
        ----------
        grid : solprop.grid.TimeGrid
            The run's time grid.
        provider : ModalProvider
            Internal-convention provider naming its channels in ``identity``.
        knots : int
            Number of frequency knots, at least four.
        n_r : int
            Radial quadrature nodes per element of the provider's rule.
        cutoff : {'drop', 'refuse'}, optional
            What to do with a channel the provider cannot certify at a knot, as
            :meth:`from_provider` takes it.
        limits : mapping or None, optional
            Limits raised from outside, as :meth:`from_provider` takes them.
        cutoff_collar : float, optional
            The channel collar's relative width, as :meth:`from_provider` takes it.

        Returns
        -------
        ModalGuide
            The guide, as :meth:`from_provider` returns it.

        Raises
        ------
        ModeError
            If there are fewer than four knots, or :meth:`from_provider` refuses them
            or the band's channels.

        Examples
        --------
        >>> import numpy as np
        >>> from solprop.grid import FieldGrid
        >>> from solprop.modes import (
        ...     GradedIndexProvider,
        ...     IndexMaterial,
        ...     ModalGuide,
        ...     PowerLawPermittivity,
        ... )
        >>> provider = GradedIndexProvider(
        ...     permittivity=PowerLawPermittivity(IndexMaterial(1.45), 0.005),
        ...     exterior=IndexMaterial(1.45 * np.sqrt(0.99)),
        ...     radius=25e-6,
        ...     family="LP",
        ...     count=2,
        ...     elements=32,
        ...     extent=2.0,
        ... )
        >>> grid = FieldGrid.from_limits(1e-3, 1.03e-6, (1.0e-6, 1.06e-6), 100e-15)
        >>> guide = ModalGuide.on_grid(grid, provider, knots=13, n_r=2)
        >>> len(guide.mode_collection.channel_labels)
        2
        """
        if knots < 4:
            msg = f"a guide needs at least four frequency knots, got {knots}"
            raise ModeError(msg)
        # An envelope grid holds its frequencies in FFT order: the ends of the array
        # are beside the carrier, not the edges of the band.
        active = grid.omega[grid.active_mask]
        low = 0.99 * float(np.min(active))
        high = 1.01 * float(np.max(active))
        return cls.from_provider(
            provider,
            np.linspace(low, high, knots),
            nodes=provider.node_rule(low, n_r=n_r),
            cutoff=cutoff,
            limits=limits,
            cutoff_collar=cutoff_collar,
        )

    @classmethod
    @host_blas()
    def from_provider(
        cls,
        provider: ModalProvider,
        omega: Float[np.ndarray, " n_omega"],
        *,
        z: float = 0.0,
        nodes: ModalNodeRule | None = None,
        degenerate_blocks: Sequence[Sequence[int]] = (),
        basis: ChannelBasis | None = None,
        beta_rtol: float = PROVIDER_BETA_RTOL,
        sections: int = 1,
        path_rtol: float | None = None,
        cutoff: Literal["drop", "refuse"] = "drop",
        limits: Mapping[str | ChannelLabel, float] | None = None,
        cutoff_collar: float = DEFAULT_CUTOFF_COLLAR,
    ) -> "ModalGuide":
        """Build a guide from a provider that solves its own fields.

        The route for a :class:`~solprop.modes.graded_index.GradedIndexProvider`, and
        for any provider that publishes its channels: the provider owns its sector,
        channel count, elements, extent and radius path, exactly as
        :meth:`from_step_index` takes constructed modes, and nothing here invents a
        resolution. Dispersion comes through
        the table bridge, so each channel becomes a
        :class:`ProviderChannelMode` whose propagation constant is the provider's own
        generator at the knots and whose derivatives are the dense table's
        interpolant.

        The propagation constants are then checked back against the provider at the
        entrance frequency, where the table interpolates nothing, and midway across
        the first, the middle and the last gap between knots, where it interpolates
        as it will in a run; the ends are where a not-a-knot cubic is worst.

        **A provider whose geometry moves** -- a declared radius path that is not
        constant, or any longitudinal breakpoint -- is sampled along its path as
        well: its z domain is cut into sections at every declared kink, each divided
        `sections` times, and every section is solved at the Chebyshev-Lobatto points
        of the degree its own accuracy check demands, on the provider's own rule at
        each position and in its own gauge
        (:func:`solprop.modes.path.sample_modal_path`). The checks below are
        then taken at the entrance, which is the provider's own z domain start, and
        each channel carries its index and area along the path
        (:class:`ModalPath`, :attr:`ProviderChannelMode.path`). A guide whose
        geometry does not move is a **snapshot at one position**, with no path.

        **A channel over part of the band** (SEP 55). Under ``cutoff="drop"`` a
        snapshot of a :class:`~solprop.modes.vector.PartialModalProvider` is
        sampled with
        :meth:`~solprop.modes.vector.PartialModalProvider.solve_partial`, so a
        channel the provider cannot certify at a knot is absent there. Its
        **support** is the knots from its **limit** to the top of the band; it must
        be one such run of at least four knots, the first channel, which sets the
        run's frame, must cover the band, and the table interpolates each channel
        over its own knots. The checks above are then taken per group of channels
        sharing a limit, over that group's knots, and each channel's surrogate area
        at the median knot of its own support. A guide with a partial channel warns
        when it is built (:class:`~solprop.exceptions.ChannelSupportWarning`), and
        reports each channel's limit (:class:`ChannelLimit`). A guide with full
        supports is the same under either `cutoff`, bit for bit.

        Parameters
        ----------
        provider : ModalProvider
            Internal-convention provider naming its channels in ``identity``.
        omega : numpy.ndarray
            At least four increasing positive frequencies in rad/s covering the band
            the guide will be used over, shape (n_omega,).
        z : float, optional
            Snapshot position in m inside the provider's z domain.
        nodes : ModalNodeRule or None, optional
            Common physical rule; ``None`` asks the provider for one at the
            **lowest** frequency of the band, where a bound field reaches furthest
            and the power a rule discards is largest, so that the rule's
            ``tail_power_bound`` is a bound over the whole band and not only at the
            frequency it was taken.
        degenerate_blocks : sequence of sequence of int, optional
            Channel indices the provider's own order declares degenerate, as
            :func:`solprop.modes.tables.sample_modal_table` takes them.
            Tracking rotates freely **inside** a declared block and matches
            one-to-one outside it, and the generator is rotated with the fields, so
            a degenerate pair -- the two parities of an HE_1m channel -- stays
            physically equivalent instead of being matched by an ordering the
            eigenvalues cannot resolve. The blocks are retained on the table, so the
            propagation-constant checks below align a fresh solve the same way.
            Empty by default: an arbitrary provider declares no degeneracy.
        basis : ChannelBasis or None, optional
            A declared unitary change of the channel coordinates, applied to every
            knot after the tracking gauge (:func:`circular_pair` builds the
            circular partners of a parity pair). It must act only inside blocks
            named in `degenerate_blocks` and only on blocks whose propagation
            constants are equal to the rounding of the largest; both are refused by
            name. The guide's channels then carry the declaration's labels --
            handedness rather than parity -- and its ``ProviderChannelMode`` rows
            carry the transformed channels' surrogate areas. ``None`` keeps the
            provider's own coordinates and applies no transformation.
        beta_rtol : float, optional
            Budget on the two propagation-constant checks, default
            :data:`PROVIDER_BETA_RTOL`.
        sections : int, optional
            Sections each kink interval of a moving guide is divided into, positive;
            one by default. A snapshot refuses any other value, because it has no
            path to divide.
        path_rtol : float or None, optional
            Budget on a moving guide's held-out departure along z; ``None`` takes
            the frequency interpolation's own measured profile error, floored at
            :data:`solprop.modes.path.PATH_RTOL_FLOOR`, so that the
            sampling in z is never the coarser of the two. A snapshot refuses one.
        cutoff : {'drop', 'refuse'}, optional
            ``"drop"``, the default, carries a channel the provider cannot certify
            at a knot over the knots where it can. ``"refuse"`` refuses such a
            guide by name, as does a provider that cannot report a partial set,
            under either value; so does a moving guide.
        limits : mapping or None, optional
            Raised limits, from a channel's label (its display label or the
            :class:`~solprop.modes.protocol.ChannelLabel`) to a frequency in rad/s:
            the channel is absent below the lowest knot at or above it. A limit
            below the provider's own is refused, as is one on a moving guide.
        cutoff_collar : float, optional
            The relative width ``delta`` of the channel collar: a channel present
            from a limit ``omega_m`` up is damped over ``[omega_m, omega_m (1 +
            delta)]`` by a Planck window turned into a rate, as the grid's band
            edges are (:func:`solprop.boundaries.channel_collar_rate`). Zero for
            none; :data:`DEFAULT_CUTOFF_COLLAR` by default. A channel with the whole
            band has none.

        Returns
        -------
        ModalGuide
            The provider, one channel mode per declared channel in the provider's
            own order, and the provider's material regions.

        Raises
        ------
        ModeError
            If the provider names no channels, the budget is invalid, a declared
            `basis` is not admitted, a channel's tabulated propagation constant
            disagrees with a fresh solve by more than `beta_rtol`; for a moving
            guide, if `z` is not its entrance, `nodes` is not a rule its provider
            builds, its gauge is not continuous or its path does not resolve; for a
            snapshot, if `sections` or `path_rtol` is declared; if a channel's
            support is not one run of at least four knots reaching the top of the
            band, the first channel's is not the whole band, a channel is partial on
            a guide that declares degenerate blocks or a basis, or a limit is
            refused.
        """
        if not np.isfinite(beta_rtol) or beta_rtol <= 0:
            raise ModeError("beta_rtol must be positive and finite")
        declared = provider.identity.get("channels")
        if not isinstance(declared, list) or not declared:
            raise ModeError(
                "a modal guide needs a provider that names its channels; "
                f"{type(provider).__name__} declares none"
            )
        _check_cutoff(cutoff)
        _check_collar(cutoff_collar)
        frequencies = np.asarray(omega, dtype=float)
        labels = tuple(label.display_label for label in provider_channels(provider))
        moving, entrance, nodes, table = _entrance_table(
            provider,
            frequencies,
            z,
            nodes,
            degenerate_blocks=degenerate_blocks,
            basis=basis,
            path_declared=sections != 1 or path_rtol is not None,
            partial=cutoff == "drop",
        )
        assert isinstance(table, DenseModalTable)
        strict = (
            cutoff == "refuse"
            or bool(moving)
            or not isinstance(provider, PartialModalProvider)
        )
        _check_rule_certificate(provider, nodes, len(labels), strict=strict)
        requested = _resolved_limits(limits, provider_channels(provider))
        if requested:
            if moving:
                raise ModeError(
                    f"a moving guide carries every channel over the whole band, and "
                    f"limits were declared for {[labels[one] for one in requested]}: "
                    "a support that changes along z is not modelled"
                )
            table = raised_supports(table, _limit_starts(table, requested, labels))
        if table.partial:
            _check_partial(table, labels, degenerate_blocks, basis)
        checks = {
            start: _held_out_checks(table, provider, nodes, entrance, start)
            for start in sorted(set(table.supports))
        }
        # The same four frequencies -- the entrance knot and the three held-out
        # midpoints -- certify the profiles the run's synthesis and projection
        # maps are built from, which nothing else measures: the beta guard below
        # is a scalar statement about the operator, and a table can reproduce beta
        # to twelve digits with a visibly wrong field. The entrance knot is in it
        # because the table's own sampling there is not exact either. With a
        # partial channel, per group of channels sharing a limit, over its knots.
        profile_error = max(
            _profile_defect(
                interpolated,
                aligned,
                None
                if not table.partial
                else [one for one, own in enumerate(table.supports) if own == start],
            )
            for start, group in checks.items()
            for _, _, interpolated, aligned in group
        )
        modes: list[ProviderChannelMode] = []
        # The rule's own declared truncation radius where it has one, because the
        # outermost Gauss node sits inside the last panel edge; otherwise the
        # furthest node, which is all an arbitrary rule says about its domain.
        declared_radius = nodes.identity.get("outer_radius")
        radius = (
            float(declared_radius)
            if isinstance(declared_radius, float | int)
            and not isinstance(declared_radius, bool)
            else float(np.max(np.hypot(nodes.xy[:, 0], nodes.xy[:, 1])))
        )
        # A declared basis of a *split* block leaves the generator coupled, and then
        # every per-channel index table is a surrogate: `i G_cc` is the channel's
        # mean propagation constant and not its propagation, because the block
        # beats. The run propagates the block through `linear.coupled_flow` and uses
        # only the reference channel's Phi.
        coupled = generator_is_coupled(table)
        mixed: frozenset[int] = (
            frozenset()
            if basis is None
            else frozenset(one for block in basis.blocks for one in block)
        )
        for channel, mapping in enumerate(declared):
            # `provider_channels` above has refused a channel that is not a mapping.
            assert isinstance(mapping, dict)
            # A declared basis relabels the channels it mixes, and its labels were
            # built from these, so the chain back to the provider is unbroken.
            # Outside its blocks it changes nothing, and a hand-built declaration
            # that disagrees there is relabelling a channel it does not touch:
            # `__post_init__` compares the guide against these same labels, so a
            # silent rename would pass every check downstream of it.
            label = ChannelLabel.from_mapping(mapping)
            if basis is not None and channel in mixed:
                label = basis.labels[channel]
            elif basis is not None and basis.labels[channel] != label:
                raise ModeError(
                    f"a declared channel basis renames channel {channel}, which it "
                    f"does not mix: the provider declares "
                    f"{label.display_label!r} and the basis carries "
                    f"{basis.labels[channel].display_label!r}. A declaration "
                    "relabels the blocks it acts inside and nothing else"
                )
            # From the one table built above: a table per channel would solve the
            # whole band once per channel for the same knots.
            index = channel_index_table(
                table, channel, include_area=True, coupled=coupled
            )
            start = table.supports[channel]
            for name, frequency, _, reference in checks[start]:
                expected = float(np.real(1j * reference.generator[channel, channel]))
                measured = float(index.beta(np.array([frequency]))[0])
                if abs(measured - expected) > beta_rtol * abs(expected):
                    raise ModeError(
                        f"channel {channel} disagrees with the provider at the "
                        f"{name} frequency {frequency:.6e} rad/s: the table gives "
                        f"{measured!r} 1/m and a solve gives {expected!r} 1/m, "
                        f"a relative {abs(measured - expected) / abs(expected):.3g} "
                        f"above the declared {beta_rtol:.3g}; refine the knots"
                    )
            # The scalar surrogate area is taken at the median knot of the band the
            # channel is present over, and the table's identity records which
            # frequency that was.
            knot = start + area_knot(frequencies[start:])
            modes.append(
                ProviderChannelMode(
                    index,
                    label,
                    radius,
                    channel_area(table.samples[0][knot], nodes, channel),
                    limit=float(table.omega[start]) if start else None,
                    collar=float(cutoff_collar) if start else 0.0,
                    source=ChannelSource(provider, channel, nodes, entrance, basis),
                )
            )
        path = None
        if moving:
            path, modes = _sampled_path(
                provider,
                table,
                modes,
                sections=sections,
                rtol=profile_error if path_rtol is None else path_rtol,
            )
        report = _limit_report(provider, table, nodes, entrance, labels)
        _warn_partial(report)
        return cls(
            provider,
            ModeCollection(modes),
            tuple(provider.regions),
            ModalSampling(
                frequencies,
                entrance,
                nodes,
                tuple(table.degenerate_blocks),
                profile_error,
                basis,
                path,
                cutoff,
                tuple(
                    (labels[channel], float(value))
                    for channel, value in sorted(requested.items())
                ),
                float(cutoff_collar),
                tuple(table.supports),
                report,
            ),
        )

    def solve(self, omega: float, z: float, *, nodes: ModalNodeRule) -> ModalSample:
        """Delegate a solve to the guide's full-vector provider.

        Parameters
        ----------
        omega : float
            Positive angular frequency in rad/s.
        z : float
            Position in m.
        nodes : ModalNodeRule
            Common physical nodes and material indices.

        Returns
        -------
        ModalSample
            The provider's validated E/H sample.
        """
        return self.field_provider.solve(omega, z, nodes=nodes)

    @property
    def omega_domain(self) -> tuple[float, float]:  # numpydoc ignore=RT01
        """Provider frequency interval ``(lower, upper)``, rad/s."""
        return self.field_provider.omega_domain

    @property
    def z_domain(self) -> tuple[float, float]:  # numpydoc ignore=RT01
        """Provider longitudinal interval ``(lower, upper)``, m."""
        return self.field_provider.z_domain

    @property
    def z_breakpoints(self) -> tuple[float, ...]:  # numpydoc ignore=RT01
        """Provider physical breakpoints (path kinks), m."""
        return self.field_provider.z_breakpoints

    @property
    def identity(self) -> Mapping[str, JsonValue]:  # numpydoc ignore=RT01
        """Provider physical identity.

        Serializable physical model and construction metadata.
        """
        return self.field_provider.identity


def _moving_geometry(provider: ModalProvider) -> list[str]:
    """Return what moves along z in a provider's declared geometry, by name.

    - Returns: each region radius whose path is not constant, and the interior kinks;
      empty for a guide whose geometry does not move.
    """
    moving = [
        f"{region.name}.{name}"
        for region in provider.regions
        for name, value in (
            ("inner_radius", region.inner_radius),
            ("outer_radius", region.outer_radius),
        )
        if value is not None and not as_profile(value).is_constant
    ]
    low, high = (float(one) for one in provider.z_domain)
    kinks = [float(one) for one in provider.z_breakpoints if low < float(one) < high]
    if kinks:
        moving.append(f"path kinks at {kinks} m")
    return moving


def _check_entrance_rule(
    provider: ModalProvider, nodes: ModalNodeRule, z: float
) -> None:
    """Refuse an entrance rule the provider would not build again at every position.

    - ``z``: the entrance, m.
    """
    again = path_rule(provider, nodes, z)
    if not (
        np.array_equal(again.xy, nodes.xy)
        and np.array_equal(again.weights, nodes.weights)
    ):
        raise ModeError(
            f"a moving guide asks {type(provider).__name__} for its rule again at "
            "every position of the path, and asked the way this entrance rule says "
            "it was asked for, the provider returns a different rule at the entrance: "
            "pass nodes=None, or the provider's own node_rule at the entrance"
        )


def _sampled_path(
    provider: ModalProvider,
    table: object,
    modes: Sequence[ProviderChannelMode],
    *,
    sections: int,
    rtol: float,
) -> tuple[ModalPath, list[ProviderChannelMode]]:
    """Sample a moving guide's path and give each channel its index along it.

    - Returns: the path record and the channels carrying it.
    """
    assert isinstance(table, DenseModalTable)
    sampled = sample_modal_path(
        provider,
        table.omega,
        table.nodes,
        rtol=max(float(rtol), PATH_RTOL_FLOOR),
        sections=sections,
        degenerate_blocks=table.degenerate_blocks,
        basis=table.basis,
        gram_atol=table.gram_atol,
        known={float(table.z[0]): table},
    )
    path = sampled.path
    knot = area_knot(table.omega)
    outer = max(
        float(cast("float", one.nodes.identity.get("outer_radius", 0.0)))
        for one in sampled.tables
    )
    moved = []
    for channel, mode in enumerate(modes):
        moved.append(
            ProviderChannelMode(
                mode.table,
                mode.label,
                max(outer, mode.outer_radius),
                mode.area,
                path,
                tuple(
                    channel_index_table(
                        one,
                        channel,
                        include_area=False,
                        coupled=generator_is_coupled(one),
                    )
                    for one in sampled.tables
                ),
                tuple(
                    channel_area(one.samples[0][knot], one.nodes, channel)
                    for one in sampled.tables
                ),
                source=mode.source,
            )
        )
    return path, moved


def _entrance_table(
    provider: ModalProvider,
    frequencies: Float[np.ndarray, " n_omega"],
    z: float,
    nodes: ModalNodeRule | None,
    *,
    degenerate_blocks: Sequence[Sequence[int]],
    basis: ChannelBasis | None,
    path_declared: bool,
    partial: bool = False,
) -> tuple[list[str], float, ModalNodeRule, object]:
    """Solve a guide's snapshot table, at its entrance when its geometry moves.

    - ``frequencies``: the knots in rad/s.
    - ``z``: the declared snapshot position, m.
    - ``nodes``: the declared rule, or ``None`` for the provider's own at the lowest
      knot.
    - ``partial``: sample a snapshot with the provider's partial solve, where it has
      one; a moving guide is always sampled with the strict solve.
    - Returns: what moves (empty for a snapshot), the position the table is at, the rule
      and the table.
    """
    # The radius paths are on the protocol, as the regions' own radii, and a
    # declared kink is motion too: the slope jumps there.
    moving = _moving_geometry(provider)
    if not moving and path_declared:
        raise ModeError(
            f"{type(provider).__name__} declares no moving geometry, so the guide "
            "is a snapshot with no path to divide or to sample: sections and "
            "path_rtol belong to a provider whose radius path moves"
        )
    entrance = float(provider.z_domain[0]) if moving else float(z)
    if moving and float(z) != entrance:
        raise ModeError(
            f"{type(provider).__name__} declares moving geometry "
            f"({', '.join(moving)}), so the guide is sampled along its whole path "
            f"from its entrance at z = {entrance!r} m, and a snapshot position of "
            f"z = {float(z)!r} m means nothing for it: leave z at its default"
        )
    if nodes is None:
        # The lowest frequency: a bound field reaches furthest there, so the
        # rule's certified tail is a bound over the band rather than at one
        # frequency inside it.
        nodes = provider.node_rule(float(np.min(frequencies)), entrance)
    if moving:
        _check_entrance_rule(provider, nodes, entrance)
        table = path_snapshot(
            provider,
            frequencies,
            entrance,
            nodes,
            degenerate_blocks=degenerate_blocks,
            basis=basis,
        )
    else:
        table = sample_modal_table(
            provider,
            frequencies,
            np.array([float(z)]),
            nodes,
            degenerate_blocks=degenerate_blocks,
            basis=basis,
            partial=partial,
        )
    return moving, entrance, nodes, table


def _check_collar(width: float) -> None:
    """Refuse a channel collar width that is negative or not finite, by name."""
    if not math.isfinite(width) or width < 0.0:
        raise ModeError(
            f"cutoff_collar is a non-negative relative width, got {width!r}"
        )


def _check_cutoff(cutoff: str) -> None:
    """Refuse a cutoff that is not one of the two, by name."""
    if cutoff not in ("drop", "refuse"):
        raise ModeError(f"cutoff must be 'drop' or 'refuse', got {cutoff!r}")


def _check_rule_certificate(
    provider: ModalProvider, nodes: ModalNodeRule, count: int, *, strict: bool
) -> None:
    """Refuse, under the strict solve, a rule that certifies fewer than every channel.

    A rule certifies the channels bound at its own frequency
    (``certified_channels``); a guide that drops nothing must have them all, and is
    refused by the name the provider's strict solve gives there.

    - ``count``: the provider's channel count.
    - ``strict``: whether the guide is sampled with the strict solve.
    """
    certified = nodes.identity.get("certified_channels")
    if not strict or not isinstance(certified, list) or len(certified) >= count:
        return
    omega = nodes.identity.get("tail_power_bound_omega")
    position = nodes.identity.get("z", 0.0)
    if isinstance(omega, int | float) and isinstance(position, int | float):
        # Raises the refusal by the name the provider has always given it.
        provider.solve(float(omega), float(position), nodes=nodes)
    raise ModeError(
        f"this node rule certifies {len(certified)} of the {count} channels, and the "
        "guide drops none: build it with cutoff='drop', or a rule taken where every "
        "channel is bound"
    )


def _resolved_limits(
    limits: Mapping[str | ChannelLabel, float] | None,
    labels: Sequence[ChannelLabel],
) -> dict[int, float]:
    """Return the declared limits by channel index, each a positive frequency.

    - Returns: ``{channel: omega}`` in rad/s.
    """
    resolved: dict[int, float] = {}
    for key, value in (limits or {}).items():
        names = [one.display_label for one in labels]
        matches = [
            index
            for index, label in enumerate(labels)
            if key in (label, label.display_label)
        ]
        if not matches:
            raise ModeError(
                f"a limit names {key!r}, which is not one of this guide's channels "
                f"{names}"
            )
        frequency = float(value)
        if not np.isfinite(frequency) or frequency <= 0.0:
            raise ModeError(
                f"the limit of {names[matches[0]]} must be a positive frequency in "
                f"rad/s, got {value!r}"
            )
        if matches[0] in resolved:
            raise ModeError(f"the limit of {names[matches[0]]} is given twice")
        resolved[matches[0]] = frequency
    return resolved


def _limit_starts(
    table: DenseModalTable,
    requested: Mapping[int, float],
    labels: Sequence[str],
) -> tuple[int, ...]:
    """Snap each raised limit to the lowest knot at or above it.

    - ``requested``: the declared limits by channel, rad/s.
    - Returns: per channel, the first knot of its support.
    """
    frequencies = table.omega
    starts = list(table.supports)
    for channel, frequency in requested.items():
        own = float(table.limits[channel])
        if frequency < own:
            raise ModeError(
                f"the limit of {labels[channel]}, {frequency:.6e} rad/s, is below the "
                f"provider's own, {own:.6e} rad/s: a declared limit may only raise "
                "a channel's limit"
            )
        start = int(np.searchsorted(frequencies, frequency, side="left"))
        if len(frequencies) - start < MIN_SUPPORT_KNOTS:
            raise ModeError(
                f"the limit of {labels[channel]}, {frequency:.6e} rad/s, leaves it "
                f"{len(frequencies) - start} frequency knots: a cubic needs "
                f"{MIN_SUPPORT_KNOTS}"
            )
        starts[channel] = start
    return tuple(starts)


def _warn_partial(report: Sequence[ChannelLimit]) -> None:
    """Warn, naming each channel with its limit, when a guide drops one anywhere."""
    dropped = [limit for limit in report if limit.knot]
    if not dropped:
        return
    named = ", ".join(
        f"{limit.label} below {engineering(2 * np.pi * C / limit.omega, 'm')}"
        for limit in dropped
    )
    warnings.warn(
        f"this guide carries {named} absent: those channels are present only from "
        f"their limits to the top of the band (SEP 55), so fewer than the "
        f"{len(report)} channels declared are carried below them",
        ChannelSupportWarning,
        stacklevel=3,
    )


def _check_partial(
    table: DenseModalTable,
    labels: Sequence[str],
    degenerate_blocks: Sequence[Sequence[int]],
    basis: ChannelBasis | None,
) -> None:
    """Refuse what a guide with a partial channel does not model, by name."""
    partial = [labels[one] for one, start in enumerate(table.supports) if start]
    if table.supports[0]:
        raise ModeError(
            f"the first channel, {labels[0]}, sets the run's frame and must cover the "
            f"whole band, and it is absent below {table.limits[0]:.6e} rad/s"
        )
    if degenerate_blocks or basis is not None:
        raise ModeError(
            f"{', '.join(partial)} is absent from part of the band, and the guide "
            "declares degenerate blocks or a channel basis: neither is modelled on a "
            "guide with a partial channel"
        )


def _held_out_checks(
    table: DenseModalTable,
    provider: ModalProvider,
    nodes: ModalNodeRule,
    entrance: float,
    start: int,
) -> list[tuple[str, float, ModalSample, ModalSample]]:
    """Interpolate and solve at the checks of the channels supported from `start`.

    The first knot of their support and the midpoints of its first, middle and last
    knot gaps: between two knots the table interpolates as it will in a run, and a
    not-a-knot cubic is at its best in the middle of a band and worst at its ends,
    where the measured error is up to fifteen times the middle gap's.

    - ``entrance``: the position the table is at, m.
    - ``start``: the index of the support's first knot.
    - Returns: per check, its name, frequency in rad/s, the interpolated sample and
      the fresh solve aligned to it.
    """
    knots = table.omega[start:]
    middle = len(knots) // 2
    gaps = {
        "first held-out": (0, 1),
        "held-out": (middle, middle + 1),
        "last held-out": (len(knots) - 2, len(knots) - 1),
    }
    checks: list[tuple[str, float, ModalSample, ModalSample]] = []
    for name, frequency in (
        ("entrance", float(knots[0])),
        *(
            (name, float((knots[low] + knots[high]) / 2))
            for name, (low, high) in gaps.items()
        ),
    ):
        interpolated = table.evaluate(frequency, entrance)
        checks.append(
            (
                name,
                frequency,
                interpolated,
                align_modal_sample(
                    interpolated,
                    solved_in_table_basis(table, provider, frequency, entrance),
                    nodes,
                    degenerate_blocks=table.degenerate_blocks,
                ),
            )
        )
    return checks


LIMIT_GAP_POINTS = 17
"""Frequencies, ends included, the Gram defect above a limit is sampled at.

The interpolated Gram is a cubic's product, smooth across one knot gap; seventeen
points resolve its largest value there to well under the defect's own size."""


def _limit_report(
    provider: ModalProvider,
    table: DenseModalTable,
    nodes: ModalNodeRule,
    entrance: float,
    labels: Sequence[str],
) -> tuple[ChannelLimit, ...]:
    """Report each channel's limit, its certificate there and the Gram defect above.

    A channel the rule certifies, whose limit is the rule's own frequency or above,
    takes the rule's tail; any other takes the provider's rule at its limit, as the
    provider certifies it there. A rule that declares no tail gives none.

    - ``entrance``: the position the table is at, m.
    - Returns: one record per channel.
    """
    tails = nodes.identity.get("tail_power_bound")
    taken = nodes.identity.get("tail_power_bound_omega")
    # A rule that names no certified channels (a step-index rule) certifies them all.
    certified = nodes.identity.get("certified_channels", list(labels))
    declared = isinstance(certified, list) and isinstance(tails, list)
    rules: dict[int, ModalNodeRule] = {}
    report = []
    for channel, start in enumerate(table.supports):
        omega = float(table.omega[start])
        tail: float | None = None
        if declared:
            assert isinstance(certified, list) and isinstance(tails, list)
            own = labels[channel] in certified and (
                not isinstance(taken, int | float) or float(taken) <= omega
            )
            if own and not start:
                tail = float(cast("float", tails[certified.index(labels[channel])]))
            else:
                if start not in rules:
                    rules[start] = provider.node_rule(omega, entrance)
                again = rules[start].identity.get("tail_power_bound")
                if isinstance(again, list) and channel < len(again):
                    tail = float(cast("float", again[channel]))
        gap = (
            np.linspace(omega, float(table.omega[start + 1]), LIMIT_GAP_POINTS)
            if start + 1 < len(table.omega)
            else np.array([omega])
        )
        identity = np.eye(len(table.supports))
        # The channel's own column of W - I: its departure from unit power and its
        # overlap with every other channel, at its worst over the gap.
        defect = max(
            float(
                np.linalg.norm(
                    (table.flux_metric(float(one), entrance) - identity)[:, channel]
                )
            )
            for one in gap
        )
        report.append(ChannelLimit(labels[channel], start, omega, tail, defect))
    return tuple(report)


def edge_bands(
    guide: ModalGuide, width: float = EDGE_BAND_WIDTH, *, resolution: float = 0.0
) -> Float[np.ndarray, "n_modes 2"]:
    """Return each channel's edge band, the statistics' ``edge_bands`` (SEP 55).

    ``[omega_m, omega_m (1 + width))`` above the limit of a channel absent below one,
    widened to ``omega_m + resolution`` where that is wider, and ``(inf, inf)``, which
    holds no bin, for a channel with the guide's whole band.

    Parameters
    ----------
    guide : ModalGuide
        A general guide.
    width : float, optional
        The band's relative width, positive.
    resolution : float, optional
        The least width, rad/s: a run passes its bin spacing, so that every band holds
        at least the first bin at or above its limit.

    Returns
    -------
    numpy.ndarray
        Band edges, rad/s, shape ``(n_modes, 2)``.

    Raises
    ------
    ModeError
        If the width is not positive and finite, or the resolution negative.
    """
    if not (math.isfinite(width) and width > 0.0):
        msg = f"an edge band's width is positive and finite, got {width!r}"
        raise ModeError(msg)
    if not (math.isfinite(resolution) and resolution >= 0.0):
        msg = (
            f"an edge band's resolution is finite and not negative, got {resolution!r}"
        )
        raise ModeError(msg)
    bands = np.full((len(guide.mode_collection), 2), np.inf)
    for row, mode in enumerate(guide.mode_collection):
        limit = getattr(mode, "limit", None)
        if limit is not None:
            bands[row] = (limit, max(limit * (1.0 + width), limit + resolution))
    return bands
