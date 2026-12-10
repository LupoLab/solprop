# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Flatten a general guide's sampled tables into the record a run's seam carries.

The provider sampling -- tracking, interpolation and validation of the dense tables
-- lives in :mod:`solprop.modes.tables`. This module takes one of those tables and
builds :class:`ModalTransformTables`, the flat ``transform.modal_tables`` leaf of a
``PropagationProblem``: the synthesis ``S`` and projection ``Q`` maps tabulated on
the run's coarse grid (:func:`modal_transform_tables`), with the per-sample builder
:func:`projection_map` that the moving-guide record of
:mod:`solprop.translate.modal_path` reuses. The E/H reference a run does not read is
built where it is read (:func:`modal_reference`, a :class:`ModalReference`), and a
declared transverse field is projected onto it (:func:`project_transverse_field`,
returning a :class:`ProjectedLaunch`).
"""

import logging
from collections.abc import Iterator, Mapping
from dataclasses import dataclass

import numpy as np
from jaxtyping import Bool, Complex, Float, Inexact, Int, Int32
from numpy.typing import ArrayLike

from solprop._display import Displayed, engineering, line
from solprop._ownership import frozen_copy, hold
from solprop.exceptions import ModeError
from solprop.modes.material import JsonValue, quantised_measurement
from solprop.modes.tables import DenseModalTable
from solprop.modes.vector import ModalSample
from solprop.translate.coupled import interval_count

__all__ = [
    "BAND_CHUNK_BYTES",
    "ModalReference",
    "ModalTransformTables",
    "ProjectedLaunch",
    "band_chunks",
    "band_flux",
    "band_metric",
    "field_components",
    "modal_reference",
    "modal_transform_tables",
    "node_classes",
    "project_transverse_field",
    "projection_map",
]

logger = logging.getLogger(__name__)


@dataclass(frozen=True, eq=False)
class ModalTransformTables(Displayed):
    """Own the execution maps of a general guide, flat, as the seam will take them.

    Built from a :class:`~solprop.modes.tables.DenseModalTable` by
    :func:`modal_transform_tables`, or along a moving guide by
    :mod:`solprop.translate.modal_path`. It is flat -- arrays, not a
    nest of samples -- because that is what a backend can be handed, and it is the
    ``transform.modal_tables`` leaf of a ``PropagationProblem``.

    **It holds what a run reads, and not the E/H reference** (SEP 55, Q5): the
    synthesis and projection maps, the node rule and the support. A run contracts
    the two maps and nothing else; the launch's coupling and the processing
    functions, which read E and H, rebuild them from the guide's dense table
    (:func:`modal_reference`), so the reference is not resident while a run steps.

    ``factors`` is always ``None``. Frequency is the last axis and is contiguous.
    **Both maps are tabulated on the coarse ``omega``**: the state is a coarse
    spectrum and the fine grid is zero everywhere but ``grids.crop_index``, so a
    synthesis tabulated on ``omega_fine`` would carry columns no run can read. The
    oversampled grid is where the *field* lives, not where the map does: the pass
    synthesises on the coarse grid and places the result in the fine spectrum at
    ``crop_index``.

    Attributes
    ----------
    omega : numpy.ndarray
        Coarse angular frequencies in rad/s, shape (n_omega,), finite and distinct,
        in the run's own layout: increasing from zero on a field grid, in FFT order
        about ``omega0`` on an envelope grid. On a ``PropagationProblem`` it is
        ``grids.omega`` itself, with the inactive bins explicitly zero rather than
        evaluated.
    omega_fine : numpy.ndarray
        Fine angular frequencies in rad/s, shape (n_omega_fine,), finite and
        distinct; the problem's fine spectrum, by the same rule.
    z_edges : numpy.ndarray
        Positions in m, shape (n_z,), increasing; they are the edges the
        interval-indexed arrays are counted over, one interval per pair of
        positions and one for a single position.
    synthesis, projection : numpy.ndarray
        The execution maps, both on ``omega``. ``synthesis`` is S in V/(m sqrt(W)),
        shape ``(n_intervals, n_deg, n_nodes, n_components, n_modes, n_omega)``;
        ``projection`` is Q in V m/sqrt(W), shape ``(n_intervals, n_deg, n_modes,
        n_nodes, n_components, n_omega)``, carrying the area weights and the
        reciprocal normalisation and **excluding** the separate
        ``source_frequency_factor``. The leading pair of axes is a Chebyshev
        expansion along z inside each interval, so one interval carrying a single
        coefficient (degree zero) is a constant map. ``n_components`` is one to
        three: the leading Cartesian components the guide's E occupies, so that an
        LP guide, whose field is ``E_x`` alone, carries one
        (:func:`field_components`).
    node_xy : numpy.ndarray
        Node positions in m, shape (n_z, n_nodes, 2). A node may stand for several
        of the rule's that see the same field in the same region
        (:func:`node_classes`); its position is the first of them.
    weights : numpy.ndarray
        Positive area weights in m², shape (n_z, n_nodes): a folded node's is the
        sum of its rule nodes'.
    region_index : numpy.ndarray
        Non-negative int32 material index per node, shape (n_nodes,).
    source_frequency_factor : numpy.ndarray
        The ``-i omega`` the projected polarisation is multiplied by, shape
        (n_omega,), in rad/s.
    valid : numpy.ndarray
        Fine-grid support mask, shape (n_z, n_modes, n_omega_fine).
    profile_error : numpy.ndarray
        Declared non-negative profile error per interval and coarse frequency,
        shape (n_intervals, n_omega), dimensionless.
    factors : object or None
        A factored representation; not implemented, so refused unless ``None``.
    gauge_id, model_id, policy_id : str
        Non-empty phase/coordinate, physical-model and numeric-policy identities.
    rule_nodes : int or None, optional
        The node rule's own count before folding (:func:`node_classes`), at least
        ``n_nodes``; ``None`` for a record whose nodes are the rule's. It is the
        count identity records: how many nodes fold depends on last-bit rounding of
        the provider's arithmetic, which another machine may do differently.
    """

    omega: Float[np.ndarray, " n_omega_modal"]
    omega_fine: Float[np.ndarray, " n_omega_fine_modal"]
    z_edges: Float[np.ndarray, " n_edges_modal"]
    synthesis: Complex[
        np.ndarray,
        "n_intervals_synthesis n_deg_synthesis n_nodes_synthesis"
        " n_components_synthesis n_modes_synthesis n_omega_synthesis",
    ]
    projection: Complex[
        np.ndarray,
        "n_intervals_projection n_deg_projection n_modes_projection"
        " n_nodes_projection n_components_projection n_omega_projection",
    ]
    node_xy: Float[np.ndarray, "n_z_xy n_nodes_xy 2"]
    weights: Float[np.ndarray, "n_z_weights n_nodes_weights"]
    region_index: Int32[np.ndarray, " n_nodes_region_index"]
    source_frequency_factor: Complex[np.ndarray, " n_omega_source_factor"]
    valid: Bool[np.ndarray, "n_z_valid n_modes_valid n_omega_fine_valid"]
    profile_error: Float[np.ndarray, "n_intervals_profile_error n_omega_profile_error"]
    factors: object | None
    gauge_id: str
    model_id: str
    policy_id: str
    rule_nodes: int | None = None

    @property
    def n_modes(self) -> int:  # numpydoc ignore=RT01
        """Number of channels the maps carry."""
        return int(np.shape(self.synthesis)[4])

    @property
    def n_nodes(self) -> int:  # numpydoc ignore=RT01
        """Number of quadrature nodes the maps carry."""
        return int(np.shape(self.synthesis)[2])

    @property
    def n_rule_nodes(self) -> int:  # numpydoc ignore=RT01
        """Number of nodes of the rule the maps were folded from."""
        return self.n_nodes if self.rule_nodes is None else self.rule_nodes

    @property
    def n_components(self) -> int:  # numpydoc ignore=RT01
        """Number of Cartesian field components the maps carry."""
        return int(np.shape(self.synthesis)[3])

    @property
    def moves(self) -> bool:  # numpydoc ignore=RT01
        """Whether the maps are expanded along z: more than one interval or degree."""
        shape = np.shape(self.synthesis)
        return shape[0] * shape[1] > 1

    def __repr__(self) -> str:
        """Return a one-line description: the extents of the maps.

        Returns
        -------
        str
            For example ``ModalTransformTables(2 channels, 60 nodes, 8 frequencies,
            2 z)``.
        """
        modes = self.n_modes
        return line(
            "ModalTransformTables",
            [
                ("", f"{modes} channel{'' if modes == 1 else 's'}"),
                ("", f"{self.n_nodes} nodes"),
                ("", f"{len(self.omega)} frequencies"),
                ("", f"{len(self.z_edges)} z"),
            ],
        )

    def _describe(self) -> tuple[str, list[tuple[str, object]]]:
        """Return the title and rows of the printed block.

        - Returns: the title and ``(key, value)`` rows.
        """
        return "ModalTransformTables: the execution maps of a general guide", [
            (
                "frequencies",
                f"{len(self.omega)} coarse, {len(self.omega_fine)} fine, "
                f"{np.min(self.omega):.4e} to {np.max(self.omega):.4e} rad/s",
            ),
            (
                "z",
                f"snapshot at {engineering(float(self.z_edges[0]), 'm')}"
                if len(self.z_edges) == 1
                else f"{len(self.z_edges)}, "
                f"{engineering(float(self.z_edges[0]), 'm')} to "
                f"{engineering(float(self.z_edges[-1]), 'm')}",
            ),
            ("channels", self.n_modes),
            ("nodes", self.n_nodes),
            ("maps", "expanded along z" if self.moves else "constant along z"),
            ("profile error", f"{float(np.max(self.profile_error)):.3e} largest"),
            ("gauge", self.gauge_id),
            ("policy", self.policy_id),
        ]

    @property
    def frozen_rule(self) -> bool:  # numpydoc ignore=RT01
        """Whether one node rule was broadcast across every position.

        A record built over several positions from **one** rule -- the same
        Cartesian nodes and the same area weights at every z -- is the frozen-rule
        case. It is legitimate and it is not free: along a path the panel edge leaves
        the material interface, and the interpolated basis's flux defect grows
        linearly with that displacement (4.9e-7, 9.8e-7 and 1.95e-6 at a quarter, a
        half and the whole of a 1e-5 relative radius change). A taper needs sections
        with their
        own rules (:mod:`solprop.translate.modal_path`); a snapshot is trivially
        frozen.

        True when ``node_xy`` and ``weights`` do not vary along z.
        """
        return bool(
            np.all(self.node_xy == self.node_xy[0])
            and np.all(self.weights == self.weights[0])
        )

    @property
    def identity(self) -> Mapping[str, JsonValue]:  # numpydoc ignore=RT01
        """Scalar identity a run records and a resume compares.

        The record is ``eq=False``: two of them are never compared by value, and a
        resume must not compare megabytes of maps entry by entry either. What
        enters identity is this mapping -- the three declared IDs, the extents,
        the region count, the band and position endpoints, the frozen-rule flag
        and the profile-error budget. Every entry is a scalar, a string, a boolean
        or a list of scalars; no array is included by value.

        A factored map enters by its declared ``kind`` tag, never by its ``repr``:
        a default ``repr`` carries a memory address, which is not stable across the
        two processes a resume compares.

        The profile-error budget is the caller's declared one, which on the general
        modal route is the guide's **measured** error; it therefore enters at
        :data:`~solprop.modes.material.MEASURED_DIGITS` significant digits, exactly
        as :attr:`solprop.modes.guide.ModalSampling.identity` records the same
        number, so that the two agree and a re-solve on another BLAS does not move
        either of them.

        JSON-serialisable scalars, stable across processes.
        """
        factors = self.factors
        # A moving guide's maps add their sections and degree, written only where the
        # maps move, so that a snapshot record's identity carries no section entry.
        moving: dict[str, JsonValue] = (
            {
                "map_z_edges": [float(one) for one in self.z_edges],
                "map_degree": int(self.synthesis.shape[1]) - 1,
            }
            if self.moves
            else {}
        )
        return {
            **moving,
            "gauge_id": self.gauge_id,
            "model_id": self.model_id,
            "policy_id": self.policy_id,
            "n_modes": self.n_modes,
            # The rule's count, not the folded one: which nodes fold is decided by
            # bits, and two machines may round a provider's field differently.
            "n_nodes": self.n_rule_nodes,
            "n_components": self.n_components,
            "n_omega": len(self.omega),
            "n_omega_fine": len(self.omega_fine),
            "n_z": len(self.z_edges),
            "n_regions": int(np.max(self.region_index)) + 1,
            # The extremes, not the ends: an envelope grid's axis is in FFT order.
            "omega_span": [float(np.min(self.omega)), float(np.max(self.omega))],
            "omega_fine_span": [
                float(np.min(self.omega_fine)),
                float(np.max(self.omega_fine)),
            ],
            "z_span": [float(self.z_edges[0]), float(self.z_edges[-1])],
            # The record carries the maps alone; the reference is rebuilt where it
            # is read (SEP 55, Q5), and a file written with a resident one differs.
            "reference": "rebuilt",
            "factors_kind": getattr(factors, "kind", None),
            "frozen_rule": self.frozen_rule,
            "profile_error_max": quantised_measurement(
                float(np.max(self.profile_error))
            ),
        }

    def __post_init__(self) -> None:
        """Copy, validate and freeze every leaf array.

        Every array is copied into one this record owns, unless it is one solprop
        already holds (:func:`solprop._ownership.hold`), so that a caller keeps its
        own arrays writeable and cannot change the record through a view it already
        held.

        Raises
        ------
        ModeError
            If a grid, an extent, a value or an identity is invalid, or if a
            representation that is not implemented is not ``None``.
        """
        if self.factors is not None:
            raise ModeError(
                "a factored modal map is not implemented; factors must be None"
            )
        if not (self.gauge_id and self.model_id and self.policy_id):
            raise ModeError("gauge_id, model_id and policy_id must be non-empty")
        # Own every leaf. np.ascontiguousarray returns the caller's own object when
        # it is already contiguous, so freezing it would make the caller's array
        # read-only, and a view the caller still holds could then rewrite the
        # record behind its back. Copy, as every other record here does.
        for name in ("omega", "omega_fine", "z_edges"):
            values = frozen_copy(getattr(self, name), np.float64)
            if values.ndim != 1 or not values.size or not np.all(np.isfinite(values)):
                raise ModeError(f"{name} must be a finite, non-empty vector")
            # A frequency axis is the grid's own: increasing on a field grid, in FFT
            # order about the carrier on an envelope grid. Every map is per bin, so
            # its order is the grid's to declare and only a repeated bin is wrong.
            if name == "z_edges" and np.any(np.diff(values) <= 0):
                raise ModeError("z_edges must be increasing")
            if name != "z_edges" and np.unique(values).size != values.size:
                raise ModeError(f"{name} repeats a frequency")
            object.__setattr__(self, name, values)
        self._validate_arrays()
        if self.rule_nodes is not None and not (
            isinstance(self.rule_nodes, int) and self.rule_nodes >= self.n_nodes
        ):
            raise ModeError(
                f"rule_nodes counts the rule the {self.n_nodes} nodes were folded "
                f"from, an int at least that, got {self.rule_nodes!r}"
            )

    def _validate_arrays(self) -> None:
        """Copy, check and freeze every leaf against the extents the record declares."""
        # The component count is the contract's ceiling, which lives beside the
        # state's polarisation ceiling in translate.problem; that module imports this
        # one, so the import is deferred rather than the number copied.
        from solprop.translate.problem import (  # noqa: PLC0415 - import cycle
            MAX_N_COMPONENTS,
        )

        synthesis = frozen_copy(self.synthesis, np.complex128)
        positions = len(self.z_edges)
        intervals = interval_count(positions)
        if (
            synthesis.ndim != 6
            or synthesis.shape[0] != intervals
            or not synthesis.shape[1]
            or not 1 <= synthesis.shape[3] <= MAX_N_COMPONENTS
        ):
            raise ModeError(
                f"synthesis must have shape ({intervals}, n_deg, n_nodes, "
                f"n_components, n_modes, n_omega) with n_deg at least one and "
                f"n_components 1 to {MAX_N_COMPONENTS}, got {synthesis.shape}"
            )
        _, degree, nodes, components, modes, frequencies = synthesis.shape
        if frequencies != len(self.omega) or not nodes or not modes:
            raise ModeError(
                "the maps must carry one frequency per coarse grid point, a node and "
                f"a channel, got {synthesis.shape}"
            )
        fine = len(self.omega_fine)
        shapes: dict[str, tuple[tuple[int, ...], type]] = {
            "synthesis": (synthesis.shape, np.complex128),
            "projection": (
                (intervals, degree, modes, nodes, components, frequencies),
                np.complex128,
            ),
            "node_xy": ((positions, nodes, 2), np.float64),
            "weights": ((positions, nodes), np.float64),
            "region_index": ((nodes,), np.int32),
            "source_frequency_factor": ((frequencies,), np.complex128),
            "valid": ((positions, modes, fine), np.bool_),
            "profile_error": ((intervals, frequencies), np.float64),
        }
        for name, (shape, dtype) in shapes.items():
            value = synthesis if name == "synthesis" else getattr(self, name)
            array = frozen_copy(value, dtype)
            if array.shape != shape:
                raise ModeError(f"{name} must have shape {shape}, got {array.shape}")
            if dtype is not np.bool_ and not np.all(np.isfinite(array)):
                raise ModeError(f"{name} must be finite")
            object.__setattr__(self, name, array)
        if np.any(self.weights <= 0):
            raise ModeError("area weights must be positive")
        if np.any(self.region_index < 0):
            raise ModeError("region_index must be non-negative")
        if np.any(self.profile_error < 0):
            raise ModeError("profile_error must be non-negative")


@dataclass(frozen=True, eq=False)
class ModalReference(Displayed):
    """Own a general guide's E/H reference at one position, on a run's coarse grid.

    What the launch's coupling and the processing functions read, and a run does
    not: the stored fields of every channel at every coarse bin of the guide's
    band, zero outside it, with the node rule they were sampled on. Built from the
    guide's dense table by :func:`modal_reference` where it is wanted, and not kept
    by a run (SEP 55, Q5).

    Attributes
    ----------
    omega : numpy.ndarray
        Coarse angular frequencies in rad/s, shape (n_omega,), increasing.
    z : float
        The position the reference was evaluated at, m.
    electric, magnetic : numpy.ndarray
        Reference E and H in V/m and A/m per sqrt(W), internal convention, shape
        (n_nodes, 3, n_modes, n_omega); zero outside the guide's band.
    inside : numpy.ndarray
        Whether each coarse bin lies inside the guide's band, shape (n_omega,).
    present : numpy.ndarray
        Whether each channel is present at each coarse bin, shape
        (n_modes, n_omega): inside the band and at or above the channel's limit. An
        absent channel's fields are zero (SEP 55).
    node_xy : numpy.ndarray
        Node positions in m, shape (n_nodes, 2).
    weights : numpy.ndarray
        Positive area weights in m², shape (n_nodes,).
    gauge_id : str
        The phase and coordinate identity of the fields.
    """

    omega: Float[np.ndarray, " n_omega_reference"]
    z: float
    electric: Complex[
        np.ndarray, "n_nodes_reference 3 n_modes_reference n_omega_reference"
    ]
    magnetic: Complex[
        np.ndarray, "n_nodes_reference 3 n_modes_reference n_omega_reference"
    ]
    inside: Bool[np.ndarray, " n_omega_reference"]
    present: Bool[np.ndarray, "n_modes_reference n_omega_reference"]
    node_xy: Float[np.ndarray, "n_nodes_reference 2"]
    weights: Float[np.ndarray, " n_nodes_reference"]
    gauge_id: str

    def __post_init__(self) -> None:
        """Freeze the arrays and check that they describe one reference.

        Raises
        ------
        ModeError
            If an extent disagrees or a value is not finite.
        """
        omega = frozen_copy(self.omega, np.float64)
        electric = frozen_copy(self.electric, np.complex128)
        nodes, components, modes, frequencies = (
            electric.shape if electric.ndim == 4 else (0, 0, 0, 0)
        )
        shapes = {
            "magnetic": ((nodes, components, modes, frequencies), np.complex128),
            "inside": ((frequencies,), np.bool_),
            "present": ((modes, frequencies), np.bool_),
            "node_xy": ((nodes, 2), np.float64),
            "weights": ((nodes,), np.float64),
        }
        if omega.shape != (frequencies,) or not nodes or not modes:
            raise ModeError(
                f"a modal reference's electric field must have shape (n_nodes, 3, "
                f"n_modes, {omega.size}), got {electric.shape}"
            )
        object.__setattr__(self, "omega", omega)
        object.__setattr__(self, "electric", electric)
        for name, (shape, dtype) in shapes.items():
            array = frozen_copy(getattr(self, name), dtype)
            if array.shape != shape or not np.all(np.isfinite(array)):
                raise ModeError(f"a modal reference's {name} must be finite, {shape}")
            object.__setattr__(self, name, array)

    def __repr__(self) -> str:
        """Return a one-line description, never an array.

        Returns
        -------
        str
            For example ``ModalReference(2 channels, 60 nodes, 8 frequencies)``.
        """
        nodes, _, modes, frequencies = self.electric.shape
        return line(
            "ModalReference",
            [
                ("", f"{modes} channel{'' if modes == 1 else 's'}"),
                ("", f"{nodes} nodes"),
                ("", f"{frequencies} frequencies"),
            ],
        )

    def _describe(self) -> tuple[str, list[tuple[str, object]]]:
        """Return the title and rows of the printed block.

        - Returns: the title and ``(key, value)`` rows.
        """
        nodes, _, modes, frequencies = self.electric.shape
        return "ModalReference: the E/H reference of a general guide", [
            (
                "frequencies",
                f"{frequencies}, {int(np.count_nonzero(self.inside))} inside the band",
            ),
            ("z", engineering(self.z, "m")),
            ("channels", modes),
            ("nodes", nodes),
            ("gauge", self.gauge_id),
        ]

    def coordinate_dual(self) -> Complex[np.ndarray, "n_modes n_nodes 6 n_omega"]:
        """Build the functional that recovers amplitudes from a physical field.

        The amplitude of channel ``m`` in a field ``(E, H)`` sampled at the nodes is
        ``a = W^-1 B`` with ``B_m = int(E x h_m* + e_m* x H)_z dA / 4``, the same
        Hermitian Poynting pairing the flux metric is built from, so that
        synthesising a declared amplitude vector and contracting this against it
        returns that vector. Only the transverse components enter the longitudinal
        flux, so the two longitudinal columns are zero. Outside the guide's band,
        where the reference is zero, the dual is zero too, and so is a channel's
        row at a bin where it is absent: its fields are zero there, so ``W`` takes
        the identity's row and column for it, as :func:`band_metric` gives the
        record's maps (SEP 55). It is for amplitude
        recovery, not for nonlinear projection, which carries the separate
        ``-i omega`` factor.

        Returns
        -------
        numpy.ndarray
            Coefficients, shape (n_modes, n_nodes, 6, n_omega): the first three pair
            with E in sqrt(W) m/V and the last three with H in sqrt(W) m/A.
        """
        modes, frequencies = self.electric.shape[2], self.electric.shape[3]
        pairing = np.zeros(
            (modes, len(self.weights), 6, frequencies), dtype=np.complex128
        )
        inside = np.flatnonzero(self.inside)
        if not inside.size:
            return pairing
        electric = np.moveaxis(self.electric[..., inside], -1, 0)
        magnetic = np.moveaxis(self.magnetic[..., inside], -1, 0)
        gram = band_flux(electric, magnetic, self.weights)
        channels = np.arange(modes)
        gram[:, channels, channels] += ~self.present[:, inside].T
        inverse = np.linalg.inv(gram)
        conjugates = {"E": electric.conj(), "H": magnetic.conj()}
        scale = self.weights[None, :, None] / 4
        # B_m pairs E with h_m* through (E_x h_y* - E_y h_x*) and H with e_m*
        # through (e_x* H_y - e_y* H_x): column c of the dual multiplies component
        # c of E (c < 3) or of H (c >= 3).
        for column, field, component, sign in (
            (0, "H", 1, 1.0),
            (1, "H", 0, -1.0),
            (3, "E", 1, -1.0),
            (4, "E", 0, 1.0),
        ):
            rows = np.einsum(
                "wmn,wqn->wmq", inverse, conjugates[field][:, :, component]
            )
            pairing[:, :, column, inside] = sign * np.moveaxis(rows, 0, -1) * scale
        return pairing


def band_flux(
    electric: Complex[np.ndarray, "n_band n_nodes 3 n_modes"],
    magnetic: Complex[np.ndarray, "n_band n_nodes 3 n_modes"],
    weights: Float[np.ndarray, " n_nodes"],
) -> Complex[np.ndarray, "n_band n_modes n_modes"]:
    """Integrate the Hermitian Poynting product at several frequencies at once.

    :func:`solprop.modes.vector.flux_product` with a leading frequency axis: the
    same pairing, one Gram per bin.

    Parameters
    ----------
    electric : numpy.ndarray
        E in V/m per sqrt(W), shape (n_band, n_nodes, 3, n_modes).
    magnetic : numpy.ndarray
        H in A/m per sqrt(W), shape (n_band, n_nodes, 3, n_modes).
    weights : numpy.ndarray
        Area weights in m², shape (n_nodes,).

    Returns
    -------
    numpy.ndarray
        Dimensionless Hermitian flux metrics, shape (n_band, n_modes, n_modes).
    """
    cross = np.einsum(
        "wqm,wqn,q->wmn", magnetic[:, :, 1].conj(), electric[:, :, 0], weights
    )
    cross -= np.einsum(
        "wqm,wqn,q->wmn", magnetic[:, :, 0].conj(), electric[:, :, 1], weights
    )
    return (cross + np.swapaxes(cross.conj(), 1, 2)) / 4


def band_metric(
    table: DenseModalTable,
    omega: Float[np.ndarray, " n_band"],
    electric: Complex[np.ndarray, "n_band n_nodes 3 n_modes"],
    magnetic: Complex[np.ndarray, "n_band n_nodes 3 n_modes"],
) -> Complex[np.ndarray, "n_band n_modes n_modes"]:
    """Return the flux Gram of a table's interpolated fields, the identity where absent.

    :func:`band_flux` on the table's node rule, with each channel absent at a bin
    (below its limit, :meth:`~solprop.modes.tables.DenseModalTable.channel_valid`)
    given the identity's row and column there: its fields are zero, so its row and
    column of the flux Gram are, and the identity keeps the matrix invertible with
    the present block unchanged and an absent channel's projection zero (SEP 55).
    On a table whose every channel covers its band this is :func:`band_flux` itself.

    Parameters
    ----------
    table : solprop.modes.tables.DenseModalTable
        The table the fields were interpolated from.
    omega : numpy.ndarray
        The bins, rad/s, shape (n_band,).
    electric : numpy.ndarray
        E in V/m per sqrt(W) at those bins, shape (n_band, n_nodes, 3, n_modes).
    magnetic : numpy.ndarray
        H in A/m per sqrt(W), same shape.

    Returns
    -------
    numpy.ndarray
        Dimensionless Hermitian metrics, shape (n_band, n_modes, n_modes).
    """
    gram = band_flux(electric, magnetic, table.nodes.weights)
    if table.partial:
        channels = np.arange(gram.shape[-1])
        gram[:, channels, channels] += ~table.channel_valid(omega)
    return gram


BAND_CHUNK_BYTES = 1 << 28
"""Size in bytes of one interpolated field over the bins a record evaluates at once:
the build's working set beyond the record itself is a few of these."""


def band_chunks(
    table: DenseModalTable,
    omega: Float[np.ndarray, " n_omega"],
    z: float,
) -> Iterator[
    tuple[
        Int[np.ndarray, " n_band"],
        Complex[np.ndarray, "n_band n_nodes 3 n_modes"],
        Complex[np.ndarray, "n_band n_nodes 3 n_modes"],
    ]
]:
    """Interpolate a table's E and H over the coarse bins inside its band, in chunks.

    The same cubic in frequency :meth:`~solprop.modes.tables.DenseModalTable.evaluate`
    applies at one bin, applied at a block of bins at a time, so that a record is
    built without a Python loop over its bins and with a bounded working set.

    Parameters
    ----------
    table : solprop.modes.tables.DenseModalTable
        The tracked reference.
    omega : numpy.ndarray
        Coarse angular frequencies in rad/s, shape (n_omega,), increasing.
    z : float
        The position in m, inside the table's own or its snapshot position.

    Yields
    ------
    tuple of numpy.ndarray
        The columns of `omega` the block covers, shape (n_band,), and E and H there,
        shape (n_band, n_nodes, 3, n_modes).
    """
    inside = np.flatnonzero((table.omega[0] <= omega) & (omega <= table.omega[-1]))
    reference = table.samples[0][0]
    per_bin = reference.electric.size * reference.electric.itemsize
    step = max(1, BAND_CHUNK_BYTES // per_bin)
    for start in range(0, inside.size, step):
        columns = inside[start : start + step]
        electric, magnetic = table.evaluate_band(omega[columns], z)
        yield columns, electric, magnetic


def field_components(*tables: DenseModalTable) -> int:
    """Return how many leading Cartesian components the tables' E occupies.

    The execution maps read the electric field alone (S is E, Q is ``conj(E)``
    weighted), so a component that is exactly zero in every channel at every knot,
    and therefore in every cubic between them, carries nothing through either map.
    An LP guide's field is ``E_x`` alone and occupies one; a TE or TM guide's
    occupies three. Only trailing components are dropped, so that the components
    the maps keep are still ``x``, ``y``, ``z`` in that order.

    Parameters
    ----------
    *tables : solprop.modes.tables.DenseModalTable
        The tracked references, every position of a moving guide's included.

    Returns
    -------
    int
        One to three.
    """
    occupied = np.zeros(3, dtype=bool)
    for table in tables:
        for row in table.samples:
            for sample in row:
                occupied |= np.any(sample.electric != 0, axis=(0, 2))
    present = np.flatnonzero(occupied)
    return int(present[-1]) + 1 if present.size else 1


def node_classes(
    *tables: DenseModalTable,
) -> tuple[Int[np.ndarray, " n_folded"], Int[np.ndarray, " n_nodes"]]:
    """Return the nodes that stand for a rule's, and the one each node folds into.

    Two nodes whose stored E is the same, bit for bit, in every channel at every
    knot (and so in every cubic between the knots) and which lie in one material
    region see the same field and the same material, so every response the maps
    feed -- each local in the field -- is the same at both. Their rows of S are
    then one row, and their columns of Q add: the projection of a response the two
    share is the sum of their weighted columns. Folding them is exact. It is what an
    azimuthally uniform field on a full polar rule gives -- an LP sector of
    azimuthal order zero, whose ``cos(0 theta)`` is exactly one, can take the same
    value at every angle of a radius -- and it is read from the samples, never
    assumed from the family. Bits decide it, so it is as reliable as the provider's
    arithmetic: the two angles of the default rule, at ``pi/2`` and ``3 pi/2``, put
    the nodes on the y axis, where the radius is recovered exactly and the pair
    folds; on a rule of more angles the radius computed back from ``r cos theta``
    and ``r sin theta`` agrees bit for bit only at some of them, so fewer nodes
    fold and how many may differ between machines. The record's identity therefore
    counts the rule's nodes (``ModalTransformTables.rule_nodes``).

    Parameters
    ----------
    *tables : solprop.modes.tables.DenseModalTable
        The tracked references on one node rule, every position of a moving guide
        included: a pair folds only if it agrees at all of them.

    Returns
    -------
    representatives : numpy.ndarray
        The first node of each class, ascending.
    classes : numpy.ndarray
        Each node's class, an index into `representatives`. A rule with no two
        such nodes gives ``arange(n_nodes)`` for both.
    """
    first = tables[0]
    nodes = int(first.nodes.weights.size)
    region = np.ascontiguousarray(first.nodes.region_index, dtype=np.int64)
    keys = [region.reshape(nodes, 1).view(np.uint8)]
    for table in tables:
        for row in table.samples:
            for sample in row:
                field = np.ascontiguousarray(sample.electric).reshape(nodes, -1)
                keys.append(field.view(np.uint8))
    _, firsts, inverse = np.unique(
        np.concatenate(keys, axis=1), axis=0, return_index=True, return_inverse=True
    )
    # np.unique numbers classes in byte order; renumber them in node order, so
    # that a rule with nothing to fold is returned as it is.
    order = np.argsort(firsts)
    rank = np.empty_like(order)
    rank[order] = np.arange(order.size)
    return firsts[order], rank[inverse.reshape(-1)]


def _folded(
    values: np.ndarray, classes: np.ndarray, count: int, axis: int
) -> np.ndarray:
    """Return `values` summed over each class's nodes along `axis`.

    - ``classes``: each node's class (:func:`node_classes`); ``count`` classes.
    - Returns: `values` itself when no two nodes share a class; otherwise the
      class sums, each in node order.
    """
    if count == classes.size:
        return values
    order = np.argsort(classes, kind="stable")
    starts = np.searchsorted(classes[order], np.arange(count))
    return np.add.reduceat(np.take(values, order, axis=axis), starts, axis=axis)


def _component_count(requested: int | None, occupied: int) -> int:
    """Return the component count a record keeps, checked against the field's.

    - ``requested``: the caller's count, or ``None`` for the field's own.
    - ``occupied``: :func:`field_components` of the tables.
    - Raises ``ModeError`` for a count outside 1 to 3 or below the field's.
    """
    count = occupied if requested is None else int(requested)
    if not occupied <= count <= 3:
        raise ModeError(
            f"a record keeps 1 to 3 Cartesian components and at least the "
            f"{occupied} the guide's field occupies, got {count}"
        )
    return count


def modal_reference(
    table: DenseModalTable,
    omega: Float[np.ndarray, " n_omega"],
    *,
    z: float | None = None,
) -> ModalReference:
    """Evaluate a dense table's E/H reference on a run's coarse grid.

    The fields a record's maps were built from, at the same bins and by the same
    interpolation, zero outside the table's band, as the launch's coupling and the
    processing functions read them.

    Parameters
    ----------
    table : solprop.modes.tables.DenseModalTable
        The tracked reference.
    omega : numpy.ndarray
        Coarse angular frequencies in rad/s, shape (n_omega,), increasing.
    z : float or None, optional
        Position in m; ``None`` takes the table's first, its snapshot position.

    Returns
    -------
    ModalReference
        The reference at that position.
    """
    coarse = np.ascontiguousarray(omega, dtype=np.float64)
    at = float(table.z[0]) if z is None else float(z)
    reference = table.samples[0][0]
    nodes, components, modes = reference.electric.shape
    shape = (nodes, components, modes, len(coarse))
    electric = np.zeros(shape, dtype=np.complex128)
    magnetic = np.zeros(shape, dtype=np.complex128)
    inside = (table.omega[0] <= coarse) & (coarse <= table.omega[-1])
    for columns, block_electric, block_magnetic in band_chunks(table, coarse, at):
        electric[..., columns] = np.moveaxis(block_electric, 0, -1)
        magnetic[..., columns] = np.moveaxis(block_magnetic, 0, -1)
    return ModalReference(
        hold(coarse.copy()),
        at,
        hold(electric),
        hold(magnetic),
        hold(inside),
        hold(table.channel_valid(coarse).T & inside),
        table.nodes.xy,
        table.nodes.weights,
        reference.gauge_id,
    )


def projection_map(
    sample: ModalSample, weights: Float[np.ndarray, " n_nodes"]
) -> Complex[np.ndarray, "n_modes n_nodes 3"]:
    """Build the source projection Q of one frequency and position.

    The modal source functional of a bound reciprocal basis is
    ``da_m/dz = -i omega [W^-1]_mn int(e_n* . P) dA / 4``, so the
    map that takes a nodal polarisation to an amplitude rate, **without** the
    separate ``-i omega`` factor, is

    ``Q[m, q, c] = [W^-1]_mn conj(e_n[q, c]) w[q] / 4``,

    the same Hermitian pairing and the same reciprocal normalisation the coefficient
    dual is built from. Source projection and amplitude recovery are different
    operations: this one contracts a polarisation in C/m^2 and has units
    V m/sqrt(W), so ``Q P omega`` is in sqrt(W)/m.

    Parameters
    ----------
    sample : solprop.modes.vector.ModalSample
        Internal-convention sample at one frequency and position.
    weights : numpy.ndarray
        The rule's positive area weights in m², shape (n_nodes,).

    Returns
    -------
    numpy.ndarray
        ``Q`` in V m/sqrt(W), shape (n_modes, n_nodes, 3).
    """
    inverse = np.linalg.inv(sample.flux_metric)
    projected = np.einsum("mn,qcn->mqc", inverse, sample.electric.conj())
    return projected * weights[None, :, None] / 4


def modal_transform_tables(
    table: DenseModalTable,
    omega: Float[np.ndarray, " n_omega"],
    *,
    profile_error: ArrayLike | float,
    omega_fine: ArrayLike | None = None,
    z: ArrayLike | None = None,
    policy_id: str = "dense-knots-cubic-frequency",
    components: int | None = None,
    fold: bool = True,
) -> ModalTransformTables:
    """Build the flat seam record of a snapshot table's maps on a run's grids.

    The one constructor of :class:`ModalTransformTables` for a guide that does not
    move. It evaluates the table on the grid a run will use -- which need not be the
    table's own knots, and in general is not -- and stores the two execution maps
    and the node geometry as arrays: the synthesis S, which is the interpolated
    electric field itself, and the projection
    ``Q = W^-1 conj(e) w / 4`` (:func:`projection_map`), with W the flux Gram of the
    interpolated fields at the bin. The bins are evaluated in blocks
    (:func:`band_chunks`), the same arithmetic as one bin at a time.

    **Outside the table's band the record is explicitly zero**, and the fine grid's
    ``valid`` mask is false there. So is a channel's row and column below its limit,
    on a table that carries a channel over part of its band (SEP 55): its fields are
    zero there, and Q inverts the Gram of the channels present (:func:`band_metric`).
    A canonical field grid starts
    at zero and runs past any guide's support, so a leaf tabulated on it
    necessarily leaves the band; what must not happen is an *evaluated* profile
    there, which extrapolates a mode past the frequencies it was solved at. A zero
    map is a zero source and a zero synthesised field: a run whose active band
    leaves the guide's support is refused where the problem is assembled, not
    silently propagated against zeros.

    **A snapshot only.** S and Q are stored as one Chebyshev coefficient per
    interval, which is exact when the map does not vary along z; a moving basis
    needs sections with their own node rules, which
    :mod:`solprop.translate.modal_path` builds. The one solve is the map at every
    requested position, which is the frozen-rule case
    :attr:`ModalTransformTables.frozen_rule` names.

    Parameters
    ----------
    table : DenseModalTable
        Tracked reference knots at one position. Requested frequencies outside its
        band are stored as zeros.
    omega : numpy.ndarray
        Coarse angular frequencies in rad/s, shape (n_omega,), increasing.
    profile_error : array_like or float
        Declared non-negative profile error of the representation, per interval and
        coarse frequency or one value for all of them. It is a budget the caller
        has measured, for example with
        :func:`~solprop.modes.tables.validate_modal_table`; nothing here infers it.
    omega_fine : array_like or None, optional
        Fine angular frequencies in rad/s; ``None`` uses the coarse grid, which is
        what a run with no oversampling declares.
    z : array_like or None, optional
        Positions in m the maps cover; ``None`` uses the table's own.
    policy_id : str, optional
        Identity of the numeric policy this record was built under.
    components : int or None, optional
        Cartesian components the maps keep, at least the field's own; ``None``
        keeps exactly the ones it occupies (:func:`field_components`).
    fold : bool, optional
        Merge the nodes whose field and region are the same into one node with
        their summed weight (:func:`node_classes`), which is exact; false keeps
        every node of the rule.

    Returns
    -------
    ModalTransformTables
        The validated flat record, with ``factors`` left ``None``.

    Raises
    ------
    ModeError
        If the table is sampled along a path, the component count is not one the
        field fits in, or the record does not validate.
    """
    if len(table.z) != 1:
        raise ModeError(
            "modal_transform_tables builds a snapshot's maps; a table sampled along "
            "a path needs sections with their own node rules "
            "(solprop.translate.modal_path)"
        )
    coarse = np.ascontiguousarray(omega, dtype=np.float64)
    fine = coarse if omega_fine is None else np.ascontiguousarray(omega_fine, float)
    positions = (
        np.asarray(table.z, dtype=np.float64)
        if z is None
        else np.ascontiguousarray(z, dtype=np.float64)
    )
    weights = table.nodes.weights
    reference = table.samples[0][0]
    nodes, _, modes = reference.electric.shape
    kept = _component_count(components, field_components(table))
    representatives, classes = (
        node_classes(table) if fold else (np.arange(nodes), np.arange(nodes))
    )
    folded = int(representatives.size)
    inside_fine = (table.omega[0] <= fine) & (fine <= table.omega[-1])
    # Per channel: the band, from the channel's own limit up (SEP 55).
    valid = inside_fine[None, :] & table.channel_valid(fine).T
    intervals = interval_count(len(positions))
    projection = np.zeros(
        (intervals, 1, modes, folded, kept, len(coarse)), np.complex128
    )
    synthesis = np.zeros(
        (intervals, 1, folded, kept, modes, len(coarse)), np.complex128
    )
    band = 0
    for columns, electric, magnetic in band_chunks(table, coarse, float(table.z[0])):
        # Q = W^-1 conj(e) w / 4 at each bin (projection_map), and S is the stored
        # electric profile itself, on the same coarse grid the state lives on: the
        # run synthesises there and places the result in its fine spectrum, so a
        # column of S the coarse grid has no bin for could never be read.
        # An absent channel's fields are zero and its metric row the identity's
        # (band_metric), so its row of Q is zero and its column of S is.
        inverse = np.linalg.inv(band_metric(table, coarse[columns], electric, magnetic))
        occupied = electric[:, :, :kept]
        projected = np.einsum("wmn,wqcn->wmqc", inverse, occupied.conj())
        projected *= weights[None, None, :, None] / 4
        projected = _folded(projected, classes, folded, axis=2)
        projection[:, 0][..., columns] = np.moveaxis(projected, 0, -1)
        synthesis[:, 0][..., columns] = np.moveaxis(occupied[:, representatives], 0, -1)
        band += columns.size
    logger.debug(
        "modal transform tables: %d channels on %d of %d nodes, %d of %d coarse and "
        "%d of %d fine frequencies inside the band, %d positions",
        modes,
        folded,
        nodes,
        band,
        len(coarse),
        int(np.count_nonzero(inside_fine)),
        len(fine),
        len(positions),
    )
    # Every array above was built here and is referred to nowhere else, so it is
    # held rather than copied by the record's validation: the maps are the largest
    # thing a general modal run builds, and a copy would hold them twice at the peak.
    return ModalTransformTables(
        coarse,
        fine,
        positions,
        hold(synthesis),
        hold(projection),
        np.broadcast_to(table.nodes.xy[representatives], (len(positions), folded, 2)),
        np.broadcast_to(
            _folded(weights, classes, folded, axis=0), (len(positions), folded)
        ),
        table.nodes.region_index[representatives],
        -1j * coarse,
        np.broadcast_to(valid, (len(positions), modes, len(fine))),
        np.broadcast_to(
            np.asarray(profile_error, dtype=np.float64),
            (intervals, len(coarse)),
        ),
        None,
        reference.gauge_id,
        reference.physical_id,
        policy_id,
        nodes,
    )


@dataclass(frozen=True, eq=False)
class ProjectedLaunch(Displayed):
    """What a declared transverse field becomes in a guide's channels.

    The result of :func:`project_transverse_field`: the channel amplitudes, the
    power those amplitudes carry, and what the guide's bound channels do **not**
    carry of the declared field. The last is named rather than discarded, because
    a projection that captured a tenth of what was declared and said nothing would
    be a silent change of the initial-value problem.

    Attributes
    ----------
    amplitudes : numpy.ndarray
        The channel amplitudes, complex128, shape ``(n_modes, n_omega)``, in the
        square root of watts -- the true-power amplitude every route uses (see
        ``docs/dev/decisions.md``), because the basis is flux-normalised.
    captured : numpy.ndarray
        The longitudinal Poynting flux the projected field carries, float64, shape
        ``(n_omega,)``, in W. It is the physical
        ``int Re(E x conj(H))/2 . z dA`` of the **projected** field, formed from
        the guide's own stored E and H, which equals ``a.H W a`` and is not
        ``sum_m |a_m|^2`` unless the basis is exactly orthonormal.
    residual : numpy.ndarray
        Share of the declared field the bound channels do not reproduce, float64,
        shape ``(n_omega,)``, dimensionless and non-negative -- and, like
        ``residual_share`` below, **not clipped at one**:
        ``sum_q w_q |E - sum_m a_m e_m|^2 / sum_q w_q |E|^2`` at each bin, in the
        guide's own quadrature norm. It is ``nan`` where the declared field is
        identically zero, because there is no share of nothing.
    residual_share : float
        The same quantity over the whole declared field, weighting each bin by its
        own declared norm rather than equally: one number for the projection. It
        is **not clipped at one**: on a basis that is not orthonormal the flux
        projection can overshoot, leaving a residual larger than the declared
        field itself, and a share above one says exactly that. Clipping it would
        report a projection that missed everything as one that missed all of it,
        which are different statements.

    Raises
    ------
    ModeError
        If the arrays disagree in shape, or the residual share is not finite and
        non-negative.
    """

    amplitudes: Complex[np.ndarray, "n_modes_launch n_omega_launch"]
    captured: Float[np.ndarray, " n_omega_captured"]
    residual: Float[np.ndarray, " n_omega_residual"]
    residual_share: float

    def __post_init__(self) -> None:
        """Check that the three arrays describe one projection.

        Raises
        ------
        ModeError
            Naming what disagrees.
        """
        bins = self.amplitudes.shape[1]
        for name, value in (("captured", self.captured), ("residual", self.residual)):
            if value.shape != (bins,):
                msg = (
                    f"a projected launch's {name} covers its own frequency axis: "
                    f"{bins} bin(s) of amplitudes and {value.shape}"
                )
                raise ModeError(msg)
        if not np.isfinite(self.residual_share) or self.residual_share < 0.0:
            msg = (
                "a projected launch's residual_share is the share of the declared "
                f"field its channels miss, finite and non-negative; got "
                f"{self.residual_share!r}"
            )
            raise ModeError(msg)

    def __repr__(self) -> str:
        """Return a one-line description, never an array.

        Returns
        -------
        str
            For example ``ProjectedLaunch(2 channels, 1.58 W captured, 3.1e-03
            missed)``.
        """
        modes = int(self.amplitudes.shape[0])
        return line(
            "ProjectedLaunch",
            [
                ("", f"{modes} channel{'' if modes == 1 else 's'}"),
                ("", f"{engineering(float(np.max(self.captured)), 'W')} peak"),
                ("", f"{self.residual_share:.1e} missed"),
            ],
        )

    def _describe(self) -> tuple[str, list[tuple[str, object]]]:
        """Return the title and rows of the printed block.

        - Returns: the title and ``(key, value)`` rows.
        """
        return "ProjectedLaunch: a declared field in a guide's channels", [
            ("channels", int(self.amplitudes.shape[0])),
            ("frequencies", int(self.amplitudes.shape[1])),
            ("peak captured", engineering(float(np.max(self.captured)), "W")),
            ("missed share", f"{self.residual_share:.3e}"),
        ]


def project_transverse_field(
    reference: ModalReference,
    electric: Inexact[np.ndarray, "n_nodes n_components n_omega"],
) -> ProjectedLaunch:
    r"""Project a declared transverse electric field onto a guide's channels.

    The launch a caller declares as a **field** rather than as a channel: the
    amplitude of each channel in a declared ``E(x, y, omega)`` sampled at the
    guide's own quadrature nodes, with the power captured and the remainder named.

    **The map is the coordinate dual, not the source projection.** The amplitude
    of a field in a flux-normalised basis is ``a = W^-1 B`` with
    ``B_m = int(E x h_m* + e_m* x H)_z dA / 4``, the same Hermitian Poynting
    pairing the flux metric is built from, and that is what
    :meth:`ModalReference.coordinate_dual` builds. ``Q``, the record's map, contracts a
    *polarisation* with the conjugated electric profile and carries the reciprocal
    normalisation for a **source** term; it is a different operation and gives a
    different number.

    **Only E is declared, so the H half is closed by the forward-field
    assumption.** For any superposition of these channels travelling forward, the
    two halves of ``B_m`` are equal -- the Poynting cross matrix of a lossless
    bound basis is Hermitian -- so ``B_m = 2 int(E x h_m*)_z dA / 4`` and the
    declared E alone determines the amplitudes. Measured on the step-index parity
    pair, a field synthesised from known amplitudes comes back through this map to
    **1.412e-15** of them, which is rounding and not the basis's Gram defect
    (1.3e-6), so the closure is exact for this package's providers rather than
    approximate. (Its last digits move with the BLAS thread count, as a 288-node
    reduction's rounding does; the quoted number is one thread everywhere, and
    the bound the test asserts is 1e-13.) **That exactness is a statement about a
    lossless basis**: the Hermitian symmetry of the Poynting cross matrix is what
    makes the two halves equal, and a complex
    :class:`~solprop.modes.material.PermittivityLaw` breaks it, so on such a basis
    the closure would be wrong by an amount only a growing residual share would
    show. No such basis can reach here: both providers this package ships refuse a
    complex permittivity when they solve, by name
    (``"provider material differs from its lossless step-index law"`` and
    ``"radial provider requires positive lossless permittivity"``), so the
    condition is enforced upstream and a future lossy provider must re-derive the
    closure rather than inherit it. A field that is not forward-propagating -- a
    declared backward or evanescent component -- is not what this map returns
    either, and nothing here can see the difference; declare the amplitudes
    directly if that is wanted.

    **What is not captured is named.** The bound channels span what they span: a
    declared field with power in radiation modes, in a channel the guide did not
    solve for, or simply outside the node rule's reach leaves a residual, and
    `ProjectedLaunch.residual` reports it as a share of the declared field in the
    guide's own quadrature norm. Reprojecting a field creates a new initial-value
    problem; it is not a resume path.

    Parameters
    ----------
    reference : ModalReference
        The guide's E/H reference (:func:`modal_reference`).
    electric : numpy.ndarray
        The declared transverse field at the guide's nodes, real or complex (a
        real profile is the common case and is taken as it is), shape
        ``(n_nodes, n_components, n_omega)``, in V/m, on the record's own coarse
        frequency axis. A profile that does not depend on frequency is broadcast
        to it by the caller.

    Returns
    -------
    ProjectedLaunch
        The amplitudes, the captured flux and the residual.

    Raises
    ------
    ModeError
        If the declared field does not lie on the reference's nodes, components
        and frequencies.
    """
    nodes, components, modes, frequencies = reference.electric.shape
    field = np.asarray(electric, dtype=np.complex128)
    if field.shape != (nodes, components, frequencies):
        msg = (
            f"a declared transverse field lies on this guide's nodes, components "
            f"and coarse frequencies, shape ({nodes}, {components}, "
            f"{frequencies}); got {field.shape}"
        )
        raise ModeError(msg)
    # The doubled E half of `a = W^-1 B`: the forward-field closure above. The
    # dual's longitudinal columns are identically zero, so summing over all three
    # components is the transverse pairing whatever the caller put in E_z.
    dual = reference.coordinate_dual()
    amplitudes = 2.0 * np.einsum("mqcw,qcw->mw", dual[:, :, :components, :], field)
    weights = reference.weights
    projected = np.einsum("qcmw,mw->qcw", reference.electric, amplitudes)
    magnetic = np.einsum("qcmw,mw->qcw", reference.magnetic, amplitudes)
    # The physical flux of the projected field, formed from the guide's own stored
    # E and H rather than from a metric: `Re int(E x conj(H))/2 . z dA`, which is
    # `a.H W a` for the same W `flux_product` builds and is the number the route's
    # `analytic_flux` peaks.
    captured = 0.5 * np.real(
        np.einsum(
            "q,qw->w",
            weights,
            projected[:, 0] * np.conj(magnetic[:, 1])
            - projected[:, 1] * np.conj(magnetic[:, 0]),
        )
    )
    declared_norm = np.einsum("q,qcw->w", weights, np.abs(field) ** 2)
    residual_norm = np.einsum("q,qcw->w", weights, np.abs(field - projected) ** 2)
    empty = declared_norm <= 0.0
    residual = np.where(
        empty, np.nan, residual_norm / np.where(empty, 1.0, declared_norm)
    )
    total = float(np.sum(declared_norm))
    share = 0.0 if total <= 0.0 else float(np.sum(residual_norm) / total)
    logger.debug(
        "projected a declared field onto %d channel(s): %.4g W peak captured, "
        "%.3e of the declared norm missed",
        modes,
        float(np.max(captured)) if captured.size else 0.0,
        share,
    )
    return ProjectedLaunch(amplitudes, captured, residual, share)
