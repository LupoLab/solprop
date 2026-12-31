# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Declare the immutable, provider-independent TDSE response specification.

:class:`TDSEGasResponse` is the complete electronic nonlinear response of a scalar gas,
helium or (research status) argon, built from its atomic basis (:class:`TDSEBasis`, the
haCC two-electron model :class:`HaccBasis`, or the argon TDCIS model
:class:`TDCISBasis`), its :class:`TDSECalibration`, the refinement of the response
lattice (:class:`TDSESampling`), the runtime resources (:class:`TDSEExecution`), the
atomic time window (:class:`TDSEAtomicWindow`), the band of the field that drives the
atom (:class:`TDSEDriveBand`) and the weak-field consistency policy
(:class:`TDSEConsistency`). All quantities are SI. The optional atomic package is
imported only by the runtime adapter, never by these records. SEP 12 describes the
linear, cubic and ionisation calibrations and the restricted first implementation, and
SEP 20 the haCC model, the window and the consistency policy; the manual page is
``docs/guide/media/tdse.md``.
"""

import json
import math
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import KW_ONLY, asdict, dataclass, field, replace
from types import MappingProxyType
from typing import Final, Literal, cast

from solprop._identity import canonical_digest, canonical_json
from solprop._validation import positive
from solprop.constants import AU_TIME, E_CHARGE
from solprop.exceptions import MaterialError
from solprop.nonlinear.responses import ResponseTraits

__all__ = [
    "TDCIS_FIRST_LINE",
    "TDCIS_LINE_MARGIN",
    "ExternalAtom",
    "HaccBasis",
    "TDCISBasis",
    "TDSEAtomicWindow",
    "TDSEBasis",
    "TDSECalibration",
    "TDSEConsistency",
    "TDSEContinuation",
    "TDSEDriveBand",
    "TDSEExecution",
    "TDSEGasResponse",
    "TDSEKerrModel",
    "TDSEModel",
    "TDSESampling",
]

TDSEKerrModel = Literal[
    "optmat_cubic", "tdse_shadow", "tdse_native", "optmat_complement"
]
"""The explicit cubic retention or replacement policies.

The three of SEP 12, and ``optmat_complement`` (argon TDCIS, research status): the
model keeps its own third order, optmat's whole cubic term acts on the whole field,
and the declared share of that term that the model already holds is taken out of the
atom's current (SEP 56).
"""

TDCIS_FIRST_LINE: Final[Mapping[str, float]] = MappingProxyType(
    {"experimental_holes": 11.94 * E_CHARGE, "hf": 12.21 * E_CHARGE}
)
"""First bound line of the argon TDCIS model in J, by its ``thresholds`` option.

The line is the model's, not argon's: with the measured thresholds it lies at
11.94 eV, where argon's 4s levels are at 11.62 and 11.83 eV, and with Hartree-Fock
hole energies at 12.21 eV. The values were measured on the provider (SEP 56,
Phase 3): the strongest low peak of the first-order current that rings after a weak
1 fs pulse at 11.9 eV, on the axis of the provider's fast preset, read to 0.005 eV
(11.940 and 12.209 eV). The provider does not report the line.
"""

TDCIS_LINE_MARGIN: Final[float] = 1.0 * E_CHARGE
"""Distance in J that the band rule keeps between the atom's drive and the line."""

TDSEModel = Literal["sae", "hacc", "tdcis", "external"]
"""The atomic model family.

Single active electron (``sae``), two-electron haCC of helium (``hacc``, SEP 20),
argon TDCIS (``tdcis``, research status), or a user's own atom (``external``, SEP 64).
The current of the last three is the whole atom's; ``hacc`` and ``tdcis`` are the
provider's coupled-channel models.
"""

_TARGETS = {
    "sae": ("helium",),
    "hacc": ("helium",),
    "tdcis": ("argon",),
    "external": ("helium", "argon"),
}

_DECLARED_IDENTITY = re.compile(r"[A-Za-z0-9._+-]{1,128}")
_FACTORY = re.compile(r"[^\W\d]\w*(\.[^\W\d]\w*)*:[^\W\d]\w*(\.[^\W\d]\w*)*")
_SHA256 = re.compile(r"[0-9a-f]{64}")

TDSEContinuation = Literal["none", "escaped_electrons"]
"""What the source does with the freed electrons after an atomic window (SEP 60).

``"none"`` holds the atom's current after the window (SEP 26). ``"escaped_electrons"``
also goes on driving the escaped electrons' current with the field that follows.
"""

_CONTINUATION_DEFAULT: dict[str, TDSEContinuation] = {
    "sae": "escaped_electrons",
    "hacc": "escaped_electrons",
    "tdcis": "escaped_electrons",
    "external": "escaped_electrons",
}
"""The continuation each model resolves ``None`` to, where it admits the term.

An external atom admits it when it declares its escaped norm (SEP 64).

Set in SEP 60's Phase 3. The three models met the propagated criterion of its
section 7.4 (helium haCC as haCC(1); haCC(5) was not run) and, of section 7.3, the
band criterion at 60 fs, which the maintainer ruled on 16 December 2026 decides the
default. Section 7.3 as written was not met by any model: its 40 fs criterion
fails, and so does its ultraviolet criterion at each model's higher intensity. A
coupled-channel basis that leaves no closure sphere cannot form the term and
resolves ``None`` to ``"none"``.
"""

_MAX_ANGULAR_ORDER = 4096
_MAX_RADIAL_ORDER = 64
_MAX_HACC_ANGULAR = 120
_MAX_NEUTRAL_SQUARE = 7
# The provider's preset identity: model number (1 for haCC(1), 5 for haCC(5)), the
# preset-definition version and the first 16 hex digits of its SHA-256.
# The provider's preset identities: ``hacc-helium-<1|5>-v<n>-<digest>`` for the
# standard numerics and ``hacc-helium-<1|5>-fast-v<n>-<digest>`` for the fast variant
# (a smaller angular limit); the variant is part of the identity.
_PRESET_IDENTITY = re.compile(
    r"hacc-helium-([15])(?:-(fast))?-v([1-9][0-9]*)-([0-9a-f]{16})"
)
# The provider's argon preset, which has no variant: ``tdcis-argon-v<n>-<digest>``.
_TDCIS_PRESET_IDENTITY = re.compile(r"tdcis-argon-v([1-9][0-9]*)-([0-9a-f]{16})")


def _count(value: int, name: str, minimum: int = 1) -> None:
    """Require a plain integer above the declared lower bound."""
    if type(value) is not int or value < minimum:
        raise MaterialError(f"{name} must be an integer >= {minimum}")


def _text(value: str, name: str) -> None:
    """Require a nonempty identifier or source description.

    - ``value``: candidate text, which must contain a non-whitespace character.
    """
    if not isinstance(value, str) or not value.strip():
        raise MaterialError(f"{name} must be a nonempty string")


def _strings(values: tuple[str, ...], name: str) -> None:
    """Keep sequence metadata immutable and free of empty entries.

    - ``values``: candidate immutable nonempty strings; the tuple itself may be empty.
    """
    if type(values) is not tuple:
        raise MaterialError(f"{name} must be a tuple")
    for value in values:
        _text(value, name)


@dataclass(frozen=True)
class TDSEBasis:
    """Describe a fully resolved helium atomic basis without native objects.

    Attributes
    ----------
    name : str
        Descriptive preset or custom-basis name; numerical fields are authoritative.
    radial_edges : tuple of float
        Increasing finite-element boundaries in m, beginning at zero.
    radial_orders : tuple of int
        Gauss-Lobatto points per finite element, each between 2 and 64.
    lmax : int
        Largest angular momentum, nonnegative and at most 4096.
    cut_energy : float
        Positive spectral cut in J.
    source : str
        Provenance for the numerical choices.
    m : int
        Magnetic quantum number; the initial helium route requires zero.
    potential : str
        Built-in provider identity, initially ``helium_tong05`` only.
    potential_version : int
        Positive revision of the provider's potential definition.
    scaling_radius : float or None
        Exterior-complex-scaling boundary in m, exactly a positive radial edge.
    scaling_angle : float or None
        Scaling angle in rad, strictly between zero and pi/2.
    infinite_order : int or None
        Infinite-element points, between 1 and 64.
    decay : float or None
        Positive infinite-element decay exponent in 1/m.
    cuts : tuple of float
        Optional observation boundaries in m, increasing positive edges below
        the physical boundary. Scaling fields must all be given or all absent.
    """

    name: str
    radial_edges: tuple[float, ...]
    radial_orders: tuple[int, ...]
    lmax: int
    cut_energy: float
    _: KW_ONLY
    source: str
    m: int = 0
    potential: str = "helium_tong05"
    potential_version: int = 1
    scaling_radius: float | None = None
    scaling_angle: float | None = None
    infinite_order: int | None = None
    decay: float | None = None
    cuts: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        """Validate the immutable radial, angular and model description."""
        _text(self.name, "basis name")
        _text(self.source, "basis source")
        if self.potential != "helium_tong05":
            raise MaterialError("TDSE initially supports helium_tong05 only")
        _count(self.potential_version, "potential_version")
        _count(self.lmax, "lmax", 0)
        if self.lmax > _MAX_ANGULAR_ORDER or type(self.m) is not int or self.m != 0:
            raise MaterialError("TDSE helium requires m=0 and lmax <= 4096")
        positive(self.cut_energy, "cut_energy", MaterialError, reject_bool=True)
        self._validate_radial()
        self._validate_scaling()
        boundary = (
            self.radial_edges[-1]
            if self.scaling_radius is None
            else self.scaling_radius
        )
        if type(self.cuts) is not tuple:
            raise MaterialError("cuts must be a tuple")
        previous = 0.0
        for cut in self.cuts:
            positive(cut, "cut", MaterialError, reject_bool=True)
            if cut not in self.radial_edges or not previous < cut < boundary:
                raise MaterialError(
                    "cuts must be increasing radial edges inside the boundary"
                )
            previous = cut
        object.__setattr__(self, "radial_edges", tuple(map(float, self.radial_edges)))
        object.__setattr__(self, "cuts", tuple(map(float, self.cuts)))
        object.__setattr__(self, "cut_energy", float(self.cut_energy))
        for name in ("scaling_radius", "scaling_angle", "decay"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, float(value))

    def _validate_radial(self) -> None:
        """Check element sizes before constructing any provider basis."""
        _radial_axis(self.radial_edges, self.radial_orders)

    def _validate_scaling(self) -> None:
        """Keep the optional infinite element a complete explicit specification."""
        values = (
            self.scaling_radius,
            self.scaling_angle,
            self.infinite_order,
            self.decay,
        )
        if all(value is None for value in values):
            return
        if any(value is None for value in values):
            raise MaterialError("all four scaling fields must be given together")
        assert self.scaling_radius is not None and self.scaling_angle is not None
        assert self.infinite_order is not None and self.decay is not None
        positive(self.scaling_radius, "scaling_radius", MaterialError, reject_bool=True)
        positive(self.scaling_angle, "scaling_angle", MaterialError, reject_bool=True)
        positive(self.decay, "decay", MaterialError, reject_bool=True)
        _count(self.infinite_order, "infinite_order")
        if self.scaling_radius not in self.radial_edges:
            raise MaterialError("scaling_radius must exactly equal a radial edge")
        if self.scaling_angle >= math.pi / 2 or self.infinite_order > _MAX_RADIAL_ORDER:
            raise MaterialError(
                "scaling requires angle < pi/2 and infinite_order <= 64"
            )

    @property
    def identity(self) -> str:  # numpydoc ignore=RT01
        """Stable SHA-256 identity of all resolved basis fields.

        Hexadecimal digest of canonical JSON, including the source record.
        """
        return canonical_digest(asdict(self), finite=True)


def _radial_axis(edges: Sequence[float], orders: Sequence[int]) -> None:
    """Validate an immutable finite-element axis starting at zero.

    - ``edges``: candidate element boundaries in m, beginning with zero; must be a
      tuple.
    - ``orders``: candidate points per element, each between 2 and 64; must be a tuple.
    """
    if type(edges) is not tuple or type(orders) is not tuple:
        raise MaterialError("radial_edges and radial_orders must be tuples")
    if len(edges) < 2 or len(orders) != len(edges) - 1:
        raise MaterialError(
            "radial_edges must contain one more entry than radial_orders"
        )
    if isinstance(edges[0], bool) or edges[0] != 0:
        raise MaterialError("the first radial edge must be zero")
    previous = 0.0
    for edge in edges[1:]:
        positive(edge, "radial edge", MaterialError, reject_bool=True)
        if edge <= previous:
            raise MaterialError("radial_edges must be strictly increasing")
        previous = edge
    for order in orders:
        _count(order, "radial order", 2)
        if order > _MAX_RADIAL_ORDER:
            raise MaterialError("radial orders must be <= 64")


def _absorber_and_gauge(basis: "HaccBasis | TDCISBasis") -> None:
    """Validate a coupled-channel basis's absorber, gauge, cut, step and provenance."""
    values = (
        basis.scaling_radius,
        basis.scaling_angle,
        basis.infinite_order,
        basis.decay,
    )
    if any(value is None for value in values):
        raise MaterialError("all four irECS fields must be given")
    positive(basis.scaling_radius, "scaling_radius", MaterialError, reject_bool=True)
    positive(basis.scaling_angle, "scaling_angle", MaterialError, reject_bool=True)
    positive(basis.decay, "decay", MaterialError, reject_bool=True)
    _count(basis.infinite_order, "infinite_order")
    if basis.scaling_radius not in basis.radial_edges[1:]:
        raise MaterialError("scaling_radius must exactly equal a radial edge")
    if basis.scaling_angle >= math.pi / 2 or basis.infinite_order > _MAX_RADIAL_ORDER:
        raise MaterialError("scaling requires angle < pi/2 and infinite_order <= 64")
    if basis.gauge_radius is not None:
        positive(basis.gauge_radius, "gauge_radius", MaterialError, reject_bool=True)
        if (
            basis.gauge_radius not in basis.radial_edges
            or not basis.gauge_radius < basis.scaling_radius
        ):
            raise MaterialError(
                "gauge_radius must be a radial edge strictly inside scaling_radius"
            )
    positive(basis.cut_energy, "cut_energy", MaterialError, reject_bool=True)
    positive(basis.max_step_au, "max_step_au", MaterialError, reject_bool=True)
    _text(basis.source, "basis source")


def _coerce_floats(basis: "HaccBasis | TDCISBasis") -> None:
    """Store a coupled-channel basis's real fields as plain floats."""
    object.__setattr__(basis, "radial_edges", tuple(map(float, basis.radial_edges)))
    for name in (
        "scaling_radius",
        "scaling_angle",
        "decay",
        "cut_energy",
        "max_step_au",
    ):
        object.__setattr__(basis, name, float(getattr(basis, name)))
    if basis.gauge_radius is not None:
        object.__setattr__(basis, "gauge_radius", float(basis.gauge_radius))


@dataclass(frozen=True)
class HaccBasis:
    """Describe a helium haCC model and basis, a provider preset or a custom one.

    haCC (hybrid anti-symmetrised coupled channels; Majety, Zielinski and Scrinzi,
    New J. Phys. 17, 063002, 2015, doi:10.1088/1367-2630/17/6/063002) expands the
    two-electron state as a correlated neutral plus antisymmetrised products of frozen
    He+ channels with an active electron on a radial finite-element axis absorbed by
    infinite-range exterior complex scaling beyond ``scaling_radius``. Every field is
    SI except ``max_step_au``, an explicitly named exception that preserves the
    provider's exact binary step ceiling in atomic units of time.

    Attributes
    ----------
    ions : {1, 2}
        Frozen He+ shells ``n <= ions``: 1 is haCC(1) (the 1s channel), 2 is haCC(5)
        (1s, 2s, 2p0 and 2p+-1).
    neutral_square : int
        Largest ``l`` of the correlated neutral's ``(l, l, 0)`` squares, 0 to 7.
    radial_edges : tuple of float
        Element boundaries in m, from zero, strictly increasing. Elements beyond
        ``scaling_radius`` are complex-scaled and lie inside the infinite element.
    radial_orders : tuple of int
        Points per element, each 2 to 64.
    angular_limit : {'particle', 'total'}
        Whether ``angular_order`` bounds the active electron's ``l`` or the total ``L``.
    angular_order : int
        The angular bound, 1 to 120.
    scaling_radius : float
        R0 in m, exactly a nonzero radial edge, where irECS starts.
    scaling_angle : float
        irECS angle in rad, strictly between 0 and pi/2.
    infinite_order : int
        Points of the infinite element, 1 to 64.
    decay : float
        Positive infinite-element decay exponent in 1/m.
    gauge_radius : float or None
        Rg in m, a radial edge strictly inside R0: length gauge inside, velocity gauge
        outside (the mixed gauge). ``None`` is the pure velocity-gauge control,
        representable only for a custom basis.
    cut_energy : float
        Positive spectral cut above the ground root in J.
    max_step_au : float
        Positive largest step of ``stepper`` in atomic units of time.
    stepper : {'rk4', 'rk84'}
        The provider's time stepper: classical RK4 (the default), or ``'rk84'``, whose
        eight stages a step reach more than three times as far. The step and the
        stepper belong together: RK4 is unstable at the step of an ``'rk84'`` preset.
    excited_order : int or None
        A lower bound on ``l`` for the channels whose ion is excited, 1 to
        ``angular_order``; ``None`` (the default) gives them ``angular_order``. For
        haCC(5) with a ``'particle'`` limit only: haCC(1) has no such channel.
    source : str
        Provenance: the preset's evidence, or the user's reasons for a custom basis.
    preset : str or None
        The provider's preset identity, ``hacc-helium-<1|5>-v<version>-<16 hex>`` for
        the standard numerics or ``hacc-helium-<1|5>-fast-v<version>-<16 hex>`` for
        the fast variant, or ``None`` for a custom basis. Its model number must agree
        with ``ions``.

    Raises
    ------
    MaterialError
        If a field is out of range, of the wrong type or inconsistent.

    Examples
    --------
    >>> from solprop.nonlinear.tdse import HaccBasis
    >>> a0 = 5.29177210544e-11
    >>> basis = HaccBasis(
    ...     1, 1, tuple(x * a0 for x in (0.0, 1.0, 4.0, 12.0)), (6, 6, 6),
    ...     "particle", 2, 12 * a0, 0.15, 6, 1.0 / a0, 4 * a0, 1e-16, 0.05,
    ...     source="tiny unconverged custom basis",
    ... )
    >>> basis.label, basis.qualified
    ('haCC(1) (custom)', False)
    """

    ions: Literal[1, 2]
    neutral_square: int
    radial_edges: tuple[float, ...]
    radial_orders: tuple[int, ...]
    angular_limit: Literal["particle", "total"]
    angular_order: int
    scaling_radius: float
    scaling_angle: float
    infinite_order: int
    decay: float
    gauge_radius: float | None
    cut_energy: float
    max_step_au: float
    stepper: Literal["rk4", "rk84"] = "rk4"
    _: KW_ONLY
    excited_order: int | None = None
    source: str
    preset: str | None = None

    def __post_init__(self) -> None:
        """Validate the model, axis, absorber, gauge and preset identity."""
        if type(self.ions) is not int or self.ions not in (1, 2):
            raise MaterialError("HaccBasis ions must be 1 (haCC(1)) or 2 (haCC(5))")
        _count(self.neutral_square, "neutral_square", 0)
        if self.neutral_square > _MAX_NEUTRAL_SQUARE:
            raise MaterialError("neutral_square must be <= 7")
        _radial_axis(self.radial_edges, self.radial_orders)
        if self.angular_limit not in ("particle", "total"):
            raise MaterialError("angular_limit must be particle or total")
        _count(self.angular_order, "angular_order")
        if self.angular_order > _MAX_HACC_ANGULAR:
            raise MaterialError("angular_order must be <= 120")
        if self.excited_order is not None:
            _count(self.excited_order, "excited_order")
            if self.ions == 1 or self.angular_limit != "particle":
                raise MaterialError(
                    "excited_order needs haCC(5) (ions=2) and a particle limit"
                )
            if self.excited_order > self.angular_order:
                raise MaterialError("excited_order must be <= angular_order")
        _absorber_and_gauge(self)
        if self.stepper not in ("rk4", "rk84"):
            raise MaterialError("HaccBasis stepper must be rk4 or rk84")
        if self.preset is not None:
            match = (
                _PRESET_IDENTITY.fullmatch(self.preset)
                if isinstance(self.preset, str)
                else None
            )
            if match is None:
                raise MaterialError(
                    "preset must be a provider identity "
                    "hacc-helium-<1|5>[-fast]-v<version>-<16 hex digits>"
                )
            if int(match.group(1)) != (1 if self.ions == 1 else 5):
                raise MaterialError("preset model number disagrees with ions")
            if self.gauge_radius is None:
                raise MaterialError("a preset haCC basis requires a gauge radius")
        _coerce_floats(self)

    @property
    def identity(self) -> str:  # numpydoc ignore=RT01
        """SHA-256 identity of every field, tagged as a haCC basis.

        The ``kind`` tag keeps a haCC identity distinct from any SAE
        :class:`TDSEBasis` identity; ``preset`` distinguishes a preset from a custom
        basis with the same numbers.

        Hexadecimal digest of canonical JSON with ``kind="hacc_helium"``.
        """
        return canonical_digest({"kind": "hacc_helium", **asdict(self)}, finite=True)

    @property
    def label(self) -> str:  # numpydoc ignore=RT01
        """The model's name, with ``(custom)`` for a non-preset basis.

        ``haCC(1)`` or ``haCC(5)``, followed by `` fast`` for the fast preset
        variant and by `` (custom)`` when ``preset`` is ``None``.
        """
        name = "haCC(1)" if self.ions == 1 else "haCC(5)"
        if self.preset is None:
            return f"{name} (custom)"
        return name if self.variant == "standard" else f"{name} fast"

    @property
    def variant(self) -> Literal["standard", "fast"] | None:  # numpydoc ignore=RT01
        """The preset's numerics variant, read from its identity.

        ``'fast'`` for a ``hacc-helium-<1|5>-fast-...`` identity, ``'standard'``
        for any other preset, ``None`` for a custom basis.
        """
        if self.preset is None:
            return None
        match = _PRESET_IDENTITY.fullmatch(self.preset)
        assert match is not None  # validated at construction
        return "fast" if match.group(2) else "standard"

    @property
    def qualified(self) -> bool:  # numpydoc ignore=RT01
        """Whether the record claims a provider preset's qualification.

        The claim is verified against the installed provider when the binding
        prepares the model; a custom basis is never qualified.

        True exactly when ``preset`` is set.
        """
        return self.preset is not None


@dataclass(frozen=True)
class TDCISBasis:
    """Describe an argon TDCIS model and basis (research status).

    Singlet time-dependent configuration-interaction singles of argon with 3s and 3p
    holes and no spin-orbit coupling: the Hartree-Fock ground state plus one electron
    promoted from a 3s or 3p orbital, the active electron on a radial finite-element
    axis absorbed by infinite-range exterior complex scaling beyond
    ``scaling_radius``. It runs on the provider's coupled-channel route, as
    :class:`HaccBasis` does, and its current is the whole atom's. Every field is SI
    except ``max_step_au``, an explicitly named exception that preserves the
    provider's exact binary step ceiling in atomic units of time.

    No record is qualified here. A record is custom, or it names the provider's argon
    preset. The provider qualifies its preset for the nonlinear part of the current in
    a propagation's band; this package does not carry that status yet, and records
    every argon run as unqualified. The preset's numerical sensitivities are single
    rungs. The
    escaped-electron closure of the total current, which the cubic replacement
    requires, needs a mixed gauge. The provider puts the closure sphere at the largest
    element edge strictly below ``gauge_radius`` and needs at least two elements inside
    that sphere, so ``gauge_radius`` must be the fourth edge or beyond. The closure
    takes the frozen 3s and 3p orbitals to lie inside its sphere; the provider reports
    a bound on what that neglects with every call.

    Attributes
    ----------
    thresholds : {'experimental_holes', 'hf'}
        Hole energies: the measured 3p and 3s ionisation thresholds, or the
        Hartree-Fock orbital energies.
    radial_edges : tuple of float
        Element boundaries in m, from zero, strictly increasing.
    radial_orders : tuple of int
        Points per element, each 2 to 64.
    angular_order : int
        Largest ``l`` of the active electron, 1 to 120.
    scaling_radius : float
        R0 in m, exactly a nonzero radial edge, where irECS starts.
    scaling_angle : float
        irECS angle in rad, strictly between 0 and pi/2.
    infinite_order : int
        Points of the infinite element, 1 to 64.
    decay : float
        Positive infinite-element decay exponent in 1/m.
    gauge_radius : float or None
        Rg in m, a radial edge strictly inside R0: length gauge inside, velocity gauge
        outside (the mixed gauge). ``None`` is the pure velocity-gauge control, whose
        total current has no escaped-electron closure.
    cut_energy : float
        Positive spectral cut above the ground root in J.
    max_step_au : float
        Positive largest RK4 step in atomic units of time.
    source : str
        Provenance: the preset's evidence, or the user's reasons for a custom basis.
    preset : str or None
        The provider's argon preset identity, ``tdcis-argon-v<version>-<16 hex>``,
        or ``None`` for a custom basis. The binding refuses a record
        whose identity or numerical fields the installed provider's preset does not
        reproduce. Build one with :func:`solprop.driver.tdse.tdcis_preset`.

    Raises
    ------
    MaterialError
        If a field is out of range, of the wrong type or inconsistent.

    Examples
    --------
    >>> from solprop.nonlinear.tdse import TDCISBasis
    >>> a0 = 5.29177210544e-11
    >>> basis = TDCISBasis(
    ...     "experimental_holes", tuple(x * a0 for x in (0.0, 1.0, 2.0, 4.0, 12.0)),
    ...     (6, 6, 6, 6), 2, 12 * a0, 0.15, 6, 1.0 / a0, 4 * a0, 1e-16, 0.05,
    ...     source="tiny unconverged basis",
    ... )
    >>> basis.label, basis.qualified
    ('argon TDCIS (custom)', False)
    """

    thresholds: Literal["experimental_holes", "hf"]
    radial_edges: tuple[float, ...]
    radial_orders: tuple[int, ...]
    angular_order: int
    scaling_radius: float
    scaling_angle: float
    infinite_order: int
    decay: float
    gauge_radius: float | None
    cut_energy: float
    max_step_au: float
    _: KW_ONLY
    source: str
    preset: str | None = None

    def __post_init__(self) -> None:
        """Validate the thresholds, axis, absorber, gauge and preset identity."""
        if self.thresholds not in ("experimental_holes", "hf"):
            raise MaterialError(
                "TDCISBasis thresholds must be experimental_holes or hf"
            )
        _radial_axis(self.radial_edges, self.radial_orders)
        _count(self.angular_order, "angular_order")
        if self.angular_order > _MAX_HACC_ANGULAR:
            raise MaterialError("angular_order must be <= 120")
        _absorber_and_gauge(self)
        if self.preset is not None:
            if not isinstance(self.preset, str) or not _TDCIS_PRESET_IDENTITY.fullmatch(
                self.preset
            ):
                raise MaterialError(
                    "preset must be a provider identity "
                    "tdcis-argon-v<version>-<16 hex digits> or None"
                )
            if self.gauge_radius is None:
                raise MaterialError("a preset TDCIS basis requires a gauge radius")
        _coerce_floats(self)

    @property
    def identity(self) -> str:  # numpydoc ignore=RT01
        """SHA-256 identity of every field, tagged as an argon TDCIS basis.

        Hexadecimal digest of canonical JSON with ``kind="tdcis_argon"``.
        """
        return canonical_digest({"kind": "tdcis_argon", **asdict(self)}, finite=True)

    @property
    def label(self) -> str:  # numpydoc ignore=RT01
        """The model's name, with ``(custom)`` for a non-preset basis.

        ``argon TDCIS``, followed by `` (custom)`` when ``preset`` is ``None``.
        """
        return "argon TDCIS (custom)" if self.preset is None else "argon TDCIS"

    @property
    def first_line(self) -> float:  # numpydoc ignore=RT01
        """Photon energy in J of the model's first bound line.

        Read from :data:`TDCIS_FIRST_LINE` by the ``thresholds`` option.
        """
        return TDCIS_FIRST_LINE[self.thresholds]

    @property
    def qualified(self) -> bool:  # numpydoc ignore=RT01
        """Whether the record claims a provider preset's qualification.

        Always False: the provider's status of its preset, which it qualifies for
        one quantity, is not carried here, so naming the preset does not qualify
        the record.
        """
        return False


@dataclass(frozen=True)
class ExternalAtom:
    """Declare a user's own atomic model for the TDSE response (SEP 64).

    An inert record of what the atom is, in the place of a basis record: it holds no
    callable and reading it imports nothing. The atom itself is one of two forms:

    - ``form="factory"``: an importable function that builds the atom in the provider's
      worker process. It can be identified, resumed and killed; use it for anything
      published.
    - ``form="law"``: a Python callable passed to the run beside this record
      (``tdse_law=``) and run in solprop's process. Its code is identified only by
      `declared_identity`.

    What either returns is :class:`solprop.driver.atomic_provider.AtomicResponse`: the
    total current and its first order in the field, per atom.

    Attributes
    ----------
    declared_identity : str
        Which model and version this is, in the user's words: 1 to 128 characters of
        ``[A-Za-z0-9._+-]``. A factory's provider must report the same string.
    form : {'factory', 'law'}
        Where the atom's code comes from.
    factory : str or None
        ``"package.module:function"``, importable in the worker; required for the
        factory form and refused for a law.
    parameters : mapping, str or None
        The factory's keyword arguments: finite numbers, strings, booleans, ``None``,
        and lists and mappings of them. Held as their canonical JSON text, which
        :attr:`arguments` reads back. Refused for a law.
    module_sha256 : str or None
        SHA-256 the factory's module file must have, 64 lowercase hex digits; ``None``
        does not pin it. Refused for a law.
    closed_current : bool
        Whether the total current includes the current of the electrons that have left
        the atom. An atom without it is a research control, and the run warns.
    escaped_norm : bool
        Whether the atom returns the expected number of electrons that have left it,
        per atom; requires `closed_current`.
    escape_radius : float or None
        Radius in m of the sphere outside which `escaped_norm` counts electrons, or
        ``None`` for an ionised fraction, which has no sphere.
    max_peak_intensity : float or None
        Peak intensity in W/m^2 the model is declared for; a call above it is flagged.
    source : str
        Where the model comes from.

    Raises
    ------
    MaterialError
        If a field is malformed, or the form, the closure and the norm disagree.

    Examples
    --------
    >>> from solprop.nonlinear.tdse import ExternalAtom
    >>> atom = ExternalAtom(
    ...     "cubic-1", form="factory", factory="my_atoms:make_cubic",
    ...     parameters={"gamma": 5.2e-53}, closed_current=True, source="a test law",
    ... )
    >>> atom.label, atom.arguments
    ('external atom cubic-1', {'gamma': 5.2e-53})
    """

    declared_identity: str
    _: KW_ONLY
    form: Literal["factory", "law"]
    source: str
    factory: str | None = None
    parameters: Mapping[str, object] | str | None = None
    module_sha256: str | None = None
    closed_current: bool = False
    escaped_norm: bool = False
    escape_radius: float | None = None
    max_peak_intensity: float | None = None

    def __post_init__(self) -> None:
        """Validate the record; hold the parameters as canonical JSON."""
        if not isinstance(
            self.declared_identity, str
        ) or not _DECLARED_IDENTITY.fullmatch(self.declared_identity):
            raise MaterialError(
                "an external atom's declared_identity must be 1 to 128 characters of "
                f"[A-Za-z0-9._+-], got {self.declared_identity!r}"
            )
        _text(self.source, "an external atom's source")
        if self.form not in ("factory", "law"):
            raise MaterialError("an external atom's form must be 'factory' or 'law'")
        if self.form == "law":
            given = [
                name
                for name in ("factory", "parameters", "module_sha256")
                if getattr(self, name) is not None
            ]
            if given:
                raise MaterialError(
                    f"form='law' takes no {', '.join(given)}: a law is a callable "
                    "passed to the run as tdse_law=, with its parameters bound"
                )
        else:
            self._validate_factory()
        for name in ("closed_current", "escaped_norm"):
            if type(getattr(self, name)) is not bool:
                raise MaterialError(f"an external atom's {name} must be a bool")
        if self.escaped_norm and not self.closed_current:
            raise MaterialError(
                "escaped_norm requires closed_current: the electrons it counts must "
                "be in the total current"
            )
        if self.escape_radius is not None and not self.escaped_norm:
            raise MaterialError("escape_radius requires escaped_norm")
        for name in ("escape_radius", "max_peak_intensity"):
            value = getattr(self, name)
            if value is not None:
                positive(value, name, MaterialError, reject_bool=True)
                object.__setattr__(self, name, float(value))

    def _validate_factory(self) -> None:
        """Require an importable name, JSON arguments and a well-formed digest."""
        if not isinstance(self.factory, str) or not _FACTORY.fullmatch(self.factory):
            raise MaterialError(
                "form='factory' requires factory='package.module:function', got "
                f"{self.factory!r}"
            )
        parameters: object = {} if self.parameters is None else self.parameters
        try:
            if isinstance(parameters, str):
                parameters = json.loads(parameters)
            if not isinstance(parameters, Mapping) or not all(
                isinstance(key, str) and key.isidentifier()
                for key in cast("Mapping[object, object]", parameters)
            ):
                raise TypeError("keyword names must be identifiers")
            encoded = canonical_json(
                dict(cast("Mapping[str, object]", parameters)), finite=True
            )
        except (TypeError, ValueError) as error:
            raise MaterialError(
                "an external atom's parameters must be keyword arguments JSON can "
                f"hold, with finite numbers: {error}"
            ) from error
        object.__setattr__(self, "parameters", encoded)
        if self.module_sha256 is not None and (
            not isinstance(self.module_sha256, str)
            or not _SHA256.fullmatch(self.module_sha256)
        ):
            raise MaterialError("module_sha256 must be 64 lowercase hex digits or None")

    @property
    def arguments(self) -> dict[str, object]:  # numpydoc ignore=RT01
        """The factory's keyword arguments; empty for a law."""
        if self.parameters is None:
            return {}
        return json.loads(cast("str", self.parameters))

    @property
    def identity(self) -> str:  # numpydoc ignore=RT01
        """SHA-256 of every field, tagged as an external atom.

        It identifies the declaration, not the code that carries it out.
        """
        return canonical_digest({"kind": "external", **asdict(self)}, finite=True)

    @property
    def label(self) -> str:  # numpydoc ignore=RT01
        """Name used in records and messages: ``external atom <declared_identity>``."""
        return f"external atom {self.declared_identity}"

    @property
    def preset(self) -> None:  # numpydoc ignore=RT01
        """None: an external atom is no provider preset."""

    @property
    def qualified(self) -> bool:  # numpydoc ignore=RT01
        """False: solprop qualifies no external atom."""
        return False


@dataclass(frozen=True)
class TDSEAtomicWindow:
    """Drive the atom only over an interval of the optical lattice (SEP 20, 4.6).

    The atom starts from its ground state at the first lattice sample at or after
    ``-duration / 2`` and stops at the last at or before ``+duration / 2``. The drive
    and the nonlinear source are both multiplied by the same gate: a Planck taper of
    width ``taper`` inside each end, one between the tapers and zero outside. The gate
    is the source gate of the windowed response, so a window needs a policy whose
    source is gated: the native closure for the single-active-electron model, any
    admitted policy of a whole-atom model. Dropping the field outside the window is a
    finite-memory approximation, not a property of FFT padding.

    Attributes
    ----------
    duration : float or None
        Nominal atomic duration in s, finite and positive. ``None`` is resolved from
        the capillary request's ``trange``; a direct construction must give it.
    taper : float
        Width of each inner Planck taper in s, finite and positive; it must be less
        than half the duration.
    continuation : {"none", "escaped_electrons"} or None
        What the source does with the freed electrons after the window (SEP 60).
        ``"none"`` holds the atom's current there. ``"escaped_electrons"`` also goes
        on driving the escaped electrons with the field after the window, using the
        escaped norm the provider reports at the window's end. ``None`` is resolved
        when the response is declared, to ``"escaped_electrons"`` wherever the basis
        admits the term and to ``"none"`` otherwise; the resolved value is recorded.

    Raises
    ------
    MaterialError
        If a value is non-finite, non-positive, boolean, the taper is not shorter
        than half the duration, or the continuation is not one of the names above.
    """

    duration: float | None = None
    taper: float = 5e-15
    continuation: TDSEContinuation | None = None

    def __post_init__(self) -> None:
        """Validate the duration, taper and continuation before any grid is known."""
        if self.continuation is not None and (
            type(self.continuation) is not str
            or self.continuation not in ("none", "escaped_electrons")
        ):
            raise MaterialError(
                "atomic window continuation must be 'none', 'escaped_electrons' or None"
            )
        positive(self.taper, "atomic window taper", MaterialError, reject_bool=True)
        object.__setattr__(self, "taper", float(self.taper))
        if self.duration is not None:
            positive(
                self.duration, "atomic window duration", MaterialError, reject_bool=True
            )
            object.__setattr__(self, "duration", float(self.duration))
            if not self.taper < self.duration / 2:
                raise MaterialError(
                    "atomic window taper must be less than half its duration"
                )


@dataclass(frozen=True)
class TDSEDriveBand:
    """Low-pass the field that drives the atom, and nothing else.

    Field components at wavelengths longer than ``pass_wavelength`` reach the atom
    whole, those shorter than ``stop_wavelength`` do not reach it, and between them the
    weight is ``cos^2(pi (omega - omega_pass) / (2 (omega_stop - omega_pass)))``. The
    weight multiplies the lab-frame spectrum before the atom's nodal fields are
    synthesised. The optmat Kerr term of ``optmat_cubic`` or ``optmat_complement`` is
    formed from the whole field and the source enters every bin. The share of that
    term which ``optmat_complement`` subtracts from the atom's current is formed from
    the filtered field, as the atom's response is.

    The band removes the part of the source that is linear in the field's own content
    near a bound line of the atomic model, which otherwise limits the propagation step
    when the frequency grid reaches the line. It is an approximation: the atom's
    response to the removed components, including their linear response beyond
    optmat's, is dropped.

    Attributes
    ----------
    pass_wavelength : float
        Shortest wavelength in m that reaches the atom whole, finite and positive.
    stop_wavelength : float
        Longest wavelength in m that does not reach the atom, finite, positive and
        shorter than ``pass_wavelength``.

    Raises
    ------
    MaterialError
        If a value is non-finite, non-positive or boolean, or the stop wavelength is
        not shorter than the pass wavelength.
    """

    pass_wavelength: float
    stop_wavelength: float

    def __post_init__(self) -> None:
        """Validate the two wavelengths before any grid is known."""
        for name in ("pass_wavelength", "stop_wavelength"):
            positive(
                getattr(self, name),
                f"drive band {name}",
                MaterialError,
                reject_bool=True,
            )
            object.__setattr__(self, name, float(getattr(self, name)))
        if not self.stop_wavelength < self.pass_wavelength:
            raise MaterialError(
                "drive band stop_wavelength must be shorter than pass_wavelength"
            )


@dataclass(frozen=True)
class TDSEConsistency:
    """Set the policy of the haCC weak-field linear consistency check (SEP 20, 5.4).

    Before the first propagation call of a haCC run the per-atom linear
    susceptibility of the model is compared with optmat's helium through the ratio
    kappa_1. ``|kappa_1 - 1| <= warn`` passes, up to ``refuse`` warns, above it
    refuses; an invalid extraction always refuses. These are policy, not physics:
    they never enter a descriptor, identity or resume key.

    Attributes
    ----------
    warn : float
        Positive finite warning bound on ``|kappa_1 - 1|``; default 0.1.
    refuse : float
        Finite refusal bound, at least ``warn``; default 0.3, the range of gross
        errors (an electron count applied twice, a sign, a unit).
    enforce : bool
        False skips the check entirely, with a warning: no atomic call, no cache.
    band_rule : bool
        The band rule of argon TDCIS (SEP 56): the stop of the drive band, or the
        foot of the frequency window when there is no band, must lie at least
        :data:`TDCIS_LINE_MARGIN` below the model's first line. True refuses a run
        that breaks it; False admits the run with a warning, for a study of the
        line. It applies to no other model.
    ratio_rule : bool
        The measured ratio of the Kerr complement (SEP 56, check 17): the declared
        ``cubic_ratio`` must agree with the ratio the check measures from the
        provider's Kerr coefficient, within that measurement's residual. True
        refuses a run that disagrees; False admits it with a warning. The
        measurement is made either way, except when ``enforce`` is False or the
        linear check has already refused the run.

    Raises
    ------
    MaterialError
        If a bound is boolean, non-finite, non-positive or ``warn > refuse``.
    """

    warn: float = 0.1
    refuse: float = 0.3
    enforce: bool = True
    band_rule: bool = True
    ratio_rule: bool = True

    def __post_init__(self) -> None:
        """Validate the bounds and the switches."""
        positive(self.warn, "consistency warn", MaterialError, reject_bool=True)
        positive(self.refuse, "consistency refuse", MaterialError, reject_bool=True)
        if self.warn > self.refuse:
            raise MaterialError("consistency warn must not exceed refuse")
        if type(self.enforce) is not bool:
            raise MaterialError("consistency enforce must be a bool")
        if type(self.band_rule) is not bool:
            raise MaterialError("consistency band_rule must be a bool")
        if type(self.ratio_rule) is not bool:
            raise MaterialError("consistency ratio_rule must be a bool")
        object.__setattr__(self, "warn", float(self.warn))
        object.__setattr__(self, "refuse", float(self.refuse))


@dataclass(frozen=True)
class TDSECalibration:
    """Record the qualification status and domain of one calibration.

    Attributes
    ----------
    identity : str
        Persistent identity of the measured or explicitly provisional record.
    status : {'research', 'qualified'}
        Whether the declared domain has supporting qualification evidence.
    basis_identity : str
        Identity of the resolved basis used for that record.
    wavelength_range : tuple of float
        Increasing positive wavelength bounds in m; these describe the stated
        calibration, not arbitrary broadband frequency mixing.
    source : str
        Evidence reference, including the source of a research hypothesis.
    uncertainty : float or None
        Nonnegative finite relative uncertainty; required for a qualified record.
    limitations : tuple of str
        Explicit interpretation limits; a research record requires at least one.
    """

    identity: str
    status: Literal["research", "qualified"]
    basis_identity: str
    wavelength_range: tuple[float, float]
    _: KW_ONLY
    source: str
    uncertainty: float | None = None
    limitations: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Refuse a qualified label without its domain, identity and uncertainty."""
        for name in ("identity", "basis_identity", "source"):
            _text(getattr(self, name), name)
        if self.status not in ("research", "qualified"):
            raise MaterialError("calibration status must be research or qualified")
        if type(self.wavelength_range) is not tuple or len(self.wavelength_range) != 2:
            raise MaterialError("wavelength_range must be a pair")
        for wavelength in self.wavelength_range:
            positive(
                wavelength, "calibration wavelength", MaterialError, reject_bool=True
            )
        if self.wavelength_range[0] >= self.wavelength_range[1]:
            raise MaterialError("wavelength_range must be increasing")
        _strings(self.limitations, "limitations")
        if self.uncertainty is not None and (
            isinstance(self.uncertainty, bool)
            or not math.isfinite(self.uncertainty)
            or self.uncertainty < 0
        ):
            raise MaterialError(
                "calibration uncertainty must be nonnegative and finite"
            )
        if self.status == "qualified" and self.uncertainty is None:
            raise MaterialError("qualified calibration requires uncertainty")
        if self.status == "research" and not self.limitations:
            raise MaterialError("research calibration requires explicit limitations")


@dataclass(frozen=True)
class TDSESampling:
    """Specify integer refinement of the existing fine response lattice.

    Attributes
    ----------
    refinement : int
        Positive power of two multiplying the existing fine sample count.
        The coarse spectrum, time window and collars stay fixed. No tail taper,
        endpoint duplication or field-area correction is applied.
    """

    refinement: int = 1

    def __post_init__(self) -> None:
        """Admit only refinements that preserve the existing binary lattice."""
        _count(self.refinement, "refinement")
        if self.refinement & (self.refinement - 1):
            raise MaterialError("refinement must be a power of two")


@dataclass(frozen=True)
class TDSEExecution:
    """Declare runtime resources separately from the atomic scientific model.

    Attributes
    ----------
    device : {'cpu', 'cuda', 'hip'}
        Required installed provider execution family; there is no implicit fallback.
    memory_limit : int or None
        Positive persistent-memory budget in bytes, or no explicit limit.
    max_batch_rows : int
        Positive maximum number of radial rows in one provider call.
    max_atomic_calls : int or None
        Positive limit on attempted provider calls, including failures and diagnostics.
    complement : {'deterministic', 'vendor_blas'}
        Explicit provider projector arithmetic; availability is checked at preparation.
    hacc_cache : str or None
        Directory of the provider's haCC setup cache, which keeps the field-independent
        order-one kernel and helium neutral between worker starts; held as a string.
        ``None`` passes nothing, so the provider follows its own environment variable
        ``PYRORAPTOR_HACC_CACHE`` (no cache when that is unset). haCC responses only;
        the provider must accept a ``cache`` argument. Never part of the resume
        identity.
    trust_declared_identity : bool
        The user's statement that an external atom's ``declared_identity`` names the
        same model as before (SEP 64). It lets a run with an in-process law resume, and
        a run with a factory resume although its module or its data have changed since;
        a known change is then a warning. False refuses both. Never part of the resume
        identity.
    """

    device: Literal["cpu", "cuda", "hip"] = "cpu"
    memory_limit: int | None = None
    max_batch_rows: int = 32
    max_atomic_calls: int | None = None
    complement: Literal["deterministic", "vendor_blas"] = "deterministic"
    hacc_cache: str | os.PathLike[str] | None = None
    trust_declared_identity: bool = False

    def __post_init__(self) -> None:
        """Validate resource limits without importing or initializing a runtime."""
        if type(self.trust_declared_identity) is not bool:
            raise MaterialError("TDSE trust_declared_identity must be a bool")
        if self.device not in ("cpu", "cuda", "hip"):
            raise MaterialError("TDSE device must be cpu, cuda or hip")
        if self.complement not in ("deterministic", "vendor_blas"):
            raise MaterialError("TDSE complement must be deterministic or vendor_blas")
        if self.hacc_cache is not None:
            # A string keeps the execution record JSON-compatible in run metadata.
            try:
                directory = os.fspath(self.hacc_cache)
            except TypeError:
                directory = None
            if not isinstance(directory, str) or not directory.strip():
                raise MaterialError("TDSE hacc_cache must name a directory")
            object.__setattr__(self, "hacc_cache", directory)
        _count(self.max_batch_rows, "max_batch_rows")
        for name in ("memory_limit", "max_atomic_calls"):
            value = getattr(self, name)
            if value is not None:
                _count(value, name)


@dataclass(frozen=True)
class TDSEGasResponse:
    """Own the complete electronic nonlinear response of a scalar gas.

    Attributes
    ----------
    target : str
        ``helium`` for ``model="sae"`` and ``model="hacc"``, ``argon`` for
        ``model="tdcis"``, either for ``model="external"``, in its prepared ground
        state.
    basis : TDSEBasis, HaccBasis, TDCISBasis or ExternalAtom
        Fully resolved atomic specification: an SAE radial, angular, spectral-cut and
        potential record for ``model="sae"``, a haCC model and basis for
        ``model="hacc"``, an argon TDCIS model and basis for ``model="tdcis"``, or the
        declaration of a user's own atom for ``model="external"``.
    max_atomic_step : float
        Positive maximum internal atomic step in s; actual subdivision is recorded.
        For haCC and TDCIS it must equal ``basis.max_step_au`` in seconds within two
        units in the last place; the provider receives ``basis.max_step_au`` itself.
        An external atom's factory receives it as its plan request's ``max_step``; a
        law does not see it.
    kerr_model : {'optmat_cubic', 'tdse_shadow', 'tdse_native', 'optmat_complement'}
        Cubic replacement policy. The native option retains the complete native
        nonlinear current after first-order subtraction, with explicit scaling, and
        its source is always gated and edge-free (SEP 26): the remainder ``S`` is
        multiplied by the fine-grid temporal Planck collar, or by the atomic window's
        gate when one is set, and the edge term is subtracted, ``F[g S] - F[g' S] /
        (i omega)`` on the active bins, the transform of the current held at its
        taper-weighted value after the window rather than switched off. The gate
        needs a steady-current certificate of at most 1e-10 on the lattice and band,
        checked at translation. Raw provider currents are unchanged; the cubic
        replacements are never gated.
        haCC and an external atom admit ``tdse_native`` only. Argon TDCIS admits
        ``optmat_cubic``, for
        which the provider returns the third order of the closed whole-atom current,
        and ``tdse_native``; it refuses ``tdse_shadow``. With an atomic window, the
        TDCIS ``optmat_cubic`` remainder (the total current less its first and third
        orders) is gated and made edge-free exactly as the native remainder is, with
        the same certificate; optmat's cubic term itself is never gated.
        ``optmat_complement`` (argon TDCIS only, research status) keeps the model's
        own third order. Its polarisation is optmat's whole instantaneous term
        ``eps0 chi3 n0 E^3``, with the cubic coefficient at the grid's reference
        wavelength, formed from the whole field and never gated. Its current is
        ``n0 [j_tot - j_1 - cubic_ratio eps0 chi3 d/dt E_d^3]``, gated and edge-free
        as for ``tdse_native``: the total current less its first order and less the
        share of optmat's term that the model already holds, for the field ``E_d``
        the atom received (the drive after the drive band and the atomic window's
        gate). The model supplies its third order with its own dispersion and
        optmat the constant part that the model lacks; where the atom is not driven
        the field sees optmat's whole term. The provider is asked for the first
        order only, so the velocity gauge is admitted as for ``tdse_native``.
    remainder_scale : float
        Positive finite dimensionless current-remainder scale. Applied after
        subtracting the raw first-order current for ``tdse_native``, or the raw
        first- and third-order currents for the other policies. Native scale 1
        retains the unscaled nonlinearity; any other positive value is explicit.
        haCC, TDCIS and an external atom require exactly 1.0: their current is already
        the whole atom's.
    calibration : TDSECalibration
        Separate evidence identity and domain; never an implicit electron multiplier.
    sampling : TDSESampling
        Response-lattice refinement policy.
    cubic_scale : float or None
        Positive finite dimensionless third-order dipole scale, required only for
        ``tdse_shadow``. It is independent of ``remainder_scale``.
    cubic_ratio : float or None
        The model's share ``r`` of optmat's cubic coefficient at the grid's reference
        wavelength, dimensionless, finite and strictly between 0 and 1: a declared
        number, which solprop does not measure. Required for ``optmat_complement``,
        which subtracts ``r`` times optmat's instantaneous cubic current of the
        field the atom received from the atom's current, and refused for every other
        policy. Outside the atomic window the atom is not driven and nothing is
        subtracted, so the field there sees optmat's whole cubic term. In the
        convention of
        ``solprop.driver.tdse_consistency.cubic_evidence``, whose ``kappa_3`` is
        optmat's coefficient over the model's, ``r = 1 / kappa_3``. Recorded in a
        descriptor and in run metadata whether set or not, as every new
        configuration field is; the descriptor schema that added it is version 6.
    model : {'sae', 'hacc', 'tdcis', 'external'}
        Atomic model family, which must match the basis type and the target.
    atomic_window : TDSEAtomicWindow, 'auto' or None
        Interval of the optical lattice the atom is driven over. ``"auto"``
        resolves to ``None`` (the full lattice) for SAE and to
        ``TDSEAtomicWindow()`` (the requested duration, 5 fs tapers) for haCC, TDCIS
        and an external atom. An explicit ``None`` selects the full lattice for them
        too. SAE admits
        a window with ``tdse_native`` only.
    drive_band : TDSEDriveBand or None
        Low-pass of the field that drives the atom; ``None`` drives it with the whole
        field. Argon TDCIS with ``optmat_cubic`` or ``optmat_complement`` only, whose
        optmat Kerr term keeps the whole field. With ``optmat_complement`` the
        model's own share of the third order and the share subtracted for it both
        come from the filtered field, so a component beyond the stop sees optmat's
        whole Kerr term.
        Recorded in a descriptor and in run metadata whether set or not, as every
        new configuration field is; the descriptor schema that added it is
        version 6.
    consistency : TDSEConsistency
        Policy of the weak-field check of haCC, TDCIS and an external atom; only the
        default is admitted for SAE. Never part of a descriptor, identity or resume key.
    """

    target: str
    basis: TDSEBasis | HaccBasis | TDCISBasis | ExternalAtom
    max_atomic_step: float
    kerr_model: TDSEKerrModel
    remainder_scale: float
    calibration: TDSECalibration
    sampling: TDSESampling
    _: KW_ONLY
    cubic_scale: float | None = None
    cubic_ratio: float | None = None
    model: TDSEModel = "sae"
    atomic_window: TDSEAtomicWindow | Literal["auto"] | None = "auto"
    drive_band: TDSEDriveBand | None = None
    consistency: TDSEConsistency = field(
        default=TDSEConsistency(), metadata={"record": False}
    )

    def __post_init__(self) -> None:
        """Admit the declared source closures without hidden rescaling."""
        self._validate_records()
        positive(
            self.max_atomic_step, "max_atomic_step", MaterialError, reject_bool=True
        )
        positive(
            self.remainder_scale, "remainder_scale", MaterialError, reject_bool=True
        )
        self._validate_policy()
        if isinstance(self.basis, HaccBasis | TDCISBasis):
            self._validate_whole_atom(self.basis)
        elif isinstance(self.basis, ExternalAtom):
            self._validate_external()
        elif self.consistency != TDSEConsistency():
            raise MaterialError("the consistency check applies to haCC responses only")
        if self.kerr_model == "tdse_shadow":
            if self.cubic_scale is None:
                raise MaterialError("tdse_shadow requires cubic_scale")
            positive(self.cubic_scale, "cubic_scale", MaterialError, reject_bool=True)
        elif self.cubic_scale is not None:
            raise MaterialError("cubic_scale is available only for tdse_shadow")
        self._validate_cubic_ratio()
        self._resolve_window()
        self._require_native_window()
        self._require_cubic_window_and_sphere()
        if self.drive_band is not None:
            if not isinstance(self.drive_band, TDSEDriveBand):
                raise MaterialError("drive_band must be a TDSEDriveBand record or None")
            if self.model != "tdcis" or self.kerr_model not in (
                "optmat_cubic",
                "optmat_complement",
            ):
                raise MaterialError(
                    "a drive band is available for model='tdcis' with "
                    "kerr_model='optmat_cubic' or 'optmat_complement' only: the "
                    "native control would take its whole cubic response from the "
                    "filtered field"
                )
        if isinstance(self.basis, TDSEBasis):
            order = 1 if self.kerr_model == "tdse_native" else 3
            if self.basis.lmax < order:
                raise MaterialError(f"this TDSE closure requires lmax >= {order}")
        if self.calibration.basis_identity != self.basis.identity:
            raise MaterialError(
                "calibration basis_identity does not match the resolved basis"
            )

    def _validate_records(self) -> None:
        """Require the target, model and the record types each model needs."""
        if self.model not in _TARGETS:
            raise MaterialError("TDSE model must be sae, hacc, tdcis or external")
        if self.target not in _TARGETS[self.model]:
            targets = " or ".join(repr(one) for one in _TARGETS[self.model])
            raise MaterialError(
                "TDSEGasResponse supports helium (sae, hacc, external) and argon "
                f"(tdcis, external) only: model={self.model!r} requires "
                f"target={targets}"
            )
        if not isinstance(self.calibration, TDSECalibration):
            raise MaterialError(
                "TDSEGasResponse requires a basis and calibration record"
            )
        expected = {
            "sae": TDSEBasis,
            "hacc": HaccBasis,
            "tdcis": TDCISBasis,
            "external": ExternalAtom,
        }[self.model]
        if not isinstance(self.basis, expected):
            if isinstance(self.basis, (TDSEBasis, HaccBasis, TDCISBasis, ExternalAtom)):
                raise MaterialError(
                    f"model={self.model!r} requires a {expected.__name__}, "
                    f"not a {type(self.basis).__name__}"
                )
            raise MaterialError(
                "TDSEGasResponse requires a basis and calibration record"
            )
        if not isinstance(self.sampling, TDSESampling):
            raise MaterialError("TDSEGasResponse requires a sampling record")
        if not isinstance(self.consistency, TDSEConsistency):
            raise MaterialError("consistency must be a TDSEConsistency record")

    def _validate_policy(self) -> None:
        """Require a known Kerr policy, and argon TDCIS for the complement."""
        if self.kerr_model not in (
            "optmat_cubic",
            "tdse_shadow",
            "tdse_native",
            "optmat_complement",
        ):
            raise MaterialError("unknown TDSE Kerr model")
        if self.kerr_model == "optmat_complement" and self.model != "tdcis":
            raise MaterialError(
                f"model={self.model!r} refuses kerr_model='optmat_complement': the "
                "complement of the model's own third order is available for "
                "model='tdcis' only"
            )

    def _validate_cubic_ratio(self) -> None:
        """Require the declared cubic share of ``optmat_complement``, and only there."""
        if self.kerr_model != "optmat_complement":
            if self.cubic_ratio is not None:
                raise MaterialError(
                    "cubic_ratio is available only for optmat_complement"
                )
            return
        if self.cubic_ratio is None:
            raise MaterialError("optmat_complement requires cubic_ratio")
        positive(self.cubic_ratio, "cubic_ratio", MaterialError, reject_bool=True)
        if not self.cubic_ratio < 1:
            raise MaterialError(
                "cubic_ratio must be less than 1: it is the model's share of optmat's "
                f"cubic coefficient, got {self.cubic_ratio!r}"
            )

    def _validate_whole_atom(self, basis: HaccBasis | TDCISBasis) -> None:
        """Apply the whole-atom rules of SEP 20 section 5.1 to a haCC or TDCIS model."""
        name = "haCC" if isinstance(basis, HaccBasis) else "TDCIS"
        if isinstance(basis, HaccBasis) and self.kerr_model != "tdse_native":
            raise MaterialError(
                f"haCC refuses kerr_model={self.kerr_model!r}: the provider has no "
                "third order of the closed whole-atom current; use tdse_native"
            )
        if self.kerr_model == "tdse_shadow":
            raise MaterialError(
                "TDCIS refuses kerr_model='tdse_shadow': use optmat_cubic (the cubic "
                "replacement) or tdse_native"
            )
        if self.kerr_model == "optmat_cubic" and basis.gauge_radius is None:
            raise MaterialError(
                "TDCIS in the velocity gauge (gauge_radius=None) refuses "
                "kerr_model='optmat_cubic': the cubic replacement subtracts the third "
                "order of the closed total current, and the velocity gauge has no "
                "escaped-electron closure; use a mixed gauge or tdse_native"
            )
        # Exactly one: the closed current already counts every electron of one atom
        # (SEP 20 section 4.2). nextafter(1.0, 2.0) is refused as well.
        if self.remainder_scale != 1.0:
            raise MaterialError(
                f"{name} requires remainder_scale == 1.0: its current is the whole "
                "atom's, so an electron-count multiplier has no meaning"
            )
        step = basis.max_step_au * AU_TIME
        if abs(self.max_atomic_step - step) > 2 * math.ulp(step):
            raise MaterialError(
                f"{name} max_atomic_step must be basis.max_step_au in seconds "
                f"({step!r})"
            )

    def _validate_external(self) -> None:
        """Apply the rules of SEP 64 section 5.1 to a user's own atom."""
        if self.kerr_model != "tdse_native":
            raise MaterialError(
                f"an external atom refuses kerr_model={self.kerr_model!r}: it returns "
                "no third order; use tdse_native"
            )
        if self.remainder_scale != 1.0:
            raise MaterialError(
                "an external atom requires remainder_scale == 1.0: its current is the "
                "whole atom's; scale the law instead"
            )

    def _resolve_window(self) -> None:
        """Resolve the automatic window per model and validate an explicit one."""
        window = self.atomic_window
        if isinstance(window, str):
            if window != "auto":
                raise MaterialError("atomic_window must be a record, 'auto' or None")
            resolved = TDSEAtomicWindow() if self.whole_atom else None
            object.__setattr__(self, "atomic_window", resolved)
        elif window is not None and not isinstance(window, TDSEAtomicWindow):
            raise MaterialError("atomic_window must be a record, 'auto' or None")
        self._resolve_continuation()

    def _resolve_continuation(self) -> None:
        """Resolve the window's continuation from the model and admit it (SEP 60)."""
        window = self.atomic_window
        if not isinstance(window, TDSEAtomicWindow):
            return
        refusal = self._continuation_refusal()
        if window.continuation is None:
            # A basis that cannot form the term keeps the held source by default;
            # only an explicit request for the term is refused.
            resolved = "none" if refusal else _CONTINUATION_DEFAULT[self.model]
            window = replace(window, continuation=resolved)
            object.__setattr__(self, "atomic_window", window)
        elif window.continuation == "escaped_electrons" and refusal:
            raise MaterialError(refusal)

    def _continuation_refusal(self) -> str | None:
        """Say why this basis cannot continue the escaped electrons, if it cannot.

        - Returns: the refusal's text, or None when the basis admits the term.
        """
        if isinstance(self.basis, ExternalAtom):
            if self.basis.escaped_norm:
                return None
            return (
                "continuation='escaped_electrons' continues the electrons an external "
                "atom reports as freed: declare escaped_norm=True and return the norm, "
                "or use continuation='none'"
            )
        if not isinstance(self.basis, HaccBasis | TDCISBasis):
            return None
        if self.basis.gauge_radius is None:
            return (
                "continuation='escaped_electrons' needs a mixed gauge: in the "
                "velocity gauge (gauge_radius=None) the provider has no "
                "escaped-electron closure, whose escaped norm the term continues"
            )
        if self.basis.radial_edges.index(self.basis.gauge_radius) < 3:
            # The provider's rule for the closure sphere, stated on the record.
            return (
                "continuation='escaped_electrons' needs the escaped-electron "
                "closure, whose sphere is the largest element edge below "
                "gauge_radius with two elements inside it: gauge_radius must be "
                "the fourth radial edge or beyond"
            )
        return None

    @property
    def escape_radius(self) -> float | None:  # numpydoc ignore=RT01
        """The radius in m beyond which the provider counts norm as escaped (SEP 60).

        The sphere outside which the provider's total current treats the electrons as
        free. For a coupled-channel model with the escaped-electron closure it is the
        closure sphere, the largest element edge strictly below ``gauge_radius``
        with two elements inside it; without the closure, and for the
        single-active-electron model, it is the box: ``scaling_radius``, or the last
        radial edge of a basis without exterior scaling. For an external atom it is
        the declared radius, None for an ionised fraction.
        """
        basis = self.basis
        if isinstance(basis, ExternalAtom):
            return basis.escape_radius
        if isinstance(basis, HaccBasis | TDCISBasis) and basis.gauge_radius is not None:
            index = basis.radial_edges.index(basis.gauge_radius)
            if index >= 3:
                return basis.radial_edges[index - 1]
        if basis.scaling_radius is not None:
            return basis.scaling_radius
        return basis.radial_edges[-1]

    def _require_native_window(self) -> None:
        """Require the native closure of an SAE window, whose gate is the source gate.

        A whole-atom model's Kerr policies are admitted above; each has a gated
        remainder.
        """
        if (
            self.atomic_window is not None
            and self.kerr_model != "tdse_native"
            and not self.whole_atom
        ):
            raise MaterialError(
                "an atomic window requires kerr_model='tdse_native': the window's "
                "gate is the gate of the native source"
            )

    def _require_cubic_window_and_sphere(self) -> None:
        """Require the window and the closure sphere of an argon cubic replacement."""
        basis = self.basis
        if not isinstance(basis, TDCISBasis) or self.kerr_model != "optmat_cubic":
            return
        if self.atomic_window is None:
            raise MaterialError(
                "TDCIS with kerr_model='optmat_cubic' requires an atomic window: "
                "without one the remainder is ungated and has no edge term, and a "
                "current that still rings at the end of the lattice is cut by the "
                "collar alone; leave atomic_window='auto' or give a TDSEAtomicWindow"
            )
        # The provider's rule for the closure sphere, stated on the record: the
        # largest element edge strictly below the gauge radius, with two elements
        # inside it. The velocity gauge is refused before this.
        assert basis.gauge_radius is not None
        if basis.radial_edges.index(basis.gauge_radius) < 3:
            raise MaterialError(
                "TDCIS with kerr_model='optmat_cubic' needs the escaped-electron "
                "closure, whose sphere is the largest element edge below "
                "gauge_radius with two elements inside it: gauge_radius must be "
                "the fourth radial edge or beyond"
            )

    @property
    def whole_atom(self) -> bool:  # numpydoc ignore=RT01
        """Whether the model's current is the whole atom's.

        True for ``model="hacc"``, ``model="tdcis"`` and ``model="external"``, False for
        ``model="sae"``.
        """
        return self.model != "sae"

    @property
    def traits(self) -> ResponseTraits:  # numpydoc ignore=RT01
        """Scalar real-field memory response traits.

        Field-grid, scalar, density-dependent temporal response.
        """
        return ResponseTraits("memory", ("field",), "scalar", ("density",))
