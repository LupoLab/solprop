# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Check a haCC model's weak-field linear response against optmat's helium (SEP 20).

The same check serves argon TDCIS, against optmat's argon. TDCIS overestimates the
static polarisability by about 17% by construction, so with the default bounds its
check warns and records; with the cubic replacement the model's own linear part is
subtracted from the source, and the check is a diagnostic.

Every haCC configuration is checked before propagation (SEP 20 sections 4.8, 4.9 and
5.4): :func:`protocol_field` is the fixed synthetic weak pulse, :func:`reduce_linear`
forms ``kappa_1 = alpha_optmat / alpha_haCC`` from the first-order current as a
:class:`LinearReduction`, and :func:`evaluate_consistency` takes it from the cache
(:func:`cache_directory`, per configuration and provider revision) or one diagnostic
call (a :class:`DiagnosticSource`) and decides a :class:`ConsistencyResult`, which
:func:`apply_outcome` turns into a warning or a refusal and :func:`describe` words.
:func:`gate_run` runs the gate before a run (on a :class:`GateBinding`) and
:func:`check_consistency` on its own. :func:`cubic_evidence` extracts the cubic ratio
kappa_3 as :class:`CubicEvidence` only, never part of the gate. Fourier convention:
inside this module a hat is NumPy's forward DFT, under which ``d/dt`` becomes
``+i omega`` (the internal convention of ``docs/dev/conventions.md`` section 2);
optmat's susceptibility is in the optics convention, so its complex value is conjugated
before comparison, and the real and imaginary parts are compared together, never the
real part alone. The thresholds are in the manual, ``docs/guide/media/tdse.md`` ("The
weak-field consistency check").

For argon's Kerr complement the gate also measures the declared ratio (SEP 56, check
17): :func:`evaluate_ratio` takes the model's Kerr coefficient from the cache or from
one call of a :class:`KerrSource`, divides it by optmat's in the same units
(:data:`AU_HYPERPOLARISABILITY`) and decides a :class:`RatioCheck`, which
:func:`describe_ratio` words. The run's outcome is the worse of the two decisions.
"""

import functools
import json
import logging
import math
import os
import time
import uuid
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Literal, Protocol, cast, runtime_checkable

import numpy as np
from jaxtyping import Complex, Float

import solprop
import solprop.driver.tdse as tdse_runtime
from solprop._durable import write_atomic
from solprop._identity import canonical_digest
from solprop.constants import AU_ENERGY, BOHR_RADIUS, E_CHARGE, EPS0, C
from solprop.driver._external_atom import check_law
from solprop.driver.atomic_provider import Law
from solprop.exceptions import (
    BackendError,
    TDSEConsistencyError,
    TDSEConsistencyWarning,
)
from solprop.nonlinear.tdse import (
    ExternalAtom,
    HaccBasis,
    TDCISBasis,
    TDSEConsistency,
    TDSEExecution,
    TDSEGasResponse,
)
from solprop.output.tdse_archive import TDSEArchive, TDSEArchiveWriter
from solprop.physdata import gamma3, species
from solprop.translate.tdse import AtomicCallLedger

__all__ = [
    "AU_HYPERPOLARISABILITY",
    "KERR_WAVELENGTH_RANGE",
    "PROTOCOL_VERSION",
    "RATIO_PROTOCOL_VERSION",
    "ConsistencyResult",
    "CubicEvidence",
    "DiagnosticSource",
    "ExternalSource",
    "GateBinding",
    "KerrSource",
    "LinearReduction",
    "RatioCheck",
    "apply_outcome",
    "cache_directory",
    "check_consistency",
    "cubic_evidence",
    "describe",
    "describe_ratio",
    "evaluate_consistency",
    "evaluate_external",
    "evaluate_ratio",
    "gate_run",
    "protocol_field",
    "reduce_linear",
]

logger = logging.getLogger(__name__)

PROTOCOL_VERSION = 1
"""Version of the frozen kappa_1 protocol below; any change invalidates every cache."""

# The frozen protocol, version 1 (SEP 20 section 4.9, Q16). A 4 fs intensity-FWHM
# Gaussian at the run's reference wavelength, cosine carrier phase at the centre of a
# 40 fs window, 1e11 W/cm^2 peak, sampled every 25 as. At 5 FWHM from the centre the
# field is exp(-2 ln2 25) ~ 9e-16 of its peak, so window truncation is far below the
# endpoint-leakage limit. The 25 as spacing keeps the provider's cubic interpolation
# error, (omega h)^4 / 24 * 9/16, below 4e-6 at the band's upper edge (4.6e15 rad/s).
_FWHM = 4e-15
_WINDOW = 40e-15
_SPACING = 25e-18
_INTENSITY = 1e15
# The comparison band: |E_hat| above 1e-3 of its maximum, positive frequency, inside
# optmat's declared support. Below 1e-3 the division amplifies the response's
# rounding and the extraction no longer measures the model.
_BAND_FLOOR = 1e-3
# An external atom's two currents (SEP 64 section 4.4). A first order is linear by
# definition; the helium cubic at the protocol's intensity would show at about 1e-5.
_HOMOGENEITY_LIMIT = 1e-8
# A row alone against the same row beside another: rounding of a NumPy law, no physics.
_ROW_LIMIT = 1e-10
# optmat's species of each target gas.
_GASES = {"helium": "He", "argon": "Ar"}
# Endpoint leakage: the field and j_1 over the first and last 2% of the window must
# stay below 1e-6 of their peaks, or the finite record is not a transient.
_EDGE_FRACTION = 0.02
_LEAKAGE_LIMIT = 1e-6
# A spectral bin of j_1 must exceed 64 eps times the L1 norm of j_1: the transform's
# rounding bound (log2 of the size times eps times the L1 norm) with margin.
_ROUNDING_FACTOR = 64.0
# Cubic evidence (not gated); these limits are policy, chosen as follows. The
# fundamental band is |E_hat| above
# 1e-1 of its maximum, where the third-harmonic spectrum of the 4 fs pulse is below
# 1e-6 of its own peak. At 1e11 W/cm^2 successive odd orders of the remainder differ
# by about 1e-4, so the c3 + c5 model misses the lambda = 4 row only by its seventh
# order, 11520 c7 / r4 ~ 1e-6; a 1e-4 limit is therefore exceeded only by a resolved
# departure from perturbative scaling (or a first-order leak above about 4e-5 of c3).
_FUNDAMENTAL_FLOOR = 1e-1
_LADDER_LIMIT = 1e-4

Outcome = Literal["passed", "warned", "refused", "invalid", "skipped"]


def protocol_field(
    reference_wavelength: float,
) -> tuple[float, Float[np.ndarray, " n_samples"]]:
    """Return the protocol's spacing and synthetic weak field (version 1).

    Parameters
    ----------
    reference_wavelength : float
        Carrier wavelength in m, positive and finite.

    Returns
    -------
    spacing : float
        Sample spacing in s; sample ``m`` lies at ``m * spacing``.
    field : numpy.ndarray
        Real field in V/m, shape ``(1601,)``, over a 40 fs window.

    Raises
    ------
    BackendError
        If the wavelength is not positive and finite.
    """
    if not (math.isfinite(reference_wavelength) and reference_wavelength > 0):
        raise BackendError("the consistency check needs a positive finite wavelength")
    samples = round(_WINDOW / _SPACING) + 1
    times = np.arange(samples, dtype=np.float64) * _SPACING
    centre = 0.5 * (samples - 1) * _SPACING
    amplitude = math.sqrt(2 * _INTENSITY / (EPS0 * C))
    omega0 = 2 * math.pi * C / reference_wavelength
    shifted = times - centre
    envelope = np.exp(-2 * math.log(2) * (shifted / _FWHM) ** 2)
    return _SPACING, amplitude * envelope * np.cos(omega0 * shifted)


@dataclass(frozen=True)
class LinearReduction:
    """Hold one kappa_1 extraction and its validity (SEP 20 section 4.8).

    Attributes
    ----------
    valid : bool
        Whether every validity condition held.
    reason : str or None
        Why the extraction is invalid, or None.
    wavelength : tuple of float
        Band wavelengths in m, ascending frequency.
    kappa_real, kappa_imag : tuple of float
        ``kappa_1 = alpha_optmat / alpha_haCC`` on the band.
    deviation : float or None
        Largest ``|kappa_1 - 1|`` on the band.
    worst_wavelength : float or None
        Wavelength in m of that largest deviation.
    worst_kappa : tuple of float or None
        ``(Re, Im)`` of kappa_1 there.
    """

    valid: bool
    reason: str | None
    wavelength: tuple[float, ...] = ()
    kappa_real: tuple[float, ...] = ()
    kappa_imag: tuple[float, ...] = ()
    deviation: float | None = None
    worst_wavelength: float | None = None
    worst_kappa: tuple[float, float] | None = None


def _invalid(reason: str) -> LinearReduction:
    """Return an invalid reduction with its reason."""
    return LinearReduction(False, reason)


def _edge_ratio(values: Float[np.ndarray, " n_samples"]) -> float:
    """Return the largest endpoint magnitude relative to the peak.

    - ``values``: a finite record with a nonzero peak.
    """
    edge = max(1, round(_EDGE_FRACTION * values.size))
    ends = np.concatenate([values[:edge], values[-edge:]])
    return float(np.max(np.abs(ends)) / np.max(np.abs(values)))


def _record_reason(
    drive: Float[np.ndarray, " n_samples"],
    first_order: Float[np.ndarray, " n_current"],
) -> str | None:
    """Return why the time records cannot be reduced, or None.

    - ``drive``: field in V/m.
    - ``first_order``: First-order current in C m/s.
    - Returns: the failed condition: shape or finiteness, a zero record, endpoint
      leakage.
    """
    if (
        drive.shape != first_order.shape
        or drive.ndim != 1
        or drive.size < 4
        or not np.all(np.isfinite(drive))
        or not np.all(np.isfinite(first_order))
    ):
        return "the field and current must be finite records of one shape"
    if not np.any(first_order) or not np.any(drive):
        return "the first-order current or the field is identically zero"
    for name, values in (("field", drive), ("first-order current", first_order)):
        ratio = _edge_ratio(values)
        if ratio > _LEAKAGE_LIMIT:
            return (
                f"endpoint leakage of the {name}: {ratio:.3g} of its peak exceeds "
                f"{_LEAKAGE_LIMIT:g}"
            )
    return None


def reduce_linear(
    spacing: float,
    drive: Float[np.ndarray, " n_samples"],
    first_order: Float[np.ndarray, " n_current"],
    reference: Callable[[Float[np.ndarray, " n_band"]], Complex[np.ndarray, " n_band"]],
    support: tuple[float, float],
) -> LinearReduction:
    """Form kappa_1 from a first-order current and a reference susceptibility.

    Parameters
    ----------
    spacing : float
        Sample spacing in s.
    drive : numpy.ndarray
        Real field in V/m.
    first_order : numpy.ndarray
        The model's first-order current per atom, C m/s, same shape.
    reference : callable
        Per-atom susceptibility in m^3 at angular frequencies in rad/s, in the
        optics convention (conjugated here).
    support : tuple of float
        Lowest and highest angular frequency in rad/s where the reference is valid.

    Returns
    -------
    LinearReduction
        The kappa_1 values over the band, or an invalid record naming the failed
        condition:
        non-finite or mismatched input, a zero current, endpoint leakage, an empty
        band, a band bin below the rounding floor, or a non-finite ratio. DC is
        always excluded from the division by ``i omega``.
    """
    reason = _record_reason(drive, first_order)
    if reason is not None:
        return _invalid(reason)
    field_hat = np.fft.rfft(drive)
    current_hat = np.fft.rfft(first_order)
    omega = 2 * math.pi * np.fft.rfftfreq(drive.size, spacing)
    band = (
        (omega > 0)
        & (np.abs(field_hat) > _BAND_FLOOR * np.max(np.abs(field_hat)))
        & (omega >= support[0])
        & (omega <= support[1])
    )
    if not np.any(band):
        return _invalid("the supported comparison band is empty")
    floor = _ROUNDING_FACTOR * np.finfo(float).eps * float(np.sum(np.abs(first_order)))
    if np.any(np.abs(current_hat[band]) <= floor):
        return _invalid("the first-order current is below its rounding floor in band")
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        model = current_hat[band] / (1j * omega[band] * EPS0 * field_hat[band])
        kappa = np.conj(reference(omega[band])) / model
    if not np.all(np.isfinite(kappa)):
        return _invalid("kappa_1 is non-finite on the band")
    deviation = np.abs(kappa - 1)
    worst = int(np.argmax(deviation))
    wavelength = 2 * math.pi * C / omega[band]
    return LinearReduction(
        True,
        None,
        tuple(float(value) for value in wavelength),
        tuple(float(value) for value in kappa.real),
        tuple(float(value) for value in kappa.imag),
        float(deviation[worst]),
        float(wavelength[worst]),
        (float(kappa[worst].real), float(kappa[worst].imag)),
    )


def _reference(
    material: str,
) -> tuple[
    Callable[[Float[np.ndarray, " n_band"]], Complex[np.ndarray, " n_band"]],
    tuple[float, float],
    dict[str, object],
]:
    """Return an optmat gas's per-atom susceptibility, its support and identity.

    - ``material``: the optmat species of the model's target, ``He`` or ``Ar``.
    - Returns: the susceptibility function of angular frequency, the supported angular
      frequency interval in rad/s, and the material identity record.
    """
    gas = species(material)
    susceptibility = gas.susceptibility
    shortest, longest = susceptibility.wavelength_range
    support = (
        0.0 if math.isinf(longest) else 2 * math.pi * C / longest,
        2 * math.pi * C / shortest,
    )
    identity = {
        "material": material,
        "records": [
            {"name": record.name, "digest": record.digest}
            for record in gas.material_records
            if record.kind == "gas_refractive"
        ],
        "optmat_version": gas.material_records[0].optmat_version,
    }

    def reference(
        omega: Float[np.ndarray, " n_band"],
    ) -> Complex[np.ndarray, " n_band"]:
        """Evaluate optmat's per-atom susceptibility in m^3.

        - ``omega``: angular frequencies in rad/s.
        - Returns: complex susceptibility in the optics convention.
        """
        return np.asarray(susceptibility.susceptibility(omega), dtype=np.complex128)

    return reference, support, identity


def cache_directory() -> Path:
    """Return the consistency cache directory (SEP 20 section 6.5).

    Returns
    -------
    pathlib.Path
        ``$SOLPROP_CACHE_DIR/tdse-consistency`` when that is set, else
        ``$XDG_CACHE_HOME/solprop/tdse-consistency``, else
        ``~/.cache/solprop/tdse-consistency``. Deleting it is always safe.
    """
    explicit = os.environ.get("SOLPROP_CACHE_DIR")
    if explicit:
        return Path(explicit) / "tdse-consistency"
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg) if xdg else Path.home() / ".cache"
    return base / "solprop" / "tdse-consistency"


def _key(inputs: Mapping[str, object]) -> str:
    """Digest the cache key's canonical inputs."""
    return canonical_digest(inputs, finite=True)


def _reduction_from(record: object) -> LinearReduction | None:
    """Rebuild a cached reduction, or None if malformed, non-finite or invalid.

    - Returns: a valid reduction with matching finite arrays, else None.
    """
    # Explicit checks, not assertions: a cached entry is untrusted input, and
    # ``python -O`` would strip an assertion and admit a malformed entry.
    if not isinstance(record, dict):
        return None
    try:
        reduction = LinearReduction(
            valid=record["valid"],
            reason=record["reason"],
            wavelength=tuple(record["wavelength"]),
            kappa_real=tuple(record["kappa_real"]),
            kappa_imag=tuple(record["kappa_imag"]),
            deviation=record["deviation"],
            worst_wavelength=record["worst_wavelength"],
            worst_kappa=tuple(record["worst_kappa"]),
        )
    except KeyError, TypeError, ValueError:
        return None
    return reduction if _cached_reduction_valid(reduction) else None


def _finite_floats(values: tuple[object, ...]) -> bool:
    """Return whether every value is a finite float.

    - Returns: True when each is a ``float`` and finite.
    """
    return all(isinstance(value, float) and math.isfinite(value) for value in values)


def _cached_reduction_valid(reduction: LinearReduction) -> bool:
    """Check that a cached reduction is a complete, finite, self-consistent valid one.

    - Returns: True only when it is marked valid without a reason, its three arrays are
      nonempty, equally long and finite, and its summary (deviation, worst wavelength
      and worst kappa) is finite and agrees with the arrays.
    """
    size = len(reduction.wavelength)
    worst_kappa = reduction.worst_kappa
    if (
        reduction.valid is not True
        or reduction.reason is not None
        or size == 0
        or len(reduction.kappa_real) != size
        or len(reduction.kappa_imag) != size
        or worst_kappa is None
        or len(worst_kappa) != 2
        or not _finite_floats(
            (
                *reduction.wavelength,
                *reduction.kappa_real,
                *reduction.kappa_imag,
                reduction.deviation,
                reduction.worst_wavelength,
                *worst_kappa,
            )
        )
    ):
        return False
    kappa = np.array(reduction.kappa_real) + 1j * np.array(reduction.kappa_imag)
    deviation = np.abs(kappa - 1)
    worst = int(np.argmax(deviation))
    return (
        reduction.deviation == float(deviation[worst])
        and reduction.worst_wavelength == reduction.wavelength[worst]
        and worst_kappa == (reduction.kappa_real[worst], reduction.kappa_imag[worst])
    )


def _read_cache(
    path: Path, inputs: Mapping[str, object]
) -> tuple[LinearReduction, dict[str, object]] | None:
    """Return a cache entry whose inputs, values and validity check out.

    - ``inputs``: the key's inputs, which the entry must repeat exactly.
    - Returns: the validated reduction and its computation record, or None when absent
      or unusable (logged, never a pass).
    """
    if not path.exists():
        return None
    try:
        entry = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        logger.warning(
            "ignoring unreadable consistency cache entry %s: %s", path, error
        )
        return None
    if not isinstance(entry, dict) or entry.get("inputs") != dict(inputs):
        logger.warning("ignoring consistency cache entry %s: inputs disagree", path)
        return None
    reduction = _reduction_from(entry.get("reduction"))
    computed = entry.get("computed")
    if reduction is None or not isinstance(computed, dict):
        logger.warning("ignoring consistency cache entry %s: invalid values", path)
        return None
    return reduction, cast("dict[str, object]", computed)


def _write_cache(path: Path, entry: Mapping[str, object]) -> None:
    """Write a cache entry atomically: a temporary file, then a rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    write_atomic(path, json.dumps(entry, sort_keys=True, allow_nan=False))


AU_HYPERPOLARISABILITY: float = (E_CHARGE * BOHR_RADIUS) ** 4 / AU_ENERGY**3
"""One atomic unit of the second hyperpolarisability, in C^4 m^4 / J^3.

In the convention ``d = alpha E + gamma E^3 / 6`` of the provider's Kerr coefficient,
optmat's per-atom coefficient ``gamma_3`` (``P = eps0 gamma_3 E^3`` per atom, in
m^5/V^2) is ``gamma / (6 eps0)`` with ``gamma`` in SI units.
"""

RATIO_PROTOCOL_VERSION = 1
"""Version of the measured-ratio check; part of its cache key."""

KERR_WAVELENGTH_RANGE: tuple[float, float] = (400e-9, 1600e-9)
"""Reference wavelengths in m at which the provider measures a Kerr coefficient.

The range of the provider's protocol (Pyroraptor's ``hacc.kerr_coefficient``),
repeated here so that a run outside it is refused before any provider call.
"""


@runtime_checkable
class KerrSource(Protocol):
    """Measure an open coupled-channel model's Kerr coefficient."""

    def kerr_coefficient(self, wavelength: float) -> Mapping[str, object]:
        """Return the provider's Kerr coefficient record at one wavelength.

        Parameters
        ----------
        wavelength : float
            Carrier of the provider's protocol pulse in m.

        Returns
        -------
        mapping
            ``gamma_au``, ``alpha_au``, ``residual`` and ``protocol``.
        """
        ...


@dataclass(frozen=True)
class RatioCheck:
    """Record the measured ratio of the Kerr complement (SEP 56, check 17).

    Attributes
    ----------
    outcome : {'passed', 'warned', 'refused'}
        ``passed`` when the declared ratio lies within the tolerance of the measured
        one; otherwise ``refused``, or ``warned`` with ``ratio_rule=False``.
    declared : float
        The response's ``cubic_ratio``.
    measured : float
        ``gamma_au / reference_gamma_au``.
    gamma_au : float
        The model's Kerr coefficient at ``wavelength`` in atomic units, as the
        provider's protocol measures it.
    reference_gamma_au : float
        optmat's coefficient of the same gas at ``wavelength``, in the same units
        and convention.
    residual : float
        The provider's misfit of an instantaneous cubic over its protocol's band,
        relative to the third-order current.
    tolerance : float
        ``residual * |measured|``: the largest admitted ``|declared - measured|``.
    wavelength : float
        Reference wavelength of the measurement in m.
    enforced : bool
        The policy's ``ratio_rule``.
    from_cache : bool
        Whether the provider's record was read from the cache.
    cache_key : str
        The cache entry's key.
    measurement : Mapping
        The provider's whole record: ``gamma_au``, ``alpha_au``, ``residual`` and
        ``protocol``, with ``wall_seconds`` of the call that produced it.
    """

    outcome: Literal["passed", "warned", "refused"]
    declared: float
    measured: float
    gamma_au: float
    reference_gamma_au: float
    residual: float
    tolerance: float
    wavelength: float
    enforced: bool
    from_cache: bool
    cache_key: str
    measurement: Mapping[str, object]


@dataclass(frozen=True)
class ConsistencyResult:
    """Record one haCC consistency decision and its provenance (SEP 20, 5.4).

    Attributes
    ----------
    outcome : {'passed', 'warned', 'refused', 'invalid', 'skipped'}
        The decision.
    model : str
        The model's label, for example ``haCC(1)`` or ``haCC(5) (custom)``.
    preset : str or None
        The provider preset identity, or None for a custom basis.
    reduction : LinearReduction or None
        The kappa_1 extraction; None when skipped.
    protocol_version : int
        Version of the frozen protocol.
    cache_key : str or None
        The cache entry's key; None when skipped.
    from_cache : bool
        Whether the reduction was read from the cache.
    computed : Mapping or None
        Execution space, build and threads of the computation that produced the
        values, with its wall and CPU time.
    warn, refuse : float
        The bounds applied.
    enforce : bool
        Whether the check ran.
    ledger : AtomicCallLedger or None
        Calls charged by this check (zero on a cache hit); None when the check ran
        inside a run, whose ledger holds them.
    cubic_evidence : Mapping or None
        For a preset, the reference to its L3 kappa_3 evidence; never gated.
    currents : Mapping or None
        For an external atom, what the check measured of its two currents beside
        kappa_1 (SEP 64 section 4.4), with the bounds: ``homogeneity`` of the first
        order and ``row_independence``, which refuse above theirs (``refused`` names
        them), and ``remainder_ratio``, recorded only, with its ``remainder`` state.
    ratio : RatioCheck or None
        The measured ratio of the Kerr complement (SEP 56, check 17); None for
        another Kerr policy, for a skipped check and when the linear check has
        already refused the run. ``outcome`` is the worse of the two decisions.
    """

    outcome: Outcome
    model: str
    preset: str | None
    reduction: LinearReduction | None
    protocol_version: int
    cache_key: str | None
    from_cache: bool
    computed: Mapping[str, object] | None
    warn: float
    refuse: float
    enforce: bool
    ledger: AtomicCallLedger | None = None
    cubic_evidence: Mapping[str, object] | None = field(default=None)
    currents: Mapping[str, object] | None = field(default=None)
    ratio: RatioCheck | None = None

    def to_record(self) -> dict[str, object]:
        """Return the JSON-compatible record stored under ``tdse.consistency``.

        Returns
        -------
        dict
            Plain values.
        """
        record = asdict(self)
        record["computed"] = None if self.computed is None else dict(self.computed)
        record["cubic_evidence"] = (
            None if self.cubic_evidence is None else dict(self.cubic_evidence)
        )
        if self.currents is None:
            # Another model's record has no such part.
            del record["currents"]
        # Plain JSON containers (lists, not tuples): the form a file reads back.
        return json.loads(json.dumps(record, allow_nan=False))


@runtime_checkable
class DiagnosticSource(Protocol):
    """Run one charged diagnostic row on an open haCC model."""

    def diagnostic_currents(
        self, field: Float[np.ndarray, "1 n_samples"], spacing: float
    ) -> tuple[Float[np.ndarray, " n_samples"], Float[np.ndarray, " n_samples"]]:
        """Return ``j_tot`` and ``j_1`` for one row.

        Parameters
        ----------
        field : numpy.ndarray
            Field in V/m, shape ``(1, n_samples)``.
        spacing : float
            Spacing in s.

        Returns
        -------
        tuple of numpy.ndarray
            Currents in C m/s.
        """
        ...


@runtime_checkable
class GateBinding(DiagnosticSource, Protocol):
    """A run's binding as the gate needs it: a diagnostic row and its record."""

    def metadata(self) -> Mapping[str, object]:
        """Return the binding's provenance, including its native build.

        Returns
        -------
        Mapping[str, object]
            JSON-compatible record.
        """
        ...

    def record_consistency(self, record: Mapping[str, object]) -> None:
        """Attach the consistency record to the binding's provenance.

        Parameters
        ----------
        record : Mapping[str, object]
            JSON-compatible consistency record.
        """
        ...

    @property
    def plans_built(self) -> bool:  # numpydoc ignore=RT01
        """Whether the propagation plans exist.

        False while a deferred binding awaits :meth:`build_plans`.
        """
        ...

    def build_plans(self) -> None:
        """Build the deferred propagation plans after the check."""
        ...


@runtime_checkable
class ExternalSource(Protocol):
    """Run the charged diagnostic calls of a prepared external atom."""

    @property
    def digests(self) -> Mapping[str, object]:  # numpydoc ignore=RT01
        """The digests observed of the atom's code and data."""
        ...

    def diagnostic_rows(
        self, fields: Sequence[Float[np.ndarray, "_ n_samples"]], spacing: float
    ) -> list[
        tuple[Float[np.ndarray, "_ n_samples"], Float[np.ndarray, "_ n_samples"]]
    ]:
        """Return ``j_tot`` and ``j_1`` of several calls, reserved together.

        Parameters
        ----------
        fields : sequence of numpy.ndarray
            Field of each call in V/m, shape ``(rows, n_samples)``.
        spacing : float
            Spacing in s.

        Returns
        -------
        list of tuple of numpy.ndarray
            Currents of each call in C m/s.
        """
        ...


def _decide(deviation: float, policy: TDSEConsistency) -> Outcome:
    """Apply the bounds to a valid ``|kappa_1 - 1|`` (rules 2 to 4 of 5.4)."""
    if deviation <= policy.warn:
        return "passed"
    if deviation <= policy.refuse:
        return "warned"
    return "refused"


def _read_kerr_cache(
    path: Path, inputs: Mapping[str, object]
) -> dict[str, object] | None:
    """Return a cached Kerr coefficient record whose inputs and values check out.

    - ``inputs``: the key's inputs, which the entry must repeat exactly.
    - Returns: the provider's record, or None when absent or unusable (logged).
    """
    if not path.exists():
        return None
    try:
        entry = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        logger.warning("ignoring unreadable Kerr cache entry %s: %s", path, error)
        return None
    if not isinstance(entry, dict) or entry.get("inputs") != dict(inputs):
        logger.warning("ignoring Kerr cache entry %s: inputs disagree", path)
        return None
    record = entry.get("measurement")
    if not isinstance(record, dict) or not _kerr_values_valid(record):
        logger.warning("ignoring Kerr cache entry %s: invalid values", path)
        return None
    return cast("dict[str, object]", record)


def _kerr_values_valid(record: Mapping[str, object]) -> bool:
    """Whether a Kerr coefficient record holds usable numbers and a protocol."""
    values = (record.get("gamma_au"), record.get("alpha_au"), record.get("residual"))
    if not _finite_floats(values) or not isinstance(record.get("protocol"), dict):
        return False
    return cast("float", values[2]) >= 0


def evaluate_ratio(
    source: object | None,
    basis: HaccBasis | TDCISBasis,
    declared: float,
    policy: TDSEConsistency,
    *,
    reference_wavelength: float,
    provider_revision: str,
    refresh: bool = False,
) -> RatioCheck:
    """Measure the Kerr complement's ratio and compare it with the declared one.

    The model's Kerr coefficient at the reference wavelength, by the provider's own
    protocol, over optmat's coefficient of the same gas there (SEP 56, check 17).
    The tolerance is the provider's residual relative to the measured ratio: one
    coefficient describes the model's Kerr term across a pulse's band no better
    than that. The provider's record is cached per basis, provider revision and
    wavelength; a cache hit makes no call.

    Parameters
    ----------
    source : object or None
        Open binding or session with ``kerr_coefficient``; unused on a cache hit.
    basis : HaccBasis or TDCISBasis
        The configuration measured; optmat's helium for haCC and argon for TDCIS.
    declared : float
        The response's ``cubic_ratio``.
    policy : TDSEConsistency
        Its ``ratio_rule`` decides between a refusal and a warning.
    reference_wavelength : float
        The run's reference wavelength in m.
    provider_revision : str
        Provider source revision; part of the cache key.
    refresh : bool, optional
        Measure again and overwrite the cache entry.

    Returns
    -------
    RatioCheck
        The decision with both ratios, the residual and the provider's record.

    Raises
    ------
    BackendError
        If a measurement is needed and the source cannot make one.
    """
    material = "He" if isinstance(basis, HaccBasis) else "Ar"
    reference = (
        6 * EPS0 * gamma3(material, wavelength=reference_wavelength)
    ) / AU_HYPERPOLARISABILITY
    inputs = {
        "basis_identity": basis.identity,
        "provider_revision": provider_revision,
        "reference_wavelength": float(reference_wavelength),
        "measurement": "kerr_coefficient",
        "protocol_version": RATIO_PROTOCOL_VERSION,
    }
    key = _key(inputs)
    path = cache_directory() / f"{key}.json"
    measurement = None if refresh else _read_kerr_cache(path, inputs)
    from_cache = measurement is not None
    if measurement is None:
        if not isinstance(source, KerrSource):
            raise BackendError(
                "the measured ratio of the Kerr complement needs an atomic model "
                "that reports its Kerr coefficient"
            )
        wall = time.perf_counter()
        measurement = dict(source.kerr_coefficient(float(reference_wavelength)))
        measurement["wall_seconds"] = time.perf_counter() - wall
        if not _kerr_values_valid(measurement):
            raise BackendError(
                f"the model's Kerr coefficient record is not usable: {measurement!r}"
            )
        _write_cache(path, {"inputs": inputs, "measurement": measurement})
    gamma = cast("float", measurement["gamma_au"])
    residual = cast("float", measurement["residual"])
    measured = gamma / reference
    tolerance = residual * abs(measured)
    if abs(declared - measured) <= tolerance:
        outcome: Literal["passed", "warned", "refused"] = "passed"
    else:
        outcome = "refused" if policy.ratio_rule else "warned"
    return RatioCheck(
        outcome,
        declared=float(declared),
        measured=measured,
        gamma_au=gamma,
        reference_gamma_au=reference,
        residual=residual,
        tolerance=tolerance,
        wavelength=float(reference_wavelength),
        enforced=policy.ratio_rule,
        from_cache=from_cache,
        cache_key=key,
        measurement=measurement,
    )


def describe_ratio(ratio: RatioCheck) -> str:
    """Return the summary of a measured ratio used in warnings and refusals.

    Parameters
    ----------
    ratio : RatioCheck
        A decided ratio check.

    Returns
    -------
    str
        Both ratios, the two coefficients, the wavelength and the residual.
    """
    return (
        f"the declared cubic_ratio {ratio.declared:.6g} against the measured ratio "
        f"{ratio.measured:.6g} (the model's Kerr coefficient {ratio.gamma_au:.6g} "
        f"over optmat's {ratio.reference_gamma_au:.6g} atomic units at "
        f"{ratio.wavelength * 1e9:.1f} nm); the tolerance is the measurement's "
        f"residual, {ratio.residual:.3g} of the measured ratio ({ratio.tolerance:.3g})"
    )


def evaluate_consistency(
    source: DiagnosticSource | None,
    basis: HaccBasis | TDCISBasis,
    policy: TDSEConsistency,
    *,
    reference_wavelength: float,
    provider_revision: str,
    computed_on: Mapping[str, object],
    refresh: bool = False,
    cubic_ratio: float | None = None,
) -> ConsistencyResult:
    """Decide the linear check and, for the Kerr complement, the measured ratio.

    Parameters
    ----------
    source : object or None
        Open haCC or TDCIS binding or session; None only when the check is skipped.
    basis : HaccBasis or TDCISBasis
        The configuration checked.
    policy : TDSEConsistency
        The decision bounds and switches.
    reference_wavelength : float
        Carrier of the protocol pulses in m.
    provider_revision : str
        Provider source revision; part of the cache keys.
    computed_on : mapping
        Execution space, build fingerprint and threads; recorded, not keyed.
    refresh : bool, optional
        Recompute and overwrite the cache entries.
    cubic_ratio : float or None, optional
        The declared ratio of a response with ``kerr_model="optmat_complement"``;
        None for every other policy, which makes no Kerr measurement.

    Returns
    -------
    ConsistencyResult
        The decision with its provenance. No decision raises or warns here. The
        ratio is measured only when the linear check has passed or warned.

    Raises
    ------
    BackendError
        If a ratio is to be measured at a reference wavelength outside
        :data:`KERR_WAVELENGTH_RANGE`; raised before any provider call.
    """
    shortest, longest = KERR_WAVELENGTH_RANGE
    if (
        cubic_ratio is not None
        and policy.enforce
        and not shortest <= reference_wavelength <= longest
    ):
        raise BackendError(
            "the Kerr complement's cubic_ratio is measured at the reference "
            f"wavelength, which must lie from {shortest * 1e9:g} nm to "
            f"{longest * 1e9:g} nm for the provider's Kerr coefficient; got "
            f"{reference_wavelength * 1e9:.1f} nm. TDSEConsistency(enforce=False) "
            "skips the consistency check, the linear check with it"
        )
    result = _evaluate_linear(
        source,
        basis,
        policy,
        reference_wavelength=reference_wavelength,
        provider_revision=provider_revision,
        computed_on=computed_on,
        refresh=refresh,
    )
    if cubic_ratio is None or result.outcome not in ("passed", "warned"):
        return result
    ratio = evaluate_ratio(
        source,
        basis,
        cubic_ratio,
        policy,
        reference_wavelength=reference_wavelength,
        provider_revision=provider_revision,
        refresh=refresh,
    )
    outcome = result.outcome if ratio.outcome == "passed" else ratio.outcome
    return replace(result, outcome=outcome, ratio=ratio)


def _evaluate_linear(
    source: DiagnosticSource | None,
    basis: HaccBasis | TDCISBasis,
    policy: TDSEConsistency,
    *,
    reference_wavelength: float,
    provider_revision: str,
    computed_on: Mapping[str, object],
    refresh: bool = False,
) -> ConsistencyResult:
    """Obtain kappa_1 from the cache or by one diagnostic call, then decide.

    The arguments are :func:`evaluate_consistency`'s. The reference is optmat's
    helium for haCC and optmat's argon for TDCIS.

    - Returns: the linear decision with its provenance; nothing is raised or warned.
    """
    common = {
        "model": basis.label,
        "preset": basis.preset,
        "protocol_version": PROTOCOL_VERSION,
        "warn": policy.warn,
        "refuse": policy.refuse,
        "enforce": policy.enforce,
        "cubic_evidence": None
        if basis.preset is None or not isinstance(basis, HaccBasis)
        else {
            "preset": basis.preset,
            "kappa_3": "SEP 20 validation level L3 (reported, not gated)",
        },
    }
    if not policy.enforce:
        return ConsistencyResult(
            "skipped",
            reduction=None,
            cache_key=None,
            from_cache=False,
            computed=None,
            **common,  # pyright: ignore[reportArgumentType] - typed above
        )
    reference, support, material = _reference(
        "He" if isinstance(basis, HaccBasis) else "Ar"
    )
    inputs = {
        "basis_identity": basis.identity,
        "provider_revision": provider_revision,
        "material": material,
        "reference_wavelength": float(reference_wavelength),
        "protocol_version": PROTOCOL_VERSION,
    }
    key = _key(inputs)
    path = cache_directory() / f"{key}.json"
    cached = None if refresh else _read_cache(path, inputs)
    if cached is not None:
        reduction, computed = cached
        return ConsistencyResult(
            _decide(_deviation(reduction.deviation), policy),
            reduction=reduction,
            cache_key=key,
            from_cache=True,
            computed=computed,
            **common,  # pyright: ignore[reportArgumentType] - typed above
        )
    if source is None:
        raise BackendError("an enforced consistency check needs an atomic model")
    spacing, drive = protocol_field(reference_wavelength)
    wall, cpu = time.perf_counter(), time.process_time()
    _, first = source.diagnostic_currents(drive[None, :], spacing)
    computed = {
        **computed_on,
        "wall_seconds": time.perf_counter() - wall,
        "cpu_seconds": time.process_time() - cpu,
        "created_unix": time.time(),
        "solprop_version": solprop.__version__,
    }
    reduction = reduce_linear(spacing, drive, first, reference, support)
    if not reduction.valid:
        return ConsistencyResult(
            "invalid",
            reduction=reduction,
            cache_key=key,
            from_cache=False,
            computed=computed,
            **common,  # pyright: ignore[reportArgumentType] - typed above
        )
    _write_cache(
        path,
        {"inputs": inputs, "reduction": asdict(reduction), "computed": computed},
    )
    return ConsistencyResult(
        _decide(_deviation(reduction.deviation), policy),
        reduction=reduction,
        cache_key=key,
        from_cache=False,
        computed=computed,
        **common,  # pyright: ignore[reportArgumentType] - typed above
    )


def _relative(difference: np.ndarray, reference: np.ndarray) -> float:
    """Return ``||difference|| / ||reference||``, 0 for 0/0 and infinite for x/0."""
    change, norm = float(np.linalg.norm(difference)), float(np.linalg.norm(reference))
    if norm == 0:
        return 0.0 if change == 0 else math.inf
    return change / norm


def _currents_record(
    full: tuple[np.ndarray, np.ndarray],
    pair: tuple[np.ndarray, np.ndarray],
    half: tuple[np.ndarray, np.ndarray],
) -> dict[str, object]:
    """Measure what two currents must satisfy whatever the model (C2 to C4).

    - ``full``, ``half``: ``j_tot`` and ``j_1`` of the protocol field and of half of it,
      each alone; ``pair``: of both in one call, the half first.
    - Returns: the figures, their bounds and the names of those refused. An infinite
      figure is recorded as None.
    """
    total, first = full
    homogeneity = _relative(half[1] - 0.5 * first, first)
    independence = max(
        _relative(together[row] - alone[0], alone)
        for row, one in ((0, half), (1, full))
        for together, alone in zip(pair, one, strict=True)
    )
    remainder = float(np.linalg.norm(total - first))
    # The subtraction's rounding: a remainder below it is no remainder.
    floor = (
        _ROUNDING_FACTOR
        * float(np.finfo(float).eps)
        * float(np.linalg.norm(total) + np.linalg.norm(first))
    )
    resolved = remainder > floor
    return {
        "homogeneity": homogeneity if math.isfinite(homogeneity) else None,
        "homogeneity_limit": _HOMOGENEITY_LIMIT,
        "row_independence": independence if math.isfinite(independence) else None,
        "row_independence_limit": _ROW_LIMIT,
        "remainder_ratio": float(np.linalg.norm(half[0] - half[1])) / remainder
        if resolved
        else None,
        "remainder": "recorded" if resolved else "inconclusive",
        "refused": [
            name
            for name, value, limit in (
                ("homogeneity", homogeneity, _HOMOGENEITY_LIMIT),
                ("row_independence", independence, _ROW_LIMIT),
            )
            if not value <= limit
        ],
    }


def evaluate_external(
    source: ExternalSource | None,
    response: TDSEGasResponse,
    *,
    reference_wavelength: float,
    computed_on: Mapping[str, object],
    refresh: bool = False,
) -> ConsistencyResult:
    """Check an external atom's two currents, from the cache or by three calls.

    The calls are the protocol field alone, half of it and the whole of it together,
    and half of it alone (SEP 64 section 4.4). They give kappa_1 against the gas of
    the declared target, as for a haCC model, and whether the first order is linear
    and each row independent of the others in its call. A factory's result is cached
    under everything that affects it, its module's and data's digests included; a
    law's never is, nor a factory's whose module file could not be read.

    Parameters
    ----------
    source : object or None
        Prepared binding or session; None only when the check is skipped.
    response : TDSEGasResponse
        The declared response, carrying the target, the atom and the policy.
    reference_wavelength : float
        Carrier of the protocol pulse in m.
    computed_on : mapping
        Build and threads; recorded, not keyed.
    refresh : bool, optional
        Recompute and overwrite the cache entry.

    Returns
    -------
    ConsistencyResult
        The decision with its provenance. Nothing is raised or warned here.
    """
    atom, policy = cast("ExternalAtom", response.basis), response.consistency

    result = functools.partial(
        ConsistencyResult,
        model=atom.label,
        preset=None,
        protocol_version=PROTOCOL_VERSION,
        warn=policy.warn,
        refuse=policy.refuse,
        enforce=policy.enforce,
    )
    if not policy.enforce:
        return result(
            "skipped", reduction=None, cache_key=None, from_cache=False, computed=None
        )
    if source is None:
        raise BackendError("an enforced consistency check needs an atomic model")
    reference, support, material = _reference(_GASES[response.target])
    digests = dict(source.digests)
    cacheable = atom.form == "factory" and digests.get("module_sha256") is not None
    inputs = {
        "basis_identity": atom.identity,
        "target": response.target,
        "material": material,
        "reference_wavelength": float(reference_wavelength),
        "max_atomic_step": response.max_atomic_step,
        "protocol_version": PROTOCOL_VERSION,
        "observed": digests,
    }
    key = _key(inputs) if cacheable else None
    path = None if key is None else cache_directory() / f"{key}.json"
    cached = None if refresh or path is None else _read_cache(path, inputs)
    if cached is not None:
        reduction, computed = cached
        currents = computed.get("currents")
        if isinstance(currents, dict) and currents.get("refused") == []:
            return result(
                _decide(_deviation(reduction.deviation), policy),
                reduction=reduction,
                cache_key=key,
                from_cache=True,
                computed={
                    name: value
                    for name, value in computed.items()
                    if name != "currents"
                },
                currents=cast("dict[str, object]", currents),
            )
    spacing, drive = protocol_field(reference_wavelength)
    wall, cpu = time.perf_counter(), time.process_time()
    full, pair, half = source.diagnostic_rows(
        (drive[None, :], np.stack([0.5 * drive, drive]), 0.5 * drive[None, :]), spacing
    )
    computed = {
        **computed_on,
        "wall_seconds": time.perf_counter() - wall,
        "cpu_seconds": time.process_time() - cpu,
        "created_unix": time.time(),
        "solprop_version": solprop.__version__,
    }
    reduction = reduce_linear(spacing, drive, full[1][0], reference, support)
    currents = _currents_record(full, pair, half)
    if not reduction.valid:
        outcome: Outcome = "invalid"
    elif currents["refused"]:
        outcome = "refused"
    else:
        outcome = _decide(_deviation(reduction.deviation), policy)
        if path is not None:
            _write_cache(
                path,
                {
                    "inputs": inputs,
                    "reduction": asdict(reduction),
                    "computed": {**computed, "currents": currents},
                },
            )
    return result(
        outcome,
        reduction=reduction,
        cache_key=key,
        from_cache=False,
        computed=computed,
        currents=currents,
    )


def _deviation(value: float | None) -> float:
    """Return a value known to be a float."""
    if value is None:
        raise BackendError("a valid kappa_1 reduction has no deviation")
    return value


def describe(result: ConsistencyResult) -> str:
    """Return the human-readable summary used in warnings and refusals.

    Parameters
    ----------
    result : ConsistencyResult
        A decided, warned, refused or invalid result.

    Returns
    -------
    str
        Model, worst wavelength and kappa_1, and the bounds.
    """
    reduction = result.reduction
    if (
        reduction is None
        or not reduction.valid
        or reduction.worst_kappa is None
        or reduction.worst_wavelength is None
    ):
        reason = "skipped" if reduction is None else reduction.reason
        return f"{result.model}: the kappa_1 extraction is invalid ({reason})"
    real, imag = reduction.worst_kappa
    refused = _currents_refusal(result)
    return (
        f"{result.model}: |kappa_1 - 1| = {reduction.deviation:.4g} at "
        f"{reduction.worst_wavelength * 1e9:.1f} nm (kappa_1 = {real:.6g}"
        f"{imag:+.3g}j) against warn={result.warn:g}, refuse={result.refuse:g}"
        f"{refused}"
    )


def _currents_refusal(result: ConsistencyResult) -> str:
    """Return what an external atom's currents were refused for, as message text."""
    currents = result.currents
    if currents is None:
        return ""
    texts = {
        "homogeneity": "its first order is not linear in the field: "
        "||j_1(E/2) - j_1(E)/2|| / ||j_1(E)||",
        "row_independence": "a row's result depends on the other rows of its call: the "
        "largest relative change",
    }
    return "".join(
        f"; {texts[name]} = "
        + ("infinite" if currents[name] is None else f"{currents[name]:.3g}")
        + f", above {currents[f'{name}_limit']:g}"
        for name in cast("list[str]", currents["refused"])
    )


def apply_outcome(result: ConsistencyResult) -> None:
    """Warn for a warned or skipped result, raise for a refused or invalid one.

    Parameters
    ----------
    result : ConsistencyResult
        The decided result.

    Raises
    ------
    TDSEConsistencyError
        For ``refused`` and ``invalid``, with the result attached as ``result``.
    """
    ratio = result.ratio
    if ratio is not None and ratio.outcome == "refused":
        # The measured value is offered only where a response can declare it.
        advice = (
            f"Declare cubic_ratio={ratio.measured:.6g}, or admit"
            if 0 < ratio.measured < 1
            else "Admit"
        )
        error = TDSEConsistencyError(
            f"measured-ratio check refused for {result.model}: {describe_ratio(ratio)}"
            f". {advice} the run as it is with TDSEConsistency(ratio_rule=False)"
        )
        error.result = result
        raise error
    if result.outcome == "skipped":
        warnings.warn(
            f"{result.model}: the weak-field consistency check was skipped "
            "(TDSEConsistency(enforce=False)); the run's linear response is "
            "unchecked, and a Kerr complement's cubic_ratio is not measured",
            TDSEConsistencyWarning,
            stacklevel=3,
        )
    elif result.outcome == "warned":
        if ratio is not None and ratio.outcome == "warned":
            warnings.warn(
                f"{result.model}: {describe_ratio(ratio)}. The run is admitted "
                "because ratio_rule is False",
                TDSEConsistencyWarning,
                stacklevel=3,
            )
        reduction = result.reduction
        if reduction is not None and _deviation(reduction.deviation) > result.warn:
            warnings.warn(describe(result), TDSEConsistencyWarning, stacklevel=3)
    elif result.outcome in ("refused", "invalid"):
        fixed = result.currents is not None and bool(result.currents["refused"])
        hint = (
            "; these bounds are fixed, and TDSEConsistency(enforce=False) skips the "
            "check"
            if fixed and result.outcome == "refused"
            else "; widen TDSEConsistency(refuse=...) to admit it, or skip the check "
            "with TDSEConsistency(enforce=False)"
            if result.outcome == "refused"
            else "; an invalid extraction is refused whatever the bounds, and "
            "TDSEConsistency(enforce=False) skips the check"
        )
        error = TDSEConsistencyError(
            f"weak-field consistency check {result.outcome}: {describe(result)}{hint}"
        )
        error.result = result
        raise error


def _declared_ratio(response: TDSEGasResponse) -> float | None:
    """Return the declared ratio of a Kerr complement, None for another policy."""
    return response.cubic_ratio if response.kerr_model == "optmat_complement" else None


def gate_run(
    binding: DiagnosticSource,
    response: TDSEGasResponse,
    *,
    reference_wavelength: float,
    provider_revision: str,
    computed_on: Mapping[str, object],
) -> ConsistencyResult:
    """Run the gate before a whole-atom run's first propagation call.

    Parameters
    ----------
    binding : object
        The run's open binding; a computed check is charged to its ledger.
    response : TDSEGasResponse
        The declared haCC, TDCIS or external response, carrying the policy.
    reference_wavelength : float
        The run's reference wavelength in m.
    provider_revision : str
        Pinned provider revision.
    computed_on : mapping
        The binding's execution space, build and threads.

    Returns
    -------
    ConsistencyResult
        The decision, with the measured ratio of a Kerr complement; ``ledger`` is
        None because the run's ledger holds the calls. The caller records it and
        then calls :func:`apply_outcome`.
    """
    basis = response.basis
    if isinstance(basis, ExternalAtom):
        if not isinstance(binding, ExternalSource):
            raise BackendError("an external atom's check needs its binding's rows")
        return evaluate_external(
            binding,
            response,
            reference_wavelength=reference_wavelength,
            computed_on=computed_on,
        )
    if not isinstance(basis, HaccBasis | TDCISBasis):
        raise BackendError(
            "the consistency gate applies to haCC, TDCIS and external responses only"
        )
    return evaluate_consistency(
        binding,
        basis,
        response.consistency,
        reference_wavelength=reference_wavelength,
        provider_revision=provider_revision,
        computed_on=computed_on,
        cubic_ratio=_declared_ratio(response),
    )


def check_consistency(
    response: TDSEGasResponse,
    execution: TDSEExecution,
    *,
    reference_wavelength: float,
    refresh: bool = False,
    tdse_archive: TDSEArchive | None = None,
    law: Law | None = None,
) -> ConsistencyResult:
    """Run the weak-field linear check on its own, without a propagation.

    The same protocol and cache as a run's gate (SEP 20 sections 4.9 and 6.5): a
    cache hit makes no atomic call; a miss prepares the model alone, makes one
    one-row ``diagnostic`` call within ``execution``'s budget and memory limit, and
    writes the entry. No warning or refusal is raised here: the outcome is returned.
    With `tdse_archive`, the call is archived with the ``diagnostic`` role in a new
    archive of its own (SEP 20 section 5.8); a cache hit writes no evaluation.

    For a response with ``kerr_model="optmat_complement"`` the declared
    ``cubic_ratio`` is also measured (SEP 56, check 17), as at the start of a run:
    one more ``diagnostic`` call unless its own cache entry serves it, never
    archived. The result's ``ratio`` holds both ratios and the decision.

    An external atom (SEP 64) takes three calls, which also check that its first order
    is linear and its rows independent.

    Parameters
    ----------
    response : TDSEGasResponse
        A haCC, TDCIS or external response; its ``consistency`` policy supplies the
        bounds.
    execution : TDSEExecution
        Device, memory limit and explicit call budget of the check.
    reference_wavelength : float
        Carrier wavelength of the protocol pulse in m (the run's wavelength).
    refresh : bool, optional
        Recompute and overwrite an existing cache entry.
    tdse_archive : solprop.output.TDSEArchive or None, optional
        Archive the provider call in this new HDF5 file; an existing file is
        refused, never overwritten.
    law : callable or None, optional
        The callable of an external atom declared with ``form="law"``.

    Returns
    -------
    ConsistencyResult
        Outcome, kappa_1 values, the measured ratio of a Kerr complement, cache use,
        provenance and the check's own ledger.

    Raises
    ------
    BackendError
        If the response is SAE, or the provider is missing, stale or fails.
    DriverError
        If `law` is missing for an external atom that declares one, or given for
        another response.
    TDSEArchiveError
        If the archive's path exists, or a write to it fails.
    """
    basis = response.basis
    if not isinstance(basis, HaccBasis | TDCISBasis | ExternalAtom):
        raise BackendError(
            "check_consistency applies to haCC, TDCIS and external responses only"
        )
    check_law((response,), law)
    if tdse_archive is not None and not isinstance(tdse_archive, TDSEArchive):
        raise BackendError("tdse_archive must be a TDSEArchive or None")
    session = None
    archive = None
    try:
        if response.consistency.enforce:
            archive = _open_check_archive(tdse_archive, basis, execution)
            session = tdse_runtime.DiagnosticSession(
                basis,
                execution,
                archive=archive,
                law=law,
                max_atomic_step=response.max_atomic_step,
            )
        build = {} if session is None else session.build
        native = build.get("native", {})
        computed_on = {
            "execution_space": native.get("execution_space")
            if isinstance(native, dict)
            else None,
            "build": build,
            "threads": native.get("requested_threads")
            if isinstance(native, dict)
            else None,
        }
        if isinstance(basis, ExternalAtom):
            result = evaluate_external(
                session,
                response,
                reference_wavelength=reference_wavelength,
                computed_on=computed_on,
                refresh=refresh,
            )
        else:
            result = evaluate_consistency(
                session,
                basis,
                response.consistency,
                reference_wavelength=reference_wavelength,
                provider_revision=tdse_runtime.provider_revision(build),
                computed_on=computed_on,
                refresh=refresh,
                cubic_ratio=_declared_ratio(response),
            )
        ledger = None if session is None else session.ledger
    finally:
        try:
            if session is not None:
                session.close()
        finally:
            if archive is not None:
                archive.close()
    return ConsistencyResult(
        **{**_fields_of(result), "ledger": ledger},
    )


def _open_check_archive(
    archive: TDSEArchive | None,
    basis: HaccBasis | TDCISBasis | ExternalAtom,
    execution: TDSEExecution,
) -> TDSEArchiveWriter | None:
    """Open a new archive for a standalone check, before any atomic work.

    - Returns: the session, or None without a request.
    """
    if archive is None:
        return None
    return TDSEArchiveWriter.open(
        archive,
        run_uuid=str(uuid.uuid4()),
        kind="consistency_check",
        optical=None,
        context={
            "basis": basis.identity,
            "label": basis.label,
            "protocol": PROTOCOL_VERSION,
            "execution": asdict(execution),
        },
    )


def _fields_of(result: ConsistencyResult) -> dict[str, object]:
    """Return a result's fields without converting nested records."""
    return {name: getattr(result, name) for name in result.__dataclass_fields__}


@dataclass(frozen=True)
class CubicEvidence:
    """Hold the L3 kappa_3 evidence of one model (SEP 20 section 4.8; not gated).

    Attributes
    ----------
    kappa_3 : float
        Real least-squares scale with ``F[j3_ref] ~ kappa_3 F[c3_hat]`` over the
        fundamental band, ``j3_ref = eps0 gamma3 d/dt(E^3)``.
    residual : float
        ``||F[j3_ref] - kappa_3 F[c3_hat]|| / ||F[j3_ref]||`` on that band.
    ladder_residual : float
        ``||r_4 - (64 c3_hat + 1024 c5_hat)|| / ||r_4||``: how well the c3 + c5
        model predicts the lambda = 4 row.
    ladder_ok : bool
        Whether ``ladder_residual`` is at most the stated bound, 1e-4.
    leakage : float
        ``||c_1|| / ||c_3||`` of the three-term fit ``r_a = a c1 + a^3 c3 + a^5 c5``:
        the shadow's first-order leakage relative to the cubic term (Q15).
    seventh_order_floor : float
        The fit's floor for that leakage, relative to ``||c_3||``: a seventh order
        ``c7`` enters the fitted ``c1`` as exactly ``64 c7``, which three rows cannot
        separate from a leak. It is estimated from the measured order ratio as
        ``64 (||c5_hat|| / ||c3_hat||)^2``; a ``leakage`` at or below it is not
        resolved.
    leakage_resolved : bool
        Whether ``leakage`` exceeds ``seventh_order_floor``.
    band_wavelength : tuple of float
        The fundamental band's wavelength limits in m.
    """

    kappa_3: float
    residual: float
    ladder_residual: float
    ladder_ok: bool
    leakage: float
    seventh_order_floor: float
    leakage_resolved: bool
    band_wavelength: tuple[float, float]


def cubic_evidence(
    spacing: float,
    drive: Float[np.ndarray, " n_samples"],
    remainders: Mapping[int, Float[np.ndarray, " n_samples"]],
    gamma3: float,
) -> CubicEvidence:
    """Extract kappa_3 and the leakage figure from an amplitude ladder (L3).

    With the remainders ``r_a = j_tot - j_1`` of the same base field scaled by
    ``a in {1, 2, 4}``, ``c3_hat = (32 r_1 - r_2) / 24 = c3 - 4 c7 + ...`` and
    ``c5_hat = (r_2 - 8 r_1) / 24`` neglect the first-order leakage ``c1``. kappa_3 is
    compared over the fundamental band only, where the third-harmonic component of
    the cubic response is negligible.

    Parameters
    ----------
    spacing : float
        Sample spacing in s.
    drive : numpy.ndarray
        The base (``a = 1``) field in V/m.
    remainders : mapping
        ``{1: r_1, 2: r_2, 4: r_4}`` in C m/s per atom, each like ``drive``.
    gamma3 : float
        The per-atom Kerr coefficient of optmat at the carrier, m^5/V^2.

    Returns
    -------
    CubicEvidence
        The reported, never gated, evidence.

    Raises
    ------
    BackendError
        If the ladder is incomplete, mis-shaped, non-finite or degenerate.
    """
    if set(remainders) != {1, 2, 4} or any(
        values.shape != drive.shape or not np.all(np.isfinite(values))
        for values in remainders.values()
    ):
        raise BackendError("the cubic ladder needs finite r_1, r_2 and r_4")
    r1, r2, r4 = remainders[1], remainders[2], remainders[4]
    c3_hat = (32 * r1 - r2) / 24
    c5_hat = (r2 - 8 * r1) / 24
    ladder = float(np.linalg.norm(r4 - (64 * c3_hat + 1024 * c5_hat)))
    norm4 = float(np.linalg.norm(r4))
    matrix = np.array([[1.0, 1.0, 1.0], [2.0, 8.0, 32.0], [4.0, 64.0, 1024.0]])
    c1, c3, _ = np.linalg.solve(matrix, np.stack([r1, r2, r4]))
    field_hat = np.fft.rfft(drive)
    omega = 2 * math.pi * np.fft.rfftfreq(drive.size, spacing)
    band = (omega > 0) & (
        np.abs(field_hat) >= _FUNDAMENTAL_FLOOR * np.max(np.abs(field_hat))
    )
    reference = (1j * omega * EPS0 * gamma3 * np.fft.rfft(drive**3))[band]
    model = np.fft.rfft(c3_hat)[band]
    reference_norm = float(np.linalg.norm(reference))
    cubic_norm = float(np.linalg.norm(c3))
    model_norm = float(np.linalg.norm(model))
    if not (norm4 > 0 and reference_norm > 0 and cubic_norm > 0 and model_norm > 0):
        raise BackendError("the cubic ladder is degenerate")
    scale = float(np.sum(np.conj(model) * reference).real / model_norm**2)
    wavelengths = 2 * math.pi * C / omega[band]
    leakage = float(np.linalg.norm(c1)) / cubic_norm
    # The fitted c1 absorbs 64 c7 exactly (the solve of the 1, 2, 4 ladder against
    # a^7 gives (64, -84, 21) on (c1, c3, c5)); c7 is extrapolated geometrically from
    # the measured ratio of the fifth to the third order.
    order_ratio = float(np.linalg.norm(c5_hat)) / float(np.linalg.norm(c3_hat))
    floor = 64 * order_ratio**2
    return CubicEvidence(
        kappa_3=scale,
        residual=float(np.linalg.norm(reference - scale * model)) / reference_norm,
        ladder_residual=ladder / norm4,
        ladder_ok=ladder / norm4 <= _LADDER_LIMIT,
        leakage=leakage,
        seventh_order_floor=floor,
        leakage_resolved=leakage > floor,
        band_wavelength=(float(np.min(wavelengths)), float(np.max(wavelengths))),
    )
