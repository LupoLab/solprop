# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Own the optional TDSE runtime behind the provider-free response seam.

The provider runs in a worker process of its own (``solprop.driver._source_worker``,
with ``solprop.driver._pyroraptor`` as its adapter, SEP 49), and solprop's process never
imports it; a user's own atom (SEP 64) runs behind the same seam with
``solprop.driver._external`` as its adapter, in a worker or, for a law, in this process
(``solprop.driver._in_process``). Resource admission, call accounting, the archive's
records and the validation of every returned record live here. Three models of the
provider are bound (SEP 12, SEP 20): the single-active-electron (SAE) response plan, the
helium haCC response plan,
from one of the provider's qualified presets (:func:`hacc_preset`, a
:class:`HaccPreset`) or from a custom basis (:func:`hacc_basis`), and, on the same
coupled-channel plan and at research status, argon TDCIS from a
:class:`~solprop.nonlinear.tdse.TDCISBasis`;
:func:`basis_from_preset` resolves a provider preset into a basis.
:func:`prepare_binding` prepares a run's stably chunked atomic plans as its
:class:`~solprop.translate.tdse.TDSEBinding` (sized beforehand by
:func:`estimate_binding_memory`), and :class:`DiagnosticSession` prepares a haCC model
alone for a standalone consistency check; :func:`provider_revision` names the build. The
provider's whole-electron currents and shadow dipoles stay unscaled SI arrays; source
assembly applies the calibration and density. An atomic window drives the atom over part
of the lattice: the binding passes the retained samples multiplied by the window's gate
and pads the returned currents with zeros, so a
:class:`~solprop.translate.tdse.TDSEResult` always spans the full lattice. The manual
page is ``docs/guide/media/tdse.md``.
"""

import contextlib
import dataclasses
import json
import math
import os
import warnings
from collections import deque
from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from typing import Any, Literal, Protocol, cast, runtime_checkable

import numpy as np
from jaxtyping import Float

from solprop import exceptions
from solprop._process import allowed_cpus, thread_budget
from solprop.constants import AU_TIME, EPS0, C
from solprop.driver._external import ExternalAdapter
from solprop.driver._external_atom import (
    ExternalView,
    check_execution,
    compare_resumed,
    poll_between_calls,
    request_record,
    stop_pending,
)
from solprop.driver._in_process import InProcessChannel
from solprop.driver._pyroraptor import (
    _HACC_PRESET_FIELDS,
    _TDCIS_PRESET_FIELDS,
    _admit_memory,
    basis_stepper,
    check_info,
)
from solprop.driver._source_worker import (
    CONTROL_LIMIT,
    Record,
    RemoteError,
    Worker,
    WorkerError,
    worker_environment,
)
from solprop.driver.atomic_provider import Law
from solprop.exceptions import (
    BackendError,
    MaterialError,
    RunTerminated,
    SolpropError,
    StopRequested,
    TDSEArchiveError,
    TDSEContinuationWarning,
    TDSEDomainWarning,
    TDSEUnqualifiedModelWarning,
)
from solprop.log import StopFlag
from solprop.nonlinear.tdse import (
    ExternalAtom,
    HaccBasis,
    TDCISBasis,
    TDSEBasis,
    TDSECalibration,
    TDSEExecution,
)
from solprop.output.tdse_archive import (
    ArchiveOutputs,
    TDSEArchiveWriter,
    record_serializer,
    writer_memory,
)
from solprop.translate.tdse import (
    AtomicCallBudget,
    AtomicCallLedger,
    AtomicWindowRecord,
    TDSEBinding,
    TDSEDescriptor,
    TDSEPurpose,
    TDSEResult,
    lattice_times,
    waveform_identity,
)
from solprop.translate.tdse_source import continuation_node_record

__all__ = [
    "CONTINUATION_LATE_FIELD_LIMIT",
    "CONTINUATION_NODE_SHARE",
    "CONTINUATION_NORM_FLOOR",
    "CONTINUATION_NORM_RISE_EVALUATIONS",
    "CONTINUATION_NORM_RISE_LIMIT",
    "ESCAPED_NORM_ALLOWANCE",
    "ESCAPE_RADIUS_TOLERANCE",
    "DiagnosticSession",
    "HaccPreset",
    "TDCISPreset",
    "basis_from_preset",
    "estimate_binding_memory",
    "hacc_basis",
    "hacc_preset",
    "prepare_binding",
    "provider_revision",
    "tdcis_preset",
]

_Preset = Literal["production", "high_accuracy", "strong_field"]
_HaccVariant = Literal["standard", "fast"]
# The adapter module the worker runs (SEP 49 section 6.5).
_ADAPTER = "solprop.driver._pyroraptor"
# The adapter of a user's own atom (SEP 64).
_EXTERNAL_ADAPTER = "solprop.driver._external"

ESCAPED_NORM_ALLOWANCE = 1e-7
"""How far a provider's escaped norm may lie outside ``[0, 1]`` (SEP 60 section 5).

The norm is the initial norm less the norm inside a sphere, so it is negative
wherever the march has let the norm inside grow. On the provider's argon preset it
does, with or without a field: by ``4e-9`` over an 80 fs window, rising about as
the square of the time, which a node that never ionises shows undisguised (SEP 60,
Phase 2). On the helium models it stays within a few times ``1e-13``. This
allowance is twenty-five times the argon figure and three orders below the escaped
norms a continued source is used with. Each of today's models has one active
electron, so the norm's upper limit is one.

It is provisional: it admits a defect of the provider (the growth is reported to
it) and not rounding, and it goes back towards the helium figure when the growth
is removed.
"""

CONTINUATION_NORM_RISE_LIMIT = 0.008
"""Largest unwarned mean ``D_1`` of a continued source (SEP 60, Q4).

``D_1`` is the share of the escaped norm at the window's last sample that arrived
through the trailing taper. The limit is the largest value among the windows of the
SEP's replay that met a criterion written for them, 0.0079 (the
single-active-electron model, a 60 fs window on a 25 fs pulse), rounded up. It
was derived for one evaluation's value on one node and was kept, by the
maintainer's ruling, for the mean described below; it was not derived again. On
that pulse the diagnostic finds only that model's short windows (0.021 to 0.13
at 40 and 30 fs): for argon and haCC(1) it stays within 0.005 of zero down to a
40 fs window, and it is the field's diagnostic that finds theirs.

What is judged against it is a mean: over the nodes that carry the term, weighted
by their norm, and over the last :data:`CONTINUATION_NORM_RISE_EVALUATIONS`
evaluations.
"""

CONTINUATION_NORM_RISE_EVALUATIONS = 128
"""The evaluations whose mean ``D_1`` is judged; fewer are not judged (SEP 60, Q4).

In an argon propagation the escaped norm of the axis node moves by about 1% over
a taper, up or down, while a field is still on: the norm crosses the closure
sphere both ways. One evaluation's ``D_1``, weighted over the nodes by their norm,
then scatters by 0.005 to 0.007 about a mean of 0.001 to 0.003 for windows that
meet the SEP's criterion (60 and 80 fs), and passes the limit in one evaluation
of seven. The scatter is slow along the fibre (a correlation of 0.2 to 0.75
after 28 evaluations, none after 112), so a short mean passes it too: of every
64 evaluations in a row, 11 to 17 runs in about 500 for the 60 fs window. Of
every 128 in a row none does (largest 0.0072 at 60 fs, 0.0074 at 60 fs with half
the step tolerance, 0.0059 at 80 fs), and 245 of 397 do for a 40 fs window, whose
mean over the run is 0.0092. This is the smallest power of two that separates
them, chosen on these runs, and the margin to the limit is 8% (SEP 60, Phase 3).
"""

CONTINUATION_LATE_FIELD_LIMIT = 0.25
"""Largest unwarned ``D_2`` of a continued source (SEP 60, Q4).

``D_2`` is the largest field after the window's plateau over the largest on it. The
limit is the largest value among the windows of the SEP's replay that met their
criterion, 0.241 (a 60 fs window on a 25 fs pulse), rounded up. The 40 and 30 fs
windows on that pulse, none of which met theirs, had 0.57 and 0.78.
"""

CONTINUATION_NODE_SHARE = 1e-3
"""The share of an evaluation's largest ``n(t_w)`` below which a node is not judged.

The term is linear in the norm a node holds at the window's end, so a node with a
thousandth of the largest carries a thousandth of the term per atom, and its ``D_1``
is a ratio of two small differences.
"""

CONTINUATION_NORM_FLOOR = 100 * ESCAPED_NORM_ALLOWANCE
"""The ``n(t_w)`` below which no node is judged, whatever its share.

A norm near :data:`ESCAPED_NORM_ALLOWANCE` may be the provider's drift and not
freed electrons, and ``D_1`` of such a node is a ratio of noise: -0.03 was
measured on an argon node holding ``7e-9``. A hundred times the allowance keeps
that noise below a hundredth of ``D_1``.
"""

ESCAPE_RADIUS_TOLERANCE = 1e-9
"""Relative agreement required of the provider's escape radius with the basis's.

The provider converts the record's length to atomic units and back, a few units of
machine epsilon. This allowance is far above that and far below the spacing of two
element edges, so it tells the model's sphere from any other and metres from bohr.
"""
# Native classes never reach this process; what the worker returns are records.
_Native = Any
# The archive role of each evaluation purpose (SEP 20 section 5.8); a predictor or
# corrector of a rejected trial reads back as "rejected".
_ARCHIVE_ROLES: dict[str, str] = {
    "startup": "startup",
    "predictor": "predictor",
    "corrected": "corrector",
    "diagnostic": "diagnostic",
}
# A preset's calibration admission band: from 20 eV (hc / 20 eV = 62 nm), the
# presets' below-threshold bound, to 1.6 um, the band the 800 nm qualifying drive and
# run_short's grid occupy (SEP 20 section 5.1). Not an independent qualification.
# What the fast helium variant's intensity limit means, for its calibration and flag.
_FAST_LIMIT = (
    "the largest at which the fast variant's angular limit holds for a pulse of any "
    "length; beyond it, it was shown to hold on compressed, sub-cycle fields only"
)
_PRESET_WAVELENGTH_RANGE = (62e-9, 1.6e-6)
# The preset records a run's provenance carries (the provider's evidence apart). The
# argon preset has no variant and adds the remainder's sensitivity.
_HACC_PRESET_RECORD = tuple(name for name in _HACC_PRESET_FIELDS if name != "source")
_TDCIS_PRESET_RECORD = tuple(name for name in _TDCIS_PRESET_FIELDS if name != "source")


@runtime_checkable
class _Channel(Protocol):
    """What the binding talks to: a ``_source_worker.Worker``, or a law's channel."""

    identity: Mapping[str, object]

    @property
    def alive(self) -> bool:
        """Whether the worker may take a request."""
        ...

    def request(self, kind: str, value: object = None) -> object:
        """Send one request and return its reply."""
        ...

    def close(self) -> None:
        """End the worker between calls."""
        ...

    def kill(self) -> None:
        """End the worker at once."""
        ...


def provider_revision(build: Mapping[str, object]) -> str:
    """Return the provider source revision a build record names.

    solprop pins no provider revision (SEP 49 section 6.5): it uses the installed
    provider and records the revision its worker reports.

    Parameters
    ----------
    build : collections.abc.Mapping
        A binding's or diagnostic session's build record (``_build_record``).

    Returns
    -------
    str
        The provider's reported source revision, or ``""`` for an empty record.
    """
    native = build.get("native")
    if not isinstance(native, Mapping):
        return ""
    return str(cast("Mapping[str, object]", native).get("source_revision", ""))


def _open_provider(
    *,
    stop: StopFlag | None = None,
    limit: int = CONTROL_LIMIT,
    atom: ExternalAtom | None = None,
    law: Law | None = None,
) -> _Channel:
    """Start a worker running the provider's adapter and wait for its handshake.

    The worker gets the process's whole thread budget (SEP 49 section 6.6), the CPUs
    this process may run on, and the parent's environment less native's own OpenMP wait
    settings. The CPUs are sent because the worker would otherwise inherit this thread's
    affinity, which is one place when an OpenMP runtime has bound it.

    - ``stop``: the run's flag, polled while the worker is awaited.
    - ``limit``: the bound on any frame, bytes.
    - ``atom``: a user's own atom, which its own adapter serves; None for the provider.
    - ``law``: the callable of an atom of the law form, served in this process.
    """
    if atom is not None and atom.form == "law":
        if law is None:
            raise BackendError(f"{atom.label} is a law, and no callable was given")
        return InProcessChannel(lambda: ExternalAdapter(law), limit)
    threads = str(thread_budget().threads)
    adapter, explicit = (
        (_ADAPTER, {"PYRORAPTOR_THREADS": threads})
        if atom is None
        else (_EXTERNAL_ADAPTER, {"SOLPROP_THREADS": threads})
    )
    worker = Worker(
        adapter,
        environment=worker_environment(os.environ, explicit),
        limit=limit,
        stop=stop,
        cpus=allowed_cpus(),
    )
    try:
        worker.start()
    except RemoteError as error:
        raise _local_error(error, "TDSE provider start failed") from error
    return worker


def _local_error(error: RemoteError, context: str) -> SolpropError:
    """Return the worker's exception as this process raises it.

    solprop's own exceptions keep their class and message; any other becomes a
    :class:`BackendError` naming `context`, the message and its classification.
    """
    module, _, name = error.type_name.rpartition(".")
    kind = getattr(exceptions, name, None) if module == "solprop.exceptions" else None
    if isinstance(kind, type) and issubclass(kind, SolpropError):
        try:
            local = kind(error.detail)
        except TypeError:
            pass
        else:
            local.add_note(
                f"raised in the TDSE provider worker:\n{error.remote_traceback}"
            )
            return local
    wrapped = BackendError(f"{context}: {error.detail} [{error.classification}]")
    wrapped.add_note(f"the worker's traceback:\n{error.remote_traceback}")
    return wrapped


def _build_record(
    identity: Mapping[str, object], execution: TDSEExecution | None
) -> dict[str, object]:
    """Refuse an execution-space mismatch the worker reported; return its build.

    No provider revision is refused: solprop uses the installed provider, whose
    revision, build and execution space the record keeps (SEP 49 section 6.5).

    - ``identity``: the handshake's provider identity: its build and distribution.
    - ``execution``: required device family, or None when only resolving a preset.
    - Returns: serializable native build and installed distribution identities; for a
      user's own atom, which has no native build, its adapter's versions.
    """
    if "external" in identity:
        return {"external": identity["external"]}
    build = cast("Mapping[str, object]", identity["native"])
    space = str(build["execution_space"]).lower()
    devices = {"cpu": {"openmp", "serial", "threads"}, "cuda": {"cuda"}, "hip": {"hip"}}
    if execution is not None and space not in devices[execution.device]:
        raise BackendError(
            f"TDSE requested device={execution.device!r}, but the native build uses "
            f"{build['execution_space']!r}"
        )
    record: dict[str, object] = {
        "native": dict(build),
        "distribution": identity.get("distribution"),
    }
    if "direct_url" in identity:
        record["direct_url"] = identity["direct_url"]
    return record


def _query(kind: str, request: Mapping[str, object]) -> tuple[Any, str]:
    """Ask a short-lived worker one question (a preset, a basis) and end it.

    - Returns: the reply, and the provider revision the worker reported.
    """
    worker = _open_provider()
    try:
        revision = provider_revision(_build_record(worker.identity, None))
        return worker.request(kind, dict(request)), revision
    except RemoteError as error:
        raise _local_error(error, "TDSE provider query failed") from error
    finally:
        worker.close()


def basis_from_preset(target: str, preset: _Preset) -> TDSEBasis:
    """Resolve a provider preset into an immutable, serializable SI basis.

    Parameters
    ----------
    target : str
        Atomic target, currently ``helium`` only.
    preset : {'production', 'high_accuracy', 'strong_field'}
        Name of the provider's measured basis and spectral cut.

    Returns
    -------
    TDSEBasis
        Fully resolved radial, angular, potential and spectral parameters.
        The preset's atomic step is deliberately separate from this basis.

    Raises
    ------
    MaterialError
        If the target or preset is unsupported.
    BackendError
        If the optional provider is missing.
    """
    if target != "helium" or preset not in (
        "production",
        "high_accuracy",
        "strong_field",
    ):
        raise MaterialError("TDSE requires helium and a supported provider preset")
    reply, revision = _query("basis_from_preset", {"target": target, "preset": preset})
    fields = dict(reply)
    provider_source = fields.pop("provider_source")
    return TDSEBasis(**fields, source=f"pyroraptor@{revision}: {provider_source}")


# ------------------------------------------------------------------- haCC records


@dataclass(frozen=True)
class HaccPreset:
    """Hold a provider's qualified helium haCC preset as solprop records (SEP 20).

    Attributes
    ----------
    basis : HaccBasis
        Frozen copy of the preset's model and basis, with its provider identity.
    variant : {'standard', 'fast'}
        The provider's numerics variant: ``'standard'`` (the active electron's angular
        momentum up to 90, and up to 40 beside an excited ion in haCC(5)) or
        ``'fast'`` (up to 50 on every channel, with a smaller
        ``max_peak_intensity``), each with its own identity. Nothing else differs.
    step_margin : float
        The step ceiling over the largest stable step of the preset's stepper,
        ``basis.stepper``, at its cut without a field: 0.996.
    max_atomic_step : float
        Largest step in s, ``basis.max_step_au`` converted with solprop's atomic
        unit of time; pass it as ``TDSEGasResponse.max_atomic_step``. It is for
        ``basis.stepper``, and RK4 is unstable at it.
    accuracy : float
        Largest relative change of the closed total current, ``max_t |dJ| / max_t
        |J|``, under finer numerics on the qualifying waveform: the exterior, the
        finite-element order with the cut it needs, the angular limit and the step.
        It is the distance from the converged result of the preset's own model, and
        says nothing of the model.
    box_sensitivity : float
        The same measure from R0 = 80 to 120 bohr.
    gauge_sensitivity : float
        The same measure from Rg = 20 to 12 or 28 bohr, the larger.
    max_peak_intensity : float
        Largest peak intensity in W/m^2 at which the angular limit holds for whole
        pulses of 5 to 25 fs: 8e18 (standard) or 2e18 (fast).
    wavelength : float
        Carrier wavelength of the qualifying drive in m.
    window : float
        Duration of the drive over which the accuracy was checked, in s.
    device_admissible : bool
        Whether the provider's device route admits the preset's lattice.
    identity : str
        The provider's preset identity, equal to ``basis.preset``.
    source : str
        The provider's evidence record.

    Notes
    -----
    The sensitivities are measured on one sampled configuration and waveform; they are
    not error bounds on the helium response or on a propagated spectrum.
    """

    basis: HaccBasis
    variant: _HaccVariant
    step_margin: float
    max_atomic_step: float
    accuracy: float
    box_sensitivity: float
    gauge_sensitivity: float
    max_peak_intensity: float
    wavelength: float
    window: float
    device_admissible: bool
    identity: str
    source: str

    def calibration(self) -> TDSECalibration:
        """Return the research calibration record documenting the preset's evidence.

        Returns
        -------
        TDSECalibration
            Research status, no uncertainty (the sensitivities are not certified
            uncertainties), the 62 nm to 1.6 um admission band, and limitations
            naming the window, the intensity bound, the shadow's finite-tail
            qualification, the diagnostic-only bound and the measured
            sensitivities with their metric and waveform.
        """
        metric = (
            "max_t |dJ| / max_t |J| of the closed total current on the run_short "
            "peak-power waveform (8.0e14 W/cm^2, on axis) in a 60 fs window"
        )
        intensity = (
            f"qualified up to a peak intensity of {self.max_peak_intensity:.4g} "
            f"W/m^2 at a {self.wavelength:.4g} m carrier, spectrum below the "
            "helium threshold"
        )
        if self.variant == "fast":
            intensity += f": {_FAST_LIMIT}"
        return TDSECalibration(
            self.identity,
            "research",
            self.basis.identity,
            _PRESET_WAVELENGTH_RANGE,
            source=self.source,
            uncertainty=None,
            limitations=(
                f"accuracy checked over an atomic window of {self.window:.4g} s",
                intensity,
                "the order-one shadow equals the closed current's first order only up "
                "to the states' amplitudes at the closure surface",
                "neglected_current_bound is a loose diagnostic, not an accuracy bound",
                f"accuracy {self.accuracy:.4g}, box sensitivity "
                f"{self.box_sensitivity:.4g}, gauge sensitivity "
                f"{self.gauge_sensitivity:.4g}: {metric}; not error bounds",
                f"numerics variant {self.variant!r}: {self.basis.stepper} step at "
                f"{self.step_margin:.3g} of that stepper's stability limit at the "
                "preset's cut without a field",
                "wavelength_range is an admission band, not independent qualification",
            ),
        )


def hacc_preset(ions: Literal[1, 2], variant: _HaccVariant = "standard") -> HaccPreset:
    """Resolve one of the provider's qualified helium haCC presets.

    Parameters
    ----------
    ions : {1, 2}
        1 for haCC(1) (the He+ 1s channel), 2 for haCC(5) (He+ n <= 2).
    variant : {'standard', 'fast'}, optional
        The provider's numerics variant (``hacc.helium_preset(ions, variant)``).
        ``'standard'`` keeps the active electron's angular momentum up to 90 (in
        haCC(5), up to 40 on the channels with an excited ion) and holds for whole
        pulses of 5 to 25 fs up to 8e18 W/m^2. ``'fast'`` keeps it up to 50 on
        every channel, everything else the same: it takes less time with haCC(1)
        and as long as the standard one with haCC(5), where there is no reason to
        use it. It holds for such pulses up to 2e18 W/m^2, and beyond that only on
        the compressed, sub-cycle fields the provider tested: a whole pulse at 6e18
        changes its nonlinear source by up to 20% of the peak. A run that exceeds
        the limit is flagged, not refused. The variant has its own identity, so its
        own consistency cache entry.

    Returns
    -------
    HaccPreset
        SI records of the preset's model, accuracy and validity domain. No model
        is prepared.

    Raises
    ------
    MaterialError
        If ``ions`` is not the integer 1 or 2, or ``variant`` is not ``'standard'``
        or ``'fast'``.
    BackendError
        If the optional provider is missing or has no haCC surface, or its
        preset's variant disagrees with the request.

    Examples
    --------
    >>> from solprop.driver.tdse import hacc_preset
    >>> preset = hacc_preset(1, "fast")  # doctest: +SKIP
    >>> preset.basis.label, preset.basis.preset  # doctest: +SKIP
    ('haCC(1) fast', 'hacc-helium-1-fast-v2-8723f4fcee3607cc')
    """
    if type(ions) is not int or ions not in (1, 2):
        raise MaterialError("hacc_preset needs ions=1 (haCC(1)) or ions=2 (haCC(5))")
    if not isinstance(variant, str) or variant not in ("standard", "fast"):
        raise MaterialError("hacc_preset needs variant='standard' or variant='fast'")
    reply, revision = _query("hacc_preset", {"ions": ions, "variant": variant})
    preset = cast("Mapping[str, Any]", reply["preset"])
    if preset["variant"] != variant:
        raise BackendError(
            f"the provider returned the {preset['variant']!r} haCC preset for the "
            f"{variant!r} variant"
        )
    source = f"pyroraptor@{revision}: {preset['source']}"
    basis = HaccBasis(
        **cast("dict[str, Any]", reply["fields"]),
        source=source,
        preset=preset["identity"],
    )
    if basis.variant != variant:
        raise BackendError(
            f"the provider's {variant!r} preset identity {preset['identity']!r} does "
            "not name that variant"
        )
    return HaccPreset(
        basis=basis,
        variant=variant,
        step_margin=float(preset["step_margin"]),
        max_atomic_step=basis.max_step_au * AU_TIME,
        accuracy=float(preset["accuracy"]),
        box_sensitivity=float(preset["box_sensitivity"]),
        gauge_sensitivity=float(preset["gauge_sensitivity"]),
        max_peak_intensity=float(preset["max_peak_intensity"]),
        wavelength=float(preset["wavelength"]),
        window=float(preset["window"]),
        device_admissible=bool(preset["device_admissible"]),
        identity=preset["identity"],
        source=source,
    )


@dataclass(frozen=True)
class TDCISPreset:
    """Hold the provider's argon TDCIS preset as solprop records.

    The provider qualifies the preset for the nonlinear part of the current in a
    propagation's band; that status is not carried here. The numbers below state how
    far the model's current moved across single rungs of its numerical parameters on
    one field. They are not that qualification and say nothing about how well TDCIS
    describes the atom.

    Attributes
    ----------
    basis : TDCISBasis
        Frozen copy of the preset's model and basis, with its provider identity.
    step_margin : float
        The step ceiling over the RK4 stability limit at the preset's cut.
    max_atomic_step : float
        Largest RK4 step in s, ``basis.max_step_au`` converted with solprop's atomic
        unit of time; pass it as ``TDSEGasResponse.max_atomic_step``.
    accuracy : float
        Largest relative change of the closed total current, ``max_t |dJ| / max_t
        |J|``, across single rungs of the numerical parameters on the provider's
        field.
    remainder_accuracy : float
        The same rungs for ``J - j1 - j3``, the atom's part of the source under a
        cubic replacement: its change between 0.4 and 11.3 eV over its size there.
    box_sensitivity : float
        The change of the closed total current across one rung of R0.
    gauge_sensitivity : float
        The same across one rung of Rg.
    max_peak_intensity : float
        The largest envelope intensity the provider's evidence for the preset
        covers, in W/m^2.
    wavelength : float
        Carrier wavelength of the records' field in m.
    window : float
        Duration of that field in s.
    device_admissible : bool
        Whether the provider's device route admits the preset's lattice.
    identity : str
        The provider's preset identity, equal to ``basis.preset``.
    source : str
        The provider's evidence record.
    """

    basis: TDCISBasis
    step_margin: float
    max_atomic_step: float
    accuracy: float
    remainder_accuracy: float
    box_sensitivity: float
    gauge_sensitivity: float
    max_peak_intensity: float
    wavelength: float
    window: float
    device_admissible: bool
    identity: str
    source: str


def tdcis_preset() -> TDCISPreset:
    """Resolve the provider's argon TDCIS preset.

    The provider has one argon preset (``hacc.argon_preset()``), without variants.

    Returns
    -------
    TDCISPreset
        SI records of the preset's model and of the provider's single-rung
        sensitivities. No model is prepared. The record is not qualified here,
        whatever the provider's status of the preset: a run with it warns and
        is recorded as unqualified, as a custom basis is.

    Raises
    ------
    BackendError
        If the optional provider is missing, has no haCC surface or no argon
        preset, or its preset is not a valid record.

    Examples
    --------
    >>> from solprop.driver.tdse import tdcis_preset
    >>> preset = tdcis_preset()  # doctest: +SKIP
    >>> preset.basis.label, preset.basis.qualified  # doctest: +SKIP
    ('argon TDCIS', False)
    """
    reply, revision = _query("tdcis_preset", {})
    preset = cast("Mapping[str, Any]", reply["preset"])
    source = f"pyroraptor@{revision}: {preset['source']}"
    try:
        basis = TDCISBasis(
            **cast("dict[str, Any]", reply["fields"]),
            source=source,
            preset=preset["identity"],
        )
    except MaterialError as error:
        raise BackendError(
            f"the provider's argon preset is not a valid record: {error}"
        ) from error
    return TDCISPreset(
        basis=basis,
        step_margin=float(preset["step_margin"]),
        max_atomic_step=basis.max_step_au * AU_TIME,
        accuracy=float(preset["accuracy"]),
        remainder_accuracy=float(preset["remainder_accuracy"]),
        box_sensitivity=float(preset["box_sensitivity"]),
        gauge_sensitivity=float(preset["gauge_sensitivity"]),
        max_peak_intensity=float(preset["max_peak_intensity"]),
        wavelength=float(preset["wavelength"]),
        window=float(preset["window"]),
        device_admissible=bool(preset["device_admissible"]),
        identity=preset["identity"],
        source=source,
    )


def hacc_basis(
    atom: object,
    basis: object,
    gauge: object,
    cut_energy: float,
    max_step_au: float,
    *,
    source: str,
    stepper: Literal["rk4", "rk84"] = "rk4",
) -> HaccBasis:
    """Convert provider haCC objects into a custom, unqualified ``HaccBasis``.

    The "accept any provider model" path (SEP 20 section 5.1): the record's identity
    is derived from its full definition, and it is warned and recorded as unqualified
    when a run prepares it. Build its calibration record yourself, with
    ``status="research"``, no uncertainty and the limitation that the basis is
    unqualified.

    Parameters
    ----------
    atom : pyroraptor.hacc.Helium
        The atom and its ion count (1 or 2).
    basis : pyroraptor.hacc.Basis
        Radial axis in m, irECS and angular limit.
    gauge : pyroraptor.hacc.MixedGauge or pyroraptor.hacc.VelocityGauge
        The gauge; the velocity gauge becomes ``gauge_radius=None``.
    cut_energy : float
        Spectral cut in J.
    max_step_au : float
        Step ceiling of ``stepper`` in atomic units of time.
    source : str
        Why this basis was chosen; recorded in its identity.
    stepper : {'rk4', 'rk84'}, optional
        The provider's time stepper that the step ceiling is for.

    Returns
    -------
    HaccBasis
        Custom record with ``preset=None``.

    Raises
    ------
    MaterialError
        For argon, an ion count other than 1 or 2, or any field the record cannot
        represent.
    BackendError
        If the optional provider is missing or has no haCC surface.
    """
    # The objects travel to the worker as records of their fields, and are checked
    # there against the provider's own classes (SEP 49 section 6.5).
    fields, _ = _query(
        "hacc_basis",
        {
            "atom": atom,
            "basis": basis,
            "gauge": gauge,
            "cut_energy": cut_energy,
            "max_step_au": max_step_au,
            "stepper": stepper,
        },
    )
    return HaccBasis(**cast("dict[str, Any]", fields), source=source)


# ---------------------------------------------------------------- binding helpers


@dataclass(frozen=True)
class _Chunk:
    """Identify one stable contiguous radial batch.

    Attributes
    ----------
    start : int
        Inclusive nonnegative row index.
    stop : int
        Exclusive row index, strictly greater than start.
    """

    start: int
    stop: int

    @property
    def rows(self) -> int:
        """Return the number of rows in this contiguous chunk.

        - Returns: positive difference between the exclusive stop and inclusive start.
        """
        return self.stop - self.start


def _atomic_samples(descriptor: TDSEDescriptor) -> int:
    """Return the samples the provider integrates over.

    The atomic window's when there is one, else the lattice's.
    """
    window = descriptor.atomic_window
    return descriptor.samples if window is None else window.samples


def _estimated_memory(
    descriptor: TDSEDescriptor,
    chunks: tuple[_Chunk, ...],
    native_outputs: str | None = None,
) -> dict[str, int]:
    """Estimate conservative data storage before allocating the native setup.

    - ``native_outputs``: the provider's output selection when a full archive widens the
      descriptor's; None takes ``descriptor.outputs``.
    - Returns: named conservative atomic storage estimates in bytes; vendor setup
      workspaces and allocator overhead are not hard bounded. The haCC provider offers
      no estimate before preparation (SEP 20, C7), so only its host histories and the
      transport copies are estimated; its model and plans are admitted from their
      measured ledgers.
    """
    samples = _atomic_samples(descriptor)
    outputs = descriptor.outputs if native_outputs is None else native_outputs
    histories = 48 if outputs == "full" else 20
    # A continued source keeps one more history per row, the escaped norm (SEP 60).
    histories += descriptor.continuation == "escaped_electrons"
    transport = _transport_bytes(
        descriptor, max(chunk.rows for chunk in chunks), outputs
    )
    host = {
        "estimate.host_histories": 8 * histories * chunks[-1].stop * descriptor.samples,
        # A call's copies on the pipe, in this process and in the worker (SEP 49).
        "estimate.transport": 2 * transport,
    }
    basis = descriptor.response.basis
    if not isinstance(basis, TDSEBasis):
        return host
    radial = sum(order - 1 for order in basis.radial_orders)
    radial += (basis.infinite_order or 0) - 1
    channels = basis.lmax + 1
    sizes = tuple(sorted({chunk.rows for chunk in chunks}))
    substeps = max(1, math.ceil(descriptor.spacing / descriptor.max_atomic_step))
    stages = 3 * (samples - 1) * substeps + 1
    return {
        "estimate.shared_dense_setup": 16 * 12 * channels * radial * radial,
        "estimate.plan_states": sum(
            16 * 24 * (descriptor.shadow_order + 1) * rows * channels * radial
            for rows in sizes
        ),
        "estimate.plan_stages": sum(8 * stages * (4 * rows + 16) for rows in sizes),
        **host,
    }


def _json_default(value: object) -> object:
    """Convert a provider record or array into JSON-compatible containers."""
    if isinstance(value, Record):
        # A provider record from the worker: its fields, as the dataclass gave them.
        return dict(vars(value))
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Unsupported TDSE metadata value {type(value).__name__}")


def _encoded(value: object) -> str:
    """Encode finite metadata in a deterministic JSON representation.

    - ``value``: nested public records, arrays and finite primitive values.
    """
    return json.dumps(value, default=_json_default, sort_keys=True, allow_nan=False)


def _failure_safe(value: object) -> object:
    """Preserve nonfinite failed monitors as explicit strings in valid JSON."""
    encoded = json.dumps(value, default=_json_default, sort_keys=True)
    return json.loads(encoded, parse_constant=lambda token: f"nonfinite:{token}")


def _input_diagnostics(
    fields: Float[np.ndarray, "n_nodes n_to"], spacing: float
) -> object:
    """Measure field endpoints and area without changing the supplied waveform.

    - ``fields``: finite SI fields in V/m, shape (n_nodes, n_to).
    - ``spacing``: positive sample spacing in s.
    - Returns: Per-node peak and endpoint fields in V/m and pulse area in V s/m.
    """
    return {
        "peak_field_v_per_m": np.max(np.abs(fields), axis=1),
        "leading_field_v_per_m": fields[:, 0].copy(),
        "trailing_field_v_per_m": fields[:, -1].copy(),
        "leading_eight_peak_v_per_m": np.max(np.abs(fields[:, :8]), axis=1),
        "trailing_eight_peak_v_per_m": np.max(np.abs(fields[:, -8:]), axis=1),
        "pulse_area_v_s_per_m": np.trapezoid(fields, dx=spacing, axis=1),
    }


def _drive_diagnostics(
    drive: Float[np.ndarray, "n_nodes n_window"], spacing: float
) -> object:
    """Record the tapered drive's area and vector-potential endpoint (SEP 20, 4.6).

    Multiplying by the gate need not preserve a zero-area drive; the area is
    recorded, never removed.

    - ``drive``: the exact gated field passed to the provider, V/m.
    - ``spacing``: sample spacing in s.
    - Returns: Per-node area in V s/m, which is minus the vector potential at ``t_e``
      when ``A(t_s) = 0``, and the endpoint fields in V/m.
    """
    area = np.trapezoid(drive, dx=spacing, axis=1)
    return {
        "drive_area_v_s_per_m": area,
        "drive_final_vector_potential_v_s_per_m": -area,
        "drive_leading_field_v_per_m": drive[:, 0].copy(),
        "drive_trailing_field_v_per_m": drive[:, -1].copy(),
    }


def _row_chunks(execution: TDSEExecution, n_nodes: int) -> tuple[_Chunk, ...]:
    """Partition radial rows into stable contiguous batches."""
    if type(n_nodes) is not int or n_nodes < 1:
        raise BackendError("TDSE binding requires a positive integer n_nodes")
    return tuple(
        _Chunk(start, min(start + execution.max_batch_rows, n_nodes))
        for start in range(0, n_nodes, execution.max_batch_rows)
    )


def _classify(error: BaseException) -> str:
    """Classify an evaluation's failure for its record (SEP 20, 5.6).

    - Returns: the worker's classification of a provider exception (``native``,
      ``interface``, ``contract`` or ``unexpected``); ``worker`` for a worker that
      exited or broke the protocol; for this process's own validation, ``contract``
      for a solprop refusal, ``interface`` for a ``ValueError`` or ``TypeError`` and
      ``unexpected`` otherwise.
    """
    if isinstance(error, RemoteError):
        return error.classification
    if isinstance(error, WorkerError):
        return "worker"
    if isinstance(error, SolpropError):
        return "contract"
    if isinstance(error, ValueError | TypeError):
        return "interface"
    return "unexpected"


def _described(error: BaseException) -> tuple[str, str]:
    """Return an error's type name and message, the worker's own for a remote one."""
    if isinstance(error, RemoteError):
        return error.type_name.rpartition(".")[2], error.detail
    return type(error).__name__, str(error)


def _frame_limit(descriptor: TDSEDescriptor, chunks: tuple[_Chunk, ...]) -> int:
    """Bound one worker frame by the prepared shapes (SEP 49 section 6.5).

    The largest array either way is a chunk's shadow record, three float64 orders
    of every row on the lattice; four orders' worth, twice over, is the bound.
    """
    rows = max(chunk.rows for chunk in chunks)
    return max(CONTROL_LIMIT, 2 * 4 * 8 * rows * descriptor.samples)


def _transport_bytes(descriptor: TDSEDescriptor, rows: int, outputs: str) -> int:
    """Return one process's transport copies of the largest chunk's call.

    The drive twice (its frame is built whole before it is written) and the result
    once (its arrays are read into their own buffers), in bytes.
    """
    histories = 48 if outputs == "full" else 20
    # A continued source keeps one more history per row, the escaped norm (SEP 60).
    histories += descriptor.continuation == "escaped_electrons"
    return 8 * rows * _atomic_samples(descriptor) * (2 + histories)


def _peak_intensity(fields: Float[np.ndarray, "n_nodes n_samples"]) -> list[float]:
    """Return each row's peak cycle-averaged intensity ``eps0 c E_max^2 / 2``.

    - ``fields``: real fields in V/m.
    - Returns: peak intensities in W/m^2, one per row.
    """
    peak = np.max(np.abs(fields), axis=1)
    return [float(value) for value in 0.5 * EPS0 * C * peak**2]


def estimate_binding_memory(
    descriptor: TDSEDescriptor,
    execution: TDSEExecution,
    n_nodes: int,
    *,
    archive: ArchiveOutputs | None = None,
) -> Mapping[str, int]:
    """Estimate atomic storage without importing the optional provider.

    Parameters
    ----------
    descriptor : TDSEDescriptor
        Resolved basis, fixed time lattice and requested response products.
    execution : TDSEExecution
        Stable maximum chunk size, determining the persistent plan shapes.
    n_nodes : int
        Positive total number of radial rows.
    archive : {'full', 'required'} or None, optional
        The output selection of a raw archive, whose writer buffers are added and
        whose full selection widens the provider histories; None without one.

    Returns
    -------
    mapping of str to int
        Conservative atomic host and device data estimates in bytes. Optical
        host storage is excluded and must be added for a shared run budget.
        Vendor allocation overhead and setup workspaces are not hard bounded.
        A haCC model has no estimate before preparation; its measured ledgers are
        admitted after preparation.

    Raises
    ------
    BackendError
        If the total row count is invalid.
    """
    chunks = _row_chunks(execution, n_nodes)
    estimate = _estimated_memory(
        descriptor, chunks, "full" if archive == "full" else None
    )
    if archive is not None:
        estimate.update(writer_memory(rows=chunks[0].rows, samples=descriptor.samples))
    return estimate


def prepare_binding(
    descriptor: TDSEDescriptor,
    execution: TDSEExecution,
    n_nodes: int,
    *,
    defer_plans: bool = False,
    archive: TDSEArchiveWriter | None = None,
    stop: StopFlag | None = None,
    law: Law | None = None,
    resumed: Mapping[str, object] | None = None,
    group_delays: Mapping[str, object] | None = None,
) -> TDSEBinding:
    """Prepare persistent, stably chunked atomic plans for one response lattice.

    The provider runs in a worker process the binding starts here and owns until it
    is closed (SEP 49): every wait on it is cancelled by Ctrl-C, SIGTERM and `stop`.
    An external atom of the law form runs in this process instead (SEP 64), and a stop
    takes effect between its calls.

    Parameters
    ----------
    descriptor : TDSEDescriptor
        Resolved scientific description and fixed fine time lattice in SI.
    execution : TDSEExecution
        Device, memory limit, stable maximum row count and atomic-call limit.
    n_nodes : int
        Positive total number of radial rows; fixed for the binding's lifetime.
    defer_plans : bool, optional
        For a haCC model, prepare and admit the model only, and build the
        propagation plans when ``build_plans()`` is called. The run uses this so the
        consistency check's temporary one-row plan is built and closed before the
        propagation plans exist, and peak memory is the larger of the two, not their
        sum. Ignored for SAE, whose plans are always built here.
    archive : TDSEArchiveWriter or None, optional
        An open archive session (SEP 20 section 5.8). Every provider evaluation is
        written to it, input first and raw result before validation; a full
        archive builds the plans with the provider's full record. The caller owns
        and closes it. Its buffers are admitted with the binding's memory.
    stop : solprop.log.StopFlag or None, optional
        The run's stop flag, polled while an atomic call is awaited; setting it ends
        the call at once, the worker killed, with
        :class:`~solprop.exceptions.StopRequested`.
    law : callable or None, optional
        The callable of an external atom declared with ``form="law"``.
    resumed : mapping or None, optional
        What the run being resumed observed of its external atom, which this one's
        module and data are compared with; None for a fresh run.
    group_delays : mapping or None, optional
        The run's record of each mode's group delay over its segment, kept in the
        binding's metadata as ``group_delays``; ``None`` for a run of one mode.

    Returns
    -------
    TDSEBinding
        Owning runtime adapter. Close it when the propagation ends. Evaluation
        requires a successful reservation of all logical calls in the trial.

    Raises
    ------
    BackendError
        If the provider, device, scientific identity or prepared state is invalid.
    DriverError
        If estimated or measured persistent data exceed the declared byte limit, or an
        external atom has changed since the run being resumed.
    """
    if type(n_nodes) is not int or n_nodes < 1:
        raise BackendError("TDSE binding requires a positive integer n_nodes")
    if type(defer_plans) is not bool:
        raise BackendError("TDSE defer_plans must be a bool")
    if archive is not None and not isinstance(archive, TDSEArchiveWriter):
        raise BackendError("TDSE archive must be an open TDSEArchiveWriter")
    return _ProviderBinding(
        descriptor,
        execution,
        n_nodes,
        defer_plans=defer_plans,
        archive=archive,
        stop=stop,
        law=law,
        resumed=resumed,
        group_delays=group_delays,
    )


# ------------------------------------------------------------------ haCC model


@dataclass
class _HaccView:
    """The binding's record of the haCC or TDCIS model the worker prepared (SEP 20).

    Attributes
    ----------
    basis : HaccBasis or TDCISBasis
        The model's record.
    outputs : {'full', 'total_current'} or None
        The plans' native output mode; None for a custom mixed-gauge basis before
        its first plan decides it.
    closure_known : bool or None
        Whether the plans carry the escaped-electron closure; None until known.
    preset : mapping or None
        The verified preset's records (its identity, accuracy and domain), or
        None for a custom basis.
    neutral_cache : mapping or None
        The provider's setup-cache record of the helium neutral the latest worker
        prepared (built or loaded, entry key, path and builder), or None without a
        cache or from a provider that keeps none.
    """

    basis: HaccBasis | TDCISBasis
    outputs: str | None
    closure_known: bool | None
    preset: Mapping[str, Any] | None
    neutral_cache: Mapping[str, Any] | None = None

    @classmethod
    def from_reply(
        cls, basis: HaccBasis | TDCISBasis, reply: Mapping[str, Any]
    ) -> "_HaccView":
        """Return the view of the model a ``prepare`` reply describes."""
        return cls(
            basis,
            reply["outputs"],
            reply["closure"],
            reply["preset"],
            reply["neutral_cache"],
        )

    def update(self, reply: Mapping[str, Any]) -> None:
        """Take the output mode, closure and neutral record from a reply's record.

        A restarted worker prepares the model again, so its neutral record replaces
        the last one.
        """
        self.outputs, self.closure_known = reply["outputs"], reply["closure"]
        self.neutral_cache = reply["neutral_cache"]

    @property
    def closure(self) -> bool:
        """Whether the plans carry the escaped-electron closure."""
        return self.closure_known is True

    @property
    def family(self) -> Literal["hacc", "tdcis"]:
        """The model family of the basis, as a descriptor names it."""
        return "hacc" if isinstance(self.basis, HaccBasis) else "tdcis"

    def check_info(
        self,
        raw: _Native,
        *,
        rows: int,
        samples: int,
        spacing: float,
        shadow_order: int = 1,
    ) -> None:
        """Require a result's ``info`` to describe exactly this model."""
        check_info(
            raw.info,
            rows=rows,
            samples=samples,
            spacing=spacing,
            outputs=self.outputs,
            cut_energy=self.basis.cut_energy,
            stepper=basis_stepper(self.basis),
            closure=self.closure,
            preset=self.preset is not None,
            model_match=_matches(raw),
            shadow_order=shadow_order,
        )

    def record(self) -> dict[str, object]:
        """Return the model's provenance for run metadata.

        - Returns: label, preset identity or custom flag, qualification, closure, the
          preset's accuracy and domain, the complement policy and the neutral's
          setup-cache record (the kernel's is in each plan record's ``kernel_cache``).
        """
        preset = self.preset
        names = (
            _TDCIS_PRESET_RECORD
            if isinstance(self.basis, TDCISBasis)
            else _HACC_PRESET_RECORD
        )
        return {
            "label": self.basis.label,
            "basis_identity": self.basis.identity,
            "preset": self.basis.preset,
            "custom": self.basis.preset is None,
            "qualified": self.basis.qualified,
            "closure": self.closure,
            "native_outputs": self.outputs,
            "complement": "not_applicable",
            "preset_record": None
            if preset is None
            else {name: preset[name] for name in names},
            "neutral_cache": self.neutral_cache,
        }


def _returned(reply: object) -> _Native:
    """Return an atomic call's record, typed by the worker's name for it.

    The record's ``record_type`` becomes ``sae.grid_response``, ``hacc.total_current_
    response`` and so on, or ``other:<type>``; the worker's comparison of a haCC
    result's atom, basis and gauge with the model rides beside its fields.
    """
    answer = cast("Mapping[str, Any]", reply)
    raw = answer["raw"]
    if not isinstance(raw, Record):
        # Nothing, or an object without fields, which the worker sends as its repr.
        raise BackendError(f"the TDSE provider returned no result record: {raw!r}")
    raw.computed["provider_type"] = raw.record_type.rpartition(".")[2]
    raw.record_type = answer["kind"]
    raw.computed["model_match"] = answer["model_match"]
    return raw


def _kind(raw: object) -> str:
    """Return a returned record's type name (:func:`_returned`)."""
    return raw.record_type if isinstance(raw, Record) else "other"


def _matches(raw: object) -> bool:
    """Whether the worker found a haCC result's model to be the prepared one."""
    return isinstance(raw, Record) and raw.computed.get("model_match") is True


def _fields_of(value: object) -> dict[str, Any]:
    """Return a returned record's fields."""
    return dict(vars(value))


def _component(shadow: _Native, quantity: str, order: int) -> np.ndarray:
    """Return one shadow component, as the provider's ``component`` returned it.

    The worker evaluated the provider's method (``_pyroraptor``); a component it
    refused raises here as the provider raised it.
    """
    # The worker evaluated every quantity at each order the shadow reports, and the
    # binding asks only for orders it has checked against those labels.
    found = cast("Mapping[str, Any]", shadow.components)[f"{quantity}:{order}"]
    if isinstance(found, Mapping):
        refusal = cast("Mapping[str, str]", found)
        if refusal["type"] == "ValueError":
            raise ValueError(refusal["error"])
        raise RuntimeError(f"{refusal['type']}: {refusal['error']}")
    return cast("np.ndarray", found)


# --------------------------------------------------------------------- binding


class _ProviderBinding:
    """Keep the optional runtime private to the driver and expose only the seam.

    - ``defer_plans``: for haCC and an external atom, build the propagation plans only
      in :meth:`build_plans`.
    - ``law``, ``resumed``: an external atom's (:func:`prepare_binding`).
    """

    def __init__(
        self,
        descriptor: TDSEDescriptor,
        execution: TDSEExecution,
        n_nodes: int,
        *,
        defer_plans: bool = False,
        archive: TDSEArchiveWriter | None = None,
        stop: StopFlag | None = None,
        law: Law | None = None,
        resumed: Mapping[str, object] | None = None,
        group_delays: Mapping[str, object] | None = None,
    ) -> None:
        basis = descriptor.response.basis
        self._atom = basis if isinstance(basis, ExternalAtom) else None
        self._law, self._resumed = law, resumed
        if self._atom is not None:
            check_execution(execution)
        # A law's channel can be neither killed nor polled during a call, so the
        # binding polls between its calls (SEP 64 section 5.6).
        self._polls = self._atom is not None and self._atom.form == "law"
        self._archive = archive
        self._group_delays = group_delays
        # A full archive widens the provider's selection, never the descriptor's,
        # which keeps naming the products the source policy needs (SEP 20, 6.2). An
        # external atom returns one record, whose observables the archive keeps.
        self._native_outputs: str = (
            "full"
            if archive is not None and archive.outputs == "full" and self._atom is None
            else descriptor.outputs
        )
        self._trial: int | None = None
        self._trials_opened = 0
        self._trial_evaluations: list[int] = []
        self._defer_plans = defer_plans
        self._descriptor = descriptor
        self._execution = execution
        self._n_nodes = n_nodes
        self._chunks = _row_chunks(execution, n_nodes)
        self._budget = AtomicCallBudget(execution.max_atomic_calls, len(self._chunks))
        self._stack = ExitStack()
        self._plan_records: dict[str, object] = {}
        self._closed = False
        self._cached: TDSEResult | None = None
        self._cached_fields: Float[np.ndarray, "n_nodes n_to"] | None = None
        self._diagnostic_cache_hits = 0
        self._last_call: dict[str, object] = {}
        self._failures: list[object] = []
        self._hacc: _HaccView | None = None
        self._external: ExternalView | None = None
        self._window: AtomicWindowRecord | None = descriptor.atomic_window
        self._gate = descriptor.source_gate()
        self._samples = _atomic_samples(descriptor)
        self._domain_reasons: dict[str, object] = {}
        self._domain_flags: list[object] = []
        self._continuation_flags: dict[str, object] = {}
        self._norm_rises: deque[float] = deque(
            maxlen=CONTINUATION_NORM_RISE_EVALUATIONS
        )
        self._consistency: object = None
        self._estimate = _estimated_memory(
            descriptor, self._chunks, self._native_outputs
        )
        _admit_memory(
            self._estimate,
            execution.memory_limit,
        )
        self._memory: dict[str, int] = (
            {}
            if archive is None
            else archive.memory_ledger(
                rows=self._chunks[0].rows, samples=descriptor.samples
            )
        )
        # The worker is the binding's from here to close: its stack ends it.
        self._stop = stop
        self._worker = self._open_worker()
        self._stack.callback(self._worker.close)
        try:
            self._build = _build_record(self._worker.identity, execution)
            self._prepare()
            _admit_memory(
                self._memory,
                execution.memory_limit,
            )
        except BaseException as error:
            self._worker.kill()
            self._stack.close()
            raise _preparation_error(error) from error

    def _open_worker(self) -> _Channel:
        """Open the channel the binding's atom is served on."""
        return _open_provider(
            stop=self._stop,
            limit=_frame_limit(self._descriptor, self._chunks),
            **({} if self._atom is None else {"atom": self._atom, "law": self._law}),
        )

    @property
    def native_outputs(self) -> str | None:
        """Return the provider's output selection for this binding's plans.

        - Returns: the descriptor's selection, or ``"full"`` for a full archive; None
          for a custom haCC basis before its first plan decides it.
        """
        if self._hacc is not None:
            return self._hacc.outputs
        return self._native_outputs

    # -- preparation ---------------------------------------------------------------

    def _prepare(self) -> None:
        """Prepare the model and its plans in the worker; admit the measured memory."""
        basis = self._descriptor.response.basis
        reply = cast(
            "Mapping[str, Any]",
            self._worker.request("prepare", self._prepare_request(basis)),
        )
        self._absorb(reply)
        if isinstance(basis, HaccBasis | TDCISBasis):
            self._hacc = _HaccView.from_reply(basis, reply["hacc"])
            self._require_continued_closure()
            if basis.preset is not None:
                self._preset_domain_at_start(self._hacc)
        elif self._atom is not None:
            self._external = ExternalView(
                self._atom,
                reply["external"],
                observables=self._archive is not None
                and self._archive.outputs == "full",
            )
            if self._resumed is not None:
                self._external.resumed = compare_resumed(
                    self._external, self._resumed, self._execution
                )
        if not self._defer_plans:
            self._warn_custom()
        # Include the simultaneously live provider histories, normalized chunks,
        # concatenated result and exact-input diagnostic cache in host admission, and
        # a call's copies on the pipe in each process (SEP 49 section 6.5).
        self._memory["host.result_and_cache_reserve"] = self._estimate[
            "estimate.host_histories"
        ]
        transport = _transport_bytes(
            self._descriptor,
            max(chunk.rows for chunk in self._chunks),
            self._native_outputs,
        )
        self._memory["transport.solprop"] = transport
        self._memory["transport.worker"] = transport

    def _prepare_request(
        self, basis: TDSEBasis | HaccBasis | TDCISBasis | ExternalAtom
    ) -> dict[str, object]:
        """Return the plain records the worker builds the model and plans from."""
        descriptor, execution = self._descriptor, self._execution
        if isinstance(basis, ExternalAtom):
            return {
                "atom": request_record(basis),
                "rows": sorted({chunk.rows for chunk in self._chunks}),
                "samples": self._samples,
                "spacing": float(descriptor.spacing),
                "max_atomic_step": descriptor.max_atomic_step,
                "defer_plans": self._defer_plans,
            }
        return {
            "model": descriptor.model,
            "basis": asdict(basis),
            "rows": sorted({chunk.rows for chunk in self._chunks}),
            "samples": self._samples,
            "spacing": float(descriptor.spacing),
            "max_atomic_step": descriptor.max_atomic_step,
            "shadow_order": descriptor.shadow_order,
            "complement": execution.complement,
            "outputs": self._native_outputs,
            "archive_outputs": "required"
            if self._archive is None
            else self._archive.outputs,
            "initial": (descriptor.initial_l, descriptor.initial_index),
            "growing": descriptor.growing,
            "growth_tolerance": descriptor.growth_tolerance,
            "window_duration": descriptor.window_duration,
            "accept_removed_component": descriptor.accept_removed_component,
            "device": execution.device,
            "hacc_cache": execution.hacc_cache,
            "memory": dict(self._memory),
            "memory_limit": execution.memory_limit,
            "defer_plans": self._defer_plans,
        }

    def _ensure_worker(self) -> None:
        """Start and prepare a fresh worker when the last one failed (SEP 49, 6.5).

        A worker is never used again after a failure; the binding's records, budget
        and archive are its own and carry over. The new worker must report the same
        provider build.
        """
        if self._worker.alive:
            return
        self._worker = self._open_worker()
        self._stack.callback(self._worker.close)
        basis = self._descriptor.response.basis
        try:
            if _build_record(self._worker.identity, self._execution) != self._build:
                raise BackendError(
                    "the TDSE provider's build changed between its workers"
                )
            request = self._prepare_request(basis)
            request["defer_plans"] = not self.plans_built
            self._absorb(
                cast("Mapping[str, Any]", self._worker.request("prepare", request))
            )
        except BaseException as error:
            self._worker.kill()
            raise _preparation_error(error) from error

    def _absorb(self, reply: Mapping[str, Any]) -> None:
        """Take the worker's measured memory and plan records."""
        self._memory.update(cast("Mapping[str, int]", reply["memory"]))
        self._plan_records = dict(cast("Mapping[str, object]", reply["plans"]))
        if self._hacc is not None and reply["hacc"] is not None:
            self._hacc.update(reply["hacc"])
        if self._external is not None and reply["external"] is not None:
            self._external.update(reply["external"])
        if self._atom is None and self._continued and reply["escaped_norm"] is False:
            # A provider from before the escaped norm (SEP 60 section 5); one whose
            # record types do not say is found out at its first record.
            raise BackendError(
                "continuation='escaped_electrons' needs a provider that reports the "
                "escaped norm with its currents, and the installed one does not: "
                "install a Pyroraptor that has it, or use continuation='none'"
            )
        self._require_continued_closure()

    def _require_continued_closure(self) -> None:
        """Refuse a continued source once its basis is known to have no closure.

        The term continues the escaped part of the closed total current (SEP 60
        section 4.2); a mixed gauge whose radius admits no closure has no such part.
        A record's own gauge radius is checked when the response is declared; this
        is the provider's answer for the model it built.
        """
        if (
            self._continued
            and self._hacc is not None
            and self._hacc.closure_known is False
        ):
            raise BackendError(
                "continuation='escaped_electrons' continues the current of the "
                "provider's escaped-electron closure, and this basis has none: use "
                "a mixed gauge with at least three elements inside the gauge "
                "radius, or continuation='none'"
            )

    def _warn_custom(self) -> None:
        """Warn that a custom basis is unqualified, once its plans know the closure."""
        if self._external is not None:
            self._external.warn(stacklevel=5)
            return
        model = self._hacc
        if model is None:
            return
        basis = model.basis
        if basis.preset is not None:
            if not basis.qualified:
                warnings.warn(
                    f"{basis.label} is a provider preset, and the provider's status "
                    "of it is not carried here: its sensitivities are single rungs "
                    "on one field and the route's own checks in a propagation are "
                    "not complete; the run is recorded as unqualified",
                    TDSEUnqualifiedModelWarning,
                    stacklevel=5,
                )
            return
        missing = (
            ""
            if model.closure
            else "; its total current lacks the escaped-electron closure, so the "
            "source uses the in-box first order and a total that omits the "
            "momentum carried out through R0"
        )
        kind = "haCC" if isinstance(basis, HaccBasis) else "TDCIS"
        warnings.warn(
            f"{basis.label} is a custom {kind} basis with no qualified accuracy "
            f"and no preset domain; it is recorded as unqualified{missing}",
            TDSEUnqualifiedModelWarning,
            stacklevel=5,
        )

    @property
    def plans_built(self) -> bool:
        """Return whether the propagation plans exist.

        - Returns: False only for a haCC or external binding prepared with
          ``defer_plans`` before :meth:`build_plans`.
        """
        deferrable = self._hacc is not None or self._external is not None
        return not deferrable or bool(self._plan_records)

    def build_plans(self) -> None:
        """Build and admit a deferred binding's propagation plans.

        Call once, after any consistency diagnostic, whose temporary plan is then
        already closed. A failure closes every resource, as at preparation.
        """
        self._ensure_open()
        if self.plans_built:
            raise BackendError("the TDSE binding's plans are already built")
        try:
            reply = self._worker.request(
                "build_plans",
                {
                    "memory": dict(self._memory),
                    "memory_limit": self._execution.memory_limit,
                },
            )
            self._absorb(cast("Mapping[str, Any]", reply))
            _admit_memory(
                self._memory,
                self._execution.memory_limit,
            )
        except BaseException as error:
            self._worker.kill()
            self.close()
            raise _preparation_error(error) from error
        self._warn_custom()

    def _preset_domain_at_start(self, model: _HaccView) -> None:
        """Flag a preset run's duration or carrier beyond its qualification."""
        preset = model.preset
        assert preset is not None
        configuration = json.loads(self._descriptor.configuration_json)
        lattice = configuration["lattice"]
        duration = lattice["atomic_duration"]
        if duration > preset["window"]:
            self._flag_domain(
                "duration",
                {"atomic_duration": duration, "preset_window": preset["window"]},
                f"the atomic duration {duration:.6g} s exceeds the preset's tested "
                f"window {preset['window']:.6g} s",
            )
        carrier = lattice["reference_wavelength"]
        if not math.isclose(carrier, preset["wavelength"], rel_tol=1e-12):
            self._flag_domain(
                "carrier",
                {
                    "reference_wavelength": carrier,
                    "preset_wavelength": preset["wavelength"],
                },
                f"the reference wavelength {carrier:.6g} m differs from the preset's "
                f"qualifying carrier {preset['wavelength']:.6g} m",
            )

    def _flag_domain(self, reason: str, record: object, message: str) -> None:
        """Record a domain reason and warn once per reason per run."""
        if reason in self._domain_reasons:
            return
        self._domain_reasons[reason] = record
        if self._external is not None:
            assert self._atom is not None
            domain = f"{self._atom.label} outside its declared domain"
        else:
            assert self._hacc is not None
            kind = "qualified" if self._hacc.basis.qualified else "recorded"
            domain = f"{self._hacc.basis.label} preset outside its {kind} domain"
        warnings.warn(
            f"{domain}: {message}; the run proceeds and the record is flagged",
            TDSEDomainWarning,
            stacklevel=4,
        )

    # -- accounting ----------------------------------------------------------------

    @property
    def ledger(self) -> AtomicCallLedger:
        """Return attempted-call accounting, including failed evaluations."""
        return self._budget.snapshot()

    def reserve(self, logical_calls: int) -> None:
        """Reserve every chunk of a complete trial before its first atomic call.

        A successful reservation opens the next optical trial, whose evaluations
        the archive labels with its identifier (SEP 20 section 5.8).
        """
        self._ensure_open()
        self._ensure_plans()
        self._budget.reserve(logical_calls)
        self._trial = self._trials_opened
        self._trials_opened += 1
        self._trial_evaluations = []

    def record_trial(self, *, accepted: bool) -> None:
        """Record the stepper's decision on the latest trial in the archive."""
        if self._trial is None:
            raise BackendError("a TDSE trial outcome needs a reserved trial")
        if self._archive is not None:
            self._archive.record_trial(
                self._trial, accepted=accepted, evaluations=self._trial_evaluations
            )

    def release_reservation(self) -> None:
        """Release unused capacity while retaining every attempted-call charge."""
        self._budget.release_reservation()

    def restore_ledger(self, ledger: AtomicCallLedger) -> None:
        """Restore prior attempts before performing work in a resumed binding."""
        self._ensure_open()
        self._budget.restore(ledger)

    def _ensure_open(self) -> None:
        """Reject use after native resources have been closed."""
        if self._closed:
            raise BackendError("TDSE binding is closed")

    def _ensure_plans(self) -> None:
        """Reject propagation before a deferred binding has built its plans."""
        if not self.plans_built:
            raise BackendError(
                "the TDSE binding's propagation plans are not built; call build_plans"
            )

    # -- evaluation ----------------------------------------------------------------

    def _drive(
        self, fields: Float[np.ndarray, "n_nodes n_to"], chunk: _Chunk
    ) -> Float[np.ndarray, "n_rows n_samples"]:
        """Return the exact float64 field passed to the provider for one chunk.

        - ``fields``: Full-lattice nodal fields in V/m.
        """
        rows = fields[chunk.start : chunk.stop]
        window = self._window
        if window is None:
            return rows
        assert self._gate is not None
        span = slice(window.first, window.last + 1)
        return np.ascontiguousarray(rows[:, span] * self._gate[span])

    @property
    def _continued(self) -> bool:
        """Whether the source continues the escaped electrons (SEP 60)."""
        return self._descriptor.continuation == "escaped_electrons"

    def _escaped(
        self, raw: _Native, rows: int
    ) -> Float[np.ndarray, "n_rows n_samples"] | None:
        """Return a result's escaped norm for a continued source, checked.

        The provider's contract (SEP 60 section 5): per row and on the samples of the
        current, the norm at the first sample less the norm inside the sphere beyond
        which the total current treats the electrons as free, with that sphere's
        radius, which must be the one the basis implies
        (:attr:`solprop.nonlinear.tdse.TDSEGasResponse.escape_radius`). The array is
        returned unchanged; values within
        :data:`ESCAPED_NORM_ALLOWANCE` outside ``[0, 1]`` are admitted and not
        clipped, because the term is linear in them.

        - Returns: the norm on the retained samples, or None for a held source.
        - Raises ``BackendError`` when the provider reports no escaped norm, the
          array is malformed, non-finite or out of range, or the radius is not the
          model's.
        """
        if not self._continued:
            return None
        if self._external is not None:
            # Its own validation has required the norm, its shape and its range. The
            # radius is the declaration's, compared when the atom was opened, and an
            # ionised fraction has none (SEP 64 section 4.3).
            return raw.escaped_norm
        try:
            if self._hacc is None and _kind(raw) == "sae.grid_response":
                # The full SAE record: the norm lost from its box and that radius.
                norm, radius = raw.outside, raw.plasma.radius
            else:
                norm, radius = raw.escaped_norm, raw.escaped_radius
        except AttributeError as error:
            raise BackendError(
                "continuation='escaped_electrons' needs a provider that reports the "
                "escaped norm with its currents; this one does not"
            ) from error
        if (
            not isinstance(norm, np.ndarray)
            or norm.dtype != np.dtype(np.float64)
            or norm.shape != (rows, self._samples)
            or not np.all(np.isfinite(norm))
        ):
            raise BackendError("TDSE escaped norm is malformed or non-finite")
        low, high = float(np.min(norm)), float(np.max(norm))
        if low < -ESCAPED_NORM_ALLOWANCE or high > 1 + ESCAPED_NORM_ALLOWANCE:
            raise BackendError(
                f"TDSE escaped norm spans [{low:.6g}, {high:.6g}], outside [0, 1] by "
                f"more than {ESCAPED_NORM_ALLOWANCE:g}"
            )
        expected = self._descriptor.response.escape_radius
        assert expected is not None  # only an external atom's may be
        if (
            isinstance(radius, bool)
            or not isinstance(radius, float | np.floating)
            or not abs(radius - expected) <= ESCAPE_RADIUS_TOLERANCE * expected
        ):
            raise BackendError(
                f"TDSE escape radius {radius!r} is not the model's, {expected:.9g} m"
            )
        return norm

    def _pad(
        self, values: Float[np.ndarray, "n_rows n_samples"]
    ) -> Float[np.ndarray, "n_rows n_to"]:
        """Place a window's currents on the full lattice with zeros outside."""
        window = self._window
        if window is None:
            return values
        full = np.zeros((values.shape[0], self._descriptor.samples), dtype=values.dtype)
        full[:, window.first : window.last + 1] = values
        return full

    def _pad_valid(self, valid: np.ndarray) -> np.ndarray:
        """Place a window's validity on the full lattice; undriven samples are valid."""
        window = self._window
        if window is None:
            return valid
        # The provider marks a row invalid at and after its first failure, and the
        # padded samples after the window would then read as valid. That cannot hide
        # a failure: a failed outcome raises in _normalize and any invalid sample
        # inside the window raises in TDSEResult, so this array reaches the source
        # only when every driven sample is valid. Outside the window the atom is not
        # driven and its padded current is exactly zero.
        full = np.ones((valid.shape[0], self._descriptor.samples), dtype=bool)
        full[:, window.first : window.last + 1] = valid
        return full

    def evaluate(  # noqa: PLR0912, PLR0915 - one evaluation's complete sequence
        self,
        fields: Float[np.ndarray, "n_nodes n_to"],
        *,
        z: float,
        purpose: TDSEPurpose,
        density: float | None = None,
    ) -> TDSEResult:
        """Evaluate unchanged node fields from the prepared ground state.

        With an archive, the evaluation's input is written before its first
        provider call and each chunk's raw result as soon as it returns, before
        validation; a write failure stops the evaluation before the next provider
        call (SEP 20 section 5.8).

        - ``fields``: finite float64 fields in V/m, shape (n_nodes, n_to).
        - ``z``: finite optical position in m for provenance and failure reports.
        - ``purpose``: reason for the source evaluation; only exact diagnostics may
          reuse data.
        - ``density``: finite nonnegative number density at `z` in m^-3, an archive
          label.
        - Returns: owning, read-only, unscaled microscopic SI currents and shadow
          dipoles.
        """
        self._ensure_open()
        self._ensure_plans()
        identity = waveform_identity(fields)
        if fields.shape != (self._n_nodes, self._descriptor.samples):
            raise BackendError(
                "TDSE fields changed their prepared row count or sample count"
            )
        if not math.isfinite(z) or purpose not in (
            "startup",
            "predictor",
            "corrected",
            "diagnostic",
        ):
            raise BackendError(
                "TDSE evaluation needs a finite z and a declared purpose"
            )
        if density is not None and (
            not isinstance(density, float | int)
            or isinstance(density, bool)
            or not math.isfinite(density)
            or density < 0
        ):
            raise BackendError("TDSE density label must be finite and nonnegative")
        if (
            purpose == "diagnostic"
            and self._cached is not None
            and identity == self._cached.input_identity
            and self._cached_fields is not None
            and np.array_equal(fields, self._cached_fields)
        ):
            self._diagnostic_cache_hits += 1
            return self._cached
        self._ensure_worker()
        archive = self._archive
        if archive is not None:
            archive.ensure_writable()
        drives = [self._drive(fields, chunk) for chunk in self._chunks]
        domain = self._call_domain(fields, drives, z=z, purpose=purpose)
        evaluation = self._archive_begin(
            fields,
            drives,
            labels={
                "trial_id": self._trial,
                "role": _ARCHIVE_ROLES[purpose],
                "purpose": purpose,
                "z": float(z),
                "density": None if density is None else float(density),
                "input_identity": identity,
            },
        )
        try:
            self._budget.begin_evaluation(purpose=purpose)
        except BackendError as error:
            self._archive_failure(evaluation, None, error, "contract")
            raise
        self._last_call = {
            "input_identity": identity,
            "configuration_identity": self._descriptor.identity,
            "z": z,
            "purpose": purpose,
            "input_diagnostics": _input_diagnostics(fields, self._descriptor.spacing),
            "chunks": [],
        }
        if self._window is not None:
            self._last_call["drive_diagnostics"] = _drive_diagnostics(
                np.concatenate(drives, axis=0), self._descriptor.spacing
            )
        if domain is not None:
            self._last_call["domain"] = domain
        results: list[TDSEResult] = []
        chunk_records: list[object] = []
        self._last_call["chunks"] = chunk_records
        for index, (chunk, drive) in enumerate(zip(self._chunks, drives, strict=True)):
            # A failed write raises before this point, so no provider call follows
            # one (SEP 20 section 5.8); the writer refuses any later evaluation.
            self._poll_between_calls(evaluation)
            self._budget.charge(purpose=purpose, z=z)
            raw: _Native = None
            archived: TDSEArchiveError | None = None
            try:
                # Public evaluate always resets every row to the prepared state.
                raw = _returned(
                    self._worker.request(
                        "evaluate", {"rows": chunk.rows, "drive": drive}
                    )
                )
                # Captured as returned, before any validation (SEP 20, 5.8).
                archived = self._archive_result(evaluation, index, raw)
                self._validate_diagnostics(raw, chunk.rows, self._samples)
                chunk_records.append(self._native_record(raw, chunk))
                results.append(self._normalize(raw, chunk, identity))
            except (KeyboardInterrupt, RunTerminated, StopRequested) as stopping:
                # A user's stop during the call: a worker is already killed and a
                # law's channel is closed here, the call stays charged, and it is no
                # provider failure (SEP 49, 6.7).
                self._worker.kill()
                self._budget.release_reservation()
                self._archive_failure(evaluation, index, stopping, "interrupted")
                raise
            except Exception as error:
                # Whatever failed, this worker is not used again (SEP 49, 6.5): the
                # next evaluation starts a fresh one.
                self._worker.kill()
                self._budget.record_failure()
                classification = _classify(error)
                name, detail = _described(error)
                failure = {
                    "z": z,
                    "row_start": chunk.start,
                    "row_stop": chunk.stop,
                    "input_identity": identity,
                    "classification": classification,
                    "error": f"{name}: {detail}",
                    "native": None
                    if raw is None
                    else self._failed_native_record(raw, chunk),
                }
                self._failures.append(_failure_safe(failure))
                self._budget.release_reservation()
                wrapped = BackendError(
                    f"TDSE failure at z={z:.17g} m, "
                    f"rows [{chunk.start}, {chunk.stop}), "
                    f"input={identity}: {detail} [{classification}]"
                )
                _attach_remote(wrapped, error)
                if self._polls and stop_pending(self._stop):
                    wrapped.add_note("a stop of the run was pending when this failed")
                if archived is not None:
                    wrapped.add_note(
                        f"the TDSE archive could not store this result: {archived}"
                    )
                self._archive_failure(
                    evaluation, index, error, classification, note=wrapped
                )
                raise wrapped from error
            if archived is not None:
                self._budget.release_reservation()
                raise archived
            self._poll_between_calls(evaluation)
        result = self._combine(results, identity)
        self._cached = result
        self._cached_fields = np.array(fields, dtype=np.float64, order="C", copy=True)
        self._cached_fields.setflags(write=False)
        continuation = self._continuation_record(fields, result)
        if archive is not None and evaluation is not None:
            try:
                archive.finish_evaluation(
                    evaluation, "returned", continuation=continuation
                )
            except TDSEArchiveError:
                self._budget.release_reservation()
                raise
        if continuation is not None:
            # After the archive: a warning raised as an error leaves a whole record.
            self._flag_continuation(continuation, z)
        return result

    def _poll_between_calls(self, evaluation: int | None) -> None:
        """Take a stop at a law's chunk boundary, abandoning the evaluation.

        Before a chunk nothing of it is charged or started; after one its reply is
        archived and its charge stands (SEP 64 section 5.6).
        """
        if not self._polls:
            return
        try:
            poll_between_calls(self._stop)
        except (KeyboardInterrupt, RunTerminated, StopRequested) as stopping:
            self._worker.kill()
            self._budget.release_reservation()
            self._archive_failure(evaluation, None, stopping, "interrupted")
            raise

    # -- archive -------------------------------------------------------------------

    def _archive_begin(
        self,
        fields: Float[np.ndarray, "n_nodes n_to"],
        drives: list[Float[np.ndarray, "_ n_samples"]],
        *,
        labels: Mapping[str, object],
    ) -> int | None:
        """Write an evaluation's labels and complete input before any provider call.

        - ``fields``: the full-lattice nodal fields, V/m.
        - ``drives``: the exact provider input of each chunk, V/m.
        - Returns: the archive's evaluation identifier, or None without an archive.
        """
        archive = self._archive
        if archive is None:
            return None
        descriptor = self._descriptor
        window = self._window
        origin = float(lattice_times(descriptor.samples, descriptor.spacing)[0])
        identifier = archive.begin_evaluation(
            {
                **labels,
                "configuration_identity": descriptor.identity,
                "basis_identity": descriptor.response.basis.identity,
                "model": descriptor.model,
                "descriptor_outputs": descriptor.outputs,
                "native_outputs": self.native_outputs,
                "archive_outputs": archive.outputs,
                "lattice": "optical",
                "lattice_samples": descriptor.samples,
                "spacing": float(descriptor.spacing),
                "optical_time_origin": origin,
                "window_first": 0 if window is None else window.first,
                "window_last": descriptor.samples - 1
                if window is None
                else window.last,
                "provider_samples": self._samples,
                "provider_time_zero": origin if window is None else window.t_s,
            },
            prewindow=fields,
            drives=[
                (chunk.start, chunk.stop, drive)
                for chunk, drive in zip(self._chunks, drives, strict=True)
            ],
            gate=None if window is None else self._gate,
            binding=self._binding_record(),
        )
        self._trial_evaluations.append(identifier)
        return identifier

    def _binding_record(self) -> dict[str, object]:
        """Return the build, execution, plan and chunk records an archive shares.

        - Returns: provider plan/build and execution configuration.
        """
        record: dict[str, object] = {
            "build": self._build,
            "execution": asdict(self._execution),
            "plans": self._plan_records,
            "chunks": [asdict(chunk) for chunk in self._chunks],
            "hacc": None if self._hacc is None else self._hacc.record(),
        }
        if self._external is not None:
            record["external"] = self._external.record()
        return record

    def _archive_result(
        self, evaluation: int | None, index: int, raw: _Native
    ) -> TDSEArchiveError | None:
        """Store one returned record, returning a failure instead of raising it.

        The binding's own validation runs next either way: a contract failure of
        the same result is then the primary error, and the archive failure a note.

        - ``evaluation``: the archive's evaluation, or None without an archive.
        - Returns: the write failure, if any.
        """
        archive = self._archive
        if archive is None or evaluation is None:
            return None
        outputs = self.native_outputs
        assert outputs is not None
        if self._external is None:
            schema = record_serializer(
                self._descriptor.model, outputs, escaped=self._continued
            )
        else:
            shape = (self._chunks[index].rows, self._samples)
            raw, schema = self._external.archived(raw, shape)
        try:
            archive.write_result(evaluation, index, raw, schema)
        except TDSEArchiveError as error:
            return error
        return None

    def _archive_failure(
        self,
        evaluation: int | None,
        index: int | None,
        error: BaseException,
        classification: str,
        *,
        note: BaseException | None = None,
    ) -> None:
        """Record an evaluation's exception, keeping the caller's error primary.

        - ``evaluation``: the archive's evaluation, or None without an archive.
        - ``note``: the error the caller raises, which gains a note if recording fails.
        """
        archive = self._archive
        if archive is None or evaluation is None:
            return
        try:
            archive.write_failure(
                evaluation, chunk=index, error=error, classification=classification
            )
            archive.finish_evaluation(evaluation, "raised")
        except TDSEArchiveError as failure:
            (error if note is None else note).add_note(
                f"the TDSE archive could not record this failure: {failure}"
            )

    def _call_domain(
        self,
        fields: Float[np.ndarray, "n_nodes n_to"],
        drives: list[Float[np.ndarray, "_ n_samples"]],
        *,
        z: float,
        purpose: TDSEPurpose,
    ) -> dict[str, object] | None:
        """Flag a call whose peak input intensity exceeds its model's bound.

        A preset's own bound, or the one an external atom declares.

        The peaks before and after the drive taper are both recorded, and the flag
        uses the larger, so the gate cannot conceal a field above the bound.

        - ``fields``: Full-lattice nodal fields in V/m.
        - ``z``: optical position in m.
        - Returns: the call's domain record, or None for a model without a bound.
        """
        model = self._hacc
        basis = None if model is None else model.basis
        if self._atom is not None and self._atom.max_peak_intensity is not None:
            bound, flag = self._atom.max_peak_intensity, "outside_declared_domain"
        elif model is not None and model.preset is not None:
            bound = float(model.preset["max_peak_intensity"])
            flag = "outside_preset_domain"
        else:
            return None
        before = _peak_intensity(fields)
        after = _peak_intensity(np.concatenate(drives, axis=0))
        outside = max(before) > bound
        record: dict[str, object] = {
            "peak_intensity_w_per_m2": before,
            "driven_peak_intensity_w_per_m2": after,
            "max_peak_intensity_w_per_m2": bound,
            flag: outside,
        }
        if outside:
            self._domain_flags.append({"z": z, "purpose": purpose, **record})
            self._flag_domain(
                "intensity",
                {"max_peak_intensity_w_per_m2": bound},
                f"a call's peak input intensity {max(before):.6g} W/m^2 exceeds "
                f"{bound:.6g} W/m^2"
                + (
                    f" ({_FAST_LIMIT}; compare the strongest planes with the "
                    "standard variant)"
                    if isinstance(basis, HaccBasis) and basis.variant == "fast"
                    else ""
                ),
            )
        return record

    def _bound(self, raw: _Native) -> _Native:
        """Return a result's neglected-current bound, wherever its record keeps it.

        - Returns: the bound array, or None for a haCC model without the closure.
        """
        if self._hacc is None and _kind(raw) == "sae.grid_response":
            return raw.plasma.neglected_current_bound
        return raw.neglected_current_bound

    def _failed_native_record(self, raw: _Native, chunk: _Chunk) -> object:
        """Retain diagnostic facts even when the native result is malformed."""
        if self._external is not None:
            return {
                "row_start": chunk.start,
                "row_stop": chunk.stop,
                "shapes": {
                    name: list(value.shape)
                    for name, value in _fields_of(raw).items()
                    if isinstance(value, np.ndarray)
                },
            }
        try:
            return _failure_safe(
                {
                    "row_start": chunk.start,
                    "row_stop": chunk.stop,
                    "monitors": raw.monitors,
                    "outcomes": raw.outcomes,
                    "valid": raw.valid,
                    "neglected_current_bound": self._bound(raw),
                }
            )
        except (AttributeError, TypeError, ValueError) as error:
            name = raw.computed["provider_type"] if isinstance(raw, Record) else "None"
            return {"unreadable_native_record": name, "error": str(error)}

    def _validate_diagnostics(self, raw: _Native, rows: int, samples: int) -> None:
        """Reject malformed diagnostics before reducing or labelling row arrays."""
        if self._external is not None:
            self._external.validate(raw, rows, samples)
            return
        if self._hacc is not None and (
            not isinstance(raw.total_current, np.ndarray)
            or raw.total_current.shape != (rows, samples)
            or not np.all(np.isfinite(raw.total_current))
        ):
            raise BackendError("haCC total current is malformed or non-finite")
        bound = self._bound(raw)
        absent_admitted = self._hacc is not None and not self._hacc.closure
        if bound is None and absent_admitted:
            if self._continued:
                # Refused when the plans were built (``_require_continued_closure``);
                # a record without the closure must not reach the term either.
                raise BackendError(
                    "continuation='escaped_electrons' needs the escaped-electron "
                    "closure, which this result's plans do not carry"
                )
        elif (
            not isinstance(bound, np.ndarray)
            or bound.dtype != np.dtype(np.float64)
            or bound.shape != (rows, samples)
            or not np.all(np.isfinite(bound))
            or np.any(bound < 0)
        ):
            raise BackendError("TDSE neglected-current bounds are malformed")
        # The haCC monitors carry a bool non_finite flag beside float64 norms and
        # the int64 step index (SEP 20, C4).
        kinds = {"monitored_step": np.int64, "non_finite": np.bool_}
        for name, vector in _fields_of(raw.monitors).items():
            if vector is None:
                continue
            dtype = np.dtype(kinds.get(name, np.float64))
            if (
                not isinstance(vector, np.ndarray)
                or vector.dtype != dtype
                or vector.shape != (rows,)
                or (dtype == np.float64 and not np.all(np.isfinite(vector)))
            ):
                raise BackendError(f"TDSE row monitor {name!r} is malformed")

    def _native_record(self, raw: _Native, chunk: _Chunk) -> object:
        """Summarise validated native diagnostics with their original row positions.

        - ``raw``: public result whose diagnostic shapes and finiteness were validated.
        - Returns: Per-row monitors, outcomes, validity and maximum current bounds. A
          haCC record adds the bound's maximum relative to the row's peak total current,
          ``None`` with ``zero_reference`` for a zero-current row; the bound is a
          diagnostic and never compared with a threshold.
        """
        if self._external is not None:
            return self._external.summary(raw, chunk.start, chunk.stop)
        bound = self._bound(raw)
        record: dict[str, object] = {
            "row_start": chunk.start,
            "row_stop": chunk.stop,
            "monitors": raw.monitors,
            "outcomes": raw.outcomes,
            "valid": np.all(raw.valid, axis=1),
            "neglected_current_bound_max": None
            if bound is None
            else np.max(bound, axis=1),
        }
        if self._continued:
            # The bound at the window's last sample, beside the held norm (SEP 60).
            # A continued source has the closure (``_validate_diagnostics``), so its
            # bound is never absent.
            assert bound is not None
            record["neglected_current_bound_at_end"] = bound[:, -1]
        if self._hacc is not None:
            peaks = np.max(np.abs(raw.total_current), axis=1)
            maxima = None if bound is None else np.max(bound, axis=1)
            record["neglected_current_bound"] = (
                None
                if maxima is None
                else [
                    {
                        "relative_to_peak": None if peak == 0 else float(top / peak),
                        "zero_reference": bool(peak == 0),
                    }
                    for top, peak in zip(maxima, peaks, strict=True)
                ]
            )
        return record

    def _hacc_currents(
        self, raw: _Native, rows: int, samples: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """Validate a haCC or TDCIS result and return its currents.

        - ``raw``: ``hacc.TotalCurrentResponse`` or ``hacc.GridResponse``.
        - Returns: ``j_tot``, ``j_1`` and, for a cubic replacement, ``j_3`` of the
          closed total (None otherwise), on the retained samples, C m/s per atom.
        """
        model = self._hacc
        assert model is not None
        order = self._descriptor.shadow_order
        orders = (1,) if order == 1 else (1, 3)
        model.check_info(
            raw,
            rows=rows,
            samples=samples,
            spacing=float(self._descriptor.spacing),
            shadow_order=order,
        )
        if model.outputs == "total_current":
            if _kind(raw) != "hacc.total_current_response":
                raise BackendError(
                    "TDSE compact contract returned a different result type"
                )
            if raw.shadow_orders != orders or raw.shadow_total_current is None:
                raise BackendError(
                    "TDSE compact response has incorrect shadow-order labels"
                )
            if raw.shadow_total_current.shape != (rows, len(orders), samples):
                raise BackendError(
                    "TDSE compact response has incorrect shadow array extents"
                )
            shadows = raw.shadow_total_current
            return (
                raw.total_current,
                shadows[:, 0, :],
                shadows[:, 1, :] if order == 3 else None,
            )
        if _kind(raw) != "hacc.grid_response" or raw.shadow is None:
            raise BackendError("haCC full output requires a response with shadows")
        if raw.shadow.orders != orders:
            raise BackendError("TDSE full response has incorrect shadow-order labels")
        # With the closure the total's order one is returned; without it the
        # in-box order one is the first order of the field-impulse total, whose
        # added term is at least third order (SEP 20, 4.3).
        first = _component(
            raw.shadow, "total_current" if model.closure else "current", 1
        )
        # Order three is the closed total's: the worker builds no order-three plan
        # without the closure (``_pyroraptor``).
        third = _component(raw.shadow, "total_current", 3) if order == 3 else None
        return raw.total_current, first, third

    def _sae_currents(
        self, raw: _Native, chunk: _Chunk
    ) -> tuple[
        np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, tuple[int, ...]
    ]:
        """Validate an SAE result and return its currents and shadow products.

        - ``raw``: SAE ``GridResponse`` or ``TotalCurrentResponse``.
        - Returns: total and first-order currents, the optional third-order current and
          dipole, and the order labels, on the retained samples.
        """
        descriptor = self._descriptor
        expected_orders = (1,) if descriptor.shadow_order == 1 else (1, 3)
        info = raw.info
        if (
            info.rows != chunk.rows
            or info.samples != self._samples
            or info.spacing != descriptor.spacing
            or info.shadow_order != descriptor.shadow_order
            or info.outputs != self._native_outputs
        ):
            raise BackendError(
                "TDSE result metadata disagree with the prepared contract"
            )
        if self._native_outputs == "full":
            if _kind(raw) != "sae.grid_response" or raw.shadow is None:
                raise BackendError(
                    "TDSE shadow model requires a full response with shadow products"
                )
            orders = raw.shadow.orders
            if orders != expected_orders:
                raise BackendError(
                    "TDSE full response has incorrect shadow-order labels"
                )
            # A full archive reads the same total and shadow currents from the full
            # record; only a descriptor that needs it takes the third-order dipole.
            return (
                raw.plasma.total_current,
                _component(raw.shadow, "total_current", 1),
                _component(raw.shadow, "total_current", 3) if 3 in orders else None,
                _component(raw.shadow, "charge_dipole", 3)
                if descriptor.outputs == "full"
                else None,
                orders,
            )
        if _kind(raw) != "sae.total_current_response":
            raise BackendError("TDSE compact contract returned a different result type")
        orders = raw.shadow_orders
        if orders != expected_orders or raw.shadow_total_current is None:
            raise BackendError(
                "TDSE compact response has incorrect shadow-order labels"
            )
        if raw.shadow_total_current.shape != (chunk.rows, len(orders), self._samples):
            raise BackendError(
                "TDSE compact response has incorrect shadow array extents"
            )
        third = raw.shadow_total_current[:, orders.index(3), :] if 3 in orders else None
        return (
            raw.total_current,
            raw.shadow_total_current[:, orders.index(1), :],
            third,
            None,
            orders,
        )

    def _normalize(self, raw: _Native, chunk: _Chunk, identity: str) -> TDSEResult:
        """Validate native labels and copy one chunk into the host seam result."""
        descriptor = self._descriptor
        if self._external is not None:
            total, first = raw.total_current, raw.first_order_current
            third = dipole = None
            orders: tuple[int, ...] = (1,)
            # Its rows were validated whole: one that failed has raised already.
            outcomes = [{"failure": None} for _ in range(chunk.rows)]
        else:
            if self._hacc is not None:
                total, first, third = self._hacc_currents(
                    raw, chunk.rows, self._samples
                )
                dipole = None
                orders = (1,) if third is None else (1, 3)
            else:
                total, first, third, dipole, orders = self._sae_currents(raw, chunk)
            if len(raw.outcomes) != chunk.rows or any(
                not outcome.ok for outcome in raw.outcomes
            ):
                raise BackendError("TDSE provider reported a failed atomic row")
            outcomes = [_fields_of(outcome) for outcome in raw.outcomes]
        if total.shape != (chunk.rows, self._samples):
            raise BackendError("TDSE provider returned incorrect current extents")
        escaped = self._escaped(raw, chunk.rows)
        # An SAE window admits tdse_native only, so its third-order products are
        # never padded: the dipole of tdse_shadow has no window. A TDCIS cubic
        # replacement's third-order current is padded as the other currents are.
        return TDSEResult(
            self._pad(total),
            self._pad(first),
            input_identity=identity,
            configuration_identity=descriptor.identity,
            valid=self._pad_valid(raw.valid),
            shadow_orders=orders,
            third_order_current=None if third is None else self._pad(third),
            third_order_dipole=dipole,
            escaped_norm=None if escaped is None else self._pad(escaped),
            monitors_json=_encoded(self._native_record(raw, chunk)),
            outcomes_json=_encoded(
                [
                    {"row": chunk.start + index, **outcome}
                    for index, outcome in enumerate(outcomes)
                ]
            ),
        )

    def _combined_norm(
        self, results: list[TDSEResult]
    ) -> Float[np.ndarray, "n_nodes n_to"] | None:
        """Concatenate the chunks' escaped norms, for a continued source."""
        if not self._continued:
            return None
        norms = [result.escaped_norm for result in results]
        assert all(value is not None for value in norms)
        return np.concatenate([value for value in norms if value is not None], axis=0)

    def _continuation_record(
        self, fields: Float[np.ndarray, "n_nodes n_to"], result: TDSEResult
    ) -> dict[str, object] | None:
        """Return an evaluation's per-node continuation record for the archive.

        - Returns: :func:`solprop.translate.tdse_source.continuation_node_record`
          with the provider's neglected-current bound at the window's last sample,
          or None for a held source. An external atom reports no bound, and its
          entry is None.
        """
        if not self._continued:
            return None
        assert result.escaped_norm is not None
        record = continuation_node_record(fields, result.escaped_norm, self._descriptor)
        if self._external is not None:
            record["neglected_current_bound_at_window_end"] = None
            return record
        chunks = json.loads(result.monitors_json)["chunks"]
        record["neglected_current_bound_at_window_end"] = [
            value
            for chunk in chunks
            for value in chunk["neglected_current_bound_at_end"]
        ]
        return record

    def _flag_continuation(self, record: Mapping[str, object], z: float) -> None:
        """Warn once per diagnostic when a window ends too early for the term.

        SEP 60 (Q4), over the nodes that carry the term: those whose ``n(t_w)`` is
        at least :data:`CONTINUATION_NODE_SHARE` of the evaluation's largest and at
        least :data:`CONTINUATION_NORM_FLOOR`.

        * ``D_2``: the largest over those nodes, against
          :data:`CONTINUATION_LATE_FIELD_LIMIT`, at every evaluation.
        * ``D_1``: its mean over those nodes weighted by ``n(t_w)``, which is the
          share of their summed norm that arrived through the taper, and then the
          mean of that over the last :data:`CONTINUATION_NORM_RISE_EVALUATIONS`
          evaluations, against :data:`CONTINUATION_NORM_RISE_LIMIT`. It is not
          judged before the binding has made that many, and an evaluation in which
          no node carries the term is not one of them.

        The first evaluation of this binding to exceed a limit is recorded in the
        metadata and warned of; later ones are not. A resumed run has a new binding:
        it starts the mean again and warns again.
        """
        norms = cast("list[float]", record["norm_at_window_end"])
        floor = max(CONTINUATION_NODE_SHARE * max(norms), CONTINUATION_NORM_FLOOR)
        kept = [node for node, norm in enumerate(norms) if norm >= floor]
        if not kept:
            return
        # A kept node's norm is positive, so its D_1 is a number.
        rises = cast("list[float]", record["norm_rise"])
        self._norm_rises.append(
            math.fsum(rises[node] * norms[node] for node in kept)
            / math.fsum(norms[node] for node in kept)
        )
        held = len(self._norm_rises)
        if held == CONTINUATION_NORM_RISE_EVALUATIONS:
            self._warn_continuation(
                "norm_rise",
                math.fsum(self._norm_rises) / held,
                CONTINUATION_NORM_RISE_LIMIT,
                f"over the last {held} atomic evaluations {{value:.3g}} of the "
                "escaped norm at the atomic window's end arrived through its "
                "trailing taper: the atom was still ionising when the window ended",
                z,
            )
        peaks = cast("list[float | None]", record["late_field_peak"])
        self._warn_continuation(
            "late_field_peak",
            max(
                (peak for node in kept if (peak := peaks[node]) is not None),
                default=0.0,
            ),
            CONTINUATION_LATE_FIELD_LIMIT,
            "the field after the atomic window's plateau reaches {value:.3g} of "
            "its largest value on the plateau: the window ends inside the pulse",
            z,
        )

    def _warn_continuation(
        self, name: str, value: float, limit: float, text: str, z: float
    ) -> None:
        """Record and warn of a diagnostic's first value over its limit."""
        if name in self._continuation_flags or value <= limit:
            return
        self._continuation_flags[name] = {"value": value, "limit": limit, "z": z}
        warnings.warn(
            f"{text.format(value=value)} (z={z:.6g} m, limit {limit:g}). A "
            "continued source omits what is freed after the window; "
            "lengthen TDSEAtomicWindow(duration=...), on a time grid wide "
            "enough to hold the longer window",
            TDSEContinuationWarning,
            stacklevel=4,
        )

    def _combine(self, results: list[TDSEResult], identity: str) -> TDSEResult:
        """Concatenate normalized chunks in the original radial row order."""
        third = None
        dipole = None
        if self._descriptor.shadow_order == 3:
            currents = [result.third_order_current for result in results]
            assert all(value is not None for value in currents)
            third = np.concatenate(
                [value for value in currents if value is not None], axis=0
            )
        if self._descriptor.outputs == "full":
            dipoles = [result.third_order_dipole for result in results]
            assert all(value is not None for value in dipoles)
            dipole = np.concatenate(
                [value for value in dipoles if value is not None], axis=0
            )
        return TDSEResult(
            np.concatenate([result.total_current for result in results], axis=0),
            np.concatenate([result.first_order_current for result in results], axis=0),
            input_identity=identity,
            configuration_identity=self._descriptor.identity,
            valid=np.concatenate([result.valid for result in results], axis=0),
            shadow_orders=results[0].shadow_orders,
            third_order_current=third,
            third_order_dipole=dipole,
            escaped_norm=self._combined_norm(results),
            monitors_json=_encoded(
                {"chunks": [json.loads(result.monitors_json) for result in results]}
            ),
            outcomes_json=_encoded(
                [
                    outcome
                    for result in results
                    for outcome in json.loads(result.outcomes_json)
                ]
            ),
        )

    # -- the haCC consistency diagnostic --------------------------------------------

    def diagnostic_currents(
        self, field: Float[np.ndarray, "1 n_samples"], spacing: float
    ) -> tuple[Float[np.ndarray, " n_samples"], Float[np.ndarray, " n_samples"]]:
        """Evaluate one diagnostic row on the run's open haCC model (SEP 20, 4.9).

        A temporary one-row plan on the protocol lattice is built, admitted with the
        propagation plans against the memory limit, charged as one ``diagnostic``
        call to this binding's ledger and closed again.

        - ``field``: finite float64 field in V/m, shape ``(1, n_samples)``, at ``m *
          spacing``.
        - ``spacing``: positive protocol spacing in s.
        - Returns: ``j_tot`` and ``j_1`` in C m/s per atom on the protocol samples.
        """
        total, first = self.diagnostic_rows((field,), spacing)[0]
        return total[0], first[0]

    def diagnostic_rows(
        self, fields: Sequence[Float[np.ndarray, "_ n_samples"]], spacing: float
    ) -> list[
        tuple[Float[np.ndarray, "_ n_samples"], Float[np.ndarray, "_ n_samples"]]
    ]:
        """Evaluate several diagnostic calls on the run's open model.

        Their charges are reserved together before the first call. A haCC model takes
        one-row calls only.

        - ``fields``: the field of each call in V/m, at the spacing `spacing` in s.
        - Returns: ``j_tot`` and ``j_1`` of each call in C m/s per atom.
        """
        return _diagnostic(self._diagnostic_context(), fields, float(spacing))

    def kerr_coefficient(self, wavelength: float) -> dict[str, object]:
        """Measure the open model's Kerr coefficient at one wavelength (SEP 56).

        One provider call by the provider's own protocol, charged as one
        ``diagnostic`` call to this binding's ledger and not archived.

        - ``wavelength``: carrier of the protocol pulse in m.
        - Returns: ``gamma_au``, ``alpha_au``, ``residual`` and ``protocol``.
        """
        return _kerr_measurement(self._diagnostic_context(), float(wavelength))

    def _diagnostic_context(self) -> "_DiagnosticContext":
        """Return what a charged diagnostic call on the open haCC model needs."""
        self._ensure_open()
        model = self._hacc if self._external is None else self._external
        if model is None:
            raise BackendError("the consistency diagnostic needs a haCC binding")
        self._ensure_worker()
        return _DiagnosticContext(
            model,
            self._budget,
            self._failures,
            self._worker,
            self._memory,
            self._execution.memory_limit,
            archive=self._archive,
            labels={
                "configuration_identity": self._descriptor.identity,
                "binding": self._binding_record(),
            },
            polls=self._polls,
            stop=self._stop,
        )

    @property
    def digests(self) -> Mapping[str, object]:
        """The digests observed of an external atom's code; empty for another model."""
        return {} if self._external is None else self._external.digests

    def record_consistency(self, record: Mapping[str, object]) -> None:
        """Attach the run's consistency provenance to the binding's metadata."""
        self._consistency = dict(record)

    # -- metadata ------------------------------------------------------------------

    def metadata(self) -> Mapping[str, object]:
        """Return independent JSON-compatible build, setup and call diagnostics."""
        record: dict[str, object] = {
            "configuration_identity": self._descriptor.identity,
            "configuration": json.loads(self._descriptor.configuration_json),
            "execution": asdict(self._execution),
            "build": self._build,
            "plans": self._plan_records,
            "chunks": [asdict(chunk) for chunk in self._chunks],
            "ledger": asdict(self.ledger),
            "memory_estimate_bytes": self._estimate,
            "memory_bytes": self._memory,
            "diagnostic_cache_hits": self._diagnostic_cache_hits,
            "last_call": self._last_call,
            "failures": self._failures,
            "closed": self._closed,
        }
        if self._window is not None:
            record["atomic_window"] = self._window.to_json()
        if self._group_delays is not None:
            record["group_delays"] = dict(self._group_delays)
        if self._continued:
            held = len(self._norm_rises)
            record["continuation"] = {
                "flags": self._continuation_flags,
                "norm_rise": {
                    "mean": math.fsum(self._norm_rises) / held if held else None,
                    "evaluations": held,
                },
            }
        if self._hacc is not None:
            record["model"] = self._hacc.family
            record["hacc"] = self._hacc.record()
            record["domain"] = {
                "reasons": self._domain_reasons,
                "flagged_calls": self._domain_flags,
            }
            record["consistency"] = self._consistency
        if self._external is not None:
            record["model"] = self._external.family
            record["external"] = self._external.record()
            record["domain"] = {
                "reasons": self._domain_reasons,
                "flagged_calls": self._domain_flags,
            }
            record["consistency"] = self._consistency
        if self._archive is not None:
            record["archive"] = {
                **self._archive.reference(),
                "native_outputs": self.native_outputs,
                "trials": self._trials_opened,
            }
        return cast("dict[str, object]", _failure_safe(record))

    def memory_ledger(self) -> Mapping[str, int]:
        """Return native storage counted once and the admitted host-result reserve.

        - Returns: named atomic allocations in bytes, excluding separately owned optics.
        """
        return dict(self._memory)

    def close(self) -> None:
        """End the worker, which closes the plans before the setup, keeping records.

        Metadata and attempted-call counts survive; so does a worker already killed.
        """
        if not self._closed:
            self._budget.release_reservation()
            self._stack.close()
            self._cached = None
            self._cached_fields = None
            self._closed = True


@dataclass(frozen=True)
class _DiagnosticContext:
    """Collect what the charged diagnostic calls of a consistency check need.

    Attributes
    ----------
    model : _HaccView or ExternalView
        The open prepared model's record.
    budget : AtomicCallBudget
        Ledger the call is charged to, as ``diagnostic``.
    failures : list
        Failure records the call appends to.
    worker : _Channel
        The worker holding the model.
    memory : mapping
        Memory already held, in bytes.
    limit : int or None
        Memory limit in bytes.
    archive : TDSEArchiveWriter or None
        Archive session receiving the call, or None.
    labels : mapping
        The run's identities for the archive record: configuration identity (None
        for a standalone check) and the build and execution records.
    polls : bool
        Whether a stop is polled between calls: a law's channel cannot.
    stop : StopFlag or None
        The flag polled then.
    """

    model: _HaccView | ExternalView
    budget: AtomicCallBudget
    failures: list[object]
    worker: _Channel
    memory: Mapping[str, int]
    limit: int | None
    archive: TDSEArchiveWriter | None = None
    labels: Mapping[str, object] = dataclasses.field(default_factory=dict)
    polls: bool = False
    stop: StopFlag | None = None


def _diagnostic(
    context: _DiagnosticContext,
    fields: Sequence[Float[np.ndarray, "_ n_samples"]],
    spacing: float,
) -> list[tuple[Float[np.ndarray, "_ n_samples"], Float[np.ndarray, "_ n_samples"]]]:
    """Run a consistency check's charged calls on temporary plans in the worker.

    Every call is reserved before the first is made. A haCC model has one one-row
    plan; an external atom one for each row count.

    - ``fields``: finite float64 field of each call in V/m, on one lattice.
    - ``spacing``: protocol spacing in s.
    - Returns: owning ``j_tot`` and ``j_1`` of each call in C m/s.
    """
    model, budget, worker = context.model, context.budget, context.worker
    external = isinstance(model, ExternalView)
    for field in fields:
        if (
            not isinstance(field, np.ndarray)
            or field.dtype != np.dtype(np.float64)
            or field.ndim != 2
            or (field.shape[0] != 1 and not external)
            or field.shape[1] < 4
            or not np.all(np.isfinite(field))
        ):
            raise BackendError(
                "the consistency field must be finite float64 (1, samples)"
            )
    samples = int(fields[0].shape[1])
    request: dict[str, object] = {"samples": samples, "spacing": spacing}
    if external:
        request["rows"] = sorted({int(field.shape[0]) for field in fields})
    try:
        prepared = cast("Mapping[str, Any]", worker.request("diagnostic_plan", request))
    except RemoteError as error:
        raise _local_error(error, "TDSE diagnostic preparation failed") from error
    try:
        if not isinstance(model, ExternalView):
            model.update(prepared["hacc"])
        extra = cast("Mapping[str, int]", prepared["memory"])
        # The temporary plan overlaps the propagation plans: admit their sum.
        _admit_memory(
            {**context.memory, **extra, "diagnostic.host": 8 * 20 * samples},
            context.limit,
        )
        budget.reserve(len(fields), calls=1)
        try:
            results = [_diagnostic_call(context, field, spacing) for field in fields]
        finally:
            budget.release_reservation()
    finally:
        # A failed or cancelled call has ended the worker already, which then refuses
        # the close at once as not running: nothing is left to close.
        with contextlib.suppress(RemoteError, WorkerError):
            worker.request("diagnostic_close", {})
    return [
        (
            np.array(total, dtype=np.float64, copy=True),
            np.array(first, dtype=np.float64, copy=True),
        )
        for total, first in results
    ]


def _diagnostic_call(
    context: _DiagnosticContext,
    field: Float[np.ndarray, "_ n_samples"],
    spacing: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Make, archive and validate one of the check's charged atomic calls."""
    model, budget = context.model, context.budget
    rows, samples = int(field.shape[0]), int(field.shape[1])
    drive = np.ascontiguousarray(field)
    evaluation = _diagnostic_archive_begin(context, drive, spacing)
    _diagnostic_poll(context, evaluation)
    budget.begin_evaluation(purpose="diagnostic", calls=1)
    budget.charge(purpose="diagnostic")
    archived: TDSEArchiveError | None = None
    try:
        raw = _returned(context.worker.request("diagnostic_evaluate", {"drive": drive}))
        archived = _diagnostic_archive_result(context, evaluation, raw, (rows, samples))
        if isinstance(model, ExternalView):
            model.validate(raw, rows, samples)
            total, first = raw.total_current, raw.first_order_current
        else:
            binding_view = _DiagnosticView(model, spacing)
            binding_view.validate(raw, samples)
            total, first = binding_view.currents(raw, samples)
    except (KeyboardInterrupt, RunTerminated, StopRequested) as stopping:
        context.worker.kill()
        _diagnostic_archive_failure(
            context, evaluation, stopping, "interrupted", stopping
        )
        raise
    except Exception as error:
        context.worker.kill()
        budget.record_failure()
        kind = _classify(error)
        name, detail = _described(error)
        context.failures.append(
            _failure_safe(
                {
                    "purpose": "diagnostic",
                    "classification": kind,
                    "error": f"{name}: {detail}",
                }
            )
        )
        wrapped = BackendError(f"TDSE consistency diagnostic failed: {detail} [{kind}]")
        _attach_remote(wrapped, error)
        if context.polls and stop_pending(context.stop):
            wrapped.add_note("a stop of the run was pending when this failed")
        if archived is not None:
            wrapped.add_note(
                f"the TDSE archive could not store this result: {archived}"
            )
        _diagnostic_archive_failure(context, evaluation, error, kind, wrapped)
        raise wrapped from error
    if archived is not None:
        raise archived
    _diagnostic_poll(context, evaluation)
    if context.archive is not None and evaluation is not None:
        context.archive.finish_evaluation(evaluation, "returned")
    return total, first


def _diagnostic_poll(context: _DiagnosticContext, evaluation: int | None) -> None:
    """Take a stop before or after one of a law's diagnostic calls."""
    if not context.polls:
        return
    try:
        poll_between_calls(context.stop)
    except (KeyboardInterrupt, RunTerminated, StopRequested) as stopping:
        context.worker.kill()
        _diagnostic_archive_failure(
            context, evaluation, stopping, "interrupted", stopping
        )
        raise


def _kerr_measurement(
    context: _DiagnosticContext, wavelength: float
) -> dict[str, object]:
    """Make the one charged provider call that measures the model's Kerr coefficient.

    The call is charged as one ``diagnostic`` call and a failure is recorded as the
    consistency diagnostic's is. It is not written to the response archive: it has no
    drive of solprop's and returns no response record. Its numbers are kept in the
    run's consistency record. Its memory is not admitted against the limit: the
    provider marches the orders on a reduced record of its own making, whose size
    it does not report, and which is small beside the prepared model.

    - ``wavelength``: carrier of the provider's protocol pulse in m.
    - Returns: ``gamma_au``, ``alpha_au`` and ``residual`` as floats and the
      provider's ``protocol`` as a JSON-compatible mapping.
    """
    budget = context.budget
    budget.reserve(1, calls=1)
    try:
        budget.begin_evaluation(purpose="diagnostic", calls=1)
        budget.charge(purpose="diagnostic")
        try:
            reply = context.worker.request(
                "kerr_coefficient", {"wavelength": wavelength}
            )
            return _kerr_record(reply)
        except KeyboardInterrupt, RunTerminated, StopRequested:
            raise
        except Exception as error:
            context.worker.kill()
            budget.record_failure()
            kind = _classify(error)
            name, detail = _described(error)
            context.failures.append(
                _failure_safe(
                    {
                        "purpose": "diagnostic",
                        "classification": kind,
                        "error": f"{name}: {detail}",
                    }
                )
            )
            wrapped = BackendError(
                f"TDSE Kerr coefficient measurement failed: {detail} [{kind}]"
            )
            _attach_remote(wrapped, error)
            raise wrapped from error
    finally:
        budget.release_reservation()


def _kerr_record(reply: object) -> dict[str, object]:
    """Validate a provider's Kerr coefficient record and return it as plain data."""
    if not isinstance(reply, Mapping):
        raise BackendError(
            f"the TDSE provider's Kerr coefficient is malformed: {reply!r}"
        )
    numbers: list[float] = []
    for name in ("gamma_au", "alpha_au", "residual"):
        value = reply.get(name)
        if (
            isinstance(value, bool)
            or not isinstance(value, float)
            or not math.isfinite(value)
        ):
            raise BackendError(
                f"the TDSE provider's Kerr coefficient has no finite {name}: {value!r}"
            )
        numbers.append(float(value))
    gamma, alpha, residual = numbers
    if residual < 0:
        raise BackendError(
            "the TDSE provider's Kerr coefficient needs a residual of zero or "
            f"more: {residual!r}"
        )
    protocol = reply.get("protocol")
    if not isinstance(protocol, Mapping):
        raise BackendError(
            "the TDSE provider's Kerr coefficient has no protocol record"
        )
    try:
        plain = json.loads(json.dumps(protocol, allow_nan=False))
    except (TypeError, ValueError) as error:
        raise BackendError(
            f"the TDSE provider's Kerr protocol record is not plain data: {error}"
        ) from error
    return {
        "gamma_au": gamma,
        "alpha_au": alpha,
        "residual": residual,
        "protocol": plain,
    }


def _diagnostic_archive_begin(
    context: _DiagnosticContext,
    field: Float[np.ndarray, "_ n_samples"],
    spacing: float,
) -> int | None:
    """Write a consistency diagnostic's labels and input before its provider call.

    - ``field``: the exact protocol field passed, V/m.
    - ``spacing``: protocol spacing in s.
    - Returns: the archive's evaluation identifier, or None without an archive.
    """
    archive = context.archive
    if archive is None:
        return None
    archive.ensure_writable()
    model = context.model
    samples = int(field.shape[1])
    labels = dict(context.labels)
    binding = labels.pop("binding", {})
    return archive.begin_evaluation(
        {
            "trial_id": None,
            "role": "diagnostic",
            "purpose": "consistency",
            "z": None,
            "density": None,
            "input_identity": waveform_identity(field),
            "basis_identity": model.basis.identity,
            "model": model.family,
            "descriptor_outputs": "total_current",
            "native_outputs": model.outputs,
            "archive_outputs": archive.outputs,
            # The consistency protocol's own lattice: provider time zero is its
            # first sample, which is not a time of the optical coordinate.
            "lattice": "consistency_protocol",
            "lattice_samples": samples,
            "spacing": float(spacing),
            "optical_time_origin": None,
            "window_first": 0,
            "window_last": samples - 1,
            "provider_samples": samples,
            "provider_time_zero": 0.0,
            **labels,
        },
        prewindow=field,
        drives=[(0, int(field.shape[0]), field)],
        gate=None,
        binding=cast("Mapping[str, object]", binding),
    )


def _diagnostic_archive_result(
    context: _DiagnosticContext,
    evaluation: int | None,
    raw: _Native,
    shape: tuple[int, int],
) -> TDSEArchiveError | None:
    """Store a consistency diagnostic's returned record before its validation.

    - Returns: the write failure, if any.
    """
    archive = context.archive
    if archive is None or evaluation is None:
        return None
    model = context.model
    if isinstance(model, ExternalView):
        raw, schema = model.archived(raw, shape)
    else:
        assert model.outputs is not None
        schema = record_serializer(model.family, model.outputs)
    try:
        archive.write_result(evaluation, 0, raw, schema)
    except TDSEArchiveError as error:
        return error
    return None


def _diagnostic_archive_failure(
    context: _DiagnosticContext,
    evaluation: int | None,
    error: BaseException,
    classification: str,
    primary: BaseException,
) -> None:
    """Record a failed consistency diagnostic, keeping the provider error primary.

    - ``primary``: the error raised, which gains a note if recording fails.
    """
    archive = context.archive
    if archive is None or evaluation is None:
        return
    try:
        archive.write_failure(
            evaluation, chunk=0, error=error, classification=classification
        )
        archive.finish_evaluation(evaluation, "raised")
    except TDSEArchiveError as failure:
        primary.add_note(f"the TDSE archive could not record this failure: {failure}")


class _DiagnosticView:
    """Validate a one-row diagnostic result with the binding's haCC rules.

    - ``spacing``: protocol spacing in s.
    """

    def __init__(self, model: _HaccView, spacing: float) -> None:
        self._model = model
        self._spacing = spacing

    def validate(self, raw: _Native, samples: int) -> None:
        """Check the bound, monitors, outcomes and validity of one row."""
        bound = raw.neglected_current_bound
        if bound is None:
            if self._model.closure:
                raise BackendError("TDSE neglected-current bounds are malformed")
        elif (
            not isinstance(bound, np.ndarray)
            or bound.dtype != np.dtype(np.float64)
            or bound.shape != (1, samples)
            or not np.all(np.isfinite(bound))
            or np.any(bound < 0)
        ):
            raise BackendError("TDSE neglected-current bounds are malformed")
        if len(raw.outcomes) != 1 or not raw.outcomes[0].ok or not np.all(raw.valid):
            raise BackendError("TDSE provider reported a failed diagnostic row")

    def currents(self, raw: _Native, samples: int) -> tuple[np.ndarray, np.ndarray]:
        """Return the validated total and first-order currents.

        - Returns: ``(1, samples)`` currents in C m/s.
        """
        model = self._model
        model.check_info(raw, rows=1, samples=samples, spacing=self._spacing)
        if model.outputs == "total_current":
            if (
                _kind(raw) != "hacc.total_current_response"
                or raw.shadow_orders != (1,)
                or raw.shadow_total_current is None
                or raw.shadow_total_current.shape != (1, 1, samples)
            ):
                raise BackendError("haCC compact diagnostic result is malformed")
            return raw.total_current, raw.shadow_total_current[:, 0, :]
        if (
            _kind(raw) != "hacc.grid_response"
            or raw.shadow is None
            or raw.shadow.orders != (1,)
        ):
            raise BackendError("haCC full diagnostic result is malformed")
        first = _component(
            raw.shadow, "total_current" if model.closure else "current", 1
        )
        return raw.total_current, first


class DiagnosticSession:
    """Prepare a whole-atom model alone for a standalone consistency check.

    Used by :func:`solprop.driver.tdse_consistency.check_consistency`, which needs
    diagnostic rows and no propagation plans. Close it when done.

    Parameters
    ----------
    basis : HaccBasis, TDCISBasis or ExternalAtom
        Validated preset or custom record, or a user's own atom.
    execution : TDSEExecution
        Device, memory limit and the explicit call budget of the check.
    archive : TDSEArchiveWriter or None, optional
        Archive session receiving the diagnostic call, labelled ``diagnostic``.
    stop : solprop.log.StopFlag or None, optional
        A flag polled while the provider's worker is awaited, or between a law's calls.
    law : callable or None, optional
        The callable of an external atom declared with ``form="law"``.
    max_atomic_step : float, optional
        Step ceiling in s an external atom's plans are given.
    """

    def __init__(
        self,
        basis: HaccBasis | TDCISBasis | ExternalAtom,
        execution: TDSEExecution,
        *,
        archive: TDSEArchiveWriter | None = None,
        stop: StopFlag | None = None,
        law: Law | None = None,
        max_atomic_step: float = 0.0,
    ) -> None:
        external = isinstance(basis, ExternalAtom)
        if external:
            check_execution(execution)
        self._stop = stop
        self._polls = external and basis.form == "law"
        self._execution = execution
        self._archive = archive
        self._budget = AtomicCallBudget(execution.max_atomic_calls, 1)
        self._failures: list[object] = []
        self._worker = _open_provider(
            stop=stop, **({"atom": basis, "law": law} if external else {})
        )
        try:
            self.build = _build_record(self._worker.identity, execution)
            reply = cast(
                "Mapping[str, Any]",
                self._worker.request(
                    "prepare",
                    {
                        "atom": request_record(basis),
                        "rows": [],
                        "max_atomic_step": max_atomic_step,
                        "defer_plans": True,
                    }
                    if isinstance(basis, ExternalAtom)
                    else {
                        "model": "hacc" if isinstance(basis, HaccBasis) else "tdcis",
                        "basis": asdict(basis),
                        "rows": [],
                        "complement": execution.complement,
                        "archive_outputs": "required"
                        if archive is None
                        else archive.outputs,
                        "device": execution.device,
                        "hacc_cache": execution.hacc_cache,
                        "memory": {},
                        "memory_limit": execution.memory_limit,
                        "defer_plans": True,
                    },
                ),
            )
            self._model: _HaccView | ExternalView
            if isinstance(basis, ExternalAtom):
                self._model = ExternalView(
                    basis,
                    reply["external"],
                    observables=archive is not None and archive.outputs == "full",
                )
            else:
                self._model = _HaccView.from_reply(basis, reply["hacc"])
            self._memory = dict(cast("Mapping[str, int]", reply["memory"]))
            if archive is not None:
                self._memory.update(archive.memory_ledger(rows=1, samples=1))
            _admit_memory(self._memory, execution.memory_limit)
        except BaseException as error:
            self._worker.kill()
            raise _preparation_error(error) from error

    @property
    def ledger(self) -> AtomicCallLedger:  # numpydoc ignore=RT01
        """The check's attempted-call accounting.

        Diagnostic charges, including failures.
        """
        return self._budget.snapshot()

    def diagnostic_currents(
        self, field: Float[np.ndarray, "1 n_samples"], spacing: float
    ) -> tuple[Float[np.ndarray, " n_samples"], Float[np.ndarray, " n_samples"]]:
        """Evaluate one charged diagnostic row on the prepared model.

        Parameters
        ----------
        field : numpy.ndarray
            Finite float64 field in V/m, shape ``(1, n_samples)``.
        spacing : float
            Protocol spacing in s.

        Returns
        -------
        tuple of numpy.ndarray
            ``j_tot`` and ``j_1`` in C m/s per atom.
        """
        total, first = self.diagnostic_rows((field,), spacing)[0]
        return total[0], first[0]

    def diagnostic_rows(
        self, fields: Sequence[Float[np.ndarray, "_ n_samples"]], spacing: float
    ) -> list[
        tuple[Float[np.ndarray, "_ n_samples"], Float[np.ndarray, "_ n_samples"]]
    ]:
        """Evaluate several charged diagnostic calls, reserved together.

        Parameters
        ----------
        fields : sequence of numpy.ndarray
            Finite float64 field of each call in V/m; one row for a haCC model.
        spacing : float
            Protocol spacing in s.

        Returns
        -------
        list of tuple of numpy.ndarray
            ``j_tot`` and ``j_1`` of each call in C m/s per atom.
        """
        return _diagnostic(self._diagnostic_context(), fields, float(spacing))

    def kerr_coefficient(self, wavelength: float) -> dict[str, object]:
        """Measure the prepared model's Kerr coefficient at one wavelength (SEP 56).

        Parameters
        ----------
        wavelength : float
            Carrier of the provider's protocol pulse in m.

        Returns
        -------
        dict
            ``gamma_au``, ``alpha_au`` and ``residual`` as floats and the provider's
            ``protocol`` record. The call is charged as one ``diagnostic`` call and
            is not archived.
        """
        return _kerr_measurement(self._diagnostic_context(), float(wavelength))

    def _diagnostic_context(self) -> "_DiagnosticContext":
        """Return what a charged diagnostic call on the prepared model needs."""
        return _DiagnosticContext(
            self._model,
            self._budget,
            self._failures,
            self._worker,
            self._memory,
            self._execution.memory_limit,
            archive=self._archive,
            labels={
                "configuration_identity": None,
                "binding": {
                    "build": self.build,
                    "execution": asdict(self._execution),
                    self._family: self._model.record(),
                },
            },
            polls=self._polls,
            stop=self._stop,
        )

    @property
    def digests(self) -> Mapping[str, object]:  # numpydoc ignore=RT01
        """The digests observed of an external atom's code; empty for another model."""
        return self._model.digests if isinstance(self._model, ExternalView) else {}

    @property
    def _family(self) -> str:
        """The key a session's model is recorded under."""
        return "external" if isinstance(self._model, ExternalView) else "hacc"

    def metadata(self) -> Mapping[str, object]:
        """Return the session's model, build, ledger and failure records.

        Returns
        -------
        mapping
            JSON-compatible provenance.
        """
        return cast(
            "dict[str, object]",
            _failure_safe(
                {
                    self._family: self._model.record(),
                    "build": self.build,
                    "ledger": asdict(self.ledger),
                    "failures": self._failures,
                    "memory_bytes": self._memory,
                    **(
                        {}
                        if self._archive is None
                        else {"archive": self._archive.reference()}
                    ),
                }
            ),
        )

    def close(self) -> None:
        """End the worker and its model; repeated calls are harmless."""
        self._worker.close()


def _preparation_error(error: BaseException) -> BaseException:
    """Return a preparation failure as the binding raises it.

    solprop's own refusals and interruptions as they are; a provider exception the
    worker reported as solprop's class or ``TDSE preparation failed: ... [kind]``.
    """
    if isinstance(error, RemoteError):
        return _local_error(error, "TDSE preparation failed")
    if not isinstance(error, Exception) or isinstance(error, SolpropError):
        return error
    return BackendError(f"TDSE preparation failed: {error} [{_classify(error)}]")


def _attach_remote(wrapped: BaseException, error: BaseException) -> None:
    """Attach a worker's traceback or its standard error to the error raised."""
    if isinstance(error, RemoteError):
        wrapped.add_note(f"the provider worker's traceback:\n{error.remote_traceback}")
    for note in getattr(error, "__notes__", ()):
        wrapped.add_note(note)
