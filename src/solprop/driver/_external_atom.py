# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Hold the binding's side of a user's own atom (SEP 64).

:class:`ExternalView` is the binding's record of the atom its channel prepared, as its
haCC view is of a haCC model: it validates what every call returns, shapes it for the
raw archive and reports it for the run's metadata. The rest are the rules around it:
what execution settings an external atom takes (:func:`check_execution`), when its
callable is given and missing (:func:`check_law`), when a run with one resumes
(:func:`refuse_unidentified_resume`, :func:`compare_resumed`), and the poll that stands
in for a kill (:func:`poll_between_calls`).
"""

import re
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from types import SimpleNamespace
from typing import Any, Literal, cast

import numpy as np

from solprop._interrupts import poll, raise_held, signal_held
from solprop.driver.atomic_provider import AtomicResponse
from solprop.exceptions import (
    BackendError,
    DriverError,
    TDSEUnqualifiedModelWarning,
)
from solprop.log import StopFlag
from solprop.nonlinear.tdse import ExternalAtom, TDSEExecution, TDSEGasResponse
from solprop.output.tdse_archive import (
    RecordSchema,
    record_serializer,
    with_observables,
)

__all__ = [
    "ExternalView",
    "check_execution",
    "check_law",
    "compare_resumed",
    "poll_between_calls",
    "recorded_observation",
    "refuse_unidentified_resume",
    "request_record",
    "stop_pending",
]

# How far outside [0, 1] a returned norm may lie: rounding of the atom's own sum, not
# physics. The value is admitted as it is, never clipped.
_NORM_ALLOWANCE = 1e-7
_MAX_OBSERVABLES = 8
_OBSERVABLE = re.compile(r"[a-z][a-z0-9_]{0,31}")
_RESERVED = frozenset(AtomicResponse.__dataclass_fields__)
# The observed digests a resume and a replaced worker compare, by form.
_DIGESTS = {
    "factory": ("module_sha256", "model_digest"),
    "law": ("source_sha256",),
}


@dataclass
class ExternalView:
    """The binding's record of the external atom its channel prepared.

    Attributes
    ----------
    atom : ExternalAtom
        The declaration.
    observed : mapping
        What the adapter observed of the atom's code: the execution, and the digests
        and names of ``solprop.driver._external``.
    observables : bool
        Whether the archive keeps the atom's observables (its ``outputs="full"``).
    resumed : mapping or None
        How the observed digests compare with those of the run a resume continues.
    """

    atom: ExternalAtom
    observed: Mapping[str, object]
    observables: bool = False
    resumed: Mapping[str, str] | None = field(default=None)

    @property
    def basis(self) -> ExternalAtom:
        """The declaration, under the name every model's view gives its record."""
        return self.atom

    @property
    def outputs(self) -> str:
        """The one output selection an external atom has."""
        return "total_current"

    @property
    def family(self) -> Literal["external"]:
        """The model family, as a descriptor names it."""
        return "external"

    @property
    def digests(self) -> dict[str, object]:
        """The observed digests, which identify the atom's code as far as any do."""
        return {name: self.observed.get(name) for name in _DIGESTS[self.atom.form]}

    def update(self, reply: Mapping[str, Any]) -> None:
        """Check that a replacement worker prepared the same atom."""
        fresh = cast("Mapping[str, object]", reply)
        changed = [
            name
            for name in _DIGESTS[self.atom.form]
            if fresh.get(name) != self.observed.get(name)
        ]
        if changed:
            raise BackendError(
                f"{self.atom.label} changed between the run's workers: its "
                f"{', '.join(changed)} differ"
            )

    def record(self) -> dict[str, object]:
        """Return the atom's provenance for run metadata."""
        atom = self.atom
        return {
            "label": atom.label,
            "declared_identity": atom.declared_identity,
            "basis_identity": atom.identity,
            "form": atom.form,
            "qualified": False,
            "closed_current": atom.closed_current,
            "escaped_norm": atom.escaped_norm,
            "escape_radius": atom.escape_radius,
            "observed": dict(self.observed),
            "resumed": None if self.resumed is None else dict(self.resumed),
        }

    def warn(self, stacklevel: int) -> None:
        """Say, once a run, that solprop vouches for nothing about this atom."""
        code = (
            "; its code is identified only by that declared string"
            if self.atom.form == "law"
            else ""
        )
        missing = (
            ""
            if self.atom.closed_current
            else "; its total current is declared not to include the electrons that "
            "have left the atom"
        )
        warnings.warn(
            f"{self.atom.label} is a user's own model with no qualified accuracy or "
            f"domain{code}{missing}",
            TDSEUnqualifiedModelWarning,
            stacklevel=stacklevel + 1,
        )

    # -- results --------------------------------------------------------------------

    def observables_fault(self, raw: Any, shape: tuple[int, int]) -> str | None:
        """Return what is wrong with a call's observables, or None."""
        values, units = raw.observables, raw.units
        if not isinstance(values, Mapping) or not isinstance(units, Mapping):
            return "the observables and their units must be mappings"
        found = cast("Mapping[str, object]", values)
        faults = [
            f"{len(found)} observables, more than {_MAX_OBSERVABLES}"
            if len(found) > _MAX_OBSERVABLES
            else None
        ]
        for name, value in found.items():
            if not _OBSERVABLE.fullmatch(name) or name in _RESERVED:
                faults.append(f"the observable name {name!r} is not admitted")
                continue
            fault = _array_fault(value, shape, np.dtype(np.float64))
            faults.append(None if fault is None else f"the observable {name!r} {fault}")
        for name, unit in cast("Mapping[str, object]", units).items():
            if name not in found:
                faults.append(f"a unit names no observable: {name!r}")
            elif not isinstance(unit, str) or not unit.strip():
                faults.append(f"the unit of {name!r} must be a nonempty string")
        return next((fault for fault in faults if fault is not None), None)

    def archived(self, raw: Any, shape: tuple[int, int]) -> tuple[object, RecordSchema]:
        """Return a call's record as the archive stores it, and its serializer.

        A record whose observables are malformed is stored without them: the call then
        fails its validation, and its currents are kept.
        """
        stored = SimpleNamespace(
            total_current=raw.total_current,
            first_order_current=raw.first_order_current,
            valid=raw.valid,
            escaped_norm=raw.escaped_norm,
            escaped_radius=self.atom.escape_radius,
        )
        schema = record_serializer("external", self.outputs)
        if (
            self.observables
            and raw.observables
            and self.observables_fault(raw, shape) is None
        ):
            stored.observables = SimpleNamespace(**raw.observables)
            schema = with_observables(
                schema,
                {name: raw.units.get(name, "unspecified") for name in raw.observables},
            )
        return stored, schema

    def validate(self, raw: Any, rows: int, samples: int) -> None:
        """Require what a call must return whatever the model (SEP 64 section 5.3)."""
        shape = (rows, samples)
        for name in ("total_current", "first_order_current"):
            fault = _array_fault(getattr(raw, name), shape, np.dtype(np.float64))
            if fault is not None:
                raise BackendError(f"an external atom's {name} {fault}")
        fault = _array_fault(raw.valid, shape, np.dtype(np.bool_))
        if fault is not None:
            raise BackendError(f"an external atom's valid {fault}")
        failed = np.flatnonzero(~np.all(raw.valid, axis=1))
        if failed.size:
            raise BackendError(
                f"the external atom marked rows {failed.tolist()} of its call invalid"
            )
        self._validate_norm(raw.escaped_norm, shape)
        fault = self.observables_fault(raw, shape)
        if fault is not None:
            raise BackendError(f"an external atom's observables are malformed: {fault}")

    def _validate_norm(self, norm: object, shape: tuple[int, int]) -> None:
        """Require the escaped norm exactly when it is declared, inside ``[0, 1]``."""
        if norm is None:
            if self.atom.escaped_norm:
                raise BackendError(
                    "an external atom declared an escaped norm and returned none"
                )
            return
        if not self.atom.escaped_norm:
            raise BackendError(
                "an external atom returned an escaped norm it did not declare"
            )
        fault = _array_fault(norm, shape, np.dtype(np.float64))
        if fault is not None:
            raise BackendError(f"an external atom's escaped_norm {fault}")
        values = cast("np.ndarray", norm)
        low, high = float(np.min(values)), float(np.max(values))
        if low < -_NORM_ALLOWANCE or high > 1 + _NORM_ALLOWANCE:
            raise BackendError(
                f"an external atom's escaped_norm spans [{low:.6g}, {high:.6g}], "
                "outside [0, 1]"
            )

    def summary(self, raw: Any, start: int, stop: int) -> dict[str, object]:
        """Return a validated call's per-row diagnostics for the evaluation record."""
        norm = raw.escaped_norm
        return {
            "row_start": start,
            "row_stop": stop,
            "valid": np.all(raw.valid, axis=1),
            "total_current_peak": np.max(np.abs(raw.total_current), axis=1),
            "escaped_norm_max": None if norm is None else np.max(norm, axis=1),
        }


def _array_fault(value: object, shape: tuple[int, int], dtype: np.dtype) -> str | None:
    """Return why a value is no finite array of this shape and dtype, or None."""
    if not isinstance(value, np.ndarray):
        return "is not an array"
    if value.dtype != dtype:
        return f"is {value.dtype}, not {dtype}"
    if value.shape != shape:
        return f"has shape {value.shape}, not {shape}"
    if not np.all(np.isfinite(value)):
        return "is not finite"
    return None


# ------------------------------------------------------------------- execution rules


def check_execution(execution: TDSEExecution) -> None:
    """Refuse the provider settings solprop cannot ask of a user's own atom."""
    if execution.device != "cpu":
        raise BackendError(
            f"an external atom refuses TDSEExecution(device={execution.device!r}): "
            "solprop asks no device of it; a factory may manage one of its own"
        )
    if execution.complement != "deterministic":
        raise BackendError(
            "an external atom refuses TDSEExecution(complement="
            f"{execution.complement!r}): it has no provider projector"
        )


def check_law(responses: Sequence[object], law: object) -> None:
    """Require a law exactly when a response declares one (SEP 64 section 5.1).

    - ``law``: the run's ``tdse_law``, or None.
    """
    atoms = [
        one.basis
        for one in responses
        if isinstance(one, TDSEGasResponse) and isinstance(one.basis, ExternalAtom)
    ]
    declared = any(atom.form == "law" for atom in atoms)
    if law is None:
        if declared:
            raise DriverError(
                "ExternalAtom(form='law') needs its callable: pass "
                "tdse_law=law(fields, spacing) beside tdse=",
                parameter=("tdse", "tdse_law"),
                rule="tdse-law-form",
            )
        return
    if hasattr(law, "plan"):
        raise DriverError(
            "tdse_law takes a callable law(fields, spacing); an object with a plan "
            "method is a provider, which only ExternalAtom(form='factory') runs",
            parameter="tdse_law",
        )
    if not callable(law):
        raise DriverError(
            f"tdse_law must be a callable law(fields, spacing), got "
            f"{type(law).__name__}",
            parameter="tdse_law",
        )
    if not declared:
        raise DriverError(
            "tdse_law is the callable of a response that declares "
            "ExternalAtom(form='law'); this run has none",
            parameter=("tdse", "tdse_law"),
            rule="tdse-law-form",
        )


def poll_between_calls(stop: StopFlag | None) -> None:
    """Raise a held signal or a requested stop, where a law's channel cannot."""
    raise_held()
    poll(stop)


def stop_pending(stop: StopFlag | None) -> bool:
    """Whether a stop or a held signal waits for the call that has just ended."""
    return signal_held() or (stop is not None and stop.is_set())


# ---------------------------------------------------------------------------- resume


def recorded_observation(
    executions: Sequence[Mapping[str, object]],
) -> Mapping[str, object] | None:
    """Return what the latest of a file's execution records observed of its atom.

    - ``executions``: execution records, latest first.
    """
    for execution in executions:
        tdse = execution.get("tdse")
        external = tdse.get("external") if isinstance(tdse, Mapping) else None
        observed = (
            cast("Mapping[str, object]", external).get("observed")
            if isinstance(external, Mapping)
            else None
        )
        if isinstance(observed, Mapping):
            return cast("Mapping[str, object]", observed)
    return None


def refuse_unidentified_resume(atom: ExternalAtom, execution: TDSEExecution) -> None:
    """Refuse to continue a law's run unless its declared string is to be believed."""
    if atom.form == "law" and not execution.trust_declared_identity:
        raise DriverError(
            "a run with an in-process law does not resume by default: the file "
            f"identifies this atom only by the string {atom.declared_identity!r}. If "
            "tdse_law is the same model, pass "
            "TDSEExecution(trust_declared_identity=True); or rerun, or declare the "
            "factory form, whose module and data are identified"
        )


def compare_resumed(
    view: ExternalView,
    recorded: Mapping[str, object],
    execution: TDSEExecution,
) -> dict[str, str]:
    """Compare an atom's digests with those of the run it continues.

    A known difference refuses the resume, unless the execution trusts the declared
    identity: it is then a warning.

    - ``recorded``: what the file's last execution observed, empty if it says nothing.
    - Returns: ``equal``, ``differs`` or ``unavailable`` for each digest.
    """
    comparison: dict[str, str] = {}
    for name, present in view.digests.items():
        past = recorded.get(name)
        if past is None or present is None:
            # Two factories without a data digest agree that there is none.
            both = name == "model_digest" and name in recorded and past == present
            comparison[name] = "equal" if both else "unavailable"
        else:
            comparison[name] = "equal" if past == present else "differs"
    changed = [name for name, state in comparison.items() if state == "differs"]
    if changed:
        what = f"{view.atom.label}: {', '.join(changed)} changed since the file was run"
        if not execution.trust_declared_identity:
            raise DriverError(
                f"{what}, so it may be another model under the same declared identity. "
                "Rerun, or pass TDSEExecution(trust_declared_identity=True) if it is "
                "the same"
            )
        warnings.warn(
            f"{what}; it resumes because trust_declared_identity=True",
            TDSEUnqualifiedModelWarning,
            stacklevel=2,
        )
    return comparison


def request_record(atom: ExternalAtom) -> dict[str, object]:
    """Return the declaration as the adapter's ``prepare`` request carries it."""
    return {**asdict(atom), "arguments": atom.arguments}
