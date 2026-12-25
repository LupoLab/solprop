# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Serve the TDSE binding's requests with a user's own atom (SEP 64).

The second adapter of the provider seam, beside ``solprop.driver._pyroraptor``. In the
worker, :func:`make_adapter` returns one that imports the factory the ``prepare``
request names; in solprop's own process the binding builds it around a law
(``solprop.driver._in_process``). It speaks the binding's request vocabulary:
``prepare``, ``build_plans``, ``evaluate`` and the ``diagnostic_*`` three.

What it reports of the atom (:func:`module_digest`, :func:`observed_law`) is recorded
and compared by the parent's side, ``solprop.driver._external_atom``.
"""

import dataclasses
import functools
import hashlib
import importlib
import importlib.metadata
import importlib.util
import inspect
import sys
import tokenize
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, cast

import numpy as np

import solprop
from solprop.driver.atomic_provider import (
    AtomicPlan,
    AtomicProvider,
    AtomicProviderError,
    AtomicResponse,
    Law,
    LawProvider,
    PlanRequest,
    available_threads,
)
from solprop.exceptions import BackendError, SolpropError

__all__ = ["ExternalAdapter", "make_adapter", "module_digest", "observed_law"]


def module_digest(path: str | None) -> str | None:
    """Return the SHA-256 of a module's file, or None when it has none to read."""
    if path is None:
        return None
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return None


def observed_law(law: object) -> dict[str, object]:
    """Return what can be observed of an in-process law: its name and its text.

    The digest covers the function's own text, not what it closes over, loads or calls;
    None where Python cannot find the text (a compiled callable, an interactive one).
    """
    code = law
    while isinstance(code, functools.partial):
        code = cast("functools.partial[object]", code).func
    if not (inspect.isroutine(code) or isinstance(code, type)):
        # An instance with __call__: its class is its code.
        code = type(code)
    try:
        text = inspect.getsource(cast("Any", code))
    except OSError, TypeError, SyntaxError, tokenize.TokenError:
        # The last two: code compiled under the name of a file that is not Python.
        text = None
    module = getattr(code, "__module__", None)
    name = getattr(code, "__qualname__", type(code).__qualname__)
    return {
        "execution": "in_process",
        "code": "unverified",
        "callable": name if module is None else f"{module}.{name}",
        "source_sha256": None
        if text is None
        else hashlib.sha256(text.encode("utf-8")).hexdigest(),
    }


def _distribution(module: str) -> dict[str, object]:
    """Return the distribution that installed a module's package, if one did."""
    names = importlib.metadata.packages_distributions().get(module.partition(".")[0])
    if not names:
        return {"distribution": None, "distribution_version": None}
    return {
        "distribution": names[0],
        "distribution_version": importlib.metadata.version(names[0]),
    }


def _load_factory(atom: Mapping[str, Any]) -> tuple[AtomicProvider, dict[str, object]]:
    """Import the declared factory and call it with its parameters.

    The module file is hashed before it is imported, and a declared digest that differs
    refuses it unimported.

    - Returns: the provider, and what was observed of its code.
    """
    declared = cast("str", atom["factory"])
    name, _, function = declared.partition(":")
    searched = ", ".join(sys.path)
    try:
        spec = importlib.util.find_spec(name)
    except (ImportError, ValueError) as error:
        raise ValueError(
            f"the external atom's module {name!r} cannot be imported: {error}; "
            f"searched {searched}"
        ) from error
    if spec is None:
        raise ValueError(
            f"the external atom's module {name!r} is not importable in the provider "
            f"worker; install it or put it on PYTHONPATH (searched {searched})"
        )
    digest = module_digest(spec.origin if spec.has_location else None)
    pinned = atom["module_sha256"]
    if pinned is not None and digest != pinned:
        raise BackendError(
            f"the external atom's module {name!r} has SHA-256 {digest}, not the "
            f"declared {pinned}"
        )
    try:
        factory: object = functools.reduce(
            getattr, function.split("."), importlib.import_module(name)
        )
    except (ImportError, AttributeError) as error:
        raise ValueError(
            f"the external atom's factory {declared!r} cannot be loaded: {error}; "
            f"searched {searched}"
        ) from error
    if not callable(factory):
        raise ValueError(f"the external atom's factory {declared!r} is not callable")
    arguments = cast("dict[str, Any]", atom["arguments"])
    try:
        provider = factory(**arguments)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"the external atom's factory {declared!r} refused its parameters "
            f"{arguments!r}: {error}"
        ) from error
    if not isinstance(provider, AtomicProvider):
        raise BackendError(
            f"the external atom's factory {declared!r} returned a "
            f"{type(provider).__name__}, not an AtomicProvider: wrap a law in "
            "solprop.driver.atomic_provider.LawProvider"
        )
    observed = {
        "execution": "worker",
        "module": name,
        "module_sha256": digest,
        **_distribution(name),
        "model_digest": provider.model_digest,
    }
    return provider, observed


def _require_declared(provider: AtomicProvider, atom: Mapping[str, Any]) -> None:
    """Refuse a provider that is not the atom its record declares."""
    for name, declared in (
        ("identity", atom["declared_identity"]),
        ("closed_current", atom["closed_current"]),
        ("escape_radius", atom["escape_radius"]),
    ):
        reported = getattr(provider, name)
        if reported != declared:
            raise BackendError(
                f"the external atom's provider reports {name}={reported!r}, but its "
                f"record declares {declared!r}"
            )


class ExternalAdapter:
    """Serve one external atom, in the worker or in solprop's process.

    - ``law``: the callable of the law form; None loads the declared factory.
    """

    def __init__(self, law: Law | None = None) -> None:
        self._law = law
        self._provider: AtomicProvider | None = None
        self._plans: dict[int, AtomicPlan] = {}
        self._diagnostics: dict[int, AtomicPlan] = {}
        self._request: Mapping[str, Any] = {}

    # -- the worker's protocol ------------------------------------------------------

    def identity(self) -> Mapping[str, object]:
        """Return the build record: the atom is not known until it is prepared."""
        return {
            "external": {
                "python": sys.version.split()[0],
                "numpy": np.__version__,
                "solprop": solprop.__version__,
            }
        }

    def classify(self, error: BaseException) -> str:
        """Classify an exception for the failure record.

        ``native`` for the atom's own :class:`AtomicProviderError`, ``contract`` for
        solprop's refusal, ``interface`` for a ``ValueError`` or ``TypeError``,
        ``unexpected`` otherwise.
        """
        if isinstance(error, AtomicProviderError):
            return "native"
        if isinstance(error, SolpropError):
            return "contract"
        if isinstance(error, ValueError | TypeError):
            return "interface"
        return "unexpected"

    def computed(self, value: object) -> Mapping[str, object]:
        """Return nothing to send beside a record's fields."""
        del value
        return {}

    def handle(self, kind: str, value: object) -> object:
        """Serve one request of the binding."""
        request = cast("Mapping[str, Any]", value)
        handlers: dict[str, Callable[[Mapping[str, Any]], object]] = {
            "prepare": self._prepare,
            "build_plans": self._build_plans,
            "evaluate": self._evaluate,
            "diagnostic_plan": self._diagnostic_plan,
            "diagnostic_evaluate": self._diagnostic_evaluate,
            "diagnostic_close": self._diagnostic_close,
        }
        if kind not in handlers:
            raise BackendError(f"the external-atom adapter has no request {kind!r}")
        return handlers[kind](request)

    def close(self) -> None:
        """Close the plans, then the provider they came from."""
        self._diagnostic_close({})
        plans, self._plans = self._plans, {}
        for plan in plans.values():
            plan.close()
        provider, self._provider = self._provider, None
        if provider is not None:
            provider.close()

    # -- requests -------------------------------------------------------------------

    def _prepare(self, request: Mapping[str, Any]) -> object:
        """Load the atom, check that it is the declared one and plan its calls."""
        atom = cast("Mapping[str, Any]", request["atom"])
        if self._law is None:
            self._provider, observed = _load_factory(atom)
        else:
            observed = observed_law(self._law)
            self._provider = LawProvider(
                self._law,
                identity=atom["declared_identity"],
                closed_current=atom["closed_current"],
                escape_radius=atom["escape_radius"],
            )
        _require_declared(self._provider, atom)
        self._request = request
        reply = (
            {"memory": {}, "plans": {}}
            if request["defer_plans"]
            else self._build_plans({})
        )
        return {**reply, "external": observed}

    def _plan(self, rows: int, samples: int, spacing: float) -> AtomicPlan:
        """Return the provider's plan of one shape."""
        assert self._provider is not None
        return self._provider.plan(
            PlanRequest(
                rows=rows,
                samples=samples,
                spacing=spacing,
                max_step=self._request["max_atomic_step"],
                threads=available_threads(),
            )
        )

    def _build_plans(self, request: Mapping[str, Any]) -> dict[str, object]:
        """Plan every row count of the run's chunks."""
        del request
        samples, spacing = self._request["samples"], self._request["spacing"]
        for rows in self._request["rows"]:
            self._plans[rows] = self._plan(rows, samples, spacing)
        return {
            "memory": _reported(self._plans, "plan"),
            "plans": {
                f"rows_{rows}": {
                    "rows": rows,
                    "samples": samples,
                    "spacing": spacing,
                    "memory_bytes": "unreported"
                    if plan.memory_bytes is None
                    else int(plan.memory_bytes),
                }
                for rows, plan in self._plans.items()
            },
            "external": None,
        }

    def _evaluate(self, request: Mapping[str, Any]) -> object:
        """Evaluate one chunk from the ground state."""
        return _reply(self._plans[request["rows"]].evaluate(request["drive"]))

    def _diagnostic_plan(self, request: Mapping[str, Any]) -> object:
        """Plan the consistency check's calls, of every row count it makes."""
        self._diagnostic_close({})
        for rows in request["rows"]:
            self._diagnostics[rows] = self._plan(
                rows, request["samples"], request["spacing"]
            )
        return {"memory": _reported(self._diagnostics, "diagnostic")}

    def _diagnostic_evaluate(self, request: Mapping[str, Any]) -> object:
        """Make one of the consistency check's calls."""
        drive = cast("np.ndarray", request["drive"])
        return _reply(self._diagnostics[drive.shape[0]].evaluate(drive))

    def _diagnostic_close(self, request: Mapping[str, Any]) -> object:
        """Close the check's plans, if any are open."""
        del request
        plans, self._diagnostics = self._diagnostics, {}
        for plan in plans.values():
            plan.close()
        return None


def _reported(plans: Mapping[int, AtomicPlan], name: str) -> dict[str, int]:
    """Return the storage the plans report, in bytes; nothing for those that do not."""
    return {
        f"{name}.rows_{rows}": int(plan.memory_bytes)
        for rows, plan in plans.items()
        if plan.memory_bytes is not None
    }


def _reply(response: object) -> dict[str, object]:
    """Return an evaluation's reply, refusing what is no pair of named arrays."""
    if not isinstance(response, AtomicResponse):
        raise BackendError(
            "an external atom must return an AtomicResponse, not a "
            f"{type(response).__name__}: its two currents are taken by name"
        )
    for name in ("total_current", "first_order_current", "escaped_norm", "valid"):
        value = getattr(response, name)
        if value is None and name in ("escaped_norm", "valid"):
            continue
        if not isinstance(value, np.ndarray) or value.dtype.kind not in "biufc":
            raise BackendError(
                f"an external atom's {name} must be a numeric NumPy array, not a "
                f"{type(value).__name__}"
            )
    if response.valid is None:
        valid = np.ones(response.total_current.shape, dtype=bool)
        response = dataclasses.replace(response, valid=valid)
    return {
        "raw": response,
        "kind": "external.response",
        "model_match": True,
    }


def make_adapter() -> ExternalAdapter:
    """Return the adapter a worker serves a declared factory with (its entry point)."""
    return ExternalAdapter()
