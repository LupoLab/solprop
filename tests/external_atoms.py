# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Manufactured external atoms: laws, and the factories a worker imports (SEP 64).

:func:`law` is the manufactured haCC provider's own response law (``hacc_cases``) as an
external atom returns it, so that one law runs by all three routes. The factories wrap
laws for ``ExternalAtom(form="factory", factory="external_atoms:...")``; the faulty
ones misbehave on purpose.
"""

import os
import sys

import numpy as np

from hacc_cases import alpha_law
from solprop.driver.atomic_provider import (
    AtomicProviderError,
    AtomicResponse,
    LawProvider,
)
from solprop.nonlinear.tdse import (
    ExternalAtom,
    TDSEAtomicWindow,
    TDSECalibration,
    TDSEGasResponse,
    TDSESampling,
)

IDENTITY = "manufactured-1"
LAMBDA5 = 2.0**-200
"""A dyadic fifth order: at 1e6 V/m ten orders below the linear current."""


def factory_atom(name="make", **changes):
    """Declare one of this module's factories."""
    values = {
        "form": "factory",
        "factory": f"external_atoms:{name}",
        "closed_current": True,
        "source": "a manufactured atom",
    }
    return ExternalAtom(IDENTITY, **{**values, **changes})


def law_atom(**changes):
    """Declare a law, which the test passes beside it."""
    values = {"form": "law", "closed_current": True, "source": "a manufactured atom"}
    return ExternalAtom(IDENTITY, **{**values, **changes})


def external_response(atom, **changes):
    """Return a response declaring `atom`, as ``hacc_response`` declares haCC."""
    values = {
        "target": "helium",
        "basis": atom,
        "max_atomic_step": 1e-18,
        "kerr_model": "tdse_native",
        "remainder_scale": 1.0,
        "calibration": TDSECalibration(
            "external",
            "research",
            atom.identity,
            (100e-9, 4e-6),
            source="a manufactured atom",
            limitations=("manufactured",),
        ),
        "sampling": TDSESampling(4),
        "model": "external",
        "atomic_window": TDSEAtomicWindow(duration=8e-15, taper=1e-15),
    }
    return TDSEGasResponse(**{**values, **changes})


def law(k1=1.02, lambda5=LAMBDA5, cubic=0.0, gamma=None, material="He"):
    """Return ``law(fields, spacing)`` with the manufactured provider's currents."""
    currents = alpha_law(
        k1, lambda5=lambda5, cubic=cubic, gamma=gamma, material=material
    )

    def evaluate(fields, spacing):
        first, total = currents(fields, spacing)
        return AtomicResponse(total_current=total, first_order_current=first)

    return evaluate


def make(model_digest=None, identity=IDENTITY, closed_current=True, **parameters):
    """Return the manufactured atom."""
    return LawProvider(
        law(**parameters),
        identity=identity,
        closed_current=closed_current,
        model_digest=model_digest,
    )


def unchecked(response, **changes):
    """Return a record with fields the test session's annotation checker would refuse.

    A caller without that checker can return them, and the binding must refuse them
    itself. The mask is given, so that the adapter need not build another record.
    """
    record = object.__new__(AtomicResponse)
    valid = np.ones(response.total_current.shape, dtype=bool)
    for name in AtomicResponse.__dataclass_fields__:
        value = valid if name == "valid" else getattr(response, name)
        object.__setattr__(record, name, changes.get(name, value))
    return record


FAULTS = {
    "native": ("native", "the atom gives up"),
    "value": ("interface", "a wrong value"),
    "type": ("interface", "a wrong type"),
    "runtime": ("unexpected", "something else"),
    "list": ("contract", "must be a numeric NumPy array"),
    "shape": ("contract", "first_order_current has shape"),
    "dtype": ("contract", "total_current is float32"),
    "nan": ("contract", "total_current is not finite"),
    "mask": ("contract", "marked rows"),
    "mask_dtype": ("contract", "valid is float64"),
    "norm": ("contract", "did not declare"),
    "observable": ("contract", "observables are malformed"),
}
"""Each fault, its classification and words of its message."""


def faulty(fault):
    """Return the manufactured law with one fault in what it does or returns."""
    sound = law()

    def evaluate(fields, spacing):
        good = sound(fields, spacing)
        total, first = good.total_current, good.first_order_current
        ones = np.ones(fields.shape)
        errors = {
            "native": AtomicProviderError("the atom gives up"),
            "value": ValueError("a wrong value"),
            "type": TypeError("a wrong type"),
            "runtime": RuntimeError("something else"),
        }
        if fault in errors:
            raise errors[fault]
        if fault == "exit":
            sys.stderr.write("the manufactured atom exits\n")
            sys.stderr.flush()
            os._exit(9)
        if fault == "print":
            sys.stdout.write("noise from the atom\n")
            sys.stdout.flush()
            return good
        changes = {
            "list": {"total_current": total.tolist()},
            "shape": {"first_order_current": first[:, :-1]},
            "dtype": {"total_current": total.astype(np.float32)},
            "nan": {"total_current": np.where(ones > 0, np.nan, total)},
            "mask": {"valid": np.zeros(fields.shape, dtype=bool)},
            "mask_dtype": {"valid": ones},
            "norm": {"escaped_norm": 0 * ones},
            "observable": {"observables": {"valid": ones}},
        }[fault]
        return unchecked(good, **changes)

    return evaluate


def make_faulty(fault):
    """Return the manufactured atom with one fault."""
    return LawProvider(faulty(fault), identity=IDENTITY, closed_current=True)


def make_nothing():
    """Return what is no provider."""
    return law()


not_callable = "a string"
