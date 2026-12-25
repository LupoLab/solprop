# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Write an atom of your own for the TDSE response (SEP 64).

The TDSE response takes two currents per atom from its atomic model: the total current
and its first order in the field. This module is what a user's own model needs to supply
them. The declaration that names the model in a run is
:class:`solprop.nonlinear.tdse.ExternalAtom`.

A *law* is a function ``law(fields, spacing)`` that returns an :class:`AtomicResponse`.
It is passed to a run as ``tdse_law=``, or wrapped in a :class:`LawProvider` by an
importable *factory*, which runs in a worker process of its own. A model that prepares
something per lattice implements :class:`AtomicProvider` and :class:`AtomicPlan`
instead, for the factory form only; :class:`PlanRequest` is what its plans are built
from. :func:`optmat_first_order` returns the first order of a gas solprop knows,
:func:`available_threads` the threads the atom may use, and an atom raises
:class:`AtomicProviderError` when an evaluation fails.

Every row of `fields` is one independent atom that starts in its ground state at the
first sample. A model keeps no state between calls, a row's result does not depend on
the other rows of its call, and a zero row gives zero currents. The manual page is
``docs/guide/media/tdse.md``.
"""

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np
from jaxtyping import Bool, Float

from solprop._process import thread_budget
from solprop.constants import EPS0, C
from solprop.exceptions import SolpropError
from solprop.physdata import species

__all__ = [
    "AtomicPlan",
    "AtomicProvider",
    "AtomicProviderError",
    "AtomicResponse",
    "Law",
    "LawProvider",
    "PlanRequest",
    "available_threads",
    "optmat_first_order",
]


class AtomicProviderError(SolpropError):
    """An atom's own report that it could not evaluate a call.

    The call is recorded as a failed, charged one with the classification ``native``.
    """


@dataclass(frozen=True, kw_only=True)
class AtomicResponse:
    """Return what an atom did in the fields of one call.

    Its fields are keyword-only, so that the two currents, nearly equal arrays of one
    shape and unit, cannot change places unseen. solprop checks every array when it
    receives the record.

    Attributes
    ----------
    total_current : numpy.ndarray
        Whole-atom current per atom in C m/s, the time derivative of the atom's dipole
        moment, float64 of shape ``(rows, samples)``. For ``p = eps0 alpha E`` with a
        positive polarisability it is ``+dp/dt``.
    first_order_current : numpy.ndarray
        The part of it that is linear in the field, same unit and shape.
    escaped_norm : numpy.ndarray or None
        Expected number of electrons that have left the atom, per atom, between 0 and
        1, same shape; present exactly when the declaration says so.
    valid : numpy.ndarray or None
        Boolean validity of each sample, same shape; ``None`` marks every one valid. A
        false sample fails the call.
    observables : mapping of str to numpy.ndarray
        At most eight further float64 arrays of the same shape for the raw response
        archive, which no source reads. Names match ``[a-z][a-z0-9_]{0,31}`` and are
        none of this record's own.
    units : mapping of str to str
        Units of the observables, by name; an observable without one is archived as
        ``"unspecified"``.
    """

    total_current: Float[np.ndarray, "rows samples"]
    first_order_current: Float[np.ndarray, "rows samples"]
    escaped_norm: Float[np.ndarray, "rows samples"] | None = None
    valid: Bool[np.ndarray, "rows samples"] | None = None
    observables: Mapping[str, Float[np.ndarray, "rows samples"]] = field(
        default_factory=dict
    )
    units: Mapping[str, str] = field(default_factory=dict)


type Law = Callable[[Float[np.ndarray, "rows samples"], float], AtomicResponse]
"""A function of the fields in V/m and the sample spacing in s."""


@dataclass(frozen=True)
class PlanRequest:
    """Describe the calls one plan will serve.

    Attributes
    ----------
    rows : int
        Atoms per call.
    samples : int
        Samples of each row.
    spacing : float
        Sample spacing in s.
    max_step : float
        The response's declared ``max_atomic_step`` in s.
    threads : int
        Threads the plan may use, the run's whole budget.
    """

    rows: int
    samples: int
    spacing: float
    max_step: float
    threads: int


@runtime_checkable
class AtomicPlan(Protocol):
    """Evaluate the calls of one shape and spacing.

    What `memory_bytes` reports counts against the run's memory limit. A plain
    attribute serves for it.
    """

    @property
    def memory_bytes(self) -> int | None:  # numpydoc ignore=RT01
        """Persistent storage of this plan in bytes, or None if it does not know."""
        ...

    def evaluate(self, fields: Float[np.ndarray, "rows samples"]) -> AtomicResponse:
        """Return the currents of every row, each from its ground state.

        Parameters
        ----------
        fields : numpy.ndarray
            Real field in V/m, shape ``(rows, samples)``. With an atomic window it is
            zero at both ends.

        Returns
        -------
        AtomicResponse
            Currents per atom in C m/s.
        """
        ...

    def close(self) -> None:
        """Release what the plan holds."""
        ...


@runtime_checkable
class AtomicProvider(Protocol):
    """Prepare plans of one atomic model; what a factory returns.

    Plain attributes serve for its four properties.
    """

    @property
    def identity(self) -> str:  # numpydoc ignore=RT01
        """The model's own name, which must equal the declared identity."""
        ...

    @property
    def closed_current(self) -> bool:  # numpydoc ignore=RT01
        """The model's closure, which must equal the declaration's."""
        ...

    @property
    def escape_radius(self) -> float | None:  # numpydoc ignore=RT01
        """The radius in m its escaped norm refers to, equal to the declaration's."""
        ...

    @property
    def model_digest(self) -> str | None:  # numpydoc ignore=RT01
        """Digest of the tables and other data that define the model, if any.

        Recorded with the run and compared when it resumes.
        """
        ...

    def plan(self, request: PlanRequest) -> AtomicPlan:
        """Prepare the calls of one shape and spacing.

        Parameters
        ----------
        request : PlanRequest
            Shape, spacing, step ceiling and threads.

        Returns
        -------
        AtomicPlan
            The plan; several may be open at once.
        """
        ...

    def close(self) -> None:
        """Release what the provider holds, after its plans."""
        ...


@dataclass(frozen=True)
class _LawPlan:
    """Call a law at one spacing. It holds nothing between calls."""

    law: Law
    spacing: float
    memory_bytes: int | None = None

    def evaluate(self, fields: Float[np.ndarray, "rows samples"]) -> AtomicResponse:
        """Return the law's response to `fields`."""
        return self.law(fields, self.spacing)

    def close(self) -> None:
        """Do nothing: a law has nothing to release."""


class LawProvider:
    """Serve a law as an :class:`AtomicProvider`: what most factories return.

    Parameters
    ----------
    law : callable
        ``law(fields, spacing)`` of the fields in V/m, shape ``(rows, samples)``, and
        their spacing in s, returning an :class:`AtomicResponse`.
    identity : str
        The declaration's ``declared_identity``.
    closed_current : bool, optional
        The declaration's ``closed_current``.
    escape_radius : float or None, optional
        The declaration's ``escape_radius``, in m.
    model_digest : str or None, optional
        Digest of the data that define the law.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.driver.atomic_provider import (
    ...     AtomicResponse, LawProvider, PlanRequest, optmat_first_order,
    ... )
    >>> def linear(fields, spacing):
    ...     first = optmat_first_order(fields, spacing, "He")
    ...     return AtomicResponse(total_current=first, first_order_current=first)
    >>> provider = LawProvider(linear, identity="linear-helium-1")
    >>> plan = provider.plan(PlanRequest(1, 64, 1e-17, 1e-18, 1))
    >>> plan.evaluate(np.zeros((1, 64))).total_current.shape
    (1, 64)
    """

    def __init__(
        self,
        law: Law,
        *,
        identity: str,
        closed_current: bool = False,
        escape_radius: float | None = None,
        model_digest: str | None = None,
    ) -> None:
        if not callable(law):
            msg = "a LawProvider needs a callable law(fields, spacing)"
            raise TypeError(msg)
        self.identity = identity
        self.closed_current = closed_current
        self.escape_radius = escape_radius
        self.model_digest = model_digest
        self._law = law

    def plan(self, request: PlanRequest) -> AtomicPlan:
        """Bind the law to one spacing.

        Parameters
        ----------
        request : PlanRequest
            What the plan will serve; only its spacing matters to a law.

        Returns
        -------
        AtomicPlan
            A plan that calls the law and reports no memory.
        """
        return _LawPlan(self._law, request.spacing)

    def close(self) -> None:
        """Do nothing: a law has nothing to release."""


def available_threads() -> int:
    """Return how many threads an atom may use, in either form.

    solprop's own pools are idle while an atom is evaluated, so this is the run's whole
    budget; keeping to it is the atom's business.

    Returns
    -------
    int
        At least 1.
    """
    return thread_budget().threads


def optmat_first_order(
    fields: Float[np.ndarray, "rows samples"], spacing: float, material: str
) -> Float[np.ndarray, "rows samples"]:
    """Return the first-order current of a gas atom from its refractive index.

    ``j_1 = F^-1[i omega eps0 alpha*(omega) F[E]]`` with ``alpha`` optmat's per-atom
    susceptibility, which is what the run's own dispersion uses. An atom built on it
    has the medium's linear response exactly, so subtracting it leaves the nonlinear
    current alone.

    Parameters
    ----------
    fields : numpy.ndarray
        Real field in V/m, shape ``(rows, samples)``, treated as periodic: it must be
        zero at both ends, as a run with an atomic window makes it.
    spacing : float
        Sample spacing in s.
    material : str
        An optmat gas, such as ``"He"`` or ``"Ar"``.

    Returns
    -------
    numpy.ndarray
        Current per atom in C m/s, float64, same shape. Outside optmat's wavelength
        range the susceptibility keeps its value at the end of the range.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.driver.atomic_provider import optmat_first_order
    >>> time = (np.arange(1024) - 512) * 2e-17
    >>> field = 1e9 * np.exp(-((time / 2e-15) ** 2)) * np.cos(2.36e15 * time)
    >>> current = optmat_first_order(field[None, :], 2e-17, "He")
    >>> current.shape, bool(np.max(np.abs(current)) < 1e-15)
    ((1, 1024), True)
    """
    samples = fields.shape[-1]
    omega = 2 * math.pi * np.fft.rfftfreq(samples, spacing)
    susceptibility = species(material).susceptibility
    shortest, longest = susceptibility.wavelength_range
    # A rounding inside the range, whose ends the susceptibility may refuse, and above
    # DC, where j_1 is zero whatever the susceptibility.
    top = 2 * math.pi * C / shortest * (1 - 1e-12)
    bottom = 1e12 if math.isinf(longest) else 2 * math.pi * C / longest * (1 + 1e-12)
    alpha = np.asarray(
        susceptibility.susceptibility(np.clip(omega, bottom, top)),
        dtype=np.complex128,
    )
    spectrum = 1j * omega * EPS0 * np.conj(alpha) * np.fft.rfft(fields, axis=-1)
    return np.fft.irfft(spectrum, n=samples, axis=-1)
