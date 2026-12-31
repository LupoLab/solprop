# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Assemble the TDSE response's macroscopic source at one evaluation (SEP 49).

The host source both backends call: from the lab-frame modal field to the nodal fields
(:func:`node_fields`) and the ones the atomic binding takes (:func:`drive_fields`, the
same unless the response has a drive band), from the binding's unscaled microscopic
histories to the macroscopic polarisation, current and edge arrays
(:func:`atomic_sources`, :func:`atomic_edge_source`), and from those to the projected
spectral source with its diagnostics (:func:`project_atomic_sources`). Each backend then
applies the spectral collar, its in-stage absorber term and, in the interaction
formulation, its inverse propagator, as for every source. It imports nothing from
either backend.

The gated, edge-free source (SEP 26) multiplies the remainder current ``S`` by its gate
``g`` before the transform and subtracts the edge term ``DFT[g' S] / (i omega)`` on the
active bins, so that the current is held after the window instead of switched off.
``S`` is the total current less its first order for the native remainder
(``tdse_native`` and ``optmat_complement``), and less its third order too for a cubic
replacement with an atomic window (argon TDCIS). The complement (SEP 56 section 4.7)
also takes the model's declared share of optmat's Kerr response out of ``S`` before
the gate, so the gate and the edge term act on the difference.

A window with ``continuation="escaped_electrons"`` (SEP 60) adds the current of the
electrons the atom had freed by the window's end, which the held source leaves out:
:func:`atomic_continuation_source` forms its rate from the provider's escaped norm and
the driving field, and :func:`project_atomic_sources` adds its transform over
``i omega`` beside the edge term's.

The TDSE route is one linear polarisation on a field grid
(``PropagationProblem._check_tdse``), so every transform here is the real-to-complex one
and the polarisation axis has length one. It carries one HE_11 mode or HE_11 to HE_1M of
one capillary (SEP 63): the atom at a node is driven by the sum of every mode's field
there, and its one current is projected onto each mode with that mode's profile and
power weight. Every array here is therefore over the modes or over the nodes, and an
evaluation calls the atom once per node whatever the number of modes.

:class:`EvaluationLog` keeps what both backends record of a run's evaluations: the last
one, and the extrema of the per-mode embedded indicator over the accepted trials.
"""

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import cast

import numpy as np
from jaxtyping import Bool, Complex, Float, Int
from scipy import fft as _fft

from solprop import fourier
from solprop.constants import CHARGE_MASS_RATIO
from solprop.exceptions import BackendError
from solprop.translate.linop import power_weight_at
from solprop.translate.problem import PropagationProblem
from solprop.translate.routes import tdse_descriptor, tdse_of
from solprop.translate.stage import StageScalars
from solprop.translate.tdse import (
    TDSEDescriptor,
    TDSEPurpose,
    TDSEResult,
    band_rule_record,
    drive_band_weight,
    lattice_times,
    waveform_identity,
)
from solprop.translate.tdse_source import (
    STEADY_CURRENT_CERTIFICATE_LIMIT,
    continuation_node_record,
    steady_current_certificate,
)

__all__ = [
    "FFT_ERROR_CONSTANT",
    "EvaluationLog",
    "atomic_continuation_source",
    "atomic_edge_source",
    "atomic_sources",
    "drive_fields",
    "node_fields",
    "project_atomic_sources",
    "source_record",
    "window_field_share",
]

FFT_ERROR_CONSTANT = 8.0
"""Constant ``c_F`` of the forward FFT's normwise relative bound ``c_F eps log2 N``.

Higham (2002), Theorem 24.2: a radix-2 Cooley-Tukey transform with twiddles accurate
to ``mu`` has ``||y - fl(y)|| / ||y|| <= log2(N) eta / (1 - log2(N) eta)``,
``eta = mu + gamma_4 (sqrt 2 + mu)``, about ``3.4 eps`` per level with correctly
rounded twiddles. A radix-3 or radix-5 butterfly does more operations per level, but
spans ``log2 3`` or ``log2 5`` levels of ``log2 N``; 8 covers the 2-, 3- and
5-smooth sizes solprop's lattices use (SEP 26 section 4.5). The SEP 26 T3 test
measures the constant at a power-of-two and at a ``2^a 3^b 5^c`` size; any other size
is flagged in the diagnostic as unqualified. doi:10.1137/1.9780898718027
"""


def _modal_amplitudes(
    problem: PropagationProblem,
    lab: Complex[np.ndarray, "n_modes n_pol n_omega"],
) -> Float[np.ndarray, "n_modes n_to"]:
    """Return the modal time series on the fine lattice, without the pad scale.

    - ``lab``: lab-frame modal spectrum in the square root of watts.
    - Returns: the raw inverse transform of the spectrum placed on the fine grid's
      bins, ``n_t / n_to`` times the physical amplitude.
    """
    grids = problem.grids
    n_modes = lab.shape[0]
    if lab.shape[1] != 1:
        raise BackendError("the TDSE source takes one polarisation")
    fine = np.zeros((n_modes, fourier.n_omega_for(grids.n_to, "field")), np.complex128)
    fine[:, grids.crop_index] = lab.reshape(n_modes, -1)
    return fourier.inverse(fine, kind="field")


def node_fields(
    problem: PropagationProblem,
    lab: Complex[np.ndarray, "n_modes n_pol n_omega"],
    bundle: StageScalars,
) -> Float[np.ndarray, "n_nodes n_to"]:
    """Synthesise the real field at every radial node, as the atomic binding takes it.

    Step 1 of an evaluation: the lab-frame modal spectrum, its input noise already
    added, is placed on the fine grid's bins with no scale (the pad scale is inside
    ``transform.synthesis``), transformed to time and synthesised on the nodes with the
    taper scale at the evaluation's position (``kernel-contract.md`` sections 4 and 5).
    With several modes a node's field is the sum of every mode's field there.

    Parameters
    ----------
    problem : PropagationProblem
        A TDSE problem.
    lab : numpy.ndarray
        Lab-frame modal spectrum in the square root of watts, shape
        ``(n_modes, 1, n_omega)``.
    bundle : StageScalars
        Scalars at the evaluation's position; its ``taper_scale`` is read.

    Returns
    -------
    numpy.ndarray
        C-contiguous float64 fields in V/m, shape ``(n_nodes, n_to)``.

    Raises
    ------
    BackendError
        If the spectrum has more than one polarisation.
    """
    modal_t = _modal_amplitudes(problem, lab)
    scaled = problem.transform.synthesis * bundle.taper_scale
    return np.ascontiguousarray(np.tensordot(scaled, modal_t, axes=([1], [0])))


def drive_fields(
    problem: PropagationProblem,
    lab: Complex[np.ndarray, "n_modes n_pol n_omega"],
    bundle: StageScalars,
    whole: Float[np.ndarray, "n_nodes n_to"],
) -> Float[np.ndarray, "n_nodes n_to"]:
    """Return the nodal fields that drive the atom at one evaluation.

    Without a drive band this is ``whole`` itself. With one
    (:class:`solprop.nonlinear.tdse.TDSEDriveBand`), the lab-frame spectrum is
    multiplied by the band's weight before the synthesis of :func:`node_fields`, so
    the atom sees the field below the band's stop frequency only.

    Parameters
    ----------
    problem : PropagationProblem
        A TDSE problem.
    lab : numpy.ndarray
        Lab-frame modal spectrum in the square root of watts, shape
        ``(n_modes, 1, n_omega)``.
    bundle : StageScalars
        Scalars at the evaluation's position.
    whole : numpy.ndarray
        ``node_fields(problem, lab, bundle)``, in V/m.

    Returns
    -------
    numpy.ndarray
        C-contiguous float64 fields in V/m, shape ``(n_nodes, n_to)``.

    Raises
    ------
    BackendError
        If the problem has no TDSE descriptor.
    """
    descriptor = tdse_descriptor(problem.route)
    if descriptor is None:
        raise BackendError("atomic source assembly requires a TDSE descriptor")
    band = descriptor.response.drive_band
    if band is None:
        return whole
    weight = drive_band_weight(band, problem.grids.omega)
    return node_fields(problem, lab * weight, bundle)


def window_field_share(
    problem: PropagationProblem,
    lab: Complex[np.ndarray, "n_modes n_pol n_omega"],
    fields: Float[np.ndarray, "n_nodes n_to"],
) -> dict[str, object] | None:
    r"""Record how much of each mode's field lies outside the atomic window's plateau.

    The atomic window is fixed in one co-moving frame and higher modes trail HE_11 in
    it. Light outside the plateau keeps its linear propagation and loses its bound
    nonlinear response, so this is a record of what the source leaves out, with no
    threshold and no claim that a small share is harmless (SEP 63 section 4.7).

    A share is ``sum a_m(t)^2`` over the samples before (``leading``) or after
    (``trailing``) the plateau ``o_- <= t_n <= o_+``, over the same sum on the whole
    lattice, with ``a_m`` the modal amplitude of the field that drives the atom: after
    a drive band and before the window's gate. It is a measure of the field and not of
    energy, which needs the frequency-dependent power weight. The ``field`` entry is
    the same with ``sum_q A_q E(r_q, t)^2``, ``A_q`` the rule's area weights.

    Parameters
    ----------
    problem : PropagationProblem
        A TDSE problem.
    lab : numpy.ndarray
        Lab-frame modal spectrum in the square root of watts, shape
        ``(n_modes, 1, n_omega)``, as given to :func:`node_fields`.
    fields : numpy.ndarray
        :func:`drive_fields`'s array for the same spectrum, in V/m.

    Returns
    -------
    dict or None
        ``modes``, one entry a mode, and ``field``, each a mapping of ``leading`` and
        ``trailing``. An entry is ``None`` where its sum is at or below the rounding
        floor of the state's transform, ``(c_F eps log2 N)^2`` of the sum over every
        mode: HE_12 is exactly empty at an HE_11 launch. ``None`` altogether for a run
        without an atomic window.

    Raises
    ------
    BackendError
        If the problem has no TDSE descriptor.
    """
    descriptor = tdse_descriptor(problem.route)
    if descriptor is None:
        raise BackendError("the window's field share requires a TDSE descriptor")
    window = descriptor.atomic_window
    if window is None:
        return None
    band = descriptor.response.drive_band
    driven = lab if band is None else lab * drive_band_weight(band, problem.grids.omega)
    times = lattice_times(descriptor.samples, descriptor.spacing)
    _, one_low, one_high, _ = window.gate
    sides = {"leading": times < one_low, "trailing": times > one_high}
    relative = (
        FFT_ERROR_CONSTANT
        * float(np.finfo(float).eps)
        * math.ceil(math.log2(descriptor.samples))
    )
    squared = _modal_amplitudes(problem, driven) ** 2
    floor = relative**2 * float(np.sum(squared))
    weights = problem.transform.node_weights
    return {
        "modes": [_shares(power, sides, floor) for power in squared],
        "field": None if weights is None else _shares(weights @ fields**2, sides, 0.0),
    }


def _shares(
    power: Float[np.ndarray, " n_to"],
    sides: Mapping[str, Bool[np.ndarray, " n_to"]],
    floor: float,
) -> dict[str, float] | None:
    """Return each side's share of one squared waveform, or None below `floor`."""
    total = float(np.sum(power))
    if total <= floor:
        return None
    return {side: float(np.sum(power[at])) / total for side, at in sides.items()}


def _project(
    values: Float[np.ndarray, "n_nodes 1 n_to"],
    projection: Float[np.ndarray, "n_modes n_nodes"],
    taper: float,
) -> Float[np.ndarray, "n_modes 1 n_to"]:
    """Project nodal values onto the modes, dividing by the taper scale."""
    return np.tensordot(projection / taper, values, axes=([1], [0]))


def _to_frequency(
    values: Float[np.ndarray, "n_modes 1 n_to"], crop_index: Int[np.ndarray, " n_omega"]
) -> Complex[np.ndarray, "n_modes 1 n_omega"]:
    """Transform modal values to frequency and gather the coarse bins, unscaled.

    The crop scale is inside the prefactor and the current numerator.
    """
    n_modes = values.shape[0]
    spectrum = fourier.forward(values.reshape(n_modes, -1), kind="field")
    return spectrum[..., crop_index].reshape(n_modes, 1, -1)


def _cubic_polarisation(
    fields: Float[np.ndarray, "n_nodes n_to"],
    problem: PropagationProblem,
    bundle: StageScalars,
) -> Float[np.ndarray, "n_nodes 1 n_to"]:
    """Return the compiled Kerr polarisation that stands beside the atom's current.

    ``P = eps0 chi3 rho E^3 w(t)`` in C/m², with the temporal collar ``w``: the real
    cubic of a field grid, the only term the TDSE route admits beside the atom. The
    compiled ``chi3`` is optmat's for both policies. ``optmat_cubic`` subtracts the
    atom's own third order; ``optmat_complement`` keeps it and subtracts the model's
    share of this term where the atom is driven (:func:`_model_cubic`).
    """
    # A validated problem (``PropagationProblem.validate``) holds this real cubic for
    # both policies, and no plasma, Raman or dispersive Kerr term beside it.
    kerr = problem.responses.kerr_coefficients
    assert kerr is not None
    values = fields[:, None, :]
    polarisation = kerr.coefficient * bundle.kerr_density * values**2 * values
    return polarisation * problem.grids.t_window_fine


@dataclass(frozen=True)
class _ModelCubic:
    """Hold the Kerr current the complement subtracts, on the full lattice.

    Attributes
    ----------
    current : numpy.ndarray
        ``rho r eps0 chi3 d/dt E_d^3`` in A/m², zero outside an atomic window.
    magnitude : numpy.ndarray
        An operand of the rounding floors, in A/m²: the current's absolute value plus
        the bound on the rounding error of its spectral derivative divided by
        ``eps``. A floor multiplies its operands by ``eps`` and its own count, so it
        then counts that error whole, at every sample.
    """

    current: Float[np.ndarray, "n_nodes n_to"]
    magnitude: Float[np.ndarray, "n_nodes n_to"]


def _model_cubic(
    fields: Float[np.ndarray, "n_nodes n_to"] | None,
    result: TDSEResult,
    problem: PropagationProblem,
    bundle: StageScalars,
) -> _ModelCubic | None:
    """Return the Kerr current that ``optmat_complement`` takes out of the atom's.

    The model holds the share ``r`` (``cubic_ratio``) of optmat's Kerr coefficient.
    Optmat's whole term acts on the whole field (:func:`_cubic_polarisation`), so the
    model's share is subtracted where the atom supplies it: the instantaneous Kerr
    current ``rho r eps0 chi3 d/dt E_d^3`` of the rows ``E_d`` the provider received,
    which are the drive fields multiplied by the atomic window's gate on the window's
    samples, or the drive fields themselves without a window (SEP 56 section 4.7).
    The derivative is spectral on those rows' own lattice: with a window the cube
    vanishes at both of its ends, and without one the drive is periodic on the
    lattice, so in neither case does the periodic derivative meet a step.

    - ``fields``: the fields that drove the atom, in V/m, as :func:`atomic_sources`
      takes them; None only where a caller of another policy has none to give.
    - ``result``: the atom's result for those fields; its input identity is checked.
    - Returns: the current and its rounding operand, or None for every other policy.
    - Raises: ``BackendError`` if the complement is given no fields, fields of
      another shape than the lattice, or other fields than the result's.
    """
    descriptor = tdse_descriptor(problem.route)
    assert descriptor is not None
    if descriptor.kerr_model != "optmat_complement":
        return None
    shape = (problem.transform.n_nodes, descriptor.samples)
    if fields is None or fields.shape != shape:
        raise BackendError(
            "optmat_complement requires the fields that drove the atom, on the "
            "response lattice"
        )
    if result.input_identity != waveform_identity(fields):
        raise BackendError(
            "optmat_complement was given other fields than the ones that drove the atom"
        )
    ratio = descriptor.response.cubic_ratio
    kerr = problem.responses.kerr_coefficients
    assert ratio is not None and kerr is not None
    window, gate = descriptor.atomic_window, descriptor.source_gate()
    if window is None or gate is None:
        span, rows = slice(None), fields
    else:
        # Exactly the product the binding passes to the provider.
        span = slice(window.first, window.last + 1)
        rows = fields[:, span] * gate[span]
    cube = rows**2 * rows
    samples = cube.shape[-1]
    omega = 2 * math.pi * _fft.rfftfreq(samples, descriptor.spacing)
    # The Nyquist bin of an even lattice has no derivative of a real signal; an
    # odd lattice has no such bin and keeps its last one.
    omega[-1] *= samples % 2
    derivative = _fft.irfft(1j * omega * _fft.rfft(cube, axis=-1), n=samples, axis=-1)
    # Rounding of the derivative, over eps. The forward transform's error is at most
    # ``c_F eps log2 N ||cube||_2`` (FFT_ERROR_CONSTANT) and the multiplication
    # carries it by at most the Nyquist frequency; the inverse transform's and the
    # multiplication's own are relative to the derivative. Their sum bounds the
    # 2-norm of the error along the row, and so the error at every sample. Held at
    # every sample it bounds a sum of the error under any weights (the gate, its
    # derivative), whose 1-norm is at least their 2-norm. A length that is not
    # 2-, 3- and 5-smooth is outside the constant's assumption, and the diagnostic
    # says so (:func:`_edge_diagnostic`).
    depth = FFT_ERROR_CONSTANT * math.ceil(math.log2(samples))
    allowance = depth * math.pi / descriptor.spacing * np.linalg.norm(cube, axis=-1) + (
        depth + 1
    ) * np.linalg.norm(derivative, axis=-1)
    scale = ratio * kerr.coefficient * bundle.kerr_density
    current = np.zeros(shape)
    magnitude = np.zeros(shape)
    current[:, span] = scale * derivative
    magnitude[:, span] = abs(scale) * (np.abs(derivative) + allowance[:, None])
    return _ModelCubic(current, magnitude)


def _held(
    result: TDSEResult,
    descriptor: TDSEDescriptor,
    bundle: StageScalars,
    cubic: _ModelCubic,
) -> Float[np.ndarray, "n_nodes n_to"]:
    """Return the complement's scaled source before its gate, in A/m².

    ``rho s (J - j_1) - rho r eps0 chi3 d/dt E_d^3``: the gate and the edge term of
    SEP 26 act on this difference.
    """
    scaled = (
        bundle.density * descriptor.remainder_scale * _remainder(result, descriptor)
    )
    return scaled - cubic.current


def _remainder(
    result: TDSEResult, descriptor: TDSEDescriptor
) -> Float[np.ndarray, "n_nodes n_to"]:
    """Return the unscaled remainder ``S`` of one evaluation.

    - Returns: ``J - j_1`` for the native remainder (``tdse_native`` and
      ``optmat_complement``) and ``J - j_1 - j_3`` for a cubic replacement, in C m/s
      per atom. The complement's subtracted Kerr current is macroscopic and is taken
      off after the scaling (:func:`_held`).
    """
    # These are the unscaled shadows of the same discrete map. Scaling either
    # before subtraction restores a large linear/cubic artifact to the residual.
    remainder = result.total_current - result.first_order_current
    if not descriptor.native_remainder:
        if result.third_order_current is None or 3 not in result.shadow_orders:
            raise BackendError("cubic replacement requires the third-order current")
        remainder = remainder - result.third_order_current
    return remainder


def atomic_sources(
    fields: Float[np.ndarray, "n_nodes n_to"],
    result: TDSEResult,
    problem: PropagationProblem,
    bundle: StageScalars,
    *,
    whole: Float[np.ndarray, "n_nodes n_to"] | None = None,
) -> tuple[
    Float[np.ndarray, "n_nodes 1 n_to"],
    Float[np.ndarray, "n_nodes 1 n_to"],
]:
    """Subtract discrete shadows and apply the declared density and scales once.

    Parameters
    ----------
    fields : numpy.ndarray
        Chronological real physical fields in V/m that drove the atom, shape
        ``(n_nodes, n_to)``.
    result : TDSEResult
        Owning microscopic SI histories for these exact inputs.
    problem : PropagationProblem
        Compiled optical and atomic scientific specification.
    bundle : StageScalars
        Density and other scalars at this evaluation's absolute position.
    whole : numpy.ndarray or None
        The whole nodal fields in V/m, from which the optmat Kerr term of
        ``optmat_cubic`` or ``optmat_complement`` is formed; None when the atom was
        driven by the whole field. They differ from ``fields`` only under a drive
        band.

    Returns
    -------
    tuple of numpy.ndarray
        Polarisation in C/m² and current in A/m², each with a scalar component
        axis. These new arrays never alias or mutate the provider's histories.

    Raises
    ------
    BackendError
        If an identity, shape or required observable does not match the model.
    """
    descriptor = tdse_descriptor(problem.route)
    if descriptor is None:
        raise BackendError("atomic source assembly requires a TDSE descriptor")
    if (
        result.configuration_identity != descriptor.identity
        or result.input_identity != waveform_identity(fields)
        or result.total_current.shape != fields.shape
    ):
        raise BackendError("TDSE result does not identify this configuration and field")
    cubic = _model_cubic(fields, result, problem, bundle)
    if cubic is not None:
        # The complement: the model's Kerr share leaves the atom's current before
        # the gate, which then acts on the difference.
        held = _held(result, descriptor, bundle, cubic)
        current = (held * _source_gate(problem))[:, None, :]
    else:
        remainder = _remainder(result, descriptor)
        if descriptor.gated:
            # Gate the subtracted source before its finite-record FFT. Applying a
            # spectral mask afterwards cannot undo endpoint leakage already in
            # band. The owning provider histories remain unchanged. An atomic
            # window's gate replaces the grid collar: it is the same gate that
            # tapered the drive, so the source vanishes wherever the atom was not
            # driven (SEP 20, 4.6). An optmat cubic term beside the atom's current
            # is never gated.
            remainder = remainder * _source_gate(problem)
        current = bundle.density * descriptor.remainder_scale * remainder[:, None, :]
    if descriptor.kerr_model == "tdse_shadow":
        if result.third_order_dipole is None or descriptor.cubic_scale is None:
            raise BackendError("tdse_shadow requires the third-order charge dipole")
        polarisation = (
            bundle.density
            * descriptor.cubic_scale
            * result.third_order_dipole[:, None, :]
        )
    elif descriptor.kerr_model in ("optmat_cubic", "optmat_complement"):
        polarisation = _cubic_polarisation(
            fields if whole is None else whole, problem, bundle
        )
    else:
        polarisation = np.zeros_like(current)
    # The existing in-stage field absorber remains separate. An explicit source
    # gate modifies only this macroscopic source, never the raw atomic histories.
    if not np.all(np.isfinite(current)) or not np.all(np.isfinite(polarisation)):
        raise BackendError("TDSE source assembly produced a non-finite value")
    return polarisation, current


def atomic_edge_source(
    result: TDSEResult,
    problem: PropagationProblem,
    bundle: StageScalars,
    *,
    fields: Float[np.ndarray, "n_nodes n_to"] | None = None,
) -> Float[np.ndarray, "n_nodes 1 n_to"] | None:
    """Form a gated source's edge array ``g' S``, scaled exactly as its current.

    ``S`` is the same unscaled remainder :func:`atomic_sources` gates (``J - j_1``
    for the native remainder, ``J - j_1 - j_3`` for a windowed cubic replacement),
    ``g'`` the analytic derivative of the same gate (SEP 26 section 4.2), and density
    and ``remainder_scale`` enter once, as for the current. The gate is never
    differentiated numerically. For ``optmat_complement`` the array is ``g'`` times
    the same difference :func:`atomic_sources` gates, the scaled remainder less the
    model's share of optmat's Kerr current.

    Parameters
    ----------
    result : TDSEResult
        Owning microscopic SI histories, already matched to this configuration.
    problem : PropagationProblem
        Compiled optical and atomic scientific specification.
    bundle : StageScalars
        Density and other scalars at this evaluation's absolute position.
    fields : numpy.ndarray or None, optional
        The fields in V/m that drove the atom, as :func:`atomic_sources` takes
        them. Required for ``optmat_complement``, which forms its subtracted Kerr
        current from them; unused by the other policies.

    Returns
    -------
    numpy.ndarray or None
        ``rho s g'(t) S(t)`` in A/(m² s), shape ``(n_nodes, 1, n_to)``, for
        a gated source; None for a cubic replacement on the full lattice, which has
        no gate.

    Raises
    ------
    BackendError
        If the descriptor is absent, the result is not this configuration's or
        lacks a third order a cubic replacement needs, the complement is given no
        fields, or the array is not finite.
    """
    descriptor = tdse_descriptor(problem.route)
    if descriptor is None:
        raise BackendError("atomic edge assembly requires a TDSE descriptor")
    if not descriptor.gated:
        return None
    if (
        result.configuration_identity != descriptor.identity
        or result.total_current.shape[-1] != descriptor.samples
    ):
        raise BackendError("TDSE result does not identify this configuration")
    cubic = _model_cubic(fields, result, problem, bundle)
    if cubic is not None:
        held = _held(result, descriptor, bundle, cubic)
        edge = (held * descriptor.source_gate_derivative())[:, None, :]
    else:
        remainder = _remainder(result, descriptor)
        edge = (
            bundle.density
            * descriptor.remainder_scale
            * (remainder * descriptor.source_gate_derivative())[:, None, :]
        )
    if not np.all(np.isfinite(edge)):
        raise BackendError("TDSE edge assembly produced a non-finite value")
    return edge


def _held_norm(
    fields: Float[np.ndarray, "n_nodes n_to"],
    result: TDSEResult,
    descriptor: TDSEDescriptor,
) -> Float[np.ndarray, "n_nodes n_to"]:
    """Return ``n-bar``: the escaped norm inside the window, held from its last sample.

    - Returns: a new array, the result's ``escaped_norm`` up to the window's last
      sample ``t_w`` and its value there on every later one (SEP 60 section 4.3).
    - Raises ``BackendError`` when the result is another configuration's, carries no
      escaped norm, or the fields have another shape.
    """
    window = descriptor.atomic_window
    assert window is not None
    if (
        result.configuration_identity != descriptor.identity
        or result.total_current.shape[-1] != descriptor.samples
    ):
        raise BackendError("TDSE result does not identify this configuration")
    if result.escaped_norm is None:
        raise BackendError(
            "continuation='escaped_electrons' requires the provider's escaped norm"
        )
    if fields.shape != result.escaped_norm.shape:
        raise BackendError("TDSE driving fields disagree with the escaped norm")
    held = np.array(result.escaped_norm, dtype=np.float64, copy=True)
    held[:, window.last + 1 :] = held[:, window.last, None]
    return held


def atomic_continuation_source(
    fields: Float[np.ndarray, "n_nodes n_to"],
    result: TDSEResult,
    problem: PropagationProblem,
    bundle: StageScalars,
) -> Float[np.ndarray, "n_nodes 1 n_to"] | None:
    r"""Form the rate of the escaped electrons' current that the window leaves out.

    ``rho s (e^2 / m_e) c nbar E_d`` (SEP 60 section 4.3): ``nbar`` is the provider's
    escaped norm inside the window and its value at the window's last sample after
    it, ``E_d`` the field that drove the atom and ``c = g_L (1 - g^2)`` from the
    window's centre, zero before it. The window gates the drive and the source, so it
    keeps this rate with weight ``g^2``; ``c`` is the rest, up to the lattice's own
    collar ``g_L``. Density and ``remainder_scale`` enter once, as for the current.
    Neither gate is differentiated.

    Parameters
    ----------
    fields : numpy.ndarray
        The fields in V/m that drove the atom (:func:`drive_fields`), before the
        window's gate, shape ``(n_nodes, n_to)``.
    result : TDSEResult
        Owning microscopic histories, with the provider's escaped norm.
    problem : PropagationProblem
        Compiled optical and atomic scientific specification.
    bundle : StageScalars
        Density and other scalars at this evaluation's absolute position.

    Returns
    -------
    numpy.ndarray or None
        The rate in A/(m² s), shape ``(n_nodes, 1, n_to)``; None unless the window's
        continuation is ``"escaped_electrons"``.

    Raises
    ------
    BackendError
        If the descriptor is absent, the result is not this configuration's or these
        fields', has no escaped norm, or the array is not finite.
    """
    descriptor = tdse_descriptor(problem.route)
    if descriptor is None:
        raise BackendError("atomic continuation assembly requires a TDSE descriptor")
    weight = descriptor.continuation_weight()
    if weight is None:
        return None
    held = _held_norm(fields, result, descriptor)
    # The term's field must be the one that drove the atom: under a drive band the
    # whole field is another waveform, and the window's weights would not add to one.
    if result.input_identity != waveform_identity(fields):
        raise BackendError("TDSE result does not identify this configuration and field")
    scale = bundle.density * descriptor.remainder_scale * CHARGE_MASS_RATIO
    rate = scale * (weight * held * fields)[:, None, :]
    if not np.all(np.isfinite(rate)):
        raise BackendError("TDSE continuation assembly produced a non-finite value")
    return rate


def _source_gate(problem: PropagationProblem) -> Float[np.ndarray, " n_to"]:
    """Return the temporal gate of a gated source.

    - Returns: the atomic window's gate when one is set, else the fine temporal collar,
      shape ``(n_to,)``.
    """
    descriptor = tdse_descriptor(problem.route)
    gate = None if descriptor is None else descriptor.source_gate()
    return problem.grids.t_window_fine if gate is None else gate


def _project_spectrum(
    values: Float[np.ndarray, "n_nodes 1 n_to"],
    projection: Float[np.ndarray, "n_modes n_nodes"],
    problem: PropagationProblem,
    bundle: StageScalars,
) -> Complex[np.ndarray, "n_modes 1 n_omega"]:
    """Apply the same modal projection and unscaled crop to either source.

    - ``values``: nodal P or J source, shape ``(n_nodes, 1, n_to)``, in C/m² or A/m².
    - Returns: raw FFT source, shape ``(n_modes, 1, n_omega)`` before source factors.
    """
    projected = _project(values, projection, bundle.taper_scale)
    return _to_frequency(projected, problem.grids.crop_index)


def _levels(
    values: Complex[np.ndarray, "n_modes 1 n_omega"]
    | Float[np.ndarray, "n_modes 1 n_omega"],
) -> Float[np.ndarray, " n_levels"]:
    """Return the norm over every mode and bin, followed by each mode's own.

    - ``values``: a spectrum, or its per-bin rounding bound.
    - Returns: ``n_modes + 1`` norms, so that a weak mode's error is not hidden in the
      whole's (SEP 63 section 4.6).
    """
    return np.array(
        [float(np.linalg.norm(values)), *(float(np.linalg.norm(one)) for one in values)]
    )


def _roundoff_floor(
    magnitudes: Float[np.ndarray, "n_nodes 1 n_to"],
    projection: Float[np.ndarray, "n_modes n_nodes"],
    factor: Complex[np.ndarray, "n_modes 1 n_omega"]
    | Float[np.ndarray, "n_modes 1 n_omega"],
    problem: PropagationProblem,
    bundle: StageScalars,
) -> Float[np.ndarray, " n_levels"]:
    """Bound operand cancellation through absolute projection and Fourier sums.

    - ``magnitudes``: the sum of absolute microscopic operands after density and
      calibration, in C/m² or A/m².
    - ``factor``: P or J spectral factor including crop scale, shape ``(n_modes, 1,
      n_omega)``.
    - Returns: the nonnegative absolute rounding floors of :func:`_levels`, in
      spectral derivative norm units.
    """
    scaled, accumulation = _roundoff_terms(
        magnitudes, projection, factor, problem, bundle
    )
    return _levels(scaled) * accumulation / (1 - accumulation)


def _roundoff_terms(
    magnitudes: Float[np.ndarray, "n_nodes 1 n_to"],
    projection: Float[np.ndarray, "n_modes n_nodes"],
    factor: Complex[np.ndarray, "n_modes 1 n_omega"]
    | Float[np.ndarray, "n_modes 1 n_omega"],
    problem: PropagationProblem,
    bundle: StageScalars,
) -> tuple[Float[np.ndarray, "n_modes 1 n_omega"], float]:
    """Return the per-bin absolute operand bound and the relative accumulation.

    Both feed :func:`_roundoff_floor`; the accumulation is ``operations * eps``.
    """
    absolute_projected = _project(
        magnitudes, np.abs(projection), abs(bundle.taper_scale)
    )
    # A Fourier coefficient is bounded by the temporal L1 sum. Keep the raw
    # operands in this bound: using the already cancelled remainder would hide
    # precisely the weak-field loss of significance the diagnostic must flag.
    spectral_bound = np.sum(absolute_projected, axis=-1, keepdims=True)
    scaled = np.abs(factor * problem.grids.omega_window) * spectral_bound
    # Account conservatively for subtraction/scaling, the node reduction and
    # radix-transform depth. This is a floating-point indicator, not a bound on
    # the native atomic integration, spectral truncation or physical model.
    operations = 8 + 2 * projection.shape[1] + 5 * np.ceil(np.log2(problem.grids.n_to))
    descriptor = tdse_descriptor(problem.route)
    if descriptor is not None and descriptor.gated:
        # The gate's multiplication.
        operations += 1
    return scaled, float(operations * np.finfo(float).eps)


def _inverse_i_omega(problem: PropagationProblem) -> Complex[np.ndarray, " n_omega"]:
    """Return ``1 / (i omega)`` on the active bins and zero elsewhere.

    - ``problem``: coarse frequencies in rad/s and the active mask; every active bin is
      above ``omega_min / 2 > 0``, so no division by zero occurs.
    - Returns: ``-i / omega`` in s on active bins, exactly zero elsewhere, shape
      ``(n_omega,)``.
    """
    grids = problem.grids
    inverse = np.zeros(grids.n_omega, dtype=np.complex128)
    inverse[grids.active_mask] = -1j / grids.omega[grids.active_mask]
    return inverse


@dataclass(frozen=True)
class _CurrentOperands:
    """Hold one evaluation's nodal current operands for every projection.

    Attributes
    ----------
    current : numpy.ndarray
        Scaled (gated) remainder current, shape ``(n_nodes, 1, n_to)``.
    edge : numpy.ndarray or None
        Scaled ``g' S`` of a gated source.
    magnitude : numpy.ndarray
        Absolute operands of today's floor, ``|rho s| |g| (|J| + |j_1|)``, with
        ``|j_3|`` added for a cubic replacement and the operand of the subtracted
        Kerr current (:class:`_ModelCubic`) for the complement.
    edge_magnitude, derivative_magnitude : numpy.ndarray or None
        ``|rho s| |g'| (|J| + |j_1|)`` and ``|rho s| delta g' (|J| + |j_1|)``, with
        ``|j_3|`` or the complement's operand added in the same way.
    factor : numpy.ndarray
        Current factor, shape ``(n_modes, 1, n_omega)``.
    inverse : numpy.ndarray or None
        ``1 / (i omega)`` on active bins, for a gated source.
    continuation : numpy.ndarray or None
        :func:`atomic_continuation_source`'s rate, for a continued source.
    continuation_magnitude, weight_magnitude : numpy.ndarray or None
        Its absolute value, ``|rho s| (e^2/m_e) c |nbar| |E_d|``, and the same with
        the rounding bound of ``c`` in its place.
    """

    current: Float[np.ndarray, "n_nodes 1 n_to"]
    edge: Float[np.ndarray, "n_nodes 1 n_to"] | None
    magnitude: Float[np.ndarray, "n_nodes 1 n_to"]
    edge_magnitude: Float[np.ndarray, "n_nodes 1 n_to"] | None
    derivative_magnitude: Float[np.ndarray, "n_nodes 1 n_to"] | None
    factor: Float[np.ndarray, "n_modes 1 n_omega"]
    inverse: Complex[np.ndarray, " n_omega"] | None
    continuation: Float[np.ndarray, "n_nodes 1 n_to"] | None = None
    continuation_magnitude: Float[np.ndarray, "n_nodes 1 n_to"] | None = None
    weight_magnitude: Float[np.ndarray, "n_nodes 1 n_to"] | None = None


@dataclass(frozen=True)
class _CurrentPart:
    """Hold the current's spectra and floors under one projection.

    Attributes
    ----------
    truncating : numpy.ndarray
        ``X``, the raw transform of the projected gated current.
    edge : numpy.ndarray or None
        ``E / (i omega)`` of a gated source, zero off the active bins.
    source : numpy.ndarray
        The current's contribution after its factor: ``factor (X - E/(i omega))``
        for a gated source, with ``+ K/(i omega)`` inside the bracket for a
        continued one, and ``factor X`` for an ungated one.
    floor : numpy.ndarray
        Its rounding floors (:func:`_levels`), the edge term's and the continuation's
        included.
    bounds : tuple of numpy.ndarray or None
        Per-bin bounds of ``c X``, the edge term, and the division and subtraction.
    continuation : numpy.ndarray or None
        ``K / (i omega)`` of a continued source, zero off the active bins.
    continuation_bounds : tuple of numpy.ndarray or None
        Per-bin bounds of the continuation's transform, and of its division and
        addition.
    """

    truncating: Complex[np.ndarray, "n_modes 1 n_omega"]
    edge: Complex[np.ndarray, "n_modes 1 n_omega"] | None
    source: Complex[np.ndarray, "n_modes 1 n_omega"]
    floor: Float[np.ndarray, " n_levels"]
    bounds: (
        tuple[
            Float[np.ndarray, "n_modes 1 n_omega"],
            Float[np.ndarray, "n_modes 1 n_omega"],
            Float[np.ndarray, "n_modes 1 n_omega"],
        ]
        | None
    )
    continuation: Complex[np.ndarray, "n_modes 1 n_omega"] | None = None
    continuation_bounds: (
        tuple[
            Float[np.ndarray, "n_modes 1 n_omega"],
            Float[np.ndarray, "n_modes 1 n_omega"],
        ]
        | None
    ) = None


def _current_part(
    operands: _CurrentOperands,
    projection: Float[np.ndarray, "n_modes n_nodes"],
    problem: PropagationProblem,
    bundle: StageScalars,
) -> _CurrentPart:
    """Project, transform and crop the current, and its edge term, under one map."""
    factor = operands.factor
    truncating = _project_spectrum(operands.current, projection, problem, bundle)
    scaled, accumulation = _roundoff_terms(
        operands.magnitude, projection, factor, problem, bundle
    )
    floor = _levels(scaled) * accumulation / (1 - accumulation)
    if operands.edge is None:
        return _CurrentPart(truncating, None, factor * truncating, floor, None)
    assert operands.inverse is not None
    assert operands.edge_magnitude is not None
    assert operands.derivative_magnitude is not None
    edge = (
        _project_spectrum(operands.edge, projection, problem, bundle) * operands.inverse
    )
    edge_bins, division_bins = _edge_rounding(
        (operands.edge_magnitude, operands.derivative_magnitude),
        projection,
        factor,
        (truncating, edge),
        problem,
        bundle,
    )
    bounds = (scaled * (accumulation / (1 - accumulation)), edge_bins, division_bins)
    # Subtract the edge term before the current factor; X and E share every linear
    # factor that follows (SEP 26 section 4.6).
    floor = floor + (_levels(edge_bins) + _levels(division_bins))
    if operands.continuation is None:
        return _CurrentPart(
            truncating, edge, factor * (truncating - edge), floor, bounds
        )
    assert operands.continuation_magnitude is not None
    assert operands.weight_magnitude is not None
    continued = (
        _project_spectrum(operands.continuation, projection, problem, bundle)
        * operands.inverse
    )
    continued_bounds = _continuation_rounding(
        (operands.continuation_magnitude, operands.weight_magnitude),
        projection,
        factor,
        (truncating, edge, continued),
        problem,
        bundle,
    )
    floor = floor + sum(_levels(bins) for bins in continued_bounds)
    # A zero norm adds an exact zero: the held source, bit for bit (SEP 60, P1).
    source = factor * ((truncating - edge) + continued)
    return _CurrentPart(
        truncating, edge, source, floor, bounds, continued, continued_bounds
    )


def _transform_bound(
    magnitudes: tuple[
        Float[np.ndarray, "n_nodes 1 n_to"], Float[np.ndarray, "n_nodes 1 n_to"]
    ],
    projection: Float[np.ndarray, "n_modes n_nodes"],
    factor: Float[np.ndarray, "n_modes 1 n_omega"],
    problem: PropagationProblem,
    bundle: StageScalars,
) -> Float[np.ndarray, "n_modes 1 n_omega"]:
    r"""Bound, per bin, the rounding of one transformed array over ``i omega``.

    ``c_k sqrt(N) ((c_F eps log2 N + (n_nodes + 6) u) ||y||_2 + ||y_d||_2) /
    omega_lo`` with ``c_k = |factor_k W_k|``: the first item of
    :func:`_edge_rounding` and its second, for the absolute projections ``y`` of the
    array's raw operands and ``y_d`` of the same with the rounding bound of its
    analytic weight in the weight's place.

    - ``magnitudes``: the two nodal arrays, each of shape ``(n_nodes, 1, n_to)``.
    - Returns: the bound in the units of the source after the factor and collar.
    """
    grids = problem.grids
    epsilon = float(np.finfo(float).eps)
    weights = np.abs(projection)
    taper = abs(bundle.taper_scale)
    operands = np.linalg.norm(
        _project(magnitudes[0], weights, taper), axis=-1, keepdims=True
    )
    evaluation = np.linalg.norm(
        _project(magnitudes[1], weights, taper),
        axis=-1,
        keepdims=True,
    )
    collar = np.abs(factor * grids.omega_window)
    omega_lo = float(np.min(grids.omega[grids.active_mask]))
    root = math.sqrt(grids.n_to)
    transform = FFT_ERROR_CONSTANT * epsilon * math.ceil(math.log2(grids.n_to)) + (
        projection.shape[1] + 6
    ) * (epsilon / 2)
    return collar * root * (transform * operands + evaluation) / omega_lo


def _continuation_rounding(  # noqa: PLR0917 - called positionally
    magnitudes: tuple[
        Float[np.ndarray, "n_nodes 1 n_to"], Float[np.ndarray, "n_nodes 1 n_to"]
    ],
    projection: Float[np.ndarray, "n_modes n_nodes"],
    factor: Float[np.ndarray, "n_modes 1 n_omega"],
    spectra: tuple[
        Complex[np.ndarray, "n_modes 1 n_omega"],
        Complex[np.ndarray, "n_modes 1 n_omega"],
        Complex[np.ndarray, "n_modes 1 n_omega"],
    ],
    problem: PropagationProblem,
    bundle: StageScalars,
) -> tuple[
    Float[np.ndarray, "n_modes 1 n_omega"], Float[np.ndarray, "n_modes 1 n_omega"]
]:
    r"""Bound, per bin, the rounding the continuation adds (SEP 60 section 4.6).

    One more operand of the edge transform's form (:func:`_transform_bound`): ``y``
    is the absolute projection of ``|rho s| (e^2/m_e) c |nbar| |E_d|`` and ``y_d``
    the same with :data:`solprop.translate.tdse.CONTINUATION_WEIGHT_ERROR` for ``c``.
    The six operations before the transform are the two products of the weight, the
    norm and the field, the constant's product with density and scale, its product
    with the array, and the taper division; the node reduction is counted with
    ``n_nodes``.

    The division by ``i omega`` and one more addition raise the allowance of the
    last item of :func:`_edge_rounding` from ``2 eps`` to ``3 eps`` on every term:
    this function returns the increase, ``eps c_k (|X_k| + |E_k| / omega_k) + 3 eps
    c_k |K_k| / omega_k``.

    - ``magnitudes``: the two arrays above, each ``(n_nodes, 1, n_to)``.
    - ``spectra``: ``X``, ``E / (i omega)`` and ``K / (i omega)``.
    - Returns: the bound of the continuation's transform and weight, and the added
      bound of the division, sum and factor.
    """
    transform = _transform_bound(magnitudes, projection, factor, problem, bundle)
    truncating, edge, continued = spectra
    collar = np.abs(factor * problem.grids.omega_window)
    epsilon = float(np.finfo(float).eps)
    division = (
        epsilon * collar * (np.abs(truncating) + np.abs(edge) + 3 * np.abs(continued))
    )
    return transform, division


def _edge_rounding(  # noqa: PLR0917 - called positionally
    magnitudes: tuple[
        Float[np.ndarray, "n_nodes 1 n_to"], Float[np.ndarray, "n_nodes 1 n_to"]
    ],
    projection: Float[np.ndarray, "n_modes n_nodes"],
    factor: Float[np.ndarray, "n_modes 1 n_omega"],
    spectra: tuple[
        Complex[np.ndarray, "n_modes 1 n_omega"],
        Complex[np.ndarray, "n_modes 1 n_omega"],
    ],
    problem: PropagationProblem,
    bundle: StageScalars,
) -> tuple[
    Float[np.ndarray, "n_modes 1 n_omega"], Float[np.ndarray, "n_modes 1 n_omega"]
]:
    r"""Bound, per bin, the rounding the edge term adds (SEP 26 section 4.5).

    In the units of the source after the current factor and the spectral collar, with
    ``c_k = |factor_k W_k|`` and ``omega_lo`` the lowest active frequency:

    * the edge transform, ``c_k sqrt(N) (c_F eps log2 N + (n_nodes + 6) u) ||y||_2 /
      omega_lo``. ``y`` is the absolute projection of the raw operands
      ``|rho s| |g'| (|J| + |j_1|)``, never of the cancelled remainder, so shadow
      cancellation is accounted for; with the cubic replacement of a whole-atom
      model the operands are ``|J| + |j_1| + |j_3|``, here and below.
      ``(n_nodes + 6) u`` covers the remainder's subtraction, the products by ``g'``,
      density and scale, the taper division and the node reduction before the
      transform. ``sqrt(N)`` is Cauchy-Schwarz from the
      2-norm to one bin;
    * the evaluation of ``g'``, ``c_k sqrt(N) ||y_d||_2 / omega_lo``, with ``y_d`` the
      absolute projection of ``|rho s| delta g' (|J| + |j_1|)`` and ``delta g'`` the
      derivative's own rounding bound;
    * the division by ``i omega``, the subtraction and the current factor,
      ``2 eps c_k (|X_k| + |E_k| / omega_k)``.

    The truncating part keeps :func:`_roundoff_floor`, unchanged; aliasing is not a
    rounding error and is governed by the certificate (section 4.4).

    - ``magnitudes``: ``|rho s| |g'| (|J| + |j_1|)`` and ``|rho s| delta g' (|J| +
      |j_1|)``, each of shape ``(n_nodes, 1, n_to)``.
    - ``spectra``: ``X``, the projected raw spectrum of the gated current, and ``E / (i
      omega)``, of the edge array, each ``(n_modes, 1, n_omega)``.
    - Returns: the bound of the edge transform and the derivative evaluation, and the
      bound of the division, subtraction and factor.
    """
    edge = _transform_bound(magnitudes, projection, factor, problem, bundle)
    epsilon = float(np.finfo(float).eps)
    collar = np.abs(factor * problem.grids.omega_window)
    truncating, divided = spectra
    division = 2 * epsilon * collar * (np.abs(truncating) + np.abs(divided))
    return edge, division


def _ratio(
    numerator: float, denominator: float, floor: float
) -> tuple[float | None, str | None]:
    """Return a ratio, or None with its reason when the denominator is noise.

    - Returns: the ratio and None, or None and ``"denominator below rounding floor"``.
    """
    if denominator <= floor:
        return None, "denominator below rounding floor"
    return numerator / denominator, None


def _band_entry(
    spectra: tuple[
        Complex[np.ndarray, "n_modes 1 n_omega"],
        Complex[np.ndarray, "n_modes 1 n_omega"],
    ],
    bounds: tuple[
        Float[np.ndarray, "n_modes 1 n_omega"],
        Float[np.ndarray, "n_modes 1 n_omega"],
        Float[np.ndarray, "n_modes 1 n_omega"],
    ],
    band: Bool[np.ndarray, " n_omega"],
) -> dict[str, object]:
    """Describe the edge term over one band, with explicit denominators and floors.

    - ``spectra``: ``c X`` and ``c E / (i omega)``, the truncating source and the edge
      term after the current factor and the spectral collar.
    - ``bounds``: Per-bin rounding bounds of ``c X``, of the edge term and of the
      division and subtraction.
    - Returns: norms of the truncating, edge and corrected sources, their floors and the
      two ratios, each None with a reason when its denominator is at or below its floor.
    """
    truncating, edge = spectra
    truncating_bins, edge_bins, division_bins = bounds
    corrected = truncating - edge
    norms = {
        name: float(np.linalg.norm(values[..., band]))
        for name, values in (
            ("truncating", truncating),
            ("edge", edge),
            ("corrected", corrected),
        )
    }
    truncating_floor = float(np.linalg.norm(truncating_bins[..., band]))
    edge_floor = float(np.linalg.norm(edge_bins[..., band])) + float(
        np.linalg.norm(division_bins[..., band])
    )
    corrected_floor = truncating_floor + edge_floor
    over_truncating, truncating_reason = _ratio(
        norms["edge"], norms["truncating"], truncating_floor
    )
    over_corrected, corrected_reason = _ratio(
        norms["edge"], norms["corrected"], corrected_floor
    )
    return {
        "bins": int(np.count_nonzero(band)),
        "truncating_norm": norms["truncating"],
        "edge_norm": norms["edge"],
        "corrected_norm": norms["corrected"],
        "truncating_floor": truncating_floor,
        "edge_floor": edge_floor,
        "corrected_floor": corrected_floor,
        "edge_over_truncating": over_truncating,
        "edge_over_truncating_reason": truncating_reason,
        "edge_over_corrected": over_corrected,
        "edge_over_corrected_reason": corrected_reason,
    }


def _projection_comparison(
    fine: Complex[np.ndarray, "n_modes 1 n_omega"],
    coarse: Complex[np.ndarray, "n_modes 1 n_omega"] | None,
    fine_floor: Float[np.ndarray, " n_levels"],
    coarse_floor: Float[np.ndarray, " n_levels"],
) -> dict[str, object]:
    """Describe one embedded comparison, over every mode and for each mode.

    One norm over all modes hides the error of a weak mode, so each mode has the
    comparison of its own norm with its own floor.

    - ``coarse``: embedded source on the same coarse spectral bins, or None if absent.
    - ``fine_floor``, ``coarse_floor``: the rounding floors of :func:`_levels`.
    - Returns: the entries of :func:`_comparison_entry` over every mode, and the same
      per mode under ``modes``.
    """
    norms = _levels(fine)
    floors = fine_floor + coarse_floor
    embedded = None if coarse is None else _levels(coarse)
    differences = None if coarse is None else _levels(coarse - fine)
    whole, *modes = (
        _comparison_entry(
            float(norms[level]),
            float(floors[level]),
            None if embedded is None else float(embedded[level]),
            None if differences is None else float(differences[level]),
        )
        for level in range(norms.size)
    )
    return {**whole, "modes": modes}


def _comparison_entry(
    norm: float, floor: float, embedded: float | None, difference: float | None
) -> dict[str, object]:
    """Describe one embedded comparison without dividing by cancellation noise.

    - Returns: norms, differences, combined absolute floor and a relative difference
      only when a distinct embedded source exists above the floor.
    """
    dominated = norm <= floor
    return {
        "norm": norm,
        "embedded_norm": embedded,
        "absolute_difference": difference,
        "roundoff_floor": floor,
        "difference_above_floor": None
        if difference is None
        else max(0.0, difference - floor),
        "floor_dominated": dominated,
        "relative_difference": None
        if dominated or difference is None
        else difference / norm,
    }


def _leading_taper(
    result: TDSEResult,
    problem: PropagationProblem,
    bundle: StageScalars,
    band_weights: dict[str, Float[np.ndarray, "n_modes 1 n_omega"]],
    cubic: _ModelCubic | None,
) -> dict[str, object]:
    r"""Record the leading taper's remainder ratio and its band bound (SEP 26, 4.3).

    ``rho_-`` is ``max |S|`` over every row and every sample strictly inside the
    leading taper ``(z_-, o_-)``, over ``max |S|`` over every row and every sample of
    the gate's support ``[z_-, z_+]``, with ``S`` the unscaled remainder
    (:func:`_remainder`). The band bound
    is ``sum_lead |g'_-(t_n)| max_lead x_m (sum_B (c_k / omega_k)^2)^{1/2}``, in the
    units of the ``edge`` norms, where ``x_m`` bounds the projected modal current from
    above by the absolute projection of ``|rho s S|``: it bounds the leading edge's
    share of the edge term over the band. For ``optmat_complement``, ``rho s S`` is
    the scaled difference the gate acts on (:func:`_held`) and the ratio is taken on
    it.

    - ``band_weights``: ``c_k / omega_k`` on each band's bins, zero elsewhere, by band
      name.
    - ``cubic``: the Kerr current the complement subtracts, None for another policy.
    - Returns: ``ratio`` and its ``reason`` (``"zero remainder"`` when ``max |S| = 0``,
      or ``"empty leading taper"``), the sampled weight ``W_- / dt`` and the bound per
      band.
    """
    descriptor = tdse_descriptor(problem.route)
    assert descriptor is not None
    if cubic is None:
        remainder = np.abs(_remainder(result, descriptor))
        scale = abs(bundle.density * descriptor.remainder_scale)
    else:
        remainder, scale = np.abs(_held(result, descriptor, bundle, cubic)), 1.0
    zero_low, one_low, _, zero_high = descriptor.source_breakpoints()
    times = lattice_times(descriptor.samples, descriptor.spacing)
    lead = (times > zero_low) & (times < one_low)
    support = (times >= zero_low) & (times <= zero_high)
    peak = float(np.max(remainder[:, support], initial=0.0))
    lead_peak = float(np.max(remainder[:, lead], initial=0.0))
    weight = float(np.sum(np.abs(descriptor.source_gate_derivative()[lead])))
    if not np.any(lead):
        ratio, reason = None, "empty leading taper"
    elif peak == 0.0:
        ratio, reason = None, "zero remainder"
    else:
        ratio, reason = lead_peak / peak, None
    scaled = scale * remainder[:, None, lead]
    projected = _project(
        scaled, np.abs(problem.transform.projection), abs(bundle.taper_scale)
    )
    largest = np.max(projected, axis=-1, keepdims=True, initial=0.0)
    return {
        "ratio": ratio,
        "reason": reason,
        "lead_samples": int(np.count_nonzero(lead)),
        "sampled_weight": weight * descriptor.spacing,
        "band_bound": {
            name: weight * float(np.linalg.norm(largest * values))
            for name, values in band_weights.items()
        },
    }


def _edge_diagnostic(  # noqa: PLR0917 - called positionally
    spectra: tuple[
        Complex[np.ndarray, "n_modes 1 n_omega"],
        Complex[np.ndarray, "n_modes 1 n_omega"],
    ],
    bounds: tuple[
        Float[np.ndarray, "n_modes 1 n_omega"],
        Float[np.ndarray, "n_modes 1 n_omega"],
        Float[np.ndarray, "n_modes 1 n_omega"],
    ],
    factor: Float[np.ndarray, "n_modes 1 n_omega"],
    result: TDSEResult,
    problem: PropagationProblem,
    bundle: StageScalars,
    cubic: _ModelCubic | None,
) -> dict[str, object]:
    """Describe the last evaluation's edge term on the active and in-band bins.

    - ``spectra``: projected raw spectra ``X`` of the gated current and ``E / (i
      omega)`` of the edge array, before the current factor.
    - ``bounds``: Per-bin rounding bounds, after the factor and collar, of ``c X``, of
      the edge term and of the division and subtraction.
    - ``cubic``: the Kerr current the complement subtracts, for its leading taper and
      for the length of its own transform; None for another policy.
    - Returns: the JSON-compatible record of SEP 26 section 5; a diagnostic, never a
      gate.
    """
    descriptor, grids = tdse_descriptor(problem.route), problem.grids
    assert descriptor is not None
    weight = factor * grids.omega_window
    truncating, divided = spectra
    bands = {"active": grids.active_mask, "inband": grids.inband_mask}
    magnitude = np.abs(weight)
    inverse = np.abs(_inverse_i_omega(problem))
    band_weights = {
        name: np.where(mask, magnitude * inverse, 0.0) for name, mask in bands.items()
    }
    certificate = steady_current_certificate(descriptor, grids.omega, grids.active_mask)
    return {
        "units": "raw FFT modal current derivative after the spectral collar",
        "steady_current_certificate": certificate,
        "fft_constant_qualified": _smooth(grids.n_to)
        and (cubic is None or _smooth(_driven_samples(descriptor))),
        "bands": {
            name: _band_entry((weight * truncating, weight * divided), bounds, mask)
            for name, mask in bands.items()
        },
        "leading_taper": _leading_taper(result, problem, bundle, band_weights, cubic),
    }


def _refined_continuation(
    fields: Float[np.ndarray, "n_nodes n_to"],
    result: TDSEResult,
    problem: PropagationProblem,
    bundle: StageScalars,
) -> Complex[np.ndarray, "n_modes 1 n_omega"]:
    r"""Return ``K / (i omega)`` from the lattice refined twofold (SEP 60, 4.6).

    The field is resampled by zero-padding its spectrum, both gates are evaluated
    analytically on the refined times and ``nbar`` is interpolated linearly. The
    refined lattice has twice the samples over the same period, so its raw transform
    has the same bins and twice the scale.

    - Returns: the term on the coarse bins, in the units of
      :attr:`_CurrentPart.continuation`.
    """
    descriptor = tdse_descriptor(problem.route)
    assert descriptor is not None
    weight = descriptor.continuation_weight(2)
    assert weight is not None
    samples = descriptor.samples
    spectrum = _fft.rfft(fields, axis=-1)
    padded = np.zeros((fields.shape[0], samples + 1), dtype=np.complex128)
    padded[:, : samples // 2 + 1] = spectrum
    # The Nyquist bin of the fine lattice is an interior pair on the refined one.
    padded[:, samples // 2] *= 0.5
    refined = 2.0 * _fft.irfft(padded, n=2 * samples, axis=-1)
    held = _held_norm(fields, result, descriptor)
    norm = np.empty_like(refined)
    norm[:, 0::2] = held
    norm[:, 1::2] = 0.5 * (held + np.roll(held, -1, axis=-1))
    scale = bundle.density * descriptor.remainder_scale * CHARGE_MASS_RATIO
    rate = scale * (weight * norm * refined)[:, None, :]
    transform = problem.transform
    projected = _project(rate, transform.projection, bundle.taper_scale)
    raw = 0.5 * _to_frequency(projected, problem.grids.crop_index)
    return raw * _inverse_i_omega(problem)


def _continuation_diagnostic(  # noqa: PLR0917 - called positionally
    part: _CurrentPart,
    factor: Float[np.ndarray, "n_modes 1 n_omega"],
    fields: Float[np.ndarray, "n_nodes n_to"],
    result: TDSEResult,
    problem: PropagationProblem,
    bundle: StageScalars,
) -> dict[str, object]:
    """Describe the last evaluation's continuation on the active and in-band bins.

    Per band: the term's norm and rounding floor, the norm and floor of the
    current's whole source with it, their ratio, and the alias diagnostic of SEP 60
    section 4.6, the difference between the term from the fine lattice and from the
    lattice refined twofold, with its ratio to the refined term. A ratio is None with
    a reason when its denominator is at or below its floor.

    - ``part``: the fine projection's current, with its continuation.
    - ``factor``: the current factor.
    - Returns: the JSON-compatible record of SEP 60 section 5; a diagnostic, never a
      gate.
    """
    descriptor, grids = tdse_descriptor(problem.route), problem.grids
    assert descriptor is not None and part.edge is not None
    assert part.bounds is not None and part.continuation is not None
    assert part.continuation_bounds is not None
    assert result.escaped_norm is not None
    weight = factor * grids.omega_window
    term = weight * part.continuation
    refined = weight * _refined_continuation(fields, result, problem, bundle)
    whole = weight * ((part.truncating - part.edge) + part.continuation)
    bands: dict[str, object] = {}
    for name, band in (("active", grids.active_mask), ("inband", grids.inband_mask)):
        term_floor = sum(
            float(np.linalg.norm(bins[..., band])) for bins in part.continuation_bounds
        )
        source_floor = term_floor + sum(
            float(np.linalg.norm(bins[..., band])) for bins in part.bounds
        )
        term_norm = float(np.linalg.norm(term[..., band]))
        source_norm = float(np.linalg.norm(whole[..., band]))
        refined_norm = float(np.linalg.norm(refined[..., band]))
        difference = float(np.linalg.norm((term - refined)[..., band]))
        over_source, source_reason = _ratio(term_norm, source_norm, source_floor)
        relative, relative_reason = _ratio(difference, refined_norm, term_floor)
        bands[name] = {
            "bins": int(np.count_nonzero(band)),
            "term_norm": term_norm,
            "term_floor": term_floor,
            "source_norm": source_norm,
            "source_floor": source_floor,
            "term_over_source": over_source,
            "term_over_source_reason": source_reason,
            "refined_norm": refined_norm,
            "alias_difference": difference,
            "alias_relative": relative,
            "alias_relative_reason": relative_reason,
        }
    return {
        "units": "raw FFT modal current derivative after the spectral collar",
        "coefficient": descriptor.continuation,
        "bands": bands,
        "nodes": continuation_node_record(fields, result.escaped_norm, descriptor),
    }


def _driven_samples(descriptor: TDSEDescriptor) -> int:
    """Return the number of lattice samples the atom is driven on.

    - Returns: the atomic window's samples, or the whole lattice's without a window.
    """
    window = descriptor.atomic_window
    if window is None:
        return descriptor.samples
    return window.last - window.first + 1


def _smooth(samples: int) -> bool:
    """Return whether a transform size is 2-, 3- and 5-smooth.

    - Returns: True when ``samples`` has no prime factor above 5, the sizes for which
      ``FFT_ERROR_CONSTANT`` is assumed.
    """
    for prime in (2, 3, 5):
        while samples % prime == 0:
            samples //= prime
    return samples == 1


def project_atomic_sources(  # noqa: PLR0917 - called positionally
    polarisation: Float[np.ndarray, "n_nodes_p 1 n_to_p"],
    current: Float[np.ndarray, "n_nodes_j 1 n_to_j"],
    result: TDSEResult,
    problem: PropagationProblem,
    bundle: StageScalars,
    prefactor: Complex[np.ndarray, "n_modes 1 n_omega"],
    *,
    edge: Float[np.ndarray, "n_nodes_e 1 n_to_e"] | None = None,
    fields: Float[np.ndarray, "n_nodes n_to"] | None = None,
    continuation: Float[np.ndarray, "n_nodes_c 1 n_to_c"] | None = None,
) -> tuple[Complex[np.ndarray, "n_modes 1 n_omega"], dict[str, object]]:
    """Project both sources and reuse atomic rows for an embedded radial indicator.

    For a gated source the current's spectrum is the edge-free
    ``X - E / (i omega)`` on the active bins (SEP 26 section 4.4), ``X`` and ``E`` the
    raw transforms of the projected gated current and edge array, before the current
    factor; ``1/(i omega)`` is never formed at the zero or inactive bins, where the
    current factor is zero anyway. A continued source (SEP 60) adds ``K / (i omega)``,
    ``K`` the raw transform of the projected continuation array, in the same bracket.

    Parameters
    ----------
    polarisation : numpy.ndarray
        Already calibrated macroscopic polarisation in C/m², shape
        ``(n_nodes, 1, n_to)``.
    current : numpy.ndarray
        Already scaled macroscopic remainder current in A/m², same shape.
    result : TDSEResult
        Unscaled microscopic operands used to derive an absolute cancellation floor.
    problem : PropagationProblem
        Resolved modal maps, crop, spectral collar and independent current numerator.
    bundle : StageScalars
        Stage position in m, density in m⁻³ and modal taper scale.
    prefactor : numpy.ndarray
        Stage polarisation factor, including the crop scale and effective index,
        shape ``(n_modes, 1, n_omega)``.
    edge : numpy.ndarray or None, optional
        :func:`atomic_edge_source`'s ``g' S``, same shape as ``current``. Required
        for a gated source and refused for an ungated one.
    fields : numpy.ndarray or None, optional
        The fields in V/m that drove the atom, shape ``(n_nodes, n_to)``. Required
        for ``optmat_complement``, whose rounding floors and leading-taper record
        include its subtracted Kerr current, and for a continued source, whose
        bounds and diagnostics use them; unused otherwise.
    continuation : numpy.ndarray or None, optional
        :func:`atomic_continuation_source`'s array, same shape as ``current``.
        Required when the window's continuation is ``"escaped_electrons"`` and
        refused otherwise.

    Returns
    -------
    source : numpy.ndarray
        Complete spectral derivative before the spectral collar and interaction
        propagator, shape ``(n_modes, 1, n_omega)``. The caller applies these once.
    diagnostics : dict
        JSON-compatible complete-source and remainder-source norms after the
        spectral collar, in the same raw FFT modal derivative units. Each reports
        the embedded discrepancy, an absolute floating-point floor, and no relative
        score when the fine source is floor dominated, over every mode and, under
        ``modes``, for each mode with its own norm and floor. ``available=False`` means
        there is no distinct embedded map. This same-row indicator is not the
        independent 17-versus-33-node qualification screen. A gated source
        adds the ``edge`` entry of SEP 26 section 5, on the fine projection, and a
        continued one the ``continuation`` entry of SEP 60 section 5: the term's
        norm, floor and alias diagnostic by band, and per node the escaped norm at
        the window's end with the diagnostics ``D_1`` to ``D_3``.

    Raises
    ------
    BackendError
        If a required descriptor, map or source shape is absent or nonfinite, or the
        complement or a continued source is given no fields.
    """
    source, transform, grids = tdse_of(problem.route), problem.transform, problem.grids
    descriptor = None if source is None else source.descriptor
    if descriptor is None:
        raise BackendError(
            "TDSE projection requires independent current and polarisation factors"
        )
    expected = (transform.n_nodes, 1, grids.n_to)
    if polarisation.shape != expected or current.shape != expected:
        raise BackendError(
            "TDSE nodal source shapes disagree with the resolved transform"
        )
    if result.total_current.shape != (transform.n_nodes, grids.n_to):
        raise BackendError(
            "TDSE cancellation operands disagree with the resolved transform"
        )
    if not np.all(np.isfinite(polarisation)) or not np.all(np.isfinite(current)):
        raise BackendError("TDSE nodal sources must be finite")
    cubic = _model_cubic(fields, result, problem, bundle)
    operands = _current_operands(
        current, edge, result, problem, bundle, cubic, (continuation, fields)
    )
    fine_p = prefactor * _project_spectrum(
        polarisation, transform.projection, problem, bundle
    )
    fine = _current_part(operands, transform.projection, problem, bundle)
    fine_j = fine.source
    source = fine_p + fine_j
    if not np.all(np.isfinite(source)):
        raise BackendError("TDSE projected source is nonfinite")
    fine_j_floor = fine.floor
    fine_p_floor = _roundoff_floor(
        np.abs(polarisation), transform.projection, prefactor, problem, bundle
    )
    available = not np.array_equal(transform.projection, transform.projection_coarse)
    coarse_j = coarse_source = None
    coarse_j_floor = coarse_p_floor = np.zeros(source.shape[0] + 1)
    if available:
        projection = transform.projection_coarse
        coarse_p = prefactor * _project_spectrum(
            polarisation, projection, problem, bundle
        )
        coarse = _current_part(operands, projection, problem, bundle)
        coarse_source = (coarse_p + coarse.source) * grids.omega_window
        coarse_j = coarse.source * grids.omega_window
        coarse_j_floor = coarse.floor
        coarse_p_floor = _roundoff_floor(
            np.abs(polarisation), projection, prefactor, problem, bundle
        )
    floors = (fine_j_floor, fine_p_floor, coarse_j_floor, coarse_p_floor)
    if not all(np.all(np.isfinite(values)) for values in floors) or (
        coarse_source is not None and not np.all(np.isfinite(coarse_source))
    ):
        raise BackendError("TDSE projected diagnostic is nonfinite")
    diagnostics: dict[str, object] = {
        "available": available,
        "kind": "embedded_same_rows",
        "includes_spectral_collar": True,
        "complete_source": _projection_comparison(
            source * grids.omega_window,
            coarse_source,
            fine_p_floor + fine_j_floor,
            coarse_p_floor + coarse_j_floor,
        ),
        "remainder_source": _projection_comparison(
            fine_j * grids.omega_window,
            coarse_j,
            fine_j_floor,
            coarse_j_floor,
        ),
    }
    if fine.edge is not None:
        assert fine.bounds is not None
        diagnostics["edge"] = _edge_diagnostic(
            (fine.truncating, fine.edge),
            fine.bounds,
            operands.factor,
            result,
            problem,
            bundle,
            cubic,
        )
    if fine.continuation is not None:
        assert fields is not None
        diagnostics["continuation"] = _continuation_diagnostic(
            fine, operands.factor, fields, result, problem, bundle
        )
    return source, diagnostics


class EvaluationLog:
    """Keep what a run records of its TDSE evaluations (SEP 63 section 4.6).

    A backend opens it before each attempt's first evaluation (:meth:`begin`), gives it
    every evaluation (:meth:`evaluated`) and the attempt's decision (:meth:`decided`);
    an attempt that ends without one leaves nothing but the last evaluation. It belongs
    to one session: a backend that outlives one starts another as it loads a start.
    """

    def __init__(self) -> None:
        self._last: dict[str, object] = {"purpose": None, "z": None, "projection": None}
        self._pending: list[tuple[int, dict[str, object]]] = []
        self._made = 0
        self._accepted = 0
        self._rejected = 0
        self._largest: dict[str, list[dict[str, object] | None]] = {}

    def begin(self) -> None:
        """Open an attempt, forgetting the evaluations of an undecided one."""
        self._pending = []

    def evaluated(
        self,
        purpose: TDSEPurpose,
        z: float,
        projection: dict[str, object],
        share: dict[str, object] | None,
    ) -> None:
        """Record one evaluation of the open attempt.

        Parameters
        ----------
        purpose : {'startup', 'predictor', 'corrected', 'diagnostic'}
            What the evaluation was for.
        z : float
            Its position, m.
        projection : dict
            :func:`project_atomic_sources`'s diagnostics.
        share : dict or None
            :func:`window_field_share`'s record, absent without a window.
        """
        self._last = {"purpose": purpose, "z": z, "projection": projection}
        if share is not None:
            self._last["window_field_share"] = share
        self._pending.append((self._made, self._last))
        self._made += 1

    def decided(self, *, accepted: bool) -> None:
        """Rank the attempt's evaluations if it was accepted, else count them.

        Parameters
        ----------
        accepted : bool
            Whether the attempt's step was accepted.
        """
        pending, self._pending = self._pending, []
        if not accepted:
            self._rejected += len(pending)
            return
        self._accepted += len(pending)
        for number, entry in pending:
            projection = cast("dict[str, dict[str, object]]", entry["projection"])
            for source in ("complete_source", "remainder_source"):
                modes = cast(
                    "list[dict[str, float | None]]", projection[source]["modes"]
                )
                largest = self._largest.setdefault(source, [None] * len(modes))
                for mode, comparison in enumerate(modes):
                    value = comparison["relative_difference"]
                    held = largest[mode]
                    if value is None or (
                        held is not None
                        and value <= cast("float", held["relative_difference"])
                    ):
                        continue
                    largest[mode] = {
                        "relative_difference": value,
                        "z": entry["z"],
                        "evaluation": number,
                        "purpose": entry["purpose"],
                    }

    def metadata(self) -> dict[str, object]:
        """Return the execution record's entries.

        Returns
        -------
        dict
            ``tdse_last_evaluation``, the last evaluation of any attempt; and
            ``tdse_projection_extrema``: how many evaluations of accepted and of
            rejected attempts the session made, and for the complete and the remainder
            source, per mode, the largest relative difference of the embedded rule
            above its floor over the accepted ones, with its position in m, its number
            in the session and its purpose. A mode without one is ``None``.
        """
        return {
            "tdse_last_evaluation": dict(self._last),
            "tdse_projection_extrema": {
                "accepted_evaluations": self._accepted,
                "rejected_evaluations": self._rejected,
                "largest": {
                    source: [None if one is None else dict(one) for one in modes]
                    for source, modes in self._largest.items()
                },
            },
        }


def _current_operands(  # noqa: PLR0917 - called positionally
    current: Float[np.ndarray, "n_nodes 1 n_to"],
    edge: Float[np.ndarray, "n_nodes_e 1 n_to_e"] | None,
    result: TDSEResult,
    problem: PropagationProblem,
    bundle: StageScalars,
    cubic: _ModelCubic | None = None,
    continued: tuple[
        Float[np.ndarray, "n_nodes_c 1 n_to_c"] | None,
        Float[np.ndarray, "n_nodes n_to"] | None,
    ] = (None, None),
) -> _CurrentOperands:
    """Gather one evaluation's current operands and check the edge array.

    - ``continued``: the continuation array and the fields that drove the atom.
    """
    source = tdse_of(problem.route)
    assert source is not None
    descriptor = source.descriptor
    gated = descriptor.gated
    continuation, fields = continued
    if (descriptor.continuation == "escaped_electrons") != (continuation is not None):
        raise BackendError(
            "a continued source requires its continuation array, and another has none"
        )
    if continuation is not None and (
        continuation.shape != current.shape or not np.all(np.isfinite(continuation))
    ):
        raise BackendError(
            "TDSE continuation array must be finite and match the transform"
        )
    if gated != (edge is not None):
        raise BackendError(
            "a gated source requires its edge array, and an ungated source has none"
        )
    if edge is not None and (
        edge.shape != current.shape or not np.all(np.isfinite(edge))
    ):
        raise BackendError("TDSE edge array must be finite and match the transform")
    # The absolute operands of the remainder, before the gate: the edge term's
    # bounds use them with the gate's derivative.
    raw = np.abs(result.total_current) + np.abs(result.first_order_current)
    if not descriptor.native_remainder:
        if result.third_order_current is None:
            raise BackendError(
                "TDSE cubic replacement requires third-order cancellation operands"
            )
        raw = raw + np.abs(result.third_order_current)
    operands = raw
    if gated:
        operands = operands * _source_gate(problem)
    scale = abs(bundle.density * descriptor.remainder_scale)
    magnitude = scale * operands[:, None, :]
    edge_magnitude = derivative_magnitude = None
    if gated:
        slope = np.abs(descriptor.source_gate_derivative())
        slope_error = descriptor.source_gate_derivative_error()
        edge_magnitude = scale * (raw * slope)[:, None, :]
        derivative_magnitude = scale * (raw * slope_error)[:, None, :]
        if cubic is not None:
            # The complement's subtracted Kerr current is one more operand,
            # already macroscopic, with the allowance of its derivative.
            extra = cubic.magnitude
            magnitude = magnitude + (extra * _source_gate(problem))[:, None, :]
            edge_magnitude = edge_magnitude + (extra * slope)[:, None, :]
            derivative_magnitude = (
                derivative_magnitude + (extra * slope_error)[:, None, :]
            )
    weight_magnitude = None
    if continuation is not None:
        if fields is None:
            raise BackendError("a continued source requires the driving fields")
        bound = descriptor.continuation_weight_error()
        assert bound is not None
        held = np.abs(_held_norm(fields, result, descriptor))
        weight_magnitude = (
            scale * CHARGE_MASS_RATIO * (bound * held * np.abs(fields))[:, None, :]
        )
    return _CurrentOperands(
        current=current,
        edge=edge,
        magnitude=magnitude,
        edge_magnitude=edge_magnitude,
        derivative_magnitude=derivative_magnitude,
        factor=source.current_numerator / power_weight_at(problem, bundle.z1),
        inverse=_inverse_i_omega(problem) if gated else None,
        continuation=continuation,
        continuation_magnitude=None if continuation is None else np.abs(continuation),
        weight_magnitude=weight_magnitude,
    )


def source_record(problem: PropagationProblem) -> dict[str, object]:
    """Record a TDSE run's source filter and, for the gated one, its certificate.

    The steady-current certificate (SEP 26 section 4.4) is refused above its limit at
    translation. It is run metadata, never part of the descriptor or any identity;
    both backends record it as ``tdse_source``.

    Parameters
    ----------
    problem : PropagationProblem
        A TDSE problem.

    Returns
    -------
    dict
        ``gated``, the window's ``continuation`` (``"none"`` without a window), and
        for a gated source the certificate, its limit and the taper breakpoints in s;
        for argon TDCIS also ``band_rule``, how the run stands against the band rule
        of SEP 56 (a run with ``kept`` false was admitted by
        ``TDSEConsistency(band_rule=False)``).
    """
    descriptor = tdse_descriptor(problem.route)
    assert descriptor is not None
    record: dict[str, object] = {
        "gated": descriptor.gated,
        "continuation": descriptor.continuation,
    }
    lattice = json.loads(descriptor.configuration_json)["lattice"]
    rule = band_rule_record(descriptor.response, lattice["omega_collar"]["zero_high"])
    if rule is not None:
        record["band_rule"] = rule
    if descriptor.gated:
        record |= {
            "steady_current_certificate": steady_current_certificate(
                descriptor, problem.grids.omega, problem.grids.active_mask
            ),
            "certificate_limit": STEADY_CURRENT_CERTIFICATE_LIMIT,
            "gate_breakpoints": list(descriptor.source_breakpoints()),
        }
    return record
