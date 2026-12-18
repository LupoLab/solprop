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

The TDSE route is one scalar mode on a field grid (``PropagationProblem._check_tdse``),
so every transform here is the real-to-complex one and the polarisation axis has length
one.
"""

import json
import math
from dataclasses import dataclass

import numpy as np
from jaxtyping import Bool, Complex, Float, Int
from scipy import fft as _fft

from solprop import fourier
from solprop.exceptions import BackendError
from solprop.translate.linop import power_weight_at
from solprop.translate.problem import PropagationProblem
from solprop.translate.routes import tdse_descriptor, tdse_of
from solprop.translate.stage import StageScalars
from solprop.translate.tdse import (
    TDSEDescriptor,
    TDSEResult,
    band_rule_record,
    drive_band_weight,
    lattice_times,
    waveform_identity,
)
from solprop.translate.tdse_source import (
    STEADY_CURRENT_CERTIFICATE_LIMIT,
    steady_current_certificate,
)

__all__ = [
    "FFT_ERROR_CONSTANT",
    "atomic_edge_source",
    "atomic_sources",
    "drive_fields",
    "node_fields",
    "project_atomic_sources",
    "source_record",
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

    Parameters
    ----------
    problem : PropagationProblem
        A TDSE problem: one scalar mode on a field grid.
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
    grids = problem.grids
    n_modes = lab.shape[0]
    if lab.shape[1] != 1:
        raise BackendError("the TDSE source takes one polarisation")
    fine = np.zeros((n_modes, fourier.n_omega_for(grids.n_to, "field")), np.complex128)
    fine[:, grids.crop_index] = lab.reshape(n_modes, -1)
    modal_t = fourier.inverse(fine, kind="field")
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
        A TDSE problem: one scalar mode on a field grid.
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


def _roundoff_floor(
    magnitudes: Float[np.ndarray, "n_nodes 1 n_to"],
    projection: Float[np.ndarray, "n_modes n_nodes"],
    factor: Complex[np.ndarray, "n_modes 1 n_omega"]
    | Float[np.ndarray, "n_modes 1 n_omega"],
    problem: PropagationProblem,
    bundle: StageScalars,
) -> float:
    """Bound operand cancellation through absolute projection and Fourier sums.

    - ``magnitudes``: the sum of absolute microscopic operands after density and
      calibration, in C/m² or A/m².
    - ``factor``: P or J spectral factor including crop scale, shape ``(n_modes, 1,
      n_omega)``.
    - Returns: the nonnegative absolute rounding floor, in spectral derivative norm
      units.
    """
    scaled, accumulation = _roundoff_terms(
        magnitudes, projection, factor, problem, bundle
    )
    return float(np.linalg.norm(scaled)) * accumulation / (1 - accumulation)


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
    """

    current: Float[np.ndarray, "n_nodes 1 n_to"]
    edge: Float[np.ndarray, "n_nodes 1 n_to"] | None
    magnitude: Float[np.ndarray, "n_nodes 1 n_to"]
    edge_magnitude: Float[np.ndarray, "n_nodes 1 n_to"] | None
    derivative_magnitude: Float[np.ndarray, "n_nodes 1 n_to"] | None
    factor: Float[np.ndarray, "n_modes 1 n_omega"]
    inverse: Complex[np.ndarray, " n_omega"] | None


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
        for a gated source, ``factor X`` for an ungated one.
    floor : float
        Its rounding floor, the edge term's included.
    bounds : tuple of numpy.ndarray or None
        Per-bin bounds of ``c X``, the edge term, and the division and subtraction.
    """

    truncating: Complex[np.ndarray, "n_modes 1 n_omega"]
    edge: Complex[np.ndarray, "n_modes 1 n_omega"] | None
    source: Complex[np.ndarray, "n_modes 1 n_omega"]
    floor: float
    bounds: (
        tuple[
            Float[np.ndarray, "n_modes 1 n_omega"],
            Float[np.ndarray, "n_modes 1 n_omega"],
            Float[np.ndarray, "n_modes 1 n_omega"],
        ]
        | None
    )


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
    floor = float(np.linalg.norm(scaled)) * accumulation / (1 - accumulation)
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
    floor += float(np.linalg.norm(edge_bins)) + float(np.linalg.norm(division_bins))
    return _CurrentPart(truncating, edge, factor * (truncating - edge), floor, bounds)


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
    grids = problem.grids
    edge_magnitude, derivative_magnitude = magnitudes
    epsilon = float(np.finfo(float).eps)
    weights = np.abs(projection)
    taper = abs(bundle.taper_scale)
    operands = np.linalg.norm(
        _project(edge_magnitude, weights, taper), axis=-1, keepdims=True
    )
    evaluation = np.linalg.norm(
        _project(derivative_magnitude, weights, taper),
        axis=-1,
        keepdims=True,
    )
    collar = np.abs(factor * grids.omega_window)
    omega_lo = float(np.min(grids.omega[grids.active_mask]))
    root = math.sqrt(grids.n_to)
    transform = FFT_ERROR_CONSTANT * epsilon * math.ceil(math.log2(grids.n_to)) + (
        projection.shape[1] + 6
    ) * (epsilon / 2)
    edge = collar * root * (transform * operands + evaluation) / omega_lo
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
    fine_floor: float,
    coarse_floor: float,
) -> dict[str, object]:
    """Describe one embedded comparison without dividing by cancellation noise.

    - ``coarse``: embedded source on the same coarse spectral bins, or None if absent.
    - Returns: norms, differences, combined absolute floor and a relative difference
      only when a distinct embedded source exists above the floor.
    """
    norm = float(np.linalg.norm(fine))
    floor = fine_floor + coarse_floor
    dominated = norm <= floor
    difference = None if coarse is None else float(np.linalg.norm(coarse - fine))
    return {
        "norm": norm,
        "embedded_norm": None if coarse is None else float(np.linalg.norm(coarse)),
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
) -> tuple[Complex[np.ndarray, "n_modes 1 n_omega"], dict[str, object]]:
    """Project both sources and reuse atomic rows for an embedded radial indicator.

    For a gated source the current's spectrum is the edge-free
    ``X - E / (i omega)`` on the active bins (SEP 26 section 4.4), ``X`` and ``E`` the
    raw transforms of the projected gated current and edge array, before the current
    factor; ``1/(i omega)`` is never formed at the zero or inactive bins, where the
    current factor is zero anyway.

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
        include its subtracted Kerr current; unused by the other policies.

    Returns
    -------
    source : numpy.ndarray
        Complete spectral derivative before the spectral collar and interaction
        propagator, shape ``(n_modes, 1, n_omega)``. The caller applies these once.
    diagnostics : dict
        JSON-compatible complete-source and remainder-source norms after the
        spectral collar, in the same raw FFT modal derivative units. Each reports
        the embedded discrepancy, an absolute floating-point floor, and no relative
        score when the fine source is floor dominated. ``available=False`` means
        there is no distinct embedded map. This same-row indicator is not the
        independent 17-versus-33-node qualification screen. A gated source
        adds the ``edge`` entry of SEP 26 section 5, on the fine projection.

    Raises
    ------
    BackendError
        If a required descriptor, map or source shape is absent or nonfinite, or the
        complement is given no fields.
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
    operands = _current_operands(current, edge, result, problem, bundle, cubic)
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
    coarse_j_floor = coarse_p_floor = 0.0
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
    if not all(np.isfinite(value) for value in floors) or (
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
    return source, diagnostics


def _current_operands(  # noqa: PLR0917 - called positionally
    current: Float[np.ndarray, "n_nodes 1 n_to"],
    edge: Float[np.ndarray, "n_nodes_e 1 n_to_e"] | None,
    result: TDSEResult,
    problem: PropagationProblem,
    bundle: StageScalars,
    cubic: _ModelCubic | None = None,
) -> _CurrentOperands:
    """Gather one evaluation's current operands and check the edge array."""
    source = tdse_of(problem.route)
    assert source is not None
    descriptor = source.descriptor
    gated = descriptor.gated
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
    return _CurrentOperands(
        current=current,
        edge=edge,
        magnitude=magnitude,
        edge_magnitude=edge_magnitude,
        derivative_magnitude=derivative_magnitude,
        factor=source.current_numerator / power_weight_at(problem, bundle.z1),
        inverse=_inverse_i_omega(problem) if gated else None,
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
        ``gated``, and for a gated source the certificate, its limit and the taper
        breakpoints in s; for argon TDCIS also ``band_rule``, how the run stands
        against the band rule of SEP 56 (a run with ``kept`` false was admitted by
        ``TDSEConsistency(band_rule=False)``).
    """
    descriptor = tdse_descriptor(problem.route)
    assert descriptor is not None
    record: dict[str, object] = {"gated": descriptor.gated}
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
