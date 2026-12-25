# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Assemble the windowed cubic-replacement and complement sources of argon TDCIS.

The remainder ``J - j_1 - j_3`` is gated and made edge-free exactly as the native
remainder is; optmat's cubic term is never gated. Every manufactured history of the
cubic replacement is a dyadic polynomial of a small-integer field, so each
subtraction there is exact and the comparisons with the native control are bitwise.

The complement (SEP 56 section 4.7, check 18) keeps optmat's whole cubic term on the
whole field and takes the model's share ``r`` of it out of the atom's current before
the gate: ``rho (J - j_1) - rho r eps0 chi3 d/dt E_d^3``, with ``E_d`` the rows the
provider received. Its tests compare with this module's own spectral derivative, so
their tolerances are the rounding of two derivatives, counted below.
"""

import dataclasses
import math
import warnings

import numpy as np
import pytest
from numpy.testing import assert_array_equal
from tests.bounds import assert_within, fft_bound
from tests.edge_source_cases import case_from_problem
from tests.hacc_cases import HELD_WINDOW, argon_response, plain

from solprop.backends.tdse_source import (
    FFT_ERROR_CONSTANT,
    atomic_continuation_source,
    atomic_edge_source,
    atomic_sources,
    drive_fields,
    node_fields,
    project_atomic_sources,
    source_record,
)
from solprop.constants import CHARGE_MASS_RATIO
from solprop.driver import Simulation
from solprop.exceptions import BackendError, MaterialRangeWarning
from solprop.grid import FieldGrid
from solprop.nonlinear.tdse import TDSEAtomicWindow, TDSEDriveBand, TDSEExecution
from solprop.stats import StatsSpec
from solprop.translate.routes import tdse_descriptor
from solprop.translate.tdse import (
    TDSEResult,
    drive_band_weight,
    lattice_times,
    waveform_identity,
)


def _case(kerr_model, **changes):
    changes.setdefault("atomic_window", HELD_WINDOW)
    response = argon_response(kerr_model=kerr_model, **changes)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", MaterialRangeWarning)
        simulation = Simulation.from_capillary(
            256e-6,
            6 * 2.0**-20,
            "Ar",
            0.1,
            wavelength=800e-9,
            wavelength_limits=(400e-9, 1.6e-6),
            trange=40e-15,
            fwhm=6e-15,
            energy=1e-12,
            modes=1,
            radial_rule="field_scale",
            n_r=2,
            noise=None,
            dz_init=2.0**-20,
            dz_max=2.0**-20,
            stats=StatsSpec(names=("energy",)),
            tdse=response,
            tdse_execution=TDSEExecution(max_atomic_calls=10),
        )
    grid = simulation.grid
    assert isinstance(grid, FieldGrid)
    return case_from_problem(simulation.translate(), grid, 0.0)


@pytest.fixture(scope="module")
def cubic():
    return _case("optmat_cubic")


@pytest.fixture(scope="module")
def native():
    return _case("tdse_native")


# The model's share of optmat's cubic coefficient measured for the argon presets at
# 800 nm; here it is only a declared number.
_RATIO = 0.4685


@pytest.fixture(scope="module")
def complement():
    return _case("optmat_complement", cubic_ratio=_RATIO)


def _histories(case):
    """Return small-integer fields and exact dyadic first, third and fifth orders."""
    rows, samples = case.problem.transform.n_nodes, case.grid.n_to
    row = np.arange(rows, dtype=np.float64)[:, None]
    sample = np.arange(samples, dtype=np.float64)[None, :]
    fields = ((row + sample) % 7) - 3
    return fields, 2.0**-3 * fields, 2.0**-7 * fields**3, 2.0**-11 * fields**5


def _result(case, fields, total, first, third=None, escaped=None):
    return TDSEResult(
        total,
        first,
        input_identity=waveform_identity(fields),
        configuration_identity=case.descriptor.identity,
        valid=np.ones(fields.shape, dtype=bool),
        shadow_orders=(1,) if third is None else (1, 3),
        third_order_current=third,
        escaped_norm=escaped,
    )


def test_the_windowed_remainder_is_gated_and_the_cubic_term_is_not(cubic, native):
    fields, first, third, fifth = _histories(cubic)
    result = _result(cubic, fields, first + third + fifth, first, third)
    control = _result(native, fields, first + fifth, first)
    assert source_record(cubic.problem)["gated"] is True
    polarisation, current = atomic_sources(fields, result, cubic.problem, cubic.bundle)
    _, expected = atomic_sources(fields, control, native.problem, native.bundle)
    # The same gated remainder as the native closure of the fifth order alone.
    assert_array_equal(current, expected)
    edge = atomic_edge_source(result, cubic.problem, cubic.bundle)
    expected_edge = atomic_edge_source(control, native.problem, native.bundle)
    assert edge is not None and expected_edge is not None
    assert_array_equal(edge, expected_edge)
    assert np.any(edge != 0.0)
    # The gate is the window's: the remainder vanishes outside it, while optmat's
    # cubic term covers the whole lattice under the grid collar alone.
    descriptor = tdse_descriptor(cubic.problem.route)
    assert descriptor is not None
    gate = descriptor.source_gate()
    assert gate is not None
    outside = gate == 0.0
    assert np.any(outside) and not np.any(current[:, 0, outside])
    kerr = cubic.problem.responses.kerr_coefficients
    assert kerr is not None
    assert_array_equal(
        polarisation[:, 0, :],
        kerr.coefficient
        * cubic.bundle.kerr_density
        * fields**2
        * fields
        * cubic.problem.grids.t_window_fine,
    )
    assert np.any(polarisation[:, 0, outside])


def test_the_projected_source_carries_the_edge_term_and_its_diagnostic(cubic, native):
    fields, first, third, fifth = _histories(cubic)
    result = _result(cubic, fields, first + third + fifth, first, third)
    polarisation, current = atomic_sources(fields, result, cubic.problem, cubic.bundle)
    edge = atomic_edge_source(result, cubic.problem, cubic.bundle)
    source, diagnostics = project_atomic_sources(
        polarisation,
        current,
        result,
        cubic.problem,
        cubic.bundle,
        cubic.prefactor,
        edge=edge,
    )
    assert np.all(np.isfinite(source))
    assert plain(diagnostics)["edge"]["steady_current_certificate"] <= 1e-10
    # The current's part is the native control's, the polarisation's part apart.
    control = _result(native, fields, first + fifth, first)
    zero, native_current = atomic_sources(
        fields, control, native.problem, native.bundle
    )
    native_source, native_diagnostics = project_atomic_sources(
        zero,
        native_current,
        control,
        native.problem,
        native.bundle,
        native.prefactor,
        edge=atomic_edge_source(control, native.problem, native.bundle),
    )
    only_cubic, _ = project_atomic_sources(
        polarisation,
        np.zeros_like(current),
        _result(cubic, fields, first + third, first, third),
        cubic.problem,
        cubic.bundle,
        cubic.prefactor,
        edge=np.zeros_like(current),
    )
    # One addition of the two projected parts: a few ulp of the larger part per bin.
    scale = np.abs(native_source) + np.abs(only_cubic)
    assert np.all(np.abs(source - (native_source + only_cubic)) <= 4e-16 * scale)
    # The rounding floor counts the third order among the cancelled operands.
    floor = plain(diagnostics)["remainder_source"]["roundoff_floor"]
    assert floor > plain(native_diagnostics)["remainder_source"]["roundoff_floor"]
    # A gated source requires its edge array.
    with pytest.raises(BackendError, match="requires its edge array"):
        project_atomic_sources(
            polarisation, current, result, cubic.problem, cubic.bundle, cubic.prefactor
        )


def test_a_cubic_replacement_requires_the_third_order_current(cubic):
    fields, first, third, fifth = _histories(cubic)
    missing = _result(cubic, fields, first + third + fifth, first)
    with pytest.raises(BackendError, match="requires the third-order current"):
        atomic_sources(fields, missing, cubic.problem, cubic.bundle)
    with pytest.raises(BackendError, match="requires the third-order current"):
        atomic_edge_source(missing, cubic.problem, cubic.bundle)
    result = _result(cubic, fields, first + third + fifth, first, third)
    other = dataclasses.replace(result, configuration_identity="0" * 64)
    with pytest.raises(BackendError, match="does not identify this configuration"):
        atomic_edge_source(other, cubic.problem, cubic.bundle)


_EPS = float(np.finfo(float).eps)


def _derivative(values, spacing):
    """Return this module's own spectral derivative on the values' lattice, per s."""
    samples = values.shape[-1]
    omega = 2 * np.pi * np.fft.rfftfreq(samples, spacing)
    spectrum = 1j * omega * np.fft.rfft(values, axis=-1)
    return np.fft.irfft(spectrum, n=samples, axis=-1)


def _derivative_rounding(cube, derivative, spacing):
    """Bound the rounding of one spectral derivative, per row.

    Higham's normwise bound with ``FFT_ERROR_CONSTANT`` per transform: the forward
    transform's error is multiplied by at most the Nyquist frequency, and the
    inverse one's and the multiplication's are relative to the derivative. A
    sample's error is at most the 2-norm of its row's. The window's length here is
    not one the constant is qualified for (the diagnostic says so, and a test below
    holds it to that); the two derivatives measured against this bound agree to a
    few hundredths of it.
    """
    samples = cube.shape[-1]
    eta = FFT_ERROR_CONSTANT * _EPS * math.ceil(math.log2(samples))
    return eta * math.pi / spacing * np.linalg.norm(cube, axis=-1) + (
        eta + _EPS
    ) * np.linalg.norm(derivative, axis=-1)


def _model_share(case, rows, span):
    """Return ``rho r eps0 chi3 d/dt rows^3`` on the full lattice and its tolerance.

    - ``rows``: the rows the provider received, on the samples ``span``.
    - Returns: the term in A/m², zero outside ``span``, and the rounding of two
      derivatives (the source's and this module's) in the same units, per row.
    """
    descriptor = tdse_descriptor(case.problem.route)
    kerr = case.problem.responses.kerr_coefficients
    assert descriptor is not None and kerr is not None
    cube = rows**2 * rows
    derivative = _derivative(cube, descriptor.spacing)
    scale = _RATIO * kerr.coefficient * case.bundle.kerr_density
    term = np.zeros((rows.shape[0], descriptor.samples))
    term[:, span] = scale * derivative
    rounding = 2 * scale * _derivative_rounding(cube, derivative, descriptor.spacing)
    return term, rounding[:, None]


def _window(case):
    """Return a windowed case's gate on the lattice and its span of samples."""
    descriptor = tdse_descriptor(case.problem.route)
    assert descriptor is not None
    gate, window = descriptor.source_gate(), descriptor.atomic_window
    assert gate is not None and window is not None
    return gate, slice(window.first, window.last + 1)


def test_the_complement_takes_the_models_kerr_share_out_before_the_gate(
    cubic, native, complement
):
    problem, bundle = complement.problem, complement.bundle
    fields, first, third, fifth = _histories(complement)
    # The same dyadic histories, small enough that the atom's remainder and the
    # subtracted Kerr current have comparable sizes; every sum is still exact.
    first, third, fifth = (2.0**-140 * order for order in (first, third, fifth))
    total = first + third + fifth
    assert_array_equal(total - first, third + fifth)
    # The provider is asked for the first order alone.
    result = _result(complement, fields, total, first)
    record = source_record(problem)
    assert record["gated"] is True
    assert record == source_record(native.problem)
    polarisation, current = atomic_sources(fields, result, problem, bundle)
    edge = atomic_edge_source(result, problem, bundle, fields=fields)
    assert edge is not None
    descriptor = tdse_descriptor(problem.route)
    assert descriptor is not None
    gate, span = _window(complement)
    slope = descriptor.source_gate_derivative()
    # E_d is the rows the provider received: the drive times the window's gate.
    share, rounding = _model_share(complement, fields[:, span] * gate[span], span)
    atom = bundle.density * (total - first)
    held = atom - share
    # Two derivatives, then the density's product, the subtraction and the gate's
    # product: half an ulp each of the larger operand, counted as 4 eps of both.
    allowed = rounding + 4 * _EPS * (np.abs(atom) + np.abs(share))
    assert np.all(np.abs(current[:, 0, :] - held * gate) <= allowed * gate)
    assert np.all(np.abs(edge[:, 0, :] - held * slope) <= allowed * np.abs(slope))
    # The subtracted term is visible against that tolerance, and so is the gate
    # inside it: a term formed from the ungated drive misses by far more.
    assert np.max(np.abs(share * gate)) > 1e6 * np.max(allowed * gate)
    ungated, _ = _model_share(complement, fields[:, span], span)
    assert np.max(np.abs((ungated - share) * gate)) > 1e6 * np.max(allowed * gate)
    # The native control's current is the atom's part alone.
    control = _result(native, fields, total, first)
    zero, native_current = atomic_sources(
        fields, control, native.problem, native.bundle
    )
    assert not np.any(zero)
    assert_array_equal(
        native_current[:, 0, :], native.bundle.density * ((total - first) * gate)
    )
    # A third order the provider also returned is not subtracted.
    offered = _result(complement, fields, total, first, third)
    _, same = atomic_sources(fields, offered, problem, bundle)
    assert_array_equal(same, current)
    assert_array_equal(
        atomic_edge_source(offered, problem, bundle, fields=fields), edge
    )
    # The polarisation is optmat's whole cubic term of the whole lattice, never
    # gated by the window: bit for bit the cubic replacement's.
    kerr = problem.responses.kerr_coefficients
    whole_kerr = cubic.problem.responses.kerr_coefficients
    assert kerr is not None and whole_kerr is not None
    assert kerr.coefficient == whole_kerr.coefficient
    replaced = _result(cubic, fields, total, first, third)
    replacement, _ = atomic_sources(fields, replaced, cubic.problem, cubic.bundle)
    assert_array_equal(polarisation, replacement)
    outside = gate == 0.0
    assert np.any(polarisation[:, 0, outside]) and not np.any(current[:, 0, outside])
    assert not np.any(edge[:, 0, outside])


def test_the_complements_projection_counts_the_subtracted_term_in_its_floors(
    native, complement
):
    problem, bundle = complement.problem, complement.bundle
    fields, first, third, fifth = _histories(complement)
    first, third, fifth = (2.0**-140 * order for order in (first, third, fifth))
    total = first + third + fifth
    result = _result(complement, fields, total, first)
    polarisation, current = atomic_sources(fields, result, problem, bundle)
    edge = atomic_edge_source(result, problem, bundle, fields=fields)
    source, diagnostics = project_atomic_sources(
        polarisation,
        current,
        result,
        problem,
        bundle,
        complement.prefactor,
        edge=edge,
        fields=fields,
    )
    assert np.all(np.isfinite(source))
    record = plain(diagnostics)
    assert record["edge"]["steady_current_certificate"] <= 1e-10
    # The leading taper's ratio is taken on the difference the gate acts on.
    assert 0.0 < record["edge"]["leading_taper"]["ratio"] <= 1.0
    control = _result(native, fields, total, first)
    zero, native_current = atomic_sources(
        fields, control, native.problem, native.bundle
    )
    _, native_diagnostics = project_atomic_sources(
        zero,
        native_current,
        control,
        native.problem,
        native.bundle,
        native.prefactor,
        edge=atomic_edge_source(control, native.problem, native.bundle),
    )
    # The subtracted Kerr current is one more cancelled operand, with the
    # allowance of its derivative: the floors rise above the native control's.
    native_record = plain(native_diagnostics)
    # That derivative is a transform of the window's own length, which here has a
    # prime factor above 5: the diagnostic says the FFT constant is not qualified
    # for it. The native control transforms the lattice alone, a power of two.
    _, span = _window(complement)
    assert not _smooth(span.stop - span.start) and _smooth(complement.grid.n_to)
    assert record["edge"]["fft_constant_qualified"] is False
    assert native_record["edge"]["fft_constant_qualified"] is True
    floor = record["remainder_source"]["roundoff_floor"]
    assert floor > native_record["remainder_source"]["roundoff_floor"]
    for band in ("active", "inband"):
        assert (
            record["edge"]["bands"][band]["edge_floor"]
            > native_record["edge"]["bands"][band]["edge_floor"]
        )
    # A gated source requires its edge array, and the complement the fields that
    # drove the atom, on the response lattice.
    with pytest.raises(BackendError, match="requires its edge array"):
        project_atomic_sources(
            polarisation,
            current,
            result,
            problem,
            bundle,
            complement.prefactor,
            fields=fields,
        )
    with pytest.raises(BackendError, match="requires the fields that drove the atom"):
        project_atomic_sources(
            polarisation,
            current,
            result,
            problem,
            bundle,
            complement.prefactor,
            edge=edge,
        )
    with pytest.raises(BackendError, match="requires the fields that drove the atom"):
        atomic_edge_source(result, problem, bundle)
    with pytest.raises(BackendError, match="on the response lattice"):
        atomic_edge_source(result, problem, bundle, fields=fields[:, :-1])
    # Fields of the right shape that are not the ones the result was computed from
    # (the whole field in place of the drive, say) are refused by their identity.
    other = np.nextafter(fields, np.inf)
    with pytest.raises(BackendError, match="other fields than the ones that drove"):
        atomic_edge_source(result, problem, bundle, fields=other)
    with pytest.raises(BackendError, match="other fields than the ones that drove"):
        project_atomic_sources(
            polarisation,
            current,
            result,
            problem,
            bundle,
            complement.prefactor,
            edge=edge,
            fields=other,
        )


def test_a_field_outside_the_window_keeps_the_whole_kerr_term(cubic, complement):
    # SEP 56 check 4, second case: a linear atom and a field with no sample inside
    # the atomic window. The atom receives rows of zeros, so nothing is subtracted:
    # the current and its edge array are zero as a structure, not to rounding, and
    # the source is the Kerr-only source.
    problem, bundle = complement.problem, complement.bundle
    _, span = _window(complement)
    fields, first, _, _ = _histories(complement)
    fields[:, span] = 0.0
    first[:, span] = 0.0
    assert np.any(fields != 0.0)
    result = _result(complement, fields, first, first)
    polarisation, current = atomic_sources(fields, result, problem, bundle)
    assert not np.any(current)
    assert not np.any(atomic_edge_source(result, problem, bundle, fields=fields))
    replaced = _result(cubic, fields, first, first, np.zeros_like(first))
    kerr_only, zero = atomic_sources(fields, replaced, cubic.problem, cubic.bundle)
    assert not np.any(zero)
    # One product of the same operands in two problems: two roundings at most.
    assert_within(polarisation, kerr_only, 2 * _EPS, what="the whole Kerr term")


def _smooth(samples):
    """Return whether a length has no prime factor above 5."""
    for prime in (2, 3, 5):
        while samples % prime == 0:
            samples //= prime
    return samples == 1


def test_without_a_window_or_a_band_the_complement_is_the_first_form():
    # SEP 56 check 18, the first form recovered: with no atomic window and no
    # drive band, on a field that vanishes on the collar, the source is the native
    # policy's plus the share 1 - r of the Kerr-only source. It ties the sign and
    # size of the subtracted current to the polarisation's own path.
    complement = _case("optmat_complement", cubic_ratio=_RATIO, atomic_window=None)
    native = _case("tdse_native", atomic_window=None)
    problem, bundle = complement.problem, complement.bundle
    descriptor = tdse_descriptor(problem.route)
    assert descriptor is not None and descriptor.atomic_window is None
    times = lattice_times(descriptor.samples, descriptor.spacing)
    row = 1.0 + np.arange(problem.transform.n_nodes)[:, None]
    carrier = np.cos(2 * np.pi * 3.75e14 * times)
    fields = np.ascontiguousarray(row * 4.0 * np.exp(-((times / 3e-15) ** 2)) * carrier)
    # The collar is the gate here; the field is below 2^-60 of its peak on it, so
    # its cube and that cube's derivative are nothing there.
    collar = problem.grids.t_window_fine < 1.0
    assert np.any(collar)
    assert np.max(np.abs(fields[:, collar])) < 2.0**-60 * np.max(np.abs(fields))
    # Both policies are given the same histories, whose remainder has the size of
    # the Kerr current.
    first = 2.0**-150 * fields
    total = first + 2.0**-160 * fields**5
    result = _result(complement, fields, total, first)
    polarisation, current = atomic_sources(fields, result, problem, bundle)
    source, diagnostics = project_atomic_sources(
        polarisation,
        current,
        result,
        problem,
        bundle,
        complement.prefactor,
        edge=atomic_edge_source(result, problem, bundle, fields=fields),
        fields=fields,
    )
    control = _result(native, fields, total, first)
    zero, native_current = atomic_sources(
        fields, control, native.problem, native.bundle
    )
    native_source, native_diagnostics = project_atomic_sources(
        zero,
        native_current,
        control,
        native.problem,
        native.bundle,
        native.prefactor,
        edge=atomic_edge_source(control, native.problem, native.bundle),
    )
    kerr_only, _ = project_atomic_sources(
        polarisation,
        np.zeros_like(current),
        _result(complement, fields, first, first),
        problem,
        bundle,
        complement.prefactor,
        edge=np.zeros_like(current),
        fields=fields,
    )
    collar_weight = problem.grids.omega_window
    expected = native_source + (1.0 - _RATIO) * kerr_only
    residual = float(np.linalg.norm((source - expected) * collar_weight))
    # Tolerance: the two sources' own rounding floors, which hold the derivative's
    # allowance. Measured 9e-38 against a floor of 1.2e-31.
    floor = (
        plain(diagnostics)["complete_source"]["roundoff_floor"]
        + plain(native_diagnostics)["complete_source"]["roundoff_floor"]
    )
    assert residual <= floor
    # The floor is nine decades below the share the model's term removes, and a
    # term of the wrong sign would miss by twice that share.
    share = float(np.linalg.norm(_RATIO * kerr_only * collar_weight))
    assert floor < 1e-8 * share
    wrong = native_source + (1.0 + _RATIO) * kerr_only
    assert np.linalg.norm((source - wrong) * collar_weight) > 1.9 * share


def _spectrum(case):
    """Return a lab-frame spectrum with content in every bin of the grid."""
    bins = case.problem.grids.omega.size
    index = np.arange(bins, dtype=np.float64)
    return ((1.0 + index % 5) * np.exp(0.7j * index)).reshape(1, 1, bins)


def test_without_a_drive_band_the_atom_is_driven_by_the_whole_field(cubic):
    lab = _spectrum(cubic)
    whole = node_fields(cubic.problem, lab, cubic.bundle)
    assert drive_fields(cubic.problem, lab, cubic.bundle, whole) is whole
    # A band that passes every bin of the grid leaves the drive as it was: its
    # weights are exactly one, and the drive is one more synthesis of the same
    # spectrum. A matched computation (SEP 25, class R; SEP 56 check 11): the two
    # roundings of one transform of the lattice's length.
    passing = _case("optmat_cubic", drive_band=TDSEDriveBand(200e-9, 150e-9))
    assert np.all(
        drive_band_weight(TDSEDriveBand(200e-9, 150e-9), passing.problem.grids.omega)
        == 1.0
    )
    same = node_fields(passing.problem, lab, passing.bundle)
    bound = 2 * fft_bound(passing.grid.n_to)
    assert_within(same, whole, bound, what="the whole field under an all-pass band")
    drive = drive_fields(passing.problem, lab, passing.bundle, same)
    assert drive is not same
    assert_within(drive, same, bound, what="an all-pass drive band's drive")
    bare = dataclasses.replace(
        cubic.problem, route=dataclasses.replace(cubic.problem.route, tdse=None)
    )
    with pytest.raises(BackendError, match="requires a TDSE descriptor"):
        drive_fields(bare, lab, cubic.bundle, whole)


def test_a_drive_band_cuts_the_atoms_drive_and_leaves_the_kerr_term_whole():
    band = TDSEDriveBand(600e-9, 500e-9)
    case = _case("optmat_cubic", drive_band=band)
    problem, bundle = case.problem, case.bundle
    lab = _spectrum(case)
    weight = drive_band_weight(band, problem.grids.omega)
    # The grid has bins in the pass band, on the roll-off and in the stop band.
    assert np.any(weight == 1.0) and np.any(weight == 0.0)
    assert np.any((weight > 0.0) & (weight < 1.0))
    whole = node_fields(problem, lab, bundle)
    drive = drive_fields(problem, lab, bundle, whole)
    # The drive is the synthesis of the weighted spectrum, to the bit.
    assert_array_equal(drive, node_fields(problem, lab * weight, bundle))
    assert np.max(np.abs(drive - whole)) > 0.1 * np.max(np.abs(whole))
    # The atom's histories belong to the drive; the Kerr term is the whole field's.
    first, third, fifth = 2.0**-3 * drive, 2.0**-7 * drive**3, 2.0**-11 * drive**5
    result = _result(case, drive, first + third + fifth, first, third)
    polarisation, current = atomic_sources(drive, result, problem, bundle, whole=whole)
    kerr = problem.responses.kerr_coefficients
    assert kerr is not None
    assert_array_equal(
        polarisation[:, 0, :],
        kerr.coefficient
        * bundle.kerr_density
        * whole**2
        * whole
        * problem.grids.t_window_fine,
    )
    filtered, same_current = atomic_sources(drive, result, problem, bundle)
    assert_array_equal(current, same_current)
    assert np.any(filtered != polarisation)
    # A result for the whole field is not the result of this drive.
    with pytest.raises(BackendError, match="does not identify this configuration"):
        atomic_sources(whole, result, problem, bundle, whole=whole)


def test_an_instantaneous_atom_leaves_the_kerr_term_alone_under_a_window_and_band():
    # SEP 56 check 18, an instantaneous atom: one whose remainder is r of optmat's
    # Kerr current for the rows it receives. Its part of the source is then zero
    # and the source is the Kerr-only source of the whole field.
    band = TDSEDriveBand(600e-9, 500e-9)
    case = _case("optmat_complement", cubic_ratio=_RATIO, drive_band=band)
    problem, bundle = case.problem, case.bundle
    descriptor = tdse_descriptor(problem.route)
    assert descriptor is not None
    lab = _spectrum(case)
    whole = node_fields(problem, lab, bundle)
    drive = drive_fields(problem, lab, bundle, whole)
    weight = drive_band_weight(band, problem.grids.omega)
    assert_array_equal(drive, node_fields(problem, lab * weight, bundle))
    # The drive has content across the band's roll-off and in the window's tapers.
    assert np.any((weight > 0.0) & (weight < 1.0))
    assert np.max(np.abs(drive - whole)) > 0.1 * np.max(np.abs(whole))
    gate, span = _window(case)
    taper = (gate > 0.0) & (gate < 1.0)
    assert np.max(np.abs(drive[:, taper])) > 0.1 * np.max(np.abs(drive))
    # One component: the Kerr leaf's density is the response's, so the atom's
    # per-atom Kerr current is the macroscopic one over the density.
    assert bundle.kerr_density == bundle.density

    def atom(rows):
        """Return the fake atom's histories for the rows it is given."""
        share, _ = _model_share(case, rows, span)
        first = np.zeros_like(drive)
        first[:, span] = 2.0**-170 * rows
        return first, first + share / bundle.density

    rows = drive[:, span] * gate[span]
    first, total = atom(rows)
    result = _result(case, drive, total, first)
    polarisation, current = atomic_sources(drive, result, problem, bundle, whole=whole)
    edge = atomic_edge_source(result, problem, bundle, fields=drive)
    assert edge is not None
    # Tolerance: two derivatives; the atom's own sum and subtraction of its first
    # order, the division and product by the density, the source's subtraction and
    # the gate's product, 8 eps of the Kerr current together.
    share, rounding = _model_share(case, rows, span)
    allowed = rounding + 8 * _EPS * np.abs(share)
    slope = np.abs(descriptor.source_gate_derivative())
    assert np.all(np.abs(current[:, 0, :]) <= allowed * gate)
    assert np.all(np.abs(edge[:, 0, :]) <= allowed * slope)
    assert np.max(np.abs(share * gate)) > 1e6 * np.max(allowed * gate)
    # The polarisation is the whole cubic term of the whole field.
    kerr = problem.responses.kerr_coefficients
    assert kerr is not None
    assert_array_equal(
        polarisation[:, 0, :],
        kerr.coefficient
        * bundle.kerr_density
        * whole**2
        * whole
        * problem.grids.t_window_fine,
    )
    filtered, same_current = atomic_sources(drive, result, problem, bundle)
    assert_array_equal(current, same_current)
    assert np.any(filtered != polarisation)
    # The projected source is the Kerr-only one, within the source's own floor,
    # which is twelve decades below it.
    source, diagnostics = project_atomic_sources(
        polarisation,
        current,
        result,
        problem,
        bundle,
        case.prefactor,
        edge=edge,
        fields=drive,
    )
    kerr_only, _ = project_atomic_sources(
        polarisation,
        np.zeros_like(current),
        _result(case, drive, first, first),
        problem,
        bundle,
        case.prefactor,
        edge=np.zeros_like(current),
        fields=drive,
    )
    collar = problem.grids.omega_window
    floor = plain(diagnostics)["remainder_source"]["roundoff_floor"]
    assert np.linalg.norm((source - kerr_only) * collar) <= floor
    assert floor < 1e-10 * np.linalg.norm(kerr_only * collar)
    # The test fails for an E_d taken before the gate or before the band: an atom
    # that returned the Kerr current of those rows leaves a current far above the
    # tolerance.
    for other in (drive[:, span], whole[:, span] * gate[span]):
        first, total = atom(other)
        mismatch = _result(case, drive, total, first)
        _, left = atomic_sources(drive, mismatch, problem, bundle, whole=whole)
        assert np.max(np.abs(left)) > 1e6 * np.max(allowed * gate)


@pytest.mark.parametrize("policy", ["tdse_native", "optmat_cubic", "optmat_complement"])
def test_a_continued_source_composes_with_each_kerr_policy(policy):  # noqa: PLR0915
    """SEP 60 sections 4.3 and 5: the term adds to each Kerr policy's source without
    changing the gated remainder, its edge term or the Kerr polarisation, and under
    a drive band its field is the field that drove the atom, not the whole field.

    A drive band is admitted with the two optmat policies only, so the native
    control runs without one.
    """
    band = None if policy == "tdse_native" else TDSEDriveBand(600e-9, 500e-9)
    extra = {"cubic_ratio": _RATIO} if policy == "optmat_complement" else {}

    def build(continuation):
        # A 5 fs taper, which the fixture's lattice resolves, and a 20 fs window,
        # inside the plateau of the 40 fs grid's collar.
        window = TDSEAtomicWindow(20e-15, 5e-15, continuation=continuation)
        return _case(policy, drive_band=band, atomic_window=window, **extra)

    held_case, case = build("none"), build("escaped_electrons")
    problem, bundle = case.problem, case.bundle
    descriptor = tdse_descriptor(problem.route)
    assert descriptor is not None and descriptor.atomic_window is not None
    lab = _spectrum(case)
    whole = node_fields(problem, lab, bundle)
    drive = drive_fields(problem, lab, bundle, whole)
    banded = band is not None
    assert (drive is not whole) is banded
    # Currents of the term's own size, so that the sum below is decided by the term
    # and not by the rounding of a far larger remainder. The term is a rate,
    # (e^2 / m_e) c n E with e^2 / m_e = 2.8e-8 and n up to 1e-3, about 2^-35 E, and
    # it enters the source over i omega, omega about 2^51 rad/s: a current of
    # about 2^-86 E per atom, on the part of the lattice where c acts.
    unit = 2.0 ** np.ceil(np.log2(np.max(np.abs(drive))))
    relative = drive / unit
    first, fifth = 2.0**-66 * drive, 2.0**-69 * unit * relative**5
    third = 2.0**-67 * unit * relative**3 if policy == "optmat_cubic" else None
    total = first + fifth + (0.0 if third is None else third)
    # An escaped norm that rises through the window, zero outside it as the binding
    # pads it.
    window = descriptor.atomic_window
    times = lattice_times(descriptor.samples, descriptor.spacing)
    norm = np.zeros_like(drive)
    span = slice(window.first, window.last + 1)
    norm[:, span] = 1e-3 / (1 + np.exp(-times[span] / 2e-15))

    def assemble(one, escaped):
        result = _result(one, drive, total, first, third, escaped)
        polarisation, current = atomic_sources(
            drive, result, one.problem, one.bundle, whole=whole
        )
        edge = atomic_edge_source(result, one.problem, one.bundle, fields=drive)
        return result, polarisation, current, edge

    held_result, held_polarisation, held_current, held_edge = assemble(held_case, None)
    result, polarisation, current, edge = assemble(case, norm)
    # The term changes none of the policy's own arrays.
    assert_array_equal(polarisation, held_polarisation)
    assert_array_equal(current, held_current)
    assert_array_equal(edge, held_edge)
    assert (
        atomic_continuation_source(
            drive, held_result, held_case.problem, held_case.bundle
        )
        is None
    )
    # The rate is built from the drive, with the norm held from the window's end.
    rate = atomic_continuation_source(drive, result, problem, bundle)
    assert rate is not None
    weight = descriptor.continuation_weight()
    assert weight is not None
    held_norm = norm.copy()
    held_norm[:, window.last + 1 :] = norm[:, window.last, None]
    scale = bundle.density * descriptor.remainder_scale * CHARGE_MASS_RATIO
    assert_array_equal(rate[:, 0, :], scale * (weight * held_norm * drive))
    if banded:
        # The whole field would give another rate, and it is not the field of this
        # result: the assembly refuses it.
        assert np.max(np.abs(drive - whole)) > 0.1 * np.max(np.abs(whole))
        from_whole = scale * (weight * held_norm * whole)
        difference = np.max(np.abs(rate[:, 0, :] - from_whole))
        assert difference > 0.1 * np.max(np.abs(from_whole))
        with pytest.raises(BackendError, match="this configuration and field"):
            atomic_continuation_source(whole, result, problem, bundle)

    def project(one, parts, **arrays):
        return project_atomic_sources(
            parts[1],
            parts[2],
            parts[0],
            one.problem,
            one.bundle,
            one.prefactor,
            **arrays,
        )[0]

    held_source = project(
        held_case,
        (held_result, held_polarisation, held_current),
        edge=held_edge,
        fields=drive,
    )
    source = project(
        case,
        (result, polarisation, current),
        edge=edge,
        fields=drive,
        continuation=rate,
    )
    zero = np.zeros_like(current)
    silent = _result(
        case, drive, first, first, None if third is None else 0 * drive, norm
    )
    term = project(
        case,
        (silent, np.zeros_like(polarisation), zero),
        edge=zero,
        fields=drive,
        continuation=rate,
    )
    # The source is the held source plus the term. Rounding: with f the current
    # factor, f ((X - E) + K), f (X - E) and f K are three complex products (2 eps of
    # each), after one addition and before two subtractions (eps / 2 each): at most
    # 8 eps of the three magnitudes, per bin.
    allowed = 8 * _EPS * (np.abs(source) + np.abs(held_source) + np.abs(term))
    assert np.all(np.abs(source - held_source - term) <= allowed)
    active = problem.grids.active_mask
    size = float(np.linalg.norm(term[..., active]))
    assert size > 1e6 * np.linalg.norm(allowed[..., active])
    # The term decides the sum: it is 0.76 (native) to 0.88 of the source.
    assert size > 0.5 * float(np.linalg.norm(source[..., active]))
