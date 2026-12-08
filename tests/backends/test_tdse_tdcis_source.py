# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Assemble the windowed cubic-replacement and complement sources of argon TDCIS.

The remainder ``J - j_1 - j_3`` is gated and made edge-free exactly as the native
remainder is; optmat's cubic term is never gated. The complement's current is the
native remainder ``J - j_1`` itself, beside the share ``1 - r`` of optmat's cubic
term. Every manufactured history is a dyadic polynomial of a small-integer field, so
each subtraction here is exact and the comparisons with the native control are
bitwise.
"""

import dataclasses
import warnings

import numpy as np
import pytest
from numpy.testing import assert_array_equal
from tests.edge_source_cases import case_from_problem
from tests.hacc_cases import argon_response, plain

from solprop.backends.tdse_source import (
    atomic_edge_source,
    atomic_sources,
    drive_fields,
    node_fields,
    project_atomic_sources,
    source_record,
)
from solprop.driver import Simulation
from solprop.exceptions import BackendError, MaterialRangeWarning
from solprop.grid import FieldGrid
from solprop.nonlinear.tdse import TDSEDriveBand, TDSEExecution
from solprop.stats import StatsSpec
from solprop.translate.routes import tdse_descriptor
from solprop.translate.tdse import TDSEResult, drive_band_weight, waveform_identity


def _case(kerr_model, **changes):
    response = argon_response(kerr_model=kerr_model, atomic_window="auto", **changes)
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


def _result(case, fields, total, first, third=None):
    return TDSEResult(
        total,
        first,
        input_identity=waveform_identity(fields),
        configuration_identity=case.descriptor.identity,
        valid=np.ones(fields.shape, dtype=bool),
        shadow_orders=(1,) if third is None else (1, 3),
        third_order_current=third,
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


def test_the_complement_is_the_native_current_beside_a_share_of_the_cubic_term(
    cubic, native, complement
):
    fields, first, third, fifth = _histories(complement)
    total = first + third + fifth
    # The provider is asked for the first order alone: the model's third order
    # stays in the remainder, as it does in the native control's.
    result = _result(complement, fields, total, first)
    control = _result(native, fields, total, first)
    record = source_record(complement.problem)
    assert record["gated"] is True
    assert record == source_record(native.problem)
    polarisation, current = atomic_sources(
        fields, result, complement.problem, complement.bundle
    )
    zero, expected = atomic_sources(fields, control, native.problem, native.bundle)
    assert_array_equal(current, expected)
    assert not np.any(zero) and np.any(current != 0.0)
    edge = atomic_edge_source(result, complement.problem, complement.bundle)
    expected_edge = atomic_edge_source(control, native.problem, native.bundle)
    assert edge is not None and expected_edge is not None
    assert_array_equal(edge, expected_edge)
    # A third order the provider also returned is not subtracted.
    offered = _result(complement, fields, total, first, third)
    _, same = atomic_sources(fields, offered, complement.problem, complement.bundle)
    assert_array_equal(same, current)
    assert_array_equal(
        atomic_edge_source(offered, complement.problem, complement.bundle), edge
    )
    # The polarisation is the compiled cubic of the whole lattice, never gated by
    # the window, and its coefficient is 1 - r of the cubic replacement's.
    kerr = complement.problem.responses.kerr_coefficients
    whole_kerr = cubic.problem.responses.kerr_coefficients
    assert kerr is not None and whole_kerr is not None
    assert_array_equal(
        polarisation[:, 0, :],
        kerr.coefficient
        * complement.bundle.kerr_density
        * fields**2
        * fields
        * complement.problem.grids.t_window_fine,
    )
    descriptor = tdse_descriptor(complement.problem.route)
    assert descriptor is not None
    gate = descriptor.source_gate()
    assert gate is not None
    outside = gate == 0.0
    assert np.any(polarisation[:, 0, outside]) and not np.any(current[:, 0, outside])
    replaced = _result(cubic, fields, total, first, third)
    replacement, _ = atomic_sources(fields, replaced, cubic.problem, cubic.bundle)
    assert np.any(replacement != 0.0)
    # (1 - r) enters before the compiler's own factors on one side and after every
    # product on the other. Six rounded products each way, half an ulp apiece: the
    # coefficient with (1 - r) or eps0, eps0 or the density, the density or E^2, E,
    # the collar, and (1 - r) last on the other side.
    share = (1.0 - _RATIO) * replacement
    assert np.all(np.abs(polarisation - share) <= 12 * 2.0**-53 * np.abs(share))


def test_the_complements_projected_source_is_the_native_one_plus_its_cubic_share(
    native, complement
):
    fields, first, third, fifth = _histories(complement)
    total = first + third + fifth
    result = _result(complement, fields, total, first)
    polarisation, current = atomic_sources(
        fields, result, complement.problem, complement.bundle
    )
    edge = atomic_edge_source(result, complement.problem, complement.bundle)
    source, diagnostics = project_atomic_sources(
        polarisation,
        current,
        result,
        complement.problem,
        complement.bundle,
        complement.prefactor,
        edge=edge,
    )
    assert np.all(np.isfinite(source))
    assert plain(diagnostics)["edge"]["steady_current_certificate"] <= 1e-10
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
    only_cubic, _ = project_atomic_sources(
        polarisation,
        np.zeros_like(current),
        _result(complement, fields, first, first),
        complement.problem,
        complement.bundle,
        complement.prefactor,
        edge=np.zeros_like(current),
    )
    # One addition of the two projected parts: a few ulp of the larger part per bin.
    scale = np.abs(native_source) + np.abs(only_cubic)
    assert np.all(np.abs(source - (native_source + only_cubic)) <= 4e-16 * scale)
    assert np.any(only_cubic != 0.0)
    # The cancelled operands are the native control's: no third order among them.
    floor = plain(diagnostics)["remainder_source"]["roundoff_floor"]
    assert floor == plain(native_diagnostics)["remainder_source"]["roundoff_floor"]
    # A gated source requires its edge array.
    with pytest.raises(BackendError, match="requires its edge array"):
        project_atomic_sources(
            polarisation,
            current,
            result,
            complement.problem,
            complement.bundle,
            complement.prefactor,
        )


def _spectrum(case):
    """Return a lab-frame spectrum with content in every bin of the grid."""
    bins = case.problem.grids.omega.size
    index = np.arange(bins, dtype=np.float64)
    return ((1.0 + index % 5) * np.exp(0.7j * index)).reshape(1, 1, bins)


def test_without_a_drive_band_the_atom_is_driven_by_the_whole_field(cubic):
    lab = _spectrum(cubic)
    whole = node_fields(cubic.problem, lab, cubic.bundle)
    assert drive_fields(cubic.problem, lab, cubic.bundle, whole) is whole
    # A band that passes every bin of the grid changes no bit of the drive.
    passing = _case("optmat_cubic", drive_band=TDSEDriveBand(200e-9, 150e-9))
    assert np.all(
        drive_band_weight(TDSEDriveBand(200e-9, 150e-9), passing.problem.grids.omega)
        == 1.0
    )
    same = node_fields(passing.problem, lab, passing.bundle)
    assert_array_equal(same, whole)
    assert_array_equal(drive_fields(passing.problem, lab, passing.bundle, same), same)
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


def test_a_drive_band_leaves_the_complements_cubic_share_whole():
    band = TDSEDriveBand(600e-9, 500e-9)
    case = _case("optmat_complement", cubic_ratio=_RATIO, drive_band=band)
    problem, bundle = case.problem, case.bundle
    lab = _spectrum(case)
    whole = node_fields(problem, lab, bundle)
    drive = drive_fields(problem, lab, bundle, whole)
    weight = drive_band_weight(band, problem.grids.omega)
    assert_array_equal(drive, node_fields(problem, lab * weight, bundle))
    assert np.max(np.abs(drive - whole)) > 0.1 * np.max(np.abs(whole))
    # The model's own third order belongs to the drive, with the rest of its
    # remainder; optmat's share of the cubic is the whole field's.
    first, third, fifth = 2.0**-3 * drive, 2.0**-7 * drive**3, 2.0**-11 * drive**5
    result = _result(case, drive, first + third + fifth, first)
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
    assert np.any(filtered != polarisation) and np.any(current != 0.0)
