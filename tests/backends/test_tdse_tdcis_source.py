# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Assemble the windowed cubic-replacement source of argon TDCIS.

The remainder ``J - j_1 - j_3`` is gated and made edge-free exactly as the native
remainder is; optmat's cubic term is never gated. Every manufactured history is a
dyadic polynomial of a small-integer field, so each subtraction here is exact and
the comparisons with the native control are bitwise.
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
    project_atomic_sources,
    source_record,
)
from solprop.driver import Simulation
from solprop.exceptions import BackendError, MaterialRangeWarning
from solprop.grid import FieldGrid
from solprop.nonlinear.tdse import TDSEExecution
from solprop.stats import StatsSpec
from solprop.translate.routes import tdse_descriptor
from solprop.translate.tdse import TDSEResult, waveform_identity


def _case(kerr_model):
    response = argon_response(kerr_model=kerr_model, atomic_window="auto")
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
