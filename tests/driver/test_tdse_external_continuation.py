# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Continue the electrons an external atom frees (SEP 64 section 4.3, V13).

One law of freed electrons, whose fraction is still rising in the closing taper, goes
through the binding as a factory in a worker, as a law in this process and as the
manufactured haCC provider's response with its own norm. The source each mode receives
is compared with the free charges' on the whole lattice, at two modes of a capillary.
"""

import warnings
from typing import Any

import numpy as np
import pytest
from numpy.testing import assert_array_equal
from tests import external_atoms
from tests.backends.test_tdse_continuation import K
from tests.backends.test_tdse_multimode_composition import (
    OMEGA0,
    _case,
    _norms,
    _over_i_omega,
    _projected,
    _pulse,
    _spectrum,
)
from tests.edge_source_cases import evaluate
from tests.external_atoms import external_response, factory_atom, law_atom
from tests.hacc_cases import hacc_response, install, preset_basis

from solprop.backends.tdse_source import node_fields
from solprop.driver import tdse
from solprop.exceptions import MaterialError, SolpropWarning
from solprop.grid import planck_taper
from solprop.nonlinear.tdse import TDSEAtomicWindow, TDSEExecution
from solprop.output.tdse_archive import open_tdse_archive

RADIUS = 2.0e-9


def _through(case, fields, law=None) -> tuple[Any, Any]:
    """Return the binding's result for `fields` and its metadata."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SolpropWarning)
        binding = tdse.prepare_binding(
            case.descriptor, TDSEExecution(max_batch_rows=8), len(fields), law=law
        )
        try:
            binding.reserve(1)
            result = binding.evaluate(fields, z=0.0, purpose="startup")
            return result, binding.metadata()
        finally:
            binding.close()


@pytest.mark.medium
@pytest.mark.parametrize("duration", [40e-15, 60e-15, 80e-15])
@pytest.mark.parametrize("radius", [RADIUS, None], ids=["norm", "fraction"])
def test_the_continued_source_is_the_free_charges_on_the_whole_lattice(
    monkeypatch, duration, radius
):
    window = TDSEAtomicWindow(duration, 5e-15)
    law_form = law_atom(escaped_norm=True, escape_radius=radius)
    # The law is told where its window starts, which its case knows first.
    case = _case(
        external_response(law_form, atomic_window=window),
        "He",
        160e-15,
        external_atoms.law(),
    )
    record = case.descriptor.atomic_window
    assert record is not None and case.descriptor.continuation == "escaped_electrons"
    start = float(case.times[record.first])
    # HE_12 reaches the closing taper of every window and passes it.
    times = case.grid.t
    late = planck_taper(times, 5e-15, 15e-15, 42e-15, 55e-15)
    lab = _spectrum(
        3e4 * _pulse(times, 0.0, 10e-15) + 6e3 * late * np.cos(OMEGA0 * times),
        2e4 * late * np.cos(OMEGA0 * times),
    )
    fields = node_fields(case.problem, lab, case.bundle)

    result, metadata = _through(case, fields, external_atoms.freed(start))
    assert "norm_rise" in metadata["continuation"]
    factory = factory_atom(
        "make_freed",
        parameters={"start": start, "escape_radius": radius},
        escaped_norm=True,
        escape_radius=radius,
    )
    other = _case(external_response(factory, atomic_window=window), "He", 160e-15)
    results = [_through(other, fields)[0]]
    fake = install(monkeypatch)

    def response(drive, spacing):
        reply = external_atoms.freed(start)(drive, spacing)
        return reply.first_order_current, reply.total_current

    fake.response = response
    spacing = case.descriptor.spacing
    fake.norm = lambda drive: external_atoms.freed(start)(drive, spacing).escaped_norm
    hacc = hacc_response(preset_basis(1), atomic_window=window)
    results.append(_through(_case(hacc, "He", 160e-15), fields)[0])
    assert result.escaped_norm is not None
    for one in results:
        assert_array_equal(one.total_current, result.total_current)
        assert_array_equal(one.escaped_norm, result.escaped_norm)

    # The free charges: the fraction rises to the window's last sample and is held.
    norm = np.array(result.escaped_norm)
    at_end = norm[:, record.last]
    plateau_end = np.searchsorted(case.times, case.times[record.last] - 5e-15)
    assert np.all(norm[:, plateau_end] < 0.999 * at_end)
    norm[:, record.last :] = at_end[:, None]
    collar = case.problem.grids.t_window_fine
    absorbed = case.problem.grids.omega_window
    rate = np.fft.rfft(K * collar * norm * fields)
    reference = _projected(case, case.bundle.density * _over_i_omega(case, rate))
    held_case = _case(
        external_response(
            law_form, atomic_window=TDSEAtomicWindow(duration, 5e-15, "none")
        ),
        "He",
        160e-15,
        external_atoms.law(),
    )
    ours = evaluate(
        case, result.total_current, fields=fields, escaped=result.escaped_norm
    )
    held = evaluate(held_case, result.total_current, fields=fields)
    assert ours.budget is not None
    diagnostics: Any = ours.diagnostics["continuation"]
    # Four budgets, as SEP 60's T2 counts them, and the term's alias diagnostic.
    budget = _norms(ours.budget[:, 0])
    allowed = 4 * budget + diagnostics["bands"]["active"]["alias_difference"]
    error = _norms((ours.source[:, 0] - reference) * absorbed)
    assert np.all(error <= allowed)
    # The norm still rises where it is held, and that kink is in the alias diagnostic.
    assert np.all(allowed < 1e-4 * _norms(reference * absorbed))
    term = _norms((ours.source - held.source)[:, 0] * absorbed)
    assert np.all(term > 1e3 * budget)
    missed = _norms((held.source[:, 0] - reference) * absorbed)
    assert np.all(missed > 10 * allowed)


def test_the_continuation_follows_the_declared_norm():
    window = TDSEAtomicWindow(8e-15, 1e-15)
    for escaped, resolved in ((True, "escaped_electrons"), (False, "none")):
        response = external_response(
            law_atom(escaped_norm=escaped), atomic_window=window
        )
        assert isinstance(response.atomic_window, TDSEAtomicWindow)
        assert response.atomic_window.continuation == resolved
        assert response.escape_radius is None
    asked = TDSEAtomicWindow(8e-15, 1e-15, "escaped_electrons")
    with pytest.raises(MaterialError, match="declare escaped_norm=True"):
        external_response(law_atom(), atomic_window=asked)
    held = TDSEAtomicWindow(8e-15, 1e-15, "none")
    response = external_response(
        law_atom(escaped_norm=True, escape_radius=RADIUS), atomic_window=held
    )
    assert response.atomic_window == held and response.escape_radius == RADIUS


def test_the_archive_stores_no_bound_for_a_continued_external_atom(tmp_path):
    from tests.driver.test_tdse_external import (  # noqa: PLC0415
        _bind,
        _descriptor,
        _evaluate,
        _fields,
        writer,
    )

    archive = writer(tmp_path / "raw.h5")
    binding = _bind(
        _descriptor(law_atom(escaped_norm=True)),
        law=external_atoms.counting(),
        archive=archive,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SolpropWarning)
        _evaluate(binding, _fields(3))
    binding.close()
    archive.close()
    with open_tdse_archive(tmp_path / "raw.h5") as reader:
        evaluation: Any
        (evaluation,) = reader.evaluations()
        assert "escaped_norm" in reader.raw(evaluation, 0)
        assert evaluation.continuation is not None
        assert evaluation.continuation["neglected_current_bound_at_window_end"] is None
        assert len(evaluation.continuation["norm_at_window_end"]) == 3
