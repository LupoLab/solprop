# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Bind an external atom, in both forms (SEP 64 section 7: V2, V3, V5, V6, V8, V9, V12).

The atoms are the manufactured laws of ``tests/external_atoms.py``. A factory is served
by its own adapter in this process, on the channel a law runs on, except where the test
is about the worker itself.
"""

import dataclasses
import json
import os
import signal
import sys
import warnings
from typing import Any

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from tests import external_atoms
from tests.external_atoms import (
    FAULTS,
    external_response,
    factory_atom,
    law_atom,
)
from tests.tdse_archive_cases import writer

import edge_source_cases
from hacc_cases import cubic_current
from runtime_types import unchecked
from solprop._interrupts import committing, handled
from solprop.backends.tdse_source import (
    atomic_edge_source,
    atomic_sources,
    project_atomic_sources,
)
from solprop.driver import tdse
from solprop.driver._external import ExternalAdapter
from solprop.driver._external_atom import check_law
from solprop.driver._in_process import InProcessChannel
from solprop.driver.atomic_provider import (
    AtomicResponse,
    LawProvider,
    PlanRequest,
    available_threads,
    optmat_first_order,
)
from solprop.exceptions import (
    BackendError,
    DriverError,
    RunTerminated,
    StopRequested,
    TDSEDomainWarning,
    TDSEUnqualifiedModelWarning,
)
from solprop.grid import FieldGrid
from solprop.log import StopFlag
from solprop.nonlinear.responses import KerrResponse
from solprop.nonlinear.tdse import TDSEAtomicWindow, TDSEExecution
from solprop.output import open_tdse_archive
from solprop.translate.tdse import TDSEDescriptor

_GRID = FieldGrid.from_limits(1e-3, 800e-9, (400e-9, 1600e-9), 10e-15)
_N = _GRID.n_to
GAMMA = 5.2e-53


HELD = TDSEAtomicWindow(8e-15, 1e-15, "none")


def _descriptor(atom, grid=_GRID, **changes):
    return TDSEDescriptor.from_response(external_response(atom, **changes), grid)


def _fields(rows, scale=1e6):
    row = np.arange(rows, dtype=np.float64)[:, None]
    sample = np.arange(_N, dtype=np.float64)[None, :]
    return scale * (((row + sample) % 7) - 3) / 4


def _bind(descriptor, n_nodes=3, execution=None, **options) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", TDSEUnqualifiedModelWarning)
        return tdse.prepare_binding(
            descriptor,
            TDSEExecution(max_batch_rows=2) if execution is None else execution,
            n_nodes,
            **options,
        )


def _reading(path) -> Any:
    """Open an archive; its records are read untyped."""
    return open_tdse_archive(path)


def _evaluate(binding, fields):
    binding.reserve(1)
    try:
        return binding.evaluate(fields, z=0.1, purpose="startup", density=2.0)
    finally:
        binding.release_reservation()


def _plain(record):
    return json.loads(json.dumps(record, allow_nan=False))


@pytest.fixture
def served(monkeypatch):
    """Serve a factory's adapter in this process; return the channels opened."""
    channels = []

    def open_provider(*, stop=None, limit, atom=None, law=None):
        del stop
        assert atom is not None
        channel = InProcessChannel(lambda: ExternalAdapter(law), limit)
        channels.append(channel)
        return channel

    monkeypatch.setattr(tdse, "_open_provider", open_provider)
    return channels


# --- V2, V3: the currents by name, and the source they make --------------------------


def _source_case(window):
    """Return an assembled problem whose atom is an external law."""
    case = edge_source_cases.make_case(window=window)
    descriptor = _descriptor(law_atom(), case.grid, atomic_window=window)
    route: Any = case.problem.route
    problem = dataclasses.replace(
        case.problem,
        route=dataclasses.replace(
            route, tdse=dataclasses.replace(route.tdse, descriptor=descriptor)
        ),
    )
    return dataclasses.replace(case, problem=problem)


def _source(case, law, pulse):
    """Return the modal source of a law driven by one pulse on every node."""
    rows = case.problem.transform.n_nodes
    fields = np.tile(pulse, (rows, 1))
    binding = _bind(case.descriptor, rows, law=law)
    try:
        result = _evaluate(binding, fields)
    finally:
        binding.close()
    problem, bundle = case.problem, case.bundle
    polarisation, current = atomic_sources(fields, result, problem, bundle)
    source, _ = project_atomic_sources(
        polarisation,
        current,
        result,
        problem,
        bundle,
        case.prefactor,
        edge=atomic_edge_source(result, problem, bundle, fields=fields),
    )
    return source[0, 0]


def _pulse(case, centre):
    times = case.times - centre
    return 2e10 * np.exp(-((times / 3e-15) ** 2)) * np.cos(2.355e15 * times)


def _cubic_law(fields, spacing):
    first = optmat_first_order(fields, spacing, "He")
    return AtomicResponse(
        total_current=first + cubic_current(fields, spacing, GAMMA),
        first_order_current=first,
    )


def _held_source(case, remainder):
    """Return SEP 26's source of a remainder: ``F[gS] - F[g'S] / (i omega)``."""
    gate = edge_source_cases.gate_values(case)
    slope = case.descriptor.source_gate_derivative()
    raw = np.zeros(case.omega.size, dtype=complex)
    raw[case.active] = case.raw_dft(gate * remainder)[case.active] - case.raw_dft(
        slope * remainder
    )[case.active] / (1j * case.omega[case.active])
    return case.to_source(raw)[0, 0]


def _relative(value, reference):
    return np.linalg.norm(value - reference) / np.linalg.norm(reference)


@pytest.mark.medium
def test_a_cubic_law_gives_the_kerr_source_sign_included():
    window = TDSEAtomicWindow(50e-15, 5e-15)
    case = _source_case(window)
    pulse = _pulse(case, 0.0)
    source = _source(case, _cubic_law, pulse)
    # The compiled Kerr response of the same coefficient, with no atom at all.
    kerr = edge_source_cases.make_case(
        window=None,
        kerr_model="optmat_cubic",
        responses=(KerrResponse(chi3=GAMMA, thg=True),),
    )
    quiet = np.zeros((kerr.problem.transform.n_nodes, kerr.grid.n_to))
    fields = np.tile(pulse, (len(quiet), 1))
    record = edge_source_cases.TDSEResult(
        quiet,
        quiet,
        input_identity=edge_source_cases.waveform_identity(fields),
        configuration_identity=kerr.descriptor.identity,
        valid=np.ones(quiet.shape, dtype=bool),
        shadow_orders=(1, 3),
        third_order_current=quiet,
        third_order_dipole=quiet,
    )
    polarisation, current = atomic_sources(fields, record, kerr.problem, kerr.bundle)
    expected, _ = project_atomic_sources(
        polarisation, current, record, kerr.problem, kerr.bundle, kerr.prefactor
    )
    # The pulse is below 1e-20 of its peak at both tapers, so the gate leaves it.
    assert _relative(source, expected[0, 0]) <= 1e-8


@pytest.mark.medium
def test_a_pulse_in_the_trailing_taper_keeps_the_gated_drive_and_the_edge_term():
    window = TDSEAtomicWindow(40e-15, 5e-15)
    case = _source_case(window)
    _, _, one_high, zero_high = case.descriptor.source_breakpoints()
    pulse = _pulse(case, (one_high + zero_high) / 2)
    gate = edge_source_cases.gate_values(case)
    source = _source(case, _cubic_law, pulse)
    spacing = case.grid.dt_fine

    def cubic(drive):
        return cubic_current(drive[None, :], spacing, GAMMA)[0]

    expected = _held_source(case, cubic(gate * pulse))
    assert _relative(source, expected) <= 1e-8
    # The ungated drive, or the source without its edge term, would be seen.
    assert _relative(_held_source(case, cubic(pulse)), expected) > 0.1
    truncated = edge_source_cases.truncating_source(case, cubic(gate * pulse))[0, 0]
    assert _relative(truncated, expected) > 0.1


@pytest.mark.medium
@pytest.mark.parametrize("part", ["free", "loss"])
def test_each_part_of_a_rate_law_reaches_the_source_in_its_closed_form(part):
    """A free-electron current, and the current that pays for the ionisation (V3)."""
    window = TDSEAtomicWindow(40e-15, 5e-15)
    case = _source_case(window)
    spacing = case.grid.dt_fine
    charge2_mass, work = 2.8179403e-8, 3.94e-18

    def current(fields):
        """Return the part's current, from a manufactured ionised fraction."""
        strength = (fields / 2e10) ** 2
        rate = 1e13 * strength**4
        fraction = 1 - np.exp(-np.cumsum(rate, axis=-1) * spacing)
        if part == "free":
            return charge2_mass * np.cumsum(fraction * fields, axis=-1) * spacing
        birth = rate * (1 - fraction)
        return work * birth * fields / (fields**2 + 1e12)

    def law(fields, spacing):
        first = optmat_first_order(fields, spacing, "He")
        return AtomicResponse(
            total_current=first + current(fields), first_order_current=first
        )

    pulse = _pulse(case, -4e-15)
    expected = _held_source(case, current(edge_source_cases.gate_values(case) * pulse))
    assert np.linalg.norm(expected) > 0
    assert _relative(_source(case, law, pulse), expected) <= 1e-8


# --- V6: preparation ------------------------------------------------------------------


def test_a_factory_is_prepared_and_recorded(served):
    atom = factory_atom(parameters={"model_digest": "table-7"})
    binding = _bind(_descriptor(atom))
    record = _plain(binding.metadata())
    assert record["model"] == "external"
    external = record["external"]
    assert external["form"] == "factory" and external["qualified"] is False
    assert external["basis_identity"] == atom.identity
    observed = external["observed"]
    assert observed["execution"] == "worker"
    assert observed["module"] == "external_atoms"
    assert observed["model_digest"] == "table-7"
    assert len(observed["module_sha256"]) == 64
    assert observed["distribution"] is None and external["resumed"] is None
    assert record["plans"]["rows_2"]["memory_bytes"] == "unreported"
    assert not any(name.startswith("plan.") for name in binding.memory_ledger())
    assert record["build"]["external"]["numpy"] == np.__version__
    binding.close()
    assert not served[0].alive


def test_the_warning_says_what_is_not_known(served):
    descriptor = _descriptor(law_atom(closed_current=False))
    with pytest.warns(TDSEUnqualifiedModelWarning) as caught:
        tdse.prepare_binding(
            descriptor, TDSEExecution(), 3, law=external_atoms.law()
        ).close()
    (message,) = [str(one.message) for one in caught]
    assert "no qualified accuracy" in message
    assert "identified only by that declared string" in message
    assert "not to include the electrons" in message
    with pytest.warns(TDSEUnqualifiedModelWarning) as caught:
        tdse.prepare_binding(_descriptor(factory_atom()), TDSEExecution(), 3).close()
    (message,) = [str(one.message) for one in caught]
    assert "declared string" not in message and "electrons" not in message


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"factory": "no_such_module:make"}, "not importable"),
        ({"factory": "no_such_package.atoms:make"}, "cannot be imported"),
        ({"factory": "external_atoms:absent"}, "cannot be loaded"),
        ({"factory": "external_atoms:not_callable"}, "is not callable"),
        ({"factory": "external_atoms:make_nothing"}, "not an AtomicProvider"),
        ({"parameters": {"typo": 1}}, "refused its parameters"),
        ({"parameters": {"identity": "other"}}, "reports identity='other'"),
        ({"closed_current": False}, "reports closed_current=True"),
        ({"escaped_norm": True, "escape_radius": 1e-9}, "reports escape_radius=None"),
        ({"module_sha256": "0" * 64}, "not the declared 000"),
    ],
)
def test_an_atom_that_is_not_the_declared_one_is_refused(served, changes, message):
    with pytest.raises(BackendError, match=message):
        _bind(_descriptor(factory_atom(**changes)))
    assert not served[0].alive


def test_a_module_inside_a_package_with_a_known_digest_is_accepted(
    served, monkeypatch, tmp_path
):
    from solprop.driver._external import module_digest  # noqa: PLC0415

    package = tmp_path / "atoms_package"
    package.mkdir()
    (package / "__init__.py").write_text("")
    module = package / "model.py"
    module.write_text(
        "from external_atoms import make\n"
        "class Library:\n    build = staticmethod(make)\n"
    )
    monkeypatch.syspath_prepend(tmp_path)
    digest = module_digest(str(module))
    atom = factory_atom(
        factory="atoms_package.model:Library.build", module_sha256=digest
    )
    binding = _bind(_descriptor(atom))
    assert binding.digests == {"module_sha256": digest, "model_digest": None}
    binding.close()
    # A module with no file of its own has no digest.
    assert module_digest(None) is None
    assert module_digest(str(tmp_path / "gone.py")) is None


def test_an_installed_module_names_its_distribution():
    from solprop.driver._external import _distribution  # noqa: PLC0415

    record = _distribution("numpy.fft")
    assert record == {"distribution": "numpy", "distribution_version": np.__version__}


@pytest.mark.parametrize(
    ("execution", "message"),
    [
        (TDSEExecution(device="cuda"), "asks no device"),
        (TDSEExecution(complement="vendor_blas"), "no provider projector"),
    ],
)
def test_provider_settings_an_external_atom_lacks_are_refused(execution, message):
    with pytest.raises(BackendError, match=message):
        _bind(_descriptor(law_atom()), execution=execution, law=external_atoms.law())
    with pytest.raises(BackendError, match=message):
        tdse.DiagnosticSession(law_atom(), execution, law=external_atoms.law())


def test_a_law_is_required_exactly_when_it_is_declared():
    law = external_atoms.law()
    declared = [external_response(law_atom())]
    check_law(declared, law)
    check_law([external_response(factory_atom())], None)
    with pytest.raises(DriverError, match="needs its callable") as caught:
        check_law(declared, None)
    assert caught.value.rule == "tdse-law-form"
    with pytest.raises(DriverError, match="this run has none"):
        check_law([external_response(factory_atom())], law)
    with pytest.raises(DriverError, match="form='factory'"):
        check_law(declared, external_atoms.make())
    with pytest.raises(DriverError, match="must be a callable"):
        check_law(declared, "law")
    with pytest.raises(BackendError, match="no callable was given"):
        _bind(_descriptor(law_atom()))
    provider = object.__new__(LawProvider)
    with pytest.raises(TypeError, match="needs a callable"):
        # Past the session's annotation checker, as an unchecked caller arrives.
        build: Any = unchecked(LawProvider.__init__)
        build(provider, "law", identity="x")


# --- V5: failures ---------------------------------------------------------------------


@pytest.mark.parametrize("form", ["factory", "law"])
@pytest.mark.parametrize("fault", list(FAULTS))
def test_a_failed_call_is_classified_charged_and_recorded(
    served, tmp_path, form, fault
):
    kind, message = FAULTS[fault]
    if form == "factory":
        atom, law = factory_atom("make_faulty", parameters={"fault": fault}), None
    else:
        atom, law = law_atom(), external_atoms.faulty(fault)
    archive = writer(tmp_path / "raw.h5")
    binding = _bind(_descriptor(atom), law=law, archive=archive)
    with pytest.raises(BackendError, match=message) as caught:
        _evaluate(binding, _fields(3))
    assert f"[{kind}]" in str(caught.value)
    assert (binding.ledger.attempted, binding.ledger.failed_calls) == (1, 1)
    (failure,) = _plain(binding.metadata())["failures"]
    assert failure["classification"] == kind
    # The next evaluation gets a channel of its own.
    with pytest.raises(BackendError, match=message):
        _evaluate(binding, _fields(3))
    assert len(served) == 2 and binding.ledger.attempted == 2
    binding.close()
    archive.close()
    with _reading(tmp_path / "raw.h5") as reader:
        stored = [(one.outcome, one.error) for one in reader.evaluations()]
        assert [outcome for outcome, _ in stored] == ["raised", "raised"]
        assert [error["classification"] for _, error in stored] == [kind, kind]


@pytest.mark.medium
def test_a_worker_that_exits_or_prints(tmp_path):
    """In a real worker: the exit is a named failure and the printing none."""
    archive = writer(tmp_path / "raw.h5")
    atom = factory_atom("make_faulty", parameters={"fault": "exit"})
    binding = _bind(_descriptor(atom), archive=archive)
    with pytest.raises(
        BackendError, match=r"without replying \[worker\]\n(?s:.*)atom exits"
    ):
        _evaluate(binding, _fields(3))
    assert (binding.ledger.attempted, binding.ledger.failed_calls) == (1, 1)
    binding.close()
    archive.close()
    atom = factory_atom("make_faulty", parameters={"fault": "print"})
    binding = _bind(_descriptor(atom))
    result = _evaluate(binding, _fields(3))
    binding.close()
    local = _bind(_descriptor(law_atom()), law=external_atoms.law())
    # The worker's arrays are the law's own, bit for bit.
    direct = _evaluate(local, _fields(3))
    local.close()
    assert_array_equal(result.total_current, direct.total_current)
    assert_array_equal(result.first_order_current, direct.first_order_current)


def test_two_bare_arrays_are_no_response():
    from solprop.driver._external import _reply  # noqa: PLC0415

    with pytest.raises(BackendError, match="taken by name") as caught:
        _reply((np.zeros((1, 4)), np.zeros((1, 4))))
    assert ExternalAdapter().classify(caught.value) == "contract"


def test_an_adapter_request_it_does_not_know_is_refused(served):
    binding = _bind(_descriptor(law_atom()), law=external_atoms.law())
    with pytest.raises(Exception, match="no request 'dance'"):
        served[0].request("dance", {})
    binding.close()


def _with_norm(value):
    """Return the manufactured law with one escaped norm on every sample."""
    law = external_atoms.law()

    def evaluate(fields, spacing):
        response = law(fields, spacing)
        norm = np.full(fields.shape, value)
        return dataclasses.replace(response, escaped_norm=norm)

    return evaluate


def test_the_escaped_norm_is_admitted_as_declared():
    atom = law_atom(escaped_norm=True)
    # Rounding outside [0, 1] is admitted as it is.
    for value in (0.25, -1e-9, 1 + 1e-9):
        binding = _bind(_descriptor(atom, atomic_window=HELD), law=_with_norm(value))
        _evaluate(binding, _fields(3))
        chunk = _plain(binding.metadata())["last_call"]["chunks"][0]
        assert chunk["escaped_norm_max"] == [value, value]
        binding.close()
    for law, message in (
        (_with_norm(1.1), r"outside \[0, 1\]"),
        (_with_norm(-0.1), r"outside \[0, 1\]"),
        (_with_norm(np.nan), "escaped_norm is not finite"),
        (external_atoms.law(), "declared an escaped norm and returned none"),
    ):
        binding = _bind(_descriptor(atom), law=law)
        with pytest.raises(BackendError, match=message):
            _evaluate(binding, _fields(3))
        binding.close()


def test_a_call_above_the_declared_intensity_is_flagged_once():
    atom = law_atom(max_peak_intensity=1e9)
    binding = _bind(_descriptor(atom, atomic_window=None), law=external_atoms.law())
    with pytest.warns(TDSEDomainWarning, match="outside its declared domain"):
        _evaluate(binding, _fields(3, 1e7))
    with warnings.catch_warnings():
        warnings.simplefilter("error", TDSEDomainWarning)
        _evaluate(binding, _fields(3, 2e7))
        record = _plain(binding.metadata())
        assert len(record["domain"]["flagged_calls"]) == 2
        assert record["last_call"]["domain"]["outside_declared_domain"] is True
        _evaluate(binding, _fields(3, 1.0))
    record = _plain(binding.metadata())["last_call"]["domain"]
    assert record["outside_declared_domain"] is False
    binding.close()


# --- V8: records and the archive ------------------------------------------------------


def _observing(observables, units):
    law = external_atoms.law()

    def evaluate(fields, spacing):
        values = {name: value(fields) for name, value in observables.items()}
        response = law(fields, spacing)
        return external_atoms.unchecked(response, observables=values, units=units)

    return evaluate


@pytest.mark.parametrize("outputs", ["required", "full"])
def test_the_archive_keeps_the_currents_and_the_observables(tmp_path, outputs):
    law = _observing(
        {"fraction": lambda fields: fields**2, "energy": np.abs}, {"energy": "J"}
    )
    archive = writer(tmp_path / "raw.h5", outputs=outputs)
    binding = _bind(_descriptor(law_atom()), law=law, archive=archive)
    result = _evaluate(binding, _fields(3))
    binding.close()
    archive.close()
    first, last = _span(binding)
    with _reading(tmp_path / "raw.h5") as reader:
        (evaluation,) = reader.evaluations()
        assert evaluation.outcome == "returned" and evaluation.complete
        raw = reader.raw(evaluation, 0)
        drive = reader.load(evaluation, "drive", chunk=0)
        assert raw["serializer"].startswith("solprop.tdse-archive.external.response")
        for name in ("total_current", "first_order_current"):
            assert_array_equal(raw[name], getattr(result, name)[:2, first : last + 1])
        assert raw["escaped_norm"] is None and raw["escaped_radius"] is None
        if outputs == "required":
            assert "observables" not in raw
        else:
            assert_array_equal(raw["observables"]["fraction"], drive**2)
            assert_array_equal(raw["observables"]["energy"], np.abs(drive))
            group = reader._evaluation_group(evaluation)["chunk_000/raw/observables"]
            assert group["energy"].attrs["unit"] == "J"
            assert group["fraction"].attrs["unit"] == "unspecified"
        stored = reader._evaluation_group(evaluation)["binding"][()]
        observed = json.loads(stored)["external"]
        assert observed["observed"]["execution"] == "in_process"


def _span(binding):
    window = binding._descriptor.atomic_window
    return window.first, window.last


def test_the_escaped_norm_and_its_radius_are_archived(tmp_path):
    atom = law_atom(escaped_norm=True, escape_radius=2e-9)
    archive = writer(tmp_path / "raw.h5")
    descriptor = _descriptor(atom, atomic_window=HELD)
    binding = _bind(descriptor, law=_with_norm(0.5), archive=archive)
    _evaluate(binding, _fields(3))
    binding.close()
    archive.close()
    with _reading(tmp_path / "raw.h5") as reader:
        (evaluation,) = reader.evaluations()
        raw = reader.raw(evaluation, 0)
        assert np.all(raw["escaped_norm"] == 0.5) and raw["escaped_radius"] == 2e-9


@pytest.mark.parametrize(
    ("observables", "units", "message"),
    [
        ({"Bad": np.abs}, {}, "'Bad' is not admitted"),
        ({"ok": lambda fields: fields[:, 1:]}, {}, "'ok' has shape"),
        ({f"n{i}": np.abs for i in range(9)}, {}, "more than 8"),
        ({"ok": np.abs}, {"other": "J"}, "names no observable"),
        ({"ok": np.abs}, {"ok": " "}, "nonempty string"),
    ],
)
def test_a_malformed_observable_fails_the_call_and_keeps_its_currents(
    tmp_path, observables, units, message
):
    archive = writer(tmp_path / "raw.h5", outputs="full")
    law = _observing(observables, units)
    binding = _bind(_descriptor(law_atom()), law=law, archive=archive)
    with pytest.raises(BackendError, match=rf"{message}.*\[contract\]"):
        _evaluate(binding, _fields(3))
    binding.close()
    archive.close()
    with _reading(tmp_path / "raw.h5") as reader:
        (evaluation,) = reader.evaluations()
        raw = reader.raw(evaluation, 0)
        assert evaluation.outcome == "raised" and "observables" not in raw
        assert evaluation.error["classification"] == "contract"
        assert np.any(raw["total_current"])


def test_observables_that_are_no_mapping_are_malformed():
    law = external_atoms.law()

    def evaluate(fields, spacing):
        return external_atoms.unchecked(law(fields, spacing), units=["J"])

    binding = _bind(_descriptor(law_atom()), law=evaluate)
    with pytest.raises(BackendError, match="must be mappings"):
        _evaluate(binding, _fields(3))
    binding.close()


class _Counted:
    """A callable object, a law as an instance."""

    def __call__(self, fields, spacing):
        return external_atoms.law()(fields, spacing)


def test_a_law_is_observed_by_name_and_text(tmp_path):
    import functools  # noqa: PLC0415

    from solprop.driver._external import observed_law  # noqa: PLC0415

    observed: Any = observed_law(_cubic_law)
    assert observed["callable"] == f"{__name__}._cubic_law"
    assert len(observed["source_sha256"]) == 64 and observed["code"] == "unverified"
    # A partial is its function, and an instance its class.
    assert observed_law(functools.partial(_cubic_law)) == observed
    assert observed_law(_Counted())["callable"] == f"{__name__}._Counted"
    # A callable without retrievable source is recorded without a digest.
    assert observed_law(np.add.reduce)["source_sha256"] is None
    space = {}
    exec("def made(fields, spacing): return None", space)
    assert observed_law(space["made"])["source_sha256"] is None
    # Nor has one compiled under the name of a file that is no Python, as a page's is.
    page = tmp_path / "page.md"
    page.write_text("def made(fields, spacing): $\\mathrm{d}p$ and\n" * 3)
    exec(compile("def made(fields, spacing): ...", str(page), "exec"), space)
    assert observed_law(space["made"])["source_sha256"] is None


class _Plan:
    """A plan that reports its storage and counts its closing."""

    def __init__(self, request, log):
        self.request, self.memory_bytes, self.log = request, 1000 * request.rows, log

    def evaluate(self, fields):
        return external_atoms.law()(fields, self.request.spacing)

    def close(self):
        self.log.append(f"plan-{self.request.rows}")


class _Provider:
    identity = external_atoms.IDENTITY
    closed_current = True
    escape_radius = None
    model_digest = None
    log: list = []  # noqa: RUF012 - one provider a test

    def plan(self, request):
        assert isinstance(request, PlanRequest)
        assert request.threads == available_threads() >= 1
        assert request.max_step == 1e-18
        return _Plan(request, self.log)

    def close(self):
        self.log.append("provider")


def test_a_provider_s_own_plans_are_counted_and_closed_before_it(served, monkeypatch):
    monkeypatch.setattr(external_atoms, "make_planned", _Provider, raising=False)
    monkeypatch.setitem(sys.modules, "external_atoms", external_atoms)
    monkeypatch.setattr(_Provider, "log", [])
    descriptor = _descriptor(factory_atom("make_planned"))
    binding = _bind(descriptor)
    ledger = binding.memory_ledger()
    assert ledger["plan.rows_1"] == 1000 and ledger["plan.rows_2"] == 2000
    assert _plain(binding.metadata())["plans"]["rows_2"]["memory_bytes"] == 2000
    binding.close()
    assert _Provider.log[-1] == "provider"
    assert sorted(_Provider.log[:-1]) == ["plan-1", "plan-2"]
    execution = TDSEExecution(max_batch_rows=2)
    limit = sum(tdse.estimate_binding_memory(descriptor, execution, 3).values())
    with pytest.raises(DriverError):
        _bind(descriptor, execution=TDSEExecution(max_batch_rows=2, memory_limit=limit))


# --- V7: a replaced worker ------------------------------------------------------------


def test_a_replaced_worker_must_prepare_the_same_atom(served, monkeypatch):
    digests = iter(["table-1", "table-2"])

    def make(**parameters):
        return external_atoms.make(model_digest=next(digests), **parameters)

    monkeypatch.setattr(external_atoms, "make_changing", make, raising=False)
    monkeypatch.setitem(sys.modules, "external_atoms", external_atoms)
    binding = _bind(_descriptor(factory_atom("make_changing")))
    _evaluate(binding, _fields(3))
    served[0].kill()
    with pytest.raises(BackendError, match="changed between the run's workers"):
        _evaluate(binding, _fields(3, 2e6))
    binding.close()


# --- V9: stopping a law ---------------------------------------------------------------


class _Stop:
    """A stop flag, which the test or its law sets."""

    def __init__(self):
        self.value = False

    def is_set(self):
        return self.value


def _stopping(stop, *, fail=False, action=None):
    """Return a law that sets `stop` during its first call, and its calls."""
    sound, calls = external_atoms.law(), []

    def evaluate(fields, spacing):
        calls.append(fields.shape[0])
        if action is not None:
            action()
        else:
            stop.value = True
        if fail:
            raise ValueError("failed with a stop pending")
        return sound(fields, spacing)

    return evaluate, calls


def _outcomes(path):
    """Return each archived evaluation's classification and its stored replies."""
    with _reading(path) as reader:
        return [
            (
                one.error["classification"],
                sum(chunk.serializer is not None for chunk in one.chunks),
            )
            for one in reader.evaluations()
        ]


def test_a_stop_pending_before_dispatch_starts_and_charges_nothing(tmp_path):
    stop: StopFlag = _Stop()
    law, calls = _stopping(stop)
    archive = writer(tmp_path / "raw.h5")
    binding = _bind(_descriptor(law_atom()), law=law, archive=archive, stop=stop)
    stop.value = True
    with pytest.raises(StopRequested):
        _evaluate(binding, _fields(3))
    assert calls == [] and binding.ledger.attempted == 0
    assert binding.ledger.reserved == 0 and binding.ledger.failed_calls == 0
    # The channel is rebuilt around the same callable for a later evaluation.
    stop.value = False
    with pytest.raises(StopRequested):
        _evaluate(binding, _fields(3))
    assert calls == [2]
    binding.close()
    archive.close()
    assert _outcomes(tmp_path / "raw.h5") == [("interrupted", 0), ("interrupted", 1)]


def test_a_stop_during_the_first_chunk_ends_after_it(tmp_path):
    stop = _Stop()
    law, calls = _stopping(stop)
    archive = writer(tmp_path / "raw.h5")
    binding = _bind(_descriptor(law_atom()), law=law, archive=archive, stop=stop)
    with pytest.raises(StopRequested):
        _evaluate(binding, _fields(3))
    # The first chunk's reply is archived and its charge stands; the second never ran.
    assert calls == [2]
    assert (binding.ledger.attempted, binding.ledger.failed_calls) == (1, 0)
    assert binding.ledger.reserved == 0
    binding.close()
    archive.close()
    assert _outcomes(tmp_path / "raw.h5") == [("interrupted", 1)]


def test_a_failure_with_a_stop_pending_is_the_failure():
    stop = _Stop()
    law, _ = _stopping(stop, fail=True)
    binding = _bind(_descriptor(law_atom()), law=law, stop=stop)
    with pytest.raises(BackendError, match=r"\[interface\]") as caught:
        _evaluate(binding, _fields(3))
    assert any("stop of the run was pending" in one for one in caught.value.__notes__)
    stop.value = False
    with pytest.raises(BackendError, match=r"\[interface\]") as caught:
        binding.diagnostic_rows((_fields(1),), 1e-17)
    assert any("stop of the run was pending" in one for one in caught.value.__notes__)
    assert binding.ledger.failed_calls == 2
    binding.close()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX process signal delivery")
def test_a_held_signal_is_raised_between_a_check_s_calls(tmp_path):
    """Native holds SIGTERM for the commit around ``advance``."""
    from solprop._interrupts import interruptible  # noqa: PLC0415

    if signal.getsignal(signal.SIGTERM) is not signal.SIG_DFL:
        pytest.skip("an application handler owns SIGTERM here")
    law, calls = _stopping(None, action=lambda: os.kill(os.getpid(), signal.SIGTERM))
    archive = writer(tmp_path / "raw.h5")
    binding = _bind(_descriptor(law_atom()), law=law, archive=archive)
    with handled(), pytest.raises(RunTerminated), committing(), interruptible():
        binding.diagnostic_rows((_fields(1), _fields(2)), 1e-17)
    assert calls == [1] and binding.ledger.diagnostic_calls == 1
    assert binding.ledger.reserved == 0
    binding.close()
    archive.close()
    assert _outcomes(tmp_path / "raw.h5") == [("interrupted", 1)]


def test_an_interruption_inside_a_law_is_charged_without_a_reply(tmp_path):
    def law(fields, spacing):
        del fields, spacing
        raise KeyboardInterrupt

    archive = writer(tmp_path / "raw.h5")
    binding = _bind(_descriptor(law_atom()), law=law, archive=archive)
    with pytest.raises(KeyboardInterrupt):
        _evaluate(binding, _fields(3))
    with pytest.raises(KeyboardInterrupt):
        binding.diagnostic_rows((_fields(1),), 1e-17)
    assert (binding.ledger.attempted, binding.ledger.failed_calls) == (2, 0)
    binding.close()
    archive.close()
    assert _outcomes(tmp_path / "raw.h5") == [("interrupted", 0), ("interrupted", 0)]


# --- V12: batching --------------------------------------------------------------------


@pytest.mark.parametrize("form", ["factory", "law"])
def test_a_row_s_result_does_not_depend_on_its_batch(served, form):
    """A strong row, a weak one, a duplicate and a zero row, in any order and chunk."""
    atom = factory_atom() if form == "factory" else law_atom()
    law = None if form == "factory" else external_atoms.law()
    row = _fields(1, 1.0)[0]
    fields = np.stack([1e10 * row, 1e4 * row, 1e10 * row, 0 * row])

    def currents(rows, batch):
        binding = _bind(
            _descriptor(atom),
            len(rows),
            TDSEExecution(max_batch_rows=batch),
            law=law,
        )
        result = _evaluate(binding, fields[list(rows)])
        labels = [
            one["row"]
            for one in _plain(result.outcomes_json and json.loads(result.outcomes_json))
        ]
        attempted = binding.ledger.attempted
        binding.close()
        assert labels == list(range(len(rows)))
        assert attempted == -(-len(rows) // batch)
        return result

    whole = currents((0, 1, 2, 3), 4)
    largest = np.linalg.norm(whole.total_current, axis=1).max()
    for order, batch in (
        ((0, 1, 2, 3), 3),
        ((3, 1, 0, 2), 4),
        ((3, 1, 0, 2), 1),
        ((1,), 1),
        ((3,), 1),
    ):
        other = currents(order, batch)
        for name in ("total_current", "first_order_current"):
            one, two = getattr(whole, name), getattr(other, name)
            for place, row_index in enumerate(order):
                norm = np.linalg.norm(one[row_index]) or largest
                assert np.linalg.norm(two[place] - one[row_index]) <= 1e-10 * norm
    assert_allclose(whole.total_current[0], whole.total_current[2], rtol=0, atol=0)


# --- the public helper ----------------------------------------------------------------


def test_the_first_order_helper_is_optmat_s_own_susceptibility():
    from hacc_cases import alpha_law  # noqa: PLC0415

    spacing = 2e-17
    times = (np.arange(4096) - 2048) * spacing
    field = 1e9 * np.exp(-((times / 4e-15) ** 2)) * np.cos(2.355e15 * times)
    for material in ("He", "Ar"):
        expected, _ = alpha_law(1.0, material=material)(field[None, :], spacing)
        found = optmat_first_order(field[None, :], spacing, material)
        # Inside optmat's range the two are one formula; the test's helper holds the
        # susceptibility differently at the ends of it, which this pulse barely has.
        assert _relative(found, expected) <= 1e-9
    assert not np.any(optmat_first_order(np.zeros((2, 64)), spacing, "He"))


def test_a_worker_s_adapter_serves_a_factory():
    from solprop.driver._external import make_adapter  # noqa: PLC0415

    adapter = make_adapter()
    assert isinstance(adapter, ExternalAdapter)
    with pytest.raises(BackendError, match="no request 'nothing'"):
        adapter.handle("nothing", {})


def test_a_value_that_is_no_array_is_named_so():
    from solprop.driver._external_atom import _array_fault  # noqa: PLC0415

    fault_of: Any = unchecked(_array_fault)
    fault = fault_of([1.0], (1, 1), np.dtype(np.float64))
    assert fault == "is not an array"


def test_the_latest_record_that_observed_an_atom_is_the_one_resumed_from():
    from solprop.driver._external_atom import recorded_observation  # noqa: PLC0415

    observed = {"module_sha256": "a"}
    records = [
        {},
        {"tdse": {"hacc": {}}},
        {"tdse": {"external": {"observed": None}}},
        {"tdse": {"external": {"observed": observed}}},
        {"tdse": {"external": {"observed": {"module_sha256": "b"}}}},
    ]
    assert recorded_observation(records) == observed
    assert recorded_observation(records[:3]) is None
