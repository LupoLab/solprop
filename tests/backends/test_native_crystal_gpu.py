# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The crystal route's parity rows on a device build of native (SEP 8 V-P2, note 2).

The catalogue's crystal rows (``backends/crystal_rows.py``), rung by rung against
``numpy_ref`` through ``parity_ladder.check``, as ``test_parity_catalogue.py`` runs them
on a CPU build, with the same bounds: :func:`backends.crystal_rows.field_bound` goes
through ``bounds.ladder_bound``, which on a device build takes the larger of the CPU
budget and the predeclared device envelope (``bounds.fft_bound`` per evaluation). A
device build refuses the crystal route by name until V-P2 has passed on a device
(SEP 8 section 6.9); this module lifts that refusal through the backend's private
switch, for its own tests only.

The rows are every crystal row of the catalogue: those without an absorber and the
absorber rows (the node collar and the temporal absorber in-stage, the temporal
absorber split after each step, on the plane wave, the line and the plane). The
line's and the plane's rows state their node chunk (seven, leaving a remainder); two
more rows run the 9 x 12 plane with the chunk left automatic, one with both terms and
one with the split, which a device build plans through
``solprop_native._device.device_node_chunk``, as native's metadata must say (the plane
wave has one node, so its rows' automatic chunk is that node). The fixture asserts
that the build is a device one and sees a device.

Every rung's residual, bound and ratio is printed as it is measured, and each is a
property of the test's report. ``poe test-gpu`` runs with ``-rs``, which hides a
passing test's output: a qualification run keeps the record with ``-rP`` (the
captured output of the passing tests) or ``--junitxml`` (the properties). A failing
rung's numbers are in its failure too.
"""

import dataclasses
from functools import partial

import pytest

import parity_ladder
from backends import crystal_rows
from backends.crystal_cases import CrystalVariant
from backends.test_native_crystal_stage import (
    LEDGER_CASES,
    _row,  # pyright: ignore[reportPrivateUsage]
    native_crystal_rows,
)
from bounds import device_backend
from parity_ladder import Built, Reading, Row

pytestmark = pytest.mark.gpu

solprop_native = pytest.importorskip("solprop_native")
native_backend = pytest.importorskip("solprop_native.backend")


def _automatic_built(case: CrystalVariant) -> Built:
    """Return the row's build with its node chunk left to the backend's plan."""
    return dataclasses.replace(crystal_rows.built(case), options=None)


AUTOMATIC_TWINS = (
    "crystal cartesian 9x12 chi2+kerr n_to/n_t 4",
    "crystal cartesian 9x12 temporal split",
)
"""The rows run again with the chunk left automatic: both terms, and the split."""


def automatic_row(twin_id: str) -> Row:
    """Return the catalogue's row `twin_id` with its node chunk left automatic.

    Its premises are its chunked twin's on the same problem (the explicit chunk put
    back for the check of them), and the chunk is left automatic; native must report
    that it planned the chunk by the device's rule (``node_chunk_rule``).
    """
    twin = next(row for row in crystal_rows.rows() if row.id == twin_id)
    case = crystal_rows.case_of(twin)
    premises = twin.expect[""]
    assert callable(premises)

    def holds(built: Built) -> bool:
        # The twin's own chunk, put back (the variant's assembly is cached).
        chunked = dataclasses.replace(built, options=crystal_rows.built(case).options)
        return built.options is None and bool(premises(chunked))

    holds.__name__ = "the case's premises hold, its chunk automatic"
    return dataclasses.replace(
        twin,
        id=f"{twin.id} automatic chunk",
        build=partial(_automatic_built, case),
        expect={"": holds},
        metadata={"node_chunk_rule": "device"},
    )


def device_rows() -> tuple[Row, ...]:
    """Return the catalogue's crystal rows and the automatic-chunk rows."""
    return (*crystal_rows.rows(), *(automatic_row(twin) for twin in AUTOMATIC_TWINS))


@pytest.fixture
def crystal_on_device(monkeypatch: pytest.MonkeyPatch) -> None:
    """Skip without a device build; on one, lift the backend's refusal of the route."""
    if device_backend("native") == "none":
        pytest.skip("the installed solprop-native build has no accelerator backend")
    # A device build that sees a device, so that what passes ran there.
    info = solprop_native.build_info()
    assert info.device_backend in {"cuda", "hip"}
    assert info.execution_space in {"Cuda", "HIP"}
    assert info.device_count >= 1
    monkeypatch.setattr(native_backend, "_CRYSTAL_ON_DEVICE", True)


def _printed(row_id: str, record_property):
    """Return a :class:`parity_ladder.Reading` maker that prints and records each."""

    def make(rung: str, measured: float, bound: float, guard=None) -> Reading:
        guarded = "unguarded" if guard is None else f"guard {guard:.3g} bounds"
        print(  # noqa: T201 - the device's record
            f"{row_id} | {rung}: residual {measured:.3e}, bound {bound:.3e}, "
            f"ratio {measured / bound:.3e}, {guarded}"
        )
        record_property(rung, {"residual": measured, "bound": bound, "guard": guard})
        return Reading(rung, measured, bound, guard)

    return make


@pytest.mark.parametrize("row", [pytest.param(row, id=row.id) for row in device_rows()])
def test_every_rung_agrees_with_the_reference_on_a_device(
    row: Row,
    crystal_on_device: None,
    monkeypatch: pytest.MonkeyPatch,
    record_property,
) -> None:
    del crystal_on_device
    info = solprop_native.build_info()
    built = row.build()
    backend = solprop_native.NativeBackend(
        built.problem, built.run_request, grid=built.grid, options=built.options
    )
    try:
        metadata = backend.metadata()
    finally:
        backend.close()
    print(  # noqa: T201 - the device's record
        f"{row.id} | build {info.device_backend} {info.device_arch}, node chunk "
        f"{metadata['node_chunk']} ({metadata['node_chunk_rule']} rule)"
    )
    # Each rung's reading printed as the check makes it, so that a rung that passes
    # beside one that fails is in the log too.
    monkeypatch.setattr(parity_ladder, "Reading", _printed(row.id, record_property))
    readings = parity_ladder.check(solprop_native.NativeBackend, row)
    assert {reading.rung for reading in readings} == set(row.rungs)


@pytest.mark.parametrize(
    "row_id", [pytest.param(v, id=k) for k, v in LEDGER_CASES.items()]
)
def test_the_ledger_holds_the_absorber_s_allocations_on_a_device(
    row_id: str, crystal_on_device: None
) -> None:
    """The crystal rows of the ledger on a device, as on a CPU build but one row.

    The workspace holds a split factor of its own (``n_t``) on a device build, which
    its own split step reads and the route's does not: ``absorber_rates`` grows by
    8 n_t bytes under the split. The row plans' work rows and the transverse work
    area are the plans' device growth (``fft_plan_device_growth``), not a crystal
    row.
    """
    del crystal_on_device
    built = _row(row_id).build()
    backend = solprop_native.NativeBackend(
        built.problem, built.run_request, grid=built.grid, options=built.options
    )
    try:
        ledger = backend.memory_ledger()
        chunk = backend.metadata()["node_chunk"]
    finally:
        backend.close()
    assert isinstance(chunk, int)
    if built.problem.transform.geometry is None:
        assert chunk == 1
    else:
        assert chunk == crystal_rows.NODE_CHUNK
    expected = native_crystal_rows(built, chunk, device=True)
    print(  # noqa: T201 - the device's record
        f"{row_id} | crystal ledger {expected}, plan device growth "
        f"{ledger['fft_plan_device_growth']} B"
    )
    assert {name: ledger[name] for name in expected} == expected
