# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later
"""The crystal route's whole-plane statistics on native against ``numpy_ref`` (SEP 8).

**The energy** (section 6.5). Native's energy, ``K sum w_c w_b |a|^2`` over every
sample of the state it holds, is its own reduction on the state where it lives. Loaded
with a row's launch, it is the reference's ``crystal_energy`` of the reference's launch
(masked to the sample mask, as the session loads it), on six rows of the three kinds at
both oversamplings: within the energy's movement under the load's field bound, widened
by the rounding of a sum over every sample (``gamma(n_columns n_omega)``).

**The refusals** (section 11). Each whole-plane statistic the route does not evaluate
on native is refused by name where the request is lowered and, with those refusals
bypassed, by the workspace at the run's start; a statistic outside the route's set is
refused natively by the plan's own check. A mask-share warning level is refused by
name (it needs ``mask_shares``); no level is bound, and a session's close forgets the
binding. A crystal line forms no far-field tables: its regions are the route's own.
"""

import re
from typing import Any

import numpy as np
import pytest

from backends import crystal_rows, crystal_statistics_rows
from backends.crystal_cases import make_crystal_problem
from backends.spatial_cases import make_problem
from bounds import gamma
from parity_ladder import Row
from sessions.runs import load_native, run
from solprop.backends.crystal_statistics import crystal_energy
from solprop.backends.spatial import FarFieldTables
from solprop.constants import EPS0, C
from solprop.exceptions import BackendError, ProcessingError
from solprop.fourier import energy_weights
from solprop.grid import FieldGrid, FreeGrid
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.spatial import SpatialMedium
from solprop.stats import StatsSpec
from solprop.translate.routes import crystal_tables_of

solprop_native = pytest.importorskip("solprop_native")
from solprop_native import (  # noqa: E402  # pyright: ignore[reportMissingImports]
    NativeBackend,
    backend,
)
from solprop_native import (  # noqa: E402  # pyright: ignore[reportMissingImports]
    _lowering as lowering,
)
from solprop_native import (  # noqa: E402  # pyright: ignore[reportMissingImports]
    _statistics as native_statistics,
)
from solprop_native import (  # noqa: E402  # pyright: ignore[reportMissingImports]
    session as native_session,
)
from solprop_native._core import (  # noqa: E402  # pyright: ignore[reportMissingImports, reportMissingModuleSource]
    _testing,
)

K = 0.5 * EPS0 * C
"""The energy's intensity factor, ``epsilon_0 c / 2``, W/(V/m)^2."""

_ENERGY_ROWS = (
    "crystal plane wave chi2 n_to/n_t 2",
    "crystal line chi2 n_to/n_t 2",
    "crystal cartesian 9x12 chi2 n_to/n_t 2",
    "crystal plane wave chi2+kerr n_to/n_t 4",
    "crystal line chi2+kerr n_to/n_t 4",
    "crystal line chi2 n_to/n_t 2 Re D",
)


def _energy_rows() -> list[object]:
    rows = {row.id: row for row in crystal_rows.base_rows()}
    return [
        pytest.param(
            rows[name],
            id=name,
            marks=[pytest.mark.medium] if rows[name].medium else [],
        )
        for name in _ENERGY_ROWS
    ]


@pytest.mark.parametrize("row", _energy_rows())
def test_native_s_energy_seam_is_the_reference_s(row: Row):
    built = row.build()
    launch = crystal_statistics_rows.reference_states(built).launch
    tables = crystal_tables_of(built.problem.route)
    assert tables is not None
    weights = energy_weights(built.grid.n_omega, built.grid.dt, kind="field")
    expected = crystal_energy(launch, tables, weights)
    native = NativeBackend(
        built.problem, built.run_request, grid=built.grid, options=built.options
    )
    try:
        workspace = load_native(native, launch)
        found = _testing.crystal_energy(workspace, K, np.ascontiguousarray(weights))
    finally:
        native.close()
    # Premise: the launch has energy.
    assert expected > 0.0
    bound = crystal_rows.state_energy_bound(
        launch,
        crystal_rows.field_bound(0, built) + gamma(launch.size),
        built,
    )
    assert abs(found - expected) <= bound, (found, expected, bound)


# -- the refusals ---------------------------------------------------------------------

NATIVE = "is not run on the crystal route by solprop-native"
"""The native workspace's refusal, after the feature's name."""


def _bypassed(monkeypatch) -> None:
    """Bypass the session's and the lowering's refusals and the adapter's own check of
    the names, so that a plan the route does not evaluate reaches native."""
    monkeypatch.setattr(native_session, "crystal_refusal", lambda *_: None)
    monkeypatch.setattr(lowering, "crystal_refusal", lambda *_: None)
    monkeypatch.setattr(native_statistics, "uncovered", lambda *_: ())


def _refused_natively(message: str) -> Any:
    return pytest.raises((ValueError, BackendError), match=message)


def _asking(name: str) -> StatsSpec:
    """`name` alone, with the windows and regions it reads."""
    return StatsSpec(
        names=(name,),
        energy_windows=np.asarray(crystal_statistics_rows.WINDOWS),
        spectral_regions=np.asarray(crystal_statistics_rows.REGIONS),
    )


@pytest.mark.parametrize("name", crystal_statistics_rows.WHOLE_PLANE)
def test_the_whole_plane_statistics_are_refused_by_name_until_built(
    name: str, monkeypatch
):
    problem, request = make_crystal_problem("plane_wave")
    asked = request.for_run(stats=_asking(name))
    reason = lowering.crystal_refusal(problem, asked)
    assert reason is not None
    assert reason.startswith(
        f"solprop-native's crystal route does not run statistics ('{name}',)"
    )
    assert native_session.refusal(problem, asked) == reason
    _bypassed(monkeypatch)
    native = NativeBackend(problem, request)
    try:
        with _refused_natively(re.escape(f"the statistic `{name}` {NATIVE}")):
            run(native, problem, asked)
    finally:
        native.close()


def test_a_statistic_the_crystal_route_never_evaluates_is_refused_natively_by_name(
    monkeypatch,
):
    """``peak_power`` stays refused on the route: by the lowering, naming the
    statistics the route evaluates; with that bypassed, by the native plan's own check
    as it is built, before the run's start sees it. The start's own refusal of such a
    plan is held by ``CrystalStatistics.AStartRefusesAPlanOutsideTheRoutesSet``."""
    problem, request = make_crystal_problem("plane_wave")
    asked = request.for_run(stats=StatsSpec(names=("peak_power",)))
    reason = lowering.crystal_refusal(problem, asked)
    assert reason is not None
    evaluated = native_statistics.ADMITTED_CRYSTAL_STATISTICS
    assert reason == (
        "solprop-native's crystal route does not run statistics ('peak_power',) (it "
        f"evaluates {repr(evaluated) if evaluated else 'none'})"
    )
    _bypassed(monkeypatch)
    native = NativeBackend(problem, request)
    try:
        with _refused_natively(
            re.escape("statistic `peak_power` is not evaluated on the crystal route")
        ):
            run(native, problem, asked)
    finally:
        native.close()


def test_a_mask_warning_level_is_refused_by_name_on_native():
    problem, request = make_crystal_problem("plane_wave")
    native = NativeBackend(problem, request)
    try:
        with pytest.raises(BackendError) as refused:
            native.bind_crystal_statistics(mask_warning=0.1)
        text = str(refused.value)
        assert "mask_warning = 0.1" in text
        assert "mask_shares" in text
        assert not native._crystal_statistics_bound  # pyright: ignore[reportPrivateUsage]
    finally:
        native.close()


def test_binding_no_warning_is_accepted_and_the_session_s_close_forgets_it():
    problem, request = make_crystal_problem("plane_wave")
    native = NativeBackend(problem, request)
    try:
        assert not native._crystal_statistics_bound  # pyright: ignore[reportPrivateUsage]
        native.bind_crystal_statistics(mask_warning=None)
        assert native._crystal_statistics_bound  # pyright: ignore[reportPrivateUsage]
        # A run's session, closed at its end, forgets it, as the reference's does.
        run(native, problem, request)
        assert not native._crystal_statistics_bound  # pyright: ignore[reportPrivateUsage]
    finally:
        native.close()


def test_binding_is_refused_on_another_route_and_on_a_closed_backend():
    problem, request = make_crystal_problem("plane_wave")
    native = NativeBackend(problem, request)
    native.close()
    with pytest.raises(BackendError, match="closed"):
        native.bind_crystal_statistics(mask_warning=None)
    grid = FieldGrid.from_limits(1e-4, 800e-9, (600e-9, 1.2e-6), 150e-15)
    space = FreeGrid(4e-4, 8, 5e-4, 8, collar_fraction=0)
    pulse = SpatialPulse(
        GaussianPulse(wavelength=800e-9, fwhm=30e-15, energy=3e-9), 100e-6
    )
    initial = pulse.build(grid, space, medium=SpatialMedium()) * grid.active_mask
    other, other_request = make_problem(grid, space, initial, [])
    assert crystal_tables_of(other.route) is None
    plain = NativeBackend(other, other_request)
    try:
        with pytest.raises(BackendError, match="has none"):
            plain.bind_crystal_statistics(mask_warning=None)
    finally:
        plain.close()


def test_a_crystal_line_forms_no_far_field_tables(monkeypatch):
    """A crystal route has no far field: its regions are read from its own tables
    (SEP 8 section 6.5), and the reference forms no far-field tables on it.

    A region whose ``q_y`` interval excludes zero holds no column of a line, which the
    far-field tables refuse (``ProcessingError``); on the crystal route it is the
    route's own region and selects nothing. Native forms no tables either: the backend
    refuses the statistic by name, and with the refusals bypassed the run reaches the
    workspace's own refusal of it, the plan lowered with no apertures.
    """
    problem, request = make_crystal_problem("line")
    spec = StatsSpec(
        names=("region_spectrum",),
        spectral_regions=np.array([[-np.inf, np.inf, 1.0, 2.0]]),
    )
    asked = request.for_run(stats=spec)
    # Premise: the far-field tables refuse this region on this line.
    with pytest.raises(ProcessingError, match="excludes zero"):
        FarFieldTables(problem, spec)
    formed: list[object] = []

    def spy(*args: Any) -> FarFieldTables:
        formed.append(args)
        return FarFieldTables(*args)

    monkeypatch.setattr(backend, "FarFieldTables", spy)
    monkeypatch.setattr(native_session, "FarFieldTables", spy)
    lowered: list[tuple[object, Any]] = []
    original = native_statistics.lower

    def lower(*args: Any, **kwargs: Any) -> Any:
        lowering_ = original(*args, **kwargs)
        lowered.append((kwargs.get("apertures"), lowering_.values))
        return lowering_

    monkeypatch.setattr(native_session, "lower", lower)
    with pytest.raises(
        BackendError, match=re.escape("statistics ('region_spectrum',)")
    ):
        NativeBackend(problem, asked)
    _bypassed(monkeypatch)
    native = NativeBackend(problem, asked)
    try:
        assert native._far_field is None  # pyright: ignore[reportPrivateUsage]
        with _refused_natively(re.escape(f"the statistic `region_spectrum` {NATIVE}")):
            run(native, problem, asked)
    finally:
        native.close()
    assert formed == []
    [(apertures, values)] = lowered
    assert apertures is None
    assert np.asarray(values["apertures"]).size == 0
    np.testing.assert_array_equal(values["regions"], spec.spectral_regions)


@pytest.mark.parametrize("kind", ["plane_wave", "line", "cartesian"])
def test_the_session_s_own_check_admits_every_statistic_of_the_route(kind: str):
    """Past the crystal route's refusals, the session's check of the names declares
    the crystal route's statistics, as the reference's admission does: a plane wave
    reads as no modal run and a line as no spatial one."""
    problem, _ = make_crystal_problem(kind)  # pyright: ignore[reportArgumentType]
    spec = StatsSpec(
        names=crystal_statistics_rows.SET_3C,
        energy_windows=np.asarray(crystal_statistics_rows.WINDOWS),
        spectral_regions=np.asarray(crystal_statistics_rows.REGIONS),
    )
    assert native_session._statistics_refusal(problem, spec) is None  # pyright: ignore[reportPrivateUsage]
