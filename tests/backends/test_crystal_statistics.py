# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The crystal route's statistics at the backend doors (SEP 8 section 6.5).

Which statistics the crystal route admits, at the doors that hold a problem: the run
loop's gate, the reference backend's own admission, and the per-executor
``statistics_unavailable``. Each must take the crystal branch first, the plane wave
included, which has no geometry to say it is not modal.
"""

import importlib
import inspect
import math
import re
from pathlib import Path

import pytest

from backends.crystal_cases import KINDS, make_crystal_problem
from solprop.backends.numpy_ref import NumpyRefBackend
from solprop.backends.numpy_ref import statistics as reference_statistics
from solprop.backends.session import statistics_unavailable
from solprop.driver import Simulation
from solprop.exceptions import BackendError
from solprop.stats import StatsSpec
from solprop.stats.catalogue import CATALOGUE, CRYSTAL_STATISTICS

_CRYSTAL_ONLY = tuple(
    sorted(
        name for name, entry in CATALOGUE.items() if "crystal_route" in entry.requires
    )
)


def test_statistics_unavailable_takes_the_crystal_branch_on_the_plane_wave():
    # The plane wave has no geometry: without the crystal branch it reads as modal
    # and admits omega0.
    problem, _ = make_crystal_problem("plane_wave")
    refusal = statistics_unavailable(problem, ["energy", "omega0"])
    assert refusal is not None
    assert refusal.startswith("omega0 is unavailable on the crystal route")
    refusal = statistics_unavailable(problem, ["beam_radius"])
    assert refusal is not None
    assert "plane wave" in refusal


@pytest.mark.parametrize("kind", KINDS)
def test_statistics_unavailable_admits_the_crystal_statistics(kind):
    problem, _ = make_crystal_problem(kind)
    admitted = sorted(CRYSTAL_STATISTICS)
    if kind == "plane_wave":
        admitted = [name for name in admitted if name not in ("fwhm_r", "beam_radius")]
    assert statistics_unavailable(problem, admitted) is None


def test_the_run_gate_admits_crystal_statistics():
    # spectral_flux and analytic_flux are general names, which a "spatial" or "modal"
    # declaration would refuse before any crystal branch; peak_power is a modal name
    # the spatial branch of statistics_unavailable refuses.
    problem, _ = make_crystal_problem("line")
    spec = StatsSpec(names=("energy", "spectral_flux", "analytic_flux", "peak_power"))
    reference_statistics._refuse_inadmissible(problem, spec)
    assert statistics_unavailable(problem, ["peak_power"]) is None
    with pytest.raises(BackendError, match=r"^omega0 is unavailable on the crystal"):
        reference_statistics._refuse_inadmissible(problem, StatsSpec(names=("omega0",)))
    # The driver's gate is the same expression, which needs a run record to reach.
    driver_run = importlib.import_module("solprop.driver.run")
    for module in (driver_run, reference_statistics):
        source = Path(inspect.getfile(module)).read_text(encoding="utf-8")
        calls = re.findall(r"declared_capability\((.*?)\n\s*\)", source, re.DOTALL)
        assert calls
        for call in calls:
            assert "crystal=crystal_tables_of(problem.route) is not None" in call


@pytest.fixture(scope="module")
def modal_problem():
    simulation = Simulation.from_gnlse(
        0.11,
        0.01,
        [0.0, 0.0, -1.183e-26],
        wavelength=835e-9,
        wavelength_limits=(500e-9, 2e-6),
        trange=1e-12,
        width=100e-15,
        peak_power=9.8,
        shape="sech",
    )
    return simulation.translate()


@pytest.mark.parametrize("name", _CRYSTAL_ONLY)
def test_statistics_unavailable_refuses_a_crystal_statistic_off_the_crystal_route(
    modal_problem, name
):
    assert statistics_unavailable(modal_problem, ["energy", name]) == (
        f"the {name!r} statistic requires the crystal route"
    )


@pytest.mark.parametrize("kind", KINDS)
def test_the_reference_backend_refuses_crystal_statistics_by_name(kind):
    # Translation admits them; the reference backend does not build them yet, and
    # says which, rather than failing in a branch written for another route.
    problem, request = make_crystal_problem(kind)
    statistics = NumpyRefBackend(problem, request).workspace.statistics
    names = ("energy", "branch_energy")
    with pytest.raises(BackendError, match=r"\['energy', 'branch_energy'\]"):
        statistics.collect(
            StatsSpec(names=names), problem.initial.field0, 0.0, alarm=math.nan
        )
