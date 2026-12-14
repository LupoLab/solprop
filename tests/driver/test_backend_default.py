# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Resolve backend defaults before scans or runs acquire native resources."""

import copy as copy_module
import dataclasses
import importlib.machinery
import importlib.util
import pickle
import warnings
from functools import partial
from typing import TypedDict

import numpy as np
import pytest

from builders import grid_at
from legacy_geometry import LEGACY_GRID
from solprop.backends.registry import select
from solprop.driver import (
    Simulation,
    SimulationSettings,
    prop_capillary,
    prop_free,
    prop_gnlse,
    prop_waveguide,
)
from solprop.driver import settings as driver_settings
from solprop.exceptions import (
    MaterialRangeWarning,
)
from solprop.grid import FieldGrid, FreeGrid, RadialGrid
from solprop.modes import MarcatiliMode
from solprop.output import MemoryOutput
from solprop.profiles import PiecewiseLinear
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.recipe.errors import RecipeError
from solprop.recipe.registry import BuildContext, build_object
from solprop.spatial import SpatialMedium
from solprop.stepper import PIController

pytestmark = pytest.mark.real_auto


class _BackendChoice(TypedDict, total=False):
    backend: str


@pytest.fixture
def installation(monkeypatch):
    """Report native installed without importing it; tests/backends has the refusal."""
    real_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name: (
            importlib.machinery.ModuleSpec(name, None)
            if name == "solprop_native"
            else real_find_spec(name)
        ),
    )
    return "native"


def settings(**keywords):
    return SimulationSettings(
        controller=PIController(rtol=1e-8, atol=1e-14),
        save_planes=[0.001],
        dz_init=0.001,
        dz_max=0.001,
        **keywords,
    )


def test_settings_keep_the_resolved_name_across_replacement_and_transfer(
    installation, monkeypatch
):
    original = settings()
    assert original.backend == installation
    # A worker receives the resolved choice even if its package availability differs.
    # An unavailable chosen backend is then a visible selection error, not a fallback.
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    assert dataclasses.replace(original, dz_init=0.0005).backend == installation
    assert pickle.loads(pickle.dumps(original)).backend == installation
    assert settings(backend="numpy_ref").backend == "numpy_ref"


@pytest.fixture
def auto_resolves(monkeypatch):
    """Resolve "auto" to the name given, without probing an installed package."""

    def resolve(resolved: str) -> None:
        monkeypatch.setattr(
            driver_settings,
            "resolve_name",
            lambda name="auto": resolved if name == "auto" else name,
        )

    return resolve


def test_the_backend_record_changes_nothing_another_route_reads(auto_resolves):
    # The record of a backend left at "auto" is read by the crystal route alone. On
    # settings of any other route it must not enter the comparison, the hash, the
    # printed forms or a recipe, and every copy must carry it.
    auto_resolves("native")
    auto, named = settings(), settings(backend="native")
    assert auto.backend == named.backend == "native"
    assert auto._backend_auto == "native" and named._backend_auto is None
    assert not auto.backend_named and named.backend_named
    field = {one.name: one for one in dataclasses.fields(SimulationSettings)}
    assert not field["_backend_auto"].compare and not field["_backend_auto"].repr
    # The settings compare and hash by identity (eq=False), so no field enters either.
    assert SimulationSettings.__eq__ is object.__eq__
    assert SimulationSettings.__hash__ is object.__hash__
    assert repr(auto) == repr(named)
    assert str(auto) == str(named)
    for kept in (
        dataclasses.replace(auto, dz_max=0.0005),
        pickle.loads(pickle.dumps(auto)),
        copy_module.deepcopy(auto),
    ):
        assert kept._backend_auto == "native" and not kept.backend_named
    for kept in (
        dataclasses.replace(named, dz_max=0.0005),
        pickle.loads(pickle.dumps(named)),
        copy_module.deepcopy(named),
    ):
        assert kept._backend_auto is None and kept.backend_named
    with pytest.raises(dataclasses.FrozenInstanceError):
        auto._backend_auto = None  # pyright: ignore[reportAttributeAccessIssue]

    # A subclass, plain or a dataclass, keeps the record and its reading.
    class Plain(SimulationSettings):
        pass

    @dataclasses.dataclass(frozen=True, eq=False)
    class Data(SimulationSettings):
        pass

    for kind in (Plain, Data):
        built = kind(controller=PIController(rtol=1e-8, atol=1e-14), save_planes=[1e-3])
        assert built._backend_auto == "native" and not built.backend_named
    with pytest.raises(RecipeError, match="unknown key '_backend_auto'"):
        build_object(
            {"type": "SimulationSettings", "_backend_auto": "native"},
            BuildContext(),
            "settings",
        )


def test_the_backend_record_is_outside_another_route_s_resume_key(auto_resolves):
    # A GNLSE run left at "auto" and the same run naming what "auto" resolved to
    # have one resume key; and the record may change after translation (naming the
    # backend clears it), being outside every setting a translated simulation
    # compares.
    auto_resolves("numpy_ref")

    def gnlse(**keywords):
        return Simulation.from_gnlse(
            0.11,
            0.01,
            [0.0, 0.0, -1.183e-26],
            wavelength=835e-9,
            wavelength_limits=(500e-9, 2e-6),
            trange=1e-12,
            width=100e-15,
            peak_power=9.8,
            shape="sech",
            n_save=3,
            noise=None,
            **keywords,
        )

    auto, named = gnlse(), gnlse(backend="numpy_ref")
    assert auto.settings._backend_auto == "numpy_ref"
    assert named.settings._backend_auto is None
    assert auto.metadata().configuration_hash() == (
        named.metadata().configuration_hash()
    )
    # Naming the other backend, an execution setting, clears it (naming numpy_ref,
    # the name "auto" resolved to here, would be the documented limit).
    auto.translate()
    auto.settings = dataclasses.replace(auto.settings, backend="native")
    assert auto.settings._backend_auto is None and auto.settings.backend_named


@pytest.mark.parametrize("kind", ["gnlse", "capillary", "waveguide", "radial", "free"])
@pytest.mark.parametrize("explicit", [False, True])
def test_public_interfaces_share_the_default_and_preserve_explicit_choices(
    installation, monkeypatch, narrow_grid, kind, explicit
):
    selected = []
    output = MemoryOutput()

    def run(simulation, *args, **kwargs):
        selected.append(simulation.settings.backend)
        return output

    monkeypatch.setattr(Simulation, "run", run)
    # Nothing runs: the grid is the millimetre the calls ask for (SEP 51).
    narrow_grid = grid_at(narrow_grid, 0.001)
    keywords: _BackendChoice = {"backend": "numpy_ref"} if explicit else {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", MaterialRangeWarning)
        if kind == "gnlse":
            result = prop_gnlse(
                0.11,
                0.001,
                [0.0, 0.0, -1.183e-26],
                wavelength=835e-9,
                grid=narrow_grid,
                width=100e-15,
                shape="sech",
                peak_power=1.0,
                **{"noise": None, **keywords},
            )
        elif kind in {"capillary", "waveguide"}:
            interface = (
                partial(prop_capillary, 125e-6, noise=None)
                if kind == "capillary"
                else partial(prop_waveguide, [MarcatiliMode(125e-6)], noise=None)
            )
            result = interface(
                0.001,
                "He",
                1.0,
                wavelength=835e-9,
                grid=narrow_grid,
                fwhm=30e-15,
                energy=1e-9,
                plasma=False,
                raman=False,
                n_r=8,
                n_save=2,
                **keywords,
            )
        else:
            interface = (
                partial(prop_free, narrow_grid, RadialGrid(6e-4, 8), noise=None)
                if kind == "radial"
                else partial(
                    prop_free, narrow_grid, FreeGrid(3e-4, 8, 3e-4, 8), noise=None
                )
            )
            pulse = SpatialPulse(
                GaussianPulse(wavelength=835e-9, fwhm=30e-15, energy=1e-9), 60e-6
            )
            result = interface(
                SpatialMedium(),
                [],
                pulse,
                settings=settings(**keywords),
            )
    assert result is output
    assert selected == ["numpy_ref" if explicit else installation]


def test_auto_runs_a_z_table_taper_on_the_native_cpu_build():
    """The default call on a z-table problem takes the native backend, which runs it.

    A 1 m multimode capillary taper on the **adiabatic** route (the declared opt-out,
    ``taper_coupling=False``): its operator's parameter expansion over four channels
    does not resolve at the degree ceiling, so it takes the z table. ``"auto"`` picks
    the native backend and never falls back (the policy kept), and its CPU build
    evaluates the table natively (SEP 29 section 6.6), so the default call is
    admitted; the runs are compared with the reference in
    ``tests/driver/test_native_z_table.py``. The same taper by default carries the
    taper coupling, whose carrier is the lowest channel's expansion.
    """
    pytest.importorskip("solprop_native")
    taper = PiecewiseLinear(
        np.array([0.0, 0.5, 0.7, 1.0]), np.array([100e-6, 100e-6, 60e-6, 60e-6])
    )
    with warnings.catch_warnings():
        # The He index is extrapolated below its data at 90 nm, which is the case's
        # own warning; only the representations are under test (nothing propagates).
        warnings.simplefilter("ignore", MaterialRangeWarning)
        # A 2 mm dz_max is above the coupled flow's advisory step, which says so.
        warnings.filterwarnings("ignore", message=".*explicit residual is the limit")
        arguments = {
            "wavelength": 800e-9,
            "fwhm": 10e-15,
            "energy": 1e-9,
            # The former grid, on which the expansion does not resolve.
            "grid": FieldGrid.from_limits(
                1.0, 800e-9, (90e-9, 3e-6), 250e-15, **LEGACY_GRID
            ),
            "modes": 4,
            "dz_max": 2e-3,
            "n_save": 2,
        }
        coupled = Simulation.from_capillary(
            taper, 1.0, "He", 1.5, **{"noise": None, **arguments}
        )
        assert coupled.translate().device_ready
        assert coupled.translate().linear.coupled_flow is not None
        simulation = Simulation.from_capillary(
            taper, 1.0, "He", 1.5, taper_coupling=False, **{"noise": None, **arguments}
        )
        problem = simulation.translate()
        run_request = simulation.run_request()
    assert problem.linear.phi_representation == "table"
    backend = select(
        "auto",
        problem,
        run_request,
        grid=simulation.grid,
        modes=simulation.modes,
        profiles=simulation.profiles,
    )
    try:
        assert backend.name == "native"
    finally:
        backend.close()
