# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Both backends refuse the crystal route by name, before validation (SEP 8 C9).

The reference executes the crystal route from a later release of this SEP's work; until
then each backend's ``_refuse_unsupported`` names it before ``validate_run`` and before
anything is allocated. The problem is a valid line problem whose route is replaced by a
hand-built line crystal route: the refusal must come first, whatever the rest holds.
"""

import dataclasses

import pytest

from crystal_route_cases import hand_route
from solprop.backends.numpy_ref.backend import NumpyRefBackend
from solprop.boundaries import SpatialAbsorber
from solprop.driver import Simulation, SimulationSettings
from solprop.exceptions import BackendError, TranslationError
from solprop.grid import EnvelopeGrid, LineGrid
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.spatial import SpatialMedium
from solprop.stepper import PIController
from solprop.translate.problem import validate_run

LENGTH = 1e-3


@pytest.fixture(scope="module")
def line_run():
    """A short free-space line run, its route replaced by a crystal one, and request."""
    settings = SimulationSettings(
        controller=PIController(rtol=1e-7, atol=0.0),
        save_planes=[LENGTH],
        dz_max=LENGTH / 8,
        dz_init=LENGTH * 1e-3,
        backend="numpy_ref",
        spatial_absorber=SpatialAbsorber(real_space=False),
    )
    simulation = Simulation.from_free(
        EnvelopeGrid.from_limits(LENGTH, 800e-9, (700e-9, 900e-9), 200e-15),
        LineGrid(300e-6, 16),
        SpatialMedium(1.0),
        [],
        SpatialPulse(GaussianPulse(wavelength=800e-9, fwhm=50e-15, energy=1e-9), 40e-6),
        settings=settings,
        noise=None,
    )
    problem = simulation.translate()
    crystal = dataclasses.replace(problem, route=hand_route("line"))
    return crystal, simulation.run_request()


def test_numpy_ref_refuses_a_crystal_route_by_name(line_run):
    problem, request = line_run
    # The problem is not a valid crystal problem (one polarisation, an envelope grid),
    # so a BackendError below shows the route was refused before validation.
    with pytest.raises(TranslationError):
        validate_run(problem, request)
    with pytest.raises(
        BackendError, match="does not execute the line crystal route yet"
    ):
        NumpyRefBackend(problem, request)


def test_native_refuses_a_crystal_route_by_name(line_run):
    native = pytest.importorskip("solprop_native")
    problem, request = line_run
    with pytest.raises(BackendError, match="CrystalRoute"):
        native.NativeBackend(problem, request)
