# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""What a crystal run's saved plane is charged against what it stores (SEP 8 §6.5)."""

import numpy as np
import pytest

from backends.crystal_cases import (
    GRID,
    KINDS,
    crystal_case,
    make_crystal_problem,
)
from solprop.backends.numpy_ref.backend import NumpyRefBackend
from solprop.backends.session import Start
from solprop.driver.crystal_record import crystal_record
from solprop.driver.estimate import plane_bytes
from solprop.driver.metadata import metadata_for
from solprop.driver.run import run_problem
from solprop.output import MemoryOutput
from solprop.stats import StatsSpec
from solprop.stats.catalogue import (
    CATALOGUE,
    CRYSTAL_PLANE_WAVE_REFUSED,
    CRYSTAL_SHAPES,
    CRYSTAL_STATISTICS,
)
from solprop.translate.problem import validate_run
from solprop.translate.routes import CrystalKind, crystal_tables_of
from solprop.translate.run_request import describe_run

_WINDOWS = np.array([[1.5e15, 2.0e15], [1.8e15, 2.2e15], [0.0, np.inf]])
"""Three energy windows in rad/s, inside the grid's 500 nm to 2 um band."""

_REGIONS = np.array(
    [[-np.inf, np.inf, -np.inf, np.inf], [0.0, np.inf, -np.inf, np.inf]]
)
"""Two transverse boxes in rad/m: the whole plane and the half-plane ``q_x >= 0``."""


def _stored_plane(kind: CrystalKind, names: tuple[str, ...]) -> tuple[int, int, int]:
    """Run `kind`'s shared problem asking `names`; return the bytes one saved plane
    holds of the field and of the statistics, and the plane count."""
    problem, request = make_crystal_problem(kind)
    tables = crystal_tables_of(problem.route)
    assert tables is not None
    spec = StatsSpec(names=names, energy_windows=_WINDOWS, spectral_regions=_REGIONS)
    asked = describe_run(request.stepper, stats=spec)
    validate_run(problem, asked)
    case = crystal_case(kind)
    record = crystal_record(
        problem,
        tables,
        medium=case.medium,
        orientation=case.orientation,
        space=case.space,
        feedback_omega=None,
        mask_warning=None,
    )
    handler = MemoryOutput()
    run_problem(
        problem,
        NumpyRefBackend(problem, asked, grid=GRID),
        handler,
        start=Start.entrance(problem),
        metadata=metadata_for(problem, asked, GRID, crystal=record),
        mask_warning=None,
    )
    field = np.asarray(handler["field"])
    statistics = 0
    for name in names:
        values = np.asarray(handler[f"stats/{name}"])
        assert values.dtype == np.float64, name
        assert values.shape[0] == field.shape[0], name
        statistics += values[0].nbytes
    return field[0].nbytes, statistics, field.shape[0]


@pytest.mark.parametrize("kind", KINDS)
def test_plane_bytes_charges_what_a_crystal_plane_stores(kind):
    # SEP 8 section 6.5: every admitted statistic of the kind, run and stored, is
    # charged exactly its stored bytes; the energy, the windowed energy and the peak
    # powers at the crystal route's own shapes (2 per branch), not the modal ones,
    # which undercount the plane wave and overcount the transverse kinds.
    refused = CRYSTAL_PLANE_WAVE_REFUSED if kind == "plane_wave" else frozenset()
    names = tuple(sorted(CRYSTAL_STATISTICS - refused))
    field, statistics, planes = _stored_plane(kind, names)
    assert planes >= 2
    problem, _ = make_crystal_problem(kind)
    spec = StatsSpec(names=names, energy_windows=_WINDOWS, spectral_regions=_REGIONS)
    bare = plane_bytes(problem, StatsSpec())
    # The field, the position and the two per-plane counts (float64 each).
    assert bare == field + 8 * 3
    assert plane_bytes(problem, spec) - bare == statistics


def test_crystal_shapes_name_the_catalogue_s_alternative():
    # The catalogue's shape string states each crystal shape that differs from its
    # first one, so the manual's table and the charge say the same thing.
    for name, shape in CRYSTAL_SHAPES.items():
        assert name in CRYSTAL_STATISTICS
        first, _, alternatives = CATALOGUE[name].shape.partition(";")
        assert first.strip() != shape
        assert f"{shape} " in alternatives
        assert "crystal route" in alternatives
