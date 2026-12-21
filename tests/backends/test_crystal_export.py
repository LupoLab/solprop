# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The exported field of a crystal run, per kind (SEP 8 sections 4.4 and 5.6).

The state holds equal-flux branch amplitudes in V/m, already the stored quantity on
every kind, so the export's power conversion is no conversion; the optics convention
is ``(-1)^k`` times the conjugate, as on every route.
"""

import numpy as np
import pytest

from backends.crystal_cases import GRID, KINDS, make_crystal_problem
from sessions.executors import CONSUMER, IDENTITY, STORED
from sessions.runs import final_field
from solprop.backends.export import ExportRecipe
from solprop.backends.numpy_ref.backend import NumpyRefBackend


@pytest.mark.parametrize("kind", KINDS)
def test_crystal_export_is_the_state_per_kind(kind):
    # The plane wave has no geometry, which the export's power door must not read as
    # modal: power=True returns the state exactly on every kind, and optics=True
    # (-1)^k conj of it, exactly. The launch plane's export (the first observation)
    # takes the same path as every later plane's.
    problem, request = make_crystal_problem(kind)
    backend = NumpyRefBackend(problem, request, grid=GRID)
    try:
        state = final_field(backend, problem, request, export=IDENTITY, observations=1)
        sign = (-1.0) ** np.arange(state.shape[-1])
        optics = sign * np.conj(state)
        assert np.any(state != 0.0)
        # The launch plane exports the problem's launch itself, which is zero off M.
        assert np.array_equal(state, problem.initial.field0)
        powered = final_field(
            backend, problem, request, export=CONSUMER, observations=1
        )
        assert np.array_equal(powered, state)
        assert np.array_equal(
            final_field(
                backend,
                problem,
                request,
                export=ExportRecipe(power=False, optics=True),
                observations=1,
            ),
            optics,
        )
        assert np.array_equal(
            final_field(backend, problem, request, export=STORED, observations=1),
            optics,
        )
    finally:
        backend.close()
