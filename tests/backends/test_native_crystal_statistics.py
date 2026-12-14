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
"""

import numpy as np
import pytest

from backends import crystal_rows, crystal_statistics_rows
from bounds import gamma
from parity_ladder import Row
from sessions.runs import load_native
from solprop.backends.crystal_statistics import crystal_energy
from solprop.constants import EPS0, C
from solprop.fourier import energy_weights
from solprop.translate.routes import crystal_tables_of

solprop_native = pytest.importorskip("solprop_native")
from solprop_native import (  # noqa: E402  # pyright: ignore[reportMissingImports]
    NativeBackend,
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
