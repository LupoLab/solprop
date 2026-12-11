# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The grid and boundary settings from before SEP 21, for tests not about boundaries.

SEP 21 moved the temporal collar outside the requested window, made ``fft_size="auto"``
the default and gave GNLSE and spatial runs the default collar. A test whose subject is
something else, and whose fixture was sized for the former geometry, states that
geometry here rather than chasing the new one.
"""

from __future__ import annotations

import dataclasses
from typing import TypedDict

import numpy as np

from solprop.boundaries import Absorber, no_absorber
from solprop.grid import ENVELOPE_FFAC, TimeGrid
from solprop.translate.problem import PropagationProblem

LEGACY_GRID = {
    "fft_size": "pow2",
    "collar_fraction": 0.05,
    "collar_placement": "inside",
}
"""``from_limits`` keywords that rebuild a grid as solprop built it before SEP 21."""


class LegacyEnvelope(TypedDict):
    """The ``EnvelopeGrid.from_limits`` keyword of the coincident grids."""

    ffac: float


LEGACY_ENVELOPE: LegacyEnvelope = {"ffac": 2.0}
"""``EnvelopeGrid.from_limits`` keywords for the coincident coarse and fine grids of
solprop 0.4 and earlier, before the default oversampling (ffac 4, tested in
``test_envelope_alias.py`` and held to backend parity by the catalogue rows that expect
:data:`ON_THE_DEFAULT_ENVELOPE`): for a test whose stored records, chunks or derived
bounds were taken on a fine grid of twice the band, not the cubic's aliasing."""

ON_THE_DEFAULT_ENVELOPE = {"grid.ffac": ENVELOPE_FFAC, "grid.pad_scale": 2.0}
"""A catalogue row's ``expect`` that it runs on the default envelope grid without third
harmonic, the coarse grid cropped from a fine grid twice its size: the rows that keep
the backends' parity on the grid every such run gets, so that pinning them to
:data:`LEGACY_ENVELOPE` fails rather than dropping that coverage."""


def bare_absorber(grid: TimeGrid) -> Absorber:
    """Return what a spatial or GNLSE run without an absorber had before SEP 21.

    No temporal or spectral collar, and the real-space collar off; the hard band mask,
    which the translation applies in any case, is kept.

    Parameters
    ----------
    grid : TimeGrid
        The run's grid.

    Returns
    -------
    Absorber
        The bare boundaries.
    """
    return no_absorber(grid)


def with_collar_rate(problem: PropagationProblem, peak: float) -> PropagationProblem:
    """Return `problem` carrying an in-stage real-space collar of peak rate `peak`.

    The collar's rate is ``peak * (1 - W)`` on the geometry's nodes, as a requested
    collar's is (SEP 40), put on the translated problem directly. Tests of the stage
    machinery use it where their grid is too coarse to design a collar on.

    Parameters
    ----------
    problem : PropagationProblem
        A translated spatial problem.
    peak : float
        The collar's peak power rate, 1/m.

    Returns
    -------
    PropagationProblem
        The problem with the rate on its geometry.
    """
    geometry = problem.transform.geometry
    assert geometry is not None
    rate = peak * (1.0 - np.asarray(geometry.window))
    transform = dataclasses.replace(
        problem.transform,
        geometry=dataclasses.replace(geometry, absorber_rate=rate),
    )
    return dataclasses.replace(
        problem, route=dataclasses.replace(problem.route, transform=transform)
    )
