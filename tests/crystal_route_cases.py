# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Hand-built crystal tables and routes of each kind, for the seam's own tests.

The tables here are not physics: small arrays of the shapes and units the contract
states, admitted everywhere in the active band of a 16-bin axis, so that each check of
:class:`solprop.translate.crystal_tables.CrystalTables` and
:class:`solprop.translate.routes.CrystalRoute` can be met one at a time.
"""

import dataclasses

import numpy as np

from solprop._ownership import hold
from solprop.constants import C
from solprop.crystal import GAUGE_RULE, CrystalFrame, CrystalThresholds
from solprop.grid import FieldGrid, FreeGrid, LineGrid, PlaneWaveGrid
from solprop.translate.crystal import product_box
from solprop.translate.crystal_tables import CrystalTables, plane_wave_transform
from solprop.translate.free import free_transform
from solprop.translate.modal import Transform
from solprop.translate.routes import CrystalKind, CrystalRoute

LENGTH = 1e-3
"""The run length the transforms are tabulated over, m."""

N_OMEGA = 16
"""The frequency bins of the hand-built tables."""

ACTIVE = np.arange(N_OMEGA) >= 3
ACTIVE &= np.arange(N_OMEGA) <= 12
"""The active band of the 16-bin axis: bins 3 to 12."""

ANCHOR_BIN = 8
"""An active bin, the anchor."""

BETA1 = 1.65 / C
"""The frame's group delay per length, s/m: a group index of 1.65."""

THRESHOLDS = CrystalThresholds(  # test values: SEP 8 Appendix E sets none yet
    cutoff_fraction=0.01,
    separation_margin=1e-3,
    angular_margin=1e-3,
    birefringence_tolerance=1e-6,
    n_band_samples=8,
    anchor_tolerance=1e-3,
    sign_bound=0.5,
    product_margin=0.5,
)

TIME_GRID = FieldGrid.from_limits(LENGTH, 800e-9, (400e-9, 2e-6), 200e-15)
"""A field grid whose oversampling pad scale the plane-wave transform folds in."""


def crystal_space(kind: CrystalKind) -> PlaneWaveGrid | FreeGrid:
    """The transverse grid of each kind: the plane wave, a 16-sample line, 16 x 8."""
    if kind == "plane_wave":
        return PlaneWaveGrid()
    return LineGrid(300e-6, 16) if kind == "line" else FreeGrid(300e-6, 16, 300e-6, 8)


def crystal_transform(kind: CrystalKind) -> Transform:
    """The transform of each kind: one node, a 16-sample line, a 16 x 8 plane."""
    space = crystal_space(kind)
    if isinstance(space, PlaneWaveGrid):
        return plane_wave_transform(TIME_GRID, z_max=LENGTH, margin=0.05)
    return free_transform(space, n_pol=2, z_max=LENGTH)


def box_of_columns(q: np.ndarray, margin: float) -> np.ndarray:
    """The product box of columns solved at `q`, ``(n, 2)``, as the tables check it.

    Per axis ``|q| <= margin max|q|`` and ``3 |j| < N``, ``N`` the axis's count of
    distinct values and ``|j| = |q| (N // 2) / max|q|`` its integer DFT index (SEP 8
    6.7): the rule of :func:`solprop.translate.crystal.product_box`, from the columns
    alone. It repeats the tables' validation rule
    (``CrystalTables._check_product_box``) and so is no independent check of it:
    that rests on the brute-force fold test
    ``test_product_box_holds_no_folded_quadratic_product`` in
    ``tests/translate/test_crystal_translation.py``.
    """
    magnitude = np.abs(q)
    box = np.ones(q.shape[0], dtype=bool)
    for axis in (0, 1):
        largest = float(np.max(magnitude[:, axis]))
        box &= magnitude[:, axis] <= margin * largest
        if largest > 0.0:
            count = np.unique(q[:, axis]).size
            index = np.rint(magnitude[:, axis] * ((count // 2) / largest))
            box &= 3 * index < count
    return box


def column_q(transform: Transform) -> np.ndarray:
    """Where each column is solved, ``0.0 - k^(s)``, x fastest (SEP 8 6.4), (n, 2)."""
    geometry = transform.geometry
    if geometry is None:
        return np.zeros((1, 2))
    k_x, k_y = geometry.spectral_axes
    n_x, n_y = geometry.shape
    return np.column_stack((0.0 - np.tile(k_x, n_y), 0.0 - np.repeat(k_y, n_x)))


def hand_tables(kind: CrystalKind, **changes: object) -> CrystalTables:
    """Valid tables of one kind, with any field replaced by `changes`."""
    transform = crystal_transform(kind)
    q = column_q(transform)
    n_modes = q.shape[0]
    admitted = np.broadcast_to(ACTIVE, (n_modes, N_OMEGA)).copy()
    rng = np.random.default_rng(8)
    field_map = rng.standard_normal((n_modes, 3, 2, N_OMEGA))
    field_map *= admitted[:, np.newaxis, np.newaxis, :]
    thresholds = changes.get("thresholds", THRESHOLDS)
    assert isinstance(thresholds, CrystalThresholds)
    box = product_box(crystal_space(kind), thresholds.product_margin)
    weight = (
        np.ones(1)
        if transform.geometry is None
        else transform.geometry.spectral_weights
    )
    d_lab = np.zeros((3, 6))
    d_lab[2, 2] = 2e-12
    spectral_rate = np.where(ACTIVE, 0.0, 50.0)
    tables = CrystalTables(
        field_map=hold(field_map),
        admitted=hold(admitted),
        q=hold(q),
        column_weight=hold(np.array(weight, dtype=np.float64)),
        product_box=hold(box),
        d_lab=hold(d_lab),
        spectral_rate=hold(spectral_rate),
        transverse_rate=hold(np.zeros(n_modes)),
        evanescent_rate=200.0,
        beta1=BETA1,
        anchor_bin=ANCHOR_BIN,
        gauge_rule=GAUGE_RULE,
        frame=CrystalFrame.direct(BETA1),
        thresholds=thresholds,
    )
    rest = {name: value for name, value in changes.items() if name != "thresholds"}
    return dataclasses.replace(tables, **rest) if rest else tables


def hand_route(kind: CrystalKind) -> CrystalRoute:
    """A valid crystal route of one kind, without a transverse design."""
    return CrystalRoute(
        kind=kind, transform=crystal_transform(kind), tables=hand_tables(kind)
    )
