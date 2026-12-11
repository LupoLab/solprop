# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The crystal route's leaf and the plane-wave transform (SEP 8 section 6.5, C1)."""

import dataclasses

import numpy as np
import pytest

from crystal_route_cases import (
    ANCHOR_BIN,
    LENGTH,
    TIME_GRID,
    hand_tables,
)
from solprop.crystal import CrystalFrame
from solprop.exceptions import TranslationError
from solprop.translate.crystal_tables import CrystalTables, plane_wave_transform


def _nan_at_first(values: np.ndarray) -> np.ndarray:
    """A writeable copy with NaN in its first entry."""
    spoiled = values.astype(np.float64)
    spoiled.flat[0] = np.nan
    return spoiled


def _off_mask(tables: CrystalTables) -> np.ndarray:
    """The field map with one nonzero value on a sample off the mask."""
    spoiled = tables.field_map.copy()
    spoiled[0, 0, 0, 0] = 1e-300
    return spoiled


def _flipped_box(tables: CrystalTables) -> np.ndarray:
    """The product box with its first column's membership flipped."""
    spoiled = tables.product_box.copy()
    spoiled[0] = not spoiled[0]
    return spoiled


def _inactive_bin(tables: CrystalTables) -> int:
    """The first bin the anchor column does not admit."""
    return int(np.flatnonzero(~tables.admitted[0])[0])


# One mutation per row of the contract's CrystalTables table, and the further rules its
# validation states: each names the field it spoils.
MUTATIONS = {
    "field_map shape": ("field_map", lambda t: t.field_map[:, :2].copy()),
    "field_map not an array": ("field_map", lambda t: t.field_map.tolist()),
    "field_map NaN": ("field_map", lambda t: _nan_at_first(t.field_map)),
    "field_map off the mask": ("field_map", _off_mask),
    "admitted dtype": ("admitted", lambda t: t.admitted.astype(np.float64)),
    "q shape": ("q", lambda t: t.q[:, :1].copy()),
    "q not an array": ("q", lambda t: t.q.tolist()),
    "column_weight NaN": ("column_weight", lambda t: _nan_at_first(t.column_weight)),
    "column_weight negative": ("column_weight", lambda t: -t.column_weight),
    "product_box disagrees": ("product_box", _flipped_box),
    "d_lab shape": ("d_lab", lambda t: np.zeros((3, 3))),
    "spectral_rate negative": ("spectral_rate", lambda t: t.spectral_rate - 1.0),
    "transverse_rate NaN": (
        "transverse_rate",
        lambda t: _nan_at_first(t.transverse_rate),
    ),
    "evanescent_rate zero": ("evanescent_rate", lambda t: 0.0),
    "beta1 infinite": ("beta1", lambda t: np.inf),
    "beta1 not the direct frame's": ("beta1", lambda t: 2.0 * t.beta1),
    "anchor_bin inactive": ("anchor_bin", _inactive_bin),
    "anchor_bin outside the axis": ("anchor_bin", lambda t: t.admitted.shape[1]),
    "gauge_rule": ("gauge_rule", lambda t: "sep8-another-rule"),
    "frame": ("frame", lambda t: "slow"),
    "thresholds": ("thresholds", lambda t: {"product_margin": 0.5}),
}


@pytest.mark.parametrize("case", MUTATIONS, ids=list(MUTATIONS))
def test_crystal_tables_validate_each_field(case):
    """Section 6.5's leaf: every row is checked, and a refusal names its field."""
    name, spoil = MUTATIONS[case]
    tables = hand_tables("cartesian")
    assert tables.validate() is None
    value = spoil(tables)
    if isinstance(value, np.ndarray):
        value.setflags(write=False)
    # Set past the constructor, whose runtime annotation checks would refuse some of
    # these first: what is tested is validate's own refusal, by name.
    object.__setattr__(tables, name, value)
    with pytest.raises(TranslationError, match=rf"CrystalTables\.{name}\b"):
        tables.validate()


def test_crystal_tables_refusals_give_the_offending_value():
    """A refusal states how many entries are wrong, or the least value."""
    tables = hand_tables("line")
    for name, value, expected in (
        ("field_map", _off_mask(tables), "1 such entries are not"),
        ("column_weight", -tables.column_weight, "got minimum -"),
        ("spectral_rate", tables.spectral_rate - 1.0, "got minimum -1.0"),
        ("field_map", "a field map", "must be an array, got a str"),
    ):
        spoiled = hand_tables("line")
        if isinstance(value, np.ndarray):
            value.setflags(write=False)
        object.__setattr__(spoiled, name, value)
        with pytest.raises(TranslationError, match=expected):
            spoiled.validate()


def test_crystal_tables_refuse_a_writeable_array_and_check_on_construction():
    """Seam arrays are frozen; construction runs the same validation."""
    tables = hand_tables("line")
    for name in ("field_map", "admitted", "q", "product_box", "spectral_rate"):
        writeable = getattr(tables, name).copy()
        with pytest.raises(TranslationError, match=rf"CrystalTables\.{name}\b"):
            dataclasses.replace(tables, **{name: writeable})
    with pytest.raises(TranslationError, match=r"CrystalTables\.gauge_rule\b"):
        hand_tables("line", gauge_rule="sep8-another-rule")


def test_crystal_tables_product_box_follows_the_threshold():
    """SEP 8 6.7: the box is ``|q| <= f max|q|`` per axis, f the product margin."""
    tables = hand_tables("cartesian")
    q = tables.q
    margin = tables.thresholds.product_margin
    # Columns 0..15 are the y = 0 row: |q_x| ranges over the whole axis there.
    expected = np.array(
        [
            abs(q[c, 0]) <= margin * np.abs(q[:, 0]).max()
            and abs(q[c, 1]) <= margin * np.abs(q[:, 1]).max()
            for c in range(q.shape[0])
        ]
    )
    assert np.array_equal(tables.product_box, expected)
    assert 0 < np.count_nonzero(expected) < expected.size
    assert np.array_equal(hand_tables("plane_wave").product_box, [True])


def test_crystal_tables_anchor_and_frame_are_kept():
    tables = hand_tables("plane_wave")
    assert tables.anchor_bin == ANCHOR_BIN and tables.admitted[0, ANCHOR_BIN]
    assert isinstance(tables.frame, CrystalFrame)


def test_plane_wave_transform_is_one_node():
    """SEP 8 6.4 item 7: one "modal" node with no geometry; the contract's matrices."""
    transform = plane_wave_transform(TIME_GRID, z_max=LENGTH, margin=0.05)
    assert transform.geometry is None
    assert transform.kind == "modal"
    assert transform.n_modes == transform.n_nodes == transform.n_pol == 1
    assert np.array_equal(transform.synthesis, [[TIME_GRID.pad_scale]])
    assert np.array_equal(transform.projection, [[1.0]])
    assert np.array_equal(transform.projection_coarse, [[1.0]])
    assert transform.taper_scale is None
    assert transform.modal_tables is None
    assert transform.node_weights is not None
    assert np.array_equal(transform.node_weights, [1.0])
    aeff = transform.aeff
    assert aeff.degrees.tolist() == [0]
    # The table spans the run and its margin; 1.05 mm is exact to rounding of 1e-3 *
    # 1.05, one ulp.
    assert aeff.z_span == (0.0, LENGTH * 1.05)
    assert float(aeff(0.0)) == float(aeff(LENGTH)) == 1.0
    for values in (transform.synthesis, transform.projection, transform.node_weights):
        assert not values.flags.writeable
    # Transform's own validation passes on rebuilding it from its fields.
    rebuilt = dataclasses.replace(transform)
    assert rebuilt.kind == "modal"


@pytest.mark.parametrize(
    ("z_max", "margin", "name"),
    [(0.0, 0.05, "z_max"), (np.inf, 0.05, "z_max"), (LENGTH, -0.1, "margin")],
)
def test_plane_wave_transform_refuses_its_span(z_max, margin, name):
    with pytest.raises(TranslationError, match=name):
        plane_wave_transform(TIME_GRID, z_max=z_max, margin=margin)
