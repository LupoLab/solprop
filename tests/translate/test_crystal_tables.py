# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The crystal route's leaf and the plane-wave transform (SEP 8 section 6.5, C1)."""

import dataclasses
import re
import tracemalloc

import numpy as np
import pytest

from backends.crystal_cases import kerr_tables
from crystal_route_cases import (
    ANCHOR_BIN,
    LENGTH,
    THRESHOLDS,
    TIME_GRID,
    hand_tables,
)
from solprop._ownership import hold, is_held
from solprop.crystal import CrystalFrame
from solprop.exceptions import TranslationError
from solprop.grid import EnvelopeGrid, FieldGrid, FreeGrid, LineGrid
from solprop.translate.crystal import crystal_columns, product_box
from solprop.translate.crystal_envelope import (
    carrier_lattice,
    carrier_samples,
    moved_grid,
)
from solprop.translate.crystal_tables import (
    CrystalTables,
    _kerr_temporal_refusal,
    plane_wave_transform,
)


def _nan_at_first(values: np.ndarray) -> np.ndarray:
    """A writeable copy with NaN in its first entry, of the same kind of float."""
    spoiled = values.astype(np.complex128 if np.iscomplexobj(values) else np.float64)
    spoiled.flat[0] = np.nan
    return spoiled


_QUARTER_TURNS = np.array([1.0, 1.0j, -1.0, -1.0j])
"""Pure phases exact in any precision: a carrier wrong only in its dtype."""


def _carrier(n_to: int, m: int = 49) -> np.ndarray:
    """``exp(+i omega0 t_n)`` on a centred axis of `n_to` samples, ``omega0`` on bin m.

    With ``t_n = (n - n_to / 2) T / n_to`` and ``omega0 = 2 pi m / T`` the phase is
    ``2 pi m n / n_to - pi m``, so the factor is ``(-1)^m exp(2 pi i (m n mod n_to)
    / n_to)``, built from integers; an odd m keeps the sign. Writeable.
    """
    n = np.arange(n_to)
    return (-1) ** m * np.exp(2j * np.pi * ((m * n) % n_to) / n_to)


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
    "chi3 NaN": ("chi3", lambda t: np.nan),
    "chi3 infinite": ("chi3", lambda t: -np.inf),
    "chi3 complex": ("chi3", lambda t: 1e-22 + 0j),
    "chi3 NumPy complex": ("chi3", lambda t: np.complex128(1e-22)),
    "chi3 bool": ("chi3", lambda t: True),
    "chi3 array": ("chi3", lambda t: np.array(1e-22)),
    "chi3 vector": ("chi3", lambda t: np.array([1e-22])),
    "chi3 string": ("chi3", lambda t: "1e-22"),
    "carrier dtype": ("carrier", lambda t: _QUARTER_TURNS.astype(np.complex64)),
    "carrier real": ("carrier", lambda t: np.real(_QUARTER_TURNS).copy()),
    "carrier not an array": ("carrier", lambda t: _carrier(64).tolist()),
    "carrier two-dimensional": ("carrier", lambda t: _carrier(64).reshape(8, 8)),
    "carrier empty": ("carrier", lambda t: np.zeros(0, np.complex128)),
    "carrier NaN": ("carrier", lambda t: _nan_at_first(_carrier(64))),
    "carrier off the unit circle": ("carrier", lambda t: 2.0 * _carrier(64)),
    "carrier inside the unit circle": ("carrier", lambda t: 0.5 * _carrier(64)),
    "kerr_harmonics int": ("kerr_harmonics", lambda t: 1),
    "kerr_harmonics NumPy bool": ("kerr_harmonics", lambda t: np.True_),
    "kerr_harmonics None": ("kerr_harmonics", lambda t: None),
    "handed_over int": ("handed_over", lambda t: 1),
    "handed_over NumPy bool": ("handed_over", lambda t: np.True_),
    "handed_over None": ("handed_over", lambda t: None),
}


@pytest.mark.parametrize("case", MUTATIONS, ids=list(MUTATIONS))
def test_crystal_tables_validate_each_field(case):
    """Section 6.5's leaf: every row is checked, and a refusal names its field."""
    name, spoil = MUTATIONS[case]
    # A Kerr coefficient is checked at an admissible margin, below one half, so that
    # its own refusal is met rather than the one-half rule's, which names it too.
    tables = hand_tables("cartesian")
    if name == "chi3":
        tables = kerr_tables(tables, 0.0)
    assert tables.validate() is None
    value = spoil(tables)
    if isinstance(value, np.ndarray):
        value.setflags(write=False)
    # Set past the constructor, whose runtime annotation checks would refuse some of
    # these first: what is tested is validate's own refusal, by name.
    object.__setattr__(tables, name, value)
    match = rf"CrystalTables\.{name}\b"
    if name == "chi3":
        match += " must be a finite real number"
    with pytest.raises(TranslationError, match=match):
        tables.validate()


def test_crystal_tables_hold_a_negative_zero_chi3_as_zero():
    """``-0.0`` and ``0.0`` are one coefficient: no Kerr term, held as ``+0.0``."""
    for chi3 in (-0.0, 0.0, 0):
        held = hand_tables("line", chi3=chi3).chi3
        assert type(held) is float
        assert held == 0.0
        assert np.copysign(1.0, held) == 1.0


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
    """SEP 8 6.7: the box is ``|q| <= f max|q|`` per axis, f the product margin.

    The translation's own box of the 16 x 8 grid at f = 0.5 is the one the tables
    hold and check: stored indices |i_x| <= 4 of 16 (9) and |i_y| <= 2 of 8 (5), 45
    columns. A box one column short is refused.
    """
    tables = hand_tables("cartesian")
    assert tables.thresholds.product_margin == 0.5
    expected = product_box(FreeGrid(300e-6, 16, 300e-6, 8), 0.5)
    assert np.array_equal(tables.product_box, expected)
    assert np.count_nonzero(expected) == 45
    short = expected.copy()
    short[np.flatnonzero(expected)[-1]] = False
    short.setflags(write=False)
    with pytest.raises(TranslationError, match="disagrees in 1 of 128 columns"):
        dataclasses.replace(tables, product_box=short)
    assert np.array_equal(hand_tables("plane_wave").product_box, [True])


@pytest.mark.parametrize(
    ("space", "inside", "by_margin"),
    [
        (LineGrid(300e-6, 12), 7, 9),
        (FreeGrid(300e-6, 16, 300e-6, 12), 77, 99),
        (FreeGrid(300e-6, 12, 300e-6, 16), 77, 99),
    ],
    ids=["line", "cartesian_y", "cartesian_x"],
)
def test_crystal_tables_refuse_a_box_holding_a_folded_product(space, inside, by_margin):
    """SEP 8 6.7: the tables check the box's strict two-thirds limit as well.

    On a 12-sample axis at f = 2/3 the margin alone reaches stored index 4, whose
    product at 8 is stored at -4: the translation's box leaves out +-4 (7 of 12) and
    the tables hold it; the box of the margin alone (+-4 in it, 9 of 12) is refused.
    The 12-sample axis is x on the line, and y or x on the Cartesian grid, whose
    16-sample axis keeps |j| <= 5 (11 of 16) either way.
    """
    margin = 2.0 / 3.0
    thresholds = dataclasses.replace(THRESHOLDS, product_margin=margin)
    q = np.column_stack(crystal_columns(space))
    n_modes = q.shape[0]
    base = hand_tables("line", thresholds=thresholds)
    admitted = np.broadcast_to(base.admitted[0], (n_modes, base.admitted.shape[1]))
    rows = {
        "field_map": hold(np.zeros((n_modes, 3, 2, admitted.shape[1]))),
        "admitted": hold(admitted.copy()),
        "q": hold(q),
        "column_weight": hold(np.ones(n_modes)),
        "transverse_rate": hold(np.zeros(n_modes)),
    }
    box = product_box(space, margin)
    assert np.count_nonzero(box) == inside
    tables = dataclasses.replace(base, product_box=box, **rows)
    assert np.array_equal(tables.product_box, box)
    magnitude = np.abs(q)
    margin_only = hold(np.all(magnitude <= margin * np.max(magnitude, axis=0), axis=1))
    assert np.count_nonzero(margin_only) == by_margin
    disagree = by_margin - inside
    with pytest.raises(
        TranslationError, match=f"disagrees in {disagree} of {n_modes} columns"
    ):
        dataclasses.replace(base, product_box=margin_only, **rows)


def test_crystal_tables_validation_holds_no_copy_of_the_field_map():
    """SEP 8 6.8: checking the field map's zeros off the mask copies no volume.

    The tables are validated on construction, by the route and by each validation of
    a problem. tracemalloc's peak over one validation of tables of 1024 columns and
    128 bins (48 B of field map per sample): the largest term is the finiteness
    check's bool per entry, 6 B per sample; the check off the mask needs a bool or two
    per sample. 8 B per sample allows the allocator; a float copy of the field map
    off the mask, 48 B, fails it.
    """
    n_modes, n_omega = 1024, 128
    tables = hand_tables("plane_wave")
    admitted = np.zeros((n_modes, n_omega), dtype=bool)
    admitted[:, n_omega // 4 : 3 * n_omega // 4] = True
    field_map = np.zeros((n_modes, 3, 2, n_omega))
    field_map[...] = 0.5 * admitted[:, np.newaxis, np.newaxis, :]
    large = dataclasses.replace(
        tables,
        field_map=hold(field_map),
        admitted=hold(admitted),
        q=hold(np.zeros((n_modes, 2))),
        column_weight=hold(np.ones(n_modes)),
        product_box=hold(np.ones(n_modes, dtype=bool)),
        spectral_rate=hold(np.zeros(n_omega)),
        transverse_rate=hold(np.zeros(n_modes)),
        anchor_bin=n_omega // 2,
    )
    tracemalloc.start()
    try:
        large.validate()
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak <= 8 * n_modes * n_omega, peak / (n_modes * n_omega)


def test_crystal_tables_kerr_coefficient_defaults_to_none_and_keeps_real_values():
    """SEP 8 6.5 item 7: the Kerr coefficient is a real number, zero for none.

    It is the last field and has a default, so that tables built without it carry
    none. A negative value (a self-defocusing medium), an int and a NumPy float are
    real coefficients, held as the Python float of their value: a single-precision
    one does not make the pass's coefficient single precision.
    """
    assert hand_tables("line").chi3 == 0.0
    below = dataclasses.replace(THRESHOLDS, product_margin=0.45)  # a test value
    for chi3 in (5e-22, -5e-22, np.float64(5e-22), 3, 0.0):
        tables = hand_tables("cartesian", chi3=chi3, thresholds=below)
        assert type(tables.chi3) is float
        assert tables.chi3 == float(chi3)
    # A float32 (set past the test session's annotation check, as production can
    # pass one) is held as the float64 of its value, so EPS0 * chi3 stays double.
    single = hand_tables("cartesian", chi3=5e-22, thresholds=below)
    object.__setattr__(single, "chi3", np.float32(5e-22))
    single.validate()
    assert type(single.chi3) is float
    assert single.chi3 == float(np.float32(5e-22))
    refused = hand_tables("line")
    object.__setattr__(refused, "chi3", 1e-22 + 0j)
    with pytest.raises(
        TranslationError, match=r"finite real number, got \(1e-22\+0j\)"
    ):
        refused.validate()
    # An int beyond the float range is refused by name, not by OverflowError.
    with pytest.raises(TranslationError, match=r"CrystalTables\.chi3 must be a finite"):
        hand_tables("plane_wave", chi3=10**400, thresholds=below)


def test_crystal_tables_refuse_kerr_at_or_above_the_one_half_margin():
    """SEP 8 6.7: a cubic product needs the margin below one half on each axis.

    Without a Kerr coefficient the quadratic's limit holds (0.5 and the float above it
    are admitted); with one, the float below 0.5 is admitted and 0.5 itself is
    refused by name with the value and the remedy: the box includes its edge.
    """
    above = float(np.nextafter(0.5, 1.0))
    below = float(np.nextafter(0.5, 0.0))
    wide = dataclasses.replace(THRESHOLDS, product_margin=above)
    assert THRESHOLDS.product_margin == 0.5
    assert hand_tables("plane_wave", thresholds=wide).chi3 == 0.0
    assert hand_tables("plane_wave").chi3 == 0.0
    narrow = dataclasses.replace(THRESHOLDS, product_margin=below)
    assert hand_tables("cartesian", chi3=5e-22, thresholds=narrow).chi3 == 5e-22
    for kind in ("plane_wave", "line", "cartesian"):
        for margin in (0.5, above):
            # Either sign: aliasing does not depend on it.
            for chi3, text in ((5e-22, "5e-22"), (-5e-22, "-5e-22")):
                thresholds = dataclasses.replace(THRESHOLDS, product_margin=margin)
                with pytest.raises(TranslationError) as refused:
                    hand_tables(kind, thresholds=thresholds, chi3=chi3)
                message = str(refused.value)
                for words in (
                    f"CrystalTables.chi3 is {text} with a product margin of {margin!r}",
                    "must lie below one half on every kind",
                    "the one-half rule",
                    "product_margin < 0.5",
                ):
                    assert words in message, words


def test_the_kerr_temporal_rule_reads_no_band_without_active_bins():
    """SEP 8 6.7: with no active bin no cubic product folds onto the band.

    The grid's Nyquist bin, 192, is not above twice its highest active bin, 2 x 96,
    so with its own active mask the rule refuses it; with every bin inactive there is
    no highest bin, and nothing for the rule to refuse.
    """
    grid = FieldGrid.from_limits(1e-3, 1e-6, (5e-7, 2e-6), 1e-13, ffac=4.4)
    rule = {"n_to": grid.n_to, "crop_index": grid.crop_index, "ffac": grid.ffac}
    refusal = _kerr_temporal_refusal(5e-22, active_mask=grid.active_mask, **rule)
    assert refusal is not None
    assert "Nyquist bin index 192 is not above" in refusal
    empty = np.zeros_like(grid.active_mask)
    assert _kerr_temporal_refusal(5e-22, active_mask=empty, **rule) is None


@pytest.mark.parametrize("n", [8, 16, 32])
def test_the_one_half_rule_is_strict_because_the_edge_column_folds_into_the_box(n):
    """Why 0.5 itself is refused with a Kerr term (SEP 8 6.7), on a periodic axis.

    On an axis of ``n`` samples (Nyquist index ``n/2``) a margin of 0.5 keeps the
    column at index ``J = n/4``. The cube of ``cos(J x)`` is ``(3 cos(J x) +
    cos(3 J x)) / 4``; the axis stores ``3J`` at ``3J - n = -J``, so the discrete
    cube's ``cos(J x)`` amplitude is ``3/4 + 1/4 = 1``, 4/3 of its true 3/4. At the
    largest column a margin below 0.5 keeps, ``J - 1``, the third harmonic lands at
    ``3J - 3 - n = -J - 3``, outside the box, and the amplitude is 3/4 to rounding.
    """
    x = 2.0 * np.pi * np.arange(n) / n
    edge = n // 4
    assert edge <= 0.5 * (n // 2)  # in the box at margin 0.5, on its edge
    assert edge > float(np.nextafter(0.5, 0.0)) * (n // 2)  # outside it below 0.5
    for column, expected in ((edge, 1.0), (edge - 1, 0.75)):
        coefficient = 2.0 * np.fft.rfft(np.cos(column * x) ** 3)[column].real / n
        assert abs(coefficient - expected) <= 8 * np.finfo(float).eps, column
    folded = 2.0 * np.fft.rfft(np.cos(edge * x) ** 3)[edge].real / n
    assert abs(folded / 0.75 - 4.0 / 3.0) <= 8 * np.finfo(float).eps


def test_tables_default_carrier_is_none():
    """A field grid's tables: no carrier, and the Kerr term evaluated whole.

    The two fields come last with these defaults, so tables built without them are
    those of a field grid. On an envelope grid the carrier is held as given (no
    copy), and ``kerr_harmonics`` keeps either value.
    """
    tables = hand_tables("line")
    assert tables.carrier is None
    assert tables.kerr_harmonics is True
    carrier = hold(_carrier(64))
    for harmonics in (True, False):
        envelope = hand_tables("line", carrier=carrier, kerr_harmonics=harmonics)
        assert envelope.carrier is carrier
        assert envelope.kerr_harmonics is harmonics


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        # Exact unit values, so that only the dtype is wrong (complex64 rounding of a
        # general phase would also fail the modulus).
        (_QUARTER_TURNS.astype(np.complex64), "must be complex128 of shape (4,)"),
        (
            np.real(_QUARTER_TURNS).copy(),
            "must be complex128 of shape (4,), got float64",
        ),
        (_QUARTER_TURNS.reshape(2, 2), "one-dimensional array of at least one"),
        (np.zeros(0, np.complex128), "got a ndarray of shape (0,)"),
        (list(_QUARTER_TURNS), "got a list"),
        (_nan_at_first(_QUARTER_TURNS), "has 1 of 4 entries not finite"),
        (2.0 * _QUARTER_TURNS, "its modulus departs from 1 by up to 1.0"),
    ],
    ids=["complex64", "real", "2-D", "empty", "list", "NaN", "modulus"],
)
def test_tables_refuse_each_malformed_carrier_by_its_rule(value, expected):
    """Each rule of the carrier's row refuses by its own words, not by another's."""
    if isinstance(value, np.ndarray):
        value.setflags(write=False)
    tables = hand_tables("line")
    object.__setattr__(tables, "carrier", value)  # past the annotation check
    with pytest.raises(TranslationError, match=re.escape(expected)):
        tables.validate()


def test_tables_refuse_a_carrier_off_the_unit_circle():
    """The carrier is a pure phase: ``|carrier| = 1`` within 4 EPS, inclusive.

    Built from integers on a lattice, or as ``exp(1j omega0 t)``, its modulus departs
    from 1 by at most 1.0 EPS (measured over n_to up to 98304); 4 EPS leaves a factor
    4. A sample of modulus ``1 +/- 4 EPS`` is admitted and one of ``1 +/- 5 EPS``
    refused by name, on either side of 1 and wherever it sits: the first, a middle
    and the last sample. Each spoiled sample is the real number itself, so its
    modulus is exact in binary (the spacing is EPS above 1 and EPS / 2 below). A
    writeable carrier is refused: arrays crossing the seam are frozen.
    """
    eps = float(np.finfo(float).eps)
    carrier = _carrier(432)
    assert np.max(np.abs(np.abs(carrier) - 1.0)) <= 1.0 * eps  # the premise
    assert carrier[0] == -1.0  # m = 49 is odd: the first sample is exactly -1
    for sample in (0, 216, 431):
        for departure, refused in ((4 * eps, False), (5 * eps, True)):
            for modulus in (1.0 + departure, 1.0 - departure):
                spoiled = carrier.copy()
                spoiled[sample] = modulus
                # Exact, so that the edge holds.
                assert abs(abs(spoiled[sample]) - 1.0) == departure
                spoiled.setflags(write=False)
                if refused:
                    with pytest.raises(
                        TranslationError,
                        match=r"CrystalTables\.carrier must lie on the unit circle",
                    ) as refusal:
                        hand_tables("line", carrier=spoiled)
                    assert f"departs from 1 by up to {departure!r}" in str(
                        refusal.value
                    )
                else:
                    assert hand_tables("line", carrier=spoiled).carrier is spoiled
    writeable = carrier.copy()
    with pytest.raises(TranslationError, match=r"CrystalTables\.carrier must be read"):
        hand_tables("line", carrier=writeable)


def test_tables_take_the_carrier_samples_as_they_stand():
    """The envelope lattice's carrier, read-only and held, crosses the seam uncopied.

    On a grid whose carrier is on the lattice (odd bin, so the sign shows) and on one
    whose carrier is not: what the tables validate is what the builder returns.
    """
    off = EnvelopeGrid.from_limits(1e-4, 1030e-9, (400e-9, 1e-6), 1e-13)
    on = moved_grid(off)
    assert not carrier_lattice(off).on_lattice and carrier_lattice(on).on_lattice
    assert carrier_lattice(on).bin % 2 == 1  # the premise: an odd carrier bin
    for grid in (on, off):
        carrier = carrier_samples(grid)
        assert not carrier.flags.writeable and is_held(carrier)
        tables = hand_tables("line", carrier=carrier)
        assert tables.carrier is carrier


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
