# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The construction report of a crystal run (SEP 8 sections 4.6, 5.4 and 5.6).

``Simulation.crystal_report`` states what construction found before the run: the
estimate of the omitted 2 omega self-phase (the longitudinal part plus the
backward-harmonic cascade) and the limit it holds in, the degeneracy cone against
the optic axes with each branch's reach and the remedies, the least birefringence,
the admitted share of the band, what the launch removed and, on request, the
phase-matching angles. Each reading is checked against an independent construction:
closed forms written out here, the Maxwell slab reference
(``tests/oracles/crystal_slab.py``), the per-sample mask of ``solprop.crystal`` and
the index ellipsoid.

Thresholds, budgets and warning levels are test values: SEP 8 Appendix E sets none.
"""

import dataclasses
import logging
import math
import re

import numpy as np
import pytest
from optmat.solid.models.registry import default_model

from backends.crystal_cases import (
    CUTOFF_MEDIUM,
    CUTOFF_ORIENTATION,
    CUTOFF_THRESHOLDS,
    GRID,
    KERR_TEST_THRESHOLDS,
    LENGTH,
    MEDIUM,
    ORIENTATION,
    TEST_THRESHOLDS,
)
from bounds import EPS, assert_within, gamma
from builders import (
    biaxial_medium,
    polynomial_index,
    uniaxial_medium,
    uniaxial_walk_off,
)
from oracles.crystal_slab import solve_slab
from runtime_types import unchecked
from solprop.constants import EPS0, C
from solprop.crystal import (
    CrystalFrame,
    CrystalLaunch,
    CrystalOrientation,
    Face,
    construction_memory,
    crystal_phase_matching,
    kerr_index_transverse,
    longitudinal_feedback_index,
    masked_branches,
)
from solprop.crystal.gauge import GAUGE_RULE
from solprop.driver import Simulation, SimulationSettings
from solprop.driver.routes import crystal as crystal_route
from solprop.driver.routes import crystal_memory as memory_route
from solprop.driver.routes.crystal import (
    CrystalReport,
    cone_report,
    cutoff_fraction_for_angle,
)
from solprop.driver.summary import memory_size
from solprop.exceptions import (
    CrystalError,
    DriverError,
    SignAmbiguityError,
)
from solprop.grid import FieldGrid, FreeGrid, LineGrid, PlaneWaveGrid
from solprop.physdata import OptmatGlass, glass
from solprop.physdata.mixtures import Mixture
from solprop.profiles import Linear
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.spatial import SpatialMedium
from solprop.stepper import (
    FixedSchedule,
    LowStorageRungeKutta,
    PIController,
    RungeKutta,
)
from solprop.translate.crystal import degeneracy_cone
from solprop.translate.masks import build_masks
from solprop.translate.routes import crystal_tables_of

LINE = LineGrid(300e-6, 64)
"""A 600 um line of 64 samples (spacing 9.4 um): cone 0.134 rad on GRID."""

BUDGET = 1e-6
"""The launch budget (a test value), stated so that the report's reading of it shows."""

OMEGA = 2.0 * math.pi * C / 1e-6
"""The section 4.6 crystal's pump, rad/s: 1 um, its harmonic at 500 nm."""

FEEDBACK_GRID = FieldGrid.from_limits(LENGTH, 1e-6, (5e-7, 2e-6), 1e-13)
"""GRID's band with the reference wavelength at the section 4.6 pump, 1 um."""

ZXX_GAMMA = 4e-12
"""chi_zxx of the section 4.6 crystal, m/V (d = chi / 2)."""

ZXX_INDICES = ((1.50, 1.53), (1.45, 1.47), (1.55, 1.60))
"""The section 4.6 crystal's principal indices at omega and 2 omega: dispersive, so a
permittivity read at the wrong frequency changes the estimate."""


SMALL_GRID = FieldGrid.from_limits(LENGTH, 1030e-9, (8e-7, 1.4e-6), 3e-13)
"""A band of 0.8 to 1.4 um for the 5 um square, whose corner lies beyond grazing."""


def _small_beam(**beam) -> SpatialPulse:
    """A beam the 5 um square holds: a 0.8 um waist, 60 fs, 1 pJ.

    The mask removes about 0.9 % of its norm at a cutoff of 0.8 (a test budget of 5 %
    admits it); a wider waist or a shorter pulse puts more of it into columns that do
    not propagate at the launch plane, which SpatialPulse refuses.
    """
    pulse = GaussianPulse(wavelength=1030e-9, fwhm=60e-15, energy=1e-12)
    return SpatialPulse(pulse, 0.8e-6, **beam)


def _settings() -> SimulationSettings:
    # Test values: a stated tolerance, recorded under the fixed schedule.
    return SimulationSettings(
        backend="numpy_ref",
        controller=PIController(rtol=1e-6, atol=0.0),
        n_save=2,
        schedule=FixedSchedule.uniform(0.0, LENGTH, LENGTH / 8),
        dz_init=LENGTH / 8,
        dz_max=LENGTH / 8,
    )


def _pulse(wavelength: float = 1030e-9, energy: float = 1.0) -> GaussianPulse:
    return GaussianPulse(wavelength=wavelength, fwhm=30e-15, energy=energy)


def _build(space, medium, orientation, launch, *, grid=GRID, **keywords):
    arguments = {
        "thresholds": TEST_THRESHOLDS,
        "settings": _settings(),
        "mask_warning": 1e-3,  # a test value
        "launch_budget": BUDGET,
    }
    arguments.update(keywords)
    return Simulation.from_crystal(
        grid, space, medium, orientation, launch, **arguments
    )


def _line(**keywords) -> Simulation:
    """The uniaxial 1.66 / 1.55 crystal 0.4 rad from z on the 64-sample line."""
    beam = SpatialPulse(_pulse(energy=1e-3), 60e-6)
    return _build(LINE, MEDIUM, ORIENTATION, CrystalLaunch.ordinary(beam), **keywords)


def _zxx_medium():
    """The section 4.6 crystal: distinct diagonal indices, only chi_zxx and its kin."""
    d = np.zeros((3, 6))
    d[2, 0] = d[0, 4] = ZXX_GAMMA / 2.0  # d_zxx, and d_xzx = d_xxz
    models = [
        polynomial_index((low, (high - low) / OMEGA), OMEGA)
        for low, high in ZXX_INDICES
    ]
    return biaxial_medium(models[0], models[1], models[2], d)


def _zxx(**keywords) -> Simulation:
    """The section 4.6 crystal on the plane wave, principal axes along the lab's."""
    return _build(
        PlaneWaveGrid(),
        _zxx_medium(),
        CrystalOrientation(np.eye(3)),
        CrystalLaunch.slow(_pulse(1e-6)),
        grid=FEEDBACK_GRID,
        **keywords,
    )


def _active(grid: FieldGrid = GRID) -> np.ndarray:
    """The active bins' frequencies, rad/s, which bound the run's cone."""
    return np.asarray(grid.omega)[build_masks(grid).active_mask]


def _band(grid: FieldGrid = GRID, samples: int = 16) -> np.ndarray:
    """The band samples the report reads: equally spaced over the active bins."""
    omega = np.asarray(grid.omega)[build_masks(grid).active_mask]
    return np.linspace(float(np.min(omega)), float(np.max(omega)), samples)


# --- the omitted 2w self-phase (section 4.6) -------------------------------------


def test_report_feedback_matches_closed_form():
    # SEP 8 sections 4.6 and 5.6: the report's estimate is the total the record
    # keeps, at the grid's reference wavelength, for each branch, with its two parts.
    simulation = _zxx()
    report = simulation.crystal_report()
    crystal = simulation.crystal
    assert crystal is not None
    expected = longitudinal_feedback_index(
        crystal.medium,
        crystal.orientation,
        omega=OMEGA,
        separation_margin=TEST_THRESHOLDS.separation_margin,
    )
    assert report.feedback_index == tuple(map(float, expected.total))
    assert report.feedback_parts == (
        tuple(map(float, expected.longitudinal)),
        tuple(map(float, expected.cascade)),
    )
    assert report.feedback_wavelength == 1e-6
    record = crystal_route.record(crystal, simulation.translate(), simulation.grid)
    assert np.array_equal(
        np.asarray(record["longitudinal_feedback_n2"]), expected.total
    )
    # This tensor drives no harmonic wave at q = 0: the cascade part is zero to the
    # branch fields' rounding squared, so the total is the closed form below.
    assert np.all(np.abs(expected.cascade) <= 1e-24 * np.abs(expected.total[0]))
    # The section 4.6 closed form: e_x = x / sqrt(n_x) at equal flux, so the x
    # (slow) branch has n2 = -gamma^2 / (2 n_x^2 eps0 c eps_zz(2w)). The branch field
    # carries gamma(64) times its condition number ||K|| / gap, about n_z / (n_x -
    # n_y) = 31 here, and the index is its fourth power, plus gamma(16) of its own.
    n_x, epsilon_zz = ZXX_INDICES[0][0], ZXX_INDICES[2][1] ** 2
    closed = -(ZXX_GAMMA**2) / (2.0 * n_x**2 * EPS0 * C * epsilon_zz)
    bound = 4.0 * gamma(64) * 1.60 / (1.50 - 1.45) + gamma(16)
    assert report.feedback_index is not None
    assert_within(report.feedback_index[0], closed, bound, what="slow branch")
    assert report.feedback_index[0] < 0.0


XXX_D = 2e-12
"""d_xxx added to the section 4.6 crystal, m/V: it drives an x harmonic wave."""

XYY_D = 1e-12
"""d_xyy (and its Kleinman partner d_yxy) added, m/V: the fast pump drives it too."""


def _cascading_medium():
    """The section 4.6 crystal with d_xxx and d_xyy = d_yxy besides d_zxx = d_xzx."""
    d = np.zeros((3, 6))
    d[2, 0] = d[0, 4] = ZXX_GAMMA / 2.0
    d[0, 0] = XXX_D
    d[0, 1] = d[1, 5] = XYY_D
    models = [
        polynomial_index((low, (high - low) / OMEGA), OMEGA)
        for low, high in ZXX_INDICES
    ]
    return biaxial_medium(models[0], models[1], models[2], d)


def test_report_feedback_total_includes_a_nonzero_cascade(caplog):
    # SEP 8 sections 4.6 and 5.6: the report's index, its printed rows and the
    # logged line are the total, longitudinal plus cascade, on a tensor that drives
    # harmonic waves at q = 0. Written out here with the principal axes along the
    # lab's: the slow pump is e = x / sqrt(n_x), the fast e = y / sqrt(n_y); the
    # harmonic branches are x / sqrt(n_x(2w)) and y / sqrt(n_y(2w)). G = d e e, so
    # the slow pump has G = (d_xxx, 0, d_zxx) / n_x and the fast (d_xyy, 0, 0) / n_y;
    # each drives the x harmonic alone, G_m^2 = G_x^2 / n_x(2w). The parts are
    # -2 G_z^2 / (eps0 c eps_zz(2w)) and -G_m^2 / (eps0 c (n_1 + n_x(2w))).
    with caplog.at_level(logging.INFO, logger=crystal_route.__name__):
        simulation = _build(
            PlaneWaveGrid(),
            _cascading_medium(),
            CrystalOrientation(np.eye(3)),
            CrystalLaunch.slow(_pulse(1e-6)),
            grid=FEEDBACK_GRID,
        )
    report = simulation.crystal_report()
    (n_x, n_x2), (n_y, _), (_, n_z2) = ZXX_INDICES
    longitudinal = -2.0 * (ZXX_GAMMA / 2.0 / n_x) ** 2 / (EPS0 * C * n_z2**2)
    cascade = (
        -((XXX_D / n_x) ** 2) / n_x2 / (EPS0 * C * (n_x + n_x2)),
        -((XYY_D / n_y) ** 2) / n_x2 / (EPS0 * C * (n_y + n_x2)),
    )
    total = (longitudinal + cascade[0], cascade[1])
    # The two parts are of one size on the slow branch: the total is neither.
    assert 0.2 < cascade[0] / longitudinal < 0.5
    # The bound of the closed-form test above: the branch fields' conditioning.
    bound = 4.0 * gamma(64) * 1.60 / (1.50 - 1.45) + gamma(16)
    assert report.feedback_index is not None and report.feedback_parts is not None
    for branch, what in enumerate(("slow", "fast")):
        assert_within(report.feedback_index[branch], total[branch], bound, what=what)
        assert_within(report.feedback_parts[1][branch], cascade[branch], bound)
        # The total is the sum of the parts.
        assert report.feedback_index[branch] == sum(
            part[branch] for part in report.feedback_parts
        )
    assert_within(report.feedback_parts[0][0], longitudinal, bound, what="slow")
    # The fast pump drives no D_z: zero to the branch fields' rounding squared.
    assert abs(report.feedback_parts[0][1]) <= 1e-24 * abs(total[1])
    # Printed: the fast longitudinal part as the report holds it. That residue's
    # value and sign depend on the platform's rounding (about -6e-85 on one, exactly
    # -0.0 on another); the report prints a negative zero as 0, so adding 0.0 here
    # does the same.
    fast_longitudinal = report.feedback_parts[0][1] + 0.0
    printed = " ".join(str(report).split())
    assert f"{total[0]:.4g}, {total[1]:.4g} m^2/W (slow, fast)" in printed
    assert (
        f"longitudinal {longitudinal:.4g}, {fast_longitudinal:.4g} m^2/W; "
        f"backward-harmonic cascade {cascade[0]:.4g}, {cascade[1]:.4g} m^2/W "
        "(slow, fast)"
    ) in printed
    assert f"feedback index {total[0]:.4g}, {total[1]:.4g} m^2/W" in repr(report)
    assert f"self-phase index {total[0]:.4g}, {total[1]:.4g} m^2/W" in caplog.text


def test_report_feedback_note_states_the_rectified_factor():
    # SEP 8 section 4.6: the estimate is the longitudinal part plus the cascade; the
    # rectified field adds 2 eps_zz(2w) / eps_zz(0) times the longitudinal part, of
    # the same sign. eps_zz(0) is a static permittivity the optical models cannot
    # give: stated, the factor is computed; not stated, the note says the rectified
    # part was not evaluated.
    simulation = _zxx()
    plain = simulation.crystal_report()
    assert plain.rectified_factor is None
    assert "The rectified part was not evaluated" in plain.feedback_note
    harmonic_zz = float(_zxx_medium().principal_permittivity(np.array(2.0 * OMEGA))[2])
    assert f"= {2.0 * harmonic_zz:.6g} / eps_zz(0)" in plain.feedback_note
    for words in ("normal incidence", "self-defocusing", "V-N9", "q other than zero"):
        assert words in plain.feedback_note
    # The note says what the index includes, and that it is an estimate.
    flat_note = " ".join(plain.feedback_note.split())
    for words in ("backward harmonic waves", "longitudinal", "not an error bar"):
        assert words in flat_note
    assert "lower bound" not in flat_note
    # The value is the medium's tensor, in whatever form it was given; the rectified
    # part's conditions are those SEP 8's Part III records.
    assert "Kerr-like" not in plain.feedback_note
    for words in ("open circuit (D_z = 0)", "isolated slab", "ionic part"):
        assert words in " ".join(plain.feedback_note.split())
    static = 4.0
    stated = simulation.crystal_report(static_permittivity_zz=static)
    # A product and a quotient on the medium's own value: two roundings.
    assert stated.rectified_factor == pytest.approx(
        2.0 * harmonic_zz / static, rel=gamma(2), abs=0.0
    )
    assert f"the factor is {stated.rectified_factor:.6g}" in stated.feedback_note
    flat = " ".join(stated.feedback_note.split())
    assert "the rectified part is that many times the longitudinal part" in flat
    assert "Not included: the cross terms between the branches" in flat
    assert "whole omitted" not in flat
    assert "open circuit (D_z = 0)" in flat
    assert stated.feedback_index == plain.feedback_index

    # The sign and the size, against the slab reference, which keeps the rectified
    # field when given eps_zz(0) (q = 0, an open circuit): its phase over L is
    # (w / c) (1 + factor) n2 I L, I = eps0 c |a|^2 / 2. As in the slab oracle's own
    # tests the closed form drops relative corrections of order phase / (k L), with
    # coefficients up to about two (four allowed here), and the solver's tolerance
    # puts 1e-10 rad on the phase: about 9e-6 in all. Measured: 3.06e-6. The
    # cascade part is zero here (no harmonic wave is driven).
    assert stated.feedback_parts is not None and stated.rectified_factor is not None
    longitudinal = stated.feedback_parts[0][0]
    total = (1.0 + stated.rectified_factor) * longitudinal
    length, target_phase = 5.25e-6, 1e-4
    amplitude = math.sqrt(
        target_phase / (-(OMEGA / C) * total * 0.5 * EPS0 * C * length)
    )
    medium = _zxx_medium()
    orientation = CrystalOrientation(np.eye(3))
    epsilon_x = medium.permittivity_lab(np.array(OMEGA), orientation)[0, 0]
    result = solve_slab(
        permittivity_1=medium.permittivity_lab(np.array(OMEGA), orientation),
        permittivity_2=medium.permittivity_lab(np.array(2.0 * OMEGA), orientation),
        d=medium.d_lab(orientation),
        omega=OMEGA,
        k_x=0.0,
        k_y=0.0,
        length=length,
        incident=np.array([amplitude, 0.0]),
        static_permittivity_zz=static,
    )
    phase = float(np.angle(result.forward[0, -1, 0] / amplitude))
    k_length = math.sqrt(float(np.real(epsilon_x))) * OMEGA / C * length
    bound = 4.0 * target_phase / k_length + 1e-10 / target_phase
    assert phase == pytest.approx(-target_phase, rel=bound)
    assert phase < 0.0

    # The factor 2, from eliminating E_z in the time domain (crystal_report's Notes):
    # P_x = -2 eps0 gamma^2 E_x^3 / eps_zz, an instantaneous chi3 of index
    # -3 gamma^2 / (2 n_x^2 eps0 c eps_zz) when eps_zz(0) = eps_zz(2w). The estimate
    # carries the branch bound of the closed-form test; the factor two roundings.
    equal = simulation.crystal_report(static_permittivity_zz=harmonic_zz)
    assert equal.rectified_factor == pytest.approx(2.0, rel=gamma(2), abs=0.0)
    assert equal.feedback_parts is not None
    n_x = ZXX_INDICES[0][0]
    kerr = -3.0 * ZXX_GAMMA**2 / (2.0 * n_x**2 * EPS0 * C * harmonic_zz)
    bound = 4.0 * gamma(64) * 1.60 / (1.50 - 1.45) + gamma(16)
    longitudinal = equal.feedback_parts[0][0]
    assert_within(3.0 * longitudinal, kerr, bound, what="instantaneous")


def test_report_feedback_not_evaluated_names_the_reason(caplog):
    # SEP 8 section 5.6: a harmonic outside a model's range has no estimate; the note
    # says why, and still states the limit. An 800 nm reference has its harmonic at
    # 400 nm, below models that start at 450 nm, while GRID's band (0.46 to 3.9 um)
    # lies inside them.
    narrow = (450e-9, 5e-6)
    medium = uniaxial_medium(
        polynomial_index((1.66,), OMEGA, wavelength_range=narrow),
        polynomial_index((1.55,), OMEGA, wavelength_range=narrow),
    )
    grid = FieldGrid.from_limits(LENGTH, 800e-9, (5e-7, 2e-6), 1e-13)
    with caplog.at_level(logging.INFO, logger=crystal_route.__name__):
        simulation = _build(
            PlaneWaveGrid(),
            medium,
            ORIENTATION,
            CrystalLaunch.ordinary(_pulse(800e-9)),
            grid=grid,
        )
    report = simulation.crystal_report(static_permittivity_zz=4.0)
    assert report.feedback_index is None and report.rectified_factor is None
    assert report.feedback_parts is None
    assert report.feedback_note.startswith("Not evaluated: the second harmonic")
    assert "not an error bar" in report.feedback_note
    assert "feedback index not evaluated" in repr(report)
    assert "feedback parts:" in str(report)
    assert "self-phase index not evaluated" in caplog.text


def test_report_prints_a_zero_feedback_index_without_a_sign(caplog):
    # With no tensor the index is -2 * 0^2 / eps_zz = -0.0: printed as 0, not -0, in
    # the report and in the construction's log line.
    with caplog.at_level(logging.INFO, logger=crystal_route.__name__):
        simulation = _build(
            PlaneWaveGrid(),
            uniaxial_medium(1.66, 1.55),
            ORIENTATION,
            CrystalLaunch.ordinary(_pulse()),
        )
    report = simulation.crystal_report()
    assert report.feedback_index == (0.0, 0.0)
    assert "feedback index 0, 0 m^2/W" in repr(report)
    assert "0, 0 m^2/W (slow, fast)" in str(report)
    assert "longitudinal 0, 0 m^2/W; backward-harmonic cascade 0, 0" in str(report)
    assert "-0" not in repr(report)
    assert "-0, " not in str(report) and "-0 m" not in str(report)
    assert "self-phase index 0, 0 m^2/W" in caplog.text
    assert "longitudinal feedback plus backward-harmonic cascade" in caplog.text


@pytest.mark.parametrize("static", [None, 4.0])
def test_report_prints_every_sentence_of_the_feedback_note_whole(static):
    # The printed block wraps a line over at most four lines and cuts the rest: the
    # note keeps one short sentence a line, so that str(report) shows each whole.
    report = _zxx().crystal_report(static_permittivity_zz=static)
    printed = " ".join(str(report).split())
    for sentence in report.feedback_note.split("\n"):
        assert " ".join(sentence.split()) in printed, sentence
    assert "..." not in printed
    # Key words of each sentence.
    for words in (
        "omits, at normal incidence (q = 0)",
        "the driven backward harmonic waves mixing back (cascade)",
        "It is an estimate, not an error bar.",
        "lowers the branch's index (self-defocusing)",
        "times the longitudinal part.",
        "open circuit (D_z = 0) at zero frequency",
        "holds the electronic response alone",
        "any ionic part of the quasi-static (electro-optic) response is left out",
        "Maxwell slab reference (SEP 8 section 7, V-N9)",
    ):
        assert words in printed, words


def test_report_refuses_phase_matching_that_is_not_a_mapping():
    simulation = _build(
        PlaneWaveGrid(), MEDIUM, ORIENTATION, CrystalLaunch.ordinary(_pulse())
    )
    for value in (True, ("omega_pair",)):
        with pytest.raises(DriverError, match="phase_matching must be a mapping"):
            unchecked(crystal_route.crystal_report)(simulation, phase_matching=value)


@pytest.mark.parametrize("value", [0.0, -1.0, math.nan, math.inf, True])
def test_report_refuses_a_static_permittivity_that_is_not_positive(value):
    simulation = _build(
        PlaneWaveGrid(), MEDIUM, ORIENTATION, CrystalLaunch.ordinary(_pulse())
    )
    with pytest.raises(DriverError, match="static_permittivity_zz must be finite"):
        simulation.crystal_report(static_permittivity_zz=value)


def test_report_is_refused_on_another_route():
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
        n_save=3,
    )
    with pytest.raises(DriverError, match="reports on a crystal run"):
        simulation.crystal_report()


# --- the cone, the axes and the band (sections 4.5, 5.5) --------------------------


def test_report_clearances_against_direct_computation():
    # SEP 8 section 4.5: on the 64-sample line the cone is the grid term, 0.134 rad,
    # and the optic axis (principal axis 3) lies 0.4 rad from z at every band
    # sample: a clearance of 0.4 - 0.134 - 0.05 = 0.216 rad.
    report = _line().crystal_report()
    band = _band()
    cone = degeneracy_cone(
        MEDIUM,
        ORIENTATION,
        LINE,
        omega_bins=_active(),
        thresholds=TEST_THRESHOLDS,
    )
    assert report.cone.cone == cone
    assert round(cone, 3) == 0.134
    # The axis's laboratory direction is the rotation's third column; its angle the
    # arccos of a dot product of three terms: gamma(8) on the cosine, over sin.
    rotation = np.asarray(ORIENTATION.rotation)
    angle = math.acos(abs(float(rotation[2, 2])))
    ((direction, axis_angle, _, clearance),) = report.cone.axes
    tolerance = gamma(8) / math.sin(angle)
    assert abs(axis_angle - angle) <= tolerance
    assert abs(clearance - (angle - cone - 0.05)) <= tolerance + gamma(4)
    assert round(clearance, 3) == 0.216
    assert_within(np.array(direction), rotation[:, 2], gamma(8), what="axis")
    # The least birefringence: the uniaxial pair of ordinary axes is a symmetry, not
    # a crossing, and is left out; |n_o - n_e| = 0.11 at every sample.
    index = np.sqrt(MEDIUM.principal_permittivity(band))
    birefringence = np.min(np.abs(index[:, 2] - index[:, 0]))
    assert report.least_birefringence == pytest.approx(
        birefringence, rel=gamma(2), abs=0.0
    )
    # The remedies' closed forms at the nearest axis, theta - m = 0.35 rad: the mask
    # term arccos(f / n_hi) clears it once f > n_hi cos(0.35); the grid term
    # arcsin(q_max c / (n_lo omega_lo)) once the spacing grows by q_max c /
    # (n_lo omega_lo sin(0.35)).
    n_low, n_high = float(np.min(index)), float(np.max(index))
    clear = angle - 0.05
    assert report.cone.cutoff_to_clear == pytest.approx(
        n_high * math.cos(clear), rel=gamma(8), abs=0.0
    )
    q_max = float(np.max(np.abs(LINE.k_x)))
    spacing = float(LINE.x[1] - LINE.x[0])
    expected = spacing * q_max * C / (n_low * band[0] * math.sin(clear))
    assert report.cone.spacing_to_clear is not None
    assert report.cone.spacing_to_clear[0] == pytest.approx(
        expected, rel=gamma(16), abs=0.0
    )
    assert report.cone.spacing_to_clear[1] == 0.0
    # Either side of the remedy, by 1e-3: degeneracy_cone with the fraction just
    # above keeps the axis clear; just below, not.
    assert report.cone.cutoff_to_clear is not None
    for shift, clears in ((1e-3, True), (-1e-3, False)):
        fraction = report.cone.cutoff_to_clear + shift
        cone_at = degeneracy_cone(
            MEDIUM,
            ORIENTATION,
            LineGrid(300e-6, 1024),
            omega_bins=_active(),
            thresholds=dataclasses.replace(TEST_THRESHOLDS, cutoff_fraction=fraction),
        )
        assert (cone_at < clear) is clears
    # The least forward index at normal incidence is the extraordinary one at 0.4 rad
    # from the axis, from the index ellipsoid; each branch's reach under the mask
    # (cutoff 0.05) at the smaller root's edge q_e c / omega = sqrt(n_e^2 - f^2).
    n_e = (math.cos(0.4) ** 2 / 1.66**2 + math.sin(0.4) ** 2 / 1.55**2) ** -0.5
    assert report.cone.least_normal_index == pytest.approx(n_e, rel=gamma(16), abs=0.0)
    edge = math.sqrt(n_e**2 - 0.05**2)
    slow, fast = report.cone.branch_reach
    # An arcsin near 81 and 88 degrees: gamma(32) on its argument over cos.
    assert abs(slow - math.asin(edge / 1.66)) <= gamma(32) / math.cos(slow)
    assert abs(fast - math.acos(0.05 / n_e)) <= gamma(32) / math.cos(fast)


def test_report_uses_the_nearer_of_two_optic_axes(caplog):
    # A biaxial crystal of principal indices (1.50, 1.45, 1.55) has its optic axes in
    # the 2-3 plane (smallest and largest index), at V from axis 3 with tan^2 V =
    # (n_2^-2 - n_1^-2) / (n_1^-2 - n_3^-2): V = 0.810399 rad. A wave normal at
    # theta = 0.9 rad in that plane (phi = pi / 2) lies 0.9 - V = 0.0896 rad from
    # one axis and pi - 0.9 - V = 1.431 rad from the other. The remedies, the repr
    # and the construction line take the nearer.
    medium = biaxial_medium(1.50, 1.45, 1.55)
    orientation = CrystalOrientation.from_wave_normal(0.9, math.pi / 2.0)
    half = math.atan(math.sqrt((1.45**-2 - 1.50**-2) / (1.50**-2 - 1.55**-2)))
    assert abs(half - 0.810399) < 5e-7
    near, far = 0.9 - half, math.pi - 0.9 - half
    cone = cone_report(medium, orientation, GRID, LINE, thresholds=TEST_THRESHOLDS)
    angles = sorted(axis[1] for axis in cone.axes)
    # Each angle is the arccos of a three-term dot product: gamma(8) on the cosine.
    bounds = [gamma(8) / math.sin(one) + gamma(8) for one in (near, far)]
    for angle, expected, bound in zip(angles, (near, far), bounds, strict=True):
        assert abs(angle - expected) <= bound
    clearances = sorted(axis[3] for axis in cone.axes)
    assert abs(clearances[1] - clearances[0] - (far - near)) <= sum(bounds)
    # The remedies at the nearer axis, theta - m = 0.0396 rad: no cutoff fraction
    # below the least forward index clears it (n_hi cos(0.0396) = 1.549), and the
    # spacing is q_max c / (n_lo omega_lo sin(0.0396)) times the present one.
    clear = near - TEST_THRESHOLDS.angular_margin
    assert cone.cutoff_to_clear is None
    assert 1.55 * math.cos(clear) > cone.least_normal_index
    band = _band()
    q_max = float(np.max(np.abs(LINE.k_x)))
    spacing = float(LINE.x[1] - LINE.x[0])
    expected = spacing * q_max * C / (1.45 * band[0] * math.sin(clear))
    assert cone.spacing_to_clear is not None
    # The angle's error moves sin(clear) by that error over tan(clear).
    rel = gamma(16) + bounds[0] / math.tan(clear)
    assert cone.spacing_to_clear[0] == pytest.approx(expected, rel=rel, abs=0.0)
    # On the plane wave the cone is zero, so the least clearance is near - m.
    with caplog.at_level(logging.INFO, logger=crystal_route.__name__):
        simulation = _build(
            PlaneWaveGrid(), medium, orientation, CrystalLaunch.slow(_pulse())
        )
    least = near - TEST_THRESHOLDS.angular_margin
    report = simulation.crystal_report()
    assert f"least clearance {least:.4g} rad" in repr(report)
    (record,) = [one for one in caplog.records if "built a" in one.getMessage()]
    assert f"least optic-axis clearance {least:.4g} rad" in record.getMessage()


def test_report_least_birefringence_of_a_biaxial_crystal():
    # A biaxial crystal has no pair left out: the least is |n_x - n_y| of the
    # section 4.6 crystal, smallest at the band's low edge.
    report = _zxx().crystal_report()
    band = _band(FEEDBACK_GRID)
    index = np.sqrt(_zxx_medium().principal_permittivity(band))
    least = min(
        float(np.min(np.abs(index[:, a] - index[:, b])))
        for a, b in ((0, 1), (0, 2), (1, 2))
    )
    assert report.least_birefringence == pytest.approx(least, rel=gamma(2), abs=0.0)
    assert least < 0.05  # the x - y pair, 0.05 at omega, narrows below it


def test_report_branch_reach_against_the_mask():
    # SEP 8 section 4.5, condition 2: the mask compares the smaller forward root with
    # f omega / c, so both branches stop at q_e = (omega / c) sqrt(n_f^2 - f^2). With
    # the optic axis along x and q along y every wave normal is normal to the axis,
    # so the indices do not turn (1.6 ordinary, 1.5 extraordinary) and the estimate
    # is exact: the mask, sample by sample, admits just inside q_e and not just
    # outside, and there each branch's wave normal lies at its reported reach.
    space = FreeGrid(2.5e-6, 16, 2.5e-6, 8)
    report = cone_report(
        CUTOFF_MEDIUM, CUTOFF_ORIENTATION, GRID, space, thresholds=CUTOFF_THRESHOLDS
    )
    fraction = CUTOFF_THRESHOLDS.cutoff_fraction
    omega = float(_band()[8])
    edge = omega / C * math.sqrt(1.5**2 - fraction**2)
    relative = 1e-9
    q_y = edge * np.array([1.0 - relative, 1.0 + relative])
    masked = masked_branches(
        CUTOFF_MEDIUM.permittivity_lab(np.full(2, omega), CUTOFF_ORIENTATION),
        np.full(2, omega),
        np.zeros(2),
        q_y,
        separation_margin=CUTOFF_THRESHOLDS.separation_margin,
        cutoff_fraction=fraction,
    )
    assert masked.admitted.tolist() == [True, False]
    k_z = masked.branches.k_z[0]
    # Moving q by a relative 1e-9 turns a wave normal by about 1e-9 tan(theta), at
    # most 1.5e-9 here; the roots add a few roundings of ||K||.
    for reach, root in zip(report.branch_reach, k_z, strict=True):
        assert abs(reach - math.atan2(q_y[0], root)) <= 1e-8
    assert report.branch_reach[1] == pytest.approx(
        math.acos(fraction / 1.5), rel=gamma(16), abs=0.0
    )
    assert report.branch_reach[0] < report.branch_reach[1] < report.cone


def test_report_withholds_a_cutoff_above_a_branch():
    # A positive uniaxial crystal (n_o 1.55 < n_e 1.66) with its axis 0.3 rad from z:
    # the cutoff that clears it, n_hi cos(0.25) = 1.608, exceeds the ordinary index
    # 1.55, so it would leave bins with no sample on the mask
    # (cutoff_fraction_for_angle refuses it); only the spacing remains. On a 2 um
    # line the cone (0.668 rad) holds the axis and the refusal names that remedy.
    medium = uniaxial_medium(1.55, 1.66)
    orientation = CrystalOrientation.from_wave_normal(0.3, 0.0)
    grid = FieldGrid.from_limits(1e-3, 800e-9, (4e-7, 2e-6), 200e-15)
    space = LineGrid(64e-6, 64)
    report = cone_report(medium, orientation, grid, space, thresholds=TEST_THRESHOLDS)
    assert report.cutoff_to_clear is None and report.spacing_to_clear is not None
    assert report.least_normal_index == pytest.approx(1.55, rel=gamma(16), abs=0.0)
    assert 1.66 * math.cos(0.25) > report.least_normal_index
    # The withheld fraction is the helper's refusal: just below the least index it
    # is returned, at an angle just above it refused.
    largest = math.acos(report.least_normal_index / 1.66)
    for angle, refused in ((largest + 1e-6, False), (largest - 1e-6, True)):
        if refused:
            with pytest.raises(DriverError, match="the least index"):
                cutoff_fraction_for_angle(
                    medium, grid, angle, n_band_samples=16, orientation=orientation
                )
        else:
            cutoff_fraction_for_angle(
                medium, grid, angle, n_band_samples=16, orientation=orientation
            )
    beam = SpatialPulse(
        GaussianPulse(wavelength=800e-9, fwhm=30e-15, energy=1e-3), 15e-6
    )
    with pytest.raises(DriverError) as refusal:
        _build(
            space,
            medium,
            orientation,
            CrystalLaunch.ordinary(beam),
            grid=grid,
            settings=dataclasses.replace(
                _settings(),
                schedule=None,
                dz_init=grid.length / 8,
                dz_max=grid.length / 8,
            ),
        )
    message = str(refusal.value)
    assert "coarsen the transverse spacing above" in message
    assert "no cutoff fraction clears it" in message
    assert "raise cutoff_fraction" not in message
    assert isinstance(refusal.value.__cause__, CrystalError)


def test_report_gauge_limit():
    # SEP 8 section 6.3 part 4: the sign rule refuses an in-plane branch tilted past
    # about arccos(sign_bound), so the cutoff fraction must be at least n_hi
    # sign_bound = 1.6 x 0.5. Uniaxial 1.6 / 1.5, optic axis along lab x, a 5 um
    # square of 16 x 8 samples (grazing at every band sample, so the mask term sets
    # the cone), separation margin 0.3, a direct frame: at 0.1 (cone 1.51 rad) the
    # gauge refuses, unchanged; at 0.8 (cone 1.05 rad) the run builds.
    space = FreeGrid(2.5e-6, 16, 2.5e-6, 8)
    grid = SMALL_GRID

    def build(fraction):
        return _build(
            space,
            CUTOFF_MEDIUM,
            CUTOFF_ORIENTATION,
            CrystalLaunch.ordinary(_small_beam()),
            grid=grid,
            thresholds=dataclasses.replace(
                CUTOFF_THRESHOLDS, cutoff_fraction=fraction, separation_margin=0.3
            ),
            launch_budget=0.05,
            frame=CrystalFrame.direct(1.6 / C),
        )

    with pytest.raises(SignAmbiguityError, match="ambiguous against the anchor"):
        build(0.1)
    report = build(0.8).crystal_report()
    n_high = float(np.max(np.sqrt(CUTOFF_MEDIUM.principal_permittivity(_band(grid)))))
    assert report.cone.gauge_cutoff == n_high * 0.5
    assert report.cone.gauge_cutoff == pytest.approx(0.8, rel=gamma(2), abs=0.0)
    assert report.cone.gauge_tilt_limit == math.acos(0.5)
    assert report.cone.mask_term == math.acos(0.8 / n_high)


def test_report_admitted_share_against_the_mask():
    # The share of the active band's samples on the mask, counted here sample by
    # sample with masked_branches at every column's q (the tables are not read):
    # the 5 um square of the gauge case at a cutoff of 0.9 leaves high-q columns
    # off the mask.
    simulation = _build(
        FreeGrid(2.5e-6, 16, 2.5e-6, 8),
        CUTOFF_MEDIUM,
        CUTOFF_ORIENTATION,
        CrystalLaunch.fields(_small_beam(jones=(0.6, 0.8))),
        grid=SMALL_GRID,
        thresholds=CUTOFF_THRESHOLDS,
        launch_budget=0.05,
        frame=CrystalFrame.direct(1.6 / C),
    )
    report = simulation.crystal_report()
    active = np.asarray(SMALL_GRID.omega)[build_masks(SMALL_GRID).active_mask]
    tables = crystal_tables_of(simulation.translate().route)
    assert tables is not None
    q = np.asarray(tables.q)
    omega = np.broadcast_to(active[None, :], (q.shape[0], active.size))
    masked = masked_branches(
        CUTOFF_MEDIUM.permittivity_lab(omega, CUTOFF_ORIENTATION),
        omega,
        np.broadcast_to(q[:, :1], omega.shape),
        np.broadcast_to(q[:, 1:], omega.shape),
        separation_margin=CUTOFF_THRESHOLDS.separation_margin,
        cutoff_fraction=CUTOFF_THRESHOLDS.cutoff_fraction,
    )
    expected = np.count_nonzero(masked.admitted) / masked.admitted.size
    assert report.admitted_share == expected
    assert 0.0 < report.admitted_share < 1.0
    # A laboratory-field member is projected by 2 x 2 solves: their largest
    # condition number is reported, as the launch recorded it; and the removed share.
    crystal = simulation.crystal
    assert crystal is not None
    assert report.launch_condition == crystal.launch_state.condition
    assert report.launch_condition > 1.0
    assert report.launch_removed_share == crystal.launch_state.removed_share


def test_report_launch_of_a_labelled_member():
    # A labelled member is placed on its branch without a solve: condition 1.0. The
    # removed share is the launch's, here the 60 um beam's rounding-level tail
    # outside the box; the budget reported is the one in force, here the stated one.
    simulation = _line()
    report = simulation.crystal_report()
    crystal = simulation.crystal
    assert crystal is not None
    assert report.launch_condition == 1.0
    assert report.launch_removed_share == crystal.launch_state.removed_share
    assert 0.0 < report.launch_removed_share <= BUDGET
    assert report.launch_budget == BUDGET
    assert report.thresholds is TEST_THRESHOLDS


@pytest.mark.parametrize("given", ["fields", "branches"])
def test_report_gives_each_member_its_energy_account(given):
    # SEP 62 section 5.2: a member from outside has its energy before the face, what
    # the face reflected, the per-component reading and its directions inside; a beam
    # launched inside and a sampled field do not cross the face and have none of them.
    # Each member's row says of it only what concerns its kind.
    beam = SpatialPulse(_pulse(energy=2e-3), 60e-6)
    inside = CrystalLaunch.ordinary(dataclasses.replace(beam, temporal=_pulse()))
    outside = CrystalLaunch.external(beam, angle=(0.005, 0.0), polarisation="p")
    frame = CrystalFrame.branch("ordinary", wavelength=1030e-9)
    source = _build(LINE, MEDIUM, ORIENTATION, inside, frame=frame).crystal
    assert source is not None
    # Any array the run holds serves: the inside beam's amplitudes, as either kind.
    samples = source.launch_state.state
    sampled = (
        CrystalLaunch.sampled(fields=samples, convention="internal")
        if given == "fields"
        else CrystalLaunch.sampled(
            branches=samples, convention="internal", gauge=GAUGE_RULE
        )
    )
    simulation = _build(
        LINE,
        MEDIUM,
        ORIENTATION,
        inside + outside + sampled,
        entrance=Face(SpatialMedium(material=1.0 + 0j), "fresnel"),
        frame=frame,
    )
    report = simulation.crystal_report()
    assert simulation.crystal is not None
    assert report.launch_members is simulation.crystal.launch_state.members
    kinds = [account.kind for account in report.launch_members]
    assert kinds == ["branch", "external", f"sampled {given}"]
    assert report.entrance is simulation.crystal.entrance
    first, second, third = report.launch_members
    # p light in the plane of the optic axis is extraordinary, the fast branch; a
    # normal-incidence index of 1.63 reflects about 5.8 %.
    slow, fast = np.sum(second.launched, axis=1)
    assert slow < 1e-6 * fast < fast < 0.95 * 2e-3
    assert second.directions is not None
    (normals,) = second.directions
    vectors = ["(" + ", ".join(f"{one:.4g}" for one in row) + ")" for row in normals]
    # The transverse part is Snell's: sin(0.005) over each branch's index.
    assert vectors[0].startswith(f"({0.005 / 1.66:.4g}, 0, ")
    rows = {
        key: " ".join(str(value).split())
        for key, value in report._describe()[1]  # pyright: ignore[reportPrivateUsage]
        if key.startswith(("launch", "entrance"))
    }
    launched = np.sum(third.launched, axis=1)
    total = sum(np.sum(one.launched) for one in report.launch_members)
    note = " (the part the sample mask admits)" if given == "fields" else ""
    assert rows == {
        "entrance": "fresnel face; outside medium constant index 1",
        "launch": f"removed share {report.launch_removed_share:.4g} (the largest of a "
        "beam's, of its norm in the band, and a sampled field's, of its norm over "
        f"every bin), launch budget in force {BUDGET:.4g}; beams rescaled to the "
        "requested energy, sampled fields not; 2 x 2 condition number "
        f"{report.launch_condition:.4g} run length 100 um",
        "launch member 0": "inside the crystal: 1 J/m given; launched 1 J/m slow, "
        f"0 J/m fast; removed share {first.removed_share:.4g}",
        "launch member 1": "from outside: 0.002 J/m before the face "
        f"({second.component_energy:.4g} J/m as the per-component measure reads it), "
        f"{second.reflected:.4g} J/m reflected; launched {slow:.4g} J/m slow, "
        f"{fast:.4g} J/m fast; removed share {second.removed_share:.4g} wave normal "
        f"inside, carrier 1: slow {vectors[0]}, fast {vectors[1]}",
        "launch member 2": f"inside the crystal: {third.given:.4g} J/m given{note}; "
        f"launched {launched[0]:.4g} J/m slow, {launched[1]:.4g} J/m fast; removed "
        f"share {third.removed_share:.4g}",
        "launched together": f"{report.launched_energy:.4g} J/m, where the members' "
        f"own energies add to {total:.4g} J/m: members of one colour on one branch "
        "interfere",
    }
    # Printed whole: no row is cut at the block's four lines.
    flat = " ".join(str(report).split())
    assert all(f"{key}: {value}" in flat for key, value in rows.items())
    # A carrier the branches cannot be solved at has no direction to print.
    unsolved = second._replace(directions=np.full((1, 2, 3), math.nan))
    alone = dataclasses.replace(report, launch_members=(unsolved,))
    flat = " ".join(str(alone).split())
    assert "carrier 1: slow not evaluated, fast not evaluated" in flat
    # Sampled fields alone: one norm, over every bin, and nothing rescaled.
    alone = dataclasses.replace(report, launch_members=(third,))
    flat = " ".join(str(alone).split())
    assert "of the given array's norm over every bin, launch budget" in flat
    assert "; launched as given, not rescaled; 2 x 2" in flat
    # Beside a sampled field, the row names the other members there are.
    plane = second._replace(kind="plane", cut=0.0, outside_box=0.0, directions=None)
    for members, named in (
        ((plane, third), "a field plane's, of its norm in the band"),
        ((first, plane, third), "a beam's or a field plane's, of its norm in the band"),
    ):
        mixed = dataclasses.replace(report, launch_members=members)
        flat = " ".join(str(mixed).split())
        assert f"(the largest of {named}, and a sampled field's" in flat


@pytest.mark.parametrize(
    ("outside", "text"),
    [
        (SpatialMedium(material=1.5 + 0.1j), "constant index 1.5+0.1j"),
        (SpatialMedium("Air", pressure=0.5), "Air 0.5 bar, 293.15 K"),
        (SpatialMedium("Air", pressure=np.float64(2.0)), "Air 2.0 bar, 293.15 K"),
        (
            SpatialMedium("Air", pressure=Linear(0.5, 1.0, 1.0)),
            f"Air {Linear(0.5, 1.0, 1.0)!r} bar, 293.15 K",
        ),
        (SpatialMedium(glass("CaF2")), f"CaF2 ({glass('CaF2').source})"),
        (
            SpatialMedium(Mixture.fill({"He": 0.5, "Ar": 0.5}, 1.0)),
            "Mixture(He+Ar, 1 bar, 293.15 K)",
        ),
    ],
    ids=["index", "gas", "gas-numpy-pressure", "gas-path", "glass", "mixture"],
)
def test_report_names_the_entrance_s_outside_medium(outside, text):
    # On one short row, without the models a gas or a glass carries.
    report = dataclasses.replace(
        _line().crystal_report(), entrance=Face(outside, "reflectionless")
    )
    flat = " ".join(str(report).split())
    assert f"entrance: reflectionless face; outside medium {text} launch: " in flat


def test_report_reuses_the_translation(monkeypatch):
    # The branch tables are built once, in the launch, and the translation takes
    # them; the report reads the translation's and builds none of its own. Before
    # translation it translates, once, and the run reuses that.
    simulation = _line()
    calls = []

    def counted(original):
        def tiles(*args, **kwargs):
            calls.append(1)
            return original(*args, **kwargs)

        return tiles

    for module in (
        "solprop.translate.crystal_assembly",
        "solprop.translate.crystal_launch",
    ):
        original = __import__(module, fromlist=["branch_tiles"]).branch_tiles
        monkeypatch.setattr(f"{module}.branch_tiles", counted(original))
    first = simulation.crystal_report()
    assert not calls
    problem = simulation.translate()
    second = simulation.crystal_report()
    assert not calls and simulation.translate() is problem
    assert first.admitted_share == second.admitted_share == 1.0


# --- phase matching (section 5.4) ----------------------------------------------


def _bbo(axis: str) -> OptmatGlass:
    return OptmatGlass.from_model(default_model("BBO", axis=axis))


# Medium: optmat's BBO models over the scan under the test suite's type checker
# (4.7 s measured); the helper's equality and the closed form are also checked on
# linear models.
@pytest.mark.medium
def test_report_phase_matching_on_request():
    # SEP 8 section 5.4: BBO type I SHG at 800 nm, from optmat's models (no tensor
    # is transcribed). The report runs the helper over the run's length with the
    # caller's keywords and returns its zeros unchanged; without the mapping, none.
    ordinary, extraordinary = _bbo("o"), _bbo("e")
    medium = uniaxial_medium(ordinary, extraordinary)
    grid = FieldGrid.from_limits(LENGTH, 800e-9, (5e-7, 2e-6), 1e-13)
    simulation = _build(
        PlaneWaveGrid(),
        medium,
        CrystalOrientation.from_wave_normal(0.5, 0.0),
        CrystalLaunch.ordinary(_pulse(800e-9)),
        grid=grid,
    )
    omega = 2.0 * math.pi * C / 800e-9
    keywords = {
        "omega_pair": (omega, omega),
        "branches": ("ordinary", "ordinary", "extraordinary"),
        "interval": (0.3, 0.7),
        "tangential_fraction": 0.1,  # a test value: SEP 8 Appendix E sets none
        "n_scan": 16,
    }
    assert simulation.crystal_report().phase_matching is None
    report = simulation.crystal_report(phase_matching=keywords)
    expected = crystal_phase_matching(medium, length=grid.length, **keywords)
    assert report.phase_matching == expected
    assert report.phase_matching is not None
    (match,) = report.phase_matching
    assert match.kind == "crossing"
    # The index ellipsoid's closed form, sin^2 theta = (n_o1^-2 - n_o2^-2) /
    # (n_e2^-2 - n_o2^-2), of the same models. The helper stops brentq at
    # 1e-12 rad + 4 eps theta, and Delta k's rounding (SEP 8 section 5.4's sigma,
    # 64 eps sum max(1, eps_max) omega_r / c) shifts the zero by sigma / slope.
    n_o1 = float(np.real(ordinary.index(np.array(omega))))
    n_o2 = float(np.real(ordinary.index(np.array(2.0 * omega))))
    n_e2 = float(np.real(extraordinary.index(np.array(2.0 * omega))))
    closed = math.asin(math.sqrt((n_o1**-2 - n_o2**-2) / (n_e2**-2 - n_o2**-2)))
    sigma = (
        64.0
        * EPS
        * sum(
            max(1.0, float(np.max(medium.principal_permittivity(np.array(w))))) * w / C
            for w in (omega, omega, 2.0 * omega)
        )
    )
    tolerance = 1e-12 + 4.0 * EPS * closed + sigma / abs(match.mismatch_slope)
    assert abs(match.theta - closed) <= tolerance
    assert report.phase_matching_phi == 0.0
    assert "crossing at theta" in str(report)
    assert "from principal axis 3, phi 0 rad (0 deg)" in " ".join(str(report).split())


def test_report_phase_matching_of_root_order_branches():
    # SEP 8 section 5.4 with root-order branches and phi given, on a type I crystal
    # whose indices are linear in omega through (n_o, n_e) = (1.66, 1.55) at omega
    # and (1.69, 1.57) at 2 omega: the closed form of the index ellipsoid,
    # sin^2 theta = (n_o1^-2 - n_o2^-2) / (n_e2^-2 - n_o2^-2), to brentq's stop
    # (1e-12 rad + 4 eps theta) and sigma / slope as in the BBO case. An interval
    # holding no zero gives none, and prints so.
    omega = 2.0 * math.pi * C / 1030e-9

    def index(at_omega, at_harmonic):
        return polynomial_index((at_omega, (at_harmonic - at_omega) / omega), omega)

    medium = uniaxial_medium(index(1.66, 1.69), index(1.55, 1.57))
    simulation = _build(
        PlaneWaveGrid(), medium, ORIENTATION, CrystalLaunch.ordinary(_pulse())
    )
    keywords: dict[str, object] = {
        "omega_pair": (omega, omega),
        "branches": (0, 0, 1),
        "interval": (0.2, 1.4),
        "phi": 0.0,
        "tangential_fraction": 0.1,  # a test value: SEP 8 Appendix E sets none
        "n_scan": 16,
    }
    assert simulation.crystal_report().phase_matching is None
    report = simulation.crystal_report(phase_matching=keywords)
    # The helper over the run's length with the caller's keywords, unchanged.
    expected = crystal_phase_matching(medium, length=LENGTH, **keywords)  # pyright: ignore[reportArgumentType]
    assert report.phase_matching == expected
    assert report.phase_matching is not None
    (match,) = report.phase_matching
    closed = math.asin(math.sqrt((1.66**-2 - 1.69**-2) / (1.57**-2 - 1.69**-2)))
    sigma = 64.0 * EPS * (1.66**2 * 2.0 * omega + 1.69**2 * 2.0 * omega) / C
    tolerance = 1e-12 + 4.0 * EPS * closed + sigma / abs(match.mismatch_slope)
    assert abs(match.theta - closed) <= tolerance
    assert "branches (0, 0, 1)" in str(report)
    assert report.phase_matching_phi == 0.0
    flat = " ".join(str(report).split())
    assert "from principal axis 3, phi 0 rad (0 deg)" in flat
    assert simulation.crystal_report().phase_matching_phi is None
    # The run's length sets the tangential tolerance, 0.1 pi / L = 3.1e3 rad/m: an
    # interval ending where |Delta k| is about 2.3e3 rad/m short of the zero has an
    # endpoint at this length, and would have none at twice it (1.6e3 rad/m).
    end = closed - 2.3e3 / abs(match.mismatch_slope)
    shorter = {**keywords, "interval": (0.2, end)}
    short = simulation.crystal_report(phase_matching=shorter)
    assert short.phase_matching is not None
    (endpoint,) = short.phase_matching
    assert endpoint.kind == "endpoint" and endpoint.theta == end
    none = simulation.crystal_report(
        phase_matching={**keywords, "interval": (1.0, 1.4)}
    )
    assert none.phase_matching == ()
    assert "none in the interval at phi 0 rad (0 deg)" in " ".join(str(none).split())


@pytest.mark.parametrize(
    ("change", "drop", "match"),
    [
        ({"length": 1e-3}, (), r"got 'length' \(the length is the run's grid.length\)"),
        ({"medium": MEDIUM}, (), r"got 'medium'$"),
        ({}, ("n_scan", "interval"), r"phase_matching needs interval, n_scan:"),
    ],
)
def test_report_phase_matching_refuses_a_keyword_by_name(change, drop, match):
    simulation = _build(
        PlaneWaveGrid(), MEDIUM, ORIENTATION, CrystalLaunch.ordinary(_pulse())
    )
    omega = 2.0 * math.pi * C / 1030e-9
    keywords: dict[str, object] = {
        "omega_pair": (omega, omega),
        "branches": (0, 0, 1),
        "interval": (0.3, 0.7),
        "tangential_fraction": 0.1,
        "n_scan": 16,
    }
    keywords.update(change)
    keywords = {key: value for key, value in keywords.items() if key not in drop}
    with pytest.raises(DriverError, match=match):
        simulation.crystal_report(phase_matching=keywords)


# --- display and the construction log --------------------------------------------


def test_report_shown_at_construction(caplog):
    # A summary is logged once at construction, at INFO: the feedback estimate, the
    # cone and the least clearance, the numbers the report gives.
    with caplog.at_level(logging.INFO, logger=crystal_route.__name__):
        simulation = _line()
    lines = [
        record.getMessage()
        for record in caplog.records
        if record.name == crystal_route.__name__ and record.levelno == logging.INFO
    ]
    assert len(lines) == 1
    report = simulation.crystal_report()
    assert report.feedback_index is not None
    (message,) = lines
    assert f"{report.feedback_index[0]:.4g}, {report.feedback_index[1]:.4g} m^2/W" in (
        message
    )
    assert "longitudinal feedback plus backward-harmonic cascade" in message
    assert "not an error bar" in message
    assert f"degeneracy cone {report.cone.cone:.4g} rad" in message
    assert f"clearance {report.cone.axes[0][3]:.4g} rad" in message


def test_report_text_states_each_reading_beside_its_threshold():
    # The block gives every reading with its unit, angles in rad and degrees, and
    # each threshold as stated; the repr is one line.
    report = _line().crystal_report()
    text = str(report)
    assert "\n" not in repr(report)
    assert repr(report).startswith("CrystalReport(feedback index ")
    rows = {
        "feedback index": "m^2/W (slow, fast) at 1.03 um",
        "degeneracy cone": "0.1339 rad (7.67 deg)",
        "optic axis 1": "clearance 0.2161 rad (12.38 deg) after angular_margin 0.05 rad"
        " (stated)",
        "branch reach": "least forward index at normal incidence 1.6418",
        "to clear": "already clear by 0.2161 rad (12.38 deg); each alone would clear "
        "the nearest axis: cutoff_fraction above 1.55936, or a spacing above "
        "3.649 um in x",
        "gauge": "at sign_bound 0.5 (stated)",
        "birefringence": "birefringence_tolerance 0.0001 (stated)",
        "admitted": "100 % of the active band's samples",
        "launch": f"launch: removed share {report.launch_removed_share:.4g} of the "
        f"band's norm, launch budget in force {BUDGET:.4g}; rescaled to the requested "
        f"energy; 2 x 2 condition number 1 run length 100 um launch member 0:",
        "phase matching": "not requested",
    }
    flat = " ".join(text.split())
    for key, value in rows.items():
        assert f"{key}:" in text
        assert " ".join(value.split()) in flat, key
    assert "cutoff_fraction 0.05 (stated)" in flat
    # Nothing is said of an entrance or a sampled field the run does not have.
    assert "entrance:" not in flat
    assert "sample" not in flat[flat.index("launch:") : flat.index("phase matching:")]
    # The remedies' other forms: none for an axis within the margin of z; a spacing
    # alone when no cutoff fraction is usable; none on a grid without an axis.
    within = cone_report(
        MEDIUM,
        CrystalOrientation.from_wave_normal(0.02, 0.0),
        GRID,
        LINE,
        thresholds=TEST_THRESHOLDS,
    )
    withheld = dataclasses.replace(report.cone, cutoff_to_clear=None)
    for cone, words in (
        (within, "the axis lies within the margin of z"),
        (withheld, "no cutoff_fraction below the least forward index"),
    ):
        assert words in " ".join(str(dataclasses.replace(report, cone=cone)).split())
    plane = cone_report(
        MEDIUM, ORIENTATION, GRID, PlaneWaveGrid(), thresholds=TEST_THRESHOLDS
    )
    words = "no spacing (the grid has no transverse axis)"
    assert words in " ".join(str(dataclasses.replace(report, cone=plane)).split())
    # An axis inside the cone and margin: the remedies are a demand.
    inside = dataclasses.replace(
        report.cone,
        axes=tuple((d, a, o, -0.01) for d, a, o, _ in report.cone.axes),
    )
    demand = " ".join(str(dataclasses.replace(report, cone=inside)).split())
    assert "to clear: cutoff_fraction above 1.55936, or a spacing above" in demand
    assert "already clear" not in demand
    # The plane wave's one column is at q = 0: no reach and nothing to clear.
    assert report.kind == "line crystal"
    assert "the line crystal run's construction" in text
    flat_plane = " ".join(str(_zxx().crystal_report()).split())
    assert "plane-wave crystal run's construction" in flat_plane
    assert "branch reach:" not in flat_plane
    assert "to clear:" not in flat_plane


def test_report_is_a_frozen_dataclass():
    report = _line().crystal_report()
    assert isinstance(report, CrystalReport)
    with pytest.raises(dataclasses.FrozenInstanceError):
        report.admitted_share = 0.0  # pyright: ignore[reportAttributeAccessIssue]


def test_report_states_the_memory_bound_and_the_limit(monkeypatch):
    # One row: the lower bound on what the run holds (construction_memory's bound
    # for the run's backend and integrator, numpy_ref under DOPRI5: 625 B per sample
    # and its pass's node buffers at the line's chunk of 64 nodes, 7.92 MiB on the
    # 64-column line) and the machine's limit, patched to a value of the test (3 GiB
    # + 5 MiB, so that it prints as "3 GiB" and not as the bound).
    given = 3 * 2**30 + 5 * 2**20
    monkeypatch.setattr(memory_route, "_memory_limit", lambda: given)
    report = _line().crystal_report()
    memory = construction_memory(
        n_columns=64,
        n_omega=GRID.n_omega,
        integrator=RungeKutta(),
        n_t=GRID.n_t,
        n_to=GRID.n_to,
        node_chunk=64,
    )
    signals = 64 * 12 * 8 * GRID.n_to
    assert report.memory == memory.bound == 625 * 64 * GRID.n_omega + signals
    assert report.memory_limit == given
    text = " ".join(str(report).split())
    row = re.search(r"memory: holds at least (\S+ \S+) \(limit (\S+ \S+)\)", text)
    assert row is not None, text
    assert row.group(1) == "7.92 MiB"
    assert row.group(2) == memory_size(given) == "3 GiB"
    assert report.memory_device_march is None


@pytest.mark.parametrize(
    ("change", "line"),
    [
        (
            {},
            "output: 2 of 2 saved planes keep their field, counted when the run "
            "starts: an in-memory output holds them all, 64 B per sample (516 KiB), "
            "8.42 MiB with the bound; a file or callback output one at a time, 32 B "
            "per sample (258 KiB), 8.17 MiB",
        ),
        (
            {
                "n_save": 3,
                "save_planes": None,
                "fields": "planes",
                "field_planes": (-1,),
            },
            "output: 1 of 3 saved planes keeps its field, counted when the run "
            "starts: an in-memory output holds it, 32 B per sample (258 KiB), "
            "8.17 MiB with the bound; a file or callback output one at a time, 32 B "
            "per sample (258 KiB), 8.17 MiB",
        ),
        (
            {"fields": "none"},
            "output: 0 of 2 saved planes keep their field: the output holds none",
        ),
    ],
    ids=["all", "planes", "none"],
)
def test_report_states_the_fields_the_output_holds(change, line):
    # Beside the bound, one row for the output's fields, which construction does not
    # count and the start of the run does: how many of the saved planes keep their
    # field, what an in-memory output holds of them (all, to the end of the run) and
    # what a file or callback output holds (one plane at a time), 32 B per sample a
    # plane, each with the bound.
    simulation = _line()
    simulation.settings = dataclasses.replace(simulation.settings, **change)
    report = simulation.crystal_report()
    plane = 32 * 64 * GRID.n_omega
    kept = {"n_save": 2, "fields": "all", **change}
    planes = kept["n_save"]
    held = {"all": planes, "planes": 1, "none": 0}[kept["fields"]]
    assert (report.saved_planes, report.kept_planes) == (planes, held)
    assert report.memory_kept_fields == held * plane
    text = " ".join(str(report).split())
    assert line in text, text


def test_report_states_a_field_retention_the_run_will_refuse():
    # A field plane outside the run is admitted at construction and refused when the
    # run starts, by the driver's rule; the report does not raise, and says so.
    simulation = _line()
    simulation.settings = dataclasses.replace(
        simulation.settings, fields="planes", field_planes=(7,)
    )
    report = simulation.crystal_report()
    assert report.saved_planes == 2
    assert report.kept_planes is None
    text = " ".join(str(report).split())
    refusal = "field plane 7 is outside a run of 2 saved planes"
    assert f"output: 2 saved planes; the run refuses its fields: {refusal}" in text
    with pytest.raises(DriverError, match=refusal):
        simulation.run()


def test_on_a_host_build_a_native_report_names_no_device_march(monkeypatch):
    simulation = _line()
    monkeypatch.setattr(memory_route, "_device_build", lambda name: False)
    simulation.settings = dataclasses.replace(simulation.settings, backend="native")
    assert simulation.crystal_report().memory_device_march is None


_LOW_STORAGE = "low-storage march"
"""The device check's name of the low-storage march."""


@pytest.mark.parametrize(
    ("integrator", "mode", "march"),
    [
        (LowStorageRungeKutta(), "auto", f"{_LOW_STORAGE} with no propagator table"),
        (LowStorageRungeKutta(), "tabulate", f"{_LOW_STORAGE} with a propagator table"),
        (RungeKutta(), "auto", "Runge-Kutta march of 7 stages"),
        (None, "auto", "Runge-Kutta march of 7 stages"),
    ],
    ids=["low-storage-auto", "low-storage-tabulate", "dopri5", "unnamed"],
)
def test_on_a_device_build_the_memory_row_names_the_march_the_device_holds(
    monkeypatch, integrator, mode, march
):
    # A device build, injected: the row's bound is the host's alone, the translated
    # rows and the record's axial wavenumbers, 289 B per sample, and the row names
    # the march the device holds in the words of the backend's device check (a
    # device recomputes the flows under "auto"; an integrator left unnamed is the
    # route's DOPRI5).
    simulation = _line()
    monkeypatch.setattr(memory_route, "_device_build", lambda name: name == "native")
    simulation.settings = dataclasses.replace(
        simulation.settings,
        backend="native",
        integrator=integrator,
        propagator_mode=mode,
    )
    report = simulation.crystal_report()
    assert report.memory_device_march == march
    host = construction_memory(
        n_columns=64, n_omega=GRID.n_omega, backend="native", device=True
    )
    assert report.memory == host.bound == 289 * 64 * GRID.n_omega
    text = " ".join(str(report).split())
    assert f"on the host; its {march} is in the device's memory, which" in text


# --- the Kerr term (section 4.10) --------------------------------------------------

KERR = 5e-22
"""A test value of chi3, m^2/V^2."""


def _kerr(chi3: float | None, *, space=None, indices=(1.66, 1.55)) -> Simulation:
    """The tilted uniaxial 1.66 / 1.55 crystal with MEDIUM's tensor and `chi3`.

    Under the Kerr term's thresholds whatever `chi3` is, so that a run with and one
    without the term differ in nothing else. `indices` may be index models instead.
    """
    pulse = _pulse()
    return _build(
        PlaneWaveGrid() if space is None else space,
        uniaxial_medium(indices[0], indices[1], MEDIUM.d, chi3=chi3),
        ORIENTATION,
        CrystalLaunch.ordinary(pulse if space is None else SpatialPulse(pulse, 60e-6)),
        thresholds=KERR_TEST_THRESHOLDS,
    )


def _uniaxial_kerr_indices(chi3: float) -> tuple[float, float]:
    """The Kerr index of the ordinary and extraordinary waves, closed form, m^2/W.

    Constant indices n_o = 1.66, n_e = 1.55, wave normal 0.4 rad from the optic
    axis. The ordinary field is transverse, |e|^2 = 1 / n_o: 3 chi3 / (4 eps0 c n_o^2).
    The extraordinary wave has the index n of 1 / n^2 = cos^2 t / n_o^2 + sin^2 t /
    n_e^2 and its field is tilted from the transverse plane by the walk-off rho,
    tan rho = (n^2 / 2) sin 2t |1 / n_e^2 - 1 / n_o^2|; its equal-flux field has
    |e|^2 = 1 / (n cos^2 rho), so the index is 3 chi3 / (4 eps0 c n^2 cos^4 rho).
    """
    n_o, n_e, theta = 1.66, 1.55, 0.4
    n, rho = uniaxial_walk_off(theta, n_o, n_e)
    transverse = 3.0 * chi3 / (4.0 * EPS0 * C)
    return transverse / n_o**2, transverse / (n**2 * math.cos(rho) ** 4)


@pytest.mark.parametrize("chi3", [KERR, -KERR])
def test_report_kerr_index_against_the_closed_form_of_each_branch(chi3):
    # The ordinary branch (index 1.66) is the slow one. The report's index of each
    # branch equals the closed form from the medium's indices and the orientation,
    # not from the run's tables; a negative chi3 gives a negative index.
    report = _kerr(chi3).crystal_report()
    assert report.kerr_chi3 == chi3
    assert report.kerr_source == "a test chi3"
    assert report.kerr_index is not None
    ordinary, extraordinary = _uniaxial_kerr_indices(chi3)
    # Rounding, relative: the branch solve and the closed form each carry a few tens
    # of operations on O(1) numbers; gamma(64) = 7.1e-15 bounds both (measured
    # 2.2e-16 and 3.3e-16).
    for got, expected in zip(report.kerr_index, (ordinary, extraordinary), strict=True):
        assert_within(got, expected, gamma(64))
        assert math.copysign(1.0, got) == math.copysign(1.0, chi3)
    # The extraordinary branch's exceeds the transverse value at its own index by
    # 1 / cos^4 rho (5.3e-3 here), the note the report prints.
    n = (math.cos(0.4) ** 2 / 1.66**2 + math.sin(0.4) ** 2 / 1.55**2) ** -0.5
    transverse = kerr_index_transverse(chi3, index=n)
    assert report.kerr_index[1] / transverse - 1.0 > 5e-3


def _normal_incidence_kerr_indices(
    medium, orientation: CrystalOrientation, chi3: float
) -> list[tuple[float, float]]:
    """Each forward wave's phase index and Kerr index at ``q = 0``, slowest first.

    Solved here from the medium's laboratory permittivity alone: for the wave normal
    ``z``, ``D`` is transverse and ``P eps^-1 P D = D / n^2`` (``P`` the projector
    off ``z``); the field is ``E = eps^-1 D``, scaled to equal flux, whose axial
    Poynting flux ``(n / (2 mu0 c)) (|E|^2 - E_z^2)`` is ``eps0 c / 2``, that is
    ``|E_perp|^2 = 1 / n``. The Kerr index is ``3 chi3 |e|^4 / (4 eps0 c)``.
    """
    omega = np.array([2.0 * math.pi * C / GRID.reference_wavelength])
    epsilon = np.real(medium.permittivity_lab(omega, orientation)[0])
    inverse = np.linalg.inv(epsilon)
    project = np.diag([1.0, 1.0, 0.0])
    values, vectors = np.linalg.eigh(project @ inverse @ project)
    waves = []
    for value, d in zip(values, vectors.T, strict=True):
        if value < 1e-12:  # the longitudinal null of the projector
            continue
        index = value**-0.5
        field = inverse @ d
        field *= (1.0 / (index * float(field[0] ** 2 + field[1] ** 2))) ** 0.5
        size = float(field @ field)
        waves.append((index, 3.0 * chi3 * size**2 / (4.0 * EPS0 * C)))
    return sorted(waves, reverse=True)


@pytest.mark.parametrize("chi3", [KERR, -KERR])
def test_report_kerr_index_of_a_biaxial_crystal_off_its_principal_planes(chi3):
    # A biaxial crystal (1.5, 1.6, 1.7) turned off every principal plane, so that
    # both waves' fields have a longitudinal part: the report's (slow, fast) indices
    # are those of the waves of larger and smaller phase index, each the model's
    # index of its own equal-flux field, solved here without the route's branches.
    # Rounding, relative: an eigensolve and a few tens of operations on each side;
    # gamma(64) = 7.1e-15 bounds both (measured 6.7e-16 on each branch). The two
    # indices differ by 9.2 %, and lie 0.38 % and 1.8 % above the transverse n2.
    medium = biaxial_medium(1.5, 1.6, 1.7, MEDIUM.d, chi3=chi3)
    orientation = CrystalOrientation.from_wave_normal(0.6, 0.4, 0.3)
    report = _build(
        PlaneWaveGrid(),
        medium,
        orientation,
        CrystalLaunch.slow(_pulse()),
        thresholds=KERR_TEST_THRESHOLDS,
    ).crystal_report()
    assert report.kerr_index is not None
    (slow_n, slow), (fast_n, fast) = _normal_incidence_kerr_indices(
        medium, orientation, chi3
    )
    assert slow_n > fast_n
    assert report.kerr_index[0] == pytest.approx(slow, rel=gamma(64))
    assert report.kerr_index[1] == pytest.approx(fast, rel=gamma(64))
    # Not vacuous: the two waves' indices differ, and neither is transverse.
    assert abs(slow / fast - 1.0) > 1e-2
    for index, value in ((slow_n, slow), (fast_n, fast)):
        assert abs(value / kerr_index_transverse(chi3, index=index) - 1.0) > 1e-6


def test_report_kerr_index_is_taken_at_the_reference_wavelength():
    # Dispersive indices, 1.66 and 1.55 at the grid's reference frequency and rising
    # by 0.04 per reference frequency on both axes (the birefringence stays 0.11, no
    # crossing): the report's index equals the closed form of the constant crystal
    # only where it reads the indices at the reference wavelength. At 2 omega the
    # indices are 1.70 and 1.59, which would move both indices by about 5 %.
    reference = 2.0 * math.pi * C / GRID.reference_wavelength
    models = tuple(
        polynomial_index((n, 0.04 / reference), reference) for n in (1.66, 1.55)
    )
    report = _kerr(KERR, indices=models).crystal_report()
    assert report.kerr_index is not None
    # Rounding, relative, as for the constant crystal (gamma(64)).
    for got, expected in zip(
        report.kerr_index, _uniaxial_kerr_indices(KERR), strict=True
    ):
        assert_within(got, expected, gamma(64))


def test_report_prints_every_sentence_of_the_kerr_term_whole():
    report = _kerr(-KERR).crystal_report()
    printed = " ".join(str(report).split())
    assert report.kerr_index is not None
    assert "..." not in printed
    slow, fast = report.kerr_index
    for words in (
        "Kerr term: isotropic instantaneous Kerr term, an approximation to the "
        "crystal's anisotropic third-order response.",
        "chi3 -5e-22 m^2/V^2 (a test chi3).",
        f"Kerr index: {slow:.4g}, {fast:.4g} m^2/W (slow, fast) at 1.03 um and normal "
        "incidence: the index the model applies to each forward branch.",
        "It equals 3 chi3 / (4 eps0 c n^2) when the field is transverse to the wave "
        "vector.",
        "On an extraordinary branch it is larger by 1 / cos^4 rho (rho the walk-off).",
        "This index is part of the model; the feedback index beside it estimates what "
        "the forward model omits.",
    ):
        assert words in printed, words
    assert f"{slow:.4g}".startswith("-")


@pytest.mark.parametrize(
    "space",
    [
        pytest.param(None, id="plane_wave"),
        # Three line constructions take about 0.8 s, near the fast tier's limit.
        pytest.param(LINE, id="line", marks=pytest.mark.medium),
    ],
)
def test_report_without_a_kerr_term_has_no_kerr_lines(monkeypatch, space):
    # chi3 None and 0.0: no Kerr field and no Kerr line, and the text is the Kerr
    # run's with its two Kerr rows taken out (same tensor, launch and thresholds;
    # the memory limit patched to one value).
    monkeypatch.setattr(memory_route, "_memory_limit", lambda: 3 * 2**30)
    texts = {}
    for chi3 in (None, 0.0, KERR):
        report = _kerr(chi3, space=space).crystal_report()
        if chi3 != KERR:
            assert report.kerr_chi3 is None
            assert report.kerr_source is None
            assert report.kerr_index is None
            assert "Kerr" not in str(report)
        texts[chi3] = str(report)
    assert texts[None] == texts[0.0]
    kept, skipping = [], False
    for row in texts[KERR].split("\n"):
        if row.startswith("  ") and not row.startswith("   "):  # a row's key line
            skipping = row.lstrip().startswith(("Kerr term:", "Kerr index:"))
        if not skipping:
            kept.append(row)
    assert len(kept) < len(texts[KERR].split("\n"))
    assert "\n".join(kept) == texts[None]
