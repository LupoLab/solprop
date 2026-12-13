# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The reference backend's crystal pass on envelope grids (SEP 8 sections 4.9, 4.10).

On an envelope grid the pass takes the envelope ``A`` of the laboratory field to the
fine time grid with the complex transforms, forms the envelope of the polarisation with
the complex cores and the tables' carrier ``c = exp(+i omega0 t)`` (kernel convention),
and projects it as on a field grid. Its references here:

- **the field pass on a twin grid.** A field grid and an envelope grid on one window
  share the absolute lattice; with the carrier on bin ``m`` a field state ``S_f`` is
  the envelope state ``S_e[j] = 2 (n_te / n_tf) (-1)^m S_f[m + j]``
  (``envelope_grids.state_map``), and the in-band source obeys the same map: the
  field pass, with the real cores, is the real-field oracle of the envelope pass;
- **a spectral roll.** Multiplying a signal of ``n_to`` samples on the centred axis
  by the carrier of bin ``m`` shifts its spectrum by ``m`` bins with the sign
  ``(-1)^m``; the oracle forms the envelope products without the carrier and rolls
  their spectra. The sign is invisible at even ``m``, so the cases use ``m = 49``.

The two twin pairs: the 400 to 1000 nm band (absolute bins 20 to 105), on which the
Kerr term's groups at ``+/- 2 omega0`` reach the band and are formed, and the 700 to
900 nm band (bins 22 to 59, ``3 l > h``), on which the assembly sets
``kerr_harmonics`` false and the pass skips them. That switch conserves energy on its
own, so no energy identity can see it applied wrongly: the twin parity and the
unprojected polarisation do.
"""

import dataclasses
import functools
import math

import numpy as np
import pytest

from backends.crystal_cases import (
    ENVELOPE_FRAME,
    KERR_TEST_THRESHOLDS,
    LENGTH,
    ORIENTATION,
    crystal_space,
    kerr_medium,
    kerr_tables,
    make_crystal_problem,
    make_envelope_crystal_problem,
)
from bounds import fft_bound, step_budget
from envelope_grids import active_bins, state_map, twin_envelope_grid
from solprop.backends.numpy_ref import crystal_pass as crystal_pass_module
from solprop.backends.numpy_ref.crystal_pass import CrystalPass
from solprop.backends.numpy_ref.passes.transforms import to_frequency, to_time
from solprop.boundaries import absorber
from solprop.constants import EPS0
from solprop.crystal.launch import CrystalLaunch
from solprop.grid import EnvelopeGrid, FieldGrid
from solprop.nonlinear.quadratic import contract_cubic, contract_quadratic
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.translate.crystal_envelope import carrier_lattice, kerr_harmonics_on_band
from solprop.translate.crystal_launch import crystal_launch_state
from solprop.translate.problem import PropagationProblem
from solprop.translate.routes import CrystalKind, crystal_tables_of

# The contracted index of each ordered pair (j, k): (xx, yy, zz, yz, xz, xy).
_VOIGT = np.array([[0, 5, 4], [5, 1, 3], [4, 3, 2]])

WIDE = FieldGrid.from_limits(LENGTH, 800e-9, (400e-9, 1000e-9), 1e-13, ffac=4.5)
"""n_t 216, n_to 432, active bins 20 to 105, both band edges off the lattice; its
twins (n_to 348) hold both temporal rules and the Kerr groups reach the band."""

NARROW = FieldGrid.from_limits(LENGTH, 800e-9, (700e-9, 900e-9), 1e-13)
"""n_t 162, n_to 324, active bins 22 to 59: 3 l > h, so the Kerr groups at
``+/- 2 omega0`` lie off the band of its twins."""

FIELDS = {"wide": WIDE, "narrow": NARROW}

TWINS = [("wide", 48), ("wide", 49), ("narrow", 44), ("narrow", 47)]
"""Each pair's carrier bins, one even and one odd: on the narrow band bin 48 puts a
band edge on a lattice bin of the twin, so 44 and 47 are taken there."""

CHI3 = 1e-21
"""A Kerr coefficient, m^2/V^2, a test value: on the wide band the Kerr source in band
is 0.64 (plane wave) and 0.23 (line) of the quadratic one, so that neither hides the
other where both act."""

TERMS = {
    "chi2": {"chi3": None},
    "kerr": {"chi3": CHI3, "quadratic": False},
    "both": {"chi3": CHI3},
}
"""The medium of each case: the χ⁽²⁾ tensor alone, the Kerr term alone, both."""


WAVELENGTHS = {"wide": 1100e-9, "narrow": 800e-9}
"""Each pair's pulse wavelength. On the wide band a pulse at 800 nm (bin 50) puts its
third harmonic above the band and its doubly conjugated group below zero: the groups'
share of the in-band source is 1.9e-10, too little for a test to see them formed or
skipped. At 1100 nm (bin 36) the third harmonic lands in the band, where the groups
change the Kerr source by 0.94 of its largest value. (At 1250 nm its spectrum, cut at
the band's lower edge, rings into the temporal collar, where the window's product
aliases differently on the two grids: 4e-13 of the scale, not a rounding.)"""


def _pulse(wavelength: float, energy: float) -> GaussianPulse:
    # A delay, a constant phase and a chirp: a conjugated or sign-dropped carrier
    # cannot hide behind a real, symmetric spectrum (a zero phase hides a conjugate).
    return GaussianPulse(
        wavelength=wavelength,
        fwhm=10e-15,
        energy=energy,
        t0=3e-15,
        phases=(0.7, 0, 2e-29),
    )


@functools.cache
def _field_state(field: str, kind: CrystalKind) -> np.ndarray:
    """A 10 fs pulse on the ordinary branch of the field grid, read-only.

    At the pair's wavelength (:data:`WAVELENGTHS`); 20 J/m^2 on the plane wave,
    0.4 mJ/m on the line with a 75 um waist; the line's launch puts 4.8e-3 of its
    norm outside the product box, which the budget admits.
    """
    pulse = functools.partial(_pulse, WAVELENGTHS[field])
    beam = pulse(20.0) if kind == "plane_wave" else SpatialPulse(pulse(4e-4), 75e-6)
    state = crystal_launch_state(
        CrystalLaunch.ordinary(beam),
        FIELDS[field],
        crystal_space(kind),
        kerr_medium(CHI3),
        ORIENTATION,
        frame=ENVELOPE_FRAME,
        thresholds=KERR_TEST_THRESHOLDS,
        launch_budget=1e-2,
    )[0].state
    state.setflags(write=False)
    return state


@functools.cache
def _field_problem(field: str, kind: CrystalKind, terms: str) -> PropagationProblem:
    grid = FIELDS[field]
    return make_envelope_crystal_problem(
        kind, grid, _field_state(field, kind), **TERMS[terms]
    ).problem


@functools.cache
def _twin(field: str, m: int) -> EnvelopeGrid:
    return twin_envelope_grid(FIELDS[field], m=m)


@functools.cache
def _envelope_problem(
    field: str, m: int, kind: CrystalKind, terms: str
) -> PropagationProblem:
    """The twin's problem, assembled with the mapped launch, as a run builds it.

    Qualified: the carrier on the lattice, the twin's collars the field grid's (at
    least 0.1 of the window on each side), and the grid's default temporal absorber,
    on 40 steps, inside the collar's stability limit (2.6e-6 m). The pass's stage
    source does not read the absorber; its own term is not tested here.
    """
    grid = _twin(field, m)
    launch = state_map(_field_state(field, kind), FIELDS[field], grid)
    return make_envelope_crystal_problem(
        kind, grid, launch, steps=40, absorber=absorber(grid), **TERMS[terms]
    ).problem


def _tables(problem: PropagationProblem):
    tables = crystal_tables_of(problem.route)
    assert tables is not None
    return tables


def _with_tables(problem: PropagationProblem, **changes: object) -> PropagationProblem:
    tables = dataclasses.replace(_tables(problem), **changes)
    route = dataclasses.replace(problem.route, tables=tables)
    return dataclasses.replace(problem, route=route)


def _evaluate(problem: PropagationProblem, state: np.ndarray, chunk: int = 4):
    """The pass's stage derivative with no window, propagator or absorber."""
    prefactor = problem.responses.prefactor_constant
    assert prefactor is not None
    return CrystalPass(problem, node_chunk=chunk).evaluate(
        state,
        prefactor,
        problem.grids.omega_window,
        np.ones(state.shape, complex),
    )


def _absolute(grid: EnvelopeGrid) -> np.ndarray:
    """Each coarse bin's absolute lattice bin, ``m`` plus its offset."""
    offsets = np.rint((grid.omega - grid.omega0) / grid.d_omega).astype(np.int64)
    return carrier_lattice(grid).bin + offsets


def _one_evaluation(field_grid: FieldGrid) -> float:
    """The rounding budget of one evaluation, relative (SEP 8 section 7, V-P1).

    Four transforms of the field grid's ``n_to`` samples, each ``fft_bound`` =
    ``1024 ceil(log2 n_to)`` unit roundoffs, and 200 EPS (400 u) for the contraction,
    the maps and the projection: ``step_budget(2 (4 512 ceil(log2 n_to) + 200), 1)``,
    4.1e-12 for ``n_to`` = 324 or 432.
    """
    operations = 2 * (4 * 512 * math.ceil(math.log2(field_grid.n_to)) + 200)
    return step_budget(operations, 1)


@pytest.mark.parametrize("terms", ["chi2", "kerr", "both"])
@pytest.mark.parametrize("kind", ["plane_wave", "line"])
@pytest.mark.parametrize(("field", "m"), TWINS)
def test_envelope_pass_matches_the_field_pass_on_a_twin_grid(field, m, kind, terms):
    # SEP 8 section 4.9: the envelope pass is the positive-frequency part of the real
    # field's response, shifted by the carrier. Its in-band source on the mapped state
    # is the field pass's (the real cores, the real-field oracle) carried by the map,
    # to rounding, for an even and an odd carrier bin, with the Kerr groups formed
    # (wide band) and skipped (narrow band, 3 l > h). Outside the active band it is
    # zero exactly, although the envelope cores hold content of order one at and
    # below the zero frequency there (test below).
    field_grid = FIELDS[field]
    grid = _twin(field, m)
    problem_f = _field_problem(field, kind, terms)
    problem_e = _envelope_problem(field, m, kind, terms)
    tables_f, tables_e = _tables(problem_f), _tables(problem_e)
    # Premises: one band; one field map at the shared bins (the tables are built from
    # the absolute frequency on either grid); the carrier on bin m; the Kerr groups
    # formed exactly where they can reach the band.
    active = grid.active_mask
    bins = _absolute(grid)
    assert np.array_equal(active_bins(grid), active_bins(field_grid))
    assert carrier_lattice(grid).bin == m and carrier_lattice(grid).on_lattice
    shared_f = tables_f.field_map[..., bins[active]]
    shared_e = tables_e.field_map[..., active]
    assert np.max(np.abs(shared_e - shared_f)) <= 1e-12 * np.max(np.abs(shared_f))
    assert tables_e.chi3 == tables_f.chi3
    harmonics = kerr_harmonics_on_band(carrier_lattice(grid))
    assert tables_e.kerr_harmonics is (harmonics or tables_e.chi3 == 0.0)
    assert harmonics is (field == "wide")

    state_f = _field_state(field, kind)
    state_e = state_map(state_f, field_grid, grid)
    found = _evaluate(problem_e, state_e)
    expected = state_map(_evaluate(problem_f, state_f), field_grid, grid)
    # Nothing outside the active band (the field map and the prefactor are zero
    # there), whatever the cores left at and below zero frequency.
    assert not np.any(found[..., ~active])
    # The scale of the rounding is that of the transformed polarisation, before the
    # mask removes what lies out of band: on the narrow band the quadratic source in
    # band is a difference-frequency tail, 4e-7 of the second harmonic beside it.
    polarisation = CrystalPass(problem_f, node_chunk=4).polarisation(state_f)
    prefactor_f = problem_f.responses.prefactor_constant
    assert prefactor_f is not None
    scale = (
        np.max(np.abs(polarisation))
        * np.max(np.abs(prefactor_f))
        * np.max(np.abs(tables_f.field_map))
    )
    bound = _one_evaluation(field_grid) * scale
    reference = np.max(np.abs(expected[..., active]))
    # The effect is far above the tolerance: measured 9.4e4 times it on the narrow
    # band's quadratic case, 1.2e10 or more elsewhere.
    assert reference > 1e4 * bound, (reference, bound)
    # Measured 0.8e-16 to 4.7e-16 of the scale on the wide band, and on the narrow
    # one 1.6e-16 to 3.8e-16 for the Kerr term alone but 3.4e-15 (m = 44) and 4.3e-14
    # (m = 47) with the quadratic products: the temporal window's product with the
    # second harmonic aliases differently on 192 or 156 samples than on 324 (with the
    # window set to one, 3.5e-17), not a rounding, 96 times below the bound.
    error = float(np.max(np.abs(found[..., active] - expected[..., active])))
    assert error <= bound, (error / scale, bound / scale)


def test_envelope_pass_projects_nothing_outside_the_active_band():
    # The envelope cores return 2 P c* less only the one group at strictly negative
    # frequencies, so the unprojected polarisation holds content of order one at the
    # zero frequency and below it, inside the twin's coarse window (absolute bins -9
    # to 106 at m = 49). The projection removes it: nothing outside the active band,
    # exactly.
    field, m, kind = "wide", 49, "plane_wave"
    grid = _twin(field, m)
    problem = _envelope_problem(field, m, kind, "both")
    state = state_map(_field_state(field, kind), FIELDS[field], grid)
    crystal_pass = CrystalPass(problem, node_chunk=1)
    polarisation = crystal_pass.polarisation(state)
    bins = _absolute(grid)
    at_or_below_zero = bins <= 0
    assert np.any(bins == 0)
    largest = np.max(np.abs(polarisation))
    # Premise: the largest value is at bin 0 (the optical rectification), and 0.97
    # of it lies below.
    assert np.max(np.abs(polarisation[..., bins == 0])) > 1e-2 * largest
    assert np.max(np.abs(polarisation[..., bins < 0])) > 1e-2 * largest
    projected = crystal_pass.project(polarisation)
    assert not np.any(projected[..., ~grid.active_mask])
    assert not np.any(projected[..., at_or_below_zero])
    assert np.any(projected[..., grid.active_mask])


def _roll_oracle(problem: PropagationProblem, grid: EnvelopeGrid, state, m: int):
    """The windowed quadratic polarisation's coarse spectrum by rolls, and its parts.

    The envelope's fine spectrum is placed at each coarse bin's offset modulo n_to,
    read from the frequencies (not the crop index), times n_to / n_t; the products
    are formed with the full tensor and no carrier; then
    ``fft(w Q c) = (-1)^m roll(fft(w Q), m)`` and ``fft(w Q_s c*) = (-1)^m roll(fft(w
    Q_s), -m)``. Plane wave only: no transverse transform.
    """
    tables = _tables(problem)
    n_to, n_t = grid.n_to, grid.n_t
    tensor = tables.d_lab[:, _VOIGT]
    spectrum = np.einsum("ckjb,cjb->ckb", tables.field_map, state)
    offsets = np.rint((grid.omega - grid.omega0) / grid.d_omega).astype(np.int64)
    fine = np.zeros((*spectrum.shape[:-1], n_to), complex)
    fine[..., offsets % n_to] = spectrum * (n_to / n_t)
    envelope = np.fft.ifft(fine, axis=-1)
    window = problem.grids.t_window_fine
    sum_frequency = EPS0 * np.einsum("ijk,cjt,ckt->cit", tensor, envelope, envelope)
    mixed = np.einsum("ijk,cjt,ckt->cit", tensor, envelope, np.conj(envelope))
    difference = 2.0 * EPS0 * np.real(mixed)
    sign = (-1.0) ** m
    parts = (
        sign * np.roll(np.fft.fft(window * sum_frequency, axis=-1), m, axis=-1),
        sign * np.roll(np.fft.fft(window * difference, axis=-1), -m, axis=-1),
    )
    return [part[..., offsets % n_to].transpose(1, 0, 2) for part in parts]


@pytest.mark.parametrize("m", [48, 49])
def test_envelope_pass_carrier_by_roll_oracle(m):
    # SEP 8 section 4.9: the sum-frequency term 0.5 Q(A, A) c and the difference term
    # Q_s(A, A*) c*, each windowed, are the rolls by +m and -m of their spectra with
    # the sign (-1)^m. The pass forms them by multiplying with the tables' carrier,
    # built from integers; the oracle forms no carrier. A carrier without (-1)^m,
    # conjugated, or a term on the other carrier fails at m = 49.
    field, kind = "wide", "plane_wave"
    grid = _twin(field, m)
    problem = _envelope_problem(field, m, kind, "chi2")
    state = state_map(_field_state(field, kind), FIELDS[field], grid)
    found = CrystalPass(problem, node_chunk=1).polarisation(state)
    sum_part, difference_part = _roll_oracle(problem, grid, state, m)
    expected = sum_part + difference_part
    largest = float(np.max(np.abs(expected)))
    bound = fft_bound(grid.n_to) * largest
    # Premise: each part is far above the bound, so that either one missing, or
    # carried on the wrong side, fails (measured 0.47 and 1.0 of the largest value).
    for part in (sum_part, difference_part):
        assert float(np.max(np.abs(part))) > 1e6 * bound
    # Measured 3.4e-16 (m = 48) and 3.1e-16 (m = 49) of the largest value, against
    # fft_bound(348) = 1.0e-12; without the sign (-1)^m, 2.0 at m = 49.
    error = float(np.max(np.abs(found - expected)))
    assert error <= bound, error / largest


@pytest.mark.parametrize("m", [44, 47])
def test_envelope_pass_skips_harmonics_when_told(m, monkeypatch):
    # SEP 8 section 4.10: on the narrow twin (3 l > h) the assembly sets
    # kerr_harmonics False, the pass hands it to the Kerr core, and the result
    # equals the full cubic's: the groups it skips lie off the band. On the wide twin
    # (3 l <= h) the same flag, which the problem's check refuses there, would change
    # the in-band result by order one: the pass does not ignore it.
    field, kind = "narrow", "plane_wave"
    grid = _twin(field, m)
    lattice = carrier_lattice(grid)
    assert 3 * round(lattice.lowest) > round(lattice.highest)  # 3 x 22 > 59
    problem = _envelope_problem(field, m, kind, "both")
    assert _tables(problem).kerr_harmonics is False
    state = state_map(_field_state(field, kind), FIELDS[field], grid)
    told: list[bool] = []
    core = crystal_pass_module.contract_cubic_envelope

    def spy(*args, **kwargs):
        told.append(kwargs["harmonics"])
        return core(*args, **kwargs)

    monkeypatch.setattr(crystal_pass_module, "contract_cubic_envelope", spy)
    skipped = _evaluate(problem, state, chunk=1)
    assert told == [False]
    forced = _with_tables(problem, kerr_harmonics=True)
    full = _evaluate(forced, state, chunk=1)
    assert told == [False, True]
    # The two differ on the fine time grid, where the groups are formed with True
    # (they fall outside the coarse window, so the cropped spectra hardly see them):
    # premise that the flag changes what the core forms, measured 0.29 (m = 44) and
    # 0.32 (m = 47) of the largest value of the skipped polarisation.
    in_time = []
    for of in (problem, forced):
        crystal_pass = CrystalPass(of, node_chunk=1)
        in_time.append(
            crystal_pass._node_polarisation(  # pyright: ignore[reportPrivateUsage]
                crystal_pass._synthesise(state),  # pyright: ignore[reportPrivateUsage]
                slice(None),
            )
        )
    largest = float(np.max(np.abs(in_time[0])))
    ratio = float(np.max(np.abs(in_time[1] - in_time[0]))) / largest
    assert ratio > 1e-2
    # In band, equal: the two Kerr evaluations differ by out-of-band groups whose
    # transforms round within fft_bound of their size, of the order of the
    # polarisation; the factor 8 is slack for the three products a group carries.
    # Measured 5.3e-16 (m = 44) and 8.1e-14 (m = 47) of the largest value, the second
    # the window's product spreading the skipped groups by a few bins.
    reference = float(np.max(np.abs(full)))
    error = float(np.max(np.abs(skipped - full)))
    assert error <= 8 * fft_bound(grid.n_to) * reference, error / reference
    # On the wide twin the groups reach the band: told False, the pass leaves them
    # out, and the in-band source changes by order one (measured 0.60).
    wide = _envelope_problem("wide", 49, kind, "both")
    wide_state = state_map(_field_state("wide", kind), WIDE, _twin("wide", 49))
    assert _tables(wide).kerr_harmonics is True
    formed = _evaluate(wide, wide_state)
    dropped = _evaluate(_with_tables(wide, kerr_harmonics=False), wide_state)
    assert np.max(np.abs(dropped - formed)) > 1e-2 * np.max(np.abs(formed))


def test_field_pass_is_untouched(monkeypatch):
    # The pass on a field grid forms exactly what it formed before envelope grids
    # were admitted, to the bit: the real transforms, the pad scale, the real
    # quadratic core, the real cubic added in place, the window, the real forward
    # transform and crop, in that order. The envelope cores are never called.
    translation = make_crystal_problem("line")
    problem = dataclasses.replace(
        translation.problem,
        route=dataclasses.replace(
            translation.problem.route,
            tables=kerr_tables(_tables(translation.problem), CHI3 * 1e3),
        ),
    )
    tables = _tables(problem)
    grids = problem.grids
    assert problem.grid_kind == "field" and tables.carrier is None
    rng = np.random.default_rng(5)
    shape = translation.problem.shape
    state = 1e8 * (rng.standard_normal(shape) + 1j * rng.standard_normal(shape))
    state *= tables.admitted[:, None, :]

    def refuse(*_args, **_kwargs):
        raise AssertionError("an envelope core ran on a field grid")

    monkeypatch.setattr(crystal_pass_module, "contract_quadratic_envelope", refuse)
    monkeypatch.setattr(crystal_pass_module, "contract_cubic_envelope", refuse)
    n_modes = shape[0]
    geometry = problem.transform.geometry
    assert geometry is not None
    shape_xy = (geometry.shape[1], geometry.shape[0])
    for chunk in (1, 16):
        found = CrystalPass(problem, node_chunk=chunk).polarisation(state)
        scratch = np.empty((3, n_modes, shape[-1]), complex)
        for component in range(3):
            np.einsum(
                "cjb,cjb->cb",
                tables.field_map[:, component],
                state,
                out=scratch[component],
            )
            view = scratch[component].reshape(*shape_xy, shape[-1])
            np.fft.ifft2(view, axes=(0, 1), out=view)
        for first in range(0, n_modes, chunk):
            rows = slice(first, first + chunk)
            field = to_time(
                scratch[:, rows].transpose(1, 0, 2),
                grids.crop_index,
                grids.n_to,
                kind="field",
            )
            field *= grids.pad_scale
            polarisation = contract_quadratic(tables.d_lab, field)
            contract_cubic(tables.chi3, field, out=polarisation)
            polarisation *= grids.t_window_fine
            scratch[:, rows] = to_frequency(
                polarisation, grids.crop_index, kind="field"
            ).transpose(1, 0, 2)
        for component in range(3):
            view = scratch[component].reshape(*shape_xy, shape[-1])
            np.fft.fft2(view, axes=(0, 1), out=view)
        assert np.array_equal(found, scratch), chunk
