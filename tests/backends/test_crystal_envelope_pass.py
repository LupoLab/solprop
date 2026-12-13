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

The rest of the pass on envelope grids, against the same twins and closed forms: the
temporal absorber term, which multiplies the envelope by the rate (the real field's
term also holds a conjugate coupling ``-alpha conj(A) conj(c)^2 / 2``, which the
envelope leaves out and an oracle restores); the mask diagnostic, weighted by the
absolute frequency of each fine bin, and the ``mask_shares`` statistic read from it;
and the Kerr term's temporal window, against a pointwise real-field oracle of either
sign of ``chi3``. The twins agree to rounding only where the temporal window is one
on the field: its product aliases differently on the two fine grids, a term each test
bounds where its field reaches the collar.
"""

import dataclasses
import functools
import math

import numpy as np
import pytest

from backends.crystal_cases import (
    CUTOFF_MEDIUM,
    CUTOFF_ORIENTATION,
    CUTOFF_THRESHOLDS,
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
from bounds import fft_bound, propagation_growth, step_budget
from envelope_grids import active_bins, state_map, twin_envelope_grid
from sessions.executors import IDENTITY
from sessions.runs import final_field
from solprop.backends.crystal_statistics import MaskShares
from solprop.backends.numpy_ref import crystal_pass as crystal_pass_module
from solprop.backends.numpy_ref.backend import NumpyRefBackend
from solprop.backends.numpy_ref.crystal_pass import CrystalPass
from solprop.backends.numpy_ref.passes.transforms import to_frequency, to_time
from solprop.backends.session import ExecutionOptions
from solprop.boundaries import absorber, temporal_collar_rate
from solprop.constants import EPS0, C
from solprop.crystal.launch import CrystalLaunch
from solprop.fourier import energy_weights
from solprop.grid import EnvelopeGrid, FieldGrid, LineGrid
from solprop.nonlinear.quadratic import contract_cubic, contract_quadratic
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.stats import StatsSpec
from solprop.stepper import FixedSchedule, PIController
from solprop.translate.crystal_assembly import assemble_crystal
from solprop.translate.crystal_envelope import carrier_lattice, kerr_harmonics_on_band
from solprop.translate.crystal_launch import crystal_launch_state
from solprop.translate.problem import PropagationProblem, validate_run
from solprop.translate.routes import CrystalKind, crystal_tables_of
from solprop.translate.run_request import describe_run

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


# The absorber term on an envelope grid (SEP 8 section 6.5).

COLLAR_DELAY = 3.6e-14
"""The 10 fs pulse's delay, s, that puts 1.5e-3 of its energy in the wide band's
temporal collar (beyond 50 fs of the 128 fs window's centre)."""


def _rate_spectrum(grid, length: float, samples: int = 2**14) -> np.ndarray:
    """``|r_q|``, the Fourier-series coefficients of the temporal rate over the window.

    The rate (``boundaries.temporal_collar_rate``) evaluated on `samples` points of the
    grid's window, transformed and divided by `samples`: FFT order, 1/m. The rate's
    content at the highest harmonic kept, ``samples / 2``, is below 1e-17 of its mean.
    """
    period = grid.n_to * grid.dt_fine
    t = (np.arange(samples) - samples / 2) * period / samples
    return np.abs(np.fft.fft(temporal_collar_rate(t, grid.t_collar, length))) / samples


def _aliases(spectrum: np.ndarray, n: int, offsets: np.ndarray) -> np.ndarray:
    """``sum_{p != 0} |r_{d + p n}|`` at each offset ``d``: the harmonics of a rate
    that a grid of `n` samples folds onto ``d``."""
    size = spectrum.size
    total = np.zeros(offsets.shape)
    reach = size // (2 * n) + 2
    for p in range(-reach, reach + 1):
        if p:
            q = offsets + p * n
            total += np.where(np.abs(q) < size // 2, spectrum[q % size], 0.0)
    return total


def _nodes(state: np.ndarray, kind: CrystalKind) -> np.ndarray:
    """A state's spectra at the laboratory nodes: the inverse transverse transform."""
    return state if kind == "plane_wave" else np.fft.ifft(state, axis=0)


def _columns(nodes: np.ndarray, kind: CrystalKind) -> np.ndarray:
    """Node spectra back to the stored columns: the forward transverse transform."""
    return nodes if kind == "plane_wave" else np.fft.fft(nodes, axis=0)


def _dense_envelope(grid: EnvelopeGrid, nodes: np.ndarray, samples: int):
    """The envelope ``A(t)`` of node spectra on `samples` points of the window.

    The pass's own scale (``to_time``: the coarse bins at their offsets, an inverse
    transform of ``n_to`` points, no pad scale): the same signal on a finer axis.
    Returns the axis, s, and the signal.
    """
    period = grid.n_to * grid.dt_fine
    t = (np.arange(samples) - samples / 2) * period / samples
    offsets = np.rint((grid.omega - grid.omega0) / grid.d_omega).astype(np.int64)
    fine = np.zeros((*nodes.shape[:-1], samples), complex)
    fine[..., offsets % samples] = nodes * (samples / grid.n_to)
    return t, np.fft.ifft(fine, axis=-1)


def _conjugate_coupling(
    problem: PropagationProblem, grid: EnvelopeGrid, nodes: np.ndarray, length: float
) -> np.ndarray:
    """``M (-alpha_t / 2) conj(A) conj(c)^2`` at the stored samples, an oracle.

    The real field's term, ``-alpha_t Re(A c) / 2``, has the envelope
    ``-alpha_t (A + conj(A) conj(c)^2) / 2``; the pass forms the first part. This is
    the second, formed on four times the grid's fine samples (so that the rate's
    harmonics fold only beyond ``4 n_to - 2 h``) with the carrier
    ``exp(+i omega0 t)`` from the frequency, not from the tables.
    """
    samples = 4 * grid.n_to
    t, envelope = _dense_envelope(grid, nodes, samples)
    carrier = np.exp(1j * grid.omega0 * t)
    rate = temporal_collar_rate(t, grid.t_collar, length)
    product = -0.5 * rate * np.conj(envelope) * np.conj(carrier) ** 2
    offsets = np.rint((grid.omega - grid.omega0) / grid.d_omega).astype(np.int64)
    term = np.fft.fft(product, axis=-1)[..., offsets % samples] * (grid.n_to / samples)
    columns = term if len(nodes) == 1 else np.fft.fft(term, axis=0)
    return np.where(_tables(problem).admitted[:, None, :], columns, 0.0)


def _collar_pulse(energy: float, delay: float, *, chirp: float = 2e-29):
    return GaussianPulse(
        wavelength=WAVELENGTHS["wide"],
        fwhm=10e-15,
        energy=energy,
        t0=delay,
        phases=(0.7, 0, chirp),
    )


@functools.cache
def _collar_state(kind: CrystalKind) -> np.ndarray:
    """:func:`_field_state`'s pulse on the wide band, delayed by COLLAR_DELAY."""
    pulse = functools.partial(_collar_pulse, delay=COLLAR_DELAY)
    beam = pulse(20.0) if kind == "plane_wave" else SpatialPulse(pulse(4e-4), 75e-6)
    state = crystal_launch_state(
        CrystalLaunch.ordinary(beam),
        WIDE,
        crystal_space(kind),
        kerr_medium(CHI3),
        ORIENTATION,
        frame=ENVELOPE_FRAME,
        thresholds=KERR_TEST_THRESHOLDS,
        launch_budget=1e-2,
    )[0].state
    state.setflags(write=False)
    return state


@pytest.mark.parametrize("m", [48, 49])
@pytest.mark.parametrize("kind", ["plane_wave", "line"])
def test_envelope_absorber_term_is_the_field_term_less_the_conjugate_coupling(kind, m):
    # SEP 8 section 6.5: the temporal absorber multiplies each branch's amplitude in
    # time by -alpha_t / 2. On an envelope grid that is the envelope A; the real
    # field's term is the envelope of -alpha_t Re(A c) / 2, which also holds
    # -alpha_t conj(A) conj(c)^2 / 2: the rate's content between 2 l and 2 h couples
    # the field's negative frequencies into the band. So the field pass's term, carried
    # by the map, is the envelope pass's plus that coupling, formed here by an oracle.
    # The rate is not band-limited, so each sample set also folds its harmonics: the
    # bound is derived per sample from the rate's spectrum (below). With a pulse whose
    # tail puts 1.5e-3 of its energy in the collar. Measured: the bound is 4.0e-7
    # (plane wave) and 4.2e-7 (line) of the term's largest value, the departure
    # 1.0e-8 of it and at most 0.026 of the bound at any sample; the coupling 1.6e-3.
    grid = _twin("wide", m)
    state_f = _collar_state(kind)
    state_e = state_map(state_f, WIDE, grid)
    boundary_f, boundary_e = absorber(WIDE), absorber(grid)
    length = boundary_e.in_stage_length
    assert boundary_f.in_stage_length == length
    problem_f = make_envelope_crystal_problem(
        kind, WIDE, state_f, steps=40, absorber=boundary_f, chi3=CHI3
    ).problem
    problem_e = make_envelope_crystal_problem(
        kind, grid, state_e, steps=40, absorber=boundary_e, chi3=CHI3
    ).problem
    # Premises: both grids sample one rate, the in-stage scheme forms the term, and
    # the pulse's share in the collar is about 1e-3.
    for each_grid, problem in ((WIDE, problem_f), (grid, problem_e)):
        rate = temporal_collar_rate(each_grid.t_fine, each_grid.t_collar, length)
        fine_rate = problem.responses.temporal_absorber_fine
        assert fine_rate is not None and np.array_equal(rate, fine_rate)
        assert problem.responses.absorber_scheme == "nonlinear"
    nodes = _nodes(state_e, kind)
    t, envelope = _dense_envelope(grid, nodes, 4 * grid.n_to)
    in_collar = temporal_collar_rate(t, grid.t_collar, length) > 0.0
    power = np.abs(envelope) ** 2
    share = float(np.sum(power[..., in_collar]) / np.sum(power))
    assert 5e-4 < share < 2e-3, share

    found = CrystalPass(problem_e, node_chunk=4).absorber_term(
        state_e, channel="temporal"
    )
    field_term = CrystalPass(problem_f, node_chunk=4).absorber_term(
        state_f, channel="temporal"
    )
    assert found is not None and field_term is not None
    expected = state_map(field_term, WIDE, grid)
    coupling = _conjugate_coupling(problem_e, grid, nodes, length)

    # The bound at each band bin nu, from the triangle inequality on the products'
    # spectra: a source bin nu' couples into nu through the rate's harmonic nu - nu'
    # (both grids) or nu + nu' (the conjugate part: the field grid, the oracle), and a
    # grid of n samples adds the harmonics folded onto it, sum_{p != 0}
    # |r_{q + p n}|. The exact parts cancel; the folded ones are bounded:
    #   B(nu) = 1/2 sum_nu' |S_e(nu')| [K_f(nu - nu') + K_f(nu + nu') + K_e(nu - nu')
    #                                    + K_4e(nu + nu')],
    # summed over nodes (the forward transverse transform adds unit phasors), plus
    # 8 fft_bound(n_tf) of the largest the term can be.
    spectrum = _rate_spectrum(grid, length)
    bins = _absolute(grid)
    band = np.flatnonzero(grid.active_mask)
    band = band[np.argsort(bins[band])]
    nu = bins[band]
    below, above = nu[:, None] - nu[None, :], nu[:, None] + nu[None, :]
    kernel = (
        _aliases(spectrum, WIDE.n_to, below)
        + _aliases(spectrum, WIDE.n_to, above)
        + _aliases(spectrum, grid.n_to, below)
        + _aliases(spectrum, 4 * grid.n_to, above)
    )
    sources = np.abs(nodes[..., band])
    folded = 0.5 * np.einsum("nbj,ij->bi", sources, kernel)
    fine_rate = problem_e.responses.temporal_absorber_fine
    assert fine_rate is not None
    largest = float(np.max(fine_rate))
    rounding = 8 * fft_bound(WIDE.n_to) * 0.5 * largest * float(np.sum(np.abs(nodes)))
    bound = folded[None] + rounding
    reference = float(np.max(np.abs(expected)))
    # The derived bound is small beside the term.
    assert float(np.max(bound)) <= 1e-6 * reference, float(np.max(bound)) / reference
    departure = np.abs(found + coupling - expected)[..., band]
    assert np.all(departure <= bound), float(np.max(departure / bound))
    # Nothing outside the active band, exactly.
    assert not np.any(found[..., ~grid.active_mask])
    # The coupling is what separates the two terms: far above the bound (measured
    # 1.6e-3 of the term), so the envelope term alone departs from the map by it.
    assert float(np.max(np.abs(coupling))) > 1e3 * float(np.max(bound))
    alone = np.abs(found - expected)[..., band]
    assert float(np.max(alone)) > 1e3 * float(np.max(bound))


@pytest.mark.parametrize("m", [48, 49])
def test_envelope_absorber_removes_power_at_the_closed_form_rate(m):
    # SEP 8 section 6.5: the temporal absorber's term removes power at the rate
    # int alpha_t(t) p(t) dt, p the pulse's power in time: for a Gaussian of 10 fs
    # placed in the collar (its peak 56 fs from the window's centre, the collar from
    # 50 fs), with the closed-form profile exp(-4 ln 2 (t - t0)^2 / 10 fs^2) and its
    # periodic images, against the term's power
    # -eps0 c sum_bins w Re(conj(a) term) with the envelope's energy weights. The
    # envelope term is the cycle average of the real field's: alpha_t |A|^2.
    delay, width = 5.6e-14, 10e-15
    grid = _twin("wide", m)
    pulse = _collar_pulse(20.0, delay, chirp=0.0)
    state = crystal_launch_state(
        CrystalLaunch.ordinary(pulse),
        grid,
        crystal_space("plane_wave"),
        kerr_medium(CHI3),
        ORIENTATION,
        frame=ENVELOPE_FRAME,
        thresholds=KERR_TEST_THRESHOLDS,
        launch_budget=1e-2,
    )[0].state
    boundary = absorber(grid, boundary_length=1e-2)
    length = boundary.in_stage_length
    problem = make_envelope_crystal_problem(
        "plane_wave", grid, state, absorber=boundary, chi3=CHI3
    ).problem
    term = CrystalPass(problem, node_chunk=1).absorber_term(state, channel="temporal")
    assert term is not None
    weights = energy_weights(grid.n_omega, grid.dt, kind="envelope")
    energy = 0.5 * EPS0 * C * float(np.sum(weights * np.abs(state) ** 2))
    power = -EPS0 * C * float(np.sum(weights * np.real(np.conj(state) * term)))

    samples = 2**16
    period = grid.n_to * grid.dt_fine
    t = (np.arange(samples) - samples / 2) * period / samples
    profile = sum(
        np.exp(-4.0 * math.log(2.0) * ((t - delay - k * period) / width) ** 2)
        for k in range(-3, 4)
    )
    profile /= np.sum(profile)
    rate = temporal_collar_rate(t, grid.t_collar, length)
    closed = energy * float(np.sum(rate * profile))
    # Premise: the pulse is in the collar, and the rate there is far from uniform
    # (its peak power share is where the rate is not zero).
    assert rate[np.argmax(profile)] > 0.0
    assert float(np.sum(np.where(rate > 0.0, profile, 0.0))) > 0.5

    # The bound, two parts and rounding. The state is the Gaussian cut to the band
    # and the mask: its own profile |A|^2 departs from the closed form's, measured
    # here by a dense synthesis, and sum alpha_t |I - profile| bounds what that
    # changes. The fine grid samples alpha_t |A|^2, whose spectrum reaches 2 (h - l)
    # bins: the rate's harmonics beyond n_to - 2 (h - l) fold onto it, at most their
    # sum times the energy.
    _, envelope = _dense_envelope(grid, state[0], samples)
    intensity = np.sum(np.abs(envelope) ** 2, axis=0)
    intensity /= np.sum(intensity)
    shape = energy * float(np.sum(rate * np.abs(intensity - profile)))
    bins = active_bins(grid)
    reach = grid.n_to - 2 * int(bins[-1] - bins[0])
    spectrum = _rate_spectrum(grid, length)
    harmonics = np.minimum(
        np.arange(spectrum.size), spectrum.size - np.arange(spectrum.size)
    )
    folded = energy * float(np.sum(spectrum[harmonics >= reach]))
    rounding = 8 * fft_bound(grid.n_to) * float(np.max(rate)) * energy
    bound = shape + folded + rounding
    # Measured 1.3e-7 of the power at m = 48 and 49; the bound is 5.2e-6 of it, the
    # shape's part 4.8e-6, the folded harmonics' 4.1e-7.
    assert abs(power - closed) <= bound, (power / closed - 1.0, bound / closed)
    assert bound < 1e-5 * closed, bound / closed


@pytest.mark.medium
@pytest.mark.parametrize(("kind", "m"), [("plane_wave", 49), ("line", 48)])
def test_envelope_run_with_a_temporal_absorber_matches_the_field_run(kind, m):
    # SEP 8 sections 4.9 and 6.5: a run of the twin pair with the temporal absorber
    # in-stage (the "nonlinear" scheme, the default) and the quadratic and Kerr
    # terms, 8 fixed steps, ends at the map of the field run's state, but for the
    # conjugate coupling the field grid's absorber term holds and the envelope's
    # does not (test_envelope_absorber_term_is_the_field_term_less_the_conjugate_
    # coupling). The absorber is weak (a reference length of 1 cm, so
    # that 8 steps are stable): it changes the state by 3.9e-3 of its largest value.
    # It is not the default: with the grid's default absorber (2000 times stronger,
    # 40 steps) the pair departs by 2.3e-6 of the peak for a pulse centred in the
    # window, 1.4e-4 for this one (1.5e-3 of its energy in the collar) and 1.3e-3
    # with most of it there, against 6.0e-11 for a pulse well inside the band.
    grid = _twin("wide", m)
    state_f = _collar_state(kind)
    state_e = state_map(state_f, WIDE, grid)
    ends = []
    for each_grid, launch, boundary in (
        (WIDE, state_f, absorber(WIDE, boundary_length=1e-2)),
        (WIDE, state_f, None),
        (grid, state_e, absorber(grid, boundary_length=1e-2)),
    ):
        problem, request = make_envelope_crystal_problem(
            kind, each_grid, launch, chi3=CHI3, absorber=boundary
        )
        backend = NumpyRefBackend(
            problem, request, options=ExecutionOptions(node_chunk=4)
        )
        ends.append(final_field(backend, problem, request, export=IDENTITY))
    absorbed_f, free_f, absorbed_e = ends
    mapped = state_map(absorbed_f, WIDE, grid)
    scale = float(np.max(np.abs(mapped)))
    change = float(np.max(np.abs(absorbed_f - state_f))) / float(
        np.max(np.abs(state_f))
    )
    effect = float(np.max(np.abs(absorbed_f - free_f))) / float(
        np.max(np.abs(absorbed_f))
    )
    # The bound: the rounding of 8 steps of the 7-stage tableau (as the run without
    # an absorber, test_crystal_pass), and the coupling the envelope term leaves out,
    # integrated over the length: per sample at most LENGTH times its largest size,
    # here taken at the two ends of the run (the oracle on the mapped launch and on
    # the mapped end), grown by exp(L z), L = 3 change / LENGTH. That the coupling
    # stays within its values at the ends times that growth is a stated assumption:
    # the weak absorber removes 3.9e-3 of the collar's content and the run changes
    # the state by the measured `change`.
    length = absorber(grid, boundary_length=1e-2).in_stage_length
    problem_e = make_envelope_crystal_problem(
        kind, grid, state_e, chi3=CHI3, absorber=absorber(grid, boundary_length=1e-2)
    ).problem
    coupling = max(
        float(
            np.max(
                np.abs(_conjugate_coupling(problem_e, grid, _nodes(s, kind), length))
            )
        )
        for s in (state_e, mapped)
    )
    stages = 7
    operations = 2 * (4 * 512 * math.ceil(math.log2(WIDE.n_to)) + 200)
    growth = propagation_growth(3.0 * change / LENGTH, LENGTH)
    bound = (
        step_budget(operations, 8 * stages, growth) + growth * LENGTH * coupling / scale
    )
    departure = float(np.max(np.abs(absorbed_e - mapped))) / scale
    # Premise: the absorber acts, far above the bound.
    assert effect > 1e2 * bound, (effect, bound)
    # Measured 1.77e-7 of the scale against a bound of 2.4e-7 (plane wave, change
    # 0.060, absorber effect 4.2e-3) and 1.76e-7 against 2.0e-7 (line, change 7.2e-3,
    # effect 1.7e-3): the departure is the integrated coupling, so the bound, which
    # integrates its largest value, is close to it. Without an absorber the pair
    # departs by 5e-10.
    assert departure <= bound, (departure, bound)


# The mask diagnostic on an envelope grid (SEP 8 section 5.6, V-E1).

CUTOFF_LINE = LineGrid(2.5e-6, 16)
"""The off-mask configuration's line (``crystal_cases.crystal_case(off_mask=True)``):
on the wide band 132 of its active samples are off the mask, at the steep columns and
long wavelengths, so the in-band off-mask share is not zero."""

FOLDLESS = FieldGrid.from_limits(LENGTH, 800e-9, (400e-9, 1000e-9), 1e-13, ffac=6.65)
"""The wide band with the smallest oversampling that keeps its bins (20 to 105) and
puts its fine Nyquist bin above the Kerr term's highest, 3 h = 315: n_to 640."""

CLASSES = ("below", "above", "off_mask", "on_mask")


def _cutoff_problem(grid: FieldGrid | EnvelopeGrid, launch: np.ndarray):
    """The off-mask configuration's crystal, χ⁽²⁾ alone, on the wide band's grids."""
    return assemble_crystal(
        grid,
        CUTOFF_LINE,
        CUTOFF_MEDIUM,
        CUTOFF_ORIENTATION,
        launch,
        frame=ENVELOPE_FRAME,
        thresholds=CUTOFF_THRESHOLDS,
        controller=PIController(rtol=1e-8, atol=1e-14),
        save_planes=[LENGTH],
        dz_max=LENGTH,
        dz_init=LENGTH / 8,
        schedule=FixedSchedule.uniform(0.0, LENGTH, LENGTH / 8),
        unqualified_envelope=isinstance(grid, EnvelopeGrid),
    )


@functools.cache
def _two_colour_state() -> np.ndarray:
    """Two 1.5e14 rad/s wide colours at 600 and 900 nm on the cutoff line, read-only.

    A Gaussian of 1 um waist in the transverse wavevector, on the mask and in the
    product box: their difference frequency falls at 1.8 um at steep columns, where
    the mask is not, so 2.2e-4 of the in-band polarisation lies off it. A constant
    phase and a chirp on each colour.
    """
    tables = _tables(
        _cutoff_problem(WIDE, np.zeros((16, 2, WIDE.n_omega), complex)).problem
    )
    omega = WIDE.omega
    spectral = sum(
        np.exp(-(((omega - 2.0 * math.pi * C / wavelength) / 1.5e14) ** 2) + 1j * phase)
        for wavelength, phase in ((600e-9, 0.7), (900e-9, -0.4))
    )
    spectral *= np.exp(1j * 1e-29 * (omega - omega[WIDE.active_mask].mean()) ** 2)
    spectral *= (-1.0) ** np.arange(WIDE.n_omega)  # to the window's centre
    k_x = np.asarray(CUTOFF_LINE.k_x)
    transverse = np.exp(-(k_x**2) * 1e-12 / 4.0 + 1j * k_x * CUTOFF_LINE.x[0])
    inside = tables.admitted & tables.product_box[:, None]
    envelope = np.where(inside, transverse[:, None] * spectral[None, :], 0.0)
    state = 1e9 * np.stack([envelope, 0.6 * envelope], axis=1)
    state.setflags(write=False)
    return state


def _flat(problem: PropagationProblem) -> PropagationProblem:
    """The problem with its temporal window set to one."""
    grids = problem.grids
    window = np.ones_like(grids.t_window_fine)
    return dataclasses.replace(
        problem, grids=dataclasses.replace(grids, t_window_fine=window)
    )


def _scaled(shares: MaskShares, factor: float) -> dict[str, float]:
    return {name: factor * getattr(shares, name) for name in CLASSES}


def _window_coupling(
    problem_f: PropagationProblem,
    problem_e: PropagationProblem,
    grid: EnvelopeGrid,
    state_e: np.ndarray,
) -> dict[str, float]:
    """What the temporal window carries into each class from the polarisation's most
    negative carrier groups, which only the field grid forms: a norm per class.

    The envelope cores return ``2 P c*`` less the group at ``[-2 h, -2 l]`` (the
    χ⁽²⁾ term's, ``1/2 Q(A*, A*) c*^3``) and, with a Kerr term, the one at
    ``[-3 h, -3 l]`` (``1/4 eps0 chi3 (A*.A*) A* c*^4``). Without the window both lie
    below zero; the field grid's window ``W`` moves them by its harmonics. So the
    field's spectrum, carried by the map, is the envelope's plus ``W (x) N``, whose
    size at each absolute bin is at most ``sum_q |W_q| |N_{nu - q}|``: on the field
    grid's fine samples (its own folding included, circularly), ``N`` the groups
    formed by the test's own contraction at their absolute frequencies. The norm of
    that over a class's bins, node-weighted, is in the units of the field grid's
    sums (the envelope's times ``(n_tf / n_te)^2`` in square). The band's norm serves
    both in-band classes.
    """
    tables = _tables(problem_e)
    grids_f = problem_f.grids
    n_tf, n_te = grids_f.n_to, grid.n_to
    spectrum = np.einsum("ckjb,cjb->ckb", tables.field_map, state_e)
    nodes = spectrum if len(state_e) == 1 else np.fft.ifft(spectrum, axis=0)
    offsets = np.rint((grid.omega - grid.omega0) / grid.d_omega).astype(np.int64)
    fine = np.zeros((*nodes.shape[:-1], n_tf), complex)
    fine[..., offsets % n_tf] = nodes * (n_tf / n_te)
    envelope = np.fft.ifft(fine, axis=-1) * problem_e.grids.pad_scale
    t = (np.arange(n_tf) - n_tf / 2) * grids_f.dt_fine
    carrier = np.exp(1j * grid.omega0 * t)
    tensor = tables.d_lab[:, _VOIGT]
    sum_frequency = EPS0 * np.einsum("ijk,njt,nkt->nit", tensor, envelope, envelope)
    groups = [np.conj(sum_frequency) * np.conj(carrier) ** 2]
    if tables.chi3 != 0.0:
        square = np.sum(envelope * envelope, axis=1)
        kerr = 0.25 * EPS0 * tables.chi3 * square[:, None, :] * envelope
        groups.append(np.conj(kerr) * np.conj(carrier) ** 3)
    size = sum(np.abs(np.fft.fft(group, axis=-1)) for group in groups)
    window = np.abs(np.fft.fft(grids_f.t_window_fine)) / n_tf
    moved = np.real(
        np.fft.ifft(np.fft.fft(size, axis=-1) * np.fft.fft(window), axis=-1)
    )
    moved = np.maximum(moved, 0.0)
    absolute = np.arange(n_tf // 2 + 1)
    band = active_bins(grid)
    lowest, highest = int(band[0]), int(band[-1])
    geometry = problem_e.transform.geometry
    weight = np.ones(1) if geometry is None else np.asarray(geometry.spatial_weights)
    norms = {}
    for name, inside in (
        ("below", absolute < lowest),
        ("above", absolute > highest),
        ("band", (absolute >= lowest) & (absolute <= highest)),
    ):
        part = moved[..., absolute[inside]]
        norms[name] = math.sqrt(float(np.einsum("n,nit,nit->", weight, part, part)))
    return {
        "below": norms["below"],
        "above": norms["above"],
        "off_mask": norms["band"],
        "on_mask": norms["band"],
    }


def _share_bounds(
    shares: dict[str, float], rounding: float, coupling: dict[str, float]
):
    """Each class's bound: ``rounding`` of it, and ``sqrt(2 S) D + D^2 / 2`` for a
    difference of norm ``D`` under the field grid's weight 2 on ``|X / 2|``, as the
    map carries it (the zero frequency's weight is less)."""
    return {
        name: rounding * shares[name]
        + math.sqrt(2.0 * shares[name]) * coupling[name]
        + 0.5 * coupling[name] ** 2
        for name in CLASSES
    }


@pytest.mark.parametrize("m", [48, 49])
def test_envelope_mask_shares_equal_the_field_grid(m):
    # SEP 8 section 5.6: the mask diagnostic's four sums on an envelope grid weigh
    # its fine spectrum by 1/2 above the zero frequency, 1/4 at it and 0 below:
    # the core's spectrum is 2 P there (2 p0 at zero), and the field grid's one-sided
    # weights are 2 and 1 on P. So on twins every sum is the field's times
    # (n_te / n_tf)^2 (the raw transforms' lengths), and the shares are the field's:
    # here with χ⁽²⁾ alone, whose products ([-(h - l), 2 h] = [-85, 210]) the twin's
    # window [m - 174, m + 173] holds and the field grid's Nyquist bin (216) clears,
    # so nothing folds. On the cutoff line, so that the in-band off-mask share is
    # not zero (on the plane wave it is identically 0).
    grid = _twin("wide", m)
    state_f = _two_colour_state()
    state_e = state_map(state_f, WIDE, grid)
    problem_f = _cutoff_problem(WIDE, state_f).problem
    problem_e = _cutoff_problem(grid, state_e).problem
    # Premise: one mask at the shared bins.
    bins = _absolute(grid)
    active = grid.active_mask
    assert np.array_equal(
        _tables(problem_e).admitted[:, active],
        _tables(problem_f).admitted[:, bins[active]],
    )
    factor = (WIDE.n_to / grid.n_to) ** 2
    rounding = 64 * fft_bound(WIDE.n_to)
    for flat in (True, False):
        pair = (_flat(problem_f), _flat(problem_e)) if flat else (problem_f, problem_e)
        field = _scaled(CrystalPass(pair[0], node_chunk=4).mask_shares(state_f), 1.0)
        shares = CrystalPass(pair[1], node_chunk=4).mask_shares(state_e)
        envelope = _scaled(shares, factor)
        # Premise: content in every class; off the mask 2.2e-4 of on it.
        assert all(field[name] > 0.0 for name in CLASSES)
        assert field["off_mask"] > 1e-5 * field["on_mask"]
        # Without the window every sum agrees to rounding: measured 0.7e-15 to
        # 6.1e-15 of each, against 64 fft_bound(432) = 6.5e-11. With it, the field
        # grid's most negative carrier group, which the envelope cores do not form,
        # reaches every class through the window's harmonics, and no envelope sum
        # can hold it: measured 7.9e-12 (below), 2.6e-14 (above), 1.8e-11 (off the
        # mask) and 2.6e-12 (on it) of each. _window_coupling bounds it from the
        # magnitudes alone, so its bound (1.1e-5, 1.6e-5, 3.1e-4, 4.5e-6) is about
        # 1e6 times the departure: the triangle inequality drops the phases, which
        # cancel. The window-free sums carry the comparison: the windowed half is a
        # premise check (the window's part is bounded), not a parity check, since a
        # weight error the window-free half would miss could pass within it.
        coupling: dict[str, float] = (
            dict.fromkeys(CLASSES, 0.0)
            if flat
            else _window_coupling(problem_f, problem_e, grid, state_e)
        )
        bounds = _share_bounds(envelope, rounding, coupling)
        for name in CLASSES:
            difference = abs(envelope[name] - field[name])
            assert difference <= bounds[name], (flat, name, difference / field[name])
        # The statistic's in-band ratio, off the mask to on it.
        ratio_f = field["off_mask"] / field["on_mask"]
        ratio_e = envelope["off_mask"] / envelope["on_mask"]
        relative = (bounds["off_mask"] / envelope["off_mask"]) + (
            bounds["on_mask"] / envelope["on_mask"]
        )
        assert abs(ratio_e / ratio_f - 1.0) <= relative


HARMONIC_WAVELENGTH = 450e-9
"""A pulse at bin 88 of the wide band: its third harmonic (bin 264) lies above the
default twin's window (top bin m + 173) and the wide field grid's Nyquist bin (216),
inside FOLDLESS's (320) and its twin's window (top bin m + 289)."""


@functools.cache
def _harmonic_state(field_grid: FieldGrid) -> np.ndarray:
    """:func:`_pulse` on the plane wave at HARMONIC_WAVELENGTH, read-only."""
    state = crystal_launch_state(
        CrystalLaunch.ordinary(_pulse(HARMONIC_WAVELENGTH, 20.0)),
        field_grid,
        crystal_space("plane_wave"),
        kerr_medium(CHI3),
        ORIENTATION,
        frame=ENVELOPE_FRAME,
        thresholds=KERR_TEST_THRESHOLDS,
        launch_budget=1e-2,
    )[0].state
    state.setflags(write=False)
    return state


def _pair_shares(field_grid, grid, state_f, *, flat: bool):
    """The mask diagnostic of a plane-wave twin pair with both terms: the field's
    sums, the envelope's scaled by ``(n_tf / n_te)^2``, and the two problems."""
    state_e = state_map(state_f, field_grid, grid)
    problems = [
        make_envelope_crystal_problem(
            "plane_wave", each, state, chi3=CHI3, unqualified_envelope=True
        ).problem
        for each, state in ((field_grid, state_f), (grid, state_e))
    ]
    if flat:
        problems = [_flat(problem) for problem in problems]
    factor = (field_grid.n_to / grid.n_to) ** 2
    field = _scaled(CrystalPass(problems[0], node_chunk=1).mask_shares(state_f), 1.0)
    envelope = _scaled(
        CrystalPass(problems[1], node_chunk=1).mask_shares(state_e), factor
    )
    return field, envelope, problems, state_e


@pytest.mark.medium
@pytest.mark.parametrize("m", [48, 49])
def test_envelope_mask_shares_below_and_above_need_the_window(m):
    # SEP 8 section 5.6: below and above the band the envelope's fine spectrum shows
    # the field grid's only where neither folds: the twin's window [m - n_to/2,
    # m + n_to/2 - 1] holds the products' hull (Kerr: [l - 2 h, 3 h] = [-190, 315])
    # and the field grid's Nyquist bin clears 3 h. Otherwise content folds between
    # below and above, and never into the band (the temporal rules), so the in-band
    # shares, which the mask warning reads, agree whatever the window.
    lowest, highest = (int(b) for b in active_bins(FOLDLESS)[[0, -1]])
    assert (lowest, highest) == (20, 105)
    assert FOLDLESS.n_to // 2 > 3 * highest  # n_to 640, at least 632
    grid = twin_envelope_grid(FOLDLESS, m=m, n_to=580)
    assert grid.n_to == 5 * grid.n_t == 580
    assert m - 290 <= lowest - 2 * highest and m + 289 >= 3 * highest
    state_f = _harmonic_state(FOLDLESS)
    rounding = 64 * fft_bound(FOLDLESS.n_to)
    # With the window set to one (the window's own part is test_envelope_mask_shares_
    # equal_the_field_grid's), all four agree to rounding: measured 1.8e-16 to
    # 5.3e-16 of each.
    field, envelope, problems, _ = _pair_shares(FOLDLESS, grid, state_f, flat=True)
    assert _tables(problems[1]).kerr_harmonics is True
    for name in ("below", "above", "on_mask"):
        assert field[name] > 0.0
        assert abs(envelope[name] - field[name]) <= rounding * field[name], name
    assert field["off_mask"] == envelope["off_mask"] == 0.0  # the plane wave
    # The default twin (n_to 348, window [m - 174, m + 173]) does not hold the hull,
    # and the field grid's 432 samples fold above 216: the third harmonic at bin 264
    # is above on the field grid (at 432 - 264 = 168) and lost below zero on the
    # envelope's (at 264 - 348 = -84, weight 0). Below and above differ by more than
    # 1e-6 (measured: above by 0.037, below by 1e-15), while the in-band share
    # agrees (1.6e-15), windows set to one as above.
    default = _twin("wide", m)
    field_d, envelope_d, _, _ = _pair_shares(
        WIDE, default, _harmonic_state(WIDE), flat=True
    )
    departures = {
        name: abs(envelope_d[name] - field_d[name]) / field_d[name]
        for name in ("below", "above", "on_mask")
    }
    assert max(departures["below"], departures["above"]) > 1e-6, departures
    assert departures["on_mask"] <= rounding, departures


@pytest.mark.medium
def test_envelope_mask_shares_statistic_equals_the_field_twins():
    # SEP 8 section 5.6: the mask_shares statistic, admitted on envelope grids, is
    # the ratios of the diagnostic's sums (crystal_statistics.mask_share_ratios), so
    # a uniform factor between the kinds cancels but a wrong relative weight (at the
    # zero frequency, or below it) does not. Read through the reference backend's
    # statistics on the cutoff line's twins, with the grid's window: equal to the
    # field twin's within the class bounds of test_envelope_mask_shares_equal_the_
    # field_grid (m = 49).
    grid = _twin("wide", 49)
    state_f = _two_colour_state()
    state_e = state_map(state_f, WIDE, grid)
    readings = []
    for each, state in ((WIDE, state_f), (grid, state_e)):
        problem, request = _cutoff_problem(each, state)
        request = describe_run(request.stepper, stats=StatsSpec(names=("mask_shares",)))
        validate_run(problem, request)
        backend = NumpyRefBackend(problem, request, grid=each)
        try:
            workspace = backend.workspace
            workspace.load(state, None, z=0.0, resume=False)
            workspace.bind_crystal_statistics(mask_warning=None)
            spec = StatsSpec(names=("mask_shares",))
            readings.append(np.asarray(workspace.stats(spec, 0.0)["mask_shares"]))
        finally:
            backend.close()
    found_f, found_e = readings
    # The bounds of each sum, from the diagnostic itself (equal to the statistic's
    # sums, test_crystal_readings) and _window_coupling.
    problem_f = _cutoff_problem(WIDE, state_f).problem
    problem_e = _cutoff_problem(grid, state_e).problem
    factor = (WIDE.n_to / grid.n_to) ** 2
    envelope = _scaled(
        CrystalPass(problem_e, node_chunk=4).mask_shares(state_e), factor
    )
    bounds = _share_bounds(
        envelope,
        64 * fft_bound(WIDE.n_to),
        _window_coupling(problem_f, problem_e, grid, state_e),
    )
    relative = {name: bounds[name] / envelope[name] for name in CLASSES}
    total = sum(envelope.values())
    allowed = np.array(
        [
            relative["below"] + relative["on_mask"],
            relative["above"] + relative["on_mask"],
            relative["off_mask"] + relative["on_mask"],
            relative["on_mask"] + sum(bounds.values()) / total,
        ]
    )
    # Premises: content in each part; the in-band ratio the warning reads is 2.2e-4.
    assert np.all(found_f > 0.0) and found_f[2] > 1e-5
    # Measured: 2.6e-12 to 1.5e-11 of each ratio; the allowance is 1.5e-5 to 3.1e-4
    # (the window's part, a bound from magnitudes, as above).
    departure = np.abs(found_e / found_f - 1.0)
    assert np.all(departure <= allowed), (departure, allowed)


@pytest.mark.parametrize("chi3", [CHI3, -CHI3])
def test_envelope_kerr_term_is_windowed_against_the_real_field(chi3):
    # SEP 8 sections 4.9 and 6.7: on an envelope grid the Kerr term is the real
    # field's, eps0 chi3 (E.E) E with E = Re(A c), returned as 2 P c* less its group
    # at -3 omega0 (1/4 eps0 chi3 (A*.A*) A* c*^4), times the temporal window, like
    # the quadratic term. A pointwise oracle at the fine samples, for either sign of
    # chi3, with the pulse delayed into the collar, so that an unwindowed term (or
    # one with its sign or a conjugate dropped) is far outside the rounding.
    grid = _twin("wide", 49)
    launch = state_map(_collar_state("plane_wave"), WIDE, grid)
    problem = make_envelope_crystal_problem(
        "plane_wave",
        grid,
        launch,
        steps=40,
        absorber=absorber(grid),
        chi3=chi3,
        quadratic=False,
    ).problem
    tables = _tables(problem)
    crystal_pass = CrystalPass(problem, node_chunk=1)
    scratch = crystal_pass._synthesise(launch)  # pyright: ignore[reportPrivateUsage]
    found = crystal_pass._node_polarisation(scratch, slice(0, 1))[0]  # pyright: ignore[reportPrivateUsage]
    grids = problem.grids
    n_to = grids.n_to
    t = (np.arange(n_to) - n_to // 2) * grids.dt_fine
    carrier = np.exp(1j * grid.omega0 * t)
    # The envelope at the fine samples: the raw inverse transform of the node's
    # spectrum, zero-padded at its signed offsets, times the pad scale (the field in
    # V/m); sample n is the time t_n of the centred axis.
    fine = np.zeros((3, n_to), complex)
    offsets = np.rint((grid.omega - grid.omega0) / grid.d_omega).astype(np.int64)
    fine[:, offsets % n_to] = scratch[:, 0]
    envelope = np.fft.ifft(fine, axis=-1) * (n_to / grid.n_t)
    real = np.real(envelope * carrier)
    total = EPS0 * tables.chi3 * np.sum(real * real, axis=0) * real
    square = np.sum(np.conj(envelope) ** 2, axis=0)
    dropped = 0.25 * EPS0 * tables.chi3 * square * np.conj(envelope) * carrier**-4
    unwindowed = 2.0 * total * np.conj(carrier) - dropped
    window = grids.t_window_fine
    expected = window * unwindowed
    # Premises: the Kerr term alone, of the given sign, on the lattice carrier; the
    # pass's pad scale and phase convention are the oracle's (the field's power);
    # the pulse fills the collar, where the window departs from one.
    assert tables.chi3 == chi3 and not np.any(tables.d_lab)
    assert tables.kerr_harmonics
    assert grids.pad_scale == n_to / grid.n_t
    scale = float(np.max(np.abs(expected)))
    collar = float(np.max(np.abs(unwindowed - expected)))
    # Measured: 1.8e-14 of the scale for either sign, against 1e-12 (the fine
    # transform's rounding of a cube, 56 times the measurement). The window removes
    # 3.9e-6 of the scale in the collar, 3.9e6 times the bound.
    bound = 1e-12 * scale
    assert collar > 1e3 * bound, collar / scale
    departure = float(np.max(np.abs(found - expected)))
    assert departure <= bound, departure / scale


@pytest.mark.parametrize(
    ("label", "expected_ratio"), [("centred", 1.267e-3), ("collar", 1.606e-3)]
)
def test_envelope_absorber_drops_the_default_tapers_conjugate_coupling(
    label, expected_ratio
):
    # SEP 8 section 6.5: with the grid's default temporal absorber the part the
    # envelope term leaves out, -alpha_t conj(A) conj(c)^2 / 2, is the taper's own
    # Fourier content at the harmonics 2 l to 2 h acting on the pulse. Its size
    # relative to the field grid's term is pinned here, so that a change of the
    # taper (or of the term) is seen: a pulse centred in the window (its spectrum,
    # clipped at the band's lower edge, rings into the collar) and one whose tail
    # puts 1.5e-3 of its energy in the collar. The envelope term departs from the
    # mapped field term by the coupling, formed by the oracle, and by nothing else
    # beyond the folding that test_envelope_absorber_term_is_the_field_term_less_
    # the_conjugate_coupling bounds (1.6e-9 and 1.0e-8 of the term).
    grid = _twin("wide", 49)
    state_f = (
        _field_state("wide", "plane_wave")
        if label == "centred"
        else _collar_state("plane_wave")
    )
    state_e = state_map(state_f, WIDE, grid)
    boundary_f, boundary_e = absorber(WIDE), absorber(grid)
    # Premise: the default absorber, one reference length on both grids.
    assert boundary_e.in_stage_length == boundary_f.in_stage_length
    assert boundary_e.in_stage_length == pytest.approx(LENGTH / 20, rel=1e-12)
    problem_f, problem_e = (
        make_envelope_crystal_problem(
            "plane_wave", each, state, steps=40, absorber=boundary, chi3=CHI3
        ).problem
        for each, state, boundary in (
            (WIDE, state_f, boundary_f),
            (grid, state_e, boundary_e),
        )
    )
    found = CrystalPass(problem_e, node_chunk=4).absorber_term(
        state_e, channel="temporal"
    )
    field_term = CrystalPass(problem_f, node_chunk=4).absorber_term(
        state_f, channel="temporal"
    )
    assert found is not None and field_term is not None
    expected = state_map(field_term, WIDE, grid)
    coupling = _conjugate_coupling(
        problem_e, grid, _nodes(state_e, "plane_wave"), boundary_e.in_stage_length
    )
    reference = float(np.max(np.abs(expected)))
    ratio = float(np.max(np.abs(coupling))) / reference
    alone = float(np.max(np.abs(found - expected))) / reference
    restored = float(np.max(np.abs(found + coupling - expected))) / reference
    # Measured: the coupling 1.267e-3 (centred) and 1.606e-3 (collar) of the term,
    # equal to the departure of the envelope term alone; with it restored, 1.6e-9
    # and 1.0e-8. Pinned within 1 % (a change of the taper moves it by far more).
    assert ratio == pytest.approx(expected_ratio, rel=1e-2), ratio
    assert alone == pytest.approx(ratio, rel=1e-4), (alone, ratio)
    assert restored < 1e-4 * ratio, restored


KERR_FOLDLESS = FieldGrid.from_limits(
    LENGTH, 800e-9, (700e-9, 900e-9), 1e-13, ffac=7.05
)
"""The 700 to 900 nm band (bins 22 to 59, ``3 l > h``) on n_t 128 and n_to 384: the
fine Nyquist bin (192) clears the Kerr term's highest product, 3 h = 177."""


@pytest.mark.parametrize("m", [44, 47])
def test_envelope_mask_shares_without_the_kerr_groups_miss_the_third_harmonic(m):
    # SEP 8 sections 4.10 and 5.6: where 3 l > h the assembly skips the Kerr term's
    # groups at +/- 2 omega0 (kerr_harmonics false), which never reach the band. The
    # pass then forms no third harmonic A^3 c^2 / 4 (bins 3 l to 3 h, all above the
    # band) and no 3 |A|^2 A* c*^2 / 4 (bins -(2 h - l) to h - 2 l), so the mask
    # diagnostic's "above" sum lacks the third harmonic the field grid forms; the
    # in-band sums, which the mask warning reads, do not change. With the groups
    # forced on, the four sums are the field twin's. Kerr term alone, plane wave,
    # window set to one, on a pair on which nothing folds: the field grid's Nyquist
    # bin clears 3 h, and the twin's fine window holds [l - 2 h, 3 h] = [-96, 177].
    field_grid = KERR_FOLDLESS
    base = twin_envelope_grid(field_grid, m=m)
    n_to = base.n_t * math.ceil(2 * max(3 * 59 - m + 1, m + 96) / base.n_t)
    grid = twin_envelope_grid(field_grid, m=m, n_to=n_to)
    bins = active_bins(field_grid)
    assert (int(bins[0]), int(bins[-1])) == (22, 59)
    assert field_grid.n_to // 2 > 3 * 59
    assert m - grid.n_to // 2 <= 22 - 2 * 59 and m + grid.n_to // 2 - 1 >= 3 * 59
    state_f = crystal_launch_state(
        CrystalLaunch.ordinary(_pulse(800e-9, 20.0)),
        field_grid,
        crystal_space("plane_wave"),
        kerr_medium(CHI3),
        ORIENTATION,
        frame=ENVELOPE_FRAME,
        thresholds=KERR_TEST_THRESHOLDS,
        launch_budget=1e-2,
    )[0].state
    state_e = state_map(state_f, field_grid, grid)
    problem_f, problem_e = (
        _flat(
            make_envelope_crystal_problem(
                "plane_wave",
                each,
                state,
                chi3=CHI3,
                quadratic=False,
                unqualified_envelope=True,
            ).problem
        )
        for each, state in ((field_grid, state_f), (grid, state_e))
    )
    # Premise: the assembly skipped the groups on the twin.
    assert _tables(problem_e).kerr_harmonics is False
    factor = (field_grid.n_to / grid.n_to) ** 2
    field = _scaled(CrystalPass(problem_f, node_chunk=1).mask_shares(state_f), 1.0)
    total = sum(field.values())
    # One rounding model for every sum, relative to the total: 64 fft_bound(n_tf),
    # 6e-11, a worst-case bound on the transforms; measured 1.4e-15 or less.
    rounding = 64 * fft_bound(field_grid.n_to) * total
    skipped = _scaled(CrystalPass(problem_e, node_chunk=1).mask_shares(state_e), factor)
    forced = _scaled(
        CrystalPass(
            _with_tables(problem_e, kerr_harmonics=True), node_chunk=1
        ).mask_shares(state_e),
        factor,
    )
    # Measured: "above" is 0.101 of the field's total and 6.2e-4 of the envelope's
    # with the groups skipped (the rest of the Kerr products above the band); in
    # band the two agree to 8.9e-16 of the total.
    assert field["above"] > 0.05 * total
    assert skipped["above"] < 1e-2 * field["above"], (skipped["above"], field)
    for name in ("off_mask", "on_mask"):
        assert abs(skipped[name] - field[name]) <= rounding, name
    for name in CLASSES:
        assert abs(forced[name] - field[name]) <= rounding, name


@pytest.mark.parametrize("shift", [0.25, 0.5])
def test_envelope_mask_classes_off_the_lattice_have_no_zero_bin(shift):
    # SEP 8 section 5.6: with the carrier off the lattice (which the assembly refuses,
    # so the grids are altered by hand) no fine bin is the zero frequency: each bin's
    # nu = mu + j is its absolute frequency, weighted 1/2 above zero and 0 below, and
    # nothing takes the weight 1/4. Against the lattice problem on the same state:
    # `below` gains exactly a quarter of the zero bin's power (its weight goes from
    # 1/4 to 1/2); `above` and the in-band sum do not change.
    grid = _twin("wide", 49)
    state = state_map(_field_state("wide", "plane_wave"), WIDE, grid)
    problem = make_envelope_crystal_problem(
        "plane_wave", grid, state, chi3=CHI3, unqualified_envelope=True
    ).problem
    grids = problem.grids
    d_omega = 2.0 * math.pi / (grids.n_to * grids.dt_fine)
    moved = dataclasses.replace(
        problem,
        grids=dataclasses.replace(grids, omega0=grids.omega0 + shift * d_omega),
    )
    lattice = CrystalPass(problem, node_chunk=1)
    off = CrystalPass(moved, node_chunk=1)
    nu = off._absolute_bins  # pyright: ignore[reportPrivateUsage]
    offsets = np.arange(grids.n_to)
    offsets[grids.n_to // 2 :] -= grids.n_to
    assert np.allclose(nu, 49 + shift + offsets, rtol=0, atol=1e-9)
    assert not np.any(nu == 0.0)
    classes = off._mask_classes()  # pyright: ignore[reportPrivateUsage]
    (_, below_weights), (_, above_weights), _ = classes
    assert set(np.unique(below_weights)) <= {0.0, 0.5}
    assert set(np.unique(above_weights)) <= {0.0, 0.5}
    on_lattice = lattice._absolute_bins  # pyright: ignore[reportPrivateUsage]
    zero = int(np.flatnonzero(on_lattice == 0.0)[0])
    assert below_weights[zero] == 0.5
    found, reference = off.mask_shares(state), lattice.mask_shares(state)
    scratch = lattice._synthesise(state)  # pyright: ignore[reportPrivateUsage]
    polarisation = lattice._node_polarisation(  # pyright: ignore[reportPrivateUsage]
        scratch, slice(0, 1)
    )
    spectrum = np.fft.fft(polarisation, axis=-1)[..., zero]
    dc = 0.25 * float(np.sum(np.abs(spectrum) ** 2))
    # Premise: order-one content at zero (the rectification term).
    assert dc > 1e-3 * reference.below
    rounding = 64 * fft_bound(grids.n_to)
    assert abs(found.below - (reference.below + dc)) <= rounding * reference.below
    assert abs(found.above - reference.above) <= rounding * reference.above
    assert abs(found.on_mask - reference.on_mask) <= rounding * reference.on_mask
