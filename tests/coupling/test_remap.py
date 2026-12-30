# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Temporal remapping of a field plane against the direct finite-time sum (SEP 31)."""

import dataclasses

import numpy as np
import pytest
from numpy.testing import assert_allclose

from runtime_types import unchecked
from solprop.coupling import (
    CouplingModel,
    FieldPlane,
    InputPort,
    NodalField,
    PlaneBasis,
    PlaneGeometry,
    PlaneMetric,
    PlaneReference,
    ScalarModeBasis,
    basis_identity,
    couple,
    regrid,
)
from solprop.exceptions import CouplingError
from solprop.fourier import spectrum_to_optics
from solprop.grid import EnvelopeGrid, FieldGrid, RadialGrid
from solprop.modes import MarcatiliMode
from solprop.processing import load_field_plane, save_field_plane
from solprop.profiles import FromCallable, Linear
from solprop.pulses import GaussianPulse, PulseSum, SpatialPulse
from solprop.spatial import SpatialFlux, SpatialMedium
from solprop.translate.crystal_envelope import moved_grid

EPS = np.finfo(float).eps
LIMITS = (600e-9, 1.2e-6)
JUMP = FromCallable(
    lambda z: np.where(np.asarray(z) < 0.5, 1.0, 5.0),
    (0.0, 1.0),
    jumps=np.array([0.5]),
)
"""A pressure of 1 bar before z = 0.5 m and 5 bar after it."""


def envelope(trange=1e-12, wavelength=800e-9, limits=LIMITS):
    return EnvelopeGrid.from_limits(1.0, wavelength, limits, trange)


def field(trange=1e-12, limits=LIMITS):
    return FieldGrid.from_limits(1.0, 800e-9, limits, trange)


def plane_of(pulse, grid, **changes):
    samples = spectrum_to_optics(pulse.build(grid), kind=grid.kind)
    basis = PlaneBasis("modal", basis_identity("modal", {"modes": ["test"]}))
    return FieldPlane.from_samples(
        samples,
        grid,
        PlaneGeometry(0.0),
        exterior=changes.pop("exterior", "zero"),
        basis=basis,
        **changes,
    )


def q_factor(grid):
    factor = np.ones(grid.n_omega)
    if grid.kind == "field":
        factor[1:-1] = 2.0
    return factor


def direct_sum(plane, grid, shift=0.0, phase=0.0):
    """Evaluate the finite-time Fourier sum as written, one double sum, no FFT."""
    source = plane.grid
    spectrum = plane.samples[:, :, :]
    analytic = (
        np.einsum(
            "mpk,kj->mpj",
            spectrum * q_factor(source),
            np.exp(-1j * np.outer(source.omega, source.t)),
        )
        / source.n_t
    )
    active = grid.omega[grid.active_mask]
    half = 0.5 * source.d_omega
    inside = (
        (grid.omega >= active.min())
        & (grid.omega <= active.max())
        # Beyond the source lattice the sum repeats: aliases, not light.
        & (grid.omega >= source.omega.min() - half)
        & (grid.omega <= source.omega.max() + half)
    )
    kernel = np.exp(1j * np.outer(source.t + shift, grid.omega))
    result = np.einsum("mpj,jk->mpk", analytic, kernel) * source.dt * np.exp(1j * phase)
    result /= grid.dt * q_factor(grid)
    result[..., ~inside] = 0.0
    return result


def gaussian(energy=1e-6, wavelength=800e-9, t0=0.0):
    return GaussianPulse(wavelength=wavelength, fwhm=30e-15, energy=energy, t0=t0)


def reference_budget(plane, grid):
    """Rounding of two sums of N terms each, relative to the largest sample."""
    return 64 * (plane.grid.n_t + grid.n_t) * EPS * float(np.max(np.abs(plane.samples)))


def test_an_identical_lattice_copies_and_the_direct_sum_agrees():
    plane = plane_of(gaussian(), envelope())
    copied, report = regrid(plane, plane.grid)
    assert report.method == "copy"
    # The identity map is an exact structural contract inside the band; the tails
    # outside it are zeroed, as the direct sum leaves them.
    band = plane.grid.active_mask
    assert np.array_equal(copied.samples[..., band], plane.samples[..., band])
    assert not np.any(copied.samples[..., ~band])
    direct, report = regrid(plane, plane.grid, method="direct")
    assert report.method == "direct"
    assert_allclose(
        direct.samples, plane.samples, rtol=0, atol=reference_budget(plane, plane.grid)
    )
    assert report.energy_out == pytest.approx(report.energy_in, rel=1e-12)


@pytest.mark.parametrize(
    "target",
    [
        envelope(2e-12),
        envelope(1.5e-12, limits=(500e-9, 1.5e-6)),
        field(2e-12),
        envelope(2e-12, wavelength=900e-9, limits=(550e-9, 1.4e-6)),
    ],
    ids=["longer", "finer", "field", "carrier"],
)
@pytest.mark.parametrize("source_kind", ["envelope", "field"])
def test_unequal_lattices_follow_the_direct_sum_and_the_continuous_pulse(
    target, source_kind
):
    source = envelope() if source_kind == "envelope" else field()
    pulse = gaussian()
    plane = plane_of(pulse, source)
    moved, report = regrid(plane, target)
    assert report.method == "direct"
    assert_allclose(
        moved.samples,
        direct_sum(plane, target),
        rtol=0,
        atol=reference_budget(plane, target),
    )
    # The same localised, band-limited pulse built on the target: two DFT samplings
    # of one continuous spectrum differ by its aliased tails, below 1e-12 here.
    expected = spectrum_to_optics(pulse.build(target), kind=target.kind)
    scale = float(np.max(np.abs(expected)))
    assert_allclose(moved.samples, expected, rtol=0, atol=1e-12 * scale)
    # No renormalisation: the energy out is what the map gives, and it agrees.
    assert moved.energy() == pytest.approx(plane.energy(), rel=1e-10)
    assert report.band_loss < 1e-12 and report.window_loss == 0.0


def test_a_delay_moves_the_record_and_leaves_the_absolute_spectrum():
    grid = envelope()
    plane = plane_of(gaussian(), grid, reference=PlaneReference(0.3, 2e-12))
    step = 40 * grid.dt
    moved, report = regrid(plane, grid, delay=2e-12 - step)
    # The shift is a difference of two delays of 2 ps and keeps their rounding.
    assert report.shift == pytest.approx(step, rel=1e-15, abs=16 * EPS * 2e-12)
    assert_allclose(
        moved.samples,
        direct_sum(plane, grid, shift=step),
        rtol=0,
        atol=reference_budget(plane, grid),
    )
    # The absolute spectrum is invariant under a change of reference.
    assert_allclose(
        moved.absolute(), plane.absolute(), rtol=0, atol=reference_budget(plane, grid)
    )
    # A whole-sample delay of a localised record is a shift of its samples: the
    # pulse peaks 40 samples later in the window.
    synthesis = np.exp(-1j * np.outer(grid.omega, grid.t)) / grid.n_t
    before = np.abs(plane.samples[0, 0] @ synthesis)
    after = np.abs(moved.samples[0, 0] @ synthesis)
    assert int(np.argmax(after)) - int(np.argmax(before)) == 40


def test_a_carrier_phase_change_is_a_phase_of_the_stored_spectrum():
    grid = field()
    plane = plane_of(gaussian(), grid)
    moved, report = regrid(plane, grid, phase=-0.7)
    assert report.phase_shift == pytest.approx(0.7)
    active = grid.active_mask
    # A copy times one exponential, against the direct sum's rounding.
    assert_allclose(
        moved.samples[..., active],
        np.exp(0.7j) * plane.samples[..., active],
        rtol=0,
        atol=reference_budget(plane, grid),
    )
    assert_allclose(
        moved.absolute(), plane.absolute(), rtol=0, atol=reference_budget(plane, grid)
    )


def test_separated_bands_and_spectral_zeros_are_carried_without_interpolation():
    source = envelope(1e-12, limits=(500e-9, 1.6e-6))
    target = field(1.4e-12, limits=(450e-9, 1.8e-6))
    pulse = PulseSum((gaussian(wavelength=650e-9), gaussian(wavelength=1.3e-6)))
    plane = plane_of(pulse, source)
    moved, _ = regrid(plane, target)
    expected = spectrum_to_optics(pulse.build(target), kind=target.kind)
    scale = float(np.max(np.abs(expected)))
    assert_allclose(moved.samples, expected, rtol=0, atol=1e-12 * scale)
    # Between the bands the spectrum is at the level of the tails, not of a fit.
    middle = (target.omega > 2.0e15) & (target.omega < 2.35e15)
    assert float(np.max(np.abs(moved.samples[..., middle]))) < 1e-12 * scale
    # A spectral zero with a sign change: the sum carries the complex value, so the
    # pi phase jump is exact where an unwrapped-phase interpolation would smear it.
    odd = plane.samples * (source.omega - source.omega0)[None, None, :]
    signed = FieldPlane(
        "modal",
        odd,
        source,
        plane.units,
        plane.basis,
        plane.reference,
        plane.geometry,
        plane.metric,
    )
    moved_odd, _ = regrid(signed, target)
    assert_allclose(
        moved_odd.samples,
        direct_sum(signed, target),
        rtol=0,
        atol=reference_budget(signed, target),
    )


def test_an_occupied_band_the_target_cannot_hold_is_refused_or_reported():
    plane = plane_of(gaussian(), envelope(limits=(500e-9, 1.6e-6)))
    # A field grid holds every frequency up to its Nyquist one, but its active band
    # here starts at twice 400 nm, the pulse's own carrier: about half is outside.
    narrow = field(limits=(300e-9, 400e-9))
    with pytest.raises(CouplingError, match="outside the target's active band"):
        regrid(plane, narrow)
    moved, report = regrid(plane, narrow, crop_band=True)
    assert report.band_loss > 0.1
    # Nothing restores the removed light.
    assert report.energy_out is not None and report.energy_in is not None
    assert report.energy_out < report.energy_in * (1 - 0.5 * report.band_loss)
    assert moved.energy() == report.energy_out


def test_a_band_crop_on_the_same_lattice_removes_what_it_reports():
    source = envelope(limits=(500e-9, 1.6e-6))
    # Equal fine dt and window, a different short-wavelength limit: one lattice whose
    # active band no longer holds the pulse's blue wing. The fine dt is the one to
    # match: the coarse dt of an oversampled grid is a multiple of it.
    target = EnvelopeGrid.from_limits(
        1.0, 800e-9, (850e-9, 1.6e-6), 1e-12, dt=source.dt_fine
    )
    assert np.array_equal(target.omega, source.omega)
    plane = plane_of(gaussian(), source)
    moved, report = regrid(plane, target, crop_band=True)
    assert report.method == "copy"
    assert report.band_loss > 0.01
    outside = ~target.active_mask
    assert not np.any(moved.samples[..., outside])
    # Inside the band the identity map is an exact structural contract.
    assert np.array_equal(moved.samples[..., ~outside], plane.samples[..., ~outside])
    # The ledger closes: the share reported outside the band is the energy that left,
    # to the rounding of two sums over the same few hundred bins.
    assert report.energy_in is not None and report.energy_out is not None
    assert report.energy_out == pytest.approx(
        report.energy_in * (1.0 - report.band_loss), rel=1e-12
    )
    port = InputPort(
        "modal",
        target,
        plane.basis,
        (1, 1, target.n_omega),
        PlaneGeometry(0.0),
        PlaneReference(),
        PlaneMetric("identity"),
    )
    launch = couple(moved, port, model=CouplingModel("same_basis")).launch
    assert np.array_equal(launch.samples, moved.samples)


@pytest.mark.parametrize("magnetic", [False, True], ids=["electric", "both"])
def test_a_band_crop_on_the_same_lattice_zeroes_the_nodal_fields_too(magnetic):
    source = envelope(limits=(500e-9, 1.6e-6))
    target = EnvelopeGrid.from_limits(
        1.0, 800e-9, (850e-9, 1.6e-6), 1e-12, dt=source.dt_fine
    )
    spectra = np.ones((2, 3, source.n_omega), complex)
    nodal = NodalField(
        np.zeros((2, 2)), np.ones(2), spectra, spectra.copy() if magnetic else None
    )
    plane = dataclasses.replace(plane_of(gaussian(), source), nodal=nodal)
    moved, report = regrid(plane, target, crop_band=True)
    assert report.method == "copy" and moved.nodal is not None
    band = target.active_mask
    fields = [moved.nodal.electric]
    if magnetic:
        assert moved.nodal.magnetic is not None
        fields.append(moved.nodal.magnetic)
    else:
        assert moved.nodal.magnetic is None
    for one in fields:
        assert np.array_equal(one[..., band], spectra[..., band])
        assert not np.any(one[..., ~band])


def test_a_window_that_cannot_hold_the_record_is_refused_or_cut():
    plane = plane_of(gaussian(t0=300e-15), envelope(1e-12))
    short = envelope(0.4e-12)
    with pytest.raises(CouplingError, match="outside the target window"):
        regrid(plane, short)
    _, report = regrid(plane, short, truncate=True)
    assert report.window_loss > 0.5 and report.truncated


@pytest.mark.parametrize("centre", [150e-15, 230e-15, 260e-15])
def test_what_a_cut_record_spreads_out_of_the_band_is_counted(centre):
    # The window ends at 264 fs. The target has the same samples in time and a carrier
    # between two bins, where the step at the end has a spectrum that its own bins miss.
    source = EnvelopeGrid.from_limits(0.1, 515e-9, (495e-9, 536e-9), 400e-15)
    target = moved_grid(source)
    assert np.array_equal(source.t, target.t)
    pulse = GaussianPulse(wavelength=515e-9, fwhm=37e-15, energy=1e-6, t0=centre)
    plane = plane_of(pulse, source)
    # The record at its samples, and its sum on every bin of the target's lattice.
    active = np.flatnonzero(np.abs(plane.samples[0, 0]) > 0)
    record = np.exp(-1j * np.outer(source.t, source.omega[active]))
    record = record @ plane.samples[0, 0, active] / source.n_t
    bins = np.arange(-(target.n_t // 2), (target.n_t + 1) // 2)
    omega = target.omega0 + target.d_omega * bins
    power = np.abs(record @ np.exp(1j * np.outer(source.t, omega))) ** 2
    held = target.omega[target.active_mask]
    beyond = np.sum(power[(omega < held.min()) | (omega > held.max())]) / np.sum(power)
    if centre == 150e-15:
        moved, report = regrid(plane, target)
        assert max(beyond, report.band_loss) < 1e-13
        assert moved.energy() == pytest.approx(plane.energy(), rel=1e-12)
        return
    assert beyond > 1e-4
    with pytest.raises(CouplingError, match="cut at the edge of its time window"):
        regrid(plane, target)
    for permission in ({"crop_band": True}, {"truncate": True}):
        moved, report = regrid(plane, target, **permission)
        assert report.band_loss == pytest.approx(beyond, rel=1e-9)
        assert report.window_loss == 0.0
        assert moved.energy() == pytest.approx(
            (1 - report.band_loss) * plane.energy(), rel=1e-12
        )


def test_a_nonlocalised_or_unknown_record_is_not_extended_without_truncation():
    grid = envelope(0.2e-12)
    edge = plane_of(GaussianPulse(wavelength=800e-9, fwhm=80e-15, energy=1e-6), grid)
    longer = envelope(1e-12)
    # A record cut by its window leaks across the band too; that loss is allowed
    # here so that the window's refusal is the one met.
    with pytest.raises(CouplingError, match="temporal collar"):
        regrid(edge, longer, crop_band=True)
    _, report = regrid(edge, longer, truncate=True, crop_band=True)
    assert report.edge_share > 1e-10
    unknown = plane_of(gaussian(), envelope(1e-12), exterior="unknown")
    with pytest.raises(CouplingError, match="exterior is unknown"):
        regrid(unknown, envelope(2e-12))
    # The same window is no extension, so an unknown exterior is not consulted.
    same, _ = regrid(unknown, envelope(1e-12), method="direct")
    assert same.exterior == "unknown"


def test_regrid_refuses_an_invalid_tolerance():
    plane = plane_of(gaussian(), envelope())
    with pytest.raises(CouplingError, match="tolerance"):
        regrid(plane, plane.grid, tolerance=1.0)


def test_regrid_refuses_an_unknown_method():
    with pytest.raises(CouplingError, match="method is 'auto' or 'direct'"):
        unchecked(regrid)(plane_of(gaussian(), envelope()), envelope(), method="all")


@pytest.mark.parametrize(
    ("pressure", "geometry", "there"),
    [
        (Linear(1.0, 5.0, 1.0), PlaneGeometry(0.5), 3.0),
        (JUMP, PlaneGeometry(0.5, side="before"), 1.0),
        (JUMP, PlaneGeometry(0.5, side="after"), 5.0),
    ],
)
def test_a_medium_that_varies_along_z_is_read_at_the_plane(pressure, geometry, there):
    pulse = SpatialPulse(gaussian(), 30e-6)
    space = RadialGrid(200e-6, 48)
    energies = []
    for medium, at in (
        (SpatialMedium("Ar", pressure), geometry),
        (SpatialMedium("Ar", there), PlaneGeometry(0.5)),
    ):
        plane = FieldPlane.from_pulse(pulse, envelope(), at, space=space, medium=medium)
        moved, _ = regrid(plane, envelope(2e-12))
        assert moved.energy() == pytest.approx(plane.energy(), rel=1e-9)
        energies.append(moved.metric.admittance)
    assert_allclose(energies[0], energies[1], rtol=1e-12)


def test_a_spatial_metric_follows_the_plane_to_its_new_lattice():
    source = FieldGrid.from_limits(1e-3, 800e-9, LIMITS, 400e-15)
    target = FieldGrid.from_limits(1e-3, 800e-9, LIMITS, 800e-15)
    space = RadialGrid(4e-4, 32)
    medium = SpatialMedium("Ar", 1.0)
    beam = SpatialPulse(gaussian(energy=3e-9), 6e-5)
    plane = FieldPlane.from_pulse(
        beam, source, PlaneGeometry(0.0), space=space, medium=medium
    )
    moved, report = regrid(plane, target)
    assert moved.metric.kind == "admittance" and moved.metric.flux is not None
    assert report.energy_out == pytest.approx(report.energy_in, rel=1e-10)
    bare = FieldPlane(
        plane.kind,
        plane.samples,
        plane.grid,
        plane.units,
        plane.basis,
        plane.reference,
        plane.geometry,
        PlaneMetric(
            "admittance",
            admittance=plane.metric.admittance,
            weights=plane.metric.weights,
            scale=plane.metric.scale,
            space=plane.metric.space,
        ),
    )
    unknown, report = regrid(bare, target)
    assert unknown.metric.kind == "unknown" and report.energy_out is None
    # A measure rebuilt from a file holds its coefficients and no medium to resolve
    # again on the new lattice.
    flux = plane.metric.flux
    assert flux is not None
    recorded = SpatialFlux(flux.grid, flux.space, None, 0.0, None, flux.coefficients)
    from_file = dataclasses.replace(
        bare, metric=dataclasses.replace(bare.metric, flux=recorded)
    )
    unknown, _ = regrid(from_file, target)
    assert unknown.metric.kind == "unknown"


# --- One lattice, two bands -----------------------------------------------------------


def _two_bands() -> tuple[FieldGrid, FieldGrid]:
    """One lattice with a band from 0.4 um to twice 0.9 um, and to twice 1.6 um."""
    narrow, wide = (field(4e-13, (450e-9, top)) for top in (0.9e-6, 1.6e-6))
    assert np.array_equal(narrow.omega, wide.omega)
    assert np.all(wide.active_mask[narrow.active_mask])
    assert np.sum(wide.active_mask) > np.sum(narrow.active_mask)
    return narrow, wide


def _spatial(grid, lit=None):
    """A radial beam in argon inside the narrow band, and light in the bin `lit`."""
    narrow, _ = _two_bands()
    beam = SpatialPulse(gaussian(energy=3e-9), 6e-5)
    plane = FieldPlane.from_pulse(
        beam,
        grid,
        PlaneGeometry(0.0),
        space=RadialGrid(4e-4, 32),
        medium=SpatialMedium("Ar", 1.0),
    )
    samples = np.where(narrow.active_mask, plane.samples, 0.0)
    if lit is not None:
        samples[0, 0, lit] = np.max(np.abs(samples))
    return dataclasses.replace(plane, samples=samples)


def _between() -> int:
    """The bin next to the narrow band, which the wide one holds."""
    narrow, wide = _two_bands()
    return int(np.flatnonzero(wide.active_mask & ~narrow.active_mask)[-1])


@pytest.mark.parametrize("method", ["auto", "direct"])
@pytest.mark.parametrize("widen", [True, False], ids=["widened", "narrowed"])
def test_a_spatial_metric_follows_the_plane_to_another_band(widen, method):
    narrow, wide = _two_bands()
    source, target = (narrow, wide) if widen else (wide, narrow)
    plane = _spatial(source)
    moved, report = regrid(plane, target, method=method)
    assert report.band_loss == 0.0
    # The same light in the same bins, to the rounding of two sums of 1e3 terms.
    assert report.energy_out == pytest.approx(report.energy_in, rel=1e-11)
    # The measure is that of a plane made there: the medium in every bin of the band.
    made = _spatial(target).metric.admittance
    assert moved.metric.admittance is not None and made is not None
    assert np.array_equal(moved.metric.admittance, made)
    assert moved.metric.flux is not None and moved.metric.flux.grid is target
    unchanged, _ = regrid(plane, source, method=method)
    assert unchanged.metric is plane.metric


@pytest.mark.parametrize(
    "target", [_two_bands()[1], field(8e-13, (450e-9, 1.6e-6))], ids=["same", "other"]
)
def test_light_off_the_plane_s_own_band_is_refused_or_counted(target):
    narrow, _ = _two_bands()
    lit = _between()
    plane = _spatial(narrow, lit)
    # The plane has no medium there, and says so rather than leave the light out.
    with pytest.raises(CouplingError, match="its own grid's active band"):
        plane.energy()
    with pytest.raises(CouplingError, match="the plane's own active band"):
        regrid(plane, target)
    moved, report = regrid(plane, target, crop_band=True)
    clean, _ = regrid(_spatial(narrow), target)
    # What stays is the plane without that light, to the sums' rounding.
    assert_allclose(
        moved.samples, clean.samples, rtol=0, atol=reference_budget(plane, target)
    )
    inside = _spatial(narrow).energy()
    assert (report.energy_in, report.energy_out) == pytest.approx(
        (inside, inside), rel=1e-10
    )
    weights = plane.metric.weights
    assert weights is not None
    power = np.einsum("j,jpk->k", weights, np.abs(plane.samples) ** 2)
    assert report.band_loss == pytest.approx(power[lit] / np.sum(power), rel=1e-12)


def test_light_off_both_bands_is_counted_once():
    narrow, wide = _two_bands()
    lit = int(np.flatnonzero(~wide.active_mask)[1])
    plane = _spatial(narrow, lit)
    with pytest.raises(CouplingError, match="the target's active band"):
        regrid(plane, wide)
    _, report = regrid(plane, wide, crop_band=True)
    assert 0.0 < report.band_loss < 1.0


def test_a_measure_without_a_medium_is_kept_on_its_own_lattice():
    narrow, wide = _two_bands()
    plane = _spatial(narrow)
    metric = dataclasses.replace(plane.metric, flux=None)
    moved, report = regrid(dataclasses.replace(plane, metric=metric), wide)
    # It is right where the plane holds light, and says nothing beyond.
    assert moved.metric is metric
    assert report.energy_out == pytest.approx(report.energy_in, rel=1e-13)
    lit = dataclasses.replace(_spatial(narrow, _between()), metric=metric)
    with pytest.raises(CouplingError, match="the plane's own active band"):
        regrid(lit, wide)


def _half_cut(plane, grid):
    """Shift a record by half its window and cut it, so that its spectrum spreads."""
    half = 0.5 * plane.grid.n_t * plane.grid.dt
    return regrid(plane, grid, delay=half, truncate=True)


def _at_the_edge(plane):
    """Return the plane with all its light in the lowest bin of the narrow band."""
    narrow, _ = _two_bands()
    lit = np.flatnonzero(narrow.active_mask)[0]
    samples = np.zeros_like(plane.samples)
    samples[..., lit] = 1.0
    return dataclasses.replace(plane, samples=samples)


@pytest.mark.parametrize("way", ["at once", "widened", "from a file"])
def test_a_table_is_not_kept_for_light_beyond_it(way, tmp_path):
    narrow, wide = _two_bands()
    live = _at_the_edge(_spatial(narrow))
    table = dataclasses.replace(
        live, medium=None, metric=dataclasses.replace(live.metric, flux=None)
    )
    assert table.energy() == live.energy()
    if way != "at once":
        live, table = (regrid(plane, wide)[0] for plane in (live, table))
        assert table.metric.kind == "admittance"
        assert table.energy() == pytest.approx(live.energy(), rel=1e-13)
    if way == "from a file":
        save_field_plane(table, tmp_path / "plane.h5")
        table = load_field_plane(tmp_path / "plane.h5")
    control, _ = _half_cut(live, wide)
    moved, report = _half_cut(table, wide)
    # The cut puts light where the table was never evaluated, and only the medium says
    # what it carries.
    assert np.array_equal(moved.samples, control.samples)
    spread = np.sum(np.abs(control.samples) ** 2, axis=(0, 1))
    assert np.sum(spread[~narrow.active_mask]) > 0.1 * np.sum(spread)
    assert control.energy() > 0.0
    assert moved.metric.kind == "unknown" and report.energy_out is None
    for measure in (moved.energy, moved.component_energy):
        with pytest.raises(CouplingError, match=r"load_field_plane\(path, medium="):
            measure()
    # A further conversion does not bring the measure back.
    assert regrid(moved, wide)[0].metric.kind == "unknown"


@pytest.mark.parametrize("kind", ["admittance", "gram", "profiles"])
def test_a_cut_on_an_unchanged_band_keeps_the_table(kind):
    narrow, _ = _two_bands()
    if kind == "admittance":
        plane = _spatial(narrow)
        metric = dataclasses.replace(plane.metric, flux=None)
        plane = dataclasses.replace(plane, metric=metric, medium=None)
    else:
        plane = _guided(narrow, kind)
    moved, report = _half_cut(_at_the_edge(plane), narrow)
    assert moved.metric is plane.metric and moved.profiles is plane.profiles
    assert report.energy_out is not None and report.energy_out > 0.0


def _guided(grid, kind):
    """A two-mode plane with a Gram as a guide records it, or with profiles."""
    band = grid.active_mask
    plane = plane_of(gaussian(), grid)
    samples = np.repeat(np.where(band, plane.samples, 0.0), 2, axis=0)
    plane = dataclasses.replace(plane, samples=samples)
    if kind == "gram":
        # The identity where the guide was not evaluated, off its band.
        gram = np.repeat(np.eye(2, dtype=complex)[:, :, None], grid.n_omega, axis=2)
        gram[0, 1, band] = gram[1, 0, band] = 0.1
        covered = np.repeat(band[None], 2, axis=0)
        metric = PlaneMetric("dense", matrix=gram, covered=covered)
        return dataclasses.replace(plane, metric=metric)
    modes = [MarcatiliMode(75e-6, "Ar", 1.0, m=m) for m in (1, 2)]
    return dataclasses.replace(plane, profiles=ScalarModeBasis.from_modes(modes, grid))


@pytest.mark.parametrize("way", ["at once", "widened", "from a file"])
def test_a_guide_s_tables_are_not_kept_for_light_beyond_them(way, tmp_path):
    narrow, wide = _two_bands()
    gram, profiled = (_at_the_edge(_guided(narrow, k)) for k in ("gram", "profiles"))
    if way != "at once":
        gram, profiled = (regrid(plane, wide)[0] for plane in (gram, profiled))
        assert gram.metric.kind == "dense" and profiled.profiles is not None
    if way == "from a file":
        for name, plane in (("gram", gram), ("profiles", profiled)):
            save_field_plane(plane, tmp_path / name)
        gram, profiled = (load_field_plane(tmp_path / k) for k in ("gram", "profiles"))
    moved, report = _half_cut(gram, wide)
    assert moved.metric.kind == "unknown" and report.energy_out is None
    with pytest.raises(CouplingError, match="Gram"):
        moved.energy()
    # Mode powers are still measured, but the modes' fields are not known there.
    moved, report = _half_cut(profiled, wide)
    assert moved.profiles is None and report.energy_out is not None
    assert "profiles left out" in moved.provenance.history[-1]


@pytest.mark.parametrize("record", ["evaluated", "stated"])
def test_a_gram_that_is_the_identity_in_one_bin_is_kept(record):
    # Two modes may be orthogonal at one frequency and overlap at the others.
    narrow, _ = _two_bands()
    plane = _at_the_edge(_guided(narrow, "gram"))
    lit = int(np.flatnonzero(np.any(plane.samples, axis=(0, 1)))[0])
    matrix = np.array(plane.metric.matrix)
    matrix[:, :, lit] = np.eye(2)
    covered = plane.metric.covered if record == "evaluated" else None
    metric = PlaneMetric("dense", matrix=matrix, covered=covered)
    plane = dataclasses.replace(plane, metric=metric)
    moved, report = regrid(plane, narrow, phase=0.2)
    assert report.method == "direct" and moved.metric is metric
    assert report.energy_out == pytest.approx(plane.energy(), rel=1e-12)


def test_a_stated_gram_covers_every_bin():
    narrow, wide = _two_bands()
    ones = PlaneMetric("dense", matrix=np.ones((1, 1, narrow.n_omega), complex))
    plane = _at_the_edge(plane_of(gaussian(), narrow, metric=ones))
    assert _half_cut(plane, wide)[0].metric is ones


def test_a_guide_s_gram_measures_no_light_off_its_own_band():
    narrow, wide = _two_bands()
    plane = plane_of(gaussian(), narrow)
    samples = np.where(narrow.active_mask, plane.samples, 0.0)
    samples[0, 0, _between()] = np.max(np.abs(samples))
    gram = np.where(narrow.active_mask, 1.0 + 0j, 0.0)[None, None, :]
    dense = dataclasses.replace(
        plane, samples=samples, metric=PlaneMetric("dense", matrix=gram)
    )
    with pytest.raises(CouplingError, match="the plane's own active band"):
        regrid(dense, wide)


@pytest.mark.parametrize("kind", ["identity", "unknown"])
def test_a_metric_of_no_band_carries_all_the_light(kind):
    # Powers need no medium, and an unknown measure reads none of the light as zero.
    narrow, wide = _two_bands()
    plane = plane_of(gaussian(), narrow)
    samples = np.where(narrow.active_mask, plane.samples, 0.0)
    samples[0, 0, _between()] = np.max(np.abs(samples))
    metric = PlaneMetric(kind, reason="a test" if kind == "unknown" else "")
    plane = dataclasses.replace(plane, samples=samples, metric=metric)
    moved, report = regrid(plane, wide)
    assert np.array_equal(moved.samples, samples)
    assert moved.metric is metric and report.band_loss == 0.0
    assert report.energy_in == report.energy_out


def _analytic_plane(grid):
    """A Gaussian beam sampled in a window that misses a share of it."""

    def beam(r, omega):
        spectral = np.exp(-(((omega - grid.omega0) * 2e-14) ** 2))
        return np.exp(-((r / 48e-6) ** 2))[:, None] * spectral[None, :]

    return FieldPlane.from_analytic(
        grid,
        PlaneGeometry(0.0),
        beam,
        space=RadialGrid(81e-6, 36),
        medium=SpatialMedium(),
    )


@pytest.mark.parametrize("change", [{}, {"phase": 0.3}, {"method": "direct"}])
def test_an_analytic_plane_keeps_the_error_of_its_window(change):
    # The transverse nodes are the same, so what they miss is.
    plane = _analytic_plane(envelope())
    assert plane.analytic is not None and plane.analytic.error > 1e-3
    moved, _ = regrid(plane, plane.grid, **change)
    assert moved.analytic is not None
    assert moved.analytic.error == pytest.approx(plane.analytic.error, rel=1e-9)


def test_an_analytic_plane_s_error_is_of_the_energy_that_is_left():
    plane = _analytic_plane(envelope())
    assert plane.analytic is not None
    red = envelope(wavelength=1e-6, limits=(880e-9, 1.2e-6))
    moved, report = regrid(plane, red, crop_band=True)
    assert moved.analytic is not None and 0.1 < report.band_loss < 0.9
    assert moved.analytic.error == pytest.approx(
        plane.analytic.error / (1 - report.band_loss), rel=1e-12
    )


def test_a_zero_plane_moves_to_zero_with_nothing_lost():
    source = envelope()
    basis = PlaneBasis("modal", basis_identity("modal", {"modes": ["test"]}))
    plane = FieldPlane.from_samples(
        np.zeros((1, 1, source.n_omega), complex),
        source,
        PlaneGeometry(0.0),
        exterior="zero",
        basis=basis,
    )
    moved, report = regrid(plane, envelope(trange=2e-12, limits=(500e-9, 1.5e-6)))
    # An empty record has no norm to share: no loss is reported, and the sum of
    # zeros is exactly zero.
    assert report.method == "direct" and report.record_norm == 0.0
    assert report.band_loss == 0.0 and report.window_loss == 0.0
    assert not np.any(moved.samples)
