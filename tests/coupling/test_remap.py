# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Temporal remapping of a field plane against the direct finite-time sum (SEP 31)."""

import dataclasses

import numpy as np
import pytest
from numpy.testing import assert_allclose

from solprop.coupling import (
    CouplingModel,
    FieldPlane,
    InputPort,
    NodalField,
    PlaneBasis,
    PlaneGeometry,
    PlaneMetric,
    PlaneReference,
    basis_identity,
    couple,
    regrid,
)
from solprop.exceptions import CouplingError
from solprop.fourier import spectrum_to_optics
from solprop.grid import EnvelopeGrid, FieldGrid, RadialGrid
from solprop.pulses import GaussianPulse, PulseSum, SpatialPulse
from solprop.spatial import SpatialFlux, SpatialMedium

EPS = np.finfo(float).eps
LIMITS = (600e-9, 1.2e-6)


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
    # The plane has no medium there, and does not see the light it holds.
    assert plane.energy() == _spatial(narrow).energy()
    with pytest.raises(CouplingError, match="the plane's own active band"):
        regrid(plane, target)
    moved, report = regrid(plane, target, crop_band=True)
    clean, _ = regrid(_spatial(narrow), target)
    # What stays is the plane without that light, to the sums' rounding.
    assert_allclose(
        moved.samples, clean.samples, rtol=0, atol=reference_budget(plane, target)
    )
    assert report.energy_out == pytest.approx(plane.energy(), rel=1e-10)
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
