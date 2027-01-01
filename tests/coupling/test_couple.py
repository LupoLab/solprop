# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The coupling models of ``couple`` against analytic and independent references.

SEP 31 sections 4.3, 4.4 and 7: the Gaussian overlap formulas, an independent
Gaussian--Bessel quadrature, nested mode sets with domain, quadrature and modal
refinement kept apart, poor and zero capture with nothing restored, rotated
degenerate bases, coherent interference and gauge invariance, a change of capillary
radius by direct overlap and by synthesis then projection, the passive-map
certificate, and the refusals. A propagation is ten steps at most.
"""

import dataclasses
import itertools
import math
import warnings
from collections.abc import Sequence

import numpy as np
import pytest
from scipy.special import j0, j1, jn_zeros

from builders import axial_field_excess
from plate_cases import GLASS
from solprop import fourier
from solprop.constants import EPS0, C
from solprop.coupling import (
    CAPILLARY_ENVELOPE,
    STEP_INDEX_BEAM_ENVELOPE,
    STEP_INDEX_ENVELOPE,
    Alignment,
    BasisChange,
    CouplingModel,
    FieldPlane,
    InputPort,
    LinearPlate,
    Mirror,
    Outcouple,
    PlaneBasis,
    PlaneGeometry,
    PlaneMetric,
    PlaneReference,
    Recentre,
    ScalarModeBasis,
    basis_identity,
    couple,
    transport,
)
from solprop.coupling.coupler import (
    _contrast_items,
    _gain_item,
    _highest_order,
    _on_port_axis,
    _whitened_extremes,
)
from solprop.coupling.models import cone_angle, radial_rule
from solprop.driver import Simulation, SimulationSettings
from solprop.exceptions import CouplingError, OffAxisWarning
from solprop.grid import FieldGrid, FreeGrid, LineGrid, RadialGrid
from solprop.modes import MarcatiliMode, Mode, StepIndexMode
from solprop.modes.collection import ModeCollection
from solprop.processing import field_plane
from solprop.profiles import PressureGradient
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.spatial import SpatialMedium
from solprop.stepper import PIController
from solprop.translate.routes import flux_of

RADIUS = 75e-6
PRESSURE = 3.0
GRID = {
    "wavelength": 800e-9,
    "wavelength_limits": (700e-9, 920e-9),
    "trange": 200e-15,
}
MEDIUM = SpatialMedium("Ar", PRESSURE)
SCALAR_BUDGET = 0.05
SCALAR = CouplingModel("scalar_paraxial", model_error=SCALAR_BUDGET)
SAME = CouplingModel("same_basis")


def capillary(radius: float = RADIUS, modes: int | Sequence[Mode] = 4) -> Simulation:
    """Return a short argon capillary simulation on the tests' envelope grid."""
    return Simulation.from_capillary(
        radius,
        1e-4,
        "Ar",
        PRESSURE,
        modes=modes,
        n_save=2,
        noise=None,
        envelope=True,
        energy=1e-6,
        fwhm=30e-15,
        **GRID,
    )


@pytest.fixture(scope="module")
def port():
    """The 75 um capillary's port with four HE1m modes."""
    return capillary().input_port()


def spectral(grid, omega):
    """Return a 30 fs Gaussian spectrum about the carrier, V s/m per unit field."""
    width = 30e-15 / (2 * math.sqrt(math.log(2)))
    return 1e-9 * np.exp(-(((omega - grid.omega0) * width) ** 2) / 2)


def radial_beam(grid, waist):
    """Return an x-polarised Gaussian of 1/e field radius `waist` on a radial grid."""

    def field(r, omega):
        return np.exp(-((r / waist) ** 2))[:, None] * spectral(grid, omega)[None, :]

    return field


def cartesian_beam(
    grid, waist, *, shift=0.0, tilt=0.0, curvature=math.inf, jones=(1, 0)
):
    """Return a displaced, tilted, curved Gaussian on a Cartesian grid.

    The field is ``exp(-((x - d)^2 + y^2)/w^2) exp(i k tilt x) exp(-i k r^2 / 2R)``,
    in the optics convention, with Jones vector ``jones``.
    """

    def field(x, y, omega):
        k = omega / C
        spatial = np.exp(-((x - shift) ** 2 + y**2) / waist**2)[:, None]
        phase = np.exp(1j * np.outer(x, k) * tilt)
        if math.isfinite(curvature):
            phase = phase * np.exp(-1j * np.outer(x**2 + y**2, k) / (2 * curvature))
        values = spatial * phase * spectral(grid, omega)[None, :]
        return np.stack([jones[0] * values, jones[1] * values], axis=1)

    return field


def shares(result, grid):
    """Return each launched channel's energy over the incident energy, all bins."""
    weights = fourier.energy_weights(grid.n_omega, grid.dt, kind=grid.kind)
    launched = np.sum(weights * np.abs(result.launch.samples[:, 0, :]) ** 2, axis=1)
    return launched / result.report.incident_energy


# ------------------------------------------------------------- analytic overlaps


def gaussian_efficiency(w1, w2, shift, tilt_kappa, curvature_k=0.0):
    """Return the section 4.4 capture of two scalar Gaussians, in closed form."""
    a1 = 1 / w1**2
    a2 = 1 / w2**2 + 1j * curvature_k
    aligned = 4 * a1 * a2.real / abs(np.conj(a1) + a2) ** 2
    if curvature_k == 0.0:
        aligned = (2 * w1 * w2 / (w1**2 + w2**2)) ** 2
    return (
        aligned
        * math.exp(-2 * shift**2 / (w1**2 + w2**2))
        * math.exp(-(tilt_kappa**2) * w1**2 * w2**2 / (2 * (w1**2 + w2**2)))
    )


@pytest.mark.parametrize(
    ("w2", "shift", "tilt", "curvature"),
    [
        pytest.param(30e-6, 0.0, 0.0, math.inf, marks=pytest.mark.medium),
        (45e-6, 0.0, 0.0, math.inf),
        (30e-6, 12e-6, 0.0, math.inf),
        pytest.param(30e-6, 0.0, 4e-3, math.inf, marks=pytest.mark.medium),
        (30e-6, 0.0, 0.0, 0.02),
    ],
)
def test_the_gaussian_overlap_formulas_hold_against_direct_integration(
    port, w2, shift, tilt, curvature
):
    """Waist, displacement, tilt and curvature: formula, direct sum, plane overlap.

    The closed forms of section 4.4 are checked against a direct two-dimensional
    sum over a fine grid, and the same overlap of two sampled Cartesian planes
    (``FieldPlane.from_analytic``) in their spectral quadrature checks the sampling,
    the sign of the tilt phase and the amplitude.
    """
    grid = port.grid
    w1 = 30e-6
    k_bin = int(np.argmin(np.abs(grid.omega - grid.omega0)))
    k = float(grid.omega[k_bin]) / C
    curvature_k = 0.0 if not math.isfinite(curvature) else k / (2 * curvature)
    formula = gaussian_efficiency(w1, w2, shift, k * tilt, curvature_k)
    axis = np.linspace(-300e-6, 300e-6, 1201)
    x, y = np.meshgrid(axis, axis)
    u1 = np.exp(-(x**2 + y**2) / w1**2)
    u2 = np.exp(-((x - shift) ** 2 + y**2) / w2**2) * np.exp(1j * k * tilt * x)
    u2 = u2 * np.exp(-1j * curvature_k * (x**2 + y**2))
    direct = abs(np.sum(u1.conj() * u2)) ** 2 / (
        np.sum(abs(u1) ** 2) * np.sum(abs(u2) ** 2)
    )
    # A uniform sum of rapidly decaying Gaussians is spectrally accurate.
    assert direct == pytest.approx(formula, rel=1e-10, abs=1e-14)
    space = FreeGrid(300e-6, 128, 300e-6, 128)
    index = np.where(grid.omega > 0, 1.0, 0.0)
    first = FieldPlane.from_analytic(
        grid, PlaneGeometry(0.0), cartesian_beam(grid, w1), space=space, index=index
    )
    second = FieldPlane.from_analytic(
        grid,
        PlaneGeometry(0.0),
        cartesian_beam(grid, w2, shift=shift, tilt=tilt, curvature=curvature),
        space=space,
        index=index,
    )
    weights = space.spectral_weights
    a = fourier.spectrum_to_internal(first.samples, kind=grid.kind)[:, 0, k_bin]
    b = fourier.spectrum_to_internal(second.samples, kind=grid.kind)[:, 0, k_bin]
    planar = abs(np.sum(weights * a.conj() * b)) ** 2 / (
        np.sum(weights * abs(a) ** 2) * np.sum(weights * abs(b) ** 2)
    )
    # Both beams decay far inside the window and are resolved by its spacing.
    assert planar == pytest.approx(formula, rel=1e-9, abs=1e-12)


def bessel_shares(waist, modes):
    """Return each HE1m's captured share of a Gaussian by direct quadrature.

    ``s_m = |2 pi int_0^a r v_m u dr|^2`` with ``v_m = J0(u_m r/a)/(sqrt(pi) a
    |J1(u_m)|)`` and the Gaussian normalised over the whole plane (section 4.4),
    on one 400-node Gauss--Legendre rule over the core: the integrand is smooth
    there, with at most four oscillations, so the rule is exact to rounding.
    """
    gaussian_norm = math.sqrt(2 / (math.pi * waist**2))
    nodes, weights = np.polynomial.legendre.leggauss(400)
    r = 0.5 * RADIUS * (nodes + 1.0)
    w = 0.5 * RADIUS * weights
    values = []
    for zero in jn_zeros(0, modes):
        norm = 1 / (math.sqrt(math.pi) * RADIUS * abs(j1(zero)))
        integrand = r * norm * j0(zero * r / RADIUS) * np.exp(-((r / waist) ** 2))
        values.append((2 * math.pi * gaussian_norm * float(np.sum(w * integrand))) ** 2)
    return np.array(values)


@pytest.mark.parametrize("ratio", [0.3, 0.5, 0.7, 1.0])
def test_gaussian_bessel_capture_agrees_with_an_independent_quadrature(port, ratio):
    """The scalar model's HE1m shares against direct Gaussian--Bessel integrals.

    The captured share in the common metric (``n_ref/Re n_eff`` times the
    launched share) at the carrier bin is the overlap squared, mode by mode. At
    w/a = 0.5 the fundamental takes about 0.906 and the next mode 0.092 (SEP 31,
    section 8.1): a check, not a target.
    """
    grid = port.grid
    waist = ratio * RADIUS
    plane = FieldPlane.from_analytic(
        grid,
        PlaneGeometry(0.0),
        radial_beam(grid, waist),
        space=RadialGrid(8 * waist, 256),
        medium=MEDIUM,
    )
    result = couple(plane, port, model=SCALAR)
    k_bin = int(np.argmin(np.abs(grid.omega - grid.omega0)))
    profiles = port.profiles
    assert profiles is not None
    weights = fourier.energy_weights(grid.n_omega, grid.dt, kind=grid.kind)
    captured = (
        weights[k_bin]
        * port.reference_index[k_bin]
        / profiles.effective_index[:, k_bin]
        * np.abs(result.launch.samples[:, 0, k_bin]) ** 2
        / result.report.incident[k_bin]
    )
    expected = bessel_shares(waist, port.shape[0])
    # quad at 1e-13 relative, and the plane resolves the beam to rounding.
    np.testing.assert_allclose(captured, expected, rtol=0.0, atol=1e-11)
    if ratio == 0.5:
        assert captured[0] == pytest.approx(0.906, abs=1e-3)
        assert captured[1] == pytest.approx(0.092, abs=1e-3)
    assert result.report.budget <= SCALAR_BUDGET


# ------------------------------------------------------------------- refinement


def test_nested_mode_sets_domain_and_quadrature_converge_separately():
    """Modal span, transverse window and node count are refined one at a time.

    Orthogonal profiles make each mode's share independent of the set it sits in:
    a larger nested set adds shares and changes none (to rounding). Doubling the
    window at the same spacing changes the shares by the domain check's size, and
    doubling the nodes in the same window by the resolution check's.
    """
    ports = [capillary(modes=count).input_port() for count in (2, 4, 6)]
    grid = ports[0].grid
    waist = 0.6 * RADIUS
    plane = FieldPlane.from_analytic(
        grid,
        PlaneGeometry(0.0),
        radial_beam(grid, waist),
        space=RadialGrid(6 * waist, 192),
        medium=MEDIUM,
    )
    sets = [shares(couple(plane, one, model=SCALAR), grid) for one in ports]
    for smaller, larger in itertools.pairwise(sets):
        np.testing.assert_allclose(larger[: smaller.size], smaller, rtol=1e-12)
        assert np.sum(larger) > np.sum(smaller)
    wider = FieldPlane.from_analytic(
        grid,
        PlaneGeometry(0.0),
        radial_beam(grid, waist),
        space=RadialGrid(12 * waist, 384),
        medium=MEDIUM,
    )
    finer = FieldPlane.from_analytic(
        grid,
        PlaneGeometry(0.0),
        radial_beam(grid, waist),
        space=RadialGrid(6 * waist, 384),
        medium=MEDIUM,
    )
    analytic = plane.analytic
    assert analytic is not None
    for other in (wider, finer):
        changed = shares(couple(other, ports[1], model=SCALAR), grid)
        # The window holds the beam to exp(-72) in intensity and its nodes resolve
        # it, so each refinement moves the shares by rounding of the reductions.
        np.testing.assert_allclose(changed, sets[1], rtol=0.0, atol=1e-12)
    assert analytic.domain_change < 1e-12
    assert analytic.resolution_change < 1e-12


# --------------------------------------------------------------- poor and zero


def test_poor_and_zero_capture_restore_no_energy(port):
    """A wide beam launches its small captured share; zero fields launch zero.

    The uncaptured energy is the incident minus the captured, unclipped and
    nonnegative in the common metric; a y-polarised beam into x-polarised modes is
    an exact zero launch with a zero efficiency, and a zero field a zero launch
    whose efficiency is undefined.
    """
    grid = port.grid
    space = FreeGrid(1.2e-3, 128, 1.2e-3, 128)
    wide = FieldPlane.from_analytic(
        grid,
        PlaneGeometry(0.0),
        cartesian_beam(grid, 4 * RADIUS),
        space=space,
        medium=MEDIUM,
    )
    result = couple(wide, port, model=CouplingModel("scalar_paraxial", model_error=0.1))
    report = result.report
    assert report.efficiency is not None and report.efficiency < 0.15
    uncaptured = report.uncaptured
    assert uncaptured is not None and report.captured is not None
    np.testing.assert_array_equal(uncaptured, report.incident - report.captured)
    assert np.all(uncaptured >= -1e-12 * np.max(report.incident))
    assert report.launched_energy < report.incident_energy
    crossed = FieldPlane.from_analytic(
        grid,
        PlaneGeometry(0.0),
        cartesian_beam(grid, 0.6 * RADIUS, jones=(0, 1)),
        space=FreeGrid(300e-6, 64, 300e-6, 64),
        medium=MEDIUM,
    )
    zero = couple(crossed, port, model=SCALAR)
    assert np.all(zero.launch.samples == 0.0)
    assert zero.report.efficiency == 0.0
    assert zero.report.incident_energy > 0.0

    def nothing(x, y, omega):
        return np.zeros((x.size, omega.size))

    empty = FieldPlane.from_analytic(
        grid,
        PlaneGeometry(0.0),
        nothing,
        space=FreeGrid(300e-6, 32, 300e-6, 32),
        medium=MEDIUM,
    )
    blank = couple(empty, port, model=SCALAR)
    assert np.all(blank.launch.samples == 0.0)
    assert blank.report.efficiency is None
    assert "undefined" in str(blank.report)


# ------------------------------------------------------- bases, gauge, coherence


def handmade_port(modes, grid):
    """Return a modal port of hand-chosen capillary modes, admitting scalar fits."""
    profiles = ScalarModeBasis.from_modes(modes, grid)
    return InputPort(
        "modal",
        grid,
        PlaneBasis("modal", basis_identity("modal", {"labels": list(profiles.labels)})),
        (len(modes), 1, grid.n_omega),
        PlaneGeometry(0.0),
        PlaneReference(),
        PlaneMetric("identity"),
        profiles.core_index,
        models=("same_basis", "scalar_paraxial"),
        profiles=profiles,
    )


def test_a_rotated_degenerate_basis_shares_the_same_total(port):
    """An x-polarised beam enters x alone, or splits evenly over a rotated pair.

    The launched total is the same in either basis to rounding: what is fitted is
    the field.
    """
    grid = port.grid
    straight = [
        MarcatiliMode(RADIUS, "Ar", PRESSURE, phi=phi) for phi in (0.0, math.pi / 2)
    ]
    rotated = [
        MarcatiliMode(RADIUS, "Ar", PRESSURE, phi=phi)
        for phi in (math.pi / 4, 3 * math.pi / 4)
    ]
    plane = FieldPlane.from_analytic(
        grid,
        PlaneGeometry(0.0),
        cartesian_beam(grid, 0.6 * RADIUS),
        space=FreeGrid(300e-6, 64, 300e-6, 64),
        medium=MEDIUM,
    )
    first = couple(plane, handmade_port(straight, grid), model=SCALAR)
    second = couple(plane, handmade_port(rotated, grid), model=SCALAR)
    a, b = shares(first, grid), shares(second, grid)
    # The crossed polarisation's share is the Cartesian sampling's rounding squared.
    assert a[1] < 1e-30
    assert b[0] == pytest.approx(b[1], rel=1e-12)
    assert np.sum(b) == pytest.approx(np.sum(a), rel=1e-12)


def modal_plane(simulation, coefficients):
    """Return a modal plane of given coefficients with a simulation's profiles."""
    grid = simulation.grid
    profiles = ScalarModeBasis.from_modes(simulation.modes, grid)
    samples = np.zeros((profiles.n_modes, 1, grid.n_omega), dtype=complex)
    envelope = np.sqrt(spectral(grid, grid.omega) / 1e-9) * grid.active_mask
    samples[:, 0, :] = np.asarray(coefficients)[:, None] * envelope[None, :]
    return FieldPlane.from_samples(
        samples,
        grid,
        PlaneGeometry(0.0),
        exterior="zero",
        basis=PlaneBasis("modal", "0" * 64, profiles.labels),
        profiles=profiles,
    )


def test_coherent_modes_interfere_and_a_gauge_change_leaves_the_field(port):
    """Two coherent source modes add as fields; flipping a profile's sign does not.

    The launch is linear in the source coefficients, so the two-mode launch is the
    sum of the single-mode ones and its energy is not the sum of theirs; a source
    profile set whose Jones vector and coefficient are both negated is the same
    physical field and launches identically.
    """
    source = capillary(radius=60e-6, modes=2)
    target = capillary(radius=RADIUS, modes=4).input_port()
    both = couple(modal_plane(source, [1.0, 0.7]), target, model=SCALAR)
    first = couple(modal_plane(source, [1.0, 0.0]), target, model=SCALAR)
    second = couple(modal_plane(source, [0.0, 0.7]), target, model=SCALAR)
    np.testing.assert_allclose(
        both.launch.samples,
        first.launch.samples + second.launch.samples,
        rtol=0.0,
        atol=1e-12 * np.max(np.abs(both.launch.samples)),
    )
    # Orthogonal source modes keep their total; the target fundamental's share is
    # where they interfere, and a sign of the second mode moves it.
    grid = target.grid
    fundamental = shares(both, grid)[0]
    separate = shares(first, grid)[0] + shares(second, grid)[0]
    assert abs(fundamental - separate) > 1e-3 * separate
    opposite = couple(modal_plane(source, [1.0, -0.7]), target, model=SCALAR)
    assert shares(opposite, grid)[0] != pytest.approx(fundamental, rel=1e-3)
    plane = modal_plane(source, [1.0, 0.7])
    profiles = cast_profiles(plane)
    flipped = dataclasses.replace(
        profiles, jones=profiles.jones * np.array([[-1.0], [1.0]])
    )
    negated = np.array(plane.samples)
    negated[0] *= -1.0
    gauged = dataclasses.replace(plane, samples=negated, profiles=flipped)
    np.testing.assert_allclose(
        couple(gauged, target, model=SCALAR).launch.samples,
        both.launch.samples,
        rtol=0.0,
        atol=1e-13 * np.max(np.abs(both.launch.samples)),
    )


def cast_profiles(plane):
    """Return a plane's profiles, asserting it has them."""
    assert plane.profiles is not None
    return plane.profiles


def identity_of(plane):
    """Return a plane's basis identity, asserting it is known."""
    assert plane.basis.identity is not None
    return plane.basis.identity


def test_a_declared_basis_change_relabels_without_changing_energy(port):
    """``same_basis`` relabels with a unitary change and refuses a non-unitary one."""
    grid = port.grid
    source = capillary(modes=2)
    plane = modal_plane(source, [1.0, 0.5])
    target_identity = basis_identity("modal", {"rotated": True})
    target = dataclasses.replace(
        source.input_port(),
        basis=PlaneBasis("modal", target_identity),
    )
    angle = 0.3
    unitary = np.array(
        [[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]]
    ) * np.exp(0.2j)
    model = CouplingModel(
        "same_basis",
        basis_change=BasisChange(unitary, identity_of(plane), target_identity),
    )
    result = couple(plane, target, model=model)
    assert result.report.launched_energy == pytest.approx(
        result.report.incident_energy, rel=1e-13
    )
    np.testing.assert_allclose(
        result.launch.samples[:, 0, :], unitary @ plane.samples[:, 0, :], rtol=1e-14
    )
    stretched = CouplingModel(
        "same_basis",
        basis_change=BasisChange(1.01 * unitary, identity_of(plane), target_identity),
    )
    with pytest.raises(CouplingError, match="does not preserve energy"):
        couple(plane, target, model=stretched)
    other = CouplingModel(
        "same_basis",
        basis_change=BasisChange(unitary, "1" * 64, target_identity),
    )
    with pytest.raises(CouplingError, match="another pair of bases"):
        couple(plane, target, model=other)
    del grid


def test_a_declared_change_per_bin_relabels_and_one_of_another_shape_is_refused(
    port,
):
    """A frequency-dependent gauge is applied bin by bin; a mismatched one refuses.

    A gauge ``exp(i phi(omega))`` on each mode is a relabelling at every bin, so the
    launch is the plane's times it and the energy is unchanged; the exact report
    names no budget. A change of the wrong size, a change into the wrong number of
    bins, and a change from a spatial plane, whose metric is not modal, are refused.
    """
    grid = port.grid
    source = capillary(modes=2)
    plane = modal_plane(source, [1.0, 0.5])
    target_identity = basis_identity("modal", {"gauged": True})
    target = dataclasses.replace(
        source.input_port(), basis=PlaneBasis("modal", target_identity)
    )
    phase = np.exp(1j * np.linspace(-1.0, 1.0, grid.n_omega))
    gauge = np.zeros((2, 2, grid.n_omega), dtype=complex)
    gauge[0, 0], gauge[1, 1] = phase, phase.conj()

    known = identity_of(plane)

    def declared(matrix, source_identity=known):
        return CouplingModel(
            "same_basis",
            basis_change=BasisChange(matrix, source_identity, target_identity),
        )

    result = couple(plane, target, model=declared(gauge))
    np.testing.assert_allclose(
        result.launch.samples[:, 0, :],
        np.einsum("tsw,sw->tw", gauge, plane.samples[:, 0, :]),
        rtol=1e-14,
    )
    assert result.report.launched_energy == pytest.approx(
        result.report.incident_energy, rel=1e-13
    )
    text = str(result.report)
    assert "same_basis" in text and "budget" not in text
    with pytest.raises(CouplingError, match="maps 3 columns to 3"):
        couple(plane, target, model=declared(np.eye(3, dtype=complex)))
    with pytest.raises(CouplingError, match=rf"has 5 bins, not {grid.n_omega}"):
        couple(plane, target, model=declared(gauge[:, :, :5]))
    beam = FieldPlane.from_analytic(
        grid,
        PlaneGeometry(0.0),
        radial_beam(grid, 0.5 * RADIUS),
        space=RadialGrid(300e-6, 64),
        medium=MEDIUM,
    )
    columns = np.zeros((4, 64), dtype=complex)
    columns[:, :4] = np.eye(4)
    relabel = CouplingModel(
        "same_basis",
        basis_change=BasisChange(columns, identity_of(beam), port.basis.identity),
    )
    with pytest.raises(CouplingError, match="identity or dense, got admittance"):
        couple(beam, port, model=relabel)


def test_a_complex_change_between_overlapping_bases_is_told_from_its_conjugate(port):
    """The Grams of two bases related by c' = M c obey M^H Q' M = Q, bin by bin."""
    n_omega = port.grid.n_omega
    rng = np.random.default_rng(5)
    parts = rng.normal(size=(2, 3, 2, 2, n_omega))
    change, seed, _ = np.moveaxis(parts[0] + 1j * parts[1], 0, 0)
    change = change + 3 * np.eye(2)[:, :, None]
    target_gram = np.einsum("abw,cbw->acw", seed, seed.conj())
    target_gram = target_gram + np.eye(2)[:, :, None]
    source_gram = np.einsum("baw,bcw,cdw->adw", change.conj(), target_gram, change)
    source = capillary(modes=2)
    plane = dataclasses.replace(
        modal_plane(source, [1.0, 0.5j]),
        metric=PlaneMetric("dense", matrix=source_gram),
        profiles=None,
    )
    changed = basis_identity("modal", {"changed": True})
    target = dataclasses.replace(
        source.input_port(),
        basis=PlaneBasis("modal", changed),
        metric=PlaneMetric("dense", matrix=target_gram),
    )

    def launched(matrix):
        declared = BasisChange(matrix, identity_of(plane), changed)
        model = CouplingModel("same_basis", basis_change=declared)
        return couple(plane, target, model=model)

    result = launched(change)
    np.testing.assert_allclose(
        result.launch.samples[:, 0],
        np.einsum("tsw,sw->tw", change, plane.samples[:, 0]),
        rtol=1e-13,
    )
    assert result.report.launched_energy == pytest.approx(plane.energy(), rel=1e-12)
    for wrong in (change.conj(), np.swapaxes(change, 0, 1)):
        with pytest.raises(CouplingError):
            launched(wrong)


def test_an_exact_copy_and_a_report_refuse_inconsistent_shapes(port):
    """A plane of the port's basis but not its shape is no copy; a report's per-bin
    arrays are finite."""
    grid = port.grid
    short = FieldPlane.from_samples(
        np.zeros((3, 1, grid.n_omega), dtype=complex),
        grid,
        PlaneGeometry(0.0),
        exterior="zero",
        basis=port.basis,
    )
    with pytest.raises(CouplingError, match=r"shape \(3, 1, \d+\) is not the port's"):
        couple(short, port, model=SAME)
    beam = FieldPlane.from_analytic(
        grid,
        PlaneGeometry(0.0),
        radial_beam(grid, 0.5 * RADIUS),
        space=RadialGrid(300e-6, 128),
        medium=MEDIUM,
    )
    report = couple(beam, port, model=SCALAR).report
    spoiled = np.array(report.incident)
    spoiled[0] = np.nan
    with pytest.raises(CouplingError, match="incident is finite, one value per bin"):
        dataclasses.replace(report, incident=spoiled)


def test_a_spatial_plane_without_an_admittance_is_refused(port):
    """The scalar fit weighs a spatial plane's columns by its admittance."""
    beam = FieldPlane.from_analytic(
        port.grid,
        PlaneGeometry(0.0),
        radial_beam(port.grid, 0.5 * RADIUS),
        space=RadialGrid(300e-6, 64),
        medium=MEDIUM,
    )
    unweighted = dataclasses.replace(beam, metric=PlaneMetric("identity"))
    with pytest.raises(CouplingError, match="an admittance, got identity"):
        couple(unweighted, port, model=SCALAR)


def test_whitening_refuses_a_metric_that_is_not_positive_definite():
    """The extremes are the generalised eigenvalues, and an indefinite metric has no
    whitening."""
    form = np.diag([2.0, 0.5]).astype(complex)
    metric = np.diag([1.0, 2.0]).astype(complex)
    assert _whitened_extremes(form, metric) == pytest.approx((0.25, 2.0), rel=1e-14)
    with pytest.raises(CouplingError, match="not positive definite"):
        _whitened_extremes(form, np.diag([1.0, -1.0]).astype(complex))


# ----------------------------------------------------------- guides and planes


def test_a_capillary_radius_change_by_direct_overlap_and_by_synthesis():
    """A capillary's exit into a wider one: direct overlap against synthesise→project.

    The first capillary runs ten steps; its exit plane read with its simulation
    carries its profiles. Coupled directly, and outcoupled onto a radial and a
    Cartesian plane then coupled, the launches agree to the synthesis window's
    numerical error, and the synthesised plane carries the modal energy to the
    scalar model's metric defect.
    """
    first = capillary(modes=3)
    run = first.run(progress="none")
    plane = field_plane(run, source=first)
    assert plane.profiles is not None
    second = capillary(radius=100e-6, modes=6).input_port()
    direct = couple(plane, second, model=SCALAR)
    assert direct.report.launched_energy < direct.report.incident_energy
    radial = Outcouple(RadialGrid(500e-6, 512)).apply(plane)
    # Matched exit: the plane's exact flux against the modal power. What is left is the
    # wall's shift of n_eff and the synthesis window.
    excess = axial_field_excess(plane)
    np.testing.assert_allclose(
        np.sum(radial.synthesised), np.sum(radial.modal * (1 + excess)), rtol=1e-6
    )
    through = couple(radial.plane, second, model=SCALAR)
    scale = float(np.max(np.abs(direct.launch.samples)))
    assert (
        np.max(np.abs(through.launch.samples - direct.launch.samples))
        <= (10 * radial.window + 1e-12) * scale
    )
    cartesian = Outcouple(FreeGrid(300e-6, 128, 300e-6, 128)).apply(plane)
    across = couple(cartesian.plane, second, model=SCALAR)
    assert (
        np.max(np.abs(across.launch.samples - direct.launch.samples))
        <= (10 * cartesian.window + 1e-12) * scale
    )


def polarised_capillary(radius: float, count: int) -> Simulation:
    """Return a capillary with the first `count` HE1m modes, each in x and in y."""
    modes = [MarcatiliMode(radius, "Ar", PRESSURE, m=m) for m in range(1, count + 1)]
    return capillary(radius=radius, modes=ModeCollection.with_polarisations(modes))


def test_two_polarisations_of_one_capillary_mode_count_once(port):
    """The envelope's mode count is the HE1m profiles, not the channels.

    The scalar fit keeps x and y apart, so 24 HE1m in two polarisations (48
    channels) are the 24 profiles the envelope was measured over. Counted as
    channels they lay outside it. The profiles are built directly, without a
    48-channel simulation and its orthonormality check.
    """
    modes = [MarcatiliMode(RADIUS, "Ar", PRESSURE, m=m) for m in range(1, 25)]
    profiles = ScalarModeBasis.from_modes(
        ModeCollection.with_polarisations(modes), port.grid
    )
    assert profiles.n_modes == 48
    assert _highest_order(profiles) == 24.0
    pair = {"radius_ratio": 1.0, "leaky": 0.0}
    assert CAPILLARY_ENVELOPE.covers({"modes": 24.0, **pair}) is None
    assert CAPILLARY_ENVELOPE.covers({"modes": 48.0, **pair}) is not None


def test_two_polarisation_capillaries_couple_by_both_paths():
    """A circularly polarised beam, and a two-polarisation capillary exit read as a
    modal plane, couple into two-polarisation HE1m ports.

    The leaky-field envelope sums its share changes over the channels, so the
    circular beam's, split equally between x and y, is the linearly polarised beam's
    into the one-polarisation port, to rounding.
    """
    target = polarised_capillary(RADIUS, 3).input_port()
    assert target.shape[0] == 6
    pulse = GaussianPulse(wavelength=800e-9, fwhm=30e-15, energy=1e-6)

    def beam(jones, grid):
        return FieldPlane.from_pulse(
            SpatialPulse(pulse, 0.64 * RADIUS, jones=jones),
            grid,
            PlaneGeometry(0.0),
            space=RadialGrid(4 * RADIUS, 256),
            medium=SpatialMedium("Ar", PRESSURE),
        )

    report = couple(beam((1.0 + 0.0j, 1.0j), target.grid), target, model=SCALAR).report
    # A 0.64a Gaussian couples about 98 % into HE11.
    assert report.launched_energy > 0.97 * report.incident_energy
    linear = capillary(modes=3).input_port()
    single = couple(beam((1.0 + 0.0j,), linear.grid), linear, model=SCALAR).report
    circular_item = next(item for item in report.items if item.name == "envelope")
    linear_item = next(item for item in single.items if item.name == "envelope")
    assert circular_item.value is not None
    assert linear_item.value is not None
    assert circular_item.value > 0.0
    assert circular_item.value == pytest.approx(linear_item.value, rel=1e-9)
    first = polarised_capillary(RADIUS, 2)
    exit_plane = field_plane(first.run(progress="none"), source=first)
    wider = polarised_capillary(100e-6, 3).input_port()
    direct = couple(exit_plane, wider, model=SCALAR)
    assert 0.0 < direct.report.launched_energy < direct.report.incident_energy


def test_the_passive_map_certificate_reports_and_refuses(port):
    """A small apparent gain is a model defect; one beyond the model's defects refuses.

    The capillary map's whitened gain is the effective-index defect, reported in
    the budget and never rescaled; a gain larger than every metric, angular and
    closure defect together is refused, never clipped.
    """
    grid = port.grid
    plane = FieldPlane.from_analytic(
        grid,
        PlaneGeometry(0.0),
        radial_beam(grid, 0.5 * RADIUS),
        space=RadialGrid(300e-6, 192),
        medium=MEDIUM,
    )
    result = couple(plane, port, model=SCALAR)
    passivity = next(item for item in result.report.items if item.name == "passivity")
    metric = next(item for item in result.report.items if item.name == "target metric")
    assert passivity.value is not None and metric.value is not None
    assert passivity.value <= metric.value + 1e-3
    with pytest.raises(CouplingError, match="apparent gain"):
        _gain_item(0.5, [])
    assert _gain_item(-0.1, []).value == 0.0


def step_index(radius, contrast, wavelength=1064e-9, core=1.45, grid=None):
    """Return a GNLSE simulation of an HE11 step-index fibre, by default at 1064 nm."""
    cladding = core * math.sqrt(1 - 2 * contrast)
    fibre = StepIndexMode(
        radius, core=core, cladding=cladding, profile_wavelength=wavelength
    )
    grid = (
        {
            "wavelength": wavelength,
            "wavelength_limits": (900e-9, 1300e-9),
            "trange": 400e-15,
        }
        if grid is None
        else grid
    )
    return Simulation.from_gnlse(
        None,
        1e-3,
        fibre=fibre,
        n2=2.6e-20,
        fwhm=100e-15,
        energy=1e-12,
        n_save=2,
        **{"noise": None, **grid},
    )


def test_a_weakly_guiding_fibre_pair_is_admitted_within_its_envelope():
    """One weak-guidance step-index pair: the LP01 overlap, the screen and the envelope.

    Two fibres of contrast 0.005 and core radii in ratio 0.85: the launched share is
    the LP01 overlap squared times the metric ratio, the screen passes at a 0.1
    budget and is replaced by the envelope where it does not, and a contrast beyond
    the envelope's range is refused.
    """
    wavelength = 1064e-9
    aperture = math.sqrt(1.45**2 * 2 * 0.005)
    target_radius = 2.2 / (2 * math.pi / wavelength * aperture)
    source = step_index(0.85 * target_radius, 0.005)
    target = step_index(target_radius, 0.005).input_port()
    assert target.models == ("same_basis", "scalar_paraxial")
    assert target.contrast is not None
    plane = modal_plane(source, [1.0])
    result = couple(
        plane, target, model=CouplingModel("scalar_paraxial", model_error=0.1)
    )
    names = {item.name: item for item in result.report.items}
    assert names["contrast"].value == pytest.approx(0.005, rel=1e-9)
    assert names["envelope"].value is not None
    profiles_source = cast_profiles(plane)
    profiles_target = target.profiles
    assert profiles_target is not None
    r, w = radial_rule(
        [profiles_source.radius, profiles_target.radius],
        max(profiles_source.outer(), profiles_target.outer()),
        panel=profiles_source.radius / 8,
    )
    overlap = float(
        np.sum(w * profiles_source.values(r)[0] * profiles_target.values(r)[0])
    )
    captured = result.report.captured
    assert captured is not None
    assert np.sum(captured) / result.report.incident_energy == pytest.approx(
        overlap**2, rel=1e-12
    )
    # At a budget whose eighth is below the contrast, the recorded envelope stands in
    # for the screen (the pair's angular content then decides the total).
    occupied = np.asarray(target.reference_index) > 0
    replaced = _contrast_items(
        profiles_target,
        plane,
        np.asarray(target.reference_index),
        occupied,
        0.02,
        {"modes": 1.0, "radius_ratio": 0.85, "v_source": 1.87, "v_target": 2.2},
    )
    assert "replaced by" in replaced[0].note
    assert replaced[0].passed
    strong = step_index(target_radius, 0.02).input_port()
    with pytest.raises(CouplingError, match="contrast"):
        couple(
            modal_plane(step_index(0.85 * target_radius, 0.02), [1.0]),
            strong,
            model=CouplingModel("scalar_paraxial", model_error=0.5),
        )


def test_a_beam_given_with_its_index_is_coupled_beyond_its_own_grid_s_band(port):
    # The port's index is given in the port's band; the plane's own ends at 790 nm.
    wide = port.grid
    collar = dataclasses.replace(
        wide.omega_collar,
        one_high=2 * math.pi * C / 800e-9,
        zero_high=2 * math.pi * C / 790e-9,
    )
    narrow = dataclasses.replace(wide, omega_collar=collar)
    planes = [
        FieldPlane.from_analytic(
            grid,
            PlaneGeometry(0.0),
            radial_beam(wide, 48e-6),
            space=RadialGrid(400e-6, 256),
            index=np.asarray(port.reference_index),
        )
        for grid in (narrow, wide)
    ]
    dark = ~narrow.active_mask & wide.active_mask
    assert np.sum(np.abs(planes[0].samples[..., dark]) ** 2) > 0.1 * np.sum(
        np.abs(planes[0].samples) ** 2
    )
    model = CouplingModel("scalar_paraxial", model_error=0.1)
    ours, theirs = (couple(plane, port, model=model) for plane in planes)
    assert np.array_equal(ours.launch.samples, theirs.launch.samples)
    assert ours.report.efficiency == theirs.report.efficiency
    assert planes[0].energy() == planes[1].energy()


def test_a_beam_into_a_weakly_guiding_fibre_is_admitted_within_its_envelope():
    """A Gaussian beam into a step-index fibre: the LP01 overlap and its envelope.

    A fibre of contrast 0.005 and V 2.2 at 1064 nm, the beam sampled in the core
    index: the envelope item is the beam-into-fibre allowance at the fibre's
    contrast, the screen passes at a 0.1 budget and is replaced by the envelope
    where it does not, and a contrast or a V beyond the envelope's range is refused
    by name.
    """
    wavelength = 1064e-9

    def radius_for(v, contrast):
        return v / (2 * math.pi / wavelength * math.sqrt(1.45**2 * 2 * contrast))

    def beam_into(port, waist):
        return FieldPlane.from_analytic(
            port.grid,
            PlaneGeometry(0.0),
            radial_beam(port.grid, waist),
            space=RadialGrid(40 * waist, 256),
            index=np.asarray(port.reference_index),
        )

    radius = radius_for(2.2, 0.005)
    target = step_index(radius, 0.005).input_port()
    plane = beam_into(target, 1.2 * radius)
    report = couple(
        plane, target, model=CouplingModel("scalar_paraxial", model_error=0.1)
    ).report
    names = {item.name: item for item in report.items}
    assert names["contrast"].value == pytest.approx(0.005, rel=1e-9)
    assert names["contrast"].passed
    # The contrast-scaled allowance, plus the incident share of the blue bins
    # where the fibre's V exceeds 2.4 (2.4e-5 of this 30 fs pulse).
    v = target.grid.omega * radius * math.sqrt(1.45**2 * 2 * 0.005) / C
    beyond = (report.incident > 0) & (v > 2.4)
    share = float(np.sum(report.incident[beyond]) / report.incident_energy)
    assert share > 1e-6
    assert names["envelope"].value == pytest.approx(
        STEP_INDEX_BEAM_ENVELOPE.allowance({"contrast": 0.005}) + share, rel=1e-9
    )
    assert names["envelope"].note.startswith(STEP_INDEX_BEAM_ENVELOPE.identity)
    assert report.efficiency is not None and 0.95 < report.efficiency < 1.0
    profiles = target.profiles
    assert profiles is not None
    occupied = np.asarray(target.reference_index) > 0
    replaced = _contrast_items(
        profiles,
        plane,
        np.asarray(target.reference_index),
        occupied,
        0.02,
        {"modes": 1.0, "v_target": 2.2},
    )
    assert f"replaced by {STEP_INDEX_BEAM_ENVELOPE.identity}" in replaced[0].note
    assert replaced[1].value == pytest.approx(5e-3, rel=1e-9)
    strong = step_index(radius_for(2.2, 0.02), 0.02).input_port()
    with pytest.raises(
        CouplingError,
        match=r"contrast = 0\.02\d* lies outside the envelope step-index-beam",
    ):
        couple(
            beam_into(strong, radius_for(2.2, 0.02)),
            strong,
            model=CouplingModel("scalar_paraxial", model_error=0.5),
        )
    thick = step_index(radius_for(2.6, 0.005), 0.005).input_port()
    with pytest.raises(CouplingError, match=r"v_target = 2\.(6|59)\d* lies outside"):
        couple(
            beam_into(thick, radius_for(2.6, 0.005)),
            thick,
            model=CouplingModel("scalar_paraxial", model_error=0.5),
        )


# ----------------------------------------------------------- a beam off the axis
#
# SEP 62 section 4.8: a port acts about the path axis, and where a plane keeps its
# beam's displacement, in the window or held beside it, has no physical effect.

PLATE_SHIFT = 16.94e-6
"""What 0.5 mm of BK7 tilted by 0.1 rad displaces a beam by in argon at 800 nm, m."""

NARROW = FreeGrid(150e-6, 48, 150e-6, 48)
"""A window of period 300 um."""


def placed_beam(
    grid,
    *,
    at=(0.0, 0.0),
    held=(0.0, 0.0),
    space: FreeGrid | RadialGrid = NARROW,
    waist=37.5e-6,
):
    """Return a round Gaussian at `at` in a window that holds the shift `held`, m."""
    pulse = GaussianPulse(wavelength=800e-9, fwhm=30e-15, energy=1e-6)
    return FieldPlane.from_pulse(
        SpatialPulse(pulse, waist, displacement=at),
        grid,
        PlaneGeometry(0.0, held=held),
        space=space,
        medium=MEDIUM,
    )


def in_the_window(plane, shift):
    """Return a plane with its beam moved by `shift` (m) in the window."""
    return transport(plane, [Alignment(displacement=shift)])[0]


def holding(plane, shift):
    """Return a plane that holds `shift` (m), its samples as they are."""
    geometry = dataclasses.replace(plane.geometry, held=shift)
    return dataclasses.replace(plane, geometry=geometry)


def behind_plate(plane, port, displacement, *after):
    """Return the plane behind 0.5 mm of BK7 tilted by 0.1 rad, and its shift in x, m.

    The plate advances the path's origin, so the plane is declared in the port's
    coordinates.
    """
    plate = LinearPlate(
        GLASS,
        0.5e-3,
        outside=MEDIUM,
        face="reflectionless",
        tilt=("y", 0.1),
        displacement=displacement,
    )
    out, report = transport(plane, [plate, *after], geometry=port.geometry)
    return out, report.elements[0].diagnostics["side_shift_x"]


def free_port(grid, space):
    """Return the port of a free-space argon run on a transverse grid."""
    pulse = GaussianPulse(wavelength=800e-9, fwhm=30e-15, energy=1e-6)
    settings = SimulationSettings(backend="numpy_ref")
    beam = SpatialPulse(pulse, 5e-5)
    return Simulation.from_free(
        grid, space, MEDIUM, [], beam, settings=settings, noise=None
    ).input_port()


def distance(first, second):
    """Return the relative distance between the amplitudes of two couplings."""
    a, b = first.launch.samples, second.launch.samples
    return np.linalg.norm(a - b) / np.linalg.norm(a)


def test_a_displaced_beam_couples_alike_in_either_storage(port):
    """The displacement of a tilted plate, held or in the window, and re-centred."""
    plane = placed_beam(port.grid)
    origin, shift = behind_plate(plane, port, "origin")
    window, _ = behind_plate(plane, port, "window")
    assert origin.geometry.held == pytest.approx((shift, 0.0), rel=1e-12)
    assert window.geometry.held == (0.0, 0.0)
    with pytest.warns(OffAxisWarning):
        held = couple(origin, port, model=SCALAR)
    stored = couple(window, port, model=SCALAR)
    # The translation is exact on the grid: the overlaps' rounding is left.
    assert distance(held, stored) <= 1e-12
    captured = held.report.captured_energy
    assert captured == pytest.approx(stored.report.captured_energy, rel=1e-12)
    # A displaced Gaussian's share of four modes, to its last digit.
    assert held.report.efficiency == pytest.approx(0.8222, abs=1e-4)
    realigned = [
        couple(behind_plate(plane, port, way, Recentre())[0], port, model=SCALAR)
        for way in ("origin", "window")
    ]
    assert realigned[0].report.efficiency == pytest.approx(0.9994, abs=1e-4)
    # Recentre leaves either beam within 1e-19 m of the axis: rounding again.
    assert distance(*realigned) <= 1e-12


def test_a_held_shift_moves_the_beam_by_itself_once_and_forwards(port):
    """A beam off its window's centre too, against the beam built where it is.

    A round guide couples mirror images alike, so a beam at the window's centre does
    not show the sign of the shift: here a shift of either sign, twice or not at all
    leaves the beam at another distance from the axis, on each of the two.
    """
    space = FreeGrid(300e-6, 96, 300e-6, 96)
    there = placed_beam(port.grid, at=(22e-6, -13e-6), space=space)
    beam = placed_beam(port.grid, at=(8e-6, -4e-6), held=(14e-6, -9e-6), space=space)
    with pytest.warns(OffAxisWarning):
        moved = couple(beam, port, model=SCALAR)
    # The window holds the beam to exp(-120) in intensity and its nodes resolve it.
    assert distance(couple(there, port, model=SCALAR), moved) <= 1e-12


@pytest.mark.parametrize("line", [False, True])
def test_a_free_space_port_takes_a_held_shift(port, line):
    """The samples a run starts from are the moved beam's, for a grid and a line."""
    space = LineGrid(300e-6, 64) if line else FreeGrid(300e-6, 64, 300e-6, 48)
    receiver = free_port(port.grid, space)
    # A line is uniform in y: it holds a shift there to no effect.
    shift = (3.1e-5, 2.3e-5)
    seen = (shift[0], 0.0 if line else shift[1])
    plane = placed_beam(port.grid, space=space, waist=4e-5)
    held = couple(holding(plane, shift), receiver, model=SAME)
    stored = couple(in_the_window(plane, seen), receiver, model=SAME)
    built = placed_beam(port.grid, at=seen, space=space, waist=4e-5)
    assert distance(held, stored) <= 1e-13  # rounding of one product
    # The beam is exp(-90) in intensity at the window's edge; the nodes resolve it.
    assert distance(held, couple(built, receiver, model=SAME)) <= 1e-10
    for result in (held, stored):
        # The centroid's rounding, on a beam the grid resolves.
        assert result.report.offset == pytest.approx(seen, rel=1e-9, abs=1e-15)
    across = couple(holding(plane, (0.0, shift[1])), receiver, model=SAME)
    centred = couple(plane, receiver, model=SAME)
    assert np.array_equal(across.launch.samples, centred.launch.samples) == line


def test_a_free_space_port_refuses_a_radial_plane_s_held_shift(port):
    """A radially symmetric field cannot be moved off its axis."""
    space = RadialGrid(300e-6, 64)
    plane = placed_beam(port.grid, space=space)
    receiver = free_port(port.grid, space)
    couple(plane, receiver, model=SAME)
    with pytest.raises(CouplingError, match="radial plane cannot be moved"):
        couple(holding(plane, (1e-5, 0.0)), receiver, model=SAME)


def test_no_shift_changes_nothing(port):
    """Without a held shift the samples reach the model as they are."""
    plane = placed_beam(port.grid)
    assert _on_port_axis(plane) is plane
    space = LineGrid(300e-6, 64)
    sheet = placed_beam(port.grid, space=space)
    launched = couple(sheet, free_port(port.grid, space), model=SAME).launch.samples
    np.testing.assert_array_equal(launched, sheet.samples)


def lobes(grid, space, shares):
    """Return a line plane of narrow beams, `shares` their energy by position in m.

    Each lies at the node nearest its position, as close to the edge as asked.
    """
    plane = placed_beam(grid, space=space, waist=3e-5)
    # Optics samples are the conjugate spectrum, whose way to the nodes is the fft.
    nodes = np.fft.fft(plane.samples, axis=0)
    spacing = space.x[1] - space.x[0]
    total = sum(
        math.sqrt(share) * np.roll(nodes, round(x / spacing), axis=0)
        for x, share in shares.items()
    )
    return dataclasses.replace(plane, samples=np.fft.ifft(total, axis=0))


@pytest.mark.parametrize(
    ("shares", "shift", "refused"),
    [
        # A move onto itself, by one period.
        ({0.0: 1.0}, 2.4e-3, True),
        # Into the outer band, which starts at 1.08 mm, but not past the edge.
        ({0.0: 0.999, 0.9e-3: 1e-3}, 0.24e-3, True),
        ({0.0: 0.99999, 0.9e-3: 1e-5}, 0.24e-3, False),
        # Light that leaves the band makes no room for other light to wrap.
        ({-1.14e-3: 0.02, 0.0: 0.97, 0.94e-3: 0.01}, 0.48e-3, True),
        ({-1.14e-3: 0.02, 0.0: 0.98}, 0.48e-3, False),
        # Light already in the band may stay there.
        ({-1.14e-3: 0.02, 0.0: 0.98}, 0.02e-3, False),
    ],
)
def test_a_held_shift_that_would_wrap_is_refused(port, shares, shift, refused):
    """The two limits of a move: light in the outer band, and light past the edge."""
    space = LineGrid(1.2e-3, 128)
    receiver = free_port(port.grid, space)
    plane = holding(lobes(port.grid, space, shares), (shift, 0.0))
    if not refused:
        couple(plane, receiver, model=SAME)
        return
    with pytest.raises(CouplingError, match=r"come back in at the other side.*Recent"):
        couple(plane, receiver, model=SAME)


def test_a_fibre_refuses_a_held_shift_of_one_period(port):
    """The beam would land on itself, on the axis."""
    plane = placed_beam(port.grid, held=(0.0, 300e-6))
    with pytest.raises(CouplingError, match=r"\(\+0, \+300\) µm.*1\.000e\+00"):
        couple(plane, port, model=SCALAR)


def test_a_held_shift_needs_no_medium_but_a_metric(port):
    """A plane read from a file has no medium: its metric weighs the light."""
    plane = placed_beam(port.grid)
    bare = dataclasses.replace(
        holding(plane, (PLATE_SHIFT, 0.0)),
        medium=None,
        metric=dataclasses.replace(plane.metric, flux=None),
    )
    with pytest.warns(OffAxisWarning):
        result = couple(bare, port, model=SCALAR)
    # The same samples and the same metric: only the overlaps' rounding.
    window = in_the_window(plane, (PLATE_SHIFT, 0.0))
    assert distance(result, couple(window, port, model=SCALAR)) <= 1e-12
    assert result.report.offset is not None
    unknown = dataclasses.replace(bare, metric=PlaneMetric("unknown", reason="regrid"))
    with pytest.raises(CouplingError, match=r"source=.*its metric is unknown"):
        couple(unknown, port, model=SCALAR)


def test_the_report_prints_the_offset(port):
    """The beam's centroid from the port's axis, whichever way the plane keeps it."""
    plane = placed_beam(port.grid)
    origin, shift = behind_plate(plane, port, "origin")
    window = couple(behind_plate(plane, port, "window")[0], port, model=SCALAR)
    with pytest.warns(OffAxisWarning):
        held = couple(origin, port, model=SCALAR)
    for result in (held, window):
        offset, radius = result.report.offset, result.report.radius
        # The narrow window cuts the displaced beam's tail, 1e-5 of its energy.
        assert offset == pytest.approx((shift, 0.0), rel=1e-3, abs=1e-12)
        # The rms radius of a Gaussian is its 1/e^2 radius over sqrt(2). In the plate
        # it spreads as over the same thickness of argon divided by the index, 1.511.
        spread = 0.5e-3 / 1.511 * 800e-9 / (math.pi * 37.5e-6**2)
        expected = 37.5e-6 * math.hypot(1.0, spread) / math.sqrt(2)
        assert radius == pytest.approx(expected, rel=1e-3)
        text = str(result.report)
        assert "beam offset" in text
        assert "(+16.94, +0) µm from the port's axis; rms radius 26.56 µm" in text
    with pytest.warns(OffAxisWarning):
        above = couple(holding(plane, (0.0, -PLATE_SHIFT)), port, model=SCALAR)
    assert "(+0, -16.94) µm" in str(above.report)
    assert "(+0, +0) µm" in str(couple(plane, port, model=SCALAR).report)


@pytest.mark.parametrize("kind", ["modal", "radial", "empty"])
def test_a_plane_without_a_place_reports_no_offset(port, kind):
    """A modal or radial plane is on its axis, and a dark one has no centroid."""
    if kind == "modal":
        plane = modal_plane(capillary(), [1.0, 0.5, 0.0, 0.0])
    else:
        space = RadialGrid(300e-6, 128) if kind == "radial" else NARROW
        plane = placed_beam(port.grid, space=space)
    if kind == "empty":
        dark = dataclasses.replace(plane, samples=np.zeros_like(plane.samples))
        plane = holding(dark, (PLATE_SHIFT, 0.0))
    report = couple(plane, port, model=SCALAR).report
    assert report.offset is None and report.radius is None
    assert "beam offset" not in str(report)


def test_only_a_held_shift_warns(port):
    """A shift in the window may be meant; same_basis moves the beam where it is."""
    plane = placed_beam(port.grid)
    with pytest.warns(OffAxisWarning) as caught:
        couple(behind_plate(plane, port, "origin")[0], port, model=SCALAR)
    (warning,) = caught
    message = str(warning.message)
    # The radius behind the plate (the test above).
    assert "+16.94 µm in x (0.64 of its rms radius, 26.56 µm)" in message
    assert "Recentre()" in message and 'displacement="recentre"' in message
    # Warnings are errors here: none of these gives one.
    for displacement in ("window", "recentre"):
        couple(behind_plate(plane, port, displacement)[0], port, model=SCALAR)
    # Within a tenth of the rms radius, 2.65 um, and just beyond it.
    couple(holding(plane, (2.6e-6, 0.0)), port, model=SCALAR)
    with pytest.warns(OffAxisWarning):
        couple(holding(plane, (2.7e-6, 0.0)), port, model=SCALAR)
    # A held shift that puts the beam on the axis, and one too small to matter beside
    # a displacement of the window's own.
    moved = in_the_window(plane, (PLATE_SHIFT, 0.0))
    couple(holding(moved, (-PLATE_SHIFT, 0.0)), port, model=SCALAR)
    couple(holding(moved, (1e-6, 0.0)), port, model=SCALAR)
    couple(holding(plane, (PLATE_SHIFT, 0.0)), free_port(port.grid, NARROW), model=SAME)


@pytest.mark.parametrize(
    ("window", "held", "centroid"),
    [(0.0, 17e-6, "+17"), (-34e-6, 17e-6, "-17")],
)
def test_the_warning_states_the_offset_and_what_of_it_is_held(
    port, window, held, centroid
):
    """The held shift may make the offset, or make less of the window's own."""
    beam = holding(in_the_window(placed_beam(port.grid), (window, 0.0)), (held, 0.0))
    with pytest.warns(OffAxisWarning) as caught:
        couple(beam, port, model=SCALAR)
    message = str(caught[0].message)
    assert f"centroid lies {centroid} µm in x (0.64 of its rms radius" in message
    assert "off it, the plane's held shift of +17 µm in x included: it" in message
    assert 'displacement="recentre") takes away the held part alone' in message
    # The remedy that is right in both cases.
    centred, _ = transport(beam, [Recentre()])
    offset = couple(centred, port, model=SCALAR).report.offset
    # The beam 34 um off centre has 3.1e-10 of its energy past the edge of the window,
    # which wraps by the period of 300 um: at most 9.2e-14 m in the centroid.
    assert offset == pytest.approx((0.0, 0.0), abs=1e-13)


def test_a_held_shift_of_rounding_size_moves_nothing(port):
    """Below the 1e-12 m to which positions are compared, the samples stay."""
    plane = placed_beam(port.grid)
    for shift in ((1e-12, 0.0), (0.0, -1e-12), (5e-13, 5e-13)):
        beam = holding(plane, shift)
        assert _on_port_axis(beam) is beam
    beyond = holding(plane, (0.0, 1.1e-12))
    assert _on_port_axis(beyond).geometry.held == (0.0, 0.0)


def test_a_launch_records_the_shift_it_was_moved_by(port):
    """The plane's history says that its beam was moved into the port's window."""
    plane = placed_beam(port.grid)
    receiver = free_port(port.grid, NARROW)
    result = couple(holding(plane, (PLATE_SHIFT, 0.0)), receiver, model=SAME)
    history = result.report.source["history"]
    step = "couple: moved by the held shift (+16.94, +0) µm"
    assert isinstance(history, list | tuple) and history[-1] == step
    source = result.launch.provenance["plane"]
    assert isinstance(source, dict) and source["history"] == history


def test_a_plane_off_the_port_s_path_is_named(port):
    """Two origins are named with the way to declare the plane in the port's frame."""
    beam = placed_beam(port.grid, held=(PLATE_SHIFT, 0.0))
    moved = dataclasses.replace(beam.geometry, origin=(0.0, 1e-3, 0.02))
    away = dataclasses.replace(beam, geometry=moved)
    with pytest.raises(CouplingError) as refused:
        couple(away, port, model=SCALAR)
    message = str(refused.value)
    assert "(0.0, 0.001, 0.02)" in message and "(0.0, 0.0, 0.0)" in message
    assert "geometry=port.geometry" in message
    declared, _ = transport(away, [], geometry=port.geometry)
    with pytest.warns(OffAxisWarning):
        couple(declared, port, model=SCALAR)


def test_a_modal_plane_off_the_port_s_path_is_restated(port):
    """No transport takes a modal plane: its geometry is restated instead."""
    plane = modal_plane(capillary(), [1.0, 0.5, 0.0, 0.0])
    away = dataclasses.replace(plane, geometry=PlaneGeometry(1e-4, origin=(0, 0, 1e-4)))
    with pytest.raises(CouplingError) as refused:
        couple(away, port, model=SCALAR)
    message = str(refused.value)
    assert "transport(" not in message
    assert "dataclasses.replace(plane, geometry=port.geometry)" in message
    restated = dataclasses.replace(away, geometry=port.geometry)
    launched = couple(restated, port, model=SCALAR).launch.samples
    np.testing.assert_array_equal(
        launched, couple(plane, port, model=SCALAR).launch.samples
    )


@pytest.mark.parametrize("outgoing", [(0.0, 0.0, -1.0), (1.0, 0.0, 0.0)])
@pytest.mark.parametrize("held", [(0.0, 0.0), (6e-6, -9e-6)])
def test_a_beam_folded_by_one_mirror_enters_in_its_own_axes(port, outgoing, held):
    """A plane turned by a mirror is restated in the run's coordinates.

    Both sets of axes are right-handed with the light going forward, so restating the
    geometry turns the laboratory and leaves the light alone: the run is mounted along
    the folded beam. The reference is the law of reflection in laboratory vectors,
    ``E - 2 n (n . E)`` with the sign of a perfect conductor, read on the folded plane's
    axes: an elliptical beam off the axis on both x and y and tilted on both, so that a
    wrong hand, a swapped component or a reversed tilt shows.
    """
    grid = port.grid
    space = FreeGrid(300e-6, 96, 300e-6, 96)
    at, tilt, jones = (15e-6, -8e-6), (2e-3, 3e-3), (1.0, 0.5j)

    def _incoming(x, y, omega):
        spatial = np.exp(-((x - at[0]) ** 2 + (y - at[1]) ** 2) / 40e-6**2)
        phase = np.exp(1j * np.outer(x * tilt[0] + y * tilt[1], omega / C))
        values = spatial[:, None] * phase * spectral(grid, omega)
        values[:, ~np.isin(omega, grid.omega[grid.active_mask])] = 0
        return np.stack([jones[0] * values, jones[1] * values], axis=1)

    def _shown(x, y, omega):
        return _incoming(x + held[0], y + held[1], omega)

    def _plane(field, geometry):
        return FieldPlane.from_analytic(
            grid, geometry, field, space=space, medium=MEDIUM
        )

    incident = np.array([0.0, 0.0, 1.0])
    fold = Mirror(1.0, -1.0, incident, outgoing, (0.0, 1.0, 0.0))
    folded, _ = transport(_plane(_shown, PlaneGeometry(0.0, held=held)), [fold])
    with pytest.raises(CouplingError) as refused:
        couple(folded, port, model=SCALAR)
    message = str(refused.value)
    assert "transport(" not in message
    remedy = "geometry=dataclasses.replace(port.geometry, held=plane.geometry.held)"
    assert remedy in message
    geometry = dataclasses.replace(port.geometry, held=folded.geometry.held)
    restated = dataclasses.replace(folded, geometry=geometry)

    normal = incident - np.array(outgoing)
    normal = normal / np.linalg.norm(normal)
    axes = np.array([folded.geometry.x_axis, folded.geometry.y_axis])
    assert np.allclose(np.cross(*axes), outgoing, atol=1e-15)

    def _reflected(x, y, omega):
        there = np.outer(x, axes[0]) + np.outer(y, axes[1])
        source = there - 2 * np.outer(there @ normal, normal)
        field = _incoming(source[:, 0], source[:, 1], omega)
        # The transverse components in the laboratory; E_z reflects along the outgoing
        # axis and has no share in the folded plane's x and y.
        vector = np.concatenate([field, np.zeros_like(field[:, :1])], axis=1)
        along = np.einsum("c,ncw->nw", normal, vector)
        reflected = 2 * normal[None, :, None] * along[:, None] - vector
        return np.einsum("ac,ncw->naw", axes, reflected)

    expected = _plane(_reflected, port.geometry)
    pulse = GaussianPulse(wavelength=800e-9, fwhm=30e-15, energy=1e-6)
    receiver = Simulation.from_free(
        grid,
        space,
        MEDIUM,
        [],
        SpatialPulse(pulse, 5e-5, jones=jones),
        settings=SimulationSettings(backend="numpy_ref"),
        noise=None,
    ).input_port()
    # The grid resolves the beam and holds it to exp(-80) in intensity: rounding.
    launched = couple(restated, receiver, model=SAME)
    assert distance(launched, couple(expected, receiver, model=SAME)) <= 1e-10
    fibre = polarised_capillary(RADIUS, 2).input_port()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", OffAxisWarning)  # known here
        guided = couple(restated, fibre, model=SCALAR)
    assert distance(guided, couple(expected, fibre, model=SCALAR)) <= 1e-10


def test_a_tilted_beam_is_admitted_as_the_cone_says():
    """The cone of the budget is the only limit on a tilted beam, and admits a poor one.

    ``1 - cos(theta) = model_error / 8`` bounds the light the model takes, everything
    steeper counting as error. A beam well inside it is admitted however little of it
    the guide takes: the report's efficiency is what says so.
    """
    port = capillary(modes=1).input_port()
    cone = cone_angle(0.01)
    model = CouplingModel("scalar_paraxial", model_error=0.01)

    def tilted(share, jones=(1, 0)):
        beam = cartesian_beam(port.grid, 48e-6, tilt=share * cone, jones=jones)
        return FieldPlane.from_analytic(
            port.grid,
            PlaneGeometry(0.0),
            beam,
            space=FreeGrid(300e-6, 128, 300e-6, 128),
            medium=MEDIUM,
        )

    report = couple(tilted(0.5), port, model=model).report
    assert report.efficiency is not None
    # Two digits of a share that falls as exp(-(k w theta)^2 / 2).
    assert report.efficiency == pytest.approx(4.6e-7, rel=0.02)
    assert report.budget == pytest.approx(2.9e-3, rel=0.01)
    assert "0.0000 of the incident energy" not in str(report)
    # The beam's own spread crosses the cone's edge.
    with pytest.raises(CouplingError, match=r"sum to .*: angular 3\.18\de-02"):
        couple(tilted(0.9), port, model=model)
    # Half s and half p light, whose errors in the flux cancel, leaves the cone alone.
    with pytest.raises(CouplingError, match=r"sum to .*: angular 6\.52\de-01"):
        couple(tilted(1.02, jones=(1, 1)), port, model=model)
    # p light alone passes the same angle in its flux, 1/cos(theta) - 1.
    with pytest.raises(CouplingError, match="source metric"):
        couple(tilted(1.02), port, model=model)


# --------------------------------------------------------------------- refusals


def test_couple_refuses_by_name(port):
    """Every unqualified pair, missing budget and mismatch is refused by name."""
    grid = port.grid
    with pytest.raises(CouplingError, match="takes no model_error"):
        CouplingModel("same_basis", model_error=0.1)
    with pytest.raises(CouplingError, match="give its energy budget"):
        CouplingModel("scalar_paraxial")
    with pytest.raises(CouplingError, match=r"lies in \(0, 1\)"):
        CouplingModel("vector_paraxial", model_error=1.0)
    unitary = BasisChange(np.eye(1, dtype=complex), "0" * 64, "0" * 64)
    with pytest.raises(CouplingError, match="belongs to same_basis"):
        CouplingModel("scalar_paraxial", model_error=0.1, basis_change=unitary)
    with pytest.raises(CouplingError, match="finite"):
        BasisChange(np.full((1, 1), np.nan, dtype=complex), "0" * 64, "0" * 64)
    beam = FieldPlane.from_analytic(
        grid,
        PlaneGeometry(0.0),
        radial_beam(grid, 0.5 * RADIUS),
        space=RadialGrid(300e-6, 128),
        medium=MEDIUM,
    )
    with pytest.raises(CouplingError, match="not vector_paraxial"):
        couple(beam, port, model=CouplingModel("vector_paraxial", model_error=0.1))
    with pytest.raises(CouplingError, match="a coupling, not a relaunch"):
        couple(beam, port, model=SAME)
    with pytest.raises(CouplingError, match="sum to"):
        couple(beam, port, model=CouplingModel("scalar_paraxial", model_error=3e-3))


@pytest.mark.parametrize("kind", ["radial", "modal"])
def test_couple_s_remedy_for_a_held_shift_fits_the_plane(port, kind):
    """No element re-centres these planes: the remedy given is one that works."""
    if kind == "modal":
        plane = modal_plane(capillary(), [1.0, 0.0, 0.0, 0.0])
    else:
        plane = FieldPlane.from_analytic(
            port.grid,
            PlaneGeometry(0.0),
            radial_beam(port.grid, 0.64 * RADIUS),
            space=RadialGrid(300e-6, 128),
            medium=MEDIUM,
        )
    geometry = dataclasses.replace(plane.geometry, held=(1e-5, 0.0))
    held = dataclasses.replace(plane, geometry=geometry)
    with pytest.raises(CouplingError, match="Cartesian") as refused:
        couple(held, port, model=SCALAR)
    assert "Recentre" not in str(refused.value)
    assert "held=(0.0, 0.0)" in str(refused.value)
    bare = dataclasses.replace(geometry, held=(0.0, 0.0))
    couple(dataclasses.replace(held, geometry=bare), port, model=SCALAR)


def test_couple_refuses_unqualified_pairs_by_name(port):
    """A port without profiles, a plane without them, beyond the envelope, a fibre
    target for a beam beyond its envelope, mixed families, a general plane, another
    orientation or lattice."""
    grid = port.grid
    beam = FieldPlane.from_analytic(
        grid,
        PlaneGeometry(0.0),
        radial_beam(grid, 0.5 * RADIUS),
        space=RadialGrid(300e-6, 128),
        medium=MEDIUM,
    )
    bare = dataclasses.replace(beam, profiles=None)
    profiles = cast_profiles_or_none(port)
    no_profile_port = dataclasses.replace(port, profiles=None)
    with pytest.raises(CouplingError, match="no scalar profiles"):
        couple(bare, no_profile_port, model=SCALAR)
    del profiles
    modal = FieldPlane.from_samples(
        np.zeros((4, 1, grid.n_omega), dtype=complex),
        grid,
        PlaneGeometry(0.0),
        exterior="zero",
        basis=PlaneBasis("modal", "0" * 64),
    )
    with pytest.raises(CouplingError, match="carries no mode profiles"):
        couple(modal, port, model=SCALAR)
    many = capillary(modes=25).input_port()
    with pytest.raises(CouplingError, match="outside the envelope"):
        couple(beam, many, model=SCALAR)
    hybrid = capillary(modes=[MarcatiliMode(RADIUS, "Ar", PRESSURE, n=2)])
    assert hybrid.input_port().models == ("same_basis",)
    fibre = step_index(2.4e-6, 0.005, wavelength=800e-9, grid=GRID).input_port()
    assert fibre.lattice == port.lattice
    # V = 2.7 at 800 nm: beyond the beam-into-fibre envelope's range.
    with pytest.raises(CouplingError, match="v_target"):
        couple(beam, fibre, model=SCALAR)
    with pytest.raises(CouplingError, match="not qualified for a capillary plane"):
        couple(modal_plane(capillary(modes=2), [1.0, 0.0]), fibre, model=SCALAR)
    general = dataclasses.replace(
        modal, kind="general_modal", basis=PlaneBasis("general_modal", "0" * 64)
    )
    with pytest.raises(CouplingError, match="radial, Cartesian or modal"):
        couple(general, port, model=SCALAR)
    shifted = dataclasses.replace(
        beam,
        geometry=PlaneGeometry(0.0, normal=(0.0, 1.0, 0.0), x_axis=(1.0, 0.0, 0.0)),
    )
    with pytest.raises(CouplingError, match="oriented differently"):
        couple(shifted, port, model=SCALAR)
    other = capillary()
    longer = Simulation.from_capillary(
        RADIUS,
        1e-4,
        "Ar",
        PRESSURE,
        modes=4,
        n_save=2,
        noise=None,
        envelope=True,
        energy=1e-6,
        fwhm=30e-15,
        wavelength=800e-9,
        wavelength_limits=(700e-9, 920e-9),
        trange=400e-15,
    )
    with pytest.raises(CouplingError, match="regrid it first"):
        couple(beam, longer.input_port(), model=SCALAR)
    del other


def test_a_plane_elsewhere_is_told_where_and_how_to_be_restated():
    # Only the origins differ: each is named, and each kind's remedy is taken.
    port = capillary().input_port()
    away = PlaneGeometry(0.0, origin=(0.0, 0.0, 1e-3))
    pulse = GaussianPulse(wavelength=800e-9, fwhm=30e-15, energy=1e-6)
    beam = FieldPlane.from_pulse(
        SpatialPulse(pulse, 0.64 * RADIUS),
        port.grid,
        away,
        space=RadialGrid(300e-6, 64),
        medium=MEDIUM,
    )
    named = r"\(0\.0, 0\.0, 0\.001\).*\(0\.0, 0\.0, 0\.0\)"
    with pytest.raises(
        CouplingError, match=named + r".*transport\(plane, \[\], geom"
    ) as refused:
        couple(beam, port, model=SCALAR)
    assert "entrance is at the plane's origin, (0.0, 0.0, 0.001)" in str(refused.value)
    # The two lie on one axis, so nothing is lost by restating the plane.
    assert "off the entrance's axis" not in str(refused.value)
    placed, _ = transport(beam, [], geometry=port.geometry)
    couple(placed, port, model=SCALAR)
    modal = dataclasses.replace(
        modal_plane(capillary(), [1.0, 0.0, 0.0, 0.0]),
        geometry=away,
        basis=port.basis,
    )
    with pytest.raises(CouplingError, match=named + r".*replace\(plane, geometry=port"):
        couple(modal, port, model=SAME)
    couple(dataclasses.replace(modal, geometry=port.geometry), port, model=SAME)


@pytest.mark.parametrize(
    ("origin", "offset"),
    [
        ((50e-6, 0.0, 1e-3), r"50 um along x and 0 m along y"),
        ((0.0, -20e-6, 0.0), r"0 m along x and -20 um along y"),
    ],
)
def test_a_plane_off_the_axis_is_told_what_restating_it_drops(origin, offset):
    # Restated, a beam 50 um off the axis would enter on it.
    port = capillary().input_port()
    modal = dataclasses.replace(
        modal_plane(capillary(), [1.0, 0.0, 0.0, 0.0]),
        geometry=PlaneGeometry(0.0, origin=origin),
        basis=port.basis,
    )
    with pytest.raises(
        CouplingError, match=rf"lies {offset} off the entrance's axis.*drops"
    ):
        couple(modal, port, model=SAME)


def cast_profiles_or_none(port):
    """Return a port's profiles, which may be None."""
    return port.profiles


def test_from_analytic_records_and_refuses(port):
    """The analytic constructor's checks and its refusals."""
    grid = port.grid
    space = RadialGrid(300e-6, 64)
    index = np.where(grid.omega > 0, 1.0, 0.0)
    supported = FieldPlane.from_analytic(
        grid,
        PlaneGeometry(0.0),
        radial_beam(grid, 30e-6),
        space=space,
        index=index,
        support=200e-6,
    )
    assert supported.analytic is not None
    assert supported.analytic.support == 200e-6
    assert supported.analytic.error == max(
        supported.analytic.domain_change, supported.analytic.resolution_change
    )
    with pytest.raises(CouplingError, match="one"):
        FieldPlane.from_analytic(
            grid, PlaneGeometry(0.0), radial_beam(grid, 30e-6), space=space
        )
    with pytest.raises(CouplingError, match="outside the window"):
        FieldPlane.from_analytic(
            grid,
            PlaneGeometry(0.0),
            radial_beam(grid, 30e-6),
            space=space,
            index=index,
            support=1.0,
        )

    def wrong(r, omega):
        return np.zeros((r.size, 3, omega.size))

    with pytest.raises(CouplingError, match="n_pol 1 or 2"):
        FieldPlane.from_analytic(
            grid, PlaneGeometry(0.0), wrong, space=space, index=index
        )

    def broken(r, omega):
        return np.full((r.size, omega.size), np.nan)

    with pytest.raises(CouplingError, match="nonfinite"):
        FieldPlane.from_analytic(
            grid, PlaneGeometry(0.0), broken, space=space, index=index
        )
    with pytest.raises(CouplingError, match="reference index"):
        PlaneMetric.paraxial(space, -index, grid)
    with pytest.raises(CouplingError, match="takes a SpatialPulse"):
        FieldPlane.from_pulse(object(), grid, PlaneGeometry(0.0), space=space)
    beam = SpatialPulse(
        GaussianPulse(wavelength=800e-9, fwhm=30e-15, energy=1e-6), 3e-5
    )
    with pytest.raises(CouplingError, match="medium= or an index="):
        FieldPlane.from_pulse(beam, grid, PlaneGeometry(0.0), space=space)
    with pytest.raises(CouplingError, match="propz=0"):
        FieldPlane.from_pulse(
            SpatialPulse(beam.temporal, 3e-5, propz=1e-3),
            grid,
            PlaneGeometry(0.0),
            space=space,
            index=index,
        )
    measured = FieldPlane.from_pulse(
        beam, grid, PlaneGeometry(0.0), space=space, index=index
    )
    # The incident measure M0 holds the request, and the samples are scaled so that the
    # plane's energy is it, to the closed-form area against the grid's sum; the
    # reading without E_z is below it by a few parts in 1e5 for a 30 um beam at 800 nm.
    assert measured.energy() == pytest.approx(1e-6, rel=1e-12)
    assert measured.component_energy() == pytest.approx(1e-6, rel=1e-4)
    assert measured.component_energy() < measured.energy()


def test_outcouple_refuses_what_it_does_not_model(port):
    """Only a modal plane with profiles, into a matched medium, under 'matched'."""
    grid = port.grid
    plane = modal_plane(capillary(modes=2), [1.0, 0.0])
    space = RadialGrid(300e-6, 128)
    with pytest.raises(CouplingError, match="not both"):
        Outcouple(space, medium=MEDIUM, index=np.ones(grid.n_omega))
    with pytest.raises(CouplingError, match="core index"):
        Outcouple(space, medium=SpatialMedium()).apply(plane)
    with pytest.raises(CouplingError, match="with its profiles"):
        Outcouple(space).apply(dataclasses.replace(plane, profiles=None))
    matched = Outcouple(space, medium=MEDIUM).apply(plane)
    assert matched.plane.kind == "radial"
    assert matched.plane.provenance.history[-1].startswith("Outcouple(matched)")
    assert repr(Outcouple(space)) == "Outcouple(matched, RadialGrid)"


def test_the_report_prints_and_carries_its_terms(port):
    """The report's block, its budget and its admission items."""
    grid = port.grid
    plane = FieldPlane.from_analytic(
        grid,
        PlaneGeometry(0.0),
        radial_beam(grid, 0.5 * RADIUS),
        space=RadialGrid(300e-6, 128),
        medium=MEDIUM,
    )
    report = couple(plane, port, model=SCALAR).report
    names = [item.name for item in report.items]
    for name in (
        "angular",
        "numerical",
        "target metric",
        "source metric",
        "contrast",
        "envelope",
        "passivity",
    ):
        assert name in names
    assert report.budget == pytest.approx(
        sum(item.value for item in report.items if item.counted and item.value)
    )
    assert report.budget <= SCALAR_BUDGET
    assert all(item.passed for item in report.items)
    text = str(report)
    assert "budget" in text and "uncaptured" in text
    assert "array(" not in repr(report)
    angle = cone_angle(0.05)
    assert 1 - math.cos(angle) == pytest.approx(0.05 / 8, rel=1e-14)
    assert EPS0 > 0


def test_a_source_path_certificate_is_carried_beside_the_coupling(port):
    """A gradient run's rebuilt certificate reaches the report, separately."""
    grid = FieldGrid.from_limits(2e-3, 800e-9, (600e-9, 1.2e-6), 400e-15)
    gradient = Simulation.from_free(
        grid,
        RadialGrid(6e-4, 32),
        SpatialMedium("Ar", PressureGradient.two_point(2e-3, 1.0, 2.0)),
        [],
        SpatialPulse(GaussianPulse(wavelength=800e-9, fwhm=30e-15, energy=3e-9), 6e-5),
        settings=SimulationSettings(
            controller=PIController(rtol=1e-8, atol=1e-14),
            save_planes=[2e-3],
            dz_max=2e-4,
            dz_init=2e-4,
            backend="numpy_ref",
        ),
        noise=None,
    )
    flux = flux_of(gradient.translate().route)
    assert flux is not None and flux.admission is not None
    plane = dataclasses.replace(
        FieldPlane.from_analytic(
            port.grid,
            PlaneGeometry(0.0),
            radial_beam(port.grid, 0.5 * RADIUS),
            space=RadialGrid(400e-6, 128),
            medium=MEDIUM,
        ),
        certificate=flux.admission,
    )
    report = couple(plane, port, model=SCALAR).report
    assert report.certificate is flux.admission
    assert "path certificate" in str(report)
    plain = couple(dataclasses.replace(plane, certificate=None), port, model=SCALAR)
    assert plain.report.certificate is None
    assert "path certificate" not in str(plain.report)


def test_a_displaced_tilted_beam_launches_with_the_overlap_s_phase(port):
    """The launch's phase is that of the overlap, pinning the transform's sign.

    Every share is invariant under conjugating the field, and on every FreeGrid the
    origin phase is exp(-i pi m) for either sign, so neither catches a sign error;
    the phase of a coefficient does. A beam displaced by a distance that is not a
    multiple of the spacing and tilted has complex overlaps
    ``int J0(u_m r/a) E dA`` (optics convention), here by an independent polar
    Gauss--Legendre rule; the optics-convention launch b_m = sqrt(n_eff) a_m has
    the same phase, mode by mode.
    """
    grid = port.grid
    shift, tilt = 0.13 * RADIUS, 1.5e-3
    beam = cartesian_beam(grid, 0.5 * RADIUS, shift=shift, tilt=tilt)
    plane = FieldPlane.from_analytic(
        grid,
        PlaneGeometry(0.0),
        beam,
        space=FreeGrid(4 * RADIUS, 128, 4 * RADIUS, 128),
        medium=MEDIUM,
    )
    k_bin = int(np.argmin(np.abs(grid.omega - grid.omega0)))
    launched = couple(plane, port, model=SCALAR).launch.samples[:, 0, k_bin]
    nodes, weights = np.polynomial.legendre.leggauss(300)
    radii = 0.5 * RADIUS * (nodes + 1)
    n_theta = 128
    theta = 2 * np.pi * (np.arange(n_theta) + 0.5) / n_theta
    r = np.repeat(radii, n_theta)
    t = np.tile(theta, radii.size)
    area = np.repeat(0.5 * RADIUS * weights * radii, n_theta) * 2 * np.pi / n_theta
    field = beam(r * np.cos(t), r * np.sin(t), grid.omega[k_bin : k_bin + 1])[:, 0, 0]
    overlaps = np.array(
        [np.sum(area * j0(u * r / RADIUS) * field) for u in jn_zeros(0, 4)]
    )
    assert np.all(np.abs(np.angle(overlaps)) > 0.05)  # genuinely complex
    # Matched computations of one integral by two rules: measured 2e-14 rad.
    np.testing.assert_allclose(np.angle(launched / overlaps), 0.0, atol=1e-9)


def test_band_bins_outside_an_envelope_s_range_are_counted_in_full():
    """V across the band, and a capillary's leaky parameter, beyond the envelope.

    The step-index profiles are frozen at 1064 nm, but V grows with frequency: the
    bins where either fibre's V leaves the envelope's range are not bounded by it,
    so their incident share is added to the envelope item. A capillary bin whose
    leaky parameter exceeds the range is counted the same way.
    """
    wavelength = 1064e-9
    aperture = math.sqrt(1.45**2 * 2 * 0.005)
    target_radius = 2.35 / (2 * math.pi / wavelength * aperture)
    source = step_index(0.95 * target_radius, 0.005)
    target = step_index(target_radius, 0.005).input_port()
    plane = modal_plane(source, [1.0])
    # A budget that holds the uncovered share (about a quarter of the energy).
    report = couple(
        plane, target, model=CouplingModel("scalar_paraxial", model_error=0.5)
    ).report
    grid = target.grid
    v = grid.omega * target_radius * aperture / C
    beyond = (report.incident > 0) & (v > 2.4)
    share = float(np.sum(report.incident[beyond]) / report.incident_energy)
    assert share > 1e-3  # the blue side of the band: V above 2.4
    item = next(item for item in report.items if item.name == "envelope")
    # The same weighted sum in another order (the indices are constant here).
    assert item.value == pytest.approx(STEP_INDEX_ENVELOPE.bound + share, rel=1e-9)
    assert "outside its range" in item.note
    narrow = capillary(radius=21e-6, modes=1).input_port()
    wide = FieldPlane.from_analytic(
        narrow.grid,
        PlaneGeometry(0.0),
        radial_beam(narrow.grid, 12e-6),
        space=RadialGrid(150e-6, 128),
        medium=MEDIUM,
    )
    leaky_report = couple(
        wide, narrow, model=CouplingModel("scalar_paraxial", model_error=0.2)
    ).report
    leaky_item = next(item for item in leaky_report.items if item.name == "envelope")
    assert "outside its range" in leaky_item.note
