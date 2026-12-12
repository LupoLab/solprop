# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The realisation of a crystal launch as the kernel's branch amplitudes (SEP 8 5.2).

V-G4 (the launch round trip and its energy against the equal-flux sum and against
``int S_z`` of synthesised E and H), the signs of tilt, displacement, `propz` and
delay, the labels' roots in negative and positive uniaxial crystals, the mask and box
refusal at a stated launch budget, the entry at the displacement and the waist's
place, and the agreement with the backend's energy sum and SpatialPulse's build.

The resolved-beam tests use a 64-sample line: on the shared 16-sample line no
Gaussian fits both the window and the product box (a beam needs ``f q_max w >~ 7``
for the box and a window of about 7.4 waists, so ``n >~ 7.4^2 / (f pi)``, 35 at
``f = 0.5``): every waist from 25 to 180 um puts 2.5e-7 or more of its norm outside
the box or the window there, far above the rounding budget of 3.7e-12; it launches
only at a stated budget (1e-6 in its test). The Cartesian case is a 40 x 40 grid
(medium tier).
"""

import dataclasses
import math
import pickle
from dataclasses import dataclass
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest

from backends.crystal_cases import (
    FRAME,
    GRID,
    MEDIUM,
    ORIENTATION,
    TEST_THRESHOLDS,
    WAVELENGTH,
)
from backends.crystal_runs import centroid, crystal_case, quasi_cw_launch, run_final
from backends.crystal_runs import second_moment as variance
from bounds import EPS, assert_within, fft_bound, gamma
from builders import biaxial_medium, scaled_berreman, uniaxial_medium
from runtime_types import unchecked
from solprop import fourier
from solprop.backends.crystal_statistics import crystal_energy
from solprop.constants import EPS0, C
from solprop.crystal import (
    CrystalFrame,
    CrystalOrientation,
    apply_gauge,
    forward_branches,
    masked_branches,
)
from solprop.crystal.launch import CrystalLaunch
from solprop.exceptions import PlaneNormalRequiredError, PulseError, TranslationError
from solprop.grid import EnvelopeGrid, FieldGrid, FreeGrid, LineGrid, PlaneWaveGrid
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.spatial import SpatialMedium
from solprop.translate.crystal import degeneracy_cone, product_box
from solprop.translate.crystal_launch import (
    _equal_flux_energy,  # pyright: ignore[reportPrivateUsage]
    crystal_launch_state,
    cutoff_fraction_for_angle,
)
from solprop.translate.masks import build_masks

LINE = LineGrid(300e-6, 64)
"""A 600 um line of 64 samples: spacing 9.4 um, degeneracy cone 0.134 rad."""

CARTESIAN = FreeGrid(300e-6, 40, 300e-6, 40)
"""A 600 um square of 40 x 40 samples: spacing 15 um, cone 0.121 rad."""

FOCUS_LINE = LineGrid(150e-6, 64)
"""A 300 um line of 64 samples: spacing 4.7 um, cone 0.270 rad."""

WAIST = 60e-6
"""The resolved beams' 1/e^2 intensity radius, m: on LINE it keeps all but 6.9e-24
of its norm inside the box and the window."""

ENERGY = {"plane_wave": 10.0, "line": 1e-3, "cartesian": 1e-7}
"""The requested energy of each kind: J/m^2, J/m and J (test values)."""

_EIGEN_ROUNDING = gamma(64)
"""LAPACK's QR backward error on a 4 x 4 matrix, as a multiple of ``||K||``: the flux
normalisation's rounding before the eigenvector conditioning (as
``tests/backends/test_crystal_refusals.py`` bounds the flux Gram matrix)."""


@dataclass(frozen=True)
class _InBand:
    """A temporal pulse cut to the grid's active band: the protocol's own.

    On this grid's 142 fs window the 30 fs Gaussian is cut at 1.8e-7 of its peak
    intensity, which spreads 1.9e-9 of its energy outside the active band; a crystal
    launch counts that as off the sample mask (SEP 8 section 4.5). The resolved
    cases launch the band's content alone, so each holds its launch to what it
    tests; the leak is tested by itself.
    """

    pulse: GaussianPulse

    def build(self, grid):
        spectrum = self.pulse.build(grid)
        return np.where(np.asarray(grid.active_mask), spectrum, 0.0)


def _pulse(energy: float, *, wavelength: float = WAVELENGTH, t0: float = 0.0):
    return _InBand(
        GaussianPulse(wavelength=wavelength, fwhm=30e-15, energy=energy, t0=t0)
    )


def _realised(launch, space, *, medium=MEDIUM, launch_budget=0.0):
    # A budget of 0 (a test value) admits only the rounding the forming
    # transforms leave: the resolved-beam cases need no more.
    return crystal_launch_state(
        launch,
        GRID,
        space,
        medium,
        ORIENTATION,
        frame=FRAME,
        thresholds=TEST_THRESHOLDS,
        launch_budget=launch_budget,
    )


def _clearance(space) -> float:
    """The optic axis's clearance: its 0.4 rad from z less the cone and the margin."""
    omega = GRID.omega[build_masks(GRID).active_mask]
    cone = degeneracy_cone(
        MEDIUM,
        ORIENTATION,
        space,
        omega_low=float(np.min(omega)),
        omega_high=float(np.max(omega)),
        thresholds=TEST_THRESHOLDS,
    )
    # The gauge's sign rule holds inside arccos(sign_bound) (SEP 8 section 6.3).
    assert cone < math.acos(TEST_THRESHOLDS.sign_bound)
    return 0.4 - cone - TEST_THRESHOLDS.angular_margin


def _weights() -> np.ndarray:
    return fourier.energy_weights(GRID.n_omega, GRID.dt, kind="field")


def _requested(pulse) -> float:
    """The energy of a temporal pulse's built spectrum, as the launch reads it."""
    return float(fourier.energy_omega(pulse.build(GRID)[0, 0], GRID.dt, kind="field"))


def _space(kind: str):
    return {"plane_wave": PlaneWaveGrid(), "line": LINE, "cartesian": CARTESIAN}[kind]


def _beam(kind: str, energy: float, *, jones=(1.0,), **beam):
    pulse = _pulse(energy)
    return (
        pulse
        if kind == "plane_wave"
        else SpatialPulse(pulse, WAIST, jones=jones, **beam)
    )


def _tables(space, medium=MEDIUM):
    from solprop.translate.crystal import branch_tiles  # noqa: PLC0415

    return branch_tiles(
        medium, ORIENTATION, GRID, space, frame=FRAME, thresholds=TEST_THRESHOLDS
    )


@pytest.mark.parametrize("space", [PlaneWaveGrid(), LINE], ids=["plane_wave", "line"])
@pytest.mark.parametrize(
    ("n_o", "n_e", "label", "empty"),
    [
        (1.66, 1.55, "ordinary", 1),  # negative uniaxial: the ordinary wave is slow
        (1.66, 1.55, "extraordinary", 0),
        (1.55, 1.66, "ordinary", 0),  # positive uniaxial: the ordinary wave is fast
        (1.55, 1.66, "extraordinary", 1),
        (1.66, 1.55, "slow", 1),
        (1.55, 1.66, "fast", 0),
    ],
)
def test_launch_label_populates_only_its_root(space, n_o, n_e, label, empty):
    # SEP 8 sections 5.2 and 6.3 part 2: a label names the root by polarisation, so
    # "ordinary" is root 0 when n_o > n_e and root 1 when n_o < n_e; the other branch
    # is exactly zero (a hard mask, class P), the named one carries all the light.
    assert _clearance(space) > 0.0
    medium = uniaxial_medium(n_o, n_e)
    kind = "plane_wave" if isinstance(space, PlaneWaveGrid) else "line"
    state = _realised(
        CrystalLaunch.branch(label, _beam(kind, ENERGY[kind])), space, medium=medium
    ).state
    assert np.count_nonzero(state[:, empty]) == 0
    assert np.count_nonzero(state[:, 1 - empty]) > 0
    # The named root is the ordinary one: its field at q = 0 is normal to the optic
    # axis, which lies in the xz plane, so it is along y.
    if label == "ordinary":
        tables = _tables(space, medium)
        populated = state[0, 1 - empty] != 0
        ordinary = tables.field_map[0, :, 1 - empty][:, populated]
        assert np.all(np.abs(ordinary[1]) == np.max(np.abs(ordinary), axis=0))


@pytest.mark.medium
def test_launch_label_along_a_biaxial_principal_axis():
    # Medium tier: eight biaxial realisations, 2.3 s when written.
    # Non-critical geometry: z along principal axis 3 of a biaxial crystal (n =
    # 1.55, 1.60, 1.66), where axes 1 and 2 are both normal to z and either plane
    # is principal. A label names its plane by its normal: with normal 2 the
    # "in_plane" wave's e lies along axis 1 (n = 1.55, the fast root 1), with
    # normal 1 along axis 2 (n = 1.60, the slow root 0); "out_of_plane" is the
    # other. The axis comes from the frame or from the realisation's keyword, once;
    # missing, the refusal names both candidates and the root-order labels.
    medium = biaxial_medium(1.55, 1.60, 1.66)
    along = CrystalOrientation.from_wave_normal(0.0, 0.0)
    pulse = _pulse(ENERGY["plane_wave"])

    def realised(label, frame, **axis):
        return crystal_launch_state(
            CrystalLaunch.branch(label, pulse),
            GRID,
            PlaneWaveGrid(),
            medium,
            along,
            frame=frame,
            thresholds=TEST_THRESHOLDS,
            launch_budget=0.0,
            **axis,
        ).state

    slow = CrystalFrame.branch("slow", wavelength=WAVELENGTH)
    for normal, label, root in (
        (2, "in_plane", 1),
        (1, "in_plane", 0),
        (2, "out_of_plane", 0),
    ):
        framed = CrystalFrame.branch(
            "in_plane", wavelength=WAVELENGTH, plane_normal_axis=normal
        )
        for state in (
            realised(label, framed),
            realised(label, slow, plane_normal_axis=normal),
        ):
            assert np.any(state[:, root] != 0.0)
            assert np.all(state[:, 1 - root] == 0.0)
    with pytest.raises(PlaneNormalRequiredError, match="plane_normal_axis=1 or 2"):
        realised("in_plane", slow)
    with pytest.raises(TranslationError, match="differs from the frame's"):
        realised(
            "in_plane",
            CrystalFrame.branch("in_plane", wavelength=WAVELENGTH, plane_normal_axis=2),
            plane_normal_axis=1,
        )


def _round_trip_residual(state, tables, built, keep) -> tuple[float, float]:
    """``max |F_xy a - s E_xy|`` over the kept samples, over ``max |s E_xy|``.

    The scale ``s`` (the launch's energy normalisation) is read at the sample of
    largest ``|E|``, so the residual is the solve's rounding at two samples.
    """
    synthesised = np.einsum("cijb,cjb->cib", tables.field_map[:, :2], state)
    peak = np.unravel_index(np.argmax(np.abs(built) * keep[:, None]), built.shape)
    scale = synthesised[peak] / built[peak]
    difference = np.where(keep[:, None], synthesised - scale * built, 0.0)
    return float(np.max(np.abs(difference))), float(np.max(np.abs(scale * built)))


def test_launch_fields_round_trip():
    # V-G4, first half: laboratory fields -> branches -> laboratory fields. On every
    # admitted sample in the box F_xy a equals the built E_xy (to one scale, the
    # energy's), within the 2 x 2 solve's backward error gamma(16) times its
    # condition number, at each of the two samples the comparison divides.
    assert _clearance(LINE) > 0.0
    beam = SpatialPulse(_pulse(ENERGY["line"]), WAIST, jones=(0.6, 0.8j))
    realised = _realised(CrystalLaunch.fields(beam), LINE)
    tables = _tables(LINE)
    keep = tables.admitted & product_box(LINE, TEST_THRESHOLDS.product_margin)[:, None]
    built = beam.build(GRID, LINE, medium=SpatialMedium(material=1.66 + 0j))
    residual, scale = _round_trip_residual(realised.state, tables, built, keep)
    # Both components carry light, and F_xy is not orthogonal (the extraordinary
    # field has a z part): the solve is exercised.
    assert realised.condition > 1.0
    assert_within(
        residual,
        0.0,
        2 * gamma(16) * realised.condition,
        what="round trip",
        scale=scale,
    )


def _poynting_energy(state: np.ndarray, space) -> tuple[float, float]:
    """``int S_z dt dA`` of E and H synthesised from re-solved branch maps, and its
    flux normalisation's rounding bound.

    Independent of the tables: the branches are re-solved at ``q = 0.0 - k^(s)`` on
    the state's samples and gauged against the anchor (as
    ``tests/backends/test_crystal_refusals.py`` does), ``E = sum_j e_j a_j`` and
    ``H = sum_j h_j a_j`` formed in the kernel's convention, inverse-transformed to
    real fields (the transverse inverse dividing by n, then the temporal inverse on
    the n_t coarse samples), and ``(E x H)_z`` summed over time (dt) and the
    transverse measure (dx dy, dx, or 1).
    """
    n_columns = state.shape[0]
    k_x, k_y = np.asarray(space.k_x), np.asarray(space.k_y)
    q_x = 0.0 - np.tile(k_x, k_y.size)
    q_y = 0.0 - np.repeat(k_y, k_x.size)
    column, bin_ = np.nonzero(np.any(state != 0.0, axis=1))
    omega = GRID.omega[bin_]
    permittivity = MEDIUM.permittivity_lab(omega, ORIENTATION)
    masked = masked_branches(
        permittivity,
        omega,
        q_x[column],
        q_y[column],
        **TEST_THRESHOLDS.masked_keywords(),
    )
    assert np.all(masked.admitted)
    anchor_omega = np.asarray(GRID.omega[_tables(PlaneWaveGrid()).anchor_bin])
    anchor = forward_branches(
        MEDIUM.permittivity_lab(anchor_omega, ORIENTATION),
        anchor_omega,
        np.asarray(0.0),
        np.asarray(0.0),
        separation_margin=TEST_THRESHOLDS.separation_margin,
    )
    gauged = apply_gauge(
        masked.branches,
        anchor,
        admitted=masked.admitted,
        **TEST_THRESHOLDS.gauge_keywords(),
    )
    amplitudes = state[column, :, bin_]
    electric = np.zeros((n_columns, 3, GRID.n_omega), complex)
    magnetic = np.zeros((n_columns, 3, GRID.n_omega), complex)
    electric[column, :, bin_] = np.einsum("sij,sj->si", gauged.electric, amplitudes)
    magnetic[column, :, bin_] = np.einsum("sij,sj->si", gauged.magnetic, amplitudes)
    shape = (k_y.size, k_x.size, 3, GRID.n_omega)
    if isinstance(space, PlaneWaveGrid):
        electric_x, magnetic_x, area = (
            electric.reshape(shape),
            magnetic.reshape(shape),
            1.0,
        )
    else:
        electric_x = np.fft.ifft2(electric.reshape(shape), axes=(0, 1))
        magnetic_x = np.fft.ifft2(magnetic.reshape(shape), axes=(0, 1))
        area = float(space.spatial_weights[0])
        assert np.all(space.spatial_weights == area)
    field = np.fft.irfft(electric_x, n=GRID.n_t, axis=-1)
    flux_field = np.fft.irfft(magnetic_x, n=GRID.n_t, axis=-1)
    poynting = field[..., 0, :] * flux_field[..., 1, :] - (
        field[..., 1, :] * flux_field[..., 0, :]
    )
    flux_bound = _EIGEN_ROUNDING * float(
        np.max(_conditioning(permittivity, omega, q_x[column], q_y[column]))
    )
    return float(np.sum(poynting)) * GRID.dt * area, flux_bound


def _conditioning(permittivity, omega, k_x, k_y) -> np.ndarray:
    """``cond(V) ||K|| / (omega / c)`` of each sample's scaled Berreman eigenproblem."""
    scaled, _ = scaled_berreman(permittivity, omega, k_x, k_y)
    _, vectors = np.linalg.eig(scaled)
    return (
        np.linalg.cond(vectors) * np.linalg.norm(scaled, 2, axis=(-2, -1)) * C / omega
    )


@pytest.mark.parametrize("member", ["ordinary", "fields"])
@pytest.mark.parametrize(
    "kind", ["plane_wave", "line", pytest.param("cartesian", marks=pytest.mark.medium)]
)
def test_launch_energy_against_sum_and_poynting(kind, member):
    # V-G4, second half (SEP 8 section 4.4): the launched energy (the temporal
    # pulse's built energy, J/m^2, J/m or J, less the removed share) against
    # (eps0 c / 2) sum |a|^2 w_c w_b,
    # to the rounding of the sum, gamma(n_columns n_omega); and against int S_z of
    # independently synthesised E and H, to the flux normalisation's rounding plus
    # one FFT round trip, fft_bound(n_t n_columns). A fields member with both
    # components exercises the cross-branch flux, which vanishes only for
    # flux-orthogonal maps.
    space = _space(kind)
    if kind != "plane_wave":
        assert _clearance(space) > 0.0
    if member == "ordinary":
        launch = CrystalLaunch.ordinary(_beam(kind, ENERGY[kind]))
    elif kind == "plane_wave":
        launch = CrystalLaunch.fields(_pulse(ENERGY[kind]), jones=(0.6, 0.8j))
    else:
        launch = CrystalLaunch.fields(_beam(kind, ENERGY[kind], jones=(0.6, 0.8j)))
    realised = _realised(launch, space)
    state = realised.state
    # The launch keeps what it zeroed off: the request less the removed share, a
    # rounding-level share here (4.3e-11 on the Cartesian grid when written).
    requested = _requested(_pulse(ENERGY[kind])) * (1.0 - realised.removed_share)
    n_samples = space.n_columns * GRID.n_omega
    summed = _equal_flux_energy(state, np.asarray(space.spectral_weights), _weights())
    assert_within(summed, requested, gamma(n_samples), what=f"{kind} equal-flux sum")
    synthesised, flux_bound = _poynting_energy(state, space)
    bound = flux_bound + fft_bound(GRID.n_t * space.n_columns)
    assert_within(synthesised, requested, bound, what=f"{kind} int S_z")


@pytest.mark.parametrize("kind", ["plane_wave", "line"])
def test_launch_energy_uses_crystal_energy_weights(kind):
    # The launch is normalised with the same temporal weights (energy_weights,
    # kind="field", end bins included) and the same column weights as the
    # backend's crystal_energy, in the same products and order: the two energies
    # of one state are equal to the bit. The column weight the assembled tables
    # hold is the grid's spectral weight, exactly.
    space = _space(kind)
    launch = CrystalLaunch.ordinary(_beam(kind, ENERGY[kind]))
    state = _realised(launch, space).state
    case = crystal_case(
        space,
        MEDIUM,
        ORIENTATION,
        lambda *_: state,
        frame=FRAME,
        length=1e-4,
        steps=1,
        grid=GRID,
    )
    assert np.array_equal(case.tables.column_weight, space.spectral_weights)
    weights = _weights()
    ours = _equal_flux_energy(state, np.asarray(space.spectral_weights), weights)
    assert crystal_energy(state, case.tables, weights) == ours
    # The end bins (zero frequency and Nyquist) weigh a quarter of the others, but
    # they lie outside the active band, so off the sample mask: the launch is
    # exactly zero there, and their weights cannot enter either sum.
    assert not GRID.active_mask[0] and not GRID.active_mask[-1]
    assert np.all(state[..., 0] == 0.0) and np.all(state[..., -1] == 0.0)


@pytest.mark.parametrize("kind", ["plane_wave", "line"])
def test_launch_matches_quasi_cw_launch(kind):
    # The same Gaussian pulse on the slow branch, at one energy, built by the launch
    # and by the backend tests' helper quasi_cw_launch. The helper takes a peak field
    # (its launch is scaled here to the launch's energy) and a 1/e field radius
    # (SpatialPulse's 1/e^2 intensity radius: the same number). It samples the
    # pulse on the fine time grid and crops the transform, where GaussianPulse
    # samples it on the coarse grid: the two discrete spectra differ by the coarse
    # sampling's aliasing in the far wings (2.0e-6 of the peak when written), which
    # no launch can remove. So the launch is held to one normalisation of rounding,
    # 64 eps of the peak, against the helper's construction evaluated on the coarse
    # samples, and to that plus the helpers' own coarse-to-fine difference against
    # the helper itself.
    space = _space(kind)
    fwhm = 30e-15
    pulse = _InBand(
        GaussianPulse(wavelength=WAVELENGTH, fwhm=fwhm, energy=ENERGY[kind])
    )
    beam = pulse if kind == "plane_wave" else SpatialPulse(pulse, WAIST)
    state = _realised(CrystalLaunch.slow(beam), space).state
    tables = _tables(space)
    box = product_box(space, TEST_THRESHOLDS.product_margin)
    weights = np.asarray(space.spectral_weights)

    def scaled(launch: np.ndarray) -> np.ndarray:
        return launch * math.sqrt(
            _requested(pulse) / _equal_flux_energy(launch, weights, _weights())
        )

    waist = None if kind == "plane_wave" else WAIST
    spec = quasi_cw_launch(
        branch=0, wavelength=WAVELENGTH, fwhm=fwhm, peak_field=1.0, waist=waist
    )
    fine = scaled(spec(tables.admitted, box, GRID, space))
    # The helper's construction on the coarse samples: t_fine replaced by t, the
    # transform uncropped.
    coarse_grid = cast(
        "FieldGrid",
        SimpleNamespace(t_fine=GRID.t, crop_index=slice(None), pad_scale=1.0),
    )
    coarse = scaled(spec(tables.admitted, box, coarse_grid, space))
    peak = float(np.max(np.abs(coarse)))
    np.testing.assert_allclose(state, coarse, rtol=0, atol=64 * EPS * peak)
    aliasing = float(np.max(np.abs(fine - coarse)))
    np.testing.assert_allclose(state, fine, rtol=0, atol=aliasing + 64 * EPS * peak)


def _own_share(beam, space, keep) -> float:
    """The share of the beam's energy-weighted squared norm off `keep`, by fsum.

    ``w_c w_b |E|^2`` over every bin: a bin outside the active band is off M.
    """
    built = beam.build(GRID, space, medium=SpatialMedium(material=1.66 + 0j))
    weight = np.asarray(space.spectral_weights)[:, None] * _weights()[None, :]
    norm = weight * np.sum(np.abs(built) ** 2, 1)
    return math.fsum(norm[~keep]) / math.fsum(norm.ravel())


@pytest.mark.medium
def test_launch_refuses_content_off_the_mask_or_box():
    # SEP 8 section 5.5: a launch with content off M or beyond the product margin is
    # refused. At a stated budget of 0, content within the rounding budget
    # 8 n_columns n_omega eps is still zeroed and its share reported, never
    # refused; above it the launch is refused, naming the share.
    assert _clearance(LINE) > 0.0
    budget = 8 * LINE.n_columns * GRID.n_omega * EPS
    box = product_box(LINE, TEST_THRESHOLDS.product_margin)
    keep = _tables(LINE).admitted & box[:, None]
    spacing = float(LINE.x[1] - LINE.x[0])
    narrow = SpatialPulse(_pulse(ENERGY["line"]), 2 * spacing)
    wide = SpatialPulse(_pulse(ENERGY["line"]), 90e-6)
    narrow_share, wide_share = (
        _own_share(narrow, LINE, keep),
        _own_share(wide, LINE, keep),
    )
    # Each beam reaches the check it is meant to: one above the budget, one with
    # content to zero below it (1.5e-12 against 1.5e-11 when written).
    assert narrow_share > budget and 0.0 < wide_share < budget
    with pytest.raises(TranslationError, match=f"puts {narrow_share:.3e} of its"):
        _realised(CrystalLaunch.ordinary(narrow), LINE)
    realised = _realised(CrystalLaunch.ordinary(wide), LINE)
    assert np.all(realised.state[~box] == 0.0)
    assert np.all(
        realised.state[np.broadcast_to(~keep[:, None, :], realised.state.shape)] == 0.0
    )
    # Its own share, summed in another order: the sums' rounding apart.
    assert_within(
        realised.removed_share, wide_share, gamma(LINE.n_columns * GRID.n_omega)
    )


COARSE = LineGrid(300e-6, 16)
"""A 600 um line of 16 samples: spacing 37.5 um, where no Gaussian fits the box."""


@pytest.mark.medium
def test_launch_budget_zeroes_a_stated_share_without_rescaling():
    # SEP 8 section 5.5 refuses content off M or outside the box and states no
    # level: the caller states it. A 120 um waist on the 16-sample line puts
    # 2.5e-7 of its norm outside the box (the continuum's erfc(Q w / sqrt 2) is
    # 5e-7; the sampled sum, at q spacing 1.05 / w, is smaller), between the test
    # budgets 1e-9 and 1e-6. Within the budget the share is zeroed and reported
    # (the test's own sum of w_c w_b |E|^2, in another order: gamma of the
    # samples apart), and nothing makes it up: the launched energy, by the test's
    # own weights, is the request times one less that share.
    assert _clearance(COARSE) > 0.0
    beam = SpatialPulse(_pulse(ENERGY["line"]), 120e-6)
    tables = _tables(COARSE)
    box = product_box(COARSE, TEST_THRESHOLDS.product_margin)
    keep = tables.admitted & box[:, None]
    share = _own_share(beam, COARSE, keep)
    assert 1e-9 < share < 1e-6
    samples = COARSE.n_columns * GRID.n_omega
    with pytest.raises(TranslationError, match=f"puts {share:.3e} of its") as refused:
        _realised(CrystalLaunch.ordinary(beam), COARSE, launch_budget=1e-9)
    assert "launch budget of 1.000e-09" in str(refused.value)
    realised = _realised(CrystalLaunch.ordinary(beam), COARSE, launch_budget=1e-6)
    assert_within(realised.removed_share, share, gamma(samples), what="share")
    state = realised.state
    assert np.all(state[np.broadcast_to(~keep[:, None, :], state.shape)] == 0.0)
    launched = (
        0.5
        * EPS0
        * C
        * math.fsum(
            (
                np.asarray(COARSE.spectral_weights)[:, None, None]
                * _weights()
                * np.abs(state) ** 2
            ).ravel()
        )
    )
    expected = _requested(beam.temporal) * (1.0 - share)
    assert_within(launched, expected, gamma(samples), what="launched energy")


@pytest.mark.parametrize("kind", ["plane_wave", "line"])
def test_launch_counts_content_outside_the_band_as_off_the_mask(kind):
    # A sample outside the active band is off M (SEP 8 section 4.5, the mask's
    # first condition), so a launch's spectrum outside the band is judged by the
    # budget on every kind, where SpatialPulse.build on the free-space route cuts it
    # silently. The 30 fs Gaussian, cut by the 142 fs window, leaks its share L (the
    # test's own sum of w_b |E|^2 outside the band). A spatial beam's shape is built
    # on the band, so its transverse share T is of the in-band part, and the
    # removed share is L + T - L T: on the 64-sample line T is the waist's tail
    # beyond the box, 7e-24 when written, so plane wave and line remove the same
    # share to T plus rounding. Refused at a test budget of 0, launched at 1e-8 with
    # the request less that share (gamma of the samples apart: the test's sums and
    # the realisation's in other orders). A 400 nm pulse, almost wholly below the
    # band's 500 nm edge, is refused on each kind with the band's remedy.
    space = _space(kind)
    pulse = GaussianPulse(wavelength=WAVELENGTH, fwhm=30e-15, energy=ENERGY[kind])
    spectrum = np.abs(pulse.build(GRID)[0, 0]) ** 2 * _weights()
    leak = math.fsum(spectrum[~GRID.active_mask]) / math.fsum(spectrum)
    assert 1e-10 < leak < 1e-8
    transverse = 0.0
    beam = pulse
    if kind != "plane_wave":
        beam = SpatialPulse(pulse, WAIST)
        tables = _tables(space)
        keep = (
            tables.admitted
            & product_box(space, TEST_THRESHOLDS.product_margin)[:, None]
        )
        transverse = _own_share(SpatialPulse(_InBand(pulse), WAIST), space, keep)
        assert transverse < 1e-20
    share = leak + transverse - leak * transverse
    samples = space.n_columns * GRID.n_omega
    with pytest.raises(TranslationError, match=f"puts {share:.3e} of its"):
        _realised(CrystalLaunch.ordinary(beam), space)
    realised = _realised(CrystalLaunch.ordinary(beam), space, launch_budget=1e-8)
    assert_within(realised.removed_share, share, gamma(samples), what="share")
    assert_within(
        realised.removed_share, leak, gamma(samples) + transverse / leak, what="leak"
    )
    weights = np.asarray(space.spectral_weights)[:, None, None] * _weights()
    launched = (
        0.5 * EPS0 * C * math.fsum((weights * np.abs(realised.state) ** 2).ravel())
    )
    assert_within(
        launched, _requested(pulse) * (1.0 - share), gamma(samples), what="energy"
    )
    violet = GaussianPulse(wavelength=400e-9, fwhm=30e-15, energy=ENERGY[kind])
    if kind != "plane_wave":
        violet = SpatialPulse(violet, WAIST)
    with pytest.raises(TranslationError, match="outside the field grid's active band"):
        _realised(CrystalLaunch.ordinary(violet), space, launch_budget=0.5)


def test_launch_reports_the_largest_member_share_not_the_last():
    # The removed share is the largest of the members' (SEP 8 section 5.5): a 60 fs
    # member, which the 142 fs window cuts and so leaks out of the band (1.2e-4 when
    # written), ahead of a 30 fs member that leaks far less, reports the first one's
    # share, each member's realised alone.
    space = PlaneWaveGrid()
    wide = GaussianPulse(wavelength=WAVELENGTH, fwhm=60e-15, energy=1.0)
    short = GaussianPulse(wavelength=WAVELENGTH, fwhm=30e-15, energy=1.0)
    budget = 1e-3  # a test value
    alone = [
        _realised(CrystalLaunch.ordinary(one), space, launch_budget=budget)
        for one in (wide, short)
    ]
    shares = [one.removed_share for one in alone]
    assert shares[0] > 10.0 * shares[1] > 0.0
    both = CrystalLaunch.ordinary(wide) + CrystalLaunch.ordinary(short)
    assert _realised(both, space, launch_budget=budget).removed_share == shares[0]


@pytest.mark.parametrize("budget", [-1e-9, 1.0, math.nan, math.inf, True, "0"])
def test_launch_budget_is_validated(budget):
    # Past the test session's type hook, as production runs: the function's own
    # refusal of a budget outside [0, 1), not finite, a bool or not a number.
    with pytest.raises(TranslationError, match="launch_budget must be finite"):
        unchecked(crystal_launch_state)(
            CrystalLaunch.ordinary(_pulse(1.0)),
            GRID,
            PlaneWaveGrid(),
            MEDIUM,
            ORIENTATION,
            frame=FRAME,
            thresholds=TEST_THRESHOLDS,
            launch_budget=budget,
        )


def _propagated(state, space, *, length, medium):
    """The linear operator ``D`` of an assembled run with no tensor, and its case."""
    case = crystal_case(
        space,
        medium,
        ORIENTATION,
        lambda *_: state,
        frame=FRAME,
        length=length,
        steps=4,
        grid=GRID,
    )
    operator = case.translation.problem.linear.phi_constant
    assert operator is not None
    return case, np.asarray(operator)


def test_launch_tilt_moves_the_beam_towards_plus_x():
    # SpatialPulse's promise, in the kernel convention: a positive tilt[0] moves the
    # beam towards +x with z. The populated columns lie at stored k^(s) < 0, physical
    # q = -k^(s) > 0, with the power-weighted mean k sin(theta), k = n_o omega / c at
    # each bin (the sampled Gaussian's mean is its centre to exp(-2 pi^2 / (dk w)^2),
    # nothing). Propagated linearly (no tensor) by the run's own exp(D z) and by the
    # reference backend, the ordinary beam (no walk-off) moves by z <q / k_z>: with
    # k_z = sqrt(k^2 - q^2), <q> = q_0 and var(q) = 1 / w^2 for |a|^2 ~
    # exp(-(q - q_0)^2 w^2 / 2), <q / k_z> = tan(theta) (1 + 3 <1/k^2> / (2 w^2)) to
    # next order (the correction is 4.1e-6). The residual, 1.2e-7 relative when
    # written, is the circular mean's reading of a beam made slightly asymmetric by
    # the odd terms of k_z; the bound is 1e-6, about 8 times it, below the
    # correction, so the tilt's sign and size and the correction are all held.
    assert _clearance(LINE) > 0.0
    medium = uniaxial_medium(1.66, 1.55)
    # 0.003 rad: the tilt's q = 3.0e4 rad/m keeps (f q_max - q) w = 8.3 inside the box
    # (0.01 rad puts 7.7e-6 of the norm outside it at this waist).
    tilt = 0.003
    beam = SpatialPulse(_pulse(ENERGY["line"]), WAIST, tilt=(tilt, 0.0))
    state = _realised(CrystalLaunch.ordinary(beam), LINE, medium=medium).state
    power = np.abs(state[:, 0]) ** 2
    stored = np.asarray(LINE.k_x)[:, None]
    q_mean = -float(np.sum(stored * power) / np.sum(power))
    wavenumber = 1.66 * np.asarray(GRID.omega) / C
    assert q_mean > 0.0
    k_mean = float(np.sum(wavenumber * power) / np.sum(power))
    assert_within(q_mean, k_mean * math.sin(tilt), gamma(power.size), what="mean q")

    length = 3e-3
    case, operator = _propagated(state, LINE, length=length, medium=medium)
    start = centroid(state, case, branch=0)[0]
    moved = centroid(state * np.exp(operator * length), case, branch=0)[0]
    run = centroid(run_final(case), case, branch=0)[0]
    live = wavenumber > 0
    inverse_square = float(
        np.sum(power[:, live] / wavenumber[live] ** 2) / np.sum(power)
    )
    expected = length * math.tan(tilt) * (1 + 1.5 * inverse_square / WAIST**2)
    assert moved - start > 0.0
    assert_within(moved - start, expected, 1e-6, what="tilted centroid")
    assert_within(run - start, expected, 1e-6, what="tilted centroid, run")


@pytest.mark.medium
def test_launch_tilt_turns_the_beam_about_its_centre():
    # As SpatialPulse tilts before it displaces, a displaced beam is tilted about its
    # own centre: the displaced, tilted launch is the centred tilted one shifted by
    # x0, the factor exp(-i k^(s) x0) on each stored column (the build's shift),
    # with no frequency-dependent phase exp(-i k x0 sin(theta)) (1.5 rad at 1030 nm
    # here, which a tilt about the origin would add). The two differ where the tilt's
    # phase ramp, not periodic on the window, meets the beam's field at the window's
    # nearer edge, exp(-((W/2 - x0) / w)^2) = 2.9e-8 of the peak, times at most 2
    # for the ramp's jump: the bound, with one FFT round trip's rounding (measured
    # 1.9e-8 when written).
    assert _clearance(LINE) > 0.0
    x0, tilt = 50e-6, (0.003, 0.0)
    pulse = _pulse(ENERGY["line"])
    centred = SpatialPulse(pulse, WAIST, tilt=tilt)
    moved = SpatialPulse(pulse, WAIST, tilt=tilt, displacement=(x0, 0.0))
    reference = _realised(CrystalLaunch.ordinary(centred), LINE).state
    shifted = reference * np.exp(-1j * np.asarray(LINE.k_x) * x0)[:, None, None]
    state = _realised(CrystalLaunch.ordinary(moved), LINE).state
    peak = float(np.max(np.abs(shifted)))
    edge = math.exp(-(((LINE.radius_x - x0) / WAIST) ** 2))
    bound = 2 * edge + fft_bound(LINE.n_columns * GRID.n_omega)
    assert_within(state, shifted, bound, scale=peak)


@pytest.mark.medium
def test_launch_displacement_and_delay_signs():
    # A displacement of +x0 puts the laboratory field's centroid at +x0: E = F_E a per
    # stored column, inverse-transformed over (n_y, n_x) with x fastest. A delay t0 > 0
    # puts the field's peak t0 later: the stored spectrum is the raw transform of the
    # real samples on grid.t.
    assert _clearance(LINE) > 0.0
    x0 = 50e-6
    beam = SpatialPulse(_pulse(ENERGY["line"]), WAIST, displacement=(x0, 0.0))
    state = _realised(CrystalLaunch.ordinary(beam), LINE).state
    tables = _tables(LINE)
    electric = np.einsum("cijb,cjb->cib", tables.field_map, state)
    nodes = np.fft.ifft(electric, axis=0)  # a line: n_y = 1, the columns are x
    density = np.sum(_weights() * np.sum(np.abs(nodes) ** 2, axis=1), axis=-1)
    mean = float(np.sum(density * LINE.x) / np.sum(density))
    # The density is symmetric about x0 to rounding (1.5e-15 relative when written):
    # one FFT round trip's bound.
    assert_within(
        mean, x0, fft_bound(LINE.n_columns * GRID.n_omega), what="displaced centroid"
    )

    def peak_time(t0: float) -> float:
        launched = _realised(
            CrystalLaunch.ordinary(_pulse(1.0, t0=t0)), PlaneWaveGrid()
        )
        field = np.fft.irfft(launched.state[0, 0], n=GRID.n_t)
        return float(GRID.t[np.argmax(np.abs(field))])

    delay = 20e-15
    assert abs(peak_time(delay) - peak_time(0.0) - delay) <= GRID.dt


def test_launch_propz_places_the_waist():
    # A negative propz puts the waist at z = -propz inside the crystal: the launch is
    # the waist's field carried back by the run's own operator. For a waist field real
    # up to a linear phase and a z-independent operator even in q (the ordinary
    # branch), the variance about the centroid is
    #     var(z) = var(z_f) + (z - z_f)^2 Var(dk_z/dq),
    # even in z - z_f to all orders, so only rounding breaks the symmetry. The scan's
    # curvature, (L / 2 z_R)^2 = 2.5e-4 with z_R = 3.2 mm, is far above that bound.
    clearance = _clearance(FOCUS_LINE)
    assert clearance > 0.0
    medium = uniaxial_medium(1.66, 1.55)
    length = 1e-4
    focus = length / 2
    beam = SpatialPulse(_pulse(ENERGY["line"]), 25e-6, propz=-focus)
    realised = _realised(CrystalLaunch.ordinary(beam), FOCUS_LINE, medium=medium)
    # The box keeps all but this share of the beam's norm (2.6e-18 when written).
    assert realised.removed_share < 1e-15
    case, operator = _propagated(
        realised.state, FOCUS_LINE, length=length, medium=medium
    )
    z = np.linspace(0.0, length, 21)
    spread = np.array(
        [
            variance(realised.state * np.exp(operator * step), case, branch=0)
            for step in z
        ]
    )
    assert int(np.argmin(spread)) == 10 and z[10] == focus
    # spread[k] against spread[20 - k], k = 0 to 9.
    asymmetry = float(np.max(np.abs(spread[:10] - spread[:10:-1])))
    curvature = (spread[0] - spread[10]) / spread[10]
    rounding = fft_bound(FOCUS_LINE.n_columns * GRID.n_omega)
    assert asymmetry <= rounding * spread[10]
    assert curvature > 1e3 * rounding

    # In the frame of the ordinary branch (constant index 1.66), the column at q = 0
    # is carried by exp(-i (k_z - beta1 omega) propz) = 1: the frame's group delay
    # takes out the pulse's transit, so the launch keeps its delay. Its phase there
    # is the frame's rounding, a centred difference good to eps / h = 2.2e-11
    # relative (h = 1e-5), times beta1 omega |propz| (1137 rad at the band's
    # top), with the operator's own rounding.
    at_waist = _realised(
        CrystalLaunch.ordinary(SpatialPulse(_pulse(ENERGY["line"]), 25e-6)),
        FOCUS_LINE,
        medium=medium,
    ).state[0, 0]
    live = at_waist != 0
    phase = np.angle(realised.state[0, 0, live] / at_waist[live])
    transit = 1.66 * float(np.max(GRID.omega[live])) / C * focus
    bound = (2 * EPS / 1e-5 + gamma(8)) * transit
    assert float(np.max(np.abs(phase))) <= bound


def _ray_slope(tilt: float, *, n_o: float, n_e: float) -> float:
    """The centroid's dx/dz of an extraordinary plane wave tilted by `tilt` in x.

    From the index surface alone: with the optic axis ``a = R e_3`` in the
    laboratory and ``k = (q, 0, k_z)`` in units of omega / c, the extraordinary
    wave obeys ``(k.a)^2 / n_o^2 + (|k|^2 - (k.a)^2) / n_e^2 = 1``, a quadratic in
    ``k_z``; the ray moves at ``-dk_z/dq`` (the surface's normal), taken at
    ``q = k_z(0) sin(tilt)``, the launch's own tilt, by a centred difference of
    step 1e-6 (its truncation, the third derivative times h^2 / 6, is about 1e-13).
    """
    axis = np.asarray(ORIENTATION.rotation)[:, 2]

    def k_z(q: float) -> float:
        quadratic = axis[2] ** 2 / n_o**2 + (1 - axis[2] ** 2) / n_e**2
        linear = 2 * q * axis[0] * axis[2] * (1 / n_o**2 - 1 / n_e**2)
        constant = q**2 * (axis[0] ** 2 / n_o**2 + (1 - axis[0] ** 2) / n_e**2) - 1
        root = math.sqrt(linear**2 - 4 * quadratic * constant)
        return (root - linear) / (2 * quadratic)

    q, step = k_z(0.0) * math.sin(tilt), 1e-6
    return -(k_z(q + step) - k_z(q - step)) / (2 * step)


@pytest.mark.medium
@pytest.mark.parametrize("label", ["ordinary", "extraordinary"])
def test_launch_enters_at_its_displacement_and_finds_its_waist(label):
    # SpatialPulse's convention: the tilt and the displacement act at the launch
    # plane, after propz, so the beam's centroid at z = 0 is the displacement for
    # either branch: the carried waist is recentred bin by bin (an extraordinary
    # branch walks off over propz), the tilt's screen keeps |.| at each node, and
    # the shift moves the circular centroid by x0 exactly but for the wrapped pair
    # of band-edge columns, where the field is exp(-(pi w / dx)^2 / 4) ~ 1e-61 of
    # its peak. So the launch is held to rounding: one FFT round trip's bound of
    # the half-window (measured 7e-16 of it when written).
    # Propagated linearly (no tensor) by the run's own exp(D z), the beam's second
    # moment is least at z = -propz (the scan's step is 25 um; the tilt moves the
    # focus by about (k''(q0) / k''(0) - 1) |propz|, 0.1 um), and its centroid there
    # is x0 - propz dx/dz: tan(tilt) for the ordinary wave and the ray slope of the
    # extraordinary one at its tilted wave normal, 0.0549, which tan(tilt) +
    # tan(rho) = 0.0546 misses by its change with the tilt. The beam's spread in q
    # changes the mean slope by about 3 / (2 (k w)^2) = 2.4e-5 relative (the tilt
    # test's correction): the bound is 1e-4 of the shift (measured 2.4e-5 for the
    # ordinary wave, 1.6e-6 for the extraordinary, when written).
    assert _clearance(FOCUS_LINE) > 0.0
    n_o, n_e = 1.66, 1.55
    medium = uniaxial_medium(n_o, n_e)
    x0, tilt, propz = 20e-6, 0.003, -5e-4
    beam = SpatialPulse(
        _pulse(ENERGY["line"]),
        25e-6,
        tilt=(tilt, 0.0),
        displacement=(x0, 0.0),
        propz=propz,
    )
    frame = CrystalFrame.branch(label, wavelength=WAVELENGTH)
    state = crystal_launch_state(
        getattr(CrystalLaunch, label)(beam),
        GRID,
        FOCUS_LINE,
        medium,
        ORIENTATION,
        frame=frame,
        thresholds=TEST_THRESHOLDS,
        launch_budget=0.0,
    ).state
    branch = 0 if label == "ordinary" else 1  # negative uniaxial: o is slow
    case = crystal_case(
        FOCUS_LINE,
        medium,
        ORIENTATION,
        lambda *_: state,
        frame=frame,
        length=2 * abs(propz),
        steps=4,
        grid=GRID,
    )
    operator = np.asarray(case.translation.problem.linear.phi_constant)
    entry = centroid(state, case, branch=branch)[0]
    rounding = fft_bound(FOCUS_LINE.n_columns * GRID.n_omega)
    assert_within(entry, x0, rounding, scale=FOCUS_LINE.radius_x, what="entry")
    z = np.linspace(0.0, 2 * abs(propz), 41)
    spread = [
        variance(state * np.exp(operator * step), case, branch=branch) for step in z
    ]
    assert z[int(np.argmin(spread))] == -propz
    slope = (
        math.tan(tilt) if label == "ordinary" else _ray_slope(tilt, n_o=n_o, n_e=n_e)
    )
    waist = centroid(state * np.exp(operator * -propz), case, branch=branch)[0]
    assert_within(waist - x0, -propz * slope, 1e-4, what="centroid at the waist")


@pytest.mark.medium
def test_launch_plane_field_is_spatial_pulse_build():
    # With propz = 0, an ordinary-branch launch is SpatialPulse.build's launch-plane
    # field in a medium of the ordinary index, tilted and displaced alike: the
    # crystal's tilt uses the root's k_z(omega, 0), n_o omega / c to the eigen
    # solver's rounding, where the build uses n omega / c. Compared on the kept
    # samples up to one scale (the launch normalises to the equal-flux energy):
    # the phase differs by at most dk x sin(tilt), gamma(64) k W sin(tilt) = 1e-14
    # rad, under one FFT round trip's bound of the peak (measured 2.8e-16).
    x0, tilt = 30e-6, (0.003, 0.0)
    beam = SpatialPulse(
        _pulse(ENERGY["line"]), WAIST, tilt=tilt, displacement=(x0, 0.0)
    )
    state = _realised(CrystalLaunch.ordinary(beam), LINE).state[:, 0]
    built = beam.build(GRID, LINE, medium=SpatialMedium(material=1.66 + 0j))[:, 0]
    keep = state != 0.0
    scale = np.vdot(built[keep], state[keep]) / np.vdot(built[keep], built[keep])
    assert_within(
        state[keep],
        scale * built[keep],
        fft_bound(LINE.n_columns * GRID.n_omega),
        scale=float(np.max(np.abs(state))),
        what="launch-plane field",
    )


@pytest.mark.parametrize("space", [PlaneWaveGrid(), LINE], ids=["plane_wave", "line"])
def test_launch_sum_normalises_each_member(space):
    # Each member is normalised alone: two members on different branches at
    # different carriers each carry their own request on their branch.
    kind = "plane_wave" if isinstance(space, PlaneWaveGrid) else "line"
    first, second = _pulse(1.0), _pulse(0.25, wavelength=800e-9)
    if kind == "line":
        first, second = SpatialPulse(first, WAIST), SpatialPulse(second, WAIST)
    launch = CrystalLaunch.slow(first) + CrystalLaunch.extraordinary(second)
    state = _realised(launch, space).state
    weights = np.asarray(space.spectral_weights)
    n_samples = space.n_columns * GRID.n_omega
    for branch, request in ((0, _pulse(1.0)), (1, _pulse(0.25, wavelength=800e-9))):
        one = np.zeros_like(state)
        one[:, branch] = state[:, branch]
        energy = _equal_flux_energy(one, weights, _weights())
        assert_within(
            energy, _requested(request), gamma(n_samples), what=f"branch {branch}"
        )


def test_launch_fields_member_round_trips_on_the_plane_wave():
    # A temporal pulse with jones=(0.6, 0.8j) (optics convention) as laboratory
    # fields on the plane wave: F_xy a equals E_xy = conj(jones) times the pulse's
    # stored spectrum, the kernel convention conjugating the optics one. The
    # imaginary component makes a missing conjugation visible.
    pulse = _pulse(ENERGY["plane_wave"])
    jones = (0.6, 0.8j)
    realised = _realised(CrystalLaunch.fields(pulse, jones=jones), PlaneWaveGrid())
    tables = _tables(PlaneWaveGrid())
    built = np.conj(np.asarray(jones))[None, :, None] * pulse.build(GRID)[0, 0]
    residual, scale = _round_trip_residual(
        realised.state, tables, built, tables.admitted
    )
    assert_within(
        residual,
        0.0,
        2 * gamma(16) * realised.condition,
        what="round trip",
        scale=scale,
    )


@pytest.mark.medium
def test_launch_realisation_refusals():
    # Each refusal of the realisation names what it refuses.
    pulse = _pulse(1.0)
    with pytest.raises(TranslationError, match="SpatialPulse, which the plane wave"):
        _realised(CrystalLaunch.ordinary(SpatialPulse(pulse, WAIST)), PlaneWaveGrid())
    with pytest.raises(TranslationError, match="temporal _InBand"):
        _realised(CrystalLaunch.ordinary(pulse), LINE)
    envelope = EnvelopeGrid.from_limits(1e-4, WAVELENGTH, (5e-7, 2e-6), 1e-13)
    with pytest.raises(TranslationError, match="field grid, got a EnvelopeGrid"):
        crystal_launch_state(
            CrystalLaunch.ordinary(pulse),
            envelope,
            PlaneWaveGrid(),
            MEDIUM,
            ORIENTATION,
            frame=FRAME,
            thresholds=TEST_THRESHOLDS,
            launch_budget=0.0,
        )
    # SpatialPulse's own refusals of an aligned beam, at the largest principal
    # index's wavenumber (the largest of any branch).
    steep = SpatialPulse(pulse, WAIST, tilt=(0.5, 0.0))
    with pytest.raises(PulseError, match=r"tilt of 0\.5 rad in x reaches"):
        _realised(CrystalLaunch.ordinary(steep), LINE)
    sideways = SpatialPulse(pulse, WAIST, tilt=(0.0, 0.01))
    with pytest.raises(PulseError, match="uniform in y"):
        _realised(CrystalLaunch.ordinary(sideways), LINE)
    with pytest.raises(PulseError, match="uniform in y"):
        _realised(
            CrystalLaunch.ordinary(SpatialPulse(pulse, WAIST, displacement=(0, 1e-5))),
            LINE,
        )
    # The pulse-front delay across a beam tilted by theta, as SpatialPulse
    # estimates it: its width to the 1e-6 fluence edge, 5.26 w for a Gaussian of
    # 1/e^2 radius w, times sin(theta) n_hi omega_hi / (c omega_max), omega_hi the
    # active band's top and omega_max the grid's: 38 fs at w = 150 um and 0.012
    # rad, against half a 53 fs window. The 4.7 um spacing keeps the tilt inside
    # the product box and the beam inside the window.
    fine = LineGrid(600e-6, 256)
    short = FieldGrid.from_limits(1e-4, WAVELENGTH, (5e-7, 2e-6), 4e-14)
    # Band-limited: the bare 10 fs pulse puts 6.9e-11 outside this band.
    tilted = SpatialPulse(
        _InBand(GaussianPulse(wavelength=WAVELENGTH, fwhm=10e-15, energy=1e-3)),
        150e-6,
        tilt=(0.012, 0.0),
    )
    with pytest.raises(PulseError, match="delays the pulse front"):
        crystal_launch_state(
            CrystalLaunch.ordinary(tilted),
            short,
            fine,
            MEDIUM,
            ORIENTATION,
            frame=FRAME,
            thresholds=TEST_THRESHOLDS,
            launch_budget=0.0,
        )
    # An aligned beam whose launch-plane fluence reaches the window's edge: 250 um
    # from the centre of a 300 um half-window puts exp(-2 (50 / 60)^2) = 0.25 of
    # the peak there.
    edge = SpatialPulse(pulse, WAIST, displacement=(250e-6, 0.0))
    with pytest.raises(TranslationError, match="edge at the launch plane"):
        _realised(CrystalLaunch.ordinary(edge), LINE)
    # A sample outside the active band is off M (SEP 8 section 4.5): a pulse whose
    # whole spectrum lies one bin below the band puts all of its norm off M,
    # refused at any budget below 1; one with no spectrum at all puts no light
    # on M. The library's pulses always leave rounding in the band (a
    # transform's) or refuse such a band (DataPulse): pulses of the protocol's
    # own make the cases.
    with pytest.raises(TranslationError, match=r"puts 1\.000e\+00 of its field norm"):
        _realised(CrystalLaunch.ordinary(_BelowTheBand()), PlaneWaveGrid())
    with pytest.raises(TranslationError, match="puts no light on the sample mask"):
        _realised(CrystalLaunch.ordinary(_BelowTheBand(dark=True)), PlaneWaveGrid())


class _BelowTheBand:
    """A temporal pulse whose stored spectrum is one bin below the active band.

    ``dark``: no spectrum at all.
    """

    def __init__(self, *, dark: bool = False) -> None:
        self.dark = dark

    def build(self, grid):
        spectrum = np.zeros((1, 1, grid.n_omega), complex)
        spectrum[0, 0, 1] = 0.0 if self.dark else 1.0
        assert not grid.active_mask[1]
        return spectrum


def test_launch_state_survives_pickling():
    # A launch is sent to scan workers by pickle: the unpickled launch realises to
    # the same state, bit for bit.
    launch = CrystalLaunch.slow(_pulse(1.0)) + CrystalLaunch.fields(
        _pulse(0.5, wavelength=800e-9), jones=(0.6, 0.8j)
    )
    copy = pickle.loads(pickle.dumps(launch))
    assert np.array_equal(
        _realised(copy, PlaneWaveGrid()).state, _realised(launch, PlaneWaveGrid()).state
    )


def test_cutoff_fraction_for_angle_sets_the_cone():
    # Once the grid reaches evanescence at the band's lowest frequency (a 0.5 um
    # line: q_max c / (n_lo omega_lo) > 1, the grid term pi / 2), the mask term
    # arccos(f_c / n_hi) binds, so the fraction for an angle a gives back a: one
    # cosine and one arccosine, to a few roundings amplified by arccos's
    # conditioning (5.6e-15 relative at 0.1 rad when written).
    fine = LineGrid(16e-6, 64)
    omega = GRID.omega[build_masks(GRID).active_mask]
    low, high = float(np.min(omega)), float(np.max(omega))
    for angle in (0.1, 0.3, 0.6):
        fraction = cutoff_fraction_for_angle(
            MEDIUM, GRID, angle, n_band_samples=TEST_THRESHOLDS.n_band_samples
        )
        thresholds = dataclasses.replace(TEST_THRESHOLDS, cutoff_fraction=fraction)
        cone = degeneracy_cone(
            MEDIUM,
            ORIENTATION,
            fine,
            omega_low=low,
            omega_high=high,
            thresholds=thresholds,
        )
        # arccos amplifies a rounding of its argument cos(a) by 1 / sin(a): a
        # relative error of cot(a) / a units of the product's rounding.
        bound = gamma(8) * (1.0 + 1.0 / (angle * math.tan(angle)))
        assert_within(cone, angle, bound, what=f"cone at {angle} rad")


@pytest.mark.parametrize(
    ("angle", "samples", "match"),
    [
        (0.0, 16, "max_angle must be a real number in"),
        (math.pi / 2, 16, "max_angle must be a real number in"),
        (math.nan, 16, "max_angle must be a real number in"),
        (True, 16, "max_angle must be a real number in"),
        ("0.3", 16, "max_angle must be a real number in"),
        (0.3, 1, "n_band_samples must be an integer"),
        (0.3, True, "n_band_samples must be an integer"),
    ],
)
def test_cutoff_fraction_for_angle_refusals(angle, samples, match):
    with pytest.raises(TranslationError, match=match):
        unchecked(cutoff_fraction_for_angle)(
            MEDIUM, GRID, angle, n_band_samples=samples
        )


def test_cutoff_fraction_for_angle_takes_any_real_angle():
    # A numpy float of another width is an angle like any other: the fraction is
    # n_hi cos of its value, the same arithmetic as for the Python float. Past the
    # session's annotation hook, as production calls it.
    angle = np.float32(0.3)
    fraction = unchecked(cutoff_fraction_for_angle)(
        MEDIUM, GRID, angle, n_band_samples=TEST_THRESHOLDS.n_band_samples
    )
    assert fraction == cutoff_fraction_for_angle(
        MEDIUM, GRID, float(angle), n_band_samples=TEST_THRESHOLDS.n_band_samples
    )


def _type_one_case():
    """Uniaxial 1.66 / 1.55 with its optic axis 29 deg from z, dispersionless."""
    medium = uniaxial_medium(1.66, 1.55)
    orientation = CrystalOrientation.from_wave_normal(math.radians(29.0), 0.0)
    grid = FieldGrid.from_limits(1e-3, 800e-9, (4e-7, 2e-6), 200e-15)
    return medium, orientation, grid


def test_cutoff_fraction_for_angle_refuses_a_fraction_above_a_branch():
    # At normal incidence the extraordinary index at 29 deg from the axis is
    # n_e(29) = 1 / sqrt(cos^2 / n_o^2 + sin^2 / n_e^2) = 1.632, below n_hi = n_o.
    # A small angle's fraction, n_o cos(a) = 1.658 at 0.05 rad, exceeds it: the mask
    # compares the smaller root, so no sample of the band would be admitted. Given
    # the orientation the fraction is refused naming both numbers; without it the
    # number is returned, as the docstring says.
    medium, orientation, grid = _type_one_case()
    theta = math.radians(29.0)
    least = 1.0 / math.sqrt(
        math.cos(theta) ** 2 / 1.66**2 + math.sin(theta) ** 2 / 1.55**2
    )
    fraction = 1.66 * math.cos(0.05)
    with pytest.raises(TranslationError) as refused:
        cutoff_fraction_for_angle(
            medium, grid, 0.05, n_band_samples=16, orientation=orientation
        )
    assert f"is {fraction:.6g}, at or above {least:.6g}" in str(refused.value)
    unchecked_value = cutoff_fraction_for_angle(medium, grid, 0.05, n_band_samples=16)
    assert unchecked_value == 1.66 * math.cos(0.05)


def test_cutoff_fraction_for_angle_admits_each_branch_to_its_own_angle():
    # At 0.3 rad the fraction f = n_o cos(0.3) = 1.586 lies below 1.632 and is
    # returned. The mask admits a sample while its smaller forward root (the
    # extraordinary, of index below n_o) exceeds f omega / c, so along +k_x the
    # admitted samples end where the extraordinary root reaches f: on its index
    # surface (k.a)^2 / n_o^2 + (|k|^2 - (k.a)^2) / n_e^2 = 1 (k in units of
    # omega / c, a the optic axis), at k_z = f, the root q_e of a quadratic. Its
    # wave normal, at arctan(q_e / f) = arccos(f / n_e(theta)), lies short of the
    # 0.3 rad the ordinary branch alone would reach (arccos(f / n_o)). The mask
    # built from the fraction on a k_x line of spacing dq ends between the
    # samples about q_e (the Ritz roots it compares differ from the eigenvalues
    # by rounding).
    medium, orientation, grid = _type_one_case()
    fraction = cutoff_fraction_for_angle(
        medium, grid, 0.3, n_band_samples=16, orientation=orientation
    )
    assert fraction == 1.66 * math.cos(0.3)
    omega = 2.0 * math.pi * C / 800e-9
    permittivity = medium.permittivity_lab(np.array([omega]), orientation)[0]
    values, vectors = np.linalg.eigh(permittivity)
    axis = vectors[:, int(np.argmin(values))]  # the extraordinary principal axis
    split = 1.0 / 1.66**2 - 1.0 / 1.55**2
    # (q a_x + f a_z)^2 split + (q^2 + f^2) / n_e^2 = 1, a quadratic in q.
    quadratic = [
        axis[0] ** 2 * split + 1.0 / 1.55**2,
        2.0 * axis[0] * axis[2] * fraction * split,
        (axis[2] * fraction) ** 2 * split + fraction**2 / 1.55**2 - 1.0,
    ]
    q_e = float(np.max(np.roots(quadratic).real))
    dq = 1e-4
    q = np.arange(0.0, 1.0, dq)
    masked = masked_branches(
        np.broadcast_to(permittivity, (q.size, 3, 3)),
        np.full(q.size, omega),
        q * omega / C,
        np.zeros(q.size),
        separation_margin=1e-6,
        cutoff_fraction=fraction,
    )
    last = float(q[np.flatnonzero(masked.admitted)[-1]])
    assert last <= q_e < last + dq
    reach = math.atan(q_e / fraction)
    n_e = math.hypot(q_e, fraction)
    assert math.isclose(reach, math.acos(fraction / n_e), rel_tol=1e-12)
    assert reach < 0.3 - 0.01  # short of max_angle by more than the sampling


@pytest.mark.parametrize(("jones", "branch"), [((0.0, 1.0), 0), ((1.0, 0.0), 1)])
def test_fields_launch_enters_at_its_displacement(jones, branch):
    # Laboratory fields carried by propz take the branches' own k_z, then are
    # recentred as a labelled beam is. On a line every wave normal lies in the xz
    # plane, which holds the optic axis (R[:, 2] = (-0.389, 0, 0.921)): y is the
    # ordinary polarisation, and x lies in the extraordinary one's plane, so each
    # Jones vector fills one branch alone (the other holds 6e-33 of its norm when
    # written: rounding), and that branch enters at the displacement to one FFT
    # round trip's bound of the half-window.
    medium = uniaxial_medium(1.66, 1.55)
    beam = SpatialPulse(
        _pulse(ENERGY["line"]), 25e-6, displacement=(20e-6, 0.0), propz=-5e-4
    )
    launch = CrystalLaunch.fields(dataclasses.replace(beam, jones=jones))
    frame = CrystalFrame.branch("ordinary", wavelength=WAVELENGTH)
    state = crystal_launch_state(
        launch,
        GRID,
        FOCUS_LINE,
        medium,
        ORIENTATION,
        frame=frame,
        thresholds=TEST_THRESHOLDS,
        launch_budget=0.0,
    ).state
    norms = [float(np.sum(np.abs(state[:, one]) ** 2)) for one in (0, 1)]
    rounding = fft_bound(FOCUS_LINE.n_columns * GRID.n_omega)
    assert norms[1 - branch] <= rounding**2 * norms[branch]
    case = crystal_case(
        FOCUS_LINE,
        medium,
        ORIENTATION,
        lambda *_: state,
        frame=frame,
        length=1e-3,
        steps=4,
        grid=GRID,
    )
    entry = centroid(state, case, branch=branch)[0]
    assert_within(entry, 20e-6, rounding, scale=FOCUS_LINE.radius_x, what="entry")


@pytest.mark.medium
def test_launch_refuses_a_beam_at_the_y_edge():
    # A Cartesian grid checks the y edge as well: 250 um up a 300 um half-window
    # puts exp(-2 (50 / 60)^2) = 0.25 of the peak fluence there.
    pulse = SpatialPulse(_pulse(ENERGY["cartesian"]), WAIST, displacement=(0.0, 250e-6))
    with pytest.raises(TranslationError, match="edge at the launch plane"):
        _realised(CrystalLaunch.ordinary(pulse), CARTESIAN)
