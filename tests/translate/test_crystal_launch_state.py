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
import re
import warnings
from dataclasses import dataclass
from fractions import Fraction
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
from builders import (
    TEST_INDEX_RANGE,
    biaxial_medium,
    scaled_berreman,
    uniaxial_medium,
)
from envelope_grids import active_bins, state_map, twin_envelope_grid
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
from solprop.crystal.face import Face
from solprop.crystal.launch import CrystalLaunch
from solprop.exceptions import PlaneNormalRequiredError, PulseError, TranslationError
from solprop.grid import EnvelopeGrid, FieldGrid, FreeGrid, LineGrid, PlaneWaveGrid
from solprop.physdata import SellmeierGlass
from solprop.pulses import GaussianPulse, PulseSum, SpatialPulse
from solprop.spatial import SpatialMedium
from solprop.translate import crystal_launch as crystal_launch_module
from solprop.translate.crystal import (
    BranchTables,
    branch_tiles,
    degeneracy_cone,
    product_box,
)
from solprop.translate.crystal_envelope import carrier_lattice, moved_grid
from solprop.translate.crystal_launch import (
    _energy_unit,  # pyright: ignore[reportPrivateUsage]
    _equal_flux_energy,  # pyright: ignore[reportPrivateUsage]
    _normal_wavenumber,  # pyright: ignore[reportPrivateUsage]
    _removed_share,  # pyright: ignore[reportPrivateUsage]
    crystal_launch_state,
    launch_budget_refusal,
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
    launch cuts that and rescales the rest to the request, as the free-space route
    does. The resolved cases launch the band's content alone, so that the field the
    tests rebuild from the pulse is the launched one; the cut is tested by itself.
    """

    pulse: GaussianPulse

    def build(self, grid):
        spectrum = self.pulse.build(grid)
        return np.where(np.asarray(grid.active_mask), spectrum, 0.0)


def _pulse(energy: float, *, wavelength: float = WAVELENGTH, t0: float = 0.0):
    return _InBand(
        GaussianPulse(wavelength=wavelength, fwhm=30e-15, energy=energy, t0=t0)
    )


def _realised(launch, space, *, medium=MEDIUM, launch_budget=None):
    # No budget stated: the default, which admits only the rounding the forming
    # transforms leave; the resolved-beam cases need no more.
    stated = {} if launch_budget is None else {"launch_budget": launch_budget}
    return crystal_launch_state(
        launch,
        GRID,
        space,
        medium,
        ORIENTATION,
        frame=FRAME,
        thresholds=TEST_THRESHOLDS,
        **stated,
    )[0]


def _clearance(space) -> float:
    """The optic axis's clearance: its 0.4 rad from z less the cone and the margin."""
    omega = GRID.omega[build_masks(GRID).active_mask]
    cone = degeneracy_cone(
        MEDIUM,
        ORIENTATION,
        space,
        omega_bins=omega,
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
        )[0].state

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
    # V-G4, second half (SEP 8 section 4.4): the launched energy, which is the
    # request (the temporal pulse's built energy, J/m^2, J/m or J) whatever share
    # the launch zeroed, against (eps0 c / 2) sum |a|^2 w_c w_b,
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
    # The launch zeroed a rounding-level share here (4.3e-11 on the Cartesian grid
    # when written, far above the sums' rounding) and rescaled to the request.
    requested = _requested(_pulse(ENERGY[kind]))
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
    """The share of the beam's energy-weighted squared norm in the band off `keep`.

    ``w_c w_b |E|^2`` over the active band's bins, by fsum: what lies outside the
    band is cut and not judged, as SpatialPulse.build judges its own columns.
    """
    built = beam.build(GRID, space, medium=SpatialMedium(material=1.66 + 0j))
    weight = np.asarray(space.spectral_weights)[:, None] * _weights()[None, :]
    band = np.broadcast_to(np.asarray(GRID.active_mask), keep.shape)
    norm = weight * np.sum(np.abs(built) ** 2, 1)
    return math.fsum(norm[~keep & band]) / math.fsum(norm[band])


@pytest.mark.medium
def test_launch_refuses_content_off_the_mask_or_box():
    # SEP 8 section 5.5: a launch with content off M or beyond the product margin is
    # refused. At the default budget, content within the rounding share
    # 8 n_columns n_omega eps (written out here, as SpatialPulse.build's) is still
    # zeroed and its share reported, never refused; above it the launch is refused,
    # naming the share.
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
def test_launch_budget_zeroes_a_stated_share_and_rescales_to_the_request():
    # SEP 8 section 5.5 refuses content off M or outside the box. A 120 um waist on
    # the 16-sample line puts 2.5e-7 of its norm outside the box (the continuum's
    # erfc(Q w / sqrt 2) is 5e-7; the sampled sum, at q spacing 1.05 / w, is
    # smaller): the default budget, the rounding share 8 n_columns n_omega eps
    # (1.4e-12 here), refuses it, and so does a stated 1e-9; a stated 1e-6 (a test
    # value) admits it. Then the share is zeroed and reported (the test's own sum of
    # w_c w_b |E|^2, in another order: gamma of the samples apart), and the member
    # is rescaled to its request, as SpatialPulse.build rescales after its mask: the
    # launched energy, by the test's own weights, is the request.
    assert _clearance(COARSE) > 0.0
    beam = SpatialPulse(_pulse(ENERGY["line"]), 120e-6)
    tables = _tables(COARSE)
    box = product_box(COARSE, TEST_THRESHOLDS.product_margin)
    keep = tables.admitted & box[:, None]
    share = _own_share(beam, COARSE, keep)
    assert 1e-9 < share < 1e-6
    samples = COARSE.n_columns * GRID.n_omega
    rounding = 8 * samples * EPS
    with pytest.raises(TranslationError, match=f"puts {share:.3e} of its") as refused:
        _realised(CrystalLaunch.ordinary(beam), COARSE)
    assert f"launch budget of {rounding:.3e}" in str(refused.value)
    assert "state a larger launch_budget" in str(refused.value)
    with pytest.raises(TranslationError, match=r"launch budget of 1\.000e-09"):
        _realised(CrystalLaunch.ordinary(beam), COARSE, launch_budget=1e-9)
    realised = _realised(CrystalLaunch.ordinary(beam), COARSE, launch_budget=1e-6)
    assert realised.budget == 1e-6
    assert_within(realised.removed_share, share, gamma(samples), what="share")
    state = realised.state
    # The budget is a share the member may reach: stated as exactly its share the
    # member launches, the same state; one ulp below the share it is refused.
    removed = realised.removed_share
    at = _realised(CrystalLaunch.ordinary(beam), COARSE, launch_budget=removed)
    assert at.budget == removed and np.array_equal(at.state, state)
    below = math.nextafter(removed, 0.0)
    with pytest.raises(TranslationError, match="above the launch budget"):
        _realised(CrystalLaunch.ordinary(beam), COARSE, launch_budget=below)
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
    assert_within(launched, _requested(beam.temporal), gamma(samples), what="energy")


def test_removed_share_is_of_the_in_band_norm():
    # The share judged is of the weighted squared norm in the band alone, as
    # SpatialPulse.build judges its columns: content outside the band is cut, not
    # counted in the numerator or the denominator. Two columns of weights 1 and 3,
    # every active bin filled: column 1 off `keep` in band, column 0 on it, and
    # a large amplitude outside the band in both. Written out: 3 / (1 + 3) of the
    # band's norm, whatever lies outside it.
    band = np.asarray(GRID.active_mask)
    field = np.zeros((2, 2, GRID.n_omega), complex)
    field[:, 0, band] = 1.0
    field[:, 1, ~band] = 1e3
    keep = np.zeros((2, GRID.n_omega), bool)
    keep[0] = True
    share = _removed_share(field, keep, band, GRID, np.array([1.0, 3.0]))
    assert_within(share, 0.75, gamma(GRID.n_omega), what="share")


def test_launch_default_budget_is_the_free_routes_rounding_share():
    # The default budget is the share SpatialPulse.build allows in its
    # nonpropagating columns, 8 n_columns n_omega eps, written out here; a stated
    # budget below it is raised to it, one above it is in force as stated.
    for space in (PlaneWaveGrid(), LINE):
        rounding = 8 * space.n_columns * GRID.n_omega * EPS
        launch = CrystalLaunch.ordinary(_beam(_kind(space), 1e-3))
        assert _realised(launch, space).budget == rounding
        assert _realised(launch, space, launch_budget=0.0).budget == rounding
        assert _realised(launch, space, launch_budget=1e-20).budget == rounding
        assert _realised(launch, space, launch_budget=1e-6).budget == 1e-6


def _kind(space) -> str:
    return "plane_wave" if isinstance(space, PlaneWaveGrid) else "line"


@pytest.mark.parametrize("kind", ["plane_wave", "line"])
def test_launch_cuts_a_spectrum_outside_the_band_and_launches_the_request(kind):
    # A sample outside the active band is off M (SEP 8 section 4.5), and the launch
    # cuts it there as SpatialPulse.build cuts its band on the free-space route:
    # not judged by the budget, and rescaled away. A 30 fs pulse centred on the
    # band's upper edge (459 nm) puts 0.28 of its spectrum outside the band (the
    # test's own sum of w_b |E|^2; the edge bin itself is inside); at the default
    # budget it launches, every sample above the
    # band zero, with its requested energy, the pulse's stated energy parameter:
    # against the test's own weighted sum (gamma of the samples) and against int S_z
    # of independently synthesised fields (the flux normalisation's rounding and
    # an FFT round trip, as the V-G4 energy test).
    space = _space(kind)
    edge = 2.0 * math.pi * C / float(np.max(GRID.omega[GRID.active_mask]))
    pulse = GaussianPulse(wavelength=edge, fwhm=30e-15, energy=ENERGY[kind])
    spectrum = np.abs(pulse.build(GRID)[0, 0]) ** 2 * _weights()
    outside = math.fsum(spectrum[~GRID.active_mask]) / math.fsum(spectrum)
    assert 0.2 < outside < 0.6
    beam = pulse if kind == "plane_wave" else SpatialPulse(pulse, WAIST)
    realised = _realised(CrystalLaunch.ordinary(beam), space)
    samples = space.n_columns * GRID.n_omega
    assert realised.removed_share <= 8 * samples * EPS
    state = realised.state
    assert np.all(state[..., ~np.asarray(GRID.active_mask)] == 0.0)
    weights = np.asarray(space.spectral_weights)[:, None, None] * _weights()
    launched = 0.5 * EPS0 * C * math.fsum((weights * np.abs(state) ** 2).ravel())
    assert_within(launched, ENERGY[kind], gamma(samples), what="energy")
    synthesised, flux_bound = _poynting_energy(state, space)
    bound = flux_bound + fft_bound(GRID.n_t * space.n_columns)
    assert_within(synthesised, ENERGY[kind], bound, what="int S_z")


@pytest.mark.medium
def test_launch_reports_the_largest_member_share_not_the_last():
    # The removed share is the largest of the members' (SEP 8 section 5.5): on the
    # 16-sample line a 100 um waist (9.7e-7 outside the box when written) ahead of
    # a 110 um one (1.3e-7), at a test budget of 1e-6, reports the first one's
    # share, each member's realised alone.
    wide = SpatialPulse(_pulse(ENERGY["line"]), 110e-6)
    narrow = SpatialPulse(_pulse(ENERGY["line"]), 100e-6)
    budget = 1e-6  # a test value
    alone = [
        _realised(CrystalLaunch.ordinary(one), COARSE, launch_budget=budget)
        for one in (narrow, wide)
    ]
    shares = [one.removed_share for one in alone]
    assert shares[0] > 5.0 * shares[1] > 0.0
    both = CrystalLaunch.ordinary(narrow) + CrystalLaunch.ordinary(wide)
    assert _realised(both, COARSE, launch_budget=budget).removed_share == shares[0]


@pytest.mark.parametrize("budget", [-1e-9, 1.0, math.nan, math.inf, True, "0"])
def test_launch_budget_is_validated(budget):
    # Past the test session's type hook, as production runs: the function's own
    # refusal of a budget outside [0, 1), not finite, a bool or not a number.
    with pytest.raises(
        TranslationError, match="launch_budget must be a finite real number"
    ):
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


@pytest.mark.parametrize(
    "budget", [0, np.int64(0), np.float32(1e-6), Fraction(1, 10**6), 0.5]
)
def test_launch_budget_takes_every_real_number(budget):
    # One rule for the driver and the realisation: a real number in [0, 1), bool
    # excluded, whatever its type; both refuse with this one message.
    assert launch_budget_refusal(budget) is None
    assert launch_budget_refusal(True) == (
        "launch_budget must be a finite real number in [0, 1), got True"
    )


def test_launch_refusal_names_the_box_or_the_mask():
    # The remedy follows the cause: content outside the product box wants finer
    # sampling, a wider waist or a larger product margin; content on samples inside
    # the box that the mask removes wants a lower cutoff fraction (or less tilt),
    # which finer sampling does not give. A cutoff fraction of 1.645, above the fast
    # branch's index at q = 0 (1.6416 at 0.4 rad from the 1.66 / 1.55 axes) and below
    # the largest principal index, empties every bin (test values).
    spacing = float(LINE.x[1] - LINE.x[0])
    narrow = SpatialPulse(_pulse(ENERGY["line"]), 2 * spacing)
    with pytest.raises(
        TranslationError, match="outside the product box: sample"
    ) as box:
        _realised(CrystalLaunch.ordinary(narrow), LINE)
    assert "the mask removes" not in str(box.value)
    emptied = dataclasses.replace(TEST_THRESHOLDS, cutoff_fraction=1.645)
    for space, beam in (
        (PlaneWaveGrid(), _beam("plane_wave", 1.0)),
        (LINE, _beam("line", ENERGY["line"])),
    ):
        with pytest.raises(TranslationError, match="the mask removes") as mask:
            crystal_launch_state(
                CrystalLaunch.ordinary(beam),
                GRID,
                space,
                MEDIUM,
                ORIENTATION,
                frame=FRAME,
                thresholds=emptied,
                launch_budget=1e-6,  # a test value
            )
        assert "Lower cutoff_fraction" in str(mask.value)
        assert "reduce the tilt" in str(mask.value)
        assert "state a larger launch_budget" in str(mask.value)
        assert "more finely" not in str(mask.value)


def test_launch_refuses_a_carrier_beyond_the_frequency_axis():
    # A carrier above the grid's highest frequency, sampled on the grid's times,
    # aliases to a lower frequency that can lie inside the active band and pass the
    # budget: refused by name, alone, in a pulse sum and in a spatial beam. The
    # carrier at three quarters of the axis's shortest wavelength lies beyond it.
    highest = float(np.max(GRID.omega))
    beyond = 0.75 * 2.0 * math.pi * C / highest
    far = GaussianPulse(wavelength=beyond, fwhm=30e-15, energy=1.0)
    near = GaussianPulse(wavelength=WAVELENGTH, fwhm=30e-15, energy=1.0)
    for space, beam in (
        (PlaneWaveGrid(), far),
        (PlaneWaveGrid(), PulseSum((near, far))),
        (LINE, SpatialPulse(far, WAIST)),
    ):
        with pytest.raises(
            TranslationError, match=rf"carrier at {beyond:.4g} m .*frequency axis"
        ):
            _realised(CrystalLaunch.ordinary(beam), space, launch_budget=1e-6)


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


_STEEP_THRESHOLDS = dataclasses.replace(
    TEST_THRESHOLDS, cutoff_fraction=1.35, product_margin=0.6
)
"""Thresholds that keep a 0.1 rad tilt of a 10 um waist on the mask and in the box."""


def _wave_normal(label, tilt, space, orientation):
    """The wave normal read back from a tilted launch, against the requested one.

    The launch's power-weighted mean physical transverse wavevector at the bin
    nearest the carrier, and the forward root of the labelled branch there from
    :func:`~solprop.crystal.forward_branches` (not from the launch's own screen):
    the wave normal is ``(q_x, q_y, k_z) / |.|``. Returns the angle between it and
    the requested ``(sin theta_x, sin theta_y, sqrt(1 - sin^2 - sin^2))``, rad,
    and the realised branch.
    """
    beam = SpatialPulse(
        GaussianPulse(wavelength=WAVELENGTH, fwhm=20e-15, energy=1e-3), 10e-6, tilt=tilt
    )
    launch = getattr(CrystalLaunch, label)(beam)
    state = crystal_launch_state(
        launch,
        GRID,
        space,
        MEDIUM,
        orientation,
        frame=FRAME,
        thresholds=_STEEP_THRESHOLDS,
    )[0].state
    branch = int(np.argmax(np.sum(np.abs(state) ** 2, axis=(0, 2))))
    assert not np.any(state[:, 1 - branch])
    bin_ = int(np.argmin(np.abs(np.asarray(GRID.omega) - 2 * math.pi * C / WAVELENGTH)))
    power = np.abs(state[:, branch, bin_]) ** 2
    k_x = np.tile(np.asarray(space.k_x), space.n_y)
    k_y = np.repeat(np.asarray(space.k_y), space.n_x)
    q = np.array([-np.sum(k_x * power), -np.sum(k_y * power)]) / np.sum(power)
    omega = np.asarray(GRID.omega)[bin_ : bin_ + 1]
    root = forward_branches(
        MEDIUM.permittivity_lab(omega, orientation),
        omega,
        q[:1],
        q[1:],
        separation_margin=TEST_THRESHOLDS.separation_margin,
    ).k_z[0, branch]
    measured = np.array([*q, root]) / math.hypot(*q, root)
    sines = np.sin(np.asarray(tilt))
    requested = np.array([*sines, math.sqrt(1.0 - float(np.sum(sines**2)))])
    cross = float(np.linalg.norm(np.cross(measured, requested)))
    return math.atan2(cross, float(measured @ requested)), branch


@pytest.mark.parametrize(("label", "branch"), [("ordinary", 0), ("extraordinary", 1)])
def test_launch_tilt_is_the_wave_normal_angle_in_the_principal_plane(label, branch):
    # A 0.1 rad tilt in x, in the principal plane (optic axis 0.8 rad from z, x in
    # their plane), on the test crystal (n_o 1.66, n_e 1.55: the ordinary wave slow).
    # The tilt is the internal wave-normal angle on the launched branch: the
    # transverse wavevector is (omega / c) n_j(s) sin(theta) with n_j(s) the branch's
    # phase index along the requested normal s, not along z. The extraordinary
    # index along z (0.8 rad from the axis) would turn the normal by 6.8e-4 rad more
    # here. The read-back takes the beam's mean q and the forward root there: the
    # sampled Gaussian's mean is its centre to exp(-2 pi^2 / (dk w)^2), nothing, so
    # what remains is rounding of the power sums (below 1e-16 rad in x and 2.4e-12
    # rad in y when written); 1e-9 rad bounds it, far below the 6.8e-4 to be caught.
    orientation = CrystalOrientation.from_wave_normal(0.8, 0.0)
    angle, realised = _wave_normal(label, (0.1, 0.0), LineGrid(45e-6, 96), orientation)
    assert realised == branch
    assert angle < 1e-9


@pytest.mark.medium
def test_launch_tilt_is_the_wave_normal_angle_out_of_the_principal_plane():
    # As the principal-plane case, the tilt in y, on the extraordinary branch alone
    # (the ordinary index is the same along every normal, which the principal-plane
    # control holds): the requested normal leaves the
    # plane of z and the optic axis, and its angle to the axis, arccos(cos 0.8
    # cos 0.1), differs from z's (the extraordinary index along z would turn the
    # normal by 3.3e-5 rad). A 48 x 80 grid holds the y tilt's reach at the
    # band's top inside the grid's band, and its q = 1e6 rad/m with the waist's
    # spread about it inside the box.
    orientation = CrystalOrientation.from_wave_normal(0.8, 0.0)
    angle, realised = _wave_normal(
        "extraordinary", (0.0, 0.1), FreeGrid(45e-6, 48, 45e-6, 80), orientation
    )
    assert realised == 1
    assert angle < 1e-9


def _dispersive(b: float, wavelength: float) -> SellmeierGlass:
    """A one-pole Sellmeier index: dispersive across the test grid's band."""
    return SellmeierGlass(
        name="dispersive",
        source=f"one pole {b} at {wavelength} um",
        wavelength_range=TEST_INDEX_RANGE,
        citation="a test index",
        poles=((b, wavelength),),
    )


_DISPERSIVE_BIAXIAL = biaxial_medium(
    _dispersive(1.25, 0.12), _dispersive(1.45, 0.15), _dispersive(1.75, 0.18)
)
"""A dispersive biaxial crystal, principal indices about 1.50, 1.58 and 1.69 at 1 um."""


@pytest.mark.parametrize("tilt", [(0.1, 0.0), (0.0, -0.12), (0.07, -0.05), (-0.3, 0.2)])
@pytest.mark.parametrize("wave_normal", [(0.8, 0.3), (0.4, 1.1), (1.2, -0.7)])
def test_normal_wavenumber_is_the_forward_root_along_the_normal(tilt, wave_normal):
    # The screen's wavenumber k_j(s) along the requested normal s, on each root and
    # at every active bin of a dispersive biaxial crystal, oblique to the principal
    # planes: at q = k_j(s) (sin theta_x, sin theta_y), the forward root of the same
    # branch (the Berreman solver, another algorithm) is k_j(s) s_z. Both are
    # eigenvalue problems of a 3 x 3 or 4 x 4 matrix of order-1 entries; 1e-14
    # relative is some 30 roundings (8.9e-16 measured when written).
    orientation = CrystalOrientation.from_wave_normal(*wave_normal)
    active = np.flatnonzero(build_masks(GRID).active_mask)
    omega = np.asarray(GRID.omega)[active]
    sines = np.sin(np.asarray(tilt))
    axial = math.sqrt(1.0 - float(np.sum(sines**2)))
    for root in (0, 1):
        wavenumber = _normal_wavenumber(
            tilt,
            np.full(GRID.n_omega, root),
            _DISPERSIVE_BIAXIAL,
            orientation,
            GRID,
        )
        assert not np.any(np.delete(wavenumber, active))
        k = wavenumber[active]
        forward = forward_branches(
            _DISPERSIVE_BIAXIAL.permittivity_lab(omega, orientation),
            omega,
            k * sines[0],
            k * sines[1],
            separation_margin=TEST_THRESHOLDS.separation_margin,
        )
        assert_within(forward.k_z[:, root], k * axial, 1e-14, what=f"root {root}")


def test_normal_wavenumber_refuses_a_tilt_with_no_wave_normal():
    # sin^2(theta_x) + sin^2(theta_y) >= 1: no unit normal has that transverse part.
    # SpatialPulse's band check usually refuses such a tilt first, so the
    # realisation's own refusal is called directly.
    with pytest.raises(TranslationError, match="no wave normal"):
        _normal_wavenumber(
            (1.2, 1.2), np.zeros(GRID.n_omega, dtype=np.intp), MEDIUM, ORIENTATION, GRID
        )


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
    )[0].state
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


@dataclass(frozen=True)
class _TwoPolarisations:
    """A pulse of the protocol whose spectrum holds two polarisation components.

    The scalar Gaussian ``x`` and ``10j x``: the second carries 100 times the
    first's energy, so that dropping it would change the launch's energy a hundredfold
    while its first component alone still matches the request.
    """

    pulse: GaussianPulse

    def build(self, grid):
        spectrum = self.pulse.build(grid)
        return np.concatenate((spectrum, 10j * spectrum), axis=1)


_TWO = _TwoPolarisations(GaussianPulse(wavelength=WAVELENGTH, fwhm=30e-15, energy=1.0))
"""A two-polarisation pulse of 1 J/m^2 in its first component."""


@pytest.mark.parametrize(
    "launch",
    [CrystalLaunch.ordinary(_TWO), CrystalLaunch.fields(_TWO, jones=(1.0, 0.0))],
    ids=["branch", "fields"],
)
def test_launch_refuses_a_temporal_pulse_of_several_components(launch):
    # On the plane wave a member's temporal pulse gives one scalar spectrum,
    # (1, 1, n_omega): its polarisation is the branch's or the member's jones. A
    # spectrum of more components is refused, naming its shape and the launch's way
    # to give polarisation, not launched from its first component alone.
    with pytest.raises(TranslationError, match=r"shape \(1, 2, 129\)") as refused:
        _realised(launch, PlaneWaveGrid())
    assert "jones=" in str(refused.value)
    assert "CrystalLaunch.branch" in str(refused.value)


@pytest.mark.parametrize(
    "launch",
    [
        CrystalLaunch.ordinary(SpatialPulse(_TWO, WAIST)),
        CrystalLaunch.fields(SpatialPulse(_TWO, WAIST, jones=(1.0, 0.0))),
    ],
    ids=["branch", "fields"],
)
def test_launch_refuses_a_beam_of_several_temporal_components(launch):
    # On a line the member's waist is SpatialPulse.build's, which takes a scalar
    # temporal pulse only and refuses another, by its own class and message: the
    # same refusal as the plane wave's, before any component is dropped.
    with pytest.raises(PulseError, match="scalar single-column temporal pulse"):
        _realised(launch, LINE)


@pytest.mark.medium
def test_launch_realisation_refusals():
    # Each refusal of the realisation names what it refuses.
    pulse = _pulse(1.0)
    with pytest.raises(TranslationError, match="SpatialPulse, which the plane wave"):
        _realised(CrystalLaunch.ordinary(SpatialPulse(pulse, WAIST)), PlaneWaveGrid())
    with pytest.raises(TranslationError, match="temporal _InBand"):
        _realised(CrystalLaunch.ordinary(pulse), LINE)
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
    # A sample outside the active band is off M (SEP 8 section 4.5) and cut: a
    # pulse whose whole spectrum lies one bin below the band leaves nothing on M,
    # refused as SpatialPulse.build refuses a beam with no flux at any budget; so is
    # one with no spectrum at all. The library's pulses always leave rounding in
    # the band (a transform's) or refuse such a band (DataPulse): pulses of the
    # protocol's own make the cases.
    with pytest.raises(TranslationError, match="puts no light on the sample mask"):
        _realised(
            CrystalLaunch.ordinary(_BelowTheBand()), PlaneWaveGrid(), launch_budget=0.5
        )
    with pytest.raises(TranslationError, match="puts no light on the sample mask"):
        _realised(CrystalLaunch.ordinary(_BelowTheBand(dark=True)), PlaneWaveGrid())
    # On a line or a Cartesian grid the member's waist is SpatialPulse.build's, which
    # refuses a beam with nothing in the band first, by its own class and message.
    for space in (LINE, CARTESIAN):
        with pytest.raises(PulseError, match="no positive forward flux"):
            _realised(
                CrystalLaunch.ordinary(SpatialPulse(_BelowTheBand(), WAIST)), space
            )


def test_launch_refuses_a_remnant_too_small_to_scale():
    # A pulse of 1e12 one bin below the band and 1.5e-151 in it: the in-band energy
    # is subnormal and the factor to the request overflows. Refused (SpatialPulse.
    # build's flux underflows to zero there), with no NaN, Inf or overflow warning on
    # the way, naming the in-band energy it has and the request in the plane wave's
    # unit, a fluence, not calling it no light; at 1e-140 in band the factor is
    # finite and the member launches.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(TranslationError) as refusal:
            _realised(
                CrystalLaunch.ordinary(_BelowTheBand(tail=1.5e-151)), PlaneWaveGrid()
            )
        text = " ".join(str(refusal.value).split())
        assert "no light" not in text
        assert "the factor overflows" in text
        found = re.search(
            r"in-band energy of (\S+) J/m\^2 on the sample mask in the product box, "
            r"too little to rescale to its requested energy of (\S+) J/m\^2: ",
            text,
        )
        assert found is not None, text
        measured, requested = float(found.group(1)), float(found.group(2))
        # The light is there (subnormal, not zero), and the ratio the factor's square
        # is formed from exceeds the largest double: the overflow the message names.
        assert 0.0 < measured < np.finfo(np.float64).tiny, text
        assert requested / np.finfo(np.float64).max > measured, text
        realised = _realised(
            CrystalLaunch.ordinary(_BelowTheBand(tail=1e-140)), PlaneWaveGrid()
        )
    assert np.all(np.isfinite(realised.state))


def test_the_launch_s_energy_unit_of_each_kind():
    # A crystal run's energies are fluences on the plane wave, energies per metre of
    # y on a line and energies on a Cartesian grid (SEP 8 section 6.5). The private
    # helper is read directly: the overflow refusal that prints it is reached on the
    # plane wave only (test_launch_refuses_a_remnant_too_small_to_scale, above), so
    # the line's and the Cartesian grid's refusal texts are not met by a test.
    assert _energy_unit(PlaneWaveGrid()) == "J/m^2"
    assert _energy_unit(LINE) == "J/m"
    assert _energy_unit(CARTESIAN) == "J"


class _BelowTheBand:
    """A temporal pulse whose stored spectrum is one bin below the active band.

    ``dark``: no spectrum at all. ``tail``: an amplitude besides it at the sixth
    active bin, against 1e12 below the band.
    """

    def __init__(self, *, dark: bool = False, tail: float = 0.0) -> None:
        self.dark = dark
        self.tail = tail

    def build(self, grid):
        spectrum = np.zeros((1, 1, grid.n_omega), complex)
        spectrum[0, 0, 1] = 0.0 if self.dark else (1e12 if self.tail else 1.0)
        spectrum[0, 0, np.flatnonzero(grid.active_mask)[5]] = self.tail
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


def _two_inside(kind: str) -> CrystalLaunch:
    """An ordinary beam and laboratory fields of a quarter of its energy."""
    energy = ENERGY[kind]
    if kind == "plane_wave":
        fields = CrystalLaunch.fields(_pulse(energy / 4), jones=(0.6, 0.8j))
    else:
        fields = CrystalLaunch.fields(_beam(kind, energy / 4, jones=(0.6, 0.8j)))
    return CrystalLaunch.ordinary(_beam(kind, energy)) + fields


@pytest.mark.parametrize("kind", ["plane_wave", "line"])
@pytest.mark.parametrize("model", ["reflectionless", "fresnel"])
def test_launch_state_without_an_entrance_is_unchanged(kind, model):
    # Inside members do not cross the face, whatever lies outside it: not even a
    # medium that a member from outside could not lie in is looked at.
    absorbing = SpatialMedium(material=1.5 + 0.1j)
    plain, faced = (
        crystal_launch_state(
            _two_inside(kind),
            GRID,
            _space(kind),
            MEDIUM,
            ORIENTATION,
            frame=FRAME,
            thresholds=TEST_THRESHOLDS,
            entrance=entrance,
        )[0]
        for entrance in (None, Face(absorbing, model))
    )
    assert faced.state.tobytes() == plain.state.tobytes()
    assert faced[1:4] == plain[1:4]
    for one, other in zip(plain.members, faced.members, strict=True):
        assert np.array_equal(one.launched, other.launched)
        assert one.given == other.given


@pytest.mark.parametrize("kind", ["plane_wave", "line"])
def test_every_inside_member_has_an_account(kind):
    # Its request, on the branches it was launched on, bin by bin: nothing reflected,
    # and none of what only a crossing has.
    realised = _realised(_two_inside(kind), _space(kind))
    alone = [
        _realised(CrystalLaunch((member,)), _space(kind)).state
        for member in _two_inside(kind).members
    ]
    column = np.asarray(_space(kind).spectral_weights)[:, None, None]
    energies = (_requested(_pulse(ENERGY[kind] / part)) for part in (1, 4))
    for account, state, energy in zip(realised.members, alone, energies, strict=True):
        assert_within(account.given, energy, gamma(4), what="request")
        expected = 0.5 * EPS0 * C * _weights() * np.sum(column * abs(state) ** 2, 0)
        np.testing.assert_allclose(
            account.launched, expected, rtol=gamma(state.shape[0] + 8), atol=0
        )
        assert_within(
            float(np.sum(account.launched)), energy, gamma(state.size), what="launched"
        )
        assert not account.crossed
        assert account.reflected == 0.0
        assert account.component_reading is None
        assert account.directions is None
    ordinary, fields = realised.members
    assert not np.any(ordinary.launched[1])  # the ordinary wave is the slow one here
    assert np.all(np.sum(fields.launched, axis=1) > 0)
    shares = [account.removed_share for account in realised.members]
    assert realised.removed_share == max(shares)
    # The members' order is the launch's, and changes no run-wide figure.
    first, second = _two_inside(kind).members
    swapped = _realised(CrystalLaunch((second, first)), _space(kind))
    assert swapped.members[0].given == fields.given
    assert swapped.condition == realised.condition > 1.0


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
    )[0].state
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


@pytest.mark.parametrize("kind", ["plane_wave", "line"])
def test_launch_returns_the_tables_it_built(kind, monkeypatch):
    # The launch builds the branch tables once and returns them beside its state, for
    # the run's assembly to use: they are the tables branch_tiles builds from the same
    # inputs, to the bit, and the state the run keeps holds none of them.
    space = _space(kind)
    built = []

    def counting(*arguments, **keywords):
        built.append(branch_tiles(*arguments, **keywords))
        return built[-1]

    monkeypatch.setattr(crystal_launch_module, "branch_tiles", counting)
    realised, tables = crystal_launch_state(
        CrystalLaunch.ordinary(_beam(kind, ENERGY[kind])),
        GRID,
        space,
        MEDIUM,
        ORIENTATION,
        frame=FRAME,
        thresholds=TEST_THRESHOLDS,
    )
    assert len(built) == 1
    assert tables is built[0]
    rebuilt = _tables(space)
    for name in ("field_map", "admitted", "k_z"):
        assert getattr(tables, name).tobytes() == getattr(rebuilt, name).tobytes()
    assert tables.anchor_bin == rebuilt.anchor_bin
    fields = ("state", "removed_share", "condition", "budget", "members")
    fields += ("handed_over", "origin", "axis", "axial_mismatch")
    assert realised._fields == fields
    assert not any(isinstance(value, BranchTables) for value in realised)


# --- Envelope grids: one complex envelope about one carrier on the lattice -----------


TWIN_FIELD = FieldGrid.from_limits(1e-4, 800e-9, (400e-9, 1000e-9), 1e-13, ffac=4.5)
"""The field grid of the twin cases: n_t 216, n_to 432, active bins 20 to 105, both
band edges off the lattice, so that its envelope twins share its active bins."""

TILT_LINE = LineGrid(1.5e-3, 256)
"""A 3 mm line of 256 samples (11.7 um spacing), which holds a 60 um waist tilted by
5 mrad, focused 0.1 mm into the crystal, inside its window."""

TWIN_FRAME = CrystalFrame.branch("ordinary", wavelength=800e-9)
"""The ordinary branch's group delay at the twin cases' 800 nm."""

ENVELOPE = EnvelopeGrid.from_limits(1e-4, WAVELENGTH, (5e-7, 2e-6), 1.2e-13)
"""An envelope grid of GRID's band, reference 1030 nm, 128 samples over 174 fs: its
carrier lies off the lattice, at bin 50.553, 0.447 of a bin below the nearest."""


def _twin_pulse(energy: float) -> GaussianPulse:
    # A delay, a constant phase and a chirp: a conjugated or sign-dropped map or carrier
    # cannot hide behind a real, symmetric spectrum.
    return GaussianPulse(
        wavelength=800e-9, fwhm=10e-15, energy=energy, t0=3e-15, phases=(0.7, 0, 2e-29)
    )


def _gaussian(energy: float, fwhm: float = 30e-15) -> GaussianPulse:
    # Not cut to the band: the launch cuts it and rescales to the whole request.
    return GaussianPulse(wavelength=WAVELENGTH, fwhm=fwhm, energy=energy)


def _launched(launch, grid, space, *, frame=FRAME, launch_budget=0.0):
    return crystal_launch_state(
        launch,
        grid,
        space,
        MEDIUM,
        ORIENTATION,
        frame=frame,
        thresholds=TEST_THRESHOLDS,
        launch_budget=launch_budget,
    )[0]


def _envelope_weights(grid) -> np.ndarray:
    # The envelope grid's Parseval weights, written out: a raw forward DFT of n_t
    # complex samples, every bin dt / n_t (fourier.energy_weights, kind="envelope").
    return np.full(grid.n_omega, grid.dt / grid.n_t)


def _envelope_cases():
    moved = moved_grid(ENVELOPE)
    return {
        "twin_49_plane_wave": (
            twin_envelope_grid(TWIN_FIELD, m=49),
            PlaneWaveGrid(),
            _twin_pulse(1.0),
            TWIN_FRAME,
        ),
        # 10 fs: a 30 fs pulse puts 0.66 of its norm in the carrier bin, where the
        # field grid's weights are nearly right (a factor 0.983).
        "1030_plane_wave": (moved, PlaneWaveGrid(), _gaussian(1.0, 10e-15), FRAME),
        "1030_line": (
            moved,
            LINE,
            SpatialPulse(_gaussian(ENERGY["line"], 10e-15), WAIST),
            FRAME,
        ),
    }


@pytest.mark.parametrize("case", ["twin_49_plane_wave", "1030_plane_wave", "1030_line"])
def test_launch_energy_on_an_envelope_grid(case):
    # The launched energy on an envelope grid, (eps0 c / 2) sum w_c w_b |a|^2 with
    # the envelope's weights (the sum crystal_energy forms), is the request. The
    # field grid's weights applied to an envelope axis of n_t bins are
    # 2 n_t / (n_t - 1) times the envelope's in the interior and a quarter of that at
    # storage bins 0 and n_t - 1 (the carrier bin and the top bin), so scaling with
    # them would launch 2 (n_t - 1) / (n_t (4 - 3 s)) of the request, s the share of
    # sum |a|^2 in those two bins: the premise asserts that this is at least 1 % away
    # from 1, so that the test sees it (0.61 to 0.65 here). The bound, 8 fft_bound(n_t),
    # is about 1e4 times the measured departure (2e-16 to 4e-16): it is slack for the
    # pulse's own build and scaling, which it does not count, and costs nothing
    # against errors of this size.
    grid, space, beam, frame = _envelope_cases()[case]
    requested = 1.0 if isinstance(space, PlaneWaveGrid) else ENERGY["line"]
    state = _launched(CrystalLaunch.ordinary(beam), grid, space, frame=frame).state
    assert np.any(state != 0.0)
    weights = _envelope_weights(grid)
    assert np.array_equal(
        weights, fourier.energy_weights(grid.n_omega, grid.dt, kind="envelope")
    )
    column = np.asarray(space.spectral_weights)[:, None, None]
    launched = 0.5 * EPS0 * C * float(np.sum(column * weights * np.abs(state) ** 2))
    squared = column * np.abs(state) ** 2
    ends = float(np.sum(squared[..., [0, grid.n_t - 1]])) / float(np.sum(squared))
    n_t = grid.n_t
    wrong = 2.0 * (n_t - 1) / (n_t * (4.0 - 3.0 * ends))
    assert abs(wrong - 1.0) > 0.01, f"field weights would launch {wrong} of it"
    assert_within(launched, requested, 8 * fft_bound(n_t), what=f"{case} energy")


@pytest.mark.parametrize("m", [48, 49])
@pytest.mark.parametrize("member", ["ordinary", "fields", "line", "tilted line"])
def test_launch_states_obey_the_twin_map(m, member):
    # One launch realised on the field grid and on its envelope twin of carrier bin m
    # (one window, one lattice, equal active bins): the envelope state is the field
    # state carried by S_e[j] = 2 (n_te / n_tf) (-1)^m S_f[m + j] (kernel convention),
    # an independent construction of the map, and the removed shares are equal. The
    # sign (-1)^m is seen at odd m only; m = 48 checks the rest. The line's narrow
    # waist puts part of its norm outside the product box, so that the removed share
    # compared is not zero. Its focus lies 0.1 mm into the crystal (propz), so the
    # launch carries it by exp(-i (k_z - beta1 omega) propz) with the absolute
    # frequency on both grids; a carry with the offset omega - omega0 on the envelope
    # grid would add the phase beta1 omega0 propz, about 1.3e3 rad, and fail the map.
    # A tilt is refused on that line (its launch-plane fluence reaches the window's
    # edge), so the tilted member is on a wider line, TILT_LINE, where the tilt's
    # transverse wavenumber k sin(tilt) is read from the roots at the absolute
    # frequency; its removed share is 1.9e-5. The bound, 64 fft_bound(n_t,f), is 4e4
    # times the measured departure without propz (1.6e-15) and 310 to 350 times it
    # with propz (1.7e-13 to 1.9e-13, tilted or not: the rounding of a phase k_z propz
    # of about 1.3e3 rad): slack for the two pulse builds, which it does not count,
    # against map errors of order one.
    twin = twin_envelope_grid(TWIN_FIELD, m=m)
    assert carrier_lattice(twin).bin == m
    assert np.array_equal(active_bins(twin), active_bins(TWIN_FIELD))
    budget = 0.0
    if member == "ordinary":
        space, launch = PlaneWaveGrid(), CrystalLaunch.ordinary(_twin_pulse(1.0))
    elif member == "fields":
        space = PlaneWaveGrid()
        launch = CrystalLaunch.fields(_twin_pulse(1.0), jones=(0.6, 0.8j))
    elif member == "line":
        space, budget = LINE, 2e-2
        beam = SpatialPulse(_twin_pulse(1e-3), 15e-6, propz=-1e-4)
        launch = CrystalLaunch.ordinary(beam)
    else:
        space, budget = TILT_LINE, 2e-2
        beam = SpatialPulse(_twin_pulse(1e-3), 60e-6, tilt=(0.005, 0.0), propz=-1e-4)
        launch = CrystalLaunch.ordinary(beam)
    field = _launched(launch, TWIN_FIELD, space, frame=TWIN_FRAME, launch_budget=budget)
    envelope = _launched(launch, twin, space, frame=TWIN_FRAME, launch_budget=budget)
    bound = 64 * fft_bound(TWIN_FIELD.n_t)
    mapped = state_map(field.state, TWIN_FIELD, twin)
    assert_within(envelope.state, mapped, bound, what=f"{member} state, m = {m}")
    if member in ("line", "tilted line"):
        assert field.removed_share > 100 * bound
    assert_within(
        envelope.removed_share,
        field.removed_share,
        bound,
        scale=1.0,
        what=f"{member} removed share, m = {m}",
    )


def _centroid(state, grid) -> float:
    """The launched spectrum's centroid, rad/s: sum omega |a|^2 / sum |a|^2."""
    power = np.sum(np.abs(state) ** 2, axis=(0, 1))
    return float(np.sum(np.asarray(grid.omega) * power) / np.sum(power))


def test_launch_centroid_is_the_pulse_carrier():
    # The launch builds each pulse at the carrier the user asked for, on whatever grid
    # it is given: on ENVELOPE (reference at the pulse's 1030 nm) and on the grid
    # moved onto the lattice, whose reference lies a stated part of a bin away, the
    # launched spectrum's centroid is the pulse's carrier to a tenth of a bin. A launch
    # that built the pulse about the grid's reference would miss it on the moved grid
    # by the move, asserted to be at least twice the tolerance. The tenth of a bin is
    # set against that error, not derived from rounding: the measured departures are
    # 1.5e-11 and 7e-10 of it.
    moved = moved_grid(ENVELOPE)
    shift = moved.omega0 - ENVELOPE.omega0
    tolerance = 0.1 * ENVELOPE.d_omega
    assert moved.d_omega == ENVELOPE.d_omega
    assert abs(shift) >= 2.0 * tolerance, f"a move of {shift / moved.d_omega} bin"
    carrier = 2.0 * math.pi * C / WAVELENGTH
    launch = CrystalLaunch.ordinary(_gaussian(1.0))
    for grid in (ENVELOPE, moved):
        state = _launched(launch, grid, PlaneWaveGrid()).state
        assert_within(
            _centroid(state, grid),
            carrier,
            tolerance,
            scale=1.0,
            what=f"centroid on the grid at {grid.reference_wavelength:.6g} m",
        )


def test_launch_on_a_field_grid_unchanged():
    # On a field grid the launch is scaled with the field grid's weights, written out
    # here: [1, 4, ..., 4, 1] dt / n_t, n_t = 2 (n_omega - 1), the raw-DFT Parseval
    # weights of a real signal's one-sided spectrum. The envelope's weights on this
    # axis would launch about half the request.
    state = _realised(CrystalLaunch.ordinary(_pulse(1.0)), PlaneWaveGrid()).state
    n_t = 2 * (GRID.n_omega - 1)
    assert n_t == GRID.n_t
    weights = np.full(GRID.n_omega, 4.0 * GRID.dt / n_t)
    weights[[0, -1]] = GRID.dt / n_t
    launched = 0.5 * EPS0 * C * float(np.sum(weights * np.abs(state) ** 2))
    assert_within(launched, _requested(_pulse(1.0)), gamma(GRID.n_omega), what="energy")


@pytest.mark.parametrize("kind", ["field", "envelope"])
def test_removed_share_weighs_by_the_grid_kind(kind):
    # Equal amplitudes at storage bins 0 and 1, the band all bins, bin 1 kept: the
    # share removed is w_0 / (w_0 + w_1), written out: 1 / (1 + 4) on a field grid
    # (bin 0 the zero frequency, a quarter of the interior weight) and 1 / 2 on an
    # envelope grid (bin 0 the carrier, weighed as every bin).
    grid = GRID if kind == "field" else ENVELOPE
    field = np.zeros((1, 1, grid.n_omega), complex)
    field[0, 0, :2] = 1.0
    keep = np.zeros((1, grid.n_omega), bool)
    keep[0, 1] = True
    band = np.ones(grid.n_omega, bool)
    share = _removed_share(field, keep, band, grid, np.ones(1))
    expected = 0.2 if kind == "field" else 0.5
    assert_within(share, expected, gamma(4), what=f"{kind} share")
