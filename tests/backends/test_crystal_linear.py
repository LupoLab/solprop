# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Linear propagation in a crystal: walk-off, delay, frame, geometry (SEP 8 section 7).

The rows V-L1 (walk-off and its width), V-L2 (group delay), V-L3 (the frame) and V-L4
(line against Cartesian, and the parity of the transverse axes) on the reference
backend. The transport they test is that of SEP 8 section 4.7: a branch's
``k_z(omega, q)`` moves a beam by ``-grad_q k_z`` per length and delays a pulse by
``d k_z / d omega``; section 6.4 puts it in the kernel's convention, where a stored
column ``k^(s)`` holds ``q = -k^(s)`` and ``D = -i (k_z - beta1 omega)``.

The crystal is uniaxial with constant indices, ``n_o = 1.66`` and ``n_e = 1.55``, its
optic axis 0.4 rad from the laboratory ``z`` in the ``xz`` plane, and no ``d`` except
in the line-against-Cartesian test. At ``q = 0`` the extraordinary index is
``n(theta) = 1.641805``, below ``n_o``, so the extraordinary branch is the fast one
(branch 1) and walks off towards +x, away from the optic axis, by the angle
``rho = 0.0515 rad`` (``tan rho = 0.0516``).

Every reference comes from the medium's own numbers: closed forms in the indices, or
``k_z`` and the branch fields of ``solprop.crystal.masked_branches``, which has its own
tests, evaluated at the samples a test names. None is read from the problem's tables.
"""

import dataclasses
import math

import numpy as np
import pytest

from backends.crystal_cases import TEST_THRESHOLDS
from backends.crystal_runs import (
    CrystalCase,
    LaunchSpec,
    band,
    branch_signal,
    centroid,
    crystal_case,
    extraordinary_index,
    quasi_cw_launch,
    run_final,
    second_moment,
    sum_launches,
)
from bounds import EPS, assert_within, fft_bound
from builders import one_pole_index, uniaxial_medium
from solprop.backends.numpy_ref.crystal_pass import crystal_energy
from solprop.constants import C
from solprop.crystal import (
    CrystalFrame,
    CrystalMedium,
    CrystalOrientation,
    masked_branches,
)

# Private, imported deliberately: FRAME_STEP's copy is tested against it, so that a
# change to the frame's step cannot leave the tolerances it sets stale unnoticed.
from solprop.crystal.frame import _OMEGA_STEP  # pyright: ignore[reportPrivateUsage]
from solprop.fourier import energy_weights
from solprop.grid import FieldGrid, FreeGrid, LineGrid, PlaneWaveGrid
from solprop.physdata.glasses import GlassIndex
from solprop.translate.problem import Initial, Translation, validate_run

WAVELENGTH = 1030e-9
"""The pulses' and the frame's wavelength, m."""

OMEGA_0 = 2.0 * math.pi * C / WAVELENGTH
"""The pulses' angular frequency, rad/s."""

FWHM = 150e-15
"""The pulses' intensity FWHM, s."""

N_O, N_E, THETA = 1.66, 1.55, 0.4
"""The ordinary and extraordinary indices, and the optic axis's angle from z, rad."""

ORDINARY, EXTRAORDINARY = 0, 1
"""The branches at ``q = 0``: slow first, and ``n(theta) < n_o``."""

N_THETA = extraordinary_index(N_O, N_E, THETA)
"""The extraordinary index at ``q = 0``: 1.641805."""

ORIENTATION = CrystalOrientation.from_wave_normal(THETA, 0.0)
"""The optic axis 0.4 rad from laboratory z, in the xz plane."""

ORDINARY_FRAME = CrystalFrame.branch("ordinary", wavelength=WAVELENGTH)
"""The ordinary branch's group delay at 1030 nm."""

FRAME_STEP = 1e-5
"""The relative frequency step of a branch frame's centred difference.

Stated in SEP 8's Phase 1 report (The seam, choices where Part I is silent, item 3,
the frame); it copies the private step of ``solprop/crystal/frame.py``, and
``test_frame_step_is_the_frames_own`` holds the copy to it.
"""

FRAME_ROUNDING = 4.0 * EPS / FRAME_STEP
"""The relative rounding of a branch frame's ``beta1``, 8.9e-11.

The frame's group delay is ``(k_z(omega_+) - k_z(omega_-)) / (2 h omega_f)``: each
root to about two ulps of ``k_z`` over a difference of ``2 h k_z``, ``h`` the
:data:`FRAME_STEP`. Measured: 2.1e-11 on the ordinary branch of the constant-index
crystal, 7.6e-12 on the one-pole one.
"""


def _medium(
    n_o: float | GlassIndex = N_O, d: np.ndarray | None = None
) -> CrystalMedium:
    return uniaxial_medium(n_o, N_E, d)


def _branches(
    medium: CrystalMedium,
    orientation: CrystalOrientation,
    omega: np.ndarray,
    q_x: np.ndarray,
    q_y: np.ndarray,
):
    """The forward branches at each sample, every one on the mask."""
    omega, q_x, q_y = np.broadcast_arrays(omega, q_x, q_y)
    masked = masked_branches(
        medium.permittivity_lab(omega.ravel(), orientation).reshape(*omega.shape, 3, 3),
        omega,
        q_x,
        q_y,
        separation_margin=TEST_THRESHOLDS.separation_margin,
        cutoff_fraction=TEST_THRESHOLDS.cutoff_fraction,
    )
    assert np.all(masked.admitted)
    return masked.branches


def _gradient(
    omega: np.ndarray, q_x: np.ndarray, q_y: np.ndarray, *, branch: int, step: float
) -> tuple[np.ndarray, np.ndarray]:
    """``grad_q k_z`` of a branch by centred differences of step ``step n omega / c``.

    For a uniaxial crystal of constant indices ``k_z`` is the root of a quadratic,
    ``k_z = alpha . q + s(q)`` with ``s`` even in ``q``, so the difference at ``q = 0``
    has no truncation error, only the rounding of two roots, ``eps k_z / h``.
    """
    medium = _medium()
    h = step * N_THETA * omega / C

    def k_z(d_x, d_y):
        return _branches(medium, ORIENTATION, omega, q_x + d_x, q_y + d_y).k_z[
            ..., branch
        ]

    zero = np.zeros_like(h)
    return (
        (k_z(h, zero) - k_z(-h, zero)) / (2.0 * h),
        (k_z(zero, h) - k_z(zero, -h)) / (2.0 * h),
    )


def _narrow_grid(length: float) -> FieldGrid:
    """A time grid for the linear runs: 1.37 ps, active band 800 to 1400 nm.

    A 150 fs pulse at 1030 nm is 4.8e14 rad/s, 26 of its spectral intensity FWHMs,
    from the band's nearer edge.
    """
    return FieldGrid.from_limits(length, WAVELENGTH, (800e-9, 1400e-9), 1e-12)


def _populated(state: np.ndarray, case: CrystalCase, *, branch: int):
    """The populated ``(q_x, q_y, omega)`` samples of a branch and their energies.

    A sample is populated if its energy is at least 1e-20 of the largest: those
    left out carry less than 1e-12 of the energy (asserted; below rounding here).
    """
    grid = case.grid
    power = np.abs(state[:, branch, :]) ** 2 * energy_weights(
        grid.n_omega, grid.dt, kind="field"
    )
    column, bin_ = np.nonzero(power >= 1e-20 * np.max(power))
    assert np.sum(power[column, bin_]) > (1.0 - 1e-12) * np.sum(power)
    q = np.asarray(case.tables.q)
    return q[column, 0], q[column, 1], np.asarray(grid.omega)[bin_], power[column, bin_]


def _launch(case: CrystalCase) -> np.ndarray:
    return case.translation.problem.initial.field0


def test_frame_step_is_the_frames_own():
    # FRAME_ROUNDING, and through it the V-L2 and V-L3 tolerances, are set by the
    # branch frame's step, which the library keeps private: the copy must follow it.
    # (The private name is imported for this test alone.)
    assert FRAME_STEP == _OMEGA_STEP


def test_walk_off_follows_minus_grad_q_k_z():
    """V-L1: an extraordinary beam walks off by ``-grad_q k_z L``, along S_perp / S_z.

    The centroid is :func:`~backends.crystal_runs.centroid`'s circular mean, the
    phase of the density's first spatial harmonic ``K = 2 pi / W``. Per frequency
    that harmonic is ``sum_q conj(a(q)) a(q + K)`` up to a constant, and propagation
    multiplies each term by ``exp(-i (k_z(q + K) - k_z(q)) L)``. With ``k_z = alpha . q
    + s(q)``, ``s`` even (the uniaxial quadratic), and a launch ``a(q)`` real up to a
    linear phase and even in ``q``, on a support (mask and box) symmetric in ``q`` (a
    centred Gaussian at its waist), the terms at ``q`` and ``-q - K`` carry opposite
    phases of ``s`` with equal weights (an even phase of ``a``, a focus away from the
    launch plane, would break this pairing): the harmonic's phase
    turns by exactly ``-K alpha_x L``, and the centroid moves by exactly
    ``-alpha_x L = -d k_z / d q_x (0) L``, however the box truncates the beam. What is
    left is rounding: of the phase ``k_z L`` (about 1000 rad, so 1e-13 rad, 2e-12 of
    the shift) and of the reference's difference (``eps k_z / h``, 4e-12). Measured
    1.0e-12; tolerance 2e-11.
    """
    length = 100e-6
    space = FreeGrid(300e-6, 16, 300e-6, 8)
    case = crystal_case(
        space,
        _medium(),
        ORIENTATION,
        quasi_cw_launch(
            branch=EXTRAORDINARY,
            wavelength=WAVELENGTH,
            fwhm=FWHM,
            peak_field=1.0,
            waist=60e-6,
        ),
        frame=ORDINARY_FRAME,
        length=length,
        steps=1,
        grid=_narrow_grid(length),
    )
    launch = _launch(case)
    start = centroid(launch, case, branch=EXTRAORDINARY)
    end = centroid(run_final(case), case, branch=EXTRAORDINARY)
    shift = np.subtract(end, start)

    omega, zero = np.array(OMEGA_0), np.array(0.0)
    gradient = np.array(
        [
            float(component)
            for component in _gradient(
                omega, zero, zero, branch=EXTRAORDINARY, step=1e-3
            )
        ]
    )
    expected = -gradient * length
    tolerance = 2e-11
    assert_within(shift, expected, tolerance, what="walk-off centroid")
    # Not the mirror image: a table read at +k^(s) walks the beam the other way.
    assert np.linalg.norm(shift + expected) > 100 * tolerance * np.linalg.norm(expected)
    # Of order 5 um: the beam moves less than a tenth of the 600 um window.
    window = space.n_x * float(space.x[1] - space.x[0])
    assert 0.0 < float(np.linalg.norm(shift)) < 0.1 * window

    # The direction in the laboratory (SEP 8 section 4.7): S_perp / S_z of the
    # branch's E and H at q = 0, the physics identity behind the walk-off. The fields
    # are real (a transparent medium), so S = E x H / 2 with no conjugate.
    fields = _branches(_medium(), ORIENTATION, omega, zero, zero)
    poynting = np.cross(
        fields.electric[:, EXTRAORDINARY], fields.magnetic[:, EXTRAORDINARY]
    )
    direction = poynting[:2] / poynting[2]
    # Centred differences without truncation error, to eps k_z / h = 4e-12 relative.
    # Measured 1.0e-12.
    assert_within(direction, -gradient, 2e-11, what="S_perp / S_z")
    assert abs(float(direction[0])) > 0.05

    # A check of the orientation that shares nothing with the solver. In the plane of
    # the optic axis and the wave normal k (at theta from the axis), D is normal to
    # k: D = (cos theta, -sin theta) in (normal to the axis, along the axis), and
    # E = D / (eps0 n^2) per component, (cos theta / n_o^2, -sin theta / n_e^2). Then
    # E . k = sin theta cos theta (1/n_o^2 - 1/n_e^2) and E . D = 1 / n(theta)^2, so
    # E turns from D by rho, tan rho = (n(theta)^2 / 2)(1/n_e^2 - 1/n_o^2) sin 2 theta,
    # and S, normal to E in the same plane, turns from k by rho, to cos(theta + rho)
    # along the axis: for n_e < n_o, rho > 0 and the beam walks away from the axis.
    # The axis in the laboratory is R e_3 = (-sin theta, 0, cos theta), so
    # S_x / S_z = -sign(axis_x) tan rho = +0.0516. The closed form is exact for a
    # uniaxial crystal of constant indices with the wave normal along z (q = 0):
    # against S_perp / S_z what is left is the branch fields' rounding,
    # eps ||K|| / gap ~ 2e-14 (measured 1.3e-16, tolerance 1e-13); against the
    # run's shift, the phase rounding the centroid's tolerance already carries
    # (measured 3.1e-14).
    axis = ORIENTATION.rotation[:, 2]
    tan_rho = N_THETA**2 / 2.0 * (1.0 / N_E**2 - 1.0 / N_O**2) * math.sin(2.0 * THETA)
    walk = -math.copysign(tan_rho, float(axis[0]))
    assert_within(direction[0], walk, 1e-13, what="tan rho")
    assert_within(shift[0], walk * length, tolerance, what="walk-off against tan rho")
    assert walk > 0.0 and shift[0] > 0.0


def test_walk_off_width_follows_the_hessian():
    """V-L1 width: ``var_x(L) - var_x(0) = L^2 var(d k_z / d q_x)`` for a flat phase.

    The position operator moves as ``x(L) = x(0) - L d k_z / d q_x``; for a launch
    whose spectrum ``a(q, omega)`` has a phase linear in ``q`` (a centred beam), the
    cross term of ``x(0)`` with the velocity vanishes, and the variance grows by
    ``L^2`` times the energy-weighted variance of ``d k_z / d q_x`` over the populated
    samples: ``sum_s P_s (g_s - g_bar)^2 / sum_s P_s``, ``P_s = w_b |a(q, omega)|^2``,
    ``g_bar = sum_s P_s g_s / sum_s P_s``.

    The line is 64 samples at a half-width of 300 um (a 600 um window, 9.4 um apart),
    and the product box keeps ``|q| <= pi / (2 dx)``. A waist of 40 um meets the box's
    edge at 1.3e-5 of its peak amplitude; a 15 um waist meets it at 0.21. In the
    continuum the law holds for the cut launch too (``a`` real: the cross term
    vanishes, and the edge term cancels in the difference); on the periodic window the
    hard spectral edge makes the 15 um case miss by 7.2 %, a window artefact that
    falls as the window grows at fixed spacing (7.2, 3.7 and 1.9 % at 600, 1200 and
    2400 um). At 40 um it is below the remaining term, the centred difference's
    ``O(h^2)``: -1.1e-6, -1.0e-8 and +1.5e-9 at ``h = 1e-3, 1e-4, 1e-5`` times
    ``n omega / c``; ``1e-4`` is used. Measured 1.0e-8; tolerance 1e-7.
    """
    length = 1e-3
    space = LineGrid(300e-6, 64)
    case = crystal_case(
        space,
        _medium(),
        ORIENTATION,
        quasi_cw_launch(
            branch=EXTRAORDINARY,
            wavelength=WAVELENGTH,
            fwhm=FWHM,
            peak_field=1.0,
            waist=40e-6,
        ),
        frame=ORDINARY_FRAME,
        length=length,
        steps=1,
        grid=_narrow_grid(length),
    )
    launch = _launch(case)
    final = run_final(case)
    growth = second_moment(final, case, branch=EXTRAORDINARY) - second_moment(
        launch, case, branch=EXTRAORDINARY
    )

    q_x, q_y, omega, power = _populated(launch, case, branch=EXTRAORDINARY)
    slope, _ = _gradient(omega, q_x, q_y, branch=EXTRAORDINARY, step=1e-4)
    mean = np.sum(power * slope) / np.sum(power)
    expected = length**2 * float(np.sum(power * (slope - mean) ** 2) / np.sum(power))
    assert_within(growth, expected, 1e-7, what="variance growth")
    # The walk-off carries the beam 52 um, under a tenth of the 600 um window.
    window = space.n_x * float(space.x[1] - space.x[0])
    moved = centroid(final, case, branch=EXTRAORDINARY)[0]
    assert 0.0 < moved < 0.1 * window


def _time_centroid(
    state: np.ndarray, case: CrystalCase, *, branch: int, bins: np.ndarray
) -> float:
    """The centroid of ``|A(t)|^2`` of a plane wave's branch in a band, s.

    ``A`` the optics-convention analytic signal on the fine grid, whose times are
    centred on zero. Each pulse here is at least 29 of its spectral intensity FWHMs
    (1.85e13 rad/s) from the active band's edges, with no spectral absorber, and its
    intensity at the window's edge is below 1e-20 of its peak, so the plain first
    moment is the centroid.
    """
    signal = branch_signal(state, case, branch=branch, band=bins)[0]
    intensity = np.abs(signal) ** 2
    t = np.asarray(case.grid.t_fine)
    return float(np.sum(t * intensity) / np.sum(intensity))


def _plane_wave_case(
    medium: CrystalMedium, launch: LaunchSpec, frame: CrystalFrame, length: float
) -> CrystalCase:
    return crystal_case(
        PlaneWaveGrid(),
        medium,
        ORIENTATION,
        launch,
        frame=frame,
        length=length,
        steps=1,
    )


def _all_bins(grid: FieldGrid) -> np.ndarray:
    return np.ones(grid.n_omega, dtype=bool)


@pytest.mark.parametrize("frame", ["branch", "direct"])
def test_extraordinary_pulse_arrives_by_its_group_delay(frame):
    """V-L2: in the ordinary frame an extraordinary pulse arrives by its group delay.

    The delay is ``(n(theta) - n_o) L / c``. Dispersionless, ``k_z = n(theta) omega /
    c`` at ``q = 0``, so the pulse's phase ``-(k_z - beta1 omega) L`` is linear in
    ``omega``: a pure delay of a band-limited pulse, -18.2 fs, earlier. The pulse is
    1.2e15 rad/s (65 of its spectral FWHMs) from the active band's nearer edge and the
    spectral absorber is off; its intensity at the 1.28 ps window's edge is 2e-21 of
    its peak.

    Two frames carry two checks. ``"direct"``, ``beta1 = n_o / c`` given exactly,
    holds the delay as the row intends: what is left is the rounding of the roots'
    phase, a few ulps of ``k_z`` amplified by ``n_o / |n(theta) - n_o|`` = 91, about
    1e-13. Measured 3.6e-13; tolerance 1e-11, inside the row's 1e-9. ``"branch"``,
    the ordinary branch's frame at 1030 nm, is the frame-sign convention test with
    the route's own ``beta1``: its rounding, :data:`FRAME_ROUNDING`, amplified by the
    same 91. Measured 1.9e-9; tolerance 8.1e-9.

    A wrong sign of ``beta1 omega`` in ``D`` moves the pulse 3.3 ps later.
    """
    length = 300e-6
    case = _plane_wave_case(
        _medium(),
        quasi_cw_launch(
            branch=EXTRAORDINARY, wavelength=WAVELENGTH, fwhm=FWHM, peak_field=1.0
        ),
        ORDINARY_FRAME if frame == "branch" else CrystalFrame.direct(N_O / C),
        length,
    )
    bins = _all_bins(case.grid)
    shift = _time_centroid(
        run_final(case), case, branch=EXTRAORDINARY, bins=bins
    ) - _time_centroid(_launch(case), case, branch=EXTRAORDINARY, bins=bins)
    expected = (N_THETA - N_O) * length / C
    assert expected < 0.0  # earlier: the extraordinary branch is the fast one
    tolerance = (
        FRAME_ROUNDING * N_O / abs(N_THETA - N_O) if frame == "branch" else 1e-11
    )
    assert_within(shift, expected, tolerance, what=f"group delay, {frame} frame")


def _one_pole_group_delay(
    omega: np.ndarray, strength: float, pole: float
) -> np.ndarray:
    """``d k / d omega`` of the one-pole index, s/m.

    ``n^2 = 1 + B / (1 - lambda_0^2 u)``, ``u = 1 / lambda^2``, with ``lambda`` and
    ``lambda_0`` in microns. With ``du / d omega = 2 u / omega``,
    ``d n / d omega = B lambda_0^2 (2 u / omega) / (2 n (1 - lambda_0^2 u)^2)`` and
    ``d k / d omega = (n + omega d n / d omega) / c``.
    """
    u = (omega / (2.0 * math.pi * C / 1e-6)) ** 2
    n = np.sqrt(1.0 + strength / (1.0 - pole**2 * u))
    slope = (
        strength * pole**2 * (2.0 * u / omega) / (2.0 * n * (1.0 - pole**2 * u) ** 2)
    )
    return (n + omega * slope) / C


def test_reference_branch_pulse_stays_centred():
    """V-L3: a pulse on the frame's branch stays centred, to its third-order dispersion.

    The ordinary index has one pole, ``one_pole_index(1.7, 0.15)``, and the frame is
    that branch's at 1030 nm. A spectral phase ``-(k(omega) - beta1 omega) L`` moves
    the centroid of ``|A(t)|^2`` by exactly ``L (<k'> - beta1)``, ``<>`` the mean over
    the pulse's spectral energy: here ``beta3 L <dw^2> / 2`` = 0.72 as (``beta3`` =
    7.8e-41 s^3/m, ``<dw^2> = 2 ln2 / FWHM^2``), far inside a 2 fs bound. The
    reference is that mean, from the index's own derivative. The frame's centred
    difference carries ``h^2 beta3 omega^2 / 6`` = 4.4e-21 s/m of truncation,
    1.3e-24 s over the crystal, and its rounding, :data:`FRAME_ROUNDING` of
    ``beta1 L`` = 1.5e-22 s, which is the tolerance. Measured 1.3e-23 s.
    """
    length = 300e-6
    strength, pole = 1.7, 0.15
    case = _plane_wave_case(
        _medium(one_pole_index(strength, pole)),
        quasi_cw_launch(
            branch=ORDINARY, wavelength=WAVELENGTH, fwhm=FWHM, peak_field=1.0
        ),
        ORDINARY_FRAME,
        length,
    )
    launch = _launch(case)
    bins = _all_bins(case.grid)
    shift = _time_centroid(
        run_final(case), case, branch=ORDINARY, bins=bins
    ) - _time_centroid(launch, case, branch=ORDINARY, bins=bins)

    _, _, omega, power = _populated(launch, case, branch=ORDINARY)
    delay = _one_pole_group_delay(omega, strength, pole)
    beta1 = float(_one_pole_group_delay(np.array(OMEGA_0), strength, pole))
    expected = length * (float(np.sum(power * delay) / np.sum(power)) - beta1)
    assert 0.0 < expected < 1e-18
    tolerance = FRAME_ROUNDING * beta1 * length
    assert_within(shift, expected, tolerance, scale=1.0, what="centred pulse")
    assert abs(shift) < 2e-15


def test_transverse_moments_refuse_the_plane_wave():
    """The moments read nodes: the plane wave, which has none, is refused."""
    case = _plane_wave_case(
        _medium(),
        quasi_cw_launch(
            branch=ORDINARY, wavelength=WAVELENGTH, fwhm=FWHM, peak_field=1.0
        ),
        ORDINARY_FRAME,
        100e-6,
    )
    for moment in (centroid, second_moment):
        with pytest.raises(ValueError, match="PlaneWaveGrid"):
            moment(_launch(case), case, branch=ORDINARY)


def test_changing_the_reference_shifts_every_band_by_the_group_delay_difference():
    """V-L3: changing the frame's branch moves every band by ``(beta1_o - beta1_e) L``.

    Two pulses in one launch, 1030 nm ordinary and 515 nm extraordinary, run with the
    frame on the ordinary and on the extraordinary branch at 1030 nm. Between the two
    runs only ``beta1 omega`` in ``D`` changes, a phase linear in ``omega`` on every
    sample, so each pulse's centroid moves by ``(beta1_o - beta1_e) L = (n_o -
    n(theta)) L / c`` = +18.2 fs exactly (constant indices); the 515 nm pulse is
    5.3e14 rad/s inside the active band's top. What is left is both frames'
    rounding, :data:`FRAME_ROUNDING` each, over a difference 1/91 of either.
    Measured 3.9e-9 on both pulses; tolerance 1.6e-8.
    """
    length = 300e-6
    launch = sum_launches(
        quasi_cw_launch(
            branch=ORDINARY, wavelength=WAVELENGTH, fwhm=FWHM, peak_field=1.0
        ),
        quasi_cw_launch(
            branch=EXTRAORDINARY, wavelength=WAVELENGTH / 2, fwhm=FWHM, peak_field=1.0
        ),
    )
    pulses = ((ORDINARY, (0.75, 1.25)), (EXTRAORDINARY, (1.75, 2.25)))
    arrivals = {}
    for label in ("ordinary", "extraordinary"):
        case = _plane_wave_case(
            _medium(), launch, CrystalFrame.branch(label, wavelength=WAVELENGTH), length
        )
        final = run_final(case)
        arrivals[label] = [
            _time_centroid(
                final,
                case,
                branch=branch,
                bins=band(case.grid, low * OMEGA_0, high * OMEGA_0),
            )
            for branch, (low, high) in pulses
        ]
    expected = (N_O - N_THETA) * length / C
    tolerance = 2.0 * FRAME_ROUNDING * N_O / abs(N_O - N_THETA)
    for index, (branch, _) in enumerate(pulses):
        moved = arrivals["extraordinary"][index] - arrivals["ordinary"][index]
        assert_within(moved, expected, tolerance, what=f"branch {branch}")


D_ELEMENT = 2e-12
"""``d22``, m/V (a test value)."""


def _x_gaussian(*, peak_field: float, waist: float) -> LaunchSpec:
    """An ordinary Gaussian pulse in ``x``, uniform in ``y``: only the ``k_y = 0`` row.

    The row holds ``n_y`` times the line's transform of ``peak exp(-x^2 / waist^2)``,
    the transform of the same profile repeated over the ``n_y`` rows; on a line
    (``n_y = 1``) it is the line's launch.
    """
    pulse = quasi_cw_launch(
        branch=ORDINARY, wavelength=WAVELENGTH, fwhm=FWHM, peak_field=peak_field
    )

    def spec(admitted, box, grid, space):
        assert isinstance(space, FreeGrid)
        # The plane wave's spectrum, on the mask of the q = 0 column.
        spectral = pulse(admitted[:1], box[:1], grid, PlaneWaveGrid())[0, ORDINARY]
        x = np.asarray(space.x)
        transverse = np.zeros((space.n_y, space.n_x), dtype=complex)
        transverse[0] = space.n_y * np.fft.fft(np.exp(-(x**2) / waist**2))
        values = transverse.ravel()[:, None] * spectral[None, :]
        launch = np.zeros((values.shape[0], 2, values.shape[1]), dtype=complex)
        launch[:, ORDINARY] = np.where(admitted & box[:, None], values, 0.0)
        return launch

    return spec


@pytest.mark.medium
def test_line_equals_y_invariant_cartesian():
    """V-L4: a line is a y-invariant Cartesian problem per metre of y.

    The ``d22`` crystal (``o + o -> o``, phase-matched) at 1e8 V/m over 100 um in 8
    steps, so the quadratic pass runs. The same light on a 16-sample line and on a
    16 x 8 Cartesian grid whose launch has only the ``k_y = 0`` row, ``n_y`` times the
    line's: the Cartesian state keeps only that row, ``n_y`` times the line's state,
    and the energies (J against J/m) differ by the window's height, 600 um.

    The two runs may differ by rounding, in transform batch shapes and node chunks:
    four times one transverse round trip of 8 and one of 16 (``fft_bound``), 3.2e-12.
    The nonlinear step is weak (1.5e-3 of the energy converted), so it hardly
    amplifies them. Measured: the row and the line agree bitwise and the other rows
    are exactly zero (a y-constant node field transforms to exact zeros off
    ``k_y = 0``), the energies to 2.8e-16; the bound stays, as nothing guarantees
    bitwise agreement across batch shapes.
    """
    length, steps = 100e-6, 8
    d = np.zeros((3, 6))
    d[1, 1] = D_ELEMENT
    medium = _medium(d=d)
    launch = _x_gaussian(peak_field=1e8, waist=60e-6)
    line = crystal_case(
        LineGrid(300e-6, 16),
        medium,
        ORIENTATION,
        launch,
        frame=ORDINARY_FRAME,
        length=length,
        steps=steps,
    )
    plane = FreeGrid(300e-6, 16, 300e-6, 8)
    cartesian = crystal_case(
        plane,
        medium,
        ORIENTATION,
        launch,
        frame=ORDINARY_FRAME,
        length=length,
        steps=steps,
    )
    line_final, cartesian_final = run_final(line), run_final(cartesian)
    n_x, n_y = plane.n_x, plane.n_y
    bound = 4.0 * (fft_bound(n_y) + fft_bound(n_x))

    # The quadratic pass did something: the 515 nm band is populated.
    harmonic = band(line.grid, 1.75 * OMEGA_0, 2.25 * OMEGA_0)
    assert np.max(np.abs(line_final[:, :, harmonic])) > 1e-4 * np.max(
        np.abs(line_final)
    )
    rows = cartesian_final.reshape(n_y, n_x, 2, -1)
    assert_within(rows[0], n_y * line_final, bound, what="the k_y = 0 row")
    assert_within(
        rows[1:],
        np.zeros_like(rows[1:]),
        bound,
        scale=float(np.linalg.norm(rows[0])),
        what="the other rows",
    )
    weights = energy_weights(line.grid.n_omega, line.grid.dt, kind="field")
    height = n_y * float(plane.y[1] - plane.y[0])
    assert_within(
        crystal_energy(cartesian_final, cartesian.tables, weights),
        crystal_energy(line_final, line.tables, weights) * height,
        bound,
        what="energy",
    )


QUARTER_TURN = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
"""``R``: a turn of +90 degrees about z, ``(x, y) -> (-y, x)``."""


def _rotated_columns(n: int) -> np.ndarray:
    """The column of a square ``n x n`` grid at which a quarter turn puts each column.

    Column ``c = i_x + n i_y`` stores ``k^(s) = (k[i_x], k[i_y])`` and holds the
    plane wave of ``q = -k^(s)`` (SEP 8 section 6.4). The turned light has
    ``E'(R q) = R E(q)``, so the turned run holds at ``q' = R q = (-q_y, q_x)`` what
    the unturned one holds at ``q``: stored ``k'^(s) = -q' = (-k^(s)_y, k^(s)_x)``.
    On the unshifted axis ``k[i] = i dk`` (``i < n/2``) or ``(i - n) dk``, ``-k[i]``
    is at ``(-i) mod n``, so ``(i_x', i_y') = ((-i_y) mod n, i_x)``; the Nyquist
    index ``n/2`` maps to itself. The map is the same for either Fourier sign, as
    ``R`` commutes with ``q -> -q``. A transpose, ``(i_y, i_x)``, is the mirror
    ``x <-> y``, which also mirrors the crystal.
    """
    i_x = np.tile(np.arange(n), n)
    i_y = np.repeat(np.arange(n), n)
    return (-i_y) % n + n * i_x


def _with_launch(case: CrystalCase, launch: np.ndarray) -> CrystalCase:
    """The case with another launch, validated against its mask and box."""
    problem, request = case.translation
    problem = dataclasses.replace(problem, initial=Initial(launch, None, "none"))
    validate_run(problem, request)
    return dataclasses.replace(case, translation=Translation(problem, request))


def _zero_launch(admitted, box, grid, space):
    return np.zeros((admitted.shape[0], 2, admitted.shape[1]), dtype=complex)


def _lab(state: np.ndarray, field_map: np.ndarray) -> np.ndarray:
    """The laboratory spectrum ``sum_j F_E a_j``, shape ``(n_modes, 3, n_omega)``."""
    return np.einsum("cijb,cjb->cib", field_map, state)


def test_transverse_axes_are_interchangeable():
    """V-L4: a crystal and its light turned by +90 degrees about z give the turned run.

    The optic axis goes from the xz plane to the yz plane, and the launch, a random
    state on the mask and in the product box (no symmetry for a wrong map to hide
    behind), is carried with it: column :func:`_rotated_columns` of the turned run
    gets the unturned column's branch amplitudes, signed so that its laboratory field
    is ``R`` times the unturned one (the gauge may sign a turned branch the other
    way). After one step without ``d``, per branch ``|a_j|^2`` and the laboratory
    spectrum ``R sum_j F_E a_j`` agree at mapped columns.

    The turned run's roots and fields are solved afresh, so the runs differ by the
    rounding of the phase ``k_z L`` (1300 rad at the band's top, a few ulps each) and
    of the branch fields (``eps ||K|| / gap``, the gap ``|n_o - n(theta)|`` 1 % of
    ``n``): bounded by four times two transverse round trips of 8, 2.7e-12. Measured
    2.6e-16 on the fields, 2.4e-16 on ``|a_j|^2`` and 2.4e-13 on the spectrum.
    """
    n, length = 8, 100e-6
    space = FreeGrid(300e-6, n, 300e-6, n)
    turned = CrystalOrientation(QUARTER_TURN @ ORIENTATION.rotation)
    rng = np.random.default_rng(20261212)

    def random_launch(admitted, box, grid, space):
        shape = (admitted.shape[0], 2, admitted.shape[1])
        values = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
        return np.where((admitted & box[:, None])[:, None, :], values, 0.0)

    def case_of(orientation, launch):
        return crystal_case(
            space,
            _medium(),
            orientation,
            launch,
            # A direct frame: a branch frame solved in each orientation would differ
            # by its rounding, a delay of 2e-8 of the phase beta1 omega L.
            frame=CrystalFrame.direct(N_O / C),
            length=length,
            steps=1,
            # No pulse: a short window keeps the run fast.
            grid=FieldGrid.from_limits(length, WAVELENGTH, (800e-9, 1400e-9), 2e-13),
        )

    original = case_of(ORIENTATION, random_launch)
    rotated = case_of(turned, _zero_launch)
    columns = _rotated_columns(n)
    bound = 4.0 * 2.0 * fft_bound(n)

    # The mask and the box are carried onto themselves.
    assert np.array_equal(
        np.asarray(rotated.tables.admitted)[columns], original.tables.admitted
    )
    assert np.array_equal(
        np.asarray(rotated.tables.product_box)[columns], original.tables.product_box
    )
    # Each turned branch field is R times the unturned one, up to the gauge's sign,
    # in the box. Outside it the Nyquist row q_y = +pi/dy turns to q_x' = -pi/dx,
    # which the turned grid solves at +pi/dx: its fields are the mirror x -> -x of
    # the turned ones there. No launch reaches those columns, and without d nothing
    # moves light between columns.
    box = np.asarray(original.tables.product_box)
    field = np.asarray(original.tables.field_map)
    turned_field = np.asarray(rotated.tables.field_map)[columns]
    expected_field = np.einsum("ik,ckjb->cijb", QUARTER_TURN, field)
    sign = np.where(
        np.einsum("cijb,cijb->cjb", turned_field, expected_field) < 0.0, -1.0, 1.0
    )
    assert_within(
        turned_field[box],
        (expected_field * sign[:, None])[box],
        bound,
        what="branch fields",
    )

    launch = _launch(original)
    turned_launch = np.empty_like(launch)
    turned_launch[columns] = sign * launch
    rotated = _with_launch(rotated, turned_launch)
    final, turned_final = run_final(original), run_final(rotated)
    turned_final = turned_final[columns]

    assert_within(np.abs(turned_final) ** 2, np.abs(final) ** 2, bound, what="|a_j|^2")
    assert_within(
        _lab(turned_final, turned_field),
        np.einsum("ik,ckb->cib", QUARTER_TURN, _lab(final, field)),
        bound,
        what="laboratory spectrum",
    )
