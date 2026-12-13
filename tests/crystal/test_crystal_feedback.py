# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The estimate of the omitted 2w self-phase (SEP 8 sections 4.6 and 5.6).

``longitudinal_feedback_index`` gives, per forward branch at normal incidence, the
nonlinear index equivalent to the self-phase the forward model omits: the driven
``E_z(2w) = -P_z(2w) / (eps0 eps_zz(2w))`` (the longitudinal part) and the driven
backward harmonic waves (the cascade part), both mixing back into the pump.

Independent references. The closed form of the ``chi_zxx``-only case of section 4.6,
written out here; the Maxwell slab reference (``tests/oracles/crystal_slab.py``),
which keeps the feedback and the backward waves and projects nothing, less the
forward coupled waves of the same crystal (written out here: the forward model's
plane-wave limit, whose own cascade the route keeps); and a time-domain construction
for a general tensor and orientation, which forms both polarisations with
:func:`~solprop.nonlinear.quadratic.quadratic_polarisation` on time samples, takes
their phasors by FFT and projects with :func:`~solprop.crystal.source_map`, so that it
never uses the contractions ``D_z`` and ``G_m``, the Kleinman symmetry of the
back-mixing, or a hand-written phasor factor.

Tolerances of class R (``docs/dev/testing.md`` section 3) unless a test says
otherwise. ``_BRANCH_ROUNDING`` follows ``tests/crystal/test_crystal_branches.py``:
LAPACK's backward error on a 4 x 4 matrix with the solver's few tens of roundings,
``gamma(64)``; an individual branch field carries the condition number ``||K|| / gap``
(gap the separation of the two forward roots), and the index is a square of the
field's square, so twice that relative error, plus a few roundings of its own.
"""

import math
from typing import Literal

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from optmat.solid.models.registry import default_model
from scipy.integrate import solve_ivp

from bounds import assert_within, gamma
from builders import (
    biaxial_medium,
    constant_index,
    polynomial_index,
    random_kleinman_tensor,
    random_rotation,
    uniaxial_medium,
)
from oracles.crystal_slab import solve_slab
from solprop.constants import EPS0, C
from solprop.crystal import (
    CrystalMedium,
    CrystalOrientation,
    forward_branches,
    longitudinal_feedback_index,
    source_map,
)
from solprop.exceptions import CrystalError
from solprop.nonlinear.quadratic import quadratic_polarisation
from solprop.physdata import OptmatGlass
from solprop.physdata.glasses import GlassIndex

_OMEGA = 2.0 * math.pi * C / 1e-6
"""A 1 um pump, rad/s; its harmonic (500 nm) lies inside every test model's range."""

# A test value: SEP 8 Appendix E sets no separation margin. At q = 0 the forward and
# backward roots are separated by twice the smaller index, far more than this.
_SEPARATION_MARGIN = 1e-3

_BRANCH_ROUNDING = gamma(64)
"""The relative rounding of a branch field, before its condition number."""


def _branch_bound(medium: CrystalMedium, orientation: CrystalOrientation) -> float:
    """Return the relative rounding bound of the index at ``q = 0``.

    The longitudinal part is a square of ``D_z``, itself quadratic in the branch
    field: four times the field's relative error ``_BRANCH_ROUNDING ||K|| / gap``
    (with ``||K||`` of order the largest index times the frequency over ``c`` at
    ``q = 0``), plus ``gamma(16)`` for the contraction, the division and the test's
    own arithmetic. The cascade part's ``G_m^2`` adds twice the harmonic branch
    field's error, so the larger of the two conditions enters six times.
    """
    conditions = []
    for omega in (_OMEGA, 2.0 * _OMEGA):
        branches = forward_branches(
            medium.permittivity_lab(np.array(omega), orientation),
            np.array(omega),
            np.array(0.0),
            np.array(0.0),
            separation_margin=_SEPARATION_MARGIN,
        )
        largest = float(np.max(branches.k_z))
        conditions.append(largest / float(branches.k_z[0] - branches.k_z[1]))
    return 6.0 * _BRANCH_ROUNDING * max(conditions) + gamma(16)


_ZXX_INDICES = ((1.50, 1.53), (1.45, 1.47), (1.55, 1.60))
"""The principal indices of the section 4.6 crystal at ``omega`` and ``2 omega``.

Dispersive, so that a permittivity read at the wrong harmonic changes the result."""


def _two_point_index(at_omega: float, at_harmonic: float) -> GlassIndex:
    """Return an index linear in ``omega`` through the two values given."""
    slope = (at_harmonic - at_omega) / _OMEGA
    return polynomial_index((at_omega, slope), _OMEGA)


def _zxx_medium(gamma_zxx: float) -> CrystalMedium:
    """Return the section 4.6 crystal: distinct indices, only ``chi_zxx`` and its kin.

    ``d = chi / 2``; ``d_zxx`` sits in row z, column xx, and ``d_xzx = d_xxz`` in row
    x, column xz.
    """
    d = np.zeros((3, 6))
    d[2, 0] = gamma_zxx / 2.0
    d[0, 4] = gamma_zxx / 2.0
    x, y, z = (_two_point_index(*pair) for pair in _ZXX_INDICES)
    return biaxial_medium(x, y, z, d)


def test_feedback_index_matches_the_closed_form_of_the_zxx_only_case():
    # SEP 8 section 4.6, the chi_zxx-only case: e_x = x / sqrt(n_x) at equal flux, so
    # D_z = (gamma / 2) / n_x and n2 = -gamma^2 / (2 n_x^2 eps0 c eps_zz(2w)) on the
    # x branch (the slow one, n_x = 1.50 > n_y = 1.45 at w); the y branch drives no
    # P_z. eps_zz is read at 2w (n_z = 1.60 there, 1.55 at w).
    gamma_zxx = 4e-12
    medium = _zxx_medium(gamma_zxx)
    orientation = CrystalOrientation(np.eye(3))
    index = longitudinal_feedback_index(
        medium, orientation, omega=_OMEGA, separation_margin=_SEPARATION_MARGIN
    )
    n_x, epsilon_zz = _ZXX_INDICES[0][0], _ZXX_INDICES[2][1] ** 2
    expected = -(gamma_zxx**2) / (2.0 * n_x**2 * EPS0 * C * epsilon_zz)
    bound = _branch_bound(medium, orientation)
    assert all(part.shape == (2,) for part in index)
    assert_within(index.total[0], expected, bound, what="x branch")
    assert_within(index.longitudinal[0], expected, bound, what="x, longitudinal")
    # The y branch's e_x is zero up to the eigensolver's rounding, so its D_z and the
    # index are of order that rounding squared relative to the x branch's.
    assert abs(index.total[1]) <= bound**2 * abs(expected)
    # G = (0, 0, gamma / 2) / n_x lies along z and both harmonic branches lie in the
    # xy plane (a diagonal permittivity at q = 0): no cascade, beyond the branch
    # fields' rounding squared.
    assert np.all(np.abs(index.cascade) <= bound**2 * abs(expected))


def test_feedback_index_matches_the_slab_reference():
    # SEP 8 section 4.6 and section 7 (V-N9's reference): the slab keeps the feedback,
    # and its omitted phase is (omega / c) n2 I L with I = eps0 c |a|^2 / 2. The set-up
    # and tolerance are those of test_zxx_only_case_gives_the_local_phase_the_forward_
    # model_omits in test_crystal_slab_oracle.py: diagonal permittivities, distinct at
    # w and 2w (dispersive models through two points), gamma = 4 pm/V, a 1e-4 rad
    # phase over 5.25 um.
    epsilon_1 = np.array([2.25, 2.10, 2.40])
    epsilon_2 = np.array([2.30, 2.15, 2.50])
    models = [
        polynomial_index(
            (math.sqrt(low), (math.sqrt(high) - math.sqrt(low)) / _OMEGA), _OMEGA
        )
        for low, high in zip(epsilon_1, epsilon_2, strict=True)
    ]
    gamma_zxx, length, target_phase = 4e-12, 5.25e-6, 1e-4
    d = np.zeros((3, 6))
    d[2, 0] = d[0, 4] = gamma_zxx / 2.0
    medium = biaxial_medium(models[0], models[1], models[2], d)
    orientation = CrystalOrientation(np.eye(3))
    index = longitudinal_feedback_index(
        medium, orientation, omega=_OMEGA, separation_margin=_SEPARATION_MARGIN
    )
    # The slab is given the medium's own permittivities, so both sides see one crystal.
    permittivity_1 = medium.permittivity_lab(np.array(_OMEGA), orientation)
    permittivity_2 = medium.permittivity_lab(np.array(2.0 * _OMEGA), orientation)
    # The tensor drives no harmonic wave here (G along z), so the cascade part is
    # zero to the branch fields' rounding squared, and the total is the longitudinal
    # part: V-N9's agreement, unchanged.
    rounding = _branch_bound(medium, orientation)
    assert abs(index.cascade[0]) <= rounding**2 * abs(index.total[0])
    # |a|^2 such that the expected phase (w / c) n2 (eps0 c |a|^2 / 2) L is -1e-4.
    amplitude = math.sqrt(
        target_phase / (-(_OMEGA / C) * index.total[0] * 0.5 * EPS0 * C * length)
    )
    result = solve_slab(
        permittivity_1=permittivity_1,
        permittivity_2=permittivity_2,
        d=d,
        omega=_OMEGA,
        k_x=0.0,
        k_y=0.0,
        length=length,
        incident=np.array([amplitude, 0.0]),
    )
    intensity = 0.5 * EPS0 * C * amplitude**2
    expected = (_OMEGA / C) * index.total[0] * intensity * length
    phase = np.angle(result.forward[0, -1, 0] / amplitude)
    # As in the slab oracle's test: the closed form drops relative corrections of
    # order phase / (k L) ~ 2e-6 and the solver puts ~1e-10 rad on 1e-4 rad; 1e-3
    # leaves a wide margin. Class T, not rounding.
    assert phase == pytest.approx(expected, rel=1e-3)
    assert expected == pytest.approx(-target_phase, rel=gamma(16))


def test_feedback_index_scales_as_the_square_of_the_tensor():
    # SEP 8 section 4.6: both omitted terms are of order d^2. Doubling d is exact in
    # binary floating point and doubles every product it enters (d_lab, G, G_m), so
    # each part is exactly four times the base: a part linear in d would be twice it.
    # The index is per d: a tensor given as chi2 = 2 d gives the same value.
    rng = np.random.default_rng(8)
    d = random_kleinman_tensor(rng)
    orientation = CrystalOrientation.from_wave_normal(0.6, 0.3, 0.2)

    def index_of(tensor, form: Literal["d", "chi2"] = "d"):
        medium = CrystalMedium(
            permittivity=(
                constant_index(1.60),
                constant_index(1.60),
                constant_index(1.50),
            ),
            chi2=tensor,
            form=form,
            source="a test tensor",
            symmetry_tolerance=1e-12,
        )
        return longitudinal_feedback_index(
            medium, orientation, omega=_OMEGA, separation_margin=_SEPARATION_MARGIN
        )

    base = index_of(d)
    # A tensor off the principal planes drives both parts.
    assert np.all(base.longitudinal < 0.0) and np.all(base.cascade < 0.0)
    doubled = index_of(2.0 * d)
    for name, part in base._asdict().items():
        assert np.array_equal(getattr(doubled, name), 4.0 * part), name
    # Halving a chi2 tensor is exact in binary floating point: the same tensor, so
    # the same index, and the same parts, to the last bit.
    as_chi2 = index_of(2.0 * d, form="chi2")
    for name, part in base._asdict().items():
        assert np.array_equal(getattr(as_chi2, name), part), name


def test_feedback_index_does_not_depend_on_the_roll_angle():
    # SEP 8 sections 4.1 and 4.6: turning the laboratory x and y about z leaves eps_zz,
    # the z row's contraction with each branch field, and each G_m (a scalar product
    # of vectors that turn together) unchanged.
    rng = np.random.default_rng(12)
    medium = uniaxial_medium(1.66, 1.55, random_kleinman_tensor(rng))
    reference_orientation = CrystalOrientation.from_wave_normal(0.5, 0.4, 0.0)
    reference = longitudinal_feedback_index(
        medium,
        reference_orientation,
        omega=_OMEGA,
        separation_margin=_SEPARATION_MARGIN,
    )
    bound = _branch_bound(medium, reference_orientation)
    for psi in (0.3, 1.1, 2.5, -0.9):
        orientation = CrystalOrientation.from_wave_normal(0.5, 0.4, psi)
        index = longitudinal_feedback_index(
            medium, orientation, omega=_OMEGA, separation_margin=_SEPARATION_MARGIN
        )
        # Per branch, so the order of the branches is tested too; each side carries
        # the bound.
        for name, part in reference._asdict().items():
            assert_within(
                getattr(index, name), part, 2.0 * bound, what=f"{name}, psi = {psi}"
            )


@settings(deadline=None)
@given(
    seed=st.integers(0, 2**32 - 1),
    theta=st.floats(0.2, math.pi - 0.2),
    phi=st.floats(0.0, 2.0 * math.pi),
    psi=st.floats(0.0, 2.0 * math.pi),
)
def test_feedback_index_is_never_positive(seed, theta, phi, psi):
    # SEP 8 section 4.6: the omitted self-phase is -w |a|^2 D_z^2 / (c eps_zz) plus
    # -w |a|^2 G_m^2 / (2 c (n_1 + n_2m)), so neither part is ever positive. A
    # uniaxial crystal 0.2 rad or more from its optic axis.
    medium = uniaxial_medium(
        1.66, 1.55, random_kleinman_tensor(np.random.default_rng(seed))
    )
    orientation = CrystalOrientation.from_wave_normal(theta, phi, psi)
    index = longitudinal_feedback_index(
        medium, orientation, omega=_OMEGA, separation_margin=_SEPARATION_MARGIN
    )
    for part in index:
        assert np.all(np.isfinite(part))
        assert np.all(part <= 0.0)


def test_feedback_index_matches_a_time_domain_construction():
    # SEP 8 sections 4.2, 4.4 and 4.6 for a general tensor and orientation: the pump
    # E(t) = Re[a e_j exp(-i w t)], its P(t) by quadratic_polarisation, the phasor
    # P(2w) by FFT, and the two driven fields at 2w: the longitudinal E_z(2w) =
    # -P_z(2w) / (eps0 eps_zz(2w)) of section 4.2 at q = 0, and the backward harmonic
    # waves' locked fields -(e_m . P(2w)) e_m / (2 eps0 (n_1 + n_2m)), the particular
    # solution of the backward amplitude equation (the function's Notes; e_m and n_2m
    # from forward_branches at 2w, the backward branch at q = 0 having the same field
    # and index). Then the total field's P(t) again, its phasor at w (only the cross
    # term lands there), and the branch drive a' = i S P from the source map. The
    # phase rate Re(S P / a) is (w / c) n2 I with I = eps0 c |a|^2 / 2. Each driven
    # field enters the cross term linearly, so each part is formed alone. The
    # backward field is taken from the Notes, so for the cascade this checks the
    # mixing back, not the backward solution: the slab tests below are the
    # independent check of that.
    rng = np.random.default_rng(3)
    medium = biaxial_medium(1.52, 1.60, 1.70, random_kleinman_tensor(rng))
    orientation = CrystalOrientation(random_rotation(rng))
    index = longitudinal_feedback_index(
        medium, orientation, omega=_OMEGA, separation_margin=_SEPARATION_MARGIN
    )
    branches, harmonics = (
        forward_branches(
            medium.permittivity_lab(np.array(omega), orientation),
            np.array(omega),
            np.array(0.0),
            np.array(0.0),
            separation_margin=_SEPARATION_MARGIN,
        )
        for omega in (_OMEGA, 2.0 * _OMEGA)
    )
    epsilon_zz = medium.permittivity_lab(np.array(2.0 * _OMEGA), orientation)[2, 2]
    d = medium.d_lab(orientation)
    # Sixteen samples of one period resolve harmonics 0 to 4 without aliasing.
    samples = 16
    phase = 2.0 * np.pi * np.arange(samples) / samples
    # The construction is exact at any amplitude (the field is a sum of two tones and
    # P is quadratic); 1e12 V/m makes the driven fields of the pump's order, so that
    # the cross term in bin 1 does not cancel against much larger products.
    amplitude = 1e12 * np.exp(0.7j)
    intensity = 0.5 * EPS0 * C * abs(amplitude) ** 2
    expected = {"longitudinal": np.empty(2), "cascade": np.empty(2)}
    for branch in range(2):
        pump = np.outer(np.exp(-1j * phase), amplitude * branches.electric[:, branch])
        pump_only = quadratic_polarisation(d, np.real(pump))
        harmonic = 2.0 * np.fft.ifft(pump_only, axis=0)[2]
        pump_index = branches.k_z[branch] * C / _OMEGA
        backward = np.zeros(3, dtype=complex)
        for m in range(2):
            field = harmonics.electric[:, m]
            harmonic_index = harmonics.k_z[m] * C / (2.0 * _OMEGA)
            backward -= (
                (field @ harmonic)
                * field
                / (2.0 * EPS0 * (pump_index + harmonic_index))
            )
        driven_fields = {
            "longitudinal": -harmonic[2] / (EPS0 * epsilon_zz) * np.eye(3)[2],
            "cascade": backward,
        }
        for name, driven_field in driven_fields.items():
            driven = np.outer(np.exp(-2j * phase), driven_field)
            total = quadratic_polarisation(d, np.real(pump + driven))
            fundamental = 2.0 * np.fft.ifft(total, axis=0)[1]
            rate = ((source_map(branches)[branch] @ fundamental) / amplitude).real
            expected[name][branch] = rate / ((_OMEGA / C) * intensity)
    # The FFT route adds its own few tens of roundings to the branch bound.
    bound = _branch_bound(medium, orientation) + gamma(64)
    for name, part in expected.items():
        assert_within(getattr(index, name), part, bound, what=name)
    summed = expected["longitudinal"] + expected["cascade"]
    assert_within(index.total, summed, bound, what="total")


_PAIRS = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))
"""The contracted column of each index pair, (xx, yy, zz, yz, xz, xy)."""

_BBO_ANGLES = (math.radians(29.2256), math.radians(75.0))
"""Type I phase matching of 800 nm in optmat's BBO, and an azimuth off the planes."""

_BBO_OMEGA = 2.0 * math.pi * C / 800e-9
"""The pump of the BBO cases, rad/s."""


def _bbo_medium(d: np.ndarray) -> CrystalMedium:
    """Return a crystal with optmat's BBO indices and the model tensor `d`, m/V."""
    ordinary, extraordinary = (
        OptmatGlass.from_model(default_model("BBO", axis=axis)) for axis in "oe"
    )
    return CrystalMedium.uniaxial(
        ordinary=ordinary,
        extraordinary=extraordinary,
        chi2=d,
        form="d",
        source="a model tensor",
        symmetry_tolerance=1e-12,
    )


def _three_m_tensor() -> np.ndarray:
    """Return the 3m-form model tensor: d22 = 1, d31 = d15 = 0.1 pm/V, d33 = 0."""
    d22, d31, d15 = 1e-12, 0.1e-12, 0.1e-12
    d = np.zeros((3, 6))
    d[0, 4], d[0, 5] = d15, -d22
    d[1, 0], d[1, 1], d[1, 3] = -d22, d22, d15
    d[2, 0], d[2, 1] = d31, d31
    return d


def _full_tensor(d: np.ndarray) -> np.ndarray:
    """Return ``d_ijk``, symmetric in its last pair, from its contracted form."""
    tensor = np.zeros((3, 3, 3))
    for column, (j, k) in enumerate(_PAIRS):
        tensor[:, j, k] = tensor[:, k, j] = d[:, column]
    return tensor


def _omitted_phase(medium, orientation, branch, *, target, length):
    """Return the slab's phase less the forward waves', and what the parts predict.

    The pump of `branch` alone, its amplitude set so that the total index predicts a
    phase of `target` rad over `length`. The slab keeps everything; the forward
    coupled waves (pump and harmonic forward branches, ``a' = i w / (2 eps0 c) e . P``
    for each, with ``P(2w) = eps0 d E E`` and ``P(w) = 2 eps0 d E^* E(2w)`` on the
    forward fields, ``E_z`` included) are the forward model's plane-wave limit, whose
    own cascade the route keeps. Their difference is what the index estimates.

    The prediction: the longitudinal part is local, its phase ``(w / c) n2 I L``.
    The cascade part is the backward waves' steady state, locked to the pump, less
    their end transient: no backward wave enters at ``z = L``, so ``b_m(L) = 0`` and
    the first-order phase is ``-(w / c)^2 G_m^2 |a|^2 [L - sin(K L) / K] / K`` with
    ``K = 2 k_1 + k_2m``, whose ``L / K`` term is ``(w / c) n2_cascade I L``.
    Returns the omitted phase, the predicted one, and the index.
    """
    omega = _BBO_OMEGA
    index = longitudinal_feedback_index(
        medium, orientation, omega=omega, separation_margin=_SEPARATION_MARGIN
    )
    permittivity = [
        medium.permittivity_lab(np.array(frequency), orientation)
        for frequency in (omega, 2.0 * omega)
    ]
    pump, harmonic = (
        forward_branches(
            epsilon,
            np.array(frequency),
            np.array(0.0),
            np.array(0.0),
            separation_margin=_SEPARATION_MARGIN,
        )
        for epsilon, frequency in zip(permittivity, (omega, 2.0 * omega), strict=True)
    )
    d = medium.d_lab(orientation)
    amplitude = math.sqrt(
        target / ((omega / C) * index.total[branch] * 0.5 * EPS0 * C * length)
    )
    incident = np.zeros(2)
    incident[branch] = amplitude
    # The solver's tolerance does not limit the result at 1e-8: 1e-10 gives the same
    # phase to the digits compared. It is needed: at 1e-6 the residuals against the
    # prediction are 5.3e-4 to 8.1e-4, above the bound.
    slab = solve_slab(
        permittivity_1=permittivity[0],
        permittivity_2=permittivity[1],
        d=d,
        omega=omega,
        k_x=0.0,
        k_y=0.0,
        length=length,
        incident=incident,
        tolerance=1e-8,
    )
    tensor = _full_tensor(d)

    def rates(z, state):
        a = state[:2] + 1j * state[2:4]
        b = state[4:6] + 1j * state[6:8]
        first = pump.electric @ (a * np.exp(1j * pump.k_z * z))
        second = harmonic.electric @ (b * np.exp(1j * harmonic.k_z * z))
        p_2 = EPS0 * np.einsum("ijk,j,k->i", tensor, first, first)
        p_1 = 2.0 * EPS0 * np.einsum("ijk,j,k->i", tensor, first.conj(), second)
        da = 1j * omega / (2.0 * EPS0 * C) * (pump.electric.T @ p_1)
        db = 1j * 2.0 * omega / (2.0 * EPS0 * C) * (harmonic.electric.T @ p_2)
        da, db = da * np.exp(-1j * pump.k_z * z), db * np.exp(-1j * harmonic.k_z * z)
        return np.concatenate([da.real, da.imag, db.real, db.imag])

    start = np.zeros(8)
    start[branch] = amplitude
    forward = solve_ivp(
        rates, (0.0, length), start, method="DOP853", rtol=1e-12, atol=1e-14 * amplitude
    ).y[:, -1]
    omitted = np.angle(slab.forward[0, -1, branch] / amplitude) - np.angle(
        (forward[branch] + 1j * forward[2 + branch]) / amplitude
    )
    intensity = 0.5 * EPS0 * C * amplitude**2
    predicted = (omega / C) * index.total[branch] * intensity * length
    driven = d @ _voigt(pump.electric[:, branch])
    for m in range(2):
        mismatch = 2.0 * pump.k_z[branch] + harmonic.k_z[m]
        coupling = (omega / C) ** 2 * (harmonic.electric[:, m] @ driven) ** 2
        predicted += coupling * amplitude**2 * math.sin(mismatch * length) / mismatch**2
    return omitted, predicted, index


def _voigt(field: np.ndarray) -> np.ndarray:
    """Return the contracted products of a field, a mixed pair counted twice."""
    x, y, z = field
    return np.array([x * x, y * y, z * z, 2.0 * y * z, 2.0 * x * z, 2.0 * x * y])


# The next order. Beyond the first order in the intensity the slab and the forward
# waves differ by cross terms of the forward conversion with the omitted fields,
# relative to the result about the forward cascade's own phase: measured 3.3e-5 and
# 6.9e-5 (branches 0, 1) at a 1 urad target, 9.9e-5 and 2.1e-4 at 3 urad, 3.3e-4 and
# 6.9e-4 at 10 urad, linear in the intensity; the slab's tolerance (1e-8 to 1e-10)
# changes none of these digits. Without the end transient written out the residual
# is 5.5e-4 to 6.0e-4 at 1 urad: the end transient of the slab limits that form.
# The bound is calibrated, not derived: three times the largest residual measured at
# 1 urad (6.9e-5), which is that next order; it holds the random tensors' residuals
# too (at most 1.5e-5).
_TARGET = -1e-6
_NEXT_ORDER = 2e-4


@pytest.mark.medium  # two slab solves with backward waves: 1.4 s measured
def test_feedback_index_with_its_cascade_matches_the_slab_on_a_3m_tensor():
    # SEP 8 section 4.6: the 3m-form model tensor with optmat's BBO indices at type I
    # 800 nm phase matching, phi = 75 deg, q = 0, where the cascade part is 3.2 times
    # the longitudinal one on the slow branch. Each part against the calculation
    # written out here: D_z and G_m from the full tensor and the branch fields of
    # forward_branches, the longitudinal part -2 D_z^2 / (eps0 c eps_zz(2w)) and the
    # cascade -sum_m G_m^2 / (eps0 c (n_1 + n_2m)); then the total against the slab.
    medium = _bbo_medium(_three_m_tensor())
    orientation = CrystalOrientation.from_wave_normal(*_BBO_ANGLES)
    pump, harmonic = (
        forward_branches(
            medium.permittivity_lab(np.array(omega), orientation),
            np.array(omega),
            np.array(0.0),
            np.array(0.0),
            separation_margin=_SEPARATION_MARGIN,
        )
        for omega in (_BBO_OMEGA, 2.0 * _BBO_OMEGA)
    )
    tensor = _full_tensor(medium.d_lab(orientation))
    epsilon_zz = medium.permittivity_lab(np.array(2.0 * _BBO_OMEGA), orientation)[2, 2]
    for branch in range(2):
        omitted, predicted, index = _omitted_phase(
            medium, orientation, branch, target=_TARGET, length=5.25e-6
        )
        field = pump.electric[:, branch]
        driven = np.einsum("ijk,j,k->i", tensor, field, field)
        longitudinal = -2.0 * driven[2] ** 2 / (EPS0 * C * epsilon_zz)
        pump_index = pump.k_z[branch] * C / _BBO_OMEGA
        cascade = -sum(
            (harmonic.electric[:, m] @ driven) ** 2
            / (EPS0 * C * (pump_index + harmonic.k_z[m] * C / (2.0 * _BBO_OMEGA)))
            for m in range(2)
        )
        # Rounding: the branch fields' and the contractions' (class R, as above),
        # with no near cancellation in this case.
        bound = 1e-12
        assert_within(index.longitudinal[branch], longitudinal, bound, what="long.")
        assert_within(index.cascade[branch], cascade, bound, what="cascade")
        assert index.total[branch] == index.longitudinal[branch] + index.cascade[branch]
        assert_within(omitted, predicted, _NEXT_ORDER, what=f"slab, branch {branch}")
    # The record's measured ratio on the slow branch, total over longitudinal: 4.1550.
    slow = longitudinal_feedback_index(
        medium, orientation, omega=_BBO_OMEGA, separation_margin=_SEPARATION_MARGIN
    )
    assert slow.total[0] / slow.longitudinal[0] == pytest.approx(4.155, abs=5e-4)


@pytest.mark.medium  # a slab solve with backward waves: 0.7 s measured
@pytest.mark.parametrize("seed", [11, 12, 13])
def test_feedback_index_with_its_cascade_matches_the_slab_on_random_tensors(seed):
    # SEP 8 section 4.6 on Kleinman tensors of every symmetry, with optmat's BBO
    # indices at the 3m case's orientation, the slow branch.
    medium = _bbo_medium(random_kleinman_tensor(np.random.default_rng(seed)))
    orientation = CrystalOrientation.from_wave_normal(*_BBO_ANGLES)
    omitted, predicted, index = _omitted_phase(
        medium, orientation, 0, target=_TARGET, length=5.25e-6
    )
    assert index.cascade[0] < 0.0
    assert_within(omitted, predicted, _NEXT_ORDER, what=f"slab, seed {seed}")


def test_feedback_index_refuses_a_second_harmonic_outside_the_models_range():
    # SEP 8 section 5.5 (a frequency outside a model's range is refused) for the
    # estimate of section 5.6: the harmonic is refused by name, before anything is
    # evaluated. A model from 800 nm to 2 um holds the 1 um pump but not its 500 nm
    # harmonic.
    narrow = constant_index(1.5, wavelength_range=(800e-9, 2e-6))
    medium = biaxial_medium(narrow, narrow, constant_index(1.6))
    with pytest.raises(
        CrystalError,
        match=r"second harmonic 2 omega = .* rad/s .* outside the range of principal "
        r"permittivity 1",
    ):
        longitudinal_feedback_index(
            medium,
            CrystalOrientation(np.eye(3)),
            omega=_OMEGA,
            separation_margin=_SEPARATION_MARGIN,
        )


def test_feedback_index_names_the_harmonic_when_its_permittivity_fails():
    # SEP 8 section 5.5: a crystal that is not transparent at the harmonic. An index
    # falling linearly from 1.5 at w to 0 at 2w is in range there but gives a zero
    # permittivity, which the medium refuses; the refusal names the harmonic.
    vanishing = polynomial_index((1.5, -1.5 / _OMEGA), _OMEGA)
    medium = biaxial_medium(vanishing, constant_index(1.45), constant_index(1.55))
    with pytest.raises(
        CrystalError,
        match=r"evaluating the permittivity at the second harmonic 2 omega = .* "
        r"failed: principal permittivity 1 must be positive",
    ):
        longitudinal_feedback_index(
            medium,
            CrystalOrientation(np.eye(3)),
            omega=_OMEGA,
            separation_margin=_SEPARATION_MARGIN,
        )


def test_feedback_index_names_the_harmonic_when_its_branches_fail():
    # SEP 8 section 4.5, condition 3, at the harmonic: at normal incidence the forward
    # and backward roots are +/- n omega / c, separated by 2 min(n_x, n_y). An x index
    # falling linearly from 1.5 at w to 1.2 at 2w separates them by 2 x 1.45 = 2.9 at
    # w and by 2 x 1.2 = 2.4 at 2w, so a margin of 2.7 holds at the pump and fails at
    # the harmonic only; the refusal names the harmonic and keeps the branches' reason.
    margin = 2.7
    falling = polynomial_index((1.5, -0.3 / _OMEGA), _OMEGA)
    medium = biaxial_medium(falling, constant_index(1.45), constant_index(1.55))
    orientation = CrystalOrientation(np.eye(3))
    pump = np.array(_OMEGA)
    forward_branches(
        medium.permittivity_lab(pump, orientation),
        pump,
        np.array(0.0),
        np.array(0.0),
        separation_margin=margin,
    )  # the premise: the pump's branches are admitted at this margin
    with pytest.raises(
        CrystalError,
        match=r"solving the branches at the second harmonic 2 omega = .* rad/s "
        r"failed: the forward and backward roots must be separated by at least "
        # 2.4 to rounding, which may fall either side of it: two digits are checked.
        r"separation_margin = 2\.7 times omega / c, got (2\.4|2\.39)\d* times omega",
    ):
        longitudinal_feedback_index(
            medium, orientation, omega=_OMEGA, separation_margin=margin
        )


@pytest.mark.parametrize("omega", [0.0, -_OMEGA, math.nan, math.inf])
def test_feedback_index_refuses_a_frequency_that_is_not_finite_and_positive(omega):
    medium = _zxx_medium(4e-12)
    with pytest.raises(CrystalError, match=r"omega must be finite and positive"):
        longitudinal_feedback_index(
            medium,
            CrystalOrientation(np.eye(3)),
            omega=omega,
            separation_margin=_SEPARATION_MARGIN,
        )
