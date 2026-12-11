# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The estimate of the omitted longitudinal feedback (SEP 8 sections 4.6 and 5.6).

``longitudinal_feedback_index`` gives, per forward branch at normal incidence, the
nonlinear index equivalent to the self-phase the forward model omits by not feeding
the driven ``E_z(2w) = -P_z(2w) / (eps0 eps_zz(2w))`` back into the polarisation.

Independent references. The closed form of the ``chi_zxx``-only case of section 4.6,
written out here; the Maxwell slab reference (``tests/oracles/crystal_slab.py``),
which keeps the feedback and no projection; and a time-domain construction for a
general tensor and orientation, which forms both polarisations with
:func:`~solprop.nonlinear.quadratic.quadratic_polarisation` on time samples, takes
their phasors by FFT and projects with :func:`~solprop.crystal.source_map`, so that it
never uses the contraction ``D_z``, the Kleinman symmetry of the back-mixing, or a
hand-written phasor factor.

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

    The index is a square of ``D_z``, itself quadratic in the branch field: four times
    the field's relative error ``_BRANCH_ROUNDING ||K|| / gap`` (with ``||K||`` of
    order the largest index times ``omega / c`` at ``q = 0``), plus ``gamma(16)`` for
    the contraction, the division and the test's own arithmetic.
    """
    branches = forward_branches(
        medium.permittivity_lab(np.array(_OMEGA), orientation),
        np.array(_OMEGA),
        np.array(0.0),
        np.array(0.0),
        separation_margin=_SEPARATION_MARGIN,
    )
    largest = float(np.max(branches.k_z))
    gap = float(branches.k_z[0] - branches.k_z[1])
    return 4.0 * _BRANCH_ROUNDING * largest / gap + gamma(16)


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
    assert index.shape == (2,)
    assert_within(index[0], expected, bound, what="x branch")
    # The y branch's e_x is zero up to the eigensolver's rounding, so its D_z and the
    # index are of order that rounding squared relative to the x branch's.
    assert abs(index[1]) <= bound**2 * abs(expected)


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
    # |a|^2 such that the expected phase (w / c) n2 (eps0 c |a|^2 / 2) L is -1e-4.
    amplitude = math.sqrt(
        target_phase / (-(_OMEGA / C) * index[0] * 0.5 * EPS0 * C * length)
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
    expected = (_OMEGA / C) * index[0] * intensity * length
    phase = np.angle(result.forward[0, -1, 0] / amplitude)
    # As in the slab oracle's test: the closed form drops relative corrections of
    # order phase / (k L) ~ 2e-6 and the solver puts ~1e-10 rad on 1e-4 rad; 1e-3
    # leaves a wide margin. Class T, not rounding.
    assert phase == pytest.approx(expected, rel=1e-3)
    assert expected == pytest.approx(-target_phase, rel=gamma(16))


def test_feedback_index_scales_as_the_square_of_the_tensor():
    # SEP 8 section 4.6: the omitted term is of order gamma^2 / eps_zz. The index is
    # per d: a tensor given as chi2 = 2 d gives the same value.
    rng = np.random.default_rng(8)
    d = random_kleinman_tensor(rng)
    orientation = CrystalOrientation.from_wave_normal(0.6, 0.3, 0.2)

    def medium_of(tensor, form: Literal["d", "chi2"] = "d") -> CrystalMedium:
        return CrystalMedium(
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

    def index_of(tensor, form: Literal["d", "chi2"] = "d"):
        return longitudinal_feedback_index(
            medium_of(tensor, form),
            orientation,
            omega=_OMEGA,
            separation_margin=_SEPARATION_MARGIN,
        )

    base = index_of(d)
    # Both sides share the branch fields (d does not enter them), so what differs is
    # the rounding of d (one per entry) and of the contraction D_z = sum_i d_i p_i.
    # That error is relative to sum_i |d_i| |p_i|, not to |D_z|, which may cancel:
    # the dot product's condition number sum_i |d_i p_i| / |D_z| multiplies it. The
    # index is D_z squared (twice the relative error), and each side carries it.
    medium = medium_of(d)
    branches = forward_branches(
        medium.permittivity_lab(np.array(_OMEGA), orientation),
        np.array(_OMEGA),
        np.array(0.0),
        np.array(0.0),
        separation_margin=_SEPARATION_MARGIN,
    )
    x, y, z = branches.electric
    products = np.stack([x * x, y * y, z * z, 2.0 * y * z, 2.0 * x * z, 2.0 * x * y])
    row = medium.d_lab(orientation)[2]
    condition = (np.abs(row) @ np.abs(products)) / np.abs(row @ products)
    bound = 4.0 * gamma(16) * condition * np.abs(9.0 * base)
    assert_within(
        index_of(3.0 * d), 9.0 * base, bound, elementwise=True, what="scaled tensor"
    )
    # Halving a chi2 tensor is exact in binary floating point: the same tensor, so
    # the same index to the last bit.
    assert np.array_equal(index_of(2.0 * d, form="chi2"), base)


def test_feedback_index_does_not_depend_on_the_roll_angle():
    # SEP 8 sections 4.1 and 4.6: turning the laboratory x and y about z leaves eps_zz
    # and the z row's contraction with each branch field unchanged.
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
        assert_within(index, reference, 2.0 * bound, what=f"psi = {psi}")


@settings(deadline=None)
@given(
    seed=st.integers(0, 2**32 - 1),
    theta=st.floats(0.2, math.pi - 0.2),
    phi=st.floats(0.0, 2.0 * math.pi),
    psi=st.floats(0.0, 2.0 * math.pi),
)
def test_feedback_index_is_never_positive(seed, theta, phi, psi):
    # SEP 8 section 4.6: the omitted self-phase is -w |a|^2 D_z^2 / (c eps_zz), so the
    # index is never positive. A uniaxial crystal 0.2 rad or more from its optic axis.
    medium = uniaxial_medium(
        1.66, 1.55, random_kleinman_tensor(np.random.default_rng(seed))
    )
    orientation = CrystalOrientation.from_wave_normal(theta, phi, psi)
    index = longitudinal_feedback_index(
        medium, orientation, omega=_OMEGA, separation_margin=_SEPARATION_MARGIN
    )
    assert np.all(np.isfinite(index))
    assert np.all(index <= 0.0)


def test_feedback_index_matches_a_time_domain_construction():
    # SEP 8 sections 4.2, 4.4 and 4.6 for a general tensor and orientation: the pump
    # E(t) = Re[a e_j exp(-i w t)], its P(t) by quadratic_polarisation, the phasor of
    # P_z at 2w by FFT, the driven E_z(2w) of section 4.2 at q = 0, the total field's
    # P(t) again, its phasor at w (only the cross term lands there), and the branch
    # drive a' = i S P from the source map. The phase rate Re(S P / a) is
    # (w / c) n2 I with I = eps0 c |a|^2 / 2.
    rng = np.random.default_rng(3)
    medium = biaxial_medium(1.52, 1.60, 1.70, random_kleinman_tensor(rng))
    orientation = CrystalOrientation(random_rotation(rng))
    index = longitudinal_feedback_index(
        medium, orientation, omega=_OMEGA, separation_margin=_SEPARATION_MARGIN
    )
    branches = forward_branches(
        medium.permittivity_lab(np.array(_OMEGA), orientation),
        np.array(_OMEGA),
        np.array(0.0),
        np.array(0.0),
        separation_margin=_SEPARATION_MARGIN,
    )
    epsilon_zz = medium.permittivity_lab(np.array(2.0 * _OMEGA), orientation)[2, 2]
    d = medium.d_lab(orientation)
    # Sixteen samples of one period resolve harmonics 0 to 4 without aliasing.
    samples = 16
    phase = 2.0 * np.pi * np.arange(samples) / samples
    # The construction is exact at any amplitude (the field is a sum of two tones and
    # P is quadratic); 1e12 V/m makes the driven E_z(2w) of the pump's order, so that
    # the cross term in bin 1 does not cancel against much larger products.
    amplitude = 1e12 * np.exp(0.7j)
    expected = np.empty(2)
    for branch in range(2):
        pump = np.outer(np.exp(-1j * phase), amplitude * branches.electric[:, branch])
        pump_only = quadratic_polarisation(d, np.real(pump))
        harmonic = 2.0 * np.fft.ifft(pump_only, axis=0)[2]
        driven_z = -harmonic[2] / (EPS0 * epsilon_zz)
        driven = np.outer(np.exp(-2j * phase), driven_z * np.eye(3)[2])
        total = quadratic_polarisation(d, np.real(pump + driven))
        fundamental = 2.0 * np.fft.ifft(total, axis=0)[1]
        rate = ((source_map(branches)[branch] @ fundamental) / amplitude).real
        intensity = 0.5 * EPS0 * C * abs(amplitude) ** 2
        expected[branch] = rate / ((_OMEGA / C) * intensity)
    # The FFT route adds its own few tens of roundings to the branch bound.
    bound = _branch_bound(medium, orientation) + gamma(64)
    assert_within(index, expected, bound, what="time-domain construction")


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
