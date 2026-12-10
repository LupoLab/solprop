# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The energy identity and the Kerr pairing of SEP 8 (sections 4.4 and 4.10).

These tests check that the field map, the source map and the two polarisation
functions fit together so that energy is conserved. No new source is tested here: the
identities hold only if :func:`~solprop.crystal.forward_branches`,
:func:`~solprop.crystal.source_map`,
:func:`~solprop.nonlinear.quadratic.quadratic_polarisation` and
:func:`~solprop.nonlinear.quadratic.kerr_polarisation` agree on their conventions.

Phasors. A real field is ``E(t) = (1/2) (E_w e^{-i w t} + c.c.)`` (SEP 8 section 4.0,
optics convention). On a periodic grid ``t_n = n dt`` of ``N`` points with
``w_m = 2 pi m / (N dt)``, ``e^{-i w_m t_n} = e^{-2 pi i m n / N}``. NumPy's
``ifft(x)[m] = (1/N) sum_n x_n e^{+2 pi i m n / N}`` therefore picks out ``E_w / 2``
at bin ``m``, so the phasor is ``2 ifft(x)[m]`` (:func:`_phasors`), and a set of
phasors ``E_m`` on bins ``m > 0`` is synthesised as ``Re(fft(E)[n])``
(:func:`_synthesise`). ``test_phasor_convention_recovers_a_single_tone`` checks both
directions on one tone against ``cos`` before the identities rely on them.

Tolerances are of class R (``docs/dev/testing.md`` section 3): each identity is exact
in exact arithmetic, so its residual is rounding, bounded beforehand from operation
counts and transform lengths.
"""

import numpy as np

from bounds import assert_within, fft_bound, gamma
from builders import biaxial_medium, one_pole_index
from solprop.constants import EPS0, C
from solprop.crystal import (
    CrystalOrientation,
    ForwardBranches,
    contract,
    expand_contracted,
    forward_branches,
    rotate_tensor,
    source_map,
    symmetric_part,
)
from solprop.nonlinear.quadratic import kerr_polarisation, quadratic_polarisation

_OMEGA = 2.0 * np.pi * C / 800e-9
"""800 nm, inside every test model's range, rad/s."""
_K0 = _OMEGA / C

# A test value: SEP 8 Appendix E sets no separation margin. The samples below are
# separated by far more than 1e-3 omega / c (distinct indices at least 0.01 apart, or
# a seeded orientation checked by the solver itself, which would refuse otherwise).
_SEPARATION_MARGIN = 1e-3


def _solve(permittivity, omega, k_x, k_y) -> ForwardBranches:
    return forward_branches(
        permittivity,
        np.asarray(omega),
        np.asarray(k_x),
        np.asarray(k_y),
        separation_margin=_SEPARATION_MARGIN,
    )


def _phasors(signal: np.ndarray) -> np.ndarray:
    """Return the phasors ``E_m`` of a real periodic signal along axis 0, all bins.

    ``2 ifft``: see the module docstring. Bin ``m`` of the result is the phasor at
    ``w_m``; only ``0 < m < N / 2`` are phasors in the sense of the module docstring.
    """
    return 2.0 * np.fft.ifft(signal, axis=0)


def _synthesise(spectrum: np.ndarray) -> np.ndarray:
    """Return ``Re sum_m E_m e^{-2 pi i m n / N}`` from phasors on bins along axis 0.

    `spectrum` is zero outside ``0 < m < N / 2``; ``fft`` applies the kernel
    ``e^{-2 pi i m n / N}`` of the module docstring.
    """
    return np.real(np.fft.fft(spectrum, axis=0))


def test_phasor_convention_recovers_a_single_tone() -> None:
    # The bookkeeping the identities rely on: synthesis gives
    # E(t) = |A| cos(w t - arg A) = Re(A e^{-i w t}), and analysis gives A back at
    # bin m and its conjugate at bin N - m: a phasor read from the wrong half, or a
    # conjugated one, would fail here.
    n_points, bin_index = 64, 5
    amplitude = 0.3 - 1.7j
    spectrum = np.zeros(n_points, dtype=np.complex128)
    spectrum[bin_index] = amplitude
    phase = 2.0 * np.pi * bin_index * np.arange(n_points) / n_points
    expected = np.abs(amplitude) * np.cos(phase - np.angle(amplitude))
    signal = _synthesise(spectrum)
    # One FFT of 64 points and a cosine against a cosine: the transform's rounding
    # bound covers both.
    assert_within(signal, expected, fft_bound(n_points), what="synthesis")
    recovered = _phasors(signal)
    # Two transforms of 64 points.
    assert_within(recovered[bin_index], amplitude, 2 * fft_bound(n_points))
    assert_within(
        recovered[n_points - bin_index],
        np.conj(amplitude),
        2 * fft_bound(n_points),
        what="the mirror bin holds the conjugate",
    )


def test_energy_rate_per_sample_equals_minus_half_omega_im_e_conj_p() -> None:
    # SEP 8 section 7, V-M6 (per sample): with d a / dz = i k_z a + i S P,
    # eps0 c Re(a^H d a / dz) = -(omega / 2) Im(E^* . P) with E = F_E a.
    rng = np.random.default_rng(20261210)
    n_samples = 64
    # Random biaxial media (indices in [1.3, 2.5], pairwise at least 0.05 apart),
    # random proper orientations and oblique q with |q| <= 0.5 omega / c: every root
    # is propagating and the forward pair well separated.
    permittivities = []
    while len(permittivities) < n_samples:
        indices = np.sort(rng.uniform(1.3, 2.5, size=3))
        if np.min(np.diff(indices)) < 0.05:
            continue
        orientation = CrystalOrientation.from_wave_normal(
            rng.uniform(0.0, np.pi), *rng.uniform(0.0, 2.0 * np.pi, size=2)
        )
        medium = biaxial_medium(*indices)
        permittivities.append(medium.permittivity_lab(np.array(_OMEGA), orientation))
    radius = rng.uniform(0.05, 0.5, size=n_samples) * _K0
    azimuth = rng.uniform(0.0, 2.0 * np.pi, size=n_samples)
    k_x, k_y = radius * np.cos(azimuth), radius * np.sin(azimuth)
    omega = np.full(n_samples, _OMEGA)
    branches = _solve(np.stack(permittivities), omega, k_x, k_y)
    source = source_map(branches, omega)

    amplitude = 1e9 * (
        rng.standard_normal((n_samples, 2)) + 1j * rng.standard_normal((n_samples, 2))
    )  # V/m
    # P in C/m^2 sized so that the source term S P is comparable with k_z a: both
    # terms of the derivative are exercised at the same scale.
    polarisation_scale = (
        float(np.median(branches.k_z)) * 1e9 / (_OMEGA / (2 * EPS0 * C))
    )
    polarisation = polarisation_scale * (
        rng.standard_normal((n_samples, 3)) + 1j * rng.standard_normal((n_samples, 3))
    )
    source_term = np.einsum("sji,si->sj", source, polarisation)
    derivative = 1j * branches.k_z * amplitude + 1j * source_term
    rate = EPS0 * C * np.real(np.sum(np.conj(amplitude) * derivative, axis=-1))

    field = np.einsum("sij,sj->si", branches.electric, amplitude)
    expected = -0.5 * omega * np.imag(np.sum(np.conj(field) * polarisation, axis=-1))

    # The sum of the magnitudes of every term on either side, per sample: the linear
    # term cancels in Re(a^* i k_z a) only to the rounding of its own size.
    magnitude = (
        EPS0
        * C
        * np.sum(
            np.abs(amplitude)
            * (
                np.abs(branches.k_z * amplitude)
                + np.einsum("sji,si->sj", np.abs(source), np.abs(polarisation))
            ),
            axis=-1,
        )
    )
    # Each side is at most 16 roundings deep on each magnitude: the source map's
    # prefactor (3), a real-complex dot of length 3 (4), the complex product with a^*
    # and the sum over two branches (4), the factor eps0 c (2), the linear term (2);
    # and on the right F_E a (3), a complex dot of length 3 (4), omega / 2 (1). The
    # difference of the two is within gamma(32) of their summed magnitudes.
    assert_within(
        rate,
        expected,
        gamma(32) * magnitude,
        elementwise=True,
        what="per-sample energy rate",
    )


def _random_kleinman_tensor(rng: np.random.Generator) -> np.ndarray:
    """Return a fully symmetric contracted tensor with entries of order 1 pm/V."""
    raw = 1e-12 * rng.standard_normal((3, 3, 3))
    return contract(symmetric_part(raw))


def _energy_sum(
    field: np.ndarray, polarisation: np.ndarray, frequencies: np.ndarray, bins
) -> tuple[float, float, float]:
    """Return the identity's sum, its magnitude and the magnitude of its rounding.

    ``sum_m w_m Im(E_m^* . P_m)`` and ``sum_m w_m |E_m| |P_m|`` over the populated
    bins, with ``E_m`` the field's exact phasors and ``P_m`` those of the computed
    ``P(t)``; and ``w_max ||E|| ||P||`` with ``P`` over every bin: by Cauchy-Schwarz,
    a transform error of ``delta ||P||`` moves the sum by at most ``delta`` times this.
    """
    spectrum = _phasors(polarisation)[bins]
    total = float(
        np.sum(frequencies * np.imag(np.sum(np.conj(field) * spectrum, axis=-1)))
    )
    magnitude = float(
        np.sum(
            frequencies
            * np.linalg.norm(field, axis=-1)
            * np.linalg.norm(spectrum, axis=-1)
        )
    )
    conditioning = float(
        np.max(frequencies)
        * np.linalg.norm(field)
        * np.linalg.norm(_phasors(polarisation))
    )
    return total, magnitude, conditioning


def test_total_energy_rate_vanishes_for_a_kleinman_tensor_and_the_kerr_term() -> None:
    # SEP 8 section 7, V-M6 (total): sum_{w > 0} w Im(E^* . P) = 0 for
    # P = P2 + P3 evaluated on the field E = F_E a it is projected against, with a
    # Kleinman-symmetric d and the isotropic Kerr term (sections 4.1, 4.4 and 4.10).
    rng = np.random.default_rng(8)
    n_points = 512
    # The highest populated bin is below N / 8, so the cubic's highest product
    # (3 x 63 = 189) and the integrand E . dP/dt (4 x 63 = 252) stay below N / 2:
    # nothing aliases, and the discrete sum equals the continuous pulse integral.
    highest_bin = n_points // 8 - 1
    bins = np.sort(rng.choice(np.arange(20, highest_bin + 1), size=12, replace=False))
    # Bin 63 is 0.5 um and bin 20 is 1.575 um, inside the models' range and above
    # their 0.15 um pole.
    spacing = 2.0 * np.pi * C / (highest_bin * 0.5e-6)
    frequencies = spacing * bins

    # A dispersive biaxial medium (three one-pole axes, indices near 1.6, 1.7, 1.8 at
    # 800 nm) at a seeded general orientation, so that F_E varies across the band and
    # the longitudinal component e_z is not zero at q = 0.
    d = _random_kleinman_tensor(rng)
    medium = biaxial_medium(
        one_pole_index(1.5, 0.15),
        one_pole_index(1.8, 0.15),
        one_pole_index(2.1, 0.15),
        d,
        # m^2/V^2: at 1e10 V/m this makes the two terms' magnitudes on the populated
        # bins, where the identity is measured, comparable (1.7e23 for P2, whose
        # products mostly land at sum frequencies off the band, and 2.6e23 for P3),
        # so that neither term hides the other.
        chi3=1e-24,
    )
    orientation = CrystalOrientation.from_wave_normal(0.7, 1.1, 0.4)
    permittivity = medium.permittivity_lab(frequencies, orientation)
    zeros = np.zeros_like(frequencies)
    branches = _solve(permittivity, frequencies, zeros, zeros)
    amplitude = 1e10 * (
        rng.standard_normal((bins.size, 2)) + 1j * rng.standard_normal((bins.size, 2))
    )  # V/m
    field_phasors = np.einsum("mij,mj->mi", branches.electric, amplitude)
    assert np.min(np.abs(field_phasors[:, 2])) > 0.0  # e_z is exercised

    spectrum = np.zeros((n_points, 3), dtype=np.complex128)
    spectrum[bins] = field_phasors
    field = _synthesise(spectrum)

    quadratic = quadratic_polarisation(medium.d_lab(orientation), field)
    assert medium.chi3 is not None
    kerr = kerr_polarisation(medium.chi3, field)

    # One FFT round trip (the synthesis and the analysis) with the pointwise
    # products between them: fft_bound(N) of the transforms' norms, carried into
    # the sum by the Cauchy-Schwarz conditioning of _energy_sum and expressed
    # relative to the identity's own magnitude. Fixed from magnitudes, before the
    # sum is compared.
    for label, polarisation in (
        ("P2 + P3", quadratic + kerr),
        ("P2", quadratic),
        ("P3", kerr),
    ):
        total, magnitude, conditioning = _energy_sum(
            field_phasors, polarisation, frequencies, bins
        )
        bound = fft_bound(n_points) * conditioning / magnitude
        assert_within(
            total / magnitude, 0.0, bound, scale=1.0, what=f"energy sum of {label}"
        )

    # Negative control: the same tensor with d15 != d31 (Kleinman broken) does work
    # on the field, so the sum above is not zero by construction. A shift of 0.5 pm/V
    # against entries of order 1 pm/V gives about 1e-2, ten times the threshold.
    broken = d.copy()
    broken[0, 4] += 0.5e-12  # d15 = d_xxz, column xz of row x; d31 is d[2, 0]
    assert broken[0, 4] != broken[2, 0]
    broken_lab = contract(
        rotate_tensor(expand_contracted(broken), orientation.rotation)
    )
    total, magnitude, _ = _energy_sum(
        field_phasors,
        quadratic_polarisation(broken_lab, field) + kerr,
        frequencies,
        bins,
    )
    assert abs(total) / magnitude > 1e-3


# The two-tone case of SEP 8 Appendix C.2, in scaled units: omega = 1 and
# eps0 chi3 = 1, the analytic field e^{-it} + i e^{-3it}.
_A1 = 1.0 + 0.0j
_A3 = 0.0 + 1.0j
_TWO_TONE_POINTS = 64


def _two_tone_phasors() -> tuple[complex, complex]:
    """Return the measured phasors ``p1``, ``p3`` of ``E^3`` for the two-tone field."""
    time = 2.0 * np.pi * np.arange(_TWO_TONE_POINTS) / _TWO_TONE_POINTS
    scalar = np.real(_A1 * np.exp(-1j * time) + _A3 * np.exp(-3j * time))
    field = np.zeros((_TWO_TONE_POINTS, 3))
    field[:, 0] = scalar
    # chi3 = 1 / eps0 makes eps0 chi3 = 1, the appendix's scaled units.
    polarisation = kerr_polarisation(1.0 / EPS0, field)
    spectrum = _phasors(polarisation)
    # The scalar field along x drives only P_x.
    assert np.array_equal(polarisation[:, 1:], np.zeros((_TWO_TONE_POINTS, 2)))
    return complex(spectrum[1, 0]), complex(spectrum[3, 0])


# The cube's 9 roundings in the time domain (the exponentials and their sum, the
# squared norm, eps0 * (1 / eps0)) and one 64-point transform: the transform's rounding
# bound for 64 points covers both, relative to the unit-scale phasors.
_TWO_TONE_ROUNDING = fft_bound(_TWO_TONE_POINTS)


def _closed_forms() -> tuple[complex, complex]:
    """Return ``p1`` and ``p3`` of SEP 8 Appendix C.2."""
    p1 = (
        0.75 * abs(_A1) ** 2 * _A1
        + 1.5 * abs(_A3) ** 2 * _A1
        + 0.75 * _A3 * np.conj(_A1) ** 2
    )
    p3 = 0.25 * _A1**3 + 1.5 * abs(_A1) ** 2 * _A3 + 0.75 * abs(_A3) ** 2 * _A3
    return complex(p1), complex(p3)


def _pairing_sum(p1: complex, p3: complex) -> tuple[float, float]:
    """Return ``Im(A1^* p1) + 3 Im(A3^* p3)`` and its magnitude ``|p1| + 3 |p3|``."""
    total = np.imag(np.conj(_A1) * p1) + 3.0 * np.imag(np.conj(_A3) * p3)
    return float(total), abs(_A1) * abs(p1) + 3.0 * abs(_A3) * abs(p3)


def test_kerr_two_tone_sum_is_zero_with_the_full_cubic() -> None:
    # SEP 8 section 7, V-K2 (first case): the full cubic conserves energy.
    p1, p3 = _two_tone_phasors()
    expected_p1, expected_p3 = _closed_forms()
    assert_within(p1, expected_p1, _TWO_TONE_ROUNDING, what="p1")
    assert_within(p3, expected_p3, _TWO_TONE_ROUNDING, what="p3")
    total, magnitude = _pairing_sum(p1, p3)
    assert_within(
        total, 0.0, _TWO_TONE_ROUNDING, scale=magnitude, what="the pairing sum"
    )


def test_kerr_two_tone_sum_is_three_quarters_without_the_third_harmonic_product() -> (
    None
):
    # SEP 8 section 7, V-K2 (second case): dropping the third-harmonic product
    # (1/4) A1^3 alone from p3 leaves the doubly conjugated term of p1 uncancelled,
    # +3/4 in the appendix's scaled units.
    p1, p3 = _two_tone_phasors()
    total, magnitude = _pairing_sum(p1, p3 - 0.25 * _A1**3)
    assert_within(
        total, 0.75, _TWO_TONE_ROUNDING, scale=magnitude, what="the imbalance"
    )
