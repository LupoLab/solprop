# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The instantaneous quadratic and isotropic Kerr polarisations of a real field.

SEP 8 sections 4.1 and 4.10: ``P2 = 2 eps0 d (Ex^2, Ey^2, Ez^2, 2EyEz, 2ExEz, 2ExEy)``
and ``P3 = eps0 chi3 (E.E) E``, each the gradient of its energy density when the tensor
is fully symmetric.
"""

import re
import tracemalloc
from fractions import Fraction

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

from bounds import EPS, assert_within, fft_bound, gamma
from builders import random_kleinman_tensor
from runtime_types import unchecked
from solprop.constants import EPS0
from solprop.crystal.tensor import contract, expand_contracted, symmetric_part
from solprop.exceptions import CrystalError
from solprop.nonlinear.quadratic import (
    contract_cubic,
    contract_cubic_envelope,
    contract_quadratic,
    contract_quadratic_envelope,
    kerr_polarisation,
    quadratic_polarisation,
)

# Values on a dyadic lattice in [-1, 1]: zero and ordinary magnitudes, never subnormal
# or tiny ones, whose products would underflow and leave the relative rounding model.
_UNIT = st.integers(-(2**20), 2**20).map(lambda n: n / 2**20)


def _v3(d3: np.ndarray, field: np.ndarray) -> float:
    # The cubic energy density (2/3) eps0 d_ijk E_i E_j E_k in J/m^3.
    return 2.0 / 3.0 * EPS0 * float(np.einsum("ijk,i,j,k->", d3, field, field, field))


def _v4(chi3: float, field: np.ndarray) -> float:
    # The quartic energy density (1/4) eps0 chi3 (E.E)^2 in J/m^3.
    return 0.25 * EPS0 * chi3 * float(field @ field) ** 2


def _gradient(energy, field: np.ndarray, step: float) -> np.ndarray:
    gradient = np.empty(3)
    for i in range(3):
        offset = np.zeros(3)
        offset[i] = step
        gradient[i] = (energy(field + offset) - energy(field - offset)) / (2 * step)
    return gradient


@given(
    d=hnp.arrays(np.float64, (3, 6), elements=_UNIT),
    field=hnp.arrays(
        np.float64, st.tuples(st.integers(1, 4), st.just(3)), elements=_UNIT
    ),
)
def test_contraction_matches_the_explicit_triple_sum(d, field):
    # SEP 8 section 7, V-A1.
    d = d * 1e-12  # pm/V in m/V
    field = field * 1e9  # V/m
    expected = (
        2 * EPS0 * np.einsum("ijk,...j,...k->...i", expand_contracted(d), field, field)
    )
    actual = quadratic_polarisation(d, field)
    magnitude = (
        2
        * EPS0
        * np.einsum(
            "ijk,...j,...k->...i",
            np.abs(expand_contracted(d)),
            np.abs(field),
            np.abs(field),
        )
    )
    if not np.any(magnitude):
        # Structural: a zero tensor or field gives exactly zero.
        assert np.array_equal(actual, np.zeros_like(field))
        return
    # Each side is a sum of at most nine products of four factors and two exact factors
    # of two: within gamma_12(u) of exact relative to 2 eps0 sum |d||E||E| (Higham), so
    # the two within 2 gamma_12(u) = gamma(12) of the EPS ladder.
    assert_within(actual, expected, gamma(12) * magnitude, elementwise=True)


def test_two_tone_expansion_has_the_factor_two_on_mixed_products():
    # SEP 8 section 7, V-A1. E = (A1 e^{-i w1 t} + A2 e^{-i w2 t} + c.c.)/2 with A1
    # along x and A2 along y; the phasor p of P = (p e^{-i w t} + c.c.)/2 is
    # 2 eps0 d_ixy A1x A2y at w1 + w2 (both orderings of the pair) and
    # eps0 d_ixx A1x^2 at 2 w1.
    rng = np.random.default_rng(11)
    d = rng.uniform(-1.0, 1.0, size=(3, 6)) * 1e-12
    amplitude_1 = 3e9 * np.exp(0.4j)
    amplitude_2 = 2e9 * np.exp(-1.1j)
    n_t = 64
    bin_1, bin_2 = 3, 5
    n = np.arange(n_t)
    tone_1 = np.exp(-2j * np.pi * bin_1 * n / n_t)
    tone_2 = np.exp(-2j * np.pi * bin_2 * n / n_t)
    field = np.zeros((n_t, 3))
    field[:, 0] = np.real(amplitude_1 * tone_1)
    field[:, 1] = np.real(amplitude_2 * tone_2)
    polarisation = quadratic_polarisation(d, field)
    # Optics convention: the coefficient of e^{-i w_m t} is (1/N) sum P e^{+i w_m t},
    # which is NumPy's inverse DFT; the phasor is twice it.
    phasors = 2 * np.fft.ifft(polarisation, axis=0)
    # The FFT's rounding is relative to the signal's own scale.
    scale = np.max(np.linalg.norm(polarisation, axis=1))
    bound = fft_bound(n_t)
    # Contracted column 6 is xy, column 1 is xx (independent of expand_contracted).
    assert_within(
        phasors[bin_1 + bin_2],
        2 * EPS0 * d[:, 5] * amplitude_1 * amplitude_2,
        bound,
        scale=scale,
    )
    assert_within(
        phasors[2 * bin_1], EPS0 * d[:, 0] * amplitude_1**2, bound, scale=scale
    )


def test_kerr_polarisation_is_the_gradient_of_its_energy_density():
    # SEP 8 section 4.10.
    chi3 = 2.5e-22  # m^2/V^2
    field = np.array([3e9, -1e9, 2e9])
    step = 1e-4 * np.linalg.norm(field)
    gradient = _gradient(lambda e: _v4(chi3, e), field, step)
    # A central difference of a quartic is exact but for h^2 f'''/6, with
    # f''' = 6 eps0 chi3 E_i, so the truncation is eps0 chi3 h^2 |E_i|; the rounding of
    # V4 (a few operations, gamma(8) relative) is amplified by 1/(2h).
    truncation = EPS0 * chi3 * step**2 * np.abs(field)
    rounding = gamma(8) * _v4(chi3, np.abs(field) + step) / step
    assert_within(
        gradient,
        kerr_polarisation(chi3, field),
        2 * (truncation + rounding),
        elementwise=True,
    )


def test_quadratic_polarisation_is_the_gradient_of_v3_for_a_symmetric_tensor():
    # SEP 8 section 4.1, step 1: P_i = dV3/dE_i with V3 = (2/3) eps0 d_ijk E_i E_j E_k
    # (that is (1/3) eps0 chi2_ijk E_i E_j E_k) only for a fully symmetric tensor.
    rng = np.random.default_rng(12)
    field = np.array([3e9, -1e9, 2e9])
    step = 1e-4 * np.linalg.norm(field)
    raw = expand_contracted(rng.uniform(-1.0, 1.0, size=(3, 6)) * 1e-12)
    symmetric = symmetric_part(raw)
    # Truncation h^2 f'''/6 with f''' = 4 eps0 d_iii; rounding of the 27-term V3
    # (gamma(32) relative to its absolute sum) amplified by 1/(2h).
    truncation = 4 * EPS0 * np.max(np.abs(raw)) * step**2 / 6
    rounding = gamma(32) * _v3(np.abs(raw), np.abs(field) + step) / step
    bound = 2 * (truncation + rounding)

    gradient = _gradient(lambda e: _v3(symmetric, e), field, step)
    assert_within(
        gradient,
        quadratic_polarisation(contract(symmetric), field),
        bound,
        elementwise=True,
    )

    # Negative control: for a tensor with only the jk symmetry the gradient of V3 is
    # the polarisation of its symmetric part, not its own.
    gradient = _gradient(lambda e: _v3(raw, e), field, step)
    own = quadratic_polarisation(contract(raw), field)
    assert np.max(np.abs(gradient - own)) > 1e3 * np.max(bound)
    assert_within(
        gradient,
        quadratic_polarisation(contract(symmetric), field),
        bound,
        elementwise=True,
    )


def test_polarisations_keep_leading_axes():
    rng = np.random.default_rng(13)
    field = rng.uniform(-1.0, 1.0, size=(2, 4, 3)) * 1e9
    d = rng.uniform(-1.0, 1.0, size=(3, 6)) * 1e-12
    assert quadratic_polarisation(d, field).shape == (2, 4, 3)
    assert kerr_polarisation(1e-22, field).shape == (2, 4, 3)
    # A batch and a single sample may take different matrix-product paths, so they
    # agree to the contraction's rounding (gamma(12), as in the V-A1 test), not bits;
    # the generic random values keep both results well away from cancellation.
    assert_within(
        quadratic_polarisation(d, field)[1, 2],
        quadratic_polarisation(d, field[1, 2]),
        gamma(12),
    )
    assert_within(
        kerr_polarisation(1e-22, field)[0], kerr_polarisation(1e-22, field[0]), gamma(8)
    )


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (
            lambda: unchecked(quadratic_polarisation)(np.zeros((3, 5)), np.zeros(3)),
            r"d must have shape \(3, 6\)",
        ),
        (
            lambda: unchecked(quadratic_polarisation)(
                np.full((3, 6), np.nan), np.zeros(3)
            ),
            "d must be finite",
        ),
        (
            lambda: unchecked(quadratic_polarisation)(
                np.zeros((3, 6)), np.zeros((4, 2))
            ),
            "field must have 3 components",
        ),
        (
            lambda: unchecked(quadratic_polarisation)(
                np.zeros((3, 6)), np.array([0.0, np.inf, 0.0])
            ),
            r"field must be finite, got inf at index \(1,\)",
        ),
        # A complex tensor or field (a phasor, an envelope) is refused by name, never
        # truncated to its real part.
        (
            lambda: unchecked(quadratic_polarisation)(
                np.zeros((3, 6), dtype=complex), np.zeros(3)
            ),
            "^d must be real",
        ),
        (
            lambda: unchecked(quadratic_polarisation)(
                np.zeros((3, 6)), np.array([1.0 + 1.0j, 0.0, 0.0])
            ),
            "^field must be real",
        ),
        (
            lambda: unchecked(kerr_polarisation)(1e-22, np.ones((2, 3), dtype=complex)),
            "^field must be real",
        ),
        (
            lambda: unchecked(kerr_polarisation)(np.nan, np.zeros(3)),
            "chi3 must be finite",
        ),
        (
            lambda: unchecked(kerr_polarisation)(1e-22, np.zeros(2)),
            "field must have 3 components",
        ),
        (
            lambda: unchecked(kerr_polarisation)(1e-22, np.full(3, np.nan)),
            "field must be finite",
        ),
    ],
)
def test_polarisations_refuse_malformed_arguments(call, message):
    # Called past the test session's annotation checks, as production calls them.
    with pytest.raises(CrystalError, match=message):
        call()


def test_contract_quadratic_matches_the_explicit_triple_sum():
    # SEP 8 section 4.1 and section 7, V-A1: the unchecked core, components on axis -2
    # and time last, against 2 eps0 sum_jk d_ijk E_j E_k from the full tensor.
    rng = np.random.default_rng(31)
    d = random_kleinman_tensor(rng)
    field = rng.standard_normal((4, 3, 16)) * 1e9  # V/m
    d3 = expand_contracted(d)
    # The reference is summed exactly in rational arithmetic and rounded once, so its
    # only error is that last rounding, u of its magnitude.
    exact_d3 = [[[Fraction(v) for v in row] for row in plane] for plane in d3]
    exact_field = [[[Fraction(v) for v in row] for row in batch] for batch in field]
    two_eps0 = 2 * Fraction(EPS0)
    expected = np.array(
        [
            [
                [
                    float(
                        two_eps0
                        * sum(
                            exact_d3[i][j][k] * batch[j][t] * batch[k][t]
                            for j in range(3)
                            for k in range(3)
                        )
                    )
                    for t in range(16)
                ]
                for i in range(3)
            ]
            for batch in exact_field
        ]
    )
    actual = contract_quadratic(d, field)
    magnitude = (
        2
        * EPS0
        * np.einsum("ijk,...jt,...kt->...it", np.abs(d3), np.abs(field), np.abs(field))
    )
    # The core rounds each product once (a factor of two is exact), takes an inner
    # product of length six (gamma_6(u)) and multiplies by 2 eps0 once: gamma_8(u) of
    # the sum of absolute terms. With the reference's one rounding that is about 9 u,
    # inside gamma(8) of the EPS ladder (8 eps = 16 u).
    assert_within(actual, expected, gamma(8) * magnitude, elementwise=True)


def test_quadratic_polarisation_is_the_core_with_checks():
    # SEP 8 section 4.1, V-A1: the checked function is the core on components moved to
    # axis -2, bit for bit, with its refusals unchanged.
    rng = np.random.default_rng(37)
    d = random_kleinman_tensor(rng)
    field = rng.standard_normal((4, 16, 3)) * 1e9  # V/m
    core = np.moveaxis(contract_quadratic(d, np.moveaxis(field, -1, -2)), -2, -1)
    assert np.array_equal(quadratic_polarisation(d, field), core)
    # A single sample, shape (3,), keeps its shape and the core's values.
    single = contract_quadratic(d, field[1, 2][:, None])[:, 0]
    assert np.array_equal(quadratic_polarisation(d, field[1, 2]), single)
    with pytest.raises(CrystalError, match=r"d must have shape \(3, 6\)"):
        unchecked(quadratic_polarisation)(np.zeros((3, 5)), field)
    with pytest.raises(CrystalError, match="field must have 3 components"):
        unchecked(quadratic_polarisation)(d, np.moveaxis(field, -1, -2))
    with pytest.raises(CrystalError, match=r"^field must be real"):
        unchecked(quadratic_polarisation)(d, field.astype(complex))


def test_contract_quadratic_holds_only_its_products_and_output():
    # SEP 8 section 4.1, V-A1: beside the field the core holds the six products and
    # the polarisation, 9 reals per sample, the node chunk's budget with the field's 3.
    rng = np.random.default_rng(41)
    n_t = 2**16
    d = random_kleinman_tensor(rng)
    field = rng.standard_normal((1, 3, n_t)) * 1e9  # V/m
    contract_quadratic(d, field)  # warm-up: first-call allocations are not the core's
    tracemalloc.start()
    try:
        contract_quadratic(d, field)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    # Measured 1792 B above 9 n_t reals; 16 KiB of slack for interpreter objects is
    # far below one product row (n_t reals, 512 KiB) or one output-size temporary
    # (3 n_t reals), either of which fails this.
    assert peak <= 9 * 8 * n_t + 16 * 1024


@pytest.mark.parametrize("shape", [(3,), (1, 3), (7, 3), (4, 5, 3)])
def test_quadratic_polarisation_returns_a_c_contiguous_array(shape):
    # SEP 8 section 4.1: the moved axes of the core's layout do not reach the caller.
    rng = np.random.default_rng(43)
    field = rng.standard_normal(shape) * 1e9  # V/m
    polarisation = quadratic_polarisation(random_kleinman_tensor(rng), field)
    assert polarisation.shape == shape
    assert polarisation.flags.c_contiguous


def test_contract_quadratic_doubles_a_mixed_voigt_column():
    # SEP 8 section 4.1, V-A1, pinned apart from the pair table the triple-sum test's
    # reference shares: d[0, 4] = d_xxz = d_xzx = 1 m/V alone gives P_x = 4 eps0 Ex Ez.
    d = np.zeros((3, 6))
    d[0, 4] = 1.0
    field = np.random.default_rng(47).standard_normal((2, 3, 8)) * 1e9  # V/m
    polarisation = contract_quadratic(d, field)
    expected = 4 * EPS0 * field[:, 0] * field[:, 2]
    # Structural: every other term is an exact zero.
    assert np.array_equal(polarisation[:, 1:], np.zeros((2, 2, 8)))
    # Core: one rounding of Ex Ez and one of 2 eps0 (the twos and d = 1 are exact);
    # reference: two roundings after the exact 4 eps0. About 4 u in all, inside
    # gamma(3) of the EPS ladder (6 u) with the second-order terms.
    assert_within(
        polarisation[:, 0], expected, gamma(3) * np.abs(expected), elementwise=True
    )


def _cubic_magnitude(chi3: float, field: np.ndarray) -> np.ndarray:
    # eps0 |chi3| (E.E) |E_c|, the size of each component of the cubic, components on
    # axis -2: E.E is a sum of squares, so it has no cancellation to measure apart.
    return (
        EPS0 * abs(chi3) * np.sum(field * field, axis=-2, keepdims=True) * np.abs(field)
    )


@given(
    chi3=st.floats(-1e-21, 1e-21, allow_subnormal=False).filter(
        lambda value: value == 0.0 or abs(value) > 1e-25
    ),
    field=hnp.arrays(
        np.float64,
        st.tuples(st.integers(1, 3), st.just(3), st.integers(1, 6)),
        elements=_UNIT,
    ),
)
def test_contract_cubic_equals_the_checked_kerr_polarisation(chi3, field):
    # SEP 8 section 4.10: the unchecked core, components on axis -2 and time last,
    # against the checked public eps0 chi3 (E.E) E on the components moved last.
    field = field * 1e9  # V/m
    expected = np.moveaxis(kerr_polarisation(chi3, np.moveaxis(field, -2, -1)), -1, -2)
    actual = contract_cubic(chi3, field)
    assert actual.shape == field.shape
    magnitude = _cubic_magnitude(chi3, field)
    if not np.any(magnitude):
        # Structural: a zero coefficient or field gives exactly zero.
        assert np.array_equal(actual, np.zeros_like(field))
        return
    # Each side rounds eps0 chi3 once, each square once, the two additions of E.E
    # (positive summands, no cancellation), the scale and the product with E_c once:
    # six roundings, within gamma_6(u) of the magnitude; the two within
    # 2 gamma_6(u) = gamma(6) of the EPS ladder.
    assert_within(actual, expected, gamma(6) * magnitude, elementwise=True)


def test_contract_cubic_adds_into_out():
    # SEP 8 sections 4.10 and 6.7: given `out`, the core adds the cubic into it in place
    # and returns it, so the pass adds the Kerr term to the quadratic polarisation
    # without another node-sized array.
    rng = np.random.default_rng(53)
    chi3 = 5e-22  # m^2/V^2, a test value
    field = rng.standard_normal((2, 3, 32)) * 1e9  # V/m
    quadratic = contract_quadratic(random_kleinman_tensor(rng), field)
    out = quadratic.copy()
    returned = contract_cubic(chi3, field, out=out)
    assert returned is out
    # Structural: the in-place sum is the sum of the same two arrays, one rounding of
    # one addition per sample on either side, so the bits agree.
    assert np.array_equal(out, quadratic + contract_cubic(chi3, field))
    # The cubic itself is nonzero here, so the sum is not the quadratic alone.
    assert not np.array_equal(out, quadratic)


def test_contract_cubic_holds_two_reals_per_sample():
    # SEP 8 section 6.8: added into `out`, the core holds E.E and one product beside
    # the field and the output, 2 reals per sample, under the quadratic core's 9.
    rng = np.random.default_rng(59)
    n_t = 2**16
    field = rng.standard_normal((1, 3, n_t)) * 1e9  # V/m
    out = np.zeros_like(field)
    contract_cubic(5e-22, field, out=out)  # warm-up
    tracemalloc.start()
    try:
        contract_cubic(5e-22, field, out=out)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    # 16 KiB of slack for interpreter objects is far below one more row (n_t reals,
    # 512 KiB), which fails this.
    assert peak <= 2 * 8 * n_t + 16 * 1024


# The complex core on an envelope grid (SEP 8 section 4.9). The real field is
# E = Re(A c) with c = exp(+i w0 t) in the kernel convention, and the envelope
# polarisation is 2 Pi_+[P(E)] c*: the positive-frequency part of the real response,
# shifted back by the carrier. The tests build both sides from integer bins on one
# window of length T, so every phase below is exact before its one rounding.


def _tone(offset: int, samples: int) -> np.ndarray:
    # exp(2 pi i offset t_n / T) on the centred axis t_n = (n - samples/2) T/samples,
    # from integers: the phase is 2 pi ((offset n) mod samples)/samples - pi offset.
    n = np.arange(samples)
    sign = 1.0 if offset % 2 == 0 else -1.0
    return sign * np.exp(2j * np.pi * ((offset * n) % samples) / samples)


def _synthesise(amplitudes: np.ndarray, offsets: np.ndarray, samples: int):
    # sum_k amplitudes[:, k] exp(2 pi i offsets[k] t / T) on `samples` centred samples.
    tones = np.array([_tone(int(offset), samples) for offset in offsets])
    return amplitudes @ tones


def _envelope_oracle_case(rng, low, high, carrier_bin, n_to):
    # Random complex spectra on absolute bins [low, high], three components, and a
    # random d (jk symmetry only, as every contracted tensor has).
    bins = np.arange(low, high + 1)
    spectra = (
        rng.standard_normal((3, bins.size)) + 1j * rng.standard_normal((3, bins.size))
    ) * 1e9  # V/m
    d = rng.standard_normal((3, 6)) * 1e-12  # m/V
    n_f = 16 * high
    field = np.real(_synthesise(spectra, bins, n_f))
    envelope = _synthesise(spectra, bins - carrier_bin, n_to)
    carrier = _tone(carrier_bin, n_to)
    return d, field, envelope, carrier, n_f


@pytest.mark.parametrize(
    ("low", "high", "carrier_bin", "n_to"),
    [
        (40, 90, 65, 141),  # n_to = 2h - l + 1, the smallest the band allows
        (40, 90, 65, 256),  # every term apart: the whole support is checked
        (20, 90, 55, 161),  # 3l < h: sum and difference overlap in frequency
        (20, 90, 55, 512),
    ],
)
def test_envelope_quadratic_matches_the_real_field(low, high, carrier_bin, n_to):
    # SEP 8 section 4.9: P_A = 2 Pi_+[P(Re(A c))] c*, against the real core on a real
    # grid of n_f = 16 h samples that holds every product without folding. The carrier
    # bin is odd, so its sign (-1)^m on the centred axis is visible.
    rng = np.random.default_rng(61 + n_to)
    d, field, envelope, carrier, n_f = _envelope_oracle_case(
        rng, low, high, carrier_bin, n_to
    )
    actual = np.fft.fft(contract_quadratic_envelope(d, envelope, carrier), axis=-1)
    real = np.fft.rfft(contract_quadratic(d, field), axis=-1)
    # The core keeps every term but the doubly conjugated one, whose support is
    # [-2h, -2l]: its support is [-(h - l), 2h] in absolute bins. A coarse bin is
    # compared when one absolute bin of that support lands on it (no folding) and
    # that bin is above -2l (the real spectrum there is the core's alone). At a
    # negative bin the real field's spectrum is the conjugate of the positive one.
    support = np.arange(-(high - low), 2 * high + 1)
    coarse = (support - carrier_bin) % n_to
    alone = np.bincount(coarse, minlength=n_to)[coarse] == 1
    checked = support[alone & (support > -2 * low)]
    # Premises: the band itself is always compared, unfolded; with room for the whole
    # support every bin of it above -2l is compared, negative and zero included.
    assert set(range(low, high + 1)) <= set(checked.tolist())
    if n_to > 3 * high - low:
        assert checked.size == np.count_nonzero(support > -2 * low)
        assert checked.min() < 0
    reference = np.where(
        checked >= 0, real[:, np.abs(checked)], np.conj(real[:, np.abs(checked)])
    )
    # The map from the real spectrum to the envelope's, kernel convention, centred
    # axes: fft(P_A)[j mod n_to] = 2 (n_to / n_f) (-1)^m rfft(P)[m + j].
    expected = 2 * (n_to / n_f) * (-1.0) ** carrier_bin * reference
    scale = np.max(np.abs(expected))
    # Two syntheses of up to 71 tones, the two contractions and a transform of each
    # side, held to eight FFT round trips of the ladder relative to the largest bin,
    # fixed before the comparison (measured at most 1e-15 of it). An error in a
    # factor, conjugate or carrier departs by order one.
    assert_within(
        actual[:, (checked - carrier_bin) % n_to],
        expected,
        8 * fft_bound(n_f) * scale,
        elementwise=True,
    )


def test_envelope_quadratic_terms_sit_at_their_offsets():
    # SEP 8 section 4.9: with c = 1 and one tone a exp(2 pi i j t/T), the sum-frequency
    # term is eps0 d_ijk a_j a_k at offset 2j and the difference-frequency term
    # 2 eps0 d_ijk Re(a_j a_k*) at offset 0, each alone; values from the full tensor.
    rng = np.random.default_rng(67)
    n_to, offset = 64, 5
    d = rng.standard_normal((3, 6)) * 1e-12  # m/V
    amplitude = (rng.standard_normal(3) + 1j * rng.standard_normal(3)) * 1e9  # V/m
    envelope = amplitude[:, None] * _tone(offset, n_to)
    spectrum = np.fft.fft(
        contract_quadratic_envelope(d, envelope, np.ones(n_to, dtype=complex)), axis=-1
    )
    d3 = expand_contracted(d)
    # A tone at offset k has the raw DFT n_to (-1)^k at bin k; both offsets are even.
    sum_frequency = n_to * EPS0 * np.einsum("ijk,j,k->i", d3, amplitude, amplitude)
    difference = (
        n_to
        * 2
        * EPS0
        * np.einsum("ijk,j,k->i", d3, amplitude, np.conj(amplitude)).real
    )
    scale = np.max(np.abs(spectrum))
    bound = fft_bound(n_to) * scale
    # Premise: each term is far above the bound.
    assert np.min(np.abs(sum_frequency)) > 1e6 * bound
    assert np.min(np.abs(difference)) > 1e6 * bound
    assert_within(spectrum[:, 2 * offset], sum_frequency, bound, scale=1.0)
    assert_within(spectrum[:, 0], difference, bound, scale=1.0)
    others = np.delete(spectrum, [0, 2 * offset], axis=-1)
    assert np.max(np.abs(others)) <= bound


def test_envelope_quadratic_writes_into_out():
    # SEP 8 sections 4.9 and 6.7: given `out`, the core overwrites it with the
    # polarisation and returns it; whatever it held before is gone.
    rng = np.random.default_rng(71)
    n_to = 32
    d = rng.standard_normal((3, 6)) * 1e-12  # m/V
    envelope = (
        rng.standard_normal((2, 3, n_to)) + 1j * rng.standard_normal((2, 3, n_to))
    ) * 1e9  # V/m
    carrier = _tone(7, n_to)
    fresh = contract_quadratic_envelope(d, envelope, carrier)
    out = np.full(envelope.shape, np.nan + 1j, dtype=complex)
    returned = contract_quadratic_envelope(d, envelope, carrier, out=out)
    assert returned is out
    # Structural: the same operations in the same order, so the bits agree.
    assert np.array_equal(out, fresh)
    # A batch of nodes is the nodes one at a time, to the contraction's rounding.
    for node in range(2):
        single = contract_quadratic_envelope(d, envelope[node], carrier)
        assert_within(fresh[node], single, gamma(16))


def test_envelope_quadratic_refuses_an_out_it_would_fill_wrongly():
    # The sum-frequency term is written into `out` before the difference-frequency
    # term reads the envelope and the carrier, so an `out` that shares memory with
    # either would be filled wrongly without a word; one of another dtype would be
    # rounded to it. Each is refused by name; a separate complex128 array is not.
    rng = np.random.default_rng(72)
    n_to = 32
    d = rng.standard_normal((3, 6)) * 1e-12  # m/V
    envelope = (
        rng.standard_normal((3, n_to)) + 1j * rng.standard_normal((3, n_to))
    ) * 1e9  # V/m
    carrier = _tone(7, n_to)
    with pytest.raises(CrystalError, match="out shares memory with its envelope"):
        contract_quadratic_envelope(d, envelope, carrier, out=envelope)
    buffer = np.zeros((4, n_to), dtype=complex)
    buffer[3] = carrier
    with pytest.raises(CrystalError, match="out shares memory with its carrier"):
        contract_quadratic_envelope(d, envelope, buffer[3], out=buffer[1:])
    single = np.zeros((3, n_to), dtype=np.complex64)
    with pytest.raises(CrystalError, match="out must be complex128, got complex64"):
        contract_quadratic_envelope(d, envelope, carrier, out=single)
    separate = np.empty((3, n_to), dtype=complex)
    returned = contract_quadratic_envelope(d, envelope, carrier, out=separate)
    assert returned is separate
    assert np.array_equal(separate, contract_quadratic_envelope(d, envelope, carrier))


def test_envelope_quadratic_holds_its_products_and_one_row():
    # SEP 8 sections 4.9 and 6.8: written into `out`, the core holds the six complex
    # products and the three real sums (15 reals per sample), one complex row of
    # temporaries and the scaled carrier (2 reals each): 19 reals per sample here.
    rng = np.random.default_rng(73)
    n_to = 2**16
    d = random_kleinman_tensor(rng)
    envelope = (
        rng.standard_normal((1, 3, n_to)) + 1j * rng.standard_normal((1, 3, n_to))
    ) * 1e9  # V/m
    carrier = _tone(9, n_to)
    out = np.empty_like(envelope)
    contract_quadratic_envelope(d, envelope, carrier, out=out)  # warm-up
    tracemalloc.start()
    try:
        contract_quadratic_envelope(d, envelope, carrier, out=out)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    # Measured 130 KiB above 19 n_to reals, the contraction's iteration buffers;
    # 256 KiB of slack is a quarter of one more complex row (1 MiB), which fails this.
    assert peak <= 19 * 8 * n_to + 256 * 1024


# The Kerr core on an envelope grid (SEP 8 section 4.10 and Appendix C). With
# E = Re(A c), E.E = (s c^2 + 2 n + s* c*^2)/4 for s = A.A and n = A.A*, so
# (E.E) E = [s A c^3 + G c + conj(G) c* + s* A* c*^3]/8 with G = s A* + 2 n A, and
# 2 (E.E) E c* holds the third-harmonic, self, doubly conjugated and -3 w0 groups.


def _kerr_oracle_case(rng, low, high, carrier_bin, n_to):
    # Random complex spectra on absolute bins [low, high], three components, as the
    # real field on n_f = 16 h samples (its rfft holds 3 h unfolded) and as the
    # envelope on n_to samples about the carrier bin.
    bins = np.arange(low, high + 1)
    spectra = rng.standard_normal((3, bins.size)) + 1j * rng.standard_normal(
        (3, bins.size)
    )  # V/m
    n_f = 16 * high
    field = np.real(_synthesise(spectra, bins, n_f))
    envelope = _synthesise(spectra, bins - carrier_bin, n_to)
    return field, envelope, _tone(carrier_bin, n_to), n_f


@pytest.mark.parametrize("n_to", [251, 512])  # 251 = 3h - l + 1, the smallest allowed
def test_envelope_cubic_matches_the_real_field(n_to):
    # SEP 8 section 4.10: P_A = 2 Pi_+[eps0 chi3 (E.E) E] c* for E = Re(A c), against
    # the real core on a real grid that holds every product without folding. On
    # [20, 90] h > 3l, so both carrier groups reach the band; the carrier bin is odd,
    # so its sign (-1)^m on the centred axis is visible.
    low, high, carrier_bin, chi3 = 20, 90, 55, 0.7  # chi3 in m^2/V^2
    rng = np.random.default_rng(79 + n_to)
    field, envelope, carrier, n_f = _kerr_oracle_case(rng, low, high, carrier_bin, n_to)
    polarisation = contract_cubic_envelope(chi3, envelope, carrier)
    actual = np.fft.fft(polarisation, axis=-1)
    real = np.fft.rfft(contract_cubic(chi3, field), axis=-1)
    # The core's support in absolute bins is the hull [l - 2h, 3h] of the third
    # harmonic [3l, 3h], the self group [2l - h, 2h - l] and the doubly conjugated
    # group [l - 2h, h - 2l]; the -3 w0 group [-3h, -3l] is not formed. A coarse bin
    # is compared when one absolute bin of the hull lands on it and that bin is above
    # -3l, where the real spectrum is the core's alone.
    support = np.arange(low - 2 * high, 3 * high + 1)
    coarse = (support - carrier_bin) % n_to
    alone = np.bincount(coarse, minlength=n_to)[coarse] == 1
    checked = support[alone & (support > -3 * low)]
    band = np.arange(low, high + 1)
    # Premises: the band is always compared unfolded; with room for the whole hull,
    # every bin above -3l is compared, negative ones included.
    assert set(band.tolist()) <= set(checked.tolist())
    if n_to >= support.size:
        assert checked.size == np.count_nonzero(support > -3 * low)
        assert checked.min() < 0
    # Premise: each carrier group reaches the band, each at least 1e-2 of the cubic's
    # in-band norm (formed here from the expansion above, for this premise only).
    square = np.sum(envelope * envelope, axis=0)
    norm = np.sum(envelope * np.conj(envelope), axis=0)
    self_group = square * np.conj(envelope) + 2 * norm * envelope
    groups = {
        "third harmonic": square * envelope * carrier**2,
        "doubly conjugated": np.conj(self_group) * np.conj(carrier) ** 2,
    }
    on_band = (band - carrier_bin) % n_to
    cubic = np.linalg.norm(actual[:, on_band]) / (0.25 * EPS0 * chi3)
    for name, group in groups.items():
        share = np.linalg.norm(np.fft.fft(group, axis=-1)[:, on_band]) / cubic
        assert share >= 1e-2, f"{name}: in-band share {share:.2e}"
    reference = np.where(
        checked >= 0, real[:, np.abs(checked)], np.conj(real[:, np.abs(checked)])
    )
    # fft(P_A)[j mod n_to] = 2 (n_to / n_f) (-1)^m rfft(P)[m + j], kernel convention.
    expected = 2 * (n_to / n_f) * (-1.0) ** carrier_bin * reference
    scale = np.max(np.abs(expected))
    # Two syntheses of 71 tones, the two cores and a transform of each side, held to
    # eight FFT round trips of the ladder relative to the largest bin, fixed before the
    # comparison (measured at most 1e-15 of it). An error in a factor, conjugate,
    # carrier sign or group departs by at least 6e-2 of it.
    assert_within(
        actual[:, (checked - carrier_bin) % n_to],
        expected,
        8 * fft_bound(n_f) * scale,
        elementwise=True,
    )


@pytest.mark.parametrize(
    ("carrier_bin", "n_to"),
    [(40, 161), (20, 161), (47, 256)],  # 161 = 3h - l + 1 for the band [20, 60]
)
def test_envelope_cubic_pairing_two_tones(carrier_bin, n_to):
    # SEP 8 Appendix C.2 (V-K2): optics amplitudes a1 = 1 at bin p and a3 = i at 3p,
    # scalar along x, in units eps0 chi3 = 1 and w = 1 at bin p. The sum
    # sum_k (k/p) Im(conj(E_k) P_k) is 0 for the full cubic: +3/4 on the w band from
    # the doubly conjugated group, -3/4 on the 3w band from the third harmonic. With
    # the third-harmonic product of the w band alone removed it is +3/4.
    p, chi3 = 20, 0.7
    tones = {p: 1.0 + 0j, 3 * p: 1j}
    # The kernel envelope holds the conjugate optics amplitude at offset k - m.
    envelope = np.zeros((3, n_to), dtype=complex)
    for k, amplitude in tones.items():
        envelope[0] += np.conj(amplitude) * _tone(k - carrier_bin, n_to)
    carrier = _tone(carrier_bin, n_to)

    def halves(polarisation):
        # A kernel bin j = k - m holds n_to (-1)^(k - m) conj(a) for the optics
        # amplitude a at bin k: a = (-1)^(k - m) conj(bin) / n_to.
        field_bins = np.fft.fft(envelope[0])
        polarisation_bins = np.fft.fft(polarisation[0])
        found = []
        for k in tones:
            j, sign = (k - carrier_bin) % n_to, (-1.0) ** (k - carrier_bin)
            field_k = sign * np.conj(field_bins[j]) / n_to
            polarisation_k = sign * np.conj(polarisation_bins[j]) / n_to
            found.append((k / p) * float(np.imag(np.conj(field_k) * polarisation_k)))
        return found

    polarisation = contract_cubic_envelope(chi3, envelope, carrier) / (EPS0 * chi3)
    # Premise: the amplitudes read back are the given ones.
    for k, amplitude in tones.items():
        j, sign = (k - carrier_bin) % n_to, (-1.0) ** (k - carrier_bin)
        read = sign * np.conj(np.fft.fft(envelope[0])[j]) / n_to
        assert abs(read - amplitude) <= 64 * EPS
    fundamental, harmonic = halves(polarisation)
    # Each half is a sum of a few O(1) products over n_to bins: 64 EPS absolute.
    assert abs(fundamental - 0.75) <= 64 * EPS
    assert abs(harmonic + 0.75) <= 64 * EPS
    assert abs(fundamental + harmonic) <= 64 * EPS
    first = np.conj(tones[p]) * _tone(p - carrier_bin, n_to)
    reduced = polarisation.copy()
    reduced[0] -= 0.25 * first**3 * carrier**2  # 1/4 (A1.A1) A1 c^2
    assert abs(sum(halves(reduced)) - 0.75) <= 64 * EPS


def test_envelope_cubic_without_harmonics_is_the_self_group():
    # SEP 8 Appendix C.1: with the harmonics off only the group at +w0 is formed,
    # 1/4 eps0 chi3 [(A.A) A* + 2 (A.A*) A], with no carrier factor; on [20, 90] the
    # dropped groups reach the band, so the switch changes the in-band result.
    low, high, carrier_bin, n_to, chi3 = 20, 90, 55, 512, 0.7
    rng = np.random.default_rng(83)
    _, envelope, carrier, _ = _kerr_oracle_case(rng, low, high, carrier_bin, n_to)
    without = contract_cubic_envelope(chi3, envelope, carrier, harmonics=False)
    square = np.sum(envelope * envelope, axis=0)
    norm = np.sum(np.abs(envelope) ** 2, axis=0)
    expected = 0.25 * EPS0 * chi3 * (square * np.conj(envelope) + 2 * norm * envelope)
    # |G_c| <= 3 n |A_c|; each side rounds the sums of three products, the products,
    # the factor and the scale, a few complex roundings each: gamma(16) of that
    # magnitude, elementwise (measured at most 5e-16 of it).
    magnitude = 0.25 * EPS0 * chi3 * 3 * norm * np.abs(envelope)
    assert_within(without, expected, gamma(16) * magnitude, elementwise=True)
    full = contract_cubic_envelope(chi3, envelope, carrier)
    on_band = (np.arange(low, high + 1) - carrier_bin) % n_to
    dropped = np.fft.fft(full - without, axis=-1)[:, on_band]
    whole = np.fft.fft(full, axis=-1)[:, on_band]
    assert np.linalg.norm(dropped) >= 1e-2 * np.linalg.norm(whole)


@pytest.mark.parametrize(("high", "vanishes"), [(119, True), (121, False)])
def test_envelope_cubic_harmonics_vanish_in_band_when_3l_exceeds_h(high, vanishes):
    # SEP 8 section 4.10: both carrier groups lie off the band [l, h] exactly when
    # 3l > h (third harmonic from 3l, doubly conjugated up to h - 2l); there the
    # switch changes nothing in band. One bin past, at h = 3l + 1, it does.
    low, carrier_bin, n_to, chi3 = 40, 79, 512, 0.7  # n_to > 3h - l
    rng = np.random.default_rng(89)
    _, envelope, carrier, _ = _kerr_oracle_case(rng, low, high, carrier_bin, n_to)
    on_band = (np.arange(low, high + 1) - carrier_bin) % n_to
    full = np.fft.fft(contract_cubic_envelope(chi3, envelope, carrier), axis=-1)
    without = np.fft.fft(
        contract_cubic_envelope(chi3, envelope, carrier, harmonics=False), axis=-1
    )
    largest = np.max(np.abs(full[:, on_band]))
    difference = np.max(np.abs(full[:, on_band] - without[:, on_band]))
    if vanishes:
        # The two results differ by the dropped groups, which leak into the band
        # only through rounding: eight FFT round trips of the ladder relative to the
        # largest in-band bin (measured 3e-16 of it).
        assert difference <= 8 * fft_bound(n_to) * largest
    else:
        # Measured 3.2e-3 of the largest bin; the bound above is 8e-12 of it.
        assert difference > 1e-4 * largest


@pytest.mark.parametrize("harmonics", [True, False])
def test_envelope_cubic_adds_into_out(harmonics):
    # SEP 8 sections 4.10 and 6.7: given `out`, the core adds the cubic into it in
    # place and returns it, as the real core does, so that a pass sums the quadratic
    # and Kerr polarisations in one array.
    rng = np.random.default_rng(97)
    n_to, chi3 = 32, 0.7
    envelope = rng.standard_normal((2, 3, n_to)) + 1j * rng.standard_normal(
        (2, 3, n_to)
    )
    carrier = _tone(7, n_to)
    prior = rng.standard_normal((2, 3, n_to)) + 1j * rng.standard_normal((2, 3, n_to))
    out = prior.copy()
    returned = contract_cubic_envelope(
        chi3, envelope, carrier, harmonics=harmonics, out=out
    )
    assert returned is out
    fresh = contract_cubic_envelope(chi3, envelope, carrier, harmonics=harmonics)
    # Structural: one addition of the same term per sample on either side.
    assert np.array_equal(out, prior + fresh)
    assert not np.array_equal(out, prior)
    # A batch of nodes is the nodes one at a time, to the products' rounding.
    for node in range(2):
        single = contract_cubic_envelope(
            chi3, envelope[node], carrier, harmonics=harmonics
        )
        assert_within(fresh[node], single, gamma(16))


def test_envelope_cubic_refuses_what_it_would_compute_wrongly():
    # An envelope of other than three components (a fourth row would be left
    # untouched) and an `out` of another dtype than complex128 (the addition would
    # round to it) are refused by name. An `out` that is the envelope itself, or that
    # holds the carrier, is exact: each row is read before it is written, the carrier
    # before any.
    rng = np.random.default_rng(99)
    n_to, chi3 = 32, 0.7
    envelope = rng.standard_normal((3, n_to)) + 1j * rng.standard_normal((3, n_to))
    carrier = _tone(7, n_to)
    # Past the type hook, so that the refusal is the core's own, as in production.
    core = unchecked(contract_cubic_envelope)
    for components in (2, 4):
        wrong = np.ones((components, n_to), dtype=complex)
        with pytest.raises(
            CrystalError, match=re.escape(f"got shape {(components, n_to)}")
        ):
            core(chi3, wrong, carrier)
    with pytest.raises(CrystalError, match="3 components on axis -2"):
        core(chi3, np.ones(n_to, dtype=complex), carrier)
    single = np.zeros((3, n_to), dtype=np.complex64)
    with pytest.raises(CrystalError, match="out must be complex128, got complex64"):
        contract_cubic_envelope(chi3, envelope, carrier, out=single)
    fresh = contract_cubic_envelope(chi3, envelope, carrier)
    aliased = envelope.copy()
    contract_cubic_envelope(chi3, aliased, carrier, out=aliased)
    assert np.array_equal(aliased, envelope + fresh)
    buffer = np.zeros((4, n_to), dtype=complex)
    buffer[3] = carrier
    prior = buffer[1:].copy()
    contract_cubic_envelope(chi3, envelope, buffer[3], out=buffer[1:])
    assert np.array_equal(buffer[1:], prior + fresh)


def test_envelope_cubic_refuses_an_out_over_the_envelopes_later_rows():
    # An `out` that overlaps the envelope other than as the same array can lie over a
    # later row of it, written before that row is read: refused by name. A
    # different view of the same elements in the same order is the same array, and
    # exact.
    rng = np.random.default_rng(103)
    n_to, chi3 = 32, 0.7
    buffer = rng.standard_normal((4, n_to)) + 1j * rng.standard_normal((4, n_to))
    carrier = _tone(7, n_to)
    envelope = buffer[1:]
    fresh = contract_cubic_envelope(chi3, envelope.copy(), carrier)
    # Premise: the overlap is real, and the core's term is not zero on the rows.
    assert np.shares_memory(buffer[:3], envelope)
    assert np.all(np.abs(fresh) > 0.0)
    before = buffer.copy()
    with pytest.raises(CrystalError, match="overlaps the envelope"):
        contract_cubic_envelope(chi3, envelope, carrier, out=buffer[:3])
    assert np.array_equal(buffer, before)
    view = envelope[...]
    assert view is not envelope
    contract_cubic_envelope(chi3, envelope, carrier, out=view)
    assert np.array_equal(buffer[1:], before[1:] + fresh)
    # Same first element and shape but other strides: other elements, refused. With
    # the envelope rows 0 to 2 of a buffer and out its rows 0, 2 and 4, the row of
    # out written second is the envelope's third row, before that row is read.
    rows = rng.standard_normal((6, n_to)) + 1j * rng.standard_normal((6, n_to))
    first_rows, every_second = rows[:3], rows[::2]
    assert first_rows.shape == every_second.shape
    assert first_rows.strides != every_second.strides
    start = first_rows.__array_interface__["data"][0]
    assert start == every_second.__array_interface__["data"][0]
    with pytest.raises(CrystalError, match="overlaps the envelope"):
        contract_cubic_envelope(chi3, first_rows, carrier, out=every_second)


def test_envelope_cubic_holds_two_rows_and_its_sums():
    # SEP 8 sections 4.10 and 6.8: added into `out`, the core holds two complex rows
    # of working space, s, 2n and s c^2 (9 reals per sample and node) and the carrier
    # squared and its conjugate (4 reals): 13 reals per sample for one node.
    rng = np.random.default_rng(101)
    n_to = 2**16
    envelope = rng.standard_normal((1, 3, n_to)) + 1j * rng.standard_normal(
        (1, 3, n_to)
    )
    carrier = _tone(9, n_to)
    out = np.zeros_like(envelope)
    contract_cubic_envelope(0.7, envelope, carrier, out=out)  # warm-up
    tracemalloc.start()
    try:
        contract_cubic_envelope(0.7, envelope, carrier, out=out)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    # Measured 128 KiB above 13 n_to reals, NumPy's casting buffers for the real
    # times complex products; 256 KiB of slack is a quarter of one more complex row
    # (1 MiB), which fails this.
    assert peak <= 13 * 8 * n_to + 256 * 1024
