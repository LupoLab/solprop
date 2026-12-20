# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The plane-wave analytic limits of second-order mixing and the Kerr term (SEP 8).

These closed forms are not part of the model: they are the references against which
its signs and constants are checked, and the reductions a reader can compare it with.

Conventions (SEP 8 sections 4.0 and 4.11). Subscripts label waves: 1 and 2 are the
inputs and 3 their sum, ``w_3 = w_1 + w_2``; for SHG wave 1 is the fundamental and
wave 2 the harmonic, ``w_2 = 2 w_1``; for OPA ``s``, ``i`` and ``p`` are signal, idler
and pump. All waves share one polarisation direction, and the field is

    E(z, t) = (1/2) sum_r [A_r(z) e^{i (k_r z - w_r t)} + c.c.],

with ``A_r`` the peak (phasor) amplitude in V/m, ``k_r = n_r w_r / c`` and
``dk = k_3 - k_1 - k_2`` (``k_2 - 2 k_1`` for SHG). The intensity of wave ``r`` is
``I_r = (1/2) eps0 c n_r |A_r|^2`` in W/m^2. The response is
``P = 2 eps0 d_eff E^2`` with real ``d_eff`` in m/V.

Derivation, re-done from the scalar equation of SEP 8 section 4.3,
``dE/dz = i (n w / c) E + i w / (2 eps0 c n) P`` for the phasors ``E = A e^{ikz}``
and ``P`` at ``w``, so that ``A' = i w / (2 eps0 c n) P e^{-ikz}``:

- *Sum frequency.* The coefficient of ``e^{-i w_3 t}`` in ``E^2`` is
  ``(1/4) 2 A_1 A_2 e^{i(k_1 + k_2) z}`` (two orderings), and a phasor is twice its
  coefficient, so ``P_3 = 2 eps0 d_eff A_1 A_2 e^{i(k_1 + k_2) z}`` and
  ``A_3' = i w_3 d_eff / (n_3 c) A_1 A_2 e^{-i dk z}``. Likewise
  ``P_1 = 2 eps0 d_eff A_3 A_2^* e^{i(k_3 - k_2) z}`` gives
  ``A_1' = i w_1 d_eff / (n_1 c) A_3 A_2^* e^{+i dk z}``, and wave 2 by symmetry.
- *SHG.* The coefficient of ``e^{-2 i w_1 t}`` is ``(1/4) A_1^2`` (one ordering), so
  ``P_2 = eps0 d_eff A_1^2`` and ``A_2' = i w_2 d_eff / (2 n_2 c) A_1^2 e^{-i dk z}``;
  the fundamental's ``P_1 = 2 eps0 d_eff A_2 A_1^*`` keeps both orderings.
- *Invariants.* ``I_r' = eps0 c n_r Re(A_r^* A_r')`` makes every term of
  ``I_r' / w_r`` equal to ``+- eps0 d_eff Im(A_1 A_2 A_3^* e^{-i dk z})``: the
  Manley-Rowe relations ``I_1'/w_1 = I_2'/w_2 = -I_3'/w_3``, and ``sum I_r`` constant.
- *sinc^2 law.* With ``A_1`` constant and ``A_2(0) = 0``,
  ``A_2(L) = i w_2 d_eff / (2 n_2 c) A_1^2 L e^{-i dk L/2} sinc(dk L / 2)``; with
  ``|A_1|^2 = 2 I_1 / (eps0 c n_1)`` this is
  ``I_2 = 2 w_1^2 d_eff^2 I_1^2 L^2 sinc^2(dk L / 2) / (n_1^2 n_2 eps0 c^3)``.
- *Parametric gain.* With ``A_s = B_s e^{i dk z / 2}`` and ``A_i = B_i e^{i dk z/2}``
  and a constant pump, ``(B_s, B_i^*)`` obey a linear system with constant
  coefficients whose eigenvalues ``+-g`` satisfy
  ``g^2 = w_s w_i d_eff^2 |A_p|^2 / (n_s n_i c^2) - dk^2 / 4``. A seeded signal
  without idler gains ``1 + Gamma^2 sinh^2(gL) / g^2`` with ``Gamma^2`` the first term:
  ``cosh^2(gL)`` at ``dk = 0``.
- *Cascading.* For large ``|dk|`` the driven harmonic is
  ``A_2 = -w_2 d_eff A_1^2 e^{-i dk z} / (2 n_2 c dk)``, and the fundamental's
  equation becomes ``A_1' = -i w_1 w_2 d_eff^2 |A_1|^2 A_1 / (2 n_1 n_2 c^2 dk)``:
  a phase rate of the sign of ``-dk``.
- *General coupling.* The equal-flux branch equation of SEP 8 section 4.4,
  ``a_3' = i k_z a_3 + i w_3 / (2 eps0 c) e_3 . P``, with
  ``P_i = 2 eps0 d_ijk e1_j e2_k a_1 a_2`` (two orderings), gives
  ``a_3' = i (w_3 / c) (sum_ijk d_ijk e3_i e1_j e2_k) a_1 a_2 e^{-i dk z}`` after the
  linear phases are removed; half of it for SHG. In an isotropic medium
  ``e_r = x / sqrt(n_r)`` and ``a_r = sqrt(n_r) A_r`` recover the first equation.

All six agree with SEP 8 section 4.11.

The isotropic Kerr term of SEP 8 section 4.10, ``P = eps0 chi3 (E.E) E`` on the real
three-component field, re-derived on one branch at ``q = 0``. The field is
``E = Re[e a e^{-i w t}]`` with ``e`` the branch's real equal-flux field and ``a`` its
amplitude, of axial flux ``I = (1/2) eps0 c |a|^2``:

- *Phasor.* With ``u = e a``, the part of ``(E.E) E`` at ``w`` has the phasor
  ``(1/4) [(u.u) u^* + 2 (u.u^*) u] = (3/4) |e|^2 |a|^2 a e``, ``e`` being real.
- *Phase rate.* The branch equation ``a' = i k_z a + i w / (2 eps0 c) e . P`` gives
  ``a' - i k_z a = i (3 w chi3 |e|^4 / (8 c)) |a|^2 a``, a phase advancing at
  ``(w / c) n_K I`` with the Kerr index ``n_K = 3 chi3 |e|^4 / (4 eps0 c)``.
- *Transverse field.* Where ``E`` is normal to ``k``, ``|e|^2 = 1 / n``, and ``n_K``
  is SEP 8 section 4.10's ``n2 = 3 chi3 / (4 eps0 c n^2)``. On an extraordinary branch
  ``E`` is tilted by the walk-off ``rho``: the flux is ``n |E|^2 cos^2 rho / (2 Z0)``,
  so ``|e|^2 = 1 / (n cos^2 rho)`` and ``n_K`` is ``n2`` over ``cos^4 rho``, ``n`` the
  branch's phase index.
- *Cross-phase.* A strong pump ``u_p = e_p a_p`` at ``w_p`` and a probe ``u = e a`` at
  another frequency ``w``: the part of ``(E.E) E`` at ``w`` linear in the probe has
  the phasor ``(1/2) [(u_p.u_p^*) u + (u_p.u) u_p^* + (u_p^*.u) u_p]``, so
  ``e . P = (eps0 chi3 / 2) |a_p|^2 a [|e_p|^2 |e|^2 + 2 (e_p.e)^2]`` and the probe's
  phase advances at ``w chi3 |a_p|^2 [|e_p|^2 |e|^2 + 2 (e_p.e)^2] / (4 c)``: twice
  the self-phase rate for one field, and a third of the parallel value for
  orthogonal fields (an ordinary and an extraordinary wave).

The self-phase and transverse-field forms agree with SEP 8 section 4.10; the
cross-phase rate is derived here.
"""

import cmath
import math

import numpy as np
from jaxtyping import Complex, Float

from solprop._validation import finite, finite_real, positive, real_finite, shape
from solprop.constants import EPS0, C
from solprop.crystal.tensor import expand_contracted
from solprop.exceptions import CrystalError

__all__ = [
    "branch_coupling",
    "cascading_phase_rate",
    "coupled_wave_derivative",
    "kerr_cross_phase_rate",
    "kerr_index",
    "kerr_index_transverse",
    "kerr_phase_rate",
    "opa_gain_coefficient",
    "shg_derivative",
    "shg_undepleted_intensity",
]

_FREQUENCY_ROUNDING = 4.0 * np.finfo(float).eps
"""Largest ``|w_3 - w_1 - w_2| / w_3`` accepted as ``w_3 = w_1 + w_2``.

The rounded sum of two positive frequencies is within half an ulp of exact; four
epsilons also accept a sum formed from wavelengths. A larger defect is another process.
"""


def _amplitudes(amplitudes: np.ndarray, count: int) -> np.ndarray:
    """Refuse amplitudes of the wrong shape or with a non-finite entry."""
    amplitudes = np.asarray(amplitudes, dtype=np.complex128)
    shape(amplitudes.shape, (count,), "amplitudes", CrystalError)
    if not np.all(np.isfinite(amplitudes)):
        msg = f"amplitudes must be finite, got {amplitudes!r}"
        raise CrystalError(msg)
    return amplitudes


def _non_negative(value: float, name: str) -> float:
    """Return a finite, non-negative number, or refuse it by name."""
    number = finite(value, name, CrystalError)
    if number < 0.0:
        msg = f"{name} must be non-negative, got {value!r}"
        raise CrystalError(msg)
    return number


def _finite_complex(value: complex, name: str) -> complex:
    """Return a finite complex number, or refuse it by name."""
    number = complex(value)
    if not cmath.isfinite(number):
        msg = f"{name} must be finite, got {value!r}"
        raise CrystalError(msg)
    return number


def coupled_wave_derivative(
    z: float,
    amplitudes: Complex[np.ndarray, "3"],
    *,
    omegas: tuple[float, float, float],
    indices: tuple[float, float, float],
    d_eff: float,
    mismatch: float,
) -> Complex[np.ndarray, "3"]:
    r"""Return ``dA_r/dz`` of the collinear sum-frequency coupled-wave equations.

    The three equations of SEP 8 section 4.11 (derived in the module docstring), for
    a transparent, lossless medium and ``w_3 = w_1 + w_2``:

    - ``A_1' = i w_1 d_eff / (n_1 c) A_3 A_2^* e^{+i dk z}``,
    - ``A_2' = i w_2 d_eff / (n_2 c) A_3 A_1^* e^{+i dk z}``,
    - ``A_3' = i w_3 d_eff / (n_3 c) A_1 A_2 e^{-i dk z}``.

    ``A_r`` is the peak amplitude of ``E = (1/2) (A_r e^{i(k_r z - w_r t)} + c.c.)``,
    and wave ``r`` carries ``I_r = (1/2) eps0 c n_r |A_r|^2``. The signature suits
    :func:`scipy.integrate.solve_ivp`.

    Parameters
    ----------
    z : float
        The position in m, finite.
    amplitudes : numpy.ndarray
        ``(A_1, A_2, A_3)`` in V/m, shape (3,), complex, finite.
    omegas : tuple of float
        ``(w_1, w_2, w_3)`` in rad/s, finite and positive, with ``w_3 = w_1 + w_2``
        to four machine epsilons of ``w_3``.
    indices : tuple of float
        ``(n_1, n_2, n_3)``, the refractive indices, finite and positive.
    d_eff : float
        The effective coefficient in m/V, finite (either sign).
    mismatch : float
        ``dk = k_3 - k_1 - k_2`` in rad/m, finite.

    Returns
    -------
    numpy.ndarray
        ``(A_1', A_2', A_3')`` in V/m^2, shape (3,), complex.

    Raises
    ------
    CrystalError
        If an argument is not finite, `omegas` or `indices` does not hold three
        values, a frequency or index is not positive, the frequencies do not add
        up, or `amplitudes` is not of shape (3,).

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.constants import C
    >>> from solprop.crystal import coupled_wave_derivative
    >>> omega = 2 * np.pi * C / 1e-6
    >>> rate = coupled_wave_derivative(
    ...     0.0, np.array([1e8, 1e8, 0.0], dtype=complex),
    ...     omegas=(omega, omega, 2 * omega), indices=(1.5, 1.5, 1.5),
    ...     d_eff=2e-12, mismatch=0.0)
    >>> f"{rate[2].imag:.4e}"  # w_3 d_eff A_1 A_2 / (n_3 c)
    '1.6755e+11'
    """
    z = finite(z, "z", CrystalError)
    for name, values in (("omegas", omegas), ("indices", indices)):
        if len(values) != 3:
            msg = f"{name} must hold three values, got {values!r}"
            raise CrystalError(msg)
    omega_1, omega_2, omega_3 = (
        positive(omega, f"omegas[{r}]", CrystalError) for r, omega in enumerate(omegas)
    )
    if abs(omega_3 - omega_1 - omega_2) > _FREQUENCY_ROUNDING * omega_3:
        msg = f"omegas must satisfy omega_3 = omega_1 + omega_2, got {omegas!r}"
        raise CrystalError(msg)
    n_1, n_2, n_3 = (
        positive(n, f"indices[{r}]", CrystalError) for r, n in enumerate(indices)
    )
    d_eff = finite(d_eff, "d_eff", CrystalError)
    mismatch = finite(mismatch, "mismatch", CrystalError)
    a_1, a_2, a_3 = _amplitudes(amplitudes, 3)
    phase = cmath.exp(1j * mismatch * z)
    return np.array(
        [
            1j * omega_1 * d_eff / (n_1 * C) * a_3 * np.conj(a_2) * phase,
            1j * omega_2 * d_eff / (n_2 * C) * a_3 * np.conj(a_1) * phase,
            1j * omega_3 * d_eff / (n_3 * C) * a_1 * a_2 * phase.conjugate(),
        ]
    )


def shg_derivative(
    z: float,
    amplitudes: Complex[np.ndarray, "2"],
    *,
    omega_1: float,
    n_1: float,
    n_2: float,
    d_eff: float,
    mismatch: float,
) -> Complex[np.ndarray, "2"]:
    r"""Return ``dA_r/dz`` of the second-harmonic coupled-wave pair.

    SEP 8 section 4.11, with ``w_2 = 2 w_1``: the harmonic's polarisation has one
    ordering of ``A_1 A_1``, hence the factor one half,

    - ``A_1' = i w_1 d_eff / (n_1 c) A_2 A_1^* e^{+i dk z}``,
    - ``A_2' = i w_2 d_eff / (2 n_2 c) A_1^2 e^{-i dk z}``.

    ``A_r`` is the peak amplitude of ``E = (1/2) (A_r e^{i(k_r z - w_r t)} + c.c.)``,
    and wave ``r`` carries ``I_r = (1/2) eps0 c n_r |A_r|^2``; ``I_1 + I_2`` is
    conserved.

    Parameters
    ----------
    z : float
        The position in m, finite.
    amplitudes : numpy.ndarray
        ``(A_1, A_2)``, fundamental and harmonic, in V/m, shape (2,), complex, finite.
    omega_1 : float
        The fundamental's angular frequency in rad/s, finite and positive.
    n_1, n_2 : float
        The refractive indices of the fundamental and the harmonic, finite and
        positive.
    d_eff : float
        The effective coefficient in m/V, finite (either sign).
    mismatch : float
        ``dk = k_2 - 2 k_1`` in rad/m, finite.

    Returns
    -------
    numpy.ndarray
        ``(A_1', A_2')`` in V/m^2, shape (2,), complex.

    Raises
    ------
    CrystalError
        If an argument is not finite, the frequency or an index is not positive, or
        `amplitudes` is not of shape (2,).

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.constants import C
    >>> from solprop.crystal import shg_derivative
    >>> omega = 2 * np.pi * C / 1e-6
    >>> rate = shg_derivative(
    ...     0.0, np.array([1e8, 0.0], dtype=complex), omega_1=omega, n_1=1.5,
    ...     n_2=1.5, d_eff=2e-12, mismatch=0.0)
    >>> f"{rate[1].imag:.4e}"  # w_2 d_eff A_1^2 / (2 n_2 c), half the SFG value
    '8.3776e+10'
    """
    z = finite(z, "z", CrystalError)
    omega_1 = positive(omega_1, "omega_1", CrystalError)
    n_1 = positive(n_1, "n_1", CrystalError)
    n_2 = positive(n_2, "n_2", CrystalError)
    d_eff = finite(d_eff, "d_eff", CrystalError)
    mismatch = finite(mismatch, "mismatch", CrystalError)
    a_1, a_2 = _amplitudes(amplitudes, 2)
    omega_2 = 2.0 * omega_1
    phase = cmath.exp(1j * mismatch * z)
    return np.array(
        [
            1j * omega_1 * d_eff / (n_1 * C) * a_2 * np.conj(a_1) * phase,
            1j * omega_2 * d_eff / (2.0 * n_2 * C) * a_1 * a_1 * phase.conjugate(),
        ]
    )


def shg_undepleted_intensity(
    *,
    omega_1: float,
    n_1: float,
    n_2: float,
    d_eff: float,
    intensity_1: float,
    length: float,
    mismatch: float,
) -> float:
    r"""Return the harmonic intensity of undepleted plane-wave SHG, the sinc^2 law.

    SEP 8 section 4.11:
    ``I_2(L) = 2 w_1^2 d_eff^2 I_1^2 L^2 sinc^2(dk L / 2) / (n_1^2 n_2 eps0 c^3)``,
    with ``sinc x = sin x / x``, a constant fundamental and no injected harmonic.
    Intensities are ``I_r = (1/2) eps0 c n_r |A_r|^2`` for the peak amplitude ``A_r``
    of ``E = (1/2) (A_r e^{i(k_r z - w_r t)} + c.c.)``. Valid while ``I_2 << I_1``;
    the relative error is of the order of the phase-matched conversion.

    Parameters
    ----------
    omega_1 : float
        The fundamental's angular frequency in rad/s, finite and positive.
    n_1, n_2 : float
        The refractive indices of the fundamental and the harmonic, finite and
        positive.
    d_eff : float
        The effective coefficient in m/V, finite.
    intensity_1 : float
        The fundamental's intensity in W/m^2, finite and non-negative.
    length : float
        The crystal length in m, finite and non-negative.
    mismatch : float
        ``dk = k_2 - 2 k_1`` in rad/m, finite.

    Returns
    -------
    float
        ``I_2(L)`` in W/m^2.

    Raises
    ------
    CrystalError
        If an argument is not finite, the frequency or an index is not positive, or
        the intensity or length is negative.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.constants import C
    >>> from solprop.crystal import shg_undepleted_intensity
    >>> peak = shg_undepleted_intensity(
    ...     omega_1=2 * np.pi * C / 1064e-9, n_1=1.65, n_2=1.67, d_eff=2e-12,
    ...     intensity_1=1e11, length=1e-3, mismatch=0.0)
    >>> f"{peak / 1e11:.3e}"  # the conversion, small enough for the law to hold
    '2.312e-03'
    """
    omega_1 = positive(omega_1, "omega_1", CrystalError)
    n_1 = positive(n_1, "n_1", CrystalError)
    n_2 = positive(n_2, "n_2", CrystalError)
    d_eff = finite(d_eff, "d_eff", CrystalError)
    intensity_1 = _non_negative(intensity_1, "intensity_1")
    length = _non_negative(length, "length")
    mismatch = finite(mismatch, "mismatch", CrystalError)
    # numpy's sinc is sin(pi x) / (pi x): its argument is dk L / (2 pi).
    sinc = float(np.sinc(mismatch * length / (2.0 * math.pi)))
    return (
        2.0
        * omega_1**2
        * d_eff**2
        / (n_1**2 * n_2 * EPS0 * C**3)
        * intensity_1**2
        * length**2
        * sinc**2
    )


def opa_gain_coefficient(
    *,
    omega_s: float,
    omega_i: float,
    n_s: float,
    n_i: float,
    d_eff: float,
    pump_amplitude: complex,
    mismatch: float,
) -> complex:
    r"""Return the field gain coefficient ``g`` of plane-wave parametric amplification.

    SEP 8 section 4.11, a constant pump:
    ``g^2 = w_s w_i d_eff^2 |A_p|^2 / (n_s n_i c^2) - dk^2 / 4``, and ``g`` is its
    principal square root, real and non-negative above threshold and ``i`` times a
    positive number below it (the signal then oscillates). A seeded signal without
    idler gains ``1 + Gamma^2 sinh^2(gL) / g^2``, ``Gamma^2`` the first term:
    ``cosh^2(gL)`` at ``dk = 0``. ``A_p`` is the peak amplitude of
    ``E = (1/2) (A_p e^{i(k_p z - w_p t)} + c.c.)``, of intensity
    ``(1/2) eps0 c n_p |A_p|^2``.

    Parameters
    ----------
    omega_s, omega_i : float
        The signal and idler angular frequencies in rad/s, finite and positive.
    n_s, n_i : float
        Their refractive indices, finite and positive.
    d_eff : float
        The effective coefficient in m/V, finite.
    pump_amplitude : complex
        ``A_p`` in V/m, finite; only its modulus enters.
    mismatch : float
        ``dk = k_p - k_s - k_i`` in rad/m, finite.

    Returns
    -------
    complex
        ``g`` in 1/m.

    Raises
    ------
    CrystalError
        If an argument is not finite, or a frequency or index is not positive.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.constants import C
    >>> from solprop.crystal import opa_gain_coefficient
    >>> parameters = dict(
    ...     omega_s=2 * np.pi * C / 1.5e-6, omega_i=2 * np.pi * C / 3e-6, n_s=1.6,
    ...     n_i=1.58, d_eff=2e-12, pump_amplitude=5e8)
    >>> g = opa_gain_coefficient(**parameters, mismatch=0.0)
    >>> f"{g.real:.2f} {g.imag:.1f}"
    '1862.88 0.0'
    >>> opa_gain_coefficient(**parameters, mismatch=1e4).real  # below threshold
    0.0
    """
    omega_s = positive(omega_s, "omega_s", CrystalError)
    omega_i = positive(omega_i, "omega_i", CrystalError)
    n_s = positive(n_s, "n_s", CrystalError)
    n_i = positive(n_i, "n_i", CrystalError)
    d_eff = finite(d_eff, "d_eff", CrystalError)
    pump = _finite_complex(pump_amplitude, "pump_amplitude")
    mismatch = finite(mismatch, "mismatch", CrystalError)
    squared = (
        omega_s * omega_i * d_eff**2 * abs(pump) ** 2 / (n_s * n_i * C**2)
        - mismatch**2 / 4.0
    )
    # A zero imaginary part of +0.0 puts the root of a negative g^2 on +i.
    return cmath.sqrt(complex(squared, 0.0))


def cascading_phase_rate(
    *,
    omega_1: float,
    n_1: float,
    n_2: float,
    d_eff: float,
    mismatch: float,
    amplitude_1: complex,
) -> float:
    r"""Return the cascaded phase rate of the fundamental in strongly mismatched SHG.

    SEP 8 section 4.11, with ``w_2 = 2 w_1``:
    ``-w_1 w_2 d_eff^2 |A_1|^2 / (2 n_1 n_2 c^2 dk)``, a Kerr-like phase per unit
    length, negative (self-defocusing) for ``dk > 0``. Valid for
    ``|dk| L >> 1`` and low conversion; the free harmonic adds a relative error of up
    to ``1 / (|dk| L)``. ``A_1`` is the peak amplitude of
    ``E = (1/2) (A_1 e^{i(k_1 z - w_1 t)} + c.c.)``, of intensity
    ``(1/2) eps0 c n_1 |A_1|^2``.

    Parameters
    ----------
    omega_1 : float
        The fundamental's angular frequency in rad/s, finite and positive.
    n_1, n_2 : float
        The refractive indices of the fundamental and the harmonic, finite and
        positive.
    d_eff : float
        The effective coefficient in m/V, finite.
    mismatch : float
        ``dk = k_2 - 2 k_1`` in rad/m, finite and nonzero.
    amplitude_1 : complex
        ``A_1`` in V/m, finite; only its modulus enters.

    Returns
    -------
    float
        The phase rate ``d arg(A_1) / dz`` in rad/m.

    Raises
    ------
    CrystalError
        If an argument is not finite, the frequency or an index is not positive, or
        `mismatch` is zero.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.constants import C
    >>> from solprop.crystal import cascading_phase_rate
    >>> rate = cascading_phase_rate(
    ...     omega_1=2 * np.pi * C / 1064e-9, n_1=1.65, n_2=1.67, d_eff=2e-12,
    ...     mismatch=2e5, amplitude_1=1e9)
    >>> f"{rate:.4f}"  # rad/m
    '-253.1081'
    """
    omega_1 = positive(omega_1, "omega_1", CrystalError)
    n_1 = positive(n_1, "n_1", CrystalError)
    n_2 = positive(n_2, "n_2", CrystalError)
    d_eff = finite(d_eff, "d_eff", CrystalError)
    mismatch = finite(mismatch, "mismatch", CrystalError)
    if mismatch == 0.0:
        msg = f"mismatch must be nonzero for a cascaded phase, got {mismatch!r}"
        raise CrystalError(msg)
    amplitude = _finite_complex(amplitude_1, "amplitude_1")
    omega_2 = 2.0 * omega_1
    return (
        -omega_1
        * omega_2
        * d_eff**2
        * abs(amplitude) ** 2
        / (2.0 * n_1 * n_2 * C**2 * mismatch)
    )


def branch_coupling(
    d_lab: Float[np.ndarray, "3 6"],
    *,
    e_3: Float[np.ndarray, "3"],
    e_1: Float[np.ndarray, "3"],
    e_2: Float[np.ndarray, "3"],
) -> float:
    r"""Return the coupling ``sum_ijk d_ijk e3_i e1_j e2_k`` of three branch fields.

    SEP 8 section 4.11, last display: for plane waves on given branches, with
    ``e_r`` the equal-flux branch field of wave ``r`` (the columns of
    :attr:`~solprop.crystal.branches.ForwardBranches.electric`) and ``a_r`` its branch
    amplitude with the linear phase removed,
    ``a_3' = i (w_3 / c) C a_1 a_2 e^{-i dk z}`` with ``C`` this coupling, and half
    of it for SHG, where waves 1 and 2 are one wave. A branch amplitude carries the
    flux ``(1/2) eps0 c |a_r|^2``; in an isotropic medium ``a_r = sqrt(n_r) A_r`` and
    ``C = d_eff / sqrt(n_1 n_2 n_3)``.

    The generated wave's field `e_3` takes the first index of ``d``, the index of
    the polarisation; the arguments are keyword-only because a wrong order goes
    unnoticed for a Kleinman-symmetric tensor. The same contraction also gives the
    drive of waves 1 and 2 (``A_1' ~ C a_3 a_2^*``) only because the model's tensor is
    Kleinman-symmetric (SEP 8 section 4.1); for any other tensor it gives wave 3's.

    Parameters
    ----------
    d_lab : numpy.ndarray
        The contracted tensor in the laboratory frame in m/V, shape (3, 6), columns
        in the order (xx, yy, zz, yz, xz, xy), finite.
    e_3, e_1, e_2 : numpy.ndarray
        The equal-flux branch fields of the generated wave and the two inputs,
        dimensionless, shape (3,), real, finite, in the frame of `d_lab`.

    Returns
    -------
    float
        The coupling in m/V.

    Raises
    ------
    CrystalError
        If an argument is complex, has the wrong shape or a non-finite entry.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.crystal import branch_coupling
    >>> d = np.zeros((3, 6))
    >>> d[0, 0] = 2e-12  # d_xxx
    >>> e = np.array([1.0, 0.0, 0.0]) / np.sqrt(1.5)  # x in an index of 1.5
    >>> f"{branch_coupling(d, e_3=e, e_1=e, e_2=e):.4e}"  # d_xxx / 1.5^(3/2)
    '1.0887e-12'
    """
    d3 = expand_contracted(real_finite(d_lab, "d_lab", CrystalError, expected=(3, 6)))
    # The equal-flux maps are real (SEP 8 section 4.4); a complex vector is a
    # caller's error, not something to truncate to its real part.
    fields = [
        real_finite(given, name, CrystalError, expected=(3,))
        for name, given in (("e_3", e_3), ("e_1", e_1), ("e_2", e_2))
    ]
    return float(np.einsum("ijk,i,j,k->", d3, *fields))


def kerr_index(chi3: float, *, field: Float[np.ndarray, "3"]) -> float:
    r"""Return the Kerr index the isotropic Kerr term applies to one branch, m^2/W.

    SEP 8 section 4.10, derived in the module docstring: ``3 chi3 |e|^4 / (4 eps0 c)``
    for the real equal-flux three-component field ``e`` of a branch at ``q = 0`` (a
    column of :attr:`~solprop.crystal.branches.ForwardBranches.electric`), so that a
    wave of axial flux ``I = (1/2) eps0 c |a|^2`` sees the index change ``n_K I``
    (:func:`kerr_phase_rate`). Where ``e`` is normal to the wave vector it equals
    :func:`kerr_index_transverse` at the branch's phase index; on an extraordinary
    branch, whose field is tilted by the walk-off angle ``rho``, it is larger by
    ``1 / cos^4 rho``.

    Parameters
    ----------
    chi3 : float
        The Kerr coefficient of ``P = eps0 chi3 (E.E) E`` in m^2/V^2, finite and
        real (either sign).
    field : numpy.ndarray
        The branch's equal-flux field ``e``, dimensionless, shape (3,), real, finite.

    Returns
    -------
    float
        The Kerr index in m^2/W.

    Raises
    ------
    CrystalError
        If `chi3` is not a finite real number, or `field` is complex, of another
        shape or has a non-finite entry.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.crystal import kerr_index
    >>> e = np.array([0.0, 1.0, 0.0]) / np.sqrt(1.5)  # y in an index of 1.5
    >>> f"{kerr_index(1e-21, field=e):.4e}"  # 3 chi3 / (4 eps0 c 1.5^2)
    '1.2558e-19'
    """
    return _kerr_index(
        finite_real(chi3, "chi3", CrystalError),
        real_finite(field, "field", CrystalError, expected=(3,)),
    )


def _kerr_index(chi3: float, e: np.ndarray) -> float:
    """``3 chi3 |e|^4 / (4 eps0 c)`` of validated arguments, m^2/W."""
    squared = float(e @ e)
    return 3.0 * chi3 * squared**2 / (4.0 * EPS0 * C)


def kerr_index_transverse(chi3: float, *, index: float) -> float:
    r"""Return ``n2 = 3 chi3 / (4 eps0 c n^2)``, the Kerr index of a transverse field.

    SEP 8 section 4.10: the self-phase index change ``n2 I`` of a linearly polarised
    wave of index ``n`` whose field is normal to its wave vector, ``I`` its intensity.
    It is :func:`kerr_index` of such a wave's equal-flux field, of squared length
    ``1 / n``; an extraordinary branch's is larger by ``1 / cos^4 rho``.

    Parameters
    ----------
    chi3 : float
        The Kerr coefficient of ``P = eps0 chi3 (E.E) E`` in m^2/V^2, finite and
        real (either sign).
    index : float
        The wave's phase index, finite and positive.

    Returns
    -------
    float
        ``n2`` in m^2/W.

    Raises
    ------
    CrystalError
        If `chi3` is not a finite real number or `index` is not finite and positive.

    Examples
    --------
    >>> from solprop.crystal import kerr_index_transverse
    >>> f"{kerr_index_transverse(1e-21, index=1.5):.4e}"
    '1.2558e-19'
    """
    chi3 = finite_real(chi3, "chi3", CrystalError)
    index = positive(index, "index", CrystalError)
    return 3.0 * chi3 / (4.0 * EPS0 * C * index**2)


def kerr_phase_rate(
    chi3: float,
    *,
    field: Float[np.ndarray, "3"],
    intensity: float,
    omega: float,
) -> float:
    r"""Return the self-phase rate of one branch under the isotropic Kerr term, rad/m.

    SEP 8 section 4.10, derived in the module docstring: ``(w / c) n_K I`` with
    ``n_K`` = :func:`kerr_index` of the branch's equal-flux field ``e`` and ``I`` the
    axial flux ``(1/2) eps0 c |a|^2`` of the branch amplitude ``a``, not
    ``(1/2) eps0 c n |E|^2``. Equivalently ``3 w chi3 |e|^4 |a|^2 / (8 c)``. In the
    optics convention the phase of ``a`` advances at this rate for ``chi3 > 0``. A
    narrowband limit: a pulse's envelope adds self-steepening of relative order
    ``1 / (w tau)``.

    Parameters
    ----------
    chi3 : float
        The Kerr coefficient of ``P = eps0 chi3 (E.E) E`` in m^2/V^2, finite and
        real (either sign).
    field : numpy.ndarray
        The branch's equal-flux field ``e``, dimensionless, shape (3,), real, finite.
    intensity : float
        The axial flux ``I`` in W/m^2, finite and non-negative.
    omega : float
        The wave's angular frequency in rad/s, finite and positive.

    Returns
    -------
    float
        The phase rate ``d arg(a) / dz`` beyond the linear ``k_z``, in rad/m.

    Raises
    ------
    CrystalError
        If `chi3` is not a finite real number, `field` is complex, of another shape
        or has a non-finite entry, `intensity` is negative or not finite, or `omega`
        is not finite and positive.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.constants import C
    >>> from solprop.crystal import kerr_phase_rate
    >>> e = np.array([0.0, 1.0, 0.0]) / np.sqrt(1.5)
    >>> rate = kerr_phase_rate(
    ...     1e-21, field=e, intensity=1e15, omega=2 * np.pi * C / 1030e-9)
    >>> f"{rate:.4f}"  # rad/m at 1e15 W/m^2 (100 GW/cm^2)
    '766.0409'
    """
    chi3 = finite_real(chi3, "chi3", CrystalError)
    e = real_finite(field, "field", CrystalError, expected=(3,))
    intensity = _non_negative(intensity, "intensity")
    omega = positive(omega, "omega", CrystalError)
    return omega / C * _kerr_index(chi3, e) * intensity


def kerr_cross_phase_rate(
    chi3: float,
    *,
    field: Float[np.ndarray, "3"],
    pump_field: Float[np.ndarray, "3"],
    pump_intensity: float,
    omega: float,
) -> float:
    r"""Return the cross-phase rate of a weak wave under a strong one, rad/m.

    SEP 8 section 4.10's isotropic Kerr term, derived in the module docstring: a probe
    on a branch of equal-flux field ``e`` at ``w``, beside a pump of field ``e_p`` and
    axial flux ``I_p = (1/2) eps0 c |a_p|^2`` at another frequency, advances in phase
    (optics convention, ``chi3 > 0``) at
    ``w chi3 |a_p|^2 [|e_p|^2 |e|^2 + 2 (e_p . e)^2] / (4 c)``. For one field this is
    twice :func:`kerr_phase_rate`; for orthogonal fields (an ordinary wave and an
    extraordinary one at ``q = 0``) the bracket is ``|e_p|^2 |e|^2``, a third of the
    parallel value. Valid where no other product of the three fields lands on the
    probe: not at ``w = w_p``, nor where ``w = 3 w_p`` or ``w_p = 3 w`` (third-harmonic
    coupling). A narrowband limit, as :func:`kerr_phase_rate`.

    Parameters
    ----------
    chi3 : float
        The Kerr coefficient of ``P = eps0 chi3 (E.E) E`` in m^2/V^2, finite and
        real (either sign).
    field, pump_field : numpy.ndarray
        The probe's and the pump's equal-flux branch fields ``e`` and ``e_p``,
        dimensionless, shape (3,), real, finite.
    pump_intensity : float
        The pump's axial flux ``I_p`` in W/m^2, finite and non-negative.
    omega : float
        The probe's angular frequency in rad/s, finite and positive.

    Returns
    -------
    float
        The probe's phase rate ``d arg(a) / dz`` beyond the linear ``k_z``, in rad/m.

    Raises
    ------
    CrystalError
        If `chi3` is not a finite real number, a field is complex, of another shape or
        has a non-finite entry, `pump_intensity` is negative or not finite, or `omega`
        is not finite and positive.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.constants import C
    >>> from solprop.crystal import kerr_cross_phase_rate, kerr_phase_rate
    >>> e = np.array([0.0, 1.0, 0.0]) / np.sqrt(1.5)
    >>> omega = 2 * np.pi * C / 1030e-9
    >>> cross = kerr_cross_phase_rate(
    ...     1e-21, field=e, pump_field=e, pump_intensity=1e15, omega=omega)
    >>> own = kerr_phase_rate(1e-21, field=e, intensity=1e15, omega=omega)
    >>> f"{cross:.4f}", f"{cross / own:.1f}"  # rad/m; twice self-phase
    ('1532.0818', '2.0')
    >>> x = np.array([1.0, 0.0, 0.0]) / np.sqrt(1.5)  # orthogonal: a third of it
    >>> orthogonal = kerr_cross_phase_rate(
    ...     1e-21, field=e, pump_field=x, pump_intensity=1e15, omega=omega)
    >>> f"{orthogonal / cross:.4f}"
    '0.3333'
    """
    chi3 = finite_real(chi3, "chi3", CrystalError)
    e = real_finite(field, "field", CrystalError, expected=(3,))
    e_p = real_finite(pump_field, "pump_field", CrystalError, expected=(3,))
    intensity = _non_negative(pump_intensity, "pump_intensity")
    omega = positive(omega, "omega", CrystalError)
    bracket = float((e_p @ e_p) * (e @ e) + 2.0 * (e_p @ e) ** 2)
    # |a_p|^2 = 2 I_p / (eps0 c).
    return omega * chi3 * bracket * intensity / (2.0 * EPS0 * C**2)
