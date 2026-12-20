# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The instantaneous quadratic and isotropic Kerr polarisations of a real field.

SEP 8 sections 4.1 and 4.10, evaluated on the three-component physical field ``E(t)``
in V/m, sample by sample:

- :func:`quadratic_polarisation`, ``P_i = 2 eps0 d_ijk E_j E_k``, from the contracted
  tensor of :mod:`solprop.crystal.tensor`;
- :func:`contract_quadratic`, its unchecked core, with the components on axis -2 and
  time last, the layout a propagation route's node chunks hold;
- :func:`kerr_polarisation`, ``P = eps0 chi3 (E.E) E``, the isotropic approximation to
  a crystal's third-order response;
- :func:`contract_cubic`, its unchecked core, in the quadratic core's layout, which
  can add into a given polarisation.

Both are the gradients of an energy density when the response conserves energy:
``V3 = (2/3) eps0 d_ijk E_i E_j E_k`` for a fully symmetric ``d`` and
``V4 = (1/4) eps0 chi3 (E.E)^2`` always. The tensor and the field must be in the same
frame; :func:`solprop.crystal.tensor.rotate_tensor` carries a tensor between frames.

On an envelope grid the real field is not sampled; SEP 8 section 4.9 evaluates its
response through the complex envelope instead:

- :func:`contract_quadratic_envelope`, the envelope of the quadratic polarisation
  from the envelope of the field and the carrier, unchecked, in the real core's layout;
- :func:`contract_cubic_envelope`, the envelope of the isotropic Kerr polarisation
  (SEP 8 section 4.10 and Appendix C), unchecked, which adds into a given array as
  :func:`contract_cubic` does.
"""

import numpy as np
from jaxtyping import Complex, Float

from solprop._validation import finite_real, real_array, real_finite
from solprop.constants import EPS0
from solprop.exceptions import CrystalError

__all__ = [
    "contract_cubic",
    "contract_cubic_envelope",
    "contract_quadratic",
    "contract_quadratic_envelope",
    "kerr_polarisation",
    "quadratic_polarisation",
]


def _checked_field(field: np.ndarray) -> np.ndarray:
    """Refuse a field that is complex, not three-component or with a non-finite sample.

    A complex field is refused, not truncated: these are polarisations of the real
    field ``E(t)``, not of a phasor or an envelope.
    """
    field = real_array(field, "field", CrystalError)
    if field.ndim == 0 or field.shape[-1] != 3:
        msg = f"field must have 3 components on its last axis, got shape {field.shape}"
        raise CrystalError(msg)
    return real_finite(field, "field", CrystalError)


def quadratic_polarisation(
    d: Float[np.ndarray, "3 6"], field: Float[np.ndarray, "... 3"]
) -> Float[np.ndarray, "... 3"]:
    """Return the second-order polarisation ``2 eps0 d_ijk E_j E_k`` of a real field.

    In contracted form, ``P = 2 eps0 d (Ex^2, Ey^2, Ez^2, 2EyEz, 2ExEz, 2ExEy)^T``: the
    factor of two on a mixed product counts the two orderings of its pair, and is
    separate from the factor ``chi2 = 2 d`` (SEP 8 section 4.1). For a field of two
    tones ``E = (A1 e^{-i w1 t} + A2 e^{-i w2 t} + c.c.) / 2`` the phasor of ``P`` is
    ``2 eps0 d_ijk A1_j A2_k`` at ``w1 + w2`` and ``eps0 d_ijk A1_j A1_k`` at ``2 w1``.

    Parameters
    ----------
    d : numpy.ndarray
        The contracted tensor in m/V (a published value in pm/V times 1e-12), shape
        (3, 6), columns in the order (xx, yy, zz, yz, xz, xy), finite, in the frame of
        `field`.
    field : numpy.ndarray
        The real electric field in V/m, shape (..., 3): any leading axes, the
        Cartesian components (x, y, z) last; finite.

    Returns
    -------
    numpy.ndarray
        The polarisation in C/m^2, shape (..., 3), in the frame of `field`.

    Raises
    ------
    CrystalError
        If `d` is not of shape (3, 6), `field` has no last axis of length 3, or either
        is complex or has a non-finite entry.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.nonlinear.quadratic import quadratic_polarisation
    >>> d = np.zeros((3, 6))
    >>> d[2, 5] = 1e-12  # d_zxy = d36, as in KDP
    >>> p = quadratic_polarisation(d, np.array([1e9, 1e9, 0.0]))
    >>> f"{p[2]:.4e}"  # 2 eps0 d36 (2 Ex Ey)
    '3.5417e-05'
    """
    d = real_finite(d, "d", CrystalError, expected=(3, 6))
    field = _checked_field(field)
    # A single sample, shape (3,), gains a leading axis for the move and loses it after.
    batched = np.atleast_2d(field)
    polarisation = np.moveaxis(
        contract_quadratic(d, np.moveaxis(batched, -1, -2)), -2, -1
    )
    # The moved axes leave a strided view; callers have always had a C-ordered array.
    return np.ascontiguousarray(polarisation).reshape(field.shape)


def contract_quadratic(
    d: Float[np.ndarray, "3 6"], field: Float[np.ndarray, "*batch 3 n_t"]
) -> Float[np.ndarray, "*batch 3 n_t"]:
    """Return ``2 eps0 d (Ex^2, Ey^2, Ez^2, 2EyEz, 2ExEz, 2ExEy)^T``, unchecked.

    The core of :func:`quadratic_polarisation` with the components on axis -2 and the
    samples last, so that a node chunk of shape ``(n_nodes, 3, n_t)`` contracts with no
    transposed copy. It validates nothing: a caller in a stage loop has validated `d`
    and builds `field` itself, and a check per evaluation would cost a pass over the
    fine grid. A complex field raises NumPy's casting error, from the real buffer of
    the products; a non-finite one is not refused.

    Beside `field` it allocates the six products and the polarisation, nine reals per
    sample of ``n_t`` and no more: for a field of shape (1, 3, 2**16) the measured
    peak above the input is 9 * 8 * 2**16 bytes (4.5 MiB) plus under 2 KiB.

    Parameters
    ----------
    d : numpy.ndarray
        The contracted tensor in m/V, shape (3, 6), columns in the order
        (xx, yy, zz, yz, xz, xy), in the frame of `field`.
    field : numpy.ndarray
        The real electric field in V/m, shape (..., 3, n_t): any leading axes, the
        Cartesian components (x, y, z) on axis -2, the samples last.

    Returns
    -------
    numpy.ndarray
        The polarisation in C/m^2, shape (..., 3, n_t), in the frame of `field`.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.nonlinear.quadratic import contract_quadratic
    >>> d = np.zeros((3, 6))
    >>> d[2, 5] = 1e-12  # d_zxy = d36, as in KDP
    >>> field = np.array([[1e9, 2e9], [1e9, 1e9], [0.0, 0.0]])  # (3, n_t = 2)
    >>> p = contract_quadratic(d, field)
    >>> [f"{v:.4e}" for v in p[2]]  # 2 eps0 d36 (2 Ex Ey) at each sample
    ['3.5417e-05', '7.0834e-05']
    """
    x, y, z = field[..., 0, :], field[..., 1, :], field[..., 2, :]
    # The six products are written into one buffer and the output is scaled in place,
    # so the call holds only the products and the polarisation beside the field. The
    # factors of two are exact, so their order does not change a bit of the result.
    products = np.empty((*field.shape[:-2], 6, field.shape[-1]))
    np.multiply(x, x, out=products[..., 0, :])
    np.multiply(y, y, out=products[..., 1, :])
    np.multiply(z, z, out=products[..., 2, :])
    for row, (first, second) in enumerate(((y, z), (x, z), (x, y)), start=3):
        np.multiply(first, second, out=products[..., row, :])
        products[..., row, :] *= 2.0
    polarisation = np.einsum("ij,...jt->...it", d, products)
    polarisation *= 2.0 * EPS0
    return polarisation


def contract_quadratic_envelope(
    d: Float[np.ndarray, "3 6"],
    envelope: Complex[np.ndarray, "*batch 3 n_to"],
    carrier: Complex[np.ndarray, " n_to"],
    out: Complex[np.ndarray, "*batch 3 n_to"] | None = None,
) -> Complex[np.ndarray, "*batch 3 n_to"]:
    """Return the envelope of ``2 eps0 d:EE`` from the envelope of ``E``, unchecked.

    SEP 8 section 4.9 in the FFT convention of the kernel, where the real field is
    ``E = Re(A c)`` with the carrier ``c = exp(+i w0 t)`` and the envelope of the
    polarisation is ``P_A = 2 Pi_+[P(E)] c*``. Expanding ``E_j E_k`` gives

    ``P_A = 0.5 Q(A, A) c + Q_s(A, A*) c*``,

    with ``Q(X, Y) = 2 eps0 d (X_x Y_x, X_y Y_y, X_z Y_z, 2 X_y Y_z, 2 X_x Y_z,
    2 X_x Y_y)^T`` as in :func:`contract_quadratic`, and ``Q_s(A, A*)`` the same with
    the real products ``(|A_x|^2, |A_y|^2, |A_z|^2, 2 Re(A_y A_z*), 2 Re(A_x A_z*),
    2 Re(A_x A_y*))``. The first term is the sum frequency, the second the difference
    frequency (optical rectification included). The doubly conjugated term
    ``0.5 Q(A*, A*) c*^3`` lies at strictly negative frequencies for a band above zero
    and is not formed; the projection ``Pi_+`` on the rest is the caller's. In the
    optics convention of the SEP, whose envelope is the conjugate of this one, the two
    carrier factors are ``exp(-i w0 t)`` and ``exp(+i w0 t)``.

    Like :func:`contract_quadratic` it validates nothing of its inputs' values: a
    caller in a stage loop has validated `d` and builds `envelope` and `carrier`
    itself, and a non-finite sample is not refused. It refuses only an `out` that it
    would fill wrongly without a word: one of another dtype than complex128, which the
    contraction would round to it, and one that shares memory with `envelope` or
    `carrier`, which the sum-frequency term overwrites before the difference-frequency
    term reads them. The two :func:`numpy.shares_memory` checks cost about 0.2 us a
    call, against milliseconds for the contraction of a chunk of nodes.

    Beside its arguments it allocates the six complex products and the three real
    difference-frequency sums, 15 reals per sample of ``n_to`` and node, one complex
    row of temporaries at a time and the scaled carrier, and the polarisation (6 reals
    per sample and node) unless `out` is given: for an envelope of shape
    (1, 3, 2**16) the measured peak is 19 reals per sample plus 130 KiB of the
    contraction's buffers with `out`, 25 reals per sample without.

    Parameters
    ----------
    d : numpy.ndarray
        The contracted tensor in m/V, shape (3, 6), columns in the order
        (xx, yy, zz, yz, xz, xy), in the frame of `envelope`.
    envelope : numpy.ndarray
        The complex envelope ``A`` of the electric field in V/m, shape (..., 3, n_to):
        any leading axes, the Cartesian components (x, y, z) on axis -2, the samples
        of the fine time grid last.
    carrier : numpy.ndarray
        ``exp(+i w0 t)`` on the same samples, shape (n_to,).
    out : numpy.ndarray or None, optional
        A complex128 array of the shape of `envelope` that the polarisation is
        written into, overwriting what it held, sharing no memory with `envelope` or
        `carrier`; ``None`` for a new array.

    Returns
    -------
    numpy.ndarray
        The envelope of the polarisation in C/m^2, shape (..., 3, n_to), in the frame
        of `envelope`: `out` when given.

    Raises
    ------
    CrystalError
        If `out` is not complex128, or shares memory with `envelope` or `carrier`.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.nonlinear.quadratic import contract_quadratic_envelope
    >>> d = np.zeros((3, 6))
    >>> d[2, 5] = 1e-12  # d_zxy = d36, as in KDP
    >>> envelope = np.array([[1e9 + 0j], [1e9 + 0j], [0j]])  # (3, n_to = 1)
    >>> p = contract_quadratic_envelope(d, envelope, np.ones(1, dtype=complex))
    >>> f"{p[2, 0].real:.4e}"  # eps0 d36 (2 Ax Ay) + 2 eps0 d36 (2 Re(Ax Ay*)), c = 1
    '5.3125e-05'
    """
    if out is not None:
        _refuse_out(out, "contract_quadratic_envelope")
        for name, read in (("envelope", envelope), ("carrier", carrier)):
            if np.shares_memory(out, read):
                msg = (
                    f"contract_quadratic_envelope's out shares memory with its {name}, "
                    "which the sum-frequency term overwrites before the "
                    "difference-frequency term reads it: give a separate array"
                )
                raise CrystalError(msg)
    x, y, z = envelope[..., 0, :], envelope[..., 1, :], envelope[..., 2, :]
    pairs = ((y, z), (x, z), (x, y))
    products = np.empty((*envelope.shape[:-2], 6, envelope.shape[-1]), dtype=complex)
    # Sum frequency: 0.5 Q(A, A) c = eps0 d (Voigt products of A with itself) c.
    for row, component in enumerate((x, y, z)):
        np.multiply(component, component, out=products[..., row, :])
    for row, (first, second) in enumerate(pairs, start=3):
        np.multiply(first, second, out=products[..., row, :])
        products[..., row, :] *= 2.0
    if out is None:
        out = np.empty(envelope.shape, dtype=complex)
    # A matrix product over the six Voigt rows: NumPy's einsum takes a slow path for
    # complex operands, about 20 times the time of this for the same sums.
    np.matmul(d, products, out=out)
    out *= EPS0 * carrier
    # Difference frequency: Q_s(A, A*) c* = 2 eps0 d (real Voigt products) c*. Only
    # the real parts enter: Re(A_j A_k*) is the symmetrised (A_j A_k* + A_j* A_k)/2.
    for row, component in enumerate((x, y, z)):
        np.multiply(component, np.conj(component), out=products[..., row, :])
    for row, (first, second) in enumerate(pairs, start=3):
        np.multiply(first, np.conj(second), out=products[..., row, :])
        products[..., row, :] *= 2.0
    difference = np.einsum("ij,...jt->...it", d, np.real(products))
    scaled_carrier = 2.0 * EPS0 * np.conj(carrier)
    for component in range(3):
        out[..., component, :] += difference[..., component, :] * scaled_carrier
    return out


def contract_cubic(
    chi3: float,
    field: Float[np.ndarray, "*batch 3 n_t"],
    out: Float[np.ndarray, "*batch 3 n_t"] | None = None,
) -> Float[np.ndarray, "*batch 3 n_t"]:
    """Return ``eps0 chi3 (E.E) E``, unchecked, or add it into `out`.

    The core of :func:`kerr_polarisation` in the layout of :func:`contract_quadratic`:
    the components on axis -2 and the samples last. It validates nothing, for the
    reason the quadratic core does not; a caller in a stage loop has validated
    `chi3`. Given `out`, it adds the cubic into it in place and returns it, so that a
    pass can sum the quadratic and the Kerr polarisations in one array (SEP 8
    section 6.7, step 3).

    Beside `field` and `out` it allocates ``E.E`` and one product, two reals per
    sample of ``n_t``; without `out`, the returned array as well.

    Parameters
    ----------
    chi3 : float
        The third-order susceptibility in m^2/V^2, finite (any sign).
    field : numpy.ndarray
        The real electric field in V/m, shape (..., 3, n_t): any leading axes, the
        Cartesian components (x, y, z) on axis -2, the samples last.
    out : numpy.ndarray or None, optional
        A float64 array of the shape of `field` into which the polarisation is added;
        ``None`` for a new array.

    Returns
    -------
    numpy.ndarray
        The polarisation in C/m^2, shape (..., 3, n_t): `out` when given, holding its
        former values plus the cubic.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.nonlinear.quadratic import contract_cubic
    >>> field = np.array([[0.0, 1e10], [0.0, 0.0], [1e10, 0.0]])  # (3, n_t = 2)
    >>> p = contract_cubic(1e-22, field)
    >>> [f"{v:.4e}" for v in (p[2, 0], p[0, 1])]  # eps0 chi3 E^3 at each sample
    ['8.8542e-04', '8.8542e-04']
    >>> out = np.ones((3, 2))
    >>> contract_cubic(1e-22, field, out=out) is out
    True
    """
    # The order of the roundings is that of `kerr_polarisation`: E.E summed x, y, z,
    # scaled by eps0 chi3, times each component.
    squared = np.multiply(field[..., 0, :], field[..., 0, :])
    product = np.empty_like(squared)
    for component in (1, 2):
        np.multiply(field[..., component, :], field[..., component, :], out=product)
        squared += product
    squared *= EPS0 * chi3
    if out is None:
        return np.multiply(squared[..., None, :], field)
    for component in range(3):
        np.multiply(squared, field[..., component, :], out=product)
        out[..., component, :] += product
    return out


def contract_cubic_envelope(
    chi3: float,
    envelope: Complex[np.ndarray, "*batch 3 n_to"],
    carrier: Complex[np.ndarray, " n_to"],
    *,
    harmonics: bool = True,
    out: Complex[np.ndarray, "*batch 3 n_to"] | None = None,
) -> Complex[np.ndarray, "*batch 3 n_to"]:
    """Return the envelope of ``eps0 chi3 (E.E) E`` from that of ``E``, or add it.

    SEP 8 section 4.10 and Appendix C in the FFT convention of the kernel, where the
    real field is ``E = Re(A c)`` with the carrier ``c = exp(+i w0 t)`` and the
    envelope of the polarisation is ``P_A = 2 Pi_+[P(E)] c*``. With ``s = A.A`` and
    ``n = A.A*`` (real), ``E.E = (s c^2 + 2 n + s* c*^2) / 4``, and multiplying by
    ``E = (A c + A* c*) / 2`` gives

    ``(E.E) E = [s A c^3 + G c + conj(G) c* + s* A* c*^3] / 8``,
    ``G = s A* + 2 n A``,

    so that

    ``P_A = eps0 chi3 / 4 [ s A c^2 + G + conj(G) c*^2 ]``.

    The three groups are the third harmonic, the self and cross group at the carrier,
    and the doubly conjugated group ``conj(G) c*^2 = (s* A + 2 n A*) c*^2``: for one
    component it is ``(3/4) eps0 chi3 |A|^2 A* c*^2`` as a whole, the half of the
    exchange with the third harmonic that the energy identity needs (Appendix C.2).
    The fourth group ``s* A* c*^4`` lies at strictly negative frequencies for a band
    above zero and is not formed; the projection ``Pi_+`` on the rest is the
    caller's. In the optics convention of the SEP, whose envelope is the conjugate of
    this one, the carrier factors are ``exp(-2i w0 t)`` and ``exp(+2i w0 t)``.

    With `harmonics` false only the self group ``eps0 chi3 / 4 G`` is formed. That
    is exact in band only when both carrier groups lie off it, which on a band of
    absolute bins ``[l, h]`` holds exactly when ``3 l > h`` (third harmonic from
    ``3 l``, doubly conjugated group up to ``h - 2 l``); SEP 8 section 4.10 evaluates
    the full cubic otherwise.

    Like :func:`contract_cubic` it validates nothing of its inputs' values, and given
    `out` it adds the polarisation into it in place and returns it, so that a pass can
    add the Kerr term to the quadratic polarisation in one array (SEP 8 section 6.7,
    step 3). It refuses only what it would compute wrongly without a word: an
    envelope whose component axis is not of length 3 (a fourth row would be left
    untouched) and an `out` of another dtype than complex128 (the addition would
    round to it), and an `out` that overlaps `envelope` other than as the same array
    (a row of `out` can lie over a later row of the envelope, written before that
    row is read). An `out`
    that is `envelope` itself, or shares memory with `carrier`, is exact: every row of
    the envelope is read before the same row of `out` is written, and the carrier is
    read before any.

    Beside its arguments it allocates, per sample of ``n_to`` and node, two complex
    rows of working space and ``s`` and ``2 n`` (7 reals), with the harmonics ``s c^2``
    as well (2 reals), and once the carrier squared and its conjugate (4 reals);
    without `out`, the returned array as well (6 reals per node). For an envelope of
    shape (1, 3, 2**16) with `out` the measured peak is 13 reals per sample (7
    without the harmonics) plus 128 KiB of NumPy's casting buffers.

    Parameters
    ----------
    chi3 : float
        The third-order susceptibility in m^2/V^2, finite (any sign).
    envelope : numpy.ndarray
        The complex envelope ``A`` of the electric field in V/m, shape (..., 3, n_to):
        any leading axes, the Cartesian components (x, y, z) on axis -2, the samples
        of the fine time grid last.
    carrier : numpy.ndarray
        ``exp(+i w0 t)`` on the same samples, shape (n_to,).
    harmonics : bool, optional
        Whether to form the third-harmonic and doubly conjugated groups; true by
        default.
    out : numpy.ndarray or None, optional
        A complex128 array of the shape of `envelope` into which the polarisation is
        added; ``None`` for a new array.

    Returns
    -------
    numpy.ndarray
        The envelope of the polarisation in C/m^2, shape (..., 3, n_to): `out` when
        given, holding its former values plus the cubic.

    Raises
    ------
    CrystalError
        If `envelope` has no component axis -2 of length 3, or `out` is not
        complex128, or `out` overlaps `envelope` without being the same array.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.nonlinear.quadratic import contract_cubic_envelope
    >>> envelope = np.array([[0j], [0j], [1e10 + 0j]])  # (3, n_to = 1), along z
    >>> carrier = np.ones(1, dtype=complex)
    >>> p = contract_cubic_envelope(1e-22, envelope, carrier, harmonics=False)
    >>> f"{p[2, 0].real:.4e}"  # (3/4) eps0 chi3 |A|^2 A, the self-phase term
    '6.6406e-04'
    >>> p = contract_cubic_envelope(1e-22, envelope, carrier)
    >>> f"{p[2, 0].real:.4e}"  # (1/4 + 3/4 + 3/4) eps0 chi3 A^3 at c = 1
    '1.5495e-03'
    """
    if envelope.ndim < 2 or envelope.shape[-2] != 3:
        msg = (
            "contract_cubic_envelope needs 3 components on axis -2 of the envelope, "
            f"got shape {envelope.shape}"
        )
        raise CrystalError(msg)
    if out is not None:
        _refuse_out(out, "contract_cubic_envelope")
        if np.shares_memory(out, envelope) and not _same_array(out, envelope):
            msg = (
                "contract_cubic_envelope cannot add into an out that overlaps the "
                "envelope other than as the same array: a row of out can lie over a "
                "later row of the envelope, written before that row is read"
            )
            raise CrystalError(msg)
    rows = (*envelope.shape[:-2], envelope.shape[-1])
    components = [envelope[..., component, :] for component in range(3)]
    # Two rows per node of working space, written in place throughout, so that no
    # product allocates a temporary of its own.
    group = np.empty(rows, dtype=complex)
    term = np.empty(rows, dtype=complex)
    # s = A.A (complex) and 2 n = 2 A.A* (real), summed x, y, z.
    square = np.zeros(rows, dtype=complex)
    double_norm = np.zeros(rows)
    for component in components:
        np.multiply(component, component, out=group)
        square += group
        np.conjugate(component, out=group)
        group *= component
        double_norm += np.real(group)
    double_norm *= 2.0
    # The carrier factors of the two carrier groups: c*^2, and s c^2.
    carrier_groups = None
    if harmonics:
        carrier_squared = carrier * carrier
        carrier_groups = (np.conj(carrier_squared), square * carrier_squared)
    if out is None:
        out = np.zeros(envelope.shape, dtype=complex)
    scale = 0.25 * EPS0 * chi3
    for index, component in enumerate(components):
        # G = s A* + 2 n A.
        np.conjugate(component, out=group)
        group *= square
        np.multiply(double_norm, component, out=term)
        group += term
        if carrier_groups is not None:
            # conj(G) c*^2 + s c^2 A, the two carrier groups.
            conjugate_carrier_squared, harmonic = carrier_groups
            np.conjugate(group, out=term)
            term *= conjugate_carrier_squared
            group += term
            np.multiply(harmonic, component, out=term)
            group += term
        group *= scale
        out[..., index, :] += group
    return out


def _same_array(first: np.ndarray, second: np.ndarray) -> bool:
    """Whether two arrays view the same elements in the same order."""
    start = first.__array_interface__["data"][0]
    return (
        first.shape == second.shape
        and first.strides == second.strides
        and start == second.__array_interface__["data"][0]
    )


def _refuse_out(out: np.ndarray, core: str) -> None:
    """Refuse an envelope core's `out` that is not complex128, naming its dtype."""
    if out.dtype != np.complex128:
        msg = (
            f"{core}'s out must be complex128, got {out.dtype}: the polarisation "
            "would be rounded to it"
        )
        raise CrystalError(msg)


def kerr_polarisation(
    chi3: float, field: Float[np.ndarray, "... 3"]
) -> Float[np.ndarray, "... 3"]:
    """Return the isotropic third-order polarisation ``P = eps0 chi3 (E.E) E``.

    The instantaneous isotropic response of SEP 8 section 4.10, evaluated on the full
    three-component field, never on two transverse components alone. It is the gradient
    of ``V4 = (1/4) eps0 chi3 (E.E)^2``, so it conserves energy.

    Parameters
    ----------
    chi3 : float
        The third-order susceptibility in m^2/V^2, finite (any sign).
    field : numpy.ndarray
        The real electric field in V/m, shape (..., 3): any leading axes, the
        Cartesian components (x, y, z) last; finite.

    Returns
    -------
    numpy.ndarray
        The polarisation in C/m^2, shape (..., 3).

    Raises
    ------
    CrystalError
        If `chi3` is not a finite real number (as
        :class:`~solprop.crystal.medium.CrystalMedium` refuses it), `field` has no last
        axis of length 3, or `field` is complex or has a non-finite sample.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.nonlinear.quadratic import kerr_polarisation
    >>> p = kerr_polarisation(1e-22, np.array([0.0, 0.0, 1e10]))
    >>> f"{p[2]:.4e}"  # eps0 chi3 E^3
    '8.8542e-04'
    """
    chi3 = finite_real(chi3, "chi3", CrystalError)
    field = _checked_field(field)
    squared_norm = np.sum(field * field, axis=-1, keepdims=True)
    return EPS0 * chi3 * squared_norm * field
