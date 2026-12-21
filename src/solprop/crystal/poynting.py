# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

r"""The magnetic field of the forward branches and the axial Poynting flux (SEP 8 §6.5).

A crystal route stores the electric field map ``F_E`` and never the magnetic one
``F_H`` (SEP 8 section 6.5): a statistic that needs ``E x H`` forms ``F_H`` from
``F_E`` and the axial wavenumbers with :func:`magnetic_map`, and reads the axial flux
of the synthesised fields with :func:`axial_flux_density`. ``1 / mu0`` is written out
as ``EPS0 C^2`` from :mod:`solprop.constants`, as in
:mod:`~solprop.crystal.branches`, so that the equal-flux identity
``(e_j x h_j)_z / 2 = eps0 c / 2`` holds to rounding rather than to the rounded CODATA
permeability's 1e-12 (#1009).
"""

import numpy as np
from jaxtyping import Complex, Float

from solprop._validation import real_finite
from solprop.constants import EPS0, C
from solprop.exceptions import CrystalError

__all__ = ["axial_flux_density", "magnetic_map"]

_INVERSE_PERMEABILITY = EPS0 * C**2
"""``1 / mu0`` in m/H, from ``EPS0`` and ``C`` (module docstring)."""


def magnetic_map(
    electric: Float[np.ndarray, "... 3 2"],
    k_z: Float[np.ndarray, "... 2"],
    omega: Float[np.ndarray, "..."],
    q_x: Float[np.ndarray, "..."],
    q_y: Float[np.ndarray, "..."],
) -> Float[np.ndarray, "... 3 2"]:
    r"""Return the magnetic field map ``F_H`` of the forward branches.

    For a plane wave in a non-magnetic medium, Faraday's law gives each branch's
    magnetic field from its electric field (SEP 8 section 4.3),

    ``h_j = k_j x e_j / (omega mu0)``, ``k_j = (q_x, q_y, k_{z,j})``,

    with ``1 / mu0 = eps0 c^2``. For the equal-flux fields of
    :func:`~solprop.crystal.branches.forward_branches` this gives
    ``(e_j x h_j)_z / 2 = eps0 c / 2`` per branch and no cross flux between the two
    branches at one sample. `k_z` is taken as given: it must be the real forward root
    each column of `electric` belongs to. A crystal route's tables do not store it;
    on the sample mask it is ``-Im D + beta1 omega`` of the operator ``D`` the route
    stores, whose real part (the absorbers' rates) is not part of it. That recovery
    is exact only while ``1/2 <= k_z / (beta1 omega) <= 2``, where the subtraction
    that formed ``D`` was exact; near the transverse cutoff, with a small cutoff
    fraction, ``k_z`` falls below that range and the recovered root is accurate to
    about one rounding of ``beta1 omega``, so a caller compares it with a rounding
    tolerance, never bit for bit. A sample whose `electric` is zero, as off the
    sample mask, gets a zero `h` whatever its `omega`, `k_z` or ``q``. All arguments
    broadcast over their leading axes. The result is one new array of the broadcast
    shape, formed with a few temporaries of a third of its size; no sample is visited
    in a Python loop.

    A caller holding a route's tables, whose field map is laid out
    (n_columns, 3, 2, n_omega) and whose roots (n_columns, 2, n_omega), moves the
    frequency axis first, ``np.moveaxis(field_map, -1, 1)`` and
    ``np.moveaxis(k_z, -1, 1)``, passes `omega` of shape (n_omega,) and ``q`` of
    shape (n_columns, 1). A ``q`` of shape (n_columns,) would broadcast along the
    frequency axis instead, and is accepted without an error when n_columns equals
    n_omega: the result is then wrong.

    Parameters
    ----------
    electric : numpy.ndarray
        The field map ``F_E = [e_0 e_1]``, dimensionless, shape (..., 3, 2): the
        laboratory ``(x, y, z)`` components of each branch, real and finite.
    k_z : numpy.ndarray
        The forward root of each branch, rad/m, shape (..., 2), real and finite.
    omega : numpy.ndarray
        The angular frequency, rad/s, shape (...), real and finite; positive
        wherever `electric` is nonzero.
    q_x : numpy.ndarray
        The ``x`` component of the transverse wavevector ``q`` in rad/m (optics
        convention), shape (...), real and finite.
    q_y : numpy.ndarray
        The ``y`` component of ``q`` in rad/m, shape (...), real and finite.

    Returns
    -------
    numpy.ndarray
        ``F_H = [h_0 h_1]`` in S (A/m per V/m of branch amplitude), shape (..., 3, 2)
        with the leading shape of all five arguments broadcast together, real.

    Raises
    ------
    CrystalError
        If `electric` is not of shape (..., 3, 2) or `k_z` of shape (..., 2), if an
        argument is complex or has a non-finite entry, if the leading shapes do not
        broadcast together, or, naming the first such sample, if `omega` is not
        positive at a sample where `electric` is nonzero.

    Examples
    --------
    In an isotropic medium of index 1.5 at normal incidence ``h = n e_hat_z x e /
    Z0``, and each branch carries the flux ``eps0 c / 2``:

    >>> import numpy as np
    >>> from solprop.constants import EPS0, C
    >>> from solprop.crystal import forward_branches, magnetic_map
    >>> omega, q = np.array(2 * np.pi * C / 1e-6), np.array(0.0)
    >>> branches = forward_branches(
    ...     1.5**2 * np.eye(3), omega, q, q, separation_margin=1e-3
    ... )
    >>> h = magnetic_map(branches.electric, branches.k_z, omega, q, q)
    >>> h.shape
    (3, 2)
    >>> flux = branches.electric[0] * h[1] - branches.electric[1] * h[0]
    >>> np.round(flux / 2 / (EPS0 * C / 2), 12)
    array([1., 1.])
    """
    electric = real_finite(electric, "electric", CrystalError)
    if electric.ndim < 2 or electric.shape[-2:] != (3, 2):
        msg = f"electric must have shape (..., 3, 2), got {electric.shape}"
        raise CrystalError(msg)
    k_z = real_finite(k_z, "k_z", CrystalError)
    if k_z.ndim < 1 or k_z.shape[-1] != 2:
        msg = f"k_z must have shape (..., 2), got {k_z.shape}"
        raise CrystalError(msg)
    omega = real_finite(omega, "omega", CrystalError)
    q_x = real_finite(q_x, "q_x", CrystalError)
    q_y = real_finite(q_y, "q_y", CrystalError)
    try:
        batch = np.broadcast_shapes(
            electric.shape[:-2], k_z.shape[:-1], omega.shape, q_x.shape, q_y.shape
        )
    except ValueError:
        msg = (
            "the leading axes of electric, k_z, omega, q_x and q_y must broadcast "
            f"together, got shapes {electric.shape[:-2]}, {k_z.shape[:-1]}, "
            f"{omega.shape}, {q_x.shape} and {q_y.shape}"
        )
        raise CrystalError(msg) from None

    carries = np.broadcast_to(np.any(electric != 0.0, axis=(-2, -1)), batch)
    omega = np.broadcast_to(omega, batch)
    refused = carries & ~(omega > 0.0)
    if np.any(refused):
        first = tuple(int(i) for i in np.argwhere(refused)[0])
        msg = (
            "omega must be positive where electric is nonzero, got "
            f"{float(omega[first])!r} rad/s at sample {first}"
        )
        raise CrystalError(msg)
    # A sample without field takes a scale of zero, so that its frequency (the zero
    # bin, a negative bin) is never divided by.
    scale = np.where(
        carries, _INVERSE_PERMEABILITY / np.where(carries, omega, 1.0), 0.0
    )[..., np.newaxis]
    # Trailing axis of one, so that each sample's q multiplies both branches.
    k_x, k_y = q_x[..., np.newaxis], q_y[..., np.newaxis]
    e_x, e_y, e_z = electric[..., 0, :], electric[..., 1, :], electric[..., 2, :]
    return np.stack(
        [
            (k_y * e_z - k_z * e_y) * scale,
            (k_z * e_x - k_x * e_z) * scale,
            (k_x * e_y - k_y * e_x) * scale,
        ],
        axis=-2,
    )


def axial_flux_density(
    electric: Complex[np.ndarray, "... 3"], magnetic: Complex[np.ndarray, "... 3"]
) -> Float[np.ndarray, "..."]:
    r"""Return the cycle-averaged axial Poynting flux ``Re(E x H^*)_z / 2``.

    For analytic (complex) phasors ``E`` and ``H`` of a field oscillating at a
    carrier, ``(E_x H_y^* - E_y H_x^*) / 2`` has the cycle average of the
    instantaneous ``(E x H)_z`` as its real part (SEP 8 section 6.5: the intensity
    of the crystal route is the local ``S_z``). The longitudinal components carry no
    axial flux and are not read. The arguments broadcast over their leading axes.

    Parameters
    ----------
    electric : numpy.ndarray
        The electric field ``E`` in V/m, shape (..., 3), laboratory ``(x, y, z)``,
        finite.
    magnetic : numpy.ndarray
        The magnetic field ``H`` in A/m, shape (..., 3), finite.

    Returns
    -------
    numpy.ndarray
        ``S_z`` in W/m^2, shape (...), the leading shapes broadcast together, real.

    Raises
    ------
    CrystalError
        If an argument is not of shape (..., 3) or has a non-finite entry, or if the
        leading shapes do not broadcast together.

    Examples
    --------
    A vacuum plane wave of field ``E0`` along ``x`` carries ``E0^2 / (2 Z0)``:

    >>> import numpy as np
    >>> from solprop.constants import EPS0, C
    >>> from solprop.crystal import axial_flux_density
    >>> e0, z0 = 1e9, 1 / (EPS0 * C)
    >>> flux = axial_flux_density(
    ...     np.array([e0, 0, 0], complex), np.array([0, e0 / z0, 0], complex)
    ... )
    >>> float(np.round(flux / (e0**2 / (2 * z0)), 12))
    1.0
    """
    fields = []
    for name, value in (("electric", electric), ("magnetic", magnetic)):
        array = np.asarray(value)
        if array.ndim < 1 or array.shape[-1] != 3:
            msg = f"{name} must have shape (..., 3), got {array.shape}"
            raise CrystalError(msg)
        bad = ~np.isfinite(array)
        if np.any(bad):
            first = tuple(int(i) for i in np.argwhere(bad)[0])
            msg = f"{name} must be finite, got {array[first]!r} at index {first}"
            raise CrystalError(msg)
        fields.append(array)
    electric, magnetic = fields
    try:
        np.broadcast_shapes(electric.shape[:-1], magnetic.shape[:-1])
    except ValueError:
        msg = (
            "the leading axes of electric and magnetic must broadcast together, got "
            f"shapes {electric.shape[:-1]} and {magnetic.shape[:-1]}"
        )
        raise CrystalError(msg) from None
    product = electric[..., 0] * np.conj(magnetic[..., 1]) - electric[..., 1] * np.conj(
        magnetic[..., 0]
    )
    # An array even for one sample, where NumPy's arithmetic returns a scalar.
    return np.asarray(0.5 * np.real(product))
