# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

r"""The estimate of the longitudinal feedback the forward model omits (SEP 8 §4.6).

The model evaluates the nonlinear polarisation on the linear field ``E = F_E a``. By
the ``E_z`` relation of SEP 8 section 4.2 the polarisation also changes the
longitudinal field, by ``-P_z / (eps0 eps_zz)``; the model does not feed that term
back (section 4.6). :func:`longitudinal_feedback_index` reports the size of what is
omitted at normal incidence as the equivalent nonlinear index of each forward branch,
the closed form construction reports (section 5.6). Including the feedback is issue
#1008.
"""

import math

import numpy as np
from jaxtyping import Float

from solprop._validation import positive
from solprop.constants import EPS0, C
from solprop.crystal.branches import forward_branches
from solprop.crystal.medium import CrystalMedium, CrystalOrientation
from solprop.exceptions import CrystalError

__all__ = ["longitudinal_feedback_index"]


def longitudinal_feedback_index(
    medium: CrystalMedium,
    orientation: CrystalOrientation,
    *,
    omega: float,
    separation_margin: float,
) -> Float[np.ndarray, "2"]:
    r"""Return the nonlinear index equivalent to the omitted longitudinal feedback.

    For a pump at `omega` on one forward branch at normal incidence (``q = 0``), the
    driven harmonic field ``E_z(2 omega) = -P_z(2 omega) / (eps0 eps_zz(2 omega))``
    mixes back with the pump into a polarisation at `omega` that the forward model
    omits (SEP 8 section 4.6). Its effect on the branch is a local self-phase, given
    here as the equivalent nonlinear index

    ``n2_j = -2 D_{z,j}^2 / (eps0 c eps_zz(2 omega))``,
    ``D_{z,j} = sum_kl d_zkl e_{j,k} e_{j,l}``,

    with ``d`` the laboratory tensor, ``e_j`` the equal-flux field of branch ``j`` at
    `omega` and ``eps_zz`` the laboratory component at ``2 omega``. The phase rate is
    ``(omega / c) n2_j I`` at the axial flux ``I = eps0 c |a_j|^2 / 2``.

    Parameters
    ----------
    medium : CrystalMedium
        The crystal; its permittivity is evaluated at `omega` and ``2 omega``.
    orientation : CrystalOrientation
        The rotation from the principal frame to the laboratory.
    omega : float
        The pump's angular frequency in rad/s, finite and positive, with
        ``2 omega`` inside every principal model's range.
    separation_margin : float
        The least admitted distance between the forward and backward roots, in
        units of ``omega / c``, as for
        :func:`~solprop.crystal.branches.forward_branches`; finite and positive.
        SEP 8 gives it no value yet (its Appendix E), so the caller states it.

    Returns
    -------
    numpy.ndarray
        ``n2_j`` in m^2/W, shape (2,), real and never positive; branch 0 is the slow
        one, as :func:`~solprop.crystal.branches.forward_branches` orders them.

    Raises
    ------
    CrystalError
        If `omega` is not finite and positive; naming the second harmonic, if
        ``2 omega`` lies outside a principal model's wavelength range (checked
        before anything is evaluated) or the permittivity's evaluation there fails
        otherwise (a model that warns, or a crystal not transparent there); or as
        :meth:`~solprop.crystal.medium.CrystalMedium.permittivity_lab` and
        :func:`~solprop.crystal.branches.forward_branches` at `omega`.

    Notes
    -----
    Derivation (SEP 8 sections 4.2, 4.4 and 4.6), for the phasor convention
    ``E(t) = Re[a e exp(-i omega t)]`` with real ``e`` (a transparent crystal):

    - ``E_k E_l`` holds ``(1/4) a^2 e_k e_l exp(-2 i omega t)`` and its conjugate, so
      ``P_z(t) = 2 eps0 d_zkl E_k E_l`` has the phasor
      ``P_z(2 omega) = eps0 D_z a^2`` at ``2 omega`` (factor ``eps0``, not
      ``2 eps0``: one ordering of the pair).
    - At ``q = 0`` the ``z`` component of ``curl H`` vanishes, so ``D_z = 0`` and the
      part of ``E_z(2 omega)`` that the polarisation drives is
      ``-P_z(2 omega) / (eps0 eps_zz(2 omega)) = -D_z a^2 / eps_zz(2 omega)``.
    - The cross term of ``E_k E_l`` at ``omega`` has both orderings, so
      ``P_i(omega) = 2 eps0 d_ikl a^* e_k E_l(2 omega)`` (factor ``2 eps0``). Its
      projection on the branch is
      ``e . P = 2 eps0 a^* E_z(2 omega) e_i d_izk e_k``, and the Kleinman symmetry
      ``d_izk = d_zik`` makes ``e_i d_izk e_k = D_z``:
      ``e . P = -2 eps0 |a|^2 a D_z^2 / eps_zz(2 omega)``.
    - The amplitude equation ``a' = i omega / (2 eps0 c) e . P`` of section 4.4 then
      gives the phase rate ``-omega |a|^2 D_z^2 / (c eps_zz(2 omega))``, and dividing
      by ``(omega / c) I`` gives ``n2`` above.

    What the estimate is and is not:

    - It is per ``d``, not per ``chi2 = 2 d``: in terms of ``chi2`` the numerator is
      ``D_z^2 = (sum_kl chi2_zkl e_k e_l)^2 / 4``.
    - It is never positive: a negative, defocusing-like nonlinear index that lowers
      the branch's effective index.
    - The rectified field ``E_z(0)``, driven by the zero-frequency part of ``P_z``,
      is not included. The same algebra gives its size: the constant part of
      ``P_z(t)`` is ``eps0 D_z |a|^2``, so ``D_z(0) = 0`` gives
      ``E_z(0) = -D_z |a|^2 / eps_zz(0)``; its mixing into ``omega`` keeps both
      orderings of a static and an oscillating factor,
      ``P_i(omega) = 4 eps0 d_ikz e_k a E_z(0)``, and
      ``e . P = -4 eps0 |a|^2 a D_z^2 / eps_zz(0)``. The rectified term thus has
      the same sign and ``2 eps_zz(2 omega) / eps_zz(0)`` times the value reported
      here, with ``eps_zz(0)`` the static permittivity, lattice response included,
      which the medium's optical index models do not give. The reported value can
      therefore understate the whole omitted phase by more than a factor of two.
    - Nor are the cross terms between the two branches included, or the feedback
      on the harmonic.
    - Nor is the backward-harmonic cascade: the harmonic polarisation also drives
      the backward harmonic waves, which the forward model drops too, and their
      mixing back into the pump gives a phase of the same order and the same sign,
      ``Delta n = -sum_m G_m^2 |a|^2 / (2 (n_1 + n_{2,m}))`` with
      ``G_m = e_m . d e e`` over the harmonic branches ``m``. On a 3m-form model
      tensor with BBO indices at the tested phase-matching angles it is 0.8 to 56
      times the value reported here. In magnitude the value is therefore a lower
      bound on the omitted ``2 omega`` self-phase of the branch at ``q = 0``, not an
      error bar.
    - It is an estimate at normal incidence, for one branch carrying the whole pump.
    - The tensor is taken as the medium holds it. A residual Kleinman defect within
      its ``symmetry_tolerance`` makes the back-mixing ``e_i d_izk e_k`` differ from
      ``D_z`` by about the defect times ``max|d| |e|^2``: relative to ``D_z`` that
      is the defect times ``max|d| |e|^2 / |D_z|``, large where ``D_z`` nearly
      cancels.
    - The caller ensures that the two forward branches are not degenerate at
      `omega` (a wave normal along an optic axis): there the branch fields are not
      unique, and neither is the index of each.

    Examples
    --------
    The case of SEP 8 section 4.6: distinct principal indices and only
    ``chi_zxx = 4 pm/V`` and its permutations. The ``x``-polarised branch (the slow
    one) has ``n2 = -chi_zxx^2 / (2 n_x^2 eps0 c eps_zz(2 omega))``; the ``y`` one has
    none.

    >>> import numpy as np
    >>> from solprop.constants import C
    >>> from solprop.crystal import (
    ...     CrystalMedium, CrystalOrientation, longitudinal_feedback_index)
    >>> from solprop.physdata import SellmeierGlass
    >>> def constant(n):
    ...     return SellmeierGlass(
    ...         name="test", source="constant", wavelength_range=(2e-7, 5e-6),
    ...         citation="a dispersionless index", poles=((n**2 - 1.0, 0.0),))
    >>> d = np.zeros((3, 6))
    >>> d[2, 0] = d[0, 4] = 2e-12  # d_zxx = d_xzx = d_xxz = chi_zxx / 2
    >>> medium = CrystalMedium(
    ...     permittivity=(constant(1.50), constant(1.45), constant(1.55)), chi2=d,
    ...     form="d", source="an illustrative tensor", symmetry_tolerance=1e-12)
    >>> index = longitudinal_feedback_index(
    ...     medium, CrystalOrientation(np.eye(3)), omega=2 * np.pi * C / 1e-6,
    ...     separation_margin=1e-3)
    >>> f"{index[0]:.3e}"  # m^2/W
    '-5.575e-22'
    >>> bool(abs(index[1]) < 1e-12 * abs(index[0]))  # rounding only
    True
    """
    omega = positive(omega, "omega", CrystalError, reject_bool=True)
    harmonic = 2.0 * omega
    # The range is tested here, before anything is evaluated, so that a model which
    # does not reach the harmonic is refused by name. The wavelength is formed as
    # CrystalMedium forms it, so the two tests agree at an endpoint.
    wavelength = 2.0 * math.pi * C / harmonic
    for axis, model in enumerate(medium.permittivity, start=1):
        shortest, longest = model.wavelength_range
        if not shortest <= wavelength <= longest:
            msg = (
                f"the second harmonic 2 omega = {harmonic!r} rad/s (a wavelength of "
                f"{wavelength!r} m) of omega = {omega!r} rad/s lies outside the range "
                f"of principal permittivity {axis}, {shortest!r} to {longest!r} m "
                f"({model.source})"
            )
            raise CrystalError(msg)
    try:
        harmonic_permittivity = medium.permittivity_lab(np.array(harmonic), orientation)
    except CrystalError as error:
        msg = (
            "evaluating the permittivity at the second harmonic 2 omega = "
            f"{harmonic!r} rad/s failed: {error}"
        )
        raise CrystalError(msg) from error
    epsilon_zz = float(harmonic_permittivity[2, 2])
    frequency = np.array(omega)
    normal = np.array(0.0)
    branches = forward_branches(
        medium.permittivity_lab(frequency, orientation),
        frequency,
        normal,
        normal,
        separation_margin=separation_margin,
    )
    x, y, z = branches.electric
    # Voigt order (xx, yy, zz, yz, xz, xy); a mixed product counts both orderings.
    products = np.stack([x * x, y * y, z * z, 2.0 * y * z, 2.0 * x * z, 2.0 * x * y])
    driven = medium.d_lab(orientation)[2] @ products
    return -2.0 * driven**2 / (EPS0 * C * epsilon_zz)
