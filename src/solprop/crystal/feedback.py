# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

r"""The estimate of the 2 omega self-phase the forward model omits (SEP 8 §4.6).

The model evaluates the nonlinear polarisation on the linear field ``E = F_E a`` and
keeps only the forward branches. At ``2 omega`` the harmonic polarisation therefore
drives two fields that the model does not feed back into the pump: the longitudinal
field ``-P_z / (eps0 eps_zz)`` of SEP 8 section 4.2 (section 4.6), and the backward
harmonic waves, which the projection onto the forward branches drops. Both mix back
with the pump into a self-phase of the same sign. :func:`longitudinal_feedback_index`
reports the sum, and each part, at normal incidence as the equivalent nonlinear index
of each forward branch, the estimate construction reports (section 5.6). Including the
longitudinal feedback is issue #1008.
"""

import math
from typing import NamedTuple

import numpy as np
from jaxtyping import Float

from solprop._validation import positive
from solprop.constants import EPS0, C
from solprop.crystal.branches import forward_branches
from solprop.crystal.medium import CrystalMedium, CrystalOrientation
from solprop.exceptions import CrystalError

__all__ = ["FeedbackIndex", "longitudinal_feedback_index"]


class FeedbackIndex(NamedTuple):
    """The omitted ``2 omega`` self-phase of each forward branch, as nonlinear indices.

    Each attribute is in m^2/W, shape (2,), real and never positive, branch 0 the slow
    one; `total` is the sum of the two parts.

    Attributes
    ----------
    total : numpy.ndarray
        The index the construction report gives: `longitudinal` plus `cascade`.
    longitudinal : numpy.ndarray
        The part of the driven longitudinal field ``E_z(2 omega)`` mixing back,
        ``-2 D_z^2 / (eps0 c eps_zz(2 omega))``.
    cascade : numpy.ndarray
        The part of the driven backward harmonic waves mixing back,
        ``-sum_m G_m^2 / (eps0 c (n_1 + n_{2,m}))``.
    """

    total: Float[np.ndarray, "2"]
    longitudinal: Float[np.ndarray, "2"]
    cascade: Float[np.ndarray, "2"]


def longitudinal_feedback_index(
    medium: CrystalMedium,
    orientation: CrystalOrientation,
    *,
    omega: float,
    separation_margin: float,
) -> FeedbackIndex:
    r"""Return the nonlinear index equivalent to the omitted ``2 omega`` feedback.

    For a pump at `omega` on one forward branch at normal incidence (``q = 0``), the
    harmonic polarisation ``P(2 omega)`` drives two fields the forward model does not
    feed back (SEP 8 section 4.6): the longitudinal field
    ``E_z(2 omega) = -P_z(2 omega) / (eps0 eps_zz(2 omega))`` and the backward
    harmonic waves. Each mixes back with the pump into a polarisation at `omega`,
    whose effect on the branch is a local self-phase, given here as the equivalent
    nonlinear index, the sum of the two parts:

    ``n2_j = -2 D_{z,j}^2 / (eps0 c eps_zz(2 omega))
    - sum_m G_{m,j}^2 / (eps0 c (n_{1,j} + n_{2,m}))``,
    ``G_{i,j} = sum_kl d_ikl e_{j,k} e_{j,l}``, ``D_{z,j} = G_{z,j}``,
    ``G_{m,j} = e_{2,m} . G_j``,

    with ``d`` the laboratory tensor, ``e_j`` the equal-flux field of branch ``j`` at
    `omega` and ``n_{1,j}`` its index, ``e_{2,m}`` and ``n_{2,m}`` those of the
    forward branch ``m`` at ``2 omega`` (the backward branch at ``q = 0`` has the
    same field and index), and ``eps_zz`` the laboratory component at ``2 omega``.
    The phase rate is ``(omega / c) n2_j I`` at the axial flux
    ``I = eps0 c |a_j|^2 / 2``.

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
        units of the frequency over ``c``, as for
        :func:`~solprop.crystal.branches.forward_branches` at `omega` and at
        ``2 omega``; finite and positive. SEP 8 gives it no value yet (its
        Appendix E), so the caller states it.

    Returns
    -------
    FeedbackIndex
        The total and its longitudinal and cascade parts, each in m^2/W, shape (2,),
        real and never positive; branch 0 is the slow one, as
        :func:`~solprop.crystal.branches.forward_branches` orders them.

    Raises
    ------
    CrystalError
        If `omega` is not finite and positive; naming the second harmonic, if
        ``2 omega`` lies outside a principal model's wavelength range (checked
        before anything is evaluated) or the permittivity's evaluation or the
        branches there fail otherwise (a model that warns, or a crystal not
        transparent there); or as
        :meth:`~solprop.crystal.medium.CrystalMedium.permittivity_lab` and
        :func:`~solprop.crystal.branches.forward_branches` at `omega`.

    Notes
    -----
    Derivation (SEP 8 sections 4.2, 4.4 and 4.6), for the phasor convention
    ``E(t) = Re[a e exp(-i omega t)]`` with real ``e`` (a transparent crystal):

    - ``E_k E_l`` holds ``(1/4) a^2 e_k e_l exp(-2 i omega t)`` and its conjugate, so
      ``P(t) = 2 eps0 d E E`` has the phasor ``P(2 omega) = eps0 G a^2`` at
      ``2 omega`` (factor ``eps0``, not ``2 eps0``: one ordering of the pair).
    - The cross term of ``E_k E_l`` at ``omega`` has both orderings, so a field
      ``E(2 omega)`` gives ``P_i(omega) = 2 eps0 d_ikl a^* e_k E_l(2 omega)`` (factor
      ``2 eps0``), whose projection on the branch is
      ``e . P = 2 eps0 a^* e_i d_ikl e_k E_l(2 omega) = 2 eps0 a^* G . E(2 omega)``
      by the Kleinman symmetry ``d_ikl = d_lik``. With ``e . P / a`` real, the
      amplitude equation ``a' = i omega / (2 eps0 c) e . P`` of section 4.4 gives
      the phase rate ``omega (e . P / a) / (2 eps0 c)``; each part's index is that
      rate over ``(omega / c) I``.
    - The longitudinal part. At ``q = 0`` the ``z`` component of ``curl H``
      vanishes, so ``D_z = 0`` and the driven ``E_z(2 omega)`` is
      ``-P_z(2 omega) / (eps0 eps_zz(2 omega)) = -D_z a^2 / eps_zz(2 omega)``:
      ``e . P = -2 eps0 |a|^2 a D_z^2 / eps_zz(2 omega)``, the phase rate
      ``-omega |a|^2 D_z^2 / (c eps_zz(2 omega))`` and the first term of ``n2``.
    - The cascade part. The backward harmonic branch ``m``, of field
      ``b_m e_{2,m} exp(-i k_{2,m} z)`` with ``k_{2,m} = 2 omega n_{2,m} / c``,
      carries the flux ``-eps0 c |b_m|^2 / 2``, so its amplitude obeys
      ``b_m' = -i (2 omega) / (2 eps0 c) e_{2,m} . P(2 omega) exp(+i k_{2,m} z)``.
      Driven by ``P(2 omega) = eps0 G a^2 exp(2 i k_1 z)``, its particular solution
      is the field ``E_b = -G_m a^2 e_{2,m} exp(2 i k_1 z) / (2 (n_1 + n_{2,m}))``,
      that is ``-(e_{2,m} . P) e_{2,m} / (2 eps0 (n_1 + n_{2,m}))``, locked to the
      pump. Mixing back, ``G . E_b = -G_m^2 a^2 / (2 (n_1 + n_{2,m}))``,
      ``e . P = -eps0 |a|^2 a G_m^2 / (n_1 + n_{2,m})``, the phase rate
      ``-omega |a|^2 G_m^2 / (2 c (n_1 + n_{2,m}))`` and, with
      ``|a|^2 = 2 I / (eps0 c)``, the second term of ``n2``: the index change
      ``Delta n = -sum_m G_m^2 |a|^2 / (2 (n_1 + n_{2,m}))``. Its sum over ``m`` does
      not depend on the basis of the harmonic branches where they are degenerate.

    What the estimate is and is not:

    - It is per ``d``, not per ``chi2 = 2 d``: in terms of ``chi2``, ``G`` is
      ``sum_kl chi2_ikl e_k e_l / 2``.
    - It is never positive: a negative, defocusing-like nonlinear index that lowers
      the branch's effective index. Both parts are; the cascade part is zero for a
      tensor whose ``G`` has no component along a harmonic branch (the
      ``chi_zxx``-only case of section 4.6).
    - It is an estimate at normal incidence, for one branch carrying the whole pump
      and the harmonic driven but not converted, not an error bar. The backward
      part is the steady state, locked to the pump: within about a wavelength of
      the crystal's exit face, where no backward wave enters, it is not.
    - The rectified field ``E_z(0)``, driven by the zero-frequency part of ``P_z``,
      is not included. The same algebra gives its size: the constant part of
      ``P_z(t)`` is ``eps0 D_z |a|^2``, so ``D_z(0) = 0`` gives
      ``E_z(0) = -D_z |a|^2 / eps_zz(0)``; its mixing into ``omega`` keeps both
      orderings of a static and an oscillating factor,
      ``P_i(omega) = 4 eps0 d_ikz e_k a E_z(0)``, and
      ``e . P = -4 eps0 |a|^2 a D_z^2 / eps_zz(0)``. The rectified term thus has
      the same sign and ``2 eps_zz(2 omega) / eps_zz(0)`` times the longitudinal
      part, with ``eps_zz(0)`` the static permittivity, lattice response included,
      which the medium's optical index models do not give.
    - Nor are the cross terms between the two branches included, the feedback on
      the harmonic, or ``q`` other than zero.
    - The tensor is taken as the medium holds it. A residual Kleinman defect within
      its ``symmetry_tolerance`` makes the back-mixing ``e_i d_ikl e_k`` differ from
      ``G_l`` by about the defect times ``max|d| |e|^2``: relative to ``D_z`` and
      ``G_m`` that is the defect times ``max|d| |e|^2`` over them, large where they
      nearly cancel.
    - The caller ensures that the two forward branches are not degenerate at
      `omega` (a wave normal along an optic axis): there the branch fields are not
      unique, and neither is the index of each.

    Examples
    --------
    The case of SEP 8 section 4.6: distinct principal indices and only
    ``chi_zxx = 4 pm/V`` and its permutations. The ``x``-polarised branch (the slow
    one) has ``n2 = -chi_zxx^2 / (2 n_x^2 eps0 c eps_zz(2 omega))``; the ``y`` one has
    none. ``G`` lies along ``z``, normal to both harmonic branches, so the cascade
    part is zero.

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
    >>> f"{index.total[0]:.3e}"  # m^2/W
    '-5.575e-22'
    >>> bool(index.total[0] == index.longitudinal[0]), bool(index.cascade[0] == 0.0)
    (True, True)
    >>> bool(abs(index.total[1]) < 1e-12 * abs(index.total[0]))  # rounding only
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
    normal = np.array(0.0)
    try:
        harmonic_branches = forward_branches(
            harmonic_permittivity,
            np.array(harmonic),
            normal,
            normal,
            separation_margin=separation_margin,
        )
    except CrystalError as error:
        msg = (
            "solving the branches at the second harmonic 2 omega = "
            f"{harmonic!r} rad/s failed: {error}"
        )
        raise CrystalError(msg) from error
    frequency = np.array(omega)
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
    # G[i, j] = d_ikl e_k e_l of pump branch j: P(2 omega) = eps0 G a^2.
    driven = medium.d_lab(orientation) @ products
    longitudinal = -2.0 * driven[2] ** 2 / (EPS0 * C * epsilon_zz)
    # G_m of harmonic branch m (rows) and pump branch j (columns), and the indices.
    projected = harmonic_branches.electric.T @ driven
    pump_index = branches.k_z * (C / omega)
    harmonic_index = harmonic_branches.k_z * (C / harmonic)
    cascade = -np.sum(
        projected**2 / (pump_index[None, :] + harmonic_index[:, None]), axis=0
    ) / (EPS0 * C)
    return FeedbackIndex(longitudinal + cascade, longitudinal, cascade)
