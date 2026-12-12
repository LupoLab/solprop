# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

r"""Realise a crystal launch as the kernel's branch amplitudes (SEP 8 section 5.2).

:func:`crystal_launch_state` turns a :class:`~solprop.crystal.launch.CrystalLaunch`
into the state a crystal run starts from: two equal-flux branch amplitudes per
transverse column and frequency bin, in V/m, exactly zero off the sample mask ``M``
and outside the product box (V-G4).

**Conventions.** The state is in the kernel's (internal FFT) convention: forward
transforms unscaled, the inverse dividing by ``n``; temporal spectra the raw forward
transform of a real field, its phase origin at the first time sample; columns
``c = i_x + n_x i_y``, ``x`` fastest, the stored axes ``space.k_x`` and ``space.k_y`` in
unshifted ``2 pi fftfreq`` order. Column ``c`` holds the plane wave of physical
transverse wavevector ``q_c = 0.0 - k^(s)_c``, and the branch field map
``F_E^int(omega, k^(s)) = F_E(omega, q)`` is real, so the conjugation between the
optics and kernel conventions acts on amplitudes only: a laboratory field built in the
kernel convention (:meth:`~solprop.pulses.SpatialPulse.build` returns it) satisfies
``E^int_{x,y} = F^int_{xy} a^int`` sample by sample (SEP 8 section 6.4).

**Each member, in order.**

1. Its waist in the kernel convention: on a line or Cartesian grid the beam built by
   :meth:`~solprop.pulses.SpatialPulse.build` centred, untilted and with `propz`
   zero, in a constant-index medium at the crystal's largest principal index at the
   grid's reference wavelength (the widest propagating cone, so that the build's
   check of nonpropagating content refuses least); on the plane wave the temporal
   pulse's spectrum. A laboratory-field member's waist is its ``x`` and ``y`` fields.
2. A labelled member's root at each bin, decided at ``q = 0`` (column 0) by
   :func:`~solprop.crystal.labels.root_of_label`, or fixed for "slow" (0) and "fast"
   (1), and used for every column: with no degeneracy in the domain the root order
   is constant over a frequency's cone (SEP 8 section 4.5). Along a principal axis
   of a biaxial crystal a label names its principal plane by that plane's normal
   axis: `plane_normal_axis`, or the frame's.
3. `propz`, on each sample of ``M``: ``a exp(D propz)`` with
   ``D = -i (k_{z,j} - beta1 omega)`` the run's linear operator (SEP 8 section 6.4)
   and ``beta1`` the frame's group delay per length; the laboratory-field member is
   first projected (step 5). The field at ``z = 0`` is the waist's carried by
   `propz` under the run's own operator, so a negative `propz` puts the waist at
   ``z = -propz``. Samples off ``M`` are left as they are, to be zeroed below. Each
   branch is then shifted back, bin by bin, by the centroid of its ``|.|^2`` over
   the transverse nodes: an extraordinary branch's walk-off over `propz`, nothing
   (to rounding) for an ordinary one. The beam so enters centred, and its waist
   lies off the centre by the walk-off over ``|propz|``.
4. Then, at the launch plane, as :class:`~solprop.pulses.SpatialPulse` aligns its
   beam after `propz`: a labelled member's tilt, the samples of the inverse
   transverse DFT multiplied by ``exp(-i k (x sin(theta_x) + y sin(theta_y)))``, with
   ``k = k_{z,j}(omega, 0)`` the branch's own axial root at ``q = 0`` (so `tilt` is
   the internal wave-normal angle of that branch); then the displacement, the factor
   ``exp(-i (k^(s)_x x0 + k^(s)_y y0))`` on each stored column. In the kernel
   convention a beam travelling towards ``+x`` carries ``exp(-i q x)`` (the conjugate
   of the optics convention's ``exp(+i q x)``), so its content lies at stored
   ``k^(s) = -q``, physical ``+q``: the sign :class:`~solprop.pulses.SpatialPulse`
   uses. The beam's centre enters at `displacement`. The refusals are
   :class:`~solprop.pulses.SpatialPulse`'s, made with the largest principal index's
   wavenumber, the largest of any branch: a tilt whose transverse wavenumber reaches
   the grid's band, a pulse-front delay across the beam beyond half the time window,
   a y tilt or displacement on a line, and an aligned beam whose launch-plane
   fluence reaches the window's edge (above ``1e-6`` of its peak, read on the
   branch amplitudes).
5. The share of the member's weighted squared field norm
   ``sum_c w_c sum_b w_b sum_pol |.|^2`` (``w_b`` the field grid's energy weights)
   over every bin that lies off ``M`` or outside
   the box (``w_c`` the column weight; the labelled member's field at the launch
   plane, or the laboratory ``E_x``, ``E_y`` at the waist, whose share the diagonal
   `propz` and displacement do not change), which is then zeroed. The launch is
   refused above `launch_budget`, a threshold the caller states (SEP 8 section 5.5
   refuses a launch with content outside the sample mask and sets no level), or
   above the rounding budget ``8 n_columns n_omega eps`` if that is larger: the
   transforms that formed the beam leave a few rounding units of its norm per bin
   they sum (the budget :meth:`~solprop.pulses.SpatialPulse.build` applies to
   nonpropagating columns), which is never refused. A Gaussian of waist ``w`` (the
   1/e^2 intensity radius, so ``|E(q)|^2 ~ exp(-q^2 w^2 / 2)``) puts about
   ``erfc(Q w / sqrt(2))`` of its norm beyond the box's half-width
   ``Q = product_margin pi / dx`` on each sampled axis, the continuum's value (the
   sampled sum is smaller where the spacing in ``q``, ``2 pi / (n dx)``, is not
   small against ``1 / w``): a grid is sized from this.
   A labelled member's bins at which its root is not admitted at
   ``q = 0`` count as off ``M``. The amplitudes: a labelled member's field on its
   root, zero on the other branch; a laboratory-field member's ``a = F_xy^-1 E_xy``
   at each kept sample, ``F_xy`` the ``x`` and ``y`` rows of the field map, solved in
   batches of at most :data:`~solprop.translate.crystal.TILE_SAMPLES` samples, with
   the largest 2 x 2 condition number recorded.
6. The scale: the member's requested energy, its temporal pulse's
   ``fourier.energy_omega``, times one less the removed share, over
   ``(eps0 c / 2) sum w_c w_b |a|^2``, with ``w_c`` the grid's spectral weights and
   ``w_b`` the field grid's energy weights. What was zeroed is not made up: the
   launched energy is the request less the removed share of it. For a labelled
   member this is the energy of its field before the zeroing, scaled to the
   request. A sample outside the active band is off ``M`` (SEP 8 section 4.5), so
   a pulse whose spectrum reaches beyond the band is judged by the budget too,
   where :meth:`~solprop.pulses.SpatialPulse.build` on the free-space route cuts it
   at the band and launches the rest at the full request.

The members are then summed; each is normalised alone, so two members on one branch
with overlapping spectra interfere, and their energies do not simply add.

**The energy.** The transverse weights are the raw-DFT Parseval weights:
``dx dy / (n_x n_y)`` in m^2, ``dx / n_x`` in m, 1 on the plane wave. The field grid's
weights ``[1, 4, ..., 4, 1] dt / n_t`` give ``sum_k w_k |X_k|^2 = int |x_a(t)|^2 dt =
2 int x(t)^2 dt`` for a band-limited real ``x`` with analytic signal ``x_a`` (a white
noise, whose zero-frequency and Nyquist bins weigh 1 in the second form, gives a ratio
of about 1.985 instead). One branch's cycle-averaged axial flux at one sample is
``(eps0 c / 2) |a|^2`` at equal flux (SEP 8 section 4.4); the two branches are
flux-orthogonal at each sample, and the cross-frequency and cross-column terms
integrate to zero over time and the transverse plane, so the sum is the
time-integrated ``int S_z`` exactly. It is the sum
:func:`~solprop.backends.crystal_statistics.crystal_energy` forms, in the same order.
"""

import dataclasses
import math
import numbers
from typing import Final, NamedTuple, cast

import numpy as np
from jaxtyping import Bool, Complex, Float, Int

from solprop import fourier
from solprop.constants import EPS0, C
from solprop.crystal.frame import CrystalFrame, frame_group_delay
from solprop.crystal.labels import BranchLabel, label_rule, root_of_label
from solprop.crystal.launch import CrystalLaunch, LaunchLabel, LaunchMember
from solprop.crystal.medium import CrystalMedium, CrystalOrientation
from solprop.crystal.thresholds import CrystalThresholds
from solprop.exceptions import PlaneNormalRequiredError, TranslationError
from solprop.grid import FreeGrid, LineGrid, PlaneWaveGrid, TimeGrid

# The private alignment and edge test are SpatialPulse's own: a crystal launch is
# refused exactly where SpatialPulse would refuse the same beam, by the same code,
# rather than by a copy that could drift from it.
from solprop.pulses import (
    _EDGE_FLUENCE,
    Pulse,
    SpatialPulse,
    _Aligner,
    _edge,
)
from solprop.spatial import SpatialMedium
from solprop.translate.crystal import (
    TILE_SAMPLES,
    BranchTables,
    branch_tiles,
    product_box,
)
from solprop.translate.masks import build_masks

__all__ = ["LaunchState", "crystal_launch_state", "cutoff_fraction_for_angle"]

_ROUNDING_UNITS: Final = 8
"""Rounding units of a beam's norm per summed bin the forming transforms may leave
off the mask or box: :meth:`~solprop.pulses.SpatialPulse.build`'s budget for
nonpropagating columns, a rounding constant and not a threshold."""

_ROOT_ORDER: Final = {"slow": 0, "fast": 1}
"""The root of each root-order label."""


class LaunchState(NamedTuple):
    """The realised launch of a crystal run.

    Attributes
    ----------
    state : numpy.ndarray
        The branch amplitudes, complex128, shape ``(n_modes, 2, n_omega)``, kernel
        convention, equal-flux V/m (branch 0 the slow one); exactly zero off the
        sample mask and outside the product box.
    removed_share : float
        The largest share, over the members, of a member's weighted squared field
        norm that was zeroed off the mask or outside the box; at most the launch
        budget, or the rounding budget ``8 n_columns n_omega eps`` if that is
        larger. Each member's launched energy is its request times one less its
        own share.
    condition : float
        The largest 2 x 2 condition number of ``F_xy`` used to project a
        laboratory-field member; 1.0 if there is none.
    """

    state: Complex[np.ndarray, "n_modes 2 n_omega"]
    removed_share: float
    condition: float


def crystal_launch_state(
    launch: CrystalLaunch,
    grid: TimeGrid,
    space: PlaneWaveGrid | FreeGrid,
    medium: CrystalMedium,
    orientation: CrystalOrientation,
    *,
    frame: CrystalFrame,
    thresholds: CrystalThresholds,
    launch_budget: float,
    plane_normal_axis: int | None = None,
) -> LaunchState:
    """Return a crystal launch's branch amplitudes on a run's grid (SEP 8 5.2; V-G4).

    The branch tables are built here by
    :func:`~solprop.translate.crystal.branch_tiles`, exactly as the run's assembly
    builds them; the steps, the conventions and the energy are in the module
    docstring. Beside the tables it holds the state and, for the member being
    realised, arrays of the state's size: its shape (and a masked copy), its
    amplitudes and, with `propz`, the exponent and its exponential; at most about
    190 B per column and bin, counted from the array sizes.

    Parameters
    ----------
    launch : CrystalLaunch
        The launch.
    grid : TimeGrid
        The run's field grid; an envelope grid is refused.
    space : PlaneWaveGrid or FreeGrid
        The transverse grid: the plane wave, a line or a Cartesian grid.
    medium : CrystalMedium
        The crystal.
    orientation : CrystalOrientation
        The rotation from the principal frame to the laboratory.
    frame : CrystalFrame
        The run's moving frame: it places the gauge's anchor and gives the group
        delay of `propz`'s operator.
    thresholds : CrystalThresholds
        The run's thresholds (SEP 8 Appendix E).
    launch_budget : float
        The largest share of a member's weighted squared field norm that may lie
        off the mask or outside the box, to be zeroed; finite, in ``[0, 1)``. It has
        no default: SEP 8 sets no level (module docstring, step 5, for sizing a
        grid against it).
    plane_normal_axis : int or None, optional
        For a biaxial crystal whose laboratory ``z`` lies along a principal axis,
        the principal axis (1, 2 or 3) normal to the principal plane its labels
        name, as :func:`~solprop.crystal.labels.label_rule` takes it. None (the
        default) takes the frame's; given beside a frame that names another, it is
        refused. One axis serves the whole run.

    Returns
    -------
    LaunchState
        The amplitudes, the largest removed share and the largest condition number.

    Raises
    ------
    TranslationError
        If the grid is an envelope grid; if a member's beam does not suit the
        transverse grid (a temporal pulse on a line or Cartesian grid, a
        :class:`~solprop.pulses.SpatialPulse` on the plane wave); if an aligned
        beam reaches the window's edge at the launch plane; if a member puts more
        than `launch_budget` of its norm off the mask or outside the box,
        naming the share and the budget; if `launch_budget` is not finite and in
        ``[0, 1)``; or if a member puts no light on the mask in the box.
    CrystalError
        As :func:`~solprop.translate.crystal.branch_tiles`,
        :func:`~solprop.crystal.frame.frame_group_delay` and
        :func:`~solprop.crystal.labels.label_rule`.
    PulseError
        As :meth:`~solprop.pulses.SpatialPulse.build`, and for a tilt that reaches
        the grid's transverse band, a pulse-front delay across the beam beyond half
        the time window, or a y tilt or displacement on a line.

    Examples
    --------
    A fluence of 1 J/m^2 on the ordinary branch of a plane wave:

    >>> import numpy as np
    >>> from solprop.constants import EPS0, C
    >>> from solprop.crystal import (
    ...     CrystalFrame, CrystalLaunch, CrystalMedium, CrystalOrientation,
    ...     CrystalThresholds)
    >>> from solprop.fourier import energy_weights
    >>> from solprop.grid import FieldGrid, PlaneWaveGrid
    >>> from solprop.physdata import SellmeierGlass
    >>> from solprop.pulses import GaussianPulse
    >>> from solprop.translate.crystal_launch import crystal_launch_state
    >>> def constant(n):
    ...     return SellmeierGlass(
    ...         name="test", source="constant", wavelength_range=(2e-7, 5e-6),
    ...         citation="a dispersionless index", poles=((n**2 - 1.0, 0.0),))
    >>> medium = CrystalMedium.uniaxial(
    ...     ordinary=constant(1.66), extraordinary=constant(1.55),
    ...     chi2=np.zeros((3, 6)), form="d", source="no tensor",
    ...     symmetry_tolerance=0.0)
    >>> thresholds = CrystalThresholds(  # illustrative values: SEP 8 sets none yet
    ...     cutoff_fraction=0.05, separation_margin=1e-3, angular_margin=0.05,
    ...     birefringence_tolerance=1e-4, n_band_samples=16, anchor_tolerance=1e-3,
    ...     sign_bound=0.5, product_margin=0.5)
    >>> grid = FieldGrid.from_limits(1e-4, 1030e-9, (5e-7, 2e-6), 1e-13)
    >>> pulse = GaussianPulse(wavelength=1030e-9, fwhm=30e-15, energy=1.0)
    >>> realised = crystal_launch_state(
    ...     CrystalLaunch.ordinary(pulse), grid, PlaneWaveGrid(), medium,
    ...     CrystalOrientation.from_wave_normal(0.4, 0.0),
    ...     frame=CrystalFrame.branch("ordinary", wavelength=1030e-9),
    ...     thresholds=thresholds,
    ...     launch_budget=1e-6)  # an illustrative value: SEP 8 sets none
    >>> state = realised.state
    >>> int(np.count_nonzero(state[:, 1]))  # the ordinary wave is the slow one here
    0
    >>> weights = energy_weights(grid.n_omega, grid.dt, kind="field")
    >>> f"{0.5 * EPS0 * C * np.sum(weights * np.abs(state) ** 2):.6f} J/m^2"
    '1.000000 J/m^2'
    """
    _refuse_grids(launch, grid, space)
    _check_budget(launch_budget)
    axis = _plane_normal_axis(plane_normal_axis, frame)
    tables = branch_tiles(
        medium, orientation, grid, space, frame=frame, thresholds=thresholds
    )
    box = product_box(space, thresholds.product_margin)
    beta1 = frame_group_delay(
        frame, medium, orientation, separation_margin=thresholds.separation_margin
    )
    kept = tables.admitted & box[:, None]
    column_weight = np.asarray(space.spectral_weights, dtype=np.float64)
    rounding = _ROUNDING_UNITS * space.n_columns * grid.n_omega * np.finfo(float).eps
    budget = max(float(launch_budget), rounding)
    index = _largest_index(medium, grid)
    state = np.zeros((space.n_columns, 2, grid.n_omega), dtype=np.complex128)
    removed, condition = 0.0, 1.0
    bins = np.arange(grid.n_omega)
    for member in launch.members:
        # A spatial beam's shape is built on the band alone, so the pulse's own
        # share outside it is measured from its temporal spectrum and joins the
        # transverse share: every kind judges and removes it alike.
        spectral = _spectral_share(member.beam, grid)
        _refuse_share(spectral, budget, member, spectral=spectral)
        formed = _shape(member, grid, space, index)
        beam = member.beam
        # A spatial beam lies on a FreeGrid: _refuse_grids keeps the plane wave's
        # beams temporal.
        free = cast("FreeGrid", space)
        spatial = beam if isinstance(beam, SpatialPulse) else None
        aligned = spatial is not None and _refuse_alignment(spatial, grid, free, index)
        keep = kept
        if member.label is not None:
            root = _roots(member.label, tables, medium, orientation, axis)
            # A bin whose root is not admitted at q = 0 names no branch.
            keep = kept & tables.admitted[0][None, :]
            if spatial is not None and spatial.propz != 0:
                carry = _carried(
                    tables.k_z[:, root, bins], tables.admitted, spatial, beta1, grid
                )
                formed = _recentred(formed * carry[:, None, :], free)
            if spatial is not None:
                formed = _aligned(formed, spatial, free, tables.k_z[0, root, bins])
            share = _joined(
                formed, keep, grid, column_weight, spectral=spectral, spatial=spatial
            )
            _refuse_share(share, budget, member, spectral=spectral)
            amplitudes = np.zeros_like(state)
            amplitudes[:, root, bins] = np.where(keep, formed[:, 0, :], 0.0)
        else:
            share = _joined(
                formed, keep, grid, column_weight, spectral=spectral, spatial=spatial
            )
            _refuse_share(share, budget, member, spectral=spectral)
            formed = np.where(keep[:, None, :], formed, 0.0)
            amplitudes, member_condition = _projected(formed, tables, keep)
            condition = max(condition, member_condition)
            if spatial is not None and spatial.propz != 0:
                carry = _carried(
                    tables.k_z, tables.admitted[:, None, :], spatial, beta1, grid
                )
                amplitudes = _recentred(amplitudes * carry, free)
            if spatial is not None:
                amplitudes = _aligned(amplitudes, spatial, free, None)
        if aligned:
            _refuse_edge(amplitudes, cast("SpatialPulse", spatial), free)
        removed = max(removed, share)
        state += _scaled(amplitudes, member, grid, column_weight, 1.0 - share)
    return LaunchState(state, removed, condition)


def cutoff_fraction_for_angle(
    medium: CrystalMedium,
    grid: TimeGrid,
    max_angle: float,
    *,
    n_band_samples: int,
    orientation: CrystalOrientation | None = None,
) -> float:
    r"""Return the cutoff fraction that sets the degeneracy cone to an angle from z.

    Once a transverse grid reaches evanescence at the lowest active frequency, the
    cutoff fraction alone sets the degeneracy cone, ``cos(theta_c) = f_c / n_hi``
    (:func:`~solprop.translate.crystal.degeneracy_cone`), so it is chosen with the
    crystal's orientation so that its optic axes lie outside the cone and its
    angular margin. This returns

    .. math::

        f_c = n_{hi} \cos\theta_{\max},

    with ``n_hi`` the greatest principal index over `n_band_samples` equally spaced
    samples of the grid's active band, as
    :func:`~solprop.translate.crystal.degeneracy_cone` computes it. With this
    fraction the cone is at most `max_angle`, equal to it to rounding where the mask
    term binds.

    The cone bounds the admitted wave normals; it is not what each branch reaches.
    The mask compares a sample's smaller forward root with ``f_c omega / c`` (SEP 8
    section 4.5, condition 2), so a branch of index ``n_j`` below ``n_hi`` is
    admitted only to about ``arccos(f_c / n_j)``, less than `max_angle`, and no
    sample of a frequency is admitted at all once ``f_c`` reaches the smaller root's
    index there at normal incidence. Given `orientation`, a fraction at or above the
    least forward index over the band at ``q = 0`` is refused, since it leaves bins
    of the band with no admitted sample; without it, the caller must make that
    check.

    It is a convenience for a value the caller states: nothing takes it by default,
    and the number goes into :class:`~solprop.crystal.CrystalThresholds` by hand.
    The gauge's sign rule needs the fraction above about ``n_hi sign_bound`` as well
    (SEP 8 section 6.3 part 4).

    Parameters
    ----------
    medium : CrystalMedium
        The crystal, whose models must cover the active band.
    grid : TimeGrid
        The run's time grid: its active bins set the band.
    max_angle : float
        The cone's angle from the laboratory ``z`` axis, rad, in ``(0, pi / 2)``.
    n_band_samples : int
        The band samples, at least 2: the run's
        :attr:`~solprop.crystal.CrystalThresholds.n_band_samples`.
    orientation : CrystalOrientation or None, optional
        The crystal's orientation, to check the fraction against the forward
        indices at normal incidence; ``None`` makes no such check.

    Returns
    -------
    float
        The cutoff fraction, dimensionless, in ``(0, n_hi)``.

    Raises
    ------
    TranslationError
        If `max_angle` is not a real number in ``(0, pi / 2)``, if `n_band_samples`
        is not an integer of at least 2, or, given `orientation`, if the fraction is
        at or above the least forward index over the band at normal incidence.
    CrystalError
        As :meth:`~solprop.crystal.medium.CrystalMedium.principal_permittivity`, if
        the band is outside a model's range.

    Examples
    --------
    >>> import math
    >>> import numpy as np
    >>> from solprop.crystal import CrystalMedium, CrystalOrientation
    >>> from solprop.grid import FieldGrid
    >>> from solprop.physdata import SellmeierGlass
    >>> from solprop.translate.crystal_launch import cutoff_fraction_for_angle
    >>> def constant(n):
    ...     return SellmeierGlass(
    ...         name="test", source="constant", wavelength_range=(2e-7, 5e-6),
    ...         citation="a dispersionless index", poles=((n**2 - 1.0, 0.0),))
    >>> medium = CrystalMedium.uniaxial(
    ...     ordinary=constant(1.66), extraordinary=constant(1.55),
    ...     chi2=np.zeros((3, 6)), form="d", source="no tensor",
    ...     symmetry_tolerance=0.0)
    >>> grid = FieldGrid.from_limits(1e-3, 800e-9, (4e-7, 2e-6), 200e-15)
    >>> orientation = CrystalOrientation.from_wave_normal(math.radians(29.0), 0.0)
    >>> fraction = cutoff_fraction_for_angle(
    ...     medium, grid, 0.45, n_band_samples=16, orientation=orientation)
    >>> round(fraction, 6), round(1.66 * math.cos(0.45), 6)
    (1.494742, 1.494742)
    """
    if (
        isinstance(max_angle, bool)
        or not isinstance(max_angle, numbers.Real)
        or not math.isfinite(float(max_angle))
        or not 0.0 < float(max_angle) < math.pi / 2.0
    ):
        msg = f"max_angle must be a real number in (0, pi / 2) rad, got {max_angle!r}"
        raise TranslationError(msg)
    band, _, n_high = _principal_band(medium, grid, n_band_samples)
    fraction = n_high * math.cos(float(max_angle))
    if orientation is not None:
        least = _least_normal_index(medium, orientation, band)
        if fraction >= least:
            msg = (
                f"the cutoff fraction for max_angle = {float(max_angle)!r} rad is "
                f"{fraction:.6g}, at or above {least:.6g}, the least index a "
                "forward branch has over the band at normal incidence: the mask "
                "compares the smaller forward root, so bins of the band would keep "
                "no sample at all; give a larger max_angle"
            )
            raise TranslationError(msg)
    return fraction


def _least_normal_index(
    medium: CrystalMedium,
    orientation: CrystalOrientation,
    band: Float[np.ndarray, " n_band"],
) -> float:
    """Return the least forward index over the band samples at normal incidence.

    For a wave normal along ``z`` the two indices are ``1 / sqrt(lambda)`` for the
    eigenvalues ``lambda`` of the ``xy`` block of the inverse laboratory
    permittivity (the transverse ``D`` field's).
    """
    impermeability = np.linalg.inv(medium.permittivity_lab(band, orientation))
    eigenvalues = np.linalg.eigvalsh(impermeability[..., :2, :2])
    return float(1.0 / math.sqrt(float(np.max(eigenvalues))))


def _principal_band(
    medium: CrystalMedium, grid: TimeGrid, n_band_samples: object
) -> tuple[Float[np.ndarray, " n_band"], float, float]:
    """Return the band samples, rad/s, and the least and greatest principal index.

    The samples and indices :func:`~solprop.translate.crystal.degeneracy_cone` takes:
    `n_band_samples` equally spaced frequencies from the lowest to the highest active
    bin, as :func:`~solprop.translate.crystal.branch_tiles` finds them.
    """
    if (
        isinstance(n_band_samples, bool)
        or not isinstance(n_band_samples, int)
        or n_band_samples < 2
    ):
        msg = f"n_band_samples must be an integer of at least 2, got {n_band_samples!r}"
        raise TranslationError(msg)
    omega = np.asarray(grid.omega)[build_masks(grid).active_mask]
    band = np.linspace(float(np.min(omega)), float(np.max(omega)), n_band_samples)
    index = np.sqrt(medium.principal_permittivity(band))
    return band, float(np.min(index)), float(np.max(index))


def _refuse_grids(launch: CrystalLaunch, grid: TimeGrid, space: object) -> None:
    """Refuse an envelope grid, and a beam that does not suit the transverse grid."""
    if grid.kind != "field":
        msg = (
            f"a crystal launch is realised on a field grid, got a {type(grid).__name__}"
            f" of kind {grid.kind!r}"
        )
        raise TranslationError(msg)
    plane_wave = isinstance(space, PlaneWaveGrid)
    for member in launch.members:
        spatial = isinstance(member.beam, SpatialPulse)
        if plane_wave and spatial:
            msg = (
                f"the launch member {_name(member)} is a SpatialPulse, which the plane "
                "wave cannot carry: give its temporal pulse"
            )
            raise TranslationError(msg)
        if not plane_wave and not spatial:
            msg = (
                f"the launch member {_name(member)} is a temporal "
                f"{type(member.beam).__name__}, with no transverse shape for the "
                f"{type(space).__name__}: wrap it in a SpatialPulse"
            )
            raise TranslationError(msg)


def _name(member: LaunchMember) -> str:
    """Return a member's name in a message: its label, or the laboratory fields."""
    return "of laboratory fields" if member.label is None else f"on {member.label!r}"


def _largest_index(medium: CrystalMedium, grid: TimeGrid) -> float:
    """Return the crystal's largest principal index at the grid's reference."""
    omega = np.array([2.0 * math.pi * C / grid.reference_wavelength])
    return math.sqrt(float(np.max(medium.principal_permittivity(omega))))


def _shape(
    member: LaunchMember,
    grid: TimeGrid,
    space: PlaneWaveGrid | FreeGrid,
    index: float,
) -> Complex[np.ndarray, "n_modes n_pol n_omega"]:
    """Return a member's centred, untilted waist field, kernel convention, any scale.

    One component for a labelled member, the laboratory ``x`` and ``y`` for a
    laboratory-field member.
    """
    beam = member.beam
    if isinstance(beam, SpatialPulse):
        # A FreeGrid here: _refuse_grids keeps the plane wave's beams temporal.
        assert isinstance(space, FreeGrid)
        waist = dataclasses.replace(
            beam, tilt=(0.0, 0.0), displacement=(0.0, 0.0), propz=0.0
        )
        return waist.build(grid, space, medium=SpatialMedium(material=complex(index)))
    temporal = beam.build(grid)
    if member.jones is None:
        return np.array(temporal, dtype=np.complex128)
    jones = np.asarray(member.jones, dtype=np.complex128)
    jones = fourier.to_internal(jones / np.linalg.norm(jones))
    return jones[None, :, None] * temporal[:, :1, :]


def _roots(
    label: LaunchLabel,
    tables: BranchTables,
    medium: CrystalMedium,
    orientation: CrystalOrientation,
    plane_normal_axis: int | None,
) -> Int[np.ndarray, " n_omega"]:
    """Return a label's root at each bin, decided at ``q = 0`` (column 0).

    A missing plane normal is refused with a remedy written for the launch.
    """
    if label in _ROOT_ORDER:
        return np.full(tables.k_z.shape[-1], _ROOT_ORDER[label], dtype=np.intp)
    electric = np.moveaxis(tables.field_map[0], -1, 0)
    try:
        rule = label_rule(medium, orientation, plane_normal_axis=plane_normal_axis)
    except PlaneNormalRequiredError as error:
        first, second = error.axes
        msg = (
            f"the launch label {label!r} names a principal plane, and the laboratory "
            f"z axis lies along a principal axis of this biaxial crystal, so either "
            f"plane is principal: state its normal, plane_normal_axis={first} or "
            f"{second} (in the frame, CrystalFrame.branch(..., plane_normal_axis=...),"
            ' or to the launch\'s realisation), or launch on "slow" or "fast"'
        )
        raise PlaneNormalRequiredError(msg, axes=error.axes) from error
    return root_of_label(rule, electric, cast("BranchLabel", label))


def _plane_normal_axis(given: int | None, frame: CrystalFrame) -> int | None:
    """Return the run's one plane normal: the one given, else the frame's."""
    framed = frame.plane_normal_axis
    if given is not None and framed is not None and given != framed:
        msg = (
            f"plane_normal_axis={given!r} differs from the frame's "
            f"plane_normal_axis={framed!r}: one plane serves the whole run, state it "
            "once"
        )
        raise TranslationError(msg)
    return framed if given is None else given


def _refuse_alignment(
    beam: SpatialPulse, grid: TimeGrid, space: FreeGrid, index: float
) -> bool:
    """Refuse a tilt or displacement as SpatialPulse does; say whether there is one.

    :class:`~solprop.pulses.SpatialPulse`'s refusals at the launch medium of the
    largest principal index, the largest wavenumber of any branch: a tilt reaching
    the grid's band, a pulse-front delay over half the time window, and a y tilt or
    displacement on a line.
    """
    medium = SpatialMedium(material=complex(index))
    return _Aligner.of(beam, grid, space, medium, 0.0) is not None


def _carried(
    k_z: Float[np.ndarray, "..."],
    admitted: Bool[np.ndarray, "..."],
    beam: SpatialPulse,
    beta1: float,
    grid: TimeGrid,
) -> Complex[np.ndarray, "..."]:
    """Return ``exp(D propz)`` on the samples of ``M``, and 1 off it (`propz` nonzero).

    ``D = -i (k_z - beta1 omega)``, the run's linear operator, with `k_z` and
    `admitted` broadcast against each other with the bins last.
    """
    operator = -1j * (k_z - beta1 * np.asarray(grid.omega))
    return np.where(admitted, np.exp(operator * beam.propz), 1.0)


def _recentred(
    field: Complex[np.ndarray, "n_modes n_pol n_omega"], space: FreeGrid
) -> Complex[np.ndarray, "n_modes n_pol n_omega"]:
    """Shift each component at each bin so that its centroid lies at the origin.

    The centroid of ``|.|^2`` over the nodes of the inverse transverse DFT, in x and
    y; a component with no norm at a bin is left as it is. The shift by ``-c`` is
    the factor ``exp(+i k^(s) c)`` on each stored column.
    """
    cube = field.reshape(space.n_y, space.n_x, *field.shape[1:])
    density = np.abs(np.fft.ifft2(cube, axes=(0, 1))) ** 2
    total = np.sum(density, axis=(0, 1))
    live = total > 0
    norm = np.where(live, total, 1.0)
    x_mean = np.sum(density * np.asarray(space.x)[None, :, None, None], (0, 1)) / norm
    y_mean = np.sum(density * np.asarray(space.y)[:, None, None, None], (0, 1)) / norm
    shift = np.exp(
        1j
        * (
            np.asarray(space.k_x)[None, :, None, None] * x_mean
            + np.asarray(space.k_y)[:, None, None, None] * y_mean
        )
    )
    return (cube * shift).reshape(field.shape)


def _aligned(
    field: Complex[np.ndarray, "n_modes n_pol n_omega"],
    beam: SpatialPulse,
    space: FreeGrid,
    wavenumber: Float[np.ndarray, " n_omega"] | None,
) -> Complex[np.ndarray, "n_modes n_pol n_omega"]:
    """Tilt a launch-plane field with its root's ``k``, then displace it.

    ``wavenumber`` is ``k_{z,j}(omega, 0)`` of the member's root at each bin, rad/m;
    ``None`` for a laboratory-field member, which takes no tilt. As
    :class:`~solprop.pulses.SpatialPulse` aligns: the tilt about the grid's origin,
    the displacement after it.
    """
    cube = field.reshape(space.n_y, space.n_x, *field.shape[1:])
    if wavenumber is not None and any(beam.tilt):
        nodes = np.fft.ifft2(cube, axes=(0, 1))
        projection = np.asarray(space.x)[None, :] * math.sin(beam.tilt[0]) + np.asarray(
            space.y
        )[:, None] * math.sin(beam.tilt[1])
        # On the samples of the inverse DFT, a beam travelling towards +x carries
        # exp(-i k x sin(theta)) in the kernel convention.
        screen = np.exp(-1j * projection[:, :, None] * wavenumber[None, None, :])
        cube = np.fft.fft2(nodes * screen[:, :, None, :], axes=(0, 1))
    if any(beam.displacement):
        shift = np.exp(
            -1j
            * (
                np.asarray(space.k_y)[:, None] * beam.displacement[1]
                + np.asarray(space.k_x)[None, :] * beam.displacement[0]
            )
        )
        cube = cube * shift[:, :, None, None]
    return cube.reshape(field.shape)


def _refuse_edge(
    amplitudes: Complex[np.ndarray, "n_modes 2 n_omega"],
    beam: SpatialPulse,
    space: FreeGrid,
) -> None:
    """Refuse an aligned beam whose launch-plane fluence reaches the window's edge.

    :class:`~solprop.pulses.SpatialPulse`'s test on the launch-plane field, read on
    the branch amplitudes: a node at or beyond the window's half-width above
    ``1e-6`` of the peak, summed over the branches and the bins.
    """
    cube = amplitudes.reshape(space.n_y, space.n_x, *amplitudes.shape[1:])
    fluence = np.sum(np.abs(np.fft.ifft2(cube, axes=(0, 1))) ** 2, axis=(2, 3))
    edge = _edge(space.x, space.radius_x)[None, :]
    if not isinstance(space, LineGrid):
        edge = edge | _edge(space.y, space.radius_y)[:, None]
    peak = float(np.max(fluence))
    if float(np.max(fluence[np.broadcast_to(edge, fluence.shape)])) > (
        _EDGE_FLUENCE * peak
    ):
        msg = (
            f"the beam, displaced by {beam.displacement} m and tilted by {beam.tilt} "
            "rad, reaches the window's edge at the launch plane: keep it inside the "
            "window or widen the grid"
        )
        raise TranslationError(msg)


def _check_budget(launch_budget: object) -> None:
    """Refuse a launch budget that is not a finite share in ``[0, 1)``."""
    if (
        isinstance(launch_budget, bool)
        or not isinstance(launch_budget, int | float | np.floating)
        or not 0.0 <= float(launch_budget) < 1.0
    ):
        msg = f"launch_budget must be finite and in [0, 1), got {launch_budget!r}"
        raise TranslationError(msg)


def _refuse_share(
    share: float, budget: float, member: LaunchMember, *, spectral: float
) -> None:
    """Refuse a member that puts more than the budget off the mask or box.

    `spectral` is the part of `share` outside the active band; when it is at least
    half the share, the remedy is the band's, else the transverse sampling's.
    """
    if share > budget:
        if 2.0 * spectral >= share:
            remedy = (
                f"{spectral:.3e} of it lies outside the field grid's active band: "
                "widen the band (the grid's wavelength limits) or move the pulse's "
                "spectrum inside it"
            )
        else:
            remedy = (
                "sample each transverse axis more finely, widen the waist against "
                "the spacing, or raise product_margin (a Gaussian of waist w puts "
                "about erfc(product_margin pi w / (sqrt(2) dx)) beyond the box per "
                "axis)"
            )
        msg = (
            f"the launch member {_name(member)} puts {share:.3e} of its field norm "
            "off the sample mask (outside the active band, below cutoff, crowded "
            "or evanescent) or outside the product box, above the launch budget of "
            f"{budget:.3e}: {remedy}"
        )
        raise TranslationError(msg)


def _spectral_share(beam: SpatialPulse | Pulse, grid: TimeGrid) -> float:
    """Return the share of a beam's temporal spectrum outside the active band.

    ``sum_b w_b |E_b|^2`` over the bins off the band of
    :func:`~solprop.translate.masks.build_masks`, over the same sum on every bin, with
    ``w_b`` the field grid's energy weights; zero for a pulse with no spectrum.
    """
    temporal = (beam.temporal if isinstance(beam, SpatialPulse) else beam).build(grid)
    weights = fourier.energy_weights(grid.n_omega, grid.dt, kind="field")
    power = np.sum(np.abs(np.reshape(temporal, (-1, grid.n_omega))) ** 2, axis=0)
    norm = weights * power
    total = float(np.sum(norm))
    if total == 0.0:
        return 0.0
    band = np.asarray(build_masks(grid).active_mask)
    return float(np.sum(norm[~band])) / total


def _joined(
    formed: Complex[np.ndarray, "n_modes n_pol n_omega"],
    keep: Bool[np.ndarray, "n_modes n_omega"],
    grid: TimeGrid,
    column_weight: Float[np.ndarray, " n_modes"],
    *,
    spectral: float,
    spatial: SpatialPulse | None,
) -> float:
    """Return a member's removed share of its whole requested norm.

    A temporal pulse's field holds its whole spectrum, so its share off `keep`
    already counts the band. A spatial beam's shape is built on the band alone: its
    share off `keep` is of the in-band part, ``1 - spectral`` of the whole, and the
    two join as ``1 - (1 - spectral)(1 - transverse)``, summed term by term.
    """
    transverse = _removed_share(formed, keep, grid, column_weight)
    if spatial is None:
        return transverse
    # The product expanded: 1 - (1 - a)(1 - b) would round a share of 1e-12 away.
    return spectral + transverse - spectral * transverse


def _removed_share(
    field: Complex[np.ndarray, "n_modes n_pol n_omega"],
    keep: Bool[np.ndarray, "n_modes n_omega"],
    grid: TimeGrid,
    column_weight: Float[np.ndarray, " n_modes"],
) -> float:
    """Return the share of the weighted squared norm off `keep`, over every bin.

    ``sum_c w_c sum_b w_b sum_pol |field|^2``, with ``w_b`` the field grid's energy
    weights: a sample outside the active band is off the mask (SEP 8 section 4.5).
    Zero for a field with no norm.
    """
    weights = fourier.energy_weights(grid.n_omega, grid.dt, kind="field")
    norm = column_weight[:, None] * weights[None, :] * np.sum(np.abs(field) ** 2, 1)
    total = float(np.sum(norm))
    if total == 0.0:
        return 0.0
    return float(np.sum(norm[~keep])) / total


def _projected(
    field: Complex[np.ndarray, "n_modes 2 n_omega"],
    tables: BranchTables,
    keep: Bool[np.ndarray, "n_modes n_omega"],
) -> tuple[Complex[np.ndarray, "n_modes 2 n_omega"], float]:
    """Return ``F_xy^-1 E_xy`` at every kept sample, and the largest condition number.

    Solved in batches of at most :data:`~solprop.translate.crystal.TILE_SAMPLES`
    samples; zero elsewhere.
    """
    amplitudes = np.zeros(field.shape, dtype=np.complex128)
    columns, bins = np.nonzero(keep)
    condition = 1.0
    for start in range(0, columns.size, TILE_SAMPLES):
        chunk = slice(start, start + TILE_SAMPLES)
        column, bin_ = columns[chunk], bins[chunk]
        # (samples, component, branch): the x and y rows of the field map.
        matrices = tables.field_map[column, :2, :, bin_]
        amplitudes[column, :, bin_] = np.linalg.solve(
            matrices, field[column, :, bin_][..., None]
        )[..., 0]
        condition = max(condition, float(np.max(np.linalg.cond(matrices))))
    return amplitudes, condition


def _scaled(
    amplitudes: Complex[np.ndarray, "n_modes 2 n_omega"],
    member: LaunchMember,
    grid: TimeGrid,
    column_weight: Float[np.ndarray, " n_modes"],
    kept: float,
) -> Complex[np.ndarray, "n_modes 2 n_omega"]:
    """Scale a member's amplitudes to `kept` of its requested energy (step 6)."""
    beam = member.beam
    temporal = (beam.temporal if isinstance(beam, SpatialPulse) else beam).build(grid)
    target = float(fourier.energy_omega(temporal[0, 0], grid.dt, kind=grid.kind))
    weights = fourier.energy_weights(grid.n_omega, grid.dt, kind="field")
    measured = _equal_flux_energy(amplitudes, column_weight, weights)
    if not measured > 0.0:
        msg = (
            f"the launch member {_name(member)} puts no light on the sample mask in "
            "the product box: its band or its transverse shape misses the crystal's "
            "propagating samples"
        )
        raise TranslationError(msg)
    return amplitudes * math.sqrt(kept * target / measured)


def _equal_flux_energy(
    state: Complex[np.ndarray, "n_modes 2 n_omega"],
    column_weight: Float[np.ndarray, " n_modes"],
    weights: Float[np.ndarray, " n_omega"],
) -> float:
    """Return ``(eps0 c / 2) sum w_c w_b |a|^2``: J, J/m or J/m^2.

    The products and their order are those of
    :func:`~solprop.backends.crystal_statistics.crystal_energy`, so that the two
    agree to the bit on the same state and weights.
    """
    column = column_weight[:, None, None]
    return 0.5 * EPS0 * C * float(np.sum(column * weights * np.abs(state) ** 2))
