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
transform of a real field on a field grid, and of the complex envelope ``A`` of the
analytic field ``A exp(+i omega0 t)`` on an envelope grid, its phase origin at the
first time sample; columns ``c = i_x + n_x i_y``, ``x`` fastest, the stored axes
``space.k_x`` and ``space.k_y`` in unshifted ``2 pi fftfreq`` order. Column ``c``
holds the plane wave of physical transverse wavevector ``q_c = 0.0 - k^(s)_c``, and
the branch field map ``F_E^int(omega, k^(s)) = F_E(omega, q)`` is real, so the
conjugation between the optics and kernel conventions acts on amplitudes only: a
laboratory field built in the kernel convention
(:meth:`~solprop.pulses.SpatialPulse.build` returns it) satisfies
``E^int_{x,y} = F^int_{xy} a^int`` sample by sample (SEP 8 section 6.4).

**Each beam inside the crystal, in order.** A member from outside and a sampled field
take their own paths, below.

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
   ``k = n_j(s) omega / c`` and ``n_j(s)`` the branch's phase index along the
   requested wave normal ``s = (sin(theta_x), sin(theta_y), sqrt(1 - sin^2(theta_x)
   - sin^2(theta_y)))`` (so `tilt` is the internal wave-normal angle of that branch,
   in or out of a principal plane); then the displacement, the factor
   ``exp(-i (k^(s)_x x0 + k^(s)_y y0))`` on each stored column. In the kernel
   convention a beam travelling towards ``+x`` carries ``exp(-i q x)`` (the conjugate
   of the optics convention's ``exp(+i q x)``), so its content lies at stored
   ``k^(s) = -q``, physical ``+q``: the sign :class:`~solprop.pulses.SpatialPulse`
   uses. The beam's centre enters at `displacement`. The refusals are
   :class:`~solprop.pulses.SpatialPulse`'s, made with the largest principal index's
   wavenumber, the largest of any branch: a tilt whose transverse wavenumber reaches
   the grid's transverse band, a pulse-front delay across the beam beyond half the time
   window, a y tilt or displacement on a line, and an aligned beam whose
   launch-plane fluence reaches the window's edge (above ``1e-6`` of its peak, read
   on the branch amplitudes).
5. What the grid and the mask cannot hold is zeroed: every sample off ``M`` or
   outside the product box. A sample outside the active band is off ``M`` (SEP 8
   section 4.5), so a spectrum reaching beyond the band is cut there, as
   :meth:`~solprop.pulses.SpatialPulse.build` cuts it on the free-space route; that
   part is not judged. The transverse part is: the share of the member's weighted
   squared field norm ``sum_c w_c sum_b w_b sum_pol |.|^2`` (``w_b`` the grid's
   energy weights by its kind, ``w_c`` the column weight) on the samples of the active
   band that lie off ``M`` or outside the box, over the same sum on every sample of
   the band (the labelled member's field at the launch plane, or the laboratory
   ``E_x``, ``E_y`` at the waist, whose share the diagonal `propz` and displacement
   do not change). The launch is refused when that share exceeds the budget in
   force: ``max(launch_budget, 8 n_columns n_omega eps)``, the second term
   :func:`~solprop.pulses.rounding_share`, the share of its norm the forming
   transforms may leave there in rounding, which
   :meth:`~solprop.pulses.SpatialPulse.build` allows in its nonpropagating columns
   (the default `launch_budget` of 0 leaves exactly it). A Gaussian of waist ``w``
   (the 1/e^2 intensity radius, so ``|E(q)|^2 ~ exp(-q^2 w^2 / 2)``) puts about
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
6. The scale, after the zeroing, as :meth:`~solprop.pulses.SpatialPulse.build`
   scales after its hard mask: the member's requested energy, its temporal pulse's
   ``fourier.energy_omega``, over ``(eps0 c / 2) sum w_c w_b |a|^2``, so that each
   member's launched energy is its request: J/m^2 on the plane wave, J/m (per metre
   of ``y``) on a line, J on a Cartesian grid. A member with no light left is
   refused.

**A sum of pulses** in one member (:class:`~solprop.pulses.PulseSum`, a sum inside a sum
flattened) is as many beams as it has pulses, and the amplitudes are added at the end,
as :meth:`~solprop.pulses.SpatialPulse.build` normalises each and then adds them. Each
pulse takes every step above, and those of a member from outside below, alone: it is
judged as a share of its own energy and scaled to its own request, so that no colour is
refused or rescaled for what the grid does to another, and a weak one is held to the
same limits as a strong one. Two pulses with overlapping spectra interfere, and their
energies do not simply add. One thing is asked of a pulse in a sum only: at least half
of its energy lies in the active band. What is left of a colour outside the band is the
far tail of its spectrum, at the frequencies of the others, and scaling that tail to the
colour's request would launch the energy there.

**A member from outside** (SEP 62 section 4.5) is formed in the medium before the
entrance face as equal-flux ``(b_s, b_p)``
(:func:`~solprop.translate.crystal_external.outside_amplitudes`) and held to the grid's
columns (:func:`~solprop.translate.crystal_external.share_on_no_column`) and its time
and space windows (:func:`~solprop.translate.crystal_external.refuse_wrap`). It is then
zeroed and judged as in step 5 and scaled as in step 6, both before the face, so that
its request is the energy of the incident field that the grid carries. The judged share
also counts the light that no column stands for, because its transverse wavenumber is
beyond the grid's or it goes away from the face: a beam the grid cannot hold is refused.
So is a steep beam on a grid with a column on
grazing, which would misread its energies. Last, the face takes it onto
the two branches, in equal flux on both sides
(:func:`~solprop.translate.crystal_face.crystal_face_maps`): under a reflectionless face
the launched energy is the request, under a Fresnel face the request less what is
reflected. Each member's energies are in its :class:`MemberAccount`.

**A field plane** (SEP 62 section 4.8) is light of another stage in the medium before
the entrance face. It is launched as given: moved to its true time, carrier phase and
position, cut at the mask but not at the product box, and carried through the face,
never rescaled
(:mod:`solprop.translate.crystal_plane`).

**A sampled field** (SEP 62 section 4.5) lies inside the crystal on the run's own
columns and bins and is launched as given, never rescaled. Its shape and its gauge are
checked, and an array in the optics convention is converted by
:func:`~solprop.fourier.spectrum_to_internal`, which also moves its phase origin from
the window's centre to its first sample. What lies off ``M`` or outside the box is
zeroed; since nothing makes up for it afterwards, its share is judged over every bin,
those outside the active band included, on the array as given, and refused above the
budget in force. Laboratory fields are projected as in step 5.

The members are then summed; each beam is normalised alone, so two members on one branch
with overlapping spectra interfere, and their energies do not simply add.

**The energy.** The transverse weights are the raw-DFT Parseval weights:
``dx dy / (n_x n_y)`` in m^2, ``dx / n_x`` in m, 1 on the plane wave. The temporal
weights are :func:`~solprop.fourier.energy_weights` of the grid's kind. The field
grid's ``[1, 4, ..., 4, 1] dt / n_t`` give ``sum_k w_k |X_k|^2 = int |x_a(t)|^2 dt =
2 int x(t)^2 dt`` for a band-limited real ``x`` with analytic signal ``x_a`` (a white
noise, whose zero-frequency and Nyquist bins weigh 1 in the second form, gives a ratio
of about 1.985 instead). The envelope grid's ``dt / n_t`` on every bin give
``sum_k w_k |A_k|^2 = int |A(t)|^2 dt``, the same integral of the analytic field's
modulus squared; its storage bin 0 is the carrier, weighed as every other bin. One
branch's cycle-averaged axial flux at one sample is ``(eps0 c / 2) |a|^2`` at equal
flux (SEP 8 section 4.4); the two branches are flux-orthogonal at each sample, and the
cross-frequency and cross-column terms integrate to zero over time and the transverse
plane, so the sum is the time-integrated ``int S_z`` exactly. It is the sum
:func:`~solprop.backends.crystal_statistics.crystal_energy` forms, in the same order.
"""

import contextlib
import dataclasses
import logging
import math
import numbers
from collections.abc import Iterator
from typing import Final, NamedTuple, cast

import numpy as np
from jaxtyping import Bool, Complex, Float, Int

from solprop import fourier
from solprop.constants import EPS0, C
from solprop.coupling.plane import PlaneGeometry, PlaneReference
from solprop.crystal.branches import masked_branches
from solprop.crystal.face import LIT_BIN, Face
from solprop.crystal.frame import CrystalFrame, frame_group_delay
from solprop.crystal.gauge import GAUGE_RULE
from solprop.crystal.labels import BranchLabel, label_rule, root_of_label
from solprop.crystal.launch import (
    CrystalLaunch,
    ExternalBeam,
    LaunchLabel,
    LaunchMember,
    SampledLaunch,
)
from solprop.crystal.medium import CrystalMedium, CrystalOrientation
from solprop.crystal.thresholds import CrystalThresholds
from solprop.exceptions import PlaneNormalRequiredError, PulseError, TranslationError
from solprop.grid import FreeGrid, LineGrid, PlaneWaveGrid, TimeGrid

# The alignment checks and edge test are SpatialPulse's own: a crystal launch is
# refused exactly where SpatialPulse would refuse the same beam, by the same code,
# rather than by a copy that could drift from it.
from solprop.pulses import (
    Pulse,
    PulseSum,
    ShapedPulse,
    SpatialPulse,
    beam_is_moved,
    rounding_share,
)
from solprop.spatial import SpatialMedium
from solprop.translate.crystal import (
    TILE_SAMPLES,
    BranchTables,
    branch_tiles,
    product_box,
)
from solprop.translate.crystal_external import (
    measured_shares_in_band,
    outside_amplitudes,
    outside_group_delay,
    pulse_spectrum,
    refuse_window_edge,
    share_in_band,
    share_on_no_column,
)
from solprop.translate.crystal_face import (
    active_bins,
    complex_outside_index,
    equal_flux_energy,
    oblique_energy,
    refuse_absorption,
)
from solprop.translate.crystal_member import (
    LaunchRun,
    MemberAccount,
    component_energy,
    cross_face,
    removed_share,
)
from solprop.translate.crystal_plane import (
    plane_axis,
    realise_plane,
    refuse_another_medium,
    refuse_planes,
)

__all__ = [
    "LaunchState",
    "MemberAccount",
    "crystal_launch_state",
    "launch_budget_refusal",
]

_ROOT_ORDER: Final = {"slow": 0, "fast": 1}
"""The root of each root-order label."""

logger = logging.getLogger(__name__)

_IN_BAND = 0.5
"""The least share of its energy that a pulse of a sum has in the active band."""

_WRAPPED_SHARE = 1e-4
"""The share of a measured pulse's energy beyond the time window that is warned about.

Where a launch is refused by the default :class:`~solprop.monitor.BoundaryCheck`, for
its light near the window's ends."""


class LaunchState(NamedTuple):
    """The realised launch of a crystal run.

    Attributes
    ----------
    state : numpy.ndarray
        The branch amplitudes, complex128, shape ``(n_modes, 2, n_omega)``, kernel
        convention, equal-flux V/m (branch 0 the slow one); exactly zero off the
        sample mask and, unless `handed_over`, outside the product box.
    removed_share : float
        The largest over the members of their shares, at most `budget`. The norms
        they are shares of differ by kind. A beam's is the light off the mask or
        outside the box, of its weighted squared field norm in the active band; a beam
        from outside also counts, in the share and in the norm, the light no column of
        the grid holds, because its direction leaves the grid's transverse band or
        does not reach the face. Each beam was then rescaled to its requested energy.
        A sampled field's is the light off the mask or outside the box, of the norm of
        the array as given over every bin; it is not rescaled. Nor is a field plane,
        whose share is of the light in the band that is off the mask or evanescent
        outside.
    condition : float
        The largest 2 x 2 condition number of ``F_xy`` used to project laboratory
        fields, a beam's or sampled ones; 1.0 if there are none.
    budget : float
        The budget in force: the larger of the stated launch budget and
        :func:`~solprop.pulses.rounding_share` of the grid.
    members : tuple of MemberAccount
        The energy account of each member, in the launch's order.
    handed_over : bool
        Whether the launch has a field plane, whose light may lie outside the product
        box (SEP 62 section 4.8).
    origin : PlaneReference or None
        The run's time origin: the delay of the first field plane's reference, without
        its phase, which is in the state; or None without a plane.
    axis : PlaneGeometry or None
        The run's transverse axis and laboratory frame: the geometry of the first field
        plane, or None without one. Its held shift is that plane's, not the axis's.
    axial_mismatch : float
        The largest distance along the normal between the first field plane's path
        origin and another's, m: at most 1e-9, and taken as none.
    """

    state: Complex[np.ndarray, "n_modes 2 n_omega"]
    removed_share: float
    condition: float
    budget: float
    members: tuple[MemberAccount, ...] = ()
    handed_over: bool = False
    origin: PlaneReference | None = None
    axis: PlaneGeometry | None = None
    axial_mismatch: float = 0.0


def crystal_launch_state(
    launch: CrystalLaunch,
    grid: TimeGrid,
    space: PlaneWaveGrid | FreeGrid,
    medium: CrystalMedium,
    orientation: CrystalOrientation,
    *,
    frame: CrystalFrame,
    thresholds: CrystalThresholds,
    launch_budget: float = 0.0,
    plane_normal_axis: int | None = None,
    entrance: Face | None = None,
    branches: BranchTables | None = None,
) -> tuple[LaunchState, BranchTables]:
    """Return a crystal launch's branch amplitudes on a run's grid (SEP 8 5.2; V-G4).

    The branch tables are built here by
    :func:`~solprop.translate.crystal.branch_tiles`, exactly as the run's assembly
    builds them, and returned beside the launch, so that the run's assembly can take
    them rather than build them again
    (:func:`~solprop.translate.crystal_assembly.assemble_crystal`'s `branches`); the
    steps, the conventions and the energy are in the module docstring. Beside the
    tables it holds the state and, for the member being
    realised, arrays of the state's size: its shape (and a masked copy), its
    amplitudes and, with `propz`, the exponent and its exponential. The measured peak,
    in bytes per column and bin: about 120 for a beam on a branch, 140 with `propz`; 130
    from outside; 240 for laboratory fields with `propz`; 230 for a field plane, 300 for
    one displaced from the run's axis; and 32 more for a sum of pulses or after another
    member.

    Parameters
    ----------
    launch : CrystalLaunch
        The launch.
    grid : TimeGrid
        The run's temporal grid, a field grid or an envelope grid. Each pulse is
        built at its own carrier on it, wherever the grid's reference lies.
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
    launch_budget : float, optional
        The largest share of a member's weighted squared field norm in the active
        band (for a sampled field, in every bin) that may lie off the mask or outside
        the box, to be zeroed before the member is rescaled to its request (a sampled
        field is not); finite, in ``[0, 1)``. The budget in
        force is the larger of it and :func:`~solprop.pulses.rounding_share`, so
        the default, 0.0, admits rounding only, as
        :meth:`~solprop.pulses.SpatialPulse.build` does (module docstring, step 5,
        for sizing a grid against it).
    plane_normal_axis : int or None, optional
        For a biaxial crystal whose laboratory ``z`` lies along a principal axis,
        the principal axis (1, 2 or 3) normal to the principal plane its labels
        name, as :func:`~solprop.crystal.labels.label_rule` takes it. None (the
        default) takes the frame's; given beside a frame that names another, it is
        refused. One axis serves the whole run.
    entrance : Face or None, optional
        The crystal's entrance face, which every member from outside and every field
        plane crosses and no other member does. None (the default) refuses both. A
        warning is logged, once, when more than 1e-4 of the energy of a measured pulse
        launched through it lies beyond the time window. Whatever the entrance, another
        is logged, once, when a measured pulse of a sum has more than half of its energy
        in the active band only by its light above a tenth of its peak spectral density,
        or only by its whole record.
    branches : BranchTables or None, optional
        The branch tables of this very run, from an earlier launch into it
        (:func:`~solprop.translate.crystal_assembly.problem_branches`), used and
        returned in place of building them; that they are this medium's, on these grids,
        is the caller's to know. None (the default) builds them.

    Returns
    -------
    LaunchState
        The amplitudes, the largest removed share, the largest condition number and
        each member's energy account. It holds no branch table.
    BranchTables
        The branch tables the launch was realised on: those
        :func:`~solprop.translate.crystal.branch_tiles` builds from `medium`,
        `orientation`, `grid`, `space`, `frame` and `thresholds`, about 65 B per
        column and bin. A caller that does not hand them on drops them.

    Raises
    ------
    TranslationError
        If a member's beam does not suit the transverse grid (a temporal pulse on a
        line or Cartesian grid, a :class:`~solprop.pulses.SpatialPulse` on the plane
        wave); if a member's temporal pulse on the plane wave builds a spectrum of
        any shape but ``(1, 1, n_omega)`` (its polarisation is the launch's to give);
        if a labelled member's tilt has ``sin^2(theta_x) + sin^2(theta_y) >= 1``, so
        that no wave normal has its transverse part;
        if a member's carrier lies outside the grid's frequency axis; if an
        aligned beam reaches the window's edge at the launch plane; if a member puts
        more than the budget in force of its in-band norm off the mask or outside
        the box, naming the share and the budget; if `launch_budget` is not finite
        and in ``[0, 1)``; if a member comes from outside and there is no `entrance`,
        its medium is not homogeneous
        (:func:`~solprop.translate.crystal_face.complex_outside_index`) or absorbs where
        the light is (:func:`~solprop.translate.crystal_face.refuse_absorption`), or the
        beam does not suit the grid, has light on a column at grazing, or would wrap
        round its windows
        (:func:`~solprop.translate.crystal_external.outside_amplitudes`,
        :func:`~solprop.translate.crystal_external.refuse_wrap`); if a sampled field
        does not have the shape ``(n_modes, 2, n_omega)`` of the run's grid, is stated
        in a gauge other than :data:`~solprop.crystal.gauge.GAUGE_RULE`, or has an
        energy that underflows or overflows; if a field plane does not suit the run
        (:func:`~solprop.translate.crystal_plane.refuse_planes`), lies in another
        medium than the entrance's
        (:func:`~solprop.translate.crystal_plane.refuse_another_medium`) or cannot be
        moved to its place and time
        (:func:`~solprop.translate.crystal_plane.realise_plane`); or if a member puts
        no light on the mask in the box, or
        too little to scale to its request in floating point (a
        :class:`~solprop.pulses.SpatialPulse` with nothing in the active band is
        refused before that, as a `PulseError`).
    CrystalError
        As :func:`~solprop.translate.crystal.branch_tiles`,
        :func:`~solprop.crystal.frame.frame_group_delay` and
        :func:`~solprop.crystal.labels.label_rule`.
    PulseError
        As :meth:`~solprop.pulses.SpatialPulse.build`, among them a member on a line
        or Cartesian grid with no light in the active band ("no positive forward
        flux"); and for a tilt that reaches the grid's transverse band, a
        pulse-front delay across the beam beyond half the time window, or a y tilt
        or displacement on a line.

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
    >>> realised, tables = crystal_launch_state(
    ...     CrystalLaunch.ordinary(pulse), grid, PlaneWaveGrid(), medium,
    ...     CrystalOrientation.from_wave_normal(0.4, 0.0),
    ...     frame=CrystalFrame.branch("ordinary", wavelength=1030e-9),
    ...     thresholds=thresholds)
    >>> state = realised.state
    >>> int(np.count_nonzero(state[:, 1]))  # the ordinary wave is the slow one here
    0
    >>> tables.k_z.shape  # one column, two branches, every bin
    (1, 2, 129)
    >>> weights = energy_weights(grid.n_omega, grid.dt, kind="field")
    >>> f"{0.5 * EPS0 * C * np.sum(weights * np.abs(state) ** 2):.6f} J/m^2"
    '1.000000 J/m^2'
    """
    beams = tuple(member for member in launch.members if member.beam is not None)
    if beams:
        _refuse_grids(CrystalLaunch(beams), grid, space)
    for member in launch.members:
        if member.sampled is not None:
            _refuse_samples(member.sampled, grid, space)
    _check_budget(launch_budget)
    refuse_planes(launch, grid, space)
    path, mismatch = plane_axis(launch)
    origin = next(
        (one.plane.plane.reference.clock() for one in launch.members if one.plane), None
    )
    outside, pulses = _entrance_index(launch, entrance, grid)
    refuse_another_medium(launch, entrance)
    axis = _plane_normal_axis(plane_normal_axis, frame)
    tables = (
        branch_tiles(
            medium, orientation, grid, space, frame=frame, thresholds=thresholds
        )
        if branches is None
        else branches
    )
    run = LaunchRun(
        grid=grid,
        space=space,
        medium=medium,
        orientation=orientation,
        thresholds=thresholds,
        plane_normal_axis=axis,
        tables=tables,
        beta1=frame_group_delay(
            frame, medium, orientation, separation_margin=thresholds.separation_margin
        ),
        largest_index=_largest_index(medium, grid),
        band=np.asarray(grid.active_mask),
        box=product_box(space, thresholds.product_margin),
        column_weight=np.asarray(space.spectral_weights, dtype=np.float64),
        budget=max(float(launch_budget), rounding_share(space.n_columns, grid.n_omega)),
    )
    state = np.zeros((space.n_columns, 2, grid.n_omega), dtype=np.complex128)
    condition = 1.0
    accounts: list[MemberAccount] = []
    oblique = np.zeros(grid.n_omega)
    latest = 0.0
    for member, sent in zip(launch.members, pulses, strict=True):
        if member.sampled is not None:
            amplitudes, account, member_condition = _as_sampled(member, run)
            condition = max(condition, member_condition)
        elif member.plane is not None:
            # The first plane gives the run's origin and axis, and _entrance_index
            # refuses a plane without a face.
            amplitudes, account, slanted = realise_plane(
                member,
                run,
                cast("Face", entrance),
                np.real(cast("np.ndarray", outside)),
                origin=cast("PlaneReference", origin),
                axis=cast("PlaneGeometry", path),
            )
            oblique += slanted
        elif (
            member.external is not None and entrance is not None and outside is not None
        ):
            amplitudes, account, slanted, late = _from_outside(
                member, sent, run, entrance, np.real(outside)
            )
            oblique += slanted
            latest = max(latest, late)
        else:
            amplitudes, account, member_condition = _inside(member, run)
            condition = max(condition, member_condition)
        accounts.append(account)
        state += amplitudes
    if outside is not None:
        incident = sum(account.given for account in accounts if account.crossed)
        refuse_absorption(outside, oblique, incident, grid)
    if latest > _WRAPPED_SHARE:
        logger.warning(
            "%.2g of the energy of a measured pulse launched from outside lies beyond "
            "the time window and wraps round it. If it is a noise floor, cut the "
            "record to the pulse, or subtract the noise floor and taper the dark part "
            "of a spectrum to zero; if it is a second pulse outside the window, widen "
            "the window",
            latest,
        )
    _warn_of_faint_light(beams, grid)
    removed = max(account.removed_share for account in accounts)
    realised = LaunchState(
        state,
        removed,
        condition,
        run.budget,
        tuple(accounts),
        handed_over=path is not None,
        origin=origin,
        axis=path,
        axial_mismatch=mismatch,
    )
    return realised, tables


class _OnePulse(NamedTuple):
    """One pulse of a member from outside: a member of its own, and its spectrum."""

    member: LaunchMember
    spectrum: Complex[np.ndarray, " n_omega"]


def _temporal(member: LaunchMember) -> Pulse:
    """Return the temporal pulse of a member's beam."""
    beam = member.beam
    return cast("Pulse", beam.temporal if isinstance(beam, SpatialPulse) else beam)


def _flattened(pulse: Pulse) -> list[Pulse]:
    """Return the pulses of a sum, those of a sum inside it too, or the pulse itself."""
    if isinstance(pulse, PulseSum):
        return [one for part in pulse.pulses for one in _flattened(part)]
    return [pulse]


def _single_pulses(member: LaunchMember) -> list[LaunchMember]:
    """Return a beam as one member per pulse of its sum, alike in all else."""
    beam = member.beam
    return [
        dataclasses.replace(
            member,
            beam=dataclasses.replace(beam, temporal=pulse)
            if isinstance(beam, SpatialPulse)
            else pulse,
        )
        for pulse in _flattened(_temporal(member))
    ]


@contextlib.contextmanager
def _named(one: LaunchMember, position: int, count: int) -> Iterator[None]:
    """Name the pulse of a sum of `count` that a refusal is about, in a note."""
    try:
        yield
    except (TranslationError, PulseError) as error:
        if count > 1:
            carrier = "".join(f" at {1e9 * at:.4g} nm" for at in _carriers(one))
            error.add_note(
                f"This is pulse {position + 1} of the {count} in the member's sum, a "
                f"{type(_temporal(one)).__name__}{carrier}. Each pulse of a sum is "
                "judged by its own energy."
            )
        raise


def _added(
    total: Complex[np.ndarray, "n_modes 2 n_omega"] | None,
    one: Complex[np.ndarray, "n_modes 2 n_omega"],
) -> Complex[np.ndarray, "n_modes 2 n_omega"]:
    """Add a pulse's amplitudes to those before it, in place; the first is the total."""
    if total is None:
        return one
    total += one
    return total


def _refuse_off_band(
    member: LaunchMember, spectrum: Complex[np.ndarray, "..."], run: LaunchRun
) -> None:
    """Refuse a pulse of a sum with more than half of its energy off the active band.

    A pulse with no light at all is refused later, for that.
    """
    held = share_in_band(_temporal(member), spectrum, run.grid)
    if held < _IN_BAND:
        edges = 2e9 * math.pi * C / np.asarray(run.grid.omega)[run.band]
        msg = (
            f"a pulse in a sum has only {held:.3e} of its energy in the grid's "
            f"active band, {np.min(edges):.4g} to {np.max(edges):.4g} nm: scaled to "
            "the pulse's request, that remnant would put its energy into other "
            "colours. Give a grid whose band holds the pulse, leave it out, or launch "
            "it as a member of its own (launch + launch), which scales what the band "
            "holds of it to its request"
        )
        raise TranslationError(msg)


def _warn_of_faint_light(beams: tuple[LaunchMember, ...], grid: TimeGrid) -> None:
    """Warn, once, of a measured pulse whose faint light decides that it is in the band.

    Of the pulses of the launch's sums, all admitted: the one whose two shares
    (:func:`~solprop.translate.crystal_external.measured_shares_in_band`) lie furthest
    apart, of those with one share below one half.
    """
    pulses = (_flattened(_temporal(member)) for member in beams)
    shares = [
        measured_shares_in_band(one, grid)
        for parts in pulses
        if len(parts) > 1
        for one in parts
    ]
    split = [one for one in shares if one is not None and min(one) < _IN_BAND]
    if not split:
        return
    bright, whole = max(split, key=lambda one: abs(one[0] - one[1]))
    if whole < bright:
        taken = (
            "The light below that tenth was taken as noise. If it is a real colour, "
            "give a grid whose band holds it; if it is a noise floor, subtract it, or "
            "cut the record to the pulse"
        )
    else:
        taken = (
            "The light below that tenth was taken as part of the pulse, and the "
            "brighter light outside the band is left out. If that is a real colour, "
            "give a grid whose band holds it; if the faint light is a noise floor, "
            "subtract it, or cut the record to the pulse, which then lies outside the "
            "band"
        )
    logger.warning(
        "a measured pulse in a sum has %.2g of its energy in the grid's active band by "
        "what exceeds a tenth of its peak spectral density, and %.2g by its whole "
        "record. It was launched with its full requested energy in the band. %s",
        bright,
        whole,
        taken,
    )


def _sum_energy(
    amplitudes: Complex[np.ndarray, "n_modes 2 n_omega"],
    member: LaunchMember,
    run: LaunchRun,
) -> float:
    """Return the energy of a sum of pulses; refuse one whose pulses cancel."""
    energy = float(np.sum(equal_flux_energy(amplitudes, run.grid, run.space)))
    if energy == 0.0:
        msg = (
            f"the pulses in the sum of the launch member {_name(member)} cancel: it "
            "has no light"
        )
        raise TranslationError(msg)
    return energy


def _inside(
    member: LaunchMember, run: LaunchRun
) -> tuple[Complex[np.ndarray, "n_modes 2 n_omega"], MemberAccount, float]:
    """Realise a member on a branch or as laboratory fields, each pulse alone.

    Its amplitudes and account, and the condition number of its projection (1 on a
    branch).
    """
    pulses = _single_pulses(member)
    total: Complex[np.ndarray, "n_modes 2 n_omega"] | None = None
    requested = share = 0.0
    condition = 1.0
    for position, one in enumerate(pulses):
        with _named(one, position, len(pulses)):
            amplitudes, requested, cut, found = _one_inside(
                one, run, summed=len(pulses) > 1
            )
        total = _added(total, amplitudes)
        del amplitudes  # or the next pulse would be formed beside it
        share, condition = max(share, cut), max(condition, found)
    assert total is not None  # a member has a pulse
    account = MemberAccount(
        kind=member.kind,
        given=requested if len(pulses) == 1 else _sum_energy(total, member, run),
        launched=equal_flux_energy(total, run.grid, run.space),
        reflected=0.0,
        component_energy=None,
        directions=None,
        removed_share=share,
    )
    return total, account, condition


def _one_inside(
    member: LaunchMember, run: LaunchRun, *, summed: bool
) -> tuple[Complex[np.ndarray, "n_modes 2 n_omega"], float, float, float]:
    """Realise a member of one pulse inside the crystal, steps 1 to 6.

    Its amplitudes, its request, its removed share and the condition number of its
    projection. `summed`: whether the pulse is one of a sum.
    """
    grid, tables, index = run.grid, run.tables, run.largest_index
    formed = _shape(member, grid, run.space, index)
    spectrum = np.asarray(_temporal(member).build(grid))
    if summed:
        _refuse_off_band(member, spectrum, run)
    beam = member.beam
    # A spatial beam lies on a FreeGrid: _refuse_grids keeps the plane wave's
    # beams temporal.
    free = cast("FreeGrid", run.space)
    spatial = beam if isinstance(beam, SpatialPulse) else None
    aligned = spatial is not None and _refuse_alignment(spatial, grid, free, index)
    keep = run.kept()
    condition = 1.0
    if member.label is not None:
        bins = np.arange(grid.n_omega)
        root = _roots(
            member.label, tables, run.medium, run.orientation, run.plane_normal_axis
        )
        # A bin whose root is not admitted at q = 0 names no branch. In every
        # launch the tests build and do not refuse, admitted[0] holds the whole
        # active band, so this changes nothing there and no test through the
        # constructor reaches it; it keeps a table admitted off axis but not at
        # q = 0 from naming a root it never decided.
        keep = keep & tables.admitted[0][None, :]
        if spatial is not None and spatial.propz != 0:
            carry = _carried(
                tables.k_z[:, root, bins], tables.admitted, spatial, run.beta1, grid
            )
            formed = _recentred(formed * carry[:, None, :], free)
        if spatial is not None:
            wavenumber = _normal_wavenumber(
                spatial.tilt, root, run.medium, run.orientation, grid
            )
            formed = _aligned(formed, spatial, free, wavenumber)
        share = _judged(formed, keep, member, run)
        amplitudes = np.zeros((keep.shape[0], 2, grid.n_omega), dtype=np.complex128)
        amplitudes[:, root, bins] = np.where(keep, formed[:, 0, :], 0.0)
    else:
        share = _judged(formed, keep, member, run)
        formed = np.where(keep[:, None, :], formed, 0.0)
        amplitudes, condition = _projected(formed, tables, keep)
        if spatial is not None and spatial.propz != 0:
            carry = _carried(
                tables.k_z, tables.admitted[:, None, :], spatial, run.beta1, grid
            )
            amplitudes = _recentred(amplitudes * carry, free)
        if spatial is not None:
            amplitudes = _aligned(amplitudes, spatial, free, None)
    if aligned:
        beam = cast("SpatialPulse", spatial)
        refuse_window_edge(
            amplitudes,
            grid,
            free,
            beam=f"displaced by {beam.displacement} m and tilted by {beam.tilt}",
            plane="launch plane",
        )
    requested = _energy(spectrum[0, 0], grid)
    return _scaled(amplitudes, requested, member, run), requested, share, condition


def _refuse_samples(
    sampled: SampledLaunch, grid: TimeGrid, space: PlaneWaveGrid | FreeGrid
) -> None:
    """Refuse a sampled field on another grid, or branches in another gauge."""
    expected = (space.n_columns, 2, grid.n_omega)
    if sampled.samples.shape != expected:
        msg = (
            f"the sampled {sampled.kind} have shape {sampled.samples.shape}, and the "
            f"run's grid takes {expected}: (n_modes, 2, n_omega), its transverse "
            "columns and its frequency bins as they are stored"
        )
        raise TranslationError(msg)
    if sampled.kind == "branches" and sampled.gauge != GAUGE_RULE:
        msg = (
            f"the sampled branches are stated in the gauge {sampled.gauge!r}, and this "
            f"code's is {GAUGE_RULE!r}: the signs of the two may differ, so give "
            "branches in this gauge, or the laboratory fields, "
            "CrystalLaunch.sampled(fields=...)"
        )
        raise TranslationError(msg)


def _as_sampled(
    member: LaunchMember, run: LaunchRun
) -> tuple[Complex[np.ndarray, "n_modes 2 n_omega"], MemberAccount, float]:
    """Realise a sampled field as given: cut at the mask and the box, never rescaled.

    Its amplitudes and account, and the condition number of its projection (1 for
    branch amplitudes).
    """
    grid, space = run.grid, run.space
    sampled = cast("SampledLaunch", member.sampled)
    amplitudes = sampled.samples
    if sampled.convention == "optics":
        amplitudes = fourier.spectrum_to_internal(amplitudes, kind=grid.kind)
    keep = run.kept()
    share = _sampled_share(amplitudes, keep, sampled.kind, run)
    condition = 1.0
    if sampled.kind == "fields":
        amplitudes, condition = _projected(amplitudes, run.tables, run.tables.admitted)
    given = float(np.sum(equal_flux_energy(amplitudes, grid, space)))
    amplitudes = np.where(keep[:, None, :], amplitudes, 0.0)
    account = MemberAccount(
        kind=member.kind,
        given=given,
        launched=equal_flux_energy(amplitudes, grid, space),
        reflected=0.0,
        component_energy=None,
        directions=None,
        removed_share=share,
    )
    return amplitudes, account, condition


def _sampled_share(
    samples: Complex[np.ndarray, "n_modes 2 n_omega"],
    keep: Bool[np.ndarray, "n_modes n_omega"],
    kind: str,
    run: LaunchRun,
) -> float:
    """Return the share of the samples' squared norm off `keep`, within the budget.

    Weighted as an energy and over every bin: nothing is rescaled afterwards, so
    light outside the active band would otherwise be lost unreported.
    """

    def _energy(where: Bool[np.ndarray, "n_modes n_omega"]) -> float:
        part = np.where(where[:, None, :], samples, 0.0)
        return float(np.sum(equal_flux_energy(part, run.grid, run.space)))

    with np.errstate(over="ignore"):  # refused by name just below
        total = _energy(np.ones_like(keep))
    if not 0.0 < total < math.inf:
        msg = (
            f"the squared norm of the sampled {kind}, {total}, under- or overflows, "
            "so their energy cannot be counted in floating point: check their unit, V/m"
        )
        raise TranslationError(msg)
    share = _energy(~keep) / total
    if share > run.budget:
        # The three places add up to the share.
        band, box = run.band[None, :], run.box[:, None]
        masked = _energy(~keep & band & box) / total
        if 2.0 * masked >= share:
            remedy = (
                "lower cutoff_fraction, where a branch is cut off (the construction "
                "report gives each branch's reach), as another grid does not help"
            )
        else:
            remedy = "sample the field on a grid whose band and box hold it"
        msg = (
            f"the sampled {kind} put {share:.3e} of their squared norm where the "
            f"run holds no light, above the launch budget of {run.budget:.3e}: "
            f"{_energy(~keep & ~band) / total:.3e} outside the active band, "
            f"{_energy(~keep & band & ~box) / total:.3e} outside the product box, and "
            f"{masked:.3e} on samples inside both that "
            "the mask removes (below cutoff, crowded or evanescent). Those samples "
            "are zeroed and a sampled launch is never rescaled to make up for them: "
            f"{remedy}, or state a larger launch_budget"
        )
        raise TranslationError(msg)
    return share


def _entrance_index(
    launch: CrystalLaunch, entrance: Face | None, grid: TimeGrid
) -> tuple[Complex[np.ndarray, " n_omega"] | None, list[list[_OnePulse]]]:
    """Return the entrance's outside index per bin, or None if no member crosses it.

    And, for each member of the launch, the pulses it sends from outside, each built
    here once: none for a member that is not a beam from outside.
    """
    beams = any(member.external is not None for member in launch.members)
    planes = [member.plane.plane for member in launch.members if member.plane]
    if not beams and not planes:
        return None, [[] for _ in launch.members]
    if entrance is None:
        msg = (
            "the launch has a member from outside or a field plane, which enters "
            "through the crystal's entrance face: state it, entrance=Face(...) with "
            "the outside medium and the face's model"
        )
        raise TranslationError(msg)
    pulses = [
        [
            _OnePulse(one, pulse_spectrum(_temporal(one), grid))
            for one in _single_pulses(member)
        ]
        if member.external is not None
        else []
        for member in launch.members
    ]
    fields = [plane.samples for plane in planes]
    fields += [one.spectrum[None, None] for sent in pulses for one in sent]
    lit = np.zeros(grid.n_omega, dtype=bool)
    for one in fields:
        power = np.max(np.abs(one) ** 2, axis=(0, 1))
        lit |= power > LIT_BIN * np.max(power)
    return complex_outside_index(entrance.outside, grid, lit=lit), pulses


def _from_outside(
    member: LaunchMember,
    pulses: list[_OnePulse],
    run: LaunchRun,
    entrance: Face,
    index: Float[np.ndarray, " n_omega"],
) -> tuple[
    Complex[np.ndarray, "n_modes 2 n_omega"],
    MemberAccount,
    Float[np.ndarray, " n_omega"],
    float,
]:
    """Realise a member from outside (SEP 62 4.5): its amplitudes and its account.

    Each of its `pulses` is formed, judged and scaled alone, before the face. Also the
    :func:`~solprop.translate.crystal_face.oblique_energy` of its light there, and the
    largest share of a pulse's measured data beyond the time window. `index` is the
    outside medium's per bin.
    """
    grid, space = run.grid, run.space
    beam = member.beam
    beta1 = 0.0  # a beam at its waist takes no frame
    if isinstance(beam, SpatialPulse) and beam.propz != 0.0:
        beta1 = outside_group_delay(entrance.outside, grid)
    keep = run.kept()
    incident: Complex[np.ndarray, "n_modes 2 n_omega"] | None = None
    requested = share = late = 0.0
    for position, (one, spectrum) in enumerate(pulses):
        with _named(one, position, len(pulses)):
            if len(pulses) > 1:
                _refuse_off_band(one, spectrum, run)
            formed = outside_amplitudes(one, grid, space, index, beta1, spectrum)
            lost, beyond = share_on_no_column(
                one, formed, grid, space, index, beta1, run.budget, spectrum
            )
            cut = _judged(formed, keep, one, run, unreached=lost)
            formed = np.where(keep[:, None, :], formed, 0.0)
            # The energy is requested before the face, so it is set there.
            requested = _energy(spectrum, grid)
            formed = _scaled(formed, requested, one, run)
        incident = _added(incident, formed)
        share, late = max(share, cut), max(late, beyond)
    assert incident is not None  # a member has a pulse
    given = requested if len(pulses) == 1 else _sum_energy(incident, member, run)
    reading = component_energy(incident, index, grid, space)
    slanted = oblique_energy(incident, index, grid, space)
    amplitudes, reflected = cross_face(incident, run, entrance, index)
    account = MemberAccount(
        kind=member.kind,
        given=given,
        launched=equal_flux_energy(amplitudes, grid, space),
        reflected=reflected,
        component_energy=reading,
        directions=_directions(member, run, entrance.outside),
        removed_share=share,
    )
    return amplitudes, account, slanted, late


def _directions(
    member: LaunchMember, run: LaunchRun, outside: SpatialMedium
) -> Float[np.ndarray, "n_carriers 2 3"]:
    """Return each branch's unit wave normal inside, at each carrier of a member.

    Of the beam's axis, whose transverse wavevector ``n_a (omega / c) (sin(theta_x),
    sin(theta_y))`` the face conserves. NaN at a carrier outside the active band,
    where neither medium is evaluated, or whose axis is off the crystal's mask.
    """
    external = cast("ExternalBeam", member.external)
    wavelengths = _carriers(member)
    omega = 2.0 * math.pi * C / np.array(wavelengths, dtype=np.float64)
    directions = np.full((omega.size, 2, 3), np.nan)
    active = np.asarray(run.grid.omega)[active_bins(run.grid)]
    held = np.flatnonzero((omega >= np.min(active)) & (omega <= np.max(active)))
    if held.size == 0:
        return directions
    omega = omega[held]
    along = np.real(outside.index(omega)) * omega / C
    q_x, q_y = (along * math.sin(tilt) for tilt in external.angle)
    solved = masked_branches(
        run.medium.permittivity_lab(omega, run.orientation),
        omega,
        q_x,
        q_y,
        separation_margin=run.thresholds.separation_margin,
        cutoff_fraction=run.thresholds.cutoff_fraction,
    )
    k_z = np.where(solved.admitted[:, None], solved.branches.k_z, np.nan)
    wave = np.stack(np.broadcast_arrays(q_x[:, None], q_y[:, None], k_z), axis=-1)
    directions[held] = wave / np.linalg.norm(wave, axis=-1, keepdims=True)
    return directions


def _refuse_grids(launch: CrystalLaunch, grid: TimeGrid, space: object) -> None:
    """Refuse a beam unsuited to the space, or a carrier off the grid's axis."""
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
        _refuse_carriers(member, grid)


def _carriers(member: LaunchMember) -> list[float]:
    """Return the carrier wavelengths of a beam's pulses that have one, m.

    A shaped pulse's (Gaussian, sech or custom), each member's of a pulse sum; a
    measured pulse has no single carrier its build places, and is left out.
    """
    return [
        float(pulse.wavelength)
        for pulse in _flattened(_temporal(member))
        if isinstance(pulse, ShapedPulse)
    ]


def _refuse_carriers(member: LaunchMember, grid: TimeGrid) -> None:
    """Refuse a member whose carrier lies beyond the grid's frequency axis.

    Built on the grid's time samples, such a carrier aliases to a lower frequency,
    which can lie inside the active band, and would be launched there at the full
    request.
    """
    omega = np.asarray(grid.omega)
    lowest, highest = float(np.min(omega)), float(np.max(omega))
    for wavelength in _carriers(member):
        carrier = 2.0 * math.pi * C / wavelength
        if not lowest <= carrier <= highest:
            msg = (
                f"the launch member {_name(member)} has a carrier at "
                f"{wavelength:.4g} m ({carrier:.4g} rad/s), outside the grid's "
                f"frequency axis, {lowest:.4g} to {highest:.4g} rad/s (wavelengths "
                f"from {2.0 * math.pi * C / highest:.4g} m up): sampled on this grid "
                "it would alias to another frequency; give a grid whose axis holds "
                "it, or move the carrier inside it"
            )
            raise TranslationError(msg)


def _name(member: LaunchMember) -> str:
    """Return a beam's name in a message: its label, its origin or its fields."""
    if member.kind == "external":
        return "from outside"
    return "of laboratory fields" if member.kind == "fields" else f"on {member.label!r}"


def _largest_index(medium: CrystalMedium, grid: TimeGrid) -> float:
    """Return the crystal's largest principal index at the grid's reference.

    On an envelope grid whose carrier was moved onto the frequency lattice this is the
    moved reference, within half a bin of the requested one, so the index (and what
    is read from it: the waist's medium and the alignment refusals' thresholds)
    differs from the index at the requested reference by ``dn/domega`` times at most
    half a bin.
    """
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
    beam = cast("SpatialPulse | Pulse", member.beam)
    if isinstance(beam, SpatialPulse):
        # A FreeGrid here: _refuse_grids keeps the plane wave's beams temporal.
        assert isinstance(space, FreeGrid)
        waist = dataclasses.replace(
            beam, tilt=(0.0, 0.0), displacement=(0.0, 0.0), propz=0.0
        )
        return waist.build(grid, space, medium=SpatialMedium(material=complex(index)))
    temporal = beam.build(grid)
    shape = np.shape(temporal)
    if shape != (1, 1, grid.n_omega):
        msg = (
            f"the launch member {_name(member)} has a temporal pulse whose spectrum "
            f"has shape {shape}, not (1, 1, {grid.n_omega}): the plane wave takes one "
            "scalar spectrum per member and its polarisation from the launch, the "
            "branch's own (CrystalLaunch.branch and its shorthands) or laboratory "
            "fields' (CrystalLaunch.fields(pulse, jones=(x, y))); give each "
            "polarisation as a member of its own"
        )
        raise TranslationError(msg)
    if member.jones is None:
        return np.array(temporal, dtype=np.complex128)
    jones = np.asarray(member.jones, dtype=np.complex128)
    jones = fourier.to_internal(jones / np.linalg.norm(jones))
    return jones[None, :, None] * temporal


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
    the grid's transverse band, a pulse-front delay over half the time window, and a y
    tilt or displacement on a line.
    """
    medium = SpatialMedium(material=complex(index))
    return beam_is_moved(beam, grid, space, medium, 0.0)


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


def _normal_wavenumber(
    tilt: tuple[float, float],
    root: Int[np.ndarray, " n_omega"],
    medium: CrystalMedium,
    orientation: CrystalOrientation,
    grid: TimeGrid,
) -> Float[np.ndarray, " n_omega"]:
    """Return a root's wavenumber along a tilt's wave normal at each bin, rad/m.

    The wave normal is ``s = (sin(theta_x), sin(theta_y), sqrt(1 - sin^2(theta_x) -
    sin^2(theta_y)))``, whose transverse part is the one
    :class:`~solprop.pulses.SpatialPulse` gives a tilt. Along ``s`` the inverse
    squared phase indices ``1 / n^2`` are the eigenvalues of the laboratory inverse
    permittivity restricted to the plane normal to ``s`` (``D`` lies in it): the
    smaller eigenvalue is the slow root's (root 0), the larger the fast one's,
    whatever the crystal's class. The wavenumber is ``n_j(s) omega / c`` on the
    root `root` names at each bin, so that the transverse wavevector
    ``n_j(s) (omega / c) sin(theta)`` puts the branch's wave normal at the tilt.
    Zero outside the active band, where no branch is solved and the launch keeps
    nothing.
    """
    sines = np.sin(np.asarray(tilt, dtype=np.float64))
    axial = 1.0 - float(np.sum(sines**2))
    if axial <= 0.0:
        msg = (
            f"a tilt of {tilt} rad has sin^2(theta_x) + sin^2(theta_y) >= 1: no wave "
            "normal has that transverse part; tilt less"
        )
        raise TranslationError(msg)
    normal = np.array([*sines, math.sqrt(axial)])
    # The two rows after the first of V^T in the SVD of s: an orthonormal basis of
    # the plane normal to s.
    plane = np.linalg.svd(normal[None, :])[2][1:]
    active = active_bins(grid)
    omega = np.asarray(grid.omega)[active]
    inverse = np.linalg.inv(medium.permittivity_lab(omega, orientation))
    eigenvalues = np.linalg.eigvalsh(plane @ inverse @ plane.T)
    index = 1.0 / np.sqrt(eigenvalues[np.arange(active.size), root[active]])
    wavenumber = np.zeros(grid.n_omega)
    wavenumber[active] = index * omega / C
    return wavenumber


def _aligned(
    field: Complex[np.ndarray, "n_modes n_pol n_omega"],
    beam: SpatialPulse,
    space: FreeGrid,
    wavenumber: Float[np.ndarray, " n_omega"] | None,
) -> Complex[np.ndarray, "n_modes n_pol n_omega"]:
    """Tilt a launch-plane field with its root's ``k``, then displace it.

    ``wavenumber`` is the member's root's wavenumber along the tilt's wave normal at
    each bin (:func:`_normal_wavenumber`), rad/m; ``None`` for a laboratory-field
    member, which takes no tilt. As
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


def launch_budget_refusal(launch_budget: object) -> str | None:
    """Return why a launch budget is refused, or ``None`` for a valid one.

    A valid budget is a real number (a :class:`numbers.Real`, ``bool`` excluded) in
    ``[0, 1)``, which excludes NaN and infinities. The driver and the launch's
    realisation refuse with this one message, each with its own error class.

    Parameters
    ----------
    launch_budget : object
        The launch budget as given.

    Returns
    -------
    str or None
        The refusal's message, naming the value; ``None`` if it is valid.

    Examples
    --------
    >>> from fractions import Fraction
    >>> from solprop.translate.crystal_launch import launch_budget_refusal
    >>> launch_budget_refusal(1e-6) is None, launch_budget_refusal(Fraction(1, 10))
    (True, None)
    >>> launch_budget_refusal(True)
    'launch_budget must be a finite real number in [0, 1), got True'
    """
    if (
        isinstance(launch_budget, bool)
        or not isinstance(launch_budget, numbers.Real)
        or not 0.0 <= float(launch_budget) < 1.0
    ):
        return (
            f"launch_budget must be a finite real number in [0, 1), got "
            f"{launch_budget!r}"
        )
    return None


def _check_budget(launch_budget: object) -> None:
    """Refuse a launch budget that is not a real share in ``[0, 1)``."""
    reason = launch_budget_refusal(launch_budget)
    if reason is not None:
        raise TranslationError(reason)


def _judged(
    formed: Complex[np.ndarray, "n_modes n_pol n_omega"],
    keep: Bool[np.ndarray, "n_modes n_omega"],
    member: LaunchMember,
    run: LaunchRun,
    *,
    unreached: float = 0.0,
) -> float:
    """Return a member's in-band share off `keep`, refusing it above the budget.

    `unreached` is the share of a beam from outside on no column, which counts as
    outside the box; `formed` is the rest of it.

    The share of the box's outside is formed only for a refused member, whose remedy
    it chooses.
    """
    cut = removed_share(formed, keep, run.band, run.grid, run.column_weight)
    share = unreached + (1.0 - unreached) * cut
    if share > run.budget:
        inside = np.broadcast_to(run.box[:, None], keep.shape)
        cut = removed_share(formed, inside, run.band, run.grid, run.column_weight)
        outside = unreached + (1.0 - unreached) * cut
        _refuse_share(share, run.budget, member, outside=outside)
    return share


def _refuse_share(
    share: float, budget: float, member: LaunchMember, *, outside: float
) -> None:
    """Refuse a member that puts more than the budget off the mask or box.

    `outside` is the share of the formed field's in-band norm outside the product
    box. The remedy is the box's when `outside` is at least half the share; else the
    mask's, whose samples inside the box the cutoff fraction or the separation
    margin remove.
    """
    lean = "tilt" if member.external is None else "angle"
    article = "a" if member.external is None else "an"
    if 2.0 * outside >= share:
        remedy = (
            f"{outside:.3e} of it lies outside the product box: sample each "
            "transverse axis more finely, widen the waist against the spacing, "
            "or raise product_margin (a Gaussian of waist w puts about "
            "erfc(product_margin pi w / (sqrt(2) dx)) beyond the box per axis); "
            f"{article} {lean} moves the beam's spectrum towards the box's edge, so "
            "reduce it; or state a larger launch_budget"
        )
    else:
        remedy = (
            f"{outside:.3e} of it lies outside the product box and the rest on "
            "samples inside it that the mask removes: a branch is cut off there (the "
            "cutoff fraction, or a crowded or evanescent sample), and one sample mask "
            "serves both branches, so the other is cut with it. Lower cutoff_fraction "
            "(the construction report gives each branch's reach), reduce the "
            f"{lean}, widen the waist, or state a larger launch_budget: finer "
            "sampling does not help"
        )
    msg = (
        f"the launch member {_name(member)} puts {share:.3e} of its field norm in "
        "the active band off the sample mask (below cutoff, crowded or evanescent) "
        f"or outside the product box, above the launch budget of {budget:.3e}: "
        f"{remedy}"
    )
    raise TranslationError(msg)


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


def _energy(spectrum: Complex[np.ndarray, " n_omega"], grid: TimeGrid) -> float:
    """Return a pulse's requested energy: that of its built spectrum."""
    return float(fourier.energy_omega(spectrum, grid.dt, kind=grid.kind))


def _scaled(
    amplitudes: Complex[np.ndarray, "n_modes 2 n_omega"],
    target: float,
    member: LaunchMember,
    run: LaunchRun,
) -> Complex[np.ndarray, "n_modes 2 n_omega"]:
    """Scale a member's equal-flux amplitudes to its requested energy (step 6)."""
    grid, unit = run.grid, _energy_unit(run.space)
    weights = fourier.energy_weights(grid.n_omega, grid.dt, kind=grid.kind)
    measured = _equal_flux_energy(amplitudes, run.column_weight, weights)
    # A remnant on the mask so small that the factor overflows (a subnormal energy)
    # cannot be launched either, as SpatialPulse.build's flux underflows to none there;
    # but it is light, and the refusal says how much.
    factor = math.sqrt(target / measured) if measured > 0.0 else math.inf
    if measured > 0.0 and not math.isfinite(factor):
        msg = (
            f"the launch member {_name(member)} keeps an in-band energy of "
            f"{measured:.3e} {unit} on the sample mask in the product box, too little "
            f"to rescale to its requested energy of {target:.3e} {unit}: the factor "
            "overflows. Its band or its transverse shape almost misses the crystal's "
            "propagating samples"
        )
        raise TranslationError(msg)
    if not math.isfinite(factor):
        msg = (
            f"the launch member {_name(member)} puts no light on the sample mask in "
            "the product box: its band or its transverse shape misses the crystal's "
            "propagating samples"
        )
        raise TranslationError(msg)
    return amplitudes * factor


def _energy_unit(space: object) -> str:
    """Return the unit of a crystal run's energies on `space`'s kind."""
    if isinstance(space, PlaneWaveGrid):
        return "J/m^2"  # a fluence
    return "J/m" if isinstance(space, LineGrid) else "J"  # per metre of y, or J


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
