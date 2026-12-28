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
   the grid's band, a pulse-front delay across the beam beyond half the time window,
   a y tilt or displacement on a line, and an aligned beam whose launch-plane
   fluence reaches the window's edge (above ``1e-6`` of its peak, read on the
   branch amplitudes).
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

The members are then summed; each is normalised alone, so two members on one branch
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

# The alignment checks and edge test are SpatialPulse's own: a crystal launch is
# refused exactly where SpatialPulse would refuse the same beam, by the same code,
# rather than by a copy that could drift from it.
from solprop.pulses import (
    Pulse,
    PulseSum,
    ShapedPulse,
    SpatialPulse,
    beam_is_moved,
    reaches_window_edge,
    rounding_share,
)
from solprop.spatial import SpatialMedium
from solprop.translate.crystal import (
    TILE_SAMPLES,
    BranchTables,
    branch_tiles,
    product_box,
)
from solprop.translate.masks import build_masks

__all__ = ["LaunchState", "crystal_launch_state", "launch_budget_refusal"]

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
        norm in the active band that was zeroed off the mask or outside the box;
        at most `budget`. Each member was then rescaled to its requested energy.
    condition : float
        The largest 2 x 2 condition number of ``F_xy`` used to project a
        laboratory-field member; 1.0 if there is none.
    budget : float
        The budget in force: the larger of the stated launch budget and
        :func:`~solprop.pulses.rounding_share` of the grid.
    """

    state: Complex[np.ndarray, "n_modes 2 n_omega"]
    removed_share: float
    condition: float
    budget: float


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
    amplitudes and, with `propz`, the exponent and its exponential; at most about
    190 B per column and bin, counted from the array sizes.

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
        band that may lie off the mask or outside the box, to be zeroed before the
        member is rescaled to its request; finite, in ``[0, 1)``. The budget in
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

    Returns
    -------
    LaunchState
        The amplitudes, the largest removed share and the largest condition number.
        It holds no branch table.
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
        and in ``[0, 1)``; or if a member puts no light on the mask in the box, or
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
    budget = max(float(launch_budget), rounding_share(space.n_columns, grid.n_omega))
    band = np.asarray(build_masks(grid).active_mask) & (np.asarray(grid.omega) > 0.0)
    index = _largest_index(medium, grid)
    state = np.zeros((space.n_columns, 2, grid.n_omega), dtype=np.complex128)
    removed, condition = 0.0, 1.0
    bins = np.arange(grid.n_omega)
    for member in launch.members:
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
            # A bin whose root is not admitted at q = 0 names no branch. In every
            # launch the tests build and do not refuse, admitted[0] holds the whole
            # active band, so this changes nothing there and no test through the
            # constructor reaches it; it keeps a table admitted off axis but not at
            # q = 0 from naming a root it never decided.
            keep = kept & tables.admitted[0][None, :]
            if spatial is not None and spatial.propz != 0:
                carry = _carried(
                    tables.k_z[:, root, bins], tables.admitted, spatial, beta1, grid
                )
                formed = _recentred(formed * carry[:, None, :], free)
            if spatial is not None:
                wavenumber = _normal_wavenumber(
                    spatial.tilt, root, medium, orientation, grid
                )
                formed = _aligned(formed, spatial, free, wavenumber)
            share = _judged(
                formed, keep, band, box, grid, column_weight, budget, member
            )
            amplitudes = np.zeros_like(state)
            amplitudes[:, root, bins] = np.where(keep, formed[:, 0, :], 0.0)
        else:
            share = _judged(
                formed, keep, band, box, grid, column_weight, budget, member
            )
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
        state += _scaled(amplitudes, member, grid, column_weight, _energy_unit(space))
    return LaunchState(state, removed, condition, budget), tables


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


def _carriers(beam: SpatialPulse | Pulse) -> list[float]:
    """Return the carrier wavelengths of a beam that has them, m.

    A shaped pulse's (Gaussian, sech or custom), each member's of a pulse sum; a
    measured pulse has no single carrier its build places, and is left out.
    """
    temporal = beam.temporal if isinstance(beam, SpatialPulse) else beam
    if isinstance(temporal, PulseSum):
        return [one for pulse in temporal.pulses for one in _carriers(pulse)]
    if isinstance(temporal, ShapedPulse):
        return [float(temporal.wavelength)]
    return []


def _refuse_carriers(member: LaunchMember, grid: TimeGrid) -> None:
    """Refuse a member whose carrier lies beyond the grid's frequency axis.

    Built on the grid's time samples, such a carrier aliases to a lower frequency,
    which can lie inside the active band, and would be launched there at the full
    request.
    """
    omega = np.asarray(grid.omega)
    lowest, highest = float(np.min(omega)), float(np.max(omega))
    for wavelength in _carriers(cast("SpatialPulse | Pulse", member.beam)):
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
    """Return a member's name in a message: its label, or the laboratory fields."""
    return "of laboratory fields" if member.label is None else f"on {member.label!r}"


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
    the grid's band, a pulse-front delay over half the time window, and a y tilt or
    displacement on a line.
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
    active = np.flatnonzero(build_masks(grid).active_mask)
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
    if reaches_window_edge(fluence, space):
        msg = (
            f"the beam, displaced by {beam.displacement} m and tilted by {beam.tilt} "
            "rad, reaches the window's edge at the launch plane: keep it inside the "
            "window or widen the grid"
        )
        raise TranslationError(msg)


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


def _judged(  # noqa: PLR0917 - a private helper called positionally
    formed: Complex[np.ndarray, "n_modes n_pol n_omega"],
    keep: Bool[np.ndarray, "n_modes n_omega"],
    band: Bool[np.ndarray, " n_omega"],
    box: Bool[np.ndarray, " n_modes"],
    grid: TimeGrid,
    column_weight: Float[np.ndarray, " n_modes"],
    budget: float,
    member: LaunchMember,
) -> float:
    """Return a member's in-band share off `keep`, refusing it above `budget`.

    The share of the box's outside is formed only for a refused member, whose remedy
    it chooses.
    """
    share = _removed_share(formed, keep, band, grid, column_weight)
    if share > budget:
        inside = np.broadcast_to(box[:, None], keep.shape)
        outside = _removed_share(formed, inside, band, grid, column_weight)
        _refuse_share(share, budget, member, outside=outside)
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
    if 2.0 * outside >= share:
        remedy = (
            f"{outside:.3e} of it lies outside the product box: sample each "
            "transverse axis more finely, widen the waist against the spacing, "
            "or raise product_margin (a Gaussian of waist w puts about "
            "erfc(product_margin pi w / (sqrt(2) dx)) beyond the box per axis); "
            "a tilt moves the beam's spectrum towards the box's edge, so reduce "
            "it; or state a larger launch_budget"
        )
    else:
        remedy = (
            f"{outside:.3e} of it lies outside the product box and the rest on "
            "samples inside it that the mask removes: a branch is cut off "
            "there (the cutoff fraction, or a crowded or evanescent sample), "
            "which a tilt beyond the branch's reach under the mask also meets; "
            "lower cutoff_fraction (the construction report gives each "
            "branch's reach) or reduce the tilt, as finer sampling does not "
            "help"
        )
    msg = (
        f"the launch member {_name(member)} puts {share:.3e} of its field norm in "
        "the active band off the sample mask (below cutoff, crowded or evanescent) "
        f"or outside the product box, above the launch budget of {budget:.3e}: "
        f"{remedy}"
    )
    raise TranslationError(msg)


def _removed_share(
    field: Complex[np.ndarray, "n_modes n_pol n_omega"],
    keep: Bool[np.ndarray, "n_modes n_omega"],
    band: Bool[np.ndarray, " n_omega"],
    grid: TimeGrid,
    column_weight: Float[np.ndarray, " n_modes"],
) -> float:
    """Return the share of the weighted squared norm in `band` that lies off `keep`.

    ``sum_c w_c sum_b w_b sum_pol |field|^2`` over the bins of `band`, with ``w_b``
    the grid's energy weights by its kind, as
    :meth:`~solprop.pulses.SpatialPulse.build` judges its nonpropagating columns
    against its in-band norm: what lies outside the band is cut and not judged. Zero
    for a field with no norm there.
    """
    weights = fourier.energy_weights(grid.n_omega, grid.dt, kind=grid.kind)
    norm = column_weight[:, None] * weights[None, :] * np.sum(np.abs(field) ** 2, 1)
    total = float(np.sum(norm[:, band]))
    if total == 0.0:
        return 0.0
    return float(np.sum(norm[~keep & band[None, :]])) / total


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
    unit: str,
) -> Complex[np.ndarray, "n_modes 2 n_omega"]:
    """Scale a member's amplitudes to its requested energy (step 6).

    `unit` is the unit of the run's energies, for the refusal's text.
    """
    beam = cast("SpatialPulse | Pulse", member.beam)
    temporal = (beam.temporal if isinstance(beam, SpatialPulse) else beam).build(grid)
    target = float(fourier.energy_omega(temporal[0, 0], grid.dt, kind=grid.kind))
    weights = fourier.energy_weights(grid.n_omega, grid.dt, kind=grid.kind)
    measured = _equal_flux_energy(amplitudes, column_weight, weights)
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
