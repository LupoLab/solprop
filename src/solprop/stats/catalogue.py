# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The catalogue of plane statistics: one :class:`StatDefinition` per name.

- :data:`CATALOGUE`: every statistic solprop knows, keyed by name, with its shape,
  unit, requirements, weighting and reference evaluator.
- The name sets derived from it, which the spec, the backends, the output capability
  and the general modal route read: :data:`GENERAL_MODAL_ACCESSORS`,
  :data:`WITHHELD_WITH_A_FLOW`, :data:`ACCESSOR_ADVICE`,
  :data:`METRIC_WEIGHTED_STATISTICS`, :data:`PROFILE_STATISTICS`,
  :data:`ON_AXIS_PLASMA_STATISTICS` and :data:`PLASMA_INTEGRATION_STATISTICS`.
- The crystal route's admission (SEP 8 section 6.5): :data:`CRYSTAL_STATISTICS`,
  :data:`CRYSTAL_PLANE_WAVE_REFUSED`, :data:`CRYSTAL_ENVELOPE_REFUSED`,
  :data:`CRYSTAL_REFUSALS` and :func:`crystal_refusal`;
  :data:`ABSORBED_ENERGY_CHANNELS` names the entries of ``absorbed_energy``.
"""

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Literal

import numpy as np

from solprop.exceptions import GridError
from solprop.stats.definitions import (
    analytic_flux,
    edge_energy,
    energy,
    energy_window,
    fwhm_t,
    fwhm_t_outer,
    omega0,
    peak_power,
    peak_power_total,
    peak_power_window,
    physical_energy,
    spectral_flux,
)

__all__ = [
    "ABSORBED_ENERGY_CHANNELS",
    "ACCESSOR_ADVICE",
    "CATALOGUE",
    "CRYSTAL_ENVELOPE_REFUSED",
    "CRYSTAL_PLANE_WAVE_REFUSED",
    "CRYSTAL_REFUSALS",
    "CRYSTAL_SHAPES",
    "CRYSTAL_STATISTICS",
    "GENERAL_MODAL_ACCESSORS",
    "METRIC_WEIGHTED_STATISTICS",
    "ON_AXIS_PLASMA_STATISTICS",
    "PLASMA_INTEGRATION_STATISTICS",
    "PROFILE_STATISTICS",
    "WITHHELD_WITH_A_FLOW",
    "StatDefinition",
    "crystal_only_refusal",
    "crystal_refusal",
]


@dataclass(frozen=True)
class StatDefinition:
    """What one statistic is called, what it returns and what it needs.

    Attributes
    ----------
    name : str
        Key the statistic is stored under.
    summary : str
        One line saying what the number is, used by the manual page.
    shape : str
        Shape of the value in the standard axis names, ``'()'`` for a scalar.
    units : str
        SI units of the value.
    requires : tuple
        What :func:`~solprop.stats.collect` must be given for this statistic:
        ``'windows'``, ``'edges'`` (a general guide's edge bands, SEP 55),
        ``'modes'``, the name of a z-profile, ``'spatial_geometry'``, the
        far-field tables ``'apertures'`` and ``'regions'`` of the spec, or
        ``'separable_operator'``, the run's linear operator, which only a backend holds.
    backend : bool
        Whether only a backend can compute it. These are the statistics of quantities
        the saved field does not carry -- the electron density, the ionisation rate, the
        on-axis intensity, the quadrature error -- which a backend forms from its own
        buffers in one pass. :func:`~solprop.stats.collect` refuses them by name rather
        than pulling the state back across the seam to reconstruct them.
    between_planes : bool
        Whether a backend can also evaluate it *between* save planes, from what an
        accepted step already leaves behind, for the periodic channel of
        :attr:`~solprop.stats.StatsSpec.periodic`. What disqualifies a statistic is cost
        per step, not difficulty: ``zdw`` needs a root search per mode, and paying that
        on every step would cost a large share of the step; ``peak_intensity`` is in the
        subset because its on-axis matrix is built once and rescaled rather than
        rebuilt. :class:`~solprop.stats.StatsSpec` refuses a periodic name without it,
        by name.
    evaluate : collections.abc.Callable or None
        The function :func:`~solprop.stats.collect` forms it with from a saved plane's
        field: called ``(grid, field)``, with the spec's windows when it requires them,
        or with ``metric=`` when it is metric-weighted; ``None`` for one formed
        otherwise.
    metric : bool
        Whether its value depends on the basis's flux metric
        (:data:`~solprop.stats.catalogue.METRIC_WEIGHTED_STATISTICS`).
    weight : {'poynting', 'unit'} or None
        How it depends on the modal power weight: ``'poynting'`` for one a backend forms
        in its weighted Poynting pass, ``'unit'`` for a general modal statistic valid
        only under the constant weight (:func:`~solprop.stats.weight_refusal_for`).
    profile : bool
        Whether it reads the z-profile of its own name
        (:data:`~solprop.stats.catalogue.PROFILE_STATISTICS`).
    plasma : {'on_axis', 'integration'} or None
        Its family of plasma statistics
        (:data:`~solprop.stats.catalogue.ON_AXIS_PLASMA_STATISTICS`,
        :data:`~solprop.stats.catalogue.PLASMA_INTEGRATION_STATISTICS`).
    general : {'admitted', 'no_flow', 'diagnostic', 'medium'} or None
        How a general modal basis treats it: admitted, admitted unless the block couples
        (:data:`~solprop.stats.catalogue.WITHHELD_WITH_A_FLOW`), a step diagnostic the
        basis does not decide, refused because the guide has no gas fill or spatial
        geometry, or (``None``) refused because of the basis.
    advice : str or None
        What to use instead on a general modal basis
        (:data:`~solprop.stats.catalogue.ACCESSOR_ADVICE`).

    Examples
    --------
    >>> from solprop.stats import CATALOGUE
    >>> CATALOGUE["energy"].units, CATALOGUE["energy"].shape
    ('J', '(n_modes, n_pol); () for spatial beams and on the crystal route')
    >>> CATALOGUE["electron_density"].backend
    True
    >>> CATALOGUE["energy"].between_planes, CATALOGUE["zdw"].between_planes
    (True, False)
    """

    name: str
    summary: str
    shape: str
    units: str
    requires: tuple[str, ...] = ()
    backend: bool = False
    between_planes: bool = False
    evaluate: Callable[..., np.ndarray] | None = field(
        default=None, repr=False, compare=False
    )
    metric: bool = False
    weight: Literal["poynting", "unit"] | None = None
    profile: bool = False
    plasma: Literal["on_axis", "integration"] | None = None
    general: Literal["admitted", "no_flow", "diagnostic", "medium"] | None = None
    advice: str | None = None


_DETECTOR_ADVICE = (
    "analytic_flux or reconstructed E/H with an explicit detector definition"
)
"""What replaces a peak power or intensity on a general modal basis."""


def _catalogue() -> dict[str, StatDefinition]:
    """Return the fixed catalogue of statistics, keyed by name."""
    entries = (
        StatDefinition(
            name="omega0",
            summary="Centroid of the spectral energy density.",
            shape="(n_modes, n_pol)",
            units="rad/s",
            between_planes=True,
            evaluate=omega0,
            metric=True,
            weight="poynting",
            general="admitted",
        ),
        StatDefinition(
            name="energy",
            summary="Modal column energies or whole spatial beam energy.",
            shape="(n_modes, n_pol); () for spatial beams and on the crystal route",
            units="J",
            between_planes=True,
            evaluate=energy,
            weight="poynting",
            advice=(
                "physical_energy, which integrates the same-frequency metric product"
            ),
        ),
        StatDefinition(
            name="energy_window",
            summary="Pulse energy inside each spectral window.",
            shape="(n_windows, n_modes, n_pol); (n_windows, 2) on the crystal route",
            units="J",
            requires=("windows",),
            between_planes=True,
            evaluate=energy_window,
            weight="poynting",
            advice=(
                "physical_energy with an explicit band, or the reconstructed E/H of a "
                "saved plane"
            ),
        ),
        StatDefinition(
            name="peak_power",
            summary="Peak analytic Poynting power of each mode during a run.",
            shape="(n_modes,); (2,) on the crystal route",
            units="W",
            between_planes=True,
            evaluate=peak_power,
            weight="poynting",
            advice=_DETECTOR_ADVICE,
        ),
        StatDefinition(
            name="peak_power_window",
            summary="Peak analytic Poynting power per mode and spectral window.",
            shape="(n_windows, n_modes); (n_windows, 2) on the crystal route",
            units="W",
            requires=("windows",),
            between_planes=True,
            evaluate=peak_power_window,
            weight="poynting",
            advice=_DETECTOR_ADVICE,
        ),
        StatDefinition(
            name="peak_power_total",
            summary="Peak total analytic Poynting power during a run.",
            shape="()",
            units="W",
            between_planes=True,
            evaluate=peak_power_total,
            weight="poynting",
            advice=_DETECTOR_ADVICE,
        ),
        StatDefinition(
            name="physical_energy",
            summary="Physical energy of a general modal basis, metric-weighted.",
            shape="()",
            units="J",
            between_planes=True,
            evaluate=physical_energy,
            metric=True,
            weight="unit",
            general="admitted",
        ),
        StatDefinition(
            name="edge_energy",
            summary="Energy each channel holds just above its limit (SEP 55).",
            shape="(n_modes,)",
            units="J",
            requires=("edges",),
            between_planes=True,
            evaluate=edge_energy,
            weight="unit",
            general="admitted",
        ),
        StatDefinition(
            name="spectral_flux",
            summary="Spectral density of a general modal basis's physical energy.",
            shape="(n_omega,)",
            units="J/(rad/s)",
            evaluate=spectral_flux,
            metric=True,
            weight="unit",
            general="admitted",
        ),
        StatDefinition(
            name="analytic_flux",
            summary="Peak total analytic Poynting flux of a general modal basis.",
            shape="()",
            units="W",
            between_planes=True,
            evaluate=analytic_flux,
            metric=True,
            weight="unit",
            general="admitted",
        ),
        StatDefinition(
            name="fwhm_t",
            summary="Central half-maximum width of the total Poynting power.",
            shape="()",
            units="s",
            between_planes=True,
            evaluate=fwhm_t,
            metric=True,
            weight="poynting",
            general="admitted",
        ),
        StatDefinition(
            name="fwhm_t_outer",
            summary="Total extent of Poynting power above half its maximum.",
            shape="()",
            units="s",
            between_planes=True,
            evaluate=fwhm_t_outer,
            metric=True,
            weight="poynting",
            general="admitted",
        ),
        StatDefinition(
            name="density",
            summary="Number density of the filling gas at the plane.",
            shape="()",
            units="1/m^3",
            requires=("density",),
            between_planes=True,
            profile=True,
            general="medium",
        ),
        StatDefinition(
            name="pressure",
            summary="Pressure of the filling gas at the plane.",
            shape="()",
            units="bar",
            requires=("pressure",),
            between_planes=True,
            profile=True,
            general="medium",
        ),
        StatDefinition(
            name="core_radius",
            summary="Core radius of the waveguide at the plane.",
            shape="()",
            units="m",
            requires=("core_radius",),
            between_planes=True,
            profile=True,
            general="medium",
        ),
        StatDefinition(
            name="zdw",
            summary="Zero-dispersion wavelength of each mode at the plane.",
            shape="(n_modes,)",
            units="m",
            requires=("modes",),
            general="no_flow",
        ),
        StatDefinition(
            name="species_ionisation",
            summary="Final ionised fraction of each species at every node.",
            shape="(n_species, n_nodes)",
            units="1",
            backend=True,
            between_planes=True,
            general="medium",
        ),
        StatDefinition(
            name="species_electron_density",
            summary="Species electron densities at the densest total-electron node.",
            shape="(n_species,)",
            units="1/m^3",
            backend=True,
            between_planes=True,
            general="medium",
        ),
        StatDefinition(
            name="species_peak_ionisation_rate",
            summary="Species peak rate over all nodes; cycle-averaged for envelopes.",
            shape="(n_species,)",
            units="1/s",
            backend=True,
            between_planes=False,
            general="medium",
        ),
        StatDefinition(
            name="species_density",
            summary="Component number densities at this plane.",
            shape="(n_species,)",
            units="1/m^3",
            backend=True,
            between_planes=False,
            general="medium",
        ),
        StatDefinition(
            name="species_ionisation_energy",
            summary="Final ionised inventory energy per propagation length.",
            shape="(n_species,)",
            units="J/m",
            backend=True,
            between_planes=False,
            general="medium",
        ),
        StatDefinition(
            name="electron_density",
            summary="Free-electron density left behind by the pulse.",
            shape="()",
            units="1/m^3",
            backend=True,
            between_planes=True,
            general="medium",
        ),
        StatDefinition(
            name="peak_ionisation_rate",
            summary="Peak ionisation rate; cycle-averaged for envelopes.",
            shape="()",
            units="1/s",
            backend=True,
            between_planes=True,
            general="medium",
        ),
        StatDefinition(
            name="on_axis_electron_density",
            summary="Free-electron density left behind on the axis.",
            shape="()",
            units="1/m^3",
            backend=True,
            between_planes=False,
            plasma="on_axis",
        ),
        StatDefinition(
            name="on_axis_peak_ionisation_rate",
            summary="Peak rate on the axis; cycle-averaged for envelopes.",
            shape="()",
            units="1/s",
            backend=True,
            between_planes=False,
            plasma="on_axis",
        ),
        StatDefinition(
            name="on_axis_species_electron_density",
            summary="Each species' electron density left behind on the axis.",
            shape="(n_species,)",
            units="1/m^3",
            backend=True,
            between_planes=False,
            plasma="on_axis",
        ),
        StatDefinition(
            name="on_axis_species_peak_ionisation_rate",
            summary="Species peak rate on the axis; cycle-averaged for envelopes.",
            shape="(n_species,)",
            units="1/s",
            backend=True,
            between_planes=False,
            plasma="on_axis",
        ),
        StatDefinition(
            name="plasma_undershoot",
            summary="Largest exposure undershoot of the plasma column's band integral.",
            shape="()",
            units="1",
            backend=True,
            between_planes=False,
            plasma="integration",
            general="medium",
        ),
        StatDefinition(
            name="plasma_work_defect",
            summary="Loss-current work against the ionisation it paid, relative.",
            shape="()",
            units="1",
            backend=True,
            between_planes=False,
            plasma="integration",
            general="medium",
        ),
        StatDefinition(
            name="plasma_boundary_level",
            summary="Free-current integrand at the window start, relative to its peak.",
            shape="()",
            units="1",
            backend=True,
            between_planes=False,
            plasma="integration",
            general="medium",
        ),
        StatDefinition(
            name="peak_intensity",
            summary="Spatial vacuum intensity; modal on-axis analytic Poynting flux.",
            shape="()",
            units="W/m^2",
            backend=True,
            between_planes=True,
            weight="poynting",
            advice=_DETECTOR_ADVICE,
        ),
        StatDefinition(
            name="fwhm_r",
            summary="Central fluence FWHM; NaN if undefined.",
            shape="()",
            units="m",
            requires=("spatial_geometry",),
            general="medium",
        ),
        StatDefinition(
            name="on_axis_intensity",
            summary="Largest intensity in time on the spatial beam axis.",
            shape="()",
            units="W/m^2",
            requires=("spatial_geometry",),
            between_planes=True,
            general="medium",
        ),
        StatDefinition(
            name="on_axis_spectrum",
            summary="On-axis spectral fluence density summed over polarisation.",
            shape="(n_omega,)",
            units="J s/m^2",
            requires=("spatial_geometry",),
            general="medium",
        ),
        StatDefinition(
            name="beam_radius",
            summary="Fluence second-moment and 1/e^2 radii; NaN if undefined.",
            shape="(2,)",
            units="m",
            requires=("spatial_geometry",),
            general="medium",
        ),
        StatDefinition(
            name="aperture_spectrum",
            summary="Spectrum collected through each far-field aperture.",
            shape="(n_apertures, n_omega)",
            units="J/(rad/s)",
            requires=("apertures", "spatial_geometry"),
            general="medium",
        ),
        StatDefinition(
            name="aperture_on_axis_spectrum",
            summary="On-axis spectral fluence behind each aperture in a Fourier plane.",
            shape="(n_apertures, n_omega)",
            units="J s/m^2",
            requires=("apertures", "spatial_geometry"),
            general="medium",
        ),
        StatDefinition(
            name="region_spectrum",
            summary="Spectrum in each box of transverse wavevector.",
            shape="(n_regions, n_omega)",
            units="J/(rad/s)",
            requires=("regions", "spatial_geometry"),
            general="medium",
        ),
        StatDefinition(
            name="beam_spectrum",
            summary="Whole-beam spectral energy density.",
            shape="(n_omega,)",
            units="J/(rad/s)",
            requires=("spatial_geometry",),
            general="medium",
        ),
        StatDefinition(
            name="absorbed_power",
            summary="Energy per metre each absorbing channel of the operator removes.",
            shape="(5,)",
            units="J/m",
            requires=("spatial_geometry", "separable_operator"),
            backend=True,
            between_planes=True,
            general="medium",
        ),
        StatDefinition(
            name="branch_energy",
            summary="Energy of each forward branch of a crystal, slow branch first.",
            shape="(2,)",
            units="J/m^2, J/m or J",
            requires=("crystal_route",),
            backend=True,
            between_planes=True,
        ),
        StatDefinition(
            name="branch_spectrum",
            summary="Spectral energy density of each forward branch of a crystal.",
            shape="(2, n_omega)",
            units="J s/(rad m^2), J s/(rad m) or J s/rad",
            requires=("crystal_route",),
            backend=True,
        ),
        StatDefinition(
            name="absorbed_energy",
            summary=(
                "Energy the node collar and the temporal absorber have removed since "
                "the launch; the spectral collar and the transverse ramp are rates in "
                "absorbed_power, not integrated here."
            ),
            shape="(2,)",
            units="J/m^2, J/m or J",
            requires=("crystal_route",),
            backend=True,
            between_planes=True,
        ),
        StatDefinition(
            name="mask_shares",
            summary=(
                "Where a crystal's sum |P|^2 over the fine grid falls, which optical "
                "rectification dominates: the parts below the band, above it and in "
                "band off the mask, each relative to the part on the mask, then the "
                "part on the mask as a share of the total (a share of the total is "
                "r_i r_3; inf where the part on the mask is zero; the off-mask part "
                "is 0 on a plane wave)."
            ),
            shape="(4,)",
            units="1",
            requires=("crystal_route",),
            backend=True,
        ),
        StatDefinition(
            name="product_margin_share",
            summary="Share of each branch's energy outside a crystal's product box.",
            shape="(2,)",
            units="1",
            requires=("crystal_route",),
            backend=True,
        ),
        StatDefinition(
            name="quadrature_error",
            summary="Relative error of the transverse quadrature on the polarisation.",
            shape="()",
            units="1",
            backend=True,
            between_planes=True,
            general="diagnostic",
        ),
    )
    return {entry.name: entry for entry in entries}


CATALOGUE: Mapping[str, StatDefinition] = _catalogue()
"""Every statistic solprop knows about, keyed by name."""

GENERAL_MODAL_ACCESSORS: frozenset[str] = frozenset(
    name
    for name, entry in CATALOGUE.items()
    if entry.general in ("admitted", "no_flow")
) | frozenset(
    # Processing accessors of the general basis (solprop.processing.modal).
    (
        "reconstructed_flux",
        "channel_labels",
        "coordinate_intensity",
        "instantaneous_flux",
        "electric_field",
        "magnetic_field",
        "plane_nodes",
    )
)
"""Every accessor a three-component general modal basis admits, by name.

The sets live here, beside the catalogue whose names they select from, and
:mod:`solprop.output.capability` imports them to build the gate: they are a statement
about statistics, and keeping them here is what lets
:mod:`solprop.translate.general` record the list a file publishes without a
translation module importing an output one.

``omega0``, ``fwhm_t`` and ``fwhm_t_outer`` are functionals of the same-frequency flux
``a.H W a`` and take the basis metric
(:data:`solprop.stats.catalogue.METRIC_WEIGHTED_STATISTICS`), so they are exact on a
declared basis as well as on the identity one; ``zdw`` is a property of the channels'
propagation constants and of no basis at all -- until a declared basis couples channels
whose propagation constants differ, when the block executes through a coupled flow and
each channel's constant is the block's mean; the route then withholds it
(:data:`WITHHELD_WITH_A_FLOW`).

``spectral_flux`` is the one array of the family -- the same flux as a density in
frequency rather than integrated. It
is **admitted but not a default** of the route: it is ``n_omega`` wide per plane where
the other five are scalars (``omega0`` one per channel), so a run asks for it by name.

Two names of :mod:`solprop.processing.modal` are deliberately absent.
``quadrature_error`` is refused separately, by the driver, because what disqualifies
it is the absent embedded coarse rule and not the basis -- a general guide's node rule
has no embedded pair to difference, so such a run has no transverse-resolution alarm,
which is a known limitation -- and it sits
inside the run's resume key, so publishing it here would promise a statistic the
same record refuses. ``channel_amplitudes`` takes two arrays and a table rather than
an opened handler, so no door ever asks the gate about it; it is in
``solprop.output.capability._GENERAL_ONLY`` all the same, so that the one
direction that could be reached -- an ordinary run asked for it -- would be refused
for the right reason.
"""

WITHHELD_WITH_A_FLOW: frozenset[str] = frozenset(
    name for name, entry in CATALOGUE.items() if entry.general == "no_flow"
)
"""The general-basis accessors a route withholds when its block couples, by name.

A declared change of basis over channels whose propagation constants differ executes
through ``linear.coupled_flow``, and the per-channel propagation constant the
statistics would read is then the block's mean: ``zdw`` from it is a number that
propagates nothing. The route leaves these names out of the record's published list and
every accessor door refuses them with :func:`solprop.output.capability.refusal_for`'s
``withheld``.
"""

ACCESSOR_ADVICE: Mapping[str, str] = {
    name: entry.advice for name, entry in CATALOGUE.items() if entry.advice is not None
}
"""What to use instead of each per-channel name on a general modal basis.

A name with no entry here gets the generic advice of
:mod:`solprop.output.capability`: a general modal basis has ``physical_energy``,
``analytic_flux`` and the reconstruction accessors, and nothing else of that family.
"""

_GAS_OR_SPATIAL_NAMES: frozenset[str] = frozenset(
    name for name, entry in CATALOGUE.items() if entry.general == "medium"
)
"""Names a general modal guide fails for a reason that is not its basis at all.

A plasma density, a gas pressure and a beam radius are unavailable because this guide
has no gas fill and no spatial geometry, not because its coordinate powers do not add
up; advising a reader to use ``analytic_flux`` instead of ``electron_density`` would
be nonsense. The gate names that reason instead.
"""

_STEP_DIAGNOSTICS: frozenset[str] = frozenset(
    name for name, entry in CATALOGUE.items() if entry.general == "diagnostic"
)
"""Diagnostics of the step, which are the same quantity in any basis.

Basis-independent step diagnostics are admitted on a general basis, so the gate never
refuses one: whoever owns the real reason refuses it
instead. ``quadrature_error`` is refused on a general guide by the run loop, because a
provider's node rule carries no embedded coarse rule to difference --
a statement about the rule, not about the basis -- and it is deliberately not in
:data:`GENERAL_MODAL_ACCESSORS`, so no run record publishes as admitted a name the
same record's run refuses.
"""

METRIC_WEIGHTED_STATISTICS: frozenset[str] = frozenset(
    name for name, entry in CATALOGUE.items() if entry.metric
)
"""Statistics whose value depends on the basis's flux metric, by name.

These are the functionals of the physical same-frequency flux
``sum_mn conj(a_m) W_mn a_n`` -- its integral (``physical_energy``), its density in
frequency (``spectral_flux``), its peak (``analytic_flux``), its two widths
(``fwhm_t``, ``fwhm_t_outer``) and the spectral centroid of its per-channel share
(``omega0``). On an orthonormal basis ``W`` is the identity and they are the unweighted
quantities they have always been, bit for bit; on a general modal basis whose Gram is
not the identity they are wrong without it, so a caller that has a metric must hand it
over (:func:`~solprop.stats.collect`) and one that cannot must refuse rather than
answer (:mod:`solprop.processing.modal`).

``zdw`` is deliberately absent: it is a property of the channels' propagation
constants and of no basis at all, and a unitary change of basis of an exactly
degenerate block leaves every one of them unchanged.
"""

PROFILE_STATISTICS: tuple[str, ...] = tuple(
    name for name, entry in CATALOGUE.items() if entry.profile
)
"""Statistics that read a :class:`solprop.profiles.ZProfile` at the plane's position."""

ON_AXIS_PLASMA_STATISTICS: tuple[str, ...] = tuple(
    name for name, entry in CATALOGUE.items() if entry.plasma == "on_axis"
)
"""The plasma statistics evaluated on the waveguide's axis (SEP 19, section 5.2).

Opt-in and saved-plane only. The axis field is synthesised from the mode profiles, as
for ``peak_intensity``, and its populations are scanned with exactly the rate tables,
preionisation, densities and running-integral rule of the node scan, once per
observation; a rule with a node on the axis supplies that row instead. They sit beside
the unchanged node reductions -- ``electron_density`` is the densest node's -- because a
few-node field-scale rule may have no node near the axis, and a multimode field's
largest density need not lie on it. Defined on resolved modal routes; the spatial
routes, general modal guides, the mode-averaged route and TDSE refuse them by name.
"""

PLASMA_INTEGRATION_STATISTICS: tuple[str, ...] = tuple(
    name for name, entry in CATALOGUE.items() if entry.plasma == "integration"
)
"""The field plasma column's run-time integration diagnostics (SEP 18, section 4.5).

Evaluated with the other plasma statistics at each save plane. Each is a ratio of two
maxima over every sample, node and population, so that a node the field barely
ionises cannot set it: the undershoot ``max(-dS) / max(dS)`` of the exposure
increments; the work defect ``max |paid - freed| / max freed``, the loss current's work
per ionisation potential against the fraction it freed; and the boundary level, the
free-current integrand's largest magnitude in the ``2K`` samples the filter reads past
the window's start against its largest anywhere.
"""

CRYSTAL_STATISTICS: frozenset[str] = frozenset(
    {
        "energy",
        "energy_window",
        "spectral_flux",
        "beam_spectrum",
        "region_spectrum",
        "branch_energy",
        "branch_spectrum",
        "peak_power",
        "peak_power_window",
        "peak_power_total",
        "analytic_flux",
        "peak_intensity",
        "on_axis_intensity",
        "on_axis_spectrum",
        "fwhm_r",
        "beam_radius",
        "absorbed_power",
        "absorbed_energy",
        "mask_shares",
        "product_margin_share",
    }
)
"""The statistics the crystal route admits (SEP 8 section 6.5), by name.

The route's measure is the common ``eps0 c / 2`` measure on equal-flux branch
amplitudes with the Parseval weights, so the energies and spectra are exact sums of
``|a_j|^2`` per sample; the time-domain and real-space statistics synthesise the
laboratory fields from the field map. ``energy`` is the total of both branches,
``branch_energy`` and ``branch_spectrum`` each branch's own. A plane wave refuses
:data:`CRYSTAL_PLANE_WAVE_REFUSED` besides.
"""

CRYSTAL_PLANE_WAVE_REFUSED: frozenset[str] = frozenset({"fwhm_r", "beam_radius"})
"""The crystal statistics a plane wave refuses: it has no transverse profile.

Its one column is the axis, so it keeps ``peak_intensity``, ``on_axis_intensity`` and
``on_axis_spectrum``.
"""

_CRYSTAL_ENVELOPE_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "it synthesises each column's laboratory fields in time, which the crystal "
        "route does not form on an envelope grid",
        ("peak_power", "peak_power_window", "peak_power_total", "analytic_flux"),
    ),
    (
        "it synthesises the laboratory fields at the transverse nodes, which the "
        "crystal route does not form on an envelope grid",
        (
            "peak_intensity",
            "on_axis_intensity",
            "on_axis_spectrum",
            "fwhm_r",
            "beam_radius",
        ),
    ),
    (
        "it reads the absorbers' removal, which the crystal route does not account on "
        "an envelope grid",
        ("absorbed_power", "absorbed_energy"),
    ),
)
"""Each group of crystal statistics an envelope grid refuses, with its reason."""

_CRYSTAL_ENVELOPE_REASONS: Mapping[str, str] = MappingProxyType(
    {name: reason for reason, names in _CRYSTAL_ENVELOPE_GROUPS for name in names}
)
"""Why an envelope grid refuses each name of :data:`CRYSTAL_ENVELOPE_REFUSED`."""

CRYSTAL_ENVELOPE_REFUSED: frozenset[str] = frozenset(_CRYSTAL_ENVELOPE_REASONS)
"""The crystal statistics an envelope grid refuses, by name (SEP 8 section 6.5).

The time-domain and real-space statistics, which synthesise the laboratory fields,
and the absorbers' ``absorbed_power`` and ``absorbed_energy``. The rest of
:data:`CRYSTAL_STATISTICS` is admitted on an envelope grid: the energies and spectra,
sums of ``|a_j|^2`` with the envelope grid's own temporal weights and spectral
density, which give a field-grid state's values on the same lattice, and the
dimensionless ``mask_shares`` and ``product_margin_share``.
"""

CRYSTAL_SHAPES: Mapping[str, str] = MappingProxyType(
    {
        "energy": "()",
        "energy_window": "(n_windows, 2)",
        "peak_power": "(2,)",
        "peak_power_window": "(n_windows, 2)",
    }
)
"""The shape a crystal statistic is stored at where it differs from the catalogue's
first one (SEP 8 section 6.5).

``energy`` is the total of both branches, and the windowed energy and the peak powers
are per branch (axis of length 2, slow branch first), summed over the transverse
columns. Every other crystal statistic is stored at its catalogued shape.
"""

ABSORBED_ENERGY_CHANNELS: tuple[str, ...] = ("node_collar", "temporal")
"""The entries of ``absorbed_energy``, in order (SEP 8 section 6.6).

The absorbers that remove energy in finite steps, integrated since the launch. The
spectral collar's and the transverse ramp's removal are rates at a plane, in
``absorbed_power``, and are not integrated: the launch energy is the final energy plus
the sum of ``absorbed_energy`` only when those two are off.
"""

_CRYSTAL_REFUSAL_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "it is a centroid or a width of each mode's spectrum or power, and the "
        "crystal route's columns hold two forward branches per transverse sample, "
        "not modes: use branch_spectrum for a branch's spectrum and peak_power per "
        "branch for its power in time",
        ("omega0", "fwhm_t", "fwhm_t_outer"),
    ),
    (
        "it needs a general modal guide's certified modal metric, and the crystal "
        "route's equal-flux branch amplitudes have none: their energy is the energy "
        "statistic",
        ("physical_energy",),
    ),
    (
        "it is the zero-dispersion wavelength of a mode, and a crystal has no modes: "
        "its dispersion is each branch's k_z at every transverse wavevector",
        ("zdw",),
    ),
    (
        "it reads a gas or waveguide profile, and a crystal has no gas fill and no "
        "core",
        ("density", "pressure", "core_radius"),
    ),
    (
        "no gas, no plasma: a crystal has no ionisation response (SEP 8 section 6.5)",
        (
            "species_ionisation",
            "species_electron_density",
            "species_peak_ionisation_rate",
            "species_density",
            "species_ionisation_energy",
            "electron_density",
            "peak_ionisation_rate",
            "on_axis_electron_density",
            "on_axis_peak_ionisation_rate",
            "on_axis_species_electron_density",
            "on_axis_species_peak_ionisation_rate",
            "plasma_undershoot",
            "plasma_work_defect",
            "plasma_boundary_level",
        ),
    ),
    (
        "a far-field aperture describes propagation beyond the crystal, which needs "
        "its exit face (#955)",
        ("aperture_spectrum", "aperture_on_axis_spectrum"),
    ),
    (
        "there is no modal quadrature on the crystal route: its nonlinear pass takes "
        "exact transverse transforms",
        ("quadrature_error",),
    ),
    (
        "it is the energy each general modal channel holds just above its frequency "
        "limit (SEP 55), and a crystal's branches have no such limit: their support "
        "is the sample mask M",
        ("edge_energy",),
    ),
)
"""Each group of names the crystal route refuses, with the group's reason."""

CRYSTAL_REFUSALS: Mapping[str, str] = MappingProxyType(
    {name: reason for reason, names in _CRYSTAL_REFUSAL_GROUPS for name in names}
)
"""Why the crystal route refuses each catalogue name it does not admit, by name.

Together with :data:`CRYSTAL_STATISTICS` it covers the catalogue, and the two are
disjoint: a new statistic must be placed in one of them.
"""

_CRYSTAL_GENERAL_READER = (
    "it reads a general modal guide's quadrature nodes and stored E/H reference, "
    "and a crystal run has neither: its laboratory fields are formed from the "
    "branch amplitudes through the field map, by solprop.processing.crystal"
)
"""The reason a general modal reader outside the catalogue is refused."""


def crystal_refusal(
    names: Iterable[str],
    kind: Literal["plane_wave", "line", "cartesian"],
    grid_kind: Literal["field", "envelope"] = "field",
) -> str | None:
    """Return why the crystal route refuses the first of `names`, or ``None``.

    Each name is refused with its group's reason (SEP 8 section 6.5): a modal
    centroid or width, a general modal metric, a mode's zero-dispersion wavelength, a
    gas profile, a plasma or species statistic, a far-field aperture, the modal
    quadrature error; a plane wave also refuses the beam widths of
    :data:`CRYSTAL_PLANE_WAVE_REFUSED`. A name outside the catalogue is refused as a
    general modal reader (of the guide's nodes and E/H reference) when it is one, and as
    no crystal statistic otherwise. These reasons are read for every name first; then,
    on an envelope grid, the first name of :data:`CRYSTAL_ENVELOPE_REFUSED` is refused,
    with its group's reason, as one a field grid admits.

    Parameters
    ----------
    names : collections.abc.Iterable of str
        The statistic or accessor names asked for, in the order asked.
    kind : {'plane_wave', 'line', 'cartesian'}
        The crystal route's kind.
    grid_kind : {'field', 'envelope'}, optional
        The kind of the problem's time grid; a field grid by default.

    Returns
    -------
    str or None
        The refusal of the first name refused, naming it and the route (and the
        envelope grid, for a refusal of its own); ``None`` when every name is
        admitted.

    Raises
    ------
    GridError
        If `grid_kind` is neither ``"field"`` nor ``"envelope"``.

    Examples
    --------
    >>> from solprop.stats.catalogue import crystal_refusal
    >>> crystal_refusal(["energy", "branch_energy"], "line") is None
    True
    >>> crystal_refusal(["energy", "omega0"], "line")[:42]
    'omega0 is unavailable on the crystal route'
    >>> crystal_refusal(["fwhm_r"], "plane_wave")[:47]
    'fwhm_r is unavailable on the plane-wave crystal'
    >>> crystal_refusal(["energy", "peak_power"], "line", "envelope")[:60]
    'peak_power is unavailable on an envelope grid of the crystal'
    """
    if grid_kind not in ("field", "envelope"):
        raise GridError(
            f"grid_kind must be 'field' or 'envelope', got {grid_kind!r}: the crystal "
            "route's refusals depend on the kind of time grid"
        )
    names = tuple(names)
    for name in names:
        if name in CRYSTAL_STATISTICS:
            if kind == "plane_wave" and name in CRYSTAL_PLANE_WAVE_REFUSED:
                return (
                    f"{name} is unavailable on the plane-wave crystal route: a plane "
                    "wave has no transverse profile, so it has no beam width; its "
                    "one column is the axis, so on_axis_intensity, on_axis_spectrum "
                    "and peak_intensity are its real-space statistics"
                )
            continue
        if name in CRYSTAL_REFUSALS:
            reason = CRYSTAL_REFUSALS[name]
        elif name == "channel_labels":
            reason = (
                "it names a general modal guide's mode channels, and a crystal "
                "file's column axis holds two forward branches per transverse sample, "
                "not channels"
            )
        elif name in GENERAL_MODAL_ACCESSORS:
            reason = _CRYSTAL_GENERAL_READER
        else:
            reason = (
                "it is not a statistic of the crystal route, which admits "
                f"{', '.join(sorted(CRYSTAL_STATISTICS))}"
            )
        return f"{name} is unavailable on the crystal route: {reason}"
    if grid_kind == "envelope":
        for name in names:
            if name in CRYSTAL_ENVELOPE_REFUSED:
                return (
                    f"{name} is unavailable on an envelope grid of the crystal route: "
                    f"{_CRYSTAL_ENVELOPE_REASONS[name]}; it is available on a field "
                    "grid"
                )
    return None


def crystal_only_refusal(names: Iterable[str]) -> str | None:
    """Return why a route that is not the crystal route refuses a name, or ``None``.

    The statistics only the crystal route defines (their entries require
    ``"crystal_route"``) are refused by name, before any other door's reason.

    Parameters
    ----------
    names : iterable of str
        The statistics asked for, in order.

    Returns
    -------
    str or None
        The refusal of the first crystal-only statistic, or ``None`` when none is.

    Examples
    --------
    >>> from solprop.stats.catalogue import crystal_only_refusal
    >>> crystal_only_refusal(["energy"]) is None
    True
    """
    for name in names:
        entry = CATALOGUE.get(name)
        if entry is not None and "crystal_route" in entry.requires:
            return f"the {name!r} statistic requires the crystal route"
    return None
