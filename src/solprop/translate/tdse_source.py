# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Admit the scalar TDSE route and translate its macroscopic source.

The route is one linear polarisation of an untapered Marcatili capillary: one HE_11
mode, or HE_11 to HE_1M in order with one fill (SEP 63).

The microscopic provider supplies per-atom current and dipole histories; the ordinary
Kerr compiler remains the authority for the optmat cubic.
:func:`solprop.translate.assembly.assemble` calls :func:`admit_tdse`, which replaces the
TDSE declaration with its owned cubic coefficient, and :func:`current_numerator`, the
current factor built independently of the polarisation factor, including at zero
frequency, with no division by frequency (SEP 12 section 4.6). Problem validation
checks a gated source's :func:`steady_current_certificate` against
:data:`STEADY_CURRENT_CERTIFICATE_LIMIT`, and :data:`TDSE_UNAVAILABLE_STATISTICS` names
the statistics the route cannot record.
"""

import functools
import json
from collections.abc import Mapping, Sequence
from typing import Final, cast

import numpy as np
from jaxtyping import Bool, Float

from solprop import fourier
from solprop._ownership import hold
from solprop.constants import EPS0, C
from solprop.exceptions import TranslationError
from solprop.grid import FieldGrid, TimeGrid, planck_taper
from solprop.modes.capillary import MarcatiliMode
from solprop.modes.protocol import Mode
from solprop.modes.quadrature import TransverseQuadrature
from solprop.nonlinear.responses import KerrResponse
from solprop.nonlinear.tdse import TDSEGasResponse
from solprop.physdata import Gas
from solprop.physdata.nonlinear_data import OptmatKerr
from solprop.physdata.species import Species, species
from solprop.stepper.low_storage import LowStorageRungeKutta
from solprop.stepper.multistep import Multistep
from solprop.translate.tdse import TDSEDescriptor, lattice_times

__all__ = [
    "MULTIMODE_RADIAL_RULES",
    "STEADY_CURRENT_CERTIFICATE_LIMIT",
    "TDSE_UNAVAILABLE_STATISTICS",
    "admit_tdse",
    "continuation_node_record",
    "current_numerator",
    "steady_current_certificate",
]

STEADY_CURRENT_CERTIFICATE_LIMIT = 1e-10
"""Largest admitted steady-current certificate of a gated native source's gate.

``kappa_ss`` is the active-band norm of the edge-free source of ``S = 1``, which is
exactly zero in the continuous identity, relative to the full transform of the gate
(:func:`steady_current_certificate`). It is the whole admission: no fixed taper sample
count is imposed.
"""

MULTIMODE_RADIAL_RULES: Final = ("gauss", "gauss_kronrod")
"""Radial rules a TDSE run of more than one mode admits (SEP 63 section 4.6).

Their convergence is spectral for the products of mode profiles. The field-scale rules
integrate one HE_11 profile and refuse several modes.
"""

_MULTIMODE_POLICIES: Final[Mapping[str, tuple[str, ...]]] = {
    "sae": ("tdse_native",),
    "hacc": ("tdse_native",),
    "tdcis": ("tdse_native", "optmat_cubic", "optmat_complement"),
    "external": ("tdse_native",),
}
"""Each atomic model's cubic-source policies at more than one mode (SEP 63).

The single-active-electron model's two other policies are ungated research forms with
no reference at several modes.
"""

TDSE_UNAVAILABLE_STATISTICS = frozenset(
    {
        "electron_density",
        "peak_ionisation_rate",
        "species_ionisation",
        "species_electron_density",
        "species_peak_ionisation_rate",
        "species_ionisation_energy",
        "quadrature_error",
        "plasma_undershoot",
        "plasma_work_defect",
        "plasma_boundary_level",
        "on_axis_electron_density",
        "on_axis_peak_ionisation_rate",
        "on_axis_species_electron_density",
        "on_axis_species_peak_ionisation_rate",
    }
)
"""The rate-model statistics, which identify no TDSE observable.

The complete-source quadrature diagnostic is recorded with its actual stage
identity; a PEC predictor is not the accepted field named by a saved-plane row.
"""


_FILLS = {"helium": (Gas.He, "He"), "argon": (Gas.Ar, "Ar")}
"""Each TDSE target's gas and the name of its optmat material."""


def _material(mode: MarcatiliMode, target: str) -> Species:
    """Resolve the target's material, the one that supplies the mode's dispersion.

    - ``target``: the response's target, ``helium`` or ``argon``.
    - Returns: the optmat species with its Kerr record.
    """
    gas, name = _FILLS[target]
    if mode.mixture is not None:
        if len(mode.mixture.components) != 1:
            raise TranslationError(
                "TDSE refuses gas mixtures",
                parameter=("tdse", "gas"),
                rule="tdse-target-gas",
            )
        component = mode.mixture.components[0]
        if component.preionisation != 0.0:
            raise TranslationError(
                "TDSE refuses preionised populations",
                parameter=("tdse", "gas"),
                rule="tdse-target-gas",
            )
        material = component.species
    elif mode.gas == gas:
        material = species(gas)
    else:
        raise TranslationError(
            f"TDSE requires a declared {target} fill",
            parameter=("tdse", "gas"),
            rule="tdse-target-gas",
        )
    if material.name != name or not isinstance(material.kerr, OptmatKerr):
        raise TranslationError(
            f"TDSE requires the selected optmat {target} material",
            parameter=("tdse", "gas"),
            rule="tdse-target-gas",
        )
    return material


def _single(modes: Sequence[Mode]) -> MarcatiliMode:
    """Check the run's one mode is an untapered capillary's x-polarised HE_11.

    - Returns: that mode.
    """
    if len(modes) != 1 or not isinstance(modes[0], MarcatiliMode):
        raise TranslationError("TDSE requires the resolved HE_11 capillary mode")
    mode = modes[0]
    if (mode.kind, mode.n, mode.m, mode.phi) != ("HE", 1, 1, 0.0):
        raise TranslationError("TDSE requires the x-polarised HE_11 capillary mode")
    if not mode.core_radius.is_constant:
        raise TranslationError("TDSE refuses tapered capillaries")
    return mode


def _family(modes: Sequence[Mode], n_modes: int, target: str) -> MarcatiliMode:
    """Check several modes are HE_11 to HE_1M of one capillary with one fill.

    The field at a radial node is then the sum of the modes' real radial profiles
    times their waveforms in one linear polarisation, and one atom per node samples it
    completely (SEP 63 section 4.1). A subclass of the Marcatili mode is refused: it may
    carry another profile or belong to another guide.

    - ``n_modes``: modes the state carries, at least 2.
    - ``target``: the response's target, whose fill every mode must have.
    - Returns: the first mode, HE_11.
    """
    if len(modes) != n_modes or not all(
        type(one) is MarcatiliMode
        and (one.kind, one.n, one.m, one.phi) == ("HE", 1, order, 0.0)
        for order, one in enumerate(modes, start=1)
    ):
        names = ", ".join(repr(one) for one in modes)
        raise TranslationError(
            "TDSE over several modes requires the x-polarised Marcatili modes HE_11 to "
            f"HE_1M in order, one for each of the state's {n_modes}, got [{names}]"
        )
    family = cast("Sequence[MarcatiliMode]", modes)
    if not all(one.core_radius.is_constant for one in family):
        raise TranslationError("TDSE refuses tapered capillaries")
    origin = np.zeros(1)
    radii = [float(one.core_radius(origin)[0]) for one in family]
    if any(radius != radii[0] for radius in radii):
        raise TranslationError(
            f"TDSE requires every mode in one capillary, got core radii {radii} m"
        )
    first = family[0]
    for one in family:
        _material(one, target)
        shared = one.density is first.density or (
            one.density.is_constant
            and first.density.is_constant
            and float(one.density(origin)[0]) == float(first.density(origin)[0])
        )
        if not shared:
            raise TranslationError(
                "TDSE over several modes requires one fill: the atoms' density must be "
                f"the one in every mode's index, and {one!r} has another density path "
                "than HE_11. Build the modes on one shared Mixture, as "
                "Simulation.from_capillary does",
                parameter=("tdse", "gas"),
                rule="tdse-target-gas",
            )
    return first


def _check_multimode(
    response: TDSEGasResponse, quadrature: TransverseQuadrature
) -> None:
    """Refuse a radial rule or a cubic policy several modes do not admit.

    An azimuthal rule would only multiply the atoms of an azimuthally uniform field.
    """
    if quadrature.radial_rule not in MULTIMODE_RADIAL_RULES:
        rules = " or ".join(map(repr, MULTIMODE_RADIAL_RULES))
        raise TranslationError(
            f"TDSE over several modes requires a {rules} radial rule, not "
            f"{quadrature.radial_rule!r}"
        )
    if quadrature.kind != "polar" or quadrature.full or quadrature.n_theta != 1:
        raise TranslationError(
            "TDSE over several modes requires a radial-only polar rule (n_theta=1)"
        )
    admitted = _MULTIMODE_POLICIES[response.model]
    if response.kerr_model not in admitted:
        policies = ", ".join(map(repr, admitted))
        raise TranslationError(
            f"TDSE over several modes admits kerr_model {policies} for the "
            f"{response.model!r} model, not {response.kerr_model!r}"
        )


def admit_tdse(
    responses: Sequence[object],
    grid: TimeGrid,
    modes: Sequence[Mode],
    *,
    shape: tuple[int, int, int],
    quadrature: TransverseQuadrature | None,
    integrator: Multistep | LowStorageRungeKutta | None,
    modified_noise: bool,
    shock: bool,
    prefactor_index: float | None,
    interpolate_planes: bool = False,
) -> tuple[tuple[object, ...], TDSEDescriptor | None]:
    """Replace the TDSE declaration with its explicitly owned cubic coefficient.

    ``optmat_cubic`` and ``optmat_complement`` own optmat's Kerr coefficient at the
    grid's reference wavelength, whole, and the other policies no cubic term. The
    complement's ``cubic_ratio`` is not in the coefficient: the source assembly
    takes the model's share out of the atom's current
    (:mod:`solprop.backends.tdse_source`).

    Parameters
    ----------
    responses : sequence
        Scientific declarations, including at most one TDSE gas response.
    grid : solprop.grid.TimeGrid
        Resolved response grid, retaining the parent's coarse bins and window.
    modes : sequence of Mode
        Propagated modes in state order.
    shape : tuple of int
        Canonical state dimensions: mode, polarisation and frequency.
    quadrature : TransverseQuadrature or None
        Declared transverse integration rule.
    integrator : Multistep or LowStorageRungeKutta or None
        The run's integrator; TDSE requires an Adams method.
    modified_noise : bool
        Whether the ``'modified'`` shot-noise model is present. Its draw is kept apart
        from the field and added at every stage, which the atom's drive does not
        carry, so it is refused. The ``'input'`` draw is part of the launch: the atom
        sees it inside the field it is driven by, and it is admitted (SEP 37,
        section 6).
    shock : bool
        Whether the full frequency-dependent polarisation numerator is retained.
    prefactor_index : float or None
        Requested override of the physical effective index.
    interpolate_planes : bool, optional
        Whether save planes are interpolated inside accepted steps. TDSE requires
        landed observations, so this must be ``False``.

    Returns
    -------
    tuple
        Ordinary responses for the existing compiler and immutable atomic identity.

    Raises
    ------
    TranslationError
        For unsupported geometry, material, sampling or response ownership.
    """
    atomic = [one for one in responses if isinstance(one, TDSEGasResponse)]
    if not atomic:
        return tuple(responses), None
    if len(atomic) != 1 or len(responses) != 1:
        raise TranslationError(
            "TDSE owns the complete electronic response: duplicate Kerr, plasma "
            "or other response declarations are unsupported"
        )
    if not isinstance(grid, FieldGrid) or shape[1] != 1:
        raise TranslationError("TDSE requires a scalar field grid")
    response = atomic[0]
    several = shape[0] > 1
    mode = _family(modes, shape[0], response.target) if several else _single(modes)
    if quadrature is None:
        raise TranslationError("TDSE requires a resolved radial quadrature")
    if several:
        _check_multimode(response, quadrature)
    if not isinstance(integrator, Multistep):
        raise TranslationError("TDSE requires Multistep Adams integration")
    if interpolate_planes:
        raise TranslationError(
            "TDSE requires landed save planes; set interpolate_planes=False"
        )
    if modified_noise:
        raise TranslationError(
            "TDSE refuses the 'modified' noise model, whose draw is kept apart from "
            "the field the atom is driven by; use noise='input' or noise=None"
        )
    if not shock or prefactor_index is not None:
        raise TranslationError(
            "TDSE requires physical frequency-dependent normalisation"
        )
    material = _material(mode, response.target)
    descriptor = TDSEDescriptor.from_response(response, grid)
    if response.kerr_model not in ("optmat_cubic", "optmat_complement"):
        return (), descriptor
    coefficient = material.kerr_coefficient(grid.reference_wavelength)
    assert coefficient is not None
    return (KerrResponse(chi3=coefficient, thg=True),), descriptor


def current_numerator(
    grid: TimeGrid, n_modes: int = 1
) -> Float[np.ndarray, "n_modes 1 n_omega"]:
    """Construct the current prefactor numerator directly in the FFT convention.

    Divide this real, negative array by the stage's positive modal power weight
    ``Re(neff)``. The current and polarisation then have the same projection and
    crop normalization without introducing a spurious zero-frequency singularity.
    The numerator is the same for every mode; each mode's index enters through its
    own power weight.

    Parameters
    ----------
    grid : solprop.grid.TimeGrid
        Resolved field grid supplying active bins and the transform crop scale.
    n_modes : int, optional
        Number of propagated modes, at least 1.

    Returns
    -------
    numpy.ndarray
        Read-only ``-crop_scale / (2 eps0 c)`` on active bins, zero elsewhere,
        shape ``(n_modes, 1, n_omega)``.

    Raises
    ------
    TranslationError
        If `n_modes` is below 1.

    Examples
    --------
    >>> from solprop.grid import FieldGrid
    >>> from solprop.translate.tdse_source import current_numerator
    >>> grid = FieldGrid.from_limits(1.5, 800e-9, (90e-9, 4e-6), 400e-15)
    >>> current_numerator(grid, 2).shape[:2]
    (2, 1)
    """
    if n_modes < 1:
        raise TranslationError(f"a current numerator needs a mode, got {n_modes}")
    values = np.zeros((n_modes, 1, grid.n_omega), dtype=np.float64)
    values[..., grid.active_mask] = -grid.crop_scale / (2 * EPS0 * C)
    return hold(values)


def steady_current_certificate(
    descriptor: TDSEDescriptor,
    omega: Float[np.ndarray, " n_omega"],
    active: Bool[np.ndarray, " n_omega"],
) -> float:
    r"""Compute the steady-current certificate of a gated TDSE source (SEP 26, 4.4).

    .. math::

        \kappa_{\rm ss} = \frac{\lVert \mathrm{DFT}[g] - \mathrm{DFT}[g']/(i\omega)
        \rVert_A}{\lVert \mathrm{DFT}[g]\rVert_2},

    the edge-free source of a constant current ``S = 1`` on the active bins ``A`` of
    the coarse spectrum, relative to the full one-sided transform of the gate on the
    fine lattice. The raw forward DFTs of the sampled gate and of its analytic
    derivative are cropped to the coarse bins exactly as a source is. The numerator is
    zero in the continuous identity; what is left is the taper's alias error on this
    lattice and band, plus rounding. It is one transform of a fixed gate per
    configuration and is cached.

    The denominator is the full transform, not the active band (a correction of SEP
    26 section 4.4, which divided by ``||DFT[g]||_A``). A long gate puts almost none of
    its spectrum in the band, so the band-relative ratio compared one rounding-level
    norm with another and refused well-resolved gates: a 1 ps window at 0.4-2 um gave
    1.4e-7. Against the full transform the residual is measured on the scale of the
    gate itself, ``sqrt(N / 2) ||g||_2`` up to the one-sided weighting, which is the
    scale of the truncating source of a unit current before the band crop; the same
    window gives 5.9e-17, while an under-resolved taper still fails by orders of
    magnitude (``docs/guide/media/tdse.md``).

    Parameters
    ----------
    descriptor : TDSEDescriptor
        A gated descriptor: its window's gate, or its recorded fine temporal collar.
    omega : numpy.ndarray
        Coarse angular frequencies in rad/s, shape ``(n_omega,)``.
    active : numpy.ndarray
        Active-bin mask of the same shape; every active frequency is positive.

    Returns
    -------
    float
        Nonnegative dimensionless certificate; zero for an empty band.
    """
    return _steady_current_certificate(
        descriptor, np.asarray(omega).tobytes(), np.asarray(active).tobytes()
    )


# Bounded as the descriptor's own memos are: one configuration per run.
@functools.lru_cache(maxsize=16)
def _steady_current_certificate(
    descriptor: TDSEDescriptor, omega: bytes, active: bytes
) -> float:
    """Evaluate one configuration's certificate once."""
    frequencies = np.frombuffer(omega, dtype=np.float64)
    mask = np.frombuffer(active, dtype=np.bool_)
    lattice = json.loads(descriptor.configuration_json)["lattice"]
    times = lattice_times(descriptor.samples, descriptor.spacing)
    breakpoints = descriptor.source_breakpoints()
    gate = planck_taper(times, *breakpoints)
    crop = fourier.crop_index(
        lattice["coarse_samples"], descriptor.samples, kind="field"
    )[mask]
    spectrum = fourier.forward(gate, kind="field")
    truncating = spectrum[crop]
    edge = fourier.forward(descriptor.source_gate_derivative(), kind="field")[crop]
    band = frequencies[mask]
    corrected = truncating - edge * (-1j / band)
    # Never zero: a resolved window holds at least four samples, the interior ones
    # with g > 0, and a grid collar has a plateau of ones.
    denominator = float(np.linalg.norm(spectrum))
    assert denominator > 0.0
    return float(np.linalg.norm(corrected)) / denominator


def _per_node(
    numerator: Float[np.ndarray, " n_nodes"], denominator: Float[np.ndarray, " n_nodes"]
) -> list[float | None]:
    """Return each node's ratio, None where its denominator is not positive."""
    return [
        float(above / below) if below > 0 else None
        for above, below in zip(numerator, denominator, strict=True)
    ]


def continuation_node_record(
    fields: Float[np.ndarray, "n_nodes n_to"],
    escaped_norm: Float[np.ndarray, "n_nodes n_to"],
    descriptor: TDSEDescriptor,
) -> dict[str, object]:
    r"""Record, per node, what a continued source assumes (SEP 60 section 4.5).

    With ``o_+`` the end of the window's plateau and ``t_w`` its last sample:

    * ``norm_at_window_end``: ``n(t_w)``, the held coefficient;
    * ``norm_rise``: ``D_1 = [n(t_w) - n(o_+)] / n(t_w)``, the share of the norm that
      arrived through the trailing taper, None where ``n(t_w)`` is not positive;
    * ``late_field_peak``: ``D_2``, the largest ``|E_d|`` after ``o_+`` over the
      largest on the plateau;
    * ``late_field_energy``: ``D_3``, the share of ``sum E_d^2`` after ``t_w``.

    Parameters
    ----------
    fields : numpy.ndarray
        The fields in V/m that drove the atom, before the window's gate, on the
        full lattice.
    escaped_norm : numpy.ndarray
        The provider's escaped norm on the full lattice, as
        :class:`solprop.translate.tdse.TDSEResult` holds it.
    descriptor : TDSEDescriptor
        A descriptor with an atomic window.

    Returns
    -------
    dict
        The four lists, each of length ``n_nodes`` and JSON-compatible; a ratio is
        None where its denominator is not positive.
    """
    window = descriptor.atomic_window
    assert window is not None
    times = lattice_times(descriptor.samples, descriptor.spacing)
    _, one_low, one_high, _ = window.gate
    plateau = (times >= one_low) & (times <= one_high)
    plateau_end = int(np.flatnonzero(plateau)[-1])
    at_end = escaped_norm[:, window.last]
    size = np.abs(fields)
    energy = fields * fields
    return {
        "norm_at_window_end": [float(value) for value in at_end],
        "norm_rise": _per_node(at_end - escaped_norm[:, plateau_end], at_end),
        "late_field_peak": _per_node(
            np.max(size[:, plateau_end + 1 :], axis=-1, initial=0.0),
            np.max(size[:, plateau], axis=-1),
        ),
        "late_field_energy": _per_node(
            np.sum(energy[:, window.last + 1 :], axis=-1), np.sum(energy, axis=-1)
        ),
    }
