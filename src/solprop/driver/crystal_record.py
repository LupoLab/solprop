# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The record a crystal run's output keeps, so that the file is read without the solver.

:func:`crystal_record` gathers, from a translated crystal problem and its tables, what
SEP 8 section 5.6 asks a crystal file to hold: the gauged field map the run used, with
its sample mask and the branches' axial wavenumbers; the transverse grid and its
columns; the permittivity at the frequencies the run evaluated, with the orientation,
so that the map can be rebuilt as a check; the medium, the frame, the gauge and label
rules, the thresholds and the rates; the conventions; the mask-share warning level; and
the longitudinal-feedback estimate. It becomes
:attr:`solprop.output.metadata.RunMetadata.crystal` through
:func:`solprop.driver.metadata.metadata_for`. The manual page is
``docs/guide/results/output.md`` ("A crystal run's record").
"""

import dataclasses
import math
import numbers

import numpy as np

from solprop.constants import C
from solprop.coupling import space_record
from solprop.crystal import (
    CrystalMedium,
    CrystalOrientation,
    label_rule,
    longitudinal_feedback_index,
)
from solprop.crystal.tensor import expand_contracted, rotate_tensor
from solprop.exceptions import CrystalError, DriverError
from solprop.grid import FreeGrid, LineGrid, PlaneWaveGrid
from solprop.translate.crystal import crystal_columns
from solprop.translate.crystal_tables import CrystalTables
from solprop.translate.problem import PropagationProblem
from solprop.translate.routes import CrystalKind, crystal_tables_of

__all__ = ["crystal_record"]

_MEASURES = {
    "plane_wave": "per_unit_area",
    "line": "per_unit_width",
    "cartesian": "area",
}
"""What a transverse sum measures on each crystal kind (SEP 8 section 6.4)."""


def _kind(space: PlaneWaveGrid | FreeGrid) -> CrystalKind:
    """Return the crystal kind a transverse grid makes."""
    if isinstance(space, PlaneWaveGrid):
        return "plane_wave"
    return "line" if isinstance(space, LineGrid) else "cartesian"


def _space(space: PlaneWaveGrid | FreeGrid) -> dict[str, object]:
    """Return the transverse grid's class and constructor arguments.

    The form :func:`solprop.coupling.space_record` writes; the plane wave has no
    arguments, so its record is its class alone.
    """
    if isinstance(space, PlaneWaveGrid):
        kind = type(space)
        return {"__class__": f"{kind.__module__}.{kind.__qualname__}"}
    return space_record(space)


def _medium(
    medium: CrystalMedium, orientation: CrystalOrientation
) -> dict[str, object]:
    """Return the medium's models, its tensor in the laboratory frame and provenance."""
    models = medium.permittivity
    return {
        "model_names": [model.name for model in models],
        "model_sources": [model.source for model in models],
        "model_citations": [model.citation for model in models],
        "model_wavelength_ranges": np.array(
            [model.wavelength_range for model in models], dtype=np.float64
        ),
        "optic_class": medium.optic_class,
        "form": medium.form,
        "source": medium.source,
        "symmetrise": medium.symmetrise,
        "symmetry_tolerance": float(medium.symmetry_tolerance),
        "discarded": float(medium.discarded),
        "d_lab": rotate_tensor(expand_contracted(medium.d), orientation.rotation),
        "chi3": None if medium.chi3 is None else float(medium.chi3),
        "chi3_source": medium.chi3_source,
    }


def _labels(
    medium: CrystalMedium, orientation: CrystalOrientation, axis: int | None
) -> dict[str, object]:
    """Return the label rule, or why there is none: its refusal's text."""
    try:
        rule = label_rule(medium, orientation, plane_normal_axis=axis)
    except CrystalError as refusal:
        return {
            "family": None,
            "direction": None,
            "labels": None,
            "refused": str(refusal),
        }
    return {
        "family": rule.family,
        "direction": np.array(rule.direction),
        "labels": list(rule.labels),
        "refused": None,
    }


def _feedback(
    medium: CrystalMedium,
    orientation: CrystalOrientation,
    *,
    omega: float,
    separation_margin: float,
) -> dict[str, object]:
    """Return the longitudinal-feedback estimate at `omega`, or why it has none."""
    try:
        n2 = longitudinal_feedback_index(
            medium, orientation, omega=omega, separation_margin=separation_margin
        )
    except CrystalError as refusal:
        return {
            "longitudinal_feedback_omega": omega,
            "longitudinal_feedback_n2": None,
            "longitudinal_feedback_refused": str(refusal),
        }
    return {
        "longitudinal_feedback_omega": omega,
        "longitudinal_feedback_n2": n2,
        "longitudinal_feedback_refused": None,
    }


def _positive_or_none(value: object, name: str) -> float | None:
    """Return a finite positive number as a float, or ``None``; refuse anything else."""
    if value is None:
        return None
    if isinstance(value, numbers.Real) and not isinstance(value, bool):
        number = float(value)
        if math.isfinite(number) and number > 0.0:
            return number
    msg = f"{name} must be finite and positive, or None, got {value!r}"
    raise DriverError(msg)


def crystal_record(
    problem: PropagationProblem,
    tables: CrystalTables,
    *,
    medium: CrystalMedium,
    orientation: CrystalOrientation,
    space: PlaneWaveGrid | FreeGrid,
    feedback_omega: float | None,
    mask_warning: float | None,
) -> dict[str, object]:
    r"""Return the record a crystal run's output keeps (SEP 8 section 5.6).

    Everything a reader needs to form the laboratory fields of the stored amplitudes
    without the solver, and to rebuild the field map as a check. The entries, with
    their units (each is also written beside its dataset in an HDF5 file):

    - ``kind`` (``"plane_wave"``, ``"line"`` or ``"cartesian"``),
      ``transverse_measure`` (``"per_unit_area"``, ``"per_unit_width"`` or ``"area"``)
      and ``mask_warning`` (dimensionless, or ``None``);
    - ``field_map``, the run's :math:`F_E`, float64, ``(n_columns, 3, 2, n_omega)``,
      dimensionless (``E = F_E a`` in V/m, kernel convention); ``admitted``, the
      sample mask, bool, ``(n_columns, n_omega)``; ``k_z``, rad/m,
      ``(n_columns, 2, n_omega)``, read off the linear operator as
      ``-Im D + beta1 omega`` on the mask and 0.0 off it. The map costs 48 bytes per
      transverse-spectral sample (3 components times 2 branches, float64), once per
      file however many planes are saved;
    - ``space``, the transverse grid's class and constructor arguments (lengths in m;
      the plane wave's record is its class alone), ``q``, rad/m, ``(n_columns, 2)``,
      the physical wavevector each column was solved at, ``column_weight``
      ``(n_columns,)``, 1, m or m², and ``product_box`` ``(n_columns,)``;
    - ``active``, the active bins, ``omega_active``, rad/s, ``(n_active,)``, and
      ``principal_permittivity``, dimensionless, ``(n_active, 3)``, the principal
      permittivity there; ``rotation``, ``(3, 3)``: together the laboratory
      permittivity ``R diag(eps) R^T`` the run used, as
      :meth:`~solprop.crystal.CrystalMedium.permittivity_lab` forms it;
    - ``medium``: the three index models' names, sources, citations and wavelength
      ranges (m), the optic class, the tensor's form, source, symmetrisation and
      Kleinman tolerance and defect, ``d_lab`` ``(3, 3, 3)`` in m/V (SI), and the
      Kerr coefficient ``chi3`` (m²/V²) with its source, or ``None``;
    - ``frame`` (label, wavelength in m, group delay in s/m, plane-normal axis; the
      fields a frame does not set are ``None``), ``beta1`` s/m and ``anchor_bin``;
    - ``gauge_rule``, and ``label_rule`` (family, unit direction, labels, or ``None``
      for each with ``refused`` the reason, for an isotropic medium or a biaxial
      wave normal off a principal plane);
    - ``thresholds``, every :class:`~solprop.crystal.CrystalThresholds` field;
      ``evanescent_rate``, 1/m (a field rate), ``spectral_rate`` ``(n_omega,)`` and
      ``transverse_rate`` ``(n_columns,)``, 1/m (power rates);
    - ``flux_convention`` (``"equal-flux"``) and ``field_units`` (``"V/m"``);
    - ``longitudinal_feedback_omega``, rad/s, and ``longitudinal_feedback_n2``,
      m²/W, ``(2,)``, from
      :func:`~solprop.crystal.longitudinal_feedback_index`, or ``None`` with
      ``longitudinal_feedback_refused`` the reason, as when ``2 omega`` lies outside
      a model's range.

    Parameters
    ----------
    problem : solprop.translate.problem.PropagationProblem
        The translated crystal problem; its route must carry `tables`.
    tables : solprop.translate.crystal_tables.CrystalTables
        The route's tables, ``crystal_tables_of(problem.route)``.
    medium : solprop.crystal.CrystalMedium
        The crystal the tables were built for.
    orientation : solprop.crystal.CrystalOrientation
        Its orientation.
    space : solprop.grid.PlaneWaveGrid or solprop.grid.FreeGrid
        The transverse grid the tables were built on; its columns must be the
        tables'.
    feedback_omega : float or None
        The pump frequency of the longitudinal-feedback estimate, rad/s, finite and
        positive; ``None`` takes the frame's: ``2 pi c / wavelength`` for a branch
        frame, the grid's ``omega0`` for a direct one.
    mask_warning : float or None
        The mask-share warning level the run used, finite and positive; ``None``
        when it asked for none. A threshold of SEP 8 Appendix E: no default.

    Returns
    -------
    dict
        The record above, ready for
        :func:`solprop.driver.metadata.metadata_for`'s ``crystal``.

    Raises
    ------
    DriverError
        If `tables` is not the problem's route's, `space` is not the grid its columns
        were solved on, or `feedback_omega` or `mask_warning` is neither ``None`` nor
        finite and positive.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.crystal import (
    ...     CrystalFrame, CrystalMedium, CrystalOrientation, CrystalThresholds)
    >>> from solprop.driver.crystal_record import crystal_record
    >>> from solprop.grid import FieldGrid, PlaneWaveGrid
    >>> from solprop.physdata import SellmeierGlass
    >>> from solprop.stepper import PIController
    >>> from solprop.translate.crystal_assembly import assemble_crystal
    >>> from solprop.translate.routes import crystal_tables_of
    >>> def constant(n):
    ...     return SellmeierGlass(
    ...         name="test", source="constant", wavelength_range=(2e-7, 5e-6),
    ...         citation="a dispersionless index", poles=((n**2 - 1.0, 0.0),))
    >>> medium = CrystalMedium.uniaxial(
    ...     ordinary=constant(1.6), extraordinary=constant(1.5),
    ...     chi2=np.zeros((3, 6)), form="d", source="no tensor",
    ...     symmetry_tolerance=0.0)
    >>> orientation = CrystalOrientation.from_wave_normal(0.5, 0.0)
    >>> thresholds = CrystalThresholds(  # illustrative values: SEP 8 sets none yet
    ...     cutoff_fraction=0.05, separation_margin=1e-3, angular_margin=0.05,
    ...     birefringence_tolerance=1e-4, n_band_samples=16, anchor_tolerance=1e-3,
    ...     sign_bound=0.5, product_margin=0.5)
    >>> grid = FieldGrid.from_limits(1e-4, 1e-6, (5e-7, 2e-6), 1e-13)
    >>> space = PlaneWaveGrid()
    >>> problem, request = assemble_crystal(
    ...     grid, space, medium, orientation, np.zeros((1, 2, grid.n_omega), complex),
    ...     frame=CrystalFrame.direct(5e-9), thresholds=thresholds,
    ...     controller=PIController(rtol=1e-8, atol=1e-14), save_planes=[1e-4],
    ...     dz_max=1e-4, dz_init=1e-5)
    >>> record = crystal_record(
    ...     problem, crystal_tables_of(problem.route), medium=medium,
    ...     orientation=orientation, space=space, feedback_omega=None,
    ...     mask_warning=None)
    >>> record["kind"], record["transverse_measure"], record["field_map"].shape
    ('plane_wave', 'per_unit_area', (1, 3, 2, 129))
    >>> record["longitudinal_feedback_refused"] is None
    True
    """
    if crystal_tables_of(problem.route) is not tables:
        msg = (
            "crystal_record takes the tables the problem's route carries, "
            "crystal_tables_of(problem.route); got other tables"
        )
        raise DriverError(msg)
    if not np.array_equal(np.column_stack(crystal_columns(space)), tables.q):
        msg = (
            f"space {space!r} is not the grid the tables' {tables.q.shape[0]} columns "
            "were solved on: their wavevectors differ"
        )
        raise DriverError(msg)
    warning = _positive_or_none(mask_warning, "mask_warning")
    feedback = _positive_or_none(feedback_omega, "feedback_omega")
    grids = problem.grids
    frame = tables.frame
    if feedback is None:
        feedback = (
            float(grids.omega0)
            if frame.wavelength is None
            else 2.0 * math.pi * C / frame.wavelength
        )
    omega = np.asarray(grids.omega)
    active = np.flatnonzero(grids.active_mask)
    omega_active = omega[active]
    # The axial wavenumber the run stepped with: the operator on the mask is
    # -i (k_z - beta1 omega) less half the absorbers' power rates.
    phase = -np.imag(np.asarray(problem.linear.phi_constant)) + tables.beta1 * omega
    k_z = np.where(tables.admitted[:, None, :], phase, 0.0)
    kind = _kind(space)
    return {
        "kind": kind,
        "transverse_measure": _MEASURES[kind],
        "mask_warning": warning,
        "field_map": tables.field_map,
        "admitted": tables.admitted,
        "k_z": k_z,
        "space": _space(space),
        "q": tables.q,
        "column_weight": tables.column_weight,
        "product_box": tables.product_box,
        "active": active.astype(np.int64),
        "omega_active": omega_active,
        "principal_permittivity": medium.principal_permittivity(omega_active),
        "rotation": np.array(orientation.rotation),
        "medium": _medium(medium, orientation),
        "frame": {
            "label": frame.label,
            "wavelength": frame.wavelength,
            "group_delay": frame.group_delay,
            "plane_normal_axis": frame.plane_normal_axis,
        },
        "beta1": float(tables.beta1),
        "anchor_bin": int(tables.anchor_bin),
        "gauge_rule": tables.gauge_rule,
        "label_rule": _labels(medium, orientation, frame.plane_normal_axis),
        "thresholds": {
            entry.name: getattr(tables.thresholds, entry.name)
            for entry in dataclasses.fields(tables.thresholds)
        },
        "evanescent_rate": float(tables.evanescent_rate),
        "spectral_rate": tables.spectral_rate,
        "transverse_rate": tables.transverse_rate,
        "flux_convention": "equal-flux",
        "field_units": "V/m",
        **_feedback(
            medium,
            orientation,
            omega=feedback,
            separation_margin=tables.thresholds.separation_margin,
        ),
    }
