# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The record a crystal run's output keeps, so that the file is read without the solver.

:func:`crystal_record` gathers, from a translated crystal problem and its tables, what
SEP 8 section 5.6 asks a crystal file to hold: the gauged field map the run used, with
its sample mask and the branches' axial wavenumbers; the transverse grid and its
columns; the permittivity at the frequencies the run evaluated, with the orientation,
so that the map can be rebuilt as a check; the medium, the frame, the gauge and label
rules, the thresholds and the rates; the conventions; the mask-share warning level; the
estimate of the omitted 2 omega self-phase (the longitudinal part plus the
backward-harmonic cascade); and the axes and recipe that form the laboratory field
E(r, t) from a saved plane with h5py and numpy alone; on an envelope grid, also the
carrier, as requested and as moved onto the frequency lattice. It becomes
:attr:`solprop.output.metadata.RunMetadata.crystal` through
:func:`solprop.driver.metadata.metadata_for`. The manual page is
``docs/guide/results/output.md`` ("A crystal run's record").
"""

import dataclasses
import math
import numbers
import weakref
from collections.abc import Callable, Mapping, Sequence

import numpy as np

from solprop.constants import C
from solprop.coupling import space_record
from solprop.crystal import (
    CrystalMedium,
    CrystalOrientation,
    forward_branches,
    label_rule,
    longitudinal_feedback_index,
)
from solprop.crystal.tensor import contract, expand_contracted, rotate_tensor
from solprop.exceptions import CrystalError, DriverError
from solprop.grid import FreeGrid, LineGrid, PlaneWaveGrid, TimeGrid
from solprop.translate.crystal import crystal_columns
from solprop.translate.crystal_assembly import problem_branches
from solprop.translate.crystal_envelope import LATTICE_TOLERANCE
from solprop.translate.crystal_launch import MemberAccount
from solprop.translate.crystal_tables import CrystalTables
from solprop.translate.problem import PropagationProblem
from solprop.translate.routes import CrystalKind, crystal_tables_of

__all__ = [
    "ENVELOPE_SYNTHESIS_RECIPE",
    "SYNTHESIS_RECIPE",
    "crystal_record",
    "remember_crystal_record",
]

type _CrystalRecorder = Callable[[PropagationProblem, TimeGrid], dict[str, object]]
"""What builds a crystal problem's record from the problem and its run's time grid."""

type _LaunchRecorder = Callable[[], dict[str, object]]
"""What builds the configuration entries of a crystal problem's launch."""

_RECORDERS: weakref.WeakKeyDictionary[
    PropagationProblem, tuple[_CrystalRecorder, _LaunchRecorder]
] = weakref.WeakKeyDictionary()
"""The recorders of each crystal problem a simulation translated, held while it lives.

Keyed weakly, so a problem's entry goes with it; a recorder must not hold its problem,
which would keep the entry alive.
"""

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


def _medium(medium: CrystalMedium, d_lab: np.ndarray) -> dict[str, object]:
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
        "d_lab": d_lab,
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
    """Return the omitted 2 omega self-phase estimate at `omega`, or why it has none.

    The total the construction report gives: the longitudinal part plus the
    backward-harmonic cascade.
    """
    try:
        n2 = longitudinal_feedback_index(
            medium, orientation, omega=omega, separation_margin=separation_margin
        ).total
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


SYNTHESIS_RECIPE = (
    "The laboratory field E(r, t), V/m, at the transverse nodes from a saved plane "
    "A = /field[plane], shape (n_columns, 2, n_omega), in the optics convention; "
    "u = x, y, z is the laboratory component, j the branch, k the frequency bin, c "
    "the column and n the time sample. "
    "(1) a[c, j, k] = (-1)^k conj(A[c, j, k]) is the kernel's spectrum, whose phase "
    "origin is the first time sample, /crystal/synthesis/t_first. "
    "(2) E_c[u, k] = sum_j /crystal/field_map[c, u, j, k] a[c, j, k] (the map is "
    "real, so E = F_E A holds in the optics convention too). "
    "(3) At the node r = (/crystal/synthesis/x[m_x], /crystal/synthesis/y[m_y]), "
    "with r_0 = (x[0], y[0]) and q_c = /crystal/q[c]: "
    "E[u, k](r) = (1 / n_columns) sum_c E_c[u, k] exp(-1j q_c . (r - r_0)). The node "
    "spacing is dx = 2 pi / (n_x dq_x), with n_x = len(x) and dq_x the spacing of "
    "the distinct q_x of /crystal/q, and the same in y. The plane wave has one "
    "column, which is the field. "
    "(4) E(r, t_n) = irfft(E[u, :](r), n_t)[n] (numpy.fft.irfft, which divides by "
    "n_t), n_t = /crystal/synthesis/n_t, at t_n = t_first + n dt, "
    "dt = /crystal/synthesis/dt, t the time in the frame moving at /crystal/beta1. "
    "The kernel's plane wave is exp(1j (omega t - q . r - k_z z)). A reader working "
    "in the optics convention throughout uses its conjugate, on A itself: the "
    "transverse factor exp(+1j q_c . (r - r_0)), with the same origin r_0, and the "
    "time factor exp(-1j omega_k t), t measured from the window centre "
    "/crystal/synthesis/t_origin: E(r, t) = Re((2 - [k = 0 or k = n_t / 2]) / n_t "
    "sum_k E_opt[u, k](r) exp(-1j omega_k t)), omega_k = /crystal/synthesis/omega[k]."
)
"""How a reader forms a field-grid crystal file's laboratory field without solprop."""

ENVELOPE_SYNTHESIS_RECIPE = (
    "The laboratory field E(r, t), V/m, at the transverse nodes from a saved plane "
    "A = /field[plane], shape (n_columns, 2, n_omega), in the optics convention, of a "
    "run on an envelope grid: one complex envelope about the carrier "
    "omega0 = /crystal/synthesis/omega0, the carrier the run used "
    "(/crystal/carrier/reference_wavelength). The bins are in FFT order, not sorted: "
    "omega_k = /crystal/synthesis/omega[k] = omega0 + p_k domega, with the offsets "
    "p_k = 0, 1, ..., n_t / 2 - 1, -n_t / 2, ..., -1, n_omega = n_t and the bin "
    "spacing domega = 2 pi / (n_t dt) = omega[1] - omega[0]; "
    "/crystal/omega_active is in the same order. "
    "u = x, y, z is the laboratory component, j the branch, k the frequency bin, c "
    "the column and n the time sample. "
    "(1) a[c, j, k] = (-1)^k conj(A[c, j, k]) is the kernel's spectrum of the "
    "envelope, whose phase origin is the first time sample, "
    "/crystal/synthesis/t_first. "
    "(2) E_c[u, k] = sum_j /crystal/field_map[c, u, j, k] a[c, j, k]. "
    "(3) At the node r, as on a field grid: "
    "E[u, k](r) = (1 / n_columns) sum_c E_c[u, k] exp(-1j q_c . (r - r_0)), with "
    "r = (/crystal/synthesis/x[m_x], /crystal/synthesis/y[m_y]), r_0 = (x[0], y[0]) "
    "and q_c = /crystal/q[c]; the node spacing is dx = 2 pi / (n_x dq_x), with "
    "n_x = len(x) and dq_x the spacing of the distinct q_x of /crystal/q, and the "
    "same in y. The plane wave has one column, which is the field. "
    "(4) E(r, t_n) = Re(ifft(E[u, :](r))[n] exp(s 1j omega0 t_n)), the full sum over "
    "every bin with weight 1 (numpy.fft.ifft, which divides by "
    "n_t = /crystal/synthesis/n_t), s = /crystal/synthesis/carrier_sign = +1 (the "
    "kernel's carrier exp(+1j omega0 t)), at t_n = t_first + n dt = (n - n_t / 2) dt, "
    "dt = /crystal/synthesis/dt, t the time in the frame moving at /crystal/beta1. "
    "So a unit tone cos((omega0 + p domega) t) is the kernel's spectrum n_t (-1)^p "
    "at offset p, and the stored (optics) spectrum n_t. "
    "A reader working in the optics convention throughout uses A itself, the "
    "transverse factor exp(+1j q_c . (r - r_0)), and the time factor "
    "exp(-1j omega_k t), t measured from the window centre "
    "/crystal/synthesis/t_origin: E(r, t) = Re((1 / n_t) sum_k E_opt[u, k](r) "
    "exp(-1j omega_k t)), every bin with weight 1."
)
"""How a reader forms the laboratory field of an envelope-grid crystal file."""

_CARRIER_ENTRIES = (
    "requested_reference_wavelength",
    "reference_wavelength",
    "shift",
    "bin",
)
"""The entries of an envelope run's ``carrier`` group, in the order it is written."""

_CARRIER_ROUNDING = 8 * np.finfo(np.float64).eps
"""The relative rounding within which a carrier's entries must give the grid's omega0.

``2 pi c / lambda`` is two roundings from the grid's own, and the shift a difference
of two such numbers on the scale of omega0.
"""

_ROUNDING = 64 * np.finfo(np.float64).eps
"""The rounding factor of the checks that the medium and orientation are the run's.

An axial wavenumber is compared on the scale ``|k_z| + |beta1 omega|``: the record's
is read off the operator as ``-Im D + beta1 omega``, which rounds on that scale, and
the eigenvalue problem solved again rounds on the scale of ``|k_z|``. A branch field's
products are compared on the scale of the column's largest, within this factor divided
by the separation of the branch's root from its nearest other root, in units of
``omega / c``: an eigenvector solved again moves by the rounding over that
separation. The nearest root is a backward one, which the mask holds at least the
run's ``separation_margin`` away, or the other forward one, whose distance the
degeneracy and birefringence checks keep only above about ``birefringence_tolerance``
times a power of the angular margin, far below ``separation_margin`` near an optic
axis; so each sample is divided by the smaller of ``separation_margin`` and its own
forward split. The axial wavenumbers are compared within this factor alone, about a
thousand times tighter than the products on the builder's crystals (the products'
bound is divided by ``separation_margin``, 1e-3 there): a medium whose indices differ
from the run's by 5e-13 relative is refused by the wavenumbers, its products lying
within theirs.
"""


def _synthesis(
    problem: PropagationProblem, space: PlaneWaveGrid | FreeGrid
) -> dict[str, object]:
    """Return the axes and recipe that form the laboratory field from a saved plane."""
    grids = problem.grids
    if isinstance(space, PlaneWaveGrid):
        x, y = np.zeros(1), np.zeros(1)
    else:
        x, y = np.array(space.x), np.array(space.y)
    synthesis: dict[str, object] = {
        "omega": np.array(grids.omega),
        "n_t": int(grids.n_t),
        "dt": float(grids.dt),
        "t_first": -(grids.n_t / 2) * float(grids.dt),
        "t_origin": 0.0,
        "x": x,
        "y": y,
        "recipe": SYNTHESIS_RECIPE,
    }
    if problem.grid_kind == "envelope":
        # The envelope's carrier, the moved one the run used, and the sign of its
        # exponent in the kernel's convention: E = Re(envelope exp(+1j omega0 t)).
        synthesis |= {
            "omega0": float(grids.omega0),
            "carrier_sign": 1,
            "recipe": ENVELOPE_SYNTHESIS_RECIPE,
        }
    return synthesis


def _wavelength(carrier: Mapping[str, object], key: str) -> float:
    """Return a carrier's wavelength entry as a float; refuse one not finite and > 0."""
    value = carrier[key]
    if isinstance(value, numbers.Real) and not isinstance(value, bool):
        number = float(value)
        if math.isfinite(number) and number > 0.0:
            return number
    msg = f"carrier[{key!r}] must be a finite, positive wavelength in m, got {value!r}"
    raise DriverError(msg)


def _carrier(
    problem: PropagationProblem, carrier: Mapping[str, object] | None
) -> dict[str, object]:
    """Return the ``carrier`` group of an envelope run, checked against its grid.

    Empty when `carrier` is ``None`` on a field grid, or on an envelope grid off the
    frequency lattice, whose carrier was not moved and has no bin. Refused when
    ``None`` on an envelope grid on the lattice, whose record would not say which
    carrier was asked for; on a field grid, which has no carrier; and where an entry
    is missing, unknown, of the wrong type or not the grid's:
    the used wavelength must give the grid's ``omega0``, the shift must be the used
    carrier's angular frequency less the requested one's, and ``bin * d_omega`` the
    grid's ``omega0``, each within rounding.
    """
    grids = problem.grids
    omega0 = float(grids.omega0)
    d_omega = 2.0 * math.pi / (grids.n_to * grids.dt_fine)
    if carrier is None:
        mu = omega0 / d_omega
        if problem.grid_kind == "envelope" and abs(mu - round(mu)) <= LATTICE_TOLERANCE:
            msg = (
                "carrier=None was given for a run on an envelope grid whose carrier is "
                f"on the frequency lattice, omega0 / d_omega = {mu!r}: its record must "
                "say which carrier was requested, so pass carrier={"
                "'requested_reference_wavelength': ..., 'reference_wavelength': ..., "
                "'shift': ..., 'bin': ...}; only a grid off the lattice, whose carrier "
                "was not moved, takes None"
            )
            raise DriverError(msg)
        return {}
    if problem.grid_kind != "envelope":
        msg = (
            f"carrier {carrier!r} was given for a run on a {problem.grid_kind} "
            "grid: only an envelope grid has a carrier, so pass carrier=None"
        )
        raise DriverError(msg)
    if not isinstance(carrier, Mapping) or set(carrier) != set(_CARRIER_ENTRIES):
        msg = (
            f"carrier must be a mapping of exactly {list(_CARRIER_ENTRIES)}, got "
            f"{carrier!r}"
        )
        raise DriverError(msg)
    requested = _wavelength(carrier, "requested_reference_wavelength")
    used = _wavelength(carrier, "reference_wavelength")
    shift, bin_ = carrier["shift"], carrier["bin"]
    if not (
        isinstance(shift, numbers.Real)
        and not isinstance(shift, bool)
        and math.isfinite(float(shift))
    ):
        msg = f"carrier['shift'] must be a finite number in rad/s, got {shift!r}"
        raise DriverError(msg)
    shift = float(shift)
    if not isinstance(bin_, numbers.Integral) or isinstance(bin_, bool):
        msg = f"carrier['bin'] must be an integer, got {bin_!r}"
        raise DriverError(msg)
    rounding = _CARRIER_ROUNDING * omega0
    checks = (
        (
            "carrier['reference_wavelength']",
            used,
            abs(2.0 * math.pi * C / used - omega0) <= rounding,
            f"gives {2.0 * math.pi * C / used!r} rad/s",
        ),
        (
            "carrier['shift']",
            shift,
            abs(shift - (omega0 - 2.0 * math.pi * C / requested)) <= rounding,
            "is not the used carrier's angular frequency less the requested one's, "
            f"{omega0 - 2.0 * math.pi * C / requested!r} rad/s",
        ),
        (
            "carrier['bin']",
            bin_,
            abs(omega0 / d_omega - int(bin_)) <= LATTICE_TOLERANCE,
            f"is not the grid's carrier bin, omega0 / d_omega = {omega0 / d_omega!r}",
        ),
    )
    for name, value, holds, why in checks:
        if not holds:
            msg = (
                f"{name} = {value!r} {why}; the grid's carrier is omega0 = "
                f"{omega0!r} rad/s: the carrier given is not the run's"
            )
            raise DriverError(msg)
    return {
        "carrier": {
            "requested_reference_wavelength": requested,
            "reference_wavelength": used,
            "shift": shift,
            "bin": int(bin_),
        }
    }


def _launch(members: Sequence[MemberAccount]) -> dict[str, object]:
    """Return the ``launch`` group, one row per member; empty without members.

    The directions inside stay in the construction report: their number differs by
    member, as the carriers of its pulse do.
    """
    if not members:
        return {}
    readings = [one.component_energy for one in members]
    return {
        "launch": {
            "kind": [one.kind for one in members],
            "crossed": np.array([one.crossed for one in members]),
            "given": np.array([one.given for one in members]),
            "reflected": np.array([one.reflected for one in members]),
            "removed_share": np.array([one.removed_share for one in members]),
            "component_energy": np.array(
                [math.nan if one is None else one for one in readings]
            ),
            "cut": np.array(
                [one.cut if one.kind == "plane" else math.nan for one in members]
            ),
            "outside_box": np.array(
                [
                    one.outside_box if one.kind == "plane" else math.nan
                    for one in members
                ]
            ),
            "launched": np.stack([one.launched for one in members]),
        }
    }


def _checked_columns(tables: CrystalTables) -> np.ndarray:
    """Return the columns the branches are compared on: ``q = 0`` and one off-axis.

    Column 0 (``q = 0``) and, on a line or a Cartesian grid, the column of the
    largest ``|q_x|`` admitted at the anchor bin. At one frequency ``q = 0`` sees the
    transverse block of the inverse laboratory permittivity ``eta`` (through ``k_z``)
    and ``eta_xz``, ``eta_yz`` (through ``E_z``); the off-axis column adds
    ``eta_zz``, so the two see the whole tensor.
    """
    columns = [0]
    if len(tables.q) > 1:
        admitted = np.flatnonzero(tables.admitted[:, int(tables.anchor_bin)])
        columns.append(int(admitted[np.argmax(np.abs(tables.q[admitted, 0]))]))
    return np.array(columns)


def _refuse_another(what: str) -> None:
    """Raise the refusal of a medium or orientation that is not the run's."""
    msg = f"the medium and orientation given are not the run's: {what}"
    raise DriverError(msg)


def _check_crystal(
    tables: CrystalTables,
    k_z: np.ndarray,
    medium: CrystalMedium,
    orientation: CrystalOrientation,
    omega: np.ndarray,
) -> np.ndarray:
    """Refuse a medium or orientation that is not the run's; return ``d_lab``.

    The laboratory tensor must contract to the tables' exactly (the same
    arithmetic). On each column of :func:`_checked_columns`, at every active bin where
    it is admitted, the forward branches' axial wavenumbers and the products
    ``e_u e_v`` of each branch's laboratory field, which the gauge's sign leaves
    unchanged, must be the run's within the bounds of :data:`_ROUNDING`.
    """
    d_lab = rotate_tensor(expand_contracted(medium.d), orientation.rotation)
    if not np.array_equal(contract(d_lab), tables.d_lab):
        _refuse_another(
            "their laboratory tensor differs from the one the tables were built with"
        )
    columns = _checked_columns(tables)
    column, bins = np.nonzero(tables.admitted[columns])
    column = columns[column]
    permittivity = np.zeros((omega.size, 3, 3))
    active = np.unique(bins)
    permittivity[active] = medium.permittivity_lab(omega[active], orientation)
    branches = forward_branches(
        permittivity[bins],
        omega[bins],
        tables.q[column, 0],
        tables.q[column, 1],
        separation_margin=tables.thresholds.separation_margin,
    )
    run = k_z[column, :, bins]
    scale = np.abs(run) + np.abs(tables.beta1 * omega[bins])[:, None]
    wavenumber = np.max(np.abs(np.asarray(branches.k_z) - run) / scale, axis=-1)
    electric = np.asarray(branches.electric)
    recorded = tables.field_map[column, :, :, bins]
    products = np.einsum("suj,svj->suvj", electric, electric)
    expected = np.einsum("suj,svj->suvj", recorded, recorded)
    field = np.max(np.abs(products - expected), axis=(1, 2, 3)) / np.max(
        np.abs(expected), axis=(1, 2, 3)
    )
    # The nearer of a backward root (at least the margin away on the mask) and the
    # other forward root sets how far an eigenvector solved again can move.
    split = np.abs(run[:, 0] - run[:, 1]) * C / omega[bins]
    separation = np.minimum(tables.thresholds.separation_margin, split)
    excess = np.maximum(wavenumber / _ROUNDING, field * separation / _ROUNDING)
    if np.max(excess) > 1.0:
        worst = int(np.argmax(excess))
        _refuse_another(
            f"at bin {int(bins[worst])}, column q = "
            f"{tables.q[column[worst]].tolist()} rad/m, their branches differ from "
            "the run's beyond rounding (axial wavenumber by "
            f"{wavenumber[worst]:.3g}, field products by {field[worst]:.3g}, relative)"
        )
    return d_lab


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
    carrier: Mapping[str, float | int] | None = None,
    launch: Sequence[MemberAccount] = (),
) -> dict[str, object]:
    r"""Return the record a crystal run's output keeps (SEP 8 section 5.6).

    Everything a reader needs to form the laboratory fields of the stored amplitudes
    without the solver, and to rebuild the field map as a check. The entries, with
    their units (each is also written beside its dataset in an HDF5 file):

    - ``kind`` (``"plane_wave"``, ``"line"`` or ``"cartesian"``),
      ``transverse_measure`` (``"per_unit_area"``, ``"per_unit_width"`` or ``"area"``)
      and ``mask_warning`` (dimensionless, or ``None``);
    - ``field_map``, the run's :math:`F_E`, float64, ``(n_columns, 3, 2, n_omega)``,
      dimensionless (``E = F_E a`` in V/m, in the stored optics convention and the
      kernel's alike, since ``F_E`` is real); ``admitted``, the
      sample mask, bool, ``(n_columns, n_omega)``; ``k_z``, rad/m,
      ``(n_columns, 2, n_omega)``, read off the linear operator as
      ``-Im D + beta1 omega`` on the mask and 0.0 off it. The map costs 48 bytes per
      transverse-spectral sample (3 components times 2 branches, float64), once per
      file however many planes are saved;
    - ``space``, the transverse grid's class and constructor arguments (lengths in m;
      the plane wave's record is its class alone), ``q``, rad/m, ``(n_columns, 2)``,
      the physical wavevector each column was solved at, ``column_weight``
      ``(n_columns,)``, 1, m or m², ``product_box`` ``(n_columns,)``, and
      ``handed_over``, whether the launch has a field plane of an earlier stage, whose
      light may lie outside that box;
    - ``active``, the active bins, ``omega_active``, rad/s, ``(n_active,)``, and
      ``principal_permittivity``, dimensionless, ``(n_active, 3)``, the principal
      permittivity there; ``rotation``, ``(3, 3)``: together the laboratory
      permittivity ``R diag(eps) R^T`` the run used, as
      :meth:`~solprop.crystal.medium.CrystalMedium.permittivity_lab` forms it;
    - ``medium``: the three index models' names, sources, citations and wavelength
      ranges (m), the optic class, the tensor's form, source, symmetrisation and
      Kleinman tolerance and defect, ``d_lab`` ``(3, 3, 3)`` in m/V (SI), and the
      Kerr coefficient ``chi3`` (m²/V²) with its source, or ``None``;
    - ``frame`` (label, wavelength in m, group delay in s/m, plane-normal axis; the
      fields a frame does not set are ``None``), ``beta1`` s/m and ``anchor_bin``;
    - ``gauge_rule``, and ``label_rule`` (family, unit direction, labels, or ``None``
      for each with ``refused`` the reason, for an isotropic medium or a biaxial
      wave normal off a principal plane);
    - ``thresholds``, every field of
      :class:`~solprop.crystal.thresholds.CrystalThresholds`;
      ``evanescent_rate``, 1/m (a field rate), ``spectral_rate`` ``(n_omega,)`` and
      ``transverse_rate`` ``(n_columns,)``, 1/m (power rates);
    - ``flux_convention`` (``"equal-flux"``) and ``field_units`` (``"V/m"``);
    - ``longitudinal_feedback_omega``, rad/s, and ``longitudinal_feedback_n2``,
      m²/W, ``(2,)``, the total (longitudinal part plus backward-harmonic cascade)
      of :func:`~solprop.crystal.feedback.longitudinal_feedback_index`, or ``None`` with
      ``longitudinal_feedback_refused`` the reason, as when ``2 omega`` lies outside
      a model's range;
    - ``synthesis``: the full frequency axis ``omega`` (rad/s), ``n_t``, ``dt`` (s),
      the time of the first sample ``t_first`` (s, the kernel's phase origin) and
      the stored spectra's ``t_origin`` (0.0 s, the window centre), the node axes
      ``x`` and ``y`` (m), and ``recipe``, :data:`SYNTHESIS_RECIPE`: how the
      laboratory field ``E(r, t)`` is formed from a saved plane without solprop. On
      an envelope grid ``omega`` is in FFT order, ``omega0 + offset * d_omega``,
      and so are ``active`` and ``omega_active``; the group adds the carrier
      ``omega0`` (rad/s, the one the run used) and ``carrier_sign`` (+1, the sign of
      the carrier's exponent in the kernel's convention), and ``recipe`` is
      :data:`ENVELOPE_SYNTHESIS_RECIPE`;
    - ``carrier``, on an envelope grid only and when `carrier` is given (SEP 8
      section 4.9): ``requested_reference_wavelength`` (m), the carrier asked for;
      ``reference_wavelength`` (m), the one the run used, moved onto the frequency
      lattice; ``shift`` (rad/s), the used carrier's angular frequency less the
      requested one's; and ``bin``, the used carrier's bin ``m``,
      ``omega0 = m d_omega``;
    - ``launch``, when `launch` is given (SEP 62 section 5.2), one row per launch
      member: ``kind``, what it is (:data:`~solprop.crystal.launch.MemberKind`);
      ``crossed``, whether it came through the entrance face; ``given``,
      ``reflected`` and ``component_energy`` (J, J/m or J/m² by kind; the last NaN
      for a member that did not cross), ``removed_share`` (dimensionless), and, for a
      field plane and NaN for any other member, ``cut``, the energy off the sample mask
      (in the same unit), and ``outside_box``, the share of `given` launched outside
      the product box, each ``(n_members,)``; and ``launched``, its energy per branch
      and bin, ``(n_members, 2, n_omega)``.

    The resume key holds what the caller asked for and the exact inputs. It leaves
    out what the solver derives (the map, the mask, ``k_z``, ``beta1``, the label
    direction and the feedback index), the texts of refusals, the warning level,
    which changes what a run reports and not what it computes, ``synthesis``,
    which follows from the keyed grid, ``carrier``, which the keyed grid and
    frame hold, and ``launch`` and ``handed_over``, which follow from the keyed launch
    and entrance.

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
        The pump frequency of the estimate of the omitted ``2 omega`` self-phase,
        rad/s, finite and positive; ``None`` takes the frame's:
        ``2 pi c / wavelength`` for a branch frame, the grid's ``omega0`` for a
        direct one.
    mask_warning : float or None
        The mask-share warning level the run used, finite and positive; ``None``
        when it asked for none. A threshold of SEP 8 Appendix E: no default.
    carrier : mapping or None, optional
        An envelope run's carrier: ``requested_reference_wavelength`` and
        ``reference_wavelength`` (m, finite and positive), ``shift`` (rad/s) and
        ``bin`` (int), exactly these. ``None``, the default, writes no ``carrier``
        group; a field grid takes only ``None``, and so, in effect, does an envelope
        grid off the frequency lattice, whose carrier has no bin. An envelope grid
        on the lattice refuses ``None``: a record without the group would not say
        which carrier the run's grid was built from, nor whether it was moved.
    launch : sequence of MemberAccount, optional
        The realised launch's energy accounts
        (:attr:`~solprop.translate.crystal_launch.LaunchState.members`), in the
        launch's order. Empty, the default, writes no ``launch`` group.

    Returns
    -------
    dict
        The record above, ready for
        :func:`solprop.driver.metadata.metadata_for`'s ``crystal``.

    Raises
    ------
    DriverError
        If `tables` is not the problem's route's; if `space` is not the grid its
        columns were solved on; if `medium`'s ``chi3`` is not the tables' Kerr
        coefficient (``None`` holds as 0.0); if `medium` and `orientation` give
        another laboratory
        tensor than the tables', or other axial wavenumbers or branch-field products
        ``e_u e_v`` beyond rounding at any admitted active bin of ``q = 0`` or, on a
        line or a Cartesian grid, of the column of the largest ``|q_x|`` admitted at
        the anchor (see Notes); if `feedback_omega` or `mask_warning` is neither
        ``None`` nor finite and positive; if `carrier` is ``None`` on an envelope
        grid whose carrier is on the frequency lattice; or if `carrier` is given on a
        field grid,
        or does not hold exactly its four entries, of their types, or is not the
        grid's: ``2 pi c / reference_wavelength`` and ``bin * d_omega`` must each be
        the grid's ``omega0``, and ``shift`` the grid's ``omega0`` less
        ``2 pi c / requested_reference_wavelength``, within rounding.

    Notes
    -----
    What is compared: the laboratory tensor, exactly; and, at every active bin where
    the column is admitted, the axial wavenumbers and the sign-free products
    ``e_u e_v`` of each branch's laboratory field, on column 0 (``q = 0``) and, on a
    line or a Cartesian grid, on the column of the largest ``|q_x|`` admitted at the
    anchor. At one frequency ``q = 0`` fixes the transverse block of the inverse
    laboratory permittivity ``eta`` (through ``k_z``) and ``eta_xz``, ``eta_yz``
    (through ``E_z = eta D``, ``D`` transverse); the off-axis column adds ``eta_zz``.

    What remains indistinguishable:

    - on the plane wave, ``eta_zz`` at every bin. A crystal that differs from the
      run's there alone is accepted and recorded. Nothing a plane-wave run computes
      depends on it, but a field map rebuilt off the axis, and the record's feedback
      estimate, would;
    - on a line or a Cartesian grid, ``eta_zz`` at the bins where the off-axis column
      is not admitted;
    - a rotation that gives the run's laboratory permittivity and tensor: it is the
      same crystal to the run, and is accepted with its own rotation recorded. A
      uniaxial crystal turned by pi about its optic axis is one; on a run with
      ``d = 0`` it changes no number the run computed.

    A mirror that reverses the laboratory ``eps_xz`` or ``eps_yz`` (``psi = pi``, or
    ``theta`` for ``-theta``) keeps the wavenumbers at ``q = 0`` but reverses each
    branch's ``E_z`` against its ``E_x``: the field products at ``q = 0`` refuse it on
    every kind, the plane wave included. A permittivity that is the run's at some
    bins only is refused wherever it changes what those comparisons see.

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
    # The tables hold no Kerr term as 0.0 and a coefficient as its float, so the
    # comparison is exact.
    chi3 = 0.0 if medium.chi3 is None else medium.chi3
    if chi3 != tables.chi3:
        msg = (
            f"medium's chi3 {medium.chi3!r} is not the Kerr coefficient the run's "
            f"tables carry, {tables.chi3!r}: the record would state a Kerr term the "
            "run did not have"
        )
        raise DriverError(msg)
    warning = _positive_or_none(mask_warning, "mask_warning")
    carrier_group = _carrier(problem, carrier)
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
    # The axial wavenumber the run stepped with, from its operator.
    k_z = problem_branches(problem).k_z
    d_lab = _check_crystal(tables, k_z, medium, orientation, omega)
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
        "handed_over": tables.handed_over,
        "active": active.astype(np.int64),
        "omega_active": omega_active,
        "principal_permittivity": medium.principal_permittivity(omega_active),
        "rotation": np.array(orientation.rotation),
        "medium": _medium(medium, d_lab),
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
        "synthesis": _synthesis(problem, space),
        **carrier_group,
        **_launch(launch),
    }


def remember_crystal_record(
    problem: PropagationProblem,
    recorder: _CrystalRecorder,
    launch: _LaunchRecorder,
) -> None:
    """Remember how to build a translated crystal problem's record and launch.

    The problem carries the crystal's tables but not the crystal (its medium's models
    and provenance, its orientation, its transverse grid, its warning level), which
    the record states: the translation that made it remembers them here, so that
    ``metadata_for`` without a record derives the one the simulation writes.

    Parameters
    ----------
    problem : solprop.translate.problem.PropagationProblem
        The problem, held weakly.
    recorder : callable
        ``recorder(problem, grid)`` returns the record; it must not hold `problem`.
    launch : callable
        ``launch()`` returns the entries of the run's configuration that say where its
        planes lie and when: ``realised_launch``, with the run's axis, and, for a run
        launched from a field plane, ``coupling``, whose origin is its time origin.
    """
    _RECORDERS[problem] = recorder, launch


def _derived_launch(problem: PropagationProblem) -> dict[str, object]:
    """Return a crystal problem's launch entries, from the simulation that made it.

    Empty for a problem of another route and for one that no simulation translated.
    """
    recorders = _RECORDERS.get(problem)
    return {} if recorders is None else recorders[1]()


def _derived_crystal_record(
    problem: PropagationProblem, grid: TimeGrid
) -> dict[str, object] | None:
    """Return a crystal problem's record, derived from the simulation that made it.

    ``None`` for a problem of another route. Refused for a crystal problem that no
    simulation translated (one assembled directly, or a copy), and for a grid other
    than the problem's own: an envelope run's record states the moved carrier.
    """
    if crystal_tables_of(problem.route) is None:
        return None
    recorders = _RECORDERS.get(problem)
    if recorders is None:
        msg = (
            "this crystal problem was not translated by Simulation.from_crystal, so "
            "its record (medium, orientation, transverse grid, warning level) cannot "
            "be derived from it, and without one the file would be read back as "
            "another basis. Pass it: metadata_for(problem, request, grid, "
            "crystal=crystal_record(problem, tables, medium=..., orientation=..., "
            "space=..., feedback_omega=..., mask_warning=...)), or use "
            "Simulation.metadata()"
        )
        raise DriverError(msg)
    grids = problem.grids
    if grid.omega0 != grids.omega0 or not np.array_equal(grid.omega, grids.omega):
        msg = (
            f"the grid given (reference frequency {grid.omega0:.10g} rad/s, "
            f"{grid.n_omega} bins) is not the one this crystal problem was translated "
            f"on ({grids.omega0:.10g} rad/s, {grids.omega.size} bins): on an envelope "
            "grid the carrier moves onto the frequency lattice, and the record states "
            "the moved carrier. Pass the simulation's grid, simulation.grid"
        )
        raise DriverError(msg)
    return recorders[0](problem, grid)
