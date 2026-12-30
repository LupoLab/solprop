# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Move a field plane onto another temporal lattice, or another reference.

:func:`regrid` is the one controlled temporal conversion of SEP 31 (section 4.5): each
target bin receives the finite-time Fourier sum of the source's analytic signal, zero
outside its window, shifted by the change of reference
(:class:`~solprop.coupling.plane.PlaneReference`) so that the absolute spectrum is
unchanged. It is a direct sum, evaluated only on target bins inside the source
lattice's span (beyond it the sum returns aliases), with the identical lattice in an
unchanged reference copied inside the target's band and zeroed outside it, as the sum
leaves it. Light outside the target's band or window is removed only on request
(``crop_band``, ``truncate``) and its share reported in a :class:`RegridReport`, as is
light outside the plane's own band, where its medium or guide is not evaluated. A
metric with its medium is evaluated on the new grid; a table without one, and a modal
plane's profiles, are kept on the same lattice where they cover the light of the result,
as after a cut in time they may not, and the metric is unknown otherwise. A
record with light at its edges is not extended without ``truncate``; nothing is
renormalised. :data:`DEFAULT_TOLERANCE` is the share of a record's norm below which a
band or window counts as unoccupied.

The map and the normalisation it preserves are in ``docs/guide/workflows/coupling.md``,
section "Moving a plane between grids".
"""

import dataclasses
import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from jaxtyping import Complex, Float

from solprop._display import Displayed, engineering, line
from solprop.coupling.plane import (
    AnalyticRecord,
    FieldPlane,
    NodalField,
    PlaneMetric,
    PlaneReference,
    lattice_identity,
)
from solprop.coupling.port import evaluated_on_band
from solprop.exceptions import CouplingError
from solprop.grid import LineGrid, TimeGrid
from solprop.spatial import SpatialFlux

__all__ = ["DEFAULT_TOLERANCE", "RegridReport", "regrid"]

DEFAULT_TOLERANCE = 1e-10
"""Share of a record's norm below which a band or a window is unoccupied.

Ten digits below the record: well above the rounding of a double-precision sum over
a few thousand samples (about 1e-13 relative), and well below any share a person
would call physical light. A share above it is occupied, and removing it is lossy.
"""

_CHUNK_ELEMENTS = 2**22
"""Largest number of complex exponentials held at once by the direct sum (64 MiB)."""


@dataclass(frozen=True)
class RegridReport(Displayed):
    """What a temporal conversion did, and what it removed.

    The shares are of the source's **record norm**: the time-integrated squared
    analytic signal of every column, weighted by the column's transverse weight
    (one for a modal basis, the Parseval weight times ``eps0 c / 2`` for a spatial
    one), so that on an identity metric it is the energy in joules, and on a
    spatial one the vacuum-equivalent energy. The energies are physical, and those of a
    line plane, record norm included, are per metre of y.

    Attributes
    ----------
    method : {'copy', 'direct'}
        Identity copy on an identical lattice and reference (the bins outside the
        target's band zeroed), or the direct sum.
    source_lattice, target_lattice : str
        :func:`~solprop.coupling.plane.lattice_identity` of the two grids.
    shift : float
        Record-time shift applied, ``old delay - new delay``, s.
    phase_shift : float
        Phase applied, ``old phase - new phase``, rad.
    record_norm : float
        The source's record norm, in its units (above).
    window_loss : float
        Share of the record norm outside the target window after the shift.
    band_loss : float
        Share of the record norm outside the target's active band, with what a record
        cut at its window's edge spreads there, or, unless the plane holds bare mode
        powers, outside its own. An admittance or Gram metric counts none of the latter
        in `energy_in`.
    edge_share : float
        Share of the record norm inside the source's temporal collar.
    truncated : bool
        Whether the record was declared zero outside its window or cropped to the
        target's (`truncate`).
    energy_in : float or None
        Physical energy of the source, J, or J/m for a line plane; None when its
        metric is unknown.
    energy_out : float or None
        Physical energy of the result, J, or J/m for a line plane; None when its
        metric is unknown.
    energy_unit : {'J', 'J/m'}
        The unit of both: J/m for a plane on a :class:`solprop.grid.LineGrid`, and J,
        the default, otherwise.
    """

    method: Literal["copy", "direct"]
    source_lattice: str
    target_lattice: str
    shift: float
    phase_shift: float
    record_norm: float
    window_loss: float
    band_loss: float
    edge_share: float
    truncated: bool
    energy_in: float | None
    energy_out: float | None
    energy_unit: Literal["J", "J/m"] = "J"

    def _energies(self) -> list[str]:
        """Return both energies with their unit, ``unknown`` where there is none."""
        return [
            "unknown" if energy is None else engineering(energy, self.energy_unit)
            for energy in (self.energy_in, self.energy_out)
        ]

    def __repr__(self) -> str:
        """Return a one-line description.

        Returns
        -------
        str
            For example ``RegridReport(direct, 1 uJ in, 1 uJ out)``.
        """
        before, after = self._energies()
        return line(
            "RegridReport",
            [("", self.method), ("", f"{before} in"), ("", f"{after} out")],
        )

    def _describe(self) -> tuple[str, list[tuple[str, object]]]:
        """Return the title and rows of the printed block.

        - Returns: the title and ``(key, value)`` rows.
        """
        before, after = self._energies()
        rows: list[tuple[str, object]] = [
            ("method", self.method),
            ("energy in", before),
            ("energy out", after),
            ("time shift", engineering(self.shift, "s")),
            ("phase shift", f"{self.phase_shift:.4g} rad"),
            ("window loss", f"{self.window_loss:.3e} of the record"),
            ("band loss", f"{self.band_loss:.3e} of the record"),
            ("edge share", f"{self.edge_share:.3e} of the record"),
            ("truncated", self.truncated),
        ]
        return "RegridReport: a plane moved to another time grid", rows


def _q(grid: TimeGrid) -> Float[np.ndarray, " n_omega"]:
    """Return the analytic-signal factor of each stored bin."""
    factor = np.ones(grid.n_omega)
    if grid.kind == "field":
        factor[1:-1] = 2.0
    return factor


def _analytic(
    samples: Complex[np.ndarray, "n_columns n_omega"], grid: TimeGrid
) -> Complex[np.ndarray, "n_columns n_t"]:
    """Return a record's analytic signal at its own time samples.

    ``a_j = sum_k q_k s_k exp(-i omega_k t_j) / N`` in the optics convention. With
    ``omega_k = omega_c + kappa_k d_omega`` (``omega_c`` the carrier of an envelope
    grid, zero on a field grid) and ``t_j = t_0 + j dt`` it is one FFT.
    """
    centre = grid.omega0 if grid.kind == "envelope" else 0.0
    kappa = np.rint((grid.omega - centre) / grid.d_omega).astype(np.int64)
    full = np.zeros((samples.shape[0], grid.n_t), dtype=np.complex128)
    origin = np.exp(-1j * kappa * grid.d_omega * float(grid.t[0]))
    full[:, kappa % grid.n_t] = samples * (_q(grid) * origin)[None, :]
    carrier = np.exp(-1j * centre * grid.t)
    return carrier[None, :] * np.fft.fft(full, axis=-1) / grid.n_t


def _column_weights(plane: FieldPlane) -> Float[np.ndarray, " n_modes"]:
    """Return the transverse weight each column's record norm carries.

    - Returns: one per column: the metric's Parseval weights times its scale for a
      spatial plane, ones otherwise.
    """
    metric = plane.metric
    if metric.weights is not None:
        return metric.scale * metric.weights
    return np.ones(plane.samples.shape[0])


def _target_metric(plane: FieldPlane, grid: TimeGrid, same: bool) -> PlaneMetric:
    """Return the result's metric on the target grid.

    - ``same``: whether the two grids share a lattice. Their bands may still differ,
      and a metric is evaluated on its grid's band alone.
    """
    metric = plane.metric
    if metric.kind in ("identity", "unknown") or (
        same and np.array_equal(plane.grid.active_mask, grid.active_mask)
    ):
        return metric
    flux = metric.flux
    if flux is not None and flux.medium is not None:
        return PlaneMetric.from_flux(
            SpatialFlux.resolve(grid, flux.space, flux.medium, z=flux.z, side=flux.side)
        )
    if same:
        return metric  # held to the light it reaches by _within_tables
    return PlaneMetric(
        "unknown",
        reason=(
            "the source metric is tabulated on its own frequencies and the plane "
            "carries no medium to evaluate it on the new lattice"
        ),
    )


def _within_tables(plane: FieldPlane) -> FieldPlane:
    """Return a converted plane without the tables that do not reach all its light.

    The direct sum of a cut record puts light in bins that were dark, and a metric or
    profiles kept from the source grid may never have been evaluated there. What a table
    covers is part of it, so that it holds after several conversions or a file.
    """
    metric, profiles = plane.metric, plane.profiles
    light = _column_weights(plane)[:, None] * np.sum(np.abs(plane.samples) ** 2, axis=1)
    allowed = DEFAULT_TOLERANCE * float(np.sum(light))
    live = metric.flux is not None and metric.flux.medium is not None
    covered = None if live else _covered(metric)
    if covered is not None:
        beyond = float(np.sum(light, where=~covered))
        if beyond > allowed:
            share = beyond / float(np.sum(light))
            metric = PlaneMetric("unknown", reason=_beyond_reason(metric, share))
    provenance = plane.provenance
    if profiles is not None:
        beyond = float(np.sum(light, where=~(profiles.effective_index > 0.0)))
        if beyond > allowed:
            profiles = None
            provenance = provenance.then(
                "regrid: profiles left out, evaluated on a narrower band than the light"
            )
    return dataclasses.replace(
        plane, metric=metric, profiles=profiles, provenance=provenance
    )


def _covered(metric: PlaneMetric) -> np.ndarray | None:
    """Return where a tabulated metric was evaluated; None for everywhere.

    - Returns: a boolean per bin of all columns, shape ``(1, n_omega)``, for an
      admittance, and per channel and bin for a Gram, as it records it.
    """
    if metric.admittance is not None:
        # A column alone may be zero where it does not propagate, but not all of them.
        return np.any(metric.admittance != 0.0, axis=0)[None]
    return metric.covered


def _check_options(tolerance: float, method: str) -> None:
    """Refuse a tolerance that is no share, and a method that is not one of the two."""
    if not (math.isfinite(tolerance) and 0.0 <= tolerance < 1.0):
        msg = f"tolerance is a share in [0, 1), got {tolerance!r}"
        raise CouplingError(msg)
    if method not in ("auto", "direct"):
        msg = f"method is 'auto' or 'direct', got {method!r}"
        raise CouplingError(msg)


def _checked(plane: FieldPlane, lost: float) -> AnalyticRecord | None:
    """Return an analytic plane's record for what a conversion keeps of it.

    What the window misses and the nodes do not resolve is a matter of the transverse
    grid, which stays. It is a share of the energy: the light removed may have had none
    of the error, so that the share rises as the energy falls.

    - ``lost``: the share of the record removed.
    """
    record = plane.analytic
    if record is None or not 0.0 < lost < 1.0:
        return record
    return dataclasses.replace(
        record,
        domain_change=record.domain_change / (1.0 - lost),
        resolution_change=record.resolution_change / (1.0 - lost),
    )


def _beyond_reason(metric: PlaneMetric, share: float) -> str:
    """Say why a table was not kept, and what to do."""
    if metric.kind == "dense":
        return (
            f"the guide's Gram was not evaluated where {share:.3e} of the light now "
            "lies, and regrid cannot evaluate it: convert the plane within the band "
            "of its own grid"
        )
    return (
        f"the plane's admittance was not evaluated where {share:.3e} of the light now "
        "lies, and the plane carries no medium to evaluate it: give the plane its "
        "medium before regrid, load_field_plane(path, medium=...) or "
        "field_plane(run, source=...)"
    )


def _within_band(grid: TimeGrid, omega: np.ndarray) -> np.ndarray:
    """Return which absolute frequencies lie inside a grid's active band.

    - ``omega``: absolute angular frequencies, rad/s.
    - Returns: boolean mask of the same shape.
    """
    active = grid.omega[grid.active_mask]
    return (omega >= float(np.min(active))) & (omega <= float(np.max(active)))


def _band_limited(nodal: NodalField | None, in_band: np.ndarray) -> NodalField | None:
    """Return nodal fields with the bins outside a band zeroed, as the samples are."""
    if nodal is None:
        return None
    magnetic = (
        None if nodal.magnetic is None else np.where(in_band, nodal.magnetic, 0.0)
    )
    return dataclasses.replace(
        nodal, electric=np.where(in_band, nodal.electric, 0.0), magnetic=magnetic
    )


def regrid(
    plane: FieldPlane,
    grid: TimeGrid,
    *,
    phase: float | None = None,
    delay: float | None = None,
    truncate: bool = False,
    crop_band: bool = False,
    tolerance: float = DEFAULT_TOLERANCE,
    method: Literal["auto", "direct"] = "auto",
) -> tuple[FieldPlane, RegridReport]:
    r"""Convert a plane to another temporal lattice and reference.

    The module's notes give the map. The plane's transverse representation, basis,
    geometry and medium are unchanged; only the temporal record moves. The metric of the
    result is ``unknown``, with the reason, where the plane has no medium to evaluate it
    for all the light: :meth:`~solprop.coupling.plane.FieldPlane.energy` then raises.

    Parameters
    ----------
    plane : FieldPlane
        The source.
    grid : solprop.grid.TimeGrid
        The receiving temporal grid, field or envelope, of any length, spacing and
        carrier.
    phase : float or None, optional
        The result's reference phase, rad; None keeps the plane's.
    delay : float or None, optional
        The result's reference delay (time origin), s; None keeps the plane's. A
        later delay moves the record earlier in the window.
    truncate : bool, optional
        Declare the record zero outside its window, so that a larger or shifted
        target may extend it, and allow the part outside the target window to be
        cut, with its share reported. What the cut spreads outside the target's band
        is in `band_loss`. Default False refuses both.
    crop_band : bool, optional
        Allow light outside the target's active band to be removed, and light outside
        the plane's own, where its medium or guide is not evaluated, with their share
        reported. Bare mode powers need neither and are kept.
        Default False refuses both.
    tolerance : float, optional
        Share of the record norm below which a band or a window counts as
        unoccupied; default :data:`DEFAULT_TOLERANCE`.
    method : {'auto', 'direct'}, optional
        ``'auto'`` copies on an identical lattice in an unchanged reference and
        evaluates the direct sum otherwise; ``'direct'`` always evaluates it.

    Returns
    -------
    tuple
        The converted :class:`~solprop.coupling.plane.FieldPlane` and its
        :class:`RegridReport`.

    Raises
    ------
    CouplingError
        If the target band or the plane's own cannot hold the occupied frequencies, or
        those that a record cut at its window's edge spreads to; the
        target window the record, or a nonlocalised or unknown-exterior record would be
        extended, without the matching permission; or a value is invalid.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.coupling import FieldPlane, PlaneBasis, PlaneGeometry, regrid
    >>> from solprop.coupling import basis_identity
    >>> from solprop.fourier import spectrum_to_optics
    >>> from solprop.grid import EnvelopeGrid
    >>> from solprop.pulses import GaussianPulse
    >>> source = EnvelopeGrid.from_limits(1.0, 800e-9, (600e-9, 1.2e-6), 1e-12)
    >>> target = EnvelopeGrid.from_limits(1.0, 800e-9, (500e-9, 1.5e-6), 2e-12)
    >>> pulse = GaussianPulse(wavelength=800e-9, fwhm=30e-15, energy=1e-6)
    >>> samples = spectrum_to_optics(pulse.build(source), kind="envelope")
    >>> basis = PlaneBasis("modal", basis_identity("modal", {"modes": ["one"]}))
    >>> plane = FieldPlane.from_samples(samples, source, PlaneGeometry(0.0),
    ...                                 exterior="zero", basis=basis)
    >>> moved, report = regrid(plane, target)
    >>> bool(np.isclose(moved.energy(), plane.energy(), rtol=1e-9))
    True
    >>> report.method, report.band_loss < 1e-10
    ('direct', True)
    """
    _check_options(tolerance, method)
    old = plane.reference
    new = PlaneReference(
        old.phase if phase is None else phase,
        old.delay if delay is None else delay,
        old.calibrated,
    )
    shift = old.delay - new.delay
    phase_shift = old.phase - new.phase
    source_grid = plane.grid
    same = lattice_identity(source_grid) == lattice_identity(grid) and np.array_equal(
        source_grid.omega, grid.omega
    )
    n_modes, n_pol, _ = plane.samples.shape
    columns = plane.samples.reshape(n_modes * n_pol, source_grid.n_omega)
    weights = np.repeat(_column_weights(plane), n_pol)

    q_source = _q(source_grid)
    per_bin = np.sum(weights[:, None] * np.abs(columns * q_source) ** 2, axis=0)
    total_bins = float(np.sum(per_bin))
    # Parseval on the source lattice: sum_j |a_j|^2 dt = (dt/N) sum_k |q s|^2.
    record_norm = total_bins * source_grid.dt / source_grid.n_t
    in_target = _within_band(grid, source_grid.omega)
    measured = (
        _within_band(source_grid, source_grid.omega)
        if evaluated_on_band(plane)
        else np.ones(source_grid.n_omega, dtype=bool)
    )
    band_loss, off_target, unmeasured = (
        0.0 if total_bins == 0.0 else float(np.sum(per_bin[~kept]) / total_bins)
        for kept in (in_target & measured, in_target, measured)
    )
    if band_loss > tolerance and not crop_band:
        if off_target <= tolerance:
            msg = (
                f"{unmeasured:.3e} of the record lies outside the plane's own active "
                "band, where its medium or guide is not evaluated: "
                "build the plane on a grid whose band holds that light, or remove it "
                "with crop_band=True"
            )
            raise CouplingError(msg)
        msg = (
            f"{off_target:.3e} of the record lies outside the target's active band "
            f"[{np.min(grid.omega[grid.active_mask]):.6e}, "
            f"{np.max(grid.omega[grid.active_mask]):.6e}] rad/s, which cannot "
            "represent it; widen the target or allow the loss with crop_band=True"
        )
        raise CouplingError(msg)

    if unmeasured > 0.0:
        columns = np.where(measured, columns, 0.0)
    nodal = None
    if method == "auto" and same and shift == 0.0 and phase_shift == 0.0:
        # The identity is exact inside the target's band. The bins outside it are
        # zeroed, as the direct sum leaves them, so that the samples agree with
        # band_loss and energy_out: the band is not part of the lattice, so an
        # identical lattice may still have a narrower band.
        in_band = _within_band(grid, grid.omega)
        result = np.where(in_band, columns, 0.0)
        nodal = _band_limited(plane.nodal, in_band & measured)
        report_method: Literal["copy", "direct"] = "copy"
        window_loss = edge_share = 0.0
    else:
        report_method = "direct"
        analytic = _analytic(columns, source_grid)
        inside, window_loss, edge_share = _record_window(
            plane,
            analytic,
            weights,
            grid,
            shift,
            truncate=truncate,
            tolerance=tolerance,
        )
        # Shares of the whole record, of which the light just removed is a part.
        window_loss *= 1.0 - unmeasured
        edge_share *= 1.0 - unmeasured
        times = source_grid.t + shift
        result = _direct_sum(
            analytic[:, inside], times[inside], grid, source_grid, phase_shift
        )
        lost = 1.0 - window_loss - _record_share(result, weights, grid, record_norm)
        band_loss = _whole_band_loss(
            band_loss, lost, source_grid, tolerance, allowed=crop_band or truncate
        )

    samples = result.reshape(n_modes, n_pol, grid.n_omega)
    history = (
        f"regrid({report_method}; n_t {source_grid.n_t}->{grid.n_t}, "
        f"{source_grid.kind}->{grid.kind}, shift {shift:.6e} s, "
        f"phase {phase_shift:.6e} rad)"
    )
    moved = FieldPlane(
        plane.kind,
        samples,
        grid,
        plane.units,
        plane.basis,
        new,
        plane.geometry,
        _target_metric(plane, grid, same),
        plane.exterior,
        plane.medium,
        plane.certificate,
        nodal,
        plane.provenance.then(history),
        plane.profiles if same else None,
        _checked(plane, band_loss + window_loss),
    )
    # A copy adds no light, so a table that covered the source's covers it still.
    moved = moved if report_method == "copy" else _within_tables(moved)
    # The metric's own sum: the plane refuses one that leaves out light off its band,
    # which is counted here as removed.
    energy_in = (
        None
        if plane.metric.kind == "unknown"
        else float(np.sum(plane.metric.spectral_energy(plane.samples, source_grid)))
    )
    energy_out = None if moved.metric.kind == "unknown" else moved.energy()
    report = RegridReport(
        report_method,
        lattice_identity(source_grid),
        lattice_identity(grid),
        shift,
        phase_shift,
        record_norm,
        window_loss,
        band_loss,
        edge_share,
        truncate,
        energy_in,
        energy_out,
        "J/m" if isinstance(plane.basis.space, LineGrid) else "J",
    )
    return moved, report


def _record_window(
    plane: FieldPlane,
    analytic: Complex[np.ndarray, "n_columns n_t"],
    weights: Float[np.ndarray, " n_columns"],
    grid: TimeGrid,
    shift: float,
    *,
    truncate: bool,
    tolerance: float,
) -> tuple[np.ndarray, float, float]:
    """Return which source samples the target window keeps, and check the record.

    - ``shift``: Record-time shift, s.
    - ``truncate``: whether the record may be cut and declared zero outside the window.
    - Returns: the kept-sample mask, the share outside the target window and the share
      in the source's temporal collar.
    """
    source = plane.grid
    power = np.sum(weights[:, None] * np.abs(analytic) ** 2, axis=0)
    total = float(np.sum(power))
    collar = source.t_collar
    edge = (source.t < collar.one_low) | (source.t > collar.one_high)
    edge_share = 0.0 if total == 0.0 else float(np.sum(power[edge]) / total)
    times = source.t + shift
    half = 0.5 * grid.dt
    inside = (times >= grid.t[0] - half) & (times <= grid.t[-1] + half)
    window_loss = 0.0 if total == 0.0 else float(np.sum(power[~inside]) / total)
    if window_loss > tolerance and not truncate:
        msg = (
            f"{window_loss:.3e} of the record falls outside the target window after "
            f"a shift of {shift:.6e} s; widen the target, change the delay, or cut "
            "it with truncate=True"
        )
        raise CouplingError(msg)
    source_half = 0.5 * source.dt
    extends = (grid.t[0] - half < times[0] - source_half) or (
        grid.t[-1] + half > times[-1] + source_half
    )
    if (
        extends
        and not truncate
        and (edge_share > tolerance or plane.exterior == "unknown")
    ):
        reason = (
            "its exterior is unknown"
            if plane.exterior == "unknown"
            else f"{edge_share:.3e} of it lies in the temporal collar"
        )
        msg = (
            f"the target window extends this record beyond its own, and {reason}: "
            "declare it zero outside with truncate=True"
        )
        raise CouplingError(msg)
    return inside, window_loss, edge_share


def _record_share(
    columns: Complex[np.ndarray, "n_columns n_omega"],
    weights: Float[np.ndarray, " n_columns"],
    grid: TimeGrid,
    record_norm: float,
) -> float:
    """Return stored columns' record norm as a share of `record_norm`; 1 if it is 0."""
    if record_norm == 0.0:
        return 1.0
    square = np.sum(np.abs(columns * _q(grid)) ** 2, axis=1)
    return float(np.sum(weights * square)) * grid.dt / grid.n_t / record_norm


def _whole_band_loss(
    band_loss: float, lost: float, source: TimeGrid, tolerance: float, *, allowed: bool
) -> float:
    """Return the share outside the target's band, a cut record's spread included.

    A record that ends abruptly at its window's edge has a spectrum of its own bins
    only on its own lattice. Between them, where a target of another carrier or window
    may read it, the step spreads it over all frequencies, and what falls outside the
    band is lost.

    - ``band_loss``: the share in the source's own bins outside the band.
    - ``lost``: the share missing from the result, the window's apart.
    - ``allowed``: whether the caller has allowed a band or a record to be cut.
    """
    if lost - band_loss <= source.n_t * float(np.finfo(float).eps):
        return band_loss
    if lost > tolerance and not allowed:
        msg = (
            f"{lost:.3e} of the record would fall outside the target's active band: "
            "it is cut at the edge of its time window, and between the bins of its "
            "own grid the step spreads over all frequencies. Move the pulse away from "
            "the window's edge, or accept the loss with crop_band=True or truncate=True"
        )
        raise CouplingError(msg)
    return lost


def _direct_sum(
    analytic: Complex[np.ndarray, "n_columns n_inside"],
    times: Float[np.ndarray, " n_inside"],
    grid: TimeGrid,
    source: TimeGrid,
    phase_shift: float,
) -> Complex[np.ndarray, "n_columns n_omega"]:
    """Evaluate the finite-time Fourier sum at the target's in-band bins.

    The sum of samples spaced ``dt`` is periodic in frequency with period
    ``2 pi / dt``; outside the source lattice's own span it returns aliases of the
    record, not light, so a target bin outside that span is zero: the source
    represents nothing there.

    - ``times``: their shifted times, s.
    - ``phase_shift``: phase applied, rad.
    """
    result = np.zeros((analytic.shape[0], grid.n_omega), dtype=np.complex128)
    half = 0.5 * source.d_omega
    represented = (grid.omega >= float(np.min(source.omega)) - half) & (
        grid.omega <= float(np.max(source.omega)) + half
    )
    bins = np.flatnonzero(_within_band(grid, grid.omega) & represented)
    scale = source.dt * np.exp(1j * phase_shift) / (grid.dt * _q(grid))
    size = max(1, _CHUNK_ELEMENTS // max(1, times.size))
    for start in range(0, bins.size, size):
        chosen = bins[start : start + size]
        kernel = np.exp(1j * np.outer(times, grid.omega[chosen]))
        result[:, chosen] = (analytic @ kernel) * scale[chosen][None, :]
    return result
