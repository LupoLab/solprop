# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Propagation of a plane through a homogeneous gap (SEP 31 §4.6).

:class:`FreeSpace` is an element of :mod:`solprop.coupling.elements`, which states the
conventions: exact in angle on the plane's own grid, or evaluated on another output grid
by angular or Fresnel summation.
"""

import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from jaxtyping import Bool, Complex, Float
from scipy.special import j0, j1

from solprop import fourier
from solprop._display import engineering
from solprop._validation import PACKAGE_FILES
from solprop.constants import C
from solprop.coupling._measure import (
    OCCUPIED,
    Measured,
    ReportExtras,
    band_index,
    band_mask,
    close_report,
    edge_share,
    less_rounding,
    measure_energy,
    node_content,
    node_positions,
    node_spacings,
    occupied_nodes,
    plane_flux,
    reference_content,
    same_medium,
    to_field,
    to_spectrum,
)
from solprop.coupling.flux import (
    CUTOFF_COSINE,
    column_flux,
    flux_amplitudes,
    transverse_squares,
)
from solprop.coupling.moves import share_outside_window
from solprop.coupling.state import ElementReport, ElementResult, SpatialState
from solprop.exceptions import (
    CouplingError,
    OutputSpacingWarning,
    OutputWindowWarning,
    WindowDelayWarning,
)
from solprop.grid import FreeGrid, LineGrid, RadialGrid
from solprop.spatial import SpatialFlux, SpatialMedium

__all__ = ["FreeSpace"]

_EPS = float(np.finfo(float).eps)
_CHUNK = 2**20
"""Complex elements of a direct-summation kernel block (16 MiB)."""
_DELAY_WRAP = 1e-6
"""Energy share moved out of the time window above which a gap warns."""
_OUTPUT_FOLDED = 1e-4
"""Energy share too steep for an angular output's spacing above which a gap warns."""
_OUTPUT_MISSED = 0.01
"""Energy share that falls outside a Fresnel output above which a gap warns."""


@dataclass(frozen=True, eq=False)
class FreeSpace:
    r"""Homogeneous propagation over a distance, :math:`e^{+ik_zL}` per frequency.

    :math:`k_z=\sqrt{(\omega n/c)^2-\kappa^2}` at each absolute frequency and
    transverse wave number, on the order-zero Hankel columns of a radial grid or the
    DFT columns of a Cartesian grid or a line. An affine frame term is removed from the
    whole field, :math:`e^{-i(\phi_f+\omega\tau_f)}`, so that the pulse stays in its
    window; the report records ``delay_removed`` and ``phase_removed`` and
    :func:`solprop.coupling.transport` adds them to the plane's reference.

    Without `output` the field stays on its grid, propagated exactly in its
    periodic (Cartesian) or Dirichlet (radial) representation. A column at angle
    :math:`\theta` moves its rays by :math:`L\tan\theta`; content whose rays leave
    the window would wrap (or reflect), which is the same condition as sampling the
    propagator's phase :math:`k_zL` below its Nyquist rate in :math:`\kappa`. Content
    beyond ``sampling_tolerance`` is refused, unless ``beyond_window='remove'``
    declares its removal, which is then reported as removed energy. A propagated
    field whose share in the window's outer band (the declared collar, or the outer
    tenth of each half-width) exceeds ``edge_tolerance`` is refused too: it is
    already meeting the periodic or reflecting edge, which the ray test does not
    see. With `output`,
    a plane of another radius or sampling is evaluated by chunked direct summation;
    the method is always the caller's explicit choice:

    - ``output_method='angular'`` sums the propagated source spectrum at the output
      nodes (:math:`\sum_j v_jH_jJ_0(k_j\rho)/2\pi` or the trigonometric
      interpolant), exact and nonparaxial, inside the source window only; the field
      must stay away from the source window's edge.
    - ``output_method='fresnel'`` evaluates the Fresnel integral of the source
      samples (zero outside the source window) at the output nodes with the
      paraxial kernel, radial
      :math:`\frac{k}{iL}e^{ikL}e^{ik\rho^2/2L}\int E\,e^{ikr^2/2L}J_0(k\rho r/L)r\,dr`,
      Cartesian separably, and on a line the one-dimensional
      :math:`\sqrt{\frac{k}{2\pi iL}}e^{ikL}\int E\,e^{ik(x-x')^2/2L}dx'`.
      It reaches any observation window; its paraxial phase
      bound :math:`k(\rho_{\max}+r_{\rm occ})^4/(8L^3)` is reported, and an
      undersampled kernel is refused.

    Significant evanescent content is refused rather than capped, unless an explicit
    `band_limit` removes it, with the removed energy reported.

    **Spacing of the output.** A grid of spacing :math:`\Delta x` holds transverse wave
    numbers up to :math:`\pi/\Delta x`. Steeper light has the right field at the nodes
    but is read there at another angle, and by every later element. Free space keeps
    each wave's transverse wave number, so the report's ``output_folded_share``, the
    share of the energy in waves beyond the output's limit in x or in y (on a radial
    grid, beyond its largest ``k_r``), is known from the input. An angular output warns
    above 1e-4 with an :class:`~solprop.exceptions.OutputSpacingWarning`, which names
    the spacing that holds the light, :math:`\lambda/(2\sin\theta)` for its steepest
    wave. A Fresnel output only reports the share: a coarse, distant screen, read for
    its profile alone, is ordinary use.

    **Light beside a Fresnel output.** A Fresnel output reaches any window and so can
    miss the beam. The light that falls outside its edges, half a spacing beyond its
    outermost nodes, is reported as removed, and its share of the energy that arrives
    as ``output_missed_share``. It is found from the source samples and the kernel,
    integrated in closed form over the output's window, so that the output's own
    sampling error does not enter: that stays in the approximation error. Above 1 % an
    :class:`~solprop.exceptions.OutputWindowWarning` says where the light is.

    **Delay.** Light at an angle arrives later than the one delay removed from the
    field, and its arrival is read modulo the time window. The report's
    ``delay_wrap_share`` is the share of the energy this gap moves out of the window:
    each column's own temporal profile, as it lies in the window at the input, is moved
    and dispersed by its delay :math:`L\,dk_z/d\omega-\tau_f`, the derivative taken at
    fixed transverse wave number, and what falls outside is counted. The Fresnel output
    uses its own kernel's :math:`k-\kappa^2/2k`. Above 1e-6 a
    :class:`~solprop.exceptions.WindowDelayWarning` is issued: the remedy is a longer
    time window or, if all the light is late together, a `frame_delay` at its arrival,
    about :math:`\beta_1L(1+\theta^2/2)`. The count covers the pulse's duration, chirp
    and place in the window, and so every gap of a chain; light that wrapped in an
    earlier gap is taken where the window shows it, the ringing in time of an angular
    band that `band_limit` or `beyond_window` cuts is not counted on its own, and other
    elements, :class:`~solprop.coupling.elements.SpectralTransfer` too, are not checked.

    Attributes
    ----------
    distance : float
        Propagation distance in m, finite; negative back-propagates and is flagged
        as a reconstruction.
    medium : solprop.spatial.SpatialMedium
        The homogeneous medium of the gap; must be the plane's medium (a change of
        medium is a :class:`~solprop.coupling.elements.PlanarInterface`).
    output : RadialGrid, FreeGrid, LineGrid or None
        Output plane of the same kind as the source, a line for a line
        (:mod:`solprop.grid`); None keeps the source grid.
    output_method : {'angular', 'fresnel'}
        How an `output` plane is evaluated. Default ``'angular'``.
    band_limit : float or None
        Largest retained propagation angle in rad, in (0, pi/2]; columns beyond it,
        and every nonpropagating column, are removed and reported. A column within
        1e-6 of grazing in the cosine lies at pi/2, so any limit smaller than pi/2 by
        more than about 1e-6 rad removes it; it carries no energy to report. None
        removes nothing.
    frame_delay : float or None
        Delay :math:`\tau_f` in s removed from the whole field; None removes the
        group delay of the medium at the grid's reference frequency,
        ``beta1(omega0) L``. :func:`solprop.coupling.transport` fills it from the
        plane's frame when it is given one.
    frame_phase : float
        Constant phase :math:`\phi_f` in rad removed with the delay. Default 0.
    evanescent_tolerance : float or None
        Largest admitted reference-measure share of nonpropagating content; None is
        the rounding budget of the transforms that formed the field. Backwards none is
        admitted. A column within 1e-6 of grazing in the cosine neither grows nor
        decays and is not counted.
    sampling_tolerance : float
        Largest admitted share of the energy whose rays leave the window (same-grid
        and angular routes), and reference-measure share of field at the source edge
        (angular output) and of aliased content (Fresnel output). A column within 1e-6
        of grazing in the cosine carries no energy, and its rays leave any window: it
        is counted by its reference measure. Default 1e-6.
    edge_tolerance : float
        Largest admitted reference-measure share of the propagated field in the
        window's outer band on the same-grid route. Default 1e-4: on a radial
        window without a collar a Gaussian beam meets it when the window's radius
        is about 2.4 times its 1/e^2 radius, and the well-resolved transports of
        the coupling chapter stay at or below a few 1e-6.
    beyond_window : {'refuse', 'remove'}
        What to do with content whose rays leave the window over the distance:
        refuse it (the default), or remove it explicitly as an angular band,
        reported as ``removed`` with ``window_removed`` in the diagnostics.

    Examples
    --------
    >>> from solprop.coupling import FreeSpace
    >>> from solprop.spatial import SpatialMedium
    >>> FreeSpace(0.5, SpatialMedium(), beyond_window="remove").beyond_window
    'remove'
    """

    distance: float
    medium: SpatialMedium
    output: RadialGrid | FreeGrid | None = None
    output_method: Literal["angular", "fresnel"] = "angular"
    band_limit: float | None = None
    frame_delay: float | None = None
    frame_phase: float = 0.0
    evanescent_tolerance: float | None = None
    sampling_tolerance: float = 1e-6
    edge_tolerance: float = 1e-4
    beyond_window: Literal["refuse", "remove"] = "refuse"

    def _validate(self, state: SpatialState) -> None:
        """Check the element against the plane."""
        if not (math.isfinite(self.distance) and math.isfinite(self.frame_phase)):
            msg = (
                f"distance and frame_phase must be finite, got {self.distance!r} and "
                f"{self.frame_phase!r}"
            )
            raise CouplingError(msg)
        for name in ("evanescent", "sampling", "edge"):
            tolerance = getattr(self, f"{name}_tolerance")
            if tolerance is not None and not tolerance >= 0:  # refuses NaN too
                msg = f"{name}_tolerance must be a share of at least 0, got {tolerance}"
                raise CouplingError(msg)
        if self.frame_delay is not None and not math.isfinite(self.frame_delay):
            msg = f"frame_delay must be finite, got {self.frame_delay!r}"
            raise CouplingError(msg)
        if self.beyond_window not in ("refuse", "remove"):
            msg = f"beyond_window is 'refuse' or 'remove', got {self.beyond_window!r}"
            raise CouplingError(msg)
        if self.output_method not in ("angular", "fresnel"):
            msg = f"output_method is 'angular' or 'fresnel', got {self.output_method!r}"
            raise CouplingError(msg)
        if self.band_limit is not None and not 0 < self.band_limit <= math.pi / 2:
            msg = f"band_limit is an angle in (0, pi/2], got {self.band_limit!r}"
            raise CouplingError(msg)
        if not same_medium(state.medium, self.medium, state.grid):
            msg = (
                "the gap's medium is not the plane's: a change of medium is a "
                "PlanarInterface, applied once"
            )
            raise CouplingError(msg)
        if self.output is not None and any(
            isinstance(self.output, kind) != isinstance(state.space, kind)
            for kind in (RadialGrid, LineGrid)
        ):
            msg = (
                "the output plane must be the same kind of grid as the source: give a "
                f"{type(state.space).__name__}, not a {type(self.output).__name__}"
            )
            raise CouplingError(msg)

    def _delay(self, state: SpatialState) -> float:
        """Return the delay removed from the whole field.

        - Returns: ``frame_delay``, or ``beta1(omega0) L`` in s.
        """
        return self._own_delay(state) if self.frame_delay is None else self.frame_delay

    def _own_delay(self, state: SpatialState) -> float:
        """Return the medium's group delay over the gap, ``beta1(omega0) L``, s."""
        reference = np.array([state.grid.omega0])
        index = float(np.real(self.medium.index(reference))[0])
        slope = float(np.real(self.medium.dindex_domega(reference))[0])
        return (index + reference[0] * slope) / C * self.distance

    def apply(self, state: SpatialState) -> ElementResult:
        """Propagate the plane.

        Parameters
        ----------
        state : SpatialState
            The input plane.

        Returns
        -------
        ElementResult
            The output plane and the report, whose diagnostics include
            ``delay_removed`` in s and ``phase_removed`` in rad.

        Raises
        ------
        CouplingError
            If the element is invalid, the medium is not the plane's, the field
            holds significant evanescent content, its rays wrap beyond the window,
            the propagated field fills the window's outer band on the same grid,
            the angular output leaves the source window, or the Fresnel kernel is
            undersampled.

        Warns
        -----
        WindowDelayWarning
            If the gap moves more than 1e-6 of the energy out of the time window.
        OutputSpacingWarning
            If more than 1e-4 of the energy is too steep for the spacing of an angular
            output.
        OutputWindowWarning
            If more than 1 % of the energy that arrives falls outside a Fresnel output.
        """
        self._validate(state)
        delay = self._delay(state)
        flux = plane_flux(state)
        measured_in = measure_energy(state, flux)
        kept, removed = self._limited(state, flux, measured_in)
        if self.output is not None and self.output_method == "fresnel":
            result = self._fresnel(state, kept, measured_in, removed, delay)
            self._check_arrival(result.report, self._own_delay(state))
            return result
        propagated, absorbed, window_removed, wrapped, diagnostics = self._propagate(
            kept, flux, delay
        )
        removed += window_removed
        notes: tuple[str, ...] = ()
        result = propagated
        if self.output is None:
            self._check_edge(diagnostics["edge_share"])
        else:
            edge = edge_share(propagated)
            if edge > self.sampling_tolerance:
                msg = (
                    f"the propagated field puts {edge:.3e} of itself at the source "
                    "window's edge, and the angular output treats the source as zero "
                    "beyond it: enlarge the source window, or evaluate this plane "
                    'with output_method="fresnel", which reaches any window'
                )
                raise CouplingError(msg)
            result = propagated.with_spectrum(
                _angular_output(propagated, self.output), space=self.output
            )
            diagnostics["output_edge_share"] = edge_share(result)
            folded, finest = _folded(propagated, self.output)
            diagnostics["output_folded_share"] = folded
            if folded > _OUTPUT_FOLDED:
                self._warn_folded(folded, finest)
            notes = ("output plane by direct angular-spectrum summation",)
        diagnostics["delay_removed"] = delay
        diagnostics["phase_removed"] = self.frame_phase
        element = f"FreeSpace(L={self.distance:g} m)"
        measured_out = measure_energy(result, plane_flux(result))
        report = close_report(
            element,
            measured_in,
            measured_out,
            specified_loss=absorbed,
            removed=removed,
            numerical_error=wrapped,
            extras=ReportExtras(
                reconstruction=self.distance < 0, diagnostics=diagnostics, notes=notes
            ),
        )
        self._check_arrival(report, self._own_delay(state))
        return ElementResult(result, report)

    def _outside(
        self, state: SpatialState, flux: SpatialFlux, delay: float, *, paraxial: bool
    ) -> float:
        r"""Return the share of the energy the gap moves out of the time window.

        At fixed :math:`\kappa` the delay is :math:`L\,dk_z/d\omega=Lk'k/k_z` for the
        exact propagator and :math:`Lk'(1+\kappa^2/2k^2)` for the Fresnel kernel's
        :math:`k-\kappa^2/2k`, with :math:`k'=dk/d\omega`. A nonpropagating column
        carries no energy, and is given its bin's delay on the axis.

        - ``state``: the input plane, with the gap's absorption already applied.
        - ``flux``: the plane's measure, which weighs the amplitudes.
        - ``delay``: delay removed from the whole field, s.
        """
        grid, space = state.grid, state.space
        band = np.flatnonzero(band_mask(grid))
        # An envelope grid may store its one run of band bins in another order.
        band = band[np.argsort(grid.omega[band])]
        omega = grid.omega[band]
        index = np.real(band_index(state.medium, grid)[band])
        slope = np.real(state.medium.dindex_domega(omega))
        axial = self.distance * (index + omega * slope) / C
        square = (index * omega / C) ** 2
        transverse = transverse_squares(space)
        weights = fourier.energy_weights(grid.n_omega, grid.dt, kind=grid.kind)[band]

        def parts(columns: slice) -> tuple[np.ndarray, np.ndarray]:
            measure = space.spectral_weights[columns, None] * weights
            # The stored spectrum is the conjugate of the optics-convention one.
            amplitudes = flux_amplitudes(
                np.conj(state.spectrum[columns][:, :, band]),
                flux.admittance(columns)[:, band],
                omega,
                space,
                columns=columns,
            )
            amplitudes = amplitudes * np.sqrt(measure)[:, None, :]
            # A glass can have no real index, square = 0, at a dark end of the band.
            ratio = np.zeros((amplitudes.shape[0], square.size))
            across = np.broadcast_to(transverse[columns, None], ratio.shape)
            np.divide(across, square, out=ratio, where=across < square)
            obliquity = 1 + ratio / 2 if paraxial else 1 / np.sqrt(1 - ratio)
            delays = (axial * obliquity)[:, None, :]
            return amplitudes, np.broadcast_to(delays, amplitudes.shape)

        return share_outside_window(parts, flux.chunks(), delay, grid.n_t * grid.dt)

    def _check_arrival(self, report: ElementReport, own: float) -> None:
        """Warn where the gap moves light out of the time window.

        - ``own``: the medium's group delay over the gap, s. Where another was removed,
          the caller chose it, perhaps to keep the phase ``k L``, and the message says
          how to read that phase.
        """
        share = report.diagnostics["delay_wrap_share"]
        if share <= _DELAY_WRAP:
            return
        msg = (
            f"{report.element}: {share:.3e} of the energy leaves the time window over "
            f"the gap, relative to the {report.diagnostics['delay_removed']:.4g} s it "
            "removes, so it wraps round the window and is read at a wrong time. Use a "
            "longer time window, or, if all the light is late together, a frame_delay "
            "at its arrival, about beta1 L (1 + theta^2 / 2) for light at an angle "
            "theta"
        )
        if not math.isclose(report.diagnostics["delay_removed"], own, rel_tol=1e-9):
            msg += (
                ". The spectrum stays exact. If only the phase k L is wanted, remove "
                "the arrival delay and read plane.absolute(), which restores the phase"
            )
        warnings.warn(WindowDelayWarning(msg), skip_file_prefixes=PACKAGE_FILES)

    def _warn_folded(self, share: float, finest: Sequence[float]) -> None:
        """Warn that the angular output's spacing folds the light to another angle.

        - ``share``: energy share in waves the output cannot hold.
        - ``finest``: the spacing that holds the light along each axis, m.
        """
        axes = ("the radius",) if isinstance(self.output, RadialGrid) else ("x", "y")
        needed = " and ".join(
            f"{spacing * 1e6:.3g} um in {axis}"
            for axis, spacing in zip(axes, finest, strict=False)  # a line has no y
            if math.isfinite(spacing)
        )
        msg = (
            f"FreeSpace(L={self.distance:g} m): {share:.3e} of the energy is too steep "
            "for the spacing of the output grid. The field at its nodes is right, but "
            "that light is read at another angle there and by every later element. "
            "Space the output's nodes below lambda / (2 sin(theta)) of the steepest "
            f"light, here {needed}"
        )
        warnings.warn(OutputSpacingWarning(msg), skip_file_prefixes=PACKAGE_FILES)

    def _warn_missed(
        self,
        element: str,
        share: float,
        state: SpatialState,
        samples: Complex[np.ndarray, "n_modes n_pol n_omega"],
    ) -> None:
        """Warn that light falls outside the Fresnel output, and say where it is.

        - ``share``: the share of the energy that arrives.
        - ``state``, ``samples``: the source plane, and its field at the nodes.
        """
        space, output = state.space, self.output
        assert output is not None
        place, radius = _landing(state, samples, self.distance)
        at = "on the axis"
        remedy = "Widen the output grid until it holds the light"
        if isinstance(output, RadialGrid):
            reach = engineering(output.outer_radius, "m", 3)
        else:
            # To the window's edge, half a cell beyond the last node, as the share is.
            sides = (output.x, output.y)[: 1 if isinstance(output, LineGrid) else 2]
            reach = " in x and ".join(
                engineering(side.size * float(side[1] - side[0]) / 2, "m", 3)
                for side in sides
            )
            if len(sides) == 2:
                reach += " in y"
        if not isinstance(space, RadialGrid):
            axes = ("x",) if isinstance(space, LineGrid) else ("x", "y")
            at = "at " + " and ".join(
                f"{axis} = {engineering(round(value / radius, 3) * radius, 'm')}"
                for axis, value in zip(axes, place, strict=False)
            )
            remedy += ", or turn the beam onto it with the tilt of an Alignment"
        msg = (
            f"{element}: {share:.3g} of the energy that arrives falls outside the "
            f"output plane and is counted as removed. The light is centred {at} with "
            f"an rms radius of {engineering(radius, 'm')}, and the plane reaches "
            f"{reach} from its centre. {remedy}"
        )
        warnings.warn(OutputWindowWarning(msg), skip_file_prefixes=PACKAGE_FILES)

    def _check_edge(self, edge: float) -> None:
        """Refuse a same-grid result that fills the window's outer band."""
        if edge <= self.edge_tolerance:
            return
        # The wrap test follows rays per column; a field that has spread into the
        # outer band is already meeting the periodic (Cartesian) or reflecting
        # (radial) edge whatever its rays do next, so it is refused on its own.
        msg = (
            f"the propagated field puts {edge:.3e} of itself in the window's outer "
            f"band (edge_tolerance {self.edge_tolerance:.1e}), where the "
            "representation wraps or reflects it: enlarge the window"
            + (
                ", or declare the removal of content leaving it with "
                "beyond_window='remove'"
                if self.beyond_window == "refuse"
                else ""
            )
            + ', or evaluate a larger output plane with output_method="fresnel"'
        )
        raise CouplingError(msg)

    def _limited(
        self, state: SpatialState, flux: SpatialFlux, measured: Measured
    ) -> tuple[SpatialState, float]:
        """Refuse evanescent content, or remove the declared angular band.

        A column at cutoff neither grows nor decays over a gap, so it is not refused,
        and it lies at 90 degrees for `band_limit`.

        - Returns: the retained plane and the physical energy removed, J.
        """
        content = reference_content(state, flux)
        if self.band_limit is None:
            tolerance = self.evanescent_tolerance
            if tolerance is None:
                tolerance = 8 * state.space.n_columns * state.grid.n_omega * _EPS
            share = 0.0 if content.total == 0 else content.beyond_cutoff / content.total
            if share > tolerance or (self.distance < 0 and content.beyond_cutoff > 0):
                msg = (
                    f"the field puts {share:.3e} of its reference measure into "
                    "nonpropagating columns, which no forward plane carries; remove "
                    "them explicitly with band_limit= or widen the beam"
                )
                raise CouplingError(msg)
            return state, 0.0
        index = np.real(band_index(state.medium, state.grid))
        reach = (index * state.grid.omega / C * math.sin(self.band_limit)) ** 2
        squares = less_rounding(transverse_squares(state.space))
        keep = (squares[:, None] <= reach[None, :]) & band_mask(state.grid)[None, :]
        # A column beyond cutoff is never kept, whatever the angle: sin <= 1.
        kept = state.with_spectrum(keep[:, None, :] * state.spectrum)
        return kept, measured.energy - measure_energy(kept, flux).energy

    def _wavenumber(
        self, state: SpatialState, columns: slice
    ) -> Complex[np.ndarray, "n_chunk n_omega"]:
        """Return the longitudinal wave number of a chunk of columns.

        - Returns: :math:`k_z` in m^-1 with nonnegative imaginary part for a lossless
          medium (decay of a nonpropagating column), shape ``(n_chunk, n_omega)``; zero
          off band. At cutoff the root is a rounding error of either sign; its size is
          returned, real and above zero, so the wave keeps its magnitude and the ray
          test sees it at grazing.
        """
        grid = state.grid
        band = band_mask(grid)
        square = np.zeros(grid.n_omega, dtype=np.complex128)
        square[band] = (
            grid.omega[band] * band_index(state.medium, grid)[band] / C
        ) ** 2
        squares = transverse_squares(state.space)[columns, None]
        longitudinal = square[None, :] - squares
        # +0j keeps the principal root's branch at +i|k_z| on the cutoff side.
        root = np.sqrt(longitudinal + 0j)
        size, across = np.abs(root), np.sqrt(squares)
        at_cutoff = size <= CUTOFF_COSINE * across
        root = np.where(at_cutoff, np.maximum(size, _EPS * across), root)
        return np.where(band[None, :], root, 0.0)

    def _propagate(
        self, state: SpatialState, flux: SpatialFlux, delay: float
    ) -> tuple[SpatialState, float, float, float, dict[str, float]]:
        """Propagate the stored spectrum exactly on its own grid.

        - ``delay``: delay removed from the whole field, s.
        - Returns: the propagated plane, the energy absorbed by the medium in J, the
          energy removed beyond the window in J, the energy that wraps in J, and the
          wrap diagnostics.
        """
        grid = state.grid
        band = band_mask(grid)
        wrap = _WrapCount()
        beyond = np.zeros((state.space.n_columns, grid.n_omega), dtype=bool)
        for columns in flux.chunks():
            k_z = self._wavenumber(state, columns)
            beyond[columns] = wrap.add(state, flux, columns, k_z, self.distance)
        share = wrap.share()
        window_removed, wrapped = 0.0, wrap.energy
        source = state
        if self.beyond_window == "remove":
            wrapped = 0.0
            source = state.with_spectrum(~beyond[:, None, :] * state.spectrum)
            window_removed = (
                measure_energy(state, flux).energy - measure_energy(source, flux).energy
            )
        elif share > self.sampling_tolerance:
            msg = (
                f"{share:.3e} of the field travels beyond the window over "
                f"{self.distance:g} m (largest ray shift {wrap.max_ratio:.3g} "
                "half-widths) and would wrap: the propagator's phase is "
                "undersampled there. Enlarge the window"
                + (
                    ', evaluate this output plane with output_method="fresnel", '
                    "which reaches any window,"
                    if self.output is not None
                    else ", evaluate a larger output plane with output_method="
                    '"fresnel",'
                )
                + " or declare the angular band removal with beyond_window='remove'"
            )
            raise CouplingError(msg)
        spectrum = np.array(source.spectrum)
        attenuated = np.array(source.spectrum)
        for columns in flux.chunks():
            k_z = self._wavenumber(state, columns)
            # Optics exp(+i(k_z L - phi - omega tau)) crosses as its conjugate.
            exponent = -1j * np.conj(k_z) * self.distance + 1j * (
                grid.omega * delay + self.frame_phase
            )
            factor = np.where(band[None, :], np.exp(exponent), 1.0)
            spectrum[columns] *= factor[:, None, :]
            attenuated[columns] *= np.abs(factor)[:, None, :]
        absorbed = (
            measure_energy(source, flux).energy
            - measure_energy(source, flux, attenuated).energy
        )
        if np.all(np.imag(band_index(state.medium, grid))[band] == 0):
            absorbed = 0.0
        propagated = state.with_spectrum(spectrum)
        diagnostics = {
            "wrap_share": share,
            "max_ray_shift_ratio": wrap.max_ratio,
            "edge_share": edge_share(propagated),
            "window_removed": window_removed,
            "delay_wrap_share": self._outside(
                state.with_spectrum(attenuated), flux, delay, paraxial=False
            ),
        }
        return propagated, absorbed, window_removed, wrapped, diagnostics

    def _fresnel(
        self,
        state: SpatialState,
        kept: SpatialState,
        measured_in: Measured,
        removed: float,
        delay: float,
    ) -> ElementResult:
        """Evaluate the Fresnel integral of the source samples at the output nodes.

        - ``removed``: energy removed by the band limit, J.
        - ``delay``: delay removed from the whole field, s.
        """
        output = self.output
        assert output is not None
        if self.distance <= 0:
            msg = "the Fresnel output needs a positive distance"
            raise CouplingError(msg)
        grid = state.grid
        band = band_mask(grid)
        index = band_index(state.medium, grid)
        flux = plane_flux(state)
        samples = to_field(kept.space, kept.spectrum)
        real_index = np.real(index)
        occupied = occupied_nodes(node_content(kept.space, grid, real_index, samples))
        source_x, source_y = node_positions(kept.space)
        source_radius = np.hypot(source_x, source_y)
        reach = float(np.max(source_radius[occupied], initial=0.0))
        out_x, out_y = node_positions(output)
        out_reach = float(np.max(np.hypot(out_x, out_y)))
        wavenumber = real_index * grid.omega / C
        k_max = float(np.max(wavenumber[band], initial=0.0))
        spacing = max(node_spacings(kept.space).values())
        # The integrand's local spatial frequency is the source's own transverse
        # wave number plus the kernel's chirp; content whose sum passes the nodes'
        # Nyquist rate aliases in the node rule.
        chirp = k_max * (reach + out_reach) / self.distance
        step = chirp * spacing
        aliased = _share_beyond(kept, real_index, math.pi / spacing - chirp)
        if aliased > self.sampling_tolerance:
            msg = (
                f"the Fresnel kernel's phase changes by {step:.3g} rad between source "
                f"nodes, and {aliased:.3e} of the field would alias with it; refine "
                "the source grid or move the plane further"
            )
            raise CouplingError(msg)
        bound = k_max * (reach + out_reach) ** 4 / (8 * self.distance**3)
        field_out = np.zeros(
            (output.n_columns, kept.n_pol, grid.n_omega), dtype=np.complex128
        )
        missed = np.zeros(grid.n_omega)
        for bin_index in np.flatnonzero(band):
            k = complex(index[bin_index]) * grid.omega[bin_index] / C
            missed[bin_index] = _missed_share(
                kept.space, output, samples[:, :, bin_index], k.real / self.distance
            )
            field_out[:, :, bin_index] = _fresnel_bin(
                kept.space, output, samples[:, :, bin_index], k, self.distance
            ) * np.exp(1j * (grid.omega[bin_index] * delay + self.frame_phase))
        result = kept.with_spectrum(to_spectrum(output, field_out), space=output)
        measured_out = measure_energy(result, plane_flux(result))
        element = f"FreeSpace(L={self.distance:g} m, Fresnel output)"
        loss = np.exp(-np.imag(index) * grid.omega / C * self.distance)
        # What the band limit has removed is neither absorbed nor arrives.
        given = (
            measured_in.spectrum
            if kept is state
            else measure_energy(kept, flux).spectrum
        )
        arriving = given * loss**2
        outside = float(np.sum(arriving * missed))
        share = outside / float(np.sum(arriving)) if outside > 0 else 0.0
        if share > _OUTPUT_MISSED:
            self._warn_missed(element, share, kept, samples)
        attenuated = kept.with_spectrum(kept.spectrum * loss)
        late = self._outside(attenuated, flux, delay, paraxial=True)
        report = close_report(
            element,
            measured_in,
            measured_out,
            specified_loss=float(np.sum(given * (1 - loss**2))),
            removed=removed + outside,
            extras=ReportExtras(
                diagnostics={
                    "fresnel_phase_bound": bound,
                    "kernel_phase_step": step,
                    "kernel_alias_share": aliased,
                    "output_edge_share": edge_share(result),
                    "output_folded_share": _folded(kept, output)[0],
                    "output_missed_share": share,
                    "delay_removed": delay,
                    "phase_removed": self.frame_phase,
                    "delay_wrap_share": late,
                },
                notes=("paraxial Fresnel kernel from the source samples",),
            ),
        )
        return ElementResult(result, report)


class _WrapCount:
    """Accumulate the share of the energy whose rays leave the window.

    A wave at grazing (`CUTOFF_COSINE`) travels but carries no axial flux: it leaves any
    window, and is counted by its reference measure.
    """

    def __init__(self) -> None:
        """Start an empty count."""
        self.total = 0.0
        self.wrapped = 0.0
        self.energy = 0.0  # of what wraps, J, or J/m on a line
        self.max_ratio = 0.0

    def add(
        self,
        state: SpatialState,
        flux: SpatialFlux,
        columns: slice,
        k_z: Complex[np.ndarray, "n_chunk n_omega"],
        distance: float,
    ) -> Bool[np.ndarray, "n_chunk n_omega"]:
        """Add a chunk of columns and return which of their bins leave the window.

        A column at angle theta moves its rays by ``L tan(theta) = L kappa / k_z``;
        beyond the window's half-width the periodic (Cartesian) or reflecting
        (radial) representation folds them back.

        - ``flux``: the plane's measure of energy.
        - ``distance``: propagation distance in m.
        - Returns: True where a propagating column's rays move beyond the window's
          half-width, shape ``(n_chunk, n_omega)``.
        """
        grid = state.grid
        space = state.space
        weights = fourier.energy_weights(grid.n_omega, grid.dt, kind=grid.kind)
        weights = flux.energy_scale * weights * space.spectral_weights[columns, None]
        samples = state.spectrum[columns]
        content = weights * column_flux(
            samples, flux.admittance(columns), grid.omega, space, columns=columns
        )
        real = np.real(k_z)
        if isinstance(space, RadialGrid):
            ratios = [space.k_r[columns][:, None] / space.outer_radius]
        else:
            k_x = np.tile(space.k_x, space.n_y)[columns]
            k_y = np.repeat(space.k_y, space.n_x)[columns]
            half_x = space.n_x * float(space.x[1] - space.x[0]) / 2
            ratios = [np.abs(k_x)[:, None] / half_x]
            if not isinstance(space, LineGrid):  # which has k_y = 0 and no y edge
                half_y = space.n_y * float(space.y[1] - space.y[0]) / 2
                ratios.append(np.abs(k_y)[:, None] / half_y)
        ratio = np.zeros(content.shape)
        positive = real > 0
        for part in ratios:
            shift = np.divide(
                abs(distance) * np.broadcast_to(part, real.shape),
                real,
                out=np.zeros(real.shape),
                where=positive,
            )
            ratio = np.maximum(ratio, shift)
        self.energy += float(np.sum(content[ratio > 1]))
        grazing = (content == 0) & (real > 0)
        if np.any(grazing):
            index = np.real(band_index(state.medium, grid))
            density = np.sum(np.abs(samples) ** 2, axis=1)
            content = np.where(grazing, weights * index * density, content)
        occupied = content > OCCUPIED * float(np.max(content, initial=0.0))
        self.total += float(np.sum(content))
        self.wrapped += float(np.sum(content[ratio > 1]))
        if np.any(occupied):
            self.max_ratio = max(self.max_ratio, float(np.max(ratio[occupied])))
        return ratio > 1

    def share(self) -> float:
        """Return the wrapped share of the energy.

        - Returns: share in [0, 1]; zero for a zero field.
        """
        # Two sums in different orders: all of the field may exceed it by rounding.
        return 0.0 if self.total == 0 else min(self.wrapped / self.total, 1.0)


def _share_beyond(
    state: SpatialState, index: Float[np.ndarray, " n_omega"], limit: float
) -> float:
    """Return the reference-measure share in columns beyond a transverse wave number.

    - ``limit``: transverse wave number in rad/m; a nonpositive limit counts every
      column.
    - Returns: share in [0, 1]; zero for a zero field.
    """
    grid = state.grid
    weights = fourier.energy_weights(grid.n_omega, grid.dt, kind=grid.kind)
    density = np.sum(np.abs(state.spectrum) ** 2, axis=1)
    content = state.space.spectral_weights * np.sum((weights * index) * density, axis=1)
    total = float(np.sum(content))
    if total == 0:
        return 0.0
    beyond = transverse_squares(state.space) > max(limit, 0.0) ** 2
    if limit <= 0:
        beyond[:] = True
    return float(np.sum(content[beyond])) / total


def _folded(
    state: SpatialState, output: RadialGrid | FreeGrid
) -> tuple[float, list[float]]:
    """Measure the light too steep for an output grid's spacing.

    - ``state``: the plane whose spectrum the output is evaluated from.
    - Returns: the share of the energy beyond the output's largest transverse wave
      number along any axis; and, per axis (x and y, x on a line, or the radius), the
      spacing in m that holds all but 1e-6 of the energy, infinite for light along the
      normal alone.
    """
    space, flux = state.space, plane_flux(state)
    grid = state.grid
    scale = flux.energy_scale * fourier.energy_weights(
        grid.n_omega, grid.dt, kind=grid.kind
    )
    energy = np.zeros(space.n_columns)
    for columns in flux.chunks():
        density = column_flux(
            state.spectrum[columns],
            flux.admittance(columns),
            grid.omega,
            space,
            columns=columns,
        )
        energy[columns] = space.spectral_weights[columns] * (density @ scale)
    total = float(np.sum(energy))
    if isinstance(space, RadialGrid):
        assert isinstance(output, RadialGrid)
        sizes, limits = [np.asarray(space.k_r)], [float(np.max(output.k_r))]
    else:
        assert isinstance(output, FreeGrid)
        sizes = [np.abs(np.tile(space.k_x, space.n_y))]
        limits = [math.pi / float(output.x[1] - output.x[0])]
        if not isinstance(space, LineGrid):  # which has k_y = 0
            sizes.append(np.abs(np.repeat(space.k_y, space.n_x)))
            limits.append(math.pi / float(output.y[1] - output.y[0]))
    if total == 0:
        return 0.0, [math.inf] * len(sizes)
    beyond = np.zeros(space.n_columns, dtype=bool)
    finest = []
    for size, limit in zip(sizes, limits, strict=True):
        # A grid of the source's own spacing holds its last column, to rounding.
        beyond |= size > limit * (1 + 1e-9)
        order = np.argsort(size)
        within = np.cumsum(energy[order])
        steepest = size[order][np.searchsorted(within, (1 - 1e-6) * within[-1])]
        finest.append(math.pi / steepest if steepest > 0 else math.inf)
    return float(np.sum(energy[beyond])) / total, finest


def _angular_output(
    state: SpatialState, output: RadialGrid | FreeGrid
) -> Complex[np.ndarray, "n_out n_pol n_omega"]:
    r"""Sum a stored spectrum at another grid's nodes and transform it there.

    Radial: :math:`E(\rho)=\sum_jv_jH_jJ_0(k_j\rho)/2\pi`, the QDHT inverse
    evaluated off its nodes. Cartesian: the trigonometric interpolant with its
    first-sample origin, the Nyquist column split symmetrically. Nodes outside the
    source window are zero. The kernel is built in blocks of output nodes; no
    transverse-by-transverse-by-frequency array is formed.
    """
    space = state.space
    spectrum = state.spectrum
    flat = spectrum.reshape(spectrum.shape[0], -1)
    if isinstance(space, RadialGrid):
        assert isinstance(output, RadialGrid)
        rho = np.asarray(output.r)
        samples = np.zeros((rho.size, flat.shape[1]), dtype=np.complex128)
        scale = space.spectral_weights / (2 * math.pi)
        block = max(1, _CHUNK // space.n_r)
        for start in range(0, rho.size, block):
            part = rho[start : start + block]
            kernel = j0(np.outer(part, space.k_r)) * scale[None, :]
            values = kernel @ flat
            samples[start : start + block] = np.where(
                (part < space.outer_radius)[:, None], values, 0.0
            )
        field_out = samples.reshape(rho.size, *spectrum.shape[1:])
        return to_spectrum(output, field_out)
    assert isinstance(output, FreeGrid)
    kernel_x = _interpolant(space.x, space.k_x, output.x)
    # A line's one y sample carries k_y = 0, whose interpolant is one.
    kernel_y = (
        np.ones((1, 1), dtype=np.complex128)
        if isinstance(space, LineGrid)
        else _interpolant(space.y, space.k_y, output.y)
    )
    cube = spectrum.reshape(space.n_y, space.n_x, -1)
    n_inner = cube.shape[2]
    block = max(1, _CHUNK // max(1, space.n_y * output.n_x))
    result = np.zeros((output.n_y, output.n_x, n_inner), dtype=np.complex128)
    for start in range(0, n_inner, block):
        part = cube[:, :, start : start + block]
        along_x = np.einsum("yxp,xq->yqp", part, kernel_x)
        result[:, :, start : start + block] = np.einsum(
            "yqp,yr->rqp", along_x, kernel_y
        )
    field_out = result.reshape(output.n_columns, *spectrum.shape[1:]) / space.n_columns
    return to_spectrum(output, field_out)


def _interpolant(
    axis: Float[np.ndarray, " n_source"],
    frequencies: Float[np.ndarray, " n_source"],
    target: Float[np.ndarray, " n_target"],
) -> Complex[np.ndarray, "n_source n_target"]:
    """Return the trigonometric interpolation kernel of one periodic axis.

    - ``axis``: source sample positions in m, uniform, shape ``(n_source,)``.
    - ``frequencies``: their DFT angular frequencies in rad/m, FFT order.
    - ``target``: output positions in m, shape ``(n_target,)``.
    - Returns: ``exp(i k (x' - x_0))``, zero for outputs outside the source period; the
      Nyquist row of an even axis is the cosine, so a real field stays real.
    """
    origin = float(axis[0])
    spacing = float(axis[1] - axis[0])
    offset = target - origin
    kernel = np.exp(1j * np.outer(frequencies, offset))
    count = axis.size
    if count % 2 == 0:
        kernel[count // 2] = np.cos(frequencies[count // 2] * offset)
    inside = (offset >= -spacing / 2) & (offset < count * spacing - spacing / 2)
    return kernel * inside[None, :]


def _fresnel_bin(
    source: RadialGrid | FreeGrid,
    output: RadialGrid | FreeGrid,
    samples: Complex[np.ndarray, "n_source n_pol"],
    wavenumber: complex,
    distance: float,
) -> Complex[np.ndarray, "n_target n_pol"]:
    r"""Evaluate the paraxial Fresnel integral at one frequency.

    Optics convention, crossed to the stored samples by conjugating the kernel:
    radial :math:`\frac{k}{iL}e^{ikL}e^{ik\rho^2/2L}\sum_m\frac{v_m}{2\pi}E_m
    e^{ikr_m^2/2L}J_0(k\rho r_m/L)`, Cartesian
    :math:`\frac{k}{2\pi iL}e^{ikL}\sum_nE_ne^{ik|\boldsymbol\rho-\mathbf r_n|^2/2L}
    \Delta A`, separable in x and y, and on a line
    :math:`\sqrt{k/2\pi iL}\,e^{ikL}\sum_nE_ne^{ik(x-x_n)^2/2L}\Delta x`, its integral
    over y for a field uniform in y. The real part of ``k`` sets the phases and
    the imaginary part attenuates through ``exp(ikL)`` only.

    - ``wavenumber``: :math:`k = \omega n / c` in m^-1.
    - ``distance``: positive distance in m.
    """
    k = wavenumber.real
    prefactor = (wavenumber / (1j * distance)) * np.exp(1j * wavenumber * distance)
    common = np.conj(prefactor)
    if isinstance(source, RadialGrid):
        assert isinstance(output, RadialGrid)
        rho = np.asarray(output.r)
        weights = source.radial_weights / (2 * math.pi)
        chirp_in = np.exp(-1j * k * source.r**2 / (2 * distance))
        inner = samples * (weights * chirp_in)[:, None]
        values = np.zeros((rho.size, samples.shape[1]), dtype=np.complex128)
        block = max(1, _CHUNK // source.n_r)
        for start in range(0, rho.size, block):
            part = rho[start : start + block]
            kernel = j0(np.outer(part, source.r) * (k / distance))
            values[start : start + block] = kernel @ inner
        chirp = np.exp(-1j * k * rho**2 / (2 * distance))
        return common * chirp[:, None] * values
    assert isinstance(output, FreeGrid)
    assert isinstance(source, FreeGrid)
    phase = k / (2 * distance)
    kernel_x = np.exp(-1j * phase * np.subtract.outer(output.x, source.x) ** 2)
    if isinstance(source, LineGrid):
        # The square root, too, is taken in the optics convention and then conjugated.
        root = np.sqrt(wavenumber / (2j * math.pi * distance))
        scale = np.conj(root * np.exp(1j * wavenumber * distance))
        return scale * float(source.spatial_weights[0]) * (kernel_x @ samples)
    kernel_y = np.exp(-1j * phase * np.subtract.outer(output.y, source.y) ** 2)
    area = float(source.spatial_weights[0])
    plane = samples.reshape(source.n_y, source.n_x, -1)
    values = np.einsum("ry,yxp,qx->rqp", kernel_y, plane, kernel_x, optimize=True)
    scale = common / (2 * math.pi) * area
    return scale * values.reshape(output.n_columns, -1)


def _missed_share(
    source: RadialGrid | FreeGrid,
    output: RadialGrid | FreeGrid,
    samples: Complex[np.ndarray, "n_source n_pol"],
    rate: float,
) -> float:
    r"""Return the share of one frequency's Fresnel field outside an output's window.

    The Fresnel integral is the Fourier (Hankel) transform of the source samples times
    :math:`e^{ikr^2/2L}`, read at :math:`\kappa=k\rho/L`. The integral of its squared
    modulus over the window is therefore a quadratic form in the source samples, exact
    for any count of output nodes: with :math:`\sin(h(x_n-x_m))/\pi(x_n-x_m)` between
    two nodes along an axis, ``h`` the window's half-width in :math:`\kappa`, and with
    Lommel's integral of :math:`J_0(b_m\rho)J_0(b_n\rho)\rho` in a circle.

    - ``samples``: the stored field at the source's nodes.
    - ``rate``: :math:`k/L` in m^-2; zero where the medium has no real index.
    - Returns: the share in [0, 1]; zero for a dark frequency.
    """
    total = float(np.sum(np.abs(samples) ** 2))
    if total == 0 or rate <= 0:
        return 0.0
    if isinstance(source, RadialGrid):
        assert isinstance(output, RadialGrid)
        weights, edge = source.radial_weights, output.outer_radius
        chirped = samples * np.exp(-0.5j * rate * source.r**2)[:, None]
        size = rate * np.asarray(source.r)
        zero, one = j0(size * edge), j1(size * edge)
        above = np.outer(size * one, zero)
        apart = np.subtract.outer(size**2, size**2)
        np.fill_diagonal(apart, 1.0)
        within = edge * (above - above.T) / apart
        np.fill_diagonal(within, edge**2 / 2 * (zero**2 + one**2))
        part = weights[:, None] * chirped
        held = float(np.real(np.sum(np.conj(part) * (within @ part))))
        held *= rate**2 / (2 * math.pi)
        total = float(np.sum(weights[:, None] * np.abs(samples) ** 2))
    else:
        assert isinstance(output, FreeGrid)
        x, y = node_positions(source)
        chirped = samples * np.exp(-0.5j * rate * (x**2 + y**2))[:, None]
        chirped = chirped.reshape(source.n_y, source.n_x, -1)
        part = _band_part(chirped, 1, source.x, output.x, rate)
        if not isinstance(source, LineGrid):
            part = _band_part(part, 0, source.y, output.y, rate)
        held = float(np.real(np.sum(np.conj(chirped) * part)))
    return min(max(1 - held / total, 0.0), 1.0)


def _band_part(
    values: Complex[np.ndarray, "n_y n_x n_pol"],
    along: int,
    nodes: Float[np.ndarray, " n_source"],
    window: Float[np.ndarray, " n_target"],
    rate: float,
) -> Complex[np.ndarray, "n_y n_x n_pol"]:
    """Return the part of chirped samples whose Fresnel field lies in a window.

    The convolution with the window's sinc along one axis, on twice its length so that
    it does not wrap.

    - ``along``: the axis of `values` that `nodes` counts.
    - ``window``: the output's nodes in m; its edges are half a spacing beyond them.
    - ``rate``: ``k / L`` in m^-2.
    """
    count, shape = nodes.size, [1, 1, 1]
    spacing, cell = float(nodes[1] - nodes[0]), float(window[1] - window[0])
    # A window wider than the period of the samples' spectrum holds it once.
    held = min(rate * window.size * cell * spacing / (2 * math.pi), 1.0)
    taps = np.fft.fft(held * np.sinc(held * np.fft.fftfreq(2 * count, 0.5 / count)))
    shape[along] = count
    centre = rate * (window[0] + window[-1]) / 2
    turn = np.exp(1j * centre * nodes).reshape(shape)
    spectrum = np.fft.fft(values * turn, 2 * count, axis=along)
    shape[along] = 2 * count
    longer = np.fft.ifft(spectrum * taps.reshape(shape), axis=along)
    return np.take(longer, np.arange(count), axis=along) / turn


def _landing(
    state: SpatialState,
    samples: Complex[np.ndarray, "n_modes n_pol n_omega"],
    distance: float,
) -> tuple[tuple[float, float], float]:
    """Return where a plane's light lands after a Fresnel gap, and its rms radius.

    A column of the chirped samples' spectrum is the light that lands at one place, so
    neither depends on the output plane.

    - ``samples``: the stored field at the nodes.
    - Returns: the centroid's x and y, and the root-mean-square distance from it, m.
    """
    space, grid = state.space, state.grid
    band = band_mask(grid)
    index = np.real(band_index(state.medium, grid))
    x, y = node_positions(space)
    wavenumber = index * grid.omega / C * band
    chirp = np.exp(np.outer(x**2 + y**2, -0.5j * wavenumber / distance))
    spectrum = to_spectrum(space, samples * chirp[:, None, :])
    weights = fourier.energy_weights(grid.n_omega, grid.dt, kind=grid.kind) * index
    content = space.spectral_weights[:, None] * weights
    content = content * np.sum(np.abs(spectrum) ** 2, axis=1)
    reach = np.zeros(grid.n_omega)
    np.divide(distance, wavenumber, out=reach, where=wavenumber > 0)
    total = float(np.sum(content))
    second = np.sum(content * reach**2, axis=1) @ transverse_squares(space) / total
    if isinstance(space, RadialGrid):
        return (0.0, 0.0), math.sqrt(second)
    # The stored spectrum is the conjugate, whose wave numbers have the other sign.
    first = -np.sum(content * reach, axis=1) / total
    place = (
        float(first @ np.tile(space.k_x, space.n_y)),
        float(first @ np.repeat(space.k_y, space.n_x)),
    )
    return place, math.sqrt(max(second - place[0] ** 2 - place[1] ** 2, 0.0))
