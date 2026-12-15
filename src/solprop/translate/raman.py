# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Sampling the Raman response kernel onto the doubled grid a backend convolves on.

The physics layer (:mod:`solprop.nonlinear.raman`) says what the response *is*; this
module turns it into the arrays a kernel consumes, so the contract carries paths and
arrays and no physics object:

- :func:`undamped_kernels` samples each independently damped term's undamped response
  once per grid, causal, tapered by the grid's own temporal collar
  (:func:`kernel_taper`) and zero-padded to twice the window, so the transform product
  is the linear convolution exactly; :func:`sample_kernel` samples one damped kernel.
- :func:`decay_rate_profiles` composes each term's decay rate along z from its
  dephasing and the density path, capped by :data:`MAX_DECAY_EXPONENT`.
- :func:`kernel_spectrum` transforms a sampled kernel with the convolution's ``dt``
  folded in (an internal-convention array: never pass it to ``to_optics``);
  :class:`RamanKernels` (:func:`build_raman_kernels`) holds the undamped rows and
  memoises the damped spectrum whenever a rate changes, the reference the backend
  tests compare the backends' own damping and transform against.

A pump-probe delay entering the taper collar samples an attenuated response even
inside the window. The design, the doubled grid, the taper's bias and the per-density
dephasing are ``docs/guide/media/raman-numerics.md``; the leaf is
``docs/dev/kernel-contract.md`` section 5.
"""

import logging
import math
from dataclasses import dataclass, field
from typing import Final

import numpy as np
from jaxtyping import Complex, Float, Num

from solprop._ownership import hold
from solprop.exceptions import TranslationError
from solprop.grid import TimeGrid, planck_taper
from solprop.nonlinear.raman import Dephasing, RamanModel, RamanResponse
from solprop.profiles import FromCallable, ZProfile

__all__ = [
    "MAX_DECAY_EXPONENT",
    "PERIODIC_TAPER_SAMPLES",
    "WINDOW_RESIDUAL_TOLERANCE",
    "RamanKernels",
    "build_raman_kernels",
    "check_periodic_window",
    "decay_rate_profiles",
    "kernel_spectrum",
    "kernel_taper",
    "sample_kernel",
    "undamped_kernels",
]

logger = logging.getLogger(__name__)

WINDOW_RESIDUAL_TOLERANCE: Final = 1e-3
"""Amplitude a coherence may still have where the taper starts, before it is noted.

The taper multiplies whatever is left at that delay down to zero over the collar's
width. A coherence damped to a thousandth of its initial amplitude by then is cut
with a small absolute change; one that is still at a tenth outlives the window.
The taper changes responses at delays within its collar, and the kernel spectrum
resolves that line only to the window's own width. On a collared grid the debug log
reports the residual once per density; it does not certify window convergence. On a
periodic grid a residual above it is refused (:func:`check_periodic_window`).
"""

MAX_DECAY_EXPONENT: Final = 708.0
"""Largest ``rate * dt_fine`` a decay-rate path carries.

``exp(-708)`` is the last power of e above the smallest normal double, so a rate at
this cap damps a coherence to nothing within one sample. It is the finite stand-in for
the infinite rate of a Dicke-narrowed line at zero density, where the polarisation is
zero anyway; the same device as the limit of :class:`solprop.linear.LossPolicy`.
"""


PERIODIC_TAPER_SAMPLES = 4
"""Fine samples over which a periodic grid's Raman kernel falls to zero at its end."""


def kernel_taper(grid: TimeGrid) -> Float[np.ndarray, " n_to"]:
    """Return the taper applied to the tail of the sampled response.

    A Planck taper (:func:`solprop.grid.planck_taper`) that is one from zero delay until
    the last ``t_collar.width_high`` of the response's span, then falls smoothly to zero
    at the final sample. The rising edge is placed below zero delay, so the taper is
    exactly one at ``t = 0``: the response must not be attenuated where it is strongest.

    Using the grid's own collar width rather than a fixed fraction of the window keeps
    one statement of "how much of the window is boundary" instead of two that can
    disagree. A periodic grid (``collar_fraction=0``) has no boundary, and the taper
    takes only its last :data:`PERIODIC_TAPER_SAMPLES` fine samples.

    Parameters
    ----------
    grid : TimeGrid
        The grid whose fine time axis and temporal collar the kernel follows.

    Returns
    -------
    numpy.ndarray
        Taper values in ``[0, 1]``, shape ``(n_to,)``, one at the start and zero at the
        end.

    Raises
    ------
    TranslationError
        If the collar's falling edge is not narrower than the response's own span, so
        that there is no untapered region left.

    Examples
    --------
    >>> from solprop.grid import FieldGrid
    >>> from solprop.translate.raman import kernel_taper
    >>> grid = FieldGrid.from_limits(0.1, 800e-9, (200e-9, 4e-6), 2e-12)
    >>> taper = kernel_taper(grid)
    >>> float(taper[0]), float(taper[-1])
    (1.0, 0.0)
    """
    delays = np.arange(grid.n_to) * grid.dt_fine
    span = float(delays[-1])
    width = _taper_width(grid)
    if not 0.0 < width < span:
        raise TranslationError(
            f"the temporal collar's falling edge is {width} s, which is not a taper "
            f"inside a response span of {span} s; widen the time window or narrow the "
            "collar"
        )
    # The rising edge sits entirely at negative delay, so the taper is one from the
    # first sample; planck_taper needs a non-degenerate edge there whatever the values.
    return planck_taper(delays, -2.0 * grid.dt_fine, -grid.dt_fine, span - width, span)


def undamped_kernels(
    response: RamanResponse, grid: TimeGrid
) -> Float[np.ndarray, "n_terms n_to_doubled"]:
    """Return each model's undamped response, causal and tapered, on the doubled grid.

    This is the expensive half of the kernel and the half that does not move with the
    density, so it is sampled once per grid and reused. The rows are the contract's
    ``raman_kernel_undamped``; :func:`decay_rate_profiles` gives the matching
    ``raman_decay_rates``.

    The overall fraction is **not** folded in here: it is applied once to the sum in
    :func:`sample_kernel`, so that the arithmetic matches
    :meth:`solprop.nonlinear.raman.RamanResponse.impulse` operation for operation.

    Parameters
    ----------
    response : RamanResponse
        The response whose models are sampled.
    grid : TimeGrid
        The grid supplying the fine time axis and the temporal collar.

    Returns
    -------
    numpy.ndarray
        Shape ``(n_terms, 2 n_to)``, m^5 V^-2 s^-1. The first ``n_to`` columns hold the
        response from zero delay; the rest is the zero padding the linear convolution
        needs. On a periodic grid (:attr:`solprop.grid.TimeGrid.periodic`) the rest
        repeats the response instead, ``K[n_to + j] = K[j]`` for ``j >= 1`` (and
        ``K[n_to] = 0``): the doubled transform product is then the circular
        convolution over one window, so the drive at the window's end, one period
        earlier, reaches its start. A backend damps column ``m`` at the delay
        ``(m mod n_to) dt``, which is the delay of every non-zero column either way.

    Raises
    ------
    TranslationError
        If the collar leaves no untapered region.

    Examples
    --------
    >>> from solprop.grid import FieldGrid
    >>> from solprop.nonlinear.raman import response_for
    >>> from solprop.translate.raman import undamped_kernels
    >>> grid = FieldGrid.from_limits(0.1, 800e-9, (200e-9, 4e-6), 2e-12)
    >>> kernels = undamped_kernels(response_for("SiO2"), grid)
    >>> kernels.shape == (1, 2 * grid.n_to)
    True
    """
    n_to = grid.n_to
    delays = np.arange(n_to) * grid.dt_fine
    taper = kernel_taper(grid)
    kernels = np.zeros((len(response.models), 2 * n_to))
    for row, model in enumerate(response.models):
        kernels[row, :n_to] = model.undamped(delays) * taper
    if grid.periodic:
        kernels[:, n_to + 1 :] = kernels[:, 1:n_to]
    return kernels


def sample_kernel(
    response: RamanResponse, grid: TimeGrid, density: float
) -> Float[np.ndarray, " n_to_doubled"]:
    """Return the causal, tapered, damped response kernel at one density.

    On the untapered part this is bit for bit
    :meth:`solprop.nonlinear.raman.RamanResponse.impulse`, because the taper is exactly
    one there and the terms are summed in the same order.

    Parameters
    ----------
    response : RamanResponse
        The response to sample.
    grid : TimeGrid
        The grid supplying the fine time axis and the temporal collar.
    density : float
        Number density in m^-3, non-negative.

    Returns
    -------
    numpy.ndarray
        Shape ``(2 n_to,)``, m^5 V^-2 s^-1, zero in its second half (the response
        again, from one sample's delay, on a periodic grid: :func:`undamped_kernels`).

    Raises
    ------
    TranslationError
        If the collar leaves no untapered region.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.grid import FieldGrid
    >>> from solprop.nonlinear.raman import response_for
    >>> from solprop.translate.raman import sample_kernel
    >>> grid = FieldGrid.from_limits(0.1, 800e-9, (200e-9, 4e-6), 2e-12)
    >>> kernel = sample_kernel(response_for("SiO2"), grid, 1.0)
    >>> bool(np.all(kernel[grid.n_to :] == 0.0))
    True
    """
    kernels = undamped_kernels(response, grid)
    return _damped(response, kernels, grid, density, check=True)


def check_periodic_window(
    response: RamanResponse,
    undamped: Float[np.ndarray, "n_terms n_to_doubled"],
    grid: TimeGrid,
    densities: Float[np.ndarray, " n_densities"],
) -> None:
    """Refuse a Raman term whose kernel has not decayed within a periodic window.

    A periodic window (:attr:`solprop.grid.TimeGrid.periodic`) wraps the kernel once
    (:func:`undamped_kernels`), which is the exact convolution with a periodic drive
    only when the kernel has decayed within one window. Each term is damped at the
    density among `densities` where it decays slowest, and refused when it still has
    more than :data:`WINDOW_RESIDUAL_TOLERANCE` of its peak amplitude anywhere in the
    last tenth of the window. The translation layer runs it once per Raman leaf on a
    periodic grid, at the densities its decay-rate tables are built through; a
    backend's own damping then needs no check. On a collared grid it only notes such a
    term in the debug log, where the taper starts, as :func:`sample_kernel` does.

    Parameters
    ----------
    response : RamanResponse
        The response whose terms are checked.
    undamped : numpy.ndarray
        Its undamped rows on `grid`, shape ``(n_terms, 2 n_to)``, from
        :func:`undamped_kernels`.
    grid : TimeGrid
        The grid the rows were sampled on.
    densities : numpy.ndarray
        Number densities in m^-3, non-negative, shape ``(n_densities,)``. A zero
        density is skipped: the polarisation is zero there whatever the kernel is.

    Raises
    ------
    TranslationError
        If the grid is periodic and a term outlives its window; the message names the
        term, its dephasing time, its residual and the window that would hold it.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.grid import EnvelopeGrid
    >>> from solprop.nonlinear.raman import response_for
    >>> from solprop.translate.raman import check_periodic_window, undamped_kernels
    >>> grid = EnvelopeGrid.from_limits(
    ...     0.1, 800e-9, (400e-9, 2e-6), 2e-12, collar_fraction=0
    ... )
    >>> glass = response_for("SiO2")
    >>> check_periodic_window(
    ...     glass, undamped_kernels(glass, grid), grid, np.array([1.0])
    ... )
    """
    positive = [float(one) for one in densities if one > 0.0]
    if not positive:
        return
    n_to = grid.n_to
    delays = np.arange(n_to) * grid.dt_fine
    tail = _residual_samples(grid)
    for row, model in enumerate(response.models):
        # The residual grows as the decay rate falls, so the density at which this
        # term decays slowest is the one that decides; terms differ in their laws.
        density = min(positive, key=model.dephasing.decay_rate)
        damped = undamped[row, :n_to] * model.dephasing.damping(delays, density)
        _check_window(
            response,
            model,
            damped[tail],
            damped,
            density,
            row,
            periodic=grid.periodic,
        )


def _damped(
    response: RamanResponse,
    kernels: Float[np.ndarray, "n_terms n_to_doubled"],
    grid: TimeGrid,
    density: float,
    *,
    check: bool,
) -> Float[np.ndarray, " n_to_doubled"]:
    """Apply each term's dephasing to its undamped kernel and sum.

    - ``grid``: the grid supplying the fine time axis and the temporal collar.
    - ``density``: number density in m^-3, non-negative.
    """
    n_to = grid.n_to
    # The delay of column m is (m mod n_to) dt: the padding is zero, or on a periodic
    # grid the response repeated, which is damped at its own delays.
    delays = (np.arange(2 * n_to) % n_to) * grid.dt_fine
    tail = _residual_samples(grid)
    total = np.zeros(2 * n_to)
    # At zero density the polarisation is identically zero whatever the kernel says,
    # and a purely collisional linewidth vanishes there, so every such term would be
    # noted for a truncation that changes nothing.
    checking = check and density > 0.0
    for row, model in enumerate(response.models):
        damped = kernels[row] * model.dephasing.damping(delays, density)
        if checking:
            _check_window(
                response,
                model,
                damped[tail],
                damped[:n_to],
                density,
                row,
                periodic=grid.periodic,
            )
        total += damped
    # The fraction multiplies the sum, not each term, so that this matches
    # RamanResponse.impulse operation for operation and the two agree to the last bit.
    return response.scale * total


def _taper_width(grid: TimeGrid) -> float:
    """Return the duration in s over which the kernel's tail is tapered.

    The temporal collar's falling edge; a periodic window has no boundary to share, and
    the kernel is kept whole but for its last :data:`PERIODIC_TAPER_SAMPLES` samples,
    where a taper still needs a non-degenerate edge.

    - ``grid``: the grid supplying the fine time axis and the temporal collar.
    """
    if grid.periodic:
        return PERIODIC_TAPER_SAMPLES * grid.dt_fine
    return grid.t_collar.width_high


def _flat_samples(grid: TimeGrid) -> int:
    """Return the number of kernel samples the taper leaves alone.

    - ``grid``: the grid supplying the fine time axis and the temporal collar.
    """
    span = (grid.n_to - 1) * grid.dt_fine
    return int(
        np.searchsorted(np.arange(grid.n_to) * grid.dt_fine, span - _taper_width(grid))
    )


def _residual_samples(grid: TimeGrid) -> slice:
    """Return the kernel samples a term's residual amplitude is read from.

    On a collared grid, from where the taper starts to the end. On a periodic grid, the
    last tenth of the window before its four tapered samples (at least
    :data:`PERIODIC_TAPER_SAMPLES` samples): a periodic window refuses on this
    residual, and the instantaneous value at one delay is no measure of an oscillating
    kernel's envelope, since a line can cross zero there while its envelope is still
    of order one. A tenth of the window holds enough phase for any line: at angular
    frequency ``Omega`` its sine cannot stay below ``sin(Omega T / 20)`` in magnitude
    over ``T / 10``, and a kernel slower than the window is not near zero there at all.
    The tapered samples are left out, so the rows read are untapered.

    - ``grid``: the grid supplying the fine time axis and the temporal collar.
    """
    flat = _flat_samples(grid)
    if not grid.periodic:
        return slice(flat, grid.n_to)
    length = max(grid.n_to // 10, PERIODIC_TAPER_SAMPLES)
    return slice(max(flat - length, 0), flat)


def _check_window(  # noqa: PLR0917 - called positionally
    response: RamanResponse,
    model: RamanModel,
    tail: Float[np.ndarray, " n_tail"],
    damped: Float[np.ndarray, " n_to"],
    density: float,
    row: int,
    *,
    periodic: bool,
) -> None:
    """Note, or on a periodic grid refuse, a term with amplitude left in its tail.

    On a collared grid this is a debug-log entry rather than a warning, because nothing
    is wrong with the polarisation: the drive is zero outside the window, so a coherence
    that outlives it is only unresolved in the kernel spectrum, never mis-convolved. It
    would also fire for every molecular gas on every window shorter than its rotational
    coherence, which is every realistic window.

    On a periodic grid the drive is periodic, and the exact response is the convolution
    with the periodised kernel ``sum_p h(t + p T)``. The kernel wraps once
    (:func:`undamped_kernels`), keeping only ``p = 0``, so the terms it drops are of the
    size of the residual: nothing for a glass, of order one for a molecular coherence
    that outlives the window. Such a term is refused with a :class:`TranslationError`.

    The measure is the damped kernel itself rather than the dephasing time alone,
    because a glass carries its decay inside the model and its density-dependent
    dephasing is none: judging by the dephasing time would note every glass and
    nothing else. On a collared grid `tail` starts where the taper does, and reading it
    off the tapered row understates the residual slightly, since the taper has already
    begun; that makes the note conservative, and the taper is one at the sample the
    tail starts from. On a periodic grid `tail` is the window's last tenth, untapered
    (:func:`_residual_samples`).

    - ``density``: number density in m^-3, non-negative.
    - ``periodic``: whether the grid's time window is periodic.
    """
    peak = float(np.max(np.abs(damped)))
    if peak == 0.0 or tail.size == 0:
        return
    residual = float(np.max(np.abs(tail))) / peak
    if residual <= WINDOW_RESIDUAL_TOLERANCE:
        return
    dephasing_time = model.dephasing.dephasing_time(density)
    needed = -dephasing_time * math.log(WINDOW_RESIDUAL_TOLERANCE)
    if periodic:
        owner = "" if response.species is None else f" of {response.species!r}"
        msg = (
            f"Raman term {row + 1} of {len(response.models)}{owner} still has "
            f"{residual:.3g} of its amplitude over the last tenth of the periodic time "
            "window: "
            f"its dephasing time is {dephasing_time:.3g} s at {density:.3g} m^-3. A "
            "periodic window wraps the delayed response once, which needs the kernel "
            f"to have decayed within one window; a window of {needed:.3g} s would hold "
            "it. Lengthen the window, or use a collared one (collar_fraction > 0)"
        )
        raise TranslationError(msg)
    logger.debug(
        "Raman term %d of %d still has %.3g of its amplitude where the taper starts: "
        "its dephasing time is %.3g s at %.3g m^-3, longer than the untapered span. "
        "The polarisation inside the window is unaffected; the kernel spectrum "
        "resolves that line only to the window's width. An untapered span of %.3g s "
        "would hold it.",
        row + 1,
        len(response.models),
        residual,
        dephasing_time,
        density,
        needed,
    )


def kernel_spectrum(
    kernel: Num[np.ndarray, " n_to_doubled"], dt: float
) -> Complex[np.ndarray, " n_omega_doubled"]:
    """Return the kernel spectrum with the convolution's normalisation folded in.

    A backend then computes the convolved drive as
    ``irfft(kernel_spectrum * rfft(drive_padded))``: the sample spacing that turns the
    discrete sum into an integral is already here, and the inverse transform's ``1/N``
    supplies the rest. Folding it into the kernel rather than multiplying by ``dt``
    after the product means it is applied once per density change instead of once per
    column.

    The spectrum is in the **internal** FFT convention (``docs/dev/conventions.md``
    section 2) and must not be passed through :func:`solprop.fourier.to_optics`: the
    sign of its imaginary part is what distinguishes Raman gain from Raman loss, and
    conjugating it would silently swap the Stokes and anti-Stokes sides.

    Parameters
    ----------
    kernel : numpy.ndarray
        The sampled kernel on the doubled grid, shape ``(2 n_to,)``, real.
    dt : float
        Sample spacing of the fine time grid, s, positive.

    Returns
    -------
    numpy.ndarray
        The one-sided spectrum, shape ``(n_to + 1,)``, complex.

    Raises
    ------
    TranslationError
        If the sample spacing is not positive and finite, or the kernel is not real, or
        its length is odd so that it is not a doubled grid.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.translate.raman import kernel_spectrum
    >>> kernel = np.zeros(8)
    >>> kernel[1] = 1.0
    >>> kernel_spectrum(kernel, 2.0).shape
    (5,)
    """
    values = np.asarray(kernel)
    if not (dt > 0.0 and math.isfinite(dt)):
        raise TranslationError(
            f"a Raman kernel needs a positive, finite sample spacing in s, got {dt!r}"
        )
    if np.iscomplexobj(values) or values.size % 2:
        raise TranslationError(
            f"a Raman kernel is a real array of even length on the doubled grid, got "
            f"{values.size} samples of dtype {values.dtype}"
        )
    return np.fft.rfft(values) * dt


@dataclass
class _SpectrumMemo:
    """One damped kernel spectrum, remembered with the density it was built at.

    Mutable and private, held by a frozen :class:`RamanKernels`: the cache is not part
    of what defines a kernel, so two kernels that have transformed a different number
    of times are still the same kernel and compare equal.

    Attributes
    ----------
    density : float or None
        The density the stored spectrum was built at, or ``None`` when empty.
    spectrum : numpy.ndarray or None
        The stored spectrum, shape ``(n_omega_doubled,)``.
    transforms : int
        How many transforms this kernel has done, for diagnostics and tests.
    """

    density: float | None = None
    spectrum: Complex[np.ndarray, " n_omega_doubled"] | None = None
    transforms: int = 0


@dataclass(frozen=True)
class RamanKernels:
    """The Raman kernel of one response on one grid, with its spectrum cached on rho.

    The two arrays the kernel contract needs, kept together with the transform that
    joins them. A run carries only :attr:`undamped` (``raman_kernel_undamped``), and
    each backend damps and transforms it itself; :meth:`spectrum` applies the
    dephasings and transforms here, and is the reference arithmetic the backend tests
    compare the backends' damped spectra against.

    Only the most recent density is remembered: a gradient presents a new density at
    every stage, so a growing cache would hold thousands of spectra and hit none of
    them.

    Build one with :func:`build_raman_kernels`.

    Attributes
    ----------
    undamped : numpy.ndarray
        Each model's undamped, causal, tapered response, shape ``(n_terms, 2 n_to)``,
        m^5 V^-2 s^-1. The contract's ``raman_kernel_undamped``.
    response : RamanResponse
        The response the kernels came from; supplies the dephasings and the fraction.
    grid : TimeGrid
        The grid they were sampled on.

    Raises
    ------
    TranslationError
        If the kernel array does not match the response and the grid.

    Examples
    --------
    >>> from solprop.grid import FieldGrid
    >>> from solprop.nonlinear.raman import response_for
    >>> from solprop.translate.raman import build_raman_kernels
    >>> grid = FieldGrid.from_limits(0.1, 800e-9, (200e-9, 4e-6), 2e-12)
    >>> kernels = build_raman_kernels(response_for("SiO2"), grid)
    >>> kernels.n_terms
    1
    >>> kernels.spectrum(1.0).shape == (grid.n_to + 1,)
    True
    >>> kernels.recomputations
    1
    """

    undamped: Float[np.ndarray, "n_terms n_to_doubled"]
    response: RamanResponse
    grid: TimeGrid
    _memo: _SpectrumMemo = field(
        default_factory=_SpectrumMemo, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        """Check that the kernel array matches the response and the grid.

        Raises
        ------
        TranslationError
            If the number of rows is not the number of models, or their length is not
            twice the grid's fine size.
        """
        rows, columns = self.undamped.shape
        if rows != len(self.response.models):
            raise TranslationError(
                f"the kernel has {rows} rows but the response has "
                f"{len(self.response.models)} models"
            )
        if columns != 2 * self.grid.n_to:
            raise TranslationError(
                f"the kernel is {columns} samples long but the doubled fine grid is "
                f"{2 * self.grid.n_to}"
            )

    @property
    def n_terms(self) -> int:  # numpydoc ignore=RT01
        """Number of independently damped terms.

        One for a glass or a vibration-only gas, two for a gas with both a
        rotational and a vibrational coherence.
        """
        return int(self.undamped.shape[0])

    @property
    def dephasings(self) -> tuple[Dephasing, ...]:  # numpydoc ignore=RT01
        """Dephasing of each term, in the order of :attr:`undamped`.

        One entry per row of the kernel; :meth:`decay_rates` turns them into the
        paths the contract carries.
        """
        return tuple(model.dephasing for model in self.response.models)

    def decay_rates(self, density: ZProfile) -> tuple[ZProfile, ...]:
        """Return the decay rate of each term along ``z``, for a density path.

        Parameters
        ----------
        density : solprop.profiles.ZProfile
            The number density along the waveguide, m^-3.

        Returns
        -------
        tuple of solprop.profiles.ZProfile
            The contract's ``raman_decay_rates``, one path per row of the kernel;
            see :func:`decay_rate_profiles`.

        Examples
        --------
        >>> from solprop.grid import FieldGrid
        >>> from solprop.nonlinear.raman import response_for
        >>> from solprop.physdata import Gas, MaterialSelection
        >>> from solprop.profiles import Constant
        >>> from solprop.translate.raman import build_raman_kernels
        >>> grid = FieldGrid.from_limits(0.1, 800e-9, (200e-9, 4e-6), 2e-12)
        >>> selection = MaterialSelection(carrier_wavelength=800e-9)
        >>> response = response_for(Gas.N2, selection=selection)
        >>> kernels = build_raman_kernels(response, grid)
        >>> len(kernels.decay_rates(Constant(2.5e25)))
        72
        """
        return decay_rate_profiles(self.response, density, self.grid)

    @property
    def recomputations(self) -> int:  # numpydoc ignore=RT01
        """How many times the spectrum has been transformed.

        One per distinct density asked for in succession; repeated calls at the
        same density do not add to it.
        """
        return self._memo.transforms

    def spectrum(self, density: float) -> Complex[np.ndarray, " n_omega_doubled"]:
        """Return the damped kernel spectrum at a density, transforming if it changed.

        Parameters
        ----------
        density : float
            Number density in m^-3, non-negative.

        Returns
        -------
        numpy.ndarray
            The one-sided spectrum with the ``dt`` scaling folded in, shape
            ``(n_to + 1,)``, complex. Read-only, because it is the cached array itself.

        Raises
        ------
        MaterialError
            If the density is negative.

        Examples
        --------
        >>> from solprop.grid import FieldGrid
        >>> from solprop.nonlinear.raman import response_for
        >>> from solprop.translate.raman import build_raman_kernels
        >>> grid = FieldGrid.from_limits(0.1, 800e-9, (200e-9, 4e-6), 2e-12)
        >>> kernels = build_raman_kernels(response_for("SiO2"), grid)
        >>> first = kernels.spectrum(1.0)
        >>> second = kernels.spectrum(1.0)
        >>> (first is second, kernels.recomputations)
        (True, 1)
        """
        cached = self._memo.spectrum
        if cached is not None and self._memo.density == density:
            return cached
        # The truncation note is logged here only for a density not seen last, so a
        # propagation at constant density notes it once rather than once per stage.
        kernel = _damped(self.response, self.undamped, self.grid, density, check=True)
        spectrum = kernel_spectrum(kernel, self.grid.dt_fine)
        hold(spectrum)
        self._memo.density = density
        self._memo.spectrum = spectrum
        self._memo.transforms += 1
        return spectrum


def decay_rate_profiles(
    response: RamanResponse, density: ZProfile, grid: TimeGrid
) -> tuple[ZProfile, ...]:
    """Return the decay rate ``1/tau2`` of each term as a path along ``z``.

    The contract's ``raman_decay_rates``: the translation layer composes each term's
    :class:`solprop.nonlinear.raman.Dephasing` with the density path, so that what
    reaches a backend is a scalar path and an array per term, and no physics object.
    A backend damps row ``k`` of ``raman_kernel_undamped`` by ``exp(-rate_k(z) t)``.

    The paths are finite everywhere. A Dicke-narrowed line has an infinite rate at
    zero density; the path carries :data:`MAX_DECAY_EXPONENT` divided by the fine
    sample spacing instead, which damps the term to nothing within one sample -- the
    same answer :meth:`solprop.nonlinear.raman.Dephasing.damping` gives, and one the
    density multiplies by zero in any case. The breakpoints and the span are the
    density path's own: the rate can kink only where the density does.

    Parameters
    ----------
    response : RamanResponse
        The response whose terms are damped.
    density : solprop.profiles.ZProfile
        The number density along the waveguide, m^-3.
    grid : TimeGrid
        The grid whose fine sample spacing sets the cap.

    Returns
    -------
    tuple of solprop.profiles.ZProfile
        One path per term, in the order of the response's models, in s^-1.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.grid import FieldGrid
    >>> from solprop.nonlinear.raman import response_for
    >>> from solprop.profiles import Constant
    >>> from solprop.translate.raman import decay_rate_profiles
    >>> grid = FieldGrid.from_limits(0.1, 800e-9, (200e-9, 4e-6), 2e-12)
    >>> (path,) = decay_rate_profiles(response_for("SiO2"), Constant(1.0), grid)
    >>> path(np.array([0.0, 0.05])).tolist()
    [0.0, 0.0]
    """
    cap = MAX_DECAY_EXPONENT / grid.dt_fine
    kinks = np.asarray(density.breakpoints, dtype=float)
    paths: list[ZProfile] = []
    for model in response.models:
        dephasing = model.dephasing

        def rate(
            z: Float[np.ndarray, " n_z"], dephasing: Dephasing = dephasing
        ) -> Float[np.ndarray, " n_z"]:
            """Return the capped decay rate at each position.

            - ``z``: positions in m, shape ``(n_z,)``.
            - Returns: ``min(1/tau2(rho(z)), cap)`` in s^-1, shape ``(n_z,)``.
            """
            values = density(np.asarray(z, dtype=float))
            return np.array(
                [min(dephasing.decay_rate(float(rho)), cap) for rho in values]
            )

        paths.append(FromCallable(rate, density.z_span, kinks))
    return tuple(paths)


def build_raman_kernels(response: RamanResponse, grid: TimeGrid) -> RamanKernels:
    """Sample a Raman response onto a grid, with the damped spectrum tests compare to.

    Parameters
    ----------
    response : RamanResponse
        The response to sample.
    grid : TimeGrid
        The grid supplying the fine time axis and the temporal collar.

    Returns
    -------
    RamanKernels
        The undamped rows, the dephasings and the density-cached spectrum.

    Raises
    ------
    TranslationError
        If the collar leaves no untapered region.

    Examples
    --------
    >>> from solprop.grid import EnvelopeGrid
    >>> from solprop.nonlinear.raman import response_for
    >>> from solprop.physdata import Gas, MaterialSelection
    >>> from solprop.translate.raman import build_raman_kernels
    >>> grid = EnvelopeGrid.from_limits(0.1, 800e-9, (400e-9, 2e-6), 2e-12)
    >>> selection = MaterialSelection(carrier_wavelength=800e-9)
    >>> response = response_for(Gas.N2, selection=selection)
    >>> build_raman_kernels(response, grid).n_terms
    72
    """
    kernels = undamped_kernels(response, grid)
    if logger.isEnabledFor(logging.DEBUG):
        logger.debug(
            "Raman kernel: %d term(s) on %d doubled samples, dt %.3g s, taper over "
            "the last %.3g s",
            kernels.shape[0],
            kernels.shape[1],
            grid.dt_fine,
            _taper_width(grid),
        )
    return RamanKernels(undamped=kernels, response=response, grid=grid)
