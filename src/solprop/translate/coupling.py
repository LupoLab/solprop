# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Sample a translated problem's entrance into a coupling port (SEP 31).

Two products of the translation layer feed plane exchange, both read from the
contract's own leaves, so a port and a saved plane of the same run see the same
numbers:

- :func:`frame_record`, the persisted frame integral of a run: the antiderivatives of
  the frame quantities its linear operator removed, so any saved plane's reference can
  be rebuilt without the run; :func:`crystal_frame_record`, that of a crystal run.
- :func:`input_port`, the :class:`solprop.coupling.port.InputPort` of the entrance: its
  native metric there (:func:`port_metric`), the frame accumulated, the entrance
  medium's index, the coupling models it admits and what they need -- an ordinary mode
  set's scalar profiles, or, for a general guide whose reference does not move, its
  E/H reference at the nodes and its regions' weak-guidance contrast
  (:func:`guide_contrast`, :func:`step_index_frequency`; SEP 31 section 4.3).
"""

from collections.abc import Sequence
from typing import cast

import numpy as np
from jaxtyping import Float

from solprop.constants import EPS0, C
from solprop.coupling import (
    InputPort,
    PlaneBasis,
    PlaneGeometry,
    PlaneKind,
    PlaneMetric,
    PlaneReference,
    ScalarModeBasis,
    reference_at,
)
from solprop.exceptions import CouplingError, TranslationError
from solprop.grid import FreeGrid, RadialGrid, TimeGrid
from solprop.modes.graded_index import RadialPermittivity, radial_profile
from solprop.modes.guide import ModalGuide
from solprop.modes.protocol import Mode
from solprop.modes.stepindex_vector import StepIndexProvider
from solprop.spatial import FluxSide, SpatialMedium
from solprop.translate.chebyshev import PiecewiseChebyshev
from solprop.translate.coupled import metric_at
from solprop.translate.linop import LinearOperator
from solprop.translate.modal_tables import ModalReference
from solprop.translate.problem import PropagationProblem
from solprop.translate.routes import GeneralRoute, flux_of
from solprop.translate.spatial import axial_admittance

__all__ = [
    "crystal_frame_record",
    "frame_record",
    "guide_contrast",
    "input_port",
    "modal_plane_metric",
    "port_metric",
    "step_index_frequency",
]


def frame_record(
    linear: LinearOperator, frequency_origin: float
) -> dict[str, object] | None:
    r"""Return the persisted frame integral of a run's linear operator.

    The operator removed :math:`R = \beta_0(z) + \beta_1(z)(\omega - \omega_o)`
    (``docs/dev/conventions.md`` section 2; :class:`solprop.linear.Frame`), with
    :math:`\beta_0` zero where the frame keeps it. The record holds the exact
    Chebyshev antiderivatives :math:`\Phi_0 = \int_0^z\beta_0` and
    :math:`T = \int_0^z\beta_1` of the contract's own frame tables and the frequency
    origin, which is all :func:`solprop.coupling.plane.reference_at` needs.

    Parameters
    ----------
    linear : solprop.translate.linop.LinearOperator
        The contract's linear operator.
    frequency_origin : float
        :math:`\omega_o` in rad/s, as :func:`solprop.linear.frame_origin` returns
        it: the frame's reference frequency on an envelope grid whose frame removes
        :math:`\beta_0`, and zero on a field grid or on an envelope grid that keeps
        :math:`\beta_0` (one with a third-harmonic term).

    Returns
    -------
    dict or None
        JSON-ready ``frequency_origin`` and the ``phase`` (rad) and ``delay`` (s)
        antiderivatives, each its ``breakpoints`` (m) and per-interval
        ``coefficients``, lowest degree first; None for an operator supplied
        without its frame tables.
    """
    if linear.beta0 is None or linear.beta1 is None:
        return None
    return {
        "frequency_origin": float(frequency_origin),
        "phase": _antiderivative(linear.beta0),
        "delay": _antiderivative(linear.beta1),
    }


def crystal_frame_record(linear: LinearOperator) -> dict[str, object] | None:
    r"""Return the persisted frame integral of a crystal run's linear operator.

    The crystal route removes :math:`\beta_1\omega z` through the origin of frequency
    and no :math:`\beta_0`, on a field and an envelope grid alike
    (:func:`solprop.translate.crystal.crystal_operator`), so its record has a zero
    phase and the frequency origin 0 on both (SEP 62 section 4.6).

    Parameters
    ----------
    linear : solprop.translate.linop.LinearOperator
        The crystal contract's linear operator.

    Returns
    -------
    dict or None
        As :func:`frame_record`; None for an operator supplied without its
        :math:`\beta_1` table.

    Examples
    --------
    The delay removed over 1 mm at 5 ns/m, rebuilt from the record:

    >>> import numpy as np
    >>> from solprop.coupling import reference_at
    >>> from solprop.translate.coupling import crystal_frame_record
    >>> from solprop.translate.crystal import crystal_operator
    >>> omega = np.array([0.0, 2e15])
    >>> linear = crystal_operator(
    ...     np.zeros((1, 2, 2)), np.array([[False, True]]), omega=omega,
    ...     active=omega > 0, beta1=5e-9, spectral_rate=np.zeros(2),
    ...     transverse_rate=np.zeros(1), evanescent_rate=1.0, z_max=1e-3, margin=0.0)
    >>> origin = {"phase": 0.0, "delay": 0.0, "calibrated": ["phase", "delay"]}
    >>> reference = reference_at({"carrier": 2e15, "origin": origin, "parent": None,
    ...     "frame": crystal_frame_record(linear)}, 1e-3)
    >>> round(reference.delay * 1e12, 9), reference.phase
    (5.0, 0.0)
    """
    if linear.beta1 is None:
        return None
    delay = _antiderivative(linear.beta1)
    n_intervals = len(cast("list[list[float]]", delay["coefficients"]))
    return {
        "frequency_origin": 0.0,
        "phase": {**delay, "coefficients": [[0.0]] * n_intervals},
        "delay": delay,
    }


def _antiderivative(values: PiecewiseChebyshev) -> dict[str, object]:
    """Return the edges and coefficients of a scalar table's antiderivative.

    - Returns: JSON-ready ``breakpoints`` (m) and per-interval ``coefficients``, lowest
      degree first, of the exact antiderivative vanishing at the first edge.
    """
    integral = values.integral()
    coefficients = np.real(integral.coefficients).reshape(integral.degrees.size, -1)
    return {
        "breakpoints": [float(one) for one in integral.breakpoints],
        "coefficients": coefficients.tolist(),
    }


def modal_plane_metric(problem: PropagationProblem, z: float) -> PlaneMetric:
    """Return the metric of a translated modal problem's coefficients at a plane.

    Parameters
    ----------
    problem : solprop.translate.problem.PropagationProblem
        The translated problem.
    z : float
        The plane's position, m.

    Returns
    -------
    solprop.coupling.PlaneMetric
        The optics-convention Gram ``conj(W)`` of a basis that declares one, with the
        channels and bins where the guide's table was evaluated, and the identity for
        true-power coefficients otherwise.
    """
    matrix = metric_at(problem.linear.modal_metric, z)
    if matrix is None:
        return PlaneMetric("identity")
    # Only a general guide's route has a Gram, and it always carries tables, on the fine
    # grid. Off them the Gram is filled with the identity.
    tables = problem.transform.modal_tables
    assert tables is not None
    covered = np.all(tables.valid, axis=0)[:, problem.grids.crop_index]
    # The state is internal-convention; a plane's samples are optics-convention, a
    # conjugation away, so the same quadratic form takes conj(W).
    return PlaneMetric("dense", matrix=np.conj(matrix), covered=covered)


def port_metric(
    problem: PropagationProblem,
    grid: TimeGrid,
    z: float,
    space: RadialGrid | FreeGrid | None = None,
) -> PlaneMetric:
    """Return the native metric of a translated problem's state at a plane.

    Parameters
    ----------
    problem : solprop.translate.problem.PropagationProblem
        The translated problem.
    grid : solprop.grid.TimeGrid
        Its temporal grid.
    z : float
        The plane's position, m.
    space : solprop.grid.RadialGrid, solprop.grid.FreeGrid or None, optional
        The transverse grid of a radial or Cartesian problem, which its metric needs;
        None for a modal one.

    Returns
    -------
    solprop.coupling.PlaneMetric
        The axial admittance of a spatial run's plane measure at ``z`` (SEP 34),
        the optics-convention Gram ``conj(W)`` of a modal basis that declares one,
        and the identity for true-power coefficients otherwise.
    """
    geometry = problem.transform.geometry
    if geometry is not None:
        flux = flux_of(problem.route)
        if flux is None:
            msg = "a spatial problem carries its plane measure"
            raise TranslationError(msg)
        admittance = axial_admittance(flux.at(z), grid.omega, slice(None))
        return PlaneMetric(
            "admittance",
            admittance=admittance,
            weights=geometry.spectral_weights,
            scale=0.5 * EPS0 * C,
            space=space,
        )
    return modal_plane_metric(problem, z)


def input_port(
    problem: PropagationProblem,
    grid: TimeGrid,
    *,
    route: PlaneKind,
    basis: PlaneBasis,
    frame: dict[str, object] | None,
    medium: SpatialMedium | None = None,
    reference: ModalReference | None = None,
    side: FluxSide | None = None,
    z: float | None = None,
    modes: Sequence[Mode] = (),
    guide: ModalGuide | None = None,
) -> InputPort:
    """Fill the input port of a translated problem's entrance.

    The models it admits: ``same_basis`` always; ``scalar_paraxial`` for an
    ordinary mode set whose scalar profiles exist (a capillary's HE1m modes, a
    step-index fibre's HE1m modes in the weak-guidance limit), with the core's index
    as the reference; ``vector_paraxial`` for a general guide whose E/H the port
    carries, with its core's index and its regions' contrast.

    Parameters
    ----------
    problem : solprop.translate.problem.PropagationProblem
        The translated problem; its launch position is the entrance.
    grid : solprop.grid.TimeGrid
        Its temporal grid.
    route : {'modal', 'general_modal', 'radial', 'cartesian', 'planar'}
        The receiving representation.
    basis : solprop.coupling.PlaneBasis
        The receiving basis and its identity, as the driver computes it from the
        run's record.
    frame : dict or None
        :func:`frame_record` of the problem; None leaves the entrance frame
        uncalibrated.
    medium : solprop.spatial.SpatialMedium or None, optional
        The bulk medium of a spatial route, for the reference index.
    reference : solprop.translate.modal_tables.ModalReference or None, optional
        The E/H reference of a general guide that does not move
        (:meth:`solprop.translate.general.GeneralModalRoute.reference`), sampled
        into the port; ``None`` for any other run, a moving guide's included.
    side : {'before', 'after'} or None, optional
        Side of a declared jump at the entrance.
    z : float or None, optional
        An interior entrance, m, inside the problem's span; None is its launch
        position.
    modes : sequence of solprop.modes.protocol.Mode, optional
        An ordinary modal run's modes, for their scalar profiles.
    guide : solprop.modes.guide.ModalGuide or None, optional
        A general modal run's guide, for its core index and contrast.

    Returns
    -------
    solprop.coupling.InputPort
        The port and the models it admits.
    """
    z = float(problem.initial.z) if z is None else float(z)
    record: dict[str, object] = {
        "origin": PlaneReference().record(),
        "frame": frame,
    }
    entrance = reference_at(record, z)
    index = None
    if medium is not None:
        live = grid.omega > 0
        values = np.zeros(grid.n_omega)
        values[live] = np.real(medium.index(grid.omega[live], z))
        index = values
    models: tuple[str, ...] = ("same_basis",)
    profiles = contrast = frequency = None
    if reference is not None and guide is not None:
        index, contrast = guide_contrast(guide, grid)
        frequency = step_index_frequency(guide, grid, z)
        models = ("same_basis", "vector_paraxial")
    if route == "modal" and modes:
        try:
            profiles = ScalarModeBasis.from_modes(modes, grid, z)
        except CouplingError:
            # A family with angular structure has no scalar profiles; the port then
            # admits only the identity model, and couple names why.
            profiles = None
        if profiles is not None:
            index = np.asarray(profiles.core_index)
            models = ("same_basis", "scalar_paraxial")
            if profiles.family == "step_index":
                contrast = _scalar_contrast(profiles, index)
    shape = cast("tuple[int, int, int]", tuple(int(one) for one in problem.shape))
    # A general guide's channels may each cover part of the band (SEP 55); the port
    # solves a launch on the channels present at each bin.
    channel_mask = None
    match problem.route:
        case GeneralRoute(channel_mask=mask) if not np.all(mask == mask[0]):
            channel_mask = mask
        case _:
            pass
    return InputPort(
        route,
        grid,
        basis,
        shape,
        PlaneGeometry(z, side),
        entrance,
        port_metric(problem, grid, z, basis.space),
        index,
        reference,
        models,
        profiles,
        contrast,
        frequency,
        channel_mask,
    )


def _scalar_contrast(profiles: ScalarModeBasis, index: np.ndarray) -> np.ndarray:
    """Return a step-index profile set's weak-guidance contrast at each bin.

    - Returns: ``max |n^2 - n_ref^2| / (2 n_ref^2)`` over core and cladding, zero where
      the reference index is zero, shape ``(n_omega,)``.
    """
    live = index > 0
    contrast = np.zeros(index.shape)
    for values in (profiles.core_index, profiles.cladding_index):
        values = cast("np.ndarray", values)
        contrast[live] = np.maximum(
            contrast[live],
            np.abs(values[live] ** 2 - index[live] ** 2) / (2.0 * index[live] ** 2),
        )
    return contrast


def step_index_frequency(
    guide: ModalGuide, grid: TimeGrid, z: float
) -> Float[np.ndarray, " n_omega"] | None:
    r"""Return a step-index guide's normalised frequency at its entrance, per bin.

    :math:`V = (\omega/c)\,a(z)\sqrt{n_{\rm co}^2 - n_{\rm cl}^2}`, with the core
    radius at the entrance and the real parts of the core's and the cladding's
    declared laws, is what the recorded vector envelope's range
    (:data:`solprop.coupling.envelopes.VECTOR_STEP_INDEX_ENVELOPE`) is stated in.

    Parameters
    ----------
    guide : solprop.modes.guide.ModalGuide
        The guide.
    grid : solprop.grid.TimeGrid
        The run's grid.
    z : float
        The entrance, m.

    Returns
    -------
    numpy.ndarray or None
        V at each bin, shape ``(n_omega,)``, zero off the active positive band;
        None for a guide whose provider is not a
        :class:`~solprop.modes.stepindex_vector.StepIndexProvider`.
    """
    provider = guide.field_provider
    if not isinstance(provider, StepIndexProvider):
        return None
    live = grid.active_mask & (grid.omega > 0)
    omega = grid.omega[live]
    radius = float(provider.modes[0].core_radius(np.asarray([z]))[0])
    core, cladding = (
        np.real(np.asarray(region.material.permittivity(omega)))
        for region in provider.regions
    )
    frequency = np.zeros(grid.n_omega)
    frequency[live] = omega / C * radius * np.sqrt(np.maximum(core - cladding, 0.0))
    return frequency


def guide_contrast(guide: ModalGuide, grid: TimeGrid) -> tuple[np.ndarray, np.ndarray]:
    r"""Return a general guide's core index and weak-guidance contrast at each bin.

    The core is the region on the axis, whose real phase index is the reference
    :math:`n_{\rm ref}`; the contrast is
    :math:`\Delta = \max|n^2 - n_{\rm ref}^2|/(2n_{\rm ref}^2)` over every region's
    law and, for a radial-law provider, over its core profile sampled at 33 radii
    (SEP 31, section 4.3).

    Parameters
    ----------
    guide : solprop.modes.guide.ModalGuide
        The guide.
    grid : solprop.grid.TimeGrid
        The run's grid.

    Returns
    -------
    tuple of numpy.ndarray
        The reference index and the contrast, each shape ``(n_omega,)``, zero off
        the active positive band.
    """
    live = grid.active_mask & (grid.omega > 0)
    omega = grid.omega[live]
    index = np.zeros(grid.n_omega)
    index[live] = np.real(np.sqrt(guide.regions[0].material.permittivity(omega)))
    squares = [
        np.real(np.asarray(region.material.permittivity(omega)))
        for region in guide.regions
    ]
    radial = getattr(guide.field_provider, "permittivity", None)
    if isinstance(radial, RadialPermittivity):
        # One evaluation of the core's law over the band, not one per bin: on a
        # measured material that was 64 s of a 248 s build at 3 920 active bins.
        profile = np.real(radial_profile(radial, omega, np.linspace(0.0, 1.0, 33)))
        squares.extend([profile.min(axis=1), profile.max(axis=1)])
    reference = index[live] ** 2
    contrast = np.zeros(grid.n_omega)
    contrast[live] = np.max(
        [np.abs(one - reference) / (2.0 * reference) for one in squares], axis=0
    )
    return index, contrast
