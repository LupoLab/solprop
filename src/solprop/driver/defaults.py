# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The route defaults: one table, and the pure functions that resolve a default.

Each interface (``prop_gnlse``, ``prop_capillary``, ``prop_waveguide``, ``prop_free`` on
a radial or a Cartesian grid, and ``prop_planar``, and their ``Simulation.from_*``
constructors, with the crystal route of SEP 8) steps with its own integrator and
tolerances, carries its own noise and applies the temporal collar in its own scheme,
each qualified separately (SEP 37, SEP 21). :data:`ROUTE_DEFAULTS` holds those choices
as one frozen :class:`RouteDefaults` row per route (:func:`route_row` picks a run's row,
:func:`route_defaults` reads it), so that the constructors, the metadata a front end
reads (SEP 41) and the tests cannot disagree. :func:`default_rtol`,
:func:`default_controller`, :func:`default_integrator`, :func:`default_scheme`,
:func:`default_step` and :func:`resolve_noise` resolve each default once, when the
settings are built, and the choice is recorded
(:class:`solprop.output.records.NoiseResolution` for the noise,
:class:`solprop.output.records.DefaultsResolution` for the rest;
:func:`describe_default` words it), so a run that took a default says so in its
summary and its record. The guide's table of the defaults is
``docs/guide/numerics/choosing-a-stepper.md``.
"""

import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal, cast

from solprop.exceptions import DriverError, SolpropWarning
from solprop.output.records import NoiseResolution
from solprop.stepper.controller import PIController
from solprop.stepper.multistep import Multistep
from solprop.stepper.runge_kutta import RungeKutta
from solprop.translate.masks import AbsorberScheme

__all__ = [
    "CAPILLARY_RTOL",
    "CRYSTAL_NOISE",
    "DEFAULT_ATOL",
    "DEFAULT_RTOL",
    "FREE_ATOL",
    "FREE_NOISE",
    "FREE_RTOL",
    "INTERIOR_LAUNCH_NOISE",
    "PLANAR_NOISE",
    "ROUTE_DEFAULTS",
    "SLAB_NOISE",
    "SPATIAL_ATOL",
    "SPATIAL_RTOL",
    "STEP_FRACTIONS",
    "TDSE_NOISE",
    "WAVEGUIDE_ATOL",
    "WAVEGUIDE_RTOL",
    "NoiseModel",
    "NoisePolicy",
    "RouteDefaults",
    "RouteName",
    "default_controller",
    "default_integrator",
    "default_rtol",
    "default_scheme",
    "default_step",
    "describe_default",
    "resolve_noise",
    "route_defaults",
    "route_row",
]

DEFAULT_RTOL = 1e-7
"""Relative tolerance a GNLSE run asks for unless told otherwise.

Set by SEP 37's convergence protocol on the supercontinuum of Dudley, Genty and Coen
(the benchmark suite's ``gnlse_raman_shock``): the loosest of three levels a decade
apart at which the ensemble-mean spectrum stays within 0.5 dB above -40 dB of its peak
and the coherence within 0.02, over paired seeds, with the default ``RungeKutta()``.
A noiseless soliton-recurrence study asks for its own, tighter value.
"""

DEFAULT_ATOL = 1e-14
"""Absolute tolerance, in the square root of watts, of the same default."""

CAPILLARY_RTOL = 1e-6
"""Relative tolerance a capillary run asks for unless told otherwise.

The default of :meth:`~solprop.driver.simulation.Simulation.from_capillary` and
:func:`~solprop.driver.interface.prop_capillary` with their default ``Multistep()``.
SEP 37's convergence protocol on the benchmark suite's ``rdw`` case passes it, and a
noisy comb-to-continuum check needs it with this integrator (``1e-5`` fails the
coherence budget there). It is a starting point, not a guarantee: a production run
should calibrate it (``docs/dev/stepper.md`` section 3).
"""

WAVEGUIDE_RTOL = 1e-5
"""Relative tolerance a modal waveguide run asks for unless told otherwise.

The default of :meth:`~solprop.driver.simulation.Simulation.from_waveguide` and
:func:`~solprop.driver.interface.prop_waveguide` with their default ``RungeKutta()``,
set by SEP 37's convergence protocol on the benchmark suite's ``grin_nonlinear``
window. A starting point, not a guarantee: a production run should calibrate it.
"""

WAVEGUIDE_ATOL = 1e-10
"""Absolute tolerance of a capillary or modal waveguide run, in sqrt(W).

The companion of :data:`CAPILLARY_RTOL` and :data:`WAVEGUIDE_RTOL`. It was never
binding in SEP 37's measurements.
"""

SPATIAL_RTOL = 1e-5
"""Relative tolerance of the controller a radial or planar run takes by default.

Set by SEP 37's convergence protocol on the benchmark suite's ``radial_filament_256``
and ``planar`` cases. It applies only where the caller's
:class:`~solprop.driver.settings.SimulationSettings` gives no controller.
"""

SPATIAL_ATOL = 0.0
"""Absolute tolerance of the same default controller: none, as the suite runs it."""

FREE_RTOL = 1e-4
"""Relative tolerance of the controller a Cartesian or line run takes by default.

With the default ``RungeKutta()`` (SEP 37): the Adams history's memory rules the
multistep method out for a large transverse state. On a self-focusing Kerr beam the
spectrum stays within 0.002 dB of a tight reference even at 1e-3; 1e-4 cuts the field
error by 2.5 times for a sixth more steps. Applies only where the caller's
:class:`~solprop.driver.settings.SimulationSettings` gives no controller.
"""

FREE_ATOL = 0.0
"""Absolute tolerance of the same default controller."""


PLANAR_NOISE = "the hybrid planar grid carries no noise: no photon measure is declared"
"""Why a planar run carries no noise (SEP 37)."""

SLAB_NOISE = (
    "a slab mode set carries no noise: no photon measure is declared for its "
    "amplitudes per unit width"
)
"""Why a waveguide run of slab modes carries no noise, as the planar grid does not.

A slab amplitude is in sqrt(W/m), and the one-photon draw is defined per mode in
sqrt(W); one photon per metre of width is a convention no derivation has fixed for
these modes (the line grid declares its own), so a default resolves to none and an
explicit model is refused.
"""

FREE_NOISE = (
    "a Cartesian or line run carries no noise by default: it is slow, and rarely about "
    "noise sensitivity"
)
"""Why a default resolves to no noise on the free-space interface (SEP 37)."""

TDSE_NOISE = (
    "a TDSE run carries no noise by default: it is expensive, rarely repeated as an "
    "ensemble, and its checks are coherent"
)
"""Why a default resolves to no noise beside the TDSE response (SEP 37)."""

INTERIOR_LAUNCH_NOISE = (
    "an interior launch takes its spectrum as given, which may already carry a draw"
)
"""Why a default noise is dropped at an interior launch (SEP 37)."""

CRYSTAL_NOISE = (
    "SEP 8 refuses noise in a crystal; optical parametric generation from vacuum "
    "is #954"
)
"""Why a crystal run carries no noise and refuses a model (SEP 8 section 5.5, Q6)."""


def _no_tolerance(route: str) -> str:
    """Return why a row holds no tolerance: none is qualified for its route yet.

    The crystal route's is open until SEP 8's Q9 is measured.
    """
    reason = " (SEP 8 Q9)" if route == "crystal" else ""
    return f"the {route} route has no qualified tolerance yet{reason}"


NoiseModel = Literal["input", "modified"]
"""Which shot-noise model a run carries; ``None`` carries none.

The two models are described in ``docs/guide/media/noise.md``.
"""

RouteName = Literal[
    "gnlse",
    "capillary",
    "capillary tdse",
    "waveguide",
    "waveguide slab",
    "radial",
    "radial guide",
    "free",
    "free guide",
    "planar",
    "crystal",
]
"""A row of :data:`ROUTE_DEFAULTS`.

The six interfaces, with two variants whose noise differs: a capillary beside the TDSE
response, and a waveguide of slab modes. The Cartesian and line grids share ``free``.
A free-space medium with a transverse index profile (SEP 57) takes its grid's
``guide`` row: ``RungeKutta()`` on every grid, because a phase plane is a jump that an
Adams history cannot be carried across.
``crystal`` is the quadratic crystal route of SEP 8, on any of its transverse grids.
"""

NoisePolicy = Literal["input", "quiet", "unmeasured"]
"""What a route's ``noise="default"`` does.

``"input"`` draws the one-photon-per-mode seed. ``"quiet"`` takes none by default, for
the row's reason, and accepts an explicit model. ``"unmeasured"`` takes none and refuses
an explicit model, because no photon measure is declared for the representation.
"""


@dataclass(frozen=True)
class RouteDefaults:
    """One route's defaults: how it steps, what noise it carries, how its collar acts.

    Attributes
    ----------
    integrator : {'Multistep', 'RungeKutta'}
        The method a run steps with when none is named.
    rtol : float or None
        The relative tolerance; ``None`` where none is qualified for the route, which
        then takes no default controller (:func:`default_controller`).
    atol : float or None
        The absolute tolerance, in the route's field unit; ``None`` beside a ``None``
        `rtol`.
    noise : {'input', 'quiet', 'unmeasured'}
        What ``noise="default"`` resolves to (:data:`NoisePolicy`).
    noise_reason : str or None
        Why the default carries no noise; ``None`` where it carries the input noise.
    absorber_scheme : {'nonlinear', 'split_step'}
        How the temporal collar is applied when no scheme is named and planes are not
        interpolated; an interpolated run takes ``"nonlinear"`` (SEP 21).

    Examples
    --------
    >>> from solprop.driver.defaults import ROUTE_DEFAULTS
    >>> ROUTE_DEFAULTS["capillary"].integrator, ROUTE_DEFAULTS["capillary"].rtol
    ('Multistep', 1e-06)
    """

    integrator: Literal["Multistep", "RungeKutta"]
    rtol: float | None
    atol: float | None
    noise: NoisePolicy
    noise_reason: str | None
    absorber_scheme: AbsorberScheme


ROUTE_DEFAULTS: Mapping[str, RouteDefaults] = MappingProxyType(
    {
        "gnlse": RouteDefaults(
            "RungeKutta", DEFAULT_RTOL, DEFAULT_ATOL, "input", None, "nonlinear"
        ),
        "capillary": RouteDefaults(
            "Multistep", CAPILLARY_RTOL, WAVEGUIDE_ATOL, "input", None, "nonlinear"
        ),
        "capillary tdse": RouteDefaults(
            "Multistep",
            CAPILLARY_RTOL,
            WAVEGUIDE_ATOL,
            "quiet",
            TDSE_NOISE,
            "nonlinear",
        ),
        "waveguide": RouteDefaults(
            "RungeKutta", WAVEGUIDE_RTOL, WAVEGUIDE_ATOL, "input", None, "nonlinear"
        ),
        "waveguide slab": RouteDefaults(
            "RungeKutta",
            WAVEGUIDE_RTOL,
            WAVEGUIDE_ATOL,
            "unmeasured",
            SLAB_NOISE,
            "nonlinear",
        ),
        "radial": RouteDefaults(
            "Multistep", SPATIAL_RTOL, SPATIAL_ATOL, "input", None, "split_step"
        ),
        "radial guide": RouteDefaults(
            "RungeKutta", SPATIAL_RTOL, SPATIAL_ATOL, "input", None, "split_step"
        ),
        "free": RouteDefaults(
            "RungeKutta", FREE_RTOL, FREE_ATOL, "quiet", FREE_NOISE, "split_step"
        ),
        "free guide": RouteDefaults(
            "RungeKutta", FREE_RTOL, FREE_ATOL, "quiet", FREE_NOISE, "split_step"
        ),
        "planar": RouteDefaults(
            "Multistep",
            SPATIAL_RTOL,
            SPATIAL_ATOL,
            "unmeasured",
            PLANAR_NOISE,
            "split_step",
        ),
        "crystal": RouteDefaults(
            "RungeKutta", None, None, "unmeasured", CRYSTAL_NOISE, "split_step"
        ),
    }
)
"""The defaults of every route, keyed by :data:`RouteName`.

The binary64 tolerances and integrators were qualified per route by SEP 37's convergence
protocol and are deliberately not aligned (SEP 41, Q3); the collar schemes are SEP 21's.
The crystal route (SEP 8) has no qualified tolerance: SEP 37's protocol has not been run
on it and its weak-band error control is open (SEP 8 Q9), so its row holds none and a
crystal run states its controller. It steps with the Runge-Kutta march (the multistep
integrator is refused on that route), applies its temporal collar as a split step, and
refuses noise (SEP 8 section 5.5, Q6).
"""


STEP_FRACTIONS: Mapping[str, tuple[float, str]] = MappingProxyType(
    {
        "dz_max": (0.5, "half the length"),
        "dz_init": (1e-4, "a ten-thousandth of the length"),
    }
)
"""The step lengths a run takes when none is given, as fractions of its length.

Relative, so that the first step and the cap scale with the guide; each with its rule in
words. The same on every route: the keyword routes (``from_gnlse``, ``from_capillary``
and ``from_waveguide``) apply them to `length`, and a
:class:`~solprop.driver.settings.SimulationSettings` that leaves a step ``None`` takes
it from ``grid.length`` when a simulation adopts it.
"""


def route_defaults(route: str) -> RouteDefaults:
    """Return a route's row of :data:`ROUTE_DEFAULTS`.

    Parameters
    ----------
    route : str
        A :data:`RouteName`.

    Returns
    -------
    RouteDefaults
        The row.

    Raises
    ------
    DriverError
        If `route` is not a row of the table.

    Examples
    --------
    >>> from solprop.driver.defaults import route_defaults
    >>> route_defaults("free").noise_reason.startswith("a Cartesian or line run")
    True
    """
    try:
        return ROUTE_DEFAULTS[route]
    except KeyError:
        routes = sorted(ROUTE_DEFAULTS)
        msg = f"no route defaults for {route!r}; the routes are {routes}"
        raise DriverError(msg) from None


def _qualified(route: str) -> tuple[float, float]:
    """Return a route's default tolerances, refusing a route that has none.

    - Returns: the relative and the absolute tolerance.
    - Raises: :class:`~solprop.exceptions.DriverError` naming the controller the
      caller must state, for a row that holds no tolerance (the crystal route's),
      naming the route.
    """
    row = route_defaults(route)
    if row.rtol is None or row.atol is None:
        msg = (
            f"{_no_tolerance(route)}: give "
            "SimulationSettings(controller=PIController(rtol=..., atol=...))"
        )
        raise DriverError(msg, parameter="controller")
    return row.rtol, row.atol


def default_rtol(route: str) -> float:
    """Return a route's default relative tolerance.

    Parameters
    ----------
    route : str
        A :data:`RouteName`.

    Returns
    -------
    float
        The default relative tolerance.

    Raises
    ------
    DriverError
        If the route has no qualified tolerance (``"crystal"``, SEP 8 Q9).

    Examples
    --------
    >>> from solprop.driver.defaults import default_rtol
    >>> [default_rtol(route) for route in ("gnlse", "capillary", "free")]
    [1e-07, 1e-06, 0.0001]
    """
    return _qualified(route)[0]


def default_controller(route: str) -> PIController:
    """Return the step controller a route takes when given no tolerances.

    Parameters
    ----------
    route : str
        A :data:`RouteName`.

    Returns
    -------
    solprop.stepper.controller.PIController
        :func:`default_rtol` and the route's ``atol``, at the controller's own gains.

    Raises
    ------
    DriverError
        If the route has no qualified tolerance (``"crystal"``, SEP 8 Q9): its run
        states a controller, so a routed settings object that leaves it ``None`` is
        refused where it is resolved.

    Examples
    --------
    >>> from solprop.driver.defaults import default_controller
    >>> controller = default_controller("radial")
    >>> controller.rtol, controller.atol
    (1e-05, 0.0)
    """
    rtol, atol = _qualified(route)
    return PIController(rtol=rtol, atol=atol)


def default_integrator(route: str | None) -> Multistep | RungeKutta:
    """Return the integrator a route steps with when none is named.

    Parameters
    ----------
    route : str or None
        A :data:`RouteName`, or ``None`` for settings built by hand, which step with
        ``Multistep()``.

    Returns
    -------
    Multistep or RungeKutta
        A new instance, at the method's own defaults.

    Examples
    --------
    >>> from solprop.driver.defaults import default_integrator
    >>> type(default_integrator("gnlse")).__name__
    'RungeKutta'
    >>> type(default_integrator("capillary")).__name__
    'Multistep'
    >>> type(default_integrator(None)).__name__
    'Multistep'
    """
    name = "Multistep" if route is None else route_defaults(route).integrator
    return RungeKutta() if name == "RungeKutta" else Multistep()


def default_scheme(route: str | None, *, interpolate_planes: bool) -> AbsorberScheme:
    """Return how a route applies its temporal collar when no scheme is named.

    Parameters
    ----------
    route : str or None
        A :data:`RouteName`, or ``None`` for settings built by hand, which take
        ``"nonlinear"``.
    interpolate_planes : bool
        Whether planes are interpolated inside accepted steps, which the split step
        cannot serve: such a run takes ``"nonlinear"`` (SEP 21).

    Returns
    -------
    {'nonlinear', 'split_step'}
        The scheme.

    Examples
    --------
    >>> from solprop.driver.defaults import default_scheme
    >>> default_scheme("radial", interpolate_planes=False)
    'split_step'
    >>> default_scheme("radial", interpolate_planes=True)
    'nonlinear'
    """
    if route is None or interpolate_planes:
        return "nonlinear"
    return route_defaults(route).absorber_scheme


def resolve_noise(
    route: str, noise: str | None, seed: int | None
) -> tuple[NoiseModel | None, NoiseResolution]:
    """Resolve a constructor's ``noise`` keyword into the model a run carries (SEP 37).

    ``"default"`` follows the route's :data:`NoisePolicy`: the input noise, or none for
    the row's reason. A seed beside a default that resolves to none is
    refused rather than silently dropped, and so is a seed beside ``noise=None``. An
    explicit model is refused where the route is ``"unmeasured"`` and warned on beside
    the TDSE response; any other value is passed through, and an unknown one is refused
    where it is drawn.

    Parameters
    ----------
    route : str
        A :data:`RouteName`.
    noise : {'default', None, 'input', 'modified'}
        The keyword as given.
    seed : int or None
        The keyword ``seed`` as given.

    Returns
    -------
    tuple
        The model to draw, or ``None``, and the record of how it was chosen.

    Warns
    -----
    SolpropWarning
        When a TDSE run asks for a noise model explicitly.

    Raises
    ------
    DriverError
        If a seed is given and the run resolves to no noise, or a model is asked for
        on a route with no photon measure.

    Examples
    --------
    >>> from solprop.driver.defaults import resolve_noise
    >>> resolve_noise("capillary", "default", None)
    ('input', NoiseResolution(requested='default', resolved='input', reason=None))
    >>> resolve_noise("free", "default", None)[1].reason[:20]
    'a Cartesian or line '
    """
    row = route_defaults(route)
    if row.noise == "unmeasured" and noise not in ("default", None):
        msg = f"noise={noise!r}: {row.noise_reason}; pass noise=None"
        raise DriverError(msg, parameter="noise")
    if noise == "default":
        fallback = row.noise_reason
        if fallback is not None:
            if seed is not None:
                msg = (
                    f"a noise seed was given, but this run takes no noise by default "
                    f"({fallback}): pass a noise model with the seed, or drop the seed"
                )
                raise DriverError(
                    msg, parameter=("seed", "noise"), rule="seed-needs-noise"
                )
            return None, NoiseResolution("default", None, fallback)
        return "input", NoiseResolution("default", "input")
    if noise is None and seed is not None:
        msg = "a noise seed requires a noise model"
        raise DriverError(msg, parameter=("seed", "noise"), rule="seed-needs-noise")
    if route == "capillary tdse" and noise is not None:
        msg = (
            f"noise={noise!r} beside the TDSE response: the atomic source is expensive "
            "and a TDSE run is rarely repeated as a noise ensemble; pass noise=None "
            "unless the noise is what this run is about"
        )
        warnings.warn(SolpropWarning(msg, parameter="noise"), stacklevel=4)
    # An unknown model passes through to be refused where it is drawn.
    return cast("NoiseModel | None", noise), NoiseResolution(noise, noise)


def default_step(keyword: Literal["dz_max", "dz_init"], length: float) -> float:
    """Return a run's default step length.

    Parameters
    ----------
    keyword : {'dz_max', 'dz_init'}
        Which step: the cap or the first.
    length : float
        The guide's length, m.

    Returns
    -------
    float
        The step, m: :data:`STEP_FRACTIONS` of `length`.

    Examples
    --------
    >>> from solprop.driver.defaults import default_step
    >>> default_step("dz_max", 0.4), default_step("dz_init", 1.0)
    (0.2, 0.0001)
    """
    return STEP_FRACTIONS[keyword][0] * length


def route_row(route: str, *, tdse: bool = False, slab: bool = False) -> RouteName:
    """Return the row of :data:`ROUTE_DEFAULTS` a route's run reads.

    Parameters
    ----------
    route : str
        The route: a :data:`RouteName` without its variant.
    tdse : bool, optional
        Whether a capillary run carries the TDSE response.
    slab : bool, optional
        Whether the mode set is a slab set, which carries no noise.

    Returns
    -------
    str
        ``"waveguide slab"`` for a slab set, ``"capillary tdse"`` beside a TDSE
        response, and `route` otherwise.

    Examples
    --------
    >>> from solprop.driver.defaults import route_row
    >>> route_row("capillary", tdse=True), route_row("waveguide", slab=True)
    ('capillary tdse', 'waveguide slab')
    """
    if slab:
        return "waveguide slab"
    if tdse:
        return "capillary tdse"
    return cast("RouteName", route)


def describe_default(
    row: str,
    keyword: Literal["rtol", "integrator", "noise", "dz_max", "dz_init"],
    length: float | None = None,
) -> tuple[object, str]:
    """Return what a route takes for a keyword it is not given, and the rule in words.

    What a front end shows beside an unset keyword (SEP 41): the same table the
    constructors resolve from.

    Parameters
    ----------
    row : str
        A :data:`RouteName` (:func:`route_row`).
    keyword : {'rtol', 'integrator', 'noise', 'dz_max', 'dz_init'}
        The keyword.
    length : float or None, optional
        The guide's length, m, which a step default is a fraction of; ``None`` when
        it is not known, and the step's value is then ``None``.

    Returns
    -------
    tuple
        The value (a tolerance, an integrator, a noise model or ``None``, or a step in
        m) and its rule. A route with no qualified tolerance answers ``None`` for
        ``"rtol"``, with the reason.

    Examples
    --------
    >>> from solprop.driver.defaults import describe_default
    >>> describe_default("capillary", "rtol")
    (1e-06, "the capillary route's default (solprop.driver.defaults.ROUTE_DEFAULTS)")
    >>> describe_default("crystal", "rtol")
    (None, 'no default: the crystal route has no qualified tolerance yet (SEP 8 Q9)')
    >>> describe_default("gnlse", "dz_max", 0.4)
    (0.2, 'half the length')
    """
    if keyword == "rtol":
        if route_defaults(row).rtol is None:
            return None, f"no default: {_no_tolerance(row)}"
        rule = f"the {row} route's default (solprop.driver.defaults.ROUTE_DEFAULTS)"
        return default_rtol(row), rule
    if keyword == "integrator":
        return default_integrator(row), f"the {row} route's default"
    if keyword == "noise":
        model, resolution = resolve_noise(row, "default", None)
        per = "transverse column" if row in ("radial", "free", "planar") else "mode"
        return model, resolution.reason or f"one photon per {per} on the input"
    fraction, rule = STEP_FRACTIONS[keyword]
    return (None if length is None else fraction * length), rule
