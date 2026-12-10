# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Build declared cases after the worker has configured its scientific runtimes.

Each case is the interface call a user would write: no tolerance or integrator is
passed where the interface has a default (SEP 37), and every noisy launch fixes
:data:`~benchmarks.registry.SEED`. No gallery or test module executes here, and
no warning filter hides model warnings.
"""

from __future__ import annotations

import dataclasses
import os
from typing import TYPE_CHECKING, Any

from benchmarks.records import Record, SuiteError
from benchmarks.registry import CASES, SEED

__all__ = [
    "build",
    "capillary",
    "gnlse",
    "integrator",
    "kerr",
    "soliton",
    "spatial",
    "spatial_grids",
    "window",
]

if TYPE_CHECKING:
    from solprop.driver import Simulation, SimulationSettings
    from solprop.grid import EnvelopeGrid, FieldGrid, FreeGrid, LineGrid, RadialGrid
    from solprop.stepper import Multistep, RungeKutta


NODE_BUDGET = "SOLPROP_BENCH_NODE_BUDGET"
"""A node budget in bytes for every case's sources, to measure the node chunk (#361).

Set in one arm of ``benchmarks ab`` (``--candidate-env``), it compares two chunks with
one build. Unset, each case keeps its translation's default.
"""


def _node_budget() -> int | None:
    """Return the node budget :data:`NODE_BUDGET` asks for, if any.

    Returns
    -------
    int or None
        Bytes, or ``None`` when the variable is unset.

    Raises
    ------
    SuiteError
        When the variable is not a positive integer.
    """
    value = os.environ.get(NODE_BUDGET, "").strip()
    if not value:
        return None
    if not value.isdigit() or int(value) <= 0:
        raise SuiteError(
            f"{NODE_BUDGET} must be a positive number of bytes, got {value!r}"
        )
    return int(value)


def integrator(stepper: str) -> Multistep | RungeKutta | None:
    """Return the integrator a stepper override names; ``None`` keeps the default."""
    from solprop.stepper import Multistep, RungeKutta  # noqa: PLC0415

    return {
        "default": None,
        "multistep": Multistep(),
        "multistep-interaction": Multistep(formulation="interaction"),
        "rk": RungeKutta(),
    }[stepper]


def variant(configuration: Record) -> Record:
    """Return the keywords that turn a case into its backend, noise and grid.

    A run asked for ``noise="none"`` is noiseless: no seed and no noise model, so that
    a cross-backend A/B compares one workload. ``fft_size="pow2"`` rebuilds the case's
    time grid at the next power of two; the transverse grids are kept, as their sizes
    set the physics.
    """
    noiseless = configuration.get("noise") == "none"
    fft_size = configuration.get("fft_size") or "case"
    if fft_size not in ("case", "pow2"):
        raise SuiteError(f"unknown fft_size {fft_size}")
    return {
        "noiseless": noiseless,
        "fft_size": fft_size,
        "backend": configuration["backend"],
    }


def _launch(options: Record) -> dict[str, Any]:
    """Return the noise and seed keywords of a noisy case under `options`."""
    if options["noiseless"]:
        return {"noise": None, "seed": None}
    return {"seed": SEED}


def _limits(
    options: Record,
    length: float,
    wavelength: float,
    limits: tuple[float, float],
    trange: float,
    *,
    envelope: bool = False,
) -> dict[str, Any]:
    """Return the grid keywords: the interface's own, or a power-of-two grid."""
    if options["fft_size"] == "case":
        return {"wavelength_limits": limits, "trange": trange}
    from solprop.grid import EnvelopeGrid, FieldGrid  # noqa: PLC0415

    kind = EnvelopeGrid if envelope else FieldGrid
    return {
        "grid": kind.from_limits(length, wavelength, limits, trange, fft_size="pow2")
    }


def capillary(name: str, options: Record | None = None) -> Simulation:
    """Build a capillary case on its resolved or mode-averaged route.

    A ``_averaged`` case asks the interface for ``mode_average=True``, as a user
    would: one mode carried as a uniform disc of its effective area, with the
    interface's own statistics.
    """
    from solprop.driver import Simulation  # noqa: PLC0415 - worker-only imports

    options = options or variant({"backend": "native"})

    averaged = name.endswith("_averaged")
    if name.startswith("rdw") or name == "he_rdw_averaged":
        return Simulation.from_capillary(
            125e-6,
            1.5,
            "He",
            (0.8, 0.0),
            wavelength=800e-9,
            fwhm=7.5e-15,
            energy=275e-6,
            modes=4 if name == "rdw" else 1,
            mode_average=averaged,
            backend=options["backend"],
            **_limits(options, 1.5, 800e-9, (90e-9, 4e-6), 400e-15),
            **_launch(options),
        )
    if name == "ctc":
        return Simulation.from_capillary(
            16e-6,
            0.13,
            "H2",
            40.0,
            wavelength=515e-9,
            fwhm=400e-15,
            energy=10e-6,
            modes=3,
            loss_scale=0.0,
            backend=options["backend"],
            **_limits(options, 0.13, 515e-9, (220e-9, 4e-6), 2e-12),
            **_launch(options),
        )
    if name in ("ctc_reduced", "ctc_reduced_two_mode"):
        # The reduced case of the comb-to-continuum tests: the fundamental alone on a
        # 2 ps window, five times the pulse, so that the launch stays clear of the
        # temporal collar (a 1 ps window clipped it and seeded the Raman cascade).
        return Simulation.from_capillary(
            16e-6,
            0.1,
            "H2",
            40.0,
            wavelength=515e-9,
            fwhm=400e-15,
            energy=10e-6,
            modes=1 if name == "ctc_reduced" else 2,
            raman=True,
            temperature=294.0,
            backend=options["backend"],
            **_limits(options, 0.1, 515e-9, (250e-9, 2e-6), 2e-12),
            **_launch(options),
        )
    if name.startswith("argon_blueshift"):
        return Simulation.from_capillary(
            13e-6,
            0.2,
            "Ar",
            1.7,
            wavelength=800e-9,
            fwhm=30e-15,
            energy=3e-6,
            loss_scale=0.0,
            modes=1,
            envelope=name == "argon_blueshift_envelope",
            mode_average=averaged,
            backend=options["backend"],
            **_limits(
                options,
                0.2,
                800e-9,
                (160e-9, 4e-6),
                400e-15,
                envelope=name == "argon_blueshift_envelope",
            ),
            **_launch(options),
        )
    if name == "h2_raman_averaged":
        return Simulation.from_capillary(
            20e-6,
            0.4,
            "H2",
            10.0,
            wavelength=1030e-9,
            fwhm=40e-15,
            energy=3e-6,
            loss_scale=0.0,
            plasma=False,
            modes=1,
            mode_average=True,
            backend=options["backend"],
            **_limits(options, 0.4, 1030e-9, (200e-9, 4e-6), 800e-15),
            **_launch(options),
        )
    if name in ("h2_raman_6ps", "h2_raman_6ps_averaged"):
        return Simulation.from_capillary(
            20e-6,
            2.0,
            "H2",
            5.0,
            wavelength=1030e-9,
            fwhm=40e-15,
            energy=4e-6,
            loss_scale=0.0,
            plasma=False,
            raman=True,
            modes=1,
            mode_average=averaged,
            backend=options["backend"],
            **_limits(options, 2.0, 1030e-9, (400e-9, 4e-6), 6e-12),
            **_launch(options),
        )
    raise SuiteError(f"capillary builder not implemented for {name}")


SOLITON_BETA2, SOLITON_GAMMA, SOLITON_WIDTH = -11.83e-27, 0.11, 100e-15
"""``gnlse_soliton``'s dispersion (s^2/m), nonlinearity (1/W/m) and sech width (s)."""
SOLITON_PEAK = 3**2 * abs(SOLITON_BETA2) / (SOLITON_GAMMA * SOLITON_WIDTH**2)
"""The N = 3 soliton's peak power, W."""


def soliton(length: float, options: Record, **keywords: Any) -> Simulation:
    """Build ``gnlse_soliton``'s noiseless fibre and launch over `length` metres.

    `keywords` go to ``Simulation.from_gnlse`` beside the case's own (the SEP 47
    windows' statistics, step planes or schedule, ``benchmarks.sessions``); the time
    grid is the case's whatever the length.
    """
    from solprop.driver import Simulation  # noqa: PLC0415

    return Simulation.from_gnlse(
        SOLITON_GAMMA,
        length,
        [0.0, 0.0, SOLITON_BETA2],
        wavelength=835e-9,
        width=SOLITON_WIDTH,
        peak_power=SOLITON_PEAK,
        shape="sech",
        raman=False,
        shock=False,
        # The one noiseless case: a soliton-recurrence study runs without noise,
        # and a seed would make it a different workload (SEP 37 measured 65 times
        # the steps with one).
        noise=None,
        backend=options["backend"],
        **_limits(options, length, 835e-9, (500e-9, 2e-6), 4e-12, envelope=True),
        **keywords,
    )


def gnlse(name: str, options: Record | None = None) -> Simulation:
    """Extract the ideal soliton and the SEP 13 Raman/shock envelope inputs.

    Higher dispersion coefficients and the Raman/shock launch follow Dudley,
    Genty and Coen, Rev. Mod. Phys. 78, 1135 (2006),
    doi:10.1103/RevModPhys.78.1135, section III, as recorded in SEP 13.
    The ideal N=3 soliton uses the introduction's chosen scale coefficients.
    """
    import math  # noqa: PLC0415

    from solprop.driver import Simulation  # noqa: PLC0415

    options = options or variant({"backend": "native"})
    if name == "gnlse_soliton":
        return soliton(math.pi / 2 * SOLITON_WIDTH**2 / abs(SOLITON_BETA2), options)
    if name == "gnlse_raman_shock":
        return Simulation.from_gnlse(
            0.11,
            0.15,
            [
                0.0,
                0.0,
                -11.830e-27,
                8.1038e-41,
                -9.5205e-56,
                2.0737e-70,
                -5.3943e-85,
                1.3486e-99,
                -2.5495e-114,
                3.0524e-129,
                -1.7140e-144,
            ],
            wavelength=835e-9,
            # 50 fs FWHM, T0 = 28.4 fs (Dudley, Genty and Coen, section III).
            fwhm=50e-15,
            shape="sech",
            peak_power=10e3,
            raman=True,
            shock=True,
            backend=options["backend"],
            **_limits(options, 0.15, 835e-9, (400e-9, 2e-6), 12.5e-12, envelope=True),
            **_launch(options),
        )
    raise SuiteError(f"GNLSE builder not implemented for {name}")


def spatial_grids(
    name: str, fft_size: str = "case"
) -> tuple[EnvelopeGrid | FieldGrid, FreeGrid | LineGrid | RadialGrid]:
    """Return a free-space case's time and transverse grids, without its launch.

    Building a Cartesian case allocates its whole launch (35 GB at the peak for the
    768-square Kerr beam), so its declared sizes are checked from these grids alone.
    The planar slab has its own builder.
    """
    from solprop.grid import (  # noqa: PLC0415
        EnvelopeGrid,
        FieldGrid,
        FreeGrid,
        LineGrid,
        RadialGrid,
    )

    case = CASES[name]
    size = case.dimensions[0]
    if case.builder == "kerr":
        half_width, window = {
            192: (91.5e-6, 130e-15),
            384: (183e-6, 250e-15),
            768: (366e-6, 250e-15),
        }[size]
        grid = EnvelopeGrid.from_limits(
            case.length,
            260e-9,
            (143e-9, 600e-9),
            window,
            thg=False,
            fft_size="pow2" if fft_size == "pow2" else "smooth",
        )
        return grid, FreeGrid(
            half_width * 1.1, size, half_width * 1.1, size, collar_fraction=0.0
        )
    plasma = "filament" in name
    field = FieldGrid.from_limits(
        case.length,
        800e-9,
        (350e-9, 2e-6) if plasma else (500e-9, 1.6e-6),
        250e-15,
        fft_size="pow2" if fft_size == "pow2" else "auto",
    )
    if name == "spatial_absorber":
        # SEP 40: the aperture of three waists with 2.6 radii of room outside it, for
        # the requested collar, at 64 samples over the aperture.
        return field, RadialGrid(3e-4, size, collar_fraction=2.6)
    if name.startswith("radial"):
        # 1.5 mm (SEP 40): on 1 mm the filament's light reaches the wall at 2.9 cm,
        # and the transverse edge stops the run.
        return field, RadialGrid(1.5e-3, size)
    if name == "line":
        return field, LineGrid(1e-3, size)
    if name.startswith("cartesian_filament"):
        return field, FreeGrid(6e-4, size, 6e-4, size)
    raise SuiteError(f"spatial builder not implemented for {name}")


def kerr(name: str, settings: SimulationSettings, fft_size: str = "case") -> Simulation:
    """Build SEP 28's full Cartesian envelope beam and material.

    The Sellmeier coefficients are inherited from the SEP 28 builder, citing
    Malitson, JOSA 55, 1205 (1965), doi:10.1364/JOSA.55.001205. This extraction
    preserves its declared UV extrapolation and records the resulting warning.

    No statistics are collected: the cases time four fixed steps, and the free-space
    route's default statistics at the observed plane would cost a quarter of that.
    """
    from solprop.constants import EPS0, MU0, C  # noqa: PLC0415
    from solprop.driver import Simulation  # noqa: PLC0415
    from solprop.grid import FreeGrid  # noqa: PLC0415
    from solprop.nonlinear.responses import KerrResponse  # noqa: PLC0415
    from solprop.physdata.glasses import SellmeierGlass  # noqa: PLC0415
    from solprop.pulses import GaussianPulse, SpatialPulse  # noqa: PLC0415
    from solprop.spatial import SpatialMedium  # noqa: PLC0415
    from solprop.stats import StatsSpec  # noqa: PLC0415

    grid, space = spatial_grids(name, fft_size)
    assert isinstance(space, FreeGrid)
    glass = SellmeierGlass(
        name="malitson",
        source="Malitson 1965",
        wavelength_range=(0.21e-6, 3.71e-6),
        citation="Malitson, JOSA 55, 1205 (1965), doi:10.1364/JOSA.55.001205",
        poles=((0.6961663, 0.0684043), (0.4079426, 0.1162414), (0.8974794, 9.896161)),
    )
    launch = SpatialPulse(
        GaussianPulse(wavelength=260e-9, fwhm=30e-15, energy=1e-7), 40e-6
    )
    return Simulation.from_free(
        grid,
        space,
        SpatialMedium(glass),
        [KerrResponse(chi3=2.2e-22 * MU0 * EPS0 * C**2, thg=False)],
        launch,
        settings=dataclasses.replace(settings, stats=StatsSpec(names=())),
    )


def spatial(
    name: str, settings: SimulationSettings, options: Record | None = None
) -> Simulation:
    """Extract the SEP 16 filament with its original physical resolution."""
    import math  # noqa: PLC0415

    import numpy as np  # noqa: PLC0415

    from solprop.constants import C  # noqa: PLC0415
    from solprop.driver import Simulation  # noqa: PLC0415
    from solprop.grid import RadialGrid  # noqa: PLC0415
    from solprop.nonlinear.optmat_rates import OptmatRate  # noqa: PLC0415
    from solprop.nonlinear.responses import (  # noqa: PLC0415
        KerrResponse,
        PlasmaResponse,
    )
    from solprop.physdata import gamma3  # noqa: PLC0415
    from solprop.pulses import GaussianPulse, SpatialPulse  # noqa: PLC0415
    from solprop.spatial import SpatialMedium, critical_power  # noqa: PLC0415

    options = options or variant({"backend": "native"})
    if name == "planar":
        return _planar(settings)
    grid, space = spatial_grids(name, options["fft_size"])
    plasma = "filament" in name
    medium = SpatialMedium("Ar", 1.0)
    chi3 = gamma3("Ar", wavelength=800e-9)
    density = float(medium.density(np.array([0.0]))[0])
    fraction = 3.0 if plasma else 3000.0 if name == "line" else 0.9
    # The physical critical power at the fill's carrier index (SEP 34).
    carrier = 2 * math.pi * C / 800e-9
    index = float(np.real(medium.index(np.array([carrier]))[0]))
    power = fraction * critical_power(800e-9, chi3 * density, index=index)
    energy = power * 30e-15 * math.sqrt(math.pi / (4 * math.log(2)))
    pulse = SpatialPulse(
        GaussianPulse(wavelength=800e-9, fwhm=30e-15, energy=energy), 100e-6
    )
    responses: list[KerrResponse | PlasmaResponse] = [KerrResponse(chi3, thg=False)]
    if plasma:
        responses.append(PlasmaResponse("Ar", OptmatRate("Ar", 800e-9)))
    if plasma:
        settings = dataclasses.replace(settings, ionisation_field_range=(1e7, 1e11))
    if name == "spatial_absorber":
        from solprop.boundaries import SpatialAbsorber  # noqa: PLC0415

        # The collar's cost path (SEP 40 section 9): designed from the launch, checked
        # at translation, its error measured at 1.7e-6 in field.
        settings = dataclasses.replace(settings, spatial_absorber=SpatialAbsorber())
    if isinstance(space, RadialGrid):
        return Simulation.from_free(
            grid, space, medium, responses, pulse, settings=settings, **_launch(options)
        )
    return Simulation.from_free(
        grid, space, medium, responses, pulse, settings=settings
    )


def _planar(settings: SimulationSettings) -> Simulation:
    from solprop.driver import Simulation  # noqa: PLC0415
    from solprop.grid import EnvelopeGrid  # noqa: PLC0415
    from solprop.modes.slab import SlabMode  # noqa: PLC0415
    from solprop.nonlinear.responses import KerrResponse  # noqa: PLC0415
    from solprop.physdata import gamma3  # noqa: PLC0415
    from solprop.pulses import GaussianPulse, PlanarPulse  # noqa: PLC0415
    from solprop.spatial import PlanarGrid  # noqa: PLC0415

    grid = EnvelopeGrid.from_limits(
        CASES["planar"].length, 800e-9, (650e-9, 1000e-9), 600e-15
    )
    half_gap = 63.5e-6
    modes = [SlabMode(half_gap, "Ar", 1.0, order=order) for order in (1, 3)]
    pulse = PlanarPulse(
        GaussianPulse(wavelength=800e-9, fwhm=100e-15, energy=1e-3),
        400e-6,
        waist_x=0.735 * half_gap,
    )
    return Simulation.from_planar(
        grid,
        PlanarGrid(modes, 1e-3, 32),
        [KerrResponse(gamma3("Ar", wavelength=800e-9), thg=False)],
        pulse,
        settings=settings,
    )


def smoke() -> Simulation:
    """Build the runner's own short noiseless fibre."""
    from solprop.driver import Simulation  # noqa: PLC0415

    return Simulation.from_gnlse(
        0.11,
        CASES["smoke"].length,
        [0.0, 0.0, -11.83e-27],
        wavelength=835e-9,
        wavelength_limits=(600e-9, 1200e-9),
        # Fifteen widths: a 200 fs window clipped the sech's tails at the launch.
        trange=300e-15,
        width=20e-15,
        peak_power=10.0,
        shape="sech",
        raman=False,
        shock=False,
        n_save=2,
        noise=None,
    )


def _fibre_or_capillary(
    name: str, stop: float, itinerary: list[float], options: Record
) -> Simulation:
    """Build a capillary, fibre, session or smoke case before its observations."""
    builder = CASES[name].builder
    if builder == "capillary":
        return capillary(name, options)
    if builder == "gnlse":
        return gnlse(name, options)
    if builder == "session":
        from benchmarks.sessions import fibre  # noqa: PLC0415

        return fibre(name, stop, itinerary, options)
    if builder == "smoke":
        return smoke()
    raise SuiteError(f"unknown builder {builder}")


def _grin_use_case(name: str) -> bool:
    """Return whether `name` is a SEP 55 benchmark or one of its #208 twins."""
    from benchmarks.guides import GRIN_TWINS, GRIN_USE_CASE  # noqa: PLC0415

    base, _, twin = name.rpartition("_")
    return name in GRIN_USE_CASE or (base in GRIN_USE_CASE and twin in GRIN_TWINS)


def window(simulation: Simulation, stop: float, **settings: Any) -> Simulation:
    """Return a case run to `stop`, m, with `settings` replaced.

    A run ends at its grid's length (SEP 51), so a shortened run (``ab --length``) is
    the case rebuilt on its grid cut at `stop`, with everything the whole length set
    carried over unchanged: the absorber's rates, the default steps and the profiles
    already in the case's settings and simulation. At the case's own length the
    settings are replaced on the case itself.

    Parameters
    ----------
    simulation : solprop.driver.Simulation
        The whole case, untranslated.
    stop : float
        Where the run ends, m, at most the case's length.
    **settings : Any
        Fields of :class:`~solprop.driver.SimulationSettings` to replace.

    Returns
    -------
    solprop.driver.Simulation
        The case, untranslated.

    Raises
    ------
    SuiteError
        When a shortened case was already translated, as a coupled launch is.
    """
    from solprop.driver import Simulation  # noqa: PLC0415

    if stop >= simulation.grid.length:
        simulation.settings = dataclasses.replace(simulation.settings, **settings)
        return simulation
    if simulation._problem is not None:
        msg = "this case is translated at construction and runs only its whole length"
        raise SuiteError(msg)
    whole = simulation._base_grid
    return Simulation(
        dataclasses.replace(whole, length=stop),
        simulation.modes,
        simulation.responses,
        simulation.initial,
        settings=dataclasses.replace(
            simulation.settings, **({"save_planes": []} | settings)
        ),
        noise=simulation.noise,
        noise_resolution=simulation.noise_resolution,
        profiles=simulation.profiles,
        configuration=simulation.configuration,
        spatial_grid=simulation.spatial_grid,
        medium=simulation.medium,
        frame=simulation.frame,
        general=simulation.general,
        guide=simulation.guide,
        wall=simulation.wall,
        taper_coupling=simulation.taper_coupling,
        materials=simulation.materials,
    )


def _fixed_step(
    case: Any, settings: SimulationSettings, stop: float
) -> tuple[SimulationSettings, dict[str, Any]]:
    """Return a free-space case's settings on its fixed step, and the replay's."""
    import numpy as np  # noqa: PLC0415

    from solprop.stepper import FixedSchedule, LowStorageRungeKutta  # noqa: PLC0415

    replay: dict[str, Any] = {}
    if case.step is None:
        return settings, replay
    count = max(1, round(case.length / case.step))
    settings = dataclasses.replace(
        settings,
        integrator=LowStorageRungeKutta(scheme="rk4ip"),
        schedule=FixedSchedule(np.diff(np.linspace(0.0, case.length, count + 1))),
        propagator_mode="tabulate",
    )
    replay["schedule"] = FixedSchedule(
        np.diff(np.linspace(0.0, stop, max(1, round(stop / case.step)) + 1))
    )
    if case.builder == "guide" and "taper" in case.name:
        # A taper's lattice is not uniform: the low-storage march takes its own
        # intervals (SEP 57), about the case's step.
        settings = dataclasses.replace(settings, schedule=None)
        replay["schedule"] = None
    return settings, replay


def build(configuration: Record) -> Simulation:
    """Build a case for the configured backend, stepper and observations.

    The tolerances are left to the interface. A stepper override replaces only the
    integrator. A case with a fixed step runs its declared schedule with the
    low-storage RK4IP march.
    """
    import numpy as np  # noqa: PLC0415

    from solprop.driver import SimulationSettings  # noqa: PLC0415

    case = CASES[configuration["case"]]
    stop = float(configuration["stop"])
    # A shortened run (ab --length) saves its last plane where it stops.
    itinerary = np.linspace(0.0, stop, int(configuration["planes"]) + 1)[1:].tolist()
    fields = configuration["fields"]
    observed = {
        "save_planes": itinerary,
        "backend": configuration["backend"],
        "fields": fields,
        "field_planes": (len(itinerary),) if fields == "planes" else (),
    }
    if case.workload == "scan":
        # A scan keeps the fields run_scan asks for; its points keep the default.
        del observed["fields"], observed["field_planes"]
    chosen = integrator(configuration["stepper"])
    options = variant(configuration)
    if case.builder in ("kerr", "spatial", "guide"):
        settings = SimulationSettings(
            dz_max=case.length,
            dz_init=case.length * 1e-4,
            auto_init=True,
            integrator=chosen,
            backend=configuration["backend"],
            fields=fields,
            field_planes=observed["field_planes"],
            node_budget=_node_budget(),
        )
        settings, replay = _fixed_step(case, settings, stop)
        if case.builder == "guide":
            from benchmarks.index_profiles import guide  # noqa: PLC0415

            whole = guide(case.name, settings)
        else:
            whole = (
                kerr(case.name, settings, options["fft_size"])
                if case.builder == "kerr"
                else spatial(case.name, settings, options)
            )
        return window(whole, stop, save_planes=itinerary, **replay)
    if case.builder == "exercise":
        from benchmarks.exercises import exercise  # noqa: PLC0415

        simulation = exercise(case.name)
    elif case.builder == "advanced":
        from benchmarks.guides import advanced  # noqa: PLC0415

        options: dict[str, Any] = {"save_planes": itinerary}
        if chosen is not None:
            options["integrator"] = chosen
        simulation = advanced(case.name, case.length, options)
        if case.name == "grin_nonlinear" or _grin_use_case(case.name):
            # Translated at construction (its launch is coupled): only the backend
            # and the field retention may still change, so it runs whole.
            if stop < case.length:
                msg = f"{case.name} couples its launch at construction; run it whole"
                raise SuiteError(msg)
            simulation.settings = dataclasses.replace(
                simulation.settings,
                backend=configuration["backend"],
                fields=fields,
                field_planes=observed["field_planes"],
            )
            return simulation
    else:
        simulation = _fibre_or_capillary(case.name, stop, itinerary, options)
    if chosen is not None:
        observed["integrator"] = chosen
    observed["node_budget"] = _node_budget()  # None: the translation's default
    return window(simulation, stop, **observed)
