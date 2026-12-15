# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Build declared cases after the worker has configured its scientific runtimes.

Each case is the interface call a user would write: no tolerance or integrator is
passed where the interface has a default (SEP 37), except in SEP 8's crystal cases,
which fix their schedule and integrator to time one march each; every noisy launch
fixes :data:`~benchmarks.registry.SEED`. No gallery or test module executes here, and
no warning filter hides model warnings.
"""

from __future__ import annotations

import dataclasses
import functools
import math
import os
from typing import TYPE_CHECKING, Any

from benchmarks.records import Record, SuiteError
from benchmarks.registry import CASES, CRYSTAL_LENGTH, SEED

__all__ = [
    "build",
    "capillary",
    "crystal",
    "crystal_boundaries",
    "crystal_inputs",
    "gnlse",
    "integrator",
    "kerr",
    "soliton",
    "spatial",
    "spatial_grids",
    "window",
]

if TYPE_CHECKING:
    from collections.abc import Callable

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


CRYSTAL_WAVELENGTH = 1030e-9
"""The crystal cases' pulse, frame and reference wavelength, m."""
CRYSTAL_BAND = (500e-9, 2e-6)
"""The crystal cases' wavelength limits, m: the fundamental and its second harmonic."""
CRYSTAL_SPACING = 9.375e-6
"""The crystal cases' node spacing on each transverse axis, m: the window grows with
the node count."""
CRYSTAL_WAIST = 75e-6
"""Each branch's beam's 1/e field radius, m: eight node spacings."""
CRYSTAL_FWHM = 2.0 * math.sqrt(2.0 * math.log(2.0)) / 8e13
"""Each branch's pulse's intensity FWHM, s (29.4 fs): a spectral amplitude of 1/e
half-width 8e13 rad/s."""
CRYSTAL_ENERGY = {"line": 1e-3, "cart": 1e-7}
"""The launch's equal-flux energy, both branches together: J/m on the line, J on the
plane."""
CRYSTAL_AMPLITUDES = (1.0, 0.6)
"""The slow and the fast branch's relative field amplitudes; each branch takes its
amplitude's square's share of the energy."""
CRYSTAL_SIZES = {"line": (256, 2049), "cart": (4096, 1025)}
"""The registered cases' ``(nodes, bins)``: transverse nodes (on the plane a square,
64 x 64) and the field grid's frequency bins."""
CRYSTAL_STEPS = 10
"""Equal steps in every crystal case's fixed schedule."""
CRYSTAL_COPY_BUDGET = 1e-3
"""The launch budget of a copy built at another size; the registered size takes none.

A few nodes cannot hold the beam's transverse spectrum inside the product box: on
nine nodes the launch puts 2e-4 to 4e-4 of its field norm outside it (measured), which
the copy removes. At the cases' spacing a line of 64 nodes or more puts only rounding
there (the spacing, not the node count, sets the box)."""
CRYSTAL_MASK_WARNING = 0.1
"""The ``all`` cases' ``mask_warning`` level."""
CRYSTAL_WINDOWS = ((900e-9, 1200e-9), (490e-9, 560e-9))
"""The ``all`` cases' spectral windows as vacuum wavelengths, m: the fundamental's
band and the second harmonic's."""
CRYSTAL_REGIONS = (
    (-math.inf, 0.0, -math.inf, math.inf),
    (-2e4, 2e4, -2e4, 2e4),
)
"""The ``all`` cases' transverse regions on the stored ``q``, 1/m: half the plane, and
a box about the axis inside the beam's spectrum (1/e half-width 2.7e4 rad/m)."""


def _crystal_name(name: str) -> tuple[str, str, str]:
    """Return a crystal case's kind, variant and march from its name.

    Raises
    ------
    SuiteError
        When `name` is not a registered crystal case.
    """
    case = CASES.get(name)
    if case is None or case.builder != "crystal":
        raise SuiteError(f"crystal builder not implemented for {name}")
    _, kind, variant, march = name.split("_")
    return kind, variant, march


def _crystal_backend(name: str, backend: str | None) -> str:
    """Return the backend a crystal case is built for; refuse native on an envelope.

    Raises
    ------
    SuiteError
        When the envelope case is asked for any backend but ``numpy_ref``.
    """
    envelope = _crystal_name(name)[1] == "envelope"
    chosen = backend or ("numpy_ref" if envelope else "native")
    if envelope and chosen != "numpy_ref":
        msg = (
            f"{name} runs on numpy_ref only: native builds no envelope grid "
            "(--backend numpy_ref)"
        )
        raise SuiteError(msg)
    return chosen


def _crystal_grids(
    kind: str, size: tuple[int, int] | None, envelope: bool
) -> tuple[Any, Any]:
    """Return a crystal case's time grid and transverse grid at `size`.

    Raises
    ------
    SuiteError
        When the bins are not one more than a power of two, or the plane's nodes not
        a square.
    """
    from solprop.constants import C  # noqa: PLC0415
    from solprop.grid import (  # noqa: PLC0415
        EnvelopeGrid,
        FieldGrid,
        FreeGrid,
        LineGrid,
    )

    nodes, bins = CRYSTAL_SIZES[kind] if size is None else size
    if bins < 3 or (bins - 1) & (bins - 2):
        raise SuiteError(f"a crystal case's bins must be 2**k + 1, got {bins}")
    # The fine grid at the default ffac of 6 above the band's highest frequency, two
    # fine samples a coarse one; the request three quarters of the power-of-two window
    # inside the collars, so that "pow2" lands on 2 (bins - 1) samples.
    fine = 2.0 * math.pi / (6.0 * 2.0 * math.pi * C / CRYSTAL_BAND[0])
    trange = 0.75 * 4 * (bins - 1) * fine * (1.0 - 2.0 * 0.1)
    length = CRYSTAL_LENGTH
    if envelope:
        grid: Any = EnvelopeGrid.from_limits(
            length, CRYSTAL_WAVELENGTH, CRYSTAL_BAND, trange, fft_size="pow2"
        )
    else:
        grid = FieldGrid.from_limits(
            length, CRYSTAL_WAVELENGTH, CRYSTAL_BAND, trange, fft_size="pow2"
        )
        if grid.n_omega != bins:  # pragma: no cover - the window's rule above
            raise SuiteError(f"the crystal grid took {grid.n_omega} bins, not {bins}")
    if kind == "line":
        return grid, LineGrid(nodes * CRYSTAL_SPACING / 2.0, nodes)
    side = math.isqrt(nodes)
    if side * side != nodes:
        raise SuiteError(f"a crystal plane's nodes must be a square, got {nodes}")
    half = side * CRYSTAL_SPACING / 2.0
    return grid, FreeGrid(half, side, half, side)


@functools.cache
def _chunked_settings() -> Callable[..., SimulationSettings]:
    """Return the settings class whose execution options force a node chunk.

    A run's node chunk is an execution option the driver does not set (it plans one
    from the node budget); this subclass adds the chunk to the options a backend is
    prepared with, as the worker and ``Simulation.run`` read them. It is a
    measurement's control, never a user setting.
    """
    from solprop.backends.session import ExecutionOptions  # noqa: PLC0415
    from solprop.driver import SimulationSettings  # noqa: PLC0415

    @dataclasses.dataclass(frozen=True, eq=False)
    class ChunkedSettings(SimulationSettings):
        """Simulation settings whose execution options name a node chunk."""

        node_chunk: int | None = dataclasses.field(
            default=None, kw_only=True, repr=False, compare=False
        )

        def execution_options(self) -> ExecutionOptions:
            """Return the node budget's options with the node chunk forced.

            Returns
            -------
            solprop.backends.session.ExecutionOptions
                The budget, and the chunk this case was built with.
            """
            return ExecutionOptions(
                node_budget=self.node_budget, node_chunk=self.node_chunk
            )

    return ChunkedSettings


def crystal_boundaries(name: str) -> dict[str, Any]:
    """Return a crystal case's ``Simulation.from_crystal`` keywords beside its inputs.

    ``bare`` states no temporal or spatial absorber and no boundary check; every other
    case leaves the driver's defaults. ``all`` sets :data:`CRYSTAL_MASK_WARNING`; the
    others none. The frame is the slow (ordinary) branch's at
    :data:`CRYSTAL_WAVELENGTH`, and the orientation puts laboratory z at 0.4 rad from
    the optic axis.

    Parameters
    ----------
    name : str
        A registered crystal case.

    Returns
    -------
    dict
        ``orientation``, ``thresholds``, ``frame``, ``mask_warning``, ``absorber``,
        ``spatial_absorber`` and ``boundary_check``.
    """
    from solprop.crystal import (  # noqa: PLC0415
        CrystalFrame,
        CrystalOrientation,
        CrystalThresholds,
    )
    from solprop.monitor import DEFAULT_BOUNDARY_CHECK  # noqa: PLC0415

    variant = _crystal_name(name)[1]
    bare = variant == "bare"
    return {
        "orientation": CrystalOrientation.from_wave_normal(0.4, 0.0),
        # Illustrative values: SEP 8 Appendix E sets none.
        "thresholds": CrystalThresholds(
            cutoff_fraction=0.05,
            separation_margin=1e-3,
            angular_margin=0.05,
            birefringence_tolerance=1e-4,
            n_band_samples=16,
            anchor_tolerance=1e-3,
            sign_bound=0.5,
            product_margin=0.5,
        ),
        "frame": CrystalFrame.branch("ordinary", wavelength=CRYSTAL_WAVELENGTH),
        "mask_warning": CRYSTAL_MASK_WARNING if variant == "all" else None,
        "absorber": False if bare else None,
        "spatial_absorber": False if bare else None,
        "boundary_check": None if bare else DEFAULT_BOUNDARY_CHECK,
    }


def crystal_inputs(
    name: str,
    size: tuple[int, int] | None = None,
    node_chunk: int | None = None,
    *,
    backend: str | None = None,
) -> tuple[Any, Any, Any, Any, SimulationSettings]:
    """Return a crystal case's inputs without building a table or a launch.

    The case (SEP 8 section 6.8): a uniaxial crystal of constant indices, ordinary
    1.66 and extraordinary 1.55, with a Kleinman-symmetric ``d`` (``d31 = d32 = d15 =
    d24`` = 1 pm/V, ``d33`` = 2 pm/V), cut with laboratory z at 0.4 rad from the optic
    axis; a field grid over 0.5 to 2 um about 1030 nm; nodes
    :data:`CRYSTAL_SPACING` apart (on the plane, a square of them), so that the window
    grows with the node count; a launch of a 29.4 fs Gaussian pulse at 1030 nm in a
    Gaussian beam of 75 um 1/e field radius on each branch, the slow at amplitude 1
    and the fast at 0.6, together 1 mJ/m on the line and 0.1 uJ on the plane. Ten
    equal steps over :data:`~benchmarks.registry.CRYSTAL_LENGTH` (0.1 mm), under
    ``RungeKutta()`` (``_rk``) or ``LowStorageRungeKutta()`` (``_ls``), with
    ``propagator_mode="auto"`` (on a host the low-storage march tabulates its
    propagators; on a device it forms them in the pass). At the step of 10 um the
    low-storage march's stiffness indicator ``h rho`` is 0.009 on a 64-node line
    of 2049 bins and on a 16 x 16 plane of 513 bins, and at most 0.062 on the
    nine-node copies (measured on the reference): far below 1. The controller
    (``rtol`` 1e-5, ``atol`` 1e-14) only judges the fixed steps; the scaled error
    norm stays below 1 on those grids at the case's pulse.

    ``bare`` asks for the energy alone; ``default`` and ``planes`` for the route's
    default statistics; ``all`` for every crystal statistic, with
    :data:`CRYSTAL_WINDOWS` and :data:`CRYSTAL_REGIONS`. ``bare`` and ``default`` save
    the launch and the last plane; ``planes`` and ``all`` a plane after every step.
    Every case keeps the last plane's field only. The envelope case is the line's
    ``default`` request on an envelope grid. :func:`crystal_boundaries` gives the
    keywords beside these.

    Parameters
    ----------
    name : str
        A registered crystal case.
    size : tuple of int or None, optional
        ``(nodes, bins)`` in place of the case's: transverse nodes (a square on the
        plane) and frequency bins, ``2**k + 1`` (the envelope case takes the field
        grid's window of that many bins). ``None`` is the registered size.
    node_chunk : int or None, optional
        A node chunk forced in the execution options; ``None`` leaves the backend's
        plan.
    backend : str or None, optional
        The backend the settings name; ``None`` is the case's own, ``native``, or
        ``numpy_ref`` for the envelope case.

    Returns
    -------
    tuple
        The time grid, the transverse grid, the medium, the launch and the settings.

    Raises
    ------
    SuiteError
        For a name that is not a crystal case, a size the grids do not take, or the
        envelope case on a backend other than ``numpy_ref``.
    """
    import numpy as np  # noqa: PLC0415

    from solprop.crystal import CrystalLaunch, CrystalMedium  # noqa: PLC0415
    from solprop.driver import SimulationSettings  # noqa: PLC0415
    from solprop.physdata import SellmeierGlass  # noqa: PLC0415
    from solprop.pulses import GaussianPulse, SpatialPulse  # noqa: PLC0415
    from solprop.stats import StatsSpec  # noqa: PLC0415
    from solprop.stepper import (  # noqa: PLC0415
        FixedSchedule,
        LowStorageRungeKutta,
        PIController,
        RungeKutta,
    )

    kind, variant, march = _crystal_name(name)
    chosen = _crystal_backend(name, backend)
    envelope = variant == "envelope"
    grid, space = _crystal_grids(kind, size, envelope)

    def constant(index: float) -> SellmeierGlass:
        return SellmeierGlass(
            name=f"n = {index}",
            source="constant",
            wavelength_range=(2e-7, 5e-6),
            citation="a dispersionless index",
            poles=((index**2 - 1.0, 0.0),),
        )

    d = np.zeros((3, 6))
    d[2, 0] = d[2, 1] = d[0, 4] = d[1, 3] = 1e-12
    d[2, 2] = 2e-12
    medium = CrystalMedium.uniaxial(
        ordinary=constant(1.66),
        extraordinary=constant(1.55),
        chi2=d,
        form="d",
        source="a Kleinman-symmetric d of order 1 pm/V (class 4mm or 6mm)",
        symmetry_tolerance=1e-12,
    )
    squares = [amplitude**2 for amplitude in CRYSTAL_AMPLITUDES]
    # A copy of few bins has a window too short for the pulse; it takes an eighth of it.
    fwhm = min(CRYSTAL_FWHM, grid.n_t * grid.dt / 8.0)
    launch = None
    for label, square in zip(("slow", "fast"), squares, strict=True):
        pulse = GaussianPulse(
            wavelength=CRYSTAL_WAVELENGTH,
            fwhm=fwhm,
            energy=CRYSTAL_ENERGY[kind] * square / math.fsum(squares),
        )
        member = CrystalLaunch.branch(label, SpatialPulse(pulse, CRYSTAL_WAIST))
        launch = member if launch is None else launch + member

    schedule = FixedSchedule.uniform(
        0.0, CRYSTAL_LENGTH, CRYSTAL_LENGTH / CRYSTAL_STEPS
    )
    case = CASES[name]
    planes = (
        [CRYSTAL_LENGTH] if case.planes == 1 else [float(z) for z in schedule.edges[1:]]
    )
    if variant == "bare":
        stats: StatsSpec | None = StatsSpec(names=("energy",))
    elif variant == "all":
        from solprop.constants import C  # noqa: PLC0415
        from solprop.stats.catalogue import CRYSTAL_STATISTICS  # noqa: PLC0415

        stats = StatsSpec(
            names=tuple(sorted(CRYSTAL_STATISTICS)),
            energy_windows=np.array(
                [
                    (2.0 * math.pi * C / long, 2.0 * math.pi * C / short)
                    for short, long in CRYSTAL_WINDOWS
                ]
            ),
            spectral_regions=np.array(CRYSTAL_REGIONS),
        )
    else:
        stats = None
    keywords: dict[str, Any] = {
        "controller": PIController(rtol=1e-5, atol=1e-14),
        "schedule": schedule,
        "save_planes": planes,
        "dz_init": float(schedule.steps[0]),
        "dz_max": CRYSTAL_LENGTH,
        "integrator": RungeKutta() if march == "rk" else LowStorageRungeKutta(),
        "propagator_mode": "auto",
        "stats": stats,
        "backend": chosen,
        "fields": case.fields,
        "field_planes": (len(planes),) if case.fields == "planes" else (),
        "node_budget": _node_budget(),
    }
    if node_chunk is None:
        return grid, space, medium, launch, SimulationSettings(**keywords)
    return (
        grid,
        space,
        medium,
        launch,
        _chunked_settings()(**keywords, node_chunk=node_chunk),
    )


def crystal(
    name: str,
    size: tuple[int, int] | None = None,
    node_chunk: int | None = None,
    *,
    backend: str | None = None,
) -> Simulation:
    """Build a crystal case with ``Simulation.from_crystal``, its tables with it.

    Construction builds the branch tables and realises the launch, so a registered
    case's size is never built in a test: a test reads :func:`crystal_inputs`, or
    builds a small copy with `size`.

    Parameters
    ----------
    name : str
        A registered crystal case.
    size, node_chunk, backend : optional
        As :func:`crystal_inputs`.

    Returns
    -------
    solprop.driver.Simulation
        The case, untranslated.
    """
    from solprop.driver import Simulation  # noqa: PLC0415

    grid, space, medium, launch, settings = crystal_inputs(
        name, size, node_chunk, backend=backend
    )
    boundaries = crystal_boundaries(name)
    return Simulation.from_crystal(
        grid,
        space,
        medium,
        boundaries.pop("orientation"),
        launch,
        settings=settings,
        launch_budget=0.0 if size is None else CRYSTAL_COPY_BUDGET,
        **boundaries,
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


def _whole_crystal(name: str, stop: float, backend: str) -> Simulation:
    """Build a crystal case whole for `backend`; refuse a shortened window.

    The case sets its integrator, schedule, planes and statistics, and builds its
    tables at construction for its whole length, so no ``ab --length`` runs it.
    """
    if stop < CASES[name].length:
        msg = f"{name} builds its tables for its whole length; run it whole"
        raise SuiteError(msg)
    return crystal(name, backend=backend)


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
    if case.builder == "crystal":
        return _whole_crystal(case.name, stop, configuration["backend"])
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
