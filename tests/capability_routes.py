# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The case catalogue: every route's probe, and the rows of the parity ladder.

**Routes.** :data:`ROUTES` holds a tiny builder per propagation route. Each takes the
noise model (``None``, ``"input"`` or ``"modified"``) and returns an untranslated
:class:`solprop.driver.Simulation` a fifth of a millimetre long with steps of a tenth,
small enough to translate and step in a test (SEP 16's capability audit began them).

**Rows.** :func:`catalogue` holds the rows that
``tests/backends/test_parity_catalogue.py`` runs on native against ``numpy_ref``
(``tests/parity_ladder.py``). A row (:class:`parity_ladder.Row`) is a factory of one
built problem -- the translated problem, its run request, its grid and execution options
-- with an id and the axes it covers: route family, response, stepper and features. Rows
cover the axes pairwise (each route with each response and each stepper it admits, each
feature on at least one route), not their full product. A family of rows lives beside
the cases it builds from (``backends/dispersive_rows.py``, ``backends/optmat_rows.py``,
``backends/plasma_rows.py``, ``backends/column_rows.py``, the spatial family's
``backends/free_rows.py``, ``backends/planar_rows.py``, ``backends/geometry_rows.py``
and ``backends/session_rows.py``, and the general route's and the mixture's
``backends/general_rows.py``, ``backends/mixture_rows.py`` and
``backends/ladder_rows.py``, the coupled flow's ``backends/flow_rows.py``, and the last
family's ``backends/driver_rows.py``, ``backends/axis_plasma_rows.py`` and
``backends/vector_raman_rows.py``, and the crystal route's ``backends/crystal_rows.py``)
and is collected here. A row may also write its readings into an accuracy record
(``Row.record``), as the free-space ladders and the validation ladder's soliton do.

**Claims.** Every row states the physical claim it holds (``why``, one sentence, such
as "the response must not filter the drive"), and a row whose bound has a floor, a
margin or a choice worth explaining says what was measured against it
(``bound_note``). Every failure quotes both, with the row's id; a rung outside its
bound gives the measured value, the bound and their ratio.

**Rungs.** One source evaluation (``source``: the whole stage source at the launch),
the first stage's derivative at the launch (``derivative``), the statistics the session
observes at the launch, nothing stepped (``launch``), one evaluation's projected
polarisation on both quadrature rules (``projected``), one step of the launch scaled
to ``1e-20`` (``linear``: the linear operator alone), one step (``one_step``: the
schedule's first), the schedule's fixed window or its first steps (``steps``), the
complete run through the driver and output layer (``run``), and that run's last saved
plane as the output gives it back, compared in its own norm or peak (``last_plane``),
with statistics at the end of the last three. A row names the rungs it runs, each with
its bound: a function of the built problem from ``tests/bounds.py`` and the family's
summation counts, fixed before native runs (a bound may read the reference's own launch
derivative, complete run or last plane, as a growth factor or a rate's sensitivity). A
rung compares relative to a finite, non-zero reference -- normwise, or peak-normalised
where the row's bounds count roundings per sample of the peak, or over a scale the row
reads off its build (``scale``, the launch's peak) -- and must be strictly inside its
bound; a ``floor`` row adds its own measured native disagreement where a term beside
the row's is known to disagree by more than the row's budget. Rungs go through the
native state (its trial, march and projections) or the driver, never a Python
re-implementation.

**Non-vacuity.** Every row says how to switch its term off (``switch_off``, on the
translated problem). At every field rung the reference with the term off must differ
from the reference with it on by more than ``parity_ladder.DETECTION`` (a thousand)
times that rung's bound, so that a backend that dropped the term, or got it wrong by
a tenth of a per cent of itself, fails. A rung that cannot clear a thousand lowers its
own guard (``detection``, a :class:`parity_ladder.Detection`) with the reason, never
below a hundred bounds. A rung the term cannot move even that far is named in the
row's ``unguarded`` with the reason it is kept. Every row guards at least one rung,
unless the guard found an old claim vacuous: such a row is kept, but declares itself
``vacuous`` with what was measured, so that every exception is named where the row is.

**What has joined.** The sessions' low-storage and z-table marches
(``backends/session_rows.py``), the mixture's fixed-schedule comparisons
(``backends/mixture_rows.py``), the general route's (``backends/general_rows.py``, its
entry point's saved plane among them), the retired column tests
(``backends/column_rows.py``) and the coupled flow's (``backends/flow_rows.py``: its
ten-step marches, the moving guides, the bins off the eigenbasis route, the wide flows,
and the driver runs that read the last saved plane). The last family joined the
driver's other fixed-schedule runs (``backends/driver_rows.py``: the slab guide's
projected multimode launch, the entry points and the Runge-Kutta replays), the
on-axis plasma statistics at the launch (``backends/axis_plasma_rows.py``) and the
vector Raman on the spatial geometries and the modal complete run
(``backends/vector_raman_rows.py``). The crystal route joined with its source, first
stage, operator, one step and fixed march on field grids (``backends/crystal_rows.py``,
SEP 8 V-P2), and then with its statistics (``backends/crystal_statistics_rows.py``):
the launch's and the fixed march's whole-plane statistics, analytic flux and
absorbed-energy account, every one asked at once, and on the rows built through the
driver the complete run (``run``) and its stored last plane (``last_plane``) with the
driver's boundary monitor; ``tests/backends/test_native_crystal_gpu.py`` runs the same
rows on a device build. The last nine statistics of the route joined beside them
(``backends/crystal_remaining_rows.py``): the time-domain peaks (``peak_power``,
``peak_power_window``, ``peak_power_total``), the real-space ones (``peak_intensity``,
``on_axis_intensity``, ``on_axis_spectrum``, ``fwhm_r``, ``beam_radius``) and the mask
diagnostic (``mask_shares``), at the launch and after the steps on the line, the 9 x 12
and the 37 x 42 Cartesian grids and the plane wave (which has no widths), through the
driver on the line and the 37 x 42 plane, and under the split with its monitor; and
``mask_shares`` on the off-mask line, the one row with in-band light off the mask.
The route's low-storage march joined last (``backends/crystal_low_storage_rows.py``):
each of its rows at one step, the schedule and the complete run with the route's
default statistics under ``propagator_mode="auto"``, the twins of the line's two driver
rows and of the off-mask line, and each of its rows again at one step and the schedule
under ``"tabulate"`` and under ``"recompute"`` by name, so that the flow table and the
flows formed in the fold both run whatever ``"auto"`` resolves to on the build.

**The control rows.** The crystal route's weighted adaptive marches and its resumed
runs (``backends/crystal_control_rows.py``) are held on native against ``numpy_ref``
beside the catalogue, by :func:`control_rows`, and ``test_parity_catalogue.py`` runs
them: no rung of the ladder marches them, since a weighted row is an adaptive march
(compared by ``test_native_crystal_absorber.check_adaptive_march``, attempt for
attempt) and a resumed row starts from a saved plane's field and account record
(compared plane for plane after it, ``crystal_control_rows.resume_ratios``).
:func:`crystal_row_ids` names every crystal row of both; a device build
(``tests/backends/test_native_crystal_gpu.py``) runs them but those
:data:`DEVICE_EXCLUDED` names, and compares on a weighted row the error norm of one
attempt, not the march's decisions (``crystal_control_rows.check_second_norm``).

**What stays outside.** An adaptive march's comparisons (#809), the control rows' apart,
and an adaptive march's periodic rows, which no rung marches; a source evaluation beside
a coupled flow, whose zero-length trial native refuses; a comparison that reads every
observation of a session (its step planes, launch and trace, through an export recipe)
or holds each of several planes to its own norm
(``tests/driver/test_native_z_table.py``, ``tests/sessions/test_native_session.py``); a
replay of the steps native's own adaptive run took
(``tests/sessions/test_native_session_carrier_table.py``); statistics evaluated on a
supplied state, monitors, events, resume (the crystal route's resumed control rows
apart), device and group-against-lone tests; an elementwise allowance carried to each
bin (``tests/backends/test_native_held_projection_budget.py``); and the modules that
hold native to the recorded decision traces, to solprop's own translation or reduction,
or to its admission rules, which compare nothing with the reference.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np

from parity_ladder import Row
from solprop.driver import Simulation, SimulationSettings
from solprop.grid import EnvelopeGrid, FieldGrid, FreeGrid, LineGrid, RadialGrid
from solprop.modes import (
    CoherentWall,
    GradedIndexProvider,
    PlanarGrid,
    PowerLawPermittivity,
    SlabMode,
    StepIndexMode,
)
from solprop.modes.guide import ModalGuide
from solprop.modes.material import IndexMaterial, MaterialKerr, MaterialRegion
from solprop.nonlinear.responses import KerrResponse
from solprop.physdata import gamma3
from solprop.profiles import Linear, PiecewiseLinear
from solprop.pulses import GaussianPulse, PlanarPulse, SpatialPulse
from solprop.spatial import SpatialMedium
from solprop.stepper import PIController

if TYPE_CHECKING:
    from backends.crystal_control_rows import ResumedRow, WeightedRow

LENGTH = 2e-4
"""Length of every probe, m: two steps of a tenth of a millimetre."""

STEP = LENGTH / 2
"""First and largest step, m."""

SEED = 16
"""Seed of every noise draw."""

# --------------------------------------------------------------------------- routes


def _run_keywords() -> dict[str, Any]:
    """Return the save plane and steps every waveguide constructor takes."""
    return {
        "save_planes": [LENGTH],
        "dz_max": STEP,
        "dz_init": STEP,
        "backend": "numpy_ref",
    }


def _spatial_settings() -> SimulationSettings:
    """Return the free-space and planar routes' settings."""
    return SimulationSettings(
        controller=PIController(rtol=1e-6, atol=1e-12),
        save_planes=[LENGTH],
        dz_max=STEP,
        dz_init=STEP,
        backend="numpy_ref",
        # These coarse grids launch into the safety ramp's band, which the default
        # refuses (SEP 40 section 5.3), and their numbers predate the ramp; the
        # default is tested on adequate grids in tests/test_transverse_resolution.py.
        spatial_absorber=False,
    )


def gnlse(noise: str | None) -> Simulation:
    """Return a 1 kW-scale soliton in a fibre, the GNLSE envelope route."""
    return Simulation.from_gnlse(
        0.11,
        LENGTH,
        [0.0, 0.0, -1.183e-26],
        wavelength=835e-9,
        wavelength_limits=(500e-9, 2e-6),
        trange=1e-12,
        width=100e-15,
        peak_power=9.8,
        shape="sech",
        noise=noise,  # pyright: ignore[reportArgumentType]
        seed=None if noise is None else SEED,
        **_run_keywords(),
    )


CAPILLARY_GRID = FieldGrid.from_limits(LENGTH, 800e-9, (400e-9, 1.6e-6), 300e-15)
"""A small field grid for the capillary routes."""


def _capillary(noise: str | None, **overrides: Any) -> Simulation:
    """Return a helium-filled capillary on the shared small grid."""
    arguments = {
        "wavelength": 800e-9,
        "grid": CAPILLARY_GRID,
        "fwhm": 30e-15,
        "energy": 1e-5,
        "plasma": False,
        "raman": False,
        "noise": noise,
        "seed": None if noise is None else SEED,
        **_run_keywords(),
    } | overrides
    radius = arguments.pop("radius", 100e-6)
    pressure = arguments.pop("pressure", 1.0)
    return Simulation.from_capillary(
        radius, LENGTH, "He", pressure, **{"noise": None, **arguments}
    )


def capillary_averaged(noise: str | None) -> Simulation:
    """Return the mode-averaged capillary at constant pressure."""
    return _capillary(noise)


def capillary_envelope(noise: str | None) -> Simulation:
    """Return the mode-averaged capillary on an envelope grid."""
    grid = EnvelopeGrid.from_limits(LENGTH, 800e-9, (400e-9, 1.6e-6), 300e-15)
    return _capillary(noise, grid=grid, envelope=True)


def capillary_multimode(noise: str | None) -> Simulation:
    """Return three capillary modes at constant pressure."""
    return _capillary(noise, modes=3)


def capillary_gradient(noise: str | None) -> Simulation:
    """Return the mode-averaged capillary with a pressure gradient."""
    return _capillary(noise, pressure=(1.0, 0.1))


def capillary_wall(noise: str | None, **overrides: Any) -> Simulation:
    """Return three modes beside the coherent wall: a constant coupled flow."""
    return _capillary(noise, modes=3, wall=CoherentWall(), **overrides)


def capillary_taper(noise: str | None, **overrides: Any) -> Simulation:
    """Return three modes along a radius taper with its default taper coupling."""
    radius = PiecewiseLinear.from_stages(
        (0.0, 0.3 * LENGTH, 0.7 * LENGTH, LENGTH), [100e-6, 100e-6, 80e-6, 80e-6]
    )
    return _capillary(noise, modes=3, radius=radius, **overrides)


GENERAL_GRID = FieldGrid.from_limits(LENGTH, 835e-9, (815e-9, 860e-9), 60e-15)
"""The general modal route's grid: a narrow band, so the guide's table is cheap."""


def _step_index_guide() -> ModalGuide:
    """Return one HE11 channel of a 1.5 um strand with a Kerr core."""
    core, cladding = IndexMaterial(1.45), IndexMaterial(1.0)
    mode = StepIndexMode(
        1.5e-6,
        core=1.45,
        cladding=1.0,
        profile_wavelength=835e-9,
        kind="HE",
        n=1,
        m=1,
        parity="even",
    )
    regions = (
        MaterialRegion(
            "core", 0.0, mode.core_radius, core, (MaterialKerr(chi3=2.2e-22),)
        ),
        MaterialRegion("cladding", mode.core_radius, None, cladding),
    )
    guide = ModalGuide.from_step_index(
        (mode,), core=core, cladding=cladding, regions=regions
    )
    provider = guide.field_provider
    active = GENERAL_GRID.omega[GENERAL_GRID.active_mask]
    lo, hi = float(active[0]), float(active[-1])
    return ModalGuide.from_provider(
        provider,  # pyright: ignore[reportArgumentType]
        np.linspace(0.99 * lo, 1.01 * hi, 9),
        nodes=provider.node_rule(0.99 * lo, n_r=16),  # pyright: ignore[reportOptionalMemberAccess]
    )


def general_constant(noise: str | None) -> Simulation:
    """Return the constant step-index guide on the general modal route."""
    return Simulation.from_waveguide(
        (),
        LENGTH,
        provider=_step_index_guide(),
        grid=GENERAL_GRID,
        wavelength=835e-9,
        fwhm=20e-15,
        energy=1e-12,
        noise=noise,  # pyright: ignore[reportArgumentType]
        seed=None if noise is None else SEED,
        **_run_keywords(),
    )


GRIN_GRID = FieldGrid.from_limits(LENGTH, 1.03e-6, (1.0e-6, 1.06e-6), 100e-15)
"""The moving graded-index guide's grid."""


def general_moving(noise: str | None, **overrides: Any) -> Simulation:
    """Return a linearly tapering graded-index guide: moving maps, a coupled flow."""
    provider = GradedIndexProvider(
        permittivity=PowerLawPermittivity(IndexMaterial(1.45), 0.005),
        exterior=IndexMaterial(1.45 * np.sqrt(1.0 - 2.0 * 0.005)),
        radius=25e-6,
        family="LP",
        count=2,
        elements=32,
        extent=2.0,
        core_responses=(MaterialKerr(chi3=2.2e-22),),
    )
    provider = dataclasses.replace(provider, radius=Linear(25e-6, 24e-6, LENGTH))
    active = GRIN_GRID.omega[GRIN_GRID.active_mask]
    knots = np.linspace(0.99 * float(active[0]), 1.01 * float(active[-1]), 13)
    guide = ModalGuide.from_provider(
        provider,
        knots,
        nodes=provider.node_rule(float(knots[0]), 0.0, n_r=2),
        sections=1,
    )
    arguments = {
        "wavelength": 1.03e-6,
        "fwhm": 60e-15,
        "energy": 1e-12,
        "noise": noise,
        "seed": None if noise is None else SEED,
        **_run_keywords(),
    } | overrides
    return Simulation.from_waveguide(
        (), LENGTH, provider=guide, grid=GRIN_GRID, **{"noise": None, **arguments}
    )


SPATIAL_GRID = FieldGrid.from_limits(LENGTH, 800e-9, (600e-9, 1.2e-6), 150e-15)
"""The free-space routes' field grid."""


def _argon() -> tuple[SpatialMedium, list[object]]:
    """Return an argon medium and its Kerr response without the harmonic."""
    return SpatialMedium("Ar", 1.0), [
        KerrResponse(gamma3("Ar", wavelength=800e-9), thg=False)
    ]


def _spatial_pulse() -> SpatialPulse:
    """Return a 30 fs, 3 nJ Gaussian beam of 80 um waist."""
    return SpatialPulse(
        GaussianPulse(wavelength=800e-9, fwhm=30e-15, energy=3e-9), 80e-6
    )


def radial(noise: str | None) -> Simulation:
    """Return the radial free-space route, 32 Hankel nodes."""
    medium, responses = _argon()
    return Simulation.from_free(
        SPATIAL_GRID,
        RadialGrid(6e-4, 32),
        medium,
        responses,
        _spatial_pulse(),
        settings=_spatial_settings(),
        noise=noise,  # pyright: ignore[reportArgumentType]
        seed=None if noise is None else SEED,
    )


def cartesian(noise: str | None) -> Simulation:
    """Return the Cartesian free-space route on a 12 x 16 plane."""
    medium, responses = _argon()
    return Simulation.from_free(
        SPATIAL_GRID,
        FreeGrid(3e-4, 12, 4e-4, 16, collar_fraction=0),
        medium,
        responses,
        _spatial_pulse(),
        settings=_spatial_settings(),
        noise=noise,  # pyright: ignore[reportArgumentType]
        seed=None if noise is None else SEED,
    )


def line(noise: str | None) -> Simulation:
    """Return the line free-space route on 16 points."""
    medium, responses = _argon()
    return Simulation.from_free(
        SPATIAL_GRID,
        LineGrid(3e-4, 16, collar_fraction=0),
        medium,
        responses,
        _spatial_pulse(),
        settings=_spatial_settings(),
        noise=noise,  # pyright: ignore[reportArgumentType]
        seed=None if noise is None else SEED,
    )


class NoKeywordError(Exception):
    """The route's constructor offers no keyword for the variant's noise model."""


def planar(noise: str | None) -> Simulation:
    """Return the hybrid planar route: two slab modes of an argon gap, 8 y points."""
    if noise is not None:
        raise NoKeywordError("Simulation.from_planar takes no noise keyword")
    grid = EnvelopeGrid.from_limits(LENGTH, 800e-9, (650e-9, 1000e-9), 600e-15)
    half_gap = 63.5e-6
    modes = [SlabMode(half_gap, "Ar", 1.0, order=p) for p in (1, 3)]
    pulse = PlanarPulse(
        GaussianPulse(wavelength=800e-9, fwhm=100e-15, energy=1e-3),
        400e-6,
        waist_x=0.735 * half_gap,
    )
    return Simulation.from_planar(
        grid,
        PlanarGrid(modes, 1e-3, 8),
        [KerrResponse(gamma3("Ar", wavelength=800e-9), thg=False)],
        pulse,
        settings=_spatial_settings(),
    )


ROUTES: dict[str, Callable[[str | None], Simulation]] = {
    "gnlse": gnlse,
    "capillary (mode-averaged)": capillary_averaged,
    "capillary (envelope)": capillary_envelope,
    "capillary (multimode)": capillary_multimode,
    "capillary (pressure gradient)": capillary_gradient,
    "general guide (constant)": general_constant,
    "general guide (moving)": general_moving,
    "radial": radial,
    "cartesian": cartesian,
    "line": line,
    "planar": planar,
    "capillary (coherent wall)": capillary_wall,
    "capillary (taper coupling)": capillary_taper,
}
"""Each route's builder, which takes the noise model."""


def catalogue() -> tuple[Row, ...]:
    """Return every row of the parity catalogue, their ids unique."""
    from backends import (  # noqa: PLC0415
        axis_plasma_rows,
        column_rows,
        crystal_low_storage_rows,
        crystal_remaining_rows,
        crystal_rows,
        crystal_statistics_rows,
        dispersive_rows,
        driver_rows,
        flow_rows,
        free_rows,
        general_rows,
        geometry_rows,
        ladder_rows,
        mixture_rows,
        optmat_rows,
        planar_rows,
        plasma_rows,
        session_rows,
        vector_raman_rows,
    )

    rows = (
        *dispersive_rows.rows(),
        *optmat_rows.rows(),
        *plasma_rows.rows(),
        *column_rows.rows(),
        *free_rows.rows(),
        *planar_rows.rows(),
        *geometry_rows.rows(),
        *session_rows.rows(),
        *general_rows.rows(),
        *mixture_rows.rows(),
        *ladder_rows.rows(),
        *flow_rows.rows(),
        *driver_rows.rows(),
        *axis_plasma_rows.rows(),
        *vector_raman_rows.rows(),
        *crystal_rows.rows(),
        *crystal_statistics_rows.statistics_rows(),
        *crystal_remaining_rows.remaining_rows(),
        *crystal_low_storage_rows.catalogue_rows(),
    )
    assert len({row.id for row in rows}) == len(rows)
    return rows


type ControlRow = WeightedRow | ResumedRow
"""A control row (``backends/crystal_control_rows.py``)."""


def control_id(row: ControlRow) -> str:
    """Return a control row's id: ``"crystal "`` and its name."""
    return f"crystal {row.name}"


def control_rows() -> tuple[ControlRow, ...]:
    """Return the crystal route's control rows: the weighted, then the resumed rows.

    Each has a ``name`` and a ``build()`` of the row's problem and request; their ids
    (:func:`control_id`) are unique and none is a catalogue row's.
    """
    from backends import crystal_control_rows  # noqa: PLC0415

    rows = (
        *crystal_control_rows.weighted_rows(),
        *crystal_control_rows.resumed_rows(),
    )
    ids = {control_id(row) for row in rows}
    assert len(ids) == len(rows)
    return rows


DEVICE_EXCLUDED: dict[str, str] = {
    "crystal cutoff line temporal split resumed": (
        "at the device's rounding envelope the split's mask removal at the resume "
        "plane is about 46 account bounds, under the 100 the premise asks of a channel "
        "the comparison must see; the record's restore is host code, which the row "
        "holds on a CPU build"
    ),
    "crystal cutoff cartesian temporal split resumed": (
        "at the device's rounding envelope the split's mask removal at the resume "
        "plane is about 32 account bounds, under the 100 the premise asks of a channel "
        "the comparison must see; the record's restore is host code, which the row "
        "holds on a CPU build"
    ),
}
"""Crystal rows a device build does not run, by id, each with its reason: the premise
the row's comparison needs, evaluated at the device's bound (``bounds.ladder_bound``'s
envelope), does not hold there. Every catalogue row runs on a device; of the control
rows, the two resumed rows under the split with a cutoff do not, so no resumed start
under the split runs on a device."""


def device_control_rows() -> tuple[ControlRow, ...]:
    """Return the control rows a device build runs: :func:`control_rows` but those
    :data:`DEVICE_EXCLUDED` names."""
    return tuple(
        row for row in control_rows() if control_id(row) not in DEVICE_EXCLUDED
    )


def crystal_row_ids() -> frozenset[str]:
    """Return the id of every crystal row: the catalogue's and the control rows'.

    A catalogue row is the crystal route's when its id starts ``"crystal "``, as every
    crystal family names its rows and no other family does.
    """
    rows = {row.id for row in catalogue() if row.id.startswith("crystal ")}
    controls = {control_id(row) for row in control_rows()}
    assert not rows & controls
    return frozenset(rows | controls)
