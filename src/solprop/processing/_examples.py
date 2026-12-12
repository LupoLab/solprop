# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Synthetic saved runs, so that the examples in this package stay short.

Documentation and testing helpers: the pulse is a Gaussian built by
:mod:`solprop.pulses` and carried along ``z`` by the closed-form phase of pure
group-velocity dispersion, which is the one propagation whose answer is known exactly
and needs no solver. Everything in :mod:`solprop.processing` and :mod:`solprop.plotting`
can therefore show a runnable example without importing a backend. Only
:func:`example_output` is public, as :func:`solprop.processing.example_output`, so that
the guide's snippets run as written; the others serve the package's own examples.
"""

import dataclasses

import numpy as np
from jaxtyping import Complex

from solprop.constants import EPS0, C
from solprop.fourier import energy_weights
from solprop.grid import EnvelopeGrid, FieldGrid, TimeGrid
from solprop.modes.guide import ModalGuide
from solprop.modes.protocol import ChannelLabel
from solprop.output.memory import MemoryOutput
from solprop.output.metadata import RunMetadata
from solprop.output.records import (
    GridRecord,
    ModeRecord,
    SavedPlane,
    StepperRecord,
    StepStats,
)
from solprop.pulses import GaussianPulse
from solprop.stats import (
    GENERAL_MODAL_ACCESSORS,
    StatsSpec,
    collect,
    default_spec,
)
from solprop.translate.modal_tables import ModalTransformTables

__all__ = [
    "example_crystal_output",
    "example_general_output",
    "example_general_run",
    "example_grid",
    "example_output",
    "gvd_phase",
]

_WAVELENGTH = 800e-9
"""Central wavelength of the example pulse, m."""

_FWHM = 30e-15
"""Intensity full width at half maximum of the example pulse, s."""

_ENERGY = 1e-6
"""Energy of the example pulse, J."""

_LENGTH = 0.1
"""Propagation length of the example run, m."""

_TRANGE = 400e-15
"""Time window of the example grids, s."""

_ROWS_PER_PLANE = 3
"""Between-planes statistics rows the example run records per plane."""

_LIMITS = (400e-9, 2e-6)
"""Wavelength limits of the example grids, m."""


def example_grid(kind: str = "envelope") -> TimeGrid:
    """Return the small grid the synthetic runs are built on.

    - ``kind``: which spectral layout to build.
    - Returns: a grid over 400 nm to 2 um with a 400 fs window, small enough for a
      doctest.
    """
    if kind == "field":
        return FieldGrid.from_limits(_LENGTH, _WAVELENGTH, _LIMITS, _TRANGE)
    return EnvelopeGrid.from_limits(_LENGTH, _WAVELENGTH, _LIMITS, _TRANGE)


def gvd_phase(
    grid: TimeGrid, beta2: float, z: float
) -> Complex[np.ndarray, " n_omega"]:
    """Return the propagator of pure group-velocity dispersion, in the FFT convention.

    In the co-moving frame the linear operator keeps only the quadratic term of the
    dispersion relation, so ``D = -i beta2 (omega - omega0)^2 / 2`` and the stored
    spectrum is multiplied by ``exp(D z)`` (``conventions.md`` section 2). A Gaussian of
    duration ``tau0`` then has the closed form
    ``tau(z) = tau0 sqrt(1 + (beta2 z / tau0^2)^2)``.

    - ``beta2``: Group-velocity dispersion, s^2/m.
    - ``z``: propagation distance, m.
    - Returns: the phasor, shape ``(n_omega,)``, multiplying an internal-convention
      spectrum.
    """
    return np.exp(-0.5j * beta2 * (grid.omega - grid.omega0) ** 2 * z)


def example_output(
    kind: str = "envelope",
    *,
    n_modes: int = 1,
    n_pol: int = 1,
    n_z: int = 5,
    with_stats: bool = True,
    with_step_stats: bool = False,
) -> MemoryOutput:
    """Return a synthetic run: a Gaussian broadened by pure dispersion.

    The group-velocity dispersion is chosen so that the pulse doubles its duration over
    the length, which makes every plot and every metric change visibly from plane to
    plane. Modes and polarisation components carry the same pulse at decreasing
    amplitude, so a modal sum differs from any single mode.

    Parameters
    ----------
    kind : {'envelope', 'field'}
        Which spectral layout to build the run on.
    n_modes : int
        Number of propagated modes.
    n_pol : int
        Number of polarisation components, 1 or 2.
    n_z : int
        Number of saved planes, spread evenly from 0 to the grid's length.
    with_stats : bool
        Whether to record the default statistics at each plane.
    with_step_stats : bool
        Whether to record the same statistics *between* planes too, as a run with a
        periodic subset does, so that a reader of the channel has something to read.

    Returns
    -------
    solprop.output.memory.MemoryOutput
        An opened handler holding ``n_z`` planes.

    Examples
    --------
    >>> from solprop.processing import example_output
    >>> output = example_output(n_modes=2)
    >>> output.n_saved, output["field"].shape[1:3]
    (5, (2, 1))
    """
    grid = example_grid(kind)
    # tau0 is the 1/e half-width of the field; the closed form of the broadening is
    # written in terms of it rather than of the intensity FWHM.
    tau0 = _FWHM / (2.0 * np.sqrt(np.log(2.0)))
    beta2 = np.sqrt(3.0) * tau0**2 / _LENGTH
    simulation_kind = "multimode" if n_modes > 1 else "mode_averaged"
    metadata = RunMetadata(
        grid=GridRecord.from_grid(grid),
        modes=tuple(
            ModeRecord(
                kind="solprop.modes.capillary.MarcatiliMode",
                effective_area=0.5e-8 / (index + 1),
                configuration={"index": index},
            )
            for index in range(n_modes)
        ),
        simulation_kind=simulation_kind,
        configuration={"beta2": beta2},
        stepper=StepperRecord(tableau="DOPRI5", controller={"rtol": 1e-8, "atol": 0.0}),
    )
    seed = _seed_field(grid, n_modes, n_pol)
    spec = default_spec(simulation_kind)
    output = MemoryOutput()
    output.open(metadata)
    planes = np.linspace(0.0, _LENGTH, n_z)
    for index, z in enumerate(planes):
        field = seed * gvd_phase(grid, beta2, float(z))
        plane = SavedPlane(z=float(z), field=field)
        if with_stats:
            plane = SavedPlane(
                z=float(z), field=field, stats=collect(spec, grid, plane)
            )
        if with_step_stats and index:
            plane = dataclasses.replace(
                plane,
                step_stats=_example_rows(
                    grid, spec, seed, beta2, float(planes[index - 1]), float(z)
                ),
            )
        output.save(plane)
    return output


def example_general_output(n_z: int = 3) -> MemoryOutput:
    """Return a synthetic **general modal** run, for the general modal accessors.

    The same closed-form dispersion as :func:`example_output`, with the record of a
    general modal guide bolted on: one labelled channel, a table, metric and guide
    identity, an active band and the accessor list a three-component basis admits.
    Nothing here solves a provider -- building a real guide costs half a second --
    so the reconstruction accessors, which need the reference arrays themselves,
    are exercised by the tests and not by a doctest.

    Its ``tables`` and ``guide`` blocks are therefore deliberate **subsets** of
    what :func:`solprop.translate.general.modal_identity` writes: enough for the
    label, printing and energy examples, and not an identity a reconstruction
    could be checked against. A reconstruction offered this record is refused as
    incomplete by :mod:`solprop.processing.modal`, which is where that branch is
    exercised.
    """
    grid = example_grid("field")
    tau0 = _FWHM / (2.0 * np.sqrt(np.log(2.0)))
    beta2 = np.sqrt(3.0) * tau0**2 / _LENGTH
    label = ChannelLabel("HE", 1, 1, "even", None, "HE1,1:even")
    metadata = RunMetadata(
        grid=GridRecord.from_grid(grid),
        modes=(
            ModeRecord(
                kind="solprop.modes.guide.ProviderChannelMode",
                effective_area=1.2e-11,
                configuration={"channel": 0},
                label=dict(label.as_mapping()),
            ),
        ),
        simulation_kind="multimode",
        configuration={"beta2": beta2},
        stepper=StepperRecord(tableau="DOPRI5", controller={"rtol": 1e-8, "atol": 0.0}),
        modal={
            "basis": "general_modal",
            "n_components": 3,
            "n_channels": 1,
            "channels": [dict(label.as_mapping())],
            "tables": {
                "model_id": "example-guide",
                "gauge_id": "analytic-real-transverse",
                "policy_id": "dense-knots-cubic-frequency",
                "n_modes": 1,
            },
            "metric": {
                "kind": "identity",
                "gauge_id": "analytic-real-transverse",
                "certificate_id": "sampled-gram",
                "defect": 1e-8,
                "budget": 1e-6,
            },
            "responses": None,
            "guide": {
                "provider": {"model": "bound-step-index"},
                "sampling": {"n_knots": 13, "n_nodes": 432, "profile_error": 4.0e-5},
                "regions": [{"name": "core"}, {"name": "cladding"}],
            },
            "frame": "shared co-moving",
            "power_weight": "constant",
            "active_band": [
                float(grid.omega[grid.active_mask][0]),
                float(grid.omega[grid.active_mask][-1]),
            ],
            "noise_reference_basis": None,
            "accessors": sorted(GENERAL_MODAL_ACCESSORS),
        },
    )
    seed = _seed_field(grid, 1, 1)
    spec = StatsSpec(names=("omega0", "physical_energy", "analytic_flux"))
    output = MemoryOutput()
    output.open(metadata)
    for z in np.linspace(0.0, _LENGTH, n_z):
        field = seed * gvd_phase(grid, beta2, float(z))
        plane = SavedPlane(z=float(z), field=field)
        output.save(
            SavedPlane(z=float(z), field=field, stats=collect(spec, grid, plane))
        )
    return output


def example_general_run() -> tuple[MemoryOutput, ModalTransformTables, ModalGuide]:
    """Return a **real** general modal run, with the tables and guide it was run on.

    The one example here that solves and propagates, for the accessors that need
    the reference arrays and not only the record: one ``LP_01`` channel of a
    parabolic graded-index fibre (25 um core, contrast 0.0095, a Kerr core) sampled
    at nine knots on a coarse 16-element rule, and two 5 um steps on
    ``numpy_ref`` with two saved planes. About a second, most of it the run's
    first compilation of its plans.

    - Returns: the opened in-memory output, the
      :class:`~solprop.translate.modal_tables.ModalTransformTables` rebuilt from the
      guide, and the :class:`~solprop.modes.guide.ModalGuide` itself.
    """
    # Imported here: this module is otherwise backend-free, and only this helper
    # solves a provider and runs a propagation.
    from solprop.driver import Simulation  # noqa: PLC0415
    from solprop.modes import (  # noqa: PLC0415
        GradedIndexProvider,
        IndexMaterial,
        MaterialKerr,
        PowerLawPermittivity,
    )
    from solprop.translate.general import general_modal_route  # noqa: PLC0415

    wavelength, length, contrast = 1.03e-6, 1e-5, 0.0095
    grid = FieldGrid.from_limits(length, wavelength, (1.0e-6, 1.06e-6), 400e-15)
    provider = GradedIndexProvider(
        permittivity=PowerLawPermittivity(IndexMaterial(1.45), contrast),
        exterior=IndexMaterial(1.45 * np.sqrt(1.0 - 2.0 * contrast)),
        radius=25e-6,
        family="LP",
        count=1,
        elements=16,
        extent=2.0,
        core_responses=(MaterialKerr(n2=2.7e-20, at=wavelength),),
    )
    active = grid.omega[grid.active_mask]
    knots = np.linspace(0.99 * float(active[0]), 1.01 * float(active[-1]), 9)
    guide = ModalGuide.from_provider(
        provider,
        knots,
        nodes=provider.node_rule(float(knots[0]), 0.0, n_r=2, n_theta=2),
    )
    simulation = Simulation.from_waveguide(
        (),
        length,
        provider=guide,
        grid=grid,
        wavelength=wavelength,
        # Narrow enough to sit inside the 1.00-1.06 um band.
        fwhm=100e-15,
        energy=1e-12,
        dz_max=length / 2,
        dz_init=length / 2,
        n_save=2,
        backend="numpy_ref",
    )
    output = simulation.run(progress="none")
    assert isinstance(output, MemoryOutput)
    tables = general_modal_route(
        guide, grid, z_max=length, omega_reference=float(grid.omega0)
    ).tables
    return output, tables, guide


def example_crystal_output() -> MemoryOutput:
    """Return a crystal run's handler with one plane, the launch, for the examples.

    A plane wave in a uniaxial crystal of constant indices 1.6 and 1.5, cut at 0.5
    rad, a Gaussian pulse on both branches; the record is the one
    :func:`solprop.driver.crystal_record.crystal_record` writes. Nothing is solved:
    the entrance plane is the launch, saved with its ``energy`` statistic, J/m^2,
    ``(eps0 c / 2) sum |a|^2`` with the field grid's energy weights (the plane wave's
    one column has weight 1), as the run's collector forms it (SEP 8 section 6.5).
    """
    # Imported here: a documentation fixture of the run's own builders.
    from solprop.crystal import (  # noqa: PLC0415
        CrystalFrame,
        CrystalMedium,
        CrystalOrientation,
        CrystalThresholds,
    )
    from solprop.driver.crystal_record import crystal_record  # noqa: PLC0415
    from solprop.driver.metadata import metadata_for  # noqa: PLC0415
    from solprop.grid import PlaneWaveGrid  # noqa: PLC0415
    from solprop.physdata import SellmeierGlass  # noqa: PLC0415
    from solprop.stepper import PIController  # noqa: PLC0415
    from solprop.translate.crystal_assembly import assemble_crystal  # noqa: PLC0415
    from solprop.translate.routes import crystal_tables_of  # noqa: PLC0415

    def constant(index: float) -> SellmeierGlass:
        return SellmeierGlass(
            name="test",
            source="constant",
            wavelength_range=(2e-7, 5e-6),
            citation="a dispersionless index",
            poles=((index**2 - 1.0, 0.0),),
        )

    medium = CrystalMedium.uniaxial(
        ordinary=constant(1.6),
        extraordinary=constant(1.5),
        chi2=np.zeros((3, 6)),
        form="d",
        source="no tensor",
        symmetry_tolerance=0.0,
    )
    orientation = CrystalOrientation.from_wave_normal(0.5, 0.0)
    thresholds = CrystalThresholds(  # illustrative values: SEP 8 sets none yet
        cutoff_fraction=0.05,
        separation_margin=1e-3,
        angular_margin=0.05,
        birefringence_tolerance=1e-4,
        n_band_samples=16,
        anchor_tolerance=1e-3,
        sign_bound=0.5,
        product_margin=0.5,
    )
    grid = FieldGrid.from_limits(1e-4, 1e-6, (5e-7, 2e-6), 1e-13)
    space = PlaneWaveGrid()
    carrier = 2.0 * np.pi * C / 1e-6
    spectrum = np.exp(-(((grid.omega - carrier) / 1e14) ** 2)) * grid.active_mask
    launch = np.stack([spectrum, 0.5 * spectrum])[np.newaxis].astype(complex)
    problem, request = assemble_crystal(
        grid,
        space,
        medium,
        orientation,
        launch,
        frame=CrystalFrame.direct(5e-9),
        thresholds=thresholds,
        controller=PIController(rtol=1e-8, atol=1e-14),
        save_planes=[1e-4],
        dz_max=1e-4,
        dz_init=1e-5,
    )
    tables = crystal_tables_of(problem.route)
    assert tables is not None
    record = crystal_record(
        problem,
        tables,
        medium=medium,
        orientation=orientation,
        space=space,
        feedback_omega=None,
        mask_warning=None,
    )
    output = MemoryOutput()
    output.open(metadata_for(problem, request, grid, crystal=record))
    weights = energy_weights(grid.n_omega, grid.dt, kind="field")
    energy = 0.5 * EPS0 * C * float(np.sum(np.abs(launch) ** 2 * weights))
    output.save(SavedPlane(z=0.0, field=launch, stats={"energy": np.array(energy)}))
    return output


def _example_rows(  # noqa: PLR0917 - called positionally
    grid: TimeGrid,
    spec: StatsSpec,
    seed: Complex[np.ndarray, "n_modes n_pol n_omega"],
    beta2: float,
    start: float,
    end: float,
) -> StepStats:
    """Return the between-planes rows of one plane, on a few steps inside it.

    The same statistics the plane records, evaluated at intermediate positions, which
    is what a real run's channel holds -- there the backend evaluates them inside its
    own step loop, here the closed-form propagation stands in for one.

    - ``beta2``: Group-velocity dispersion, s^2/m.
    - ``start``: position of the previous plane, m.
    - ``end``: position of this plane, m.
    """
    positions = np.linspace(start, end, _ROWS_PER_PLANE + 1)[1:]
    rows = [
        collect(
            spec,
            grid,
            SavedPlane(z=float(z), field=seed * gvd_phase(grid, beta2, float(z))),
        )
        for z in positions
    ]
    return StepStats(
        z=positions,
        step=np.arange(_ROWS_PER_PLANE),
        values={name: np.stack([row[name] for row in rows]) for name in spec.names},
    )


def _seed_field(
    grid: TimeGrid, n_modes: int, n_pol: int
) -> Complex[np.ndarray, "n_modes n_pol n_omega"]:
    """Return the input plane: one Gaussian per mode and polarisation component.

    - Returns: stored spectrum, shape ``(n_modes, n_pol, n_omega)``, internal
      convention.
    """
    pulse = GaussianPulse(wavelength=_WAVELENGTH, fwhm=_FWHM, energy=_ENERGY)
    one = pulse.build(grid)
    # Each mode and polarisation carries a weaker copy, so that no reduction over either
    # axis can be mistaken for a single component.
    weights = np.array(
        [[1.0 / ((m + 1) * (p + 1)) for p in range(n_pol)] for m in range(n_modes)]
    )
    return one[0, 0] * weights[:, :, np.newaxis]
