# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Declare immutable benchmark workloads without importing their builders.

Every case is a complete guide run with its interface's default integrator and
tolerances (SEP 37; the ``sep8`` crystal cases fix theirs), a fixed noise seed (the
N = 3 soliton runs noiseless) and the native backend unless asked otherwise (SEP 38).
The ``tracking`` set is what ``python -m benchmarks track`` times by default; every
other case runs only when named.
The ``sep47`` set is SEP 47 section 7.2's matrix of short windows: each case holds the
events it measures (periodic rows, snapshots, repeated inputs, saved or field-free
planes, a wide coupled flow) and finishes in seconds. The ``sep8`` set is SEP 8
section 6.8's crystal route on ten fixed steps; no test builds one of its cases at its
declared size.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from benchmarks.records import Record, SuiteError, identity

__all__ = [
    "CASES",
    "CRYSTAL_LENGTH",
    "CRYSTAL_MARCHES",
    "CRYSTAL_VARIANTS",
    "SEED",
    "SETS",
    "STEPPERS",
    "TRACKING",
    "WIDTHS",
    "Case",
    "select",
]

SETS = (
    "tracking",
    "modal-capillary",
    "free-space",
    "mode-averaged",
    "advanced",
    "backend-exercise",
    "sep47",
    "sep55",
    "sep57",
    "general-envelope",
    "sep8",
)
TRACKING = "tracking"
STEPPERS = ("default", "multistep", "multistep-interaction", "rk")
WIDTHS = ("1", "production")
SEED = 20261027
"""The noise seed every case fixes, so that its repeats take the same steps."""
WORKLOADS = ("run", "with_input", "scan")
OUTPUTS = ("memory", "hdf5")
_OPTIONAL = {
    "workload": "run",
    "output": "memory",
    "snapshots": None,
    "own_integrator": False,
    "backends": None,
}
"""Definition fields added after the history began, left out of a digest at their
defaults so that the cases before them keep theirs."""


@dataclass(frozen=True)
class Case:
    """Name one complete workload, how it is observed and what it costs.

    Attributes
    ----------
    name : str
        Registry key; a changed definition keeps the name and raises `revision`.
    revision : int
        Definition revision; history rows compare only within one.
    sets : tuple of str
        Selection groups; ``tracking`` puts the case in the default run.
    interface : str
        The ``prop_*`` interface whose defaults the case runs with. ``"prop_radial"``
        is ``prop_free`` on a radial grid: the label the tracked definitions were
        recorded with, kept so that their digests do not change.
    builder : str
        Builder family in ``benchmarks.builders``.
    length : float
        Guide length in metres; a run propagates all of it.
    dimensions : tuple of int
        Main array sizes, for the plan only: the modes (and polarisations) or the
        transverse grid, then the time samples and those of the oversampled
        nonlinear grid, as the builder realises them.
    source : str
        Where the definition comes from.
    widths : tuple of str
        Thread widths the case runs at by default: ``"1"`` and ``"production"``.
    planes : int
        Evenly spaced observations, the last at `length`.
    fields : str
        ``"all"`` keeps every observed field, ``"planes"`` only the last, ``"none"``
        none: the planes are field-free (SEP 22).
    step : float or None
        A fixed step in metres; the case then runs its declared fixed schedule and
        admits no stepper override.
    cost : tuple of float or None
        Seconds per complete run at 1 and 16 threads, for the plan's estimate;
        ``None`` if unknown. Measured for the release on a 16-core Google Cloud
        c2d-highcpu-32 (AMD EPYC 7B13, one thread per core) by the tracking run, with
        the boundary monitor attached; `ctc`'s one-thread value is from a run without
        the monitor, which costs it nothing measurable.
    workload : str
        What one timed repetition is (SEP 47 section 7.2): ``"run"``, one run of the
        case; ``"with_input"``, three runs of it with other inputs through
        ``Simulation.with_input``; ``"scan"``, a four-point ``run_scan`` on ``Local``
        derived from the case with ``with_input``.
    output : str
        Where a ``"run"`` writes: ``"memory"`` or ``"hdf5"``, a file in the worker's
        scratch directory.
    snapshots : int or None
        ``None`` attaches no snapshot controller. Otherwise a ``"run"`` to HDF5 with
        ``step_planes=1`` and a ``SnapshotController``, which today needs both:
        ``0`` never requests a snapshot, ``k`` requests one after every ``k``-th
        accepted step.
    own_integrator : bool
        The case sets its integrator, and its name says which march it measures, so
        it admits no stepper override.
    backends : tuple of str or None
        The backends the case runs on; ``None``, every one. A plan on another backend
        leaves the case out and says why, so that a set holding it still runs whole.
    """

    name: str
    revision: int
    sets: tuple[str, ...]
    interface: str
    builder: str
    length: float
    dimensions: tuple[int, ...]
    source: str
    widths: tuple[str, ...] = WIDTHS
    planes: int = 11
    fields: str = "all"
    step: float | None = None
    cost: tuple[float | None, float | None] = (None, None)
    workload: str = "run"
    output: str = "memory"
    snapshots: int | None = None
    own_integrator: bool = False
    backends: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        """Refuse a workload, output or snapshot request the worker cannot run."""
        if self.workload not in WORKLOADS or self.output not in OUTPUTS:
            raise SuiteError(f"{self.name}: unknown workload or output")
        if self.fields not in ("all", "planes", "none"):
            raise SuiteError(f"{self.name}: unknown field retention {self.fields}")
        if self.snapshots is not None and (
            self.workload != "run" or self.output != "hdf5" or self.snapshots < 0
        ):
            raise SuiteError(f"{self.name}: snapshots need a run to HDF5")

    @property
    def tracked(self) -> bool:
        """Whether the default ``track`` selection includes the case."""
        return TRACKING in self.sets

    def runs_on(self, backend: str) -> bool:
        """Whether the case runs on `backend` (:attr:`backends`)."""
        return self.backends is None or backend in self.backends

    @property
    def steppers(self) -> tuple[str, ...]:
        """Stepper choices the case admits; a fixed schedule, or a case that sets
        its integrator, admits its own only."""
        if self.step is not None or self.own_integrator:
            return ("default",)
        return STEPPERS

    @property
    def digest(self) -> str:
        """Identify the definition, excluding selection groups and estimates."""
        record = asdict(self)
        for key in ("sets", "widths", "cost"):
            record.pop(key)
        for key, default in _OPTIONAL.items():
            if record[key] == default:
                record.pop(key)
        return identity(record)

    def configuration(
        self,
        stepper: str,
        width: int,
        backend: str = "native",
        fraction: float = 1.0,
        warmup: float = 0.02,
        *,
        device: bool = False,
        noise: str = "case",
        fft_size: str = "case",
    ) -> Record:
        """Resolve one measurement without constructing a scientific object.

        On a device build, `width` is the host's thread count and `device` says the
        native backend must run on the accelerator. ``noise="none"`` drops the case's
        noise and ``fft_size="pow2"`` rebuilds its time grid at a power of two
        (``benchmarks.builders.variant``).
        """
        if stepper not in self.steppers:
            raise SuiteError(f"{self.name} admits only {', '.join(self.steppers)}")
        if not 0 < fraction <= 1 or not 0 <= warmup < 1:
            raise SuiteError("length fraction must be in (0, 1], warm-up in [0, 1)")
        return {
            "case": self.name,
            "revision": self.revision,
            "case_hash": self.digest,
            "stepper": stepper,
            "threads": width,
            "backend": backend,
            "noise": noise,
            "fft_size": fft_size,
            "device": device,
            "stop": self.length * fraction,
            "fraction": fraction,
            "warmup": warmup,
            "planes": self.planes,
            "fields": self.fields,
        }


# Revision 2 of the envelope-grid cases (gnlse_raman_shock, gnlse_soliton,
# argon_blueshift_envelope and the Kerr beams): the default envelope oversampling
# (ffac 4) doubles the nonlinear response's fine grid. Their costs are revision 1's
# until the next release run measures them.
_TRACKED = (
    Case(
        "gnlse_raman_shock",
        2,
        ("tracking", "mode-averaged"),
        "prop_gnlse",
        "gnlse",
        0.15,
        (1, 16384, 32768),
        "Dudley, Genty and Coen, Rev. Mod. Phys. 78, 1135 (2006), section III: "
        "50 fs FWHM",
        cost=(49.9, 69.0),
    ),
    Case(
        "gnlse_soliton",
        2,
        ("tracking", "mode-averaged"),
        "prop_gnlse",
        "gnlse",
        1.3278075458959397,
        (1, 3072, 6144),
        "docs/introduction/tutorials/plot_02_soliton.py; one soliton period, noiseless",
        cost=(0.79, 0.80),
    ),
    Case(
        "rdw",
        1,
        ("tracking", "modal-capillary"),
        "prop_capillary",
        "capillary",
        1.5,
        (4, 5120, 10240),
        "He resonant dispersive wave, four resolved modes",
        cost=(18.1, 15.2),
    ),
    Case(
        "he_rdw_averaged",
        1,
        ("tracking", "mode-averaged"),
        "prop_capillary",
        "capillary",
        1.5,
        (1, 5120, 10240),
        "rdw on the mode-averaged route",
        cost=(2.49, 2.52),
    ),
    # 0.2 m and 160 nm-4 um, as SEP 37 phase 0 measured it, rather than the worked
    # example's 0.4 m and 300 nm edge.
    Case(
        "argon_blueshift",
        1,
        ("tracking", "modal-capillary"),
        "prop_capillary",
        "capillary",
        0.2,
        (1, 3200, 6400),
        "docs/examples/processes/plot_06_ionisation_blue_shift.py, shortened",
        cost=(44.8, 24.6),
    ),
    Case(
        "argon_blueshift_averaged",
        1,
        ("tracking", "mode-averaged"),
        "prop_capillary",
        "capillary",
        0.2,
        (1, 3200, 6400),
        "argon_blueshift on the mode-averaged route",
        cost=(10.5, 10.5),
    ),
    Case(
        "argon_blueshift_envelope",
        2,
        ("tracking", "modal-capillary"),
        "prop_capillary",
        "capillary",
        0.2,
        (1, 1728, 3456),
        "argon_blueshift on the envelope grid",
        cost=(2.38, 2.62),
    ),
    Case(
        "h2_raman_averaged",
        1,
        ("tracking", "mode-averaged"),
        "prop_capillary",
        "capillary",
        0.4,
        (1, 4608, 9216),
        "docs/examples/processes/plot_05_raman_self_frequency_shift.py, 10 bar",
        cost=(14.0, 15.2),
    ),
    # Three modes, 0.13 m, 2 ps and 220 nm-4 um: the definition SEP 37 phase 0
    # measured, shorter than the 0.3 m comb-to-continuum test case.
    Case(
        "ctc",
        1,
        ("tracking", "modal-capillary"),
        "prop_capillary",
        "capillary",
        0.13,
        (3, 10240, 20480),
        "H2 comb-to-continuum, three modes",
        widths=("production",),
        cost=(520.0, 226.3),
    ),
    Case(
        "radial_filament_256",
        2,
        ("tracking", "free-space"),
        "prop_radial",
        "spatial",
        0.03,
        (384, 864, 1728),
        "Ar filament with plasma, 384 radial nodes on 1.5 mm",
        planes=4,
        # Revision 2 (SEP 40): revision 1's release costs, 8.05 and 9.07 s, times the
        # ratio measured locally (1.51 at 1 thread, 1.53 at 16), until the next release
        # run measures it.
        cost=(12.2, 13.9),
    ),
    # A 2 cm guide, the window SEP 37 phase 0 measured, rather than the example's 0.1 m.
    Case(
        "grin_nonlinear",
        1,
        ("tracking", "advanced"),
        "prop_waveguide",
        "advanced",
        0.02,
        (4, 3072, 6144),
        "docs/examples/waveguides/plot_04_graded_index_multimode.py, 2 cm",
        widths=("production",),
        planes=5,
        cost=(None, 25.7),
    ),
    # Four 0.5 um steps: a fixed-step run costs the same per step, so four track the
    # work of a longer schedule.
    Case(
        "kerr_beam_384",
        2,
        ("tracking", "free-space"),
        "prop_free",
        "kerr",
        2e-6,
        (384, 384, 750, 1500),
        "fused-silica Kerr beam, four fixed RK4IP steps",
        widths=("production",),
        planes=1,
        fields="planes",
        step=0.5e-6,
        cost=(None, 29.4),
    ),
    Case(
        "kerr_beam_192",
        2,
        ("tracking", "free-space"),
        "prop_free",
        "kerr",
        2e-6,
        (192, 192, 384, 768),
        "fused-silica Kerr beam, four fixed RK4IP steps",
        widths=("1",),
        planes=1,
        fields="planes",
        step=0.5e-6,
        cost=(15.3, None),
    ),
)

_MODAL = (
    Case(
        "rdw_one_mode",
        1,
        ("modal-capillary",),
        "prop_capillary",
        "capillary",
        1.5,
        (1, 5120, 10240),
        "rdw with one resolved mode",
    ),
    Case(
        "ctc_reduced",
        1,
        ("modal-capillary",),
        "prop_capillary",
        "capillary",
        0.1,
        (1, 9216, 18432),
        "the reduced comb-to-continuum test case: the fundamental alone over 0.1 m "
        "on a 2 ps window",
    ),
    Case(
        "ctc_reduced_two_mode",
        1,
        ("modal-capillary",),
        "prop_capillary",
        "capillary",
        0.1,
        (2, 9216, 18432),
        "ctc_reduced with two resolved modes",
    ),
    Case(
        "h2_raman_6ps",
        1,
        ("modal-capillary",),
        "prop_capillary",
        "capillary",
        2.0,
        (1, 18432, 36864),
        "docs/examples/processes/plot_05_raman_self_frequency_shift.py; 6 ps window",
    ),
    Case(
        "h2_raman_6ps_averaged",
        1,
        ("mode-averaged",),
        "prop_capillary",
        "capillary",
        2.0,
        (1, 18432, 36864),
        "h2_raman_6ps on the mode-averaged route",
    ),
)

_FREE = (
    Case(
        "radial_filament_512",
        2,
        ("free-space",),
        "prop_radial",
        "spatial",
        0.03,
        (768, 864, 1728),
        "radial_filament_256 at twice the radial resolution",
    ),
    *(
        Case(
            f"cartesian_filament_{size}",
            1,
            ("free-space",),
            "prop_free",
            "spatial",
            0.03,
            (size, size, 864, 1728),
            "the Ar filament on a Cartesian grid",
        )
        for size in (128, 256)
    ),
    Case(
        "kerr_beam_768",
        1,
        ("free-space",),
        "prop_free",
        "kerr",
        3e-6,
        (768, 768, 750, 1500),
        "fused-silica Kerr beam, fixed RK4IP steps",
        planes=1,
        fields="planes",
        step=0.5e-6,
    ),
    Case(
        "line",
        1,
        ("free-space",),
        "prop_free",
        "spatial",
        0.08,
        (128, 576, 1152),
        "Ar Kerr beam on a line grid",
    ),
    Case(
        "planar",
        1,
        ("free-space",),
        "prop_planar",
        "spatial",
        0.05,
        (2, 32, 384, 768),
        "two-mode Ar slab",
    ),
    Case(
        "spatial_absorber",
        2,
        ("free-space",),
        "prop_radial",
        "spatial",
        0.08,
        (230, 576, 1152),
        "radial Kerr beam with a requested real-space collar (SEP 40), room 2.6 R",
    ),
)

_ADVANCED = (
    *(
        Case(
            name,
            1,
            ("advanced",),
            "prop_capillary",
            "advanced",
            2e-4,
            (4 if name == "vector_wall" else 3, 864, 1728),
            f"docs/tutorials/capillaries/{source}",
        )
        for name, source in (
            ("scalar_wall", "plot_07_coherent_wall.py"),
            ("vector_wall", "plot_09_vector_wall.py"),
            ("taper", "plot_08_coherent_wall_taper.py"),
            ("taper_wall", "plot_08_coherent_wall_taper.py"),
        )
    ),
    *(
        Case(name, 1, ("advanced",), "prop_waveguide", "advanced", length, size, source)
        for name, length, size, source in (
            ("step_index_pair", 1e-3, (2, 648, 1296), "nonlinear HE11 parity pair"),
            (
                "grin_linear",
                0.0007846800630498693,
                (2, 128, 256),
                "docs/tutorials/waveguides/plot_06_graded_index.py",
            ),
            (
                "moving_solid_guide",
                0.015,
                (2, 2560, 5120),
                "docs/examples/waveguides/plot_05_moving_solid_guide.py",
            ),
        )
    ),
)

_EXERCISES = tuple(
    Case(
        name,
        1,
        ("backend-exercise",),
        interface,
        "exercise",
        length,
        dimensions,
        source,
        planes=8 if name in ("dense_output", "far_field_stats") else 1,
        fields="planes" if name == "far_field_stats" else "all",
    )
    for name, interface, length, dimensions, source in (
        (
            "vector_raman",
            "prop_capillary",
            2e-4,
            (1, 2, 192, 384),
            "the vector Raman tutorial's circular pump and delayed probe",
        ),
        (
            "envelope_plasma",
            "prop_capillary",
            8e-6,
            (1, 1, 256, 512),
            "docs/tutorials/capillaries/plot_05_envelope_plasma.py",
        ),
        (
            "mixture_gradient",
            "prop_capillary",
            1.5,
            (1, 1, 576, 1152),
            "docs/guide/media/mixtures.md",
        ),
        (
            "dispersive_kerr",
            "prop_capillary",
            0.5,
            (1, 1, 1536, 3072),
            "docs/tutorials/capillaries/plot_11_dispersive_kerr.py",
        ),
        ("plasma_band", "prop_capillary", 1e-3, (2, 1, 576, 1152), "band plasma"),
        (
            "plasma_trapezoid",
            "prop_capillary",
            1e-3,
            (2, 1, 576, 1152),
            "trapezoid plasma",
        ),
        ("noise", "prop_gnlse", 1e-3, (1, 1, 1536, 3072), "modified-noise fibre"),
        ("dense_output", "prop_gnlse", 1.0, (1, 1, 1024, 2048), "dense output"),
        (
            "absorber_schemes",
            "prop_gnlse",
            1e-3,
            (1, 1, 1536, 3072),
            "split-step absorber",
        ),
        (
            "ordinary_stats",
            "prop_capillary",
            1e-3,
            (2, 1, 576, 1152),
            "ordinary statistics on two modes",
        ),
        (
            "far_field_stats",
            "prop_free",
            1e-3,
            (224, 64, 160, 320),
            "docs/tutorials/free_space/plot_07_far_field_statistics.py",
        ),
    )
)

# SEP 47 section 7.2: short windows that hold the events each measures, verified by
# the native adapter's counters (tests/test_benchmark_sessions.py). The fibre windows
# are 16 mm of gnlse_soliton (benchmarks/sessions.py).
_FIBRE = "gnlse_soliton's fibre and launch over 16 mm"
_SESSION = {
    "interface": "prop_gnlse",
    "builder": "session",
    "length": 0.016,
    "dimensions": (1, 3072, 6144),
    "planes": 2,
}
_SEP47 = (
    *(
        Case(
            f"stats_period1_{name}",
            1,
            ("sep47",),
            own_integrator=True,
            source=f"{_FIBRE}, an energy and peak-power row every accepted step, "
            f"{integrator}",
            **_SESSION,
        )
        for name, integrator in (("adams", "Multistep()"), ("rk", "RungeKutta()"))
    ),
    *(
        Case(
            f"snapshots_{name}",
            1,
            ("sep47",),
            source=f"{_FIBRE} to HDF5 with step_planes=1 and a snapshot controller "
            f"{requests}",
            output="hdf5",
            snapshots=every,
            **_SESSION,
        )
        for name, every, requests in (
            ("idle", 0, "never asked"),
            ("sparse", 8, "asked after every eighth accepted step"),
            ("every", 1, "asked at every accepted endpoint"),
        )
    ),
    Case(
        "with_input_repeat",
        1,
        ("sep47",),
        source=f"{_FIBRE}, three more inputs through Simulation.with_input",
        workload="with_input",
        **_SESSION,
    ),
    Case(
        "scan_local",
        1,
        ("sep47",),
        source=f"{_FIBRE}, four peak powers by with_input in run_scan on Local, "
        "field-free",
        workload="scan",
        fields="none",
        **_SESSION,
    ),
    *(
        Case(
            f"{base}_{kept}_{output}",
            1,
            ("sep47",),
            interface,
            "spatial",
            length,
            dimensions,
            f"{base}'s first {length * 1e3:g} mm, "
            f"{'every field kept' if kept == 'saved' else 'field-free planes'}, "
            f"to {'HDF5' if output == 'hdf5' else 'memory'}",
            planes=4,
            fields="all" if kept == "saved" else "none",
            output=output,
        )
        for base, interface, length, dimensions in (
            ("radial_filament_256", "prop_radial", 3e-3, (384, 864, 1728)),
            ("cartesian_filament_128", "prop_free", 1e-3, (128, 128, 864, 1728)),
        )
        for kept in ("saved", "free")
        for output in ("memory", "hdf5")
    ),
    *(
        Case(
            f"taper_flow_{modes}",
            1,
            ("sep47",),
            "prop_capillary",
            "advanced",
            4e-5,
            (modes, 288, 576),
            f"He capillary tapering from 50 to 48 um, taper coupling, {modes} modes: "
            f"{route}",
            planes=2,
        )
        for modes, route in (
            (4, "the native Adams march on the flow's eigenbasis route"),
            (17, "wider than 16 channels, the native Adams march's channel rows"),
        )
    ),
)

# SEP 55 section 6.2: the graded-index use case at the scale its first phase is held
# to. The step controller, not the declared dz_max of a tenth of the self-imaging
# period, sets the step here: about 3.1 um (long) and 12 um (wide) on solprop 0.4.x,
# measured on an AMD EPYC 7763. Each length is about ten such steps, the window the
# SEP's target is measured on; the grid keeps the collar of the 10 cm run
# (benchmarks.guides.grin_use_case).
_SEP55 = (
    Case(
        "grin_long",
        1,
        ("sep55",),
        "prop_waveguide",
        "advanced",
        3.1e-5,
        (2, 81920, 163840),
        "SEP 55 section 6.2 long: 26 um GRIN core, two LP0m channels, 40 ps window",
        widths=("production",),
        planes=2,
    ),
    Case(
        "grin_wide",
        1,
        ("sep55",),
        "prop_waveguide",
        "advanced",
        1.2e-4,
        (7, 12288, 24576),
        "SEP 55 section 6.2 wide: 100 um GRIN core, seven LP0m channels, 6 ps window",
        widths=("production",),
        planes=2,
    ),
)

# SEP 57 section 6.3: a graded-index fibre on a free-space grid, each case beside its
# twin without the profile on the same fixed schedule of ten intervals of z_p / 20
# (30.8 um), the use case's beam and time grids (benchmarks.index_profiles).
_SEP57_STEP = 3.0784839315733195e-05
_SEP57_SHAPES = {
    "index_radial": (200, 81920, 163840),
    "index_cartesian_128": (128, 128, 12288, 24576),
    "index_cartesian_128_envelope": (128, 128, 27648, 55296),
    "index_cartesian_128_envelope_raman": (128, 128, 27648, 55296),
}
_SEP57 = (
    *(
        Case(
            f"{name}{twin}",
            1,
            ("sep57",),
            "prop_free",
            "guide",
            10 * _SEP57_STEP,
            shape,
            "SEP 57 section 6.3: the fibre of section 2, ten intervals"
            + (", no profile" if twin else ""),
            planes=1,
            step=_SEP57_STEP,
            fields="planes",
        )
        for name, shape in _SEP57_SHAPES.items()
        for twin in ("", "_plain")
    ),
    Case(
        "index_radial_taper",
        1,
        ("sep57",),
        "prop_free",
        "guide",
        10 * _SEP57_STEP,
        (200, 81920, 163840),
        "SEP 57 section 6.3: the radial case on a radius taper",
        planes=1,
        step=_SEP57_STEP,
        fields="planes",
    ),
)

# #208: each SEP 55 case on its envelope grid, and the field grid's like-for-like twin
# with the same analytic-signal cubic at the smallest oversampling (ffac 2.2), over the
# same length (benchmarks.guides.GRIN_TWINS).
_TWIN_LABELS = {
    "envelope": "envelope grid, analytic cubic",
    "analytic": "field grid at ffac 2.2, analytic cubic",
}
_TWIN_SIZES = {
    "grin_long": {"envelope": (27648, 55296), "analytic": (55296, 55296)},
    "grin_wide": {"envelope": (4096, 8192), "analytic": (9216, 9216)},
}
_SEP55_TWINS = tuple(
    Case(
        f"{case.name}_{twin}",
        1,
        ("general-envelope",),
        case.interface,
        case.builder,
        case.length,
        (case.dimensions[0], *sizes),
        f"{case.source}; {_TWIN_LABELS[twin]}",
        widths=case.widths,
        planes=case.planes,
    )
    for case in _SEP55
    for twin, sizes in _TWIN_SIZES[case.name].items()
)

# SEP 8 section 6.8: the crystal route on ten equal steps over 0.1 mm, a line of 256
# nodes and a 64 x 64 plane of the same spacing, each under the embedded Runge-Kutta
# march and the low-storage one (the march in the name: the case sets its integrator).
# bare: no absorber, no monitor, energy alone; default: the driver's defaults; planes:
# default with a plane at every step; all: every statistic of the route and a
# mask_warning level, a plane at every step. The envelope grid's row is the
# reference's alone: native builds no envelope grid. The builder fixes the medium, the
# launch and the schedule (benchmarks.builders.crystal_inputs).
CRYSTAL_LENGTH = 1e-4
"""The crystal cases' length, m: ten equal steps of 10 um."""
CRYSTAL_VARIANTS = ("bare", "default", "planes", "all")
CRYSTAL_MARCHES = ("rk", "ls")
_CRYSTAL_SHAPES = {"line": (256, 4096, 8192), "cart": (64, 64, 2048, 4096)}
_CRYSTAL_HOLDS = {
    "bare": "no absorber, no monitor, energy alone, planes at the ends",
    "default": "the driver's defaults, planes at the ends",
    "planes": "the driver's defaults, a plane at every step",
    "all": "every crystal statistic and a mask_warning level, a plane at every step",
}
_CRYSTAL_MARCH_NAMES = {"rk": "RungeKutta()", "ls": "LowStorageRungeKutta()"}
_SEP8 = (
    *(
        Case(
            f"crystal_{kind}_{variant}_{march}",
            1,
            ("sep8",),
            "from_crystal",
            "crystal",
            CRYSTAL_LENGTH,
            shape,
            f"SEP 8 section 6.8: {'line' if kind == 'line' else 'Cartesian plane'}, "
            f"ten fixed steps under {_CRYSTAL_MARCH_NAMES[march]}; "
            f"{_CRYSTAL_HOLDS[variant]}",
            planes=1 if variant in ("bare", "default") else 10,
            fields="planes",
            own_integrator=True,
        )
        for kind, shape in _CRYSTAL_SHAPES.items()
        for variant in CRYSTAL_VARIANTS
        for march in CRYSTAL_MARCHES
    ),
    Case(
        "crystal_line_envelope_rk",
        1,
        ("sep8",),
        "from_crystal",
        "crystal",
        CRYSTAL_LENGTH,
        (256, 2048, 4096),
        "SEP 8 section 6.8: the line's default case on an envelope grid, ten fixed "
        "steps under RungeKutta(); numpy_ref only",
        planes=1,
        fields="planes",
        own_integrator=True,
        # Native builds no envelope grid: a native plan of the set leaves it out.
        backends=("numpy_ref",),
    ),
)

CASES = {
    case.name: case
    for case in (
        *_TRACKED,
        *_MODAL,
        *_FREE,
        *_ADVANCED,
        *_EXERCISES,
        *_SEP47,
        *_SEP55,
        *_SEP57,
        *_SEP55_TWINS,
        *_SEP8,
    )
}
CASES["smoke"] = Case(
    "smoke",
    1,
    (),
    "prop_gnlse",
    "smoke",
    1e-4,
    (1, 192, 384),
    "a short noiseless fibre for testing the runner; not a workload",
    planes=2,
)


def select(
    cases: tuple[str, ...] = (), sets: tuple[str, ...] = (), *, all_cases: bool = False
) -> tuple[Case, ...]:
    """Expand selectors in declared order; no selection means the tracking set."""
    if unknown := [name for name in cases if name not in CASES]:
        raise SuiteError(f"unknown case: {', '.join(unknown)}")
    if any(name not in SETS for name in sets):
        raise SuiteError("unknown set; use --all for every case")
    if all_cases:
        return tuple(case for case in CASES.values() if case.name != "smoke")
    selected = sets or (() if cases else (TRACKING,))
    return tuple(
        case
        for case in CASES.values()
        if case.name in cases or set(case.sets).intersection(selected)
    )
