# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""End-to-end rows of SEP 8 section 7 through ``Simulation.from_crystal``.

Each test builds its run with the public constructor and reads it back through
``solprop.processing.crystal``, on the reference backend:

- V-G3 (*Degeneracy refusal*, note 2): an isotropic medium, a uniaxial crystal at
  ``theta = 0``, an optic axis inside the degeneracy cone between the directions the
  transverse grid samples, and BBO's zero-birefringence wavelength inside the band,
  each refused by the degeneracy check, naming a direction and a frequency;
- V-A5 (*Material-name independence*): optmat's BBO models against plain tables of
  their own numbers give the same tables, the same run and the same record but for
  the models' names;
- V-E4 (*Polarisation taper*): a seeded SHG run asking for the taper is refused;
- V-N7 (*Mixed processes*, note 3): under the step controller, the mismatched
  o + o -> o harmonic beside a phase-matched one is resolved, and a loose tolerance
  is not;
- V-N8 (*Noncollinear SFG*): the sum frequency of two tilted beams carries the sum of
  their transverse momenta and lies between them;
- V-N9 (*Longitudinal feedback*): in the chi_zxx-only crystal of section 4.6 the route
  omits the whole self-phase the slab reference finds, which the construction
  report's feedback index predicts.

Every grid built here has its degeneracy cone and the optic axis's clearance (angle
from laboratory z, less the cone and the angular margin) computed first
(``_clearance``): positive where a run is built, negative where the cone refuses.
Thresholds, budgets, warning levels and tolerances of the controller are test values:
SEP 8 Appendix E sets none. Run times in the comments were measured serially on the
development machine.
"""

import dataclasses
import math
import re

import numpy as np
import pytest
from optmat.solid.models.registry import default_model
from scipy.optimize import brentq

from backends.crystal_cases import MEDIUM, ORIENTATION, TEST_THRESHOLDS
from backends.crystal_runs import (
    FUNDAMENTAL_BAND,
    HARMONIC_BAND,
    MIXED_FIELD,
    MIXED_FWHM,
    MIXED_OMEGA,
    MIXED_ORDINARY,
    CrystalCase,
    band,
    branch_vector,
    centroid,
    d22_medium,
    delayed_generation,
    mixed_branches,
    mixed_group_delay,
    mixed_length,
    mixed_matching_angle,
    mixed_medium,
    mixed_mismatch_o,
    nonlinear_grid,
    peak_amplitude,
)
from bounds import EPS, fft_bound, gamma
from builders import biaxial_medium, polynomial_index, uniaxial_medium
from oracles.crystal_slab import solve_slab
from solprop.constants import EPS0, C
from solprop.crystal import (
    CrystalFrame,
    CrystalLaunch,
    CrystalMedium,
    CrystalOrientation,
    CrystalThresholds,
    frame_group_delay,
    optic_axes,
)
from solprop.crystal.limits import branch_coupling
from solprop.driver import Simulation, SimulationSettings
from solprop.exceptions import CrystalError, DriverError, TranslationError
from solprop.fourier import energy_weights
from solprop.grid import FieldGrid, FreeGrid, LineGrid, PlaneWaveGrid
from solprop.output import MemoryOutput
from solprop.physdata import OptmatGlass
from solprop.physdata.glasses import GlassIndex
from solprop.processing.crystal import branch_amplitudes
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.stepper import FixedSchedule, PIController
from solprop.translate.crystal import degeneracy_cone
from solprop.translate.masks import build_masks
from solprop.translate.problem import Translation
from solprop.translate.routes import crystal_tables_of

LENGTH = 1e-4
"""The crystal's length where a test states no other, m."""

BUDGET = 1e-9
"""The launch budget (a test value): each launch below removes less (stated there)."""

FEW_SAMPLES = dataclasses.replace(TEST_THRESHOLDS, n_band_samples=2)
"""The test thresholds with two band samples, the least the degeneracy check takes.

On a dispersive medium its bounded minimiser evaluates the models about a thousand
times at sixteen samples, most of a short run's time under the test session's
runtime type checks. Beyond the check the count sets only the band's least and
greatest index for the cone: on the plane wave the cone is zero, and with constant
indices those are the same at any count. The tables and the run do not read it.
"""

REFUSED = (CrystalError, TranslationError, DriverError)
"""What a construction refused for a degeneracy may raise (SEP 8 section 5.5)."""


def _active(grid: FieldGrid) -> np.ndarray:
    """The active bins' angular frequencies, rad/s."""
    return np.asarray(grid.omega)[np.asarray(build_masks(grid).active_mask)]


def _clearance(
    medium: CrystalMedium,
    orientation: CrystalOrientation,
    grid: FieldGrid,
    space,
    thresholds: CrystalThresholds = TEST_THRESHOLDS,
) -> tuple[float, float]:
    """The grid's degeneracy cone and the least optic-axis clearance, rad.

    The cone from ``degeneracy_cone`` over the active band; each optic axis from the
    principal permittivity at the thresholds' band samples, carried to the laboratory
    by the rotation, its angle from the line of laboratory ``z`` less the cone and the
    angular margin. Positive: the axis clears the cone (SEP 8 section 4.5).
    """
    omega = _active(grid)
    low, high = float(omega.min()), float(omega.max())
    cone = degeneracy_cone(
        medium,
        orientation,
        space,
        omega_bins=omega,
        thresholds=thresholds,
    )
    angles = [
        math.acos(min(1.0, abs(float((orientation.rotation @ axis)[2]))))
        for sample in np.linspace(low, high, thresholds.n_band_samples)
        for axis in optic_axes(medium.principal_permittivity(np.asarray(sample)))
    ]
    return cone, min(angles) - cone - thresholds.angular_margin


def _settings(length: float = LENGTH, steps: int = 8, **fields) -> SimulationSettings:
    """A fixed uniform schedule of `steps` over `length`, saving the two ends.

    The controller's tolerance is recorded but not used on a fixed schedule (a test
    value).
    """
    arguments = {
        "backend": "numpy_ref",
        "controller": PIController(rtol=1e-6, atol=0.0),
        "n_save": 2,
        "schedule": FixedSchedule.uniform(0.0, length, length / steps),
        "dz_init": length / steps,
        "dz_max": length / steps,
    }
    arguments.update(fields)
    return SimulationSettings(**arguments)


def _build(grid, space, medium, orientation, launch, **keywords) -> Simulation:
    arguments = {
        "thresholds": TEST_THRESHOLDS,
        "settings": _settings(grid.length),
        "mask_warning": None,  # never warn: these runs read their own shares
        "launch_budget": BUDGET,
    }
    arguments.update(keywords)
    return Simulation.from_crystal(
        grid, space, medium, orientation, launch, **arguments
    )


def _case(simulation: Simulation) -> CrystalCase:
    """The run's translated problem and tables, as the backend helpers read them."""
    problem = simulation.translate()
    tables = crystal_tables_of(problem.route)
    assert tables is not None and simulation.crystal is not None
    assert isinstance(simulation.grid, FieldGrid)
    return CrystalCase(
        Translation(problem, simulation.run_request()),
        simulation.grid,
        simulation.crystal.space,
        simulation.crystal.medium,
        tables,
    )


def _fluence(peak_field: float, fwhm: float) -> float:
    """A Gaussian pulse's fluence at an equal-flux peak amplitude, J/m^2.

    ``(eps0 c / 2) peak^2`` is the peak intensity, and a Gaussian of intensity FWHM
    `fwhm` integrates to ``fwhm sqrt(pi / (4 ln 2))`` times its peak.
    """
    return (
        0.5 * EPS0 * C * peak_field**2 * fwhm * math.sqrt(math.pi / (4 * math.log(2)))
    )


# --- V-G3: degeneracy refusal ------------------------------------------------------

_OMEGA_NAMED = re.compile(r"at omega = ([-+0-9.e]+) rad/s")
_DIRECTION_NAMED = re.compile(r"direction \(([^)]*)\)")


def _named(message: str) -> tuple[float, np.ndarray]:
    """The frequency and the direction a degeneracy refusal names."""
    omega = _OMEGA_NAMED.search(message)
    direction = _DIRECTION_NAMED.search(message)
    assert omega is not None and direction is not None, message
    vector = np.array([float(part) for part in direction.group(1).split(",")])
    return float(omega.group(1)), vector


def _refusal(*arguments, **keywords) -> pytest.ExceptionInfo:
    with pytest.raises(REFUSED) as refused:
        _build(*arguments, **keywords)
    return refused


_PULSE = GaussianPulse(wavelength=1030e-9, fwhm=30e-15, energy=1.0)
"""A 30 fs, 1 J/m^2 pulse at 1030 nm (the cases are refused before it is launched)."""

_GRID = FieldGrid.from_limits(LENGTH, 1030e-9, (5e-7, 2e-6), 1e-13)
"""256 samples; active band 0.46 to 3.9 um."""


def _bbo(axis: str) -> OptmatGlass:
    return OptmatGlass.from_model(default_model("BBO", axis=axis))


def _isotropic() -> None:
    # An isotropic medium: every direction is an optic axis. No cone can be reported,
    # so the crystal package's refusal propagates as it is.
    orientation = CrystalOrientation.from_wave_normal(0.3, 0.2)
    refused = _refusal(
        _GRID,
        PlaneWaveGrid(),
        biaxial_medium(1.5, 1.5, 1.5),
        orientation,
        CrystalLaunch.slow(_PULSE),
    )
    assert type(refused.value) is CrystalError
    message = str(refused.value)
    assert "every direction is an optic axis" in message
    omega, direction = _named(message)
    # The direction named is laboratory z in the principal frame, the rotation's
    # third row (printed to 17 digits); the frequency is the band's first sample.
    np.testing.assert_allclose(direction, orientation.rotation[2], rtol=0, atol=EPS)
    assert omega == float(_active(_GRID).min())


def _along_the_axis() -> None:
    # A uniaxial crystal cut along its optic axis: the plane wave's cone is zero and
    # the axis lies at 0 rad, inside the angular margin. The driver re-raises the
    # refusal with the cone's numbers and keeps it as the cause.
    medium = uniaxial_medium(1.66, 1.55)
    along = CrystalOrientation.from_wave_normal(0.0, 0.0)
    cone, clearance = _clearance(medium, along, _GRID, PlaneWaveGrid())
    assert cone == 0.0 and clearance == -TEST_THRESHOLDS.angular_margin
    refused = _refusal(
        _GRID, PlaneWaveGrid(), medium, along, CrystalLaunch.ordinary(_PULSE)
    )
    assert type(refused.value) is DriverError
    assert type(refused.value.__cause__) is CrystalError
    cause = str(refused.value.__cause__)
    assert str(refused.value).startswith(cause)
    assert "an optic axis, direction (0.0, 0.0, 1.0), lies 0.0 rad from" in cause
    omega, direction = _named(cause)
    assert omega == float(_active(_GRID).min())
    assert np.array_equal(direction, [0.0, 0.0, 1.0])


def _between_the_samples() -> None:
    # An optic axis inside the cone of a 16 x 8 Cartesian grid, between the
    # directions it samples. A sampled wave normal of column q (any branch, any
    # frequency) lies in the half-plane spanned by z and q, at a polar angle
    # asin(|q| c / (n omega)). The axis is put at the polar angle midway between
    # those of the two smallest nonzero |q| along x (dk and 2 dk) at the lowest
    # active frequency and the largest index, and at an azimuth midway between two
    # adjacent column azimuths, pi and pi - atan(1/8) (the (-8, 1) column): no
    # column's half-plane holds it, so no sample lies on it. The angular margin is
    # 1e-3 rad, below the axis's polar angle, so the cone, not the margin, refuses.
    medium = uniaxial_medium(1.66, 1.55)
    lowest = float(_active(_GRID).min())
    space = FreeGrid(300e-6, 16, 300e-6, 8)
    margin = dataclasses.replace(TEST_THRESHOLDS, angular_margin=1e-3)
    step = float(np.asarray(space.k_x)[1])
    assert step == float(np.asarray(space.k_y)[1])  # one wavenumber step on both axes
    theta = 0.5 * sum(math.asin(m * step * C / (1.66 * lowest)) for m in (1, 2))
    inside = CrystalOrientation.from_wave_normal(theta, 0.0, 0.5 * math.atan2(1, 8))
    axis = inside.rotation @ np.array([0.0, 0.0, 1.0])
    azimuth = math.atan2(axis[1], axis[0])
    q_x, q_y = np.meshgrid(np.asarray(space.k_x), np.asarray(space.k_y))
    nonzero = np.hypot(q_x, q_y) > 0.0
    # Both signs of q, so that the kernel's -q and the physical q are covered alike.
    columns = np.concatenate(
        [np.arctan2(q_y[nonzero], q_x[nonzero]), np.arctan2(-q_y, -q_x)[nonzero]]
    )
    apart = float(np.min(np.abs(np.angle(np.exp(1j * (columns - azimuth))))))
    cone, clearance = _clearance(medium, inside, _GRID, space, margin)
    # Measured: theta 5.84e-3 rad, cone 3.73e-2 rad, the azimuth 0.0622 rad from the
    # nearest column's, so 3.6e-4 rad from every sampled direction.
    assert margin.angular_margin < theta < cone
    # The nearest columns are the two designed neighbours, half their azimuthal gap
    # away (to the rounding of the azimuths, a few eps).
    assert abs(apart - 0.5 * math.atan2(1, 8)) <= 8 * EPS
    # The floor: a direction is resolved here to the rounding of an arccos of a
    # rotated component, 4 eps / sin(theta) (1.5e-13 rad, as the named angle below);
    # the separation must exceed it for "off every sampled direction" to mean
    # anything (measured 3.6e-4 rad).
    separation = math.asin(math.sin(theta) * math.sin(apart))
    assert separation > 4.0 * EPS / math.sin(theta)
    assert clearance < 0.0
    pulse = GaussianPulse(wavelength=1030e-9, fwhm=30e-15, energy=1e-7)
    refused = _refusal(
        _GRID,
        space,
        medium,
        inside,
        CrystalLaunch.ordinary(SpatialPulse(pulse, 1e-4)),
        thresholds=margin,
    )
    assert type(refused.value) is DriverError
    assert type(refused.value.__cause__) is CrystalError
    cause = str(refused.value.__cause__)
    named = re.search(r"lies ([-+0-9.e]+) rad from the laboratory z axis", cause)
    assert named is not None, cause
    # The named angle is the axis's polar angle, an arccos of a rotated component:
    # its rounding, a few eps, is magnified by 1 / sin(theta) (measured equal).
    assert abs(float(named.group(1)) - theta) <= 4.0 * EPS / math.sin(theta)
    omega, direction = _named(cause)
    assert omega == lowest
    assert np.array_equal(direction, [0.0, 0.0, 1.0])  # principal axis 3


def _zero_birefringence() -> None:
    # BBO's zero-birefringence wavelength in the band (optmat's Tamosauskas 2018
    # models of both rays, valid 0.188 to 5.2 um). The crossing is found here by
    # brentq on n_o - n_e; the band is requested as 1 to 2.5 um, whose active band
    # reaches half its lowest frequency (0.91 to 4.92 um), inside the models' range
    # and holding the crossing. The axis is 0.5 rad from z and clears the plane
    # wave's cone: the birefringence's zero refuses, not the axis.
    ordinary, extraordinary = _bbo("o"), _bbo("e")
    bbo = uniaxial_medium(ordinary, extraordinary)

    def birefringence(omega: float) -> float:
        difference = ordinary.index(np.array(omega)) - extraordinary.index(
            np.array(omega)
        )
        return float(np.real(difference))

    to_omega = 2.0 * math.pi * C
    crossing = brentq(
        birefringence, to_omega / 5.0e-6, to_omega / 3.5e-6, xtol=1e-3, rtol=4 * EPS
    )
    assert 4.62e-6 < to_omega / crossing < 4.63e-6  # 4.6255 um
    # 576 samples, above the fast tier's 256: the 5e-13 s window is the least that
    # holds the 100 fs pulse at 2 um with the active band reaching the crossing (0.29
    # s in all, most of it the optmat models' evaluations).
    grid = FieldGrid.from_limits(LENGTH, 2e-6, (1e-6, 2.5e-6), 5e-13)
    active = _active(grid)
    shortest, longest = ordinary.wavelength_range
    assert to_omega / longest <= active.min() < crossing < active.max()
    assert active.max() <= to_omega / shortest
    # The product-support rule of the assembly: the fine grid holds twice the
    # highest active frequency.
    assert float(grid.omega_fine[-1]) >= 2.0 * float(active.max())
    cut = CrystalOrientation.from_wave_normal(0.5, 0.0)
    # Four band samples (a test value): n_o - n_e changes sign once in the band, so
    # the samples bracket the crossing, and the check refines it by brentq; at
    # sixteen its bounded minimiser costs a second of model evaluations.
    few = dataclasses.replace(TEST_THRESHOLDS, n_band_samples=4)
    cone, clearance = _clearance(bbo, cut, grid, PlaneWaveGrid(), few)
    assert cone == 0.0 and clearance > 0.0
    pulse = GaussianPulse(wavelength=2e-6, fwhm=100e-15, energy=1.0)
    refused = _refusal(
        grid, PlaneWaveGrid(), bbo, cut, CrystalLaunch.ordinary(pulse), thresholds=few
    )
    assert type(refused.value) is CrystalError
    message = str(refused.value)
    assert "the birefringence n_2 - n_3 must not vanish in the band" in message
    omega, direction = _named(message)
    # The check refines the sign change by brentq too: the two roots agree to the
    # stopping tolerances, 4 eps relative each and 1e-3 rad/s absolute here.
    assert abs(omega - crossing) <= 8 * EPS * crossing + 2e-3
    assert np.array_equal(direction, [1.0, 0.0, 0.0])  # principal axis 1


@pytest.mark.parametrize(
    "case",
    [_isotropic, _along_the_axis, _between_the_samples, _zero_birefringence],
    ids=["isotropic", "along_the_axis", "between_the_samples", "zero_birefringence"],
)
def test_v_g3_refusals_through_from_crystal(case):
    # 0.07, 0.08, 0.08 and 0.29 s. SEP 8 section 7, V-G3 and its note 2: the four
    # cases. Each refusal is the degeneracy check's (crystal.gauge's
    # check_no_degeneracy, section 6.3 part 1), naming the degenerate direction and
    # the frequency where it was found. With the check removed, each case is still
    # refused, later, by the gauge's sign rule, which names neither in these words.
    case()


# --- V-A5: material-name independence ---------------------------------------------


@dataclasses.dataclass(frozen=True, kw_only=True, eq=False)
class _Tabulated(GlassIndex):
    """An index given as numbers at fixed frequencies, linearly interpolated.

    At a node, ``numpy.interp`` returns the stored value itself, bit for bit.
    """

    nodes: np.ndarray
    values: np.ndarray
    slopes: np.ndarray

    def _index_and_derivative(self, omega: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        omega = np.asarray(omega, dtype=float)

        def at(table: np.ndarray) -> np.ndarray:
            return np.interp(omega, self.nodes, np.real(table)) + 1j * np.interp(
                omega, self.nodes, np.imag(table)
            )

        return at(self.values), at(self.slopes)


def _tabulated(model: GlassIndex, nodes: np.ndarray) -> _Tabulated:
    """The model's index and slope evaluated once at `nodes`, under no name."""
    index, slope = model.index(nodes), model.dindex_domega(nodes)
    return _Tabulated(
        name="tabulated",
        source="a table of numbers",
        wavelength_range=model.wavelength_range,
        citation="a supplied table",
        nodes=nodes,
        values=np.asarray(index),
        slopes=np.asarray(slope),
    )


def _same(first, second) -> bool:
    """Deep equality, arrays compared bit for bit, with NaN equal to NaN."""
    if isinstance(first, dict) and isinstance(second, dict):
        return first.keys() == second.keys() and all(
            _same(first[key], second[key]) for key in first
        )
    if isinstance(first, (list, tuple)) and isinstance(second, (list, tuple)):
        return len(first) == len(second) and all(
            _same(a, b) for a, b in zip(first, second, strict=True)
        )
    if isinstance(first, np.ndarray) or isinstance(second, np.ndarray):
        arrays = np.asarray(first), np.asarray(second)
        # Only a float or complex array can hold a NaN, or be asked for one.
        numeric = all(array.dtype.kind in "fc" for array in arrays)
        return np.array_equal(*arrays, equal_nan=numeric)
    return type(first) is type(second) and first == second


_IDENTITY = ("model_names", "model_sources", "model_citations")
"""The crystal record's medium entries that name the models rather than give numbers."""


def test_v_a5_material_name_independence():
    # 0.5 s. SEP 8 section 7, V-A5: a generic supplied permittivity and tensor give
    # the results of a named crystal with the same numbers. The named crystal is
    # optmat's BBO (both rays), the generic one plain tables of those models' index
    # and slope, evaluated once at the frequencies the run reads: the active bins,
    # and the feedback estimate's omega and 2 omega at the reference wavelength. The
    # same tensor (the shared test crystal's, test values) and orientation.
    # 512 samples, above the fast tier's 256: on the 1e-13 s window (256) the 30 fs
    # pulse at 100 J/m^2 trips the collar warning (3.4e-5); 0.5 s in all.
    grid = FieldGrid.from_limits(LENGTH, 1030e-9, (5e-7, 2e-6), 2e-13)
    reference = 2.0 * math.pi * C / grid.reference_wavelength
    nodes = np.unique(np.concatenate([_active(grid), [reference, 2.0 * reference]]))
    ordinary, extraordinary = _bbo("o"), _bbo("e")

    def medium(first: GlassIndex, second: GlassIndex) -> CrystalMedium:
        return CrystalMedium.uniaxial(
            ordinary=first,
            extraordinary=second,
            chi2=MEDIUM.d.copy(),
            form="d",
            source="a test tensor",
            symmetry_tolerance=1e-12,
        )

    named = medium(ordinary, extraordinary)
    generic = medium(_tabulated(ordinary, nodes), _tabulated(extraordinary, nodes))
    assert np.array_equal(
        generic.principal_permittivity(nodes), named.principal_permittivity(nodes)
    )
    thresholds = FEW_SAMPLES
    cone, clearance = _clearance(named, ORIENTATION, grid, PlaneWaveGrid(), thresholds)
    assert cone == 0.0 and clearance > 0.0
    # A direct frame at the ordinary branch's group delay: a branch frame takes a
    # centred difference of the models between the table's nodes, where a table
    # interpolates and the model does not.
    frame = CrystalFrame.direct(
        frame_group_delay(
            CrystalFrame.branch("ordinary", wavelength=1030e-9),
            named,
            ORIENTATION,
            separation_margin=TEST_THRESHOLDS.separation_margin,
        )
    )
    # 100 J/m^2 in 30 fs: about 1e-3 of the fundamental converted in 100 um.
    launch = CrystalLaunch.ordinary(
        GaussianPulse(wavelength=1030e-9, fwhm=30e-15, energy=100.0)
    )
    runs = [
        _build(
            grid,
            PlaneWaveGrid(),
            each,
            ORIENTATION,
            launch,
            frame=frame,
            thresholds=thresholds,
        )
        for each in (named, generic)
    ]
    named_case, generic_case = (_case(run) for run in runs)
    for field in dataclasses.fields(named_case.tables):
        assert _same(
            getattr(named_case.tables, field.name),
            getattr(generic_case.tables, field.name),
        ), field.name
    specs = [run.crystal for run in runs]
    assert specs[0] is not None and specs[1] is not None
    assert np.array_equal(specs[0].launch_state.state, specs[1].launch_state.state)
    outputs = [run.run(MemoryOutput()) for run in runs]
    assert np.array_equal(outputs[0].fields(), outputs[1].fields())
    assert np.max(np.abs(outputs[0].fields()[-1, 0, 1])) > 0.0  # the harmonic is made

    # The record: the crystal's entries are equal but for the models' names, sources
    # and citations; the material manifest records optmat's models for the named
    # crystal and nothing for the tables (by design: it records where numbers come
    # from); the creation stamps differ.
    records = [dataclasses.asdict(run.metadata()) for run in runs]
    crystals = [record.pop("crystal") for record in records]
    media = [crystal.pop("medium") for crystal in crystals]
    assert _same(*crystals)
    for key in _IDENTITY:
        assert media[0].pop(key) != media[1].pop(key)
    assert _same(*media)
    manifests = [record.pop("materials") for record in records]
    assert {entry["material"] for entry in manifests[0]["solids"]} == {"BBO"}
    assert manifests[1]["solids"] == () and manifests[1]["records"] == ()
    for record in records:
        record.pop("created")
    assert _same(*records)


# --- V-E4: polarisation taper ------------------------------------------------------


def test_v_e4_polarisation_taper_refused():
    # 0.2 s. SEP 8 section 7, V-E4: a seeded SHG case asking for the taper is refused
    # by name. The fundamental on the ordinary branch and a seed at its harmonic on
    # the extraordinary branch, which builds without the taper: the refusal is the
    # setting's, not an empty or unlaunchable state's.
    launch = CrystalLaunch.ordinary(_PULSE) + CrystalLaunch.extraordinary(
        GaussianPulse(wavelength=515e-9, fwhm=30e-15, energy=0.01)
    )
    frame = CrystalFrame.branch("ordinary", wavelength=1030e-9)
    cone, clearance = _clearance(MEDIUM, ORIENTATION, _GRID, PlaneWaveGrid())
    assert cone == 0.0 and clearance > 0.0
    # The 30 fs pulses leak 1.9e-9 of their norm out of the band: a budget of 1e-6.
    seeded = _build(
        _GRID,
        PlaneWaveGrid(),
        MEDIUM,
        ORIENTATION,
        launch,
        frame=frame,
        launch_budget=1e-6,
    )
    assert seeded.crystal is not None
    state = seeded.crystal.launch_state.state
    assert np.max(np.abs(state[0, 0])) > 0.0 and np.max(np.abs(state[0, 1])) > 0.0
    with pytest.raises(DriverError, match="polarisation_taper = True"):
        _build(
            _GRID,
            PlaneWaveGrid(),
            MEDIUM,
            ORIENTATION,
            launch,
            frame=frame,
            launch_budget=1e-6,
            settings=_settings(polarisation_taper=True),
        )


# --- V-N7: the step controller resolves the weak band ------------------------------

_CONTROLLER_RTOL = 1e-8
"""The controller's relative tolerance on the mixed run (a test value)."""

_LOOSE_RTOL = 1e-2
"""A loose tolerance, at which the controller's norm does not limit the step."""

_ORDINARY = MIXED_ORDINARY


def _controlled_ratios(rtol: float) -> tuple[complex, complex, int, Simulation]:
    """The mixed run under the PI controller: ``A_2 / A_1^2`` of e and o, and steps.

    Each harmonic's amplitude over the fundamental's squared, at the fundamental's
    peak, read through the public readers; the accepted step count.
    """
    theta = mixed_matching_angle()
    length = mixed_length()
    grid = nonlinear_grid(length, 2e-12)
    orientation = CrystalOrientation.from_wave_normal(theta, 0.0)
    cone, clearance = _clearance(
        mixed_medium(), orientation, grid, PlaneWaveGrid(), FEW_SAMPLES
    )
    assert cone == 0.0 and clearance > 0.0
    settings = SimulationSettings(
        backend="numpy_ref", controller=PIController(rtol=rtol, atol=0.0), n_save=2
    )
    pulse = GaussianPulse(
        wavelength=1030e-9,
        fwhm=MIXED_FWHM,
        energy=_fluence(MIXED_FIELD, MIXED_FWHM),
    )
    simulation = _build(
        grid,
        PlaneWaveGrid(),
        mixed_medium(),
        orientation,
        CrystalLaunch.ordinary(pulse),
        settings=settings,
        thresholds=FEW_SAMPLES,
    )
    output = simulation.run(MemoryOutput())
    steps = int(np.sum(np.asarray(output["step_history/accepted"])))
    assert simulation.run_request().replay is None  # the controller steps
    case = _case(simulation)
    fundamental_band = band(grid, *FUNDAMENTAL_BAND)
    harmonic_band = band(grid, *HARMONIC_BAND)
    start = branch_amplitudes(output, 0.0, convention="kernel")
    end = branch_amplitudes(output, length, convention="kernel")
    # The launch's peak is the requested 1e7 V/m: the fluence formula and the
    # launch's normalisation agree to rounding over the 5120 samples' sums.
    launched = peak_amplitude(start, case, branch=_ORDINARY, band=fundamental_band)
    assert abs(abs(launched) / MIXED_FIELD - 1.0) <= gamma(4 * grid.n_t)
    first = peak_amplitude(end, case, branch=_ORDINARY, band=fundamental_band)
    ratio_e = (
        peak_amplitude(end, case, branch=1 - _ORDINARY, band=harmonic_band) / first**2
    )
    ratio_o = peak_amplitude(end, case, branch=_ORDINARY, band=harmonic_band) / first**2
    return ratio_e, ratio_o, steps, simulation


def _mixed_references(simulation: Simulation) -> tuple[complex, complex]:
    """The undepleted references of the e and o harmonics, as the fixed-step row.

    Couplings from the crystal package's branch vectors (signed by the run's gauge),
    the mismatch and the group delays from the branches' roots.
    """
    theta = mixed_matching_angle()
    case = _case(simulation)
    fundamental = mixed_branches(theta, MIXED_OMEGA)
    harmonic = mixed_branches(theta, 2.0 * MIXED_OMEGA)
    d_lab = mixed_medium().d_lab(CrystalOrientation.from_wave_normal(theta, 0.0))
    e_1 = fundamental.electric[0, :, _ORDINARY]
    couplings = []
    for branch in (1 - _ORDINARY, _ORDINARY):
        e_3 = harmonic.electric[0, :, branch]
        sign = np.sign(e_3 @ branch_vector(case, branch, 2.0 * MIXED_OMEGA))
        couplings.append(sign * branch_coupling(d_lab, e_3=e_3, e_1=e_1, e_2=e_1))
    delay = mixed_group_delay(theta, MIXED_OMEGA, _ORDINARY)
    scale = 1j * MIXED_OMEGA / C
    reference_e = (
        scale
        * couplings[0]
        * delayed_generation(
            mismatch=0.0,
            delay=mixed_group_delay(theta, 2.0 * MIXED_OMEGA, 1 - _ORDINARY) - delay,
        )
    )
    reference_o = (
        scale
        * couplings[1]
        * delayed_generation(
            mismatch=mixed_mismatch_o(),
            delay=mixed_group_delay(theta, 2.0 * MIXED_OMEGA, _ORDINARY) - delay,
        )
    )
    return reference_e, reference_o


@pytest.mark.medium
def test_v_n7_controller_resolves_the_weak_band(record_property):
    # 1.6 s serial (about 1.1 s the tight run, 0.5 s the loose one), medium: 5120 time
    # samples, which the 300 fs pulse and the 2 ps window of the fixed-step row
    # need. SEP 8 section 7, V-N7 note 3 (and section 6.8): the mixed run of the
    # fixed-step row (tests/backends/test_crystal_nonlinear.py) through the public
    # constructor under the PI controller instead of a schedule: type I o + o -> e
    # (d12), phase-matched, beside o + o -> o (d22) at |dk| L = 15 pi, a 300 fs
    # ordinary pulse of 1e7 V/m peak at 1030 nm. Each harmonic's A_2 / A_1^2 at the
    # fundamental's peak against the same undepleted reference with the group
    # delay, to the same tolerances (1e-4 in magnitude, 1e-3 in phase and in the
    # complex ratio; that row measured 2.25e-4 on the o harmonic from the
    # reference's omitted dispersion). The tolerances are stated estimates, not
    # derived bounds: measured here 9.5e-6 (magnitude), 2.52e-4 rad (phase) and
    # 2.25e-4 (complex ratio). The reference shares the branch tables and coupling
    # with the code.
    #
    # The run saves its two ends only: the default planes (every L / 200) would cap
    # the step at 0.24 rad of the mismatch and resolve the weak band whatever the
    # tolerance. The first step is the default, L / 1e4, growing at most 1.1 times a
    # step. Measured at rtol 1e-8: 100 steps, the last 2.0 um (0.88 rad of dk), each
    # norm at the controller's equilibrium (0.061); o against the fixed 64-step run
    # 8.0e-8.
    ratio_e, ratio_o, steps, simulation = _controlled_ratios(_CONTROLLER_RTOL)
    record_property("steps", steps)
    reference_e, reference_o = _mixed_references(simulation)
    assert abs(ratio_e) == pytest.approx(abs(reference_e), rel=1e-4, abs=0.0)
    assert abs(np.angle(ratio_e / reference_e)) < 1e-3
    assert abs(ratio_o / reference_o - 1.0) < 1e-3

    # The detection note 3 names: at rtol 1e-2 the norm stays below 1 and the step
    # grows unchecked, by 1.1 a step, to 9.3 um (74 steps, 4 rad of the mismatch):
    # the weak o harmonic is not resolved, and the comparison above sees it. The
    # floor is that comparison's own tolerance, 1e-3 (measured 5.7e-3); the phase-
    # matched e harmonic is still resolved, to the row's complex-ratio tolerance
    # (measured 2e-8 against the tight run). This assertion holds the controller as
    # built: a better controller that resolved the weak band at rtol 1e-2 would trip
    # it by design, and the test would then be changed with it.
    loose_e, loose_o, loose_steps, _ = _controlled_ratios(_LOOSE_RTOL)
    record_property("loose_steps", loose_steps)
    assert loose_steps < steps
    assert abs(loose_o / reference_o - 1.0) > 1e-3
    assert abs(loose_e / ratio_e - 1.0) < 1e-3


# --- V-N8: noncollinear sum-frequency generation -----------------------------------

_TILT = 0.01
"""Each input's wave-normal angle from laboratory z in the xz plane, rad."""

_SFG_WAIST = 100e-6
"""The inputs' 1/e field radius, m: their |a(k_x)|^2 has a standard deviation 1/w."""


def _sfg_departure(angle: float, inputs: list[float], slowest: float) -> float:
    """The bound on the generated centroid's departure from ``(L / 2) angle``, m.

    `angle` is the generated light's mean ``k_x / k_z``, `inputs` the inputs' mean
    ``k_x / k``, `slowest` the wavenumber of the faster-diffracting input, rad/m.
    The sum of the overlap term and the two next-order terms the test states.
    """
    overlap = angle * (2.0 * _TILT**2 / _SFG_WAIST**2) * LENGTH**3 / 12.0
    spread = sum((each - angle) ** 2 for each in inputs)
    mismatch_order = abs(0.5 * LENGTH * angle) * spread * (LENGTH / _SFG_WAIST) ** 2
    rayleigh = 0.5 * slowest * _SFG_WAIST**2
    diffraction = _TILT * LENGTH**3 / rayleigh**2
    return overlap + mismatch_order + diffraction


_SFG_WAVELENGTHS = (1030e-9, 1550e-9)
"""The inputs' vacuum wavelengths, m; the first is tilted by `_TILT`, the other by minus
`_TILT`."""

_SFG_OMEGA = tuple(2.0 * math.pi * C / wavelength for wavelength in _SFG_WAVELENGTHS)
"""The inputs' angular frequencies, rad/s."""

_SFG_INDEX = 1.66
"""The crystal's ordinary index at every frequency, that of all three waves."""


def _sfg_simulation(d22: float = 2e-12) -> Simulation:
    """Two ordinary beams that meet at the entrance of a d22 crystal (m/V)."""
    grid = FieldGrid.from_limits(LENGTH, _SFG_WAVELENGTHS[0], (5e-7, 2e-6), 4e-13)

    def beam(wavelength: float, tilt: float) -> CrystalLaunch:
        pulse = GaussianPulse(wavelength=wavelength, fwhm=100e-15, energy=1e-7)
        return CrystalLaunch.ordinary(SpatialPulse(pulse, _SFG_WAIST, tilt=(tilt, 0.0)))

    first, second = _SFG_WAVELENGTHS
    return _build(
        grid,
        LineGrid(300e-6, 64),
        d22_medium(d22=d22),
        ORIENTATION,
        beam(first, _TILT) + beam(second, -_TILT),
        frame=CrystalFrame.branch("ordinary", wavelength=first),
        thresholds=FEW_SAMPLES,
    )


def _sfg_bands(grid: FieldGrid) -> list[np.ndarray]:
    """The bins of the first input, the second and their sum frequency."""
    first, second = _SFG_OMEGA
    half = 0.25 * (first - second)
    return [
        band(grid, centre - half, centre + half)
        for centre in (first, second, first + second)
    ]


def _sfg_moments(q_x: np.ndarray, density: np.ndarray) -> tuple[float, float, float]:
    """The mean ``k_x`` of an energy per column, its standard deviation and the sum."""
    total = float(np.sum(density))
    mean = float(np.sum(q_x * density)) / total
    spread = math.sqrt(float(np.sum((q_x - mean) ** 2 * density)) / total)
    return mean, spread, total


def _sfg_momentum_bound(first: float, second: float, spread: float) -> float:
    """The bound on the generated mean ``k_x``'s departure from ``first + second``.

    `first` and `second` are the inputs' mean ``k_x`` and `spread` the generated
    light's standard deviation, rad/m. For Gaussian beams the generated angular spectrum
    is the inputs' convolution, centred at the sum of their centres, times the
    phase-matching factor exp(i dk L / 2) sinc(dk L / 2), dk(k_a, k_b) the noncollinear
    mismatch. To second order that factor changes |A_3|^2 by a relative
    eta <= (dk L)^2 at most (7/12 of it, rounded up), so the mean moves by at most
    sigma_3 eta / (1 - eta) (a covariance bound), sigma_3 the generated spread. dk is
    taken at its largest over six standard deviations of each input (2e-9 of the
    Gaussians' weight lies beyond). Depletion is not in it.
    """
    k_1, k_2 = (_SFG_INDEX * omega / C for omega in _SFG_OMEGA)
    k_3 = k_1 + k_2
    reach = 6.0 / _SFG_WAIST
    k_a = first + np.linspace(-reach, reach, 121)[:, None]
    k_b = second + np.linspace(-reach, reach, 121)[None, :]
    mismatch = (
        np.sqrt(k_3**2 - (k_a + k_b) ** 2)
        - np.sqrt(k_1**2 - k_a**2)
        - np.sqrt(k_2**2 - k_b**2)
    )
    eta = float(np.max(np.abs(mismatch))) ** 2 * LENGTH**2
    return spread * eta / (1.0 - eta)


@pytest.mark.medium
def test_v_n8_noncollinear_sfg():
    # 1.7 s serial, medium: 64 columns by 1024 time samples (the 100 fs pulses need
    # the 400 fs window, the tilted beams the columns), and a second, linear run to
    # remove the launch's own content from the generated band. SEP 8 section 7,
    # V-N8. Two ordinary beams, 1030 nm tilted by
    # +0.01 rad and 1550 nm by -0.01 rad, meet at the entrance of a d22 crystal
    # (o + o -> o; constant indices 1.66 and 1.55, so collinear o + o -> o is matched
    # at every frequency and the generated wave does not walk off). 100 fs pulses
    # (intensity FWHM) of 1e-7 J/m each: undepleted, 1.3e-6 of the inputs' energy
    # reaches the sum frequency, 619 nm. Its band is apart from both second
    # harmonics (515 and 775 nm) and from the difference frequency.
    simulation = _sfg_simulation()
    grid = simulation.grid
    assert isinstance(grid, FieldGrid) and simulation.crystal is not None
    space, medium = simulation.crystal.space, simulation.crystal.medium
    assert isinstance(space, LineGrid)
    cone, clearance = _clearance(medium, ORIENTATION, grid, space, FEW_SAMPLES)
    # Measured: cone 0.137 rad (the lowest active bin, 3.9 um, sets it), clearance
    # 0.213 rad; the cone is below the gauge's tilt limit, arccos(sign_bound).
    assert clearance > 0.0 and cone < math.acos(TEST_THRESHOLDS.sign_bound)

    # Off the box the launch zeroed a share of its in-band norm below the budget.
    assert simulation.crystal.launch_state.removed_share < BUDGET
    output = simulation.run(MemoryOutput())
    case = _case(simulation)
    start = branch_amplitudes(output, 0.0, convention="kernel")
    end = branch_amplitudes(output, LENGTH, convention="kernel")
    q_x = np.asarray(case.tables.q)[:, 0]  # each column's physical k_x, rad/m
    weights = energy_weights(grid.n_omega, grid.dt, kind="field")
    omega_1, omega_2 = _SFG_OMEGA
    bands = _sfg_bands(grid)

    def moments(state: np.ndarray, selected: np.ndarray) -> tuple[float, float, float]:
        """A band's energy-weighted mean k_x, its standard deviation and energy."""
        density = np.sum(
            weights[selected] * np.abs(state[:, _ORDINARY, selected]) ** 2, axis=-1
        )
        return _sfg_moments(q_x, density)

    first, second = (moments(start, selected) for selected in bands[:2])
    first_end, second_end = (moments(end, selected) for selected in bands[:2])
    generated = moments(end, bands[2])
    assert generated[2] < 1e-5 * (first[2] + second[2])  # undepleted
    # The generated wave is ordinary. With the optic axis and every wave vector in the
    # xz plane the ordinary field is y and the extraordinary has none, so d22 drives
    # the other branch with rounding only (measured 1e-37 of the energy, against the
    # square of the transforms' rounding).
    other = np.sum(weights[bands[2]] * np.abs(end[:, 1 - _ORDINARY][:, bands[2]]) ** 2)
    assert float(other) <= fft_bound(grid.n_t) ** 2 * generated[2]

    # Transverse momentum: each input's mean k_x is n omega sin(tilt) / c (tilt
    # applies at every frequency), and the generated one their sum, to the bound of
    # `_sfg_momentum_bound`. Depletion moves the inputs' means between launch and exit;
    # that change is added.
    index = _SFG_INDEX
    bound = _sfg_momentum_bound(first[0], second[0], generated[1])
    bound += abs(first_end[0] - first[0]) + abs(second_end[0] - second[0])
    residual = generated[0] - (first[0] + second[0])
    # Measured: inputs 1.0126e5 and -6.729e4 rad/m (9.7 and -6.4 columns), residual
    # 0.62 rad/m (6e-5 of a column, 1.05e4 rad/m) against a bound of 9.1e2 rad/m
    # (dk L up to 0.25 rad, sigma_3 1.42e4 rad/m). The bound is 1.5e3 times the
    # residual because the covariance bound ignores that eta is nearly even about the
    # centre, which cancels most of the shift; it is still a tenth of a column.
    # Each input carries its own tilt. The launch removed a share r of its in-band
    # norm off the box (the band's cut, in frequency alone, moves no transverse
    # mean), which moves a mean by at most r (max |q_x| + |mean|) / (1 - r), the
    # rescaling to the request none; the sums' rounding is far below (measured 7e-10
    # and 2e-9 relative, against bounds of 3.3e-9 and 4.5e-9).
    removed = simulation.crystal.launch_state.removed_share
    for (mean, _, _), omega, tilt in (
        (first, omega_1, _TILT),
        (second, omega_2, -_TILT),
    ):
        expected = index * omega / C * math.sin(tilt)
        drift = removed * (float(np.max(np.abs(q_x))) + abs(mean)) / (1.0 - removed)
        assert abs(mean - expected) <= drift
    assert bound < abs(float(q_x[1] - q_x[0]))  # under one column spacing
    assert abs(residual) <= bound

    # Spatial separation. At the exit the inputs' centroids sit at +-L tan(tilt) (1
    # um; measured 1.0000359 and -1.0000377 um) and the sum frequency between them.
    # With equal waists the inputs' product is centred midway between them, at x = 0
    # at every z (tilts +-0.01 rad), so the light made at z leaves from x = 0 and
    # travels L - z at its own angle: made uniformly along the crystal, it arrives at
    # (L / 2) <k_x / k_z>, the mean over its own spectrum at the exit (0.1008 um; the
    # centre frequencies' sin(tilt) (omega_1 - omega_2) / (omega_1 + omega_2) L / 2
    # differs by 1e-4 relative, the bandwidth's share). The generated wave is
    # ordinary: no walk-off. The launch's own content in the sum-frequency band
    # (rounding-level, 3e-8 of the generated energy) is removed by subtracting a run
    # with d22 = 0 (the same launch and linear propagation), worth 2e-13 m here.
    made = end - branch_amplitudes(
        _sfg_simulation(d22=0.0).run(MemoryOutput()), LENGTH, convention="kernel"
    )
    x_1, x_2 = (
        centroid(np.where(selected, end, 0.0), case, branch=_ORDINARY)[0]
        for selected in bands[:2]
    )
    x_3 = centroid(np.where(bands[2], made, 0.0), case, branch=_ORDINARY)[0]
    assert x_2 < x_3 < x_1
    density = weights[bands[2]] * np.abs(made[:, _ORDINARY][:, bands[2]]) ** 2
    k_3 = index * np.asarray(grid.omega)[bands[2]][None, :] / C
    slope = q_x[:, None] / np.sqrt(k_3**2 - q_x[:, None] ** 2)
    angle = float(np.sum(density * slope) / np.sum(density))
    predicted = 0.5 * LENGTH * angle
    # The departures, each computed:
    # - the overlap: the product's amplitude falls as exp(-2 (tilt z)^2 / w^2) as the
    #   inputs part, so less light is made late; to first order the centroid moves
    #   by angle c L^3 / 12, c = 2 tilt^2 / w^2 (3.4e-12 m);
    # - the next order of the paraxial expansion, which the picture above drops: the
    #   phase mismatch's gradient across the inputs' angular spread, g_i = (k_x,i /
    #   k_i - angle), over the spread 1 / w and the length, squared, times x_3
    #   (2.1e-11 m), and the inputs' unequal diffraction, which moves the product's
    #   centre off the real axis by about tilt z^2 / z_R and the intensity centroid
    #   by that times L / z_R, z_R = k w^2 / 2 of the faster-diffracting input
    #   (8.8e-12 m); both are order estimates with coefficient one. The second
    #   over-states its term, which a derivation puts at
    #   tilt L^3 / 8 (1 / z_R2^2 - 1 / z_R1^2), about 6e-13 m; the estimate is kept
    #   as the larger;
    # - rounding of the circular mean, (W / 2 pi) gamma(n) over the summed nodes,
    #   W = 2 pi / dk_x the window (7e-16 m).
    # Measured: 8.2e-12 m against 3.3e-11 m. Of the residual, 4.8e-12 m is not
    # explained by a derived term (an angle-dependent mismatch is suspected); the
    # mismatch term, an order estimate, is what covers it. A flipped transverse
    # momentum would put x_3 at -0.1 um, a wave carried at either input's angle at
    # +-0.5 um.
    tolerance = _sfg_departure(
        angle,
        [
            mean / (index * omega / C)
            for (mean, _, _), omega in ((first, omega_1), (second, omega_2))
        ],
        index * omega_2 / C,
    )
    tolerance += gamma(space.n_x * grid.n_omega) / abs(float(q_x[1] - q_x[0]))
    assert abs(x_3 - predicted) <= tolerance


# --- V-N9: longitudinal feedback ---------------------------------------------------

_PUMP = 2.0 * math.pi * C / 1e-6
"""The section 4.6 crystal's pump, 1 um, rad/s."""

_ZXX_INDICES = ((1.50, 1.53), (1.45, 1.47), (1.55, 1.60))
"""The section 4.6 crystal's principal indices at the pump and its harmonic."""

_ZXX_GAMMA = 4e-12
"""chi_zxx of the section 4.6 crystal, m/V (d = chi / 2)."""


def _zxx_medium(gamma_zxx: float) -> CrystalMedium:
    """The section 4.6 crystal: distinct dispersive indices, only chi_zxx and its kin.

    As in tests/crystal/test_crystal_feedback.py: each index linear in omega through
    its two values; ``d_zxx`` in row z, column xx, and ``d_xzx = d_xxz`` in row x,
    column xz.
    """
    d = np.zeros((3, 6))
    d[2, 0] = d[0, 4] = gamma_zxx / 2.0
    models = [
        polynomial_index((low, (high - low) / _PUMP), _PUMP)
        for low, high in _ZXX_INDICES
    ]
    return biaxial_medium(models[0], models[1], models[2], d)


def test_v_n9_longitudinal_feedback_against_slab():
    # 0.4 s. SEP 8 section 7, V-N9, and section 4.6: the chi_zxx-only crystal at
    # q = 0, principal axes along the laboratory's, a 100 fs pulse on the slow (x)
    # branch over 5.25 um at the peak intensity whose omitted phase is 1e-4 rad
    # (gamma = 4 pm/V). The route keeps only forward transverse fields: P_z(2 omega)
    # projects onto no branch and E_z is zero, so the d_xzx back-mixing is too. Its
    # fundamental is the linear run's, and its phase error is the whole of what the
    # slab reference finds, the stated limitation (SEP 8 Appendix E, Q3), measured.
    length, target = 5.25e-6, 1e-4
    fwhm = 100e-15
    # 1536 samples, above the fast tier's 256: the 100 fs pulse at 1 um needs the
    # 6e-13 s window for its launched peak to match the request to rounding (at
    # 4e-13 s it is off by 9.6e-9); 0.4 s in all, two 8-step plane-wave runs.
    grid = FieldGrid.from_limits(length, 1e-6, (5e-7, 2e-6), 6e-13)
    orientation = CrystalOrientation(np.eye(3))
    medium = _zxx_medium(_ZXX_GAMMA)
    cone, clearance = _clearance(
        medium, orientation, grid, PlaneWaveGrid(), FEW_SAMPLES
    )
    assert cone == 0.0 and clearance > 0.0
    # The section 4.6 closed form sets the peak: n2 = -gamma^2 / (2 n_x^2 eps0 c
    # eps_zz(2 omega)), I = eps0 c a^2 / 2, phase = (omega / c) n2 I L.
    closed = -(_ZXX_GAMMA**2) / (
        2.0 * _ZXX_INDICES[0][0] ** 2 * EPS0 * C * _ZXX_INDICES[2][1] ** 2
    )
    peak = math.sqrt(target / (-(_PUMP / C) * closed * 0.5 * EPS0 * C * length))

    def run(gamma_zxx: float) -> tuple[Simulation, np.ndarray, np.ndarray]:
        simulation = _build(
            grid,
            PlaneWaveGrid(),
            _zxx_medium(gamma_zxx),
            orientation,
            CrystalLaunch.slow(
                GaussianPulse(wavelength=1e-6, fwhm=fwhm, energy=_fluence(peak, fwhm))
            ),
            settings=_settings(length),
            thresholds=FEW_SAMPLES,
        )
        output = simulation.run(MemoryOutput())
        return (
            simulation,
            branch_amplitudes(output, 0.0, convention="kernel"),
            branch_amplitudes(output, length, convention="kernel"),
        )

    simulation, launched, end = run(_ZXX_GAMMA)
    _, _, linear = run(0.0)
    case = _case(simulation)
    pump_band = band(grid, 0.5 * _PUMP, 1.5 * _PUMP)
    amplitude = abs(peak_amplitude(launched, case, branch=0, band=pump_band))
    assert abs(amplitude / peak - 1.0) <= gamma(4 * grid.n_t)
    route = float(
        np.angle(
            peak_amplitude(end, case, branch=0, band=pump_band)
            / peak_amplitude(linear, case, branch=0, band=pump_band)
        )
    )
    # The slab keeps E_z and its feedback (the rectified field off, as the estimate):
    # its forward fundamental's phase over L at the launch's peak amplitude, CW.
    result = solve_slab(
        permittivity_1=medium.permittivity_lab(np.array(_PUMP), orientation),
        permittivity_2=medium.permittivity_lab(np.array(2.0 * _PUMP), orientation),
        d=medium.d_lab(orientation),
        omega=_PUMP,
        k_x=0.0,
        k_y=0.0,
        length=length,
        incident=np.array([amplitude, 0.0]),
    )
    slab = float(np.angle(result.forward[0, -1, 0] / amplitude))
    # The route's phase against the linear run is zero to the rounding of one complex
    # quotient and its angle (measured 1.9e-17 rad; the two states are equal bit for
    # bit): its error, route - slab, is minus the slab's phase.
    assert abs(route) <= gamma(8)
    # The section 4.6 closed form (the target, at the launched peak) and the
    # report's estimate predict the slab's phase to first order in the intensity.
    # At q = 0 the slab's feedback is local: E_z(2 omega) = -P_z / (eps0 eps_zz)
    # follows E_x^2 where it stands, so the fundamental sees n^2 + x, x = K |E_x|^2,
    # and its phase is k0 L (sqrt(n^2 + x) - n). Two corrections enter at the next
    # order, with dn = x0 / (2 n) the closed form's index change at the launched
    # flux: the square root's curvature, -x^2 / (8 n^3), a relative -dn / (2 n);
    # and the field at fixed flux, |E|^2 = a^2 / sqrt(n^2 + x), a relative -dn / n.
    # Together the slab's phase exceeds the closed form by 3/2 dn / n relative
    # (dn / n = 2.0e-6 here; measured 1.51 times it), with a remainder of order
    # (dn / n)^2, and the slab's solve (tolerance 1e-10 of the amplitude) adds up to
    # 1e-10 rad. dn comes from the closed form, not from the report's index under
    # test.
    intensity = 0.5 * EPS0 * C * amplitude**2
    change = abs(closed) * intensity / _ZXX_INDICES[0][0]
    bound = 1.5 * change + change**2 + 1e-10 / abs(slab)
    # Measured: 3.06e-6 against 4.0e-6, both predictions.
    assert abs(-target / slab - 1.0) <= bound
    report = simulation.crystal_report()
    assert report.feedback_index is not None
    predicted = (_PUMP / C) * report.feedback_index[0] * intensity * length
    assert abs(predicted / slab - 1.0) <= bound
