# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The constant phase of a plane's reference in the nonlinear run it starts.

A plane is samples and a reference ``(phi, tau)``: its light is the samples times
``exp(i (phi + omega tau))``. How the light is split between the two has no meaning, so
no run may depend on it. A chain of two crystals with a plate between them is held to a
plane-wave solution written out here, and runs in guides to the same light written with
its phase in the samples.
"""

import dataclasses
import functools
import math
from typing import cast

import numpy as np
import pytest
from optmat.solid.models.registry import default_model

from crystal_route_cases import THRESHOLDS
from solprop import fourier
from solprop.constants import C
from solprop.coupling import (
    CouplingModel,
    FieldPlane,
    FreeSpace,
    LinearPlate,
    PlaneGeometry,
    PlaneReference,
    couple,
    transport,
)
from solprop.crystal import (
    CrystalFrame,
    CrystalLaunch,
    CrystalMedium,
    CrystalOrientation,
)
from solprop.crystal.face import Face
from solprop.driver import Simulation, SimulationSettings
from solprop.grid import FieldGrid, LineGrid
from solprop.output import MemoryOutput
from solprop.physdata import OptmatGlass
from solprop.processing import field_plane
from solprop.processing.crystal_exit import crystal_exit
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.spatial import SpatialMedium
from solprop.stepper import PIController
from solprop.stepper.schedule import FixedSchedule

AIR = SpatialMedium(material=1.0 + 0j)
FACE = Face(AIR, "fresnel")
BBO_O, BBO_E = (
    OptmatGlass.from_model(default_model("BBO", axis=axis)) for axis in ("o", "e")
)

# --- Two crystals with a plate between them -------------------------------------------

LENGTH, GAP, PLATE = 50e-6, 1e-3, 61e-6
"""Each crystal, the air before the plate, and the plate, m."""

GRID = FieldGrid.from_limits(LENGTH, 800e-9, (350e-9, 1.1e-6), 250e-15)
SPACE = LineGrid(240e-6, 48)
THETA = math.radians(29.2)
"""The optic axis from the beam, in the x-z plane: type I matching of 800 nm."""

D22 = 2.2e-12


def _bbo() -> CrystalMedium:
    d = np.zeros((3, 6))
    d[1, 1], d[1, 0], d[0, 5] = D22, -D22, -D22
    return CrystalMedium.uniaxial(
        ordinary=BBO_O,
        extraordinary=BBO_E,
        chi2=d,
        form="d",
        source="a test value",
        symmetry_tolerance=1e-12,
    )


CUT = CrystalOrientation.from_wave_normal(THETA, math.pi / 2)


@functools.cache
def _incident() -> FieldPlane:
    """An 800 nm pulse polarised along y, too weak to deplete, in front of the first."""
    pulse = GaussianPulse(wavelength=800e-9, fwhm=30e-15, energy=1e-8)
    beam = SpatialPulse(pulse, 40e-6, jones=(0.0, 1.0))
    return FieldPlane.from_pulse(
        beam, GRID, PlaneGeometry(0.0), space=SPACE, medium=AIR
    )


def _through_crystal(plane: FieldPlane) -> FieldPlane:
    simulation = Simulation.from_crystal(
        dataclasses.replace(plane.grid, length=LENGTH),
        SPACE,
        _bbo(),
        CUT,
        CrystalLaunch.plane(plane),
        thresholds=THRESHOLDS,
        settings=SimulationSettings(
            backend="numpy_ref",
            controller=PIController(rtol=1e-7, atol=0.0),
            schedule=FixedSchedule.uniform(0.0, LENGTH, LENGTH / 6),
            save_planes=[LENGTH],
            dz_init=LENGTH / 6,
            dz_max=LENGTH / 6,
        ),
        mask_warning=None,
        frame=CrystalFrame.branch("ordinary", wavelength=800e-9),
        absorber=False,
        spatial_absorber=False,
        launch_budget=1e-6,
        entrance=FACE,
    )
    output = cast("MemoryOutput", simulation.run(progress="none"))
    return crystal_exit(output, FACE)[0]


@functools.cache
def _behind_the_first() -> FieldPlane:
    return _through_crystal(_incident())


def _through_plate(plane: FieldPlane, reference: str | float) -> FieldPlane:
    """A gap and a BBO plate with its optic axis along x: y is slow, x fast."""
    plate = LinearPlate(
        _bbo(),
        PLATE,
        outside=AIR,
        face="fresnel",
        orientation=CrystalOrientation.from_wave_normal(math.pi / 2, 0.0),
        reference=cast("float", reference),
    )
    return transport(plane, [FreeSpace(GAP, AIR), plate])[0]


class _PlaneWaves:
    """The chain by Maxwell's equations for each plane wave, at low conversion.

    Light in the x-z plane, which holds the optic axis: y is the ordinary wave, and
    ``(E_x, h = Z_0 H_y)`` the extraordinary one, for which with a polarisation
    ``eps0 p`` (optics convention, ``exp(i (q x - omega t))``)

        dE_x/dz = i q E_z + i k0 h,        dh/dz = i k0 D_x,
        E_z = -(q h / k0 + eps_zx E_x + p_z) / eps_zz.

    Amplitudes are optics-convention spectra on ``q = -k^(s)``, timed from the first
    sample.
    """

    def __init__(self) -> None:
        self.lit = np.asarray(GRID.active_mask) & (np.asarray(GRID.omega) > 0)
        omega = np.asarray(GRID.omega)[self.lit]
        self.k0 = omega / C
        self.q = -np.asarray(SPACE.k_x)[:, None]
        self.ordinary = np.real(BBO_O.index(omega)) ** 2
        self.principal = np.real(BBO_E.index(omega)) ** 2
        self.air = np.sqrt(self.k0**2 - self.q**2)  # every column propagates

    def read(self, plane: FieldPlane) -> np.ndarray:
        """The plane's absolute field, shape (columns, x and y, lit bins)."""
        internal = fourier.spectrum_to_internal(plane.absolute(), kind="field")
        return np.conj(internal)[..., self.lit]

    def _tensor(self, axis: tuple[float, float]) -> tuple[np.ndarray, ...]:
        """The dielectric xx, xz and zz for an optic axis (x, z)."""
        more = self.principal - self.ordinary
        x, z = axis
        return self.ordinary + more * x * x, more * x * z, self.ordinary + more * z * z

    def _s(self) -> np.ndarray:
        return np.sqrt(self.ordinary * self.k0**2 - self.q**2 + 0j)

    def _p(self, axis: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
        """The forward extraordinary wave's k_z and h / E_x."""
        xx, xz, zz = self._tensor(axis)
        upper = self.k0 - self.q**2 / (self.k0 * zz)
        lower = self.k0 * (xx - xz**2 / zz)
        return -self.q * xz / zz + np.sqrt(upper * lower), np.sqrt(lower / upper)

    def slab(
        self, field: np.ndarray, axis: tuple[float, float], length: float
    ) -> np.ndarray:
        """Light through a slab with bare faces, once."""
        k_s, (k_p, ratio) = self._s(), self._p(axis)
        outside = self.k0 / self.air
        out = np.empty_like(field)
        through = 4 * ratio * outside / (ratio + outside) ** 2
        out[:, 0] = field[:, 0] * through * np.exp(1j * k_p * length)
        through = 4 * k_s * self.air / (k_s + self.air) ** 2
        out[:, 1] = field[:, 1] * through * np.exp(1j * k_s * length)
        return out

    def _square(self, amplitude: np.ndarray) -> np.ndarray:
        """The spectrum of the square of a real field, on a grid twice as fine."""
        n_x, n_t = SPACE.n_x, GRID.n_t
        at = np.rint(np.fft.fftfreq(n_x, 1 / n_x)).astype(int)
        bins = np.flatnonzero(self.lit)
        fine = np.zeros((2 * n_x, n_t + 1), dtype=complex)
        fine[np.ix_(at, bins)] = 4 * np.conj(amplitude)
        square = np.fft.irfft(np.fft.ifft(fine, axis=0), axis=1) ** 2
        spectrum = np.fft.fft(np.fft.rfft(square, axis=1), axis=0)
        return np.conj(spectrum[np.ix_(at, bins)]) / 4

    def harmonic(self, field: np.ndarray, rotation: np.ndarray) -> np.ndarray:
        """The extraordinary light a crystal makes of the ordinary light entering it."""
        tensor = np.zeros((3, 3, 3))
        tensor[1, 1, 1], tensor[1, 0, 0] = D22, -D22
        tensor[0, 0, 1] = tensor[0, 1, 0] = -D22
        # p = 2 d E_y^2 in the laboratory.
        along = 2 * np.einsum(
            "ia,abc,b,c->i", rotation, tensor, rotation[1], rotation[1]
        )
        axis = (rotation[0, 2], rotation[2, 2])
        _, xz, zz = self._tensor(axis)
        k_s, (k_p, ratio) = self._s(), self._p(axis)
        entering = field[:, 1] * 2 * self.air / (k_s + self.air)
        nodes, weights = np.polynomial.legendre.leggauss(12)
        made = np.zeros_like(entering)
        for node, weight in zip(nodes, weights, strict=True):
            z = LENGTH * (node + 1) / 2
            square = self._square(entering * np.exp(1j * k_s * z))
            first = -self.q * along[2] * square / zz
            second = self.k0 * (along[0] - xz * along[2] / zz) * square
            forward = 0.5j * (first + second / ratio)
            made += weight * LENGTH / 2 * forward * np.exp(1j * k_p * (LENGTH - z))
        out = np.zeros_like(field)
        out[:, 0] = made * 2 * ratio / (ratio + self.k0 / self.air)
        return out

    def crystal(self, field: np.ndarray) -> np.ndarray:
        rotation = np.asarray(CUT.rotation)
        axis = (rotation[0, 2], rotation[2, 2])
        return self.slab(field, axis, LENGTH) + self.harmonic(field, rotation)


@functools.cache
def _solved() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The light behind the first crystal, the plate and the second crystal."""
    waves = _PlaneWaves()
    first = waves.crystal(waves.read(_incident()))
    arriving = waves.slab(first * np.exp(1j * waves.air * GAP)[:, None], (1, 0), PLATE)
    return first, arriving, waves.crystal(arriving)


def _off(given: np.ndarray, reference: np.ndarray) -> float:
    return float(np.linalg.norm(given - reference) / np.linalg.norm(reference))


@pytest.mark.medium
@pytest.mark.parametrize("reference", ["slow", "fast", "x", "y", 0.4e-12])
def test_the_light_of_a_second_crystal_is_that_of_maxwell_s_equations(reference):
    # The harmonic of the first crystal meets that of the second behind the plate.
    # Whatever the plate leaves to the plane's record, the light is one absolute field.
    waves = _PlaneWaves()
    first, arriving, last = _solved()
    behind = _behind_the_first()
    plane = _through_plate(behind, reference)
    turn = math.remainder(plane.reference.phase, 2 * math.pi)
    assert (turn == 0.0) if isinstance(reference, float) else (abs(turn) > 0.7)
    final = _through_crystal(plane)
    # Both harmonics matter: the second crystal more than doubles the first one's.
    assert np.sum(np.abs(last[:, 0]) ** 2) > 2 * np.sum(np.abs(arriving[:, 0]) ** 2)
    # What the reference leaves out is the pump's depletion, 1e-6 of its energy. The
    # harmonic was wrong by 0.48 (slow) and 0.40 (fast) with the phase out of the run.
    for given, expected in ((behind, first), (plane, arriving), (final, last)):
        field = waves.read(given)
        assert _off(field[:, 1], expected[:, 1]) < 2e-6
        assert _off(field[:, 0], expected[:, 0]) < 2e-6


# --- Runs in guides -------------------------------------------------------------------

TURN = 1.1
"""A constant phase, rad."""

GUIDE = {
    # Whether the grid holds an envelope, and whether that has a third harmonic: only
    # without one does the run's frame remove the carrier phase.
    "field": (False, None),
    "envelope with a third harmonic": (True, True),
    "envelope": (True, False),
}


def _capillary(kind: str) -> Simulation:
    envelope, thg = GUIDE[kind]
    return Simulation.from_capillary(
        75e-6,
        2e-3,
        "Ar",
        1.0,
        wavelength=800e-9,
        wavelength_limits=(200e-9, 2.5e-6),  # more than three octaves
        trange=100e-15,
        fwhm=5e-15,
        energy=60e-6,
        modes=1,
        n_save=2,
        plasma=False,
        noise=None,
        backend="numpy_ref",
        rtol=1e-8,
        envelope=envelope,
        thg=thg,
    )


def _split(plane: FieldPlane, phase: float) -> FieldPlane:
    """The same light with `phase` in the reference and not in the samples."""
    return dataclasses.replace(
        plane,
        samples=plane.samples * np.exp(-1j * phase),
        reference=plane.reference.plus(PlaneReference(phase, 3e-12)),
    )


@pytest.mark.medium
@pytest.mark.parametrize("kind", GUIDE)
def test_a_guide_run_does_not_depend_on_where_the_phase_of_its_light_is(kind):
    simulation = _capillary(kind)
    port = simulation.input_port()
    given = simulation.translate().initial.field0
    lit = np.where(port.grid.active_mask, given, 0.0)
    start = FieldPlane.from_samples(
        fourier.spectrum_to_optics(lit, kind=port.grid.kind),
        port.grid,
        port.geometry,
        exterior="zero",
        basis=port.basis,
    )
    ends = []
    for phase in (0.0, TURN):
        launch = couple(
            _split(start, phase), port, model=CouplingModel("same_basis")
        ).launch
        run = simulation.with_input(launch).run(progress="none")
        ends.append(field_plane(run).absolute())
    # Two runs of one input, to rounding, which the adaptive steps carry on. The field
    # behind the guide was wrong by 0.25 with the phase out of the run, but in the last
    # case, whose terms all carry a common phase along.
    assert _off(ends[1], ends[0]) < 1e-10
    assert launch.origin == PlaneReference(0.0, 3e-12)
