# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Media, beams and readings for the tests of a plate between planes (SEP 62).

Calcite has no index model in optmat: its Sellmeier fit here is illustrative (the form
of G. Ghosh, Opt. Commun. 163, 95 (1999), not checked against the paper) and serves only
as plausible dispersion, as does BK7's. MgF2 is optmat's.
"""

import dataclasses
import math
from collections.abc import Mapping

import numpy as np

from builders import uniaxial_medium
from solprop.constants import C
from solprop.coupling import FieldPlane, PlaneGeometry
from solprop.coupling.position import centroid
from solprop.crystal import CrystalOrientation
from solprop.fourier import energy_weights, spectrum_to_internal
from solprop.grid import EnvelopeGrid, FreeGrid, RadialGrid, TimeGrid
from solprop.physdata import GlassIndex, SellmeierGlass, magnesium_fluoride
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.spatial import SpatialMedium

WAVELENGTH = 800e-9
OMEGA = 2 * math.pi * C / WAVELENGTH
K0 = OMEGA / C
AIR = SpatialMedium(material=1.0 + 0j)


def sellmeier(
    name: str, *poles: tuple[float, float], longest: float = 5e-6
) -> SellmeierGlass:
    """A test-only index, ``(B, lambda^2)`` in um^2; a zero wavelength is a constant."""
    return SellmeierGlass(
        name=name,
        source=f"illustrative/{name}",
        wavelength_range=(2e-7, longest),
        citation="illustrative dispersion for a test",
        poles=tuple((strength, math.sqrt(square)) for strength, square in poles),
    )


CALCITE_O = sellmeier(
    "calcite o", (0.73358749, 0.0), (0.96464345, 1.94325203e-2), (1.82831454, 120.0)
)
CALCITE_E = sellmeier(
    "calcite e", (0.35859695, 0.0), (0.82427830, 1.06689543e-2), (0.14429128, 120.0)
)
BK7 = sellmeier(
    "BK7",
    (1.03961212, 0.00600069867),
    (0.231792344, 0.0200179144),
    (1.01046945, 103.560653),
)
CALCITE = uniaxial_medium(CALCITE_O, CALCITE_E)
MGF2 = uniaxial_medium(magnesium_fluoride(axis="o"), magnesium_fluoride(axis="e"))
GLASS = SpatialMedium(material=BK7)


def glass(index: complex) -> SpatialMedium:
    """A medium of one index."""
    return SpatialMedium(material=complex(index))


def along(axis: tuple[float, float, float] | np.ndarray) -> CrystalOrientation:
    """The orientation with the optic axis (principal 3) along `axis`, plate frame."""
    third = np.asarray(axis, float) / np.linalg.norm(axis)
    first = np.cross(np.eye(3)[2 if abs(third[2]) < 0.9 else 0], third)
    first /= np.linalg.norm(first)
    return CrystalOrientation(np.stack([first, np.cross(third, first), third], -1))


def in_face(psi: float) -> CrystalOrientation:
    """The optic axis in the plate's face at `psi` from its x."""
    return along((math.cos(psi), math.sin(psi), 0.0))


def index_at(model: GlassIndex, omega: float = OMEGA) -> float:
    """The real index at one frequency."""
    return float(np.real(model.index(np.array([omega])))[0])


def group_index(model: GlassIndex, omega: float = OMEGA) -> float:
    """The group index at one frequency."""
    slope = float(np.real(model.dindex_domega(np.array([omega])))[0])
    return index_at(model, omega) + omega * slope


def pulsed(
    space: RadialGrid | FreeGrid,
    *,
    waist: float = 40e-6,
    jones: tuple[complex, ...] = (1.0,),
    fwhm: float = 30e-15,
    span: tuple[float, float] = (700e-9, 920e-9),
    trange: float = 400e-15,
    wavelength: float = WAVELENGTH,
    medium: SpatialMedium = AIR,
    grid: TimeGrid | None = None,
) -> FieldPlane:
    """A 1 uJ Gaussian beam and pulse at its waist, at the middle of both windows."""
    if grid is None:
        grid = EnvelopeGrid.from_limits(0.1, WAVELENGTH, span, trange)
    pulse = GaussianPulse(wavelength=wavelength, fwhm=fwhm, energy=1e-6)
    return FieldPlane.from_pulse(
        SpatialPulse(pulse, waist, jones=jones),
        grid,
        PlaneGeometry(0.0),
        space=space,
        medium=medium,
    )


def free_grid(plane: FieldPlane) -> FreeGrid:
    """A Cartesian or line plane's grid."""
    space = plane.basis.space
    assert isinstance(space, FreeGrid)
    return space


def with_samples(plane: FieldPlane, samples: np.ndarray) -> FieldPlane:
    """The plane with other samples."""
    return dataclasses.replace(plane, samples=samples)


def delayed(plane: FieldPlane, delay: float, component: int | None = None):
    """The plane with one component, or all, `delay` s later."""
    samples = np.array(plane.samples)
    some = slice(None) if component is None else slice(component, component + 1)
    samples[:, some] *= np.exp(1j * np.asarray(plane.grid.omega) * delay)
    return with_samples(plane, samples)


def on_column(radius: float, angle: float) -> float:
    """The angle nearest `angle` that a window of half-width `radius` has a column at.

    A window a whole number of times as wide has that column too, so that a beam turned
    to it in both goes the same way.
    """
    step = math.pi / radius
    return math.asin(round(K0 * math.sin(angle) / step) * step / K0)


def turned(plane: FieldPlane, angle: float) -> FieldPlane:
    """The plane with every column moved to `angle` in x, at the carrier's k."""
    space = free_grid(plane)
    # The optics field exp(+i kappa x) is stored in the column k = -kappa.
    step = -round(K0 * math.sin(angle) / float(space.k_x[1]))
    samples = np.asarray(plane.samples)
    cube = samples.reshape(space.n_y, space.n_x, *samples.shape[1:])
    return with_samples(plane, np.roll(cube, step, axis=1).reshape(samples.shape))


def crossed(plane: FieldPlane, angle: float) -> FieldPlane:
    """Two copies of the plane, at `angle` and at minus `angle` in x."""
    return with_samples(
        plane, turned(plane, angle).samples + turned(plane, -angle).samples
    )


def waves(
    template: FieldPlane, amplitudes: Mapping[float, tuple[complex, complex]]
) -> FieldPlane:
    """Plane waves at the carrier's bin: ``{kappa_x / k0: (E_x, E_y)}``.

    Each lies in the column nearest its angle, with `amplitudes` scaled so that
    ``cos(theta) |E_y|^2`` and ``|E_x|^2 / cos(theta)`` compare as energies.
    """
    space, grid = free_grid(template), template.grid
    samples = np.zeros((space.n_columns, 2, grid.n_omega), complex)
    at = int(np.argmin(np.abs(grid.omega - OMEGA)))
    for kappa, field in amplitudes.items():
        samples[wave_column(space, kappa), :, at] = field
    return with_samples(template, 1e3 * samples)


def wave_column(space: FreeGrid, kappa: float) -> int:
    """The column in the row k_y = 0 nearest ``kappa_x = kappa k0``."""
    return int(np.argmin(np.abs(np.asarray(space.k_x) + kappa * K0)))


def node_energy(plane: FieldPlane, component: int | None = None) -> np.ndarray:
    """``|E|^2`` at each node, summed over the band and one or all components."""
    field = plane.node_spectra()
    some = field if component is None else field[:, component : component + 1]
    weights = energy_weights(plane.grid.n_omega, plane.grid.dt, kind=plane.grid.kind)
    return np.sum(np.abs(some) ** 2, axis=1) @ weights


def beam_centre(plane: FieldPlane, component: int | None = None) -> np.ndarray:
    """The centroid ``(x, y)`` in the window, m."""
    space = free_grid(plane)
    return np.array(centroid(node_energy(plane, component), space))


def in_time(plane: FieldPlane, component: int | None = None) -> np.ndarray:
    """The power at each time of an envelope plane, any unit."""
    assert plane.grid.kind == "envelope"
    internal = spectrum_to_internal(plane.samples, kind="envelope")
    some = internal if component is None else internal[:, component : component + 1]
    return np.sum(np.abs(np.fft.ifft(some, axis=-1)) ** 2, axis=(0, 1))


def arrival(plane: FieldPlane, component: int | None = None) -> float:
    """The centroid in time, s."""
    power = in_time(plane, component)
    return float(power @ np.asarray(plane.grid.t) / np.sum(power))
