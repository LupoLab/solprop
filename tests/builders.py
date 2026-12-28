# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Shared builders for tests: construction code several test modules repeated.

A builder here replaces copies that were the same code, so a migrated test builds
exactly what it built before; a builder that assembles a problem or a simulation was
pinned, when it was migrated, by the configuration hash of what the old copies built.
"""

import dataclasses
import math
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any, Literal

import numpy as np

from legacy_geometry import LEGACY_GRID, bare_absorber
from march_bounds import FIXED_ORDER
from solprop._helpers import PLAIN, Helpers
from solprop.backends.numpy_ref import NumpyRefBackend
from solprop.boundaries import DEFAULT_BOUNDARY_N, Absorber, absorber
from solprop.constants import EPS0, C
from solprop.coupling import FieldPlane
from solprop.crystal.branches import berreman_matrices
from solprop.crystal.medium import CrystalMedium
from solprop.crystal.tensor import contract, symmetric_part
from solprop.driver import Simulation
from solprop.driver.scan import ScanPoint
from solprop.exceptions import GridError
from solprop.grid import EnvelopeGrid, FieldGrid, TimeGrid
from solprop.physdata.glasses import GlassIndex, SellmeierGlass
from solprop.stats import StatsSpec
from solprop.stepper import FixedSchedule
from solprop.translate.problem import PropagationProblem
from solprop.translate.run_request import RunRequest

__all__ = [
    "HASH_PROBE",
    "TEST_INDEX_RANGE",
    "biaxial_medium",
    "constant_index",
    "fixed_fibre_point",
    "grid_at",
    "held_collar",
    "launch_derivative",
    "live_nyquist",
    "load_reference",
    "matched_grids",
    "numpy_ref_launch_derivative",
    "one_pole_index",
    "polynomial_index",
    "random_kleinman_tensor",
    "random_rotation",
    "reference_trial",
    "run_python",
    "scaled_berreman",
    "stage_helpers",
    "to_envelope",
    "uniaxial_medium",
]

HASH_PROBE = textwrap.dedent(
    """\
    from solprop.driver.simulation import Simulation

    def run(self, *args, **kwargs):
        print(self.metadata().configuration_hash())
        raise SystemExit(0)

    Simulation.run = run
    """
)
"""A prefix for an exported script: its run prints the configuration hash and exits."""


def matched_grids(
    length: float,
    reference_wavelength: float,
    wavelength_limits: tuple[float, float],
    trange: float,
) -> tuple[FieldGrid, EnvelopeGrid, int]:
    """Return a field grid and an envelope grid whose bins coincide, and the carrier's.

    Both share the fine time step, so their fine axes have one length and one
    spacing, and both are referenced to the field bin nearest `reference_wavelength`,
    so the envelope's axis is that bin plus whole spacings and the two frames move at
    one velocity. A field grid's axis does not depend on its reference, so moving the
    reference onto a bin changes nothing else. Envelope and field runs on them are one
    model in two layouts (:func:`to_envelope`).

    - Returns: the field grid, the envelope grid and the carrier's field index.
    """
    first = FieldGrid.from_limits(
        length, reference_wavelength, wavelength_limits, trange
    )
    carrier = int(np.argmin(np.abs(first.omega - first.omega0)))
    wavelength = 2 * np.pi * C / float(first.omega[carrier])
    field = dataclasses.replace(first, reference_wavelength=wavelength)
    envelope = EnvelopeGrid.from_limits(
        length, wavelength, wavelength_limits, trange, dt=field.dt_fine, thg=False
    )
    assert envelope.n_to == field.n_to
    assert envelope.d_omega == field.d_omega
    assert np.array_equal(field.omega, first.omega)
    return field, envelope, carrier


def to_envelope(
    state: np.ndarray, field: FieldGrid, envelope: EnvelopeGrid, carrier: int
) -> np.ndarray:
    """Return a field state on :func:`matched_grids`' envelope grid, bin for bin.

    The envelope is the analytic signal, twice the one-sided spectrum, without its
    carrier; each layout's raw DFT carries its own ``1/n_t`` and its own ``(-1)^k``
    phase origin on the storage index (``conventions.md`` sections 3 and 4), so a
    field bin ``carrier + m`` is envelope bin ``m`` times ``2 (-1)^carrier`` and the
    ratio of the two ``n_t``. Envelope bins with no field bin are zero.

    - ``state``: shape ``(..., field.n_omega)``.
    - Returns: shape ``(..., envelope.n_omega)``.
    """
    offset = np.rint((envelope.omega - field.omega[carrier]) / field.d_omega)
    index = carrier + offset.astype(int)
    inside = (index >= 0) & (index < field.n_omega)
    out = np.zeros((*state.shape[:-1], envelope.n_omega), dtype=complex)
    scale = 2.0 * (-1.0) ** carrier * envelope.n_t / field.n_t
    out[..., inside] = scale * state[..., index[inside]]
    return out


def load_reference(
    backend: Any,
    field: Any = None,
    *,
    noise: Any = None,
    z: float | None = None,
    resume: bool = False,
) -> Any:
    """Load a ``numpy_ref`` backend's workspace as a session loads its start.

    The state masked to the active band, with the ``input`` noise's draw at the
    launch (:meth:`solprop.backends.numpy_ref.workspace.NumpyWorkspace.load`), for the
    workspace- and engine-level checks; no monitor is bound and nothing is stepped.

    - ``field``: the state; the problem's launch by default.
    - ``z``: its position, m; the problem's entrance by default.
    - Returns: the committed state.
    """
    workspace = backend.workspace
    problem = workspace.problem
    values = problem.initial.field0 if field is None else field
    workspace.load(
        np.ascontiguousarray(values, dtype=np.complex128),
        noise,
        z=float(problem.initial.z) if z is None else float(z),
        resume=resume,
    )
    return workspace.committed()


def grid_at[G: TimeGrid](grid: G, length: float) -> G:
    """Return `grid` with another length, m, and every sample as it was.

    A run ends at its grid's length (SEP 51), so a test that ran a short window of a
    longer grid shortens the grid instead. The length also sets the default absorber's
    reference length; :func:`held_collar` keeps the rates the old length gave.
    """
    return dataclasses.replace(grid, length=length)


def live_nyquist(grid: FieldGrid) -> FieldGrid:
    """Return `grid` with its spectral collar widened past its Nyquist bin.

    No field grid that validates has one; :func:`dataclasses.replace` does not
    validate, so a test can reach the end-bin weights of a spectral statistic where they
    differ from the interior ones. The Nyquist bin becomes active, its window non-zero.
    """
    collar = dataclasses.replace(grid.omega_collar, zero_high=1.1 * grid.omega[-1])
    return dataclasses.replace(grid, omega_collar=collar)


def held_collar(grid: TimeGrid, length: float) -> Absorber:
    """Return the default collar on `grid`, at the rates a grid of `length` gave.

    :func:`solprop.driver.settings.default_collar` with its reference length pinned to
    ``length / DEFAULT_BOUNDARY_N``, m, so that shortening a test's grid to the window
    it runs (:func:`grid_at`) leaves its absorber unchanged.
    """
    reference = length / DEFAULT_BOUNDARY_N
    try:
        return absorber(grid, boundary_length=reference)
    except GridError:
        return absorber(grid, boundary_length=reference, temporal=False)


def launch_derivative(backend: NumpyRefBackend, problem: PropagationProblem) -> Any:
    """Return an open ``numpy_ref`` backend's stage derivative ``N(E, z=0)`` at launch.

    The backend is loaded with the problem's launch field, hoisted to z = 0 and asked
    for its nonlinear stage there with unit stage weights, as the first stage of a
    trial is.
    """
    state = load_reference(backend, problem.initial.field0)
    backend.workspace.hoist(0.0)
    return backend.workspace.nonlinear(
        state,
        backend.workspace.stage_scalars(0.0, 0.0),
        np.ones(problem.shape, complex),
    )


def reference_trial(backend: Any, z: float, dz: float) -> tuple[float, Any]:
    """Return a ``numpy_ref`` trial's norm and raw end state, committing nothing.

    A Runge-Kutta engine over the backend's workspace forms the trial from the
    committed state and holds it; its end state is before the accepted step's finish.
    """
    engine = backend._runge_kutta(backend.workspace)
    norm = engine.trial(z, dz)
    return norm, engine.trial_state


def numpy_ref_launch_derivative(
    problem: PropagationProblem, run_request: RunRequest, grid: TimeGrid
) -> Any:
    """Open ``numpy_ref`` on the problem, return :func:`launch_derivative`, close it."""
    backend = NumpyRefBackend(problem, run_request, grid=grid)
    try:
        return launch_derivative(backend, problem)
    finally:
        backend.close()


def stage_helpers(backend: object) -> Helpers:
    """Return the scalar evaluations a backend's march forms its stage tables with.

    Native's own record (``NativeBackend.helpers``); the reference evaluates with the
    plain forms, ``PLAIN`` (SEP 29 section 6.6).
    """
    return getattr(backend, "helpers", PLAIN)


def run_python(path: Path) -> "subprocess.CompletedProcess[str]":
    """Run a written script with this interpreter in its own folder, as a person would.

    A fresh process, so without the tests' type hook; asserts it exits cleanly, showing
    its standard error if not, and returns the completed process.
    """
    result = subprocess.run(
        [sys.executable, str(path)],
        capture_output=True,
        text=True,
        check=False,
        cwd=path.parent,
    )
    assert result.returncode == 0, result.stderr
    return result


def fixed_fibre_point(
    point: ScanPoint,
    backend: str = "numpy_ref",
    noise: Literal["input", "modified"] = "modified",
) -> Simulation:
    """Build a scan point's millimetre of fibre on a fixed four-step schedule.

    The point's index scales the nonlinearity, the dispersion and the peak power; its
    seed draws the noise. The former grid without a collar: a short fixed schedule is
    refused beside the default collar, and the scan tests that build it are about
    scans, not boundaries.
    """
    grid = EnvelopeGrid.from_limits(0.001, 835e-9, (500e-9, 2e-6), 1e-12, **LEGACY_GRID)
    return Simulation.from_gnlse(
        0.11 * (point.index + 1),
        0.001,
        [0.0, 0.0, -1.183e-26 * (point.index + 1)],
        wavelength=835e-9,
        grid=grid,
        absorber=bare_absorber(grid),
        width=100e-15,
        peak_power=float(point.index + 1),
        shape="sech",
        save_planes=[0.0005, 0.001],
        schedule=FixedSchedule.uniform(
            0.0, 0.001, 0.00025, save_planes=[0.0005, 0.001]
        ),
        stats=StatsSpec(names=("energy", "peak_power"), periodic=("energy",), period=2),
        noise=noise,
        seed=point.seed,
        # The fixed order leaves no controller decision on the prescribed schedule.
        integrator=FIXED_ORDER,
        backend=backend,
    )


TEST_INDEX_RANGE = (100e-9, 10e-6)
"""The wavelength range in m of the crystal tests' index models: 100 nm to 10 um."""


def constant_index(
    n: float, *, wavelength_range: tuple[float, float] = TEST_INDEX_RANGE
) -> GlassIndex:
    """Build a dispersionless real index `n`: one Sellmeier pole at zero wavelength.

    A pole at ``lambda_j = 0`` adds ``B_j`` to ``n^2`` at every wavelength, so
    ``B = n^2 - 1`` gives ``n`` exactly, with a zero derivative.
    """
    return SellmeierGlass(
        name="constant",
        source=f"constant/{n}",
        wavelength_range=wavelength_range,
        citation="a dispersionless test index",
        poles=((n**2 - 1.0, 0.0),),
    )


def axial_field_excess(plane: FieldPlane) -> np.ndarray:
    """Return what a capillary plane's exact flux exceeds its modal power by, per bin.

    A mode's power goes as ``cos(theta) |E|^2``, ``sin(theta) = u c / (omega a)``, and
    the flux of its free-space field as the azimuthal mean of s and p,
    ``(cos(theta) + 1 / cos(theta)) / 2``: higher by ``theta^2 / 2`` to leading order.

    - Returns: the relative excess, weighted by the modes' powers, shape ``(n_omega,)``.
    """
    omega, profiles = plane.grid.omega, plane.profiles
    assert profiles is not None
    power = np.sum(np.abs(plane.samples) ** 2, axis=1)
    share = power / np.maximum(np.sum(power, axis=0), 1e-300)
    sine = profiles.u[:, None] * C / (np.maximum(omega, 1.0) * profiles.radius)
    return 0.5 * np.sum(share * sine**2, axis=0)


def one_pole_index(
    strength: float,
    pole: float,
    *,
    wavelength_range: tuple[float, float] = TEST_INDEX_RANGE,
) -> GlassIndex:
    """Build ``n^2 = 1 + B lambda^2 / (lambda^2 - lambda_0^2)``, `pole` in microns.

    Normally dispersive (``n`` falls with wavelength) above the pole.
    """
    return SellmeierGlass(
        name="one-pole",
        source=f"one-pole/{strength}/{pole}",
        wavelength_range=wavelength_range,
        citation="a one-pole test index",
        poles=((strength, pole),),
    )


@dataclasses.dataclass(frozen=True, kw_only=True, eq=False)
class _PolynomialIndex(GlassIndex):
    """A real index, a polynomial in ``omega - reference_omega``."""

    coefficients: tuple[float, ...]
    reference_omega: float

    def _index_and_derivative(self, omega: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        offset = np.asarray(omega, dtype=np.float64) - self.reference_omega
        index = np.polynomial.polynomial.polyval(offset, self.coefficients)
        slope = np.polynomial.polynomial.polyval(
            offset, np.polynomial.polynomial.polyder(self.coefficients)
        )
        return index.astype(complex), slope.astype(complex)


def polynomial_index(
    coefficients: tuple[float, ...],
    reference_omega: float,
    *,
    wavelength_range: tuple[float, float] = TEST_INDEX_RANGE,
) -> GlassIndex:
    """Build ``n = sum_k c_k (omega - reference_omega)^k``, `reference_omega` in rad/s.

    `coefficients` are ``c_0, c_1, ...`` in units of (s/rad)^k, ascending. A
    difference of two such indices has its zeros where the test puts them, which a
    Sellmeier pair can only approximate.
    """
    return _PolynomialIndex(
        name="polynomial",
        source=f"polynomial/{coefficients}/{reference_omega}",
        wavelength_range=wavelength_range,
        citation="a polynomial test index",
        coefficients=coefficients,
        reference_omega=reference_omega,
    )


def _as_index(n: float | GlassIndex) -> GlassIndex:
    return n if isinstance(n, GlassIndex) else constant_index(n)


def biaxial_medium(
    n1: float | GlassIndex,
    n2: float | GlassIndex,
    n3: float | GlassIndex,
    d: np.ndarray | None = None,
    *,
    symmetry_tolerance: float = 1e-12,
    chi3: float | None = None,
) -> CrystalMedium:
    """Build a crystal with principal indices `n1`, `n2`, `n3` and tensor `d` in m/V.

    A float index is dispersionless (:func:`constant_index`); a model is used as it
    is. `d` (shape (3, 6), ``form="d"``) defaults to zero. The default
    `symmetry_tolerance` is far above the rounding of a hand-built symmetric tensor's
    defect (about 1e-16) and far below any physical asymmetry.
    """
    return CrystalMedium(
        permittivity=(_as_index(n1), _as_index(n2), _as_index(n3)),
        chi2=np.zeros((3, 6)) if d is None else d,
        form="d",
        source="a test tensor",
        symmetry_tolerance=symmetry_tolerance,
        chi3=chi3,
        chi3_source=None if chi3 is None else "a test chi3",
    )


def uniaxial_medium(
    n_o: float | GlassIndex,
    n_e: float | GlassIndex,
    d: np.ndarray | None = None,
    *,
    symmetry_tolerance: float = 1e-12,
    chi3: float | None = None,
) -> CrystalMedium:
    """Build a uniaxial crystal, optic axis along principal axis 3, as biaxial_medium.

    Built by :meth:`CrystalMedium.uniaxial`, so the ordinary model serves axes 1 and 2
    as one object and the medium's ``optic_class`` is "uniaxial".
    """
    return CrystalMedium.uniaxial(
        ordinary=_as_index(n_o),
        extraordinary=_as_index(n_e),
        chi2=np.zeros((3, 6)) if d is None else d,
        form="d",
        source="a test tensor",
        symmetry_tolerance=symmetry_tolerance,
        chi3=chi3,
        chi3_source=None if chi3 is None else "a test chi3",
    )


def random_rotation(rng: np.random.Generator) -> np.ndarray:
    """Draw a proper rotation, Haar-distributed on SO(3).

    QR of a Gaussian matrix with the signs of R's diagonal fixed is Haar-distributed on
    O(3); flipping one column if needed gives a proper rotation.
    """
    q, r = np.linalg.qr(rng.standard_normal((3, 3)))
    q = q * np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q


def random_kleinman_tensor(rng: np.random.Generator) -> np.ndarray:
    """Draw a fully symmetric contracted tensor, entries of order 1 pm/V, in m/V."""
    return contract(symmetric_part(1e-12 * rng.standard_normal((3, 3, 3))))


_IMPEDANCE_SCALE = np.array([1.0, 1.0, 1.0 / (EPS0 * C), 1.0 / (EPS0 * C)])
"""Multiplies the magnetic rows by the vacuum impedance (SEP 8 section 6.1, rule 2)."""


def scaled_berreman(
    permittivity: np.ndarray,
    omega: np.ndarray | float,
    k_x: np.ndarray | float,
    k_y: np.ndarray | float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the Berreman ``K`` with ``Z0 H`` in place of ``H``, and ``C`` unscaled.

    One sample, or a batch whose arrays broadcast together.

    The similarity ``S K S^-1``, ``S = diag(1, 1, Z0, Z0)``, puts every entry of ``K``
    on the scale ``omega / c``, as the solver does before its eigensolve.
    """
    k_matrix, c_matrix = berreman_matrices(
        permittivity, np.asarray(omega), np.asarray(k_x), np.asarray(k_y)
    )
    scaled = k_matrix * _IMPEDANCE_SCALE[:, None] / _IMPEDANCE_SCALE[None, :]
    return scaled, c_matrix


def uniaxial_walk_off(theta: float, n_o: float, n_e: float) -> tuple[float, float]:
    """The extraordinary phase index and walk-off angle at ``theta`` from the axis.

    A closed form, independent of the crystal package. In the principal frame
    ``k = (sin, 0, cos)``, ``D`` is along ``(cos, 0, -sin)`` and
    ``E = eps^-1 D = (cos / n_o^2, 0, -sin / n_e^2)``: ``E . D = 1 / n^2`` gives
    ``1 / n^2 = cos^2 / n_o^2 + sin^2 / n_e^2``, and
    ``|E x D| = sin cos |1 / n_o^2 - 1 / n_e^2|`` gives
    ``tan rho = (n^2 / 2) sin 2 theta |1 / n_e^2 - 1 / n_o^2|``. ``D`` is transverse,
    so ``rho`` is also the field's tilt out of the plane normal to ``k``.
    """
    index = (math.cos(theta) ** 2 / n_o**2 + math.sin(theta) ** 2 / n_e**2) ** -0.5
    rho = math.atan(
        0.5 * index**2 * math.sin(2.0 * theta) * abs(1.0 / n_e**2 - 1.0 / n_o**2)
    )
    return index, rho
