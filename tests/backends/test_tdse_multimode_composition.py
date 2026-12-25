# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Compose the TDSE source's gate, band and continuation at two modes (SEP 63, T8).

Each case drives a manufactured atom at every radial node with the field of HE_11 and
HE_12 together and compares every mode's assembled source with a reference built here:
the node currents' transforms, projected by this module's own sum over the nodes. (a)
and (b) go through the provider binding, so the atom receives the rows a run would send.

The bounds are the source's own per-bin rounding budget of the same evaluation, twice:
one for the source and one for the reference, a matched computation (SEP 25, class R).
"""

import warnings
from typing import Any

import numpy as np
import pytest
from numpy.testing import assert_array_equal
from tests.backends.test_tdse_continuation import N0, K, antiderivative
from tests.edge_source_cases import EdgeCase, case_from_problem, evaluate
from tests.hacc_cases import (
    alpha_law,
    argon_response,
    cubic_current,
    hacc_response,
    install,
    preset_basis,
)

from solprop.backends.tdse_source import (
    _current_operands,
    _current_part,
    atomic_edge_source,
    atomic_sources,
    drive_fields,
    node_fields,
    project_atomic_sources,
)
from solprop.constants import EPS0, C
from solprop.driver import Simulation, tdse
from solprop.exceptions import SolpropWarning
from solprop.fourier import forward
from solprop.grid import FieldGrid, planck_taper
from solprop.nonlinear.tdse import (
    TDSEAtomicWindow,
    TDSEDriveBand,
    TDSEExecution,
    TDSEGasResponse,
)
from solprop.translate.linop import power_weight_at
from solprop.translate.tdse import drive_band_weight

GAMMA = 5.21e-53
"""A per-atom cubic coefficient of helium's order, m^3 (V/m)^-2."""

RATIO = 0.25
"""A declared share of optmat's cubic term, exact in binary."""

OMEGA0 = 2 * np.pi * C / 800e-9


@pytest.fixture
def fake(monkeypatch):
    return install(monkeypatch)


def _case(
    response: TDSEGasResponse, gas: str, trange: float, law: Any = None
) -> EdgeCase:
    """Translate a two-mode capillary on eight Gauss nodes; nothing is propagated."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SolpropWarning)
        simulation = Simulation.from_capillary(
            256e-6,
            1e-3,
            gas,
            0.1,
            wavelength=800e-9,
            wavelength_limits=(400e-9, 1.6e-6),
            trange=trange,
            fwhm=6e-15,
            energy=1e-6,
            modes=2,
            radial_rule="gauss",
            n_r=8,
            noise=None,
            tdse=response,
            tdse_law=law,
            tdse_execution=TDSEExecution(max_batch_rows=8),
        )
        grid = simulation.grid
        assert isinstance(grid, FieldGrid)
        return case_from_problem(simulation.translate(), grid, 0.0)


def _pulse(times, centre, fwhm, omega=OMEGA0) -> np.ndarray:
    """A Gaussian pulse of unit peak with its carrier's crest at its centre."""
    envelope = np.exp(-2 * np.log(2) * ((times - centre) / fwhm) ** 2)
    return envelope * np.cos(omega * (times - centre))


def _spectrum(*amplitudes) -> np.ndarray:
    """The lab-frame spectrum of each mode's amplitude, given in sqrt(W)."""
    return np.stack([forward(one, kind="field") for one in amplitudes])[:, None]


def _call(case: EdgeCase, drive: np.ndarray) -> Any:
    """Evaluate the fake atom on `drive` through the binding, as a run does."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SolpropWarning)
        binding = tdse.prepare_binding(
            case.descriptor, TDSEExecution(max_batch_rows=8), len(drive)
        )
        try:
            binding.reserve(1)
            return binding.evaluate(drive, z=0.0, purpose="startup")
        finally:
            binding.close()


def _assembled(case: EdgeCase, lab, result, whole, drive) -> tuple[Any, np.ndarray]:
    """Return every mode's source and the current's per-bin rounding budget."""
    problem, bundle = case.problem, case.bundle
    polarisation, current = atomic_sources(drive, result, problem, bundle, whole=whole)
    edge = atomic_edge_source(result, problem, bundle, fields=drive)
    source, _ = project_atomic_sources(
        polarisation,
        current,
        result,
        problem,
        bundle,
        case.prefactor,
        edge=edge,
        fields=drive,
    )
    part = _current_part(
        _current_operands(current, edge, result, problem, bundle, None, (None, None)),
        problem.transform.projection,
        problem,
        bundle,
    )
    assert part.bounds is not None
    transform, edge_term, rest = part.bounds
    return source[:, 0], (transform + edge_term + rest)[:, 0]


def _projected(case: EdgeCase, node_spectra: np.ndarray) -> np.ndarray:
    """Return each mode's source of a macroscopic node current's raw fine spectra.

    ``-(crop scale) sum_q P_mq J_q / (2 eps0 c W_m)`` on the active bins, with this
    module's own sum over the nodes.
    """
    problem = case.problem
    cropped = node_spectra[:, problem.grids.crop_index]
    weight = power_weight_at(problem, 0.0)[:, 0]
    modal = np.zeros((problem.shape[0], case.omega.size), dtype=np.complex128)
    for mode, row in enumerate(problem.transform.projection):
        for share, spectrum in zip(row, cropped, strict=True):
            modal[mode] += share * spectrum
    active = case.active
    source = np.zeros_like(modal)
    source[:, active] = (
        -problem.grids.crop_scale / (2 * EPS0 * C) * modal[:, active]
    ) / weight[:, active]
    return source


def _over_i_omega(case: EdgeCase, spectra: np.ndarray) -> np.ndarray:
    """Divide raw fine spectra by ``i omega``, zero at the zero frequency."""
    omega = 2 * np.pi * np.fft.rfftfreq(case.grid.n_to, case.grid.dt_fine)
    result = np.zeros_like(spectra)
    result[:, 1:] = spectra[:, 1:] / (1j * omega[1:])
    return result


def _edge_free(case: EdgeCase, remainder: np.ndarray) -> np.ndarray:
    """Return ``F[g S] - F[g' S] / (i omega)`` of each node's macroscopic current."""
    gate = case.descriptor.source_gate()
    slope = case.descriptor.source_gate_derivative()
    return np.fft.rfft(gate * remainder) - _over_i_omega(
        case, np.fft.rfft(slope * remainder)
    )


def _norms(values: np.ndarray) -> np.ndarray:
    """Return each mode's 2-norm."""
    return np.linalg.norm(values, axis=-1)


def test_a_cubic_atom_in_the_closing_taper_gives_each_mode_its_edge_free_source(fake):
    """(a) The pulse sits in the trailing taper, so the atom's cube is that of the
    gated field and both the gate and its edge term act."""
    response = hacc_response(
        preset_basis(1), atomic_window=TDSEAtomicWindow(60e-15, 5e-15, "none")
    )
    fake.response = alpha_law(1.0, cubic=1.0, gamma=GAMMA)
    case = _case(response, "He", 120e-15)
    times = case.grid.t
    lab = _spectrum(
        3e4 * _pulse(times, 27.5e-15, 6e-15), 2e4 * _pulse(times, 26e-15, 6e-15)
    )
    whole = node_fields(case.problem, lab, case.bundle)
    result = _call(case, whole)
    source, budget = _assembled(case, lab, result, whole, whole)
    gate = case.descriptor.source_gate()
    assert gate is not None
    spacing, density = case.descriptor.spacing, case.bundle.density
    # The provider's lattice is the window's own samples: the gated field's cube is
    # differentiated there, and is zero at both of its ends.
    window = case.descriptor.atomic_window
    assert window is not None
    span = slice(window.first, window.last + 1)
    remainder = np.zeros_like(whole)
    remainder[:, span] = density * cubic_current(
        (gate * whole)[:, span], spacing, GAMMA
    )
    expected = _projected(case, _edge_free(case, remainder))
    # The atom's total holds its first order, about 1e5 times the cubic remainder
    # here, whose rounding passes the subtraction; the budget counts the operands
    # after it.
    first = result.first_order_current
    lost = np.finfo(float).eps * np.linalg.norm(density * first * gate, axis=-1)
    weight = power_weight_at(case.problem, 0.0)[:, 0][:, case.active]
    passed = (
        case.problem.grids.crop_scale
        / (2 * EPS0 * C)
        * np.sqrt(case.grid.n_to)
        * (np.abs(case.problem.transform.projection) @ lost)
        / np.min(np.abs(weight), axis=-1)
    )
    allowed = 2 * _norms(budget) + np.sqrt(case.active.sum()) * passed
    assert np.all(_norms(source - expected) <= allowed)
    assert np.all(allowed < 1e-6 * _norms(expected))
    # The Kerr route forms the cube of the whole field under the lattice's collar.
    collar = case.problem.grids.t_window_fine
    kerr = density * cubic_current(whole, spacing, GAMMA)
    other = _projected(case, np.fft.rfft(collar * kerr))
    assert np.all(_norms(source - other) > 0.1 * _norms(other))


@pytest.mark.parametrize("policy", ["optmat_cubic", "optmat_complement"])
def test_argon_s_atom_takes_the_banded_gated_drive_and_the_kerr_term_the_whole_field(
    fake, policy
):
    """(b) SEP 56's check 18 at two modes, with light beyond the band's stop and light
    in the window's tapers."""
    band = TDSEDriveBand(700e-9, 600e-9)
    extra: dict[str, Any] = (
        {"cubic_ratio": RATIO} if policy == "optmat_complement" else {}
    )
    # At the 3 GV/m here, a fifth order of the cubic one's size.
    fifth = 2.0**-226
    fake.response = alpha_law(1.0, cubic=1.0, gamma=GAMMA, lambda5=fifth, material="Ar")
    fake.third = lambda fields, spacing: cubic_current(fields, spacing, GAMMA)
    response = argon_response(
        kerr_model=policy,
        drive_band=band,
        atomic_window=TDSEAtomicWindow(30e-15, 5e-15, "none"),
        **extra,
    )
    case = _case(response, "Ar", 60e-15)
    problem, bundle, times = case.problem, case.bundle, case.grid.t
    weight = drive_band_weight(band, problem.grids.omega)
    slow = _spectrum(
        3e4 * _pulse(times, 0.0, 6e-15), 2e4 * _pulse(times, 12e-15, 6e-15)
    )
    blue = _spectrum(
        1e4 * _pulse(times, 0.0, 12e-15, 2 * np.pi * C / 480e-9),
        1e4 * _pulse(times, 2e-15, 12e-15, 2 * np.pi * C / 480e-9),
    )
    # Exactly the bins the band stops: the atom must not see them at all.
    blue = np.where(weight == 0.0, blue, 0.0)
    lab = slow + blue
    kerr = problem.responses.kerr_coefficients
    descriptor, gate = case.descriptor, case.descriptor.source_gate()
    window = descriptor.atomic_window
    assert kerr is not None and gate is not None and window is not None
    span = slice(window.first, window.last + 1)

    def parts(spectrum):
        """Return the source, its budget, and the two reference parts."""
        whole = node_fields(problem, spectrum, bundle)
        drive = drive_fields(problem, spectrum, bundle, whole)
        result = _call(case, drive)
        source, budget = _assembled(case, spectrum, result, whole, drive)
        rows = (gate * drive)[:, span]
        atom = fifth * rows**5
        if policy == "optmat_complement":
            # The atom's own cubic stays, and the declared share of optmat's goes.
            atom = atom + cubic_current(rows, descriptor.spacing, GAMMA)
            share = RATIO * kerr.coefficient * bundle.kerr_density / bundle.density
            atom = atom - cubic_current(rows, descriptor.spacing, share / EPS0)
        remainder = np.zeros_like(whole)
        remainder[:, span] = bundle.density * atom
        collar = problem.grids.t_window_fine
        cube = kerr.coefficient * bundle.kerr_density * collar * whole**3
        modal = np.einsum(
            "mq,qw->mw",
            problem.transform.projection,
            np.fft.rfft(cube)[:, problem.grids.crop_index],
        )
        # The polarisation's prefactor holds the crop scale already.
        optmat = case.prefactor[:, 0] * modal
        optmat[:, ~case.active] = 0.0
        return source, budget, _projected(case, _edge_free(case, remainder)), optmat

    source, budget, atom, optmat = parts(lab)
    # The budget is the current's. The polarisation's transform and the subtraction of
    # the provider's lower orders round on their own scales, far above it; both are
    # rounding-level against the parts asserted visible below.
    allowed = 2 * _norms(budget) + 1e-12 * _norms(optmat) + 1e-9 * _norms(atom)
    assert np.all(_norms(source - atom - optmat) <= allowed)
    for part in (atom, optmat):
        assert np.all(_norms(part) > 1e3 * allowed)
    # Without the light beyond the stop: the same atom, another Kerr term.
    without, _, same, other = parts(slow)
    assert_array_equal(atom, same)
    assert np.all(_norms(optmat - other) > 0.01 * _norms(other))
    difference = (source - without) - (optmat - other)
    assert np.all(_norms(difference) <= 2 * allowed)


def test_each_mode_s_continued_source_is_the_free_charges_on_the_whole_lattice():
    """(c) SEP 60's P2 with norms born inside every plateau, different at each node,
    and HE_12 behind HE_11, so that the field in and after the taper changes sign
    across the bore. The reference is ``(e^2/m_e) F[g_L n E] / (i omega)`` per node."""

    def case_of(duration, continuation):
        response = hacc_response(
            preset_basis(1),
            atomic_window=TDSEAtomicWindow(duration, 5e-15, continuation),
        )
        return _case(response, "He", 160e-15)

    first = case_of(40e-15, "escaped_electrons")
    times = first.grid.t
    # A long HE_12 pulse reaches every window's closing taper and passes it.
    late = planck_taper(times, 5e-15, 15e-15, 42e-15, 55e-15)
    lab = _spectrum(
        3e4 * _pulse(times, 0.0, 10e-15) + 6e3 * late * np.cos(OMEGA0 * times),
        2e4 * late * np.cos(OMEGA0 * times),
    )
    fields = node_fields(first.problem, lab, first.bundle)
    after = np.argmin(np.abs(first.times - 30e-15))
    crest = fields[:, after - 40 : after + 40]
    signs = np.sign(crest[np.arange(8), np.argmax(np.abs(crest[0])).repeat(8)])
    assert set(signs) == {-1.0, 1.0}
    share = np.linspace(1.0, 0.2, 8)[:, None]
    norm = N0 * share * planck_taper(first.times, -8e-15, 6e-15, 1.0, 2.0)
    collar = first.problem.grids.t_window_fine
    rate = K * collar * norm * fields
    reference = _projected(
        first, first.bundle.density * _over_i_omega(first, np.fft.rfft(rate))
    )
    absorbed = first.problem.grids.omega_window
    for duration in (40e-15, 60e-15, 80e-15):
        case, plain = case_of(duration, "escaped_electrons"), case_of(duration, "none")
        gate = case.descriptor.source_gate()
        window = case.descriptor.atomic_window
        assert gate is not None and window is not None
        span = slice(window.first, window.last + 1)
        inside = np.zeros_like(norm)
        inside[:, span] = norm[:, span]
        current = np.stack(
            [
                antiderivative(K * n * gate * e, case.grid.dt_fine)
                for n, e in zip(norm, fields, strict=True)
            ]
        )
        ours = evaluate(case, current, fields=fields, escaped=inside)
        held = evaluate(plain, current, fields=fields)
        assert ours.budget is not None and held.budget is not None
        record: Any = ours.diagnostics["continuation"]
        # Four budgets, as SEP 60's T2 counts them, and the term's alias diagnostic.
        alias = record["bands"]["active"]["alias_difference"]
        budget = _norms(ours.budget[:, 0])
        allowed = 4 * budget + alias
        error = _norms((ours.source[:, 0] - reference) * absorbed)
        assert np.all(error <= allowed)
        assert np.all(allowed < 1e-5 * _norms(reference * absorbed))
        # The term is resolved in both modes, and without it neither source is right.
        term = _norms((ours.source - held.source)[:, 0] * absorbed)
        assert np.all(term > 1e3 * budget)
        missed = _norms((held.source[:, 0] - reference) * absorbed)
        assert np.all(missed > 10 * allowed)
