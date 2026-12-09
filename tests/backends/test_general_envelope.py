# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The general modal route on an envelope grid against the same run on a field grid.

On grids whose bins coincide (``builders.matched_grids``) the analytic-signal cubic is
one model in two layouts: the field grid carries the one-sided spectrum of the real
field and projects the real part of the analytic polarisation, the envelope grid
carries the analytic signal without its carrier and projects the polarisation itself.
The cubic is homogeneous of degree two in the field and one in its conjugate, so the
carrier's phase cancels from it, and the only difference between the two frames is
the constant ``beta(omega0) - beta1 omega0`` an envelope grid's operator removes. Each
run is launched with the same state in its own layout (``builders.to_envelope``) and
stepped on the same ten-step schedule, and the field run, mapped to the envelope
layout and turned by the frame's phase, must equal the envelope run.

**The bound, written before any measurement**, is the compiled parity's
(``general_parity``): each run is within :func:`general_parity.source_bound`'s count
of the exact arithmetic per stage, carried through ten steps by
:func:`general_parity.ten_step_bound`, so the two are within twice it. The field run's
projection of ``Re P_a`` also folds the analytic polarisation's negative-frequency
content back into the band, which the envelope run does not carry; the launch is a
Gaussian two per cent of the carrier wide, so that content is below the
double-precision floor and is not counted. The frame's phase is read off the two
problems' own cumulative operators, and must be one constant over the shared bins to
the operators' rounding.

That count takes each step's linear half as ``16 u`` per backend, an operator of order
one. The twins' cumulative operators reach a phase ``|Phi|`` of tens to hundreds of
radians on the shared bins, each arm its own (the field grid keeps ``beta0``), and
each of Dormand-Prince's seven stages evaluates it: rounding that argument costs
``u |Phi|`` per stage in each arm, so :func:`phase_bound` adds
``7 STEPS u (|Phi_field| + |Phi_envelope|)``, with both maxima read off the problems.
"""

import dataclasses

import numpy as np
import pytest

from builders import matched_grids, to_envelope
from coupled_flow_cases import native_class
from general_parity import (
    GENERAL_CHI3,
    LENGTH,
    PAIR,
    PHI,
    STEPS,
    UNIT,
    conditioning,
    launch,
    launch_stage,
    nonlinear_scale,
    problem_for,
    source_bound,
    split_guide_with_kerr,
    ten_step_bound,
)
from modal_provider_cases import (
    GRIN_WAVELENGTH,
    general_guide,
    grin_guide,
    grin_provider,
)
from moving_guide_cases import combination_bound
from sessions.runs import bare, final_field
from solprop import fourier
from solprop.backends.numpy_ref import NumpyRefBackend
from solprop.backends.numpy_ref.source import _general_maps
from solprop.backends.registry import available
from solprop.backends.session import Start
from solprop.boundaries import DEFAULT_BOUNDARY_N, absorber
from solprop.modes import StepIndexMode
from solprop.modes.guide import ModalGuide
from solprop.modes.material import GasKerr, IndexMaterial, MaterialKerr, MaterialRegion
from solprop.nonlinear.raman import SilicaTensorResponse
from solprop.physdata import MaterialSelection, Mixture
from solprop.profiles import Linear
from solprop.stepper import LowStorageRungeKutta, Multistep
from solprop.translate.general import general_modal_route
from solprop.translate.linop import delta_phi

GRIDS = {
    "strand": (835e-9, (815e-9, 860e-9), 60e-15),
    "delayed": (835e-9, (815e-9, 860e-9), 1200e-15),
    "grin": (GRIN_WAVELENGTH, (1.0e-6, 1.06e-6), 100e-15),
}
"""Reference wavelength, limits in m and window in s of each case family's grids:
``general_grid``'s, ``grin_grid``'s, and a window long enough for a delayed response
(:func:`pulse`)."""

PULSE = 30e-15
"""The delayed case's pulse, ``exp(-(t / PULSE)^2)``, s."""

CASES = ("pair", "raman", "split", "grin", "moving", "gas")

FILL = Mixture.fill({"Ar": 1.0}, 2.0)
"""The gas case's exterior: 2 bar of argon at room temperature."""


def gas_strand(band):
    """Return a 1.5 um silica-like strand in argon, sampled over `band`, in rad/s.

    ``tests/backends/test_dispersive_kerr_routes.py``'s strand: a linear core and the
    gas region outside it, whose dispersive Kerr channel the symmetric evaluator
    resolves at each node.
    """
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
    solid, outside = IndexMaterial(1.45), IndexMaterial(1.0)
    regions = (
        MaterialRegion("core", 0.0, mode.core_radius, solid, ()),
        MaterialRegion("cladding", mode.core_radius, None, outside, (GasKerr(FILL),)),
    )
    provider = ModalGuide.from_step_index(
        (mode,), core=solid, cladding=outside, regions=regions
    ).field_provider
    low, high = band
    return ModalGuide.from_provider(
        provider,
        np.linspace(0.99 * low, 1.01 * high, 9),
        nodes=provider.node_rule(0.99 * low, n_r=16),
    )


def moving_grin(band):
    """Return the Kerr-cored graded-index sector on a 25-24 um taper, over `band`.

    ``moving_guide_cases.grin_taper``'s guide, sampled over the twins' band.
    """
    provider = dataclasses.replace(
        grin_provider(elements=32, kerr=MaterialKerr(chi3=GENERAL_CHI3)),
        radius=Linear(25e-6, 24e-6, LENGTH),
    )
    low, high = band
    frequencies = np.linspace(0.99 * low, 1.01 * high, 13)
    return ModalGuide.from_provider(
        provider,
        frequencies,
        nodes=provider.node_rule(float(frequencies[0]), 0.0, n_r=2),
    )


def union(field, envelope):
    """Return the band both grids' active bins cover, rad/s."""
    return (
        min(field.active_band[0], envelope.active_band[0]),
        max(field.active_band[1], envelope.active_band[1]),
    )


def twin_case(name):
    """Return the matched grids, the carrier's field index and one guide for both."""
    family = {"grin": "grin", "moving": "grin", "raman": "delayed"}.get(name, "strand")
    field, envelope, carrier = matched_grids(LENGTH, *GRIDS[family])
    band = union(field, envelope)
    if name == "pair":
        guide = general_guide(descriptors=PAIR, blocks=((0, 1),), band=band)
    elif name == "raman":
        guide = general_guide(raman=SilicaTensorResponse(), band=band)
    elif name == "split":
        guide = split_guide_with_kerr(field, band=band)
    elif name == "moving":
        guide = moving_grin(band)
    elif name == "gas":
        guide = gas_strand(band)
    else:
        guide = grin_guide(
            field,
            elements=64,
            knots=9,
            kerr=MaterialKerr(chi3=GENERAL_CHI3),
            band=band,
        )
    return field, envelope, carrier, guide


STAGES = 7
"""Dormand-Prince's stages per step, each evaluating the cumulative operator."""


def phase_bound(field_phase, envelope_phase):
    """Return the propagators' rounding over the run, relative to the state.

    - ``field_phase``, ``envelope_phase``: each arm's largest cumulative operator over
      the shared bins at the end of the run.
    - Returns: ``7 STEPS u (|Phi_field| + |Phi_envelope|)``.
    """
    largest = float(np.max(np.abs(field_phase))) + float(np.max(np.abs(envelope_phase)))
    return STAGES * STEPS * UNIT * largest


def pulse(grid, n_modes):
    """Return a smooth pulse early in the window, one constant phase per channel.

    A random-phase launch fills the window, so a delayed response's drive does not
    vanish at its edges; the linear convolution the route evaluates is then cut at the
    window's end, and that cut is broadband. On a field grid the real part's
    negative-frequency image of it reaches the band, where an envelope grid carries no
    image at all, so the two runs would differ by a window artefact rather than by
    their arithmetic. This pulse starts ``6 PULSE`` after the window opens, and the
    silica response (damping time 32 fs) has fallen by ``exp(-30)`` before it closes.
    """
    start = float(grid.t[0]) + 6 * PULSE
    samples = np.exp(-(((grid.t - start) / PULSE) ** 2)) * np.cos(grid.omega0 * grid.t)
    spectrum = fourier.forward(samples, kind="field") * grid.active_mask
    phases = np.exp(1j * np.arange(n_modes) * 2.0 * np.pi / (n_modes + 2))
    return (phases[:, None] * spectrum)[:, None, :]


def landed(translation, grid):
    """Return a problem's state at the end of its schedule on the reference backend."""
    problem, run_request = translation
    return final_field(
        NumpyRefBackend(problem, run_request, grid=grid),
        problem,
        bare(run_request),
        Start(field=problem.initial.field0, z=float(problem.initial.z)),
        ended=True,
        owns=True,
    )


def scaled_twins(name, **overrides):
    """Return one case's two scaled problems and their grids.

    The field launch is scaled to :data:`general_parity.PHI` on the field run's
    first stage, and the envelope run is launched with the same state in its own
    layout.
    """
    field, envelope, carrier, guide = twin_case(name)
    routes = {
        grid.kind: general_modal_route(
            guide,
            grid,
            z_max=LENGTH,
            omega_reference=float(grid.omega0),
            kerr_form="analytic",
            selection=MaterialSelection(electronic="symmetric-kerr"),
        )
        for grid in (field, envelope)
    }
    n_modes = len(guide.mode_collection)
    state = pulse(field, n_modes) if name == "raman" else launch(field, n_modes)
    first = problem_for(field, guide, routes["field"], state)
    maps = _general_maps(first.problem)
    assert maps is not None
    stage = launch_stage(*first, field)
    state *= np.sqrt(PHI / nonlinear_scale(maps, state, field, **stage))
    twins = {
        "field": problem_for(
            field, guide, routes["field"], state, **resolved(overrides, field)
        ),
        "envelope": problem_for(
            envelope,
            guide,
            routes["envelope"],
            to_envelope(state, field, envelope, carrier),
            **resolved(overrides, envelope),
        ),
    }
    return (field, envelope, carrier), twins


def resolved(overrides, grid):
    """Return `overrides` with each callable value called on `grid`."""
    return {
        key: value(grid) if callable(value) else value
        for key, value in overrides.items()
    }


def ten_step_rounding(name, translation, grid):
    """Return one problem's ten-step bound between two backends, relative.

    :func:`general_parity.ten_step_bound` on the problem's own launch, with a moving
    guide's map combination added to the source's count.
    """
    maps = _general_maps(translation.problem)
    assert maps is not None
    problem, run_request = translation
    stage = launch_stage(problem, run_request, grid)
    state = problem.initial.field0
    phi = nonlinear_scale(maps, state, grid, **stage)
    source = source_bound(maps, grid.n_to, conditioning(maps, state, grid, **stage))
    if name == "moving":
        source += combination_bound(translation.problem)
    return ten_step_bound(phi, source)


@pytest.mark.medium
@pytest.mark.parametrize("name", CASES)
# The twin guides span both grids' active bands, wider than either alone, at the
# parity cases' own knot counts; the launch the gate weights is far from the worst bin.
@pytest.mark.filterwarnings("ignore::solprop.exceptions.GeneralModalBasisWarning")
def test_an_envelope_run_equals_its_field_twin(name, request):
    (field, envelope, carrier), twins = scaled_twins(name)
    field_twin, envelope_twin = twins["field"], twins["envelope"]
    # Each arm within the count of the exact arithmetic, so the two within twice it.
    rounding = 2 * max(
        ten_step_rounding(name, field_twin, field),
        ten_step_rounding(name, envelope_twin, envelope),
    )

    # The frame: one constant over the shared bins, read off the two operators.
    unit = to_envelope(np.ones(field.n_omega), field, envelope, carrier)
    shared = (np.abs(unit) > 0) & envelope.active_mask
    phase_of = to_envelope(
        delta_phi(field_twin.problem.linear, 0.0, LENGTH), field, envelope, carrier
    )
    own = delta_phi(envelope_twin.problem.linear, 0.0, LENGTH)[..., shared]
    turned = phase_of[..., shared] / unit[shared] - own
    frame = turned.flat[0]
    np.testing.assert_allclose(turned, frame, rtol=0, atol=1e-12 * abs(frame))
    bound = rounding + phase_bound(phase_of[..., shared], own)

    expected = to_envelope(landed(field_twin, field), field, envelope, carrier)
    actual = np.exp(frame) * landed(envelope_twin, envelope)
    scale = float(np.max(np.abs(expected)))
    difference = float(np.max(np.abs(actual[..., shared] - expected[..., shared])))
    request.node.user_properties.append(("relative_difference", difference / scale))
    request.node.user_properties.append(("bound", bound))
    assert difference <= bound * scale


@pytest.mark.medium
@pytest.mark.skipif("native" not in available(), reason="native is not installed")
@pytest.mark.parametrize("name", CASES)
@pytest.mark.filterwarnings("ignore::solprop.exceptions.GeneralModalBasisWarning")
def test_the_native_envelope_run_equals_the_reference(name, request):
    """The compiled source on an envelope grid, against ``numpy_ref``'s, ten steps.

    The envelope twin of each case, on both backends; the bound is the general
    parity's (:func:`ten_step_rounding`) with each backend's propagator rounding on
    the problem's own cumulative operator (:func:`phase_bound`).
    """
    (_, envelope, _), twins = scaled_twins(name)
    translation = twins["envelope"]
    problem, run_request = translation
    own = delta_phi(problem.linear, 0.0, LENGTH)
    bound = ten_step_rounding(name, translation, envelope) + phase_bound(own, own)
    expected = landed(translation, envelope)
    actual = final_field(
        native_class()(problem, run_request, grid=envelope),
        problem,
        bare(run_request),
        Start(field=problem.initial.field0, z=float(problem.initial.z)),
        ended=True,
        owns=True,
    )
    scale = float(np.max(np.abs(expected)))
    difference = float(np.max(np.abs(actual - expected)))
    request.node.user_properties.append(("relative_difference", difference / scale))
    request.node.user_properties.append(("bound", bound))
    assert difference <= bound * scale


MARCHES = {
    "rk": None,
    "low-storage": LowStorageRungeKutta(),
    "multistep": Multistep(variable_order=False),
}
"""Every march the route offers; a fixed order keeps Adams one discrete march on both
backends."""

COLLAR = 8.0
"""How much weaker than the grid's default the temporal collar is.

The default's explicit limit on this grid is 2.2e-5 m for Runge-Kutta in the
nonlinear scheme, and the case steps 1e-4 m; the collar's rate scales as
``boundary_N``, so an eighth of it holds the step inside the limit."""

ADAMS_COLLAR = 40.0
"""How much weaker again the collar is for the Adams march in the nonlinear scheme.

Adams's stability interval is about 38 times shorter than Runge-Kutta's, as in
``tests/backends/test_native_channel_mask.py``."""


def collared(march, scheme):
    """Return the march and the grid's own collar, under one absorber scheme."""
    weaker = march == "multistep" and scheme == "nonlinear"
    strength = DEFAULT_BOUNDARY_N / COLLAR / (ADAMS_COLLAR if weaker else 1.0)
    overrides = {
        "absorber": lambda grid: absorber(grid, boundary_N=strength),
        "absorber_scheme": scheme,
    }
    if MARCHES[march] is not None:
        overrides["integrator"] = MARCHES[march]
    return overrides


def native_march_parity(march, scheme, request):
    """Run the envelope GRIN case on both backends under one march and scheme."""
    (_, envelope, _), twins = scaled_twins("grin", **collared(march, scheme))
    translation = twins["envelope"]
    problem, run_request = translation
    own = delta_phi(problem.linear, 0.0, LENGTH)
    stages = run_request.stepper.tableau.n_stages
    bound = ten_step_rounding("grin", translation, envelope) + (
        max(stages, STAGES) / STAGES
    ) * phase_bound(own, own)
    expected = landed(translation, envelope)
    actual = final_field(
        native_class()(problem, run_request, grid=envelope),
        problem,
        bare(run_request),
        Start(field=problem.initial.field0, z=float(problem.initial.z)),
        ended=True,
        owns=True,
    )
    scale = float(np.max(np.abs(expected)))
    difference = float(np.max(np.abs(actual - expected)))
    request.node.user_properties.append(("relative_difference", difference / scale))
    request.node.user_properties.append(("bound", bound))
    assert difference <= bound * scale


@pytest.mark.medium
@pytest.mark.skipif("native" not in available(), reason="native is not installed")
@pytest.mark.parametrize("scheme", ["nonlinear", "split_step"])
@pytest.mark.parametrize("march", list(MARCHES))
@pytest.mark.filterwarnings("ignore::solprop.exceptions.GeneralModalBasisWarning")
def test_every_native_march_runs_an_envelope_guide_as_the_reference(
    march, scheme, request
):
    """The graded-index envelope case with its collar, on every march and scheme.

    The in-stage collar reads the envelope's complex time field on an envelope grid,
    and the split-step scheme applies it between steps; both are compared with
    ``numpy_ref`` within the case's ten-step bound, the propagator term scaled to
    the march's stage count.
    """
    native_march_parity(march, scheme, request)


@pytest.mark.gpu
@pytest.mark.skipif("native" not in available(), reason="native is not installed")
@pytest.mark.parametrize("scheme", ["nonlinear", "split_step"])
@pytest.mark.parametrize("march", list(MARCHES))
@pytest.mark.filterwarnings("ignore::solprop.exceptions.GeneralModalBasisWarning")
def test_a_device_build_runs_an_envelope_guide_as_the_reference(march, scheme, request):
    """The same comparison on a CUDA or HIP build; skipped on a CPU build."""
    native = pytest.importorskip("solprop_native")
    if native.build_info().device_backend == "none":
        pytest.skip("the installed solprop-native build has no accelerator backend")
    native_march_parity(march, scheme, request)
