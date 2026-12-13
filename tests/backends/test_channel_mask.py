# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""SEP 55, phase 3: a general modal run with a channel over part of the band.

The per-channel mask (``route.channel_mask``) on the reference backend: the leaf,
the absent bins over a run on every march and absorber scheme (V5, V20), the linear
propagation across a limit (V4), the accepted state's invariance under the hard mask
on which reusing a stage rests (V6), the full-support path (V1), the walk-off (V12)
and the channel collar (V19).

The guide is the parabolic graded-index sector of the general modal fixtures, with
four LP0m channels on the 65-bin grid of :func:`modal_provider_cases.grin_grid`:
LP0,4 is cut off at 1.48 um, inside the active band, and LP0,1 to LP0,3 cover it.
A limit raised from outside with ``limits`` puts a channel's limit inside the
declared band, where the light is.
"""

import dataclasses
import itertools
import warnings

import numpy as np
import pytest

from modal_provider_cases import GRIN_AXIS_INDEX, GRIN_CONTRAST, GRIN_RADIUS, grin_grid
from sessions.runs import bare
from sessions.runs import run as session_run
from solprop import fourier
from solprop.backends.numpy_ref import NumpyRefBackend
from solprop.boundaries import (
    MAX_ALPHA_LENGTH,
    absorber,
    channel_collar_rate,
    collar_rate,
    split_rate_buckets,
)
from solprop.exceptions import (
    ChannelSupportWarning,
    GeneralModalBasisWarning,
    TranslationError,
)
from solprop.grid import planck_taper
from solprop.linear import channel_band
from solprop.modes import (
    GradedIndexProvider,
    IndexMaterial,
    ModalGuide,
    PowerLawPermittivity,
)
from solprop.modes.guide import ProviderChannelMode
from solprop.modes.material import MaterialKerr
from solprop.stepper import (
    FixedSchedule,
    LowStorageRungeKutta,
    Multistep,
    PIController,
)
from solprop.translate.assembly import assemble
from solprop.translate.general import (
    _snapshot_reference,
    general_modal_route,
    interpolated_gram,
)
from solprop.translate.linop import walk_off_buckets
from solprop.translate.routes import GeneralRoute

Z_END = 1e-3
"""The run's length, m: ten steps of a tenth of it."""

KNOTS = 17
"""Frequency knots across the active band."""

RTOL = 1e-8
"""The controller's relative tolerance."""


def _provider(count, *, kerr=True):
    """Return the parabolic LP sector, 32 elements, with or without a Kerr core."""
    return GradedIndexProvider(
        permittivity=PowerLawPermittivity(
            IndexMaterial(GRIN_AXIS_INDEX), GRIN_CONTRAST
        ),
        exterior=IndexMaterial(GRIN_AXIS_INDEX * np.sqrt(1.0 - 2.0 * GRIN_CONTRAST)),
        radius=GRIN_RADIUS,
        family="LP",
        count=count,
        elements=32,
        extent=2.0,
        core_responses=(MaterialKerr(n2=2.7e-20, at=1.03e-6),) if kerr else (),
    )


def channel_mask_of(problem):
    """Return a general problem's channel mask, the route narrowed."""
    route = problem.route
    assert isinstance(route, GeneralRoute)
    return np.asarray(route.channel_mask)


def sampling_of(guide):
    """Return a guide's sampling, which every guide here declares."""
    sampling = guide.sampling
    assert sampling is not None
    return sampling


def tables_of(problem):
    """Return a general problem's modal tables."""
    tables = problem.transform.modal_tables
    assert tables is not None
    return tables


def prefactor_of(problem):
    """Return a problem's nonlinear prefactor."""
    prefactor = problem.responses.prefactor
    assert prefactor is not None
    return prefactor


def _guide(count, *, kerr=True, **options):
    """Build the guide over the grid's active band, warnings recorded."""
    grid = grin_grid()
    active = grid.omega[grid.active_mask]
    low, high = 0.99 * float(active[0]), 1.01 * float(active[-1])
    provider = _provider(count, kerr=kerr)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ChannelSupportWarning)
        return ModalGuide.from_provider(
            provider,
            np.linspace(low, high, KNOTS),
            nodes=provider.node_rule(low, n_r=2),
            **options,
        )


def _problem(guide, state, **options):
    """Assemble a general problem on the guide, ten steps over a millimetre."""
    grid = grin_grid()
    # 32 elements leave the interpolated basis 5.9e-4 from orthonormal at the long
    # end of the active band, which the route warns of; it is not what these test.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", GeneralModalBasisWarning)
        route = general_modal_route(
            guide, grid, z_max=Z_END, omega_reference=grid.omega0
        )
    arguments = {
        "controller": PIController(rtol=RTOL, atol=1e-14),
        "save_planes": [Z_END],
        "dz_max": Z_END / 10,
        "dz_init": Z_END / 10,
        "general": route,
    } | options
    return assemble(grid, list(guide.mode_collection), [], state, **arguments)


def _pulse(grid, channels, centre, width, amplitude):
    """Return a state with a Gaussian spectrum about `centre` in the given channels.

    A transform-limited pulse at the middle of the window, away from its temporal
    collar: a flat phase in the optics convention, carried into storage.
    """
    state = np.zeros((channels, 1, grid.n_omega), dtype=complex)
    envelope = amplitude * np.exp(-(((grid.omega - centre) / width) ** 2))
    stored = fourier.spectrum_to_internal(envelope.astype(complex), kind="field")
    state[:, 0] = stored * grid.active_mask
    return state


@pytest.fixture(scope="module")
def partial():
    """Four channels; LP0,4 from its cut-off up, inside the active band."""
    return _guide(4)


@pytest.fixture(scope="module")
def raised():
    """Three channels, LP0,3's limit raised into the declared band."""
    grid = grin_grid()
    return _guide(3, limits={"LP0,3": float(grid.omega0)})


def test_the_mask_is_each_channel_s_band_from_its_limit(partial):
    grid = grin_grid()
    state = np.zeros((4, 1, grid.n_omega), dtype=complex)
    problem, _ = _problem(partial, state)
    mask = channel_mask_of(problem)
    limit = sampling_of(partial).omega[sampling_of(partial).supports[3]]
    assert sampling_of(partial).supports[:3] == (0, 0, 0)
    for channel in range(3):
        assert np.array_equal(mask[channel], grid.active_mask)
    assert np.array_equal(mask[3], grid.active_mask & (grid.omega >= limit))
    assert 0 < mask[3].sum() < grid.active_mask.sum()
    for one, row in zip(partial.mode_collection, mask, strict=True):
        assert np.array_equal(channel_band(one, grid), row)
    # The operator, the prefactor and the maps are zero below the limit; a guide
    # that does not move takes the constant operator.
    absent = grid.active_mask & ~mask[3]
    operator = problem.linear.phi_constant
    assert operator is not None
    assert np.all(operator[3, :, absent] == 0.0)
    assert np.all(prefactor_of(problem).coefficients[..., 3, :, absent] == 0.0)
    tables = tables_of(problem)
    assert np.all(tables.synthesis[..., 3, absent] == 0.0)
    assert np.all(tables.projection[..., 3, :, :, absent] == 0.0)


def test_a_mask_with_a_channel_present_nowhere_is_refused(partial):
    """A row with no bin would carry a channel nowhere: refused by name, not run."""
    grid = grin_grid()
    problem, _ = _problem(partial, np.zeros((4, 1, grid.n_omega), dtype=complex))
    bad = channel_mask_of(problem).copy()
    bad[3] = False
    bad.flags.writeable = False
    with pytest.raises(TranslationError, match=r"holds no bin for channel\(s\) 3"):
        problem._check_channel_mask(bad)


@pytest.mark.parametrize(
    ("spoil", "message"),
    [
        ("short", r"channel_mask is \(4, \d+\), one row per channel"),
        ("outside", "holds a bin outside the active band"),
        ("frame", "first channel sets the frame"),
        ("gap", "not the active band from one limit up"),
    ],
)
def test_a_mask_that_is_not_each_channel_s_band_from_a_limit_is_refused(
    partial, spoil, message
):
    """Each row is the active band from one limit up, and the first is all of it."""
    grid = grin_grid()
    problem, _ = _problem(partial, np.zeros((4, 1, grid.n_omega), dtype=complex))
    bad = channel_mask_of(problem).copy()
    present = np.flatnonzero(bad[3])
    match spoil:
        case "short":  # one row fewer than the state has channels
            bad = bad[:3]
        case "outside":  # present where the grid is inactive
            bad[3, ~grid.active_mask] = True
        case "frame":  # the frame channel over the partial channel's band
            bad[0] = bad[3]
        case _:  # a gap inside the partial channel's band
            bad[3, present[present.size // 2]] = False
    with pytest.raises(TranslationError, match=message):
        problem._check_channel_mask(bad)


def _spied(backend, problem):
    """Record every nonlinear evaluation's absent bins on a backend's workspace."""
    workspace = backend._workspace
    absent = ~channel_mask_of(problem)[:, None, :]
    seen = []
    evaluate = workspace.nonlinear

    def nonlinear(*arguments, **keywords):
        value = evaluate(*arguments, **keywords)
        seen.append(float(np.max(np.abs(value[np.broadcast_to(absent, value.shape)]))))
        return value

    workspace.nonlinear = nonlinear
    return seen


@pytest.mark.parametrize(
    "integrator",
    [None, "low-storage", Multistep()],
    ids=["rk", "low-storage", "multistep"],
)
@pytest.mark.parametrize("scheme", ["split_step", "nonlinear"])
def test_absent_bins_stay_exactly_zero_on_every_march(partial, integrator, scheme):
    """V5: light at LP0,4's limit, Kerr on, temporal absorber on."""
    grid = grin_grid()
    limit = float(sampling_of(partial).omega[sampling_of(partial).supports[3]])
    state = _pulse(grid, 4, limit, 0.08 * limit, 3e3)
    problem, request = _problem(
        partial,
        state * problem_mask(partial, grid),
        absorber=absorber(grid),
        absorber_scheme=scheme,
        **_march(integrator, scheme),
    )
    backend = NumpyRefBackend(problem, request, grid=grid)
    seen = _spied(backend, problem)
    result = session_run(backend, problem, bare(request))
    backend.close()
    final = result.fields[-1]
    absent = ~channel_mask_of(problem)
    assert seen and max(seen) == 0.0
    assert np.all(final[:, 0][absent] == 0.0)
    # Light did reach the limit, and moved: the zeros are not a quiet channel's. The
    # limit lies in the grid's spectral collar, which takes most of it.
    present = channel_mask_of(problem)[3]
    assert np.max(np.abs(final[3, 0, present])) > 1.0
    # Most of the light leaves, so any change above rounding counts as moved.
    assert not np.allclose(
        final[3, 0, present], state[3, 0, present], rtol=1e-5, atol=0.0
    )


def _march(integrator, scheme):
    """Return a march's assembly options; the low-storage one replays a schedule.

    In the nonlinear absorber scheme the temporal collar is an explicit stage term,
    stable on this grid up to steps of 2.2e-5 m, so that schedule takes fifty.
    """
    if integrator is None:
        return {}
    if integrator == "low-storage":
        steps = 50 if scheme == "nonlinear" else 10
        return {
            "integrator": LowStorageRungeKutta(),
            "schedule": FixedSchedule.uniform(
                0.0, Z_END, Z_END / steps, save_planes=[Z_END]
            ),
        }
    return {"integrator": integrator}


def problem_mask(guide, grid):
    """Return the guide's channel bins, shaped for a state."""
    return np.stack([channel_band(one, grid) for one in guide.mode_collection])[
        :, None, :
    ]


def test_supports_that_are_not_nested_keep_their_absent_bins_zero():
    """V20: LP0,2's limit above LP0,3's; the channels present are not a prefix."""
    grid = grin_grid()
    omega = grid.omega[grid.active_mask]
    guide = _guide(
        3,
        limits={"LP0,2": float(grid.omega0), "LP0,3": float(np.quantile(omega, 0.3))},
    )
    supports = sampling_of(guide).supports
    assert supports[1] > supports[2] > 0
    state = _pulse(grid, 3, float(grid.omega0), 0.3 * float(grid.omega0), 3e3)
    problem, request = _problem(
        guide, state * problem_mask(guide, grid), absorber=absorber(grid)
    )
    backend = NumpyRefBackend(problem, request, grid=grid)
    seen = _spied(backend, problem)
    result = session_run(backend, problem, bare(request))
    backend.close()
    assert seen and max(seen) == 0.0
    assert np.all(result.fields[-1][:, 0][~channel_mask_of(problem)] == 0.0)


@pytest.mark.parametrize(
    "integrator",
    [None, "low-storage", Multistep()],
    ids=["rk", "low-storage", "multistep"],
)
def test_nothing_reaches_an_absent_bin_for_the_hard_mask_to_remove(partial, integrator):
    """V6 on the reference: the state the hard mask receives is already masked.

    Reusing a step's last stage as the next one's first is sound only if nothing
    changes the state after that stage. In the nonlinear absorber scheme, with the
    in-stage absorber masked per channel, every state handed to the hard mask must
    already be zero where a channel is absent, so the mask changes nothing. numpy_ref
    reuses no stage; native's stored stage is phase 5's.
    """
    grid = grin_grid()
    limit = float(sampling_of(partial).omega[sampling_of(partial).supports[3]])
    state = _pulse(grid, 4, limit, 0.08 * limit, 3e3) * problem_mask(partial, grid)
    problem, request = _problem(
        partial,
        state,
        absorber=absorber(grid),
        absorber_scheme="nonlinear",
        **_march(integrator, "nonlinear"),
    )
    backend = NumpyRefBackend(problem, request, grid=grid)
    workspace = backend._workspace
    absent = ~channel_mask_of(problem)[:, None, :]
    seen = []
    masked = workspace.mask

    def mask(values):
        seen.append(float(np.max(np.abs(values * absent))))
        return masked(values)

    setattr(workspace, "mask", mask)  # noqa: B010 - a spy on a method
    session_run(backend, problem, bare(request))
    backend.close()
    assert len(seen) > 10
    assert max(seen) == 0.0


def test_a_pulse_across_a_limit_takes_the_fresh_solve_s_phase_above_it(raised):
    """V4: linear, light in LP0,1 and LP0,3 across LP0,3's raised limit."""
    grid = grin_grid()
    guide = _guide(3, kerr=False, limits={"LP0,3": float(grid.omega0)})
    mask = problem_mask(guide, grid)
    state = _pulse(grid, 3, float(grid.omega0), 0.04 * float(grid.omega0), 1.0)
    state[1] = 0.0
    state *= mask
    problem, request = _problem(guide, state)
    backend = NumpyRefBackend(problem, request, grid=grid)
    result = session_run(backend, problem, bare(request))
    backend.close()
    final = result.fields[-1]
    present = channel_mask_of(problem)[2] & (np.abs(state[2, 0]) > 1e-6)
    assert present.sum() >= 3
    assert np.all(final[2, 0, ~channel_mask_of(problem)[2]] == 0.0)
    # The frame is common to every channel, so the phase LP0,3 gains over LP0,1 at a
    # bin is -(beta_3 - beta_1) z, with both from fresh provider solves.
    provider = guide.field_provider
    nodes = sampling_of(guide).nodes
    for index in np.flatnonzero(present):
        omega = float(grid.omega[index])
        sample = provider.solve(omega, 0.0, nodes=nodes)
        beta = np.real(1j * np.diag(sample.generator))
        turned = (final[2, 0, index] / state[2, 0, index]) / (
            final[0, 0, index] / state[0, 0, index]
        )
        expected = -(beta[2] - beta[0]) * Z_END
        # beta_rtol on each of the two tabulated constants.
        tolerance = 1e-6 * (beta[0] + beta[2]) * Z_END
        assert abs(np.angle(turned * np.exp(-1j * expected))) <= tolerance
        assert abs(abs(turned) - 1.0) <= 1e-9


def test_absent_bins_contribute_no_walk_off(partial):
    """V12: below LP0,4's limit its bins take the slowest bucket, as inactive do."""
    grid = grin_grid()
    problem, _ = _problem(partial, np.zeros((4, 1, grid.n_omega), complex))
    mask = channel_mask_of(problem)
    buckets, _ = walk_off_buckets(problem.linear, grid.omega, mask)
    absent = grid.active_mask & ~mask[3]
    slowest = split_rate_buckets(np.zeros(1))[0]
    assert np.all(buckets[3, absent] == slowest)
    assert np.all(buckets[3, ~grid.active_mask] == slowest)
    assert np.any(buckets[3, mask[3]] < slowest)
    band, _ = walk_off_buckets(problem.linear, grid.omega, grid.active_mask)
    assert np.array_equal(band[:3], buckets[:3])


def test_a_full_support_guide_runs_bit_for_bit_under_either_cutoff():
    """V1 (run): every channel covers the band, so drop and refuse are one path."""
    grid = grin_grid()
    finals = []
    for cutoff in ("drop", "refuse"):
        guide = _guide(3, cutoff=cutoff)
        assert sampling_of(guide).supports == (0, 0, 0)
        state = _pulse(grid, 3, float(grid.omega0), 0.04 * float(grid.omega0), 3e3)
        problem, request = _problem(guide, state, absorber=absorber(grid))
        assert np.array_equal(
            channel_mask_of(problem),
            np.broadcast_to(grid.active_mask, (3, grid.n_omega)),
        )
        backend = NumpyRefBackend(problem, request, grid=grid)
        finals.append(session_run(backend, problem, bare(request)).fields[-1])
        backend.close()
    assert np.array_equal(finals[0], finals[1])


def test_the_channel_collar_is_the_grid_collar_s_conversion_of_its_window():
    """V19: the rate, its cap, and its absence outside the window."""
    omega = np.linspace(1.0e15, 2.0e15, 2001)
    limit, width, length = 1.3e15, 0.05, 2e-3
    rate = channel_collar_rate(omega, limit, width, length)
    inside = (omega >= limit) & (omega < limit * (1 + width))
    window = planck_taper(omega[inside], limit, limit * (1 + width), 4e15, 5e15)
    np.testing.assert_allclose(rate[inside], collar_rate(window, length), rtol=1e-15)
    assert np.all(rate[~inside] == 0.0)
    assert rate[np.argmax(omega >= limit)] == MAX_ALPHA_LENGTH / length
    assert np.all(channel_collar_rate(omega, limit, 0.0, length) == 0.0)


COLLAR = 0.05
"""The channel collar's width, a fraction of the limit."""


@pytest.fixture(scope="module")
def collared():
    """The raised guide, LP0,3 given a channel collar above its limit."""
    grid = grin_grid()
    return _guide(3, limits={"LP0,3": float(grid.omega0)}, cutoff_collar=COLLAR)


def test_the_collar_reaches_a_partial_channel_s_operator_and_no_other(raised, collared):
    """V19 through the route: only LP0,3, only over its window."""
    grid = grin_grid()
    width = COLLAR
    assert sampling_of(collared).identity["cutoff_collar"] == width
    state = np.zeros((3, 1, grid.n_omega), dtype=complex)
    boundary = absorber(grid)
    without, _ = _problem(raised, state, absorber=boundary)
    with_collar, _ = _problem(collared, state, absorber=boundary)
    a = np.asarray(without.linear.phi_constant)
    b = np.asarray(with_collar.linear.phi_constant)
    assert np.array_equal(a[:2], b[:2])
    limit = float(sampling_of(collared).omega[sampling_of(collared).supports[2]])
    expected = -0.5 * channel_collar_rate(
        grid.omega, limit, width, boundary.reference_length
    )
    np.testing.assert_allclose(b[2, 0] - a[2, 0], expected, rtol=1e-12, atol=1e-9)


def test_a_channel_collar_without_an_absorber_is_refused(collared):
    """The collar's rate is over the grid collar's reference length: none, refused."""
    grid = grin_grid()
    with pytest.raises(TranslationError, match="this run has no absorber"):
        _problem(collared, np.zeros((3, 1, grid.n_omega), dtype=complex))


def _reference(guide, grid):
    """Return a guide's interpolated flux Gram at the grid's bins, (modes, modes, bins).

    The identity on an absent channel's row and column, as the route inverts it.
    """
    table, tables = _snapshot_reference(guide, grid, z_end=Z_END * 1.01, gram_atol=1.0)
    return interpolated_gram(table, tables)


def _rates(backend, guide, grid, state):
    """Return the rates of energy and of photon number from one source evaluation.

    ``Re sum a^H W N`` and the same over ``omega``, in the metric ``Q`` inverts, with
    the scale ``sum |a| |W| |N|`` the rounding of each is measured against.
    """
    gram = _reference(guide, grid)
    a = state[:, 0, :]
    n = backend._workspace.lab_source(state, 0.0)[:, 0, :]
    per_bin = np.real(np.einsum("mw,mnw,nw->w", a.conj(), gram, n))
    scale = np.einsum("mw,mnw,nw->w", np.abs(a), np.abs(gram), np.abs(n))
    active = grid.active_mask
    return (
        per_bin.sum(),
        (per_bin[active] / grid.omega[active]).sum(),
        scale.sum(),
        (scale[active] / grid.omega[active]).sum(),
    )


def test_the_kerr_rate_at_a_limit_is_the_full_guide_s():
    """V7(a): the rate of N on the raised guide and on the full one, for one state.

    With the absent amplitudes zero, both reduce to the same sum over the nodes of
    the field and the polarisation: ``a^H W W^(-1) S^H w P = E^H w P``. The real cubic
    conserves energy, so both are the aliasing of the quartic, at rounding.
    """
    grid = grin_grid()
    raised = _guide(3, limits={"LP0,3": float(grid.omega0)})
    state = _pulse(grid, 3, float(grid.omega0), 0.15 * float(grid.omega0), 3e3)
    state *= problem_mask(raised, grid)
    rates = []
    for guide in (_guide(3), raised):
        problem, request = _problem(guide, state)
        backend = NumpyRefBackend(problem, request, grid=grid)
        rates.append(_rates(backend, guide, grid, state))
        backend.close()
    (full, full_photons, scale, photon_scale), (part, part_photons, _, _) = rates
    eps = np.finfo(float).eps
    assert abs(full) <= 64 * eps * scale
    assert abs(part - full) <= 64 * eps * scale
    assert abs(part_photons - full_photons) <= 64 * eps * photon_scale


def test_the_reported_energy_at_a_limit_is_conserved_to_the_sep_s_bound(
    record_property,
):
    """V7(b): ten steps of a Kerr run with light at LP0,3's limit, collars off.

    The bound is the integration error at the run's ``rtol``, plus the aliasing of
    V7(a) over the length, plus ``(2 + L dbeta) B`` with ``B`` the Gram defect at each
    bin weighted by its energy, on the run's saved states.
    """
    grid = grin_grid()
    guide = _guide(3, limits={"LP0,3": float(grid.omega0)})
    mask = problem_mask(guide, grid)
    state = _pulse(grid, 3, float(grid.omega0), 0.15 * float(grid.omega0), 1e3) * mask
    planes = list(np.linspace(Z_END / 10, Z_END, 10))
    problem, request = _problem(guide, state, save_planes=planes)
    backend = NumpyRefBackend(problem, request, grid=grid)
    result = session_run(backend, problem, bare(request))
    backend.close()
    states = [state, *result.fields]
    energy = [float(np.sum(np.abs(one) ** 2)) for one in states]
    gram = _reference(guide, grid)
    defect = np.linalg.norm(np.moveaxis(gram, -1, 0) - np.eye(3), ord=2, axis=(1, 2))
    bound = max(
        float(np.sum(defect * np.sum(np.abs(one[:, 0]) ** 2, 0))) for one in states
    )
    operator = problem.linear.phi_constant
    assert operator is not None
    present = mask[:, 0][:, grid.active_mask]
    beta = np.imag(operator[:, 0][:, grid.active_mask])
    top = np.where(present, beta, -np.inf).max(axis=0)
    bottom = np.where(present, beta, np.inf).min(axis=0)
    spread = float(np.max(top - bottom))
    integration = 10 * RTOL * energy[0]
    allowed = integration + (2 + Z_END * spread) * bound
    assert np.all(np.isfinite(energy))
    drift = max(abs(one - energy[0]) for one in energy)
    record_property("v7b_drift_allowed", (drift / energy[0], allowed / energy[0]))
    assert drift <= allowed
    for one in result.fields:
        assert np.all(one[:, 0][~channel_mask_of(problem)] == 0.0)


def _final(guide, state):
    """Return a run's last state and its backend, still open."""
    problem, request = _problem(guide, state)
    backend = NumpyRefBackend(problem, request, grid=grin_grid())
    return session_run(backend, problem, bare(request)).fields[-1], backend


def test_raised_limits_depart_from_the_full_guide_as_the_dropped_light_does(
    record_property,
):
    """V8 and V9: the raised guide against the full one, noise and collars off.

    The observable is the relative 2-norm of the difference of the two last states
    over the bins present in both. It has a part first order in the dropped
    amplitude, set against ``sqrt(eta)``, and a part ``f`` from the reference's
    projection through the dropped channels' Gram entries, found by applying both
    projections to the reference's own polarisation. Three limits put
    ``sqrt(eta) >= 10 f``; the ratio of the observable to ``sqrt(eta) + f`` must not
    grow as ``eta`` falls. V9 moves the middle limit by one knot gap and reports the
    change, ungated.
    """
    grid = grin_grid()
    state = _pulse(grid, 3, float(grid.omega0), 0.15 * float(grid.omega0), 1e3)
    reference, backend = _final(_guide(3), state)
    workspace = backend._workspace
    maps = workspace.stage_source._general
    source = workspace.lab_source(reference, 0.0)[:, 0]
    total = np.sum(np.abs(reference[:, 0]) ** 2)
    omega = grid.omega[grid.active_mask]
    ratios = []
    observables = {}
    shifted = 0.5 + 1 / (KNOTS - 1)
    for quantile in (0.6, 0.5, 0.4, shifted):
        limit = float(np.quantile(omega, quantile))
        raised = _guide(3, limits={"LP0,2": limit, "LP0,3": limit})
        mask = problem_mask(raised, grid)[:, 0]
        dropped = grid.active_mask & ~mask
        eta = float(np.sum(np.abs(reference[:, 0][dropped]) ** 2) / total)
        final, other = _final(raised, state * mask[:, None])
        # The raised guide's projection applied to the reference's polarisation.
        assert maps is not None
        raised_maps = other._workspace.stage_source._general
        assert raised_maps is not None
        workspace.stage_source._general = dataclasses.replace(
            maps, projection=raised_maps.projection
        )
        projected = workspace.lab_source(reference, 0.0)[:, 0]
        workspace.stage_source._general = maps
        other.close()
        size = np.linalg.norm(reference[:, 0][mask])
        f = float(np.linalg.norm((source - projected)[mask]) * Z_END / size)
        observable = float(np.linalg.norm((final - reference)[:, 0][mask]) / size)
        observables[quantile] = observable
        if quantile == shifted:
            continue
        assert np.sqrt(eta) >= 10 * f
        ratios.append(observable / (np.sqrt(eta) + f))
    backend.close()
    record_property("v8_ratios", ratios)
    record_property("v9_change", observables[shifted] - observables[0.5])
    assert all(ratio <= 1.0 for ratio in ratios)
    assert all(later <= 1.05 * earlier for earlier, later in itertools.pairwise(ratios))


def _beta(guide, channel, omega):
    """Return one channel's tabulated propagation constant, 1/m."""
    mode = guide.mode_collection[channel]
    assert isinstance(mode, ProviderChannelMode)
    return mode.table.beta(omega)


def test_limits_below_the_light_depart_by_the_refitted_spline(record_property):
    """V8's last clause, with the refitted spline in its budget.

    With both limits below all of the reference's light, ``eta`` is negligible, but
    the observable is not ``2 f``: a raised channel takes its own cubic over its
    remaining knots (phase 2), so its propagation constant above the limit differs
    from the full guide's by the interpolation error. The departure that carries is
    ``r = ||(beta_raised - beta_full) z a_ref|| / ||a_ref||`` over the present bins,
    weighted by where the light is. Measured, the observable equals ``r`` to three
    digits, and ``r`` is two to three orders above ``2 f``. The gate is ``2 f + r``,
    with ten per cent for the second-order terms.
    """
    grid = grin_grid()
    state = _pulse(grid, 3, float(grid.omega0), 0.05 * float(grid.omega0), 1e3)
    full = _guide(3)
    reference, backend = _final(full, state)
    workspace = backend._workspace
    maps = workspace.stage_source._general
    assert maps is not None
    source = workspace.lab_source(reference, 0.0)[:, 0]
    total = np.sum(np.abs(reference[:, 0]) ** 2)
    omega = grid.omega[grid.active_mask]
    ratios = []
    for quantile in (0.05, 0.1):
        limit = float(np.quantile(omega, quantile))
        raised = _guide(3, limits={"LP0,2": limit, "LP0,3": limit})
        mask = problem_mask(raised, grid)[:, 0]
        dropped = grid.active_mask & ~mask
        eta = float(np.sum(np.abs(reference[:, 0][dropped]) ** 2) / total)
        final, other = _final(raised, state * mask[:, None])
        raised_maps = other._workspace.stage_source._general
        assert raised_maps is not None
        workspace.stage_source._general = dataclasses.replace(
            maps, projection=raised_maps.projection
        )
        projected = workspace.lab_source(reference, 0.0)[:, 0]
        workspace.stage_source._general = maps
        other.close()
        size = np.linalg.norm(reference[:, 0][mask])
        f = float(np.linalg.norm((source - projected)[mask]) * Z_END / size)
        refit = 0.0
        for channel in (1, 2):
            present = mask[channel]
            gap = _beta(raised, channel, grid.omega[present])
            gap = gap - _beta(full, channel, grid.omega[present])
            refit += float(
                np.sum(np.abs(gap * Z_END * reference[channel, 0][present]) ** 2)
            )
        refit = float(np.sqrt(refit) / size)
        observable = float(np.linalg.norm((final - reference)[:, 0][mask]) / size)
        # Below all of the light: what is dropped is far under what is measured.
        assert np.sqrt(eta) < 1e-2 * observable
        assert refit > 10 * f
        ratios.append(observable / (2 * f + refit))
    backend.close()
    record_property("v8_refit_ratios", ratios)
    assert all(ratio <= 1.1 for ratio in ratios)
