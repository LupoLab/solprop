# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later
"""The crystal route's absorbed-energy account on native against ``numpy_ref`` (SEP 8).

**The account** (sections 6.5, 6.6). ``absorbed_energy`` is what the node collar and
the temporal absorber removed since the launch, ``(node_collar, temporal)``: in-stage,
the trapezoid over each accepted step of the absorber's power at the step's two ends,
``-eps0 c sum w_c w_b Re(conj(a) T)`` on the sample mask with ``T`` the absorber's term
alone; under the split, the masked energy before each split less the energy after it
and its mask, the mask's part (``mask_after_split``) inside it. Every statistics row
that asks for it is compared through the ladder with the account alone asked
(``crystal_statistics_rows.cut``), at the launch and at the end of its steps, within
``statistic_rule``'s bound (``account_bound``); the record's numbers and the launch's
powers likewise.

**What the ladder does not see.** The finish is the accept on native, so a probe's
read-back, a rejected trial and an earlier run on the workspace must leave nothing in
the account; the split's step is native's own energy difference, not the monitor's
cycle-averaged share, and the mask's part is inside it (faults the rows move by under a
thousand bounds); asking for the account changes no field bit (the absorber volumes are
the stage's); a resumed start that keeps the account is refused by name; an account not
asked costs nothing.
"""

import dataclasses
import math
from typing import Any

import numpy as np
import pytest

import parity_ladder
from backends import crystal_rows
from backends import crystal_statistics_rows as rows
from bounds import gamma
from parity_ladder import Built, Row
from sessions.runs import load_native, run, saved, summary
from solprop.backends.crystal_statistics import crystal_energy, crystal_monitor_power
from solprop.backends.numpy_ref import NumpyRefBackend
from solprop.backends.session import Start
from solprop.constants import EPS0, C
from solprop.exceptions import BackendError
from solprop.fourier import energy_weights
from solprop.stats import StatsSpec
from solprop.translate.routes import crystal_tables_of

solprop_native = pytest.importorskip("solprop_native")
from solprop_native import (  # noqa: E402  # pyright: ignore[reportMissingImports]
    NativeBackend,
    backend,
)
from solprop_native import (  # noqa: E402  # pyright: ignore[reportMissingImports]
    _lowering as lowering,
)
from solprop_native import (  # noqa: E402  # pyright: ignore[reportMissingImports]
    _wisdom as wisdom,
)
from solprop_native import (  # noqa: E402  # pyright: ignore[reportMissingImports]
    session as native_session,
)
from solprop_native._core import (  # noqa: E402  # pyright: ignore[reportMissingImports, reportMissingModuleSource]
    _testing,
)

K = 0.5 * EPS0 * C
"""The energy's intensity factor, ``epsilon_0 c / 2``, W/(V/m)^2; the powers' factor
is twice it."""

ACCOUNT = ("absorbed_energy",)

DETECTION = 1000.0
"""How many bounds a structural premise must clear."""

PART_BYTES = 7 * 8
"""The account's own host numbers while it is kept: the record's five doubles
(``node_collar``, ``temporal``, ``mask_after_split``, two start powers) and the split's
two between its hooks (the energy before it and the energy off the mask), counted in
the ``crystal_statistics`` row."""


def _account_rows() -> list[Row]:
    return [
        row
        for row in rows.statistics_rows()
        if "absorbed_energy" in rows.case_of(row).stats
    ]


def _param(row: Row) -> Any:
    marks = [pytest.mark.medium] if row.medium else []
    return pytest.param(row, id=row.id, marks=marks)


def _row(name: str) -> Row:
    (row,) = [
        one for one in rows.statistics_rows() if one.id == f"crystal {name} statistics"
    ]
    return row


def _built(name: str) -> Built:
    """The statistics row `name` with the account alone asked, built."""
    return rows.cut(_row(name), stats=ACCOUNT, monitor=False).build()


def _asked(built: Built, names: tuple[str, ...] = ACCOUNT):
    return built.run_request.for_run(stats=StatsSpec(names=names))


def _weights(built: Built) -> np.ndarray:
    problem = built.problem
    return energy_weights(int(problem.shape[-1]), float(problem.grids.dt), kind="field")


def _energy(state: np.ndarray, built: Built) -> float:
    tables = crystal_tables_of(built.problem.route)
    assert tables is not None
    return float(crystal_energy(state, tables, _weights(built)))


def _native(built: Built, names: tuple[str, ...] = ACCOUNT) -> Any:
    """Native on the row, its crystal statistics bound with no warning level."""
    return parity_ladder._backend(NativeBackend, built, _asked(built, names))  # pyright: ignore[reportPrivateUsage]


def _reference(built: Built) -> Any:
    return parity_ladder._backend(NumpyRefBackend, built, _asked(built))  # pyright: ignore[reportPrivateUsage]


def _kept(native: Any, built: Built, state: np.ndarray) -> Any:
    """Native's workspace with the account kept, `state` loaded (its launch)."""
    workspace = native._workspace
    _testing.crystal_bind_account(workspace, True, K, _weights(built))
    load_native(native, state)
    return workspace


def _flat(state: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(state, dtype=np.complex128).reshape(-1)


def _pin_plans(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pin the FFT plans of every workspace the test builds, or skip it by name.

    Two workspaces round alike only under the same FFTW plans: ESTIMATE planning
    (``SOLPROP_FFTW_PLAN=estimate``, set here before any workspace is built) and no
    stored wisdom, which a build loads and applies even under ESTIMATE. The suite's
    conftest sets ``SOLPROP_CALIBRATION=off`` before the native package is imported,
    so that no stored plan file is read; a shell that sets it otherwise, or names a
    file in ``SOLPROP_FFTW_WISDOM``, makes the bits of two workspaces no premise of
    the test, which is then skipped. Plans this process measured earlier are offered
    to both workspaces alike, and ESTIMATE measures none between them.
    """
    monkeypatch.setenv("SOLPROP_FFTW_PLAN", "estimate")
    stored = wisdom.wisdom_file()
    if stored is not None:
        pytest.skip(
            f"stored FFTW plans could be loaded ({stored}): a bit comparison of two "
            "workspaces needs SOLPROP_CALIBRATION=off and no SOLPROP_FFTW_WISDOM"
        )


def _accounts(result: Any) -> list[np.ndarray]:
    return [
        np.asarray(event.stats["absorbed_energy"], dtype=float)
        for event in result.observations
    ]


@pytest.mark.parametrize("row", [_param(row) for row in _account_rows()])
def test_absorbed_energy_is_the_reference_s(row: Row):
    """Every row that asks for the account, the account alone asked and no monitor:
    at the launch (exactly zero on both sides, held by its absolute bound) and at
    the end of the steps, both channels within ``statistic_rule``'s bound. The rows:
    in-stage (temporal, collar, both), both non-uniform schedules, the split (line,
    9 x 12, collar + split on the line and on the 20 x 22 grid), the cutoff line, and
    the rows with no absorber (zero on both sides)."""
    readings = parity_ladder.check(
        NativeBackend, rows.cut(row, stats=ACCOUNT, monitor=False)
    )
    assert {reading.rung for reading in readings} >= {
        "launch absorbed_energy",
        "steps absorbed_energy",
    }


@pytest.mark.parametrize("row", [_param(row) for row in _account_rows()])
def test_the_powers_at_the_launch_are_the_reference_s(row: Row):
    """The account's start powers after the load are the reference's
    ``_absorber_powers`` of the masked launch, channel by channel.

    Bound, fixed before native runs: a channel of largest rate ``r``
    (``in_stage_rates``) has a power ``r K ||a||^2`` at most, and each side's term
    rounds by ``absorber_evaluation`` (``tau``) and its sum by ``gamma`` of the
    samples, relative: ``2 r K ||a||^2 (tau + gamma(n))``. A channel that does not
    act in-stage is exactly 0.0 on both sides (assigned, never evaluated)."""
    built = rows.cut(row, stats=ACCOUNT, monitor=False).build()
    launch = parity_ladder.masked_launch(built.problem)
    native = _native(built)
    try:
        ours = _kept(native, built, launch).crystal_account()["start_powers"]
    finally:
        native.close()
    reference = _reference(built)
    try:
        workspace = reference.workspace
        theirs = workspace._absorber_powers(workspace.mask(launch))  # pyright: ignore[reportPrivateUsage]
        masked = np.asarray(workspace.mask(launch))
    finally:
        reference.close()
    rates = rows.in_stage_rates(built.problem)
    energy = _energy(masked, built)
    tau = crystal_rows.absorber_evaluation(built)
    for channel, rate in enumerate(rates):
        if rate == 0.0:
            assert ours[channel] == 0.0 == theirs[channel]
            continue
        bound = 2.0 * rate * energy * (tau + gamma(masked.size))
        assert abs(ours[channel] - theirs[channel]) <= bound, (channel, ours, theirs)


@pytest.mark.parametrize("row", [_param(row) for row in _account_rows()])
def test_the_account_s_numbers_are_the_reference_s(row: Row):
    """After the row's schedule, the record's numbers are the reference's ledger's:
    ``node_collar`` and ``temporal`` and ``mask_after_split`` (part of ``temporal``)
    within ``statistic_rule``'s bound at the steps (the account's; the mask's part
    moves at most as the split's removal, which that bound holds), and each start
    power, the last finished state's, within ``K r (2 ||a|| ||d|| + ||d||^2 + tau
    (||a|| + ||d||)^2) + 2 gamma(n) r K ||a||^2`` of the reference's last finished
    state (``||d||`` its movement under the steps' field bound)."""
    cut = rows.cut(row, stats=ACCOUNT, monitor=False)
    built = cut.build()
    problem = built.problem
    request = _asked(built)
    native = _native(built)
    try:
        run(native, problem, request)
        ours = native._workspace.crystal_account()
    finally:
        native.close()
    reference = _reference(built)
    try:
        run(reference, problem, request)
        theirs = reference.workspace.absorbed_ledger
    finally:
        reference.close()
    assert theirs is not None
    field_bound = cut.rungs["steps"](built)
    bound = rows.statistic_rule(built, "absorbed_energy", field_bound).bound
    for name in ("node_collar", "temporal", "mask_after_split"):
        assert abs(ours[name] - getattr(theirs, name)) <= bound, name
    last = rows.reference_states(built).steps[-1].finished
    norm, spread = rows._norms(last, field_bound, built)  # pyright: ignore[reportPrivateUsage]
    tau = crystal_rows.absorber_evaluation(built)
    for channel, rate in enumerate(rows.in_stage_rates(problem)):
        moved = (
            K * rate * (2.0 * norm * spread + spread**2 + tau * (norm + spread) ** 2)
            + 2.0 * gamma(last.size) * rate * K * norm**2
        )
        if rate == 0.0:
            assert ours["start_powers"][channel] == 0.0 == theirs.start_powers[channel]
            continue
        assert (
            abs(ours["start_powers"][channel] - theirs.start_powers[channel]) <= moved
        )


def test_a_probe_before_the_run_changes_no_bit_of_the_account(monkeypatch):
    """A run, then a timing probe on the same backend with a trial and a field
    read-back (whose finish runs the account's hooks: premise, the term count
    rises), then a second run: the second run's account is the first's at every
    plane, bit for bit, and a fresh backend's. The probe's reload starts the account
    again: after the read-back it holds none of the first run's sums (a launch that
    kept them would; the second run's start resets the account before its own load,
    so its record alone could not show it). Premise for the fresh backend's bits: its
    plans are the first's (``_pin_plans``)."""
    _pin_plans(monkeypatch)
    built = _built("line temporal in-stage")
    problem = built.problem
    request = _asked(built)
    native = _native(built)
    try:
        first = _accounts(run(native, problem, request))
        workspace = native._workspace
        before = _testing.crystal_counters(workspace)["account_terms"]
        probe = native.timing_probe(Start.entrance(problem))
        probe.trial()
        probe.field()
        assert _testing.crystal_counters(workspace)["account_terms"] > before
        # The probe's reload started the account again: the run's sums are gone.
        account = workspace.crystal_account()
        assert account["node_collar"] == account["temporal"] == 0.0
        assert account["mask_after_split"] == 0.0
        # The run's session forgot the warning level at its close, as the reference's
        # does: the next run states it again. The probe opens no session.
        native.bind_crystal_statistics(mask_warning=None)
        second = _accounts(run(native, problem, request))
    finally:
        native.close()
    fresh = _native(built)
    try:
        alone = _accounts(run(fresh, problem, request))
    finally:
        fresh.close()
    assert len(first) == len(second) == len(alone) >= 2
    assert np.any(first[-1] != 0.0)
    for ours, unprobed, other in zip(second, first, alone, strict=True):
        assert np.array_equal(ours, unprobed)
        assert np.array_equal(ours, other)


def test_an_adaptive_run_with_a_rejected_step_has_the_reference_s_account():
    """The line's in-stage temporal problem with no schedule, its first proposal the
    whole crystal: the reference rejects it (premise, ``rejected >= 1``, and native
    rejects too), and both accept the same number of steps. A rejected trial never
    reaches native's finish, so the account at the end is the reference's within
    ``account_bound`` over the reference's accepted states at the field bound of
    every attempt."""
    cut = rows.cut(_row("line temporal in-stage"), stats=ACCOUNT, monitor=False)
    built = cut.build()
    request = built.run_request
    adaptive = dataclasses.replace(
        request,
        replay=None,
        error_control=dataclasses.replace(
            request.error_control, dz_init=request.error_control.dz_max
        ),
    )
    built = dataclasses.replace(built, run_request=adaptive)
    problem = built.problem
    reference = parity_ladder._backend(NumpyRefBackend, built, adaptive)  # pyright: ignore[reportPrivateUsage]
    steps: list[rows.Step] = []
    workspace = reference.workspace
    finish = workspace.finish

    def wrapped(state, dz):
        finished, record = finish(state, dz)
        steps.append(rows.Step(float(dz), np.array(state), np.array(finished)))
        return finished, record

    workspace.finish = wrapped
    try:
        theirs_run = run(reference, problem, adaptive)
    finally:
        reference.close()
    theirs = _accounts(theirs_run)[-1]
    attempts = summary(theirs_run)
    assert attempts.n_rejected >= 1
    native = parity_ladder._backend(NativeBackend, built, adaptive)  # pyright: ignore[reportPrivateUsage]
    try:
        ours_run = run(native, problem, adaptive)
    finally:
        native.close()
    ours = _accounts(ours_run)[-1]
    assert summary(ours_run).n_rejected >= 1
    # n_steps counts every attempt, the rejected ones included.
    assert summary(ours_run).n_steps == attempts.n_steps
    assert attempts.n_steps - attempts.n_rejected == len(steps)
    built.readings[rows._STATES] = rows.ReferenceStates(  # pyright: ignore[reportPrivateUsage]
        np.array(parity_ladder.masked_launch(problem)), tuple(steps), ()
    )
    bound = rows.account_bound(built, crystal_rows.field_bound(attempts.n_steps, built))
    assert np.max(np.abs(ours - theirs)) <= bound


MASK_ROWS = ("cutoff line temporal split", "cutoff cartesian temporal split")


def _split_step(
    built: Built, state: np.ndarray, dz: float
) -> tuple[dict, float, float]:
    """One split step of native on `state` (on the mask) through the test seam: the
    account after it, the energy of `state` and of the finished state."""
    native = _native(built)
    try:
        workspace = _kept(native, built, state)
        weights = _weights(built)
        before = _testing.crystal_energy(workspace, K, weights)
        _testing.adopt(workspace, _flat(state), dz)
        account = workspace.crystal_account()
        after = _testing.crystal_energy(workspace, K, weights)
    finally:
        native.close()
    return account, before, after


def _mask_built(name: str) -> Built:
    if name == "cutoff line temporal split":
        return _built(name)
    (row,) = [one for one in crystal_rows.split_rows() if one.id == f"crystal {name}"]
    case = dataclasses.replace(crystal_rows.case_of(row), stats=ACCOUNT)
    return crystal_rows.built(case)


@pytest.mark.parametrize("name", MASK_ROWS)
def test_the_split_s_step_is_native_s_own_energy_difference(name: str):
    """The split's step in the temporal channel is native's own real-signal energy
    difference, not the monitor's cycle-averaged share.

    Through ``_testing.adopt`` on a loaded state ``S`` on the mask, the reference's
    masked state before its first split, with that step's ``dz`` (inside a march the
    masked state exists only inside the finish): the temporal increment equals
    ``crystal_energy`` of ``S`` less that of the finished state, within ``gamma(n)``
    of the two energies (``n`` the samples: two sums of non-negative terms); and it
    differs from the substitute, the cycle-averaged ``taken``, ``eps0 c dt sum_t P(t)
    (1 - exp(-rate dz))`` with ``P`` the reference's ``crystal_monitor_power`` of
    ``S``, with the mask's part kept beside it (``mask_after_split``, so that the
    premise measures the substitute alone), by more than a thousand of that bound
    (premise), on the two cutoff rows. On the other split
    rows the substitute differs by 97 to 620 of that bound at the first split (line
    207, 9 x 12 97, line collar + split 620), under the premise, so they are not
    parametrised. The parity rows guard the substitute only weakly: it moves the
    account by 915 bounds on the cutoff line and 28 to 51 on the other split rows
    (fault L7 of the fault table)."""
    built = _mask_built(name)
    states = rows.reference_states(built)
    state, _ = states.splits[0]
    dz = states.steps[0].dz
    account, before, after = _split_step(built, state, dz)
    removal = before - after
    rounding = gamma(state.size) * (before + after)
    assert abs(account["temporal"] - removal) <= rounding
    problem = built.problem
    tables = crystal_tables_of(problem.route)
    assert tables is not None
    rate = np.asarray(problem.responses.temporal_absorber)
    power = crystal_monitor_power(
        state, np.asarray(tables.column_weight), problem.grids.n_t
    )
    taken = EPS0 * C * float(problem.grids.dt) * float(power @ -np.expm1(-rate * dz))
    substitute = taken + account["mask_after_split"]
    assert abs(substitute - removal) > DETECTION * rounding


@pytest.mark.parametrize("name", MASK_ROWS)
def test_the_mask_s_removal_is_inside_the_temporal_channel(name: str):
    """The mask that ends each split removes energy off the sample mask, and that
    energy is inside the temporal channel, kept beside it as ``mask_after_split``.

    At each of the reference's splits, through ``_testing.adopt`` on its masked state
    ``S_k`` with its ``dz_k``: ``mask_after_split`` is the reference's own off-mask
    removal of that split within ``state_energy_bound`` of ``S_k`` at the split's
    budget (``split_budget``, the transform chain the two sides round by), and above
    a thousand rounding bounds (``gamma(n)`` of the two energies); the temporal
    increment is ``E(S_k) - E(finished)`` within the rounding bound, and with the
    mask's part left out it would miss that by more than a thousand. The parity rows
    guard the omission weakly: 944 bounds on the cutoff line and 0.03 to 0.09 on the
    other split rows (fault L8), and the split's energy-removal check moves by 961.6
    at most."""
    built = _mask_built(name)
    states = rows.reference_states(built)
    reference = NumpyRefBackend(
        built.problem, built.run_request, grid=built.grid, options=built.options
    )
    problem = built.problem
    rate = problem.responses.temporal_absorber
    assert rate is not None
    budget = crystal_rows.split_budget(built)
    try:
        for (state, _), step in zip(states.splits, states.steps, strict=True):
            removed: list[float] = []
            reference.workspace._split(state, rate, step.dz, removed=removed)  # pyright: ignore[reportPrivateUsage]
            theirs = math.fsum(removed)
            account, before, after = _split_step(built, state, step.dz)
            rounding = gamma(state.size) * (before + after)
            mask = account["mask_after_split"]
            assert mask > DETECTION * rounding
            assert abs(mask - theirs) <= crystal_rows.state_energy_bound(
                state, budget, built
            )
            assert abs(account["temporal"] - (before - after)) <= rounding
            assert (
                abs(account["temporal"] - mask - (before - after))
                > DETECTION * rounding
            )
    finally:
        reference.close()


LAUNCH_SCALE = 1e-2
"""The launch's scale in the closure of native's account on its own energy loss."""

EXCHANGE_CUBED = 1.52e-16
"""The stages' change of the energy on the line's split row per cube of the launch's
scale, J/m: the limit of ``X / s^3`` as ``s`` falls, measured on the reference
(below)."""

EXCHANGE_MARGIN = 2.0
"""The margin on :data:`EXCHANGE_CUBED`, in the closure's premise and its bound
alike."""


def _line_split(scale: float = 1.0) -> Built:
    """The line's split row, the account alone asked, its launch times `scale`."""
    (row,) = [
        one
        for one in crystal_rows.split_rows()
        if one.id == "crystal line temporal split"
    ]
    case = dataclasses.replace(crystal_rows.case_of(row), stats=ACCOUNT)
    built = crystal_rows.built(case)
    problem = built.problem
    initial = dataclasses.replace(
        problem.initial, field0=np.asarray(problem.initial.field0) * scale
    )
    return dataclasses.replace(
        built, problem=dataclasses.replace(problem, initial=initial)
    )


def _account_and_loss(side: Any, built: Built) -> tuple[float, float]:
    """`side`'s account's temporal channel at the end of the row's steps, and the
    energy its march lost, ``R = E(launch) - E(end)``, both energies formed here."""
    problem = built.problem
    launched = _energy(np.asarray(parity_ladder.masked_launch(problem)), built)
    backend_ = side(built)
    try:
        planes = saved(run(backend_, problem, built.run_request))
    finally:
        backend_.close()
    absorbed = np.asarray(planes[-1][0].stats["absorbed_energy"], dtype=float)
    assert absorbed[0] == 0.0
    return float(absorbed[1]), launched - _energy(np.asarray(planes[-1][1]), built)


def _exchange(built: Built) -> float:
    """The reference's stages' change of the energy over the row's steps, ``X =
    sum_k E_M(before_k) - E(start_k)``: each step's masked state before its split
    less the state the step started from."""
    states = rows.reference_states(built)
    starts = (states.launch, *(step.finished for step in states.steps[:-1]))
    return math.fsum(
        _energy(before, built) - _energy(start, built)
        for start, (before, _) in zip(starts, states.splits, strict=True)
    )


def test_the_account_s_removal_is_native_s_own_energy_loss():
    """On the line's split row, its launch scaled by ``s = 1e-2``, native's temporal
    channel is the energy native's own march lost, ``R = E(launch) - E(end)``.

    Exactly, the split's removals telescope: ``temporal - R = X``, the stages' own
    change of ``K sum w_c w_b |a|^2``, ``X = sum_k E_M(before_k) - E(start_k)``.
    For a Kleinman-symmetric tensor and the Kerr term the stages conserve that
    measure (SEP 8 section 4.4); this row breaks it in two ways. Its source is the
    time-windowed polarisation ``W(t) P``: with ``V3`` the cubic interaction-energy
    density, trilinear in the field through the tensor ``d`` (``P_i = dV3/dE_i``),
    the stages change the measure by ``-int dA dt (dW/dt) V3(E)`` per unit length,
    non-zero only where the pulse overlaps the window's ramp (the row launches off
    centre, to feed the temporal absorber) and trilinear in the amplitude; the Kerr
    term gives the quartic analogue with ``V4``. And the fixtures' tensor is
    deliberately not Kleinman-symmetric, which adds a second trilinear part (and,
    acting on the generated light, a quartic one). ``X`` is neither integrator
    error nor an exchange of the model's energy. Measured on the reference (launch
    scale 1): ``X`` is 3.873e-17, 3.834e-17, 3.832e-17 J/m at 8, 16 and 32 steps
    (no ``dz^5`` fall), and ``X / s^3`` is 3.873e-17, 9.538e-17, 1.237e-16,
    1.407e-16, 1.509e-16, 1.519e-16 J/m at ``s`` = 1, 0.5, 0.25, 0.1, 0.01, 0.001:
    cubic as ``s`` falls, the quartic parts lowering it, with the limit ``c =
    EXCHANGE_CUBED``, 1.52e-16 J/m. ``c`` is a measurement of this row's cubic
    prefactor, pinned, not derived: a change of the row's delay, window or tensor
    moves it. The removal ``R`` scales as ``s^2`` (6.68e-10 s^2 J/m), so at ``s =
    1e-2`` ``X`` is 2.3e-9 of the account.

    Bound, fixed before native runs: the allowance ``m c s^3`` (``m =
    EXCHANGE_MARGIN``, two, for native's ``X`` against the reference's and for a
    prefactor that moves) plus the rounding of the ``2 n_steps + 2`` energies the
    two sides are formed from, each a sum of ``n`` non-negative terms at most
    ``E(launch) + X``: ``gamma(n + n_steps) (2 n_steps + 2) (E(launch) + X)``.
    Premise, asserted with the same margin: the reference's ``X`` at this launch is
    positive and at most ``m c s^3`` (it reads 0.99 ``c s^3``). The cycle-averaged
    substitute for the split's step (fault L7) moves the account by 58 of this bound
    (3.27e-22 J/m) here, where native's residual reads 0.46 of it.
    """
    built = _line_split(LAUNCH_SCALE)
    exchange = _exchange(built)
    allowance = EXCHANGE_MARGIN * EXCHANGE_CUBED * LAUNCH_SCALE**3
    assert 0.0 < exchange <= allowance
    states = rows.reference_states(built)
    steps = len(states.steps)
    launched = _energy(states.launch, built)
    bound = allowance + gamma(states.launch.size + steps) * (2 * steps + 2) * (
        launched + exchange
    )
    temporal, lost = _account_and_loss(_native, built)
    assert temporal > DETECTION * bound
    assert abs(temporal - lost) <= bound


def test_the_account_less_the_energy_lost_is_the_reference_s():
    """On the line's split row, at its own launch, the account's temporal channel
    less the energy the march lost, ``temporal - R`` with ``R = E(launch) -
    E(end)``, is the stages' change of the energy (3.9e-17 J/m, 5.8e-8 of the
    account: see ``test_the_account_s_removal_is_native_s_own_energy_loss``), the
    same on both backends, which take the same steps. It moves by the account's
    bound (``statistic_rule``) and ``R``'s (``split_removal_bound`` of the
    reference's split pairs). A cross-check of the two parities the ladder holds
    (the account's and the field's), not a closure of its own."""
    built = _line_split()
    drifts = []
    for side in (_native, _reference):
        temporal, lost = _account_and_loss(side, built)
        drifts.append(temporal - lost)
    pairs = list(rows.reference_states(built).splits)
    field_bound = crystal_rows.field_bound(len(pairs), built)
    bound = (
        crystal_rows.split_removal_bound(pairs, built)
        + rows.statistic_rule(built, "absorbed_energy", field_bound).bound
    )
    assert abs(drifts[0] - drifts[1]) <= bound


FIELD_ROWS = (
    "line temporal in-stage",
    "line temporal split",
    "line collar + temporal split",
    "line collar + temporal in-stage",
    "cartesian collar + temporal split",
)
"""The rows whose final field bits are compared: each absorber alone and the two
together, in-stage (two terms a finish) and beside the split, and a plane, whose
node chunks of seven leave a short last chunk (the absorber's tail scratch)."""


@pytest.mark.parametrize("name", FIELD_ROWS)
def test_asking_for_the_account_changes_no_field_bit(name: str, monkeypatch):
    """The account's powers are formed on the stage's absorber volumes, which every
    stage and split rewrites at its input: the final state of the row's schedule is
    the same bits with and without ``absorbed_energy`` asked (the account formed its
    terms: premise). Premise for the bits of two workspaces: the same plans
    (``_pin_plans``)."""
    _pin_plans(monkeypatch)
    built = _built(name)
    problem = built.problem
    ends = []
    terms = []
    for names in (ACCOUNT, ()):
        native = _native(built, names)
        try:
            result = run(native, problem, _asked(built, names))
            terms.append(_testing.crystal_counters(native._workspace)["account_terms"])
        finally:
            native.close()
        ends.append(np.asarray(saved(result)[-1][1]))
    split = crystal_rows.split_absorber(problem) and not crystal_rows.in_stage_absorber(
        problem
    )
    assert terms[1] == 0
    assert split or terms[0] > 0
    assert np.array_equal(ends[0], ends[1])


def test_a_second_run_on_one_workspace_starts_its_account_at_zero():
    """Two runs on one backend: the second's account is the first's at every plane,
    bit for bit (one workspace, one set of plans), not the first's added to it."""
    built = _built("line temporal in-stage")
    native = _native(built)
    try:
        first = _accounts(run(native, built.problem, built.run_request))
        # The run's session forgot the warning level at its close, as the reference's
        # does: the next run states it again.
        native.bind_crystal_statistics(mask_warning=None)
        second = _accounts(run(native, built.problem, built.run_request))
    finally:
        native.close()
    assert np.any(first[-1] != 0.0)
    for ours, theirs in zip(second, first, strict=True):
        assert np.array_equal(ours, theirs)


def _resumed(built: Built) -> Start:
    problem = built.problem
    return Start(
        field=parity_ladder.masked_launch(problem),
        z=float(problem.initial.z),
        plane_pending=False,
        resume=True,
    )


def test_a_resumed_start_with_the_account_is_refused_by_name():
    """A session's start and a timing probe that resume (``start.resume``) with
    ``absorbed_energy`` in the plan are refused on the Python side, by the
    statistic's name and the resume. The native ``RunStart`` carries no resume:
    every native start is a load, whose launch starts the account at zero, so there
    is no C++ refusal to fire; the refusal is here because the account would restart
    and report the resumed leg's removal as the run's. Without ``absorbed_energy``
    the same starts run."""
    built = _built("line temporal in-stage")
    problem = built.problem
    native = _native(built)
    try:
        with pytest.raises(BackendError, match=r"absorbed_energy.*resume"):
            run(native, problem, built.run_request, _resumed(built))
        with pytest.raises(BackendError, match=r"absorbed_energy.*resume"):
            native.timing_probe(_resumed(built))
    finally:
        native.close()
    plain = _native(built, ())
    try:
        run(plain, problem, _asked(built, ()), _resumed(built))
        plain.timing_probe(_resumed(built)).trial()
    finally:
        plain.close()


def test_the_account_s_refusal_passes_every_other_route(capillary_problem):
    """The account's refusal is asked at every route's start: off the crystal route
    a resumed start that names ``absorbed_energy`` is not its matter."""
    problem, request = capillary_problem()
    asked = request.for_run(stats=StatsSpec(names=ACCOUNT))
    assert crystal_tables_of(problem.route) is None
    assert lowering._crystal_ledger_refusal(problem, asked, resume=True) is None  # pyright: ignore[reportPrivateUsage]
    built = _built("line temporal in-stage")
    refused = lowering._crystal_ledger_refusal(
        built.problem, built.run_request, resume=True
    )  # pyright: ignore[reportPrivateUsage]
    assert refused is not None
    assert (
        lowering._crystal_ledger_refusal(built.problem, built.run_request, resume=False)
        is None
    )  # pyright: ignore[reportPrivateUsage]


def test_the_account_is_not_kept_unasked():
    """A run without ``absorbed_energy`` forms no absorber term for the account and
    adds no byte to the ``crystal_statistics`` row; with it, the row holds the
    account's own numbers (:data:`PART_BYTES`) and the run forms terms."""
    built = _built("line temporal in-stage")
    problem = built.problem
    found = {}
    for names in ((), ACCOUNT):
        native = _native(built, names)
        try:
            before = native.memory_ledger()["crystal_statistics"]
            run(native, problem, _asked(built, names))
            after = native.memory_ledger()["crystal_statistics"]
            terms = _testing.crystal_counters(native._workspace)["account_terms"]
        finally:
            native.close()
        found[names] = (after - before, terms)
    assert found[()] == (0, 0)
    assert found[ACCOUNT][0] == PART_BYTES
    assert found[ACCOUNT][1] > 0


def test_a_start_asks_the_account_s_refusal_with_its_resume_flag(monkeypatch):
    """The session's start and the timing probe each ask the account's refusal, with
    their start's resume flag, and raise what it returns by name."""
    built = _built("line temporal in-stage")
    problem = built.problem
    asked: list[bool] = []

    def refusal(_problem: object, _request: object, resume: bool) -> str:
        asked.append(resume)
        return "the account's refusal"

    monkeypatch.setattr(native_session, "_crystal_ledger_refusal", refusal)
    monkeypatch.setattr(backend, "_crystal_ledger_refusal", refusal)
    native = _native(built)
    try:
        with pytest.raises(BackendError, match="the account's refusal"):
            run(native, problem, built.run_request)
        with pytest.raises(BackendError, match="the account's refusal"):
            native.timing_probe(_resumed(built))
    finally:
        native.close()
    assert asked == [False, True]
