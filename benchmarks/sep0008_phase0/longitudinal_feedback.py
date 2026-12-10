# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Measure the fundamental's nonlinear phase that the forward model omits (SEP 8 4.6).

The slab reference (``tests/oracles/crystal_slab.py``) solves Maxwell's equations for a
weakly nonlinear chi(2) slab with all four waves at each harmonic and the longitudinal
field driven by the polarisation, ``-P_z / (eps0 eps_zz)``. The forward model drops
both the backward waves and that driven ``E_z``. This script compares the slab's phase
of the pumped fundamental with what the forward model gives, and splits the
difference into its parts.

Columns (phases per unit length and per unit intensity of the pump):

- ``slab``: the slab reference. It contains everything: the cascade through the
  forward (propagating) harmonic, the cascade through the backward harmonic, and the
  driven, non-propagating ``E_z(2w)`` (the longitudinal feedback); with
  ``static_permittivity_zz`` also the rectified field ``E_z(0)``.
- ``forward``: the forward model, the plane-wave coupled equations of the two forward
  branches at w and 2w with the projection of SEP 8 4.3-4.4 (``a' = i w / (2 eps0 c)
  e . P``), integrated over the slab with depletion. Only the forward cascade.
- ``omitted = slab - forward``: what the forward model misses.
- ``longitudinal``: the local rate of the driven ``E_z(2w)``,
  ``-w |a|^2 D_z^2 / (c eps_zz(2w))`` with ``D_z = sum d_zjk e_j e_k`` of the pumped
  branch field ``e``. Derivation: the pump ``E = e a`` drives ``P_z(2w) = eps0 D_z
  a^2``, hence ``E_z(2w) = -D_z a^2 / eps_zz(2w)`` (the ``E_z`` relation of SEP 8
  4.2); it mixes back through ``P(w) = 2 eps0 d E^* E(2w)``, whose projection
  ``e . P = -2 eps0 |a|^2 a D_z^2 / eps_zz(2w)`` (Kleinman: ``d_ijz = d_zij``) gives
  ``a' = i w / (2 eps0 c) e . P``. In the zxx-only case at q = 0, with ``a = sqrt(n_x)
  A`` and ``D_z = gamma / (2 n_x)``, it is the closed form of SEP 8 4.6.
- ``rectified``: the same for ``E_z(0) = -D_z |a|^2 / eps_zz(0)``, which enters
  ``P(w)`` as ``4 eps0 d E E(0)``: ``-2 w |a|^2 D_z^2 / (c eps_zz(0))``.
- ``backward``: the cascade through the two backward harmonic branches, from
  ``cascading_phase_rate`` and ``branch_coupling`` with the backward branch fields
  (the forward branches at ``-2q``, by inversion symmetry) and the opposite sign of
  the drive (negative flux): ``w^2 C_b^2 |a|^2 / (c^2 dk_b)``, ``dk_b < 0``.
- ``residual = omitted - longitudinal - backward [- rectified]``: what none of the
  above accounts for (boundary transients of the backward wave, higher orders).

Cases: (1) the zxx-only tensor of SEP 8 4.6 at q = 0, with and without the
rectified field, against the closed forms; (2) its intensity and gamma scaling;
(3) the same tensor at internal angles 0 to 20 degrees in the xz and yz planes;
(4) a BBO-like tilted uniaxial crystal with a generic Kleinman tensor, 0 to 20 degrees.

Run from the repository root, with ``tests`` on the path for the oracle::

    PYTHONPATH=tests uv run --no-sync python -m \\
        benchmarks.sep0008_phase0.longitudinal_feedback OUTPUT_DIRECTORY

It writes ``longitudinal_feedback-<UTC time>.h5`` into OUTPUT_DIRECTORY, one group per
table, each column a dataset with its meaning and units, and prints the tables.
About one minute. Written by Claude (Opus 5.5) for SEP 8 Phase 0, Task 12.
"""

import argparse
import math
import time

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from benchmarks.sep0008_phase0.record import new_file, put
from oracles.crystal_slab import solve_slab  # pyright: ignore[reportMissingImports]
from solprop.constants import EPS0, C
from solprop.crystal import (
    CrystalOrientation,
    branch_coupling,
    cascading_phase_rate,
    contract,
    expand_contracted,
    forward_branches,
    rotate_tensor,
)

LENGTH = 10.5e-6
"""Slab length, m: two coherence lengths of the oblique cases' forward cascade, and
long enough that the backward waves' boundary transients are a few 1e-3 of their
cascade (1 / (|dk_b| L))."""
TOLERANCE = 1e-9
"""The oracle's solver tolerance. Checked once below against 1e-10."""
N_Z = 4001
SEPARATION_MARGIN = 0.1
"""forward_branches' margin, in omega/c: a measurement value; the roots here are
separated by about 3."""
TARGET_PHASE = 1e-4
"""The total nonlinear phase over the slab at which each case is run, rad: large
against the solver's ~1e-10 rad, small enough that depletion (relative ~phase / (dk
L)) and higher orders (~phase / (k L)) stay below 1e-5 of it."""
ANGLES = np.radians([0.0, 5.0, 10.0, 15.0, 20.0])
GW_PER_CM2 = 1e13
"""1 GW/cm^2 in W/m^2."""
PM_PER_V = 1e-12

# The zxx-only case of SEP 8 4.6, as in tests/crystal/test_crystal_slab_oracle.py:
# distinct diagonal permittivities, x the slow axis at omega, 1 um.
ZXX_OMEGA = 2 * math.pi * C / 1e-6
ZXX_EPS_1 = np.diag([2.25, 2.10, 2.40])
ZXX_EPS_2 = np.diag([2.30, 2.15, 2.50])
ZXX_STATIC = 4.0
"""eps_zz(0) for the rectified field: an illustrative value, as in the oracle's test."""

# BBO-like: negative uniaxial, ordinary and extraordinary indices at 800 and 400 nm
# (approximate values of a BBO dispersion model, quoted from memory, not checked;
# "BBO-like" means only these four numbers), optic axis 50 degrees from the slab
# normal so that 0 to 20 degrees (50 to 70 from the axis) stays clear of type I
# phase matching near 29 degrees.
BBO_OMEGA = 2 * math.pi * C / 800e-9
BBO_INDEX_1 = (1.6606, 1.5444)
BBO_INDEX_2 = (1.6932, 1.5675)
BBO_AXIS_ANGLE = math.radians(50.0)
BBO_SEED = 20261210


def zxx_tensor(gamma):
    """Return d (3x6, m/V) with chi_zxx = chi_xzx = chi_xxz = gamma, d = chi / 2."""
    d = np.zeros((3, 6))
    d[2, 0] = gamma / 2
    d[0, 4] = gamma / 2
    return d


def generic_tensor(gamma):
    """Return a seeded, fully symmetric d whose largest |chi_ijk| is gamma (3x3x3)."""
    raw = np.random.default_rng(BBO_SEED).standard_normal((3, 3, 3))
    orders = ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0))
    symmetric = sum(np.transpose(raw, order) for order in orders) / 6
    return symmetric / np.max(np.abs(symmetric)) * gamma / 2


def bbo_case(gamma):
    """Return the lab permittivities at w, 2w and the lab d of the BBO-like crystal."""
    rotation = CrystalOrientation.from_wave_normal(BBO_AXIS_ANGLE, 0.0).rotation
    eps = []
    for n_o, n_e in (BBO_INDEX_1, BBO_INDEX_2):
        lab = rotation @ np.diag([n_o**2, n_o**2, n_e**2]) @ rotation.T
        eps.append(0.5 * (lab + lab.T))  # exactly symmetric, as permittivity_lab
    d_lab = contract(rotate_tensor(generic_tensor(gamma), rotation))
    return eps[0], eps[1], d_lab


def branches(eps, omega, k_x, k_y):
    """Return the forward roots (2,) and equal-flux fields (3, 2) at one sample."""
    result = forward_branches(
        eps,
        np.array(omega),
        np.array(k_x),
        np.array(k_y),
        separation_margin=SEPARATION_MARGIN,
    )
    return np.asarray(result.k_z), np.asarray(result.electric)


def pumped_branch(eps, omega, k_x, k_y, axis):
    """Return the index of the branch whose field is mostly along lab `axis`."""
    _, fields = branches(eps, omega, k_x, k_y)
    return int(np.argmax(np.abs(fields[axis])))


def transverse_wavevector(eps, omega, angle, plane, axis):
    """Return (k_x, k_y) at which the pumped branch's wave normal is `angle` from z.

    `plane` is "xz" or "yz", the plane of incidence; the pumped branch is the one
    polarised mostly along lab `axis` (0, 1, 2 for x, y, z).
    """
    if angle == 0.0:
        return 0.0, 0.0

    def vector(s):
        return (s, 0.0) if plane == "xz" else (0.0, s)

    def mismatch(s):
        k_x, k_y = vector(s)
        roots, _ = branches(eps, omega, k_x, k_y)
        j = pumped_branch(eps, omega, k_x, k_y, axis)
        return math.atan2(s, roots[j]) - angle

    upper = 0.9 * math.sqrt(np.max(np.linalg.eigvalsh(eps))) * omega / C
    s = brentq(mismatch, 0.0, upper, xtol=1e-12 * upper)
    return vector(s)


def forward_phase(case, amplitude, *, feedback=False):
    """Integrate the forward model; return the phase of the pumped branch at L.

    The state is the four forward branch amplitudes (w slow, w fast, 2w slow, 2w
    fast) in the interaction picture. With `feedback` the driven E_z(2w) is added
    to the field that mixes with the pump; only used as a check of the local rate.
    """
    k_1, e_1 = branches(case["eps_1"], case["omega"], case["k_x"], case["k_y"])
    k_2, e_2 = branches(
        case["eps_2"], 2 * case["omega"], 2 * case["k_x"], 2 * case["k_y"]
    )
    d3 = expand_contracted(case["d"])
    omega, j = case["omega"], case["branch"]
    eps_zz_2 = case["eps_2"][2, 2]

    def rate(z, y):
        a = y[:4] + 1j * y[4:]
        field_1 = e_1 @ (a[:2] * np.exp(1j * k_1 * z))
        field_2 = e_2 @ (a[2:] * np.exp(1j * k_2 * z))
        # Phasors over eps0: P(2w) = eps0 d E1 E1, P(w) = 2 eps0 d E1^* E2.
        p_2 = np.einsum("ijk,j,k->i", d3, field_1, field_1)
        if feedback:
            field_2 = field_2 + np.array([0.0, 0.0, -p_2[2] / eps_zz_2])
        p_1 = 2 * np.einsum("ijk,j,k->i", d3, np.conj(field_1), field_2)
        da_1 = 1j * omega / (2 * C) * (e_1.T @ p_1) * np.exp(-1j * k_1 * z)
        da_2 = 1j * 2 * omega / (2 * C) * (e_2.T @ p_2) * np.exp(-1j * k_2 * z)
        da = np.concatenate([da_1, da_2])
        return np.concatenate([np.real(da), np.imag(da)])

    start = np.zeros(8)
    start[j] = amplitude
    solution = solve_ivp(
        rate, (0.0, LENGTH), start, method="DOP853", rtol=1e-12, atol=1e-14 * amplitude
    )
    final = solution.y[:4, -1] + 1j * solution.y[4:, -1]
    return float(np.angle(final[j] / amplitude))


def local_rates(case, amplitude):
    """Return the local phase rates (rad/m) of the omitted and modelled parts.

    ``forward``: the asymptotic cascade through the forward harmonic branches
    (large |dk| L), for reference. ``backward``: through the backward ones.
    ``longitudinal`` and ``rectified``: the driven E_z(2w) and E_z(0).
    """
    omega, j = case["omega"], case["branch"]
    k_1, e_1 = branches(case["eps_1"], omega, case["k_x"], case["k_y"])
    pump, k_pump = e_1[:, j], k_1[j]
    d3 = expand_contracted(case["d"])
    d_z = float(np.einsum("jk,j,k->", d3[2], pump, pump))
    longitudinal = -omega * amplitude**2 * d_z**2 / (C * case["eps_2"][2, 2])
    rectified = -2 * omega * amplitude**2 * d_z**2 / (C * ZXX_STATIC)

    def cascade(k_x, k_y, *, backward):
        roots, fields = branches(case["eps_2"], 2 * omega, k_x, k_y)
        total = 0.0
        for m in range(2):
            coupling = branch_coupling(case["d"], e_3=fields[:, m], e_1=pump, e_2=pump)
            if coupling == 0.0:
                continue
            if backward:
                # The backward branch at 2q is the forward one at -2q, k_z negated.
                mismatch = -roots[m] - 2 * k_pump
                # Negative flux reverses the drive: the rate is minus the formula's.
                total -= cascading_phase_rate(
                    omega_1=omega,
                    n_1=1.0,
                    n_2=1.0,
                    d_eff=coupling,
                    mismatch=mismatch,
                    amplitude_1=amplitude,
                )
            else:
                total += cascading_phase_rate(
                    omega_1=omega,
                    n_1=1.0,
                    n_2=1.0,
                    d_eff=coupling,
                    mismatch=roots[m] - 2 * k_pump,
                    amplitude_1=amplitude,
                )
        return total

    k_x, k_y = case["k_x"], case["k_y"]
    k_2, _ = branches(case["eps_2"], 2 * omega, 2 * k_x, 2 * k_y)
    return {
        "forward_asymptotic": cascade(2 * k_x, 2 * k_y, backward=False),
        "backward": cascade(-2 * k_x, -2 * k_y, backward=True),
        "longitudinal": longitudinal,
        "rectified": rectified,
        "mismatch": float(np.min(np.abs(k_2 - 2 * k_pump))),
    }


def slab_phase(case, amplitude, *, rectified=False, tolerance=TOLERANCE):
    """Run the slab reference; return the pumped branch's phase at L, rad."""
    incident = np.zeros(2, dtype=complex)
    incident[case["branch"]] = amplitude
    result = solve_slab(
        permittivity_1=case["eps_1"],
        permittivity_2=case["eps_2"],
        d=case["d"],
        omega=case["omega"],
        k_x=case["k_x"],
        k_y=case["k_y"],
        length=LENGTH,
        incident=incident,
        static_permittivity_zz=ZXX_STATIC if rectified else None,
        tolerance=tolerance,
        n_z=N_Z,
    )
    # The oracle orders its modes slow first, as forward_branches does; check that
    # the launched field is the pumped branch's.
    _, e_1 = branches(case["eps_1"], case["omega"], case["k_x"], case["k_y"])
    launched = result.electric[0, 0]
    alignment = abs(np.vdot(launched, e_1[:, case["branch"]])) / (
        np.linalg.norm(launched) * np.linalg.norm(e_1[:, case["branch"]])
    )
    if alignment < 1 - 1e-9:
        msg = f"the oracle launched another branch: alignment {alignment}"
        raise RuntimeError(msg)
    return float(np.angle(result.forward[0, -1, case["branch"]] / amplitude))


def intensity_of(amplitude):
    """Return the flux of a branch amplitude, W/m^2: eps0 c |a|^2 / 2."""
    return 0.5 * EPS0 * C * amplitude**2


def per_unit(phase_or_rate, amplitude, gamma, *, is_phase):
    """Return rad/mm per GW/cm^2 per (pm/V)^2 from a phase over L or a rate."""
    rate = phase_or_rate / LENGTH if is_phase else phase_or_rate
    return (
        rate * 1e-3 / (intensity_of(amplitude) / GW_PER_CM2) / (gamma / PM_PER_V) ** 2
    )


def zxx_case(gamma, angle=0.0, plane="xz"):
    """Return the zxx-only case at an internal angle of the x-polarised pump."""
    k_x, k_y = transverse_wavevector(ZXX_EPS_1, ZXX_OMEGA, angle, plane, axis=0)
    return {
        "eps_1": ZXX_EPS_1,
        "eps_2": ZXX_EPS_2,
        "d": zxx_tensor(gamma),
        "omega": ZXX_OMEGA,
        "k_x": k_x,
        "k_y": k_y,
        "branch": pumped_branch(ZXX_EPS_1, ZXX_OMEGA, k_x, k_y, axis=0),
    }


def bbo(gamma, angle):
    """Return the BBO-like case with the ordinary (lab y) pump at an internal angle."""
    eps_1, eps_2, d_lab = bbo_case(gamma)
    k_x, k_y = transverse_wavevector(eps_1, BBO_OMEGA, angle, "xz", axis=1)
    return {
        "eps_1": eps_1,
        "eps_2": eps_2,
        "d": d_lab,
        "omega": BBO_OMEGA,
        "k_x": k_x,
        "k_y": k_y,
        "branch": pumped_branch(eps_1, BBO_OMEGA, k_x, k_y, axis=1),
    }


def amplitude_for(case, *, include_rectified=False):
    """Return the pump amplitude that gives about TARGET_PHASE over the slab."""
    rates = local_rates(case, 1.0)
    unit = abs(rates["longitudinal"]) + abs(rates["backward"])
    unit += abs(forward_phase(case, 1e9) / 1e18 / LENGTH)  # forward rate at |a| = 1
    if include_rectified:
        unit += abs(rates["rectified"])
    return math.sqrt(TARGET_PHASE / (unit * LENGTH))


def table_closed_form(handle, gamma):
    """Table 1: q = 0, zxx only, the slab against the closed forms of SEP 8 4.6."""
    case = zxx_case(gamma)
    amplitude = amplitude_for(case, include_rectified=True)
    n_x = math.sqrt(ZXX_EPS_1[0, 0])
    peak_squared = amplitude**2 / n_x  # |A|^2 of the closed form: a = sqrt(n) A
    bracket_2w = 1 / ZXX_EPS_2[2, 2]
    bracket_0 = 2 / ZXX_STATIC
    closed = -(ZXX_OMEGA * LENGTH * gamma**2 * peak_squared) / (4 * C * n_x)
    rows = []
    for name, rectified, bracket in (
        ("2w only", False, bracket_2w),
        ("2w + rectified", True, bracket_2w + bracket_0),
    ):
        phase = slab_phase(case, amplitude, rectified=rectified)
        rows.append((name, phase, closed * bracket))
    forward = forward_phase(case, amplitude)
    group = handle.create_group("table1_zxx_closed_form")
    put(group, "route", [r[0] for r in rows], "which fields the slab includes", "-")
    put(
        group,
        "slab_phase",
        [r[1] for r in rows],
        "slab phase of the pump at L (q = 0, zxx only)",
        "rad",
    )
    put(
        group,
        "closed_form_phase",
        [r[2] for r in rows],
        "SEP 8 4.6 closed form, "
        "-w L gamma^2 |A|^2/(4 c n_x) [1/eps_zz(2w) (+2/eps_zz(0))]",
        "rad",
    )
    put(group, "forward_phase", forward, "forward model's phase at L", "rad")
    put(
        group,
        "per_unit",
        [per_unit(r[1], amplitude, gamma, is_phase=True) for r in rows],
        "slab phase rate per intensity per gamma^2",
        "rad/mm per GW/cm^2 per (pm/V)^2",
    )
    group.attrs["gamma"] = gamma
    group.attrs["amplitude"] = amplitude
    group.attrs["intensity_W_per_m2"] = intensity_of(amplitude)
    print("\nTable 1. zxx-only, q = 0: slab against the closed forms of SEP 8 4.6")
    print(
        f"  L = {LENGTH * 1e6:.2f} um, gamma = {gamma / PM_PER_V:g} pm/V, "
        f"I = {intensity_of(amplitude) / GW_PER_CM2:.4g} GW/cm^2"
    )
    print(
        f"  {'route':<16}{'slab (rad)':>14}{'closed form':>14}{'rel. diff':>11}"
        f"{'per unit*':>12}"
    )
    for name, phase, expected in rows:
        unit = per_unit(phase, amplitude, gamma, is_phase=True)
        print(
            f"  {name:<16}{phase:>14.6e}{expected:>14.6e}"
            f"{phase / expected - 1:>11.2e}{unit:>12.4e}"
        )
    print(f"  forward model: {forward:.3e} rad (it drops the whole driven P_z)")
    print(
        "  * rad/mm per GW/cm^2 per (pm/V)^2; rectified with eps_zz(0) = "
        f"{ZXX_STATIC}, ratio of routes 2 eps_zz(2w)/eps_zz(0) = "
        f"{2 * ZXX_EPS_2[2, 2] / ZXX_STATIC:.3f}"
    )
    # The solver's share: the same case at a tenfold tighter tolerance.
    tight = slab_phase(case, amplitude, tolerance=TOLERANCE / 10)
    group.attrs["tolerance_check_rad"] = rows[0][1] - tight
    print(
        f"  solver check: phase at tolerance {TOLERANCE:g} minus {TOLERANCE / 10:g}"
        f" = {rows[0][1] - tight:.2e} rad"
    )
    return per_unit(rows[1][1], amplitude, gamma, is_phase=True)


def table_scaling(handle, gamma):
    """Table 2: q = 0, zxx only, intensity over two decades and gamma."""
    case = zxx_case(gamma)
    reference = amplitude_for(case)
    n_x = math.sqrt(ZXX_EPS_1[0, 0])
    factors = np.array([0.1, 0.316, 1.0, 3.16, 10.0])
    rows = []
    for factor in factors:
        amplitude = reference * math.sqrt(factor)
        phase = slab_phase(case, amplitude)
        closed = -(ZXX_OMEGA * LENGTH * gamma**2 * amplitude**2 / n_x) / (
            4 * C * n_x * ZXX_EPS_2[2, 2]
        )
        rows.append((gamma, intensity_of(amplitude), phase, closed))
    fixed = reference * math.sqrt(1.0)
    for scale in (0.25, 4.0):
        other = zxx_case(gamma * scale)
        phase = slab_phase(other, fixed)
        closed = -(ZXX_OMEGA * LENGTH * (gamma * scale) ** 2 * fixed**2 / n_x) / (
            4 * C * n_x * ZXX_EPS_2[2, 2]
        )
        rows.append((gamma * scale, intensity_of(fixed), phase, closed))
    rows = np.array(rows)
    units = [
        per_unit(p, math.sqrt(2 * i / (EPS0 * C)), g, is_phase=True)
        for g, i, p, _ in rows
    ]
    group = handle.create_group("table2_zxx_scaling")
    put(group, "gamma", rows[:, 0], "chi_zxx", "m/V")
    put(group, "intensity", rows[:, 1], "pump intensity (flux)", "W/m^2")
    put(group, "slab_phase", rows[:, 2], "slab phase of the pump at L", "rad")
    put(group, "closed_form_phase", rows[:, 3], "SEP 8 4.6 closed form (2w)", "rad")
    put(
        group,
        "per_unit",
        units,
        "slab phase rate per intensity per gamma^2",
        "rad/mm per GW/cm^2 per (pm/V)^2",
    )
    print("\nTable 2. zxx-only, q = 0, no rectified field: intensity and gamma scaling")
    print(
        f"  {'gamma (pm/V)':>13}{'I (GW/cm^2)':>13}{'slab (rad)':>14}"
        f"{'slab/closed-1':>15}{'per unit*':>12}"
    )
    for (g, i, p, c), unit in zip(rows, units, strict=True):
        print(
            f"  {g / PM_PER_V:>13.3g}{i / GW_PER_CM2:>13.4g}{p:>14.6e}"
            f"{p / c - 1:>15.2e}{unit:>12.5e}"
        )
    print("  * rad/mm per GW/cm^2 per (pm/V)^2")


def angle_rows(cases, gamma):
    """Run the slab and the model parts for each case; return the per-unit rows."""
    rows = []
    for angle, case in cases:
        amplitude = amplitude_for(case)
        slab = slab_phase(case, amplitude) / LENGTH
        forward = forward_phase(case, amplitude) / LENGTH
        with_feedback = forward_phase(case, amplitude, feedback=True) / LENGTH
        rates = local_rates(case, amplitude)
        omitted = slab - forward
        residual = omitted - rates["longitudinal"] - rates["backward"]
        values = (
            slab,
            forward,
            omitted,
            rates["longitudinal"],
            with_feedback - forward,
            rates["backward"],
            residual,
            rates["forward_asymptotic"],
        )
        units = [per_unit(v, amplitude, gamma, is_phase=False) for v in values]
        rows.append((math.degrees(angle), rates["mismatch"], *units))
    return np.array(rows)


COLUMNS = (
    ("angle", "internal angle of the pump's wave normal from z", "degree"),
    (
        "mismatch",
        "smallest |k_z(2w) - 2 k_z(w)| over the forward harmonic branches",
        "rad/m",
    ),
    ("slab", "slab reference: everything", "rad/mm per GW/cm^2 per (pm/V)^2"),
    (
        "forward",
        "forward model: forward cascade, integrated over L",
        "rad/mm per GW/cm^2 per (pm/V)^2",
    ),
    ("omitted", "slab - forward", "rad/mm per GW/cm^2 per (pm/V)^2"),
    (
        "longitudinal",
        "local rate of the driven E_z(2w), formula",
        "rad/mm per GW/cm^2 per (pm/V)^2",
    ),
    (
        "longitudinal_ode",
        "forward model with E_z(2w) fed back, minus forward",
        "rad/mm per GW/cm^2 per (pm/V)^2",
    ),
    (
        "backward",
        "asymptotic cascade through the backward harmonic",
        "rad/mm per GW/cm^2 per (pm/V)^2",
    ),
    (
        "residual",
        "omitted - longitudinal - backward",
        "rad/mm per GW/cm^2 per (pm/V)^2",
    ),
    (
        "forward_asymptotic",
        "forward cascade, large |dk| L limit (cascading_phase_rate)",
        "rad/mm per GW/cm^2 per (pm/V)^2",
    ),
)


def print_angle_table(title, rows):
    """Print an angle table in rad/mm per GW/cm^2 per (pm/V)^2."""
    print(f"\n{title}")
    print("  rates in rad/mm per GW/cm^2 per (pm/V)^2; dk in 1/mm")
    header = (
        "angle",
        "dk",
        "slab",
        "forward",
        "omitted",
        "longit.",
        "long.ODE",
        "backward",
        "residual",
        "fwd asym",
    )
    print("  " + "".join(f"{h:>11}" for h in header))
    for row in rows:
        print(
            f"  {row[0]:>11.1f}{row[1] * 1e-3:>11.4g}"
            + "".join(f"{v:>11.3e}" for v in row[2:])
        )


def write_angle_table(handle, name, rows, attributes):
    """Write an angle table, one dataset per column."""
    group = handle.create_group(name)
    for column, (key, meaning, units) in enumerate(COLUMNS):
        put(group, key, rows[:, column], meaning, units)
    for key, value in attributes.items():
        group.attrs[key] = value


def table_angles_zxx(handle, gamma):
    """Table 3: the zxx-only tensor at internal angles, xz and yz planes."""
    tables = {}
    for plane in ("xz", "yz"):
        cases = [(a, zxx_case(gamma, a, plane)) for a in ANGLES]
        rows = angle_rows(cases, gamma)
        write_angle_table(
            handle, f"table3_zxx_angles_{plane}", rows, {"plane": plane, "gamma": gamma}
        )
        print_angle_table(
            f"Table 3{'a' if plane == 'xz' else 'b'}. zxx-only, x-polarised pump, "
            f"plane of incidence {plane}, no rectified field",
            rows,
        )
        tables[plane] = rows
    return tables


def table_angles_bbo(handle, gamma):
    """Table 4: BBO-like tilted uniaxial crystal, generic Kleinman tensor."""
    cases = [(a, bbo(gamma, a)) for a in ANGLES]
    rows = angle_rows(cases, gamma)
    write_angle_table(
        handle,
        "table4_bbo_like_angles",
        rows,
        {
            "gamma_max_abs_chi": gamma,
            "axis_angle_deg": math.degrees(BBO_AXIS_ANGLE),
            "indices_w": BBO_INDEX_1,
            "indices_2w": BBO_INDEX_2,
            "tensor_seed": BBO_SEED,
        },
    )
    print_angle_table(
        "Table 4. BBO-like, optic axis 50 deg from z (xz plane), ordinary (y) pump, "
        "generic Kleinman tensor with max |chi_ijk| = gamma; wave normal tilted in xz "
        "away from the axis",
        rows,
    )
    return rows


def table_absolute(handle, gamma, summary):
    """Table 5: the omitted phase per mm at 10 and 100 GW/cm^2 for gamma = 1 pm/V."""
    group = handle.create_group("table5_absolute")
    print(
        "\nTable 5. Omitted phase |slab - forward| per mm, gamma = 1 pm/V "
        "(scales as gamma^2 I)"
    )
    print(f"  {'case':<38}{'10 GW/cm^2':>14}{'100 GW/cm^2':>14}")
    names, low, high = [], [], []
    for name, per in summary:
        names.append(name)
        low.append(abs(per) * 10.0)
        high.append(abs(per) * 100.0)
        print(f"  {name:<38}{abs(per) * 10:>14.3e}{abs(per) * 100:>14.3e}")
    put(group, "case", names, "case and angle range", "-")
    put(
        group,
        "at_10_GW_cm2",
        low,
        "largest |omitted| phase per mm over the case",
        "rad/mm",
    )
    put(
        group,
        "at_100_GW_cm2",
        high,
        "largest |omitted| phase per mm over the case",
        "rad/mm",
    )
    group.attrs["gamma"] = gamma


def main():
    parser = argparse.ArgumentParser(
        description="the phase the forward model omits, against the slab"
    )
    parser.add_argument("output", help="directory for the HDF5 file")
    arguments = parser.parse_args()
    gamma = 4.0 * PM_PER_V
    parameters = {
        "length_m": LENGTH,
        "tolerance": TOLERANCE,
        "n_z": N_Z,
        "target_phase_rad": TARGET_PHASE,
        "separation_margin": SEPARATION_MARGIN,
        "angles_deg": np.degrees(ANGLES).tolist(),
        "gamma_m_per_V": gamma,
        "zxx_eps_1": np.diag(ZXX_EPS_1).tolist(),
        "zxx_eps_2": np.diag(ZXX_EPS_2).tolist(),
        "zxx_static_eps_zz": ZXX_STATIC,
        "zxx_wavelength_m": 1e-6,
        "bbo_wavelength_m": 800e-9,
        "bbo_indices_w": BBO_INDEX_1,
        "bbo_indices_2w": BBO_INDEX_2,
        "bbo_axis_angle_deg": math.degrees(BBO_AXIS_ANGLE),
        "bbo_tensor_seed": BBO_SEED,
    }
    started = time.perf_counter()
    with new_file(arguments.output, "longitudinal_feedback", parameters) as handle:
        rectified = table_closed_form(handle, gamma)
        table_scaling(handle, gamma)
        zxx_rows = table_angles_zxx(handle, gamma)
        bbo_rows = table_angles_bbo(handle, gamma)
        summary = [
            (f"zxx, 0-20 deg, {plane} plane", np.max(np.abs(rows[:, 4])))
            for plane, rows in zxx_rows.items()
        ]
        summary.append(("zxx, q = 0, with rectified (eps(0)=4)", rectified))
        summary.append(
            ("BBO-like generic tensor, 0-20 deg", np.max(np.abs(bbo_rows[:, 4])))
        )
        table_absolute(handle, gamma, summary)
        handle.attrs["runtime_s"] = time.perf_counter() - started
    print(f"\n{time.perf_counter() - started:.0f} s")


if __name__ == "__main__":
    main()
