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

Units: gamma is the chi(2) coefficient, twice d (``P = 2 eps0 d E E``); every
per-unit rate is per (pm/V)^2 of chi(2), so per (pm/V)^2 of d it is four times larger.
The intensity is the pump's axial flux inside the crystal, ``eps0 c |a|^2 / 2``: no
Fresnel factor, and at an oblique angle the flux through a plane z = const, not the
intensity along the ray.

Cases: (1) the zxx-only tensor of SEP 8 4.6 at q = 0, with and without the
rectified field, against the closed forms; (2) its intensity and gamma scaling;
(3) the same tensor at internal angles 0 to 20 degrees in the xz and yz planes;
(4) a negative uniaxial crystal with BBO-like birefringence (indices quoted from
memory, unchecked; not BBO) and one random Kleinman tensor, 0 to 20 degrees;
(5) slab lengths 5.25 to 42 um for three of those cases; (6) 300 random Kleinman
tensors in the BBO-like geometry at 0 degrees, from the local formulas alone.

Run from the repository root, with ``tests`` on the path for the oracle::

    PYTHONPATH=tests uv run --no-sync python -m \\
        benchmarks.sep0008_phase0.longitudinal_feedback OUTPUT_DIRECTORY

It writes ``longitudinal_feedback-<UTC time>.h5`` into OUTPUT_DIRECTORY, one group per
table, each column a dataset with its meaning and units, and prints the tables.
About two minutes. Written by Claude (Opus 5.5) for SEP 8 Phase 0.
"""

import argparse
import json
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
UNIT = "rad/mm per GW/cm^2 per (pm/V)^2 of gamma = chi(2) = 2 d"
"""The unit of every per-unit rate. gamma is the chi(2) coefficient, twice d: per
(pm/V)^2 of d the numbers are four times larger. The intensity is the axial flux of
the pump inside the crystal, eps0 c |a|^2 / 2: no Fresnel factor, and at an oblique
angle it is the flux through a plane z = const, not the intensity along the ray."""
LENGTHS = ((5.25e-6, 2001), (10.5e-6, 4001), (21e-6, 8001), (42e-6, 16001))
"""Slab lengths (m) of the length scan, with the oracle's n_z for each."""
SEEDS = 300
"""Number of random Kleinman tensors in the seed scan (local formulas only)."""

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


def generic_tensor(gamma, seed=BBO_SEED):
    """Return a seeded, fully symmetric d whose largest |chi_ijk| is gamma (3x3x3)."""
    raw = np.random.default_rng(seed).standard_normal((3, 3, 3))
    orders = ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0))
    symmetric = sum(np.transpose(raw, order) for order in orders) / 6
    return symmetric / np.max(np.abs(symmetric)) * gamma / 2


def bbo_case(gamma, seed=BBO_SEED):
    """Return the lab permittivities at w, 2w and the lab d of the BBO-like crystal."""
    rotation = CrystalOrientation.from_wave_normal(BBO_AXIS_ANGLE, 0.0).rotation
    eps = []
    for n_o, n_e in (BBO_INDEX_1, BBO_INDEX_2):
        lab = rotation @ np.diag([n_o**2, n_o**2, n_e**2]) @ rotation.T
        eps.append(0.5 * (lab + lab.T))  # exactly symmetric, as permittivity_lab
    d_lab = contract(rotate_tensor(generic_tensor(gamma, seed), rotation))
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


def forward_phase(case, amplitude, *, feedback=False, length=LENGTH):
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
        rate, (0.0, length), start, method="DOP853", rtol=1e-12, atol=1e-14 * amplitude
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
        return sum(branch_cascade(k_x, k_y, backward=backward)[1])

    def branch_cascade(k_x, k_y, *, backward):
        """Return the mismatch and the rate through each harmonic branch."""
        roots, fields = branches(case["eps_2"], 2 * omega, k_x, k_y)
        mismatches, rates = [], []
        for m in range(2):
            coupling = branch_coupling(case["d"], e_3=fields[:, m], e_1=pump, e_2=pump)
            # The backward branch at 2q is the forward one at -2q, k_z negated.
            mismatch = (-roots[m] if backward else roots[m]) - 2 * k_pump
            mismatches.append(mismatch)
            if coupling == 0.0:
                rates.append(0.0)
            elif backward:
                # Negative flux reverses the drive: the rate is minus the formula's.
                rates.append(
                    -cascading_phase_rate(
                        omega_1=omega,
                        n_1=1.0,
                        n_2=1.0,
                        d_eff=coupling,
                        mismatch=mismatch,
                        amplitude_1=amplitude,
                    )
                )
            else:
                rates.append(
                    cascading_phase_rate(
                        omega_1=omega,
                        n_1=1.0,
                        n_2=1.0,
                        d_eff=coupling,
                        mismatch=mismatch,
                        amplitude_1=amplitude,
                    )
                )
        return mismatches, rates

    k_x, k_y = case["k_x"], case["k_y"]
    k_2, _ = branches(case["eps_2"], 2 * omega, 2 * k_x, 2 * k_y)
    branch_mismatch, branch_rates = branch_cascade(2 * k_x, 2 * k_y, backward=False)
    return {
        "forward_branch_mismatch": branch_mismatch,
        "forward_branch_rates": branch_rates,
        "forward_asymptotic": cascade(2 * k_x, 2 * k_y, backward=False),
        "backward": cascade(-2 * k_x, -2 * k_y, backward=True),
        "longitudinal": longitudinal,
        "rectified": rectified,
        "mismatch": float(np.min(np.abs(k_2 - 2 * k_pump))),
    }


def slab_phase(
    case, amplitude, *, rectified=False, tolerance=TOLERANCE, length=LENGTH, n_z=N_Z
):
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
        length=length,
        incident=incident,
        static_permittivity_zz=ZXX_STATIC if rectified else None,
        tolerance=tolerance,
        n_z=n_z,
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
    """Return the axial flux of a branch amplitude inside the crystal, W/m^2.

    ``eps0 c |a|^2 / 2``: no Fresnel factor, and at oblique angles the flux through a
    plane z = const, not the intensity along the ray.
    """
    return 0.5 * EPS0 * C * amplitude**2


def per_unit(phase_or_rate, amplitude, gamma, *, is_phase, length=LENGTH):
    """Return the rate in UNIT from a phase over `length` or a rate (rad/m)."""
    rate = phase_or_rate / length if is_phase else phase_or_rate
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


def bbo(gamma, angle, seed=BBO_SEED):
    """Return the BBO-like case with the ordinary (lab y) pump at an internal angle."""
    eps_1, eps_2, d_lab = bbo_case(gamma, seed)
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


def amplitude_for(case, *, include_rectified=False, length=LENGTH):
    """Return the pump amplitude that gives about TARGET_PHASE over the slab."""
    rates = local_rates(case, 1.0)
    unit = abs(rates["longitudinal"]) + abs(rates["backward"])
    # The forward rate at |a| = 1.
    unit += abs(forward_phase(case, 1e9, length=length) / 1e18 / length)
    if include_rectified:
        unit += abs(rates["rectified"])
    return math.sqrt(TARGET_PHASE / (unit * length))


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
        UNIT,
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
        f"  * {UNIT}; rectified with eps_zz(0) = "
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
        UNIT,
    )
    print("\nTable 2. zxx-only, q = 0, no rectified field: intensity and gamma scaling")
    print(
        f"  {'gamma (pm/V)':>13}{'I (GW/cm^2)':>13}{'slab (rad)':>14}"
        f"{'slab/closed-1':>15}{'per unit*':>13}"
    )
    for (g, i, p, c), unit in zip(rows, units, strict=True):
        print(
            f"  {g / PM_PER_V:>13.3g}{i / GW_PER_CM2:>13.4g}{p:>14.6e}"
            f"{p / c - 1:>15.2e}{unit:>13.5e}"
        )
    print(f"  * {UNIT}")


def angle_rows(cases, gamma):
    """Run the slab and the model parts for each case; return one row per case.

    Rates are in UNIT; the raw phases over L (rad), the amplitude and the intensity
    are kept beside them.
    """
    rows = []
    for angle, case in cases:
        amplitude = amplitude_for(case)
        slab_raw = slab_phase(case, amplitude)
        forward_raw = forward_phase(case, amplitude)
        with_feedback = forward_phase(case, amplitude, feedback=True) / LENGTH
        rates = local_rates(case, amplitude)
        slab, forward = slab_raw / LENGTH, forward_raw / LENGTH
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
            *rates["forward_branch_rates"],
        )
        units = [per_unit(v, amplitude, gamma, is_phase=False) for v in values]
        asymptotic = rates["forward_asymptotic"]
        rows.append(
            (
                math.degrees(angle),
                rates["mismatch"],
                *units,
                *rates["forward_branch_mismatch"],
                omitted / asymptotic if asymptotic else np.nan,
                slab_raw,
                forward_raw,
                amplitude,
                intensity_of(amplitude),
            )
        )
    return np.array(rows)


COLUMNS = (
    ("angle", "internal angle of the pump's wave normal from z", "degree"),
    (
        "mismatch",
        "smallest |k_z(2w) - 2 k_z(w)| over the forward harmonic branches",
        "rad/m",
    ),
    ("slab", "slab reference: everything", UNIT),
    ("forward", "forward model: forward cascade, integrated over L", UNIT),
    ("omitted", "slab - forward", UNIT),
    ("longitudinal", "local rate of the driven E_z(2w), formula", UNIT),
    ("longitudinal_ode", "forward model with E_z(2w) fed back, minus forward", UNIT),
    ("backward", "asymptotic cascade through the backward harmonic", UNIT),
    ("residual", "omitted - longitudinal - backward", UNIT),
    (
        "forward_asymptotic",
        "forward cascade, large |dk| L limit (cascading_phase_rate), both branches",
        UNIT,
    ),
    ("forward_asymptotic_0", "the same through harmonic branch 0 (slow)", UNIT),
    ("forward_asymptotic_1", "the same through harmonic branch 1 (fast)", UNIT),
    ("mismatch_0", "k_z(2w) - 2 k_z(w), harmonic branch 0 (signed)", "rad/m"),
    ("mismatch_1", "k_z(2w) - 2 k_z(w), harmonic branch 1 (signed)", "rad/m"),
    ("omitted_over_asymptotic", "omitted / forward_asymptotic", "-"),
    ("slab_phase", "slab phase of the pump over L", "rad"),
    ("forward_phase", "forward model's phase of the pump over L", "rad"),
    ("amplitude", "pump branch amplitude |a| (flux eps0 c |a|^2 / 2)", "V/m"),
    ("intensity", "pump axial flux inside the crystal", "W/m^2"),
)


def print_angle_table(title, rows):
    """Print an angle table in UNIT, then its per-branch forward cascade."""
    print(f"\n{title}")
    print(f"  rates in {UNIT}; dk in 1/mm; I = axial flux inside the crystal")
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
            + "".join(f"{v:>11.3e}" for v in row[2:10])
        )
    print("  per harmonic branch (dk signed, 1/mm; dk L at this L; asymptotic rates):")
    header = (
        "angle",
        "dk_0",
        "dk_0 L",
        "asym_0",
        "dk_1",
        "dk_1 L",
        "asym_1",
        "omit/asym",
        "slab (rad)",
        "fwd (rad)",
        "I GW/cm2",
    )
    print("  " + "".join(f"{h:>11}" for h in header))
    # An asymptotic rate of an undriven branch is zero up to a residue of order
    # 1e-37, far below the rounding of the table's rates: printed as 0.
    floor = 1e-12 * max(abs(rate) for row in rows for rate in (row[10], row[11]))
    for row in rows:
        print(
            f"  {row[0]:>11.1f}{row[12] * 1e-3:>11.4g}{row[12] * LENGTH:>11.3g}"
            f"{cell(row[10], '.3e', floor)}{row[13] * 1e-3:>11.4g}"
            f"{row[13] * LENGTH:>11.3g}{cell(row[11], '.3e', floor)}"
            f"{cell(row[14], '.3f')}{row[15]:>11.3e}{row[16]:>11.3e}"
            f"{row[18] / GW_PER_CM2:>11.4g}"
        )


def cell(value, spec, floor=0.0):
    """Format one 11-wide cell: "n/a" for NaN, 0 for a residue at or below `floor`.

    The ratio omitted / asymptotic rate is NaN where the forward model's rate is
    zero (normal incidence of a zxx-only crystal): not applicable.
    """
    if math.isnan(value):
        return f"{'n/a':>11}"
    if abs(value) <= floor:
        return f"{'0':>11}"
    return f"{value:>11{spec}}"


def ordinal(number):
    """Return 1st, 2nd, 3rd, 4th, ..., 11th, 12th, 13th, ..., 21st, 92nd."""
    if number % 100 in (11, 12, 13):
        return f"{number}th"
    return f"{number}{ {1: 'st', 2: 'nd', 3: 'rd'}.get(number % 10, 'th') }"


def write_angle_table(handle, name, rows, attributes):
    """Write an angle table, one dataset per column."""
    group = handle.create_group(name)
    for column, (key, meaning, units) in enumerate(COLUMNS):
        put(group, key, rows[:, column], meaning, units)
    group.attrs["length_m"] = LENGTH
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
            f"Table 3{'a' if plane == 'xz' else 'b'}. zxx-only (gamma = chi_zxx), "
            f"x-polarised pump, plane of incidence {plane}, no rectified field, "
            f"L = {LENGTH * 1e6:g} um",
            rows,
        )
        tables[plane] = rows
    return tables


BBO_CAPTION = (
    "a negative uniaxial crystal with BBO-like birefringence (indices quoted from "
    "memory, unchecked; not BBO), optic axis 50 deg from z in xz, ordinary (y) pump, "
    f"one random Kleinman tensor (seed {BBO_SEED}) with max |chi_ijk| = gamma, wave "
    "normal tilted in xz away from the axis"
)


def table_angles_bbo(handle, gamma):
    """Table 4: the BBO-like tilted uniaxial crystal, one random Kleinman tensor."""
    cases = [(a, bbo(gamma, a)) for a in ANGLES]
    rows = angle_rows(cases, gamma)
    write_angle_table(
        handle,
        "table4_bbo_like_angles",
        rows,
        {
            "caption": BBO_CAPTION,
            "gamma_max_abs_chi": gamma,
            "axis_angle_deg": math.degrees(BBO_AXIS_ANGLE),
            "indices_w": BBO_INDEX_1,
            "indices_2w": BBO_INDEX_2,
            "tensor_seed": BBO_SEED,
        },
    )
    print_angle_table(f"Table 4. {BBO_CAPTION}, L = {LENGTH * 1e6:g} um", rows)
    return rows


def table_lengths(handle, gamma):
    """Table 5: the slab length scan; the per-mm figures rest on linearity in L."""
    cases = (
        ("BBO-like, 0 deg", bbo(gamma, 0.0)),
        ("BBO-like, 20 deg", bbo(gamma, ANGLES[-1])),
        ("zxx xz, 20 deg", zxx_case(gamma, ANGLES[-1], "xz")),
    )
    group = handle.create_group("table5_length_scan")
    print(f"\nTable 5. Length scan; rates in {UNIT}")
    header = (
        "case",
        "L (um)",
        "dk_0 L",
        "dk_1 L",
        "slab",
        "forward",
        "omitted",
        "long+back",
        "fwd asym",
        "omit/asym",
        "fwd/asym",
    )
    print(f"  {header[0]:<18}" + "".join(f"{h:>11}" for h in header[1:]))
    rows = []
    for index, (name, case) in enumerate(cases):
        for length, n_z in LENGTHS:
            amplitude = amplitude_for(case, length=length)
            slab = slab_phase(case, amplitude, length=length, n_z=n_z) / length
            forward = forward_phase(case, amplitude, length=length) / length
            rates = local_rates(case, amplitude)
            values = [
                per_unit(v, amplitude, gamma, is_phase=False)
                for v in (
                    slab,
                    forward,
                    slab - forward,
                    rates["longitudinal"] + rates["backward"],
                    rates["forward_asymptotic"],
                )
            ]
            dk = rates["forward_branch_mismatch"]
            rows.append(
                (
                    index,
                    length,
                    dk[0] * length,
                    dk[1] * length,
                    *values,
                    values[2] / values[4],
                    values[1] / values[4],
                )
            )
            print(
                f"  {name:<18}{length * 1e6:>11.2f}{dk[0] * length:>11.3g}"
                f"{dk[1] * length:>11.3g}"
                + "".join(f"{v:>11.3e}" for v in values)
                + f"{values[2] / values[4]:>11.3f}{values[1] / values[4]:>11.3f}"
            )
    rows = np.array(rows)
    columns = (
        ("case", "index into the case attribute", "-"),
        ("length", "slab length", "m"),
        ("dk_0_L", "mismatch times L, harmonic branch 0", "rad"),
        ("dk_1_L", "mismatch times L, harmonic branch 1", "rad"),
        ("slab", "slab reference", UNIT),
        ("forward", "forward model over L", UNIT),
        ("omitted", "slab - forward", UNIT),
        ("local_omitted", "longitudinal + backward, local formulas", UNIT),
        ("forward_asymptotic", "forward cascade, large |dk| L limit", UNIT),
        ("omitted_over_asymptotic", "omitted / forward_asymptotic", "-"),
        ("forward_over_asymptotic", "forward / forward_asymptotic", "-"),
    )
    for column, (key, meaning, units) in enumerate(columns):
        put(group, key, rows[:, column], meaning, units)
    group.attrs["cases"] = json.dumps([name for name, _ in cases])
    group.attrs["caption"] = BBO_CAPTION


def table_seeds(handle, gamma):
    """Table 6: random Kleinman tensors in the BBO-like geometry at 0 deg.

    Local formulas only (the closure of Tables 3 and 4 validates them): the omitted
    rate (longitudinal + backward) and its ratio to the long-crystal forward cascade.
    """
    ratios, omitted, cascade = [], [], []
    amplitude = 1e9  # the rates are proportional to |a|^2; per_unit removes it
    for seed in range(SEEDS):
        rates = local_rates(bbo(gamma, 0.0, seed), amplitude)
        lost = rates["longitudinal"] + rates["backward"]
        omitted.append(per_unit(lost, amplitude, gamma, is_phase=False))
        cascade.append(
            per_unit(rates["forward_asymptotic"], amplitude, gamma, is_phase=False)
        )
        ratios.append(abs(lost / rates["forward_asymptotic"]))
    ratios, omitted = np.array(ratios), np.abs(np.array(omitted))
    own = local_rates(bbo(gamma, 0.0), amplitude)
    own_ratio = abs((own["longitudinal"] + own["backward"]) / own["forward_asymptotic"])
    rank = float(np.mean(ratios < own_ratio) * 100)
    group = handle.create_group("table6_seed_scan")
    put(group, "seed", np.arange(SEEDS), "numpy default_rng seed of the tensor", "-")
    put(group, "ratio", ratios, "|omitted / long-crystal forward cascade|, 0 deg", "-")
    put(group, "omitted", omitted, "|longitudinal + backward|, 0 deg", UNIT)
    put(group, "forward_asymptotic", cascade, "long-crystal forward cascade", UNIT)
    group.attrs["caption"] = BBO_CAPTION.replace(
        f"one random Kleinman tensor (seed {BBO_SEED})", "random Kleinman tensors"
    )
    group.attrs["script_seed_ratio"] = own_ratio
    group.attrs["script_seed_percentile"] = rank
    quartiles = np.percentile(ratios, [5, 25, 50, 75, 95])
    absolute = np.percentile(omitted, [5, 25, 50, 75, 95])
    print(
        f"\nTable 6. {SEEDS} random Kleinman tensors (seeds 0-{SEEDS - 1}), "
        "BBO-like geometry, 0 deg, local formulas"
    )
    print(
        f"  {'':<34}{'5%':>10}{'25%':>10}{'median':>10}{'75%':>10}{'95%':>10}"
        f"{'max':>10}"
    )
    print(
        f"  {'|omitted / fwd asym|':<34}"
        + "".join(f"{v:>10.3g}" for v in quartiles)
        + f"{ratios.max():>10.3g}"
    )
    print(
        f"  {'|omitted| (' + 'rad/mm/(GW/cm2)/(pm/V)2)':<34}"
        + "".join(f"{v:>10.3g}" for v in absolute)
        + f"{omitted.max():>10.3g}"
    )
    print(
        f"  fraction with |omitted| > |fwd asym|: {np.mean(ratios > 1):.3f}; "
        f"script's seed: ratio {own_ratio:.3f}, at the {ordinal(round(rank))} "
        "percentile"
    )
    return absolute[2], omitted.max()


def table_absolute(handle, summary):
    """Table 7: the omitted phase per mm at 10 and 100 GW/cm^2, chi(2) or d 1 pm/V."""
    group = handle.create_group("table7_absolute")
    print(
        "\nTable 7. Omitted phase |slab - forward| per mm (scales as gamma^2 I L); "
        "I = axial flux inside the crystal"
    )
    print(
        f"  {'case':<44}{'chi(2)=1 pm/V':>14}{'':>14}{'d=1 pm/V':>14}{'':>14}\n"
        f"  {'':<44}{'10 GW/cm^2':>14}{'100 GW/cm^2':>14}{'10 GW/cm^2':>14}"
        f"{'100 GW/cm^2':>14}"
    )
    names, values = [], []
    for name, signed in summary:
        per = abs(signed)
        row = (per * 10.0, per * 100.0, 4 * per * 10.0, 4 * per * 100.0)
        names.append(name)
        values.append(row)
        print(f"  {name:<44}" + "".join(f"{v:>14.3e}" for v in row))
    values = np.array(values)
    put(group, "case", names, "case and angle range", "-")
    for column, (key, meaning) in enumerate(
        (
            ("chi_1pm_10GW", "chi(2) = gamma = 1 pm/V, 10 GW/cm^2"),
            ("chi_1pm_100GW", "chi(2) = gamma = 1 pm/V, 100 GW/cm^2"),
            ("d_1pm_10GW", "d = 1 pm/V (chi(2) = 2 pm/V), 10 GW/cm^2"),
            ("d_1pm_100GW", "d = 1 pm/V (chi(2) = 2 pm/V), 100 GW/cm^2"),
        )
    ):
        put(
            group,
            key,
            values[:, column],
            f"largest |omitted| phase per mm over the case, {meaning}",
            "rad/mm",
        )
    group.attrs["intensity"] = "axial flux inside the crystal, no Fresnel factor"


def main():
    parser = argparse.ArgumentParser(
        description="the phase the forward model omits, against the slab"
    )
    parser.add_argument("output", help="directory for the HDF5 file")
    arguments = parser.parse_args()
    gamma = 4.0 * PM_PER_V
    parameters = {
        "length_m": LENGTH,
        "length_scan_m": [length for length, _ in LENGTHS],
        "tolerance": TOLERANCE,
        "n_z": N_Z,
        "target_phase_rad": TARGET_PHASE,
        "separation_margin": SEPARATION_MARGIN,
        "angles_deg": np.degrees(ANGLES).tolist(),
        "gamma_m_per_V": gamma,
        "gamma_is": "chi(2) = 2 d",
        "intensity_is": "axial flux inside the crystal, no Fresnel factor",
        "zxx_eps_1": np.diag(ZXX_EPS_1).tolist(),
        "zxx_eps_2": np.diag(ZXX_EPS_2).tolist(),
        "zxx_static_eps_zz": ZXX_STATIC,
        "zxx_wavelength_m": 1e-6,
        "bbo_wavelength_m": 800e-9,
        "bbo_indices_w": BBO_INDEX_1,
        "bbo_indices_2w": BBO_INDEX_2,
        "bbo_indices_source": "quoted from memory, unchecked; not BBO",
        "bbo_axis_angle_deg": math.degrees(BBO_AXIS_ANGLE),
        "bbo_tensor_seed": BBO_SEED,
        "seed_scan": SEEDS,
    }
    started = time.perf_counter()
    with new_file(arguments.output, "longitudinal_feedback", parameters) as handle:
        rectified = table_closed_form(handle, gamma)
        table_scaling(handle, gamma)
        zxx_rows = table_angles_zxx(handle, gamma)
        bbo_rows = table_angles_bbo(handle, gamma)
        table_lengths(handle, gamma)
        median, largest = table_seeds(handle, gamma)
        summary = [
            (f"zxx (chi_zxx), 0-20 deg, {plane} plane", np.max(np.abs(rows[:, 4])))
            for plane, rows in zxx_rows.items()
        ]
        summary.append(("zxx, q = 0, with rectified (eps_zz(0) = 4)", rectified))
        summary.append(
            (f"BBO-like, seed {BBO_SEED}, 0-20 deg", np.max(np.abs(bbo_rows[:, 4])))
        )
        summary.append((f"BBO-like, {SEEDS} seeds, 0 deg: median", median))
        summary.append((f"BBO-like, {SEEDS} seeds, 0 deg: largest", largest))
        table_absolute(handle, summary)
        handle.attrs["runtime_s"] = time.perf_counter() - started
    print(f"\n{time.perf_counter() - started:.0f} s")


if __name__ == "__main__":
    main()
