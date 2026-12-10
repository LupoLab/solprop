# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Measure the error of an incommensurate carrier on the envelope route (SEP 8 4.9, Q4).

On an envelope grid the carrier factors ``exp(+-i w0 t)`` are periodic on the window
``T`` only if ``w0`` is a multiple of ``2 pi / T``. The existing envelope route with
the third-harmonic Kerr term multiplies the cubic by ``exp(2 i w0 t)``
(:func:`solprop.nonlinear.responses.thg_carrier`) and does not make ``w0``
commensurate. This runs one pulse through a gas-filled capillary (mode-averaged, the
simplest geometry with the term) on three grids that differ only in ``w0``:

- ``given``: ``w0`` of an 800 nm reference wavelength, as the grid gives it;
- ``on``: ``w0`` moved to the nearest multiple of ``2 pi / T``;
- ``quarter``: ``w0 T / 2 pi`` a quarter past an integer, where
  ``exp(2 i w0 T) = -1``, the largest jump of the third-harmonic carrier.

The pulse (800 nm, 30 fs, 50 uJ), the guide, the Kerr coefficient, the frame and the
step schedule are the same objects in every run; the time samples are identical. The
windows are chosen so that the input field at the window's edge is about 1e-3, 1e-6
and 1e-12 of its peak. Each run is repeated with the Kerr term off, which leaves only
the linear representation of the pulse on the two lattices.

The comparison is made where both runs are defined: the analytic field
``A(t) exp(+i w0 t)`` (the internal convention, as ``thg_carrier`` states) on the
common time samples, after a smooth band filter applied on each run's own grid
(third harmonic: ``|w - 3 w_p| < 0.4 w_p``; fundamental: ``|w - w_p| < 0.4 w_p``).
Its spectrum is then summed directly at the ``on`` run's frequencies in the band.
Reported: the largest difference against the ``on`` run, relative to the ``on``
run's largest value in the band, in time and in spectrum, beside the predicted sizes
``r |1 - e^{-i w0 T}|`` (linear), ``r^2 |1 - e^{-i w0 T}|`` (SEP 8 4.9, for a
quadratic product) and ``r^3 |1 - e^{2 i w0 T}|`` (the third-harmonic term), with
``r`` the measured edge-to-peak ratio of the field.

What the existing route needed, through its public interface only: an explicit
``dt`` (else ``dt`` follows ``w0`` and ``T`` changes), ``collar_fraction=0`` and no
absorber (else the edge is held at zero), an explicit :class:`~solprop.linear.Frame`
(else ``beta_1`` follows ``w0`` and shifts the output in time), and the Kerr
response built once at the 800 nm carrier (the material selection refuses a pulse
wavelength that differs from the grid's reference).

Run from the repository root::

    uv run --no-sync python -m benchmarks.sep0008_phase0.carrier_lattice OUTPUT_DIR

It writes ``carrier_lattice-<UTC time>.h5`` into OUTPUT_DIR: per window and run,
the input and output spectra, the grid's frequency and time axes and ``w0``, and the
table. About a minute. Written by Claude (Opus 5.5) for SEP 8 Phase 0, Task 12.
"""

import argparse
import math
import time

import numpy as np

from benchmarks.sep0008_phase0.record import new_file, put
from solprop import fourier
from solprop.constants import C
from solprop.driver import Simulation
from solprop.grid import EnvelopeGrid
from solprop.linear import Frame
from solprop.pulses import GaussianPulse
from solprop.stepper import FixedSchedule

WAVELENGTH = 800e-9
OMEGA_P = 2 * math.pi * C / WAVELENGTH
FWHM = 30e-15
"""Intensity FWHM of the Gaussian pulse, s."""
ENERGY = 50e-6
RADIUS = 75e-6
LENGTH = 0.05
GAS, PRESSURE = "Ar", 1.0
LIMITS = (150e-9, 3e-6)
DT = 0.09e-15
"""Fine sample spacing, s, below what the band asks for at any of the carriers."""
STEPS = 200
EDGE_RATIOS = (1e-3, 1e-6, 1e-12)
BANDS = {"third": 3.0, "fundamental": 1.0}
"""Band centres in units of the pulse's carrier; half-width 0.4 of it."""
FRAME = Frame(omega0=OMEGA_P, subtract_beta0=False)
"""One frame for every run: beta_1 of the mode at the pulse's carrier, the delay
measured from zero frequency, as the third-harmonic envelope route asks."""


def window_for(edge_ratio):
    """Return the window T at whose edges a Gaussian field is `edge_ratio` of peak."""
    # |E| = exp(-2 ln 2 t^2 / FWHM^2) for an intensity FWHM.
    return 2 * FWHM * math.sqrt(math.log(1 / edge_ratio) / (2 * math.log(2)))


def build_grid(wavelength, window, dt):
    """Return an envelope grid with third-harmonic room and no temporal collar."""
    return EnvelopeGrid.from_limits(
        LENGTH,
        wavelength,
        LIMITS,
        window,
        dt=dt,
        thg=True,
        collar_fraction=0.0,
    )


def grids_for(window):
    """Return the given, on-lattice and quarter grids of one window, all of length T."""
    first = build_grid(WAVELENGTH, window, DT)
    # Shrink dt so that n_to dt is the window exactly; the size stays the same.
    dt = window / first.n_to * (1 + 1e-12)
    given = build_grid(WAVELENGTH, window, dt)
    period = given.n_to * given.dt_fine
    lattice = 2 * math.pi / period
    whole = round(given.omega0 / lattice)
    grids = {"given": given}
    for name, multiple in (("on", whole), ("quarter", whole + 0.25)):
        grids[name] = build_grid(2 * math.pi * C / (multiple * lattice), window, dt)
    for name, grid in grids.items():
        if grid.n_to != given.n_to or not np.array_equal(grid.t, given.t):
            msg = f"the {name} grid has other time samples: {grid.n_to}, {given.n_to}"
            raise RuntimeError(msg)
    return grids, period


def base_simulation(grid):
    """Return the capillary run whose modes, response and settings are reused."""
    return Simulation.from_capillary(
        RADIUS,
        LENGTH,
        GAS,
        PRESSURE,
        wavelength=WAVELENGTH,
        grid=grid,
        envelope=True,
        fwhm=FWHM,
        energy=ENERGY,
        mode_average=True,
        kerr=True,
        thg=True,
        plasma=False,
        raman=False,
        noise=None,
        absorber=False,
        boundary_check=None,
        n_save=2,
        schedule=FixedSchedule(np.full(STEPS, LENGTH / STEPS)),
    )


def run(grid, base, responses):
    """Run the pulse on `grid` with the base's guide and settings."""
    simulation = Simulation(
        grid,
        base.modes,
        responses,
        GaussianPulse(wavelength=WAVELENGTH, fwhm=FWHM, energy=ENERGY),
        settings=base.settings,
        profiles=base.profiles,
        frame=FRAME,
    )
    output = simulation.run(progress="none")
    return np.asarray(output["field"])[:, 0, 0, :]  # (plane, frequency)


def analytic(spectrum, grid):
    """Return the analytic field A(t) exp(+i w0 t) on the ascending axis grid.t."""
    envelope = np.fft.fftshift(fourier.inverse(spectrum, kind="envelope"), axes=-1)
    return envelope * np.exp(1j * grid.omega0 * grid.t)


def band_filter(omega, centre):
    """Return a smooth super-Gaussian window about `centre` w_p, half-width 0.4 w_p."""
    return np.exp(-(((omega - centre * OMEGA_P) / (0.4 * OMEGA_P)) ** 8))


def direct_spectrum(field, t, omega):
    """Return sum_n field(t_n) exp(-i omega t_n) at each omega (any frequencies)."""
    return np.exp(-1j * omega[:, None] * t[None, :]) @ field


def edge_ratio(field):
    """Return the larger edge sample of |field| over its peak."""
    magnitude = np.abs(field)
    return max(magnitude[0], magnitude[-1]) / magnitude.max()


def compare(spectra, grids, centre, plane):
    """Return, per run, the time and spectral differences from the on run in a band."""
    reference_grid = grids["on"]
    t = reference_grid.t
    fields = {
        name: analytic(
            spectra[name][plane] * band_filter(grids[name].omega, centre), grids[name]
        )
        for name in spectra
    }
    inside = band_filter(reference_grid.omega, centre) > 0.5
    omega = reference_grid.omega[inside]
    sums = {name: direct_spectrum(field, t, omega) for name, field in fields.items()}
    # Check the transform: on the on run's own lattice the direct sum must give its
    # spectrum back up to one constant factor.
    own = spectra["on"][plane][inside] * band_filter(omega, centre)
    factor = sums["on"][np.argmax(np.abs(own))] / own[np.argmax(np.abs(own))]
    check = np.max(np.abs(sums["on"] - factor * own)) / np.max(np.abs(sums["on"]))
    result = {}
    for name in spectra:
        result[name] = (
            np.max(np.abs(fields[name] - fields["on"])) / np.max(np.abs(fields["on"])),
            np.max(np.abs(sums[name] - sums["on"])) / np.max(np.abs(sums["on"])),
        )
    return result, check


def main():
    parser = argparse.ArgumentParser(description="incommensurate carrier error")
    parser.add_argument("output", help="directory for the HDF5 file")
    arguments = parser.parse_args()
    parameters = {
        "wavelength_m": WAVELENGTH,
        "fwhm_s": FWHM,
        "energy_J": ENERGY,
        "radius_m": RADIUS,
        "length_m": LENGTH,
        "gas": GAS,
        "pressure_bar": PRESSURE,
        "wavelength_limits_m": LIMITS,
        "dt_request_s": DT,
        "fixed_steps": STEPS,
        "edge_ratios": EDGE_RATIOS,
        "bands_in_units_of_carrier": BANDS,
        "band_half_width": 0.4,
        "mode_average": True,
        "plasma": False,
        "raman": False,
        "noise": None,
        "absorber": False,
        "collar_fraction": 0.0,
        "frame": "Frame(omega0=2 pi c / 800 nm, subtract_beta0=False)",
    }
    started = time.perf_counter()
    rows = []
    with new_file(arguments.output, "carrier_lattice", parameters) as handle:
        for target in EDGE_RATIOS:
            window = window_for(target)
            grids, period = grids_for(window)
            group = handle.create_group(f"edge_{target:.0e}")
            group.attrs["window_s"] = period
            group.attrs["n_t"] = grids["given"].n_t
            group.attrs["n_to"] = grids["given"].n_to
            put(group, "t", grids["given"].t, "coarse time samples, all runs", "s")
            base = base_simulation(grids["given"])
            for kerr in (True, False):
                responses = base.responses if kerr else ()
                spectra = {
                    name: run(grid, base, responses) for name, grid in grids.items()
                }
                label = "kerr" if kerr else "linear"
                for name, grid in grids.items():
                    sub = group.create_group(f"{label}/{name}")
                    sub.attrs["omega0"] = grid.omega0
                    sub.attrs["omega0_T_over_2pi"] = (
                        grid.omega0 * period / (2 * math.pi)
                    )
                    put(
                        sub,
                        "omega",
                        grid.omega,
                        "angular frequency axis, FFT order",
                        "rad/s",
                    )
                    put(
                        sub,
                        "spectrum",
                        spectra[name],
                        "saved spectra at z = 0 and z = L, internal convention",
                        "sqrt(W) per bin (true-power amplitude)",
                    )
                input_edge = edge_ratio(analytic(spectra["on"][0], grids["on"]))
                output_edge = edge_ratio(analytic(spectra["on"][1], grids["on"]))
                bands = {
                    band: compare(spectra, grids, centre, plane=1)
                    for band, centre in BANDS.items()
                }
                start = compare(spectra, grids, BANDS["fundamental"], plane=0)
                for name in ("given", "quarter"):
                    phase = grids[name].omega0 * period
                    jump = abs(1 - np.exp(-1j * phase))
                    jump_third = abs(1 - np.exp(2j * phase))
                    rows.append(
                        (
                            target,
                            label,
                            name,
                            grids[name].omega0 * period / (2 * math.pi) % 1,
                            input_edge,
                            output_edge,
                            output_edge * jump,
                            output_edge**2 * jump,
                            output_edge**3 * jump_third,
                            start[0][name][0],
                            bands["fundamental"][0][name][0],
                            bands["fundamental"][0][name][1],
                            bands["third"][0][name][0],
                            bands["third"][0][name][1],
                            max(bands["third"][1], bands["fundamental"][1]),
                        )
                    )
        table = handle.create_group("table")
        columns = (
            ("edge_target", "target edge-to-peak field ratio", "-"),
            ("response", "kerr (with third harmonic) or linear", "-"),
            ("carrier", "given or quarter, each against the on-lattice run", "-"),
            ("fraction", "fractional part of w0 T / 2 pi", "-"),
            ("edge_in", "measured |E(edge)| / max |E|, input", "-"),
            ("edge_out", "measured |E(edge)| / max |E|, output", "-"),
            ("predicted_linear", "r |1 - exp(-i w0 T)|, r = edge_out", "-"),
            ("predicted_sep", "r^2 |1 - exp(-i w0 T)| (SEP 8 4.9)", "-"),
            ("predicted_third", "r^3 |1 - exp(2 i w0 T)|", "-"),
            (
                "input_fundamental_time",
                "input, fundamental band, max |dE| / max |E|",
                "-",
            ),
            ("fundamental_time", "output, fundamental band, time domain", "-"),
            ("fundamental_spectrum", "output, fundamental band, spectrum", "-"),
            (
                "third_time",
                "output, third-harmonic band, time domain (meaningless "
                "for linear: no harmonic is generated)",
                "-",
            ),
            ("third_spectrum", "output, third-harmonic band, spectrum (idem)", "-"),
            ("transform_check", "direct sum against the on run's own spectrum", "-"),
        )
        for index, (key, meaning, units) in enumerate(columns):
            put(table, key, [row[index] for row in rows], meaning, units)
        handle.attrs["runtime_s"] = time.perf_counter() - started

    print("\nIncommensurate carrier: largest difference from the on-lattice run,")
    print("relative to the on run's largest value in the band (output at z = L)")
    header = (
        "edge",
        "resp.",
        "carrier",
        "frac",
        "r_in",
        "r_out",
        "r|1-e|",
        "r2|1-e|",
        "r3|1-e2|",
        "in fund",
        "fund t",
        "fund w",
        "3rd t",
        "3rd w",
        "check",
    )
    print("".join(f"{h:>10}" for h in header))
    for row in rows:
        values = [f"{value:>10.2e}" for value in row[4:]]
        if row[1] == "linear":  # no third harmonic is generated: nothing to compare
            values[8:10] = [f"{'n/a':>10}"] * 2
        print(
            f"{row[0]:>10.0e}{row[1]:>10}{row[2]:>10}{row[3]:>10.3f}" + "".join(values)
        )
    print("columns 'r|1-e|' etc.: r = output edge ratio, e = exp(-i w0 T) and")
    print("e2 = exp(2 i w0 T); third-harmonic columns are n/a without the Kerr term.")
    print(f"\n{time.perf_counter() - started:.0f} s")


if __name__ == "__main__":
    main()
