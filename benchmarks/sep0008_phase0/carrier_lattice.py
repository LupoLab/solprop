# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Measure what the grid's carrier w0 costs on the envelope route (SEP 8 4.9, Q4).

On an envelope grid the carrier factors ``exp(+-i w0 t)`` are periodic on the window
``T`` only if ``w0`` is a multiple of ``2 pi / T``. The existing envelope route with
the third-harmonic Kerr term multiplies the cubic by ``exp(2 i w0 t)``
(:func:`solprop.nonlinear.responses.thg_carrier`) and does not make ``w0``
commensurate. This runs one pulse through a gas-filled capillary (mode-averaged, the
simplest geometry with the term) on grids that differ only in ``w0``:

- ``given``: ``w0`` of an 800 nm reference wavelength, which is also the pulse's
  carrier ``w_p``, as the grid gives it;
- ``on``: ``w0`` moved to the nearest multiple of ``2 pi / T``;
- ``quarter``: ``w0 T / 2 pi`` a quarter past an integer, where
  ``exp(2 i w0 T) = -1``, the largest jump of the third-harmonic carrier.

Each is also run on a **wide reference**: the same ``w0`` and ``dt`` on a window twice
as long without collar, whose time samples contain the narrow window's, and whose edge
field is negligible (the pulse is Gaussian). Every run is repeated with the Kerr term
off (``linear``). Two configurations of the narrow window:

- ``bare``: no temporal collar and no absorber, so the field at the window's edge is
  about 1e-3, 1e-6 or 1e-12 of its peak (three windows);
- ``collar``: the grid's default collar (outside the requested window) and the route's
  default absorber, for the same three requested windows.

The pulse (800 nm, 30 fs, 50 uJ), the guide, the Kerr response, the frame and the step
schedule are the same objects in every run. Fields are compared as the analytic field
``A(t) exp(+i w0 t)`` (the internal convention, as ``thg_carrier`` states), after a
smooth band filter applied on each run's own grid (third harmonic:
``|w - 3 w_p| < 0.4 w_p``; fundamental: ``|w - w_p| < 0.4 w_p``), on the common time
samples of the requested window (the whole window when there is no collar; the
collar is absorbing by design, so it is left out of the comparison). Reported:

- the error of each narrow run against the wide run with the same ``w0``, in time and
  in spectrum (summed directly at the ``on`` grid's frequencies in the band), relative
  to the peak of the Kerr wide run in that band; the spread of the wide runs among
  themselves is the floor of the comparison;
- the absolute differences ``given - on`` and ``quarter - on`` in each band, Kerr
  beside linear, input beside output;
- the predicted sizes ``r |1 - exp(i (w_p - w0) T)|`` (the wrap of the pulse's own
  envelope, whose carrier is ``w_p - w0`` from the grid's; not applicable with a
  collar, whose absorber sets the field at the grid's edge), ``r^2 |1 - exp(-i w0 T)|``
  (one reading of SEP 8 4.9's expression, relative to the peak product) and
  ``r^3 |1 - exp(2 i w0 T)|`` (the jump of the third-harmonic term), with ``r`` the
  wide reference's field at the narrow window's edge over its peak.

What the existing route needed, through its public interface only: an explicit
``dt`` (else ``dt`` follows ``w0`` and ``T`` changes), ``collar_fraction=0`` and no
absorber for the bare windows, an explicit :class:`~solprop.linear.Frame` (else
``beta_1`` follows ``w0`` and shifts the output in time), each grid's own absorber
(:func:`~solprop.boundaries.no_absorber` or
:func:`~solprop.driver.settings.default_collar`), and the Kerr response built once
at the 800 nm carrier (the material selection refuses a pulse wavelength that differs
from the grid's reference).

Run from the repository root::

    uv run --no-sync python -m benchmarks.sep0008_phase0.carrier_lattice OUTPUT_DIR

It writes ``carrier_lattice-<UTC time>.h5`` into OUTPUT_DIR: per configuration, window
and run, the input and output spectra, the grid's frequency axis and ``w0``, and the
tables. About ten seconds. Written by Claude (Opus 5.5) for SEP 8 Phase 0.
"""

import argparse
import dataclasses
import math
import time

import numpy as np

from benchmarks.sep0008_phase0.record import new_file, put
from solprop import fourier
from solprop.boundaries import no_absorber
from solprop.constants import C
from solprop.driver import Simulation
from solprop.driver.settings import default_collar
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
STEPS = {"bare": 200, "collar": 2500}
"""Fixed steps per configuration. The default collar's absorber is stable in the
route's explicit scheme only below about 3.5e-5 m per step (the route refuses 2.5e-4
m), so the collar configuration, its wide references included, takes 2e-5 m."""
EDGE_RATIOS = (1e-3, 1e-6, 1e-12)
BANDS = {"third": 3.0, "fundamental": 1.0}
"""Band centres in units of the pulse's carrier; half-width 0.4 of it."""
CARRIERS = ("given", "on", "quarter")
CONFIGURATIONS = ("bare", "collar")
FRAME = Frame(omega0=OMEGA_P, subtract_beta0=False)
"""One frame for every run: beta_1 of the mode at the pulse's carrier, the delay
measured from zero frequency, as the third-harmonic envelope route asks."""
FIELD_UNITS = "sqrt(W) (time-domain true-power amplitude)"


def window_for(edge_ratio):
    """Return the window T at whose edges a Gaussian field is `edge_ratio` of peak."""
    # |E| = exp(-2 ln 2 t^2 / FWHM^2) for an intensity FWHM.
    return 2 * FWHM * math.sqrt(math.log(1 / edge_ratio) / (2 * math.log(2)))


def build_grid(wavelength, window, dt, *, collar):
    """Return an envelope grid with third-harmonic room, with or without collar."""
    if collar:
        return EnvelopeGrid.from_limits(
            LENGTH, wavelength, LIMITS, window, dt=dt, thg=True
        )
    return EnvelopeGrid.from_limits(
        LENGTH, wavelength, LIMITS, window, dt=dt, thg=True, collar_fraction=0.0
    )


def grids_for(window, *, collar):
    """Return the narrow and wide grids of the three carriers, and the period T."""
    first = build_grid(WAVELENGTH, window, DT, collar=False)
    # Shrink dt so that n_to dt is the requested window exactly (same size).
    dt = window / first.n_to * (1 + 1e-12)
    given = build_grid(WAVELENGTH, window, dt, collar=collar)
    period = given.n_to * given.dt_fine
    lattice = 2 * math.pi / period
    whole = round(given.omega0 / lattice)
    wavelengths = {
        "given": WAVELENGTH,
        "on": 2 * math.pi * C / (whole * lattice),
        "quarter": 2 * math.pi * C / ((whole + 0.25) * lattice),
    }
    narrow = {
        name: build_grid(wavelength, window, dt, collar=collar)
        for name, wavelength in wavelengths.items()
    }
    # Twice the realised period, no collar: n_to doubles, so the samples nest.
    wide = {
        name: build_grid(wavelength, 2 * period * (1 - 1e-12), dt, collar=False)
        for name, wavelength in wavelengths.items()
    }
    t = given.t
    start = int(np.searchsorted(wide["given"].t, t[0] - 0.5 * given.dt))
    nested = slice(start, start + t.size)
    for name in CARRIERS:
        if narrow[name].n_to != given.n_to or not np.array_equal(narrow[name].t, t):
            msg = f"the {name} grid has other time samples"
            raise RuntimeError(msg)
        offset = np.max(np.abs(wide[name].t[nested] - t))
        if wide[name].n_to != 2 * given.n_to or offset > 1e-6 * given.dt:
            msg = f"the wide {name} grid does not nest: {wide[name].n_to}, {offset}"
            raise RuntimeError(msg)
    return narrow, wide, nested, period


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
        schedule=FixedSchedule(np.full(STEPS["bare"], LENGTH / STEPS["bare"])),
    )


def run(grid, base, responses, *, collar, steps):
    """Run the pulse on `grid` with the base's guide, `steps` fixed steps and its own
    absorber (the default collar's or none)."""
    absorber = default_collar(grid) if collar else no_absorber(grid)
    settings = dataclasses.replace(
        base.settings,
        absorber=absorber,
        schedule=FixedSchedule(np.full(steps, LENGTH / steps)),
    )
    simulation = Simulation(
        grid,
        base.modes,
        responses,
        GaussianPulse(wavelength=WAVELENGTH, fwhm=FWHM, energy=ENERGY),
        settings=settings,
        profiles=base.profiles,
        frame=FRAME,
    )
    output = simulation.run(progress="none")
    return np.asarray(output["field"])[:, 0, 0, :]  # (plane, frequency)


def analytic(spectrum, grid):
    """Return the analytic field A(t) exp(+i w0 t) on the ascending axis grid.t."""
    envelope = np.fft.fftshift(fourier.inverse(spectrum, kind="envelope"), axes=-1)
    return envelope * np.exp(1j * grid.omega0 * grid.t)


def band_field(spectrum, grid, centre):
    """Return the analytic field of one band: a super-Gaussian filter, own grid."""
    window = np.exp(-(((grid.omega - centre * OMEGA_P) / (0.4 * OMEGA_P)) ** 8))
    return analytic(spectrum * window, grid)


def direct_spectrum(field, t, omega):
    """Return sum_n field(t_n) exp(-i omega t_n) at each omega (any frequencies)."""
    return np.exp(-1j * omega[:, None] * t[None, :]) @ field


def band_frequencies(grids, centre):
    """Return the on grid's frequencies within 0.3 w_p of a band centre."""
    omega = grids["narrow"]["on"].omega
    return omega[np.abs(omega - centre * OMEGA_P) < 0.3 * OMEGA_P]


def measure(narrow, wide, grids, nested, inside, peaks):  # noqa: PLR0917
    """Return the comparison numbers of one response, per band, plane and carrier."""
    t = grids["narrow"]["on"].t[inside]
    result = {}
    for band, centre in BANDS.items():
        frequencies = band_frequencies(grids, centre)
        for plane in (0, 1):
            fields, truths = {}, {}
            for name in CARRIERS:
                own = band_field(narrow[name][plane], grids["narrow"][name], centre)
                fields[name] = own[inside]
                true = band_field(wide[name][plane], grids["wide"][name], centre)
                truths[name] = true[nested][inside]
            peak, spectral_peak = peaks[band, plane]
            spread = max(
                np.max(np.abs(truths[name] - truths["given"])) for name in CARRIERS
            )
            for name in CARRIERS:
                error = direct_spectrum(fields[name] - truths[name], t, frequencies)
                result[band, plane, name] = {
                    "error_time": np.max(np.abs(fields[name] - truths[name])) / peak,
                    "error_spectrum": np.max(np.abs(error)) / spectral_peak,
                    "wide_spread": spread / peak,
                    "difference_from_on": np.max(np.abs(fields[name] - fields["on"])),
                }
    return result


def reference_peaks(wide, grids, nested, inside):
    """Return the Kerr wide run's peaks per band and plane, in time and spectrum."""
    t = grids["narrow"]["on"].t[inside]
    peaks = {}
    for band, centre in BANDS.items():
        frequencies = band_frequencies(grids, centre)
        for plane in (0, 1):
            field = band_field(wide["given"][plane], grids["wide"]["given"], centre)
            field = field[nested][inside]
            spectrum = direct_spectrum(field, t, frequencies)
            peaks[band, plane] = (np.max(np.abs(field)), np.max(np.abs(spectrum)))
    return peaks


def edge(field, nested, inside):
    """Return the field at the compared window's edges over its peak (wide run)."""
    magnitude = np.abs(field)
    compared = magnitude[nested][inside]
    return max(compared[0], compared[-1]) / magnitude.max()


def run_window(group, configuration, target):
    """Run every carrier and response on one window; return the table rows."""
    collar = configuration == "collar"
    window = window_for(target)
    narrow, wide, nested, period = grids_for(window, collar=collar)
    grids = {"narrow": narrow, "wide": wide}
    t = narrow["given"].t
    # The requested window: the collar, when there is one, lies outside it.
    inside = np.abs(t) <= 0.5 * window * (1 + 1e-9)
    group.attrs["requested_window_s"] = window
    group.attrs["realised_window_s"] = period
    group.attrs["n_t"] = narrow["given"].n_t
    group.attrs["n_to"] = narrow["given"].n_to
    put(group, "t", t, "coarse time samples, all narrow runs", "s")
    put(group, "inside", inside, "samples compared (requested window)", "-")
    base = base_simulation(narrow["given"])
    spectra = {}
    for label in ("kerr", "linear"):
        responses = base.responses if label == "kerr" else ()
        for width, grid_set in grids.items():
            for name in CARRIERS:
                spectrum = run(
                    grid_set[name],
                    base,
                    responses,
                    collar=collar and width == "narrow",
                    steps=STEPS[configuration],
                )
                spectra[label, width, name] = spectrum
                sub = group.create_group(f"{label}/{width}/{name}")
                sub.attrs["omega0"] = grid_set[name].omega0
                sub.attrs["omega0_T_over_2pi"] = (
                    grid_set[name].omega0 * period / (2 * math.pi)
                )
                put(
                    sub,
                    "omega",
                    grid_set[name].omega,
                    "angular frequency axis, FFT order",
                    "rad/s",
                )
                put(
                    sub,
                    "spectrum",
                    spectrum,
                    "saved spectra at z = 0 and z = L, internal convention",
                    "sqrt(W) per bin (true-power amplitude)",
                )
    kerr_wide = {n: spectra["kerr", "wide", n] for n in CARRIERS}
    peaks = reference_peaks(kerr_wide, grids, nested, inside)
    r_in = edge(analytic(kerr_wide["given"][0], wide["given"]), nested, inside)
    r_out = edge(analytic(kerr_wide["given"][1], wide["given"]), nested, inside)
    errors, differences = [], []
    for label in ("kerr", "linear"):
        numbers = measure(
            {n: spectra[label, "narrow", n] for n in CARRIERS},
            {n: spectra[label, "wide", n] for n in CARRIERS},
            grids,
            nested,
            inside,
            peaks,
        )
        for name in CARRIERS:
            phase = narrow[name].omega0 * period
            wrap = (OMEGA_P - narrow[name].omega0) * period
            # The envelope wraps at the grid's edge. Without a collar that is the
            # requested window's edge, where r is taken; with one, the absorber sets
            # the field there, which r does not measure: not applicable (NaN).
            predicted_wrap = math.nan if collar else r_out * abs(1 - np.exp(1j * wrap))
            errors.append(
                (
                    configuration,
                    target,
                    label,
                    name,
                    (phase / (2 * math.pi)) % 1,
                    (wrap / (2 * math.pi)) % 1,
                    r_in,
                    r_out,
                    predicted_wrap,
                    r_out**2 * abs(1 - np.exp(-1j * phase)),
                    r_out**3 * abs(1 - np.exp(2j * phase)),
                    numbers["fundamental", 1, name]["error_time"],
                    numbers["fundamental", 1, name]["error_spectrum"],
                    numbers["third", 1, name]["error_time"],
                    numbers["third", 1, name]["error_spectrum"],
                    numbers["third", 1, name]["wide_spread"],
                    numbers["fundamental", 0, name]["error_time"],
                )
            )
        for name in ("given", "quarter"):
            for band in BANDS:
                differences.append(
                    (
                        configuration,
                        target,
                        label,
                        name,
                        band,
                        numbers[band, 1, name]["difference_from_on"],
                        numbers[band, 0, name]["difference_from_on"],
                        peaks[band, 1][0],
                    )
                )
    return errors, differences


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
        "configurations": {
            "bare": "collar_fraction=0, no absorber",
            "collar": "default collar_fraction, default_collar(grid) absorber",
        },
        "compared": "requested window only (the collar is left out)",
        "wide_reference": "same w0 and dt, window 2 T, no collar, no absorber",
        "mode_average": True,
        "plasma": False,
        "raman": False,
        "noise": None,
        "frame": "Frame(omega0=2 pi c / 800 nm, subtract_beta0=False)",
    }
    started = time.perf_counter()
    errors, differences = [], []
    with new_file(arguments.output, "carrier_lattice", parameters) as handle:
        for configuration in CONFIGURATIONS:
            for target in EDGE_RATIOS:
                group = handle.create_group(f"{configuration}/edge_{target:.0e}")
                rows, more = run_window(group, configuration, target)
                errors += rows
                differences += more
        write_tables(handle, errors, differences)
        handle.attrs["runtime_s"] = time.perf_counter() - started
    print_tables(errors, differences)
    print(f"\n{time.perf_counter() - started:.0f} s")


ERROR_COLUMNS = (
    ("configuration", "bare (no collar, no absorber) or collar (defaults)", "-"),
    ("edge_target", "target edge-to-peak field ratio of the requested window", "-"),
    ("response", "kerr (with third harmonic) or linear (Kerr off)", "-"),
    ("carrier", "given, on or quarter", "-"),
    ("fraction", "fractional part of w0 T / 2 pi", "-"),
    ("pulse_fraction", "fractional part of (w_p - w0) T / 2 pi", "-"),
    ("edge_in", "wide reference |E| at the compared edge / peak, input", "-"),
    ("edge_out", "the same at the output, r", "-"),
    (
        "predicted_wrap",
        "r |1 - exp(i (w_p - w0) T)|: the pulse envelope's wrap; NaN (not "
        "applicable) for collar rows, where the absorber, not r, sets the field at "
        "the grid's edge",
        "-",
    ),
    (
        "predicted_sep",
        "r^2 |1 - exp(-i w0 T)|: one reading of SEP 8 4.9, relative to peak",
        "-",
    ),
    ("predicted_third", "r^3 |1 - exp(2 i w0 T)|: the third-harmonic term's jump", "-"),
    ("fundamental_time", "fundamental band, output, max |E - E_wide| / peak", "-"),
    ("fundamental_spectrum", "the same for the spectrum in the band", "-"),
    ("third_time", "third-harmonic band, output, max |E - E_wide| / Kerr peak", "-"),
    ("third_spectrum", "the same for the spectrum in the band", "-"),
    ("third_floor", "spread of the wide runs in the third band / Kerr peak", "-"),
    ("input_fundamental_time", "fundamental band, input, max |E - E_wide| / peak", "-"),
)
DIFFERENCE_COLUMNS = (
    ("configuration", "bare or collar", "-"),
    ("edge_target", "target edge-to-peak field ratio", "-"),
    ("response", "kerr or linear", "-"),
    ("carrier", "given or quarter, each minus the on run", "-"),
    ("band", "third or fundamental", "-"),
    ("output", "max |E_carrier - E_on| in the band at z = L", FIELD_UNITS),
    ("input", "the same at z = 0", FIELD_UNITS),
    ("kerr_peak", "peak of the Kerr wide run in the band at z = L", FIELD_UNITS),
)


def write_tables(handle, errors, differences):
    """Write both tables, one dataset per column."""
    for name, rows, columns in (
        ("table_error_against_wide", errors, ERROR_COLUMNS),
        ("table_difference_from_on", differences, DIFFERENCE_COLUMNS),
    ):
        group = handle.create_group(name)
        for index, (key, meaning, units) in enumerate(columns):
            put(group, key, [row[index] for row in rows], meaning, units)


def print_tables(errors, differences):
    """Print the error table and the absolute-difference table."""
    print("\nError of each narrow run against the wide reference with the same w0,")
    print("relative to the Kerr wide run's peak in the band (output at z = L unless")
    print("marked 'in'); 'floor' = spread of the wide runs; r = edge ratio at output;")
    print("'r2 (4.9)' is one reading of SEP 8 4.9, relative to the peak product;")
    print("'wrap pred' is n/a with a collar, whose absorber sets the edge field.")
    header = (
        "config",
        "edge",
        "resp.",
        "carrier",
        "frac",
        "p.frac",
        "r_out",
        "wrap pred",
        "r2 (4.9)",
        "r3 (3rd)",
        "fund t",
        "fund w",
        "3rd t",
        "3rd w",
        "floor 3rd",
        "in fund t",
    )
    print("".join(f"{h:>10}" for h in header))
    for row in errors:
        print(
            f"{row[0]:>10}{row[1]:>10.0e}{row[2]:>10}{row[3]:>10}{row[4]:>10.3f}"
            f"{row[5]:>10.3f}"
            + "".join(
                f"{'n/a':>10}" if math.isnan(v) else f"{v:>10.2e}" for v in row[7:]
            )
        )
    print("\nAbsolute differences from the on run, max |E_carrier - E_on| in the band,")
    print(f"{FIELD_UNITS}; Kerr beside linear, output (z = L) beside input (z = 0).")
    header = (
        "config",
        "edge",
        "carrier",
        "band",
        "kerr L",
        "linear L",
        "kerr 0",
        "linear 0",
        "Kerr peak L",
    )
    print("".join(f"{h:>12}" for h in header))
    table = {(r[0], r[1], r[2], r[3], r[4]): r for r in differences}
    for row in differences:
        if row[2] != "kerr":
            continue
        linear = table[row[0], row[1], "linear", row[3], row[4]]
        print(
            f"{row[0]:>12}{row[1]:>12.0e}{row[3]:>12}{row[4]:>12}"
            f"{row[5]:>12.3e}{linear[5]:>12.3e}{row[6]:>12.3e}{linear[6]:>12.3e}"
            f"{row[7]:>12.3e}"
        )


if __name__ == "__main__":
    main()
