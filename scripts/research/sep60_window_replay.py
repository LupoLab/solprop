# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""SEP 60 section 7.3: the reference check of the freed-electron continuation.

    python scripts/research/sep60_window_replay.py run OUT --model argon|hacc1|sae
        --intensity 1e14 [--windows 90,60,40,30] [--trange 300] [--taper 5] [--fake]
    python scripts/research/sep60_window_replay.py report OUT [OUT ...]

``run`` drives one atom (the on-axis row of a one-node rule) with a Gaussian pulse at
800 nm, 25 fs full width at half maximum of the intensity, through solprop's binding,
once per atomic window, each window with the continued source
(``continuation="escaped_electrons"``). Each call's source is formed by solprop's own
assembly (``solprop.backends.tdse_source``) twice: as a run would form it, and from
the same currents under ``continuation="none"`` (the held source). The Kerr policy is
``tdse_native`` for every model, so the gated quantity is the atom's own remainder
``J - j_1``. It needs an installed provider that returns the escaped norm, and takes
minutes to hours a case: the argon and coupled-channel helium presets take 2 to 10
minutes a call on 12 to 16 cores and 3 to 6 times that to prepare.

``report`` compares every shorter window with the longest one, with the term, by the
relative norm of the difference of the two collared source spectra in bands (the
quantity of SEP 20's check L5), and prints what the term assumes in the time domain:
the escaped norm at the window's end, the reference's norm at the same instant, the
field's energy after the window and the scale of the term that fits the reference
best.

``--fake`` replaces the provider by the test suite's manufactured one, to check the
script without an atomic calculation. Its numbers mean nothing. Run it from the root
of the repository.

This is research code, kept for the record of SEP 60's Phase 2. It is not part of the
package, is not type-checked and has no tests.
"""

import argparse
import dataclasses
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

C = 299792458.0
EPS0 = 8.8541878128e-12
ELECTRON_RADIUS = 2.8179403262e-15
LAMBDA0 = 800e-9
FWHM = 25e-15
AU_TIME = 2.4188843265864e-17

MODELS = {
    # gas, wavelength limits of the grid, ultraviolet band
    "argon": ("Ar", (125e-9, 4e-6), (125e-9, 200e-9)),
    "hacc1": ("He", (90e-9, 1.6e-6), (90e-9, 200e-9)),
    "sae": ("He", (120e-9, 1.6e-6), (120e-9, 200e-9)),
}
TOLERANCES = {60: (0.01, 0.02), 40: (0.015, 0.03)}
"""Window in fs to the tolerances over the active band and the ultraviolet band."""

SAMPLING = {"argon": 1, "hacc1": 8, "sae": 32}
"""Refinement of the response lattice: as SEP 56's runs, SEP 20's and the guide's."""

BANDS = ("active", "uv", "ir")


def response(model, window, sampling, fake):
    """Return the model's response with the native remainder and this window."""
    from solprop.constants import AU_ENERGY
    from solprop.nonlinear.tdse import (
        TDSECalibration,
        TDSEGasResponse,
        TDSESampling,
    )

    lattice = TDSESampling(SAMPLING[model] if sampling is None else sampling)
    if model == "argon":
        if fake:
            from tests.hacc_cases import argon_preset_basis, calibration

            basis = argon_preset_basis()
            step, record = basis.max_step_au * AU_TIME, calibration(basis)
        else:
            from solprop.driver.tdse import tdcis_preset

            preset = tdcis_preset()
            basis, step = preset.basis, preset.max_atomic_step
            record = TDSECalibration(
                f"sep60-replay-{basis.identity[:12]}",
                "research",
                basis.identity,
                (125e-9, 4e-6),
                source="SEP 60 window replay",
                limitations=("the provider's research preset",),
            )
        return TDSEGasResponse(
            "argon",
            basis,
            step,
            "tdse_native",
            1.0,
            record,
            lattice,
            model="tdcis",
            atomic_window=window,
        )
    if model == "hacc1":
        if fake:
            from tests.hacc_cases import calibration, preset_basis

            basis = preset_basis(1)
            step, record = basis.max_step_au * AU_TIME, calibration(basis)
        else:
            from solprop.driver.tdse import hacc_preset

            preset = hacc_preset(1)
            basis, step = preset.basis, preset.max_atomic_step
            record = preset.calibration()
        return TDSEGasResponse(
            "helium",
            basis,
            step,
            "tdse_native",
            1.0,
            record,
            lattice,
            model="hacc",
            atomic_window=window,
        )
    # The single-active-electron research configuration of the guide: the provider's
    # production basis with a 400 hartree cut and lmax 29, 32 samples per fine
    # sample, an atomic step of 1.158e-19 s and the empirical current scale 1.537.
    from solprop.driver.tdse import basis_from_preset

    basis = dataclasses.replace(
        basis_from_preset("helium", "production"),
        name="sae-research-cut400-l29",
        cut_energy=400 * AU_ENERGY,
        lmax=29,
        source="the guide's SAE research configuration on the production basis",
    )
    record = TDSECalibration(
        "sae-research-replay",
        "research",
        basis.identity,
        (120e-9, 1.6e-6),
        source="SEP 60 window replay",
        limitations=("research configuration",),
    )
    return TDSEGasResponse(
        "helium",
        basis,
        1.158e-19,
        "tdse_native",
        1.537,
        record,
        lattice,
        atomic_window=window,
    )


def harness(model, response_, trange):
    """Translate a one-node capillary problem that carries the response; never run."""
    from solprop.driver import Simulation
    from solprop.nonlinear.tdse import TDSEExecution
    from solprop.translate.routes import tdse_descriptor

    gas, limits, _ = MODELS[model]
    simulation = Simulation.from_capillary(
        125e-6,
        0.1,
        gas,
        1.0,
        wavelength=LAMBDA0,
        fwhm=FWHM,
        energy=1e-6,
        modes=1,
        trange=trange,
        wavelength_limits=limits,
        rtol=1e-6,
        tdse=response_,
        tdse_execution=TDSEExecution(),
        radial_rule="field_scale",
        n_r=1,
    )
    problem = simulation.translate()
    descriptor = tdse_descriptor(problem.route)
    if descriptor is None:
        raise SystemExit("the problem carries no TDSE descriptor")
    return problem, descriptor


def assemble(problem, fields, result):
    """Form the collared modal source as the reference backend does."""
    from solprop.backends import tdse_source
    from solprop.translate.responses import prefactor_at
    from solprop.translate.stage import scalars

    stage = scalars(problem, 0.0, 0.0)
    polarisation, current = tdse_source.atomic_sources(
        fields, result, problem, stage, whole=fields
    )
    source, projection = tdse_source.project_atomic_sources(
        polarisation,
        current,
        result,
        problem,
        stage,
        prefactor_at(problem.responses, 0.0),
        edge=tdse_source.atomic_edge_source(result, problem, stage, fields=fields),
        fields=fields,
        continuation=tdse_source.atomic_continuation_source(
            fields, result, problem, stage
        ),
    )
    return (source * problem.grids.omega_window)[0, 0], projection, float(stage.density)


def plain(value):
    """Return a JSON-compatible copy."""
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist() if value.size <= 64 else f"array{value.shape}"
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return plain(dataclasses.asdict(value))
    simple = isinstance(value, (str, int, float, bool)) or value is None
    return value if simple else repr(value)


def one_window(args, duration, amplitude):
    """Run one window's call; return its arrays and its record."""
    from solprop.driver import tdse
    from solprop.nonlinear.tdse import TDSEAtomicWindow, TDSEExecution
    from solprop.translate.tdse import lattice_times
    from solprop.translate.tdse_source import continuation_node_record

    taper, trange = args.taper * 1e-15, args.trange * 1e-15
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        problem, descriptor = harness(
            args.model,
            response(
                args.model,
                TDSEAtomicWindow(duration * 1e-15, taper, "escaped_electrons"),
                args.sampling,
                args.fake,
            ),
            trange,
        )
        held_problem, held_descriptor = harness(
            args.model,
            response(
                args.model,
                TDSEAtomicWindow(duration * 1e-15, taper, "none"),
                args.sampling,
                args.fake,
            ),
            trange,
        )
    times = lattice_times(descriptor.samples, descriptor.spacing)
    envelope = np.exp(-2 * np.log(2) * (times / FWHM) ** 2)
    field = amplitude * envelope * np.cos(2 * np.pi * C / LAMBDA0 * times)
    fields = np.ascontiguousarray(field[None, :])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        started = time.perf_counter()
        binding = tdse.prepare_binding(descriptor, TDSEExecution(max_batch_rows=1), 1)
        prepared = time.perf_counter() - started
        binding.reserve(1)
        started = time.perf_counter()
        result = binding.evaluate(fields, z=0.0, purpose="startup")
        seconds = time.perf_counter() - started
        metadata = binding.metadata()
        binding.close()
    spectrum, projection, density = assemble(problem, fields, result)
    twin = dataclasses.replace(
        result, configuration_identity=held_descriptor.identity, escaped_norm=None
    )
    spectrum_held, _, _ = assemble(held_problem, fields, twin)
    # The term alone, from the same call with a remainder of zero: more exact than
    # the difference of the two sources, which it must equal to rounding.
    quiet = dataclasses.replace(result, total_current=result.first_order_current.copy())
    term, _, _ = assemble(problem, fields, quiet)
    node = continuation_node_record(fields, result.escaped_norm, descriptor)
    window = descriptor.atomic_window
    arrays = {
        "omega": np.asarray(problem.grids.omega, dtype=np.float64),
        "continued": spectrum,
        "held": spectrum_held,
        "term": term,
        "times": times,
        "field": field,
        "gate": descriptor.source_gate(),
        "weight": descriptor.continuation_weight(),
        "total": result.total_current[0],
        "first": result.first_order_current[0],
        "escaped": result.escaped_norm[0],
        "span": np.array([window.first, window.last]),
    }
    record = {
        "duration_fs": duration,
        "prepare_seconds": prepared,
        "call_seconds": seconds,
        "identity": descriptor.identity,
        "held_identity": held_descriptor.identity,
        "samples": descriptor.samples,
        "spacing_s": descriptor.spacing,
        "window_samples": [window.first, window.last],
        "escape_radius_m": descriptor.response.escape_radius,
        "density_m3": density,
        "node": plain(node),
        "continuation_diagnostic": plain(projection.get("continuation")),
        "warnings": sorted({one.category.__name__ for one in caught}),
        "plans": plain(metadata.get("plans")),
        "provider": plain(metadata.get("provider")),
    }
    return arrays, record


def run(args):
    """Run every window of one case and store its currents and sources."""
    if args.fake:
        import pytest

        root = Path.cwd()
        sys.path[:0] = [str(root), str(root / "tests")]
        from tests.hacc_cases import install

        install(pytest.MonkeyPatch())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    amplitude = float(np.sqrt(2 * args.intensity * 1e4 / (EPS0 * C)))
    summary = {
        "model": args.model,
        "intensity_W_cm2": args.intensity,
        "amplitude_V_m": amplitude,
        "trange_fs": args.trange,
        "taper_fs": args.taper,
        "fake": bool(args.fake),
        "sampling": SAMPLING[args.model] if args.sampling is None else args.sampling,
        "windows": {},
    }
    for duration in [float(x) for x in args.windows.split(",")]:
        label = f"w{duration:g}"
        if (out / f"{label}.npz").exists():
            print(f"{label}: exists, skipped", flush=True)
            continue
        arrays, record = one_window(args, duration, amplitude)
        np.savez_compressed(out / f"{label}.npz", **arrays)
        (out / f"{label}.json").write_text(json.dumps(record, indent=1) + "\n")
        summary["windows"][label] = record
        end = int(arrays["span"][1])
        print(
            f"{label}: prepared {record['prepare_seconds']:.1f} s, "
            f"call {record['call_seconds']:.1f} s, "
            f"n(t_w) {float(arrays['escaped'][end]):.4e}, "
            f"node {json.dumps(record['node'])[:300]}",
            flush=True,
        )
    (out / "run.json").write_text(json.dumps(summary, indent=1) + "\n")


def norm(x):
    """Return the Euclidean norm as a float."""
    return float(np.linalg.norm(x))


def fitted_coefficient(one, times, field):
    """Fit the remainder at the plateau's end to a constant-norm free current.

    The third definition of SEP 60 section 4.4: over the last 10 fs of the plateau,
    a constant plus a coefficient times the integral of the field.
    """
    dt = float(times[1] - times[0])
    on = np.flatnonzero(one["gate"] >= 1.0 - 1e-12)
    stop = int(on[-1])
    start = max(int(on[0]), stop - round(10e-15 / dt))
    impulse = np.cumsum(field) * dt
    remainder = (one["total"] - one["first"])[start : stop + 1]
    free = ELECTRON_RADIUS * 4 * np.pi * EPS0 * C**2 * impulse[start : stop + 1]
    design = np.stack([np.ones(stop + 1 - start), free], axis=1)
    # Columns of very different size: scale them before the solve.
    sizes = np.max(np.abs(design), axis=0)
    coefficients, *_ = np.linalg.lstsq(design / sizes, remainder, rcond=None)
    return float(coefficients[1] / sizes[1])


def compare(one, reference, masks, record):
    """Compare one window's sources with the reference's continued source."""
    target = reference["continued"]
    times, field = reference["times"], reference["field"]
    energy = float(np.sum(field**2))
    last, end = int(reference["span"][1]), int(one["span"][1])
    term = one["term"]

    def relative(candidate, name):
        mask = masks[name]
        return norm((candidate - target)[mask]) / norm(target[mask])

    fit = masks["fit"]
    missing = target - one["held"]
    scale = float(
        np.real(np.vdot(term[fit], missing[fit]))
        / np.real(np.vdot(term[fit], term[fit]))
    )
    escaped_end = float(one["escaped"][end])
    coefficient = fitted_coefficient(one, times, field)
    entry = {
        "held": {name: relative(one["held"], name) for name in BANDS},
        "continued": {name: relative(one["continued"], name) for name in BANDS},
        "term_share": {
            name: norm(term[masks[name]]) / norm(target[masks[name]]) for name in BANDS
        },
        "escaped_at_end": escaped_end,
        "escaped_min": float(np.min(one["escaped"])),
        "reference_escaped_at_this_end": float(reference["escaped"][end]),
        "a1_reference_end_over_this_end": float(
            reference["escaped"][last] / reference["escaped"][end]
        ),
        "taper_effect": float(escaped_end / reference["escaped"][end]),
        "best_scale_of_the_term": scale,
        "fitted_coefficient": coefficient,
        "fitted_over_escaped": coefficient / escaped_end if escaped_end else None,
        "continued_at_best_scale": {
            name: relative(one["held"] + scale * term, name) for name in BANDS
        },
        "field_energy_after": float(np.sum(field[end + 1 :] ** 2) / energy),
        "sum_identity": norm(one["continued"] - one["held"] - term)
        / norm(one["continued"]),
        "node": record["node"],
        "call_seconds": record["call_seconds"],
    }
    tolerance = TOLERANCES.get(int(record["duration_fs"]))
    if tolerance is not None:
        entry["tolerance"] = {"active": tolerance[0], "uv": tolerance[1]}
        for kind, key in (("continued", "passes"), ("held", "held_passes")):
            entry[key] = bool(
                entry[kind]["active"] <= tolerance[0]
                and entry[kind]["uv"] <= tolerance[1]
            )
    return entry


def show(result):
    """Print one case's table."""
    fake = " (FAKE PROVIDER)" if result.get("fake") else ""
    print(
        f"== {result['model']} at {result['intensity_W_cm2']:.3g} W/cm2, "
        f"reference {result['reference_fs']:g} fs{fake}"
    )
    ref = result["reference"]
    print(
        f"   reference: n(end) {ref['escaped_at_end']:.4e}; "
        f"energy after it {ref['field_energy_after']:.2e}; its own term is "
        f"{ref['term_share']['active']:.3%} of the band, "
        f"{ref['term_share']['uv']:.3%} of the uv"
    )
    print("   window   kind        active      uv          ir        verdict")
    for name, entry in result["windows"].items():
        for kind, key in (("held", "held_passes"), ("continued", "passes")):
            verdict = ""
            if "tolerance" in entry:
                limits = entry["tolerance"]
                verdict = (
                    f"{'passes' if entry[key] else 'FAILS'} "
                    f"({limits['active']:.1%}, {limits['uv']:.1%})"
                )
            figures = " ".join(f"{entry[kind][band]:10.3%}" for band in BANDS)
            print(f"   {name:>5s} fs {kind:10s} {figures}   {verdict}")
        best = entry["continued_at_best_scale"]
        print(
            f"            n(t_w) {entry['escaped_at_end']:.4e}; "
            f"reference at t_w {entry['reference_escaped_at_this_end']:.4e} "
            f"(taper effect {entry['taper_effect']:.4f}); "
            f"A1 {entry['a1_reference_end_over_this_end']:.4f}; "
            f"best scale {entry['best_scale_of_the_term']:.4f}; "
            f"fitted/n {entry['fitted_over_escaped']}; "
            f"energy after {entry['field_energy_after']:.2e}; "
            f"term share {entry['term_share']['active']:.3%}; "
            f"at best scale {best['active']:.3%} / {best['uv']:.3%}; "
            f"sum identity {entry['sum_identity']:.1e}; "
            f"call {entry['call_seconds']:.0f} s; D {json.dumps(entry['node'])[:200]}"
        )


def report_one(out):
    """Compare the windows of one case and write ``report.json``."""
    out = Path(out)
    run_record = json.loads((out / "run.json").read_text())
    model = run_record["model"]
    _, limits, uv = MODELS[model]
    files = sorted(out.glob("w*.npz"), key=lambda p: -float(p.stem[1:]))
    data = {float(p.stem[1:]): np.load(p) for p in files}
    reference_window = max(data)
    reference = data[reference_window]
    omega = reference["omega"]
    wavelength = np.full(omega.size, np.inf)
    positive = omega > 0
    wavelength[positive] = 2 * np.pi * C / omega[positive]
    bands = {
        "active": limits,
        "uv": uv,
        "ir": (900e-9, limits[1]),
        "fit": (400e-9, limits[1]),
    }
    masks = {
        name: (wavelength >= lo) & (wavelength <= hi)
        for name, (lo, hi) in bands.items()
    }
    target, field = reference["continued"], reference["field"]
    last = int(reference["span"][1])
    result = {
        "model": model,
        "intensity_W_cm2": run_record["intensity_W_cm2"],
        "fake": run_record.get("fake"),
        "reference_fs": reference_window,
        "bins": {name: int(mask.sum()) for name, mask in masks.items()},
        "reference": {
            "held_against_continued": {
                name: norm((reference["held"] - target)[masks[name]])
                / norm(target[masks[name]])
                for name in BANDS
            },
            "term_share": {
                name: norm(reference["term"][masks[name]]) / norm(target[masks[name]])
                for name in BANDS
            },
            "escaped_at_end": float(reference["escaped"][last]),
            "field_energy_after": float(
                np.sum(field[last + 1 :] ** 2) / np.sum(field**2)
            ),
        },
        "windows": {},
    }
    for duration in sorted(data, reverse=True):
        if duration == reference_window:
            continue
        record = json.loads((out / f"w{duration:g}.json").read_text())
        result["windows"][f"{duration:g}"] = compare(
            data[duration], reference, masks, record
        )
    (out / "report.json").write_text(json.dumps(result, indent=1) + "\n")
    show(result)
    return result


def main():
    """Parse the command line and run or report."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("run")
    one.add_argument("out")
    one.add_argument("--model", choices=sorted(MODELS), required=True)
    one.add_argument("--intensity", type=float, required=True, help="peak, W/cm2")
    one.add_argument("--windows", default="90,60,40,30", help="fs, longest first")
    one.add_argument("--trange", type=float, default=300.0, help="fs")
    one.add_argument("--taper", type=float, default=5.0, help="fs, of every window")
    one.add_argument("--sampling", type=int, default=None, help="lattice refinement")
    one.add_argument("--fake", action="store_true", help="the tests' provider")
    two = commands.add_parser("report")
    two.add_argument("out", nargs="+")
    args = parser.parse_args()
    if args.command == "run":
        run(args)
    else:
        for out in args.out:
            report_one(out)


if __name__ == "__main__":
    main()
