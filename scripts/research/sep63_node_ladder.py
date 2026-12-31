# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""SEP 63 section 7.3, check Q1: the node ladder of the TDSE response at four modes.

    python scripts/research/sep63_node_ladder.py --output DIR --cache DIR

One command, which can be stopped and started again: whatever is in DIR is kept and
only what is missing is computed.

1. **The parent.** Four modes, HE_11 to HE_14, of a 265 um capillary 4.05 m long filled
   with 200 mbar of helium, launched with 5 fs, 1.25 mJ pulses at 800 nm, with the
   built-in rate model, on the grid of 90 nm to 3.2 um and 60 fs. ``--pressure-mbar``
   takes another pressure, or an entrance and an exit pressure.
2. **Three planes**, by rule: the saved plane nearest a quarter of the length, the one
   of largest peak power, and the one with the largest rise of 90 to 200 nm energy
   since the plane before.
3. **The ladder.** One source evaluation of each plane on Gauss rules of 8, 12, 16, 24,
   32 and 48 nodes, each rule in one provider call, with the haCC(1) fast preset and
   the 60 fs atomic window. The reference, the finest rule, is stable if the next
   finest agrees with it within a fifth of the criterion; if not, 16 nodes are added,
   up to 96.
4. **The score**, in ``report.json``: the relative L2 difference of the source from the
   reference's on the bins inside the wavelength limits, before the spectral collar,
   in total over the modes and for every mode that holds at least 1e-3 of the
   reference's norm in the band. The criterion is 1% over the whole band, and 2% in
   90 to 200 nm and from 900 nm to the long limit.
5. **One extra**, reported and not scored: the plane of largest peak power with the
   standard preset at the recommended rule, since the fast variant's angular limit is
   not shown to hold for a whole pulse above 2e14 W/cm2.

``--rules 8,12`` computes those rules only and stops before the score, so that several
jobs can share DIR once ``--parent-only`` has written the planes. The atomic calls take
minutes each on 32 cores, and the provider's set-up minutes more for each rule.

``--fake`` replaces the provider by the test suite's manufactured one and shortens the
parent, to check the script. Its numbers mean nothing. Run it from the root of the
repository.

This is research code, kept for the record of SEP 63's Phase 3. It is not part of the
package, is not type-checked and has no tests.
"""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np

C = 299792458.0
RADIUS = 265e-6
LENGTH = 4.05
MODES = 4
LIMITS = (90e-9, 3.2e-6)
LADDER = (8, 12, 16, 24, 32, 48)
EXTENSION, FINEST = 16, 96
BANDS = {"whole": LIMITS, "uv": (90e-9, 200e-9), "ir": (900e-9, LIMITS[1])}
CRITERIA = {"whole": 0.01, "uv": 0.02, "ir": 0.02}
MODE_SHARE = 1e-3
"""A mode is scored in a band if it holds this much of the reference's norm there."""
FLOOR = 1e-6
"""Below this fraction of the reference's whole-band norm, reported and not scored."""


def write(path, text):
    """Write a file in one step, so that a stopped run leaves none half written."""
    partial = path.with_name(f"{path.name}.{os.getpid()}.part")
    partial.write_text(text)
    partial.replace(path)


def write_arrays(path, **arrays):
    """Write an ``.npz`` in one step."""
    partial = path.with_name(f"{path.stem}.{os.getpid()}.part.npz")
    np.savez(partial, **arrays)
    partial.replace(path)


def digest(array):
    """Return the SHA-256 of an array's bytes."""
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def plain(value):
    """Return a JSON-compatible copy."""
    return json.loads(json.dumps(value, default=str))


def machine():
    """Describe the hardware and the code, without naming the machine."""
    model = platform.processor()
    info = Path("/proc/cpuinfo")
    if info.exists():
        names = [x for x in info.read_text().splitlines() if x.startswith("model name")]
        model = names[0].split(":", 1)[1].strip() if names else model
    commit = subprocess.run(
        ["git", "describe", "--always", "--dirty", "--abbrev=40", "--exclude=*"],
        cwd=Path(__file__).parent,
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    return {
        "cpu": model,
        "cores_available": len(os.sched_getaffinity(0)),
        "threads": {
            name: os.environ.get(name)
            for name in ("OMP_NUM_THREADS", "PYRORAPTOR_THREADS", "SOLPROP_THREADS")
        },
        "commit": commit or None,
    }


def capillary(args, **changes):
    """Build the four-mode capillary; `changes` choose its response and rule."""
    from solprop.driver import Simulation

    pressures = tuple(1e-3 * float(x) for x in args.pressure_mbar.split(","))
    values = {
        "wavelength": 800e-9,
        "wavelength_limits": LIMITS,
        "trange": 60e-15,
        "fwhm": 5e-15,
        "energy": 1.25e-3,
        "modes": MODES,
        "radial_rule": "gauss",
        "noise": None,
        "rtol": 1e-3,
        **changes,
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Simulation.from_capillary(
            RADIUS,
            0.02 if args.fake else LENGTH,
            "He",
            pressures if len(pressures) > 1 else pressures[0],
            **values,
        )


def band_masks(omega):
    """Return the bins of each scored band."""
    wavelength = np.full(omega.size, np.inf)
    wavelength[omega > 0] = 2 * np.pi * C / omega[omega > 0]
    return {
        name: (wavelength >= low) & (wavelength <= high)
        for name, (low, high) in BANDS.items()
    }


def parent(args):
    """Run the rate-model parent and store the three planes."""
    from solprop.fourier import energy_weights

    out = args.output
    if (out / "planes.json").exists():
        return json.loads((out / "planes.json").read_text())
    simulation = capillary(args, n_r=48, plasma=True, n_save=11 if args.fake else 82)
    started = time.perf_counter()
    result = simulation.run(progress="none")
    seconds = time.perf_counter() - started
    saved = result.planes()
    z = np.array([one.z for one in saved])
    fields = np.array([one.field for one in saved])
    grid = simulation.grid
    weights = energy_weights(fields.shape[-1], grid.dt, kind="field")
    energy = np.sum(weights * np.abs(fields) ** 2, axis=(2, 3))
    uv = band_masks(np.asarray(grid.omega))["uv"]
    uv_energy = np.sum((weights * np.abs(fields) ** 2)[..., uv], axis=(1, 2, 3))
    # The analytic signal of each mode's real amplitude: twice its positive bins.
    analytic = np.zeros((*fields.shape[:-1], grid.n_t), dtype=np.complex128)
    analytic[..., : fields.shape[-1]] = 2 * fields
    analytic[..., 0] /= 2
    power = np.sum(np.abs(np.fft.ifft(analytic, axis=-1)) ** 2, axis=(1, 2))
    peak = np.max(power, axis=-1)
    chosen = {
        "quarter": int(np.argmin(np.abs(z - z[-1] / 4))),
        "peak_power": int(np.argmax(peak)),
        "uv_rise": int(np.argmax(np.diff(uv_energy))) + 1,
    }
    record = {
        "configuration_hash": simulation.metadata().configuration_hash(),
        "pressure_mbar": args.pressure_mbar,
        "fake": args.fake,
        "seconds": seconds,
        "machine": machine(),
        "z_m": z.tolist(),
        "mode_energy_J": energy.tolist(),
        "uv_energy_J": uv_energy.tolist(),
        "peak_power_W": peak.tolist(),
        "planes": {
            name: {
                "index": index,
                "z_m": float(z[index]),
                "peak_power_W": float(peak[index]),
                "uv_energy_J": float(uv_energy[index]),
                "sha256": digest(fields[index]),
            }
            for name, index in chosen.items()
        },
    }
    write_arrays(
        out / "planes.npz",
        omega=np.asarray(grid.omega),
        **{name: fields[index] for name, index in chosen.items()},
    )
    result.to_file(out / "parent.h5")
    write(out / "planes.json", json.dumps(record, indent=1) + "\n")
    print(f"parent: {seconds:.0f} s; planes {json.dumps(record['planes'])}", flush=True)
    return record


def atomic(args, nodes, variant):
    """Return the TDSE simulation on `nodes` Gauss nodes, one call an evaluation."""
    from solprop.nonlinear.tdse import (
        TDSEAtomicWindow,
        TDSEExecution,
        TDSEGasResponse,
        TDSESampling,
    )

    if args.fake:
        from tests.hacc_cases import calibration, preset_basis

        basis = preset_basis(1)
        step, record = basis.max_step_au * 2.4188843265864e-17, calibration(basis)
    else:
        from solprop.driver.tdse import hacc_preset

        preset = hacc_preset(1, variant)
        basis, step, record = (
            preset.basis,
            preset.max_atomic_step,
            preset.calibration(),
        )
    response = TDSEGasResponse(
        "helium",
        basis,
        step,
        "tdse_native",
        1.0,
        record,
        TDSESampling(8),
        model="hacc",
        atomic_window=TDSEAtomicWindow(60e-15),
    )
    execution = TDSEExecution(max_batch_rows=nodes, hacc_cache=args.cache)
    return capillary(args, n_r=nodes, tdse=response, tdse_execution=execution)


def evaluate(problem, binding, lab, z):
    """Form one plane's modal source as the backends do, before the spectral collar."""
    from solprop.backends import tdse_source
    from solprop.translate.responses import prefactor_at
    from solprop.translate.stage import scalars

    stage = scalars(problem, z, z)
    whole = tdse_source.node_fields(problem, lab, stage)
    fields = tdse_source.drive_fields(problem, lab, stage, whole)
    binding.reserve(1)
    started = time.perf_counter()
    result = binding.evaluate(fields, z=z, purpose="startup", density=stage.density)
    seconds = time.perf_counter() - started
    polarisation, current = tdse_source.atomic_sources(
        fields, result, problem, stage, whole=whole
    )
    source, projection = tdse_source.project_atomic_sources(
        polarisation,
        current,
        result,
        problem,
        stage,
        prefactor_at(problem.responses, z),
        edge=tdse_source.atomic_edge_source(result, problem, stage, fields=fields),
        fields=fields,
        continuation=tdse_source.atomic_continuation_source(
            fields, result, problem, stage
        ),
    )
    record = {
        "call_seconds": seconds,
        "input_identity": result.input_identity,
        "projection": projection,
        "window_field_share": tdse_source.window_field_share(problem, lab, fields),
    }
    return source[:, 0], record


def calls(args, planes, nodes, variant="fast", only=None):
    """Compute the missing planes of one rule and return every plane's source."""
    from solprop.driver import tdse
    from solprop.fourier import power_amplitude
    from solprop.translate.linop import power_weight_at
    from solprop.translate.routes import tdse_descriptor

    folder = args.output / ("calls" if variant == "fast" else f"calls-{variant}")
    folder.mkdir(exist_ok=True)
    names = [only] if only else list(planes["planes"])
    paths = {name: folder / f"{name}-n{nodes:02d}.npz" for name in names}
    missing = [name for name in names if not paths[name].exists()]
    if missing:
        stored = np.load(args.output / "planes.npz")
        simulation = atomic(args, nodes, variant)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            problem = simulation.translate()
            descriptor = tdse_descriptor(problem.route)
            if not np.array_equal(stored["omega"], problem.grids.omega):
                raise SystemExit("the parent's grid is not the atomic run's grid")
            started = time.perf_counter()
            binding = tdse.prepare_binding(
                descriptor, simulation.settings.tdse_execution, nodes
            )
            setup = time.perf_counter() - started
            try:
                for name in missing:
                    entry = planes["planes"][name]
                    lab = np.array(stored[name])
                    if digest(lab) != entry["sha256"]:
                        raise SystemExit(f"plane {name} is not the one recorded")
                    # A saved plane is a true-power amplitude; the source takes the
                    # engine's own.
                    lab = power_amplitude(
                        lab, power_weight_at(problem, entry["z_m"]), inverse=True
                    )
                    source, record = evaluate(problem, binding, lab, entry["z_m"])
                    record |= {
                        "nodes": nodes,
                        "variant": variant,
                        "z_m": entry["z_m"],
                        "plane_sha256": entry["sha256"],
                        "setup_seconds": setup,
                        "descriptor_identity": descriptor.identity,
                        "configuration_hash": (
                            simulation.metadata().configuration_hash()
                        ),
                        "machine": machine(),
                        "binding": binding.metadata(),
                        "warnings": sorted({str(one.message) for one in caught}),
                    }
                    write(
                        paths[name].with_suffix(".json"),
                        json.dumps(plain(record), indent=1) + "\n",
                    )
                    write_arrays(paths[name], source=source)
                    print(
                        f"{variant} {name} n={nodes}: set-up {setup:.0f} s, "
                        f"call {record['call_seconds']:.0f} s",
                        flush=True,
                    )
            finally:
                binding.close()
    return {name: np.load(path)["source"] for name, path in paths.items()}


def compare(candidate, reference, masks):
    """Score one source against the reference, by band, in total and by mode."""
    whole = float(np.linalg.norm(reference[:, masks["whole"]]))
    scores = {}
    for band, mask in masks.items():
        ours, theirs = candidate[:, mask], reference[:, mask]
        total = float(np.linalg.norm(theirs))
        rows = {"total": (ours, theirs)}
        rows |= {f"HE1{m + 1}": (ours[m], theirs[m]) for m in range(len(theirs))}
        scores[band] = {}
        for name, (one, other) in rows.items():
            norm = float(np.linalg.norm(other))
            difference = float(np.linalg.norm(one - other)) / norm if norm else None
            scores[band][name] = {
                "difference": difference,
                "share_of_band": norm / total if total else 0.0,
                "scored": norm >= FLOOR * whole and norm >= MODE_SHARE * total,
            }
    return scores


def within(scores, fraction=1.0):
    """Return whether every scored quantity is within a fraction of its criterion."""
    return all(
        entry["difference"] <= fraction * CRITERIA[band]
        for band, entries in scores.items()
        for entry in entries.values()
        if entry["scored"]
    )


def assess(sources, masks):
    """Compare every rule with the finest one, which must be stable to be one."""
    rules = sorted(sources)
    reference = rules[-1]
    scores = {
        nodes: {
            name: compare(source, sources[reference][name], masks)
            for name, source in sources[nodes].items()
        }
        for nodes in rules[:-1]
    }
    meets = {n: all(within(one) for one in scores[n].values()) for n in rules[:-1]}
    stable = all(within(one, 0.2) for one in scores[rules[-2]].values())
    recommended = None
    for nodes in reversed(rules[:-1]):
        if not meets[nodes]:
            break
        recommended = nodes
    return {
        "reference": reference,
        "reference_stable": stable,
        "meets_criterion": meets,
        "recommended": recommended if stable else None,
        "scores": scores,
    }


def show(report):
    """Print the largest scored difference of each rule, plane and band."""
    print(
        f"reference {report['reference']} nodes, "
        f"{'stable' if report['reference_stable'] else 'NOT stable'}; "
        f"recommended {report['recommended']}"
    )
    print("nodes  plane         whole        uv           ir          (largest scored)")
    for nodes, planes in report["scores"].items():
        for name, bands in planes.items():
            cells = []
            for entries in bands.values():
                scored = {k: v["difference"] for k, v in entries.items() if v["scored"]}
                worst = max(scored, key=scored.get)
                cells.append(f"{scored[worst]:8.2e} {worst:5s}")
            print(f"{nodes:5d}  {name:10s} {' '.join(cells)}")


def main():
    """Parse the command line and run what is missing."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True, help="provider set-ups")
    parser.add_argument("--pressure-mbar", default="200", help="one, or in,out")
    parser.add_argument("--rules", help="compute these rules only, and do not score")
    parser.add_argument("--parent-only", action="store_true")
    parser.add_argument("--fake", action="store_true", help="the tests' provider")
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.cache = args.cache.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    args.cache.mkdir(parents=True, exist_ok=True)
    if args.fake:
        import pytest

        root = Path.cwd()
        sys.path[:0] = [str(root), str(root / "tests")]
        from tests.hacc_cases import install

        install(pytest.MonkeyPatch())
    planes = parent(args)
    if (planes["pressure_mbar"], planes["fake"]) != (args.pressure_mbar, args.fake):
        raise SystemExit("the output directory holds the planes of another parent")
    if args.parent_only:
        return
    if args.rules:
        for nodes in args.rules.split(","):
            calls(args, planes, int(nodes))
        return
    masks = band_masks(np.load(args.output / "planes.npz")["omega"])
    sources = {nodes: calls(args, planes, nodes) for nodes in LADDER}
    report = assess(sources, masks)
    while not report["reference_stable"] and report["reference"] < FINEST:
        nodes = report["reference"] + EXTENSION
        sources[nodes] = calls(args, planes, nodes)
        report = assess(sources, masks)
    if not report["reference_stable"]:
        report["result"] = f"not converged at {report['reference']} nodes"
    if report["recommended"] is not None:
        nodes, name = report["recommended"], "peak_power"
        standard = calls(args, planes, nodes, "standard", only=name)
        report["standard_variant"] = {
            "nodes": nodes,
            "plane": name,
            "fast_against_standard": compare(
                sources[nodes][name], standard[name], masks
            ),
        }
    report |= {
        "criteria": CRITERIA,
        "bands_m": BANDS,
        "bins": {name: int(np.sum(mask)) for name, mask in masks.items()},
        "planes": planes["planes"],
        "parent_configuration_hash": planes["configuration_hash"],
        "fake": args.fake,
    }
    write(args.output / "report.json", json.dumps(plain(report), indent=1) + "\n")
    show(report)


if __name__ == "__main__":
    main()
