"""Save DNA dimer-matrix error arrays and full energy matrices against ViennaRNA and legacy folding."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import RNA

try:
    from oligomatrix import DimerEnergyCalculator, EnergyCalculator
except ModuleNotFoundError as error:
    if error.name != "oligomatrix":
        raise
    extension = Path(__file__).resolve().parents[1] / "target/release/liboligomatrix.so"
    if not extension.is_file():
        raise RuntimeError(
            "Build the Python extension with `cargo build --release --features python --lib`"
        ) from error
    spec = importlib.util.spec_from_file_location("oligomatrix", extension)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load Python extension at {extension}") from error
    module = importlib.util.module_from_spec(spec)
    sys.modules["oligomatrix"] = module
    spec.loader.exec_module(module)
    DimerEnergyCalculator = module.DimerEnergyCalculator
    EnergyCalculator = module.EnergyCalculator


DEFAULT_TILINGS = Path("scripts/data/duplex_vienna_cases.csv")
_VIENNA_MODEL = None


def init_vienna_worker(temperature):
    global _VIENNA_MODEL
    RNA.params_load_DNA_Mathews2004()
    _VIENNA_MODEL = RNA.md()
    _VIENNA_MODEL.temperature = temperature
    _VIENNA_MODEL.min_loop_size = 0


def vienna_energy(pair):
    first, second = pair
    return RNA.fold_compound(f"{first}&{second}", _VIENNA_MODEL).mfe_dimer()[1]


def vienna_matrix(oligos, executor):
    pairs = ((first, second) for first in oligos for second in oligos)
    energies = executor.map(vienna_energy, pairs, chunksize=32)
    return np.fromiter(energies, dtype=np.float32, count=len(oligos) ** 2).reshape(
        len(oligos), len(oligos)
    )


def load_oligo_sets(path, count):
    with path.open(encoding="ascii", newline="") as source:
        metadata = source.readline().strip()
        if not metadata.startswith("# "):
            raise ValueError(f"{path} is missing the fixture metadata header")
        rows = csv.DictReader(source)
        if rows.fieldnames != ["tiling", "target", "segments"]:
            raise ValueError(f"{path} has an unexpected CSV header")
        result = []
        for row in rows:
            if len(result) == count:
                break
            target = row["target"]
            segments = [tuple(map(int, item.split(":"))) for item in row["segments"].split("|")]
            oligos = []
            for index, (start, end) in enumerate(segments):
                strand = target[start:end]
                if index % 2:
                    strand = strand.translate(str.maketrans("ACGT", "TGCA"))[::-1]
                oligos.append(strand)
            result.append({"target": target, "segments": segments, "oligos": oligos})
    if not result:
        raise ValueError(f"{path} contains no tilings")
    if len(result) != count:
        raise ValueError(f"Requested {count} tilings but {path} contains only {len(result)}")
    return result


def compare_for_mode(args, tilings, hairpin_mode):
    max_oligos = max(len(tiling["oligos"]) for tiling in tilings)
    shape = (len(args.temperatures), len(tilings), max_oligos, max_oligos)
    matrices = np.full(shape, np.nan, dtype=np.float32)
    error_vs_vienna = np.full(shape, np.nan, dtype=np.float32)
    error_vs_legacy = np.full(shape, np.nan, dtype=np.float32)
    vienna_matrices = np.full(shape, np.nan, dtype=np.float32) if args.reference in ("vienna", "both") else None
    legacy_matrices = np.full(shape, np.nan, dtype=np.float32) if args.reference in ("legacy", "both") else None
    summary = []

    if args.reference in ("vienna", "both") and RNA.__version__ != "2.8.0":
        raise RuntimeError(f"Expected ViennaRNA 2.8.0, found {RNA.__version__}")

    for temperature_index, temperature in enumerate(args.temperatures):
        pool_context = (
            ProcessPoolExecutor(
                max_workers=args.vienna_workers,
                initializer=init_vienna_worker,
                initargs=(temperature,),
            )
            if args.reference in ("vienna", "both")
            else nullcontext(None)
        )
        legacy = EnergyCalculator(
            temperature=temperature,
            model="mathews2004",
            threads=args.threads,
        ) if args.reference in ("legacy", "both") else None
        calculator = DimerEnergyCalculator(
            temperature=temperature,
            threads=args.threads,
            hairpin_mode=hairpin_mode,
        )

        with pool_context as vienna_pool:
            for tiling_index, tiling in enumerate(tilings):
                oligos = tiling["oligos"]
                matrix = calculator.matrix(oligos)
                if matrix.shape != (len(oligos), len(oligos)):
                    raise AssertionError(
                        f"Tiling {tiling_index}: unexpected matrix shape {matrix.shape}"
                    )
                if not np.array_equal(matrix, matrix.T, equal_nan=True):
                    raise AssertionError(f"Tiling {tiling_index}: dimer matrix is not symmetric")

                first_hairpins = calculator.precompute_hairpins(oligos[0])
                second_hairpins = calculator.precompute_hairpins(oligos[-1])
                direct = calculator.energy(
                    oligos[0],
                    oligos[-1],
                    first_hairpins=first_hairpins,
                    second_hairpins=second_hairpins,
                )
                if not np.isclose(direct, matrix[0, -1], rtol=0.0, atol=1e-6):
                    raise AssertionError(
                        f"Tiling {tiling_index}: direct energy differs from matrix cell"
                    )

                cells = (
                    temperature_index,
                    tiling_index,
                    slice(0, len(oligos)),
                    slice(0, len(oligos)),
                )
                matrices[cells] = matrix

                if args.reference in ("legacy", "both"):
                    l_mat = legacy.matrix(oligos, oligos)
                    legacy_matrices[cells] = l_mat
                    error_vs_legacy[cells] = matrix - l_mat

                if args.reference in ("vienna", "both"):
                    v_mat = vienna_matrix(oligos, vienna_pool)
                    vienna_matrices[cells] = v_mat
                    error_vs_vienna[cells] = matrix - v_mat

                row = {
                    "temperature_c": temperature,
                    "tiling": tiling_index,
                    "oligo_count": len(oligos),
                    "unordered_pairs": len(oligos) * (len(oligos) + 1) // 2,
                }
                for label, errors in (("vienna", error_vs_vienna), ("legacy", error_vs_legacy)):
                    values = errors[temperature_index, tiling_index, :len(oligos), :len(oligos)]
                    if np.isfinite(values).any():
                        row[f"{label}_max_abs_error"] = float(np.nanmax(np.abs(values)))
                        row[f"{label}_mean_abs_error"] = float(np.nanmean(np.abs(values)))
                    else:
                        row[f"{label}_max_abs_error"] = ""
                        row[f"{label}_mean_abs_error"] = ""
                summary.append(row)
                print(
                    f"[{hairpin_mode}] {temperature:g} C: tiling {tiling_index + 1}/{len(tilings)} "
                    f"({len(oligos)} oligos)",
                    flush=True,
                )

    return matrices, vienna_matrices, legacy_matrices, error_vs_vienna, error_vs_legacy, summary


def compare(args):
    tilings = load_oligo_sets(args.tilings, args.cases)
    oligo_counts = np.asarray([len(tiling["oligos"]) for tiling in tilings], dtype=np.int16)

    modes = ["fast", "full"] if args.hairpin_mode == "both" else [args.hairpin_mode]

    payload = {
        "temperatures": np.asarray(args.temperatures, dtype=np.float32),
        "oligo_counts": oligo_counts,
        "tilings_json": np.asarray(json.dumps(tilings)),
    }

    all_summaries = []

    for mode in modes:
        matrices, v_matrices, l_matrices, v_err, l_err, summary = compare_for_mode(args, tilings, mode)
        payload[f"dimer_matrices_{mode}"] = matrices
        if v_matrices is not None:
            payload[f"vienna_matrices_{mode}"] = v_matrices
            payload[f"error_vs_vienna_{mode}"] = v_err
        if l_matrices is not None:
            payload[f"legacy_matrices_{mode}"] = l_matrices
            payload[f"error_vs_legacy_{mode}"] = l_err

        for row in summary:
            row_with_mode = {"hairpin_mode": mode, **row}
            all_summaries.append(row_with_mode)

        for label, errors in (("ViennaRNA", v_err), ("legacy matrix", l_err)):
            finite = np.abs(errors[np.isfinite(errors)])
            if finite.size:
                maximum = float(finite.max())
                print(f"[{mode}] {label}: max |error|={maximum:.4f}, mean |error|={finite.mean():.4f} kcal/mol")
                if args.tolerance is not None and maximum > args.tolerance:
                    raise SystemExit(
                        f"[{mode}] {label} maximum error {maximum:.4f} exceeds tolerance {args.tolerance:.4f}"
                    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **payload)

    summary_path = args.output.with_suffix(".summary.csv")
    fields = [
        "hairpin_mode", "temperature_c", "tiling", "oligo_count", "unordered_pairs",
        "vienna_max_abs_error", "vienna_mean_abs_error",
        "legacy_max_abs_error", "legacy_mean_abs_error",
    ]
    with summary_path.open("w", encoding="ascii", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=fields)
        writer.writeheader()
        writer.writerows(all_summaries)
    print(f"Saved energy matrices and errors to {args.output}")
    print(f"Saved per-tiling summary to {summary_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", choices=("vienna", "legacy", "both"), default="both")
    parser.add_argument("--tilings", type=Path, default=DEFAULT_TILINGS)
    parser.add_argument("--cases", type=int, default=100)
    parser.add_argument("--output", type=Path, default=Path("test_results/dimer_matrix_errors_37_60.npz"))
    parser.add_argument("--temperatures", type=float, nargs="+", default=[37.0, 60.0])
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--vienna-workers", type=int, default=8)
    parser.add_argument("--hairpin-mode", choices=("fast", "full", "both"), default="both")
    parser.add_argument("--tolerance", type=float)
    args = parser.parse_args()
    if args.cases < 1:
        parser.error("--cases must be positive")
    if any(temperature <= -273.15 for temperature in args.temperatures):
        parser.error("--temperatures must be well above absolute zero")
    compare(args)


if __name__ == "__main__":
    main()
