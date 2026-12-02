"""Compare folding_simple with ViennaRNA duplexfold on saved tilings."""

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
from time import perf_counter

import RNA

from oligomatrix import duplex_fold_simple


DEFAULT_TILINGS = Path("scripts/data/duplex_vienna_cases.csv")
DEFAULT_RESULTS_DIR = Path("test_results/duplex_fold_simple")
TEMPERATURE = 37.0
MAX_INTERIOR_LIMITS = (15, 30)
MAX_ERROR_KCAL_MOL = 0.0051


def load_tilings(path):
    with path.open(encoding="ascii", newline="") as source:
        metadata_line = source.readline().strip()
        if not metadata_line.startswith("# "):
            raise ValueError(f"{path} is missing the tiling fixture metadata header")
        metadata = {}
        for item in metadata_line[2:].split(";"):
            key, value = item.strip().split("=", 1)
            metadata[key] = value
        rows = csv.DictReader(source)
        if rows.fieldnames != ["tiling", "target", "segments"]:
            raise ValueError(f"{path} has an unexpected tiling CSV header")
        sequence = None
        tilings = []
        for row in rows:
            index = int(row["tiling"])
            if index != len(tilings):
                raise ValueError(f"Unexpected tiling index {index}")
            if sequence is None:
                sequence = row["target"]
            elif row["target"] != sequence:
                raise ValueError("Fixture contains multiple target sequences")
            segments = [
                tuple(map(int, item.split(":")))
                for item in row["segments"].split("|")
            ]
            if not segments or segments[0][0] != 0 or segments[-1][1] != len(sequence):
                raise ValueError(f"Tiling {index} does not cover the target")
            if any(not (40 <= end - start <= 60) for start, end in segments):
                raise ValueError(f"Tiling {index} has an invalid oligo length")
            if any(not 20 <= segments[i - 1][1] - segments[i][0] <= 25
                   for i in range(1, len(segments))):
                raise ValueError(f"Tiling {index} has an invalid overlap")
            tilings.append(segments)

    if not tilings:
        raise ValueError(f"{path} contains no tilings")
    if int(metadata["cases"]) != len(tilings):
        raise ValueError("Fixture case count metadata does not match rows")
    if int(metadata["target_length"]) != len(sequence):
        raise ValueError("Fixture target_length metadata does not match target")
    return sequence, tilings


def reverse_complement(sequence):
    return sequence.translate(str.maketrans("ACGT", "TGCA"))[::-1]


def make_oligos(sequence, segments):
    return [
        sequence[start:end] if index % 2 == 0 else reverse_complement(sequence[start:end])
        for index, (start, end) in enumerate(segments)
    ]


def pairs_to_check(count):
    middle = count // 2
    return sorted(
        {
            (0, 0),
            (middle, middle),
            (count - 1, count - 1),
            (0, count - 1),
            (count - 1, 0),
            (0, 1),
            (1, 0),
            (middle, min(middle + 1, count - 1)),
            (min(middle + 1, count - 1), middle),
        }
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--name",
        help="Run folder name under test_results/duplex_fold_simple/ (default: current timestamp)",
    )
    parser.add_argument("--tilings", type=Path, default=DEFAULT_TILINGS)
    args = parser.parse_args()
    if args.name is not None and (
        not args.name or Path(args.name).name != args.name or args.name in {".", ".."}
    ):
        parser.error("--name must be a single folder name, not a path")
    run_name = args.name or datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_dir = DEFAULT_RESULTS_DIR / run_name
    if output_dir.exists():
        raise FileExistsError(f"Run output directory already exists: {output_dir}")

    if RNA.__version__ != "2.8.0":
        raise RuntimeError(f"Expected ViennaRNA 2.8.0, found {RNA.__version__}")
    RNA.params_load_DNA_Mathews2004()
    RNA.cvar.temperature = TEMPERATURE

    sequence, tilings = load_tilings(args.tilings)
    cases = 0
    vienna_duplexfold_seconds = 0.0
    results = {
        limit: {
            "mismatches": [],
            "maximum_absolute_error_kcal_mol": 0.0,
            "folding_simple_seconds": 0.0,
            "comparisons": [],
        }
        for limit in MAX_INTERIOR_LIMITS
    }
    for tiling_index, segments in enumerate(tilings):
        oligos = make_oligos(sequence, segments)
        for first_index, second_index in pairs_to_check(len(oligos)):
            first, second = oligos[first_index], oligos[second_index]
            started = perf_counter()
            expected = RNA.duplexfold(first, second).energy
            vienna_duplexfold_seconds += perf_counter() - started
            cases += 1
            for limit, result in results.items():
                started = perf_counter()
                actual = duplex_fold_simple(
                    first,
                    second,
                    temperature=TEMPERATURE,
                    model="mathews2004",
                    max_interior=limit,
                )
                result["folding_simple_seconds"] += perf_counter() - started
                error = abs(actual - expected)
                result["maximum_absolute_error_kcal_mol"] = max(
                    result["maximum_absolute_error_kcal_mol"], error
                )
                result["comparisons"].append(
                    {
                        "tiling": tiling_index,
                        "first_oligo_index": first_index,
                        "second_oligo_index": second_index,
                        "first_oligo": first,
                        "second_oligo": second,
                        "folding_simple_kcal_mol": actual,
                        "vienna_duplexfold_kcal_mol": expected,
                        "absolute_error_kcal_mol": error,
                        "within_tolerance": error <= MAX_ERROR_KCAL_MOL,
                    }
                )
                if error > MAX_ERROR_KCAL_MOL:
                    result["mismatches"].append(
                        (error, tiling_index, first_index, second_index, actual, expected)
                    )

    report = {
        "comparison": "folding_simple_vs_vienna_duplexfold",
        "tiling_fixture": str(args.tilings),
        "tiling_count": len(tilings),
        "temperature_celsius": TEMPERATURE,
        "model": "mathews2004",
        "max_interior_loop_limits": list(MAX_INTERIOR_LIMITS),
        "tolerance_kcal_mol": MAX_ERROR_KCAL_MOL,
        "compared_pairs": cases,
        "results_by_max_interior": {
            str(limit): {
                "maximum_absolute_error_kcal_mol": result[
                    "maximum_absolute_error_kcal_mol"
                ],
                "mismatch_count": len(result["mismatches"]),
                "passed": not result["mismatches"],
                "timings_seconds": {
                    "vienna_duplexfold": {
                        "total": vienna_duplexfold_seconds,
                        "average_per_pair": vienna_duplexfold_seconds / cases,
                    },
                    "folding_simple": {
                        "total": result["folding_simple_seconds"],
                        "average_per_pair": result["folding_simple_seconds"] / cases,
                    },
                },
                "comparisons": result["comparisons"],
            }
            for limit, result in results.items()
        },
    }
    output_dir.mkdir(parents=True, exist_ok=False)
    report_path = output_dir / "duplex_fold_simple_vs_duplexfold.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Compared {cases} pairs across {len(tilings)} saved tilings")
    for limit, result in results.items():
        print(
            f"max_interior={limit}: maximum absolute error "
            f"{result['maximum_absolute_error_kcal_mol']:.6f} kcal/mol; "
            f"{len(result['mismatches'])} mismatches"
        )
        print(
            "  ViennaRNA duplexfold: "
            f"{vienna_duplexfold_seconds:.6f} s total, "
            f"{vienna_duplexfold_seconds / cases:.6f} s/pair"
        )
        print(
            "  folding_simple: "
            f"{result['folding_simple_seconds']:.6f} s total, "
            f"{result['folding_simple_seconds'] / cases:.6f} s/pair"
        )
    print(f"JSON report saved to {report_path}")
    failed_results = [
        (limit, result)
        for limit, result in results.items()
        if result["mismatches"]
    ]
    for limit, result in failed_results:
        for error, tiling, first, second, actual, expected in sorted(
            result["mismatches"], reverse=True
        )[:10]:
            print(
                f"max_interior={limit}, tiling {tiling}, oligos {first}/{second}: "
                f"folding_simple={actual:.2f}, ViennaRNA={expected:.2f}, error={error:.6f}"
            )
    if failed_results:
        mismatch_counts = ", ".join(
            f"{limit}: {len(result['mismatches'])}"
            for limit, result in failed_results
        )
        raise SystemExit(f"Comparisons exceeded tolerance (mismatches by limit: {mismatch_counts})")
    print("Both loop limits are within tolerance.")


if __name__ == "__main__":
    main()
