"""
Benchmark script comparing execution time for:
1) oligomatrix DimerEnergyCalculator (hairpin_mode='fast')
2) oligomatrix DimerEnergyCalculator (hairpin_mode='full')
3) ViennaRNA mfe_dimer() (using ProcessPoolExecutor with 8 workers)

Accepts --cases parameter, runs over test cases at T = 37 C,
measures total and per-case average time (including precomputing hairpins where applicable),
and records results into an output benchmark results file.
"""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import RNA

BASE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_TILINGS = BASE_DIR / "scripts/data/duplex_vienna_cases.csv"
OUT_BENCH = BASE_DIR / "test_results/benchmark_speed_results.json"

# Load oligomatrix python extension
ext = BASE_DIR / "target/release/liboligomatrix.so"
if not ext.is_file():
    raise RuntimeError("Build the Python extension with `cargo build --release --features python --lib` first.")
spec = importlib.util.spec_from_file_location("oligomatrix", ext)
mod = importlib.util.module_from_spec(spec)
sys.modules["oligomatrix"] = mod
spec.loader.exec_module(mod)
DimerEnergyCalculator = mod.DimerEnergyCalculator


def init_vienna_worker(temperature):
    global _VIENNA_MODEL
    RNA.params_load_DNA_Mathews2004()
    _VIENNA_MODEL = RNA.md()
    _VIENNA_MODEL.temperature = temperature
    _VIENNA_MODEL.min_loop_size = 0


def vienna_energy(pair):
    first, second = pair
    return RNA.fold_compound(f"{first}&{second}", _VIENNA_MODEL).mfe_dimer()[1]


def load_oligo_sets(path, count):
    import csv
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
            result.append(oligos)
    if not result:
        raise ValueError(f"{path} contains no tilings")
    return result


def benchmark(args):
    oligo_sets = load_oligo_sets(args.tilings, args.cases)
    temperature = args.temperature
    threads = args.threads
    vienna_workers = args.vienna_workers

    print(f"Running benchmark with {len(oligo_sets)} cases at T = {temperature} °C...")

    results = {}

    # --- 1. oligomatrix fast mode ---
    print("Benchmarking oligomatrix (hairpin_mode='fast')...", flush=True)
    calc_fast = DimerEnergyCalculator(temperature=temperature, threads=threads, hairpin_mode="fast")
    start_time = time.perf_counter()
    for oligos in oligo_sets:
        _ = [calc_fast.precompute_hairpins(ol) for ol in oligos]
        _ = calc_fast.matrix(oligos)
    elapsed_fast = time.perf_counter() - start_time
    results["oligomatrix_fast"] = {
        "total_time_sec": elapsed_fast,
        "avg_time_per_case_sec": elapsed_fast / len(oligo_sets)
    }

    # --- 2. oligomatrix full mode ---
    print("Benchmarking oligomatrix (hairpin_mode='full')...", flush=True)
    calc_full = DimerEnergyCalculator(temperature=temperature, threads=threads, hairpin_mode="full")
    start_time = time.perf_counter()
    for oligos in oligo_sets:
        _ = [calc_full.precompute_hairpins(ol) for ol in oligos]
        _ = calc_full.matrix(oligos)
    elapsed_full = time.perf_counter() - start_time
    results["oligomatrix_full"] = {
        "total_time_sec": elapsed_full,
        "avg_time_per_case_sec": elapsed_full / len(oligo_sets)
    }

    # --- 3. ViennaRNA mfe_dimer() ---
    print(f"Benchmarking ViennaRNA mfe_dimer() with {vienna_workers} workers (flat map over all pairs)...", flush=True)
    if RNA.__version__ != "2.8.0":
        print(f"Warning: Expected ViennaRNA 2.8.0, found {RNA.__version__}")

    # Collect all pairs across all cases into a single flat list for true global parallel map
    all_pairs = []
    case_pair_counts = []
    for oligos in oligo_sets:
        pairs = [(first, second) for first in oligos for second in oligos]
        case_pair_counts.append(len(pairs))
        all_pairs.extend(pairs)

    start_time = time.perf_counter()
    with ProcessPoolExecutor(max_workers=vienna_workers, initializer=init_vienna_worker, initargs=(temperature,)) as executor:
        list(executor.map(vienna_energy, all_pairs, chunksize=32))
    elapsed_vienna = time.perf_counter() - start_time

    results["vienna_mfe_dimer"] = {
        "total_time_sec": elapsed_vienna,
        "avg_time_per_case_sec": elapsed_vienna / len(oligo_sets)
    }

    # Print summary
    print("\n--- BENCHMARK RESULTS ---")
    for method, metrics in results.items():
        print(f"{method:25s} | Total: {metrics['total_time_sec']:.4f} s | Avg per case: {metrics['avg_time_per_case_sec']:.4f} s")

    OUT_BENCH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_BENCH.open("w", encoding="utf-8") as f:
        json.dump({
            "cases": args.cases,
            "temperature_c": temperature,
            "threads": threads,
            "vienna_workers": vienna_workers,
            "results": results
        }, f, indent=2)
    print(f"\n[ok] Saved benchmark report to {OUT_BENCH}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=int, default=10, help="Number of cases to benchmark")
    parser.add_argument("--temperature", type=float, default=37.0, help="Temperature in Celsius")
    parser.add_argument("--threads", type=int, default=8, help="Threads for oligomatrix")
    parser.add_argument("--vienna-workers", type=int, default=8, help="Process workers for ViennaRNA")
    parser.add_argument("--tilings", type=Path, default=DEFAULT_TILINGS)
    args = parser.parse_args()
    benchmark(args)


if __name__ == "__main__":
    main()
