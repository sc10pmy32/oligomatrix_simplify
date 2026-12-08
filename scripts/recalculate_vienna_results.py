#!/usr/bin/env python3
"""Recalculate >5 kcal/mol error pairs and selected full matrices via ViennaRNA mfe_dimer()."""

from __future__ import annotations

import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import RNA

BASE_DIR = Path(__file__).resolve().parents[1]
NPZ_PATH = BASE_DIR / "test_results" / "dimer_matrix_errors_37_60.npz"
ANALYSIS_DIR = BASE_DIR / "test_results" / "analysis"
MATRICES_DIR = ANALYSIS_DIR / "matrices"

TARGET_MATRICES = [
    (37.0, 65),  # max |error| = 7.0000 kcal/mol
    (37.0, 13),  # max |error| = 6.5000 kcal/mol
    (60.0, 74),  # max |error| = 5.0300 kcal/mol (only matrix with |error| > 5 at 60 C)
]

PAIR_FIELDNAMES = [
    "temperature_c",
    "tiling",
    "oligo_i",
    "oligo_j",
    "is_homodimer",
    "seq_i",
    "seq_j",
    "vienna_energy_kcal_mol",
    "error_kcal_mol",
    "abs_error_kcal_mol",
    "my_energy_kcal_mol",
    "vienna_structure",
]

_VIENNA_MODEL = None


def init_vienna_worker(temperature: float) -> None:
    global _VIENNA_MODEL
    RNA.params_load_DNA_Mathews2004()
    _VIENNA_MODEL = RNA.md()
    _VIENNA_MODEL.temperature = float(temperature)
    _VIENNA_MODEL.min_loop_size = 0


def eval_mfe_dimer(pair: tuple[str, str]) -> tuple[str, float]:
    seq_i, seq_j = pair
    structure, energy = RNA.fold_compound(f"{seq_i}&{seq_j}", _VIENNA_MODEL).mfe_dimer()
    return structure, float(energy)


def write_square_matrix_csv(path: Path, matrix: np.ndarray) -> None:
    n = matrix.shape[0]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["oligo_idx"] + [f"oligo_{j}" for j in range(n)])
        for i in range(n):
            writer.writerow([f"oligo_{i}"] + [f"{float(matrix[i, j]):.6f}" for j in range(n)])


def recalculate_gt5_pairs(
    temps: np.ndarray,
    error_vs_vienna: np.ndarray,
    oligo_counts: np.ndarray,
    tilings: list[dict],
) -> list[dict]:
    gt5_rows: list[dict] = []

    for t_idx, temp in enumerate(temps):
        temp_val = float(temp)
        tasks = []
        meta = []
        for k, n_raw in enumerate(oligo_counts):
            n = int(n_raw)
            oligos = tilings[k]["oligos"]
            err_mat = error_vs_vienna[t_idx, k, :n, :n]
            for i in range(n):
                for j in range(i, n):
                    err = float(err_mat[i, j])
                    if abs(err) > 5.0:
                        tasks.append((oligos[i], oligos[j]))
                        meta.append((temp_val, k, i, j, oligos[i], oligos[j], err))

        if not tasks:
            continue

        with ProcessPoolExecutor(
            max_workers=8,
            initializer=init_vienna_worker,
            initargs=(temp_val,),
        ) as pool:
            results = list(pool.map(eval_mfe_dimer, tasks, chunksize=8))

        for (t_val, k, i, j, seq_i, seq_j, err), (struct, v_energy) in zip(meta, results):
            my_energy = v_energy + err
            gt5_rows.append(
                {
                    "temperature_c": t_val,
                    "tiling": k,
                    "oligo_i": i,
                    "oligo_j": j,
                    "is_homodimer": i == j,
                    "seq_i": seq_i,
                    "seq_j": seq_j,
                    "vienna_energy_kcal_mol": v_energy,
                    "error_kcal_mol": err,
                    "abs_error_kcal_mol": abs(err),
                    "my_energy_kcal_mol": my_energy,
                    "vienna_structure": struct,
                }
            )

    out_csv = ANALYSIS_DIR / "recalculated_gt5_pairs.csv"
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=PAIR_FIELDNAMES)
        writer.writeheader()
        writer.writerows(gt5_rows)
    print(f"[ok] {out_csv} ({len(gt5_rows)} pairs)")
    return gt5_rows


def recalculate_target_matrices(
    temps: np.ndarray,
    error_vs_vienna: np.ndarray,
    oligo_counts: np.ndarray,
    tilings: list[dict],
    gt5_lookup: dict[tuple[float, int, int, int], dict],
) -> None:
    MATRICES_DIR.mkdir(parents=True, exist_ok=True)
    npz_payload: dict[str, np.ndarray] = {}

    for target_temp, tiling_idx in TARGET_MATRICES:
        t_matches = np.where(np.isclose(temps, target_temp))[0]
        if len(t_matches) != 1:
            raise ValueError(f"Temperature {target_temp} not found uniquely in {temps}")
        t_idx = int(t_matches[0])

        n = int(oligo_counts[tiling_idx])
        oligos = tilings[tiling_idx]["oligos"]
        if len(oligos) != n:
            raise AssertionError(f"Expected {n} oligos, got {len(oligos)}")

        error_matrix = error_vs_vienna[t_idx, tiling_idx, :n, :n].astype(np.float64)
        if not np.all(np.isfinite(error_matrix)):
            raise AssertionError(
                f"Non-finite values in error_matrix for T={target_temp}, tiling={tiling_idx}"
            )

        pairs_ij = [(i, j) for i in range(n) for j in range(n)]
        seq_pairs = [(oligos[i], oligos[j]) for i, j in pairs_ij]

        with ProcessPoolExecutor(
            max_workers=8,
            initializer=init_vienna_worker,
            initargs=(target_temp,),
        ) as pool:
            results = list(pool.map(eval_mfe_dimer, seq_pairs, chunksize=32))

        vienna_matrix = np.zeros((n, n), dtype=np.float64)
        pair_rows = []
        for (i, j), (struct, v_energy) in zip(pairs_ij, results):
            vienna_matrix[i, j] = v_energy
            if i <= j:
                err = float(error_matrix[i, j])
                my_energy = v_energy + err
                pair_rows.append(
                    {
                        "temperature_c": float(target_temp),
                        "tiling": tiling_idx,
                        "oligo_i": i,
                        "oligo_j": j,
                        "is_homodimer": i == j,
                        "seq_i": oligos[i],
                        "seq_j": oligos[j],
                        "vienna_energy_kcal_mol": v_energy,
                        "error_kcal_mol": err,
                        "abs_error_kcal_mol": abs(err),
                        "my_energy_kcal_mol": my_energy,
                        "vienna_structure": struct,
                    }
                )
                key = (float(target_temp), tiling_idx, i, j)
                if key in gt5_lookup:
                    if not np.isclose(
                        my_energy, gt5_lookup[key]["my_energy_kcal_mol"], rtol=0.0, atol=1e-9
                    ):
                        raise AssertionError(f"Mismatch with gt5 table for {key}")

        my_matrix = vienna_matrix + error_matrix

        if not np.allclose(my_matrix, my_matrix.T, rtol=0.0, atol=1e-5):
            max_asym = float(np.max(np.abs(my_matrix - my_matrix.T)))
            raise AssertionError(f"my_matrix is not symmetric (max_asym={max_asym})")
        if not np.allclose(my_matrix - vienna_matrix, error_matrix, rtol=0.0, atol=1e-12):
            raise AssertionError("my_matrix - vienna_matrix != error_matrix")

        tag = f"T{int(round(target_temp))}_tiling{tiling_idx}"
        my_csv = MATRICES_DIR / f"{tag}_my_energy_matrix.csv"
        v_csv = MATRICES_DIR / f"{tag}_vienna_matrix.csv"
        e_csv = MATRICES_DIR / f"{tag}_error_matrix.csv"
        p_csv = MATRICES_DIR / f"{tag}_pairs.csv"

        write_square_matrix_csv(my_csv, my_matrix)
        write_square_matrix_csv(v_csv, vienna_matrix)
        write_square_matrix_csv(e_csv, error_matrix)

        with p_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=PAIR_FIELDNAMES)
            writer.writeheader()
            writer.writerows(pair_rows)

        npz_payload[f"{tag}_vienna"] = vienna_matrix
        npz_payload[f"{tag}_error"] = error_matrix
        npz_payload[f"{tag}_my_energy"] = my_matrix
        npz_payload[f"{tag}_oligos"] = np.asarray(oligos)

        print(
            f"[ok] {tag}: shape={my_matrix.shape}, pairs={len(pair_rows)}, "
            f"max|err|={np.max(np.abs(error_matrix)):.4f}, "
            f"vienna_range=[{vienna_matrix.min():.2f}, {vienna_matrix.max():.2f}], "
            f"my_range=[{my_matrix.min():.2f}, {my_matrix.max():.2f}]"
        )

    npz_out = MATRICES_DIR / "recalculated_top_matrices.npz"
    np.savez_compressed(npz_out, **npz_payload)
    print(f"[ok] {npz_out}")


def main() -> None:
    if RNA.__version__ != "2.8.0":
        raise RuntimeError(f"Expected ViennaRNA 2.8.0, found {RNA.__version__}")

    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    z = np.load(NPZ_PATH)
    temps = z["temperatures"].astype(float)
    error_vs_vienna = z["error_vs_vienna"]
    oligo_counts = z["oligo_counts"].astype(int)
    tilings = json.loads(str(z["tilings_json"]))

    gt5_rows = recalculate_gt5_pairs(temps, error_vs_vienna, oligo_counts, tilings)
    gt5_lookup = {
        (r["temperature_c"], r["tiling"], r["oligo_i"], r["oligo_j"]): r for r in gt5_rows
    }
    recalculate_target_matrices(temps, error_vs_vienna, oligo_counts, tilings, gt5_lookup)


if __name__ == "__main__":
    main()
