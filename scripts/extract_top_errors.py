"""
1) Extracts all error cells with |error| > 5 kcal/mol (fast mode vs ViennaRNA)
   into a separate CSV file.
2) Selects top 4 cases (2 max errors at 37 C and 2 max errors at 60 C based on tiling max error).
"""

import json
from pathlib import Path
import numpy as np

BASE_DIR = Path(__file__).resolve().parents[1]
NPZ_PATH = BASE_DIR / "test_results" / "dimer_matrix_errors_37_60.npz"
OUT_CSV = BASE_DIR / "test_results" / "analysis" / "errors_gt_5_fast.csv"
OUT_CASES_JSON = BASE_DIR / "test_results" / "analysis" / "top_4_error_cases.json"
OUT_CSV.parent.mkdir(parents=True, exist_ok=True)

def main():
    if not NPZ_PATH.is_file():
        raise RuntimeError(f"NPZ file not found at {NPZ_PATH}.")

    z = np.load(NPZ_PATH)
    temperatures = z["temperatures"]
    tilings = json.loads(z["tilings_json"].item())
    oligo_counts = z["oligo_counts"]
    errs = z["error_vs_vienna_fast"]
    dimer_mats = z["dimer_matrices_fast"]
    vienna_mats = z["vienna_matrices_fast"]

    rows = []
    tiling_max_errors = []

    for t_idx, temp in enumerate(temperatures):
        for tiling_idx, tiling in enumerate(tilings):
            n = oligo_counts[tiling_idx]
            sub_err = errs[t_idx, tiling_idx, :n, :n]
            sub_dimer = dimer_mats[t_idx, tiling_idx, :n, :n]
            sub_vienna = vienna_mats[t_idx, tiling_idx, :n, :n]

            mask = np.abs(sub_err) > 5.0
            if mask.any():
                max_abs_err_tiling = float(np.nanmax(np.abs(sub_err)))
                tiling_max_errors.append((temp, tiling_idx, max_abs_err_tiling))

            indices = np.argwhere(mask)
            for i, j in indices:
                val_err = float(sub_err[i, j])
                val_fast = float(sub_dimer[i, j])
                val_vienna = float(sub_vienna[i, j])
                
                rows.append({
                    "temperature": temp,
                    "tiling_idx": tiling_idx,
                    "i": int(i),
                    "j": int(j),
                    "fast_energy": val_fast,
                    "vienna_energy": val_vienna,
                    "error": val_err,
                    "abs_error": abs(val_err),
                })

    import csv
    with OUT_CSV.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["temperature", "tiling_idx", "i", "j", "fast_energy", "vienna_energy", "error", "abs_error"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"[ok] Saved errors > 5 to {OUT_CSV} (total {len(rows)} cells found)")

    top_cases = []
    for temp in temperatures:
        temp_tilings = [item for item in tiling_max_errors if item[0] == temp]
        temp_tilings.sort(key=lambda x: x[2], reverse=True)
        
        selected = temp_tilings[:2] # top 2 per temperature
        for item in selected:
            t_val, tiling_idx, max_err = item
            # find cell coordinates for this max error
            sub_err = errs[list(temperatures).index(t_val), tiling_idx]
            i_idx, j_idx = np.unravel_index(np.nanargmax(np.abs(sub_err)), sub_err.shape)
            
            top_cases.append({
                "tag": f"T{int(t_val)}_tiling{tiling_idx}",
                "temperature": float(t_val),
                "tiling_idx": int(tiling_idx),
                "max_abs_error": float(max_err),
                "cell_i": int(i_idx),
                "cell_j": int(j_idx),
                "description": f"T = {t_val} °C, Tiling {tiling_idx} (max |err| fast = {max_err:.2f} kcal/mol)"
            })

    with OUT_CASES_JSON.open("w", encoding="utf-8") as f:
        json.dump(top_cases, f, indent=2)
    print(f"[ok] Saved top {len(top_cases)} cases to {OUT_CASES_JSON}")
    for tc in top_cases:
        print(f"  - {tc['tag']}: {tc['description']}")

if __name__ == "__main__":
    main()
