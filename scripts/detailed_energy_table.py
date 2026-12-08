"""
1) Finds all cells with |fast_error| > 5 kcal/mol vs ViennaRNA mfe_dimer().
2) For each such pair of oligos (first, second), calculates monomer MFE energies
   for individual strands (mfe(1) and mfe(2)) using ViennaRNA.
3) Computes sum_mfe = mfe(1) + mfe(2).
4) Computes energy difference: dimer_energy (mfe_dimer) - sum_mfe.
5) Builds and outputs a comprehensive pandas DataFrame table containing all these energies,
   differences, and errors, and saves it to CSV.
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import RNA

BASE_DIR = Path(__file__).resolve().parents[1]
NPZ_PATH = BASE_DIR / "test_results" / "dimer_matrix_errors_37_60.npz"
OUT_DETAIL_CSV = BASE_DIR / "test_results" / "analysis" / "detailed_mfe_errors_gt_5.csv"
OUT_DETAIL_CSV.parent.mkdir(parents=True, exist_ok=True)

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

    records = []

    for t_idx, temp in enumerate(temperatures):
        temp_val = float(temp)
        RNA.params_load_DNA_Mathews2004()
        md = RNA.md()
        md.temperature = temp_val
        md.min_loop_size = 0

        for tiling_idx, tiling in enumerate(tilings):
            n = oligo_counts[tiling_idx]
            sub_err = errs[t_idx, tiling_idx, :n, :n]
            mask = np.abs(sub_err) > 5.0
            if not mask.any():
                continue

            oligos = tiling["oligos"]
            sub_dimer = dimer_mats[t_idx, tiling_idx, :n, :n]
            sub_vienna = vienna_mats[t_idx, tiling_idx, :n, :n]

            indices = np.argwhere(mask)
            for i, j in indices:
                first = oligos[i]
                second = oligos[j]

                fc1 = RNA.fold_compound(first, md)
                mfe1 = fc1.mfe()[1]

                fc2 = RNA.fold_compound(second, md)
                mfe2 = fc2.mfe()[1]

                sum_mfe = mfe1 + mfe2
                v_dimer = float(sub_vienna[i, j])
                fast_dimer = float(sub_dimer[i, j])
                err = float(sub_err[i, j])

                dimer_minus_sum = v_dimer - sum_mfe

                records.append({
                    "temperature": temp_val,
                    "tiling_idx": tiling_idx,
                    "i": int(i),
                    "j": int(j),
                    "oligo_1": first,
                    "oligo_2": second,
                    "fast_energy": fast_dimer,
                    "vienna_mfe_dimer": v_dimer,
                    "fast_error": err,
                    "abs_fast_error": abs(err),
                    "mfe_strand_1": mfe1,
                    "mfe_strand_2": mfe2,
                    "sum_mfe": sum_mfe,
                    "vienna_dimer_minus_sum_mfe": dimer_minus_sum
                })

    df = pd.DataFrame(records)
    df = df.sort_values(by="abs_fast_error", ascending=False).reset_index(drop=True)

    df.to_csv(OUT_DETAIL_CSV, index=False, encoding="utf-8")
    print(f"[ok] Saved detailed pandas table with {len(df)} rows to {OUT_DETAIL_CSV}")
    
    print("\nTop 10 rows of the detailed energy table:")
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 1000)
    print(df.head(10))

if __name__ == "__main__":
    main()
