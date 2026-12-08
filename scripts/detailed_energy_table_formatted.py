"""
Re-exports detailed_mfe_errors_gt_5.csv with clean, rounded float values (2 decimal places)
for better readability and clean CSV formatting.
"""

from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
CSV_PATH = BASE_DIR / "test_results" / "analysis" / "detailed_mfe_errors_gt_5.csv"

def main():
    if not CSV_PATH.is_file():
        raise RuntimeError(f"File not found at {CSV_PATH}")

    df = pd.read_csv(CSV_PATH)
    
    # Round energy and error columns to 2 decimal places for neat CSV output
    float_cols = ["fast_energy", "vienna_mfe_dimer", "fast_error", "abs_fast_error", "mfe_strand_1", "mfe_strand_2", "sum_mfe", "vienna_dimer_minus_sum_mfe"]
    for col in float_cols:
        if col in df.columns:
            df[col] = df[col].round(2)

    df.to_csv(CSV_PATH, index=False, encoding="utf-8")
    print(f"[ok] Formatted and cleaned CSV saved to {CSV_PATH}")
    
    # Print formatted head
    print("\nFormatted preview:")
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 1000)
    print(df.head(10))

if __name__ == "__main__":
    main()
