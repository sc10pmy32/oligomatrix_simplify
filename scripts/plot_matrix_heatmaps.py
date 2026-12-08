#!/usr/bin/env python3
"""
Generate heatmap visual comparisons and tables with color-coding and highlighted error cells
for top error matrices:
- ViennaRNA mfe_dimer()
- oligomatrix hairpin_mode="fast"
- oligomatrix hairpin_mode="full"
- Errors vs ViennaRNA (|error| > 5 highlighted with borders & markers)
"""

from __future__ import annotations

import csv
import importlib.util
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.colors import Normalize
import numpy as np

BASE_DIR = Path(__file__).resolve().parents[1]
MATRICES_DIR = BASE_DIR / "test_results" / "analysis" / "matrices"
PLOTS_DIR = BASE_DIR / "test_results" / "analysis" / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

# Load oligomatrix
ext = BASE_DIR / "target" / "release" / "liboligomatrix.so"
spec = importlib.util.spec_from_file_location("oligomatrix", ext)
mod = importlib.util.module_from_spec(spec)
sys.modules["oligomatrix"] = mod
spec.loader.exec_module(mod)
DimerEnergyCalculator = mod.DimerEnergyCalculator

DATA = np.load(MATRICES_DIR / "recalculated_top_matrices.npz")
TARGETS = [
    ("T37_tiling65", 37.0, "T = 37 °C, Tiling 65 (max |err| fast = 7.0 kcal/mol)"),
    ("T37_tiling13", 37.0, "T = 37 °C, Tiling 13 (max |err| fast = 6.5 kcal/mol)"),
    ("T60_tiling74", 60.0, "T = 60 °C, Tiling 74 (max |err| fast = 5.03 kcal/mol)"),
]


def render_comparison_plot(tag: str, temp: float, title_desc: str) -> None:
    oligos = [str(s) for s in DATA[f"{tag}_oligos"]]
    n = len(oligos)
    vienna = DATA[f"{tag}_vienna"]

    calc_fast = DimerEnergyCalculator(temperature=temp, threads=0, hairpin_mode="fast")
    calc_full = DimerEnergyCalculator(temperature=temp, threads=0, hairpin_mode="full")

    my_fast = calc_fast.matrix(oligos).astype(np.float64)
    my_full = calc_full.matrix(oligos).astype(np.float64)

    err_fast = my_fast - vienna
    err_full = my_full - vienna

    # Save full matrices to CSV
    for name, mat in [("fast_matrix", my_fast), ("full_matrix", my_full), ("error_full", err_full)]:
        csv_path = MATRICES_DIR / f"{tag}_{name}.csv"
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["oligo_idx"] + [f"oligo_{j}" for j in range(n)])
            for i in range(n):
                w.writerow([f"oligo_{i}"] + [f"{mat[i, j]:.6f}" for j in range(n)])

    # Determine unified color range for energies
    vmin_e = min(vienna.min(), my_fast.min(), my_full.min())
    vmax_e = max(vienna.max(), my_fast.max(), my_full.max())

    # Error range symmetric around 0
    max_err = max(np.max(np.abs(err_fast)), np.max(np.abs(err_full)))
    err_lim = max(8.0, np.ceil(max_err))

    # Figure: 2 rows x 3 columns
    # Row 1: Energy Matrices (Vienna, Fast, Full)
    # Row 2: Errors & Differences (Error Fast, Error Full, Diff Full - Fast)
    fig, axes = plt.subplots(2, 3, figsize=(22, 14), constrained_layout=True)
    fig.suptitle(f"Matrix Energy & Error Analysis: {title_desc}\nHighlighted: red border = |error| > 5 kcal/mol", fontsize=15, fontweight="bold")

    cmap_energy = plt.cm.viridis
    norm_energy = Normalize(vmin=vmin_e, vmax=vmax_e)

    cmap_err = plt.cm.coolwarm
    norm_err = Normalize(vmin=-err_lim, vmax=err_lim)

    panels = [
        (axes[0, 0], vienna, norm_energy, cmap_energy, "ViennaRNA mfe_dimer() (kcal/mol)", None),
        (axes[0, 1], my_fast, norm_energy, cmap_energy, "oligomatrix hairpin_mode='fast' (kcal/mol)", err_fast),
        (axes[0, 2], my_full, norm_energy, cmap_energy, "oligomatrix hairpin_mode='full' (kcal/mol)", err_full),
        (axes[1, 0], err_fast, norm_err, cmap_err, f"Error (fast - Vienna) [MAE: {np.mean(np.abs(err_fast)):.2f}, Max: {np.max(np.abs(err_fast)):.2f}]", err_fast),
        (axes[1, 1], err_full, norm_err, cmap_err, f"Error (full - Vienna) [MAE: {np.mean(np.abs(err_full)):.2f}, Max: {np.max(np.abs(err_full)):.2f}]", err_full),
        (axes[1, 2], my_full - my_fast, norm_err, cmap_err, f"Difference (full - fast) [Mean: {np.mean(my_full - my_fast):.2f}, Max: {np.max(np.abs(my_full - my_fast)):.2f}]", None),
    ]

    for ax, mat, norm, cmap, title, err_for_highlight in panels:
        im = ax.imshow(mat, cmap=cmap, norm=norm, origin="upper")
        ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels([str(i) for i in range(n)], fontsize=8)
        ax.set_yticklabels([str(i) for i in range(n)], fontsize=8)
        ax.set_xlabel("Oligo index j", fontsize=9)
        ax.set_ylabel("Oligo index i", fontsize=9)

        # Highlight cells with |error| > 5 kcal/mol
        if err_for_highlight is not None:
            gt5_coords = np.argwhere(np.abs(err_for_highlight) > 5.0)
            for r, c in gt5_coords:
                rect = patches.Rectangle((c - 0.5, r - 0.5), 1, 1, linewidth=2.0, edgecolor="red", facecolor="none")
                ax.add_patch(rect)
                if r <= c:
                    ax.plot(c, r, marker="*", color="yellow", markersize=6)

        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.tick_params(labelsize=8)

    out_png = PLOTS_DIR / f"{tag}_energy_and_error_heatmap.png"
    plt.savefig(out_png, dpi=200)
    plt.close(fig)
    print(f"[ok] Saved heatmap: {out_png}")


def main() -> None:
    for tag, temp, desc in TARGETS:
        render_comparison_plot(tag, temp, desc)


if __name__ == "__main__":
    main()
