#!/usr/bin/env python3
"""
Generate an interactive styled HTML report displaying:
1. Recalculated >5 kcal/mol error pairs table with colors and highlighted error magnitudes.
2. Heatmap images side-by-side for the 3 target matrices (Vienna, fast, full, errors).
3. Full numerical tables for each matrix color-coded by energy value with error cells highlighted.
"""

from __future__ import annotations

import csv
from pathlib import Path
import numpy as np

BASE_DIR = Path(__file__).resolve().parents[1]
ANALYSIS_DIR = BASE_DIR / "test_results" / "analysis"
MATRICES_DIR = ANALYSIS_DIR / "matrices"
PLOTS_DIR = ANALYSIS_DIR / "plots"

GT5_CSV = ANALYSIS_DIR / "recalculated_gt5_pairs.csv"
NPZ_PATH = MATRICES_DIR / "recalculated_top_matrices.npz"


def val_to_color_energy(val: float, min_v: float, max_v: float) -> str:
    norm = (val - min_v) / (max_v - min_v + 1e-9)
    norm = max(0.0, min(1.0, norm))
    r = int(255 * (0.2 + 0.7 * norm))
    g = int(255 * (0.3 + 0.6 * (1.0 - abs(norm - 0.5) * 2)))
    b = int(255 * (0.5 + 0.4 * (1.0 - norm)))
    return f"rgb({r},{g},{b})"


def val_to_color_error(err: float) -> tuple[str, str]:
    abs_err = abs(err)
    if abs_err > 5.0:
        return "#ff4d4d", "#ffffff"
    elif abs_err > 3.0:
        return "#ffb84d", "#000000"
    elif abs_err > 1.5:
        return "#fff099", "#000000"
    else:
        return "#e6f2ff", "#000000"



def generate_html_report() -> None:
    gt5_rows = []
    with GT5_CSV.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            gt5_rows.append(r)

    z = np.load(NPZ_PATH)

    html_parts = ["""<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="utf-8">
<title>Отчёт: Пересчёт через ViennaRNA mfe_dimer и анализ ошибок</title>
<style>
  body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 30px; background: #f8f9fa; color: #212529; }
  h1, h2, h3 { color: #1a252f; }
  .badge { display: inline-block; padding: 4px 8px; border-radius: 4px; font-size: 12px; font-weight: bold; }
  .badge-danger { background: #dc3545; color: white; }
  .badge-warning { background: #ffc107; color: black; }
  .badge-info { background: #17a2b8; color: white; }
  table.matrix-table { border-collapse: collapse; margin-bottom: 25px; font-size: 11px; font-family: monospace; }
  table.matrix-table th, table.matrix-table td { padding: 4px 6px; text-align: right; border: 1px solid #ced4da; }
  table.matrix-table th { background: #e9ecef; position: sticky; top: 0; }
  .err-cell-gt5 { outline: 2px solid #dc3545; font-weight: bold; background: #ffcccc !important; color: #900 !important; }
  .table-container { overflow-x: auto; max-height: 600px; margin-bottom: 30px; background: white; padding: 10px; border-radius: 6px; box-shadow: 0 1px 3px rgba(0,0,0,0.1); }
  .plot-card { background: white; border-radius: 8px; padding: 20px; margin-bottom: 40px; box-shadow: 0 2px 6px rgba(0,0,0,0.08); }
  .plot-img { width: 100%; max-width: 1300px; border-radius: 4px; border: 1px solid #dee2e6; margin-top: 15px; }
  .legend-box { display: flex; gap: 15px; align-items: center; margin-bottom: 15px; font-size: 13px; }
  .legend-item { display: flex; align-items: center; gap: 6px; }
  .color-swatch { width: 16px; height: 16px; border-radius: 3px; display: inline-block; border: 1px solid #999; }
</style>
</head>
<body>
<h1>Отчёт по пересчёту пар с ошибкой &gt; 5 ккал/моль и ключевых матриц</h1>
<p>Расчёты выполнены через <b>ViennaRNA 2.8.0 <code>mfe_dimer()</code></b> (модель <code>DNA_Mathews2004</code>, <code>min_loop_size=0</code>), сравнение с <code>hairpin_mode='fast'</code> и <code>hairpin_mode='full'</code>.</p>

<div class="plot-card">
  <h2>1. Все ошибочные пары с |error| &gt; 5 ккал/моль (всего: 49 пар)</h2>
  <div class="table-container">
    <table class="matrix-table" style="font-size: 12px; width: 100%;">
      <thead>
        <tr>
          <th>T (°C)</th>
          <th>Тилинги</th>
          <th>Пара (i, j)</th>
          <th>Тип</th>
          <th>ViennaRNA mfe_dimer</th>
          <th>Ошибка</th>
          <th>Моя энергия</th>
          <th>Последовательность i</th>
          <th>Последовательность j</th>
          <th>Vienna структура</th>
        </tr>
      </thead>
      <tbody>
"""]

    for r in gt5_rows:
        t = float(r["temperature_c"])
        k = int(r["tiling"])
        i = int(r["oligo_i"])
        j = int(r["oligo_j"])
        homo = r["is_homodimer"] == "True"
        v_e = float(r["vienna_energy_kcal_mol"])
        err = float(r["error_kcal_mol"])
        my_e = float(r["my_energy_kcal_mol"])
        badge = '<span class="badge badge-warning">гомодимер</span>' if homo else '<span class="badge badge-info">гетеродимер</span>'
        html_parts.append(f"""        <tr>
          <td>{t:.0f}</td><td><b>{k}</b></td><td><b>({i}, {j})</b></td><td>{badge}</td>
          <td style="background:#e8f4f8;"><b>{v_e:.2f}</b></td>
          <td class="err-cell-gt5">+{err:.2f}</td>
          <td style="background:#f0f8ea;"><b>{my_e:.2f}</b></td>
          <td style="font-size:10px; word-break:break-all;">{r['seq_i']}</td>
          <td style="font-size:10px; word-break:break-all;">{r['seq_j']}</td>
          <td style="font-size:10px; word-break:break-all;">{r['vienna_structure']}</td>
        </tr>""")

    html_parts.append("""      </tbody></table></div></div>""")
