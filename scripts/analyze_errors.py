#!/usr/bin/env python3
import json, os, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.abspath(__file__))
NPZ = os.path.join(BASE, "test_results", "dimer_matrix_errors_37_60.npz")
OUT = os.path.join(BASE, "test_results", "analysis")
os.makedirs(OUT, exist_ok=True)

z = np.load(NPZ)
temps = z["temperatures"].astype(float)
err_v = z["error_vs_vienna"].astype(np.float64)
err_l = z["error_vs_legacy"].astype(np.float64)
oligo_counts = z["oligo_counts"].astype(int)

n_temps = len(temps)
n_tilings = err_v.shape[1]

valid_mask = np.zeros((n_tilings, 26, 26), dtype=bool)
for k in range(n_tilings):
    n = oligo_counts[k]
    iu, ju = np.triu_indices(n, k=1)
    valid_mask[k, iu, ju] = True

results = []
errors_gt5 = []

for t_idx, temp in enumerate(temps):
    for k in range(n_tilings):
        n = int(oligo_counts[k])
        mask = valid_mask[k]
        for comp_name, err_arr in (("vienna", err_v), ("legacy", err_l)):
            e = err_arr[t_idx, k]
            vals = e[mask]
            n_pairs = vals.size
            abs_vals = np.abs(vals)
            mae = float(np.mean(abs_vals))
            rmse = float(np.sqrt(np.mean(vals ** 2)))
            max_abs = float(np.max(abs_vals))
            results.append({
                "temperature_c": float(temp), "tiling": k, "comparison": comp_name,
                "oligo_count": n, "n_pairs": int(n_pairs),
                "mae_kcal_mol": mae, "rmse_kcal_mol": rmse,
                "max_abs_error_kcal_mol": max_abs,
            })
            gt5_idx = np.where(abs_vals > 5.0)[0]
            iu_all, ju_all = np.triu_indices(n, k=1)
            for pos in gt5_idx:
                errors_gt5.append({
                    "temperature_c": float(temp), "tiling": k, "comparison": comp_name,
                    "oligo_i": int(iu_all[pos]), "oligo_j": int(ju_all[pos]),
                    "error_kcal_mol": float(vals[pos]),
                    "abs_error_kcal_mol": float(abs_vals[pos]),
                })


# ---------- детальный CSV по тилингам ----------
detail_csv = os.path.join(OUT, "per_tiling_mae_rmse.csv")
with open(detail_csv, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=[
        "temperature_c", "tiling", "comparison", "oligo_count", "n_pairs",
        "mae_kcal_mol", "rmse_kcal_mol", "max_abs_error_kcal_mol",
    ])
    w.writeheader()
    for r in results:
        w.writerow(r)
print(f"[ok] {detail_csv} ({len(results)} строк)")

# ---------- агрегация по температуре и сравнению ----------
agg_csv = os.path.join(OUT, "summary_by_temp_comparison.csv")
with open(agg_csv, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow([
        "temperature_c", "comparison", "n_tilings", "total_pairs",
        "mean_mae_kcal_mol", "mean_rmse_kcal_mol",
        "max_mae_kcal_mol", "max_rmse_kcal_mol",
        "overall_mae_all_pairs_kcal_mol", "overall_rmse_all_pairs_kcal_mol",
        "n_errors_gt5",
    ])
    for t_idx, temp in enumerate(temps):
        for comp_name in ("vienna", "legacy"):
            sub = [r for r in results if r["temperature_c"] == temp and r["comparison"] == comp_name]
            n_til = len(sub)
            total_pairs = sum(r["n_pairs"] for r in sub)
            mean_mae = float(np.mean([r["mae_kcal_mol"] for r in sub]))
            mean_rmse = float(np.mean([r["rmse_kcal_mol"] for r in sub]))
            max_mae = float(max(r["mae_kcal_mol"] for r in sub))
            max_rmse = float(max(r["rmse_kcal_mol"] for r in sub))
            all_vals = []
            for r in sub:
                k = r["tiling"]
                e = err_v[t_idx, k] if comp_name == "vienna" else err_l[t_idx, k]
                all_vals.append(e[valid_mask[k]])
            all_vals = np.concatenate(all_vals)
            overall_mae = float(np.mean(np.abs(all_vals)))
            overall_rmse = float(np.sqrt(np.mean(all_vals ** 2)))
            n_gt5 = sum(1 for e in errors_gt5 if e["temperature_c"] == temp and e["comparison"] == comp_name)
            w.writerow([
                temp, comp_name, n_til, total_pairs,
                f"{mean_mae:.6f}", f"{mean_rmse:.6f}",
                f"{max_mae:.6f}", f"{max_rmse:.6f}",
                f"{overall_mae:.6f}", f"{overall_rmse:.6f}",
                n_gt5,
            ])
print(f"[ok] {agg_csv}")

# ---------- ошибки > 5 ----------
gt5_csv = os.path.join(OUT, "errors_gt5_kcal_mol.csv")
with open(gt5_csv, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=[
        "temperature_c", "tiling", "comparison", "oligo_i", "oligo_j",
        "error_kcal_mol", "abs_error_kcal_mol",
    ])
    w.writeheader()
    for e in errors_gt5:
        w.writerow(e)
print(f"[ok] {gt5_csv} ({len(errors_gt5)} ошибок > 5 ккал/моль)")

# ---------- графики ----------
def style_ax(ax):
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("tiling")
    ax.set_ylabel("kcal/mol")

fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharex=True)
for t_idx, temp in enumerate(temps):
    for comp_i, comp_name in enumerate(("vienna", "legacy")):
        ax = axes[t_idx, comp_i]
        xs, maes, rmses = [], [], []
        for k in range(n_tilings):
            r = results[t_idx * n_tilings * 2 + k * 2 + comp_i]
            xs.append(k); maes.append(r["mae_kcal_mol"]); rmses.append(r["rmse_kcal_mol"])
        ax.plot(xs, maes, marker="o", ms=3, label="MAE", color="tab:blue")
        ax.plot(xs, rmses, marker="s", ms=3, label="RMSE", color="tab:orange", alpha=0.7)
        ax.axhline(5.0, color="red", ls="--", lw=1, label="5 kcal/mol")
        ax.set_title(f"T = {temp:.0f} °C, новая − {comp_name}")
        ax.legend(fontsize=8); style_ax(ax)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "mae_rmse_per_tiling.png"), dpi=150); plt.close(fig)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
for t_idx, temp in enumerate(temps):
    for comp_i, comp_name in enumerate(("vienna", "legacy")):
        ax = axes[t_idx, comp_i]
        all_abs = []
        for k in range(n_tilings):
            e = (err_v if comp_name == "vienna" else err_l)[t_idx, k]
            all_abs.append(np.abs(e[valid_mask[k]]))
        all_abs = np.concatenate(all_abs)
        ax.hist(all_abs, bins=40, color="steelblue", edgecolor="black", alpha=0.8)
        ax.axvline(5.0, color="red", ls="--", lw=1.5, label="5 kcal/mol")
        n_gt5 = int((all_abs > 5.0).sum())
        ax.set_title(f"T = {temp:.0f} °C, {comp_name} | пар={all_abs.size}, >5={n_gt5}")
        ax.set_xlabel("|ошибка| ккал/моль"); ax.set_ylabel("количество пар")
        ax.legend(); ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "error_histograms.png"), dpi=150); plt.close(fig)

fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharey=True)
for t_idx, temp in enumerate(temps):
    for comp_i, comp_name in enumerate(("vienna", "legacy")):
        ax = axes[t_idx, comp_i]
        xs, maxes = [], []
        for k in range(n_tilings):
            r = results[t_idx * n_tilings * 2 + k * 2 + comp_i]
            xs.append(k); maxes.append(r["max_abs_error_kcal_mol"])
        colors = ["red" if m > 5.0 else "steelblue" for m in maxes]
        ax.bar(xs, maxes, color=colors, width=0.7)
        ax.axhline(5.0, color="black", ls="--", lw=1)
        ax.set_title(f"T = {temp:.0f} °C, {comp_name}")
        ax.set_xlabel("tiling"); ax.set_ylabel("max |ошибка| ккал/моль")
        ax.grid(True, alpha=0.3, axis="y")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "max_abs_error_per_tiling.png"), dpi=150); plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 6))
for t_idx, temp in enumerate(temps):
    for comp_name in ("vienna", "legacy"):
        xs, ys = [], []
        ci = 0 if comp_name == "vienna" else 1
        for k in range(n_tilings):
            r = results[t_idx * n_tilings * 2 + k * 2 + ci]
            xs.append(r["mae_kcal_mol"]); ys.append(r["rmse_kcal_mol"])
        ax.scatter(xs, ys, label=f"T={temp:.0f}°C {comp_name}", alpha=0.7, s=40)
ax.axvline(5.0, color="red", ls="--", lw=1); ax.axhline(5.0, color="red", ls="--", lw=1)
ax.set_xlabel("MAE ккал/моль"); ax.set_ylabel("RMSE ккал/моль")
ax.set_title("MAE vs RMSE по тилингам"); ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "mae_vs_rmse_scatter.png"), dpi=150); plt.close(fig)

# ---------- текстовый отчёт ----------
report = os.path.join(OUT, "report.txt")
lines = ["=== ОТЧЁТ ПО ОШИБКАМ МАТРИЦ СВЯЗЫВАНИЯ ДИВЕРОВ ===\n",
         f"Тилинги: {n_tilings}, температуры: {list(temps)} °C",
         "Сравнения: новая−vienna, новая−legacy",
         "Матрица 26×26, учитываются только пары i<j<oligo_count\n"]
for t_idx, temp in enumerate(temps):
    lines.append(f"--- T = {temp:.0f} °C ---")
    for comp_name in ("vienna", "legacy"):
        sub = [r for r in results if r["temperature_c"] == temp and r["comparison"] == comp_name]
        n_gt5 = sum(1 for e in errors_gt5 if e["temperature_c"] == temp and e["comparison"] == comp_name)
        all_vals = []
        for r in sub:
            k = r["tiling"]
            e = (err_v if comp_name == "vienna" else err_l)[t_idx, k]
            all_vals.append(e[valid_mask[k]])
        all_vals = np.concatenate(all_vals)
        overall_mae = float(np.mean(np.abs(all_vals)))
        overall_rmse = float(np.sqrt(np.mean(all_vals ** 2)))
        lines.append(
            f"  {comp_name}: tilings={len(sub)}, пар={all_vals.size}, "
            f"MAE={overall_mae:.4f}, RMSE={overall_rmse:.4f}, ошибок>5={n_gt5}"
        )
    lines.append("")
lines.append(f"Всего ошибок > 5 ккал/моль: {len(errors_gt5)}")
if errors_gt5:
    lines.append("Самые крупные:")
    for e in sorted(errors_gt5, key=lambda x: -x["abs_error_kcal_mol"])[:15]:
        lines.append(
            f"  T={e['temperature_c']:.0f} tiling={e['tiling']} {e['comparison']} "
            f"pair=({e['oligo_i']},{e['oligo_j']}) err={e['error_kcal_mol']:+.4f} |err|={e['abs_error_kcal_mol']:.4f}"
        )
with open(report, "w") as f:
    f.write("\n".join(lines) + "\n")
print(f"[ok] {report}")
print("\nГОТОВО. Все файлы в:", OUT)
