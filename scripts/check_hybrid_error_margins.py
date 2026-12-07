"""Plot paired minimum gaps for every hybrid/matrix error cell above a threshold."""

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from benchmark_hybrid_tilings import Segment, load_tilings, make_oligos

FIXTURE = Path("scripts/data/duplex_vienna_cases.csv")
TEMPERATURES = (37.0, 60.0)
ERROR_LIMIT = 5.0
GAPS = (5.0, 10.0)
TILING_LIMIT = 50
WORKERS = 8
COLORS = {"matrix": "#4477aa", "hybrid": "#ee6677"}


def compare_tiling(task):
    index, sequence, bounds = task
    import numpy as np
    from oligomatrix import energy_matrix, hybrid_matrix

    oligos = make_oligos(sequence, [Segment(start, end) for start, end in bounds])
    results = []
    for temperature in TEMPERATURES:
        matrix = energy_matrix(
            oligos, oligos, temperature=temperature, model="mathews2004", threads=1
        )
        for gap in GAPS:
            hybrid = hybrid_matrix(
                oligos, temperature=temperature, model="mathews2004",
                threads=1, gap=gap,
            )
            errors = np.abs(matrix.astype(np.float64) - hybrid.astype(np.float64))
            cells = []
            for i, j in zip(*np.where(np.triu(errors > ERROR_LIMIT))):
                allowed_matrix, allowed_hybrid = [], []
                if j:
                    allowed_matrix.append(abs(float(matrix[j - 1, j] - matrix[i, j])))
                    allowed_hybrid.append(abs(float(hybrid[j - 1, j] - hybrid[i, j])))
                if i + 1 < len(oligos):
                    allowed_matrix.append(abs(float(matrix[i, i + 1] - matrix[i, j])))
                    allowed_hybrid.append(abs(float(hybrid[i, i + 1] - hybrid[i, j])))
                cells.append({
                    "i": int(i),
                    "j": int(j),
                    "matrix_gap": min(allowed_matrix),
                    "hybrid_gap": min(allowed_hybrid),
                })
            results.append({
                "temperature": temperature,
                "gap": gap,
                "cells": cells,
            })
    return index, results


def write_plot(samples, gap):
    output = Path(
        f"test_results/hybrid/gap{int(gap)}_first50_error_cells_min_gaps.svg"
    )
    width, height = 1500, 800
    plot_width, plot_height, top = 650, 550, 100
    all_gaps = [
        gap
        for rows in samples.values()
        for cell in rows
        for gap in (cell["matrix_gap"], cell["hybrid_gap"])
    ]
    y_max = max(5, (int(max(all_gaps) / 5) + 1) * 5) if all_gaps else 5
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="750" y="32" text-anchor="middle" font-family="sans-serif" font-size="20">Paired minimum gaps for every gap={gap:g} error cell</text>',
        '<text x="750" y="56" text-anchor="middle" font-family="sans-serif" font-size="12">First 50 tilings; each pair is the same cell (i,j) with |Hybrid−Matrix| &gt; 5; sorted by Matrix gap ascending, then Hybrid gap descending</text>',
    ]

    for panel, temperature in enumerate(TEMPERATURES):
        cells = sorted(
            samples[temperature],
            key=lambda cell: (
                cell["matrix_gap"],
                -cell["hybrid_gap"],
                cell["tiling"],
                cell["i"],
                cell["j"],
            ),
        )
        left, bottom = 85 + panel * 680, top + plot_height
        parts.append(
            f'<text x="{left + plot_width / 2}" y="82" text-anchor="middle" '
            f'font-family="sans-serif" font-size="16">T={temperature:g} °C</text>'
        )
        for tick in range(6):
            value, y = y_max * tick / 5, bottom - plot_height * tick / 5
            parts.extend([
                f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_width}" y2="{y:.1f}" stroke="#ddd"/>',
                f'<text x="{left - 8}" y="{y + 4:.1f}" text-anchor="end" font-family="sans-serif" font-size="10">{value:g}</text>',
            ])
        slot = plot_width / max(1, len(cells))
        bar_width = max(0.1, slot * 0.43)
        for index, cell in enumerate(cells):
            center = left + slot * (index + 0.5)
            for series_index, series in enumerate(("matrix", "hybrid")):
                value = cell[f"{series}_gap"]
                bar_height = plot_height * value / y_max
                x = center + (series_index - 0.5) * bar_width
                y = bottom - bar_height
                parts.append(
                    f'<rect x="{x:.3f}" y="{y:.3f}" width="{bar_width:.3f}" '
                    f'height="{bar_height:.3f}" fill="{COLORS[series]}">'
                    f'<title>Tiling {cell["tiling"] + 1}, cell ({cell["i"]},{cell["j"]}); '
                    f'{series.capitalize()} minimum gap={value:.4f} kcal/mol; '
                    f'paired {("Matrix" if series == "hybrid" else "Hybrid")} gap='
                    f'{cell["hybrid_gap" if series == "matrix" else "matrix_gap"]:.4f}</title></rect>'
                )
        parts.extend([
            f'<line x1="{left}" y1="{top}" x2="{left}" y2="{bottom}" stroke="#333"/>',
            f'<line x1="{left}" y1="{bottom}" x2="{left + plot_width}" y2="{bottom}" stroke="#333"/>',
            f'<text x="{left + plot_width / 2}" y="{bottom + 40}" text-anchor="middle" font-family="sans-serif" font-size="11">Error cells, sorted by Matrix gap ascending</text>',
            f'<text x="{left - 48}" y="{top + plot_height / 2}" transform="rotate(-90 {left - 48} {top + plot_height / 2})" text-anchor="middle" font-family="sans-serif" font-size="11">Minimum gap (kcal/mol)</text>',
            f'<rect x="{left + 205}" y="{bottom + 58}" width="11" height="11" fill="{COLORS["matrix"]}"/>',
            f'<text x="{left + 222}" y="{bottom + 68}" font-family="sans-serif" font-size="10">Matrix</text>',
            f'<rect x="{left + 300}" y="{bottom + 58}" width="11" height="11" fill="{COLORS["hybrid"]}"/>',
            f'<text x="{left + 317}" y="{bottom + 68}" font-family="sans-serif" font-size="10">Hybrid</text>',
            f'<text x="{left + 390}" y="{bottom + 68}" font-family="sans-serif" font-size="10">n={len(cells)} cells</text>',
        ])
    parts.append("</svg>")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(parts), encoding="utf-8")


def main():
    sequence, tilings, _ = load_tilings(FIXTURE)
    tilings = tilings[:TILING_LIMIT]
    jobs = [
        (index, sequence, [(segment.start, segment.end) for segment in segments])
        for index, segments in enumerate(tilings)
    ]
    with ProcessPoolExecutor(
        max_workers=WORKERS, mp_context=get_context("spawn")
    ) as pool:
        results = sorted(pool.map(compare_tiling, jobs))

    samples = {
        (temperature, gap): []
        for temperature in TEMPERATURES
        for gap in GAPS
    }
    for tiling_index, rows in results:
        for row in rows:
            samples[(row["temperature"], row["gap"])].extend(
                dict(cell, tiling=tiling_index)
                for cell in row["cells"]
            )

    for gap in GAPS:
        gap_samples = {
            temperature: samples[(temperature, gap)]
            for temperature in TEMPERATURES
        }
        write_plot(gap_samples, gap)
        for temperature in TEMPERATURES:
            cells = gap_samples[temperature]
            print(
                f"gap={gap:g}, T={temperature:g} °C: {len(cells)} unique error cells, "
                "Matrix and Hybrid paired cell-for-cell"
            )
        print(
            f"Plot: test_results/hybrid/"
            f"gap{int(gap)}_first50_error_cells_min_gaps.svg"
        )


if __name__ == "__main__":
    main()
