"""Generate alternating DNA oligo tilings and compare matrix APIs with ViennaRNA.

Example:
    python3 scripts/benchmark_hybrid_tilings.py --fasta target.fasta

The script requires the oligomatrix Python extension, NumPy, and ViennaRNA 2.8.0.
"""

import argparse
from dataclasses import dataclass
from html import escape
import json
from pathlib import Path
import random
import time

import RNA

import numpy as np

from oligomatrix import energy_matrix, hybrid_matrix


MIN_OLIGO_LENGTH = 40
MAX_OLIGO_LENGTH = 60
MIN_OVERLAP = 20
MAX_OVERLAP = 25
MAX_SAME_STRAND_GAP = 10
ERROR_THRESHOLD_KCAL_MOL = 0.2


@dataclass(frozen=True)
class Segment:
    start: int
    end: int

    @property
    def length(self):
        return self.end - self.start


def reverse_complement(sequence):
    return sequence.translate(str.maketrans("ACGT", "TGCA"))[::-1]


def random_target(length, seed):
    if length < MIN_OLIGO_LENGTH:
        raise ValueError(f"Random target length must be at least {MIN_OLIGO_LENGTH} nt")
    return "".join(random.Random(seed).choices("ACGT", k=length))


def read_fasta(path):
    records = []
    current = []
    for line in Path(path).read_text(encoding="ascii").splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if current:
                records.append("".join(current))
                current = []
        else:
            current.append("".join(line.split()).upper())
    if current:
        records.append("".join(current))
    if len(records) != 1:
        raise ValueError(f"Expected exactly one FASTA sequence, found {len(records)}")
    return validate_target(records[0])


def validate_target(sequence):
    sequence = "".join(sequence.split()).upper()
    if len(sequence) < MIN_OLIGO_LENGTH:
        raise ValueError(f"Target must be at least {MIN_OLIGO_LENGTH} nt long")
    if any(base not in "ACGT" for base in sequence):
        raise ValueError("Target must contain only DNA bases A, C, G and T")
    return sequence


def choices_for_extension(extension):
    low = max(MIN_OVERLAP, MIN_OLIGO_LENGTH - extension)
    high = min(MAX_OVERLAP, MAX_OLIGO_LENGTH - extension)
    return range(low, high + 1)


def generate_tiling(sequence_length, rng, max_attempts=10_000):
    """Create intervals covering both ends with valid overlap and same-strand gaps."""
    for _ in range(max_attempts):
        first_length = rng.randint(MIN_OLIGO_LENGTH, MAX_OLIGO_LENGTH)
        if first_length >= sequence_length:
            return [Segment(0, sequence_length)]

        segments = [Segment(0, first_length)]
        while segments[-1].end < sequence_length:
            covered_end = segments[-1].end
            remaining = sequence_length - covered_end
            extensions = list(range(15, 41))
            rng.shuffle(extensions)
            accepted = False

            for extension in extensions:
                after_extension = remaining - extension
                if after_extension < 0:
                    continue
                if after_extension == 0:
                    overlaps = list(choices_for_extension(extension))
                    rng.shuffle(overlaps)
                    for overlap in overlaps:
                        start = covered_end - overlap
                        if len(segments) >= 2 and start - segments[-2].end > MAX_SAME_STRAND_GAP:
                            continue
                        segments.append(Segment(start, sequence_length))
                        return segments
                if after_extension < 15:
                    continue

                overlaps = list(choices_for_extension(extension))
                rng.shuffle(overlaps)
                for overlap in overlaps:
                    start = covered_end - overlap
                    end = covered_end + extension
                    candidate = Segment(start, end)

                    if len(segments) >= 2:
                        same_strand_gap = start - segments[-2].end
                        if same_strand_gap > MAX_SAME_STRAND_GAP:
                            continue

                    if end > sequence_length:
                        continue

                    segments.append(candidate)
                    accepted = True
                    break
                if accepted:
                    break

            if not accepted:
                break

            remaining = sequence_length - segments[-1].end
            if remaining == 0:
                return segments
            if 15 <= remaining <= 40:
                final_extensions = [remaining]
                rng.shuffle(final_extensions)
                appended = False
                for extension in final_extensions:
                    overlaps = list(choices_for_extension(extension))
                    rng.shuffle(overlaps)
                    for overlap in overlaps:
                        start = segments[-1].end - overlap
                        end = sequence_length
                        if len(segments) >= 2 and start - segments[-2].end > MAX_SAME_STRAND_GAP:
                            continue
                        segments.append(Segment(start, end))
                        appended = True
                        break
                    if appended:
                        break
                if appended:
                    return segments

    raise RuntimeError(
        f"Could not generate a valid tiling of {sequence_length} nt "
        f"after {max_attempts} attempts"
    )


def make_oligos(sequence, segments):
    """Alternate oligos between target and reverse-complement strands."""
    oligos = []
    for index, segment in enumerate(segments):
        fragment = sequence[segment.start : segment.end]
        if index % 2:
            fragment = reverse_complement(fragment)
        oligos.append(fragment)
    return oligos


def validate_tiling(sequence, segments):
    if not segments or segments[0].start != 0 or segments[-1].end != len(sequence):
        raise AssertionError("Tiling does not cover both target ends")

    for index, segment in enumerate(segments):
        if not MIN_OLIGO_LENGTH <= segment.length <= MAX_OLIGO_LENGTH:
            raise AssertionError(f"Oligo {index} length is out of range: {segment.length}")
        if index == 0:
            continue
        previous = segments[index - 1]
        overlap = previous.end - segment.start
        if not MIN_OVERLAP <= overlap <= MAX_OVERLAP:
            raise AssertionError(f"Adjacent overlap is out of range: {overlap}")
        if index >= 2:
            gap = segment.start - segments[index - 2].end
            if gap > MAX_SAME_STRAND_GAP:
                raise AssertionError(f"Same-strand gap is too large: {gap}")
            if gap > 0:
                bridge = segments[index - 1]
                if bridge.start > segments[index - 2].end or bridge.end < segment.start:
                    raise AssertionError("Opposite-strand oligo does not cover the same-strand gap")


def validate_oligos(sequence, segments, oligos):
    if len(segments) != len(oligos):
        raise AssertionError("Oligo count does not match segment count")
    for index in range(len(segments) - 1):
        overlap = segments[index].end - segments[index + 1].start
        target_overlap = sequence[segments[index + 1].start : segments[index].end]
        if index % 2 == 0:
            forward_overlap = oligos[index][-overlap:]
            reverse_overlap = reverse_complement(oligos[index + 1][-overlap:])
        else:
            forward_overlap = oligos[index + 1][:overlap]
            reverse_overlap = reverse_complement(oligos[index][:overlap])
        if forward_overlap != target_overlap or reverse_overlap != target_overlap:
            raise AssertionError(f"Adjacent oligos {index} and {index + 1} are not complementary")


def vienna_matrix(oligos, temperature):
    md = RNA.md()
    md.temperature = temperature
    md.min_loop_size = 0
    expected = np.empty((len(oligos), len(oligos)), dtype=np.float32)
    for i, first in enumerate(oligos):
        for j in range(i, len(oligos)):
            second = oligos[j]
            energy = RNA.fold_compound(f"{first}&{second}", md).mfe_dimer()[1]
            expected[i, j] = energy
            expected[j, i] = energy
    return expected


def matrix_accuracy(actual, expected):
    difference = actual.astype(np.float64) - expected.astype(np.float64)
    absolute = np.abs(difference)
    included = absolute >= ERROR_THRESHOLD_KCAL_MOL
    included_absolute = absolute[included]
    included_difference = difference[included]
    return {
        "mae_kcal_mol": float(absolute.mean()) if absolute.size else 0.0,
        "rmse_kcal_mol": float(np.sqrt(np.square(difference).mean())) if difference.size else 0.0,
        "max_absolute_error_kcal_mol": float(absolute.max()) if absolute.size else 0.0,
        "mismatched_cells": int(np.count_nonzero(actual != expected)),
        "error_ge_threshold_cells": int(np.count_nonzero(included)),
        "error_lt_threshold_cells": int(included.size - np.count_nonzero(included)),
        "mae_error_ge_threshold_kcal_mol": (
            float(included_absolute.mean()) if included_absolute.size else None
        ),
        "rmse_error_ge_threshold_kcal_mol": (
            float(np.sqrt(np.square(included_difference).mean()))
            if included_difference.size
            else None
        ),
    }


def allowed_pairs_are_strict_minima(matrix):
    """Compatibility wrapper for the per-row/column allowed-pair criterion."""
    return all_allowed_pairs_win(matrix, sigma=0.0)


def allowed_pair_margins(matrix):
    """Return each adjacent pair's worst margin over its row and column."""
    n = matrix.shape[0]
    margins = []
    for i in range(n - 1):
        j = i + 1
        allowed = float(matrix[i, j])
        competitors = [
            float(matrix[i, k]) - allowed
            for k in range(n)
            if k != j
        ]
        competitors.extend(
            float(matrix[k, j]) - allowed
            for k in range(n)
            if k != i
        )
        margins.append(min(competitors))
    return margins


def all_allowed_pairs_win(matrix, sigma=0.0):
    """Whether every allowed pair beats its row/column competitors by sigma."""
    margins = allowed_pair_margins(matrix)
    if not margins:
        return None
    return all(margin > sigma for margin in margins)


def classify_pair_margins(margins, sigma=1.0, good_margin=10.0):
    if not margins:
        return None
    return {
        "all_clear_wins": all(margin > sigma for margin in margins),
        "good_margin": all(margin > good_margin for margin in margins),
        "allowed_pair_count": len(margins),
        "clear_win_pairs": sum(margin > sigma for margin in margins),
        "sigma_close_pairs": sum(-sigma <= margin <= sigma for margin in margins),
        "clear_loss_pairs": sum(margin < -sigma for margin in margins),
        "minimum_margin_kcal_mol": float(min(margins)),
        "margins_kcal_mol": [float(margin) for margin in margins],
    }


def summarize_selection_errors(reference_results, candidate_results):
    comparable = [
        (reference, candidate)
        for reference, candidate in zip(reference_results, candidate_results)
        if reference["all_clear_wins"] is not None
        and candidate["all_clear_wins"] is not None
    ]
    errors = [
        (reference, candidate)
        for reference, candidate in comparable
        if reference["all_clear_wins"] != candidate["all_clear_wins"]
    ]
    reference_good = [result["good_margin"] for result in reference_results]
    candidate_good = [result["good_margin"] for result in candidate_results]
    return {
        "classification_errors": len(errors),
        "comparable_matrices": len(comparable),
        "reference_true_candidate_false": sum(ref and not got for ref, got in errors),
        "reference_false_candidate_true": sum(not ref and got for ref, got in errors),
        "reference_good_matrices_margin_gt_10": sum(value is True for value in reference_good),
        "candidate_good_matrices_margin_gt_10": sum(value is True for value in candidate_good),
        "both_good_matrices": sum(
            ref is True and got is True for ref, got in zip(reference_good, candidate_good)
        ),
        "good_matrix_count_difference_candidate_minus_reference": (
            sum(value is True for value in candidate_good)
            - sum(value is True for value in reference_good)
        ),
        "good_matrix_classification_errors": sum(
            ref is not None and got is not None and ref != got
            for ref, got in zip(reference_good, candidate_good)
        ),
        "undefined_matrices": len(reference_results) - len(comparable),
    }


def run_benchmark(sequence, cases, seed, temperatures, parallel_threads):
    rng = random.Random(seed)
    tilings = []
    seen = set()
    attempts = 0
    max_unique_attempts = max(cases * 10, 1_000)
    while len(tilings) < cases:
        attempts += 1
        if attempts > max_unique_attempts:
            raise RuntimeError(
                f"Could generate only {len(tilings)} unique tilings for this sequence "
                f"after {max_unique_attempts} attempts"
            )
        segments = generate_tiling(len(sequence), rng)
        signature = tuple((segment.start, segment.end) for segment in segments)
        if signature in seen:
            continue
        validate_tiling(sequence, segments)
        seen.add(signature)
        tilings.append(segments)

    results = {
        "sequence_length": len(sequence),
        "target_sequence": sequence,
        "cases": cases,
        "seed": seed,
        "error_threshold_kcal_mol": ERROR_THRESHOLD_KCAL_MOL,
        "thresholded_error_rule": (
            "MAE/RMSE exclude cells whose absolute error is below the threshold; "
            "cells with error equal to or above it are included."
        ),
        "selection_criterion": (
            "For off-diagonal cells, max energy among permitted adjacent pairs "
            "(i, i+1) must be strictly lower than the minimum energy among all "
            "non-adjacent pairs."
        ),
        "parallel_threads_requested": parallel_threads,
        "parallel_threads_note": (
            "library default, up to 8 available logical CPUs"
            if parallel_threads == 0
            else "capped by available logical CPUs"
        ),
        "temperatures_celsius": {},
        "tiling_examples": [],
    }
    for case_index, segments in enumerate(tilings[: min(cases, 3)]):
        oligos = make_oligos(sequence, segments)
        results["tiling_examples"].append(
            {
                "case": case_index,
                "oligo_count": len(segments),
                "oligos": [
                    {
                        "index": index,
                        "strand": "target" if index % 2 == 0 else "reverse_complement",
                        "start": segment.start,
                        "end": segment.end,
                        "length": segment.length,
                        "sequence": oligo,
                    }
                    for index, (segment, oligo) in enumerate(zip(segments, oligos))
                ],
            }
        )

    for temperature in temperatures:
        RNA.params_load_DNA_Mathews2004()
        reference_results = []
        vienna_seconds = []
        folding_seconds = {"threads_1": [], "parallel": []}
        full_matrix_calculation_counts = []
        gap_results = {
            gap: {
                "threads_1_seconds": [],
                "parallel_seconds": [],
                "threads_1_accuracy": [],
                "parallel_accuracy": [],
                "threads_1_selection": [],
                "parallel_selection": [],
                "per_case": [],
            }
            for gap in (2.0, 5.0, 10.0)
        }

        for case_number, segments in enumerate(tilings):
            oligos = make_oligos(sequence, segments)
            validate_tiling(sequence, segments)
            validate_oligos(sequence, segments, oligos)

            start = time.perf_counter()
            expected = vienna_matrix(oligos, temperature)
            vienna_seconds.append(time.perf_counter() - start)
            reference_selection = classify_pair_margins(
                allowed_pair_margins(expected), sigma=1.0, good_margin=10.0
            )
            reference_results.append(reference_selection)
            triangle_calculations = len(oligos) * (len(oligos) + 1) // 2
            unique_oligo_count = len(set(oligos))
            full_matrix_calculations = unique_oligo_count**2
            full_matrix_calculation_counts.append(full_matrix_calculations)

            start = time.perf_counter()
            folded_serial = energy_matrix(
                oligos,
                oligos,
                temperature=temperature,
                model="mathews2004",
                threads=1,
            )
            folding_seconds["threads_1"].append(time.perf_counter() - start)
            start = time.perf_counter()
            folded_parallel = energy_matrix(
                oligos,
                oligos,
                temperature=temperature,
                model="mathews2004",
                threads=parallel_threads,
            )
            folding_seconds["parallel"].append(time.perf_counter() - start)
            if folded_serial.shape != expected.shape or folded_parallel.shape != expected.shape:
                raise AssertionError(
                    f"energy_matrix returned an unexpected shape at case {case_number}"
                )
            if not np.array_equal(folded_serial, folded_parallel):
                raise AssertionError(
                    f"Serial and parallel energy_matrix results differ at case {case_number}, "
                    f"{temperature:g} C"
                )

            for gap, samples in gap_results.items():
                start = time.perf_counter()
                serial = hybrid_matrix(
                    oligos,
                    temperature=temperature,
                    model="mathews2004",
                    threads=1,
                    gap=gap,
                )
                serial_seconds = time.perf_counter() - start

                start = time.perf_counter()
                parallel = hybrid_matrix(
                    oligos,
                    temperature=temperature,
                    model="mathews2004",
                    threads=parallel_threads,
                    gap=gap,
                )
                parallel_seconds = time.perf_counter() - start

                for name, actual in (("serial", serial), ("parallel", parallel)):
                    if actual.shape != expected.shape or actual.dtype != np.float32:
                        raise AssertionError(
                            f"hybrid_matrix {name} returned unexpected array at case {case_number}: "
                            f"{actual.shape}, {actual.dtype}"
                        )
                    if not actual.flags.c_contiguous:
                        raise AssertionError("hybrid_matrix returned non-contiguous output")
                    if not np.array_equal(actual, actual.T):
                        raise AssertionError("hybrid_matrix returned a non-symmetric matrix")
                if not np.array_equal(serial, parallel):
                    raise AssertionError(
                        f"Serial and parallel hybrid matrices differ at case {case_number}, "
                        f"{temperature:g} C, gap={gap:g}"
                    )

                serial_accuracy = matrix_accuracy(serial, expected)
                parallel_accuracy = matrix_accuracy(parallel, expected)
                serial_selection = classify_pair_margins(
                    allowed_pair_margins(serial), sigma=1.0, good_margin=10.0
                )
                parallel_selection = classify_pair_margins(
                    allowed_pair_margins(parallel), sigma=1.0, good_margin=10.0
                )
                samples["threads_1_seconds"].append(serial_seconds)
                samples["parallel_seconds"].append(parallel_seconds)
                samples["threads_1_accuracy"].append(serial_accuracy)
                samples["parallel_accuracy"].append(parallel_accuracy)
                samples["threads_1_selection"].append(serial_selection)
                samples["parallel_selection"].append(parallel_selection)
                samples["per_case"].append(
                    {
                        "case": case_number,
                        "oligo_count": len(oligos),
                        "triangle_calculations": triangle_calculations,
                        "full_matrix_calculations": full_matrix_calculations,
                        "mae_kcal_mol": serial_accuracy["mae_kcal_mol"],
                        "rmse_kcal_mol": serial_accuracy["rmse_kcal_mol"],
                        "error_ge_threshold_cells": serial_accuracy["error_ge_threshold_cells"],
                        "error_lt_threshold_cells": serial_accuracy["error_lt_threshold_cells"],
                        "mae_error_ge_threshold_kcal_mol": (
                            serial_accuracy["mae_error_ge_threshold_kcal_mol"]
                        ),
                        "rmse_error_ge_threshold_kcal_mol": (
                            serial_accuracy["rmse_error_ge_threshold_kcal_mol"]
                        ),
                        "vienna_allowed_pairs_win_all_rows_columns": (
                            reference_selection["all_clear_wins"]
                            if reference_selection is not None
                            else None
                        ),
                        "hybrid_allowed_pairs_win_all_rows_columns": (
                            serial_selection["all_clear_wins"]
                            if serial_selection is not None
                            else None
                        ),
                        "vienna_good_margin_gt_10": (
                            reference_selection["good_margin"]
                            if reference_selection is not None
                            else None
                        ),
                        "hybrid_good_margin_gt_10": (
                            serial_selection["good_margin"]
                            if serial_selection is not None
                            else None
                        ),
                        "classification_error": (
                            reference_selection["all_clear_wins"]
                            != serial_selection["all_clear_wins"]
                            if reference_selection is not None and serial_selection is not None
                            else None
                        ),
                        "good_matrix_error": (
                            reference_selection["good_margin"] != serial_selection["good_margin"]
                            if reference_selection is not None and serial_selection is not None
                            else None
                        ),
                        "threads_1_seconds": serial_seconds,
                        "parallel_seconds": parallel_seconds,
                        "oligomatrix_folding_threads_1_seconds": folding_seconds["threads_1"][-1],
                        "oligomatrix_folding_parallel_seconds": folding_seconds["parallel"][-1],
                    }
                )

            if (case_number + 1) % 50 == 0:
                print(
                    f"{temperature:g} C: completed {case_number + 1}/{cases} tilings",
                    flush=True,
                )

        # All gaps use the same tilings; count unique (upper-triangle) cells once per matrix.
        oligo_counts = (len(segments) for segments in tilings)
        triangle_calculations_total = sum(count * (count + 1) // 2 for count in oligo_counts)
        full_matrix_calculations_total = sum(full_matrix_calculation_counts)
        vienna_report = {
            "total_seconds": sum(vienna_seconds),
            "average_seconds_per_matrix": sum(vienna_seconds) / cases,
            "average_seconds_per_triangle_calculation": (
                sum(vienna_seconds) / triangle_calculations_total
                if triangle_calculations_total
                else 0.0
            ),
            "calculations_per_matrix": "n * (n + 1) / 2; mirrored results are reused",
        }
        folding_report = {
            "calculations_per_matrix": "u * u ordered pairs, where u is the number of unique oligos",
            "total_calculations": full_matrix_calculations_total,
            "threads_1": {
                "average_seconds_per_matrix": sum(folding_seconds["threads_1"]) / cases,
                "average_seconds_per_calculation": (
                    sum(folding_seconds["threads_1"]) / full_matrix_calculations_total
                    if full_matrix_calculations_total
                    else 0.0
                ),
                "total_seconds": sum(folding_seconds["threads_1"]),
            },
            "parallel": {
                "average_seconds_per_matrix": sum(folding_seconds["parallel"]) / cases,
                "average_seconds_per_calculation": (
                    sum(folding_seconds["parallel"]) / full_matrix_calculations_total
                    if full_matrix_calculations_total
                    else 0.0
                ),
                "total_seconds": sum(folding_seconds["parallel"]),
            },
        }
        gap_report = {}
        for gap, samples in gap_results.items():
            total_calculations = triangle_calculations_total
            serial_time = sum(samples["threads_1_seconds"])
            parallel_time = sum(samples["parallel_seconds"])
            gap_report[str(gap)] = {
                "threads_1": {
                    "average_seconds_per_matrix": serial_time / cases,
                    "average_seconds_per_triangle_calculation": serial_time / total_calculations,
                    "mae_per_matrix_kcal_mol": [
                        sample["mae_kcal_mol"] for sample in samples["per_case"]
                    ],
                    "rmse_per_matrix_kcal_mol": [
                        sample["rmse_kcal_mol"] for sample in samples["per_case"]
                    ],
                    "mae_mean_kcal_mol": float(
                        np.mean([item["mae_kcal_mol"] for item in samples["threads_1_accuracy"]])
                    ),
                    "rmse_mean_kcal_mol": float(
                        np.mean([item["rmse_kcal_mol"] for item in samples["threads_1_accuracy"]])
                    ),
                    "error_ge_threshold_cells_total": sum(
                        item["error_ge_threshold_cells"] for item in samples["threads_1_accuracy"]
                    ),
                    "error_lt_threshold_cells_total": sum(
                        item["error_lt_threshold_cells"] for item in samples["threads_1_accuracy"]
                    ),
                    "mae_error_ge_threshold_mean_per_matrix_kcal_mol": (
                        float(
                            np.mean(
                                [
                                    item["mae_error_ge_threshold_kcal_mol"]
                                    for item in samples["threads_1_accuracy"]
                                    if item["mae_error_ge_threshold_kcal_mol"] is not None
                                ]
                            )
                        )
                        if any(
                            item["mae_error_ge_threshold_kcal_mol"] is not None
                            for item in samples["threads_1_accuracy"]
                        )
                        else None
                    ),
                    "rmse_error_ge_threshold_mean_per_matrix_kcal_mol": (
                        float(
                            np.mean(
                                [
                                    item["rmse_error_ge_threshold_kcal_mol"]
                                    for item in samples["threads_1_accuracy"]
                                    if item["rmse_error_ge_threshold_kcal_mol"] is not None
                                ]
                            )
                        )
                        if any(
                            item["rmse_error_ge_threshold_kcal_mol"] is not None
                            for item in samples["threads_1_accuracy"]
                        )
                        else None
                    ),
                    "selection_errors": summarize_selection_errors(
                        reference_results, samples["threads_1_selection"]
                    ),
                },
                "parallel": {
                    "average_seconds_per_matrix": parallel_time / cases,
                    "average_seconds_per_triangle_calculation": parallel_time / total_calculations,
                    "mae_per_matrix_kcal_mol": [
                        sample["mae_kcal_mol"] for sample in samples["per_case"]
                    ],
                    "rmse_per_matrix_kcal_mol": [
                        sample["rmse_kcal_mol"] for sample in samples["per_case"]
                    ],
                    "mae_mean_kcal_mol": float(
                        np.mean([item["mae_kcal_mol"] for item in samples["parallel_accuracy"]])
                    ),
                    "rmse_mean_kcal_mol": float(
                        np.mean([item["rmse_kcal_mol"] for item in samples["parallel_accuracy"]])
                    ),
                    "error_ge_threshold_cells_total": sum(
                        item["error_ge_threshold_cells"] for item in samples["parallel_accuracy"]
                    ),
                    "error_lt_threshold_cells_total": sum(
                        item["error_lt_threshold_cells"] for item in samples["parallel_accuracy"]
                    ),
                    "mae_error_ge_threshold_mean_per_matrix_kcal_mol": (
                        float(
                            np.mean(
                                [
                                    item["mae_error_ge_threshold_kcal_mol"]
                                    for item in samples["parallel_accuracy"]
                                    if item["mae_error_ge_threshold_kcal_mol"] is not None
                                ]
                            )
                        )
                        if any(
                            item["mae_error_ge_threshold_kcal_mol"] is not None
                            for item in samples["parallel_accuracy"]
                        )
                        else None
                    ),
                    "rmse_error_ge_threshold_mean_per_matrix_kcal_mol": (
                        float(
                            np.mean(
                                [
                                    item["rmse_error_ge_threshold_kcal_mol"]
                                    for item in samples["parallel_accuracy"]
                                    if item["rmse_error_ge_threshold_kcal_mol"] is not None
                                ]
                            )
                        )
                        if any(
                            item["rmse_error_ge_threshold_kcal_mol"] is not None
                            for item in samples["parallel_accuracy"]
                        )
                        else None
                    ),
                    "selection_errors": summarize_selection_errors(
                        reference_results, samples["parallel_selection"]
                    ),
                    "speedup_vs_threads_1": serial_time / parallel_time if parallel_time else 0.0,
                },
                "per_case": samples["per_case"],
            }
        results["temperatures_celsius"][str(temperature)] = {
            "vienna_mfe_dimer": vienna_report,
            "oligomatrix_folding": folding_report,
            "hybrid_by_gap": gap_report,
            "total_triangle_calculations_per_method": triangle_calculations_total,
            "selection_criterion": {
                "permitted_pairs": "(i, i+1), for each i",
                "competitors": "all other entries in row i and column i+1, including diagonal",
                "margin": "competitor_energy - permitted_pair_energy",
                "sigma_kcal_mol": 1.0,
                "sigma_classification": (
                    "margin > 1 is a clear win; -1 <= margin <= 1 is close/bad; "
                    "margin < -1 is a clear loss"
                ),
                "good_matrix_threshold_kcal_mol": 10.0,
                "good_matrix_rule": "every permitted pair has worst row/column margin > 10",
            },
        }
        print(f"Finished {temperature:g} C", flush=True)

    return results


def write_distribution_svg(results, path):
    """Write dependency-free MAE/RMSE box plots for every temperature and gap."""
    temperatures = list(results["temperatures_celsius"])
    gaps = (2.0, 5.0, 10.0)
    width, height = 1200, 720
    panel_width, panel_height = 530, 290
    margin_x, margin_y = 70, 70
    colors = {2.0: "#4477aa", 5.0: "#ee6677", 10.0: "#228833"}
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="600" y="32" text-anchor="middle" font-family="sans-serif" '
        f'font-size="20">Per-matrix errors (absolute error &gt;= {ERROR_THRESHOLD_KCAL_MOL:g} kcal/mol)</text>',
    ]
    metric_names = (
        ("mae_error_ge_threshold_kcal_mol", "MAE (kcal/mol)"),
        ("rmse_error_ge_threshold_kcal_mol", "RMSE (kcal/mol)"),
    )
    for row, (metric, label) in enumerate(metric_names):
        for col, temperature in enumerate(temperatures[:2]):
            x0 = margin_x + col * 590
            y0 = margin_y + row * 320
            values_by_gap = {
                gap: [
                    case[metric]
                    for case in results["temperatures_celsius"][temperature]["hybrid_by_gap"][
                        str(gap)
                    ]["per_case"]
                    if case[metric] is not None
                ]
                for gap in gaps
            }
            maximum = max((max(values) for values in values_by_gap.values() if values), default=0.0)
            scale_max = maximum * 1.12 if maximum else 1.0
            plot_top, plot_bottom = y0 + 34, y0 + panel_height - 42
            plot_height = plot_bottom - plot_top
            parts.append(
                f'<text x="{x0 + panel_width / 2}" y="{y0 + 18}" text-anchor="middle" '
                f'font-family="sans-serif" font-size="16">{escape(label)} at {escape(temperature)} C</text>'
            )
            parts.append(
                f'<line x1="{x0 + 42}" y1="{plot_bottom}" x2="{x0 + panel_width - 12}" '
                f'y2="{plot_bottom}" stroke="#333"/>'
            )
            for tick in range(5):
                value = scale_max * tick / 4
                y = plot_bottom - plot_height * tick / 4
                parts.append(
                    f'<line x1="{x0 + 42}" y1="{y:.1f}" x2="{x0 + panel_width - 12}" '
                    f'y2="{y:.1f}" stroke="#ddd"/>'
                )
                parts.append(
                    f'<text x="{x0 + 36}" y="{y + 4:.1f}" text-anchor="end" '
                    f'font-family="sans-serif" font-size="10">{value:.3g}</text>'
                )
            for idx, gap in enumerate(gaps):
                values = np.asarray(values_by_gap[gap], dtype=np.float64)
                if values.size == 0:
                    continue
                center_x = x0 + 135 + idx * 125
                y_value = lambda v: plot_bottom - (float(v) / scale_max) * plot_height
                for case_index, value in enumerate(values):
                    jitter = (case_index * 37) % 51 - 25
                    parts.append(
                        f'<circle cx="{center_x + jitter}" cy="{y_value(value):.1f}" r="2" '
                        f'fill="{colors[gap]}" fill-opacity="0.55"/>'
                    )
                q1, median, q3 = np.percentile(values, [25, 50, 75])
                low, high = float(values.min()), float(values.max())
                box_width = 42
                parts.extend(
                    [
                        f'<line x1="{center_x}" y1="{y_value(low):.1f}" x2="{center_x}" '
                        f'y2="{y_value(high):.1f}" stroke="{colors[gap]}" stroke-width="2"/>',
                        f'<line x1="{center_x - 12}" y1="{y_value(low):.1f}" '
                        f'x2="{center_x + 12}" y2="{y_value(low):.1f}" stroke="{colors[gap]}"/>',
                        f'<line x1="{center_x - 12}" y1="{y_value(high):.1f}" '
                        f'x2="{center_x + 12}" y2="{y_value(high):.1f}" stroke="{colors[gap]}"/>',
                        f'<rect x="{center_x - box_width / 2}" y="{y_value(q3):.1f}" '
                        f'width="{box_width}" height="{max(1.0, y_value(q1) - y_value(q3)):.1f}" '
                        f'fill="{colors[gap]}" fill-opacity="0.35" stroke="{colors[gap]}"/>',
                        f'<line x1="{center_x - box_width / 2}" y1="{y_value(median):.1f}" '
                        f'x2="{center_x + box_width / 2}" y2="{y_value(median):.1f}" '
                        f'stroke="{colors[gap]}" stroke-width="2"/>',
                        f'<text x="{center_x}" y="{plot_bottom + 20}" text-anchor="middle" '
                        f'font-family="sans-serif" font-size="12">gap {gap:g} (n={values.size})</text>',
                    ]
                )
    parts.append(
        '<text x="600" y="710" text-anchor="middle" font-family="sans-serif" font-size="11">'
        "Each dot is one matrix; box shows median and interquartile range</text>"
    )
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def write_mae_count_distribution_svg(results, path):
    """Write histograms showing how many matrices fall into each thresholded-MAE bin."""
    temperatures = list(results["temperatures_celsius"])
    gaps = (2.0, 5.0, 10.0)
    colors = {2.0: "#4477aa", 5.0: "#ee6677", 10.0: "#228833"}
    width, height = 1200, 620
    panel_width, panel_height = 530, 470
    margin_x, margin_y = 70, 80
    bin_count = 10
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="600" y="32" text-anchor="middle" font-family="sans-serif" '
        f'font-size="20">Number of matrices by per-matrix MAE '
        f'(cell errors &gt;= {ERROR_THRESHOLD_KCAL_MOL:g} kcal/mol)</text>',
    ]

    for column, temperature in enumerate(temperatures[:2]):
        x0 = margin_x + column * 590
        values_by_gap = {
            gap: np.asarray(
                [
                    case["mae_error_ge_threshold_kcal_mol"]
                    for case in results["temperatures_celsius"][temperature]["hybrid_by_gap"][
                        str(gap)
                    ]["per_case"]
                    if case["mae_error_ge_threshold_kcal_mol"] is not None
                ],
                dtype=np.float64,
            )
            for gap in gaps
        }
        max_mae = max(
            (float(values.max()) for values in values_by_gap.values() if values.size),
            default=1.0,
        )
        edges = np.linspace(0.0, max_mae * 1.05, bin_count + 1)
        counts = {gap: np.histogram(values, bins=edges)[0] for gap, values in values_by_gap.items()}
        y_max = max(1, max(int(values.max()) for values in counts.values()))
        left, right = x0 + 62, x0 + panel_width - 20
        top, bottom = margin_y + 42, margin_y + panel_height - 70
        plot_width, plot_height = right - left, bottom - top
        bin_width = plot_width / bin_count
        bar_width = bin_width / 3.2

        parts.append(
            f'<text x="{x0 + panel_width / 2}" y="{margin_y + 22}" text-anchor="middle" '
            f'font-family="sans-serif" font-size="16">{escape(temperature)} C</text>'
        )
        for tick in range(5):
            fraction = tick / 4
            y = bottom - fraction * plot_height
            parts.extend(
                [
                    f'<line x1="{left}" y1="{y:.1f}" x2="{right}" y2="{y:.1f}" '
                    'stroke="#ddd"/>',
                    f'<text x="{left - 8}" y="{y + 4:.1f}" text-anchor="end" '
                    f'font-family="sans-serif" font-size="10">{y_max * fraction:.0f}</text>',
                ]
            )

        for gap_index, gap in enumerate(gaps):
            for bin_index, count in enumerate(counts[gap]):
                if count == 0:
                    continue
                x = left + bin_index * bin_width + gap_index * bar_width
                bar_height = int(count) / y_max * plot_height
                parts.append(
                    f'<rect x="{x:.1f}" y="{bottom - bar_height:.1f}" '
                    f'width="{bar_width - 1:.1f}" height="{bar_height:.1f}" '
                    f'fill="{colors[gap]}"><title>gap {gap:g}, MAE '
                    f'{edges[bin_index]:.3f}-{edges[bin_index + 1]:.3f}: '
                    f'{int(count)} matrices</title></rect>'
                )
            legend_x = left + gap_index * 130
            parts.extend(
                [
                    f'<rect x="{legend_x}" y="{top - 25}" width="12" height="12" '
                    f'fill="{colors[gap]}"/>',
                    f'<text x="{legend_x + 17}" y="{top - 15}" '
                    f'font-family="sans-serif" font-size="11">gap {gap:g} '
                    f'(n={values_by_gap[gap].size})</text>',
                ]
            )

        for bin_index in range(0, bin_count + 1, 2):
            x = left + bin_index * bin_width
            parts.append(
                f'<text x="{x:.1f}" y="{bottom + 18}" text-anchor="middle" '
                f'font-family="sans-serif" font-size="10">{edges[bin_index]:.2f}</text>'
            )
        parts.extend(
            [
                f'<line x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}" stroke="#333"/>',
                f'<line x1="{left}" y1="{top}" x2="{left}" y2="{bottom}" stroke="#333"/>',
                f'<text x="{left + plot_width / 2}" y="{bottom + 43}" text-anchor="middle" '
                'font-family="sans-serif" font-size="12">MAE per matrix (kcal/mol)</text>',
                f'<text x="{left - 42}" y="{top + plot_height / 2}" '
                f'transform="rotate(-90 {left - 42} {top + plot_height / 2})" '
                'text-anchor="middle" font-family="sans-serif" font-size="12">'
                'Number of matrices</text>',
            ]
        )

    parts.append(
        '<text x="600" y="600" text-anchor="middle" font-family="sans-serif" font-size="11">'
        "Each histogram contains 100 matrices; bar heights are matrix counts per MAE interval"
        "</text>"
    )
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def write_per_matrix_scatter_svg(results, path):
    """Write all thresholded per-matrix MAE/RMSE values as jittered points."""
    temperatures = list(results["temperatures_celsius"])
    gaps = (2.0, 5.0, 10.0)
    colors = {2.0: "#4477aa", 5.0: "#ee6677", 10.0: "#228833"}
    width, height = 1200, 720
    panel_width, panel_height = 530, 290
    margin_x, margin_y = 70, 70
    metrics = (
        ("mae_error_ge_threshold_kcal_mol", "MAE (kcal/mol)"),
        ("rmse_error_ge_threshold_kcal_mol", "RMSE (kcal/mol)"),
    )
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="600" y="32" text-anchor="middle" font-family="sans-serif" '
        f'font-size="20">Per-matrix errors (cell errors &gt;= '
        f'{ERROR_THRESHOLD_KCAL_MOL:g} kcal/mol)</text>',
    ]

    for row, (metric, label) in enumerate(metrics):
        for column, temperature in enumerate(temperatures[:2]):
            x0 = margin_x + column * 590
            y0 = margin_y + row * 320
            values_by_gap = {
                gap: [
                    case[metric]
                    for case in results["temperatures_celsius"][temperature]["hybrid_by_gap"][
                        str(gap)
                    ]["per_case"]
                    if case[metric] is not None
                ]
                for gap in gaps
            }
            maximum = max(
                (max(values) for values in values_by_gap.values() if values),
                default=0.0,
            )
            scale_max = maximum * 1.12 if maximum else 1.0
            plot_top, plot_bottom = y0 + 34, y0 + panel_height - 42
            plot_height = plot_bottom - plot_top
            parts.append(
                f'<text x="{x0 + panel_width / 2}" y="{y0 + 18}" text-anchor="middle" '
                f'font-family="sans-serif" font-size="16">{escape(label)} at '
                f'{escape(temperature)} C</text>'
            )
            for tick in range(5):
                value = scale_max * tick / 4
                y = plot_bottom - plot_height * tick / 4
                parts.extend(
                    [
                        f'<line x1="{x0 + 42}" y1="{y:.1f}" '
                        f'x2="{x0 + panel_width - 12}" y2="{y:.1f}" stroke="#ddd"/>',
                        f'<text x="{x0 + 36}" y="{y + 4:.1f}" text-anchor="end" '
                        f'font-family="sans-serif" font-size="10">{value:.3g}</text>',
                    ]
                )
            for gap_index, gap in enumerate(gaps):
                center_x = x0 + 135 + gap_index * 125
                for case_index, value in enumerate(values_by_gap[gap]):
                    jitter = (case_index * 37) % 51 - 25
                    y = plot_bottom - value / scale_max * plot_height
                    parts.append(
                        f'<circle cx="{center_x + jitter}" cy="{y:.1f}" r="2.5" '
                        f'fill="{colors[gap]}" fill-opacity="0.6"><title>Matrix '
                        f'{case_index + 1}, gap {gap:g}: {value:.4f} kcal/mol</title></circle>'
                    )
                parts.extend(
                    [
                        f'<text x="{center_x}" y="{plot_bottom + 20}" text-anchor="middle" '
                        f'font-family="sans-serif" font-size="12">gap {gap:g} '
                        f'(n={len(values_by_gap[gap])})</text>',
                    ]
                )
            parts.append(
                f'<line x1="{x0 + 42}" y1="{plot_bottom}" '
                f'x2="{x0 + panel_width - 12}" y2="{plot_bottom}" stroke="#333"/>'
            )

    parts.append(
        '<text x="600" y="710" text-anchor="middle" font-family="sans-serif" font-size="11">'
        "Each point is one matrix; errors below 0.2 kcal/mol are excluded</text>"
    )
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--sequence", help="Target DNA sequence, A/C/G/T only")
    source.add_argument("--fasta", type=Path, help="FASTA file containing exactly one DNA sequence")
    source.add_argument(
        "--random-sequence",
        action="store_true",
        help="Generate a reproducible random DNA target using --seed",
    )
    parser.add_argument(
        "--sequence-length",
        type=int,
        default=600,
        help="Length of generated target in nt (default: 600; only with --random-sequence)",
    )
    parser.add_argument("--cases", type=int, default=500, help="Number of distinct tilings (default: 500)")
    parser.add_argument("--seed", type=int, default=20261202, help="Random seed")
    parser.add_argument(
        "--temperature",
        type=float,
        choices=(37.0, 60.0),
        action="append",
        dest="temperatures",
        help="Temperature in Celsius; repeat to run both (default: 37 and 60 C)",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=0,
        help="Parallel CPU threads (0 uses the library default, up to 8)",
    )
    parser.add_argument(
        "--json",
        type=Path,
        default=Path("hybrid_accuracy_report.json"),
        help="Path to save all per-case metrics (default: hybrid_accuracy_report.json)",
    )
    parser.add_argument(
        "--plot",
        type=Path,
        default=Path("hybrid_accuracy_distribution.svg"),
        help="Path for the matrix-count-by-MAE histogram",
    )
    parser.add_argument(
        "--scatter-plot",
        type=Path,
        default=Path("hybrid_per_matrix_errors.svg"),
        help="Path for the per-matrix MAE/RMSE scatter plot",
    )
    args = parser.parse_args()
    if args.cases < 1:
        parser.error("--cases must be at least 1")
    if args.threads < 0:
        parser.error("--threads must be non-negative")
    if args.sequence_length < MIN_OLIGO_LENGTH:
        parser.error(f"--sequence-length must be at least {MIN_OLIGO_LENGTH}")
    if not args.random_sequence and args.sequence_length != 600:
        parser.error("--sequence-length can only be used with --random-sequence")
    args.temperatures = args.temperatures or [37.0, 60.0]
    if len(set(args.temperatures)) != len(args.temperatures):
        parser.error("Do not repeat the same temperature")
    if len(args.temperatures) > 2:
        parser.error("At most two temperatures can be plotted; choose 37 and/or 60 C")
    return args


def main():
    args = parse_args()
    if args.random_sequence:
        sequence = random_target(args.sequence_length, args.seed)
    elif args.sequence:
        sequence = validate_target(args.sequence)
    else:
        sequence = read_fasta(args.fasta)
    if RNA.__version__ != "2.8.0":
        raise RuntimeError(f"Expected ViennaRNA 2.8.0, found {RNA.__version__}")

    report = run_benchmark(
        sequence,
        args.cases,
        args.seed,
        args.temperatures,
        args.threads,
    )
    args.json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_mae_count_distribution_svg(report, args.plot)
    write_per_matrix_scatter_svg(report, args.scatter_plot)
    print(f"JSON report saved to {args.json}", flush=True)
    print(f"MAE histogram saved to {args.plot}", flush=True)
    print(f"Per-matrix scatter plot saved to {args.scatter_plot}", flush=True)
    for temperature, temperature_result in report["temperatures_celsius"].items():
        print(f"{temperature} C:")
        print(
            "  ViennaRNA: "
            f"{temperature_result['vienna_mfe_dimer']['average_seconds_per_matrix']:.4f} s/matrix, "
            f"{temperature_result['vienna_mfe_dimer']['average_seconds_per_triangle_calculation']:.6g} "
            "s/triangle calculation"
        )
        folding = temperature_result["oligomatrix_folding"]
        print(
            "  oligomatrix energy_matrix: "
            f"{folding['threads_1']['average_seconds_per_matrix']:.4f} s/matrix, "
            f"{folding['threads_1']['average_seconds_per_calculation']:.6g} s/calculation "
            "serial; "
            f"{folding['parallel']['average_seconds_per_matrix']:.4f} s/matrix, "
            f"{folding['parallel']['average_seconds_per_calculation']:.6g} s/calculation "
            "parallel"
        )
        for gap, gap_result in temperature_result["hybrid_by_gap"].items():
            serial = gap_result["threads_1"]
            parallel = gap_result["parallel"]
            errors = serial["selection_errors"]
            threshold_mae = serial["mae_error_ge_threshold_mean_per_matrix_kcal_mol"]
            threshold_rmse = serial["rmse_error_ge_threshold_mean_per_matrix_kcal_mol"]
            threshold_metrics = (
                f"{threshold_mae:.4f}/{threshold_rmse:.4f} kcal/mol"
                if threshold_mae is not None and threshold_rmse is not None
                else "n/a"
            )
            print(
                f"  gap={gap}: MAE={serial['mae_mean_kcal_mol']:.4f}, "
                f"RMSE={serial['rmse_mean_kcal_mol']:.4f} kcal/mol; "
                f"MAE/RMSE for errors >= {ERROR_THRESHOLD_KCAL_MOL:g}: "
                f"{threshold_metrics} "
                f"({serial['error_ge_threshold_cells_total']} cells included, "
                f"{serial['error_lt_threshold_cells_total']} excluded); "
                f"sigma selection errors={errors['classification_errors']}/"
                f"{errors['comparable_matrices']}; "
                f"good matrices (>10 kcal/mol margin): "
                f"Vienna {errors['reference_good_matrices_margin_gt_10']}, "
                f"hybrid {errors['candidate_good_matrices_margin_gt_10']}; "
                f"good-matrix disagreements={errors['good_matrix_classification_errors']}; "
                f"{serial['average_seconds_per_matrix']:.4f} s/matrix serial, "
                f"{parallel['average_seconds_per_matrix']:.4f} s/matrix parallel"
            )


if __name__ == "__main__":
    main()
