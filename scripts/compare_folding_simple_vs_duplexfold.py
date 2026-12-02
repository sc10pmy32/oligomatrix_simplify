"""Compare folding_simple with ViennaRNA duplexfold on saved tilings."""

import argparse
import csv
from pathlib import Path

import RNA

from oligomatrix import duplex_fold_simple


DEFAULT_TILINGS = Path("scripts/data/duplex_vienna_cases.csv")
TEMPERATURE = 37.0
MAX_INTERIOR = 30
MAX_ERROR_KCAL_MOL = 0.0051


def load_tilings(path):
    with path.open(encoding="ascii", newline="") as source:
        metadata_line = source.readline().strip()
        if not metadata_line.startswith("# "):
            raise ValueError(f"{path} is missing the tiling fixture metadata header")
        metadata = {}
        for item in metadata_line[2:].split(";"):
            key, value = item.strip().split("=", 1)
            metadata[key] = value
        rows = csv.DictReader(source)
        if rows.fieldnames != ["tiling", "target", "segments"]:
            raise ValueError(f"{path} has an unexpected tiling CSV header")
        sequence = None
        tilings = []
        for row in rows:
            index = int(row["tiling"])
            if index != len(tilings):
                raise ValueError(f"Unexpected tiling index {index}")
            if sequence is None:
                sequence = row["target"]
            elif row["target"] != sequence:
                raise ValueError("Fixture contains multiple target sequences")
            segments = [
                tuple(map(int, item.split(":")))
                for item in row["segments"].split("|")
            ]
            if not segments or segments[0][0] != 0 or segments[-1][1] != len(sequence):
                raise ValueError(f"Tiling {index} does not cover the target")
            if any(not (40 <= end - start <= 60) for start, end in segments):
                raise ValueError(f"Tiling {index} has an invalid oligo length")
            if any(not 20 <= segments[i - 1][1] - segments[i][0] <= 25
                   for i in range(1, len(segments))):
                raise ValueError(f"Tiling {index} has an invalid overlap")
            tilings.append(segments)

    if not tilings:
        raise ValueError(f"{path} contains no tilings")
    if int(metadata["cases"]) != len(tilings):
        raise ValueError("Fixture case count metadata does not match rows")
    if int(metadata["target_length"]) != len(sequence):
        raise ValueError("Fixture target_length metadata does not match target")
    return sequence, tilings


def reverse_complement(sequence):
    return sequence.translate(str.maketrans("ACGT", "TGCA"))[::-1]


def make_oligos(sequence, segments):
    return [
        sequence[start:end] if index % 2 == 0 else reverse_complement(sequence[start:end])
        for index, (start, end) in enumerate(segments)
    ]


def pairs_to_check(count):
    middle = count // 2
    return sorted(
        {
            (0, 0),
            (middle, middle),
            (count - 1, count - 1),
            (0, count - 1),
            (count - 1, 0),
            (0, 1),
            (1, 0),
            (middle, min(middle + 1, count - 1)),
            (min(middle + 1, count - 1), middle),
        }
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tilings", type=Path, default=DEFAULT_TILINGS)
    args = parser.parse_args()

    if RNA.__version__ != "2.8.0":
        raise RuntimeError(f"Expected ViennaRNA 2.8.0, found {RNA.__version__}")
    RNA.params_load_DNA_Mathews2004()
    RNA.cvar.temperature = TEMPERATURE

    sequence, tilings = load_tilings(args.tilings)
    cases = 0
    mismatches = []
    max_error = 0.0
    for tiling_index, segments in enumerate(tilings):
        oligos = make_oligos(sequence, segments)
        for first_index, second_index in pairs_to_check(len(oligos)):
            first, second = oligos[first_index], oligos[second_index]
            expected = RNA.duplexfold(first, second).energy
            actual = duplex_fold_simple(
                first,
                second,
                temperature=TEMPERATURE,
                model="mathews2004",
                max_interior=MAX_INTERIOR,
            )
            error = abs(actual - expected)
            max_error = max(max_error, error)
            cases += 1
            if error > MAX_ERROR_KCAL_MOL:
                mismatches.append(
                    (error, tiling_index, first_index, second_index, actual, expected)
                )

    print(f"Compared {cases} pairs across {len(tilings)} saved tilings")
    print(f"Maximum absolute error: {max_error:.4f} kcal/mol")
    if mismatches:
        for error, tiling, first, second, actual, expected in sorted(mismatches, reverse=True)[:10]:
            print(
                f"tiling {tiling}, oligos {first}/{second}: folding_simple={actual:.2f}, "
                f"ViennaRNA={expected:.2f}, error={error:.4f}"
            )
        raise SystemExit(f"{len(mismatches)} comparisons exceeded the tolerance")
    print("All comparisons are within tolerance.")


if __name__ == "__main__":
    main()
