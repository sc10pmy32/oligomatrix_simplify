"""Generate fixed alternating-oligo tilings for folding comparisons.

This standalone script depends only on Python's standard library. It does not
run either folding implementation or import the benchmark.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path
import random

MIN_OLIGO_LENGTH = 40
MAX_OLIGO_LENGTH = 60
MIN_OVERLAP = 20
MAX_OVERLAP = 25
MAX_SAME_STRAND_GAP = 10
DEFAULT_CASES = 100
DEFAULT_SEED = 20261202
DEFAULT_SEQUENCE_LENGTH = 600
DEFAULT_OUTPUT = Path("scripts/data/duplex_vienna_cases.csv")


@dataclass(frozen=True)
class Segment:
    start: int
    end: int


def random_target(length, rng):
    return "".join(rng.choices("ACGT", k=length))


def overlap_choices(extension):
    low = max(MIN_OVERLAP, MIN_OLIGO_LENGTH - extension)
    high = min(MAX_OVERLAP, MAX_OLIGO_LENGTH - extension)
    return list(range(low, high + 1))


def generate_tiling(sequence_length, rng):
    for _ in range(10_000):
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
                    overlaps = overlap_choices(extension)
                    rng.shuffle(overlaps)
                    for overlap in overlaps:
                        start = covered_end - overlap
                        if len(segments) >= 2 and start - segments[-2].end > MAX_SAME_STRAND_GAP:
                            continue
                        segments.append(Segment(start, sequence_length))
                        return segments
                if after_extension < 15:
                    continue

                overlaps = overlap_choices(extension)
                rng.shuffle(overlaps)
                for overlap in overlaps:
                    start = covered_end - overlap
                    end = covered_end + extension
                    if len(segments) >= 2 and start - segments[-2].end > MAX_SAME_STRAND_GAP:
                        continue
                    if end > sequence_length:
                        continue
                    segments.append(Segment(start, end))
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
                overlaps = overlap_choices(remaining)
                rng.shuffle(overlaps)
                for overlap in overlaps:
                    start = segments[-1].end - overlap
                    if len(segments) >= 2 and start - segments[-2].end > MAX_SAME_STRAND_GAP:
                        continue
                    segments.append(Segment(start, sequence_length))
                    return segments

    raise RuntimeError(f"Could not generate a tiling of {sequence_length} nt")


def validate_tiling(sequence, segments):
    if not segments or segments[0].start != 0 or segments[-1].end != len(sequence):
        raise ValueError("Tiling does not cover both target ends")

    for index, segment in enumerate(segments):
        if not MIN_OLIGO_LENGTH <= segment.end - segment.start <= MAX_OLIGO_LENGTH:
            raise ValueError(f"Oligo {index} has an invalid length")
        if index == 0:
            continue
        previous = segments[index - 1]
        overlap = previous.end - segment.start
        if not MIN_OVERLAP <= overlap <= MAX_OVERLAP:
            raise ValueError(f"Adjacent overlap out of range: {overlap}")
        if index >= 2:
            gap = segment.start - segments[index - 2].end
            if gap > MAX_SAME_STRAND_GAP:
                raise ValueError(f"Same-strand gap out of range: {gap}")
            if gap > 0:
                bridge = segments[index - 1]
                if bridge.start > segments[index - 2].end or bridge.end < segment.start:
                    raise ValueError("Opposite strand does not bridge the gap")


def generate_cases(count, sequence_length, seed):
    target = random_target(sequence_length, random.Random(seed))
    rng = random.Random(seed)
    tilings = []
    seen = set()
    attempts = 0
    max_unique_attempts = max(count * 10, 1_000)
    while len(tilings) < count:
        attempts += 1
        if attempts > max_unique_attempts:
            raise RuntimeError(
                f"Could generate only {len(tilings)} unique tilings after "
                f"{max_unique_attempts} attempts"
            )
        segments = generate_tiling(sequence_length, rng)
        signature = tuple((segment.start, segment.end) for segment in segments)
        if signature in seen:
            continue
        validate_tiling(target, segments)
        seen.add(signature)
        tilings.append(segments)
    return target, tilings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=int, default=DEFAULT_CASES)
    parser.add_argument("--sequence-length", type=int, default=DEFAULT_SEQUENCE_LENGTH)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.cases < 1:
        parser.error("--cases must be positive")
    if args.sequence_length < MIN_OLIGO_LENGTH:
        parser.error(f"--sequence-length must be at least {MIN_OLIGO_LENGTH}")
    target, tilings = generate_cases(args.cases, args.sequence_length, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    with args.output.open("w", encoding="ascii", newline="") as output:
        output.write(
            f"# seed={args.seed}; target_length={len(target)}; cases={len(tilings)}\n"
        )
        output.write("tiling,target,segments\n")
        for tiling_index, segments in enumerate(tilings):
            encoded_segments = "|".join(f"{segment.start}:{segment.end}" for segment in segments)
            output.write(f"{tiling_index},{target},{encoded_segments}\n")

    print(f"Saved {len(tilings)} tilings to {args.output}")


if __name__ == "__main__":
    main()
