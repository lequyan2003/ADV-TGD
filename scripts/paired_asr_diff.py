"""Is the ASR difference between two runs on the same pairs larger than the noise?

Per run it prints the ASR with its 95 % Wilson interval; for the pair of runs it prints the paired difference
(pairs matched by pair_id) with a 95 % bootstrap interval and the numbers of pairs only one run wins.

Run from the project root, runs given as TAG:VICTIM:
    python scripts/paired_asr_diff.py --dir reports/p200 p200base:IR152 p200arc:IR152
"""
import argparse
import csv
import os
import random

Z = 1.96


def wilson(hits, n):
    """95 % Wilson score interval of a proportion, in percent."""
    p = hits / n
    centre = (p + Z ** 2 / (2 * n)) / (1 + Z ** 2 / n)
    half = Z * (p * (1 - p) / n + Z ** 2 / (4 * n ** 2)) ** 0.5 / (1 + Z ** 2 / n)
    return 100 * (centre - half), 100 * (centre + half)


def passes(directory, tag, victim):
    """pair_id -> whether the victim accepts the final image (a failed pair counts as a miss)."""
    with open(os.path.join(directory, f"per_pair_{tag}_ccs_eval.csv"), newline="") as f:
        return {r["pair_id"]: r["status"] == "Success" and r[f"pass_{victim}"] == "1" for r in csv.DictReader(f)}


def paired_diff(a, b, resamples=10000, seed=0):
    """(difference in points B - A, 95 % bootstrap interval, pairs only B wins, pairs only A wins)."""
    ids = sorted(set(a) & set(b))
    deltas = [int(b[i]) - int(a[i]) for i in ids]
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(deltas, k=len(deltas))) / len(deltas) for _ in range(resamples))
    low, high = means[int(0.025 * resamples)], means[int(0.975 * resamples) - 1]
    return (100 * sum(deltas) / len(deltas), (100 * low, 100 * high),
            sum(d > 0 for d in deltas), sum(d < 0 for d in deltas))


def parse_spec(spec):
    tag, _, victim = spec.partition(":")
    if not (tag and victim):
        raise argparse.ArgumentTypeError(f"expected TAG:VICTIM, got {spec!r}")
    return tag, victim


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs=2, type=parse_spec, metavar="TAG:VICTIM")
    ap.add_argument("--dir", default=".", help="folder holding the per-pair CSVs")
    args = ap.parse_args()

    results = [passes(args.dir, *spec) for spec in args.runs]
    for (tag, victim), res in zip(args.runs, results):
        hits, n = sum(res.values()), len(res)
        low, high = wilson(hits, n)
        print(f"{tag:12s} {victim:10s} ASR {100 * hits / n:5.1f} %  95% CI [{low:.1f}, {high:.1f}]  n={n}")
    diff, (low, high), only_b, only_a = paired_diff(*results)
    print(f"{args.runs[1][0]} - {args.runs[0][0]}: {diff:+.1f} points, 95% CI [{low:+.1f}, {high:+.1f}]; "
          f"only {args.runs[1][0]} passes {only_b}, only {args.runs[0][0]} passes {only_a}")


if __name__ == "__main__":
    main()
