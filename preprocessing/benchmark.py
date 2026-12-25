"""Measure generation of the Beaver material required by one query."""
import argparse
import csv
import json
import statistics
import subprocess
import sys
from pathlib import Path

DEALER = Path(__file__).resolve().with_name("dealer")
CASES = [(1000, 10), (1000, 20), (1000, 100), (1000, 500), (10000, 10)]


def workloads(n, k, combined=False):
    if not 1 <= k <= n:
        raise ValueError("expected 1 <= k <= n")
    # Protocol 2 uses four secret multiplications per CompareSwap.
    logp = (n - 1).bit_length()
    padded = 1 << logp
    vote = k * k + 4 * (k - 1)
    stds = 4 * n * k
    bitonic = padded * logp * (logp + 1)  # four times comparator count
    if combined:
        return [("STDS+Voting", stds + vote), ("Bitonic+Voting", bitonic + vote)]
    return [("STDS", stds), ("Bitonic", bitonic), ("Voting", vote)]


def measure(count):
    if count == 0:  # Full bitonic sort of a singleton needs no comparators.
        return None
    data = json.loads(subprocess.check_output([DEALER, "triples", str(count), "--bench"]))
    if (data["mode"] != "memory" or data["kind"] != "triples"
            or data["records"] != count or data["payload_bytes_per_party"] != 24 * count
            or data["payload_bytes_total"] != 48 * count
            or not 0 <= data["generation_s"] <= data["wall_s"]):
        raise RuntimeError("unexpected dealer output")
    return data["generation_s"]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, help="training set size (requires --k)")
    ap.add_argument("--k", type=int, help="number of neighbors (requires --n)")
    ap.add_argument("--repeat", type=int, default=3, help="fresh processes per measurement")
    ap.add_argument("--combined", action="store_true",
                    help="time selection and voting triples together for each method")
    args = ap.parse_args()
    if args.repeat < 1:
        ap.error("--repeat must be positive")
    if (args.n is None) != (args.k is None):
        ap.error("supply both --n and --k, or neither")
    if args.n is not None and not 1 <= args.k <= args.n:
        ap.error("expected 1 <= k <= n")
    cases = CASES if args.n is None else [(args.n, args.k)]
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["n", "k", "workload", "triples", "payload_bytes_per_party",
                  "payload_bytes_total", "repeats", "generation_mean_s",
                  "generation_sample_sd_s"] + [f"run_{i+1}_s" for i in range(args.repeat)])
    for n, k in cases:
        for label, count in workloads(n, k, args.combined):
            times = [measure(count) for _ in range(args.repeat)] if count else []
            out.writerow([n, k, label, count, 24*count, 48*count, len(times),
                          statistics.mean(times) if times else "N/A",
                          statistics.stdev(times) if len(times) > 1 else "N/A"]
                         + (times or ["N/A"] * args.repeat))


if __name__ == "__main__":
    main()
