"""Run from the Garnet root after building the three programs with k_const = 5."""

import argparse
from pathlib import Path
import re
import subprocess
import tempfile
import time


# Name, training features, labels, queries, expected predictions.
# For n = k below, the unique farthest point is first in all three final heaps.
CASES = (
    ("one-vote margin", [4, 3, 2, 1, 0], [0, 0, 2, 2, 2], [0], [2]),
    ("adjacent labels", [4, 3, 2, 1, 0], [0, 0, 1, 1, 1], [0], [1]),
    ("first maximum", [4, 3, 2, 1, 0], [4, 2, 2, 4, 1], [0], [4]),
    ("repeated queries", [1, 1, 1, 0, 0, 0], [1, 1, 1, 0, 0, 0], [0, 1, 0], [0, 1, 0]),
)


def run_pair(binary, work, port):
    logs = [work / "P0.log", work / "P1.log"]
    parties = []
    try:
        for party, log in enumerate(logs):
            args = [binary, str(party), "-pn", str(port), "-h", "localhost"]
            with log.open("w") as out:
                parties.append(subprocess.Popen(args, cwd=work, stdout=out, stderr=subprocess.STDOUT))
        deadline = time.monotonic() + 60
        while any(p.poll() is None for p in parties):
            if any(p.poll() for p in parties) or time.monotonic() >= deadline:
                break
            time.sleep(0.05)
    finally:
        for p in parties:
            if p.poll() is None:
                p.kill()
            p.wait()
    output = [log.read_text(errors="replace") for log in logs]
    scores = re.findall(r"(?m)^Prediction accuracy\s*:\s*(\S+)", output[1])
    if any(p.returncode for p in parties) or len(scores) != 1 or float(scores[0]) != 1:
        raise RuntimeError(f"Party failure, timeout or wrong prediction\nP0: {output[0]}\nP1: {output[1]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=15000, help="first of 36 free TCP ports")
    port = parser.parse_args().port
    binaries = [Path.cwd() / name for name in ("OHeapKNN.x", "OHeapKNN_b.x", "Heap_based.x")]
    with tempfile.TemporaryDirectory(prefix="oheapknn-") as directory:
        work = Path(directory)
        data = work / "Player-Data/Knn-Data/knn-1/iris-data"
        data.mkdir(parents=True)
        subprocess.run([binaries[0], "--generate-test-dcf"], cwd=work, check=True, timeout=30)
        for title, features, labels, queries, predictions in CASES:
            (data / "Knn-meta").write_text(f"1 {len(features)} {len(queries)}\n")
            for name, values in (("P0-0-X-Train", features), ("P0-0-Y-Train", labels),
                                 ("P1-0-X-Test", queries), ("P1-0-Y-Test", predictions)):
                (data / name).write_text("".join(f"{x}\n" for x in values))
            for binary in binaries:
                print(f"Testing {binary.name} — {title}", flush=True)
                run_pair(binary, work, port)
                port += 3
    print("All two-party classification tests passed.")


if __name__ == "__main__":
    main()
