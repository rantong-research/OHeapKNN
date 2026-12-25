"""Validate the count model and the public benchmark interface."""
import csv
import io
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmark import workloads


class CountsTest(unittest.TestCase):
    def test_counts(self):
        self.assertEqual(dict(workloads(1000, 500)), {
            "STDS": 2000000, "Bitonic": 112640, "Voting": 251996})
        self.assertEqual(dict(workloads(1000, 500, combined=True)), {
            "STDS+Voting": 2251996, "Bitonic+Voting": 364636})
        self.assertEqual(dict(workloads(10000, 10)), {
            "STDS": 400000, "Bitonic": 3440640, "Voting": 136})
        self.assertEqual(dict(workloads(1, 1))["Bitonic"], 0)
        for n, k in [(1, 0), (1, 2), (0, 0)]:
            with self.assertRaises(ValueError):
                workloads(n, k)

    def test_benchmark(self):
        data = subprocess.check_output(
            [sys.executable, ROOT / "benchmark.py", "--n", "5", "--k", "2", "--repeat", "2"],
            text=True, timeout=15)
        rows = list(csv.DictReader(io.StringIO(data)))
        self.assertEqual([int(r["triples"]) for r in rows], [40, 96, 8])
        for r in rows:
            self.assertEqual(int(r["payload_bytes_total"]), int(r["triples"])*48)
            self.assertEqual(int(r["payload_bytes_per_party"]), int(r["triples"])*24)
            self.assertEqual(int(r["repeats"]), 2)
            self.assertAlmostEqual(float(r["generation_mean_s"]),
                                   (float(r["run_1_s"]) + float(r["run_2_s"]))/2)
            self.assertGreaterEqual(float(r["generation_sample_sd_s"]), 0)


if __name__ == "__main__":
    unittest.main()
