"""Black-box correctness checks. Only these disposable tests see both shares."""

from pathlib import Path
from stat import S_IMODE
from struct import Struct
from subprocess import DEVNULL, run
from tempfile import TemporaryDirectory
import unittest


DEALER = Path(__file__).resolve().parents[1] / "dealer"
MASK = (1 << 64) - 1
EDGE = (0, 1, 2, MASK, MASK - 1, 1 << 63, (1 << 63) - 1)


def split(value, offset):
    """Deterministic test inputs only. Each share lies in the 64-bit ring."""
    return offset & MASK, (value - offset) & MASK


class DealerTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def invoke(self, *args):
        return run([DEALER, *map(str, args)], cwd=self.root, timeout=15,
                   stdout=DEVNULL, stderr=DEVNULL).returncode

    def generate(self, kind, count, name):
        target = self.root / name
        self.assertEqual(self.invoke(kind, count, target), 0)
        self.assertEqual(S_IMODE(target.stat().st_mode) & 0o077, 0)
        record = Struct("<QQQ" if kind == "triples" else "<QQ")
        files = []
        for party in ("p0", "p1"):
            path = target / party / "shares.bin"
            self.assertEqual(S_IMODE(path.stat().st_mode), 0o600)
            self.assertEqual(path.stat().st_size, count * record.size)
            files.append(record.iter_unpack(path.read_bytes()))
        return zip(*files)

    def test_triples(self):
        # A partial last block also exercises the streaming writer.
        for i, (left, right) in enumerate(self.generate("triples", 65539, "t")):
            a, b, c = zip(left, right)
            self.assertTrue((sum(a) * sum(b) - sum(c)) & MASK == 0)
            x, y = EDGE[i % len(EDGE)], EDGE[(i // len(EDGE)) % len(EDGE)]
            xs, ys = split(x, MASK - i), split(y, (1 << 63) + i)
            d = sum(xs[j] - a[j] for j in (0, 1)) & MASK
            e = sum(ys[j] - b[j] for j in (0, 1)) & MASK
            out0 = (c[0] + d * b[0] + e * a[0] + d * e) & MASK
            out1 = (c[1] + d * b[1] + e * a[1]) & MASK
            self.assertTrue((out0 + out1 - x * y) & MASK == 0)

    def test_squares(self):
        for i, (left, right) in enumerate(self.generate("squares", 65539, "s")):
            r, r2 = zip(left, right)
            self.assertTrue((sum(r) ** 2 - sum(r2)) & MASK == 0)
            z = EDGE[i % len(EDGE)]
            zs = split(z, MASK - i)
            opened = sum(zs[j] + r[j] for j in (0, 1)) & MASK
            out0 = (opened ** 2 - 2 * opened * r[0] + r2[0]) & MASK
            out1 = (r2[1] - 2 * opened * r[1]) & MASK
            self.assertTrue((out0 + out1 - z * z) & MASK == 0)

    def test_independent_runs(self):
        # Detect accidental deterministic repeats, not RNG quality.
        for kind in ("squares", "triples"):
            first = list(self.generate(kind, 8, kind + "-a"))
            second = list(self.generate(kind, 8, kind + "-b"))
            for j in (0, 1):
                self.assertTrue(any(a[j] != b[j] for a, b in zip(first, second)))
            self.assertTrue(any((a[0][0] + a[1][0] - b[0][0] - b[1][0]) & MASK
                                for a, b in zip(first, second)))

    def test_existing_directory(self):
        original = list(self.generate("triples", 1, "existing"))
        self.assertNotEqual(self.invoke("triples", 2, self.root / "existing"), 0)
        for party in (0, 1):
            data = self.root / "existing" / f"p{party}" / "shares.bin"
            self.assertTrue(data.read_bytes() == Struct("<QQQ").pack(*original[0][party]))

    def test_invalid_arguments(self):
        target = self.root / "invalid"
        for args in [(), ("squares", "1"), ("bogus", "1", target),
                     ("triples", "1", target, "extra"),
                     *(("triples", n, target) for n in ("0", "-1", "2x", str(1 << 64)))]:
            with self.subTest(args=args):
                self.assertNotEqual(self.invoke(*args), 0)
                self.assertFalse(target.exists())


if __name__ == "__main__":
    unittest.main()
