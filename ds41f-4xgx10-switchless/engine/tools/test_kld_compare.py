#!/usr/bin/env python3
import math
import random
import struct
import tempfile
import unittest
from pathlib import Path
import kld_compare


def write_dump(path: Path, rows: list[list[float]], seqs=None, batch_rows=1, steps=None):
    n_rows = len(rows)
    vocab = len(rows[0])
    if seqs is None:
        seqs = [(1024, 0, 0xDEADBEEF12345678)]
    if steps is None:
        steps = n_rows // (len(seqs) * batch_rows)
    with path.open("wb") as f:
        f.write(kld_compare.MAGIC)
        f.write(struct.pack("<4i", vocab, len(seqs), batch_rows, steps))
        for ctx, ced, h in seqs:
            f.write(struct.pack("<2iQ", ctx, ced, h))
        for row in rows:
            f.write(struct.pack(f"<{vocab}e", *row))


class TestKldCompare(unittest.TestCase):
    def test_exact_identity(self):
        rng = random.Random(7)
        rows = []
        for _ in range(4):
            logits = [rng.gauss(0.0, 2.0) for _ in range(128)]
            m = max(logits)
            lz = m + math.log(sum(math.exp(x - m) for x in logits))
            rows.append([x - lz for x in logits])
        with tempfile.TemporaryDirectory() as td:
            p1, p2 = Path(td) / "a.kl", Path(td) / "b.kl"
            write_dump(p1, rows)
            write_dump(p2, rows)
            res = kld_compare.compare_dumps(p1, p2)
            self.assertEqual(res["kl_mean"], 0.0)
            self.assertEqual(res["top1_match"], 1.0)
            self.assertTrue(res["bit_exact_fp16"])

    def test_known_bernoulli_kl(self):
        expected = 0.75 * math.log(1.5) + 0.25 * math.log(0.5)
        p = [[math.log(0.75), math.log(0.25)], [math.log(0.75), math.log(0.25)]]
        q = [[math.log(0.50), math.log(0.50)], [math.log(0.50), math.log(0.50)]]
        with tempfile.TemporaryDirectory() as td:
            p1, p2 = Path(td) / "p.kl", Path(td) / "q.kl"
            write_dump(p1, p)
            write_dump(p2, q)
            res = kld_compare.compare_dumps(p1, p2)
            self.assertAlmostEqual(res["kl_mean"], expected, places=3)
            self.assertFalse(res["bit_exact_fp16"])

    def test_mismatch_rejected(self):
        rows = [[math.log(1.0 / 16.0)] * 16, [math.log(1.0 / 16.0)] * 16]
        with tempfile.TemporaryDirectory() as td:
            p1, p2 = Path(td) / "a.kl", Path(td) / "b.kl"
            write_dump(p1, rows, seqs=[(1024, 0, 111)])
            write_dump(p2, rows, seqs=[(1024, 0, 222)])
            with self.assertRaises(ValueError):
                kld_compare.compare_dumps(p1, p2)


if __name__ == "__main__":
    unittest.main()
