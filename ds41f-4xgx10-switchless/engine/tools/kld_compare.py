#!/usr/bin/env python3
"""
Exact full-vocabulary float64 KL divergence & top-k verifier for BDSKL001 dumps
written by dsgb10_rank --mode batch --batch-tf --kl-out FILE.

Zero external dependencies (uses numpy fast path when available, pure stdlib fallback otherwise).
Binary format (little-endian):
  8 B  magic: b"BDSKL001"
  4*i32 header: (vocab, sessions, batch_rows, steps)
  For each session s in 0..sessions-1:
    2*i32 (ctx, ced), u64 fnv64_token_hash
  Followed by (steps * sessions * batch_rows) rows of `vocab` IEEE-754 float16 log-probs.
"""
from __future__ import annotations

import argparse
import heapq
import json
import math
import struct
import sys
from pathlib import Path

try:
    import numpy as np  # type: ignore
except ImportError:
    np = None

MAGIC = b"BDSKL001"


def parse_header(data: bytes, path: str | Path) -> tuple[dict, int, int]:
    if len(data) < 24 or data[:8] != MAGIC:
        raise ValueError(f"{path}: bad magic (expected {MAGIC!r})")
    vocab, sessions, batch_rows, steps = struct.unpack_from("<4i", data, 8)
    if vocab <= 0 or sessions <= 0 or batch_rows <= 0 or steps <= 0:
        raise ValueError(f"{path}: invalid header {(vocab, sessions, batch_rows, steps)}")
    off = 24
    seqs = []
    for _ in range(sessions):
        ctx, ced, h = struct.unpack_from("<2iQ", data, off)
        seqs.append({"ctx": ctx, "ced": bool(ced), "token_hash": f"{h:016x}"})
        off += 16
    total_rows = steps * sessions * batch_rows
    expected_bytes = off + total_rows * vocab * 2
    if len(data) != expected_bytes:
        raise ValueError(f"{path}: size {len(data)} != expected {expected_bytes}")
    meta = {"vocab": vocab, "sessions": sessions, "batch_rows": batch_rows, "steps": steps, "seqs": seqs}
    return meta, off, total_rows


def _percentile(vals: list[float], pct: float) -> float:
    s = sorted(vals)
    if len(s) == 1:
        return s[0]
    k = (len(s) - 1) * (pct / 100.0)
    lo = int(math.floor(k))
    hi = min(len(s) - 1, lo + 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def compare_dumps(ref_path: str | Path, cand_path: str | Path) -> dict:
    ref_raw = Path(ref_path).read_bytes()
    cand_raw = Path(cand_path).read_bytes()
    ref_meta, off, n_rows = parse_header(ref_raw, ref_path)
    cand_meta, _, _ = parse_header(cand_raw, cand_path)
    if ref_meta != cand_meta:
        raise ValueError(f"metadata mismatch:\n  ref ={ref_meta}\n  cand={cand_meta}")

    vocab = ref_meta["vocab"]
    bit_exact = ref_raw[off:] == cand_raw[off:]
    kls: list[float] = []
    tvs: list[float] = []
    top1_eq = 0
    top5_eq = 0
    max_abs_lp = 0.0

    if np is not None:
        ref_lp = np.frombuffer(ref_raw, dtype="<f2", offset=off).reshape(n_rows, vocab)
        cand_lp = np.frombuffer(cand_raw, dtype="<f2", offset=off).reshape(n_rows, vocab)
        for r in range(n_rows):
            lr = ref_lp[r].astype(np.float64)
            lc = cand_lp[r].astype(np.float64)
            if not (np.all(np.isfinite(lr)) and np.all(np.isfinite(lc))):
                raise ValueError(f"non-finite log-prob in row {r}")
            max_abs_lp = max(max_abs_lp, float(np.max(np.abs(lr - lc))))
            lr -= np.logaddexp.reduce(lr)
            lc -= np.logaddexp.reduce(lc)
            pr = np.exp(lr)
            pc = np.exp(lc)
            kls.append(max(0.0, float(np.sum(pr * (lr - lc)))))
            tvs.append(0.5 * float(np.sum(np.abs(pr - pc))))
            r_top1 = int(np.argmax(lr))
            c_top1 = int(np.argmax(lc))
            if r_top1 == c_top1:
                top1_eq += 1
            r_top5 = set(np.argpartition(lr, -min(5, vocab))[-min(5, vocab):].tolist())
            if c_top1 in r_top5:
                top5_eq += 1
    else:
        fmt = f"<{vocab}e"
        row_bytes = vocab * 2
        for r in range(n_rows):
            ro = off + r * row_bytes
            lr_raw = struct.unpack_from(fmt, ref_raw, ro)
            lc_raw = struct.unpack_from(fmt, cand_raw, ro)
            mr = -math.inf
            mc = -math.inf
            r_top1 = 0
            c_top1 = 0
            for i in range(vocab):
                a = lr_raw[i]
                b = lc_raw[i]
                if not (math.isfinite(a) and math.isfinite(b)):
                    raise ValueError(f"non-finite log-prob in row {r}")
                d = abs(a - b)
                if d > max_abs_lp:
                    max_abs_lp = d
                if a > mr:
                    mr = a
                    r_top1 = i
                if b > mc:
                    mc = b
                    c_top1 = i
            sr = math.fsum(math.exp(x - mr) for x in lr_raw)
            sc = math.fsum(math.exp(x - mc) for x in lc_raw)
            lzr = mr + math.log(sr)
            lzc = mc + math.log(sc)
            kl = math.fsum(math.exp(lr_raw[i] - lzr) * ((lr_raw[i] - lzr) - (lc_raw[i] - lzc)) for i in range(vocab))
            tv = 0.5 * math.fsum(abs(math.exp(lr_raw[i] - lzr) - math.exp(lc_raw[i] - lzc)) for i in range(vocab))
            kls.append(max(0.0, kl))
            tvs.append(tv)
            if r_top1 == c_top1:
                top1_eq += 1
            top5 = {idx for _, idx in heapq.nlargest(min(5, vocab), ((lr_raw[i], i) for i in range(vocab)))}
            if c_top1 in top5:
                top5_eq += 1

    return {
        "rows": n_rows,
        "vocab": vocab,
        "sessions": ref_meta["sessions"],
        "kl_mean": math.fsum(kls) / n_rows,
        "kl_p50": _percentile(kls, 50.0),
        "kl_p95": _percentile(kls, 95.0),
        "kl_max": max(kls),
        "tv_mean": math.fsum(tvs) / n_rows,
        "top1_match": top1_eq / n_rows,
        "top5_cover": top5_eq / n_rows,
        "max_abs_lp_diff": max_abs_lp,
        "bit_exact_fp16": bit_exact,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Compare two BDSKL001 full-vocab log-prob dumps.")
    ap.add_argument("ref", help="Reference BDSKL001 dump")
    ap.add_argument("cand", help="Candidate BDSKL001 dump")
    ap.add_argument("--max-kl", type=float, default=None, help="Fail (exit 1) if kl_mean > max_kl")
    ap.add_argument("--exact", action="store_true", help="Require bit-exact FP16 equality and kl_mean == 0")
    ap.add_argument("--json", action="store_true", help="Emit JSON summary")
    args = ap.parse_args()

    res = compare_dumps(args.ref, args.cand)
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(
            f"rows={res['rows']} vocab={res['vocab']} kl_mean={res['kl_mean']:.6f} "
            f"kl_p95={res['kl_p95']:.6f} kl_max={res['kl_max']:.6f} "
            f"top1={res['top1_match']*100:.2f}% tv={res['tv_mean']:.6f} "
            f"bit_exact_fp16={res['bit_exact_fp16']}"
        )
    if args.exact and (not res["bit_exact_fp16"] or res["kl_mean"] != 0.0):
        return 1
    if args.max_kl is not None and res["kl_mean"] > args.max_kl:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
