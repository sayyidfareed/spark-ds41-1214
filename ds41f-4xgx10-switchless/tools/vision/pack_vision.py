#!/usr/bin/env python3
"""Extract vision/aligner/delimiter tensors from a sharded DeepSeek-V4.1-Flash checkpoint
into a single self-contained safetensors directory for vision_encoder.py.

DeepSeek-V4.1-Flash-1214 scatters vision.blocks.0..31 across shards 00003..00034
(~240+ GB of mixed shards) even though the vision weights themselves are ~850 MB.
This tool streams raw tensor bytes directly (zero float/bf16 re-encoding, pure stdlib)
and verifies per-tensor SHA-256 parity against the source shards.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import sys
from pathlib import Path

VISION_PREFIXES = ("vision.", "aligner.", "image_")
OUT_SHARD = "vision-packed.safetensors"


def read_st_header(path: Path) -> tuple[dict, int]:
    with path.open("rb") as f:
        raw_len = f.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"{path}: truncated header length")
        hlen = struct.unpack("<Q", raw_len)[0]
        if hlen == 0 or hlen > (100 << 20):
            raise ValueError(f"{path}: invalid header length {hlen}")
        hdr = json.loads(f.read(hlen).decode("utf-8"))
    return hdr, 8 + hlen


def pack_vision(ckpt_dir: Path, out_dir: Path, verify: bool = True) -> dict:
    idx_path = ckpt_dir / "model.safetensors.index.json"
    if not idx_path.is_file():
        raise FileNotFoundError(f"missing index: {idx_path}")
    idx = json.loads(idx_path.read_text(encoding="utf-8"))
    weight_map = idx.get("weight_map") or {}
    want = sorted(k for k in weight_map if k.startswith(VISION_PREFIXES))
    if not want:
        raise ValueError(f"no vision/aligner/image_ tensors found in {idx_path}")

    by_shard: dict[str, list[str]] = {}
    for k in want:
        by_shard.setdefault(weight_map[k], []).append(k)

    # First pass: inspect headers and compute packed offsets
    entries: list[tuple[str, Path, int, int, dict]] = []
    out_header: dict[str, dict] = {}
    cursor = 0
    for shard_name in sorted(by_shard):
        shard_path = ckpt_dir / shard_name
        if not shard_path.is_file():
            raise FileNotFoundError(f"missing source shard: {shard_path}")
        hdr, data_base = read_st_header(shard_path)
        for k in by_shard[shard_name]:
            if k not in hdr:
                raise KeyError(f"{shard_path}: missing tensor {k}")
            meta = hdr[k]
            off0, off1 = meta["data_offsets"]
            nbytes = off1 - off0
            if nbytes < 0:
                raise ValueError(f"{shard_path}: negative byte span for {k}")
            out_header[k] = {
                "dtype": meta["dtype"],
                "shape": meta["shape"],
                "data_offsets": [cursor, cursor + nbytes],
            }
            entries.append((k, shard_path, data_base + off0, nbytes, out_header[k]))
            cursor += nbytes

    out_dir.mkdir(parents=True, exist_ok=True)
    header_bytes = json.dumps(out_header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    pad = (-len(header_bytes)) % 8
    if pad:
        header_bytes += b" " * pad

    tmp_shard = out_dir / (OUT_SHARD + ".tmp")
    src_hashes: dict[str, str] = {}
    with tmp_shard.open("wb") as out_f:
        out_f.write(struct.pack("<Q", len(header_bytes)))
        out_f.write(header_bytes)
        cur_path: Path | None = None
        cur_f = None
        try:
            for k, shard_path, src_off, nbytes, _ in entries:
                if shard_path != cur_path:
                    if cur_f is not None:
                        cur_f.close()
                    cur_f = shard_path.open("rb")
                    cur_path = shard_path
                cur_f.seek(src_off)
                rem = nbytes
                h = hashlib.sha256() if verify else None
                while rem > 0:
                    chunk = cur_f.read(min(rem, 4 * 1024 * 1024))
                    if not chunk:
                        raise IOError(f"unexpected EOF reading {k} from {shard_path}")
                    out_f.write(chunk)
                    if h is not None:
                        h.update(chunk)
                    rem -= len(chunk)
                if h is not None:
                    src_hashes[k] = h.hexdigest()
        finally:
            if cur_f is not None:
                cur_f.close()

    final_shard = out_dir / OUT_SHARD
    os.replace(tmp_shard, final_shard)

    if verify:
        out_hdr, out_base = read_st_header(final_shard)
        if set(out_hdr.keys()) != set(want):
            raise AssertionError("packed header keys mismatch")
        with final_shard.open("rb") as f:
            for k in want:
                o0, o1 = out_hdr[k]["data_offsets"]
                f.seek(out_base + o0)
                rem = o1 - o0
                h = hashlib.sha256()
                while rem > 0:
                    chunk = f.read(min(rem, 4 * 1024 * 1024))
                    if not chunk:
                        raise IOError(f"unexpected EOF verifying {k}")
                    h.update(chunk)
                    rem -= len(chunk)
                if h.hexdigest() != src_hashes[k]:
                    raise AssertionError(f"SHA-256 mismatch for packed tensor {k}")

    # Write trimmed index
    trimmed_idx = {
        "metadata": {"total_size": cursor, "source_shards": len(by_shard), "tensors": len(want)},
        "weight_map": {k: OUT_SHARD for k in want},
    }
    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps(trimmed_idx, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    # Copy inference/ and config.json required by vision_encoder.py
    src_inf = ckpt_dir / "inference"
    if src_inf.is_dir():
        dst_inf = out_dir / "inference"
        if dst_inf.exists():
            shutil.rmtree(dst_inf)
        shutil.copytree(src_inf, dst_inf)
    src_cfg = ckpt_dir / "config.json"
    if src_cfg.is_file():
        shutil.copy2(src_cfg, out_dir / "config.json")

    shard_sha = hashlib.sha256(final_shard.read_bytes()).hexdigest()
    summary = {
        "tensors": len(want),
        "source_shards": len(by_shard),
        "payload_bytes": cursor,
        "file_bytes": final_shard.stat().st_size,
        "sha256": shard_sha,
        "out_dir": str(out_dir),
    }
    (out_dir / "pack-manifest.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Pack vision/aligner/image_ tensors into one safetensors shard.")
    ap.add_argument("--ckpt", required=True, help="Source checkpoint directory with model.safetensors.index.json")
    ap.add_argument("--out", required=True, help="Output vision model directory for vision_encoder.py")
    ap.add_argument("--no-verify", action="store_true", help="Skip readback SHA-256 verification")
    args = ap.parse_args()
    summary = pack_vision(Path(args.ckpt), Path(args.out), verify=not args.no_verify)
    print(
        f"packed {summary['tensors']} tensors from {summary['source_shards']} shards -> "
        f"{summary['file_bytes']/1e6:.2f} MB (sha256={summary['sha256'][:16]}...)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
