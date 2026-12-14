#!/usr/bin/env python3
"""Unit test for pack_vision.py across scattered multi-shard synthetic checkpoints."""
import json
import struct
import tempfile
from pathlib import Path

from pack_vision import OUT_SHARD, pack_vision, read_st_header


def write_st(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> None:
    hdr = {}
    cursor = 0
    chunks = []
    for k, (dtype, shape, raw) in tensors.items():
        hdr[k] = {"dtype": dtype, "shape": shape, "data_offsets": [cursor, cursor + len(raw)]}
        cursor += len(raw)
        chunks.append(raw)
    hb = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for c in chunks:
            f.write(c)


def test_scattered_vision_shards() -> None:
    with tempfile.TemporaryDirectory() as td:
        ckpt = Path(td) / "ckpt"
        out = Path(td) / "vision_out"
        (ckpt / "inference").mkdir(parents=True)
        (ckpt / "inference" / "config.json").write_text(json.dumps({"vision_n_layers": 2}))
        (ckpt / "inference" / "vision.py").write_text("# vision stub\n")
        (ckpt / "config.json").write_text(json.dumps({"model_type": "deepseek_v4"}))

        s1 = {
            "vision.patch.weight": ("BF16", [2, 2], b"\x01\x02\x03\x04\x05\x06\x07\x08"),
            "image_start": ("BF16", [4], b"\x10\x11\x12\x13\x14\x15\x16\x17"),
            "model.embed_tokens.weight": ("BF16", [2, 2], b"\xaa" * 8),
        }
        s2 = {
            "aligner.proj.weight": ("F32", [2], b"\x20\x21\x22\x23\x24\x25\x26\x27"),
            "image_newline": ("BF16", [4], b"\x30\x31\x32\x33\x34\x35\x36\x37"),
            "image_end": ("BF16", [4], b"\x40\x41\x42\x43\x44\x45\x46\x47"),
        }
        s3 = {
            "vision.blocks.0.norm.weight": ("F32", [3], b"\x50\x51\x52\x53\x54\x55\x56\x57\x58\x59\x5a\x5b"),
            "layers.0.attn.wo_a.weight": ("F8_E4M3", [4], b"\xff\xfe\xfd\xfc"),
        }
        s4 = {
            "vision.blocks.31.mlp.weight": ("BF16", [2, 3], b"\x60\x61\x62\x63\x64\x65\x66\x67\x68\x69\x6a\x6b"),
        }
        shards = {
            "model-00001-of-00004.safetensors": s1,
            "model-00002-of-00004.safetensors": s2,
            "model-00003-of-00004.safetensors": s3,
            "model-00004-of-00004.safetensors": s4,
        }
        wm = {}
        for fn, ts in shards.items():
            write_st(ckpt / fn, ts)
            for k in ts:
                wm[k] = fn
        (ckpt / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": wm}))

        summary = pack_vision(ckpt, out, verify=True)
        assert summary["tensors"] == 7, summary
        assert summary["source_shards"] == 4, summary
        assert (out / "inference" / "vision.py").is_file()
        assert (out / "inference" / "config.json").is_file()
        idx = json.loads((out / "model.safetensors.index.json").read_text())
        assert set(idx["weight_map"].keys()) == {
            "vision.patch.weight",
            "image_start",
            "aligner.proj.weight",
            "image_newline",
            "image_end",
            "vision.blocks.0.norm.weight",
            "vision.blocks.31.mlp.weight",
        }
        assert all(v == OUT_SHARD for v in idx["weight_map"].values())

        hdr, base = read_st_header(out / OUT_SHARD)
        with (out / OUT_SHARD).open("rb") as f:
            for fn, ts in shards.items():
                for k, (dt, sh, raw) in ts.items():
                    if not k.startswith(("vision.", "aligner.", "image_")):
                        assert k not in hdr
                        continue
                    assert hdr[k]["dtype"] == dt
                    assert hdr[k]["shape"] == sh
                    o0, o1 = hdr[k]["data_offsets"]
                    f.seek(base + o0)
                    assert f.read(o1 - o0) == raw
    print("PASS: test_pack_vision")


if __name__ == "__main__":
    test_scattered_vision_shards()
