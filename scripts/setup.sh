#!/usr/bin/env bash
# End-to-end weight download, vision packing, 4-rank conversion/verification, and SSH distribution.
set -euo pipefail
umask 077

REPO_ROOT=$(cd "$(dirname "$0")/.." && pwd)
SRC="$REPO_ROOT/ds41f-4xgx10-switchless"
BUILD_ROOT="${BUILD_ROOT:-$REPO_ROOT/.build}"

LOCAL_CONF="$REPO_ROOT/scripts/local.sh"
if [ ! -f "$LOCAL_CONF" ]; then
  echo "ERROR: $LOCAL_CONF not found. Copy scripts/local.sh.example -> scripts/local.sh and edit it first." >&2
  exit 1
fi
# shellcheck disable=SC1090
source "$LOCAL_CONF"

[ -f "$FLEET_CONF" ] || { echo "ERROR: FLEET_CONF not found: $FLEET_CONF" >&2; exit 1; }
export FLEET="$FLEET_CONF"
# shellcheck disable=SC1090
source "$SRC/engine/server/fleet.sh"
fleet_load "$FLEET"

SKIP_DOWNLOAD=0
SKIP_SYNC=0
RAW_DIR=""

while [ $# -gt 0 ]; do
  case "$1" in
    --skip-download) SKIP_DOWNLOAD=1; shift ;;
    --skip-sync) SKIP_SYNC=1; shift ;;
    --raw-dir) RAW_DIR="$2"; shift 2 ;;
    -h|--help)
      echo "Usage: $0 [--skip-download] [--skip-sync] [--raw-dir PATH]"
      exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

MODEL_SOURCE="${MODEL_SOURCE:-official}"
if [ "$MODEL_SOURCE" = "derisked" ]; then
  HF_REPO="${MODEL_REPO_DERISKED:-Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8}"
  RAW_DIR="${RAW_DIR:-$DATA_DIR/raw-derisked}"
else
  HF_REPO="${MODEL_REPO_OFFICIAL:-deepseek-ai/DeepSeek-V4.1-Flash-1214}"
  RAW_DIR="${RAW_DIR:-$DATA_DIR/raw}"
fi

STAGE_BIN="$DATA_DIR/bin"
VISION_DIR="$DATA_DIR/vision-model"
SSH_OPTS=(-o BatchMode=yes -o ConnectTimeout=10)

mkdir -p "$DATA_DIR" "$STAGE_BIN" "$RAW_DIR" "$DATA_DIR/spill"

# 0. Ensure binaries are built and staged
if [ ! -x "$BUILD_ROOT/engine/server/dsgb10_rank" ] || [ ! -x "$BUILD_ROOT/rust-target/release/dsfront" ]; then
  "$REPO_ROOT/scripts/build.sh"
fi

echo "==> Staging binaries into $STAGE_BIN"
install -m 755 "$BUILD_ROOT/engine/server/dsgb10_rank" "$STAGE_BIN/dsgb10_rank"
install -m 755 "$BUILD_ROOT/engine/weights/dsw_convert" "$STAGE_BIN/dsw_convert"
install -m 755 "$BUILD_ROOT/engine/weights/dsw_verify" "$STAGE_BIN/dsw_verify"
install -m 755 "$BUILD_ROOT/engine/engram/engram_pack" "$STAGE_BIN/engram_pack"
install -m 755 "$BUILD_ROOT/engine/engram/engram_rowcheck" "$STAGE_BIN/engram_rowcheck"
install -m 755 "$BUILD_ROOT/rust-target/release/dsfront" "$STAGE_BIN/dsfront"
install -m 644 "$SRC/tools/stack4/cfmlp_cml.bin" "$STAGE_BIN/cfmlp_cml.bin"
install -m 755 "$SRC/tools/vision/vision_encoder.py" "$STAGE_BIN/vision_encoder.py"
install -m 644 "$SRC/tools/vision/jpeg_recovery.py" "$STAGE_BIN/jpeg_recovery.py"

# 1. Generate a chmod 600 API key if missing
if [ ! -f "$API_KEY_FILE" ]; then
  mkdir -p "$(dirname "$API_KEY_FILE")"
  python3 -c 'import secrets; print("sk-spark-" + secrets.token_hex(24))' > "$API_KEY_FILE"
  chmod 600 "$API_KEY_FILE"
  echo "==> Created API key (mode 600): $API_KEY_FILE"
fi

# 2. Download checkpoint weights
if [ "$SKIP_DOWNLOAD" = 0 ]; then
  echo "==> Downloading $HF_REPO -> $RAW_DIR (resumable)"
  if command -v hf >/dev/null 2>&1; then
    hf download "$HF_REPO" --local-dir "$RAW_DIR"
  elif command -v huggingface-cli >/dev/null 2>&1; then
    huggingface-cli download "$HF_REPO" --local-dir "$RAW_DIR"
  else
    python3 -c 'import sys; from huggingface_hub import snapshot_download; snapshot_download(repo_id=sys.argv[1], local_dir=sys.argv[2])' "$HF_REPO" "$RAW_DIR"
  fi
fi

[ -f "$RAW_DIR/tokenizer.json" ] || { echo "ERROR: $RAW_DIR/tokenizer.json missing" >&2; exit 1; }
[ -f "$RAW_DIR/model.safetensors.index.json" ] || { echo "ERROR: $RAW_DIR/model.safetensors.index.json missing" >&2; exit 1; }
cp -f "$RAW_DIR/tokenizer.json" "$STAGE_BIN/tokenizer.json"

# 3. Pack vision tensors (1214 scatters vision.blocks.* across shards 00001..00034)
if [ "${ENABLE_VISION:-1}" = 1 ] && [ ! -f "$VISION_DIR/pack-manifest.json" ]; then
  echo "==> Packing vision/aligner/image_ tensors -> $VISION_DIR"
  python3 "$SRC/tools/vision/pack_vision.py" --ckpt "$RAW_DIR" --out "$VISION_DIR"
fi

# 4. Generate engram_hashmap.bin once using Python stdlib
HASHMAP_FILE="$DATA_DIR/engram_hashmap.bin"
if [ ! -f "$HASHMAP_FILE" ]; then
  echo "==> Generating Engram hash map -> $HASHMAP_FILE"
  python3 "$SRC/engine/engram/py/make_hashmap_stdlib.py" "$RAW_DIR" "$HASHMAP_FILE"
fi

# 5. Convert & verify all 4 ranks sequentially (evicting page cache before each rank to prevent GB10 CUDA OOM)
for rank in 0 1 2 3; do
  rdir="$DATA_DIR/ranks/rank${rank}"
  mkdir -p "$rdir"
  cp -f "$HASHMAP_FILE" "$rdir/engram_hashmap.bin"

  if [ ! -f "$rdir/rank${rank}.dsw" ]; then
    echo "==> Converting rank ${rank} (.dsw)..."
    python3 "$SRC/engine/server/tools/evict_cache.py" "$RAW_DIR"/*.safetensors >/dev/null 2>&1 || true
    nice -n 10 "$STAGE_BIN/dsw_convert" \
      --ckpt "$RAW_DIR" --rank "$rank" --out "$rdir/rank${rank}.dsw" \
      --world 4 --threads 4 --mem-gib 2
  fi
  if [ ! -f "$rdir/rank${rank}.dsw.verified" ]; then
    echo "==> Verifying rank ${rank} (.dsw CRC)..."
    "$STAGE_BIN/dsw_verify" --ckpt "$RAW_DIR" --file "$rdir/rank${rank}.dsw" --threads 4 --crc-only
    touch "$rdir/rank${rank}.dsw.verified"
  fi
  if [ ! -f "$rdir/engram-l1-r${rank}of4.bin" ] || [ ! -f "$rdir/engram-l14-r${rank}of4.bin" ]; then
    echo "==> Packing rank ${rank} Engram shards..."
    nice -n 10 "$STAGE_BIN/engram_pack" "$RAW_DIR" "$rdir" "$rank"
  fi
  if [ ! -f "$rdir/engram.verified" ]; then
    echo "==> Row-checking rank ${rank} Engram shards..."
    "$STAGE_BIN/engram_rowcheck" "$rdir/engram-l1-r${rank}of4.bin" "$RAW_DIR" 512
    "$STAGE_BIN/engram_rowcheck" "$rdir/engram-l14-r${rank}of4.bin" "$RAW_DIR" 512
    touch "$rdir/engram.verified"
  fi
  (cd "$rdir" && sha256sum "rank${rank}.dsw" "engram-l1-r${rank}of4.bin" "engram-l14-r${rank}of4.bin" engram_hashmap.bin > SHA256SUMS)
done

# 6. Distribute ranks 1-3 + cfmlp_cml.bin to workers over SSH and verify SHA-256
if [ "$SKIP_SYNC" = 0 ]; then
  remote_bin_rel=$(fleet_rel "$FLEET_BIN_DIR")
  for rank in 1 2 3; do
    worker=$(fleet_get "RANK${rank}_SSH")
    remote_rank_raw=$(fleet_rank "$(fleet_get "RANK${rank}_ENGRAM")" "$rank")
    remote_spill_raw=$(fleet_rank "$(fleet_get "RANK${rank}_SPILL")" "$rank")
    remote_rank_rel=$(fleet_rel "$remote_rank_raw")
    remote_spill_rel=$(fleet_rel "$remote_spill_raw")
    local_rank_dir="$DATA_DIR/ranks/rank${rank}"

    echo "==> Syncing rank ${rank} -> ${worker}:${remote_rank_raw}"
    ssh "${SSH_OPTS[@]}" "$worker" "mkdir -p \"$remote_rank_rel\" \"$remote_spill_rel\" \"$remote_bin_rel\""
    rsync -ah --progress \
      "$local_rank_dir/rank${rank}.dsw" \
      "$local_rank_dir/engram-l1-r${rank}of4.bin" \
      "$local_rank_dir/engram-l14-r${rank}of4.bin" \
      "$local_rank_dir/engram_hashmap.bin" \
      "$local_rank_dir/SHA256SUMS" \
      "${worker}:${remote_rank_rel}/"
    rsync -ah "$STAGE_BIN/cfmlp_cml.bin" "${worker}:${remote_bin_rel}/"
    echo "==> Verifying SHA-256 on ${worker}..."
    ssh "${SSH_OPTS[@]}" "$worker" "cd \"$remote_rank_rel\" && sha256sum -c SHA256SUMS"
  done
fi

echo "==> Setup complete! Start the 4-Spark cluster with: ./start.sh"
