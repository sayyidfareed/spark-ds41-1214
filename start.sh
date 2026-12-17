#!/usr/bin/env bash
# Start spark-ds41-1214 4x DGX Spark cluster (DeepSeek-V4.1-Flash-1214).
set -euo pipefail

REPO_ROOT=$(cd "$(dirname "$0")" && pwd)
SRC="$REPO_ROOT/ds41f-4xgx10-switchless"
LOCAL_CONF="$REPO_ROOT/scripts/local.sh"

if [ ! -f "$LOCAL_CONF" ]; then
  echo "ERROR: $LOCAL_CONF not found. Copy scripts/local.sh.example -> scripts/local.sh first." >&2
  exit 1
fi
# shellcheck disable=SC1090
source "$LOCAL_CONF"

# Allow caller (e.g., start-switchless.sh) to override TOPOLOGY
TOPOLOGY="${TOPOLOGY_OVERRIDE:-${TOPOLOGY:-ring}}"
ACTION="${1:-start}"

[ -f "$FLEET_CONF" ] || { echo "ERROR: FLEET_CONF not found: $FLEET_CONF" >&2; exit 1; }
STAGE_BIN="$DATA_DIR/bin"
VISION_DIR="$DATA_DIR/vision-model"
VISION_PID_FILE="$DATA_DIR/vision.pid"
SECURE_PID_FILE="$DATA_DIR/secure-front.pid"

# 1. Start optional Vision sidecar before dsfront so multimodal requests work immediately
if [ "${ENABLE_VISION:-1}" = 1 ] && { [ "$ACTION" = "start" ] || [ "$ACTION" = "restart" ]; }; then
  if ! ss -ltn | grep -q "${VISION_HOST:-127.0.0.1}:${VISION_PORT:-18950} "; then
    echo "==> Starting vision encoder on ${VISION_HOST:-127.0.0.1}:${VISION_PORT:-18950}"
    mkdir -p "$DATA_DIR/logs"
    if [ "${VISION_MODE:-host}" = "docker" ]; then
      docker rm -f spark-ds41-vision >/dev/null 2>&1 || true
      docker run -d --name spark-ds41-vision --restart unless-stopped --gpus all --net=host --memory=6g \
        -e VISION_PRELOAD=1 \
        -v "$VISION_DIR:/model:ro" \
        -v "$STAGE_BIN/vision_encoder.py:/app/vision_encoder.py:ro" \
        -v "$STAGE_BIN/jpeg_recovery.py:/app/jpeg_recovery.py:ro" \
        "${VISION_DOCKER_IMAGE:-nvcr.io/nvidia/pytorch:25.09-py3}" \
        python3 /app/vision_encoder.py --model /model --host "${VISION_HOST:-127.0.0.1}" --port "${VISION_PORT:-18950}" >/dev/null
    else
      VISION_PRELOAD=1 nohup "${VISION_PYTHON:-python3}" "$STAGE_BIN/vision_encoder.py" \
        --model "$VISION_DIR" --host "${VISION_HOST:-127.0.0.1}" --port "${VISION_PORT:-18950}" \
        >> "$DATA_DIR/logs/vision.log" 2>&1 < /dev/null &
      echo $! > "$VISION_PID_FILE"
    fi
    for _ in $(seq 1 60); do
      ss -ltn | grep -q "${VISION_HOST:-127.0.0.1}:${VISION_PORT:-18950} " && break
      sleep 0.5
    done
    ss -ltn | grep -q "${VISION_HOST:-127.0.0.1}:${VISION_PORT:-18950} " || {
      echo "ERROR: vision encoder failed to listen on ${VISION_HOST:-127.0.0.1}:${VISION_PORT:-18950}" >&2
      exit 1
    }
  fi
fi

# 2. Assemble frontend and engine flags
FRONT_ARGS=(
  --tokenizer "$STAGE_BIN/tokenizer.json"
  --model-name "${MODEL_NAME:-deepseek-v4.1-flash-1214}"
  --encoding "${ENCODING:-1214}"
  --effort "${EFFORT:-100}"
  --top-p "${TOP_P:-1.0}"
  --max-tokens "${MAX_TOKENS:-65536}"
  --experimental-tail-cache-render
  --ordinary-prefix-diagnostics
)
[ "${THINKING:-1}" = 1 ] && FRONT_ARGS+=(--thinking) || FRONT_ARGS+=(--no-thinking)
[ "${ENABLE_VISION:-1}" = 1 ] && FRONT_ARGS+=(--vision-addr "${VISION_HOST:-127.0.0.1}:${VISION_PORT:-18950}")
[ "${ENABLE_COPY:-1}" = 1 ] && FRONT_ARGS+=(--prediction)

ENGINE_ARGS=(
  --max-ctx "${MAX_CTX:-1048576}"
  --slots "${SLOTS:-16}"
  --big-slots "${BIG_SLOTS:-6}"
  --slice "${SLICE:-64}"
  --weave-ms "${WEAVE_MS:-250}"
  --session-gib "${SESSION_GIB:-8}"
  --disk-gib "${DISK_GIB:-16}"
  --setenv DSGB10_BUDGET=1
  --setenv DSGB10_DRAFT1=6
  --setenv DSGB10_WIDE=64
  --setenv DSGB10_WIDE_COST=24,2.2,57,1.1
  --draft-head4
  --draft-markov8
  --setenv DSGB10_HEAD4_C1=1
  --setenv "DSGB10_CF_MLP=$STAGE_BIN/cfmlp_cml.bin"
  --setenv DSGB10_CF_ALPHA=1.0
  --setenv DSGB10_CERT=${CERT_MODE:-2}
  --setenv DSGB10_HOST_WFE=${HOST_WFE:-7}
  --min-session-mib 6144
  --max-retained-session-mib 6144
  --keep-early-snapshot
  --setenv DSGB10_END_EARLY=1
  --setenv DSGB10_ORDINARY_IMAGE_PREFIX_CACHE=1
  --setenv DSGB10_ORDINARY_NO_BASE_TEXT_ALTERNATES=1
  --setenv DSGB10_ORDINARY_BOUNDED_TEXT_SCAN=1
  --setenv DSGB10_ORDINARY_IMAGE_MISS_DIAGNOSTICS=1
  --setenv DSGB10_ORDINARY_IMAGE_TEXT_PREFIX=1
  --setenv DSGB10_ORDINARY_TRIM_PENDING_IMAGE=1
  --setenv DSGB10_ORDINARY_PRESERVE_PENDING_ON_SPILL=1
  --setenv DSGB10_WIDE_SH=1
  --setenv DSGB10_WIDE_AR=2
  --setenv DSGB10_HEADG=2
  --setenv DSGB10_GATE_SEP=1
  --setenv DSGB10_DRAFT_MAX=7
  --setenv DSGB10_DRAFT_DYN=5
  --setenv DSGB10_PF_TUNE=hc,small,down
  --setenv "DSGB10_L2PF=d:d0=50,da=40,db=60,dh=35/c2:plan=wqa+wqb+woa+wob+gate+sh13+sh2,u1=wob,u2=wob,u3=wob,u4=sh2,w1=110,w2=50,w3=20,w3i=40,w4=60"
  --setenv "DSGB10_INDEX_CERT_PRUNE=${INDEX_CERT_PRUNE:-1}"
  --setenv "DSGB10_AR_BULK_OPT=${AR_BULK_OPT:-1}"
  --setenv "DSGB10_L2_PERSIST=${L2_PERSIST:-1}"
)

if [ "$TOPOLOGY" = "switch" ]; then
  ENGINE_ARGS+=(--setenv DSGB10_RING_DIRECT=2 --setenv DSGB10_RING_RSBAL=1)
fi
[ "${ENABLE_GSAMPLE:-1}" = 1 ] && ENGINE_ARGS+=(--setenv DSGB10_GSAMPLE=1 --setenv "DSGB10_GCOUPLE=${GCOUPLE:-0.8}")
if [ "${ENABLE_COPY:-1}" = 1 ]; then
  ENGINE_ARGS+=(
    --setenv DSGB10_COPY=1
    --setenv DSGB10_COPY_ROWS=64
    --setenv DSGB10_COPY_SHARED=0
    --setenv DSGB10_COPY_ENTER=32
    --setenv DSGB10_COPY_SW=1
    --setenv DSGB10_COPY_DELTA=1
    --setenv DSGB10_EXACT_SOLO=136
    --setenv DSGB10_NORM_EXACT=1
    --setenv DSGB10_WIDE_EXACT=95
    --setenv DSGB10_WIDE_EXACT_MT=2
  )
fi
[ "${ENABLE_ENGRAM_PREFAULT:-0}" = 1 ] && ENGINE_ARGS+=(--engram-prefault)

# Deterministic 64-hex asset epoch for durable ordinary image checkpoints
ASSETS_EPOCH=$(printf '%s' "${MODEL_NAME:-deepseek-v4.1-flash-1214}|$(sha256sum "$STAGE_BIN/vision_encoder.py" | awk '{print $1}')" | sha256sum | awk '{print $1}')

export FLEET="$FLEET_CONF"
export DSGB10_ADDR="${LISTEN_ADDR:-127.0.0.1}"
export DSGB10_PORT="${PORT:-8888}"
[ "$DSGB10_PORT" = "8888" ] && export DSGB10_PROD=1
export DSGB10_KEY_FILE="$API_KEY_FILE"
export DSGB10_BIN="$STAGE_BIN/dsgb10_rank"
export DSGB10_FRONT_BIN="$STAGE_BIN/dsfront"
export DSGB10_FRONT_ARGS="${FRONT_ARGS[*]}"
export DSGB10_ENGINE_ARGS="${ENGINE_ARGS[*]}"
export DSGB10_KEEP_GIB="${KEEP_GIB:-4}"
export DSGB10_HOME="$DATA_DIR/service"
export DSGB10_ORDINARY_IMAGE_PREFIX_CACHE=1
export DSGB10_ORDINARY_IMAGE_DURABLE=1
export DSGB10_ORDINARY_IMAGE_DURABLE_BYTES=8589934592
export DSGB10_ORDINARY_IMAGE_FIXED_WORKSPACE=1
export DSGB10_ORDINARY_IMAGE_ASSETS_EPOCH="$ASSETS_EPOCH"
export DSGB10_ORDINARY_TEXT_ALTERNATES=1
export DSGB10_ORDINARY_IMAGE_DEEPER_DISK=1
export DSGB10_ORDINARY_TEXT_SPILLED_ALTERNATES=1
export DSGB10_ORDINARY_KEEP_PRIOR_TEXT_WINDOW=1
export DSGB10_ORDINARY_EXISTING_TEXT_ALTERNATES=1
export MAX_FAILS=3
export START_WAIT=400

echo "==> Running spark-ds41-1214 ($TOPOLOGY mode) action=$ACTION on ${DSGB10_ADDR}:${DSGB10_PORT}"
bash "$SRC/engine/server/service.sh" "$ACTION"

# 3. Start optional isolated --secure listener (zero-retention, text-only, no logs, swapless)
if [ "${ENABLE_SECURE:-0}" = 1 ] && { [ "$ACTION" = "start" ] || [ "$ACTION" = "restart" ]; }; then
  [ -r "$SECURE_KEY_SHA256_FILE" ] || { echo "ERROR: SECURE_KEY_SHA256_FILE missing: $SECURE_KEY_SHA256_FILE" >&2; exit 1; }
  echo "==> Starting isolated --secure frontend on ${SECURE_LISTEN_ADDR:-127.0.0.1}:${SECURE_PORT:-8889}"
  if [ -f "$SECURE_PID_FILE" ]; then
    kill -TERM "$(cat "$SECURE_PID_FILE")" 2>/dev/null || true
    rm -f "$SECURE_PID_FILE"
  fi
  systemd-run --user --quiet --scope -p MemorySwapMax=0 -p LimitCORE=0:0     "$STAGE_BIN/dsfront" serve     --secure     --listen "${SECURE_LISTEN_ADDR:-127.0.0.1}:${SECURE_PORT:-8889}"     --engine-socket "$DSGB10_HOME/run/engine-secure.sock"     --api-key-sha256-file "$SECURE_KEY_SHA256_FILE"     --tokenizer "$STAGE_BIN/tokenizer.json"     --model-name "${MODEL_NAME:-deepseek-v4.1-flash-1214}"     --encoding "${ENCODING:-1214}"     --effort "${EFFORT:-100}"     --top-p "${TOP_P:-1.0}"     --max-tokens "${MAX_TOKENS:-65536}"     --stream-tool-args     >/dev/null 2>&1 < /dev/null &
  echo $! > "$SECURE_PID_FILE"
fi
