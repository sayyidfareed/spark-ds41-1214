#!/usr/bin/env bash
# Show live spark-ds41-1214 4-Spark cluster status, cache hit rate, vision, and node memory.
set -euo pipefail

REPO_ROOT=$(cd "$(dirname "$0")" && pwd)
SRC="$REPO_ROOT/ds41f-4xgx10-switchless"
LOCAL_CONF="$REPO_ROOT/scripts/local.sh"

if [ ! -f "$LOCAL_CONF" ]; then
  echo "ERROR: $LOCAL_CONF not found." >&2
  exit 1
fi
# shellcheck disable=SC1090
source "$LOCAL_CONF"

export FLEET="$FLEET_CONF"
export DSGB10_HOME="$DATA_DIR/service"
# shellcheck disable=SC1090
source "$SRC/engine/server/fleet.sh"
fleet_load "$FLEET"

echo "=== Service Status ==="
bash "$SRC/engine/server/service.sh" status || true

ADDR_FIRST=$(echo "${LISTEN_ADDR:-127.0.0.1}" | tr ' ,' '\n' | head -n 1)
BASE_URL="http://${ADDR_FIRST}:${PORT:-8888}"

echo ""
echo "=== HTTP Health & Metrics ($BASE_URL) ==="
printf "health: "
curl -s -m 3 "$BASE_URL/health" || echo "unreachable"
echo ""
curl -s -m 3 "$BASE_URL/metrics" | python3 - <<'PY'
import sys
m = {}
for line in sys.stdin:
    if line.startswith("tensorfold:") and " " in line:
        k, v = line.split()[:2]
        try:
            m[k] = float(v)
        except ValueError:
            pass
if not m:
    print("metrics: unavailable")
else:
    pt = m.get("tensorfold:prompt_tokens_total", 0)
    pc = m.get("tensorfold:prompt_tokens_cached_total", 0)
    gt = m.get("tensorfold:generation_tokens_total", 0)
    pct = (100.0 * pc / pt) if pt > 0 else 0.0
    sess = int(m.get("tensorfold:session_table_sessions", 0))
    print(f"prompt_tokens={int(pt):,} cached={int(pc):,} ({pct:.1f}% hit) gen_tokens={int(gt):,} sessions={sess}")
PY

if [ "${ENABLE_VISION:-1}" = 1 ]; then
  echo ""
  echo "=== Vision Sidecar (${VISION_HOST:-127.0.0.1}:${VISION_PORT:-18950}) ==="
  ss -ltn | grep -q "${VISION_HOST:-127.0.0.1}:${VISION_PORT:-18950} " && echo "listening: OK" || echo "listening: DOWN"
fi

if [ "${ENABLE_SECURE:-0}" = 1 ]; then
  echo ""
  echo "=== Isolated --secure Listener (${SECURE_LISTEN_ADDR:-127.0.0.1}:${SECURE_PORT:-8889}) ==="
  CODE=$(curl -s -m 2 -o /dev/null -w "%{http_code}" "http://${SECURE_LISTEN_ADDR:-127.0.0.1}:${SECURE_PORT:-8889}/v1/models" || echo "000")
  echo "unauth check (expect 401): HTTP $CODE"
fi

echo ""
echo "=== 4-Spark Memory Headroom ==="
printf "%-12s %s\n" "${FLEET_RANK0_NAME:-rank0}" "$(awk '/MemAvailable:/{printf "MemAvailable: %.1f GiB", $2/1048576}' /proc/meminfo)"
for rank in 1 2 3; do
  rname=$(fleet_get "RANK${rank}_NAME")
  worker=$(fleet_get "RANK${rank}_SSH")
  mem=$(ssh -o BatchMode=yes -o ConnectTimeout=5 "$worker" 'awk '\''/MemAvailable:/{printf "MemAvailable: %.1f GiB", $2/1048576}'\'' /proc/meminfo' 2>/dev/null || echo "unreachable")
  printf "%-12s %s\n" "${rname:-rank$rank}" "$mem"
done
