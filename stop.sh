#!/usr/bin/env bash
# Stop spark-ds41-1214 (optional --secure frontend, 4-Spark service, and optional vision sidecar).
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

SECURE_PID_FILE="$DATA_DIR/secure-front.pid"
VISION_PID_FILE="$DATA_DIR/vision.pid"

if [ -f "$SECURE_PID_FILE" ]; then
  echo "==> Stopping isolated --secure frontend"
  kill -TERM "$(cat "$SECURE_PID_FILE")" 2>/dev/null || true
  rm -f "$SECURE_PID_FILE"
fi

echo "==> Stopping 4-Spark engine & ordinary frontend"
FLEET="$FLEET_CONF" DSGB10_HOME="$DATA_DIR/service" bash "$SRC/engine/server/service.sh" stop || true

if [ "${ENABLE_VISION:-1}" = 1 ]; then
  echo "==> Stopping vision encoder"
  if [ "${VISION_MODE:-host}" = "docker" ]; then
    docker stop spark-ds41-vision >/dev/null 2>&1 || true
  elif [ -f "$VISION_PID_FILE" ]; then
    kill -TERM "$(cat "$VISION_PID_FILE")" 2>/dev/null || true
    rm -f "$VISION_PID_FILE"
  fi
fi

echo "==> Stopped."
