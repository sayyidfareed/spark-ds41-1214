#!/usr/bin/env bash
# Start spark-ds41-1214 explicitly in switchless 200GbE RoCEv2 ring topology.
set -euo pipefail
REPO_ROOT=$(cd "$(dirname "$0")" && pwd)
TOPOLOGY_OVERRIDE=ring exec "$REPO_ROOT/start.sh" "$@"
