#!/usr/bin/env bash
# Build spark-ds41-1214 C++/CUDA engine (sm_121a GB10) and Rust dsfront frontend.
set -euo pipefail

REPO_ROOT=$(cd "$(dirname "$0")/.." && pwd)
SRC="$REPO_ROOT/ds41f-4xgx10-switchless"
BUILD_ROOT="${BUILD_ROOT:-$REPO_ROOT/.build}"
ENGINE_BUILD="$BUILD_ROOT/engine"
RUST_TARGET="$BUILD_ROOT/rust-target"
JOBS="${JOBS:-$(nproc)}"

SKIP_ENGINE=0
SKIP_FRONTEND=0
RUN_TESTS=0

for arg in "$@"; do
  case "$arg" in
    --skip-engine) SKIP_ENGINE=1 ;;
    --skip-frontend) SKIP_FRONTEND=1 ;;
    --test) RUN_TESTS=1 ;;
    -h|--help)
      echo "Usage: $0 [--skip-engine] [--skip-frontend] [--test]"
      exit 0 ;;
    *) echo "Unknown option: $arg" >&2; exit 2 ;;
  esac
done

mkdir -p "$BUILD_ROOT"

if [ "$SKIP_ENGINE" = 0 ]; then
  echo "==> Building C++/CUDA engine (GB10 sm_121a) into $ENGINE_BUILD"
  NVCC_PATH="${CMAKE_CUDA_COMPILER:-$(command -v nvcc || echo /usr/local/cuda-13.0/bin/nvcc)}"
  [ -x "$NVCC_PATH" ] || { echo "ERROR: nvcc not found at $NVCC_PATH (set CMAKE_CUDA_COMPILER)" >&2; exit 1; }
  cmake -S "$SRC/engine" -B "$ENGINE_BUILD"     -DCMAKE_BUILD_TYPE=Release     -DCMAKE_CUDA_COMPILER="$NVCC_PATH"
  cmake --build "$ENGINE_BUILD" -j "$JOBS"     --target dsgb10_rank dsw_convert dsw_verify engram_pack engram_rowcheck
  if [ "$RUN_TESTS" = 1 ]; then
    echo "==> Building & running C++ cache/durability unit tests"
    g++ -O2 -std=c++20 -I"$SRC/engine" "$SRC/engine/server/tests/cache_fix_test_v4.cpp" -o "$BUILD_ROOT/cache_fix_test_v4"
    "$BUILD_ROOT/cache_fix_test_v4"
    g++ -O2 -std=c++20 -I"$SRC/engine" "$SRC/engine/server/tests/durable_cmd_test.cpp" -o "$BUILD_ROOT/durable_cmd_test"
    "$BUILD_ROOT/durable_cmd_test"
    g++ -O2 -std=c++20 -I"$SRC/engine" "$SRC/engine/server/tests/durable_image_index_test.cpp" -o "$BUILD_ROOT/durable_image_index_test"
    "$BUILD_ROOT/durable_image_index_test"
    echo "==> Running prefill-interleave model checker (weave_model) & cross-rank policy hash test"
    cmake --build "$ENGINE_BUILD" -j "$JOBS" --target weave_model policy_hash_test
    "$ENGINE_BUILD/server/weave_model"
    "$ENGINE_BUILD/server/policy_hash_test"
    python3 "$SRC/engine/tools/test_kld_compare.py"
  fi
fi

if [ "$SKIP_FRONTEND" = 0 ]; then
  echo "==> Building Rust dsfront frontend into $RUST_TARGET"
  command -v cargo >/dev/null 2>&1 || { echo "ERROR: cargo not found in PATH" >&2; exit 1; }
  (
    cd "$SRC/frontend"
    export CARGO_TARGET_DIR="$RUST_TARGET"
    if [ "$RUN_TESTS" = 1 ]; then
      cargo test
    fi
    cargo build --release
  )
fi

if [ "$RUN_TESTS" = 1 ]; then
  echo "==> Running vision packer unit tests"
  python3 "$SRC/tools/vision/test_pack_vision.py"
fi

echo "==> Build complete:"
[ -x "$ENGINE_BUILD/server/dsgb10_rank" ] && echo "  engine:      $ENGINE_BUILD/server/dsgb10_rank"
[ -x "$ENGINE_BUILD/weights/dsw_convert" ] && echo "  dsw_convert: $ENGINE_BUILD/weights/dsw_convert"
[ -x "$ENGINE_BUILD/engram/engram_pack" ] && echo "  engram_pack: $ENGINE_BUILD/engram/engram_pack"
[ -x "$RUST_TARGET/release/dsfront" ] && echo "  dsfront:     $RUST_TARGET/release/dsfront"
