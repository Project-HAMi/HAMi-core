#!/usr/bin/env bash
# Run the cross-process oom_check race test against libvgpu.so.
# Default: --expect-fixed (limit must hold under concurrent alloc).
# Exit 77 = no GPU or no private cache (CTest SKIP_RETURN_CODE).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LIB="${LIBVGPU:-$ROOT/build/libvgpu.so}"
BIN="${TEST_BIN:-$ROOT/build/test/test_concurrent_oom_race}"
LIMIT="${CUDA_DEVICE_MEMORY_LIMIT:-1024m}"
ALLOC="${HAMI_RACE_ALLOC:-600m}"
ROUNDS="${HAMI_RACE_ROUNDS:-30}"

# Detect a usable NVIDIA GPU before LD_PRELOAD so CPU-only hosts skip cleanly.
if ! command -v nvidia-smi >/dev/null 2>&1 || ! nvidia-smi -L >/dev/null 2>&1; then
  echo "SKIP: no NVIDIA GPU available (nvidia-smi)" >&2
  exit 77
fi

if [[ ! -f "$LIB" ]]; then
  echo "missing $LIB — build first: (cd \"$ROOT\" && ./build.sh)" >&2
  exit 1
fi
if [[ ! -x "$BIN" ]]; then
  echo "missing $BIN — build it first: (cd \"$ROOT\" && ./build.sh)" >&2
  exit 1
fi

# HAMi loads /overrideEnv after the environment. Skip if it redirects the
# cache or we cannot check the file, before starting any CUDA workers.
if [[ -e /overrideEnv ]]; then
  if [[ ! -f /overrideEnv ]] || ! awk '/^CUDA_DEVICE_MEMORY_SHARED_CACHE=/ { exit 1 }' /overrideEnv; then
    echo "SKIP: cannot guarantee a private cache with /overrideEnv" >&2
    exit 77
  fi
fi

mkdir -p /tmp/vgpulock
work=$(mktemp -d)
CACHE="$work/usage.cache"
trap 'rm -f -- "$CACHE"; rmdir -- "$work"' EXIT

export CUDA_DEVICE_MEMORY_SHARED_CACHE="$CACHE"
export CUDA_DEVICE_MEMORY_LIMIT="$LIMIT"
export HAMI_RACE_ALLOC="$ALLOC"
export HAMI_RACE_ROUNDS="$ROUNDS"
export LIBCUDA_LOG_LEVEL="${LIBCUDA_LOG_LEVEL:-1}"

# Default to verifying the fix; omit args only triggers --expect-fixed.
ARGS=("$@")
if [[ ${#ARGS[@]} -eq 0 ]]; then
  ARGS=(--expect-fixed)
fi

echo "Running: $BIN ${ARGS[*]}"
echo "  LD_PRELOAD=$LIB"
echo "  LIMIT=$LIMIT ALLOC=$ALLOC ROUNDS=$ROUNDS"
echo "  CACHE=$CACHE"
LD_PRELOAD="$LIB" "$BIN" "${ARGS[@]}"
