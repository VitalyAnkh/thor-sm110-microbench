#!/usr/bin/env bash
set -euo pipefail

IMAGE="${IMAGE:-thor-sm110-microbench:cu130}"
SUITE="${SUITE:-quick}"
ARCH="${ARCH:-sm_110}"
REPS="${REPS:-100}"
STAMP="$(date +%Y%m%d_%H%M%S)"
OUTPUT="${OUTPUT:-data/raw/${STAMP}}"

docker build -t "$IMAGE" .
mkdir -p "$OUTPUT"

docker run --rm \
  --runtime nvidia \
  --network host \
  --ipc host \
  --cap-add SYS_PTRACE \
  --cap-add SYS_ADMIN \
  -v "$PWD":/workspace \
  -w /workspace \
  "$IMAGE" \
  python3 scripts/run_all.py --suite "$SUITE" --arch "$ARCH" --reps "$REPS" --output "$OUTPUT"
