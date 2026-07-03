#!/usr/bin/env bash
set -euo pipefail

IMAGE="${IMAGE:-thor-sm110-microbench:cu130}"
docker build -t "$IMAGE" .

docker run --rm -it \
  --runtime nvidia \
  --network host \
  --ipc host \
  --cap-add SYS_PTRACE \
  --cap-add SYS_ADMIN \
  -v "$PWD":/workspace \
  -w /workspace \
  "$IMAGE" \
  bash
