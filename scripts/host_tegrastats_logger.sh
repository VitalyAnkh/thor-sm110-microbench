#!/usr/bin/env bash
set -euo pipefail

OUT="${1:-data/raw/tegrastats_$(date +%Y%m%d_%H%M%S).log}"
INTERVAL_MS="${INTERVAL_MS:-200}"
DURATION_SEC="${DURATION_SEC:-0}"
mkdir -p "$(dirname "$OUT")"

if ! command -v tegrastats >/dev/null 2>&1; then
  echo "tegrastats unavailable" | tee "$OUT"
  exit 0
fi

echo "# tegrastats interval_ms=$INTERVAL_MS start=$(date --iso-8601=seconds)" | tee "$OUT"

if [ "$DURATION_SEC" -gt 0 ]; then
  timeout "${DURATION_SEC}s" tegrastats --interval "$INTERVAL_MS" | tee -a "$OUT" || true
else
  tegrastats --interval "$INTERVAL_MS" | tee -a "$OUT"
fi
