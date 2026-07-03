#!/usr/bin/env bash
set -euo pipefail

OUT_DIR="${OUT_DIR:-data/raw/host_restore_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$OUT_DIR"

{
  echo "date=$(date --iso-8601=seconds)"
  echo "uname=$(uname -a)"
  echo "--- jetson_clocks --show before restore ---"
  sudo /usr/bin/jetson_clocks --show || true
} | tee "$OUT_DIR/before_restore.txt"

sudo /usr/bin/jetson_clocks --restore || true

{
  echo "--- nvpmodel -q after restore ---"
  sudo /usr/sbin/nvpmodel -q || true
  echo "--- jetson_clocks --show after restore ---"
  sudo /usr/bin/jetson_clocks --show || true
} | tee "$OUT_DIR/after_restore.txt"

echo "Restore attempt recorded in $OUT_DIR"
