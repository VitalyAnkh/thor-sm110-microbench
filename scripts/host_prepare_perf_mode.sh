#!/usr/bin/env bash
set -euo pipefail

MODE="${1:-120w}"
OUT_DIR="${OUT_DIR:-data/raw/host_prepare_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$OUT_DIR"

{
  echo "date=$(date --iso-8601=seconds)"
  echo "uname=$(uname -a)"
  echo "--- /etc/nv_tegra_release ---"
  cat /etc/nv_tegra_release || true
  echo "--- nvpmodel -q ---"
  sudo /usr/sbin/nvpmodel -q || true
  echo "--- jetson_clocks --show ---"
  sudo /usr/bin/jetson_clocks --show || true
  echo "--- nvidia-smi ---"
  nvidia-smi || true
} | tee "$OUT_DIR/before_perf_mode.txt"

echo "Storing current jetson_clocks state..."
sudo /usr/bin/jetson_clocks --store || true

if [ "$MODE" = "--maxn" ]; then
  NVP_MODE=0
  echo "WARNING: MAXN selected. Do not run sustained heavy workloads in MAXN."
else
  NVP_MODE=1
  echo "Using 120 W baseline mode via nvpmodel -m 1."
fi

set +e
NVP_OUTPUT="$(sudo /usr/sbin/nvpmodel -m "$NVP_MODE" 2>&1)"
NVP_STATUS=$?
set -e
printf '%s\n' "$NVP_OUTPUT" | tee "$OUT_DIR/nvpmodel_set.txt"

if printf '%s\n' "$NVP_OUTPUT" | grep -Eiq 'reboot|required|restart'; then
  echo "nvpmodel reported that a reboot/restart is required. Stop now, reboot manually, then rerun this script."
  exit 2
fi

if [ "$NVP_STATUS" -ne 0 ]; then
  echo "nvpmodel failed with exit code $NVP_STATUS. See $OUT_DIR/nvpmodel_set.txt."
  exit "$NVP_STATUS"
fi

sudo /usr/bin/jetson_clocks --fan
sudo /usr/bin/jetson_clocks --show | tee "$OUT_DIR/after_jetson_clocks.txt"
echo "Performance mode preparation recorded in $OUT_DIR"
