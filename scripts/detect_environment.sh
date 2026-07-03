#!/usr/bin/env bash
set -euo pipefail

OUT_DIR="${1:-data/raw/env_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$OUT_DIR"

run_capture() {
  local name="$1"
  shift
  {
    echo "$ $*"
    "$@"
  } >"$OUT_DIR/${name}.txt" 2>&1 || true
}

run_capture uname uname -a
run_capture os_release cat /etc/os-release
run_capture nv_tegra_release cat /etc/nv_tegra_release
run_capture nvcc nvcc --version
run_capture ptxas ptxas --version
run_capture cuobjdump cuobjdump --version
run_capture nvdisasm nvdisasm --version
run_capture nvidia_driver cat /proc/driver/nvidia/version
run_capture nvidia_smi_q nvidia-smi -q
run_capture nvpmodel sudo /usr/sbin/nvpmodel -q
run_capture jetson_clocks sudo /usr/bin/jetson_clocks --show

if command -v tegrastats >/dev/null 2>&1; then
  timeout 2s tegrastats --interval 200 >"$OUT_DIR/tegrastats_sample.txt" 2>&1 || true
else
  echo "tegrastats unavailable" >"$OUT_DIR/tegrastats_sample.txt"
fi

echo "Environment captured in $OUT_DIR"
