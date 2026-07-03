# Jetson Thor SM_110 Microbenchmarks

This repository is a reproducible research scaffold for dissecting the NVIDIA Jetson AGX Thor / Jetson T5000 Blackwell GPU with microbenchmarks. It borrows methodology from public SM_120 microbenchmarking work, but it does not treat RTX 50-series or SM_120 results as Thor facts.

All conclusions must be backed by local evidence from this machine: CUDA API results, `deviceQuery`, compiler logs, SASS disassembly, profiling or monitoring logs, and raw benchmark data. Anything else belongs in a clearly labelled inferred model.

## Safety Rules

- Do not modify or relax over-current, power, TDP, firmware, or thermal protection settings.
- Do not disable thermal zones.
- Do not automatically reboot, flash firmware, or edit `nvpmodel` configuration files.
- Use 120 W mode as the default baseline. MAXN requires `--maxn`.
- Do not run long heavy workloads in MAXN.
- If `nvpmodel` reports that a reboot is required, stop and reboot manually before continuing.
- Unsafe SASS patching or control-code experiments must stay out of normal suites and require explicit opt-in, timeout, small inputs, and correctness checks.

## Repository Layout

```text
Dockerfile                       CUDA 13.0 Ubuntu 24.04 build image
docker/                          Container entrypoints
scripts/                         Host setup, environment capture, suite runners
include/                         Shared CUDA/C++ benchmark helpers
src/00_device_query/             CUDA device and toolchain probe
src/01_timer_calibration/        clock64 timer calibration
src/03_instruction_latency/      Initial IADD3, FFMA, MUFU latency smoke cases
src/04_instruction_throughput/   IADD3/FFMA ILP throughput sweep slice
src/07_memory_global_l2_dram/    Initial global pointer-chase smoke case
src/08_memory_shared_l1/         Initial shared-memory latency smoke case
src/10_tensorcore/               Initial FP16 tensorcore compile/runtime probe
tools/                           Parsers, summary, plot, and report generation
data/raw/                        Per-run raw evidence
data/processed/                  Derived manifests and summaries
reports/                         Markdown report and machine-readable parameters
```

## Install Docker Runtime on Jetson Host

Run on the Jetson host, outside the container:

```bash
cd thor-sm110-microbench
bash scripts/host_setup_docker.sh
```

You may need to log out and back in, or run `newgrp docker`, after the script adds your user to the Docker group.

## Build the Image

```bash
cd thor-sm110-microbench
docker build -t thor-sm110-microbench:cu130 .
```

## Enter the Container

```bash
cd thor-sm110-microbench
bash docker/run_dev.sh
```

## Prepare Performance Mode

Default baseline is 120 W:

```bash
cd thor-sm110-microbench
bash scripts/host_prepare_perf_mode.sh 120w
```

MAXN is opt-in:

```bash
bash scripts/host_prepare_perf_mode.sh --maxn
```

If the script reports that a reboot is required, stop and reboot manually. The script will not reboot the host.

## Run Quick Suite

Inside the container:

```bash
python3 scripts/run_all.py --suite quick --arch sm_110 --reps 100 --output data/raw/$(date +%Y%m%d_%H%M%S)
```

From the host using the benchmark runner:

```bash
bash docker/run_bench.sh
```

The quick suite is designed to finish in 5-10 minutes on target hardware and includes:

- device/environment query
- timer calibration
- IADD3, FFMA, and MUFU latency smoke cases
- shared memory simple latency
- small global pointer chase
- one FP16 tensorcore probe
- one tegrastats sample when available

## Run Larger Suites

```bash
python3 scripts/run_all.py --suite latency --arch sm_110 --reps 100
python3 scripts/run_all.py --suite memory --arch sm_110 --reps 100
python3 scripts/run_all.py --suite tensorcore --arch sm_110 --reps 100
python3 scripts/run_all.py --suite power --arch sm_110 --reps 100
python3 scripts/run_all.py --suite all --arch sm_110 --reps 100
```

Use `--arch sm_110a` only when the toolchain probe records that the installed CUDA/ptxas accepts it.

The current `latency` suite is an implemented slice: it records device query evidence, dependent-chain IADD3/FFMA/MUFU latency rows, and IADD3/LOP3/FFMA/FADD/FMUL ILP throughput sweeps for 1, 2, 4, 8, 16, and 32 independent chains. The broader instruction matrix remains incomplete and is tracked in `reports/requirement_audit.md`.

## Restore Clocks

Run on the Jetson host:

```bash
bash scripts/host_restore_perf_mode.sh
```

## View Reports

```bash
python3 tools/make_report.py --input data/raw/<run_id> --report reports/thor_sm110_report.md --params reports/thor_sm110_params.json
less reports/thor_sm110_report.md
jq . reports/thor_sm110_params.json
```

## Known Risks and Limits

- Sustained MAXN load can exceed comfortable thermal margins.
- SASS patching and control-code experiments can hang the GPU, desktop, or driver and are not part of normal suites.
- Profiling, PMU, and `perf` data may be unavailable without host permissions.
- `nvidia-smi` can be incomplete on Jetson and inside containers; prefer `tegrastats` and sysfs/hwmon evidence where available.
- Upstream libraries may not fully support `sm_110` or `sm_110a` yet.
- If SASS does not match the intended payload, mark the case invalid.
- If thermal throttling is observed, mark the run invalid.
- Report min and median as primary latency results; do not use mean as the headline latency.
- Do not draw conclusions from a single run.

## Data Interpretation Principles

Every result row should link to raw records, compile flags, tool versions, and SASS validation. Unsupported features remain in manifests as `unsupported` or `unknown` with logs explaining why.

## Web Report and GitHub Pages

`scripts/run_all.py` refreshes a local static report under `docs/`:

```bash
python3 scripts/run_all.py --suite all --arch sm_110 --reps 100 --output data/raw/$(date +%Y%m%d_%H%M%S)
python3 -m http.server 8000 --directory docs
```

Open `http://localhost:8000/` on the machine running the server, or open `docs/index.html` directly when a browser can access the filesystem. The `docs/` directory is also the GitHub Pages source path and includes `.nojekyll`, copied manifest/parameter JSON, the Markdown report, CSS, and a generated suite-status figure.

Published report:

```text
https://vitalyankh.github.io/thor-sm110-microbench/
```

The full local `data/raw/` tree is large and is ignored by Git by default. Re-run the suites above to regenerate raw evidence locally; the published `docs/manifest.json`, `docs/thor_sm110_params.json`, and `reports/` directory preserve the latest report-grade summary and artifact references.
